//! Reads of the float16 aligned stack (`src/frame_store.py` `HalfFloatStack`), with the
//! `--local-normalize` correction (`src/local_normalize.py` `SmoothBackground`) fused in.
//!
//! A read decodes `float32(h) * scale + offset` and subtracts the frame's smooth
//! correction: the bilinear interpolation of its small (gy, gx, C) deviation grid. numpy did
//! that in four passes over the block (convert, scale, offset, subtract) plus building the
//! correction; here it is one pass, parallel over rows, without the GIL. Bit-identical to
//! the numpy path: the same f32 operations in the same order, no FMA.

use crate::*;
use numpy::ndarray::{ArrayView1, ArrayView3, Axis};
use std::sync::OnceLock;

/// IEEE half bits -> f32, exactly (every half value is an f32 value); NaN keeps its payload,
/// as numpy's `npy_halfbits_to_floatbits` does.
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // subnormal: mant * 2^-24, exact in f32
            ((mant as f32) * (1.0 / 16_777_216.0)).to_bits() | sign
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn f16_lut() -> &'static [f32] {
    static LUT: OnceLock<Vec<f32>> = OnceLock::new();
    LUT.get_or_init(|| (0..=u16::MAX).map(f16_bits_to_f32).collect())
}

type Taps<'py> = (PyReadonlyArray1<'py, i64>, PyReadonlyArray1<'py, i64>, PyReadonlyArray1<'py, f32>);

/// A frame's correction over rows `r0..` x columns `c0..c0 + nc`, ready to evaluate per row.
struct Correction<'a> {
    /// `d[:, x0] * (1 - wx) + d[:, x1] * wx` for the block's columns: (gy, nc * C).
    tx: Vec<f32>,
    y0: ArrayView1<'a, i64>,
    y1: ArrayView1<'a, i64>,
    wy: ArrayView1<'a, f32>,
    row_len: usize,
}

impl<'a> Correction<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        d: ArrayView3<'_, f32>,
        ty: (ArrayView1<'a, i64>, ArrayView1<'a, i64>, ArrayView1<'a, f32>),
        tx: (ArrayView1<'_, i64>, ArrayView1<'_, i64>, ArrayView1<'_, f32>),
        h: usize,
        w: usize,
        c0: usize,
        nc: usize,
        ch: usize,
    ) -> PyResult<Self> {
        let (gy, gx, gc) = d.dim();
        let bad = |m: &str| Err(pyo3::exceptions::PyValueError::new_err(m.to_string()));
        if gc != ch {
            return bad("correction grid has a different channel count");
        }
        if ty.0.len() != h || ty.1.len() != h || ty.2.len() != h {
            return bad("row taps do not match the frame height");
        }
        if tx.0.len() != w || tx.1.len() != w || tx.2.len() != w {
            return bad("column taps do not match the frame width");
        }
        let ok = |v: &ArrayView1<'_, i64>, n: usize| v.iter().all(|&i| i >= 0 && (i as usize) < n);
        if !(ok(&ty.0, gy) && ok(&ty.1, gy) && ok(&tx.0, gx) && ok(&tx.1, gx)) {
            return bad("interpolation tap outside the correction grid");
        }
        let row_len = nc * ch;
        let mut t = vec![0f32; gy * row_len];
        for g in 0..gy {
            for k in 0..nc {
                let (a, b, wk) = (tx.0[c0 + k] as usize, tx.1[c0 + k] as usize, tx.2[c0 + k]);
                let omw = 1.0f32 - wk;
                for c in 0..ch {
                    t[g * row_len + k * ch + c] = d[[g, a, c]] * omw + d[[g, b, c]] * wk;
                }
            }
        }
        Ok(Correction { tx: t, y0: ty.0, y1: ty.1, wy: ty.2, row_len })
    }

    /// The two grid rows and weight of frame row `r`: the correction there is `a + w * (b - a)`.
    #[inline]
    fn row(&self, r: usize) -> (&[f32], &[f32], f32) {
        let (i0, i1) = (self.y0[r] as usize, self.y1[r] as usize);
        let n = self.row_len;
        (&self.tx[i0 * n..(i0 + 1) * n], &self.tx[i1 * n..(i1 + 1) * n], self.wy[r])
    }
}

fn views<'a, 'py>(t: &'a Taps<'py>) -> (ArrayView1<'a, i64>, ArrayView1<'a, i64>, ArrayView1<'a, f32>) {
    (t.0.as_array(), t.1.as_array(), t.2.as_array())
}

/// `HalfFloatStack` read of one frame's block `raw[j, r0:r0+R, c0:c0+nc]` into `out`
/// (R, nc, C) float32: `float32(h)`, times `scale` unless it is 1, plus `offset`, minus the
/// local-normalization correction when `devs` (the frame's (gy, gx, C) grid) is given with
/// its row taps `ty` and column taps `tx` (`local_normalize._interp_taps` over the whole
/// frame of `h` x `w`; the block's position is `r0`, `c0`). `src` is the block's float16 bits
/// (`raw.view(uint16)`), any strides.
#[pyfunction]
#[pyo3(signature = (src, out, scale, offset, devs=None, ty=None, tx=None, r0=0, c0=0))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn half_stack_read_into<'py>(
    py: Python<'py>,
    src: PyReadonlyArray3<'py, u16>,
    mut out: PyReadwriteArray3<'py, f32>,
    scale: f32,
    offset: f32,
    devs: Option<PyReadonlyArray3<'py, f32>>,
    ty: Option<Taps<'py>>,
    tx: Option<Taps<'py>>,
    r0: usize,
    c0: usize,
) -> PyResult<()> {
    let s = src.as_array();
    let (rows, nc, ch) = s.dim();
    if out.as_array().dim() != (rows, nc, ch) {
        return Err(pyo3::exceptions::PyValueError::new_err("out and src shapes differ"));
    }
    let o = out
        .as_slice_mut()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("out must be contiguous"))?;
    let row_len = nc * ch;
    if row_len == 0 || rows == 0 {
        return Ok(());
    }
    let corr = match (&devs, &ty, &tx) {
        (Some(d), Some(ty), Some(tx)) => {
            let (ty, tx) = (views(ty), views(tx));
            let (h, w) = (ty.0.len(), tx.0.len());
            if r0 + rows > h || c0 + nc > w {
                return Err(pyo3::exceptions::PyValueError::new_err("block outside the frame"));
            }
            Some(Correction::new(d.as_array(), ty, tx, h, w, c0, nc, ch)?)
        }
        (None, None, None) => None,
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "devs, ty and tx go together",
            ))
        }
    };
    let lut = f16_lut();
    let scaled = scale != 1.0;
    py.detach(|| {
        o.par_chunks_mut(row_len).enumerate().for_each(|(r, orow)| {
            let srow = s.index_axis(Axis(0), r);
            match srow.as_slice() {
                Some(bits) => {
                    for (v, &b) in orow.iter_mut().zip(bits) {
                        *v = lut[b as usize];
                    }
                }
                None => {
                    for (v, &b) in orow.iter_mut().zip(srow.iter()) {
                        *v = lut[b as usize];
                    }
                }
            }
            if scaled {
                for v in orow.iter_mut() {
                    *v *= scale;
                }
            }
            for v in orow.iter_mut() {
                *v += offset;
            }
            if let Some(c) = &corr {
                let (a, b, wr) = c.row(r0 + r);
                for ((v, &a), &b) in orow.iter_mut().zip(a).zip(b) {
                    *v -= (b - a) * wr + a;
                }
            }
        });
    });
    Ok(())
}

/// `local_normalize.apply_in_place` for one float32 frame block (R, nc, C), in place: subtract
/// the correction (`devs`, `ty`, `tx` as in `half_stack_read_into`) at rows `r0..`, columns
/// `c0..`.
#[pyfunction]
#[pyo3(signature = (frame, devs, ty, tx, r0=0, c0=0))]
pub(crate) fn local_normalize_subtract<'py>(
    py: Python<'py>,
    mut frame: PyReadwriteArray3<'py, f32>,
    devs: PyReadonlyArray3<'py, f32>,
    ty: Taps<'py>,
    tx: Taps<'py>,
    r0: usize,
    c0: usize,
) -> PyResult<()> {
    let (rows, nc, ch) = frame.as_array().dim();
    let (ty, tx) = (views(&ty), views(&tx));
    let (h, w) = (ty.0.len(), tx.0.len());
    if r0 + rows > h || c0 + nc > w {
        return Err(pyo3::exceptions::PyValueError::new_err("block outside the frame"));
    }
    let corr = Correction::new(devs.as_array(), ty, tx, h, w, c0, nc, ch)?;
    let f = frame
        .as_slice_mut()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("frame must be contiguous"))?;
    let row_len = nc * ch;
    if row_len == 0 || rows == 0 {
        return Ok(());
    }
    py.detach(|| {
        f.par_chunks_mut(row_len).enumerate().for_each(|(r, frow)| {
            let (a, b, wr) = corr.row(r0 + r);
            for ((v, &a), &b) in frow.iter_mut().zip(a).zip(b) {
                *v -= (b - a) * wr + a;
            }
        });
    });
    Ok(())
}

/// f32 -> IEEE half bits, rounded to nearest even: what numpy's float16 cast and the F16C
/// instruction give (NaN keeps its sign and top mantissa bits, quieted).
fn f32_to_f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let a = b & 0x7fff_ffff;
    if a > 0x7f80_0000 {
        return sign | 0x7e00 | ((a >> 13) & 0x3ff) as u16;
    }
    if a >= 0x477f_f000 {
        return sign | 0x7c00; // rounds past 65504, or infinite
    }
    if a < 0x3880_0000 {
        // below 2^-14: a multiple of 2^-24. Adding 0.5 leaves that multiple in the low
        // mantissa bits, rounded to nearest even by the addition itself
        let r = (f32::from_bits(a) + 0.5).to_bits() - 0.5f32.to_bits();
        return sign | r as u16;
    }
    // rebias the exponent (127 -> 15) and round the 13 dropped bits; a carry moves into the exponent
    let r = a - (112 << 23);
    sign | ((r + 0x0fff + ((r >> 13) & 1)) >> 13) as u16
}

fn encode_row(src: &[f32], off: f32, mul: f32, out: &mut [u16]) {
    for (o, &v) in out.iter_mut().zip(src) {
        *o = f32_to_f16_bits((v - off) * mul);
    }
}

/// `encode_row` with the F16C conversion, 8 values at a time.
///
/// # Safety
/// The CPU must support AVX and F16C.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn encode_row_f16c(src: &[f32], off: f32, mul: f32, out: &mut [u16]) {
    use std::arch::x86_64::*;
    let n = src.len().min(out.len());
    let (vo, vm) = (_mm256_set1_ps(off), _mm256_set1_ps(mul));
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: i + 8 <= n <= both lengths, and the loads and stores are unaligned ones.
        unsafe {
            let v = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(src.as_ptr().add(i)), vo), vm);
            let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v);
            _mm_storeu_si128(out.as_mut_ptr().add(i) as *mut __m128i, h);
        }
        i += 8;
    }
    encode_row(&src[i..n], off, mul, &mut out[i..n]);
}

/// Smallest and largest finite `v - off`, or (inf, -inf) without one.
#[inline(always)]
fn finite_range_body(src: &[f32], off: f32) -> (f32, f32) {
    const L: usize = 8;
    let (mut lo, mut hi) = ([f32::INFINITY; L], [f32::NEG_INFINITY; L]);
    let mut step = |k: usize, v: f32| {
        let d = v - off;
        let ok = d.abs() < f32::INFINITY; // false for NaN too
        let (a, b) = (if ok { d } else { f32::INFINITY }, if ok { d } else { f32::NEG_INFINITY });
        lo[k] = if a < lo[k] { a } else { lo[k] };
        hi[k] = if b > hi[k] { b } else { hi[k] };
    };
    let mut it = src.chunks_exact(L);
    for c in &mut it {
        for (k, &v) in c.iter().enumerate() {
            step(k, v);
        }
    }
    for (k, &v) in it.remainder().iter().enumerate() {
        step(k, v);
    }
    (lo.into_iter().fold(f32::INFINITY, f32::min), hi.into_iter().fold(f32::NEG_INFINITY, f32::max))
}
avx2_twin!(fn finite_range(src: &[f32], off: f32) -> (f32, f32) => finite_range_body);

/// The range `HalfFloatStack.write_frame` scales a frame by: the smallest and largest finite
/// `frame - offset`, (0, 0) when there is none.
#[pyfunction]
pub(crate) fn half_stack_range(py: Python<'_>, frame: PyReadonlyArray3<'_, f32>, offset: f32) -> PyResult<(f32, f32)> {
    let s = frame.as_slice()?;
    let (lo, hi) = py.detach(|| {
        s.par_chunks(1 << 16)
            .map(|c| finite_range(c, offset))
            .reduce(|| (f32::INFINITY, f32::NEG_INFINITY), |a, b| (a.0.min(b.0), a.1.max(b.1)))
    });
    Ok(if lo > hi { (0.0, 0.0) } else { (lo, hi) })
}

/// `HalfFloatStack.write_frame`'s last step: `float16((frame - offset) * mul)` as half bits into
/// `out` (`raw.view(uint16)[j]`), one pass over the frame, which it leaves alone. The same f32
/// operations as the numpy path, so the same bits; `mul` is a power of two.
#[pyfunction]
pub(crate) fn half_stack_write<'py>(
    py: Python<'py>,
    frame: PyReadonlyArray3<'py, f32>,
    mut out: PyReadwriteArray3<'py, u16>,
    offset: f32,
    mul: f32,
) -> PyResult<()> {
    if frame.as_array().dim() != out.as_array().dim() {
        return Err(pyo3::exceptions::PyValueError::new_err("frame and out shapes differ"));
    }
    let s = frame.as_slice()?;
    let o = out
        .as_slice_mut()
        .map_err(|_| pyo3::exceptions::PyValueError::new_err("out must be contiguous"))?;
    #[cfg(target_arch = "x86_64")]
    let f16c = std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("f16c");
    const CH: usize = 1 << 16;
    py.detach(|| {
        s.par_chunks(CH).zip(o.par_chunks_mut(CH)).for_each(|(a, b)| {
            #[cfg(target_arch = "x86_64")]
            if f16c {
                // SAFETY: the CPU reports both features the function enables.
                unsafe { encode_row_f16c(a, offset, mul, b) };
                return;
            }
            encode_row(a, offset, mul, b);
        });
    });
    Ok(())
}

/// `half_stack_write`'s conversion without F16C, for the parity test.
#[pyfunction]
pub(crate) fn half_bits_portable<'py>(py: Python<'py>, v: PyReadonlyArray1<'py, f32>) -> PyResult<Bound<'py, PyArray1<u16>>> {
    Ok(v.as_slice()?.iter().map(|&x| f32_to_f16_bits(x)).collect::<Vec<u16>>().into_pyarray(py))
}
