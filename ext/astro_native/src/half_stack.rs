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
pub(crate) fn f16_bits_to_f32(h: u16) -> f32 {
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
