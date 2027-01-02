//! Clipped star cores: found on the raw mosaic, made neutral on the debayered frame.

use crate::*;

/// Largest stored value of a big-endian block, in the offset-binary order the callers use.
#[inline(always)]
fn be16_max_body(d: &[u16]) -> u16 {
    let mut m = 0u16;
    for &r in d {
        let u = r.swap_bytes() ^ 0x8000;
        m = if u > m { u } else { m };
    }
    m
}
avx2_twin!(fn be16_max(d: &[u16]) -> u16 => be16_max_body);

/// `out[i] = value >= keep`; returns how many values are `>= near`.
#[inline(always)]
fn be16_mask_body(d: &[u16], near: u16, keep: u16, out: &mut [bool]) -> usize {
    let mut n = 0usize;
    // short blocks, so the count sits in a u16 lane and the loop stays 16 bits wide
    for (dc, oc) in d.chunks(4096).zip(out.chunks_mut(4096)) {
        let mut c = 0u16;
        for (&r, o) in dc.iter().zip(oc.iter_mut()) {
            let u = r.swap_bytes() ^ 0x8000;
            c += (u >= near) as u16;
            *o = u >= keep;
        }
        n += c as usize;
    }
    n
}
avx2_twin!(fn be16_mask(d: &[u16], near: u16, keep: u16, out: &mut [bool]) -> usize => be16_mask_body);

/// How many values are `>= low`.
#[inline(always)]
fn be16_count_body(d: &[u16], low: u16) -> usize {
    let mut n = 0usize;
    for dc in d.chunks(4096) {
        let mut c = 0u16;
        for &r in dc {
            c += ((r.swap_bytes() ^ 0x8000) >= low) as u16;
        }
        n += c as usize;
    }
    n
}
avx2_twin!(fn be16_count(d: &[u16], low: u16) -> usize => be16_count_body);

/// `debayer.raw_clip_mask` on a BITPIX=16 block still in the file's byte order: the samples
/// within `margin` of the frame's raw maximum, or None when that maximum is not a sensor
/// ceiling: fewer than `min_samples` samples at it or, when it is under four times the sky,
/// not more than `pileup` times as many samples at it as just below it.
///
/// The samples are compared as offset-binary u16 (`value + 32768 - bzero`); a value is an
/// integer, so `value >= t` is `value >= ceil(t)` and the f64 thresholds need no conversion
/// per pixel. Same result as the numpy path, without its three full-frame temporaries.
#[pyfunction]
pub(crate) fn raw_clip_mask_be16<'py>(
    py: Python<'py>,
    raw: PyReadonlyArray2<'py, u16>,
    bzero: f64,
    margin: f64,
    min_samples: usize,
    pileup: f64,
) -> PyResult<Option<Bound<'py, PyArray2<bool>>>> {
    let (h, w) = (raw.as_array().shape()[0], raw.as_array().shape()[1]);
    let d = raw.as_slice()?;
    if d.is_empty() {
        return Ok(None);
    }
    let off = if bzero == 32768.0 { 0i32 } else { 32768 };
    const CH: usize = 1 << 16;
    let mask = py.detach(|| {
        let top = d.par_chunks(CH).map(be16_max).reduce(|| 0, |a, b| a.max(b)) as i32 - off;
        if top <= 0 {
            return None;
        }
        let top = top as f64;
        let mut sky: Vec<f32> = Vec::with_capacity((h / 7 + 1) * (w / 7 + 1));
        for y in (0..h).step_by(7) {
            for x in (0..w).step_by(7) {
                sky.push(((d[y * w + x].swap_bytes() ^ 0x8000) as i32 - off) as f32);
            }
        }
        let sky = median_f32_as_f64(&mut sky);
        let step = (0.002 * top).max(1.0);
        let keep_at = (1.0 - margin) * top;
        let bright_sky = top < 4.0 * sky.max(1.0);
        if bright_sky && sky >= keep_at {
            return None;
        }
        // a threshold below the smallest value a block can hold clamps to it: every sample counts
        let stored = |t: f64| (t.ceil() as i32 + off).clamp(0, 65535) as u16;
        let near = stored(top - step);
        let keep = stored(keep_at);
        let mut out = vec![false; d.len()];
        let n: usize = d
            .par_chunks(CH)
            .zip(out.par_chunks_mut(CH))
            .map(|(a, o)| be16_mask(a, near, keep, o))
            .sum();
        if n < min_samples {
            return None;
        }
        if bright_sky {
            let low = stored(top - 10.0 * step);
            let n_low: usize = d.par_chunks(CH).map(|a| be16_count(a, low)).sum();
            if n as f64 <= pileup * (n_low - n) as f64 {
                return None;
            }
        }
        Some(out)
    });
    match mask {
        None => Ok(None),
        Some(v) => Ok(Some(
            numpy::ndarray::Array2::from_shape_vec((h, w), v)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
        )),
    }
}

/// `debayer.neutralise_clipped` in place: every channel of a pixel within `grow` px of a
/// clipped sample becomes the pixel's brightest channel, fading over one more pixel, and
/// `lum` follows at those pixels. Returns the number of pixels changed.
///
/// Bit-identical to the numpy path (binary dilation, then scipy's 3x3 `uniform_filter`):
/// the box sums add 0, 1/3, 2/3 and 1 as f32 values in f64, which is exact, so scipy's
/// running sum and the direct sum here round the same number. Only rows within reach of a
/// clipped sample are computed; a frame has a few star cores, not a full plane of them.
#[pyfunction]
#[pyo3(signature = (rgb, mask, grow, lum=None))]
pub(crate) fn neutralise_clipped_inplace<'py>(
    py: Python<'py>,
    mut rgb: PyReadwriteArray3<'py, f32>,
    mask: PyReadonlyArray2<'py, bool>,
    grow: usize,
    mut lum: Option<numpy::PyReadwriteArray2<'py, f32>>,
) -> PyResult<usize> {
    let err = |m: &'static str| pyo3::exceptions::PyValueError::new_err(m);
    let (h, w) = (mask.as_array().shape()[0], mask.as_array().shape()[1]);
    if rgb.as_array().shape() != [h, w, 3] {
        return Err(err("rgb must be (H, W, 3) with the mask's H and W"));
    }
    if let Some(l) = lum.as_ref() {
        if l.as_array().shape() != [h, w] {
            return Err(err("lum must have the mask's shape"));
        }
    }
    if h == 0 || w == 0 {
        return Ok(0);
    }
    let m = mask.as_slice()?;
    let px = rgb.as_slice_mut().map_err(|_| err("rgb must be contiguous"))?;
    let lm = match lum.as_mut() {
        Some(l) => Some(l.as_slice_mut().map_err(|_| err("lum must be contiguous"))?),
        None => None,
    };
    Ok(py.detach(|| {
        let has: Vec<bool> = m.par_chunks(w).map(|r| r.iter().any(|&v| v)).collect();
        let near_row = |y: usize| (y.saturating_sub(grow + 1)..(y + grow + 2).min(h)).any(|r| has[r]);
        let row = |scr: &mut ClipScratch, y: usize, p: &mut [f32], l: Option<&mut [f32]>| -> usize {
            if !near_row(y) {
                return 0;
            }
            scr.weights(m, &has, h, w, y, grow);
            neutralise_row(p, l, &scr.weight)
        };
        let init = || ClipScratch::new(w);
        match lm {
            Some(l) => px
                .par_chunks_mut(w * 3)
                .zip(l.par_chunks_mut(w))
                .enumerate()
                .map_init(init, |s, (y, (p, l))| row(s, y, p, Some(l)))
                .sum(),
            None => px
                .par_chunks_mut(w * 3)
                .enumerate()
                .map_init(init, |s, (y, p)| row(s, y, p, None))
                .sum(),
        }
    }))
}

/// Per-worker row buffers of `neutralise_clipped_inplace`.
struct ClipScratch {
    any: Vec<u8>,
    grown: [Vec<u8>; 3],
    col: Vec<f64>,
    weight: Vec<f32>,
}

impl ClipScratch {
    fn new(w: usize) -> Self {
        ClipScratch {
            any: vec![0; w],
            grown: [vec![0; w], vec![0; w], vec![0; w]],
            col: vec![0.0; w],
            weight: vec![0.0; w],
        }
    }

    /// Row `y` of the blend weight: 1 in the mask grown by `g`, the 3x3 box mean of that
    /// grown mask elsewhere (edges mirrored, as scipy's `mode='reflect'`).
    fn weights(&mut self, m: &[bool], has: &[bool], h: usize, w: usize, y: usize, g: usize) {
        for (k, yy) in [y.saturating_sub(1), y, (y + 1).min(h - 1)].into_iter().enumerate() {
            self.any.fill(0);
            let out = &mut self.grown[k];
            out.fill(0);
            let mut some = false;
            for r in yy.saturating_sub(g)..(yy + g + 1).min(h) {
                if has[r] {
                    some = true;
                    for (a, &v) in self.any.iter_mut().zip(&m[r * w..(r + 1) * w]) {
                        *a |= v as u8;
                    }
                }
            }
            if some {
                for s in 0..=g.min(w - 1) {
                    for (o, &a) in out[s..].iter_mut().zip(&self.any[..w - s]) {
                        *o |= a;
                    }
                    for (o, &a) in out[..w - s].iter_mut().zip(&self.any[s..]) {
                        *o |= a;
                    }
                }
            }
        }
        // f32(k / 3) for a column's count k, as scipy stores its first pass
        let third = [0.0f64, (1.0f64 / 3.0) as f32 as f64, (2.0f64 / 3.0) as f32 as f64, 1.0];
        let [a, b, c] = &self.grown;
        for (x, o) in self.col.iter_mut().enumerate() {
            *o = third[(a[x] + b[x] + c[x]) as usize];
        }
        for x in 0..w {
            self.weight[x] = if b[x] != 0 {
                1.0
            } else {
                let s = self.col[x.saturating_sub(1)] + self.col[x] + self.col[(x + 1).min(w - 1)];
                (s / 3.0) as f32
            };
        }
    }
}

/// Blend one row towards its pixels' brightest channel by `weight`.
fn neutralise_row(p: &mut [f32], mut l: Option<&mut [f32]>, weight: &[f32]) -> usize {
    let mut n = 0;
    for (x, &w) in weight.iter().enumerate() {
        if w <= 0.0 {
            continue;
        }
        n += 1;
        let q = &mut p[x * 3..x * 3 + 3];
        // numpy's max hands a NaN on; f32::max would drop it
        let top = q.iter().fold(f32::NEG_INFINITY, |a, &v| if a.is_nan() || a > v { a } else { v });
        let keep = 1.0 - w;
        for v in q.iter_mut() {
            *v = *v * keep + top * w;
        }
        if let Some(l) = l.as_deref_mut() {
            l[x] = 0.299 * q[0] + 0.587 * q[1] + 0.114 * q[2];
        }
    }
    n
}
