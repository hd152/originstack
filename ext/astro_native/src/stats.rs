//! Shared order statistics: medians, mean/std, sigma-clipped median.

use crate::*;

/// f32/f64 for `median_inplace`.
pub(crate) trait MedianFloat: Copy + PartialOrd + std::ops::Add<Output = Self> + std::ops::Mul<Output = Self> {
    const NAN: Self;
    const NEG_INFINITY: Self;
    const HALF: Self;
}

impl MedianFloat for f32 {
    const NAN: f32 = f32::NAN;
    const NEG_INFINITY: f32 = f32::NEG_INFINITY;
    const HALF: f32 = 0.5;
}

impl MedianFloat for f64 {
    const NAN: f64 = f64::NAN;
    const NEG_INFINITY: f64 = f64::NEG_INFINITY;
    const HALF: f64 = 0.5;
}

/// Median in the slice's own precision (f32 or f64). Tiny finite slices use
/// insertion-sized sorting; larger slices use quickselect (O(n), vs O(n log
/// n) full sort). Exact order statistics, so values match the numpy/sort-based
/// reference: odd N -> k-th element; even N -> mean of the middle pair. Empty
/// -> NaN.
#[inline]
pub(crate) fn median_inplace<T: MedianFloat>(v: &mut [T]) -> T {
    let n = v.len();
    if n == 0 {
        return T::NAN;
    }
    // Selection has appreciable setup overhead for tiny samples. Keep the
    // general quickselect path for larger stacks and NaN-containing slices.
    if n <= 8 && v.iter().all(|x| x.partial_cmp(x).is_some()) {
        for i in 1..n {
            let value = v[i];
            let mut j = i;
            while j > 0 && v[j - 1] > value {
                v[j] = v[j - 1];
                j -= 1;
            }
            v[j] = value;
        }
        if n % 2 == 1 {
            return v[n / 2];
        }
        return T::HALF * (v[n / 2 - 1] + v[n / 2]);
    }
    let (lo, hi) = select_middle(v);
    if n % 2 == 1 {
        hi
    } else {
        T::HALF * (lo + hi)
    }
}

/// Quickselect to the middle of `v` (non-empty): returns `(lo, hi)`, the
/// (n/2 - 1)-th and n/2-th order statistics for even n, and the same element
/// twice for odd n. Only an even count pays for the scan of the left partition
/// (its maximum; NaN never compares greater, as with the select's comparator).
#[inline]
pub(crate) fn select_middle<T: MedianFloat>(v: &mut [T]) -> (T, T) {
    let n = v.len();
    let mid = n / 2;
    let (_, &mut m, _) =
        v.select_nth_unstable_by(mid, |a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if n % 2 == 1 {
        return (m, m);
    }
    let mut lo = T::NEG_INFINITY;
    for &x in v[..mid].iter() {
        if x > lo {
            lo = x;
        }
    }
    (lo, m)
}

/// Median of an f64 slice that is left untouched; empty -> 0.0 (the caller
/// treats "no samples" as "no offset", unlike `median_inplace`'s NaN).
pub(crate) fn median_f64(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    median_inplace(&mut v.to_vec())
}

/// Median of an f32 slice, returned as f64 and averaged in f64 (the sigma-clip
/// callers compare it against f64 sums, so the even-count mean is not rounded
/// to f32 first, unlike `median_inplace::<f32>`).
#[inline]
pub(crate) fn median_f32_as_f64(v: &mut [f32]) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let (lo, hi) = select_middle(v);
    if v.len() % 2 == 1 {
        hi as f64
    } else {
        0.5 * (lo as f64 + hi as f64)
    }
}

/// Population mean of a slice.
#[inline]
pub(crate) fn mean(v: &[f32]) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    let s: f64 = v.iter().map(|&x| x as f64).sum();
    (s / v.len() as f64) as f32
}

/// Population standard deviation (ddof=0), matching numpy's nanstd default.
#[inline]
pub(crate) fn std_pop(v: &[f32]) -> f32 {
    let n = v.len();
    if n == 0 {
        return f32::NAN;
    }
    let m = mean(v) as f64;
    let var: f64 = v.iter().map(|&x| (x as f64 - m) * (x as f64 - m)).sum::<f64>() / n as f64;
    var.sqrt() as f32
}

/// Sample standard deviation (ddof=1), matching numpy `nanstd(..., ddof=1)`.
#[inline]
pub(crate) fn std_sample(v: &[f32]) -> f32 {
    let n = v.len();
    if n < 2 {
        return 0.0;
    }
    let m = mean(v) as f64;
    let var = v.iter().map(|&x| (x as f64 - m) * (x as f64 - m)).sum::<f64>() / (n as f64 - 1.0);
    var.sqrt() as f32
}

// ---------------------------------------------------------------------------
// Iterative sigma-clipped median (src/debayer.py's _sigma_clipped_median)
// ---------------------------------------------------------------------------
//
// Used by green_equalize (G1/G2 sub-channel balance) and _equalize_bayer_grid
// (per-Bayer-position sky level) -- both call this on quarter-resolution
// strided views (every other row/col), several times per frame, and both
// showed up as a real chunk of Quality+Load's sequential-profile cost.
// f64 throughout (this returns a single scalar, no coefficient-chaining
// precision concern like the wavelet kernel), matching numpy's internal
// promotion for median/std of a float32 input.

/// Iterative sigma-clipped median on f32 storage: every sum/compare is done in
/// f64 (f32 -> f64 is exact), only the buffers are half the size, which is what
/// matters under memory contention.
/// (A two-pass radix-histogram selection was tried in place of the quickselect: exact
/// too, but no faster -- ~6 ms per iteration either way, of which the two sequential
/// f64 sums are a good part and cannot be reordered without changing the bits.)
pub(crate) fn sigma_clipped_median_f32(orig: &[f32], sigma: f64, iters: usize) -> f64 {
    let mut x: Vec<f32> = orig.to_vec();
    let mut scratch: Vec<f32> = Vec::with_capacity(x.len());
    for _ in 0..iters {
        if x.is_empty() {
            break;
        }
        scratch.clear();
        scratch.extend_from_slice(&x);
        let med = median_f32_as_f64(&mut scratch);
        let n = x.len() as f64;
        let m: f64 = x.iter().map(|&v| v as f64).sum::<f64>() / n;
        let std = (x.iter().map(|&v| { let d = v as f64 - m; d * d }).sum::<f64>() / n).sqrt();
        if std < 1e-12 {
            break;
        }
        let thresh = sigma * std;
        x.retain(|&v| (v as f64 - med).abs() < thresh);
    }
    if !x.is_empty() {
        median_f32_as_f64(&mut x)
    } else {
        let mut o = orig.to_vec();
        median_f32_as_f64(&mut o)
    }
}

/// The two middle order statistics (equal for an odd count) of a selection of `0..len`, and
/// how many it holds: `(n, lo, hi)`, or None when it is empty.
///
/// `value(i)` returns `(x, keep)`; no kept `x` may be NaN. Exact, whatever the sample below
/// says: a strided sample brackets the middle, every core counts what lies under the bracket
/// and collects what lies in it, and the select runs on those few percent. When the bracket
/// misses the middle (possible if the sample is unlike the rest) everything is collected.
fn par_middle<F>(len: usize, value: F) -> Option<(usize, f64, f64)>
where
    F: Fn(usize) -> (f64, bool) + Sync,
{
    const SAMPLE: usize = 1 << 14;
    const CHUNK: usize = 1 << 15;
    let cmp = |a: &f64, b: &f64| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal);
    let mut sample: Vec<f64> =
        (0..len).step_by((len / SAMPLE).max(1)).map(&value).filter(|v| v.1).map(|v| v.0).collect();
    sample.sort_unstable_by(cmp);
    let m = sample.len();
    let margin = m / 32; // 8 standard deviations of the sample's middle rank, for 2^14 values
    let everything = (f64::NEG_INFINITY, f64::INFINITY);
    let bracket = if m < 1024 { everything } else { (sample[m / 2 - margin], sample[m / 2 + margin]) };

    for (lo, hi) in [bracket, everything] {
        let parts: Vec<(usize, usize, Vec<f64>)> = (0..len.div_ceil(CHUNK))
            .into_par_iter()
            .map(|c| {
                let range = c * CHUNK..((c + 1) * CHUNK).min(len);
                // branch-free: write every value, advance past the wanted ones
                let mut inside = vec![0f64; range.len() + 1];
                let (mut n, mut below, mut k) = (0usize, 0usize, 0usize);
                for i in range {
                    let (x, keep) = value(i);
                    n += keep as usize;
                    below += (keep & (x < lo)) as usize;
                    inside[k] = x;
                    k += (keep & (x >= lo) & (x <= hi)) as usize;
                }
                inside.truncate(k);
                (n, below, inside)
            })
            .collect();
        let n: usize = parts.iter().map(|p| p.0).sum();
        if n == 0 {
            return None;
        }
        let below: usize = parts.iter().map(|p| p.1).sum();
        let mut inside: Vec<f64> = Vec::with_capacity(parts.iter().map(|p| p.2.len()).sum());
        for p in &parts {
            inside.extend_from_slice(&p.2);
        }
        let (a, b) = ((n - 1) / 2, n / 2);
        if a < below || b >= below + inside.len() {
            continue;
        }
        let (left, &mut upper, _) = inside.select_nth_unstable_by(b - below, cmp);
        let lower = if a == b { upper } else { left.iter().copied().fold(f64::NEG_INFINITY, f64::max) };
        return Some((n, lower, upper));
    }
    None
}

/// `nn_denoise._robust_sigma` of the finite pixels of `data` that `valid` marks (all, without
/// it), and how many there are: 1.4826 x MAD, recomputed `iters` times over the pixels within
/// 3 sigma of the last median. Bit-identical to numpy's medians; nothing is copied out.
#[pyfunction]
#[pyo3(signature = (data, iters, valid=None))]
pub(crate) fn robust_sigma(
    py: Python<'_>,
    data: PyReadonlyArray2<'_, f64>,
    iters: usize,
    valid: Option<PyReadonlyArray2<'_, bool>>,
) -> PyResult<(usize, f64)> {
    let x = data.as_slice()?;
    let ok = valid.as_ref().map(|v| v.as_slice()).transpose()?;
    if ok.is_some_and(|v| v.len() != x.len()) {
        return Err(pyo3::exceptions::PyValueError::new_err("valid must have the shape of data"));
    }
    Ok(py.detach(|| {
        let usable = |i: usize| x[i].is_finite() & ok.is_none_or(|v| v[i]);
        let count = (0..x.len()).into_par_iter().with_min_len(1 << 15).filter(|&i| usable(i)).count();
        // the pixels of this round: those within `reach` of the last round's median
        let (mut centre, mut reach) = (0.0f64, f64::INFINITY);
        let mut s = 0.0f64;
        for it in 0..iters {
            let kept = |i: usize| usable(i) & ((x[i] - centre).abs() < reach);
            let Some((_, a, b)) = par_middle(x.len(), |i| (x[i], kept(i))) else { break };
            let med = 0.5 * (a + b);
            let Some((_, a, b)) = par_middle(x.len(), |i| ((x[i] - med).abs(), kept(i))) else { break };
            s = 1.4826 * (0.5 * (a + b));
            if s <= 0.0 || it + 1 == iters {
                break;
            }
            let near = |i: &usize| usable(*i) & ((x[*i] - med).abs() < 3.0 * s);
            if (0..x.len()).into_par_iter().with_min_len(1 << 15).filter(near).count() < 100 {
                break;
            }
            (centre, reach) = (med, 3.0 * s);
        }
        (count, s.max(1e-12))
    }))
}

#[pyfunction]
pub(crate) fn sigma_clipped_median_native(data: PyReadonlyArray1<'_, f32>, sigma: f64, iters: usize) -> f64 {
    let v: Vec<f32> = data.as_array().iter().copied().collect();
    sigma_clipped_median_f32(&v, sigma, iters)
}

/// `percentile_sorted` of `v` without sorting it: the two order statistics it interpolates
/// come from one selection. Same value; a slice holding NaN is sorted as before. Reorders `v`.
pub(crate) fn percentile_select(v: &mut [f32], p: f64) -> f32 {
    let n = v.len();
    let cmp = |a: &f32, b: &f32| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal);
    if n < 2 || v.iter().any(|x| x.is_nan()) {
        v.sort_by(cmp);
        return percentile_sorted(v, p);
    }
    let rank = (p / 100.0) * (n as f64 - 1.0);
    let k = rank.floor() as usize;
    let (below, &mut hi, _) = v.select_nth_unstable_by((k + 1).min(n - 1), cmp);
    if k + 1 >= n {
        return hi;
    }
    // `below` holds the k + 1 smallest values; its largest is the k-th order statistic
    let lo = below.iter().fold(f32::NEG_INFINITY, |a, &b| if b > a { b } else { a });
    (lo as f64 + (rank - k as f64) * (hi as f64 - lo as f64)) as f32
}
