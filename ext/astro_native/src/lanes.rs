//! Per-pixel order statistics for eight pixels at a time (the combines' fast path).
//!
//! A stack combine needs, per pixel-channel, the median and MAD of N samples, a few times over.
//! Quickselect does that one pixel at a time with an unpredictable branch per sample (~20 ns per
//! sample and iteration). Here the N samples of eight neighbouring pixels are the eight lanes of
//! N vectors, and one Batcher odd-even merge network sorts all eight columns together: every
//! step is a branchless min/max, the same for all lanes. After that a clipping iteration is
//! cheap, because clipping removes the samples furthest from the centre: the survivors are
//! always a contiguous range of the sorted column, so the median is a lookup and the MAD a
//! binary search over the two sides of it (`clip_sorted`).
//!
//! Results are bit-identical to the scalar `combine::sigma_clip_mask_fast` path: a median or MAD
//! is an exact order statistic however it is found, the f32 arithmetic on it is the same, and
//! sums over samples are taken in frame order. The one exception is the sign of a zero median of
//! samples that mix +0 and -0, which depends on the selection order in either path. (A *scalar*
//! sort per pixel was tried in 2026-10 and was slower than quickselect; the gain here is the
//! eight lanes, not the sort.)

use crate::*;

/// Pixels per vector.
pub(crate) const LN: usize = 8;

/// One sample of eight neighbouring pixels.
#[derive(Clone, Copy)]
#[repr(C, align(32))]
pub(crate) struct L8(pub(crate) [f32; LN]);

pub(crate) const L8_ZERO: L8 = L8([0.0; LN]);

/// Finite samples beyond this magnitude, and infinities, take the scalar path: a centre or a
/// deviation could overflow there, which the scalar path treats by its own rules.
const HUGE: f32 = 1e30;

/// Batcher's merge exchange (Knuth, TAOCP vol. 3, algorithm 5.2.2M) for `n` elements, any
/// length: calls `$stage(p, r, d)` for each stage, whose independent compare-exchanges are
/// `(i, i + d)` for every `i < n - d` with `i & p == r` -- runs of `p` consecutive indexes from
/// `r`, `2 p` apart, with `d >= p`.
macro_rules! merge_exchange {
    ($n:expr, $stage:expr) => {{
        let n: usize = $n;
        if n >= 2 {
            let top = 1usize << (usize::BITS - (n - 1).leading_zeros() - 1);
            let mut p = top;
            while p > 0 {
                let (mut q, mut r, mut d) = (top, 0usize, p);
                loop {
                    $stage(p, r, d);
                    if q == p {
                        break;
                    }
                    d = q - p;
                    q >>= 1;
                    r = p;
                }
                p >>= 1;
            }
        }
    }};
}

/// Sort every lane of `v` ascending (no NaN).
pub(crate) fn sort_lanes(v: &mut [L8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU reports AVX2, the only requirement of `sort_lanes_avx2`.
            return unsafe { sort_lanes_avx2(v) };
        }
    }
    sort_lanes_portable(v)
}

pub(crate) fn sort_lanes_portable(v: &mut [L8]) {
    let n = v.len();
    merge_exchange!(n, |p: usize, r: usize, d: usize| {
        for base in (r..n.saturating_sub(d)).step_by(2 * p) {
            for i in base..(base + p).min(n - d) {
                let (x, y) = (v[i].0, v[i + d].0);
                for l in 0..LN {
                    v[i].0[l] = if y[l] < x[l] { y[l] } else { x[l] };
                    v[i + d].0[l] = if x[l] > y[l] { x[l] } else { y[l] };
                }
            }
        }
    });
}

/// `sort_lanes_portable` with explicit min/max: left to itself LLVM stores the smaller value
/// with `vmaskmovps`, which is microcoded on AMD (the sort was ten times slower). Half of all
/// compare-exchanges are in runs of one or two, so short runs are unrolled.
///
/// # Safety
/// The CPU must support AVX2 (check `is_x86_feature_detected!("avx2")` first).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sort_lanes_avx2(v: &mut [L8]) {
    use std::arch::x86_64::*;

    /// # Safety
    /// AVX2; `a` and `b` point at two different vectors of one slice.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn cx(a: *mut L8, b: *mut L8) {
        // SAFETY: an `L8` is eight f32 aligned to 32 bytes; validity is the caller's promise.
        unsafe {
            let p = _mm256_load_ps(a.cast::<f32>());
            let q = _mm256_load_ps(b.cast::<f32>());
            _mm256_store_ps(a.cast::<f32>(), _mm256_min_ps(q, p));
            _mm256_store_ps(b.cast::<f32>(), _mm256_max_ps(p, q));
        }
    }

    /// One stage of runs of `P`.
    ///
    /// # Safety
    /// AVX2; `v` points at `n` vectors and `d > 0`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn runs<const P: usize>(v: *mut L8, n: usize, r: usize, d: usize) {
        let mut base = r;
        // SAFETY: every index is below n, by the loop conditions.
        unsafe {
            while base + d + P <= n {
                for i in 0..P {
                    cx(v.add(base + i), v.add(base + i + d));
                }
                base += 2 * P;
            }
            while base + d < n && base & P == r {
                cx(v.add(base), v.add(base + d));
                base += 1;
            }
        }
    }

    let (ptr, n) = (v.as_mut_ptr(), v.len());
    merge_exchange!(n, |p: usize, r: usize, d: usize| {
        // SAFETY: AVX2 is this function's requirement; ptr/n are the slice's own.
        unsafe {
            match p {
                1 => runs::<1>(ptr, n, r, d),
                2 => runs::<2>(ptr, n, r, d),
                4 => runs::<4>(ptr, n, r, d),
                8 => runs::<8>(ptr, n, r, d),
                _ => {
                    let mut base = r;
                    while base + d < n {
                        for i in base..(base + p).min(n - d) {
                            cx(ptr.add(i), ptr.add(i + d));
                        }
                        base += 2 * p;
                    }
                }
            }
        }
    });
}

/// Copy `src` to `dst` with NaN replaced by +inf (so it sorts last), counting NaN per lane.
#[inline(always)]
fn load_for_sort(src: &[L8], dst: &mut [L8]) -> [u32; LN] {
    let mut nan = [0u32; LN];
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        for l in 0..LN {
            let v = s.0[l];
            let bad = v.is_nan();
            d.0[l] = if bad { f32::INFINITY } else { v };
            nan[l] += bad as u32;
        }
    }
    nan
}

/// Median of the deviations `|x - c|` over the sorted range `lo..hi` of lane `l`, where `c` is
/// that range's median. Left of the middle the deviations fall towards it, right of it they
/// rise, so the middle order statistics of the two ascending runs come from a binary search for
/// how many of the smallest `k + 1` lie on the left. An even count averages in f32, as
/// `median_inplace` does.
#[inline(always)]
fn mad_sorted(s: &[L8], l: usize, lo: usize, hi: usize, c: f32) -> f32 {
    let cnt = hi - lo;
    let nl = cnt / 2;
    let nr = cnt - nl;
    let mid = lo + nl;
    let left = |i: usize| (s[mid - 1 - i].0[l] - c).abs();
    let right = |i: usize| (s[mid + i].0[l] - c).abs();
    let k = cnt / 2;
    let (mut a, mut b) = ((k + 1).saturating_sub(nr), (k + 1).min(nl));
    while a < b {
        let i = (a + b) / 2;
        if left(i) >= right(k - i) {
            b = i;
        } else {
            a = i + 1;
        }
    }
    // the k + 1 smallest are left(0..a) and right(0..k + 1 - a)
    let nright = k + 1 - a;
    let tl = if a > 0 { left(a - 1) } else { -1.0 };
    let tr = if nright > 0 { right(nright - 1) } else { -1.0 };
    if cnt % 2 == 1 {
        return if tl > tr { tl } else { tr };
    }
    let (kth, prev) = if tl > tr {
        (tl, if a > 1 { left(a - 2).max(tr) } else { tr })
    } else {
        (tr, if nright > 1 { right(nright - 2).max(tl) } else { tl })
    };
    0.5 * (prev + kth)
}

/// Median of the sorted range `lo..hi` (non-empty) of lane `l`.
#[inline(always)]
fn median_sorted(s: &[L8], l: usize, lo: usize, hi: usize) -> f32 {
    let cnt = hi - lo;
    let m = lo + cnt / 2;
    if cnt % 2 == 1 {
        s[m].0[l]
    } else {
        0.5 * (s[m - 1].0[l] + s[m].0[l])
    }
}

/// `combine::center_spread(.., use_mad = true)` of lane `l`'s sorted range: `(median, 1.4826 *
/// MAD)`, with the population std in place of a zero MAD. That std is a frame-order f64 sum, so
/// it gathers the lane's samples from the unsorted `src`.
#[inline(always)]
fn center_spread_sorted(src: &[L8], s: &[L8], l: usize, lo: usize, hi: usize, scratch: &mut Vec<f32>) -> (f32, f32) {
    let c = median_sorted(s, l, lo, hi);
    let mut spread = mad_sorted(s, l, lo, hi, c) * 1.4826;
    if spread < 1e-12 {
        let (vlo, vhi) = (s[lo].0[l], s[hi - 1].0[l]);
        if vlo == vhi {
            return (c, 0.0); // equal samples: their std is exactly 0
        }
        scratch.clear();
        scratch.extend(src.iter().map(|v| v.0[l]).filter(|&v| v >= vlo && v <= vhi));
        spread = std_pop(scratch);
    }
    (c, spread)
}

/// `combine::sigma_clip_mask_fast` on lane `l`'s sorted column: the surviving range out of the
/// first `m` (non-NaN) entries.
#[inline(always)]
fn clip_sorted(src: &[L8], s: &[L8], l: usize, m: usize, sigma: f32, iters: usize, scratch: &mut Vec<f32>) -> (usize, usize) {
    let (mut lo, mut hi) = (0usize, m);
    for _ in 0..iters {
        if lo == hi {
            break;
        }
        let (c, spread) = center_spread_sorted(src, s, l, lo, hi, scratch);
        let thresh = sigma * spread;
        let (mut a, mut b) = (lo, hi);
        while a < b && (s[a].0[l] - c).abs() > thresh {
            a += 1;
        }
        while b > a && (s[b - 1].0[l] - c).abs() > thresh {
            b -= 1;
        }
        if a == b || (a == lo && b == hi) {
            break; // nothing would survive (the current set stays), or nothing rejected
        }
        lo = a;
        hi = b;
    }
    (lo, hi)
}

/// Sort `src`'s lanes into `srt` and clip each. Returns the surviving value range per lane
/// (`v >= lo && v <= hi` is then the survivor test: samples of equal value survive or go
/// together, and NaN fails it), or None when a lane holds an infinite or huge sample.
#[inline(always)]
fn clip_group(src: &[L8], srt: &mut [L8], sigma: f32, iters: usize, scratch: &mut Vec<f32>) -> Option<(L8, L8)> {
    let n = src.len();
    let nan = load_for_sort(src, srt);
    sort_lanes(srt);
    let (mut vlo, mut vhi) = (L8([f32::INFINITY; LN]), L8([f32::NEG_INFINITY; LN]));
    for l in 0..LN {
        let m = n - nan[l] as usize;
        if m == 0 {
            continue;
        }
        if srt[0].0[l] < -HUGE || srt[m - 1].0[l] > HUGE {
            return None;
        }
        let (lo, hi) = clip_sorted(src, srt, l, m, sigma, iters, scratch);
        vlo.0[l] = srt[lo].0[l];
        vhi.0[l] = srt[hi - 1].0[l];
    }
    Some((vlo, vhi))
}

/// Eight pixel-channels of `combine::combine_pixel` with `use_mad`: MAD sigma-clip, then the
/// (weighted) mean of the survivors, or with `winsorize` of all samples clipped to the final
/// bounds. False (nothing written) when the group needs the scalar path.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn clip_mean_body(src: &[L8], srt: &mut [L8], weights: Option<&[f32]>, sigma: f32, iters: usize, winsorize: bool,
                  scratch: &mut Vec<f32>, out: &mut L8) -> bool {
    if winsorize {
        return winsor_mean(src, srt, weights, sigma, iters, scratch, out);
    }
    let Some((vlo, vhi)) = clip_group(src, srt, sigma, iters, scratch) else {
        return false;
    };
    let (mut acc, mut wsum) = ([0f64; LN], [0f64; LN]);
    for (k, s) in src.iter().enumerate() {
        let w = weights.map_or(1.0, |w| w[k] as f64);
        for l in 0..LN {
            let v = s.0[l];
            let keep = v >= vlo.0[l] && v <= vhi.0[l];
            // v * 1.0 is v, so one expression serves both the weighted and the plain mean
            acc[l] += if keep { v as f64 * w } else { 0.0 };
            wsum[l] += if keep { w } else { 0.0 };
        }
    }
    for l in 0..LN {
        out.0[l] = if wsum[l] == 0.0 { 0.0 } else { (acc[l] / wsum[l]) as f32 };
    }
    true
}

/// `clip_mean_body`'s winsorized variant.
#[inline(always)]
fn winsor_mean(src: &[L8], srt: &mut [L8], weights: Option<&[f32]>, sigma: f32, iters: usize,
               scratch: &mut Vec<f32>, out: &mut L8) -> bool {
    let n = src.len();
    let nan = load_for_sort(src, srt);
    sort_lanes(srt);
    let (mut blo, mut bhi) = ([0f32; LN], [0f32; LN]);
    for l in 0..LN {
        let m = n - nan[l] as usize;
        let (c, mut spread) = if m == 0 {
            (0.0, 1e-12)
        } else {
            if srt[0].0[l] < -HUGE || srt[m - 1].0[l] > HUGE {
                return false;
            }
            let (lo, hi) = clip_sorted(src, srt, l, m, sigma, iters, scratch);
            center_spread_sorted(src, srt, l, lo, hi, scratch)
        };
        if spread < 1e-12 {
            spread = 1e-12;
        }
        blo[l] = c - sigma * spread;
        bhi[l] = c + sigma * spread;
    }
    let (mut acc, mut wsum) = ([0f64; LN], [0f64; LN]);
    for (k, s) in src.iter().enumerate() {
        let w = weights.map_or(1.0, |w| w[k] as f64);
        for l in 0..LN {
            let v = s.0[l];
            let ok = !v.is_nan();
            // f32::clamp's own comparisons
            let t = if v < blo[l] { blo[l] } else { v };
            let t = if t > bhi[l] { bhi[l] } else { t };
            acc[l] += if ok { t as f64 * w } else { 0.0 };
            wsum[l] += if ok { w } else { 0.0 };
        }
    }
    for l in 0..LN {
        out.0[l] = if wsum[l] == 0.0 { 0.0 } else { (acc[l] / wsum[l]) as f32 };
    }
    true
}

avx2_twin!(pub(crate) fn clip_mean_lanes(src: &[L8], srt: &mut [L8], weights: Option<&[f32]>, sigma: f32, iters: usize, winsorize: bool, scratch: &mut Vec<f32>, out: &mut L8) -> bool => clip_mean_body);

/// Median of eight pixel-channels; false when one holds a NaN.
#[inline(always)]
fn median_body(src: &[L8], srt: &mut [L8], out: &mut L8) -> bool {
    let nan = load_for_sort(src, srt);
    if nan.iter().any(|&k| k > 0) {
        return false;
    }
    sort_lanes(srt);
    for l in 0..LN {
        out.0[l] = median_sorted(srt, l, 0, src.len());
    }
    true
}

avx2_twin!(pub(crate) fn median_lanes(src: &[L8], srt: &mut [L8], out: &mut L8) -> bool => median_body);

/// Patch-grid weights of eight pixels of one row: `cells[l]` is pixel `l`'s grid column as an
/// offset into `corners` (which holds four corner values per grid column and frame).
pub(crate) struct PatchLanes<'a> {
    pub(crate) corners: &'a [[f32; 4]],
    pub(crate) cells: [usize; LN],
    pub(crate) fx: [f32; LN],
    pub(crate) fy: f32,
}

/// Eight pixels (all `c` channels) of the fused patch-weighted combine: per channel a MAD
/// sigma-clip, then the mean weighted by patch quality x frame weight x (1 - rejected channel
/// fraction). `src` holds `c` runs of N vectors; `qfull` the N x 8 weights when there is no
/// patch grid. Same arithmetic and frame order as the scalar loop in
/// `patch_weighted_sigma_combine_impl`. False when the group needs that loop.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn patch_group_body(src: &[L8], srt: &mut [L8], c: usize, sigma: f32, iters: usize, patch: Option<&PatchLanes<'_>>,
                    qfull: &[L8], gw64: &[f64], scratch: &mut Vec<f32>, out: &mut [L8; 8]) -> bool {
    let n = gw64.len();
    let inv_c = 1.0f64 / c as f64;
    let (mut vlo, mut vhi) = ([L8_ZERO; 8], [L8_ZERO; 8]);
    for ch in 0..c {
        match clip_group(&src[ch * n..(ch + 1) * n], srt, sigma, iters, scratch) {
            Some((a, b)) => {
                vlo[ch] = a;
                vhi[ch] = b;
            }
            None => return false,
        }
    }
    let same_cell = patch.is_some_and(|p| p.cells.iter().all(|&g| g == p.cells[0]));
    let mut acc = [[0f64; LN]; 8];
    let mut wsum = [0f64; LN];
    for f in 0..n {
        let mut rej = [0i32; LN];
        for ch in 0..c {
            let v = &src[ch * n + f].0;
            for l in 0..LN {
                rej[l] += !(v[l] >= vlo[ch].0[l] && v[l] <= vhi[ch].0[l]) as i32;
            }
        }
        let mut qwt = [0f32; LN];
        match patch {
            Some(p) => {
                let mut q = [[0f32; LN]; 4];
                if same_cell {
                    let t = p.corners[p.cells[0] + f];
                    for j in 0..4 {
                        q[j] = [t[j]; LN];
                    }
                } else {
                    for l in 0..LN {
                        let t = p.corners[p.cells[l] + f];
                        for j in 0..4 {
                            q[j][l] = t[j];
                        }
                    }
                }
                for l in 0..LN {
                    let top = q[0][l] + (q[1][l] - q[0][l]) * p.fx[l];
                    let bot = q[2][l] + (q[3][l] - q[2][l]) * p.fx[l];
                    qwt[l] = top + (bot - top) * p.fy;
                }
            }
            None => qwt = qfull[f].0,
        }
        let mut wt = [0f64; LN];
        for l in 0..LN {
            wt[l] = qwt[l] as f64 * gw64[f] * (1.0 - rej[l] as f64 * inv_c);
            wsum[l] += wt[l];
        }
        for ch in 0..c {
            let v = &src[ch * n + f].0;
            for l in 0..LN {
                // the scalar loop skips zero weights, so a NaN sample must not reach the sum
                let t = wt[l] * v[l] as f64;
                acc[ch][l] += if wt[l] == 0.0 { 0.0 } else { t };
            }
        }
    }
    for l in 0..LN {
        let denom = if wsum[l] > 1e-12 { wsum[l] } else { 1e-12 };
        for ch in 0..c {
            out[ch].0[l] = (acc[ch][l] / denom) as f32;
        }
    }
    true
}

avx2_twin!(pub(crate) fn patch_group_lanes(src: &[L8], srt: &mut [L8], c: usize, sigma: f32, iters: usize, patch: Option<&PatchLanes<'_>>, qfull: &[L8], gw64: &[f64], scratch: &mut Vec<f32>, out: &mut [L8; 8]) -> bool => patch_group_body);

/// Copy one frame's `t` pixels of `c` interleaved channels into vector `k` of each group:
/// group `g`, channel `ch` starts at `(g * c + ch) * n`. A last partial group repeats its last
/// pixel (the caller drops those lanes).
#[inline(always)]
fn gather_body(src: &[f32], c: usize, t: usize, n: usize, k: usize, block: &mut [L8]) {
    let full = t / LN;
    if c == 3 {
        for g in 0..full {
            let s: &[f32; 24] = src[g * 24..g * 24 + 24].try_into().unwrap();
            let (mut a, mut b, mut d) = (L8_ZERO, L8_ZERO, L8_ZERO);
            for l in 0..LN {
                a.0[l] = s[3 * l];
                b.0[l] = s[3 * l + 1];
                d.0[l] = s[3 * l + 2];
            }
            block[g * 3 * n + k] = a;
            block[(g * 3 + 1) * n + k] = b;
            block[(g * 3 + 2) * n + k] = d;
        }
    } else {
        for g in 0..full {
            for ch in 0..c {
                for l in 0..LN {
                    block[(g * c + ch) * n + k].0[l] = src[(g * LN + l) * c + ch];
                }
            }
        }
    }
    if full * LN < t {
        for ch in 0..c {
            for l in 0..LN {
                block[(full * c + ch) * n + k].0[l] = src[(full * LN + l).min(t - 1) * c + ch];
            }
        }
    }
}

avx2_twin!(pub(crate) fn gather_lanes(src: &[f32], c: usize, t: usize, n: usize, k: usize, block: &mut [L8]) => gather_body);

/// Groups of eight pixels gathered at a time: enough for a few cache lines per frame read,
/// small enough that the block stays in L2.
#[inline]
pub(crate) fn lane_groups(n: usize, c: usize) -> usize {
    (65536 / (n * c * LN).max(1)).clamp(2, 32)
}

/// Row-parallel driver over the pixel-channels of a contiguous (N, H, row_len) stack, eight at
/// a time: `lanes(state, src, srt, out)` combines a group, and where it returns false
/// `scalar(state, samples)` combines each of its pixels from their N samples in frame order.
pub(crate) fn row_parallel_lanes<S, Init, Lanes, Scalar>(
    data: &[f32],
    h: usize,
    row_len: usize,
    n: usize,
    init: Init,
    lanes: Lanes,
    scalar: Scalar,
) -> Vec<f32>
where
    Init: Fn() -> S + Sync,
    Lanes: Fn(&mut S, &[L8], &mut [L8], &mut L8) -> bool + Sync,
    Scalar: Fn(&mut S, &[f32]) -> f32 + Sync,
{
    let mut out = vec![0f32; h * row_len];
    if row_len == 0 || n == 0 {
        return out;
    }
    let frame_len = h * row_len;
    let groups = lane_groups(n, 1);
    let min_rows = (h / (rayon::current_num_threads().max(1) * 4)).max(1);
    out.par_chunks_mut(row_len).enumerate().with_min_len(min_rows).for_each_init(
        || (init(), vec![L8_ZERO; groups * n], vec![L8_ZERO; n], vec![0f32; n]),
        |(state, block, srt, one), (row, out_row)| {
            for (ti, oseg) in out_row.chunks_mut(groups * LN).enumerate() {
                let t = oseg.len();
                let base = row * row_len + ti * groups * LN;
                for k in 0..n {
                    gather_lanes(&data[k * frame_len + base..][..t], 1, t, n, k, block);
                }
                for (g, o) in oseg.chunks_mut(LN).enumerate() {
                    let src = &block[g * n..(g + 1) * n];
                    let mut r = L8_ZERO;
                    if !lanes(state, src, srt, &mut r) {
                        for l in 0..o.len() {
                            for (d, s) in one.iter_mut().zip(src) {
                                *d = s.0[l];
                            }
                            r.0[l] = scalar(state, one);
                        }
                    }
                    o.copy_from_slice(&r.0[..o.len()]);
                }
            }
        },
    );
    out
}
