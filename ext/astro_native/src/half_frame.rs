//! Phase 1 frames as float16 files (`src/frame_store.py` `_HalfFrameArray`).
//!
//! A debayered float32 frame is 12 bytes per pixel and barely compresses: all but the exponent
//! byte is noise. Stored as `float16((v - offset) / scale)` with an offset and a power-of-two
//! scale per channel, it is half the size with no codec, and the conversion is one hardware
//! instruction per eight values (F16C). A sample is rounded by at most 1/4096 of its distance
//! from the channel's median, as in the aligned stack (`HalfFloatStack`).
//!
//! File: magic, (h, w, c) u32, c offsets f32, c scales f32, then h*w*c float16, little-endian.

use crate::*;
use std::fs::File;
use std::io::Write;

const MAGIC: &[u8; 4] = b"OSH1";
/// Values converted per task: 1 MB of float32, so a task's data stays in L2.
const BLOCK: usize = 1 << 18;

fn head_len(c: usize) -> usize {
    16 + 8 * c
}

/// f32 -> IEEE half bits, round to nearest even: what F16C and numpy do.
fn f32_to_f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let mag = b & 0x7fff_ffff;
    if mag > 0x7f80_0000 {
        return sign | 0x7e00 | ((mag >> 13) & 0x3ff) as u16;
    }
    if mag >= 0x477f_f000 {
        return sign | 0x7c00; // rounds past the largest half
    }
    if mag < 0x3880_0000 {
        // subnormal half (or zero): the f32 addition rounds at 2^-24, to even
        let r = f32::from_bits(mag) + 0.5;
        return sign | (r.to_bits() - 0.5f32.to_bits()) as u16;
    }
    let up = (mag >> 13) & 1;
    sign | ((mag - 0x3800_0000 + 0xfff + up) >> 13) as u16
}

/// `out = half((v - off) * inv)` with `off`/`inv` repeating every `8 * c` values.
fn encode(src: &[f32], off: &[f32], inv: &[f32], out: &mut [u16]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("f16c") {
        // SAFETY: the CPU reports both features; the slices have equal lengths (chunked below).
        return unsafe { encode_f16c(src, off, inv, out) };
    }
    for ((s, o), k) in src.iter().zip(out).zip((0..off.len()).cycle()) {
        *o = f32_to_f16_bits((s - off[k]) * inv[k]);
    }
}

/// `out = f32(half) * scale + off`, the inverse of `encode`.
fn decode(src: &[u8], off: &[f32], scale: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("f16c") {
        // SAFETY: as in `encode`.
        return unsafe { decode_f16c(src, off, scale, out) };
    }
    for ((s, o), k) in src.chunks_exact(2).zip(out).zip((0..off.len()).cycle()) {
        *o = f16_bits_to_f32(u16::from_le_bytes([s[0], s[1]])) * scale[k] + off[k];
    }
}

/// # Safety
/// The CPU must support AVX and F16C.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn encode_f16c(src: &[f32], off: &[f32], inv: &[f32], out: &mut [u16]) {
    use std::arch::x86_64::*;
    let n = src.len().min(out.len());
    let (full, period) = (n / 8, off.len());
    for i in 0..full {
        let k = (i * 8) % period;
        // SAFETY: i * 8 + 8 <= n, and k + 8 <= period (a multiple of 8) = off.len() = inv.len().
        unsafe {
            let v = _mm256_sub_ps(_mm256_loadu_ps(src.as_ptr().add(i * 8)), _mm256_loadu_ps(off.as_ptr().add(k)));
            let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_mul_ps(v, _mm256_loadu_ps(inv.as_ptr().add(k))));
            _mm_storeu_si128(out.as_mut_ptr().add(i * 8).cast(), h);
        }
    }
    for i in full * 8..n {
        out[i] = f32_to_f16_bits((src[i] - off[i % period]) * inv[i % period]);
    }
}

/// # Safety
/// The CPU must support AVX and F16C.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn decode_f16c(src: &[u8], off: &[f32], scale: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = (src.len() / 2).min(out.len());
    let (full, period) = (n / 8, off.len());
    for i in 0..full {
        let k = (i * 8) % period;
        // SAFETY: 16 bytes at i * 16 and 8 floats at i * 8 are inside the slices; k as above.
        unsafe {
            let h = _mm256_cvtph_ps(_mm_loadu_si128(src.as_ptr().add(i * 16).cast()));
            let v = _mm256_add_ps(_mm256_mul_ps(h, _mm256_loadu_ps(scale.as_ptr().add(k))), _mm256_loadu_ps(off.as_ptr().add(k)));
            _mm256_storeu_ps(out.as_mut_ptr().add(i * 8), v);
        }
    }
    for i in full * 8..n {
        out[i] = f16_bits_to_f32(u16::from_le_bytes([src[2 * i], src[2 * i + 1]])) * scale[i % period] + off[i % period];
    }
}

/// Largest |v - off| over the finite values, per channel.
#[inline(always)]
fn peaks_body(src: &[f32], c: usize, off: &[f32], peak: &mut [f32]) {
    let mut acc = [[0f32; 8]; 8];
    let mut it = src.chunks_exact(8 * c);
    for px in &mut it {
        for ch in 0..c {
            for l in 0..8 {
                let d = (px[l * c + ch] - off[ch]).abs();
                acc[ch][l] = if d > acc[ch][l] && d < f32::INFINITY { d } else { acc[ch][l] };
            }
        }
    }
    for px in it.remainder().chunks_exact(c) {
        for ch in 0..c {
            let d = (px[ch] - off[ch]).abs();
            acc[ch][0] = if d > acc[ch][0] && d < f32::INFINITY { d } else { acc[ch][0] };
        }
    }
    for ch in 0..c {
        peak[ch] = acc[ch].iter().fold(peak[ch], |a, &b| if b > a { b } else { a });
    }
}

avx2_twin!(fn peaks(src: &[f32], c: usize, off: &[f32], peak: &mut [f32]) => peaks_body);

fn cycle8(v: &[f32]) -> Vec<f32> {
    v.iter().copied().cycle().take(8 * v.len()).collect()
}

/// Write `frame` (H, W, C), C <= 8, to `path` as float16. NaN and infinity survive.
#[pyfunction]
pub(crate) fn write_half_frame(py: Python<'_>, frame: PyReadonlyArray3<'_, f32>, path: std::path::PathBuf) -> PyResult<()> {
    let (h, w, c) = frame.as_array().dim();
    if c == 0 || c > 8 {
        return Err(pyo3::exceptions::PyValueError::new_err("frame needs 1 to 8 channels"));
    }
    let v = frame.as_slice().map_err(|_| pyo3::exceptions::PyValueError::new_err("frame must be C-contiguous"))?;
    py.detach(|| -> std::io::Result<()> {
        let off: Vec<f32> = (0..c)
            .map(|ch| {
                let mut s: Vec<f32> = (0..h)
                    .step_by(16)
                    .flat_map(|y| (0..w).step_by(16).map(move |x| (y * w + x) * c + ch))
                    .map(|i| v[i])
                    .filter(|x| x.is_finite())
                    .collect();
                if s.is_empty() { 0.0 } else { median_inplace(&mut s) }
            })
            .collect();
        let block = BLOCK / (8 * c) * (8 * c);
        let peak = v
            .par_chunks(block)
            .map(|b| {
                let mut p = vec![0f32; c];
                peaks(b, c, &off, &mut p);
                p
            })
            .reduce(|| vec![0f32; c], |a, b| a.iter().zip(&b).map(|(x, y)| x.max(*y)).collect());
        // the largest sample lands in [8192, 16384): float16 reaches 65504
        let exp = peak.iter().map(|&p| if p > 0.0 { (p / 16384.0).log2().ceil().clamp(-100.0, 100.0) as i32 } else { 0 });
        let scale: Vec<f32> = exp.map(|e| 2f32.powi(e)).collect();
        let mut head = Vec::with_capacity(head_len(c));
        head.extend_from_slice(MAGIC);
        for n in [h, w, c] {
            head.extend_from_slice(&(n as u32).to_le_bytes());
        }
        for x in off.iter().chain(&scale) {
            head.extend_from_slice(&x.to_le_bytes());
        }
        let (off8, inv8) = (cycle8(&off), cycle8(&scale.iter().map(|s| 1.0 / s).collect::<Vec<_>>()));
        let mut file = File::create(&path)?;
        file.write_all(&head)?;
        let threads = rayon::current_num_threads();
        let mut bufs: Vec<Vec<u16>> = (0..threads).map(|_| vec![0u16; block]).collect();
        for group in v.chunks(block * threads) {
            bufs.par_iter_mut().zip(group.par_chunks(block)).for_each(|(o, s)| encode(s, &off8, &inv8, o));
            for (o, s) in bufs.iter().zip(group.chunks(block)) {
                #[cfg(target_endian = "big")]
                compile_error!("the frame file is little-endian");
                // SAFETY: u16 has no padding and any byte view of it is valid.
                file.write_all(unsafe { std::slice::from_raw_parts(o.as_ptr().cast::<u8>(), s.len() * 2) })?;
            }
        }
        Ok(())
    })
    .map_err(|e| pyo3::exceptions::PyOSError::new_err(e.to_string()))
}

fn read_at(file: &File, mut buf: &mut [u8], mut at: u64) -> std::io::Result<()> {
    while !buf.is_empty() {
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(file, buf, at)?;
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(file, buf, at)?;
        if n == 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "frame file is truncated"));
        }
        buf = &mut buf[n..];
        at += n as u64;
    }
    Ok(())
}

/// Read rows `r0..r0 + out.shape[0]` of a frame written by `write_half_frame` into `out`.
#[pyfunction]
#[pyo3(signature = (path, out, r0=0))]
pub(crate) fn read_half_frame(py: Python<'_>, path: std::path::PathBuf, mut out: PyReadwriteArray3<'_, f32>, r0: usize) -> PyResult<()> {
    let (rows, w, c) = out.as_array().dim();
    let o = out.as_slice_mut().map_err(|_| pyo3::exceptions::PyValueError::new_err("out must be C-contiguous"))?;
    py.detach(|| -> std::io::Result<()> {
        let bad = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
        let file = File::open(&path)?;
        let mut head = vec![0u8; head_len(c)];
        read_at(&file, &mut head, 0)?;
        let u = |i: usize| u32::from_le_bytes(head[i..i + 4].try_into().unwrap()) as usize;
        if &head[..4] != MAGIC || u(8) != w || u(12) != c || r0 + rows > u(4) {
            return Err(bad("not a frame of this shape"));
        }
        let f = |i: usize| f32::from_le_bytes(head[16 + 4 * i..20 + 4 * i].try_into().unwrap());
        let off = cycle8(&(0..c).map(f).collect::<Vec<_>>());
        let scale = cycle8(&(c..2 * c).map(f).collect::<Vec<_>>());
        let block = BLOCK / (8 * c) * (8 * c);
        let start = head_len(c) + r0 * w * c * 2;
        o.par_chunks_mut(block).enumerate().try_for_each_init(
            || vec![0u8; block * 2],
            |buf, (i, dst)| {
                let raw = &mut buf[..dst.len() * 2];
                read_at(&file, raw, (start + i * block * 2) as u64)?;
                decode(raw, &off, &scale, dst);
                Ok(())
            },
        )
    })
    .map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => pyo3::exceptions::PyFileNotFoundError::new_err(format!("{}: {e}", path.display())),
        _ => pyo3::exceptions::PyOSError::new_err(format!("{}: {e}", path.display())),
    })
}
