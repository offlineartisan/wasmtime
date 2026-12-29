//! Accelerated UTF-16 / UTF-8 / Latin-1 string transcoding kernels for the
//! Component Model canonical ABI.
//!
//! Component linear memories always store UTF-16 code units in little-endian
//! byte order regardless of host endianness. On little-endian x86-64 (SSE2
//! baseline, optional runtime AVX2 when `std` is enabled) and little-endian
//! aarch64 (NEON), these helpers vectorize validation, widening, and narrowing
//! while keeping a portable endian-aware scalar fallback for tails and other
//! targets.

use crate::prelude::*;

/// Mask selecting non-Latin-1 bits (`u >= 0x100`) in a UTF-16 code unit.
const NON_LATIN1_MASK: u16 = 0xFF00;
/// Mask selecting non-ASCII bits (`u >= 0x80`) in a UTF-16 code unit.
const NON_ASCII_MASK: u16 = 0xFF80;

/// Transcodes little-endian UTF-16 from `src` to `dst`, validating surrogate
/// pairs and returning whether every code point fits in Latin-1 (`<= 0xFF`).
pub(super) fn run_utf16_to_utf16(src: &[u16], dst: &mut [u16]) -> Result<bool> {
    if src.len() < 8 || dst.len() < src.len() {
        return run_utf16_to_utf16_scalar(src, dst);
    }

    #[cfg(target_arch = "x86_64")]
    {
        if src.len() >= 16 && has_avx2() {
            // SAFETY: `has_avx2()` confirmed AVX2 support at compile time or
            // runtime, and `dst.len() >= src.len()` was checked above.
            return unsafe { run_utf16_to_utf16_avx2(src, dst) };
        }
        #[cfg(target_feature = "sse2")]
        {
            // SAFETY: SSE2 is enabled at compile time, and
            // `dst.len() >= src.len()` was checked above.
            return unsafe { run_utf16_to_utf16_sse2(src, dst) };
        }
    }

    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    ))]
    {
        // SAFETY: NEON is enabled at compile time on little-endian aarch64,
        // and `dst.len() >= src.len()` was checked above.
        return unsafe { run_utf16_to_utf16_neon(src, dst) };
    }

    #[allow(
        unreachable_code,
        reason = "fallback for targets without compile-time SIMD"
    )]
    run_utf16_to_utf16_scalar(src, dst)
}

/// Validates and transcodes UTF-8 `src` into little-endian UTF-16 `dst`,
/// returning the number of `u16` code units written.
pub(super) fn run_utf8_to_utf16(src: &[u8], dst: &mut [u16]) -> Result<usize> {
    // Every valid UTF-8 sequence encodes to at most as many UTF-16 code units
    // as UTF-8 bytes (`1->1`, `2->1`, `3->1`, `4->2`). Fall back to the exact
    // truncating loop if a caller ever passes a shorter destination slice.
    if dst.len() < src.len() {
        let s = core::str::from_utf8(src).map_err(|_| format_err!("invalid utf8 encoding"))?;
        let mut amt = 0;
        for (unit, out) in s.encode_utf16().zip(dst) {
            *out = unit.to_le();
            amt += 1;
        }
        return Ok(amt);
    }

    run_utf8_to_utf16_fast(src, dst)
}

/// Validates and transcodes little-endian UTF-16 `src` into UTF-8 `dst`.
///
/// When `first_pass` is true, stops before the first valid non-ASCII code point
/// (`>= U+0080`). Validation of the next UTF-16 code unit/pair always occurs
/// before checking `first_pass` or remaining `dst` capacity, matching
/// `core::char::decode_utf16`.
///
/// Returns `(src_read, dst_written)` and never modifies `dst[dst_written..]`.
#[allow(
    clippy::cast_possible_truncation,
    reason = "all encoded UTF-8 bytes are bounded to 0..=0xFF by branch guards and bitmasks"
)]
pub(super) fn run_utf16_to_utf8(
    src: &[u16],
    dst: &mut [u8],
    first_pass: bool,
) -> Result<(usize, usize)> {
    let mut s = narrow_utf16_prefix::<NON_ASCII_MASK>(src, dst);
    let mut d = s;

    while s < src.len() {
        let u = u16::from_le(src[s]);
        if u < 0x80 {
            if d == dst.len() {
                break;
            }
            if src.len() - s >= 16
                && dst.len() - d >= 16
                && u16::from_le(src[s + 7]) < 0x80
                && u16::from_le(src[s + 15]) < 0x80
            {
                let adv = narrow_utf16_prefix::<NON_ASCII_MASK>(&src[s..], &mut dst[d..]);
                s += adv;
                d += adv;
                continue;
            }
            dst[d] = u as u8;
            s += 1;
            d += 1;
        } else if (u & 0xF800) == 0xD800 {
            // Surrogate code unit: validate before checking `first_pass` or
            // destination capacity.
            if u >= 0xDC00 || s + 1 >= src.len() {
                bail!("invalid utf16 encoding");
            }
            let low = u16::from_le(src[s + 1]);
            if (low & 0xFC00) != 0xDC00 {
                bail!("invalid utf16 encoding");
            }
            if first_pass || dst.len() - d < 4 {
                break;
            }
            let cp = 0x10000 + ((u32::from(u) - 0xD800) << 10) + (u32::from(low) - 0xDC00);
            dst[d] = (0xF0 | (cp >> 18)) as u8;
            dst[d + 1] = (0x80 | ((cp >> 12) & 0x3F)) as u8;
            dst[d + 2] = (0x80 | ((cp >> 6) & 0x3F)) as u8;
            dst[d + 3] = (0x80 | (cp & 0x3F)) as u8;
            s += 2;
            d += 4;
        } else {
            if first_pass {
                break;
            }
            if u < 0x800 {
                if dst.len() - d < 2 {
                    break;
                }
                dst[d] = (0xC0 | (u >> 6)) as u8;
                dst[d + 1] = (0x80 | (u & 0x3F)) as u8;
                s += 1;
                d += 2;
            } else {
                if dst.len() - d < 3 {
                    break;
                }
                dst[d] = (0xE0 | (u >> 12)) as u8;
                dst[d + 1] = (0x80 | ((u >> 6) & 0x3F)) as u8;
                dst[d + 2] = (0x80 | (u & 0x3F)) as u8;
                s += 1;
                d += 3;
            }
        }
    }

    Ok((s, d))
}

/// Narrows the maximal prefix of little-endian UTF-16 `src` fitting in Latin-1
/// (`<= 0xFF`) into `dst`, returning the number of units converted and leaving
/// `dst[size..]` untouched.
pub(super) fn run_utf16_to_latin1(src: &[u16], dst: &mut [u8]) -> usize {
    narrow_utf16_prefix::<NON_LATIN1_MASK>(src, dst)
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    #[cfg(target_feature = "avx2")]
    {
        true
    }
    #[cfg(all(not(target_feature = "avx2"), feature = "std"))]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(all(not(target_feature = "avx2"), not(feature = "std")))]
    {
        false
    }
}

// ============================================================================
// UTF-16 -> UTF-16 validation + copy + Latin-1 check
// ============================================================================

fn run_utf16_to_utf16_scalar(src: &[u16], dst: &mut [u16]) -> Result<bool> {
    let mut i = 0;
    let mut all_latin1 = true;
    let n = src.len();
    while i < n {
        let u = u16::from_le(src[i]);
        if (u & 0xF800) == 0xD800 {
            if u >= 0xDC00 || i + 1 >= n {
                bail!("invalid utf16 encoding");
            }
            let low = u16::from_le(src[i + 1]);
            if (low & 0xFC00) != 0xDC00 {
                bail!("invalid utf16 encoding");
            }
            dst[i] = src[i];
            dst[i + 1] = src[i + 1];
            all_latin1 = false;
            i += 2;
        } else {
            if u > 0xFF {
                all_latin1 = false;
            }
            dst[i] = src[i];
            i += 1;
        }
    }
    Ok(all_latin1)
}

fn run_utf16_to_utf16_tail(src: &[u16], dst: &mut [u16], mut all_latin1: bool) -> Result<bool> {
    let tail_l1 = run_utf16_to_utf16_scalar(src, dst)?;
    all_latin1 &= tail_l1;
    Ok(all_latin1)
}

/// Validates and copies 16-unit chunks with AVX2.
///
/// # Safety
///
/// Caller must ensure AVX2 is supported on the current CPU and
/// `dst.len() >= src.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn run_utf16_to_utf16_avx2(src: &[u16], dst: &mut [u16]) -> Result<bool> {
    use core::arch::x86_64::*;

    let n = src.len();
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;

    let mut or_acc = _mm256_setzero_si256();
    let surr_mask = _mm256_set1_epi16(0xF800_u16.cast_signed());
    let surr_tag = _mm256_set1_epi16(0xD800_u16.cast_signed());
    let hl_mask = _mm256_set1_epi16(0xFC00_u16.cast_signed());
    let low_tag = _mm256_set1_epi16(0xDC00_u16.cast_signed());

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n <= dst.len()`, and `_mm256_loadu_si256` permits
        // unaligned reads of 16 `u16`s (32 bytes).
        let v = unsafe { _mm256_loadu_si256(src_ptr.add(i).cast::<__m256i>()) };
        let is_surr = _mm256_cmpeq_epi16(_mm256_and_si256(v, surr_mask), surr_tag);
        if _mm256_testz_si256(is_surr, is_surr) != 0 {
            or_acc = _mm256_or_si256(or_acc, v);
            // SAFETY: `i + 16 <= n <= dst.len()`, and `_mm256_storeu_si256`
            // permits unaligned writes of 16 `u16`s (32 bytes).
            unsafe { _mm256_storeu_si256(dst_ptr.add(i).cast::<__m256i>(), v) };
            i += 16;
        } else {
            // Validate all surrogate pairs inside the 16-unit vector via lane
            // masks (each u16 lane yields 2 adjacent bits in `movemask_epi8`).
            // Shifting `h` left by 2 aligns high surrogate lane `k` with low
            // surrogate lane `k + 1` and drops lane 15; if lane 15 is a high
            // surrogate, advance by 15 so it pairs on the next iteration/tail.
            let masked_hl = _mm256_and_si256(v, hl_mask);
            let h = _mm256_movemask_epi8(_mm256_cmpeq_epi16(masked_hl, surr_tag)).cast_unsigned();
            let l = _mm256_movemask_epi8(_mm256_cmpeq_epi16(masked_hl, low_tag)).cast_unsigned();
            if h.wrapping_shl(2) != l {
                bail!("invalid utf16 encoding");
            }
            or_acc = _mm256_or_si256(or_acc, v);
            // SAFETY: `i + 16 <= n <= dst.len()`.
            unsafe { _mm256_storeu_si256(dst_ptr.add(i).cast::<__m256i>(), v) };
            i += if (h & 0x8000_0000) != 0 { 15 } else { 16 };
        }
    }

    let non_latin1_mask = _mm256_set1_epi16(NON_LATIN1_MASK.cast_signed());
    let all_latin1 = _mm256_testz_si256(or_acc, non_latin1_mask) != 0;
    run_utf16_to_utf16_tail(&src[i..], &mut dst[i..], all_latin1)
}

/// Validates and copies 8-unit chunks with SSE2.
///
/// # Safety
///
/// Caller must ensure SSE2 is supported on the current CPU and
/// `dst.len() >= src.len()`.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "sse2")]
unsafe fn run_utf16_to_utf16_sse2(src: &[u16], dst: &mut [u16]) -> Result<bool> {
    use core::arch::x86_64::*;

    let n = src.len();
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;

    let mut or_acc = _mm_setzero_si128();
    let surr_mask = _mm_set1_epi16(0xF800_u16.cast_signed());
    let surr_tag = _mm_set1_epi16(0xD800_u16.cast_signed());
    let hl_mask = _mm_set1_epi16(0xFC00_u16.cast_signed());
    let low_tag = _mm_set1_epi16(0xDC00_u16.cast_signed());

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n <= dst.len()`, and `_mm_loadu_si128` permits
        // unaligned reads of 8 `u16`s (16 bytes).
        let v = unsafe { _mm_loadu_si128(src_ptr.add(i).cast::<__m128i>()) };
        let is_surr = _mm_cmpeq_epi16(_mm_and_si128(v, surr_mask), surr_tag);
        if _mm_movemask_epi8(is_surr) == 0 {
            or_acc = _mm_or_si128(or_acc, v);
            // SAFETY: `i + 8 <= n <= dst.len()`.
            unsafe { _mm_storeu_si128(dst_ptr.add(i).cast::<__m128i>(), v) };
            i += 8;
        } else {
            let masked_hl = _mm_and_si128(v, hl_mask);
            let h = _mm_movemask_epi8(_mm_cmpeq_epi16(masked_hl, surr_tag)).cast_unsigned();
            let l = _mm_movemask_epi8(_mm_cmpeq_epi16(masked_hl, low_tag)).cast_unsigned();
            if ((h << 2) & 0xFFFF) != l {
                bail!("invalid utf16 encoding");
            }
            or_acc = _mm_or_si128(or_acc, v);
            // SAFETY: `i + 8 <= n <= dst.len()`.
            unsafe { _mm_storeu_si128(dst_ptr.add(i).cast::<__m128i>(), v) };
            i += if (h & 0x8000) != 0 { 7 } else { 8 };
        }
    }

    let non_l1 = _mm_and_si128(or_acc, _mm_set1_epi16(NON_LATIN1_MASK.cast_signed()));
    let all_latin1 = _mm_movemask_epi8(_mm_cmpeq_epi16(non_l1, _mm_setzero_si128())) == 0xFFFF;
    run_utf16_to_utf16_tail(&src[i..], &mut dst[i..], all_latin1)
}

/// Validates and copies 8-unit chunks with NEON on little-endian aarch64.
///
/// # Safety
///
/// Caller must ensure NEON is supported on the current CPU and
/// `dst.len() >= src.len()`.
#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
#[target_feature(enable = "neon")]
unsafe fn run_utf16_to_utf16_neon(src: &[u16], dst: &mut [u16]) -> Result<bool> {
    use core::arch::aarch64::*;

    const LANE_WEIGHTS: [u16; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

    let n = src.len();
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;

    let mut or_acc = vdupq_n_u16(0);
    let surr_mask = vdupq_n_u16(0xF800);
    let surr_tag = vdupq_n_u16(0xD800);
    let hl_mask = vdupq_n_u16(0xFC00);
    let low_tag = vdupq_n_u16(0xDC00);
    // SAFETY: `LANE_WEIGHTS` has 8 initialized `u16` elements.
    let weights = unsafe { vld1q_u16(LANE_WEIGHTS.as_ptr()) };

    while i + 8 <= n {
        // SAFETY: `i + 8 <= n <= dst.len()`.
        let v = unsafe { vld1q_u16(src_ptr.add(i)) };
        let is_surr = vceqq_u16(vandq_u16(v, surr_mask), surr_tag);
        if vmaxvq_u16(is_surr) == 0 {
            or_acc = vorrq_u16(or_acc, v);
            // SAFETY: `i + 8 <= n <= dst.len()`.
            unsafe { vst1q_u16(dst_ptr.add(i), v) };
            i += 8;
        } else {
            let masked_hl = vandq_u16(v, hl_mask);
            let h = vaddvq_u16(vandq_u16(vceqq_u16(masked_hl, surr_tag), weights));
            let l = vaddvq_u16(vandq_u16(vceqq_u16(masked_hl, low_tag), weights));
            if ((h << 1) & 0xFF) != l {
                bail!("invalid utf16 encoding");
            }
            or_acc = vorrq_u16(or_acc, v);
            // SAFETY: `i + 8 <= n <= dst.len()`.
            unsafe { vst1q_u16(dst_ptr.add(i), v) };
            i += if (h & 0x80) != 0 { 7 } else { 8 };
        }
    }

    let all_latin1 = vmaxvq_u16(vandq_u16(or_acc, vdupq_n_u16(NON_LATIN1_MASK))) == 0;
    run_utf16_to_utf16_tail(&src[i..], &mut dst[i..], all_latin1)
}

// ============================================================================
// UTF-16 -> byte prefix narrowing (`MASK = 0xFF00` Latin-1, `0xFF80` ASCII)
// ============================================================================

fn narrow_utf16_prefix<const MASK: u16>(src: &[u16], dst: &mut [u8]) -> usize {
    let n = src.len().min(dst.len());
    if n == 0 || (u16::from_le(src[0]) & MASK) != 0 {
        return 0;
    }
    let src = &src[..n];
    let dst = &mut dst[..n];
    if n < 8 {
        return narrow_utf16_prefix_scalar::<MASK>(src, dst);
    }

    #[cfg(target_arch = "x86_64")]
    {
        if n >= 32 && has_avx2() {
            // SAFETY: `has_avx2()` confirmed AVX2 support and `src.len() == dst.len()`.
            return unsafe { narrow_utf16_prefix_avx2::<MASK>(src, dst) };
        }
        #[cfg(target_feature = "sse2")]
        {
            // SAFETY: SSE2 is enabled at compile time and `src.len() == dst.len()`.
            return unsafe { narrow_utf16_prefix_sse2::<MASK>(src, dst) };
        }
    }

    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    ))]
    {
        // SAFETY: NEON is enabled at compile time on little-endian aarch64 and
        // `src.len() == dst.len()`.
        return unsafe { narrow_utf16_prefix_neon::<MASK>(src, dst) };
    }

    #[allow(
        unreachable_code,
        reason = "fallback for targets without compile-time SIMD"
    )]
    narrow_utf16_prefix_scalar::<MASK>(src, dst)
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "MASK has bits 8..16 set, so `(u & MASK) == 0` guarantees `u <= 0xFF`"
)]
fn narrow_utf16_prefix_scalar<const MASK: u16>(src: &[u16], dst: &mut [u8]) -> usize {
    let n = src.len().min(dst.len());
    let mut i = 0;
    while i < n {
        let u = u16::from_le(src[i]);
        if (u & MASK) != 0 {
            break;
        }
        dst[i] = u as u8;
        i += 1;
    }
    i
}

/// Narrows `u16` lanes satisfying `(u & MASK) == 0` into `u8` with AVX2.
///
/// # Safety
///
/// Caller must ensure AVX2 is supported on the current CPU, `MASK` has at least
/// bits `8..16` set (so every passing lane is in `0..=255`), and
/// `src.len() == dst.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn narrow_utf16_prefix_avx2<const MASK: u16>(src: &[u16], dst: &mut [u8]) -> usize {
    use core::arch::x86_64::*;

    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;

    let mask256 = _mm256_set1_epi16(MASK.cast_signed());
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n == src.len() == dst.len()`.
        let v0 = unsafe { _mm256_loadu_si256(src_ptr.add(i).cast::<__m256i>()) };
        let v1 = unsafe { _mm256_loadu_si256(src_ptr.add(i + 16).cast::<__m256i>()) };
        let combined = _mm256_or_si256(v0, v1);
        if _mm256_testz_si256(combined, mask256) == 0 {
            break;
        }
        // Every lane is in `0..=255`, so `packus_epi16` narrows without
        // saturation; permute 64-bit lanes `0, 2, 1, 3` (`0xD8`) to restore
        // linear order across the 128-bit AVX2 halves.
        let packed = _mm256_packus_epi16(v0, v1);
        let ordered = _mm256_permute4x64_epi64::<0xD8>(packed);
        // SAFETY: `i + 32 <= n == dst.len()`.
        unsafe { _mm256_storeu_si256(dst_ptr.add(i).cast::<__m256i>(), ordered) };
        i += 32;
    }

    let mask128 = _mm256_castsi256_si128(mask256);
    let zero128 = _mm_setzero_si128();
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n == src.len() == dst.len()`.
        let v0 = unsafe { _mm_loadu_si128(src_ptr.add(i).cast::<__m128i>()) };
        let v1 = unsafe { _mm_loadu_si128(src_ptr.add(i + 8).cast::<__m128i>()) };
        let combined = _mm_or_si128(v0, v1);
        if _mm_testz_si128(combined, mask128) == 0 {
            break;
        }
        let packed = _mm_packus_epi16(v0, v1);
        // SAFETY: `i + 16 <= n == dst.len()`.
        unsafe { _mm_storeu_si128(dst_ptr.add(i).cast::<__m128i>(), packed) };
        i += 16;
    }

    if i + 8 <= n {
        // SAFETY: `i + 8 <= n == src.len() == dst.len()`.
        let v0 = unsafe { _mm_loadu_si128(src_ptr.add(i).cast::<__m128i>()) };
        if _mm_testz_si128(v0, mask128) != 0 {
            let packed = _mm_packus_epi16(v0, zero128);
            let bytes = _mm_cvtsi128_si64(packed).to_le_bytes();
            dst[i..i + 8].copy_from_slice(&bytes);
            i += 8;
        }
    }

    i + narrow_utf16_prefix_scalar::<MASK>(&src[i..], &mut dst[i..])
}

/// Narrows `u16` lanes satisfying `(u & MASK) == 0` into `u8` with SSE2.
///
/// # Safety
///
/// Caller must ensure SSE2 is supported on the current CPU, `MASK` has at least
/// bits `8..16` set, and `src.len() == dst.len()`.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "sse2")]
unsafe fn narrow_utf16_prefix_sse2<const MASK: u16>(src: &[u16], dst: &mut [u8]) -> usize {
    use core::arch::x86_64::*;

    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;

    let mask128 = _mm_set1_epi16(MASK.cast_signed());
    let zero128 = _mm_setzero_si128();
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n == src.len() == dst.len()`.
        let v0 = unsafe { _mm_loadu_si128(src_ptr.add(i).cast::<__m128i>()) };
        let v1 = unsafe { _mm_loadu_si128(src_ptr.add(i + 8).cast::<__m128i>()) };
        let bad = _mm_and_si128(_mm_or_si128(v0, v1), mask128);
        if _mm_movemask_epi8(_mm_cmpeq_epi16(bad, zero128)) != 0xFFFF {
            break;
        }
        let packed = _mm_packus_epi16(v0, v1);
        // SAFETY: `i + 16 <= n == dst.len()`.
        unsafe { _mm_storeu_si128(dst_ptr.add(i).cast::<__m128i>(), packed) };
        i += 16;
    }

    if i + 8 <= n {
        // SAFETY: `i + 8 <= n == src.len() == dst.len()`.
        let v0 = unsafe { _mm_loadu_si128(src_ptr.add(i).cast::<__m128i>()) };
        let bad = _mm_and_si128(v0, mask128);
        if _mm_movemask_epi8(_mm_cmpeq_epi16(bad, zero128)) == 0xFFFF {
            let packed = _mm_packus_epi16(v0, zero128);
            let bytes = _mm_cvtsi128_si64(packed).to_le_bytes();
            dst[i..i + 8].copy_from_slice(&bytes);
            i += 8;
        }
    }

    i + narrow_utf16_prefix_scalar::<MASK>(&src[i..], &mut dst[i..])
}

/// Narrows `u16` lanes satisfying `(u & MASK) == 0` into `u8` with NEON.
///
/// # Safety
///
/// Caller must ensure NEON is supported on little-endian aarch64 and
/// `src.len() == dst.len()`.
#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
#[target_feature(enable = "neon")]
unsafe fn narrow_utf16_prefix_neon<const MASK: u16>(src: &[u16], dst: &mut [u8]) -> usize {
    use core::arch::aarch64::*;

    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;

    let mask = vdupq_n_u16(MASK);
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n == src.len() == dst.len()`.
        let v0 = unsafe { vld1q_u16(src_ptr.add(i)) };
        let v1 = unsafe { vld1q_u16(src_ptr.add(i + 8)) };
        if vmaxvq_u16(vandq_u16(vorrq_u16(v0, v1), mask)) != 0 {
            break;
        }
        let packed = vcombine_u8(vmovn_u16(v0), vmovn_u16(v1));
        // SAFETY: `i + 16 <= n == dst.len()`.
        unsafe { vst1q_u8(dst_ptr.add(i), packed) };
        i += 16;
    }

    if i + 8 <= n {
        // SAFETY: `i + 8 <= n == src.len() == dst.len()`.
        let v0 = unsafe { vld1q_u16(src_ptr.add(i)) };
        if vmaxvq_u16(vandq_u16(v0, mask)) == 0 {
            // SAFETY: `i + 8 <= n == dst.len()`.
            unsafe { vst1_u8(dst_ptr.add(i), vmovn_u16(v0)) };
            i += 8;
        }
    }

    i + narrow_utf16_prefix_scalar::<MASK>(&src[i..], &mut dst[i..])
}

// ============================================================================
// UTF-8 -> UTF-16 single-pass SIMD ASCII widening + RFC 3629 decoder
// ============================================================================

fn widen_ascii_utf8_to_utf16(src: &[u8], dst: &mut [u16]) -> usize {
    let n = src.len().min(dst.len());
    if n == 0 || src[0] >= 0x80 {
        return 0;
    }
    let src = &src[..n];
    let dst = &mut dst[..n];
    if n < 16 {
        return widen_ascii_utf8_to_utf16_scalar(src, dst);
    }

    #[cfg(target_arch = "x86_64")]
    {
        if n >= 32 && has_avx2() {
            // SAFETY: `has_avx2()` confirmed AVX2 support and `src.len() == dst.len()`.
            return unsafe { widen_ascii_utf8_to_utf16_avx2(src, dst) };
        }
        #[cfg(target_feature = "sse2")]
        {
            // SAFETY: SSE2 is enabled at compile time and `src.len() == dst.len()`.
            return unsafe { widen_ascii_utf8_to_utf16_sse2(src, dst) };
        }
    }

    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    ))]
    {
        // SAFETY: NEON is enabled at compile time on little-endian aarch64 and
        // `src.len() == dst.len()`.
        return unsafe { widen_ascii_utf8_to_utf16_neon(src, dst) };
    }

    #[allow(
        unreachable_code,
        reason = "fallback for targets without compile-time SIMD"
    )]
    widen_ascii_utf8_to_utf16_scalar(src, dst)
}

fn widen_ascii_utf8_to_utf16_scalar(src: &[u8], dst: &mut [u16]) -> usize {
    let n = src.len().min(dst.len());
    let mut i = 0;
    while i < n {
        let b = src[i];
        if b >= 0x80 {
            break;
        }
        dst[i] = u16::from(b).to_le();
        i += 1;
    }
    i
}

/// Widens an ASCII prefix from `u8` to little-endian `u16` with AVX2.
///
/// # Safety
///
/// Caller must ensure AVX2 is supported on the current CPU and
/// `src.len() == dst.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn widen_ascii_utf8_to_utf16_avx2(src: &[u8], dst: &mut [u16]) -> usize {
    use core::arch::x86_64::*;

    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;

    while i + 32 <= n {
        // SAFETY: `i + 32 <= n == src.len() == dst.len()`.
        let v = unsafe { _mm256_loadu_si256(src_ptr.add(i).cast::<__m256i>()) };
        if _mm256_movemask_epi8(v) != 0 {
            break;
        }
        let lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(v));
        let hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(v));
        // SAFETY: `i + 32 <= n == dst.len()`.
        unsafe {
            _mm256_storeu_si256(dst_ptr.add(i).cast::<__m256i>(), lo);
            _mm256_storeu_si256(dst_ptr.add(i + 16).cast::<__m256i>(), hi);
        }
        i += 32;
    }

    if i + 16 <= n {
        // SAFETY: `i + 16 <= n == src.len() == dst.len()`.
        let v = unsafe { _mm_loadu_si128(src_ptr.add(i).cast::<__m128i>()) };
        if _mm_movemask_epi8(v) == 0 {
            let wide = _mm256_cvtepu8_epi16(v);
            // SAFETY: `i + 16 <= n == dst.len()`.
            unsafe { _mm256_storeu_si256(dst_ptr.add(i).cast::<__m256i>(), wide) };
            i += 16;
        }
    }

    i + widen_ascii_utf8_to_utf16_scalar(&src[i..], &mut dst[i..])
}

/// Widens an ASCII prefix from `u8` to little-endian `u16` with SSE2.
///
/// # Safety
///
/// Caller must ensure SSE2 is supported on the current CPU and
/// `src.len() == dst.len()`.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[target_feature(enable = "sse2")]
unsafe fn widen_ascii_utf8_to_utf16_sse2(src: &[u8], dst: &mut [u16]) -> usize {
    use core::arch::x86_64::*;

    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;

    let zero = _mm_setzero_si128();
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n == src.len() == dst.len()`.
        let v = unsafe { _mm_loadu_si128(src_ptr.add(i).cast::<__m128i>()) };
        if _mm_movemask_epi8(v) != 0 {
            break;
        }
        let lo = _mm_unpacklo_epi8(v, zero);
        let hi = _mm_unpackhi_epi8(v, zero);
        // SAFETY: `i + 16 <= n == dst.len()`.
        unsafe {
            _mm_storeu_si128(dst_ptr.add(i).cast::<__m128i>(), lo);
            _mm_storeu_si128(dst_ptr.add(i + 8).cast::<__m128i>(), hi);
        }
        i += 16;
    }

    i + widen_ascii_utf8_to_utf16_scalar(&src[i..], &mut dst[i..])
}

/// Widens an ASCII prefix from `u8` to little-endian `u16` with NEON.
///
/// # Safety
///
/// Caller must ensure NEON is supported on little-endian aarch64 and
/// `src.len() == dst.len()`.
#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
#[target_feature(enable = "neon")]
unsafe fn widen_ascii_utf8_to_utf16_neon(src: &[u8], dst: &mut [u16]) -> usize {
    use core::arch::aarch64::*;

    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;

    while i + 16 <= n {
        // SAFETY: `i + 16 <= n == src.len() == dst.len()`.
        let v = unsafe { vld1q_u8(src_ptr.add(i)) };
        if vmaxvq_u8(v) >= 0x80 {
            break;
        }
        // SAFETY: `i + 16 <= n == dst.len()`.
        unsafe {
            vst1q_u16(dst_ptr.add(i), vmovl_u8(vget_low_u8(v)));
            vst1q_u16(dst_ptr.add(i + 8), vmovl_u8(vget_high_u8(v)));
        }
        i += 16;
    }

    i + widen_ascii_utf8_to_utf16_scalar(&src[i..], &mut dst[i..])
}

fn run_utf8_to_utf16_fast(src: &[u8], dst: &mut [u16]) -> Result<usize> {
    debug_assert!(dst.len() >= src.len());
    let n = src.len();
    let mut i = widen_ascii_utf8_to_utf16(src, dst);
    let mut w = i;

    while i < n {
        let b0 = src[i];
        if b0 < 0x80 {
            if n - i >= 16 && src[i + 7] < 0x80 && src[i + 15] < 0x80 {
                let adv = widen_ascii_utf8_to_utf16(&src[i..], &mut dst[w..]);
                i += adv;
                w += adv;
                continue;
            }
            dst[w] = u16::from(b0).to_le();
            i += 1;
            w += 1;
        } else if (0xC2..=0xDF).contains(&b0) {
            if i + 1 >= n {
                bail!("invalid utf8 encoding");
            }
            let b1 = src[i + 1];
            if (b1 & 0xC0) != 0x80 {
                bail!("invalid utf8 encoding");
            }
            let cp = (u16::from(b0 & 0x1F) << 6) | u16::from(b1 & 0x3F);
            dst[w] = cp.to_le();
            i += 2;
            w += 1;
        } else if (0xE0..=0xEF).contains(&b0) {
            if i + 2 >= n {
                bail!("invalid utf8 encoding");
            }
            let b1 = src[i + 1];
            let b2 = src[i + 2];
            let b1_ok = match b0 {
                0xE0 => (0xA0..=0xBF).contains(&b1),
                0xED => (0x80..=0x9F).contains(&b1),
                _ => (0x80..=0xBF).contains(&b1),
            };
            if !b1_ok || (b2 & 0xC0) != 0x80 {
                bail!("invalid utf8 encoding");
            }
            let cp =
                (u16::from(b0 & 0x0F) << 12) | (u16::from(b1 & 0x3F) << 6) | u16::from(b2 & 0x3F);
            dst[w] = cp.to_le();
            i += 3;
            w += 1;
        } else if (0xF0..=0xF4).contains(&b0) {
            if i + 3 >= n {
                bail!("invalid utf8 encoding");
            }
            let b1 = src[i + 1];
            let b2 = src[i + 2];
            let b3 = src[i + 3];
            let b1_ok = match b0 {
                0xF0 => (0x90..=0xBF).contains(&b1),
                0xF4 => (0x80..=0x8F).contains(&b1),
                _ => (0x80..=0xBF).contains(&b1),
            };
            if !b1_ok || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80 {
                bail!("invalid utf8 encoding");
            }
            let cp = (u32::from(b0 & 0x07) << 18)
                | (u32::from(b1 & 0x3F) << 12)
                | (u32::from(b2 & 0x3F) << 6)
                | u32::from(b3 & 0x3F);
            let v = cp - 0x10000;
            dst[w] = (0xD800 | ((v >> 10) & 0x3FF) as u16).to_le();
            dst[w + 1] = (0xDC00 | (v & 0x3FF) as u16).to_le();
            i += 4;
            w += 2;
        } else {
            bail!("invalid utf8 encoding");
        }
    }

    Ok(w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;
    use core::cell::Cell;

    fn ref_utf16_to_utf16(src: &[u16], mut dst: &mut [u16]) -> Result<bool> {
        let mut all_latin1 = true;
        for ch in core::char::decode_utf16(src.iter().map(|i| u16::from_le(*i))) {
            let ch = ch.map_err(|_| format_err!("invalid utf16 encoding"))?;
            all_latin1 = all_latin1 && u8::try_from(u32::from(ch)).is_ok();
            let result = ch.encode_utf16(dst);
            let size = result.len();
            for item in result {
                *item = item.to_le();
            }
            dst = &mut dst[size..];
        }
        Ok(all_latin1)
    }

    fn ref_utf8_to_utf16(src: &[u8], dst: &mut [u16]) -> Result<usize> {
        let src = core::str::from_utf8(src).map_err(|_| format_err!("invalid utf8 encoding"))?;
        let mut amt = 0;
        for (i, dst) in src.encode_utf16().zip(dst) {
            *dst = i.to_le();
            amt += 1;
        }
        Ok(amt)
    }

    fn ref_utf16_to_utf8(
        src: &[u16],
        mut dst: &mut [u8],
        first_pass: bool,
    ) -> Result<(usize, usize)> {
        let src_iter_read = Cell::new(0);
        let src_iter = src.iter().map(|i| {
            src_iter_read.set(src_iter_read.get() + 1);
            u16::from_le(*i)
        });
        let mut src_read = 0;
        let mut dst_written = 0;
        for ch in core::char::decode_utf16(src_iter) {
            let ch = ch.map_err(|_| format_err!("invalid utf16 encoding"))?;
            if first_pass && u32::from(ch) >= 0x80 {
                break;
            }
            if dst.len() < 4 && dst.len() < ch.len_utf8() {
                break;
            }
            src_read = src_iter_read.get();
            let len = ch.encode_utf8(dst).len();
            dst_written += len;
            dst = &mut dst[len..];
        }
        Ok((src_read, dst_written))
    }

    fn ref_utf16_to_latin1(src: &[u16], dst: &mut [u8]) -> usize {
        let mut size = 0;
        for (src, dst) in src.iter().zip(dst) {
            let src = u16::from_le(*src);
            match u8::try_from(src) {
                Ok(src) => *dst = src,
                Err(_) => break,
            }
            size += 1;
        }
        size
    }

    fn corpus() -> Vec<String> {
        let mut out = vec![
            String::new(),
            String::from("a"),
            String::from("\0"),
            String::from("\x7f"),
            String::from("\u{0080}"),
            String::from("\u{00ff}"),
            String::from("\u{0100}"),
            String::from("\u{07ff}"),
            String::from("\u{0800}"),
            String::from("\u{d7ff}"),
            String::from("\u{e000}"),
            String::from("\u{ffff}"),
            String::from("\u{10000}"),
            String::from("\u{10ffff}"),
            String::from("à ascii ＶＷＸＹＺ"),
        ];

        // Cover every length across 8/16/32/64 SIMD boundaries.
        for len in 0..=130 {
            out.push("A".repeat(len));
            out.push("é".repeat(len));
        }

        // Prefix ASCII of lengths 0..=66 followed by non-ASCII boundary characters
        // and another ASCII run to exercise SIMD re-entry.
        for prefix in 0..=66 {
            let base = "a".repeat(prefix);
            for suffix in ["\u{0080}", "\u{00ff}", "\u{0100}", "\u{4e2d}", "\u{1f680}"] {
                let mut s = base.clone();
                s.push_str(suffix);
                s.push_str("tail_ascii_0123456789abcdef0123456789");
                out.push(s);
            }
        }

        // Dense surrogates at both even and odd UTF-16 alignments (straddling
        // 8-, 16-, 24-, 32-, and 64-unit boundaries).
        for count in 1..=40 {
            let emojis = "🚀".repeat(count);
            out.push(emojis.clone());
            let mut odd = String::from("x");
            odd.push_str(&emojis);
            out.push(odd);
        }

        out
    }

    #[test]
    fn valid_transcoding_matches_reference() {
        for s in corpus() {
            let utf8 = s.as_bytes();
            let utf16: Vec<u16> = s.encode_utf16().map(u16::to_le).collect();

            // 1. utf16 -> utf16 (dispatched + scalar + SSE2)
            let mut dst_ref = vec![0xBEEF_u16; utf16.len()];
            let mut dst_opt = vec![0xBEEF_u16; utf16.len()];
            let mut dst_scl = vec![0xBEEF_u16; utf16.len()];
            let r_ref = ref_utf16_to_utf16(&utf16, &mut dst_ref).unwrap();
            let r_opt = run_utf16_to_utf16(&utf16, &mut dst_opt).unwrap();
            let r_scl = run_utf16_to_utf16_scalar(&utf16, &mut dst_scl).unwrap();
            assert_eq!(r_opt, r_ref, "utf16_to_utf16 all_latin1 mismatch for {s:?}");
            assert_eq!(r_scl, r_ref);
            assert_eq!(dst_opt, dst_ref);
            assert_eq!(dst_scl, dst_ref);
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            {
                let mut dst_sse = vec![0xBEEF_u16; utf16.len()];
                // SAFETY: SSE2 is enabled at compile time and `dst_sse.len() == utf16.len()`.
                let r_sse = unsafe { run_utf16_to_utf16_sse2(&utf16, &mut dst_sse) }.unwrap();
                assert_eq!(r_sse, r_ref);
                assert_eq!(dst_sse, dst_ref);
            }

            // 2. utf8 -> utf16 (full dst + shorter dst)
            let mut dst_ref = vec![0xBEEF_u16; utf8.len()];
            let mut dst_opt = vec![0xBEEF_u16; utf8.len()];
            let r_ref = ref_utf8_to_utf16(utf8, &mut dst_ref).unwrap();
            let r_opt = run_utf8_to_utf16(utf8, &mut dst_opt).unwrap();
            assert_eq!(r_opt, r_ref, "utf8_to_utf16 len mismatch for {s:?}");
            assert_eq!(dst_opt, dst_ref);
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            {
                let mut dst_sse = vec![0xBEEF_u16; utf8.len()];
                // SAFETY: SSE2 is enabled at compile time and `dst_sse.len() == utf8.len()`.
                let adv_sse = unsafe { widen_ascii_utf8_to_utf16_sse2(utf8, &mut dst_sse) };
                let mut dst_scl = vec![0xBEEF_u16; utf8.len()];
                let adv_scl = widen_ascii_utf8_to_utf16_scalar(utf8, &mut dst_scl);
                assert_eq!(adv_sse, adv_scl);
                assert_eq!(dst_sse, dst_scl);
            }
            if !utf8.is_empty() {
                let short = utf8.len() / 2;
                let mut dst_ref = vec![0xBEEF_u16; short];
                let mut dst_opt = vec![0xBEEF_u16; short];
                assert_eq!(
                    run_utf8_to_utf16(utf8, &mut dst_opt).unwrap(),
                    ref_utf8_to_utf16(utf8, &mut dst_ref).unwrap()
                );
                assert_eq!(dst_opt, dst_ref);
            }

            // 3. utf16 -> latin1 (with sentinel tail check + SSE2 check)
            let mut dst_ref = vec![0xA5_u8; utf16.len() + 4];
            let mut dst_opt = vec![0xA5_u8; utf16.len() + 4];
            let r_ref = ref_utf16_to_latin1(&utf16, &mut dst_ref);
            let r_opt = run_utf16_to_latin1(&utf16, &mut dst_opt);
            assert_eq!(r_opt, r_ref, "utf16_to_latin1 mismatch for {s:?}");
            assert_eq!(dst_opt, dst_ref);
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            {
                let mut dst_sse = vec![0xA5_u8; utf16.len()];
                // SAFETY: SSE2 is enabled at compile time and slices have equal length.
                let r_sse =
                    unsafe { narrow_utf16_prefix_sse2::<NON_LATIN1_MASK>(&utf16, &mut dst_sse) };
                assert_eq!(r_sse, r_ref);
                assert_eq!(&dst_sse[..], &dst_ref[..utf16.len()]);
            }

            // 4. utf16 -> utf8 (first_pass true/false, truncated & full capacities)
            for first_pass in [true, false] {
                for cap in [
                    0,
                    1,
                    2,
                    3,
                    7,
                    8,
                    15,
                    16,
                    31,
                    32,
                    utf16.len(),
                    utf16.len() * 3,
                ] {
                    let mut dst_ref = vec![0xA5_u8; cap];
                    let mut dst_opt = vec![0xA5_u8; cap];
                    let r_ref = ref_utf16_to_utf8(&utf16, &mut dst_ref, first_pass).unwrap();
                    let r_opt = run_utf16_to_utf8(&utf16, &mut dst_opt, first_pass).unwrap();
                    assert_eq!(
                        r_opt, r_ref,
                        "utf16_to_utf8 mismatch (fp={first_pass}, cap={cap}) for {s:?}"
                    );
                    assert_eq!(dst_opt, dst_ref);
                }
            }
        }
    }

    #[test]
    fn invalid_utf16_rejected_at_all_boundaries() {
        let mut cases: Vec<Vec<u16>> = Vec::new();
        for pos in [0, 1, 6, 7, 8, 14, 15, 16, 17, 30, 31, 32, 33, 63, 64] {
            // Lone high at end.
            let mut v = vec![b'a' as u16; pos];
            v.push(0xD800);
            cases.push(v);

            // Lone high followed by ASCII.
            let mut v = vec![b'a' as u16; pos];
            v.push(0xDBFF);
            v.push(b'b' as u16);
            cases.push(v);

            // High followed by high.
            let mut v = vec![b'a' as u16; pos];
            v.push(0xD800);
            v.push(0xD801);
            v.push(0xDC00);
            cases.push(v);

            // Lone low.
            let mut v = vec![b'a' as u16; pos];
            v.push(0xDC00);
            v.push(b'z' as u16);
            cases.push(v);

            // Reversed surrogate pair.
            let mut v = vec![b'a' as u16; pos];
            v.push(0xDFFF);
            v.push(0xD800);
            cases.push(v);

            // Valid pair followed by lone high at end.
            let mut v = vec![b'a' as u16; pos];
            v.push(0xD83D);
            v.push(0xDE80);
            v.push(0xD83D);
            cases.push(v);
        }

        for raw in cases {
            let le: Vec<u16> = raw.into_iter().map(u16::to_le).collect();
            let mut d1 = vec![0u16; le.len()];
            let mut d2 = vec![0u16; le.len()];
            assert!(ref_utf16_to_utf16(&le, &mut d1).is_err());
            assert!(run_utf16_to_utf16(&le, &mut d2).is_err());
            assert!(run_utf16_to_utf16_scalar(&le, &mut d2).is_err());
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            {
                // SAFETY: SSE2 is enabled at compile time and `d2.len() == le.len()`.
                assert!(unsafe { run_utf16_to_utf16_sse2(&le, &mut d2) }.is_err());
            }

            // `utf16_to_utf8` must report invalid UTF-16 even when `first_pass`
            // is true or `dst` is full right before the unpaired surrogate.
            for first_pass in [true, false] {
                for cap in [0, le.len().saturating_sub(1), le.len(), le.len() * 3] {
                    let mut b1 = vec![0xA5_u8; cap];
                    let mut b2 = vec![0xA5_u8; cap];
                    let r1 = ref_utf16_to_utf8(&le, &mut b1, first_pass);
                    let r2 = run_utf16_to_utf8(&le, &mut b2, first_pass);
                    assert_eq!(
                        r1.is_ok(),
                        r2.is_ok(),
                        "err mismatch fp={first_pass} cap={cap}"
                    );
                    if let (Ok(p1), Ok(p2)) = (r1, r2) {
                        assert_eq!(p1, p2);
                        assert_eq!(b1, b2);
                    }
                }
            }
        }
    }

    #[test]
    fn invalid_utf8_rejected_at_all_boundaries() {
        let bad_tails: &[&[u8]] = &[
            &[0x80],
            &[0xBF],
            &[0xC0, 0xAF],             // overlong 2-byte
            &[0xC1, 0xBF],             // overlong 2-byte
            &[0xC2],                   // truncated 2-byte
            &[0xC2, 0x7F],             // bad continuation
            &[0xE0, 0x80, 0xAF],       // overlong 3-byte
            &[0xE0, 0x9F, 0xBF],       // overlong 3-byte
            &[0xED, 0xA0, 0x80],       // UTF-16 high surrogate in UTF-8
            &[0xED, 0xBF, 0xBF],       // UTF-16 low surrogate in UTF-8
            &[0xE2, 0x82],             // truncated 3-byte
            &[0xE2, 0x82, 0x40],       // bad 3rd byte
            &[0xF0, 0x80, 0x80, 0xAF], // overlong 4-byte
            &[0xF0, 0x8F, 0xBF, 0xBF], // overlong 4-byte
            &[0xF4, 0x90, 0x80, 0x80], // > U+10FFFF
            &[0xF5, 0x80, 0x80, 0x80], // > U+10FFFF
            &[0xF0, 0x9F, 0x9A],       // truncated 4-byte
            &[0xF0, 0x9F, 0x9A, 0x00], // bad 4th byte
            &[0xFE],
            &[0xFF],
        ];

        for prefix_len in [0, 1, 15, 16, 17, 31, 32, 33] {
            for bad in bad_tails {
                let mut v = vec![b'x'; prefix_len];
                v.extend_from_slice(bad);
                let mut d1 = vec![0u16; v.len()];
                let mut d2 = vec![0u16; v.len()];
                assert!(ref_utf8_to_utf16(&v, &mut d1).is_err());
                assert!(run_utf8_to_utf16(&v, &mut d2).is_err());
            }
        }
    }
}
