// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Hand-written SIMD128 helpers for encoder hot loops on wasm32.

use core::arch::wasm32::*;
use core::mem::MaybeUninit;
use core::ptr;

use crate::tiling::PlaneRegion;
use crate::util::*;

#[inline(always)]
/// # Safety
/// `p` must be valid for a 16-byte unaligned read.
unsafe fn load_v128(p: *const u8) -> v128 {
  ptr::read_unaligned(p as *const v128)
}

#[inline(always)]
unsafe fn store_v128(p: *mut i16, v: v128) {
  ptr::write_unaligned(p as *mut v128, v);
}

#[inline(always)]
/// # Safety
/// `p` must be valid for an 8-byte unaligned write.
unsafe fn store_i16x4(p: *mut i16, v: v128) {
  let lo = i64x2_extract_lane::<0>(v) as u64;
  ptr::write_unaligned(p as *mut u64, lo);
}

// SAFETY: src1/src2 point to the top-left of valid regions with the given
// byte strides and at least width x height accessible pixels.
#[inline]
unsafe fn diff_u8(
  dst: *mut MaybeUninit<i16>, src1: *const u8, stride1: usize,
  src2: *const u8, stride2: usize, width: usize, height: usize,
) {
  for y in 0..height {
    let s1 = src1.add(y * stride1);
    let s2 = src2.add(y * stride2);
    let d = dst.add(y * width) as *mut i16;
    let mut x = 0;
    while x + 16 <= width {
      let a = load_v128(s1.add(x));
      let b = load_v128(s2.add(x));
      let lo = i16x8_sub(u16x8_extend_low_u8x16(a), u16x8_extend_low_u8x16(b));
      let hi =
        i16x8_sub(u16x8_extend_high_u8x16(a), u16x8_extend_high_u8x16(b));
      store_v128(d.add(x), lo);
      store_v128(d.add(x + 8), hi);
      x += 16;
    }
    if x + 8 <= width {
      let a =
        u16x8_extend_low_u8x16(v128_load64_zero(s1.add(x) as *const u64));
      let b =
        u16x8_extend_low_u8x16(v128_load64_zero(s2.add(x) as *const u64));
      store_v128(d.add(x), i16x8_sub(a, b));
      x += 8;
    }
    if x + 4 <= width {
      let a = v128_load32_zero(s1.add(x) as *const u32);
      let b = v128_load32_zero(s2.add(x) as *const u32);
      let lo = i16x8_sub(u16x8_extend_low_u8x16(a), u16x8_extend_low_u8x16(b));
      store_i16x4(d.add(x), lo);
      x += 4;
    }
    while x < width {
      let a = *s1.add(x) as i16;
      let b = *s2.add(x) as i16;
      d.add(x).write(a - b);
      x += 1;
    }
  }
}

// SAFETY: src1/src2 point to the top-left of valid regions with the given
// element strides and at least width x height accessible pixels.
#[inline]
unsafe fn diff_u16(
  dst: *mut MaybeUninit<i16>, src1: *const u16, stride1: usize,
  src2: *const u16, stride2: usize, width: usize, height: usize,
) {
  for y in 0..height {
    let s1 = src1.add(y * stride1) as *const u8;
    let s2 = src2.add(y * stride2) as *const u8;
    let d = dst.add(y * width) as *mut i16;
    let mut x = 0;
    while x + 8 <= width {
      let a = load_v128(s1.add(x * 2));
      let b = load_v128(s2.add(x * 2));
      store_v128(d.add(x), i16x8_sub(a, b));
      x += 8;
    }
    if x + 4 <= width {
      let a = v128_load64_zero(s1.add(x * 2) as *const u64);
      let b = v128_load64_zero(s2.add(x * 2) as *const u64);
      let lo = i16x8_sub(a, b);
      store_i16x4(d.add(x), lo);
      x += 4;
    }
    while x < width {
      let a = *src1.add(y * stride1 + x) as i16;
      let b = *src2.add(y * stride2 + x) as i16;
      d.add(x).write(a - b);
      x += 1;
    }
  }
}

pub fn diff<T: Pixel>(
  dst: &mut [MaybeUninit<i16>], src1: &PlaneRegion<'_, T>,
  src2: &PlaneRegion<'_, T>,
) -> bool {
  let width = src1.rect().width;
  let height = src1.rect().height;
  if width == 0
    || height == 0
    || dst.len() < width * height
    || src2.rect().width < width
    || src2.rect().height < height
  {
    return false;
  }
  // SAFETY: dst has width * height elements and both source regions
  // contain the corresponding rectangle.
  unsafe {
    match T::type_enum() {
      PixelType::U8 => diff_u8(
        dst.as_mut_ptr(),
        src1.data_ptr() as *const u8,
        T::to_asm_stride(src1.plane_cfg.stride) as usize,
        src2.data_ptr() as *const u8,
        T::to_asm_stride(src2.plane_cfg.stride) as usize,
        width,
        height,
      ),
      PixelType::U16 => diff_u16(
        dst.as_mut_ptr(),
        src1.data_ptr() as *const u16,
        src1.plane_cfg.stride,
        src2.data_ptr() as *const u16,
        src2.plane_cfg.stride,
        width,
        height,
      ),
    }
  }
  true
}

#[inline(always)]
fn hsum_i64x2(lo: v128) -> u64 {
  (i64x2_extract_lane::<0>(lo) as u64)
    .wrapping_add(i64x2_extract_lane::<1>(lo) as u64)
}

// SAFETY: pointers are valid for the given element counts.
#[inline]
unsafe fn raw_tx_dist_i16(
  coeffs: *const i16, rcoeffs: *const i16, common: usize, total: usize,
) -> u64 {
  let mut acc0 = i64x2_splat(0);
  let mut acc1 = i64x2_splat(0);
  let mut i = 0;
  while i + 8 <= common {
    let a = load_v128(coeffs.add(i) as *const u8);
    let b = load_v128(rcoeffs.add(i) as *const u8);
    let a_lo = i32x4_extend_low_i16x8(a);
    let b_lo = i32x4_extend_low_i16x8(b);
    let a_hi = i32x4_extend_high_i16x8(a);
    let b_hi = i32x4_extend_high_i16x8(b);
    let d_lo = i32x4_sub(a_lo, b_lo);
    let d_hi = i32x4_sub(a_hi, b_hi);
    let sq_lo = i32x4_mul(d_lo, d_lo);
    let sq_hi = i32x4_mul(d_hi, d_hi);
    acc0 = i64x2_add(acc0, i64x2_extend_low_i32x4(sq_lo));
    acc1 = i64x2_add(acc1, i64x2_extend_high_i32x4(sq_lo));
    acc0 = i64x2_add(acc0, i64x2_extend_low_i32x4(sq_hi));
    acc1 = i64x2_add(acc1, i64x2_extend_high_i32x4(sq_hi));
    i += 8;
  }
  let mut sum = hsum_i64x2(i64x2_add(acc0, acc1));
  while i < common {
    let d = *coeffs.add(i) as i32 - *rcoeffs.add(i) as i32;
    sum = sum.wrapping_add((d.wrapping_mul(d)) as u64);
    i += 1;
  }
  while i + 8 <= total {
    let a = load_v128(coeffs.add(i) as *const u8);
    let sq_lo = {
      let x = i32x4_extend_low_i16x8(a);
      i32x4_mul(x, x)
    };
    let sq_hi = {
      let x = i32x4_extend_high_i16x8(a);
      i32x4_mul(x, x)
    };
    let mut a0 = i64x2_extend_low_i32x4(sq_lo);
    a0 = i64x2_add(a0, i64x2_extend_high_i32x4(sq_lo));
    a0 = i64x2_add(a0, i64x2_extend_low_i32x4(sq_hi));
    a0 = i64x2_add(a0, i64x2_extend_high_i32x4(sq_hi));
    sum = sum.wrapping_add(hsum_i64x2(a0));
    i += 8;
  }
  while i < total {
    let d = *coeffs.add(i) as i32;
    sum = sum.wrapping_add((d.wrapping_mul(d)) as u64);
    i += 1;
  }
  sum
}

// SAFETY: pointers are valid for the given element counts.
#[inline]
unsafe fn raw_tx_dist_i32(
  coeffs: *const i32, rcoeffs: *const i32, common: usize, total: usize,
) -> u64 {
  let mut acc0 = i64x2_splat(0);
  let mut acc1 = i64x2_splat(0);
  let mut i = 0;
  while i + 4 <= common {
    let a = load_v128(coeffs.add(i) as *const u8);
    let b = load_v128(rcoeffs.add(i) as *const u8);
    let d = i32x4_sub(a, b);
    let sq = i32x4_mul(d, d);
    acc0 = i64x2_add(acc0, i64x2_extend_low_i32x4(sq));
    acc1 = i64x2_add(acc1, i64x2_extend_high_i32x4(sq));
    i += 4;
  }
  let mut sum = hsum_i64x2(i64x2_add(acc0, acc1));
  while i < common {
    let d = (*coeffs.add(i)).wrapping_sub(*rcoeffs.add(i));
    sum = sum.wrapping_add((d.wrapping_mul(d)) as u64);
    i += 1;
  }
  while i + 4 <= total {
    let a = load_v128(coeffs.add(i) as *const u8);
    let sq = i32x4_mul(a, a);
    let mut a0 = i64x2_extend_low_i32x4(sq);
    a0 = i64x2_add(a0, i64x2_extend_high_i32x4(sq));
    sum = sum.wrapping_add(hsum_i64x2(a0));
    i += 4;
  }
  while i < total {
    let d = *coeffs.add(i);
    sum = sum.wrapping_add((d.wrapping_mul(d)) as u64);
    i += 1;
  }
  sum
}

pub fn raw_tx_dist<T: Coefficient>(coeffs: &[T], rcoeffs: &[T]) -> u64 {
  assert!(core::mem::size_of::<T>() == 2 || core::mem::size_of::<T>() == 4);
  let common = coeffs.len().min(rcoeffs.len());
  let total = coeffs.len();
  // SAFETY: slices are valid for their lengths.
  unsafe {
    if core::mem::size_of::<T>() == 2 {
      raw_tx_dist_i16(
        coeffs.as_ptr() as *const i16,
        rcoeffs.as_ptr() as *const i16,
        common,
        total,
      )
    } else {
      raw_tx_dist_i32(
        coeffs.as_ptr() as *const i32,
        rcoeffs.as_ptr() as *const i32,
        common,
        total,
      )
    }
  }
}

// SAFETY: coeffs points to len valid coefficients.
#[inline]
unsafe fn sum_abs_i16(coeffs: *const i16, len: usize) -> u32 {
  let mut acc = i32x4_splat(0);
  let mut i = 0;
  while i + 8 <= len {
    let v = load_v128(coeffs.add(i) as *const u8);
    let a = i16x8_abs(v);
    acc = i32x4_add(acc, i32x4_extend_low_i16x8(a));
    acc = i32x4_add(acc, i32x4_extend_high_i16x8(a));
    i += 8;
  }
  let mut sum = (i32x4_extract_lane::<0>(acc)
    .wrapping_add(i32x4_extract_lane::<1>(acc))
    .wrapping_add(i32x4_extract_lane::<2>(acc))
    .wrapping_add(i32x4_extract_lane::<3>(acc))) as u32;
  while i < len {
    let c = *coeffs.add(i);
    sum = sum.wrapping_add((c.wrapping_abs() as i32) as u32);
    i += 1;
  }
  sum
}

// SAFETY: coeffs points to len valid coefficients.
#[inline]
unsafe fn sum_abs_i32(coeffs: *const i32, len: usize) -> u32 {
  let mut acc = i32x4_splat(0);
  let mut i = 0;
  while i + 4 <= len {
    let v = load_v128(coeffs.add(i) as *const u8);
    acc = i32x4_add(acc, i32x4_abs(v));
    i += 4;
  }
  let mut sum = (i32x4_extract_lane::<0>(acc)
    .wrapping_add(i32x4_extract_lane::<1>(acc))
    .wrapping_add(i32x4_extract_lane::<2>(acc))
    .wrapping_add(i32x4_extract_lane::<3>(acc))) as u32;
  while i < len {
    let c = *coeffs.add(i);
    sum = sum.wrapping_add(c.wrapping_abs() as u32);
    i += 1;
  }
  sum
}

pub fn sum_abs<T: Coefficient>(coeffs: &[T]) -> u32 {
  assert!(core::mem::size_of::<T>() == 2 || core::mem::size_of::<T>() == 4);
  // SAFETY: coeffs slice is valid for its length.
  unsafe {
    if core::mem::size_of::<T>() == 2 {
      sum_abs_i16(coeffs.as_ptr() as *const i16, coeffs.len())
    } else {
      sum_abs_i32(coeffs.as_ptr() as *const i32, coeffs.len())
    }
  }
}

pub fn zero_coeffs<T: Coefficient>(dst: &mut [MaybeUninit<T>]) -> &mut [T] {
  assert!(core::mem::size_of::<T>() == 2 || core::mem::size_of::<T>() == 4);
  // SAFETY: zeroing all bytes produces a valid all-zero representation for
  // the integer coefficient types.
  unsafe {
    ptr::write_bytes(dst.as_mut_ptr(), 0, dst.len());
    slice_assume_init_mut(dst)
  }
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::frame::{AsRegion, Plane};
  use crate::util::slice_assume_init_mut;
  use rand::{rng, RngExt};

  #[test]
  fn diff_matches_scalar() {
    let mut rng = rng();
    for &(w, h) in &[(4usize, 4usize), (17, 9), (32, 16), (64, 64)] {
      let mut src1 = Plane::from_slice(&vec![0u8; w * h], w);
      let mut src2 = Plane::from_slice(&vec![0u8; w * h], w);
      for v in src1.data.iter_mut() {
        *v = rng.random();
      }
      for v in src2.data.iter_mut() {
        *v = rng.random();
      }
      let mut dst = vec![MaybeUninit::new(0i16); w * h];
      assert!(diff(&mut dst, &src1.as_region(), &src2.as_region()));
      // SAFETY: diff initializes all w * h entries on success.
      let dst = unsafe { slice_assume_init_mut(&mut dst) };
      for y in 0..h {
        for x in 0..w {
          let expected =
            src1.data[y * w + x] as i16 - src2.data[y * w + x] as i16;
          assert_eq!(dst[y * w + x], expected);
        }
      }
    }
    // High bit depth too.
    let (w, h) = (16usize, 8usize);
    let mut p1 = Plane::from_slice(&vec![0u16; w * h], w);
    let mut p2 = Plane::from_slice(&vec![0u16; w * h], w);
    for v in p1.data.iter_mut() {
      *v = rng.random_range(0..4096);
    }
    for v in p2.data.iter_mut() {
      *v = rng.random_range(0..4096);
    }
    let mut dst = vec![MaybeUninit::new(0i16); w * h];
    assert!(diff(&mut dst, &p1.as_region(), &p2.as_region()));
    // SAFETY: diff initializes all w * h entries on success.
    let dst = unsafe { slice_assume_init_mut(&mut dst) };
    for y in 0..h {
      for x in 0..w {
        let expected = p1.data[y * w + x] as i16 - p2.data[y * w + x] as i16;
        assert_eq!(dst[y * w + x], expected);
      }
    }
  }

  fn scalar_raw_tx_dist_i16(coeffs: &[i16], rcoeffs: &[i16]) -> u64 {
    coeffs
      .iter()
      .zip(rcoeffs.iter())
      .map(|(&a, &b)| {
        let c = a as i32 - b as i32;
        (c * c) as u64
      })
      .sum::<u64>()
      + coeffs[rcoeffs.len()..]
        .iter()
        .map(|&a| {
          let c = a as i32;
          (c * c) as u64
        })
        .sum::<u64>()
  }

  fn scalar_raw_tx_dist_i32(coeffs: &[i32], rcoeffs: &[i32]) -> u64 {
    coeffs
      .iter()
      .zip(rcoeffs.iter())
      .map(|(&a, &b)| {
        let c = a - b;
        (c * c) as u64
      })
      .sum::<u64>()
      + coeffs[rcoeffs.len()..].iter().map(|&a| (a * a) as u64).sum::<u64>()
  }

  #[test]
  fn raw_tx_dist_matches_scalar() {
    let mut rng = rng();
    for len in [0usize, 1, 3, 8, 9, 16, 33, 64] {
      for rlen in [0usize, len / 2, len] {
        let coeffs: Vec<i16> =
          (0..len).map(|_| rng.random_range(-1000..1000)).collect();
        let rcoeffs: Vec<i16> =
          (0..rlen).map(|_| rng.random_range(-1000..1000)).collect();
        assert_eq!(
          raw_tx_dist(&coeffs, &rcoeffs),
          scalar_raw_tx_dist_i16(&coeffs, &rcoeffs)
        );
      }
    }
    for len in [0usize, 1, 3, 4, 5, 16, 33, 64] {
      for rlen in [0usize, len / 2, len] {
        let coeffs: Vec<i32> =
          (0..len).map(|_| rng.random_range(-20000..20000)).collect();
        let rcoeffs: Vec<i32> =
          (0..rlen).map(|_| rng.random_range(-20000..20000)).collect();
        assert_eq!(
          raw_tx_dist(&coeffs, &rcoeffs),
          scalar_raw_tx_dist_i32(&coeffs, &rcoeffs)
        );
      }
    }
  }

  #[test]
  fn sum_abs_and_zero_coeffs() {
    let mut rng = rng();
    for len in [0usize, 1, 7, 8, 9, 64, 127, 128] {
      let coeffs: Vec<i16> =
        (0..len).map(|_| rng.random_range(-1000..1000)).collect();
      let expected: u32 = coeffs.iter().map(|c| u32::cast_from(c.abs())).sum();
      assert_eq!(sum_abs(&coeffs), expected);
      let coeffs32: Vec<i32> =
        (0..len).map(|_| rng.random_range(-20000..20000)).collect();
      let expected32: u32 =
        coeffs32.iter().map(|c| u32::cast_from(c.abs())).sum();
      assert_eq!(sum_abs(&coeffs32), expected32);

      let mut dst = vec![MaybeUninit::new(0x7fffi16); len];
      let out = zero_coeffs(&mut dst);
      assert_eq!(out.len(), len);
      assert!(out.iter().all(|&v| v == 0));
    }
  }
}
