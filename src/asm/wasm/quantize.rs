// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Hand-written SIMD128 dequantization for wasm32.

use core::arch::wasm32::*;
use core::mem::MaybeUninit;
use core::ptr;

use crate::quantize::{ac_q, dc_q, get_log_tx_scale};
use crate::transform::TxSize;
use crate::util::*;

#[inline(always)]
/// # Safety
/// `p` must be valid for a 16-byte unaligned read.
unsafe fn load_v128(p: *const u8) -> v128 {
  ptr::read_unaligned(p as *const v128)
}

#[inline(always)]
unsafe fn store_v128<T>(p: *mut MaybeUninit<T>, v: v128) {
  ptr::write_unaligned(p as *mut v128, v);
}

// SAFETY: coeffs and rcoeffs have len elements.
#[inline]
unsafe fn dequantize_i16(
  coeffs: *const i16, rcoeffs: *mut MaybeUninit<i16>, len: usize,
  dc_quant: i32, ac_quant: i32, log_tx_scale: u32,
) {
  let offset = (1i32 << log_tx_scale) - 1;
  let offset_v = i32x4_splat(offset);
  let ac_v = i32x4_splat(ac_quant);
  let mut i = 0;
  if len >= 8 {
    let v = load_v128(coeffs as *const u8);
    let lo = i32x4_extend_low_i16x8(v);
    let hi = i32x4_extend_high_i16x8(v);
    let qlo = i32x4_replace_lane::<0>(ac_v, dc_quant);
    let rlo = i32x4_shr(
      i32x4_add(i32x4_mul(lo, qlo), v128_and(i32x4_shr(lo, 31), offset_v)),
      log_tx_scale,
    );
    let rhi = i32x4_shr(
      i32x4_add(i32x4_mul(hi, ac_v), v128_and(i32x4_shr(hi, 31), offset_v)),
      log_tx_scale,
    );
    let narrowed = i16x8_shuffle::<0, 2, 4, 6, 8, 10, 12, 14>(rlo, rhi);
    store_v128(rcoeffs, narrowed);
    i = 8;
  }
  while i + 8 <= len {
    let v = load_v128(coeffs.add(i) as *const u8);
    let lo = i32x4_extend_low_i16x8(v);
    let hi = i32x4_extend_high_i16x8(v);
    let rlo = i32x4_shr(
      i32x4_add(i32x4_mul(lo, ac_v), v128_and(i32x4_shr(lo, 31), offset_v)),
      log_tx_scale,
    );
    let rhi = i32x4_shr(
      i32x4_add(i32x4_mul(hi, ac_v), v128_and(i32x4_shr(hi, 31), offset_v)),
      log_tx_scale,
    );
    let narrowed = i16x8_shuffle::<0, 2, 4, 6, 8, 10, 12, 14>(rlo, rhi);
    store_v128(rcoeffs.add(i), narrowed);
    i += 8;
  }
  while i < len {
    let c = *coeffs.add(i) as i32;
    let quant = if i == 0 { dc_quant } else { ac_quant };
    let r = (c * quant + ((c >> 31) & offset)) >> (log_tx_scale as i32);
    rcoeffs.add(i).write(MaybeUninit::new(r as i16));
    i += 1;
  }
}

#[inline]
/// # Safety
/// `coeffs` and `rcoeffs` must be valid for `len` elements.
unsafe fn dequantize_i32(
  coeffs: *const i32, rcoeffs: *mut MaybeUninit<i32>, len: usize,
  dc_quant: i32, ac_quant: i32, log_tx_scale: u32,
) {
  let offset = (1i32 << log_tx_scale) - 1;
  let offset_v = i32x4_splat(offset);
  let ac_v = i32x4_splat(ac_quant);
  let mut i = 0;
  if len >= 4 {
    let v = load_v128(coeffs as *const u8);
    let q = i32x4_replace_lane::<0>(ac_v, dc_quant);
    let r = i32x4_shr(
      i32x4_add(i32x4_mul(v, q), v128_and(i32x4_shr(v, 31), offset_v)),
      log_tx_scale,
    );
    store_v128(rcoeffs, r);
    i = 4;
  }
  while i + 4 <= len {
    let v = load_v128(coeffs.add(i) as *const u8);
    let r = i32x4_shr(
      i32x4_add(i32x4_mul(v, ac_v), v128_and(i32x4_shr(v, 31), offset_v)),
      log_tx_scale,
    );
    store_v128(rcoeffs.add(i), r);
    i += 4;
  }
  while i < len {
    let c = *coeffs.add(i);
    let quant = if i == 0 { dc_quant } else { ac_quant };
    let r = (c * quant + ((c >> 31) & offset)) >> (log_tx_scale as i32);
    rcoeffs.add(i).write(MaybeUninit::new(r));
    i += 1;
  }
}

#[inline]
pub fn dequantize<T: Coefficient>(
  qindex: u8, coeffs: &[T], rcoeffs: &mut [MaybeUninit<T>], tx_size: TxSize,
  bit_depth: usize, dc_delta_q: i8, ac_delta_q: i8,
) {
  assert!(core::mem::size_of::<T>() == 2 || core::mem::size_of::<T>() == 4);
  let len = coeffs.len().min(rcoeffs.len());
  if len == 0 {
    return;
  }
  let log_tx_scale = get_log_tx_scale(tx_size) as u32;
  let dc_quant = dc_q(qindex, dc_delta_q, bit_depth).get() as i32;
  let ac_quant = ac_q(qindex, ac_delta_q, bit_depth).get() as i32;
  // SAFETY: slices are valid for len elements.
  unsafe {
    if core::mem::size_of::<T>() == 2 {
      dequantize_i16(
        coeffs.as_ptr() as *const i16,
        rcoeffs.as_mut_ptr() as *mut MaybeUninit<i16>,
        len,
        dc_quant,
        ac_quant,
        log_tx_scale,
      );
    } else {
      dequantize_i32(
        coeffs.as_ptr() as *const i32,
        rcoeffs.as_mut_ptr() as *mut MaybeUninit<i32>,
        len,
        dc_quant,
        ac_quant,
        log_tx_scale,
      );
    }
  }
}

// SAFETY: coeffs and iscan are valid for len elements.
#[inline]
unsafe fn eob_i16(
  coeffs: *const i16, iscan: *const u16, len: usize, deadzone: i16,
) -> u16 {
  let dz_v = i16x8_splat(deadzone);
  let mut maxv = i16x8_splat(0);
  let mut i = 0;
  while i + 8 <= len {
    let c = ptr::read_unaligned(coeffs.add(i) as *const v128);
    let sc = ptr::read_unaligned(iscan.add(i) as *const v128);
    let mask = i16x8_ge(i16x8_abs(c), dz_v);
    maxv = i16x8_max(maxv, v128_and(sc, mask));
    i += 8;
  }
  // Horizontal max: 8 lanes -> 1.
  maxv = i16x8_max(maxv, i16x8_shuffle::<4, 5, 6, 7, 0, 1, 2, 3>(maxv, maxv));
  maxv = i16x8_max(maxv, i16x8_shuffle::<2, 3, 0, 1, 6, 7, 4, 5>(maxv, maxv));
  maxv = i16x8_max(maxv, i16x8_shuffle::<1, 0, 3, 2, 5, 4, 7, 6>(maxv, maxv));
  let mut max = i16x8_extract_lane::<0>(maxv);
  while i < len {
    let c = *coeffs.add(i);
    if c.abs() >= deadzone {
      max = max.max(*iscan.add(i) as i16);
    }
    i += 1;
  }
  max as u16
}

// SAFETY: coeffs and iscan are valid for len elements.
#[inline]
unsafe fn eob_i32(
  coeffs: *const i32, iscan: *const u16, len: usize, deadzone: i32,
) -> u16 {
  let dz_v = i32x4_splat(deadzone);
  let mut maxv = i32x4_splat(0);
  let mut i = 0;
  while i + 4 <= len {
    let c = ptr::read_unaligned(coeffs.add(i) as *const v128);
    let raw = ptr::read_unaligned(iscan.add(i) as *const u64);
    let sc = u32x4_extend_low_u16x8(i64x2_splat(raw as i64));
    let mask = i32x4_ge(i32x4_abs(c), dz_v);
    maxv = i32x4_max(maxv, v128_and(sc, mask));
    i += 4;
  }
  maxv = i32x4_max(maxv, i32x4_shuffle::<2, 3, 0, 1>(maxv, maxv));
  maxv = i32x4_max(maxv, i32x4_shuffle::<1, 0, 3, 2>(maxv, maxv));
  let mut max = i32x4_extract_lane::<0>(maxv);
  while i < len {
    let c = *coeffs.add(i);
    if c.abs() >= deadzone {
      max = max.max(*iscan.add(i) as i32);
    }
    i += 1;
  }
  max as u16
}

pub fn eob_minus_one<T: Coefficient>(
  coeffs: &[T], iscan: &[u16], deadzone: T,
) -> u16 {
  assert!(core::mem::size_of::<T>() == 2 || core::mem::size_of::<T>() == 4);
  let len = coeffs.len().min(iscan.len());
  // SAFETY: pointers are valid for len elements; deadzone is read as its raw
  // bit representation matching the coefficient type.
  unsafe {
    if core::mem::size_of::<T>() == 2 {
      let dz = ptr::read(&deadzone as *const T as *const i16);
      eob_i16(coeffs.as_ptr() as *const i16, iscan.as_ptr(), len, dz)
    } else {
      let dz = ptr::read(&deadzone as *const T as *const i32);
      eob_i32(coeffs.as_ptr() as *const i32, iscan.as_ptr(), len, dz)
    }
  }
}

#[inline(always)]
const fn divu_pair_raw(x: u32, mul: (u32, u32, u32)) -> u32 {
  let x = x as u64;
  let (a, b, shift) = mul;
  ((a as u64 * x + b as u64) >> (32 + shift)) as u32
}

#[inline(always)]
/// # Safety
/// `eob` scan positions must index valid entries in `coeffs` and
/// `qcoeffs`, and `scan` must contain at least `eob` entries.
unsafe fn quantize_ac_i16(
  coeffs: *const i16, qcoeffs: *mut i16, scan: *const u16, eob: usize,
  log_tx_scale: u32, ac_quant: u32, ac_offset0: u32, ac_offset1: u32,
  ac_mul_add: (u32, u32, u32),
) {
  let mut inv_mode: u32 = 0;
  macro_rules! step {
    ($i:expr) => {{
      let pos = *scan.add($i) as usize;
      let coeff = (*coeffs.add(pos) as i32) << log_tx_scale;
      let sign = coeff >> 31;
      let abs_coeff = (coeff ^ sign).wrapping_sub(sign) as u32;
      let level0 = divu_pair_raw(abs_coeff, ac_mul_add);
      let offset = if level0 > inv_mode { ac_offset1 } else { ac_offset0 };
      let abs_q =
        level0 + ((abs_coeff + offset) >= (level0 + 1) * ac_quant) as u32;
      let t = if abs_q != 0 { inv_mode } else { 1 };
      inv_mode = t & ((abs_q <= 1) as u32);
      let signed = (abs_q as i32 ^ sign).wrapping_sub(sign);
      *qcoeffs.add(pos) = signed as i16;
    }};
  }
  let mut i = 1;
  while i + 4 <= eob {
    step!(i);
    step!(i + 1);
    step!(i + 2);
    step!(i + 3);
    i += 4;
  }
  if i + 2 <= eob {
    step!(i);
    step!(i + 1);
    i += 2;
  }
  if i < eob {
    step!(i);
  }
  let _ = inv_mode;
}

#[inline(always)]
/// # Safety
/// `eob` scan positions must index valid entries in `coeffs` and
/// `qcoeffs`, and `scan` must contain at least `eob` entries.
unsafe fn quantize_ac_i32(
  coeffs: *const i32, qcoeffs: *mut i32, scan: *const u16, eob: usize,
  log_tx_scale: u32, ac_quant: u32, ac_offset0: u32, ac_offset1: u32,
  ac_mul_add: (u32, u32, u32),
) {
  let mut inv_mode: u32 = 0;
  for i in 1..eob {
    let pos = *scan.add(i) as usize;
    let coeff = (*coeffs.add(pos)) << log_tx_scale;
    let sign = coeff >> 31;
    let abs_coeff = (coeff ^ sign).wrapping_sub(sign) as u32;
    let level0 = divu_pair_raw(abs_coeff, ac_mul_add);
    let offset = if level0 > inv_mode { ac_offset1 } else { ac_offset0 };
    let abs_q =
      level0 + ((abs_coeff + offset) >= (level0 + 1) * ac_quant) as u32;
    let t = if abs_q != 0 { inv_mode } else { 1 };
    inv_mode = t & ((abs_q <= 1) as u32);
    let signed = (abs_q as i32 ^ sign).wrapping_sub(sign);
    *qcoeffs.add(pos) = signed;
  }
}

pub fn quantize_ac<T: Coefficient>(
  coeffs: &[T], qcoeffs: &mut [T], scan: &[u16], eob: usize,
  log_tx_scale: usize, ac_quant: u32, ac_offset0: u32, ac_offset1: u32,
  ac_mul_add: (u32, u32, u32),
) {
  if eob <= 1 {
    return;
  }
  assert!(core::mem::size_of::<T>() == 2 || core::mem::size_of::<T>() == 4);
  assert!(eob <= coeffs.len());
  assert!(eob <= qcoeffs.len());
  assert!(eob <= scan.len());
  // SAFETY: the bounds assert above ensure scan, coeffs and qcoeffs are
  // accessed only at scan positions inside the coded transform block.
  unsafe {
    if core::mem::size_of::<T>() == 2 {
      quantize_ac_i16(
        coeffs.as_ptr() as *const i16,
        qcoeffs.as_mut_ptr() as *mut i16,
        scan.as_ptr(),
        eob,
        log_tx_scale as u32,
        ac_quant,
        ac_offset0,
        ac_offset1,
        ac_mul_add,
      );
    } else {
      quantize_ac_i32(
        coeffs.as_ptr() as *const i32,
        qcoeffs.as_mut_ptr() as *mut i32,
        scan.as_ptr(),
        eob,
        log_tx_scale as u32,
        ac_quant,
        ac_offset0,
        ac_offset1,
        ac_mul_add,
      );
    }
  }
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::util::slice_assume_init_mut;
  use rand::{rng, RngExt};
  use std::num::{NonZeroU32, NonZeroU64};

  fn divu_gen(d: NonZeroU32) -> (u32, u32, u32) {
    let nbits = (core::mem::size_of_val(&d) as u64) * 8;
    let m = nbits - d.leading_zeros() as u64 - 1;
    if d.is_power_of_two() {
      (0xFFFF_FFFF, 0xFFFF_FFFF, m as u32)
    } else {
      let d = NonZeroU64::from(d);
      let t = (1u64 << (m + nbits)) / d;
      let d = d.get();
      let r = (t * d + d) & ((1 << nbits) - 1);
      if r <= 1u64 << m {
        (t as u32 + 1, 0u32, m as u32)
      } else {
        (t as u32, t as u32, m as u32)
      }
    }
  }

  fn divu_pair(x: u32, d: (u32, u32, u32)) -> u32 {
    let x = x as u64;
    let (a, b, shift) = d;
    let shift = shift as u64;
    let a = a as u64;
    let b = b as u64;
    (((a * x + b) >> 32) >> shift) as u32
  }

  #[test]
  fn dequantize_matches_scalar() {
    let mut rng = rng();
    let tx_sizes = [
      TxSize::TX_4X4,
      TxSize::TX_8X8,
      TxSize::TX_16X16,
      TxSize::TX_32X32,
      TxSize::TX_64X64,
      TxSize::TX_16X8,
      TxSize::TX_8X16,
    ];
    for &tx_size in &tx_sizes {
      for bd in [8usize, 10, 12] {
        for qindex in [10u8, 50, 120, 200] {
          for (dc_delta_q, ac_delta_q) in [(0i8, 0i8), (-3, 4)] {
            let area = tx_size.area();
            let log_tx_scale = get_log_tx_scale(tx_size) as i32;
            let offset = (1 << log_tx_scale) - 1;
            let dc_quant = dc_q(qindex, dc_delta_q, bd).get() as i32;
            let ac_quant = ac_q(qindex, ac_delta_q, bd).get() as i32;

            let coeffs16: Vec<i16> =
              (0..area).map(|_| rng.random_range(-200..200)).collect();
            let mut out16 = vec![MaybeUninit::new(0i16); area];
            dequantize(
              qindex, &coeffs16, &mut out16, tx_size, bd, dc_delta_q,
              ac_delta_q,
            );
            // SAFETY: dequantize initialized all output entries.
            let out16 = unsafe { slice_assume_init_mut(&mut out16) };
            for (i, (&c, &r)) in coeffs16.iter().zip(out16.iter()).enumerate()
            {
              let quant = if i == 0 { dc_quant } else { ac_quant };
              let c = c as i32;
              let expected =
                ((c * quant + ((c >> 31) & offset)) >> log_tx_scale) as i16;
              assert_eq!(
                r, expected,
                "dequant i16 {:?} bd={} q={}",
                tx_size, bd, qindex
              );
            }

            let coeffs32: Vec<i32> =
              (0..area).map(|_| rng.random_range(-200..200)).collect();
            let mut out32 = vec![MaybeUninit::new(0i32); area];
            dequantize(
              qindex, &coeffs32, &mut out32, tx_size, bd, dc_delta_q,
              ac_delta_q,
            );
            // SAFETY: dequantize initialized all output entries.
            let out32 = unsafe { slice_assume_init_mut(&mut out32) };
            for (i, (&c, &r)) in coeffs32.iter().zip(out32.iter()).enumerate()
            {
              let quant = if i == 0 { dc_quant } else { ac_quant };
              let expected =
                (c * quant + ((c >> 31) & offset)) >> log_tx_scale;
              assert_eq!(
                r, expected,
                "dequant i32 {:?} bd={} q={}",
                tx_size, bd, qindex
              );
            }
          }
        }
      }
    }
  }

  #[test]
  fn eob_minus_one_matches_scalar() {
    let mut rng = rng();
    for len in [0usize, 1, 8, 9, 31, 32, 64, 1024] {
      let iscan: Vec<u16> = (0..len).map(|i| (len - 1 - i) as u16).collect();
      let coeffs16: Vec<i16> =
        (0..len).map(|_| rng.random_range(-100..100)).collect();
      let dz16 = 17i16;
      let expected16 = iscan
        .iter()
        .zip(coeffs16.iter())
        .map(|(&i, &c)| if c.abs() >= dz16 { i } else { 0 })
        .max()
        .unwrap_or(0);
      assert_eq!(eob_minus_one(&coeffs16, &iscan, dz16), expected16);

      let coeffs32: Vec<i32> =
        (0..len).map(|_| rng.random_range(-100..100)).collect();
      let dz32 = 17i32;
      let expected32 = iscan
        .iter()
        .zip(coeffs32.iter())
        .map(|(&i, &c)| if c.abs() >= dz32 { i } else { 0 })
        .max()
        .unwrap_or(0);
      assert_eq!(eob_minus_one(&coeffs32, &iscan, dz32), expected32);
    }
  }

  #[test]
  fn quantize_ac_matches_scalar() {
    let mut rng = rng();
    for len in [8usize, 16, 32, 64, 256] {
      let scan: Vec<u16> = (0..len as u16).collect();
      for log_tx_scale in [0usize, 1, 2] {
        for ac_quant in [16u32, 37, 128, 1024] {
          let mul_add = divu_gen(NonZeroU32::new(ac_quant).unwrap());
          let ac_offset0 = ac_quant * 98 / 256;
          let ac_offset1 = ac_quant * 109 / 256;
          for eob in [0usize, 1, 2, 5, len] {
            let coeffs16: Vec<i16> =
              (0..len).map(|_| rng.random_range(-4000..4000)).collect();
            let mut qcoeffs16: Vec<i16> =
              (0..len).map(|_| rng.random_range(-1000..1000)).collect();
            let mut ref16 = qcoeffs16.clone();
            quantize_ac(
              &coeffs16,
              &mut qcoeffs16,
              &scan,
              eob,
              log_tx_scale,
              ac_quant,
              ac_offset0,
              ac_offset1,
              mul_add,
            );
            scalar_quantize_ac(
              &coeffs16,
              &mut ref16,
              &scan,
              eob,
              log_tx_scale as u32,
              ac_quant,
              ac_offset0,
              ac_offset1,
              mul_add,
            );
            assert_eq!(qcoeffs16, ref16);

            let coeffs32: Vec<i32> =
              (0..len).map(|_| rng.random_range(-400000..400000)).collect();
            let mut qcoeffs32: Vec<i32> =
              (0..len).map(|_| rng.random_range(-1000..1000)).collect();
            let mut ref32 = qcoeffs32.clone();
            quantize_ac(
              &coeffs32,
              &mut qcoeffs32,
              &scan,
              eob,
              log_tx_scale,
              ac_quant,
              ac_offset0,
              ac_offset1,
              mul_add,
            );
            scalar_quantize_ac(
              &coeffs32,
              &mut ref32,
              &scan,
              eob,
              log_tx_scale as u32,
              ac_quant,
              ac_offset0,
              ac_offset1,
              mul_add,
            );
            assert_eq!(qcoeffs32, ref32);
          }
        }
      }
    }
  }

  #[allow(clippy::too_many_arguments)]
  fn scalar_quantize_ac<T: Coefficient>(
    coeffs: &[T], qcoeffs: &mut [T], scan: &[u16], eob: usize,
    log_tx_scale: u32, ac_quant: u32, ac_offset0: u32, ac_offset1: u32,
    ac_mul_add: (u32, u32, u32),
  ) {
    let mut level_mode: u32 = 1;
    for &pos in scan.iter().take(eob).skip(1) {
      let coeff = i32::cast_from(coeffs[pos as usize]) << log_tx_scale;
      let abs_coeff = coeff.unsigned_abs();
      let level0 = divu_pair(abs_coeff, ac_mul_add);
      let offset =
        if level0 > 1 - level_mode { ac_offset1 } else { ac_offset0 };
      let abs_qcoeff: u32 =
        level0 + (abs_coeff + offset >= (level0 + 1) * ac_quant) as u32;
      if level_mode != 0 && abs_qcoeff == 0 {
        level_mode = 0;
      } else if abs_qcoeff > 1 {
        level_mode = 1;
      }
      let signed =
        if coeff < 0 { -(abs_qcoeff as i32) } else { abs_qcoeff as i32 };
      qcoeffs[pos as usize] = T::cast_from(signed);
    }
  }
}
