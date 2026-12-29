// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Hand-written SIMD128 coefficient context computation for wasm32.

use core::arch::wasm32::*;
use core::mem::MaybeUninit;
use core::ptr;

use crate::context::av1_get_coded_tx_size;
use crate::context::transform_unit::{
  av1_nz_map_ctx_offset, TxClass, TX_PAD_END, TX_PAD_HOR,
};
use crate::transform::TxSize;
use crate::util::Coefficient;

#[inline(always)]
/// # Safety
/// `p` must be valid for a `LANES`-byte unaligned read.
unsafe fn load_u8x<const LANES: usize>(p: *const u8) -> v128 {
  if LANES == 16 {
    ptr::read_unaligned(p as *const v128)
  } else if LANES == 8 {
    let raw = ptr::read_unaligned(p as *const u64);
    i64x2_splat(raw as i64)
  } else {
    let raw = ptr::read_unaligned(p as *const u32);
    i32x4_splat(raw as i32)
  }
}

#[inline(always)]
/// # Safety
/// `p` must be valid for a `LANES`-byte unaligned write.
unsafe fn store_u8x<const LANES: usize>(p: *mut u8, v: v128) {
  if LANES == 16 {
    ptr::write_unaligned(p as *mut v128, v);
  } else if LANES == 8 {
    let raw = i64x2_extract_lane::<0>(v) as u64;
    ptr::write_unaligned(p as *mut u64, raw);
  } else {
    let raw = i32x4_extract_lane::<0>(v) as u32;
    ptr::write_unaligned(p as *mut u32, raw);
  }
}

#[inline(always)]
/// # Safety
/// `base` plus every offset in `offsets` must be valid for a `LANES`-byte
/// read.
unsafe fn stats_base<const LANES: usize>(
  base: *const u8, offsets: &[usize; 5],
) -> v128 {
  let three = u8x16_splat(3);
  let one = u8x16_splat(1);
  let four = u8x16_splat(4);
  let mut acc = u8x16_splat(0);
  let mut k = 0;
  while k < 5 {
    let v = load_u8x::<LANES>(base.add(offsets[k]));
    acc = u8x16_add(acc, u8x16_min(v, three));
    k += 1;
  }
  // Base context min((stats + 1) >> 1, 4).
  u8x16_min(u8x16_shr(u8x16_add(acc, one), 1), four)
}

// Per-column table offsets (rows 0..3 then row 4 clamped) for the three
// distinct 2D nz-map offset table shapes, indexed by min(col, 4).
static OFF2D_SQUARE: [[u8; 16]; 5] = [
  [0, 1, 6, 6, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
  [1, 6, 6, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
  [6, 6, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
  [6, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
  [21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
];
static OFF2D_TALL: [[u8; 16]; 5] = [
  [0, 11, 6, 6, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
  [11, 11, 6, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
  [11, 11, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
  [11, 11, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
  [11, 11, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
];
static OFF2D_WIDE: [[u8; 16]; 5] = [
  [0, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16],
  [16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16],
  [6, 6, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
  [6, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
  [21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
];
static OFF1D_VERT: [u8; 16] =
  [26, 31, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36, 36];

#[inline(always)]
/// # Safety
/// `cb` and `sb` must cover `h` levels for the column with valid padding
/// for every offset in `offsets`.
unsafe fn stats_column(
  cb: *const u8, sb: *mut u8, h: usize, offsets: &[usize; 5], off0: v128,
  off_hi: v128,
) {
  #[inline(always)]
  unsafe fn rows<const LANES: usize>(
    cb: *const u8, sb: *mut u8, offsets: &[usize; 5], off: v128,
  ) {
    let b = stats_base::<LANES>(cb, offsets);
    store_u8x::<LANES>(sb, u8x16_add(b, off));
  }
  match h {
    16 => rows::<16>(cb, sb, offsets, off0),
    32 => {
      rows::<16>(cb, sb, offsets, off0);
      rows::<16>(cb.add(16), sb.add(16), offsets, off_hi);
    }
    8 => rows::<8>(cb, sb, offsets, off0),
    _ => rows::<4>(cb, sb, offsets, off0),
  }
}

/// Computes non-zero map contexts for all coefficients in scan order.
/// Returns false if the scalar fallback should be used instead.
pub fn get_nz_map_contexts(
  levels: &[u8], scan: &[u16], eob: u16, tx_size: TxSize, tx_class: TxClass,
  out: &mut [MaybeUninit<i8>],
) -> bool {
  let eob_usize = usize::from(eob);
  if eob_usize == 0 || out.len() < eob_usize || scan.len() < eob_usize {
    return false;
  }
  let coded = av1_get_coded_tx_size(tx_size);
  let h = coded.height();
  let w = coded.width();
  let area = h * w;
  // For small end-of-block positions the scalar path is cheaper than
  // computing statistics for the whole block.
  if eob_usize < 4 || eob_usize * 16 < area {
    return false;
  }
  let stride = h + TX_PAD_HOR;
  if levels.len() < (w + TX_PAD_HOR) * stride + TX_PAD_END {
    return false;
  }
  let offsets: [usize; 5] = match tx_class {
    TxClass::TX_CLASS_2D => [1, stride, stride + 1, 2, 2 * stride],
    TxClass::TX_CLASS_VERT => [1, stride, 2, 3, 4],
    TxClass::TX_CLASS_HORIZ => [1, stride, 2 * stride, 3 * stride, 4 * stride],
  };
  let tx_size_idx = tx_size as usize;

  let mut stats_storage = MaybeUninit::<[u8; 1024]>::uninit();
  // SAFETY: the length check above guarantees the padded window, and
  // w,h <= 32, so every column access below stays in bounds.
  let stats: &[u8] = unsafe {
    let lv = levels.as_ptr();
    let st = stats_storage.as_mut_ptr() as *mut u8;
    match tx_class {
      TxClass::TX_CLASS_2D => {
        let table = &av1_nz_map_ctx_offset[tx_size_idx];
        let kind = table[0][1];
        let pat = if kind == 11 {
          &OFF2D_TALL
        } else if kind == 16 {
          &OFF2D_WIDE
        } else {
          &OFF2D_SQUARE
        };
        for c in 0..w {
          let cc = c.min(4);
          let off0 = ptr::read_unaligned(pat[cc].as_ptr() as *const v128);
          let off_hi = u8x16_splat(pat[cc][4]);
          stats_column(
            lv.add(c * stride),
            st.add(c * h),
            h,
            &offsets,
            off0,
            off_hi,
          );
        }
        // Position 0 always gets context 0 in 2D.
        *st = 0;
      }
      TxClass::TX_CLASS_HORIZ => {
        for c in 0..w {
          let off = u8x16_splat(26 + 5 * c.min(2) as u8);
          stats_column(
            lv.add(c * stride),
            st.add(c * h),
            h,
            &offsets,
            off,
            off,
          );
        }
      }
      TxClass::TX_CLASS_VERT => {
        let off0 = ptr::read_unaligned(OFF1D_VERT.as_ptr() as *const v128);
        let off_hi = u8x16_splat(36);
        for c in 0..w {
          stats_column(
            lv.add(c * stride),
            st.add(c * h),
            h,
            &offsets,
            off0,
            off_hi,
          );
        }
      }
    }
    core::slice::from_raw_parts(st as *const u8, area)
  };

  let last = eob_usize - 1;
  let eob_ctx = if last == 0 {
    0
  } else if last <= area / 8 {
    1
  } else if last <= area / 4 {
    2
  } else {
    3
  };
  // SAFETY: scan and out have at least eob_usize entries, and stats was
  // filled for all positions in the coded transform area.
  unsafe {
    let scan_p = scan.as_ptr();
    let out_p = out.as_mut_ptr() as *mut i8;
    let mut i = 0;
    while i + 8 <= last {
      let p0 = usize::from(*scan_p.add(i));
      let p1 = usize::from(*scan_p.add(i + 1));
      let p2 = usize::from(*scan_p.add(i + 2));
      let p3 = usize::from(*scan_p.add(i + 3));
      let p4 = usize::from(*scan_p.add(i + 4));
      let p5 = usize::from(*scan_p.add(i + 5));
      let p6 = usize::from(*scan_p.add(i + 6));
      let p7 = usize::from(*scan_p.add(i + 7));
      *out_p.add(i) = stats[p0] as i8;
      *out_p.add(i + 1) = stats[p1] as i8;
      *out_p.add(i + 2) = stats[p2] as i8;
      *out_p.add(i + 3) = stats[p3] as i8;
      *out_p.add(i + 4) = stats[p4] as i8;
      *out_p.add(i + 5) = stats[p5] as i8;
      *out_p.add(i + 6) = stats[p6] as i8;
      *out_p.add(i + 7) = stats[p7] as i8;
      i += 8;
    }
    while i + 4 <= last {
      let p0 = usize::from(*scan_p.add(i));
      let p1 = usize::from(*scan_p.add(i + 1));
      let p2 = usize::from(*scan_p.add(i + 2));
      let p3 = usize::from(*scan_p.add(i + 3));
      *out_p.add(i) = stats[p0] as i8;
      *out_p.add(i + 1) = stats[p1] as i8;
      *out_p.add(i + 2) = stats[p2] as i8;
      *out_p.add(i + 3) = stats[p3] as i8;
      i += 4;
    }
    while i < last {
      let pos = usize::from(*scan_p.add(i));
      *out_p.add(i) = stats[pos] as i8;
      i += 1;
    }
    *out_p.add(last) = eob_ctx as i8;
  }
  true
}

// SAFETY: coeffs has cols*height elements and levels has cols*levels_stride
// elements with levels_stride >= height.
#[inline]
unsafe fn init_levels_i16(
  coeffs: *const i16, levels: *mut u8, height: usize, levels_stride: usize,
  cols: usize,
) {
  let max_v = u16x8_splat(127);
  let zero = i16x8_splat(0);
  for c in 0..cols {
    let src = coeffs.add(c * height);
    let dst = levels.add(c * levels_stride);
    let mut y = 0;
    while y + 16 <= height {
      let v0 = ptr::read_unaligned(src.add(y) as *const v128);
      let v1 = ptr::read_unaligned(src.add(y + 8) as *const v128);
      let a0 = u16x8_min(i16x8_abs(v0), max_v);
      let a1 = u16x8_min(i16x8_abs(v1), max_v);
      let bytes = i8x16_narrow_i16x8(a0, a1);
      ptr::write_unaligned(dst.add(y) as *mut v128, bytes);
      y += 16;
    }
    if y + 8 <= height {
      let v = ptr::read_unaligned(src.add(y) as *const v128);
      let a = u16x8_min(i16x8_abs(v), max_v);
      let bytes = i8x16_narrow_i16x8(a, zero);
      let raw = i64x2_extract_lane::<0>(bytes) as u64;
      ptr::write_unaligned(dst.add(y) as *mut u64, raw);
      y += 8;
    }
    while y + 4 <= height {
      let raw = ptr::read_unaligned(src.add(y) as *const u64);
      let v = i64x2_splat(raw as i64);
      let a = u16x8_min(i16x8_abs(v), max_v);
      let bytes = i8x16_narrow_i16x8(a, zero);
      let out = i32x4_extract_lane::<0>(bytes) as u32;
      ptr::write_unaligned(dst.add(y) as *mut u32, out);
      y += 4;
    }
    while y < height {
      *dst.add(y) = ((*src.add(y) as i32).abs().min(127)) as u8;
      y += 1;
    }
  }
}

// SAFETY: same as init_levels_i16.
#[inline]
unsafe fn init_levels_i32(
  coeffs: *const i32, levels: *mut u8, height: usize, levels_stride: usize,
  cols: usize,
) {
  let max_v = u32x4_splat(127);
  let zero = i32x4_splat(0);
  for c in 0..cols {
    let src = coeffs.add(c * height);
    let dst = levels.add(c * levels_stride);
    let mut y = 0;
    while y + 16 <= height {
      let v0 = ptr::read_unaligned(src.add(y) as *const v128);
      let v1 = ptr::read_unaligned(src.add(y + 4) as *const v128);
      let v2 = ptr::read_unaligned(src.add(y + 8) as *const v128);
      let v3 = ptr::read_unaligned(src.add(y + 12) as *const v128);
      let a0 = u32x4_min(i32x4_abs(v0), max_v);
      let a1 = u32x4_min(i32x4_abs(v1), max_v);
      let a2 = u32x4_min(i32x4_abs(v2), max_v);
      let a3 = u32x4_min(i32x4_abs(v3), max_v);
      let n0 = i16x8_narrow_i32x4(a0, a1);
      let n1 = i16x8_narrow_i32x4(a2, a3);
      let bytes = i8x16_narrow_i16x8(n0, n1);
      ptr::write_unaligned(dst.add(y) as *mut v128, bytes);
      y += 16;
    }
    while y + 8 <= height {
      let v0 = ptr::read_unaligned(src.add(y) as *const v128);
      let v1 = ptr::read_unaligned(src.add(y + 4) as *const v128);
      let a0 = u32x4_min(i32x4_abs(v0), max_v);
      let a1 = u32x4_min(i32x4_abs(v1), max_v);
      let n = i16x8_narrow_i32x4(a0, a1);
      let bytes = i8x16_narrow_i16x8(n, zero);
      let raw = i64x2_extract_lane::<0>(bytes) as u64;
      ptr::write_unaligned(dst.add(y) as *mut u64, raw);
      y += 8;
    }
    while y + 4 <= height {
      let v = ptr::read_unaligned(src.add(y) as *const v128);
      let a = u32x4_min(i32x4_abs(v), max_v);
      let n = i16x8_narrow_i32x4(a, zero);
      let bytes = i8x16_narrow_i16x8(n, zero);
      let out = i32x4_extract_lane::<0>(bytes) as u32;
      ptr::write_unaligned(dst.add(y) as *mut u32, out);
      y += 4;
    }
    while y < height {
      *dst.add(y) = ((*src.add(y) as i64).abs().min(127)) as u8;
      y += 1;
    }
  }
}

pub fn txb_init_levels<T: Coefficient>(
  coeffs: &[T], height: usize, levels: &mut [u8], levels_stride: usize,
) {
  if height == 0 || levels_stride == 0 {
    return;
  }
  let cols = coeffs.len() / height;
  if cols == 0 {
    return;
  }
  assert!(levels_stride >= height);
  assert!(coeffs.len() >= cols * height);
  assert!(levels.len() >= (cols - 1) * levels_stride + height);
  assert!(core::mem::size_of::<T>() == 2 || core::mem::size_of::<T>() == 4);
  // SAFETY: the assertions above bound every write below.
  unsafe {
    if core::mem::size_of::<T>() == 2 {
      init_levels_i16(
        coeffs.as_ptr() as *const i16,
        levels.as_mut_ptr(),
        height,
        levels_stride,
        cols,
      );
    } else {
      init_levels_i32(
        coeffs.as_ptr() as *const i32,
        levels.as_mut_ptr(),
        height,
        levels_stride,
        cols,
      );
    }
  }
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::context::transform_unit::{
    nz_map_ctx_offset_1d, TX_PAD_2D, TX_PAD_HOR_LOG2,
  };
  use crate::util::slice_assume_init_mut;
  use rand::{rng, RngExt};

  #[test]
  fn txb_init_levels_matches_scalar() {
    let mut rng = rng();
    for &height in &[4usize, 8, 16, 32] {
      for &cols in &[1usize, 4, 8, 16, 32] {
        let stride = height + TX_PAD_HOR;
        let mut levels = vec![0xAAu8; cols * stride + 16];
        let coeffs16: Vec<i16> = (0..cols * height)
          .map(|_| rng.random_range(-20000..20000))
          .collect();
        txb_init_levels(&coeffs16, height, &mut levels, stride);
        for c in 0..cols {
          for y in 0..height {
            let cval = coeffs16[c * height + y];
            let expected = (cval as i32).abs().min(127) as u8;
            assert_eq!(
              levels[c * stride + y],
              expected,
              "txb_init_levels {:?} c={} y={}",
              coeffs16[c * height + y],
              c,
              y
            );
          }
        }

        let mut levels = vec![0xAAu8; cols * stride + 16];
        let coeffs32: Vec<i32> = (0..cols * height)
          .map(|_| rng.random_range(-200000..200000))
          .collect();
        txb_init_levels(&coeffs32, height, &mut levels, stride);
        for c in 0..cols {
          for y in 0..height {
            let cval = coeffs32[c * height + y];
            let expected = (cval as i64).abs().min(127) as u8;
            assert_eq!(levels[c * stride + y], expected);
          }
        }
      }
    }
  }

  fn scalar_ctx_from_stats(
    stats: usize, coeff_idx: usize, bhl: usize, tx_size: TxSize,
    tx_class: TxClass,
  ) -> usize {
    if (tx_class as u32 | coeff_idx as u32) == 0 {
      return 0;
    }
    let col = coeff_idx >> bhl;
    let row = coeff_idx - (col << bhl);
    let ctx = ((stats + 1) >> 1).min(4);
    ctx
      + match tx_class {
        TxClass::TX_CLASS_2D => {
          av1_nz_map_ctx_offset[tx_size as usize][row.min(4)][col.min(4)]
            as usize
        }
        TxClass::TX_CLASS_HORIZ => nz_map_ctx_offset_1d[col],
        TxClass::TX_CLASS_VERT => nz_map_ctx_offset_1d[row],
      }
  }

  fn scalar_get_nz_mag(levels: &[u8], bhl: usize, tx_class: TxClass) -> usize {
    let mut mag = levels[1].min(3) as usize;
    mag += levels[(1 << bhl) + TX_PAD_HOR].min(3) as usize;
    if tx_class == TxClass::TX_CLASS_2D {
      mag += levels[(1 << bhl) + TX_PAD_HOR + 1].min(3) as usize;
      mag += levels[2].min(3) as usize;
      mag += levels[(2 << bhl) + (2 << TX_PAD_HOR_LOG2)].min(3) as usize;
    } else if tx_class == TxClass::TX_CLASS_VERT {
      mag += levels[2].min(3) as usize;
      mag += levels[3].min(3) as usize;
      mag += levels[4].min(3) as usize;
    } else {
      mag += levels[(2 << bhl) + (2 << TX_PAD_HOR_LOG2)].min(3) as usize;
      mag += levels[(3 << bhl) + (3 << TX_PAD_HOR_LOG2)].min(3) as usize;
      mag += levels[(4 << bhl) + (4 << TX_PAD_HOR_LOG2)].min(3) as usize;
    }
    mag
  }

  fn scalar_get_nz_map_contexts(
    levels: &[u8], scan: &[u16], eob: u16, tx_size: TxSize, tx_class: TxClass,
  ) -> Vec<i8> {
    let coded = av1_get_coded_tx_size(tx_size);
    let bhl = coded.height_log2();
    let area = coded.area();
    let mut out = Vec::with_capacity(usize::from(eob));
    for (i, &pos) in scan.iter().take(usize::from(eob)).enumerate() {
      let coeff_idx = usize::from(pos);
      let ctx = if i == usize::from(eob) - 1 {
        if i == 0 {
          0
        } else if i <= area / 8 {
          1
        } else if i <= area / 4 {
          2
        } else {
          3
        }
      } else {
        let padded_idx = coeff_idx + ((coeff_idx >> bhl) << TX_PAD_HOR_LOG2);
        let stats = scalar_get_nz_mag(&levels[padded_idx..], bhl, tx_class);
        scalar_ctx_from_stats(stats, coeff_idx, bhl, tx_size, tx_class)
      };
      out.push(ctx as i8);
    }
    out
  }

  #[test]
  fn get_nz_map_contexts_matches_scalar() {
    use crate::transform::TxSize::*;
    let mut rng = rng();
    let tx_sizes = [
      TX_4X4, TX_8X8, TX_16X16, TX_32X32, TX_4X8, TX_8X4, TX_8X16, TX_16X8,
      TX_16X32, TX_32X16, TX_4X16, TX_16X4, TX_8X32, TX_32X8,
    ];
    let classes =
      [TxClass::TX_CLASS_2D, TxClass::TX_CLASS_HORIZ, TxClass::TX_CLASS_VERT];
    for &tx_size in &tx_sizes {
      let coded = av1_get_coded_tx_size(tx_size);
      let h = coded.height();
      let w = coded.width();
      let area = coded.area();
      let stride = h + TX_PAD_HOR;
      let levels_len = (w + TX_PAD_HOR) * stride + TX_PAD_END;
      assert!(levels_len <= TX_PAD_2D);
      for &tx_class in &classes {
        let eobs = [
          (area / 4).max(4).min(area) as u16,
          area as u16,
          (area / 8).max(4).min(area) as u16,
        ];
        for &eob in &eobs {
          let eob_usize = usize::from(eob);
          let mut scan: Vec<u16> = (0..area as u16).collect();
          for i in (1..area).rev() {
            let j = rng.random_range(0..=i);
            scan.swap(i, j);
          }
          let mut levels = vec![0u8; levels_len];
          for v in levels.iter_mut() {
            *v = rng.random_range(0..=6);
          }
          let mut out = vec![MaybeUninit::<i8>::uninit(); eob_usize];
          let ok = get_nz_map_contexts(
            &levels,
            &scan[..eob_usize],
            eob,
            tx_size,
            tx_class,
            &mut out,
          );
          let rust_out = scalar_get_nz_map_contexts(
            &levels,
            &scan[..eob_usize],
            eob,
            tx_size,
            tx_class,
          );
          if ok {
            // SAFETY: get_nz_map_contexts returned true, so all entries
            // were initialized.
            let out = unsafe { slice_assume_init_mut(&mut out) };
            assert_eq!(
              out,
              &rust_out[..],
              "nz map {:?} class={} eob={}",
              tx_size,
              tx_class as usize,
              eob
            );
          } else {
            assert!(
              eob_usize < 4 || eob_usize * 16 < area,
              "unexpected fallback for {:?} eob={}",
              tx_size,
              eob
            );
          }
        }
      }
    }
  }
}
