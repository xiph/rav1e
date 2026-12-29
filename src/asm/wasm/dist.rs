// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Hand-written SIMD128 implementations of distortion metrics for wasm32.

use core::arch::wasm32::*;
use core::ptr;

use crate::cpu_features::CpuFeatureLevel;
use crate::dist::rust;
use crate::partition::BlockSize;
use crate::rdo::DistortionScale;
use crate::tiling::Area;
use crate::tiling::PlaneRegion;
use crate::util::*;

#[inline(always)]
fn hsum_u32x4(v: v128) -> u32 {
  u32x4_extract_lane::<0>(v)
    .wrapping_add(u32x4_extract_lane::<1>(v))
    .wrapping_add(u32x4_extract_lane::<2>(v))
    .wrapping_add(u32x4_extract_lane::<3>(v))
}

const _: () = assert!(crate::encoder::IMPORTANCE_BLOCK_SIZE >> 1 == 4);

#[inline]
/// # Safety
/// `src` and `dst` must point to valid `w x h` planes with the given
/// byte strides.
unsafe fn sad_u8(
  src: *const u8, src_stride: usize, dst: *const u8, dst_stride: usize,
  w: usize, h: usize,
) -> u32 {
  let mut acc = u32x4_splat(0);
  for y in 0..h {
    let srow = src.add(y * src_stride);
    let drow = dst.add(y * dst_stride);
    let mut row = u16x8_splat(0);
    let mut x = 0;
    while x + 16 <= w {
      // SAFETY: x + 16 <= w, row has at least w valid bytes.
      let a = v128_load(srow.add(x) as *const v128);
      let b = v128_load(drow.add(x) as *const v128);
      let diff = u8x16_sub(u8x16_max(a, b), u8x16_min(a, b));
      row = u16x8_add(
        row,
        u16x8_add(u16x8_extend_low_u8x16(diff), u16x8_extend_high_u8x16(diff)),
      );
      x += 16;
    }
    if x < w {
      // Remaining block widths are 4 or 8.
      let diff = if w - x >= 8 {
        let a = v128_load64_zero(srow.add(x) as *const u64);
        let b = v128_load64_zero(drow.add(x) as *const u64);
        u8x16_sub(u8x16_max(a, b), u8x16_min(a, b))
      } else {
        let a = v128_load32_zero(srow.add(x) as *const u32);
        let b = v128_load32_zero(drow.add(x) as *const u32);
        u8x16_sub(u8x16_max(a, b), u8x16_min(a, b))
      };
      row = u16x8_add(row, u16x8_extend_low_u8x16(diff));
    }
    acc = u32x4_add(acc, u32x4_extend_low_u16x8(row));
    acc = u32x4_add(acc, u32x4_extend_high_u16x8(row));
  }
  hsum_u32x4(acc)
}

#[inline]
/// # Safety
/// `src` and `dst` must point to valid `w x h` planes with the given
/// element strides.
unsafe fn sad_u16(
  src: *const u16, src_stride: usize, dst: *const u16, dst_stride: usize,
  w: usize, h: usize,
) -> u32 {
  let mut acc = u32x4_splat(0);
  for y in 0..h {
    let srow = src.add(y * src_stride);
    let drow = dst.add(y * dst_stride);
    let mut row = u16x8_splat(0);
    let mut x = 0;
    while x + 8 <= w {
      let a = v128_load(srow.add(x) as *const v128);
      let b = v128_load(drow.add(x) as *const v128);
      let diff = i16x8_abs(i16x8_sub(a, b));
      row = u16x8_add(row, diff);
      x += 8;
    }
    if x < w {
      // Remaining block width is 4.
      let a = v128_load64_zero(srow.add(x) as *const u64);
      let b = v128_load64_zero(drow.add(x) as *const u64);
      let diff = i16x8_abs(i16x8_sub(a, b));
      row = u16x8_add(row, diff);
    }
    acc = u32x4_add(acc, u32x4_extend_low_u16x8(row));
    acc = u32x4_add(acc, u32x4_extend_high_u16x8(row));
  }
  hsum_u32x4(acc)
}

#[inline(always)]
#[allow(clippy::let_and_return)]
pub fn get_sad<T: Pixel>(
  src: &PlaneRegion<'_, T>, dst: &PlaneRegion<'_, T>, w: usize, h: usize,
  bit_depth: usize, cpu: CpuFeatureLevel,
) -> u32 {
  let bsize_opt = BlockSize::from_width_and_height_opt(w, h);
  assert!(src.rect().width >= w && src.rect().height >= h);
  assert!(dst.rect().width >= w && dst.rect().height >= h);

  let call_rust = || rust::get_sad(src, dst, w, h, bit_depth, cpu);

  #[cfg(feature = "check_asm")]
  let ref_dist = call_rust();

  let dist = match (bsize_opt, T::type_enum()) {
    (Err(_), _) => call_rust(),
    (Ok(_), PixelType::U8) => {
      // SAFETY: data_ptr and stride describe the plane region.
      unsafe {
        sad_u8(
          src.data_ptr() as *const u8,
          T::to_asm_stride(src.plane_cfg.stride) as usize,
          dst.data_ptr() as *const u8,
          T::to_asm_stride(dst.plane_cfg.stride) as usize,
          w,
          h,
        )
      }
    }
    (Ok(_), PixelType::U16) => {
      // SAFETY: data_ptr and stride describe the plane region.
      unsafe {
        sad_u16(
          src.data_ptr() as *const u16,
          T::to_asm_stride(src.plane_cfg.stride) as usize / 2,
          dst.data_ptr() as *const u16,
          T::to_asm_stride(dst.plane_cfg.stride) as usize / 2,
          w,
          h,
        )
      }
    }
  };

  #[cfg(feature = "check_asm")]
  assert_eq!(dist, ref_dist);

  dist
}

#[inline(always)]
fn hadamard4_lanes_i32(v: v128) -> v128 {
  let sw = i32x4_shuffle::<1, 0, 3, 2>(v, v);
  let sum = i32x4_add(v, sw);
  let diff = i32x4_sub(v, sw);
  let p = i32x4_shuffle::<0, 4, 2, 6>(sum, diff);
  let sw2 = i32x4_shuffle::<2, 3, 0, 1>(p, p);
  let sum2 = i32x4_add(p, sw2);
  let diff2 = i32x4_sub(p, sw2);
  i32x4_shuffle::<0, 1, 4, 5>(sum2, diff2)
}

#[inline(always)]
fn hadamard8_lanes_i16(v: v128) -> v128 {
  let sw = i16x8_shuffle::<1, 0, 3, 2, 5, 4, 7, 6>(v, v);
  let sum = i16x8_add(v, sw);
  let diff = i16x8_sub(v, sw);
  let p = i16x8_shuffle::<0, 8, 2, 10, 4, 12, 6, 14>(sum, diff);
  let sw2 = i16x8_shuffle::<2, 3, 0, 1, 6, 7, 4, 5>(p, p);
  let sum2 = i16x8_add(p, sw2);
  let diff2 = i16x8_sub(p, sw2);
  let q = i16x8_shuffle::<0, 1, 8, 9, 4, 5, 12, 13>(sum2, diff2);
  let sw3 = i16x8_shuffle::<4, 5, 6, 7, 0, 1, 2, 3>(q, q);
  let sum3 = i16x8_add(q, sw3);
  let diff3 = i16x8_sub(q, sw3);
  i16x8_shuffle::<0, 1, 2, 3, 8, 9, 10, 11>(sum3, diff3)
}

#[inline(always)]
fn hadamard8_lanes_i32_halves(l: v128, h: v128) -> (v128, v128) {
  let l = hadamard4_lanes_i32(l);
  let h = hadamard4_lanes_i32(h);
  (i32x4_add(l, h), i32x4_sub(l, h))
}

#[inline(always)]
fn hadamard8_rows_i16(rows: &mut [v128; 8]) {
  for i in (0..8).step_by(2) {
    let (a, b) = (rows[i], rows[i + 1]);
    rows[i] = i16x8_add(a, b);
    rows[i + 1] = i16x8_sub(a, b);
  }
  for &(i, j) in &[(0, 2), (1, 3), (4, 6), (5, 7)] {
    let (a, b) = (rows[i], rows[j]);
    rows[i] = i16x8_add(a, b);
    rows[j] = i16x8_sub(a, b);
  }
  for &(i, j) in &[(0, 4), (1, 5), (2, 6), (3, 7)] {
    let (a, b) = (rows[i], rows[j]);
    rows[i] = i16x8_add(a, b);
    rows[j] = i16x8_sub(a, b);
  }
}

#[inline(always)]
fn hadamard8_rows_i32(rows: &mut [v128; 8]) {
  for i in (0..8).step_by(2) {
    let (a, b) = (rows[i], rows[i + 1]);
    rows[i] = i32x4_add(a, b);
    rows[i + 1] = i32x4_sub(a, b);
  }
  for &(i, j) in &[(0, 2), (1, 3), (4, 6), (5, 7)] {
    let (a, b) = (rows[i], rows[j]);
    rows[i] = i32x4_add(a, b);
    rows[j] = i32x4_sub(a, b);
  }
  for &(i, j) in &[(0, 4), (1, 5), (2, 6), (3, 7)] {
    let (a, b) = (rows[i], rows[j]);
    rows[i] = i32x4_add(a, b);
    rows[j] = i32x4_sub(a, b);
  }
}

#[inline(always)]
fn hadamard4_rows_i32(rows: &mut [v128; 4]) {
  let (a, b) = (rows[0], rows[1]);
  rows[0] = i32x4_add(a, b);
  rows[1] = i32x4_sub(a, b);
  let (a, b) = (rows[2], rows[3]);
  rows[2] = i32x4_add(a, b);
  rows[3] = i32x4_sub(a, b);
  let (a, b) = (rows[0], rows[2]);
  rows[0] = i32x4_add(a, b);
  rows[2] = i32x4_sub(a, b);
  let (a, b) = (rows[1], rows[3]);
  rows[1] = i32x4_add(a, b);
  rows[3] = i32x4_sub(a, b);
}

// SAFETY: src and dst point to valid 8x8 blocks with the given byte strides.
#[inline]
unsafe fn chunk_satd8_u8(
  src: *const u8, dst: *const u8, src_stride: usize, dst_stride: usize,
) -> u32 {
  let mut rows = [i16x8_splat(0); 8];
  for y in 0..8 {
    // SAFETY: Row y has 8 valid bytes.
    let a = u16x8_extend_low_u8x16(v128_load64_zero(
      src.add(y * src_stride) as *const u64
    ));
    let b = u16x8_extend_low_u8x16(v128_load64_zero(
      dst.add(y * dst_stride) as *const u64
    ));
    rows[y] = i16x8_sub(a, b);
  }
  hadamard8_rows_i16(&mut rows);
  let mut acc = u32x4_splat(0);
  for row in rows.iter_mut() {
    *row = hadamard8_lanes_i16(*row);
    let abs = i16x8_abs(*row);
    acc = u32x4_add(acc, u32x4_extend_low_u16x8(abs));
    acc = u32x4_add(acc, u32x4_extend_high_u16x8(abs));
  }
  hsum_u32x4(acc)
}

// SAFETY: src and dst point to valid 4x4 blocks with the given byte strides.
#[inline]
unsafe fn chunk_satd4_u8(
  src: *const u8, dst: *const u8, src_stride: usize, dst_stride: usize,
) -> u32 {
  let mut rows = [i32x4_splat(0); 4];
  for y in 0..4 {
    let a = i32x4_extend_low_i16x8(u16x8_extend_low_u8x16(v128_load32_zero(
      src.add(y * src_stride) as *const u32,
    )));
    let b = i32x4_extend_low_i16x8(u16x8_extend_low_u8x16(v128_load32_zero(
      dst.add(y * dst_stride) as *const u32,
    )));
    rows[y] = i32x4_sub(a, b);
  }
  hadamard4_rows_i32(&mut rows);
  let mut acc = i32x4_splat(0);
  for row in rows.iter_mut() {
    *row = hadamard4_lanes_i32(*row);
    acc = i32x4_add(acc, i32x4_abs(*row));
  }
  hsum_u32x4(acc)
}

// SAFETY: src and dst point to valid 8x8 blocks with the given element strides.
#[inline]
unsafe fn chunk_satd8_u16(
  src: *const u16, dst: *const u16, src_stride: usize, dst_stride: usize,
) -> u32 {
  let mut lo = [i32x4_splat(0); 8];
  let mut hi = [i32x4_splat(0); 8];
  for y in 0..8 {
    let a = v128_load(src.add(y * src_stride) as *const v128);
    let b = v128_load(dst.add(y * dst_stride) as *const v128);
    lo[y] = i32x4_sub(u32x4_extend_low_u16x8(a), u32x4_extend_low_u16x8(b));
    hi[y] = i32x4_sub(u32x4_extend_high_u16x8(a), u32x4_extend_high_u16x8(b));
  }
  hadamard8_rows_i32(&mut lo);
  hadamard8_rows_i32(&mut hi);
  let mut acc = i32x4_splat(0);
  for y in 0..8 {
    let (l, h) = hadamard8_lanes_i32_halves(lo[y], hi[y]);
    acc = i32x4_add(acc, i32x4_abs(l));
    acc = i32x4_add(acc, i32x4_abs(h));
  }
  hsum_u32x4(acc)
}

// SAFETY: src and dst point to valid 4x4 blocks with the given element strides.
#[inline]
unsafe fn chunk_satd4_u16(
  src: *const u16, dst: *const u16, src_stride: usize, dst_stride: usize,
) -> u32 {
  let mut rows = [i32x4_splat(0); 4];
  for y in 0..4 {
    let a = v128_load64_zero(src.add(y * src_stride) as *const u64);
    let b = v128_load64_zero(dst.add(y * dst_stride) as *const u64);
    rows[y] = i32x4_sub(u32x4_extend_low_u16x8(a), u32x4_extend_low_u16x8(b));
  }
  hadamard4_rows_i32(&mut rows);
  let mut acc = i32x4_splat(0);
  for row in rows.iter_mut() {
    *row = hadamard4_lanes_i32(*row);
    acc = i32x4_add(acc, i32x4_abs(*row));
  }
  hsum_u32x4(acc)
}

#[inline(always)]
#[allow(clippy::let_and_return)]
pub fn get_satd<T: Pixel>(
  src: &PlaneRegion<'_, T>, dst: &PlaneRegion<'_, T>, w: usize, h: usize,
  bit_depth: usize, cpu: CpuFeatureLevel,
) -> u32 {
  assert!(w <= 128 && h <= 128);
  assert!(src.rect().width >= w && src.rect().height >= h);
  assert!(dst.rect().width >= w && dst.rect().height >= h);
  let size = w.min(h).min(8);
  if (size != 4 && size != 8)
    || !matches!(T::type_enum(), PixelType::U8 | PixelType::U16)
  {
    return rust::get_satd(src, dst, w, h, bit_depth, cpu);
  }

  #[cfg(feature = "check_asm")]
  let ref_dist = rust::get_satd(src, dst, w, h, bit_depth, cpu);

  let is_u8 = T::type_enum() == PixelType::U8;
  let src_stride = T::to_asm_stride(src.plane_cfg.stride) as usize;
  let dst_stride = T::to_asm_stride(dst.plane_cfg.stride) as usize;
  let elem_size = T::to_asm_stride(1) as usize;
  let src_base = src.data_ptr() as *const u8;
  let dst_base = dst.data_ptr() as *const u8;

  let mut sum: u64 = 0;
  for chunk_y in (0..h).step_by(size) {
    let chunk_h = (h - chunk_y).min(size);
    for chunk_x in (0..w).step_by(size) {
      let chunk_w = (w - chunk_x).min(size);
      if chunk_w != size || chunk_h != size {
        let area = Area::Rect {
          x: chunk_x as isize,
          y: chunk_y as isize,
          width: chunk_w,
          height: chunk_h,
        };
        let chunk_org = src.subregion(area);
        let chunk_ref = dst.subregion(area);
        sum += rust::get_sad(
          &chunk_org, &chunk_ref, chunk_w, chunk_h, bit_depth, cpu,
        ) as u64;
        continue;
      }
      // SAFETY: Full chunk is inside the plane regions.
      sum += unsafe {
        let s = src_base.add(chunk_y * src_stride + chunk_x * elem_size);
        let d = dst_base.add(chunk_y * dst_stride + chunk_x * elem_size);
        if is_u8 {
          if size == 8 {
            chunk_satd8_u8(s, d, src_stride, dst_stride) as u64
          } else {
            chunk_satd4_u8(s, d, src_stride, dst_stride) as u64
          }
        } else if size == 8 {
          chunk_satd8_u16(
            s as *const u16,
            d as *const u16,
            src_stride / 2,
            dst_stride / 2,
          ) as u64
        } else {
          chunk_satd4_u16(
            s as *const u16,
            d as *const u16,
            src_stride / 2,
            dst_stride / 2,
          ) as u64
        }
      };
    }
  }

  let ln = msb(size as i32) as u64;
  let dist = ((sum + (1 << ln >> 1)) >> ln) as u32;

  #[cfg(feature = "check_asm")]
  assert_eq!(dist, ref_dist);

  dist
}

// SAFETY: src and dst point to valid 4x4-aligned blocks with the given strides.
#[inline]
unsafe fn weighted_sse_u8(
  src: *const u8, src_stride: usize, dst: *const u8, dst_stride: usize,
  scale: *const u32, scale_stride: usize, w: usize, h: usize,
) -> u64 {
  let cx_n = w / 4;
  let cy_n = h / 4;
  let mut total: u64 = 0;
  for ry in 0..cy_n {
    let srow = src.add(ry * 4 * src_stride);
    let drow = dst.add(ry * 4 * dst_stride);
    let scl = scale.add(ry * scale_stride);
    for cx in 0..cx_n {
      let mut acc = i32x4_splat(0);
      for y in 0..4 {
        let a =
          v128_load32_zero(srow.add(y * src_stride + cx * 4) as *const u32);
        let b =
          v128_load32_zero(drow.add(y * dst_stride + cx * 4) as *const u32);
        let d = i32x4_sub(
          i32x4_extend_low_i16x8(u16x8_extend_low_u8x16(a)),
          i32x4_extend_low_i16x8(u16x8_extend_low_u8x16(b)),
        );
        acc = i32x4_add(acc, i32x4_mul(d, d));
      }
      let sum = hsum_u32x4(acc) as u64;
      let s = *scl.add(cx) as u64;
      const SHIFT: u32 = rust::GET_WEIGHTED_SSE_SHIFT as u32;
      total += (sum * s + ((1u64 << SHIFT) >> 1)) >> SHIFT;
    }
  }
  total
}

// SAFETY: src and dst point to valid 4x4-aligned blocks with element strides.
#[inline]
unsafe fn weighted_sse_u16(
  src: *const u16, src_stride: usize, dst: *const u16, dst_stride: usize,
  scale: *const u32, scale_stride: usize, w: usize, h: usize,
) -> u64 {
  let cx_n = w / 4;
  let cy_n = h / 4;
  let mut total: u64 = 0;
  for ry in 0..cy_n {
    let srow = src.add(ry * 4 * src_stride);
    let drow = dst.add(ry * 4 * dst_stride);
    let scl = scale.add(ry * scale_stride);
    for cx in 0..cx_n {
      let mut acc = i32x4_splat(0);
      for y in 0..4 {
        let a =
          v128_load64_zero(srow.add(y * src_stride + cx * 4) as *const u64);
        let b =
          v128_load64_zero(drow.add(y * dst_stride + cx * 4) as *const u64);
        let d =
          i32x4_sub(u32x4_extend_low_u16x8(a), u32x4_extend_low_u16x8(b));
        acc = i32x4_add(acc, i32x4_mul(d, d));
      }
      let sum = hsum_u32x4(acc) as u64;
      let s = *scl.add(cx) as u64;
      const SHIFT: u32 = rust::GET_WEIGHTED_SSE_SHIFT as u32;
      total += (sum * s + ((1u64 << SHIFT) >> 1)) >> SHIFT;
    }
  }
  total
}

#[inline(always)]
pub fn get_weighted_sse<T: Pixel>(
  src: &PlaneRegion<'_, T>, dst: &PlaneRegion<'_, T>, scale: &[u32],
  scale_stride: usize, w: usize, h: usize, bit_depth: usize,
  cpu: CpuFeatureLevel,
) -> u64 {
  let fast_ok = w >= 4
    && h >= 4
    && w % 4 == 0
    && h % 4 == 0
    && src.rect().width >= w
    && src.rect().height >= h
    && dst.rect().width >= w
    && dst.rect().height >= h
    && scale_stride >= w / 4
    && scale.len() >= (h / 4) * scale_stride
    && matches!(T::type_enum(), PixelType::U8 | PixelType::U16);
  if !fast_ok {
    return rust::get_weighted_sse(
      src,
      dst,
      scale,
      scale_stride,
      w,
      h,
      bit_depth,
      cpu,
    );
  }

  #[cfg(feature = "check_asm")]
  let ref_dist = rust::get_weighted_sse(
    src,
    dst,
    scale,
    scale_stride,
    w,
    h,
    bit_depth,
    cpu,
  );

  let den =
    DistortionScale::new(1, 1 << rust::GET_WEIGHTED_SSE_SHIFT).0 as u64;
  let src_stride = T::to_asm_stride(src.plane_cfg.stride) as usize;
  let dst_stride = T::to_asm_stride(dst.plane_cfg.stride) as usize;

  // SAFETY: fast_ok guarantees the planes contain the requested region and
  // scale has enough entries for h/4 rows of scale_stride values.
  let sse = unsafe {
    if T::type_enum() == PixelType::U8 {
      weighted_sse_u8(
        src.data_ptr() as *const u8,
        src_stride,
        dst.data_ptr() as *const u8,
        dst_stride,
        scale.as_ptr(),
        scale_stride,
        w,
        h,
      )
    } else {
      weighted_sse_u16(
        src.data_ptr() as *const u16,
        src_stride / 2,
        dst.data_ptr() as *const u16,
        dst_stride / 2,
        scale.as_ptr(),
        scale_stride,
        w,
        h,
      )
    }
  };

  let dist = (sse + (den >> 1)) / den;

  #[cfg(feature = "check_asm")]
  assert_eq!(dist, ref_dist);

  dist
}

#[inline(always)]
fn cdef_dist_math(
  sum_s: u32, sum_d: u32, sum_s2: u32, sum_d2: u32, sum_sd: u32, w: usize,
  h: usize, bit_depth: usize,
) -> u32 {
  let sse = sum_d2 + sum_s2 - 2 * sum_sd;
  let sum_s = sum_s as u64;
  let sum_d = sum_d as u64;
  let div = rust::AREA_DIVISORS[w * h - 1] as u64;
  let div_shift = rust::AREA_DIVISOR_BITS;
  let mut svar = sum_s2.saturating_sub(
    ((sum_s * sum_s * div + (1 << div_shift >> 1)) >> div_shift) as u32,
  );
  let mut dvar = sum_d2.saturating_sub(
    ((sum_d * sum_d * div + (1 << div_shift >> 1)) >> div_shift) as u32,
  );
  let scale_shift = rust::AREA_DIVISOR_BITS - 6;
  svar = ((svar as u64 * div + (1 << scale_shift >> 1)) >> scale_shift) as u32;
  dvar = ((dvar as u64 * div + (1 << scale_shift >> 1)) >> scale_shift) as u32;
  crate::activity::apply_ssim_boost(sse, svar, dvar, bit_depth)
}

#[inline(always)]
pub fn cdef_dist_kernel<T: Pixel>(
  src: &PlaneRegion<'_, T>, dst: &PlaneRegion<'_, T>, w: usize, h: usize,
  bit_depth: usize, cpu: CpuFeatureLevel,
) -> u32 {
  if w != 8
    || h != 8
    || src.plane_cfg.xdec != 0
    || src.plane_cfg.ydec != 0
    || dst.plane_cfg.xdec != 0
    || dst.plane_cfg.ydec != 0
    || src.rect().width < 8
    || src.rect().height < 8
    || dst.rect().width < 8
    || dst.rect().height < 8
    || !matches!(T::type_enum(), PixelType::U8 | PixelType::U16)
  {
    return rust::cdef_dist_kernel(src, dst, w, h, bit_depth, cpu);
  }

  #[cfg(feature = "check_asm")]
  let ref_dist = rust::cdef_dist_kernel(src, dst, w, h, bit_depth, cpu);

  let is_u8 = T::type_enum() == PixelType::U8;
  let sstride = T::to_asm_stride(src.plane_cfg.stride) as usize;
  let dstride = T::to_asm_stride(dst.plane_cfg.stride) as usize;
  let sbase = src.data_ptr() as *const u8;
  let dbase = dst.data_ptr() as *const u8;
  let zero_u16 = u16x8_splat(0);
  let mut acc = [i32x4_splat(0); 3];
  let mut sum_s_v = zero_u16;
  let mut sum_d_v = zero_u16;
  // SAFETY: w == 8, h == 8 and the plane regions contain the block.
  unsafe {
    for y in 0..8 {
      let sp = sbase.add(y * sstride);
      let dp = dbase.add(y * dstride);
      let (vs, vd) = if is_u8 {
        (
          u16x8_extend_low_u8x16(v128_load64_zero(sp as *const u64)),
          u16x8_extend_low_u8x16(v128_load64_zero(dp as *const u64)),
        )
      } else {
        (
          ptr::read_unaligned(sp as *const v128),
          ptr::read_unaligned(dp as *const v128),
        )
      };
      sum_s_v = u16x8_add(sum_s_v, vs);
      sum_d_v = u16x8_add(sum_d_v, vd);
      acc[0] = i32x4_add(acc[0], i32x4_dot_i16x8(vs, vs));
      acc[1] = i32x4_add(acc[1], i32x4_dot_i16x8(vd, vd));
      acc[2] = i32x4_add(acc[2], i32x4_dot_i16x8(vs, vd));
    }
  }
  let sum_s_v = i32x4_add(
    u32x4_extend_low_u16x8(sum_s_v),
    u32x4_extend_high_u16x8(sum_s_v),
  );
  let sum_d_v = i32x4_add(
    u32x4_extend_low_u16x8(sum_d_v),
    u32x4_extend_high_u16x8(sum_d_v),
  );
  let sum_s = hsum_u32x4(sum_s_v);
  let sum_d = hsum_u32x4(sum_d_v);
  let sum_s2 = hsum_u32x4(acc[0]);
  let sum_d2 = hsum_u32x4(acc[1]);
  let sum_sd = hsum_u32x4(acc[2]);
  let dist =
    cdef_dist_math(sum_s, sum_d, sum_s2, sum_d2, sum_sd, w, h, bit_depth);
  #[cfg(feature = "check_asm")]
  assert_eq!(dist, ref_dist);
  dist
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::frame::{AsRegion, Plane};
  use crate::tiling::Area;
  use crate::util::Aligned;
  use rand::{rng, RngExt};

  const DIST_DIMS: &[(usize, usize)] = &[
    (4, 4),
    (4, 8),
    (4, 16),
    (8, 4),
    (8, 8),
    (8, 16),
    (8, 32),
    (16, 4),
    (16, 8),
    (16, 16),
    (16, 32),
    (16, 64),
    (32, 8),
    (32, 16),
    (32, 32),
    (32, 64),
    (64, 16),
    (64, 32),
    (64, 64),
    (64, 128),
    (128, 64),
    (128, 128),
  ];

  fn random_planes<T: Pixel>(bd: usize) -> (Plane<T>, Plane<T>) {
    let mut rng = rng();
    let mut input_plane = Plane::new(640, 480, 0, 0, 128 + 8, 128 + 8);
    let mut rec_plane = Plane::new(640, 480, 0, 0, 2 * 128 + 8, 2 * 128 + 8);
    for rows in input_plane.as_region_mut().rows_iter_mut() {
      for c in rows {
        *c = T::cast_from(rng.random_range(0u16..(1 << bd)));
      }
    }
    for rows in rec_plane.as_region_mut().rows_iter_mut() {
      for c in rows {
        *c = T::cast_from(rng.random_range(0u16..(1 << bd)));
      }
    }
    (input_plane, rec_plane)
  }

  fn max_planes<T: Pixel>(bd: usize) -> (Plane<T>, Plane<T>) {
    let mut input_plane = Plane::new(640, 480, 0, 0, 128 + 8, 128 + 8);
    let mut rec_plane = Plane::new(640, 480, 0, 0, 2 * 128 + 8, 2 * 128 + 8);
    for rows in input_plane.as_region_mut().rows_iter_mut() {
      for c in rows {
        *c = T::cast_from((1 << bd) - 1);
      }
    }
    for rows in rec_plane.as_region_mut().rows_iter_mut() {
      for c in rows {
        *c = T::cast_from((1 << bd) - 1);
      }
    }
    (input_plane, rec_plane)
  }

  fn max_diff_planes<T: Pixel>(bd: usize) -> (Plane<T>, Plane<T>) {
    let mut input_plane = Plane::new(640, 480, 0, 0, 128 + 8, 128 + 8);
    let mut rec_plane = Plane::new(640, 480, 0, 0, 2 * 128 + 8, 2 * 128 + 8);
    for rows in input_plane.as_region_mut().rows_iter_mut() {
      for c in rows {
        *c = T::cast_from(0);
      }
    }
    for rows in rec_plane.as_region_mut().rows_iter_mut() {
      for c in rows {
        *c = T::cast_from((1 << bd) - 1);
      }
    }
    (input_plane, rec_plane)
  }

  fn test_sad_td<T: Pixel>(bd: usize) {
    let (src_plane, dst_plane) = random_planes::<T>(bd);
    for &(w, h) in DIST_DIMS {
      let area = Area::StartingAt { x: if w <= 8 { 4 } else { 8 }, y: 40 };
      let src = src_plane.region(area);
      let dst = dst_plane.region(area);
      let simd = get_sad(&src, &dst, w, h, bd, CpuFeatureLevel::RUST);
      let rust_res =
        rust::get_sad(&src, &dst, w, h, bd, CpuFeatureLevel::RUST);
      assert_eq!(simd, rust_res, "SAD {}x{} bd={}", w, h, bd);
    }
  }

  fn test_satd_td<T: Pixel>(bd: usize) {
    let (src_plane, dst_plane) = random_planes::<T>(bd);
    for &(w, h) in DIST_DIMS {
      let area = Area::StartingAt { x: if w <= 8 { 4 } else { 8 }, y: 40 };
      let src = src_plane.region(area);
      let dst = dst_plane.region(area);
      let simd = get_satd(&src, &dst, w, h, bd, CpuFeatureLevel::RUST);
      let rust_res =
        rust::get_satd(&src, &dst, w, h, bd, CpuFeatureLevel::RUST);
      assert_eq!(simd, rust_res, "SATD {}x{} bd={}", w, h, bd);
    }
  }

  #[test]
  fn sad_matches_rust() {
    test_sad_td::<u8>(8);
    test_sad_td::<u16>(10);
    test_sad_td::<u16>(12);
  }

  #[test]
  fn satd_matches_rust() {
    test_satd_td::<u8>(8);
    test_satd_td::<u16>(10);
    test_satd_td::<u16>(12);
  }

  fn weighted_sse_tester<T: Pixel>(
    bd: usize, fill_scales: fn(&mut [u32]),
    gen_planes: fn(bd: usize) -> (Plane<T>, Plane<T>),
  ) {
    use BlockSize::*;
    const BLOCKS: &[BlockSize] = &[
      BLOCK_4X4,
      BLOCK_4X8,
      BLOCK_8X4,
      BLOCK_8X8,
      BLOCK_8X16,
      BLOCK_16X8,
      BLOCK_16X16,
      BLOCK_16X32,
      BLOCK_32X16,
      BLOCK_32X32,
      BLOCK_32X64,
      BLOCK_64X32,
      BLOCK_64X64,
      BLOCK_64X128,
      BLOCK_128X64,
      BLOCK_128X128,
      BLOCK_4X16,
      BLOCK_16X4,
      BLOCK_8X32,
      BLOCK_32X8,
      BLOCK_16X64,
      BLOCK_64X16,
    ];
    const SCALE_STRIDE: usize = 256;
    let mut scaling_storage = Aligned::new([0u32; 256 * SCALE_STRIDE]);
    let scaling = &mut scaling_storage.data;
    fill_scales(scaling);
    let (input_plane, rec_plane) = gen_planes(bd);
    for &block in BLOCKS {
      let area = Area::StartingAt { x: block.width() as isize, y: 40 };
      let input_region = input_plane.region(area);
      let rec_region = rec_plane.region(area);
      let rust_res = rust::get_weighted_sse(
        &input_region,
        &rec_region,
        scaling,
        SCALE_STRIDE,
        block.width(),
        block.height(),
        bd,
        CpuFeatureLevel::RUST,
      );
      let simd = get_weighted_sse(
        &input_region,
        &rec_region,
        scaling,
        SCALE_STRIDE,
        block.width(),
        block.height(),
        bd,
        CpuFeatureLevel::RUST,
      );
      assert_eq!(simd, rust_res, "weighted SSE {} bd={}", block, bd);
    }
  }

  fn scaling_one(scales: &mut [u32]) {
    for a in scales.iter_mut() {
      *a = DistortionScale::default().0;
    }
  }

  fn scaling_random(scales: &mut [u32]) {
    let mut rng = rng();
    for a in scales.iter_mut() {
      *a = rng.random_range(
        DistortionScale::from(0.5).0..DistortionScale::from(1.5).0,
      );
    }
  }

  fn scaling_large(scales: &mut [u32]) {
    for a in scales.iter_mut() {
      *a = DistortionScale::from(f64::MAX).0;
    }
  }

  #[test]
  fn weighted_sse_matches_rust() {
    weighted_sse_tester::<u8>(8, scaling_one, random_planes);
    weighted_sse_tester::<u8>(8, scaling_random, random_planes);
    weighted_sse_tester::<u8>(8, scaling_large, max_diff_planes);
    weighted_sse_tester::<u16>(10, scaling_random, random_planes);
    weighted_sse_tester::<u16>(12, scaling_large, max_diff_planes);
  }

  fn cdef_dist_tester<T: Pixel>(
    bd: usize, gen_planes: fn(bd: usize) -> (Plane<T>, Plane<T>),
  ) {
    let (src_plane, dst_plane) = gen_planes(bd);
    for w in 1..=8 {
      for h in 1..=8 {
        let area = Area::StartingAt { x: if w <= 4 { 4 } else { 8 }, y: 40 };
        let src = src_plane.region(area);
        let dst = dst_plane.region(area);
        let rust_res =
          rust::cdef_dist_kernel(&src, &dst, w, h, bd, CpuFeatureLevel::RUST);
        let simd =
          cdef_dist_kernel(&src, &dst, w, h, bd, CpuFeatureLevel::RUST);
        assert_eq!(simd, rust_res, "CDEF dist {}x{} bd={}", w, h, bd);
      }
    }
  }

  #[test]
  fn cdef_dist_matches_rust() {
    cdef_dist_tester::<u8>(8, random_planes);
    cdef_dist_tester::<u16>(10, random_planes);
    cdef_dist_tester::<u16>(12, max_planes);
    cdef_dist_tester::<u8>(8, max_diff_planes);
    cdef_dist_tester::<u16>(12, max_diff_planes);
  }
}
