// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Hand-written SIMD128 intra prediction helpers for wasm32.

use core::arch::wasm32::*;
use core::ptr;
use std::mem::MaybeUninit;

use crate::predict::{
  sm_weight_arrays, sm_weight_log2_scale, PredictionMode, PredictionVariant,
};
use crate::tiling::{PlaneRegion, PlaneRegionMut};
use crate::util::*;

#[inline(always)]
/// # Safety
/// `p` must point to 4 readable pixels of type `T`.
unsafe fn load4<const IS_U8: bool>(p: *const u8) -> v128 {
  if IS_U8 {
    i32x4_extend_low_i16x8(u16x8_extend_low_u8x16(v128_load32_zero(
      p as *const u32,
    )))
  } else {
    i32x4_load_extend_u16x4(p as *const u16)
  }
}

#[inline(always)]
/// # Safety
/// `p` must point to one readable pixel of type `T`.
unsafe fn load1<const IS_U8: bool>(p: *const u8) -> i32 {
  if IS_U8 {
    ptr::read_unaligned(p) as i32
  } else {
    ptr::read_unaligned(p as *const u16) as i32
  }
}

#[inline(always)]
/// # Safety
/// `p` must be writable for 4 pixels of type `T`.
unsafe fn store4<const OUT_U8: bool>(p: *mut u8, v: v128) {
  let v16 = i16x8_narrow_i32x4(v, v);
  if OUT_U8 {
    let v8 = u8x16_narrow_i16x8(v16, v16);
    v128_store32_lane::<0>(v8, p as *mut u32);
  } else {
    v128_store64_lane::<0>(v16, p as *mut u64);
  }
}

#[inline(always)]
/// # Safety
/// `p` must point to 8 readable pixels of type `T`.
unsafe fn load8<const IS_U8: bool>(p: *const u8) -> v128 {
  if IS_U8 {
    i16x8_load_extend_u8x8(p)
  } else {
    ptr::read_unaligned(p as *const v128)
  }
}

#[inline(always)]
/// # Safety
/// `p` must be writable for 8 pixels of type `T`.
unsafe fn store8<const OUT_U8: bool>(p: *mut u8, v: v128) {
  if OUT_U8 {
    let v8 = u8x16_narrow_i16x8(v, v);
    v128_store64_lane::<0>(v8, p as *mut u64);
  } else {
    ptr::write_unaligned(p as *mut v128, v);
  }
}

#[inline(always)]
fn sum4(v: v128) -> i32 {
  i32x4_extract_lane::<0>(v)
    + i32x4_extract_lane::<1>(v)
    + i32x4_extract_lane::<2>(v)
    + i32x4_extract_lane::<3>(v)
}

#[inline(always)]
/// # Safety
/// `p` must point to `len` readable pixels of type `T`.
unsafe fn sum_edge<const IS_U8: bool>(p: *const u8, len: usize) -> u32 {
  if IS_U8 {
    let mut acc = u16x8_splat(0);
    let mut i = 0;
    while i + 16 <= len {
      let raw = ptr::read_unaligned(p.add(i) as *const v128);
      acc = u16x8_add(acc, u16x8_extend_low_u8x16(raw));
      acc = u16x8_add(acc, u16x8_extend_high_u8x16(raw));
      i += 16;
    }
    if i + 8 <= len {
      let raw = ptr::read_unaligned(p.add(i) as *const u64);
      let v = i64x2_splat(raw as i64);
      acc = u16x8_add(acc, u16x8_extend_low_u8x16(v));
      i += 8;
    }
    let s = i32x4_extend_low_u16x8(acc);
    let s = i32x4_add(s, i32x4_extend_high_u16x8(acc));
    let mut s = sum4(s);
    while i < len {
      s += *p.add(i) as i32;
      i += 1;
    }
    s as u32
  } else {
    let mut acc0 = i32x4_splat(0);
    let mut acc1 = i32x4_splat(0);
    let mut i = 0;
    while i + 8 <= len {
      let raw = ptr::read_unaligned(p.add(i * 2) as *const v128);
      acc0 = i32x4_add(acc0, u32x4_extend_low_u16x8(raw));
      acc1 = i32x4_add(acc1, u32x4_extend_high_u16x8(raw));
      i += 8;
    }
    if i + 4 <= len {
      acc0 = i32x4_add(acc0, load4::<false>(p.add(i * 2)));
      i += 4;
    }
    let mut s = sum4(i32x4_add(acc0, acc1));
    while i < len {
      s += load1::<false>(p.add(i * 2));
      i += 1;
    }
    s as u32
  }
}

#[inline(always)]
/// # Safety
/// `dst` must be writable with `stride` for a `width x height` block.
unsafe fn fill_block<const OUT_U8: bool>(
  dst: *mut u8, stride: usize, width: usize, height: usize, val: i32,
) {
  if OUT_U8 {
    let v = u8x16_splat(val as u8);
    if width == 4 {
      for y in 0..height {
        v128_store32_lane::<0>(v, dst.add(y * stride) as *mut u32);
      }
    } else if width == 8 {
      for y in 0..height {
        v128_store64_lane::<0>(v, dst.add(y * stride) as *mut u64);
      }
    } else {
      for y in 0..height {
        let row = dst.add(y * stride);
        let mut x = 0;
        while x + 16 <= width {
          ptr::write_unaligned(row.add(x) as *mut v128, v);
          x += 16;
        }
        while x < width {
          *row.add(x) = val as u8;
          x += 1;
        }
      }
    }
  } else {
    let v = i16x8_splat(val as i16);
    if width == 4 {
      for y in 0..height {
        v128_store64_lane::<0>(v, dst.add(y * stride) as *mut u64);
      }
    } else if width == 8 {
      for y in 0..height {
        ptr::write_unaligned(dst.add(y * stride) as *mut v128, v);
      }
    } else {
      for y in 0..height {
        let row = dst.add(y * stride);
        let mut x = 0;
        while x + 8 <= width {
          ptr::write_unaligned(row.add(x * 2) as *mut v128, v);
          x += 8;
        }
        while x < width {
          ptr::write_unaligned(row.add(x * 2) as *mut u16, val as u16);
          x += 1;
        }
      }
    }
  }
}

#[inline(always)]
/// # Safety
/// `dst` must be writable with `stride` for a `width x height` block.
unsafe fn pred_constant<const IS_U8: bool>(
  dst: *mut u8, stride: usize, width: usize, height: usize, val: i32,
) {
  fill_block::<IS_U8>(dst, stride, width, height, val);
}

#[inline(always)]
/// # Safety
/// `dst` must be writable with `stride` for a `height x width` block and
/// `above` must provide `width` pixels.
unsafe fn pred_v<const IS_U8: bool>(
  dst: *mut u8, stride: usize, above: *const u8, width: usize, height: usize,
) {
  let elem: usize = if IS_U8 { 1 } else { 2 };
  if IS_U8 {
    if width == 4 {
      let a = v128_load32_zero(above as *const u32);
      for y in 0..height {
        v128_store32_lane::<0>(a, dst.add(y * stride) as *mut u32);
      }
      return;
    }
    if width == 8 {
      let a = v128_load64_zero(above as *const u64);
      for y in 0..height {
        v128_store64_lane::<0>(a, dst.add(y * stride) as *mut u64);
      }
      return;
    }
    if width == 16 {
      let a = ptr::read_unaligned(above as *const v128);
      for y in 0..height {
        ptr::write_unaligned(dst.add(y * stride) as *mut v128, a);
      }
      return;
    }
  }
  let row_bytes = width * elem;
  for y in 0..height {
    ptr::copy_nonoverlapping(above, dst.add(y * stride), row_bytes);
  }
}

#[inline(always)]
/// # Safety
/// `dst` must be writable with `stride` for a `height x width` block and
/// `left` must provide `height` pixels.
unsafe fn pred_h<const IS_U8: bool>(
  dst: *mut u8, stride: usize, left: *const u8, width: usize, height: usize,
) {
  let elem: usize = if IS_U8 { 1 } else { 2 };
  if IS_U8 && (width == 4 || width == 8 || width == 16) {
    for y in 0..height {
      let val = load1::<true>(left.add(height - 1 - y));
      let v = u8x16_splat(val as u8);
      let row = dst.add(y * stride);
      if width == 4 {
        v128_store32_lane::<0>(v, row as *mut u32);
      } else if width == 8 {
        v128_store64_lane::<0>(v, row as *mut u64);
      } else {
        ptr::write_unaligned(row as *mut v128, v);
      }
    }
    return;
  }
  for y in 0..height {
    let val = load1::<IS_U8>(left.add((height - 1 - y) * elem));
    fill_block::<IS_U8>(dst.add(y * stride), stride, width, 1, val);
  }
}

#[inline(always)]
/// # Safety
/// `dst` must be writable with `stride`; `above` and `left` must cover
/// the block edges.
unsafe fn pred_paeth<const IS_U8: bool>(
  dst: *mut u8, stride: usize, above: *const u8, left: *const u8,
  width: usize, height: usize, tl: i32,
) {
  let elem: usize = if IS_U8 { 1 } else { 2 };
  let tl_v = i16x8_splat(tl as i16);
  for y in 0..height {
    let l = load1::<IS_U8>(left.add((height - 1 - y) * elem));
    let left_v = i16x8_splat(l as i16);
    // p_top = |left - tl| is constant along the row.
    let e = l - tl;
    let e_v = i16x8_splat(e as i16);
    let p_top_v = i16x8_splat(e.abs() as i16);
    let row = dst.add(y * stride);
    let mut x = 0;
    while x + 8 <= width {
      let top = load8::<IS_U8>(above.add(x * elem));
      let vd = i16x8_sub(top, tl_v);
      let p_left = i16x8_abs(vd);
      let p_tl = i16x8_abs(i16x8_add(vd, e_v));
      let le_l = v128_and(i16x8_le(p_left, p_top_v), i16x8_le(p_left, p_tl));
      let le_t = i16x8_le(p_top_v, p_tl);
      let res = v128_bitselect(left_v, v128_bitselect(top, tl_v, le_t), le_l);
      store8::<IS_U8>(row.add(x * elem), res);
      x += 8;
    }
    if x + 4 <= width {
      let top = if IS_U8 {
        u16x8_extend_low_u8x16(v128_load32_zero(above.add(x) as *const u32))
      } else {
        v128_load64_zero(above.add(x * 2) as *const u64)
      };
      let vd = i16x8_sub(top, tl_v);
      let p_left = i16x8_abs(vd);
      let p_tl = i16x8_abs(i16x8_add(vd, e_v));
      let le_l = v128_and(i16x8_le(p_left, p_top_v), i16x8_le(p_left, p_tl));
      let le_t = i16x8_le(p_top_v, p_tl);
      let res = v128_bitselect(left_v, v128_bitselect(top, tl_v, le_t), le_l);
      if IS_U8 {
        let v8 = u8x16_narrow_i16x8(res, res);
        v128_store32_lane::<0>(v8, row.add(x) as *mut u32);
      } else {
        v128_store64_lane::<0>(res, row.add(x * 2) as *mut u64);
      }
      x += 4;
    }
    while x < width {
      let top = load1::<IS_U8>(above.add(x * elem));
      let base = top + l - tl;
      let p_left = (base - l).abs();
      let p_top = (base - top).abs();
      let p_tl = (base - tl).abs();
      let val = if p_left <= p_top && p_left <= p_tl {
        l
      } else if p_top <= p_tl {
        top
      } else {
        tl
      };
      let p = row.add(x * elem);
      if IS_U8 {
        *p = val as u8;
      } else {
        ptr::write_unaligned(p as *mut u16, val as u16);
      }
      x += 1;
    }
  }
}

#[inline(always)]
/// # Safety
/// `dst` must be writable with `stride`; `above` and `left` must cover
/// the block edges.
unsafe fn pred_smooth<const IS_U8: bool>(
  dst: *mut u8, stride: usize, above: *const u8, left: *const u8,
  width: usize, height: usize,
) {
  let elem: usize = if IS_U8 { 1 } else { 2 };
  let log2_scale = (1 + sm_weight_log2_scale) as u32;
  let scale = 1i32 << sm_weight_log2_scale;
  let rounding = 1i32 << (log2_scale - 1);
  let below = load1::<IS_U8>(left);
  let right = load1::<IS_U8>(above.add((width - 1) * elem));
  let right_v = i32x4_splat(right);
  let weights_w = sm_weight_arrays.as_ptr().add(width);
  let weights_h = sm_weight_arrays.as_ptr().add(height);
  for y in 0..height {
    let wh = *weights_h.add(y) as i32;
    let wh_v = i32x4_splat(wh);
    let l = load1::<IS_U8>(left.add((height - 1 - y) * elem));
    let left_v = i32x4_splat(l);
    let l_minus_r = i32x4_sub(left_v, right_v);
    let const_part = i32x4_splat(below * (scale - wh) + right * scale);
    let row = dst.add(y * stride);
    let mut x = 0;
    while x + 4 <= width {
      let a = load4::<IS_U8>(above.add(x * elem));
      let ww = load4::<true>(weights_w.add(x));
      let sum = i32x4_add(
        i32x4_add(i32x4_mul(a, wh_v), i32x4_mul(ww, l_minus_r)),
        const_part,
      );
      let v = i32x4_shr(i32x4_add(sum, i32x4_splat(rounding)), log2_scale);
      store4::<IS_U8>(row.add(x * elem), v);
      x += 4;
    }
    while x < width {
      let a = load1::<IS_U8>(above.add(x * elem));
      let w = *weights_w.add(x) as i32;
      let pred = (a * wh
        + below * (scale - wh)
        + l * w
        + right * (scale - w)
        + rounding)
        >> log2_scale;
      let p = row.add(x * elem);
      if IS_U8 {
        *p = pred as u8;
      } else {
        ptr::write_unaligned(p as *mut u16, pred as u16);
      }
      x += 1;
    }
  }
}

#[inline(always)]
/// # Safety
/// `dst` must be writable with `stride`; `above` and `left` must cover
/// the block edges.
unsafe fn pred_smooth_v<const IS_U8: bool>(
  dst: *mut u8, stride: usize, above: *const u8, left: *const u8,
  width: usize, height: usize,
) {
  let elem: usize = if IS_U8 { 1 } else { 2 };
  let log2_scale = sm_weight_log2_scale as u32;
  let scale = 1i32 << sm_weight_log2_scale;
  let rounding = 1i32 << (log2_scale - 1);
  let below = load1::<IS_U8>(left);
  let weights_h = sm_weight_arrays.as_ptr().add(height);
  for y in 0..height {
    let wh = *weights_h.add(y) as i32;
    let wh_v = i32x4_splat(wh);
    let const_v = i32x4_splat(below * (scale - wh) + rounding);
    let row = dst.add(y * stride);
    let mut x = 0;
    while x + 4 <= width {
      let a = load4::<IS_U8>(above.add(x * elem));
      let sum = i32x4_add(i32x4_mul(a, wh_v), const_v);
      let v = i32x4_shr(sum, log2_scale);
      store4::<IS_U8>(row.add(x * elem), v);
      x += 4;
    }
    while x < width {
      let a = load1::<IS_U8>(above.add(x * elem));
      let pred = (a * wh + below * (scale - wh) + rounding) >> log2_scale;
      let p = row.add(x * elem);
      if IS_U8 {
        *p = pred as u8;
      } else {
        ptr::write_unaligned(p as *mut u16, pred as u16);
      }
      x += 1;
    }
  }
}

#[inline(always)]
/// # Safety
/// `dst` must be writable with `stride`; `above` and `left` must cover
/// the block edges.
unsafe fn pred_smooth_h<const IS_U8: bool>(
  dst: *mut u8, stride: usize, above: *const u8, left: *const u8,
  width: usize, height: usize,
) {
  let elem: usize = if IS_U8 { 1 } else { 2 };
  let log2_scale = sm_weight_log2_scale as u32;
  let scale = 1i32 << sm_weight_log2_scale;
  let rounding = 1i32 << (log2_scale - 1);
  let right = load1::<IS_U8>(above.add((width - 1) * elem));
  let weights_w = sm_weight_arrays.as_ptr().add(width);
  let const_v = i32x4_splat(right * scale + rounding);
  for y in 0..height {
    let l = load1::<IS_U8>(left.add((height - 1 - y) * elem));
    let diff_v = i32x4_splat(l - right);
    let row = dst.add(y * stride);
    let mut x = 0;
    while x + 4 <= width {
      let ww = load4::<true>(weights_w.add(x));
      let sum = i32x4_add(i32x4_mul(ww, diff_v), const_v);
      let v = i32x4_shr(sum, log2_scale);
      store4::<IS_U8>(row.add(x * elem), v);
      x += 4;
    }
    while x < width {
      let w = *weights_w.add(x) as i32;
      let pred = (l * w + right * (scale - w) + rounding) >> log2_scale;
      let p = row.add(x * elem);
      if IS_U8 {
        *p = pred as u8;
      } else {
        ptr::write_unaligned(p as *mut u16, pred as u16);
      }
      x += 1;
    }
  }
}

#[inline(always)]
/// # Safety
/// `dst_ptr` must cover `height` rows of `stride` bytes and `ac` must
/// provide `width * height` entries.
unsafe fn cfl_apply_impl<const IS_U8: bool>(
  dst_ptr: *mut u8, stride: usize, ac: &[i16], alpha: i16, width: usize,
  height: usize, bit_depth: usize, avg: i32,
) {
  let elem: usize = if IS_U8 { 1 } else { 2 };
  assert!(width > 0 && height > 0);
  assert!(width * height <= ac.len());
  let sample_max = (1i32 << bit_depth) - 1;
  let ac_ptr = ac.as_ptr();
  let zero = i32x4_splat(0);
  let max_v = i32x4_splat(sample_max);
  let avg_v = i32x4_splat(avg);
  let alpha_v = i32x4_splat(alpha as i32);
  let raw_v = i32x4_splat(32);
  let six = 6u32;
  // For 8-bit content, alpha (|alpha| <= 16) times the luma AC
  // coefficient fits in i16, so process 8 pixels at a time. For 10-bit
  // content the product overflows i16, so use the i32 path below.
  if bit_depth <= 8 {
    let zero16 = i16x8_splat(0);
    let max16 = i16x8_splat(sample_max as i16);
    let avg16 = i16x8_splat(avg as i16);
    let alpha16 = i16x8_splat(alpha);
    let raw16 = i16x8_splat(32);
    for y in 0..height {
      let ac_row = ac_ptr.add(y * width);
      let out_row = dst_ptr.add(y * stride);
      let mut x = 0;
      while x + 8 <= width {
        let l = ptr::read_unaligned(ac_row.add(x) as *const v128);
        let prod = i16x8_mul(l, alpha16);
        let absq = i16x8_shr(i16x8_add(i16x8_abs(prod), raw16), six);
        let neg = i16x8_shr(prod, 15);
        let scaled = i16x8_sub(v128_xor(absq, neg), neg);
        let v = i16x8_add(avg16, scaled);
        let v = i16x8_min(i16x8_max(v, zero16), max16);
        if IS_U8 {
          let v8 = u8x16_narrow_i16x8(v, v);
          v128_store64_lane::<0>(v8, out_row.add(x) as *mut u64);
        } else {
          ptr::write_unaligned(out_row.add(x * 2) as *mut v128, v);
        }
        x += 8;
      }
      while x < width {
        let l = *ac_row.add(x) as i32;
        let prod = alpha as i32 * l;
        let absq = (prod.abs() + 32) >> 6;
        let scaled = if prod < 0 { -absq } else { absq };
        let v = (avg + scaled).clamp(0, sample_max);
        let p = out_row.add(x * elem);
        if IS_U8 {
          *p = v as u8;
        } else {
          ptr::write_unaligned(p as *mut u16, v as u16);
        }
        x += 1;
      }
    }
    return;
  }
  for y in 0..height {
    let ac_row = ac_ptr.add(y * width);
    let out_row = dst_ptr.add(y * stride);
    let mut x = 0;
    while x + 4 <= width {
      let raw = ptr::read_unaligned(ac_row.add(x) as *const u64);
      let l = i32x4_extend_low_i16x8(i64x2_splat(raw as i64));
      let prod = i32x4_mul(l, alpha_v);
      let absq = i32x4_shr(i32x4_add(i32x4_abs(prod), raw_v), six);
      let neg = i32x4_shr(prod, 31);
      let scaled = i32x4_sub(v128_xor(absq, neg), neg);
      let v = i32x4_add(avg_v, scaled);
      let v = i32x4_min(i32x4_max(v, zero), max_v);
      store4::<IS_U8>(out_row.add(x * elem), v);
      x += 4;
    }
    while x < width {
      let l = *ac_row.add(x) as i32;
      let prod = alpha as i32 * l;
      let absq = (prod.abs() + 32) >> 6;
      let scaled = if prod < 0 { -absq } else { absq };
      let v = (avg + scaled).clamp(0, sample_max);
      let p = out_row.add(x * elem);
      if IS_U8 {
        *p = v as u8;
      } else {
        ptr::write_unaligned(p as *mut u16, v as u16);
      }
      x += 1;
    }
  }
}

pub fn pred_cfl_inner<T: Pixel>(
  output: &mut PlaneRegionMut<'_, T>, ac: &[i16], alpha: i16, width: usize,
  height: usize, bit_depth: usize,
) -> bool {
  if alpha == 0 {
    return true;
  }
  if !matches!(T::type_enum(), PixelType::U8 | PixelType::U16)
    || ac.len() < width * height
  {
    return false;
  }
  assert!(output.rect().width >= width && output.rect().height >= height);
  let avg: i32 = output[0][0].into();
  let dst_ptr = output.data_ptr_mut() as *mut u8;
  let stride = T::to_asm_stride(output.plane_cfg.stride) as usize;
  // SAFETY: ac has width * height entries and output rows cover the block.
  unsafe {
    if T::type_enum() == PixelType::U8 {
      cfl_apply_impl::<true>(
        dst_ptr, stride, ac, alpha, width, height, bit_depth, avg,
      );
    } else {
      cfl_apply_impl::<false>(
        dst_ptr, stride, ac, alpha, width, height, bit_depth, avg,
      );
    }
  }
  true
}

#[inline(always)]
/// # Safety
/// `above_ptr` must provide the edge samples described by `offset_above`
/// and the block size, and `output` must cover the block.
unsafe fn dir_lt90_impl<T: Pixel, const IS_U8: bool>(
  output: &mut PlaneRegionMut<'_, T>, above_ptr: *const u8,
  offset_above: usize, dx: usize, width: usize, height: usize,
  bit_depth: usize,
) -> bool {
  assert!(width > 0 && height > 0);
  assert!(width <= crate::context::MAX_TX_SIZE);
  assert!(height <= crate::context::MAX_TX_SIZE);
  let elem: usize = if IS_U8 { 1 } else { 2 };
  let max_base_x = height + width - 1;
  let sample_max = (1i32 << bit_depth) - 1;
  let zero = i32x4_splat(0);
  let max_v = i32x4_splat(sample_max);
  let rounding = i32x4_splat(16);
  let dst_ptr = output.data_ptr_mut() as *mut u8;
  let stride = T::to_asm_stride(output.plane_cfg.stride) as usize;
  for i in 0..height {
    let row = dst_ptr.add(i * stride);
    let idx = (i + 1) * dx;
    let base0 = idx >> 6;
    let shift = ((idx >> 1) & 31) as i32;
    let mut j = 0;
    if IS_U8 && sample_max <= 255 {
      let w0 = i16x8_splat((32 - shift) as i16);
      let w1 = i16x8_splat(shift as i16);
      let z16 = i16x8_splat(0);
      let m16 = i16x8_splat(sample_max as i16);
      let r16 = i16x8_splat(16);
      while j + 8 <= width && base0 + j + 8 <= max_base_x {
        let p = above_ptr.add(base0 + j + offset_above);
        let a = load8::<true>(p);
        let b = load8::<true>(p.add(1));
        let sum = i16x8_add(i16x8_mul(a, w0), i16x8_mul(b, w1));
        let v = i16x8_shr(i16x8_add(sum, r16), 5);
        let v = i16x8_min(i16x8_max(v, z16), m16);
        let v8 = u8x16_narrow_i16x8(v, v);
        v128_store64_lane::<0>(v8, row.add(j) as *mut u64);
        j += 8;
      }
      while j + 4 <= width && base0 + j + 4 <= max_base_x {
        let p = above_ptr.add(base0 + j + offset_above);
        let a = u16x8_extend_low_u8x16(v128_load32_zero(p as *const u32));
        let b =
          u16x8_extend_low_u8x16(v128_load32_zero(p.add(1) as *const u32));
        let sum = i16x8_add(i16x8_mul(a, w0), i16x8_mul(b, w1));
        let v = i16x8_shr(i16x8_add(sum, r16), 5);
        let v = i16x8_min(i16x8_max(v, z16), m16);
        let v8 = u8x16_narrow_i16x8(v, v);
        v128_store32_lane::<0>(v8, row.add(j) as *mut u32);
        j += 4;
      }
    } else {
      let w0 = i32x4_splat(32 - shift);
      let w1 = i32x4_splat(shift);
      while j + 4 <= width && base0 + j + 3 < max_base_x {
        let base = base0 + j;
        let p = above_ptr.add((base + offset_above) * elem);
        let a = load4::<IS_U8>(p);
        let b = load4::<IS_U8>(p.add(elem));
        let sum = i32x4_add(i32x4_mul(a, w0), i32x4_mul(b, w1));
        let v = i32x4_shr(i32x4_add(sum, rounding), 5);
        let v = i32x4_min(i32x4_max(v, zero), max_v);
        store4::<IS_U8>(row.add(j * elem), v);
        j += 4;
      }
    }
    while j < width {
      let base = base0 + j;
      let v = if base < max_base_x {
        let a = load1::<IS_U8>(above_ptr.add((base + offset_above) * elem));
        let b =
          load1::<IS_U8>(above_ptr.add((base + 1 + offset_above) * elem));
        ((a * (32 - shift) + b * shift + 16) >> 5).clamp(0, sample_max)
      } else {
        load1::<IS_U8>(above_ptr.add((max_base_x + offset_above) * elem))
          .clamp(0, sample_max)
      };
      let p = row.add(j * elem);
      if IS_U8 {
        *p = v as u8;
      } else {
        ptr::write_unaligned(p as *mut u16, v as u16);
      }
      j += 1;
    }
  }
  true
}

#[inline(always)]
/// # Safety
/// `above_ptr` and `left_ptr` must provide the edge samples described by
/// the offsets and block size, and `output` must cover the block.
unsafe fn dir_mid90_impl<T: Pixel, const IS_U8: bool>(
  output: &mut PlaneRegionMut<'_, T>, above_ptr: *const u8,
  left_ptr: *const u8, left_len: usize, top_left: i32, offset_above: usize,
  offset_left: usize, dx: usize, dy: usize, enable_edge_filter: bool,
  width: usize, height: usize, bit_depth: usize,
) -> bool {
  assert!(width > 0 && height > 0);
  assert!(width <= crate::context::MAX_TX_SIZE);
  assert!(height <= crate::context::MAX_TX_SIZE);
  assert!(left_len >= 1);
  let elem: usize = if IS_U8 { 1 } else { 2 };
  let sample_max = (1i32 << bit_depth) - 1;
  let zero = i32x4_splat(0);
  let max_v = i32x4_splat(sample_max);
  let rounding = i32x4_splat(16);
  let dst_ptr = output.data_ptr_mut() as *mut u8;
  let stride = T::to_asm_stride(output.plane_cfg.stride) as usize;
  let l = left_len - 1;
  // Left-edge pixels (j < start) gather two neighbouring samples from the
  // reversed left edge. Both the sample offsets and the interpolation
  // weights do not depend on the row, so precompute them once per block and
  // gather 8 lanes at a time from a 16-byte window with `i8x16_swizzle`.
  let vec_left = IS_U8
    && enable_edge_filter
    && offset_left == 1
    && dy <= 120
    && l >= 15
    && width <= crate::context::MAX_TX_SIZE;
  let mut d_arr = [0u8; crate::context::MAX_TX_SIZE];
  let mut sh_arr = [0i16; crate::context::MAX_TX_SIZE];
  if vec_left {
    for j in 0..width {
      let t = (j + 1) * dy;
      d_arr[j] = ((t + 63) >> 6) as u8;
      sh_arr[j] = (((-(t as isize)) >> 1) & 31) as i16;
    }
  }
  for i in 0..height {
    let row = dst_ptr.add(i * stride);
    let k = (i + 1) * dx;
    let c = (k + 63) >> 6;
    let start = c.saturating_sub(1).min(width);
    let mut j = 0;
    if vec_left {
      let z16 = i16x8_splat(0);
      let m16 = i16x8_splat(sample_max as i16);
      let r16 = i16x8_splat(16);
      let one8 = i8x16_splat(1);
      while j + 8 <= start {
        let d0 = d_arr[j] as i32;
        let dl = d_arr[j + 7] as i32;
        let m = (i as i32 + 2 - d0).max(15);
        let rel_b0 = m - i as i32 - 2 + d0;
        let rel_bl = m - i as i32 - 2 + dl;
        if rel_b0 < 0 || rel_bl + 1 > 15 || (m as usize) > l {
          break;
        }
        let d_vec = v128_load64_zero(d_arr.as_ptr().add(j) as *const u64);
        let base = l - m as usize;
        let big = ptr::read_unaligned(left_ptr.add(base) as *const v128);
        let idx_b = i8x16_add(i8x16_splat((m - i as i32 - 2) as i8), d_vec);
        let idx_a = i8x16_add(idx_b, one8);
        let a8 = i8x16_swizzle(big, idx_a);
        let b8 = i8x16_swizzle(big, idx_b);
        let av = u16x8_extend_low_u8x16(a8);
        let bv = u16x8_extend_low_u8x16(b8);
        let sh = ptr::read_unaligned(sh_arr.as_ptr().add(j) as *const v128);
        let w0 = i16x8_sub(i16x8_splat(32), sh);
        let sum =
          i16x8_add(i16x8_add(i16x8_mul(av, w0), i16x8_mul(bv, sh)), r16);
        let v = i16x8_min(i16x8_max(i16x8_shr(sum, 5), z16), m16);
        let v8 = u8x16_narrow_i16x8(v, v);
        v128_store64_lane::<0>(v8, row.add(j) as *mut u64);
        j += 8;
      }
    }
    // Pixels where the above edge is used fall back to the left edge.
    while j < start {
      let idx = ((i as isize) << 6) - (((j + 1) * dy) as isize);
      let base = idx >> 6;
      let shift = ((idx >> 1) & 31) as i32;
      let la = base + offset_left as isize;
      let a: i32 = if !enable_edge_filter && base < 0 {
        top_left
      } else if la == -2 {
        load1::<IS_U8>(left_ptr)
      } else {
        load1::<IS_U8>(left_ptr.add(l.wrapping_sub(la as usize) * elem))
      };
      let b: i32 = if la == -2 {
        load1::<IS_U8>(left_ptr.add(elem))
      } else {
        load1::<IS_U8>(left_ptr.add(l.wrapping_sub((la + 1) as usize) * elem))
      };
      let v = ((a * (32 - shift) + b * shift + 16) >> 5).clamp(0, sample_max);
      let p = row.add(j * elem);
      if IS_U8 {
        *p = v as u8;
      } else {
        ptr::write_unaligned(p as *mut u16, v as u16);
      }
      j += 1;
    }
    if start < width {
      let shift = ((-(k as isize)) >> 1 & 31) as i32;
      let mut j = start;
      let mut base = start as isize - c as isize;
      if !enable_edge_filter && base == -1 {
        let a = top_left;
        let b = load1::<IS_U8>(above_ptr.add(offset_above * elem));
        let v =
          ((a * (32 - shift) + b * shift + 16) >> 5).clamp(0, sample_max);
        let p = row.add(j * elem);
        if IS_U8 {
          *p = v as u8;
        } else {
          ptr::write_unaligned(p as *mut u16, v as u16);
        }
        j += 1;
        base += 1;
      }
      if IS_U8 && sample_max <= 255 {
        let w0s = i16x8_splat((32 - shift) as i16);
        let w1s = i16x8_splat(shift as i16);
        let z16 = i16x8_splat(0);
        let m16 = i16x8_splat(sample_max as i16);
        let r16 = i16x8_splat(16);
        while j + 8 <= width {
          let idx = if base < 0 { 0 } else { (base as usize) + offset_above };
          let p = above_ptr.add(idx);
          let a = load8::<true>(p);
          let b = load8::<true>(p.add(1));
          let sum =
            i16x8_add(i16x8_add(i16x8_mul(a, w0s), i16x8_mul(b, w1s)), r16);
          let v = i16x8_min(i16x8_max(i16x8_shr(sum, 5), z16), m16);
          let v8 = u8x16_narrow_i16x8(v, v);
          v128_store64_lane::<0>(v8, row.add(j) as *mut u64);
          j += 8;
          base += 8;
        }
        while j + 4 <= width {
          let idx = if base < 0 { 0 } else { (base as usize) + offset_above };
          let p = above_ptr.add(idx);
          let a = u16x8_extend_low_u8x16(v128_load32_zero(p as *const u32));
          let b =
            u16x8_extend_low_u8x16(v128_load32_zero(p.add(1) as *const u32));
          let sum =
            i16x8_add(i16x8_add(i16x8_mul(a, w0s), i16x8_mul(b, w1s)), r16);
          let v = i16x8_min(i16x8_max(i16x8_shr(sum, 5), z16), m16);
          let v8 = u8x16_narrow_i16x8(v, v);
          v128_store32_lane::<0>(v8, row.add(j) as *mut u32);
          j += 4;
          base += 4;
        }
      } else {
        let w0s32 = i32x4_splat(32 - shift);
        let w1s32 = i32x4_splat(shift);
        while j + 4 <= width {
          let idx = if base < 0 { 0 } else { (base as usize) + offset_above };
          let p = above_ptr.add(idx * elem);
          let a = load4::<IS_U8>(p);
          let b = load4::<IS_U8>(p.add(elem));
          let sum = i32x4_add(
            i32x4_add(i32x4_mul(a, w0s32), i32x4_mul(b, w1s32)),
            rounding,
          );
          let v = i32x4_shr(sum, 5);
          let v = i32x4_min(i32x4_max(v, zero), max_v);
          store4::<IS_U8>(row.add(j * elem), v);
          j += 4;
          base += 4;
        }
      }
      while j < width {
        let idx = if base < 0 { 0 } else { (base as usize) + offset_above };
        let p = above_ptr.add(idx * elem);
        let a = load1::<IS_U8>(p);
        let b = load1::<IS_U8>(p.add(elem));
        let v =
          ((a * (32 - shift) + b * shift + 16) >> 5).clamp(0, sample_max);
        let q = row.add(j * elem);
        if IS_U8 {
          *q = v as u8;
        } else {
          ptr::write_unaligned(q as *mut u16, v as u16);
        }
        j += 1;
        base += 1;
      }
    }
  }
  true
}

pub fn pred_directional_mid90<T: Pixel>(
  output: &mut PlaneRegionMut<'_, T>, above_edge: &[T], left_edge: &[T],
  top_left_edge: T, offset_above: usize, offset_left: usize, dx: usize,
  dy: usize, enable_edge_filter: bool, width: usize, height: usize,
  bit_depth: usize,
) -> bool {
  if !matches!(T::type_enum(), PixelType::U8 | PixelType::U16) {
    return false;
  }
  if above_edge.is_empty() || left_edge.is_empty() {
    return false;
  }
  let max_above = width + offset_above;
  if above_edge.len() <= max_above {
    return false;
  }
  assert!(output.rect().width >= width && output.rect().height >= height);
  let is_u8 = T::type_enum() == PixelType::U8;
  let above_ptr = above_edge.as_ptr() as *const u8;
  let left_ptr = left_edge.as_ptr() as *const u8;
  let left_len = left_edge.len();
  let tl: i32 = top_left_edge.into();
  // SAFETY: bounds checked above; left edge accesses mirror the scalar path.
  unsafe {
    if is_u8 {
      dir_mid90_impl::<T, true>(
        output,
        above_ptr,
        left_ptr,
        left_len,
        tl,
        offset_above,
        offset_left,
        dx,
        dy,
        enable_edge_filter,
        width,
        height,
        bit_depth,
      )
    } else {
      dir_mid90_impl::<T, false>(
        output,
        above_ptr,
        left_ptr,
        left_len,
        tl,
        offset_above,
        offset_left,
        dx,
        dy,
        enable_edge_filter,
        width,
        height,
        bit_depth,
      )
    }
  }
}

pub fn pred_directional_lt90<T: Pixel>(
  output: &mut PlaneRegionMut<'_, T>, above_edge: &[T], offset_above: usize,
  dx: usize, width: usize, height: usize, bit_depth: usize,
) -> bool {
  if !matches!(T::type_enum(), PixelType::U8 | PixelType::U16) {
    return false;
  }
  let max_base_x = height + width - 1;
  if above_edge.len() <= max_base_x + offset_above {
    return false;
  }
  assert!(output.rect().width >= width && output.rect().height >= height);
  let is_u8 = T::type_enum() == PixelType::U8;
  let above_ptr = above_edge.as_ptr() as *const u8;
  // SAFETY: caller provides valid edge slice and output region.
  unsafe {
    if is_u8 {
      dir_lt90_impl::<T, true>(
        output,
        above_ptr,
        offset_above,
        dx,
        width,
        height,
        bit_depth,
      )
    } else {
      dir_lt90_impl::<T, false>(
        output,
        above_ptr,
        offset_above,
        dx,
        width,
        height,
        bit_depth,
      )
    }
  }
}

#[inline(always)]
pub fn dispatch_predict_intra<T: Pixel>(
  mode: PredictionMode, variant: PredictionVariant,
  dst: &mut PlaneRegionMut<'_, T>, width: usize, height: usize, angle: isize,
  ac: &[i16], above: &[T], left: &[T], top_left: &[T], bit_depth: usize,
) -> bool {
  if !matches!(T::type_enum(), PixelType::U8 | PixelType::U16) {
    return false;
  }
  assert!(width > 0 && height > 0);
  assert!(width <= crate::context::MAX_TX_SIZE);
  assert!(height <= crate::context::MAX_TX_SIZE);
  assert!(dst.rect().width >= width && dst.rect().height >= height);
  let tl: i32 = match top_left.first() {
    Some(&v) => v.into(),
    None => return false,
  };
  match mode {
    PredictionMode::DC_PRED | PredictionMode::UV_CFL_PRED => match variant {
      PredictionVariant::LEFT => assert!(left.len() >= height),
      PredictionVariant::TOP => assert!(above.len() >= width),
      PredictionVariant::BOTH => {
        assert!(left.len() >= height);
        assert!(above.len() >= width);
      }
      PredictionVariant::NONE => {}
    },
    PredictionMode::V_PRED if angle == 90 => {
      assert!(above.len() >= width)
    }
    PredictionMode::H_PRED if angle == 180 => {
      assert!(left.len() >= height)
    }
    PredictionMode::PAETH_PRED
    | PredictionMode::SMOOTH_PRED
    | PredictionMode::SMOOTH_V_PRED
    | PredictionMode::SMOOTH_H_PRED => {
      assert!(left.len() >= height);
      assert!(above.len() >= width);
    }
    _ => {}
  }
  let is_u8 = T::type_enum() == PixelType::U8;
  let dst_ptr = dst.data_ptr_mut() as *mut u8;
  let stride = T::to_asm_stride(dst.plane_cfg.stride) as usize;
  let above_ptr = above.as_ptr() as *const u8;
  let left_ptr = left.as_ptr() as *const u8;

  // SAFETY: pointers come from slices/plane regions that cover the block.
  unsafe {
    if is_u8 {
      pred_dispatch::<true>(
        mode, variant, dst_ptr, stride, width, height, angle, ac, above_ptr,
        left_ptr, tl, bit_depth,
      )
    } else {
      pred_dispatch::<false>(
        mode, variant, dst_ptr, stride, width, height, angle, ac, above_ptr,
        left_ptr, tl, bit_depth,
      )
    }
  }
}

#[inline(always)]
/// # Safety
/// The edge pointers and destination must cover the block for the
/// selected mode; `ac` must cover the CFL block.
unsafe fn pred_dispatch<const IS_U8: bool>(
  mode: PredictionMode, variant: PredictionVariant, dst: *mut u8,
  stride: usize, width: usize, height: usize, angle: isize, ac: &[i16],
  above: *const u8, left: *const u8, tl: i32, bit_depth: usize,
) -> bool {
  match mode {
    PredictionMode::DC_PRED => {
      let avg = match variant {
        PredictionVariant::NONE => 128u32 << (bit_depth - 8),
        PredictionVariant::LEFT => {
          let sum = sum_edge::<IS_U8>(left, height);
          (sum + (height >> 1) as u32) / height as u32
        }
        PredictionVariant::TOP => {
          let sum = sum_edge::<IS_U8>(above, width);
          (sum + (width >> 1) as u32) / width as u32
        }
        PredictionVariant::BOTH => {
          let sum =
            sum_edge::<IS_U8>(left, height) + sum_edge::<IS_U8>(above, width);
          let len = (width + height) as u32;
          (sum + (len >> 1)) / len
        }
      };
      pred_constant::<IS_U8>(dst, stride, width, height, avg as i32);
      true
    }
    PredictionMode::V_PRED if angle == 90 => {
      pred_v::<IS_U8>(dst, stride, above, width, height);
      true
    }
    PredictionMode::H_PRED if angle == 180 => {
      pred_h::<IS_U8>(dst, stride, left, width, height);
      true
    }
    PredictionMode::PAETH_PRED => {
      pred_paeth::<IS_U8>(dst, stride, above, left, width, height, tl);
      true
    }
    PredictionMode::SMOOTH_PRED => {
      pred_smooth::<IS_U8>(dst, stride, above, left, width, height);
      true
    }
    PredictionMode::SMOOTH_V_PRED => {
      pred_smooth_v::<IS_U8>(dst, stride, above, left, width, height);
      true
    }
    PredictionMode::SMOOTH_H_PRED => {
      pred_smooth_h::<IS_U8>(dst, stride, above, left, width, height);
      true
    }
    PredictionMode::UV_CFL_PRED => {
      if ac.len() < width * height {
        return false;
      }
      let alpha = angle as i16;
      let avg = match variant {
        PredictionVariant::NONE => (128u32 << (bit_depth - 8)) as i32,
        PredictionVariant::LEFT => {
          let sum = sum_edge::<IS_U8>(left, height);
          ((sum + (height >> 1) as u32) / height as u32) as i32
        }
        PredictionVariant::TOP => {
          let sum = sum_edge::<IS_U8>(above, width);
          ((sum + (width >> 1) as u32) / width as u32) as i32
        }
        PredictionVariant::BOTH => {
          let sum =
            sum_edge::<IS_U8>(left, height) + sum_edge::<IS_U8>(above, width);
          let len = (width + height) as u32;
          ((sum + (len >> 1)) / len) as i32
        }
      };
      pred_constant::<IS_U8>(dst, stride, width, height, avg);
      if alpha != 0 {
        cfl_apply_impl::<IS_U8>(
          dst, stride, ac, alpha, width, height, bit_depth, avg,
        );
      }
      true
    }
    _ => false,
  }
}

// ---------------------------------------------------------------------------
// Intra edge filter (IEF).

#[inline(always)]
fn splat_i16(v: i16) -> v128 {
  i16x8_splat(v)
}

const EDGE_KERNEL: [[u32; 5]; 3] =
  [[0, 4, 8, 4, 0], [0, 5, 6, 5, 0], [2, 4, 4, 4, 2]];

const MAX_EDGE_FILTER_SIZE: usize = 2 * crate::context::MAX_TX_SIZE + 1;

#[inline(always)]
fn filter_edge_scalar<const IS_U8: bool>(
  tmp: *const u8, size: usize, i: usize, k: &[u32; 5],
) -> i32 {
  let elem: usize = if IS_U8 { 1 } else { 2 };
  let mut s: u32 = 0;
  let mut j = 0;
  while j < 5 {
    let idx = (i + j).saturating_sub(2).min(size - 1);
    // SAFETY: `idx` is clamped to `size - 1` and `tmp` holds `size`
    // initialized edge entries.
    let v = unsafe { load1::<IS_U8>(tmp.add(idx * elem)) } as u32;
    s += k[j] * v;
    j += 1;
  }
  ((s + 8) >> 4) as i32
}

#[inline(always)]
/// # Safety
/// `edge` must be valid for `size` bytes.
unsafe fn filter_edge_u8<const K: usize>(size: usize, edge: *mut u8) -> bool {
  if !(2..=MAX_EDGE_FILTER_SIZE).contains(&size) {
    return false;
  }
  let k = &EDGE_KERNEL[K - 1];
  let mut tmp = [0u8; MAX_EDGE_FILTER_SIZE];
  ptr::copy_nonoverlapping(edge, tmp.as_mut_ptr(), size);
  let tmp_ptr = tmp.as_ptr();

  // Index 1 is the only point where the kernel clamps on the left side.
  *edge.add(1) = filter_edge_scalar::<true>(tmp_ptr, size, 1, k) as u8;

  let hi = size.saturating_sub(2);
  let w0 = i16x8_splat(k[0] as i16);
  let w1 = i16x8_splat(k[1] as i16);
  let w2 = i16x8_splat(k[2] as i16);
  let w3 = i16x8_splat(k[3] as i16);
  let w4 = i16x8_splat(k[4] as i16);
  let round = i16x8_splat(8);
  let mut i = 2;
  while i + 8 <= hi {
    let b = load8::<true>(tmp_ptr.add(i - 1));
    let c = load8::<true>(tmp_ptr.add(i));
    let d = load8::<true>(tmp_ptr.add(i + 1));
    let sum = if K == 3 {
      let a = load8::<true>(tmp_ptr.add(i - 2));
      let e = load8::<true>(tmp_ptr.add(i + 2));
      i16x8_add(
        i16x8_add(i16x8_mul(a, w0), i16x8_mul(b, w1)),
        i16x8_add(
          i16x8_mul(c, w2),
          i16x8_add(i16x8_mul(d, w3), i16x8_mul(e, w4)),
        ),
      )
    } else {
      i16x8_add(
        i16x8_add(i16x8_mul(b, w1), i16x8_mul(c, w2)),
        i16x8_mul(d, w3),
      )
    };
    let v = i16x8_shr(i16x8_add(sum, round), 4);
    let v8 = u8x16_narrow_i16x8(v, v);
    v128_store64_lane::<0>(v8, edge.add(i) as *mut u64);
    i += 8;
  }
  while i < size {
    *edge.add(i) = filter_edge_scalar::<true>(tmp_ptr, size, i, k) as u8;
    i += 1;
  }
  true
}

#[inline(always)]
/// # Safety
/// `edge` must be valid for `size` u16 values.
unsafe fn filter_edge_u16<const K: usize>(
  size: usize, edge: *mut u16,
) -> bool {
  if !(2..=MAX_EDGE_FILTER_SIZE).contains(&size) {
    return false;
  }
  let k = &EDGE_KERNEL[K - 1];
  let mut tmp = [0u16; MAX_EDGE_FILTER_SIZE];
  ptr::copy_nonoverlapping(edge, tmp.as_mut_ptr(), size);
  let tmp_ptr = tmp.as_ptr();
  let tmp_bytes = tmp_ptr as *const u8;

  *edge.add(1) = filter_edge_scalar::<false>(tmp_bytes, size, 1, k) as u16;

  let hi = size.saturating_sub(2);
  let w0 = i32x4_splat(k[0] as i32);
  let w1 = i32x4_splat(k[1] as i32);
  let w2 = i32x4_splat(k[2] as i32);
  let w3 = i32x4_splat(k[3] as i32);
  let w4 = i32x4_splat(k[4] as i32);
  let round = i32x4_splat(8);
  let mut i = 2;
  while i + 4 <= hi {
    let b = load4::<false>(tmp_bytes.add((i - 1) * 2));
    let c = load4::<false>(tmp_bytes.add(i * 2));
    let d = load4::<false>(tmp_bytes.add((i + 1) * 2));
    let sum = if K == 3 {
      let a = load4::<false>(tmp_bytes.add((i - 2) * 2));
      let e = load4::<false>(tmp_bytes.add((i + 2) * 2));
      i32x4_add(
        i32x4_add(i32x4_mul(a, w0), i32x4_mul(b, w1)),
        i32x4_add(
          i32x4_mul(c, w2),
          i32x4_add(i32x4_mul(d, w3), i32x4_mul(e, w4)),
        ),
      )
    } else {
      i32x4_add(
        i32x4_add(i32x4_mul(b, w1), i32x4_mul(c, w2)),
        i32x4_mul(d, w3),
      )
    };
    let v = i32x4_shr(i32x4_add(sum, round), 4);
    store4::<false>(edge.add(i) as *mut u8, v);
    i += 4;
  }
  while i < size {
    *edge.add(i) = filter_edge_scalar::<false>(tmp_bytes, size, i, k) as u16;
    i += 1;
  }
  true
}

/// Filter an intra edge of `size` pixels with the given IEF strength (1..=3).
/// Returns false if the call should be handled by the scalar fallback.
pub fn filter_edge<T: Pixel>(
  size: usize, strength: u8, edge: &mut [T],
) -> bool {
  if strength == 0 || strength > 3 || edge.len() < size {
    return false;
  }
  // SAFETY: `edge.len() >= size` was checked above and the kernels validate
  // the supported `size` range before accessing `edge`.
  unsafe {
    match (T::type_enum(), strength) {
      (PixelType::U8, 1) => {
        filter_edge_u8::<1>(size, edge.as_mut_ptr() as *mut u8)
      }
      (PixelType::U8, 2) => {
        filter_edge_u8::<2>(size, edge.as_mut_ptr() as *mut u8)
      }
      (PixelType::U8, 3) => {
        filter_edge_u8::<3>(size, edge.as_mut_ptr() as *mut u8)
      }
      (PixelType::U16, 1) => {
        filter_edge_u16::<1>(size, edge.as_mut_ptr() as *mut u16)
      }
      (PixelType::U16, 2) => {
        filter_edge_u16::<2>(size, edge.as_mut_ptr() as *mut u16)
      }
      (PixelType::U16, 3) => {
        filter_edge_u16::<3>(size, edge.as_mut_ptr() as *mut u16)
      }
      _ => false,
    }
  }
}

#[inline(always)]
/// # Safety
/// `edge` must be valid for `2 * size + 1` bytes.
unsafe fn upsample_edge_u8(
  size: usize, edge: *mut u8, bit_depth: usize,
) -> bool {
  if size == 0 || size > crate::context::MAX_TX_SIZE || bit_depth > 12 {
    return false;
  }
  let mut dup = [0u8; crate::context::MAX_TX_SIZE + 3];
  let dp = dup.as_mut_ptr();
  ptr::copy_nonoverlapping(edge, dp.add(1), size + 1);
  *dp = *edge;
  *dp.add(size + 2) = *edge.add(size);

  let max_v = (1i32 << bit_depth) - 1;
  let zero16 = i16x8_splat(0);
  let max16 = i16x8_splat(max_v as i16);
  let nine = i16x8_splat(9);
  let round = i16x8_splat(8);
  let mut i = 0;
  while i + 8 <= size {
    let d0 = load8::<true>(dp.add(i));
    let d1 = load8::<true>(dp.add(i + 1));
    let d2 = load8::<true>(dp.add(i + 2));
    let d3 = load8::<true>(dp.add(i + 3));
    let s = i16x8_sub(
      i16x8_add(i16x8_mul(d1, nine), i16x8_mul(d2, nine)),
      i16x8_add(d0, d3),
    );
    let f = i16x8_shr(i16x8_add(s, round), 4);
    let f = i16x8_min(i16x8_max(f, zero16), max16);
    let fb = u8x16_narrow_i16x8(f, f);
    let db = u8x16_narrow_i16x8(d2, d2);
    let inter =
      i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(
        fb, db,
      );
    ptr::write_unaligned(edge.add(2 * i + 1) as *mut v128, inter);
    i += 8;
  }
  while i < size {
    let s = -(*dp.add(i) as i32)
      + 9 * (*dp.add(i + 1) as i32)
      + 9 * (*dp.add(i + 2) as i32)
      - (*dp.add(i + 3) as i32);
    let v = ((s + 8) >> 4).clamp(0, max_v) as u8;
    *edge.add(2 * i + 1) = v;
    *edge.add(2 * i + 2) = *dp.add(i + 2);
    i += 1;
  }
  true
}

#[inline(always)]
/// # Safety
/// `edge` must be valid for `2 * size + 1` u16 values.
unsafe fn upsample_edge_u16(
  size: usize, edge: *mut u16, bit_depth: usize,
) -> bool {
  if size == 0 || size > crate::context::MAX_TX_SIZE || bit_depth > 12 {
    return false;
  }
  let mut dup = [0u16; crate::context::MAX_TX_SIZE + 3];
  let dp = dup.as_mut_ptr();
  ptr::copy_nonoverlapping(edge, dp.add(1), size + 1);
  *dp = *edge;
  *dp.add(size + 2) = *edge.add(size);

  let max_v = (1i32 << bit_depth) - 1;
  let zero = i32x4_splat(0);
  let max_vv = i32x4_splat(max_v);
  let nine = i32x4_splat(9);
  let round = i32x4_splat(8);
  let dpb = dp as *const u8;
  let mut i = 0;
  while i + 4 <= size {
    let d0 = load4::<false>(dpb.add(i * 2));
    let d1 = load4::<false>(dpb.add((i + 1) * 2));
    let d2 = load4::<false>(dpb.add((i + 2) * 2));
    let d3 = load4::<false>(dpb.add((i + 3) * 2));
    let s = i32x4_sub(
      i32x4_add(i32x4_mul(d1, nine), i32x4_mul(d2, nine)),
      i32x4_add(d0, d3),
    );
    let f = i32x4_shr(i32x4_add(s, round), 4);
    let f = i32x4_min(i32x4_max(f, zero), max_vv);
    let fb = i16x8_narrow_i32x4(f, f);
    let db = i16x8_narrow_i32x4(d2, d2);
    let inter = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(fb, db);
    ptr::write_unaligned(edge.add(2 * i + 1) as *mut v128, inter);
    i += 4;
  }
  while i < size {
    let s = -(*dp.add(i) as i32)
      + 9 * (*dp.add(i + 1) as i32)
      + 9 * (*dp.add(i + 2) as i32)
      - (*dp.add(i + 3) as i32);
    let v = ((s + 8) >> 4).clamp(0, max_v) as u16;
    *edge.add(2 * i + 1) = v;
    *edge.add(2 * i + 2) = *dp.add(i + 2);
    i += 1;
  }
  true
}

/// Upsample an intra edge (2x) for IEF.
/// Returns false if the call should be handled by the scalar fallback.
pub fn upsample_edge<T: Pixel>(
  size: usize, edge: &mut [T], bit_depth: usize,
) -> bool {
  if edge.len() < 2 * size + 1 {
    return false;
  }
  // SAFETY: `edge` holds `2 * size + 1` elements, as checked above, and the
  // kernels validate the size and bit depth before writing.
  unsafe {
    match T::type_enum() {
      PixelType::U8 => {
        upsample_edge_u8(size, edge.as_mut_ptr() as *mut u8, bit_depth)
      }
      PixelType::U16 => {
        upsample_edge_u16(size, edge.as_mut_ptr() as *mut u16, bit_depth)
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Directional prediction for p_angle > 180 (upsampling disabled).
//
// The predictor walks the left edge (stored bottom-to-top, so sampled in
// descending memory order) with a fractional step `dy / 64` per column. For a
// fixed column chunk the sampled positions differ between columns by at most
// `bmax - b0`, so all lanes of a chunk can be gathered from a single 16-byte
// window of the edge with `i8x16_swizzle`.

#[inline(always)]
/// # Safety
/// `left_ptr` must provide `left_len` samples and `dst` must cover the
/// `height x width` block with `stride` bytes per row.
unsafe fn dir_gt180_u8(
  dst: *mut u8, stride: usize, left_ptr: *const u8, left_len: usize,
  offset_left: usize, dy: usize, width: usize, height: usize,
  bit_depth: usize,
) -> bool {
  if left_len == 0 || left_len - 1 < 15 || dy == 0 {
    return false;
  }
  let l = left_len - 1;
  let sample_max = (1i32 << bit_depth) - 1;
  if sample_max > 255 {
    return false;
  }
  // Check every column chunk can be gathered from one window.
  let mut j = 0;
  while j < width {
    let w = (width - j).min(16);
    let b0 = ((j + 1) * dy) >> 6;
    let bmax = ((j + w) * dy) >> 6;
    if bmax - b0 > 14 || bmax > 127 || l < bmax + offset_left + height {
      return false;
    }
    j += 16;
  }
  let zero = i16x8_splat(0);
  let max_v = i16x8_splat(sample_max as i16);
  let round = i16x8_splat(16);
  let half = i16x8_splat(32);
  let one = i8x16_splat(1);

  let mut j0 = 0;
  while j0 < width {
    let w = (width - j0).min(16);
    let bmax = ((j0 + w) * dy) >> 6;
    let mut b_arr = [0u8; 16];
    let mut sh_arr = [0i16; 16];
    for t in 0..16 {
      let tt = if t < w { t } else { 0 };
      let idx = (j0 + tt + 1) * dy;
      b_arr[t] = (idx >> 6) as u8;
      sh_arr[t] = ((idx >> 1) & 31) as i16;
    }
    let d_vec = ptr::read_unaligned(b_arr.as_ptr() as *const v128);
    let sh_lo = ptr::read_unaligned(sh_arr.as_ptr() as *const v128);
    let sh_hi = ptr::read_unaligned(sh_arr.as_ptr().add(8) as *const v128);
    let w1_lo = sh_lo;
    let w0_lo = i16x8_sub(half, sh_lo);
    let w1_hi = sh_hi;
    let w0_hi = i16x8_sub(half, sh_hi);
    for i in 0..height {
      let k = bmax + offset_left + i + 1;
      let p = l - if k > 15 { k } else { 15 };
      let big = ptr::read_unaligned(left_ptr.add(p) as *const v128);
      let c: i8 = if k <= 15 {
        (14i32 - offset_left as i32 - i as i32) as i8
      } else {
        bmax as i8
      };
      let idx_b = i8x16_sub(i8x16_splat(c), d_vec);
      let idx_a = i8x16_add(idx_b, one);
      let a8 = i8x16_swizzle(big, idx_a);
      let b8 = i8x16_swizzle(big, idx_b);
      let row = dst.add(i * stride);
      let alo = u16x8_extend_low_u8x16(a8);
      let blo = u16x8_extend_low_u8x16(b8);
      let sum = i16x8_add(
        i16x8_add(i16x8_mul(alo, w0_lo), i16x8_mul(blo, w1_lo)),
        round,
      );
      let rlo = i16x8_min(i16x8_max(i16x8_shr(sum, 5), zero), max_v);
      if w <= 8 {
        let v8 = u8x16_narrow_i16x8(rlo, rlo);
        if w == 4 {
          v128_store32_lane::<0>(v8, row.add(j0) as *mut u32);
        } else {
          v128_store64_lane::<0>(v8, row.add(j0) as *mut u64);
        }
      } else {
        let ahi = u16x8_extend_high_u8x16(a8);
        let bhi = u16x8_extend_high_u8x16(b8);
        let sumh = i16x8_add(
          i16x8_add(i16x8_mul(ahi, w0_hi), i16x8_mul(bhi, w1_hi)),
          round,
        );
        let rhi = i16x8_min(i16x8_max(i16x8_shr(sumh, 5), zero), max_v);
        let v8 = u8x16_narrow_i16x8(rlo, rhi);
        ptr::write_unaligned(row.add(j0) as *mut v128, v8);
      }
    }
    j0 += 16;
  }
  true
}

#[inline(always)]
/// # Safety
/// `left_ptr` must provide `left_len` samples and `dst` must cover the
/// `height x width` block with `stride` bytes per row.
unsafe fn dir_gt180_u16(
  dst: *mut u8, stride: usize, left_ptr: *const u8, left_len: usize,
  offset_left: usize, dy: usize, width: usize, height: usize,
  bit_depth: usize,
) -> bool {
  if left_len == 0 || left_len - 1 < 7 || dy == 0 || bit_depth > 10 {
    return false;
  }
  let l = left_len - 1;
  let sample_max = (1i32 << bit_depth) - 1;
  let mut j = 0;
  while j < width {
    let w = (width - j).min(8);
    let b0 = ((j + 1) * dy) >> 6;
    let bmax = ((j + w) * dy) >> 6;
    if bmax - b0 > 6 || bmax > 127 || l < bmax + offset_left + height {
      return false;
    }
    j += 8;
  }
  let zero = i16x8_splat(0);
  let max_v = i16x8_splat(sample_max as i16);
  let round = i16x8_splat(16);
  let half = i16x8_splat(32);
  let lo_mask = u16x8_splat(0x00FF);
  let hi_mask = u16x8_splat(0xFF00);
  let two = i8x16_splat(2);

  let mut j0 = 0;
  while j0 < width {
    let w = (width - j0).min(8);
    let bmax = ((j0 + w) * dy) >> 6;
    let mut blo_idx = [0u8; 16];
    let mut bhi_idx = [0u8; 16];
    let mut sh_arr = [0i16; 8];
    for t in 0..8 {
      let tt = if t < w { t } else { 0 };
      let idx = (j0 + tt + 1) * dy;
      let bt = (idx >> 6) as i32;
      let byte = ((bmax as i32 - bt) * 2) as u8;
      blo_idx[2 * t] = byte;
      bhi_idx[2 * t + 1] = byte + 1;
      sh_arr[t] = ((idx >> 1) & 31) as i16;
    }
    let d_lo = ptr::read_unaligned(blo_idx.as_ptr() as *const v128);
    let d_hi = ptr::read_unaligned(bhi_idx.as_ptr() as *const v128);
    let sh_lo = ptr::read_unaligned(sh_arr.as_ptr() as *const v128);
    let w1_lo = sh_lo;
    let w0_lo = i16x8_sub(half, sh_lo);
    for i in 0..height {
      // Window of 8 u16 samples ending at the highest needed sample.
      let k = bmax + offset_left + i + 1;
      let p = l - if k > 7 { k } else { 7 };
      let big = ptr::read_unaligned(left_ptr.add(p * 2) as *const v128);
      let adj: i32 = if k <= 7 {
        (7i32 - bmax as i32 - offset_left as i32 - i as i32) * 2
      } else {
        2
      };
      let adj_v = i8x16_splat(adj as i8);
      let idx_a_lo = i8x16_add(d_lo, adj_v);
      let idx_a_hi = i8x16_add(d_hi, adj_v);
      let idx_b_lo = i8x16_sub(idx_a_lo, two);
      let idx_b_hi = i8x16_sub(idx_a_hi, two);
      let av = v128_or(
        v128_and(i8x16_swizzle(big, idx_a_lo), lo_mask),
        v128_and(i8x16_swizzle(big, idx_a_hi), hi_mask),
      );
      let bv = v128_or(
        v128_and(i8x16_swizzle(big, idx_b_lo), lo_mask),
        v128_and(i8x16_swizzle(big, idx_b_hi), hi_mask),
      );
      let sum = i16x8_add(
        i16x8_add(i16x8_mul(av, w0_lo), i16x8_mul(bv, w1_lo)),
        round,
      );
      let res = i16x8_min(i16x8_max(i16x8_shr(sum, 5), zero), max_v);
      let row = dst.add(i * stride);
      if w == 4 {
        v128_store64_lane::<0>(res, row.add(j0 * 2) as *mut u64);
      } else {
        ptr::write_unaligned(row.add(j0 * 2) as *mut v128, res);
      }
    }
    j0 += 8;
  }
  true
}

/// Directional prediction for `p_angle > 180` with no edge upsampling.
/// Returns false if the call should be handled by the scalar fallback.
pub fn pred_directional_gt180<T: Pixel>(
  output: &mut PlaneRegionMut<'_, T>, left_edge: &[T], offset_left: usize,
  dy: usize, width: usize, height: usize, bit_depth: usize,
) -> bool {
  if left_edge.is_empty()
    || !matches!(T::type_enum(), PixelType::U8 | PixelType::U16)
  {
    return false;
  }
  assert!(output.rect().width >= width && output.rect().height >= height);
  let dst_ptr = output.data_ptr_mut() as *mut u8;
  let stride = T::to_asm_stride(output.plane_cfg.stride) as usize;
  let left_ptr = left_edge.as_ptr() as *const u8;
  let left_len = left_edge.len();
  let is_u8 = T::type_enum() == PixelType::U8;
  // SAFETY: bounds are checked inside the kernels.
  unsafe {
    if is_u8 {
      dir_gt180_u8(
        dst_ptr,
        stride,
        left_ptr,
        left_len,
        offset_left,
        dy,
        width,
        height,
        bit_depth,
      )
    } else {
      dir_gt180_u16(
        dst_ptr,
        stride,
        left_ptr,
        left_len,
        offset_left,
        dy,
        width,
        height,
        bit_depth,
      )
    }
  }
}

// ---------------------------------------------------------------------------
// CFL AC generation (4:4:4 luma, i.e. XDEC = YDEC = 0).

pub fn pred_cfl_ac<T: Pixel>(
  ac: &mut [MaybeUninit<i16>], luma: &PlaneRegion<'_, T>, width: usize,
  height: usize, w_pad: usize, h_pad: usize,
) -> bool {
  if !matches!(T::type_enum(), PixelType::U8 | PixelType::U16) {
    return false;
  }
  let area = width * height;
  if ac.len() < area
    || width < 8
    || height == 0
    || luma.rect().width < width
    || luma.rect().height < height
  {
    return false;
  }
  if width < w_pad * 4 || height < h_pad * 4 {
    return false;
  }
  let max_luma_w = width - w_pad * 4;
  let max_luma_h = height - h_pad * 4;
  let max_luma_x = max_luma_w.max(8) - 1;
  let max_luma_y = max_luma_h.max(8) - 1;
  let is_u8 = T::type_enum() == PixelType::U8;
  let src = luma.data_ptr() as *const u8;
  let byte_stride = T::to_asm_stride(luma.plane_cfg.stride) as usize;
  let ac_ptr = ac.as_mut_ptr() as *mut i16;
  let xlim = (max_luma_x + 1).min(width);
  let rows_unique = (max_luma_y + 1).min(height);
  let mut total: i32 = 0;
  let mut last_row_sum: i32 = 0;
  // SAFETY: `luma` covers the block and `ac` has room for `area` samples.
  unsafe {
    for y in 0..rows_unique {
      let row = src.add(y * byte_stride);
      let ac_row = ac_ptr.add(y * width);
      let mut acc0 = i32x4_splat(0);
      let mut acc1 = i32x4_splat(0);
      let mut scalar_sum: i32 = 0;
      let mut x = 0;
      while x + 8 <= xlim {
        let v = if is_u8 {
          let raw = ptr::read_unaligned(row.add(x) as *const u64);
          u16x8_extend_low_u8x16(i64x2_splat(raw as i64))
        } else {
          ptr::read_unaligned(row.add(x * 2) as *const v128)
        };
        let v8 = i16x8_shl(v, 3);
        ptr::write_unaligned(ac_row.add(x) as *mut v128, v8);
        acc0 = i32x4_add(acc0, i32x4_extend_low_i16x8(v8));
        acc1 = i32x4_add(acc1, i32x4_extend_high_i16x8(v8));
        x += 8;
      }
      while x < xlim {
        let sample = if is_u8 {
          *row.add(x) as i32
        } else {
          ptr::read_unaligned(row.add(x * 2) as *const u16) as i32
        } << 3;
        *ac_row.add(x) = sample as i16;
        scalar_sum += sample;
        x += 1;
      }
      let row_sum = sum4(i32x4_add(acc0, acc1)) + scalar_sum;
      if xlim < width {
        let sample = if is_u8 {
          *row.add(max_luma_x) as i32
        } else {
          ptr::read_unaligned(row.add(max_luma_x * 2) as *const u16) as i32
        } << 3;
        let clamped = (width - xlim) as i32 * sample;
        let v = splat_i16(sample as i16);
        let mut xi = xlim;
        while xi + 8 <= width {
          ptr::write_unaligned(ac_row.add(xi) as *mut v128, v);
          xi += 8;
        }
        while xi < width {
          *ac_row.add(xi) = sample as i16;
          xi += 1;
        }
        last_row_sum = row_sum + clamped;
        total += last_row_sum;
      } else {
        last_row_sum = row_sum;
        total += row_sum;
      }
    }
    // Rows clamped against the bottom of the luma region repeat the last row.
    if rows_unique < height {
      let src_row = ac_ptr.add((rows_unique - 1) * width);
      let mut y = rows_unique;
      while y < height {
        let dst_row = ac_ptr.add(y * width);
        let mut x = 0;
        while x + 8 <= width {
          let v = ptr::read_unaligned(src_row.add(x) as *const v128);
          ptr::write_unaligned(dst_row.add(x) as *mut v128, v);
          x += 8;
        }
        while x < width {
          *dst_row.add(x) = *src_row.add(x);
          x += 1;
        }
        total += last_row_sum;
        y += 1;
      }
    }
    let shift = width.trailing_zeros() + height.trailing_zeros();
    let average = ((total + (1 << (shift - 1))) >> shift) as i16;
    let avg_v = i16x8_splat(average);
    let mut i = 0;
    while i + 8 <= area {
      let v = ptr::read_unaligned(ac_ptr.add(i) as *const v128);
      ptr::write_unaligned(ac_ptr.add(i) as *mut v128, i16x8_sub(v, avg_v));
      i += 8;
    }
    while i < area {
      *ac_ptr.add(i) -= average;
      i += 1;
    }
  }
  true
}

// ---------------------------------------------------------------------------
// Byte/sample reversal helpers for the intra edge buffers.

#[inline(always)]
fn rev16(v: v128) -> v128 {
  i8x16_shuffle::<15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0>(v, v)
}

#[inline(always)]
fn rev8_u16(v: v128) -> v128 {
  i16x8_shuffle::<7, 6, 5, 4, 3, 2, 1, 0>(v, v)
}

#[inline(always)]
/// # Safety
/// `dst` must be writable for `n` bytes and `src` must be readable for
/// `n` bytes.
unsafe fn rev_copy_u8(dst: *mut u8, src: *const u8, n: usize) {
  if n >= 16 {
    let mut i = 0;
    while i + 16 <= n {
      let v = ptr::read_unaligned(src.add(n - 16 - i) as *const v128);
      ptr::write_unaligned(dst.add(i) as *mut v128, rev16(v));
      i += 16;
    }
    if i < n {
      // The last 16-byte window of the reversed output spans the full
      // source window; the overlapping lanes reproduce the previous chunk.
      let v = ptr::read_unaligned(src as *const v128);
      ptr::write_unaligned(dst.add(n - 16) as *mut v128, rev16(v));
    }
  } else {
    for k in 0..n {
      *dst.add(k) = *src.add(n - 1 - k);
    }
  }
}

#[inline(always)]
/// # Safety
/// `dst` must be writable for `n` u16 values and `src` must be readable
/// for `n` u16 values.
unsafe fn rev_copy_u16(dst: *mut u16, src: *const u16, n: usize) {
  if n >= 8 {
    let mut i = 0;
    while i + 8 <= n {
      let v = ptr::read_unaligned(src.add(n - 8 - i) as *const v128);
      ptr::write_unaligned(dst.add(i) as *mut v128, rev8_u16(v));
      i += 8;
    }
    if i < n {
      // The last 8-lane window of the reversed output spans the full
      // source window; the overlapping lanes reproduce the previous chunk.
      let v = ptr::read_unaligned(src as *const v128);
      ptr::write_unaligned(dst.add(n - 8) as *mut v128, rev8_u16(v));
    }
  } else {
    for k in 0..n {
      *dst.add(k) = *src.add(n - 1 - k);
    }
  }
}

#[inline(always)]
/// # Safety
/// `p` must be valid for `n` bytes of read/write access.
unsafe fn rev_inplace_u8(p: *mut u8, n: usize) {
  let mut i = 0;
  let mut j = n;
  while j - i >= 32 {
    let a = ptr::read_unaligned(p.add(i) as *const v128);
    let b = ptr::read_unaligned(p.add(j - 16) as *const v128);
    ptr::write_unaligned(p.add(i) as *mut v128, rev16(b));
    ptr::write_unaligned(p.add(j - 16) as *mut v128, rev16(a));
    i += 16;
    j -= 16;
  }
  if j - i >= 16 {
    let a = ptr::read_unaligned(p.add(i) as *const v128);
    let b = ptr::read_unaligned(p.add(j - 16) as *const v128);
    ptr::write_unaligned(p.add(i) as *mut v128, rev16(b));
    ptr::write_unaligned(p.add(j - 16) as *mut v128, rev16(a));
    i += 16;
    j -= 16;
  }
  while i < j {
    let t = *p.add(i);
    *p.add(i) = *p.add(j - 1);
    *p.add(j - 1) = t;
    i += 1;
    j -= 1;
  }
}

#[inline(always)]
/// # Safety
/// `p` must be valid for `n` u16 values of read/write access.
unsafe fn rev_inplace_u16(p: *mut u16, n: usize) {
  let mut i = 0;
  let mut j = n;
  while j - i >= 16 {
    let a = ptr::read_unaligned(p.add(i) as *const v128);
    let b = ptr::read_unaligned(p.add(j - 8) as *const v128);
    ptr::write_unaligned(p.add(i) as *mut v128, rev8_u16(b));
    ptr::write_unaligned(p.add(j - 8) as *mut v128, rev8_u16(a));
    i += 8;
    j -= 8;
  }
  if j - i >= 8 {
    let a = ptr::read_unaligned(p.add(i) as *const v128);
    let b = ptr::read_unaligned(p.add(j - 8) as *const v128);
    ptr::write_unaligned(p.add(i) as *mut v128, rev8_u16(b));
    ptr::write_unaligned(p.add(j - 8) as *mut v128, rev8_u16(a));
    i += 8;
    j -= 8;
  }
  while i < j {
    let t = *p.add(i);
    *p.add(i) = *p.add(j - 1);
    *p.add(j - 1) = t;
    i += 1;
    j -= 1;
  }
}

/// `dst[k] = src[src.len() - 1 - k]` for `k < src.len()`.
pub fn reverse_copy<T: Pixel>(dst: &mut [T], src: &[T]) -> bool {
  if dst.len() < src.len() {
    return false;
  }
  let n = src.len();
  // SAFETY: `dst.len() >= src.len()` was checked above, so both buffers
  // are valid for `n` pixels.
  unsafe {
    match T::type_enum() {
      PixelType::U8 => {
        rev_copy_u8(dst.as_mut_ptr() as *mut u8, src.as_ptr() as *const u8, n);
      }
      PixelType::U16 => {
        rev_copy_u16(
          dst.as_mut_ptr() as *mut u16,
          src.as_ptr() as *const u16,
          n,
        );
      }
    }
  }
  true
}

/// Reverse a slice in place.
pub fn reverse_in_place<T: Pixel>(s: &mut [T]) -> bool {
  let n = s.len();
  // SAFETY: the slice is valid for reads and writes of `n` pixels.
  unsafe {
    match T::type_enum() {
      PixelType::U8 => {
        rev_inplace_u8(s.as_mut_ptr() as *mut u8, n);
      }
      PixelType::U16 => {
        rev_inplace_u16(s.as_mut_ptr() as *mut u16, n);
      }
    }
  }
  true
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::frame::{AsRegion, Plane};

  #[test]
  fn reverse_copy_all_lengths() {
    let src: Vec<u8> = (0..80).collect();
    for n in 0..=src.len() {
      let mut dst = vec![0u8; n];
      assert!(reverse_copy(&mut dst, &src[..n]));
      let expected: Vec<u8> = src[..n].iter().rev().copied().collect();
      assert_eq!(dst, expected);
    }
    let src16: Vec<u16> = (0..80).collect();
    for n in 0..=src16.len() {
      let mut dst = vec![0u16; n];
      assert!(reverse_copy(&mut dst, &src16[..n]));
      let expected: Vec<u16> = src16[..n].iter().rev().copied().collect();
      assert_eq!(dst, expected);
    }
  }

  #[test]
  fn reverse_in_place_all_lengths() {
    for n in 0usize..=80 {
      let mut data: Vec<u8> = (0..n).map(|v| v as u8).collect();
      assert!(reverse_in_place(&mut data));
      let expected: Vec<u8> = (0..n).rev().map(|v| v as u8).collect();
      assert_eq!(data, expected);

      let mut data: Vec<u16> = (0..n).map(|v| v as u16).collect();
      assert!(reverse_in_place(&mut data));
      let expected: Vec<u16> = (0..n).rev().map(|v| v as u16).collect();
      assert_eq!(data, expected);
    }
  }

  #[test]
  fn pred_cfl_inner_10bit_no_overflow() {
    let mut plane = Plane::from_slice(&vec![256u16; 64 * 64], 64);
    let mut region = plane.as_region_mut();
    let ac = [7928i16; 8 * 8];
    assert!(pred_cfl_inner(&mut region, &ac, 16, 8, 8, 10));
    for y in 0..8 {
      for x in 0..8 {
        assert_eq!(region[y][x], 1023);
      }
    }
  }
}

#[cfg(test)]
mod kernel_test {
  use super::*;
  use crate::frame::{AsRegion, Plane};
  use crate::predict::rust;
  use crate::predict::rust::dr_intra_derivative;
  use crate::transform::TxSize::{TX_16X16, TX_4X4, TX_4X8, TX_8X4, TX_8X8};
  use crate::util::slice_assume_init_mut;
  use rand::{rng, RngExt};

  fn round_shift(v: i32, n: i32) -> i32 {
    (v + (1 << (n - 1))) >> n
  }

  fn fill<T: Pixel>(v: &mut [T], bd: usize) {
    let mut rng = rng();
    let max = 1u16 << bd;
    for x in v.iter_mut() {
      *x = T::cast_from(rng.random_range(0..max));
    }
  }

  fn scalar_cfl_apply<T: Pixel>(
    output: &mut PlaneRegionMut<'_, T>, ac: &[i16], alpha: i16, width: usize,
    height: usize, bit_depth: usize,
  ) {
    if alpha == 0 {
      return;
    }
    let sample_max = (1i32 << bit_depth) - 1;
    let avg: i32 = output[0][0].into();
    for y in 0..height {
      for x in 0..width {
        let prod = alpha as i32 * ac[y * width + x] as i32;
        let absq = (prod.abs() + 32) >> 6;
        let scaled = if prod < 0 { -absq } else { absq };
        output[y][x] = T::cast_from((avg + scaled).clamp(0, sample_max));
      }
    }
  }

  fn check_dispatch<T: Pixel>(bd: usize) {
    let sizes = [TX_4X4, TX_8X8, TX_4X8, TX_8X4, TX_16X16];
    for &tx_size in &sizes {
      let width = tx_size.width();
      let height = tx_size.height();
      let area = tx_size.area();
      let mut rng = rng();
      let mut above = vec![T::cast_from(0); width + height + 2];
      let mut left = vec![T::cast_from(0); width + height + 2];
      fill(&mut above, bd);
      fill(&mut left, bd);
      let top_left = [T::cast_from(rng.random_range(0..(1u16 << bd)))];
      let ac_limit = if bd == 8 { 2040i16 } else { 8184i16 };
      let ac: Vec<i16> =
        (0..area).map(|_| rng.random_range(-ac_limit..=ac_limit)).collect();

      for (mode, variant, angle) in [
        (PredictionMode::DC_PRED, PredictionVariant::NONE, 0isize),
        (PredictionMode::DC_PRED, PredictionVariant::LEFT, 0),
        (PredictionMode::DC_PRED, PredictionVariant::TOP, 0),
        (PredictionMode::DC_PRED, PredictionVariant::BOTH, 0),
        (PredictionMode::V_PRED, PredictionVariant::BOTH, 90),
        (PredictionMode::H_PRED, PredictionVariant::BOTH, 180),
        (PredictionMode::PAETH_PRED, PredictionVariant::BOTH, 0),
        (PredictionMode::SMOOTH_PRED, PredictionVariant::BOTH, 0),
        (PredictionMode::SMOOTH_V_PRED, PredictionVariant::BOTH, 0),
        (PredictionMode::SMOOTH_H_PRED, PredictionVariant::BOTH, 0),
        (PredictionMode::UV_CFL_PRED, PredictionVariant::NONE, 7),
        (PredictionMode::UV_CFL_PRED, PredictionVariant::LEFT, -15),
        (PredictionMode::UV_CFL_PRED, PredictionVariant::TOP, 15),
        (PredictionMode::UV_CFL_PRED, PredictionVariant::BOTH, 0),
      ] {
        let mut wasm_dst =
          Plane::from_slice(&vec![T::cast_from(0); area], width);
        let mut ref_dst = wasm_dst.clone();
        let above_slice = &above[..width];
        let left_slice = &left[..height];
        let handled = dispatch_predict_intra(
          mode,
          variant,
          &mut wasm_dst.as_region_mut(),
          width,
          height,
          angle,
          &ac,
          above_slice,
          left_slice,
          &top_left,
          bd,
        );
        assert!(handled, "dispatch not handled: {:?}", mode);
        let mut ref_region = ref_dst.as_region_mut();
        match mode {
          PredictionMode::DC_PRED => match variant {
            PredictionVariant::NONE => rust::pred_dc_128(
              &mut ref_region,
              above_slice,
              left_slice,
              width,
              height,
              bd,
            ),
            PredictionVariant::LEFT => rust::pred_dc_left(
              &mut ref_region,
              above_slice,
              left_slice,
              width,
              height,
              bd,
            ),
            PredictionVariant::TOP => rust::pred_dc_top(
              &mut ref_region,
              above_slice,
              left_slice,
              width,
              height,
              bd,
            ),
            PredictionVariant::BOTH => rust::pred_dc(
              &mut ref_region,
              above_slice,
              left_slice,
              width,
              height,
              bd,
            ),
          },
          PredictionMode::V_PRED => {
            rust::pred_v(&mut ref_region, above_slice, width, height)
          }
          PredictionMode::H_PRED => {
            rust::pred_h(&mut ref_region, left_slice, width, height)
          }
          PredictionMode::PAETH_PRED => rust::pred_paeth(
            &mut ref_region,
            above_slice,
            left_slice,
            top_left[0],
            width,
            height,
          ),
          PredictionMode::SMOOTH_PRED => rust::pred_smooth(
            &mut ref_region,
            above_slice,
            left_slice,
            width,
            height,
          ),
          PredictionMode::SMOOTH_V_PRED => rust::pred_smooth_v(
            &mut ref_region,
            above_slice,
            left_slice,
            width,
            height,
          ),
          PredictionMode::SMOOTH_H_PRED => rust::pred_smooth_h(
            &mut ref_region,
            above_slice,
            left_slice,
            width,
            height,
          ),
          PredictionMode::UV_CFL_PRED => {
            match variant {
              PredictionVariant::NONE => rust::pred_dc_128(
                &mut ref_region,
                above_slice,
                left_slice,
                width,
                height,
                bd,
              ),
              PredictionVariant::LEFT => rust::pred_dc_left(
                &mut ref_region,
                above_slice,
                left_slice,
                width,
                height,
                bd,
              ),
              PredictionVariant::TOP => rust::pred_dc_top(
                &mut ref_region,
                above_slice,
                left_slice,
                width,
                height,
                bd,
              ),
              PredictionVariant::BOTH => rust::pred_dc(
                &mut ref_region,
                above_slice,
                left_slice,
                width,
                height,
                bd,
              ),
            }
            scalar_cfl_apply(
              &mut ref_region,
              &ac,
              angle as i16,
              width,
              height,
              bd,
            );
          }
          _ => unreachable!(),
        }
        assert_eq!(
          wasm_dst.data_origin(),
          ref_dst.data_origin(),
          "dispatch {:?} {:?} {:?} bd={} angle={}",
          mode,
          variant,
          tx_size,
          bd,
          angle
        );
      }
    }
  }

  #[test]
  fn dispatch_matches_rust() {
    check_dispatch::<u8>(8);
    check_dispatch::<u16>(10);
    check_dispatch::<u16>(12);
  }

  fn scalar_filter_edge<T: Pixel>(size: usize, strength: u8, edge: &mut [T]) {
    const INTRA_EDGE_KERNEL: [[u32; 5]; 3] =
      [[0, 4, 8, 4, 0], [0, 5, 6, 5, 0], [2, 4, 4, 4, 2]];
    if strength == 0 {
      return;
    }
    let mut filtered = edge.to_vec();
    for i in 1..size {
      let mut s = 0;
      for j in 0..5 {
        let k = (i + j).saturating_sub(2).min(size - 1);
        s += INTRA_EDGE_KERNEL[(strength - 1) as usize][j]
          * edge[k].to_u32().unwrap();
      }
      filtered[i] = T::cast_from((s + 8) >> 4);
    }
    edge.copy_from_slice(&filtered);
  }

  fn scalar_upsample_edge<T: Pixel>(
    size: usize, edge: &mut [T], bit_depth: usize,
  ) {
    let mut dup = vec![T::cast_from(0); size + 3];
    dup[0] = edge[0];
    dup[1..=size + 1].copy_from_slice(&edge[0..=size]);
    dup[size + 2] = edge[size];
    edge[0] = dup[0];
    let max = (1i32 << bit_depth) - 1;
    for i in 0..size {
      let mut s = -dup[i].to_i32().unwrap()
        + 9 * dup[i + 1].to_i32().unwrap()
        + 9 * dup[i + 2].to_i32().unwrap()
        - dup[i + 3].to_i32().unwrap();
      s = ((s + 8) / 16).clamp(0, max);
      edge[2 * i + 1] = T::cast_from(s);
      edge[2 * i + 2] = dup[i + 2];
    }
  }

  #[test]
  fn edge_filters_match_scalar() {
    let sizes = [2usize, 3, 4, 7, 8, 15, 16, 31, 32, 64, 65];
    for &size in &sizes {
      for strength in 1..=3u8 {
        for &bd in &[8usize, 10, 12] {
          let mut e8 = vec![0u8; size];
          fill(&mut e8, 8);
          let mut r8 = e8.clone();
          assert!(filter_edge(size, strength, &mut e8));
          scalar_filter_edge(size, strength, &mut r8);
          assert_eq!(e8, r8, "filter_edge u8 size={} s={}", size, strength);

          let mut e16 = vec![0u16; size];
          fill(&mut e16, bd);
          let mut r16 = e16.clone();
          assert!(filter_edge(size, strength, &mut e16));
          scalar_filter_edge(size, strength, &mut r16);
          assert_eq!(
            e16, r16,
            "filter_edge u16 size={} s={} bd={}",
            size, strength, bd
          );
        }
      }
    }
    for &size in &[1usize, 2, 3, 4, 7, 8, 15, 16, 31, 32, 64] {
      for &bd in &[8usize, 10, 12] {
        let len = 2 * size + 1;
        let mut e8 = vec![0u8; len];
        fill(&mut e8, 8);
        let mut r8 = e8.clone();
        assert!(upsample_edge(size, &mut e8, 8));
        scalar_upsample_edge(size, &mut r8, 8);
        assert_eq!(e8, r8, "upsample_edge u8 size={}", size);

        let mut e16 = vec![0u16; len];
        fill(&mut e16, bd);
        let mut r16 = e16.clone();
        assert!(upsample_edge(size, &mut e16, bd));
        scalar_upsample_edge(size, &mut r16, bd);
        assert_eq!(e16, r16, "upsample_edge u16 size={} bd={}", size, bd);
      }
    }
  }

  fn check_cfl_inner<T: Pixel>(bd: usize) {
    let mut rng = rng();
    for &(width, height) in
      &[(4usize, 4usize), (8, 8), (4, 8), (8, 16), (16, 16)]
    {
      let area = width * height;
      for alpha in [-16i16, -7, 1, 7, 16] {
        let ac_limit = if bd == 8 { 2040i16 } else { 8184i16 };
        let ac: Vec<i16> =
          (0..area).map(|_| rng.random_range(-ac_limit..=ac_limit)).collect();
        let base = rng.random_range(0..(1u16 << bd));
        let mut wasm_dst =
          Plane::from_slice(&vec![T::cast_from(base); area], width);
        let mut ref_dst = wasm_dst.clone();
        assert!(pred_cfl_inner(
          &mut wasm_dst.as_region_mut(),
          &ac,
          alpha,
          width,
          height,
          bd,
        ));
        {
          let mut region = ref_dst.as_region_mut();
          scalar_cfl_apply(&mut region, &ac, alpha, width, height, bd);
        }
        assert_eq!(
          wasm_dst.data_origin(),
          ref_dst.data_origin(),
          "cfl_inner {}x{} bd={} alpha={}",
          width,
          height,
          bd,
          alpha
        );
      }
      // alpha == 0 leaves the output unchanged.
      let mut wasm_dst =
        Plane::from_slice(&vec![T::cast_from(77); area], width);
      assert!(pred_cfl_inner(
        &mut wasm_dst.as_region_mut(),
        &vec![0; area],
        0,
        width,
        height,
        bd,
      ));
      assert!(wasm_dst.data_origin().iter().all(|&v| v == T::cast_from(77)));
    }
  }

  #[test]
  fn cfl_inner_matches_scalar() {
    check_cfl_inner::<u8>(8);
    check_cfl_inner::<u16>(10);
    check_cfl_inner::<u16>(12);
  }

  fn scalar_cfl_ac<T: Pixel>(
    luma: &PlaneRegion<'_, T>, width: usize, height: usize, w_pad: usize,
    h_pad: usize,
  ) -> Vec<i16> {
    let max_luma_w = width - w_pad * 4;
    let max_luma_h = height - h_pad * 4;
    let max_luma_x = max_luma_w.max(8) - 1;
    let max_luma_y = max_luma_h.max(8) - 1;
    let mut sum = 0i32;
    let mut ac = Vec::with_capacity(width * height);
    for sub_y in 0..height {
      for sub_x in 0..width {
        let y = sub_y.min(max_luma_y);
        let x = sub_x.min(max_luma_x);
        let sample = i16::cast_from(luma[y][x]) << 3;
        ac.push(sample);
        sum += sample as i32;
      }
    }
    let shift = width.trailing_zeros() + height.trailing_zeros();
    let average = ((sum + (1 << (shift - 1))) >> shift) as i16;
    for v in ac.iter_mut() {
      *v -= average;
    }
    ac
  }

  fn check_cfl_ac<T: Pixel>(bd: usize) {
    let mut rng = rng();
    for &(width, height) in
      &[(8usize, 8usize), (16, 16), (8, 16), (16, 8), (32, 32)]
    {
      for &(w_pad, h_pad) in &[(0usize, 0usize), (1, 0), (0, 1), (1, 1)] {
        let mut luma =
          Plane::from_slice(&vec![T::cast_from(0); width * height], width);
        {
          let mut region = luma.as_region_mut();
          for y in 0..height {
            for x in 0..width {
              region[y][x] = T::cast_from(rng.random_range(0..(1u16 << bd)));
            }
          }
        }
        let luma_region = luma.as_region();
        let expected =
          scalar_cfl_ac(&luma_region, width, height, w_pad, h_pad);
        let mut ac = vec![MaybeUninit::<i16>::new(0); width * height];
        let ok =
          pred_cfl_ac(&mut ac, &luma_region, width, height, w_pad, h_pad);
        assert!(ok);
        // SAFETY: pred_cfl_ac returned true, initializing all entries.
        let ac = unsafe { slice_assume_init_mut(&mut ac) };
        assert_eq!(
          ac,
          &expected[..],
          "cfl_ac {}x{} pad={},{} bd={}",
          width,
          height,
          w_pad,
          h_pad,
          bd
        );
      }
    }
  }

  #[test]
  fn cfl_ac_matches_scalar() {
    check_cfl_ac::<u8>(8);
    check_cfl_ac::<u16>(10);
    check_cfl_ac::<u16>(12);
  }
  fn scalar_lt90<T: Pixel>(
    output: &mut PlaneRegionMut<'_, T>, above: &[T], offset_above: usize,
    dx: usize, width: usize, height: usize, bit_depth: usize,
  ) {
    let sample_max = (1i32 << bit_depth) - 1;
    let max_base_x = height + width - 1;
    for i in 0..height {
      for j in 0..width {
        let idx = (i + 1) * dx;
        let shift = ((idx >> 1) & 31) as i32;
        let base = (idx >> 6) + j;
        let v = (if base < max_base_x {
          let a: i32 = above[base + offset_above].into();
          let b: i32 = above[base + 1 + offset_above].into();
          round_shift(a * (32 - shift) + b * shift, 5)
        } else {
          above[max_base_x + offset_above].into()
        })
        .clamp(0, sample_max);
        output[i][j] = T::cast_from(v);
      }
    }
  }

  fn scalar_mid90<T: Pixel>(
    output: &mut PlaneRegionMut<'_, T>, above: &[T], left: &[T], top_left: T,
    offset_above: usize, offset_left: usize, dx: usize, dy: usize,
    enable_edge_filter: bool, width: usize, height: usize, bit_depth: usize,
  ) {
    let sample_max = (1i32 << bit_depth) - 1;
    for i in 0..height {
      for j in 0..width {
        let idx = (j << 6) as isize - ((i + 1) * dx) as isize;
        let base = idx >> 6;
        let v = if base >= -1 {
          let shift = ((idx >> 1) & 31) as i32;
          let a: i32 = if !enable_edge_filter && base < 0 {
            top_left.into()
          } else {
            above[(base + offset_above as isize) as usize].into()
          };
          let b: i32 =
            above[(base + 1 + offset_above as isize) as usize].into();
          round_shift(a * (32 - shift) + b * shift, 5)
        } else {
          let idx = (i << 6) as isize - ((j + 1) * dy) as isize;
          let base = idx >> 6;
          let shift = ((idx >> 1) & 31) as i32;
          let l = left.len() - 1;
          let a: i32 = if !enable_edge_filter && base < 0 {
            top_left.into()
          } else if base + offset_left as isize == -2 {
            left[0].into()
          } else {
            left[l - (base + offset_left as isize) as usize].into()
          };
          let b: i32 = if base + offset_left as isize == -2 {
            left[1].into()
          } else {
            left[l - (base + offset_left as isize + 1) as usize].into()
          };
          round_shift(a * (32 - shift) + b * shift, 5)
        }
        .clamp(0, sample_max);
        output[i][j] = T::cast_from(v);
      }
    }
  }

  fn scalar_gt180<T: Pixel>(
    output: &mut PlaneRegionMut<'_, T>, left: &[T], offset_left: usize,
    dy: usize, width: usize, height: usize, bit_depth: usize,
  ) {
    let sample_max = (1i32 << bit_depth) - 1;
    for i in 0..height {
      for j in 0..width {
        let idx = (j + 1) * dy;
        let base = (idx >> 6) + i;
        let shift = ((idx >> 1) & 31) as i32;
        let l = left.len() - 1;
        let a: i32 = left[l.saturating_sub(base + offset_left)].into();
        let b: i32 = left[l.saturating_sub(base + offset_left + 1)].into();
        let v =
          round_shift(a * (32 - shift) + b * shift, 5).clamp(0, sample_max);
        output[i][j] = T::cast_from(v);
      }
    }
  }

  fn check_directional<T: Pixel>(bd: usize) {
    let mut rng = rng();
    let sizes = [TX_4X4, TX_8X8, TX_4X8, TX_8X4, TX_16X16];
    for &tx_size in &sizes {
      let width = tx_size.width();
      let height = tx_size.height();
      let area = tx_size.area();
      let edge_len = width + height + 512;
      let mut above = vec![T::cast_from(0); edge_len];
      let mut left = vec![T::cast_from(0); edge_len];
      fill(&mut above, bd);
      fill(&mut left, bd);
      let top_left = T::cast_from(rng.random_range(0..(1u16 << bd)));

      for p_angle in [104usize, 113, 122, 126, 135, 144, 148, 157, 166] {
        let dx = dr_intra_derivative(180 - p_angle);
        let dy = dr_intra_derivative(p_angle - 90);
        for &enable in &[false, true] {
          let (off_a, off_l) = if enable { (1, 1) } else { (0, 0) };
          let mut wasm_dst =
            Plane::from_slice(&vec![T::cast_from(0); area], width);
          let mut ref_dst = wasm_dst.clone();
          assert!(pred_directional_mid90(
            &mut wasm_dst.as_region_mut(),
            &above,
            &left,
            top_left,
            off_a,
            off_l,
            dx,
            dy,
            enable,
            width,
            height,
            bd,
          ));
          {
            let mut region = ref_dst.as_region_mut();
            scalar_mid90(
              &mut region,
              &above,
              &left,
              top_left,
              off_a,
              off_l,
              dx,
              dy,
              enable,
              width,
              height,
              bd,
            );
          }
          assert_eq!(
            wasm_dst.data_origin(),
            ref_dst.data_origin(),
            "mid90 {:?} p={} enable={} bd={}",
            tx_size,
            p_angle,
            enable,
            bd
          );
        }
      }

      for p_angle in [3usize, 6, 17, 36, 45, 64, 87] {
        let dx = dr_intra_derivative(p_angle);
        for &off_a in &[0usize, 1] {
          let mut wasm_dst =
            Plane::from_slice(&vec![T::cast_from(0); area], width);
          let mut ref_dst = wasm_dst.clone();
          assert!(pred_directional_lt90(
            &mut wasm_dst.as_region_mut(),
            &above,
            off_a,
            dx,
            width,
            height,
            bd,
          ));
          {
            let mut region = ref_dst.as_region_mut();
            scalar_lt90(&mut region, &above, off_a, dx, width, height, bd);
          }
          assert_eq!(
            wasm_dst.data_origin(),
            ref_dst.data_origin(),
            "lt90 {:?} p={} off={} bd={}",
            tx_size,
            p_angle,
            off_a,
            bd
          );
        }
      }

      for p_angle in [194usize, 200, 203, 206, 212] {
        let dy = dr_intra_derivative(270 - p_angle);
        for &off_l in &[0usize, 1] {
          let mut wasm_dst =
            Plane::from_slice(&vec![T::cast_from(0); area], width);
          let mut ref_dst = wasm_dst.clone();
          if !pred_directional_gt180(
            &mut wasm_dst.as_region_mut(),
            &left,
            off_l,
            dy,
            width,
            height,
            bd,
          ) {
            assert!(T::type_enum() == PixelType::U16 && bd > 10);
            continue;
          }
          {
            let mut region = ref_dst.as_region_mut();
            scalar_gt180(&mut region, &left, off_l, dy, width, height, bd);
          }
          assert_eq!(
            wasm_dst.data_origin(),
            ref_dst.data_origin(),
            "gt180 {:?} p={} off={} bd={}",
            tx_size,
            p_angle,
            off_l,
            bd
          );
        }
      }
    }
  }

  #[test]
  fn directional_matches_scalar() {
    check_directional::<u8>(8);
    check_directional::<u16>(10);
    check_directional::<u16>(12);
  }
}
