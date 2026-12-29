// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! SIMD128 implementation of the 2D inverse transform for wasm32.

use core::arch::wasm32::*;
use core::cmp;
use core::mem::MaybeUninit;
use core::ptr;

use crate::cpu_features::CpuFeatureLevel;
use crate::tiling::PlaneRegionMut;
use crate::transform::consts::*;
use crate::transform::inverse::rust::INV_INTERMEDIATE_SHIFTS;
use crate::transform::{get_1d_tx_types, valid_av1_transform, TxSize, TxType};
use crate::Pixel;
use crate::PixelType;

use super::inverse_tx::*;
use super::inverse_tx8::*;

type VFn = fn(&[V], &mut [V], usize);

#[inline(always)]
fn init_temp<T: Copy>(
  storage: &mut MaybeUninit<[T; 64]>, len: usize, value: T,
) -> &mut [T] {
  assert!(len <= 64);
  let ptr = storage.as_mut_ptr() as *mut T;
  for i in 0..len {
    // SAFETY: i < len <= 64, inside the storage.
    unsafe {
      ptr.add(i).write(value);
    }
  }
  // SAFETY: all len elements were initialized above.
  unsafe { core::slice::from_raw_parts_mut(ptr, len) }
}

fn v_unimplemented(_: &[V], _: &mut [V], _: usize) {
  unreachable!("unsupported transform combination")
}

static V_TXFM_FNS: [[VFn; 5]; 5] = [
  [v_idct4, v_idct8, v_idct16, v_idct32, v_idct64],
  [v_iadst4, v_iadst8, v_iadst16, v_unimplemented, v_unimplemented],
  [
    v_iflipadst4,
    v_iflipadst8,
    v_iflipadst16,
    v_unimplemented,
    v_unimplemented,
  ],
  [v_iidentity4, v_iidentity8, v_iidentity16, v_iidentity32, v_unimplemented],
  [
    v_iwht4,
    v_unimplemented,
    v_unimplemented,
    v_unimplemented,
    v_unimplemented,
  ],
];

#[inline(always)]
/// # Safety
/// `p` must be valid for a 16-byte unaligned read.
unsafe fn load_v(p: *const i32) -> V {
  V(ptr::read_unaligned(p as *const v128))
}

/// Transpose a 4x4 block of lanes and store it row-major into `dst`.
#[inline(always)]
unsafe fn store_transposed4(out: &[V], dst: *mut i32, stride: usize) {
  let a = out[0].0;
  let b = out[1].0;
  let c = out[2].0;
  let d = out[3].0;
  let t0 = i32x4_shuffle::<0, 4, 1, 5>(a, b);
  let t1 = i32x4_shuffle::<2, 6, 3, 7>(a, b);
  let t2 = i32x4_shuffle::<0, 4, 1, 5>(c, d);
  let t3 = i32x4_shuffle::<2, 6, 3, 7>(c, d);
  let r0 = i32x4_shuffle::<0, 1, 4, 5>(t0, t2);
  let r1 = i32x4_shuffle::<2, 3, 6, 7>(t0, t2);
  let r2 = i32x4_shuffle::<0, 1, 4, 5>(t1, t3);
  let r3 = i32x4_shuffle::<2, 3, 6, 7>(t1, t3);
  ptr::write_unaligned(dst as *mut v128, r0);
  ptr::write_unaligned(dst.add(stride) as *mut v128, r1);
  ptr::write_unaligned(dst.add(2 * stride) as *mut v128, r2);
  ptr::write_unaligned(dst.add(3 * stride) as *mut v128, r3);
}

#[inline(always)]
/// # Safety
/// `p` must be valid for 4 coefficients of type `C`.
unsafe fn load_coeff4<C>(p: *const C) -> V {
  if core::mem::size_of::<C>() == 2 {
    // SAFETY: C is i16 in this case, as per the Pixel implementations.
    let raw = ptr::read_unaligned(p as *const u64);
    V(i32x4_extend_low_i16x8(i64x2_splat(raw as i64)))
  } else {
    // SAFETY: C is i32 in this case, as per the Pixel implementations.
    V(ptr::read_unaligned(p as *const v128))
  }
}

type VFn8 = fn(&[V8], &mut [V8]);

static V8_TXFM_FNS: [VFn8; 5] =
  [v8_idct4, v8_idct8, v8_idct16, v8_idct32, v8_idct64];

/// Exact `(v + (1 << bit - 1)) >> bit` for i16 lanes, avoiding i16 overflow.
#[inline(always)]
fn round_shift16(v: v128, bit: u32) -> v128 {
  match bit {
    0 => v,
    1 => i16x8_add(i16x8_shr(v, 1), v128_and(v, i16x8_splat(1))),
    2 => i16x8_add(i16x8_shr(v, 2), v128_and(i16x8_shr(v, 1), i16x8_splat(1))),
    _ => unreachable!("intermediate shift exceeds 2"),
  }
}

#[inline(always)]
fn round_shift16_4(v: v128) -> v128 {
  i16x8_add(i16x8_shr(v, 4), v128_and(i16x8_shr(v, 3), i16x8_splat(1)))
}

/// `round_shift(INV_SQRT2 * v, 12)` on 8 i16 lanes.
#[inline(always)]
fn scale_sqrt2_v8(v: v128) -> V8 {
  let w = i32x4_splat(INV_SQRT2);
  let rnd = i32x4_splat(1 << (SQRT2_BITS - 1));
  let lo = i32x4_shr(
    i32x4_add(i32x4_mul(i32x4_extend_low_i16x8(v), w), rnd),
    SQRT2_BITS as u32,
  );
  let hi = i32x4_shr(
    i32x4_add(i32x4_mul(i32x4_extend_high_i16x8(v), w), rnd),
    SQRT2_BITS as u32,
  );
  V8(i16x8_narrow_i32x4(lo, hi))
}

#[inline(always)]
fn transpose8x8_i16(v: &[v128; 8]) -> [v128; 8] {
  let a0 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(v[0], v[1]);
  let a1 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(v[0], v[1]);
  let a2 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(v[2], v[3]);
  let a3 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(v[2], v[3]);
  let a4 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(v[4], v[5]);
  let a5 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(v[4], v[5]);
  let a6 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(v[6], v[7]);
  let a7 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(v[6], v[7]);
  let b0 = i16x8_shuffle::<0, 1, 8, 9, 2, 3, 10, 11>(a0, a2);
  let b1 = i16x8_shuffle::<0, 1, 8, 9, 2, 3, 10, 11>(a1, a3);
  let b2 = i16x8_shuffle::<4, 5, 12, 13, 6, 7, 14, 15>(a0, a2);
  let b3 = i16x8_shuffle::<4, 5, 12, 13, 6, 7, 14, 15>(a1, a3);
  let b4 = i16x8_shuffle::<0, 1, 8, 9, 2, 3, 10, 11>(a4, a6);
  let b5 = i16x8_shuffle::<0, 1, 8, 9, 2, 3, 10, 11>(a5, a7);
  let b6 = i16x8_shuffle::<4, 5, 12, 13, 6, 7, 14, 15>(a4, a6);
  let b7 = i16x8_shuffle::<4, 5, 12, 13, 6, 7, 14, 15>(a5, a7);
  [
    i16x8_shuffle::<0, 1, 2, 3, 8, 9, 10, 11>(b0, b4),
    i16x8_shuffle::<4, 5, 6, 7, 12, 13, 14, 15>(b0, b4),
    i16x8_shuffle::<0, 1, 2, 3, 8, 9, 10, 11>(b2, b6),
    i16x8_shuffle::<4, 5, 6, 7, 12, 13, 14, 15>(b2, b6),
    i16x8_shuffle::<0, 1, 2, 3, 8, 9, 10, 11>(b1, b5),
    i16x8_shuffle::<4, 5, 6, 7, 12, 13, 14, 15>(b1, b5),
    i16x8_shuffle::<0, 1, 2, 3, 8, 9, 10, 11>(b3, b7),
    i16x8_shuffle::<4, 5, 6, 7, 12, 13, 14, 15>(b3, b7),
  ]
}

/// 8-lane (i16) fast path for 8-bit `DCT_DCT` 2D inverse transforms.
///
/// # Safety
/// - `T` must be `u8`, `width` and `height` must be multiples of 8 in
///   `8..=64`, and `input` must hold at least `min(32,width)*min(32,height)`
///   coefficients.
#[inline(always)]
unsafe fn transform_2d_add_dct8<T: Pixel>(
  input: &[T::Coeff], output: &mut PlaneRegionMut<'_, T>, width: usize,
  height: usize, scale_row: bool, inter_shift: usize, wlog2: usize,
  hlog2: usize,
) {
  let min_w = width.min(32);
  let min_h = height.min(32);
  let in_ptr = input.as_ptr() as *const i16;
  let row_fn = V8_TXFM_FNS[wlog2 - 2];
  let col_fn = V8_TXFM_FNS[hlog2 - 2];

  let mut storage = MaybeUninit::<[i16; 64 * 64]>::uninit();
  let base = storage.as_mut_ptr() as *mut i16;
  if height > min_h {
    ptr::write_bytes(base.add(min_h * width), 0, (height - min_h) * width);
  }

  let mut temp_in_storage = MaybeUninit::<[V8; 64]>::uninit();
  let mut temp_out_storage = MaybeUninit::<[V8; 64]>::uninit();
  let temp_in_ptr = temp_in_storage.as_mut_ptr() as *mut V8;
  let zero = V8(i16x8_splat(0));
  let temp_out = init_temp(&mut temp_out_storage, width.max(height), zero);
  for i in min_w..width {
    temp_in_ptr.add(i).write(zero);
  }

  // Row pass: transform 8 rows at a time.
  for r in (0..min_h).step_by(8) {
    if scale_row {
      for c in 0..min_w {
        let raw =
          ptr::read_unaligned(in_ptr.add(r + c * min_h) as *const v128);
        temp_in_ptr.add(c).write(scale_sqrt2_v8(raw));
      }
    } else {
      for c in 0..min_w {
        let raw =
          ptr::read_unaligned(in_ptr.add(r + c * min_h) as *const v128);
        temp_in_ptr.add(c).write(V8(raw));
      }
    }
    let temp_in = core::slice::from_raw_parts(temp_in_ptr as *const V8, width);
    row_fn(temp_in, &mut temp_out[..width]);

    for j in (0..width).step_by(8) {
      let v = [
        temp_out[j].0,
        temp_out[j + 1].0,
        temp_out[j + 2].0,
        temp_out[j + 3].0,
        temp_out[j + 4].0,
        temp_out[j + 5].0,
        temp_out[j + 6].0,
        temp_out[j + 7].0,
      ];
      let t = transpose8x8_i16(&v);
      for k in 0..8 {
        ptr::write_unaligned(base.add((r + k) * width + j) as *mut v128, t[k]);
      }
    }
  }

  let out_ptr = output.data_ptr_mut() as *mut u8;
  let stride = output.plane_cfg.stride;
  let bit = inter_shift as u32;

  // Column pass, adding the result directly to the output plane.
  for c in (0..width).step_by(8) {
    for y in 0..height {
      let raw = ptr::read_unaligned(base.add(y * width + c) as *const v128);
      temp_in_ptr.add(y).write(V8(round_shift16(raw, bit)));
    }
    let temp_in =
      core::slice::from_raw_parts(temp_in_ptr as *const V8, height);
    col_fn(temp_in, &mut temp_out[..height]);
    for y in 0..height {
      let r = round_shift16_4(temp_out[y].0);
      let dst = out_ptr.add(y * stride + c);
      let pix = u16x8_extend_low_u8x16(v128_load64_zero(dst as *const u64));
      let sum = i16x8_add(r, pix);
      let n = u8x16_narrow_i16x8(sum, sum);
      v128_store64_lane::<0>(n, dst as *mut u64);
    }
  }
}

#[inline(always)]
pub(crate) fn transform_2d_add<T: Pixel>(
  input: &[T::Coeff], output: &mut PlaneRegionMut<'_, T>, tx_size: TxSize,
  tx_type: TxType, bd: usize,
) {
  assert!(valid_av1_transform(tx_size, tx_type));
  let width: usize = tx_size.width();
  let height: usize = tx_size.height();
  assert!(output.rect().width >= width);
  assert!(output.rect().height >= height);
  let min_w = width.min(32);
  let min_h = height.min(32);

  // Only use at most 32 columns and 32 rows of input coefficients.
  let input = &input[..min_w * min_h];

  let rect_type = tx_size.rect_ratio_log2();
  let lossless = tx_type == TxType::WHT_WHT;
  let scale_row = rect_type.abs() == 1;

  let row_range = bd + 8;
  let col_range = cmp::max(bd + 6, 16);
  let inter_shift = INV_INTERMEDIATE_SHIFTS[tx_size as usize];

  let tx_types_1d = get_1d_tx_types(tx_type);

  if matches!(T::type_enum(), PixelType::U8)
    && bd == 8
    && tx_types_1d.0 as usize == 0
    && tx_types_1d.1 as usize == 0
    && width >= 8
    && height >= 8
  {
    // SAFETY: u8 pixels use i16 coefficients, dimensions are valid for the
    // 8-lane DCT kernels and the input has min(width,32)*min(height,32)
    // coefficients.
    unsafe {
      transform_2d_add_dct8(
        input,
        output,
        width,
        height,
        scale_row,
        inter_shift,
        tx_size.width_log2(),
        tx_size.height_log2(),
      );
    }
    return;
  }

  let row_fn = V_TXFM_FNS[tx_types_1d.1 as usize][tx_size.width_log2() - 2];
  let col_fn = V_TXFM_FNS[tx_types_1d.0 as usize][tx_size.height_log2() - 2];

  // Stack-allocated scratch buffer, avoids the heap allocation performed by
  // the scalar implementation. Row pass fills rows 0..min_h entirely; only
  // the remaining rows (for 64-high transforms) need to be zeroed.
  let mut storage = MaybeUninit::<[i32; 64 * 64]>::uninit();
  let base = storage.as_mut_ptr() as *mut i32;
  // SAFETY: width * height <= 64 * 64.
  unsafe {
    if height > min_h {
      ptr::write_bytes(base.add(min_h * width), 0, (height - min_h) * width);
    }
  }

  let in_ptr = input.as_ptr();
  let mut temp_in_storage = MaybeUninit::<[V; 64]>::uninit();
  let mut temp_out_storage = MaybeUninit::<[V; 64]>::uninit();
  let temp_in_ptr = temp_in_storage.as_mut_ptr() as *mut V;
  let temp_out =
    init_temp(&mut temp_out_storage, width.max(height), V::zero());
  // SAFETY: only the padded tail of the row-pass input (beyond 32 columns)
  // needs to be zero: all other entries are written before being read.
  unsafe {
    for i in min_w..width {
      temp_in_ptr.add(i).write(V::zero());
    }
  }

  // For 8-bit pixels, the coefficient type is i16, so when row_range is 16
  // bits the input clamp is an identity (the scaling paths below also stay
  // within 16 bits). Likewise, the column-pass clamp is a no-op whenever the
  // row output range already fits in the column range.
  let skip_row_clamp =
    matches!(T::type_enum(), PixelType::U8) && row_range == 16;
  // Only the DCT row kernels clamp their outputs to the row range; some
  // other 1D kernels (ADST, identity, WHT) can emit wider intermediates, so
  // their column-pass input still needs the explicit clamp.
  let skip_col_clamp = col_range >= row_range && (tx_types_1d.1 as usize == 0);

  // Perform the inverse transform on every row, four rows at a time.
  // SAFETY: r + 3 < min_h and c < min_w, so the 4 coefficients loaded at
  // r + c * min_h are within the input slice. The temp slices have `width`
  // initialized entries.
  unsafe {
    for r in (0..min_h).step_by(4) {
      if scale_row {
        for c in 0..min_w {
          let v = load_coeff4(in_ptr.add(r + c * min_h));
          let val = round_shift(INV_SQRT2 * v, SQRT2_BITS);
          temp_in_ptr.add(c).write(if skip_row_clamp {
            val
          } else {
            clamp_value(val, row_range)
          });
        }
      } else if lossless {
        for c in 0..min_w {
          let v = load_coeff4(in_ptr.add(r + c * min_h));
          let val = V(i32x4_shr(v.0, 2));
          temp_in_ptr.add(c).write(if skip_row_clamp {
            val
          } else {
            clamp_value(val, row_range)
          });
        }
      } else {
        for c in 0..min_w {
          let v = load_coeff4(in_ptr.add(r + c * min_h));
          temp_in_ptr.add(c).write(if skip_row_clamp {
            v
          } else {
            clamp_value(v, row_range)
          });
        }
      }
      let temp_in =
        core::slice::from_raw_parts(temp_in_ptr as *const V, width);
      row_fn(temp_in, &mut temp_out[..width], row_range);
      for j in (0..width).step_by(4) {
        store_transposed4(&temp_out[j..j + 4], base.add(r * width + j), width);
      }
    }

    let out_ptr = output.data_ptr_mut();
    let stride = output.plane_cfg.stride;
    let zero = i32x4_splat(0);
    let max_v = i32x4_splat((1i32 << bd) - 1);

    // Perform the inverse transform on every column, four columns at a time,
    // adding the result directly to the output plane.
    for c in (0..width).step_by(4) {
      for y in 0..height {
        let raw = load_v(base.add(y * width + c));
        let val = round_shift(raw, inter_shift);
        temp_in_ptr.add(y).write(if skip_col_clamp {
          val
        } else {
          clamp_value(val, col_range)
        });
      }
      let temp_in =
        core::slice::from_raw_parts(temp_in_ptr as *const V, height);
      col_fn(temp_in, &mut temp_out[..height], col_range);
      for y in 0..height {
        let raw = temp_out[y];
        let r = if lossless { raw.0 } else { round_shift(raw, 4).0 };
        let dst = out_ptr.add(y * stride + c);
        match T::type_enum() {
          PixelType::U8 => {
            let pix_raw = ptr::read_unaligned(dst as *const u32);
            let pix16 = u16x8_extend_low_u8x16(i64x2_splat(pix_raw as i64));
            let pix = u32x4_extend_low_u16x8(pix16);
            let s = i32x4_min(i32x4_max(i32x4_add(pix, r), zero), max_v);
            let n16 = i16x8_narrow_i32x4(s, s);
            let n8 = u8x16_narrow_i16x8(n16, n16);
            v128_store32_lane::<0>(n8, dst as *mut u32);
          }
          PixelType::U16 => {
            let pix_raw = ptr::read_unaligned(dst as *const u64);
            let pix = u32x4_extend_low_u16x8(i64x2_splat(pix_raw as i64));
            let s = i32x4_min(i32x4_max(i32x4_add(pix, r), zero), max_v);
            let n16 = i16x8_narrow_i32x4(s, s);
            v128_store64_lane::<0>(n16, dst as *mut u64);
          }
        }
      }
    }
  }
}

pub fn inverse_transform_add<T: Pixel>(
  input: &[T::Coeff], output: &mut PlaneRegionMut<'_, T>, _eob: u16,
  tx_size: TxSize, tx_type: TxType, bd: usize, _cpu: CpuFeatureLevel,
) {
  transform_2d_add(input, output, tx_size, tx_type, bd);
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::context::av1_get_coded_tx_size;
  use crate::frame::{AsRegion, Plane};
  use crate::scan_order::av1_scan_orders;
  use crate::transform::forward::rust::forward_transform;
  use crate::transform::inverse::rust;
  use crate::transform::TxSize::*;
  use crate::transform::*;
  use crate::util::{
    slice_assume_init_mut, Aligned, CastFromPrimitive, Coefficient,
  };
  use rand::{rng, RngExt};

  fn pick_eob<T: Coefficient>(
    coeffs: &mut [T], tx_size: TxSize, tx_type: TxType, sub_h: usize,
  ) -> u16 {
    let coeff_h = av1_get_coded_tx_size(tx_size).height();
    let sub_high: usize = if sub_h > 0 { sub_h * 8 - 1 } else { 0 };
    let sub_low: usize = if sub_h > 1 { sub_high - 8 } else { 0 };
    let mut eob = 0u16;
    let mut exit = 0;
    let scan = av1_scan_orders[tx_size as usize][tx_type as usize & 15].scan;
    for (i, &pos) in scan.iter().enumerate() {
      exit = i as u16;
      let rc = pos as usize;
      let rcx = rc % coeff_h;
      let rcy = rc / coeff_h;
      if rcx > sub_high || rcy > sub_high {
        break;
      } else if eob == 0 && (rcx > sub_low || rcy > sub_low) {
        eob = i as u16;
      }
    }
    if eob != 0 {
      eob += rng().random_range(0..(exit - eob).min(1));
    }
    for &pos in scan.iter().skip(usize::from(eob)) {
      coeffs[pos as usize] = T::cast_from(0);
    }
    eob + 1
  }

  fn check_transform<T: Pixel>(tx_size: TxSize, tx_type: TxType, bd: usize) {
    let mut rng = rng();
    let sub_h_iterations: usize = match tx_size.height().max(tx_size.width()) {
      4 => 2,
      8 => 2,
      16 => 3,
      32 | 64 => 4,
      _ => unreachable!(),
    };
    for sub_h in 0..sub_h_iterations {
      let mut src_storage = [T::zero(); 64 * 64];
      let src = &mut src_storage[..tx_size.area()];
      let mut dst = Plane::from_slice(
        &[T::zero(); 64 * 64][..tx_size.area()],
        tx_size.width(),
      );
      let mut res = Aligned::<[MaybeUninit<i16>; 64 * 64]>::uninit_array();
      let res = &mut res.data[..tx_size.area()];
      let mut freq =
        Aligned::<[MaybeUninit<T::Coeff>; 64 * 64]>::uninit_array();
      let freq = &mut freq.data[..tx_size.area()];
      for ((r, s), d) in
        res.iter_mut().zip(src.iter_mut()).zip(dst.data.iter_mut())
      {
        let range = 1u16 << bd;
        *s = T::cast_from(rng.random_range(0..range));
        *d = T::cast_from(rng.random_range(0..range));
        r.write(i16::cast_from(*s) - i16::cast_from(*d));
      }
      // SAFETY: all entries were initialized in the loop above.
      let res = unsafe { slice_assume_init_mut(res) };
      forward_transform(
        res,
        freq,
        tx_size.width(),
        tx_size,
        tx_type,
        bd,
        CpuFeatureLevel::RUST,
      );
      // SAFETY: forward_transform initialized the output.
      let freq = unsafe { slice_assume_init_mut(freq) };

      let eob = pick_eob(freq, tx_size, tx_type, sub_h);
      let mut rust_dst = dst.clone();
      inverse_transform_add(
        freq,
        &mut dst.as_region_mut(),
        eob,
        tx_size,
        tx_type,
        bd,
        CpuFeatureLevel::RUST,
      );
      rust::inverse_transform_add(
        freq,
        &mut rust_dst.as_region_mut(),
        eob,
        tx_size,
        tx_type,
        bd,
        CpuFeatureLevel::RUST,
      );
      assert_eq!(
        rust_dst.data_origin(),
        dst.data_origin(),
        "inverse transform {:?} {:?} bd={}",
        tx_size,
        tx_type,
        bd
      );
    }
  }

  #[test]
  fn inverse_transform_matches_rust() {
    let tx_sizes = [
      TX_4X4, TX_8X8, TX_16X16, TX_32X32, TX_64X64, TX_4X8, TX_8X4, TX_8X16,
      TX_16X8, TX_16X32, TX_32X16, TX_32X64, TX_64X32, TX_4X16, TX_16X4,
      TX_8X32, TX_32X8, TX_16X64, TX_64X16,
    ];
    for &tx_size in &tx_sizes {
      for &tx_type in get_valid_txfm_types(tx_size) {
        check_transform::<u8>(tx_size, tx_type, 8);
        check_transform::<u16>(tx_size, tx_type, 10);
        check_transform::<u16>(tx_size, tx_type, 12);
      }
    }
  }
}
