// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Hand-written SIMD128 CDEF filtering for wasm32.

use core::arch::wasm32::*;
use core::ptr;

use crate::cdef::{rust, CDEF_HAVE_ALL, CDEF_VERY_LARGE};
use crate::cpu_features::CpuFeatureLevel;
use crate::frame::PlaneSlice;
use crate::tiling::PlaneRegionMut;
use crate::util::*;

pub(crate) fn cdef_find_dir<T: Pixel>(
  img: &PlaneSlice<'_, T>, var: &mut u32, coeff_shift: usize,
  cpu: CpuFeatureLevel,
) -> i32 {
  rust::cdef_find_dir(img, var, coeff_shift, cpu)
}

#[inline(always)]
/// # Safety
/// `p` must point to 4 readable pixels of type `T`.
unsafe fn load4<const IS_U8: bool>(p: *const u8) -> v128 {
  if IS_U8 {
    let raw = ptr::read_unaligned(p as *const u32);
    let v = i32x4_splat(raw as i32);
    i32x4_extend_low_i16x8(u16x8_extend_low_u8x16(v))
  } else {
    let raw = ptr::read_unaligned(p as *const u64);
    let v = i64x2_splat(raw as i64);
    u32x4_extend_low_u16x8(v)
  }
}

#[inline(always)]
/// # Safety
/// `p` must be writable for 4 pixels of type `T`.
unsafe fn store4<const OUT_U8: bool>(p: *mut u8, v: v128) {
  let v16 = i16x8_narrow_i32x4(v, v);
  if OUT_U8 {
    let v8 = u8x16_narrow_i16x8(v16, v16);
    let raw = i64x2_extract_lane::<0>(v8) as u32;
    ptr::write_unaligned(p as *mut u32, raw);
  } else {
    let raw = i64x2_extract_lane::<0>(v16) as u64;
    ptr::write_unaligned(p as *mut u64, raw);
  }
}

#[inline(always)]
fn constrain_v(diff: v128, threshold_v: v128, shift: u32, zero: v128) -> v128 {
  let absd = i32x4_abs(diff);
  let mag = i32x4_sub(threshold_v, i32x4_shr(absd, shift));
  let mag = i32x4_max(mag, zero);
  let mag = i32x4_min(mag, absd);
  let neg = i32x4_shr(diff, 31);
  i32x4_sub(v128_xor(mag, neg), neg)
}

/// # Safety
/// `input` must provide the padded block described by the CDEF
/// directions, `dst` must cover the block and `istride` must describe
/// the input row stride.
unsafe fn filter_block_inner<
  T: Pixel,
  U: Pixel,
  const IS_U8: bool,
  const OUT_U8: bool,
>(
  dst: &mut PlaneRegionMut<'_, T>, input: *const U, istride: isize,
  pri_strength: i32, sec_strength: i32, dir: usize, damping: i32,
  bit_depth: usize, xdec: usize, ydec: usize,
) {
  let xsize = (8 >> xdec) as isize;
  let ysize = (8 >> ydec) as isize;
  let cdef_pri_taps = [[4, 2], [3, 3]];
  let cdef_sec_taps = [[2, 1], [2, 1]];
  let pri_taps =
    cdef_pri_taps[((pri_strength >> (bit_depth - 8)) & 1) as usize];
  let sec_taps =
    cdef_sec_taps[((pri_strength >> (bit_depth - 8)) & 1) as usize];
  let cdef_directions: [[isize; 2]; 8] = [
    [1 - istride, 2 - 2 * istride],
    [1, 2 - istride],
    [1, 2],
    [1, istride + 2],
    [istride + 1, 2 * istride + 2],
    [istride, 2 * istride + 1],
    [istride, 2 * istride],
    [istride, 2 * istride - 1],
  ];

  let pri_shift = if pri_strength != 0 {
    (damping - msb(pri_strength)).max(0) as u32
  } else {
    0
  };
  let sec_shift = if sec_strength != 0 {
    (damping - msb(sec_strength)).max(0) as u32
  } else {
    0
  };
  let pri_thr_v = i32x4_splat(pri_strength);
  let sec_thr_v = i32x4_splat(sec_strength);
  let zero = i32x4_splat(0);
  let one = i32x4_splat(1);
  let eight = i32x4_splat(8);
  let sentinel_v = i32x4_splat(CDEF_VERY_LARGE as i32);
  let min_i32_v = i32x4_splat(i32::MIN);

  let elem_size: isize = if IS_U8 { 1 } else { 2 };
  let input_b = input as *const u8;
  let dst_ptr = dst.data_ptr_mut() as *mut u8;
  let dst_stride = T::to_asm_stride(dst.plane_cfg.stride);
  let out_elem_size: isize = if OUT_U8 { 1 } else { 2 };

  for i in 0..ysize {
    for j in (0..xsize).step_by(4) {
      let base = input_b.offset((i * istride + j) * elem_size);
      let x = load4::<IS_U8>(base);
      let mut sum = zero;
      let mut maxv = x;
      let mut minv = x;

      for k in 0..2usize {
        let pri_tap = i32x4_splat(pri_taps[k]);
        let sec_tap = i32x4_splat(sec_taps[k]);
        let cdef_dirs = [
          cdef_directions[dir][k],
          cdef_directions[(dir + 2) & 7][k],
          cdef_directions[(dir + 6) & 7][k],
        ];

        for &sign in &[1isize, -1] {
          let p = load4::<IS_U8>(base.offset(sign * cdef_dirs[0] * elem_size));
          let c = constrain_v(i32x4_sub(p, x), pri_thr_v, pri_shift, zero);
          sum = i32x4_add(sum, i32x4_mul(c, pri_tap));
          if !IS_U8 {
            let mask = i32x4_ne(p, sentinel_v);
            maxv = i32x4_max(maxv, v128_bitselect(p, min_i32_v, mask));
          } else {
            maxv = i32x4_max(maxv, p);
          }
          minv = i32x4_min(minv, p);
        }

        for &d in &[cdef_dirs[1], cdef_dirs[2]] {
          for &sign in &[1isize, -1] {
            let p = load4::<IS_U8>(base.offset(sign * d * elem_size));
            let c = constrain_v(i32x4_sub(p, x), sec_thr_v, sec_shift, zero);
            sum = i32x4_add(sum, i32x4_mul(c, sec_tap));
            if !IS_U8 {
              let mask = i32x4_ne(p, sentinel_v);
              maxv = i32x4_max(maxv, v128_bitselect(p, min_i32_v, mask));
            } else {
              maxv = i32x4_max(maxv, p);
            }
            minv = i32x4_min(minv, p);
          }
        }
      }

      let sign = v128_and(i32x4_shr(sum, 31), one);
      let t = i32x4_shr(i32x4_sub(i32x4_add(sum, eight), sign), 4);
      let v = i32x4_add(x, t);
      let v = i32x4_max(v, minv);
      let v = i32x4_min(v, maxv);
      let dptr = dst_ptr.offset(i * dst_stride + j * out_elem_size);
      store4::<OUT_U8>(dptr, v);
    }
  }
}

#[inline(always)]
fn constrain_v16(diff: v128, threshold_v: v128, shift: u32) -> v128 {
  let absd = i16x8_abs(diff);
  let mag = u16x8_sub_sat(threshold_v, i16x8_shr(absd, shift));
  let mag = i16x8_min(mag, absd);
  let neg = i16x8_shr(diff, 15);
  i16x8_sub(v128_xor(mag, neg), neg)
}

#[inline(always)]
/// # Safety
/// `p` must point to `XSIZE` readable pixels of type `T`.
unsafe fn load_px8<const XSIZE: isize>(p: *const u8) -> v128 {
  if XSIZE == 8 {
    let raw = ptr::read_unaligned(p as *const u64);
    u16x8_extend_low_u8x16(i64x2_splat(raw as i64))
  } else {
    let raw = ptr::read_unaligned(p as *const u32);
    u16x8_extend_low_u8x16(i32x4_splat(raw as i32))
  }
}

#[inline(always)]
/// # Safety
/// `dst` must be writable for `XSIZE` pixels of type `T`.
unsafe fn store_px8<const XSIZE: isize>(dst: *mut u8, v: v128) {
  let v8 = u8x16_narrow_i16x8(v, v);
  if XSIZE == 8 {
    let raw = i64x2_extract_lane::<0>(v8) as u64;
    ptr::write_unaligned(dst as *mut u64, raw);
  } else {
    let raw = i32x4_extract_lane::<0>(v8) as u32;
    ptr::write_unaligned(dst as *mut u32, raw);
  }
}

#[inline(always)]
/// # Safety
/// `p` must point to `XSIZE` readable pixels of type `T`.
unsafe fn load_px8_u16<const XSIZE: isize>(p: *const u16) -> v128 {
  if XSIZE == 8 {
    ptr::read_unaligned(p as *const v128)
  } else if XSIZE == 4 {
    let raw = ptr::read_unaligned(p as *const u64);
    i64x2_splat(raw as i64)
  } else {
    let raw = ptr::read_unaligned(p as *const u32);
    i32x4_splat(raw as i32)
  }
}

#[inline(always)]
/// # Safety
/// `dst` must be writable for `XSIZE` pixels of type `T`.
unsafe fn store_px8_u16<const XSIZE: isize, const OUT_U8: bool>(
  dst: *mut u8, v: v128,
) {
  if OUT_U8 {
    let v8 = u8x16_narrow_i16x8(v, v);
    if XSIZE == 8 {
      let raw = i64x2_extract_lane::<0>(v8) as u64;
      ptr::write_unaligned(dst as *mut u64, raw);
    } else {
      let raw = i32x4_extract_lane::<0>(v8) as u32;
      ptr::write_unaligned(dst as *mut u32, raw);
    }
  } else if XSIZE == 8 {
    ptr::write_unaligned(dst as *mut v128, v);
  } else if XSIZE == 4 {
    let raw = i64x2_extract_lane::<0>(v) as u64;
    ptr::write_unaligned(dst as *mut u64, raw);
  } else {
    let raw = i32x4_extract_lane::<0>(v) as u32;
    ptr::write_unaligned(dst as *mut u32, raw);
  }
}

const CDEF_DIRECTIONS_BASE: [[isize; 2]; 8] =
  [[-1, 1], [0, 1], [0, 1], [0, 1], [1, 1], [1, 0], [1, 0], [1, 0]];
const CDEF_DIRECTIONS2_BASE: [[isize; 2]; 8] =
  [[-2, 2], [-1, 2], [0, 2], [1, 2], [2, 2], [2, 1], [2, 0], [2, -1]];

#[inline(always)]
fn make_dirs(dir: usize, istride: isize) -> [isize; 2] {
  let d = CDEF_DIRECTIONS_BASE[dir];
  let d2 = CDEF_DIRECTIONS2_BASE[dir];
  [d[0] * istride + d[1], d2[0] * istride + d2[1]]
}

#[inline]
/// # Safety
/// `input` and `dst_ptr` must describe valid padded blocks with the
/// given strides for the `XSIZE x YSIZE` block.
unsafe fn filter_block_u8_rows<const XSIZE: isize, const YSIZE: isize>(
  dst_ptr: *mut u8, dst_stride: isize, input: *const u8, istride: isize,
  pri_strength: i32, sec_strength: i32, dir: usize, damping: i32,
  bit_depth: usize,
) {
  let cdef_pri_taps = [[4, 2], [3, 3]];
  let cdef_sec_taps = [[2, 1], [2, 1]];
  let tap_idx = ((pri_strength >> (bit_depth - 8)) & 1) as usize;
  let pri_taps = cdef_pri_taps[tap_idx];
  let sec_taps = cdef_sec_taps[tap_idx];
  let pri_shift = if pri_strength != 0 {
    (damping - msb(pri_strength)).max(0) as u32
  } else {
    0
  };
  let sec_shift = if sec_strength != 0 {
    (damping - msb(sec_strength)).max(0) as u32
  } else {
    0
  };
  let pri_thr_v = i16x8_splat(pri_strength as i16);
  let sec_thr_v = i16x8_splat(sec_strength as i16);
  let pri_tap_v =
    [i16x8_splat(pri_taps[0] as i16), i16x8_splat(pri_taps[1] as i16)];
  let sec_tap_v =
    [i16x8_splat(sec_taps[0] as i16), i16x8_splat(sec_taps[1] as i16)];
  let zero = i16x8_splat(0);
  let one = i16x8_splat(1);
  let eight = i16x8_splat(8);
  let d_pri = make_dirs(dir, istride);
  let d_sec1 = make_dirs((dir + 2) & 7, istride);
  let d_sec2 = make_dirs((dir + 6) & 7, istride);
  for i in 0..YSIZE {
    let base = input.offset(i * istride);
    let x = load_px8::<XSIZE>(base);
    let mut sum = zero;
    let mut maxv = x;
    let mut minv = x;
    for k in 0..2usize {
      let p1 = load_px8::<XSIZE>(base.offset(d_pri[k]));
      let p2 = load_px8::<XSIZE>(base.offset(-d_pri[k]));
      let cp = i16x8_add(
        constrain_v16(i16x8_sub(p1, x), pri_thr_v, pri_shift),
        constrain_v16(i16x8_sub(p2, x), pri_thr_v, pri_shift),
      );
      sum = i16x8_add(sum, i16x8_mul(cp, pri_tap_v[k]));
      maxv = i16x8_max(maxv, i16x8_max(p1, p2));
      minv = i16x8_min(minv, i16x8_min(p1, p2));

      let s1 = load_px8::<XSIZE>(base.offset(d_sec1[k]));
      let s2 = load_px8::<XSIZE>(base.offset(-d_sec1[k]));
      let s3 = load_px8::<XSIZE>(base.offset(d_sec2[k]));
      let s4 = load_px8::<XSIZE>(base.offset(-d_sec2[k]));
      let cs = i16x8_add(
        i16x8_add(
          constrain_v16(i16x8_sub(s1, x), sec_thr_v, sec_shift),
          constrain_v16(i16x8_sub(s2, x), sec_thr_v, sec_shift),
        ),
        i16x8_add(
          constrain_v16(i16x8_sub(s3, x), sec_thr_v, sec_shift),
          constrain_v16(i16x8_sub(s4, x), sec_thr_v, sec_shift),
        ),
      );
      sum = i16x8_add(sum, i16x8_mul(cs, sec_tap_v[k]));
      maxv = i16x8_max(maxv, i16x8_max(i16x8_max(s1, s2), i16x8_max(s3, s4)));
      minv = i16x8_min(minv, i16x8_min(i16x8_min(s1, s2), i16x8_min(s3, s4)));
    }
    let sign = v128_and(i16x8_shr(sum, 15), one);
    let t = i16x8_shr(i16x8_sub(i16x8_add(sum, eight), sign), 4);
    let v = i16x8_add(x, t);
    let v = i16x8_max(v, minv);
    let v = i16x8_min(v, maxv);
    store_px8::<XSIZE>(dst_ptr.offset(i * dst_stride), v);
  }
}

#[inline(never)]
/// # Safety
/// `input` and `dst` must describe valid padded blocks for the filtered
/// block size.
unsafe fn filter_block_u8<T: Pixel>(
  dst: &mut PlaneRegionMut<'_, T>, input: *const u8, istride: isize,
  pri_strength: i32, sec_strength: i32, dir: usize, damping: i32,
  bit_depth: usize, xdec: usize, ydec: usize,
) {
  let dst_ptr = dst.data_ptr_mut() as *mut u8;
  let dst_stride = T::to_asm_stride(dst.plane_cfg.stride);
  let xsize = 8 >> xdec;
  let ysize = 8 >> ydec;
  match (xsize, ysize) {
    (8, 8) => filter_block_u8_rows::<8, 8>(
      dst_ptr,
      dst_stride,
      input,
      istride,
      pri_strength,
      sec_strength,
      dir,
      damping,
      bit_depth,
    ),
    (4, 4) => filter_block_u8_rows::<4, 4>(
      dst_ptr,
      dst_stride,
      input,
      istride,
      pri_strength,
      sec_strength,
      dir,
      damping,
      bit_depth,
    ),
    (4, 8) => filter_block_u8_rows::<4, 8>(
      dst_ptr,
      dst_stride,
      input,
      istride,
      pri_strength,
      sec_strength,
      dir,
      damping,
      bit_depth,
    ),
    (8, 4) => filter_block_u8_rows::<8, 4>(
      dst_ptr,
      dst_stride,
      input,
      istride,
      pri_strength,
      sec_strength,
      dir,
      damping,
      bit_depth,
    ),
    _ => unreachable!("unsupported CDEF block size"),
  }
}

#[inline]
/// # Safety
/// `input` and `dst_ptr` must describe valid padded blocks with the
/// given strides for the `XSIZE x YSIZE` block.
unsafe fn filter_block_u16_rows<
  const XSIZE: isize,
  const YSIZE: isize,
  const SENTINEL: bool,
  const OUT_U8: bool,
>(
  dst_ptr: *mut u8, dst_stride: isize, input: *const u16, istride: isize,
  pri_strength: i32, sec_strength: i32, dir: usize, damping: i32,
  bit_depth: usize,
) {
  let cdef_pri_taps = [[4, 2], [3, 3]];
  let cdef_sec_taps = [[2, 1], [2, 1]];
  let tap_idx = ((pri_strength >> (bit_depth - 8)) & 1) as usize;
  let pri_taps = cdef_pri_taps[tap_idx];
  let sec_taps = cdef_sec_taps[tap_idx];
  let pri_shift = if pri_strength != 0 {
    (damping - msb(pri_strength)).max(0) as u32
  } else {
    0
  };
  let sec_shift = if sec_strength != 0 {
    (damping - msb(sec_strength)).max(0) as u32
  } else {
    0
  };
  let pri_thr_v = i16x8_splat(pri_strength as i16);
  let sec_thr_v = i16x8_splat(sec_strength as i16);
  let pri_tap_v =
    [i16x8_splat(pri_taps[0] as i16), i16x8_splat(pri_taps[1] as i16)];
  let sec_tap_v =
    [i16x8_splat(sec_taps[0] as i16), i16x8_splat(sec_taps[1] as i16)];
  let sentinel_v = i16x8_splat(CDEF_VERY_LARGE as i16);
  let zero = i16x8_splat(0);
  let one = i16x8_splat(1);
  let eight = i16x8_splat(8);
  let d_pri = make_dirs(dir, istride);
  let d_sec1 = make_dirs((dir + 2) & 7, istride);
  let d_sec2 = make_dirs((dir + 6) & 7, istride);
  for i in 0..YSIZE {
    let base = input.offset(i * istride);
    let x = load_px8_u16::<XSIZE>(base);
    let mut sum = zero;
    let mut maxv = x;
    let mut minv = x;
    macro_rules! loadp {
      ($off:expr) => {{
        let p = load_px8_u16::<XSIZE>(base.offset($off));
        if SENTINEL {
          let mask = i16x8_ne(p, sentinel_v);
          v128_bitselect(p, x, mask)
        } else {
          p
        }
      }};
    }
    for k in 0..2usize {
      let p1 = loadp!(d_pri[k]);
      let p2 = loadp!(-d_pri[k]);
      let cp = i16x8_add(
        constrain_v16(i16x8_sub(p1, x), pri_thr_v, pri_shift),
        constrain_v16(i16x8_sub(p2, x), pri_thr_v, pri_shift),
      );
      sum = i16x8_add(sum, i16x8_mul(cp, pri_tap_v[k]));
      maxv = i16x8_max(maxv, i16x8_max(p1, p2));
      minv = i16x8_min(minv, i16x8_min(p1, p2));

      let s1 = loadp!(d_sec1[k]);
      let s2 = loadp!(-d_sec1[k]);
      let s3 = loadp!(d_sec2[k]);
      let s4 = loadp!(-d_sec2[k]);
      let cs = i16x8_add(
        i16x8_add(
          constrain_v16(i16x8_sub(s1, x), sec_thr_v, sec_shift),
          constrain_v16(i16x8_sub(s2, x), sec_thr_v, sec_shift),
        ),
        i16x8_add(
          constrain_v16(i16x8_sub(s3, x), sec_thr_v, sec_shift),
          constrain_v16(i16x8_sub(s4, x), sec_thr_v, sec_shift),
        ),
      );
      sum = i16x8_add(sum, i16x8_mul(cs, sec_tap_v[k]));
      maxv = i16x8_max(maxv, i16x8_max(i16x8_max(s1, s2), i16x8_max(s3, s4)));
      minv = i16x8_min(minv, i16x8_min(i16x8_min(s1, s2), i16x8_min(s3, s4)));
    }
    let sign = v128_and(i16x8_shr(sum, 15), one);
    let t = i16x8_shr(i16x8_sub(i16x8_add(sum, eight), sign), 4);
    let v = i16x8_add(x, t);
    let v = i16x8_max(v, minv);
    let v = i16x8_min(v, maxv);
    store_px8_u16::<XSIZE, OUT_U8>(dst_ptr.offset(i * dst_stride), v);
  }
}

#[inline(never)]
/// # Safety
/// `input` and `dst` must describe valid padded blocks for the filtered
/// block size.
unsafe fn filter_block_u16<
  T: Pixel,
  const SENTINEL: bool,
  const OUT_U8: bool,
>(
  dst: &mut PlaneRegionMut<'_, T>, input: *const u16, istride: isize,
  pri_strength: i32, sec_strength: i32, dir: usize, damping: i32,
  bit_depth: usize, xdec: usize, ydec: usize,
) {
  let dst_ptr = dst.data_ptr_mut() as *mut u8;
  let dst_stride = T::to_asm_stride(dst.plane_cfg.stride);
  let xsize = 8 >> xdec;
  let ysize = 8 >> ydec;
  match (xsize, ysize) {
    (8, 8) => filter_block_u16_rows::<8, 8, SENTINEL, OUT_U8>(
      dst_ptr,
      dst_stride,
      input,
      istride,
      pri_strength,
      sec_strength,
      dir,
      damping,
      bit_depth,
    ),
    (4, 4) => filter_block_u16_rows::<4, 4, SENTINEL, OUT_U8>(
      dst_ptr,
      dst_stride,
      input,
      istride,
      pri_strength,
      sec_strength,
      dir,
      damping,
      bit_depth,
    ),
    (4, 8) => filter_block_u16_rows::<4, 8, SENTINEL, OUT_U8>(
      dst_ptr,
      dst_stride,
      input,
      istride,
      pri_strength,
      sec_strength,
      dir,
      damping,
      bit_depth,
    ),
    (8, 4) => filter_block_u16_rows::<8, 4, SENTINEL, OUT_U8>(
      dst_ptr,
      dst_stride,
      input,
      istride,
      pri_strength,
      sec_strength,
      dir,
      damping,
      bit_depth,
    ),
    _ => unreachable!("unsupported CDEF block size"),
  }
}

/// # Safety
///
/// `input` must point to a valid block of `T` pixels readable with `istride`
/// and the padding described by `edges`, `xdec` and `ydec`. `dst` must cover
/// at least one CDEF block.
pub(crate) unsafe fn cdef_filter_block<T: Pixel>(
  dst: &mut PlaneRegionMut<'_, T>, input: *const T, istride: isize,
  pri_strength: i32, sec_strength: i32, dir: usize, damping: i32,
  bit_depth: usize, xdec: usize, ydec: usize, edges: u8,
  _cpu: CpuFeatureLevel,
) {
  assert!(xdec <= 1 && ydec <= 1);
  assert!(dir < 8);
  assert!((8..=12).contains(&bit_depth));
  assert!((0..16).contains(&damping));
  assert!(!input.is_null());
  assert!(dst.rect().width >= 8 >> xdec);
  assert!(dst.rect().height >= 8 >> ydec);
  assert!(
    bit_depth <= 10 || T::type_enum() == PixelType::U16,
    "12-bit CDEF requires u16 pixels"
  );
  if edges != CDEF_HAVE_ALL {
    let xsize = 8 >> xdec;
    let ysize = 8 >> ydec;
    let tmpstride = 2 + xsize + 2;
    let mut tmp = [CDEF_VERY_LARGE; (2 + 8 + 2) * (2 + 8 + 2)];
    rust::pad_into_tmp16(
      tmp.as_mut_ptr(),
      tmpstride as isize,
      input,
      istride,
      xsize,
      ysize,
      edges,
    );
    let tmp_in = tmp.as_ptr().offset(2 * tmpstride as isize + 2);
    let out_u8 = T::type_enum() == PixelType::U8;
    if out_u8 {
      filter_block_u16::<T, true, true>(
        dst,
        tmp_in,
        tmpstride as isize,
        pri_strength,
        sec_strength,
        dir,
        damping,
        bit_depth,
        xdec,
        ydec,
      );
    } else if bit_depth <= 10 {
      filter_block_u16::<T, true, false>(
        dst,
        tmp_in,
        tmpstride as isize,
        pri_strength,
        sec_strength,
        dir,
        damping,
        bit_depth,
        xdec,
        ydec,
      );
    } else {
      filter_block_inner::<T, u16, false, false>(
        dst,
        tmp_in,
        tmpstride as isize,
        pri_strength,
        sec_strength,
        dir,
        damping,
        bit_depth,
        xdec,
        ydec,
      );
    }
  } else {
    let in_u8 = T::type_enum() == PixelType::U8;
    if in_u8 {
      filter_block_u8(
        dst,
        input as *const u8,
        istride,
        pri_strength,
        sec_strength,
        dir,
        damping,
        bit_depth,
        xdec,
        ydec,
      );
    } else if bit_depth <= 10 {
      filter_block_u16::<T, false, false>(
        dst,
        input as *const u16,
        istride,
        pri_strength,
        sec_strength,
        dir,
        damping,
        bit_depth,
        xdec,
        ydec,
      );
    } else {
      filter_block_inner::<T, T, false, false>(
        dst,
        input,
        istride,
        pri_strength,
        sec_strength,
        dir,
        damping,
        bit_depth,
        xdec,
        ydec,
      );
    }
  }
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::frame::{AsRegion, Plane};
  use rand::{rng, RngExt};

  fn fill_pixels<T: Pixel>(data: &mut [T], bd: usize) {
    let mut rng = rng();
    let max = 1u16 << bd;
    for v in data.iter_mut() {
      *v = T::cast_from(rng.random_range(0..max));
    }
  }

  /// # Safety
  /// `input` must provide the padding required by `edges`, and both
  /// destinations must cover the filtered block.
  #[allow(clippy::too_many_arguments)]
  unsafe fn compare_block<T: Pixel>(
    input: *const T, istride: isize, edges: u8, width: usize, height: usize,
    pri: i32, sec: i32, dir: usize, damping: i32, bd: usize, xdec: usize,
    ydec: usize, label: &str,
  ) {
    let mut dst =
      Plane::from_slice(&vec![T::cast_from(0); width * height], width);
    let mut ref_dst = dst.clone();
    // SAFETY: input has the padding required by `edges`, and both
    // destinations cover the filtered block.
    unsafe {
      cdef_filter_block(
        &mut dst.as_region_mut(),
        input,
        istride,
        pri,
        sec,
        dir,
        damping,
        bd,
        xdec,
        ydec,
        edges,
        CpuFeatureLevel::RUST,
      );
      rust::cdef_filter_block(
        &mut ref_dst.as_region_mut(),
        input,
        istride,
        pri,
        sec,
        dir,
        damping,
        bd,
        xdec,
        ydec,
        edges,
        CpuFeatureLevel::RUST,
      );
    }
    assert_eq!(
      dst.data_origin(),
      ref_dst.data_origin(),
      "{} {}x{} xdec={} ydec={} dir={} pri={} sec={} damping={} bd={}",
      label,
      width,
      height,
      xdec,
      ydec,
      dir,
      pri,
      sec,
      damping,
      bd
    );
  }

  fn check_filter<T: Pixel>(bd: usize, edges_all: bool) {
    for (xdec, ydec) in [(0usize, 0usize), (1, 0), (0, 1), (1, 1)] {
      let width = 8 >> xdec;
      let height = 8 >> ydec;
      for dir in 0..8usize {
        for (pri, sec, damping) in
          [(0, 0, 3), (1, 0, 3), (2, 1, 4), (4, 2, 5), (7, 3, 6)]
        {
          if edges_all {
            let stride = width + 4;
            let mut input = vec![T::cast_from(0); stride * (height + 4)];
            fill_pixels(&mut input, bd);
            // SAFETY: the block sits inside the padded input allocation.
            let ptr = unsafe { input.as_ptr().add(2 * stride + 2) };
            // SAFETY: `input` provides the two-pixel border required by
            // CDEF_HAVE_ALL.
            unsafe {
              compare_block(
                ptr,
                stride as isize,
                CDEF_HAVE_ALL,
                width,
                height,
                pri,
                sec,
                dir,
                damping,
                bd,
                xdec,
                ydec,
                "cdef(padded)",
              );
            }
          } else {
            let mut input = vec![T::cast_from(0); width * height];
            fill_pixels(&mut input, bd);
            // SAFETY: input is a tight block and CDEF_HAVE_NONE tells the
            // filter to treat missing borders as unavailable.
            unsafe {
              compare_block(
                input.as_ptr(),
                width as isize,
                0,
                width,
                height,
                pri,
                sec,
                dir,
                damping,
                bd,
                xdec,
                ydec,
                "cdef(border)",
              );
            }
          }
        }
      }
    }
  }

  #[test]
  fn filter_block_matches_rust_u8() {
    check_filter::<u8>(8, false);
    check_filter::<u8>(8, true);
  }

  #[test]
  fn filter_block_matches_rust_u16() {
    check_filter::<u16>(10, false);
    check_filter::<u16>(10, true);
    check_filter::<u16>(12, false);
    check_filter::<u16>(12, true);
  }
}
