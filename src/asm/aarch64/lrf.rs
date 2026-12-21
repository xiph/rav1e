// Copyright (c) 2019-2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use crate::cpu_features::CpuFeatureLevel;
use crate::frame::PlaneSlice;
use crate::lrf::*;
use crate::util::Pixel;
use std::arch::aarch64::*;
use std::mem;

// computes an intermediate (ab) row for stripe_w + 2 columns at row y
#[inline]
pub fn sgrproj_box_ab_r1<const BD: usize>(
  af: &mut [u32], bf: &mut [u32], iimg: &[u32], iimg_sq: &[u32],
  iimg_stride: usize, y: usize, stripe_w: usize, s: u32, cpu: CpuFeatureLevel,
) {
  if cpu >= CpuFeatureLevel::NEON {
    // SAFETY: NEON is available and the bounds are checked inside.
    return unsafe {
      sgrproj_box_ab_neon::<BD>(
        1,
        af,
        bf,
        iimg,
        iimg_sq,
        iimg_stride,
        y,
        stripe_w,
        s,
      );
    };
  }

  rust::sgrproj_box_ab_r1::<BD>(
    af,
    bf,
    iimg,
    iimg_sq,
    iimg_stride,
    y,
    stripe_w,
    s,
    cpu,
  );
}

// computes an intermediate (ab) row for stripe_w + 2 columns at row y
#[inline]
pub fn sgrproj_box_ab_r2<const BD: usize>(
  af: &mut [u32], bf: &mut [u32], iimg: &[u32], iimg_sq: &[u32],
  iimg_stride: usize, y: usize, stripe_w: usize, s: u32, cpu: CpuFeatureLevel,
) {
  if cpu >= CpuFeatureLevel::NEON {
    // SAFETY: NEON is available and the bounds are checked inside.
    return unsafe {
      sgrproj_box_ab_neon::<BD>(
        2,
        af,
        bf,
        iimg,
        iimg_sq,
        iimg_stride,
        y,
        stripe_w,
        s,
      );
    };
  }

  rust::sgrproj_box_ab_r2::<BD>(
    af,
    bf,
    iimg,
    iimg_sq,
    iimg_stride,
    y,
    stripe_w,
    s,
    cpu,
  );
}

// These two keep the Rust versions. A NEON port of box_f_r2 measured no faster,
// and box_f_r0 is only a shift of each pixel.
pub(crate) use crate::lrf::rust::{sgrproj_box_f_r0, sgrproj_box_f_r2};

#[inline]
pub fn sgrproj_box_f_r1<T: Pixel>(
  af: &[&[u32]; 3], bf: &[&[u32]; 3], f: &mut [u32], y: usize, w: usize,
  cdeffed: &PlaneSlice<T>, cpu: CpuFeatureLevel,
) {
  if cpu >= CpuFeatureLevel::NEON {
    // SAFETY: NEON is available and the bounds are checked inside.
    return unsafe {
      sgrproj_box_f_r1_neon(af, bf, f, y, w, cdeffed);
    };
  }

  rust::sgrproj_box_f_r1(af, bf, f, y, w, cdeffed, cpu);
}

/// `a - 1` for every `z` in `0..=255`, where `a` is the value that
/// `sgrproj_sum_finish` derives from `min(z, 255)`. Every entry fits in a
/// byte, so the lookup can use `TBL`.
static A_MINUS_ONE: [u8; 256] = {
  let mut table = [0u8; 256];
  let mut z = 0;
  while z < 256 {
    let a = if z >= 255 {
      256
    } else if z == 0 {
      1
    } else {
      ((z << SGRPROJ_SGR_BITS) + z / 2) / (z + 1)
    };
    table[z] = (a - 1) as u8;
    z += 1;
  }
  table
};

/// Sum of a `size` x `size` square of an integral image for 4 columns,
/// starting at `p`, which points at the top left corner of the first one.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn get_integral_square_neon(
  p: *const u32, stride: usize, size: usize,
) -> uint32x4_t {
  // Cancel out overflow in iimg by using wrapping arithmetic
  vsubq_u32(
    vaddq_u32(vld1q_u32(p), vld1q_u32(p.add(size * stride + size))),
    vaddq_u32(vld1q_u32(p.add(size * stride)), vld1q_u32(p.add(size))),
  )
}

/// The first half of `sgrproj_sum_finish` for 4 columns: returns `z`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn sgrproj_z_neon<const BD: usize>(
  sum: uint32x4_t, ssq: uint32x4_t, n: u32, s: u32,
) -> uint32x4_t {
  let bdm8 = (BD - 8) as i32;
  // The additions wrap like the scalar code does in release builds, so do
  // them before shifting rather than using a rounding shift.
  let scaled_ssq = vshlq_u32(
    vaddq_u32(ssq, vdupq_n_u32(1 << (2 * bdm8) >> 1)),
    vdupq_n_s32(-2 * bdm8),
  );
  let scaled_sum =
    vshlq_u32(vaddq_u32(sum, vdupq_n_u32(1 << bdm8 >> 1)), vdupq_n_s32(-bdm8));
  let p =
    vqsubq_u32(vmulq_n_u32(scaled_ssq, n), vmulq_u32(scaled_sum, scaled_sum));
  vshrq_n_u32::<{ SGRPROJ_MTABLE_BITS as i32 }>(vaddq_u32(
    vmulq_n_u32(p, s),
    vdupq_n_u32(1 << SGRPROJ_MTABLE_BITS >> 1),
  ))
}

/// The second half of `sgrproj_sum_finish` for 4 columns: returns `b`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn sgrproj_b_neon(
  a: uint32x4_t, sum: uint32x4_t, one_over_n: u32,
) -> uint32x4_t {
  let b = vmulq_n_u32(
    vmulq_u32(vsubq_u32(vdupq_n_u32(1 << SGRPROJ_SGR_BITS), a), sum),
    one_over_n,
  );
  vshrq_n_u32::<{ SGRPROJ_RECIP_BITS as i32 }>(vaddq_u32(
    b,
    vdupq_n_u32(1 << SGRPROJ_RECIP_BITS >> 1),
  ))
}

/// Computes `a` and `b` for the 8 columns starting at `x`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn sgrproj_box_ab_8_neon<const BD: usize>(
  r: usize, af: *mut u32, bf: *mut u32, iimg: *const u32, iimg_sq: *const u32,
  iimg_stride: usize, x: usize, s: u32, tables: &[uint8x16x4_t; 4],
) {
  let d = r * 2 + 1;
  let n = (d * d) as u32;
  let one_over_n = if r == 1 { 455 } else { 164 };

  let sum_lo = get_integral_square_neon(iimg.add(x), iimg_stride, d);
  let sum_hi = get_integral_square_neon(iimg.add(x + 4), iimg_stride, d);
  let ssq_lo = get_integral_square_neon(iimg_sq.add(x), iimg_stride, d);
  let ssq_hi = get_integral_square_neon(iimg_sq.add(x + 4), iimg_stride, d);

  let z_lo = sgrproj_z_neon::<BD>(sum_lo, ssq_lo, n, s);
  let z_hi = sgrproj_z_neon::<BD>(sum_hi, ssq_hi, n, s);

  // Saturating narrows clamp z to 255, which is the last table entry.
  let idx = vqmovn_u16(vcombine_u16(vqmovn_u32(z_lo), vqmovn_u32(z_hi)));
  // Each 4-register TBL covers 64 entries. Indices outside a quarter of the
  // table wrap to 192 or more after the subtraction, so TBX leaves those
  // lanes unchanged.
  let a = vqtbl4_u8(tables[0], idx);
  let a = vqtbx4_u8(a, tables[1], vsub_u8(idx, vdup_n_u8(64)));
  let a = vqtbx4_u8(a, tables[2], vsub_u8(idx, vdup_n_u8(128)));
  let a = vqtbx4_u8(a, tables[3], vsub_u8(idx, vdup_n_u8(192)));
  let a = vmovl_u8(a);
  let a = vaddq_u16(a, vdupq_n_u16(1));
  let a_lo = vmovl_u16(vget_low_u16(a));
  let a_hi = vmovl_high_u16(a);

  vst1q_u32(af.add(x), a_lo);
  vst1q_u32(af.add(x + 4), a_hi);
  vst1q_u32(bf.add(x), sgrproj_b_neon(a_lo, sum_lo, one_over_n));
  vst1q_u32(bf.add(x + 4), sgrproj_b_neon(a_hi, sum_hi, one_over_n));
}

#[target_feature(enable = "neon")]
unsafe fn sgrproj_box_ab_neon<const BD: usize>(
  r: usize, af: &mut [u32], bf: &mut [u32], iimg: &[u32], iimg_sq: &[u32],
  iimg_stride: usize, y: usize, stripe_w: usize, s: u32,
) {
  let d = r * 2 + 1;
  // The same checks as the scalar code: they cover every column written.
  assert!(iimg.len() > (y + d) * iimg_stride + stripe_w + 1 + d);
  assert!(iimg_sq.len() > (y + d) * iimg_stride + stripe_w + 1 + d);
  assert!(af.len() > stripe_w + 1);
  assert!(bf.len() > stripe_w + 1);

  let t = A_MINUS_ONE.as_ptr();
  let tables = [
    vld1q_u8_x4(t),
    vld1q_u8_x4(t.add(64)),
    vld1q_u8_x4(t.add(128)),
    vld1q_u8_x4(t.add(192)),
  ];

  let iimg_row = iimg.as_ptr().add(y * iimg_stride);
  let iimg_sq_row = iimg_sq.as_ptr().add(y * iimg_stride);
  let width = stripe_w + 2;
  let mut x = 0;
  while x + 8 <= width {
    sgrproj_box_ab_8_neon::<BD>(
      r,
      af.as_mut_ptr(),
      bf.as_mut_ptr(),
      iimg_row,
      iimg_sq_row,
      iimg_stride,
      x,
      s,
      &tables,
    );
    x += 8;
  }
  if x < width {
    // finish using scalar
    rust::sgrproj_box_ab_internal::<BD>(
      r,
      af,
      bf,
      iimg,
      iimg_sq,
      iimg_stride,
      x,
      y,
      stripe_w,
      s,
    );
  }

  #[cfg(feature = "check_asm")]
  {
    let mut af_ref: Vec<u32> = vec![0; stripe_w + 2];
    let mut bf_ref: Vec<u32> = vec![0; stripe_w + 2];
    rust::sgrproj_box_ab_internal::<BD>(
      r,
      &mut af_ref,
      &mut bf_ref,
      iimg,
      iimg_sq,
      iimg_stride,
      0,
      y,
      stripe_w,
      s,
    );
    assert_eq!(&af[..stripe_w + 2], &af_ref[..]);
    assert_eq!(&bf[..stripe_w + 2], &bf_ref[..]);
  }
}

/// Loads 8 pixels starting at `p` and widens them to two vectors of `u32`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_px8<T: Pixel>(p: *const T) -> (uint32x4_t, uint32x4_t) {
  let v = if mem::size_of::<T>() == 1 {
    vmovl_u8(vld1_u8(p as *const u8))
  } else {
    vld1q_u16(p as *const u16)
  };
  (vmovl_u16(vget_low_u16(v)), vmovl_high_u16(v))
}

/// `3 * corners + 4 * cross` of a 3x3 neighbourhood for 4 columns, where
/// `r0`, `r1` and `r2` point at the left column of each row.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn sgrproj_box_f_r1_4_neon(
  r0: *const u32, r1: *const u32, r2: *const u32,
) -> uint32x4_t {
  let corners = vaddq_u32(
    vaddq_u32(vld1q_u32(r0), vld1q_u32(r0.add(2))),
    vaddq_u32(vld1q_u32(r2), vld1q_u32(r2.add(2))),
  );
  let cross = vaddq_u32(
    vaddq_u32(vld1q_u32(r1), vld1q_u32(r0.add(1))),
    vaddq_u32(
      vaddq_u32(vld1q_u32(r1.add(1)), vld1q_u32(r2.add(1))),
      vld1q_u32(r1.add(2)),
    ),
  );
  vaddq_u32(vmulq_n_u32(corners, 3), vshlq_n_u32::<2>(cross))
}

#[target_feature(enable = "neon")]
unsafe fn sgrproj_box_f_r1_neon<T: Pixel>(
  af: &[&[u32]; 3], bf: &[&[u32]; 3], f: &mut [u32], y: usize, w: usize,
  cdeffed: &PlaneSlice<T>,
) {
  const SHIFT: i32 = (5 + SGRPROJ_SGR_BITS - SGRPROJ_RST_BITS) as i32;
  let line = &cdeffed.row(y)[..w];
  let f_out = &mut f[..w];
  // Vector loads read up to column x + 9 for x + 8 <= w.
  for row in af.iter().chain(bf.iter()) {
    assert!(row.len() >= w + 2);
  }
  let round = vdupq_n_u32(1 << SHIFT >> 1);
  let mut x = 0;
  while x + 8 <= w {
    let (p_lo, p_hi) = load_px8(line.as_ptr().add(x));
    for (k, p) in [(0, p_lo), (4, p_hi)] {
      let i = x + k;
      let a = sgrproj_box_f_r1_4_neon(
        af[0].as_ptr().add(i),
        af[1].as_ptr().add(i),
        af[2].as_ptr().add(i),
      );
      let b = sgrproj_box_f_r1_4_neon(
        bf[0].as_ptr().add(i),
        bf[1].as_ptr().add(i),
        bf[2].as_ptr().add(i),
      );
      let v = vmlaq_u32(b, a, p);
      vst1q_u32(
        f_out.as_mut_ptr().add(i),
        vshrq_n_u32::<SHIFT>(vaddq_u32(v, round)),
      );
    }
    x += 8;
  }
  if x < w {
    // finish using scalar
    rust::sgrproj_box_f_r1_internal(af, bf, f, x, y, w, cdeffed);
  }

  #[cfg(feature = "check_asm")]
  {
    let mut f_ref: Vec<u32> = vec![0; w];
    rust::sgrproj_box_f_r1_internal(af, bf, &mut f_ref, 0, y, w, cdeffed);
    assert_eq!(&f[..w], &f_ref[..]);
  }
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::frame::{Plane, PlaneOffset};

  // xorshift32, so the test needs no extra dependencies
  struct Rng(u32);
  impl Rng {
    fn next(&mut self) -> u32 {
      self.0 ^= self.0 << 13;
      self.0 ^= self.0 >> 17;
      self.0 ^= self.0 << 5;
      self.0
    }
  }

  const STRIDE: usize = 80;
  const ROWS: usize = 8;

  /// Integral images of random samples, built the way
  /// `setup_integral_image` does: with wrapping additions.
  fn integral_images<const BD: usize>(
    rng: &mut Rng, max: u32,
  ) -> (Vec<u32>, Vec<u32>) {
    let mut iimg = vec![0u32; STRIDE * (ROWS + 1)];
    let mut iimg_sq = vec![0u32; STRIDE * (ROWS + 1)];
    for y in 1..=ROWS {
      let (mut sum, mut sq) = (0u32, 0u32);
      for x in 0..STRIDE {
        let v = rng.next() % (max + 1);
        sum = sum.wrapping_add(v);
        sq = sq.wrapping_add(v * v);
        iimg[y * STRIDE + x] = iimg[(y - 1) * STRIDE + x].wrapping_add(sum);
        iimg_sq[y * STRIDE + x] =
          iimg_sq[(y - 1) * STRIDE + x].wrapping_add(sq);
      }
    }
    (iimg, iimg_sq)
  }

  fn check_box_ab<const BD: usize>() {
    let mut rng = Rng(0x1234_5678 ^ BD as u32);
    let full = (1u32 << BD) - 1;
    // Flat, mid-range and noisy content: every z from 0 to 255 and above.
    for max in [0, 3, full / 8, full / 2] {
      let (iimg, iimg_sq) = integral_images::<BD>(&mut rng, max);
      for r in [1, 2] {
        let d = 2 * r + 1;
        for &[s2, s1] in SGRPROJ_PARAMS_S.iter() {
          let s = if r == 1 { s1 } else { s2 };
          if s == 0 {
            continue;
          }
          for stripe_w in 0..=STRIPE_W_MAX {
            let y = (rng.next() as usize) % (ROWS - d);
            if iimg.len() <= (y + d) * STRIDE + stripe_w + 1 + d {
              continue;
            }
            let mut a = vec![0u32; stripe_w + 2];
            let mut b = vec![0u32; stripe_w + 2];
            let mut a_ref = vec![0u32; stripe_w + 2];
            let mut b_ref = vec![0u32; stripe_w + 2];
            // SAFETY: NEON is always present on aarch64.
            unsafe {
              sgrproj_box_ab_neon::<BD>(
                r, &mut a, &mut b, &iimg, &iimg_sq, STRIDE, y, stripe_w, s,
              );
            }
            rust::sgrproj_box_ab_internal::<BD>(
              r, &mut a_ref, &mut b_ref, &iimg, &iimg_sq, STRIDE, 0, y,
              stripe_w, s,
            );
            assert_eq!(a, a_ref, "a: BD {BD} r {r} s {s} w {stripe_w}");
            assert_eq!(b, b_ref, "b: BD {BD} r {r} s {s} w {stripe_w}");
          }
        }
      }
    }
  }

  const STRIPE_W_MAX: usize = 70;

  #[test]
  fn box_ab_matches_rust() {
    check_box_ab::<8>();
    check_box_ab::<10>();
    check_box_ab::<12>();
  }

  fn random_plane<T: Pixel>(rng: &mut Rng, bd: usize) -> Plane<T> {
    let mut plane = Plane::<T>::new(STRIPE_W_MAX, 4, 0, 0, 8, 8);
    for v in plane.data.iter_mut() {
      *v = T::cast_from(rng.next() % (1 << bd));
    }
    plane
  }

  fn random_ab(rng: &mut Rng, bd: usize) -> (Vec<u32>, Vec<u32>) {
    let len = STRIPE_W_MAX + 3;
    let a = (0..len).map(|_| rng.next() % 256 + 1).collect();
    // b is at most about 2^(bd + 8) in the encoder
    let b = (0..len).map(|_| rng.next() % (1 << (bd + 8))).collect();
    (a, b)
  }

  fn check_box_f_r1<T: Pixel>(bd: usize) {
    let mut rng = Rng(0x9e37_79b9 ^ bd as u32);
    let plane = random_plane::<T>(&mut rng, bd);
    let cdeffed = plane.slice(PlaneOffset { x: 0, y: 0 });
    let ab: Vec<_> = (0..3).map(|_| random_ab(&mut rng, bd)).collect();
    let af = [&ab[0].0[..], &ab[1].0[..], &ab[2].0[..]];
    let bf = [&ab[0].1[..], &ab[1].1[..], &ab[2].1[..]];
    for w in 0..=STRIPE_W_MAX {
      let y = (rng.next() % 2) as usize;

      let mut f = vec![0u32; w];
      let mut f_ref = vec![0u32; w];
      // SAFETY: NEON is always present on aarch64.
      unsafe { sgrproj_box_f_r1_neon(&af, &bf, &mut f, y, w, &cdeffed) };
      rust::sgrproj_box_f_r1_internal(&af, &bf, &mut f_ref, 0, y, w, &cdeffed);
      assert_eq!(f, f_ref, "bd {bd} w {w}");
    }
  }

  #[test]
  fn box_f_r1_matches_rust() {
    check_box_f_r1::<u8>(8);
    check_box_f_r1::<u16>(10);
    check_box_f_r1::<u16>(12);
  }
}
