// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use core::arch::wasm32::*;
use core::mem::MaybeUninit;
use core::ptr;

use crate::cpu_features::CpuFeatureLevel;
use crate::transform::forward_shared::*;
use crate::transform::*;
use crate::util::*;

#[derive(Clone, Copy)]
#[repr(transparent)]
struct I32X4(v128);

type TxfmFunc = fn(&mut [I32X4]);

impl_1d_tx!();

impl TxOperations for I32X4 {
  #[inline(always)]
  fn zero() -> Self {
    I32X4(i32x4_splat(0))
  }

  #[inline(always)]
  fn tx_mul<const SHIFT: i32>(self, mul: i32) -> Self {
    I32X4(i32x4_shr(
      i32x4_add(
        i32x4_mul(self.0, i32x4_splat(mul)),
        i32x4_splat((1i32 << SHIFT) >> 1),
      ),
      SHIFT as u32,
    ))
  }

  #[inline(always)]
  fn rshift1(self) -> Self {
    // (self + i32::from(self < 0)) >> 1
    I32X4(i32x4_shr(i32x4_add(self.0, u32x4_shr(self.0, 31)), 1))
  }

  #[inline(always)]
  fn add(self, b: Self) -> Self {
    I32X4(i32x4_add(self.0, b.0))
  }

  #[inline(always)]
  fn sub(self, b: Self) -> Self {
    I32X4(i32x4_sub(self.0, b.0))
  }

  #[inline(always)]
  fn add_avg(self, b: Self) -> Self {
    I32X4(i32x4_shr(i32x4_add(self.0, b.0), 1))
  }

  #[inline(always)]
  fn sub_avg(self, b: Self) -> Self {
    I32X4(i32x4_shr(i32x4_sub(self.0, b.0), 1))
  }
}

#[inline(always)]
fn transpose_4x4(input: &[I32X4; 4]) -> [I32X4; 4] {
  let a = input[0].0;
  let b = input[1].0;
  let c = input[2].0;
  let d = input[3].0;
  let t0 = i32x4_shuffle::<0, 4, 1, 5>(a, b);
  let t1 = i32x4_shuffle::<2, 6, 3, 7>(a, b);
  let t2 = i32x4_shuffle::<0, 4, 1, 5>(c, d);
  let t3 = i32x4_shuffle::<2, 6, 3, 7>(c, d);
  [
    I32X4(i32x4_shuffle::<0, 1, 4, 5>(t0, t2)),
    I32X4(i32x4_shuffle::<2, 3, 6, 7>(t0, t2)),
    I32X4(i32x4_shuffle::<0, 1, 4, 5>(t1, t3)),
    I32X4(i32x4_shuffle::<2, 3, 6, 7>(t1, t3)),
  ]
}

#[inline(always)]
fn shift_v(a: I32X4, bit: i8, rnd: v128) -> I32X4 {
  if bit == 0 {
    a
  } else if bit > 0 {
    I32X4(i32x4_shr(i32x4_add(a.0, rnd), bit as u32))
  } else {
    I32X4(i32x4_shl(a.0, (-bit) as u32))
  }
}

#[inline(always)]
/// # Safety
/// `dst` must be valid for `T::Coeff` outputs for the 4-lane row vector.
unsafe fn store_coeff_row<T: Coefficient>(dst: *mut MaybeUninit<T>, v: I32X4) {
  match T::Pixel::type_enum() {
    PixelType::U8 => {
      // Match the scalar `as i16` cast: keep the low 16 bits of each lane
      // instead of saturating narrow.
      let n16 = i16x8_shuffle::<0, 2, 4, 6, 8, 10, 12, 14>(v.0, v.0);
      v128_store64_lane::<0>(n16, dst as *mut u64);
    }
    PixelType::U16 => {
      ptr::write_unaligned(dst as *mut v128, v.0);
    }
  }
}

#[allow(clippy::identity_op, clippy::erasing_op)]
/// # Safety
/// The bounds asserted in `forward_transform` must hold for `input` and
/// `output`.
unsafe fn forward_transform_wasm<T: Coefficient>(
  input: &[i16], output: &mut [MaybeUninit<T>], stride: usize,
  tx_size: TxSize, tx_type: TxType, bd: usize,
) {
  // Note when assigning txfm_size_col, we use the txfm_size from the
  // row configuration and vice versa. This is intentionally done to
  // accurately perform rectangular transforms.
  let txfm_size_col = tx_size.width();
  let txfm_size_row = tx_size.height();

  let cfg = Txfm2DFlipCfg::fwd(tx_type, tx_size, bd);
  let txfm_func_col = get_func(cfg.txfm_type_col);
  let txfm_func_row = get_func(cfg.txfm_type_row);

  let mut buf_storage =
    Aligned::<[MaybeUninit<I32X4>; 64 * 64 / 4]>::uninit_array();
  let buf_len = txfm_size_col * txfm_size_row / 4;
  let buf = &mut buf_storage.data[..buf_len];

  let shift0 = cfg.shift[0] as u32;
  let shift1 = -cfg.shift[1];
  let shift2 = -cfg.shift[2];
  let rnd1 = i32x4_splat((1i32 << shift1.max(0)) >> 1);
  let rnd2 = i32x4_splat((1i32 << shift2.max(0)) >> 1);
  let in_ptr = input.as_ptr();
  let out_ptr = output.as_mut_ptr();

  // Columns
  for cg in (0..txfm_size_col).step_by(4) {
    let mut col_coeffs = [MaybeUninit::<I32X4>::uninit(); 64];
    let col_slice = &mut col_coeffs[..txfm_size_row];
    if cfg.ud_flip {
      for (r, slot) in col_slice.iter_mut().enumerate() {
        let src = in_ptr.add((txfm_size_row - 1 - r) * stride + cg);
        let v = i32x4_extend_low_i16x8(v128_load64_zero(src as *const u64));
        slot.write(I32X4(i32x4_shl(v, shift0)));
      }
    } else {
      for (r, slot) in col_slice.iter_mut().enumerate() {
        let src = in_ptr.add(r * stride + cg);
        let v = i32x4_extend_low_i16x8(v128_load64_zero(src as *const u64));
        slot.write(I32X4(i32x4_shl(v, shift0)));
      }
    }
    let col_coeffs = slice_assume_init_mut(col_slice);

    txfm_func_col(col_coeffs);

    // Transpose into the row-major scratch buffer, applying the inter-pass
    // rounding shift on the fly.
    for rg in (0..txfm_size_row).step_by(4) {
      // SAFETY: rg + 3 < txfm_size_row <= 64.
      let p = col_coeffs.as_ptr().add(rg) as *const [I32X4; 4];
      let mut input4 = ptr::read(p);
      if shift1 != 0 {
        for x in &mut input4 {
          *x = shift_v(*x, shift1, rnd1);
        }
      }
      let tr = transpose_4x4(&input4);
      let base = (rg / 4) * txfm_size_col + cg;
      // SAFETY: base + 3 < buf_len.
      for j in 0..4 {
        buf[base + j].write(tr[j]);
      }
    }
  }

  let buf = slice_assume_init_mut(buf);
  let buf_ptr = buf.as_mut_ptr();

  // Rows
  let output_stride = txfm_size_row.min(32);
  let max_c = txfm_size_col.min(32);
  for rg in (0..txfm_size_row).step_by(4) {
    // SAFETY: the rows of the scratch buffer cover
    // (txfm_size_row / 4) * txfm_size_col vectors.
    let row_coeffs = core::slice::from_raw_parts_mut(
      buf_ptr.add((rg / 4) * txfm_size_col),
      txfm_size_col,
    );
    if cfg.lr_flip {
      row_coeffs.reverse();
    }
    txfm_func_row(row_coeffs);
    let row_ptr = row_coeffs.as_ptr();

    // Store output in at most 32x32 chunks. See rust code for details.
    let base_rows = (rg >= 32) as usize * output_stride * max_c;
    for cg in (0..txfm_size_col).step_by(32) {
      let base_cg = base_rows + txfm_size_row * cg;
      for c in 0..max_c {
        let dst = base_cg + c * output_stride + (rg & 31);
        // SAFETY: c + cg < txfm_size_col.
        let coeff = ptr::read(row_ptr.add(c + cg));
        let v = if shift2 == 0 { coeff } else { shift_v(coeff, shift2, rnd2) };
        store_coeff_row(out_ptr.add(dst), v);
      }
    }
  }
}

/// # Panics
///
/// - If called with an invalid combination of `tx_size` and `tx_type`
#[inline]
pub fn forward_transform<T: Coefficient>(
  input: &[i16], output: &mut [MaybeUninit<T>], stride: usize,
  tx_size: TxSize, tx_type: TxType, bd: usize, _cpu: CpuFeatureLevel,
) {
  assert!(valid_av1_transform(tx_size, tx_type));
  let height = tx_size.height();
  let width = tx_size.width();
  assert!(stride >= width);
  assert!(input.len() >= (height - 1) * stride + width);
  assert!(output.len() >= tx_size.area());
  // SAFETY: the bounds asserted above cover all reads and writes below.
  unsafe {
    forward_transform_wasm(input, output, stride, tx_size, tx_type, bd);
  }
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::transform::forward::rust;
  use crate::transform::{get_valid_txfm_types, TxSize};
  use crate::util::slice_assume_init_mut;
  use rand::{rng, RngExt};

  #[test]
  fn forward_transform_matches_rust() {
    let mut rng = rng();
    let tx_sizes = {
      use TxSize::*;
      [
        TX_4X4, TX_8X8, TX_16X16, TX_32X32, TX_64X64, TX_4X8, TX_8X4, TX_8X16,
        TX_16X8, TX_16X32, TX_32X16, TX_32X64, TX_64X32, TX_4X16, TX_16X4,
        TX_8X32, TX_32X8, TX_16X64, TX_64X16,
      ]
    };
    for &bd in &[8usize, 10, 12] {
      let limit = 1i32 << bd;
      for &tx_size in &tx_sizes {
        let area = tx_size.area();
        let input: Vec<i16> =
          (0..area).map(|_| rng.random_range(-limit..limit) as i16).collect();
        for &tx_type in get_valid_txfm_types(tx_size) {
          let mut output_ref = vec![MaybeUninit::new(0i16); area];
          let mut output_wasm = vec![MaybeUninit::new(0i16); area];
          rust::forward_transform(
            &input,
            &mut output_ref,
            tx_size.width(),
            tx_size,
            tx_type,
            bd,
            CpuFeatureLevel::RUST,
          );
          forward_transform(
            &input,
            &mut output_wasm,
            tx_size.width(),
            tx_size,
            tx_type,
            bd,
            CpuFeatureLevel::RUST,
          );
          // SAFETY: both implementations initialized the whole output.
          let output_ref = unsafe { slice_assume_init_mut(&mut output_ref) };
          let output_wasm = unsafe { slice_assume_init_mut(&mut output_wasm) };
          assert_eq!(
            output_wasm, output_ref,
            "forward transform {:?} {:?} bd={}",
            tx_size, tx_type, bd
          );
        }
      }
    }
  }
}
