// Copyright (c) 2018-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use crate::cpu_features::CpuFeatureLevel;
use crate::util::*;

use super::TxType;

cfg_if::cfg_if! {
  if #[cfg(nasm_x86_64)] {
    pub use crate::asm::x86::transform::forward::*;
  } else if #[cfg(asm_neon)] {
    pub use crate::asm::aarch64::transform::forward::*;
  } else {
    pub use self::rust::*;
  }
}

pub mod rust {
  use super::*;
  use std::mem::MaybeUninit;

  use crate::transform::forward_shared::*;
  use crate::transform::{av1_round_shift_array, valid_av1_transform, TxSize};
  use simd_helpers::cold_for_target_arch;

  type TxfmFunc = fn(&mut [i32]);

  impl_1d_tx!();

  impl TxOperations for i32 {
    fn zero() -> Self {
      0
    }

    fn tx_mul<const SHIFT: i32>(self, mul: i32) -> Self {
      ((self * mul) + (1 << SHIFT >> 1)) >> SHIFT
    }

    fn rshift1(self) -> Self {
      (self + i32::from(self < 0)) >> 1
    }

    fn add(self, b: Self) -> Self {
      self + b
    }

    fn sub(self, b: Self) -> Self {
      self - b
    }

    fn add_avg(self, b: Self) -> Self {
      (self + b) >> 1
    }

    fn sub_avg(self, b: Self) -> Self {
      (self - b) >> 1
    }
  }

  /// # Panics
  ///
  /// - If called with an invalid combination of `tx_size` and `tx_type`
  #[cold_for_target_arch("x86_64")]
  pub fn forward_transform<T: Coefficient>(
    input: &[i16], output: &mut [MaybeUninit<T>], stride: usize,
    tx_size: TxSize, tx_type: TxType, bd: usize, _cpu: CpuFeatureLevel,
  ) {
    assert!(valid_av1_transform(tx_size, tx_type));

    // Note when assigning txfm_size_col, we use the txfm_size from the
    // row configuration and vice versa. This is intentionally done to
    // accurately perform rectangular transforms. When the transform is
    // rectangular, the number of columns will be the same as the
    // txfm_size stored in the row cfg struct. It will make no difference
    // for square transforms.
    let txfm_size_col = tx_size.width();
    let txfm_size_row = tx_size.height();

    let mut buf = Aligned::<[MaybeUninit<i32>; 64 * 64]>::uninit_array();
    let buf = &mut buf.data[..txfm_size_col * txfm_size_row];

    let cfg = Txfm2DFlipCfg::fwd(tx_type, tx_size, bd);

    let txfm_func_col = get_func(cfg.txfm_type_col);
    let txfm_func_row = get_func(cfg.txfm_type_row);

    // The first shift is always a left shift or zero. Apply it as we
    // load the column to avoid another pass over the temporary buffer.
    let shift = cfg.shift[0];
    debug_assert!(shift >= 0);

    // Columns
    for c in 0..txfm_size_col {
      let mut col_coeffs = Aligned::<[MaybeUninit<i32>; 64]>::uninit_array();
      let col_coeffs = &mut col_coeffs.data[..txfm_size_row];
      if cfg.ud_flip {
        // flip upside down
        for r in 0..txfm_size_row {
          col_coeffs[r].write(
            i32::from(input[(txfm_size_row - r - 1) * stride + c]) << shift,
          );
        }
      } else if shift == 0 {
        for r in 0..txfm_size_row {
          col_coeffs[r].write(i32::from(input[r * stride + c]));
        }
      } else {
        for r in 0..txfm_size_row {
          col_coeffs[r].write(i32::from(input[r * stride + c]) << shift);
        }
      }
      // SAFETY: The loops above have initialized all txfm_size_row elements
      let col_coeffs = unsafe { slice_assume_init_mut(col_coeffs) };

      txfm_func_col(col_coeffs);
      av1_round_shift_array(col_coeffs, txfm_size_row, -cfg.shift[1]);
      let col = if cfg.lr_flip { txfm_size_col - c - 1 } else { c };
      for (row, &value) in
        buf.chunks_exact_mut(txfm_size_col).zip(col_coeffs.iter())
      {
        row[col].write(value);
      }
    }
    // SAFETY: The loops above have initialized the entire buf
    let buf = unsafe { slice_assume_init_mut(buf) };

    // Rows. Coefficients are stored column-major within each 32x32
    // group. For a 64x64 transform the group order is top left, bottom
    // left, top right, bottom right. Restart r at zero for each group.
    let output = &mut output[..buf.len()];
    let output_stride = txfm_size_row.min(32);
    let group_len = output_stride * txfm_size_col.min(32);
    for (group, rows) in buf.chunks_mut(32 * txfm_size_col).enumerate() {
      let output = &mut output[group * group_len..];
      for (r, row) in rows.chunks_exact_mut(txfm_size_col).enumerate() {
        txfm_func_row(row);
        av1_round_shift_array(row, txfm_size_col, -cfg.shift[2]);

        let write = |out: &mut [MaybeUninit<T>], coeffs: &[i32]| {
          for (col, &coeff) in out.chunks_exact_mut(output_stride).zip(coeffs)
          {
            col[r].write(T::cast_from(coeff));
          }
        };
        // A second column group starts after all rows of the first.
        if txfm_size_col <= 32 {
          write(output, row);
        } else {
          write(output, &row[..32]);
          write(&mut output[32 * txfm_size_row..], &row[32..]);
        }
      }
    }
  }
}
