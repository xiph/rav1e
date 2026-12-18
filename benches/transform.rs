// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use chacha20::ChaCha20Rng;
use criterion::*;
use rand::{RngExt, SeedableRng};
use rav1e::bench::cpu_features::*;
use rav1e::bench::frame::{AsRegion, Plane};
use rav1e::bench::transform;
use rav1e::bench::transform::{
  forward_transform, get_valid_txfm_types, inverse_transform_add, TxSize,
};
use std::mem::MaybeUninit;

fn init_buffers(size: usize) -> (Vec<i32>, Vec<i32>) {
  let mut ra = ChaCha20Rng::from_seed([0; 32]);
  let input: Vec<i32> = (0..size).map(|_| ra.random()).collect();
  let output = vec![0i32; size];

  (input, output)
}

pub fn av1_idct4(c: &mut Criterion) {
  let (input, mut output) = init_buffers(4);

  c.bench_function("av1_idct4_8", move |b| {
    b.iter(|| transform::inverse::av1_idct4(&input[..], &mut output[..], 16))
  });
}

pub fn av1_idct8(c: &mut Criterion) {
  let (input, mut output) = init_buffers(8);

  c.bench_function("av1_idct8_8", move |b| {
    b.iter(|| transform::inverse::av1_idct8(&input[..], &mut output[..], 16))
  });
}

pub fn av1_iidentity4(c: &mut Criterion) {
  let (input, mut output) = init_buffers(4);

  c.bench_function("av1_iidentity4_8", move |b| {
    b.iter(|| {
      transform::inverse::av1_iidentity4(&input[..], &mut output[..], 16)
    })
  });
}

pub fn av1_iidentity8(c: &mut Criterion) {
  let (input, mut output) = init_buffers(8);

  c.bench_function("av1_iidentity8_8", move |b| {
    b.iter(|| {
      transform::inverse::av1_iidentity8(&input[..], &mut output[..], 16)
    })
  });
}

pub fn av1_iadst4(c: &mut Criterion) {
  let (input, mut output) = init_buffers(4);

  c.bench_function("av1_iadst4_8", move |b| {
    b.iter(|| transform::inverse::av1_iadst4(&input[..], &mut output[..], 16))
  });
}

pub fn av1_iadst8(c: &mut Criterion) {
  let (input, mut output) = init_buffers(8);

  c.bench_function("av1_iadst8_8", move |b| {
    b.iter(|| transform::inverse::av1_iadst8(&input[..], &mut output[..], 16))
  });
}

pub fn bench_forward_transforms(c: &mut Criterion) {
  let mut group = c.benchmark_group("forward_transform");

  let mut rng = rand::rng();
  let cpu = CpuFeatureLevel::default();

  let tx_sizes = {
    use TxSize::*;
    [
      TX_4X4, TX_8X8, TX_16X16, TX_32X32, TX_64X64, TX_4X8, TX_8X4, TX_8X16,
      TX_16X8, TX_16X32, TX_32X16, TX_32X64, TX_64X32, TX_4X16, TX_16X4,
      TX_8X32, TX_32X8, TX_16X64, TX_64X16,
    ]
  };

  for &tx_size in &tx_sizes {
    let area = tx_size.area();

    let input: Vec<i16> =
      (0..area).map(|_| rng.random_range(-255..256)).collect();
    let mut output = vec![MaybeUninit::new(0i16); area];

    for &tx_type in get_valid_txfm_types(tx_size) {
      group.bench_function(
        format!("{:?}_{:?}", tx_size, tx_type).as_str(),
        |b| {
          b.iter(|| {
            forward_transform(
              &input[..],
              &mut output[..],
              tx_size.width(),
              tx_size,
              tx_type,
              8,
              cpu,
            )
          })
        },
      );
    }
  }

  group.finish();
}

pub fn bench_inverse_transform_add(c: &mut Criterion) {
  use TxSize::*;

  let mut group = c.benchmark_group("inverse_transform_add");
  let mut rng = ChaCha20Rng::from_seed([0; 32]);
  let cpu = CpuFeatureLevel::default();

  for tx_size in [TX_4X4, TX_8X8, TX_16X16, TX_32X32] {
    let area = tx_size.area();
    let input: Vec<i16> =
      (0..area).map(|_| rng.random_range(-255..256)).collect();
    let prediction = Plane::from_slice(&vec![128u8; area], tx_size.width());

    for &tx_type in get_valid_txfm_types(tx_size) {
      group.bench_function(format!("{tx_size:?}_{tx_type:?}"), |b| {
        // Restore the prediction outside the timed section to avoid clipping
        // from repeatedly adding residuals to the same pixels.
        b.iter_batched_ref(
          || prediction.clone(),
          |dst| {
            inverse_transform_add(
              &input,
              &mut dst.as_region_mut(),
              area as u16,
              tx_size,
              tx_type,
              8,
              cpu,
            );
          },
          BatchSize::LargeInput,
        )
      });
    }
  }

  group.finish();
}

criterion_group!(
  inverse_transforms,
  bench_inverse_transform_add,
  av1_idct4,
  av1_idct8,
  av1_iidentity4,
  av1_iidentity8,
  av1_iadst4,
  av1_iadst8
);

criterion_group!(forward_transforms, bench_forward_transforms);
