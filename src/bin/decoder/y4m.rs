// Copyright (c) 2001-2016, Alliance for Open Media. All rights reserved
// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use std::io::Read;

use crate::color::ChromaSampling::Cs400;
use crate::decoder::{DecodeError, Decoder, FrameBuilder, VideoDetails};
use rav1e::prelude::*;

// Y4M frames can have optional tags. Assume the usual untagged header
// for progress reporting only, never to limit the number of frames read.
pub fn estimate_frames<R: Read>(
  decoder: &y4m::Decoder<R>, input_bytes: Option<u64>, skip: usize,
) -> Option<usize> {
  let header = b"YUV4MPEG2 \n".len() + decoder.get_raw_params().len();
  let bytes = input_bytes?.checked_sub(header as u64)?;
  let (w, h) = (decoder.get_width(), decoder.get_height());
  let (sampling, _) = map_y4m_color_space(decoder.get_colorspace());
  let (cw, ch) = sampling.get_chroma_dimensions(w, h);
  let chroma = cw.checked_mul(ch)?.checked_mul(2)?;
  let samples = w.checked_mul(h)?.checked_add(chroma)?;
  let frame_bytes = samples
    .checked_mul(decoder.get_bytes_per_sample())?
    .checked_add(b"FRAME\n".len())?;
  let frames = usize::try_from(bytes / frame_bytes as u64).ok()?;
  frames.checked_sub(skip).filter(|&n| n > 0)
}

impl Decoder for y4m::Decoder<Box<dyn Read + Send>> {
  fn get_video_details(&self) -> VideoDetails {
    let width = self.get_width();
    let height = self.get_height();
    let aspect_ratio = self.get_pixel_aspect();
    let color_space = self.get_colorspace();
    let bit_depth = color_space.get_bit_depth();
    let (chroma_sampling, chroma_sample_position) =
      map_y4m_color_space(color_space);
    let framerate = self.get_framerate();
    let time_base = Rational::new(framerate.den as u64, framerate.num as u64);

    VideoDetails {
      width,
      height,
      sample_aspect_ratio: if aspect_ratio.num == 0 && aspect_ratio.den == 0 {
        Rational::new(1, 1)
      } else {
        Rational::new(aspect_ratio.num as u64, aspect_ratio.den as u64)
      },
      bit_depth,
      chroma_sampling,
      chroma_sample_position,
      time_base,
    }
  }

  fn read_frame<T: Pixel, F: FrameBuilder<T>>(
    &mut self, ctx: &F, cfg: &VideoDetails,
  ) -> Result<Frame<T>, DecodeError> {
    let bytes = self.get_bytes_per_sample();
    self
      .read_frame()
      .map(|frame| {
        let mut f = ctx.new_frame();

        let (chroma_width, _) =
          cfg.chroma_sampling.get_chroma_dimensions(cfg.width, cfg.height);

        f.planes[0].copy_from_raw_u8(
          frame.get_y_plane(),
          cfg.width * bytes,
          bytes,
        );
        if cfg.chroma_sampling != Cs400 {
          f.planes[1].copy_from_raw_u8(
            frame.get_u_plane(),
            chroma_width * bytes,
            bytes,
          );
          f.planes[2].copy_from_raw_u8(
            frame.get_v_plane(),
            chroma_width * bytes,
            bytes,
          );
        }
        f
      })
      .map_err(Into::into)
  }
}

impl From<y4m::Error> for DecodeError {
  fn from(e: y4m::Error) -> DecodeError {
    match e {
      y4m::Error::EOF => DecodeError::EOF,
      y4m::Error::BadInput => DecodeError::BadInput,
      y4m::Error::UnknownColorspace => DecodeError::UnknownColorspace,
      y4m::Error::ParseError(_) => DecodeError::ParseError,
      y4m::Error::IoError(_) => DecodeError::IoError,
      // Note that this error code has nothing to do with the system running out of memory,
      // it means the y4m decoder has exceeded its memory allocation limit.
      y4m::Error::OutOfMemory => DecodeError::MemoryLimitExceeded,
    }
  }
}

pub const fn map_y4m_color_space(
  color_space: y4m::Colorspace,
) -> (ChromaSampling, ChromaSamplePosition) {
  use crate::ChromaSamplePosition::*;
  use crate::ChromaSampling::*;
  use y4m::Colorspace::*;
  match color_space {
    Cmono | Cmono12 => (Cs400, Unknown),
    C420jpeg | C420paldv => (Cs420, Unknown),
    C420mpeg2 => (Cs420, Vertical),
    C420 | C420p10 | C420p12 => (Cs420, Colocated),
    C422 | C422p10 | C422p12 => (Cs422, Colocated),
    C444 | C444p10 | C444p12 => (Cs444, Colocated),
    _ => unimplemented!(),
  }
}

#[cfg(test)]
mod test {
  use super::*;

  #[test]
  fn estimate_y4m_frames() {
    // 5x3 luma with odd dimensions exercises chroma rounding.
    for (format, payload) in [
      ("mono", 15),
      ("420", 27),
      ("422", 33),
      ("444", 45),
      ("420p10", 54),
      ("444p12", 90),
    ] {
      let header = format!("YUV4MPEG2 W5 H3 F24:1 C{format} XTEST=1\n");
      let decoder = y4m::decode(header.as_bytes()).unwrap();
      let len = header.len() as u64 + 5 * (payload + 6);
      assert_eq!(estimate_frames(&decoder, Some(len), 0), Some(5));
      assert_eq!(estimate_frames(&decoder, Some(len - 1), 0), Some(4));
      assert_eq!(estimate_frames(&decoder, Some(len), 2), Some(3));
      assert_eq!(estimate_frames(&decoder, Some(len), 5), None);
      assert_eq!(estimate_frames(&decoder, Some(len), 6), None);
      assert_eq!(estimate_frames(&decoder, Some(1), 0), None);
      assert_eq!(estimate_frames(&decoder, None, 0), None);
    }
  }
}
