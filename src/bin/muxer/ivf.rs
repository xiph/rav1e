// Copyright (c) 2001-2016, Alliance for Open Media. All rights reserved
// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use super::Muxer;
use crate::error::*;
use ivf::*;
use rav1e::prelude::*;
use std::fs;
use std::fs::File;
use std::io;
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

pub struct IvfMuxer {
  output: Box<dyn IvfOutput>,
  frames: u64,
}

trait IvfOutput: Write + Send {
  // Streaming outputs keep the initial unknown frame count.
  fn set_frame_count(&mut self, _count: u32) -> io::Result<()> {
    Ok(())
  }
}

impl IvfOutput for io::Stdout {}

impl IvfOutput for File {
  fn set_frame_count(&mut self, count: u32) -> io::Result<()> {
    // A named pipe or device can also be opened as a File.
    if self.metadata()?.is_file() {
      // The little-endian frame count occupies bytes 24..28 of the IVF header.
      self.seek(SeekFrom::Start(24))?;
      self.write_all(&count.to_le_bytes())?;
    }
    Ok(())
  }
}

impl Muxer for IvfMuxer {
  fn write_header(
    &mut self, width: usize, height: usize, framerate_num: usize,
    framerate_den: usize,
  ) {
    write_ivf_header(
      &mut self.output,
      width,
      height,
      framerate_num,
      framerate_den,
    );
  }

  #[profiling::function]
  fn write_frame(&mut self, pts: u64, data: &[u8], _frame_type: FrameType) {
    write_ivf_frame(&mut self.output, pts, data);
    self.frames += 1;
  }

  fn flush(&mut self) -> io::Result<()> {
    self.output.flush()
  }

  fn finish(&mut self) -> io::Result<()> {
    self.flush()?;
    self.output.set_frame_count(u32::try_from(self.frames).unwrap_or(0))
  }
}

cfg_if::cfg_if! {
  if #[cfg(unix)] {
    use std::os::unix::fs::*;
    fn is_file<P: AsRef<Path>>(path: P) -> bool {
      fs::metadata(path).map(|meta| {
        !meta.file_type().is_char_device() && !meta.file_type().is_socket()
      }).unwrap_or(false)
    }
  } else {
    fn is_file<P: AsRef<Path>>(path: P) -> bool {
      fs::metadata(path).is_ok()
    }
  }
}

impl IvfMuxer {
  pub fn check_file<P: AsRef<Path>>(path: P) -> Result<(), CliError> {
    if is_file(path.as_ref()) {
      eprint!(
        "File '{}' already exists. Overwrite ? [y/N] ",
        path.as_ref().display()
      );
      io::stdout().flush().unwrap();

      let mut option_input = String::new();
      io::stdin()
        .read_line(&mut option_input)
        .expect("Failed to read option.");

      match option_input.as_str().trim() {
        "y" | "Y" => return Ok(()),
        _ => return Err(CliError::new("Not overwriting, exiting.")),
      };
    }
    Ok(())
  }

  pub fn open<P: AsRef<Path>>(
    path: P,
  ) -> Result<Box<dyn Muxer + Send>, CliError> {
    let ivf = IvfMuxer {
      output: match path.as_ref().to_str() {
        Some("-") => Box::new(std::io::stdout()),
        _ => Box::new(
          File::create(path)
            .map_err(|e| e.context("Cannot open output file"))?,
        ),
      },
      frames: 0,
    };
    Ok(Box::new(ivf))
  }
}
