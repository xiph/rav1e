#![cfg(feature = "binaries")]

use std::fs;
use std::process::Command;

#[test]
fn count_written_frames_only_for_seekable_output() {
  let path =
    std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("count.ivf");
  let encode = |output: &std::path::Path| {
    let result = Command::new(env!("CARGO_BIN_EXE_rav1e"))
      .args([
        "tests/small_input.y4m",
        "-s",
        "10",
        "--threads",
        "1",
        "--limit",
        "3",
        "-y",
        "-o",
      ])
      .arg(output)
      .output()
      .unwrap();
    assert!(
      result.status.success(),
      "{}",
      String::from_utf8_lossy(&result.stderr)
    );
    result.stdout
  };
  encode(&path);
  let mut file = fs::read(&path).unwrap();
  fs::remove_file(path).unwrap();
  let pipe = encode(std::path::Path::new("-"));
  assert_eq!(&file[..4], b"DKIF");
  assert_eq!(&file[24..28], &3u32.to_le_bytes());
  assert_eq!(&pipe[24..28], &[0; 4]);
  file[24..28].fill(0);
  assert_eq!(file, pipe);
}
