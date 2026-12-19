#![cfg(feature = "binaries")]

use std::fs;
use std::process::Command;

#[test]
fn pixel_aspect_in_reconstruction() {
  let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
  let output = dir.join("aspect.ivf");
  let recon = dir.join("aspect.y4m");
  for ratio in [None, Some("4:3"), Some("32:27"), Some("1:1")] {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_rav1e"));
    if let Some(value) = ratio {
      cmd.args(["--pixel-aspect-ratio", value]);
    }
    let result = cmd
      .args(["tests/small_input.y4m", "-y", "--limit", "1", "-s", "10", "-o"])
      .arg(&output)
      .arg("-r")
      .arg(&recon)
      .output()
      .unwrap();
    assert!(
      result.status.success(),
      "{}",
      String::from_utf8_lossy(&result.stderr)
    );
    let bytes = fs::read(&recon).unwrap();
    let decoder = y4m::decode(&bytes[..]).unwrap();
    assert_eq!(
      decoder.get_pixel_aspect().to_string(),
      ratio.unwrap_or("16:9")
    );
  }
  fs::remove_file(output).unwrap();
  fs::remove_file(recon).unwrap();
}

#[test]
fn reject_bad_pixel_aspects() {
  for ratio in ["0:1", "1:0", "4", "4:3:2", "1.5:1", "4294967296:1"] {
    let result = Command::new(env!("CARGO_BIN_EXE_rav1e"))
      .args(["-", "-o", "-", "--pixel-aspect-ratio", ratio])
      .output()
      .unwrap();
    assert_eq!(result.status.code(), Some(2), "{ratio}");
  }
}
