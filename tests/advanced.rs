#![cfg(feature = "binaries")]

use std::process::Command;

#[test]
fn completion_without_video_files() {
  for args in [
    vec!["advanced", "-c", "bash"],
    vec!["-", "-o", "-", "advanced", "--completion", "bash"],
  ] {
    let out =
      Command::new(env!("CARGO_BIN_EXE_rav1e")).args(args).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(String::from_utf8_lossy(&out.stdout).contains("complete "));
  }
}

#[test]
fn reject_conflicting_advanced_options() {
  for args in [
    ["-l", "config.toml", "-s", "config.toml"],
    ["-c", "bash", "-s", "config.toml"],
  ] {
    let out = Command::new(env!("CARGO_BIN_EXE_rav1e"))
      .arg("advanced")
      .args(args)
      .output()
      .unwrap();
    assert_eq!(out.status.code(), Some(2));
  }
}

#[cfg(feature = "serialize")]
#[test]
fn save_and_load_configuration() {
  use std::fs;
  let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
  let cfg = dir.join("advanced.toml");
  let out = dir.join("advanced.ivf");
  let encode = |option| {
    Command::new(env!("CARGO_BIN_EXE_rav1e"))
      .args(["tests/small_input.y4m", "-s", "10", "--limit", "1", "-y", "-o"])
      .arg(&out)
      .args(["advanced", option])
      .arg(&cfg)
      .output()
      .unwrap()
  };
  for option in ["--save-config", "--load-config"] {
    let result = encode(option);
    assert!(
      result.status.success(),
      "{}",
      String::from_utf8_lossy(&result.stderr)
    );
    assert!(fs::read(&out).unwrap().starts_with(b"DKIF"));
    fs::remove_file(&out).unwrap();
  }
  fs::write(&cfg, "bad = [").unwrap();
  let invalid = encode("--load-config");
  assert!(!invalid.status.success());
  assert!(String::from_utf8_lossy(&invalid.stderr)
    .contains("Cannot parse configuration"));
  fs::remove_file(cfg).unwrap();
}
