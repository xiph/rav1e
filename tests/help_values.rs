#![cfg(feature = "binaries")]

use std::process::Command;

#[test]
fn long_help_lists_supported_values() {
  let output =
    Command::new(env!("CARGO_BIN_EXE_rav1e")).arg("--help").output().unwrap();
  assert!(output.status.success());
  let help = String::from_utf8(output.stdout).unwrap();
  for (option, value) in [
    ("--primaries", "BT2020"),
    ("--transfer", "SMPTE2084"),
    ("--matrix", "BT2020NCL"),
    ("--range", "Limited"),
    ("--tune", "Psychovisual"),
  ] {
    let section =
      help.split_once(option).unwrap().1.split("--").next().unwrap();
    let (_, values) = section.split_once("possible values:").unwrap();
    assert!(values.contains(value), "{option}: {values}");
  }
}
