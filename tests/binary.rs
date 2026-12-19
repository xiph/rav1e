#[cfg(feature = "binaries")]
mod binary {
  use assert_cmd::Command;
  use interpolate_name::interpolate_test;
  use rand::distr::Alphanumeric;
  use rand::{rng, RngExt};
  use std::env::temp_dir;
  use std::fs::File;
  use std::io::Read;
  use std::path::{Path, PathBuf};

  fn get_y4m_input() -> Vec<u8> {
    let mut input = File::open(format!(
      "{}/tests/small_input.y4m",
      env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap();
    let mut data = Vec::new();
    input.read_to_end(&mut data).unwrap();
    data
  }

  fn get_tempfile_path(extension: &str) -> PathBuf {
    let mut path = temp_dir();
    let filename = rng()
      .sample_iter(Alphanumeric)
      .take(12)
      .map(char::from)
      .collect::<String>();
    path.push(format!("{}.{}", filename, extension));
    path
  }

  #[cfg(not(windows))]
  fn get_rav1e_command(high_bitdepth: bool) -> Command {
    let mut cmd = Command::cargo_bin("rav1e").unwrap();
    if high_bitdepth {
      cmd.arg("--high-bitdepth");
    }
    cmd.env_clear();
    cmd
  }

  #[cfg(windows)]
  // `env_clear` doesn't work on Windows: https://github.com/rust-lang/rust/issues/31259
  fn get_rav1e_command(high_bitdepth: bool) -> Command {
    let mut cmd = Command::cargo_bin("rav1e").unwrap();
    if high_bitdepth {
      cmd.arg("--high-bitdepth");
    }
    cmd
  }

  fn get_common_cmd(outfile: &Path, high_bitdepth: bool) -> Command {
    let mut cmd = get_rav1e_command(high_bitdepth);
    cmd.args(["--bitrate", "1000"]).arg("-o").arg(outfile).arg("-y");
    cmd
  }

  #[test]
  fn frame_rate_override_applies_to_reconstruction_and_bitrate() {
    check_frame_rate(get_rav1e_command(false));
    #[cfg(all(feature = "channel-api", feature = "unstable"))]
    check_frame_rate(Command::new(env!("CARGO_BIN_EXE_rav1e-ch")));
  }

  fn check_frame_rate(mut cmd: Command) {
    let recon = get_tempfile_path("y4m");
    let output = cmd
      .args([
        "--threads",
        "2",
        "--frame-rate",
        "30000",
        "--time-scale",
        "1001",
        "--limit",
        "1",
        "--speed",
        "10",
        "--reconstruction",
      ])
      .arg(&recon)
      .args(["-o", "-", "-"])
      .write_stdin(get_y4m_input())
      .assert()
      .success();
    let y4m = std::fs::read(&recon).unwrap();
    std::fs::remove_file(recon).unwrap();
    let header = y4m.split(|&v| v == b'\n').next().unwrap();
    assert!(std::str::from_utf8(header).unwrap().contains(" F30000:1001 "));

    let output = output.get_output();
    // IVF stores the frame rate as a numerator and denominator.
    assert_eq!(&output.stdout[16..20], &30000u32.to_le_bytes());
    assert_eq!(&output.stdout[20..24], &1001u32.to_le_bytes());

    // Exclude the IVF file and frame headers from the video bitrate.
    let frame_len =
      u32::from_le_bytes(output.stdout[32..36].try_into().unwrap());
    let bits_per_second = (frame_len as u64 * 8 * 30000) / 1001;
    let rate = format!("{:.2} Kb/s", bits_per_second as f64 / 1000.);
    assert!(String::from_utf8_lossy(&output.stderr).contains(&rate));
  }

  #[interpolate_test(low_bitdepth, false)]
  #[interpolate_test(high_bitdepth, true)]
  fn one_pass_qp_based(high_bitdepth: bool) {
    let outfile = get_tempfile_path("ivf");

    get_rav1e_command(high_bitdepth)
      .args(["--quantizer", "100"])
      .arg("-o")
      .arg(&outfile)
      .arg("-")
      .write_stdin(get_y4m_input())
      .assert()
      .success();
  }

  #[interpolate_test(low_bitdepth, false)]
  #[interpolate_test(high_bitdepth, true)]
  fn one_pass_bitrate_based(high_bitdepth: bool) {
    let outfile = get_tempfile_path("ivf");

    get_common_cmd(&outfile, high_bitdepth)
      .arg("-")
      .write_stdin(get_y4m_input())
      .assert()
      .success();
  }

  #[interpolate_test(low_bitdepth, false)]
  #[interpolate_test(high_bitdepth, true)]
  fn two_pass_bitrate_based(high_bitdepth: bool) {
    let outfile = get_tempfile_path("ivf");
    let passfile = get_tempfile_path("pass");

    get_common_cmd(&outfile, high_bitdepth)
      .arg("--first-pass")
      .arg(&passfile)
      .arg("-")
      .write_stdin(get_y4m_input())
      .assert()
      .success();

    get_common_cmd(&outfile, high_bitdepth)
      .arg("--second-pass")
      .arg(&passfile)
      .arg("-")
      .write_stdin(get_y4m_input())
      .assert()
      .success();
  }

  #[interpolate_test(low_bitdepth, false)]
  #[interpolate_test(high_bitdepth, true)]
  fn two_pass_bitrate_based_constrained(high_bitdepth: bool) {
    let outfile = get_tempfile_path("ivf");
    let passfile = get_tempfile_path("pass");

    get_common_cmd(&outfile, high_bitdepth)
      .args(["--reservoir-frame-delay", "14"])
      .arg("--first-pass")
      .arg(&passfile)
      .arg("-")
      .write_stdin(get_y4m_input())
      .assert()
      .success();

    get_common_cmd(&outfile, high_bitdepth)
      .args(["--reservoir-frame-delay", "14"])
      .arg("--second-pass")
      .arg(&passfile)
      .arg("-")
      .write_stdin(get_y4m_input())
      .assert()
      .success();
  }

  #[interpolate_test(low_bitdepth, false)]
  #[interpolate_test(high_bitdepth, true)]

  fn three_pass_bitrate_based(high_bitdepth: bool) {
    let outfile = get_tempfile_path("ivf");
    let pass1file = get_tempfile_path("pass1");
    let pass2file = get_tempfile_path("pass2");

    get_common_cmd(&outfile, high_bitdepth)
      .arg("--first-pass")
      .arg(&pass1file)
      .arg("-")
      .write_stdin(get_y4m_input())
      .assert()
      .success();

    get_common_cmd(&outfile, high_bitdepth)
      .arg("--second-pass")
      .arg(&pass1file)
      .arg("--first-pass")
      .arg(&pass2file)
      .arg("-")
      .write_stdin(get_y4m_input())
      .assert()
      .success();

    get_common_cmd(&outfile, high_bitdepth)
      .arg("--second-pass")
      .arg(&pass2file)
      .arg("-")
      .write_stdin(get_y4m_input())
      .assert()
      .success();
  }
}
