//! `gam fit` keeps the defaults it chose to itself, and `gam fit -v` names them.

use std::process::Command;

/// Fit a yes/no response, whose coding is such a default, and return stderr.
fn fit_stderr(flags: &[&str]) -> String {
    let folder = tempfile::tempdir().expect("temp folder");
    let data = folder.path().join("train.csv");
    let rows: String = (0..60)
        .map(|i| {
            let answer = if (i * 7) % 60 < i { "yes" } else { "no" };
            format!("{},{answer}\n", f64::from(i) / 59.0)
        })
        .collect();
    std::fs::write(&data, format!("x,y\n{rows}")).expect("write the table");
    let output = Command::new(gam_test_support::gam_binary!())
        .arg("fit")
        .arg(&data)
        .arg("y ~ x")
        .args(["--family", "binomial"])
        .args(flags)
        .arg("--out")
        .arg(folder.path().join("model.gam"))
        .output()
        .expect("spawn gam fit");
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(output.status.success(), "gam fit failed: {stderr}");
    stderr
}

#[test]
fn verbose_fit_names_the_defaults_it_chose() {
    let note = "the binomial fit models P(y = 'yes')";
    let verbose = fit_stderr(&["-v"]);
    assert!(verbose.contains(note), "{verbose}");
    let quiet = fit_stderr(&[]);
    assert!(!quiet.contains(note), "{quiet}");
}
