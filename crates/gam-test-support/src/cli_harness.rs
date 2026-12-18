use std::path::{Path, PathBuf};
use std::process::Command;

/// Path to the `gam` program for tests that run it.
///
/// Cargo gives `CARGO_BIN_EXE_gam` only to the integration tests of gam-cli, the package of the
/// program. For all others `option_env!` is `None` here, and [`resolve_gam_binary`] finds the
/// program at run time.
#[macro_export]
macro_rules! gam_binary {
    () => {
        $crate::cli_harness::resolve_gam_binary(option_env!("CARGO_BIN_EXE_gam"))
    };
}

/// Behind [`gam_binary!`]. `compiled_in` is the caller's `CARGO_BIN_EXE_gam`.
pub fn resolve_gam_binary(compiled_in: Option<&str>) -> PathBuf {
    // The path is absolute and fixed at compile time. `cargo nextest archive` compiles on one
    // machine and runs on another, where it names no file.
    if let Some(path) = compiled_in {
        let compiled = PathBuf::from(path);
        if compiled.is_file() {
            return compiled;
        }
    }

    // The program of the profile this test was built under: the test is
    // `target/<profile>/deps/<test>`, wherever `target` was moved to.
    if let Ok(exe) = std::env::current_exe() {
        if let Some(profile_dir) = exe.parent().and_then(Path::parent) {
            let candidate = profile_dir.join("gam");
            if candidate.is_file() {
                return candidate;
            }
        }
    }

    // The program may be built under another profile than the test. The two `parent()` hops lead
    // from `crates/gam-test-support` to the workspace. `CARGO_TARGET_DIR` is not read: what a
    // test runs may not depend on the environment.
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let target = manifest
        .parent()
        .and_then(Path::parent)
        .map(|workspace_root| workspace_root.join("target"))
        .unwrap_or_else(|| manifest.join("target"));
    for profile in ["release-dev", "release", "debug"] {
        let candidate = target.join(profile).join("gam");
        if candidate.is_file() {
            return candidate;
        }
    }

    // Nothing found: hand back a concrete path so the spawn error names it.
    target.join("release-dev").join("gam")
}

pub fn run_or_panic(mut command: Command, label: &str) {
    let output = command
        .output()
        // SAFETY: test-support helper intentionally panics with command context
        // when the child process cannot even be spawned.
        .unwrap_or_else(|err| panic!("failed to spawn `{label}`: {err}"));
    assert!(
        output.status.success(),
        "`{label}` failed with status {}\n--- stdout ---\n{}\n--- stderr ---\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

pub fn run_capture_or_panic(mut command: Command, label: &str) -> String {
    let output = command
        .output()
        // SAFETY: test-support helper intentionally panics with command context
        // when the child process cannot even be spawned.
        .unwrap_or_else(|err| panic!("failed to spawn `{label}`: {err}"));
    if !output.status.success() {
        // SAFETY: test-support helper intentionally panics with captured child
        // output so failed CLI invocations preserve the relevant diagnostics.
        panic!(
            "`{label}` failed with status {}\n--- stdout ---\n{}\n--- stderr ---\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let mut combined = String::from_utf8_lossy(&output.stdout).into_owned();
    combined.push_str(&String::from_utf8_lossy(&output.stderr));
    combined
}

pub fn write_predict_csv_rows<const N: usize, I>(path: &Path, header: [&str; N], rows: I)
where
    I: IntoIterator<Item = [String; N]>,
{
    let mut writer = csv::Writer::from_path(path).expect("create predict csv");
    writer.write_record(header).expect("write header");
    for row in rows {
        writer
            .write_record(row.iter().map(String::as_str))
            .expect("write predict row");
    }
    writer.flush().expect("flush predict csv");
}

/// Read the response-scale point column of a `gam predict` CSV, whichever
/// schema the model class wrote: `posterior_mean` (the standard
/// estimand-explicit schema, #2785), else the class-specific `mean`, else the
/// bare `eta` of a link-scale-only writer.
pub fn read_prediction_means(path: &Path) -> Vec<f64> {
    let mut reader = csv::Reader::from_path(path).expect("open predictions csv");
    let headers = reader.headers().expect("predict csv headers").clone();
    let mean_idx = ["posterior_mean", "mean", "eta"]
        .iter()
        .find_map(|name| headers.iter().position(|h| h == *name))
        .unwrap_or_else(|| {
            // SAFETY: test-support helper intentionally panics with header context
            panic!(
                "predict csv has none of `posterior_mean`, `mean` or `eta` columns: {headers:?}"
            )
        });
    reader
        .records()
        .map(|rec| {
            let rec = rec.expect("predict csv row");
            rec[mean_idx]
                .parse::<f64>()
                // SAFETY: test-support helper intentionally panics with cell context
                .unwrap_or_else(|error| {
                    panic!("non-numeric prediction {:?}: {error}", &rec[mean_idx])
                })
        })
        .collect()
}

pub fn fit_then_predict_gaussian(
    train_path: &Path,
    formula: &str,
    model_path: &Path,
    predict_path: &Path,
    out_path: &Path,
) -> Vec<f64> {
    let mut fit_cmd = Command::new(crate::gam_binary!());
    fit_cmd
        .arg("fit")
        .arg(train_path)
        .arg(formula)
        .args(["--family", "gaussian"])
        .arg("--out")
        .arg(model_path);
    run_or_panic(fit_cmd, &format!("gam fit {formula}"));
    assert!(model_path.is_file(), "gam fit did not write {model_path:?}");

    let mut predict_cmd = Command::new(crate::gam_binary!());
    predict_cmd
        .arg("predict")
        .arg(model_path)
        .arg(predict_path)
        .arg("--out")
        .arg(out_path);
    run_or_panic(predict_cmd, "gam predict");

    read_prediction_means(out_path)
}
