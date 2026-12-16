use std::path::{Path, PathBuf};
use std::process::Command;

/// Path to the `gam` CLI binary for tests that shell out to it.
///
/// The CLI was peeled off the engine into the `crates/gam-cli` workspace member
/// (#1521). Cargo only injects `CARGO_BIN_EXE_<name>` for integration tests that
/// live in the *same* package as the `[[bin]]`, so the root `gam` package's
/// integration targets no longer receive `CARGO_BIN_EXE_gam` — `option_env!`
/// resolves to `None` at the call site and we must locate the binary at runtime.
///
/// The workspace shares one `target/` directory, and the CLI binary for a given
/// profile sits next to the test harness's own profile directory:
/// `target/<profile>/gam` alongside `target/<profile>/deps/<test>`. Deriving the
/// path from the running test's own executable therefore tracks whatever profile
/// the suite was built under (`debug`, `release`, or the quality suite's
/// `release-dev`) instead of hardcoding `debug`, which only ever existed for the
/// default `cargo test` runs and left the optimized quality job unable to spawn
/// the binary at all.
#[macro_export]
macro_rules! gam_binary {
    () => {
        $crate::cli_harness::resolve_gam_binary(option_env!("CARGO_BIN_EXE_gam"))
    };
}

/// Runtime resolver backing the [`gam_binary!`] macro. `compiled_in` is the
/// call site's compile-time `CARGO_BIN_EXE_gam`, honored only when it still
/// names an existing file (e.g. `gam-cli`'s own integration tests, which do
/// receive it because the `[[bin]]` lives in their package).
pub fn resolve_gam_binary(compiled_in: Option<&str>) -> PathBuf {
    // `CARGO_BIN_EXE_<name>` is an ABSOLUTE path baked in at compile time. Under
    // `cargo nextest archive` the compile happens in one job and the run happens
    // on a different runner that extracted the archive and never built
    // `target/<profile>/gam`, so the baked path names a file that does not exist
    // and every spawn fails with `NotFound`. Probing it first costs one
    // `is_file()` and loses nothing: the runtime resolution below finds the same
    // binary whenever the compile-time path is valid.
    if let Some(path) = compiled_in {
        let compiled = PathBuf::from(path);
        if compiled.is_file() {
            return compiled;
        }
    }

    // Preferred: the binary that matches the profile this test was built under.
    // current_exe() == target/<profile>/deps/<test-name>, so its grandparent is
    // the profile directory that also holds `gam`.
    if let Ok(exe) = std::env::current_exe() {
        if let Some(profile_dir) = exe.parent().and_then(Path::parent) {
            let candidate = profile_dir.join("gam");
            if candidate.is_file() {
                return candidate;
            }
        }
    }

    // Fallback: scan the well-known profile directories under the workspace
    // target dir and return the first that exists.
    // WORKSPACE root, not this crate's. `CARGO_MANIFEST_DIR` here is
    // `crates/gam-test-support`, so the previous form scanned
    // `crates/gam-test-support/target/{release-dev,release,debug}/gam` -- a
    // directory that cannot exist under a shared workspace target dir. The whole
    // fallback was dead, and the "hand back a concrete path so the spawn error
    // names it" line below then named a path nothing could ever have produced,
    // which is worse than naming nothing: it sends the reader to look in the
    // wrong tree.
    //
    // Two `parent()` hops reach the workspace root from `crates/<name>`. This is
    // a last resort: the `current_exe()` branch above finds the binary whenever
    // the tests were built in-tree, and that is the branch the archive lane
    // actually takes.
    //
    // Deliberately NOT reading `CARGO_TARGET_DIR`. A relocated target dir would make this
    // scan miss -- but `current_exe()` above is derived from where the test
    // binary REALLY IS, so it already handles relocation, and it handles it
    // without a hidden environment dependency. Env-gated behaviour in a resolver
    // is how you get a path that works on one machine and not another with no
    // diagnostic saying which.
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
