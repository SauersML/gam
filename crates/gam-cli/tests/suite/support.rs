//! What the tests of the `gam` program share: a directory to run it in, and its tables.

use gam::inference::model::FittedModel;
use std::path::PathBuf;
use std::process::Command;

/// The path of a file in `tests/fixtures`.
pub(crate) fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

/// Standard normal draws from a fixed linear congruential stream.
pub(crate) fn normal_draws(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed;
    let mut uniform = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    };
    move || {
        let (radius, angle) = (uniform(), uniform());
        (-2.0 * radius.ln()).sqrt() * (2.0 * std::f64::consts::PI * angle).cos()
    }
}

/// Six subjects that enter late: the first entry is at 10 and the median exit at 80.
pub(crate) const SUBJECTS: &str = "entry,exit,event,x\n10,15,1,-0.8\n20,35,0,0.4\n40,60,1,-0.2\n\
                                   80,100,0,0.7\n120,150,1,0.1\n160,220,1,-0.5\n";

/// What one run of `gam` printed, and its exit code.
pub(crate) struct Ran {
    pub(crate) code: Option<i32>,
    pub(crate) stdout: String,
    pub(crate) stderr: String,
}

/// A directory of its own in which a test runs `gam`: a relative name in the arguments is a file there.
pub(crate) struct Scratch(tempfile::TempDir);

impl Scratch {
    pub(crate) fn new() -> Self {
        Self(tempfile::tempdir().expect("scratch directory"))
    }

    pub(crate) fn path(&self, name: &str) -> PathBuf {
        self.0.path().join(name)
    }

    pub(crate) fn write(&self, name: &str, text: &str) {
        std::fs::write(self.path(name), text).expect("write a scratch file");
    }

    /// Writes `request.json`, a fit request with this formula and configuration.
    pub(crate) fn write_request(&self, formula: &str, config: serde_json::Value) {
        let document = serde_json::json!({
            "schema": "gam.fit-request",
            "schema_version": 1,
            "formula": formula,
            "config": config,
        });
        self.write("request.json", &document.to_string());
    }

    /// Fits `train.csv` as a request document asks, and loads `model.gam`.
    pub(crate) fn fit_request(&self, formula: &str, config: serde_json::Value) -> FittedModel {
        self.write_request(formula, config);
        self.gam(&["fit", "train.csv", "--request", "request.json", "--out", "model.gam"]);
        self.model()
    }

    /// The model saved in `model.gam`.
    pub(crate) fn model(&self) -> FittedModel {
        FittedModel::load_from_path(&self.path("model.gam")).expect("load the model")
    }

    pub(crate) fn read(&self, name: &str) -> String {
        std::fs::read_to_string(self.path(name))
            .unwrap_or_else(|error| panic!("read {name}: {error}"))
    }

    pub(crate) fn run(&self, args: &[&str]) -> Ran {
        let output = Command::new(gam_test_support::gam_binary!())
            .current_dir(self.0.path())
            .args(args)
            .output()
            .expect("start gam");
        Ran {
            code: output.status.code(),
            stdout: String::from_utf8(output.stdout).expect("gam prints UTF-8"),
            stderr: String::from_utf8(output.stderr).expect("gam prints UTF-8"),
        }
    }

    /// A run that has to succeed.
    pub(crate) fn gam(&self, args: &[&str]) -> Ran {
        let ran = self.run(args);
        assert_eq!(ran.code, Some(0), "gam {args:?}\n{}\n{}", ran.stdout, ran.stderr);
        ran
    }

    /// The error text of a run that has to fail, and not by a panic.
    pub(crate) fn refused(&self, args: &[&str]) -> String {
        let ran = self.run(args);
        let failed = !matches!(ran.code, None | Some(0 | 101));
        assert!(failed, "gam {args:?} ended with {:?}\n{}\n{}", ran.code, ran.stdout, ran.stderr);
        ran.stderr
    }

    /// The error text of a run that has to be refused as `category`.
    pub(crate) fn refusal(&self, args: &[&str], category: gam::ErrorCategory) -> String {
        let ran = self.run(args);
        let expected = Some(i32::from(category.exit_code()));
        assert_eq!(ran.code, expected, "gam {args:?}\n{}\n{}", ran.stdout, ran.stderr);
        ran.stderr
    }

    /// The header and the rows of a CSV file.
    pub(crate) fn table(&self, name: &str) -> (Vec<String>, Vec<csv::StringRecord>) {
        let mut reader = csv::Reader::from_path(self.path(name))
            .unwrap_or_else(|error| panic!("open {name}: {error}"));
        let header = reader.headers().expect("a header row").iter().map(str::to_string).collect();
        let rows = reader.records().collect::<Result<Vec<_>, _>>().expect("rows of equal length");
        (header, rows)
    }

    /// The numbers in one column of a CSV file.
    pub(crate) fn column(&self, table: &str, name: &str) -> Vec<f64> {
        let (header, rows) = self.table(table);
        let index = header
            .iter()
            .position(|column| column == name)
            .unwrap_or_else(|| panic!("{table} has no column {name}: {header:?}"));
        rows.iter()
            .map(|row| {
                let cell = &row[index];
                cell.parse().unwrap_or_else(|error| panic!("{name} holds {cell:?}: {error}"))
            })
            .collect()
    }
}
