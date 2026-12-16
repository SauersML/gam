//! Error measures of the recovery tests, and a runner for the one comparison
//! with R that needs Rust types. All other comparisons with outside software
//! are in tests/quality, in Python.

use std::collections::BTreeMap;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

/// What the R body handed back through `emit(key, values)`.
pub struct ReferenceResult(BTreeMap<String, Vec<f64>>);

impl ReferenceResult {
    pub fn scalar(&self, key: &str) -> f64 {
        let values = self.vector(key);
        assert_eq!(values.len(), 1, "{key} is not a single value");
        values[0]
    }

    pub fn vector(&self, key: &str) -> &[f64] {
        let missing = format!("R emitted no {key}, only {:?}", self.0.keys());
        self.0.get(key).expect(&missing)
    }
}

/// A column of the data frame `df` that the R body sees.
pub struct Column<'a> {
    pub name: &'a str,
    pub data: &'a [f64],
}

impl<'a> Column<'a> {
    pub fn new(name: &'a str, data: &'a [f64]) -> Self {
        Self { name, data }
    }
}

const PREAMBLE: &str = r#"args <- commandArgs(trailingOnly = TRUE)
df <- read.csv(args[1])
emit <- function(key, x)
  cat(key, ":", paste(format(as.numeric(x), digits = 17), collapse = " "), "\n", sep = "", file = args[2], append = TRUE)
"#;

/// Run `body` in R with the columns, all of one length, as `df`. Any failure of
/// R fails the test. The message starts with `REFERENCE_ENV_MISSING` when R or
/// a package is not installed, because then nothing was measured.
pub fn run_r(columns: &[Column<'_>], body: &str) -> ReferenceResult {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "gam_reference_{}_{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("create the scratch directory");
    let [script, data, out] = ["script.R", "data.csv", "out.txt"].map(|name| dir.join(name));

    let rows = columns[0].data.len();
    assert!(columns.iter().all(|column| column.data.len() == rows));
    let line = |cells: Vec<String>| cells.join(",") + "\n";
    let mut csv = line(columns.iter().map(|c| c.name.to_string()).collect());
    for row in 0..rows {
        csv += &line(
            columns
                .iter()
                .map(|c| format!("{:e}", c.data[row]))
                .collect(),
        );
    }
    std::fs::write(&data, csv).expect("write the data");
    std::fs::write(&script, format!("{PREAMBLE}{body}\n")).expect("write the script");

    let run = Command::new("Rscript")
        .arg("--vanilla")
        .args([&script, &data, &out])
        .output()
        .expect("REFERENCE_ENV_MISSING: cannot start Rscript");
    let stderr = String::from_utf8_lossy(&run.stderr);
    let missing = if stderr.contains("there is no package called") {
        "REFERENCE_ENV_MISSING: "
    } else {
        ""
    };
    assert!(run.status.success(), "{missing}R failed:\n{stderr}");

    let text = std::fs::read_to_string(&out).expect("R emitted nothing");
    let parse = |token: &str| {
        token
            .parse()
            .expect("R emitted something other than a number")
    };
    let values = text
        .lines()
        .map(|line| line.split_once(':').expect("a key"))
        .map(|(key, rest)| {
            (
                key.to_string(),
                rest.split_whitespace().map(parse).collect(),
            )
        })
        .collect();
    std::fs::remove_dir_all(&dir).expect("remove the scratch directory");
    ReferenceResult(values)
}

/// Relative L2 distance `||a - b|| / max(||b||, eps)` — the natural
/// scale-free measure of how closely a fitted function tracks a reference
/// function evaluated on the same grid.
pub fn relative_l2(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "relative_l2 length mismatch");
    let num: f64 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f64 = b.iter().map(|y| y * y).sum();
    (num / den.max(1e-300)).sqrt()
}

/// Root-mean-square difference between two equal-length vectors.
pub fn rmse(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "rmse length mismatch");
    let s: f64 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    (s / a.len().max(1) as f64).sqrt()
}

/// Maximum absolute difference between two equal-length vectors.
pub fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "max_abs_diff length mismatch");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// Pearson correlation between two equal-length vectors.
pub fn pearson(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "pearson length mismatch");
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let mut sab = 0.0;
    let mut saa = 0.0;
    let mut sbb = 0.0;
    for (x, y) in a.iter().zip(b) {
        let da = x - ma;
        let db = y - mb;
        sab += da * db;
        saa += da * da;
        sbb += db * db;
    }
    sab / (saa.sqrt() * sbb.sqrt()).max(1e-300)
}
