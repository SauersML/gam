//! `s(x, by=g)` with a factor `g` is a smooth of its own for each level.

use crate::common::{config, dataset, fit_standard, numbers, table};
use gam::StandardFitResult;
use gam::matrix::LinearOperator;
use gam::test_support::reference::rmse;
use gam::test_support::rng::TestRng;
use gam_solve::estimate::{SummaryBlockOffset, smooth_term_summary_rows};
use std::f64::consts::PI;
use std::ops::Range;

/// The fit at the given rows, less its mean there.
fn curve(fit: &StandardFitResult, rows: Range<usize>) -> Vec<f64> {
    let fitted = &fit.design.design.apply(&fit.fit.beta).to_vec()[rows];
    let mean = fitted.iter().sum::<f64>() / fitted.len() as f64;
    fitted.iter().map(|value| value - mean).collect()
}

/// The degrees of freedom of each smooth. The summary names the levels' constants before them.
fn spent(fit: &StandardFitResult) -> Vec<f64> {
    let rows = smooth_term_summary_rows(&fit.design, &fit.fit, SummaryBlockOffset::default());
    let constants = fit.design.random_effect_ranges.len();
    rows[constants..].iter().map(|row| row.edf).collect()
}

/// A line, a fast wave and nothing want strengths of their own. The rows of another level say no
/// more about a curve than how large the noise is, which all levels share.
///
/// All levels once shared one strength, and each was centered over all rows as well as over its
/// own, which took a function from it (#1427). Later the ridges of all lay on the first (#1476).
#[test]
fn each_level_has_the_smooth_of_a_fit_of_its_rows_alone_1427_1476() {
    const NOISE: f64 = 0.15;
    let truths: [(&str, fn(f64) -> f64); 3] =
        [("line", |x| 0.7 * x - 0.3), ("wave", |x| (5.0 * PI * x).sin()), ("nothing", |_| 0.0)];
    let gaussian = config("gaussian");
    for (seed, n) in [(424_242, 150), (909_090, 1000)] {
        let mut rng = TestRng::new(seed);
        let (mut x, mut y, mut levels) = (Vec::new(), Vec::new(), Vec::new());
        for (name, truth) in truths {
            for _ in 0..n {
                let at = rng.unit();
                x.push(at);
                y.push(truth(at) + NOISE * rng.normal());
                levels.push(name.to_string());
            }
        }
        let all = table(&[("x", numbers(&x)), ("g", levels), ("y", numbers(&y))]);
        let joint = fit_standard("y ~ s(x, by=g, k=10)", &all, &gaussian);
        // The constant, and for each level its own and nine of ten functions.
        assert_eq!(joint.fit.beta.len(), 1 + 3 * (1 + 9), "{n} rows for a level");
        let joint_spent = spent(&joint);
        assert_eq!(joint_spent.len(), 3, "a smooth for each level");
        for (level, (name, _)) in truths.iter().enumerate() {
            let rows = level * n..(level + 1) * n;
            let own = dataset(&[("x", &x[rows.clone()]), ("y", &y[rows.clone()])]);
            let alone = fit_standard("y ~ s(x, k=10)", &own, &gaussian);
            let (one, other) = (joint_spent[level], spent(&alone)[0]);
            let apart = rmse(&curve(&joint, rows), &curve(&alone, 0..n));
            let error = NOISE * (other.max(1.0) / n as f64).sqrt();
            let case = format!(
                "{name}, {n} rows: {one:.3} degrees of freedom and {other:.3} alone, \
                 {apart:.1e} apart with a standard error of {error:.1e}"
            );
            println!("{case}");
            assert!((one - other).abs() < 0.5 && apart < 0.5 * error, "{case}");
        }
    }
}
