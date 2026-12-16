//! Regression gates for #1477 and #1476: a double-penalty P-spline must
//! recover the mean, for Tweedie as for Gaussian, up to the right boundary.
//!
//! Two defects met in the Tweedie, double-penalty cell.
//!
//! * The null-space ridge was built as the projector onto `null(S)` in the raw
//!   B-spline chart and then carried through the sum-to-zero constraint `Z`. A
//!   congruence does not commute with that projector, so the ridge gained a
//!   second eigendirection of size about 0.148 (k = 10, order 2) in the range
//!   of the bend penalty and penalized a genuine curvature mode. It is now
//!   built from `null(S_c)` of the constrained penalty (26ab264e3).
//! * The non-Gaussian path kept a symmetric log-λ cap and a select-out prior
//!   on the null space, which over-shrank a supported linear trend and pulled
//!   the bend coordinate off its REML optimum.
//!
//! The fit then ran about 2.4 times too high at x = 1, with an RMSE about
//! twice that of the `cr` basis or of the single penalty on the same data,
//! and on hard seeds a certified fit used nearly the whole basis (#1426).
//! Every reference here is gam's own fit of the same data or the known truth.

use crate::common::{config, dataset, eta_at};
use faer::Side;
use gam::basis::PenaltySource;
use gam::data::EncodedDataset;
use gam::faer_ndarray::FaerEigh;
use gam::smooth::{TermCollectionSpec, build_term_collection_design};
use gam::test_support::reference::rmse;
use gam::test_support::rng::{Distributions, TestRng};
use gam::{FitResult, fit_from_formula, init_parallelism};
use ndarray::Array2;
use std::f64::consts::PI;

const N: usize = 600;
const PHI: f64 = 0.6;
const GAUSS_SIGMA: f64 = 0.35;
const TWEEDIE: &str = "tweedie(p=1.5)";
const DOUBLE: &str = "bs=\"ps\", k=10, double_penalty=true";
const SINGLE: &str = "bs=\"ps\", k=10, double_penalty=false";

/// A sinusoid on the log scale, large enough to surface the boundary bias, with
/// a supported linear component. Its value at x = 1 is a benign exp(0.4).
fn truth_mean(x: f64) -> f64 {
    ((0.9 * (2.0 * PI * x).sin()) + 0.4).exp()
}

struct Recovery {
    edf: f64,
    rmse: f64,
    /// Fitted over true mean at x = 1.
    end_ratio: f64,
    /// `(S_c, P)`, the constrained bend penalty and its null-space ridge.
    penalties: Option<(Array2<f64>, Array2<f64>)>,
}

/// Fit `y ~ s(x, <smooth>)` to the seed's data and score the mean on [0, 1].
fn recover(family: &str, smooth: &str, seed: u64) -> Recovery {
    let mut rng = TestRng::new(seed);
    let (x, y): (Vec<f64>, Vec<f64>) = (0..N)
        .map(|_| {
            let x = rng.unit();
            let mu = truth_mean(x);
            let y = if family == TWEEDIE {
                rng.tweedie(mu, 1.5, PHI)
            } else {
                mu + GAUSS_SIGMA * rng.normal()
            };
            (x, y)
        })
        .unzip();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let grid: Vec<f64> = (0..101).map(|i| i as f64 / 100.0).collect();
    let formula = format!("y ~ s(x, {smooth})");
    let (edf, eta, penalties) = match fit_from_formula(&formula, &data, &config(family)) {
        Ok(FitResult::Standard(fit)) => (
            fit.fit.edf_total().expect("edf_total"),
            eta_at(&fit, 2, &[(0, &grid)]),
            (smooth == DOUBLE).then(|| constrained_penalties(&data, &fit.resolvedspec)),
        ),
        // The Gaussian single-penalty cubic smooth is the shape the state-space
        // scan solves exactly (#1030). The scan has no null-space ridge, so a
        // double-penalty fit must never arrive here.
        Ok(FitResult::SplineScan(scan)) => {
            assert_eq!(smooth, SINGLE, "the spline scan would drop the null-space ridge");
            let mean = |&x: &f64| scan.predict(x).expect("spline-scan prediction").0;
            (scan.edf(), grid.iter().map(mean).collect(), None)
        }
        Ok(_) => panic!("`{formula}` ({family}) returned neither a standard fit nor a scan"),
        Err(error) => panic!("`{formula}` ({family}) failed on seed {seed}: {error:?}"),
    };
    let mean: Vec<f64> = match family {
        TWEEDIE => eta.iter().map(|e| e.exp()).collect(),
        _ => eta,
    };
    let truth: Vec<f64> = grid.iter().map(|&x| truth_mean(x)).collect();
    let recovery = Recovery {
        edf,
        rmse: rmse(&mean, &truth),
        end_ratio: mean[100] / truth[100],
        penalties,
    };
    eprintln!(
        "[#1477] {family} s(x, {smooth}) seed={seed} rmse={:.4} edf={edf:.2} end ratio={:.3}",
        recovery.rmse, recovery.end_ratio
    );
    // The defect shipped about 2.4 at the right boundary; recovery sits near 1.
    if smooth != "bs=\"cr\", k=10" {
        assert!(
            recovery.end_ratio > 0.55 && recovery.end_ratio < 1.6,
            "{family} s(x, {smooth}) seed {seed}: fitted over true mean at x = 1 is {:.3} (#1477)",
            recovery.end_ratio
        );
    }
    recovery
}

fn constrained_penalties(
    data: &EncodedDataset,
    spec: &TermCollectionSpec,
) -> (Array2<f64>, Array2<f64>) {
    let design = build_term_collection_design(data.values.view(), spec).expect("training design");
    let only = |wanted: fn(&PenaltySource) -> bool| {
        let blocks: Vec<_> = design
            .penalties
            .iter()
            .zip(design.penaltyinfo.iter())
            .filter(|(_, info)| wanted(&info.penalty.source))
            .map(|(block, _)| block.local.clone())
            .collect();
        assert_eq!(blocks.len(), 1, "s(x) must carry one bend penalty and one ridge");
        blocks[0].clone()
    };
    let bend = only(|source| matches!(source, PenaltySource::Primary));
    let ridge = only(|source| matches!(source, PenaltySource::DoublePenaltyNullspace));
    assert_eq!(bend.dim(), ridge.dim(), "both penalties must share the constrained chart");
    (bend, ridge)
}

fn symmetric_rank(m: &Array2<f64>) -> usize {
    let (values, _) = m.eigh(Side::Lower).expect("penalty spectrum");
    let largest = values.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    values.iter().filter(|v| v.abs() > 1e-9 * largest).count()
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// Three tenths of the range of the true mean: the defect's median RMSE was
/// about 0.47, and a recovered fit lands far below this.
fn rmse_bar() -> f64 {
    0.30 * (truth_mean(0.25) - truth_mean(0.75))
}

/// The default `ps` smooth recovers the Tweedie mean as well as the `cr` basis
/// does on the same data. The defect was worse on 7 of 8 seeds.
#[test]
fn tweedie_default_ps_smooth_recovers_unbiased_mean_no_boundary_blowup_1477() {
    init_parallelism();
    let mut worse = 0;
    let (mut ps_all, mut cr_all) = (Vec::new(), Vec::new());
    for seed in 481001..=481006 {
        let ps = recover(TWEEDIE, "bs=\"ps\", k=10", seed).rmse;
        let cr = recover(TWEEDIE, "bs=\"cr\", k=10", seed).rmse;
        assert!(ps <= 1.8 * cr + 1e-9, "seed {seed}: ps RMSE {ps:.4} against cr {cr:.4} (#1477)");
        worse += usize::from(ps > cr);
        ps_all.push(ps);
        cr_all.push(cr);
    }
    let (ps, cr) = (median(ps_all), median(cr_all));
    assert!(ps <= rmse_bar(), "median ps RMSE {ps:.4} exceeds {:.4} (#1477)", rmse_bar());
    assert!(ps <= 1.40 * cr + 1e-9, "median RMSE: ps {ps:.4} against cr {cr:.4} (#1477)");
    assert!(worse <= 3, "ps is worse than cr on {worse} of 6 seeds (#1477)");
}

/// The double and the single penalty differ only in the null-space ridge, so
/// with a supported linear trend they must recover the Tweedie mean alike.
#[test]
fn tweedie_default_double_penalty_matches_single_penalty_no_overshrink_1477() {
    init_parallelism();
    let mut worse = 0;
    for seed in [481001, 481003, 481004, 481007, 481011] {
        let double = recover(TWEEDIE, DOUBLE, seed);
        let single = recover(TWEEDIE, SINGLE, seed);
        assert!(
            double.rmse <= 1.5 * single.rmse + 1e-9,
            "seed {seed}: RMSE {:.4} with the ridge, {:.4} without: the ridge over-shrinks a \
             supported trend (#1477)",
            double.rmse,
            single.rmse
        );
        assert!(
            double.edf <= single.edf + 1.5 && double.edf < 8.5,
            "seed {seed}: EDF {:.2} with the ridge, {:.2} without: a certified overfit of nearly \
             the whole basis (#1426)",
            double.edf,
            single.edf
        );
        worse += usize::from(double.rmse > single.rmse);
    }
    assert!(worse <= 2, "the ridge makes the fit worse on {worse} of 5 seeds (#1477)");
}

/// Family by penalty, because the defect showed in one cell only and the other
/// three hid it. Each double-penalty fit is also held to the ridge contract
/// itself: one penalized direction per null direction of `S_c`, together
/// charging the whole chart. `S_c P = 0` is not asserted, because the ridge
/// charges the mean slope (#1561), which a curvature mode can carry.
#[test]
fn double_penalty_ridge_holds_across_family_and_penalty_1477_1476() {
    init_parallelism();
    for family in ["gaussian", TWEEDIE] {
        for smooth in [SINGLE, DOUBLE] {
            let mut errors = Vec::new();
            for seed in 771001..=771005 {
                let cell = recover(family, smooth, seed);
                errors.push(cell.rmse);
                let Some((bend, ridge)) = &cell.penalties else {
                    continue;
                };
                let nullity = bend.nrows() - symmetric_rank(bend);
                assert!(nullity >= 1, "{family} seed {seed}: the bend penalty has no null space");
                assert_eq!(
                    symmetric_rank(ridge),
                    nullity,
                    "{family} seed {seed}: the ridge must penalize one direction per null \
                     direction; the raw-chart ridge had rank 2 here (#1476)"
                );
                assert_eq!(
                    symmetric_rank(&(bend + ridge)),
                    bend.nrows(),
                    "{family} seed {seed}: the ridge misses the null function of S_c (#1476)"
                );
                assert!(
                    cell.edf >= 2.5,
                    "{family} seed {seed}: total EDF {:.2}, the smooth collapsed (#1476)",
                    cell.edf
                );
            }
            let error = median(errors);
            assert!(
                error <= rmse_bar(),
                "{family} s(x, {smooth}): median RMSE {error:.4} exceeds {:.4}",
                rmse_bar()
            );
        }
    }
}
