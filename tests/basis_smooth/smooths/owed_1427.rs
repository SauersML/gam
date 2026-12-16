//! Regression gates for #1427: `s(x, by=g)` with a factor `g` must act as one
//! independent smooth per level.
//!
//! It once recovered the group curves about 3 times worse than separate
//! `s(x)` fits at n = 300 and 16 times worse at n = 2000. Two defects:
//!
//! * All levels shared one smoothing parameter (044fb7596). The joint design is
//!   block-separable, so REML can only match the separate fits if each level
//!   has its own.
//! * Each level was centred twice, once against the pooled column moment and
//!   once against its own, which left k - 2 columns per level instead of k - 1.
//!
//! A later rebuild of the null-space ridges put every level's ridge in the
//! first level's coefficients (#1476, 1ea40395e).
//!
//! Each group draws its own `x`, so the level moments are not proportional to
//! the pooled one. On a shared grid the two centrings can coincide.

use crate::common::{config, dataset, eta_at, fit_standard};
use csv::StringRecord;
use faer::Side;
use gam::basis::PenaltySource;
use gam::data::EncodedDataset;
use gam::faer_ndarray::FaerEigh;
use gam::test_support::reference::rmse;
use gam::{StandardFitResult, encode_recordswith_inferred_schema, init_parallelism};
use ndarray::{Array2, Axis};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Uniform};
use std::f64::consts::{PI, TAU};

const K: usize = 10;

/// `n` draws of `x ~ U(0, 1)` and `y = truth(x) + N(0, sd)`.
fn draws(rng: &mut StdRng, n: usize, sd: f64, truth: impl Fn(f64) -> f64) -> Vec<(f64, f64)> {
    let unit = Uniform::new(0.0, 1.0).expect("uniform");
    let noise = Normal::new(0.0, sd).expect("normal");
    let draw = |_| {
        let x = unit.sample(rng);
        (x, truth(x) + noise.sample(rng))
    };
    (0..n).map(draw).collect()
}

/// Columns `x`, `g`, `y` with `n` rows per label, group by group.
fn grouped(
    seed: u64,
    labels: &[&str],
    n: usize,
    sd: f64,
    truth: fn(usize, f64) -> f64,
) -> EncodedDataset {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut rows = Vec::new();
    for (level, label) in labels.iter().enumerate() {
        for (x, y) in draws(&mut rng, n, sd, |x| truth(level, x)) {
            rows.push(StringRecord::from(vec![x.to_string(), label.to_string(), y.to_string()]));
        }
    }
    let headers = ["x", "g", "y"].map(String::from).to_vec();
    encode_recordswith_inferred_schema(headers, rows).expect("encode grouped data")
}

/// λ coordinates owned by smooths. The factor's main effect is a penalized
/// block with a λ of its own, which says nothing about the level smooths.
fn smooth_lambdas(fit: &StandardFitResult) -> usize {
    let design = &fit.design;
    let smooth: usize =
        design.smooth.terms.iter().map(|term| term.active_penalties.len()).sum();
    assert_eq!(
        fit.fit.lambdas.len(),
        design.leading_penalty_blocks_before_smooth() + smooth,
        "every λ must belong to a leading ridge or to a smooth penalty"
    );
    smooth
}

/// The ridge of each level term must charge that term's own bending null space:
/// its rank is the bending nullity, and restricted to that null space it is
/// nondegenerate. A ridge built in another level's block is zero there. The
/// ridge need not annihilate the bending penalty, because it is charged along
/// the mean slope.
fn assert_ridge_charges_its_own_level(fit: &StandardFitResult) {
    for (level, term) in fit.design.smooth.terms.iter().enumerate() {
        let of = |wanted: fn(&PenaltySource) -> bool| {
            let mut found = term.active_penalties.iter().filter(|p| wanted(&p.info.source));
            let (first, more) = (found.next(), found.next());
            assert!(more.is_none(), "level {level} carries a penalty twice");
            first.unwrap_or_else(|| panic!("level {level} lacks its bend penalty or its ridge"))
        };
        let bend = of(|source| matches!(source, PenaltySource::Primary));
        let ridge = &of(|source| matches!(source, PenaltySource::DoublePenaltyNullspace)).matrix;
        assert!(bend.nullity > 0, "level {level}: the bend penalty has no null space");

        let (values, vectors) = bend.matrix.eigh(Side::Lower).expect("bend spectrum");
        let mut order: Vec<usize> = (0..values.len()).collect();
        order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
        let null: Array2<f64> = vectors.select(Axis(1), &order[..bend.nullity]);
        let (charged, _) = ridge.eigh(Side::Lower).expect("ridge spectrum");
        // The rounding band of the decomposition, p ε ‖R‖.
        let norm = charged.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        let band = values.len() as f64 * f64::EPSILON * norm;
        assert_eq!(
            charged.iter().filter(|&&v| v > band).count(),
            bend.nullity,
            "level {level}: the ridge rank is not the bending nullity"
        );
        let (restricted, _) = null.t().dot(&ridge.dot(&null)).eigh(Side::Lower).expect("spectrum");
        let least = restricted.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(
            least > band,
            "level {level}: the ridge misses its own bending null space ({least:.3e} against \
             {band:.3e}), so it was built in another level's block (#1476)"
        );
    }
}

#[test]
fn factor_by_builds_an_independent_smooth_per_level_1427() {
    init_parallelism();
    let truth = |level: usize, x: f64| match level {
        0 => (TAU * x).sin(),
        1 => (TAU * x).cos(),
        _ => 4.0 * (x - 0.5) * (x - 0.5),
    };
    let gaussian = config("gaussian");
    let by = format!("y ~ s(x, by=g, k={K})");
    let two = grouped(1427, &["a", "b"], 200, 0.1, truth);
    let three = grouped(1427, &["a", "b", "c"], 200, 0.1, truth);

    // Taken from a fit without `by`, so the count holds for one or two penalties
    // per smooth. That fit uses two groups because a one-level factor is refused.
    let single = smooth_lambdas(&fit_standard(&format!("y ~ s(x, k={K})"), &two, &gaussian));
    assert!(single >= 1);
    for (levels, data) in [(2, &two), (3, &three)] {
        let fit = fit_standard(&by, data, &gaussian);
        assert_eq!(
            smooth_lambdas(&fit),
            single * levels,
            "{levels} levels must have {levels} times the λ of one smooth, not a shared set"
        );

        let main: Vec<usize> = fit
            .design
            .random_effect_ranges
            .iter()
            .filter(|(name, _)| name == "g")
            .map(|(_, range)| range.len())
            .collect();
        assert_eq!(main, [levels], "the factor's main effect has one offset column per level");
        assert_eq!(
            fit.fit.beta_flat().len(),
            fit.design.intercept_range.len() + levels + levels * (K - 1),
            "each level smooth keeps k - 1 columns; centring twice leaves k - 2"
        );

        assert_eq!(fit.design.smooth.terms.len(), levels, "one smooth term per level");
        assert_ridge_charges_its_own_level(&fit);
    }
}

/// Group `a` is nearly linear and wants a large λ, group `b` is a fast sinusoid
/// and wants a small one, so no shared λ serves both. The defect grew with n,
/// so the joint fit is held to the separate fits at both sizes in the report.
#[test]
fn factor_by_recovers_per_group_like_independent_fits_1427() {
    init_parallelism();
    let truth = |level: usize, x: f64| match level {
        0 => 0.7 * x - 0.3,
        _ => (5.0 * PI * x).sin(),
    };
    let gaussian = config("gaussian");
    let grid: Vec<f64> = (0..200).map(|j| j as f64 / 199.0).collect();
    for (seed, n) in [(424_242, 150), (909_090, 1000)] {
        let data = grouped(seed, &["a", "b"], n, 0.15, truth);
        let columns = data.column_map();
        let (x, g) = (columns["x"], columns["g"]);
        let joint = fit_standard(&format!("y ~ s(x, by=g, k={K})"), &data, &gaussian);
        for level in 0..2 {
            let mut rng = StdRng::seed_from_u64(seed + level as u64 + 1);
            let (alone_x, alone_y): (Vec<f64>, Vec<f64>) =
                draws(&mut rng, n, 0.15, |x| truth(level, x)).into_iter().unzip();
            let alone = fit_standard(
                &format!("y ~ s(x, k={K})"),
                &dataset(&[("x", &alone_x), ("y", &alone_y)]),
                &gaussian,
            );
            let want: Vec<f64> = grid.iter().map(|&x| truth(level, x)).collect();
            let alone = rmse(&eta_at(&alone, 2, &[(0, &grid)]), &want);
            assert!(alone < 0.5, "n={n} level {level}: the separate fit misses the truth: {alone}");

            // Rows come group by group, so row `level * n` holds the level's code.
            let code = vec![data.values[[level * n, g]]; grid.len()];
            let eta = eta_at(&joint, 3, &[(x, &grid), (g, &code)]);
            // The joint fit shares one intercept, so score the curve, not its offset.
            let offset = eta.iter().zip(&want).map(|(e, w)| e - w).sum::<f64>() / eta.len() as f64;
            let curve: Vec<f64> = eta.iter().map(|e| e - offset).collect();
            let joint = rmse(&curve, &want);
            assert!(
                joint < 2.5 * alone,
                "n={n} level {level}: RMSE {joint:.4} in the joint fit, {alone:.4} alone; a \
                 shared λ gave 3 times at n = 300 and 16 times at n = 2000 (#1427)"
            );
        }
    }
}
