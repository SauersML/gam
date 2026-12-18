//! The estimated law of a score: what every row gives to its nodes, how they move with the scores
//! and with the weights, and what both do to the second stage. Everything is held to differences of
//! the builder that a fit uses.

use super::*;
use crate::bms::bernoulli_marginal_link_map;
use crate::bms::gradient_paths::empirical_intercept;
use crate::probability::signed_probit_logcdf_and_mills_ratio;
use gam_problem::{InverseLink, StandardLink};
use gam_test_support::rng::TestRng;
use ndarray::{Axis, array, s};

fn law_of(zeta: &Array1<f64>, weights: &Array1<f64>, nodes: usize) -> EmpiricalZGridBuild {
    build_empirical_z_grid_with_alpha(zeta.view(), weights.view(), nodes, "a test").expect("a law")
}

const NODES: usize = 5;

/// Twelve scores for five nodes. The fourth row weighs more than two bins hold, so it fills parts
/// of three, and the fifth weighs nothing.
fn sample() -> (Array1<f64>, Array1<f64>) {
    (
        array![-1.83, -1.10, -0.74, -0.31, -0.05, 0.17, 0.42, 0.68, 0.95, 1.31, 1.77, 2.40],
        array![0.7, 1.2, 0.9, 6.0, 0.0, 1.1, 0.8, 1.4, 0.6, 0.9, 0.7, 0.6],
    )
}

/// The law of six rows of the same weight, two of them tied at 0.5.
fn tied(nodes: usize) -> EmpiricalZGridBuild {
    law_of(&array![-2.0, -1.0, 0.5, 0.5, 1.0, 2.0], &Array1::ones(6), nodes)
}

#[test]
fn a_row_gives_all_its_weight_and_a_node_keeps_what_it_got_2484() {
    let (zeta, weights) = sample();
    let law = law_of(&zeta, &weights, NODES);
    assert!(law.standardization_sd.is_some());
    let (mut given, mut got) = (vec![0.0; zeta.len()], vec![0.0; NODES]);
    for &(node, row, mass) in &law.alpha {
        given[row] += mass;
        got[node] += mass;
    }
    for (sum, want) in given.iter().zip(&weights).chain(got.iter().zip(&law.bin_mass)) {
        assert!((sum - want).abs() <= 1e-12 * (1.0 + want), "{sum} of {want}");
    }
    assert!(law.alpha.iter().filter(|&&(_, row, _)| row == 3).count() > 2);
}

/// The nodes are standardized, so they stay where they are when all scores are shifted or stretched
/// together: `D·1 = 0` and `D·ζ = 0`. A row without weight moves none of them.
#[test]
fn the_nodes_follow_every_score_as_their_differences_do_2484() {
    const STEP: f64 = 1e-6;
    let (zeta, weights) = sample();
    let motion = law_of(&zeta, &weights, NODES)
        .node_zeta_vjp(Array2::eye(NODES).view())
        .expect("a derivative");
    for (row, motion) in motion.rows().into_iter().enumerate() {
        let moved = |h: f64| {
            let mut moved = zeta.clone();
            moved[row] += h;
            Array1::from(law_of(&moved, &weights, NODES).grid.nodes)
        };
        for (got, want) in motion.iter().zip((moved(STEP) - moved(-STEP)) / (2.0 * STEP)) {
            assert!((got - want).abs() <= 1e-6 * (1.0 + want.abs()), "row {row}: {got} vs {want}");
        }
    }
    assert!(motion.row(4).iter().all(|&motion| motion == 0.0));
    for together in [Array1::ones(zeta.len()), zeta] {
        let motion = together.dot(&motion);
        assert!(motion.iter().all(|motion| motion.abs() <= 1e-10), "{motion:e}");
    }
}

/// Tied rows have no order. Where a bin ends between them, as with four nodes, the nodes have one
/// slope to the left and another to the right, and no derivative is given. With three nodes the two
/// lie in one bin, and it does not matter which is first.
#[test]
fn only_a_tie_that_a_bin_cuts_has_no_derivative_2484() {
    let cut = tied(4);
    let tie = cut.tie_straddle.as_ref().expect("a cut tie");
    assert_eq!(tie.rows, 2);
    assert!((tie.value - 0.5).abs() < 1e-12);
    let (zeta, weights) = sample();
    for (law, smooth) in [(cut, false), (tied(3), true), (law_of(&zeta, &weights, NODES), true)] {
        let nothing = Array2::zeros((law.grid.nodes.len(), 1));
        assert_eq!(law.tie_straddle.is_none(), smooth);
        assert_eq!(law.node_zeta_vjp(nothing.view()).is_ok(), smooth);
    }
}

/// A score moves the likelihood of a rigid fit in its own row and, through the law all rows are
/// anchored on, in every other. The sum of both is held to a second difference of the likelihood
/// with the law built again each time. The second part is no small one.
#[test]
fn a_score_moves_the_likelihood_in_its_row_and_through_the_law_2484() {
    const ROWS: usize = 10;
    const SCALE: f64 = 0.87;
    const STEP: f64 = 1e-4;
    let link = InverseLink::Standard(StandardLink::Probit);
    let design = |curve: fn(f64) -> f64| {
        Array2::from_shape_fn((ROWS, 2), |(i, j)| if j == 0 { 1.0 } else { curve(i as f64 / 9.0) })
    };
    let [marginal, slope] = [design(|t| 2.0 * t - 1.0), design(|t| (3.0 * t - 1.4).sin())];
    let y = Array1::from_shape_fn(ROWS, |i| if i % 3 == 0 { 1.0 } else { 0.0 });
    let weights = Array1::from_shape_fn(ROWS, |i| 0.6 + 0.13 * (i % 4) as f64);
    let zeta = Array1::from_shape_fn(ROWS, |i| -1.7 + 0.41 * i as f64 + 0.07 * (i as f64).sqrt());
    let beta = array![0.15, -0.42, 0.55, 0.23];
    let predictors = |beta: &Array1<f64>| {
        (marginal.dot(&beta.slice(s![..2])), slope.dot(&beta.slice(s![2..])))
    };
    let log_likelihood = |beta: &Array1<f64>, zeta: &Array1<f64>| {
        let law = law_of(zeta, &weights, NODES).grid;
        let (marginal, slope) = predictors(beta);
        let row = |i: usize| {
            let q = bernoulli_marginal_link_map(&link, marginal[i]).expect("a link").q;
            let a = empirical_intercept(q, slope[i], SCALE, &law.nodes, &law.weights)
                .expect("an intercept");
            let index = (2.0 * y[i] - 1.0) * (a + SCALE * slope[i] * zeta[i]);
            weights[i] * signed_probit_logcdf_and_mills_ratio(index).0
        };
        (0..ROWS).map(row).sum::<f64>()
    };

    let law = law_of(&zeta, &weights, NODES);
    let (marginal_eta, slope_eta) = predictors(&beta);
    let channels = rigid_empirical_score_zeta_channels(
        &link,
        &marginal_eta,
        &slope_eta,
        &zeta,
        &y,
        &weights,
        SCALE,
        &law.grid,
        marginal.view(),
        slope.view(),
        beta.len(),
    )
    .expect("two channels");
    let through_the_law = law.node_zeta_vjp(channels.node.view()).expect("a derivative");
    let size = |channel: &Array2<f64>| channel.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(size(&through_the_law) > 0.05 * size(&channels.direct));

    for ((row, k), got) in (channels.direct + through_the_law).indexed_iter() {
        let at = |along_beta: f64, along_zeta: f64| {
            let (mut beta, mut zeta) = (beta.clone(), zeta.clone());
            beta[k] += along_beta * STEP;
            zeta[row] += along_zeta * STEP;
            log_likelihood(&beta, &zeta)
        };
        let want = (at(1.0, 1.0) + at(-1.0, -1.0) - at(1.0, -1.0) - at(-1.0, 1.0))
            / (4.0 * STEP * STEP);
        assert!(
            (got - want).abs() <= 5e-5 * (1.0 + want.abs()),
            "score {row}, coefficient {k}: {got} vs {want}"
        );
    }
}

/// A second stage is corrected where its law has a derivative. Elsewhere the covariance is
/// withheld, with the reason: a law without a record of its rows, a tie that a bin cuts, or a law
/// for each row, which only a saved model has.
#[test]
fn a_law_without_a_derivative_withholds_the_correction_by_name_2484() {
    use EmpiricalGeneratedRegressorChannel::{ClosedForm, Empirical, Unavailable};
    let (zeta, weights) = sample();
    let (law, cut) = (law_of(&zeta, &weights, NODES), tied(4));
    let global =
        |law: &EmpiricalZGridBuild| LatentMeasureKind::GlobalEmpirical { grid: law.grid.clone() };
    let local = LatentMeasureKind::LocalEmpirical {
        feature_cols: vec![0],
        input_scales: vec![1.0],
        centers: vec![vec![0.0], vec![1.0]],
        grids: vec![law.grid.clone(); 3],
        top_k: 1,
        bandwidth: 1.0,
        floor: 0.05,
        train_row_mixtures: Default::default(),
    };
    let channel_of = classify_empirical_generated_regressor_channel;
    assert!(matches!(channel_of(&LatentMeasureKind::StandardNormal, None), ClosedForm));
    assert!(matches!(channel_of(&global(&law), Some(&law)), Empirical(_)));
    for (measure, record, name, reason) in [
        (global(&law), None, "global-empirical", "no build record"),
        (global(&cut), Some(&cut), "global-empirical", "not differentiable"),
        (local, Some(&law), "local-empirical", "no fit-time build record"),
    ] {
        match channel_of(&measure, record) {
            Unavailable { latent_measure, unavailable_channel } => {
                assert_eq!(latent_measure, name);
                assert!(unavailable_channel.contains(reason), "{unavailable_channel}");
            }
            ClosedForm | Empirical(_) => panic!("{name} is corrected in spite of: {reason}"),
        }
    }
}

/// The influence of a row through the estimated law is what a change of its weight does to the
/// nodes, where the ends of the bins move too (#3452). A common factor of all weights changes
/// nothing, so the influences sum to zero, and no more does a shift or a stretch of the scores.
#[test]
fn the_influence_of_a_row_is_what_its_weight_does_to_the_nodes_3452() {
    const ROWS: usize = 51;
    const NODES: usize = 7;
    let zeta = Array1::from_shape_fn(ROWS, |i| (i as f64 * 0.73).sin() + i as f64 * 0.037);
    let weights = Array1::from_shape_fn(ROWS, |i| {
        if i % 11 == 4 { 0.0 } else { 0.4 + (i as f64 * 1.17).cos().abs() }
    });
    let adjoint = Array2::from_shape_fn((NODES, 3), |(b, j)| ((b + 2 * j) as f64 * 0.63).cos());
    let influence = |zeta: &Array1<f64>, weights: &Array1<f64>| {
        law_of(zeta, weights, NODES).node_sampling_influence(adjoint.view()).expect("an influence")
    };
    let got = influence(&zeta, &weights);
    for same in [influence(&zeta, &(&weights * 13.7)), influence(&(&zeta * 2.5 + 0.7), &weights)] {
        assert!((&same - &got).iter().all(|gap| gap.abs() < 2e-12), "{same} vs {got}");
    }
    let size = got.mapv(f64::abs).sum_axis(Axis(0));
    let sum = got.sum_axis(Axis(0));
    assert!(sum.iter().zip(&size).all(|(sum, size)| sum.abs() <= 1e-12 * size), "{sum:e}");
    for (row, got) in got.rows().into_iter().enumerate() {
        assert!(weights[row] > 0.0 || got.iter().all(|&influence| influence == 0.0));
        for step in [2.0_f64.powi(-15), 2.0_f64.powi(-17)] {
            let moved = |h: f64| {
                let mut moved = weights.clone();
                moved[row] *= 1.0 + h;
                Array1::from(law_of(&zeta, &moved, NODES).grid.nodes)
            };
            let want = (moved(step) - moved(-step)).dot(&adjoint) / (2.0 * step);
            for (got, want) in got.iter().zip(&want) {
                let gap = (got - want).abs();
                assert!(gap < 2e-8 * (1.0 + want.abs()), "row {row}, {step}: {got} vs {want}");
            }
        }
    }
}

/// Over many samples the nodes vary as much as the influences of their rows say, for a normal score
/// and for a mixture of two scales with heavy tails. The two laws and the two sides of the χ² band
/// share a level of 1e-3.
#[test]
fn the_nodes_vary_by_the_squared_influences_of_their_rows_3452() {
    const ROWS: usize = 2000;
    const NODES: usize = 65;
    const SAMPLES: usize = 2000;
    const NORMAL_QUANTILE: f64 = 3.480_756;
    let adjoint = Array1::from_shape_fn(NODES, |b| {
        let t = (b as f64 + 0.5) / NODES as f64;
        (3.0 * t).cos() + 2.0 * (t - 0.5).powi(3)
    });
    for (mixture, seed) in [(false, 0x3452_0000_0000_00A1), (true, 0x3452_0000_0000_00A2)] {
        let mut rng = TestRng::new(seed);
        let mut predicted = 0.0;
        let values = Array1::from_shape_fn(SAMPLES, |_| {
            let zeta = Array1::from_shape_fn(ROWS, |_| {
                let variance: f64 = match mixture {
                    false => 1.0,
                    true if rng.unit() < 0.9 => 0.5286,
                    true => 5.243,
                };
                variance.sqrt() * rng.normal()
            });
            let weights = Array1::from_shape_fn(ROWS, |i| {
                if i % 7 == 3 { 0.0 } else { 0.5 + rng.unit() }
            });
            let law = law_of(&zeta, &weights, NODES);
            let influence = law
                .node_sampling_influence(adjoint.view().insert_axis(Axis(1)))
                .expect("an influence");
            predicted += influence.iter().map(|v| v * v).sum::<f64>() / SAMPLES as f64;
            adjoint.dot(&Array1::from(law.grid.nodes))
        });
        let ratio = values.var(1.0) / predicted;
        // The Wilson–Hilferty quantiles of a χ² over its degrees of freedom.
        let spread = 2.0 / (9.0 * (SAMPLES - 1) as f64);
        let [low, high] = [-1.0, 1.0]
            .map(|side| (1.0 - spread + side * NORMAL_QUANTILE * spread.sqrt()).powi(3));
        assert!((low..=high).contains(&ratio), "mixture: {mixture}, {ratio} not in {low}..{high}");
    }
}
