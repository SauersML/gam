//! What a fit settles before and around its search: the designs it refuses, the prior it takes, the
//! nuisance parameter it holds, and the way back from conditioned columns.
#![cfg(test)]

use super::external_options::{resolve_external_family, resolved_external_config};
use super::optimizer::freeze_lambda_search_nuisance_at_canonical_anchor;
use super::prefit::{
    arm_jeffreys_on_prefit_binomial_separation, reject_prefit_binomial_separation,
    reject_prefit_unidentifiable_unpenalized_space, reject_prefit_unpenalized_rank_deficiency,
};
use super::*;
use crate::model_types::{
    CertifiedRung, CurvatureEvidence, IdentifiedCoefficientSubspace, IdentifiedRankConstancy,
    OuterCriterionCertificate, OuterStationarityCertificate,
};
use crate::pirls::PirlsStatus;
use gam_problem::jeffreys_arming::JeffreysArmingEvidence;
use gam_problem::{Gauge, InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};
use ndarray::{Array1, Array2, array};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::ops::Range;
use std::sync::atomic::Ordering;

fn standard(response: ResponseFamily, link: StandardLink) -> LikelihoodSpec {
    LikelihoodSpec::new(response, InverseLink::Standard(link))
}

/// The second-difference penalty of `k` coefficients, which leaves their linear functions free.
fn bending(k: usize) -> Array2<f64> {
    let mut d = Array2::<f64>::zeros((k - 2, k));
    for row in 0..k - 2 {
        d[[row, row]] = 1.0;
        d[[row, row + 1]] = -2.0;
        d[[row, row + 2]] = 1.0;
    }
    d.t().dot(&d)
}

/// The projector onto the linear functions of `k` coefficients: a double penalty's second part.
fn straight(k: usize) -> Array2<f64> {
    let center = 0.5 * (k as f64 - 1.0);
    let slope = Array1::from_shape_fn(k, |j| j as f64 - center);
    let slope = &slope / slope.dot(&slope).sqrt();
    Array2::from_shape_fn((k, k), |(i, j)| 1.0 / k as f64 + slope[i] * slope[j])
}

/// The canonical form of these penalties on their columns of a design with `p`.
fn penalties(p: usize, blocks: Vec<(Array2<f64>, Range<usize>)>) -> Vec<CanonicalPenalty> {
    let specs: Vec<PenaltySpec> = blocks
        .into_iter()
        .map(|(local, col_range)| PenaltySpec::Block { local, col_range, structure_hint: None })
        .collect();
    let free = vec![0; specs.len()];
    gam_terms::construction::canonicalize_penalty_specs(&specs, &free, p, "a test's penalties")
        .expect("penalties inside the design")
        .0
}

/// Every family's smoothing parameters are searched with the exact outer Hessian, which takes about
/// a dozen Newton steps from each of two seeds. A search that rebuilt the same curvature from
/// pairs of gradients took 48 to 61 on a single smooth.
#[test]
fn the_search_of_every_family_takes_newton_steps() {
    const BUMPS: usize = 8;
    let (n, p, width) = (600, 1 + 2 * BUMPS, 0.14);
    let at = |i: usize| ((i as f64 + 0.5) / n as f64, ((i * 7919) % n) as f64 / n as f64);
    let x = Array2::from_shape_fn((n, p), |(i, column)| {
        if column == 0 {
            return 1.0;
        }
        let (bump, second) = ((column - 1) % BUMPS, column > BUMPS);
        let value = if second { at(i).1 } else { at(i).0 };
        let center = bump as f64 / (BUMPS - 1) as f64;
        (-(value - center).powi(2) / (2.0 * width * width)).exp()
    });
    let signal = Array1::from_shape_fn(n, |i| {
        let (x1, x2) = at(i);
        1.3 * (2.0 * std::f64::consts::PI * x1).sin() + 0.8 * (x2 - 0.5)
    });
    let mut rng = StdRng::seed_from_u64(0x9a11_0c0de);
    let coins = signal.mapv(|eta: f64| {
        let mu = 1.0 / (1.0 + (-eta).exp());
        f64::from(u8::from(rng.random::<f64>() < mu))
    });
    let counts = Array1::from_shape_fn(n, |i| {
        let mu = (0.4 + 0.6 * signal[i]).exp();
        (mu + if i % 2 == 0 { 0.5 } else { -0.5 }).max(0.0).round()
    });
    let (ones, zeros) = (Array1::<f64>::ones(n), Array1::<f64>::zeros(n));
    for (family, y) in [
        (standard(ResponseFamily::Binomial, StandardLink::Logit), &coins),
        (standard(ResponseFamily::Poisson, StandardLink::Log), &counts),
    ] {
        let label = format!("{:?}", family.response);
        let smooths = [1..1 + BUMPS, 1 + BUMPS..p].map(|columns| PenaltySpec::Block {
            local: bending(BUMPS),
            col_range: columns,
            structure_hint: None,
        });
        let options = ExternalOptimOptions {
            family,
            fit: FitOptions {
                compute_inference: false,
                max_iter: 200,
                tol: 1e-7,
                nullspace_dims: vec![2, 2],
                ..FitOptions::default()
            },
        };
        let fit = super::optimizer::optimize_external_design_with_specs(
            y.view(),
            ones.view(),
            x.clone().into(),
            zeros.view(),
            smooths.to_vec(),
            None,
            &options,
        )
        .unwrap_or_else(|error| panic!("{label}: {error:?}"));
        assert!(fit.outer_converged, "{label}");
        assert!(fit.iterations <= 30, "{label}: {} outer iterations", fit.iterations);
    }
}

/// A fit works on centred and scaled columns, whose coefficients `b` are `β = M b` on the user's.
/// Constraints, covariance and Hessian follow the same `M`: `A M`, `M Σ Mᵀ`, `M⁻ᵀ H M⁻¹`. With
/// `Mᵀ Σ M` the variance of a slope became that of the intercept, and a constraint divided by its
/// scale in the wrong place let a coefficient out of its box.
#[test]
fn everything_comes_back_from_conditioned_columns_by_one_change_of_basis() {
    let conditioning = ParametricColumnConditioning {
        intercept_idx: Some(0),
        columns: vec![(1, 0.7, 2.5), (2, -1.3, 0.4)],
        penalized: Vec::new(),
    };
    let m = array![[1.0_f64, -0.7 / 2.5, 1.3 / 0.4], [0.0, 1.0 / 2.5, 0.0], [0.0, 0.0, 1.0 / 0.4]];
    let inverse = array![[1.0_f64, 0.7, -1.3], [0.0, 2.5, 0.0], [0.0, 0.0, 0.4]];
    let symmetric = array![[3.2_f64, 0.5, -0.3], [0.5, 1.4, 0.2], [-0.3, 0.2, 2.0]];
    let close = |got: &Array2<f64>, want: &Array2<f64>, what: &str| {
        assert!((got - want).iter().all(|gap| gap.abs() < 1e-12), "{what}: {got} against {want}");
    };

    let b = array![-1.1_f64, 4.7, 0.9];
    let gap = conditioning.backtransform_beta(&b) - m.dot(&b);
    assert!(gap.iter().all(|gap| gap.abs() < 1e-12), "coefficients: {gap}");
    let a = array![[0.0_f64, 1.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.5, -3.0]];
    close(&conditioning.transform_constraint_matrix_to_internal(&a), &a.dot(&m), "constraints");
    let covariance = m.dot(&symmetric).dot(&m.t());
    close(&conditioning.backtransform_covariance(&symmetric), &covariance, "covariance");
    let hessian = inverse.t().dot(&symmetric).dot(&inverse);
    close(&conditioning.backtransform_penalized_hessian(&symmetric), &hessian, "Hessian");
}

// ── Refusals before the first solve ──────────────────────────────────────────

/// Why a logistic fit of `y` on `x` has no maximum likelihood, if it has none.
fn separation(
    x: &DesignMatrix,
    y: &Array1<f64>,
    penalties: &[CanonicalPenalty],
) -> Option<EstimationError> {
    let likelihood = standard(ResponseFamily::Binomial, StandardLink::Logit);
    let cfg = RemlConfig::external(GlmLikelihoodSpec::canonical(likelihood), 1e-7, false);
    let ones = Array1::ones(y.len());
    reject_prefit_binomial_separation(&cfg, y.view(), ones.view(), x, penalties).err()
}

/// A column that separates the classes is named, also under a ridge of its own, which the search
/// releases (#2627, #2898). A penalty on a basis of several columns keeps them out, and
/// proportions have a maximum likelihood.
#[test]
fn a_parametric_column_that_separates_the_classes_is_refused_by_name() {
    let x = array![[1.0_f64, -2.0, 0.5], [1.0, -1.0, -0.5], [1.0, 1.0, 0.25], [1.0, 2.0, -0.25]];
    let x = DesignMatrix::from(x);
    let (classes, shares) = (array![0.0_f64, 0.0, 1.0, 1.0], array![0.0, 0.25, 0.75, 1.0]);
    let free = penalties(3, Vec::new());
    let ridge = penalties(3, vec![(Array2::eye(1), 1..2)]);
    let basis = penalties(3, vec![(Array2::eye(2), 1..3)]);
    for (y, penalties, refused) in [
        (&classes, &free, true),
        (&classes, &ridge, true),
        (&classes, &basis, false),
        (&shares, &free, false),
    ] {
        let found = separation(&x, y, penalties);
        let named = matches!(
            found,
            Some(EstimationError::PrefitPerfectSeparationDetected {
                column_index: 1,
                positive_above_threshold: true,
                ..
            })
        );
        assert_eq!((named, found.is_some()), (refused, refused), "y={y}: {found:?}");
    }

    // `x1 + x2` separates, and neither does alone.
    let x = array![[1.0_f64, 1.0, 0.0], [1.0, 0.0, 1.0], [1.0, -1.0, 0.0], [1.0, 0.0, -1.0]];
    let found = separation(&DesignMatrix::from(x), &array![1.0, 1.0, 0.0, 0.0], &[]);
    assert_eq!(combined(&found), Some(&[1, 2][..]), "{found:?}");

    // Without an intercept only a threshold at zero separates.
    for (x, named) in [([1.0_f64, 2.0, 3.0, 4.0], false), ([-2.0, -1.0, 3.0, 4.0], true)] {
        let x = Array2::from_shape_vec((4, 1), x.to_vec()).expect("four rows");
        let found = separation(&DesignMatrix::from(x), &classes, &[]);
        let at_zero = matches!(
            found,
            Some(EstimationError::PrefitPerfectSeparationDetected { threshold: 0.0, .. })
        );
        assert_eq!((at_zero, found.is_some()), (named, named), "{found:?}");
    }
}

/// The columns whose combination separates, if that is why there is no maximum likelihood.
fn combined(found: &Option<EstimationError>) -> Option<&[usize]> {
    match found {
        Some(EstimationError::PrefitLinearSeparationDetected { column_indices }) => {
            Some(column_indices)
        }
        _ => None,
    }
}

/// Whether the data are separated is decided, however thin the margin. A perceptron stopped after
/// 16 to 128 passes took what it had not separated by then for overlapping, which most of these
/// tables were. One row on the wrong side makes the likelihood's maximum finite.
#[test]
fn a_thin_margin_separates_and_one_row_across_it_does_not() {
    let n = 300;
    for table in 0..6 {
        let t = f64::from(table);
        let slopes = array![0.05 * t, 1.0, -0.7, 0.4 + 0.1 * t, 0.2 * t];
        let x = Array2::from_shape_fn((n, 5), |(row, column)| match column {
            0 => 1.0,
            _ => 2.0 * ((row + 1) as f64 * [2.0_f64, 3.0, 5.0, 7.0][column - 1].sqrt()).fract() - 1.0,
        });
        let value = x.dot(&slopes);
        let mut y = value.mapv(|value| f64::from(u8::from(value > 0.0)));
        let x = DesignMatrix::from(x);
        let found = separation(&x, &y, &[]);
        assert!(combined(&found).is_some(), "table {table}: {found:?}");
        let deepest = (0..n).max_by(|&a, &b| value[a].total_cmp(&value[b])).expect("rows");
        y[deepest] = 0.0;
        let found = separation(&x, &y, &[]);
        assert!(found.is_none(), "table {table}, one row across: {found:?}");
    }
}

/// A level without an event has no finite maximum likelihood, though most rows are tied along its
/// direction. An event as far out as the rounding of a value would show is enough to have one.
#[test]
fn a_level_without_events_is_quasi_complete_separation() {
    let mut x = Array2::from_shape_fn((200, 3), |(row, column)| match column {
        0 => 1.0,
        1 => f64::from(u8::from(row % 10 == 3)),
        _ => 2.0 * ((row + 1) as f64 * 2.0_f64.sqrt()).fract() - 1.0,
    });
    let mut y = Array1::from_shape_fn(200, |row| {
        f64::from(u8::from(row % 10 != 3 && row % 2 == 0))
    });
    let found = separation(&DesignMatrix::from(x.clone()), &y, &[]);
    assert_eq!(combined(&found), Some(&[1][..]), "{found:?}");
    (x[[0, 1]], y[0]) = (-1e-9, 0.0);
    let found = separation(&DesignMatrix::from(x), &y, &[]);
    assert!(found.is_none(), "{found:?}");
}

/// The linear functions of a smooth are held by its second penalty at most, which the search
/// releases along a separator. So a linear separator in a smooth counts like a parametric one, and
/// so does one that ties at the threshold. What bends the smooth is
/// penalized: a bump that only bending can follow is no separation.
#[test]
fn a_smooth_separates_by_its_linear_part_only() {
    let k = 7;
    let hats = |xs: &[f64]| {
        DesignMatrix::from(Array2::from_shape_fn((xs.len(), 1 + k), |(row, column)| {
            if column == 0 {
                return 1.0;
            }
            (1.0 - ((k - 1) as f64 * xs[row] - (column - 1) as f64).abs()).max(0.0)
        }))
    };
    let flag = |yes: bool| f64::from(u8::from(yes));
    let double = penalties(1 + k, vec![(bending(k), 1..1 + k), (straight(k), 1..1 + k)]);
    let single = penalties(1 + k, vec![(bending(k), 1..1 + k)]);

    let even: Vec<f64> = (0..40).map(|i| f64::from(i) / 39.0).collect();
    let step: Array1<f64> = even.iter().map(|&x| flag(x > 0.5)).collect();
    let bump: Array1<f64> = even.iter().map(|&x| flag((x - 0.5).abs() < 0.2)).collect();
    // On a grid of tenths the four rows at 0.5 belong to either class in turn.
    let tenths: Vec<f64> = (0..44).map(|i| f64::from(i % 11) / 10.0).collect();
    let tied: Array1<f64> = tenths
        .iter()
        .enumerate()
        .map(|(row, &x)| flag(if x == 0.5 { row / 11 % 2 == 0 } else { x > 0.5 }))
        .collect();
    let mut crossed = tied.clone();
    crossed[1] = 1.0;
    let (even, tenths) = (hats(&even), hats(&tenths));
    let smooth: Vec<usize> = (1..=k).collect();
    for (what, x, y, separated) in [
        ("step", &even, &step, true),
        ("bump", &even, &bump, false),
        ("tied", &tenths, &tied, true),
        ("crossed", &tenths, &crossed, false),
    ] {
        for penalties in [&double, &single] {
            let found = separation(x, y, penalties);
            let label = format!("{what}, {} penalties: {found:?}", penalties.len());
            assert_eq!(found.is_some(), separated, "{label}");
            assert_eq!(combined(&found), separated.then_some(&smooth[..]), "{label}");
        }
    }
}

/// The design decides before any solve whether a fit takes the Jeffreys prior, and the reason is
/// recorded (#3129). It once depended on whether a first solve happened to fail. A link whose shape
/// is estimated has no such prior, and its separation stays a refusal (#2654).
#[test]
fn separation_arms_the_jeffreys_prior_before_any_solve_3129() {
    let logit = BetaLogisticState::default();
    let shaped = InverseLink::BetaLogistic(logit);
    let (y, ones) = (array![0.0_f64, 0.0, 1.0, 1.0], Array1::<f64>::ones(4));
    let separated = array![[1.0_f64, -2.0], [1.0, -1.0], [1.0, 1.0], [1.0, 2.0]];
    let overlapping = array![[1.0_f64, -2.0], [1.0, 1.0], [1.0, -1.0], [1.0, 2.0]];
    let decide = |link: InverseLink, beta_logistic: Option<BetaLogisticState>, x: &Array2<f64>| {
        let options = ExternalOptimOptions {
            family: LikelihoodSpec::new(ResponseFamily::Binomial, link),
            fit: FitOptions {
                optimize_beta_logistic: beta_logistic.is_some(),
                beta_logistic,
                compute_inference: false,
                ..FitOptions::default()
            },
        };
        let (mut cfg, _) = resolved_external_config(&options).expect("a binomial fit");
        assert!(!cfg.firth_bias_reduction);
        let x = DesignMatrix::from(x.clone());
        let evidence = arm_jeffreys_on_prefit_binomial_separation(
            &mut cfg, &options, y.view(), ones.view(), &x, &[],
        );
        (evidence, cfg.firth_bias_reduction)
    };
    for link in [StandardLink::Logit, StandardLink::Probit, StandardLink::CLogLog] {
        let (evidence, armed) = decide(InverseLink::Standard(link), None, &separated);
        let recorded = matches!(
            evidence,
            Ok(Some(JeffreysArmingEvidence::PrefitColumnSeparation { column_index: 1, .. }))
        );
        assert!(recorded && armed, "{link:?}: {evidence:?}");
        let (evidence, armed) = decide(InverseLink::Standard(link), None, &overlapping);
        assert!(matches!(evidence, Ok(None)) && !armed, "{link:?}: {evidence:?}");
    }
    let (refusal, armed) = decide(shaped, Some(logit), &separated);
    let named = matches!(
        refusal,
        Err(EstimationError::PrefitPerfectSeparationDetected { column_index: 1, .. })
    );
    assert!(named && !armed, "{refusal:?}");
}

/// Unpenalized columns are refused where doubles cannot tell them from dependent ones: a smallest
/// eigenvalue of `XᵀX` below `4ε` of the largest. An alias of `1e-6` is a hundred times above that,
/// and shows as wide intervals. The rows and a Gram the fit holds give the same answer.
#[test]
fn unpenalized_columns_are_refused_where_they_lose_a_rank() {
    let near = |gap: f64| {
        array![
            [1.0, -2.0, -2.0 + gap],
            [1.0, -1.0, -1.0 - gap],
            [1.0, 1.0, 1.0 + gap],
            [1.0, 2.0, 2.0 - gap]
        ]
    };
    let ones = Array1::<f64>::ones(4);
    let curved = array![[1.0_f64, -2.0, 4.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 2.0, 4.0]];
    for (x, loses) in
        [(near(0.0), true), (near(1e-9), true), (near(1e-6), false), (curved, false)]
    {
        let gram = x.t().dot(&x);
        let design = DesignMatrix::from(x);
        for gram in [None, Some(&gram)] {
            match reject_prefit_unpenalized_rank_deficiency(ones.view(), &design, gram, &[]) {
                Ok(()) => assert!(!loses, "{gram:?}"),
                Err(EstimationError::PrefitRankDeficientDesignDetected {
                    rank: 2,
                    num_unpenalized_columns: 3,
                    min_eigenvalue,
                    tolerance,
                    column_indices,
                }) => {
                    assert!(loses && min_eigenvalue <= tolerance, "{min_eigenvalue:e}");
                    assert_eq!(column_indices, [0, 1, 2]);
                }
                other => panic!("{other:?}"),
            }
        }
    }
    let alias = DesignMatrix::from(near(0.0));
    let third = penalties(3, vec![(Array2::eye(1), 2..3)]);
    reject_prefit_unpenalized_rank_deficiency(ones.view(), &alias, None, &third)
        .expect("a penalty holds the third column");
}

/// REML needs more rows than unpenalized directions, not than columns: with 22 columns three rows
/// are enough where double penalties leave two parametric directions free. A single penalty leaves
/// each smooth's linear part free as well. A row of weight zero is no row.
#[test]
fn a_fit_needs_more_rows_than_unpenalized_directions() {
    let p = 22;
    let smooths = [2..12, 12..22];
    let single = penalties(p, smooths.clone().map(|columns| (bending(10), columns)).to_vec());
    let both = smooths.into_iter().flat_map(|columns| {
        [(bending(10), columns.clone()), (straight(10), columns)]
    });
    let double = penalties(p, both.collect());
    for (penalties, weights, refused) in [
        (&double, vec![1.0; 3], None),
        (&double, vec![1.0; 2], Some((2, 2))),
        (&double, vec![1.0, 0.0, 1.0, 0.0], Some((2, 2))),
        (&single, vec![1.0; 7], None),
        (&single, vec![1.0; 6], Some((6, 6))),
    ] {
        let weights = Array1::from(weights);
        let found = match reject_prefit_unidentifiable_unpenalized_space(
            weights.view(),
            p,
            penalties,
        ) {
            Ok(()) => None,
            Err(EstimationError::PrefitUnpenalizedSpaceExceedsObservations {
                n_observations,
                unpenalized_dim,
                total_columns: 22,
            }) => Some((n_observations, unpenalized_dim)),
            Err(other) => panic!("{other:?}"),
        };
        assert_eq!(found, refused, "weights {weights}");
    }
}

/// The Jeffreys prior needs a binomial link with a Fisher weight. A Beta regression is fitted with
/// its precision estimated beside the mean.
#[test]
fn a_family_is_fitted_as_asked_or_refused() {
    let poisson = standard(ResponseFamily::Poisson, StandardLink::Log);
    let refusal = resolve_external_family(&poisson, true).expect_err("no such prior").to_string();
    assert!(
        refusal.contains("requires a Binomial inverse link with a Fisher-weight jet"),
        "{refusal}"
    );
    let cloglog = standard(ResponseFamily::Binomial, StandardLink::CLogLog);
    assert!(resolve_external_family(&cloglog, true).expect("a binomial link").1);
    let beta = standard(ResponseFamily::Beta { phi: 5.0 }, StandardLink::Logit);
    let (likelihood, firth) = resolve_external_family(&beta, false).expect("a Beta regression");
    assert!(!firth);
    assert!(
        matches!(likelihood.scale, LikelihoodScaleMetadata::EstimatedBetaPhi { .. }),
        "{:?}",
        likelihood.scale
    );
}

// ── Saved fits ───────────────────────────────────────────────────────────────

/// A Gaussian fit of two coefficients, with the two smoothing parameters a search found for it.
fn searched() -> UnifiedFitResultParts {
    let log_lambdas = array![0.2_f64.ln(), 0.8_f64.ln()];
    let lambdas = log_lambdas
        .mapv(|value| gam_problem::checked_exp_log_strength(value).expect("a moderate strength"));
    let hessian = array![[2.0_f64, 0.1], [0.1, 3.0]];
    UnifiedFitResultParts {
        blocks: vec![FittedBlock {
            beta: array![0.25, -0.5],
            role: BlockRole::Mean,
            edf: 1.5,
            lambdas: lambdas.clone(),
        }],
        training_sample_size: 3,
        training_response_fingerprint: None,
        log_lambdas,
        lambdas,
        likelihood_family: Some(LikelihoodSpec::gaussian_identity()),
        likelihood_scale: LikelihoodScaleMetadata::ProfiledGaussian,
        log_likelihood_normalization: LogLikelihoodNormalization::Full,
        log_likelihood: -1.2,
        deviance: 2.4,
        reml_score: Some(0.7),
        stable_penalty_term: 0.3,
        penalized_objective: Some(0.7),
        outer_iterations: 3,
        outer_converged: true,
        outer_gradient_norm: Some(0.05),
        standard_deviation: 1.1,
        covariance_conditional: None,
        covariance_corrected: None,
        inference: Some(FitInference {
            edf_by_block: vec![0.6, 0.9],
            penalty_block_trace: vec![0.4, 0.1],
            edf_rank_bound: Vec::new(),
            edf_total: 1.5,
            smoothing_correction: None,
            smoothing_correction_method: None,
            smoothing_correction_first_order: None,
            smoothing_correction_absence: None,
            penalized_hessian: hessian.clone().into(),
            dispersion: Dispersion::estimated(1.1 * 1.1).expect("a positive dispersion"),
            factorized_standard_errors: None,
            smoothing_correction_factorized: None,
            beta_covariance_frequentist: None,
            coefficient_influence: None,
            weighted_gram: None,
            identified_subspace: None,
        }),
        fitted_link: FittedLinkState::Standard(None),
        geometry: Some(FitGeometry {
            coefficient_gauge: Gauge::identity(&[2]),
            penalized_hessian: hessian.into(),
            constrained_posterior: None,
            working: None,
        }),
        block_states: Vec::new(),
        pirls_status: PirlsStatus::Converged,
        max_abs_eta: 1.25,
        constraint_kkt: None,
        artifacts: FitArtifacts {
            criterion_certificate: Some(OuterCriterionCertificate {
                stationarity: OuterStationarityCertificate::AnalyticGradient {
                    grad_norm: 0.05,
                    projected_grad_norm: 0.05,
                    bound: 0.1,
                    rung: CertifiedRung {
                        label: "solver-band".to_string(),
                        derived_standard: false,
                    },
                },
                curvature: CurvatureEvidence::Measured { psd: true },
                lambdas_railed: Vec::new(),
                railed_facts: Vec::new(),
                newton_polish: None,
                curvature_floor: None,
                criterion_error: None,
                value_band: None,
            }),
            ..Default::default()
        },
        inner_cycles: 0,
    }
}

fn assembled(parts: UnifiedFitResultParts) -> UnifiedFitResult {
    UnifiedFitResult::try_from_parts(parts).expect("the parts agree")
}

/// A fit is the end of a search that converged and has the certificate to show for it.
#[test]
fn only_a_certified_search_gives_a_fit() {
    let cases: [(&str, fn(&mut UnifiedFitResultParts)); 2] = [
        ("stopped", |parts| parts.outer_converged = false),
        ("uncertified", |parts| parts.artifacts.criterion_certificate = None),
    ];
    for (what, change) in cases {
        let mut parts = searched();
        change(&mut parts);
        let error = UnifiedFitResult::try_from_parts(parts).expect_err(what);
        assert!(matches!(error, EstimationError::FitDidNotConverge { .. }), "{what}: {error:?}");
    }
}

/// Two stores of one uncertainty once drifted apart (#1789). A fit that carries both is the
/// engine's fault and no input's, and the error's type says so (#2937).
#[test]
fn a_second_store_of_the_uncertainty_is_a_broken_invariant_2937() {
    let mut parts = searched();
    parts.covariance_conditional = Some(array![[1.0, 0.1], [0.1, 2.0]]);
    let inference = parts.inference.as_mut().expect("the parts carry inference");
    inference.factorized_standard_errors = Some(array![1.0, 2.0]);
    let error = UnifiedFitResult::try_from_parts(parts).expect_err("two stores");
    assert!(matches!(error, EstimationError::FitResultInvariantViolated(_)), "{error:?}");
    assert_eq!(error.failure_category(), gam_problem::FailureCategory::Invariant);
}

/// Fields that no longer agree are refused by name, however small the drift.
#[test]
fn a_fit_whose_fields_drifted_apart_is_refused() {
    let cases: [(&str, fn(&mut UnifiedFitResult)); 4] = [
        ("decoded beta must match coefficient blocks", |fit| fit.beta = array![9.0, 8.0]),
        ("log_lambdas must equal", |fit| fit.log_lambdas[0] += 5e-14),
        ("EDF smoothing-parameter count mismatch", |fit| {
            fit.inference.as_mut().expect("inference").edf_by_block = vec![1.5];
        }),
        ("geometry penalized Hessian must match inference.penalized_hessian", |fit| {
            let other = array![[4.0_f64, 0.0], [0.0, 5.0]];
            fit.geometry.as_mut().expect("geometry").penalized_hessian = other.into();
        }),
    ];
    for (reason, change) in cases {
        let mut fit = assembled(searched());
        fit.validate_numeric_finiteness().expect("the fields agree");
        change(&mut fit);
        let error = fit.validate_numeric_finiteness().expect_err(reason).to_string();
        assert!(error.contains(reason), "{error}, not {reason}");
    }
}

/// The directions the data leave open are saved with the verdict on their number (#2901). So is
/// the gauge of the coefficients: a file without it is refused and not read in the identity gauge.
#[test]
fn a_saved_fit_keeps_its_gauge_and_its_open_directions_2901() {
    let mut fit = assembled(searched());
    let half = std::f64::consts::FRAC_1_SQRT_2;
    let inference = fit.inference.as_mut().expect("the fit carries inference");
    inference.identified_subspace = Some(IdentifiedCoefficientSubspace {
        rank: 1,
        unidentified_basis: array![[half], [-half]],
        rank_constancy: IdentifiedRankConstancy::Certified {
            step_radius: 1.0e-3,
            smallest_identified: 2.5,
            largest_unidentified: Some(0.0),
            band: 4.0 * f64::EPSILON,
        },
    });
    let mut saved = serde_json::to_value(&fit).expect("a fit serializes");
    let read: UnifiedFitResult = serde_json::from_value(saved.clone()).expect("and reads back");
    let subspace = read.inference.as_ref().and_then(|found| found.identified_subspace.as_ref());
    assert_eq!(subspace.expect("the open directions").unidentified_basis, array![[half], [-half]]);
    assert_eq!(serde_json::to_value(&read).expect("a fit serializes"), saved);

    saved["geometry"].as_object_mut().expect("an object").remove("coefficient_gauge");
    let error = serde_json::from_value::<UnifiedFitResult>(saved).expect_err("no gauge");
    assert!(error.to_string().contains("missing field `coefficient_gauge`"), "{error}");
}

/// Two coefficients that a constraint ties are one coordinate of the frame the Hessian lives in.
#[test]
fn tied_coefficients_keep_the_hessian_of_their_one_coordinate() {
    let mut parts = searched();
    let hessian = array![[2.5_f64]];
    let geometry = parts.geometry.as_mut().expect("the parts carry a geometry");
    geometry.coefficient_gauge = Gauge::from_t(array![[1.0], [-1.0]], &[2], &[1]);
    geometry.penalized_hessian = hessian.clone().into();
    let inference = parts.inference.as_mut().expect("the parts carry inference");
    inference.penalized_hessian = hessian.into();
    let fit = assembled(parts);
    assert_eq!(fit.beta.len(), 2);
    assert_eq!(fit.penalized_hessian().expect("a Hessian").dim(), (1, 1));
}

/// A deployed model has no inference block. Its scale then comes from the family and the standard
/// deviation, and the prior variance of an unseen level reads it there (#674).
#[test]
fn the_dispersion_outlives_the_inference_block_674() {
    let mut fit = assembled(searched());
    assert_eq!(fit.dispersion(), Dispersion::estimated(1.1 * 1.1).ok());
    fit.inference = None;
    assert!(fit.dispersion().is_none());
    let phi = fit.dispersion_phi().expect("a profiled scale");
    assert!((phi - 1.21).abs() < 1e-12, "{phi}");

    fit.likelihood_family = Some(LikelihoodSpec::poisson_log());
    fit.likelihood_scale = LikelihoodScaleMetadata::FixedDispersion { phi: 1.0 };
    fit.standard_deviation = 2.7;
    assert_eq!(fit.dispersion_phi().expect("a fixed scale"), 1.0);
}

// ── The nuisance parameter a search holds ────────────────────────────────────

/// Sixty shares around a logistic line, on the columns `1, x, x²`, and a Beta likelihood whose
/// precision is estimated.
fn shares() -> (Array1<f64>, Array1<f64>, Array2<f64>, RemlConfig) {
    let n = 60;
    let at = |i: usize| i as f64 / (n as f64 - 1.0);
    let y = Array1::from_shape_fn(n, |i| {
        let mu = 1.0 / (1.0 + (-1.6 * (at(i) - 0.5)).exp());
        (mu + if i % 2 == 0 { 0.06 } else { -0.06 }).clamp(0.02, 0.98)
    });
    let x = Array2::from_shape_fn((n, 3), |(i, power)| at(i).powi(power as i32));
    let phi = 8.0;
    let likelihood = GlmLikelihoodSpec {
        spec: standard(ResponseFamily::Beta { phi }, StandardLink::Logit),
        scale: LikelihoodScaleMetadata::EstimatedBetaPhi { phi },
    };
    (y, Array1::ones(n), x, RemlConfig::external(likelihood, 1e-8, false))
}

/// The state of a search with one ridge on every column but the first.
fn state<'a>(
    y: &'a Array1<f64>,
    w: &'a Array1<f64>,
    x: &Array2<f64>,
    cfg: &'a RemlConfig,
) -> RemlState<'a> {
    let p = x.ncols();
    let offset = Array1::<f64>::zeros(y.len());
    let mut ridge = Array2::<f64>::eye(p);
    ridge[[0, 0]] = 0.0;
    let ridge = penalties(p, vec![(ridge, 0..p)]);
    RemlState::newwith_offset(
        y.view(), x.clone(), w.view(), offset.view(), ridge, p, cfg, Some(vec![1]), None,
    )
    .expect("a state")
}

/// The fits around the optimum evaluate the criterion of the search, so they hold its precision and
/// do not estimate another (#2632).
#[test]
fn a_solve_beside_the_search_holds_its_precision_2632() {
    let (y, w, x, cfg) = shares();
    let state = state(&y, &w, &x, &cfg);
    let held = 11.0_f64;
    state.frozen_scale.store(held.to_bits(), Ordering::Relaxed);
    let result = state.execute_pirls_stateless_for_test(&array![0.0]).expect("a Beta fit");
    match result.likelihood.resolved_scale().expect("a Beta scale") {
        gam_problem::ResolvedLikelihoodScale::BetaPrecision { precision, estimated: false } => {
            assert_eq!(precision.value().to_bits(), held.to_bits());
        }
        other => panic!("{other:?}"),
    }
}

/// The precision a search holds defines its criterion, so it is a function of the data and the
/// model alone. Taken from the first solve instead, it followed a start handed over from another
/// fit, and the same Beta fit ended at a REML score of −638 cold and −741 warm (#2363). The start
/// it leaves for the search is the same to the last bit as well.
#[test]
fn the_held_precision_does_not_depend_on_a_start_2363() {
    let (y, w, x, cfg) = shares();
    let scale = cfg.likelihood.resolved_scale().expect("a Beta scale");
    let held = |start: Option<Array1<f64>>| {
        let state = state(&y, &w, &x, &cfg);
        if let Some(start) = &start {
            state.setwarm_start_original_beta(Some(start.view()));
            assert!(state.current_original_basis_beta().is_some(), "the start is installed");
        }
        freeze_lambda_search_nuisance_at_canonical_anchor(&state, &scale, 1, 0)
            .expect("a precision at the anchor");
        let beta = state.current_original_basis_beta().expect("a start for the search");
        (f64::from_bits(state.frozen_scale.load(Ordering::Relaxed)), beta.to_vec())
    };
    let cold = held(None);
    assert!(cold.0.is_finite() && cold.0 > 0.0, "precision {}", cold.0);
    assert_eq!(held(Some(array![0.35, -1.7, 2.4])), cold);
}

/// Where the solve that fixes the precision finds no minimum, the fit ends with that reason. It
/// used to go on without a precision, and the first later solve that converged gave it one.
#[test]
fn a_search_without_a_precision_does_not_start_2363() {
    let (y, w, x, cfg) = shares();
    let cfg = cfg.with_max_iterations(0);
    let scale = cfg.likelihood.resolved_scale().expect("a Beta scale");
    let state = state(&y, &w, &x, &cfg);
    let refused = freeze_lambda_search_nuisance_at_canonical_anchor(&state, &scale, 1, 0);
    let named = |reason: &str| {
        reason.contains("one beta precision") && reason.contains("without converging")
    };
    assert!(
        matches!(&refused, Err(EstimationError::RemlOptimizationFailed(reason)) if named(reason)),
        "{refused:?}"
    );
    assert_eq!(state.frozen_scale.load(Ordering::Relaxed), 0);
}

/// A start outside the link's range fails before the first step. That is a fact about the start,
/// so the criterion has the value it has without one.
#[test]
fn a_start_outside_the_links_range_leaves_the_criterion_as_it_is() {
    let (_, w, x, _) = shares();
    // Counts that stop at x = 1/2.
    let y = x.column(1).mapv(|t| if t < 0.5 { (6.0 * (1.0 - t)).round() } else { 0.0 });
    let likelihood = GlmLikelihoodSpec::canonical(LikelihoodSpec::poisson_log());
    let cfg = RemlConfig::external(likelihood, 1e-8, false);
    let cold = state(&y, &w, &x, &cfg).compute_cost(&array![0.0]).expect("the cold solve");
    let started = state(&y, &w, &x, &cfg);
    // The log link ends at −700.
    started.setwarm_start_original_beta(Some(array![-900.0, 0.0, 0.0].view()));
    assert!(started.current_original_basis_beta().is_some(), "the start is installed");
    let warm = started.compute_cost(&array![0.0]).expect("the solve without its start");
    assert!((warm - cold).abs() <= 1e-10 * cold.abs(), "{warm} after the start, {cold} without");
}
