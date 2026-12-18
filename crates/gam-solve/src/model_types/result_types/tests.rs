//! What a fit and its certificate accept, publish and save.

use super::*;
use crate::constrained_posterior::{ConePosteriorMomentDecline, ConstrainedPosteriorGeometry};
use crate::estimate::PValueUnavailable;
use crate::estimate::smooth_term_summary::ScoreTestFit;
use crate::pirls::PirlsStatus;
use crate::rho_optimizer::asymptote_certificate::AsymptoteSide;
use gam_problem::Gauge;
use gam_problem::dispersion_cov::UnscaledPrecision;
use gam_terms::inference::smooth_score_test::{
    EffectPrior, ScoreTestScale, SmoothScoreTestInput, smooth_score_test,
};
use ndarray::{array, s};
use std::ops::Range;

fn rung() -> CertifiedRung {
    CertifiedRung { label: "solver-band".to_string(), derived_standard: false }
}

fn certificate(stationarity: OuterStationarityCertificate) -> OuterCriterionCertificate {
    OuterCriterionCertificate {
        stationarity,
        curvature: CurvatureEvidence::Measured { psd: true },
        lambdas_railed: Vec::new(),
        railed_facts: Vec::new(),
        newton_polish: None,
        curvature_floor: None,
        criterion_error: None,
        value_band: None,
    }
}

/// The certificate of a point where the gradient vanishes.
fn flat() -> OuterCriterionCertificate {
    certificate(OuterStationarityCertificate::AnalyticGradient {
        grad_norm: 2e-7,
        projected_grad_norm: 2e-7,
        bound: 1e-5,
        rung: rung(),
    })
}

/// The certificate of a point whose first coordinate the Newton polish carried onto a bound.
fn polished() -> OuterCriterionCertificate {
    let face = RailFaceKind::LimitModel;
    OuterCriterionCertificate {
        lambdas_railed: vec![0],
        railed_facts: vec![RailedCoordinateFact {
            index: 0,
            theta: -19.63,
            lower: -19.63,
            upper: 20.0,
            margin: 0.5,
            face,
        }],
        newton_polish: Some(NewtonPolishRecord {
            lambda_sq_before: 1.0e-4,
            lambda_sq_after: 0.0,
            decreases: vec![6.3e-5],
            settled: false,
            rails: vec![NewtonPolishRail {
                index: 0,
                from: -17.05,
                to: -19.63,
                decrease: 1.2e-5,
                steps_before: 1,
                face,
            }],
            entry: vec![-17.05, 2.49],
        }),
        ..flat()
    }
}

/// A refusal names the condition that failed, and only indefinite curvature speaks of curvature
/// (#2550). A coordinate of a proven face may release nothing, `c = 0` (#2348); the constant of a
/// probed tail must be larger than its settlement radius (#3565).
#[test]
fn a_refusal_names_the_condition_that_failed() {
    let proven = |index: usize, statistic: f64, tail_constant: f64, value_gap: f64| RailCoordinate {
        index,
        side: AsymptoteSide::Upper,
        tail_constant,
        value_gap,
        estimand_travel_bound: 1e-9,
        evidence: RailTailEvidence::AnalyticFaceProof {
            route: FacePositivityRoute::PositiveForm,
            statistic,
            band: 1e-12,
        },
    };
    let probed = |tail_constant: f64, extrapolation_radius: f64| RailCoordinate {
        evidence: RailTailEvidence::ProbedTail { gradient_band: 1e-9, extrapolation_radius },
        ..proven(1, 3.5, tail_constant, 2.6e-5)
    };
    let on_rails = |interior_projected_grad_norm: f64, rails: Vec<RailCoordinate>| {
        certificate(OuterStationarityCertificate::AsymptoteRail {
            interior_projected_grad_norm,
            bound: 1e-6,
            rung: rung(),
            rails,
        })
    };
    let first = || proven(0, 3.5, 4.25, 2.6e-5);
    let beside = |second: RailCoordinate| on_rails(1e-9, vec![first(), second]);
    let curved =
        |curvature| OuterCriterionCertificate { curvature, ..on_rails(1e-9, vec![first()]) };
    let malformed = "MALFORMED RAIL #1";
    for (certificate, verdict) in [
        (beside(proven(1, 3.5, 0.0, 2.6e-5)), "stationary"),
        (beside(probed(2e-3, 1e-3)), "stationary"),
        (curved(CurvatureEvidence::NotAvailable), "stationary"),
        (curved(CurvatureEvidence::Measured { psd: false }), "INDEFINITE CURVATURE"),
        (on_rails(1e-2, vec![first()]), "NOT STATIONARY"),
        (on_rails(1e-9, Vec::new()), "CARRIES NO RAIL"),
        (beside(probed(0.0, 0.0)), malformed),
        (beside(probed(5e-4, 1e-3)), malformed),
        (beside(probed(1e-3, 1e-3)), malformed),
        (beside(probed(1e6, f64::INFINITY)), malformed),
        (beside(proven(1, 1e-14, 4.25, 2.6e-5)), malformed),
        (beside(proven(1, 3.5, 4.25, f64::NAN)), malformed),
    ] {
        let summary = certificate.summary();
        assert!(summary.contains(verdict), "{summary}, not {verdict}");
        assert_eq!(certificate.certifies(), verdict == "stationary", "{summary}");
        assert_eq!(summary.contains("CURVATURE"), verdict.contains("CURVATURE"), "{summary}");
    }
}

/// `hessian_psd` is read outside this crate as true, false or absent (#2561). A curvature that was
/// not measured doesn't refuse, and is never reported as admissible (#2578).
#[test]
fn hessian_psd_is_true_false_or_absent_2561() {
    for (curvature, published, evaluated) in [
        (CurvatureEvidence::Measured { psd: true }, Some(true), true),
        (CurvatureEvidence::Measured { psd: false }, Some(false), true),
        (CurvatureEvidence::CriterionContradicted, None, true),
        (CurvatureEvidence::CriterionUnresolvable, None, true),
        (CurvatureEvidence::NotAvailable, None, false),
        (CurvatureEvidence::NotSpent, None, false),
        (CurvatureEvidence::NoEstimand, None, false),
        (CurvatureEvidence::Incomplete { missing: "a term" }, None, false),
    ] {
        let certificate = OuterCriterionCertificate { curvature, ..flat() };
        assert_eq!(certificate.certifies(), published != Some(false), "{curvature:?}");
        if !evaluated {
            let verdict = CurvatureAdmissibility::Unevaluated { evidence: curvature };
            assert_eq!(certificate.curvature_verdict(), verdict);
        }
        let saved = serde_json::to_value(&certificate).expect("a certificate serializes");
        assert_eq!(saved["hessian_psd"], serde_json::json!(published), "{curvature:?}");
        let read: OuterCriterionCertificate =
            serde_json::from_value(saved).expect("and reads back");
        let expected = match published {
            Some(psd) => CurvatureEvidence::Measured { psd },
            None => CurvatureEvidence::NotAvailable,
        };
        assert_eq!(read.curvature, expected, "{curvature:?}");
    }
}

/// A coordinate that the polish carried onto a bound starts the next search from inside (#2954).
#[test]
fn a_polished_coordinate_seeds_the_next_search_from_its_entry_2954() {
    let own = array![-19.63, 2.5];
    assert_eq!(search_seed_from(own.clone(), Some(&flat())), own);
    assert_eq!(search_seed_from(own, Some(&polished())), array![-17.05, 2.5]);
}

/// A prior that still pulls at `λ → ∞` would make the default criterion another one than REML.
#[test]
fn the_default_criterion_has_no_prior_in_the_tail_2450() {
    let prior = FitOptions::default().rho_prior;
    assert!(prior.upper_tail_gradient_vanishes_everywhere(8), "{prior:?}");
}

/// The parts of a Gaussian fit that assemble: `p` coefficients in one block, and one smoothing
/// parameter for each of `traces`.
fn parts(p: usize, traces: &[f64]) -> UnifiedFitResultParts {
    let lambdas = Array1::<f64>::ones(traces.len());
    UnifiedFitResultParts {
        blocks: vec![FittedBlock {
            beta: Array1::zeros(p),
            role: BlockRole::Mean,
            edf: 1.0,
            lambdas: lambdas.clone(),
        }],
        training_sample_size: 64,
        training_response_fingerprint: None,
        log_lambdas: Array1::zeros(traces.len()),
        lambdas,
        likelihood_family: Some(LikelihoodSpec::gaussian_identity()),
        likelihood_scale: LikelihoodScaleMetadata::ProfiledGaussian,
        log_likelihood_normalization: LogLikelihoodNormalization::Full,
        log_likelihood: 0.0,
        deviance: 0.0,
        reml_score: Some(0.0),
        stable_penalty_term: 0.0,
        penalized_objective: Some(0.0),
        outer_iterations: 0,
        outer_gradient_norm: Some(0.0),
        standard_deviation: 1.0,
        covariance_conditional: None,
        covariance_corrected: None,
        inference: Some(FitInference {
            edf_by_block: vec![1.0; traces.len()],
            penalty_block_trace: traces.to_vec(),
            edf_rank_bound: Vec::new(),
            edf_total: 1.0,
            smoothing_correction: None,
            smoothing_correction_method: None,
            smoothing_correction_first_order: None,
            smoothing_correction_absence: None,
            penalized_hessian: UnscaledPrecision::wrap(Array2::eye(p)),
            dispersion: Dispersion::estimated(1.0).expect("a positive dispersion"),
            factorized_standard_errors: None,
            smoothing_correction_factorized: None,
            beta_covariance_frequentist: None,
            coefficient_influence: None,
            weighted_gram: None,
            identified_subspace: None,
        }),
        fitted_link: FittedLinkState::Standard(None),
        geometry: None,
        block_states: Vec::new(),
        pirls_status: PirlsStatus::Converged,
        max_abs_eta: 0.0,
        artifacts: FitArtifacts::default(),
        inner_cycles: 0,
    }
}

fn inference(parts: &mut UnifiedFitResultParts) -> &mut FitInference {
    parts.inference.as_mut().expect("the parts carry inference")
}

fn assembled(parts: UnifiedFitResultParts) -> UnifiedFitResult {
    UnifiedFitResult::try_from_parts(parts).expect("the parts agree")
}

/// A fit is made of a converged inner solve only.
#[test]
fn only_a_converged_inner_solve_gives_a_fit() {
    assembled(parts(2, &[0.0]));
    for status in [
        PirlsStatus::MaxIterationsReached,
        PirlsStatus::LmStepSearchExhausted,
        PirlsStatus::Unstable,
    ] {
        let stopped = UnifiedFitResultParts { pirls_status: status, ..parts(2, &[0.0]) };
        let error = UnifiedFitResult::try_from_parts(stopped).expect_err("it didn't converge");
        let named = matches!(error, EstimationError::FitDidNotConverge { .. });
        assert!(named, "{status:?}: {error:?}");
    }
}

/// A term's degrees of freedom come from the influence matrix (#1356), or without one from the
/// term's own window of the recorded traces. An unpenalized term keeps all its columns (#1219,
/// #1368, #1372).
#[test]
fn a_terms_edf_reads_its_own_columns_and_penalties() {
    let traced = assembled(parts(21, &[0.9, 3.0, 5.0]));
    let mut influenced = parts(11, &[3.0]);
    let kept = Array1::<f64>::from_shape_fn(11, |j| if j == 0 { 1.0 } else { 0.7 });
    inference(&mut influenced).coefficient_influence = Some(Array2::from_diag(&kept));
    let influenced = assembled(influenced);
    for (fit, columns, cursor, penalties, edf) in [
        (&traced, 0..1, 0, 0, 1.0),
        (&traced, 1..11, 1, 1, 7.0),
        (&traced, 11..21, 2, 1, 5.0),
        (&traced, 1..21, 1, 2, 12.0),
        (&influenced, 1..11, 0, 1, 7.0),
    ] {
        let found = fit.per_term_edf(columns.clone(), cursor, penalties);
        assert!((found - edf).abs() < 1e-12, "columns {columns:?}: {found}, not {edf}");
    }
}

/// A Gaussian fit scales `H⁻¹` by its profiled `σ̂²`. A custom family's objective is the complete
/// negative log-likelihood, and its scale is one (gam#2765).
#[test]
fn the_covariance_scale_is_the_profiled_variance_or_one_2765() {
    let mut fit = assembled(UnifiedFitResultParts { standard_deviation: 1.5, ..parts(2, &[0.0]) });
    assert_eq!(fit.coefficient_covariance_scale().expect("a profiled scale"), 2.25);
    fit.likelihood_family = None;
    assert_eq!(fit.coefficient_covariance_scale().expect("a unit scale"), 1.0);
}

/// Every value of every column identifies the training data, to its last bit, and so do the
/// columns' lengths and number (#4556).
#[test]
fn every_value_is_part_of_the_training_datas_identity_4556() {
    let columns: [Array1<f64>; 4] = [
        array![0.0, 0.0, 1.5, 2.0],
        array![3.0, 4.5, 6.0, 7.25],
        array![1.0, 0.0, 1.0, 0.0],
        array![1.0, 1.0, 1.0, 2.0],
    ];
    let identity = |columns: &[Array1<f64>]| {
        let views: Vec<_> = columns.iter().map(|column| column.view()).collect();
        training_response_fingerprint(&views)
    };
    let own = identity(&columns);
    assert_eq!(own, identity(&columns.clone()));
    for column in 0..4 {
        for row in 0..4 {
            let mut moved = columns.clone();
            moved[column][row] = moved[column][row].next_up();
            assert_ne!(own, identity(&moved), "column {column}, row {row}");
        }
        let mut shorter = columns.clone();
        shorter[column] = shorter[column].slice(s![..3]).to_owned();
        assert_ne!(own, identity(&shorter), "column {column}");
    }
    assert_ne!(own, identity(&columns[1..]));
}

/// Smoothing parameters that stand in the joint list were searched for as well: the certificate
/// stays, and without a correction the published covariance is the conditional one (#2898). With
/// none there was no search, and the conditional covariance is the corrected one.
#[test]
fn a_fit_keeps_the_evidence_of_a_search_that_had_something_to_find() {
    let conditional = || Some(Array2::from_diag(&array![2.0, 3.0]));
    let mut joint = parts(2, &[]);
    joint.covariance_conditional = conditional();
    joint.artifacts.joint_log_lambdas = Some(array![0.4, -1.3]);
    joint.artifacts.criterion_certificate = Some(flat());
    joint.outer_gradient_norm = Some(2e-7);
    joint.outer_iterations = 7;
    let joint = assembled(joint);
    assert!(joint.convergence_evidence().outer_certificate().is_some());
    assert!(joint.artifacts.criterion_certificate.is_some());
    assert_eq!((joint.outer_iterations, joint.outer_gradient_norm), (7, Some(2e-7)));
    assert_eq!(joint.convergence_evidence().outer_iterations(), 7);
    assert!(joint.beta_covariance().is_some() && joint.beta_covariance_corrected().is_none());
    assert_eq!(joint.published_covariance_mode(), InferenceCovarianceMode::Conditional);

    let mut none = parts(2, &[]);
    none.covariance_conditional = conditional();
    none.artifacts.criterion_certificate = Some(OuterCriterionCertificate {
        curvature: CurvatureEvidence::NoEstimand,
        ..certificate(OuterStationarityCertificate::AnalyticGradient {
            grad_norm: 0.0,
            projected_grad_norm: 0.0,
            bound: 0.0,
            rung: StationarityRung::EMPTY_ESTIMAND.into(),
        })
    });
    none.outer_iterations = 1;
    let none = assembled(none);
    assert!(none.convergence_evidence().outer_certificate().is_none());
    assert!(none.artifacts.criterion_certificate.is_none());
    assert_eq!((none.outer_iterations, none.outer_gradient_norm), (0, None));
    assert_eq!(none.convergence_evidence().outer_iterations(), 0);
    assert_eq!(none.beta_covariance_corrected(), none.beta_covariance());
}

/// The published standard errors are the roots of the published covariances' diagonals, also after
/// a correction, which reaches both covariances or neither (#2943, #2955).
#[test]
fn standard_errors_are_those_of_the_published_covariances() {
    let conditional = array![[2.0, 0.3], [0.3, 3.0]];
    let corrected = array![[2.5, 0.4], [0.4, 3.5]];
    let mut fit = assembled(UnifiedFitResultParts {
        covariance_conditional: Some(conditional.clone()),
        covariance_corrected: Some(corrected.clone()),
        ..parts(2, &[0.0])
    });
    let agree = |fit: &UnifiedFitResult| {
        for (errors, covariance) in [
            (fit.beta_standard_errors(), fit.beta_covariance()),
            (fit.beta_standard_errors_corrected(), fit.beta_covariance_corrected()),
        ] {
            let (errors, covariance) = (errors.expect("errors"), covariance.expect("a covariance"));
            for (error, variance) in errors.iter().zip(covariance.diag()) {
                assert!((error * error - variance).abs() <= 4.0 * f64::EPSILON * variance);
            }
        }
    };
    agree(&fit);
    for refused in [Array2::zeros((3, 3)), Array2::from_diag(&array![0.0, -4.0])] {
        assert!(fit.add_coefficient_covariance_correction(&refused).is_err());
        assert_eq!(fit.covariance_conditional, Some(conditional.clone()));
        assert_eq!(fit.covariance_corrected, Some(corrected.clone()));
    }
    let correction = array![[0.5, -0.1], [-0.1, 0.25]];
    fit.add_coefficient_covariance_correction(&correction).expect("the correction fits");
    assert_eq!(fit.covariance_conditional, Some(&conditional + &correction));
    assert_eq!(fit.covariance_corrected, Some(&corrected + &correction));
    agree(&fit);

    let rounded = assembled(UnifiedFitResultParts {
        covariance_conditional: Some(array![[2.0, 0.0], [0.0, -1.0e-17]]),
        ..parts(2, &[0.0])
    });
    assert_eq!(rounded.beta_standard_errors().expect("errors")[1], 0.0);
}

/// What is added to the covariances from beside the smoothing parameters leaves the average over them
/// its mean.
#[test]
fn an_added_covariance_leaves_the_average_its_mean() {
    let (root, shift) = (array![[1.0, 0.0], [0.5, 1.0]], array![0.3, -0.2]);
    let around = root.dot(&root.t());
    let column = shift.view().insert_axis(ndarray::Axis(1));
    let mut fit = assembled(UnifiedFitResultParts {
        covariance_conditional: Some(Array2::eye(2)),
        covariance_corrected: Some(&around + &column.dot(&column.t())),
        ..parts(2, &[0.0])
    });
    let law = NormalLaw { shift: Some(shift.clone()), root: Some(root) };
    fit.artifacts.posterior_center = PosteriorCenter::averaged(law);
    let correction = array![[0.5, -0.1], [-0.1, 0.25]];
    fit.add_coefficient_covariance_correction(&correction).expect("the correction fits");
    let mode = InferenceCovarianceMode::SmoothingCorrected;
    let (mean, covariance) = fit.posterior_moments(mode).expect("a centre").expect("a covariance");
    assert_eq!(mean, &fit.beta + &shift);
    let expected = around + correction;
    for (found, expected) in covariance.iter().zip(&expected) {
        assert!((found - expected).abs() <= 1e-14, "{covariance} is not {expected}");
    }
}

fn factorized_correction(rows: Array2<f64>) -> FactorizedSmoothingCorrection {
    FactorizedSmoothingCorrection {
        factors: SmoothingFactors::first_order(rows),
        standard_errors: array![3.0, 4.0],
    }
}

/// Without a covariance the errors solved from a factorization are published, with their own
/// correction for the smoothing (#2960, #3283).
#[test]
fn errors_from_a_factorization_stand_without_a_covariance() {
    let mut alone = parts(2, &[0.0]);
    inference(&mut alone).factorized_standard_errors = Some(array![1.0, 2.0]);
    inference(&mut alone).smoothing_correction_factorized =
        Some(factorized_correction(array![[0.5], [-1.5]]));
    let mut fit = assembled(alone);
    assert_eq!(fit.beta_standard_errors(), Some(array![1.0, 2.0]));
    assert_eq!(fit.beta_standard_errors_corrected(), Some(array![3.0, 4.0]));
    assert_eq!(fit.published_covariance_mode(), InferenceCovarianceMode::SmoothingCorrected);
    assert!(fit.add_coefficient_covariance_correction(&Array2::eye(2)).is_err());
}

/// Parts that contradict each other are refused by name (#2955, #3283).
#[test]
fn parts_that_contradict_each_other_are_refused() {
    let cases: [(&str, fn(&mut UnifiedFitResultParts)); 6] = [
        ("conditional covariance has an invalid diagonal", |parts| {
            parts.covariance_conditional = Some(array![[-1.0, 0.0], [0.0, 2.0]]);
        }),
        ("smoothing-corrected covariance has an invalid diagonal", |parts| {
            parts.covariance_corrected = Some(array![[-1.0, 0.0], [0.0, 2.0]]);
        }),
        ("beside a conditional covariance", |parts| {
            parts.covariance_conditional = Some(array![[4.0, 0.0], [0.0, 9.0]]);
            inference(parts).factorized_standard_errors = Some(array![1.0, 2.0]);
        }),
        ("factorized smoothing correction beside", |parts| {
            inference(parts).smoothing_correction_factorized =
                Some(factorized_correction(array![[0.5], [-1.5]]));
        }),
        ("factorized smoothing correction shape mismatch", |parts| {
            inference(parts).factorized_standard_errors = Some(array![1.0, 2.0]);
            inference(parts).smoothing_correction_factorized =
                Some(factorized_correction(array![[0.5]]));
        }),
        ("training_sample_size", |parts| parts.training_sample_size = 0),
    ];
    for (reason, change) in cases {
        let mut changed = parts(2, &[0.0]);
        change(&mut changed);
        let error = UnifiedFitResult::try_from_parts(changed).expect_err(reason).to_string();
        assert!(error.contains(reason), "{error}, not {reason}");
    }
}

/// A saved fit reads back as it was: its covariances, its search and polish (#2954), its choice of
/// a mode (#2661), its rank bounds (#2901) and what identifies its data (#4556). Without the number
/// of rows or the choice of a mode it is refused.
#[test]
fn a_saved_fit_reads_back_as_it_was() {
    let mut full = UnifiedFitResultParts {
        training_sample_size: 73,
        training_response_fingerprint: Some(0x0123_4567_89ab_cdef),
        covariance_conditional: Some(array![[2.0, 0.3], [0.3, 3.0]]),
        covariance_corrected: Some(array![[2.5, 0.4], [0.4, 3.5]]),
        outer_gradient_norm: Some(2e-7),
        outer_iterations: 7,
        ..parts(2, &[0.0])
    };
    inference(&mut full).edf_rank_bound = vec![crate::estimate::EdfRankBound::Uncertified {
        smallest_pivot: -3.3509,
        band: 1.0e-15,
    }];
    full.artifacts.criterion_certificate = Some(polished());
    full.artifacts.coefficient_mode_selection =
        CoefficientModeSelection::SeedSelected { reason: "the continuation declined".to_string() };
    let fit = assembled(full);
    fit.validate_numeric_finiteness().expect("a fit assembles again from its own fields");
    let saved = serde_json::to_value(&fit).expect("a fit serializes");
    let read: UnifiedFitResult = serde_json::from_value(saved.clone()).expect("and reads back");
    assert_eq!(serde_json::to_value(&read).expect("a fit serializes"), saved);
    assert_eq!(read.training_response_fingerprint(), Some(0x0123_4567_89ab_cdef));
    assert_eq!(read.wald_residual_degrees_of_freedom(), Some(72.0));
    assert_eq!(read.edf_rank_bound(), fit.edf_rank_bound());

    let mut without = saved.clone();
    without.as_object_mut().expect("an object").remove("training_sample_size");
    let mut empty = saved;
    empty["training_sample_size"] = serde_json::json!(0);
    for (broken, reason) in [(without, "training_sample_size"), (empty, "nonzero")] {
        let read = serde_json::from_value::<UnifiedFitResult>(broken);
        let error = read.expect_err(reason).to_string();
        assert!(error.contains(reason), "{error}, not {reason}");
    }
    let mut artifacts = serde_json::to_value(FitArtifacts::default()).expect("they serialize");
    artifacts.as_object_mut().expect("an object").remove("coefficient_mode_selection");
    assert!(serde_json::from_value::<FitArtifacts>(artifacts).is_err());
}

/// A fit of blocks with two and one coefficients in its own frame.
fn two_blocks(beta: &Array1<f64>, hessian: &Array2<f64>, gram: &Array2<f64>) -> UnifiedFitResult {
    let mut both = parts(2, &[0.0]);
    let betas = [beta.slice(s![..2]).to_owned(), beta.slice(s![2..]).to_owned()];
    both.blocks[0].beta = betas[0].clone();
    both.blocks.push(FittedBlock {
        beta: betas[1].clone(),
        role: BlockRole::Scale,
        edf: 1.0,
        lambdas: Array1::zeros(0),
    });
    both.block_states = betas
        .into_iter()
        .map(|beta| gam_problem::ParameterBlockState { beta, eta: Array1::zeros(3) })
        .collect();
    inference(&mut both).penalized_hessian = UnscaledPrecision::wrap(hessian.clone());
    inference(&mut both).weighted_gram = Some(gram.clone());
    both.geometry = Some(FitGeometry {
        coefficient_gauge: Gauge::identity(&[2, 1]),
        penalized_hessian: hessian.clone().into(),
        constrained_posterior: None,
        working: None,
    });
    assembled(both)
}

/// The lift to the saved frame moves every quantity of the coefficients at once: `β` and the block
/// states, and the covariance as `JΣJᵀ` (gam#3021). `H` and `X'WX` stay in the fit's frame, since
/// a rectangular lift has no unique form of them (gam#3346). An influence matrix has none either;
/// the lift is refused, and the fit stays as it was.
#[test]
fn the_lift_to_the_saved_frame_moves_everything_or_nothing() {
    let gram = array![[3.0, 1.0, 0.0], [1.0, 2.0, 0.5], [0.0, 0.5, 2.0]];
    let hessian = array![[4.0, 1.0, 0.0], [1.0, 3.0, 0.5], [0.0, 0.5, 2.0]];
    let covariance = array![[0.3, -0.1, 0.02], [-0.1, 0.4, -0.1], [0.02, -0.1, 0.6]];
    let beta = array![0.5, -1.0, 2.0];
    let frame = Gauge::from_block_transforms(&[Array2::eye(2), array![[0.6], [0.8]]]);
    let mut fit = two_blocks(&beta, &hessian, &gram);
    fit.covariance_conditional = Some(covariance.clone());

    fit.inference.as_mut().expect("inference").coefficient_influence = Some(Array2::eye(3));
    let error = fit.lift_to_saved_frame(&frame).expect_err("no unique form").to_string();
    assert!(error.contains("coefficient influence"), "{error}");
    assert_eq!((&fit.beta, fit.blocks[1].beta.len()), (&beta, 1));

    fit.inference.as_mut().expect("inference").coefficient_influence = None;
    fit.lift_to_saved_frame(&frame).expect("the lift is exact");
    assert_eq!(fit.beta, array![0.5, -1.0, 1.2, 1.6]);
    assert_eq!(fit.blocks[1].beta, array![1.2, 1.6]);
    assert_eq!(fit.block_states[1].beta, array![1.2, 1.6]);
    let lifted = fit.covariance_conditional.as_ref().expect("a covariance");
    assert_eq!(lifted, &frame.lift_covariance(&covariance));
    assert!((lifted[[2, 3]] - 0.6 * 0.8 * 0.6).abs() < 1e-15);
    let geometry = fit.geometry.as_ref().expect("a geometry");
    assert_eq!(geometry.coefficient_gauge.raw_widths(), vec![2, 2]);
    assert_eq!(geometry.coefficient_gauge.reduced_total(), 3);
    assert_eq!(geometry.penalized_hessian.as_array(), &hessian);
    assert_eq!(fit.inference.as_ref().expect("inference").weighted_gram.as_ref(), Some(&gram));
    assert!(fit.saved_frame_weighted_gram().is_err());
    assert!(fit.saved_frame_penalized_hessian().is_err());
    fit.validate_numeric_finiteness().expect("the lifted fit assembles again");
}

/// The same fit as one of two blocks of a custom family, whose scale is one.
fn of_unit_scale(mut fit: UnifiedFitResult) -> UnifiedFitResult {
    fit.likelihood_family = None;
    fit.likelihood_scale = LikelihoodScaleMetadata::Unspecified;
    fit
}

/// The score test belongs to the saved coefficients (gam#3568). A gauge that ties a smooth to a
/// penalized coefficient of another block, however strongly, that holds a further coefficient fixed
/// or that adds a shift, which is an offset (gam#3346), gives the p-value of the fit in the saved
/// frame. So it does when the other coefficient is a random effect and keeps its prior.
#[test]
fn the_score_test_does_not_depend_on_the_gauge_3568() {
    let gram = array![[3.0, 0.5, 0.2], [0.5, 2.0, 0.1], [0.2, 0.1, 1.5]];
    let hessian = &gram + &(Array2::<f64>::eye(3) * 0.7);
    let saved = array![0.3, -0.2, 1.0];
    let p_value = |fit: &UnifiedFitResult, random_effects: &[Range<usize>]| {
        ScoreTestFit::of(fit, random_effects.to_vec())
            .expect("the fit carries its curvatures")
            .test(0..2, EffectPrior::Independent)
            .expect("the term is testable")
            .p_value
    };
    let last = 2..3;
    let beside: [&[Range<usize>]; 2] = [&[], std::slice::from_ref(&last)];
    let in_saved_frame = of_unit_scale(two_blocks(&saved, &hessian, &gram));
    let expected = beside.map(|random| p_value(&in_saved_frame, random));
    assert!(expected.iter().all(|&p| p > 0.0 && p < 1.0));
    assert!((expected[0] - expected[1]).abs() > 1e-4, "the prior of a random effect counts");
    for (coupling, fixed, shift) in [
        (-0.4_f64, 0_usize, 0.0_f64),
        (-0.4, 1, 0.0),
        (-5.0, 0, 0.0),
        (-5.0, 1, 0.0),
        (-0.4, 0, 0.25),
    ] {
        let mix: Array2<f64> = array![[2.0, 1.0, coupling], [0.5, 1.0, 0.3], [0.0, 0.0, 1.0]];
        let first = (0.8 - coupling) / 1.5;
        let theta = array![first, -0.5 - 0.5 * first, 1.0];
        let pull = |form: &Array2<f64>| mix.t().dot(&form.dot(&mix));
        let mut fit = of_unit_scale(two_blocks(&theta, &pull(&hessian), &pull(&gram)));
        let lift = ndarray::concatenate![ndarray::Axis(0), mix, Array2::zeros((fixed, 3))];
        let mut gauge = Gauge::from_t(lift, &[2, 1 + fixed], &[2, 1]);
        gauge.affine_shift = Array1::from_shape_fn(3 + fixed, |i| shift * (i as f64 - 3.0));
        let moved = gauge.affine_shift.clone();
        fit.lift_to_saved_frame(&gauge).expect("a section lifts");
        for ((&beta, own), moved) in fit.beta.iter().zip([0.3, -0.2, 1.0, 0.0]).zip(&moved) {
            assert!((beta - own - moved).abs() <= 1e-14, "{beta}, not {own} + {moved}");
        }
        for (expected, random) in expected.iter().zip(beside) {
            let found = p_value(&fit, random);
            assert!(
                (expected - found).abs() <= 1e-10,
                "coupling {coupling}, {fixed} fixed, shift {shift}, {} random: {expected}, {found}",
                random.len()
            );
        }
        if fixed == 0 {
            let lifted = fit.saved_frame_weighted_gram().expect("a square lift").expect("a gram");
            let gap = (&*lifted - &gram).iter().fold(0.0_f64, |gap, d| gap.max(d.abs()));
            assert!(gap <= 1e-11, "coupling {coupling}: {gap:e}");
        }
    }
}

/// A constrained fit is tested on the face its mode lies on, also where its posterior has no
/// moments (gam#3568). That is the test of the model without the coefficient the active row fixes,
/// whatever the curvature off the face.
#[test]
fn a_fit_without_posterior_moments_keeps_the_score_test_3568() {
    let gram = array![[3.0, 0.5, 0.2], [0.5, 2.0, 0.1], [0.2, 0.1, 1.5]];
    let mut hessian = &gram + &(Array2::<f64>::eye(3) * 0.7);
    hessian[[2, 2]] = -1.0;
    let p_value = |beta: Array1<f64>, row: Array2<f64>, bound: f64| {
        let mut fit = of_unit_scale(two_blocks(&beta, &hessian, &gram));
        let constraints = gam_problem::LinearInequalityConstraints::new(row, array![bound])
            .expect("a finite row");
        let decline = ConePosteriorMomentDecline::at_converged_mode(
            hessian.view(),
            &constraints,
            &beta,
            "the precision is indefinite".to_string(),
        )
        .expect("the mode is feasible");
        assert_eq!(decline.active_rows, vec![0]);
        fit.geometry.as_mut().expect("a geometry").constrained_posterior =
            Some(ConstrainedPosteriorGeometry::with_decline(constraints, beta, decline));
        ScoreTestFit::of(&fit, Vec::new())
            .expect("the face carries a working moment")
            .test(0..1, EffectPrior::Independent)
            .map(|test| test.p_value)
    };
    let on_face = |form: &Array2<f64>| form.slice(s![0..2, 0..2]).to_owned();
    let expected = smooth_score_test(SmoothScoreTestInput {
        working_moment: on_face(&hessian).dot(&array![0.3, -0.2]).view(),
        penalized_hessian: &on_face(&hessian),
        weighted_gram: &on_face(&gram),
        score_gram: &on_face(&gram),
        coeff_range: 0..1,
        prior: EffectPrior::Independent,
        random_effects: &[],
        kept_prior: None,
        prior_uncertainty: None,
        scale: ScoreTestScale::Known { covariance_scale: 1.0 },
    })
    .expect("the model without the fixed coefficient is testable")
    .p_value;
    assert!(expected > 0.0 && expected < 1.0);
    for bound in [0.0, 1.5] {
        let found = p_value(array![0.3, -0.2, bound], array![[0.0, 0.0, 1.0]], bound)
            .expect("the active row leaves the term alone");
        assert!((expected - found).abs() <= 1e-12, "bound {bound}: {expected}, {found}");
    }
    // The row fixes the term itself, at the centre of its penalty and away from it.
    for (at, reason) in [
        (0.0, PValueUnavailable::NotIdentified),
        (0.3, PValueUnavailable::FitCurvatureUnavailable),
    ] {
        let refused = p_value(array![at, -0.2, 1.0], array![[1.0, 0.0, 0.0]], at).err();
        assert_eq!(refused, Some(reason), "fixed at {at}");
    }
}
