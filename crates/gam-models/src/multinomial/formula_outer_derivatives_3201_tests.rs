#![cfg(test)]
//! #3201: a multinomial formula fit declares its exact outer Hessian at every
//! smoothing dimension.
//!
//! The declaration follows the family's capability, never a coordinate count:
//! a fit whose Hessian is withheld searches gradient-only and reaches its
//! terminal certificate with no curvature to price the residual gradient. The
//! two reference-quality fits with 27 outer coordinates (#1561), a
//! smooth-by-factor design and a design with a tensor-product smooth, are held
//! here to the declaration, and their criterion to central differences at
//! those 27 coordinates.

use super::{
    MultinomialFitRequest, PenalizedMultinomialFormulaParts, penalized_multinomial_formula_parts,
};
use crate::custom_family::{
    BlockwiseFitOptions, CustomFamilyHyperLayout, CustomFamilyWarmStart,
    custom_family_outer_derivatives, evaluate_custom_family_joint_hyper,
};
use crate::fit_orchestration::FitConfig;
use crate::multinomial_reml::MultinomialFamily;
use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_problem::{DeclaredHessianForm, Derivative, EvalMode, HessianValue, JointPenaltyBundle};
use ndarray::{Array1, Array2};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Uniform};
use std::f64::consts::PI;
use std::sync::Arc;

const CLASSES: usize = 3;

/// Nine penalty components, each seen through the three class contrasts.
const OUTER_COORDINATES: usize = 27;

/// Central-difference step and relative bars: the constants
/// `crates/gam-models/tests/suite/multinomial_outer_derivatives_1082.rs` grades the
/// six-coordinate criterion with.
const STEP: f64 = 2e-4;
const GRADIENT_RELATIVE_TOLERANCE: f64 = 1e-5;
const HESSIAN_RELATIVE_TOLERANCE: f64 = 2e-4;

fn softmax(eta: [f64; CLASSES]) -> [f64; CLASSES] {
    let largest = eta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mass = eta.map(|value| (value - largest).exp());
    let total: f64 = mass.iter().sum();
    mass.map(|value| value / total)
}

fn encode(headers: [&str; 3], rows: Vec<StringRecord>) -> EncodedDataset {
    let headers = headers.into_iter().map(String::from).collect();
    encode_recordswith_inferred_schema(headers, rows).expect("three-class table")
}

fn formula_parts(data: &EncodedDataset, formula: &str) -> PenalizedMultinomialFormulaParts {
    let config = FitConfig::default();
    penalized_multinomial_formula_parts(&MultinomialFitRequest::new(data, formula, &config))
        .expect("production parts of the formula fit")
}

/// The smooth-by-factor reference-quality fit
/// (`tests/quality/families/quality_vs_vgam_multinomial_smooth_by_factor.rs`):
/// 90 rows in each of three groups, class log-odds a group-specific ramp in `x`.
fn smooth_by_factor_parts() -> PenalizedMultinomialFormulaParts {
    let mut rng = StdRng::seed_from_u64(0x5A7B_1234);
    let covariate = Uniform::new(-1.5_f64, 1.5_f64).expect("covariate range");
    let unit = Uniform::new(0.0_f64, 1.0_f64).expect("unit range");
    let mut rows = Vec::new();
    for group in 0..3 {
        let g = group as f64;
        for _ in 0..90 {
            let x = covariate.sample(&mut rng);
            let probabilities = softmax([
                3.5 * ((2.2 - 1.6 * g) * (x - (-0.6 + 0.6 * g))).tanh() + (1.0 - g),
                3.2 * ((-1.4 - 0.7 * g) * (x - (0.4 - 0.5 * g))).tanh() + (-0.8 + 0.9 * g),
                0.0,
            ]);
            let draw = unit.sample(&mut rng);
            let mut cumulative = 0.0;
            let mut class = CLASSES - 1;
            for (candidate, probability) in probabilities.iter().enumerate() {
                cumulative += probability;
                if draw <= cumulative {
                    class = candidate;
                    break;
                }
            }
            rows.push(StringRecord::from(vec![
                format!("{x}"),
                format!("g{group}"),
                format!("c{class}"),
            ]));
        }
    }
    formula_parts(
        &encode(["x", "group", "y"], rows),
        "y ~ s(x, bs='tps', k=5) + s(x, by=group, bs='tps', k=5)",
    )
}

/// The decision-boundary reference-quality fit
/// (`tests/quality/families/quality_vs_synthetic_multinomial_deviance_identity.rs`):
/// the training rows of a 400-point low-discrepancy design on a cyclic and a
/// linear covariate, under a cyclic, a thin-plate and a tensor-product smooth.
fn tensor_parts() -> PenalizedMultinomialFormulaParts {
    let stride = [2.0_f64.sqrt().fract(), 3.0_f64.sqrt().fract()];
    let mut position = [0.12_f64, 0.37_f64];
    let mut state = 0x1082_0085_u64;
    let mut rows = Vec::new();
    for index in 0..400 {
        position[0] = (position[0] + stride[0]).fract();
        position[1] = (position[1] + stride[1]).fract();
        let x1 = 2.0 * PI * position[0];
        let x2 = -3.0 + 6.0 * position[1];
        let probabilities = softmax([1.5 * x1.sin(), -0.8 * x1.cos() * x2, 0.0]);
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let draw = (state >> 11) as f64 / (1u64 << 53) as f64;
        let class = if draw < probabilities[0] {
            "A"
        } else if draw < probabilities[0] + probabilities[1] {
            "B"
        } else {
            "C"
        };
        // Every row with `index % 10 < 3` is that case's held-out split.
        if index % 10 >= 3 {
            rows.push(StringRecord::from(vec![
                format!("{x1:.17e}"),
                format!("{x2:.17e}"),
                class.to_string(),
            ]));
        }
    }
    formula_parts(
        &encode(["x1", "x2", "y"], rows),
        "y ~ s(x1, bs='cyclic', k=8) + s(x2, bs='tps', k=5) + te(x1, x2, bs=c('cyclic','tps'))",
    )
}

/// Under the options the formula fit hands the custom-family driver, both
/// designs declare the family's own capability: an analytic gradient and an
/// exact Hessian, with the Jeffreys term disarmed (the probe every fit starts
/// with) and armed (the refit under separation evidence).
#[test]
fn formula_fits_declare_their_exact_outer_hessian_at_27_coordinates() {
    for parts in [smooth_by_factor_parts(), tensor_parts()] {
        assert_eq!(parts.family.joint_smoothing_dimension(), OUTER_COORDINATES);
        for armed in [false, true] {
            let family = parts.family.clone().with_joint_jeffreys_term(armed);
            assert_eq!(
                custom_family_outer_derivatives(&family, &parts.blocks, &parts.options),
                (Derivative::Analytic, DeclaredHessianForm::Either),
                "Jeffreys armed={armed}: the fit must declare an analytic gradient and an exact \
                 outer Hessian"
            );
        }
    }
}

/// `|analytic − difference|` as a fraction of its bar
/// `tolerance · (1 + max(|analytic|, |difference|))`.
fn gap_over_bar(analytic: f64, difference: f64, tolerance: f64) -> f64 {
    (analytic - difference).abs() / (tolerance * (1.0 + analytic.abs().max(difference.abs())))
}

fn dense(hessian: &HessianValue) -> &Array2<f64> {
    let HessianValue::Dense(hessian) = hessian else {
        panic!("the criterion must supply dense exact outer curvature");
    };
    hessian
}

/// Grades the analytic outer derivatives against central differences, entry by
/// entry, at the seed and at one interior point: the gradient against
/// differences of the criterion, and each Hessian column against differences
/// of the gradient. Every probe re-solves the inner mode.
///
/// `armed` arms the Jeffreys term on its derived span. The term is
/// conditioning-gated and can vanish at a point. An armed check therefore
/// requires the term to move the interior Hessian past the grading bar: below
/// it, the check would grade only the unarmed criterion.
fn check_outer_derivatives(parts: PenalizedMultinomialFormulaParts, armed: bool) {
    let unarmed_family = parts.family.clone().with_joint_jeffreys_term(false);
    let family = parts.family.clone().with_joint_jeffreys_term(armed);
    let specs = &parts.blocks;
    let options = BlockwiseFitOptions {
        inner_tol: 1e-10,
        ..parts.options.clone()
    };
    let layout = CustomFamilyHyperLayout::new(vec![vec![]; specs.len()], vec![], Array1::zeros(0))
        .expect("rho-only layout");
    let joint_specs = Arc::new(
        family
            .equivariant_class_penalty_specs()
            .expect("class-function penalties"),
    );
    let total_p = specs.iter().map(|spec| spec.design.ncols()).sum();
    let evaluate = |family: &MultinomialFamily,
                    rho: &Array1<f64>,
                    warm: Option<&CustomFamilyWarmStart>,
                    mode: EvalMode| {
        let mut point_options = options.clone();
        point_options.joint_penalties = Some(Arc::new(
            JointPenaltyBundle::new(Arc::clone(&joint_specs), rho.to_vec(), total_p)
                .expect("finite joint penalty strengths"),
        ));
        let evaluation = evaluate_custom_family_joint_hyper(
            family,
            specs,
            &point_options,
            &Array1::zeros(0),
            &layout,
            warm,
            mode,
        )
        .expect("fixed joint-rho Laplace criterion");
        assert!(
            evaluation.inner_converged,
            "the inner mode did not converge at rho={rho}"
        );
        evaluation
    };
    let seed = Array1::from_iter(joint_specs.iter().map(|spec| spec.initial_log_lambda));
    let interior = Array1::from_shape_fn(OUTER_COORDINATES, |i| {
        -3.0 + 1.5 * (i as f64 / (OUTER_COORDINATES - 1) as f64 - 0.5)
    });
    for (point, rho, jeffreys_must_move_hessian) in
        [("seed", seed, false), ("interior", interior, armed)]
    {
        let center = evaluate(&family, &rho, None, EvalMode::ValueGradientHessian);
        assert_eq!(center.gradient.len(), OUTER_COORDINATES);
        let hessian = dense(&center.outer_hessian);
        if jeffreys_must_move_hessian {
            let unarmed = evaluate(&unarmed_family, &rho, None, EvalMode::ValueGradientHessian);
            let moved = hessian
                .iter()
                .zip(dense(&unarmed.outer_hessian))
                .map(|(&with_term, &without)| {
                    gap_over_bar(with_term, without, HESSIAN_RELATIVE_TOLERANCE)
                })
                .fold(0.0_f64, f64::max);
            eprintln!(
                "[3201-MULTINOMIAL] {point}: the Jeffreys term moves the outer Hessian by \
                 {moved:.2e} of its bar"
            );
            assert!(
                moved > 1.0,
                "{point}: the Jeffreys term moves the outer Hessian by {moved:e} of its bar, so \
                 this check grades only the unarmed criterion"
            );
        }
        let mut worst_gradient = 0.0_f64;
        let mut worst_hessian = 0.0_f64;
        for axis in 0..OUTER_COORDINATES {
            let mut plus_rho = rho.clone();
            let mut minus_rho = rho.clone();
            plus_rho[axis] += STEP;
            minus_rho[axis] -= STEP;
            let plus = evaluate(
                &family,
                &plus_rho,
                Some(&center.warm_start),
                EvalMode::ValueAndGradient,
            );
            let minus = evaluate(
                &family,
                &minus_rho,
                Some(&center.warm_start),
                EvalMode::ValueAndGradient,
            );
            let analytic = center.gradient[axis];
            let difference = (plus.objective - minus.objective) / (2.0 * STEP);
            let gap = gap_over_bar(analytic, difference, GRADIENT_RELATIVE_TOLERANCE);
            assert!(
                gap <= 1.0,
                "armed={armed}, {point}, gradient {axis}: analytic={analytic}, \
                 difference={difference}"
            );
            worst_gradient = worst_gradient.max(gap);
            for row in 0..OUTER_COORDINATES {
                let analytic = hessian[[row, axis]];
                let difference = (plus.gradient[row] - minus.gradient[row]) / (2.0 * STEP);
                let gap = gap_over_bar(analytic, difference, HESSIAN_RELATIVE_TOLERANCE);
                assert!(
                    gap <= 1.0,
                    "armed={armed}, {point}, Hessian ({row},{axis}): analytic={analytic}, \
                     difference={difference}"
                );
                worst_hessian = worst_hessian.max(gap);
            }
        }
        eprintln!(
            "[3201-MULTINOMIAL] armed={armed} {point}: worst gradient gap {worst_gradient:.2e} \
             of its bar, worst Hessian gap {worst_hessian:.2e} of its bar"
        );
    }
}

#[test]
fn smooth_by_factor_outer_derivatives_match_the_criterion_at_27_coordinates() {
    check_outer_derivatives(smooth_by_factor_parts(), false);
}

#[test]
fn smooth_by_factor_jeffreys_outer_derivatives_match_the_criterion_at_27_coordinates() {
    check_outer_derivatives(smooth_by_factor_parts(), true);
}

#[test]
fn tensor_outer_derivatives_match_the_criterion_at_27_coordinates() {
    check_outer_derivatives(tensor_parts(), false);
}
