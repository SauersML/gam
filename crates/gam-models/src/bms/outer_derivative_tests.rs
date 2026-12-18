//! The outer gradient and Hessian of a rigid fit are derivatives of its criterion, in the logs of
//! the strengths and in the log of a length scale.

use super::family::BernoulliMarginalSlopeFamily;
use super::test_support::{five_point_law, rigid_family};
use super::*;
use crate::custom_family::{CustomFamilyBlockPsiDerivative, CustomFamilyHyperLayout, EvalMode};
use crate::fit_orchestration::{FitConfig, FitRequest, materialize};
use crate::spatial_psi_bridge::build_block_spatial_psi_derivatives;
use gam_custom_family::{CustomFamilyJointHyperResult, evaluate_custom_family_joint_hyper};
use gam_terms::basis::{CenterStrategy, MaternBasisSpec, MaternLengthScale, MaternNu};
use gam_terms::smooth::{
    ShapeConstraint, SmoothBasisSpec, SmoothTermSpec, build_term_collection_design,
    freeze_term_collection_from_design, set_spatial_length_scale,
};
use gam_test_support::rng::TestRng;
use ndarray::array;

/// The criterion of `family` at the logs `rho` of its strengths, with as many derivatives as `mode`
/// asks for. `derivatives` and `values` are its other outer coordinates.
///
/// A difference of values is the gradient only where the coefficients are at their optimum, so the
/// inner solution is as exact as it can be.
fn criterion(
    family: &BernoulliMarginalSlopeFamily,
    specs: &[ParameterBlockSpec],
    rho: &Array1<f64>,
    (derivatives, values): (Vec<Vec<CustomFamilyBlockPsiDerivative>>, Array1<f64>),
    mode: EvalMode,
) -> CustomFamilyJointHyperResult {
    let options = BlockwiseFitOptions {
        inner_tol: 1e-12,
        outer_tol: 1e-10,
        ..BlockwiseFitOptions::default()
    };
    let layout =
        CustomFamilyHyperLayout::new(derivatives, Vec::new(), values).expect("outer coordinates");
    let result =
        evaluate_custom_family_joint_hyper(family, specs, &options, rho, &layout, None, mode)
            .expect("an evaluation");
    assert!(result.inner_converged, "the inner solution at {rho}");
    result
}

fn block(name: &str, design: DesignMatrix) -> ParameterBlockSpec {
    ParameterBlockSpec {
        name: name.to_string(),
        offset: Array1::zeros(design.nrows()),
        initial_beta: Some(Array1::zeros(design.ncols())),
        design,
        ..ParameterBlockSpec::defaults()
    }
}

fn penalized_block(name: &str, terms: &TermCollectionDesign) -> ParameterBlockSpec {
    let penalties = terms.penalties_as_penalty_matrix();
    ParameterBlockSpec {
        initial_log_lambdas: Array1::zeros(penalties.len()),
        nullspace_dims: terms.nullspace_dims.clone(),
        penalties,
        ..block(name, terms.design.clone())
    }
}

/// One strength is heavy and the others are light: an error in proportion to a single `λ` does not
/// show where all of them move together. A search asks for the gradient with or without the Hessian,
/// so both are checked, with and without the Jeffreys term, for a score with a law of five values.
#[test]
fn the_outer_gradient_is_that_of_the_criterion_in_the_strengths() {
    let mut rng = TestRng::new(0);
    let centers: Vec<[f64; 6]> =
        (0..5).map(|_| std::array::from_fn(|_| 0.9 * rng.normal())).collect();
    let rows: Vec<[f64; 9]> = (0..200)
        .map(|_| {
            let center = centers[(5.0 * rng.unit()) as usize];
            let [a, b, c, d, e, f] = center.map(|at| at + 0.45 * rng.normal());
            let z = rng.normal();
            let group = f64::from(rng.unit() < 0.45);
            let risk = -0.52 + 0.2 * (group - 0.45) + 0.3 * a;
            let slope = 0.55 * (0.25 * b).exp();
            let event = rng.normal() < risk * (1.0 + slope * slope).sqrt() + slope * z;
            [f64::from(event), z, group, a, b, c, d, e, f]
        })
        .collect();
    let headers = ["y", "z", "group", "a", "b", "c", "d", "e", "f"];
    let data = gam_data::EncodedDataset::from_rows(headers, rows);
    let smooth = |centers: usize| format!("s(a, b, c, d, e, f, bs=duchon, centers={centers})");
    let config = FitConfig {
        family: Some("bernoulli-marginal-slope".to_string()),
        z_column: Some("z".to_string()),
        slope_formula: Some(format!("1 + {}", smooth(8))),
        latent_measure: Some("global-empirical".to_string()),
        ..FitConfig::default()
    };
    let model = materialize(&format!("y ~ group + {}", smooth(9)), &data, &config).expect("model");
    let FitRequest::BernoulliMarginalSlope(request) = model.request else {
        panic!("another family");
    };
    let specs = [("marginal", &request.spec.marginalspec), ("slope", &request.spec.slopespec)].map(
        |(name, terms)| {
            let design = build_term_collection_design(request.data, terms).expect("a design");
            penalized_block(name, &design)
        },
    );
    let family_with = |jeffreys_armed: bool| BernoulliMarginalSlopeFamily {
        jeffreys_armed,
        latent_measure: LatentMeasureKind::GlobalEmpirical { grid: five_point_law() },
        weights: Arc::new(request.spec.weights.clone()),
        ..rigid_family(
            request.spec.y.clone(),
            request.spec.z.clone(),
            specs.each_ref().map(|spec| spec.design.clone()),
        )
    };
    let evaluate = |family: &BernoulliMarginalSlopeFamily, rho: &Array1<f64>, mode: EvalMode| {
        criterion(family, &specs, rho, (vec![Vec::new(), Vec::new()], array![]), mode)
    };

    let light = array![3.85, 1.0, -5.22, -1.8, -4.08];
    assert_eq!(specs.iter().map(|spec| spec.penalties.len()).sum::<usize>(), light.len());
    const STEP: f64 = 0.02;
    let mut misses = Vec::new();
    for (jeffreys, heavy) in [(true, 1), (true, 3), (false, 1), (false, 3)] {
        let family = family_with(jeffreys);
        let mut rho = light.clone();
        rho[heavy] = 11.0;
        let gradients = [EvalMode::ValueAndGradient, EvalMode::ValueGradientHessian]
            .map(|mode| evaluate(&family, &rho, mode).gradient);
        for k in 0..rho.len() {
            let value = |steps: f64| {
                let mut moved = rho.clone();
                moved[k] += steps * STEP;
                evaluate(&family, &moved, EvalMode::ValueOnly).objective
            };
            // Central differences of fourth order.
            let want =
                (8.0 * (value(1.0) - value(-1.0)) - (value(2.0) - value(-2.0))) / (12.0 * STEP);
            for (gradient, mode) in gradients.iter().zip(["alone", "with the Hessian"]) {
                let found = gradient[k];
                if !((found - want).abs() <= 1e-6 * (1.0 + want.abs())) {
                    misses.push(format!(
                        "{mode}, Jeffreys {jeffreys}, coordinate {k} at {rho}: {found:.9e}, not \
                         {want:.9e}"
                    ));
                }
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// The coordinates are the logs of the strengths and `ψ = −log(length scale)`. The Hessian is
/// compared along the strengths, along `ψ` and along both at once: only a difference of gradients
/// sees an error in its `ψψ` entry. The centers of the kernel are fixed, so a step in `ψ` moves
/// nothing else (#740).
#[test]
fn the_outer_hessian_is_that_of_the_criterion_in_strengths_and_length_scale_740() {
    const ROWS: usize = 160;
    const STEP: f64 = 1e-4;
    let place = |i: usize| {
        let along = 2.0 * i as f64 / (ROWS as f64 - 1.0) - 1.0;
        [along, 0.6 * (0.41 * i as f64).sin() + 0.25 * along, 0.8 * (0.23 * i as f64).cos()]
    };
    let data = Array2::from_shape_fn((ROWS, 3), |(i, j)| place(i)[j]);
    // Drawn from smooth probabilities with even scatter, so that nothing separates the outcomes.
    let y = Array1::from_shape_fn(ROWS, |i| {
        let [a, b, x] = place(i);
        let odds = (0.5 + 0.7 * x - 0.4 * a + 0.3 * b).exp();
        f64::from(((i * 2_654_435_761) % 1000) as f64 / 1000.0 < odds / (1.0 + odds))
    });
    let z = Array1::from_shape_fn(ROWS, |i| 2.0 * ((i % 9) as f64 + 0.5) / 9.0 - 1.0);
    let marginal =
        Array2::from_shape_fn((ROWS, 2), |(i, j)| if j == 0 { 1.0 } else { place(i)[2] });
    let marginal = DesignMatrix::from(marginal);

    const SCALE: f64 = 1.1;
    let mut terms = TermCollectionSpec {
        level: Default::default(),
        linear_terms: Vec::new(),
        random_effect_terms: Vec::new(),
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "surface".to_string(),
            basis: SmoothBasisSpec::Matern {
                feature_cols: vec![0, 1],
                spec: MaternBasisSpec {
                    periodic: None,
                    center_strategy: CenterStrategy::EqualMass { num_centers: 4 },
                    length_scale: MaternLengthScale::auto_resolved(SCALE),
                    nu: MaternNu::ThreeHalves,
                    include_intercept: false,
                    identifiability: Default::default(),
                    aniso_log_scales: None,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
        }],
    };
    let design = build_term_collection_design(data.view(), &terms).expect("a design");
    terms = freeze_term_collection_from_design(&terms, &design).expect("fixed centers");
    let strengths = design.penalties_as_penalty_matrix().len();
    // The point is moved by `[steps of every strength, steps of ψ]`.
    let at = |[rho, psi]: [f64; 2], mode: EvalMode| {
        let mut terms = terms.clone();
        set_spatial_length_scale(&mut terms, 0, SCALE * (-psi).exp()).expect("a kernel");
        let design = build_term_collection_design(data.view(), &terms).expect("a design");
        let along_psi = build_block_spatial_psi_derivatives(data.view(), &terms, &design)
            .expect("derivatives")
            .expect("a length scale");
        assert_eq!(along_psi.len(), 1, "one length scale");
        let family =
            rigid_family(y.clone(), z.clone(), [marginal.clone(), design.design.clone()]);
        let specs = [block("marginal", marginal.clone()), penalized_block("slope", &design)];
        let rho = Array1::from_elem(strengths, 0.1 + rho);
        criterion(&family, &specs, &rho, (vec![Vec::new(), along_psi], array![psi]), mode)
    };
    let close = |found: f64, want: f64| {
        (found - want).abs() < 2e-6 * (1.0 + found.abs().max(want.abs()))
    };

    let here = at([0.0, 0.0], EvalMode::ValueGradientHessian);
    let hessian = here.outer_hessian.expect("a Hessian");
    assert_eq!(hessian.dim(), (strengths + 1, strengths + 1));
    let [up, down] = [STEP, -STEP].map(|psi| at([0.0, psi], EvalMode::ValueOnly).objective);
    let (found, want) = (here.gradient[strengths], (up - down) / (2.0 * STEP));
    assert!(close(found, want), "the gradient along ψ is {found}, not {want}");

    let mut misses = Vec::new();
    for direction in [[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]] {
        let [up, down] = [STEP, -STEP].map(|step| {
            at(direction.map(|along| along * step), EvalMode::ValueAndGradient).gradient
        });
        let mut along = Array1::from_elem(strengths + 1, direction[0]);
        along[strengths] = direction[1];
        let differences = (up - down) / (2.0 * STEP);
        for (k, (&found, &want)) in hessian.dot(&along).iter().zip(&differences).enumerate() {
            if !close(found, want) {
                misses.push(format!("entry {k} along {direction:?}: {found:.9e}, not {want:.9e}"));
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}
