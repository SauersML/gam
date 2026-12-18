//! What a fit refuses before it starts, how far a step may go, and which directions of a free block
//! are left to it.

use super::super::family::{
    build_link_deviation_block_from_knots_design_seed_and_weights,
    build_score_warp_deviation_block_from_seed,
};
use super::super::gradient_paths::padded_deviation_seed;
use super::*;
use gam_linalg::faer_ndarray::{FaerEigh, FaerQr};
use gam_solve::estimate::reml::reml_outer_engine::positive_eigenvalue_threshold;
use ndarray::{Axis, array, concatenate};

/// Each change of a valid model is refused with the words that say why. A value one part in 1e12
/// from an outcome is not an outcome: the likelihood would read the value.
#[test]
fn a_model_outside_the_family_is_refused() {
    let terms = || TermCollectionSpec {
        level: Default::default(),
        linear_terms: Vec::new(),
        random_effect_terms: Vec::new(),
        smooth_terms: Vec::new(),
    };
    let valid = BernoulliMarginalSlopeTermSpec {
        y: array![0.0, 1.0, -0.0],
        weights: Array1::ones(3),
        z: array![-1.0, 0.0, 1.0],
        base_link: InverseLink::Standard(StandardLink::Probit),
        marginalspec: terms(),
        slopespec: terms(),
        marginal_offset: Array1::zeros(3),
        slope_offset: Array1::zeros(3),
        frailty: FrailtySpec::None,
        score_warp: None,
        link_dev: None,
        latent_measure: LatentMeasureSpec::default(),
        residual: None,
        outer_start_levels: None,
        declared_latent_law: None,
    };
    let data = Array2::<f64>::zeros((3, 0));
    validate_spec(data.view(), &valid).expect("a valid model");
    type Change = fn(&mut BernoulliMarginalSlopeTermSpec);
    let changes: [(&str, Change); 9] = [
        ("requires link(type=probit)", |spec| {
            spec.base_link = InverseLink::Standard(StandardLink::Logit);
        }),
        ("row mismatch", |spec| spec.z = array![0.0]),
        ("binary y in {0,1}", |spec| spec.y[1] = 1e-12),
        ("binary y in {0,1}", |spec| spec.y[1] = 1.0 - 1e-12),
        ("finite non-negative weights", |spec| spec.weights[1] = f64::NAN),
        ("finite non-negative weights", |spec| spec.weights[1] = -0.5),
        ("finite z values", |spec| spec.z[1] = f64::INFINITY),
        ("finite marginal offsets", |spec| spec.marginal_offset[1] = f64::NAN),
        ("finite slope offsets", |spec| spec.slope_offset[1] = f64::NAN),
    ];
    for (reason, change) in changes {
        let mut spec = valid.clone();
        change(&mut spec);
        let refusal = validate_spec(data.view(), &spec).expect_err(reason);
        assert!(refusal.contains(reason), "{refusal}");
    }
}

/// A step ends where it meets a bound. One that is no number was once taken whole (#2721).
#[test]
fn a_step_that_is_no_number_is_refused_2721() {
    let bounds =
        LinearInequalityConstraints::new(Array2::eye(2), Array1::zeros(2)).expect("bounds");
    let share = |to: Array1<f64>| {
        max_linear_constraint_segment_alpha(&array![1.0, 1.0], &to, &bounds, "the step")
    };
    assert_eq!(share(array![-1.0, 1.0]), Ok(0.5));
    let refusal = share(array![f64::NAN, f64::NAN]).expect_err("no number");
    assert!(refusal.contains("the step") && refusal.contains("cannot be decided"), "{refusal}");
}

/// A free link gives up exactly the directions that its anchors have, down to none. Its outermost
/// ramps are nearly flat over the rows, so its rank can be below its width (#3011): it is what is
/// left beside a column that shares nothing with it.
#[test]
fn a_free_link_keeps_what_its_anchors_lack_3011() {
    let at = Array1::linspace(-0.55, 0.65, 96);
    let config = DeviationBlockConfig { num_internal_knots: 4, ..DeviationBlockConfig::default() };
    let knots = padded_deviation_seed(&at, 1.0, 0.5);
    let link = || {
        build_link_deviation_block_from_knots_design_seed_and_weights(&knots, &at, &config)
            .expect("a link")
    };
    let design = link().runtime.design(&at).expect("a design");
    let left_beside = |anchor: &Array2<f64>| {
        let (mut link, unit) = (link(), Array1::ones(at.len()));
        let anchors = std::slice::from_ref(anchor);
        let outcome = install_bms_flex_block_on_total_jacobian(
            &mut link, &config, &design, anchors, &unit, &at,
        );
        match outcome.expect("a block") {
            FlexCompileOutcome::Reparameterised => link.runtime.basis_dim(),
            FlexCompileOutcome::FullyAliased { .. } => 0,
        }
    };
    let (basis, _) = design.qr().expect("an orthonormal basis");
    let wave =
        Array1::from_shape_fn(at.len(), |i| (0.17 * i as f64).sin() + (0.41 * i as f64).cos());
    let outside = (&wave - &basis.dot(&basis.t().dot(&wave))).insert_axis(Axis(1));
    let (rank, half) = (left_beside(&outside), design.ncols() / 2);
    assert!(0 < half && half < rank && rank <= design.ncols(), "{half} of {rank}");
    let shared = concatenate![Axis(1), basis.slice(s![.., ..half]), outside];
    assert_eq!(left_beside(&shared), rank - half);
    assert_eq!(left_beside(&design), 0);
}

/// A free block leaves out the functions that its highest penalty does not see. So that penalty has
/// full rank, and the penalized Hessian is well conditioned wherever the linear predictor lies.
#[test]
fn the_highest_penalty_of_a_free_block_has_full_rank() {
    let config = DeviationBlockConfig { num_internal_knots: 5, ..DeviationBlockConfig::default() };
    let orders = resolve_deviation_operator_orders(&config).expect("orders");
    let highest = orders.into_iter().max().expect("a penalty");
    let warp =
        build_score_warp_deviation_block_from_seed(&array![-2.0, -1.0, 0.0, 1.0, 2.0], &config);
    let at = array![-2.0, -0.8, -0.1, 0.4, 1.3, 2.1];
    let link = build_link_deviation_block_from_knots_design_seed_and_weights(&at, &at, &config);
    for (what, block) in [("score warp", warp), ("link", link)] {
        let runtime = block.expect("a block").runtime;
        let (penalty, nullity) =
            runtime.integrated_derivative_penalty_with_nullity(highest).expect("a penalty");
        assert_eq!(nullity, 0, "{what}");
        let values = penalty.eigh(faer::Side::Lower).expect("eigenvalues").0.to_vec();
        let least = positive_eigenvalue_threshold(&values);
        assert!(values.iter().all(|&value| value > least), "{what}: {values:?}, above {least}");
    }
}
