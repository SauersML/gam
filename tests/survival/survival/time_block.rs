//! The start and the offsets of the block that holds a survival fit's baseline.

use gam::families::survival::construction::{
    SurvivalBaselineConfig, SurvivalBaselineTarget, SurvivalLikelihoodMode,
    build_survival_time_offsets_for_likelihood,
};
use gam::families::survival::location_scale::project_onto_linear_constraints;
use gam::solver::pirls::LinearInequalityConstraints;
use ndarray::{Array1, Array2, array};

/// The nearest start to `seed` at which no row of `a` gives a negative product.
fn project(a: Array2<f64>, seed: Array1<f64>) -> Result<Array1<f64>, String> {
    let (width, b) = (a.ncols(), Array1::zeros(a.nrows()));
    project_onto_linear_constraints(width, &LinearInequalityConstraints { a, b }, Some(&seed))
}

#[test]
fn a_start_moves_only_as_far_as_the_constraints_ask() {
    // Two opposite inequalities are an equality.
    let equalities = array![[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]];
    for (a, seed, nearest, limit) in [
        (Array2::eye(2), array![2.5, 3.5], array![2.5, 3.5], 1e-12),
        (equalities, array![2.5, 3.5], array![0.0, 0.0], 1e-10),
        (Array2::eye(3), array![0.3, -0.1, 0.5], array![0.3, 0.0, 0.5], 1e-5),
    ] {
        let start = project(a.clone(), seed).expect("a start exists");
        assert!((&start - &nearest).iter().all(|gap| gap.abs() <= limit), "{start} {nearest}");
        assert!(a.dot(&start).iter().all(|&product| product >= -1e-9), "{start}");
    }
}

/// This once ended the process (#374).
#[test]
fn a_start_of_the_wrong_length_is_refused_374() {
    let error = project(Array2::eye(3), array![0.3, -0.1]).expect_err("two numbers for three");
    assert!(error.contains("beta0 length 2 does not match dim 3"), "{error}");
}

#[test]
fn a_weibull_baseline_has_no_hazard_at_time_zero() {
    let weibull = SurvivalBaselineConfig {
        target: SurvivalBaselineTarget::Weibull,
        scale: Some(2.0),
        shape: Some(1.7),
        rate: None,
        makeham: None,
    };
    let zero = array![0.0];
    let mode = SurvivalLikelihoodMode::Transformation;
    let (_, exit, _) =
        build_survival_time_offsets_for_likelihood(&zero, &zero, &weibull, mode, None)
            .expect("offsets at time zero");
    assert_eq!(exit[0].exp(), 0.0);
}
