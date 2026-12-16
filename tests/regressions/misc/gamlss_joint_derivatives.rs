//! The joint score and Hessian of the families with two predictors are the derivatives of the
//! log-likelihood, also between the predictors and away from the maximum. Expected instead of
//! observed curvature smooths `log σ` too much (#1561).

use gam::ResourcePolicy;
use gam::custom_family::{BlockWorkingSet, CustomFamily, ParameterBlockSpec, ParameterBlockState};
use gam::families::gamlss::{
    BinomialLocationScaleFamily, BinomialMeanWiggleFamily, GaussianLocationScaleFamily,
};
use gam::families::sigma_link::gaussian_resolution_sigma_floor;
use gam::matrix::DesignMatrix;
use gam::types::{InverseLink, StandardLink};
use ndarray::{Array1, Array2, array};

#[test]
fn the_joint_derivatives_are_those_of_the_likelihood() {
    let x = array![[1.0], [0.4], [-0.7], [1.3], [-1.1]];
    let z = array![[0.2], [1.1], [-0.5], [0.7], [-1.4]];
    let designs = [&x, &z];
    let (y, binary) = (array![0.5, -0.1, 0.8, 1.6, -0.4], array![1.0, 0.0, 1.0, 0.0, 1.0]);
    let weights = Array1::ones(5);
    let policy = ResourcePolicy::default_library;
    let logit = InverseLink::Standard(StandardLink::Logit);
    let design = |x: &Array2<f64>| Some(DesignMatrix::from(x.clone()));
    let gaussian = GaussianLocationScaleFamily {
        sigma_floor: gaussian_resolution_sigma_floor(y.view(), weights.view()).expect("a floor"),
        y,
        weights: weights.clone(),
        mu_design: design(&x),
        log_sigma_design: design(&z),
        policy: policy(),
        cached_row_scalars: std::sync::RwLock::new(None),
    };
    let binomial = BinomialLocationScaleFamily {
        y: binary.clone(),
        weights: weights.clone(),
        link_kind: logit.clone(),
        threshold_design: design(&x),
        log_sigma_design: design(&z),
        policy: policy(),
        jeffreys_armed: false,
    };
    // The fixed design gives the second predictor one coefficient, as in the other families.
    let wiggle = BinomialMeanWiggleFamily {
        y: binary,
        weights,
        link_kind: logit,
        wiggle_knots: array![-1.0, -0.3, 0.4, 1.1],
        wiggle_degree: 3,
        policy: policy(),
        frozen_warp_design: Some(std::sync::Arc::new(z.clone())),
    };
    let families: [(&str, &dyn CustomFamily, [f64; 2]); 3] = [
        ("Gaussian location and scale", &gaussian, [0.3, -0.2]),
        ("binomial location and scale", &binomial, [0.1, 0.15]),
        ("binomial with a warped link", &wiggle, [0.05, 0.02]),
    ];

    let specs = designs.map(|x| ParameterBlockSpec {
        name: "a predictor".to_string(),
        design: DesignMatrix::from(x.clone()),
        offset: Array1::zeros(5),
        ..ParameterBlockSpec::defaults()
    });
    for (what, family, at) in families {
        let states = |beta: [f64; 2]| {
            [0, 1].map(|k| ParameterBlockState {
                beta: array![beta[k]],
                eta: designs[k].column(0).to_owned() * beta[k],
            })
        };
        let score = |beta| {
            let joint = family.exact_newton_joint_gradient_evaluation(&states(beta), &specs);
            joint.expect("the score").expect("an exact score").gradient
        };
        let likelihood = |beta| family.evaluate(&states(beta)).expect("a value").log_likelihood;
        let hessian = family.exact_newton_joint_hessian_with_specs(&states(at), &specs);
        let hessian = hessian.expect("the Hessian").expect("an exact Hessian");
        for k in 0..2 {
            let step = 1e-5;
            let [up, down] = [step, -step].map(|step| {
                let mut beta = at;
                beta[k] += step;
                beta
            });
            let slope = (likelihood(up) - likelihood(down)) / (2.0 * step);
            let found = score(at)[k];
            assert!((found - slope).abs() <= 1e-7, "{what}, score {k}: {found}, not {slope}");
            let slopes = (score(down) - score(up)) / (2.0 * step);
            for (found, slope) in hessian.row(k).iter().zip(&slopes) {
                assert!((found - slope).abs() <= 1e-7, "{what}, row {k}: {found}, not {slope}");
            }
        }

        // The inner solver takes the score from the working sets.
        let sets = family.evaluate(&states(at)).expect("a value").blockworking_sets;
        assert_eq!(sets.len(), 2);
        for (k, (set, state)) in sets.iter().zip(states(at)).enumerate() {
            let own = match set {
                BlockWorkingSet::Diagonal { working_response, working_weights } => {
                    let residual = working_weights * &(working_response - &state.eta);
                    designs[k].t().dot(&residual)
                }
                BlockWorkingSet::NaturalDiagonal { score, .. } => designs[k].t().dot(score),
                BlockWorkingSet::ExactNewton { gradient, .. } => gradient.clone(),
            };
            let joint = score(at)[k];
            assert!((own[0] - joint).abs() <= 1e-7, "{what}, set {k}: {own}, not {joint}");
        }
    }
}
