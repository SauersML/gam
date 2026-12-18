//! The inner solve with Firth's penalty has to be a Newton solve on every binomial link (#2273).
//!
//! `WorkingState.hessian` is `XᵀWX + S`, without the Jeffreys term's own Hessian. A direction taken
//! from it alone still contracts, but only linearly, and never reaches the certificate. The
//! canonical link and the others take different branches of the direction solve.

use super::*;
use gam_problem::{
    GlmLikelihoodSpec, InverseLink, LikelihoodSpec, LogSmoothingParamsView, ResponseFamily,
    StandardLink,
};
use ndarray::{Array1, Array2};

const TOLERANCE: f64 = 1e-12;

/// Three failures at `x = 1.0, 1.1, 1.2` and three successes at `10.0, 10.1, 10.2`: separated, so
/// only the penalty keeps the mode finite. The column is centred and scaled as in a fit.
fn solve_separated_rows(link: StandardLink) -> PirlsResult {
    let raw = Array1::<f64>::from(vec![1.0, 1.1, 1.2, 10.0, 10.1, 10.2]);
    let scaled = (&raw - raw.sum() / 6.0) / raw.std(0.0);
    let x = Array2::from_shape_fn((6, 2), |(row, column)| [1.0, scaled[row]][column]);
    let y = Array1::<f64>::from(vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    let [weights, offset] = [1.0, 0.0].map(|value| Array1::<f64>::from_elem(6, value));
    let rho = Array1::<f64>::zeros(0);
    let (canonical, _) =
        gam_terms::construction::canonicalize_penalty_specs(&[], &[], 2, "separated rows")
            .expect("no penalty");
    let config = PirlsConfig {
        likelihood: GlmLikelihoodSpec::canonical(LikelihoodSpec::new(
            ResponseFamily::Binomial,
            InverseLink::Standard(link),
        )),
        link_kind: InverseLink::Standard(link),
        max_iterations: 100,
        convergence_tolerance: TOLERANCE,
        firth_bias_reduction: true,
    };
    let problem = PirlsProblem {
        x,
        offset: offset.view(),
        y: y.view(),
        priorweights: weights.view(),
        gaussian_fixed_cache: None,
        glm_first_step_gram: None,
    };
    let penalty = PenaltyConfig {
        canonical_penalties: &canonical,
        reparam_invariant: None,
        p: 2,
        linear_constraints_original: None,
    };
    let rho = LogSmoothingParamsView::new(rho.view()).expect("no smoothing parameter");
    fit_model_for_fixed_rho(rho, problem, penalty, &config, None).expect("a Firth solve").0
}

/// The stored gradient is the one of the penalized objective, Jeffreys score included, because the
/// constrained Laplace term reads its multipliers from it (#2765).
#[test]
fn every_binomial_link_converges_and_stores_the_gradient_of_its_objective() {
    for link in [StandardLink::Logit, StandardLink::Probit, StandardLink::CLogLog] {
        let fit = solve_separated_rows(link);
        assert!(fit.status.is_converged(), "{link:?}: {:?}", fit.status);
        // Newton needs single digits here; linear contraction needed about fifty.
        assert!(fit.iteration <= 30, "{link:?}: {} iterations", fit.iteration);

        let (_, jeffreys_score) = crate::estimate::reml::JeffreysHalfLogDet::new(
            &InverseLink::Standard(link),
            &fit.x_transformed.to_dense(),
            None,
        )
        .and_then(|prior| prior.with_slopes(&fit.final_eta.to_owned()))
        .expect("the Jeffreys term")
        .expect("a density");
        let stored = &fit.penalized_gradient_transformed;
        let without = stored + &jeffreys_score;
        let accepted = TOLERANCE * (1.0 + fit.gradient_natural_scale);
        assert!(stored.dot(stored).sqrt() <= accepted, "{link:?}: {stored} above {accepted:e}");
        assert!(without.dot(&without).sqrt() > accepted, "{link:?}: the score is too small to see");
    }
}

/// `ℓ(β) + ½·log|XᵀWX|` with the probit weight `φ²/(Φ(1−Φ))`, maximized by scipy's Nelder-Mead to
/// about 1e-6. The deviance and the largest `|η|` don't depend on how the column is scaled.
#[test]
fn the_probit_mode_is_the_one_scipy_finds() {
    let fit = solve_separated_rows(StandardLink::Probit);
    assert!((fit.deviance - 1.1201966).abs() <= 5e-6, "deviance {}", fit.deviance);
    assert!((fit.max_abs_eta - 1.37652).abs() <= 1e-4, "largest |eta| {}", fit.max_abs_eta);
}
