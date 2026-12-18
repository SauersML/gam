//! A model fitted by gam-solve itself has the criterion of the formula fit.
//!
//! gam-solve got the #784 correction of its criterion from outside once, and a caller that had
//! not registered it got a fit without the correction and no word about it.

use csv::StringRecord;
use gam_data::encode_recordswith_inferred_schema;
use gam_models::fit_orchestration::{
    FitConfig, FitRequest, FitResult, fit_from_formula, materialize,
};
use gam_solve::estimate::outer_eval_capture::{enable_rho_outer_audit, take_rho_outer_audit};
use gam_solve::estimate::{FitOptions, fit_gamwith_heuristic_log_lambdas};
use gam_terms::smooth::build_term_collection_design;
use ndarray::Array1;

/// Four groups of five answers. Two groups say yes only, so the likelihood of the groups'
/// variance is far from its Laplace approximation, and the fit needs the correction.
const X: [f64; 20] = [
    0.451, 0.072, 0.882, 0.978, 0.040, 0.633, 0.375, 0.810, 0.005, 0.974, 0.188, 0.662, 0.934,
    0.349, 0.476, 0.954, 0.406, 0.666, 0.365, 0.413,
];
const YES: [u8; 20] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1];
const FORMULA: &str = "y ~ x + group(g)";

#[test]
fn a_fit_asked_of_the_solver_itself_is_the_formula_fit_784() {
    let rows = (0..X.len())
        .map(|i| {
            let fields = [X[i].to_string(), format!("g{}", i / 5), YES[i].to_string()];
            StringRecord::from(fields.to_vec())
        })
        .collect();
    let headers = ["x", "g", "y"].map(str::to_string).to_vec();
    let data = encode_recordswith_inferred_schema(headers, rows).expect("encode the rows");
    let config = FitConfig {
        family: Some("binomial(logit)".to_string()),
        ..FitConfig::default()
    };
    let FitResult::Standard(formula_fit) =
        fit_from_formula(FORMULA, &data, &config).expect("the formula fit")
    else {
        panic!("a logistic model is a standard fit");
    };

    let model = materialize(FORMULA, &data, &config).expect("materialize the model");
    let FitRequest::Standard(request) = model.request else {
        panic!("a logistic model is a standard request");
    };
    let design = build_term_collection_design(request.data.view(), &request.spec)
        .expect("build the design");
    let offset: Array1<f64> = &*request.offset + &design.affine_offset;
    let solve = |preliminary: bool| {
        enable_rho_outer_audit();
        let fit = fit_gamwith_heuristic_log_lambdas(
            design.design.clone(),
            request.y.view(),
            request.weights.view(),
            offset.view(),
            &design.penalties,
            None,
            request.family.clone(),
            &FitOptions {
                // The inference evaluates the criterion elsewhere, and the audit keeps the last
                // one.
                compute_inference: false,
                nullspace_dims: design.nullspace_dims.clone(),
                linear_constraints: design.linear_constraints.clone(),
                preliminary,
                ..request.options.clone()
            },
        )
        .expect("the solver fits the model");
        (fit, take_rho_outer_audit().and_then(|audit| audit.quadrature_marginal))
    };
    let (direct, correction) = solve(false);
    let correction = correction
        .expect("the solver corrects this model's criterion by itself")
        .delta_b;

    // Closer to the formula fit than to a criterion that lacks the correction.
    let own = direct.reml_score().expect("a criterion");
    let formulas = formula_fit.fit.reml_score().expect("a criterion");
    assert!(
        (own - formulas).abs() < 0.5 * correction.abs(),
        "the solver itself ends at {own}, the formula fit at {formulas}, and the correction is \
         {correction}"
    );
    assert!(
        solve(true).1.is_none(),
        "a fit that only starts another search leaves the correction to that one"
    );
}
