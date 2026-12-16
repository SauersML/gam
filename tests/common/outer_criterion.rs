//! A penalized model with one linear predictor: its outer criterion at given `ρ`,
//! the gradient of the criterion, and the fit from a given start.

use super::config;
use gam::data::EncodedDataset;
use gam::estimate::outer_eval_capture::{
    QuadratureMarginalAudit, enable_rho_outer_audit, take_rho_outer_audit,
};
use gam::estimate::{
    ExternalJointHyperEvaluator, ExternalOptimOptions, evaluate_externalcost,
    evaluate_externalgradient,
    optimize_external_designwith_heuristic_log_lambdas,
};
use gam::matrix::DesignMatrix;
use gam::smooth::{BlockwisePenalty, build_term_collection_design};
use gam::types::{InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};
use gam::{FitRequest, materialize};
use gam_problem::estimation_error::EstimationError;
use ndarray::{Array1, Array2};
use std::time::Instant;

pub(crate) struct Problem {
    x: DesignMatrix,
    y: Array1<f64>,
    weights: Array1<f64>,
    offset: Array1<f64>,
    penalties: Vec<BlockwisePenalty>,
    pub(crate) options: ExternalOptimOptions,
}

/// Where the outer search of a fit ended.
pub(crate) struct Optimum {
    pub(crate) log_lambdas: Vec<f64>,
    pub(crate) criterion: f64,
    /// The block correction in the last evaluation of the criterion, if it has one.
    pub(crate) correction: Option<QuadratureMarginalAudit>,
}

/// The inner tolerance is tight because a difference of criteria only has a meaning
/// between converged modes.
fn options(family: LikelihoodSpec, nullspace_dims: Vec<usize>) -> ExternalOptimOptions {
    // The program does this at its start; the block correction needs it.
    gam::init_parallelism();
    ExternalOptimOptions {
        latent_cloglog: None,
        mixture_link: None,
        optimize_mixture: false,
        sas_link: None,
        optimize_sas: false,
        family,
        compute_inference: true,
        skip_rho_posterior_inference: false,
        max_iter: 600,
        tol: 1e-12,
        nullspace_dims,
        linear_constraints: None,
        firth_bias_reduction: None,
        rho_prior: Default::default(),
        persistent_warm_start_store: None,
    }
}

impl Problem {
    pub(crate) fn new(
        (x, y): (Array2<f64>, Array1<f64>),
        penalties: Vec<BlockwisePenalty>,
        nullspace_dims: &[usize],
        response: ResponseFamily,
        link: StandardLink,
    ) -> Self {
        let (weights, offset) = (Array1::ones(y.len()), Array1::zeros(y.len()));
        let family = LikelihoodSpec::new(response, InverseLink::Standard(link));
        let options = options(family, nullspace_dims.to_vec());
        Self { x: x.into(), y, weights, offset, penalties, options }
    }

    /// The standard model that `formula` makes of `data`.
    pub(crate) fn from_formula(formula: &str, data: &EncodedDataset, family: &str) -> Self {
        let model = materialize(formula, data, &config(family)).expect("materialize");
        let FitRequest::Standard(request) = model.request else {
            panic!("`{formula}` does not make a standard request");
        };
        let design = build_term_collection_design(request.data.view(), &request.spec)
            .expect("the design of the request");
        let mut options = options(request.family.clone(), design.nullspace_dims);
        options.linear_constraints = design.linear_constraints;
        Self {
            x: design.design,
            y: (*request.y).clone(),
            weights: (*request.weights).clone(),
            offset: &*request.offset + &design.affine_offset,
            penalties: design.penalties,
            options,
        }
    }

    pub(crate) fn firth(mut self, on: bool) -> Self {
        self.options.firth_bias_reduction = Some(on);
        self
    }

    pub(crate) fn cost(&self, rho: &[f64]) -> Result<f64, EstimationError> {
        evaluate_externalcost(
            self.y.view(),
            self.weights.view(),
            self.x.clone(),
            self.offset.view(),
            &self.penalties,
            &self.options,
            &Array1::from(rho.to_vec()),
        )
    }

    /// The least number of seconds for a value of the criterion at one of the `points`, for an
    /// evaluator that has seen the design before.
    pub(crate) fn seconds_per_value(&self, points: &[Vec<f64>]) -> f64 {
        let mut evaluator = ExternalJointHyperEvaluator::new(
            self.y.view(),
            self.weights.view(),
            &self.x,
            self.offset.view(),
            &self.penalties,
            &self.options,
            "values over ρ",
        )
        .expect("the evaluator");
        let mut seconds = |rho: &[f64]| {
            let start = Instant::now();
            let value = evaluator.evaluate_cost_only(
                &self.x,
                &self.penalties,
                &self.options.nullspace_dims,
                self.options.linear_constraints.clone(),
                &Array1::from(rho.to_vec()),
                self.penalties.len(),
                None,
                "a value over ρ",
                Some(0),
            );
            assert!(value.expect("the criterion").is_finite());
            start.elapsed().as_secs_f64()
        };
        seconds(&self.everywhere(0.0));
        points.iter().map(|rho| seconds(rho)).fold(f64::INFINITY, f64::min)
    }

    /// The criterion, and the block correction in it if there is one.
    #[track_caller]
    pub(crate) fn audited_cost(&self, rho: &[f64]) -> (f64, Option<QuadratureMarginalAudit>) {
        enable_rho_outer_audit();
        let cost = self.cost(rho).expect("outer criterion");
        let audit = take_rho_outer_audit().expect("the evaluation ran on this thread");
        (cost, audit.quadrature_marginal)
    }

    #[track_caller]
    pub(crate) fn gradient(&self, rho: &[f64]) -> Array1<f64> {
        evaluate_externalgradient(
            self.y.view(),
            self.weights.view(),
            self.x.clone(),
            self.offset.view(),
            &self.penalties,
            &self.options,
            &Array1::from(rho.to_vec()),
        )
        .expect("outer gradient")
    }

    /// The gradient against a central difference of the criterion. Every entry must
    /// agree within `tolerance`, relative to its size or to 1e-3 if it is smaller. A
    /// lost term or a wrong sign is an error of order one.
    #[track_caller]
    pub(crate) fn check(&self, case: &str, points: &[&[f64]], step: f64, tolerance: f64) {
        let mut failures = Vec::new();
        for &point in points {
            let analytic = self.gradient(point);
            assert_eq!(analytic.len(), point.len());
            for (k, &exact) in analytic.iter().enumerate() {
                let at = |offset: f64| {
                    let mut moved = point.to_vec();
                    moved[k] += offset;
                    self.cost(&moved).expect("outer criterion")
                };
                let numeric = (at(step) - at(-step)) / (2.0 * step);
                let error = (exact - numeric).abs() / exact.abs().max(numeric.abs()).max(1e-3);
                eprintln!("{case} rho={point:?} [{k}]: {exact:.8e} error {error:.1e}");
                if !(error < tolerance) {
                    failures.push(format!(
                        "rho={point:?} entry {k}: analytic {exact:.8e}, difference {numeric:.8e}, \
                         error {error:.1e}"
                    ));
                }
            }
        }
        assert!(
            failures.is_empty(),
            "{case}: not the derivative of the criterion within {tolerance:.0e}\n{}",
            failures.join("\n")
        );
    }

    /// The point with the same `ρ` in every coordinate.
    pub(crate) fn everywhere(&self, rho: f64) -> Vec<f64> {
        vec![rho; self.penalties.len()]
    }

    /// Search from `ρ = start` in every coordinate, without the inference after it.
    #[track_caller]
    pub(crate) fn fit_from(&self, start: f64) -> Optimum {
        let options = ExternalOptimOptions {
            compute_inference: false,
            skip_rho_posterior_inference: true,
            tol: 1e-8,
            ..self.options.clone()
        };
        enable_rho_outer_audit();
        let fit = optimize_external_designwith_heuristic_log_lambdas(
            self.y.view(),
            self.weights.view(),
            self.x.clone(),
            self.offset.view(),
            self.penalties.clone(),
            Some(&self.everywhere(start)),
            &options,
        )
        .expect("the outer search");
        let audit = take_rho_outer_audit().expect("the search ran on this thread");
        assert!(fit.outer_converged, "the search from {start} did not converge");
        Optimum {
            log_lambdas: fit.log_lambdas.to_vec(),
            criterion: fit.reml_score.expect("the fit has a criterion"),
            correction: audit.quadrature_marginal,
        }
    }
}
