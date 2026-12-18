//! The report about a single term that needs the training data again: the curvature of a
//! `curv(...)` smooth.

use crate::training_request::standard_training_request;
use gam_data::EncodedDataset;
use gam_models::fit_orchestration::drivers::curvature_inference_forspec;
use gam_models::fit_orchestration::{FitFailure, WorkflowError};
use gam_models::inference::model::FittedModel;
use gam_terms::smooth::{SmoothBasisSpec, SmoothTermSpec};
use serde::Serialize;

/// The curvature `κ` that the data give one `curv(...)` smooth. Every number comes from the
/// profile `V(κ) = min_ℓ V(κ, ℓ)` of the fit's criterion over the kernel range `ℓ`.
#[derive(Clone, Debug, Serialize)]
pub struct TermCurvature {
    pub name: String,
    pub term_idx: usize,
    pub kappa_hat: f64,
    pub ci_lo: f64,
    pub ci_hi: f64,
    /// The interval is open here: the profile was still inside it where the chart ends.
    pub lo_at_bound: bool,
    pub hi_at_bound: bool,
    /// `interior`, or `railed_at_lower_bound` / `railed_at_upper_bound` when the criterion never
    /// turned inside the chart, so that `kappa_hat` is the chart's end and no estimate.
    pub kappa_hat_support: &'static str,
    /// `spherical` or `hyperbolic` when the whole interval has that sign, else `undetermined`.
    pub verdict: &'static str,
    /// `2[V(0) − V(κ̂)]`, referred to `χ²₁`: zero lies inside the family of curvatures.
    pub flatness_lr_stat: f64,
    pub flatness_p_value: f64,
    pub length_scale_hat: f64,
    /// `false` when the formula fixed the range, on which `κ̂` is then conditional.
    pub length_scale_estimated: bool,
    /// `interior`; `distance_kernel_limit` when the range grew until the kernel is the geodesic
    /// distance, so that `length_scale_hat` is a lower bound; or `locally_fixed`.
    pub length_scale_support: &'static str,
}

fn is_curved(term: &SmoothTermSpec) -> bool {
    matches!(term.basis, SmoothBasisSpec::ConstantCurvature { .. })
}

/// The curvature of every `curv(...)` smooth of `model`, with intervals at `level`. Only `κ` and
/// `ℓ` move: the terms and the family are the fit's.
pub fn term_curvatures(
    model: &FittedModel,
    training: &EncodedDataset,
    level: f64,
) -> Result<Vec<TermCurvature>, WorkflowError> {
    if !(level > 0.0 && level < 1.0) {
        return Err(format!("curvature: the level must be between 0 and 1, got {level}").into());
    }
    let spec = model.resolved_termspec.as_ref();
    if !spec.is_some_and(|spec| spec.smooth_terms.iter().any(is_curved)) {
        return Ok(Vec::new());
    }
    let request = standard_training_request(model, training, "curvature")?;
    let terms = request.spec.smooth_terms.iter().enumerate();
    terms
        .filter(|(_, term)| is_curved(term))
        .map(|(term_idx, term)| {
            let report = curvature_inference_forspec(
                request.data.view(),
                request.y.view(),
                request.weights.view(),
                request.offset.view(),
                &request.spec,
                term_idx,
                request.family.clone(),
                level,
            )
            .map_err(|error| {
                FitFailure::from(error).context(format!("curvature of {}", term.name))
            })?;
            Ok(TermCurvature {
                name: term.name.clone(),
                term_idx,
                kappa_hat: report.kappa_hat,
                ci_lo: report.ci.ci_lo,
                ci_hi: report.ci.ci_hi,
                lo_at_bound: report.ci.lo_at_bound,
                hi_at_bound: report.ci.hi_at_bound,
                kappa_hat_support: report.ci.kappa_hat_support.label(),
                verdict: report.ci.verdict.label(),
                flatness_lr_stat: report.flatness.lr_stat,
                flatness_p_value: report.flatness.p_value,
                length_scale_hat: report.length_scale_hat,
                length_scale_estimated: report.length_scale_estimated,
                length_scale_support: report.length_scale_support.label(),
            })
        })
        .collect()
}
