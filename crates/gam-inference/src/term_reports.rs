//! The reports about single terms that need the training data again: the curvature of a
//! `curv(...)` smooth and the likelihood-ratio test of a penalized smooth.

use crate::training_request::standard_training_request;
use gam_data::EncodedDataset;
use gam_models::fit_orchestration::drivers::{
    SmoothLrReferenceSource, SmoothTermLrInference, curvature_inference_forspec,
    smooth_term_lr_inference_forspec, smooth_term_lr_unavailable_forspec,
};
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
) -> Result<Vec<TermCurvature>, String> {
    if !(level > 0.0 && level < 1.0) {
        return Err(format!("curvature: the level must be between 0 and 1, got {level}"));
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
            .map_err(|error| format!("curvature of {}: {error}", term.name))?;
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

/// The likelihood-ratio test of one penalized smooth against the model without it.
///
/// A smooth that was tested has either `p_value` or `p_value_upper_bound`. One that was not has
/// `unavailable_reason`, a fixed label, and `unavailable_message`, and nothing else. The numbers
/// behind the test are those of [`SmoothTermLrInference`].
#[derive(Clone, Debug, Default, Serialize)]
pub struct SmoothSignificance {
    pub name: String,
    pub term_idx: usize,
    pub p_value: Option<f64>,
    /// `p` is below this, and the accuracy `p_value_bound` does not tell it from zero.
    pub p_value_upper_bound: Option<f64>,
    pub unavailable_reason: Option<&'static str>,
    pub unavailable_message: Option<String>,
    pub statistic_lr: Option<f64>,
    /// The mean of the statistic under the null, `Σ_j w_j`. Not the degrees of freedom of a `χ²`.
    pub ref_df: Option<f64>,
    /// The weights `w_j` of the null law `Σ_j w_j χ²₁`; empty when the fit could not give them.
    pub reference_weights: Option<Vec<f64>>,
    /// `null_spectrum` for the exact law, `spectral_moment_match` for `g·χ²_ν` with its first two
    /// moments, or `unit_weight_fallback`.
    pub reference_source: Option<&'static str>,
    /// The `ν` of `g·χ²_ν`.
    pub reference_chi_square_df: Option<f64>,
    /// The `g` of `g·χ²_ν`.
    pub reference_scale: Option<f64>,
    /// How far the two ways to the moments of the spectrum are apart; rounding error in theory.
    pub reference_moment_residual: Option<f64>,
    /// The residual degrees of freedom behind an estimated Gaussian scale.
    pub reference_residual_df: Option<f64>,
    /// The part of the statistic that is not random when the scale is estimated.
    pub reference_deterministic_offset: Option<f64>,
    /// The corrected p-value as if the smoothing parameters had been given, not chosen.
    pub p_value_conditional: Option<f64>,
    pub p_value_bound: Option<f64>,
    pub bartlett_factor: Option<f64>,
    pub statistic_corrected: Option<f64>,
    pub p_value_uncorrected: Option<f64>,
    pub p_value_corrected: Option<f64>,
    /// The Bartlett correction moves the factor or the p-value by more than a tenth.
    pub material: Option<bool>,
    /// `lawley_lr_fixed_lambda` or `none`.
    pub correction_provenance: Option<&'static str>,
}

impl SmoothSignificance {
    fn unavailable(name: String, term_idx: usize, reason: &'static str, message: String) -> Self {
        Self {
            name,
            term_idx,
            unavailable_reason: Some(reason),
            unavailable_message: Some(message),
            ..Self::default()
        }
    }
}

impl From<SmoothTermLrInference> for SmoothSignificance {
    fn from(test: SmoothTermLrInference) -> Self {
        let reference = test.ref_df_provenance;
        let scale = reference.profiled_scale.as_ref();
        Self {
            name: test.name,
            term_idx: test.term_idx,
            p_value: test.p_value.value(),
            p_value_upper_bound: test.p_value.upper_bound(),
            unavailable_reason: None,
            unavailable_message: None,
            statistic_lr: Some(test.statistic_lr),
            ref_df: Some(test.ref_df),
            reference_source: Some(match reference.source {
                SmoothLrReferenceSource::NullSpectrum => "null_spectrum",
                SmoothLrReferenceSource::SpectralMomentMatch => "spectral_moment_match",
                SmoothLrReferenceSource::UnitWeightFallback => "unit_weight_fallback",
            }),
            reference_chi_square_df: Some(reference.chi_square_df),
            reference_scale: Some(reference.scale),
            reference_moment_residual: reference.moment_residual,
            reference_residual_df: scale.map(|scale| {
                scale.residual_weights.iter().sum::<f64>() + scale.residual_unit_dimension
            }),
            reference_deterministic_offset: scale.map(|scale| scale.deterministic_offset),
            reference_weights: Some(reference.weights),
            p_value_conditional: Some(test.p_value_conditional),
            p_value_bound: Some(test.p_value_bound),
            bartlett_factor: Some(test.bartlett_factor),
            statistic_corrected: Some(test.statistic_corrected),
            p_value_uncorrected: Some(test.p_value_uncorrected),
            p_value_corrected: Some(test.p_value_corrected),
            material: Some(test.material),
            correction_provenance: Some(test.correction.label()),
        }
    }
}

/// The likelihood-ratio test of every penalized smooth of `model`, in the order of the terms. The
/// null fit holds the smooth at zero and every other smoothing parameter at the full fit's.
pub fn smooth_significance(
    model: &FittedModel,
    training: &EncodedDataset,
) -> Result<Vec<SmoothSignificance>, String> {
    if model.resolved_termspec.as_ref().is_some_and(|spec| spec.smooth_terms.is_empty()) {
        return Ok(Vec::new());
    }
    let request = standard_training_request(model, training, "smooth_significance")?;
    let tested = smooth_term_lr_inference_forspec(
        request.data.view(),
        request.y.view(),
        request.weights.view(),
        request.offset.view(),
        &request.spec,
        request.family.clone(),
        &request.options,
    )
    .map_err(|error| format!("smooth_significance: {error}"))?;
    let mut rows: Vec<_> = tested
        .into_iter()
        .map(|report| match report.outcome {
            Ok(test) => test.into(),
            Err(reason) => SmoothSignificance::unavailable(
                report.name,
                report.term_idx,
                reason.label(),
                reason.to_string(),
            ),
        })
        .collect();
    rows.extend(smooth_term_lr_unavailable_forspec(&request.spec).into_iter().map(|term| {
        SmoothSignificance::unavailable(
            term.name,
            term.term_idx,
            term.reason.label(),
            term.reason.explanation().to_string(),
        )
    }));
    rows.sort_by_key(|row| row.term_idx);
    Ok(rows)
}
