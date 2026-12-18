#![cfg(test)]
//! Fits, inputs and execution setup shared by the unit tests.

use crate::predict::PredictInput;
use gam_linalg::matrix::DesignMatrix;
use gam_problem::{
    BlockRole, LikelihoodScaleMetadata, LikelihoodSpec, LinearInequalityConstraints,
    LogLikelihoodNormalization,
};
use gam_solve::constrained_posterior::{
    ConePosteriorMomentDecline, ConePropernessEvidence, ConstrainedPosteriorGeometry,
    constrained_posterior_correction_from_covariance,
};
use gam_solve::model_types::{
    FitArtifacts, FitGeometry, FitInference, FittedBlock, FittedLinkState,
    SmoothingCorrectionMethod, UnifiedFitResult, UnifiedFitResultParts,
};
use gam_solve::pirls::PirlsStatus;
use ndarray::{Array1, Array2, array, s};

/// Worker stack for the global Rayon pool these tests fan out through: the
/// stack of gam's own process pool (`gam_runtime::parallel::WORKER_STACK_SIZE`).
const RAYON_WORKER_STACK_SIZE: usize = gam_runtime::parallel::WORKER_STACK_SIZE;

/// The root crate's `gam::init_parallelism` without its CUDA GEMM dispatch hook,
/// which lives in the root crate and is out of this crate's reach.
/// The tests call engine functions directly rather than through
/// `gam_runtime::parallel::install`, so their parallel work lands on rayon's
/// global pool, which this builds with the process pool's worker stack. Only
/// the first call has effect.
pub(crate) fn init_parallelism() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        drop(
            rayon::ThreadPoolBuilder::new()
                .stack_size(RAYON_WORKER_STACK_SIZE)
                .build_global(),
        );
    });
}

/// A converged fit of the given coefficient blocks, each with its effective degrees of freedom.
fn fit_of(
    blocks: Vec<(BlockRole, Array1<f64>, f64)>,
    likelihood_scale: LikelihoodScaleMetadata,
    covariance: Array2<f64>,
    inference: Option<FitInference>,
) -> UnifiedFitResult {
    UnifiedFitResult::try_from_parts(UnifiedFitResultParts {
        blocks: blocks
            .into_iter()
            .map(|(role, beta, edf)| FittedBlock {
                beta,
                role,
                edf,
                lambdas: Array1::zeros(0),
            })
            .collect(),
        training_sample_size: 16,
        training_response_fingerprint: None,
        log_lambdas: Array1::zeros(0),
        lambdas: Array1::zeros(0),
        likelihood_family: Some(LikelihoodSpec::gaussian_identity()),
        likelihood_scale,
        log_likelihood_normalization: LogLikelihoodNormalization::Full,
        log_likelihood: 0.0,
        deviance: 0.0,
        reml_score: Some(0.0),
        stable_penalty_term: 0.0,
        penalized_objective: Some(0.0),
        outer_iterations: 0,
        outer_gradient_norm: None,
        standard_deviation: 1.0,
        covariance_conditional: Some(covariance),
        covariance_corrected: None,
        inference,
        fitted_link: FittedLinkState::Standard(None),
        geometry: None,
        block_states: Vec::new(),
        pirls_status: PirlsStatus::Converged,
        max_abs_eta: 0.0,
        artifacts: FitArtifacts::default(),
        inner_cycles: 0,
    })
    .expect("a test fit")
}

/// A single-block fit under a known unit scale.
pub(crate) fn mean_fit(beta: Array1<f64>, covariance: Array2<f64>) -> UnifiedFitResult {
    fit_of(
        vec![(BlockRole::Mean, beta, 0.0)],
        LikelihoodScaleMetadata::FixedDispersion { phi: 1.0 },
        covariance,
        None,
    )
}

/// A single-block Gaussian fit whose scale was estimated on `16 − p` degrees of freedom.
pub(crate) fn profiled_fit(beta: Array1<f64>, covariance: Array2<f64>) -> UnifiedFitResult {
    let coefficients = beta.len();
    fit_of(
        vec![(BlockRole::Mean, beta, coefficients as f64)],
        LikelihoodScaleMetadata::ProfiledGaussian,
        covariance,
        Some(inference(coefficients)),
    )
}

/// A Gaussian location-scale fit.
pub(crate) fn location_scale_fit(
    beta_mu: Array1<f64>,
    beta_noise: Array1<f64>,
    covariance: Array2<f64>,
) -> UnifiedFitResult {
    fit_of(
        vec![
            (BlockRole::Location, beta_mu, 0.0),
            (BlockRole::Scale, beta_noise, 0.0),
        ],
        LikelihoodScaleMetadata::ProfiledGaussian,
        covariance,
        None,
    )
}

/// The inference record of a fit with unit precision and no penalty.
fn inference(coefficients: usize) -> FitInference {
    FitInference {
        edf_by_block: Vec::new(),
        penalty_block_trace: Vec::new(),
        edf_rank_bound: Vec::new(),
        edf_total: coefficients as f64,
        smoothing_correction: None,
        smoothing_correction_method: None,
        smoothing_correction_first_order: None,
        smoothing_correction_absence: None,
        penalized_hessian: Array2::<f64>::eye(coefficients).into(),
        dispersion: gam_problem::Dispersion::UNIT,
        factorized_standard_errors: None,
        smoothing_correction_factorized: None,
        beta_covariance_frequentist: None,
        coefficient_influence: None,
        weighted_gram: None,
        identified_subspace: None,
    }
}

/// One coefficient with a standard-normal posterior, truncated to `β ≥ 0`.
pub(crate) fn half_normal_fit() -> UnifiedFitResult {
    half_normal_fit_beside(0)
}

/// [`half_normal_fit`] with `free` more coefficients, independent standard normals.
pub(crate) fn half_normal_fit_beside(free: usize) -> UnifiedFitResult {
    let coefficients = 1 + free;
    let ambient = Array2::<f64>::eye(coefficients);
    let center = Array1::<f64>::zeros(coefficients);
    let constraints =
        LinearInequalityConstraints::new(ambient.slice(s![..1, ..]).to_owned(), array![0.0])
            .expect("a half-line constraint");
    let correction =
        constrained_posterior_correction_from_covariance(&ambient, &center, &constraints)
            .expect("the correction")
            .expect("an active half-line");
    let variance_removed = std::f64::consts::FRAC_2_PI;
    let (mut mean, mut covariance) = (center.clone(), ambient.clone());
    mean[0] = variance_removed.sqrt();
    covariance[[0, 0]] -= variance_removed;
    let mut fit = mean_fit(mean, covariance);
    fit.geometry = Some(FitGeometry {
        coefficient_gauge: gam_problem::gauge::Gauge::identity(&[coefficients]),
        penalized_hessian: ambient.into(),
        constrained_posterior: Some(ConstrainedPosteriorGeometry::with_moments(
            constraints,
            center.clone(),
            center,
            Some(correction),
        )),
        working: None,
    });
    fit
}

/// [`half_normal_fit`] with the smoothing correction `C = correction` (gam#3229). Its mode is on the
/// wall with no slope to keep, so the corrected law is the half-normal `|N(0, 1 + C)|`.
pub(crate) fn corrected_half_normal_fit(correction: f64) -> UnifiedFitResult {
    let mut fit = half_normal_fit();
    let correction = array![[correction]];
    let (ambient, law) = fit
        .geometry
        .as_ref()
        .and_then(|geometry| geometry.constrained_posterior.as_ref())
        .expect("a constrained posterior")
        .smoothing_corrected(&array![[1.0]], &correction, &array![0.0])
        .expect("the corrected law");
    let covariance = law.covariance(&ambient).expect("its covariance");
    fit.log_lambdas = array![0.0];
    fit.lambdas = array![1.0];
    fit.blocks[0].lambdas = array![1.0];
    fit.covariance_corrected = Some(covariance);
    let method = SmoothingCorrectionMethod::FirstOrderIdentifiedSubspace {
        active_rank: 1,
        rho_dimension: 1,
    };
    fit.inference = Some(FitInference {
        edf_by_block: vec![0.0],
        penalty_block_trace: vec![0.0],
        edf_total: 0.0,
        smoothing_correction: Some(correction),
        smoothing_correction_method: Some(method),
        ..inference(1)
    });
    fit
}

/// [`corrected_half_normal_fit`] with the moments of its posterior declined.
pub(crate) fn declined_half_normal_fit() -> UnifiedFitResult {
    let mut fit = corrected_half_normal_fit(0.5);
    let posterior = &mut fit.geometry.as_mut().expect("fit geometry").constrained_posterior;
    let constraints = posterior.take().expect("a constrained posterior").constraints;
    *posterior = Some(ConstrainedPosteriorGeometry::with_decline(
        constraints,
        array![0.0],
        ConePosteriorMomentDecline {
            ambient_precision_failure: "a test".to_string(),
            properness: ConePropernessEvidence::CertificationFailed {
                reason: "a test".to_string(),
            },
            active_rows: Vec::new(),
        },
    ));
    fit
}

pub(crate) fn input_of(design: Array2<f64>, offset: Array1<f64>) -> PredictInput {
    PredictInput {
        design: DesignMatrix::from(design),
        offset,
        design_noise: None,
        offset_noise: None,
        auxiliary_scalar: None,
        auxiliary_matrix: None,
    }
}

/// `rows` rows of intercept-only designs for both blocks of a two-predictor model.
pub(crate) fn intercepts(offset: Array1<f64>, offset_noise: Array1<f64>) -> PredictInput {
    let ones = Array2::ones((offset.len(), 1));
    PredictInput {
        design_noise: Some(DesignMatrix::from(ones.clone())),
        offset_noise: Some(offset_noise),
        ..input_of(ones, offset)
    }
}
