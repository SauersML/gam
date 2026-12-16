#![cfg(test)]
//! Fits, inputs and execution setup shared by the unit tests.

use crate::PredictInput;
use gam_linalg::matrix::DesignMatrix;
use gam_problem::{
    BlockRole, LikelihoodScaleMetadata, LikelihoodSpec, LinearInequalityConstraints,
    LogLikelihoodNormalization,
};
use gam_solve::constrained_posterior::{
    ConstrainedPosteriorGeometry, DenseNodePrecision, SmoothingMixture, SmoothingMixtureInputs,
    constrained_posterior_correction_from_covariance, drift_root,
};
use gam_solve::model_types::{
    FitArtifacts, FitGeometry, FitInference, FittedBlock, FittedLinkState,
    SmoothingCorrectionMethod, UnifiedFitResult, UnifiedFitResultParts,
};
use gam_solve::pirls::PirlsStatus;
use ndarray::{Array1, Array2, array};

/// Worker stack for the global Rayon pool these tests fan out through: the
/// stack of gam's own process pool (`gam_runtime::parallel::WORKER_STACK_SIZE`).
const RAYON_WORKER_STACK_SIZE: usize = gam_runtime::parallel::WORKER_STACK_SIZE;

/// The root crate's `gam::init_parallelism` without its CUDA GEMM dispatch hook,
/// which lives in the root crate and is out of gam-predict's reach. It registers
/// the deterministic Laplace marginal corrector and the rho-posterior escalator.
/// The tests call engine functions directly rather than through
/// `gam_runtime::parallel::install`, so their parallel work lands on rayon's
/// global pool, which this builds with the process pool's worker stack. Only
/// the first call has effect.
pub(crate) fn init_parallelism() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        drop(
            gam_problem::laplace_sampler_contract::set_laplace_marginal_corrector(Box::new(
                gam_inference::hmc_io::HmcIoLaplaceMarginalCorrector,
            )),
        );
        drop(gam_problem::rho_posterior::set_rho_posterior_escalator(
            Box::new(gam_inference::rho_posterior::HmcIoRhoPosteriorEscalator),
        ));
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
        used_device: false,
        outer_iterations: 0,
        outer_converged: true,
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
        constraint_kkt: None,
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
        smoothing_correction_method_first_order: None,
        smoothing_correction_absence: None,
        penalized_hessian: Array2::<f64>::eye(coefficients).into(),
        reparam_qs: None,
        dispersion: gam_problem::Dispersion::UNIT,
        factorized_standard_errors: None,
        smoothing_correction_factorized: None,
        beta_covariance_frequentist: None,
        coefficient_influence: None,
        weighted_gram: None,
        identified_subspace: None,
        working_residual: None,
    }
}

/// One coefficient with a standard-normal posterior, truncated to `β ≥ 0`.
pub(crate) fn half_normal_fit() -> UnifiedFitResult {
    let constraints = LinearInequalityConstraints::new(array![[1.0]], array![0.0])
        .expect("a half-line constraint");
    let correction = constrained_posterior_correction_from_covariance(
        &array![[1.0]],
        &array![0.0],
        &constraints,
    )
    .expect("the correction")
    .expect("an active half-line");
    let variance_removed = 2.0 / std::f64::consts::PI;
    let mut fit = mean_fit(
        array![variance_removed.sqrt()],
        array![[1.0 - variance_removed]],
    );
    fit.geometry = Some(FitGeometry {
        coefficient_gauge: gam_problem::gauge::Gauge::identity(&[1]),
        penalized_hessian: array![[1.0]].into(),
        constrained_posterior: Some(ConstrainedPosteriorGeometry::with_moments(
            constraints,
            array![0.0],
            array![0.0],
            Some(correction),
        )),
        working: None,
    });
    fit
}

/// [`half_normal_fit`] with its smoothing-corrected θ-mixture (gam#3229): the precision `1` is a data
/// curvature `½` and a penalty drift `½`, the centre is on the wall and `V_ρ = rho_variance`, so its
/// two nodes are the half-normals `|N(0, 1/(½ + ½e^δ))|` at `δ = ±√V_ρ`.
pub(crate) fn half_normal_mixture_fit(rho_variance: f64) -> UnifiedFitResult {
    let mut fit = half_normal_fit();
    let precision = array![[1.0]];
    let roots = [drift_root(&array![[0.5]]).expect("a positive drift")];
    let posterior = fit
        .geometry
        .as_mut()
        .and_then(|geometry| geometry.constrained_posterior.as_mut())
        .expect("a constrained posterior");
    let mixture = SmoothingMixture::build(
        SmoothingMixtureInputs {
            center: array![0.0].view(),
            precision_center: array![0.0].view(),
            covariance_scale: 1.0,
            drift_roots: &roots,
            rho_covariance: array![[rho_variance]].view(),
            constraints: &posterior.constraints,
        },
        |weights| DenseNodePrecision::factor(precision.view(), &roots, weights),
    )
    .expect("the half-normal mixture");
    let covariance = mixture.covariance().expect("its covariance").clone();
    posterior
        .set_smoothing_mixture(mixture)
        .expect("the mixture fits its geometry");
    fit.log_lambdas = array![0.0];
    fit.lambdas = array![1.0];
    fit.blocks[0].lambdas = array![1.0];
    fit.covariance_corrected = Some(covariance);
    // The first-order ambient correction the route carries beside the mixture, never read as a law.
    let method = SmoothingCorrectionMethod::FirstOrderIdentifiedSubspace {
        active_rank: 1,
        rho_dimension: 1,
    };
    fit.inference = Some(FitInference {
        edf_by_block: vec![0.0],
        penalty_block_trace: vec![0.0],
        edf_total: 0.0,
        smoothing_correction: Some(array![[0.0]]),
        smoothing_correction_method: Some(method.clone()),
        smoothing_correction_first_order: Some(array![[0.0]]),
        smoothing_correction_method_first_order: Some(method),
        ..inference(1)
    });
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
