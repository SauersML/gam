//! Reusable inner-loop scratch (`PirlsWorkspace`), the P-IRLS options bundle
//! (`WorkingModelPirlsOptions`), the arrow-Schur structured-inner-solve
//! descriptor, and the arrow-latent snapshot/restore/commit helpers.

use super::*;

/// Scratch of one inner solve. The row buffers are sized by the first iteration
/// that writes them, so a solve that reads only sufficient statistics allocates
/// none (#2435); any `n × p` scratch is streamed through bounded chunks instead.
#[derive(Default)]
pub struct PirlsWorkspace {
    pub eta_buf: Array1<f64>,
    // Gradient helper
    pub weighted_residual: Array1<f64>,
    // Step-halving direction (XΔβ)
    pub delta_eta: Array1<f64>,
    // Reusable n-length buffer for X*β matvec (avoids per-iteration allocation in update).
    pub matvec_buf: Array1<f64>,
    // #1412: device-resident design `X` for the GPU `XᵀWX` Gram. The inner P-IRLS
    // loop rebuilds the Gram once per Newton/LM iterate with the SAME design `X`
    // (only the working weights `w` move), so re-uploading the full n×p `X` on
    // every iterate starves the device on H2D staging (measured ~98% of the
    // pipeline at <20% utilisation). This caches the device-resident `X` keyed on
    // its host data pointer + shape, so the first Gram of an inner solve uploads
    // `X` and every later iterate crosses only the n-vector `w` H2D and the p×p
    // Gram D2H. `None` whenever CUDA is unavailable / the shape is below the GPU
    // Gram threshold / the upload failed — the caller keeps its per-call path.
    pub(crate) resident_design_gram: Option<(
        usize,
        usize,
        usize,
        gam_gpu::linalg_dispatch::ResidentDesignGram,
    )>,
}

#[derive(Clone, Debug)]
pub struct WorkingModelPirlsOptions {
    pub max_iterations: usize,
    pub convergence_tolerance: f64,
    pub max_step_halving: usize,
    pub firth_bias_reduction: bool,
    /// Optional lower bounds on coefficients (same coordinate system as `beta`).
    /// Use `-inf` for unconstrained entries.
    pub coefficient_lower_bounds: Option<Array1<f64>>,
    /// Optional linear inequality constraints in current coefficient coordinates:
    ///   A * beta >= b.
    pub linear_constraints: Option<LinearInequalityConstraints>,
    /// The damping a previous solve ended on. `None` tries the undamped Newton
    /// step first.
    pub initial_lm_lambda: Option<f64>,
}

