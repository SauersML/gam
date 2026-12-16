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
    // Reusable n-length buffer for X*β matvec (avoids per-iteration allocation in update).
    pub matvec_buf: Array1<f64>,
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

