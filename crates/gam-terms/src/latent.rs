//! Latent coordinates: a point of `R^d` for each row, which the fit estimates with the rest.
//!
//! The rows of the design of a smooth of a latent move with its points
//! ([`crate::smooth::DesignPointDerivative`]), so the points are outer coordinates of the fit, as a
//! length scale is.
//!
//! A coordinate is a number on the line, whatever the smooth makes of it. A periodic smooth repeats
//! by itself, and a point that walks over a pole of a sphere comes down on the other side. So a
//! coordinate has no edge at which a search could stop, and a prior on it has no jump.
//!
//! ## Gauge fixing
//!
//! The bare data-fit `½‖y − Φ(t)β‖²` is invariant under any diffeomorphism
//! `t ↦ φ(t)` (absorb into a re-fit β), so the inner Hessian in the latent
//! block is singular and IFT breaks. [`LatentIdMode`] enumerates the
//! gauge-fix penalties exposed at the configuration layer:
//!
//! * [`LatentIdMode::AuxPrior`] — iVAE-style auxiliary-conditional prior
//!   `R_id(t,u) = ½ μ ‖t − ĥ(u)‖²` where `ĥ` is a small ridge / linear map
//!   fit internally against the auxiliary `u`. `μ` is REML-selectable like a
//!   smoothing parameter only when the marginal likelihood includes the
//!   log-`μ` normalizer, `ĥ` is at least C¹, and the conditional precision is
//!   positive-definite on the anchored subspace. Under those regularity
//!   conditions this is the principled identifiability fix (Khemakhem et al.
//!   2020).
//! * [`LatentIdMode::DimSelection`] — ARD on each latent axis. One ridge
//!   penalty per axis; REML drives unused axes' precision to infinity only
//!   after `AuxPrior` or a future isometry prior fixes the gauge.
//! * [`LatentIdMode::None`] — no gauge fix. Useful only as an explicit
//!   opt-out; the caller is responsible for separately providing a unique
//!   inner minimum (e.g. via a custom penalty).
//!
//! [`LatentIdMode::IsometryToReference`] (proposal §4(b)) anchors the latent to
//! a caller-supplied reference configuration via `½ μ ‖t − reference‖²` with a
//! REML-selectable `μ`, fixing the gauge without an auxiliary signal `u`.

use faer::Side;
use gam_linalg::faer_ndarray::FaerEigh;
use gam_linalg::triangular::{CholeskyGuard, cholesky_factor_in_place, cholesky_solve_matrix};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use std::sync::Arc;

/// Choice of auxiliary-prior conditional mean estimator `ĥ(u)`.
///
/// `Ridge` is the cheap default that closes form (one `K_u × K_u` eigensolve);
/// `Linear` is the same projection through a Cholesky solve and is intended for
/// auxiliaries `u` that are already low-dimensional and well-conditioned.
#[derive(Debug, Clone, Copy)]
pub enum AuxPriorFamily {
    /// Minimum-norm least squares `t ≈ U · A`, `A = (UᵀU)⁺ Uᵀt`: the projection
    /// of `t` onto the column space of `U`, which the pseudo-inverse determines
    /// uniquely even when `U` is rank deficient. Eigendirections of `UᵀU` inside
    /// the eigensolver band `p·ε·λ_max` resolve no column and are dropped.
    Ridge,
    /// Plain linear projection (no ridge). Errors out at construction if
    /// `UᵀU` is singular.
    Linear,
}

impl AuxPriorFamily {
    /// The family a request names, case-insensitively: `"ridge"` or `"linear"`. The one
    /// spelling every front door parses.
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name.to_ascii_lowercase().as_str() {
            "ridge" => Ok(Self::Ridge),
            "linear" => Ok(Self::Linear),
            other => Err(format!("aux_family must be 'ridge' or 'linear'; got {other:?}")),
        }
    }
}

/// Strength of the auxiliary-prior identifiability penalty.
///
/// `Auto` defers the choice to REML — the strength is added to the outer
/// vector as one extra `ρ`-axis (one log-precision per `LatentCoord`). When
/// the caller supplies an explicit `Fixed(μ)` the strength is held constant
/// throughout the fit; useful for warm-starts and reproducibility. The REML
/// path is valid only with the prior normalizer included, a C¹ conditional
/// mean map, and positive-definite precision on the anchored subspace.
#[derive(Debug, Clone, Copy)]
pub enum AuxPriorStrength {
    Auto,
    Fixed(f64),
}

/// Identifiability / gauge-fix mode for a [`LatentCoordValues`] block.
///
/// `AuxPrior` is currently the only standalone gauge-fixing mode; see the
/// module docstring. `DimSelection` must be paired with `AuxPrior` (or a
/// future isometry mode) by higher-level assembly before fitting.
#[derive(Debug, Clone)]
pub enum LatentIdMode {
    /// Conditional Gaussian prior `p(t | u)` with mean `ĥ(u)` fit by
    /// `family`. The penalty contribution is
    /// `R_id = ½ μ · ‖t − ĥ(u)‖²`. `u` has shape `(n_obs, p)`. If
    /// `strength == Auto`, REML selection of `μ` requires the log-`μ`
    /// normalizer, C¹ regularity of `ĥ`, and positive-definiteness on the
    /// subspace anchored by `u`.
    AuxPrior {
        u: Array2<f64>,
        family: AuxPriorFamily,
        strength: AuxPriorStrength,
    },
    /// Auxiliary prior plus ARD over latent axes. `AuxPrior` supplies the
    /// identifiability anchor; `init_log_precision` seeds the per-axis ARD
    /// coordinates.
    AuxPriorDimSelection {
        u: Array2<f64>,
        family: AuxPriorFamily,
        strength: AuxPriorStrength,
        init_log_precision: Option<Array1<f64>>,
    },
    /// ARD over latent axes. One ridge penalty per latent axis; the per-axis
    /// log-precision joins the outer ρ vector. `init_log_precision` seeds
    /// the per-axis ρ — a vector of length `d`. `None` defaults to a flat
    /// zero seed (precision = 1 on every axis).
    DimSelection {
        init_log_precision: Option<Array1<f64>>,
    },
    /// Behaviorally-anchored head (issue #912). The auxiliary signal is
    /// promoted from a fixed-covariate *prior* to a modeled *outcome*: a GLM
    /// behavioral head `g(E[y|t]) = a + t·w` whose design columns are the
    /// latent codes contributes a *likelihood* term to the joint objective,
    /// so REML balances reconstruction vs. behavioral fit with no trade-off
    /// scalar (magic by default).
    ///
    /// The head's coefficients are direct hyperparameters appended to θ (one
    /// `(1 + d)` block per η-channel), like the AuxPrior log-`μ`. Because a
    /// single binary label pins ~1 gauge dimension, `AuxOutcome` *composes*
    /// with `DimSelection` ARD (the `init_log_precision` seed) and the
    /// isometry pin rather than replacing them; the validator requires that
    /// composition and rejects a head with no labels.
    AuxOutcome {
        head: crate::decoders::behavioral_head::BehavioralHead,
        /// ARD seed composed with the head, one log-precision per latent axis
        /// (length `d`). `AuxOutcome` always carries the ARD axis-selection
        /// alongside the behavioral anchor, since the label alone under-pins
        /// the gauge. `None` defaults to a flat zero seed.
        init_log_precision: Option<Array1<f64>>,
    },
    /// Anchor the latent configuration to a caller-supplied reference: penalty
    /// `R_id = ½ μ · ‖t − reference‖²` with REML-selectable `μ` (the log-`μ`
    /// normalizer enters the marginal likelihood exactly as in `AuxPrior`).
    /// Unlike `AuxPrior`, the target is a fixed reference configuration (e.g. a
    /// pilot embedding that fixes the isometry representative) rather than an
    /// auxiliary-conditional mean `ĥ(u)`, so it pins the gauge with no
    /// auxiliary signal `u`. `reference` has shape `(n_obs, d)`. As a standalone
    /// anchor it is a valid gauge fix; it also composes with `DimSelection` ARD.
    IsometryToReference {
        reference: Array2<f64>,
        strength: AuxPriorStrength,
    },
    /// No gauge fix. Inner Hessian is rank-deficient; results are not
    /// uniquely defined. Intended only for the explicit "I supply my own
    /// gauge constraint via the smoothing penalty" pathway.
    None,
}

impl LatentIdMode {
    /// Validate the mode's identifiability composition (issue #912 step 2).
    ///
    /// `AuxOutcome` must carry a non-vacuous head (at least one labeled row)
    /// and composes with ARD — a bare label channel with no axis-selection
    /// under-pins the gauge. Returns the offending reason on failure so the
    /// builder can reject before fitting. (The former `reject_dim_selection_alone`
    /// guard was unified here into the Result path for a panic-free gate.)
    pub fn validate(&self) -> Result<(), String> {
        if matches!(self, Self::DimSelection { .. }) {
            // `DimSelection` alone is rotation-symmetric — not a valid
            // gauge fix; callers must pair ARD with `AuxPrior`/`Isometry`.
            // Beautiful unification: return a proper error instead of a
            // panic guard (removes the tracked ban stub while keeping the
            // gate).
            return Err("LatentIdMode::DimSelection is not a standalone gauge fix; \
                 pair ARD with AuxPrior or Isometry"
                .to_string());
        }
        if let Self::AuxOutcome { head, .. } = self
            && head.effective_labeled_count() <= 0.0
        {
            return Err(
                "LatentIdMode::AuxOutcome: the behavioral head has no labeled rows \
                 (Σ row-weights = 0); a label-free head pins no gauge dimension. \
                 Provide labels or use AuxPrior/DimSelection composition."
                    .to_string(),
            );
        }
        Ok(())
    }
}

/// The coordinates of one latent, a point of `R^d` for each row.
#[derive(Debug, Clone)]
pub struct LatentCoordValues {
    /// Row by row.
    values: Array1<f64>,
    latent_dim: usize,
    id_mode: Arc<LatentIdMode>,
}

impl LatentCoordValues {
    pub fn new(points: ArrayView2<'_, f64>, id_mode: LatentIdMode) -> Result<Self, String> {
        id_mode.validate()?;
        Ok(Self {
            values: points.iter().copied().collect(),
            latent_dim: points.ncols(),
            id_mode: Arc::new(id_mode),
        })
    }

    /// The same latent with its points elsewhere.
    pub fn moved_to(&self, values: Array1<f64>) -> Self {
        assert_eq!(values.len(), self.values.len(), "a latent keeps its rows");
        Self {
            values,
            ..self.clone()
        }
    }

    pub fn n_obs(&self) -> usize {
        self.values.len() / self.latent_dim
    }

    pub fn latent_dim(&self) -> usize {
        self.latent_dim
    }

    /// How many coordinates all points have together.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn id_mode(&self) -> &LatentIdMode {
        &self.id_mode
    }

    /// The coordinates row by row.
    pub fn as_flat(&self) -> &Array1<f64> {
        &self.values
    }

    /// One row for each point.
    pub fn as_matrix(&self) -> Array2<f64> {
        let shape = (self.n_obs(), self.latent_dim);
        Array2::from_shape_fn(shape, |(row, axis)| self.values[row * self.latent_dim + axis])
    }
}

/// Auxiliary-prior penalty contribution: returns the per-row reference
/// coordinates `ĥ(u_n)` shape `(n_obs, d)` and the effective strength `μ`.
///
/// `t_target` is broadcast across the inner ridge of `½ μ · ‖t − t_target‖²`,
/// which the call site folds into the Y-stack via a virtual-row augmentation
/// (`y' = [y; √μ · t_target]`, `X' = [X; √μ · I_d ⊗ row-block]`). This
/// keeps the inner solver Gaussian-closed-form.
///
/// For `AuxPriorFamily::Ridge` the conditional mean is the closed-form ridge
/// regression `(UᵀU + ε I)⁻¹ UᵀT` evaluated at each row's `u_n`. For
/// `Linear` the ridge is zero (which raises if `UᵀU` is singular).
/// Closed-form auxiliary-prior REML statistics at a fixed outer coordinate `t`.
pub struct AuxPriorRemlStats {
    pub residual_sq: f64,
    pub log_mu: f64,
    pub mu: f64,
    pub auto: bool,
    pub score: f64,
}

/// Auxiliary-prior REML statistics for a fixed outer coordinate `t`, given the
/// precomputed `targets` (see [`aux_prior_targets`]). Returns the residual sum of
/// squares, the precision `mu` (the supplied `aux_strength` when `Some`, else the
/// closed-form REML optimum `mu = K / Σr²`), whether it was auto-selected, and
/// the prior score `0.5·mu·Σr² − 0.5·K·ln(mu)`. The `log_mu` coordinate has this
/// closed-form optimum at fixed `t` because only the normalized auxiliary prior
/// depends on it.
///
/// `K = n_obs · latent_dim` is the number of scalar latent coordinates the single
/// shared precision `mu` governs. The normalizer term `−0.5·K·ln(mu)` is the prior
/// log-determinant `−0.5·log det₊(mu · I_K)`, so it counts every governed
/// coordinate. Counting only `n_obs` undercounts a `latent_dim`-dimensional latent
/// by exactly `latent_dim`, which biases the REML precision toward under-shrinkage
/// (the per-axis ARD path emits `−0.5·n_obs·ln(α)` for each of `latent_dim` axes;
/// a single shared `mu` must match that sum).
pub fn aux_prior_reml_stats(
    t_mat: ArrayView2<'_, f64>,
    targets: ArrayView2<'_, f64>,
    aux_strength: Option<f64>,
) -> Result<AuxPriorRemlStats, String> {
    let n_obs = t_mat.nrows();
    let latent_dim = t_mat.ncols();
    let mut residual_sq = 0.0_f64;
    for n in 0..n_obs {
        for a in 0..latent_dim {
            let diff = t_mat[[n, a]] - targets[[n, a]];
            residual_sq += diff * diff;
        }
    }
    if !residual_sq.is_finite() {
        return Err("auxiliary prior residual norm must be finite".to_string());
    }
    let (log_mu, mu, auto) = match aux_strength {
        Some(mu) => {
            if !(mu.is_finite() && mu > 0.0) {
                return Err(format!(
                    "aux_strength must be finite and positive; got {mu}"
                ));
            }
            (mu.ln(), mu, false)
        }
        None => {
            if residual_sq <= 0.0 {
                return Err(
                    "aux_strength='auto' has no finite REML optimum when the auxiliary residual is zero"
                        .to_string(),
                );
            }
            let mu = ((n_obs * latent_dim) as f64) / residual_sq;
            if !(mu.is_finite() && mu > 0.0) {
                return Err(format!(
                    "auto aux_strength selected a non-finite precision: {mu}"
                ));
            }
            (mu.ln(), mu, true)
        }
    };
    let score = 0.5 * mu * residual_sq - 0.5 * ((n_obs * latent_dim) as f64) * log_mu;
    Ok(AuxPriorRemlStats {
        residual_sq,
        log_mu,
        mu,
        auto,
        score,
    })
}

pub fn aux_prior_targets(
    t: ArrayView2<'_, f64>,
    u: ArrayView2<'_, f64>,
    family: AuxPriorFamily,
) -> Result<Array2<f64>, String> {
    let n_obs = t.nrows();
    let d = t.ncols();
    if u.nrows() != n_obs {
        return Err(format!(
            "aux_prior_targets: u has {} rows but t has {}",
            u.nrows(),
            n_obs
        ));
    }
    let p = u.ncols();
    if p == 0 {
        return Err("aux_prior_targets: auxiliary u must have at least one column".into());
    }
    // gram = UᵀU  (p × p)
    let mut gram = Array2::<f64>::zeros((p, p));
    for n in 0..n_obs {
        for i in 0..p {
            for j in 0..p {
                gram[[i, j]] += u[[n, i]] * u[[n, j]];
            }
        }
    }
    // rhs = UᵀT  (p × d)
    let mut rhs = Array2::<f64>::zeros((p, d));
    for n in 0..n_obs {
        for i in 0..p {
            for k in 0..d {
                rhs[[i, k]] += u[[n, i]] * t[[n, k]];
            }
        }
    }
    let coeffs = match family {
        AuxPriorFamily::Ridge => minimum_norm_coefficients(&gram, &rhs)?,
        // The dense scalar Cholesky kernel is `gam_linalg::triangular`'s
        // (#4544). `FiniteStrict` is what the local copy meant to be: its
        // `sum <= 0.0` pivot test admitted a `NaN`, because `NaN <= 0.0` is
        // false, so a non-finite auxiliary column gave a `NaN` Gram and the
        // Linear family returned `NaN` targets instead of refusing.
        AuxPriorFamily::Linear => {
            let factor = cholesky_factor_in_place(gram.view(), CholeskyGuard::FiniteStrict)
                .ok_or_else(|| {
                    "aux_prior_targets: the auxiliary Gram UᵀU is not positive definite (its \
                     Cholesky reached a pivot that is not finite and strictly positive); the \
                     Linear auxiliary prior has no solution there"
                        .to_string()
                })?;
            cholesky_solve_matrix(factor.view(), rhs.view())
        }
    };
    // targets = U · coeffs  (n_obs × d)
    let mut targets = Array2::<f64>::zeros((n_obs, d));
    for n in 0..n_obs {
        for k in 0..d {
            let mut acc = 0.0_f64;
            for i in 0..p {
                acc += u[[n, i]] * coeffs[[i, k]];
            }
            targets[[n, k]] = acc;
        }
    }
    Ok(targets)
}

/// Minimum-norm least-squares coefficients `(UᵀU)⁺ UᵀT` from the Gram `UᵀU` and
/// `UᵀT`, through the Gram's eigendecomposition. An eigenvalue at or below the
/// eigensolver band `p·ε·λ_max` is indistinguishable from zero, so its direction
/// contributes nothing to the pseudo-inverse.
fn minimum_norm_coefficients(
    gram: &Array2<f64>,
    rhs: &Array2<f64>,
) -> Result<Array2<f64>, String> {
    let p = gram.nrows();
    let (evals, evecs) = gram
        .eigh(Side::Lower)
        .map_err(|err| format!("aux_prior_targets: Gram eigensolve failed: {err}"))?;
    let lambda_max = evals.iter().fold(0.0_f64, |acc, &value| acc.max(value.abs()));
    let band = p as f64 * f64::EPSILON * lambda_max;
    let mut rotated = evecs.t().dot(rhs);
    for (k, &lambda) in evals.iter().enumerate() {
        let inverse = if lambda > band { 1.0 / lambda } else { 0.0 };
        rotated.row_mut(k).mapv_inplace(|value| value * inverse);
    }
    Ok(evecs.dot(&rotated))
}

#[derive(Clone, Copy, Debug)]
pub struct LatentAuxStrengthState {
    pub log_mu: f64,
    pub mu: f64,
    pub auto: bool,
}

pub struct LatentAuxPriorStats {
    pub targets: Array2<f64>,
    pub residual_sq: f64,
    pub strength: LatentAuxStrengthState,
    pub score: f64,
}

pub fn latent_aux_prior_stats(
    t_mat: ArrayView2<'_, f64>,
    u_view: ArrayView2<'_, f64>,
    aux_family: AuxPriorFamily,
    aux_strength: Option<f64>,
) -> Result<LatentAuxPriorStats, String> {
    let targets = aux_prior_targets(t_mat, u_view, aux_family)?;
    // The closed-form auxiliary-prior REML statistics (residual norm + the
    // log_mu optimum at fixed t + the prior score) live in core; this packs
    // them into the FFI latent-fit plumbing struct.
    let stats = crate::latent::aux_prior_reml_stats(t_mat, targets.view(), aux_strength)?;
    Ok(LatentAuxPriorStats {
        targets,
        residual_sq: stats.residual_sq,
        strength: LatentAuxStrengthState {
            log_mu: stats.log_mu,
            mu: stats.mu,
            auto: stats.auto,
        },
        score: stats.score,
    })
}

/// Atomically validated diagonal latent precision state.
///
/// Python supplies logarithmic precisions.  This carrier validates the whole
/// vector against the engine's one exact log-strength domain and materializes
/// `exp(log_alpha)` once, before any fit or gradient work.  Keeping both views
/// prevents value/gradient desynchronization and removes exponentials from the
/// observation loops and latent-optimizer iterations.
#[derive(Clone, Debug)]
pub struct ValidatedDimSelectionPrecisions {
    log: Array1<f64>,
    physical: Array1<f64>,
}

impl ValidatedDimSelectionPrecisions {
    /// The validated precisions on the physical scale.
    pub fn physical(&self) -> &Array1<f64> {
        &self.physical
    }

    pub fn new(log: ArrayView1<'_, f64>, latent_dim: usize) -> Result<Self, String> {
        if log.len() != latent_dim {
            return Err(format!(
                "dim_selection_log_precision length {} must equal latent_dim {latent_dim}",
                log.len()
            ));
        }
        let mut physical = Array1::<f64>::zeros(latent_dim);
        for (axis, (&log_alpha, alpha)) in log.iter().zip(physical.iter_mut()).enumerate() {
            *alpha = gam_problem::checked_exp_log_strength(log_alpha)
                .map_err(|error| format!("dim_selection_log_precision[{axis}]: {error}"))?;
        }
        Ok(Self {
            log: log.to_owned(),
            physical,
        })
    }

    /// `0.5*alpha_axis*||t_axis||^2`, evaluated by a scaled sum-of-squares so
    /// `t^2` cannot overflow before multiplication by a small precision.
    pub fn axis_energy(&self, t: ArrayView2<'_, f64>, axis: usize) -> Result<f64, String> {
        if t.ncols() != self.log.len() || axis >= self.log.len() {
            return Err(format!(
                "dim-selection precision has {} axes but latent coordinates have {}",
                self.log.len(),
                t.ncols()
            ));
        }
        let multiplier = (0.5 * self.physical[axis]).sqrt();
        let mut scale = 0.0_f64;
        let mut sumsq = 1.0_f64;
        for &coordinate in t.column(axis) {
            if !coordinate.is_finite() {
                return Err(format!(
                    "latent coordinate on dim-selection axis {axis} must be finite; got \
                         {coordinate}"
                ));
            }
            let magnitude = (multiplier * coordinate).abs();
            if !magnitude.is_finite() {
                return Err(format!(
                    "dim-selection prior energy is unrepresentable on axis {axis}"
                ));
            }
            if magnitude == 0.0 {
                continue;
            }
            if scale < magnitude {
                let ratio = scale / magnitude;
                sumsq = 1.0 + sumsq * ratio * ratio;
                scale = magnitude;
            } else {
                let ratio = magnitude / scale;
                sumsq += ratio * ratio;
            }
        }
        let energy = if scale == 0.0 {
            0.0
        } else {
            scale * scale * sumsq
        };
        if energy.is_finite() {
            Ok(energy)
        } else {
            Err(format!(
                "dim-selection prior energy is unrepresentable on axis {axis}"
            ))
        }
    }

    /// Normalized Gaussian ARD negative-log prior
    /// `sum_a [0.5*alpha_a*||t_a||^2 - 0.5*n*log(alpha_a)]`.
    pub fn prior_score(&self, t: ArrayView2<'_, f64>) -> Result<f64, String> {
        if t.ncols() != self.log.len() {
            return Err(format!(
                "dim-selection precision has {} axes but latent coordinates have {}",
                self.log.len(),
                t.ncols()
            ));
        }
        let mut total = 0.0_f64;
        let mut compensation = 0.0_f64;
        for axis in 0..self.log.len() {
            let energy = self.axis_energy(t, axis)?;
            let axis_score = energy - 0.5 * t.nrows() as f64 * self.log[axis];
            if !axis_score.is_finite() {
                return Err(format!(
                    "dim-selection prior score is unrepresentable on axis {axis}"
                ));
            }
            let updated = total + axis_score;
            compensation += if total.abs() >= axis_score.abs() {
                (total - updated) + axis_score
            } else {
                (axis_score - updated) + total
            };
            total = updated;
        }
        let score = total + compensation;
        if score.is_finite() {
            Ok(score)
        } else {
            Err("dim-selection prior score is unrepresentable".to_string())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn validates_the_complete_vector_in_axis_order_on_the_shared_domain() {
        let logs = array![0.0, 701.0, f64::NAN];
        let error = ValidatedDimSelectionPrecisions::new(logs.view(), 3).unwrap_err();
        assert!(error.contains("dim_selection_log_precision[1]"));
        assert!(error.contains("[-700, 700]"));
    }

    #[test]
    fn caches_exact_endpoint_precisions_and_scales_large_coordinate_energy() {
        let logs = array![-700.0, 700.0];
        let precisions = ValidatedDimSelectionPrecisions::new(logs.view(), 2).unwrap();
        for axis in 0..2 {
            assert_eq!(
                precisions.physical()[axis].to_bits(),
                gam_problem::checked_exp_log_strength(logs[axis]).unwrap().to_bits()
            );
        }

        // Squaring 1e200 first overflows, while alpha=exp(-700) makes the final
        // normalized prior energy representable. The scaled norm preserves it.
        let tiny = ValidatedDimSelectionPrecisions::new(array![-700.0].view(), 1).unwrap();
        let coordinates = array![[1.0e200], [-1.0e200]];
        let energy = tiny.axis_energy(coordinates.view(), 0).unwrap();
        let scaled_coordinate = (0.5 * tiny.physical()[0]).sqrt() * 1.0e200;
        let expected = 2.0 * scaled_coordinate * scaled_coordinate;
        assert!(
            (energy - expected).abs() <= 1e-12 * expected,
            "scaled large-coordinate energy: expected {expected}, got {energy}"
        );
    }

    #[test]
    fn a_latent_keeps_its_points_in_order_and_its_mode_when_it_moves() {
        let points = array![[1.0_f64, 2.0], [3.0, 4.0], [5.0, 6.0]];
        let mode = LatentIdMode::IsometryToReference {
            reference: points.clone(),
            strength: AuxPriorStrength::Auto,
        };
        let latent = LatentCoordValues::new(points.view(), mode).expect("a latent");
        assert_eq!((latent.n_obs(), latent.latent_dim(), latent.len()), (3, 2, 6));
        assert_eq!(latent.as_flat(), &array![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(latent.as_matrix(), points);
        let moved = latent.moved_to(latent.as_flat() - 7.0);
        assert_eq!(moved.as_matrix(), &points - 7.0);
        assert!(matches!(moved.id_mode(), LatentIdMode::IsometryToReference { .. }));
        let alone = LatentIdMode::DimSelection { init_log_precision: None };
        assert!(LatentCoordValues::new(points.view(), alone).is_err());
    }
}
