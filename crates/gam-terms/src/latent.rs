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
//! The data alone cannot fix the points, because the smooth can absorb any change of their
//! coordinates. A [`LatentPrior`] holds them near a linear function of observed columns, as in
//! nonlinear ICA with an auxiliary variable (Khemakhem et al. 2020), or a penalty on the points
//! does it.

use faer::Side;
use gam_linalg::faer_ndarray::FaerEigh;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use std::sync::Arc;

/// A normal prior on the points `t` of a latent around their regression on observed columns `u`,
/// `½ μ ‖t − ĥ(u)‖²`.
#[derive(Debug, Clone)]
pub struct AuxPrior {
    /// One row for each point.
    pub u: Array2<f64>,
    /// The precision `μ`; REML selects it when it is absent.
    pub strength: Option<f64>,
}

/// The prior on the points of a latent.
#[derive(Debug, Clone)]
pub struct LatentPrior {
    pub aux: AuxPrior,
    /// Adds a normal prior around zero for each axis, whose precision REML selects, which shrinks
    /// the axes that are not needed. Alone it would leave the points free to rotate.
    pub dim_selection: bool,
}

/// The coordinates of one latent, a point of `R^d` for each row.
#[derive(Debug, Clone)]
pub struct LatentCoordValues {
    /// Row by row.
    values: Array1<f64>,
    latent_dim: usize,
    prior: Option<Arc<LatentPrior>>,
}

impl LatentCoordValues {
    pub fn new(points: ArrayView2<'_, f64>, prior: Option<LatentPrior>) -> Self {
        Self {
            values: points.iter().copied().collect(),
            latent_dim: points.ncols(),
            prior: prior.map(Arc::new),
        }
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

    pub fn prior(&self) -> Option<&LatentPrior> {
        self.prior.as_deref()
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

/// The least-squares regression of `t` on `u`: the projection of `t` onto the columns of `u`.
///
/// It is unique also where `u` lacks rank. An eigenvalue of `UᵀU` at or below the eigensolver band
/// `p·ε·λ_max` cannot be told from zero, so its direction is dropped.
pub fn aux_prior_targets(
    t: ArrayView2<'_, f64>,
    u: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, String> {
    if u.nrows() != t.nrows() || u.ncols() == 0 {
        return Err(format!(
            "the auxiliary columns are {} x {}, but the latent has {} rows",
            u.nrows(),
            u.ncols(),
            t.nrows()
        ));
    }
    let (values, vectors) = u
        .t()
        .dot(&u)
        .eigh(Side::Lower)
        .map_err(|error| format!("the eigenvalues of the auxiliary columns: {error}"))?;
    let largest = values.iter().fold(0.0_f64, |acc, &value| acc.max(value.abs()));
    let band = u.ncols() as f64 * f64::EPSILON * largest;
    let mut coefficients = vectors.t().dot(&u.t().dot(&t));
    for (mut row, &value) in coefficients.rows_mut().into_iter().zip(&values) {
        let inverse = if value > band { value.recip() } else { 0.0 };
        row.mapv_inplace(|entry| entry * inverse);
    }
    Ok(u.dot(&vectors.dot(&coefficients)))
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
    aux_strength: Option<f64>,
) -> Result<LatentAuxPriorStats, String> {
    let targets = aux_prior_targets(t_mat, u_view)?;
    let stats = aux_prior_reml_stats(t_mat, targets.view(), aux_strength)?;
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
    fn a_latent_keeps_its_points_in_order_when_it_moves() {
        let points = array![[1.0_f64, 2.0], [3.0, 4.0], [5.0, 6.0]];
        let latent = LatentCoordValues::new(points.view(), None);
        assert_eq!((latent.n_obs(), latent.latent_dim(), latent.len()), (3, 2, 6));
        assert_eq!(latent.as_flat(), &array![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(latent.as_matrix(), points);
        let moved = latent.moved_to(latent.as_flat() - 7.0);
        assert_eq!(moved.as_matrix(), &points - 7.0);
    }

    /// Two copies of a column hold no more than one, and the residual is orthogonal to both.
    #[test]
    fn the_targets_are_the_projection_onto_the_columns_also_without_full_rank() {
        let t = array![[1.0_f64, 0.0], [2.0, -1.0], [4.0, 3.0]];
        let u = array![[1.0_f64], [1.0], [2.0]];
        let twice = ndarray::concatenate![ndarray::Axis(1), u, u];
        let targets = aux_prior_targets(t.view(), u.view()).expect("one column");
        let same = aux_prior_targets(t.view(), twice.view()).expect("two equal columns");
        assert!((&targets - &same).iter().all(|gap| gap.abs() < 1e-14));
        assert!(u.t().dot(&(&t - &targets)).iter().all(|dot| dot.abs() < 1e-14));
        assert!(aux_prior_targets(t.view(), u.slice(ndarray::s![..2, ..])).is_err());
    }
}
