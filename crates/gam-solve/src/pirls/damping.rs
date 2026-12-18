//! The damping `λ` of the inner loop's steps `(H + λD²)δ = −g`, `D² = diag(H)`: its range, and how
//! it grows after a rejected step.

use crate::estimate::EstimationError;
use gam_linalg::matrix::SymmetricMatrix;
use gam_linalg::roundoff::UNIT_ROUNDOFF;
use ndarray::Array1;

/// `H += delta·diag(d2)`. Sparse storage has to hold every diagonal entry, as the
/// penalized Hessian does.
pub(super) fn add_scaled_diagonal(
    h: &mut SymmetricMatrix,
    delta: f64,
    d2: &Array1<f64>,
) -> Result<(), EstimationError> {
    match h {
        SymmetricMatrix::Dense(dense) => dense.diag_mut().scaled_add(delta, d2),
        SymmetricMatrix::Sparse(upper) => {
            let (symbolic, values) = upper.parts_mut();
            for (col, &scale) in d2.iter().enumerate() {
                let Some(last) = symbolic
                    .col_range(col)
                    .next_back()
                    .filter(|&last| symbolic.row_idx()[last] == col)
                else {
                    crate::bail_invalid_estim!("sparse Hessian stores no diagonal entry {col}");
                };
                values[last] += delta * scale;
            }
        }
    }
    Ok(())
}

/// Compute the per-coordinate LM damping scale D²[i] from the penalized
/// Hessian diagonal (Moré scaling).
///
/// `D²[i] = |(X'WX + Sρ)_ii|`, so the damping reflects the curvature's magnitude
/// in each coordinate and is invariant to rescaling a coefficient. Moré's scale
/// is a magnitude: an observed-information diagonal entry of `−0.25` curves its
/// coordinate on the scale `0.25`, and flooring it as if it were flat (to the
/// rounding band, `2.8e−17` on the #3962 quartic at `β = −0.5`) left `λ·D²`
/// with no scale, so no damping short of the cap moved the step off `1.7e8` and
/// the step search exhausted. A flat or non-finite entry is raised to the
/// diagonal's own rounding band `u·max_j |H_jj|`, the smallest scale the
/// arithmetic distinguishes from zero. A Hessian whose diagonal is all zero has
/// no curvature scale at all and gets Levenberg's unscaled damping `λ·I`.
pub(super) fn compute_lm_d2(h: &SymmetricMatrix) -> Array1<f64> {
    let p = h.nrows();
    let mut d2 = match h {
        SymmetricMatrix::Dense(dense) => dense.diag().to_owned(),
        SymmetricMatrix::Sparse(upper) => Array1::from_shape_fn(p, |col| {
            let entries = upper.symbolic().col_range(col);
            entries
                .last()
                .filter(|&last| upper.symbolic().row_idx()[last] == col)
                .map_or(0.0, |last| upper.val()[last])
        }),
    };
    let scale = d2
        .iter()
        .filter(|value| value.is_finite())
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    if !(scale > 0.0) {
        d2.fill(1.0);
        return d2;
    }
    let resolvable = UNIT_ROUNDOFF * scale;
    d2.mapv_inplace(|value| if value.is_finite() { value.abs().max(resolvable) } else { resolvable });
    d2
}

/// Below the unit roundoff `H_ii + λ·D_ii²` is `H_ii`, and the step is Newton's. A larger floor
/// would be a ridge nobody chose.
pub(super) const DAMPING_FLOOR: f64 = UNIT_ROUNDOFF;

/// The damped step is `1/λ` of Newton's once the damping dominates. Beyond the reciprocal roundoff
/// it is lost in the rounding of the step it replaces, so trying again gains nothing.
pub(super) const DAMPING_CAP: f64 = 1.0 / UNIT_ROUNDOFF;

/// One rejection shrinks the trust radius by ten at most (Moré 1978, §4; MINPACK `lmder`), so that
/// a single wild trial cannot damp the iteration too much.
const SMALLEST_RADIUS_FRACTION: f64 = 0.1;

/// Whether more damping can still change the step.
pub(super) fn damping_can_grow(damping: f64) -> bool {
    damping.is_finite() && damping < DAMPING_CAP
}

/// The growth of the damping within one iteration: by 2, 4, 8, … (Madsen, Nielsen and Tingleff, eq.
/// 3.16), which crosses the whole range in 15 rejections. The factor lives here, so that no branch
/// of the loop raises the damping without taking a step of the schedule (#874, #968).
pub(super) struct DampingSchedule {
    factor: f64,
}

impl DampingSchedule {
    pub(super) fn new() -> Self {
        Self { factor: 2.0 }
    }

    pub(super) fn grow(&mut self, damping: &mut f64) {
        *damping *= self.factor;
        self.factor *= 2.0;
    }

    /// Grow after a trial whose objective was evaluated, to the damping that trial indicates if it
    /// is more than the schedule's.
    ///
    /// Moré minimizes the quadratic through `f(0)`, `f'(0)` and the observed `f(1)` along the step,
    ///
    /// ```text
    ///   φ(t) = f + t·g'δ + t²·(−ared − g'δ),    t* = ½·g'δ / (g'δ + ared),
    /// ```
    ///
    /// with `ared = f(β) − f(β+δ) < 0` and `g'δ < 0`, so `t* ≤ ½`, and the new radius is
    /// `t*·‖δ‖_D`. The length of the step along δ goes as `1/(σ + λ)`, where `σ = δᵀHδ / δᵀD²δ`, so
    /// it is reached at `λ' = (σ + λ)/t* − σ`.
    ///
    /// A Newton step that overshoots by orders of magnitude, as at the cold start of a binomial fit
    /// with rare events, finds its damping in one or two trials that way. A trial that says nothing
    /// about it (a rejection without an increase, a value that is not finite) follows the schedule.
    pub(super) fn grow_from_rejected_trial(
        &mut self,
        damping: &mut f64,
        directional_derivative: f64,
        actual_reduction: f64,
        rayleigh_curvature: f64,
    ) {
        let shifted = rayleigh_curvature + *damping;
        let informative = directional_derivative.is_finite()
            && directional_derivative < 0.0
            && actual_reduction.is_finite()
            && actual_reduction < 0.0
            && shifted.is_finite()
            && shifted > 0.0;
        self.grow(damping);
        if !informative {
            return;
        }
        let fraction = (0.5 * directional_derivative
            / (directional_derivative + actual_reduction))
            .max(SMALLEST_RADIUS_FRACTION);
        let indicated = shifted / fraction - rayleigh_curvature;
        if indicated.is_finite() && indicated > *damping {
            *damping = indicated;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rejections alone reach the cap, and soon (#874).
    #[test]
    fn the_schedule_crosses_the_whole_range_in_15_rejections() {
        let mut schedule = DampingSchedule::new();
        let mut damping = DAMPING_FLOOR;
        let mut rejections = 0;
        while damping_can_grow(damping) {
            schedule.grow(&mut damping);
            rejections += 1;
            assert!(rejections <= 15, "λ = {damping:e} after {rejections} rejections");
        }
        assert_eq!(rejections, 15);
        assert!(!damping_can_grow(f64::INFINITY) && !damping_can_grow(f64::NAN));
    }

    /// One rejected trial gives the damping at which the step has the length of the minimum along
    /// it, within a factor of ten and never less than the schedule's.
    #[test]
    fn a_rejected_trial_gives_the_damping_of_mores_radius() {
        for (start, slope, reduction, curvature, expected) in [
            // t* = ½·1/(1 + 3) = 1/8.
            (DAMPING_FLOOR, -1.0, -3.0, 1.0, (1.0 + DAMPING_FLOOR) / 0.125 - 1.0),
            (1.0, -1.0, -1.0e12, 2.0, 3.0 / 0.1 - 2.0),
            // Trials that say nothing: an ascent, a decrease, no finite value, no solvable system.
            (1.0, 1.0, -1.0, 1.0, 2.0),
            (1.0, -1.0, 0.5, 1.0, 2.0),
            (1.0, -1.0, f64::INFINITY, 1.0, 2.0),
            (1.0, -1.0, f64::NAN, 1.0, 2.0),
            (1.0, -1.0, -1.0, f64::NAN, 2.0),
            (1.0, -1.0, -1.0, -2.0, 2.0),
        ] {
            let mut damping: f64 = start;
            DampingSchedule::new()
                .grow_from_rejected_trial(&mut damping, slope, reduction, curvature);
            assert!(
                (damping - expected).abs() <= 1e-12 * expected,
                "λ = {damping:e} instead of {expected:e} after {start:e}, {slope}, {reduction}, \
                 {curvature}"
            );
        }
        let mut damping = 1.0;
        DampingSchedule::new().grow_from_rejected_trial(&mut damping, -1.0, -1.0e-9, 0.0);
        assert!(damping >= 2.0, "a mild rejection grew the damping to {damping:e} only");
    }
}
