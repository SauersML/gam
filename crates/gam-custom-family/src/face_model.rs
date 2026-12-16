//! The joint Newton model on the face its iterate is pressed against, and the
//! one trust-region step taken from it.
//!
//! The model is `q(δ) = ½ δᵀHδ − rhsᵀδ` with `H` the exact Hessian of the
//! penalized objective, over `‖δ‖_D ≤ r` and `A(β + δ) ≥ b`. The rows of `A`
//! that are tight at `β` with a positive multiplier pin their directions, so the
//! curvature that decides the step, the escape from a saddle and the
//! convergence certificate is the one on their tangent. In the coordinates
//! `D^{1/2}δ`, with `Q` an orthonormal basis of the pinned rows and
//! `P = I − QQᵀ`, that is `P H̃ P + QQᵀ`: exact on the tangent, and unit
//! curvature (the scale of `H̃`, whose diagonal `D` normalizes) on directions
//! that carry no right-hand side. An ambient Hessian that is indefinite only
//! across the face therefore still gives the undamped Newton step along it.

use super::*;
use crate::joint_newton::whitened_spectrum::WhitenedHessianSpectrum;

pub(crate) struct FaceModel {
    hessian: Array2<f64>,
    rhs: Array1<f64>,
    metric: Array1<f64>,
    pub(crate) spectrum: WhitenedHessianSpectrum,
}

pub(crate) struct FaceStep {
    pub(crate) delta: Array1<f64>,
    /// Rows the step ends on, when it met a wall that was not already pinned.
    pub(crate) entered_rows: Vec<usize>,
}

impl FaceModel {
    /// `pinned` holds the pinned rows of `A`, one per row; `None` is the
    /// unconstrained model.
    pub(crate) fn new(
        hessian: &Array2<f64>,
        rhs: &Array1<f64>,
        metric_diag: &Array1<f64>,
        pinned: Option<&Array2<f64>>,
    ) -> Result<Self, CustomFamilyError> {
        let floor = crate::covariance::joint_metric_resolution_floor(metric_diag.view());
        let metric = metric_diag.mapv(|w| positive_joint_diagonal_entry(w, floor));
        let (hessian, rhs) = match pinned.filter(|rows| rows.nrows() > 0) {
            None => (hessian.clone(), rhs.clone()),
            Some(rows) => project_onto_tangent(hessian, rhs, &metric, rows)?,
        };
        let spectrum =
            WhitenedHessianSpectrum::decompose(&hessian, &rhs, &metric, KKT_REFUSAL_RANK_TOL)?;
        Ok(Self {
            hessian,
            rhs,
            metric,
            spectrum,
        })
    }

    /// Minimize the model within `radius` and the constraints at `beta`, which
    /// must satisfy them.
    pub(crate) fn step(
        &self,
        beta: &Array1<f64>,
        constraints: Option<&ConstraintSet>,
        radius: f64,
    ) -> Result<FaceStep, CustomFamilyError> {
        let free = self.spectrum.trust_region_step(radius);
        let Some(constraints) = constraints else {
            return Ok(FaceStep {
                delta: free.delta,
                entered_rows: Vec::new(),
            });
        };
        let (violation, _) = constraints
            .max_scaled_violation((beta + &free.delta).view())
            .map_err(|error| CustomFamilyError::trial_point(error.to_string()))?;
        if violation <= gam_solve::active_set::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL {
            return Ok(FaceStep {
                delta: free.delta,
                entered_rows: Vec::new(),
            });
        }
        // The step crosses a wall. `H + λD` is strictly convex once λ clears the
        // most negative curvature by the spectrum's own resolution, and the
        // length of its constrained minimizer falls as λ grows, because δ = 0
        // is feasible.
        let resolution = self.spectrum.negative_curvature_fill_bar();
        let lowest = self
            .spectrum
            .gamma
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let scale = self.spectrum.median_identified_curvature();
        let mut shift = free
            .trust_region_shift
            .unwrap_or(0.0)
            .max(resolution - lowest);
        let in_step = crate::blockwise_solve::shift_linear_constraints_to_delta(constraints, beta)?;
        let origin = Array1::<f64>::zeros(beta.len());
        let admitted = radius
            * (1.0 + gam_linalg::roundoff::accumulation_growth(beta.len() + 2));
        loop {
            let mut convex = self.hessian.clone();
            for (j, weight) in self.metric.iter().enumerate() {
                convex[[j, j]] += shift * weight;
            }
            let (delta, entered_rows) = gam_solve::active_set::solve_quadratic_with_constraint_set(
                &convex, &self.rhs, &origin, &in_step, None,
            )
            .map_err(|error| CustomFamilyError::trial_point(error.to_string()))?;
            let length = joint_trust_region_metric_step_norm(&delta, &self.metric);
            if length <= admitted {
                return Ok(FaceStep {
                    delta,
                    entered_rows,
                });
            }
            let next = (shift + scale) * (length / radius).max(2.0) - scale;
            if !(next.is_finite() && next > shift) {
                return Err(CustomFamilyError::trial_point(format!(
                    "constrained trust-region step has no finite shift that meets its radius \
                     (radius={radius:.3e}, length={length:.3e}, shift={shift:.3e})"
                )));
            }
            shift = next;
        }
    }
}

/// `D^{1/2}(P H̃ P + QQᵀ)D^{1/2}` and `D^{1/2} P D^{-1/2} rhs`.
fn project_onto_tangent(
    hessian: &Array2<f64>,
    rhs: &Array1<f64>,
    metric: &Array1<f64>,
    rows: &Array2<f64>,
) -> Result<(Array2<f64>, Array1<f64>), CustomFamilyError> {
    let p = metric.len();
    if rows.ncols() != p || hessian.dim() != (p, p) || rhs.len() != p {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "pinned face model: {} metric entries, Hessian {:?}, right-hand side {}, rows {:?}",
                p,
                hessian.dim(),
                rhs.len(),
                rows.dim(),
            ),
        });
    }
    let root = metric.mapv(f64::sqrt);
    let mut normals = rows / &root;
    for mut row in normals.rows_mut() {
        let norm = row.dot(&row).sqrt();
        if !(norm.is_finite() && norm > 0.0) {
            return Err(CustomFamilyError::trial_point(
                "pinned face model: a pinned row is zero or not finite".to_string(),
            ));
        }
        row /= norm;
    }
    // Repeated and dependent rows only leave zero eigenvalues in the Gram matrix.
    let (weights, vectors) = FaerEigh::eigh(&normals.dot(&normals.t()), Side::Lower)
        .map_err(|error| CustomFamilyError::trial_point(format!("pinned face basis: {error:?}")))?;
    let largest = weights.iter().copied().fold(0.0_f64, f64::max);
    let cutoff = gam_linalg::roundoff::accumulation_growth(p + normals.nrows()) * largest;
    let mut basis_columns = Vec::new();
    for (k, &weight) in weights.iter().enumerate() {
        if weight > cutoff {
            basis_columns.push(normals.t().dot(&vectors.column(k)) / weight.sqrt());
        }
    }
    let q = Array2::from_shape_fn((p, basis_columns.len()), |(i, k)| basis_columns[k][i]);

    let mut whitened = hessian.clone();
    for ((i, j), value) in whitened.indexed_iter_mut() {
        *value /= root[i] * root[j];
    }
    let hq = whitened.dot(&q);
    let qhq = q.t().dot(&hq);
    let cross = hq.dot(&q.t());
    whitened -= &cross;
    whitened -= &cross.t();
    whitened += &q.dot(&(&qhq + &Array2::<f64>::eye(q.ncols()))).dot(&q.t());
    for ((i, j), value) in whitened.indexed_iter_mut() {
        *value *= root[i] * root[j];
    }
    symmetrize_dense_in_place(&mut whitened);

    let whitened_rhs = rhs / &root;
    let tangent_rhs = &whitened_rhs - &q.dot(&q.t().dot(&whitened_rhs));
    Ok((whitened, tangent_rhs * &root))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_problem::LinearInequalityConstraints;
    use ndarray::array;

    fn walls(a: Array2<f64>, b: Array1<f64>) -> ConstraintSet {
        ConstraintSet::Dense(LinearInequalityConstraints { a, b })
    }

    fn reduction(hessian: &Array2<f64>, rhs: &Array1<f64>, delta: &Array1<f64>) -> f64 {
        rhs.dot(delta) - 0.5 * delta.dot(&hessian.dot(delta))
    }

    /// The Hessian has a negative direction, but only across the wall the
    /// iterate is pressed against. Along the wall the step is Newton's.
    #[test]
    fn curvature_across_a_pinned_wall_does_not_damp_the_step_along_it() {
        let hessian = array![[-3.0, 0.7, 0.2], [0.7, 2.0, 0.5], [0.2, 0.5, 4.0]];
        let rhs = array![-5.0, 1.0, -2.0];
        let wall = array![[1.0, 0.0, 0.0]];
        let model = FaceModel::new(&hessian, &rhs, &array![3.0, 2.0, 4.0], Some(&wall)).unwrap();
        assert!(!model.spectrum.has_resolvable_negative_curvature());
        let step = model
            .step(&Array1::zeros(3), Some(&walls(wall, array![0.0])), 100.0)
            .unwrap();
        let determinant = 2.0 * 4.0 - 0.5 * 0.5;
        let expected = [
            0.0,
            (4.0 * 1.0 - 0.5 * -2.0) / determinant,
            (2.0 * -2.0 - 0.5 * 1.0) / determinant,
        ];
        for (actual, expected) in step.delta.iter().zip(expected) {
            assert!((actual - expected).abs() <= 1e-13, "{actual} against {expected}");
        }
        assert!(step.entered_rows.is_empty());
    }

    /// Two copies of one wall pin one direction, not two.
    #[test]
    fn a_repeated_pinned_row_pins_one_direction() {
        let hessian = array![[2.0, 0.3], [0.3, 1.0]];
        let rhs = array![-1.0, 0.5];
        let metric = array![2.0, 1.0];
        let once = FaceModel::new(&hessian, &rhs, &metric, Some(&array![[1.0, 1.0]])).unwrap();
        let twice =
            FaceModel::new(&hessian, &rhs, &metric, Some(&array![[1.0, 1.0], [2.0, 2.0]])).unwrap();
        let radius = 10.0;
        let (once, twice) = (
            once.spectrum.trust_region_step(radius).delta,
            twice.spectrum.trust_region_step(radius).delta,
        );
        assert!((once[0] + once[1]).abs() <= 1e-14, "the step leaves the wall: {once}");
        for (left, right) in once.iter().zip(&twice) {
            assert!((left - right).abs() <= 1e-13, "{once} against {twice}");
        }
    }

    /// A step that would cross a new wall ends on it, inside the radius, at the
    /// minimizer of the model along the wall.
    #[test]
    fn a_step_that_meets_a_new_wall_stops_on_it() {
        let hessian = array![[2.0, 1.0], [1.0, 3.0]];
        let rhs = array![4.0, 1.0];
        let set = walls(array![[-1.0, 0.0]], array![-0.5]);
        let model = FaceModel::new(&hessian, &rhs, &array![2.0, 3.0], None).unwrap();
        let step = model.step(&Array1::zeros(2), Some(&set), 100.0).unwrap();
        assert!((step.delta[0] - 0.5).abs() <= 1e-9, "{}", step.delta);
        assert!((step.delta[1] - (1.0 - 0.5) / 3.0).abs() <= 1e-9, "{}", step.delta);
        assert_eq!(step.entered_rows, vec![0]);
        let short = model.step(&Array1::zeros(2), Some(&set), 0.1).unwrap();
        let length = joint_trust_region_metric_step_norm(&short.delta, &array![2.0, 3.0]);
        assert!(length <= 0.1 * (1.0 + 1e-12), "length {length}");
        assert!(reduction(&hessian, &rhs, &short.delta) > 0.0);
    }

    /// At a stationary point that is a saddle along the wall, the step leaves
    /// along the negative direction and the model falls.
    #[test]
    fn a_saddle_on_the_face_is_left_along_its_negative_direction() {
        let hessian = array![[1.0, 0.0, 0.0], [0.0, -0.5, 0.0], [0.0, 0.0, 2.0]];
        let rhs = array![-1.0, 0.0, 0.0];
        let wall = array![[1.0, 0.0, 0.0]];
        let model = FaceModel::new(&hessian, &rhs, &Array1::ones(3), Some(&wall)).unwrap();
        assert!(model.spectrum.has_resolvable_negative_curvature());
        let set = walls(wall, array![0.0]);
        let step = model.step(&Array1::zeros(3), Some(&set), 0.25).unwrap();
        assert!(step.delta[0].abs() <= 1e-14);
        assert!((step.delta[1].abs() - 0.25).abs() <= 1e-12, "{}", step.delta);
        assert!((reduction(&hessian, &rhs, &step.delta) - 0.5 * 0.5 * 0.0625).abs() <= 1e-12);
    }
}
