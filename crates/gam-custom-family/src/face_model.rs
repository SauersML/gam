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
//! curvature (the scale of `H̃`, whose diagonal `D` normalizes) across it. An
//! ambient Hessian that is indefinite only across the face therefore still gives
//! the undamped Newton step along it.
//!
//! The multipliers are those of the projection in the same metric `D`. What is
//! left of the right-hand side is then the steepest-descent direction of the
//! tight cone, which no tight row blocks, so a rejected step always becomes
//! acceptable as the radius falls.

use super::*;
use crate::whitened_spectrum::WhitenedHessianSpectrum;
use gam_solve::active_set::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL;

pub(crate) struct FaceModel {
    hessian: Array2<f64>,
    rhs: Array1<f64>,
    metric: Array1<f64>,
    pinned: Vec<usize>,
    /// The pinned rows in the coordinates `D^{1/2}δ`, each times its multiplier.
    forces: Array2<f64>,
    /// The curvature before the projection, when rows are pinned.
    unprojected: Option<Array2<f64>>,
    pub(crate) spectrum: WhitenedHessianSpectrum,
}

impl FaceModel {
    /// The model at `beta`, which must satisfy `constraints`. The right-hand side is known to
    /// within `rhs_band` per coefficient.
    pub(crate) fn new(
        hessian: Array2<f64>,
        rhs: Array1<f64>,
        rhs_band: &Array1<f64>,
        metric_diag: &Array1<f64>,
        beta: &Array1<f64>,
        constraints: Option<&ConstraintSet>,
    ) -> Result<Self, CustomFamilyError> {
        let p = beta.len();
        if hessian.dim() != (p, p)
            || rhs.len() != p
            || rhs_band.len() != p
            || metric_diag.len() != p
            || constraints.is_some_and(|set| set.ncols() != p)
        {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "face model: {p} coefficients, Hessian {:?}, right-hand side {}, metric {}, \
                     constraint columns {:?}",
                    hessian.dim(),
                    rhs.len(),
                    metric_diag.len(),
                    constraints.map(ConstraintSet::ncols),
                ),
            });
        }
        if let Some(constraints) = constraints {
            check_linear_feasibility(beta, constraints)?;
        }
        let metric = metric_diag.clone();
        let root = metric.mapv(f64::sqrt);
        let (pinned, forces) = match constraints {
            Some(constraints) => pinned_rows(constraints, beta, &rhs, &root)?,
            None => (Vec::new(), Array2::zeros((0, p))),
        };
        let mut hessian = hessian;
        let mut tangent_rhs = rhs.clone();
        let unprojected = if pinned.is_empty() {
            None
        } else {
            let full = hessian.clone();
            project_onto_tangent(&mut hessian, &mut tangent_rhs, &root, &forces)?;
            Some(full)
        };
        let spectrum =
            WhitenedHessianSpectrum::decompose(&hessian, &tangent_rhs, rhs_band, &metric)?;
        Ok(Self {
            hessian,
            rhs,
            metric,
            pinned,
            forces,
            unprojected,
            spectrum,
        })
    }

    /// Minimize the model within `radius` and the constraints at `beta`, the
    /// point the model was built at.
    pub(crate) fn step(
        &self,
        beta: &Array1<f64>,
        constraints: Option<&ConstraintSet>,
        radius: f64,
    ) -> Result<Array1<f64>, CustomFamilyError> {
        // A step inside the ball up to the rounding of its own norm is interior:
        // a multiplier solved for at that boundary would perturb Newton's step.
        let radius =
            radius * (1.0 + gam_linalg::roundoff::accumulation_growth(beta.len() + 2));
        let free = self.spectrum.trust_region_step(radius);
        let Some(constraints) = constraints else {
            return Ok(free.delta);
        };
        if feasible_fraction(constraints, beta, &free.delta)? == 1.0 {
            return Ok(free.delta);
        }
        let shift = free.trust_region_shift.unwrap_or(0.0);
        let mut best = self.step_against_walls(beta, constraints, radius, shift)?;
        // The convexified step is blind to a negative direction the right-hand
        // side does not excite, so a saddle is left along that direction itself,
        // on whichever side the walls leave open.
        if radius.is_finite() && self.spectrum.has_resolvable_negative_curvature() {
            let mut best_reduction = self.reduction(&best);
            for length in [radius, -radius] {
                let mut ray = self.most_negative_direction() * length;
                ray *= feasible_fraction(constraints, beta, &ray)?;
                let reduction = self.reduction(&ray);
                if reduction > best_reduction {
                    best = ray;
                    best_reduction = reduction;
                }
            }
        }
        Ok(best)
    }

    /// `H + λD` is strictly convex once λ clears the most negative curvature. It
    /// clears it by that curvature's own size, or by the spectrum's resolution if
    /// that is larger, so the step stays bounded at any radius. The length of its constrained minimizer
    /// falls as λ grows, because δ = 0 is feasible. The right-hand side is the
    /// full one: a wall is left only when that pays for its multiplier.
    fn step_against_walls(
        &self,
        beta: &Array1<f64>,
        constraints: &ConstraintSet,
        radius: f64,
        free_shift: f64,
    ) -> Result<Array1<f64>, CustomFamilyError> {
        let lowest = self
            .spectrum
            .gamma
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let scale = self.spectrum.median_identified_curvature();
        let clearance = self.spectrum.negative_curvature_fill_bar().max(-lowest);
        let mut shift = free_shift.max(clearance - lowest);
        let walls = crate::blockwise_solve::shift_linear_constraints_to_delta(constraints, beta)?;
        let origin = Array1::<f64>::zeros(beta.len());
        let mut active = self.pinned.clone();
        loop {
            let mut convex = self.hessian.clone();
            for (j, weight) in self.metric.iter().enumerate() {
                convex[[j, j]] += shift * weight;
            }
            let (delta, rows) = gam_solve::active_set::solve_quadratic_with_constraint_set(
                &convex,
                &self.rhs,
                &origin,
                &walls,
                Some(active.as_slice()),
            )
            .map_err(|error| CustomFamilyError::trial_point(error.to_string()))?;
            let length = joint_trust_region_metric_step_norm(&delta, &self.metric);
            if length <= radius {
                return Ok(delta);
            }
            let next = (shift + scale) * (length / radius).max(2.0) - scale;
            if !(next.is_finite() && next > shift) {
                return Err(CustomFamilyError::trial_point(format!(
                    "constrained trust-region step has no finite shift that meets its radius \
                     (radius={radius:.3e}, length={length:.3e}, shift={shift:.3e})"
                )));
            }
            shift = next;
            active = rows;
        }
    }

    /// At a mode pressed against its pinned rows, the way past a wall too low for a Laplace
    /// approximation (gam#2765).
    ///
    /// Off the rows, along `v`, the model is `st − ½κt²`, with `s` the force of the rows and `−κ`
    /// the curvature: it climbs `s²/2κ` until `t = s/κ` and falls beyond. The constrained Laplace
    /// term exists where `H + Σμ²aaᵀ` is positive definite, over the pinned rows `a` and their
    /// multipliers `μ`. Where it is not, a wall of one row is below half a unit of log-likelihood,
    /// and a lower mode may lie behind it. The displacement is twice the way to the top, where the
    /// model is back at the mode's level and falling.
    pub(crate) fn past_low_wall(&self) -> Result<Option<Array1<f64>>, CustomFamilyError> {
        let Some(full) = &self.unprojected else {
            return Ok(None);
        };
        let root = self.metric.mapv(f64::sqrt);
        let mut curvature = full.clone();
        for ((i, j), value) in curvature.indexed_iter_mut() {
            *value /= root[i] * root[j];
        }
        let priced = &curvature + &self.forces.t().dot(&self.forces);
        let (values, vectors) = FaerEigh::eigh(&priced, Side::Lower).map_err(|error| {
            CustomFamilyError::trial_point(format!("curvature across the walls: {error:?}"))
        })?;
        let largest = values.iter().fold(0.0_f64, |size, value| size.max(value.abs()));
        let rounding = gam_linalg::roundoff::accumulation_growth(root.len()) * largest;
        let Some(lowest) = (0..values.len())
            .min_by(|&a, &b| values[a].total_cmp(&values[b]))
            .filter(|&k| values[k] < -rounding)
        else {
            return Ok(None);
        };
        let direction = vectors.column(lowest);
        let climb = -(&self.rhs / &root).dot(&direction);
        let fall = -direction.dot(&curvature.dot(&direction));
        Ok(Some(&direction * (2.0 * climb / fall) / &root))
    }

    fn reduction(&self, delta: &Array1<f64>) -> f64 {
        joint_quadratic_predicted_reduction(&self.rhs, &self.curvature_along(delta), delta)
    }

    /// The Hessian times `delta`, across the pinned walls as well as along them.
    pub(crate) fn curvature_along(&self, delta: &Array1<f64>) -> Array1<f64> {
        self.unprojected.as_ref().unwrap_or(&self.hessian).dot(delta)
    }

    /// Unit length in the trust metric.
    fn most_negative_direction(&self) -> Array1<f64> {
        let gamma = &self.spectrum.gamma;
        let lowest = (0..gamma.len()).fold(0, |low, k| if gamma[k] < gamma[low] { k } else { low });
        &self.spectrum.evecs.column(lowest) * &self.spectrum.d_inv_sqrt
    }
}

/// The largest fraction of `delta` that keeps `beta + fraction·delta` feasible.
/// A row the whole step leaves within the feasibility tolerance does not limit
/// it, so drift at rounding level off a tight row never shortens a step.
fn feasible_fraction(
    constraints: &ConstraintSet,
    beta: &Array1<f64>,
    delta: &Array1<f64>,
) -> Result<f64, CustomFamilyError> {
    let values = constraints.values(beta.view())?;
    let rates = constraints.values(delta.view())?;
    let norms = constraints.all_row_norms();
    let bounds = constraints.all_bounds();
    let mut fraction = 1.0_f64;
    for row in 0..values.len() {
        if bounds[row] == f64::NEG_INFINITY {
            continue;
        }
        let slack = values[row] - bounds[row];
        let end = slack + rates[row];
        if !(end.is_finite() && norms[row].is_finite()) {
            return Err(CustomFamilyError::trial_point(format!(
                "constraint row {row} is not finite at the proposed step \
                 (slack {slack:.3e}, drift {:.3e}, row norm {:.3e})",
                rates[row], norms[row],
            )));
        }
        if rates[row] < 0.0 && end < -ACTIVE_SET_PRIMAL_FEASIBILITY_TOL * norms[row] {
            fraction = fraction.min(slack.max(0.0) / -rates[row]);
        }
    }
    Ok(fraction)
}

/// The rows tight at `beta` with a positive multiplier in the metric `root²`,
/// and those rows in the coordinates `root·δ`, each times its multiplier.
fn pinned_rows(
    constraints: &ConstraintSet,
    beta: &Array1<f64>,
    rhs: &Array1<f64>,
    root: &Array1<f64>,
) -> Result<(Vec<usize>, Array2<f64>), CustomFamilyError> {
    let values = constraints.values(beta.view())?;
    let norms = constraints.all_row_norms();
    let bounds = constraints.all_bounds();
    let tight: Vec<usize> = (0..constraints.nrows())
        .filter(|&row| {
            norms[row] > 0.0
                && bounds[row] != f64::NEG_INFINITY
                && values[row] - bounds[row] < ACTIVE_SET_PRIMAL_FEASIBILITY_TOL * norms[row]
        })
        .collect();
    if tight.is_empty() {
        return Ok((tight, Array2::zeros((0, beta.len()))));
    }
    let normals = &constraints.gather_rows(&tight)?.a / root;
    let gradient = -(rhs / root);
    let face = crate::blockwise_solve::positive_multiplier_face(&normals, &gradient).ok_or_else(
        || {
            CustomFamilyError::trial_point(format!(
                "the multipliers of the {} constraint rows tight at this iterate could not be \
                 certified",
                tight.len()
            ))
        },
    )?;
    let pinned = face.iter().map(|&(k, _)| tight[k]).collect();
    let held: Vec<usize> = face.iter().map(|&(k, _)| k).collect();
    let mut forces = normals.select(ndarray::Axis(0), &held);
    for (mut row, &(_, multiplier)) in forces.rows_mut().into_iter().zip(&face) {
        row *= multiplier;
    }
    Ok((pinned, forces))
}

/// `H ← D^{1/2}(P H̃ P + QQᵀ)D^{1/2}` and `rhs ← D^{1/2} P D^{-1/2} rhs`, with `Q`
/// spanning the rows of `normals`.
fn project_onto_tangent(
    hessian: &mut Array2<f64>,
    rhs: &mut Array1<f64>,
    root: &Array1<f64>,
    normals: &Array2<f64>,
) -> Result<(), CustomFamilyError> {
    let p = root.len();
    let mut unit = normals.clone();
    for mut row in unit.rows_mut() {
        let norm = row.dot(&row).sqrt();
        row /= norm;
    }
    // Repeated and dependent rows only leave zero eigenvalues in the Gram matrix.
    let (weights, vectors) = FaerEigh::eigh(&unit.dot(&unit.t()), Side::Lower)
        .map_err(|error| CustomFamilyError::trial_point(format!("pinned face basis: {error:?}")))?;
    let largest = weights.iter().copied().fold(0.0_f64, f64::max);
    let cutoff = gam_linalg::roundoff::accumulation_growth(p + unit.nrows()) * largest;
    let kept: Vec<usize> = (0..weights.len()).filter(|&k| weights[k] > cutoff).collect();
    let mut q = unit.t().dot(&vectors.select(ndarray::Axis(1), &kept));
    for (mut column, &k) in q.columns_mut().into_iter().zip(&kept) {
        column /= weights[k].sqrt();
    }

    for ((i, j), value) in hessian.indexed_iter_mut() {
        *value /= root[i] * root[j];
    }
    let hq = hessian.dot(&q);
    let across = q.t().dot(&hq) + Array2::<f64>::eye(q.ncols());
    let coupling = hq.dot(&q.t());
    *hessian -= &coupling;
    *hessian -= &coupling.t();
    *hessian += &q.dot(&across).dot(&q.t());
    for ((i, j), value) in hessian.indexed_iter_mut() {
        *value *= root[i] * root[j];
    }
    symmetrize_dense_in_place(hessian);

    let whitened = &*rhs / root;
    let tangent = &whitened - &q.dot(&q.t().dot(&whitened));
    *rhs = &tangent * root;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_problem::LinearInequalityConstraints;
    use ndarray::array;

    fn walls(a: Array2<f64>, b: Array1<f64>) -> ConstraintSet {
        ConstraintSet::Dense(LinearInequalityConstraints::new(a, b).expect("constraint fixture"))
    }

    /// The model at `beta` and its step within `radius`.
    fn solve(
        hessian: &Array2<f64>,
        rhs: &Array1<f64>,
        metric: &Array1<f64>,
        beta: &Array1<f64>,
        set: &ConstraintSet,
        radius: f64,
    ) -> (FaceModel, Array1<f64>) {
        let exact = Array1::zeros(beta.len());
        let model = FaceModel::new(hessian.clone(), rhs.clone(), &exact, metric, beta, Some(set))
            .expect("model");
        let step = model.step(beta, Some(set), radius).expect("step");
        assert_eq!(
            feasible_fraction(set, beta, &step).expect("feasibility"),
            1.0,
            "the step leaves the constraints: {step}"
        );
        (model, step)
    }

    fn assert_close(actual: &Array1<f64>, expected: &[f64], tolerance: f64) {
        assert_eq!(actual.len(), expected.len());
        for (left, right) in actual.iter().zip(expected) {
            assert!(
                (left - right).abs() <= tolerance,
                "{actual} against {expected:?}"
            );
        }
    }

    /// The Hessian has a negative direction, but only across the wall the
    /// iterate is pressed against. Along the wall the step is Newton's.
    #[test]
    fn curvature_across_a_pinned_wall_does_not_damp_the_step_along_it() {
        let hessian = array![[-3.0, 0.7, 0.2], [0.7, 2.0, 0.5], [0.2, 0.5, 4.0]];
        let rhs = array![-5.0, 1.0, -2.0];
        let set = walls(array![[1.0, 0.0, 0.0]], array![0.0]);
        let (model, step) =
            solve(&hessian, &rhs, &array![3.0, 2.0, 4.0], &Array1::zeros(3), &set, 100.0);
        assert_eq!(model.pinned, vec![0]);
        assert!(!model.spectrum.has_resolvable_negative_curvature());
        let determinant = 2.0 * 4.0 - 0.5 * 0.5;
        assert_close(
            &step,
            &[
                0.0,
                (4.0 * 1.0 - 0.5 * -2.0) / determinant,
                (2.0 * -2.0 - 0.5 * 1.0) / determinant,
            ],
            1e-13,
        );
    }

    /// The wall is `μ²/2κ` high. Below half a unit there is a way past it, on the open side; at
    /// a multiplier with `μ² > κ` there is none, at any scale of the row or the metric.
    #[test]
    fn a_low_wall_has_a_way_past_it_and_a_high_one_has_none() {
        let hessian = array![[-1.0, 0.0], [0.0, 2.0]];
        for (scale, metric) in [(1.0, array![1.0, 1.0]), (-3.0, array![4.0, 0.5])] {
            let set = walls(array![[scale, 0.0]], array![0.0]);
            for (multiplier, way) in [(0.5, Some(1.0)), (1.5, None)] {
                let rhs = array![-multiplier * f64::signum(scale), 0.0];
                let (model, _) = solve(&hessian, &rhs, &metric, &Array1::zeros(2), &set, 0.1);
                let past = model.past_low_wall().expect("wall");
                assert_eq!(past.is_some(), way.is_some(), "multiplier {multiplier}: {past:?}");
                if let (Some(past), Some(way)) = (past, way) {
                    assert_close(&past, &[way * f64::signum(scale), 0.0], 1e-13);
                }
            }
        }
    }

    /// Two copies of one wall pin one direction, and the unpinned copy does not
    /// block the step along the other.
    #[test]
    fn a_repeated_wall_pins_one_direction() {
        let hessian = array![[2.0, 0.3], [0.3, 1.0]];
        let rhs = array![-1.0, 0.2];
        let metric = array![2.0, 1.0];
        let beta = Array1::zeros(2);
        let once = walls(array![[1.0, 1.0]], array![0.0]);
        let twice = walls(array![[1.0, 1.0], [2.0, 2.0]], array![0.0, 0.0]);
        let (_, once) = solve(&hessian, &rhs, &metric, &beta, &once, 10.0);
        let (_, twice) = solve(&hessian, &rhs, &metric, &beta, &twice, 10.0);
        assert!((once[0] + once[1]).abs() <= 1e-14, "the step leaves the wall: {once}");
        assert!(once[1] > 0.1, "the step along the wall is lost: {once}");
        assert_close(&twice, &[once[0], once[1]], 1e-13);
    }

    /// The gradient pulls the iterate off both walls it touches, so neither is
    /// pinned and the step is the free trust-region step of an indefinite model.
    #[test]
    fn walls_with_no_positive_multiplier_do_not_pin() {
        let set = walls(array![[1.0, 0.0], [0.0, 1.0]], array![0.0, 0.0]);
        let (model, step) = solve(
            &array![[-1.0, 0.0], [0.0, -1.0]],
            &array![1.0, 2.0],
            &Array1::ones(2),
            &Array1::zeros(2),
            &set,
            1.0,
        );
        assert!(model.pinned.is_empty());
        assert_close(&step, &[1.0 / 5.0_f64.sqrt(), 2.0 / 5.0_f64.sqrt()], 1e-12);
    }

    /// A step that would cross a new wall ends on it, inside the radius, at the
    /// minimizer of the model along the wall.
    #[test]
    fn a_step_that_meets_a_new_wall_stops_on_it() {
        let hessian = array![[2.0, 1.0], [1.0, 3.0]];
        let rhs = array![4.0, 1.0];
        let metric = array![2.0, 3.0];
        let beta = Array1::zeros(2);
        let set = walls(array![[-1.0, 0.0]], array![-0.5]);
        let (_, step) = solve(&hessian, &rhs, &metric, &beta, &set, 100.0);
        assert_close(&step, &[0.5, (1.0 - 0.5) / 3.0], 1e-9);
        let (model, short) = solve(&hessian, &rhs, &metric, &beta, &set, 0.8);
        let length = joint_trust_region_metric_step_norm(&short, &metric);
        assert!(length <= 0.8 * (1.0 + 1e-12), "length {length}");
        assert!(model.reduction(&short) > 0.0);
    }

    /// #2714: a weak but resolved mode keeps its own curvature when the step also
    /// has to stop on a wall.
    #[test]
    fn meeting_a_wall_does_not_stiffen_a_weak_mode_2714() {
        let set = walls(array![[-1.0, 0.0]], array![-0.5]);
        let (_, step) = solve(
            &array![[2.0, 0.0], [0.0, 1e-6]],
            &array![4.0, 1e-6],
            &Array1::ones(2),
            &Array1::zeros(2),
            &set,
            100.0,
        );
        assert_close(&step, &[0.5, 1.0], 1e-6);
    }

    /// Three independent walls are met in one step while a fourth stays pinned.
    #[test]
    fn independent_new_walls_are_met_in_one_step() {
        let set = walls(
            array![
                [1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 0.0, 0.0, -1.0]
            ],
            array![0.0, -0.25, -0.5, -0.75],
        );
        let (model, step) = solve(
            &Array2::eye(4),
            &array![-1.0, 1.0, 1.0, 1.0],
            &Array1::ones(4),
            &Array1::zeros(4),
            &set,
            1.0e6,
        );
        assert_eq!(model.pinned, vec![0]);
        assert_close(&step, &[0.0, 0.25, 0.5, 0.75], 1e-9);
    }

    /// Meeting a second wall that is oblique to the pinned one must not make it
    /// free to leave the pinned one: its multiplier is charged, so the step
    /// decreases the true model, not only the projected one.
    #[test]
    fn leaving_a_pinned_wall_is_charged_its_multiplier() {
        let hessian = array![[1.0, 0.0], [0.0, 1.0]];
        let rhs = array![-10.0, 1.0];
        // x ≥ 0 is pinned; x − y ≥ −0.1 is met on the way to y = 1, and x > 0
        // would let y go further.
        let set = walls(array![[1.0, 0.0], [1.0, -1.0]], array![0.0, -0.1]);
        let (model, step) =
            solve(&hessian, &rhs, &Array1::ones(2), &Array1::zeros(2), &set, 100.0);
        assert_eq!(model.pinned, vec![0]);
        assert_close(&step, &[0.0, 0.1], 1e-9);
    }

    /// At a stationary point that is a saddle along the wall, the step leaves
    /// along the negative direction and the model falls.
    #[test]
    fn a_saddle_on_the_face_is_left_along_its_negative_direction() {
        let hessian = array![[1.0, 0.0, 0.0], [0.0, -0.5, 0.0], [0.0, 0.0, 2.0]];
        let set = walls(array![[1.0, 0.0, 0.0]], array![0.0]);
        let (model, step) = solve(
            &hessian,
            &array![-1.0, 0.0, 0.0],
            &Array1::ones(3),
            &Array1::zeros(3),
            &set,
            0.25,
        );
        assert!(model.spectrum.has_resolvable_negative_curvature());
        assert!(step[0].abs() <= 1e-14);
        assert!((step[1].abs() - 0.25).abs() <= 1e-12, "{step}");
        assert!((model.reduction(&step) - 0.5 * 0.5 * 0.0625).abs() <= 1e-12);
    }

    /// The same saddle with a wall on one side of the negative direction: the
    /// step takes the open side, at every radius, whichever side that is.
    #[test]
    fn a_saddle_against_a_wall_is_left_on_the_open_side() {
        let hessian = array![[-2.0, 0.0], [0.0, 1.0]];
        for side in [1.0, -1.0] {
            let set = walls(array![[side, 0.0]], array![0.0]);
            for radius in [2.0, 1e-3] {
                let (_, step) = solve(
                    &hessian,
                    &Array1::zeros(2),
                    &Array1::ones(2),
                    &Array1::zeros(2),
                    &set,
                    radius,
                );
                assert_close(&step, &[side * radius, 0.0], 1e-12);
            }
        }
    }

    /// gnomon#2359: on a Hessian whose stiffest curvature is 3e9 and an iterate
    /// of order one on a wall, the stationarity left on the face is within a
    /// backward-stable solve of the STEP, `c·ε·‖H‖·‖δ‖`. Solving for the new
    /// iterate instead of the step carries `ε·‖H‖·‖β‖`, five decades more.
    #[test]
    fn the_step_is_accurate_to_its_own_length_2359() {
        let hessian = array![[3.27e9, 5.0, 2.0], [5.0, 50.0, 3.0], [2.0, 3.0, 20.0]];
        let beta = array![8.9e-10, 1.45, -0.8];
        let normal = array![0.0, 1.0, 1.0];
        let set = walls(array![[0.0, 1.0, 1.0]], array![normal.dot(&beta)]);
        let rhs = array![2.0e-4, -3.0e-4, -1.0e-4];
        let (model, step) = solve(&hessian, &rhs, &hessian.diag().to_owned(), &beta, &set, 1.0);
        assert_eq!(model.pinned, vec![0]);
        let after = &rhs - &hessian.dot(&step);
        let multiplier = normal.dot(&after) / normal.dot(&normal);
        let face_residual = (&after - &(&normal * multiplier))
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        let step_inf = step.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()));
        let bound = 4.0 * 3.0 * f64::EPSILON * 3.27e9 * step_inf;
        assert!(
            face_residual <= bound,
            "face stationarity {face_residual:.3e} exceeds the step's rounding {bound:.3e}"
        );
    }

    /// Without a radius a null mode takes no step and a negative one takes the step of its
    /// magnitude, up to the wall it meets.
    #[test]
    fn a_singular_or_indefinite_model_has_a_step_without_a_radius() {
        let free = |hessian: Array2<f64>, rhs: Array1<f64>| {
            let beta = Array1::zeros(rhs.len());
            let exact = beta.clone();
            let model = FaceModel::new(hessian, rhs, &exact, &Array1::ones(beta.len()), &beta, None)
                .expect("model");
            model.step(&beta, None, f64::INFINITY).expect("step")
        };
        let step = free(array![[1.0, 1.0], [1.0, 1.0]], array![3.0, 1.0]);
        assert_close(&step, &[1.0, 1.0], 1e-12);
        let step = free(array![[3.0, 0.0], [0.0, -2.0]], array![3.0, 2.0]);
        assert_close(&step, &[1.0, 1.0], 1e-12);

        let set = walls(array![[1.0]], array![1.0]);
        let beta = array![1.5];
        let model = FaceModel::new(
            array![[-1.0]],
            array![-1.0],
            &array![0.0],
            &array![1.0],
            &beta,
            Some(&set),
        )
        .expect("model");
        let step = model.step(&beta, Some(&set), f64::INFINITY).expect("step");
        assert_close(&step, &[-0.5], 1e-12);
    }

    /// A penalty of `1e7` leaves the step along its null space at the scale of the
    /// likelihood curvature there, of either sign (gam#979).
    #[test]
    fn an_oversmoothed_penalty_does_not_damp_its_null_space_979() {
        for curvature in [0.4, -0.4] {
            let across = array![1.0, -1.0, 0.0] / 2.0_f64.sqrt();
            let outer = across
                .view()
                .insert_axis(ndarray::Axis(1))
                .dot(&across.view().insert_axis(ndarray::Axis(0)));
            let likelihood = Array2::<f64>::eye(3) + &outer * (curvature - 1.0);
            let penalty = Array2::<f64>::from_elem((3, 3), 1.0e7);
            let metric = joint_penalty_preconditioner_diag(
                &likelihood.diag().to_owned(),
                &[(0, 3)],
                std::slice::from_ref(&penalty),
                None,
            );
            let rhs = &across * 0.2;
            let beta = Array1::zeros(3);
            let exact = beta.clone();
            let model =
                FaceModel::new(likelihood + penalty, rhs, &exact, &metric, &beta, None)
                    .expect("model");
            let step = model.step(&beta, None, f64::INFINITY).expect("step");
            assert_close(&step, (&across * 0.5).as_slice().expect("contiguous"), 1e-6);
        }
    }

    #[test]
    fn a_model_of_the_wrong_size_is_refused() {
        let set = walls(array![[1.0, 0.0]], array![0.0]);
        let refused = FaceModel::new(
            Array2::eye(2),
            array![1.0],
            &Array1::zeros(2),
            &Array1::ones(2),
            &Array1::zeros(2),
            Some(&set),
        );
        assert!(refused.is_err());
    }
}
