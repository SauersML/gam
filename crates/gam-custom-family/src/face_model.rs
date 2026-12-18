//! The joint Newton model on the face its iterate is pressed against, and the
//! one trust-region step taken from it.
//!
//! The model is `q(δ) = ½ δᵀHδ − rhsᵀδ` with `H` the exact Hessian of the
//! penalized objective, over a trust region and `A(β + δ) ≥ b`. The region measures
//! a step by the size of the curvature along each coefficient and by the whole
//! penalty, `‖δ‖² = Σ s_jδ_j² + ‖Eδ‖²`, and the model is held in coordinates `w` in
//! which it is the ball `‖w‖ ≤ r`. They keep each strong penalty to its own rows
//! ([`GradedCoordinates`]). In the coefficients the rounding of a penalty at a
//! strength of `e³⁷` covers ordinary curvature in every direction, and a mode was
//! certified there with 7e-4 of the objective left.
//!
//! The rows of `A` that are tight at `β` with a positive multiplier pin their
//! directions, so the curvature that decides the step, the escape from a saddle and
//! the convergence certificate is the one on their tangent. With `Q` an orthonormal
//! basis of the pinned rows and `P = I − QQᵀ`, that is `P H P + QQᵀ`: exact on the
//! tangent, and unit curvature (the scale of `H` in these coordinates) across it. An
//! ambient Hessian that is indefinite only across the face therefore still gives
//! the undamped Newton step along it.
//!
//! The multipliers are those of the projection in the same coordinates. What is
//! left of the right-hand side is then the steepest-descent direction of the
//! tight cone, which no tight row blocks, so a rejected step always becomes
//! acceptable as the radius falls.

use super::*;
use crate::whitened_spectrum::WhitenedHessianSpectrum;
use gam_linalg::faer_ndarray::{FaerCholesky, fast_ab, fast_abt, fast_ata, fast_atb};
use gam_linalg::graded::GradedCoordinates;
use gam_linalg::roundoff::accumulation_growth;
use gam_linalg::triangular::forward_substitution_lower_matrix;
use gam_solve::active_set::{ACTIVE_SET_PRIMAL_FEASIBILITY_TOL, shortest_solution};
use ndarray::ArrayView1;

/// `√ε`: the smallest size a coefficient has in the metric, where its curvatures are near one.
const FLAT_SIZE: f64 = 1.490_116_119_384_765_6e-8;

/// The penalty `½‖Eβ − e‖²`, its strengths inside `E` and `e`.
pub(crate) struct PenaltyRows {
    pub(crate) root: Array2<f64>,
    pub(crate) place: Array1<f64>,
}

impl PenaltyRows {
    /// `Eβ − e`.
    pub(crate) fn pull(&self, beta: &Array1<f64>) -> Array1<f64> {
        self.root.dot(beta) - &self.place
    }

    /// How far rounding can move each entry of [`Self::pull`]. The coefficients enter: a band from
    /// the size of the penalty alone certified a residual of 0.15 (#2812).
    fn pull_band(&self, beta: &Array1<f64>) -> Array1<f64> {
        let size = self.root.mapv(f64::abs).dot(&beta.mapv(f64::abs)) + self.place.mapv(f64::abs);
        size * accumulation_growth(beta.len() + 1)
    }

    /// The penalty's gradient `Eᵀ(Eβ − e)`.
    pub(crate) fn gradient(&self, beta: &Array1<f64>) -> Array1<f64> {
        self.root.t().dot(&self.pull(beta))
    }
}

/// The parts of `F` around an iterate `β`: its Hessian is `C + EᵀE` and its gradient there
/// `Eᵀ(Eβ − e) − slope`.
pub(crate) struct Expansion<'a> {
    /// `C`: the curvature of everything but the penalty.
    pub(crate) curvature: &'a Array2<f64>,
    pub(crate) slope: &'a Array1<f64>,
    /// How far rounding can move each entry of `slope`.
    pub(crate) slope_band: &'a Array1<f64>,
    /// The size of `C` along each coefficient, by which the region measures it.
    pub(crate) scale: ArrayView1<'a, f64>,
    pub(crate) penalty: &'a PenaltyRows,
}

pub(crate) struct FaceModel {
    /// `W⁻¹`, from a step in the coefficients to `w`. Its transpose takes a slope in `w` back.
    steps: Array2<f64>,
    /// `Wᵀ`, from a slope in the coefficients to `w`. Its transpose takes a step in `w` back.
    slopes: Array2<f64>,
    /// The whole curvature, and the one of the face.
    full: Array2<f64>,
    hessian: Array2<f64>,
    /// `−∇F`, and how far rounding can move each entry.
    rhs: Array1<f64>,
    band: Array1<f64>,
    /// `rhs` without the multipliers of the pinned rows, and how far rounding can move each entry.
    tangent: Array1<f64>,
    tangent_band: Array1<f64>,
    pinned: Vec<usize>,
    pub(crate) spectrum: WhitenedHessianSpectrum,
}

impl FaceModel {
    /// The model at `beta`, which must satisfy `constraints`.
    pub(crate) fn new(
        at: Expansion<'_>,
        beta: &Array1<f64>,
        constraints: Option<&ConstraintSet>,
    ) -> Result<Self, CustomFamilyError> {
        let p = beta.len();
        let Expansion { curvature, slope, slope_band, scale, penalty } = at;
        if curvature.dim() != (p, p)
            || [slope.len(), slope_band.len(), scale.len(), penalty.root.ncols()] != [p; 4]
            || penalty.place.len() != penalty.root.nrows()
            || constraints.is_some_and(|set| set.ncols() != p)
        {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "face model: {p} coefficients, curvature {:?}, slope {}, scale {}, penalty \
                     {:?}, constraint columns {:?}",
                    curvature.dim(),
                    slope.len(),
                    scale.len(),
                    penalty.root.dim(),
                    constraints.map(ConstraintSet::ncols),
                ),
            });
        }
        if let Some(constraints) = constraints {
            check_linear_feasibility(beta, constraints)?;
        }

        // `C` has the size one in the graded units. A coefficient that is nothing there needs some
        // measure for the metric to have a root. At `√ε` its curvature is still told from none.
        let graded = GradedCoordinates::new(scale, &penalty.root);
        let own = (&(&scale / &graded.units) / &graded.units).mapv(|size| size.max(FLAT_SIZE));
        let metric = graded.turned(&Array2::from_diag(&own)) + fast_abt(&graded.root, &graded.root);
        let root = metric
            .cholesky(Side::Lower)
            .map_err(|error| {
                CustomFamilyError::trial_point(format!("the trust region has no metric: {error}"))
            })?
            .lower_triangular();
        let steps = fast_atb(&root, &(&graded.turn * &graded.units));
        let slopes = forward_substitution_lower_matrix(&root, &(&graded.turn / &graded.units));
        let rows = forward_substitution_lower_matrix(&root, &graded.root);
        let half = forward_substitution_lower_matrix(
            &root,
            &graded.turned(&graded.in_units(curvature)),
        );
        let mut hessian = forward_substitution_lower_matrix(&root, &half.t());
        hessian += &fast_abt(&rows, &rows);
        symmetrize_in_place(&mut hessian);

        let pull = penalty.pull(beta);
        let rhs = slopes.dot(slope) - rows.dot(&pull);
        let growth = accumulation_growth(p + rows.ncols() + 3);
        let band = slopes.mapv(f64::abs).dot(&(slope_band + &(slope.mapv(f64::abs) * growth)))
            + rows.mapv(f64::abs).dot(&(penalty.pull_band(beta) + pull.mapv(f64::abs) * growth));
        if rhs.iter().chain(&band).any(|value| !value.is_finite()) {
            return Err(CustomFamilyError::trial_point(
                "joint Newton: the gradient or its rounding band is not finite".to_string(),
            ));
        }

        let (pinned, normals) = match constraints {
            Some(constraints) => pinned_rows(constraints, beta, &rhs, &slopes)?,
            None => (Vec::new(), Array2::zeros((0, p))),
        };
        Self::on_face(steps, slopes, hessian, rhs, band, pinned, &normals)
    }

    /// The model of the curvature `full` on the face of the rows `pinned`, which are `normals` in
    /// its coordinates.
    fn on_face(
        steps: Array2<f64>,
        slopes: Array2<f64>,
        full: Array2<f64>,
        rhs: Array1<f64>,
        band: Array1<f64>,
        pinned: Vec<usize>,
        normals: &Array2<f64>,
    ) -> Result<Self, CustomFamilyError> {
        let mut hessian = full.clone();
        let (mut tangent, mut tangent_band) = (rhs.clone(), band.clone());
        if !pinned.is_empty() {
            project_onto_tangent(&mut hessian, &mut tangent, &mut tangent_band, normals)?;
        }
        // The modes lie in the tangent, so the band of the whole right-hand side bounds theirs.
        let spectrum = WhitenedHessianSpectrum::decompose(&hessian, &tangent, &band)?;
        Ok(Self {
            steps,
            slopes,
            full,
            hessian,
            rhs,
            band,
            tangent,
            tangent_band,
            pinned,
            spectrum,
        })
    }

    /// The same model seen from `way` away, on the face of the rows `pinned`.
    fn moved(
        &self,
        way: &Array1<f64>,
        pinned: Vec<usize>,
        constraints: &ConstraintSet,
    ) -> Result<Self, CustomFamilyError> {
        let rhs = &self.rhs - &self.full.dot(&self.steps.dot(way));
        let normals = fast_abt(&constraints.gather_rows(&pinned)?.a, &self.slopes);
        let (steps, slopes) = (self.steps.clone(), self.slopes.clone());
        Self::on_face(steps, slopes, self.full.clone(), rhs, self.band.clone(), pinned, &normals)
    }

    /// `−∇F` in the coefficients.
    pub(crate) fn downhill(&self) -> Array1<f64> {
        self.steps.t().dot(&self.rhs)
    }

    /// `−∇F` in the coefficients without the multipliers of the pinned rows, which are no defect
    /// of a constrained mode. The multipliers are taken off here and not in the coefficients: there
    /// the rounding of a strong penalty would enter them, and so the directions it leaves free.
    pub(crate) fn along_the_face(&self) -> Array1<f64> {
        self.steps.t().dot(&self.tangent)
    }

    /// The part of [`Self::along_the_face`] that its rounding does not explain, judged along each
    /// coordinate: a norm would let one settle on another's rounding (#2976).
    pub(crate) fn resolved_along_the_face(&self) -> Array1<f64> {
        let resolved = ndarray::Zip::from(&self.tangent)
            .and(&self.tangent_band)
            .map_collect(|&value, &band| (value.abs() - band).max(0.0).copysign(value));
        self.steps.t().dot(&resolved)
    }

    /// Lower the model within `radius` and the constraints at `beta`, the point the model was
    /// built at: to its minimum where it curves up along the face.
    ///
    /// Where it curves down, the step goes along the free one to the first wall, along which the
    /// model falls all the way, and on from there with that wall pinned. A shift that made the
    /// model convex would stand for the wall instead, and would damp every other direction by the
    /// negative curvature: beside a wall 1e-6 away a solve went on for 1200 cycles (gam#2765).
    pub(crate) fn step(
        &self,
        beta: &Array1<f64>,
        constraints: Option<&ConstraintSet>,
        radius: f64,
    ) -> Result<Array1<f64>, CustomFamilyError> {
        // A step inside the ball up to the rounding of its own norm is interior:
        // a multiplier solved for at that boundary would perturb Newton's step.
        let radius = radius * (1.0 + accumulation_growth(beta.len() + 2));
        let Some(constraints) = constraints else {
            return Ok(self.slopes.t().dot(&self.spectrum.trust_region_step(radius).delta));
        };
        let mut gone = Array1::<f64>::zeros(beta.len());
        let mut moved: Option<Self> = None;
        // Every round but the last pins one more independent row.
        let face = loop {
            let model = moved.as_ref().unwrap_or(self);
            let at = beta + &gone;
            let room = radius - self.length(&gone);
            let free = model.spectrum.trust_region_step(room);
            let delta = self.slopes.t().dot(&free.delta);
            let (fraction, wall) = feasible_fraction(constraints, &at, &delta)?;
            let (mut way, mut stop) = (&delta * fraction, wall);
            if wall.is_some() {
                if !model.spectrum.has_resolvable_negative_curvature() {
                    let shift = free.trust_region_shift;
                    let (rest, rows) =
                        model.step_against_walls(&at, constraints, room, &delta, shift)?;
                    gone += &rest;
                    break rows;
                }
                // The free step may take the side of a saddle that a wall closes.
                for length in [room, -room] {
                    let ray = model.most_negative_direction() * length;
                    let (fraction, wall) = feasible_fraction(constraints, &at, &ray)?;
                    let ray = ray * fraction;
                    if model.reduction(&ray) > model.reduction(&way) {
                        (way, stop) = (ray, wall);
                    }
                }
            }
            gone += &way;
            let rows: Vec<usize> = model.pinned.iter().copied().chain(stop).collect();
            if stop.is_none() || reaches_trust_boundary(self.length(&gone), radius) {
                break rows;
            }
            moved = Some(model.moved(&way, rows, constraints)?);
        };
        onto_bounds(gone, beta, constraints, &face, &self.slopes)
    }

    /// The minimum of a model without negative curvature, within `radius` and the constraints at
    /// `beta`. `H + λD`, with `D` the metric of the region, is strictly convex once λ clears the
    /// flat directions, so the step stays bounded at any radius. A curvature resolved as positive
    /// needs no λ, however weak it is. The right-hand side is the full one: a wall is left only
    /// when that pays for its multiplier. The rows the step ends on come with it.
    ///
    /// The length of the constrained minimizer falls as λ grows, because δ = 0 is feasible, so
    /// one λ takes a step that is too long to the boundary of the region. A step `δ` along one
    /// mode has the curvature `κ = δᵀHδ/‖δ‖²_D` at every λ and the length `r` at
    /// `(κ + λ)‖δ‖_D/r − κ`. That is iterated inside a bracket. With any other curvature in place
    /// of the step's own, a weak mode is damped by a λ of the stiff ones' size: such a step stayed
    /// far inside the region, which then never grew (gam#4592).
    ///
    /// The step is solved for as a multiple of the length of `free`, the step without walls. The
    /// solver lets a row pass its bound by an absolute tolerance, which so shrinks with the radius.
    fn step_against_walls(
        &self,
        beta: &Array1<f64>,
        constraints: &ConstraintSet,
        radius: f64,
        free: &Array1<f64>,
        free_shift: f64,
    ) -> Result<(Array1<f64>, Vec<usize>), CustomFamilyError> {
        let lowest = self
            .spectrum
            .gamma
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let smallest = if lowest > self.spectrum.numerical_floor {
            free_shift
        } else {
            free_shift.max(self.spectrum.negative_curvature_fill_bar() - lowest)
        };
        let unit = free.dot(free).sqrt();
        let walls = constraints
            .shifted_to_delta(beta.view(), unit)
            .map_err(CustomFamilyError::trial_point)?;
        let origin = Array1::<f64>::zeros(beta.len());
        let hessian = fast_atb(&self.steps, &fast_ab(&self.hessian, &self.steps));
        let metric = fast_ata(&self.steps);
        let rhs = self.downhill() / unit;
        let mut active = self.pinned.clone();
        let aim = 0.5 * (TRUST_BOUNDARY_SHARE + 1.0) * radius;
        // The last λ whose step was too long, and the last whose step was too short, with it.
        let (mut shift, mut low, mut width) = (smallest, smallest, f64::INFINITY);
        let mut short: Option<(f64, Array1<f64>, Vec<usize>)> = None;
        loop {
            let mut convex = &hessian + &(&metric * shift);
            symmetrize_in_place(&mut convex);
            let (share, rows) = gam_solve::active_set::solve_quadratic_with_constraint_set(
                &convex,
                &rhs,
                &origin,
                &walls,
                Some(active.as_slice()),
            )
            .map_err(|error| CustomFamilyError::trial_point(error.to_string()))?;
            let delta = share * unit;
            let step = self.steps.dot(&delta);
            let length = step.dot(&step).sqrt();
            let fits = length <= radius;
            if fits && (shift == smallest || reaches_trust_boundary(length, radius)) {
                return Ok((delta, rows));
            }
            let curvature = step.dot(&self.hessian.dot(&step)) / (length * length);
            let mut next = (curvature + shift) * (length / aim) - curvature;
            active.clone_from(&rows);
            if fits {
                short = Some((shift, delta, rows));
            } else {
                low = shift;
            }
            match short.take() {
                Some((high, delta, rows)) => {
                    // A bracket that did not halve is bisected, so the search ends.
                    if !(high - low <= 0.5 * width && next > low && next < high) {
                        next = 0.5 * (low + high);
                    }
                    width = high - low;
                    if !(next > low && next < high) {
                        return Ok((delta, rows));
                    }
                    short = Some((high, delta, rows));
                }
                None if next.is_finite() && next > low => {}
                None => {
                    return Err(CustomFamilyError::trial_point(format!(
                        "constrained trust-region step has no finite shift that meets its radius \
                         (radius={radius:.3e}, length={length:.3e}, shift={shift:.3e})"
                    )));
                }
            }
            shift = next;
        }
    }

    /// How far the model falls along `delta`, across the pinned walls as well as along them.
    pub(crate) fn reduction(&self, delta: &Array1<f64>) -> f64 {
        let step = self.steps.dot(delta);
        self.rhs.dot(&step) - 0.5 * step.dot(&self.full.dot(&step))
    }

    /// How far `F` falls along `delta`, where it falls at the rate `end` at its end: the mean of
    /// the slopes at both ends.
    pub(crate) fn fall_by_slopes(&self, delta: &Array1<f64>, end: f64) -> f64 {
        0.5 * (self.rhs.dot(&self.steps.dot(delta)) + end)
    }

    /// The length by which the region measures `delta`.
    pub(crate) fn length(&self, delta: &Array1<f64>) -> f64 {
        let step = self.steps.dot(delta);
        step.dot(&step).sqrt()
    }

    /// Of unit length by [`Self::length`].
    fn most_negative_direction(&self) -> Array1<f64> {
        let gamma = &self.spectrum.gamma;
        let lowest = (0..gamma.len()).fold(0, |low, k| if gamma[k] < gamma[low] { k } else { low });
        self.slopes.t().dot(&self.spectrum.evecs.column(lowest))
    }
}

/// `delta` with the rows of `face` ending on their bounds, and with them every row that would end
/// beyond its own. The way there is the shortest one as `slopes` measures it, which climbs a
/// strong penalty as little as it can.
///
/// A row is on its bound up to the rounding of its own terms ([`slacks`]). The solves end there
/// up to the rounding of every coefficient, and let a row pass its bound by their tolerance. The
/// criterion's cone term reads such a row as free, without its multiplier, and refuses the
/// negative curvature across the wall. And where the row has the multiplier `μ`, `F` moves by `μ`
/// times that distance, which near the mode is more than a step gains.
pub(crate) fn onto_bounds(
    mut delta: Array1<f64>,
    beta: &Array1<f64>,
    constraints: &ConstraintSet,
    face: &[usize],
    slopes: &Array2<f64>,
) -> Result<Array1<f64>, CustomFamilyError> {
    let mut seated = face.to_vec();
    let mut farthest = f64::INFINITY;
    let rows = loop {
        let end = beta + &delta;
        // One at a time: where neighbours cross together, the way back of the farthest usually
        // takes the others along.
        if seated.len() < beta.len()
            && let Some(row) = farthest_beyond(constraints, &end, &seated)?
        {
            seated.push(row);
            farthest = f64::INFINITY;
        }
        if seated.is_empty() {
            return Ok(delta);
        }
        let rows = constraints.gather_rows(&seated)?;
        let mut normals = fast_abt(&rows.a, slopes);
        let mut way = Array1::<f64>::zeros(seated.len());
        let mut off = 0.0_f64;
        for (k, (slack, band)) in slacks(&rows, &end).into_iter().enumerate() {
            let mut normal = normals.row_mut(k);
            let norm = normal.dot(&normal).sqrt();
            if norm > 0.0 {
                normal /= norm;
                way[k] = -slack / norm;
                off = off.max(if slack.abs() > band { way[k].abs() } else { 0.0 });
            }
        }
        if !(off > 0.0 && off <= 0.5 * farthest) {
            break rows;
        }
        farthest = off;
        let way = shortest_solution(&normals, &way).ok_or_else(|| {
            CustomFamilyError::trial_point(format!(
                "no way onto the bounds of {} constraint rows was found",
                seated.len()
            ))
        })?;
        delta += &slopes.t().dot(&way);
    };
    for (normal, &bound) in rows.a.rows().into_iter().zip(&rows.b) {
        let mut entries = normal.iter().enumerate().filter(|(_, weight)| **weight != 0.0);
        if let (Some((j, &weight)), None) = (entries.next(), entries.next()) {
            delta[j] = bound / weight - beta[j];
        }
    }
    Ok(delta)
}

/// The slack `a·β − b` of each row, and how far the rounding of its own terms can move it. The
/// criterion's cone term tells a row on its bound from one inside by the same band.
fn slacks(rows: &LinearInequalityConstraints, beta: &Array1<f64>) -> Vec<(f64, f64)> {
    let growth = accumulation_growth(beta.len() + 1);
    let slack = |row: ArrayView1<'_, f64>, bound: f64| {
        let size: f64 = row.iter().zip(beta).map(|(weight, value)| (weight * value).abs()).sum();
        (row.dot(beta) - bound, growth * (size + bound.abs()))
    };
    rows.a.rows().into_iter().zip(&rows.b).map(|(row, &bound)| slack(row, bound)).collect()
}

/// The row not among `seated` that `beta` is farthest beyond, by more than its rounding.
fn farthest_beyond(
    constraints: &ConstraintSet,
    beta: &Array1<f64>,
    seated: &[usize],
) -> Result<Option<usize>, CustomFamilyError> {
    let values = constraints.values(beta.view())?;
    let norms = constraints.all_row_norms();
    let bounds = constraints.all_bounds();
    let beyond = |row: usize| (bounds[row] - values[row]) / norms[row];
    let farthest = (0..values.len())
        .filter(|&row| norms[row] > 0.0 && beyond(row) > 0.0 && !seated.contains(&row))
        .max_by(|&left, &right| beyond(left).total_cmp(&beyond(right)));
    let Some(row) = farthest else {
        return Ok(None);
    };
    let (slack, band) = slacks(&constraints.gather_rows(&[row])?, beta)[0];
    Ok((slack < -band).then_some(row))
}

/// The largest fraction of `delta` that keeps `beta + fraction·delta` feasible, and the row
/// that limits it. A row that ends beyond its bound by less than the solver's tolerance, taken
/// of the step's own length, or by rounding does not limit it: [`onto_bounds`] puts it back.
fn feasible_fraction(
    constraints: &ConstraintSet,
    beta: &Array1<f64>,
    delta: &Array1<f64>,
) -> Result<(f64, Option<usize>), CustomFamilyError> {
    let values = constraints.values(beta.view())?;
    let rates = constraints.values(delta.view())?;
    let norms = constraints.all_row_norms();
    let bounds = constraints.all_bounds();
    let growth = accumulation_growth(beta.len() + 1);
    let room = ACTIVE_SET_PRIMAL_FEASIBILITY_TOL * delta.dot(delta).sqrt()
        + growth * beta.dot(beta).sqrt();
    let (mut fraction, mut wall) = (1.0_f64, None);
    for row in 0..values.len() {
        let slack = values[row] - bounds[row];
        let end = slack + rates[row];
        if !(end.is_finite() && norms[row].is_finite()) {
            return Err(CustomFamilyError::trial_point(format!(
                "constraint row {row} is not finite at the proposed step \
                 (slack {slack:.3e}, drift {:.3e}, row norm {:.3e})",
                rates[row], norms[row],
            )));
        }
        if rates[row] < 0.0 && end < -(room * norms[row] + growth * bounds[row].abs()) {
            let reached = slack.max(0.0) / -rates[row];
            if reached < fraction {
                (fraction, wall) = (reached, Some(row));
            }
        }
    }
    Ok((fraction, wall))
}

/// The rows of `constraints` on their bound at `beta`: a slack of zero, up to its rounding.
///
/// Beside a penalty of `e¹⁹` a mode can lie 5e-9 off a bound that does not hold it. With any fixed
/// distance for tight it was pinned there, and each step went onto the bound at a cost that did not
/// fall with the radius.
pub(crate) fn rows_on_their_bound(
    constraints: &ConstraintSet,
    beta: &Array1<f64>,
) -> Result<(Vec<usize>, Array2<f64>), CustomFamilyError> {
    let values = constraints.values(beta.view())?;
    let norms = constraints.all_row_norms();
    let bounds = constraints.all_bounds();
    // `Σ|a_jβ_j| ≤ ‖a‖‖β‖`, so these hold every row that is tight by its own terms.
    let growth = accumulation_growth(beta.len() + 1);
    let size = beta.dot(beta).sqrt();
    let near: Vec<usize> = (0..constraints.nrows())
        .filter(|&row| {
            let band = growth * (norms[row] * size + bounds[row].abs());
            norms[row] > 0.0 && values[row] - bounds[row] <= band
        })
        .collect();
    let rows = constraints.gather_rows(&near)?;
    let (tight, places): (Vec<usize>, Vec<usize>) = slacks(&rows, beta)
        .iter()
        .enumerate()
        .filter(|(_, (slack, band))| slack <= band)
        .map(|(place, _)| (near[place], place))
        .unzip();
    Ok((tight, rows.a.select(ndarray::Axis(0), &places)))
}

/// The rows on their bound at `beta` with a positive multiplier, and those rows as `slopes` turns
/// them. `rhs` is `−∇F` turned.
fn pinned_rows(
    constraints: &ConstraintSet,
    beta: &Array1<f64>,
    rhs: &Array1<f64>,
    slopes: &Array2<f64>,
) -> Result<(Vec<usize>, Array2<f64>), CustomFamilyError> {
    let (tight, rows) = rows_on_their_bound(constraints, beta)?;
    if tight.is_empty() {
        return Ok((tight, rows));
    }
    let normals = fast_abt(&rows, slopes);
    let face = positive_multiplier_face(&normals, &-rhs).ok_or_else(
        || {
            CustomFamilyError::trial_point(format!(
                "the multipliers of the {} constraint rows tight at this iterate could not be \
                 certified",
                tight.len()
            ))
        },
    )?;
    let pinned = face.iter().map(|&k| tight[k]).collect();
    Ok((pinned, normals.select(ndarray::Axis(0), &face)))
}

/// `H ← P H P + QQᵀ` and `rhs ← P rhs` with its rounding `band`, with `Q` spanning the rows of
/// `normals`.
fn project_onto_tangent(
    hessian: &mut Array2<f64>,
    rhs: &mut Array1<f64>,
    band: &mut Array1<f64>,
    normals: &Array2<f64>,
) -> Result<(), CustomFamilyError> {
    let p = rhs.len();
    let mut unit = normals.clone();
    for mut row in unit.rows_mut() {
        let norm = row.dot(&row).sqrt();
        row /= norm;
    }
    // Repeated and dependent rows only leave zero eigenvalues in the Gram matrix.
    let (weights, vectors) = FaerEigh::eigh(&unit.dot(&unit.t()), Side::Lower)
        .map_err(|error| CustomFamilyError::trial_point(format!("pinned face basis: {error:?}")))?;
    let largest = weights.iter().copied().fold(0.0_f64, f64::max);
    let cutoff = accumulation_growth(p + unit.nrows()) * largest;
    let kept: Vec<usize> = (0..weights.len()).filter(|&k| weights[k] > cutoff).collect();
    let mut q = unit.t().dot(&vectors.select(ndarray::Axis(1), &kept));
    for (mut column, &k) in q.columns_mut().into_iter().zip(&kept) {
        column /= weights[k].sqrt();
    }

    let hq = hessian.dot(&q);
    let across = q.t().dot(&hq) + Array2::<f64>::eye(q.ncols());
    let coupling = hq.dot(&q.t());
    *hessian -= &coupling;
    *hessian -= &coupling.t();
    *hessian += &q.dot(&across).dot(&q.t());
    symmetrize_in_place(hessian);
    let across = q.dot(&q.t().dot(&*rhs));
    *rhs -= &across;
    let sizes = q.mapv(f64::abs);
    let across = sizes.dot(&sizes.t().dot(&*band));
    *band += &across;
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

    /// The model without a penalty, in which the region measures by `metric`.
    fn unpenalized(
        hessian: &Array2<f64>,
        rhs: &Array1<f64>,
        metric: &Array1<f64>,
        beta: &Array1<f64>,
        set: Option<&ConstraintSet>,
    ) -> Result<FaceModel, CustomFamilyError> {
        let penalty =
            PenaltyRows { root: Array2::zeros((0, beta.len())), place: Array1::zeros(0) };
        let at = Expansion {
            curvature: hessian,
            slope: rhs,
            slope_band: &Array1::zeros(rhs.len()),
            scale: metric.view(),
            penalty: &penalty,
        };
        FaceModel::new(at, beta, set)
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
        let model = unpenalized(hessian, rhs, metric, beta, Some(set)).expect("model");
        let step = model.step(beta, Some(set), radius).expect("step");
        assert_eq!(
            feasible_fraction(set, beta, &step).expect("feasibility").0,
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

    /// A coefficient off its bound by less than any rounding of the others ends exactly on it,
    /// also where the wall is met on the way or reached along a negative direction.
    #[test]
    fn a_bounded_coefficient_ends_exactly_on_its_bound() {
        let set = walls(
            array![[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, -1.0, 0.0]],
            array![0.0, 0.0, -0.55],
        );
        let coupled = array![[3.0, 0.7, 0.2], [0.7, 2.0, 0.5], [0.2, 0.5, 4.0]];
        let metric = array![3.0, 2.0, 4.0];
        let beta = array![1e-20, 0.3, -0.7];
        let (_, step) = solve(&coupled, &array![-5.0, 0.1, -2.0], &metric, &beta, &set, 100.0);
        assert_eq!((&beta + &step)[0], 0.0, "beside it");
        assert!((&beta + &step)[1] > 0.0);
        let (_, step) = solve(&coupled, &array![-5.0, -9.0, -2.0], &metric, &beta, &set, 100.0);
        assert_eq!((&beta + &step).slice(s![..2]), array![0.0, 0.0], "met on the way");

        let saddle = array![[3.0, 0.0, 0.0], [0.0, -2.0, 0.1], [0.0, 0.1, 4.0]];
        let (_, step) = solve(&saddle, &array![-5.0, -1e-9, 0.0], &metric, &beta, &set, 100.0);
        assert_eq!((&beta + &step)[1], 0.0, "along the negative direction: {step}");
    }

    /// Newton's step ends 5e-9 beyond the bound, which the tolerance of the walls lets pass.
    #[test]
    fn a_coefficient_does_not_end_beyond_its_bound() {
        let set = walls(array![[2.0, 0.0], [1.0, 1.0]], array![0.0, -9.0]);
        let curvature = array![[3.0, 0.7], [0.7, 2.0]];
        let beta = array![1.0, -0.2];
        let end = array![-5e-9, 0.4];
        let rhs = curvature.dot(&(&end - &beta));
        let (model, step) = solve(&curvature, &rhs, &array![3.0, 2.0], &beta, &set, 100.0);
        assert!(model.pinned.is_empty());
        let reached = &beta + &step;
        assert_eq!(reached[0], 0.0);
        assert!((reached[1] - end[1]).abs() < 1e-12, "{reached}");
    }

    /// Every row the step ends on has a slack of zero by its own terms, whatever its weights, and
    /// also where the step alone passes a second one by less than the solver's tolerance.
    #[test]
    fn a_row_of_several_coefficients_ends_on_its_bound() {
        let rows = array![[0.37, 1.0, 0.0], [0.21, 0.4, -0.9]];
        let curvature = array![[3e6, 0.7, 0.2], [0.7, 2.0, 0.05], [0.2, 0.05, 4e-3]];
        let beta = array![0.013, 1.7, -40.0];
        for beyond in [0.0, 5e-9, -5e-9] {
            // Along the first row, up to `beyond` of the second one's bound.
            let along = array![1.0, -0.37, 0.7];
            let end = &beta + &along;
            let bounds = array![rows.row(0).dot(&beta), rows.row(1).dot(&end) + beyond];
            let set = walls(rows.clone(), bounds);
            let rhs = curvature.dot(&along) - &rows.row(0) * 3.0;
            let sizes = curvature.diag().to_owned();
            let (model, step) = solve(&curvature, &rhs, &sizes, &beta, &set, 1e6);
            assert_eq!(model.pinned, vec![0]);
            let ends = slacks(&set.to_dense().expect("rows"), &(&beta + &step));
            assert!(ends[0].0.abs() <= ends[0].1, "{beyond:e}: {ends:?}");
            assert!(ends[1].0 >= -ends[1].1, "{beyond:e}: {ends:?}");
            assert_close(&step, along.as_slice().expect("contiguous"), 1e-7);
        }
    }

    /// The minimum lies 5e-9 inside a bound, held there by a penalty of `e¹⁹`, and the slope at the
    /// iterate points at the bound by less than it can matter. The bound is not taken for a wall.
    #[test]
    fn a_bound_near_a_strongly_penalized_minimum_does_not_pin() {
        let set = walls(array![[1.0, 0.0]], array![0.0]);
        let root = 19.0_f64.exp().sqrt();
        let (beta, sizes) = (array![5e-9, 0.3], Array1::ones(2));
        let penalty = PenaltyRows {
            root: array![[root, 0.0]],
            place: array![root * beta[0]],
        };
        let at = Expansion {
            curvature: &array![[1.0, 0.2], [0.2, 1.0]],
            slope: &array![-1e-10, 0.0],
            slope_band: &Array1::zeros(2),
            scale: sizes.view(),
            penalty: &penalty,
        };
        let model = FaceModel::new(at, &beta, Some(&set)).expect("model");
        assert!(model.pinned.is_empty());
        for radius in [1.0, 1e-12] {
            let step = model.step(&beta, Some(&set), radius).expect("step");
            assert!(model.reduction(&step) > 0.0, "{radius:e}: {step}");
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
        let length = model.length(&short);
        assert!(length <= 0.8 * (1.0 + 1e-12), "length {length}");
        assert!(model.reduction(&short) > 0.0);
    }

    /// #2714: a weak but resolved mode keeps its own curvature when the step also
    /// has to stop on a wall.
    #[test]
    fn meeting_a_wall_does_not_stiffen_a_weak_mode_2714() {
        let set = walls(array![[-1.0, 0.0]], array![-0.5]);
        for weak in [1e-6, 1e-12] {
            let (_, step) = solve(
                &array![[2.0, 0.0], [0.0, weak]],
                &array![4.0, weak],
                &Array1::ones(2),
                &Array1::zeros(2),
                &set,
                100.0,
            );
            assert_close(&step, &[0.5, 1.0], 1e-6);
        }
    }

    /// The free step moves only the stiff coefficient. The wall stops that one at a tenth of the
    /// way, and what it leaves of the coupling pushes the weak one far out of the region. The step
    /// goes to the boundary along it (gam#4592).
    #[test]
    fn a_weak_mode_that_a_wall_excites_reaches_the_radius_4592() {
        let set = walls(array![[-1.0, 0.0]], array![-0.1]);
        for (weak, coupling, radius) in
            [(1e-10, 1e-6, 10.0), (1e-10, 1e-6, 1e3), (1e-4, 5e-3, 2.0)]
        {
            let (model, step) = solve(
                &array![[1.0, coupling], [coupling, weak]],
                &array![1.0, coupling],
                &Array1::ones(2),
                &Array1::zeros(2),
                &set,
                radius,
            );
            let length = model.length(&step);
            assert!((step[0] - 0.1).abs() <= 1e-9, "{weak:e}: {step}");
            assert!(length <= radius * (1.0 + 1e-12), "{weak:e}: {step}");
            assert!(reaches_trust_boundary(length, radius), "{weak:e}: {step}");
        }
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

    /// Two walls, each 1e-6 away, close the direction of a strong negative curvature. The step ends
    /// on the one it is pulled to and goes all the way along it, as far as without that curvature
    /// (gam#2765). With one wall the model would fall without end on the other side.
    #[test]
    fn a_wall_before_a_negative_curvature_does_not_shorten_the_rest_2765() {
        let set = walls(
            array![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
            array![0.0, -2e-6, -0.25],
        );
        let hessian = array![[-1e6, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let beta = array![1e-6, 0.0, 0.0];
        for (rhs, expected) in [
            (array![-3.0, 1.0, 0.1], [-1e-6, 1.0, 0.1]),
            (array![-3.0, 1.0, 2.0], [-1e-6, 1.0, 0.25]),
        ] {
            let (_, step) = solve(&hessian, &rhs, &Array1::ones(3), &beta, &set, 3.0);
            assert_close(&step, &expected, 1e-9);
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

    /// The region measures a step by the curvature along each coefficient.
    #[test]
    fn the_region_weighs_each_coefficient_by_its_scale() {
        let (hessian, rhs) = (array![[2.0, 0.0], [0.0, 8.0]], array![1.0, 1.0]);
        let beta = Array1::zeros(2);
        let model =
            unpenalized(&hessian, &rhs, &array![1.0, 16.0], &beta, None).expect("model");
        let step = model.step(&beta, None, 0.2).expect("step");
        let length = (step[0] * step[0] + 16.0 * step[1] * step[1]).sqrt();
        assert!((length - 0.2).abs() < 1e-8 && (model.length(&step) - 0.2).abs() < 1e-8, "{step}");
    }

    /// A penalty of `1e7` leaves the step along its null space at the scale of the
    /// likelihood curvature there, of either sign (gam#979).
    #[test]
    fn an_oversmoothed_penalty_does_not_damp_its_null_space_979() {
        let penalty = PenaltyRows {
            root: Array2::from_elem((1, 3), 1.0e7_f64.sqrt()),
            place: Array1::zeros(1),
        };
        for curvature in [0.4, -0.4] {
            let across = array![1.0, -1.0, 0.0] / 2.0_f64.sqrt();
            let outer = across
                .view()
                .insert_axis(ndarray::Axis(1))
                .dot(&across.view().insert_axis(ndarray::Axis(0)));
            let likelihood = Array2::<f64>::eye(3) + &outer * (curvature - 1.0);
            let beta = Array1::zeros(3);
            let at = Expansion {
                curvature: &likelihood,
                slope: &(&across * 0.2),
                slope_band: &Array1::zeros(3),
                scale: likelihood.diag(),
                penalty: &penalty,
            };
            let model = FaceModel::new(at, &beta, None).expect("model");
            let step = model.step(&beta, None, 2.0).expect("step");
            let along = step.dot(&across);
            assert_close(&step, (&across * along).as_slice().expect("contiguous"), 1e-12);
            if curvature > 0.0 {
                assert!((along - 0.5).abs() < 1e-12, "{along}");
            } else {
                assert!((model.length(&step) - 2.0).abs() < 1e-8, "{step}");
            }
        }
    }

    /// A penalty `½e³⁷(vᵀβ)²`, with `v` along no axis. The step and the certificate at its end are
    /// as exact as without it. In the coefficients its rounding is as large as the curvatures.
    #[test]
    fn a_strong_penalty_rounds_only_along_its_own_direction() {
        let curvature = array![[2.0, 1.0, 0.0], [1.0, 3.0, 0.5], [0.0, 0.5, 1.0]];
        let inverse = array![[2.75, -1.0, 0.5], [-1.0, 2.0, -1.0], [0.5, -1.0, 5.0]] / 4.5;
        let slope = array![1.0, -2.0, 0.5];
        let strength = 37.0_f64.exp();
        let v = array![2.0, -1.0, 2.0] / 3.0;
        let penalty = PenaltyRows {
            root: (&v * strength.sqrt()).insert_axis(ndarray::Axis(0)),
            place: Array1::zeros(1),
        };
        let free = inverse.dot(&slope);
        let held = inverse.dot(&v);
        let exact = &free - &(&held * (v.dot(&free) / (v.dot(&held) + 1.0 / strength)));
        let at = |beta: &Array1<f64>| {
            let slope = &slope - &curvature.dot(beta);
            let at = Expansion {
                curvature: &curvature,
                slope: &slope,
                slope_band: &Array1::zeros(3),
                scale: curvature.diag(),
                penalty: &penalty,
            };
            FaceModel::new(at, beta, None).expect("model")
        };
        let start = Array1::zeros(3);
        let model = at(&start);
        let step = model.step(&start, None, 100.0).expect("step");
        assert_close(&step, exact.as_slice().expect("contiguous"), 1e-13);
        assert_eq!(model.spectrum.weakly_identified_decrement(), 0.0, "a weak mode");

        let largest = |values: Array1<f64>| values.iter().fold(0.0_f64, |max, v| max.max(v.abs()));
        let end = at(&step);
        assert!(end.spectrum.newton_decrement() < 1e-12);
        assert!(end.spectrum.decrement_rounding_bands().identified < 1e-12);
        assert!(largest(end.resolved_along_the_face()) < 1e-12);
        // Beside the mode, along a direction the penalty leaves free.
        let beside = at(&(&step + &(array![1.0, 2.0, 0.0] * 1e-6)));
        assert!(largest(beside.resolved_along_the_face()) > 1e-7);
    }

    /// At a mode on a wall the gradient is the wall's multiplier, also beside a penalty whose
    /// rounding along the wall is as large. Nothing is left of it on the face.
    #[test]
    fn a_wall_beside_a_strong_penalty_leaves_no_residual() {
        let curvature = array![[2.0, 1.0, 0.0], [1.0, 3.0, 0.5], [0.0, 0.5, 1.0]];
        let set = walls(array![[1.0, 0.0, 0.0]], array![0.0]);
        let penalty = PenaltyRows {
            root: array![[2.0, -1.0, 2.0]] * (37.0_f64.exp().sqrt() / 3.0),
            place: Array1::zeros(1),
        };
        // On the wall, and in the penalty's kernel up to its rounding. The slope is the wall's
        // multiplier and `along` that kernel.
        let beta = array![0.0, 0.6, 0.3];
        let at = |along: f64| {
            let at = Expansion {
                curvature: &curvature,
                slope: &array![-3.0, 2.0 * along, along],
                slope_band: &Array1::zeros(3),
                scale: curvature.diag(),
                penalty: &penalty,
            };
            FaceModel::new(at, &beta, Some(&set)).expect("model")
        };
        let largest = |values: Array1<f64>| values.iter().fold(0.0_f64, |max, v| max.max(v.abs()));
        let model = at(0.0);
        assert_eq!(model.pinned, vec![0]);
        assert!(largest(model.downhill()) > 2.0, "the multiplier");
        assert!(largest(model.resolved_along_the_face()) < 1e-12);
        assert!(model.spectrum.newton_decrement() < 1e-12);
        assert!(largest(at(1e-6).resolved_along_the_face()) > 1e-7);
    }

    /// What a model leaves of `−∇F` on its face lacks exactly the nonnegative multipliers of the
    /// rows tight at `β`. A slack row (#3513), a multiplier of the wrong sign (#979) and a free
    /// coordinate keep their slope.
    #[test]
    fn the_face_lacks_only_the_multipliers_of_tight_rows() {
        let bound = || walls(array![[1.0, 0.0]], array![0.0]);
        let sum = || walls(array![[1.0, 1.0]], array![1.0]);
        let both = walls(Array2::eye(2), Array1::zeros(2));
        let mut repeated = Array2::<f64>::zeros((4096, 2));
        repeated.column_mut(0).fill(1.0);
        let repeated = walls(repeated, Array1::zeros(4096));
        for (set, beta, gradient, expected) in [
            (bound(), array![0.0, 2.0], array![0.5, -0.1], [0.0, -0.1]),
            (bound(), array![0.0, 2.0], array![-0.2, 0.0], [-0.2, 0.0]),
            (bound(), array![1.5, 2.0], array![0.4, 0.0], [0.4, 0.0]),
            (bound(), array![0.004, 2.0], array![2.0, 0.0], [2.0, 0.0]),
            (both, array![0.0, 0.0], array![626.0, -5.0], [0.0, -5.0]),
            (repeated, array![0.0, 0.0], array![2.0, -3.0], [0.0, -3.0]),
            (sum(), array![0.25, 0.75], array![3.0, 3.0], [0.0, 0.0]),
            (sum(), array![0.25, 0.75], array![-3.0, -3.0], [-3.0, -3.0]),
            (sum(), array![0.75, 0.75], array![3.0, 3.0], [3.0, 3.0]),
        ] {
            let ones = Array1::ones(2);
            let model = unpenalized(&Array2::eye(2), &-&gradient, &ones, &beta, Some(&set))
                .expect("model");
            assert_close(&-model.along_the_face(), &expected, 1e-10);
        }
    }

    /// `‖δ‖² = Σ s_jδ_j² + ‖Eδ‖²`, whatever basis the coordinates pick where `E` is zero.
    #[test]
    fn the_region_measures_by_the_sizes_and_the_penalty() {
        let curvature = array![[2.0, 1.0, 0.0], [1.0, 3.0, 0.5], [0.0, 0.5, 40.0]];
        let penalty = PenaltyRows {
            root: array![[3.0, -1.0, 2.0], [0.0, 0.2, 0.1]],
            place: Array1::zeros(2),
        };
        let beta = Array1::zeros(3);
        let at = Expansion {
            curvature: &curvature,
            slope: &beta,
            slope_band: &beta,
            scale: curvature.diag(),
            penalty: &penalty,
        };
        let model = FaceModel::new(at, &beta, None).expect("model");
        for step in [array![1.0, 0.0, 0.0], array![0.3, -2.0, 0.7], array![1.0, 1.0, -1.0]] {
            let pull = penalty.root.dot(&step);
            let square = (&curvature.diag() * &step).dot(&step) + pull.dot(&pull);
            assert!((model.length(&step) / square.sqrt() - 1.0).abs() < 1e-14, "{step}");
            let falls = -0.5 * (step.dot(&curvature.dot(&step)) + pull.dot(&pull));
            assert!((model.reduction(&step) / falls - 1.0).abs() < 1e-13, "{step}");
        }
    }

    /// Two columns of a design add up to the third, and a penalty curves another direction. The
    /// gauge is one of the model's flat directions, not one the region measures by its rounding.
    #[test]
    fn a_gauge_beside_a_strong_penalty_stays_flat() {
        let curvature = array![[6.0, 3.0, 9.0], [3.0, 3.0, 6.0], [9.0, 6.0, 15.0]];
        let slope = array![1.0, 2.0, 3.0];
        for strength in [1.0, 20.0_f64.exp(), 37.0_f64.exp()] {
            let penalty = PenaltyRows {
                root: array![[1.0, -1.0, 0.0]] * strength.sqrt(),
                place: Array1::zeros(1),
            };
            let at = Expansion {
                curvature: &curvature,
                slope: &slope,
                slope_band: &Array1::zeros(3),
                scale: curvature.diag(),
                penalty: &penalty,
            };
            let beta = Array1::zeros(3);
            let model = FaceModel::new(at, &beta, None).expect("model");
            let flat = model
                .spectrum
                .gamma
                .iter()
                .filter(|gamma| gamma.abs() <= model.spectrum.numerical_floor)
                .count();
            assert_eq!(flat, 1, "strength {strength:e}: {}", model.spectrum.gamma);
            let step = model.step(&beta, None, 1e6).expect("step");
            assert!(step.iter().all(|value| value.abs() < 2.0), "strength {strength:e}: {step}");
        }
    }

    #[test]
    fn a_model_of_the_wrong_size_is_refused() {
        let set = walls(array![[1.0, 0.0]], array![0.0]);
        let (rhs, beta) = (array![1.0], Array1::zeros(2));
        let refused = unpenalized(&Array2::eye(2), &rhs, &Array1::ones(2), &beta, Some(&set));
        assert!(refused.is_err());
    }
}
