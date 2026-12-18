//! The event rate's bound, as rows over the time and the location coefficients.
//!
//! Where the scale stands still in time a row's rate is `ĝ = ḣ − η̇_t`, linear in the coefficients.
//! The time block's own rows hold `ḣ` above the guard, and a location that moves in time can take
//! more than that away, from a censored row as well as from an event. The likelihood of a row can
//! only refuse such a trial. As rows, `ḣ − η̇_t ≥ guard` binds: in the step, in the covariance and
//! in the criterion.
//!
//! With `log t` on the location (#892) a link's warp multiplies the rate by a slope of at least
//! one, which leaves the rows as they are. A scale that varies in time, a warp beside a time
//! transform and a bent clock make the rate a product of coefficients. It has no such rows, and
//! the likelihood of the row refuses.

use super::*;
use crate::custom_family::{
    PsiDesignMap, resolve_custom_family_x_psi_map, resolve_custom_family_x_psi_psi_map,
};
use gam_problem::CustomFamilyError;

const RATE: &str = "the location's rate in the bound of the event rate";

impl SurvivalLocationScaleFamily {
    /// Whether the event rate reads a location that moves in time and is linear in the
    /// coefficients.
    pub(crate) fn event_rate_is_linear(&self) -> bool {
        self.x_threshold_deriv.is_some()
            && self.x_log_sigma_deriv.is_none()
            && self.time_wiggle_ncols == 0
            && (self.x_link_wiggle.is_none() || self.location_log_time.is_some())
    }

    /// The location's rate design, and the rows it gives a bound. A row without weight is never
    /// evaluated, and where the location stands still the time block's own bound is enough.
    fn moving_location(&self) -> Result<Option<(Arc<Array2<f64>>, Vec<usize>)>, String> {
        let linear = self.event_rate_is_linear();
        let Some(design) = self.x_threshold_deriv.as_ref().filter(|_| linear) else {
            return Ok(None);
        };
        let design = design.try_to_dense_arc(RATE)?;
        let moves = |row: usize| design.row(row).iter().any(|&value| value != 0.0);
        let rows: Vec<usize> =
            (0..self.n).filter(|&row| self.w[row] > 0.0 && moves(row)).collect();
        Ok(if rows.is_empty() { None } else { Some((design, rows)) })
    }

    /// `ḣ − η̇_t ≥ guard` over the coefficients of every block, `None` without such a row.
    pub(crate) fn event_rate_bounds(
        &self,
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<LinearInequalityConstraints>, String> {
        let Some((location, rows)) = self.moving_location()? else {
            return Ok(None);
        };
        // Both blocks stack their rate behind their two ends.
        let [time, threshold] = [Self::BLOCK_TIME, Self::BLOCK_THRESHOLD]
            .map(|block| specs[block].solver_offset().slice(s![2 * self.n..]));
        let mut bounds = &threshold - &time + self.derivative_guard;
        if let Some(log_time) = &self.location_log_time {
            bounds += &log_time.deriv_exit;
        }
        let mut design = minus_location(specs, &location, &rows);
        design
            .slice_mut(s![.., ..self.x_time_deriv.ncols()])
            .assign(&self.x_time_deriv.select(Axis(0), &rows));
        LinearInequalityConstraints::new(design, bounds.select(Axis(0), &rows)).map(Some)
    }

    /// The rate of these rows along the outer axis `psi`: a length scale moves the location's
    /// design, and a baseline's shape the offset of the time transform.
    pub(crate) fn event_rate_bounds_along(
        &self,
        specs: &[ParameterBlockSpec],
        layout: &CustomFamilyHyperLayout,
        psi: usize,
    ) -> Result<Option<LinearInequalityConstraints>, String> {
        let Some((location, rows)) = self.moving_location()? else {
            return Ok(None);
        };
        let n = self.n;
        if let Some((block, _, axis)) = layout.design_derivative(psi) {
            if block != Self::BLOCK_THRESHOLD {
                return Ok(None);
            }
            let p = location.ncols();
            let map = resolve_custom_family_x_psi_map(axis, 3 * n, p, 2 * n..3 * n, RATE);
            return moved_rows(specs, map, &rows).map(Some);
        }
        self.moved_by_the_baseline(specs, layout, &[psi], &rows)
    }

    /// The derivative of these rows along the baseline's shape axes `psis`, one or two: they move
    /// the offset of the time transform's rate. `None` where another axis is among them.
    fn moved_by_the_baseline(
        &self,
        specs: &[ParameterBlockSpec],
        layout: &CustomFamilyHyperLayout,
        psis: &[usize],
        rows: &[usize],
    ) -> Result<Option<LinearInequalityConstraints>, String> {
        let links = self.link_param_axis_count();
        let shapes = psis.iter().map(|&psi| layout.family_axis(psi)?.checked_sub(links));
        let (Some(shapes), Some(tangents)) =
            (shapes.collect::<Option<Vec<usize>>>(), &self.baseline_theta_tangents)
        else {
            return Ok(None);
        };
        let [_, _, rate] = tangents.along(&shapes)?;
        let still = Array2::zeros((rows.len(), joint_width(specs)));
        LinearInequalityConstraints::new(still, -rate.select(Axis(0), rows)).map(Some)
    }

    /// The second derivative of these rows along two design axes, or along two shapes of the
    /// baseline. An axis of either kind doesn't move what the other moves.
    pub(crate) fn event_rate_bounds_along_both(
        &self,
        specs: &[ParameterBlockSpec],
        layout: &CustomFamilyHyperLayout,
        [psi_i, psi_j]: [usize; 2],
    ) -> Result<Option<LinearInequalityConstraints>, String> {
        let Some((location, rows)) = self.moving_location()? else {
            return Ok(None);
        };
        let (Some((block_i, _, first)), Some((block_j, _, second))) =
            (layout.design_derivative(psi_i), layout.design_derivative(psi_j))
        else {
            return self.moved_by_the_baseline(specs, layout, &[psi_i, psi_j], &rows);
        };
        if [block_i, block_j] != [Self::BLOCK_THRESHOLD; 2] {
            return Ok(None);
        }
        let (n, p) = (self.n, location.ncols());
        let map =
            resolve_custom_family_x_psi_psi_map(first, second, 3 * n, p, 2 * n..3 * n, RATE);
        moved_rows(specs, map, &rows).map(Some)
    }
}

fn joint_width(specs: &[ParameterBlockSpec]) -> usize {
    specs.iter().map(|spec| spec.design.ncols()).sum()
}

/// `−location` on `rows`, in the location's columns among those of every block.
fn minus_location(
    specs: &[ParameterBlockSpec],
    location: &Array2<f64>,
    rows: &[usize],
) -> Array2<f64> {
    let start = specs[SurvivalLocationScaleFamily::BLOCK_TIME].design.ncols();
    let mut design = Array2::zeros((rows.len(), joint_width(specs)));
    let mut block = design.slice_mut(s![.., start..start + location.ncols()]);
    for (mut to, &row) in block.rows_mut().into_iter().zip(rows) {
        to -= &location.row(row);
    }
    design
}

/// The rows where `map` moves the location's rate and no bound moves.
fn moved_rows(
    specs: &[ParameterBlockSpec],
    map: Result<PsiDesignMap, CustomFamilyError>,
    rows: &[usize],
) -> Result<LinearInequalityConstraints, String> {
    let location = map
        .and_then(|map| map.row_chunk(0..map.nrows()))
        .map_err(|error| error.to_string())?;
    let still = Array1::zeros(rows.len());
    LinearInequalityConstraints::new(minus_location(specs, &location, rows), still)
}
