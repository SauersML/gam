//! The law by which a saved survival, cumulative-hazard, hazard or standard-error curve is read
//! between and beyond its grid times. Frontends name the kind of curve; they supply no
//! extrapolation constants.

use ndarray::{Array2, ArrayView1, ArrayView2};
use rayon::prelude::*;

fn validate_dense_surface_shape(n_rows: usize, n_columns: usize) -> Result<(), String> {
    let cells = n_rows.checked_mul(n_columns).ok_or_else(|| {
        format!("survival surface shape {n_rows}x{n_columns} overflows the addressable cell count")
    })?;
    let bytes = cells
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or_else(|| {
            format!("survival surface shape {n_rows}x{n_columns} overflows its byte count")
        })?;
    let cap = gam_runtime::resource::MemoryGovernor::global().single_materialization_cap_bytes();
    if bytes > cap {
        return Err(format!(
            "dense survival surface {n_rows}x{n_columns} requires {bytes} bytes, exceeding the current single-materialization cap of {cap} bytes; ask for fewer rows or times at once"
        ));
    }
    Ok(())
}

/// Semantic kind of a saved survival surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurvivalSurfaceKind {
    Survival,
    CumulativeHazard,
    Hazard,
    StandardError,
}

impl SurvivalSurfaceKind {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "survival" => Ok(Self::Survival),
            "cumulative_hazard" => Ok(Self::CumulativeHazard),
            "hazard" => Ok(Self::Hazard),
            "survival_se" => Ok(Self::StandardError),
            other => Err(format!("unknown survival surface kind '{other}'")),
        }
    }

    pub const fn policy(self) -> SurvivalSurfacePolicy {
        match self {
            Self::Survival => SurvivalSurfacePolicy {
                origin: SurvivalSurfaceOrigin::Exact(1.0),
                right_value: None,
                positive_infinity_value: Some(0.0),
                lower_bound: Some(0.0),
                upper_bound: Some(1.0),
            },
            Self::CumulativeHazard => SurvivalSurfacePolicy {
                origin: SurvivalSurfaceOrigin::Exact(0.0),
                right_value: None,
                positive_infinity_value: Some(f64::INFINITY),
                lower_bound: Some(0.0),
                upper_bound: None,
            },
            Self::Hazard => SurvivalSurfacePolicy {
                // Saved survival surfaces are flat after their last knot.  The
                // derivative of that continuation is zero, so an explicitly
                // stored hazard and one derived from the cumulative-hazard
                // knots must share the same boundary law.
                origin: SurvivalSurfaceOrigin::Unknown,
                right_value: Some(0.0),
                positive_infinity_value: Some(0.0),
                lower_bound: Some(0.0),
                upper_bound: None,
            },
            Self::StandardError => SurvivalSurfacePolicy {
                // `S(0) = 1` carries no uncertainty.
                origin: SurvivalSurfaceOrigin::Exact(0.0),
                right_value: None,
                positive_infinity_value: None,
                lower_bound: Some(0.0),
                upper_bound: None,
            },
        }
    }
}

/// What a surface kind is at the time origin, where every subject is at risk.
///
/// It decides the interval `(0, t₁)` before the first saved knot, which exists
/// whenever a prediction grid does not start at zero, and every time `t ≤ 0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SurvivalSurfaceOrigin {
    /// The value at `t ≤ 0` is known exactly, so it is a knot of the curve: the
    /// interval before the first saved knot is interpolated from it.
    Exact(f64),
    /// The value at the origin is not known. The first saved knot continues
    /// down to it, and the value is zero for `t ≤ 0`.
    Unknown,
}

/// Boundary and codomain law attached to a [`SurvivalSurfaceKind`].
///
/// A missing right value means flat endpoint continuation.  Positive
/// infinity is separate from finite right extrapolation: saved surfaces carry
/// no identified finite-time tail beyond their final knot, while survival and
/// cumulative hazard still have the mathematical limits 0 and +∞ at `t=+∞`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurvivalSurfacePolicy {
    pub origin: SurvivalSurfaceOrigin,
    pub right_value: Option<f64>,
    pub positive_infinity_value: Option<f64>,
    pub lower_bound: Option<f64>,
    pub upper_bound: Option<f64>,
}

impl SurvivalSurfacePolicy {
    #[inline]
    fn clamp(self, mut value: f64) -> f64 {
        if let Some(lower) = self.lower_bound
            && value < lower
        {
            value = lower;
        }
        if let Some(upper) = self.upper_bound
            && value > upper
        {
            value = upper;
        }
        value
    }
}

/// Borrowed, validated survival surface.
pub struct SurvivalSurface<'a> {
    kind: SurvivalSurfaceKind,
    grid: ArrayView1<'a, f64>,
    values: ArrayView2<'a, f64>,
    order: Vec<usize>,
}

impl<'a> SurvivalSurface<'a> {
    pub fn new(
        kind: SurvivalSurfaceKind,
        grid: ArrayView1<'a, f64>,
        values: ArrayView2<'a, f64>,
    ) -> Result<Self, String> {
        let (n_rows, n_knots) = values.dim();
        if n_knots == 0 || grid.len() != n_knots {
            return Err(format!(
                "survival surface requires a non-empty grid matching its columns; grid={}, surface={n_rows}x{n_knots}",
                grid.len()
            ));
        }
        for (index, &time) in grid.iter().enumerate() {
            if !time.is_finite() {
                return Err(format!(
                    "survival surface grid[{index}] must be finite, got {time}"
                ));
            }
        }
        let mut order: Vec<usize> = (0..grid.len()).collect();
        order.sort_by(|&left, &right| grid[left].total_cmp(&grid[right]));
        for pair in order.windows(2) {
            if grid[pair[1]] <= grid[pair[0]] {
                return Err(format!(
                    "survival surface grid values must be unique; grid[{}]={} duplicates grid[{}]={}",
                    pair[1], grid[pair[1]], pair[0], grid[pair[0]]
                ));
            }
        }
        Ok(Self {
            kind,
            grid,
            values,
            order,
        })
    }

    pub fn nrows(&self) -> usize {
        self.values.nrows()
    }

    /// Evaluate one row at one time under the kind's authoritative policy.
    pub fn value_at(&self, row: usize, query: f64) -> Result<f64, String> {
        if row >= self.values.nrows() {
            return Err(format!(
                "survival surface row {row} is out of bounds for {} rows",
                self.values.nrows()
            ));
        }
        if query.is_nan() {
            return Ok(f64::NAN);
        }
        let policy = self.kind.policy();
        let last = self.grid.len() - 1;
        let first_column = self.order[0];
        let last_column = self.order[last];
        let value = if query == f64::INFINITY {
            policy
                .positive_infinity_value
                .unwrap_or(self.values[[row, last_column]])
        } else if query < self.grid[first_column] {
            let first_value = self.values[[row, first_column]];
            match policy.origin {
                SurvivalSurfaceOrigin::Exact(origin) if query > 0.0 => {
                    origin + query * (first_value - origin) / self.grid[first_column]
                }
                SurvivalSurfaceOrigin::Exact(origin) => origin,
                SurvivalSurfaceOrigin::Unknown if query > 0.0 => first_value,
                SurvivalSurfaceOrigin::Unknown => 0.0,
            }
        } else if query == self.grid[first_column] {
            self.values[[row, first_column]]
        } else if query > self.grid[last_column] {
            policy
                .right_value
                .unwrap_or(self.values[[row, last_column]])
        } else if query == self.grid[last_column] {
            self.values[[row, last_column]]
        } else {
            let upper = self
                .order
                .partition_point(|&column| self.grid[column] <= query);
            let lower = upper - 1;
            let lower_column = self.order[lower];
            let upper_column = self.order[upper];
            let x0 = self.grid[lower_column];
            let x1 = self.grid[upper_column];
            let y0 = self.values[[row, lower_column]];
            let y1 = self.values[[row, upper_column]];
            y0 + (query - x0) * (y1 - y0) / (x1 - x0)
        };
        Ok(policy.clamp(value))
    }

    /// Evaluate all rows on a shared query grid.
    pub fn interpolate(&self, query: ArrayView1<'_, f64>) -> Result<Array2<f64>, String> {
        let n_rows = self.values.nrows();
        let n_query = query.len();
        validate_dense_surface_shape(n_rows, n_query)?;
        let query_values = query.to_vec();
        let rows: Result<Vec<Vec<f64>>, String> = (0..n_rows)
            .into_par_iter()
            .map(|row| {
                query_values
                    .iter()
                    .map(|&time| self.value_at(row, time))
                    .collect()
            })
            .collect();
        Array2::from_shape_vec((n_rows, n_query), rows?.into_iter().flatten().collect())
            .map_err(|error| format!("failed to assemble survival surface: {error}"))
    }

    /// Pointwise hazard of a stored piecewise-linear cumulative-hazard
    /// surface.
    ///
    /// The result is the slope of the knot interval containing each query.
    /// It therefore depends only on the stored curve, never on which other
    /// query times share the call.  `H(0) = 0` is a knot of that curve, so a
    /// query before a positive first saved knot reads the slope from the origin.
    /// Before the origin and after the last knot the stored cumulative hazard is
    /// flat, so the hazard is zero.  The saved grid may
    /// be in any order; [`Self::new`] has already established the authoritative
    /// sorted column order used here and by [`Self::value_at`].
    pub fn cumulative_hazard_slopes(
        &self,
        query: ArrayView1<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        if self.kind != SurvivalSurfaceKind::CumulativeHazard {
            return Err(
                "cumulative_hazard_slopes requires a cumulative-hazard surface".to_string(),
            );
        }
        let n_rows = self.values.nrows();
        validate_dense_surface_shape(n_rows, query.len())?;
        let first = self.order[0];
        let last = self.order[self.order.len() - 1];
        let mut output = Array2::<f64>::zeros((n_rows, query.len()));
        for (query_index, &time) in query.iter().enumerate() {
            if time.is_nan() {
                return Err(format!(
                    "cumulative-hazard slope query time at index {query_index} is NaN"
                ));
            }
            if !(time > self.grid[first].min(0.0) && time <= self.grid[last]) {
                continue;
            }
            if time <= self.grid[first] {
                for row in 0..n_rows {
                    let first_value = self.values[[row, first]];
                    if first_value < 0.0 {
                        return Err(format!(
                            "cumulative hazard must be non-negative; row {row} is {first_value} at \
                             its first knot"
                        ));
                    }
                    output[[row, query_index]] = first_value / self.grid[first];
                }
                continue;
            }
            let upper_order = self
                .order
                .partition_point(|&column| self.grid[column] < time);
            let lower_column = self.order[upper_order - 1];
            let upper_column = self.order[upper_order];
            let width = self.grid[upper_column] - self.grid[lower_column];
            for row in 0..n_rows {
                let increment = self.values[[row, upper_column]] - self.values[[row, lower_column]];
                if increment < 0.0 {
                    return Err(format!(
                        "cumulative hazard must be non-decreasing in time; row {row} drops by {} between sorted knots {} and {}",
                        -increment,
                        upper_order - 1,
                        upper_order,
                    ));
                }
                output[[row, query_index]] = increment / width;
            }
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn survival_and_cumulative_hazard_share_consistent_boundaries() {
        let grid = array![1.0, 2.0];
        let survival_values = array![[0.8_f64, 0.5]];
        let cumulative_values = survival_values.mapv(|value| -value.ln());
        let survival = SurvivalSurface::new(
            SurvivalSurfaceKind::Survival,
            grid.view(),
            survival_values.view(),
        )
        .unwrap();
        let cumulative = SurvivalSurface::new(
            SurvivalSurfaceKind::CumulativeHazard,
            grid.view(),
            cumulative_values.view(),
        )
        .unwrap();
        for time in [-1.0, 1.0, 3.0] {
            let s = survival.value_at(0, time).unwrap();
            let h = cumulative.value_at(0, time).unwrap();
            assert!((s - (-h).exp()).abs() < 1e-15);
        }
        assert_eq!(survival.value_at(0, f64::INFINITY).unwrap(), 0.0);
        assert_eq!(
            cumulative.value_at(0, f64::INFINITY).unwrap(),
            f64::INFINITY
        );
    }

    #[test]
    fn unsorted_saved_grid_uses_the_same_typed_interpolant() {
        let grid = array![2.0, 0.0, 1.0];
        let values = array![[2.0, 0.0, 1.0]];
        let surface =
            SurvivalSurface::new(SurvivalSurfaceKind::Hazard, grid.view(), values.view()).unwrap();
        assert_eq!(surface.value_at(0, 0.5).unwrap(), 0.5);
        assert_eq!(surface.value_at(0, 1.5).unwrap(), 1.5);
    }

    /// A grid that starts after zero leaves `(0, t₁)` without a saved knot. The
    /// curve there runs from the origin, where `S = 1`, `H = 0` and the standard
    /// error is zero: it does not stay at the origin's value and jump at `t₁`.
    #[test]
    fn a_grid_that_starts_after_zero_is_interpolated_from_the_origin() {
        let grid = array![4.0, 8.0];
        let at = |kind, values: [f64; 2], query: f64| {
            let values = array![values];
            SurvivalSurface::new(kind, grid.view(), values.view())
                .unwrap()
                .value_at(0, query)
                .unwrap()
        };
        assert_eq!(at(SurvivalSurfaceKind::Survival, [0.5, 0.25], 2.0), 0.75);
        assert_eq!(at(SurvivalSurfaceKind::CumulativeHazard, [2.0, 3.0], 1.0), 0.5);
        assert_eq!(at(SurvivalSurfaceKind::StandardError, [0.25, 0.5], 2.0), 0.125);
        assert_eq!(at(SurvivalSurfaceKind::Hazard, [0.5, 0.25], 2.0), 0.5);
        for (kind, origin) in [
            (SurvivalSurfaceKind::Survival, 1.0),
            (SurvivalSurfaceKind::CumulativeHazard, 0.0),
            (SurvivalSurfaceKind::StandardError, 0.0),
            (SurvivalSurfaceKind::Hazard, 0.0),
        ] {
            for query in [-1.0, 0.0] {
                assert_eq!(at(kind, [0.5, 0.75], query), origin, "{kind:?} at {query}");
            }
        }
        let values = array![[2.0, 3.0]];
        let slopes =
            SurvivalSurface::new(SurvivalSurfaceKind::CumulativeHazard, grid.view(), values.view())
                .unwrap()
                .cumulative_hazard_slopes(array![0.0, 1.0, 4.0, 5.0, 9.0].view())
                .unwrap();
        assert_eq!(slopes.row(0).to_vec(), vec![0.0, 0.5, 0.5, 0.25, 0.0]);
    }

    #[test]
    fn stored_and_derived_hazards_share_zero_extrapolation() {
        let grid = array![2.0, 1.0];
        let cumulative_values = array![[3.0, 1.0]];
        let hazard_values = array![[2.0, 2.0]];
        let cumulative = SurvivalSurface::new(
            SurvivalSurfaceKind::CumulativeHazard,
            grid.view(),
            cumulative_values.view(),
        )
        .unwrap();
        let stored = SurvivalSurface::new(
            SurvivalSurfaceKind::Hazard,
            grid.view(),
            hazard_values.view(),
        )
        .unwrap();
        let query = array![-1.0, 1.5, 3.0, f64::INFINITY];
        let derived = cumulative.cumulative_hazard_slopes(query.view()).unwrap();
        assert_eq!(derived.row(0).to_vec(), vec![0.0, 2.0, 0.0, 0.0]);
        for &time in &[-1.0, 3.0, f64::INFINITY] {
            assert_eq!(stored.value_at(0, time).unwrap(), 0.0);
        }
    }

    #[test]
    fn dense_shape_overflow_is_rejected_before_allocation() {
        let error = validate_dense_surface_shape(usize::MAX, 2).unwrap_err();
        assert!(error.contains("overflows"), "unexpected error: {error}");
    }
}
