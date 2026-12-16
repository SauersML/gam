//! Where the one-dimensional basis helpers put their knots and centers.
//!
//! An omitted size takes the formula's default for the same kind on the same
//! data: the open B-spline internal-knot count, the cyclic basis dimension, or
//! the 1-D Duchon center count.

use super::*;
use crate::term_builder::{
    default_duchon_center_count, provisioned_cyclic_basis_dim,
    provisioned_internal_knots_for_column, univariate_spline_basis_dim,
};

/// Where a basis's knots or centers come from.
#[derive(Clone, Debug)]
pub enum PositionBasisLocations {
    /// The formula front door's default basis size for the kind on `t`.
    Default,
    /// A basis size: the internal knots of a B-spline, open or cyclic
    /// (`K + degree + 1` functions), or the centers of a Duchon basis.
    Count(usize),
    /// An explicit knot vector, cyclic grid or center vector, used as given.
    Given(Array1<f64>),
}

/// The one-dimensional bases whose locations this module places.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PositionBasisKind {
    BSpline,
    /// The Duchon spline. The 1-D thin-plate spline is its `m = 2` member, the
    /// cubic smoothing spline.
    Duchon,
}

impl PositionBasisKind {
    pub fn parse(basis_kind: &str) -> Result<Self, String> {
        match basis_kind {
            "bspline" => Ok(Self::BSpline),
            "duchon" => Ok(Self::Duchon),
            _ => Err(format!(
                "basis_kind must be 'bspline' or 'duchon'; got {basis_kind:?}"
            )),
        }
    }
}

fn finite_nonempty(name: &str, values: ArrayView1<'_, f64>) -> Result<(), String> {
    if values.is_empty() {
        return Err(format!("{name} cannot be empty"));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(format!("{name} must contain only finite values"));
    }
    Ok(())
}

/// The knots (or cyclic grid) of a B-spline basis on `t`, with the degree they
/// were built for.
///
/// - An explicit knot vector or cyclic grid is used as given.
/// - An integer `K` is the internal-knot count, open or cyclic: `K + degree + 1`
///   basis functions, the dimension `s(x)` gives the same `K`.
/// - The default is the formula's provisioned one:
///   [`provisioned_internal_knots_for_column`] internal knots for an open
///   basis, [`provisioned_cyclic_basis_dim`] functions for a cyclic one.
/// - Open knots are placed at quantiles by [`auto_knot_vector_1d_quantile`],
///   which may lower the degree for a short `t` (#340).
/// - A cyclic grid is uniform over `[min t, max t]`, one cyclic control per
///   interval.
fn bspline_locations(
    t: ArrayView1<'_, f64>,
    request: PositionBasisLocations,
    degree: usize,
    periodic: bool,
) -> Result<ResolvedBasisLocations, String> {
    if !periodic {
        let internal_knots = match request {
            PositionBasisLocations::Given(knots) => {
                return Ok(ResolvedBasisLocations {
                    locations: knots,
                    order: degree,
                    shrunk: false,
                });
            }
            PositionBasisLocations::Count(count) => count,
            PositionBasisLocations::Default => provisioned_internal_knots_for_column(t),
        };
        let auto = auto_knot_vector_1d_quantile(t, internal_knots, degree)
            .map_err(|err| err.to_string())?;
        return Ok(ResolvedBasisLocations {
            locations: auto.knots,
            order: auto.degree,
            shrunk: auto.shrunk,
        });
    }
    let num_basis = match request {
        PositionBasisLocations::Given(grid) => {
            return Ok(ResolvedBasisLocations {
                locations: grid,
                order: degree,
                shrunk: false,
            });
        }
        PositionBasisLocations::Count(count) => count + degree + 1,
        PositionBasisLocations::Default => provisioned_cyclic_basis_dim(t, degree),
    };
    let low = t.iter().copied().fold(f64::INFINITY, f64::min);
    let high = t.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if high <= low {
        return Err(format!(
            "periodic auto-knots need a positive range of t, got [{low}, {high}]"
        ));
    }
    Ok(ResolvedBasisLocations {
        locations: cyclic_uniform_grid(low, high, num_basis),
        order: degree,
        shrunk: false,
    })
}

/// The `num_basis + 1`-point uniform cyclic grid over `[origin, end]`, one
/// cyclic control per interval: `i · step + origin`, closing exactly on `end`,
/// the evaluation order a uniform `linspace(origin, end, num_basis + 1)` uses.
///
/// This is the one owner of that grid (#3179 item 6). It is the array form of
/// a cyclic domain `(origin, end, num_basis)`: the periodic B-spline front
/// doors take their domain as a grid and read it back as those three numbers,
/// so the grid must close on `end` exactly or the period they recover is short
/// and the knot lattice they build is not the one that was asked for.
/// `Array1::linspace(origin, end, num_basis + 1)` does NOT close on `end`: it
/// evaluates `origin + i · step` at every index, including the last, and that
/// product is one unit in the last place below `end` whenever the rounding of
/// `step` does not cancel — 8 of the 199 counts `2 ≤ num_basis ≤ 200` on the
/// unit domain, the first at `num_basis = 49`. The last point is therefore
/// taken from `end` itself, and only the interior points are stepped.
pub fn cyclic_uniform_grid(origin: f64, end: f64, num_basis: usize) -> Array1<f64> {
    let step = (end - origin) / num_basis as f64;
    Array1::from_iter((0..=num_basis).map(|i| {
        if i == num_basis {
            end
        } else {
            i as f64 * step + origin
        }
    }))
}

/// The knots or centers a 1-D basis-evaluation helper (`bspline_basis`,
/// `bspline_basis_derivative`, `duchon_basis` and their tensor front ends)
/// builds on `t`, with the order they were built for.
#[derive(Clone, Debug)]
pub struct ResolvedBasisLocations {
    pub locations: Array1<f64>,
    /// The B-spline degree or Duchon order the locations were built for. An
    /// auto-placed open knot vector lowers the requested degree when `t` is
    /// too short for it (#340).
    pub order: usize,
    /// Whether that auto-placement lowered the requested degree or knot count.
    pub shrunk: bool,
}

/// Resolve a basis-evaluation helper's knots or centers on `t`.
///
/// An omitted size takes the formula front door's default for the same kind
/// on the same data, so `bspline_basis(x)` has the columns of the pilot basis
/// `s(x)` starts from (a formula fit may refine that pilot from its own
/// adequacy evidence; a bare basis has no fit to refine from) and
/// `duchon_basis(x)` the centers of `duchon(x)`:
///
/// - Open B-spline: an explicit knot vector is used as given; otherwise the
///   internal-knot count (the request's, or
///   `provisioned_internal_knots_for_column`) is placed at quantiles by
///   [`auto_knot_vector_1d_quantile`].
/// - Cyclic B-spline: an explicit grid is used as given; otherwise the uniform
///   grid over `[min t, max t]` with one cyclic control per interval. An
///   integer `K` names the same dimension it does for an open basis,
///   `K + degree + 1` controls; the default is the formula's cyclic basis
///   dimension `provisioned_cyclic_basis_dim`.
/// - Duchon: an explicit center vector is used as given; otherwise the center
///   count (the request's, at least 2, or the formula's 1-D Duchon default) is
///   placed by equal mass.
pub fn resolve_basis_locations_1d(
    t: ArrayView1<'_, f64>,
    kind: PositionBasisKind,
    request: PositionBasisLocations,
    order: usize,
    periodic: bool,
) -> Result<ResolvedBasisLocations, String> {
    finite_nonempty("t", t)?;
    if let PositionBasisLocations::Given(given) = request {
        finite_nonempty("knots_or_centers", given.view())?;
        return Ok(ResolvedBasisLocations {
            locations: given,
            order,
            shrunk: false,
        });
    }
    match kind {
        PositionBasisKind::Duchon => Ok(ResolvedBasisLocations {
            locations: duchon_centers(t, request)?,
            order,
            shrunk: false,
        }),
        PositionBasisKind::BSpline => bspline_locations(t, request, order, periodic),
    }
}

/// The centers of a one-dimensional Duchon basis.
fn duchon_centers(
    t: ArrayView1<'_, f64>,
    request: PositionBasisLocations,
) -> Result<Array1<f64>, String> {
    let count = match request {
        PositionBasisLocations::Given(centers) => return Ok(centers),
        PositionBasisLocations::Count(count) => {
            if count < 2 {
                return Err(format!(
                    "knots_or_centers: integer count must be >= 2, got {count}"
                ));
            }
            count
        }
        PositionBasisLocations::Default => default_univariate_duchon_center_count(t),
    };
    auto_centers_1d_equal_mass(t, count).map_err(|err| err.to_string())
}

/// The center count the formula front door gives `duchon(x)` on the column `t`
/// with the cubic default null space: its default Duchon count, floored at the
/// basis dimension of the default open `s(x)` on the same data (#1867).
fn default_univariate_duchon_center_count(t: ArrayView1<'_, f64>) -> usize {
    let n = t.len();
    let (nullspace_order, _) = duchon_cubic_default(1);
    let polynomial_cols =
        duchon_nullspace_dimension(1, duchon_p_from_nullspace_order(nullspace_order) - 1);
    default_duchon_center_count(
        n,
        1,
        polynomial_cols,
        univariate_spline_basis_dim(t),
    )
}

/// Check a Duchon basis's period against its centers.
///
/// The period is the domain wrap, not the center span: centers on a half-open
/// grid `[start, start + period)` span only `period - one spacing`, so the only
/// constraint is that every center fits inside one period (gam#580).
pub fn validate_duchon_period(
    centers: ArrayView1<'_, f64>,
    periodic: bool,
    period: Option<f64>,
) -> Result<(), String> {
    if !periodic {
        return match period {
            Some(_) => Err("duchon period is only valid when periodic=true".to_string()),
            None => Ok(()),
        };
    }
    let left = centers.iter().copied().fold(f64::INFINITY, f64::min);
    let right = centers.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !left.is_finite() || !right.is_finite() || left >= right {
        return Err("duchon periodic support must have increasing finite endpoints".to_string());
    }
    let span = right - left;
    match period {
        Some(period) if !(period.is_finite() && period > 0.0) => Err(format!(
            "duchon period must be finite and positive; got {period}"
        )),
        Some(period) if period < span - 1.0e-10 * span.max(1.0) => Err(format!(
            "duchon explicit period ({period}) is smaller than the center span ({span}); every \
             center must lie within a single period"
        )),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::term_builder::DEFAULT_BSPLINE_DEGREE;

    fn positions() -> Array1<f64> {
        Array1::from_iter((0..40).map(|i| 0.5 + 0.45 * (i as f64 * 1.7).sin()))
    }

    /// #3179 item 6: the cyclic domain grid is a closed period. A periodic
    /// front door hands its domain on as this grid and reads it back as
    /// `(first, last, len - 1)`, so a last point below `end` shortens the
    /// period and moves the knot lattice. `linspace`'s `origin + i · step` at
    /// `i = num_basis` does exactly that for some counts; this grid does not,
    /// at any count and on either an exact or an inexact step.
    #[test]
    fn the_cyclic_domain_grid_closes_on_its_end_at_every_count_3179() {
        let mut linspace_missed = 0usize;
        for &(origin, end) in &[(0.0, 1.0), (-2.5, 4.25), (10.0, 10.75)] {
            for num_basis in 2..=200usize {
                let grid = cyclic_uniform_grid(origin, end, num_basis);
                assert_eq!(grid.len(), num_basis + 1, "one control per interval");
                assert_eq!(grid[0], origin, "the grid opens on its origin");
                assert_eq!(
                    grid[num_basis], end,
                    "the grid must close on {end} at num_basis={num_basis}"
                );
                for j in 1..=num_basis {
                    assert!(
                        grid[j] > grid[j - 1],
                        "the grid is strictly increasing at {j} (num_basis={num_basis})"
                    );
                }
                let step = (end - origin) / num_basis as f64;
                if origin + step * num_basis as f64 != end {
                    linspace_missed += 1;
                }
            }
        }
        // Positive control: the stepped-through-the-end form this grid
        // replaces really does miss the endpoint, so the assertions above are
        // not vacuous.
        assert!(
            linspace_missed > 0,
            "the `origin + i * step` form must miss `end` for at least one \
             count, or this test proves nothing"
        );
    }

    /// PKG-10: an omitted helper size takes the formula default, so
    /// `bspline_basis(x)` has the dimension of `s(x)` rather than a
    /// binding-side `K = 10`.
    #[test]
    fn helper_locations_take_the_formula_defaults() {
        let t = positions();
        let open = resolve_basis_locations_1d(
            t.view(),
            PositionBasisKind::BSpline,
            PositionBasisLocations::Default,
            DEFAULT_BSPLINE_DEGREE,
            false,
        )
        .expect("default open knots");
        assert_eq!(open.order, DEFAULT_BSPLINE_DEGREE);
        assert_eq!(
            open.locations.len() - open.order - 1,
            univariate_spline_basis_dim(t.view())
        );

        let cyclic = resolve_basis_locations_1d(
            t.view(),
            PositionBasisKind::BSpline,
            PositionBasisLocations::Default,
            DEFAULT_BSPLINE_DEGREE,
            true,
        )
        .expect("default cyclic grid");
        let num_basis = provisioned_cyclic_basis_dim(t.view(), DEFAULT_BSPLINE_DEGREE);
        assert_eq!(cyclic.locations.len(), num_basis + 1);
        let low = t.iter().copied().fold(f64::INFINITY, f64::min);
        let high = t.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert_eq!(cyclic.locations[0], low);
        assert_eq!(cyclic.locations[num_basis], high);

        let counted = resolve_basis_locations_1d(
            t.view(),
            PositionBasisKind::BSpline,
            PositionBasisLocations::Count(5),
            DEFAULT_BSPLINE_DEGREE,
            true,
        )
        .expect("counted cyclic grid");
        assert_eq!(counted.locations.len(), 5 + DEFAULT_BSPLINE_DEGREE + 2);

        let duchon = resolve_basis_locations_1d(
            t.view(),
            PositionBasisKind::Duchon,
            PositionBasisLocations::Default,
            2,
            false,
        )
        .expect("default Duchon centers");
        assert_eq!(
            duchon.locations.len(),
            default_univariate_duchon_center_count(t.view())
        );
        assert!(
            resolve_basis_locations_1d(
                t.view(),
                PositionBasisKind::Duchon,
                PositionBasisLocations::Count(1),
                2,
                false,
            )
            .is_err()
        );
    }

}
