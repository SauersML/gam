//! The centers of a kernel basis on the sphere: rows of the data, far from each other.

use super::invariant_tie_break::resolve_sorted_profile_tie;
use super::*;

/// Two places with a scalar product above this, `1.4·10⁻⁶` radians apart, are one center. A second
/// one would make the kernel matrix singular.
const SAME_PLACE: f64 = 1.0 - 1.0e-12;

/// `num_centers` rows of `data`, each the farthest on the sphere from those before it. The first
/// is the closest one to the mean direction.
///
/// Every decision is between scalar products of the rows' unit vectors, which no rotation of the
/// sphere changes. The centers turn with the data, and so does the fitted function (#2127). Rows
/// that no scalar product tells apart, such as both poles in symmetric data, become centers
/// together or not at all: taking one of them would depend on the order of the rows.
///
/// When the data have fewer places than `num_centers`, a lattice fills the rest (#224).
pub(crate) fn select_spherical_farthest_point_centers(
    data: ArrayView2<'_, f64>,
    num_centers: usize,
    radians: bool,
) -> Result<Array2<f64>, BasisError> {
    let (rows, profiles) = farthest_rows(data, num_centers, radians)?;
    log::trace!(
        "{} of {} rows are centers on the sphere, by {profiles} sorted profiles",
        rows.len(),
        data.nrows()
    );
    let centers = data.select(Axis(0), &rows);
    if rows.len() < num_centers {
        return fill_from_lattice(centers, num_centers, radians);
    }
    Ok(centers)
}

fn direction(lat: f64, lon: f64) -> [f64; 3] {
    let cos_lat = lat.cos();
    [cos_lat * lon.cos(), cos_lat * lon.sin(), lat.sin()]
}

#[inline]
fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The chosen rows, and the number of sorted profiles it took. Sorting `n` products for a row
/// that is alone at the top of a step would be most of the time of the basis (#2420).
fn farthest_rows(
    data: ArrayView2<'_, f64>,
    num_centers: usize,
    radians: bool,
) -> Result<(Vec<usize>, usize), BasisError> {
    if num_centers == 0 {
        crate::bail_invalid_basis!("a smooth on the sphere needs centers, not centers=0");
    }
    let n = data.nrows();
    let degree = radians_per_unit(radians);
    let units: Vec<[f64; 3]> = (0..n)
        .into_par_iter()
        .map(|row| direction(data[[row, 0]] * degree, data[[row, 1]] * degree))
        .collect();
    // Added in the order of the values, so that the order of the rows cannot change the sum. It
    // isn't normalized: rows all over the sphere have a mean close to zero.
    let mut sum = [0.0_f64; 3];
    for (axis, sum) in sum.iter_mut().enumerate() {
        let mut values: Vec<f64> = units.par_iter().map(|unit| unit[axis]).collect();
        values.par_sort_by(f64::total_cmp);
        *sum = values.iter().sum();
    }
    let to_mean: Vec<f64> = units.par_iter().map(|unit| dot(unit, &sum)).collect();

    let mut profiles = 0;
    let mut rows: Vec<usize> = Vec::with_capacity(num_centers);
    let mut done = vec![false; n];
    // The scalar product of every row with the center closest to it.
    let mut nearest = vec![f64::NEG_INFINITY; n];
    while rows.len() < num_centers {
        // The least key wins. Equal distances go to the row farther from the mean.
        let first = rows.is_empty();
        let key = |row: usize| {
            if first { (-to_mean[row], 0.0) } else { (nearest[row], to_mean[row]) }
        };
        let order = |a: &(f64, f64), b: &(f64, f64)| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1));
        let open = |row: &usize| !done[*row];
        let Some(least) = (0..n).into_par_iter().filter(open).map(key).min_by(order) else {
            break;
        };
        if !first && least.0 >= SAME_PLACE {
            break;
        }
        let tied: Vec<usize> = (0..n)
            .into_par_iter()
            .filter(|row| open(row) && order(&key(*row), &least).is_eq())
            .collect();
        let alike = resolve_sorted_profile_tie(
            n,
            &tied,
            |a, b| {
                let mut axes = units[a].iter().zip(&units[b]).map(|(x, y)| x.total_cmp(y));
                axes.find(|ordering| ordering.is_ne()).unwrap_or(std::cmp::Ordering::Equal)
            },
            |a, b| dot(&units[a], &units[b]),
            &mut |built: usize| profiles += built,
        );
        let before = rows.len();
        for &row in &alike {
            done[row] = true;
            if rows.iter().all(|&center| dot(&units[row], &units[center]) < SAME_PLACE) {
                rows.push(row);
            }
        }
        if rows.len() > num_centers {
            crate::bail_invalid_basis!(
                "the data on the sphere are symmetric: {} places are alike as the next centers, \
                 and only {} of {num_centers} are left; take centers={} or method=harmonic",
                rows.len() - before,
                num_centers - before,
                rows.len()
            );
        }
        let new = &rows[before..];
        nearest.par_iter_mut().enumerate().for_each(|(row, nearest)| {
            for &center in new {
                let product = dot(&units[row], &units[center]);
                if product > *nearest {
                    *nearest = product;
                }
            }
        });
    }
    Ok((rows, profiles))
}

/// `centers` and then places of a golden-angle lattice, each the farthest from those before it. Of
/// equal ones the first in the lattice is taken, whatever the order of the rows was.
fn fill_from_lattice(
    centers: Array2<f64>,
    num_centers: usize,
    radians: bool,
) -> Result<Array2<f64>, BasisError> {
    let pi = std::f64::consts::PI;
    let degree = radians_per_unit(radians);
    let golden = pi * (1.0 + 5.0_f64.sqrt());
    let lattice: Vec<[f64; 2]> = (0..num_centers)
        .map(|place| {
            let i = place as f64 + 0.5;
            let lat = (1.0 - 2.0 * i / num_centers as f64).asin();
            let mut lon = (golden * i).rem_euclid(2.0 * pi);
            if lon > pi {
                lon -= 2.0 * pi;
            }
            [lat / degree, lon / degree]
        })
        .collect();
    let unit = |lat: f64, lon: f64| direction(lat * degree, lon * degree);
    let units: Vec<[f64; 3]> = lattice.iter().map(|&[lat, lon]| unit(lat, lon)).collect();
    let mut nearest = vec![f64::NEG_INFINITY; num_centers];
    let mut approach = |center: [f64; 3]| {
        for (nearest, unit) in nearest.iter_mut().zip(&units) {
            *nearest = nearest.max(dot(unit, &center));
        }
        let open = (0..num_centers).filter(|&place| nearest[place] < SAME_PLACE);
        open.min_by(|&a, &b| nearest[a].total_cmp(&nearest[b]))
    };
    let mut rows: Vec<[f64; 2]> = centers.outer_iter().map(|row| [row[0], row[1]]).collect();
    let mut next = None;
    for &[lat, lon] in &rows {
        next = approach(unit(lat, lon));
    }
    while rows.len() < num_centers {
        let Some(place) = next else {
            crate::bail_invalid_basis!(
                "the sphere has no room for {num_centers} centers beside each other"
            );
        };
        rows.push(lattice[place]);
        next = approach(units[place]);
    }
    Ok(Array2::from(rows))
}

#[cfg(test)]
mod tests;
