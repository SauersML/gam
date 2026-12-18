use super::*;
use std::collections::HashSet;

/// Canonical dedup key for one coordinate row: each value goes through
/// `gam_data::canonical_level_bits`, so `+0.0` / `-0.0` collapse to one key.
fn coordinate_row_key<'a>(values: impl Iterator<Item = &'a f64>) -> Vec<u64> {
    values
        .map(|&value| gam_data::canonical_level_bits(value))
        .collect()
}

/// Number of distinct coordinate rows over `cols`.
///
/// A basis budget sized from the raw row count can exceed the number of
/// distinct design points on data with repeated coordinate rows, so budgets
/// that must be realizable by distinct points are capped by this count.
pub(crate) fn count_unique_coordinate_rows(values: ArrayView2<'_, f64>, cols: &[usize]) -> usize {
    let mut seen = HashSet::<Vec<u64>>::with_capacity(values.nrows());
    let mut unique = 0usize;
    for row in 0..values.nrows() {
        if seen.insert(coordinate_row_key(
            cols.iter().map(|&col| &values[[row, col]]),
        )) {
            unique += 1;
        }
    }
    unique
}

pub(crate) fn validate_center_count(num_centers: usize) -> Result<(), BasisError> {
    if num_centers == 0 {
        crate::bail_invalid_basis!("center count must be positive");
    }
    Ok(())
}

/// `num_centers` rows that stand for cells of equal mass.
///
/// The largest cell is halved along its [`principal_axis`] until there are enough, and the row next
/// to the mean of a cell stands for it. The axis turns with the data, and so do the centers. After a
/// rotation another coordinate can be the widest, so a cut along that one moved them (#1456).
pub(crate) fn select_equal_mass_centers(
    data: ArrayView2<'_, f64>,
    num_centers: usize,
) -> Result<Array2<f64>, BasisError> {
    validate_center_count(num_centers)?;
    let (n, d) = data.dim();
    if num_centers > n {
        crate::bail_invalid_basis!(
            "equal-mass center selection requested {num_centers} centers but data has {n} rows"
        );
    }
    if d == 0 {
        crate::bail_invalid_basis!("equal-mass center selection requires at least one column");
    }
    // Each cell is a range of `order`.
    let mut order: Vec<usize> = (0..n).collect();
    let mut cells: Vec<Range<usize>> = vec![0..n];
    while cells.len() < num_centers {
        // The first of the largest cells. It has two rows at least, as there are more rows than
        // cells.
        let largest = (1..cells.len()).fold(0_usize, |best, cell| {
            if cells[cell].len() > cells[best].len() { cell } else { best }
        });
        let cell = cells.swap_remove(largest);
        let rows = &mut order[cell.clone()];
        let axis = principal_axis(data, rows);
        rows.sort_by(|&a, &b| {
            let by_place = match &axis {
                Some(axis) => {
                    let along = |row: usize| {
                        (0..d).fold(0.0_f64, |sum, j| sum + data[[row, j]] * axis[j])
                    };
                    along(a).total_cmp(&along(b))
                }
                None => (0..d)
                    .map(|j| data[[a, j]].total_cmp(&data[[b, j]]))
                    .find(|order| order.is_ne())
                    .unwrap_or(std::cmp::Ordering::Equal),
            };
            by_place.then(a.cmp(&b))
        });
        let middle = cell.start + cell.len() / 2;
        cells.push(cell.start..middle);
        cells.push(middle..cell.end);
    }

    let mut centers = Array2::<f64>::zeros((num_centers, d));
    for (cell, mut center) in cells.iter().zip(centers.rows_mut()) {
        let rows = &order[cell.clone()];
        let mut mean = column_sums(data, rows);
        for value in &mut mean {
            *value /= rows.len() as f64;
        }
        let nearest = rows
            .par_iter()
            .map(|&row| (squared_distance(data, row, &mean), row))
            .filter(|(distance, _)| distance.is_finite())
            .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
            .map_or(rows[0], |(_, row)| row);
        center.assign(&data.row(nearest));
    }
    Ok(centers)
}

fn column_sums(data: ArrayView2<'_, f64>, rows: &[usize]) -> Vec<f64> {
    (0..data.ncols())
        .map(|j| rows.iter().fold(0.0_f64, |sum, &row| sum + data[[row, j]]))
        .collect()
}

fn squared_distance(data: ArrayView2<'_, f64>, row: usize, point: &[f64]) -> f64 {
    point.iter().enumerate().fold(0.0_f64, |sum, (j, &value)| {
        let delta = data[[row, j]] - value;
        sum + delta * delta
    })
}

/// The direction along which `rows` spread the most, or `None` where there is no such one.
///
/// In two dimensions it is the angle `½·atan2(2·S_xy, S_xx − S_yy)` of the covariance, which is
/// continuous and turns with the data. `eigh` sorts by the eigenvalues, and where these are nearly
/// equal the rounding of a rotation was enough to swap them and turn the axis by 90° (#1456).
///
/// It points to the row farthest from the mean. An odd number of rows has no equal halves, and
/// which one gets the row in the middle depends on the side the count starts from.
fn principal_axis(data: ArrayView2<'_, f64>, rows: &[usize]) -> Option<Vec<f64>> {
    let d = data.ncols();
    let inverse_count = 1.0 / rows.len() as f64;
    let mut mean = column_sums(data, rows);
    for value in &mut mean {
        *value *= inverse_count;
    }
    let mut covariance = Array2::<f64>::zeros((d, d));
    for &row in rows {
        for a in 0..d {
            let delta = data[[row, a]] - mean[a];
            for b in a..d {
                covariance[[a, b]] += delta * (data[[row, b]] - mean[b]);
            }
        }
    }
    for a in 0..d {
        for b in a..d {
            covariance[[a, b]] *= inverse_count;
            covariance[[b, a]] = covariance[[a, b]];
        }
    }
    if covariance.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let mut axis = if d == 2 {
        let (xx, xy, yy) = (covariance[[0, 0]], covariance[[0, 1]], covariance[[1, 1]]);
        if xy == 0.0 && xx == yy {
            return None;
        }
        let angle = 0.5 * (2.0 * xy).atan2(xx - yy);
        vec![angle.cos(), angle.sin()]
    } else {
        let (values, vectors) = covariance.eigh(Side::Lower).ok()?;
        if !(values[d - 1] > 0.0) {
            return None;
        }
        vectors.column(d - 1).to_vec()
    };
    if axis.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let distance = |row: usize| squared_distance(data, row, &mean);
    let farthest = rows.iter().fold(rows[0], |best, &row| {
        let farther = distance(row).total_cmp(&distance(best)).then(best.cmp(&row));
        if farther.is_gt() { row } else { best }
    });
    let mut side =
        (0..d).fold(0.0_f64, |sum, j| sum + (data[[farthest, j]] - mean[j]) * axis[j]);
    if side == 0.0 {
        // That row is on neither side. The first of the largest components is then positive.
        side = axis.iter().fold(0.0_f64, |best, &value| {
            if value.abs() > best.abs() { value } else { best }
        });
    }
    if side < 0.0 {
        for value in &mut axis {
            *value = -*value;
        }
    }
    Some(axis)
}

/// `num_centers` rows that cut the widest coordinate into parts of equal mass, each part's middle
/// one.
pub(crate) fn select_equal_mass_covar_representative_centers(
    data: ArrayView2<'_, f64>,
    num_centers: usize,
) -> Result<Array2<f64>, BasisError> {
    validate_center_count(num_centers)?;
    let (n, d) = data.dim();
    if num_centers > n {
        crate::bail_invalid_basis!(
            "equal-mass covariate-representative center selection requested {num_centers} centers but data has {n} rows"
        );
    }
    if d == 0 {
        crate::bail_invalid_basis!(
            "equal-mass covariate-representative center selection requires at least one column"
        );
    }
    let ends = (f64::INFINITY, f64::NEG_INFINITY);
    let spans: Vec<f64> = data
        .columns()
        .into_iter()
        .map(|column| column.iter().fold(ends, |(low, high), &v| (low.min(v), high.max(v))))
        .map(|(low, high)| high - low)
        .collect();
    let widest = (1..d).fold(0_usize, |best, j| if spans[j] > spans[best] { j } else { best });

    let mut sorted: Vec<usize> = (0..n).collect();
    sorted.sort_by(|&a, &b| {
        data[[a, widest]].total_cmp(&data[[b, widest]]).then(a.cmp(&b))
    });

    let mut centers = Array2::<f64>::zeros((num_centers, d));
    for (c, mut center) in centers.rows_mut().into_iter().enumerate() {
        let part = &sorted[c * n / num_centers..(c + 1) * n / num_centers];
        center.assign(&data.row(part[part.len() / 2]));
    }
    Ok(centers)
}

pub(crate) fn select_kmeans_centers(
    data: ArrayView2<'_, f64>,
    num_centers: usize,
    max_iter: usize,
) -> Result<Array2<f64>, BasisError> {
    validate_center_count(num_centers)?;
    let n = data.nrows();
    let d = data.ncols();
    if num_centers > n {
        crate::bail_invalid_basis!("kmeans requested {num_centers} centers but data has {n} rows");
    }
    let mut centers = select_thin_plate_knots(data, num_centers)?;
    // No row has a center before the first sweep.
    let mut assign = vec![usize::MAX; n];

    // Every sweep of Lloyd's method reads all rows, whatever their number (SPEC rule 6). After one
    // that moves no row every later one gives the same centers.
    const KMEANS_CHUNK: usize = 4096;
    for _ in 0..max_iter.max(1) {
        // Assignment: find nearest center for each observation.
        let reassigned = assign
            .par_chunks_mut(KMEANS_CHUNK)
            .enumerate()
            .map(|(ci, chunk)| {
                let base = ci * KMEANS_CHUNK;
                let mut moved = false;
                for (local, slot) in chunk.iter_mut().enumerate() {
                    let i = base + local;
                    let mut best = 0usize;
                    let mut best_d2 = f64::INFINITY;
                    for k in 0..num_centers {
                        let mut d2 = 0.0;
                        for c in 0..d {
                            let delta = data[[i, c]] - centers[[k, c]];
                            d2 += delta * delta;
                        }
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best = k;
                        }
                    }
                    moved |= *slot != best;
                    *slot = best;
                }
                moved
            })
            .reduce(|| false, |left, right| left || right);
        if !reassigned {
            break;
        }
        // Update: recompute centroids from assignments.
        let mut sums = Array2::<f64>::zeros((num_centers, d));
        let mut counts = vec![0usize; num_centers];
        for i in 0..n {
            let k = assign[i];
            counts[k] += 1;
            for c in 0..d {
                sums[[k, c]] += data[[i, c]];
            }
        }
        for k in 0..num_centers {
            if counts[k] == 0 {
                continue;
            }
            let inv = 1.0 / counts[k] as f64;
            for c in 0..d {
                centers[[k, c]] = sums[[k, c]] * inv;
            }
        }
    }
    Ok(centers)
}

pub(crate) fn cartesian_grid_axes(axes: &[Array1<f64>]) -> Result<Array2<f64>, BasisError> {
    if axes.is_empty() {
        crate::bail_invalid_basis!("uniform grid requires at least one axis");
    }
    let d = axes.len();
    let total = axes.iter().try_fold(1usize, |acc, axis| {
        acc.checked_mul(axis.len())
            .ok_or_else(|| BasisError::DimensionMismatch("uniform grid is too large".to_string()))
    })?;
    let mut out = Array2::<f64>::zeros((total, d));
    for r in 0..total {
        let mut q = r;
        for c in (0..d).rev() {
            let len = axes[c].len();
            let idx = q % len;
            q /= len;
            out[[r, c]] = axes[c][idx];
        }
    }
    Ok(out)
}

pub(crate) fn select_uniform_grid_centers(
    data: ArrayView2<'_, f64>,
    points_per_dim: usize,
) -> Result<Array2<f64>, BasisError> {
    if points_per_dim == 0 {
        crate::bail_invalid_basis!("uniform-grid points_per_dim must be positive");
    }
    let d = data.ncols();
    if d == 0 {
        crate::bail_invalid_basis!("uniform-grid center selection requires at least one column");
    }
    let mut axes = Vec::with_capacity(d);
    for c in 0..d {
        let col = data.column(c);
        let minv = col.iter().fold(f64::INFINITY, |a, &b| a.min(b));
        let maxv = col.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
        axes.push(Array::linspace(minv, maxv, points_per_dim));
    }
    cartesian_grid_axes(&axes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_dimensional_uniform_grid_is_the_interval_minimax_mesh() {
        let data = Array2::from_shape_vec((5, 1), vec![-3.0, -2.4, -0.1, 1.7, 3.0])
            .expect("one-dimensional fixture");
        let centers = select_uniform_grid_centers(data.view(), 4).expect("uniform centers");

        assert_eq!(centers.column(0).to_vec(), vec![-3.0, -1.0, 1.0, 3.0]);
        let gaps: Vec<f64> = centers
            .column(0)
            .windows(2)
            .into_iter()
            .map(|window| window[1] - window[0])
            .collect();
        assert_eq!(gaps, vec![2.0, 2.0, 2.0]);
    }

    /// Deterministic 2-D scatter with a clear, off-axis anisotropy so the
    /// principal axis is well separated from both coordinate axes. A small
    /// lattice perturbed by a reproducible pseudo-random jitter; no RNG crate
    /// needed, fully deterministic across runs.
    fn make_points() -> Array2<f64> {
        let n_side = 11usize;
        let n = n_side * n_side;
        let mut pts = Array2::<f64>::zeros((n, 2));
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            // xorshift64* — deterministic, no external dependency.
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let v = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
            ((v >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let mut r = 0usize;
        for i in 0..n_side {
            for j in 0..n_side {
                let x = i as f64;
                // Shear the lattice so its spread is genuinely off both axes,
                // making the "widest coordinate" choice fragile under rotation.
                let y = 0.35 * i as f64 + 1.7 * j as f64;
                pts[[r, 0]] = x + 0.05 * (next() - 0.5);
                pts[[r, 1]] = y + 0.05 * (next() - 0.5);
                r += 1;
            }
        }
        pts
    }

    /// Assert two center sets are equal up to ordering, by greedily matching each
    /// row of `expected` to its nearest row of `actual` and requiring the match
    /// residual to be below `tol`. Both sets must have the same number of rows.
    fn assert_center_sets_match(
        expected: ArrayView2<'_, f64>,
        actual: ArrayView2<'_, f64>,
        tol: f64,
    ) {
        assert_eq!(expected.nrows(), actual.nrows(), "center counts differ");
        let k = expected.nrows();
        let mut used = vec![false; k];
        let mut worst = 0.0_f64;
        for ei in 0..k {
            let mut best = usize::MAX;
            let mut best_d2 = f64::INFINITY;
            for ai in 0..k {
                if used[ai] {
                    continue;
                }
                let dx = expected[[ei, 0]] - actual[[ai, 0]];
                let dy = expected[[ei, 1]] - actual[[ai, 1]];
                let d2 = dx * dx + dy * dy;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = ai;
                }
            }
            assert!(best != usize::MAX, "no unmatched center available");
            used[best] = true;
            worst = worst.max(best_d2.sqrt());
        }
        assert!(
            worst <= tol,
            "rotation-equivariance violated: worst center match residual {worst:.3e} > tol {tol:.3e}"
        );
    }

    /// Existing invariant we must preserve: center selection is invariant to row
    /// permutation of the inputs (the selected SET is unchanged when rows are
    /// reordered). Locks the determinism/permutation-invariance the fix must keep.
    #[test]
    fn equal_mass_centers_are_permutation_invariant() {
        let pts = make_points();
        let num_centers = 16usize;
        let base = select_equal_mass_centers(pts.view(), num_centers).unwrap();

        let n = pts.nrows();
        let mut perm: Vec<usize> = (0..n).collect();
        // Deterministic shuffle.
        let mut state: u64 = 0xD1B5_4A32_D192_ED03;
        for i in (1..n).rev() {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let j = (state.wrapping_mul(0x2545_F491_4F6C_DD1D) % (i as u64 + 1)) as usize;
            perm.swap(i, j);
        }
        let mut permuted = Array2::<f64>::zeros((n, 2));
        for (new_r, &old_r) in perm.iter().enumerate() {
            permuted[[new_r, 0]] = pts[[old_r, 0]];
            permuted[[new_r, 1]] = pts[[old_r, 1]];
        }
        let permuted_centers = select_equal_mass_centers(permuted.view(), num_centers).unwrap();
        assert_center_sets_match(base.view(), permuted_centers.view(), 1e-13);
    }

    /// #1456: the low-rank equal-mass center selector must be rotation
    /// EQUIVARIANT — rigidly rotating the inputs about their centroid rotates
    /// the selected center SET by the same rotation (so the un-rotated centers
    /// coincide with the base selection). The axis-aligned k-d split was
    /// rotation-SENSITIVE (the "widest coordinate" flipped under rotation,
    /// picking a different equal-mass set and drifting the fitted thin-plate
    /// surface ~2% of the signal range); the principal-axis (closed-form
    /// covariance-angle) split restores the invariant. Exercises an exact 90°
    /// rotation (no floating rounding of its own) and a generic 0.7-rad angle.
    #[test]
    fn equal_mass_centers_are_rotation_equivariant() {
        // ~300 deterministic points on an anisotropic cloud (a sheared lattice
        // plus jitter), so leaves have a well-defined principal axis.
        let n = 300usize;
        let mut pts = Array2::<f64>::zeros((n, 2));
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next = || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let v = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
            ((v >> 11) as f64) / ((1u64 << 53) as f64)
        };
        for r in 0..n {
            let u = next();
            let v = next();
            // Shear to break isotropy (anisotropic principal axes per leaf).
            pts[[r, 0]] = 2.0 * u - 1.0 + 0.6 * (2.0 * v - 1.0);
            pts[[r, 1]] = 2.0 * v - 1.0;
        }
        let num_centers = 48usize;
        let base = select_equal_mass_centers(pts.view(), num_centers).unwrap();

        // Centroid (rotation pivot).
        let mut cx = 0.0;
        let mut cy = 0.0;
        for r in 0..n {
            cx += pts[[r, 0]];
            cy += pts[[r, 1]];
        }
        cx /= n as f64;
        cy /= n as f64;

        for &(ca, sa) in &[(0.0_f64, 1.0_f64), (0.7f64.cos(), 0.7f64.sin())] {
            let mut rot = Array2::<f64>::zeros((n, 2));
            for r in 0..n {
                let x = pts[[r, 0]] - cx;
                let y = pts[[r, 1]] - cy;
                rot[[r, 0]] = ca * x - sa * y + cx;
                rot[[r, 1]] = sa * x + ca * y + cy;
            }
            let rotated_centers = select_equal_mass_centers(rot.view(), num_centers).unwrap();
            // Un-rotate the centers selected in the rotated frame and require the
            // SET to coincide with the base selection (equivariance).
            let mut unrotated = Array2::<f64>::zeros((num_centers, 2));
            for r in 0..num_centers {
                let x = rotated_centers[[r, 0]] - cx;
                let y = rotated_centers[[r, 1]] - cy;
                unrotated[[r, 0]] = ca * x + sa * y + cx;
                unrotated[[r, 1]] = -sa * x + ca * y + cy;
            }
            assert_center_sets_match(base.view(), unrotated.view(), 1e-9);
        }
    }
}
