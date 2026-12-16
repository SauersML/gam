//! The Jeffreys information derivatives of both latent families in a Jeffreys drift basis (#2992).
//!
//! The outer Jeffreys drift reads the first, second and third information derivatives along
//! every coefficient axis only as rows `vec(sym(Uᵀ D[e_a] U))` in its drift basis `U` (`p × r`).
//! A data row contributes `X_iᵀ F_i X_i` to each derivative through at most six primaries, and
//! its kernel is linear in the axis seed, `F_i = Σ_γ (X_i e_a)_γ F_{i,γ}`. So with the projected
//! primaries `Y_i = X_i U`, every axis row closes in one row pass,
//!
//! ```text
//!   vec(Uᵀ D[e_a] U) = Σ_i Σ_γ (X_i)_{γa} vec(Y_iᵀ F_{i,γ} Y_i),
//! ```
//!
//! from the primary lifts `F_{i,γ}` the dense all-axes builders already form. No `p × p` axis
//! matrix is built, and no axis takes its own row pass. The lifts of one block of rows are held
//! at a time and the axes summed one by one, so no task holds a `p × r²` accumulator. Without
//! these hooks the trait default ran one full row pass per axis for the second derivative, and the
//! Jeffreys drift spent about half of `tests_rho_domain_2902`'s fit there.

use super::joint_assembly::LIFT_BLOCK_ROWS;
use super::*;
use ndarray::linalg::general_mat_mul;
use ndarray::{ArrayView2, Axis};
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};

/// Rows whose congruences one matrix product sums.
const ROWS_PER_PRODUCT: usize = 128;

/// Entries of finished axis rows held at a time, 256 MiB.
const HELD_AXIS_ENTRIES: usize = 1 << 25;

/// How many directions' axis rows over a `p × r` basis one row pass forms.
pub(super) fn directions_per_pass((p, r): (usize, usize)) -> usize {
    (HELD_AXIS_ENTRIES / (p * r * r).max(1)).max(1)
}

/// One data row in the drift basis.
struct LiftedRow {
    /// `X_i`.
    jacobian: Array2<f64>,
    /// `Y_i = X_i U`.
    projected: Array2<f64>,
    /// `(γ, w_i F_{i,γ})` for each primary `γ` the row moves, one kernel per derivative.
    lifts: Vec<(usize, Vec<Array2<f64>>)>,
}

/// `Σ_i Y_iᵀ (Σ_γ (X_i)_{γa} w_i F_{i,γ}) Y_i` of one derivative over a block of rows, from
/// products over the stacked `Y_i`.
fn axis_congruence_sum(block: &[LiftedRow], derivative: usize, axis: usize, r: usize) -> Array2<f64> {
    const D: usize = LATENT_SURVIVAL_PRIMARY_DIM;
    let mut sum = Array2::<f64>::zeros((r, r));
    let mut left = Array2::<f64>::zeros((D * ROWS_PER_PRODUCT.min(block.len()), r));
    let mut right = left.clone();
    let mut filled = 0;
    let mut kernel = Array2::<f64>::zeros((D, D));
    for (position, row) in block.iter().enumerate() {
        let mut moves = false;
        kernel.fill(0.0);
        for (gamma, along) in &row.lifts {
            let loading = row.jacobian[[*gamma, axis]];
            if loading != 0.0 {
                kernel.scaled_add(loading, &along[derivative]);
                moves = true;
            }
        }
        if moves {
            let rows = s![filled..filled + D, ..];
            left.slice_mut(rows).assign(&row.projected);
            general_mat_mul(1.0, &kernel, &row.projected, 0.0, &mut right.slice_mut(rows));
            filled += D;
        }
        if filled == left.nrows() || position + 1 == block.len() {
            let rows = s![..filled, ..];
            general_mat_mul(1.0, &left.slice(rows).t(), &right.slice(rows), 1.0, &mut sum);
            filled = 0;
        }
    }
    sum
}

/// The kernel the dense pullback reads: its diagonal and upper triangle, mirrored.
///
/// `LatentWindowFamily::add_primary_information` reads `F[a, b]` only for `a ≤ b`, so
/// the congruence `Y_iᵀ F Y_i` is formed from the same entries.
fn upper_mirrored(kernel: &Array2<f64>) -> Array2<f64> {
    Array2::from_shape_fn(kernel.dim(), |(a, b)| {
        if a <= b {
            kernel[[a, b]]
        } else {
            kernel[[b, a]]
        }
    })
}

/// Average each `r × r` block of `rows` with its transpose: `vec(sym(·))` of every axis row.
fn symmetrized_axis_rows(rows: &mut Array2<f64>, r: usize) {
    for mut row in rows.rows_mut() {
        for s in 0..r {
            for t in (s + 1)..r {
                let average = 0.5 * (row[s * r + t] + row[t * r + s]);
                row[s * r + t] = average;
                row[t * r + s] = average;
            }
        }
    }
}

/// The information derivatives of a latent window family, read in a Jeffreys drift basis.
pub(super) trait LatentRotatedJeffreys: LatentWindowFamily {
    /// The rows `X_i[γ, ·]` of a data row's primary Jacobian, each over the joint coefficients:
    /// the moving time design rows on the time slice, the mean design row on the mean slice, and
    /// the log-σ unit where σ is estimated. `row_primary_direction_from_flat` is this matrix
    /// applied to a direction.
    fn row_primary_jacobian(
        &self,
        row_idx: usize,
        slices: &LatentSurvivalJointSlices,
    ) -> Result<Array2<f64>, String> {
        let mut jacobian = Array2::<f64>::zeros((LATENT_SURVIVAL_PRIMARY_DIM, slices.total));
        for primary in 0..Self::MOVING_TIMES {
            jacobian
                .slice_mut(s![primary, slices.time.clone()])
                .assign(&self.time_design(primary).row(row_idx));
        }
        let mean_row = self.mean_design().try_row_chunk(row_idx..row_idx + 1).map_err(|error| {
            format!(
                "{} rotated Jeffreys rows: mean design row {row_idx} is unavailable: {error}",
                Self::LABEL
            )
        })?;
        jacobian
            .slice_mut(s![LATENT_SURVIVAL_PRIMARY_MU, slices.mean.clone()])
            .assign(&mean_row.row(0));
        if let Some(range) = &slices.log_sigma {
            jacobian[[LATENT_SURVIVAL_PRIMARY_LOG_SIGMA, range.start]] = 1.0;
        }
        Ok(jacobian)
    }

    /// Rows `vec(sym(Uᵀ D_k[e_a] U))` of `count` joint-Hessian derivatives `D_k`, each with a row
    /// kernel linear in one primary seed. `lift(k, i, ·, e_γ)` returns `D_k`'s kernel `F_{i,γ}`
    /// along the primary `e_γ`; `channel` names it in refusals.
    ///
    /// Each row is built once for all `count` derivatives, whose axis rows are all held at the
    /// end. A primary its design never touches contributes to no axis and is not lifted, as in
    /// the dense builders.
    fn rotated_axis_rows_from_primary_lifts(
        &self,
        block_states: &[ParameterBlockState],
        basis: ArrayView2<'_, f64>,
        count: usize,
        channel: &str,
        lift: impl Fn(usize, usize, &LatentRowKernel<'_>, &Array1<f64>) -> Result<Array2<f64>, String>
        + Sync,
    ) -> Result<Vec<Array2<f64>>, String> {
        let slices = self.joint_slices();
        let total = slices.total;
        let (basis_rows, r) = basis.dim();
        if basis_rows != total {
            return Err(format!(
                "{} rotated {channel} rows: a Jeffreys basis of {basis_rows} rows for {total} \
                 joint coefficients",
                Self::LABEL
            ));
        }
        let weights = ValidatedLikelihoodWeights::new(self.likelihood_weights(), Self::LABEL)?;
        let kernels = self.row_kernels(block_states)?;
        let n = self.likelihood_weights().len();
        let mut rows = vec![Array2::<f64>::zeros((total, r * r)); count];
        for start in (0..n).step_by(LIFT_BLOCK_ROWS) {
            let block: Vec<LiftedRow> = (start..n.min(start + LIFT_BLOCK_ROWS))
                .into_par_iter()
                .filter(|&row| weights.at(row) != 0.0)
                .map(|row| -> Result<LiftedRow, String> {
                    let kernel = kernels(row)?;
                    let jacobian = self.row_primary_jacobian(row, &slices)?;
                    let mut lifts = Vec::with_capacity(LATENT_SURVIVAL_PRIMARY_DIM);
                    for (gamma, loading) in jacobian.rows().into_iter().enumerate() {
                        if loading.iter().all(|&value| value == 0.0) {
                            continue;
                        }
                        let along = (0..count)
                            .map(|index| {
                                let lifted = lift(index, row, &kernel, &primary_axis(gamma))?;
                                checked_weighted_row_matrix(weights.at(row), &lifted, row, channel)
                                    .map(|weighted| upper_mirrored(&weighted))
                            })
                            .collect::<Result<Vec<_>, String>>()?;
                        lifts.push((gamma, along));
                    }
                    Ok(LiftedRow { projected: jacobian.dot(&basis), jacobian, lifts })
                })
                .collect::<Result<_, String>>()?;
            for (index, target) in rows.iter_mut().enumerate() {
                target
                    .axis_iter_mut(Axis(0))
                    .into_par_iter()
                    .enumerate()
                    .for_each(|(axis, mut axis_row)| {
                        let sum = axis_congruence_sum(&block, index, axis, r);
                        axis_row.zip_mut_with(&sum.flatten(), |entry, &value| *entry += value);
                    });
            }
        }
        let quantity = format!("{channel} rotated Hessian axis rows");
        for axis_rows in &mut rows {
            symmetrized_axis_rows(axis_rows, r);
            require_finite_likelihood_matrix(axis_rows, &quantity)?;
        }
        Ok(rows)
    }

    /// `{vec(sym(Uᵀ Hdot[e_a] U))}` from one row pass.
    fn first_directional_rotated_axis_rows(
        &self,
        block_states: &[ParameterBlockState],
        basis: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        self.rotated_axis_rows_from_primary_lifts(
            block_states,
            basis,
            1,
            "contracted third",
            |_, _, kernel, primary| Ok(kernel.third(primary)?),
        )?
        .pop()
        .ok_or_else(|| format!("{} rotated dH: the row pass returned no rows", Self::LABEL))
    }

    /// Hands `consume` the index of every direction `δ_k` of a batch with its rows
    /// `{vec(sym(Uᵀ H²[δ_k, e_a] U))}`, in batch order. One row pass forms the rows of
    /// `per_pass` directions, and they are consumed before the next pass.
    fn second_directional_rotated_axis_rows_each(
        &self,
        block_states: &[ParameterBlockState],
        directions: &[Array1<f64>],
        basis: ArrayView2<'_, f64>,
        per_pass: usize,
        consume: &mut dyn FnMut(usize, Array2<f64>) -> Result<(), String>,
    ) -> Result<(), String> {
        let slices = self.slices_for(&directions.iter().collect::<Vec<_>>())?;
        let mut position = 0;
        for batch in directions.chunks(per_pass) {
            let rows = self.rotated_axis_rows_from_primary_lifts(
                block_states,
                basis,
                batch.len(),
                "contracted fourth",
                |index, row, kernel, primary| {
                    let direction =
                        self.row_primary_direction_from_flat(row, &slices, &batch[index]);
                    Ok(kernel.fourth(&direction, primary)?)
                },
            )?;
            for axis_rows in rows {
                consume(position, axis_rows)?;
                position += 1;
            }
        }
        Ok(())
    }

    /// `{vec(sym(Uᵀ D³H[u, v, e_a] U))}` from one row pass.
    fn third_directional_rotated_axis_rows(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
        basis: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        let slices = self.slices_for(&[d_beta_u_flat, d_beta_v_flat])?;
        self.rotated_axis_rows_from_primary_lifts(
            block_states,
            basis,
            1,
            "contracted fifth",
            |_, row, kernel, primary| {
                Ok(kernel.fifth(
                    &self.row_primary_direction_from_flat(row, &slices, d_beta_u_flat),
                    &self.row_primary_direction_from_flat(row, &slices, d_beta_v_flat),
                    primary,
                )?)
            },
        )?
        .pop()
        .ok_or_else(|| format!("{} rotated d3H: the row pass returned no rows", Self::LABEL))
    }
}

impl<F: LatentWindowFamily> LatentRotatedJeffreys for F {}
