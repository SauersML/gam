use crate::estimate::EstimationError;
use gam_linalg::matrix::{DesignMatrix, symmetrize_in_place};
use gam_linalg::roundoff::{SymmetricAssembly, accumulation_growth};
use gam_linalg::utils::{
    CertifiedSpdFactor, certified_spd_factorize, validate_finite_symmetric_matrix,
};
use ndarray::{Array1, Array2, s};
use std::ops::Range;

/// Approximate leave-one-out diagnostics of a model with B local coordinates in each row.
#[derive(Debug, Clone)]
pub struct MultiBlockAloDiagnostics {
    /// Corrected linear predictors η̃^{(-i)} for each observation.
    /// Outer length = n_obs, inner length = B.
    pub eta_tilde: Vec<Array1<f64>>,
    /// Per-observation leverage tr(H_ii) where H_ii is the B×B hat-matrix block.
    pub leverage: Array1<f64>,
    /// Posterior variance of each fitted coordinate, `diag(A_i) = x_{d,i}ᵀ H⁻¹ x_{d,i}`, at unit
    /// dispersion. It is also the scale on which an exact leave-one-out refit, which reselects the
    /// smoothing parameters on n−1 rows, may sit from the fixed-smoothing point (#2301).
    /// Outer length = n_obs, inner length = B.
    pub predictive_variance: Vec<Array1<f64>>,
    /// Cook-type influence `Δη_iᵀ s_i s_iᵀ Δη_i` of the deletion shift `Δη_i`.
    pub cook_distance: Array1<f64>,
}

/// A row's likelihood at its fitted local coordinates.
#[derive(Clone, Debug)]
pub struct AloRowGeometry {
    /// `s_i = ∇_{η_i} NLL_i(η̂_i)`.
    pub nll_score: Array1<f64>,
    /// The observed NLL Hessian `W_i` (B × B), which may be indefinite even when `H` is SPD.
    pub observed_hessian: Array2<f64>,
    /// `η̂_i`, the row arguments paired with the coordinate designs; they need not be response means.
    pub coordinate_values: Array1<f64>,
}

/// The likelihood of each row of a saved model.
pub type AloRowProgram = Box<dyn Fn(usize) -> Result<AloRowGeometry, String> + Send + Sync>;

/// Model-agnostic input for multi-predictor ALO diagnostics.
///
/// A generalized additive model has B = 1 linear predictor per observation, a
/// location-scale model B = 2, and a survival model its time-dependent ones.
///
/// # Mathematical setup
///
/// For observation i the per-observation Jacobian is a B × p_tot matrix X_i.
/// Row b embeds row i of `coordinate_designs[b]` at
/// `coordinate_coefficient_ranges[b]`. Ranges may overlap: this is required
/// for risk-set and latent-variable coordinates that share coefficients. The
/// joint hat-matrix block is
///
///   H_ii = X_i H⁻¹ X_iᵀ W_i     (B × B)
///
/// where H = Σ_i X_iᵀ W_i X_i + S is the total penalized Hessian and W_i
/// is the B × B per-observation weight matrix (negative Hessian of the
/// log-likelihood w.r.t. the B predictors at observation i).
///
/// The ALO leave-one-out correction is
///
///   Δη_i^ALO = A_i (I_B − W_i A_i)⁻¹ s_i
///
/// where A_i = X_i H⁻¹ X_iᵀ (the B×B per-observation influence matrix),
/// W_i is the B×B per-observation NLL Hessian, and
/// s_i = ∇_{η_i} NLL_i(η̂_i) is the B-dimensional score vector.
/// This is algebraically equivalent to (I_B − H_ii)⁻¹ H_ii W_i⁻¹ s_i
/// but does NOT require W_i⁻¹, which is critical when W_i is singular
/// (e.g. at boundary observations in survival models).
/// For B = 1 this reduces to the classical scalar ALO formula.
pub struct MultiBlockAloInput<'a> {
    /// Number of observations.
    pub n_obs: usize,
    /// The B local design matrices, possibly operator-backed, each n_obs × p_b.
    /// ALO materializes only bounded row chunks.
    pub coordinate_designs: &'a [DesignMatrix],
    /// Parameter alignment for each local design. Range b has length p_b and
    /// identifies the columns of the saved p_tot-dimensional Hessian touched
    /// by coordinate b. Ranges may overlap and need not cover every parameter.
    pub coordinate_coefficient_ranges: &'a [Range<usize>],
    /// Exact unscaled penalized Hessian H (p_tot × p_tot). ALO factors this
    /// matrix once and certifies blocked solves; it never materializes H⁻¹.
    pub penalized_hessian: &'a Array2<f64>,
    /// The likelihood of a row, evaluated when its diagnostics are, so that the B × B Hessians of
    /// all rows are never held together.
    pub row: &'a (dyn Fn(usize) -> Result<AloRowGeometry, String> + Sync),
}

/// Compute multi-block ALO diagnostics: corrected η̃ and leverages.
///
/// # Optimisation note
///
/// The dominant cost is forming X_i H⁻¹ X_iᵀ for every observation.
/// Rather than forming the B × p_tot row-block X_i and multiplying naïvely,
/// we solve for each coordinate b and bounded row chunk the matrix
///
///   H Q_b = X_bᵀ      (p_tot × chunk)
///
/// Then the (a, b) entry of the B × B matrix X_i H⁻¹ X_iᵀ is simply
///
///   (X_i H⁻¹ X_iᵀ)_{a,b} = x_{a,i}ᵀ Q_b\[:,i\]
///                           = Σ_k  X_a\[i,k\] · Q_b\[k,i\]
///
/// where x_{a,i} is the i-th row of coordinate-design a. This turns the per-
/// observation work from O(B · p_tot²) into O(B² · p_tot), and the
/// solve stays bounded without forming a dense inverse or an n × p_tot panel.
pub fn compute_multiblock_alo(
    input: &MultiBlockAloInput,
) -> Result<MultiBlockAloDiagnostics, EstimationError> {
    use rayon::prelude::*;

    let n = input.n_obs;
    let b = input.coordinate_designs.len();
    let p_tot = input.penalized_hessian.nrows();
    validate_multiblock_alo_input(input)?;
    // Saved Hessian of unknown producer: each entry of Σ_i J_iᵀ W_i J_i sums
    // `n · b²` row-and-coordinate products, plus a penalty whose root has at
    // most `p_tot` rows.
    let factor = certified_spd_factorize(
        input.penalized_hessian,
        SymmetricAssembly::penalized_gram(n.saturating_mul(b).saturating_mul(b), p_tot),
        "multi-block ALO penalized Hessian",
    )
        .map_err(|error| EstimationError::InvalidInput(format!(
            "multi-block ALO requires an unperturbed positive-definite saved penalized Hessian: {error}"
        )))?;

    let (chunk_size, max_concurrent_chunks) = multiblock_alo_parallel_plan(p_tot, b, n);
    let chunk_starts: Vec<usize> = (0..n).step_by(chunk_size).collect();

    // Each Rayon worker owns its small B×B/B-vector scratch buffers via
    // `map_init`, avoiding cross-thread mutation and avoiding per-observation
    // allocations.  The much larger Q panels are bounded by the parallel chunk
    // size and by wave-level concurrency, so at most roughly one global memory
    // budget worth of p_total × chunk_len panels can be live across workers.
    let mut diagnostics = MultiBlockAloDiagnostics {
        eta_tilde: Vec::with_capacity(n),
        leverage: Array1::zeros(n),
        predictive_variance: Vec::with_capacity(n),
        cook_distance: Array1::zeros(n),
    };
    for chunk_wave in chunk_starts.chunks(max_concurrent_chunks) {
        let wave = chunk_wave
            .par_iter()
            .map_init(
                || MultiBlockAloScratch::new(b),
                |scratch, &chunk_start| {
                    let chunk_end = (chunk_start + chunk_size).min(n);
                    compute_multiblock_alo_chunk(input, &factor, chunk_start, chunk_end, scratch)
                },
            )
            .collect::<Result<Vec<_>, EstimationError>>()?;
        for (&start, chunk) in chunk_wave.iter().zip(wave) {
            let rows = s![start..start + chunk.leverage.len()];
            diagnostics.leverage.slice_mut(rows).assign(&chunk.leverage);
            diagnostics.cook_distance.slice_mut(rows).assign(&chunk.cook_distance);
            diagnostics.eta_tilde.extend(chunk.eta_tilde);
            diagnostics.predictive_variance.extend(chunk.predictive_variance);
        }
    }
    Ok(diagnostics)
}

fn validate_multiblock_alo_input(input: &MultiBlockAloInput<'_>) -> Result<(), EstimationError> {
    let n = input.n_obs;
    let b = input.coordinate_designs.len();
    if n == 0 || b == 0 {
        return Err(EstimationError::InvalidInput(format!(
            "multi-block ALO requires positive observation and coordinate counts; got n={n}, B={b}"
        )));
    }
    let p_tot = input.penalized_hessian.nrows();
    if input.penalized_hessian.ncols() != p_tot || p_tot == 0 {
        return Err(EstimationError::InvalidInput(format!(
            "multi-block ALO penalized Hessian must be non-empty and square; got {}x{}",
            input.penalized_hessian.nrows(),
            input.penalized_hessian.ncols()
        )));
    }
    if input.coordinate_coefficient_ranges.len() != b {
        return Err(EstimationError::InvalidInput(format!(
            "multi-block ALO expected {b} coordinate coefficient ranges, got {}",
            input.coordinate_coefficient_ranges.len()
        )));
    }
    for (coordinate, (design, coefficient_range)) in input
        .coordinate_designs
        .iter()
        .zip(input.coordinate_coefficient_ranges)
        .enumerate()
    {
        if design.nrows() != n {
            return Err(EstimationError::InvalidInput(format!(
                "multi-block ALO coordinate design {coordinate} has {} rows; expected {n}",
                design.nrows()
            )));
        }
        if design.ncols() == 0 || coefficient_range.is_empty() {
            return Err(EstimationError::InvalidInput(format!(
                "multi-block ALO coordinate {coordinate} has an empty local design or coefficient range"
            )));
        }
        if coefficient_range.len() != design.ncols() || coefficient_range.end > p_tot {
            return Err(EstimationError::InvalidInput(format!(
                "multi-block ALO coordinate {coordinate} design has {} columns but parameter range {}..{} has length {} in a {p_tot}-dimensional saved Hessian",
                design.ncols(),
                coefficient_range.start,
                coefficient_range.end,
                coefficient_range.len()
            )));
        }
    }
    Ok(())
}

/// The likelihood of row `index`, once its `b` coordinates are aligned and finite.
fn alo_row_geometry(
    input: &MultiBlockAloInput<'_>,
    index: usize,
) -> Result<AloRowGeometry, EstimationError> {
    let b = input.coordinate_designs.len();
    let invalid = |reason: String| {
        EstimationError::InvalidInput(format!("multi-block ALO row {index}: {reason}"))
    };
    let mut row = (input.row)(index).map_err(invalid)?;
    let shape = (row.observed_hessian.dim(), row.nll_score.len(), row.coordinate_values.len());
    if shape != ((b, b), b, b) {
        return Err(invalid(format!(
            "Hessian, score and coordinate values have shapes {shape:?}, expected {b} coordinates"
        )));
    }
    // Many row programs round the two halves on their own, and the solver takes one. Halves that
    // agree in fewer than half of their digits come from a wrong program.
    let hessian = &mut row.observed_hessian;
    let halves = hessian.iter().zip(hessian.t());
    let gap = halves.fold(0.0_f64, |most, (a, b)| most.max((a - b).abs()));
    let largest = hessian.iter().fold(0.0_f64, |most, value| most.max(value.abs()));
    if gap > f64::EPSILON.sqrt() * largest {
        return Err(invalid(format!(
            "the two halves of the Hessian differ by {gap:e}, where its largest entry is {largest:e}"
        )));
    }
    symmetrize_in_place(hessian);
    validate_finite_symmetric_matrix(
        &row.observed_hessian,
        SymmetricAssembly::Mirrored,
        "observed Hessian",
    )
    .map_err(|error| invalid(error.to_string()))?;
    for (label, vector) in [("score", &row.nll_score), ("values", &row.coordinate_values)] {
        if vector.iter().any(|value| !value.is_finite()) {
            return Err(invalid(format!("the coordinate {label} are not finite: {vector}")));
        }
    }
    Ok(row)
}

#[inline]
fn multiblock_alo_parallel_plan(
    p_tot: usize,
    n_coordinates: usize,
    n_obs: usize,
) -> (usize, usize) {
    if p_tot == 0 || n_coordinates == 0 || n_obs == 0 {
        return (1, 1);
    }
    // Each live row keeps one p-vector in the materialized Jacobian chunk and
    // one in its certified solution, for every local coordinate.
    let bytes_per_obs = p_tot
        .saturating_mul(n_coordinates)
        .saturating_mul(2)
        .saturating_mul(std::mem::size_of::<f64>())
        .max(1);
    let workers = rayon::current_num_threads().max(1);
    // The live chunks together are one materialization, admitted against the
    // process's single-materialization cap.
    let budget =
        gam_runtime::resource::ResourcePolicy::default_library().max_single_materialization_bytes;
    let max_concurrent_chunks = (budget / bytes_per_obs).max(1).min(workers);
    let per_worker_budget = (budget / max_concurrent_chunks).max(bytes_per_obs);
    let budget_obs = (per_worker_budget / bytes_per_obs).max(1);
    (budget_obs.min(n_obs), max_concurrent_chunks)
}

struct MultiBlockAloScratch {
    a_i: Vec<f64>,
    wa: Vec<f64>,
    imwa: Vec<f64>,
    perm_imwa: Vec<usize>,
    delta_eta: Vec<f64>,
    rhs_buf: Vec<f64>,
    w_flat: Vec<f64>,
    lu_scratch: Vec<f64>,
    original_rhs: Vec<f64>,
}

impl MultiBlockAloScratch {
    fn new(b: usize) -> Self {
        let bb_sz = b * b;
        Self {
            a_i: vec![0.0f64; bb_sz],
            wa: vec![0.0f64; bb_sz],
            imwa: vec![0.0f64; bb_sz],
            perm_imwa: vec![0usize; b],
            delta_eta: vec![0.0f64; b],
            rhs_buf: vec![0.0f64; b],
            w_flat: vec![0.0f64; bb_sz],
            lu_scratch: vec![0.0f64; b],
            original_rhs: vec![0.0f64; b],
        }
    }
}

fn compute_multiblock_alo_chunk(
    input: &MultiBlockAloInput,
    factor: &CertifiedSpdFactor<'_>,
    chunk_start: usize,
    chunk_end: usize,
    scratch: &mut MultiBlockAloScratch,
) -> Result<MultiBlockAloDiagnostics, EstimationError> {
    let b = input.coordinate_designs.len();
    let p_tot = input.penalized_hessian.nrows();
    let chunk_len = chunk_end - chunk_start;

    let mut design_chunks = Vec::with_capacity(b);
    let mut q_blocks = Vec::with_capacity(b);
    for coordinate in 0..b {
        let design_chunk = input.coordinate_designs[coordinate]
            .try_row_chunk(chunk_start..chunk_end)
            .map_err(|reason| EstimationError::InvalidInput(format!(
                "multi-block ALO could not materialize coordinate {coordinate} rows {chunk_start}..{chunk_end}: {reason}"
            )))?;
        if let Some(((row, column), value)) = design_chunk
            .indexed_iter()
            .map(|(index, &value)| (index, value))
            .find(|(_, value)| !value.is_finite())
        {
            return Err(EstimationError::InvalidInput(format!(
                "multi-block ALO coordinate {coordinate} design is non-finite at source row {}, column {column}: {value}",
                chunk_start + row
            )));
        }
        let coefficient_range = input.coordinate_coefficient_ranges[coordinate].clone();
        let mut rhs = Array2::<f64>::zeros((p_tot, chunk_len));
        rhs.slice_mut(s![coefficient_range, ..])
            .assign(&design_chunk.t());
        let (solution, _) = factor.solve_matrix(&rhs).map_err(|error| {
            EstimationError::InvalidInput(format!(
                "multi-block ALO saved-Hessian solve failed for coordinate {coordinate}, rows {chunk_start}..{chunk_end}: {error}"
            ))
        })?;
        design_chunks.push(design_chunk);
        q_blocks.push(solution);
    }

    let mut eta_tilde = Vec::with_capacity(chunk_len);
    let mut leverage = Array1::<f64>::zeros(chunk_len);
    let mut predictive_variance = Vec::with_capacity(chunk_len);
    let mut cook_distance = Array1::<f64>::zeros(chunk_len);

    for local_i in 0..chunk_len {
        let i = chunk_start + local_i;
        let AloRowGeometry {
            nll_score,
            observed_hessian,
            coordinate_values,
        } = alo_row_geometry(input, i)?;
        for (flat, &value) in scratch.w_flat.iter_mut().zip(&observed_hessian) {
            *flat = value;
        }

        // --- Assemble A_i = X_i H⁻¹ X_iᵀ  (B × B), row-major flat. ---
        for a in 0..b {
            let x_a = &design_chunks[a];
            let p_a = x_a.ncols();
            let off_a = input.coordinate_coefficient_ranges[a].start;
            let xa_row = x_a.row(local_i);
            for bb in 0..b {
                let q_bb = &q_blocks[bb];
                let mut dot = 0.0f64;
                for k in 0..p_a {
                    dot += xa_row[k] * q_bb[(off_a + k, local_i)];
                }
                scratch.a_i[a * b + bb] = dot;
            }
        }

        // diag(A_i): the coordinate-wise posterior predictive variance
        // x_dᵀ H⁻¹ x_d (unit dispersion), captured before A_i is consumed by
        // the deletion algebra below. Clamped at zero: A_i is a Gram diagonal
        // of the SPD-certified H⁻¹, so a negative entry is pure roundoff.
        let mut pred_var = Array1::<f64>::zeros(b);
        for d in 0..b {
            pred_var[d] = scratch.a_i[d * b + d].max(0.0);
        }
        predictive_variance.push(pred_var);

        // WA = W_i · A_i (row-major), whose trace is that of H_ii = A_i W_i.
        mat_mul_flat(&scratch.w_flat, &scratch.a_i, &mut scratch.wa, b);
        leverage[local_i] = (0..b).map(|d| scratch.wa[d * b + d]).sum();

        for r in 0..b {
            for c in 0..b {
                let idx = r * b + c;
                let id = if r == c { 1.0 } else { 0.0 };
                scratch.imwa[idx] = id - scratch.wa[idx];
            }
        }

        // A singular frozen-H deletion system is diagnostic information, not a
        // request to alter the estimand with a local ridge. The uncertainty in
        // `I - product` is governed by the magnitudes of the two multiplicands,
        // even when their product cancels the identity almost completely. A
        // tolerance scaled only by the already-cancelled matrix would erase
        // exactly the information needed to recognize unit deletion leverage.
        let imwa_tolerance =
            identity_minus_product_lu_tolerance(&scratch.w_flat, &scratch.a_i, &scratch.wa, b)?;
        if !lu_factor_in_place(&mut scratch.imwa, &mut scratch.perm_imwa, b, imwa_tolerance) {
            return Err(EstimationError::InvalidInput(format!(
                "multi-block ALO deletion system I-WA is singular at row {i}; local pivot allowance {imwa_tolerance:.6e}, leverage trace {:.6e}",
                leverage[local_i]
            )));
        }

        // v_i = (I - W A)⁻¹ s_i  -- solve into rhs_buf.
        for (rhs, &score) in scratch.rhs_buf.iter_mut().zip(&nll_score) {
            *rhs = score;
        }
        if let Err(failure) = solve_identity_minus_product_in_place(
            &scratch.imwa,
            &scratch.perm_imwa,
            &scratch.wa,
            &mut scratch.rhs_buf,
            &mut scratch.lu_scratch,
            &mut scratch.original_rhs,
            imwa_tolerance,
            b,
        ) {
            return Err(EstimationError::InvalidInput(format!(
                "multi-block ALO deletion solve I-WA failed backward-error certification at row {i}: residual {:.6e}, allowance {:.6e}",
                failure.residual_norm, failure.allowance
            )));
        }
        // delta_eta = A_i · v_i
        for r in 0..b {
            let mut acc = 0.0f64;
            let row_off = r * b;
            for k in 0..b {
                acc += scratch.a_i[row_off + k] * scratch.rhs_buf[k];
            }
            scratch.delta_eta[r] = acc;
        }

        let mut corrected = coordinate_values;
        for d in 0..b {
            corrected[d] += scratch.delta_eta[d];
            if !scratch.delta_eta[d].is_finite() || !corrected[d].is_finite() {
                return Err(EstimationError::InvalidInput(format!(
                    "multi-block ALO correction is non-finite at row {i}, coordinate {d}: delta={}, corrected={}",
                    scratch.delta_eta[d], corrected[d]
                )));
            }
        }
        eta_tilde.push(corrected);

        let cook = nll_score
            .iter()
            .zip(&scratch.delta_eta)
            .map(|(score, delta)| score * delta)
            .sum::<f64>()
            .powi(2);
        if !cook.is_finite() {
            return Err(EstimationError::InvalidInput(format!("multi-block ALO Cook influence is non-finite at row {i}: {cook}")));
        }
        cook_distance[local_i] = cook;
    }

    Ok(MultiBlockAloDiagnostics {
        eta_tilde,
        leverage,
        predictive_variance,
        cook_distance,
    })
}

/// B × B row-major matmul: out = a · b.
#[inline]
fn mat_mul_flat(a: &[f64], b_mat: &[f64], out: &mut [f64], b: usize) {
    for r in 0..b {
        let ar = r * b;
        let or = r * b;
        for c in 0..b {
            let mut acc = 0.0f64;
            for k in 0..b {
                acc += a[ar + k] * b_mat[k * b + c];
            }
            out[or + c] = acc;
        }
    }
}

/// Pivot allowance for a row-major `I - left * right` local system.
///
/// The scale is `max(||I-left*right||_inf,
/// 1 + || |left||right| ||_inf)`: the second operand-derived term is the
/// magnitude envelope before cancellation, while the first retains the actual
/// operator scale when it is larger. Forming every product entry takes at most
/// `2B` rounded multiply/add operations and subtracting it from the identity
/// takes one more. The LU term accounts for the division/multiply/subtract chain
/// along at most `B` partial-pivoting elimination stages. The resulting bound
/// cannot collapse merely because `left * right` rounded close to the identity.
fn identity_minus_product_lu_tolerance(
    left: &[f64],
    right: &[f64],
    product: &[f64],
    b: usize,
) -> Result<f64, EstimationError> {
    let expected_len = b.checked_mul(b).ok_or_else(|| EstimationError::InvalidInput(format!(
        "multi-block ALO local deletion dimension B={b} overflows the square matrix size"
    )))?;
    for (name, actual_len) in [
        ("left operand", left.len()),
        ("right operand", right.len()),
        ("precomputed product", product.len()),
    ] {
        if actual_len != expected_len {
            return Err(EstimationError::InvalidInput(format!(
                "multi-block ALO local deletion {name} has length {actual_len}, expected B*B={expected_len} for B={b}"
            )));
        }
    }

    let mut operand_envelope_inf = 0.0_f64;
    let mut system_norm_inf = 0.0_f64;
    for row in 0..b {
        let mut operand_row_envelope = 1.0_f64;
        let mut system_row_norm = 0.0_f64;
        for column in 0..b {
            let mut product_entry_envelope = 0.0_f64;
            for inner in 0..b {
                product_entry_envelope +=
                    left[row * b + inner].abs() * right[inner * b + column].abs();
            }
            operand_row_envelope += product_entry_envelope;
            let identity = if row == column { 1.0 } else { 0.0 };
            system_row_norm += (identity - product[row * b + column]).abs();
        }
        operand_envelope_inf = operand_envelope_inf.max(operand_row_envelope);
        system_norm_inf = system_norm_inf.max(system_row_norm);
    }

    let formation_operations = b.saturating_mul(2).saturating_add(1);
    let elimination_operations = b.saturating_mul(3);
    let backward_error_scale = operand_envelope_inf.max(system_norm_inf);
    Ok(
        (accumulation_growth(formation_operations) + accumulation_growth(elimination_operations))
            * backward_error_scale,
    )
}

/// LU-decompose a B × B row-major matrix in place with partial pivoting and
/// physical row swaps. Returns false if any pivot is within the caller's
/// scale-aware backward-error allowance.
/// On success, `m` holds L (strict lower, unit diag implicit) and U (upper, diag
/// included); `perm[k]` records the original-row index that ended up in physical
/// row k after pivoting.
fn lu_factor_in_place(m: &mut [f64], perm: &mut [usize], b: usize, pivot_tolerance: f64) -> bool {
    for i in 0..b {
        perm[i] = i;
    }
    for col in 0..b {
        // Partial pivot on column `col` over physical rows `[col..b]`.
        let mut max_val = m[col * b + col].abs();
        let mut max_idx = col;
        for row in (col + 1)..b {
            let v = m[row * b + col].abs();
            if v > max_val {
                max_val = v;
                max_idx = row;
            }
        }
        if !max_val.is_finite() || max_val <= pivot_tolerance {
            return false;
        }
        if max_idx != col {
            // Physically swap rows `col` and `max_idx` (full row, all columns).
            for k in 0..b {
                m.swap(col * b + k, max_idx * b + k);
            }
            perm.swap(col, max_idx);
        }
        let pivot = m[col * b + col];
        for row in (col + 1)..b {
            let factor = m[row * b + col] / pivot;
            m[row * b + col] = factor; // store L below diag
            for k in (col + 1)..b {
                let upd = factor * m[col * b + k];
                m[row * b + k] -= upd;
            }
        }
    }
    true
}

/// Solve L U x = P rhs using a previously factored matrix (LU in `m`, perm).
/// Writes the solution back into `rhs`. `scratch` must have length ≥ b.
fn lu_solve_in_place(m: &[f64], perm: &[usize], rhs: &mut [f64], scratch: &mut [f64], b: usize) {
    // Forward substitution Ly = P rhs (L is unit-diag, strict lower of m).
    let y = &mut scratch[..b];
    for row in 0..b {
        let mut s = rhs[perm[row]];
        for k in 0..row {
            s -= m[row * b + k] * y[k];
        }
        y[row] = s;
    }
    // Back substitution U x = y.  Write into rhs[].
    for row in (0..b).rev() {
        let mut s = y[row];
        for k in (row + 1)..b {
            s -= m[row * b + k] * rhs[k];
        }
        rhs[row] = s / m[row * b + row];
    }
}

#[derive(Clone, Copy, Debug)]
struct LocalSolveResidualFailure {
    residual_norm: f64,
    allowance: f64,
}

/// Solve a factored `I - product` system and certify the result against the
/// unfactored operator. The residual allowance contains both the uncertainty in
/// forming the operator and the operation-count-derived error from LU,
/// triangular substitution, and residual evaluation. This is a backward-error
/// certificate, so a well-resolved but ill-conditioned system remains valid;
/// only a solve unsupported by its own arithmetic is refused.
fn solve_identity_minus_product_in_place(
    lu: &[f64],
    permutation: &[usize],
    product: &[f64],
    rhs: &mut [f64],
    lu_scratch: &mut [f64],
    original_rhs: &mut [f64],
    operator_error_bound: f64,
    b: usize,
) -> Result<(), LocalSolveResidualFailure> {
    original_rhs[..b].copy_from_slice(&rhs[..b]);
    lu_solve_in_place(lu, permutation, rhs, lu_scratch, b);

    let rhs_norm = original_rhs[..b]
        .iter()
        .fold(0.0_f64, |norm, value| norm.max(value.abs()));
    let solution_norm = rhs[..b]
        .iter()
        .fold(0.0_f64, |norm, value| norm.max(value.abs()));
    let mut system_norm = 0.0_f64;
    let mut residual_norm = 0.0_f64;
    for row in 0..b {
        let mut row_norm = 0.0_f64;
        let mut residual = original_rhs[row];
        for column in 0..b {
            let identity = if row == column { 1.0 } else { 0.0 };
            let matrix_entry = identity - product[row * b + column];
            row_norm += matrix_entry.abs();
            residual -= matrix_entry * rhs[column];
        }
        system_norm = system_norm.max(row_norm);
        residual_norm = residual_norm.max(residual.abs());
    }

    // Per dimension: at most 3B factorization operations on a surviving entry,
    // 2B in each triangular substitution, and 3B to reconstruct/evaluate the
    // residual from `I - product`.
    let certification_operations = b.saturating_mul(10);
    let arithmetic_scale = system_norm * solution_norm + rhs_norm;
    let allowance = accumulation_growth(certification_operations) * arithmetic_scale
        + operator_error_bound * solution_norm;
    if rhs[..b].iter().any(|value| !value.is_finite())
        || !residual_norm.is_finite()
        || !allowance.is_finite()
        || residual_norm > allowance
    {
        Err(LocalSolveResidualFailure {
            residual_norm,
            allowance,
        })
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AloRowGeometry, MultiBlockAloInput, accumulation_growth, compute_multiblock_alo,
        identity_minus_product_lu_tolerance, lu_factor_in_place, mat_mul_flat,
    };
    use gam_linalg::matrix::DesignMatrix;
    use ndarray::{Array1, Array2};

    fn local_identity_minus_product_is_factorable(left: &[f64], right: &[f64], b: usize) -> bool {
        let mut product = vec![0.0; b * b];
        mat_mul_flat(left, right, &mut product, b);
        let mut system = vec![0.0; b * b];
        for row in 0..b {
            for column in 0..b {
                let identity = if row == column { 1.0 } else { 0.0 };
                system[row * b + column] = identity - product[row * b + column];
            }
        }
        let tolerance = identity_minus_product_lu_tolerance(left, right, &product, b)
            .expect("test matrices satisfy the B-by-B local deletion contract");
        let mut permutation = vec![0; b];
        lu_factor_in_place(&mut system, &mut permutation, b, tolerance)
    }

    #[test]
    fn multiblock_b1_matches_scalar_leverage() {
        // With B=1 the multi-block formula should reduce to the scalar case.
        // H_ii = x_i^T H^{-1} x_i * w_i  (scalar).
        let n = 3;
        let p = 2;
        let x = Array2::from_shape_vec((n, p), vec![1.0, 0.5, 0.8, -0.3, 0.2, 1.1]).unwrap();
        // H = X'WX + I (simple regularisation).
        let w = [1.0, 2.0, 0.5];
        let mut h = Array2::<f64>::eye(p);
        for i in 0..n {
            for r in 0..p {
                for c in 0..p {
                    h[(r, c)] += w[i] * x[(i, r)] * x[(i, c)];
                }
            }
        }
        // Invert H (2x2).
        let det = h[(0, 0)] * h[(1, 1)] - h[(0, 1)] * h[(1, 0)];
        let mut h_inv = Array2::<f64>::zeros((p, p));
        h_inv[(0, 0)] = h[(1, 1)] / det;
        h_inv[(1, 1)] = h[(0, 0)] / det;
        h_inv[(0, 1)] = -h[(0, 1)] / det;
        h_inv[(1, 0)] = -h[(1, 0)] / det;

        // Scalar leverages: a_ii = w_i * x_i^T H^{-1} x_i
        let mut scalar_lev = vec![0.0f64; n];
        for i in 0..n {
            let mut xhx = 0.0;
            for r in 0..p {
                for c in 0..p {
                    xhx += x[(i, r)] * h_inv[(r, c)] * x[(i, c)];
                }
            }
            scalar_lev[i] = w[i] * xhx;
        }

        let coordinate_designs = vec![DesignMatrix::from(x.clone())];
        let coordinate_coefficient_ranges = vec![0..p];
        let input = MultiBlockAloInput {
            n_obs: n,
            coordinate_designs: &coordinate_designs,
            coordinate_coefficient_ranges: &coordinate_coefficient_ranges,
            penalized_hessian: &h,
            row: &|i| {
                Ok(AloRowGeometry {
                    nll_score: Array1::from_elem(1, 0.1),
                    observed_hessian: Array2::from_elem((1, 1), w[i]),
                    coordinate_values: Array1::from_elem(1, i as f64),
                })
            },
        };

        let result = compute_multiblock_alo(&input).unwrap();
        for i in 0..n {
            assert!(
                (result.leverage[i] - scalar_lev[i]).abs() < 1e-10,
                "leverage mismatch at i={}: got {}, expected {}",
                i,
                result.leverage[i],
                scalar_lev[i]
            );
        }
    }

    #[test]
    fn multiblock_b2_matches_closed_form_with_cross_geometry() {
        // A one-row B=2 identity-Jacobian fixture pins every matrix ordering:
        // A=H^-1, M=I-WA, delta=A M^-1 s, leverage=tr(AW). Diagonal-only code
        // cannot pass this fixture. Both coordinates address the same full
        // parameter range, exercising the shared-coefficient contract used by
        // survival and latent rows.
        let coordinate_designs = vec![
            DesignMatrix::from(Array2::from_shape_vec((1, 2), vec![1.0, 0.0]).unwrap()),
            DesignMatrix::from(Array2::from_shape_vec((1, 2), vec![0.0, 1.0]).unwrap()),
        ];
        let coordinate_coefficient_ranges = vec![0..2, 0..2];
        let h = Array2::from_shape_vec((2, 2), vec![2.0, 0.25, 0.25, 3.0]).unwrap();
        let w = Array2::from_shape_vec((2, 2), vec![0.2, 0.05, 0.05, 0.3]).unwrap();
        let row = AloRowGeometry {
            nll_score: Array1::from_vec(vec![0.4, -0.2]),
            observed_hessian: w.clone(),
            coordinate_values: Array1::from_vec(vec![1.0, -0.5]),
        };
        let input = MultiBlockAloInput {
            n_obs: 1,
            coordinate_designs: &coordinate_designs,
            coordinate_coefficient_ranges: &coordinate_coefficient_ranges,
            penalized_hessian: &h,
            row: &|_| Ok(row.clone()),
        };

        let det_h = h[[0, 0]] * h[[1, 1]] - h[[0, 1]] * h[[1, 0]];
        let a = Array2::from_shape_vec(
            (2, 2),
            vec![
                h[[1, 1]] / det_h,
                -h[[0, 1]] / det_h,
                -h[[1, 0]] / det_h,
                h[[0, 0]] / det_h,
            ],
        )
        .unwrap();
        let m = Array2::<f64>::eye(2) - w.dot(&a);
        let det_m = m[[0, 0]] * m[[1, 1]] - m[[0, 1]] * m[[1, 0]];
        let m_inv = Array2::from_shape_vec(
            (2, 2),
            vec![
                m[[1, 1]] / det_m,
                -m[[0, 1]] / det_m,
                -m[[1, 0]] / det_m,
                m[[0, 0]] / det_m,
            ],
        )
        .unwrap();
        let delta = a.dot(&m_inv.dot(&row.nll_score));
        let expected_eta = &row.coordinate_values + &delta;
        let expected_leverage = (a.dot(&w)).diag().sum();
        let expected_cook = delta.dot(&row.nll_score).powi(2);

        let result = compute_multiblock_alo(&input).expect("B=2 closed-form ALO");
        for coordinate in 0..2 {
            assert!((result.eta_tilde[0][coordinate] - expected_eta[coordinate]).abs() < 2e-12);
            assert!(
                (result.predictive_variance[0][coordinate] - a[[coordinate, coordinate]]).abs()
                    < 2e-12
            );
        }
        assert!((result.leverage[0] - expected_leverage).abs() < 2e-12);
        assert!((result.cook_distance[0] - expected_cook).abs() < 2e-12);
    }

    /// One unit in the last place between the halves once refused the whole model. A larger gap is no
    /// rounding.
    #[test]
    fn the_halves_of_a_row_hessian_may_differ_by_their_rounding() {
        let coordinate_designs = [(); 2].map(|()| DesignMatrix::from(Array2::ones((1, 1))));
        let penalized_hessian = Array2::eye(2);
        let leverage_with = |lower: f64| {
            let found = compute_multiblock_alo(&MultiBlockAloInput {
                n_obs: 1,
                coordinate_designs: &coordinate_designs,
                coordinate_coefficient_ranges: &[0..1, 1..2],
                penalized_hessian: &penalized_hessian,
                row: &|_| {
                    Ok(AloRowGeometry {
                        nll_score: Array1::from_vec(vec![0.2, -0.1]),
                        observed_hessian: ndarray::array![[0.3, 0.1], [lower, 0.2]],
                        coordinate_values: Array1::zeros(2),
                    })
                },
            });
            found.map(|found| found.leverage[0])
        };
        for lower in [0.1, 0.1_f64.next_up()] {
            // The precision is the identity, so the leverage is the trace of the Hessian.
            let leverage = leverage_with(lower).expect("the leave-one-out shortcut");
            assert!((leverage - 0.5).abs() < 1e-15);
        }
        let error = leverage_with(0.1 + 1e-6).expect_err("another second derivative");
        assert!(error.to_string().contains("the two halves of the Hessian differ"), "{error}");
    }

    #[test]
    fn multiblock_singular_weight_still_corrects() {
        // When W_i = 0 (singular), the W_i⁻¹-free formula still works:
        // (I - W_i A_i)⁻¹ = I, so Δη = A_i s_i.
        // A_i = x H⁻¹ xᵀ = 1.0² + 0.5² = 1.25 (scalar, B=1).
        let n = 1;
        let p = 2;
        let x = Array2::from_shape_vec((1, p), vec![1.0, 0.5]).unwrap();
        let h = Array2::eye(p);
        let coordinate_designs = vec![DesignMatrix::from(x.clone())];
        let coordinate_coefficient_ranges = vec![0..p];
        let input = MultiBlockAloInput {
            n_obs: n,
            coordinate_designs: &coordinate_designs,
            coordinate_coefficient_ranges: &coordinate_coefficient_ranges,
            penalized_hessian: &h,
            row: &|_| {
                Ok(AloRowGeometry {
                    nll_score: Array1::from_elem(1, 1.0),
                    observed_hessian: Array2::zeros((1, 1)),
                    coordinate_values: Array1::from_elem(1, std::f64::consts::PI),
                })
            },
        };
        let result = compute_multiblock_alo(&input).unwrap();
        // Δη = A_i * s_i = 1.25 * 1.0 = 1.25
        let expected = std::f64::consts::PI + 1.25;
        assert!(
            (result.eta_tilde[0][0] - expected).abs() < 1e-12,
            "expected {}, got {}",
            expected,
            result.eta_tilde[0][0]
        );
        assert!((result.cook_distance[0] - 1.25 * 1.25).abs() < 1e-12);
    }

    #[test]
    fn multiblock_unit_leverage_refuses_instead_of_changing_estimand() {
        let coordinate_designs = vec![DesignMatrix::from(Array2::from_elem((1, 1), 1.0))];
        let coordinate_coefficient_ranges = vec![0..1];
        let h = Array2::from_elem((1, 1), 2.0);
        let input = MultiBlockAloInput {
            n_obs: 1,
            coordinate_designs: &coordinate_designs,
            coordinate_coefficient_ranges: &coordinate_coefficient_ranges,
            penalized_hessian: &h,
            row: &|_| {
                Ok(AloRowGeometry {
                    nll_score: Array1::from_elem(1, 0.4),
                    observed_hessian: Array2::from_elem((1, 1), 2.0),
                    coordinate_values: Array1::from_elem(1, 1.0),
                })
            },
        };
        let error = compute_multiblock_alo(&input)
            .expect_err("unit deletion leverage must be reported as singular");
        assert!(
            error
                .to_string()
                .contains("deletion system I-WA is singular")
        );
    }

    #[test]
    fn multiblock_b2_identity_cancellation_is_numerically_singular() {
        // The stored operands differ from an exact inverse pair by one ulp, so
        // the formed diagonal of I-WA is nonzero but smaller than the error in
        // forming the product. Scaling by ||I-WA|| alone would accept it.
        let above_two = f64::from_bits(2.0_f64.to_bits() + 1);
        let w = [above_two, 0.0, 0.0, above_two];
        let a = [0.5, 0.0, 0.0, 0.5];
        assert!(!local_identity_minus_product_is_factorable(&w, &a, 2));
        assert!(!local_identity_minus_product_is_factorable(&a, &w, 2));
    }

    #[test]
    fn multiblock_b2_safely_near_singular_deletion_is_accepted() {
        // This system is ill-conditioned, but its smallest pivot is sqrt(eps),
        // well outside the O(eps) formation uncertainty of its operands.
        let gap = f64::EPSILON.sqrt();
        let identity = [1.0, 0.0, 0.0, 1.0];
        let product_operand = [1.0 - gap, 0.0, 0.0, 0.5];
        assert!(local_identity_minus_product_is_factorable(
            &identity,
            &product_operand,
            2
        ));
        assert!(local_identity_minus_product_is_factorable(
            &product_operand,
            &identity,
            2
        ));
    }

    #[test]
    fn multiblock_trace_one_but_invertible_deletion_is_not_refused() {
        // tr(AW)=1 is only a scalar summary. Here I-AW has eigenvalues 3/4 and
        // 1/4, so a leverage gate would reject a perfectly regular exact solve.
        let coordinate_designs = vec![
            DesignMatrix::from(Array2::from_shape_vec((1, 2), vec![1.0, 0.0]).unwrap()),
            DesignMatrix::from(Array2::from_shape_vec((1, 2), vec![0.0, 1.0]).unwrap()),
        ];
        let coordinate_coefficient_ranges = vec![0..2, 0..2];
        let penalized_hessian = Array2::<f64>::eye(2);
        let input = MultiBlockAloInput {
            n_obs: 1,
            coordinate_designs: &coordinate_designs,
            coordinate_coefficient_ranges: &coordinate_coefficient_ranges,
            penalized_hessian: &penalized_hessian,
            row: &|_| {
                Ok(AloRowGeometry {
                    nll_score: Array1::from_vec(vec![0.75, -0.25]),
                    observed_hessian: Array2::from_diag(&Array1::from_vec(vec![0.25, 0.75])),
                    coordinate_values: Array1::zeros(2),
                })
            },
        };

        let result = compute_multiblock_alo(&input)
            .expect("trace-one but invertible deletion system must be solved exactly");
        let roundoff = accumulation_growth(16);
        assert!((result.leverage[0] - 1.0).abs() <= roundoff);
        assert!((result.eta_tilde[0][0] - 1.0).abs() <= roundoff);
        assert!((result.eta_tilde[0][1] + 1.0).abs() <= roundoff);
    }
}
