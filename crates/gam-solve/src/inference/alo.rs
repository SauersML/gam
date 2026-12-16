use crate::estimate::EstimationError;
use gam_linalg::matrix::{DesignMatrix, symmetrize_in_place};
use gam_linalg::roundoff::{SymmetricAssembly, accumulation_growth};
use gam_linalg::utils::{
    CertifiedSpdFactor, certified_spd_factorize, validate_finite_symmetric_matrix,
};
use ndarray::{Array1, Array2, Axis, s};
use std::ops::Range;

/// Approximate leave-one-out diagnostics of a model with B local coordinates in each row.
#[derive(Debug, Clone)]
pub struct MultiBlockAloDiagnostics {
    /// Corrected linear predictors η̃^{(-i)} for each observation.
    /// Outer length = n_obs, inner length = B.
    pub eta_tilde: Vec<Array1<f64>>,
    /// Per-observation leverage tr(H_ii) where H_ii is the B×B hat-matrix block.
    pub leverage: Array1<f64>,
    /// Posterior variance of each fitted coordinate, `diag(A_i) = x_{d,i}ᵀ V x_{d,i}`, at unit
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

/// The posterior law of the coefficients that a row is deleted from.
#[derive(Clone, Copy)]
pub enum AloPosterior<'a> {
    /// `N(β̂, H⁻¹)`, by the exact unscaled penalized Hessian `H`. It is factored once, and `H⁻¹` is
    /// never formed.
    Precision(&'a Array2<f64>),
    /// A law of another shape, such as a normal truncated to a fit's constraints, by its covariance
    /// at unit dispersion. The coordinate values of the rows are then its means.
    Covariance(&'a Array2<f64>),
}

impl<'a> AloPosterior<'a> {
    fn matrix(self) -> &'a Array2<f64> {
        match self {
            Self::Precision(matrix) | Self::Covariance(matrix) => matrix,
        }
    }
}

/// The coefficient covariance `V` as the kernel applies it.
enum CoefficientCovariance<'a> {
    Factored(CertifiedSpdFactor<'a>),
    Dense(&'a Array2<f64>),
}

impl CoefficientCovariance<'_> {
    /// `V·X_bᵀ` for the rows `design` of a coordinate that reads `range` of the `p_tot`
    /// coefficients.
    fn times_rows(
        &self,
        design: &Array2<f64>,
        range: Range<usize>,
        p_tot: usize,
    ) -> Result<Array2<f64>, String> {
        match self {
            Self::Dense(covariance) => Ok(covariance.slice(s![.., range]).dot(&design.t())),
            Self::Factored(factor) => {
                let mut rhs = Array2::<f64>::zeros((p_tot, design.nrows()));
                rhs.slice_mut(s![range, ..]).assign(&design.t());
                let (solution, _) = factor.solve_matrix(&rhs).map_err(|error| error.to_string())?;
                Ok(solution)
            }
        }
    }
}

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
///
/// The same correction moves the mean of any posterior law of the coefficients to first order in
/// the row, with the covariance `V` of that law in place of `H⁻¹`. A constrained fit reports the mean
/// of a truncated normal, and `H⁻¹` would move it across the constraints that hold it.
///
/// Where `H − X_iᵀ W_i X_i` is not positive definite, the quadratic has no minimum without the row,
/// and the diagnostics are refused. A row's leverage alone does not show it when B > 1.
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
    /// The coefficient posterior, a p_tot × p_tot matrix.
    pub posterior: AloPosterior<'a>,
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
/// (`Q_b = V·X_bᵀ` for a law given by its covariance), where x_{a,i} is the i-th
/// row of coordinate-design a. This turns the per-
/// observation work from O(B · p_tot²) into O(B² · p_tot), and the
/// solve stays bounded without forming a dense inverse or an n × p_tot panel.
pub fn compute_multiblock_alo(
    input: &MultiBlockAloInput,
) -> Result<MultiBlockAloDiagnostics, EstimationError> {
    use rayon::prelude::*;

    let n = input.n_obs;
    let b = input.coordinate_designs.len();
    let p_tot = input.posterior.matrix().nrows();
    validate_multiblock_alo_input(input)?;
    let covariance = match input.posterior {
        AloPosterior::Covariance(covariance) => CoefficientCovariance::Dense(covariance),
        // Saved Hessian of unknown producer: each entry of Σ_i J_iᵀ W_i J_i sums
        // `n · b²` row-and-coordinate products, plus a penalty whose root has at
        // most `p_tot` rows.
        AloPosterior::Precision(penalized_hessian) => certified_spd_factorize(
            penalized_hessian,
            SymmetricAssembly::penalized_gram(n.saturating_mul(b).saturating_mul(b), p_tot),
            "multi-block ALO penalized Hessian",
        )
        .map(CoefficientCovariance::Factored)
        .map_err(|error| EstimationError::InvalidInput(format!(
            "multi-block ALO requires an unperturbed positive-definite saved penalized Hessian: {error}"
        )))?,
    };

    let (chunk_size, max_concurrent_chunks) = multiblock_alo_parallel_plan(p_tot, b, n);
    let chunk_starts: Vec<usize> = (0..n).step_by(chunk_size).collect();

    // The Q panels are bounded by the parallel chunk size and by wave-level
    // concurrency, so at most roughly one global memory budget worth of
    // p_total × chunk_len panels can be live across workers.
    let mut diagnostics = MultiBlockAloDiagnostics {
        eta_tilde: Vec::with_capacity(n),
        leverage: Array1::zeros(n),
        predictive_variance: Vec::with_capacity(n),
        cook_distance: Array1::zeros(n),
    };
    for chunk_wave in chunk_starts.chunks(max_concurrent_chunks) {
        let wave = chunk_wave
            .par_iter()
            .map(|&start| {
                compute_multiblock_alo_chunk(input, &covariance, start, (start + chunk_size).min(n))
            })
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
    let matrix = input.posterior.matrix();
    let p_tot = matrix.nrows();
    if matrix.ncols() != p_tot || p_tot == 0 || matrix.iter().any(|value| !value.is_finite()) {
        return Err(EstimationError::InvalidInput(format!(
            "multi-block ALO needs a finite, non-empty and square matrix of the coefficient \
             posterior; got {}x{}",
            matrix.nrows(),
            matrix.ncols()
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
                "multi-block ALO coordinate {coordinate} design has {} columns but parameter range {}..{} has length {} of {p_tot} coefficients",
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

fn compute_multiblock_alo_chunk(
    input: &MultiBlockAloInput,
    covariance: &CoefficientCovariance<'_>,
    chunk_start: usize,
    chunk_end: usize,
) -> Result<MultiBlockAloDiagnostics, EstimationError> {
    let b = input.coordinate_designs.len();
    let p_tot = input.posterior.matrix().nrows();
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
        let products = covariance.times_rows(&design_chunk, coefficient_range, p_tot).map_err(|error| {
            EstimationError::InvalidInput(format!(
                "multi-block ALO saved-Hessian solve failed for coordinate {coordinate}, rows {chunk_start}..{chunk_end}: {error}"
            ))
        })?;
        design_chunks.push(design_chunk);
        q_blocks.push(products);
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
        // A_i = X_i V X_iᵀ, whose diagonal is the posterior variance of the coordinates.
        let gram = Array2::from_shape_fn((b, b), |(row, column)| {
            let coefficients = input.coordinate_coefficient_ranges[row].clone();
            let design = design_chunks[row].row(local_i);
            design.dot(&q_blocks[column].slice(s![coefficients, local_i]))
        });
        predictive_variance.push(gram.diag().mapv(|value| value.max(0.0)));
        let Some((shift, trace)) = delete_row(&gram, &observed_hessian, &nll_score, p_tot) else {
            return Err(EstimationError::InvalidInput(format!(
                "leave-one-out diagnostics: without row {i} the quadratic approximation of the fit \
                 has no minimum (leverage {:.6})",
                gram.dot(&observed_hessian).diag().sum()
            )));
        };
        leverage[local_i] = trace;

        let mut corrected = coordinate_values;
        for d in 0..b {
            corrected[d] += shift[d];
            if !corrected[d].is_finite() {
                return Err(EstimationError::InvalidInput(format!(
                    "multi-block ALO correction is non-finite at row {i}, coordinate {d}: delta={}, corrected={}",
                    shift[d], corrected[d]
                )));
            }
        }
        eta_tilde.push(corrected);

        let cook = nll_score.dot(&shift).powi(2);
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

/// `A·(I − W·A)⁻¹·s` and the leverage `tr(W·A)` of a row with the Gram `A = X_i·V·X_iᵀ`, the
/// observed Hessian `W` and the score `s`. The entries of `A` are sums of `terms` products.
///
/// With `A = L·Lᵀ` the shift is `L·C⁻¹·Lᵀ·s` for the symmetric `C = I − Lᵀ·W·L`, which is positive
/// definite exactly where `V⁻¹ − X_iᵀ·W·X_i` is. `None` where it is not, or not by more than the
/// rounding of its terms: the point the formula gives is then a saddle.
fn delete_row(
    gram: &Array2<f64>,
    hessian: &Array2<f64>,
    score: &Array1<f64>,
    terms: usize,
) -> Option<(Array1<f64>, f64)> {
    let size = score.len();
    // Two coordinates can read the same design row, so `A` may be singular.
    let growth = accumulation_growth(terms + 5 * size + 2);
    let root = lower_root(gram, |column| growth * gram[[column, column]]);
    let taken = root.t().dot(&hessian.dot(&root));
    let largest = root.mapv(f64::abs);
    let largest = largest.t().dot(&hessian.mapv(f64::abs).dot(&largest)).sum_axis(Axis(1));
    let rounding = growth * (1.0 + largest.fold(0.0_f64, |most, &sum| most.max(sum)));
    let system = lower_root(&(Array2::<f64>::eye(size) - &taken), |_| rounding);
    if !system.diag().iter().all(|&pivot| pivot > 0.0) {
        return None;
    }
    let mut solved = root.t().dot(score);
    for i in 0..size {
        let known = system.slice(s![i, ..i]).dot(&solved.slice(s![..i]));
        solved[i] = (solved[i] - known) / system[[i, i]];
    }
    for i in (0..size).rev() {
        let known = system.slice(s![i + 1.., i]).dot(&solved.slice(s![i + 1..]));
        solved[i] = (solved[i] - known) / system[[i, i]];
    }
    Some((root.dot(&solved), taken.diag().sum()))
}

/// The lower triangular `L` with `L·Lᵀ = matrix`, read from the lower triangle. A pivot that is not
/// above its `floor` is zero, with the column under it.
fn lower_root(matrix: &Array2<f64>, floor: impl Fn(usize) -> f64) -> Array2<f64> {
    let mut root = Array2::<f64>::zeros(matrix.dim());
    for column in 0..matrix.ncols() {
        let left = |root: &Array2<f64>, row: usize| {
            let known = root.slice(s![row, ..column]).dot(&root.slice(s![column, ..column]));
            matrix[[row, column]] - known
        };
        let pivot = left(&root, column);
        if pivot > floor(column) {
            for row in column..matrix.nrows() {
                root[[row, column]] = left(&root, row) / pivot.sqrt();
            }
        }
    }
    root
}

#[cfg(test)]
mod tests {
    use super::{
        AloPosterior, AloRowGeometry, MultiBlockAloInput, accumulation_growth,
        compute_multiblock_alo, delete_row,
    };
    use gam_linalg::matrix::DesignMatrix;
    use gam_math::probability::{normal_cdf, normal_pdf};
    use ndarray::{Array1, Array2, array};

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
            posterior: AloPosterior::Precision(&h),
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
            posterior: AloPosterior::Precision(&h),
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

    /// The posterior mean of a location that must not be negative, without one of its rows, against
    /// the exact answer. The covariance of the truncated law finds it; the inverse Hessian moves the
    /// mean further than leaving it alone would.
    #[test]
    fn a_truncated_law_loses_a_row_through_its_own_covariance() {
        let n = 12_usize;
        let y = Array1::from_shape_fn(n, |k| 0.8 * (5.0 * k as f64 + 1.0).sin() - 0.2);
        // The mean and the variance of `N(total/rows, 1/rows)` on `[0, ∞)`.
        let law = |total: f64, rows: f64| {
            let deviation = rows.sqrt().recip();
            let bound = -total * deviation;
            let ratio = normal_pdf(bound) / normal_cdf(-bound);
            let mean = total / rows + deviation * ratio;
            (mean, (1.0 + bound * ratio - ratio * ratio) / rows)
        };
        let (mean, variance) = law(y.sum(), n as f64);
        let exact = y.mapv(|y_i| law(y.sum() - y_i, n as f64 - 1.0).0);
        let furthest = |found: &Array1<f64>| {
            found.iter().zip(&exact).fold(0.0_f64, |most, (a, b)| most.max((a - b).abs()))
        };
        let designs = [DesignMatrix::from(Array2::ones((n, 1)))];
        let error = |posterior: AloPosterior<'_>| {
            let found = compute_multiblock_alo(&MultiBlockAloInput {
                n_obs: n,
                coordinate_designs: &designs,
                coordinate_coefficient_ranges: &[0..1],
                posterior,
                row: &|i| {
                    Ok(AloRowGeometry {
                        nll_score: array![mean - y[i]],
                        observed_hessian: array![[1.0]],
                        coordinate_values: array![mean],
                    })
                },
            })
            .expect("the leave-one-out shortcut");
            furthest(&found.eta_tilde.iter().map(|eta| eta[0]).collect())
        };
        let shift = furthest(&Array1::from_elem(n, mean));
        let truncated = error(AloPosterior::Covariance(&array![[variance]]));
        let ambient = error(AloPosterior::Precision(&array![[n as f64]]));
        assert!(truncated < 0.25 * shift, "{truncated} of a shift of {shift}");
        assert!(ambient > shift, "{ambient} for a shift of {shift}");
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
                posterior: AloPosterior::Precision(&penalized_hessian),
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
            posterior: AloPosterior::Precision(&h),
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
            posterior: AloPosterior::Precision(&h),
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
                .contains("without row 0 the quadratic approximation of the fit has no minimum")
        );
    }

    /// The fit without a row keeps a minimum only while every eigenvalue of `W·A` is below one. Its
    /// trace does not show that, nor does the sign of the determinant.
    #[test]
    fn a_deletion_that_leaves_no_minimum_is_refused() {
        let score = array![0.3, -0.2];
        let served = |weights: [f64; 2]| {
            delete_row(&Array2::eye(2), &Array2::from_diag(&array![weights[0], weights[1]]), &score, 2)
        };
        assert!(served([1.5, -2.0]).is_none());
        assert!(served([1.5, 1.5]).is_none());
        // One unit in the last place from a unit eigenvalue is its rounding. Half the digits are not.
        assert!(served([1.0_f64.next_up(), 0.5]).is_none());
        assert!(served([1.0_f64.next_down(), 0.5]).is_none());
        assert!(served([1.0 - f64::EPSILON.sqrt(), 0.5]).is_some());
        let (shift, leverage) = served([0.5, -2.0]).expect("a minimum");
        assert!((shift[0] - 0.6).abs() < 1e-15 && (shift[1] + 0.2 / 3.0).abs() < 1e-15);
        assert!((leverage + 1.5).abs() < 1e-15);
    }

    /// Two coordinates on one design row move together, by what one coordinate with their summed
    /// weights and scores would.
    #[test]
    fn coordinates_that_share_a_design_row_are_deleted_as_one() {
        let hessian = array![[0.4, 0.1], [0.1, 0.3]];
        let (shift, leverage) =
            delete_row(&Array2::from_elem((2, 2), 0.5), &hessian, &array![0.7, -0.1], 2)
                .expect("a minimum");
        let expected = 0.5 * 0.6 / (1.0 - 0.5 * 0.9);
        assert!(shift.iter().all(|found| (found - expected).abs() < 1e-15), "{shift}");
        assert!((leverage - 0.45).abs() < 1e-15);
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
            posterior: AloPosterior::Precision(&penalized_hessian),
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
