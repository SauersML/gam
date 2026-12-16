//! The Newton / penalized-least-squares step: ridge positive-definiteness rescue,
//! dense/sparse/implicit Newton-direction solves, bound- and linear-constraint
//! active-set KKT machinery, and the soft-acceptance progress test.

use super::*;

/// Compute the Firth working-response diagnostics and the exact Jeffreys
/// coefficient Hessian from one cached β-independent design factor.
///
/// The inner objective is `data + penalty - Φ`, so its Newton curvature is
/// `H₀ - HΦ`, not the Fisher-scoring surrogate `H₀`.  Building the full
/// β-dependent operator here shares the reduced Fisher inverse, leverage, and
/// Hadamard-Gram contraction between the Jeffreys score and `HΦ`; the expensive
/// design Gram/eigenspace remains cached in `factor` (#1575).
///
/// The third output is the per-row linear-predictor score of the Jeffreys term,
/// `∂Φ/∂η_i = ½ w'_i h_diag_i`, so `∂Φ/∂β = Xᵀ(∂Φ/∂η)`. With fixed prior
/// weights `a_i` the operator's `h_diag_i = a_i x_iᵀ I⁻¹ x_i` already carries
/// `a_i` (its reduced design is `A^{1/2} X Q`), so this score carries each prior
/// weight exactly once. It is returned as a score rather than as a
/// working-response shift because the shift that reproduces it depends on the
/// caller's score weights (see the Firth block of the PIRLS working update).
pub(super) fn jeffreys_pirls_diagnostics_and_hessian_from_factor(
    factor: &FirthDesignFactor,
    link: &InverseLink,
    eta: ArrayView1<f64>,
) -> Result<(Array1<f64>, f64, Array1<f64>, Array2<f64>), EstimationError> {
    let op = FirthDenseOperator::build_from_design_factor(factor, link, &eta.to_owned())?;
    let hat_diag = &op.w * &op.h_diag;
    let eta_score = 0.5 * (&op.w1 * &op.h_diag);
    let diag_term = gam_linalg::faer_ndarray::fast_xt_diag_x(
        &op.x_dense,
        &(&op.w2 * &op.h_diag),
    );
    let bpb = gam_linalg::faer_ndarray::fast_atb(&op.b_base, &op.p_b_base);
    let mut hphi = 0.5 * (diag_term - bpb);
    gam_linalg::matrix::symmetrize_in_place(&mut hphi);
    if !hphi.iter().all(|value| value.is_finite()) {
        crate::bail_invalid_estim!("Firth/Jeffreys coefficient Hessian is non-finite");
    }
    Ok((hat_diag, op.jeffreys_logdet(), eta_score, hphi))
}

pub(crate) fn certify_positive_semidefinite_hessian(
    hess: &Array2<f64>,
    label: &str,
) -> Result<(), EstimationError> {
    // A non-finite assembly is a different defect class from indefiniteness
    // (and eigh of a NaN-carrying triangle can report arbitrary "positive"
    // spectra); name it precisely instead of letting it masquerade as a
    // not-positive-definite refusal (#2316 triage).
    if !hess.iter().all(|value| value.is_finite()) {
        crate::bail_invalid_estim!(
            "{label}: assembled Hessian contains non-finite entries; refusing to factor"
        );
    }

    // NO STABILIZATION RIDGE (#2901 V22, SPEC rules 5 and 23). This selector once
    // added δ only when a bare factorization failed, which made δ a function of ρ
    // through a Cholesky-success predicate and moved the #1575 cost by
    // `0.5·ln(1e8)` between neighbouring ρ (#2519). Then it added a fixed δ = 1e-8
    // at every ρ and charged `δ‖β‖²` in the objective. That was continuous in ρ,
    // but it put a coefficient-space ridge and a magic constant into the REML
    // criterion. δ is now zero on every path: H stays exactly `XᵀWX + S_λ` and
    // nothing here alters it, so the criterion is continuous in ρ because nothing
    // is added to it.
    //
    // A positive-definite H is accepted as it is. A positive-semidefinite H whose
    // smallest eigenvalue lies inside its own rounding band `p·ε·‖H‖₂` is also
    // accepted unmodified: its near-null directions are numerically unidentified,
    // and the Newton step is taken on `descent_curvature`'s Gill–Murray
    // modification under LM damping. Only a materially indefinite H is refused
    // (#2657).
    if hess.cholesky(Side::Lower).is_ok() {
        return Ok(());
    }
    let Ok((evals, _)) = hess.eigh(Side::Lower) else {
        return Err(EstimationError::HessianNotPositiveDefinite {
            min_eigenvalue: f64::NEG_INFINITY,
        });
    };
    let spectral_radius = evals
        .iter()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    let rounding_band = f64::EPSILON * hess.nrows() as f64 * spectral_radius;
    let min_eig = evals.iter().fold(f64::INFINITY, |acc, &value| acc.min(value));
    if min_eig >= -rounding_band {
        return Ok(());
    }
    Err(EstimationError::HessianNotPositiveDefinite {
        min_eigenvalue: min_eig,
    })
}

/// The curvature a Newton DESCENT direction is taken from: the exact Hessian
/// wherever it is positive definite (a strict Cholesky decides), and otherwise
/// its Gill–Murray modification — every eigenvalue below the curvature the
/// objective's values can resolve, `√ε·‖H‖₂`, raised to that floor.
///
/// A symmetric solve does not know it is minimising: on an indefinite matrix
/// the LLᵀ → LDLᵀ → LBLᵀ fallback returns the exact SADDLE step, the
/// unperturbed-system certificate below passes on it, and the LM controller
/// accepts it as a Newton step. A delayed-entry survival Hessian
/// (`exp(η_exit)a₁a₁ᵀ − exp(η_entry)a₀a₀ᵀ`) is indefinite away from its mode,
/// and that is how a heterogeneous-entry cohort crawled to its iteration cap
/// (#2814). On the modified model convex directions keep their Newton step
/// exactly, and a negative-curvature direction gets the long step whose length
/// the damping and gain ratio then judge on the true objective. The floor is
/// the resolvable curvature, not a tolerance; positive definite input is
/// returned untouched, so every convex model is bit-for-bit as before.
pub(super) fn descent_curvature(
    hessian: &Array2<f64>,
) -> Result<std::borrow::Cow<'_, Array2<f64>>, EstimationError> {
    if gam_linalg::faer_ndarray::FaerCholesky::cholesky(hessian, faer::Side::Lower).is_ok() {
        return Ok(std::borrow::Cow::Borrowed(hessian));
    }
    let (eigenvalues, eigenvectors) =
        gam_linalg::faer_ndarray::FaerEigh::eigh(hessian, faer::Side::Lower).map_err(|error| {
            EstimationError::InvalidInput(format!(
                "Newton curvature is not positive definite and its eigendecomposition failed: \
                 {error:?}"
            ))
        })?;
    let spectral_radius = eigenvalues.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let floor = f64::EPSILON.sqrt() * spectral_radius;
    let p = hessian.nrows();
    let mut modified = Array2::<f64>::zeros((p, p));
    for k in 0..p {
        let magnitude = eigenvalues[k].max(floor);
        let v = eigenvectors.column(k);
        for i in 0..p {
            let scaled = magnitude * v[i];
            for j in 0..p {
                modified[[i, j]] += scaled * v[j];
            }
        }
    }
    log::trace!(
        "[PIRLS] Newton curvature not positive definite (λ_min={:.3e}, ‖H‖₂={spectral_radius:.3e}): \
         descent direction taken on the Gill–Murray modification floored at {floor:.3e}",
        eigenvalues.iter().copied().fold(f64::INFINITY, f64::min)
    );
    Ok(std::borrow::Cow::Owned(modified))
}

pub(super) fn solve_direction_with_dense_factor(
    factor: &FaerSymmetricFactor,
    gradient: &Array1<f64>,
    direction_out: &mut Array1<f64>,
) {
    if direction_out.len() != gradient.len() {
        *direction_out = Array1::zeros(gradient.len());
    }
    direction_out.assign(gradient);
    let mut rhsview = array1_to_col_matmut(direction_out);
    factor.solve_in_place(rhsview.as_mut());
    direction_out.mapv_inplace(|v| -v);
}

/// Fold a working model's omitted objective curvature into the LM-regularized
/// Hessian the Newton direction is solved from (#2273).
///
/// The single place the sign convention of
/// [`WorkingModel::objective_hessian_matrix_correction`] is applied, so the
/// direction solve and `objective_hessian_quadratic_correction`'s `-dᵀHΦd`
/// cannot disagree about it. Borrows when there is nothing to fold in, so the
/// ordinary path allocates nothing.
pub(super) fn objective_curvature_for_direction<'h>(
    regularized_hessian: &'h Array2<f64>,
    correction: Option<&Array2<f64>>,
) -> Result<std::borrow::Cow<'h, Array2<f64>>, EstimationError> {
    let Some(correction) = correction else {
        return Ok(std::borrow::Cow::Borrowed(regularized_hessian));
    };
    if correction.dim() != regularized_hessian.dim() {
        crate::bail_invalid_estim!(
            "objective curvature correction shape {}x{} does not match the regularized \
             Hessian {}x{}",
            correction.nrows(),
            correction.ncols(),
            regularized_hessian.nrows(),
            regularized_hessian.ncols()
        );
    }
    let mut curvature = regularized_hessian - correction;
    gam_linalg::matrix::symmetrize_in_place(&mut curvature);
    if !curvature.iter().all(|value| value.is_finite()) {
        crate::bail_invalid_estim!(
            "objective curvature for the Newton direction is non-finite after folding in the \
             model's omitted curvature term"
        );
    }
    Ok(std::borrow::Cow::Owned(curvature))
}

pub(super) fn solve_newton_direction_dense(
    hessian: &Array2<f64>,
    gradient: &Array1<f64>,
    direction_out: &mut Array1<f64>,
) -> Result<(), EstimationError> {
    let dense_solve_start = std::time::Instant::now();
    let p = hessian.nrows();
    if direction_out.len() != gradient.len() {
        *direction_out = Array1::zeros(gradient.len());
    }

    // One system, one host route, on every host (#3551). The direction is taken
    // on `descent_curvature(H)`, whose positive-definiteness test is itself a
    // host Cholesky, so a device factorization of the same p×p matrix could
    // only repeat that O(p³) work; and the raw `H` a device route would see is
    // exactly the indefinite matrix the #2814 Gill–Murray floor exists for.
    let curvature = descent_curvature(hessian)?;
    let factor = StableSolver::new()
        .factorize(curvature.as_ref())
        .map_err(EstimationError::LinearSystemSolveFailed)?;
    solve_direction_with_dense_factor(&factor, gradient, direction_out);

    // Certify that `δ` solves the unperturbed system `C·δ = −g` by its
    // normwise backward error `‖C·δ + g‖∞ / (p‖C‖max‖δ‖∞ + ‖g‖∞)` against the
    // factorization's own roundoff allowance: the shared boundary every exact
    // factorized solve is certified at. A failure is surfaced to the LM
    // controller rather than silently changing the system. The test is
    // invariant under `C ↦ cC` and `g ↦ ag`, so the verdict does not depend on
    // the response or coefficient units. The length of a certified step on a
    // nearly singular `C` is not a defect of the solve; the damping and the
    // gain ratio judge it on the true objective.
    let residual = curvature.dot(direction_out) + gradient;
    let curvature_max_abs = curvature.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    gam_linalg::utils::certify_linear_system_residual(
        p,
        curvature_max_abs,
        &gradient.mapv(|g| -g).insert_axis(ndarray::Axis(1)),
        &direction_out.clone().insert_axis(ndarray::Axis(1)),
        &residual.insert_axis(ndarray::Axis(1)),
        factor.solve_backward_band(curvature_max_abs),
        "PIRLS dense Newton direction",
    )
    .map_err(|error| {
        EstimationError::InvalidInput(format!(
            "PIRLS Newton direction failed its unperturbed linear-system certificate: {error}"
        ))
    })?;
    log::debug!(
        "[STAGE] PIRLS dense newton solve backend=CPU p={} flops~{} elapsed={:.3}s route=\"CPU stable solver\"",
        p,
        (p as u64).saturating_mul((p as u64).saturating_mul(p as u64)) / 3,
        dense_solve_start.elapsed().as_secs_f64(),
    );
    Ok(())
}

/// The norms of the columns of `W^{1/2}X`, from the diagonal of `XᵀWX`.
pub(super) fn gram_column_norms(gram: &Array2<f64>) -> Array1<f64> {
    gram.diag().mapv(|energy| energy.max(0.0).sqrt())
}

/// The augmented least-squares root `[A | q]` of a Newton system
/// `min_d ‖A d + q‖`, reduced by Householder QR to the triangle `[R | Qᵀq]`.
///
/// QR sees condition `κ(A)`. The normal equations square it, and their right-hand
/// side `Aᵀq` loses the digits that large score and penalty components cancel.
///
/// Blocks of rows reduce independently and their triangles stack and reduce
/// again. Every step is orthogonal, so any tree over the blocks solves the
/// problem of one QR of the whole root, and the live storage is a block per
/// worker instead of the root.
#[derive(Clone)]
pub(super) struct ReducedRoot {
    /// `min(rows, p) × (p + 1)`; the last column is `Qᵀq`.
    triangle: Array2<f64>,
    rows: usize,
    /// Norms of the original rows, the scale of the backward error.
    row_sum_max: f64,
    column_sums: Array1<f64>,
    residual_inf: f64,
}

impl ReducedRoot {
    /// Rows per block for `total_rows` rows and `p` coefficients. Stacking two
    /// triangles costs about as much as `2p` rows, so a block of `16p` rows
    /// spends a tenth of its work on it; narrow roots take more rows, to be
    /// worth a task. Wide blocks are held to the shared chunk budget.
    pub(super) fn block_rows(total_rows: usize, p: usize) -> usize {
        const MIN_BLOCK_FLOPS: usize = 500_000;
        (16 * p)
            .max(MIN_BLOCK_FLOPS / (2 * p * p).max(1))
            .min(gam_linalg::utils::row_chunk_for_byte_budget(total_rows, p))
            .max(2 * p)
    }

    /// The undamped root of a Newton system whose data are known by their normal equations,
    /// `gram = XᵀWX` and `score = XᵀW(η − z)`, and whose penalty by its rows `[E | Eβ]`.
    ///
    /// The eigenvectors of the Gram, scaled by `column_norms`, give `p` rows that stand in for all
    /// `n` of `W^{1/2}[X | η − z]`. They are as exact as the Gram, whose entries carry a rounding of
    /// `ε` times the norms of the columns they were summed from. After a change of coordinates
    /// these are not the roots of its diagonal ([`WorkingReparamTransform::column_norms`]).
    /// What has to stay out of the Gram is a stiff penalty, whose rounding would bury the data's
    /// curvature. The error of the step is that rounding times the condition of the penalized
    /// system on the data's scale, so there is no such root where this may exceed `1/√ε`.
    pub(super) fn from_normal_equations(
        gram: &Array2<f64>,
        column_norms: &Array1<f64>,
        score: &Array1<f64>,
        penalty_root: &Array2<f64>,
        penalty_residual: &Array1<f64>,
    ) -> Option<Self> {
        let p = score.len();
        // A coefficient without data has a zero row in the Gram, whatever its scale.
        let scale = column_norms.mapv(|norm| if norm > 0.0 { norm } else { 1.0 });
        let correlation =
            Array2::from_shape_fn((p, p), |(i, j)| gram[[i, j]] / scale[i] / scale[j]);
        let (energies, directions) = correlation.eigh(Side::Lower).ok()?;
        // An energy below the band is rounding, but the score along its direction is not: it may
        // be as large as the root of the band. So the direction keeps its row, at the band.
        let largest = energies.iter().copied().fold(1.0, f64::max);
        let band = f64::EPSILON * p as f64 * largest;

        let mut rows = Array2::<f64>::zeros((p + penalty_root.nrows(), p + 1).f());
        let scaled_score = score / &scale;
        for (k, direction) in directions.columns().into_iter().enumerate() {
            let root_energy = energies[k].max(band).sqrt();
            for j in 0..p {
                rows[[k, j]] = root_energy * direction[j] * scale[j];
            }
            rows[[k, p]] = direction.dot(&scaled_score) / root_energy;
        }
        rows.slice_mut(ndarray::s![p.., ..p]).assign(penalty_root);
        rows.slice_mut(ndarray::s![p.., p]).assign(penalty_residual);
        let root = Self::from_block(rows).ok()?;
        // `‖(D⁻¹HD⁻¹)⁻¹‖₂ ≤ ‖R⁻ᵀD‖_F²` for `H = RᵀR` and the data's scale `D`.
        let inverse = gam_linalg::triangular::forward_substitution_lower_matrix(
            root.triangle.slice(ndarray::s![.., ..p]).t(),
            &Array2::from_diag(&scale),
        );
        let condition = largest * inverse.iter().map(|value| value * value).sum::<f64>();
        (condition <= f64::EPSILON.sqrt().recip()).then_some(root)
    }

    /// Reduce one block of rows `[A | q]`.
    pub(super) fn from_block(block: Array2<f64>) -> Result<Self, EstimationError> {
        let mut root = Self::from_rows(block)?;
        root.triangle = Self::reduce(root.triangle);
        Ok(root)
    }

    /// Rows `[A | q]` to stack below a reduced root.
    pub(super) fn from_rows(block: Array2<f64>) -> Result<Self, EstimationError> {
        let rows = block.nrows();
        let (root, residual) = block.view().split_at(ndarray::Axis(1), block.ncols() - 1);
        let mut row_sums = Array1::<f64>::zeros(rows);
        let mut column_sums = Array1::<f64>::zeros(root.ncols());
        for (column, column_sum) in root.columns().into_iter().zip(column_sums.iter_mut()) {
            for (value, row_sum) in column.iter().zip(row_sums.iter_mut()) {
                *column_sum += value.abs();
                *row_sum += value.abs();
            }
        }
        if !array_is_finite(&column_sums) || residual.iter().any(|value| !value.is_finite()) {
            crate::bail_invalid_estim!("PIRLS square-root solve received a non-finite augmented row");
        }
        let row_sum_max = inf_norm(row_sums.iter().copied());
        let residual_inf = inf_norm(residual.iter().copied());
        Ok(Self {
            triangle: block,
            rows,
            row_sum_max,
            column_sums,
            residual_inf,
        })
    }

    /// The reduced root of this one's rows followed by those of `below`.
    pub(super) fn stack(self, below: Self) -> Self {
        let (top, width) = self.triangle.dim();
        let mut stacked = Array2::<f64>::zeros((top + below.triangle.nrows(), width).f());
        stacked
            .slice_mut(ndarray::s![..top, ..])
            .assign(&self.triangle);
        stacked
            .slice_mut(ndarray::s![top.., ..])
            .assign(&below.triangle);
        Self {
            triangle: Self::reduce(stacked),
            rows: self.rows + below.rows,
            row_sum_max: self.row_sum_max.max(below.row_sum_max),
            column_sums: self.column_sums + &below.column_sums,
            residual_inf: self.residual_inf.max(below.residual_inf),
        }
    }

    /// `[R | Qᵀq]` of rows `[A | q]`. A further row of the triangle would hold the
    /// part of `q` orthogonal to `A`, which no solution depends on.
    fn reduce(rows: Array2<f64>) -> Array2<f64> {
        let p = rows.ncols() - 1;
        let triangle = householder_r(rows);
        let kept = triangle.nrows().min(p);
        triangle.slice_move(ndarray::s![..kept, ..])
    }

    /// Write the minimiser `d` into `direction_out` and return `‖Qᵀq‖²`, the
    /// damped Newton decrement. `firth_hessian` converts the Fisher direction to
    /// the exact objective direction through the same triangle.
    pub(super) fn solve(
        self,
        firth_hessian: Option<&Array2<f64>>,
        direction_out: &mut Array1<f64>,
    ) -> Result<f64, EstimationError> {
        let p = self.column_sums.len();
        if self.triangle.nrows() < p {
            crate::bail_invalid_estim!(
                "PIRLS square-root solve has only {} rows for p={p}",
                self.rows
            );
        }
        let r = self.triangle.slice(ndarray::s![.., ..p]);
        let projected_residual = self.triangle.column(p);
        if direction_out.len() != p {
            *direction_out = Array1::zeros(p);
        }
        for i in (0..p).rev() {
            let mut value = -projected_residual[i];
            for k in (i + 1)..p {
                value -= r[[i, k]] * direction_out[k];
            }
            let diagonal = r[[i, i]];
            if !(diagonal.is_finite() && diagonal != 0.0) {
                return Err(EstimationError::InnerSolveUnresolvedAtRho {
                    context: "augmented design QR back-substitution",
                });
            }
            direction_out[i] = value / diagonal;
        }

        // The reductions are orthogonal, so the triangle has the stationarity
        // equation of the original root. Certify the solve against the norms of
        // the original rows.
        let mut compact_residual = r.dot(direction_out);
        compact_residual += &projected_residual;
        let normal_residual = r.t().dot(&compact_residual);
        let residual_inf = inf_norm(normal_residual.iter().copied());
        let root_transpose_inf = inf_norm(self.column_sums.iter().copied());
        let direction_inf = inf_norm(direction_out.iter().copied());
        let scale = root_transpose_inf * (self.row_sum_max * direction_inf + self.residual_inf);
        let backward_error = if scale > 0.0 {
            residual_inf / scale
        } else {
            residual_inf
        };
        let tolerance = 256.0 * f64::EPSILON * self.rows.max(p) as f64;
        if !backward_error.is_finite() || backward_error > tolerance {
            crate::bail_invalid_estim!(
                "PIRLS square-root direction failed its backward-error certificate: \
                 error {backward_error:.3e} exceeds {tolerance:.3e}"
            );
        }
        if !array_is_finite(direction_out) {
            crate::bail_invalid_estim!("PIRLS square-root direction is non-finite");
        }
        let decrement = projected_residual.dot(&projected_residual);
        if let Some(hphi) = firth_hessian {
            let fisher_direction = direction_out.clone();
            let lower = r.t().to_owned();
            correct_fisher_direction_for_firth_hessian_from_root_factor(
                &lower,
                hphi,
                &fisher_direction,
                direction_out,
            )?;
        }
        log::debug!(
            "[STAGE] PIRLS square-root newton solve p={} rows={} backward_error={:.3e} damped_decrement_sq={:.3e}",
            p,
            self.rows,
            backward_error,
            decrement,
        );
        Ok(decrement)
    }
}

/// Convert the cancellation-safe Fisher/penalty direction into the exact
/// Firth-Newton direction without ever reconstructing the cancelled score.
///
/// Let `H₀ = L Lᵀ` be the damped Fisher-plus-penalty system and let `d₀` solve
/// `H₀ d₀ = -g`, obtained from the augmented QR root.  The exact Firth
/// curvature is `H = H₀ - HΦ`.  Under the Cholesky congruence,
///
/// `C = I - L⁻¹ HΦ L⁻ᵀ`, `C y = Lᵀ d₀`, `d = L⁻ᵀ y`.
///
/// Thus the small cancelled vector `g` is never formed or recovered through
/// `H₀ d₀`; all operations act on the accurately resolved direction `d₀`.
/// Failure of the strict congruence Cholesky means the requested damping does
/// not make the exact objective curvature positive definite, and the LM
/// controller must increase damping rather than silently solve another system.
fn correct_fisher_direction_for_firth_hessian_from_root_factor(
    fisher_root_lower: &Array2<f64>,
    firth_hessian: &Array2<f64>,
    fisher_direction: &Array1<f64>,
    direction_out: &mut Array1<f64>,
) -> Result<(), EstimationError> {
    let p = fisher_root_lower.nrows();
    if fisher_root_lower.ncols() != p
        || firth_hessian.dim() != (p, p)
        || fisher_direction.len() != p
    {
        crate::bail_invalid_estim!(
            "Firth congruence solve dimension mismatch: root={}x{}, Hphi={}x{}, direction={}",
            fisher_root_lower.nrows(),
            fisher_root_lower.ncols(),
            firth_hessian.nrows(),
            firth_hessian.ncols(),
            fisher_direction.len()
        );
    }

    // Left- and right-whiten HΦ.  The right solve is evaluated by transposing:
    // (Y L⁻ᵀ)ᵀ = L⁻¹ Yᵀ.
    let left_whitened = gam_linalg::triangular::forward_substitution_lower_matrix(
        fisher_root_lower,
        firth_hessian,
    );
    let whitened_transpose = gam_linalg::triangular::forward_substitution_lower_matrix(
        fisher_root_lower,
        &left_whitened.t().to_owned(),
    );
    let mut congruence = Array2::<f64>::eye(p) - whitened_transpose.t().to_owned();
    gam_linalg::matrix::symmetrize_in_place(&mut congruence);
    let congruence_factor = congruence
        .cholesky(Side::Lower)
        .map_err(EstimationError::LinearSystemSolveFailed)?;

    let transformed_rhs = fisher_root_lower.t().dot(fisher_direction);
    let transformed_direction = congruence_factor.solvevec(&transformed_rhs);
    let direction = gam_linalg::triangular::back_substitution_lower_transpose(
        fisher_root_lower,
        &transformed_direction,
    );

    let residual = &congruence.dot(&transformed_direction) - &transformed_rhs;
    let residual_inf = inf_norm(residual.iter().copied());
    let congruence_inf = congruence
        .rows()
        .into_iter()
        .map(|row| row.iter().map(|value| value.abs()).sum::<f64>())
        .fold(0.0_f64, f64::max);
    let transformed_direction_inf = inf_norm(transformed_direction.iter().copied());
    let transformed_rhs_inf = inf_norm(transformed_rhs.iter().copied());
    let scale = congruence_inf * transformed_direction_inf + transformed_rhs_inf;
    let backward_error = if scale > 0.0 {
        residual_inf / scale
    } else {
        residual_inf
    };
    let tolerance = 256.0 * f64::EPSILON * p.max(1) as f64;
    if !backward_error.is_finite() || backward_error > tolerance {
        crate::bail_invalid_estim!(
            "Firth congruence Newton direction failed its backward-error certificate: error {backward_error:.3e} exceeds {tolerance:.3e}"
        );
    }
    if !array_is_finite(&direction) {
        crate::bail_invalid_estim!("Firth congruence Newton direction is non-finite");
    }
    if direction_out.len() != p {
        *direction_out = Array1::zeros(p);
    }
    direction_out.assign(&direction);
    Ok(())
}

#[cfg(test)]
mod square_root_solve_tests {
    use super::*;
    use ndarray::array;

    /// Solve `root` reduced in blocks of `block_rows` rows.
    fn solve_root_rows(
        root: &Array2<f64>,
        root_residual: &Array1<f64>,
        block_rows: usize,
        firth_hessian: Option<&Array2<f64>>,
        direction_out: &mut Array1<f64>,
    ) -> Result<f64, EstimationError> {
        let rows = ndarray::concatenate![
            ndarray::Axis(1),
            *root,
            root_residual.view().insert_axis(ndarray::Axis(1))
        ];
        let mut blocks = rows
            .axis_chunks_iter(ndarray::Axis(0), block_rows)
            .map(|block| ReducedRoot::from_block(block.to_owned()));
        let first = blocks.next().expect("a root has rows")?;
        blocks
            .try_fold(first, |above, below| below.map(|below| above.stack(below)))?
            .solve(firth_hessian, direction_out)
    }

    fn solve_newton_direction_from_root(
        root: &Array2<f64>,
        root_residual: &Array1<f64>,
        direction_out: &mut Array1<f64>,
    ) -> Result<f64, EstimationError> {
        solve_root_rows(root, root_residual, root.nrows(), None, direction_out)
    }

    #[test]
    fn qr_root_solve_preserves_a_weak_rotated_direction() {
        // The first two rows have squared-energy ratio 1e10.  Forming A'A
        // subtracts nearly equal O(1e10) entries to recover the weak [1,-1]
        // direction; QR acts on A and keeps that direction directly.
        let root = array![[1.0e5, 1.0e5], [1.0, -1.0], [1.0e-3, 0.0], [0.0, 1.0e-3]];
        let expected = array![1.0, -1.0];
        let residual = -root.dot(&expected);
        let mut actual = Array1::<f64>::zeros(2);

        let decrement = solve_newton_direction_from_root(&root, &residual, &mut actual)
            .expect("square-root solve");

        assert!((actual[0] - expected[0]).abs() < 1.0e-9);
        assert!((actual[1] - expected[1]).abs() < 1.0e-9);
        assert!(decrement.is_finite() && decrement > 0.0);
    }

    #[test]
    fn qr_root_solve_does_not_form_a_cancelling_normal_rhs() {
        let root = array![[1.0e8, 1.0e8], [1.0, -1.0], [0.0, 1.0]];
        let expected = array![0.25, -0.25];
        // This component is exactly orthogonal to both columns of `root` but
        // is much larger than the projected residual in the weak direction.
        let orthogonal_residual = array![1.0e-8, -1.0, -2.0];
        let residual = -root.dot(&expected) + &orthogonal_residual;
        let mut actual = Array1::<f64>::zeros(2);

        solve_newton_direction_from_root(&root, &residual, &mut actual)
            .expect("least-squares root solve");

        assert!((actual[0] - expected[0]).abs() < 1.0e-8);
        assert!((actual[1] - expected[1]).abs() < 1.0e-8);

        // Certification is state-local: at the stationary state the same
        // large root-space residual is orthogonal to the model range, so its
        // bare Newton decrement is machine zero without taking another step
        // and recomputing a cancellation-prone coefficient gradient.
        let mut stationary_direction = Array1::<f64>::zeros(2);
        let stationary_decrement = solve_newton_direction_from_root(
            &root,
            &orthogonal_residual,
            &mut stationary_direction,
        )
        .expect("stationary least-squares root certificate");
        assert!(stationary_direction.dot(&stationary_direction) <= 1.0e-28);
        assert!(stationary_decrement <= 1.0e-28);
    }

    /// `reduced` gives the step and the decrement of the rows `[X | r]`, `[E | e]` and `damping I`.
    fn assert_solves_the_rows(
        reduced: &ReducedRoot,
        (data, data_residual): (&Array2<f64>, &Array1<f64>),
        (penalty, penalty_residual): (&Array2<f64>, &Array1<f64>),
        damping: f64,
        tolerance: f64,
    ) {
        let p = data.ncols();
        let damping_rows = Array2::<f64>::eye(p) * damping;
        let root = ndarray::concatenate![ndarray::Axis(0), *data, *penalty, damping_rows];
        let residual = ndarray::concatenate![
            ndarray::Axis(0),
            *data_residual,
            *penalty_residual,
            Array1::<f64>::zeros(p)
        ];
        let mut expected = Array1::<f64>::zeros(p);
        let expected_decrement = solve_newton_direction_from_root(&root, &residual, &mut expected)
            .expect("square-root solve");

        let mut below = Array2::<f64>::zeros((p, p + 1));
        below.slice_mut(ndarray::s![.., ..p]).assign(&damping_rows);
        let below = ReducedRoot::from_rows(below).expect("finite damping");
        let mut direction = Array1::<f64>::zeros(p);
        let decrement = reduced
            .clone()
            .stack(below)
            .solve(None, &mut direction)
            .expect("solve from the normal equations");
        let largest = inf_norm(expected.iter().copied());
        for (&actual, &target) in direction.iter().zip(expected.iter()) {
            assert!((actual - target).abs() < tolerance * largest, "{actual} against {target}");
        }
        assert!((decrement - expected_decrement).abs() < tolerance * expected_decrement);
    }

    /// The normal equations of the data give the step and the decrement of its rows, beside a
    /// stiff penalty and with an intercept that repeats the sum of the group columns, to the
    /// rounding of a QR whose heaviest rows are a million times its lightest. Where no penalty
    /// tells intercept and groups apart, they have no such root.
    #[test]
    fn the_normal_equations_of_the_data_solve_the_system_of_its_rows() {
        let (n, p) = (300, 8);
        let data = Array2::from_shape_fn((n, p), |(i, j)| match j {
            0 => 1.0,
            1..=3 => (0.37 * (i * j) as f64 + j as f64).sin(),
            _ => f64::from(u8::from(i % 4 == j - 4)),
        });
        let data_residual = Array1::from_shape_fn(n, |i| (0.91 * i as f64).cos());
        let penalty = Array2::from_shape_fn((5, p), |(i, j)| match (i, j) {
            (0, 1 | 3) => 1.0e6,
            (0, 2) => -2.0e6,
            (1.., 4..) if i + 3 == j => 0.3,
            _ => 0.0,
        });
        let penalty_residual = array![3.0, 0.2, -0.1, 0.4, 0.0];
        let gram = data.t().dot(&data);
        let norms = gram_column_norms(&gram);
        let score = data.t().dot(&data_residual);
        let root_with = |penalty: &Array2<f64>, residual: &Array1<f64>| {
            ReducedRoot::from_normal_equations(&gram, &norms, &score, penalty, residual)
        };
        let reduced = root_with(&penalty, &penalty_residual)
            .expect("the ridge tells intercept and groups apart");
        for damping in [0.0, 0.5] {
            assert_solves_the_rows(
                &reduced,
                (&data, &data_residual),
                (&penalty, &penalty_residual),
                damping,
                1.0e-8,
            );
        }

        let stiff = penalty.slice(ndarray::s![..1, ..]).to_owned();
        let stiff_residual = penalty_residual.slice(ndarray::s![..1]).to_owned();
        assert!(root_with(&stiff, &stiff_residual).is_none());
    }

    /// Rows of a column and of a copy of it that differs by `difference` of another, with their
    /// residual.
    fn column_and_near_copy(difference: f64) -> (Array2<f64>, Array1<f64>) {
        let data = Array2::from_shape_fn((300, 2), |(i, j)| {
            let row = i as f64;
            (0.37 * row + 1.0).sin() + j as f64 * difference * (1.3 * row).cos()
        });
        (data, Array1::from_shape_fn(300, |i| (0.91 * i as f64).cos()))
    }

    /// The difference of two nearly equal columns has less energy than the rounding of their
    /// Gram, but its score is well resolved, and with a small ridge on it the step follows it.
    #[test]
    fn a_direction_below_the_rounding_of_the_gram_keeps_its_score() {
        let (data, data_residual) = column_and_near_copy(3.0e-8);
        let penalty = array![[1.0e-2, -1.0e-2]];
        let penalty_residual = array![0.0];
        let gram = data.t().dot(&data);
        let reduced = ReducedRoot::from_normal_equations(
            &gram,
            &gram_column_norms(&gram),
            &data.t().dot(&data_residual),
            &penalty,
            &penalty_residual,
        )
        .expect("the ridge holds the difference");
        assert_solves_the_rows(
            &reduced,
            (&data, &data_residual),
            (&penalty, &penalty_residual),
            0.0,
            1.0e-6,
        );
    }

    /// Turned into their sum and difference, the same columns have a Gram that looks well
    /// conditioned, but the entry of the difference is rounding from the original columns. It
    /// has a root only where a ridge outweighs that.
    #[test]
    fn a_turned_gram_is_judged_by_the_columns_it_was_summed_from() {
        let (data, data_residual) = column_and_near_copy(1.0e-7);
        let half = 0.5_f64.sqrt();
        let turn = array![[half, half], [half, -half]];
        let turned = data.dot(&turn);
        let transform = WorkingReparamTransform::Dense(Arc::new(turn));
        let gram = data.t().dot(&data);
        let norms = transform.column_norms(&gram_column_norms(&gram));
        let gram = transform.conjugate_matrix(&gram);
        let score = transform.apply_transpose(&data.t().dot(&data_residual));
        let penalty_residual = array![0.0];
        let root_with = |penalty: &Array2<f64>| {
            ReducedRoot::from_normal_equations(&gram, &norms, &score, penalty, &penalty_residual)
        };
        assert!(root_with(&array![[0.0, 0.0]]).is_none());
        let penalty = array![[0.0, 0.1]];
        let reduced = root_with(&penalty).expect("the ridge holds the difference");
        assert_solves_the_rows(
            &reduced,
            (&turned, &data_residual),
            (&penalty, &penalty_residual),
            0.0,
            1.0e-8,
        );
    }

    #[test]
    fn root_solve_does_not_depend_on_the_blocks() {
        let root = array![
            [1.0e8, 1.0e8],
            [1.0, -1.0],
            [0.0, 1.0],
            [2.0, 0.0],
            [0.0, 3.0]
        ];
        let expected = array![0.25, -0.25];
        let residual = -root.dot(&expected);
        let mut decrements = Vec::new();
        for block_rows in 1..=root.nrows() {
            let mut direction = Array1::<f64>::zeros(2);
            decrements.push(
                solve_root_rows(&root, &residual, block_rows, None, &mut direction)
                    .expect("square-root solve"),
            );
            for (&actual, &target) in direction.iter().zip(expected.iter()) {
                assert!((actual - target).abs() < 1.0e-10);
            }
        }
        for decrement in &decrements {
            assert!((decrement - decrements[0]).abs() < 1.0e-8);
        }
    }

    #[test]
    fn root_solve_crosses_blocks_that_miss_a_coefficient() {
        // Sorted factor levels and zero weights leave whole columns, and whole
        // blocks, at zero. The wide root is reduced a panel of columns at a time.
        for p in [3, 40] {
            let root = Array2::from_shape_fn((8 * p, p), |(i, j)| match i / 6 {
                level if level < p && (j == level || j == 0) => 1.0 + ((i * 7 + j) % 5) as f64,
                _ => 0.0,
            });
            let expected = Array1::from_shape_fn(p, |j| (1.7 * j as f64).cos());
            let residual = -root.dot(&expected);
            for block_rows in [2 * p, 4 * p, 8 * p] {
                let mut direction = Array1::<f64>::zeros(p);
                solve_root_rows(&root, &residual, block_rows, None, &mut direction)
                    .expect("square-root solve");
                for (&actual, &target) in direction.iter().zip(expected.iter()) {
                    assert!((actual - target).abs() < 1.0e-11, "p={p}: {actual} against {target}");
                }
            }
        }
    }

    #[test]
    fn firth_congruence_preserves_the_root_direction_without_reforming_the_score() {
        let root = array![[1.0e3, 1.0e3], [1.0, -1.0], [0.0, 1.0]];
        let fisher_hessian = root.t().dot(&root);
        let exact_root_direction = array![0.25, -0.25];
        let root_residual = -root.dot(&exact_root_direction);
        let firth_hessian = array![[0.20, 0.03], [0.03, 0.15]];
        let mut corrected = Array1::<f64>::zeros(2);

        solve_root_rows(
            &root,
            &root_residual,
            root.ncols(),
            Some(&firth_hessian),
            &mut corrected,
        )
        .expect("exact Firth congruence solve");

        // Check the congruent equation.  `H0 * d0` is used only in this test
        // oracle; production never reforms this cancellation-prone RHS.
        let true_hessian = &fisher_hessian - &firth_hessian;
        let residual = true_hessian.dot(&corrected) - fisher_hessian.dot(&exact_root_direction);
        assert!(inf_norm(residual.iter().copied()) < 1.0e-8);
        assert!(array_is_finite(&corrected));
    }
}

pub(super) fn project_coefficients_to_lower_bounds(
    beta: &mut Array1<f64>,
    lower_bounds: &Array1<f64>,
) {
    for i in 0..beta.len() {
        let lb = lower_bounds[i];
        if lb.is_finite() && beta[i] < lb {
            beta[i] = lb;
        }
    }
}

/// Whether the lower bound `lb` binds at `beta` with gradient `gradient`: the
/// bound's row is active and the gradient presses into it.
///
/// A lower bound is the unit row `β_i ≥ lb_i` of the fit's inequality system
/// (`polish_inequality_system` states it that way), whose scaled slack is
/// `β_i − lb_i`. Whether a row is active has ONE definition,
/// `active_set::row_is_active`, which the exact face decrement and the
/// geometric KKT channels already apply to these same rows through
/// `active_face`. The projected-gradient norm and the bound QP's working set
/// read it here, so every half of the certificate agrees on the face (#3180).
pub fn lower_bound_binds(gradient: f64, beta: f64, lb: f64) -> bool {
    lb.is_finite() && gradient > 0.0 && crate::active_set::row_is_active(beta - lb)
}

/// Compute the projected gradient norm for bound-constrained optimization.
///
/// At a constrained optimum, gradient components for variables at their lower
/// bound that point into the infeasible direction (gradient > 0 for minimization)
/// are KKT multipliers, not convergence defects.  Zeroing them gives the
/// standard "projected gradient" used to test stationarity. A coordinate is
/// at its bound exactly when [`lower_bound_binds`] says so; any other
/// coordinate's gradient is a stationarity defect.
pub(super) fn projected_gradient_norm(
    gradient: &Array1<f64>,
    beta: &Array1<f64>,
    lower_bounds: Option<&Array1<f64>>,
) -> f64 {
    let Some(lb) = lower_bounds else {
        return gradient.dot(gradient).sqrt();
    };
    let mut sum_sq = 0.0;
    for i in 0..gradient.len() {
        let g = gradient[i];
        if lower_bound_binds(g, beta[i], lb[i]) {
            continue;
        }
        sum_sq += g * g;
    }
    sum_sq.sqrt()
}

/// Source of the "is the fit still moving?" signal handed to
/// [`pirls_soft_acceptance`]. There are two contexts in which we need to
/// decide whether a fit should be accepted as a soft minimum:
///
/// - [`SoftAcceptProgress::Realized`] — a step was accepted (per-iter
///   path) or the loop has run out of iterations (post-loop rescue). We
///   know the realized change in penalized deviance and can compare it
///   directly against the standard `tol · objective_scale` plateau band.
///
/// - [`SoftAcceptProgress::Predicted`] — no LM candidate step survived
///   screening, so there is no realized Δdev to test. Instead, the
///   model's *predicted* reduction from the unaccepted step (`predicted
///   = -(g·d + ½ d·H·d)`) is compared against the objective's own rounding
///   band.
#[derive(Clone, Copy, Debug)]
pub(super) enum SoftAcceptProgress {
    /// Realized change in penalized deviance from the most recent
    /// accepted step (per-iter) or final accepted step (post-loop).
    Realized { dev_change: f64 },
    /// Predicted reduction `-(g·d + ½ d·H·d)` from the unaccepted LM
    /// candidate step, paired with the current penalized objective so
    /// the helper can scale the rounding band to the objective's magnitude.
    Predicted {
        predicted_reduction: f64,
        current_penalized: f64,
    },
}

/// The near-stationary plateau, the one "soft" P-IRLS acceptance. It covers a
/// fit that did not certify strict KKT stationarity, whose projected gradient
/// sits inside the 10× near-stationary band while its progress signal has
/// stopped. Such a state is classified `StalledAtValidMinimum`, a checkpoint that
/// never mints a fit.
///
/// Three call sites share this helper:
///
/// 1. **Per-iter** (after an accepted step) — gated on a 2-iter plateau
///    streak so a single noisy step that briefly satisfies the band
///    can't trigger an early exit.
/// 2. **Post-loop rescue** (MaxIterations hit) — accepts immediately.
/// 3. **LM-rejection** (no candidate step survived screening) — accepts
///    immediately, with the predicted reduction held to the objective's
///    rounding band.
///
/// Sharing the helper keeps the three contexts in lockstep: anything accepted
/// post-loop is also a candidate for early exit.
///
/// # What is deliberately not accepted (#2902)
///
/// Two more arms used to classify a stall as a valid minimum without a
/// near-stationary gradient, on picked numbers:
///
/// * **Boundary saturation** accepted a plateau whenever `max|η| ≥ 40·(1 − 1e-12)`.
///   P-IRLS never clips η, so the iterate had no boundary to be pinned
///   against. A large-η plateau whose gradient is still open is a stall, not
///   a minimum.
/// * **Relative-band plateau** accepted a relative gradient `≤ progress_tol`
///   with a `0.1·tol` Δdev plateau. When `kkt_tol ≥ progress_tol`, that gradient
///   already passes the strict certificate. Otherwise, it relaxed the tighter
///   tolerance the outer schedule had asked for.
///
/// Both papered over an open certificate (SPEC rule 21) and are deleted.
#[inline]
pub(super) fn pirls_soft_acceptance(
    state: &WorkingState,
    projected_grad: f64,
    progress: SoftAcceptProgress,
    progress_tol: f64,
    kkt_tol: f64,
) -> bool {
    // Scale-equivariant objective magnitude for the Δdeviance plateau band.
    //
    // The deviance-change tests below ask "has the penalized objective stopped
    // moving relative to its own magnitude?" — a purely *relative* question.
    // For a Gaussian identity-link fit the deviance is the (weighted) residual
    // sum of squares and the penalty is `βᵀS_λβ`; rescaling the response
    // `y → a·y` rescales `β → a·β` exactly at any fixed λ (the penalized normal
    // equations are linear in `y`), so deviance, penalty, AND the inter-iterate
    // `dev_change` all scale by `a²`. The ratio `dev_change / objective_scale`
    // is therefore scale-invariant, which is exactly what equivariant smoothing
    // selection requires.
    //
    // The previous `.max(1.0)` absolute floor broke this: for a micro-unit
    // response (`a = 1e-6`) the whole objective is `O(a²) ≈ 1e-12`, so the floor
    // pinned the band at `1.0` — ~1e10× too loose — and the inner solve declared
    // a premature plateau at an over-smoothed iterate, which propagated to an
    // inflated `λ̂` (issue #1127). Keying the band to the objective's own
    // magnitude `(|deviance| + |penalty|)` removes the absolute floor while
    // leaving the well-scaled (`a ≳ 1`) and up-scaled (`a = 1e6`) directions
    // byte-identical, since there the floor was already a no-op. When both terms
    // are exactly zero (a perfect interpolating fit) the band is `0`, so the
    // strictly relative `dev_change < 0` test cannot fire spuriously and the
    // separately scale-invariant KKT certificate governs acceptance.
    let objective_scale = state.deviance.abs() + state.penalty_term.abs();
    // Progress tests stay on the fixed PIRLS tolerance; only KKT stationarity uses kkt_tol.
    let scaled_dev_tol = progress_tol * objective_scale;

    // The only thing that varies between the contexts is which "is the fit
    // still moving?" signal we compare against which floor.
    match progress {
        SoftAcceptProgress::Realized { dev_change } => {
            state.near_stationary_kkt(projected_grad, kkt_tol) && dev_change.abs() < scaled_dev_tol
        }
        SoftAcceptProgress::Predicted {
            predicted_reduction,
            current_penalized,
        } => {
            // LM-rejection band: a model-predicted reduction inside the
            // objective's own rounding band `γ_{n+p²}·u·|Φ|` is arithmetic on
            // the quadratic model, not progress (#2469; it replaced a
            // `1e-12·|Φ|` constant). It scales as `O(a²)` under `y → a·y`
            // exactly as the predicted reduction does (#1127). `|Φ|` is a lower
            // bound on the accumulated magnitude when deviance and penalty
            // cancel, which only makes this acceptance rarer, never wider.
            let reduction_noise_floor = super::convergence::objective_rounding_band(
                state.eta.len(),
                state.gradient.len(),
                current_penalized,
            );
            state.near_stationary_kkt(projected_grad, kkt_tol)
                && predicted_reduction.abs() <= reduction_noise_floor
        }
    }
}

/// The GRADIENT-SPACE stationarity residual of a constrained iterate.
///
/// `gradient`, `beta`, and `linear_constraints` are all represented in the
/// current PIRLS coefficient basis (raw sparse-native or Qs-transformed). At an
/// active inequality the raw gradient can carry a valid KKT multiplier, so
/// convergence must use `‖∇L − Aᵀλ‖∞` in that same frame rather than the
/// unprojected gradient norm.
///
/// # Why this is not the max over all four KKT channels (#2705 group B)
///
/// It used to be
/// `max(primal_feasibility, dual_feasibility, complementarity, stationarity)`,
/// and that scalar was handed to [`WorkingState::certifies_kkt`], whose two
/// bounds at the time — `τ·√n·√p` and `τ·(1 + ‖score‖ + ‖Sβ‖)` — were both derived FOR A
/// GRADIENT: the first from "score components are `O(√n)`", the second from the
/// penalized gradient's own natural magnitude. Only two of the four channels are
/// gradient-space quantities:
///
/// * `stationarity = ‖∇L − Aᵀλ‖∞` and `dual_feasibility = max_i max(0, −λ_i)`
///   both live in gradient units — `λ` is the NNLS projection of the gradient
///   onto the unit-normalized active rows;
/// * `primal_feasibility = max_i max(0, b_i − a_iᵀβ)` is a EUCLIDEAN DISTANCE in
///   COEFFICIENT space (the rows are unit-normalized before it is measured);
/// * `complementarity = max_i |λ_i·s_i|` is a gradient TIMES a distance.
///
/// Measured on `y ~ s(x, shape=convex)`, 300 rows of clean linear data, at the
/// point the fit was refused: `stationarity = 3.148471e-10` against a dimension
/// bound of `6.244998e-9` — twenty times INSIDE the certificate — while
/// `primal_feasibility = 6.301146e-9` pushed the max just past it, by a factor
/// of `1.009`. That feasibility number is itself inside
/// [`crate::active_set::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL`], the tolerance the
/// active-set solver's own docs publish as the one it GUARANTEES on the iterate
/// it returns. The certificate was demanding better feasibility than the solver
/// ever promised, in units the bound was not built for, and refusing a fit whose
/// gradient-space stationarity had already converged.
///
/// The geometric channels keep their obligations — they are certified against
/// their own contracts by [`constraint_geometry_is_certified`], which every
/// acceptance path now requires. This function returns what the gradient
/// certificate is entitled to read.
pub(super) fn constrained_stationarity_norm(
    gradient: &Array1<f64>,
    beta: &Array1<f64>,
    lower_bounds: Option<&Array1<f64>>,
    linear_constraints: Option<&LinearInequalityConstraints>,
) -> f64 {
    if let Some(constraints) = linear_constraints {
        // Only the two residual norms are read here, and neither depends on the
        // gradient scale. No scale is known at this call, so none is claimed:
        // a NaN scale makes any gradient-unit verdict drawn from these
        // diagnostics refuse rather than pass.
        let kkt = compute_constraint_kkt_diagnostics(beta, gradient, f64::NAN, constraints);
        return kkt.dual_feasibility.max(kkt.stationarity);
    }
    projected_gradient_norm(gradient, beta, lower_bounds)
}

/// Whether the GEOMETRIC constraint-KKT channels — the two that are not
/// gradient-space quantities — meet the contracts that define them.
///
/// * Primal feasibility is a distance in coefficient space, and the standard it
///   answers to is [`crate::active_set::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL`]:
///   the tolerance the inequality-constrained active-set Newton solver
///   guarantees on the iterate it returns, in the same unit-normalized row
///   metric this residual is measured in. One number, one owner. It is also
///   tighter than the outer startup gate's `KKT_TOL_PRIMAL = 1e-7`, so
///   certifying against it can never hand the outer gate something it rejects.
/// * Complementarity is `|λ_i·s_i|` — a gradient times a distance — and is held
///   to `KKT_TOL_COMP`, the OUTER startup gate's own bound, in the gate's own
///   frame: relative to `gradient_scale`, the natural scale of the operands
///   that formed `gradient`
///   (`crate::active_set::exceeds_at_gradient_scale`). The multipliers carry
///   the gradient's scale, so a bare absolute bar made the same fit pass or
///   fail under a response rescale `y → c·y`. The requirement here is
///   lockstep with `enforce_constraint_kkt` — an inner certificate the outer
///   gate then rejects makes a fit's success depend on which ρ the seed loop
///   started from (#873) — and both gates judge through the one predicate.
///
/// Returns `true` for an unconstrained fit and for a constrained one whose
/// bounds yield no representable constraint rows: there is no geometry to
/// certify, and the gradient certificate carries the whole obligation.
pub(super) fn constraint_geometry_is_certified(
    beta: &Array1<f64>,
    gradient: &Array1<f64>,
    gradient_scale: f64,
    linear_constraints: Option<&LinearInequalityConstraints>,
) -> bool {
    let Some(constraints) = linear_constraints else {
        return true;
    };
    let kkt = compute_constraint_kkt_diagnostics(beta, gradient, gradient_scale, constraints);
    kkt.primal_feasibility <= crate::active_set::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL
        && !crate::active_set::exceeds_at_gradient_scale(
            kkt.complementarity,
            crate::estimate::reml::outer_eval::KKT_TOL_COMP,
            kkt.gradient_scale,
        )
}

/// Whether a fit solves in sparse storage: its design is stored that way, nothing
/// constrains the coefficients, and `XᵀWX + S_λ` stays sparse. `s_lambda` is formed
/// only when the first two hold.
pub(super) fn should_use_sparse_native_pirls(
    x_original: &DesignMatrix,
    s_lambda: impl FnOnce() -> Array2<f64>,
    coefficient_lower_bounds: Option<&Array1<f64>>,
    linear_constraints_original: Option<&LinearInequalityConstraints>,
) -> SparsePirlsDecision {
    let p = x_original.ncols();
    let dense_reject = |reason: &'static str, nnz_x: Option<usize>| SparsePirlsDecision {
        path: PirlsLinearSolvePath::DenseTransformed,
        reason,
        p,
        nnz_x,
        nnz_xtwx_symbolic: None,
        nnz_s_lambda: None,
        nnz_h_est: None,
        density_h_est: None,
    };

    // Constrained solves require the dense active-set / projected Newton machinery.
    if linear_constraints_original.is_some()
        || coefficient_lower_bounds.is_some_and(|bounds| bounds.iter().any(|b| b.is_finite()))
    {
        return dense_reject("constraints_present", None);
    }
    let Some(x_sparse) = x_original.as_sparse() else {
        return dense_reject("design_not_sparse", None);
    };
    let nnz_x = Some(x_sparse.val().len());
    let Ok(stats) = SparsePenalizedSystemStats::new(x_sparse, &s_lambda()) else {
        return dense_reject("sparse_stats_failed", nnz_x);
    };
    let (path, reason) = if stats.density <= SPARSE_NATIVE_MAX_H_DENSITY {
        (PirlsLinearSolvePath::SparseNative, "sparse_native_eligible")
    } else {
        (PirlsLinearSolvePath::DenseTransformed, "penalized_hessian_too_dense")
    };
    SparsePirlsDecision {
        path,
        reason,
        p,
        nnz_x,
        nnz_xtwx_symbolic: Some(stats.nnz_xtwx),
        nnz_s_lambda: Some(stats.nnz_s_lambda),
        nnz_h_est: Some(stats.nnz_h),
        density_h_est: Some(stats.density),
    }
}

/// Factorize the assembled sparse penalized Hessian `H = XᵀWX + S_λ`.
///
/// No stabilization ridge is added (#2901 V22). If H cannot be factorized, the
/// helper refuses rather than selecting a shift from the Hessian. A shift chosen
/// from `H(ρ)` would make the outer criterion's `0.5·log|H|` a discontinuous
/// function of ρ (#2519, #2657). This path has no rank-revealing sparse
/// factorization, so a rank-deficient sparse H is refused.
///
/// Returning the factor avoids the previous double-factorization where the SPD
/// check would factor the matrix and discard the factor, then the caller would
/// immediately call `factorize_sparse_spd` again on the same matrix to solve.
pub(super) fn certify_sparse_penalized_hessian(
    h: SparseColMat<usize, f64>,
) -> Result<
    (
        SparseColMat<usize, f64>,
        gam_linalg::sparse_exact::SparseExactFactor,
    ),
    EstimationError,
> {
    if let Ok(factor) = factorize_sparse_spd(&h) {
        return Ok((h, factor));
    }

    // The bound is diagnostic only. It may depend on H(ρ), but it never changes
    // the accepted matrix or objective.
    let gershgorin_min = gershgorin_min_eigenvalue_lower_bound(&h);

    Err(EstimationError::HessianNotPositiveDefinite {
        min_eigenvalue: gershgorin_min,
    })
}

/// Rigorous lower bound on the smallest eigenvalue of a symmetric sparse matrix
/// via Gershgorin's circle theorem.
///
/// The bound is storage-agnostic: off-diagonal magnitudes are added to the
/// radius of both endpoints, so upper-only, lower-only, and full-symmetric
/// storage all yield a valid (and at worst conservative) lower bound — it never
/// over-claims positive-definiteness.
pub(crate) fn gershgorin_min_eigenvalue_lower_bound(h: &SparseColMat<usize, f64>) -> f64 {
    let n = h.ncols();
    let mut diag = vec![0.0_f64; n];
    let mut radius = vec![0.0_f64; n];
    let (symbolic, values) = h.parts();
    let col_ptr = symbolic.col_ptr();
    let row_idx = symbolic.row_idx();
    for col in 0..n {
        let start = col_ptr[col];
        let end = col_ptr[col + 1];
        for idx in start..end {
            let row = row_idx[idx];
            let value = values[idx];
            if row == col {
                diag[col] += value;
            } else {
                let a = value.abs();
                radius[row] += a;
                radius[col] += a;
            }
        }
    }
    let mut min_bound = f64::INFINITY;
    for i in 0..n {
        min_bound = min_bound.min(diag[i] - radius[i]);
    }
    if !min_bound.is_finite() {
        min_bound = f64::NEG_INFINITY;
    }
    min_bound
}

pub(crate) fn solve_subsystem_direction(
    h_sub: ndarray::ArrayView2<f64>,
    g_sub: ndarray::ArrayView1<f64>,
    out: &mut Array1<f64>,
) -> Result<(), EstimationError> {
    let n = g_sub.len();
    if out.len() != n {
        *out = Array1::zeros(n);
    }
    // The free block of an active-set step is a Newton direction of the same
    // minimisation: it is taken on the block's descent curvature (see
    // `descent_curvature`), never on a saddle of an indefinite block.
    let h_owned = h_sub.to_owned();
    let curvature = descent_curvature(&h_owned)?;
    let factor = StableSolver::new()
        .factorize_any(curvature.as_ref())
        .map_err(EstimationError::LinearSystemSolveFailed)?;
    out.assign(&g_sub);
    let mut rhs = array1_to_col_matmut(out);
    factor.solve_in_place(rhs.as_mut());
    out.mapv_inplace(|value| -value);
    if array_is_finite(out) {
        Ok(())
    } else {
        Err(EstimationError::InvalidInput(
            "PIRLS constrained subsystem solve produced a non-finite direction".to_string(),
        ))
    }
}

pub(super) fn linear_constraints_from_lower_bounds(
    lower_bounds: &Array1<f64>,
) -> Option<LinearInequalityConstraints> {
    LinearInequalityConstraints::from_per_coordinate_lower_bounds(lower_bounds)
}

pub(super) fn compute_constraint_kkt_diagnostics(
    beta: &Array1<f64>,
    gradient: &Array1<f64>,
    gradient_scale: f64,
    constraints: &LinearInequalityConstraints,
) -> ConstraintKktDiagnostics {
    active_set::compute_constraint_kkt_diagnostics(beta, gradient, gradient_scale, constraints)
}

/// Select which active bound-constraint to release in the primal active-set
/// QP loop, or `None` when KKT is satisfied (no negative multiplier).
///
/// `use_blands` switches between two pivoting rules with the same KKT-test
/// semantics but different anti-cycling guarantees:
///
/// - `false` — **worst-violation**: release the constraint with the most
///   negative multiplier `λ_i = g_i + (H d)_i`. Greedy and fast on
///   non-degenerate problems but can cycle when several constraints have
///   multipliers near zero of comparable magnitude.
/// - `true` — **Bland's rule**: release the *lowest-index* constraint with a
///   strictly-negative multiplier (using a scale-aware deadband to ignore
///   pure round-off). This is the textbook anti-cycling choice — combined
///   with Bland-compatible tie-breaking on entering, it guarantees the
///   active-set sequence visits each vertex at most once and so terminates
///   in finitely many pivots.
pub(super) fn select_active_set_release(
    gradient: &Array1<f64>,
    hd: &Array1<f64>,
    active_idx: &[usize],
    use_blands: bool,
) -> Option<usize> {
    if use_blands {
        for &i in active_idx {
            let lambda_i = gradient[i] + hd[i];
            let scale = gradient[i].abs().max(hd[i].abs()).max(1.0);
            let tol = 64.0 * f64::EPSILON * scale;
            if lambda_i < -tol {
                return Some(i);
            }
        }
        None
    } else {
        let mut worst = 0.0_f64;
        let mut idx = None;
        for &i in active_idx {
            let lambda_i = gradient[i] + hd[i];
            // Scale-aware deadband (identical to Bland's branch above). A
            // multiplier that is negative only at round-off level is KKT-feasible
            // and MUST NOT trigger a release: releasing an essentially-tight bound
            // on floating-point noise lets the freed coefficient step away, only
            // for the bound to be re-added on the next outer re-linearization —
            // the classic active-set zigzag (gam#979). A genuinely-negative
            // multiplier (below `-tol`) still releases, so this is a strict
            // no-op at any true constrained optimum where multipliers are >= 0.
            let tol = 64.0 * f64::EPSILON * gradient[i].abs().max(hd[i].abs()).max(1.0);
            if lambda_i < -tol && lambda_i < worst {
                worst = lambda_i;
                idx = Some(i);
            }
        }
        idx
    }
}

pub fn solve_newton_directionwith_lower_bounds(
    hessian: &Array2<f64>,
    gradient: &Array1<f64>,
    beta: &Array1<f64>,
    lower_bounds: &Array1<f64>,
    direction_out: &mut Array1<f64>,
    active_hint: Option<&mut Vec<usize>>,
) -> Result<(), EstimationError> {
    // Bound-constrained Newton step on the local quadratic model:
    //
    //   min_d  g^T d + 0.5 d^T H d
    //   s.t.   beta + d >= l
    //
    // KKT conditions for active bounds A:
    //   d_A = 0,
    //   H_FF d_F = -g_F,
    //   lambda_A = g_A + (H d)_A >= 0.
    //
    // We solve the free subsystem, enforce primal feasibility by clipping to the
    // first boundary hit, then enforce dual feasibility by releasing active bounds
    // with negative multipliers. This is the standard primal active-set loop for
    // strictly convex box QPs.
    let p = gradient.len();
    if lower_bounds.len() != p || beta.len() != p {
        crate::bail_invalid_estim!(
            "lower-bound size mismatch: beta={}, gradient={}, bounds={}",
            beta.len(),
            gradient.len(),
            lower_bounds.len()
        );
    }
    if direction_out.len() != p {
        *direction_out = Array1::zeros(p);
    }
    direction_out.fill(0.0);

    // Fast path: if unconstrained Newton step is already feasible for all lower
    // bounds, it is the exact constrained minimizer (strict convex quadratic).
    let has_active_hint = active_hint
        .as_ref()
        .map(|hint| !hint.is_empty())
        .unwrap_or(false);
    if !has_active_hint && solve_newton_direction_dense(hessian, gradient, direction_out).is_ok() {
        let mut feasible = true;
        for i in 0..p {
            let lb = lower_bounds[i];
            if lb.is_finite() && beta[i] + direction_out[i] < lb {
                feasible = false;
                break;
            }
        }
        if feasible {
            return Ok(());
        }
    }

    let mut active = vec![false; p];
    if let Some(hint) = active_hint.as_ref() {
        for &idx in hint.iter() {
            if idx < p {
                active[idx] = true;
            }
        }
    }
    for i in 0..p {
        // The working set starts from the bounds that bind by the same rule the
        // projected-gradient norm reads. It is a warm start only: the primal
        // active-set loop below adds every bound a free step reaches and
        // releases every negative multiplier.
        if lower_bound_binds(gradient[i], beta[i], lower_bounds[i]) {
            active[i] = true;
        }
    }

    // Hybrid pivoting: worst-violation gives faster average convergence on
    // non-degenerate problems but can cycle at degenerate vertices (multiple
    // active constraints with multipliers near zero, ping-ponging activate/
    // release of the same coordinate). After a worst-violation grace period
    // we switch to Bland's lowest-index rule, which monotonically orders the
    // active-set sequence visited and therefore terminates in finitely many
    // additional pivots. Entering already uses Bland-compatible tie-breaking
    // (smallest α_hit, ties broken by ascending free-index iteration order
    // because `boundary_hit_step_fraction` requires `step < current_step_limit`
    // strictly), so the leaving rule is the only place anti-cycling has to
    // be enforced.
    const BLANDS_RULE_GRACE: usize = 2;
    let blands_threshold = BLANDS_RULE_GRACE * (p + 1);
    let max_iters = 8 * (p + 1);
    let mut d_free = Array1::<f64>::zeros(p);
    // Reusable hoisted buffers for the free-block Newton subsystem; sliced down
    // to the current `n_free` each iteration to avoid reallocating the p×p
    // block and length-p prefix on every active-set pivot.
    let mut h_ff_buf = Array2::<f64>::zeros((p, p));
    let mut g_f_buf = Array1::<f64>::zeros(p);
    for it in 0..max_iters {
        let use_blands = it >= blands_threshold;
        let free_idx: Vec<usize> = (0..p).filter(|&i| !active[i]).collect();
        let active_idx: Vec<usize> = (0..p).filter(|&i| active[i]).collect();
        direction_out.fill(0.0);
        for &i in &active_idx {
            let lb = lower_bounds[i];
            if lb.is_finite() {
                direction_out[i] = lb - beta[i];
            }
        }
        if free_idx.is_empty() {
            let hd = fast_av(hessian, direction_out);
            if let Some(idx) = select_active_set_release(gradient, &hd, &active_idx, use_blands) {
                active[idx] = false;
                continue;
            }
            if let Some(hint) = active_hint {
                hint.clear();
                hint.extend((0..p).filter(|&i| active[i]));
            }
            return Ok(());
        }

        let n_free = free_idx.len();
        // Reuse hoisted top-left n_free×n_free block and length-n_free prefix.
        {
            let mut h_ff = h_ff_buf.slice_mut(ndarray::s![..n_free, ..n_free]);
            let mut g_f = g_f_buf.slice_mut(ndarray::s![..n_free]);
            for (ii, &i) in free_idx.iter().enumerate() {
                let mut gi = gradient[i];
                for &j in &active_idx {
                    gi += hessian[[i, j]] * direction_out[j];
                }
                g_f[ii] = gi;
                for (jj, &j) in free_idx.iter().enumerate() {
                    h_ff[[ii, jj]] = hessian[[i, j]];
                }
            }
        }
        solve_subsystem_direction(
            h_ff_buf.slice(ndarray::s![..n_free, ..n_free]),
            g_f_buf.slice(ndarray::s![..n_free]),
            &mut d_free,
        )?;
        for (ii, &i) in free_idx.iter().enumerate() {
            direction_out[i] = d_free[ii];
        }

        // Enforce primal feasibility for bound-constrained coefficients.
        let mut hit_idx: Option<usize> = None;
        let mut best_alpha = 1.0_f64;
        for &i in &free_idx {
            let lb = lower_bounds[i];
            if !lb.is_finite() {
                continue;
            }
            let slack = beta[i] - lb;
            let di = direction_out[i];
            if let Some(alpha_i) = boundary_hit_step_fraction(slack, di, best_alpha) {
                best_alpha = alpha_i;
                hit_idx = Some(i);
            }
        }
        if let Some(i_hit) = hit_idx {
            for i in 0..p {
                direction_out[i] *= best_alpha;
            }
            active[i_hit] = true;
            continue;
        }

        // Dual feasibility belongs to the same quadratic model as the free
        // solve. Using a different Hessian (or dropping `H d`) makes release and
        // entry mutually inconsistent and can cycle forever (gam#979).
        let hd = fast_av(hessian, direction_out);
        if let Some(idx) = select_active_set_release(gradient, &hd, &active_idx, use_blands) {
            active[idx] = false;
            continue;
        }

        if let Some(hint) = active_hint {
            hint.clear();
            hint.extend((0..p).filter(|&i| active[i]));
        }
        return Ok(());
    }

    Err(EstimationError::InvalidInput(format!(
        "lower-bound active-set QP did not reach a consistent primal/dual KKT set in {max_iters} pivots"
    )))
}

/// Reduce a constraint matrix to full row rank using column-pivoted QR on A^T.
///
/// Given k constraint rows in R^p, computes the numerical row rank r via
/// pivoted QR of A^T (p × k) with a tolerance scaled to `eps · max(k, p) ·
/// |R₀₀|`, and retains only the r pivot rows.  Dropped rows have their
/// group membership merged into the most-aligned kept row so that the
/// active-set QP can still release the underlying original constraints via
/// multiplier signs.
///
/// This is a shared numerical primitive used by both the PIRLS and
/// custom-family active-set solvers.
pub(super) fn solve_newton_directionwith_linear_constraints(
    hessian: &Array2<f64>,
    gradient: &Array1<f64>,
    beta: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
    direction_out: &mut Array1<f64>,
    active_hint: Option<&mut Vec<usize>>,
) -> Result<(), EstimationError> {
    active_set::solve_newton_direction_with_linear_constraints(
        hessian,
        gradient,
        beta,
        constraints,
        direction_out,
        active_hint,
    )
}
