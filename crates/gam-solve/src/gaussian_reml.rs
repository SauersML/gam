use crate::estimate::EstimationError;
use crate::exact_jet_objective::certified_newton_minimum;
use faer::Side;
use gam_linalg::faer_ndarray::{
    FaerArrayView, FaerCholesky, FaerEigh, FaerSvd, fast_ab, fast_atb, fast_xt_diag_x,
    fast_xt_diag_y, rrqr_with_permutation,
};
use gam_linalg::matrix::array2_bits_fingerprint;
use gam_linalg::roundoff::{UNIT_ROUNDOFF, accumulation_growth};
use gam_problem::StationarityStandard;
use gam_terms::construction::CanonicalPenalty;
use gam_terms::smooth::BlockwisePenalty;
use ndarray::{
    Array1, Array2, Array3, ArrayView1, ArrayView2, ArrayView3, Axis, s,
};
use opt::{DecrementBands, ObjectiveEvalError, SecondOrderSample};
use rayon::prelude::*;

const EIGEN_REL_TOL: f64 = 1.0e-10;

/// Canonical coefficient-domain contract for the raw multi-block Gaussian
/// REML entry point.
///
/// Every block is classified once by the terms-layer spectral policy.  The
/// resulting roots define both the nullities supplied to the forward REML
/// objective and the augmented operator whose full column rank identifies the
/// coefficient map:
///
/// ```text
/// A(lambda) = [sqrt(W) X; sqrt(lambda_1) R_1; ...; sqrt(lambda_F) R_F].
/// ```
///
/// Thus forward and backward cannot disagree about penalty rank, and a shared
/// design/penalty null direction is rejected before an optimizer can mint
/// gauge-dependent coefficients.  There is deliberately no ridge, spectral
/// floor, pseudoinverse coefficient solve, or compatibility fallback.
#[derive(Clone)]
pub(crate) struct GaussianRemlBlocksDomain {
    p_total: usize,
    canonical_penalties: Vec<CanonicalPenalty>,
    nullspace_dims: Vec<usize>,
}

impl GaussianRemlBlocksDomain {
    pub(crate) fn from_blockwise_penalties(
        p_total: usize,
        penalties: &[BlockwisePenalty],
    ) -> Result<Self, EstimationError> {
        if p_total == 0 || penalties.is_empty() {
            return Err(EstimationError::InvalidInput(
                "block Gaussian REML domain requires at least one coefficient and one penalty block"
                    .to_string(),
            ));
        }

        let mut canonical_penalties = Vec::with_capacity(penalties.len());
        let mut nullspace_dims = Vec::with_capacity(penalties.len());
        let mut expected_start = 0_usize;
        for (block, penalty) in penalties.iter().enumerate() {
            if penalty.col_range.start != expected_start
                || penalty.col_range.end <= penalty.col_range.start
            {
                return Err(EstimationError::InvalidInput(format!(
                    "block Gaussian REML penalties must form a non-empty contiguous partition: \
                     block {block} has range {:?}, expected start {expected_start}",
                    penalty.col_range
                )));
            }
            expected_start = penalty.col_range.end;

            let spec = gam_terms::PenaltySpec::from_blockwise_ref(penalty);
            let canonical = gam_terms::construction::canonicalize_penalty_spec(
                &spec,
                p_total,
                block,
                "block Gaussian REML domain",
            )?
            .ok_or_else(|| {
                EstimationError::InvalidInput(format!(
                    "block Gaussian REML penalty {block} has no positive-curvature direction"
                ))
            })?;
            let block_dim = canonical.block_dim();
            let rank = canonical.rank();
            if rank + canonical.nullity != block_dim {
                return Err(EstimationError::InvalidInput(format!(
                    "block Gaussian REML penalty {block} is not positive semidefinite under the \
                     canonical spectral classification: rank={rank}, nullity={}, dimension={block_dim}",
                    canonical.nullity
                )));
            }
            if canonical.positive_eigenvalues.len() != rank {
                return Err(EstimationError::InvalidInput(format!(
                    "block Gaussian REML penalty {block} canonical root/eigenspectrum mismatch: \
                     root rank={rank}, positive eigenvalues={}",
                    canonical.positive_eigenvalues.len()
                )));
            }
            nullspace_dims.push(canonical.nullity);
            canonical_penalties.push(canonical);
        }
        if expected_start != p_total {
            return Err(EstimationError::InvalidInput(format!(
                "block Gaussian REML penalty partition ends at {expected_start}, \
                 but the joint design has {p_total} columns"
            )));
        }

        Ok(Self {
            p_total,
            canonical_penalties,
            nullspace_dims,
        })
    }

    #[inline]
    pub fn nullspace_dims(&self) -> &[usize] {
        &self.nullspace_dims
    }

    fn local_penalties(&self) -> Vec<Array2<f64>> {
        self.canonical_penalties
            .iter()
            .map(CanonicalPenalty::local_penalty)
            .collect()
    }

    fn penalty_eigenbasis(&self) -> Result<(Array2<f64>, Array1<f64>), EstimationError> {
        let mut basis = Array2::<f64>::zeros((self.p_total, self.p_total));
        let mut spectrum = Array1::<f64>::zeros(self.p_total);
        for penalty in &self.canonical_penalties {
            let start = penalty.col_range.start;
            for (mode, &delta) in penalty.positive_eigenvalues.iter().enumerate() {
                spectrum[start + mode] = delta;
                for row in 0..penalty.block_dim() {
                    basis[[start + row, start + mode]] = penalty.root[[mode, row]] / delta.sqrt();
                }
            }
            if penalty.nullity > 0 {
                let (null_basis, rank) =
                    gam_linalg::faer_ndarray::rrqr_nullspace_basis(&penalty.root.t().to_owned())
                        .map_err(EstimationError::LinearSystemSolveFailed)?;
                if rank != penalty.rank() {
                    crate::bail_invalid_estim!(
                        "canonical block penalty root has inconsistent rank"
                    );
                }
                basis
                    .slice_mut(s![
                        penalty.col_range.clone(),
                        start + rank..penalty.col_range.end
                    ])
                    .assign(&null_basis);
            }
        }
        Ok((basis, spectrum))
    }

    fn normal_matrix(
        &self,
        xtwx: &Array2<f64>,
        lambdas: ArrayView1<'_, f64>,
    ) -> Result<Array2<f64>, EstimationError> {
        if xtwx.dim() != (self.p_total, self.p_total) {
            return Err(EstimationError::InvalidInput(format!(
                "block Gaussian REML Gram shape mismatch: expected {}x{}, got {}x{}",
                self.p_total,
                self.p_total,
                xtwx.nrows(),
                xtwx.ncols()
            )));
        }
        if lambdas.len() != self.canonical_penalties.len() {
            return Err(EstimationError::InvalidInput(format!(
                "block Gaussian REML lambda count mismatch: expected {}, got {}",
                self.canonical_penalties.len(),
                lambdas.len()
            )));
        }
        let mut normal = xtwx.clone();
        for (block, penalty) in self.canonical_penalties.iter().enumerate() {
            let lambda = lambdas[block];
            if !lambda.is_finite() || lambda <= 0.0 {
                return Err(EstimationError::InvalidInput(format!(
                    "block Gaussian REML lambda[{block}] must be finite and positive; got {lambda}"
                )));
            }
            penalty.accumulate_weighted(&mut normal, lambda);
        }
        gam_linalg::matrix::symmetrize_in_place(&mut normal);
        Ok(normal)
    }

    /// Moore-Penrose inverse on the canonical positive-curvature range.
    ///
    /// This is not a coefficient-solve fallback: it is the derivative of the
    /// REML penalty pseudo-determinant.  Building it from the already
    /// classified root/eigenvalue pairs prevents a second rank policy from
    /// silently changing the differentiated objective.
    fn penalty_pseudoinverses(&self) -> Result<Vec<Array2<f64>>, EstimationError> {
        let mut out = Vec::with_capacity(self.canonical_penalties.len());
        for (block, penalty) in self.canonical_penalties.iter().enumerate() {
            let k = penalty.block_dim();
            let mut pinv = Array2::<f64>::zeros((k, k));
            for (row, &eigenvalue) in penalty.positive_eigenvalues.iter().enumerate() {
                if !eigenvalue.is_finite() || eigenvalue <= 0.0 {
                    return Err(EstimationError::InvalidInput(format!(
                        "block Gaussian REML penalty {block} has invalid canonical positive \
                         eigenvalue {row}: {eigenvalue}"
                    )));
                }
                let scale = 1.0 / (eigenvalue * eigenvalue);
                for i in 0..k {
                    for j in 0..k {
                        pinv[[i, j]] += scale * penalty.root[[row, i]] * penalty.root[[row, j]];
                    }
                }
            }
            if pinv.iter().any(|value| !value.is_finite()) {
                return Err(EstimationError::InvalidInput(format!(
                    "block Gaussian REML penalty {block} canonical pseudoinverse is not representable"
                )));
            }
            out.push(pinv);
        }
        Ok(out)
    }

    /// Certify that the supplied design and positive penalty scales determine
    /// a unique coefficient vector, returning the exact normal matrix used by
    /// the strict solve.
    pub(crate) fn certify_joint_coefficient_map(
        &self,
        design: ArrayView2<'_, f64>,
        weights: ArrayView1<'_, f64>,
        lambdas: ArrayView1<'_, f64>,
    ) -> Result<Array2<f64>, EstimationError> {
        if design.ncols() != self.p_total || weights.len() != design.nrows() {
            return Err(EstimationError::InvalidInput(format!(
                "block Gaussian REML domain shape mismatch: design={}x{}, weights={}, coefficients={}",
                design.nrows(),
                design.ncols(),
                weights.len(),
                self.p_total
            )));
        }
        if lambdas.len() != self.canonical_penalties.len() {
            return Err(EstimationError::InvalidInput(format!(
                "block Gaussian REML lambda count mismatch: expected {}, got {}",
                self.canonical_penalties.len(),
                lambdas.len()
            )));
        }
        if let Some(((row, col), value)) =
            design.indexed_iter().find(|(_, value)| !value.is_finite())
        {
            return Err(EstimationError::InvalidInput(format!(
                "block Gaussian REML design[{row},{col}] must be finite; got {value}"
            )));
        }
        if let Some((row, value)) = weights
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite() || **value < 0.0)
        {
            return Err(EstimationError::InvalidInput(format!(
                "block Gaussian REML weights[{row}] must be finite and non-negative; got {value}"
            )));
        }
        if let Some((block, value)) = lambdas
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite() || **value <= 0.0)
        {
            return Err(EstimationError::InvalidInput(format!(
                "block Gaussian REML lambda[{block}] must be finite and positive; got {value}"
            )));
        }

        let augmented_rows = design.nrows()
            + self
                .canonical_penalties
                .iter()
                .map(CanonicalPenalty::rank)
                .sum::<usize>();
        let mut augmented = Array2::<f64>::zeros((augmented_rows, self.p_total));
        for row in 0..design.nrows() {
            let scale = weights[row].sqrt();
            for col in 0..self.p_total {
                augmented[[row, col]] = scale * design[[row, col]];
            }
        }
        let mut augmented_row = design.nrows();
        for (block, penalty) in self.canonical_penalties.iter().enumerate() {
            let scale = lambdas[block].sqrt();
            for root_row in 0..penalty.rank() {
                for local_col in 0..penalty.block_dim() {
                    augmented[[
                        augmented_row + root_row,
                        penalty.col_range.start + local_col,
                    ]] = scale * penalty.root[[root_row, local_col]];
                }
            }
            augmented_row += penalty.rank();
        }

        let rank = rrqr_with_permutation(&augmented)
            .map_err(|error| {
                EstimationError::InvalidInput(format!(
                    "block Gaussian REML augmented-rank certificate failed: {error}"
                ))
            })?
            .rank;
        if rank != self.p_total {
            return Err(EstimationError::InvalidInput(format!(
                "block Gaussian REML joint coefficient map is not identified: \
                 augmented operator [sqrt(W)X; sqrt(lambda_k)R_k] has numerical \
                 rank {rank} < {}; constrain shared design/penalty-null directions \
                 before fitting",
                self.p_total
            )));
        }

        let xtwx = fast_xt_diag_x(&design, &weights);
        let normal = self.normal_matrix(&xtwx, lambdas)?;
        // `normal_matrix` symmetrizes `XᵀWX + Σ λ_k S_k` before returning it.
        gam_linalg::utils::certified_spd_factorize(
            &normal,
            gam_linalg::roundoff::SymmetricAssembly::Mirrored,
            "block Gaussian REML penalized normal matrix",
        )
        .map_err(|error| {
            EstimationError::InvalidInput(format!(
                "block Gaussian REML requires an exact SPD penalized normal matrix: {error}"
            ))
        })?;
        Ok(normal)
    }
}

#[derive(Clone, Debug)]
pub struct GaussianRemlBlocksResult {
    pub coefficients: Array2<f64>,
    pub fitted: Array2<f64>,
    pub lambdas: Array1<f64>,
    pub log_lambdas: Array1<f64>,
    pub reml_score: f64,
    pub edf: Array1<f64>,
}

struct GaussianRemlBlocksProfile {
    domain: GaussianRemlBlocksDomain,
    design: Array2<f64>,
    weights: Array1<f64>,
    y: Array1<f64>,
    xtwx: Array2<f64>,
    xtwy: Array1<f64>,
    nu: f64,
    observation_measure: TermDerivs,
    penalty_basis: Array2<f64>,
    penalty_spectrum: Array1<f64>,
}

struct GaussianRemlBlocksProfileEval {
    cost: f64,
    gradient: Array1<f64>,
    hessian: Array2<f64>,
    lambdas: Array1<f64>,
    coefficients: Array1<f64>,
    fitted: Array1<f64>,
    edf: Array1<f64>,
    /// The rounding bands the Newton-decrement certificate decides this
    /// evaluation against (see [`GaussianRemlBlocksProfile::evaluate`]).
    bands: DecrementBands,
}

impl GaussianRemlBlocksProfile {
    fn evaluate(
        &self,
        rhos: ArrayView1<'_, f64>,
    ) -> Result<GaussianRemlBlocksProfileEval, EstimationError> {
        let f_blocks = self.domain.canonical_penalties.len();
        if rhos.len() != f_blocks {
            return Err(EstimationError::InvalidInput(format!(
                "block Gaussian REML rho count mismatch: expected {f_blocks}, got {}",
                rhos.len()
            )));
        }
        let lambdas = Array1::from_vec(
            gam_problem::checked_exp_log_strengths(rhos.iter().copied())
                .map_err(|error| EstimationError::InvalidInput(error.to_string()))?,
        );
        // Rotate into the canonical penalty eigenbasis BEFORE λ is applied,
        // then equilibrate each mode. The penalty is exactly diagonal in this
        // frame, so its range cannot contaminate data-scale null directions.
        let p = self.domain.p_total;
        let mut scaled_penalty = Array1::<f64>::zeros(p);
        let mut scales = Array1::<f64>::zeros(p);
        for (block, penalty) in self.domain.canonical_penalties.iter().enumerate() {
            for index in penalty.col_range.clone() {
                let curvature = lambdas[block] * self.penalty_spectrum[index];
                scales[index] = (self.xtwx[[index, index]] + curvature).sqrt().recip();
                scaled_penalty[index] = curvature * scales[index] * scales[index];
            }
        }
        let mut normal =
            Array2::from_shape_fn((p, p), |(i, j)| self.xtwx[[i, j]] * scales[i] * scales[j]);
        for index in 0..p {
            normal[[index, index]] += scaled_penalty[index];
        }
        let factor =
            normal
                .cholesky(Side::Lower)
                .map_err(|error| EstimationError::TrialPointRefused {
                    reason: format!(
                        "block Gaussian REML equilibrated factorization failed at this rho: {error}"
                    ),
                })?;
        let inverse = factor.solve_mat(&Array2::<f64>::eye(p));
        let logdet_normal = 2.0
            * (factor.diag().iter().map(|value| value.ln()).sum::<f64>()
                - scales.iter().map(|value| value.ln()).sum::<f64>());
        if !logdet_normal.is_finite() {
            return Err(EstimationError::TrialPointRefused {
                reason: "block Gaussian REML penalized normal log-determinant is not finite"
                    .to_string(),
            });
        }

        let scaled_rhs = &self.xtwy * &scales;
        let scaled_coefficients = factor.solvevec(&scaled_rhs);
        // `q(s)` is quadratic in the scaled coefficients with Hessian `2N`, so the
        // solve's residual `ρ = N·ŝ − c` leaves `q(ŝ) = q* + ρᵀN⁻¹ρ` exactly.
        let normal_residual = normal.dot(&scaled_coefficients) - &scaled_rhs;
        let residual_excess = normal_residual.dot(&inverse.dot(&normal_residual));
        let coefficients = self.penalty_basis.dot(&(&scaled_coefficients * &scales));
        let fitted = self.design.dot(&coefficients);
        let residual = &self.y - &fitted;

        // q = y'Wy - b'K^-1b = r'Wr + beta'P beta.  The right-hand form is a
        // sum of non-negative terms and remains representable for nearly
        // interpolating designs; replacing a non-positive q by a floor would
        // change both the objective and the VJP, so the profile is refused.
        let mut q = residual
            .iter()
            .zip(self.weights.iter())
            .map(|(&value, &weight)| weight * value * value)
            .sum::<f64>();
        let mut logdet_penalty = 0.0_f64;
        let mut p_betas = Vec::with_capacity(f_blocks);
        let mut rp_matrices = Vec::with_capacity(f_blocks);
        let mut b_values = Array1::<f64>::zeros(f_blocks);
        let mut t_values = Array1::<f64>::zeros(f_blocks);
        let mut edf = Array1::<f64>::zeros(f_blocks);
        for (block, penalty) in self.domain.canonical_penalties.iter().enumerate() {
            let start = penalty.col_range.start;
            let end = penalty.col_range.end;
            let mut p_beta = Array1::<f64>::zeros(self.domain.p_total);
            for local in 0..penalty.block_dim() {
                let index = start + local;
                p_beta[index] = scaled_penalty[index] * scaled_coefficients[index];
            }
            let b_value = scaled_coefficients.dot(&p_beta);
            q += b_value;
            b_values[block] = b_value;

            let mut rp = Array2::<f64>::zeros((self.domain.p_total, self.domain.p_total));
            for index in start..end {
                rp.column_mut(index)
                    .assign(&(&inverse.column(index) * scaled_penalty[index]));
            }
            let trace = (0..penalty.block_dim())
                .map(|local| rp[[start + local, start + local]])
                .sum::<f64>();
            t_values[block] = trace;
            edf[block] = penalty.block_dim() as f64 - trace;
            logdet_penalty += penalty
                .positive_eigenvalues
                .iter()
                .map(|eigenvalue| eigenvalue.ln())
                .sum::<f64>()
                + penalty.rank() as f64 * rhos[block];
            p_betas.push(p_beta);
            rp_matrices.push(rp);
        }
        if !q.is_finite() || q <= 0.0 {
            return Err(EstimationError::TrialPointRefused {
                reason: format!(
                    "block Gaussian REML profiled residual quadratic form must be finite and positive; got {q}"
                ),
            });
        }
        if !logdet_penalty.is_finite() {
            return Err(EstimationError::InvalidInput(
                "block Gaussian REML penalty pseudo-log-determinant is not finite".to_string(),
            ));
        }

        // The value reads `q` only through `½·ν·ln q`, so the excess the residual
        // leaves in it is `−½·ν·ln(1 − ρᵀN⁻¹ρ/q)`: exact, and infinite where the
        // residual bounds nothing.
        let relative_excess = residual_excess / q;
        let inner_residual_energy = if relative_excess < 1.0 {
            -0.5 * self.nu * (-relative_excess).ln_1p()
        } else {
            f64::INFINITY
        };

        let tau = self.nu / q;
        let tau_q = -self.nu / (q * q);
        let cost = 0.5
            * (self.nu * (1.0 + (2.0 * std::f64::consts::PI * q / self.nu).ln()) + logdet_normal
                - logdet_penalty)
            + self.observation_measure.value;
        let mut gradient = Array1::<f64>::zeros(f_blocks);
        for block in 0..f_blocks {
            gradient[block] = 0.5
                * (t_values[block] - self.domain.canonical_penalties[block].rank() as f64
                    + tau * b_values[block]);
        }

        let mut hessian = Array2::<f64>::zeros((f_blocks, f_blocks));
        let mut hessian_magnitude = Array2::<f64>::zeros((f_blocks, f_blocks));
        for k in 0..f_blocks {
            for j in 0..f_blocks {
                let trace_pair = gam_linalg::utils::trace_of_product(
                    rp_matrices[k].view(),
                    rp_matrices[j].view(),
                );
                let beta_pk_r_pj_beta = p_betas[k].dot(&inverse.dot(&p_betas[j]));
                let diagonal_trace = if k == j { t_values[k] } else { 0.0 };
                let diagonal_energy = if k == j { b_values[k] } else { 0.0 };
                hessian[[k, j]] = 0.5
                    * (diagonal_trace - trace_pair
                        + tau_q * b_values[k] * b_values[j]
                        + tau * (diagonal_energy - 2.0 * beta_pk_r_pj_beta));
                hessian_magnitude[[k, j]] = 0.5
                    * (diagonal_trace
                        + trace_pair.abs()
                        + tau_q.abs() * b_values[k] * b_values[j]
                        + tau * (diagonal_energy + 2.0 * beta_pk_r_pj_beta.abs()));
            }
        }
        gam_linalg::matrix::symmetrize_in_place(&mut hessian);

        // The bands the Newton-decrement certificate decides against, each the
        // growth factor of this evaluation's longest accumulation (`n` rows into
        // `XᵀWX` and `q`, `p²` products into a solve or a trace, the same count
        // the outer engine charges a REML evaluation) times the magnitudes of
        // the terms its quantity is summed from. The value also carries the
        // exact excess the normal-equation residual leaves in `q`. Its bar is
        // its own rounding band: the decrement left to the minimum is certified
        // once one evaluation of `V` cannot resolve it. The paired backward
        // (`gaussian_reml_fit_blocks_backward_analytic`) is the envelope-theorem
        // derivative, exact only where `∂V/∂ρ = 0`; a point certified at the
        // criterion's statistical resolution `1/(2n)` instead left `|∂V/∂ρ|`
        // near `1e-3` and every VJP off by `(∂V/∂ρ)·dρ̂/d(input)`.
        let growth = accumulation_growth(self.y.len() + p * p);
        // Each `y − Xβ` rounds in proportion to its terms, not to the residual they leave. Beside a
        // steep column the terms are a million times larger.
        let residual_growth = accumulation_growth(p + 1)
            * self
                .design
                .outer_iter()
                .zip(self.y.iter().zip(self.weights.iter().zip(residual.iter())))
                .map(|(row, (&response, (&weight, &left)))| {
                    let terms: f64 = row.iter().zip(&coefficients).map(|(x, beta)| (x * beta).abs()).sum();
                    2.0 * weight * left.abs() * (response.abs() + terms)
                })
                .sum::<f64>()
            / q;
        let logdet_normal_magnitude = 2.0
            * (factor.diag().iter().map(|value| value.ln().abs()).sum::<f64>()
                + scales.iter().map(|value| value.ln().abs()).sum::<f64>());
        let logdet_penalty_magnitude = self
            .domain
            .canonical_penalties
            .iter()
            .zip(rhos.iter())
            .map(|(penalty, rho)| {
                penalty
                    .positive_eigenvalues
                    .iter()
                    .map(|eigenvalue| eigenvalue.ln().abs())
                    .sum::<f64>()
                    + penalty.rank() as f64 * rho.abs()
            })
            .sum::<f64>();
        let objective_band = growth
            * (0.5
                * (self.nu * (1.0 + (2.0 * std::f64::consts::PI * q / self.nu).ln().abs())
                    + logdet_normal_magnitude
                    + logdet_penalty_magnitude)
                + self.observation_measure.value.abs())
            + 0.5 * self.nu * residual_growth
            + inner_residual_energy;
        let gradient_band = Array1::from_iter((0..f_blocks).map(|block| {
            0.5 * (growth * (t_values[block] + self.domain.canonical_penalties[block].rank() as f64)
                + (growth + residual_growth) * tau * b_values[block])
        }));
        let hessian_band = (growth + 2.0 * residual_growth) * hessian_magnitude.iter().map(|value| value * value).sum::<f64>().sqrt();
        let bands = DecrementBands {
            objective: objective_band,
            tolerance: objective_band,
            gradient: gradient_band,
            hessian: hessian_band,
        };
        if !cost.is_finite()
            || coefficients.iter().any(|value| !value.is_finite())
            || fitted.iter().any(|value| !value.is_finite())
            || edf.iter().any(|value| !value.is_finite())
            || gradient.iter().any(|value| !value.is_finite())
            || hessian.iter().any(|value| !value.is_finite())
            || !(objective_band.is_finite() && hessian_band.is_finite())
        {
            return Err(EstimationError::TrialPointRefused {
                reason: "block Gaussian REML profile evaluation produced a non-finite value"
                    .to_string(),
            });
        }

        Ok(GaussianRemlBlocksProfileEval {
            cost,
            gradient,
            hessian,
            lambdas,
            coefficients,
            fitted,
            edf,
            bands,
        })
    }

    /// The evaluation at `rhos` as the exact jet the certified Newton trust
    /// region minimises.
    fn jet(&self, rhos: &Array1<f64>) -> Result<SecondOrderSample, ObjectiveEvalError> {
        self.evaluate(rhos.view())
            .map(|evaluated| SecondOrderSample {
                value: evaluated.cost,
                gradient: evaluated.gradient,
                hessian: Some(evaluated.hessian),
                decrement_bands: Some(evaluated.bands),
            })
            .map_err(|error| ObjectiveEvalError::recoverable(error.to_string()))
    }
}

/// Exact profiled Gaussian REML for a joint additive design with one
/// smoothing parameter per coefficient block.
///
/// The scalar value, score, Hessian, and analytic backward all use the same
/// criterion
///
/// `V = 1/2 { nu [1 + log(2 pi q / nu)] + log|K| - log|P|_+ }`,
///
/// where `K = X'WX + P`, `P = blockdiag(lambda_k S_k)`, and
/// `q = y'Wy - (X'Wy)' K^-1 (X'Wy)`.  The one-block case deliberately reduces
/// through the established grid-free scalar solver, making that algebraic
/// reduction exact rather than merely numerically close.
pub fn gaussian_reml_fit_blocks_exact(
    designs: &[Array2<f64>],
    penalties: &[Array2<f64>],
    y: ArrayView1<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    init_rhos: Option<&[f64]>,
) -> Result<GaussianRemlBlocksResult, EstimationError> {
    let f_blocks = designs.len();
    if f_blocks == 0 || penalties.len() != f_blocks {
        return Err(EstimationError::InvalidInput(format!(
            "exact block Gaussian REML requires equal non-zero design and penalty block counts; \
             got designs={}, penalties={}",
            f_blocks,
            penalties.len()
        )));
    }
    if let Some(rhos) = init_rhos {
        if rhos.len() != f_blocks {
            return Err(EstimationError::InvalidInput(format!(
                "exact block Gaussian REML init_rhos length mismatch: expected {f_blocks}, got {}",
                rhos.len()
            )));
        }
        if let Some((block, value)) = rhos
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(EstimationError::InvalidInput(format!(
                "exact block Gaussian REML init_rhos[{block}] must be finite; got {value}"
            )));
        }
    }

    let n = y.len();
    if n == 0 {
        return Err(EstimationError::InvalidInput(
            "exact block Gaussian REML requires at least one observation".to_string(),
        ));
    }
    if let Some((row, value)) = y.iter().enumerate().find(|(_, value)| !value.is_finite()) {
        return Err(EstimationError::InvalidInput(format!(
            "exact block Gaussian REML y[{row}] must be finite; got {value}"
        )));
    }

    let mut offsets = Vec::with_capacity(f_blocks + 1);
    offsets.push(0_usize);
    let mut p_total = 0_usize;
    for (block, (design, penalty)) in designs.iter().zip(penalties.iter()).enumerate() {
        if design.nrows() != n {
            return Err(EstimationError::InvalidInput(format!(
                "exact block Gaussian REML designs[{block}] has {} rows, expected {n}",
                design.nrows()
            )));
        }
        if design.ncols() == 0 || penalty.dim() != (design.ncols(), design.ncols()) {
            return Err(EstimationError::InvalidInput(format!(
                "exact block Gaussian REML block {block} requires a non-empty square penalty \
                 matching its {} design columns; got {}x{}",
                design.ncols(),
                penalty.nrows(),
                penalty.ncols()
            )));
        }
        if let Some(((row, col), value)) =
            design.indexed_iter().find(|(_, value)| !value.is_finite())
        {
            return Err(EstimationError::InvalidInput(format!(
                "exact block Gaussian REML designs[{block}][{row},{col}] must be finite; got {value}"
            )));
        }
        if let Some(((row, col), value)) =
            penalty.indexed_iter().find(|(_, value)| !value.is_finite())
        {
            return Err(EstimationError::InvalidInput(format!(
                "exact block Gaussian REML penalties[{block}][{row},{col}] must be finite; got {value}"
            )));
        }
        p_total += design.ncols();
        offsets.push(p_total);
    }

    let weight = gaussian_reml_weights(n, weights)?;
    let mut design = Array2::<f64>::zeros((n, p_total));
    let mut blockwise_penalties = Vec::with_capacity(f_blocks);
    for block in 0..f_blocks {
        design
            .slice_mut(s![.., offsets[block]..offsets[block + 1]])
            .assign(&designs[block]);
        blockwise_penalties.push(BlockwisePenalty::new(
            offsets[block]..offsets[block + 1],
            penalties[block].clone(),
        ));
    }
    let domain = GaussianRemlBlocksDomain::from_blockwise_penalties(p_total, &blockwise_penalties)?;
    let unit_lambdas = Array1::<f64>::ones(f_blocks);
    domain.certify_joint_coefficient_map(design.view(), weight.view(), unit_lambdas.view())?;

    let n_effective = effective_observation_count(weight.view());
    let nullity = domain.nullspace_dims.iter().sum::<usize>();
    if n_effective <= nullity {
        return Err(EstimationError::InvalidInput(format!(
            "exact block Gaussian REML requires more positive-weight rows than total penalty \
             nullity; got n_effective={n_effective}, nullity={nullity}"
        )));
    }

    if f_blocks == 1 {
        // The scalar solver whitens by X'WX.  Certify that exact matrix before
        // delegating so this block entry point rejects a singular Gram with
        // the certified factorization's diagnosis.
        let xtwx = fast_xt_diag_x(&design.view(), &weight.view());
        // `fast_xt_diag_x` mirrors its Gram on every backend.
        gam_linalg::utils::certified_spd_factorize(
            &xtwx,
            gam_linalg::roundoff::SymmetricAssembly::Mirrored,
            "one-block Gaussian REML unpenalized normal matrix",
        )
        .map_err(|error| {
            EstimationError::InvalidInput(format!(
                "one-block Gaussian REML requires an exact SPD unpenalized normal matrix: {error}"
            ))
        })?;
        let scalar = gaussian_reml_closed_form(
            design.view(),
            y,
            penalties[0].view(),
            Some(weight.view()),
            init_rhos.map(|rhos| rhos[0]),
        )?;
        let lambdas = Array1::from_elem(1, scalar.lambda);
        domain.certify_joint_coefficient_map(design.view(), weight.view(), lambdas.view())?;
        return Ok(GaussianRemlBlocksResult {
            coefficients: scalar.coefficients.insert_axis(Axis(1)),
            fitted: scalar.fitted.insert_axis(Axis(1)),
            lambdas,
            log_lambdas: Array1::from_elem(1, scalar.rho),
            reml_score: scalar.reml_score,
            edf: Array1::from_elem(1, scalar.edf),
        });
    }

    let xtwx = fast_xt_diag_x(&design.view(), &weight.view());
    let y_owned = y.to_owned();
    let y_matrix = y_owned.view().insert_axis(Axis(1));
    let xtwy = fast_xt_diag_y(&design.view(), &weight.view(), &y_matrix)
        .column(0)
        .to_owned();
    // #2812: the ρ domain is derived per block from the weighted design Gram
    // and the block's penalty; the outer start is clamped into the same domain.
    let (mut rho_lower, rho_upper) = crate::estimate::rho_domain::resolvability_domain_from_gram_blocks(
        &xtwx,
        blockwise_penalties
            .iter()
            .map(|penalty| (penalty.col_range.clone(), &penalty.local)),
        f_blocks,
    );
    let (penalty_basis, penalty_spectrum) = domain.penalty_eigenbasis()?;
    let rotated_design = design.dot(&penalty_basis);
    let rotated_gram = fast_xt_diag_x(&rotated_design.view(), &weight.view());
    let rotated_rhs = penalty_basis.t().dot(&xtwy);
    let profile = GaussianRemlBlocksProfile {
        domain,
        design,
        observation_measure: gaussian_reml_observation_measure(weight.view(), 1),
        weights: weight,
        y: y_owned,
        xtwx: rotated_gram,
        xtwy: rotated_rhs,
        nu: (n_effective - nullity) as f64,
        penalty_basis,
        penalty_spectrum,
    };

    // A corner that can't be factored moves no edge. The search meets the same refusal if it goes
    // there.
    if let Ok(free) = profile.evaluate(rho_lower.view()) {
        let square = |values: &Array1<f64>| {
            values.iter().zip(&profile.weights).map(|(v, w)| w * v * v).sum::<f64>()
        };
        let (left, total) = (square(&(&profile.y - &free.fitted)), square(&profile.y));
        let rounding = gam_linalg::roundoff::accumulation_band(p_total, total.sqrt());
        if left.sqrt() > rounding {
            for (edge, penalty) in rho_lower.iter_mut().zip(&profile.domain.canonical_penalties) {
                *edge = crate::estimate::rho_domain::lower_past_energy(
                    *edge,
                    left / profile.nu,
                    penalty.quadratic(&free.coefficients, 1.0),
                );
            }
        }
    }

    // One start: the caller's ρ, else the commensurate-curvature start of each
    // block (its data-curvature trace against its penalty trace), clamped into
    // the block's resolvability domain. The certified outer search refines it.
    let xtwx_diag = xtwx.diag();
    let start_rho = match init_rhos {
        Some(rhos) => Array1::from_iter(rhos.iter().copied()),
        None => Array1::from_iter(blockwise_penalties.iter().map(|penalty| {
            crate::seeding::commensurate_curvature_rho(
                xtwx_diag,
                penalty.col_range.clone(),
                penalty.local.diag().sum(),
            )
            .unwrap_or(0.0)
        })),
    };
    let start_rho = Array1::from_iter(start_rho.iter().enumerate().map(|(k, rho)| {
        rho.clamp(
            rho_lower.get(k).copied().unwrap_or(f64::NEG_INFINITY),
            rho_upper.get(k).copied().unwrap_or(f64::INFINITY),
        )
    }));
    // The minimiser is `opt`'s Newton trust region on the exact profiled jet,
    // projected onto each strength's resolvability domain, certified by the
    // Newton decrement against the jet's own rounding bands exactly as the
    // block-orthogonal route is. No iteration budget and no step clamp; anything
    // short of a certified stationary point is a typed error carrying the last
    // iterate, resumable through `init_rhos`. A projection writes the bound
    // itself, so a strength is on its face exactly when it equals it.
    let bounds = opt::Bounds::new(rho_lower, rho_upper, 0.0)
        .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
    let solution = certified_newton_minimum(start_rho.clone(), Some(bounds), None, |rhos| {
        profile.jet(rhos)
    })
    .map_err(|error| EstimationError::BlockRemlDidNotConverge {
        context: "exact block Gaussian REML",
        rho_checkpoint: error.last_point().unwrap_or(&start_rho).to_vec(),
        reason: error.to_string(),
    })?;
    let final_eval = profile.evaluate(solution.final_point.view())?;
    profile.domain.certify_joint_coefficient_map(
        profile.design.view(),
        profile.weights.view(),
        final_eval.lambdas.view(),
    )?;

    Ok(GaussianRemlBlocksResult {
        coefficients: final_eval.coefficients.insert_axis(Axis(1)),
        fitted: final_eval.fitted.insert_axis(Axis(1)),
        lambdas: final_eval.lambdas,
        log_lambdas: solution.final_point,
        reml_score: final_eval.cost,
        edf: final_eval.edf,
    })
}

/// Canonicalize a penalty matrix to its symmetric average.
///
/// Closed-form Gaussian REML treats `S` as symmetric throughout — the
/// eigendecomposition, the pseudo-determinant `log|S|₊`, the rank detector,
/// and every per-helper VJP all assume `S = Sᵀ`. To make that contract
/// explicit (rather than implicit in `eigh(Side::Lower)` reading the lower
/// triangle and silently ignoring the upper), every entry point that takes a
/// penalty matrix replaces it with `0.5 (S + Sᵀ)` before any downstream use.
/// For symmetric input this is a numerical no-op; for asymmetric input it
/// defines the function as operating on the symmetric average.
fn canonicalize_penalty(penalty: ArrayView2<'_, f64>) -> Array2<f64> {
    let p = penalty.nrows();
    let mut out = penalty.to_owned();
    for i in 0..p {
        for j in (i + 1)..p {
            let avg = 0.5 * (out[[i, j]] + out[[j, i]]);
            out[[i, j]] = avg;
            out[[j, i]] = avg;
        }
    }
    out
}

/// The simultaneous diagonalization of the pencil `(XᵀWX, S)` a closed-form fit runs on.
///
/// With `r = rank(W½X)`, the coefficient space splits into the `r` directions the data
/// observe and the `p − r` it does not (`p > n`, collinear or all-zero-weight columns).
/// The data-null block is identified only through the penalty: `S₀₀ = Z₀ᵀSZ₀` is SPD
/// exactly when `XᵀWX + S` is. Eliminating it (the Schur complement on `S₀₀`) leaves the
/// `r`-dimensional problem `(X_aᵀWX_a, S_eff)`, `X_a = X·Z₁`,
/// `S_eff = S₁₁ − S₁₀·S₀₀⁻¹·S₀₁`, which the fields below describe:
///
/// - `coefficient_basis` (`p × r`) is `T·C_a`, `T = Z₁ − Z₀·S₀₀⁻¹·S₀₁` the lift back to
///   coefficients and `C_a` the `X_aᵀWX_a`-whitened eigenbasis of `S_eff`, with
///   eigenvalues `penalty_eigenvalues` (length `r`) and rotation `eigenvectors` (`r × r`);
/// - `data_null_basis` (`p × (p − r)`) is `B₀ = Z₀·S₀₀^(-1/2)`: `B₀ᵀSB₀ = I`, `XᵀWX·B₀ = 0`,
///   and `Tᵀ·S·B₀ = 0`, so `[T·C_a, B₀]` diagonalizes both forms and
///   `H(λ)⁻¹ = Σ c·cᵀ/(1 + λδ) + B₀B₀ᵀ/λ` — the `δ → ∞` modes of the pencil;
/// - `penalty_rank = rank(S_eff) = rank(S) − (p − r)` and `nullity = r − penalty_rank`, which
///   is `S`'s own nullity; `logdet_xtwx = log|X_aᵀWX_a|` and
///   `logdet_penalty_positive = log|S|₊ − log|S₀₀|`.
///
/// Then `log|H(λ)| − log|λS|₊ = logdet_xtwx + Σ log(1 + λδ) − logdet_penalty_positive −
/// penalty_rank·ρ` exactly: the `(p − r)·ρ + log|S₀₀|` of the data-null block cancels
/// between the two determinants. A full-rank design has `r = p`, `Z₁ = I`, and an empty
/// `data_null_basis`.
#[derive(Clone, Debug)]
pub struct GaussianRemlEigenCache {
    pub penalty_eigenvalues: Array1<f64>,
    pub eigenvectors: Array2<f64>,
    pub coefficient_basis: Array2<f64>,
    pub data_null_basis: Array2<f64>,
    pub xtwx_fingerprint: u64,
    pub penalty_fingerprint: u64,
    pub logdet_xtwx: f64,
    pub logdet_penalty_positive: f64,
    pub penalty_rank: usize,
    pub nullity: usize,
}

impl GaussianRemlEigenCache {
    /// Return the eigenvalue under the same range classification used by REML.
    pub(crate) fn classified_penalty_eigenvalue(&self, index: usize) -> f64 {
        PenaltyRangeSpectrum::of(self).get(index)
    }

    /// `(XᵀWX + λS)⁻¹` assembled from the pencil's modes, data-null block included.
    pub fn inverse_hessian(&self, lambda: f64) -> Result<Array2<f64>, EstimationError> {
        gaussian_reml_inverse_hessian_from_cache(self, lambda)
    }
}

#[derive(Clone, Debug)]
pub struct GaussianRemlResult {
    pub lambda: f64,
    pub rho: f64,
    /// The ρ domain the search ran on (#2812); see `GaussianRemlMultiResult`.
    pub rho_domain: (f64, f64),
    pub coefficients: Array1<f64>,
    pub fitted: Array1<f64>,
    pub reml_score: f64,
    pub reml_grad_lambda: f64,
    pub reml_hess_lambda: f64,
    pub reml_grad_rho: f64,
    pub reml_hess_rho: f64,
    pub edf: f64,
    pub sigma2: f64,
    pub cache: GaussianRemlEigenCache,
}

#[derive(Clone, Debug)]
pub struct GaussianRemlMultiResult {
    pub lambda: f64,
    pub rho: f64,
    /// The ρ domain the search ran on (#2812): the resolvability interval of
    /// the penalty against the weighted design, `[ln ε − ln δ_max, −ln ε − ln δ_min]`
    /// over the positive penalty-range eigenvalues `δ`.
    pub rho_domain: (f64, f64),
    pub coefficients: Array2<f64>,
    pub fitted: Array2<f64>,
    pub reml_score: f64,
    /// Forward-error bound on `reml_score`, accumulated by the evaluator that
    /// produced it from the magnitudes of the log-determinants it differenced
    /// and the cancellation that formed each profiled deviance (#2729).
    ///
    /// `None` means NO bound was accumulated — the only producer of `Some` is
    /// the closed-form evaluator itself, so a result rebuilt from a serialized
    /// wire format (which does not carry it) says so rather than inventing one.
    /// A consumer that compares two REML scores must treat `None` as "this
    /// comparison has no established resolution", never as zero.
    pub reml_score_roundoff: Option<f64>,
    pub reml_grad_lambda: f64,
    pub reml_hess_lambda: f64,
    pub reml_grad_rho: f64,
    pub reml_hess_rho: f64,
    /// Forward-error bound on `reml_hess_rho`, accumulated by the same evaluator
    /// that produced it from the same term bounds.
    ///
    /// `None` means NO bound was accumulated, with exactly the meaning
    /// `reml_score_roundoff`'s `None` carries: a result rebuilt from a wire
    /// format says so rather than inventing one, and a consumer must treat it as
    /// "this curvature has no established resolution", never as zero. The
    /// implicit λ̂-root channel `−V_ρθ/V_ρρ` divides by this curvature, so a
    /// curvature that is not resolved above its own bound does not identify that
    /// channel at all.
    pub reml_hess_rho_roundoff: Option<f64>,
    pub edf: f64,
    pub sigma2: Array1<f64>,
    pub cache: GaussianRemlEigenCache,
}

#[derive(Clone, Debug)]
pub struct GaussianRemlFreeBScore {
    pub reml_score: f64,
    pub grad_coefficients: Array2<f64>,
    pub grad_penalty: Array2<f64>,
    pub grad_log_lambda: f64,
    pub fitted: Array2<f64>,
    pub sigma2: Array1<f64>,
    pub edf: f64,
}

#[derive(Clone, Debug)]
pub struct GaussianRemlBackwardResult {
    pub grad_x: Array2<f64>,
    pub grad_y: Array2<f64>,
    pub grad_penalty: Array2<f64>,
    /// Weight cotangent on the fixed positive-weight support. Excluded rows
    /// have zero cotangent; activating one changes the likelihood's dimension
    /// and is not a differentiable weight perturbation.
    pub grad_weights: Array1<f64>,
}

#[derive(Clone, Debug)]
pub struct GaussianRemlMultiBackwardProblem<'a> {
    pub x: ArrayView2<'a, f64>,
    pub y: ArrayView2<'a, f64>,
    pub weights: Option<ArrayView1<'a, f64>>,
    pub fit: &'a GaussianRemlMultiResult,
    pub grad_lambda: f64,
    pub grad_coefficients: Option<ArrayView2<'a, f64>>,
    pub grad_fitted: Option<ArrayView2<'a, f64>>,
    pub grad_reml_score: f64,
    pub grad_edf: f64,
}

#[derive(Clone, Debug)]
pub struct GaussianRemlBlockOrthogonalResult {
    pub coefficients: Vec<Array2<f64>>,
    pub fitted: Array2<f64>,
    pub lambdas: Array1<f64>,
    pub log_lambdas: Array1<f64>,
    pub reml_score: f64,
    pub edf: Array1<f64>,
}

#[derive(Clone)]
struct GaussianRemlPrepared {
    cache: GaussianRemlEigenCache,
    ywy: Array1<f64>,
    projected_rhs_squared: Array2<f64>,
    projected_rhs: Array2<f64>,
    /// `r0_j = ‖tail(Qᵀ·W½y_j)‖²` per output: the unpenalized residual deviance as a
    /// sum of squares (see [`rotated_weighted_response`]).
    unpenalized_residual: Array1<f64>,
    /// Number of rows with a strictly positive prior weight — the effective
    /// sample size that enters the REML residual degrees of freedom `ν`. Rows
    /// with weight `0` are excluded (see [`effective_observation_count`]).
    n_effective: usize,
    n_outputs: usize,
    /// Observation-density measure, rebuilt from this fit's weights. It is not
    /// a property of the reusable X'WX/penalty eigensystem.
    observation_measure: TermDerivs,
}

#[derive(Clone, Copy)]
struct ObjectiveEval {
    cost: f64,
    grad: f64,
    hess: f64,
    edf: f64,
    /// Forward-error bound on `cost`: the accumulated floating-point roundoff of
    /// the very additions and cancellations that produced it (#2729). Carried
    /// alongside the cost for the same reason `pairwise_mean_with_roundoff`
    /// carries one — a score compared against another score is only a decision
    /// above this magnitude; below it the comparison has no digits left.
    cost_roundoff: f64,
    /// Forward-error bound on `hess`, accumulated in lock-step with it from the
    /// same term bounds. A ρ-curvature at or below this magnitude was not
    /// resolved by the evaluation that produced it, so the implicit λ̂-root
    /// channel it would divide by is not identified.
    hess_roundoff: f64,
}

/// A single Gaussian closed-form REML objective term, carrying its analytic
/// VALUE together with its analytic ρ-GRADIENT and ρ-HESSIAN.
///
/// Single source of truth: each term's value and its (already hand-derived,
/// closed-form) ρ-derivatives are returned from ONE function body, so a future
/// edit to the value formula cannot silently leave the derivatives stale.
/// Mirrors the `PenaltyLogdetDerivs`-returning-tuple pattern used by the
/// unified outer evaluator — the structural cure for the objective↔gradient
/// desync class (#752/#748/#808). The three contributions are accumulated
/// through [`ObjectiveEval`] at one site, so they cannot drift apart.
#[derive(Clone, Copy)]
struct TermDerivs {
    value: f64,
    grad: f64,
    hess: f64,
    /// Forward-error bound on `value`, accumulated from the SAME intermediates
    /// the value is built from (#2729). Single-sourced with the value for the
    /// same reason the derivatives are: a bound derived anywhere else is a
    /// guess about an expression nobody evaluated.
    roundoff: f64,
    /// Forward-error bound on `hess`, for the same reason and from the same
    /// intermediates. The ρ-Hessian decides whether the implicit λ̂-root channel
    /// is differentiable at all, and that decision is only a measurement above
    /// this magnitude: a curvature inside its own rounding is a curvature the
    /// evaluation did not resolve, not a small one.
    hess_roundoff: f64,
}

/// Density change from whitened residual coordinates back to the observed
/// responses: `-D/2 log|W|` on the positive-weight support. Zero weights omit
/// observations entirely, including their density measure and residual DoF.
/// This term is constant in rho, but not in the observation weights. In
/// particular, an unchanged X'WX does not make it reusable across fits.
fn gaussian_reml_observation_measure(weights: ArrayView1<'_, f64>, n_outputs: usize) -> TermDerivs {
    let mut logdet = 0.0;
    let mut magnitude = 0.0;
    let mut active = 0_usize;
    for &weight in weights {
        if weight > 0.0 {
            let term = weight.ln();
            logdet += term;
            magnitude += term.abs();
            active += 1;
        }
    }
    let scale = -0.5 * n_outputs as f64;
    TermDerivs {
        value: scale * logdet,
        grad: 0.0,
        hess: 0.0,
        roundoff: scale.abs()
            * accumulation_growth(active.saturating_mul(2).saturating_add(2))
            * magnitude,
        // This term is constant in ρ, so its ρ-Hessian is the exact zero — not a
        // computed zero — and carries no error at all.
        hess_roundoff: 0.0,
    }
}

/// Complete the weight VJP in the same observed-coordinate measure as the
/// forward score, restricted to its fixed active support. There is no finite
/// derivative through activation of an excluded observation: its logarithmic
/// measure and the residual degrees of freedom both change at that boundary.
fn finish_gaussian_reml_weight_vjp(
    weights: ArrayView1<'_, f64>,
    n_outputs: usize,
    upstream_score: f64,
    gradient: &mut Array1<f64>,
) {
    let scale = -0.5 * n_outputs as f64 * upstream_score;
    for (&weight, value) in weights.iter().zip(gradient.iter_mut()) {
        if weight > 0.0 {
            *value += scale / weight;
        } else {
            *value = 0.0;
        }
    }
}

/// Boundary-stable kernels for one nonnegative affine mode
/// `t = exp(rho) * delta`.
///
/// Forming `t` first is numerically wrong at the finite rho boundaries: a
/// large, finite `log(t) = rho + log(delta)` can overflow even though all four
/// ratios below have finite limits.  Keeping the mode in log-space makes the
/// objective and both derivatives regular at both smoothing boundaries.
#[derive(Clone, Copy)]
struct ModalKernels {
    log_one_plus_t: f64,
    /// `t / (1 + t)`.
    u: f64,
    /// `1 / (1 + t)`.
    v: f64,
    /// `t / (1 + t)^2 = u * v`.
    w: f64,
    /// `t(1 - t) / (1 + t)^3 = u * v * (v - u)`.
    k: f64,
}

fn modal_kernels(rho: f64, delta: f64) -> ModalKernels {
    if delta == 0.0 {
        return ModalKernels {
            log_one_plus_t: 0.0,
            u: 0.0,
            v: 1.0,
            w: 0.0,
            k: 0.0,
        };
    }
    let log_t = rho + delta.ln();
    let (log_one_plus_t, u, v) = if log_t >= 0.0 {
        let reciprocal_t = (-log_t).exp();
        let v = reciprocal_t / (1.0 + reciprocal_t);
        (log_t + reciprocal_t.ln_1p(), 1.0 - v, v)
    } else {
        let t = log_t.exp();
        let u = t / (1.0 + t);
        (t.ln_1p(), u, 1.0 - u)
    };
    let w = u * v;
    ModalKernels {
        log_one_plus_t,
        u,
        v,
        w,
        k: w * (v - u),
    }
}

impl std::ops::AddAssign<TermDerivs> for ObjectiveEval {
    /// Fold a term's `(value, grad, hess)` triple into the running totals in
    /// lock-step, so value and derivative can never be added at separate sites.
    fn add_assign(&mut self, rhs: TermDerivs) {
        self.cost += rhs.value;
        self.grad += rhs.grad;
        self.hess += rhs.hess;
        // The term's own bound plus the rounding of THIS addition, priced on the
        // running total it just produced. The Hessian's bound folds the same way
        // from the same term, so value and curvature can no more disagree about
        // their resolution than they can about their arithmetic.
        self.cost_roundoff += rhs.roundoff + UNIT_ROUNDOFF * self.cost.abs();
        self.hess_roundoff += rhs.hess_roundoff + UNIT_ROUNDOFF * self.hess.abs();
    }
}

/// `½d·(log|H| − log|S|_+)` value with its analytic ρ-gradient/Hessian.
///
/// The penalty-eigenvalue sum produces all three quantities from the SAME
/// `t = λδ` intermediates in one pass, so the value (`log|1+t|`) and its
/// derivatives (`t/(1+t)`, `t/(1+t)²`) are single-sourced.
fn gaussian_reml_logdet_term(
    cache: &GaussianRemlEigenCache,
    rho: f64,
    n_outputs: f64,
) -> (TermDerivs, f64) {
    let mut logdet_h = cache.logdet_xtwx;
    let mut trace_h = 0.0;
    let mut trace_h_deriv = 0.0;
    let mut edf = 0.0;
    // #2729: magnitude of every term summed into the log-determinant difference,
    // accumulated in the SAME loop that sums the terms themselves. It is what the
    // forward-error bound below is denominated in — `log|H|` and `log|S|₊` are
    // individually large and differenced, so the difference's absolute error is
    // set by the SUMMANDS' magnitudes, not by the (possibly tiny) difference.
    let mut logdet_magnitude = cache.logdet_xtwx.abs();
    // ONE predicate: `δ > 0.0` below is applied to the CLASSIFIED value, so the
    // directions summed here are exactly the `penalty_rank` directions the
    // offset below counts (see [`PenaltyRangeSpectrum`], #2740).
    for delta in PenaltyRangeSpectrum::of(cache).iter() {
        let mode = modal_kernels(rho, delta);
        logdet_h += mode.log_one_plus_t;
        logdet_magnitude += mode.log_one_plus_t.abs();
        if delta > 0.0 {
            trace_h += mode.u;
            trace_h_deriv += mode.w;
        }
        edf += mode.v;
    }
    let logdet_s = cache.logdet_penalty_positive + (cache.penalty_rank as f64) * rho;
    logdet_magnitude += cache.logdet_penalty_positive.abs() + logdet_s.abs();
    let value = 0.5 * n_outputs * (logdet_h - logdet_s);
    // One `log1p` and one accumulation per penalty eigendirection, the two
    // additions forming `log|S|₊`, the difference, and the two outer multiplies.
    let operation_count = cache
        .penalty_eigenvalues
        .len()
        .saturating_mul(2)
        .saturating_add(5);
    // The Hessian `½d·Σ w` is a sum of NON-NEGATIVES (`w = u·v` with `u, v ∈
    // [0, 1]`), so it cannot cancel and `trace_h_deriv` is its own magnitude sum.
    // Each `w` costs seven rounded operations to reach through `modal_kernels`
    // (`ln`, the `ρ` addition, `exp`, the `1 + t` addition, the quotient, the
    // `1 − ·` complement, the product), plus one addition to accumulate it, and
    // the two outer multiplies close the count.
    let hess_operation_count = cache
        .penalty_eigenvalues
        .len()
        .saturating_mul(8)
        .saturating_add(2);
    let term = TermDerivs {
        value,
        grad: 0.5 * n_outputs * (trace_h - cache.penalty_rank as f64),
        hess: 0.5 * n_outputs * trace_h_deriv,
        roundoff: 0.5 * n_outputs * accumulation_growth(operation_count) * logdet_magnitude,
        hess_roundoff: 0.5 * n_outputs * accumulation_growth(hess_operation_count) * trace_h_deriv,
    };
    (term, edf)
}

/// Residual-deviance decomposition `dp_j(ρ) = r0_j + Σ_i c²_ij·u_i(ρ)`.
///
/// The profiled residual is defined as `dp_j(ρ) = ywy_j − Σ_i c²_ij·v_i(ρ)`.
/// Evaluated that way it is a DIFFERENCE of two quantities that become equal as
/// ρ → −∞ on a design that interpolates its response (`p = n`, no residual
/// degrees of freedom), so it loses every significant digit exactly where the
/// smoothing search needs it. At the saturated `24×24` tensor fixture of gam#2585
/// the small-λ end has `u ≈ 9e−17`, small enough that `v = 1 − u` rounds to
/// exactly `1.0` and the difference returns literally zero.
///
/// `ModalKernels` guarantees `u + v == 1` exactly — one is always built as
/// `1 − other` — so the identity
///
/// ```text
///   dp_j(ρ) = (ywy_j − Σ_i c²_ij) + Σ_i c²_ij·u_i(ρ) = r0_j + Σ_i c²_ij·u_i(ρ)
/// ```
///
/// is exact algebra, and the right-hand form is a SUM OF NON-NEGATIVES: `r0_j`
/// is the ρ-independent unpenalized residual deviance (`≥ 0`, exactly `0` for a
/// saturated design) and every `u_i ≥ 0`. Nor is `r0_j` formed as `ywy_j − Σ_i c²_ij`:
/// that difference is only as accurate as `Σc²`, and `Σc²` carries the design's
/// condition number times `eps·ywy` when `c` comes from the semi-normal equations
/// (#2280). The caller supplies `r0_j` as the sum of squares
/// [`rotated_weighted_response`] returns, so nothing in `dp_j` cancels.
///
/// Shared by the evaluator, the domain check, the profiled dispersion and the
/// interval enclosure: a bound that encloses a different expression than the
/// evaluator computes is the objective↔enclosure desync this file exists to
/// prevent.
#[inline]
fn dispersion_residual_parts(
    cache: &GaussianRemlEigenCache,
    unpenalized_residual: ArrayView1<'_, f64>,
    projected_rhs_squared: ArrayView2<'_, f64>,
    output: usize,
    rho: f64,
) -> DispersionResidualParts {
    let mut total_c2 = 0.0;
    let mut penalized_residual = 0.0;
    let mut dp_grad = 0.0;
    let mut dp_hess = 0.0;
    // `k = w·(v − u)` changes sign across the spectrum, so `dp_hess` is a
    // CANCELLING sum and its absolute error is set by the summands' magnitudes,
    // not by the total. `dp_grad`'s summands `c²·w` are all non-negative, so
    // `dp_grad` is its own magnitude sum and needs no second accumulator.
    let mut dp_hess_magnitude = 0.0;
    let spectrum = PenaltyRangeSpectrum::of(cache);
    for eig in 0..spectrum.len() {
        let c2 = projected_rhs_squared[[eig, output]];
        let mode = modal_kernels(rho, spectrum.get(eig));
        total_c2 += c2;
        penalized_residual += c2 * mode.u;
        dp_grad += c2 * mode.w;
        dp_hess += c2 * mode.k;
        dp_hess_magnitude += (c2 * mode.k).abs();
    }
    let unpenalized_residual = unpenalized_residual[output];
    DispersionResidualParts {
        unpenalized_residual,
        penalized_residual,
        dp_grad,
        dp_hess,
        dp_hess_magnitude,
        total_c2,
    }
}

/// The `dp = r0 + Σ c²·u` decomposition of one output's profiled residual
/// deviance, plus `Σ c²`, the response energy inside the design's column space.
///
/// `total_c2` is not an extra output for convenience: `r0` and every `c` are
/// components of the rotated response `Qᵀ·W½y`, and that rotation rounds relative
/// to the whole response. So the honest scale for `dp`'s absolute error is
/// `|ywy| + Σ c²`, not `dp` itself (#2729).
#[derive(Clone, Copy)]
struct DispersionResidualParts {
    unpenalized_residual: f64,
    penalized_residual: f64,
    dp_grad: f64,
    dp_hess: f64,
    /// `Σ |c²·k|`: the magnitude sum `dp_hess` accumulated, which is what its
    /// absolute error is denominated in. `dp_hess` itself cancels.
    dp_hess_magnitude: f64,
    total_c2: f64,
}

/// Per-output dispersion-prior term `½ν·(1 + log(2π·dp/ν))` with its analytic
/// ρ-gradient/Hessian.
///
/// `dp`, `dp_grad`, `dp_hess` are computed from the SAME eigenvalue sum, then
/// the value `log(dp)` and its derivatives `dp_grad/dp`,
/// `dp_hess/dp − (dp_grad/dp)²` are returned together so they cannot desync.
fn gaussian_reml_dispersion_term(
    cache: &GaussianRemlEigenCache,
    ywy: ArrayView1<'_, f64>,
    unpenalized_residual: ArrayView1<'_, f64>,
    projected_rhs_squared: ArrayView2<'_, f64>,
    output: usize,
    nu: f64,
    rho: f64,
) -> TermDerivs {
    let parts =
        dispersion_residual_parts(cache, unpenalized_residual, projected_rhs_squared, output, rho);
    let dp = parts.unpenalized_residual + parts.penalized_residual;
    let value = 0.5 * nu * (1.0 + (2.0 * std::f64::consts::PI * dp / nu).ln());
    // #2729. `dp` is built from components of the rotated response, whose rounding is
    // relative to the whole response, so its ABSOLUTE error is set by `ywy + Σ c²`,
    // not by `dp` itself. Two multiplies and one accumulation per eigendirection, the
    // residual's accumulation and one addition.
    let operation_count = cache
        .penalty_eigenvalues
        .len()
        .saturating_mul(3)
        .saturating_add(3);
    let dp_magnitude = ywy[output].abs() + parts.total_c2.abs() + parts.penalized_residual.abs();
    let dp_roundoff = accumulation_growth(operation_count) * dp_magnitude;
    // `d/d(dp) of ½ν·log(dp) = ½ν/dp`: the logarithm converts `dp`'s RELATIVE
    // error into the value's absolute error, which is why a deviance sitting at
    // its own cancellation floor leaves this term with no significant digits.
    // Plus the rounding of the log, the division and the two multiplies.
    // The Hessian `½ν·(a − b²)`, `a = dp_hess/dp`, `b = dp_grad/dp`, is a
    // cancelling difference of two quotients that share a denominator carrying
    // `dp_roundoff`. Each numerator is a `len`-direction accumulation: `k` costs
    // nine rounded operations through `modal_kernels` (seven to reach `w`, the
    // `v − u` difference and the product), `w` seven, and each summand adds a
    // multiply by `c²` and one addition. Propagating both, with `dp`'s own
    // relative error entering each quotient once:
    //
    //   Δa ≤ Δ(dp_hess)/dp + |a|·Δ(dp)/dp,
    //   Δb ≤ Δ(dp_grad)/dp + |b|·Δ(dp)/dp,   Δ(b²) = 2|b|·Δb,
    //
    // and the two divisions, the square, the difference and the two outer
    // multiplies add `γ₆` on the assembled magnitude.
    let hess_terms = |per_direction: usize| {
        accumulation_growth(
            cache
                .penalty_eigenvalues
                .len()
                .saturating_mul(per_direction)
                .saturating_add(1),
        )
    };
    let dp_relative_roundoff = dp_roundoff / dp;
    let a = parts.dp_hess / dp;
    let b = parts.dp_grad / dp;
    let a_roundoff = hess_terms(11) * parts.dp_hess_magnitude / dp + a.abs() * dp_relative_roundoff;
    let b_roundoff = hess_terms(9) * parts.dp_grad / dp + b.abs() * dp_relative_roundoff;
    // Formed exactly as it was before the band was derived beside it: `a` and
    // `b` price the error, they do not re-associate the value.
    let hess = 0.5 * nu * (parts.dp_hess / dp - (parts.dp_grad * parts.dp_grad) / (dp * dp));
    TermDerivs {
        value,
        grad: 0.5 * nu * parts.dp_grad / dp,
        hess,
        roundoff: 0.5 * nu * (dp_roundoff / dp) + accumulation_growth(4) * value.abs(),
        hess_roundoff: 0.5 * nu * (a_roundoff + 2.0 * b.abs() * b_roundoff)
            + accumulation_growth(6) * hess.abs(),
    }
}

pub fn gaussian_reml_closed_form(
    x: ArrayView2<'_, f64>,
    y: ArrayView1<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    init_rho: Option<f64>,
) -> Result<GaussianRemlResult, EstimationError> {
    gaussian_reml_closed_form_with_nullspace_dim(x, y, penalty, None, weights, init_rho)
}

pub fn gaussian_reml_closed_form_with_nullspace_dim(
    x: ArrayView2<'_, f64>,
    y: ArrayView1<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    nullspace_dim: Option<usize>,
    weights: Option<ArrayView1<'_, f64>>,
    init_rho: Option<f64>,
) -> Result<GaussianRemlResult, EstimationError> {
    let y2 = y.insert_axis(Axis(1));
    let result = gaussian_reml_multi_closed_form_with_nullspace_dim(
        x,
        y2,
        penalty,
        nullspace_dim,
        weights,
        init_rho,
    )?;
    scalar_result_from_multi(result)
}

fn scalar_result_from_multi(
    result: GaussianRemlMultiResult,
) -> Result<GaussianRemlResult, EstimationError> {
    Ok(GaussianRemlResult {
        lambda: result.lambda,
        rho: result.rho,
        rho_domain: result.rho_domain,
        coefficients: result.coefficients.column(0).to_owned(),
        fitted: result.fitted.column(0).to_owned(),
        reml_score: result.reml_score,
        reml_grad_lambda: result.reml_grad_lambda,
        reml_hess_lambda: result.reml_hess_lambda,
        reml_grad_rho: result.reml_grad_rho,
        reml_hess_rho: result.reml_hess_rho,
        edf: result.edf,
        sigma2: result.sigma2[0],
        cache: result.cache,
    })
}

pub fn gaussian_reml_multi_closed_form(
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    init_rho: Option<f64>,
) -> Result<GaussianRemlMultiResult, EstimationError> {
    gaussian_reml_multi_closed_form_with_nullspace_dim(x, y, penalty, None, weights, init_rho)
}

/// Closed-form multi-response Gaussian REML with one SHARED dispersion across
/// all response columns.
///
/// This is the appropriate likelihood when the columns are coordinates of one
/// vector-valued observation rather than unrelated responses with independently
/// estimable noise scales.  The coefficient matrix and smoothing parameter are
/// still shared exactly as in [`gaussian_reml_multi_closed_form`], but the
/// profiled deviance is pooled before taking its logarithm:
///
/// `dp = sum_j dp_j`, `nu = d * (n_eff - nullity)`.
///
/// Pooling is essential for coordinate-chart races.  A chart made from a linear
/// projection of the response reconstructs those projection axes tautologically;
/// independently profiling each output dispersion lets one exact axis drive its
/// variance to zero and dominate evidence even when another ambient direction is
/// badly missed.  A shared ambient dispersion scores the reconstruction of the
/// vector as one object and cannot be gamed by that coordinate leakage.
pub fn gaussian_reml_multi_shared_dispersion_closed_form(
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    init_rho: Option<f64>,
) -> Result<GaussianRemlMultiResult, EstimationError> {
    if y.ncols() == 0 {
        crate::bail_invalid_estim!(
            "shared-dispersion Gaussian REML requires at least one response column"
        );
    }
    let prepared = prepare_gaussian_reml(x, y, penalty, None, weights, None)?;
    let init_rho = init_rho
        .map(f64::exp)
        .map(validate_initial_lambda)
        .transpose()?
        .map(f64::ln);
    let d = prepared.n_outputs;
    let mut pooled_ywy = Array1::<f64>::zeros(1);
    pooled_ywy[0] = prepared.ywy.iter().copied().sum();
    let mut pooled_unpenalized_residual = Array1::<f64>::zeros(1);
    pooled_unpenalized_residual[0] = prepared.unpenalized_residual.iter().copied().sum();
    let mut pooled_projected_rhs_squared =
        Array2::<f64>::zeros((prepared.cache.penalty_eigenvalues.len(), 1));
    for eig in 0..prepared.cache.penalty_eigenvalues.len() {
        pooled_projected_rhs_squared[[eig, 0]] = prepared
            .projected_rhs_squared
            .row(eig)
            .iter()
            .copied()
            .sum();
    }
    let per_output_nu = prepared.n_effective as f64 - prepared.cache.nullity as f64;
    let shared_nu = (d as f64) * per_output_nu;
    let rho_domain = profile_rho_domain(
        &prepared.cache,
        pooled_ywy.view(),
        pooled_unpenalized_residual.view(),
        pooled_projected_rhs_squared.view(),
        prepared.n_effective,
        shared_nu,
    )?;
    let eval = |rho: f64| {
        let mut value = evaluate_reml_profile(
            &prepared.cache,
            pooled_ywy.view(),
            pooled_unpenalized_residual.view(),
            pooled_projected_rhs_squared.view(),
            d,
            shared_nu,
            rho,
        );
        value += prepared.observation_measure;
        value
    };
    let rho = if prepared.cache.penalty_rank == 0 {
        init_rho.unwrap_or(0.0).clamp(rho_domain.0, rho_domain.1)
    } else {
        let enclose = |a: f64, b: f64| {
            reml_deriv_enclosure_profile(
                &prepared.cache,
                pooled_unpenalized_residual.view(),
                pooled_projected_rhs_squared.view(),
                d,
                shared_nu,
                a,
                b,
            )
        };
        enumerate_and_select_rho(
            eval,
            enclose,
            init_rho,
            rho_domain,
            None,
        )?
        .rho
    };
    let objective = eval(rho);
    let lambda = gam_problem::checked_exp_log_strength(rho)
        .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
    let coefficients = prepared.coefficients(lambda);
    let fitted = dense_ab(x, coefficients.view());
    // `σ̂²·ν` is `dp(ρ̂)` through the decomposition the objective reads, so the two share
    // one range/null classification of the spectrum (#2740) and neither subtracts `Σc²`
    // from `ywy`.
    let DispersionResidualParts {
        unpenalized_residual,
        penalized_residual,
        ..
    } = dispersion_residual_parts(
        &prepared.cache,
        pooled_unpenalized_residual.view(),
        pooled_projected_rhs_squared.view(),
        0,
        rho,
    );
    let shared_sigma2 = (unpenalized_residual + penalized_residual) / shared_nu;
    let (reml_grad_lambda, reml_hess_lambda) =
        rho_derivatives_to_lambda(lambda, objective.grad, objective.hess);
    Ok(GaussianRemlMultiResult {
        rho_domain,
        lambda,
        rho,
        coefficients,
        fitted,
        reml_score: objective.cost,
        reml_score_roundoff: Some(objective.cost_roundoff),
        reml_grad_lambda,
        reml_hess_lambda,
        reml_grad_rho: objective.grad,
        reml_hess_rho: objective.hess,
        reml_hess_rho_roundoff: Some(objective.hess_roundoff),
        edf: objective.edf,
        sigma2: Array1::from_elem(d, shared_sigma2),
        cache: prepared.cache,
    })
}

pub(crate) fn gaussian_reml_multi_closed_form_with_nullspace_dim(
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    nullspace_dim: Option<usize>,
    weights: Option<ArrayView1<'_, f64>>,
    init_rho: Option<f64>,
) -> Result<GaussianRemlMultiResult, EstimationError> {
    let init_lambda = init_rho.map(f64::exp);
    gaussian_reml_multi_closed_form_from_parts(
        x,
        y,
        penalty,
        nullspace_dim,
        weights,
        init_lambda,
        None,
    )
}

pub fn gaussian_reml_multi_closed_form_with_cache(
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    init_lambda: Option<f64>,
    eigen_cache: Option<&GaussianRemlEigenCache>,
) -> Result<GaussianRemlMultiResult, EstimationError> {
    gaussian_reml_multi_closed_form_from_parts(
        x,
        y,
        penalty,
        None,
        weights,
        init_lambda,
        eigen_cache,
    )
}

struct BlockOrthogonalEval {
    beta: Array2<f64>,
    logdet: f64,
    /// `Σ v` over the penalty range, `rank − tr(H⁻¹λS)`, summed from its
    /// non-negative modal terms so it keeps its relative precision where every
    /// `v → 0` (`ρ → ∞`) instead of cancelling `rank` against the trace.
    range_shrinkage: f64,
    /// `Σ w = Σ uv`, `tr(H⁻¹λS) − tr((H⁻¹λS)²)`, summed the same way.
    curvature_trace: f64,
    penalty_energy: Array1<f64>,
    curvature_energy: Array1<f64>,
    /// `Σ_i c²_i·u_i`: the block's share of the profiled residual deviance
    /// beyond the whole design's unpenalized residual (see
    /// [`block_orthogonal_profiled_residual`]).
    penalized_residual: Array1<f64>,
    edf: f64,
}

/// Every block's eigen cache and projected response, and the whole design's
/// unpenalized residual, read off ONE Householder factor of the concatenated
/// weighted design `W½·[X_1 | … | X_B]`.
///
/// The blocks are W-orthogonal, so that factor's `R` is block diagonal: its
/// diagonal blocks are the blocks' own triangular factors, the leading rows of
/// `Qᵀ·W½y` split into the blocks' heads, and the trailing rows are the part of
/// the response no block reaches. That last part is `r0` as a sum of squares
/// (see [`rotated_weighted_response`]). A per-block factor cannot supply it: each
/// block's tail still holds the other blocks' signal, and taking it back out is
/// the `ywy − explained` subtraction this route replaces (#2280).
struct BlockOrthogonalPrepared {
    caches: Vec<GaussianRemlEigenCache>,
    projected_rhs: Vec<Array2<f64>>,
    unpenalized_residual: Array1<f64>,
}

fn prepare_block_orthogonal(
    designs: &[Array2<f64>],
    penalties: &[Array2<f64>],
    weight: ArrayView1<'_, f64>,
    y: ArrayView2<'_, f64>,
) -> Result<BlockOrthogonalPrepared, EstimationError> {
    let n = y.nrows();
    let total_columns = designs.iter().map(|design| design.ncols()).sum::<usize>();
    let mut concatenated = Array2::<f64>::zeros((n, total_columns));
    let mut offset = 0;
    for design in designs {
        concatenated
            .slice_mut(s![.., offset..offset + design.ncols()])
            .assign(design);
        offset += design.ncols();
    }
    let factor = weighted_design_qr(concatenated.view(), weight)?;
    drop(concatenated);
    let (head, unpenalized_residual) = rotated_weighted_response(&factor, weight, y);
    let mut caches = Vec::with_capacity(designs.len());
    let mut projected_rhs = Vec::with_capacity(designs.len());
    let mut offset = 0;
    for (design, penalty) in designs.iter().zip(penalties.iter()) {
        let columns = offset..offset + design.ncols();
        let lower = factor
            .upper
            .slice(s![columns.clone(), columns.clone()])
            .t()
            .to_owned();
        let cache = gaussian_reml_eigen_cache_from_lower(
            lower,
            penalty.view(),
            None,
            array2_bits_fingerprint(&dense_xt_diag_x(design.view(), weight)),
        )?;
        projected_rhs.push(dense_atb(
            cache.eigenvectors.view(),
            head.slice(s![columns, ..]),
        ));
        caches.push(cache);
        offset += design.ncols();
    }
    Ok(BlockOrthogonalPrepared {
        caches,
        projected_rhs,
        unpenalized_residual,
    })
}

/// One block's closed-form quantities at `rho`, in the block's whitened penalty
/// eigenbasis: with `c = Vᵀ·head` and the modal kernels `u = t/(1+t)`,
/// `v = 1/(1+t)` of `t = λδ`, every energy is a sum of non-negative terms,
/// `βᵀXᵀWy = Σ c²v`, `βᵀλSβ = Σ c²uv`, `(λSβ)ᵀH⁻¹(λSβ) = Σ c²u²v` and the
/// penalized residual `Σ c²u`, and `log|H| = log|XᵀWX| + Σ log(1+t)`.
fn block_orthogonal_eval(
    cache: &GaussianRemlEigenCache,
    projected_rhs: &Array2<f64>,
    rho: f64,
) -> Result<BlockOrthogonalEval, EstimationError> {
    let lambda = gam_problem::checked_exp_log_strength(rho)
        .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
    validate_initial_lambda(lambda)?;
    let outputs = projected_rhs.ncols();
    let mut logdet = cache.logdet_xtwx;
    let mut range_shrinkage = 0.0;
    let mut curvature_trace = 0.0;
    let mut edf = 0.0;
    let mut penalty_energy = Array1::<f64>::zeros(outputs);
    let mut curvature_energy = Array1::<f64>::zeros(outputs);
    let mut penalized_residual = Array1::<f64>::zeros(outputs);
    let mut shrunk = projected_rhs.clone();
    let spectrum = PenaltyRangeSpectrum::of(cache);
    for eig in 0..spectrum.len() {
        let mode = modal_kernels(rho, spectrum.get(eig));
        logdet += mode.log_one_plus_t;
        if spectrum.get(eig) > 0.0 {
            range_shrinkage += mode.v;
        }
        curvature_trace += mode.w;
        edf += mode.v;
        for output in 0..outputs {
            let c2 = projected_rhs[[eig, output]] * projected_rhs[[eig, output]];
            penalty_energy[output] += c2 * mode.w;
            curvature_energy[output] += c2 * mode.w * mode.u;
            penalized_residual[output] += c2 * mode.u;
            shrunk[[eig, output]] *= mode.v;
        }
    }
    Ok(BlockOrthogonalEval {
        beta: dense_ab(cache.coefficient_basis.view(), shrunk.view()),
        logdet,
        range_shrinkage,
        curvature_trace,
        penalty_energy,
        curvature_energy,
        penalized_residual,
        edf,
    })
}

/// The profiled residual deviance `q_o = r0_o + Σ_b Σ_i c²_{b,i,o}·u_{b,i}`: the
/// whole design's unpenalized residual plus each block's penalized part, a sum of
/// non-negative terms.
///
/// Its defining form `ywy_o − Σ_b rhs_bᵀ·(G_b + λ_bS_b)⁻¹·rhs_b` is a difference
/// that loses `≈ γ·tr(H_b)·‖β_b‖²` to the Cholesky backward error, and `‖β_b‖`
/// grows like `1/σ_min` when the response lies on a block's smallest singular
/// directions: probe job 1162960 measured it 2.9e3 times a planted `1e-8`
/// residual at block condition 1e6, and negative at 1e8, where the `q > 0`
/// refusal then rejected a design whose true residual is `1e-8` (#2280).
fn block_orthogonal_profiled_residual(
    evals: &[BlockOrthogonalEval],
    unpenalized_residual: ArrayView1<'_, f64>,
) -> Array1<f64> {
    let mut q = unpenalized_residual.to_owned();
    for eval in evals {
        q += &eval.penalized_residual;
    }
    q
}

/// One block's analytic ρ-gradient and ρ-Hessian of the fixed-scale REML
/// objective `½d·log|H| − ½ Σ_o w_o ⟨y_o, fit_o⟩ − ½d·rank·ρ`, from ONE function
/// body over `eval`'s cached energies.
struct BlockOrthogonalScaleDerivs {
    grad: f64,
    hess: f64,
}

fn block_orthogonal_scale_objective(
    eval: &BlockOrthogonalEval,
    scale_precision: ArrayView1<'_, f64>,
) -> BlockOrthogonalScaleDerivs {
    let d = scale_precision.len() as f64;
    // ρ-GRADIENT. The logdet term contributes ½d·(tr(H⁻¹λS) − rank) = −½d·Σv;
    // the (data-independent-at-fixed-β envelope) fit term contributes
    // +½ Σ_o w_o βᵀ(λS)β. Every term is a sum of non-negative modal terms, so
    // the gradient keeps its relative precision as the block saturates.
    let grad = -0.5 * d * eval.range_shrinkage
        + 0.5
            * scale_precision
                .iter()
                .zip(eval.penalty_energy.iter())
                .map(|(scale, energy)| scale * energy)
                .sum::<f64>();
    // ρ-HESSIAN. Logdet term: ½d·(tr(H⁻¹λS) − tr((H⁻¹λS)²)) = ½d·Σw; penalty
    // term: ½ Σ_o w_o (βᵀλSβ − 2 βᵀλS H⁻¹ λS β).
    let hess = 0.5 * d * eval.curvature_trace
        + 0.5
            * scale_precision
                .iter()
                .zip(eval.penalty_energy.iter().zip(eval.curvature_energy.iter()))
                .map(|(scale, (energy, curvature))| scale * (energy - 2.0 * curvature))
                .sum::<f64>();
    BlockOrthogonalScaleDerivs { grad, hess }
}

fn block_orthogonal_conditional_scale(
    evals: &[BlockOrthogonalEval],
    unpenalized_residual: ArrayView1<'_, f64>,
    nu: f64,
) -> Result<Array1<f64>, EstimationError> {
    let q = block_orthogonal_profiled_residual(evals, unpenalized_residual);
    if q.iter().any(|value| !value.is_finite() || *value <= 0.0) {
        return Err(EstimationError::InnerSolveUnresolvedAtRho {
            context: "block-orthogonal profiled residual",
        });
    }
    let scale = q.mapv(|value| nu / value);
    if scale
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(EstimationError::InnerSolveUnresolvedAtRho {
            context: "block-orthogonal conditional scale",
        });
    }
    Ok(scale)
}

/// Verify the defining contract of the decomposed block objective.  For every
/// pair of design columns this checks `x_a' W x_b = 0` against the standard
/// `gamma_m` forward-error bound for the two multiplications and two
/// accumulations performed per row.  The tolerance therefore scales with the
/// actual product magnitudes and row count; it is not a data-scale knob.
fn validate_weighted_block_orthogonality(
    designs: &[Array2<f64>],
    weight: ArrayView1<'_, f64>,
) -> Result<(), EstimationError> {
    let gamma = accumulation_growth(weight.len().saturating_mul(4));
    if !gamma.is_finite() {
        crate::bail_invalid_estim!(
            "block-orthogonality verification has no finite floating-point error bound for {} rows",
            weight.len()
        );
    }
    for left_block in 0..designs.len() {
        for right_block in (left_block + 1)..designs.len() {
            let left = &designs[left_block];
            let right = &designs[right_block];
            for left_col in 0..left.ncols() {
                for right_col in 0..right.ncols() {
                    let mut cross_product = 0.0_f64;
                    let mut magnitude_sum = 0.0_f64;
                    for row in 0..weight.len() {
                        let term = weight[row] * left[[row, left_col]] * right[[row, right_col]];
                        cross_product += term;
                        magnitude_sum += term.abs();
                    }
                    let roundoff = gamma * magnitude_sum;
                    if !cross_product.is_finite()
                        || !roundoff.is_finite()
                        || cross_product.abs() > roundoff
                    {
                        crate::bail_invalid_estim!(
                            "block-orthogonal Gaussian REML requires X[{left_block}]' W X[{right_block}] = 0, but columns ({left_col}, {right_col}) have weighted cross-product {cross_product:.6e} beyond the arithmetic bound {roundoff:.3e}"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

/// Analytic rho Hessian after profiling out the exact conditional scale.
///
/// With `tau_o = nu / q_o` and `e_bo = beta_bo' lambda_b S_b beta_bo`,
/// eliminating the exact conditional scale block contributes the dense Schur
/// correction
///
/// `H_profile[b,c] = 1[b=c] H_fixed_scale[b,b]
///                    - (1/(2 nu)) sum_o tau_o^2 e_bo e_co`.
///
fn block_orthogonal_profile_hessian(
    evals: &[BlockOrthogonalEval],
    scale_precision: ArrayView1<'_, f64>,
    nu: f64,
) -> Result<Array2<f64>, EstimationError> {
    let blocks = evals.len();
    let mut hessian = Array2::<f64>::zeros((blocks, blocks));
    for block in 0..blocks {
        hessian[[block, block]] =
            block_orthogonal_scale_objective(&evals[block], scale_precision.view()).hess;
    }
    for left in 0..blocks {
        for right in 0..=left {
            let correction = evals[left]
                .penalty_energy
                .iter()
                .zip(evals[right].penalty_energy.iter())
                .zip(scale_precision.iter())
                .map(|((&left_energy, &right_energy), &scale)| {
                    0.5 * scale * scale * left_energy * right_energy / nu
                })
                .sum::<f64>();
            hessian[[left, right]] -= correction;
            if left != right {
                hessian[[right, left]] -= correction;
            }
        }
    }
    if hessian.iter().any(|value| !value.is_finite()) {
        return Err(EstimationError::InnerSolveUnresolvedAtRho {
            context: "block-orthogonal rho-Hessian",
        });
    }
    Ok(hessian)
}

/// The scale-profiled REML objective at `rhos` with its exact gradient and
/// Hessian, and the rounding bands its Newton-decrement certificate is decided
/// against.
///
/// The value is `½d·Σ_b (log|H_b| − rank_b·ρ_b) + ½ν·Σ_o ln q_o`. The exact
/// conditional scale `τ_o = ν/q_o` makes the scale block of the joint score
/// vanish, so by the envelope theorem the profiled ρ-gradient is the partial
/// ρ-gradient at that scale, and the profiled Hessian is the fixed-scale one
/// less the Schur correction [`block_orthogonal_profile_hessian`] applies.
///
/// Every band is the growth factor `γ_m` (`accumulation_growth`) times the
/// magnitude of the terms its quantity is summed from, at the longest
/// accumulation any of them has: every block's modes and the unpenalized
/// residual into one `q_o`, then the blocks and the outputs. A term is charged
/// once per rounded factor it carries: `q_o` is a sum of non-negative terms, so
/// `τ_o` and `ln q_o` inherit its relative rounding; a `τ·e` gradient term
/// carries two factors and a `τ²·e·e/ν` Schur term four.
struct BlockOrthogonalProfileJet {
    sample: SecondOrderSample,
    evals: Vec<BlockOrthogonalEval>,
}

fn block_orthogonal_profile_jet(
    prepared: &BlockOrthogonalPrepared,
    rhos: ArrayView1<'_, f64>,
    ranks: &[usize],
    nu: f64,
    d: usize,
) -> Result<BlockOrthogonalProfileJet, EstimationError> {
    let evals = prepared
        .caches
        .iter()
        .zip(prepared.projected_rhs.iter())
        .zip(rhos.iter())
        .map(|((cache, projected_rhs), &rho)| block_orthogonal_eval(cache, projected_rhs, rho))
        .collect::<Result<Vec<_>, _>>()?;
    let unpenalized_residual = prepared.unpenalized_residual.view();
    let scale_precision = block_orthogonal_conditional_scale(&evals, unpenalized_residual, nu)?;
    let q = block_orthogonal_profiled_residual(&evals, unpenalized_residual);
    let outputs = d as f64;
    let modes = prepared
        .caches
        .iter()
        .map(|cache| cache.penalty_eigenvalues.len())
        .sum::<usize>();
    let growth = accumulation_growth(modes + evals.len() + d + 1);

    let mut determinant_term = 0.0_f64;
    let mut determinant_magnitude = 0.0_f64;
    for (block, (eval, cache)) in evals.iter().zip(prepared.caches.iter()).enumerate() {
        let rank_term = ranks[block] as f64 * rhos[block];
        determinant_term += 0.5 * outputs * (eval.logdet - rank_term);
        // `log|H_b| = log|XᵀWX| + Σ log(1+t)` with every `log(1+t) ≥ 0`.
        determinant_magnitude += 0.5
            * outputs
            * (cache.logdet_xtwx.abs() + (eval.logdet - cache.logdet_xtwx).abs() + rank_term.abs());
    }
    let deviance_term = 0.5 * nu * q.iter().map(|value| value.ln()).sum::<f64>();
    let deviance_magnitude = 0.5 * nu * q.iter().map(|value| value.ln().abs() + 1.0).sum::<f64>();
    let value = determinant_term + deviance_term;

    let blocks = evals.len();
    let mut gradient = Array1::<f64>::zeros(blocks);
    let mut gradient_band = Array1::<f64>::zeros(blocks);
    for (block, eval) in evals.iter().enumerate() {
        gradient[block] =
            block_orthogonal_scale_objective(eval, scale_precision.view())
                .grad;
        let scaled_energy = scale_precision
            .iter()
            .zip(eval.penalty_energy.iter())
            .map(|(scale, energy)| scale * energy)
            .sum::<f64>();
        gradient_band[block] = growth
            * (0.5 * outputs * eval.range_shrinkage + scaled_energy);
    }
    let hessian =
        block_orthogonal_profile_hessian(&evals, scale_precision.view(), nu)?;
    let mut hessian_magnitude = Array2::<f64>::zeros((blocks, blocks));
    for left in 0..blocks {
        let fixed_scale = scale_precision
            .iter()
            .zip(
                evals[left]
                    .penalty_energy
                    .iter()
                    .zip(evals[left].curvature_energy.iter()),
            )
            .map(|(scale, (energy, curvature))| scale * (energy + 2.0 * curvature))
            .sum::<f64>();
        hessian_magnitude[[left, left]] +=
            0.5 * outputs * evals[left].curvature_trace + fixed_scale;
        for right in 0..blocks {
            hessian_magnitude[[left, right]] += 2.0
                * evals[left]
                    .penalty_energy
                    .iter()
                    .zip(evals[right].penalty_energy.iter())
                    .zip(scale_precision.iter())
                    .map(|((left_energy, right_energy), scale)| {
                        scale * scale * left_energy * right_energy / nu
                    })
                    .sum::<f64>();
        }
    }
    let hessian_band = growth * hessian_magnitude.iter().map(|v| v * v).sum::<f64>().sqrt();
    let objective_band = growth * (determinant_magnitude + deviance_magnitude);
    Ok(BlockOrthogonalProfileJet {
        sample: SecondOrderSample {
            value,
            gradient,
            hessian: Some(hessian),
            // The certificate's bar is the profile's own rounding band: the
            // decrement left to the minimum is certified once it is below what
            // one evaluation of `V` can resolve.
            decrement_bands: Some(DecrementBands {
                objective: objective_band,
                tolerance: objective_band,
                gradient: gradient_band,
                hessian: hessian_band,
            }),
        },
        evals,
    })
}

pub fn gaussian_reml_blocks_orthogonal_shared_scale(
    designs: &[Array2<f64>],
    penalties: &[Array2<f64>],
    y: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    init_rhos: Option<&[f64]>,
) -> Result<GaussianRemlBlockOrthogonalResult, EstimationError> {
    if designs.is_empty() {
        crate::bail_invalid_estim!("block-orthogonal Gaussian REML requires at least one block");
    }
    if designs.len() != penalties.len() {
        crate::bail_invalid_estim!(
            "block-orthogonal Gaussian REML block mismatch: {} designs, {} penalties",
            designs.len(),
            penalties.len()
        );
    }
    let n = y.nrows();
    let d = y.ncols();
    if d == 0 {
        crate::bail_invalid_estim!("block-orthogonal Gaussian REML requires at least one output");
    }
    if y.iter().any(|value| !value.is_finite()) {
        crate::bail_invalid_estim!("block-orthogonal Gaussian REML response must be finite");
    }
    let weight = gaussian_reml_weights(n, weights)?;
    if let Some(rhos) = init_rhos {
        if rhos.len() != designs.len() {
            crate::bail_invalid_estim!(
                "block-orthogonal Gaussian REML init_rhos length mismatch: expected {}, got {}",
                designs.len(),
                rhos.len()
            );
        }
        if rhos.iter().any(|value| !value.is_finite()) {
            crate::bail_invalid_estim!("block-orthogonal Gaussian REML init_rhos must be finite");
        }
    }

    let mut penalties_owned = Vec::with_capacity(penalties.len());
    for (block, (design, penalty)) in designs.iter().zip(penalties.iter()).enumerate() {
        let penalty_owned = canonicalize_penalty(penalty.view());
        validate_gaussian_reml_design(design.view(), penalty_owned.view(), Some(weight.view()))?;
        if design.nrows() != n {
            crate::bail_invalid_estim!(
                "block-orthogonal Gaussian REML designs[{block}] has {} rows, expected {n}",
                design.nrows()
            );
        }
        penalties_owned.push(penalty_owned);
    }
    validate_weighted_block_orthogonality(designs, weight.view())?;
    let prepared = prepare_block_orthogonal(designs, &penalties_owned, weight.view(), y)?;
    let ranks = prepared
        .caches
        .iter()
        .map(|cache| cache.penalty_rank)
        .collect::<Vec<_>>();
    let nullity_total = prepared
        .caches
        .iter()
        .map(|cache| cache.nullity)
        .sum::<usize>();
    let n_effective = effective_observation_count(weight.view());
    if n_effective <= nullity_total {
        crate::bail_invalid_estim!(
            "block-orthogonal Gaussian REML requires more positive-weight rows than the total penalty nullity; got n_effective={n_effective}, nullity={nullity_total}"
        );
    }
    let nu = (n_effective - nullity_total) as f64;
    let seed = match init_rhos {
        Some(values) => Array1::from_vec(values.to_vec()),
        None => Array1::zeros(designs.len()),
    };
    // A rho checkpoint is sufficient to resume exactly because scale is a
    // closed-form conditional block, so the smoothing search runs on the
    // scale-profiled objective alone. An infeasible seed is the caller's
    // input error, reported as such before any search.
    block_orthogonal_profile_jet(&prepared, seed.view(), &ranks, nu, d)?;
    // The minimiser is `opt`'s Newton trust region on the exact profiled
    // jet, certified by the Newton decrement against the jet's own rounding
    // bands: no iteration budget, no step clamp, and anything short of a
    // certified stationary point with non-negative curvature is a typed error
    // carrying the last iterate, resumable through `init_rhos`.
    let solution = certified_newton_minimum(seed.clone(), None, None, |rhos| {
        block_orthogonal_profile_jet(&prepared, rhos.view(), &ranks, nu, d)
            .map(|jet| jet.sample)
            .map_err(|error| ObjectiveEvalError::recoverable(error.to_string()))
    })
    .map_err(|error| EstimationError::BlockRemlDidNotConverge {
        context: "block-orthogonal Gaussian REML",
        rho_checkpoint: error.last_point().unwrap_or(&seed).to_vec(),
        reason: error.to_string(),
    })?;
    let rhos = solution.final_point;
    let evals = block_orthogonal_profile_jet(&prepared, rhos.view(), &ranks, nu, d)?.evals;
    let unpenalized_residual = prepared.unpenalized_residual.view();

    let coefficients = evals
        .iter()
        .map(|eval| eval.beta.clone())
        .collect::<Vec<_>>();
    let mut fitted = Array2::<f64>::zeros((n, d));
    for (design, coef) in designs.iter().zip(coefficients.iter()) {
        fitted += &fast_ab(&design.view(), &coef.view());
    }
    let q = block_orthogonal_profiled_residual(&evals, unpenalized_residual);
    if q.iter().any(|value| !value.is_finite() || *value <= 0.0) {
        return Err(EstimationError::InnerSolveUnresolvedAtRho {
            context: "block-orthogonal profiled residual at the selected rho",
        });
    }
    let lambdas = Array1::from_vec(gam_problem::checked_exp_log_strengths(
        rhos.iter().copied(),
    )?);
    let edf = Array1::from_iter(evals.iter().map(|eval| eval.edf));
    let logdet_term = evals
        .iter()
        .zip(prepared.caches.iter())
        .enumerate()
        .map(|(block, (eval, cache))| {
            eval.logdet - cache.logdet_penalty_positive - (ranks[block] as f64) * rhos[block]
        })
        .sum::<f64>();
    let scale_term = q
        .iter()
        .map(|value| nu * (1.0 + (2.0 * std::f64::consts::PI * value / nu).ln()))
        .sum::<f64>();
    Ok(GaussianRemlBlockOrthogonalResult {
        coefficients,
        fitted,
        lambdas,
        log_lambdas: rhos,
        reml_score: 0.5 * (d as f64) * logdet_term
            + 0.5 * scale_term
            + gaussian_reml_observation_measure(weight.view(), d).value,
        edf,
    })
}

/// Exact envelope derivative of shared-dispersion Gaussian REML with respect
/// to its symmetric penalty matrix at a converged inner fit.
///
/// The coefficient matrix and log smoothing strength are stationary in
/// [`gaussian_reml_multi_shared_dispersion_closed_form`], so their implicit
/// derivatives vanish from the outer derivative. What remains is the explicit
/// penalty derivative of the restricted determinant and the single pooled
/// deviance. This is the authority for continuously optimized reference-metric
/// parameters: a metric supplies `dS/dtheta`, and the outer derivative is the
/// Frobenius contraction `<dV/dS, dS/dtheta>`.
pub fn gaussian_reml_multi_shared_dispersion_penalty_gradient_from_fit(
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    fit: &GaussianRemlMultiResult,
) -> Result<Array2<f64>, EstimationError> {
    validate_gaussian_reml_forward_fit(x, y, penalty, weights, fit)?;
    let n = x.nrows();
    let p = x.ncols();
    let d = y.ncols();
    if d == 0 {
        crate::bail_invalid_estim!(
            "shared-dispersion REML penalty gradient requires at least one response column"
        );
    }
    let weight = gaussian_reml_weights(n, weights)?;
    let n_effective = effective_observation_count(weight.view());
    let per_output_nu = n_effective.checked_sub(fit.cache.nullity).ok_or_else(|| {
        EstimationError::InvalidInput(
            "shared-dispersion REML penalty gradient has non-positive residual degrees of freedom"
                .to_string(),
        )
    })?;
    if per_output_nu == 0 {
        crate::bail_invalid_estim!(
            "shared-dispersion REML penalty gradient requires positive residual degrees of freedom"
        );
    }
    let shared_nu = (d as f64) * (per_output_nu as f64);
    // Use the deviance represented by the forward fit itself.  Reconstructing
    // the mathematically equivalent quantity as RSS + lambda * beta' S beta
    // follows a different floating-point path from the modal decomposition used
    // by `gaussian_reml_multi_shared_dispersion_closed_form`.  On a nearly
    // interpolating chart the two paths lose different low bits, making this
    // gradient disagree with value probes even though both formulas are exact
    // over the reals.  A nested metric optimizer then follows the mismatched
    // derivative until every Armijo step is rejected.  The shared forward fit
    // stores its single profiled dispersion in every output slot, so recover
    // the authoritative pooled deviance from that state instead.
    let shared_sigma2 = fit.sigma2[0];
    if fit
        .sigma2
        .iter()
        .any(|sigma2| sigma2.to_bits() != shared_sigma2.to_bits())
    {
        crate::bail_invalid_estim!(
            "shared-dispersion REML penalty gradient requires one shared forward dispersion"
        );
    }
    let pooled_deviance = shared_sigma2 * shared_nu;
    // DENOMINATE THE BAR IN WHAT PRODUCED THE QUANTITY.  The forward fit forms
    // this pooled deviance as `r0 + sum_k c_k^2*u_k` from the components of the
    // rotated response `Q'W^(1/2)y` (see `rotated_weighted_response`), whose
    // squares sum to the pooled weighted response energy.  That rotation rounds
    // relative to the whole energy, so on the nearly interpolating chart the
    // comment above describes, a deviance at the arithmetic floor carries no
    // digit, and a bare `> 0.0` accepts it: a positive value at the floor is
    // indistinguishable from a real deviance to that predicate, and it then
    // enters `deviance_scale` as a DENOMINATOR, so the accepted debris is
    // amplified by `1/floor` into every entry the nested metric optimizer follows.
    //
    // The floor below is the standard `gamma_m` forward-error bound on those
    // accumulations, in the form `validate_weighted_block_orthogonality` uses:
    // two multiplications and one accumulation per weighted response entry
    // (`n*d` of them), one reciprocal-scale multiply and one accumulation per
    // penalty eigendirection (`p` of them), and the final addition.  It is
    // derived from the machine epsilon, the problem dimensions and the measured
    // response energy; there is no tolerance to tune.  Below it, the pooled
    // deviance carries no significant digit, `1/pooled_deviance` has no
    // meaning, and there is no finite limit to substitute -- `deviance_scale`
    // diverges as the chart approaches interpolation -- so the honest branch is
    // a named refusal rather than a fabricated derivative.
    let mut pooled_response_energy = 0.0_f64;
    for output in 0..d {
        for row in 0..n {
            let value = y[[row, output]];
            pooled_response_energy += weight[row] * value * value;
        }
    }
    let gamma = accumulation_growth(
        n.saturating_mul(d)
            .saturating_mul(3)
            .saturating_add(p.saturating_mul(2))
            .saturating_add(1),
    );
    if !gamma.is_finite() {
        crate::bail_invalid_estim!(
            "shared-dispersion REML penalty gradient has no finite floating-point error bound for {n} rows, {d} responses and {p} coefficients"
        );
    }
    let deviance_roundoff = gamma * pooled_response_energy;
    if !(pooled_deviance.is_finite()
        && deviance_roundoff.is_finite()
        && pooled_deviance > deviance_roundoff)
    {
        crate::bail_invalid_estim!(
            "shared-dispersion REML penalty gradient requires a forward deviance resolved above the roundoff of its own formation; the chart is interpolating to arithmetic precision: pooled deviance {pooled_deviance:.6e} does not exceed the forward bound {deviance_roundoff:.6e} on its formation from pooled response energy {pooled_response_energy:.6e}"
        );
    }

    let inverse_hessian = gaussian_reml_inverse_hessian_from_cache(&fit.cache, fit.lambda)?;
    let penalty_pseudoinverse = gaussian_reml_penalty_pseudoinverse_from_cache(&fit.cache)?;
    let mut gradient = Array2::<f64>::zeros((p, p));
    for row in 0..p {
        for col in 0..p {
            gradient[[row, col]] = 0.5
                * (d as f64)
                * (fit.lambda * inverse_hessian[[col, row]] - penalty_pseudoinverse[[col, row]]);
        }
    }
    let deviance_scale = 0.5 * shared_nu * fit.lambda / pooled_deviance;
    for output in 0..d {
        add_rank_one_penalty_vjp(
            deviance_scale,
            fit.coefficients.column(output),
            &mut gradient,
        );
    }
    for row in 0..p {
        for col in (row + 1)..p {
            let mean = 0.5 * (gradient[[row, col]] + gradient[[col, row]]);
            gradient[[row, col]] = mean;
            gradient[[col, row]] = mean;
        }
    }
    if gradient.iter().any(|value| !value.is_finite()) {
        crate::bail_invalid_estim!(
            "shared-dispersion REML penalty gradient produced a non-finite value"
        );
    }
    Ok(gradient)
}

fn gaussian_reml_multi_closed_form_from_parts(
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    nullspace_dim: Option<usize>,
    weights: Option<ArrayView1<'_, f64>>,
    init_lambda: Option<f64>,
    eigen_cache: Option<&GaussianRemlEigenCache>,
) -> Result<GaussianRemlMultiResult, EstimationError> {
    let prepared = prepare_gaussian_reml(x, y, penalty, nullspace_dim, weights, eigen_cache)?;
    let init_rho = init_lambda
        .map(validate_initial_lambda)
        .transpose()?
        .map(f64::ln);
    let (rho, rho_domain) = optimize_rho(&prepared, init_rho)?;
    let eval = prepared.evaluate(rho);
    let lambda = gam_problem::checked_exp_log_strength(rho)
        .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
    let coefficients = prepared.coefficients(lambda);
    let fitted = dense_ab(x, coefficients.view());
    let sigma2 = prepared.sigma2(rho);
    let (reml_grad_lambda, reml_hess_lambda) =
        rho_derivatives_to_lambda(lambda, eval.grad, eval.hess);
    Ok(GaussianRemlMultiResult {
        rho_domain,
        lambda,
        rho,
        coefficients,
        fitted,
        reml_score: eval.cost,
        reml_score_roundoff: Some(eval.cost_roundoff),
        reml_grad_lambda,
        reml_hess_lambda,
        reml_grad_rho: eval.grad,
        reml_hess_rho: eval.hess,
        reml_hess_rho_roundoff: Some(eval.hess_roundoff),
        edf: eval.edf,
        sigma2,
        cache: prepared.cache,
    })
}

pub fn gaussian_reml_free_b_score(
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    coefficients: ArrayView2<'_, f64>,
    log_lambda: f64,
    penalty: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
) -> Result<GaussianRemlFreeBScore, EstimationError> {
    let lambda = gam_problem::checked_exp_log_strength(log_lambda)
        .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
    let penalty_owned = canonicalize_penalty(penalty);
    let penalty = penalty_owned.view();
    let n = x.nrows();
    let p = x.ncols();
    let d = y.ncols();
    validate_gaussian_reml_design(x, penalty, weights)?;
    if y.nrows() != n {
        crate::bail_invalid_estim!(
            "Gaussian REML row mismatch: X has {n} rows but Y has {}",
            y.nrows()
        );
    }
    if coefficients.dim() != (p, d) {
        crate::bail_invalid_estim!(
            "Gaussian REML coefficient shape mismatch: expected {p}x{d}, got {}x{}",
            coefficients.nrows(),
            coefficients.ncols()
        );
    }
    if y.iter().chain(coefficients.iter()).any(|v| !v.is_finite()) {
        crate::bail_invalid_estim!("Gaussian REML inputs must be finite");
    }

    let weight = gaussian_reml_weights(n, weights)?;
    let n_effective = effective_observation_count(weight.view());
    let cache =
        build_gaussian_reml_eigen_cache_with_nullspace_dim(x, penalty, None, Some(weight.view()))?;
    if n_effective <= cache.nullity {
        crate::bail_invalid_estim!(
            "Gaussian REML requires more positive-weight rows than the nullspace dimension; got n_effective={n_effective}, nullity={}",
            cache.nullity
        );
    }
    let nu = n_effective as f64 - cache.nullity as f64;
    let fitted = dense_ab(x, coefficients);
    let residual = y.to_owned() - &fitted;
    let xtw_residual = dense_xt_diag_y(x, weight.view(), residual.view());
    let s_beta = dense_ab(penalty, coefficients);

    let mut logdet_h = cache.logdet_xtwx;
    let mut trace_h = 0.0;
    let mut edf = 0.0;
    // ONE predicate, as in `gaussian_reml_logdet_term` (#2740): the directions
    // summed into `trace_h` are the `penalty_rank` directions subtracted from it.
    for delta in PenaltyRangeSpectrum::of(&cache).iter() {
        let t = lambda * delta;
        logdet_h += (1.0 + t).ln();
        if delta > 0.0 {
            trace_h += t / (1.0 + t);
        }
        edf += 1.0 / (1.0 + t);
    }
    let logdet_s = cache.logdet_penalty_positive + (cache.penalty_rank as f64) * log_lambda;
    let mut reml_score = 0.5 * (d as f64) * (logdet_h - logdet_s)
        + gaussian_reml_observation_measure(weight.view(), d).value;
    let mut grad_log_lambda = 0.5 * (d as f64) * (trace_h - cache.penalty_rank as f64);
    let mut grad_coefficients = Array2::<f64>::zeros((p, d));
    let inverse_hessian = {
        let xtwx = dense_xt_diag_x(x, weight.view());
        let mut hessian = xtwx;
        hessian += &(penalty.to_owned() * lambda);
        hessian
            .cholesky(Side::Lower)
            .map_err(EstimationError::LinearSystemSolveFailed)?
            .solve_mat(&Array2::<f64>::eye(p))
    };
    let penalty_pinv = gaussian_reml_penalty_pseudoinverse_from_cache(&cache)?;
    let mut grad_penalty = Array2::<f64>::zeros((p, p));
    for row in 0..p {
        for col in 0..p {
            grad_penalty[[row, col]] += 0.5
                * (d as f64)
                * (lambda * inverse_hessian[[col, row]] - penalty_pinv[[col, row]]);
        }
    }
    let mut sigma2 = Array1::<f64>::zeros(d);

    for output in 0..d {
        let mut weighted_rss = 0.0;
        for row in 0..n {
            let r = residual[[row, output]];
            weighted_rss += weight[row] * r * r;
        }
        let beta_col = coefficients.column(output);
        let s_beta_col = s_beta.column(output);
        let penalty_quadratic = beta_col.dot(&s_beta_col);
        let dp = weighted_rss + lambda * penalty_quadratic;
        if !dp.is_finite() || dp <= 0.0 {
            crate::bail_invalid_estim!(
                "Gaussian REML output {output} has non-positive or non-finite penalized deviance {dp}; the profiled scale is not identifiable"
            );
        }
        sigma2[output] = dp / nu;
        reml_score += 0.5 * nu * (1.0 + (2.0 * std::f64::consts::PI * dp / nu).ln());
        grad_log_lambda += 0.5 * nu * lambda * penalty_quadratic / dp;
        let scale = nu / dp;
        for coeff in 0..p {
            grad_coefficients[[coeff, output]] =
                scale * (-xtw_residual[[coeff, output]] + lambda * s_beta[[coeff, output]]);
        }
        add_rank_one_penalty_vjp(0.5 * scale * lambda, beta_col, &mut grad_penalty);
    }
    for i in 0..p {
        for j in (i + 1)..p {
            let avg = 0.5 * (grad_penalty[[i, j]] + grad_penalty[[j, i]]);
            grad_penalty[[i, j]] = avg;
            grad_penalty[[j, i]] = avg;
        }
    }

    Ok(GaussianRemlFreeBScore {
        reml_score,
        grad_coefficients,
        grad_penalty,
        grad_log_lambda,
        fitted,
        sigma2,
        edf,
    })
}

pub fn gaussian_reml_multi_closed_form_backward(
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    init_lambda: Option<f64>,
    upstream_lambda: f64,
    upstream_coefficients: Option<ArrayView2<'_, f64>>,
    upstream_fitted: Option<ArrayView2<'_, f64>>,
    upstream_reml_score: f64,
    upstream_edf: f64,
) -> Result<GaussianRemlBackwardResult, EstimationError> {
    let fit =
        gaussian_reml_multi_closed_form_with_cache(x, y, penalty, weights, init_lambda, None)?;
    gaussian_reml_multi_closed_form_backward_from_fit(
        x,
        y,
        penalty,
        weights,
        &fit,
        upstream_lambda,
        upstream_coefficients,
        upstream_fitted,
        upstream_reml_score,
        upstream_edf,
    )
}

pub fn gaussian_reml_multi_closed_form_backward_from_fit(
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    fit: &GaussianRemlMultiResult,
    upstream_lambda: f64,
    upstream_coefficients: Option<ArrayView2<'_, f64>>,
    upstream_fitted: Option<ArrayView2<'_, f64>>,
    upstream_reml_score: f64,
    upstream_edf: f64,
) -> Result<GaussianRemlBackwardResult, EstimationError> {
    validate_gaussian_reml_backward_upstreams(
        x,
        y,
        penalty,
        upstream_lambda,
        upstream_coefficients,
        upstream_fitted,
        upstream_reml_score,
        upstream_edf,
    )?;
    validate_gaussian_reml_forward_fit(x, y, penalty, weights, fit)?;
    let lambda = fit.lambda;
    let n = x.nrows();
    let p = x.ncols();
    let d = y.ncols();
    // The implicit-function channel dλ̂/d(inputs) = −V_ρθ/V_ρρ is the derivative
    // of an INTERIOR stationary root only. Two selections break its premise:
    //  * ρ̂ railed at a box endpoint (±RHO bound): the selection is locally the
    //    constant projection, so dλ̂/d(inputs) = 0 exactly — applying the
    //    interior formula there emits enormous wrong gradients;
    //  * unusable ρ-curvature (flat or rank-zero penalty): λ̂ is not identified.
    // Neither invalidates the FIXED-ρ explicit VJPs — coefficients/fitted still
    // depend on X, y, W at the selected λ — so only the λ̂-root channel is
    // suppressed below. (The old gate zeroed the WHOLE backward here, silently
    // dropping real coefficient gradients on unpenalized/flat-penalty fits.)
    // The closed-form selector evaluates both walls exactly, from the same domain
    // it reports in `rho_domain`, so a railed rho-hat is the wall value itself (#2469).
    let rho_at_bound = fit.rho == fit.rho_domain.0 || fit.rho == fit.rho_domain.1;
    // "Usable ρ-curvature" is a question about resolution, and the evaluator that
    // produced the curvature is the only thing that knows its answer. A Hessian
    // at or below its own forward error was not measured, so the quotient
    // `−V_ρθ/V_ρρ` divides by noise; a fixed `1e-14` asks the same question of a
    // criterion at scale `1e6` and one at scale `1e-6` and is wrong for both. A
    // result carrying no bound has no established resolution and is not usable.
    let implicit_rho_usable = fit.reml_hess_rho.is_finite()
        && fit
            .reml_hess_rho_roundoff
            .is_some_and(|band| fit.reml_hess_rho.abs() > band)
        && !rho_at_bound;
    let weight = gaussian_reml_weights(n, weights)?;
    let inverse_hessian = gaussian_reml_inverse_hessian_from_cache(&fit.cache, lambda)?;
    gaussian_reml_multi_closed_form_backward_from_fit_with_inverse_hessian_impl(
        x,
        y,
        penalty,
        weight,
        fit,
        inverse_hessian,
        upstream_lambda,
        upstream_coefficients,
        upstream_fitted,
        upstream_reml_score,
        upstream_edf,
        implicit_rho_usable,
        n,
        p,
        d,
    )
}

fn gaussian_reml_multi_closed_form_backward_from_fit_with_inverse_hessian_impl(
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    weight: Array1<f64>,
    fit: &GaussianRemlMultiResult,
    inverse_hessian: Array2<f64>,
    upstream_lambda: f64,
    upstream_coefficients: Option<ArrayView2<'_, f64>>,
    upstream_fitted: Option<ArrayView2<'_, f64>>,
    upstream_reml_score: f64,
    upstream_edf: f64,
    implicit_rho_usable: bool,
    n: usize,
    p: usize,
    d: usize,
) -> Result<GaussianRemlBackwardResult, EstimationError> {
    // Backward sees the same symmetric S the forward used. Canonicalize on
    // entry so an asymmetric input (e.g. a single-entry gradcheck perturbation
    // around a symmetric base) cannot leak into the per-helper VJPs.
    let penalty_owned = canonicalize_penalty(penalty);
    let penalty = penalty_owned.view();
    let lambda = fit.lambda;
    let beta = &fit.coefficients;
    let residual = y.to_owned() - &fit.fitted;
    // Match the forward's REML residual DoF: zero prior-weight rows are excluded
    // from the effective sample size (see `effective_observation_count`), so the
    // adjoint of `ν` uses the same count the forward used.
    let nu = effective_observation_count(weight.view()) as f64 - fit.cache.nullity as f64;

    let mut grad_x = Array2::<f64>::zeros((n, p));
    let mut grad_y = Array2::<f64>::zeros((n, d));
    let mut grad_penalty = Array2::<f64>::zeros((p, p));
    let mut grad_weights = Array1::<f64>::zeros(n);

    let mut upstream_beta = Array2::<f64>::zeros((p, d));
    if let Some(upstream_coefficients) = upstream_coefficients {
        upstream_beta += &upstream_coefficients;
    }
    if let Some(upstream_fitted) = upstream_fitted {
        upstream_beta += &dense_atb(x, upstream_fitted);
        grad_x += &dense_ab(upstream_fitted, beta.t());
    }

    let mut lambda_adjoint = upstream_lambda;
    if upstream_beta.iter().any(|value| *value != 0.0) {
        // A downstream loss that explicitly uses beta_hat or fitted = X beta_hat
        // cannot use the REML envelope shortcut.  Route those seeds through
        // the fixed-rho KKT adjoint M u = upstream_beta, then differentiate
        // X, y, weights, and S through the ridge solve.
        add_ridge_profile_vjp_with_lambda_grad(
            1.0,
            x,
            y,
            penalty,
            &weight,
            lambda,
            &inverse_hessian,
            beta,
            upstream_beta.view(),
            &mut grad_x,
            &mut grad_y,
            &mut grad_penalty,
            &mut grad_weights,
            &mut lambda_adjoint,
        );
    }

    if upstream_reml_score != 0.0 {
        add_reml_score_vjp(
            upstream_reml_score,
            x,
            &weight,
            &inverse_hessian,
            beta,
            &residual,
            &fit.sigma2,
            nu,
            lambda,
            &fit.cache,
            &mut grad_x,
            &mut grad_y,
            &mut grad_penalty,
            &mut grad_weights,
        )?;
        lambda_adjoint += upstream_reml_score * fit.reml_grad_lambda;
    }

    if upstream_edf != 0.0 {
        lambda_adjoint += add_edf_vjp(
            upstream_edf,
            x,
            penalty,
            &weight,
            lambda,
            &inverse_hessian,
            &mut grad_x,
            &mut grad_penalty,
            &mut grad_weights,
        );
    }

    if lambda_adjoint != 0.0 && implicit_rho_usable {
        let root_scale = -lambda_adjoint * lambda / fit.reml_hess_rho;
        add_reml_rho_gradient_vjp(
            root_scale,
            x,
            y,
            penalty,
            &weight,
            lambda,
            &inverse_hessian,
            beta,
            &residual,
            &fit.sigma2,
            nu,
            &mut grad_x,
            &mut grad_y,
            &mut grad_penalty,
            &mut grad_weights,
        );
    }

    // The forward consumes `S` only through the canonicalization
    // `S_canon = 0.5 (S + Sᵀ)`. By the chain rule, the gradient w.r.t. an
    // input `S_input` is `0.5 (G + Gᵀ)` where `G = ∂L/∂S_canon` is what the
    // per-helper VJPs accumulate. Symmetrize the full matrix here so a
    // single-entry perturbation `δS = ε E_{i,j}` (asymmetric, as
    // `torch.autograd.gradcheck` produces) sees the gradient component
    // `0.5 (G[i,j] + G[j,i])` it expects from FD — no caller-side
    // bookkeeping required.
    let p = grad_penalty.nrows();
    for i in 0..p {
        for j in (i + 1)..p {
            let avg = 0.5 * (grad_penalty[[i, j]] + grad_penalty[[j, i]]);
            grad_penalty[[i, j]] = avg;
            grad_penalty[[j, i]] = avg;
        }
    }
    finish_gaussian_reml_weight_vjp(weight.view(), d, upstream_reml_score, &mut grad_weights);
    Ok(GaussianRemlBackwardResult {
        grad_x,
        grad_y,
        grad_penalty,
        grad_weights,
    })
}

pub fn gaussian_reml_multi_closed_form_backward_batch<'a>(
    problems: &[GaussianRemlMultiBackwardProblem<'a>],
    penalty: ArrayView2<'a, f64>,
) -> Vec<Result<GaussianRemlBackwardResult, EstimationError>> {
    let inverse_hessians = batched_inverse_hessians_from_caches(problems);
    let results: Vec<Result<GaussianRemlBackwardResult, EstimationError>> = problems
        .par_iter()
        .zip(inverse_hessians.into_par_iter())
        .map(|(problem, inverse_hessian_result)| {
            validate_gaussian_reml_backward_upstreams(
                problem.x.view(),
                problem.y.view(),
                penalty,
                problem.grad_lambda,
                problem.grad_coefficients.as_ref().map(|g| g.view()),
                problem.grad_fitted.as_ref().map(|g| g.view()),
                problem.grad_reml_score,
                problem.grad_edf,
            )?;
            validate_gaussian_reml_forward_fit(
                problem.x.view(),
                problem.y.view(),
                penalty,
                problem.weights.as_ref().map(|w| w.view()),
                problem.fit,
            )?;
            let n = problem.x.nrows();
            let p = problem.x.ncols();
            let d = problem.y.ncols();
            let weight = gaussian_reml_weights(n, problem.weights.as_ref().map(|w| w.view()))?;
            let inverse_hessian = inverse_hessian_result?;
            // Same selection-validity rule as the single-problem entry above:
            // the implicit λ̂-root channel is usable only for an INTERIOR
            // stationary root with usable ρ-curvature (a ρ̂ railed at a box
            // endpoint is locally the constant projection — its channel is 0).
            let rho_at_bound = problem.fit.rho == problem.fit.rho_domain.0
                || problem.fit.rho == problem.fit.rho_domain.1;
            // Same resolution rule as the single-problem entry above: the
            // curvature is a measurement only above the bound its own evaluator
            // accumulated, and a result that carries no bound is not usable.
            let implicit_rho_usable = problem.fit.reml_hess_rho.is_finite()
                && problem
                    .fit
                    .reml_hess_rho_roundoff
                    .is_some_and(|band| problem.fit.reml_hess_rho.abs() > band)
                && !rho_at_bound;
            gaussian_reml_multi_closed_form_backward_from_fit_with_inverse_hessian_impl(
                problem.x.view(),
                problem.y.view(),
                penalty,
                weight,
                problem.fit,
                inverse_hessian,
                problem.grad_lambda,
                problem.grad_coefficients.as_ref().map(|g| g.view()),
                problem.grad_fitted.as_ref().map(|g| g.view()),
                problem.grad_reml_score,
                problem.grad_edf,
                implicit_rho_usable,
                n,
                p,
                d,
            )
        })
        .collect();
    results
}

fn rho_derivatives_to_lambda(lambda: f64, grad_rho: f64, hess_rho: f64) -> (f64, f64) {
    (grad_rho / lambda, (hess_rho - grad_rho) / (lambda * lambda))
}

fn validate_gaussian_reml_backward_upstreams(
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    upstream_lambda: f64,
    upstream_coefficients: Option<ArrayView2<'_, f64>>,
    upstream_fitted: Option<ArrayView2<'_, f64>>,
    upstream_reml_score: f64,
    upstream_edf: f64,
) -> Result<(), EstimationError> {
    if !(upstream_lambda.is_finite() && upstream_reml_score.is_finite() && upstream_edf.is_finite())
    {
        crate::bail_invalid_estim!("Gaussian REML backward upstream scalars must be finite");
    }
    if let Some(upstream_coefficients) = upstream_coefficients {
        if upstream_coefficients.dim() != (x.ncols(), y.ncols()) {
            crate::bail_invalid_estim!(
                "Gaussian REML backward coefficient upstream shape mismatch: expected {}x{}, got {}x{}",
                x.ncols(),
                y.ncols(),
                upstream_coefficients.nrows(),
                upstream_coefficients.ncols()
            );
        }
        if upstream_coefficients.iter().any(|value| !value.is_finite()) {
            crate::bail_invalid_estim!(
                "Gaussian REML backward coefficient upstream must be finite"
            );
        }
    }
    if let Some(upstream_fitted) = upstream_fitted {
        if upstream_fitted.dim() != y.dim() {
            crate::bail_invalid_estim!(
                "Gaussian REML backward fitted upstream shape mismatch: expected {}x{}, got {}x{}",
                y.nrows(),
                y.ncols(),
                upstream_fitted.nrows(),
                upstream_fitted.ncols()
            );
        }
        if upstream_fitted.iter().any(|value| !value.is_finite()) {
            crate::bail_invalid_estim!("Gaussian REML backward fitted upstream must be finite");
        }
    }
    validate_gaussian_reml_design(x, penalty, None)?;
    Ok(())
}

fn validate_gaussian_reml_forward_fit(
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    fit: &GaussianRemlMultiResult,
) -> Result<(), EstimationError> {
    // Fingerprint the canonicalized penalty: caches are keyed on the
    // symmetric average, and the caller may hand us a raw input (e.g. a
    // single-entry-perturbed matrix produced by ``torch.autograd.gradcheck``).
    let penalty_owned = canonicalize_penalty(penalty);
    let penalty = penalty_owned.view();
    let n = x.nrows();
    let p = x.ncols();
    let d = y.ncols();
    validate_gaussian_reml_design(x, penalty, weights)?;
    validate_gaussian_reml_eigen_cache(&fit.cache, p)?;
    if y.nrows() != n
        || fit.coefficients.dim() != (p, d)
        || fit.fitted.dim() != (n, d)
        || fit.sigma2.len() != d
    {
        crate::bail_invalid_estim!(
            "Gaussian REML backward forward-state shape mismatch: expected coefficients=({p},{d}), fitted=({n},{d}), sigma2={d}"
        );
    }
    if !(fit.lambda.is_finite()
        && fit.lambda > 0.0
        && fit.rho.is_finite()
        && fit.reml_score.is_finite()
        && fit.reml_hess_rho.is_finite()
        && fit.edf.is_finite())
        || fit.coefficients.iter().any(|value| !value.is_finite())
        || fit.fitted.iter().any(|value| !value.is_finite())
        || fit
            .sigma2
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
    {
        crate::bail_invalid_estim!(
            "Gaussian REML backward requires a finite forward state with positive profiled scales"
        );
    }
    let penalty_fingerprint = array2_bits_fingerprint(&penalty);
    if fit.cache.penalty_fingerprint != penalty_fingerprint {
        crate::bail_invalid_estim!("Gaussian REML backward forward-state penalty mismatch");
    }
    let weight = gaussian_reml_weights(n, weights)?;
    let xtwx = dense_xt_diag_x(x, weight.view());
    if fit.cache.xtwx_fingerprint != array2_bits_fingerprint(&xtwx) {
        crate::bail_invalid_estim!("Gaussian REML backward forward-state X'WX mismatch");
    }
    Ok(())
}

fn gaussian_reml_inverse_hessian_from_cache(
    cache: &GaussianRemlEigenCache,
    lambda: f64,
) -> Result<Array2<f64>, EstimationError> {
    if !(lambda.is_finite() && lambda > 0.0) {
        crate::bail_invalid_estim!(
            "Gaussian REML lambda must be finite and positive; got {lambda}"
        );
    }
    let (p, data_rank) = cache.coefficient_basis.dim();
    let spectrum = PenaltyRangeSpectrum::of(cache);
    let mut scaled_basis = cache.coefficient_basis.clone();
    for eig in 0..data_rank {
        // `H = XᵀWX + λS` must be assembled from the same `S` the objective
        // scores; a direction the range predicate calls null carries no `λδ`
        // here either (#2740).
        let scale = 1.0 / (1.0 + lambda * spectrum.get(eig));
        for row in 0..p {
            scaled_basis[[row, eig]] *= scale;
        }
    }
    let mut inverse = dense_ab(scaled_basis.view(), cache.coefficient_basis.t());
    if cache.data_null_basis.ncols() > 0 {
        // The data-null modes see only `λS`, and `B₀ᵀSB₀ = I`.
        let data_null = dense_ab(cache.data_null_basis.view(), cache.data_null_basis.t());
        inverse.scaled_add(1.0 / lambda, &data_null);
    }
    if inverse.iter().any(|value| !value.is_finite()) {
        return Err(EstimationError::InnerSolveUnresolvedAtRho {
            context: "penalized inverse at this smoothing strength",
        });
    }
    Ok(inverse)
}

fn batched_inverse_hessians_from_caches(
    problems: &[GaussianRemlMultiBackwardProblem<'_>],
) -> Vec<Result<Array2<f64>, EstimationError>> {
    if problems.is_empty() {
        return Vec::new();
    }
    let p = problems[0].fit.cache.coefficient_basis.nrows();
    let uniform = p > 0
        && problems.iter().all(|problem| {
            let cache = &problem.fit.cache;
            cache.coefficient_basis.dim() == (p, p)
                && cache.penalty_eigenvalues.len() == p
                && cache.data_null_basis.ncols() == 0
        });
    if uniform && problems.len() > 1 {
        let mut scaled_basis = Array3::<f64>::zeros((problems.len(), p, p));
        let mut basis = Array3::<f64>::zeros((problems.len(), p, p));
        let mut valid = true;
        for (idx, problem) in problems.iter().enumerate() {
            let lambda = problem.fit.lambda;
            if !(lambda.is_finite() && lambda > 0.0) {
                valid = false;
                break;
            }
            let cache = &problem.fit.cache;
            let spectrum = PenaltyRangeSpectrum::of(cache);
            basis
                .slice_mut(s![idx, .., ..])
                .assign(&cache.coefficient_basis);
            for eig in 0..p {
                let scale = 1.0 / (1.0 + lambda * spectrum.get(eig));
                for row in 0..p {
                    scaled_basis[[idx, row, eig]] = cache.coefficient_basis[[row, eig]] * scale;
                }
            }
        }
        if valid
            && let Some(inverses) =
                gam_gpu::try_fast_abt_strided_batched(scaled_basis.view(), basis.view())
        {
            return inverses
                .axis_iter(Axis(0))
                .map(|inverse| Ok(inverse.to_owned()))
                .collect();
        }
    }
    problems
        .iter()
        .map(|problem| {
            gaussian_reml_inverse_hessian_from_cache(&problem.fit.cache, problem.fit.lambda)
        })
        .collect()
}

/// Side-effects of the ridge-profile VJP that are independent of λ.
///
/// Computes the KKT adjoint `m = M^{-1} u` for `u = upstream_beta` and accumulates
/// the partials w.r.t. `X`, `y`, `S`, and `w` into the provided gradient buffers.
/// Returns `m` so callers that also need `∂L/∂λ` can fold in the λ-adjoint dot
/// product `−scale · ⟨m, S β⟩` without recomputing the adjoint solve.
fn ridge_profile_vjp_data_partials(
    scale: f64,
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    weights: &Array1<f64>,
    lambda: f64,
    inverse_hessian: &Array2<f64>,
    beta: &Array2<f64>,
    upstream_beta: ArrayView2<'_, f64>,
    grad_x: &mut Array2<f64>,
    grad_y: &mut Array2<f64>,
    grad_penalty: &mut Array2<f64>,
    grad_weights: &mut Array1<f64>,
) -> Array2<f64> {
    let m = dense_ab(inverse_hessian.view(), upstream_beta);
    let c = dense_ab(m.view(), beta.t());
    let c_sym = &c + &c.t();
    let ymt = dense_ab(y, m.t());
    let xcs = dense_ab(x, c_sym.view());
    for i in 0..x.nrows() {
        let wi = weights[i] * scale;
        for k in 0..x.ncols() {
            grad_x[[i, k]] += wi * (ymt[[i, k]] - xcs[[i, k]]);
        }
    }

    let xm = dense_ab(x, m.view());
    for i in 0..x.nrows() {
        let wi = weights[i] * scale;
        for j in 0..y.ncols() {
            grad_y[[i, j]] += wi * xm[[i, j]];
        }
    }

    let xc = dense_ab(x, c.view());
    for i in 0..x.nrows() {
        let mut from_b = 0.0;
        for j in 0..y.ncols() {
            from_b += y[[i, j]] * xm[[i, j]];
        }
        let mut from_a = 0.0;
        for k in 0..x.ncols() {
            from_a += x[[i, k]] * xc[[i, k]];
        }
        grad_weights[i] += scale * (from_b - from_a);
    }

    for row in 0..penalty.nrows() {
        for col in 0..penalty.ncols() {
            let mut value = 0.0;
            for output in 0..beta.ncols() {
                value += m[[row, output]] * beta[[col, output]];
            }
            grad_penalty[[row, col]] -= scale * lambda * value;
        }
    }
    m
}

/// Ridge-profile VJP for callers that also need `∂L/∂λ`.
///
/// Accumulates the data/penalty/weight partials and adds the implicit-function
/// λ-adjoint contribution `−scale · ⟨M^{-1} u, S β⟩` into `lambda_adjoint_out`.
fn add_ridge_profile_vjp_with_lambda_grad(
    scale: f64,
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    weights: &Array1<f64>,
    lambda: f64,
    inverse_hessian: &Array2<f64>,
    beta: &Array2<f64>,
    upstream_beta: ArrayView2<'_, f64>,
    grad_x: &mut Array2<f64>,
    grad_y: &mut Array2<f64>,
    grad_penalty: &mut Array2<f64>,
    grad_weights: &mut Array1<f64>,
    lambda_adjoint_out: &mut f64,
) {
    let m = ridge_profile_vjp_data_partials(
        scale,
        x,
        y,
        penalty,
        weights,
        lambda,
        inverse_hessian,
        beta,
        upstream_beta,
        grad_x,
        grad_y,
        grad_penalty,
        grad_weights,
    );
    let penalty_beta = dense_ab(penalty, beta.view());
    let dot = m
        .iter()
        .zip(penalty_beta.iter())
        .map(|(left, right)| left * right)
        .sum::<f64>();
    *lambda_adjoint_out += -scale * dot;
}

/// Ridge-profile VJP for callers that hold λ fixed (e.g. the implicit-root
/// partial inside `add_reml_rho_gradient_vjp`). The λ-adjoint dot product is
/// skipped entirely — it would be unused work in this branch.
fn add_ridge_profile_vjp_fixed_lambda(
    scale: f64,
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    weights: &Array1<f64>,
    lambda: f64,
    inverse_hessian: &Array2<f64>,
    beta: &Array2<f64>,
    upstream_beta: ArrayView2<'_, f64>,
    grad_x: &mut Array2<f64>,
    grad_y: &mut Array2<f64>,
    grad_penalty: &mut Array2<f64>,
    grad_weights: &mut Array1<f64>,
) {
    ridge_profile_vjp_data_partials(
        scale,
        x,
        y,
        penalty,
        weights,
        lambda,
        inverse_hessian,
        beta,
        upstream_beta,
        grad_x,
        grad_y,
        grad_penalty,
        grad_weights,
    );
}

fn add_reml_score_vjp(
    scale: f64,
    x: ArrayView2<'_, f64>,
    weights: &Array1<f64>,
    inverse_hessian: &Array2<f64>,
    beta: &Array2<f64>,
    residual: &Array2<f64>,
    sigma2: &Array1<f64>,
    nu: f64,
    lambda: f64,
    cache: &GaussianRemlEigenCache,
    grad_x: &mut Array2<f64>,
    grad_y: &mut Array2<f64>,
    grad_penalty: &mut Array2<f64>,
    grad_weights: &mut Array1<f64>,
) -> Result<(), EstimationError> {
    let d = beta.ncols() as f64;
    let xp = dense_ab(x, inverse_hessian.view());
    let penalty_pinv = gaussian_reml_penalty_pseudoinverse_from_cache(cache)?;
    for row in 0..grad_penalty.nrows() {
        for col in 0..grad_penalty.ncols() {
            grad_penalty[[row, col]] +=
                scale * 0.5 * d * (lambda * inverse_hessian[[col, row]] - penalty_pinv[[col, row]]);
        }
    }
    for i in 0..x.nrows() {
        let wi = weights[i] * scale * d;
        for k in 0..x.ncols() {
            grad_x[[i, k]] += wi * xp[[i, k]];
        }
        let mut leverage = 0.0;
        for k in 0..x.ncols() {
            leverage += x[[i, k]] * xp[[i, k]];
        }
        grad_weights[i] += scale * 0.5 * d * leverage;
    }

    for j in 0..beta.ncols() {
        let dp = sigma2[j] * nu;
        let coef = scale * 0.5 * nu / dp;
        add_deviance_profile_vjp(
            coef,
            j,
            x,
            weights,
            beta,
            residual,
            grad_x,
            grad_y,
            grad_weights,
        );
        add_rank_one_penalty_vjp(coef * lambda, beta.column(j), grad_penalty);
    }
    Ok(())
}

/// VJP contribution from an upstream gradient on `edf`.
///
/// With `M = X^T W X + λ S`, `edf = trace(M^{-1} · X^T W X) = p - λ trace(M^{-1} S)`.
/// Holding `λ` fixed, the direct partials are
///   ∂edf/∂A = λ M^{-1} S M^{-1}      (A = X^T W X, symmetric)
///   ∂edf/∂S = −λ M^{-1} A M^{-1} = −λ M^{-1} + λ² M^{-1} S M^{-1}
///   ∂edf/∂λ = −trace(M^{-1} S) + λ trace((M^{-1} S)²)
/// The λ-component is returned as the lambda_adjoint contribution and routed
/// through the implicit-function chain by the caller (same path as
/// `upstream_lambda` and `upstream_reml_score`).
fn add_edf_vjp(
    scale: f64,
    x: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    weights: &Array1<f64>,
    lambda: f64,
    inverse_hessian: &Array2<f64>,
    grad_x: &mut Array2<f64>,
    grad_penalty: &mut Array2<f64>,
    grad_weights: &mut Array1<f64>,
) -> f64 {
    // m_inv_s = M^{-1} S, then g_a = λ M^{-1} S M^{-1} = ∂edf/∂A.
    let m_inv_s = dense_ab(inverse_hessian.view(), penalty);
    let mut g_a = dense_ab(m_inv_s.view(), inverse_hessian.view());
    g_a.mapv_inplace(|v| v * lambda);

    // Chain ∂edf/∂A through A = X^T W X.
    //   grad_X += scale · 2 · (W X) · G_A
    //   grad_w_i += scale · (X G_A X^T)_{ii}
    let xg = dense_ab(x, g_a.view());
    // Row-scaled dense accumulate: grad_x[i,:] += (2·scale·weights[i]) · xg[i,:].
    // (Inlined here — the former `assembly::add_row_scaled_dense_into` helper was
    // removed as "unused" by 0cb722d, which missed this gam-pyffi-reachable caller.)
    let leading_scale = 2.0 * scale;
    for i in 0..xg.nrows() {
        let row_scale = leading_scale * weights[i];
        for k in 0..xg.ncols() {
            grad_x[[i, k]] += row_scale * xg[[i, k]];
        }
    }
    for i in 0..x.nrows() {
        let mut quad = 0.0;
        for k in 0..x.ncols() {
            quad += x[[i, k]] * xg[[i, k]];
        }
        grad_weights[i] += scale * quad;
    }

    // ∂edf/∂S = -λ M^{-1} + λ² M^{-1} S M^{-1} = -λ M^{-1} + λ · g_a
    // (since g_a = λ M^{-1} S M^{-1}, so λ · g_a = λ² M^{-1} S M^{-1}).
    for row in 0..grad_penalty.nrows() {
        for col in 0..grad_penalty.ncols() {
            grad_penalty[[row, col]] +=
                scale * (-lambda * inverse_hessian[[row, col]] + lambda * g_a[[row, col]]);
        }
    }

    // ∂edf/∂λ (with A, S fixed) = -tr(M^{-1} S) + λ tr((M^{-1} S)²).
    let p_dim = m_inv_s.nrows();
    let mut tr_m_inv_s = 0.0;
    for i in 0..p_dim {
        tr_m_inv_s += m_inv_s[[i, i]];
    }
    let mut tr_squared = 0.0;
    for i in 0..p_dim {
        for j in 0..p_dim {
            tr_squared += m_inv_s[[i, j]] * m_inv_s[[j, i]];
        }
    }
    scale * (-tr_m_inv_s + lambda * tr_squared)
}

fn add_reml_rho_gradient_vjp(
    scale: f64,
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    weights: &Array1<f64>,
    lambda: f64,
    inverse_hessian: &Array2<f64>,
    beta: &Array2<f64>,
    residual: &Array2<f64>,
    sigma2: &Array1<f64>,
    nu: f64,
    grad_x: &mut Array2<f64>,
    grad_y: &mut Array2<f64>,
    grad_penalty: &mut Array2<f64>,
    grad_weights: &mut Array1<f64>,
) {
    let d = beta.ncols() as f64;
    let inverse_s = dense_ab(inverse_hessian.view(), penalty);
    let trace_kernel = dense_ab(inverse_s.view(), inverse_hessian.view());
    for row in 0..grad_penalty.nrows() {
        for col in 0..grad_penalty.ncols() {
            grad_penalty[[row, col]] += scale
                * 0.5
                * d
                * lambda
                * (inverse_hessian[[col, row]] - lambda * trace_kernel[[col, row]]);
        }
    }
    let xt = dense_ab(x, trace_kernel.view());
    for i in 0..x.nrows() {
        let wi = -scale * d * lambda * weights[i];
        for k in 0..x.ncols() {
            grad_x[[i, k]] += wi * xt[[i, k]];
        }
        let mut quad = 0.0;
        for k in 0..x.ncols() {
            quad += x[[i, k]] * xt[[i, k]];
        }
        grad_weights[i] -= scale * 0.5 * d * lambda * quad;
    }

    let s_beta = dense_ab(penalty, beta.view());
    let mut upstream_beta = Array2::<f64>::zeros(beta.dim());
    for j in 0..beta.ncols() {
        let dp = sigma2[j] * nu;
        let q = lambda * beta.column(j).dot(&s_beta.column(j));
        let q_coef = scale * nu / dp;
        for row in 0..beta.nrows() {
            upstream_beta[[row, j]] = q_coef * lambda * s_beta[[row, j]];
        }
        let dp_coef = -scale * 0.5 * nu * q / (dp * dp);
        add_rank_one_penalty_vjp(
            (0.5 * q_coef + dp_coef) * lambda,
            beta.column(j),
            grad_penalty,
        );
        add_deviance_profile_vjp(
            dp_coef,
            j,
            x,
            weights,
            beta,
            residual,
            grad_x,
            grad_y,
            grad_weights,
        );
    }
    // The implicit-root VJP holds lambda fixed inside this partial; only the
    // data, penalty, and weight side effects from the ridge solve are needed.
    add_ridge_profile_vjp_fixed_lambda(
        1.0,
        x,
        y,
        penalty,
        weights,
        lambda,
        inverse_hessian,
        beta,
        upstream_beta.view(),
        grad_x,
        grad_y,
        grad_penalty,
        grad_weights,
    );
}

fn add_rank_one_penalty_vjp(
    scale: f64,
    beta_col: ArrayView1<'_, f64>,
    grad_penalty: &mut Array2<f64>,
) {
    for row in 0..beta_col.len() {
        for col in 0..beta_col.len() {
            grad_penalty[[row, col]] += scale * beta_col[row] * beta_col[col];
        }
    }
}

/// Relative rank tolerance in the supplied penalty's coefficient frame.
/// Applying it to the data-whitened spectrum would make rank depend on X.
/// No absolute floor is used, preserving invariance under S -> c S.
fn penalty_range_tolerance(eigenvalues: ArrayView1<'_, f64>) -> f64 {
    let max_abs = eigenvalues
        .iter()
        .fold(0.0_f64, |acc, &value| acc.max(value.abs()));
    max_abs * EIGEN_REL_TOL
}

/// All score and adjoint consumers use the same penalty range (#2740).
/// Its dimension comes from the supplied penalty, before data whitening
/// (#2833). The ascending generalized spectrum's first `nullity` entries
/// represent its nullspace, including any positive eigensolver roundoff.
impl GaussianRemlEigenCache {
    /// The λ-selection domain of this penalty against this design (#2812).
    /// The score's penalty-range modes enter as `log(1 + e^ρ δ_j)` over the
    /// positive penalty-range eigenvalues `δ_j`, so below
    /// `ln √ε − ln δ_max` every mode is unpenalized to the gradient's
    /// resolution and above `−ln √ε − ln δ_min` every mode is switched off to
    /// it (the derivation is in `estimate::rho_domain`). A spectrum with no
    /// positive mode keeps the precision box.
    pub fn resolvability_rho_domain(&self) -> (f64, f64) {
        let spectrum = PenaltyRangeSpectrum::of(self);
        let mut delta_min = f64::INFINITY;
        let mut delta_max = 0.0_f64;
        for delta in spectrum.iter() {
            if delta > 0.0 {
                delta_min = delta_min.min(delta);
                delta_max = delta_max.max(delta);
            }
        }
        let interval = (delta_max > 0.0).then(|| {
            (
                crate::estimate::rho_domain::log_gradient_resolution() - delta_max.ln(),
                -crate::estimate::rho_domain::log_gradient_resolution() - delta_min.ln(),
            )
        });
        crate::estimate::rho_domain::coordinate_domain(interval, None)
    }
}

#[derive(Clone, Copy)]
struct PenaltyRangeSpectrum<'a> {
    eigenvalues: &'a Array1<f64>,
    nullity: usize,
}

impl<'a> PenaltyRangeSpectrum<'a> {
    fn of(cache: &'a GaussianRemlEigenCache) -> Self {
        Self {
            eigenvalues: &cache.penalty_eigenvalues,
            nullity: cache.nullity,
        }
    }

    fn len(&self) -> usize {
        self.eigenvalues.len()
    }

    /// `δ_i` when direction `i` is in the range of `S`, exactly `0.0` when it is
    /// not.
    #[inline]
    fn get(&self, index: usize) -> f64 {
        let delta = self.eigenvalues[index];
        if index >= self.nullity { delta } else { 0.0 }
    }

    fn iter(&self) -> impl Iterator<Item = f64> + '_ {
        (0..self.len()).map(move |index| self.get(index))
    }

    /// Check that every direction of the declared range has positive curvature.
    fn rank(&self) -> usize {
        self.iter().filter(|&delta| delta > 0.0).count()
    }
}

fn gaussian_reml_penalty_pseudoinverse_from_cache(
    cache: &GaussianRemlEigenCache,
) -> Result<Array2<f64>, EstimationError> {
    let (p, data_rank) = cache.coefficient_basis.dim();
    // Divide only on the natural penalty range. A positive roundoff mode in
    // its nullspace must never enter this inverse (#2739/#2740).
    let spectrum = PenaltyRangeSpectrum::of(cache);
    let selected: Vec<usize> = (0..data_rank).filter(|eig| spectrum.get(*eig) > 0.0).collect();
    if selected.len() != cache.penalty_rank {
        crate::bail_invalid_estim!(
            "Gaussian REML penalty pseudoinverse: the cache reports penalty_rank={} but {} of its \
             {data_rank} eigenvalues in the declared range are positive; the pseudoinverse \
             divides by each selected eigenvalue, so it cannot reconcile a rank it did not \
             derive",
            cache.penalty_rank,
            selected.len()
        );
    }
    let mut scaled_basis = Array2::<f64>::zeros((p, data_rank));
    for eig in selected {
        let delta = spectrum.get(eig);
        for row in 0..p {
            scaled_basis[[row, eig]] = cache.coefficient_basis[[row, eig]] / delta;
        }
    }
    let mut inverse = dense_ab(scaled_basis.view(), cache.coefficient_basis.t());
    if cache.data_null_basis.ncols() > 0 {
        // The data-null modes are S-orthonormal range directions of `S` (`B₀ᵀSB₀ = I`),
        // so the same `M·diag(δ⁺)·Mᵀ` over the pencil's full basis gives them weight one.
        let data_null = dense_ab(cache.data_null_basis.view(), cache.data_null_basis.t());
        inverse += &data_null;
    }
    Ok(inverse)
}

fn add_deviance_profile_vjp(
    scale: f64,
    output: usize,
    x: ArrayView2<'_, f64>,
    weights: &Array1<f64>,
    beta: &Array2<f64>,
    residual: &Array2<f64>,
    grad_x: &mut Array2<f64>,
    grad_y: &mut Array2<f64>,
    grad_weights: &mut Array1<f64>,
) {
    for i in 0..x.nrows() {
        let r = residual[[i, output]];
        let wr_scale = scale * weights[i] * r;
        grad_y[[i, output]] += 2.0 * wr_scale;
        for k in 0..x.ncols() {
            grad_x[[i, k]] -= 2.0 * wr_scale * beta[[k, output]];
        }
        grad_weights[i] += scale * r * r;
    }
}

fn validate_initial_lambda(lambda: f64) -> Result<f64, EstimationError> {
    if lambda.is_finite() && lambda > 0.0 {
        Ok(lambda)
    } else {
        Err(EstimationError::InvalidInput(format!(
            "Gaussian REML initial lambda must be finite and positive; got {lambda}"
        )))
    }
}

fn dense_ab(a: ArrayView2<'_, f64>, b: ArrayView2<'_, f64>) -> Array2<f64> {
    fast_ab(&a, &b)
}

fn dense_atb(a: ArrayView2<'_, f64>, b: ArrayView2<'_, f64>) -> Array2<f64> {
    fast_atb(&a, &b)
}

fn dense_xt_diag_x(x: ArrayView2<'_, f64>, w: ArrayView1<'_, f64>) -> Array2<f64> {
    fast_xt_diag_x(&x, &w)
}

fn dense_xt_diag_y(
    x: ArrayView2<'_, f64>,
    w: ArrayView1<'_, f64>,
    y: ArrayView2<'_, f64>,
) -> Array2<f64> {
    fast_xt_diag_y(&x, &w, &y)
}

/// Build eigen caches for K problems that share the same penalty matrix in a
/// single phased pipeline. X'WX construction is batched by the caller; each
/// cache then uses the same Cholesky/eigendecomposition implementation as the
/// single-fit path.
pub fn build_gaussian_reml_eigen_cache_batched(
    xtwx_matrices: Vec<Array2<f64>>,
    penalty: ArrayView2<'_, f64>,
    nullspace_dim: Option<usize>,
) -> Vec<Result<GaussianRemlEigenCache, EstimationError>> {
    let penalty_owned = canonicalize_penalty(penalty);
    let penalty = penalty_owned.view();
    let k = xtwx_matrices.len();
    if k == 0 {
        return Vec::new();
    }
    let fingerprints: Vec<u64> = xtwx_matrices.iter().map(array2_bits_fingerprint).collect();

    let p = xtwx_matrices[0].nrows();
    let uniform_square = p > 0 && xtwx_matrices.iter().all(|matrix| matrix.dim() == (p, p));
    if uniform_square && k > 1 {
        let mut lower_matrices = xtwx_matrices.clone();
        // A `NotPositiveDefinite` batch verdict falls to the per-block path so
        // each block gets its own definiteness verdict instead of one block
        // failing every other block.
        if gam_gpu::try_cholesky_batched_lower_inplace(&mut lower_matrices)
            == Some(gam_gpu::CholeskyVerdict::Factored)
        {
            // The batched penalty transform is an optional accelerator. On
            // failure we must NOT fabricate an empty Vec (indexing it per-block
            // would silently drop the transform for every block and could index
            // out of range) — instead route every block through the same
            // no-GPU-transform path used when the batched transform is
            // unavailable, which recomputes the whitened penalty on CPU from the
            // already-valid Cholesky factor `lower`.
            let transforms = batched_whitened_penalty_transforms(&lower_matrices, penalty);
            return lower_matrices
                .into_iter()
                .enumerate()
                .map(|(b, lower)| {
                    let precomputed_transform = transforms.as_ref().map(|t| t[b].clone());
                    gaussian_reml_eigen_cache_from_lower_with_transform(
                        lower,
                        penalty,
                        nullspace_dim,
                        fingerprints[b],
                        precomputed_transform,
                    )
                })
                .collect();
        }
    }

    xtwx_matrices.into_iter()
        .map(|xtwx| gaussian_reml_eigen_cache_from_xtwx(xtwx, penalty, nullspace_dim))
        .collect()
}

fn batched_whitened_penalty_transforms(
    lowers: &[Array2<f64>],
    penalty: ArrayView2<'_, f64>,
) -> Option<Vec<Array2<f64>>> {
    let first = lowers.first()?;
    let p = first.nrows();
    if p == 0 || first.ncols() != p || lowers.iter().any(|lower| lower.dim() != (p, p)) {
        return None;
    }
    let mut linv_stack = Array3::<f64>::zeros((lowers.len(), p, p));
    for (idx, lower) in lowers.iter().enumerate() {
        let l_inv = invert_lower_triangular(lower).ok()?;
        linv_stack.slice_mut(s![idx, .., ..]).assign(&l_inv);
    }
    let penalty_in_metric = gam_gpu::try_fast_ab_broadcast_b_batched(linv_stack.view(), penalty)?;
    let transformed =
        gam_gpu::try_fast_abt_strided_batched(penalty_in_metric.view(), linv_stack.view())?;
    Some(
        transformed
            .axis_iter(Axis(0))
            .map(|matrix| matrix.to_owned())
            .collect(),
    )
}

pub(crate) fn build_gaussian_reml_eigen_cache_with_nullspace_dim(
    x: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    nullspace_dim: Option<usize>,
    weights: Option<ArrayView1<'_, f64>>,
) -> Result<GaussianRemlEigenCache, EstimationError> {
    let penalty_owned = canonicalize_penalty(penalty);
    let penalty = penalty_owned.view();
    let n = x.nrows();
    validate_gaussian_reml_design(x, penalty, weights)?;
    let weight = gaussian_reml_weights(n, weights)?;

    let xtwx = dense_xt_diag_x(x, weight.view());
    // The Gram matrix remains the cache identity, never the factorization input.
    let range = weighted_design_range(x, weight.view())?;
    gaussian_reml_eigen_cache_from_design_range(
        &range, penalty, nullspace_dim, array2_bits_fingerprint(&xtwx),
    )
}

/// Householder QR `W½X = Q·R` of the weighted design, with the row signs `D` that give
/// `D·R` a positive diagonal. `D·R` is the Cholesky factor of `XᵀWX` the cache is built
/// on, so `Q·D` is the orthonormal basis its `coefficient_basis = (D·R)⁻¹·V` speaks in.
struct WeightedDesignQr {
    qr: gam_linalg::faer_ndarray::HouseholderQr,
    /// `D·R`: upper triangular with a positive diagonal.
    upper: Array2<f64>,
    /// The diagonal of `D`.
    row_signs: Vec<f64>,
}

fn weighted_design_qr(
    x: ArrayView2<'_, f64>,
    weight: ArrayView1<'_, f64>,
) -> Result<WeightedDesignQr, EstimationError> {
    // Factor the weighted design before squaring its condition number in X'WX.
    let weighted_design = Array2::from_shape_fn(x.dim(), |(row, col)| {
        weight[row].sqrt() * x[[row, col]]
    });
    let weighted_view = FaerArrayView::new(&weighted_design);
    sign_normalized_design_qr(gam_linalg::faer_ndarray::HouseholderQr::new(weighted_view.as_ref()))
}

fn householder_upper(qr: &gam_linalg::faer_ndarray::HouseholderQr) -> Array2<f64> {
    let upper_view = qr.r();
    Array2::from_shape_fn((upper_view.nrows(), upper_view.ncols()), |(row, col)| {
        upper_view[(row, col)]
    })
}

fn sign_normalized_design_qr(
    qr: gam_linalg::faer_ndarray::HouseholderQr,
) -> Result<WeightedDesignQr, EstimationError> {
    let mut upper = householder_upper(&qr);
    if upper.nrows() != upper.ncols() {
        return Err(EstimationError::FitResultInvariantViolated(format!(
            "the weighted design's QR upper factor is {}x{}, not square",
            upper.nrows(),
            upper.ncols()
        )));
    }
    if let Some((index, &pivot)) = upper
        .diag()
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite() || **value == 0.0)
    {
        return Err(EstimationError::SingularFactorPivot {
            context: "weighted design QR upper",
            index,
            pivot,
        });
    }
    let mut row_signs = vec![1.0; upper.nrows()];
    for row in 0..upper.nrows() {
        if upper[[row, row]] < 0.0 {
            upper.row_mut(row).mapv_inplace(|value| -value);
            row_signs[row] = -1.0;
        }
    }
    Ok(WeightedDesignQr { qr, upper, row_signs })
}

/// The column space of the weighted design `A = W½X` of rank `r ≤ min(n, p)`.
///
/// `Z₀` is an orthonormal basis of `null(A)` and `Z₁` one of its orthogonal
/// complement, so `A = A·Z₁·Z₁ᵀ` and `A·Z₁` has full column rank `r` and the same
/// column space as `A`. The factor is the Householder QR of `A·Z₁`: its head rows
/// of `Qᵀ·W½y` are the response's coordinates in `col(A)` and its `n − r` tail
/// rows are the part no column reaches, exactly as for a full-rank design (see
/// [`rotated_weighted_response`]).
///
/// The rank is read off the Householder `R` of `A` itself (`A = Q·R`, so
/// `null(A) = null(R)`), by the column-pivoted QR of `Rᵀ` at its own derived
/// band ([`gam_linalg::roundoff::householder_qr_backward_band`]): a trailing
/// block inside the factorization's backward error is indistinguishable from
/// zero columns.
struct WeightedDesignRange {
    /// `Z₀`, `p × (p − r)`.
    null_basis: Array2<f64>,
    /// `Z₁`, `p × r`; `None` when `r = p`, where `Z₁ = I`.
    range_basis: Option<Array2<f64>>,
    /// Householder QR of `A·Z₁`.
    factor: WeightedDesignQr,
}

fn weighted_design_range(
    x: ArrayView2<'_, f64>,
    weight: ArrayView1<'_, f64>,
) -> Result<WeightedDesignRange, EstimationError> {
    let p = x.ncols();
    let weighted_design = Array2::from_shape_fn(x.dim(), |(row, col)| {
        weight[row].sqrt() * x[[row, col]]
    });
    let weighted_view = FaerArrayView::new(&weighted_design);
    let qr = gam_linalg::faer_ndarray::HouseholderQr::new(weighted_view.as_ref());
    let upper = householder_upper(&qr);
    if upper.iter().any(|value| !value.is_finite()) {
        return Err(EstimationError::FitResultInvariantViolated(
            "the weighted design's QR upper factor carries a non-finite entry".to_string(),
        ));
    }
    let (null_basis, rank) = gam_linalg::faer_ndarray::rrqr_nullspace_basis(&upper.t().to_owned())
        .map_err(EstimationError::LinearSystemSolveFailed)?;
    if rank == 0 {
        return Err(EstimationError::ModelIsUnidentified {
            context: "the weighted design has no numerical rank",
        });
    }
    if rank == p {
        return Ok(WeightedDesignRange {
            null_basis,
            range_basis: None,
            factor: sign_normalized_design_qr(qr)?,
        });
    }
    let (range_basis, null_rank) = gam_linalg::faer_ndarray::rrqr_nullspace_basis(&null_basis)
        .map_err(EstimationError::LinearSystemSolveFailed)?;
    if null_basis.dim() != (p, p - rank) || null_rank != p - rank || range_basis.dim() != (p, rank)
    {
        return Err(EstimationError::FitResultInvariantViolated(format!(
            "the weighted design's null and range bases disagree with its rank: \
             null {:?}, null rank {null_rank}, range {:?}, rank {rank} of {p} columns",
            null_basis.dim(),
            range_basis.dim()
        )));
    }
    let factor = weighted_design_qr(dense_ab(x, range_basis.view()).view(), weight)?;
    Ok(WeightedDesignRange {
        null_basis,
        range_basis: Some(range_basis),
        factor,
    })
}

/// The eigen cache of `(XᵀWX, S)` built on the design's range factor, including
/// designs whose `XᵀWX` is singular (#3366).
///
/// With `Z₀, Z₁` from [`WeightedDesignRange`] write `S₀₀ = Z₀ᵀSZ₀`,
/// `S₀₁ = Z₀ᵀSZ₁`, `S₁₁ = Z₁ᵀSZ₁`. The model is identified exactly when `S₀₀` is
/// positive definite: a direction of `null(X)` the penalty does not reach leaves
/// the penalized likelihood flat. Then for `β = Z₁a + Z₀b` the data see only `a`,
/// the penalty is minimised over `b` at `b = −S₀₀⁻¹S₀₁a`, and what remains is the
/// full-rank problem on `X_a = X·Z₁` with the Schur complement
/// `S_eff = S₁₁ − S₁₀S₀₀⁻¹S₀₁`, mapped back by `T = Z₁ − Z₀S₀₀⁻¹S₀₁`. With
/// `B₀ = Z₀·S₀₀^(-1/2)`, `M = [T·C_a, B₀]` diagonalises the pencil:
/// `MᵀXᵀWXM = diag(I, 0)` and `MᵀSM = diag(Δ, I)`.
///
/// The score terms follow from that congruence. `|XᵀWX + λS|` is
/// `|X_aᵀWX_a|·Π(1+λδ)·λ^(p−r)·|S₀₀|` (the `Z` rotation is orthogonal and the
/// shear to `[Z₁ − Z₀S₀₀⁻¹S₀₁, Z₀]` is unimodular), and `|λS|₊` carries the same
/// `λ^(p−r)` over the `p − r` data-null directions, so both cancel in the REML
/// ratio and the reduced cache keeps `penalty_rank = rank(S_eff)`,
/// `logdet_xtwx = log|X_aᵀWX_a|` and `logdet_penalty_positive = log|S|₊ − log|S₀₀|`.
/// The last is not `log|S_eff|₊`: a pseudo-determinant is not invariant under the
/// shear once `S_eff` is singular, while `|S|₊` is read in the supplied penalty's
/// own frame like every full-rank cache. The nullity `r − rank(S_eff)` equals
/// `p − rank(S)`, so `ν = n − nullity` is unchanged.
fn gaussian_reml_eigen_cache_from_design_range(
    range: &WeightedDesignRange,
    penalty: ArrayView2<'_, f64>,
    nullspace_dim: Option<usize>,
    xtwx_fingerprint: u64,
) -> Result<GaussianRemlEigenCache, EstimationError> {
    let lower = range.factor.upper.t().to_owned();
    let Some(range_basis) = range.range_basis.as_ref() else {
        return gaussian_reml_eigen_cache_from_lower(lower, penalty, nullspace_dim, xtwx_fingerprint);
    };
    let null_basis = &range.null_basis;
    let unidentified = || EstimationError::ModelIsUnidentified {
        context: "the penalty leaves a direction of the design's null space unpenalized",
    };
    let (natural_eigenvalues, _) = penalty
        .eigh(Side::Lower)
        .map_err(EstimationError::EigendecompositionFailed)?;
    let natural_tolerance = penalty_range_tolerance(natural_eigenvalues.view());
    if natural_eigenvalues.iter().any(|&value| value < -natural_tolerance) {
        crate::bail_invalid_estim!("Gaussian REML penalty is not positive semidefinite");
    }
    let penalty_on_null = dense_ab(penalty, null_basis.view());
    let null_block = canonicalize_penalty(dense_atb(null_basis.view(), penalty_on_null.view()).view());
    let (null_eigenvalues, null_eigenvectors) = null_block
        .eigh(Side::Lower)
        .map_err(EstimationError::EigendecompositionFailed)?;
    // Identification certificate: the penalty must reach every data-null direction,
    // at the same rank convention that classifies the penalty's own spectrum.
    if null_eigenvalues.iter().any(|&value| !(value > natural_tolerance)) {
        return Err(unidentified());
    }
    let cross_block = dense_atb(penalty_on_null.view(), range_basis.view());
    let mut null_inverse_cross = dense_atb(null_eigenvectors.view(), cross_block.view());
    for (mut row, &value) in null_inverse_cross.rows_mut().into_iter().zip(null_eigenvalues.iter()) {
        row.mapv_inplace(|entry| entry / value);
    }
    let null_inverse_cross = dense_ab(null_eigenvectors.view(), null_inverse_cross.view());
    let range_block = dense_atb(range_basis.view(), dense_ab(penalty, range_basis.view()).view());
    let schur = canonicalize_penalty(
        (&range_block - &dense_atb(cross_block.view(), null_inverse_cross.view())).view(),
    );
    let transform = range_basis - &dense_ab(null_basis.view(), null_inverse_cross.view());
    let mut data_null_basis = dense_ab(null_basis.view(), null_eigenvectors.view());
    for (mut column, &value) in data_null_basis.columns_mut().into_iter().zip(null_eigenvalues.iter())
    {
        column.mapv_inplace(|entry| entry / value.sqrt());
    }

    let mut cache =
        gaussian_reml_eigen_cache_from_lower(lower, schur.view(), None, xtwx_fingerprint)?;
    let natural_rank = natural_eigenvalues
        .iter()
        .filter(|&&value| value > natural_tolerance)
        .count();
    if natural_rank != data_null_basis.ncols() + cache.penalty_rank {
        return Err(unidentified());
    }
    if let Some(expected_nullity) = nullspace_dim
        && expected_nullity != cache.nullity
    {
        crate::bail_invalid_estim!(
            "Gaussian REML penalty nullspace mismatch: expected {expected_nullity}, inferred {}",
            cache.nullity
        );
    }
    cache.logdet_penalty_positive = natural_eigenvalues
        .iter()
        .filter(|&&value| value > natural_tolerance)
        .map(|value| value.ln())
        .sum::<f64>()
        - null_eigenvalues.iter().map(|value| value.ln()).sum::<f64>();
    cache.coefficient_basis = dense_ab(transform.view(), cache.coefficient_basis.view());
    cache.data_null_basis = data_null_basis;
    cache.penalty_fingerprint = array2_bits_fingerprint(&penalty);
    Ok(cache)
}

/// The weighted response rotated by the design's orthogonal factor, `Qᵀ·W½Y`, split at
/// the design's `p` columns.
///
/// The leading block, sign-corrected by `D`, is `(D·R)⁻ᵀ·XᵀWY`: the response's
/// coordinates in the design's column space. Forming it as that triangular solve
/// instead (the semi-normal equations) amplifies the rounding of `XᵀWY` by the
/// design's condition number, which on a condition-`1.4e12` Duchon chart put `Σc²`
/// tens of units off a true residual of `6.3e-3` and clamped `r0` to zero (#2280).
/// Householder reflections are backward stable, so each rotated component carries
/// only `eps`-relative rounding of `W½y`.
///
/// The trailing `n − p` rows are the part of the response no column reaches, so
/// `r0_j = ‖tail(Qᵀ·W½y_j)‖²` is the unpenalized residual deviance as a sum of
/// squares, with nothing left to cancel. Returns `(leading block, r0)`.
fn rotated_weighted_response(
    factor: &WeightedDesignQr,
    weight: ArrayView1<'_, f64>,
    y: ArrayView2<'_, f64>,
) -> (Array2<f64>, Array1<f64>) {
    let (n, d) = y.dim();
    let p = factor.upper.ncols();
    let mut rotated =
        faer::Mat::<f64>::from_fn(n, d, |row, col| weight[row].sqrt() * y[[row, col]]);
    factor.qr.apply_transpose_on_the_left(rotated.as_mut());
    let head = Array2::from_shape_fn((p, d), |(row, col)| {
        factor.row_signs[row] * rotated[(row, col)]
    });
    let unpenalized_residual = Array1::from_iter((0..d).map(|col| {
        let mut accumulated = 0.0;
        for row in p..n {
            accumulated += rotated[(row, col)] * rotated[(row, col)];
        }
        accumulated
    }));
    (head, unpenalized_residual)
}

fn validate_gaussian_reml_design(
    x: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
) -> Result<(), EstimationError> {
    let n = x.nrows();
    let p = x.ncols();
    if penalty.nrows() != p || penalty.ncols() != p {
        crate::bail_invalid_estim!(
            "Gaussian REML penalty shape mismatch: expected {p}x{p}, got {}x{}",
            penalty.nrows(),
            penalty.ncols()
        );
    }
    if x.iter().chain(penalty.iter()).any(|v| !v.is_finite()) {
        crate::bail_invalid_estim!("Gaussian REML inputs must be finite");
    }
    if let Some(w) = weights {
        if w.len() != n {
            crate::bail_invalid_estim!(
                "Gaussian REML weights length mismatch: expected {n}, got {}",
                w.len()
            );
        }
        if w.iter().any(|value| !value.is_finite() || *value < 0.0) {
            crate::bail_invalid_estim!("Gaussian REML weights must be finite and non-negative");
        }
    }
    Ok(())
}

/// Effective observation count for the REML residual degrees of freedom.
///
/// A prior weight of exactly `0` is the universal "excluded / infinite-variance"
/// convention (mgcv, statsmodels): such a row must be equivalent to omitting it
/// entirely. The weighted response energy already handles this (`weight[row] *
/// y² = 0` for a zero-weight row), and a zero-weight row likewise contributes
/// nothing to `XᵀWX` / `XᵀWy`, so it cannot move the coefficients at a fixed
/// smoothing parameter. The one place a zero-weight row used to leak in was the
/// residual degrees of freedom `ν = n − nullity`, which counted the raw row
/// count `n`. That deflated `σ²`, under-smoothed `λ`, and (through `λ`) biased
/// the coefficients — growing with the number of zero-weight rows. The residual
/// DoF must instead be built from the number of rows that actually enter the
/// likelihood, i.e. those with a strictly positive weight.
fn effective_observation_count(weight: ArrayView1<'_, f64>) -> usize {
    weight.iter().filter(|&&w| w > 0.0).count()
}

fn gaussian_reml_weights(
    n: usize,
    weights: Option<ArrayView1<'_, f64>>,
) -> Result<Array1<f64>, EstimationError> {
    match weights {
        Some(w) => {
            if w.len() != n {
                crate::bail_invalid_estim!(
                    "Gaussian REML weights length mismatch: expected {n}, got {}",
                    w.len()
                );
            }
            if w.iter().any(|value| !value.is_finite() || *value < 0.0) {
                crate::bail_invalid_estim!("Gaussian REML weights must be finite and non-negative");
            }
            Ok(w.to_owned())
        }
        None => Ok(Array1::ones(n)),
    }
}

fn gaussian_reml_eigen_cache_from_xtwx(
    xtwx: Array2<f64>,
    penalty: ArrayView2<'_, f64>,
    nullspace_dim: Option<usize>,
) -> Result<GaussianRemlEigenCache, EstimationError> {
    let xtwx_fingerprint = array2_bits_fingerprint(&xtwx);
    let lower = gaussian_reml_cholesky_lower(xtwx)?;
    gaussian_reml_eigen_cache_from_lower(lower, penalty, nullspace_dim, xtwx_fingerprint)
}

/// Cache-build entry point for callers that have already computed `L =
/// chol(X'WX, lower)`. Used by the batched K-way fit path so a single
/// `cusolverDnDpotrfBatched` call factors all K matrices, then each cache
/// finishes per-fit without re-doing the Cholesky.
pub(crate) fn gaussian_reml_eigen_cache_from_lower(
    lower: Array2<f64>,
    penalty: ArrayView2<'_, f64>,
    nullspace_dim: Option<usize>,
    xtwx_fingerprint: u64,
) -> Result<GaussianRemlEigenCache, EstimationError> {
    gaussian_reml_eigen_cache_from_lower_with_transform(
        lower,
        penalty,
        nullspace_dim,
        xtwx_fingerprint,
        None,
    )
}

/// Cache-build variant that accepts a pre-computed whitened penalty
/// `L⁻¹·S·L⁻ᵀ`. Callers pass `None` to compute it from the Cholesky factor.
fn gaussian_reml_eigen_cache_from_lower_with_transform(
    lower: Array2<f64>,
    penalty: ArrayView2<'_, f64>,
    nullspace_dim: Option<usize>,
    xtwx_fingerprint: u64,
    precomputed_transform: Option<Array2<f64>>,
) -> Result<GaussianRemlEigenCache, EstimationError> {
    let p = lower.nrows();
    if lower.ncols() != p {
        crate::bail_invalid_estim!("Gaussian REML Cholesky factor must be square");
    }
    let penalty_fingerprint = array2_bits_fingerprint(&penalty);
    let logdet_xtwx = 2.0 * lower.diag().iter().map(|v| v.ln()).sum::<f64>();
    // Congruence preserves rank. Determine it in the supplied penalty's frame:
    // data whitening can give even S=I a 1e12 spectral spread (#2833).
    let (natural_eigenvalues, natural_eigenvectors) = penalty
        .eigh(Side::Lower)
        .map_err(EstimationError::EigendecompositionFailed)?;
    let natural_tolerance = penalty_range_tolerance(natural_eigenvalues.view());
    if natural_eigenvalues.iter().any(|&value| value < -natural_tolerance) {
        crate::bail_invalid_estim!("Gaussian REML penalty is not positive semidefinite");
    }
    let penalty_rank = natural_eigenvalues
        .iter()
        .filter(|&&value| value > natural_tolerance)
        .count();
    let nullity = p - penalty_rank;
    let (mut penalty_eigenvalues, eigenvectors) = match precomputed_transform {
        Some(transformed) => transformed
            .eigh(Side::Lower)
            .map_err(EstimationError::EigendecompositionFailed)?,
        None => {
            // S = C'C. Singular values of C L^-T preserve relative accuracy
            // without forming the ill-conditioned squared operator L^-1 S L^-T.
            let root_transpose = Array2::from_shape_fn((p, p), |(row, col)| {
                if col < nullity {
                    0.0
                } else {
                    natural_eigenvectors[[row, col]] * natural_eigenvalues[col].sqrt()
                }
            });
            let whitened_root = solve_lower_triangular_matrix(&lower, &root_transpose)?;
            let (_, singular, vt) = whitened_root
                .t()
                .svd(false, true)
                .map_err(EstimationError::EigendecompositionFailed)?;
            let vt = vt.ok_or_else(|| {
                EstimationError::FitResultInvariantViolated(
                    "the whitened penalty root's SVD returned no right factor although one \
                     was requested"
                        .to_string(),
                )
            })?;
            let values = Array1::from_shape_fn(p, |col| singular[p - 1 - col].powi(2));
            let vectors = Array2::from_shape_fn((p, p), |(row, col)| vt[[p - 1 - col, row]]);
            (values, vectors)
        }
    };
    // Rank tolerance must be RELATIVE to the largest eigenvalue — never
    // floored at an absolute value. The old `.max(1.0)` clamped the
    // tolerance up whenever max|eig| < 1, classifying genuine modes as
    // null for small-scale penalties (e.g. Wahba pseudo-spline `m=4`
    // with `K(p,p) ≈ 3e-4`). That broke REML's invariance under
    // `S → c·S` — the optimum λ rescales but the score landscape
    // diverges from the true marginal likelihood, and the smooth
    // contribution collapsed to ~0 on smooth truths.
    // Fully scale-invariant form: `safety · max|eig| · eps`.
    let eig_tol = penalty_range_tolerance(penalty_eigenvalues.view());
    for value in &mut penalty_eigenvalues {
        if *value < 0.0 && value.abs() <= eig_tol {
            *value = 0.0;
        }
        if *value < 0.0 {
            crate::bail_invalid_estim!(
                "Gaussian REML penalty is not positive semidefinite; eigenvalue={value:.3e}"
            );
        }
    }
    if penalty_eigenvalues.iter().skip(nullity).any(|&value| value <= 0.0) {
        return Err(EstimationError::FitResultInvariantViolated(format!(
            "the penalty spectrum has a non-positive eigenvalue past its nullity {nullity} \
             after the tolerance sweep accepted it"
        )));
    }
    penalty_eigenvalues.slice_mut(s![..nullity]).fill(0.0);
    if let Some(expected_nullity) = nullspace_dim
        && expected_nullity != nullity
    {
        crate::bail_invalid_estim!(
            "Gaussian REML penalty nullspace mismatch: expected {expected_nullity}, inferred {nullity}"
        );
    }
    let logdet_penalty_positive = natural_eigenvalues.iter().skip(nullity)
        .map(|value| value.ln()).sum();
    let coefficient_basis = solve_upper_triangular_matrix(&lower.t().to_owned(), &eigenvectors)?;

    Ok(GaussianRemlEigenCache {
        penalty_eigenvalues,
        eigenvectors,
        coefficient_basis,
        data_null_basis: Array2::zeros((p, 0)),
        xtwx_fingerprint,
        penalty_fingerprint,
        logdet_xtwx,
        logdet_penalty_positive,
        penalty_rank,
        nullity,
    })
}

fn gaussian_reml_cholesky_lower(xtwx: Array2<f64>) -> Result<Array2<f64>, EstimationError> {
    // The cache whitens by X'WX, so X'WX itself must factor. A failed Cholesky
    // means the unpenalized Gram is numerically singular, which is the same
    // verdict `weighted_design_qr` reaches from the design. Adding a diagonal
    // ridge here would build the cache of `X'WX + δI`, a different model whose
    // `logdet_xtwx` is the log of δ (#3090), so the failure is reported.
    let mut gpu_candidate = xtwx.clone();
    match gam_gpu::try_cholesky_lower_inplace(&mut gpu_candidate) {
        Some(gam_gpu::CholeskyVerdict::Factored) => return Ok(gpu_candidate),
        Some(gam_gpu::CholeskyVerdict::NotPositiveDefinite) => {
            return Err(EstimationError::ModelIsUnidentified {
                context: "the unpenalized Gram X'WX is not positive definite",
            });
        }
        None => {}
    }
    xtwx.cholesky(Side::Lower)
        .map(|chol| chol.lower_triangular())
        .map_err(|_| EstimationError::ModelIsUnidentified {
            context: "the unpenalized Gram X'WX is not positive definite",
        })
}

fn validate_gaussian_reml_eigen_cache(
    cache: &GaussianRemlEigenCache,
    p: usize,
) -> Result<(), EstimationError> {
    let data_rank = cache.coefficient_basis.ncols();
    if data_rank > p
        || cache.penalty_eigenvalues.len() != data_rank
        || cache.eigenvectors.dim() != (data_rank, data_rank)
        || cache.coefficient_basis.dim() != (p, data_rank)
        || cache.data_null_basis.dim() != (p, p - data_rank)
    {
        crate::bail_invalid_estim!(
            "Gaussian REML eigen cache dimension mismatch: expected {p} coefficients"
        );
    }
    if cache.penalty_rank > data_rank
        || cache.nullity > data_rank
        || cache.penalty_rank + cache.nullity != data_rank
    {
        crate::bail_invalid_estim!(
            "Gaussian REML eigen cache rank/nullity mismatch: rank={}, nullity={}, data rank={data_rank}",
            cache.penalty_rank,
            cache.nullity
        );
    }
    if !(cache.logdet_xtwx.is_finite() && cache.logdet_penalty_positive.is_finite()) {
        crate::bail_invalid_estim!("Gaussian REML eigen cache log-determinants must be finite");
    }
    if cache
        .penalty_eigenvalues
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
        || cache.eigenvectors.iter().any(|value| !value.is_finite())
        || cache
            .coefficient_basis
            .iter()
            .chain(cache.data_null_basis.iter())
            .any(|value| !value.is_finite())
    {
        crate::bail_invalid_estim!(
            "Gaussian REML eigen cache entries must be finite with non-negative eigenvalues"
                .to_string(),
        );
    }
    if cache.penalty_eigenvalues.windows(2).into_iter().any(|pair| pair[0] > pair[1]) {
        crate::bail_invalid_estim!("Gaussian REML eigen cache spectrum must be ascending");
    }
    if cache.penalty_eigenvalues.iter().take(cache.nullity).any(|&value| value != 0.0) {
        crate::bail_invalid_estim!("Gaussian REML eigen cache null modes must be exactly zero");
    }
    // All declared range directions must remain positive after whitening.
    let spectrum = PenaltyRangeSpectrum::of(cache);
    let classified_rank = spectrum.rank();
    if classified_rank != cache.penalty_rank {
        crate::bail_invalid_estim!(
            "Gaussian REML eigen cache reports penalty_rank={} but {classified_rank} of its {data_rank} \
             eigenvalues in its declared range are positive; the log-determinant sums run over the \
             directions that clear it while log|S|₊ and the gradient offset are denominated in \
             penalty_rank, so the two must be the same count",
            cache.penalty_rank
        );
    }
    Ok::<(), _>(())
}

fn prepare_gaussian_reml(
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    nullspace_dim: Option<usize>,
    weights: Option<ArrayView1<'_, f64>>,
    eigen_cache: Option<&GaussianRemlEigenCache>,
) -> Result<GaussianRemlPrepared, EstimationError> {
    // Enforce the symmetric-S contract once at the central forward chokepoint;
    // every closed-form forward path funnels through here.
    let penalty_owned = canonicalize_penalty(penalty);
    let penalty = penalty_owned.view();
    let n = x.nrows();
    let p = x.ncols();
    let d = y.ncols();
    validate_gaussian_reml_design(x, penalty, weights)?;
    if y.nrows() != n {
        crate::bail_invalid_estim!(
            "Gaussian REML row mismatch: X has {n} rows but Y has {}",
            y.nrows()
        );
    }
    if y.iter().any(|v| !v.is_finite()) {
        crate::bail_invalid_estim!("Gaussian REML inputs must be finite");
    }
    let weight = gaussian_reml_weights(n, weights)?;
    let n_effective = effective_observation_count(weight.view());

    let ywy = Array1::from_iter((0..d).map(|j| {
        let mut value = 0.0;
        for row in 0..n {
            value += weight[row] * y[[row, j]] * y[[row, j]];
        }
        value
    }));
    let xtwx = dense_xt_diag_x(x, weight.view());

    // A supplied cache and a built one read the response through the same Householder
    // factor of `W½X` (see [`rotated_weighted_response`]). A supplied cache built from
    // `XᵀWX` holds that factor's `D·R` as its Cholesky factor. On a rank-deficient
    // design the factor is of `W½X·Z₁` (see [`WeightedDesignRange`]).
    let range = weighted_design_range(x, weight.view())?;
    let cache = match eigen_cache {
        Some(cache) => {
            validate_gaussian_reml_eigen_cache(cache, p)?;
            let data_rank = range.factor.upper.ncols();
            if cache.coefficient_basis.ncols() != data_rank {
                crate::bail_invalid_estim!(
                    "Gaussian REML eigen cache design rank mismatch: cache has {}, design has {data_rank}",
                    cache.coefficient_basis.ncols()
                );
            }
            let xtwx_fingerprint = array2_bits_fingerprint(&xtwx);
            if cache.xtwx_fingerprint != xtwx_fingerprint {
                crate::bail_invalid_estim!("Gaussian REML eigen cache X'WX mismatch");
            }
            let penalty_fingerprint = array2_bits_fingerprint(&penalty);
            if cache.penalty_fingerprint != penalty_fingerprint {
                crate::bail_invalid_estim!("Gaussian REML eigen cache penalty mismatch");
            }
            if let Some(expected_nullity) = nullspace_dim
                && expected_nullity != cache.nullity
            {
                crate::bail_invalid_estim!(
                    "Gaussian REML eigen cache nullspace mismatch: expected {expected_nullity}, got {}",
                    cache.nullity
                );
            }
            cache.clone()
        }
        None => gaussian_reml_eigen_cache_from_design_range(
            &range, penalty, nullspace_dim, array2_bits_fingerprint(&xtwx),
        )?,
    };
    let factor = range.factor;
    if n_effective <= cache.nullity {
        crate::bail_invalid_estim!(
            "Gaussian REML requires more positive-weight rows than the nullspace dimension; got n_effective={n_effective}, nullity={}",
            cache.nullity
        );
    }
    // `c = Vᵀ·(D·R)⁻ᵀ·XᵀWy`, read off the rotated response rather than solved for.
    let (rotated_head, unpenalized_residual) = rotated_weighted_response(&factor, weight.view(), y);
    let projected_rhs = dense_atb(cache.eigenvectors.view(), rotated_head.view());
    let projected_rhs_squared = projected_rhs.mapv(|value| value * value);

    Ok(GaussianRemlPrepared {
        cache,
        ywy,
        projected_rhs_squared,
        projected_rhs,
        unpenalized_residual,
        n_effective,
        n_outputs: d,
        observation_measure: gaussian_reml_observation_measure(weight.view(), d),
    })
}

impl GaussianRemlPrepared {
    fn nu(&self) -> f64 {
        self.n_effective as f64 - self.cache.nullity as f64
    }

    fn evaluate(&self, rho: f64) -> ObjectiveEval {
        let mut value = evaluate_reml_parts(
            &self.cache,
            self.ywy.view(),
            self.unpenalized_residual.view(),
            self.projected_rhs_squared.view(),
            self.n_effective,
            self.n_outputs,
            rho,
        );
        value += self.observation_measure;
        value
    }

    fn coefficients(&self, lambda: f64) -> Array2<f64> {
        let mut scaled = self.projected_rhs.clone();
        let spectrum = PenaltyRangeSpectrum::of(&self.cache);
        for i in 0..spectrum.len() {
            let scale = 1.0 / (1.0 + lambda * spectrum.get(i));
            for value in scaled.row_mut(i) {
                *value *= scale;
            }
        }
        dense_ab(self.cache.coefficient_basis.view(), scaled.view())
    }

    /// Profiled dispersion `σ̂²_j = dp_j(ρ̂)/ν`, through the same cancellation-free
    /// decomposition the objective, the domain check and the enclosure use (see
    /// [`dispersion_residual_parts`]). Computing it as `ywy − Σ c²/(1+λδ)`
    /// returns exactly `0` on a design that interpolates its response, which
    /// would propagate a zero scale into every downstream covariance.
    fn sigma2(&self, rho: f64) -> Array1<f64> {
        let nu = self.nu();
        Array1::from_iter((0..self.n_outputs).map(|j| {
            let DispersionResidualParts {
                unpenalized_residual,
                penalized_residual,
                ..
            } = dispersion_residual_parts(
                &self.cache,
                self.unpenalized_residual.view(),
                self.projected_rhs_squared.view(),
                j,
                rho,
            );
            (unpenalized_residual + penalized_residual) / nu
        }))
    }
}

/// Roundoff resolution of the profiled residual deviance `dp_j` for one output:
/// the magnitude at or below which `dp_j` carries no significant digit and is
/// indistinguishable from exactly zero.
///
/// `dp_j = r0_j + Σ_i c²_ij·u_i` is accumulated in nearest-rounded arithmetic from
/// the components of the rotated response `Qᵀ·W½y_j`, whose squares sum to `ywy_j`
/// (see [`rotated_weighted_response`]). The absolute sum of its contributing terms
/// is at most `ywy_j + Σ_i c²_ij ≤ 2·ywy_j`, because `Σ_i c²_ij = ywy_j − r0_j` and
/// `r0_j ≥ 0` is a squared residual norm. Under the standard
/// `γ_m = m·eps/(1 − m·eps)` model the accumulated error is bounded by
/// `γ_m · 2·ywy_j`, so that product is the resolution.
///
/// Both inputs are derived, not chosen: `eps` is a machine constant and the
/// operation count is this file's own convention, single-sourced with
/// `reml_deriv_enclosure_profile` (`64 + 32·(n_eig · n_out)`, here at
/// `n_out = 1` because the check is per output) and consumed by
/// [`conservative_interval`] under the same error model. The result is
/// proportional to `ywy_j`, so the derived bar is scale-invariant: rescaling
/// `y` by `α` scales both `dp_j` and the resolution by `α²`.
fn profile_residual_resolution(cache: &GaussianRemlEigenCache, ywy_output: f64) -> f64 {
    let operations =
        64usize.saturating_add(32usize.saturating_mul(cache.penalty_eigenvalues.len()));
    let n_eps = (operations as f64) * f64::EPSILON;
    if !(ywy_output.is_finite() && ywy_output >= 0.0) || n_eps >= 1.0 {
        return f64::INFINITY;
    }
    (n_eps / (1.0 - n_eps)) * 2.0 * ywy_output
}

/// Certify that every profiled residual is RESOLVABLY positive at `rho`.
/// Residual deviance is monotone increasing in rho, so validating the lower
/// search boundary certifies the log-dispersion domain on the entire window.
/// A zero/perfect-fit residual has no finite profiled Gaussian scale and must be
/// refused; replacing it with a tiny constant would change both the objective
/// and its derivatives.
///
/// #2723: the bar used to be the absolute `residual > 0.0`, and on a perfect fit
/// that predicate reads the sign of the last rounding rather than the design.
/// `dp` was then `max(ywy − Σc², 0) + Σc²·u`, a sum of clamped non-negatives, so it
/// could only reach exactly `0.0` when the cancellation `ywy − Σc²` happened to land
/// non-positive AND no penalized direction carries any mass. Measured on four
/// designs whose true residual is EXACTLY zero, that bar refused two and
/// accepted two — the discriminator being whether the debris landed at `+1.8e-15`
/// or at `−3.6e-15`, and whether the basis was irrational or integral. Evidence
/// about one rounding, generalised to the design.
///
/// The verdict a perfect fit must get is REFUSAL, and the accepted side is the
/// wrong one: a profiled Gaussian likelihood genuinely cannot score an
/// exactly-interpolated response — `σ̂² → 0`, `V = ½ν·log(2π·dp/ν) → −∞`, and
/// every smoothing candidate ties at `−∞`. Accepting instead carries a `σ̂²` of
/// pure roundoff (measured at `1.6e-16` and `6.8e-14`) into the dominant term of
/// the score that model selection then ranks by, so the ranking is decided by
/// debris. Abstention is the only defensible outcome, and it is the one the two
/// already-refusing designs get.
///
/// So the bar is re-denominated in the quantity it means to test: refuse unless
/// `dp` exceeds its own arithmetic resolution, [`profile_residual_resolution`]
/// (`γ_m·2·ywy_j`, derived from `eps` and the measured response scale). All four
/// designs then agree on refusal, and the verdict is a property of the design
/// rather than of the last rounding. Note this bar answers RESOLVABILITY of
/// `dp` — not reliability of the score built on it, which is a wider band
/// (`≈ ½ν·eps/τ`) and a separate question.
fn validate_reml_profile_residuals(
    cache: &GaussianRemlEigenCache,
    ywy: ArrayView1<'_, f64>,
    unpenalized_residual: ArrayView1<'_, f64>,
    projected_rhs_squared: ArrayView2<'_, f64>,
    observations: usize,
    rho: f64,
) -> Result<(), EstimationError> {
    for output in 0..ywy.len() {
        // Same `r0 + Σ c²·u` decomposition the evaluator and the enclosure use.
        // Checking the domain through a different form while the search evaluates
        // this one lets a fit be refused for a residual that is strictly positive,
        // or admitted for one that is not.
        let parts =
            dispersion_residual_parts(cache, unpenalized_residual, projected_rhs_squared, output, rho);
        let residual = parts.unpenalized_residual + parts.penalized_residual;
        let resolution = profile_residual_resolution(cache, ywy[output]);
        if !(residual.is_finite() && residual > resolution) {
            return Err(EstimationError::ProfiledResidualUnresolved {
                output,
                rho,
                residual,
                resolution,
                ywy: ywy[output],
                design_columns: cache.penalty_eigenvalues.len(),
                observations,
            });
        }
    }
    Ok(())
}

// ============================================================================
// Grid-free stationary-point certification for the profiled Gaussian-REML
// ρ-objective `V(ρ)` (ρ = ln λ).
// ============================================================================
//
// The previous optimizer sampled `V′` on a fixed 96-point ρ grid and refined
// the sign-change cells. A grid can only see stationary points it happens to
// bracket: two roots inside one 0.625-wide cell (or a root pair narrower than
// the sample spacing) are invisible, so the selected λ̂ was grid-resolution
// limited. This replaces the grid with analytic kernel enclosures plus
// operation-count roundoff padding. A successful return isolates the stationary
// structure to the stated finite-window resolution; an ambiguous cell refuses
// the fit through a typed convergence error.
//
// ---- Analytic structure of V′ (single-sourced with the evaluator) ----------
//
// With λ = e^ρ and t_i = λ·δ_i (δ_i = `cache.penalty_eigenvalues` ≥ 0), the two
// contributions of `gaussian_reml_logdet_term` / `gaussian_reml_dispersion_term`
// give, using dt_i/dρ = t_i,
//
//   V′(ρ) = ½d·( Σ_i t_i/(1+t_i) − rank )                                 (g1)
//         + ½ν·Σ_j [ Σ_i c²_ij · t_i/(1+t_i)² ] / dp_j(ρ)                 (g2)
//
//   dp_j(ρ) = ywy_j − Σ_i c²_ij/(1+t_i)   (residual deviance, strictly > 0,
//                                          strictly increasing in ρ).
//
//   g1: each kernel t/(1+t) ∈ [0,1) is monotone ↑; the sum minus `rank`
//       positive eigenvalues is strictly negative and rises to 0⁻ — g1 is
//       monotone increasing.
//   g2 ≥ 0: numerator kernel t/(1+t)² is a unimodal bump peaking at ¼ when t=1.
//
// V has poles only at λ = −1/δ_i < 0, i.e. outside the real ρ window, so V is
// real-analytic on the derived ρ domain ⇒ V′ has finitely many isolated roots
// there. That finiteness is what makes exhaustive enumeration well-posed.
//
// ---- V″ and its kernel critical points -------------------------------------
//
//   V″(ρ) = ½d·Σ_i t_i/(1+t_i)²
//         + ½ν·Σ_j [ dp″_j/dp_j − (dp′_j/dp_j)² ],
//   dp′_j = Σ_i c²_ij·t_i/(1+t_i)²,   dp″_j = Σ_i c²_ij·t_i(1−t_i)/(1+t_i)³.
//
// The only non-monotone / non-unimodal kernel is k(t) = t(1−t)/(1+t)³ in dp″.
// Differentiating and clearing (1+t)⁴ (documented derivation):
//
//   k′(t) = [ (1−2t)(1+t) − 3(t−t²) ] / (1+t)⁴
//         = ( 1 − 4t + t² ) / (1+t)⁴.
//
// So the interior extrema of k are the roots of the fixed quadratic
//
//        t² − 4t + 1 = 0   ⇒   t = 2 ± √3,
//
// giving the analytic range for k over any t-window by testing the two endpoints
// and whichever of {2−√3, 2+√3} lies strictly inside. Every other kernel is
// monotone (t/(1+t), 1/(1+t)) or unimodal with a known peak (t/(1+t)²), so each
// admits an endpoint-plus-critical-point range.
//
// ---- Interval enclosure of (V′, V″) over [a,b] -----------------------------
//
// log(t_i) ∈ [a+log δ_i, b+log δ_i] (monotone in ρ). Per kernel:
//   t/(1+t)   ↑   → endpoint range.
//   1/(1+t)   ↓   → endpoint range ⇒ dp endpoints bound dp(a),
//                    dp(b) (dp monotone), both > 0.
//   t/(1+t)²  unimodal → endpoint range, max replaced by ¼ iff 1∈[t_lo,t_hi].
//   k(t)      → endpoints + interior roots 2±√3 (above).
// g2 ratio enclosure ½ν·[ Σ num_lo/dp_hi , Σ num_hi/dp_lo ] is conservative
// in the ratio. The accumulated bounds are widened by a gamma_n roundoff budget
// and checked against both endpoint jets before a cell may be pruned.
//
// ---- Branch-and-bound (DFS, fixed stack, no heap in the shared core) --------
//
// For [a,b]: (1) enclose V′; if 0 ∉ enclosure, prune. (2) else enclose V″; if
// 0 ∉ enclosure then V′ is monotone on [a,b] (≤ 1 root) — isolate by the shared
// refinement iff the evaluated V′(a),V′(b) straddle 0. (3) else split at the
// midpoint. Children are pushed right-then-left so the leftmost interval is
// processed first and isolated roots are therefore EMITTED IN ASCENDING ρ with
// no sort and no heap. Recursion is bounded at MAX_DEPTH =
// ⌈log₂((upper−lower)/RHO_BRACKET_RESOLUTION)⌉ over the derived domain, where the resolution is
// the same ρ-bracket width the safeguarded Newton stop uses. Reaching it without
// a monotonicity certificate returns `RemlDidNotConverge`; no best-effort fit is
// minted.

/// ρ-bracket resolution shared by the enumeration recursion depth and the
/// safeguarded-Newton stop: a bracket narrower than `RHO_BRACKET_RESOLUTION·
/// (1+|ρ|)` is treated as converged. ρ = ln λ is O(1)–O(10), so 1e-12 pins λ̂ to
/// ~12 significant figures — the floor below which cost ordering between two ρ
/// candidates is pure rounding noise (the non-smoothness that used to wreck the
/// closed-form REML reverse-mode VJP against finite differences).
const RHO_BRACKET_RESOLUTION: f64 = 1.0e-12;

/// ⌈log₂(range/resolution)⌉ computed at compile time: the smallest depth `d`
/// with `resolution·2^d ≥ range`, i.e. the number of midpoint bisections needed
/// to drive the window down to the ρ-bracket resolution. `const fn` so the DFS
/// stack is a fixed-size array with no heap.
const fn dfs_max_depth(range: f64, resolution: f64) -> usize {
    let mut width = range;
    let mut depth = 0usize;
    while width > resolution {
        width *= 0.5;
        depth += 1;
    }
    depth
}

/// Maximum branch-and-bound recursion depth (= 46 for the ±30 window at 1e-12).

/// A closed real interval `[lo, hi]` used to enclose `V′`/`V″` over a ρ-cell.
#[derive(Clone, Copy)]
struct Interval {
    lo: f64,
    hi: f64,
}

impl Interval {
    fn entire() -> Self {
        Self {
            lo: f64::NEG_INFINITY,
            hi: f64::INFINITY,
        }
    }
}

/// Next representable f64 strictly below `x` (toward −∞): outward rounding for
/// an enclosure lower bound, so the rounded value is provably ≤ the exact one.
fn round_down(x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY {
        return x;
    }
    if x == 0.0 {
        return -f64::from_bits(1);
    }
    let bits = x.to_bits();
    let next = if x > 0.0 { bits - 1 } else { bits + 1 };
    f64::from_bits(next)
}

/// Next representable f64 strictly above `x` (toward +∞): outward rounding for
/// an enclosure upper bound, so the rounded value is provably ≥ the exact one.
fn round_up(x: f64) -> f64 {
    if x.is_nan() || x == f64::INFINITY {
        return x;
    }
    if x == 0.0 {
        return f64::from_bits(1);
    }
    let bits = x.to_bits();
    let next = if x > 0.0 { bits + 1 } else { bits - 1 };
    f64::from_bits(next)
}

fn add_down(lhs: f64, rhs: f64) -> f64 {
    round_down(lhs + rhs)
}

fn add_up(lhs: f64, rhs: f64) -> f64 {
    round_up(lhs + rhs)
}

/// Outward product of a non-negative scalar and a non-negative interval.
/// Invalid signs/order are not a recoverable numerical perturbation: callers
/// must refuse certification rather than silently clamp the interval.
fn nonnegative_product_interval(lhs: f64, rhs: Interval) -> Option<Interval> {
    if !(lhs.is_finite()
        && lhs >= 0.0
        && rhs.lo.is_finite()
        && rhs.hi.is_finite()
        && rhs.lo >= 0.0
        && rhs.hi >= rhs.lo)
    {
        return None;
    }
    Some(Interval {
        lo: round_down(lhs * rhs.lo).max(0.0),
        hi: round_up(lhs * rhs.hi),
    })
}

/// Outward square of a non-negative interval.
fn nonnegative_square_interval(bounds: Interval) -> Option<Interval> {
    if !(bounds.lo.is_finite()
        && bounds.hi.is_finite()
        && bounds.lo >= 0.0
        && bounds.hi >= bounds.lo)
    {
        return None;
    }
    Some(Interval {
        lo: round_down(bounds.lo * bounds.lo).max(0.0),
        hi: round_up(bounds.hi * bounds.hi),
    })
}

/// Enclose accumulated nearest-rounded arithmetic under the standard
/// `gamma_n = n*eps/(1-n*eps)` model, then step both endpoints outward once.
/// `magnitude` is an absolute sum of the contributing terms, so cancellation
/// in the final bound cannot erase its roundoff allowance. Non-finite
/// arithmetic refuses pruning by returning the entire real line.
fn conservative_interval(lo: f64, hi: f64, magnitude: f64, operations: usize) -> Interval {
    if !(lo.is_finite() && hi.is_finite() && magnitude.is_finite() && lo <= hi) {
        return Interval::entire();
    }
    let n_eps = (operations as f64) * f64::EPSILON;
    if n_eps >= 1.0 {
        return Interval::entire();
    }
    let pad = (n_eps / (1.0 - n_eps)) * magnitude.max(lo.abs()).max(hi.abs());
    Interval {
        lo: round_down(lo - pad),
        hi: round_up(hi + pad),
    }
}

/// Analytic per-eigenvalue ranges of the `V′`/`V″` kernels over a monotone
/// log-`t` window. See the module derivation above:
/// `u=t/(1+t)` ↑, `w=t/(1+t)²` unimodal (peak ¼ at t=1),
/// `k=t(1−t)/(1+t)³` with interior extrema at t = 2 ± √3.
///
/// `v=1/(1+t)` is deliberately absent: the residual deviance is enclosed through
/// `dp = r0 + Σ c²·u`, never through the cancelling `dp = ywy − Σ c²·v`, so no
/// consumer needs the `v` range and carrying it would invite the cancelling form
/// back in.
#[derive(Clone, Copy)]
struct KernelRange {
    u_lo: f64,
    u_hi: f64,
    w_lo: f64,
    w_hi: f64,
    k_lo: f64,
    k_hi: f64,
}

fn kernel_ranges(log_t_lo: f64, log_t_hi: f64) -> KernelRange {
    let kernels = |log_t: f64| modal_kernels(log_t, 1.0);
    let left = kernels(log_t_lo);
    let right = kernels(log_t_hi);

    // t/(1+t) increasing; 1/(1+t) decreasing. Evaluating in log-t space
    // retains the finite limiting values when exp(log_t) is not representable.
    let u_lo = left.u;
    let u_hi = right.u;

    // t/(1+t)² unimodal, single interior peak ¼ at t=1.
    let w_a = left.w;
    let w_b = right.w;
    let w_lo = w_a.min(w_b);
    let w_hi = if log_t_lo <= 0.0 && 0.0 <= log_t_hi {
        0.25
    } else {
        w_a.max(w_b)
    };

    // k(t)=t(1−t)/(1+t)³: interior extrema are the roots t = 2 ± √3 of the fixed
    // quadratic t²−4t+1 (derived in the module comment).
    let sqrt3 = 3.0_f64.sqrt();
    let cp_lo = (2.0 - sqrt3).ln();
    let cp_hi = (2.0 + sqrt3).ln();
    let mut k_lo = left.k.min(right.k);
    let mut k_hi = left.k.max(right.k);
    if log_t_lo < cp_lo && cp_lo < log_t_hi {
        let kc = kernels(cp_lo).k;
        k_lo = k_lo.min(kc);
        k_hi = k_hi.max(kc);
    }
    if log_t_lo < cp_hi && cp_hi < log_t_hi {
        let kc = kernels(cp_hi).k;
        k_lo = k_lo.min(kc);
        k_hi = k_hi.max(kc);
    }

    KernelRange {
        u_lo: round_down(u_lo).max(0.0),
        u_hi: round_up(u_hi),
        w_lo: round_down(w_lo).max(0.0),
        w_hi: round_up(w_hi),
        k_lo: round_down(k_lo),
        k_hi: round_up(k_hi),
    }
}

/// Outward-rounded interval enclosure of `(V′([a,b]), V″([a,b]))` for the DFS.
/// Both intervals are conservative bounds for the analytic profiled derivative
/// range over the ρ-cell. Kernel extrema are included explicitly and the final
/// accumulated arithmetic is padded by an operation-count roundoff bound. A
/// non-finite or non-positive residual bound returns the entire line, which
/// prevents pruning and therefore ends in a typed unresolved-search refusal if
/// tighter children cannot certify the cell.
fn reml_deriv_enclosure(
    cache: &GaussianRemlEigenCache,
    unpenalized_residual: ArrayView1<'_, f64>,
    projected_rhs_squared: ArrayView2<'_, f64>,
    n_effective: usize,
    n_outputs: usize,
    a: f64,
    b: f64,
) -> (Interval, Interval) {
    reml_deriv_enclosure_profile(
        cache,
        unpenalized_residual,
        projected_rhs_squared,
        n_outputs,
        n_effective as f64 - cache.nullity as f64,
        a,
        b,
    )
}

/// Derivative enclosure for an arbitrary response-dispersion profile.
/// `logdet_output_count` prices the independent coefficient columns, while
/// `dispersion_dof` is the degrees of freedom of each pooled deviance column in
/// `unpenalized_residual` / `projected_rhs_squared`.  The ordinary multi-response
/// objective uses `d` separate columns each with `n-q` degrees of freedom;
/// shared-dispersion REML supplies one pooled column with `d(n-q)` degrees of freedom.
fn reml_deriv_enclosure_profile(
    cache: &GaussianRemlEigenCache,
    unpenalized_residual: ArrayView1<'_, f64>,
    projected_rhs_squared: ArrayView2<'_, f64>,
    logdet_output_count: usize,
    dispersion_dof: f64,
    a: f64,
    b: f64,
) -> (Interval, Interval) {
    let d = logdet_output_count as f64;
    let spectrum = PenaltyRangeSpectrum::of(cache);
    let rank = cache.penalty_rank as f64;
    let half_d = 0.5 * d;
    let half_nu = 0.5 * dispersion_dof;
    // g1 = ½d(Σ t/(1+t) − rank) and the logdet part of V″ = ½d·Σ t/(1+t)²,
    // both summing only over the strictly positive penalty eigenvalues.
    let mut sum_u_lo = 0.0;
    let mut sum_u_hi = 0.0;
    let mut sum_w_lo = 0.0;
    let mut sum_w_hi = 0.0;
    // The enclosure must bound the expression the evaluator computes, so it
    // classifies through the same predicate `gaussian_reml_logdet_term` uses and
    // the population of this sum is again exactly `rank` (#2740).
    for delta in spectrum.iter() {
        if delta > 0.0 {
            let log_delta = delta.ln();
            let kr = kernel_ranges(a + log_delta, b + log_delta);
            sum_u_lo = add_down(sum_u_lo, kr.u_lo);
            sum_u_hi = add_up(sum_u_hi, kr.u_hi);
            sum_w_lo = add_down(sum_w_lo, kr.w_lo);
            sum_w_hi = add_up(sum_w_hi, kr.w_hi);
        }
    }
    let g1_lo = round_down(half_d * round_down(sum_u_lo - rank));
    let g1_hi = round_up(half_d * round_up(sum_u_hi - rank));

    // Dispersion contributions to V′ (g2) and V″, folded per output so no
    // per-output heap buffer is needed (the shared core is Vec-free).
    let mut g2_lo = 0.0;
    let mut g2_hi = 0.0;
    let mut vpp_disp_lo = 0.0;
    let mut vpp_disp_hi = 0.0;
    for j in 0..unpenalized_residual.len() {
        let mut num_lo = 0.0; // Σ c² · w   (= dp′, ≥ 0)
        let mut num_hi = 0.0;
        let mut su_lo = 0.0; // Σ c² · u   (the ρ-dependent part of dp, ≥ 0)
        let mut su_hi = 0.0;
        let mut dph_lo = 0.0; // Σ c² · k   (= dp″, sign-indefinite)
        let mut dph_hi = 0.0;
        for eig in 0..spectrum.len() {
            let delta = spectrum.get(eig);
            let c2 = projected_rhs_squared[[eig, j]];
            let log_delta = if delta == 0.0 {
                f64::NEG_INFINITY
            } else {
                delta.ln()
            };
            let kr = kernel_ranges(a + log_delta, b + log_delta);
            let Some(w_product) = nonnegative_product_interval(
                c2,
                Interval {
                    lo: kr.w_lo,
                    hi: kr.w_hi,
                },
            ) else {
                return (Interval::entire(), Interval::entire());
            };
            let Some(u_product) = nonnegative_product_interval(
                c2,
                Interval {
                    lo: kr.u_lo,
                    hi: kr.u_hi,
                },
            ) else {
                return (Interval::entire(), Interval::entire());
            };
            num_lo = add_down(num_lo, w_product.lo);
            num_hi = add_up(num_hi, w_product.hi);
            su_lo = add_down(su_lo, u_product.lo);
            su_hi = add_up(su_hi, u_product.hi);
            dph_lo = add_down(dph_lo, round_down(c2 * kr.k_lo));
            dph_hi = add_up(dph_hi, round_up(c2 * kr.k_hi));
        }
        // dp is monotone increasing, and it is enclosed through the SAME
        // `r0 + Σ c²·u` decomposition the evaluator uses (see
        // `dispersion_residual_parts`). Bounding the cancelling form
        // `ywy − Σ c²·v` instead put the whole quantity below the cancellation
        // floor on a saturated design: the outward-rounded `Σ c²·v` reaches
        // `ywy` near the small-λ end even though the true `dp` is positive
        // there, the bound goes non-positive, and the enclosure collapses to the
        // entire line — a cell that can be neither pruned nor certified monotone
        // and therefore must split. In the summed form the ρ-dependent part is a
        // sum of non-negatives, and `r0` is ρ-independent and therefore identical
        // in every cell.
        // `r0` is a KNOWN CONSTANT here, not an unknown to be bracketed.
        //
        // #2694/#2703. Bracketing it as `[max(ywy − c2_hi, 0), ywy − c2_lo]`
        // treated the cancellation's lost digits as uncertainty in the quantity
        // being enclosed. On a design that reproduces its response the bracket
        // becomes `[0, ~eps·ywy]`, `dp_lo` collapses onto `Σc²·u` — the ratio
        // NUMERATOR's own scale — and `num_hi/dp_lo` reads `1.0` whatever the
        // data, putting `V′`'s upper bound at `g1 + half_nu`. Measured: a
        // ZERO-WIDTH enclosure of a `V′` of `−1.0` came back `[−1.0, +4.5]`,
        // width `5.5 = half_nu` exactly, at three separate ρ.
        //
        // The width equalling a STRUCTURAL CONSTANT regardless of design is the
        // tell: the residual term contributed nothing to the bound. And it could
        // not be bisected away — the file's own comment says why, offered as
        // reassurance: `r0` "is ρ-independent and therefore identical in every
        // cell". A quantity identical in every cell is a CONSTANT, and a
        // constant belongs in an enclosure as a point.
        //
        // The search certifies the stationary structure of the objective AS
        // EVALUATED: the DFS audits every cell against the computed endpoint
        // jets (`interval_contains(dv, ea.grad)`), `refine_stationary_rho_core`
        // brackets sign changes of the computed gradient, and the returned ρ̂
        // builds the computed fit. So the enclosure owes a bound on the
        // evaluator's `V′`, and for that `r0` is the single value
        // `dispersion_residual_parts` reads: the caller's own array entry. Forming it
        // any other way is precisely the objective↔enclosure desync this file exists
        // to prevent.
        //
        // Roundoff is still priced: `conservative_interval` at the end of this
        // function pads the accumulated bounds by the operation-count budget.
        let r0 = unpenalized_residual[j];
        let dp_lo = add_down(r0, su_lo);
        let dp_hi = add_up(r0, su_hi);
        if !(dp_lo.is_finite() && dp_hi.is_finite() && dp_lo > 0.0 && dp_hi >= dp_lo) {
            return (Interval::entire(), Interval::entire());
        }

        // g2_j = num_j / dp_j  (num ≥ 0, dp > 0).
        let ratio_lo = round_down(num_lo / dp_hi).max(0.0);
        let ratio_hi = round_up(num_hi / dp_lo);
        g2_lo = add_down(g2_lo, ratio_lo);
        g2_hi = add_up(g2_hi, ratio_hi);

        // dp″/dp with dp″ sign-indefinite: exact four-corner range over the
        // strictly positive denominator interval.
        let quotients = [
            dph_lo / dp_lo,
            dph_lo / dp_hi,
            dph_hi / dp_lo,
            dph_hi / dp_hi,
        ];
        let adp_lo = round_down(quotients.iter().copied().fold(f64::INFINITY, f64::min));
        let adp_hi = round_up(quotients.iter().copied().fold(f64::NEG_INFINITY, f64::max));

        // (dp′/dp)² with dp′ ≥ 0, dp > 0.
        let bl = round_down(num_lo / dp_hi).max(0.0);
        let bh = round_up(num_hi / dp_lo);
        let Some(squared_ratio) = nonnegative_square_interval(Interval { lo: bl, hi: bh }) else {
            return (Interval::entire(), Interval::entire());
        };

        // term_j = dp″/dp − (dp′/dp)².
        vpp_disp_lo = add_down(vpp_disp_lo, round_down(adp_lo - squared_ratio.hi));
        vpp_disp_hi = add_up(vpp_disp_hi, round_up(adp_hi - squared_ratio.lo));
    }

    let vp_lo = add_down(g1_lo, round_down(half_nu * g2_lo));
    let vp_hi = add_up(g1_hi, round_up(half_nu * g2_hi));
    let vpp_lo = add_down(
        round_down(half_d * sum_w_lo),
        round_down(half_nu * vpp_disp_lo),
    );
    let vpp_hi = add_up(round_up(half_d * sum_w_hi), round_up(half_nu * vpp_disp_hi));

    let operations = 64usize.saturating_add(
        32usize.saturating_mul(
            cache
                .penalty_eigenvalues
                .len()
                .saturating_mul(unpenalized_residual.len().max(1)),
        ),
    );
    let vp_magnitude = g1_lo.abs() + g1_hi.abs() + half_nu.abs() * (g2_lo.abs() + g2_hi.abs());
    let vpp_magnitude = half_d.abs() * (sum_w_lo.abs() + sum_w_hi.abs())
        + half_nu.abs() * (vpp_disp_lo.abs() + vpp_disp_hi.abs());
    (
        conservative_interval(vp_lo, vp_hi, vp_magnitude, operations),
        conservative_interval(vpp_lo, vpp_hi, vpp_magnitude, operations),
    )
}

#[derive(Clone, Copy, Debug)]
struct StationaryRoot {
    rho: f64,
    bracket: [f64; 2],
}

#[derive(Clone, Copy, Debug)]
struct ProfileSelection {
    rho: f64,
}

#[derive(Clone, Copy)]
struct ProfileSearchControls {
    lower: f64,
    upper: f64,
    resolution: f64,
    max_depth: usize,
}

impl ProfileSearchControls {
    /// The production controls on a derived ρ domain (#2812): the bisection
    /// depth follows the domain's width at the bracket resolution.
    fn for_domain(lower: f64, upper: f64) -> Self {
        Self {
            lower,
            upper,
            resolution: RHO_BRACKET_RESOLUTION,
            max_depth: dfs_max_depth(upper - lower, RHO_BRACKET_RESOLUTION),
        }
    }
}

fn profile_search_refusal(
    eval: &impl Fn(f64) -> ObjectiveEval,
    checkpoint: f64,
    reason: String,
) -> EstimationError {
    let e = eval(checkpoint);
    EstimationError::RemlDidNotConverge {
        context: "closed-form Gaussian profiled REML stationary search".to_string(),
        reason,
        iterations: 0,
        final_value: e.cost,
        projected_grad_norm: e.grad.is_finite().then_some(e.grad.abs()),
        // This route makes NO stationarity comparison, so it reports no
        // bound (#2458/#2530).
        //
        // It used to report `GRAD_TOL·(1 + |V|)`, and I labelled that a
        // gradient band of its own. Measuring instead of reading settles it:
        // `GRAD_TOL` occurs exactly twice in this file — its definition and
        // that message — so nothing ever compared against it. The acceptance
        // criterion here is `width <= resolution * scale`, a BRACKET-WIDTH test
        // in rho, and every refusal above is a bracket, enclosure or
        // representability failure rather than a residual weighed against a
        // band. Naming that number a rung made a false sentence more
        // confident, which is the defect this pair of issues exists to remove.
        stationarity_standard: StationarityStandard::NoComparison,
        rho_checkpoint: vec![checkpoint],
    }
}

/// Isolate one unique derivative root to a geometric rho bracket. Newton is
/// accepted only in the central half of the maintained sign bracket, so every
/// iteration contracts it by at least one quarter. There is no iteration cap:
/// termination follows from geometric contraction, and loss of a representable
/// interior point is a typed refusal rather than a best-effort root.
fn refine_stationary_rho_core(
    eval: &impl Fn(f64) -> ObjectiveEval,
    mut lo: f64,
    mut hi: f64,
    resolution: f64,
    mut hint: Option<f64>,
) -> Result<StationaryRoot, EstimationError> {
    let mut left = eval(lo);
    let mut right = eval(hi);
    if left.grad == 0.0 {
        return Ok(StationaryRoot {
            rho: lo,
            bracket: [lo, lo],
        });
    }
    if right.grad == 0.0 {
        return Ok(StationaryRoot {
            rho: hi,
            bracket: [hi, hi],
        });
    }
    if left.grad.is_sign_positive() == right.grad.is_sign_positive() {
        return Err(profile_search_refusal(
            eval,
            0.5 * (lo + hi),
            format!("stationary refinement received a non-bracketing cell [{lo}, {hi}]"),
        ));
    }

    loop {
        let width = hi - lo;
        let scale = 1.0 + lo.abs().max(hi.abs());
        if width <= resolution * scale {
            let midpoint = lo + 0.5 * width;
            let middle = if midpoint > lo && midpoint < hi {
                Some((midpoint, eval(midpoint)))
            } else {
                None
            };
            let mut representative = (lo, left);
            if right.grad.abs() < representative.1.grad.abs() {
                representative = (hi, right);
            }
            if let Some(candidate) = middle
                && candidate.1.grad.abs() < representative.1.grad.abs()
            {
                representative = candidate;
            }
            return Ok(StationaryRoot {
                rho: representative.0,
                bracket: [lo, hi],
            });
        }

        let midpoint = lo + 0.5 * width;
        if !(midpoint > lo && midpoint < hi) {
            return Err(profile_search_refusal(
                eval,
                midpoint,
                format!(
                    "stationary root on [{lo}, {hi}] reached floating-point spacing before rho resolution {resolution}"
                ),
            ));
        }
        let guard = 0.25 * width;
        let base = if left.grad.abs() <= right.grad.abs() {
            (lo, left)
        } else {
            (hi, right)
        };
        let newton = if base.1.hess != 0.0 {
            base.0 - base.1.grad / base.1.hess
        } else {
            f64::NAN
        };
        let candidate = hint
            .take()
            .filter(|&rho| rho >= lo + guard && rho <= hi - guard)
            .or_else(|| {
                (newton.is_finite() && newton >= lo + guard && newton <= hi - guard)
                    .then_some(newton)
            })
            .unwrap_or(midpoint);
        if !(candidate > lo && candidate < hi) {
            return Err(profile_search_refusal(
                eval,
                midpoint,
                format!(
                    "stationary refinement could not represent an interior point on [{lo}, {hi}]"
                ),
            ));
        }
        let current = eval(candidate);
        if current.grad == 0.0 {
            return Ok(StationaryRoot {
                rho: candidate,
                bracket: [candidate, candidate],
            });
        }
        if current.grad.is_sign_positive() == left.grad.is_sign_positive() {
            lo = candidate;
            left = current;
        } else {
            hi = candidate;
            right = current;
        }
    }
}

/// Intersection of two sound enclosures of the same quantity.
///
/// Both arguments contain the true range, so the intersection does too. A
/// non-finite endpoint on one side simply lets the other side govern.
fn intersect_intervals(left: Interval, right: Interval) -> Interval {
    let lo = if right.lo.is_nan() {
        left.lo
    } else {
        left.lo.max(right.lo)
    };
    let hi = if right.hi.is_nan() {
        left.hi
    } else {
        left.hi.min(right.hi)
    };
    if lo > hi { left } else { Interval { lo, hi } }
}

/// Mean-value enclosure of `V′` over a cell of width `h`, from the EXACT
/// endpoint derivatives and a sound enclosure of `V″`.
///
/// For any `ρ ∈ [a, b]`, `V′(ρ) = V′(a) + V″(ξ)·(ρ − a)` for some `ξ` in the
/// cell, and `ρ − a ∈ [0, h]`, so
/// `V′(ρ) ∈ [V′(a) + min(0, curvature.lo·h), V′(a) + max(0, curvature.hi·h)]`.
/// The same holds anchored at `b` with `ρ − b ∈ [−h, 0]`. Taking the tighter of
/// the two anchors costs nothing and both are rounded outward.
///
/// Its width is `(curvature.hi − curvature.lo)·h`, which vanishes with the cell.
/// That is the property the direct ratio enclosure lacks (gam#2585).
fn mean_value_derivative_enclosure(
    at_a: Interval,
    at_b: Interval,
    curvature: Interval,
    h: f64,
) -> Interval {
    if !(h.is_finite()
        && h >= 0.0
        && curvature.lo.is_finite()
        && curvature.hi.is_finite()
        && at_a.lo.is_finite()
        && at_a.hi.is_finite()
        && at_b.lo.is_finite()
        && at_b.hi.is_finite())
    {
        return Interval::entire();
    }
    let down = round_down(curvature.lo * h).min(0.0);
    let up = round_up(curvature.hi * h).max(0.0);
    let from_a = Interval {
        lo: round_down(at_a.lo + down),
        hi: round_up(at_a.hi + up),
    };
    let from_b = Interval {
        lo: round_down(at_b.lo - up),
        hi: round_up(at_b.hi - down),
    };
    intersect_intervals(from_a, from_b)
}

/// Widen an enclosure until it also covers the evaluator's own endpoint values.
///
/// A superset of a sound enclosure is still sound, and the DFS audits every cell
/// by requiring the computed endpoint jets to lie inside the derivative
/// enclosure. Tightening can only make that audit harder to satisfy, so the
/// tightened interval is extended to cover them: the pruning decision then needs
/// the true range AND both computed endpoints to share a sign, which is strictly
/// more conservative than either alone.
fn widen_to_include(interval: Interval, first: f64, second: f64) -> Interval {
    let mut out = interval;
    for value in [first, second] {
        if value.is_finite() {
            out.lo = out.lo.min(value);
            out.hi = out.hi.max(value);
        }
    }
    out
}

fn interval_contains(interval: Interval, value: f64) -> bool {
    value.is_finite() && interval.lo <= value && value <= interval.hi
}

/// Certify the stationary structure of the actual profiled objective on the
/// finite rho window, then compare one representative of every isolated root
/// with both boundaries. `init_rho` is only a refinement hint; an arbitrary
/// nonstationary seed is never eligible to become the estimator.
fn enumerate_and_select_rho_with_controls(
    eval: impl Fn(f64) -> ObjectiveEval,
    enclose: impl Fn(f64, f64) -> (Interval, Interval),
    init_rho: Option<f64>,
    controls: ProfileSearchControls,
    mut visit: Option<&mut dyn FnMut(StationaryRoot, &ObjectiveEval)>,
) -> Result<ProfileSelection, EstimationError> {
    let cap = controls.max_depth + 4;
    let lower_eval = eval(controls.lower);
    let upper_eval = eval(controls.upper);
    // Every cell carries the objective jets of BOTH its endpoints. A bisection
    // shares three of its four child endpoints with the parent — (a, mid) and
    // (mid, b) reuse `a`, `b` and the ONE newly evaluated midpoint — so the DFS
    // evaluates each ρ point exactly once instead of re-evaluating both
    // endpoints of every popped cell. Each evaluation is an O(p) sweep over the
    // penalty spectrum, and on the saturated p ≈ n designs where this search
    // subdivides hardest that redundancy was two thirds of the evaluation work.
    // `eval` is a deterministic function of ρ over borrowed data, so the reused
    // jets are bit-identical to the recomputed ones (#2585).
    // Each endpoint also carries a POINT enclosure of `V′` there — `enclose(x, x)`
    // — which has no cell-width looseness at all, only the roundoff budget. It is
    // the anchor of the mean-value tightening below, and is cached on the stack
    // for the same reason the jets are: a bisection introduces exactly one new ρ.
    let lower_point = enclose(controls.lower, controls.lower).0;
    let upper_point = enclose(controls.upper, controls.upper).0;
    let mut stack = vec![
        (
            controls.lower,
            lower_eval,
            lower_point,
            controls.upper,
            upper_eval,
            upper_point,
            0usize,
        );
        cap
    ];
    let mut top = 1usize;

    let (mut best_rho, mut best_eval) = if upper_eval.cost < lower_eval.cost {
        (controls.upper, upper_eval)
    } else {
        (controls.lower, lower_eval)
    };
    let mut last_root: Option<StationaryRoot> = None;
    // Search-effort tally. The branch-and-bound's cost is its CELL COUNT, which
    // is a property of the data (how tight the outward enclosure is on this
    // spectrum), not of `p` alone — so it has to be measured rather than
    // predicted. Reported once per search at `info` (#2585).
    let mut cells_visited = 0usize;
    let mut evaluations = 2usize;
    let mut deepest = 0usize;
    let mut unbounded_enclosures = 0usize;

    while top > 0 {
        top -= 1;
        let (a, ea, pa, b, eb, pb, depth) = stack[top];
        cells_visited += 1;
        deepest = deepest.max(depth);
        let (direct_dv, dvv) = enclose(a, b);
        // Mean-value tightening of the FIRST-derivative enclosure.
        //
        // The direct enclosure bounds `V′ = g1 + ½ν·(dp′/dp)` by bounding the
        // ratio's numerator and denominator independently. Each is tight to the
        // cell width `h`, but their ratio then inherits `≈ 2h` of RELATIVE
        // slack, and `½ν` multiplies it: the enclosure's width floors at `≈ ν·h`
        // no matter how accurate the pieces are. Where `V′` itself is far
        // smaller than `ν·h` — the whole small-λ stretch of a saturated design,
        // whose `V′` decays like `e^ρ` — no cell can be pruned until
        // `h ≲ |V′|/ν`, so the search bisects a wide band of ρ down to `~1e−6`
        // and visits `∫ν/|V′| dρ ≈ 10⁷–10⁸` cells (gam#2585: measured 10⁶ cells
        // per 164 s, all at depth 25, marching left to right across the window).
        //
        // But `V′` is differentiable on the cell with `V″` inside `dvv`, and
        // both exact endpoint jets are already in hand, so the mean value
        // theorem gives a second sound enclosure whose width is
        // `(dvv.hi − dvv.lo)·h` — proportional to the CURVATURE spread rather
        // than to `ν`, and therefore vanishing with the cell. Intersecting two
        // sound enclosures is sound, and both endpoint jets lie in the
        // intersection by construction, so the containment audit below is
        // unaffected. Nothing new is computed: `ea`, `eb` and `dvv` are already
        // on hand at this point.
        let dv = widen_to_include(
            intersect_intervals(
                direct_dv,
                mean_value_derivative_enclosure(pa, pb, dvv, b - a),
            ),
            ea.grad,
            eb.grad,
        );
        if !(dv.lo.is_finite() && dv.hi.is_finite()) {
            unbounded_enclosures += 1;
        }
        if !(interval_contains(dv, ea.grad)
            && interval_contains(dv, eb.grad)
            && interval_contains(dvv, ea.hess)
            && interval_contains(dvv, eb.hess))
        {
            return Err(profile_search_refusal(
                &eval,
                0.5 * (a + b),
                format!(
                    "analytic derivative enclosure [{}, {}] / curvature enclosure [{}, {}] missed an endpoint jet on [{a}, {b}]",
                    dv.lo, dv.hi, dvv.lo, dvv.hi
                ),
            ));
        }
        if dv.lo > 0.0 || dv.hi < 0.0 {
            continue;
        }

        let monotone = dvv.lo > 0.0 || dvv.hi < 0.0;
        let at_floor = depth >= controls.max_depth
            || (b - a) <= controls.resolution * (1.0 + a.abs().max(b.abs()));
        if !monotone && at_floor {
            return Err(profile_search_refusal(
                &eval,
                0.5 * (a + b),
                format!(
                    "stationary structure remained non-monotone on [{a}, {b}] at rho resolution {} \
                     after {cells_visited} branch-and-bound cells ({evaluations} objective \
                     evaluations, deepest bisection {deepest}, {unbounded_enclosures} cells whose \
                     derivative enclosure was unbounded)",
                    controls.resolution
                ),
            ));
        }

        if monotone {
            let crosses = (ea.grad <= 0.0 && eb.grad >= 0.0) || (ea.grad >= 0.0 && eb.grad <= 0.0);
            if crosses {
                let hint = init_rho.filter(|rho| rho.is_finite() && *rho >= a && *rho <= b);
                let root = refine_stationary_rho_core(&eval, a, b, controls.resolution, hint)?;
                let duplicate = last_root.is_some_and(|previous| {
                    root.rho.to_bits() == previous.rho.to_bits()
                        || (root.bracket[0] <= previous.bracket[1]
                            && previous.bracket[0] <= root.bracket[1])
                });
                if !duplicate {
                    let e = eval(root.rho);
                    if e.cost < best_eval.cost {
                        best_rho = root.rho;
                        best_eval = e;
                    }
                    if let Some(observer) = visit.as_deref_mut() {
                        observer(root, &e);
                    }
                    last_root = Some(root);
                }
            }
            continue;
        }

        let mid = a + 0.5 * (b - a);
        if !(mid > a && mid < b) || top + 2 > cap {
            return Err(profile_search_refusal(
                &eval,
                mid,
                format!("stationary subdivision could not continue on [{a}, {b}]"),
            ));
        }
        let emid = eval(mid);
        let pmid = enclose(mid, mid).0;
        evaluations += 1;
        stack[top] = (mid, emid, pmid, b, eb, pb, depth + 1);
        top += 1;
        stack[top] = (a, ea, pa, mid, emid, pmid, depth + 1);
        top += 1;
    }
    log::debug!(
        "[REML-BNB] certified 1-D rho search over [{}, {}]: {cells_visited} cells, \
         {evaluations} objective evaluations, deepest bisection {deepest}/{}, \
         {unbounded_enclosures} unbounded enclosures",
        controls.lower,
        controls.upper,
        controls.max_depth,
    );

    if !(best_eval.cost.is_finite() && best_eval.grad.is_finite()) {
        return Err(EstimationError::InvalidInput(
            "Gaussian REML profiled search produced no finite candidate".to_string(),
        ));
    }
    Ok(ProfileSelection { rho: best_rho })
}

fn enumerate_and_select_rho(
    eval: impl Fn(f64) -> ObjectiveEval,
    enclose: impl Fn(f64, f64) -> (Interval, Interval),
    init_rho: Option<f64>,
    domain: (f64, f64),
    visit: Option<&mut dyn FnMut(StationaryRoot, &ObjectiveEval)>,
) -> Result<ProfileSelection, EstimationError> {
    enumerate_and_select_rho_with_controls(
        eval,
        enclose,
        init_rho,
        ProfileSearchControls::for_domain(domain.0, domain.1),
        visit,
    )
}

/// Where a profile of dispersions with `nu` degrees of freedom each is searched: the
/// [resolvability domain](GaussianRemlEigenCache::resolvability_rho_domain), and further down for a
/// response whose penalized coefficients are far from zero beside its noise
/// ([`lower_past_energy`](crate::estimate::rho_domain::lower_past_energy)). Its variance would hold
/// the energy of the penalty otherwise. Residuals that are not resolved at the domain's lower edge
/// refuse the fit, and further down they leave the edge where it is.
fn profile_rho_domain(
    cache: &GaussianRemlEigenCache,
    ywy: ArrayView1<'_, f64>,
    unpenalized_residual: ArrayView1<'_, f64>,
    projected_rhs_squared: ArrayView2<'_, f64>,
    observations: usize,
    nu: f64,
) -> Result<(f64, f64), EstimationError> {
    let (lower, upper) = cache.resolvability_rho_domain();
    let resolved = |rho: f64| {
        validate_reml_profile_residuals(
            cache,
            ywy,
            unpenalized_residual,
            projected_rhs_squared,
            observations,
            rho,
        )
    };
    resolved(lower)?;
    let spectrum = PenaltyRangeSpectrum::of(cache);
    let mut edge = lower;
    for (squares, &left) in projected_rhs_squared.columns().into_iter().zip(&unpenalized_residual) {
        let energy = spectrum.iter().zip(squares).map(|(delta, square)| delta * square).sum::<f64>();
        edge = edge.min(crate::estimate::rho_domain::lower_past_energy(lower, left / nu, energy));
    }
    Ok((if resolved(edge).is_ok() { edge } else { lower }, upper))
}

/// Select ρ̂ = ln λ̂ by grid-free stationary-point enumeration (allocating path), and the domain it
/// is selected on.
fn optimize_rho(
    prepared: &GaussianRemlPrepared,
    init_rho: Option<f64>,
) -> Result<(f64, (f64, f64)), EstimationError> {
    let domain = profile_rho_domain(
        &prepared.cache,
        prepared.ywy.view(),
        prepared.unpenalized_residual.view(),
        prepared.projected_rhs_squared.view(),
        prepared.n_effective,
        prepared.nu(),
    )?;
    if prepared.cache.penalty_rank == 0 {
        return Ok((init_rho.unwrap_or(0.0).clamp(domain.0, domain.1), domain));
    }
    let eval = |rho: f64| prepared.evaluate(rho);
    let enclose = |a: f64, b: f64| {
        reml_deriv_enclosure(
            &prepared.cache,
            prepared.unpenalized_residual.view(),
            prepared.projected_rhs_squared.view(),
            prepared.n_effective,
            prepared.n_outputs,
            a,
            b,
        )
    };
    Ok((enumerate_and_select_rho(eval, enclose, init_rho, domain, None)?.rho, domain))
}

fn evaluate_reml_parts(
    cache: &GaussianRemlEigenCache,
    ywy: ArrayView1<'_, f64>,
    unpenalized_residual: ArrayView1<'_, f64>,
    projected_rhs_squared: ArrayView2<'_, f64>,
    n_effective: usize,
    n_outputs: usize,
    rho: f64,
) -> ObjectiveEval {
    evaluate_reml_profile(
        cache,
        ywy,
        unpenalized_residual,
        projected_rhs_squared,
        n_outputs,
        n_effective as f64 - cache.nullity as f64,
        rho,
    )
}

/// Evaluate the REML objective under either separate or pooled response
/// dispersions.  See [`reml_deriv_enclosure_profile`] for the two independent
/// dimensions of the profile contract.
fn evaluate_reml_profile(
    cache: &GaussianRemlEigenCache,
    ywy: ArrayView1<'_, f64>,
    unpenalized_residual: ArrayView1<'_, f64>,
    projected_rhs_squared: ArrayView2<'_, f64>,
    logdet_output_count: usize,
    dispersion_dof: f64,
    rho: f64,
) -> ObjectiveEval {
    let d = logdet_output_count as f64;

    // Each term's value and its ρ-derivatives come back from ONE function so
    // they cannot be edited independently; `+=` folds the triple in lock-step.
    let (logdet_term, edf) = gaussian_reml_logdet_term(cache, rho, d);
    let mut eval = ObjectiveEval {
        cost: 0.0,
        grad: 0.0,
        hess: 0.0,
        edf,
        cost_roundoff: 0.0,
        hess_roundoff: 0.0,
    };
    eval += logdet_term;
    for output in 0..ywy.len() {
        eval += gaussian_reml_dispersion_term(
            cache,
            ywy,
            unpenalized_residual,
            projected_rhs_squared,
            output,
            dispersion_dof,
            rho,
        );
    }
    eval
}

fn invert_lower_triangular(lower: &Array2<f64>) -> Result<Array2<f64>, EstimationError> {
    let n = lower.nrows();
    if lower.ncols() != n {
        crate::bail_invalid_estim!("lower-triangular solve requires a square matrix");
    }
    let eye = Array2::eye(n);
    solve_lower_triangular_matrix(lower, &eye)
}

fn solve_lower_triangular_matrix(
    lower: &Array2<f64>,
    rhs: &Array2<f64>,
) -> Result<Array2<f64>, EstimationError> {
    let n = lower.nrows();
    if lower.ncols() != n || rhs.nrows() != n {
        crate::bail_invalid_estim!("lower-triangular solve dimension mismatch");
    }
    if let Some(out) = gam_gpu::try_solve_lower_triangular_matrix(lower.view(), rhs.view()) {
        return Ok(out);
    }
    let mut out = Array2::<f64>::zeros(rhs.dim());
    for col in 0..rhs.ncols() {
        for i in 0..n {
            let mut value = rhs[[i, col]];
            for k in 0..i {
                value -= lower[[i, k]] * out[[k, col]];
            }
            let diag = lower[[i, i]];
            if !(diag.is_finite() && diag.abs() > 0.0) {
                return Err(EstimationError::SingularFactorPivot {
                    context: "lower-triangular solve",
                    index: i,
                    pivot: diag,
                });
            }
            out[[i, col]] = value / diag;
        }
    }
    Ok(out)
}

fn solve_upper_triangular_matrix(
    upper: &Array2<f64>,
    rhs: &Array2<f64>,
) -> Result<Array2<f64>, EstimationError> {
    let n = upper.nrows();
    if upper.ncols() != n || rhs.nrows() != n {
        crate::bail_invalid_estim!("upper-triangular solve dimension mismatch");
    }
    if let Some(out) = gam_gpu::try_solve_upper_triangular_matrix(upper.view(), rhs.view()) {
        return Ok(out);
    }
    let mut out = Array2::<f64>::zeros(rhs.dim());
    for col in 0..rhs.ncols() {
        for i_rev in 0..n {
            let i = n - 1 - i_rev;
            let mut value = rhs[[i, col]];
            for k in (i + 1)..n {
                value -= upper[[i, k]] * out[[k, col]];
            }
            let diag = upper[[i, i]];
            if !(diag.is_finite() && diag.abs() > 0.0) {
                return Err(EstimationError::SingularFactorPivot {
                    context: "upper-triangular solve",
                    index: i,
                    pivot: diag,
                });
            }
            out[[i, col]] = value / diag;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn eigen_cache_refuses_the_design_with_a_negated_column() {
        // Negating column j of X maps XᵀWX to D·XᵀWX·D bit-exactly (D = diag
        // with -1 at j): every off-diagonal entry of row and column j flips its
        // sign bit, an even count. The fit reads coefficients through the
        // cache's basis, so a cache built for X must be refused for X·D; the
        // identity guarding that must separate the two Grams.
        let x = array![
            [1.0, 0.3, -0.2],
            [1.0, 1.1, 0.5],
            [1.0, -0.7, 1.3],
            [1.0, 2.0, -0.4],
            [1.0, 0.4, 0.9],
            [1.0, -1.5, -1.1],
        ];
        let y = array![[0.2], [1.4], [-0.3], [2.2], [0.9], [-1.0]];
        let penalty = array![[0.0, 0.0, 0.0], [0.0, 1.0, 0.3], [0.0, 0.3, 1.0]];
        let cache = build_gaussian_reml_eigen_cache_with_nullspace_dim(
            x.view(),
            penalty.view(),
            None,
            None,
        )
        .expect("the design is full rank");
        gaussian_reml_multi_closed_form_with_cache(
            x.view(),
            y.view(),
            penalty.view(),
            None,
            None,
            Some(&cache),
        )
        .expect("the cache's own design is accepted");

        let mut negated = x.clone();
        negated.column_mut(1).mapv_inplace(|value| -value);
        let xtwx = negated.t().dot(&negated);
        let mut conjugate = x.t().dot(&x);
        conjugate.row_mut(1).mapv_inplace(|value| -value);
        conjugate.column_mut(1).mapv_inplace(|value| -value);
        assert_eq!(
            xtwx.mapv(f64::to_bits),
            conjugate.mapv(f64::to_bits),
            "the negated design's Gram is the sign conjugate"
        );
        assert_ne!(
            array2_bits_fingerprint(&xtwx),
            array2_bits_fingerprint(&x.t().dot(&x))
        );
        let error = gaussian_reml_multi_closed_form_with_cache(
            negated.view(),
            y.view(),
            penalty.view(),
            None,
            None,
            Some(&cache),
        )
        .expect_err("a cache built for X must not serve X·D");
        assert!(error.to_string().contains("X'WX mismatch"), "{error}");
    }

    #[test]
    fn block_profile_large_penalties_preserve_the_data_nullspace_fit() {
        let n = 24;
        let design = Array2::from_shape_fn((n, 4), |(row, column)| {
            let t = -1.0 + 2.0 * row as f64 / (n - 1) as f64;
            t.powi(column as i32)
        });
        let y = Array1::from_shape_fn(n, |row| {
            let t = design[[row, 1]];
            0.7 - 0.4 * t + 0.3 * t * t + 0.05 * (9.0 * t).sin()
        });
        let weights = Array1::ones(n);
        let penalty = array![[1.0, -1.0], [-1.0, 1.0]];
        let domain = GaussianRemlBlocksDomain::from_blockwise_penalties(
            4,
            &[
                BlockwisePenalty::new(0..2, penalty.clone()),
                BlockwisePenalty::new(2..4, penalty),
            ],
        )
        .unwrap();
        let (penalty_basis, penalty_spectrum) = domain.penalty_eigenbasis().unwrap();
        let rotated = design.dot(&penalty_basis);
        let profile = GaussianRemlBlocksProfile {
            domain,
            design: design.clone(),
            weights: weights.clone(),
            y: y.clone(),
            xtwx: rotated.t().dot(&rotated),
            xtwy: rotated.t().dot(&y),
            nu: (n - 2) as f64,
            observation_measure: gaussian_reml_observation_measure(weights.view(), 1),
            penalty_basis,
            penalty_spectrum,
        };
        let limiting_design = Array2::from_shape_fn((n, 2), |(row, column)| {
            design[[row, 2 * column]] + design[[row, 2 * column + 1]]
        });
        let limiting_beta = limiting_design
            .t()
            .dot(&limiting_design)
            .cholesky(Side::Lower)
            .unwrap()
            .solvevec(&limiting_design.t().dot(&y));
        let expected = limiting_design.dot(&limiting_beta);
        let high = profile.evaluate(array![30.0, 30.0].view()).unwrap();
        assert!(
            (&high.fitted - &expected)
                .iter()
                .all(|value| value.abs() < 1e-10)
        );
        assert!(high.gradient.iter().all(|value| value.abs() < 1e-10));
        assert!(high.edf.iter().all(|value| (*value - 1.0).abs() < 1e-10));
        let rho = array![0.2, -0.4];
        let center = profile.evaluate(rho.view()).unwrap();
        for axis in 0..2 {
            let mut below = rho.clone();
            let mut above = rho.clone();
            below[axis] -= 1e-4;
            above[axis] += 1e-4;
            let below = profile.evaluate(below.view()).unwrap();
            let above = profile.evaluate(above.view()).unwrap();
            assert!((center.gradient[axis] - (above.cost - below.cost) / 2e-4).abs() < 1e-7);
            for other in 0..2 {
                assert!(
                    (center.hessian[[other, axis]]
                        - (above.gradient[other] - below.gradient[other]) / 2e-4)
                        .abs()
                        < 1e-7
                );
            }
        }
    }

    /// #2694 / #2703 — a ZERO-WIDTH enclosure must SIGN an order-one `V′`.
    ///
    /// `enumerate_and_select_rho_with_controls` anchors its mean-value tightening
    /// on `enclose(x, x)` and states, at the `lower_point` / `upper_point`
    /// bindings, that such a point enclosure "has no cell-width looseness at all,
    /// only the roundoff budget". Both witnesses measured that false: at ZERO
    /// cell width the enclosure of a `V′` whose exact value was `-4.0` came back
    /// `[-4.0, +18.0]`.
    ///
    /// Cause. `dp = max(ywy − Σc², 0) + Σc²·u` (see `dispersion_residual_parts`).
    /// On a design that reproduces its response exactly the subtraction cancels;
    /// the enclosure used to BRACKET `r0` over the digits that cancellation
    /// destroyed, so its lower bound clamped to `0`, `dp_lo` collapsed onto
    /// `Σc²·u` — the ratio NUMERATOR's own scale — and `num_hi / dp_lo` read
    /// `1.0` regardless of the data, putting `V′`'s upper bound at
    /// `g1 + half_nu`. `r0` is ρ-INDEPENDENT, so that width survived every
    /// bisection and was present at zero width: a formula defect, not a
    /// tightening one, which is why no amount of subdivision removed it and why
    /// the repair is to carry `r0` as the point the evaluator already uses.
    ///
    /// Two fixtures, bounding the regime from BOTH sides:
    ///
    /// * CONTROL — a perfect fit whose cancellation is EXACT (small integer
    ///   design, response exactly in the column span). `r0` is then `[0, 0]`:
    ///   zero WIDTH, `dp_hi` collapses together with `dp_lo`, and the enclosure
    ///   stays sharp. This side is measured green on #2703 and must keep passing;
    ///   if it ever fails, the gate is broken rather than the code.
    /// * WITNESS — the #2694 harvest regime rebuilt without gam-sae: a CONSTANT
    ///   response, lying in the span of the basis AND in the null space of the
    ///   penalty, on an irrational (periodic-harmonic) basis so the cancellation
    ///   is INEXACT. This is the side the defect fired on; it is green since the
    ///   `r0`-as-a-point repair in `reml_deriv_enclosure_profile`.
    ///
    /// What the sharpness clause asserts carries no invented constant: an
    /// enclosure whose WIDTH exceeds the magnitude of the value it encloses
    /// cannot sign that value, and `dv.lo > 0 || dv.hi < 0` is precisely what the
    /// branch-and-bound prunes on. `ORDER_ONE_DERIVATIVE` selects WHICH ρ the
    /// property is asserted at — near a genuine stationary point straddling zero
    /// is the correct answer — it is not a looseness allowance.
    ///
    /// NOT asserted: `r0_hi > 0` numerically. `r0_lo` / `r0_hi` are locals of
    /// `reml_deriv_enclosure_profile`, and recomputing them here would make the
    /// gate a copy of the rule it guards. The regime is pinned instead by the
    /// perfect fit itself — reported through the evaluator's own
    /// `dispersion_residual_parts` — together with the exact-cancellation CONTROL
    /// carried as the other side of the cliff. A fixture that drifts to a
    /// non-interpolating design trips the regime clause rather than going green.
    #[test]
    fn point_enclosure_must_sign_an_order_one_derivative_2694_2703() {
        // The smallest `|V′|` at which the gate demands a SIGN. It selects which
        // ρ the sharpness property is asserted at — near a genuine stationary
        // point an enclosure straddling zero is the correct answer — and it is
        // not a looseness allowance: the property itself compares the enclosure's
        // width against `|V′|` and carries no constant. Sits well above the
        // roundoff floor and well below every `|V′|` either fixture produces
        // (CONTROL ≈ 0.5, WITNESS ≈ 1.0).
        const ORDER_ONE_DERIVATIVE: f64 = 0.25;

        fn point_check(
            tag: &str,
            prepared: &GaussianRemlPrepared,
            rho: f64,
            failures: &mut Vec<String>,
        ) -> bool {
            let exact = prepared.evaluate(rho);
            let (dv, _) = reml_deriv_enclosure(
                &prepared.cache,
                prepared.unpenalized_residual.view(),
                prepared.projected_rhs_squared.view(),
                prepared.n_effective,
                prepared.n_outputs,
                rho,
                rho,
            );
            // Soundness first: a bound that does not contain the value it bounds
            // is a different defect and would make the sharpness reading
            // meaningless.
            if !(dv.lo <= exact.grad && exact.grad <= dv.hi) {
                failures.push(format!(
                    "{tag} rho={rho}: SOUNDNESS — the zero-width enclosure \
                     [{:.9e}, {:.9e}] does not contain the evaluator's own \
                     V'={:.9e}",
                    dv.lo, dv.hi, exact.grad
                ));
                return false;
            }
            if exact.grad.abs() < ORDER_ONE_DERIVATIVE {
                return false;
            }
            if dv.hi - dv.lo > exact.grad.abs() {
                failures.push(format!(
                    "{tag} rho={rho}: SHARPNESS — V'={:.9e} but the ZERO-WIDTH \
                     enclosure is [{:.9e}, {:.9e}], width {:.9e}. A width larger \
                     than the value it encloses cannot sign that value, so no \
                     cell containing this point can ever satisfy the \
                     branch-and-bound's `dv.lo > 0 || dv.hi < 0` prune test, at \
                     any subdivision depth.",
                    exact.grad,
                    dv.lo,
                    dv.hi,
                    dv.hi - dv.lo
                ));
            }
            true
        }

        let mut failures: Vec<String> = Vec::new();

        // ---- CONTROL: a perfect fit whose cancellation is EXACT -------------
        // `y` is exactly `x · [1, 2]` in integers, so `ywy` and `Σc²` agree to
        // the bit, `r0 = [0, 0]` has zero WIDTH, and the enclosure is tight.
        // This is the neighbouring regime in which the defect provably cannot
        // appear, and it is what makes a green on the witness meaningful.
        let control_x = array![[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0]];
        let control_y = array![[1.0], [3.0], [5.0], [7.0], [9.0]];
        let control_penalty = array![[0.0, 0.0], [0.0, 1.0]];
        let control = prepare_gaussian_reml(
            control_x.view(),
            control_y.view(),
            control_penalty.view(),
            None,
            None,
            None,
        )
        .expect("the control design is finite and full rank");
        let mut control_asserted = 0usize;
        let (control_lower, _) = control.cache.resolvability_rho_domain();
        for rho in [control_lower, -10.0, 0.0, 10.0] {
            if point_check("CONTROL", &control, rho, &mut failures) {
                control_asserted += 1;
            }
        }
        if control_asserted == 0 {
            failures.push(
                "CONTROL: no rho carried an order-one V', so the sharpness \
                 property was never asserted on the passing side — the gate's \
                 instrument did not engage"
                    .to_string(),
            );
        }

        // ---- WITNESS: the #2694 harvest regime ------------------------------
        // A constant response on a periodic-harmonic basis. The constant is the
        // basis's own first column (so the fit is exact) AND spans the penalty's
        // null space (so no penalized direction carries any mass). The basis
        // values are irrational, so `Σc²` reaches `ywy` through a different
        // rounding path than the direct `ywy` sum and the cancellation is
        // INEXACT — which is the part a small integer design cannot produce.
        let n = 12usize;
        let witness_x = Array2::<f64>::from_shape_fn((n, 3), |(row, col)| {
            let t = 2.0 * std::f64::consts::PI * (row as f64) / (n as f64);
            match col {
                0 => 1.0,
                1 => t.sin(),
                _ => t.cos(),
            }
        });
        let witness_y = Array2::<f64>::from_elem((n, 1), 0.7);
        let witness_penalty = array![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let witness = prepare_gaussian_reml(
            witness_x.view(),
            witness_y.view(),
            witness_penalty.view(),
            None,
            None,
            None,
        )
        .expect("the witness design is finite and full rank");

        // Regime clause. The necessary condition is the PERFECT FIT: the
        // rho-dependent part of the deviance must be vanishing relative to
        // `ywy`, which is what drives `ywy − Σc²` into cancellation. Reported
        // through the evaluator's own decomposition rather than recomputed.
        let DispersionResidualParts {
            unpenalized_residual,
            penalized_residual,
            ..
        } = dispersion_residual_parts(
            &witness.cache,
            witness.unpenalized_residual.view(),
            witness.projected_rhs_squared.view(),
            0,
            witness.cache.resolvability_rho_domain().0,
        );
        let ywy = witness.ywy[0];
        if !(penalized_residual >= 0.0 && penalized_residual < 1.0e-25 * ywy) {
            failures.push(format!(
                "WITNESS regime: the rho-dependent deviance at the domain floor is \
                 {penalized_residual:.9e} against ywy={ywy:.9e}; this design does \
                 not interpolate its response, so `ywy − Σc²` never cancels and \
                 the fixture has drifted OUT of the regime under test — a pass \
                 below would mean nothing"
            ));
        }
        let mut witness_asserted = 0usize;
        for rho in [witness.cache.resolvability_rho_domain().0, -25.0, -20.0] {
            if point_check("WITNESS", &witness, rho, &mut failures) {
                witness_asserted += 1;
            }
        }
        if witness_asserted == 0 {
            failures.push(
                "WITNESS: no rho carried an order-one V', so the sharpness \
                 property was never asserted on the failing side — the gate's \
                 instrument did not engage"
                    .to_string(),
            );
        }

        // Engagement report. A green here is only meaningful if the sharpness
        // property was actually asserted, so the counts are printed rather than
        // left to be inferred from the absence of a panic.
        println!(
            "[2694-gate] CONTROL asserted at {control_asserted} rho, WITNESS \
             asserted at {witness_asserted} rho, failed clauses {}, witness \
             ywy={ywy:.9e} unpenalized_residual={unpenalized_residual:.9e} \
             penalized_residual={penalized_residual:.9e}",
            failures.len()
        );

        assert!(
            failures.is_empty(),
            "#2703/#2694 REGRESSION — the profiled-REML derivative enclosure has \
             lost its sharpness on an exactly-interpolating design.\n\
             This gate was red when it landed and went green with the repair in \
             `reml_deriv_enclosure_profile`: `r0` is ρ-INDEPENDENT, so it enters \
             the enclosure as the single value the evaluator uses, not as a \
             bracket over the digits its cancellation destroyed. Bracketing it \
             put `dp_lo` on the ratio numerator's own scale, pinned \
             `num_hi/dp_lo` at `1.0` whatever the data, and gave a ZERO-WIDTH \
             enclosure of width `half_nu`. If you are seeing this, check that \
             change first.\n\
             witness ywy={ywy:.9e} unpenalized_residual={unpenalized_residual:.9e} \
             penalized_residual={penalized_residual:.9e}\n{}",
            failures.join("\n")
        );
    }

    /// #2703 — the ρ enumerator must RESOLVE an objective that is flat toward the
    /// small-λ box endpoint, and must still REFUSE structure it genuinely cannot
    /// resolve at its own resolution.
    ///
    /// The six `gam-sae inference::` failures this issue was filed on all carried
    /// ONE byte-identical refusal — "stationary structure remained non-monotone on
    /// `[-30, -29.999999999972715]` … deepest bisection 41" — and `60/2^41` is
    /// exactly that interval's width, so the search descended a SINGLE branch to
    /// the resolution floor at the lower rail: at every level the right half was
    /// pruned and the left half could not be.
    ///
    /// The cause was not a missing corner case in the enumerator. It was an
    /// enclosure that could not tighten. `r0 = ywy − Σc²` was BRACKETED over the
    /// digits its cancellation destroys; `r0` is ρ-INDEPENDENT, so that width
    /// survived every bisection — it was present at ZERO cell width — `dp_lo`
    /// collapsed onto the ratio numerator's own scale, `num_hi/dp_lo` read `1.0`
    /// whatever the data, and `V′`'s enclosure came out `half_nu` wide. An
    /// enclosure wider than the value it encloses can never satisfy
    /// `dv.lo > 0 || dv.hi < 0`, at any depth, so nothing could prune and the
    /// walk to the floor was structurally forced. The repair carries `r0` as the
    /// point the evaluator itself uses (see the comment at `r0` in
    /// `reml_deriv_enclosure_profile`).
    ///
    /// The gate beside this one pins the enclosure's sharpness directly. This one
    /// pins the CONSEQUENCE, at the enumerator, because that is where #2703 was
    /// observed and where a future regression would surface:
    ///
    /// * WITNESS — an interpolating design in the same regime as the six fixtures:
    ///   a constant response lying in the span of the basis AND in the null space
    ///   of the penalty, on an irrational (periodic-harmonic) basis so the
    ///   cancellation is INEXACT rather than bit-exact. The full production
    ///   branch-and-bound must return a SELECTION on it rather than the
    ///   unresolvable-structure refusal. A regime clause asserts the design still
    ///   interpolates, so a fixture that drifts out of the regime fails loudly
    ///   instead of going silently green. Measured: it selects the domain ceiling,
    ///   a RAIL answer — reached rather than refused, which is the whole verdict
    ///   #2703 was denied. The clause does not assert WHICH rail: the search
    ///   certifies no interior stationary point, not a direction.
    /// * POSITIVE CONTROL — the refusal must survive. A guard that can no longer
    ///   fire is the defect one level up, and the enclosure repair is only safe
    ///   because it changes the enclosure's TIGHTNESS and not when the enumerator
    ///   returns `Ok`. An objective whose stationary points are spaced BELOW the
    ///   search's own bracket resolution genuinely cannot be enumerated at that
    ///   resolution, and must still be refused with that verdict.
    /// * NEGATIVE CONTROL — the same synthetic family with the oscillation removed
    ///   is smooth and unimodal, and must be ACCEPTED at its analytic root. Without
    ///   it, a harness that refused everything would read as a passing positive
    ///   control.
    ///
    /// Nothing here is a wall-clock budget or an invented tolerance: the positive
    /// control's frequency is derived from `RHO_BRACKET_RESOLUTION` — the search's
    /// own certified resolution — its amplitude from that frequency, and the
    /// negative control's admissible offset from the search's own bracket-width
    /// acceptance rule.
    /// The interval the synthetic profiles below are defined on. These
    /// fixtures are closures in ρ with no penalty spectrum behind them, so
    /// there is no derived domain to read; the interval is the fixture's own.
    const SYNTHETIC_PROFILE_DOMAIN: (f64, f64) = (-30.0, 30.0);

    /// The production controls on a fixture's own derived domain.
    fn production_controls(cache: &GaussianRemlEigenCache) -> ProfileSearchControls {
        let (lower, upper) = cache.resolvability_rho_domain();
        ProfileSearchControls::for_domain(lower, upper)
    }

    #[test]
    fn rho_enumeration_resolves_the_small_lambda_rail_and_still_refuses_unresolvable_structure_2703()
     {
        let mut failures: Vec<String> = Vec::new();

        // ---- WITNESS: the #2703 interpolating regime, at the ENUMERATOR ------
        let n = 12usize;
        let witness_x = Array2::<f64>::from_shape_fn((n, 3), |(row, col)| {
            let t = 2.0 * std::f64::consts::PI * (row as f64) / (n as f64);
            match col {
                0 => 1.0,
                1 => t.sin(),
                _ => t.cos(),
            }
        });
        let witness_y = Array2::<f64>::from_elem((n, 1), 0.7);
        let witness_penalty = array![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let witness = prepare_gaussian_reml(
            witness_x.view(),
            witness_y.view(),
            witness_penalty.view(),
            None,
            None,
            None,
        )
        .expect("the witness design is finite and full rank");

        // Regime clause, reported through the evaluator's own decomposition: the
        // ρ-dependent part of the deviance must be vanishing against `ywy`, which
        // is what drives `ywy − Σc²` into cancellation in the first place.
        let DispersionResidualParts {
            unpenalized_residual,
            penalized_residual,
            ..
        } = dispersion_residual_parts(
            &witness.cache,
            witness.unpenalized_residual.view(),
            witness.projected_rhs_squared.view(),
            0,
            witness.cache.resolvability_rho_domain().0,
        );
        let ywy = witness.ywy[0];
        if !(penalized_residual >= 0.0 && penalized_residual < 1.0e-25 * ywy) {
            failures.push(format!(
                "WITNESS regime: the rho-dependent deviance at the domain floor is \
                 {penalized_residual:.9e} against ywy={ywy:.9e}; this design does not \
                 interpolate its response, so `ywy − Σc²` never cancels and the \
                 fixture has drifted OUT of the regime under test — a pass below \
                 would mean nothing"
            ));
        }

        let witness_eval = |rho: f64| witness.evaluate(rho);
        let witness_enclose = |a: f64, b: f64| {
            reml_deriv_enclosure(
                &witness.cache,
                witness.unpenalized_residual.view(),
                witness.projected_rhs_squared.view(),
                witness.n_effective,
                witness.n_outputs,
                a,
                b,
            )
        };
        let mut witness_rho = f64::NAN;
        match enumerate_and_select_rho_with_controls(
            &witness_eval,
            &witness_enclose,
            None,
            production_controls(&witness.cache),
            None,
        ) {
            Ok(selection) => {
                witness_rho = selection.rho;
                let at_selected = witness_eval(selection.rho).cost;
                let (witness_lower, witness_upper) = witness.cache.resolvability_rho_domain();
                let at_lower = witness_eval(witness_lower).cost;
                let at_upper = witness_eval(witness_upper).cost;
                if !(selection.rho.is_finite()
                    && selection.rho >= witness_lower
                    && selection.rho <= witness_upper)
                {
                    failures.push(format!(
                        "WITNESS: the selected rho={} is not inside the search window \
                         [{witness_lower}, {witness_upper}]",
                        selection.rho
                    ));
                }
                if !(at_selected <= at_lower && at_selected <= at_upper) {
                    failures.push(format!(
                        "WITNESS: the selection is not the best candidate the search \
                         saw — cost {at_selected:.9e} at rho={} against {at_lower:.9e} \
                         at the lower rail and {at_upper:.9e} at the upper rail",
                        selection.rho
                    ));
                }
            }
            Err(error) => failures.push(format!(
                "WITNESS: the production branch-and-bound REFUSED an interpolating \
                 design — this is the #2703 symptom itself: {error}"
            )),
        }

        // ---- the synthetic family shared by both controls -------------------
        // `V(ρ) = ½(ρ − CENTRE)² + amplitude·sin(wavenumber·ρ)` with SOUND
        // (superset) enclosures of `V′` and `V″` over any cell: `V′` is bounded by
        // its linear part over `[a, b]` widened by the oscillation's own swing
        // `|amplitude·wavenumber|`, and `V″` by `1 ± |amplitude·wavenumber²|`.
        // Passing the enumerator an objective directly is what lets the controls
        // state the STRUCTURE under test rather than hunt for a design that
        // happens to have it.
        const CENTRE: f64 = 0.5;
        let objective = |amplitude: f64, wavenumber: f64| {
            move |rho: f64| {
                let phase = wavenumber * rho;
                ObjectiveEval {
                    cost: 0.5 * (rho - CENTRE) * (rho - CENTRE) + amplitude * phase.sin(),
                    grad: (rho - CENTRE) + amplitude * wavenumber * phase.cos(),
                    hess: 1.0 - amplitude * wavenumber * wavenumber * phase.sin(),
                    edf: 0.0,
                    // The synthetic objective is closed-form and exactly
                    // representable, so its cost carries no accumulated
                    // forward error to declare (#2729).
                    cost_roundoff: 0.0,
                    hess_roundoff: 0.0,
                }
            }
        };
        let enclosure = |amplitude: f64, wavenumber: f64| {
            move |a: f64, b: f64| {
                let grad_swing = (amplitude * wavenumber).abs();
                let hess_swing = (amplitude * wavenumber * wavenumber).abs();
                (
                    Interval {
                        lo: (a - CENTRE) - grad_swing,
                        hi: (b - CENTRE) + grad_swing,
                    },
                    Interval {
                        lo: 1.0 - hess_swing,
                        hi: 1.0 + hess_swing,
                    },
                )
            }
        };

        // ---- POSITIVE CONTROL: the refusal must still fire -------------------
        // One oscillation per QUARTER of the search's own bracket resolution, so
        // consecutive stationary points are closer together than the finest
        // bracket the search is permitted to certify — "unresolvable" stated in
        // the search's own units. The amplitude then follows from
        // `amplitude·wavenumber = 1`: an order-one swing in `V′`, so the cells
        // near `CENTRE` genuinely cannot be signed.
        let unresolvable_wavenumber = std::f64::consts::TAU / (0.25 * RHO_BRACKET_RESOLUTION);
        let unresolvable_amplitude = 1.0 / unresolvable_wavenumber;
        let mut positive_control_verdict = String::new();
        match enumerate_and_select_rho_with_controls(
            objective(unresolvable_amplitude, unresolvable_wavenumber),
            enclosure(unresolvable_amplitude, unresolvable_wavenumber),
            None,
            ProfileSearchControls::for_domain(
                SYNTHETIC_PROFILE_DOMAIN.0,
                SYNTHETIC_PROFILE_DOMAIN.1,
            ),
            None,
        ) {
            Ok(selection) => failures.push(format!(
                "POSITIVE CONTROL: the enumerator MINTED rho={} on an objective whose \
                 stationary points are spaced below its own bracket resolution \
                 ({RHO_BRACKET_RESOLUTION:e}). The unresolvable-structure refusal can \
                 no longer fire, which is a worse defect than the one #2703 reported",
                selection.rho
            )),
            Err(error) => {
                positive_control_verdict = error.to_string();
                if !positive_control_verdict.contains("remained non-monotone") {
                    failures.push(format!(
                        "POSITIVE CONTROL: refused, but not with the \
                         unresolvable-structure verdict: {positive_control_verdict}"
                    ));
                }
            }
        }

        // ---- NEGATIVE CONTROL: the same harness must be able to accept -------
        let mut negative_control_rho = f64::NAN;
        match enumerate_and_select_rho_with_controls(
            objective(0.0, unresolvable_wavenumber),
            enclosure(0.0, unresolvable_wavenumber),
            None,
            ProfileSearchControls::for_domain(
                SYNTHETIC_PROFILE_DOMAIN.0,
                SYNTHETIC_PROFILE_DOMAIN.1,
            ),
            None,
        ) {
            Ok(selection) => {
                negative_control_rho = selection.rho;
                // The search's OWN acceptance rule: it stops when the bracket is
                // narrower than `resolution · (1 + max|endpoint|)` and returns a
                // point of that bracket, which also contains the analytic root.
                // The bracket's endpoints exceed the two points it contains by at
                // most its own width, hence the `+ RHO_BRACKET_RESOLUTION`.
                let scale = 1.0 + selection.rho.abs().max(CENTRE.abs()) + RHO_BRACKET_RESOLUTION;
                let admissible = RHO_BRACKET_RESOLUTION * scale;
                if (selection.rho - CENTRE).abs() > admissible {
                    failures.push(format!(
                        "NEGATIVE CONTROL: selected rho={} against the analytic root \
                         {CENTRE}, off by {:e} which exceeds the search's own bracket \
                         acceptance {admissible:e}",
                        selection.rho,
                        (selection.rho - CENTRE).abs()
                    ));
                }
            }
            Err(error) => failures.push(format!(
                "NEGATIVE CONTROL: the enumerator refused a smooth unimodal objective \
                 with an interior root at {CENTRE}, so the positive control's refusal \
                 above is attributable to the harness rather than to the structure: \
                 {error}"
            )),
        }

        // Engagement report: a green is only readable if each arm actually reached
        // its verdict, so the verdicts are printed rather than inferred from the
        // absence of a panic.
        println!(
            "[2703-gate] WITNESS selected rho={witness_rho:.9e} \
             (ywy={ywy:.9e} unpenalized_residual={unpenalized_residual:.9e} \
             penalized_residual={penalized_residual:.9e}), \
             POSITIVE CONTROL refusal={:?}, NEGATIVE CONTROL rho={negative_control_rho:.9e}, \
             failed clauses {}",
            positive_control_verdict
                .split(':')
                .next_back()
                .unwrap_or("")
                .trim(),
            failures.len()
        );

        assert!(
            failures.is_empty(),
            "#2703 REGRESSION — the 1-D REML rho enumerator no longer resolves a \
             small-lambda-flat objective, or no longer refuses one it cannot \
             resolve.\n\
             The six `gam-sae inference::` failures this gate stands for were ONE \
             cause: `r0` entered the derivative enclosure as a BRACKET over the \
             digits its cancellation destroys, the width was rho-INDEPENDENT and so \
             survived every bisection, and no cell could ever be pruned. If the \
             WITNESS clause is red, check `reml_deriv_enclosure_profile`'s `r0` \
             first. If a CONTROL clause is red, the guard's ability to fire has \
             moved, which is the more serious direction.\n{}",
            failures.join("\n")
        );
    }

    #[test]
    fn edf_does_not_double_count_penalty_nullspace() {
        let x = array![[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0],];
        let y = array![[0.0], [1.0], [1.8], [3.2], [4.1]];
        let penalty = array![[0.0, 0.0], [0.0, 1.0]];
        let result =
            gaussian_reml_multi_closed_form(x.view(), y.view(), penalty.view(), None, Some(0.0))
                .expect("small full-rank Gaussian REML fit");

        assert!(result.edf >= result.cache.nullity as f64);
        assert!(result.edf <= x.ncols() as f64 + 1.0e-10);
    }

    /// The variance beside one ridged column is the noise's, however far from zero the coefficient.
    /// A search held above the ridge's optimum reports the ridge's energy as variance too.
    #[test]
    fn a_steep_ridged_column_leaves_the_variance_alone() {
        let n = 200;
        let x = Array2::from_shape_fn((n, 1), |(row, _)| (row as f64 + 0.5) / n as f64 - 0.5);
        let mut wrong = Vec::new();
        for slope in [0.0, 1e3, 1e5, 1e6] {
            let y = Array2::from_shape_fn((n, 2), |(row, column)| {
                let noise = 0.14 * ((row * row + column) as f64 * 3.88).sin();
                slope * x[[row, 0]] + noise
            });
            let ridge = Array2::<f64>::eye(1);
            let apart =
                gaussian_reml_multi_closed_form(x.view(), y.view(), ridge.view(), None, None);
            let shared = gaussian_reml_multi_shared_dispersion_closed_form(
                x.view(),
                y.view(),
                ridge.view(),
                None,
                None,
            );
            for (name, fit) in [("one variance each", apart), ("one variance", shared)] {
                let fit = fit.expect("a fit");
                println!("{name}, slope {slope:e}: variance {}", fit.sigma2);
                if fit.sigma2.iter().any(|&variance: &f64| (variance - 0.0098).abs() > 0.002) {
                    wrong.push((name, slope, fit.sigma2));
                }
            }
        }
        assert!(wrong.is_empty(), "the noise has a variance of 0.0098: {wrong:?}");
    }

    /// A ridge on a column far from zero has its optimum below the edge that its degrees of freedom
    /// give. A search held above it counts the ridge's energy as residual variance, and flattens
    /// the smooth beside it.
    #[test]
    fn a_steep_ridged_column_leaves_the_smooth_beside_it_alone() {
        let (n, waves) = (200, 12);
        let at = |row: usize| (row as f64 + 0.5) / n as f64;
        let line = Array2::from_shape_fn((n, 1), |(row, _)| at(row * 73 % n) - 0.5);
        let smooth = Array2::from_shape_fn((n, waves), |(row, wave)| {
            (std::f64::consts::PI * (wave + 1) as f64 * at(row)).cos()
        });
        let truth = Array1::from_shape_fn(n, |row| smooth[[row, 2]] + 0.5 * smooth[[row, 4]]);
        let roughness = Array2::from_diag(&Array1::from_shape_fn(waves, |wave| {
            ((wave + 1) as f64).powi(4)
        }));
        let designs = [line, smooth];
        let penalties = [Array2::<f64>::eye(1), roughness];

        let joint = ndarray::concatenate(Axis(1), &[designs[0].view(), designs[1].view()])
            .expect("one row count");
        let mut embedded = [(); 2].map(|()| Array2::<f64>::zeros((waves + 1, waves + 1)));
        embedded[0][[0, 0]] = 1.0;
        embedded[1].slice_mut(s![1.., 1..]).assign(&penalties[1]);

        let mut errors = Vec::new();
        for slope in [0.0, 1e3, 1e5, 1e6] {
            let y = Array1::from_shape_fn(n, |row| {
                let noise = 0.14 * ((row * row) as f64 * 3.88).sin();
                slope * designs[0][[row, 0]] + truth[row] + noise
            });
            let blocks = gaussian_reml_fit_blocks_exact(&designs, &penalties, y.view(), None, None)
                .expect("the block solver");
            let shared = crate::gaussian_reml_multi_penalty::GaussianRemlMultiPenaltyProblem::new(
                joint.view(),
                y.view().insert_axis(Axis(1)),
                &embedded,
                0,
            )
            .and_then(|problem| problem.fit(None))
            .expect("the multi-penalty solver");
            for (name, coefficients) in
                [("blocks", &blocks.coefficients), ("multi-penalty", &shared.coefficients)]
            {
                let fitted: Array1<f64> = designs[1].dot(&coefficients.slice(s![1.., 0]));
                let missed: f64 = fitted.iter().zip(&truth).map(|(a, b)| (a - b) * (a - b)).sum();
                let error = (missed / n as f64).sqrt();
                println!("{name}, slope {slope:e}: error of the smooth {error:.4}");
                errors.push((name, slope, error));
            }
        }
        let wrong: Vec<_> = errors.iter().filter(|(.., error)| !(*error < 0.05)).collect();
        assert!(wrong.is_empty(), "the smooth is flattened: {wrong:?}");
    }

    /// #2830: assembling `X'X + exp(rho) S` in the user's coordinates loses
    /// positive definiteness around rho=30 even when X is full rank and S is
    /// PSD. A start on that wall must stay numerically feasible and converge.
    ///
    /// The criterion has an interior minimum and, at λ → ∞ in both blocks, a
    /// flat top, the penalty-null-space fit, whose slope and curvature decay
    /// like `e^{-ρ}`. Certified at the criterion's statistical resolution, the
    /// search from the wall stopped on that top. Against the profile's own
    /// rounding bands the top is not a certified stationary point, so the
    /// Newton trust region descends from it and both starts reach the one
    /// interior minimum.
    #[test]
    fn block_reml_large_strength_start_is_coordinate_stable_2830() {
        let mut first = Array2::<f64>::zeros((12, 2));
        let mut second = Array2::<f64>::zeros((12, 2));
        let mut y = Array1::<f64>::zeros(12);
        for row in 0..12 {
            let t = row as f64 / 11.0;
            first[[row, 0]] = 1.0;
            first[[row, 1]] = t;
            second[[row, 0]] = (3.0 * t).sin();
            second[[row, 1]] = (3.0 * t).cos();
            y[row] = 0.4 + 1.2 * t + 0.03 * (7.0 * t).sin();
        }
        // A rotated rank-one penalty makes the null/range split non-coordinate
        // aligned, which is the geometry that exposed the natural-frame wall.
        let penalty = array![[1.0, -1.0], [-1.0, 1.0]];
        let designs = vec![first, second];
        let penalties = vec![penalty.clone(), penalty];

        let ordinary =
            gaussian_reml_fit_blocks_exact(&designs, &penalties, y.view(), None, Some(&[0.0, 0.0]))
                .expect("ordinary block-REML start");
        let boundary = gaussian_reml_fit_blocks_exact(
            &designs,
            &penalties,
            y.view(),
            None,
            Some(&[30.0, 30.0]),
        )
        .expect("large-strength block-REML start must remain numerically feasible");

        // The profile both fits minimise, evaluated directly: at the flat top
        // `ρ = (30, 30)` and at each certified optimum, with the rounding band
        // each value carries.
        let n = y.len();
        let mut design = Array2::<f64>::zeros((n, 4));
        design.slice_mut(s![.., 0..2]).assign(&designs[0]);
        design.slice_mut(s![.., 2..4]).assign(&designs[1]);
        let weights = Array1::<f64>::ones(n);
        let domain = GaussianRemlBlocksDomain::from_blockwise_penalties(
            4,
            &[
                BlockwisePenalty::new(0..2, penalties[0].clone()),
                BlockwisePenalty::new(2..4, penalties[1].clone()),
            ],
        )
        .expect("block penalty domain");
        let (penalty_basis, penalty_spectrum) =
            domain.penalty_eigenbasis().expect("penalty eigenbasis");
        let rotated = design.dot(&penalty_basis);
        let profile = GaussianRemlBlocksProfile {
            domain,
            design: design.clone(),
            weights: weights.clone(),
            y: y.clone(),
            xtwx: rotated.t().dot(&rotated),
            xtwy: rotated.t().dot(&y),
            // Each rank-one penalty leaves one null direction.
            nu: (n - 2) as f64,
            observation_measure: gaussian_reml_observation_measure(weights.view(), 1),
            penalty_basis,
            penalty_spectrum,
        };
        let top = profile.evaluate(array![30.0, 30.0].view()).expect("flat top");
        let at_ordinary = profile
            .evaluate(ordinary.log_lambdas.view())
            .expect("ordinary optimum");
        let at_boundary = profile
            .evaluate(boundary.log_lambdas.view())
            .expect("boundary optimum");

        // Both starts certify the one interior minimum: their criteria agree
        // within the sum of their bands, the resolution at which two evaluated
        // values can differ at all (#3018), and it lies resolvably below the
        // flat top the large start begins on.
        assert!(
            (ordinary.reml_score - boundary.reml_score).abs()
                <= at_ordinary.bands.objective + at_boundary.bands.objective,
            "both starts must certify the same minimum: ordinary rho {:?} criterion {:e}, \
             boundary rho {:?} criterion {:e}",
            ordinary.log_lambdas,
            ordinary.reml_score,
            boundary.log_lambdas,
            boundary.reml_score,
        );
        assert!(
            top.cost - ordinary.reml_score > top.bands.objective + at_ordinary.bands.objective,
            "the interior minimum must lie resolvably below the flat top: top {:e}, \
             minimum {:e}",
            top.cost,
            ordinary.reml_score,
        );

        // That the top itself evaluates to the penalty-null-space fit is
        // `block_profile_large_penalties_preserve_the_data_nullspace_fit`'s pin.
    }

    /// #2496: this one-mode problem has an analytic interior optimum at λ=1.
    ///
    /// With `X=(1,0,0)'`, `y=(1,1,0)'`, and `S=(1)`, the fitted coefficient is
    /// `1/(1+λ)` and the profiled scale is
    /// `dp = ||y-Xβ||² + λβ'Sβ = 2 - 1/(1+λ)`. Differentiating the full REML
    /// objective gives its unique finite stationary minimum at λ=1. A profile
    /// that substitutes plain RSS for `dp` does not satisfy this identity.
    #[test]
    fn profiled_gaussian_reml_penalized_scale_selects_analytic_lambda_one_2496() {
        let x = array![[1.0], [0.0], [0.0]];
        let y = array![1.0, 1.0, 0.0];
        let penalty = array![[1.0]];
        let fit = gaussian_reml_closed_form_with_nullspace_dim(
            x.view(),
            y.view(),
            penalty.view(),
            Some(0),
            None,
            None,
        )
        .expect("analytic one-mode Gaussian REML profile");

        eprintln!(
            "[#2496] analytic profile: lambda={:.12e} rho={:.12e} sigma2={:.12e}",
            fit.lambda, fit.rho, fit.sigma2,
        );
        assert!(
            fit.rho.abs() <= 1.0e-9,
            "analytic optimum is rho=log(lambda)=0, got {}",
            fit.rho,
        );
        assert!((fit.lambda - 1.0).abs() <= 1.0e-9);
        assert!((fit.coefficients[0] - 0.5).abs() <= 1.0e-9);
        assert!((fit.sigma2 - 0.5).abs() <= 1.0e-9);
    }

    /// gam#2585: a SATURATED design (`p = n`, zero residual degrees of freedom)
    /// must not lose its profiled residual to cancellation.
    ///
    /// With `X = I_n` the unpenalized fit interpolates, so `r0 = ywy − Σ c²` is
    /// exactly `0` and the whole profiled residual is `dp(ρ) = Σ c²·u(ρ)`. At the
    /// ρ window's small-λ end that is tiny but strictly positive — here
    /// `u ≈ 9.4e−17`, small enough that `v = 1 − u` rounds to exactly `1.0`.
    /// Computing `dp` as the DIFFERENCE `ywy − Σ c²·v` therefore returns `0` (or
    /// a negative rounding artefact) and destroys the quantity outright: the
    /// domain check refuses the fit, and the interval enclosure collapses to the
    /// entire line, which the branch-and-bound can neither prune nor certify
    /// monotone and must therefore split.
    ///
    /// The summed decomposition `dp = r0 + Σ c²·u` has no cancellation in its
    /// ρ-dependent part, so both survive. Pinned here on both halves: the fit
    /// completes, and the leftmost cell's enclosure is finite AND contains the
    /// endpoint jets the evaluator actually produces — a tight enclosure that
    /// excluded them would be worse than a wide one.
    #[test]
    fn saturated_design_keeps_a_finite_small_lambda_enclosure_2585() {
        let n = 8usize;
        let mut x = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            x[[i, i]] = 1.0;
        }
        let y = Array2::from_shape_vec((n, 1), vec![0.7, -1.3, 2.1, 0.4, -0.9, 1.6, -0.2, 1.1])
            .expect("saturated response");
        // Small penalty eigenvalues put the small-λ end of the window deep
        // enough that `1 − u` is not representable: `u ≈ e^(−30)·1e−3`.
        let mut penalty = Array2::<f64>::zeros((n, n));
        for i in 0..n - 1 {
            penalty[[i, i]] = 1.0e-3;
        }

        let prepared = prepare_gaussian_reml(x.view(), y.view(), penalty.view(), None, None, None)
            .expect("saturated design must still prepare");

        let a = prepared.cache.resolvability_rho_domain().0;
        let b = a + 1.0e-3;
        let (dv, dvv) = reml_deriv_enclosure(
            &prepared.cache,
            prepared.unpenalized_residual.view(),
            prepared.projected_rhs_squared.view(),
            prepared.n_effective,
            prepared.n_outputs,
            a,
            b,
        );
        assert!(
            dv.lo.is_finite() && dv.hi.is_finite(),
            "saturated small-lambda cell produced an unbounded V' enclosure [{}, {}]",
            dv.lo,
            dv.hi
        );
        assert!(
            dvv.lo.is_finite() && dvv.hi.is_finite(),
            "saturated small-lambda cell produced an unbounded V'' enclosure [{}, {}]",
            dvv.lo,
            dvv.hi
        );
        for rho in [a, b] {
            let jet = prepared.evaluate(rho);
            assert!(
                interval_contains(dv, jet.grad),
                "V' enclosure [{}, {}] missed the endpoint gradient {} at rho={rho}",
                dv.lo,
                dv.hi,
                jet.grad
            );
            assert!(
                interval_contains(dvv, jet.hess),
                "V'' enclosure [{}, {}] missed the endpoint curvature {} at rho={rho}",
                dvv.lo,
                dvv.hi,
                jet.hess
            );
        }

        // The profiled objective itself must stay defined at the window edge.
        // Through the cancelling difference this is exactly `0` — `v` rounds to
        // `1.0`, `Σ c²·v` reaches `ywy`, and `log(dp)` is `-inf`; through the
        // summed decomposition it is small but finite, so the cost, gradient and
        // curvature are all real numbers.
        let edge = prepared.evaluate(prepared.cache.resolvability_rho_domain().0);
        assert!(
            edge.cost.is_finite() && edge.grad.is_finite() && edge.hess.is_finite(),
            "saturated small-lambda jet is not finite: cost={} grad={} hess={}",
            edge.cost,
            edge.grad,
            edge.hess
        );
        let sigma2 = prepared.sigma2(prepared.cache.resolvability_rho_domain().0);
        assert!(
            sigma2.iter().all(|v| v.is_finite() && *v > 0.0),
            "saturated profiled dispersion collapsed to {sigma2:?}"
        );

        // Deliberately NOT asserted: that the certified search returns a ρ̂ here.
        // `p = n` forces `penalty_rank = p − nullity = n − nullity = ν`, and with
        // that equality `V′(ρ) → ½(ν − rank) = 0` as ρ → −∞ identically. On this
        // 8×8 fixture `V′(−30)` is 4e−16 — the profile is stationary at the
        // window edge to machine precision, so no enclosure can certify a sign
        // and a typed refusal is the honest verdict. That is a statement about
        // the estimand, not about this file's arithmetic, and it is the reason
        // the assertions above are about the ENCLOSURE and the JET rather than
        // about a returned λ̂.
    }

    /// Profiling must be invariant to both gauges of the same penalized
    /// function: scaling `S -> αS` translates `rho -> rho-log(α)`, while the
    /// coefficient-chart change `X -> X/c`, `S -> S/c²`, `β -> cβ` leaves rho
    /// unchanged. In both cases the fitted function and REML evidence are the
    /// same. This is a regression on the canonical certified solver, not a
    /// second implementation of its objective or λ search.
    #[test]
    fn profiled_gaussian_reml_is_penalty_scale_and_coefficient_chart_invariant_2496() {
        let x = array![[1.0], [0.0], [0.0]];
        let y = array![1.0, 1.0, 0.0];
        let penalty = array![[1.0]];
        let baseline = gaussian_reml_closed_form_with_nullspace_dim(
            x.view(),
            y.view(),
            penalty.view(),
            Some(0),
            None,
            None,
        )
        .expect("baseline analytic Gaussian REML profile");

        for alpha in [1.0e-3_f64, 37.0, 1.0e4] {
            let scaled_penalty = penalty.mapv(|value| alpha * value);
            let scaled = gaussian_reml_closed_form_with_nullspace_dim(
                x.view(),
                y.view(),
                scaled_penalty.view(),
                Some(0),
                None,
                Some(baseline.rho - alpha.ln()),
            )
            .expect("penalty-scaled Gaussian REML profile");
            let score_tolerance = 1.0e-9 * (1.0 + baseline.reml_score.abs());
            assert!(
                (scaled.reml_score - baseline.reml_score).abs() <= score_tolerance,
                "S -> alpha S changed profiled evidence at alpha={alpha}: baseline={}, scaled={}",
                baseline.reml_score,
                scaled.reml_score,
            );
            assert!(
                (scaled.rho - (baseline.rho - alpha.ln())).abs() <= 1.0e-9,
                "S -> alpha S must shift rho by -log(alpha) at alpha={alpha}: baseline={}, scaled={}",
                baseline.rho,
                scaled.rho,
            );
            assert!(
                (alpha * scaled.lambda - baseline.lambda).abs() <= 1.0e-9,
                "physical lambda*S changed at alpha={alpha}",
            );
            for row in 0..x.nrows() {
                assert!((scaled.fitted[row] - baseline.fitted[row]).abs() <= 1.0e-9);
            }
        }

        let coefficient_scale = 7.0_f64;
        let reparameterized_x = x.mapv(|value| value / coefficient_scale);
        let reparameterized_penalty = penalty.mapv(|value| value / coefficient_scale.powi(2));
        let reparameterized = gaussian_reml_closed_form_with_nullspace_dim(
            reparameterized_x.view(),
            y.view(),
            reparameterized_penalty.view(),
            Some(0),
            None,
            Some(baseline.rho),
        )
        .expect("coefficient-reparameterized Gaussian REML profile");
        let score_tolerance = 1.0e-9 * (1.0 + baseline.reml_score.abs());
        assert!((reparameterized.reml_score - baseline.reml_score).abs() <= score_tolerance);
        assert!((reparameterized.rho - baseline.rho).abs() <= 1.0e-9);
        assert!(
            (reparameterized.coefficients[0] - coefficient_scale * baseline.coefficients[0]).abs()
                <= 1.0e-9
        );
        for row in 0..x.nrows() {
            assert!((reparameterized.fitted[row] - baseline.fitted[row]).abs() <= 1.0e-9);
        }
        eprintln!(
            "[#2496] gauges: base_rho={:.12e}, chart_rho={:.12e}, score={:.12e}",
            baseline.rho, reparameterized.rho, baseline.reml_score,
        );
    }

    #[test]
    fn shared_dispersion_pools_projection_exact_and_missed_outputs() {
        let n = 12usize;
        let mut x = Array2::<f64>::zeros((n, 2));
        let mut y = Array2::<f64>::zeros((n, 2));
        for row in 0..n {
            let t = row as f64 - 5.5;
            x[[row, 0]] = 1.0;
            x[[row, 1]] = t;
            // The first ambient output is exactly the chart coordinate: this is
            // the tautological zero-residual channel a PCA chart creates.
            y[[row, 0]] = t;
            // The second output is deliberately outside the linear chart.
            y[[row, 1]] = if row % 2 == 0 { -2.0 } else { 3.0 };
        }
        let penalty = Array2::<f64>::zeros((2, 2));
        let fit = gaussian_reml_multi_shared_dispersion_closed_form(
            x.view(),
            y.view(),
            penalty.view(),
            None,
            None,
        )
        .expect("shared-dispersion vector REML fit");

        assert_eq!(fit.sigma2[0].to_bits(), fit.sigma2[1].to_bits());
        let mut pooled_rss = 0.0_f64;
        for row in 0..n {
            for output in 0..2 {
                let residual = y[[row, output]] - fit.fitted[[row, output]];
                pooled_rss += residual * residual;
            }
        }
        let shared_nu = (2 * (n - fit.cache.nullity)) as f64;
        let expected_sigma2 = pooled_rss / shared_nu;
        assert!(expected_sigma2 > 0.0);
        assert!(
            (fit.sigma2[0] - expected_sigma2).abs()
                <= f64::EPSILON.sqrt() * expected_sigma2.max(1.0),
            "shared sigma2 {} must equal pooled vector deviance / shared dof {}",
            fit.sigma2[0],
            expected_sigma2
        );
    }

    #[test]
    fn shared_dispersion_penalty_envelope_gradient_matches_refitted_direction() {
        let n = 24usize;
        let mut x = Array2::<f64>::zeros((n, 3));
        let mut y = Array2::<f64>::zeros((n, 2));
        for row in 0..n {
            let t = -1.0 + 2.0 * row as f64 / (n - 1) as f64;
            x[[row, 0]] = 1.0;
            x[[row, 1]] = t;
            x[[row, 2]] = t * t;
            y[[row, 0]] = 0.3 + 1.2 * t - 0.8 * t * t + 0.04 * (7.0 * t).sin();
            y[[row, 1]] = -0.2 + 0.5 * t + 0.4 * t * t + 0.03 * (5.0 * t).cos();
        }
        let penalty = array![[0.0, 0.0, 0.0], [0.0, 0.7, 0.1], [0.0, 0.1, 1.4]];
        let direction = array![[0.0, 0.0, 0.0], [0.0, 0.3, -0.08], [0.0, -0.08, 0.6]];
        let fit = gaussian_reml_multi_shared_dispersion_closed_form(
            x.view(),
            y.view(),
            penalty.view(),
            None,
            None,
        )
        .unwrap();
        let gradient = gaussian_reml_multi_shared_dispersion_penalty_gradient_from_fit(
            x.view(),
            y.view(),
            penalty.view(),
            None,
            &fit,
        )
        .unwrap();
        let analytic = gradient
            .iter()
            .zip(direction.iter())
            .map(|(gradient, direction)| gradient * direction)
            .sum::<f64>();

        let step = f64::EPSILON.cbrt();
        let plus_penalty = &penalty + &(direction.mapv(|value| step * value));
        let minus_penalty = &penalty - &(direction.mapv(|value| step * value));
        let plus = gaussian_reml_multi_shared_dispersion_closed_form(
            x.view(),
            y.view(),
            plus_penalty.view(),
            None,
            Some(fit.rho),
        )
        .unwrap();
        let minus = gaussian_reml_multi_shared_dispersion_closed_form(
            x.view(),
            y.view(),
            minus_penalty.view(),
            None,
            Some(fit.rho),
        )
        .unwrap();
        let numerical = (plus.reml_score - minus.reml_score) / (2.0 * step);
        let scale = analytic.abs().max(numerical.abs()).max(1.0);
        assert!(
            (analytic - numerical).abs() <= 2.0e-5 * scale,
            "shared-dispersion penalty envelope derivative mismatch: analytic={analytic}, refitted={numerical}"
        );
    }

    /// A block's eigen cache and projected response from an algebraic Gram `G = L·Lᵀ`
    /// and right-hand side `XᵀWy = L·head`, the form a design's Householder factor
    /// hands [`block_orthogonal_eval`]. Returns them with `‖head‖²` per output, the
    /// response energy inside the block's column space.
    fn block_orthogonal_parts_from_gram(
        gram: &Array2<f64>,
        rhs: &Array2<f64>,
        penalty: &Array2<f64>,
    ) -> (GaussianRemlEigenCache, Array2<f64>, Array1<f64>) {
        let lower = gaussian_reml_cholesky_lower(gram.clone()).unwrap();
        let head = solve_lower_triangular_matrix(&lower, rhs).unwrap();
        let cache = gaussian_reml_eigen_cache_from_lower(
            lower,
            penalty.view(),
            None,
            array2_bits_fingerprint(gram),
        )
        .unwrap();
        let projected = dense_atb(cache.eigenvectors.view(), head.view());
        let energy = head.mapv(|value| value * value).sum_axis(Axis(0));
        (cache, projected, energy)
    }

    #[test]
    fn block_orthogonal_profile_jet_derivatives_match_its_value() {
        let grams = [
            array![[3.0, 0.4], [0.4, 2.0]],
            array![[2.5, -0.2], [-0.2, 1.8]],
        ];
        let rhs = [
            array![[1.2, -0.3], [0.6, 0.9]],
            array![[0.5, 0.8], [-0.4, 0.7]],
        ];
        let penalties = [
            array![[1.0, 0.2], [0.2, 0.8]],
            array![[0.9, -0.1], [-0.1, 1.1]],
        ];
        let mut unpenalized_residual = array![8.0, 9.0];
        let mut caches = Vec::new();
        let mut projected_rhs = Vec::new();
        for block in 0..2 {
            let (cache, projected, energy) =
                block_orthogonal_parts_from_gram(&grams[block], &rhs[block], &penalties[block]);
            unpenalized_residual -= &energy;
            caches.push(cache);
            projected_rhs.push(projected);
        }
        let prepared = BlockOrthogonalPrepared {
            caches,
            projected_rhs,
            unpenalized_residual,
        };
        let (ranks, nu, d) = ([2_usize, 2_usize], 7.0, 2_usize);
        let jet = |rhos: &Array1<f64>| {
            block_orthogonal_profile_jet(&prepared, rhos.view(), &ranks, nu, d)
                .unwrap()
                .sample
        };
        let rhos = array![0.37, -0.21];
        let center = jet(&rhos);
        let hessian = center.hessian.clone().unwrap();
        let step = 1.0e-5;
        for coordinate in 0..2 {
            let mut plus = rhos.clone();
            let mut minus = rhos.clone();
            plus[coordinate] += step;
            minus[coordinate] -= step;
            let (upper, lower) = (jet(&plus), jet(&minus));
            let slope = (upper.value - lower.value) / (2.0 * step);
            assert!(
                (center.gradient[coordinate] - slope).abs()
                    <= 1.0e-7 * center.gradient[coordinate].abs().max(1.0),
                "gradient[{coordinate}] {:.12e} != value slope {slope:.12e}",
                center.gradient[coordinate]
            );
            for other in 0..2 {
                let curvature =
                    (upper.gradient[other] - lower.gradient[other]) / (2.0 * step);
                assert!(
                    (hessian[[other, coordinate]] - curvature).abs()
                        <= 1.0e-6 * hessian[[other, coordinate]].abs().max(1.0),
                    "hessian[{other},{coordinate}] {:.12e} != gradient slope {curvature:.12e}",
                    hessian[[other, coordinate]]
                );
            }
        }
    }

    /// One randomised block-orthogonal problem: one to three blocks of three
    /// to seven orthonormal columns at scales `10^{±2}`, second-difference or
    /// ridge penalties, one or two outputs at a response scale `10^{±4}`, and
    /// a start drawn from `[−15, 15]` per block.
    fn random_block_orthogonal_case(
        seed: u64,
    ) -> (Vec<Array2<f64>>, Vec<Array2<f64>>, Array2<f64>, Vec<f64>) {
        let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(17);
        let mut uniform = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let normal = |uniform: &mut dyn FnMut() -> f64| {
            let u = uniform().max(1e-300);
            let v = uniform();
            (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
        };
        let blocks = 1 + (uniform() * 3.0) as usize;
        let sizes = (0..blocks)
            .map(|_| 3 + (uniform() * 5.0) as usize)
            .collect::<Vec<_>>();
        let total = sizes.iter().sum::<usize>();
        let n = total + 5 + (uniform() * 60.0) as usize;
        let d = 1 + (uniform() * 2.0) as usize;
        let scale = 10f64.powf(uniform() * 8.0 - 4.0);
        let mut q = Array2::<f64>::zeros((n, total));
        for j in 0..total {
            for i in 0..n {
                q[[i, j]] = normal(&mut uniform);
            }
            for _ in 0..2 {
                for k in 0..j {
                    let dot = (0..n).map(|i| q[[i, j]] * q[[i, k]]).sum::<f64>();
                    for i in 0..n {
                        q[[i, j]] -= dot * q[[i, k]];
                    }
                }
            }
            let norm = (0..n).map(|i| q[[i, j]] * q[[i, j]]).sum::<f64>().sqrt();
            for i in 0..n {
                q[[i, j]] /= norm;
            }
        }
        let mut designs = Vec::new();
        let mut penalties = Vec::new();
        let mut offset = 0;
        for &p in &sizes {
            let column_scale = 10f64.powf(uniform() * 4.0 - 2.0);
            designs.push(
                q.slice(ndarray::s![.., offset..offset + p])
                    .mapv(|v| v * column_scale),
            );
            penalties.push(if uniform() < 0.5 {
                let mut difference = Array2::<f64>::zeros((p - 2, p));
                for r in 0..p - 2 {
                    difference[[r, r]] = 1.0;
                    difference[[r, r + 1]] = -2.0;
                    difference[[r, r + 2]] = 1.0;
                }
                difference.t().dot(&difference)
            } else {
                Array2::eye(p)
            });
            offset += p;
        }
        let mut y = Array2::<f64>::zeros((n, d));
        for o in 0..d {
            for (b, design) in designs.iter().enumerate() {
                let strength = 10f64.powf(uniform() * 4.0 - 2.0) * (b as f64 + 1.0);
                for j in 0..design.ncols() {
                    let coef =
                        strength * normal(&mut uniform) * (j as f64 / design.ncols() as f64);
                    for i in 0..n {
                        y[[i, o]] += coef * design[[i, j]];
                    }
                }
            }
            for i in 0..n {
                y[[i, o]] = scale * (y[[i, o]] + 0.1 * normal(&mut uniform));
            }
        }
        let start = (0..blocks)
            .map(|_| uniform() * 30.0 - 15.0)
            .collect::<Vec<_>>();
        (designs, penalties, y, start)
    }

    /// Problems the hand-rolled block-orthogonal outer loop refused from both
    /// the default start and a far one ("did not converge within N outer
    /// passes": its clamped fixed-point steps stalled with the score residual
    /// already at roundoff) are minimised by `opt`'s Newton trust region on
    /// the exact profiled jet. Each fit is a stationary point the Newton
    /// decrement certifies against the jet's own rounding bands, and both
    /// starts reach the same score.
    #[test]
    fn block_orthogonal_fits_the_old_outer_loop_refused_are_certified_minima() {
        for seed in [0u64, 1, 2, 3, 8, 12, 23, 27] {
            let (designs, penalties, y, start) = random_block_orthogonal_case(seed);
            let n = y.nrows();
            let weight = Array1::<f64>::ones(n);
            let prepared =
                prepare_block_orthogonal(&designs, &penalties, weight.view(), y.view()).unwrap();
            let ranks = prepared
                .caches
                .iter()
                .map(|cache| cache.penalty_rank)
                .collect::<Vec<_>>();
            let nullity = prepared
                .caches
                .iter()
                .map(|cache| cache.nullity)
                .sum::<usize>();
            let nu = (n - nullity) as f64;
            let mut scores = Vec::new();
            for init in [None, Some(start.as_slice())] {
                let fit = gaussian_reml_blocks_orthogonal_shared_scale(
                    &designs,
                    &penalties,
                    y.view(),
                    None,
                    init,
                )
                .unwrap_or_else(|error| panic!("seed {seed} from {init:?}: {error}"));
                let jet = block_orthogonal_profile_jet(
                    &prepared,
                    fit.log_lambdas.view(),
                    &ranks,
                    nu,
                    y.ncols(),
                )
                .unwrap()
                .sample;
                let verdict = opt::newton_decrement_verdict(
                    jet.hessian.as_ref().unwrap(),
                    &jet.gradient,
                    None,
                    jet.decrement_bands.as_ref().unwrap(),
                );
                assert!(
                    verdict.is_certified(),
                    "seed {seed} from {init:?}: {:?} is not certified: {verdict:?}",
                    fit.log_lambdas
                );
                scores.push(fit.reml_score);
            }
            assert!(
                (scores[0] - scores[1]).abs() <= 1e-9 * (1.0 + scores[0].abs()),
                "seed {seed}: the two starts reach scores {scores:?}"
            );
        }
    }

    #[test]
    fn block_orthogonal_profile_hessian_matches_the_profiled_objective() {
        let grams = [
            array![[3.0, 0.4], [0.4, 2.0]],
            array![[2.5, -0.2], [-0.2, 1.8]],
        ];
        let rhs = [
            array![[1.2, -0.3], [0.6, 0.9]],
            array![[0.5, 0.8], [-0.4, 0.7]],
        ];
        let penalties = [
            array![[1.0, 0.2], [0.2, 0.8]],
            array![[0.9, -0.1], [-0.1, 1.1]],
        ];
        let ranks = [2_usize, 2_usize];
        let ywy = array![8.0, 9.0];
        let nu = 7.0;
        let rhos = array![0.37, -0.21];
        let parts = (0..2)
            .map(|block| {
                block_orthogonal_parts_from_gram(&grams[block], &rhs[block], &penalties[block])
            })
            .collect::<Vec<_>>();
        // The unpenalized residual these algebraic blocks leave of `ywy`.
        let mut unpenalized_residual = ywy.clone();
        for (_, _, energy) in &parts {
            unpenalized_residual -= energy;
        }
        // The reference objective forms `q` by its definition, `ywy − Σ rhsᵀβ`.
        let profile_value = |candidate_rhos: ArrayView1<'_, f64>| {
            let evals = (0..2)
                .map(|block| {
                    block_orthogonal_eval(&parts[block].0, &parts[block].1, candidate_rhos[block])
                        .unwrap()
                })
                .collect::<Vec<_>>();
            let mut q = ywy.clone();
            for (block, eval) in evals.iter().enumerate() {
                q -= &(&rhs[block] * &eval.beta).sum_axis(Axis(0));
            }
            let determinant_term = evals
                .iter()
                .enumerate()
                .map(|(block, eval)| eval.logdet - ranks[block] as f64 * candidate_rhos[block])
                .sum::<f64>();
            0.5 * 2.0 * determinant_term + 0.5 * nu * q.iter().map(|value| value.ln()).sum::<f64>()
        };
        let evals = (0..2)
            .map(|block| {
                block_orthogonal_eval(&parts[block].0, &parts[block].1, rhos[block]).unwrap()
            })
            .collect::<Vec<_>>();
        let scale =
            block_orthogonal_conditional_scale(&evals, unpenalized_residual.view(), nu).unwrap();
        let analytic =
            block_orthogonal_profile_hessian(&evals, scale.view(), nu)
                .unwrap();
        let step = 1.0e-4;
        let center = profile_value(rhos.view());
        let mut numerical = Array2::<f64>::zeros((2, 2));
        for coordinate in 0..2 {
            let mut plus = rhos.clone();
            let mut minus = rhos.clone();
            plus[coordinate] += step;
            minus[coordinate] -= step;
            numerical[[coordinate, coordinate]] = (profile_value(plus.view()) - 2.0 * center
                + profile_value(minus.view()))
                / (step * step);
        }
        let mut plus_plus = rhos.clone();
        let mut plus_minus = rhos.clone();
        let mut minus_plus = rhos.clone();
        let mut minus_minus = rhos.clone();
        plus_plus[0] += step;
        plus_plus[1] += step;
        plus_minus[0] += step;
        plus_minus[1] -= step;
        minus_plus[0] -= step;
        minus_plus[1] += step;
        minus_minus[0] -= step;
        minus_minus[1] -= step;
        let cross = (profile_value(plus_plus.view())
            - profile_value(plus_minus.view())
            - profile_value(minus_plus.view())
            + profile_value(minus_minus.view()))
            / (4.0 * step * step);
        numerical[[0, 1]] = cross;
        numerical[[1, 0]] = cross;
        for row in 0..2 {
            for col in 0..2 {
                assert!(
                    (analytic[[row, col]] - numerical[[row, col]]).abs()
                        <= 2.0e-6 * analytic[[row, col]].abs().max(1.0),
                    "profile Hessian ({row}, {col}) analytic {:.12e} != numerical {:.12e}",
                    analytic[[row, col]],
                    numerical[[row, col]]
                );
            }
        }
    }

    #[test]
    fn block_orthogonal_shared_scale_fit_carries_a_score_certificate() {
        // Two mutually orthogonal ±1 blocks (Hadamard columns) with full-rank
        // penalties. A minted fit must satisfy the joint first-order REML
        // score certificate at its own returned iterate — re-derived here from
        // the same production primitives the solver certifies with, so a
        // regression that lets an iteration cap select the estimator fails.
        let c0 = [1.0_f64; 8];
        let c1 = [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0];
        let c2 = [1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0];
        let c3 = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
        let mut d1 = Array2::<f64>::zeros((8, 2));
        let mut d2 = Array2::<f64>::zeros((8, 2));
        for i in 0..8 {
            d1[[i, 0]] = c0[i];
            d1[[i, 1]] = c1[i];
            d2[[i, 0]] = c2[i];
            d2[[i, 1]] = c3[i];
        }
        let penalties = vec![Array2::<f64>::eye(2), Array2::<f64>::eye(2)];
        let bumps = [0.03, -0.05, 0.02, 0.01, -0.02, 0.04, -0.01, -0.02];
        let mut y = Array2::<f64>::zeros((8, 1));
        for i in 0..8 {
            y[[i, 0]] = c0[i] + 0.5 * c1[i] + 0.25 * c2[i] + bumps[i];
        }

        let result = gaussian_reml_blocks_orthogonal_shared_scale(
            &[d1.clone(), d2.clone()],
            &penalties,
            y.view(),
            None,
            None,
        )
        .expect("well-posed orthogonal-block fit must certify and mint");

        let weight = Array1::<f64>::ones(8);
        // Full-rank penalties: zero total nullity, so nu = n.
        let nu = 8.0_f64;
        let canonical_penalties = penalties
            .iter()
            .map(|penalty| canonicalize_penalty(penalty.view()))
            .collect::<Vec<_>>();
        let prepared = prepare_block_orthogonal(
            &[d1.clone(), d2.clone()],
            &canonical_penalties,
            weight.view(),
            y.view(),
        )
        .expect("the orthogonal blocks factor");
        let jet = block_orthogonal_profile_jet(&prepared, result.log_lambdas.view(), &[2, 2], nu, 1)
            .expect("profiled jet at the minted rho");
        let verdict = opt::newton_decrement_verdict(
            jet.sample.hessian.as_ref().expect("exact Hessian"),
            &jet.sample.gradient,
            None,
            jet.sample.decrement_bands.as_ref().expect("rounding bands"),
        );
        assert!(
            verdict.is_certified(),
            "minted fit is not a certified stationary point of the profiled REML: {verdict:?}"
        );

        // The certificate is a property of the objective, not of the path: every
        // seed mints the same smoothing parameters and score.
        for seed in [[-12.0, 9.0], [7.5, -6.0], [15.0, 15.0]] {
            let reseeded = gaussian_reml_blocks_orthogonal_shared_scale(
                &[d1.clone(), d2.clone()],
                &penalties,
                y.view(),
                None,
                Some(&seed),
            )
            .expect("every seed reaches the certified optimum");
            for block in 0..2 {
                assert!(
                    (reseeded.log_lambdas[block] - result.log_lambdas[block]).abs() <= 1e-6,
                    "seed {seed:?} block {block}: rho {} vs {}",
                    reseeded.log_lambdas[block],
                    result.log_lambdas[block]
                );
            }
            assert!(
                (reseeded.reml_score - result.reml_score).abs()
                    <= 1e-12 * (1.0 + result.reml_score.abs())
            );
        }
    }

    #[test]
    fn block_orthogonal_solver_rejects_cross_block_signal() {
        let first = array![[1.0], [1.0], [1.0], [1.0], [1.0], [1.0]];
        let second = array![[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]];
        let penalties = vec![Array2::<f64>::eye(1), Array2::<f64>::eye(1)];
        let y = array![[0.2], [0.8], [1.7], [3.1], [3.9], [5.2]];
        let err = gaussian_reml_blocks_orthogonal_shared_scale(
            &[first, second],
            &penalties,
            y.view(),
            None,
            None,
        )
        .unwrap_err();
        assert!(
            matches!(&err, EstimationError::InvalidInput(_)),
            "nonorthogonal blocks must fail the decomposed-objective contract: {err}"
        );
        assert!(err.to_string().contains("weighted cross-product"));
    }

    /// #2280: the block-orthogonal profiled residual `q` resolves a residual its
    /// defining subtraction `ywy − Σ_b rhs_bᵀ·(G_b + λ_bS_b)⁻¹·rhs_b` loses.
    ///
    /// Probe job 1162960's worst shape: two W-orthogonal blocks `U_b·Σ·Vᵀ` over
    /// disjoint DCT-IV columns, a planted component `ρ·e` outside both, and the
    /// response on every singular direction (`y = U·1 + ρ·e`), so the unpenalized
    /// coefficients grow like `1/σ_min`. At `λ = e⁻⁶⁰` the penalized part stays far
    /// below the planted residual.
    ///
    /// The reference is independent of both routes. One SVD `X = U·Σ·Vᵀ` of the
    /// concatenated design diagonalizes the joint problem under `S = I` in both blocks
    /// at one `λ`, so `q = ‖y − U·Uᵀy‖² + Σ_k (u_kᵀy)²·λ/(σ_k² + λ)`.
    ///
    /// The band is the least-squares residual band of
    /// `the_unpenalized_residual_survives_a_condition_number_of_1e12_2280`: a backward
    /// error `γ` on the design and response moves `‖r‖²` by `2‖r‖·γ·(‖X‖_F·‖β‖ + ‖y‖)`
    /// at first order, and by `γ·κ·‖r‖` inside the column space at second order. The
    /// penalized part adds `u_max` times the rotation's `2γ·(1 + √p)·‖y‖²`. Both routes
    /// carry the band, so their difference is allowed it twice.
    #[test]
    fn the_block_orthogonal_profiled_residual_survives_a_response_on_the_smallest_directions_2280()
    {
        let n = 40usize;
        let p_block = 4usize;
        let p = 2 * p_block;
        let residual_norm = 1.0e-4;
        let planted = residual_norm * residual_norm;
        let rho = -60.0_f64;
        let lambda = rho.exp();
        let dct = |size: usize, row: usize, col: usize| {
            (2.0 / size as f64).sqrt()
                * (std::f64::consts::PI * (row as f64 + 0.5) * (col as f64 + 0.5) / size as f64)
                    .cos()
        };
        let weight = Array1::<f64>::ones(n);
        let penalties = [Array2::<f64>::eye(p_block), Array2::<f64>::eye(p_block)];
        for exponent in [6.0_f64, 8.0] {
            let singular: Vec<f64> = (0..p_block)
                .map(|k| 10.0_f64.powf(-exponent * k as f64 / (p_block - 1) as f64))
                .collect();
            let block = |offset: usize| {
                Array2::from_shape_fn((n, p_block), |(row, col)| {
                    (0..p_block)
                        .map(|k| dct(n, row, offset + k) * singular[k] * dct(p_block, col, k))
                        .sum::<f64>()
                })
            };
            let designs = [block(0), block(p_block)];
            let y = Array2::from_shape_fn((n, 1), |(row, _)| {
                (0..p).map(|k| dct(n, row, k)).sum::<f64>() + residual_norm * dct(n, row, p)
            });
            let y_norm = y.iter().map(|value| value * value).sum::<f64>().sqrt();

            let mut concatenated = Array2::<f64>::zeros((n, p));
            concatenated.slice_mut(s![.., 0..p_block]).assign(&designs[0]);
            concatenated.slice_mut(s![.., p_block..p]).assign(&designs[1]);
            let (u, sigma, _) = concatenated.svd(true, false).expect("design SVD");
            let u = u.expect("left singular vectors");
            let basis = u.slice(s![.., 0..p]).to_owned();
            let coordinates = basis.t().dot(&y);
            let svd_residual = (&y - &basis.dot(&coordinates))
                .iter()
                .map(|value| value * value)
                .sum::<f64>();
            let svd_penalized = (0..p)
                .map(|k| coordinates[[k, 0]].powi(2) * lambda / (sigma[k] * sigma[k] + lambda))
                .sum::<f64>();
            let reference = svd_residual + svd_penalized;

            // The defining subtraction, through a Cholesky factor of each explicit Gram.
            let ywy = y.iter().map(|value| value * value).sum::<f64>();
            let mut explained = 0.0_f64;
            for design in &designs {
                let gram = dense_xt_diag_x(design.view(), weight.view());
                let rhs = dense_xt_diag_y(design.view(), weight.view(), y.view());
                let ridge = Array2::<f64>::eye(p_block) * lambda;
                let hessian = canonicalize_penalty((&gram + &ridge).view());
                let lower =
                    gaussian_reml_cholesky_lower(hessian).expect("the block Hessian factors");
                let forward = solve_lower_triangular_matrix(&lower, &rhs).unwrap();
                let beta = solve_upper_triangular_matrix(&lower.t().to_owned(), &forward).unwrap();
                explained += (&rhs * &beta).sum();
            }
            let subtraction = ywy - explained;

            let prepared = prepare_block_orthogonal(&designs, &penalties, weight.view(), y.view())
                .expect("the orthogonal blocks factor");
            let evals = (0..2)
                .map(|block| {
                    block_orthogonal_eval(
                        &prepared.caches[block],
                        &prepared.projected_rhs[block],
                        rho,
                    )
                    .expect("block eval")
                })
                .collect::<Vec<_>>();
            let profiled =
                block_orthogonal_profiled_residual(&evals, prepared.unpenalized_residual.view())[0];

            let sigma_max = sigma.iter().copied().fold(0.0_f64, f64::max);
            let sigma_min = sigma.iter().copied().fold(f64::INFINITY, f64::min);
            let design_frobenius = sigma.iter().map(|value| value * value).sum::<f64>().sqrt();
            // `‖β‖` of the unpenalized least-squares coefficients, `‖Σ⁻¹·Uᵀy‖`.
            let beta_norm = (0..p)
                .map(|k| (coordinates[[k, 0]] / sigma[k]).powi(2))
                .sum::<f64>()
                .sqrt();
            let gamma = accumulation_growth(n * p);
            let residual_scale = svd_residual.sqrt();
            let along = gamma * (design_frobenius * beta_norm + y_norm);
            let first_order = 2.0 * along * residual_scale;
            let second_order = (gamma * (sigma_max / sigma_min) * residual_scale + along).powi(2);
            let largest_mode = lambda / (sigma_min * sigma_min);
            let u_max = largest_mode / (1.0 + largest_mode);
            let penalized_band =
                u_max * 2.0 * gamma * (1.0 + (p as f64).sqrt()) * y_norm * y_norm;
            let band = 2.0 * (first_order + second_order + penalized_band);
            println!(
                "[2280-block-residual] block_condition=1e{exponent} planted={planted:.9e} \
                 svd={svd_residual:.9e} reference={reference:.9e} profiled={profiled:.9e} \
                 subtraction={subtraction:.9e} band={band:.3e}"
            );

            assert!(
                band < planted,
                "the band {band:.3e} must resolve the planted residual {planted:.9e}, or a match \
                 inside it proves nothing"
            );
            assert!(
                (svd_residual - planted).abs() <= band,
                "the SVD instrument must recover the planted residual {planted:.9e}: got \
                 {svd_residual:.9e} (band {band:.3e})"
            );
            assert!(
                (subtraction - reference).abs() > planted,
                "REGIME: at block condition 1e{exponent} the subtraction {subtraction:.9e} must \
                 miss the reference {reference:.9e} by more than the planted residual, or this \
                 fixture does not reach the defect"
            );
            assert!(
                (profiled - reference).abs() <= band,
                "the profiled residual {profiled:.9e} must match the reference {reference:.9e} \
                 within the band {band:.3e} at block condition 1e{exponent}"
            );
        }
    }

    #[test]
    fn multi_output_duplicate_columns_match_scalar_fit() {
        let x = array![
            [1.0, -1.0],
            [1.0, -0.5],
            [1.0, 0.0],
            [1.0, 0.5],
            [1.0, 1.0],
            [1.0, 1.5],
        ];
        let y1 = array![0.5, 0.2, 0.0, 0.3, 1.1, 2.0];
        let y = Array2::from_shape_fn(
            (y1.len(), 2),
            |(i, j)| if j == 0 { y1[i] } else { 2.0 * y1[i] },
        );
        let penalty = array![[0.0, 0.0], [0.0, 1.0]];

        let scalar =
            gaussian_reml_closed_form(x.view(), y1.view(), penalty.view(), None, Some(0.0))
                .expect("scalar Gaussian REML fit");
        let multi =
            gaussian_reml_multi_closed_form(x.view(), y.view(), penalty.view(), None, Some(0.0))
                .expect("multi-output Gaussian REML fit");

        assert!((multi.rho - scalar.rho).abs() <= 1.0e-8);
        for i in 0..x.ncols() {
            assert!((multi.coefficients[[i, 0]] - scalar.coefficients[i]).abs() <= 1.0e-8);
            assert!((multi.coefficients[[i, 1]] - 2.0 * scalar.coefficients[i]).abs() <= 1.0e-8);
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum ForwardScalar {
        Lambda,
        RemlScore,
        Coefficient(usize, usize),
        Fitted(usize, usize),
        Edf,
    }

    fn finite_difference_design() -> Array2<f64> {
        Array2::from_shape_fn((20, 5), |(row, col)| {
            let t = (row as f64 - 9.5) / 10.0;
            match col {
                0 => 1.0,
                1 => t,
                2 => 0.5 * (3.0 * t * t - 1.0),
                3 => 0.5 * (5.0 * t * t * t - 3.0 * t),
                4 => (35.0 * t.powi(4) - 30.0 * t * t + 3.0) / 8.0,
                _ => unreachable!(),
            }
        })
    }

    fn finite_difference_response(outputs: usize) -> Array2<f64> {
        // The truth must NOT lie (essentially) in span(X). The 5-column design
        // is Legendre P_0..P_4, so a low-order polynomial + low-frequency sin
        // would be fit to near machine precision — driving σ² → 0, dp → 0,
        // and ∂score/∂y ≈ ν w r / dp → ∞. Central finite differences with
        // Richardson extrapolation cannot resolve such steep, highly-nonlinear
        // surfaces at 1e-6 relative because the truncation term scales with
        // f^(5)(y), which explodes in that regime. The high-frequency sin
        // below is well outside span(P_0..P_4) on t ∈ [-0.95, 0.95], leaving
        // a genuine residual (σ² ≈ 1e-3) and an interior REML optimum
        // (ρ ≈ -3) at which the analytic-vs-FD comparison is meaningful.
        Array2::from_shape_fn((20, outputs), |(row, output)| {
            let t = (row as f64 - 9.5) / 10.0;
            let phase = output as f64 + 1.0;
            0.2 + 0.25 * phase * t - 0.12 * t * t
                + (0.08 + 0.03 * phase) * (1.1 * t + 0.3 * phase).sin()
                + 0.05 * (7.0 * t + 0.5 * phase).sin()
        })
    }

    fn finite_difference_penalty() -> Array2<f64> {
        Array2::from_diag(&array![0.0, 0.8, 1.2, 1.7, 2.3])
    }

    fn finite_difference_weights() -> Array1<f64> {
        Array1::from_shape_fn(20, |row| {
            let t = (row as f64 - 9.5) / 10.0;
            1.0 + 0.025 * (1.1 * t).sin() + 0.01 * t
        })
    }

    /// Fallible forward-scalar probe. Returns `None` when the closed-form fit
    /// rejects the inputs — the relevant case being a penalty perturbation that
    /// pushes `S` out of the PSD cone (a single-entry central bump on a
    /// null-direction entry drives one eigenvalue slightly negative). Such a
    /// point has no well-defined REML objective, so the caller skips it rather
    /// than panicking.
    fn one_hot_objective_try(
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
        penalty: ArrayView2<'_, f64>,
        weights: ArrayView1<'_, f64>,
        target: ForwardScalar,
    ) -> Option<f64> {
        let fit = gaussian_reml_multi_closed_form_with_cache(
            x,
            y,
            penalty,
            Some(weights),
            Some(0.85),
            None,
        )
        .ok()?;
        Some(match target {
            ForwardScalar::Lambda => fit.lambda,
            ForwardScalar::RemlScore => fit.reml_score,
            ForwardScalar::Coefficient(row, col) => fit.coefficients[[row, col]],
            ForwardScalar::Fitted(row, col) => fit.fitted[[row, col]],
            ForwardScalar::Edf => fit.edf,
        })
    }

    fn one_hot_objective(
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
        penalty: ArrayView2<'_, f64>,
        weights: ArrayView1<'_, f64>,
        target: ForwardScalar,
    ) -> f64 {
        one_hot_objective_try(x, y, penalty, weights, target)
            .expect("finite-difference forward fit")
    }

    fn one_hot_backward(
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
        penalty: ArrayView2<'_, f64>,
        weights: ArrayView1<'_, f64>,
        target: ForwardScalar,
    ) -> GaussianRemlBackwardResult {
        let mut grad_coefficients = Array2::<f64>::zeros((x.ncols(), y.ncols()));
        let mut grad_fitted = Array2::<f64>::zeros(y.dim());
        let (grad_lambda, grad_score, grad_edf, coefficient_upstream, fitted_upstream) =
            match target {
                ForwardScalar::Lambda => (1.0, 0.0, 0.0, None, None),
                ForwardScalar::RemlScore => (0.0, 1.0, 0.0, None, None),
                ForwardScalar::Coefficient(row, col) => {
                    grad_coefficients[[row, col]] = 1.0;
                    (0.0, 0.0, 0.0, Some(grad_coefficients.view()), None)
                }
                ForwardScalar::Fitted(row, col) => {
                    grad_fitted[[row, col]] = 1.0;
                    (0.0, 0.0, 0.0, None, Some(grad_fitted.view()))
                }
                ForwardScalar::Edf => (0.0, 0.0, 1.0, None, None),
            };
        gaussian_reml_multi_closed_form_backward(
            x,
            y,
            penalty,
            Some(weights),
            Some(0.85),
            grad_lambda,
            coefficient_upstream,
            fitted_upstream,
            grad_score,
            grad_edf,
        )
        .expect("analytic backward VJP")
    }

    fn assert_fd_close(label: &str, analytic: f64, finite_difference: f64) {
        let rel_tol = 1.0e-6_f64;
        let abs_tol = 1.0e-6_f64;
        let tol = abs_tol.max(rel_tol * analytic.abs().max(finite_difference.abs()));
        let diff = (analytic - finite_difference).abs();
        assert!(
            diff <= tol,
            "{label}: analytic={analytic:.12e}, finite_difference={finite_difference:.12e}, diff={diff:.3e}, tol={tol:.3e}"
        );
    }

    fn adaptive_central_difference(mut eval: impl FnMut(f64) -> f64) -> f64 {
        let steps: [f64; 5] = [1.0e-3, 5.0e-4, 2.5e-4, 1.25e-4, 6.25e-5];
        let mut best = f64::NAN;
        let mut best_delta = f64::INFINITY;
        let mut previous: Option<f64> = None;
        for h in steps {
            let d1 = (eval(h) - eval(-h)) / (2.0 * h);
            let half_h = 0.5 * h;
            let d2 = (eval(half_h) - eval(-half_h)) / (2.0 * half_h);
            let estimate: f64 = d2 + (d2 - d1) / 3.0;
            if let Some(prev) = previous {
                let delta = (estimate - prev).abs();
                if delta < best_delta {
                    best_delta = delta;
                    best = estimate;
                }
            } else {
                best = estimate;
            }
            previous = Some(estimate);
        }
        best
    }

    fn assert_backward_matches_forward_finite_difference(outputs: usize) {
        let x = finite_difference_design();
        let y = finite_difference_response(outputs);
        let penalty = finite_difference_penalty();
        let weights = finite_difference_weights();
        let targets = [
            ForwardScalar::Lambda,
            ForwardScalar::RemlScore,
            ForwardScalar::Coefficient(3, outputs - 1),
            ForwardScalar::Fitted(12, outputs - 1),
            ForwardScalar::Edf,
        ];
        for target in targets {
            let backward =
                one_hot_backward(x.view(), y.view(), penalty.view(), weights.view(), target);

            for row in 0..x.nrows() {
                for col in 0..x.ncols() {
                    let eval = |delta: f64| {
                        let mut candidate = x.clone();
                        candidate[[row, col]] += delta;
                        one_hot_objective(
                            candidate.view(),
                            y.view(),
                            penalty.view(),
                            weights.view(),
                            target,
                        )
                    };
                    let fd = adaptive_central_difference(eval);
                    assert_fd_close(
                        &format!("target={target:?} x[{row},{col}]"),
                        backward.grad_x[[row, col]],
                        fd,
                    );
                }
            }

            for row in 0..y.nrows() {
                for col in 0..y.ncols() {
                    let eval = |delta: f64| {
                        let mut candidate = y.clone();
                        candidate[[row, col]] += delta;
                        one_hot_objective(
                            x.view(),
                            candidate.view(),
                            penalty.view(),
                            weights.view(),
                            target,
                        )
                    };
                    let fd = adaptive_central_difference(eval);
                    assert_fd_close(
                        &format!("target={target:?} y[{row},{col}]"),
                        backward.grad_y[[row, col]],
                        fd,
                    );
                }
            }

            for row in 0..weights.len() {
                let eval = |delta: f64| {
                    let mut candidate = weights.clone();
                    candidate[row] += delta;
                    one_hot_objective(x.view(), y.view(), penalty.view(), candidate.view(), target)
                };
                let fd = adaptive_central_difference(eval);
                assert_fd_close(
                    &format!("target={target:?} weights[{row}]"),
                    backward.grad_weights[row],
                    fd,
                );
            }

            // ∂L/∂S over the RANGE-SPACE penalty entries. The REML objective
            // carries −½d·log|S|₊ (the pseudo-determinant over the NONZERO
            // eigenvalues), so ∂L/∂S is only a finite, FD-verifiable derivative
            // where a central ±h bump keeps S inside the PSD cone WITHOUT
            // changing its rank. A single-entry bump touching the null
            // direction violates both: the −h side drives an eigenvalue
            // slightly negative (leaves the cone → fit Err) and the +h side
            // turns the zero eigenvalue into a tiny positive one that joins
            // log|S|₊ as a −log(ε) term (a rank-change discontinuity in L).
            // The null-direction component of the analytic S-gradient is a
            // gauge convention for the null space (the L-metric pseudoinverse
            // `penalty_pinv` = L⁻ᵀ T⁺ L⁻¹), validated by algebra/consumer, not
            // FD. So restrict to the strictly-positive diagonal block (both
            // indices in 1..p for the diag([0, 0.8, 1.2, 1.7, 2.3]) fixture,
            // where S_rr > 0 and ±h stays PSD at full rank). The forward
            // consumes only `S_canon = 0.5(S + Sᵀ)` and the backward returns
            // the symmetrized gradient, so a single-entry bump of S[r, c]
            // (asymmetric) compares directly against `grad_penalty[r, c]` =
            // 0.5(G[r, c] + G[c, r]). Defensively, any entry whose largest ±h
            // probe leaves the cone is skipped (cone membership is monotone in
            // |h| here, so probing the largest step suffices).
            let null_index = 0usize; // diag([0.0, ...]) ⇒ coordinate 0 is the null direction.
            let probe_h = 1.0e-3_f64; // matches the largest adaptive_central_difference step.
            for r in 0..penalty.nrows() {
                for c in 0..penalty.ncols() {
                    if r == null_index || c == null_index {
                        continue;
                    }
                    let eval = |delta: f64| {
                        let mut candidate = penalty.clone();
                        candidate[[r, c]] += delta;
                        one_hot_objective(
                            x.view(),
                            y.view(),
                            candidate.view(),
                            weights.view(),
                            target,
                        )
                    };
                    let cone_safe = {
                        let mut s_plus = penalty.clone();
                        let mut s_minus = penalty.clone();
                        s_plus[[r, c]] += probe_h;
                        s_minus[[r, c]] -= probe_h;
                        one_hot_objective_try(
                            x.view(),
                            y.view(),
                            s_plus.view(),
                            weights.view(),
                            target,
                        )
                        .is_some()
                            && one_hot_objective_try(
                                x.view(),
                                y.view(),
                                s_minus.view(),
                                weights.view(),
                                target,
                            )
                            .is_some()
                    };
                    if !cone_safe {
                        continue;
                    }
                    let fd = adaptive_central_difference(eval);
                    assert_fd_close(
                        &format!("target={target:?} penalty[{r},{c}]"),
                        backward.grad_penalty[[r, c]],
                        fd,
                    );
                }
            }
        }
    }

    #[test]
    fn scalar_backward_matches_forward_finite_difference_for_all_x_y_and_weight_entries() {
        assert_backward_matches_forward_finite_difference(1);
    }

    #[test]
    fn multi_output_backward_matches_forward_finite_difference_for_all_x_y_and_weight_entries() {
        assert_backward_matches_forward_finite_difference(3);
    }

    // #3366: an identified model whose weighted Gram `XᵀWX` is singular — more
    // coefficients than rows, or a column the data never see — is resolved
    // exactly through the penalty pencil. These fixtures pin the reduced cache
    // against a dense evaluation of the SAME REML objective on the full,
    // positive-definite `H = XᵀWX + λS`.

    fn wide_design_3366() -> (Array2<f64>, Array2<f64>, Array2<f64>, Array1<f64>) {
        let (n, p) = (9usize, 12usize);
        let x = Array2::from_shape_fn((n, p), |(i, j)| {
            let t = i as f64 / (n - 1) as f64;
            let knot = j as f64 / (p - 1) as f64;
            (-(t - knot).powi(2) / 0.045).exp() + 0.05 * ((i + 2 * j) as f64).sin()
        });
        let y = Array2::from_shape_fn((n, 1), |(i, _)| {
            let t = i as f64 / (n - 1) as f64;
            (2.3 * t).sin() + 0.4 * (11.0 * t + 0.7).sin()
        });
        let w = Array1::from_shape_fn(n, |i| 1.0 + 0.2 * (0.9 * i as f64).cos());
        (x, y, gam_linalg_test_support::coefficient_difference_penalty(p, 2), w)
    }

    fn zero_column_design_3366() -> (Array2<f64>, Array2<f64>, Array2<f64>, Array1<f64>) {
        let n = 24usize;
        let mut x = Array2::from_shape_fn((n, 7), |(i, j)| {
            let t = (i as f64 - 11.5) / 12.0;
            t.powi(j as i32) + 0.03 * ((3 * i + j) as f64).cos()
        });
        x.column_mut(3).fill(0.0);
        let y = Array2::from_shape_fn((n, 1), |(i, _)| {
            let t = (i as f64 - 11.5) / 12.0;
            0.3 + 0.8 * t - 0.5 * t * t + 0.15 * (9.0 * t).sin()
        });
        let w = Array1::from_shape_fn(n, |i| 1.0 + 0.1 * (0.5 * i as f64).sin());
        (x, y, gam_linalg_test_support::coefficient_difference_penalty(7, 2), w)
    }

    struct DenseRemlReference {
        score: f64,
        coefficients: Array1<f64>,
        inverse_hessian: Array2<f64>,
        edf: f64,
    }

    /// The REML objective the evaluator implements, formed directly on the
    /// full `H = XᵀWX + λS` (positive definite for an identified model) and
    /// the penalty pseudo-determinant `log|λS|₊`.
    fn dense_reml_reference(
        x: ArrayView2<'_, f64>,
        y: ArrayView1<'_, f64>,
        penalty: ArrayView2<'_, f64>,
        w: ArrayView1<'_, f64>,
        rho: f64,
    ) -> DenseRemlReference {
        let lambda = rho.exp();
        let xtwx = dense_xt_diag_x(x, w);
        let h = &xtwx + &(penalty.to_owned() * lambda);
        let (h_eig, h_vec) = h.eigh(Side::Lower).expect("dense H eigendecomposition");
        assert!(h_eig.iter().all(|&e| e > 0.0), "fixture H must be positive definite");
        let inverse_hessian =
            h_vec.dot(&Array2::from_diag(&h_eig.mapv(f64::recip))).dot(&h_vec.t());
        let xtwy = x.t().dot(&(&w * &y));
        let coefficients = inverse_hessian.dot(&xtwy);
        let residual = &y - &x.dot(&coefficients);
        let dp = (&w * &residual * &residual).sum()
            + lambda * coefficients.dot(&penalty.dot(&coefficients));
        let (s_eig, _) = penalty.to_owned().eigh(Side::Lower).expect("penalty eigh");
        let s_max = s_eig.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
        let positive: Vec<f64> = s_eig.iter().copied().filter(|&e| e > 1.0e-9 * s_max).collect();
        let logdet_s = positive.iter().map(|e| e.ln()).sum::<f64>() + positive.len() as f64 * rho;
        let n_pos = w.iter().filter(|&&v| v > 0.0).count();
        let nu = (n_pos - (x.ncols() - positive.len())) as f64;
        let logdet_h = h_eig.iter().map(|e| e.ln()).sum::<f64>();
        // The observation measure: a prior weight is a precision, so the
        // Gaussian density carries `−½ Σ log wᵢ` over the rows it counts.
        let log_weights = w.iter().filter(|&&v| v > 0.0).map(|v| v.ln()).sum::<f64>();
        let score = 0.5 * (logdet_h - logdet_s)
            + 0.5 * nu * (1.0 + (2.0 * std::f64::consts::PI * dp / nu).ln())
            - 0.5 * log_weights;
        let edf = (&inverse_hessian * &xtwx).sum();
        DenseRemlReference { score, coefficients, inverse_hessian, edf }
    }

    fn assert_rank_deficient_fit_matches_dense_reference(
        label: &str,
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
        penalty: ArrayView2<'_, f64>,
        w: ArrayView1<'_, f64>,
    ) {
        let fit = gaussian_reml_multi_closed_form(x, y, penalty, Some(w), None)
            .unwrap_or_else(|err| panic!("{label}: identified singular-Gram fit refused: {err}"));
        let p = x.ncols();
        let data_rank = fit.cache.coefficient_basis.ncols();
        assert!(data_rank < p, "{label}: fixture must have a singular Gram");
        assert_eq!(fit.cache.data_null_basis.dim(), (p, p - data_rank), "{label}");

        let dense = dense_reml_reference(x, y.column(0), penalty, w, fit.rho);
        let scale = 1.0 + dense.score.abs();
        assert!(
            (fit.reml_score - dense.score).abs() <= 1.0e-9 * scale,
            "{label}: score {:.15e} vs dense {:.15e}",
            fit.reml_score,
            dense.score
        );
        let beta_scale = dense.coefficients.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
        for j in 0..p {
            assert!(
                (fit.coefficients[[j, 0]] - dense.coefficients[j]).abs() <= 1.0e-8 * beta_scale,
                "{label}: beta[{j}] {:.12e} vs dense {:.12e}",
                fit.coefficients[[j, 0]],
                dense.coefficients[j]
            );
        }
        assert!(
            (fit.edf - dense.edf).abs() <= 1.0e-9 * (1.0 + dense.edf),
            "{label}: edf {} vs dense {}",
            fit.edf,
            dense.edf
        );
        let inverse = fit.cache.inverse_hessian(fit.lambda).expect("cache inverse Hessian");
        let inv_scale = dense.inverse_hessian.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
        for ((i, j), &value) in inverse.indexed_iter() {
            assert!(
                (value - dense.inverse_hessian[[i, j]]).abs() <= 1.0e-9 * inv_scale,
                "{label}: H^-1[{i},{j}] {value:.12e} vs dense {:.12e}",
                dense.inverse_hessian[[i, j]]
            );
        }
        // The selected ρ is the dense objective's stationary point, and the
        // reported ρ-gradient is the dense objective's slope there.
        let dense_slope = adaptive_central_difference(|delta| {
            dense_reml_reference(x, y.column(0), penalty, w, fit.rho + delta).score
        });
        assert_fd_close(&format!("{label}: reml_grad_rho"), fit.reml_grad_rho, dense_slope);
        assert!(dense_slope.abs() <= 1.0e-6, "{label}: dense slope {dense_slope:.3e} at rho-hat");
    }

    #[test]
    fn more_coefficients_than_rows_matches_the_dense_pencil_reml_3366() {
        let (x, y, s, w) = wide_design_3366();
        assert_rank_deficient_fit_matches_dense_reference(
            "p>n",
            x.view(),
            y.view(),
            s.view(),
            w.view(),
        );
    }

    #[test]
    fn a_column_the_data_never_see_matches_the_dense_pencil_reml_3366() {
        let (x, y, s, w) = zero_column_design_3366();
        assert_rank_deficient_fit_matches_dense_reference(
            "zero column",
            x.view(),
            y.view(),
            s.view(),
            w.view(),
        );
    }

    #[test]
    fn a_penalty_blind_to_the_data_null_space_is_still_refused_3366() {
        // The zero column is identified only through the penalty; a penalty
        // that does not touch it leaves that coefficient unidentified.
        let (x, y, _, w) = zero_column_design_3366();
        let mut s = gam_linalg_test_support::coefficient_difference_penalty(7, 2);
        s.row_mut(3).fill(0.0);
        s.column_mut(3).fill(0.0);
        assert!(matches!(
            gaussian_reml_multi_closed_form(x.view(), y.view(), s.view(), Some(w.view()), None),
            Err(EstimationError::ModelIsUnidentified { .. })
        ));
    }

    #[test]
    fn wide_design_backward_matches_forward_finite_difference_3366() {
        // Directional derivatives along dense perturbations of every entry of
        // X, y and the weights at once: `⟨∂f/∂X, V⟩` against the central
        // difference of `f(X + hV)`, so no entry of the VJP escapes the check.
        let (x, y, penalty, weights) = wide_design_3366();
        let x_direction =
            Array2::from_shape_fn(x.dim(), |(i, j)| ((3 * i + 7 * j) as f64 * 0.61).sin());
        let y_direction = Array2::from_shape_fn(y.dim(), |(i, _)| (1.3 * i as f64 + 0.2).cos());
        let w_direction = Array1::from_shape_fn(weights.len(), |i| 0.3 * (0.8 * i as f64).sin());
        let targets = [
            ForwardScalar::Lambda,
            ForwardScalar::RemlScore,
            ForwardScalar::Coefficient(5, 0),
            ForwardScalar::Fitted(4, 0),
            ForwardScalar::Edf,
        ];
        for target in targets {
            let backward =
                one_hot_backward(x.view(), y.view(), penalty.view(), weights.view(), target);
            let fd_x = adaptive_central_difference(|delta| {
                let candidate = &x + &(&x_direction * delta);
                one_hot_objective(candidate.view(), y.view(), penalty.view(), weights.view(), target)
            });
            assert_fd_close(
                &format!("p>n target={target:?} X direction"),
                (&backward.grad_x * &x_direction).sum(),
                fd_x,
            );
            let fd_y = adaptive_central_difference(|delta| {
                let candidate = &y + &(&y_direction * delta);
                one_hot_objective(x.view(), candidate.view(), penalty.view(), weights.view(), target)
            });
            assert_fd_close(
                &format!("p>n target={target:?} y direction"),
                (&backward.grad_y * &y_direction).sum(),
                fd_y,
            );
            let fd_w = adaptive_central_difference(|delta| {
                let candidate = &weights + &(&w_direction * delta);
                one_hot_objective(x.view(), y.view(), penalty.view(), candidate.view(), target)
            });
            assert_fd_close(
                &format!("p>n target={target:?} weight direction"),
                backward.grad_weights.dot(&w_direction),
                fd_w,
            );
        }
    }

    #[test]
    fn backward_vjp_matches_finite_difference() {
        let x = array![
            [1.0, -1.0, 0.2],
            [1.0, -0.3, -0.1],
            [1.0, 0.2, 0.4],
            [1.0, 0.8, 0.1],
            [1.0, 1.4, 0.5],
            [1.0, 2.0, 0.9],
        ];
        let y = array![
            [0.1, -0.2],
            [0.2, 0.1],
            [0.7, 0.0],
            [1.1, 0.3],
            [1.8, 0.9],
            [2.4, 1.4],
        ];
        let weights = array![1.0, 0.9, 1.1, 1.2, 0.8, 1.3];
        let penalty = array![[0.0, 0.0, 0.0], [0.0, 1.0, 0.2], [0.0, 0.2, 1.7]];
        let upstream_coefficients = array![[0.2, -0.1], [0.05, 0.03], [-0.04, 0.07]];
        let upstream_fitted = array![
            [0.01, -0.02],
            [0.03, 0.01],
            [-0.01, 0.02],
            [0.04, -0.03],
            [0.02, 0.05],
            [-0.02, 0.01],
        ];
        let upstream_lambda = 0.17;
        let upstream_score = -0.11;

        let backward = gaussian_reml_multi_closed_form_backward(
            x.view(),
            y.view(),
            penalty.view(),
            Some(weights.view()),
            Some(0.8),
            upstream_lambda,
            Some(upstream_coefficients.view()),
            Some(upstream_fitted.view()),
            upstream_score,
            0.0,
        )
        .expect("backward VJP");

        let objective = |x_eval: &Array2<f64>, y_eval: &Array2<f64>, w_eval: &Array1<f64>| {
            let fit = gaussian_reml_multi_closed_form_with_cache(
                x_eval.view(),
                y_eval.view(),
                penalty.view(),
                Some(w_eval.view()),
                Some(0.8),
                None,
            )
            .expect("fit for objective");
            upstream_lambda * fit.lambda
                + upstream_score * fit.reml_score
                + (&fit.coefficients * &upstream_coefficients).sum()
                + (&fit.fitted * &upstream_fitted).sum()
        };
        let eps = 1.0e-6;
        assert!(objective(&x, &y, &weights).is_finite());

        let mut x_plus = x.clone();
        let mut x_minus = x.clone();
        x_plus[[3, 2]] += eps;
        x_minus[[3, 2]] -= eps;
        let fd_x =
            (objective(&x_plus, &y, &weights) - objective(&x_minus, &y, &weights)) / (2.0 * eps);
        assert!(
            (fd_x - backward.grad_x[[3, 2]]).abs() <= 2.0e-4,
            "grad_x mismatch: analytic={} fd={}",
            backward.grad_x[[3, 2]],
            fd_x
        );

        let mut y_plus = y.clone();
        let mut y_minus = y.clone();
        y_plus[[4, 1]] += eps;
        y_minus[[4, 1]] -= eps;
        let fd_y =
            (objective(&x, &y_plus, &weights) - objective(&x, &y_minus, &weights)) / (2.0 * eps);
        assert!(
            (fd_y - backward.grad_y[[4, 1]]).abs() <= 2.0e-4,
            "grad_y mismatch: analytic={} fd={}",
            backward.grad_y[[4, 1]],
            fd_y
        );

        let mut w_plus = weights.clone();
        let mut w_minus = weights.clone();
        w_plus[2] += eps;
        w_minus[2] -= eps;
        let fd_w = (objective(&x, &y, &w_plus) - objective(&x, &y, &w_minus)) / (2.0 * eps);
        assert!(
            (fd_w - backward.grad_weights[2]).abs() <= 2.0e-4,
            "grad_weight mismatch: analytic={} fd={}",
            backward.grad_weights[2],
            fd_w
        );

        // Combined-seed ∂L/∂S spot-check: perturb individual penalty entries with
        // x/y/w held at base, under mixed (λ, score, β, fitted) seeds. The penalty
        // [[0,0,0],[0,1,0.2],[0,0.2,1.7]] is nullity 1 (coordinate 0 is the null
        // direction); ∂L/∂S is FD-verifiable only on the strictly-positive
        // RANGE block (indices 1,2), where a central ±h bump keeps S PSD at full
        // rank. Null-touching entries (any index 0) are non-FD-verifiable — the
        // −½d·log|S|₊ pseudo-determinant term makes L either cone-leaving or
        // rank-change-discontinuous there (see the exhaustive S loop above). A
        // single-entry asymmetric bump of S[r, c] compares directly to
        // grad_penalty[[r, c]] = 0.5(G[r,c] + G[c,r]), exercising the backward
        // symmetrization.
        let objective_s = |s_eval: &Array2<f64>| {
            let fit = gaussian_reml_multi_closed_form_with_cache(
                x.view(),
                y.view(),
                s_eval.view(),
                Some(weights.view()),
                Some(0.8),
                None,
            )
            .expect("fit for penalty objective");
            upstream_lambda * fit.lambda
                + upstream_score * fit.reml_score
                + (&fit.coefficients * &upstream_coefficients).sum()
                + (&fit.fitted * &upstream_fitted).sum()
        };
        // (1,1) full-rank diagonal; (1,2) pure off-diagonal between two penalized
        // directions; (2,2) full-rank diagonal. All in the strictly-positive
        // range block, so ±h stays PSD at full rank.
        for (r, c) in [(1usize, 1usize), (1, 2), (2, 2)] {
            let mut s_plus = penalty.clone();
            let mut s_minus = penalty.clone();
            s_plus[[r, c]] += eps;
            s_minus[[r, c]] -= eps;
            let fd_s = (objective_s(&s_plus) - objective_s(&s_minus)) / (2.0 * eps);
            assert!(
                (fd_s - backward.grad_penalty[[r, c]]).abs() <= 2.0e-4,
                "grad_penalty[{r},{c}] mismatch: analytic={} fd={}",
                backward.grad_penalty[[r, c]],
                fd_s
            );
        }
    }

    #[test]
    fn batched_eigen_cache_matches_per_fit_build() {
        // Three K=3 problems sharing the same penalty matrix. The batched
        // pipeline must produce caches that are bit-exact identical to what
        // the per-fit `gaussian_reml_eigen_cache_from_xtwx` builder produces,
        // regardless of whether the GPU batched Cholesky kicks in or the
        // helper falls through to per-fit Cholesky.
        let xtwx_a = array![[4.0, 1.0], [1.0, 3.0]];
        let xtwx_b = array![[2.5, -0.5], [-0.5, 1.7]];
        let xtwx_c = array![[7.2, 0.3], [0.3, 5.1]];
        let penalty = array![[0.0, 0.0], [0.0, 1.0]];

        let batched = build_gaussian_reml_eigen_cache_batched(
            vec![xtwx_a.clone(), xtwx_b.clone(), xtwx_c.clone()],
            penalty.view(),
            None,
        );
        assert_eq!(batched.len(), 3);

        for (xtwx, batched_cache) in [&xtwx_a, &xtwx_b, &xtwx_c].into_iter().zip(batched.iter()) {
            let single = gaussian_reml_eigen_cache_from_xtwx(xtwx.clone(), penalty.view(), None)
                .expect("per-fit cache");
            let batched_cache = batched_cache.as_ref().expect("batched cache");
            assert_eq!(batched_cache.penalty_rank, single.penalty_rank);
            assert_eq!(batched_cache.nullity, single.nullity);
            assert_eq!(batched_cache.xtwx_fingerprint, single.xtwx_fingerprint);
            assert_eq!(
                batched_cache.penalty_fingerprint,
                single.penalty_fingerprint
            );
            assert!((batched_cache.logdet_xtwx - single.logdet_xtwx).abs() <= 1.0e-12);
            assert!(
                (batched_cache.logdet_penalty_positive - single.logdet_penalty_positive).abs()
                    <= 1.0e-12
            );
            for (a, b) in batched_cache
                .penalty_eigenvalues
                .iter()
                .zip(single.penalty_eigenvalues.iter())
            {
                assert!((a - b).abs() <= 1.0e-12);
            }
            for ((a, b), _) in batched_cache
                .coefficient_basis
                .iter()
                .zip(single.coefficient_basis.iter())
                .zip(0..)
            {
                assert!((a - b).abs() <= 1.0e-12);
            }
        }
    }

    #[test]
    fn batched_eigen_cache_rejects_singular_gram_instead_of_ridging_it() {
        // #3090: a Gram whose Cholesky fails used to be retried at
        // `X'WX + δI` for a geometric δ schedule, and the cache of that
        // different model came back as `Ok`. Its `logdet_xtwx` is then the log
        // of the invented ridge, not of the data. The Gram-only batched path
        // has no design to rank-reveal, so it must refuse a singular Gram
        // rather than invent a ridge, and its well-posed siblings must be
        // unaffected. (The design-based builder resolves an identified
        // singular Gram exactly through the penalty pencil, #3366; with a
        // penalty that vanishes on null(X) the design is unidentified and it
        // refuses too.)
        let singular = array![[1.0, 1.0], [1.0, 1.0]];
        let regular = array![[4.0, 1.0], [1.0, 3.0]];
        let penalty = array![[0.0, 0.0], [0.0, 1.0]];
        let design = array![[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]];
        let blind_penalty = array![[1.0, 1.0], [1.0, 1.0]];
        assert!(matches!(
            build_gaussian_reml_eigen_cache_with_nullspace_dim(
                design.view(), blind_penalty.view(), None, None,
            ),
            Err(EstimationError::ModelIsUnidentified { .. })
        ));

        let batched = build_gaussian_reml_eigen_cache_batched(
            vec![singular.clone(), regular.clone()],
            penalty.view(),
            None,
        );
        assert_eq!(batched.len(), 2);
        match &batched[0] {
            Err(EstimationError::ModelIsUnidentified { .. }) => {}
            Err(other) => panic!("singular Gram gave the wrong error: {other}"),
            Ok(cache) => panic!(
                "singular Gram produced a cache with logdet_xtwx={:.6e}",
                cache.logdet_xtwx
            ),
        }
        let regular_cache = batched[1].as_ref().expect("regular Gram factors");
        assert!((regular_cache.logdet_xtwx - 11.0_f64.ln()).abs() <= 1.0e-12);
        assert!(matches!(
            gaussian_reml_eigen_cache_from_xtwx(singular, penalty.view(), None),
            Err(EstimationError::ModelIsUnidentified { .. })
        ));
    }

    /// Deterministic linear-congruential generator (Knuth/MMIX constants) so the
    /// enumeration stress tests are fully reproducible — no time/thread seeding.
    struct Lcg(u64);
    impl Lcg {
        fn new(seed: u64) -> Self {
            Lcg(seed)
        }
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        fn unit(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
        }
        fn range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.unit()
        }
    }

    /// Synthetic eigen-cache with identity bases (the enumerator only reads
    /// `penalty_eigenvalues`, `penalty_rank`, `nullity` and the additive logdet
    /// constants), so tests can drive `evaluate_reml_parts` /
    /// `reml_deriv_enclosure` directly from a spectrum.
    fn synthetic_cache(eigs: &[f64]) -> GaussianRemlEigenCache {
        let n = eigs.len();
        // The SAME range/null predicate the cache builder uses to define
        // `penalty_rank` and every consumer uses to read the spectrum (#2740);
        // a fixture that counted its own rank under `δ > 0.0` would hand the
        // objective a sum and an offset populated by two different rules.
        let tolerance = penalty_range_tolerance(ArrayView1::from(eigs));
        let rank = eigs.iter().filter(|&&delta| delta > tolerance).count();
        GaussianRemlEigenCache {
            penalty_eigenvalues: Array1::from(eigs.to_vec()),
            eigenvectors: Array2::eye(n),
            coefficient_basis: Array2::eye(n),
            data_null_basis: Array2::zeros((n, 0)),
            xtwx_fingerprint: 0,
            penalty_fingerprint: 0,
            logdet_xtwx: 0.0,
            logdet_penalty_positive: 0.0,
            penalty_rank: rank,
            nullity: n - rank,
        }
    }

    /// One-mode profiled REML has an analytic stationary point. With
    /// `q = c²`, irreducible residual `r`, residual dof `n`, and `t = λδ`,
    ///
    /// `dp(t) = r + q t/(1+t)` and `V'(rho)=0`
    /// iff `t = r / ((n-1)q-r)`.
    ///
    /// This pins the objective actually implemented here (dispersion profiled
    /// at every rho), not the fixed-sigma surrogate proposed in #2312.
    #[test]
    fn profiled_one_mode_certificate_matches_analytic_root_and_ignores_seed_as_candidate() {
        let delta = 4.0;
        let q = 2.0;
        let irreducible_residual = 3.0;
        let n_effective = 10usize;
        let cache = synthetic_cache(&[delta]);
        let ywy = array![q + irreducible_residual];
        let unpenalized_residual = array![irreducible_residual];
        let projected = array![[q]];
        let eval = |rho: f64| {
            evaluate_reml_parts(
                &cache,
                ywy.view(),
                unpenalized_residual.view(),
                projected.view(),
                n_effective,
                1,
                rho,
            )
        };
        let enclose = |a: f64, b: f64| {
            reml_deriv_enclosure(
                &cache,
                unpenalized_residual.view(),
                projected.view(),
                n_effective,
                1,
                a,
                b,
            )
        };
        let expected_t =
            irreducible_residual / (((n_effective - 1) as f64) * q - irreducible_residual);
        let expected_rho = (expected_t / delta).ln();
        let mut roots = Vec::new();
        // Scoped so the visitor's mutable borrow of `roots` ends before the
        // assertions below read it.
        let selection = {
            let mut collect_root = |root: StationaryRoot, _: &ObjectiveEval| roots.push(root);
            enumerate_and_select_rho(
                &eval,
                &enclose,
                Some(-20.0),
                cache.resolvability_rho_domain(),
                Some(&mut collect_root),
            )
            .expect("profile certificate")
        };

        assert_eq!(roots.len(), 1, "unexpected stationary set");
        assert!(
            roots[0].bracket[0] <= expected_rho && expected_rho <= roots[0].bracket[1],
            "analytic root {expected_rho} outside certified bracket {:?}",
            roots[0].bracket
        );
        assert!(
            (selection.rho - expected_rho).abs()
                <= RHO_BRACKET_RESOLUTION * (1.0 + expected_rho.abs()),
            "selected rho {} differs from analytic profiled root {expected_rho}",
            selection.rho
        );
        assert_ne!(
            selection.rho.to_bits(),
            (-20.0_f64).to_bits(),
            "a nonstationary warm hint must never enter the objective argmin"
        );
    }

    #[test]
    fn unresolved_stationary_structure_is_a_typed_refusal() {
        let eval = |rho: f64| ObjectiveEval {
            cost: rho * rho,
            grad: 2.0 * rho,
            hess: 2.0,
            edf: 0.0,
            // An analytic fixture: its cost is exact by construction.
            cost_roundoff: 0.0,
            hess_roundoff: 0.0,
        };
        // Deliberately uninformative but endpoint-valid enclosures force the
        // resolution-floor branch without an expensive production-depth tree.
        let enclose = |_: f64, _: f64| (Interval::entire(), Interval::entire());
        let error = enumerate_and_select_rho_with_controls(
            eval,
            enclose,
            None,
            ProfileSearchControls {
                lower: -1.0,
                upper: 1.0,
                resolution: 0.25,
                max_depth: 0,
            },
            None,
        )
        .expect_err("ambiguous stationary structure must refuse");
        assert!(matches!(error, EstimationError::RemlDidNotConverge { .. }));
    }

    #[test]
    fn profiled_modal_evaluation_is_finite_beyond_exp_range() {
        let cache = synthetic_cache(&[4.0]);
        let ywy = array![5.0];
        let unpenalized_residual = array![3.0];
        let projected = array![[2.0]];
        for rho in [-1_000.0, 1_000.0] {
            let mode = modal_kernels(rho, 4.0);
            assert!(mode.log_one_plus_t.is_finite());
            assert!(mode.u.is_finite());
            assert!(mode.v.is_finite());
            assert!(mode.w.is_finite());
            assert!(mode.k.is_finite());
            let value = evaluate_reml_parts(
                &cache,
                ywy.view(),
                unpenalized_residual.view(),
                projected.view(),
                10,
                1,
                rho,
            );
            assert!(value.cost.is_finite(), "non-finite cost at rho={rho}");
            assert!(value.grad.is_finite(), "non-finite gradient at rho={rho}");
            assert!(value.hess.is_finite(), "non-finite Hessian at rho={rho}");
        }
    }

    /// The selected representative must have cost no larger than every isolated
    /// stationary representative and both finite-window endpoints.
    #[test]
    fn selected_rho_beats_every_certified_profile_candidate() {
        let mut rng = Lcg::new(0x9911_7733_5522_0044);
        for _case in 0..40 {
            let n_eig = 2 + (rng.next_u64() % 4) as usize;
            let eigs: Vec<f64> = (0..n_eig).map(|_| rng.range(-5.0, 6.0).exp()).collect();
            let cache = synthetic_cache(&eigs);
            let c2: Vec<f64> = (0..n_eig)
                .map(|_| {
                    let v = rng.range(0.0, 2.5);
                    v * v
                })
                .collect();
            let sum_c2: f64 = c2.iter().sum();
            let prs = Array2::from_shape_vec((n_eig, 1), c2).unwrap();
            let residual = rng.range(0.05, 2.0);
            let unpenalized_residual = Array1::from(vec![residual]);
            let ywy = Array1::from(vec![sum_c2 + residual]);
            let n_eff = 80usize;
            let n_out = 1usize;

            let eval = |rho: f64| {
                evaluate_reml_parts(
                    &cache,
                    ywy.view(),
                    unpenalized_residual.view(),
                    prs.view(),
                    n_eff,
                    n_out,
                    rho,
                )
            };
            let enclose = |a: f64, b: f64| {
                reml_deriv_enclosure(
                    &cache,
                    unpenalized_residual.view(),
                    prs.view(),
                    n_eff,
                    n_out,
                    a,
                    b,
                )
            };
            let mut roots = Vec::new();
            let selection = {
                let mut collect_rho =
                    |root: StationaryRoot, _: &ObjectiveEval| roots.push(root.rho);
                enumerate_and_select_rho(
                    &eval,
                    &enclose,
                    None,
                    cache.resolvability_rho_domain(),
                    Some(&mut collect_rho),
                )
                .unwrap()
            };
            let selected = selection.rho;
            let selected_cost = eval(selected).cost;
            let tol = 1.0e-8 * (1.0 + selected_cost.abs());

            for &r in &roots {
                assert!(selected_cost <= eval(r).cost + tol);
            }
            assert!(selected_cost <= eval(gam_problem::LOG_STRENGTH_MIN).cost + tol);
            assert!(selected_cost <= eval(gam_problem::LOG_STRENGTH_MAX).cost + tol);
        }
    }

    #[test]
    fn backward_from_fit_matches_backward_with_refit() {
        // The Task 3 state round-trip in pyffi calls `_from_fit`; that path
        // must be numerically identical to the refitting `_backward` entry
        // when fed the same forward result. This guards the optimization
        // against drift when either path is touched.
        let x = array![[1.0, -0.9], [1.0, -0.4], [1.0, 0.1], [1.0, 0.6], [1.0, 1.1],];
        let y = array![[0.2, -0.1], [0.4, 0.1], [0.7, 0.3], [1.0, 0.5], [1.5, 0.8]];
        let penalty = array![[0.0, 0.0], [0.0, 1.5]];
        let weights = array![1.05, 0.95, 1.01, 0.99, 1.03];

        let refit = gaussian_reml_multi_closed_form_backward(
            x.view(),
            y.view(),
            penalty.view(),
            Some(weights.view()),
            Some(0.85),
            0.2,
            None,
            None,
            -0.1,
            0.0,
        )
        .expect("refit backward");

        let fit = gaussian_reml_multi_closed_form_with_cache(
            x.view(),
            y.view(),
            penalty.view(),
            Some(weights.view()),
            Some(0.85),
            None,
        )
        .expect("forward fit");
        let from_fit = gaussian_reml_multi_closed_form_backward_from_fit(
            x.view(),
            y.view(),
            penalty.view(),
            Some(weights.view()),
            &fit,
            0.2,
            None,
            None,
            -0.1,
            0.0,
        )
        .expect("from_fit backward");

        for (a, b) in refit.grad_x.iter().zip(from_fit.grad_x.iter()) {
            assert!((a - b).abs() <= 1.0e-12);
        }
        for (a, b) in refit.grad_y.iter().zip(from_fit.grad_y.iter()) {
            assert!((a - b).abs() <= 1.0e-12);
        }
        for (a, b) in refit.grad_weights.iter().zip(from_fit.grad_weights.iter()) {
            assert!((a - b).abs() <= 1.0e-12);
        }
    }

    /// Flat outer curvature disables only the implicit smoothing-root channel.
    /// The coefficient solve and the explicit score derivatives remain live;
    /// a batch must differentiate the same function as a scalar call.
    #[test]
    fn backward_preserves_explicit_derivatives_when_rho_curvature_is_flat() {
        // Small, full-rank S with a moderately-conditioned X. The exact
        // numbers don't matter; what matters is that we then force the
        // ill-conditioned gate to fire.
        let x = array![
            [1.0, -1.0, 0.5],
            [1.0, -0.5, 0.2],
            [1.0, 0.0, -0.1],
            [1.0, 0.5, 0.3],
            [1.0, 1.0, 0.8],
            [1.0, 1.5, 1.1],
            [1.0, 2.0, 1.5],
            [1.0, 2.5, 2.0],
            [1.0, 3.0, 2.6],
            [1.0, 3.5, 3.1],
        ];
        let y = array![
            [0.1],
            [0.3],
            [0.4],
            [0.7],
            [1.0],
            [1.5],
            [2.0],
            [2.7],
            [3.3],
            [4.0]
        ];
        // Full-rank S to keep the forward well-posed.
        let penalty = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

        let mut fit =
            gaussian_reml_multi_closed_form(x.view(), y.view(), penalty.view(), None, Some(0.0))
                .expect("forward fit must succeed for well-posed input");
        // Force the ill-conditioned gate to fire by zeroing the REML
        // Hessian w.r.t. rho — this is exactly what happens in production
        // when `λ` saturates to 1e10+ and `d²ℓ/dρ² → 0`.
        fit.reml_hess_rho = 0.0;

        let result = gaussian_reml_multi_closed_form_backward_from_fit(
            x.view(),
            y.view(),
            penalty.view(),
            None,
            &fit,
            // Nonzero upstreams to force the backward to actually try to
            // populate gradients (rather than short-circuit on zero seeds).
            1.0,
            None,
            None,
            1.0,
            1.0,
        )
        .expect("the coefficient Hessian remains positive definite");

        assert_eq!(result.grad_x.dim(), (x.nrows(), x.ncols()));
        assert_eq!(result.grad_y.dim(), (y.nrows(), y.ncols()));
        assert_eq!(result.grad_penalty.dim(), (x.ncols(), x.ncols()));
        assert_eq!(result.grad_weights.dim(), x.nrows());
        for v in result.grad_x.iter() {
            assert!(v.is_finite(), "grad_x must be finite, got {v}");
        }
        for v in result.grad_y.iter() {
            assert!(v.is_finite(), "grad_y must be finite, got {v}");
        }
        for v in result.grad_penalty.iter() {
            assert!(v.is_finite(), "grad_penalty must be finite, got {v}");
        }
        for v in result.grad_weights.iter() {
            assert!(v.is_finite(), "grad_weights must be finite, got {v}");
        }
        assert!(result.grad_y.iter().any(|value| value.abs() > 1e-6));
        let problem = GaussianRemlMultiBackwardProblem {
            x: x.view(),
            y: y.view(),
            weights: None,
            fit: &fit,
            grad_lambda: 1.0,
            grad_coefficients: None,
            grad_fitted: None,
            grad_reml_score: 1.0,
            grad_edf: 1.0,
        };
        let batch = gaussian_reml_multi_closed_form_backward_batch(&[problem], penalty.view());
        let batch = batch[0]
            .as_ref()
            .expect("batch derivative must remain available");
        for (single, batched) in result.grad_y.iter().zip(batch.grad_y.iter()) {
            assert!((single - batched).abs() < 1e-12);
        }
        for (single, batched) in result.grad_x.iter().zip(batch.grad_x.iter()) {
            assert!((single - batched).abs() < 1e-12);
        }
    }
}

/// Vector–Jacobian products of the multi-block per-smooth-λ Gaussian REML
/// forward fit ([`gaussian_reml_blocks_orthogonal_shared_scale`]), back to the
/// design blocks, penalty blocks, response, and weights.
pub struct GaussianRemlBlocksBackwardAnalytic {
    pub grad_designs: Vec<Array2<f64>>,
    pub grad_penalties: Vec<Array2<f64>>,
    pub grad_y: Array2<f64>,
    /// Cotangent on the fixed positive-weight support; excluded rows are zero.
    /// Activating an excluded observation is not a differentiable perturbation.
    pub grad_weights: Array1<f64>,
}

/// Analytic backward for the multi-block per-smooth-λ Gaussian REML forward.
///
/// Computes VJPs of (coefficients, fitted, lambdas, log_lambdas, reml_score,
/// edf) back to (design_blocks, penalty_blocks, y, weights). The VJP is
/// assembled at the converged log-λ vector: fixed-ρ β/fitted/profiled-REML/EDF
/// terms are accumulated first, then the smoothing-parameter sensitivity is
/// routed through the F×F profiled REML score Hessian from the implicit optimum.
/// Pairs with the forward [`gaussian_reml_blocks_orthogonal_shared_scale`].
pub fn gaussian_reml_fit_blocks_backward_analytic(
    designs: &[Array2<f64>],
    penalties_raw: &[Array2<f64>],
    y: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    rhos: &[f64],
    grad_coefficients: Option<ArrayView2<'_, f64>>,
    grad_fitted: Option<ArrayView2<'_, f64>>,
    grad_lambdas: Option<ArrayView1<'_, f64>>,
    grad_log_lambdas: Option<ArrayView1<'_, f64>>,
    grad_reml_score: f64,
    grad_edf: Option<ArrayView1<'_, f64>>,
) -> Result<GaussianRemlBlocksBackwardAnalytic, EstimationError> {
    let n = y.len();
    let f_blocks = designs.len();
    if f_blocks == 0 || penalties_raw.len() != f_blocks {
        return Err(EstimationError::InvalidInput(format!(
            "gaussian_reml_fit_blocks_backward requires equal non-zero design and penalty \
             block counts; got designs={}, penalties={}",
            f_blocks,
            penalties_raw.len()
        )));
    }
    let mut offsets = Vec::with_capacity(f_blocks + 1);
    let mut cursor = 0_usize;
    offsets.push(cursor);
    for (block, design) in designs.iter().enumerate() {
        if design.nrows() != n {
            return Err(EstimationError::InvalidInput(format!(
                "designs[{block}] has {} rows, expected {n}",
                design.nrows()
            )));
        }
        if penalties_raw[block].dim() != (design.ncols(), design.ncols()) {
            return Err(EstimationError::InvalidInput(format!(
                "penalties[{block}] has shape {}x{}, expected {}x{}",
                penalties_raw[block].nrows(),
                penalties_raw[block].ncols(),
                design.ncols(),
                design.ncols()
            )));
        }
        cursor += design.ncols();
        offsets.push(cursor);
    }
    // The fold's running total IS the last offset, so there is nothing to
    // re-read and no emptiness to assert.
    let p_total = cursor;
    if n == 0 || p_total == 0 {
        return Err(EstimationError::InvalidInput(
            "gaussian_reml_fit_blocks_backward requires non-empty rows and at least one coefficient column"
                .to_string(),
        ));
    }

    if rhos.len() != f_blocks {
        return Err(EstimationError::InvalidInput(format!(
            "log_lambdas length mismatch: expected {f_blocks}, got {}",
            rhos.len()
        )));
    }
    if let Some(gc) = grad_coefficients {
        if gc.dim() != (p_total, 1) {
            return Err(EstimationError::InvalidInput(format!(
                "grad_coefficients shape mismatch: expected {}x1, got {}x{}",
                p_total,
                gc.nrows(),
                gc.ncols()
            )));
        }
    }
    if let Some(gf) = grad_fitted {
        if gf.dim() != (n, 1) {
            return Err(EstimationError::InvalidInput(format!(
                "grad_fitted shape mismatch: expected {}x1, got {}x{}",
                n,
                gf.nrows(),
                gf.ncols()
            )));
        }
    }
    if !grad_reml_score.is_finite() {
        return Err(EstimationError::InvalidInput(format!(
            "grad_reml_score must be finite; got {grad_reml_score}"
        )));
    }
    if let Some(vec) = grad_lambdas {
        if vec.len() != f_blocks {
            return Err(EstimationError::InvalidInput(format!(
                "grad_lambdas length mismatch: expected {f_blocks}, got {}",
                vec.len()
            )));
        }
    }
    if let Some(vec) = grad_log_lambdas {
        if vec.len() != f_blocks {
            return Err(EstimationError::InvalidInput(format!(
                "grad_log_lambdas length mismatch: expected {f_blocks}, got {}",
                vec.len()
            )));
        }
    }
    if let Some(vec) = grad_edf {
        if vec.len() != f_blocks {
            return Err(EstimationError::InvalidInput(format!(
                "grad_edf length mismatch: expected {f_blocks}, got {}",
                vec.len()
            )));
        }
    }
    if let Some(gc) = grad_coefficients {
        if let Some(((row, col), value)) = gc.indexed_iter().find(|(_, value)| !value.is_finite()) {
            return Err(EstimationError::InvalidInput(format!(
                "grad_coefficients[{row},{col}] must be finite; got {value}"
            )));
        }
    }
    if let Some(gf) = grad_fitted {
        if let Some(((row, col), value)) = gf.indexed_iter().find(|(_, value)| !value.is_finite()) {
            return Err(EstimationError::InvalidInput(format!(
                "grad_fitted[{row},{col}] must be finite; got {value}"
            )));
        }
    }
    if let Some(vec) = grad_lambdas {
        if let Some((block, value)) = vec.iter().enumerate().find(|(_, value)| !value.is_finite()) {
            return Err(EstimationError::InvalidInput(format!(
                "grad_lambdas[{block}] must be finite; got {value}"
            )));
        }
    }
    if let Some(vec) = grad_log_lambdas {
        if let Some((block, value)) = vec.iter().enumerate().find(|(_, value)| !value.is_finite()) {
            return Err(EstimationError::InvalidInput(format!(
                "grad_log_lambdas[{block}] must be finite; got {value}"
            )));
        }
    }
    if let Some(vec) = grad_edf {
        if let Some((block, value)) = vec.iter().enumerate().find(|(_, value)| !value.is_finite()) {
            return Err(EstimationError::InvalidInput(format!(
                "grad_edf[{block}] must be finite; got {value}"
            )));
        }
    }
    for (block, design) in designs.iter().enumerate() {
        if let Some(((row, col), value)) =
            design.indexed_iter().find(|(_, value)| !value.is_finite())
        {
            return Err(EstimationError::InvalidInput(format!(
                "designs[{block}][{row},{col}] must be finite; got {value}"
            )));
        }
    }
    for (block, penalty) in penalties_raw.iter().enumerate() {
        if let Some(((row, col), value)) =
            penalty.indexed_iter().find(|(_, value)| !value.is_finite())
        {
            return Err(EstimationError::InvalidInput(format!(
                "penalties[{block}][{row},{col}] must be finite; got {value}"
            )));
        }
    }
    if let Some((row, value)) = y.iter().enumerate().find(|(_, value)| !value.is_finite()) {
        return Err(EstimationError::InvalidInput(format!(
            "y[{row}] must be finite; got {value}"
        )));
    }
    if let Some((row, value)) = weights
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite() || **value < 0.0)
    {
        return Err(EstimationError::InvalidInput(format!(
            "weights[{row}] must be finite and non-negative; got {value}"
        )));
    }

    let mut z = Array2::<f64>::zeros((n, p_total));
    for k in 0..f_blocks {
        z.slice_mut(s![.., offsets[k]..offsets[k + 1]])
            .assign(&designs[k]);
    }

    let blockwise_penalties: Vec<BlockwisePenalty> = penalties_raw
        .iter()
        .enumerate()
        .map(|(block, penalty)| {
            BlockwisePenalty::new(offsets[block]..offsets[block + 1], penalty.clone())
        })
        .collect();
    let domain = GaussianRemlBlocksDomain::from_blockwise_penalties(p_total, &blockwise_penalties)?;
    let lambdas = Array1::from_vec(
        gam_problem::checked_exp_log_strengths(rhos.iter().copied())
            .map_err(|error| EstimationError::InvalidInput(error.to_string()))?,
    );
    let k_matrix = domain.certify_joint_coefficient_map(z.view(), weights, lambdas.view())?;

    // The one-block forward is an exact algebraic reduction through the
    // established scalar closed-form solver.  Its VJP must reduce through the
    // same implementation as well: doing so preserves the scalar solver's
    // grid-free stationary-root selection and all of its boundary semantics,
    // rather than asking a nominally equivalent multi-block derivation to
    // reproduce them to roundoff.
    if f_blocks == 1 {
        let mut upstream_lambda = grad_lambdas.map_or(0.0, |gradient| gradient[0]);
        if let Some(gradient) = grad_log_lambdas {
            upstream_lambda += gradient[0] / lambdas[0];
        }
        let y_owned = y.to_owned().insert_axis(Axis(1));
        let weights_owned = weights.to_owned();
        let fit = gaussian_reml_multi_closed_form_with_cache(
            z.view(),
            y_owned.view(),
            penalties_raw[0].view(),
            Some(weights_owned.view()),
            Some(lambdas[0]),
            None,
        )?;
        let backward = gaussian_reml_multi_closed_form_backward_from_fit(
            z.view(),
            y_owned.view(),
            penalties_raw[0].view(),
            Some(weights_owned.view()),
            &fit,
            upstream_lambda,
            grad_coefficients,
            grad_fitted,
            grad_reml_score,
            grad_edf.map_or(0.0, |gradient| gradient[0]),
        )?;
        return Ok(GaussianRemlBlocksBackwardAnalytic {
            grad_designs: vec![backward.grad_x],
            grad_penalties: vec![backward.grad_penalty],
            grad_y: backward.grad_y,
            grad_weights: backward.grad_weights,
        });
    }

    let penalties = domain.local_penalties();
    let pinvs = domain.penalty_pseudoinverses()?;
    // `certify_joint_coefficient_map` returns the symmetrized normal matrix.
    let r = gam_linalg::utils::certified_spd_inverse(
        &k_matrix,
        gam_linalg::roundoff::SymmetricAssembly::Mirrored,
        "block Gaussian REML penalized normal matrix",
    )
    .map(gam_linalg::utils::CertifiedSpdInverse::into_inverse)
    .map_err(|error| {
        EstimationError::InvalidInput(format!(
            "block Gaussian REML requires an exact SPD penalized normal matrix: {error}"
        ))
    })?;

    let mut xtwy = Array1::<f64>::zeros(p_total);
    for row in 0..n {
        let wy = weights[row] * y[row];
        for col in 0..p_total {
            xtwy[col] += z[[row, col]] * wy;
        }
    }
    let beta = r.dot(&xtwy);
    let fitted = z.dot(&beta);
    if let Some((col, value)) = beta
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(EstimationError::InvalidInput(format!(
            "solved coefficient {col} is non-finite: {value}"
        )));
    }
    let residual = &y.to_owned() - &fitted;
    let weighted_residual = &residual * &weights.to_owned();
    let mut q = residual
        .iter()
        .zip(weights.iter())
        .map(|(&value, &weight)| weight * value * value)
        .sum::<f64>();
    for block in 0..f_blocks {
        let start = offsets[block];
        let end = offsets[block + 1];
        let beta_block = beta.slice(s![start..end]);
        q += lambdas[block] * beta_block.dot(&penalties[block].dot(&beta_block));
    }
    if !q.is_finite() || q <= 0.0 {
        return Err(EstimationError::InvalidInput(format!(
            "Gaussian REML residual quadratic form must be finite and positive; got {q}"
        )));
    }
    let nullity = domain.nullspace_dims().iter().sum::<usize>();
    // Match the block-orthogonal forward's effective sample size: zero
    // prior-weight rows are excluded from the residual degrees of freedom.
    let nu = effective_observation_count(weights) as f64 - nullity as f64;
    if !(nu.is_finite() && nu > 0.0) {
        return Err(EstimationError::InvalidInput(format!(
            "Gaussian REML residual degrees of freedom must be positive; got {nu}"
        )));
    }
    let tau = nu / q;
    let tau_q = -nu / (q * q);
    if !(tau.is_finite() && tau_q.is_finite()) {
        return Err(EstimationError::InvalidInput(format!(
            "Gaussian REML scale derivatives are non-finite: tau={tau}, tau_q={tau_q}"
        )));
    }

    let mut grad_z = Array2::<f64>::zeros((n, p_total));
    let mut g_kernel = Array2::<f64>::zeros((p_total, p_total));
    let mut h_kernel = Array1::<f64>::zeros(p_total);
    let mut q_kernel = 0.0_f64;
    let mut j_blocks: Vec<Array2<f64>> = penalties
        .iter()
        .map(|p| Array2::<f64>::zeros(p.dim()))
        .collect();

    let mut beta_tilde = Array1::<f64>::zeros(p_total);
    if let Some(gc) = grad_coefficients {
        beta_tilde += &gc.column(0).to_owned();
    }
    if let Some(gf) = grad_fitted {
        let gf_col = gf.column(0).to_owned();
        beta_tilde += &z.t().dot(&gf_col);
        for row in 0..n {
            for col in 0..p_total {
                grad_z[[row, col]] += gf_col[row] * beta[col];
            }
        }
    }

    // Generic downstream losses that explicitly seed beta_hat or fitted
    // values cannot use the REML envelope shortcut. Route those seeds through
    // the fixed-rho KKT adjoint K u = beta_tilde before differentiating
    // designs, penalties, y, weights, and rho.
    let u = r.dot(&beta_tilde);
    h_kernel += &u;
    for i in 0..p_total {
        for j in 0..p_total {
            g_kernel[[i, j]] -= 0.5 * (beta[i] * u[j] + u[i] * beta[j]);
        }
    }

    let mut alpha = Array1::<f64>::zeros(f_blocks);
    if let Some(gl) = grad_lambdas {
        for block in 0..f_blocks {
            alpha[block] += gl[block] * lambdas[block];
        }
    }
    if let Some(grho) = grad_log_lambdas {
        alpha += &grho.to_owned();
    }

    let mut p_betas = Vec::with_capacity(f_blocks);
    let mut m_vectors = Vec::with_capacity(f_blocks);
    let mut rp_matrices = Vec::with_capacity(f_blocks);
    let mut rpr_matrices = Vec::with_capacity(f_blocks);
    let mut b_values = Array1::<f64>::zeros(f_blocks);
    let mut t_values = Array1::<f64>::zeros(f_blocks);

    for block in 0..f_blocks {
        let start = offsets[block];
        let end = offsets[block + 1];
        let beta_k = beta.slice(s![start..end]).to_owned();
        let s_beta = penalties[block].dot(&beta_k);
        let lambda = lambdas[block];
        let lambda_s_beta = s_beta.mapv(|value| lambda * value);
        let mut p_beta = Array1::<f64>::zeros(p_total);
        for local_i in 0..(end - start) {
            p_beta[start + local_i] = lambda_s_beta[local_i];
        }
        let weighted_penalty = penalties[block].mapv(|value| lambda * value);
        let rp_block = r.slice(s![.., start..end]).dot(&weighted_penalty);
        let mut rp = Array2::<f64>::zeros((p_total, p_total));
        rp.slice_mut(s![.., start..end]).assign(&rp_block);
        let rpr = rp_block.dot(&r.slice(s![start..end, ..]));
        let m = r.slice(s![.., start..end]).dot(&lambda_s_beta);
        b_values[block] = beta.dot(&p_beta);
        t_values[block] = (0..(end - start))
            .map(|local_i| rp_block[[start + local_i, local_i]])
            .sum::<f64>();
        alpha[block] -= u.dot(&p_beta);
        p_betas.push(p_beta);
        m_vectors.push(m);
        rp_matrices.push(rp);
        rpr_matrices.push(rpr);
    }

    if grad_reml_score != 0.0 {
        q_kernel += 0.5 * grad_reml_score * tau;
        g_kernel += &(r.clone() * (0.5 * grad_reml_score));
        for block in 0..f_blocks {
            j_blocks[block] -= &(pinvs[block].clone() * (0.5 * grad_reml_score / lambdas[block]));
        }
    }

    let mut trace_pairs = Array2::<f64>::zeros((f_blocks, f_blocks));
    for i in 0..f_blocks {
        for j in 0..f_blocks {
            trace_pairs[[i, j]] =
                gam_linalg::utils::trace_of_product(rp_matrices[i].view(), rp_matrices[j].view());
        }
    }

    if let Some(ge) = grad_edf {
        for edf_block in 0..f_blocks {
            let scale = ge[edf_block];
            if scale == 0.0 {
                continue;
            }
            let start = offsets[edf_block];
            let end = offsets[edf_block + 1];
            g_kernel += &(rpr_matrices[edf_block].clone() * scale);
            j_blocks[edf_block] -= &(r.slice(s![start..end, start..end]).to_owned() * scale);
            for rho_block in 0..f_blocks {
                alpha[rho_block] += scale * trace_pairs[[edf_block, rho_block]];
                if rho_block == edf_block {
                    alpha[rho_block] -= scale * t_values[edf_block];
                }
            }
        }
    }

    if let Some((block, value)) = alpha
        .iter()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(EstimationError::InvalidInput(format!(
            "rho adjoint seed for block {block} is non-finite: {value}"
        )));
    }

    if alpha.iter().any(|value| *value != 0.0) {
        let mut outer_h = Array2::<f64>::zeros((f_blocks, f_blocks));
        for k in 0..f_blocks {
            for j in 0..f_blocks {
                let beta_pk_r_pj_beta = p_betas[k].dot(&m_vectors[j]);
                outer_h[[k, j]] = 0.5 * trace_pairs[[k, j]] + tau * beta_pk_r_pj_beta
                    - if k == j {
                        0.5 * (t_values[k] + tau * b_values[k])
                    } else {
                        0.0
                    }
                    - 0.5 * tau_q * b_values[k] * b_values[j];
            }
        }
        // `outer_h` is the Jacobian of the negative profiled REML estimating
        // equation. Preserve every signed curvature direction exactly; a
        // singular Jacobian means this VJP is not identified and must fail,
        // rather than silently replacing its spectrum with a floored one.
        gam_linalg::matrix::symmetrize_in_place(&mut outer_h);
        if let Some(((row, col), value)) =
            outer_h.indexed_iter().find(|(_, value)| !value.is_finite())
        {
            return Err(EstimationError::InvalidInput(format!(
                "outer rho curvature entry ({row},{col}) is non-finite: {value}"
            )));
        }
        let rho_adj = gam_linalg::utils::certified_symmetric_solve(
            &outer_h,
            gam_linalg::roundoff::SymmetricAssembly::Mirrored,
            &alpha,
            "block Gaussian REML outer-rho adjoint",
        )
        .map(gam_linalg::utils::CertifiedSymmetricSolution::into_solution)
        .map_err(|error| {
            EstimationError::InvalidInput(format!(
                "block Gaussian REML outer-rho adjoint is not exactly solvable: {error}"
            ))
        })?;
        if let Some((block, value)) = rho_adj
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(EstimationError::InvalidInput(format!(
                "outer rho adjoint for block {block} is non-finite: {value}"
            )));
        }
        let weighted_b_sum = rho_adj
            .iter()
            .zip(b_values.iter())
            .map(|(&zk, &bk)| zk * bk)
            .sum::<f64>();
        q_kernel += 0.5 * tau_q * weighted_b_sum;
        for block in 0..f_blocks {
            let zk = rho_adj[block];
            if zk == 0.0 {
                continue;
            }
            g_kernel -= &(rpr_matrices[block].clone() * (0.5 * zk));
            let m = &m_vectors[block];
            for i in 0..p_total {
                h_kernel[i] += tau * zk * m[i];
                for j in 0..p_total {
                    g_kernel[[i, j]] -= 0.5 * tau * zk * (beta[i] * m[j] + m[i] * beta[j]);
                }
            }
            let start = offsets[block];
            let end = offsets[block + 1];
            j_blocks[block] += &(r.slice(s![start..end, start..end]).to_owned() * (0.5 * zk));
            for i in 0..(end - start) {
                for j in 0..(end - start) {
                    j_blocks[block][[i, j]] += 0.5 * tau * zk * beta[start + i] * beta[start + j];
                }
            }
        }
    }

    for row in 0..n {
        for col in 0..p_total {
            grad_z[[row, col]] += -2.0 * q_kernel * weighted_residual[row] * beta[col];
        }
    }
    let zg = z.dot(&g_kernel);
    for row in 0..n {
        for col in 0..p_total {
            grad_z[[row, col]] += 2.0 * weights[row] * zg[[row, col]];
        }
    }
    let wy = y.to_owned() * &weights.to_owned();
    for row in 0..n {
        for col in 0..p_total {
            grad_z[[row, col]] += wy[row] * h_kernel[col];
        }
    }

    let mut grad_y = Array2::<f64>::zeros((n, 1));
    let zh = z.dot(&h_kernel);
    for row in 0..n {
        grad_y[[row, 0]] = 2.0 * q_kernel * weighted_residual[row] + weights[row] * zh[row];
    }

    let mut grad_weights = Array1::<f64>::zeros(n);
    for row in 0..n {
        let diag_zgz = (0..p_total)
            .map(|col| z[[row, col]] * zg[[row, col]])
            .sum::<f64>();
        grad_weights[row] = q_kernel * residual[row] * residual[row] + diag_zgz + y[row] * zh[row];
    }
    finish_gaussian_reml_weight_vjp(weights, 1, grad_reml_score, &mut grad_weights);

    let mut grad_penalties = Vec::with_capacity(f_blocks);
    for block in 0..f_blocks {
        let start = offsets[block];
        let end = offsets[block + 1];
        let mut local = g_kernel.slice(s![start..end, start..end]).to_owned();
        for i in 0..(end - start) {
            for j in 0..(end - start) {
                local[[i, j]] += q_kernel * beta[start + i] * beta[start + j];
            }
        }
        local += &j_blocks[block];
        local *= lambdas[block];
        gam_linalg::matrix::symmetrize_in_place(&mut local);
        grad_penalties.push(local);
    }

    let mut grad_designs = Vec::with_capacity(f_blocks);
    for block in 0..f_blocks {
        grad_designs.push(
            grad_z
                .slice(s![.., offsets[block]..offsets[block + 1]])
                .to_owned(),
        );
    }

    Ok(GaussianRemlBlocksBackwardAnalytic {
        grad_designs,
        grad_penalties,
        grad_y,
        grad_weights,
    })
}

/// Fixed-λ multi-output Gaussian fit under a per-row dense Fisher–Rao precision
/// metric: coefficients, fitted values, per-output residual scale, and the
/// penalized Fisher-weighted objective.
pub struct DenseFisherGaussianFit {
    pub coefficients: Array2<f64>,
    pub fitted: Array2<f64>,
    pub sigma2: Array1<f64>,
    pub objective: f64,
}

/// Add a block-diagonal `λ·S` penalty (one `S` block per output) into a stacked
/// `(k·n_outputs)` Hessian in place, symmetrizing `S`.
pub(crate) fn add_block_diagonal_penalty(
    hessian: &mut Array2<f64>,
    penalty: ArrayView2<'_, f64>,
    lambda: f64,
    n_outputs: usize,
) -> Result<(), EstimationError> {
    let k = penalty.ncols();
    if penalty.nrows() != k {
        return Err(EstimationError::InvalidInput(format!(
            "penalty must be square for dense Fisher fit; got {}x{}",
            penalty.nrows(),
            penalty.ncols()
        )));
    }
    if hessian.dim() != (k * n_outputs, k * n_outputs) {
        return Err(EstimationError::InvalidInput(
            "dense Fisher Hessian shape mismatch while adding penalty".to_string(),
        ));
    }
    for output in 0..n_outputs {
        let offset = output * k;
        for row in 0..k {
            for col in 0..k {
                let s_sym = 0.5 * (penalty[[row, col]] + penalty[[col, row]]);
                hessian[[offset + row, offset + col]] += lambda * s_sym;
            }
        }
    }
    Ok(())
}

/// Closed-form fixed-λ multi-output Gaussian fit with a per-row dense Fisher–Rao
/// precision metric. Assembles the block `XᵀWX` (+ block-diagonal `λS`) and
/// `XᵀWY` via the dense Fisher block kernels, solves, then forms fitted values,
/// per-output residual scale `sigma2`, and the penalized Fisher-weighted
/// objective seeded by `latent_prior_score`. `row_weights` are the (already
/// resolved) per-observation likelihood weights.
pub fn dense_fisher_gaussian_fit(
    design: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    row_weights: ArrayView1<'_, f64>,
    fisher_w: ArrayView3<'_, f64>,
    lambda: f64,
    latent_prior_score: f64,
) -> Result<DenseFisherGaussianFit, EstimationError> {
    let n_obs = design.nrows();
    let k = design.ncols();
    let n_outputs = y.ncols();
    let mut hessian = crate::pirls::dense_block_xtwx(design, fisher_w, Some(row_weights))?;
    add_block_diagonal_penalty(&mut hessian, penalty, lambda, n_outputs)?;
    let rhs = crate::pirls::dense_block_xtwy(design, fisher_w, y, Some(row_weights))?;
    let beta_vec =
        // `dense_block_xtwx` writes each Gram entry into both mirrored
        // positions and `add_block_diagonal_penalty` adds the symmetrized
        // `λ (S + Sᵀ)/2` to both, so the system is exactly mirrored.
        gam_linalg::utils::solve_dense_block_system(
            &hessian,
            gam_linalg::roundoff::SymmetricAssembly::Mirrored,
            &rhs,
            "dense Fisher Gaussian",
        )
            .map_err(EstimationError::InvalidInput)?;
    let mut coefficients = Array2::<f64>::zeros((k, n_outputs));
    for output in 0..n_outputs {
        for col in 0..k {
            coefficients[[col, output]] = beta_vec[output * k + col];
        }
    }
    let fitted = design.dot(&coefficients);
    let mut sigma2 = Array1::<f64>::zeros(n_outputs);
    let mut objective = latent_prior_score;
    for row in 0..n_obs {
        for a in 0..n_outputs {
            let ra = y[[row, a]] - fitted[[row, a]];
            sigma2[a] += row_weights[row] * ra * ra;
            for b in 0..n_outputs {
                objective += 0.5
                    * row_weights[row]
                    * ra
                    * fisher_w[[row, a, b]]
                    * (y[[row, b]] - fitted[[row, b]]);
            }
        }
    }
    for output in 0..n_outputs {
        sigma2[output] /= (n_obs.saturating_sub(k).max(1)) as f64;
        let beta_col = coefficients.column(output);
        let s_beta = penalty.dot(&beta_col);
        objective += 0.5 * lambda * beta_col.dot(&s_beta);
    }
    Ok(DenseFisherGaussianFit {
        coefficients,
        fitted,
        sigma2,
        objective,
    })
}

/// #2723 — the perfect-fit refusal must be a property of the DESIGN, not of the
/// sign of the last rounding.
///
/// Positive control, MEASURED rather than argued: with the bar reverted to the
/// bare `residual > 0.0` and nothing else changed, the refusal tests go red and
/// name the design the issue measured as wrongly accepted —
///
/// ```text
///   A irrational basis, constant response:      residual 1.776357e-15,
///                                               ywy 5.880000e0,   resolution 4.177991e-13
/// ```
///
/// while `a_genuine_residual_is_accepted_at_every_scale` stays green, so the
/// reverted bar fails for the reason under test rather than by refusing (or
/// accepting) everything. The accepted residual sits two orders BELOW its own
/// resolution — the old predicate was reading debris.
///
/// A response that interpolates exactly but carries mass on a PENALIZED
/// direction is a different case, and it is not a perfect fit of the profile:
/// at the domain's lower edge `ρ_min = ln √ε − ln δ_max` the penalized residual
/// `Σ c²·u(ρ_min)` is `c²·√ε/(1+√ε)`, a genuine positive deviance of the
/// penalized fit. It was once measured at `3.743049e-13` only because the
/// search box then extended far below the resolvable domain; on the derived
/// domain it is `5.960464e-7` for `y = X·[1, 2]`, and the bar accepts it.
#[cfg(test)]
mod perfect_fit_refusal_tests {
    use super::*;
    use ndarray::array;

    /// Build the three zero-profile-residual designs of #2723. Every response
    /// lies exactly in its design's column span with no mass on a penalized
    /// direction, so the profiled deviance is EXACTLY zero at every `ρ`. They
    /// differ only in how the floating-point debris of `ywy − Σc²` lands — the
    /// accident the old `residual > 0.0` bar was actually reading.
    fn zero_residual_designs() -> Vec<(&'static str, Array2<f64>, Array2<f64>, Array2<f64>)> {
        // A: constant response on an irrational (periodic-harmonic) basis. The
        // cancellation is INEXACT and landed POSITIVE (+1.776e-15), which is the
        // only reason the old bar accepted it.
        let n = 12usize;
        let a_x = Array2::<f64>::from_shape_fn((n, 3), |(row, col)| {
            let t = 2.0 * std::f64::consts::PI * (row as f64) / (n as f64);
            match col {
                0 => 1.0,
                1 => t.sin(),
                _ => t.cos(),
            }
        });
        let a_y = Array2::<f64>::from_elem((n, 1), 0.7);
        let a_penalty = array![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

        // C: constant response on an exact integer basis, all mass in `null(S)`.
        // Statistically identical to A; the old bar refused it purely because the
        // integer basis put the debris on the other side and left `Σc²·u = 0`.
        let c_x = array![[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0]];
        let c_y = array![[1.0], [1.0], [1.0], [1.0], [1.0]];
        let c_penalty = array![[0.0, 0.0], [0.0, 1.0]];

        // D: identically zero response. Every term is exactly `0`; refused.
        let d_x = c_x.clone();
        let d_y = Array2::<f64>::zeros((5, 1));
        let d_penalty = c_penalty.clone();

        vec![
            ("A irrational basis, constant response", a_x, a_y, a_penalty),
            ("C integer basis, all mass in null(S)", c_x, c_y, c_penalty),
            ("D identically zero response", d_x, d_y, d_penalty),
        ]
    }

    /// An exactly interpolated response with mass on the penalized direction
    /// (`y = X·[1, 2]`) is NOT a zero profile residual: at the domain's lower
    /// edge the penalized fit shrinks the slope, and `Σ c²·u(ρ_min)` is a
    /// genuine positive deviance. The bar must accept it, at every response
    /// scale, and the accepted amount must be the penalized part rather than
    /// cancellation debris in `ywy − Σc²`.
    #[test]
    fn a_penalized_residual_at_the_domain_edge_is_accepted_at_every_scale_2723() {
        let x = array![[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0]];
        let base_y = array![[1.0], [3.0], [5.0], [7.0], [9.0]];
        let penalty = array![[0.0, 0.0], [0.0, 1.0]];

        for scale in [1.0e-8, 1.0, 1.0e8] {
            let y = base_y.mapv(|value| value * scale);
            let prepared =
                prepare_gaussian_reml(x.view(), y.view(), penalty.view(), None, None, None)
                    .unwrap_or_else(|error| panic!("scale {scale:e}: preparation failed: {error}"));
            let rho_min = prepared.cache.resolvability_rho_domain().0;
            let DispersionResidualParts {
                unpenalized_residual,
                penalized_residual,
                ..
            } = dispersion_residual_parts(
                &prepared.cache,
                prepared.unpenalized_residual.view(),
                prepared.projected_rhs_squared.view(),
                0,
                rho_min,
            );
            let ywy = prepared.ywy[0];
            let resolution = profile_residual_resolution(&prepared.cache, ywy);
            assert!(
                unpenalized_residual <= resolution,
                "scale {scale:e}: the unpenalized residual {unpenalized_residual:.6e} must be \
                 unresolvable from zero (resolution {resolution:.6e}); the response interpolates"
            );
            assert!(
                penalized_residual > resolution,
                "scale {scale:e}: the penalized residual {penalized_residual:.6e} at rho_min \
                 {rho_min:.6e} must be resolvably positive (resolution {resolution:.6e})"
            );
            let verdict = validate_reml_profile_residuals(
                &prepared.cache,
                prepared.ywy.view(),
                prepared.unpenalized_residual.view(),
                prepared.projected_rhs_squared.view(),
                prepared.n_effective,
                rho_min,
            );
            assert!(
                verdict.is_ok(),
                "scale {scale:e}: a genuine penalized residual {penalized_residual:.6e} (ywy \
                 {ywy:.6e}) was refused: {:?}",
                verdict.err()
            );
        }
    }

    /// All three zero-residual designs must reach the SAME verdict, and that
    /// verdict must be refusal: a profiled Gaussian likelihood has no finite
    /// scale for an exactly-interpolated response, so every candidate ties at
    /// `−∞` and abstention is the only defensible outcome.
    #[test]
    fn every_zero_residual_design_is_refused_alike() {
        let mut failures: Vec<String> = Vec::new();
        let mut verdicts: Vec<(&'static str, bool)> = Vec::new();

        for (name, x, y, penalty) in zero_residual_designs() {
            let prepared =
                prepare_gaussian_reml(x.view(), y.view(), penalty.view(), None, None, None)
                    .unwrap_or_else(|error| panic!("{name}: preparation failed: {error}"));

            // Regime clause. A pass below is meaningless unless the design is
            // actually in the perfect-fit regime, so report the decomposition
            // the validator itself reads rather than trusting the construction.
            let DispersionResidualParts {
                unpenalized_residual,
                penalized_residual,
                ..
            } = dispersion_residual_parts(
                &prepared.cache,
                prepared.unpenalized_residual.view(),
                prepared.projected_rhs_squared.view(),
                0,
                prepared.cache.resolvability_rho_domain().0,
            );
            let residual = unpenalized_residual + penalized_residual;
            let ywy = prepared.ywy[0];
            let resolution = profile_residual_resolution(&prepared.cache, ywy);
            if !(residual <= f64::EPSILON.sqrt() * ywy.max(1.0)) {
                failures.push(format!(
                    "{name}: REGIME — residual {residual:.6e} against ywy {ywy:.6e} is far above \
                     the cancellation scale, so this design does NOT interpolate its response and \
                     the fixture has drifted out of the regime under test"
                ));
            }

            let verdict = validate_reml_profile_residuals(
                &prepared.cache,
                prepared.ywy.view(),
                prepared.unpenalized_residual.view(),
                prepared.projected_rhs_squared.view(),
                prepared.n_effective,
                prepared.cache.resolvability_rho_domain().0,
            );
            verdicts.push((name, verdict.is_ok()));
            if verdict.is_ok() {
                failures.push(format!(
                    "{name}: ACCEPTED a residual of {residual:.6e} (ywy {ywy:.6e}, resolution \
                     {resolution:.6e}) whose true value is exactly zero; the profiled dispersion \
                     it carries is pure roundoff"
                ));
            }
        }

        let accepted: Vec<&str> = verdicts
            .iter()
            .filter(|(_, ok)| *ok)
            .map(|(name, _)| *name)
            .collect();
        assert!(
            failures.is_empty(),
            "#2723: the three exactly-zero-residual designs did not agree on refusal. \
             Accepted: {accepted:?}. Details:\n  - {}",
            failures.join("\n  - ")
        );
    }

    /// Non-vacuity control: the same bar must ACCEPT a design with a genuine
    /// residual, at both a small and a large response scale. Without this, a
    /// validator that refuses everything would pass the test above.
    #[test]
    fn a_genuine_residual_is_accepted_at_every_scale() {
        let x = array![[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0]];
        let base_y = array![[1.1], [2.9], [5.2], [6.8], [9.1]];
        let penalty = array![[0.0, 0.0], [0.0, 1.0]];

        for scale in [1.0e-6, 1.0, 1.0e6] {
            let y = base_y.mapv(|value| value * scale);
            let prepared =
                prepare_gaussian_reml(x.view(), y.view(), penalty.view(), None, None, None)
                    .expect("the control design is finite and full rank");
            let DispersionResidualParts {
                unpenalized_residual,
                penalized_residual,
                ..
            } = dispersion_residual_parts(
                &prepared.cache,
                prepared.unpenalized_residual.view(),
                prepared.projected_rhs_squared.view(),
                0,
                prepared.cache.resolvability_rho_domain().0,
            );
            let residual = unpenalized_residual + penalized_residual;
            let ywy = prepared.ywy[0];
            assert!(
                residual > f64::EPSILON.sqrt() * ywy,
                "control at scale {scale:e}: residual {residual:.6e} is at cancellation scale \
                 against ywy {ywy:.6e}, so this is not a genuine-residual control"
            );
            let verdict = validate_reml_profile_residuals(
                &prepared.cache,
                prepared.ywy.view(),
                prepared.unpenalized_residual.view(),
                prepared.projected_rhs_squared.view(),
                prepared.n_effective,
                prepared.cache.resolvability_rho_domain().0,
            );
            assert!(
                verdict.is_ok(),
                "control at scale {scale:e}: a genuine residual {residual:.6e} (ywy {ywy:.6e}) was \
                 refused: {:?}",
                verdict.err()
            );
        }
    }

    /// The bar is scale-invariant by construction (it is proportional to `ywy`),
    /// so rescaling a zero-residual response must not move the verdict.
    #[test]
    fn the_refusal_is_invariant_to_the_response_scale() {
        for (name, x, y, penalty) in zero_residual_designs() {
            for scale in [1.0e-8, 1.0, 1.0e8] {
                let scaled = y.mapv(|value| value * scale);
                let prepared = prepare_gaussian_reml(
                    x.view(),
                    scaled.view(),
                    penalty.view(),
                    None,
                    None,
                    None,
                )
                .unwrap_or_else(|error| panic!("{name} at {scale:e}: {error}"));
                let verdict = validate_reml_profile_residuals(
                    &prepared.cache,
                    prepared.ywy.view(),
                    prepared.unpenalized_residual.view(),
                    prepared.projected_rhs_squared.view(),
                    prepared.n_effective,
                    prepared.cache.resolvability_rho_domain().0,
                );
                assert!(
                    verdict.is_err(),
                    "{name}: rescaling the response by {scale:e} flipped the perfect-fit verdict \
                     to ACCEPTED; the bar is not scale-invariant"
                );
            }
        }
    }

    /// #2627: the weighted-design QR and its `Qᵀ` apply run at gam-linalg's per-call
    /// degree, so the prepared cache and the rotated residual carry the same words on
    /// pools of different width. faer's high-level `Qr` read the process-global degree,
    /// whose default is the calling pool's width.
    #[test]
    fn the_prepared_residual_words_do_not_depend_on_the_pool_width_2627() {
        let n = 400usize;
        let p = 24usize;
        let x = Array2::from_shape_fn((n, p), |(row, col)| {
            ((row as f64 + 1.0) * (col as f64 + 0.5) * 0.37).sin()
        });
        let y = Array2::from_shape_fn((n, 1), |(row, _)| ((row as f64) * 0.11).cos());
        let penalty = Array2::<f64>::eye(p);
        let words = |width: usize| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(width).build().expect("pool");
            pool.install(|| {
                let prepared =
                    prepare_gaussian_reml(x.view(), y.view(), penalty.view(), None, None, None)
                        .expect("a finite full-rank design");
                let mut words: Vec<u64> =
                    prepared.unpenalized_residual.iter().map(|value| value.to_bits()).collect();
                words.extend(prepared.cache.coefficient_basis.iter().map(|value| value.to_bits()));
                words
            })
        };
        let single = words(1);
        assert!(!single.is_empty());
        assert_eq!(single, words(4));
        assert_eq!(single, words(24));
    }

    /// #2280: the unpenalized residual must survive a design at condition `1e12`.
    ///
    /// The response is `X·β` plus a known component `ρ·e` outside the design's column
    /// space. The semi-normal route `c = coefficient_basisᵀ·XᵀWy` rounds `XᵀWy` at
    /// `eps·‖X‖·‖y‖`, and the triangular solve amplifies that by the condition number.
    /// So `ywy − Σc²` misses the residual by about `2·κ·eps·ywy`, far above `ρ²`. That
    /// miss is asserted first, as the positive control that the fixture reaches the regime.
    ///
    /// The rotated residual must then agree with an independent SVD residual
    /// `‖y − U·Uᵀy‖²` inside the least-squares residual perturbation band. A backward
    /// error `γ` on the design moves the residual by `γ·‖X‖·‖β‖` along itself and by
    /// `γ·κ·‖r‖` inside the column space. The second part is orthogonal to `r`, so it
    /// enters `‖r‖²` only at second order. Both residuals carry the band, so their
    /// difference is allowed it twice.
    #[test]
    fn the_unpenalized_residual_survives_a_condition_number_of_1e12_2280() {
        let n = 40usize;
        let p = 8usize;
        // DCT-IV columns are orthonormal: the leading `p` span the design, and column `p`
        // is the residual direction, orthogonal to all of them.
        let dct = |size: usize, row: usize, col: usize| {
            (2.0 / size as f64).sqrt()
                * (std::f64::consts::PI * (row as f64 + 0.5) * (col as f64 + 0.5) / size as f64)
                    .cos()
        };
        let singular: Vec<f64> =
            (0..p).map(|k| 10.0_f64.powf(-12.0 * k as f64 / (p - 1) as f64)).collect();
        // `X = U·Σ·Vᵀ` with a dense `V`, so every column carries the smallest directions.
        let x = Array2::from_shape_fn((n, p), |(row, col)| {
            (0..p).map(|k| dct(n, row, k) * singular[k] * dct(p, col, k)).sum::<f64>()
        });
        // `y = X·β + ρ·e` with `β = V·1`, so `X·β = U·Σ·1` and `‖β‖ = √p`.
        let residual_norm = 1.0e-4;
        let y = Array2::from_shape_fn((n, 1), |(row, _)| {
            (0..p).map(|k| dct(n, row, k) * singular[k]).sum::<f64>()
                + residual_norm * dct(n, row, p)
        });
        let penalty = Array2::<f64>::eye(p);
        let prepared = prepare_gaussian_reml(x.view(), y.view(), penalty.view(), None, None, None)
            .expect("the conditioned design is finite and full rank");

        let (u, sigma, _) = x.svd(true, false).expect("design SVD");
        let u = u.expect("left singular vectors");
        let basis = u.slice(s![.., 0..p]).to_owned();
        let sigma_max = sigma.iter().copied().fold(0.0_f64, f64::max);
        let sigma_min = sigma.iter().copied().fold(f64::INFINITY, f64::min);
        let condition = sigma_max / sigma_min;
        let svd_residual = (&y - &basis.dot(&basis.t().dot(&y)))
            .iter()
            .map(|value| value * value)
            .sum::<f64>();

        let weight = Array1::<f64>::ones(n);
        let semi_normal = dense_atb(
            prepared.cache.coefficient_basis.view(),
            dense_xt_diag_y(x.view(), weight.view(), y.view()).view(),
        );
        let semi_normal_residual =
            prepared.ywy[0] - semi_normal.iter().map(|value| value * value).sum::<f64>();
        let rotated_residual = prepared.unpenalized_residual[0];

        let gamma = accumulation_growth(n * p);
        let residual_scale = svd_residual.sqrt();
        let along = gamma * sigma_max * (p as f64).sqrt();
        let first_order = 2.0 * along * residual_scale;
        let second_order = (gamma * condition * residual_scale + along).powi(2);
        let band = 2.0 * (first_order + second_order);
        println!(
            "[2280-residual] condition={condition:.3e} planted={:.9e} svd={svd_residual:.9e} \
             rotated={rotated_residual:.9e} semi_normal={semi_normal_residual:.9e} band={band:.3e}",
            residual_norm * residual_norm
        );

        assert!(
            (svd_residual - residual_norm * residual_norm).abs() <= band,
            "the SVD instrument must recover the planted residual {:.9e}: got {svd_residual:.9e} \
             (band {band:.3e})",
            residual_norm * residual_norm
        );
        assert!(
            (semi_normal_residual - svd_residual).abs() > svd_residual,
            "REGIME: at condition {condition:.3e} the semi-normal residual {semi_normal_residual:.9e} \
             must miss the SVD residual {svd_residual:.9e} by more than the residual itself, or \
             this fixture does not reach the defect"
        );
        assert!(
            (rotated_residual - svd_residual).abs() <= band,
            "the rotated residual {rotated_residual:.9e} must match the SVD residual \
             {svd_residual:.9e} within the perturbation band {band:.3e} at condition \
             {condition:.3e}"
        );
    }
}

/// #2740: one eigenvalue array, one range/null predicate.
///
/// `cache.penalty_eigenvalues` used to be partitioned three different ways in
/// this file — the relative `δ > EIGEN_REL_TOL·max|δ|` that DEFINES
/// `penalty_rank`, an absolute `δ > 0.0`, and an absolute `δ == 0.0`. The
/// eigensolver returns a numerically null direction as a small POSITIVE number,
/// so those three answers disagree on exactly that direction: it is in the range
/// set by one test, out of the null set by another, and out of the range set by
/// the third. A `ln`-sum taken over one population and then differenced against
/// a count taken under another is wrong by precisely the terms the two
/// populations disagree about.
///
/// Every test below is built on a spectrum that carries such a DISPUTED band —
/// eigenvalues strictly positive and strictly below the range tolerance — so a
/// green here cannot come from a fixture on which the predicates happen to
/// agree; each test states its own non-vacuity control.
#[cfg(test)]
mod eigenvalue_range_predicate_agreement_2740_tests {
    use super::*;
    use ndarray::array;

    const LARGEST: f64 = 4.0;

    #[test]
    fn identity_penalty_keeps_every_mode_on_an_ill_conditioned_design_2833() {
        let x = Array2::from_shape_fn((12, 5), |(row, col)| {
            let t = 0.1 + 0.8 * row as f64 / 11.0;
            t.powi(col as i32) * 10.0_f64.powi(-(col as i32))
        });
        for scale in [1e-8, 1.0, 1e8] {
            let penalty = Array2::eye(5) * scale;
            let cache = build_gaussian_reml_eigen_cache_with_nullspace_dim(
                x.view(), penalty.view(), Some(0), None,
            ).expect("data conditioning cannot change the identity penalty's rank");
            assert_eq!(cache.penalty_rank, 5);
            assert_eq!(cache.nullity, 0);
            validate_gaussian_reml_eigen_cache(&cache, 5).unwrap();
            let mut invalid = cache.clone();
            invalid.penalty_rank = 4;
            invalid.nullity = 1;
            assert!(validate_gaussian_reml_eigen_cache(&invalid, 5).is_err(),
                "a supplied cache cannot silently discard a positive natural penalty mode");
            assert!(cache.penalty_eigenvalues[0] <
                penalty_range_tolerance(cache.penalty_eigenvalues.view()));
            let inverse = gaussian_reml_penalty_pseudoinverse_from_cache(&cache).unwrap();
            for row in 0..5 {
                for col in 0..5 {
                    let expected = if row == col { 1.0 } else { 0.0 };
                    assert!((scale * inverse[[row, col]] - expected).abs() < 1e-7,
                        "natural inverse ({row},{col}) = {} at scale {scale}",
                        scale * inverse[[row, col]]);
                }
            }
        }
    }

    /// Range: `4.0` and `1.0`. Disputed (positive, below `4.0·1e-10 = 4e-10`):
    /// `5.0e-11` and `3.2e-18` — the second is the magnitude #2739 MEASURED on an
    /// ordinary second-difference penalty. Null: an exact `0.0`.
    ///
    /// `logdet_penalty_positive` is set to the log-determinant over the range
    /// directions, as in the natural penalty rank calculation on a real cache:
    /// it is the quantity the compactified limit differences
    /// the eigenvalue sum against, so the fixture must denominate it the same way.
    fn disputed_band_cache() -> GaussianRemlEigenCache {
        let eigenvalues = array![0.0, 3.2e-18, 5.0e-11, 1.0, LARGEST];
        let p = eigenvalues.len();
        GaussianRemlEigenCache {
            penalty_eigenvalues: eigenvalues,
            eigenvectors: Array2::eye(p),
            coefficient_basis: Array2::eye(p),
            data_null_basis: Array2::zeros((p, 0)),
            xtwx_fingerprint: 0,
            penalty_fingerprint: 0,
            logdet_xtwx: 0.0,
            logdet_penalty_positive: LARGEST.ln() + 1.0_f64.ln(),
            penalty_rank: 2,
            nullity: 3,
        }
    }


    /// The classification and the rank are the same question asked once.
    #[test]
    fn the_range_count_the_null_count_and_penalty_rank_are_one_predicate() {
        let cache = disputed_band_cache();
        let spectrum = PenaltyRangeSpectrum::of(&cache);

        assert_eq!(spectrum.nullity, cache.nullity);

        // NON-VACUITY: without a disputed band `δ > 0.0` and the relative test
        // coincide and every assertion below would pass on a fixture that could
        // never have exhibited the defect.
        let absolute_positive = cache
            .penalty_eigenvalues
            .iter()
            .filter(|delta| **delta > 0.0)
            .count();
        assert!(
            absolute_positive > cache.penalty_rank,
            "precondition unmet: the fixture carries no positive-but-null direction \
             (penalty_rank={}, eigenvalues passing `> 0.0`={absolute_positive})",
            cache.penalty_rank
        );

        assert_eq!(
            spectrum.rank(),
            cache.penalty_rank,
            "the classified range count must be the rank the cache reports"
        );
        assert_eq!(
            spectrum.iter().filter(|delta| *delta > 0.0).count(),
            cache.penalty_rank,
            "a `δ > 0.0` read of the CLASSIFIED spectrum must select exactly the \
             directions penalty_rank counted"
        );
        assert_eq!(
            spectrum.iter().filter(|delta| *delta == 0.0).count(),
            cache.nullity,
            "the null set must be the exact complement of the range set"
        );
    }

    /// `V′` from the log-determinant term is `½d·(Σ t/(1+t) − penalty_rank)`. The
    /// sum and the offset are the same population, so as `λ→∞` the difference goes
    /// to zero: `t/(1+t) = 1 − 1/(1+t)` leaves exactly `½d·Σ_range 1/(1+λδ)`.
    /// Under the abandoned `δ > 0.0` the sum has more terms than the offset and
    /// the residual saturates at half a mode per disputed direction instead.
    #[test]
    fn the_large_rho_logdet_gradient_vanishes_because_sum_and_offset_share_a_population() {
        let cache = disputed_band_cache();
        let spectrum = PenaltyRangeSpectrum::of(&cache);
        // This is an algebraic lambda -> infinity oracle, independent of the
        // optimizer's finite resolvability window. Saturate even the smallest
        // positive roundoff mode to distinguish the two range predicates.
        let smallest_positive = cache.penalty_eigenvalues.iter().copied()
            .filter(|&value| value > 0.0).fold(f64::INFINITY, f64::min);
        let limit_rho = (100.0 / smallest_positive).ln();
        let lambda = limit_rho.exp();
        let n_outputs = 1.0_f64;

        let (term, _edf) = gaussian_reml_logdet_term(&cache, limit_rho, n_outputs);

        // The bound is the analytic residual of the SAME sum, not a chosen
        // tolerance, widened by the accumulation of `rank` additions.
        let residual: f64 = spectrum
            .iter()
            .filter(|delta| *delta > 0.0)
            .map(|delta| 1.0 / (1.0 + lambda * delta))
            .sum();
        let bound = 0.5 * n_outputs * residual
            + ((spectrum.len() + 4) as f64) * f64::EPSILON * (cache.penalty_rank as f64);
        assert!(
            term.grad.abs() <= bound,
            "the large-λ log-determinant gradient is {} but the range-populated \
             residual bounds it by {bound:e}",
            term.grad
        );

        // NON-VACUITY: at the domain ceiling the disputed band is saturated, so the
        // `δ > 0.0` population would have left most of a whole mode in the
        // gradient — the two predicates are separated here by far more than the
        // bound above.
        let disputed_trace: f64 = (0..spectrum.len())
            .filter(|index| spectrum.get(*index) == 0.0)
            .map(|index| {
                let t = lambda * cache.penalty_eigenvalues[index];
                t / (1.0 + t)
            })
            .sum();
        assert!(
            disputed_trace > 0.5,
            "precondition unmet: the disputed band contributes only {disputed_trace} to \
             the trace at the domain ceiling, so an absolute `> 0.0` sum would barely differ \
             from the classified one and this test would be mute"
        );
        assert!(
            0.5 * n_outputs * disputed_trace > bound,
            "the disputed band's contribution {disputed_trace} does not clear the bound \
             {bound:e}; the assertion above cannot distinguish the two predicates"
        );
    }
}

