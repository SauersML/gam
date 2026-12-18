use crate::estimate::EstimationError;
use crate::exact_jet_objective::certified_newton_minimum;
use crate::model_types::weighted_row_count;
use faer::Side;
use gam_linalg::faer_ndarray::{
    FaerArrayView, FaerCholesky, FaerEigh, FaerSvd, fast_ab, fast_atb, fast_xt_diag_x,
    fast_xt_diag_y, rrqr_with_permutation,
};
use gam_linalg::matrix::array2_bits_fingerprint;

use gam_linalg::roundoff::{UNIT_ROUNDOFF, accumulation_growth};
use gam_linalg::triangular::{
    back_substitution_lower_transpose_matrix, forward_substitution_lower_matrix,
};
use gam_problem::StationarityStandard;
use gam_terms::construction::CanonicalPenalty;
use gam_terms::smooth::BlockwisePenalty;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, s};
use opt::{DecrementBands, ObjectiveEvalError, SecondOrderSample};

mod affine_face;
pub(crate) use affine_face::AffineFaceReml;

const EIGEN_REL_TOL: f64 = 1.0e-10;

/// The coefficient domain of the raw multi-block Gaussian REML entry point.
///
/// Every block is classified once by the terms-layer spectral policy. The resulting roots
/// define both the nullities of the forward REML objective and the augmented operator whose
/// full column rank identifies the coefficient map:
///
/// ```text
/// A(lambda) = [sqrt(W) X; sqrt(lambda_1) R_1; ...; sqrt(lambda_F) R_F].
/// ```
///
/// So forward and backward agree about penalty rank, and a null direction shared by design and
/// penalty is rejected before the optimizer runs.
#[derive(Clone)]
pub(crate) struct GaussianRemlBlocksDomain {
    p_total: usize,
    canonical_penalties: Vec<CanonicalPenalty>,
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
        })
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

    /// Certify that the supplied design and positive penalty scales determine
    /// a unique coefficient vector.
    pub(crate) fn certify_joint_coefficient_map(
        &self,
        design: ArrayView2<'_, f64>,
        weights: ArrayView1<'_, f64>,
        lambdas: ArrayView1<'_, f64>,
    ) -> Result<(), EstimationError> {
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
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct GaussianRemlBlocksResult {
    /// Block after block, a column for each response.
    pub coefficients: Array2<f64>,
    pub fitted: Array2<f64>,
    pub lambdas: Array1<f64>,
    pub log_lambdas: Array1<f64>,
    pub reml_score: f64,
    /// Of each block, for one response.
    pub edf: Array1<f64>,
}

/// The criterion of [`gaussian_reml_fit_blocks_exact`] as a function of the log strengths.
struct GaussianRemlBlocksProfile {
    domain: GaussianRemlBlocksDomain,
    design: Array2<f64>,
    weights: Array1<f64>,
    y: Array2<f64>,
    /// `XᵀWX` and `XᵀWY` in the eigenbasis of the penalties.
    xtwx: Array2<f64>,
    xtwy: Array2<f64>,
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
    coefficients: Array2<f64>,
    fitted: Array2<f64>,
    edf: Array1<f64>,
    /// The rounding bands the Newton-decrement certificate decides this
    /// evaluation against (see [`GaussianRemlBlocksProfile::evaluate`]).
    bands: DecrementBands,
    /// `K⁻¹` in the eigenbasis of the penalties, divided by `scales` on both sides.
    scaled_inverse: Array2<f64>,
    scales: Array1<f64>,
    /// `ν/q`, one over the variance of each response.
    precisions: Array1<f64>,
    /// `βᵀP_kβ`, a row for each block and a column for each response.
    energies: Array2<f64>,
    /// `tr(K⁻¹P_k)` and `tr(K⁻¹P_kK⁻¹P_j)`.
    traces: Array1<f64>,
    trace_pairs: Array2<f64>,
}

/// The sum of `entry(row, column)` over the rows of one block and the columns of another, for
/// every pair of blocks.
fn block_sums(
    blocks: &[std::ops::Range<usize>],
    entry: impl Fn(usize, usize) -> f64,
) -> Array2<f64> {
    Array2::from_shape_fn((blocks.len(), blocks.len()), |(k, j)| {
        let mut sum = 0.0;
        for row in blocks[k].clone() {
            for column in blocks[j].clone() {
                sum += entry(row, column);
            }
        }
        sum
    })
}

impl GaussianRemlBlocksProfile {
    fn new(
        designs: &[Array2<f64>],
        penalties: &[Array2<f64>],
        y: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<Self, EstimationError> {
        if designs.is_empty() || penalties.len() != designs.len() {
            crate::bail_invalid_estim!(
                "block Gaussian REML requires equal non-zero design and penalty block counts; \
                 got designs={}, penalties={}",
                designs.len(),
                penalties.len()
            );
        }
        let (n, responses) = y.dim();
        require_finite_shape("y", &y, &[n.max(1), responses.max(1)])?;
        let offsets = block_offsets(designs, penalties, n)?;
        let weights = gaussian_reml_weights(n, weights)?;
        let p_total = offsets[designs.len()];
        let mut design = Array2::<f64>::zeros((n, p_total));
        let mut blockwise_penalties = Vec::with_capacity(designs.len());
        for (block, penalty) in penalties.iter().enumerate() {
            let columns = offsets[block]..offsets[block + 1];
            design.slice_mut(s![.., columns.clone()]).assign(&designs[block]);
            blockwise_penalties.push(BlockwisePenalty::new(columns, penalty.clone()));
        }
        let domain =
            GaussianRemlBlocksDomain::from_blockwise_penalties(p_total, &blockwise_penalties)?;
        let unit = Array1::<f64>::ones(designs.len());
        domain.certify_joint_coefficient_map(design.view(), weights.view(), unit.view())?;
        let nullity = domain.canonical_penalties.iter().map(|penalty| penalty.nullity).sum();
        let nu = residual_degrees_of_freedom(weighted_row_count(weights.view()), nullity)?;
        let (penalty_basis, penalty_spectrum) = domain.penalty_eigenbasis()?;
        let rotated = design.dot(&penalty_basis);
        Ok(Self {
            xtwx: fast_xt_diag_x(&rotated, &weights),
            xtwy: fast_xt_diag_y(&rotated, &weights, &y),
            observation_measure: gaussian_reml_observation_measure(weights.view(), responses),
            domain,
            design,
            weights,
            y: y.to_owned(),
            nu,
            penalty_basis,
            penalty_spectrum,
        })
    }

    fn blocks(&self) -> Vec<std::ops::Range<usize>> {
        self.domain.canonical_penalties.iter().map(|penalty| penalty.col_range.clone()).collect()
    }

    /// `values`, one for each block, at every coefficient of the block.
    fn at_coefficients(&self, values: &Array1<f64>) -> Array1<f64> {
        let mut out = Array1::<f64>::zeros(self.domain.p_total);
        for (block, &value) in self.blocks().into_iter().zip(values) {
            out.slice_mut(s![block]).fill(value);
        }
        out
    }

    /// The range of each log strength: what the weighted design and the penalty of its block resolve
    /// (#2812), and further down for a response whose penalized coefficients are far from zero beside
    /// its noise ([`lower_past_energy`](crate::estimate::rho_domain::lower_past_energy)).
    fn rho_domain(&self) -> (Array1<f64>, Array1<f64>) {
        let penalties = self.domain.local_penalties();
        let (resolved, upper) = crate::estimate::rho_domain::resolvability_domain_from_gram_blocks(
            &fast_xt_diag_x(&self.design, &self.weights),
            self.blocks().into_iter().zip(&penalties),
            penalties.len(),
        );
        let mut lower = resolved.clone();
        // A corner that can't be factored moves no edge. The search meets the same refusal if it goes
        // there.
        if let Ok(free) = self.evaluate(resolved.view()) {
            let square = |values: ArrayView1<'_, f64>| {
                values.iter().zip(&self.weights).map(|(v, w)| w * v * v).sum::<f64>()
            };
            let residual = &self.y - &free.fitted;
            for response in 0..self.y.ncols() {
                let left = square(residual.column(response));
                let total = square(self.y.column(response));
                let rounding =
                    gam_linalg::roundoff::accumulation_band(self.domain.p_total, total.sqrt());
                if left.sqrt() > rounding {
                    let beta = free.coefficients.column(response).to_owned();
                    for (block, penalty) in self.domain.canonical_penalties.iter().enumerate() {
                        lower[block] =
                            lower[block].min(crate::estimate::rho_domain::lower_past_energy(
                                resolved[block],
                                left / self.nu,
                                penalty.quadratic(&beta, 1.0),
                            ));
                    }
                }
            }
        }
        (lower, upper)
    }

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
        let curvature = self.at_coefficients(&lambdas) * &self.penalty_spectrum;
        let scales = (&self.xtwx.diag() + &curvature).mapv(|value| value.sqrt().recip());
        let scaled_penalty = &curvature * &scales * &scales;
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

        let row_scales = scales.view().insert_axis(Axis(1));
        let scaled_rhs = &self.xtwy * &row_scales;
        let scaled_coefficients = factor.solve_mat(&scaled_rhs);
        // `q(s)` is quadratic in the scaled coefficients with Hessian `2N`, so the
        // solve's residual `ρ = N·ŝ − c` leaves `q(ŝ) = q* + ρᵀN⁻¹ρ` exactly.
        let normal_residual = normal.dot(&scaled_coefficients) - &scaled_rhs;
        let residual_excess =
            (&normal_residual * &inverse.dot(&normal_residual)).sum_axis(Axis(0));
        let coefficients = self.penalty_basis.dot(&(&scaled_coefficients * &row_scales));
        let fitted = self.design.dot(&coefficients);
        let residual = &self.y - &fitted;

        let blocks = self.blocks();
        let pull = &scaled_coefficients * &scaled_penalty.view().insert_axis(Axis(1));
        let products = &pull * &scaled_coefficients;
        let mut logdet_penalty = 0.0_f64;
        let mut logdet_penalty_magnitude = 0.0_f64;
        let mut energies = Array2::<f64>::zeros((f_blocks, self.y.ncols()));
        let mut traces = Array1::<f64>::zeros(f_blocks);
        let mut ranks = Array1::<f64>::zeros(f_blocks);
        let mut edf = Array1::<f64>::zeros(f_blocks);
        for (block, penalty) in self.domain.canonical_penalties.iter().enumerate() {
            let columns = blocks[block].clone();
            energies
                .row_mut(block)
                .assign(&products.slice(s![columns.clone(), ..]).sum_axis(Axis(0)));
            traces[block] =
                columns.map(|index| inverse[[index, index]] * scaled_penalty[index]).sum();
            edf[block] = penalty.block_dim() as f64 - traces[block];
            ranks[block] = penalty.rank() as f64;
            let logs = penalty.positive_eigenvalues.iter().map(|value| value.ln());
            logdet_penalty += logs.clone().sum::<f64>() + ranks[block] * rhos[block];
            logdet_penalty_magnitude +=
                logs.map(f64::abs).sum::<f64>() + ranks[block] * rhos[block].abs();
        }
        // q = y'Wy - b'K^-1b = r'Wr + beta'P beta, for each response.  The right-hand
        // form is a sum of non-negative terms and remains representable for nearly
        // interpolating designs; replacing a non-positive q by a floor would
        // change both the objective and the VJP, so the profile is refused.
        let q = self.weights.dot(&residual.mapv(|value| value * value)) + energies.sum_axis(Axis(0));
        if let Some(q) = q.iter().find(|&&q| !(q.is_finite() && q > 0.0)) {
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
        let inner_residual_energy = residual_excess
            .iter()
            .zip(&q)
            .map(|(excess, q)| {
                let relative = excess / q;
                if relative < 1.0 { -0.5 * self.nu * (-relative).ln_1p() } else { f64::INFINITY }
            })
            .sum::<f64>();

        let responses = self.y.ncols() as f64;
        let precisions = q.mapv(|q| self.nu / q);
        let weighted_energies = energies.dot(&precisions);
        let log_variances = q.mapv(|q| (2.0 * std::f64::consts::PI * q / self.nu).ln());
        let cost = 0.5
            * (self.nu * log_variances.mapv(|value| 1.0 + value).sum()
                + responses * (logdet_normal - logdet_penalty))
            + self.observation_measure.value;
        let gradient = 0.5 * (responses * (&traces - &ranks) + &weighted_energies);

        let trace_pairs = block_sums(&blocks, |row, column| {
            inverse[[row, column]]
                * inverse[[column, row]]
                * scaled_penalty[row]
                * scaled_penalty[column]
        });
        // `Σ_o τ_o·β_oᵀP_kK⁻¹P_jβ_o` over the responses, and `Σ_o τ_o²/ν·b_ko·b_jo`.
        let drawn = (&pull * &precisions).dot(&pull.t());
        let couplings = block_sums(&blocks, |row, column| inverse[[row, column]] * drawn[[row, column]]);
        let shared = (&energies * &precisions.mapv(|tau| tau * tau / self.nu)).dot(&energies.t());
        let mut hessian = Array2::<f64>::zeros((f_blocks, f_blocks));
        let mut hessian_magnitude = Array2::<f64>::zeros((f_blocks, f_blocks));
        for ((k, j), entry) in hessian.indexed_iter_mut() {
            let own = if k == j { responses * traces[k] + weighted_energies[k] } else { 0.0 };
            let trace_pair = responses * trace_pairs[[k, j]];
            let coupling = 2.0 * couplings[[k, j]];
            *entry = 0.5 * (own - trace_pair - coupling - shared[[k, j]]);
            hessian_magnitude[[k, j]] =
                0.5 * (own + trace_pair.abs() + coupling.abs() + shared[[k, j]]);
        }
        gam_linalg::matrix::symmetrize_in_place(&mut hessian);

        // The bands the Newton-decrement certificate decides against, each the growth factor of
        // this evaluation's longest accumulation (`n` rows into `XᵀWX` and `q`, `p²` products
        // into a solve or a trace) times the magnitudes of the terms its quantity is summed
        // from. The value also carries the exact excess the normal-equation residual leaves in
        // `q`. Its bar is its own rounding band: the decrement left to the minimum is certified
        // once one evaluation of `V` cannot resolve it. The paired backward
        // (`gaussian_reml_fit_blocks_backward_analytic`) is the envelope-theorem derivative,
        // exact only where `∂V/∂ρ = 0`, so the criterion's statistical resolution `1/(2n)`
        // would be too coarse a bar: every VJP would be off by `(∂V/∂ρ)·dρ̂/d(input)`.
        let growth = accumulation_growth(self.y.nrows() + p * p);
        // Each `y − Xβ` rounds in proportion to its terms, not to the residual they leave. Beside a
        // steep column the terms are a million times larger.
        let residual_growth = Array1::from_shape_fn(q.len(), |response| {
            let beta = coefficients.column(response);
            let moved = self
                .design
                .outer_iter()
                .zip(self.y.column(response))
                .zip(self.weights.iter().zip(residual.column(response)))
                .map(|((row, value), (&weight, &left))| {
                    let terms: f64 = row.iter().zip(&beta).map(|(x, beta)| (x * beta).abs()).sum();
                    2.0 * weight * left.abs() * (value.abs() + terms)
                })
                .sum::<f64>();
            accumulation_growth(p + 1) * moved / q[response]
        });
        let logdet_normal_magnitude = 2.0
            * (factor.diag().iter().map(|value| value.ln().abs()).sum::<f64>()
                + scales.iter().map(|value| value.ln().abs()).sum::<f64>());
        let objective_band = growth
            * (0.5
                * (self.nu * log_variances.mapv(|value| 1.0 + value.abs()).sum()
                    + responses * (logdet_normal_magnitude + logdet_penalty_magnitude))
                + self.observation_measure.value.abs())
            + 0.5 * self.nu * residual_growth.sum()
            + inner_residual_energy;
        let energy_growth = residual_growth.mapv(|value| growth + value) * &precisions;
        let gradient_band =
            0.5 * (growth * responses * (&traces + &ranks) + energies.dot(&energy_growth));
        let worst_growth = residual_growth.iter().fold(0.0_f64, |worst, &value| worst.max(value));
        let hessian_band = (growth + 2.0 * worst_growth)
            * hessian_magnitude.iter().map(|value| value * value).sum::<f64>().sqrt();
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
            bands: DecrementBands {
                objective: objective_band,
                tolerance: objective_band,
                gradient: gradient_band,
                hessian: hessian_band,
            },
            scaled_inverse: inverse,
            scales,
            precisions,
            energies,
            traces,
            trace_pairs,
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

/// Refuse an array of the wrong shape or with a non-finite entry.
fn require_finite_shape<S, D>(
    name: impl std::fmt::Display,
    array: &ndarray::ArrayBase<S, D>,
    shape: &[usize],
) -> Result<(), EstimationError>
where
    S: ndarray::Data<Elem = f64>,
    D: ndarray::Dimension,
{
    if array.shape() != shape {
        crate::bail_invalid_estim!("{name} has shape {:?}, expected {shape:?}", array.shape());
    }
    if let Some((index, value)) = array.indexed_iter().find(|(_, value)| !value.is_finite()) {
        crate::bail_invalid_estim!("{name}[{index:?}] must be finite; got {value}");
    }
    Ok(())
}

/// The column offset of every block and, last, the total width, for blocks of `n`
/// rows whose penalties match their widths.
fn block_offsets(
    designs: &[Array2<f64>],
    penalties: &[Array2<f64>],
    n: usize,
) -> Result<Vec<usize>, EstimationError> {
    let mut offsets = vec![0_usize];
    for (block, (design, penalty)) in designs.iter().zip(penalties).enumerate() {
        let width = design.ncols().max(1);
        require_finite_shape(format_args!("designs[{block}]"), design, &[n, width])?;
        require_finite_shape(format_args!("penalties[{block}]"), penalty, &[width, width])?;
        offsets.push(offsets[block] + width);
    }
    Ok(offsets)
}

/// Exact profiled Gaussian REML for a joint additive design with one
/// smoothing parameter per coefficient block. The columns of `y` are responses that share the
/// smoothing parameters, each with a variance of its own.
///
/// The scalar value, score, Hessian, and analytic backward all use the same
/// criterion
///
/// `V = 1/2 { sum_o nu [1 + log(2 pi q_o / nu)] + d (log|K| - log|P|_+) }`,
///
/// where `K = X'WX + P`, `P = blockdiag(lambda_k S_k)`, `d` is the number of responses and
/// `q_o = y_o'Wy_o - (X'Wy_o)' K^-1 (X'Wy_o)`.  The one-block case deliberately reduces
/// through the established grid-free scalar solver, making that algebraic
/// reduction exact rather than merely numerically close.
pub fn gaussian_reml_fit_blocks_exact(
    designs: &[Array2<f64>],
    penalties: &[Array2<f64>],
    y: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    init_rhos: Option<&[f64]>,
) -> Result<GaussianRemlBlocksResult, EstimationError> {
    let profile = GaussianRemlBlocksProfile::new(designs, penalties, y, weights)?;
    if let Some(rhos) = init_rhos {
        require_finite_shape("init_rhos", &ArrayView1::from(rhos), &[designs.len()])?;
    }
    if designs.len() == 1 {
        // The scalar solver whitens by X'WX.  Certify that exact matrix before
        // delegating so this block entry point rejects a singular Gram with
        // the certified factorization's diagnosis.
        let xtwx = fast_xt_diag_x(&profile.design, &profile.weights);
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
        let one = gaussian_reml_multi_closed_form(
            profile.design.view(),
            y,
            penalties[0].view(),
            Some(profile.weights.view()),
            init_rhos.map(|rhos| rhos[0]),
        )?;
        let lambdas = Array1::from_elem(1, one.lambda);
        profile.domain.certify_joint_coefficient_map(
            profile.design.view(),
            profile.weights.view(),
            lambdas.view(),
        )?;
        return Ok(GaussianRemlBlocksResult {
            coefficients: one.coefficients,
            fitted: one.fitted,
            lambdas,
            log_lambdas: Array1::from_elem(1, one.rho),
            reml_score: one.reml_score,
            edf: Array1::from_elem(1, one.edf),
        });
    }

    let (rho_lower, rho_upper) = profile.rho_domain();
    // One start: the caller's ρ, else the commensurate-curvature start of each
    // block (its data-curvature trace against its penalty trace), clamped into
    // the block's resolvability domain. The certified outer search refines it.
    let start_rho = match init_rhos {
        Some(rhos) => Array1::from_iter(rhos.iter().copied()),
        None => Array1::from_iter(profile.blocks().into_iter().map(|block| {
            crate::seeding::commensurate_curvature_rho(
                profile.xtwx.diag(),
                block.clone(),
                profile.penalty_spectrum.slice(s![block]).sum(),
            )
            .unwrap_or(0.0)
        })),
    };
    let start_rho = Array1::from_iter(
        start_rho.iter().enumerate().map(|(k, rho)| rho.clamp(rho_lower[k], rho_upper[k])),
    );
    // The minimiser is `opt`'s Newton trust region on the exact profiled jet,
    // projected onto each strength's resolvability domain, certified by the
    // Newton decrement against the jet's own rounding bands. No iteration budget
    // and no step clamp; anything short of a certified stationary point is a typed
    // error carrying the last iterate, resumable through `init_rhos`. A projection
    // writes the bound itself, so a strength is on its face exactly when it equals it.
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
        coefficients: final_eval.coefficients,
        fitted: final_eval.fitted,
        lambdas: final_eval.lambdas,
        log_lambdas: solution.final_point,
        reml_score: final_eval.cost,
        edf: final_eval.edf,
    })
}

/// The symmetric average `0.5 (S + Sᵀ)` of a penalty matrix.
///
/// The eigendecomposition, the pseudo-determinant `log|S|₊`, the rank detector and every VJP
/// assume `S = Sᵀ`, so every entry point that takes a penalty replaces it with this average
/// first. An asymmetric input is thereby defined to mean its symmetric average.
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
    /// Forward-error bound on `reml_score`, accumulated by the evaluator that produced it from
    /// the magnitudes of the log-determinants it differenced and the cancellation that formed
    /// each profiled deviance (#2729).
    ///
    /// `None` means that no bound was accumulated, as for a result rebuilt from a wire format.
    /// A consumer that compares two REML scores must treat it as "no established resolution",
    /// never as zero.
    pub reml_score_roundoff: Option<f64>,
    pub reml_grad_lambda: f64,
    pub reml_hess_lambda: f64,
    pub reml_grad_rho: f64,
    pub reml_hess_rho: f64,
    /// Forward-error bound on `reml_hess_rho`, accumulated by the same evaluator from the same
    /// term bounds; `None` as in `reml_score_roundoff`. The implicit λ̂-root channel
    /// `−V_ρθ/V_ρρ` divides by this curvature, and a curvature not resolved above its own bound
    /// does not identify that channel.
    pub reml_hess_rho_roundoff: Option<f64>,
    pub edf: f64,
    pub sigma2: Array1<f64>,
    pub cache: GaussianRemlEigenCache,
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
    /// with weight `0` are excluded (see [`weighted_row_count`]).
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
    /// the very additions and cancellations that produced it (#2729). A score
    /// compared against another score is only a decision above this magnitude;
    /// below it the comparison has no digits left.
    cost_roundoff: f64,
    /// Forward-error bound on `hess`, accumulated in lock-step with it from the
    /// same term bounds. A ρ-curvature at or below this magnitude was not
    /// resolved by the evaluation that produced it, so the implicit λ̂-root
    /// channel it would divide by is not identified.
    hess_roundoff: f64,
}

/// A single Gaussian closed-form REML objective term: its analytic value, ρ-gradient and
/// ρ-Hessian, returned from one function body so that they cannot drift apart. The terms are
/// accumulated through [`ObjectiveEval`].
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
    /// Forward-error bound on `hess`, from the same intermediates. The ρ-Hessian decides
    /// whether the implicit λ̂-root channel is differentiable at all, and a curvature inside
    /// its own rounding does not answer that.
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
pub(crate) fn finish_gaussian_reml_weight_vjp(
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
/// The profiled residual is defined as `dp_j(ρ) = ywy_j − Σ_i c²_ij·v_i(ρ)`, a DIFFERENCE of
/// two quantities that become equal as ρ → −∞ on a design that interpolates its response
/// (`p = n`), so it loses every significant digit where the smoothing search needs it
/// (gam#2585).
///
/// `ModalKernels` guarantees `u + v == 1` exactly, one being built as `1 − other`, so the
/// identity
///
/// ```text
/// dp_j(ρ) = (ywy_j − Σ_i c²_ij) + Σ_i c²_ij·u_i(ρ) = r0_j + Σ_i c²_ij·u_i(ρ)
/// ```
///
/// is exact algebra, and the right-hand form is a SUM OF NON-NEGATIVES: `r0_j` is the
/// unpenalized residual deviance (`≥ 0`, exactly `0` for a saturated design) and every
/// `u_i ≥ 0`. Nor is `r0_j` formed as `ywy_j − Σ_i c²_ij`: `Σc²` carries the design's condition
/// number times `eps·ywy` when `c` comes from the semi-normal equations (#2280). The caller
/// supplies `r0_j` as the sum of squares [`rotated_weighted_response`] returns, so nothing in
/// `dp_j` cancels.
///
/// Shared by the evaluator, the domain check, the profiled dispersion and the interval
/// enclosure, which must all bound the same expression.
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
    dispersion_term_from_parts(
        parts,
        ywy[output],
        cache.penalty_eigenvalues.len(),
        nu,
    )
}

/// The dispersion term of a residual decomposition whose ρ-dependent sums ran over
/// `summands` terms, for a response of weighted energy `ywy`.
fn dispersion_term_from_parts(
    parts: DispersionResidualParts,
    ywy: f64,
    summands: usize,
    nu: f64,
) -> TermDerivs {
    let dp = parts.unpenalized_residual + parts.penalized_residual;
    let value = 0.5 * nu * (1.0 + (2.0 * std::f64::consts::PI * dp / nu).ln());
    // #2729. `dp` is built from components of the rotated response, whose rounding is
    // relative to the whole response, so its ABSOLUTE error is set by `ywy + Σ c²`,
    // not by `dp` itself. Two multiplies and one accumulation per eigendirection, the
    // residual's accumulation and one addition.
    let operation_count = summands.saturating_mul(3).saturating_add(3);
    let dp_magnitude = ywy.abs() + parts.total_c2.abs() + parts.penalized_residual.abs();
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
        accumulation_growth(summands.saturating_mul(per_direction).saturating_add(1))
    };
    let dp_relative_roundoff = dp_roundoff / dp;
    let a = parts.dp_hess / dp;
    let b = parts.dp_grad / dp;
    let a_roundoff = hess_terms(11) * parts.dp_hess_magnitude / dp + a.abs() * dp_relative_roundoff;
    let b_roundoff = hess_terms(9) * parts.dp_grad / dp + b.abs() * dp_relative_roundoff;
    // `a` and `b` price the error; the value itself is formed without re-associating them.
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
    let y = y.insert_axis(Axis(1));
    let result = gaussian_reml_multi_closed_form(x, y, penalty, weights, init_rho)?;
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
    let init_lambda = init_rho.map(f64::exp);
    gaussian_reml_multi_closed_form_with_cache(x, y, penalty, weights, init_lambda, None)
}

pub fn gaussian_reml_multi_closed_form_with_cache(
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    init_lambda: Option<f64>,
    eigen_cache: Option<&GaussianRemlEigenCache>,
) -> Result<GaussianRemlMultiResult, EstimationError> {
    let prepared = prepare_gaussian_reml(x, y, penalty, weights, eigen_cache)?;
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
    // The implicit-function channel dλ̂/d(inputs) = −V_ρθ/V_ρρ is the derivative of an INTERIOR
    // stationary root only. Two selections break its premise:
    //
    // * ρ̂ at a wall of its domain: the selection is locally constant, so dλ̂/d(inputs) = 0
    //   exactly;
    // * unusable ρ-curvature (flat or rank-zero penalty): λ̂ is not identified.
    //
    // Neither invalidates the FIXED-ρ explicit VJPs (coefficients and fitted values still
    // depend on X, y, W at the selected λ), so only the λ̂-root channel is suppressed below.
    // The closed-form selector evaluates both walls exactly, from the same domain it reports in
    // `rho_domain`, so a railed rho-hat is the wall value itself (#2469).
    let rho_at_bound = fit.rho == fit.rho_domain.0 || fit.rho == fit.rho_domain.1;
    // "Usable ρ-curvature" is a question about resolution. A Hessian at or below its own
    // forward error was not measured, so the quotient `−V_ρθ/V_ρρ` would divide by noise. A
    // result carrying no bound has no established resolution and is not usable.
    let implicit_rho_usable = fit.reml_hess_rho.is_finite()
        && fit
            .reml_hess_rho_roundoff
            .is_some_and(|band| fit.reml_hess_rho.abs() > band)
        && !rho_at_bound;
    let weight = gaussian_reml_weights(n, weights)?;
    let inverse_hessian = gaussian_reml_inverse_hessian_from_cache(&fit.cache, lambda)?;
    // Backward sees the same symmetric S the forward used. Canonicalize on
    // entry so an asymmetric input (e.g. a single-entry gradcheck perturbation
    // around a symmetric base) cannot leak into the per-helper VJPs.
    let penalty_owned = canonicalize_penalty(penalty);
    let penalty = penalty_owned.view();
    let beta = &fit.coefficients;
    let residual = y.to_owned() - &fit.fitted;
    // Match the forward's REML residual DoF: zero prior-weight rows are excluded
    // from the effective sample size (see `weighted_row_count`), so the
    // adjoint of `ν` uses the same count the forward used.
    let nu = weighted_row_count(weight.view()) as f64 - fit.cache.nullity as f64;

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

    // The forward consumes `S` only through `S_canon = 0.5 (S + Sᵀ)`, so by the chain rule the
    // gradient with respect to the input `S` is `0.5 (G + Gᵀ)`, where `G = ∂L/∂S_canon` is what
    // the per-helper VJPs accumulate.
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

/// The Moore–Penrose inverse `S⁺`, the matrix with `d log|S|₊ = tr(S⁺·dS)`.
///
/// The pencil's modes give `G = M·diag(δ⁺)·Mᵀ`, which satisfies `SGS = S` but is
/// oblique: its range is not range(S). The two agree against a `dS` that leaves
/// null(S) in place and differ, in sign as well as size, against one that rotates
/// it. With `R` an orthonormal basis of range(S), `S⁺ = RRᵀ·G·RRᵀ`.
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
    let null_modes: Vec<usize> = (0..data_rank).filter(|eig| spectrum.get(*eig) == 0.0).collect();
    if null_modes.is_empty() {
        return Ok(inverse);
    }
    if null_modes.len() == p {
        return Ok(Array2::zeros((p, p)));
    }
    let null_basis = cache.coefficient_basis.select(Axis(1), &null_modes);
    let (range_basis, null_rank) = gam_linalg::faer_ndarray::rrqr_nullspace_basis(&null_basis)
        .map_err(EstimationError::LinearSystemSolveFailed)?;
    if null_rank != null_modes.len() {
        crate::bail_invalid_estim!(
            "Gaussian REML penalty pseudoinverse: {} penalty-null modes span only {null_rank} \
             directions",
            null_modes.len()
        );
    }
    let projected = dense_ab(
        dense_atb(range_basis.view(), inverse.view()).view(),
        range_basis.view(),
    );
    let half = dense_ab(range_basis.view(), projected.view());
    Ok(canonicalize_penalty(dense_ab(half.view(), range_basis.t()).view()))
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

/// Whether `rho` is a face of its search domain, to the rounding of a round trip
/// through `λ`.
pub(crate) fn rho_is_box_active(rho: f64, (lower, upper): (f64, f64)) -> bool {
    rho <= lower + f64::EPSILON * lower.abs().max(1.0)
        || rho >= upper - f64::EPSILON * upper.abs().max(1.0)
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
    xtwx_fingerprint: u64,
) -> Result<GaussianRemlEigenCache, EstimationError> {
    let lower = range.factor.upper.t().to_owned();
    let Some(range_basis) = range.range_basis.as_ref() else {
        return gaussian_reml_eigen_cache_from_lower(lower, penalty, xtwx_fingerprint);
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
        gaussian_reml_eigen_cache_from_lower(lower, schur.view(), xtwx_fingerprint)?;
    let natural_rank = natural_eigenvalues
        .iter()
        .filter(|&&value| value > natural_tolerance)
        .count();
    if natural_rank != data_null_basis.ncols() + cache.penalty_rank {
        return Err(unidentified());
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

/// `ν = rows − dim null(S)`. Without a residual degree of freedom the unpenalized
/// directions reproduce the response at every `λ`, and there is no scale to profile.
fn residual_degrees_of_freedom(rows: usize, nullity: usize) -> Result<f64, EstimationError> {
    if rows <= nullity {
        return Err(EstimationError::ModelIsUnidentified {
            context: "there are no more rows of positive weight than unpenalized directions",
        });
    }
    Ok((rows - nullity) as f64)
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

/// The eigen cache of the lower Cholesky factor `L` of `XᵀWX`.
pub(crate) fn gaussian_reml_eigen_cache_from_lower(
    lower: Array2<f64>,
    penalty: ArrayView2<'_, f64>,
    xtwx_fingerprint: u64,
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
    // S = C'C. Singular values of C L^-T preserve relative accuracy
    // without forming the ill-conditioned squared operator L^-1 S L^-T.
    let root_transpose = Array2::from_shape_fn((p, p), |(row, col)| {
        if col < nullity {
            0.0
        } else {
            natural_eigenvectors[[row, col]] * natural_eigenvalues[col].sqrt()
        }
    });
    let whitened_root = forward_substitution_lower_matrix(&lower, &root_transpose);
    let (_, singular, vt) = whitened_root
        .t()
        .svd(false, true)
        .map_err(EstimationError::EigendecompositionFailed)?;
    let vt = vt.ok_or_else(|| {
        EstimationError::FitResultInvariantViolated(
            "the whitened penalty root's SVD returned no right factor although one was requested"
                .to_string(),
        )
    })?;
    let mut penalty_eigenvalues = Array1::from_shape_fn(p, |col| singular[p - 1 - col].powi(2));
    let eigenvectors = Array2::from_shape_fn((p, p), |(row, col)| vt[[p - 1 - col, row]]);
    // The rank tolerance is RELATIVE to the largest eigenvalue, with no absolute floor. A floor
    // would classify genuine modes of a small-scale penalty as null (a Wahba pseudo-spline with
    // `m = 4` has entries near 3e-4) and break REML's invariance under `S → c·S`.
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
    let logdet_penalty_positive = natural_eigenvalues.iter().skip(nullity)
        .map(|value| value.ln()).sum();
    let coefficient_basis = back_substitution_lower_transpose_matrix(&lower, &eigenvectors);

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
    let n_effective = weighted_row_count(weight.view());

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
            cache.clone()
        }
        None => gaussian_reml_eigen_cache_from_design_range(
            &range, penalty, array2_bits_fingerprint(&xtwx),
        )?,
    };
    let factor = range.factor;
    residual_degrees_of_freedom(n_effective, cache.nullity)?;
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

/// Roundoff resolution of the profiled residual deviance `dp_j` for one output: the magnitude
/// at or below which `dp_j` carries no significant digit.
///
/// `dp_j = r0_j + Σ_i c²_ij·u_i` is accumulated from the components of the rotated response
/// `Qᵀ·W½y_j`, whose squares sum to `ywy_j` (see [`rotated_weighted_response`]). The absolute
/// sum of its terms is at most `ywy_j + Σ_i c²_ij ≤ 2·ywy_j`, so under the standard
/// `γ_m = m·eps/(1 − m·eps)` model the accumulated error is bounded by `γ_m · 2·ywy_j`.
///
/// The operation count is that of `reml_deriv_enclosure` (`64 + 32·(n_eig · n_out)`, here at
/// `n_out = 1` because the check is per output). The result is proportional to `ywy_j`, so the
/// bar is invariant to the scale of `y`.
fn profile_residual_resolution(cache: &GaussianRemlEigenCache, ywy_output: f64) -> f64 {
    let operations =
        64usize.saturating_add(32usize.saturating_mul(cache.penalty_eigenvalues.len()));
    let n_eps = (operations as f64) * f64::EPSILON;
    if !(ywy_output.is_finite() && ywy_output >= 0.0) || n_eps >= 1.0 {
        return f64::INFINITY;
    }
    (n_eps / (1.0 - n_eps)) * 2.0 * ywy_output
}

/// Certify that every profiled residual is RESOLVABLY positive at `rho`. Residual deviance is
/// monotone increasing in rho, so validating the lower search boundary certifies the
/// log-dispersion domain on the entire window.
///
/// A perfect fit has no finite profiled Gaussian scale: `σ̂² → 0`, `V = ½ν·log(2π·dp/ν) → −∞`,
/// and every smoothing candidate ties at `−∞`. It must be refused, and `dp > 0.0` does not do
/// that: on a perfect fit that predicate reads the sign of the last rounding, and accepting it
/// would carry a `σ̂²` of pure roundoff into the dominant term of the score (#2723). The bar is
/// therefore [`profile_residual_resolution`], the arithmetic resolution of `dp` itself. It
/// answers whether `dp` is resolved, not how reliable the score built on it is, which is a
/// wider band (`≈ ½ν·eps/τ`).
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
// Analytic kernel enclosures plus operation-count roundoff padding find every stationary point:
// a successful return isolates the stationary structure to the stated finite-window resolution,
// and an ambiguous cell refuses the fit through a typed convergence error.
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

/// ρ-bracket resolution shared by the enumeration recursion depth and the safeguarded-Newton
/// stop: a bracket narrower than `RHO_BRACKET_RESOLUTION·(1+|ρ|)` is treated as converged. ρ =
/// ln λ is O(1)–O(10), so 1e-12 pins λ̂ to about 12 significant figures; below that the cost
/// ordering of two ρ candidates is rounding noise.
const RHO_BRACKET_RESOLUTION: f64 = 1.0e-12;

/// ⌈log₂(range/resolution)⌉: how many bisections take the window down to the bracket resolution.
fn dfs_max_depth(range: f64, resolution: f64) -> usize {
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

/// Analytic per-eigenvalue ranges of the `V′`/`V″` kernels over a monotone log-`t` window
/// (derived above): `u=t/(1+t)` ↑, `w=t/(1+t)²` unimodal (peak ¼ at t=1), `k=t(1−t)/(1+t)³`
/// with interior extrema at t = 2 ± √3.
///
/// `v=1/(1+t)` is absent because the residual deviance is enclosed through `dp = r0 + Σ c²·u`,
/// never through the cancelling `dp = ywy − Σ c²·v`.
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
    reml_deriv_enclosure_with_fixed_energy(
        cache,
        unpenalized_residual,
        projected_rhs_squared,
        n_outputs,
        n_effective as f64 - cache.nullity as f64,
        0.0,
        a,
        b,
    )
}

/// [`reml_deriv_enclosure`] for a deviance that also carries the penalty
/// energy `e^ρ·fixed_penalty_energy` of an affine coefficient face
/// ([`AffineFaceReml`]).
fn reml_deriv_enclosure_with_fixed_energy(
    cache: &GaussianRemlEigenCache,
    unpenalized_residual: ArrayView1<'_, f64>,
    projected_rhs_squared: ArrayView2<'_, f64>,
    logdet_output_count: usize,
    dispersion_dof: f64,
    fixed_penalty_energy: f64,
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
        if fixed_penalty_energy > 0.0 {
            // `e^ρκ` is its own first and second ρ-derivative, and increasing.
            let Some(fixed) = nonnegative_product_interval(
                fixed_penalty_energy,
                Interval {
                    lo: round_down(a.exp()).max(0.0),
                    hi: round_up(b.exp()),
                },
            ) else {
                return (Interval::entire(), Interval::entire());
            };
            num_lo = add_down(num_lo, fixed.lo);
            num_hi = add_up(num_hi, fixed.hi);
            su_lo = add_down(su_lo, fixed.lo);
            su_hi = add_up(su_hi, fixed.hi);
            dph_lo = add_down(dph_lo, fixed.lo);
            dph_hi = add_up(dph_hi, fixed.hi);
        }
        // dp is monotone increasing, and it is enclosed through the SAME `r0 + Σ c²·u`
        // decomposition the evaluator uses (see `dispersion_residual_parts`). A bound on the
        // cancelling form `ywy − Σ c²·v` goes non-positive near the small-λ end of a saturated
        // design, and the enclosure would collapse to the entire line.
        //
        // `r0` is a CONSTANT here, the value the evaluator reads, and enters as a point (#2694,
        // #2703). The search certifies the stationary structure of the objective AS EVALUATED:
        // every cell is audited against the computed endpoint jets, and the returned ρ̂ builds
        // the computed fit. A bracket over the digits lost in `ywy − Σc²` would have the same
        // width in every cell, so no bisection could remove it: `num_hi/dp_lo` would read `1.0`
        // whatever the data, and `V′`'s enclosure would be `half_nu` wide even at zero cell
        // width.
        //
        // Roundoff is priced by `conservative_interval` at the end of this function.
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
        // This route makes NO stationarity comparison, so it reports no bound (#2458, #2530):
        // it accepts on `width <= resolution * scale`, a bracket width in rho, and every
        // refusal above is a bracket, enclosure or representability failure.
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
fn enumerate_and_select_rho(
    eval: impl Fn(f64) -> ObjectiveEval,
    enclose: impl Fn(f64, f64) -> (Interval, Interval),
    init_rho: Option<f64>,
    (lower, upper): (f64, f64),
) -> Result<f64, EstimationError> {
    // The bisection depth follows the domain's width at the bracket resolution (#2812).
    let max_depth = dfs_max_depth(upper - lower, RHO_BRACKET_RESOLUTION);
    let cap = max_depth + 4;
    let lower_eval = eval(lower);
    let upper_eval = eval(upper);
    // Every cell carries the objective jets of BOTH its endpoints. A bisection shares three of
    // its four child endpoints with the parent, so the DFS evaluates each ρ point exactly once;
    // each evaluation is an O(p) sweep over the penalty spectrum (#2585).
    //
    // Each endpoint also carries a POINT enclosure of `V′` there, `enclose(x, x)`, which has no
    // cell-width looseness, only the roundoff budget. It is the anchor of the mean-value
    // tightening below.
    let lower_point = enclose(lower, lower).0;
    let upper_point = enclose(upper, upper).0;
    let mut stack = vec![
        (
            lower,
            lower_eval,
            lower_point,
            upper,
            upper_eval,
            upper_point,
            0usize,
        );
        cap
    ];
    let mut top = 1usize;

    let (mut best_rho, mut best_eval) = if upper_eval.cost < lower_eval.cost {
        (upper, upper_eval)
    } else {
        (lower, lower_eval)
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
        // The direct enclosure bounds `V′ = g1 + ½ν·(dp′/dp)` by bounding the ratio's numerator
        // and denominator independently, so its width floors at `≈ ν·h` for a cell of width
        // `h`. Where `V′` itself is far smaller than `ν·h`, as on the whole small-λ stretch of
        // a saturated design, whose `V′` decays like `e^ρ`, no cell could be pruned until
        // `h ≲ |V′|/ν`, and the search would visit `∫ν/|V′| dρ ≈ 10⁷–10⁸` cells (gam#2585).
        //
        // `V″` lies inside `dvv` on the cell and both exact endpoint jets are in hand, so the
        // mean value theorem gives a second sound enclosure of width `(dvv.hi − dvv.lo)·h`,
        // which vanishes faster than the cell. The intersection of two sound enclosures is
        // sound and contains both endpoint jets, so the containment audit below is unaffected.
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
        let at_floor = depth >= max_depth
            || (b - a) <= RHO_BRACKET_RESOLUTION * (1.0 + a.abs().max(b.abs()));
        if !monotone && at_floor {
            return Err(profile_search_refusal(
                &eval,
                0.5 * (a + b),
                format!(
                    "stationary structure remained non-monotone on [{a}, {b}] at rho resolution {} \
                     after {cells_visited} branch-and-bound cells ({evaluations} objective \
                     evaluations, deepest bisection {deepest}, {unbounded_enclosures} cells whose \
                     derivative enclosure was unbounded)",
                    RHO_BRACKET_RESOLUTION
                ),
            ));
        }

        if monotone {
            let crosses = (ea.grad <= 0.0 && eb.grad >= 0.0) || (ea.grad >= 0.0 && eb.grad <= 0.0);
            if crosses {
                let hint = init_rho.filter(|rho| rho.is_finite() && *rho >= a && *rho <= b);
                let root = refine_stationary_rho_core(&eval, a, b, RHO_BRACKET_RESOLUTION, hint)?;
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
        lower,
        upper,
        max_depth,
    );

    if !(best_eval.cost.is_finite() && best_eval.grad.is_finite()) {
        return Err(EstimationError::InvalidInput(
            "Gaussian REML profiled search produced no finite candidate".to_string(),
        ));
    }
    Ok(best_rho)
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
    Ok((enumerate_and_select_rho(eval, enclose, init_rho, domain)?, domain))
}

/// `ln λ` at the global minimum of the REML criterion of a one-response problem given as its
/// spectrum: each mode `(δ, c²)` has `δ > 0` and adds `ln(1 + λδ) − ln λ` to the log-determinant
/// and `c²·λδ/(1 + λδ)` to the residual. `response_energy` is the size of the response, against
/// which the residual has to be resolved.
pub(crate) fn reml_log_lambda_of_spectrum(
    modes: &[(f64, f64)],
    unpenalized_residual: f64,
    response_energy: f64,
    residual_degrees_of_freedom: usize,
) -> Result<f64, EstimationError> {
    let no_basis = Array2::zeros((0, 0));
    optimize_rho(
        &GaussianRemlPrepared {
            cache: GaussianRemlEigenCache {
                penalty_eigenvalues: modes.iter().map(|mode| mode.0).collect(),
                eigenvectors: no_basis.clone(),
                coefficient_basis: no_basis.clone(),
                data_null_basis: no_basis.clone(),
                xtwx_fingerprint: 0,
                penalty_fingerprint: 0,
                logdet_xtwx: 0.0,
                logdet_penalty_positive: 0.0,
                penalty_rank: modes.len(),
                nullity: 0,
            },
            ywy: Array1::from_elem(1, response_energy),
            projected_rhs_squared: Array2::from_shape_fn((modes.len(), 1), |(mode, _)| modes[mode].1),
            projected_rhs: no_basis,
            unpenalized_residual: Array1::from_elem(1, unpenalized_residual),
            n_effective: residual_degrees_of_freedom,
            n_outputs: 1,
            observation_measure: gaussian_reml_observation_measure(Array1::zeros(0).view(), 1),
        },
        None,
    )
    .map(|(rho, _)| rho)
}

/// The REML objective with one profiled dispersion per response column.
fn evaluate_reml_parts(
    cache: &GaussianRemlEigenCache,
    ywy: ArrayView1<'_, f64>,
    unpenalized_residual: ArrayView1<'_, f64>,
    projected_rhs_squared: ArrayView2<'_, f64>,
    n_effective: usize,
    n_outputs: usize,
    rho: f64,
) -> ObjectiveEval {
    let d = n_outputs as f64;
    let dispersion_dof = n_effective as f64 - cache.nullity as f64;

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

/// Vector–Jacobian products of [`gaussian_reml_fit_blocks_exact`], back to the
/// design blocks, penalty blocks, responses, and weights.
pub struct GaussianRemlBlocksBackwardAnalytic {
    pub grad_designs: Vec<Array2<f64>>,
    pub grad_penalties: Vec<Array2<f64>>,
    pub grad_y: Array2<f64>,
    /// Cotangent on the fixed positive-weight support; excluded rows are zero.
    /// Activating an excluded observation is not a differentiable perturbation.
    pub grad_weights: Array1<f64>,
}

/// Analytic backward of [`gaussian_reml_fit_blocks_exact`].
///
/// Computes VJPs of (coefficients, fitted, lambdas, log_lambdas, reml_score,
/// edf) back to (design_blocks, penalty_blocks, y, weights) at the converged log-λ vector, from
/// the same evaluation as the forward. The losses at fixed strengths come first. How the strengths
/// themselves follow the inputs is the implicit derivative of the criterion's stationary point: with
/// `α = ∂L/∂ρ` it adds `Σ_k z_k·∂V/∂ρ_k` to the loss, `z = −(∂²V/∂ρ²)⁻¹α`.
pub fn gaussian_reml_fit_blocks_backward_analytic(
    designs: &[Array2<f64>],
    penalties: &[Array2<f64>],
    y: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    rhos: &[f64],
    grad_coefficients: Option<ArrayView2<'_, f64>>,
    grad_fitted: Option<ArrayView2<'_, f64>>,
    grad_lambdas: Option<ArrayView1<'_, f64>>,
    grad_log_lambdas: Option<ArrayView1<'_, f64>>,
    grad_reml_score: f64,
    grad_edf: Option<ArrayView1<'_, f64>>,
) -> Result<GaussianRemlBlocksBackwardAnalytic, EstimationError> {
    let profile = GaussianRemlBlocksProfile::new(designs, penalties, y, Some(weights))?;
    let blocks = profile.blocks();
    let (n, p) = profile.design.dim();
    let responses = y.ncols();
    require_finite_shape("log_lambdas", &ArrayView1::from(rhos), &[blocks.len()])?;
    if let Some(seed) = grad_coefficients {
        require_finite_shape("grad_coefficients", &seed, &[p, responses])?;
    }
    if let Some(seed) = grad_fitted {
        require_finite_shape("grad_fitted", &seed, &[n, responses])?;
    }
    for (name, seed) in [
        ("grad_lambdas", grad_lambdas),
        ("grad_log_lambdas", grad_log_lambdas),
        ("grad_edf", grad_edf),
    ] {
        if let Some(seed) = seed {
            require_finite_shape(name, &seed, &[blocks.len()])?;
        }
    }
    if !grad_reml_score.is_finite() {
        crate::bail_invalid_estim!("grad_reml_score must be finite; got {grad_reml_score}");
    }

    // The one-block forward is an exact algebraic reduction through the scalar closed-form
    // solver, so its VJP reduces through the same implementation and shares its root selection
    // and boundary semantics.
    if blocks.len() == 1 {
        let lambda = gam_problem::checked_exp_log_strength(rhos[0])
            .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
        let upstream_lambda = grad_lambdas.map_or(0.0, |gradient| gradient[0])
            + grad_log_lambdas.map_or(0.0, |gradient| gradient[0] / lambda);
        let fit = gaussian_reml_multi_closed_form_with_cache(
            profile.design.view(),
            y,
            penalties[0].view(),
            Some(weights),
            Some(lambda),
            None,
        )?;
        let backward = gaussian_reml_multi_closed_form_backward_from_fit(
            profile.design.view(),
            y,
            penalties[0].view(),
            Some(weights),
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

    // Everything below is in the eigenbasis of the penalties, where `P` is diagonal.
    let at = profile.evaluate(ArrayView1::from(rhos))?;
    let basis = &profile.penalty_basis;
    let design = profile.design.dot(basis);
    let beta = basis.t().dot(&at.coefficients);
    let penalty = profile.at_coefficients(&at.lambdas) * &profile.penalty_spectrum;
    let inverse = Array2::from_shape_fn((p, p), |(row, column)| {
        at.scales[row] * at.scaled_inverse[[row, column]] * at.scales[column]
    });
    let penalized = &beta * &penalty.view().insert_axis(Axis(1));
    let count = responses as f64;

    // `u = K⁻¹·∂L/∂β` carries what the loss asks of the coefficients to the inputs.
    let mut asked = Array2::<f64>::zeros((p, responses));
    if let Some(seed) = grad_coefficients {
        asked += &basis.t().dot(&seed);
    }
    if let Some(seed) = grad_fitted {
        asked += &design.t().dot(&seed);
    }
    let mut adjoint = inverse.dot(&asked);

    let edf_seed = grad_edf.map_or_else(|| Array1::zeros(blocks.len()), |seed| seed.to_owned());
    let mut alpha = edf_seed.dot(&at.trace_pairs) - &edf_seed * &at.traces;
    if let Some(seed) = grad_lambdas {
        alpha += &(&seed * &at.lambdas);
    }
    if let Some(seed) = grad_log_lambdas {
        alpha += &seed;
    }
    let followed = &adjoint * &penalized;
    for (value, block) in alpha.iter_mut().zip(&blocks) {
        *value -= followed.slice(s![block.clone(), ..]).sum();
    }
    if let Some((block, value)) = alpha.iter().enumerate().find(|(_, value)| !value.is_finite()) {
        crate::bail_invalid_estim!("rho adjoint seed for block {block} is non-finite: {value}");
    }

    // A strength on a face of its ρ domain is the face itself, which does not follow
    // the response, so it has no implicit root. Its own curvature there is rounding,
    // and solving with it would amplify the seed by its inverse.
    let (rho_lower, rho_upper) = profile.rho_domain();
    let free: Vec<usize> = (0..blocks.len())
        .filter(|&block| !rho_is_box_active(rhos[block], (rho_lower[block], rho_upper[block])))
        .collect();
    let mut implicit = Array1::<f64>::zeros(blocks.len());
    if free.iter().any(|&block| alpha[block] != 0.0) {
        // Preserve every signed curvature direction exactly; a singular Hessian
        // means this VJP is not identified and must fail, rather than silently
        // replacing its spectrum with a floored one.
        let solution = gam_linalg::utils::certified_symmetric_solve(
            &at.hessian.select(Axis(0), &free).select(Axis(1), &free),
            gam_linalg::roundoff::SymmetricAssembly::Mirrored,
            &alpha.select(Axis(0), &free),
            "block Gaussian REML outer-rho adjoint",
        )
        .map(gam_linalg::utils::CertifiedSymmetricSolution::into_solution)
        .map_err(|error| {
            EstimationError::InvalidInput(format!(
                "block Gaussian REML outer-rho adjoint is not exactly solvable: {error}"
            ))
        })?;
        for (&block, &value) in free.iter().zip(&solution) {
            implicit[block] = -value;
        }
        let moved = &penalized * &profile.at_coefficients(&implicit).insert_axis(Axis(1));
        adjoint += &(&inverse.dot(&moved) * &at.precisions);
    }

    // `∂L/∂q` of each response, and the kernel `G` of `∂L = tr(G·∂K)`.
    let pull = implicit.dot(&at.energies);
    let of_variance = Array1::from_shape_fn(responses, |response| {
        let precision = at.precisions[response];
        0.5 * precision * (grad_reml_score - precision / profile.nu * pull[response])
    });
    let of_traces = &edf_seed - &(&implicit * (0.5 * count));
    let shrunk = &inverse * &(&penalty * &profile.at_coefficients(&of_traces));
    let crossed = beta.dot(&adjoint.t());
    let kernel = shrunk.dot(&inverse) + &inverse * (0.5 * grad_reml_score * count)
        - (&crossed + &crossed.t()) * 0.5;

    let residual = &profile.y - &at.fitted;
    let through = design.dot(&kernel);
    let reached = design.dot(&adjoint);
    let mut grad_design = 2.0 * &through + profile.y.dot(&adjoint.t())
        - 2.0 * (&residual * &of_variance).dot(&beta.t());
    let mut grad_y = 2.0 * (&residual * &of_variance) + &reached;
    let row_weights = profile.weights.view().insert_axis(Axis(1));
    grad_design *= &row_weights;
    grad_y *= &row_weights;
    if let Some(seed) = grad_fitted {
        grad_design += &seed.dot(&beta.t());
    }
    let grad_design = grad_design.dot(&basis.t());
    let mut grad_weights = (&design * &through).sum_axis(Axis(1))
        + (&profile.y * &reached).sum_axis(Axis(1))
        + residual.mapv(|value| value * value).dot(&of_variance);
    finish_gaussian_reml_weight_vjp(
        profile.weights.view(),
        responses,
        grad_reml_score,
        &mut grad_weights,
    );

    let mut grad_penalties = Vec::with_capacity(blocks.len());
    for (block, columns) in blocks.iter().enumerate() {
        let own = s![columns.clone(), columns.clone()];
        let beta = beta.slice(s![columns.clone(), ..]);
        let of_energy = &of_variance + &(&at.precisions * (0.5 * implicit[block]));
        let mut local = &kernel.slice(own) - &(&inverse.slice(own) * of_traces[block])
            + (&beta * &of_energy).dot(&beta.t());
        // `log|S|₊` of the criterion.
        for (index, &curvature) in penalty.slice(s![columns.clone()]).iter().enumerate() {
            if curvature > 0.0 {
                local[[index, index]] -= 0.5 * grad_reml_score * count / curvature;
            }
        }
        let basis = basis.slice(own);
        let mut local = basis.dot(&local).dot(&basis.t()) * at.lambdas[block];
        gam_linalg::matrix::symmetrize_in_place(&mut local);
        grad_penalties.push(local);
    }

    Ok(GaussianRemlBlocksBackwardAnalytic {
        grad_designs: blocks
            .iter()
            .map(|columns| grad_design.slice(s![.., columns.clone()]).to_owned())
            .collect(),
        grad_penalties,
        grad_y,
        grad_weights,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_linalg_test_support::coefficient_difference_penalty;
    use ndarray::array;
    use std::f64::consts::{PI, TAU};

    /// A design, a response, a penalty and prior weights, or a change of all four.
    #[derive(Clone)]
    struct Table {
        x: Array2<f64>,
        y: Array2<f64>,
        penalty: Array2<f64>,
        weights: Array1<f64>,
    }

    impl Table {
        fn moved(&self, along: &Table, step: f64) -> Table {
            Table {
                x: &self.x + &(&along.x * step),
                y: &self.y + &(&along.y * step),
                penalty: &self.penalty + &(&along.penalty * step),
                weights: &self.weights + &(&along.weights * step),
            }
        }

        fn fit(&self) -> GaussianRemlMultiResult {
            gaussian_reml_multi_closed_form(
                self.x.view(),
                self.y.view(),
                self.penalty.view(),
                Some(self.weights.view()),
                None,
            )
            .unwrap_or_else(|error| panic!("{:?} design: {error}", self.x.dim()))
        }

        /// The slopes of `output` in every entry of the table.
        fn adjoint(&self, output: Output) -> GaussianRemlBackwardResult {
            let mut coefficients = Array2::<f64>::zeros((self.x.ncols(), self.y.ncols()));
            let mut fitted = Array2::<f64>::zeros(self.y.dim());
            let (mut lambda, mut score, mut edf) = (0.0, 0.0, 0.0);
            match output {
                Output::Lambda => lambda = 1.0,
                Output::RemlScore => score = 1.0,
                Output::Edf => edf = 1.0,
                Output::Coefficient(row, column) => coefficients[[row, column]] = 1.0,
                Output::Fitted(row, column) => fitted[[row, column]] = 1.0,
            }
            gaussian_reml_multi_closed_form_backward(
                self.x.view(),
                self.y.view(),
                self.penalty.view(),
                Some(self.weights.view()),
                None,
                lambda,
                Some(coefficients.view()),
                Some(fitted.view()),
                score,
                edf,
            )
            .unwrap_or_else(|error| panic!("{output:?} of a {:?} design: {error}", self.x.dim()))
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum Output {
        Lambda,
        RemlScore,
        Coefficient(usize, usize),
        Fitted(usize, usize),
        Edf,
    }

    impl Output {
        fn of(self, fit: &GaussianRemlMultiResult) -> f64 {
            match self {
                Self::Lambda => fit.lambda,
                Self::RemlScore => fit.reml_score,
                Self::Coefficient(row, column) => fit.coefficients[[row, column]],
                Self::Fitted(row, column) => fit.fitted[[row, column]],
                Self::Edf => fit.edf,
            }
        }
    }

    /// Twenty rows of the Legendre polynomials `P₀ … P₄`. The fast wave of the response lies far
    /// outside their span, so the residual variance is about `1e-3` and the optimum is inside. A
    /// response in the span has a slope of its score that no difference quotient follows.
    fn tall_table(outputs: usize) -> Table {
        let at = |row: usize| (row as f64 - 9.5) / 10.0;
        Table {
            x: Array2::from_shape_fn((20, 5), |(row, column)| {
                let t = at(row);
                [
                    1.0,
                    t,
                    0.5 * (3.0 * t * t - 1.0),
                    0.5 * (5.0 * t * t * t - 3.0 * t),
                    (35.0 * t.powi(4) - 30.0 * t * t + 3.0) / 8.0,
                ][column]
            }),
            y: Array2::from_shape_fn((20, outputs), |(row, output)| {
                let (t, phase) = (at(row), output as f64 + 1.0);
                0.2 + 0.25 * phase * t - 0.12 * t * t
                    + (0.08 + 0.03 * phase) * (1.1 * t + 0.3 * phase).sin()
                    + 0.05 * (7.0 * t + 0.5 * phase).sin()
            }),
            penalty: Array2::from_diag(&array![0.0, 0.8, 1.2, 1.7, 2.3]),
            weights: Array1::from_shape_fn(20, |row| {
                1.0 + 0.025 * (1.1 * at(row)).sin() + 0.01 * at(row)
            }),
        }
    }

    /// Nine rows of twelve coefficients (#3366).
    fn wide_table() -> Table {
        let (n, p) = (9usize, 12usize);
        let at = |i: usize| i as f64 / (n - 1) as f64;
        Table {
            x: Array2::from_shape_fn((n, p), |(i, j)| {
                let knot = j as f64 / (p - 1) as f64;
                (-(at(i) - knot).powi(2) / 0.045).exp() + 0.05 * ((i + 2 * j) as f64).sin()
            }),
            y: Array2::from_shape_fn((n, 1), |(i, _)| {
                (2.3 * at(i)).sin() + 0.4 * (11.0 * at(i) + 0.7).sin()
            }),
            penalty: coefficient_difference_penalty(p, 2),
            weights: Array1::from_shape_fn(n, |i| 1.0 + 0.2 * (0.9 * i as f64).cos()),
        }
    }

    /// Seven columns of which the data never see the fourth (#3366).
    fn zero_column_table() -> Table {
        let n = 24usize;
        let at = |i: usize| (i as f64 - 11.5) / 12.0;
        let mut x = Array2::from_shape_fn((n, 7), |(i, j)| {
            at(i).powi(j as i32) + 0.03 * ((3 * i + j) as f64).cos()
        });
        x.column_mut(3).fill(0.0);
        Table {
            x,
            y: Array2::from_shape_fn((n, 1), |(i, _)| {
                let t = at(i);
                0.3 + 0.8 * t - 0.5 * t * t + 0.15 * (9.0 * t).sin()
            }),
            penalty: coefficient_difference_penalty(7, 2),
            weights: Array1::from_shape_fn(n, |i| 1.0 + 0.1 * (0.5 * i as f64).sin()),
        }
    }

    fn assert_slope(label: &str, analytic: f64, difference: f64) {
        let tolerance = 1.0e-6 * analytic.abs().max(difference.abs()).max(1.0);
        assert!(
            (analytic - difference).abs() <= tolerance,
            "{label}: slope {analytic:.12e}, difference quotient {difference:.12e}"
        );
    }

    /// The central difference quotient, extrapolated once, at the step where it settles.
    fn adaptive_central_difference(mut eval: impl FnMut(f64) -> f64) -> f64 {
        let mut slope = |h: f64| (eval(h) - eval(-h)) / (2.0 * h);
        let estimates = [1.0e-3, 5.0e-4, 2.5e-4, 1.25e-4, 6.25e-5].map(|h| {
            let (coarse, fine) = (slope(h), slope(0.5 * h));
            fine + (fine - coarse) / 3.0
        });
        let settled = estimates
            .windows(2)
            .min_by(|a, b| (a[1] - a[0]).abs().total_cmp(&(b[1] - b[0]).abs()))
            .expect("five steps");
        settled[1]
    }

    fn prepared(x: &Array2<f64>, y: &Array2<f64>, penalty: &Array2<f64>) -> GaussianRemlPrepared {
        prepare_gaussian_reml(x.view(), y.view(), penalty.view(), None, None)
            .expect("a finite design of full rank")
    }

    /// A fit over a diagonal pencil: the response has `energies` along modes of these penalty
    /// eigenvalues, and `residual` outside the design.
    fn spectral_fit(
        eigenvalues: &[f64],
        energies: &[f64],
        residual: f64,
        n: usize,
    ) -> GaussianRemlPrepared {
        let p = eigenvalues.len();
        let tolerance = penalty_range_tolerance(ArrayView1::from(eigenvalues));
        let range = || eigenvalues.iter().filter(move |&&delta| delta > tolerance);
        let projected_rhs_squared =
            Array2::from_shape_vec((p, 1), energies.to_vec()).expect("one energy per mode");
        GaussianRemlPrepared {
            cache: GaussianRemlEigenCache {
                penalty_eigenvalues: Array1::from(eigenvalues.to_vec()),
                eigenvectors: Array2::eye(p),
                coefficient_basis: Array2::eye(p),
                data_null_basis: Array2::zeros((p, 0)),
                xtwx_fingerprint: 0,
                penalty_fingerprint: 0,
                logdet_xtwx: 0.0,
                logdet_penalty_positive: range().map(|delta| delta.ln()).sum(),
                penalty_rank: range().count(),
                nullity: p - range().count(),
            },
            ywy: array![residual + energies.iter().sum::<f64>()],
            projected_rhs: projected_rhs_squared.mapv(f64::sqrt),
            projected_rhs_squared,
            unpenalized_residual: array![residual],
            n_effective: n,
            n_outputs: 1,
            observation_measure: gaussian_reml_observation_measure(Array1::ones(n).view(), 1),
        }
    }

    /// Enclosures of `V′` and `V″` over `[a, b]`.
    fn derivatives(fit: &GaussianRemlPrepared, a: f64, b: f64) -> (Interval, Interval) {
        reml_deriv_enclosure(
            &fit.cache,
            fit.unpenalized_residual.view(),
            fit.projected_rhs_squared.view(),
            fit.n_effective,
            fit.n_outputs,
            a,
            b,
        )
    }

    fn search(fit: &GaussianRemlPrepared, hint: Option<f64>) -> Result<f64, EstimationError> {
        enumerate_and_select_rho(
            |rho: f64| fit.evaluate(rho),
            |a: f64, b: f64| derivatives(fit, a, b),
            hint,
            fit.cache.resolvability_rho_domain(),
        )
    }

    /// A constant response on a periodic basis. The design meets it exactly, the penalty leaves it
    /// free, and because the basis is irrational `ywy − Σc²` ends on a rounding and not on zero.
    fn interpolating_design() -> (Array2<f64>, Array2<f64>, Array2<f64>) {
        let x = Array2::from_shape_fn((12, 3), |(row, column)| {
            let t = TAU * row as f64 / 12.0;
            [1.0, t.sin(), t.cos()][column]
        });
        (x, Array2::from_elem((12, 1), 0.7), Array2::from_diag(&array![0.0, 1.0, 1.0]))
    }

    /// Five responses at `0, 1, …, 4` on a line whose slope is penalized.
    fn penalized_line(y: [f64; 5]) -> (Array2<f64>, Array2<f64>, Array2<f64>) {
        let x = array![[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0]];
        let y = Array2::from_shape_fn((5, 1), |(row, _)| y[row]);
        (x, y, array![[0.0, 0.0], [0.0, 1.0]])
    }

    // ---- The search over one strength ----

    /// At one point the enclosure of `V′` is sharper than the value. Around a perfect fit it once
    /// carried the digits that `ywy − Σc²` loses as a width, which no bisection removes, and no
    /// cell of the search could be given a sign (#2694, #2703).
    #[test]
    fn a_zero_width_enclosure_signs_the_derivative_2703() {
        for ((x, y, penalty), strengths) in [
            (penalized_line([1.0, 3.0, 5.0, 7.0, 9.0]), [-10.0, 0.0, 10.0].as_slice()),
            (interpolating_design(), [-25.0, -20.0].as_slice()),
        ] {
            let fit = prepared(&x, &y, &penalty);
            let mut signed = 0;
            for &rho in strengths.iter().chain([&fit.cache.resolvability_rho_domain().0]) {
                let slope = fit.evaluate(rho).grad;
                let enclosure = derivatives(&fit, rho, rho).0;
                let (low, high) = (enclosure.lo, enclosure.hi);
                assert!(interval_contains(enclosure, slope), "{slope:e} in [{low:e}, {high:e}]");
                // Next to a stationary point the enclosure should hold zero.
                if slope.abs() >= 0.25 {
                    assert!(high - low <= slope.abs(), "{slope:e} in [{low:e}, {high:e}]");
                    signed += 1;
                }
            }
            assert!(signed > 0);
        }
    }

    /// On a perfect fit the criterion is flat toward small strengths. The search ends there and
    /// returns nothing worse than an edge of its window (#2703).
    #[test]
    fn a_criterion_flat_toward_small_strengths_is_searched_2703() {
        let (x, y, penalty) = interpolating_design();
        let fit = prepared(&x, &y, &penalty);
        let (lower, upper) = fit.cache.resolvability_rho_domain();
        let selected = search(&fit, None).expect("a selection");
        assert!((lower..=upper).contains(&selected), "{selected} in [{lower}, {upper}]");
        let cost = |rho: f64| fit.evaluate(rho).cost;
        assert!(cost(selected) <= cost(lower) && cost(selected) <= cost(upper));
    }

    /// `V = ½(ρ − ½)² + sin(ωρ)/ω` turns four times within the narrowest bracket the search may
    /// certify. It is refused and not guessed.
    #[test]
    fn stationary_points_closer_than_the_resolution_are_refused_2703() {
        let omega = TAU / (0.25 * RHO_BRACKET_RESOLUTION);
        let error = enumerate_and_select_rho(
            |rho: f64| ObjectiveEval {
                cost: 0.5 * (rho - 0.5).powi(2) + (omega * rho).sin() / omega,
                grad: rho - 0.5 + (omega * rho).cos(),
                hess: 1.0 - omega * (omega * rho).sin(),
                edf: 0.0,
                cost_roundoff: 0.0,
                hess_roundoff: 0.0,
            },
            |a: f64, b: f64| {
                (
                    Interval { lo: a - 1.5, hi: b + 0.5 },
                    Interval { lo: 1.0 - omega, hi: 1.0 + omega },
                )
            },
            None,
            (-30.0, 30.0),
        )
        .expect_err("no bracket isolates one of them");
        assert!(matches!(error, EstimationError::RemlDidNotConverge { .. }), "{error}");
        assert!(error.to_string().contains("remained non-monotone"), "{error}");
    }

    /// With one mode of energy `q` and a residual `r` the deviance is `r + q t/(1+t)` at `t = λδ`,
    /// and `V′ = 0` only at `t = r / ((n−1)q − r)`. A hint far from it is no candidate.
    #[test]
    fn the_search_finds_the_one_root_of_one_mode() {
        let (delta, q, r, n) = (4.0_f64, 2.0_f64, 3.0_f64, 10usize);
        let root = (r / ((n - 1) as f64 * q - r) / delta).ln();
        let fit = spectral_fit(&[delta], &[q], r, n);
        let selected = search(&fit, Some(-20.0)).expect("a selection");
        assert!((selected - root).abs() <= RHO_BRACKET_RESOLUTION * (1.0 + root.abs()));
    }

    /// Up to five modes make up to several stationary points. None of the window is better than
    /// the selection.
    #[test]
    fn the_search_returns_the_best_strength_of_its_window() {
        let mut state = 0x9911_7733_5522_0044_u64;
        let mut uniform = |low: f64, high: f64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            low + (high - low) * ((state >> 11) as f64 / (1u64 << 53) as f64)
        };
        for case in 0..40 {
            let modes = 2 + uniform(0.0, 4.0) as usize;
            let eigenvalues: Vec<f64> = (0..modes).map(|_| uniform(-5.0, 6.0).exp()).collect();
            let energies: Vec<f64> = (0..modes).map(|_| uniform(0.0, 2.5).powi(2)).collect();
            let fit = spectral_fit(&eigenvalues, &energies, uniform(0.05, 2.0), 80);
            let best = fit.evaluate(search(&fit, None).expect("a selection")).cost;
            let (lower, upper) = fit.cache.resolvability_rho_domain();
            for step in 0..=200 {
                let rho = lower + (upper - lower) * f64::from(step) / 200.0;
                let cost = fit.evaluate(rho).cost;
                assert!(best <= cost + 1.0e-8 * (1.0 + best.abs()), "case {case}: {rho}");
            }
        }
    }

    #[test]
    fn the_criterion_is_finite_beyond_the_range_of_exp() {
        let fit = spectral_fit(&[4.0], &[2.0], 3.0, 10);
        for rho in [-1_000.0, 1_000.0] {
            let value = fit.evaluate(rho);
            for part in [value.cost, value.grad, value.hess] {
                assert!(part.is_finite(), "{part} at {rho}");
            }
        }
    }

    /// `p = n` leaves no residual, and at small strengths the whole deviance is `Σ c²·u`, tiny and
    /// positive. As the difference `ywy − Σ c²(1 − u)` it is zero or a negative rounding, and its
    /// logarithm is lost (#2585). A selection is not asked for: there `V′ → 0` identically, and a
    /// refusal is right.
    #[test]
    fn a_saturated_design_keeps_its_deviance_at_small_strengths_2585() {
        let y = array![[0.7], [-1.3], [2.1], [0.4], [-0.9], [1.6], [-0.2], [1.1]];
        let mut slopes = Array1::from_elem(8, 1.0e-3);
        slopes[7] = 0.0;
        let fit = prepared(&Array2::eye(8), &y, &Array2::from_diag(&slopes));
        let edge = fit.cache.resolvability_rho_domain().0;
        let inside = edge + 1.0e-3;
        let (slope, curvature) = derivatives(&fit, edge, inside);
        for enclosure in [slope, curvature] {
            assert!(enclosure.lo.is_finite() && enclosure.hi.is_finite());
        }
        for rho in [edge, inside] {
            let value = fit.evaluate(rho);
            assert!(value.cost.is_finite());
            assert!(interval_contains(slope, value.grad), "V′ = {:e} at {rho}", value.grad);
            assert!(interval_contains(curvature, value.hess), "V″ = {:e} at {rho}", value.hess);
        }
        assert!(fit.sigma2(edge).iter().all(|&variance| variance.is_finite() && variance > 0.0));
    }

    // ---- What a fit means ----

    /// For `X = e₁`, `y = (1, 1, 0)` and `S = 1` the coefficient is `1/(1+λ)`, the deviance is
    /// `‖y − Xβ‖² + λβ² = 2 − 1/(1+λ)`, and its criterion has one minimum, at `λ = 1`. With the
    /// plain residual sum of squares it has not. `S → αS` moves the minimum to `1/α`, `X → X/c`
    /// with `S → S/c²` leaves it, and evidence and fit stay the same (#2496).
    #[test]
    fn the_optimum_of_one_mode_and_its_two_gauges_2496() {
        let y = array![1.0, 1.0, 0.0];
        let fit = |column: f64, penalty: f64| {
            let (x, penalty) = (array![[column], [0.0], [0.0]], array![[penalty]]);
            gaussian_reml_closed_form(x.view(), y.view(), penalty.view(), None, None)
                .expect("one mode")
        };
        let evidence = fit(1.0, 1.0).reml_score;
        for (column, penalty, strength) in [
            (1.0, 1.0, 1.0),
            (1.0, 1.0e-3, 1.0e3),
            (1.0, 37.0, 1.0 / 37.0),
            (1.0, 1.0e4, 1.0e-4),
            (1.0 / 7.0, 1.0 / 49.0, 1.0),
        ] {
            let fit = fit(column, penalty);
            for (what, got, want) in [
                ("log strength", fit.rho, f64::ln(strength)),
                ("fitted value", column * fit.coefficients[0], 0.5),
                ("fitted value", fit.fitted[0], 0.5),
                ("fitted value", fit.fitted[1], 0.0),
                ("variance", fit.sigma2, 0.5),
                ("evidence", fit.reml_score, evidence),
            ] {
                assert!(
                    (got - want).abs() <= 1.0e-9 * (1.0 + want.abs()),
                    "X = {column}, S = {penalty}: {what} {got} is not {want}"
                );
            }
        }
    }

    #[test]
    fn edf_does_not_double_count_penalty_nullspace() {
        let (x, y, penalty) = penalized_line([0.0, 1.0, 1.8, 3.2, 4.1]);
        let fit =
            gaussian_reml_multi_closed_form(x.view(), y.view(), penalty.view(), None, Some(0.0))
                .expect("a fit");
        assert!(fit.edf >= fit.cache.nullity as f64);
        assert!(fit.edf <= x.ncols() as f64 + 1.0e-10);
    }

    #[test]
    fn an_output_and_its_double_have_the_strength_of_one_output() {
        let x = array![[1.0, -1.0], [1.0, -0.5], [1.0, 0.0], [1.0, 0.5], [1.0, 1.0], [1.0, 1.5]];
        let y = array![0.5, 0.2, 0.0, 0.3, 1.1, 2.0];
        let both = Array2::from_shape_fn((6, 2), |(row, output)| (output + 1) as f64 * y[row]);
        let penalty = array![[0.0, 0.0], [0.0, 1.0]];
        let one = gaussian_reml_closed_form(x.view(), y.view(), penalty.view(), None, None)
            .expect("one output");
        let two = gaussian_reml_multi_closed_form(x.view(), both.view(), penalty.view(), None, None)
            .expect("two outputs");
        assert!((two.rho - one.rho).abs() <= 1.0e-8);
        for ((row, output), &value) in two.coefficients.indexed_iter() {
            assert!((value - (output + 1) as f64 * one.coefficients[row]).abs() <= 1.0e-8);
        }
    }

    /// The variance beside one ridged column is the noise's, however far from zero the coefficient.
    /// A search held above the ridge's optimum reports the ridge's energy as variance too.
    #[test]
    fn a_steep_ridged_column_leaves_the_variance_alone() {
        let n = 200;
        let x = Array2::from_shape_fn((n, 1), |(row, _)| (row as f64 + 0.5) / n as f64 - 0.5);
        let ridge = Array2::<f64>::eye(1);
        for slope in [0.0, 1e3, 1e5, 1e6] {
            let y = Array2::from_shape_fn((n, 2), |(row, column)| {
                let noise = 0.14 * ((row * row + column) as f64 * 3.88).sin();
                slope * x[[row, 0]] + noise
            });
            let fit = gaussian_reml_multi_closed_form(x.view(), y.view(), ridge.view(), None, None)
                .expect("a fit");
            assert!(
                fit.sigma2.iter().all(|&variance: &f64| (variance - 0.0098).abs() <= 0.002),
                "slope {slope:e}: the noise has a variance of 0.0098, not {}",
                fit.sigma2
            );
        }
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
            (PI * (wave + 1) as f64 * at(row)).cos()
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

        for slope in [0.0, 1e3, 1e5, 1e6] {
            let y = Array1::from_shape_fn(n, |row| {
                let noise = 0.14 * ((row * row) as f64 * 3.88).sin();
                slope * designs[0][[row, 0]] + truth[row] + noise
            });
            let y = y.insert_axis(Axis(1));
            let blocks = gaussian_reml_fit_blocks_exact(&designs, &penalties, y.view(), None, None)
                .expect("the block solver");
            let shared = crate::gaussian_reml_multi_penalty::GaussianRemlMultiPenaltyProblem::new(
                joint.view(),
                y.view(),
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
                assert!(error < 0.05, "{name}, slope {slope:e}: the smooth is off by {error:.4}");
            }
        }
    }

    // ---- What is refused, and what a cache promises ----

    /// A response that the design meets with nothing of it penalized has no scale, and every
    /// strength ties at `−∞`. The bar is the resolution of the residual and not its sign, which on
    /// the periodic basis is that of a rounding (#2723). A response with a slope leaves a deviance
    /// at the smallest strength and is fitted.
    #[test]
    fn a_perfect_fit_is_refused_at_every_response_scale_2723() {
        for ((x, y, penalty), fitted) in [
            (interpolating_design(), false),
            (penalized_line([1.0; 5]), false),
            (penalized_line([0.0; 5]), false),
            (penalized_line([1.0, 3.0, 5.0, 7.0, 9.0]), true),
            (penalized_line([1.1, 2.9, 5.2, 6.8, 9.1]), true),
        ] {
            for scale in [1.0e-8, 1.0, 1.0e8] {
                let fit = prepared(&x, &(&y * scale), &penalty);
                let verdict = validate_reml_profile_residuals(
                    &fit.cache,
                    fit.ywy.view(),
                    fit.unpenalized_residual.view(),
                    fit.projected_rhs_squared.view(),
                    fit.n_effective,
                    fit.cache.resolvability_rho_domain().0,
                );
                assert_eq!(verdict.is_ok(), fitted, "{y} times {scale:e}: {verdict:?}");
            }
        }
    }

    /// Two equal columns under a penalty that does not see their difference (#3090), and a column
    /// that neither the data nor the penalty see (#3366).
    #[test]
    fn a_design_that_the_penalty_does_not_identify_is_refused() {
        let mut unseen = zero_column_table();
        unseen.penalty.row_mut(3).fill(0.0);
        unseen.penalty.column_mut(3).fill(0.0);
        let equal = Array2::<f64>::ones((3, 2));
        let response = array![[1.0], [2.0], [4.0]];
        for (x, y, penalty) in
            [(equal, response, Array2::ones((2, 2))), (unseen.x, unseen.y, unseen.penalty)]
        {
            assert!(matches!(
                gaussian_reml_multi_closed_form(x.view(), y.view(), penalty.view(), None, None),
                Err(EstimationError::ModelIsUnidentified { .. })
            ));
        }
    }

    /// Negating a column changes the Gram by an even number of sign bits only. Coefficients are
    /// read through the basis in the cache, so the cache of the other design has to be refused.
    #[test]
    fn a_cache_is_refused_for_the_design_with_a_negated_column() {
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
        let fit = |x: &Array2<f64>, cache: Option<&GaussianRemlEigenCache>| {
            gaussian_reml_multi_closed_form_with_cache(
                x.view(),
                y.view(),
                penalty.view(),
                None,
                None,
                cache,
            )
        };
        let cache = fit(&x, None).expect("a design of full rank").cache;
        fit(&x, Some(&cache)).expect("the cache's own design");
        let mut negated = x.clone();
        negated.column_mut(1).mapv_inplace(|value| -value);
        let error = fit(&negated, Some(&cache)).expect_err("the cache of another design");
        assert!(error.to_string().contains("X'WX mismatch"), "{error}");
    }

    /// A penalty of full rank keeps it on a design of any condition, at any scale (#2833), and a
    /// supplied cache may not count one mode less.
    #[test]
    fn identity_penalty_keeps_every_mode_on_an_ill_conditioned_design_2833() {
        let x = Array2::from_shape_fn((12, 5), |(row, col)| {
            let t = 0.1 + 0.8 * row as f64 / 11.0;
            t.powi(col as i32) * 10.0_f64.powi(-(col as i32))
        });
        let range = weighted_design_range(x.view(), Array1::ones(12).view()).unwrap();
        for scale in [1e-8, 1.0, 1e8] {
            let penalty = Array2::eye(5) * scale;
            let cache = gaussian_reml_eigen_cache_from_design_range(
                &range,
                penalty.view(),
                array2_bits_fingerprint(&x.t().dot(&x)),
            )
            .expect("a penalty of full rank");
            assert_eq!((cache.penalty_rank, cache.nullity), (5, 0));
            // Read off the pencil, the smallest mode would be taken for a rounding.
            let spectrum = cache.penalty_eigenvalues.view();
            assert!(spectrum[0] < penalty_range_tolerance(spectrum));
            validate_gaussian_reml_eigen_cache(&cache, 5).unwrap();
            let mut short = cache.clone();
            short.penalty_rank = 4;
            short.nullity = 1;
            assert!(validate_gaussian_reml_eigen_cache(&short, 5).is_err());
            let inverse = gaussian_reml_penalty_pseudoinverse_from_cache(&cache).unwrap();
            for ((row, col), &value) in inverse.indexed_iter() {
                let expected = if row == col { 1.0 } else { 0.0 };
                assert!((scale * value - expected).abs() < 1e-7, "({row}, {col}) at {scale:e}");
            }
        }
    }

    /// The eigensolver returns a null direction as a small positive number. Such a spectrum has
    /// two directions, and three that are none.
    const NULL_BY_ROUNDING: [f64; 5] = [0.0, 3.2e-18, 5.0e-11, 1.0, 4.0];

    /// A supplied cache is refused when a null mode is not exactly zero, which a
    /// pseudoinverse would read as `1/roundoff`, and when its rank is not its own
    /// spectrum's (#2730, #2739).
    #[test]
    fn a_supplied_cache_must_agree_with_its_own_spectrum() {
        let mut cache = spectral_fit(&NULL_BY_ROUNDING, &[1.0; 5], 1.0, 20).cache;
        let refusal = |cache: &GaussianRemlEigenCache| {
            validate_gaussian_reml_eigen_cache(cache, 5).unwrap_err().to_string()
        };
        assert!(refusal(&cache).contains("null modes must be exactly zero"));
        cache.penalty_eigenvalues.slice_mut(s![..3]).fill(0.0);
        validate_gaussian_reml_eigen_cache(&cache, 5).unwrap();
        cache.penalty_eigenvalues[3] = 0.0;
        assert!(refusal(&cache).contains("reports penalty_rank"));
    }

    /// `½(Σ t/(1+t) − rank)` runs over the directions that the rank counts, so it ends at zero as
    /// `λ → ∞`. A sum over `δ > 0` would keep half a mode for every direction of rounding (#2740).
    #[test]
    fn a_direction_of_rounding_adds_no_slope_at_large_strengths_2740() {
        let cache = spectral_fit(&NULL_BY_ROUNDING, &[1.0; 5], 1.0, 20).cache;
        // Even the smallest of them is saturated here, at `λδ = 100`.
        let (term, _) = gaussian_reml_logdet_term(&cache, (100.0_f64 / 3.2e-18).ln(), 1.0);
        assert!(term.grad.abs() <= 1.0e-14, "{:e}", term.grad);
    }

    // ---- What survives rounding ----

    /// The columns of the DCT-IV, which are orthonormal.
    fn dct(size: usize, row: usize, column: usize) -> f64 {
        let angle = PI * (row as f64 + 0.5) * (column as f64 + 0.5) / size as f64;
        (2.0 / size as f64).sqrt() * angle.cos()
    }

    /// `U Σ Vᵀ` over the DCT columns from `offset` on, with singular values from 1 down to
    /// `1 / condition`. `V` is dense, so every column carries the smallest directions.
    fn conditioned_design(n: usize, p: usize, offset: usize, condition: f64) -> Array2<f64> {
        Array2::from_shape_fn((n, p), |(row, column)| {
            (0..p)
                .map(|k| {
                    let singular = condition.powf(-(k as f64) / (p - 1) as f64);
                    dct(n, row, offset + k) * singular * dct(p, column, k)
                })
                .sum()
        })
    }

    /// The residual of `y` on the design from its SVD, with the coordinates of `y` and the
    /// singular values.
    fn svd_residual(x: &Array2<f64>, y: &Array2<f64>) -> (f64, Array1<f64>, Array1<f64>) {
        let (u, sigma, _) = x.svd(true, false).expect("design SVD");
        let basis = u.expect("left singular vectors").slice(s![.., ..x.ncols()]).to_owned();
        let coordinates = basis.t().dot(y);
        let rest = y - &basis.dot(&coordinates);
        (rest.iter().map(|value| value * value).sum(), coordinates.column(0).to_owned(), sigma)
    }

    fn extremes(values: &Array1<f64>) -> (f64, f64) {
        let largest = values.iter().copied().fold(0.0_f64, f64::max);
        (largest, values.iter().copied().fold(f64::INFINITY, f64::min))
    }

    /// A design of condition `1e12`, and a response with a component of `1e-4` outside it. The
    /// difference `ywy − Σc²` misses the residual by about `2κε·ywy`, far above it (#2280).
    ///
    /// The band is that of a least-squares residual: a backward error `γ` on the design moves it by
    /// `γ‖X‖‖β‖` along itself and by `γκ‖r‖` inside the column space, which is orthogonal to `r` and
    /// enters `‖r‖²` at second order. Both routes carry it.
    #[test]
    fn the_unpenalized_residual_survives_a_condition_number_of_1e12_2280() {
        let (n, p) = (40usize, 8usize);
        let x = conditioned_design(n, p, 0, 1.0e12);
        // `y = X·V1 + 1e-4·e`, so the coefficients have a length of `√p`.
        let y = Array2::from_shape_fn((n, 1), |(row, _)| {
            let inside: f64 =
                (0..p).map(|k| dct(n, row, k) * 1.0e12_f64.powf(-(k as f64) / 7.0)).sum();
            inside + 1.0e-4 * dct(n, row, p)
        });
        let residual = prepared(&x, &y, &Array2::eye(p)).unpenalized_residual[0];

        let (reference, _, sigma) = svd_residual(&x, &y);
        let (largest, smallest) = extremes(&sigma);
        let gamma = accumulation_growth(n * p);
        let along = gamma * largest * (p as f64).sqrt();
        let across = gamma * (largest / smallest) * reference.sqrt();
        let band = 2.0 * (2.0 * along * reference.sqrt() + (across + along).powi(2));
        assert!((reference - 1.0e-8).abs() <= band, "{reference:e} within {band:e}");
        assert!((residual - reference).abs() <= band, "{residual:e} is not {reference:e}");
    }

    /// #2627: the weighted-design QR and its `Qᵀ` apply run at gam-linalg's per-call
    /// degree, so the prepared cache and the rotated residual carry the same words on
    /// pools of different width. faer's high-level `Qr` read the process-global degree,
    /// whose default is the calling pool's width.
    #[test]
    fn the_prepared_residual_words_do_not_depend_on_the_pool_width_2627() {
        let x = Array2::from_shape_fn((400, 24), |(row, col)| {
            ((row as f64 + 1.0) * (col as f64 + 0.5) * 0.37).sin()
        });
        let y = Array2::from_shape_fn((400, 1), |(row, _)| ((row as f64) * 0.11).cos());
        let words = |width: usize| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(width).build().expect("pool");
            let fit = pool.install(|| prepared(&x, &y, &Array2::eye(24)));
            let basis = fit.cache.coefficient_basis;
            fit.unpenalized_residual
                .iter()
                .chain(&basis)
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        let single = words(1);
        assert_eq!(single, words(4));
        assert_eq!(single, words(24));
    }

    // ---- A Gram that is singular (#3366) ----

    /// The criterion written down on the whole `H = XᵀWX + λS`, with the coefficients, `H⁻¹` and
    /// the effective degrees of freedom.
    fn dense_reml(table: &Table, rho: f64) -> (f64, Array1<f64>, Array2<f64>, f64) {
        let Table { x, y, penalty, weights } = table;
        let y = y.column(0);
        let lambda = rho.exp();
        let gram = dense_xt_diag_x(x.view(), weights.view());
        let hessian = &gram + &(penalty * lambda);
        let (spectrum, vectors) = hessian.eigh(Side::Lower).expect("eigenvalues of H");
        assert!(spectrum.iter().all(|&value| value > 0.0), "{spectrum}");
        let inverse =
            vectors.dot(&Array2::from_diag(&spectrum.mapv(f64::recip))).dot(&vectors.t());
        let coefficients = inverse.dot(&x.t().dot(&(weights * &y)));
        let residual = &y - &x.dot(&coefficients);
        let deviance = (weights * &residual * &residual).sum()
            + lambda * coefficients.dot(&penalty.dot(&coefficients));
        let (slopes, _) = penalty.eigh(Side::Lower).expect("eigenvalues of S");
        let largest = slopes.iter().copied().fold(0.0_f64, f64::max);
        let range: Vec<f64> =
            slopes.iter().copied().filter(|&value| value > 1.0e-9 * largest).collect();
        let nu = (x.nrows() + range.len() - x.ncols()) as f64;
        let logdet_hessian = spectrum.iter().map(|value| value.ln()).sum::<f64>();
        let logdet_penalty = range.iter().map(|value| value.ln() + rho).sum::<f64>();
        // A prior weight is a precision, so the density of a row carries `½ log w`.
        let score = 0.5 * (logdet_hessian - logdet_penalty)
            + 0.5 * nu * (1.0 + (TAU * deviance / nu).ln())
            - 0.5 * weights.iter().map(|weight| weight.ln()).sum::<f64>();
        let edf = (&inverse * &gram).sum();
        (score, coefficients, inverse, edf)
    }

    /// More coefficients than rows, or a column the data never see: the penalty identifies the
    /// model, and the fit is the optimum of the criterion on the whole `H`.
    #[test]
    fn a_singular_gram_gives_the_optimum_of_the_dense_criterion_3366() {
        for table in [wide_table(), zero_column_table()] {
            let fit = table.fit();
            let p = table.x.ncols();
            let rank = fit.cache.coefficient_basis.ncols();
            assert!(rank < p);
            assert_eq!(fit.cache.data_null_basis.dim(), (p, p - rank));

            let (score, coefficients, inverse, edf) = dense_reml(&table, fit.rho);
            assert!((fit.reml_score - score).abs() <= 1.0e-9 * (1.0 + score.abs()));
            assert!((fit.edf - edf).abs() <= 1.0e-9 * (1.0 + edf));
            let largest = coefficients.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
            for (got, want) in fit.coefficients.iter().zip(&coefficients) {
                assert!((got - want).abs() <= 1.0e-8 * largest, "{got} is not {want}");
            }
            let from_cache = gaussian_reml_inverse_hessian_from_cache(&fit.cache, fit.lambda)
                .expect("the inverse Hessian");
            let largest = inverse.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
            for (got, want) in from_cache.iter().zip(&inverse) {
                assert!((got - want).abs() <= 1.0e-9 * largest, "{got} is not {want}");
            }
            let slope = adaptive_central_difference(|step| dense_reml(&table, fit.rho + step).0);
            assert_slope("the criterion at its optimum", fit.reml_grad_rho, slope);
            assert!(slope.abs() <= 1.0e-6, "{slope:e}");
        }
    }

    // ---- The adjoint of a fit ----

    /// Every output of a fit, refitted along a change of every entry of the design, of the
    /// response, of the weights, and of the penalty's range, so that no entry of the adjoint
    /// escapes: with three outputs, and with fewer rows than coefficients (#3366).
    #[test]
    fn the_adjoint_is_the_slope_of_every_refitted_output_3366() {
        for (name, table) in [("20 rows of 5", tall_table(3)), ("9 rows of 12", wide_table())] {
            let still = table.moved(&table, -1.0);
            let all = Table {
                x: Array2::from_shape_fn(table.x.dim(), |(i, j)| {
                    ((3 * i + 7 * j) as f64 * 0.61).sin()
                }),
                y: Array2::from_shape_fn(table.y.dim(), |(i, output)| {
                    (1.3 * i as f64 + 0.2 + output as f64).cos()
                }),
                // The null direction of the diagonal penalty is its first one. A change that lifts
                // it has no slope: the pseudo-determinant jumps with the rank.
                penalty: Array2::from_shape_fn(table.penalty.dim(), |(i, j)| {
                    if i.min(j) == 0 { 0.0 } else { 0.3 * ((i + j) as f64).cos() }
                }),
                weights: Array1::from_shape_fn(table.weights.len(), |i| {
                    0.3 * (0.8 * i as f64).sin()
                }),
            };
            let mut changes = vec![
                ("design", Table { x: all.x, ..still.clone() }),
                ("response", Table { y: all.y, ..still.clone() }),
                ("weights", Table { weights: all.weights, ..still.clone() }),
            ];
            if table.penalty[[0, 0]] == 0.0 {
                changes.push(("penalty", Table { penalty: all.penalty, ..still }));
            }
            let last = table.y.ncols() - 1;
            let outputs = [
                Output::Lambda,
                Output::RemlScore,
                Output::Coefficient(3, last),
                Output::Fitted(4, last),
                Output::Edf,
            ];
            let adjoints = outputs.map(|output| table.adjoint(output));
            for (what, along) in changes {
                let mut fits = std::collections::HashMap::new();
                for (output, adjoint) in outputs.into_iter().zip(&adjoints) {
                    let refitted = adaptive_central_difference(|step| {
                        output.of(fits
                            .entry(step.to_bits())
                            .or_insert_with(|| table.moved(&along, step).fit()))
                    });
                    let slope = (&adjoint.grad_x * &along.x).sum()
                        + (&adjoint.grad_y * &along.y).sum()
                        + (&adjoint.grad_penalty * &along.penalty).sum()
                        + adjoint.grad_weights.dot(&along.weights);
                    assert_slope(&format!("{name}, {output:?} along the {what}"), slope, refitted);
                }
            }
        }
    }

    /// A penalty `RᵀR` whose root turns keeps its rank while its null space rotates,
    /// so the score is differentiable along the turn and `⟨grad_penalty, dS⟩` must
    /// match the refitted score's difference quotient, with more rows than
    /// coefficients and with fewer.
    #[test]
    fn score_gradient_follows_a_rotating_penalty_null_space() {
        let root = array![
            [0.3, 0.8, -0.5, 1.1, 0.4],
            [-0.6, 0.1, 0.9, 0.2, 0.7],
            [1.2, -0.3, 0.2, 0.5, -0.8]
        ];
        let turn = array![
            [-0.7, 0.2, 0.9, 0.1, -0.6],
            [0.4, 0.5, -0.1, -0.8, 0.3],
            [0.1, -0.9, 0.6, 0.2, 0.5]
        ];
        for rows in [20usize, 4] {
            let pick: Vec<usize> = (0..rows).map(|row| row * 19 / (rows - 1)).collect();
            let all = tall_table(1);
            let turned = |step: f64| {
                let root = &root + &(&turn * step);
                Table {
                    x: all.x.select(Axis(0), &pick),
                    y: all.y.select(Axis(0), &pick),
                    penalty: root.t().dot(&root),
                    weights: all.weights.select(Axis(0), &pick),
                }
            };
            let change = turn.t().dot(&root) + root.t().dot(&turn);
            let analytic = (&turned(0.0).adjoint(Output::RemlScore).grad_penalty * &change).sum();
            let score = |step: f64| turned(step).fit().reml_score;
            let numerical = (score(1e-4) - score(-1e-4)) / 2e-4;
            assert!(
                (analytic - numerical).abs() <= 1e-5 * (1.0 + numerical.abs()),
                "{rows} rows: analytic {analytic} against the refitted score's {numerical}"
            );
        }
    }

    /// Where the criterion has no curvature the strength has no slope, as when it runs to
    /// infinity. The coefficients and the score keep theirs.
    #[test]
    fn the_adjoint_keeps_its_explicit_part_on_a_flat_criterion() {
        let table = tall_table(1);
        let mut fit = table.fit();
        fit.reml_hess_rho = 0.0;
        let adjoint = gaussian_reml_multi_closed_form_backward_from_fit(
            table.x.view(),
            table.y.view(),
            table.penalty.view(),
            Some(table.weights.view()),
            &fit,
            1.0,
            None,
            None,
            1.0,
            1.0,
        )
        .expect("a definite Hessian of the coefficients");
        for slopes in [&adjoint.grad_x, &adjoint.grad_y, &adjoint.grad_penalty] {
            assert!(slopes.iter().all(|slope| slope.is_finite()), "{slopes}");
        }
        assert!(adjoint.grad_weights.iter().all(|slope| slope.is_finite()));
        assert!(adjoint.grad_y.iter().any(|slope| slope.abs() > 1e-6));
    }

    /// Block 1's truth is linear, so its strength often ends on the upper face of its
    /// domain. That face does not depend on `y`: a loss on `log λ₁` has no `y`
    /// gradient, and a loss on the free block's `log λ₀` follows the refitted one.
    #[test]
    fn a_block_strength_on_its_bound_has_no_implicit_response_gradient() {
        let n = 60usize;
        let a = |row: usize| -1.0 + 2.0 * row as f64 / (n - 1) as f64;
        let b = |row: usize| (2.3 * row as f64).sin();
        let designs = [
            Array2::from_shape_fn((n, 4), |(row, col)| a(row).powi(col as i32)),
            Array2::from_shape_fn((n, 3), |(row, col)| b(row).powi(col as i32 + 1)),
        ];
        let penalties = [
            Array2::from_diag(&array![0.0, 0.0, 1.0, 1.0]),
            Array2::from_diag(&array![0.0, 1.0, 1.0]),
        ];
        let weights = Array1::<f64>::ones(n);
        let mut on_the_face = 0usize;
        for seed in 1..=12 {
            let y = Array2::from_shape_fn((n, 1), |(row, _)| {
                (3.0 * a(row)).sin()
                    + 0.5 * b(row)
                    + 0.3 * (1.7 * (seed * (row + 1) * (row + 3)) as f64).sin()
            });
            let fit = |y: &Array2<f64>| {
                gaussian_reml_fit_blocks_exact(
                    &designs, &penalties, y.view(), Some(weights.view()), None,
                )
                .unwrap_or_else(|error| panic!("seed {seed}: {error}"))
                .log_lambdas
            };
            let rhos = fit(&y);
            let gradient = |seeded: usize| {
                let mut seeds = Array1::<f64>::zeros(2);
                seeds[seeded] = 1.0;
                gaussian_reml_fit_blocks_backward_analytic(
                    &designs, &penalties, y.view(), weights.view(),
                    rhos.as_slice().expect("contiguous"), None, None, None,
                    Some(seeds.view()), 0.0, None,
                )
                .unwrap_or_else(|error| panic!("seed {seed} backward: {error}"))
                .grad_y
            };
            let step = 1e-3;
            let (mut up, mut down) = (y.clone(), y.clone());
            up[[17, 0]] += step;
            down[[17, 0]] -= step;
            let (up, down) = (fit(&up), fit(&down));
            if rhos[1] != up[1] || rhos[1] != down[1] {
                continue;
            }
            on_the_face += 1;
            assert!(gradient(1).iter().all(|&value| value == 0.0), "seed {seed}");
            let numerical = (up[0] - down[0]) / (2.0 * step);
            let analytic = gradient(0)[[17, 0]];
            assert!(
                (analytic - numerical).abs() <= 1e-2 * (1.0 + numerical.abs()),
                "seed {seed}: {analytic} against {numerical}"
            );
        }
        assert!(on_the_face > 0, "no data set put block 1 on its bound");
    }

    // ---- A strength per block ----

    /// The profile of the first two columns and the last two, each under `penalty`.
    fn two_block_profile(
        design: &Array2<f64>,
        y: &Array2<f64>,
        penalty: &Array2<f64>,
    ) -> GaussianRemlBlocksProfile {
        let designs = [0, 2].map(|first| design.slice(s![.., first..first + 2]).to_owned());
        let penalties = [penalty.clone(), penalty.clone()];
        GaussianRemlBlocksProfile::new(&designs, &penalties, y.view(), None).expect("two blocks")
    }

    /// At large strengths the fit is that on the penalties' null spaces, one direction in each
    /// block. Elsewhere the gradient and the Hessian are the slopes of the cost and the gradient.
    #[test]
    fn a_block_profile_ends_at_the_null_space_fit_and_has_its_own_slopes() {
        let n = 24;
        let design = Array2::from_shape_fn((n, 4), |(row, column)| {
            (-1.0 + 2.0 * row as f64 / (n - 1) as f64).powi(column as i32)
        });
        let y = Array2::from_shape_fn((n, 2), |(row, response)| {
            let t = design[[row, 1]];
            0.7 - 0.4 * t + 0.3 * t * t + 0.05 * ((9 - 4 * response) as f64 * t).sin()
        });
        let profile = two_block_profile(&design, &y, &array![[1.0, -1.0], [-1.0, 1.0]]);
        let at = |rho: &Array1<f64>| profile.evaluate(rho.view()).expect("a profile");

        let sums = Array2::from_shape_fn((n, 2), |(row, block)| {
            design[[row, 2 * block]] + design[[row, 2 * block + 1]]
        });
        let factor = sums.t().dot(&sums).cholesky(Side::Lower).expect("two free directions");
        let free = factor.solve_mat(&sums.t().dot(&y));
        let high = at(&array![30.0, 30.0]);
        let missed = &high.fitted - &sums.dot(&free);
        assert!(missed.iter().all(|value| value.abs() < 1e-10));
        assert!(high.edf.iter().all(|edf| (edf - 1.0).abs() < 1e-10));
        assert!(high.gradient.iter().all(|slope| slope.abs() < 1e-10));

        let rho = array![0.2, -0.4];
        let center = at(&rho);
        for axis in 0..2 {
            let [below, above] = [-1e-4, 1e-4].map(|step| {
                let mut moved = rho.clone();
                moved[axis] += step;
                at(&moved)
            });
            assert!((center.gradient[axis] - (above.cost - below.cost) / 2e-4).abs() < 1e-7);
            let slopes = (above.gradient - below.gradient) / 2e-4;
            for other in 0..2 {
                assert!((center.hessian[[other, axis]] - slopes[other]).abs() < 1e-7);
            }
        }
    }

    /// Formed in the user's coordinates, `XᵀX + e^ρS` loses its definiteness near `ρ = 30`
    /// (#2830). The criterion is flat there, at the fit on the penalties' null spaces, and is no
    /// stationary point against its own rounding, so a start on it descends to the one minimum
    /// inside, as a start from zero does.
    #[test]
    fn block_reml_large_strength_start_is_coordinate_stable_2830() {
        let at = |row: usize| row as f64 / 11.0;
        let design = Array2::from_shape_fn((12, 4), |(row, column)| {
            let t = at(row);
            [1.0, t, (3.0 * t).sin(), (3.0 * t).cos()][column]
        });
        let y = Array2::from_shape_fn((12, 1), |(row, _)| {
            0.4 + 1.2 * at(row) + 0.03 * (7.0 * at(row)).sin()
        });
        let penalty = array![[1.0, -1.0], [-1.0, 1.0]];
        let designs =
            [design.slice(s![.., ..2]).to_owned(), design.slice(s![.., 2..]).to_owned()];
        let penalties = [penalty.clone(), penalty.clone()];
        let profile = two_block_profile(&design, &y, &penalty);
        let top = profile.evaluate(array![30.0, 30.0].view()).expect("the flat top");
        // Each criterion with the rounding band of its value.
        let [low, high] = [[0.0, 0.0], [30.0, 30.0]].map(|start| {
            let fit =
                gaussian_reml_fit_blocks_exact(&designs, &penalties, y.view(), None, Some(&start))
                    .unwrap_or_else(|error| panic!("from {start:?}: {error}"));
            let optimum = profile.evaluate(fit.log_lambdas.view()).expect("an optimum");
            (fit.reml_score, optimum.bands.objective)
        });
        assert!((low.0 - high.0).abs() <= low.1 + high.1, "{low:?} and {high:?}");
        assert!(top.cost - low.0 > top.bands.objective + low.1, "{} above {low:?}", top.cost);
    }

    /// A block profile and its strengths to rounding, by Newton steps from `start`. The search stops
    /// where one evaluation can't tell two criteria apart, too early for a difference quotient.
    fn settled(
        designs: &[Array2<f64>],
        penalties: &[Array2<f64>],
        y: &Array2<f64>,
        weights: ArrayView1<'_, f64>,
        start: &Array1<f64>,
    ) -> (Array1<f64>, GaussianRemlBlocksProfileEval) {
        let profile = GaussianRemlBlocksProfile::new(designs, penalties, y.view(), Some(weights))
            .expect("a block profile");
        let mut rhos = start.clone();
        for _ in 0..5 {
            let at = profile.evaluate(rhos.view()).expect("an evaluation");
            let step = at
                .hessian
                .cholesky(Side::Lower)
                .expect("a minimum")
                .solve_mat(&at.gradient.insert_axis(Axis(1)));
            rhos -= &step.column(0);
        }
        let at = profile.evaluate(rhos.view()).expect("an evaluation");
        (rhos, at)
    }

    /// Two responses with two blocks: every output against every input, by central differences along
    /// one direction for each input. The penalties keep their null spaces.
    #[test]
    fn the_gradient_of_a_block_fit_follows_every_input() {
        use rand::SeedableRng;
        use rand_distr::{Distribution, StandardNormal};

        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        let mut normal = |rows: usize, columns: usize| {
            Array2::<f64>::from_shape_fn((rows, columns), |_| StandardNormal.sample(&mut rng))
        };
        let n = 48;
        let at = |row: usize| row as f64 / n as f64;
        let slow = Array2::from_shape_fn((n, 4), |(row, column)| match column {
            0 => 1.0,
            1 => at(row) - 0.5,
            2 => (4.0 * at(row)).sin(),
            _ => (9.0 * at(row) + 0.3).cos(),
        });
        let waves: [f64; 3] = [14.0, 19.0, 25.0];
        let fast = Array2::from_shape_fn((n, 3), |(row, column)| (waves[column] * at(row)).sin());
        let y = Array2::from_shape_fn((n, 2), |(row, response)| {
            0.3 + at(row) + (3.0 * at(row) + response as f64).cos()
        }) + fast.dot(&array![[0.4, 0.1], [-0.3, 0.5], [0.2, -0.2]])
            + normal(n, 2) * 0.1;
        let bend = array![
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.6, 0.1, 0.0],
            [0.0, 0.1, 1.4, -0.2],
            [0.0, 0.0, -0.2, 2.5]
        ];
        // The two designs, the two penalties, the responses, and the weights as one column.
        let inputs = [
            slow,
            fast,
            bend,
            Array2::from_diag(&array![0.5, 1.0, 2.0]),
            y,
            Array2::from_shape_fn((n, 1), |(row, _)| 1.0 + 0.3 * (row as f64).sin()),
        ];
        let found = gaussian_reml_fit_blocks_exact(
            &inputs[..2],
            &inputs[2..4],
            inputs[4].view(),
            Some(inputs[5].column(0)),
            None,
        )
        .expect("a fit")
        .log_lambdas;
        let fit = |inputs: &[Array2<f64>; 6]| {
            settled(&inputs[..2], &inputs[2..4], &inputs[4], inputs[5].column(0), &found)
        };
        let (rhos, _) = fit(&inputs);
        assert!(
            (&rhos - &found).iter().all(|moved| moved.abs() < 1e-4),
            "the search stopped at {found}, the minimum is at {rhos}"
        );
        let (coefficients, fitted) = (normal(7, 2), normal(n, 2));
        let (lambdas, edf) = (array![0.7, -0.4], array![-0.9, 0.6]);
        for output in 0..5 {
            let on = |own: usize| f64::from(u8::from(own == output));
            let loss = |fit: &GaussianRemlBlocksProfileEval| {
                on(0) * (&fit.coefficients * &coefficients).sum()
                    + on(1) * (&fit.fitted * &fitted).sum()
                    + on(2) * fit.lambdas.dot(&lambdas)
                    + on(3) * fit.cost
                    + on(4) * fit.edf.dot(&edf)
            };
            let backward = gaussian_reml_fit_blocks_backward_analytic(
                &inputs[..2],
                &inputs[2..4],
                inputs[4].view(),
                inputs[5].column(0),
                rhos.as_slice().expect("contiguous"),
                Some((&coefficients * on(0)).view()),
                Some((&fitted * on(1)).view()),
                Some((&lambdas * on(2)).view()),
                None,
                on(3),
                Some((&edf * on(4)).view()),
            )
            .expect("a gradient");
            let mut gradients = backward.grad_designs;
            gradients.extend(backward.grad_penalties);
            gradients.push(backward.grad_y);
            gradients.push(backward.grad_weights.insert_axis(Axis(1)));
            for (input, gradient) in gradients.iter().enumerate() {
                let mut direction = normal(gradient.nrows(), gradient.ncols());
                if input == 2 || input == 3 {
                    let own = &inputs[input];
                    direction = own.dot(&(&direction + &direction.t())).dot(own);
                }
                direction /= gam_linalg::utils::frobenius_norm(direction.view());
                let step = 1e-4;
                let moved = |sign: f64| {
                    let mut moved = inputs.clone();
                    moved[input].scaled_add(sign * step, &direction);
                    loss(&fit(&moved).1)
                };
                let numeric = (moved(1.0) - moved(-1.0)) / (2.0 * step);
                let analytic = (gradient * &direction).sum();
                let size = gam_linalg::utils::frobenius_norm(gradient.view());
                assert!(
                    (analytic - numeric).abs() <= 1e-5 * (1.0 + size),
                    "output {output}, input {input}: {analytic:e} against {numeric:e}"
                );
            }
        }
    }

    /// A column whose coefficient is far from zero has its strength below what the design and the
    /// ridge alone resolve. That is no bound: the strength follows the response, and so does the
    /// gradient.
    #[test]
    fn a_strength_beside_a_steep_column_has_a_gradient() {
        let n = 60;
        let at = |row: usize| (row as f64 + 0.5) / n as f64 - 0.5;
        let designs = [
            Array2::from_shape_fn((n, 1), |(row, _)| at(row * 17 % n)),
            Array2::from_shape_fn((n, 3), |(row, wave)| {
                (std::f64::consts::PI * (wave + 1) as f64 * at(row)).cos()
            }),
        ];
        let penalties = [array![[1.0]], Array2::from_diag(&array![1.0, 16.0, 81.0])];
        let weights = Array1::<f64>::ones(n);
        let y = Array2::from_shape_fn((n, 1), |(row, _)| {
            let noise = 0.14 * ((row * row) as f64 * 3.88).sin();
            1e7 * designs[0][[row, 0]] + 0.5 * designs[1][[row, 1]] + noise
        });
        let found =
            gaussian_reml_fit_blocks_exact(&designs, &penalties, y.view(), None, None)
                .expect("a fit")
                .log_lambdas;
        let fit = |y: &Array2<f64>| settled(&designs, &penalties, y, weights.view(), &found).0;
        let rhos = fit(&y);
        // Where the ridge has the energy of one variance of the noise, `λ = σ²/β²`.
        assert!(rhos[0] < -35.0, "the ridge has the strength exp({})", rhos[0]);
        let backward = gaussian_reml_fit_blocks_backward_analytic(
            &designs,
            &penalties,
            y.view(),
            weights.view(),
            rhos.as_slice().expect("contiguous"),
            None,
            None,
            None,
            Some(array![1.0, 0.0].view()),
            0.0,
            None,
        )
        .expect("a gradient");
        let direction = Array2::from_shape_fn((n, 1), |(row, _)| (row as f64 * 2.3).sin());
        let step = 1e-3;
        let moved = |sign: f64| fit(&(&y + &(&direction * (sign * step))))[0];
        let numeric = (moved(1.0) - moved(-1.0)) / (2.0 * step);
        let analytic = (&backward.grad_y * &direction).sum();
        assert!(numeric.abs() > 1e-2, "the direction doesn't move the strength: {numeric:e}");
        assert!(
            (analytic - numeric).abs() <= 1e-2 * (1.0 + numeric.abs()),
            "{analytic:e} against {numeric:e}"
        );
    }
}
