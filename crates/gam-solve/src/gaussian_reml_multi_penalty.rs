//! Exact profiled Gaussian REML over several response columns that share one design, several penalties, one
//! smoothing vector and one dispersion (#2946).
//!
//! Model: `Y = XB + E` with `Y` `n × m`, `X` `n × p`, every column `y_c = Xβ_c + ε_c`, `ε_c ~ N(0, σ²I)`, and the
//! improper prior `β_c ~ N(0, σ²S_λ⁺)` with `S_λ = Σ_k λ_k S_k`, `λ_k = e^{ρ_k}`. The columns are coordinates of one
//! vector-valued response (whitened output directions), so `λ` and `σ²` are shared. Integrating the coefficients and
//! profiling `σ̂² = q/ν`,
//!
//! ```text
//!   V(ρ) = ½[ ν(1 + log(2πq/ν)) + m·log|K| − m·log|S_λ|₊ ],     K = XᵀX + S_λ,   ν = m(n − M_p),
//!   q(ρ) = Σ_c min_β ‖y_c − Xβ‖² + βᵀS_λβ,
//! ```
//!
//! with `M_p = dim ∩_k ker S_k`, the declared null space. At `m = 1`, `K = 1` this is the criterion of
//! [`crate::gaussian_reml::gaussian_reml_multi_closed_form`].
//!
//! **No penalty.** Without a penalty `log|S_λ|₊ = 0`, the null space is all of `B`, and the fit is least squares.
//!
//! **One reduction serves every column.** One Householder QR `X = QR` rotates the responses once: the tail of `QᵀY`
//! is the unpenalized residual `r0` and its head `Z` (`p × m`) carries everything else. `q` depends on `Z` only through
//! `ZZᵀ`, so when `m > p` a QR of `Zᵀ` compresses the `m` columns to `C` (`p × p`) with `CCᵀ = ZZᵀ`. Each evaluation
//! is then independent of `n` and `m`: one Householder QR of the stacked root
//!
//! ```text
//!   A(λ) = [R; √λ_1 L_1; …; √λ_K L_K],   S_k = L_kᵀL_k,   AᵀA = K,
//! ```
//!
//! applied to `[C; 0]`. Its tail is the penalized residual as a sum of squares (nothing cancels), its head gives
//! `B̂ = R_A⁻¹·head`, and `log|K| = 2Σ log|r_ii|` is priced at root scale, `O(ε√κ(K))`. `log|S_λ|₊` and its ρ-derivatives
//! come from the one owner, [`PenaltyPseudologdet`], at root scale too.
//!
//! **Derivatives** (analytic; `P̃_k = √λ_k L_k R_A⁻¹`, `M_k = √λ_k L_k B̂`, `Ẽ_k = P̃_kᵀM_k`):
//!
//! ```text
//!   τ_k = λ_k tr(K⁻¹S_k) = ‖P̃_k‖²,          b_k = λ_k tr(B̂ᵀS_kB̂) = ‖M_k‖²,
//!   ∂_k q = b_k,                             ∂²_kj q = δ_kj b_k − 2⟨Ẽ_k, Ẽ_j⟩,
//!   ∂_k log|K| = τ_k,                        ∂²_kj log|K| = δ_kj τ_k − ‖P̃_k P̃_jᵀ‖²,
//!   ∂_k V = ½[(ν/q)∂_k q + m ∂_k log|K| − m ∂_k log|S_λ|₊],
//!   ∂²_kj V = ½[(ν/q)∂²_kj q − (ν/q²)∂_k q ∂_j q + m ∂²_kj log|K| − m ∂²_kj log|S_λ|₊].
//! ```
//!
//! `∂_k q` is the envelope theorem at the penalized minimizer, and `∂B̂/∂ρ_j = −λ_j K⁻¹S_jB̂`. The effective degrees
//! of freedom are `edf = tr(K⁻¹XᵀX) = p − Σ_k τ_k`; `τ_k` is published per penalty because it is the only additive
//! split of the total when penalties overlap.
//!
//! **Rank.** Each penalty's root is read off its own spectrum above
//! [`gam_linalg::roundoff::symmetric_spectrum_rounding_band`]. The null space is the rank complement of the stacked
//! unit-norm roots under [`gam_linalg::roundoff::factor_rank_partition`]; the caller declares it, and the declaration,
//! that predicate and the rank that prices `log|S_λ|₊` must agree or construction refuses.
//!
//! **Rounding.** Every published quantity carries a first-order forward-error bound built from the backward errors of
//! the arithmetic that produced it: Householder QR and its application to a right-hand side (Higham, *ASNA* 2nd ed.,
//! Thms 19.4-19.5, `‖ΔA_j‖ ≤ γ_{mn}‖A_j‖`, with the theorems' small constant taken as one), the symmetric
//! eigensolver behind each root (`‖ΔS_k‖₂ ≤ p·ε·‖S_k‖₂`), the stacked-root SVD
//! ([`gam_linalg::roundoff::factor_singular_band`]) and compensated summation. The residual bound uses the envelope
//! theorem (a perturbation moves the minimum by the objective's own first-order change at the minimizer). The
//! log-determinant bounds use `|δ log det(AᵀA)| ≤ 2‖A⁺‖_F‖ΔA‖_F` and `|tr(K⁻¹ΔS)| ≤ ‖ΔS‖₂·tr(K⁻¹)`.
//!
//! **Optimization.** `ρ̂` comes only from the outer optimizer's converged, certified run (SPEC 22) on the derived
//! resolvability domain ([`crate::estimate::rho_domain::resolvability_domain_from_gram_blocks`]).

use std::f64::consts::PI;

use faer::Side;
use gam_linalg::faer_ndarray::{
    FaerArrayView, FaerEigh, HouseholderQr, decomposition_parallelism, fast_ab, fast_ata,
};
use gam_linalg::roundoff::{
    FactorRankPartition, SymmetricAssembly, UNIT_ROUNDOFF, accumulation_growth, compensated_band,
    factor_rank_partition, factor_singular_band, resolved_eigenvalue_count,
    symmetric_spectrum_rounding_band,
};
use gam_linalg::utils::validate_finite_symmetric_matrix;
use gam_linalg::utils::frobenius_norm;
use gam_math::roundoff::CompensatedSum;
use gam_terms::construction::CanonicalPenalty;
use gam_problem::{Derivative, OuterEval, OuterEvalOrder};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::estimate::EstimationError;
use crate::estimate::outer_eval_capture::{
    InnerResidualCharge, InnerResidualSource, record_certificate_inner_residual,
};
use crate::estimate::reml::penalized_root::{PenalizedRoot, PenaltyComponents, RowTriangle};
use crate::estimate::reml::penalty_logdet::PenaltyPseudologdet;
use crate::estimate::reml::reml_outer_engine::HessianFactorization;
use crate::rho_optimizer::{FallbackPolicy, OuterProblem};

/// A validated multi-response, multi-penalty Gaussian REML problem, reduced once to `p`-sized statistics.
#[derive(Clone, Debug)]
pub struct GaussianRemlMultiPenaltyProblem {
    observations: usize,
    responses: usize,
    coefficients: usize,
    nullity: usize,
    /// `R` from the QR of `X`, `min(n, p) × p`.
    design_upper: Array2<f64>,
    /// `Z`: the head of `QᵀY`, `min(n, p) × m`.
    rotated_head: Array2<f64>,
    /// `C` with `CCᵀ = ZZᵀ`, at most `min(n, p)` columns.
    compressed_head: Array2<f64>,
    /// `Σ_c r0_c`, the tail energy of `QᵀY`, compensated.
    unpenalized_residual: f64,
    penalties: Vec<Array2<f64>>,
    /// `L_k` with `L_kᵀL_k = S_k` on `S_k`'s resolved range.
    roots: Vec<Array2<f64>>,
    /// `‖S_k − L_kᵀL_k‖₂` bound: the eigensolver's backward error `p·ε·‖S_k‖₂` plus the truncated modes, which lie
    /// inside that same band.
    penalty_rounding: Vec<f64>,
    /// The same bound for the roots [`PenaltyPseudologdet`] forms: the backward error plus its own truncation.
    pseudo_penalty_rounding: Vec<f64>,
    response_frobenius: f64,
    /// `γ_{n·p}`: Householder backward-error growth of the design QR and its application to `Y`.
    design_rotation_growth: f64,
    /// `γ_{m·min(n,p)}` when the columns were compressed, else zero.
    compression_growth: f64,
    rho_lower: Array1<f64>,
    rho_upper: Array1<f64>,
}

/// Each penalty's root on its resolved range with its rounding bands, and the rank partition of the stacked roots
/// normalized to unit spectral norm.
struct PenaltyStructure {
    roots: Vec<Array2<f64>>,
    penalty_rounding: Vec<f64>,
    pseudo_penalty_rounding: Vec<f64>,
    stacked_rows: usize,
    partition: FactorRankPartition,
}

/// The criterion, its analytic ρ-derivatives and its parts at one `ρ`, each with its forward-error bound.
#[derive(Clone, Debug)]
pub struct GaussianRemlMultiPenaltyEvaluation {
    pub rho: Array1<f64>,
    pub lambdas: Array1<f64>,
    /// `V(ρ)`, the negative profiled restricted log-likelihood.
    pub reml_score: f64,
    pub reml_score_roundoff: f64,
    pub reml_gradient: Array1<f64>,
    pub reml_hessian: Array2<f64>,
    /// How far `reml_score` lies above its minimum over the coefficients, because `B̂` solves the normal equations to
    /// a residual `r` and not exactly: `q` is `‖R_A⁻ᵀr‖²` above its minimum. Infinite when that is all of `q`.
    pub coefficient_excess: f64,
    /// `q`, the pooled penalized residual quadratic over every column.
    pub residual_quadratic: f64,
    pub residual_quadratic_roundoff: f64,
    /// `ν = m(n − M_p)`.
    pub dispersion_dof: f64,
    /// `σ̂² = q/ν`.
    pub sigma2: f64,
    /// `log|XᵀX + S_λ|`, counted once (the criterion carries it `m` times).
    pub log_det_penalized_normal: f64,
    /// `log|S_λ|₊`, counted once.
    pub log_pseudo_det_penalty: f64,
    /// `τ_k = λ_k tr(K⁻¹S_k)`: the shrinkage penalty `k` exerts; `edf = p − Σ_k τ_k`.
    pub penalty_trace: Array1<f64>,
    /// `tr(K⁻¹XᵀX)`, shared by every column.
    pub edf: f64,
    pub edf_roundoff: f64,
}

/// A converged fit: the evaluation at `ρ̂`, the per-column coefficients and the domain the search ran on.
#[derive(Clone, Debug)]
pub struct GaussianRemlMultiPenaltyFit {
    pub evaluation: GaussianRemlMultiPenaltyEvaluation,
    /// `p × m`: column `c` is `β̂_c`.
    pub coefficients: Array2<f64>,
    /// First-order bound on the Frobenius norm of the coefficients' rounding error.
    pub coefficients_roundoff: f64,
    /// How far numerical error may have moved the criterion at `ρ̂`
    /// ([`GaussianRemlMultiPenaltyProblem::criterion_error`]).
    pub criterion_error: f64,
    pub rho_lower: Array1<f64>,
    pub rho_upper: Array1<f64>,
    pub iterations: usize,
    /// The outer optimizer's analytic optimality certificate at `ρ̂`.
    pub certificate: Option<crate::rho_optimizer::OuterCriterionCertificate>,
    /// Per penalty: interior, or railed at which edge of the domain, read off the certificate's railed coordinates.
    pub rho_placement: Vec<GaussianRemlMultiPenaltyRhoPlacement>,
}

/// Where a fitted log-strength sits in its derived domain, as the outer optimizer's certificate reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GaussianRemlMultiPenaltyRhoPlacement {
    /// Not railed: `∂V/∂ρ_k = 0` to the certificate's resolution.
    Interior,
    /// Railed at the lower edge of the resolvability domain (the penalty is off to the gradient's resolution).
    LowerBound,
    /// Railed at the upper edge (the penalty's range is switched off to the gradient's resolution).
    UpperBound,
    /// The optimizer returned no certificate, so the placement is not established.
    Unaudited,
}

/// `A(λ)`'s QR and the pieces every consumer of it needs.
struct StackedRootFactor {
    lambdas: Array1<f64>,
    /// `√λ_k L_k`.
    scaled_roots: Vec<Array2<f64>>,
    qr: HouseholderQr,
    /// `R_A`, `p × p`.
    upper: faer::Mat<f64>,
    rows: usize,
    frobenius: f64,
    /// `Σ_k λ_k·p·ε·‖S_k‖₂`: the roots' formation error as a bound on `‖ΔS_λ‖₂`.
    penalty_rounding: f64,
    /// `γ_{rows·p}`.
    rotation_growth: f64,
}

/// `QᵀA [head; 0]`, split at `p`.
struct StackedProjection {
    head: faer::Mat<f64>,
    tail_energy: f64,
}

fn faer_to_array(matrix: faer::MatRef<'_, f64>) -> Array2<f64> {
    Array2::from_shape_fn((matrix.nrows(), matrix.ncols()), |(row, col)| {
        matrix[(row, col)]
    })
}

impl GaussianRemlMultiPenaltyProblem {
    /// Validate and reduce `Y = XB + E` under penalties `S_1..S_K` with declared null-space dimension
    /// `declared_nullity = dim ∩_k ker S_k`.
    pub fn new(
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
        penalties: &[Array2<f64>],
        declared_nullity: usize,
    ) -> Result<Self, EstimationError> {
        Self::reduce(x, y, None, penalties, Some(declared_nullity))
    }

    /// The problem of `observations` rows `[X Y] = Q·[x y]`, where `Q` has orthonormal columns: `[x y]` is the triangle
    /// of a QR taken a block of rows at a time. The null space is the one that the penalties have.
    pub fn from_root(
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
        observations: usize,
        penalties: &[Array2<f64>],
    ) -> Result<Self, EstimationError> {
        Self::reduce(x, y, Some(observations), penalties, None)
    }

    /// Read each penalty's root off its own spectrum above [`symmetric_spectrum_rounding_band`], and partition the
    /// stacked unit-norm roots by [`factor_rank_partition`].
    fn penalty_structure(
        penalties: &[Array2<f64>],
        p: usize,
    ) -> Result<PenaltyStructure, EstimationError> {
        let mut roots = Vec::with_capacity(penalties.len());
        let mut penalty_rounding = Vec::with_capacity(penalties.len());
        let mut pseudo_penalty_rounding = Vec::with_capacity(penalties.len());
        let mut normalized_rows = Vec::new();
        for (k, penalty) in penalties.iter().enumerate() {
            if penalty.dim() != (p, p) {
                crate::bail_invalid_estim!(
                    "multi-penalty Gaussian REML penalty {k} is {}x{}, expected {p}x{p}",
                    penalty.nrows(),
                    penalty.ncols()
                );
            }
            // A declared penalty carries the exact-symmetry contract.
            validate_finite_symmetric_matrix(
                penalty,
                SymmetricAssembly::Mirrored,
                "multi-penalty Gaussian REML penalty",
            )
            .map_err(|error| EstimationError::InvalidInput(format!("penalty {k}: {error}")))?;
            let (eigenvalues, eigenvectors) = penalty
                .eigh(Side::Lower)
                .map_err(EstimationError::LinearSystemSolveFailed)?;
            let spectrum = eigenvalues.to_vec();
            let band = symmetric_spectrum_rounding_band(&spectrum);
            if let Some(negative) = spectrum.iter().find(|&&value| value < -band) {
                crate::bail_invalid_estim!(
                    "multi-penalty Gaussian REML penalty {k} is not positive semidefinite: eigenvalue \
                     {negative:.3e} is below the spectrum's rounding band -{band:.3e}"
                );
            }
            let rank = resolved_eigenvalue_count(&spectrum, 0.0);
            if rank == 0 {
                crate::bail_invalid_estim!(
                    "multi-penalty Gaussian REML penalty {k} has no eigenvalue above its rounding band"
                );
            }
            let norm = spectrum
                .iter()
                .fold(0.0_f64, |acc, value| acc.max(value.abs()));
            let mut root = Array2::<f64>::zeros((rank, p));
            for (row, index) in (0..p).filter(|&index| spectrum[index] > band).enumerate() {
                let scale = spectrum[index].sqrt();
                for col in 0..p {
                    root[[row, col]] = scale * eigenvectors[[col, index]];
                }
            }
            let owner_threshold =
                crate::estimate::reml::reml_outer_engine::positive_eigenvalue_threshold(&spectrum);
            let owner_truncation = spectrum
                .iter()
                .filter(|&&value| value <= owner_threshold)
                .fold(0.0_f64, |acc, value| acc.max(value.abs()));
            normalized_rows.push(root.mapv(|value| value / norm.sqrt()));
            roots.push(root);
            penalty_rounding.push(2.0 * band);
            pseudo_penalty_rounding.push(band + owner_truncation);
        }

        // The joint null space ∩ ker S_k is invariant to each penalty's positive scale, so its rank is read off the
        // stacked roots normalized to unit spectral norm.
        let stacked_rows: usize = normalized_rows.iter().map(Array2::nrows).sum();
        let mut stacked = Array2::<f64>::zeros((stacked_rows, p));
        let mut offset = 0;
        for block in &normalized_rows {
            stacked
                .slice_mut(ndarray::s![offset..offset + block.nrows(), ..])
                .assign(block);
            offset += block.nrows();
        }
        let partition =
            factor_rank_partition(&stacked, 0.0).map_err(EstimationError::LinearSystemSolveFailed)?;
        Ok(PenaltyStructure {
            roots,
            penalty_rounding,
            pseudo_penalty_rounding,
            stacked_rows,
            partition,
        })
    }

    fn reduce(
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
        reduced_from: Option<usize>,
        penalties: &[Array2<f64>],
        declared_nullity: Option<usize>,
    ) -> Result<Self, EstimationError> {
        let (rows, p) = x.dim();
        let m = y.ncols();
        if rows == 0 || p == 0 || m == 0 {
            crate::bail_invalid_estim!(
                "multi-penalty Gaussian REML needs at least one row, column and response; got n={rows}, p={p}, m={m}"
            );
        }
        if y.nrows() != rows {
            crate::bail_invalid_estim!(
                "multi-penalty Gaussian REML row mismatch: X has {rows} rows but Y has {}",
                y.nrows()
            );
        }
        if x.iter().chain(y.iter()).any(|value| !value.is_finite()) {
            crate::bail_invalid_estim!(
                "multi-penalty Gaussian REML design and responses must be finite"
            );
        }
        let n = reduced_from.unwrap_or(rows);

        let PenaltyStructure {
            roots,
            penalty_rounding,
            pseudo_penalty_rounding,
            stacked_rows,
            partition,
        } = Self::penalty_structure(penalties, p)?;
        let nullity = p - partition.rank;
        if let Some(declared_nullity) = declared_nullity
            && nullity != declared_nullity
        {
            crate::bail_invalid_estim!(
                "multi-penalty Gaussian REML declared null space of dimension {declared_nullity}, but the \
                 penalties' stacked roots leave {nullity}"
            );
        }
        let unit = vec![1.0; penalties.len()];
        let pseudo = PenaltyPseudologdet::from_components(penalties, &unit)
            .map_err(EstimationError::InvalidInput)?;
        if pseudo.rank() != partition.rank {
            crate::bail_invalid_estim!(
                "multi-penalty Gaussian REML rank disagreement: the stacked-root predicate gives rank {} but \
                 the penalty pseudo-determinant owner prices rank {}",
                partition.rank,
                pseudo.rank()
            );
        }
        if n <= nullity {
            crate::bail_invalid_estim!(
                "multi-penalty Gaussian REML needs more observed rows than the null-space dimension; \
                 got n={n}, nullity={nullity}"
            );
        }

        let x_owned = x.to_owned();
        let design_qr = HouseholderQr::new(FaerArrayView::new(&x_owned).as_ref());
        let design_upper = faer_to_array(design_qr.r());
        let head_rows = design_upper.nrows();
        if head_rows + stacked_rows < p {
            crate::bail_invalid_estim!(
                "multi-penalty Gaussian REML penalized normal matrix is singular for every λ: the design rank \
                 bound {head_rows} plus the penalty ranks {stacked_rows} is below p={p}"
            );
        }
        let mut rotated = faer::Mat::<f64>::from_fn(rows, m, |row, col| y[[row, col]]);
        design_qr.apply_transpose_on_the_left(rotated.as_mut());
        let rotated_head = Array2::from_shape_fn((head_rows, m), |(row, col)| rotated[(row, col)]);
        let mut tail = CompensatedSum::default();
        for col in 0..m {
            for row in head_rows..rows {
                tail.add(rotated[(row, col)] * rotated[(row, col)]);
            }
        }
        drop(rotated);

        let (compressed_head, compression_growth) = if m > head_rows {
            let transposed = rotated_head.t().to_owned();
            let compression = HouseholderQr::new(FaerArrayView::new(&transposed).as_ref());
            (
                faer_to_array(compression.r()).t().to_owned(),
                accumulation_growth(m.saturating_mul(head_rows)),
            )
        } else {
            (rotated_head.clone(), 0.0)
        };

        let gram = fast_ata(&design_upper);
        let (rho_lower, rho_upper) =
            crate::estimate::rho_domain::resolvability_domain_from_gram_blocks(
                &gram,
                penalties.iter().map(|penalty| (0..p, penalty)),
                penalties.len(),
            );

        let mut problem = Self {
            observations: n,
            responses: m,
            coefficients: p,
            nullity,
            response_frobenius: frobenius_norm(y),
            design_upper,
            rotated_head,
            compressed_head,
            unpenalized_residual: tail.value(),
            penalties: penalties.to_vec(),
            roots,
            penalty_rounding,
            pseudo_penalty_rounding,
            design_rotation_growth: accumulation_growth(n.saturating_mul(p)),
            compression_growth,
            rho_lower,
            rho_upper,
        };
        // `∂q/∂ρ_k = λ_k tr(B̂ᵀS_kB̂) ≥ 0`, so a residual resolved at the domain's lower corner is resolved on the
        // whole domain; an interpolated response has no finite profiled dispersion and is refused.
        // This is the evaluator's own predicate (`q > δq`). The refusal names the pooled residual over every column
        // (`output` 0) at the lower corner, whose smallest coordinate the scalar `rho` field carries.
        let (residual, residual_roundoff) =
            problem.residual_quadratic_at(problem.rho_lower.view())?;
        if !(residual > residual_roundoff) {
            return Err(EstimationError::ProfiledResidualUnresolved {
                output: 0,
                rho: problem
                    .rho_lower
                    .iter()
                    .fold(f64::INFINITY, |acc, value| acc.min(*value)),
                residual,
                resolution: residual_roundoff,
                ywy: problem.response_frobenius * problem.response_frobenius,
                design_columns: p,
                observations: n,
            });
        }
        let (coefficients, _) = problem.coefficients(problem.rho_lower.view())?;
        let left = &problem.rotated_head - &problem.design_upper.dot(&coefficients);
        let left = left.iter().map(|v| v * v).sum::<f64>() + problem.unpenalized_residual;
        if left > residual_roundoff {
            let variance = left / (m * (n - nullity)) as f64;
            for (edge, penalty) in problem.rho_lower.iter_mut().zip(&problem.penalties) {
                let energy = (&penalty.dot(&coefficients) * &coefficients).sum();
                *edge = crate::estimate::rho_domain::lower_past_energy(*edge, variance, energy);
            }
        }
        Ok(problem)
    }

    fn stacked_root_factor(
        &self,
        rho: ArrayView1<'_, f64>,
    ) -> Result<StackedRootFactor, EstimationError> {
        if rho.len() != self.penalties.len() {
            crate::bail_invalid_estim!(
                "multi-penalty Gaussian REML expects {} log-strengths, got {}",
                self.penalties.len(),
                rho.len()
            );
        }
        let lambdas = Array1::from_vec(
            gam_problem::checked_exp_log_strengths(rho.iter().copied())
                .map_err(|error| EstimationError::InvalidInput(error.to_string()))?,
        );
        let p = self.coefficients;
        let scaled_roots: Vec<Array2<f64>> = self
            .roots
            .iter()
            .zip(lambdas.iter())
            .map(|(root, &lambda)| root.mapv(|value| lambda.sqrt() * value))
            .collect();
        let rows =
            self.design_upper.nrows() + scaled_roots.iter().map(Array2::nrows).sum::<usize>();
        let mut stacked = faer::Mat::<f64>::zeros(rows, p);
        let mut offset = 0;
        for block in std::iter::once(&self.design_upper).chain(scaled_roots.iter()) {
            for row in 0..block.nrows() {
                for col in 0..p {
                    stacked[(offset + row, col)] = block[[row, col]];
                }
            }
            offset += block.nrows();
        }
        let mut energy = CompensatedSum::default();
        for col in 0..p {
            for row in 0..rows {
                energy.add(stacked[(row, col)] * stacked[(row, col)]);
            }
        }
        let qr = HouseholderQr::new(stacked.as_ref());
        let upper = qr.r().to_owned();
        if (0..p).any(|index| !(upper[(index, index)].is_finite() && upper[(index, index)] != 0.0))
        {
            return Err(EstimationError::TrialPointRefused {
                reason: "multi-penalty Gaussian REML penalized normal matrix is singular at this ρ"
                    .to_string(),
            });
        }
        let penalty_rounding = self
            .penalty_rounding
            .iter()
            .zip(lambdas.iter())
            .map(|(band, lambda)| lambda * band)
            .sum();
        Ok(StackedRootFactor {
            lambdas,
            scaled_roots,
            qr,
            upper,
            rows,
            frobenius: energy.value().sqrt(),
            penalty_rounding,
            rotation_growth: accumulation_growth(rows.saturating_mul(p)),
        })
    }

    fn project(&self, factor: &StackedRootFactor, head: ArrayView2<'_, f64>) -> StackedProjection {
        let p = self.coefficients;
        let columns = head.ncols();
        let mut target = faer::Mat::<f64>::zeros(factor.rows, columns);
        for row in 0..head.nrows() {
            for col in 0..columns {
                target[(row, col)] = head[[row, col]];
            }
        }
        factor.qr.apply_transpose_on_the_left(target.as_mut());
        let mut tail = CompensatedSum::default();
        for col in 0..columns {
            for row in p..factor.rows {
                tail.add(target[(row, col)] * target[(row, col)]);
            }
        }
        StackedProjection {
            head: faer::Mat::<f64>::from_fn(p, columns, |row, col| target[(row, col)]),
            tail_energy: tail.value(),
        }
    }

    fn solve_upper(factor: &StackedRootFactor, mut rhs: faer::Mat<f64>) -> Array2<f64> {
        faer::linalg::triangular_solve::solve_upper_triangular_in_place(
            factor.upper.as_ref(),
            rhs.as_mut(),
            decomposition_parallelism(),
        );
        faer_to_array(rhs.as_ref())
    }

    /// `(q, bound on |δq|)` at `ρ`; the bound is the residual term of [`Self::evaluate`].
    fn residual_quadratic_at(
        &self,
        rho: ArrayView1<'_, f64>,
    ) -> Result<(f64, f64), EstimationError> {
        let factor = self.stacked_root_factor(rho)?;
        let projection = self.project(&factor, self.compressed_head.view());
        let fitted = Self::solve_upper(&factor, projection.head);
        let residual = self.unpenalized_residual + projection.tail_energy;
        Ok((
            residual,
            self.residual_roundoff(
                &factor,
                residual,
                projection.tail_energy,
                frobenius_norm(fitted.view()),
            ),
        ))
    }

    /// Envelope-theorem bound on `|δq|`: the data and design perturbations `ΔY`, `ΔA` (QR backward errors) move the
    /// minimum by `2⟨r, ΔY − ΔA·B̂⟩`, the roots' formation error by `tr(B̂ᵀΔS_λB̂)`, plus the compensated sums.
    fn residual_roundoff(
        &self,
        factor: &StackedRootFactor,
        residual: f64,
        penalized_residual: f64,
        coefficient_frobenius: f64,
    ) -> f64 {
        let rotation = self.design_rotation_growth + factor.rotation_growth;
        let perturbation = rotation
            * (self.response_frobenius + factor.frobenius * coefficient_frobenius)
            + self.compression_growth * self.response_frobenius;
        2.0 * residual.sqrt() * perturbation
            + perturbation * perturbation
            + factor.penalty_rounding * coefficient_frobenius * coefficient_frobenius
            + compensated_band(1, self.unpenalized_residual)
            + compensated_band(1, penalized_residual)
            + UNIT_ROUNDOFF * residual
    }

    /// The criterion, its analytic ρ-gradient and ρ-Hessian, and its parts at `ρ`.
    pub fn evaluate(
        &self,
        rho: ArrayView1<'_, f64>,
    ) -> Result<GaussianRemlMultiPenaltyEvaluation, EstimationError> {
        let factor = self.stacked_root_factor(rho)?;
        let p = self.coefficients;
        let penalty_count = self.penalties.len();
        let m = self.responses as f64;

        let projection = self.project(&factor, self.compressed_head.view());
        let penalized_residual = projection.tail_energy;
        let fitted = Self::solve_upper(&factor, projection.head);
        let coefficient_frobenius = frobenius_norm(fitted.view());
        let residual = self.unpenalized_residual + penalized_residual;
        let residual_roundoff =
            self.residual_roundoff(&factor, residual, penalized_residual, coefficient_frobenius);
        if !(residual > residual_roundoff) {
            return Err(EstimationError::TrialPointRefused {
                reason: format!(
                    "multi-penalty Gaussian REML residual quadratic {residual:.3e} does not exceed its rounding \
                     bound {residual_roundoff:.3e} at this ρ"
                ),
            });
        }

        let inverse = Self::solve_upper(&factor, faer::Mat::<f64>::identity(p, p));
        let inverse_trace = frobenius_norm(inverse.view()).powi(2);
        let rotation = self.design_rotation_growth + factor.rotation_growth;

        let mut log_det = CompensatedSum::default();
        let mut log_det_magnitude = 0.0;
        for index in 0..p {
            let term = 2.0 * factor.upper[(index, index)].abs().ln();
            log_det.add(term);
            log_det_magnitude += term.abs();
        }
        let log_det_normal = log_det.value();
        let log_det_normal_roundoff = 2.0 * inverse_trace.sqrt() * rotation * factor.frobenius
            + inverse_trace * factor.penalty_rounding
            + accumulation_growth(p) * log_det_magnitude;

        let shrink: Vec<Array2<f64>> = factor
            .scaled_roots
            .iter()
            .map(|root| fast_ab(root, &inverse))
            .collect();
        let moved: Vec<Array2<f64>> = factor
            .scaled_roots
            .iter()
            .map(|root| fast_ab(root, &fitted))
            .collect();
        let adjoint: Vec<Array2<f64>> = shrink
            .iter()
            .zip(moved.iter())
            .map(|(left, right)| fast_ab(&left.t(), right))
            .collect();
        let penalty_trace =
            Array1::from_iter(shrink.iter().map(|block| frobenius_norm(block.view()).powi(2)));
        let residual_gradient =
            Array1::from_iter(moved.iter().map(|block| frobenius_norm(block.view()).powi(2)));

        let lambdas = factor.lambdas.to_vec();
        let pseudo = PenaltyPseudologdet::from_components(&self.penalties, &lambdas)
            .map_err(|reason| EstimationError::TrialPointRefused { reason })?;
        if pseudo.rank() != p - self.nullity {
            return Err(EstimationError::TrialPointRefused {
                reason: format!(
                    "multi-penalty Gaussian REML penalty pseudo-determinant priced rank {} at this ρ, but the \
                     problem's structural rank is {}",
                    pseudo.rank(),
                    p - self.nullity
                ),
            });
        }
        let (pseudo_gradient, pseudo_hessian) = pseudo
            .rho_derivatives(&self.penalties, &lambdas)
            .map_err(EstimationError::InvalidInput)?;
        let log_pseudo_det = pseudo.value();
        // `inv_evals_sq[i] = σ_i⁻²` over `S_λ`'s positive spectrum: `‖A_S⁺‖²_F = tr(S_λ⁺) = Σ 1/σ_i` and
        // `‖A_S‖₂ = √σ_max` for the stacked root `A_S` the owner factors.
        let mut pseudo_inverse_trace = 0.0;
        let mut sigma_max = 0.0_f64;
        let mut log_pseudo_magnitude = 0.0;
        for &inverse_square in pseudo.inv_evals_sq.iter() {
            pseudo_inverse_trace += inverse_square.sqrt();
            sigma_max = sigma_max.max(inverse_square.sqrt().recip());
            log_pseudo_magnitude += 0.5 * inverse_square.ln().abs();
        }
        let stacked_root_rows = self.roots.iter().map(Array2::nrows).sum::<usize>().max(p);
        let pseudo_penalty_rounding: f64 = self
            .pseudo_penalty_rounding
            .iter()
            .zip(factor.lambdas.iter())
            .map(|(band, lambda)| lambda * band)
            .sum();
        let log_pseudo_det_roundoff = 2.0
            * pseudo_inverse_trace.sqrt()
            * (p as f64).sqrt()
            * factor_singular_band(stacked_root_rows, p, sigma_max.sqrt())
            + pseudo_inverse_trace * pseudo_penalty_rounding
            + accumulation_growth(pseudo.rank()) * log_pseudo_magnitude;

        let nu = m * (self.observations - self.nullity) as f64;
        let dispersion = 0.5 * nu * (1.0 + (2.0 * PI * residual / nu).ln());
        let determinant = 0.5 * m * (log_det_normal - log_pseudo_det);
        let reml_score = dispersion + determinant;
        let reml_score_roundoff = 0.5 * nu * residual_roundoff / residual
            + 0.5 * m * (log_det_normal_roundoff + log_pseudo_det_roundoff)
            + accumulation_growth(6)
                * (dispersion.abs() + 0.5 * m * (log_det_normal.abs() + log_pseudo_det.abs()));

        let mut reml_gradient = Array1::<f64>::zeros(penalty_count);
        let mut reml_hessian = Array2::<f64>::zeros((penalty_count, penalty_count));
        for k in 0..penalty_count {
            reml_gradient[k] = 0.5
                * (nu / residual * residual_gradient[k] + m * penalty_trace[k]
                    - m * pseudo_gradient[k]);
            for j in 0..=k {
                let diagonal = if j == k { 1.0 } else { 0.0 };
                let mut coupling = 0.0;
                for (left, right) in adjoint[k].iter().zip(adjoint[j].iter()) {
                    coupling += left * right;
                }
                let trace_pair = frobenius_norm(fast_ab(&shrink[k], &shrink[j].t()).view()).powi(2);
                let residual_hessian = diagonal * residual_gradient[k] - 2.0 * coupling;
                let value = 0.5
                    * (nu / residual * residual_hessian
                        - nu / (residual * residual) * residual_gradient[k] * residual_gradient[j]
                        + m * (diagonal * penalty_trace[k] - trace_pair)
                        - m * pseudo_hessian[[k, j]]);
                reml_hessian[[k, j]] = value;
                reml_hessian[[j, k]] = value;
            }
        }

        let mut normal_residual = fast_ab(
            &self.design_upper.t(),
            &(fast_ab(&self.design_upper, &fitted) - &self.compressed_head),
        );
        for (root, moved) in factor.scaled_roots.iter().zip(&moved) {
            normal_residual += &fast_ab(&root.t(), moved);
        }
        let excess = frobenius_norm(fast_ab(&inverse.t(), &normal_residual).view()).powi(2) / residual;
        let coefficient_excess = if excess < 1.0 {
            -0.5 * nu * (-excess).ln_1p()
        } else {
            f64::INFINITY
        };

        let trace_total: f64 = penalty_trace.sum();
        let edf = p as f64 - trace_total;
        let squared_entries: usize = shrink.iter().map(Array2::len).sum();
        let edf_roundoff = inverse_trace
            * (factor.penalty_rounding + 2.0 * rotation * factor.frobenius * factor.frobenius)
            + accumulation_growth(squared_entries + p + 1) * trace_total;

        if !(reml_score.is_finite()
            && reml_score_roundoff.is_finite()
            && reml_gradient.iter().all(|value| value.is_finite())
            && reml_hessian.iter().all(|value| value.is_finite()))
        {
            return Err(EstimationError::TrialPointRefused {
                reason: "multi-penalty Gaussian REML evaluation produced a non-finite value"
                    .to_string(),
            });
        }
        Ok(GaussianRemlMultiPenaltyEvaluation {
            rho: rho.to_owned(),
            lambdas: factor.lambdas,
            reml_score,
            reml_score_roundoff,
            reml_gradient,
            reml_hessian,
            coefficient_excess,
            residual_quadratic: residual,
            residual_quadratic_roundoff: residual_roundoff,
            dispersion_dof: nu,
            sigma2: residual / nu,
            log_det_penalized_normal: log_det_normal,
            log_pseudo_det_penalty: log_pseudo_det,
            penalty_trace,
            edf,
            edf_roundoff,
        })
    }

    /// How far numerical error may have moved the criterion at `at` (#4640): its distance from the value that the
    /// factorization of the standard fits gives ([`PenalizedRoot`]), and the error of that value.
    ///
    /// `at.reml_score_roundoff` adds up the largest rounding of every step. A strength on its way to infinity
    /// multiplies it, while the value stands still. The error here follows each row at its own length. The roots of
    /// the penalties are taken as found in both.
    pub fn criterion_error(
        &self,
        at: &GaussianRemlMultiPenaltyEvaluation,
    ) -> Result<f64, EstimationError> {
        let p = self.coefficients;
        let lambdas = at.lambdas.to_vec();
        let canonical: Vec<CanonicalPenalty> = self
            .roots
            .iter()
            .map(|root| CanonicalPenalty::from_dense_root(root.clone(), p))
            .collect();
        let components =
            PenaltyComponents { canonical: &canonical, projected: None, lambdas: &lambdas };
        let columns = self.compressed_head.ncols();
        let (mut residual, mut residual_error) = (0.0, 0.0);
        let mut normal = None;
        for response in self.compressed_head.columns() {
            let rows = RowTriangle::of_triangle(
                self.design_upper.clone(),
                response.to_owned(),
                self.unpenalized_residual / columns as f64,
                self.observations,
            );
            let (root, fit) = PenalizedRoot::new(&rows, &components)?;
            residual += fit.weighted_rss + fit.penalty;
            residual_error += root.deviance_rounding();
            normal = Some((root.logdet(), root.logdet_forward_error()));
        }
        let Some((log_det_normal, Some(log_det_error))) = normal else {
            return Err(EstimationError::InvalidInput(
                "the factorization of the penalized normal matrix states no error".to_string(),
            ));
        };
        let pseudo = PenaltyPseudologdet::from_components(&self.penalties, &lambdas)
            .map_err(EstimationError::InvalidInput)?;
        let (m, nu) = (self.responses as f64, at.dispersion_dof);
        let dispersion = 0.5 * nu * (1.0 + (2.0 * PI * residual / nu).ln());
        let determinants = [0.5 * m * log_det_normal, -0.5 * m * pseudo.value()];
        let value = dispersion + determinants.iter().sum::<f64>();
        let size = dispersion.abs() + determinants.iter().map(|part| part.abs()).sum::<f64>();
        Ok((value - at.reml_score).abs()
            + 0.5 * nu * residual_error / residual
            + 0.5 * m * (log_det_error + pseudo.value_error)
            + accumulation_growth(6) * size
            + at.coefficient_excess)
    }

    /// `rank(S_k)`.
    pub fn penalty_rank(&self, penalty: usize) -> usize {
        self.roots[penalty].nrows()
    }

    /// Per-column coefficients `B̂` (`p × m`) at `ρ`, with a first-order bound on `‖δB̂‖_F` from the least-squares
    /// perturbation `δB = A⁺(ΔY − ΔA·B̂) + K⁻¹ΔAᵀr − K⁻¹ΔS_λB̂`.
    pub fn coefficients(
        &self,
        rho: ArrayView1<'_, f64>,
    ) -> Result<(Array2<f64>, f64), EstimationError> {
        let factor = self.stacked_root_factor(rho)?;
        let projection = self.project(&factor, self.rotated_head.view());
        let penalized_residual = projection.tail_energy;
        let coefficients = Self::solve_upper(&factor, projection.head);
        let p = self.coefficients;
        let inverse = Self::solve_upper(&factor, faer::Mat::<f64>::identity(p, p));
        let inverse_frobenius = frobenius_norm(inverse.view());
        let coefficient_frobenius = frobenius_norm(coefficients.view());
        let rotation = self.design_rotation_growth + factor.rotation_growth;
        let roundoff = inverse_frobenius
            * rotation
            * (self.response_frobenius + factor.frobenius * coefficient_frobenius)
            + inverse_frobenius
                * inverse_frobenius
                * (rotation * factor.frobenius * penalized_residual.sqrt()
                    + factor.penalty_rounding * coefficient_frobenius);
        Ok((coefficients, roundoff))
    }

    /// Minimize `V(ρ)` through the outer optimizer's analytic-Hessian route on the derived domain. Only a converged,
    /// certified optimum returns a fit; `initial_rho` is a warm start.
    pub fn fit(
        &self,
        initial_rho: Option<ArrayView1<'_, f64>>,
    ) -> Result<GaussianRemlMultiPenaltyFit, EstimationError> {
        let penalty_count = self.penalties.len();
        if let Some(rho) = initial_rho {
            if rho.len() != penalty_count || rho.iter().any(|value| !value.is_finite()) {
                crate::bail_invalid_estim!(
                    "multi-penalty Gaussian REML initial ρ must hold {penalty_count} finite values; got {rho:?}"
                );
            }
        }
        // The criterion sums `m` response columns that share `λ` and one
        // dispersion (`ν = m·(n − nullity)`), so the information about `ρ` is
        // carried by `m·n` observations, not `n`: that count is the `n_eff` the
        // outer certificate's resolution `τ_stat = 1/(2·n_eff)` is over (#3192).
        // It is also the number of squared residuals `V` accumulates.
        let (observations, coefficients) = (self.responses * self.observations, self.coefficients);
        let (lower, upper) = (self.rho_lower.clone(), self.rho_upper.clone());
        // One start: the caller's ρ, else each penalty's commensurate-curvature
        // start (`XᵀX = RᵀR` over the penalty's support against `tr S_k`),
        // clamped into the ρ domain. The certified outer search refines it.
        let start_rho = match initial_rho {
            Some(rho) => rho.to_owned(),
            None => {
                let gram_diag = self.design_upper.map_axis(ndarray::Axis(0), |column| {
                    column.iter().map(|value| value * value).sum::<f64>()
                });
                Array1::from_iter(self.penalties.iter().map(|penalty| {
                    let diagonal = penalty.diag();
                    crate::seeding::commensurate_curvature_rho(
                        gram_diag.view(),
                        (0..diagonal.len()).filter(|&c| diagonal[c] > 0.0),
                        diagonal.sum(),
                    )
                    .unwrap_or(0.0)
                }))
            }
        };
        let start_rho = Array1::from_iter(
            start_rho
                .iter()
                .zip(lower.iter().zip(upper.iter()))
                .map(|(value, (lo, hi))| value.max(*lo).min(*hi)),
        );
        if penalty_count == 0 {
            let (coefficients, coefficients_roundoff) = self.coefficients(start_rho.view())?;
            let evaluation = self.evaluate(start_rho.view())?;
            return Ok(GaussianRemlMultiPenaltyFit {
                criterion_error: self.criterion_error(&evaluation)?,
                evaluation,
                coefficients,
                coefficients_roundoff,
                rho_lower: lower,
                rho_upper: upper,
                iterations: 0,
                certificate: None,
                rho_placement: Vec::new(),
            });
        }
        let problem = OuterProblem::new(penalty_count)
            .with_gradient(Derivative::Analytic)
            .with_hessian(Derivative::Analytic)
            .with_prefer_gradient_only(false)
            .with_bounds(lower.clone(), upper.clone())
            .with_fallback_policy(FallbackPolicy::Disabled)
            .with_problem_size(observations, coefficients)
            .with_initial_rho(start_rho);
        let mut objective = problem.objective(self.clone(), multi_penalty_outer_eval);
        let optimum = problem.run(&mut objective, "multi-penalty Gaussian REML")?;
        let evaluation = objective.state.evaluate(optimum.rho.view())?;
        let (coefficients, coefficients_roundoff) =
            objective.state.coefficients(optimum.rho.view())?;
        let rho_placement = match optimum.criterion_certificate.as_ref() {
            None => vec![GaussianRemlMultiPenaltyRhoPlacement::Unaudited; penalty_count],
            Some(certificate) => {
                let mut placement =
                    vec![GaussianRemlMultiPenaltyRhoPlacement::Interior; penalty_count];
                for &index in certificate
                    .lambdas_railed
                    .iter()
                    .filter(|&&index| index < penalty_count)
                {
                    let rho = optimum.rho[index];
                    placement[index] = if rho - lower[index] <= upper[index] - rho {
                        GaussianRemlMultiPenaltyRhoPlacement::LowerBound
                    } else {
                        GaussianRemlMultiPenaltyRhoPlacement::UpperBound
                    };
                }
                placement
            }
        };
        Ok(GaussianRemlMultiPenaltyFit {
            criterion_error: self.criterion_error(&evaluation)?,
            evaluation,
            coefficients,
            coefficients_roundoff,
            rho_lower: lower,
            rho_upper: upper,
            iterations: optimum.iterations,
            certificate: optimum.criterion_certificate,
            rho_placement,
        })
    }
}

/// An evaluation for the outer search, which compares two values at the error that they carry.
///
/// That is what the coefficients leave above the minimum. [`GaussianRemlMultiPenaltyEvaluation::reml_score_roundoff`]
/// is no error to search by: it grows with a strength on its way to infinity, and the search would stop where it starts.
fn published_evaluation(
    state: &GaussianRemlMultiPenaltyProblem,
    rho: &Array1<f64>,
) -> Result<GaussianRemlMultiPenaltyEvaluation, EstimationError> {
    let evaluation = state.evaluate(rho.view())?;
    record_certificate_inner_residual(InnerResidualCharge {
        energy: evaluation.coefficient_excess,
        source: InnerResidualSource::NormalEquations,
    });
    Ok(evaluation)
}

fn multi_penalty_outer_eval(
    state: &mut GaussianRemlMultiPenaltyProblem,
    rho: &Array1<f64>,
    _: OuterEvalOrder,
) -> Result<OuterEval, EstimationError> {
    let evaluation = published_evaluation(state, rho)?;
    Ok(OuterEval {
        cost: evaluation.reml_score,
        gradient: evaluation.reml_gradient,
        hessian: Some(evaluation.reml_hessian),
        inner_beta_hint: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gaussian_reml::gaussian_reml_multi_closed_form;
    use gam_linalg::faer_ndarray::fast_atb;
    use gam_linalg::utils::certified_spd_inverse;
    use ndarray::{Axis, array};
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use rand_distr::{Distribution, StandardNormal};

    type Problem = GaussianRemlMultiPenaltyProblem;

    /// `cos(π j x_i)` at `x_i = (i + ½)/n`: a smooth, well-conditioned basis.
    fn cosine_design(n: usize, p: usize) -> Array2<f64> {
        Array2::from_shape_fn((n, p), |(row, col)| {
            (PI * col as f64 * (row as f64 + 0.5) / n as f64).cos()
        })
    }

    /// `diag(j⁴)` for `j ≥ unpenalized`, zero on the first `unpenalized` modes.
    fn curvature_penalty(p: usize, unpenalized: usize) -> Array2<f64> {
        Array2::from_diag(&Array1::from_shape_fn(p, |row| {
            if row < unpenalized { 0.0 } else { (row as f64).powi(4) }
        }))
    }

    /// A penalty on the curvature and one on everything.
    fn two_penalties(p: usize) -> [Array2<f64>; 2] {
        [curvature_penalty(p, 2), Array2::eye(p)]
    }

    fn normal_matrix(rows: usize, cols: usize, rng: &mut StdRng) -> Array2<f64> {
        Array2::from_shape_simple_fn((rows, cols), || StandardNormal.sample(&mut *rng))
    }

    /// A smooth curve for each column, with noise of that size around it.
    fn responses(n: usize, noise: &[f64], rng: &mut StdRng) -> Array2<f64> {
        Array2::from_shape_fn((n, noise.len()), |(row, col)| {
            let x = (row as f64 + 0.5) / n as f64;
            let draw: f64 = StandardNormal.sample(&mut *rng);
            (2.0 * PI * x + col as f64).sin() + 0.5 * (PI * x).cos() + noise[col] * draw
        })
    }

    /// How far a certified `ρ̂` can lie from the minimum: the Newton step, and the distance within which the rounding
    /// of the criterion hides every difference.
    fn radius(at: &GaussianRemlMultiPenaltyEvaluation) -> f64 {
        let (curvatures, _) = at.reml_hessian.eigh(Side::Lower).expect("a spectrum");
        assert!(curvatures[0] > 0.0, "no minimum: {curvatures}");
        at.reml_gradient.dot(&at.reml_gradient).sqrt() / curvatures[0]
            + (2.0 * at.reml_score_roundoff / curvatures[0]).sqrt()
    }

    #[test]
    fn one_column_and_one_penalty_give_the_closed_form() {
        let (n, p) = (120, 8);
        let x = cosine_design(n, p);
        let y = responses(n, &[0.3], &mut StdRng::seed_from_u64(29_460_001));
        let penalty = curvature_penalty(p, 2);
        let closed = gaussian_reml_multi_closed_form(x.view(), y.view(), penalty.view(), None, None)
            .expect("the closed form");
        let problem = Problem::new(x.view(), y.view(), &[penalty], 2).expect("a problem");
        let there = problem.evaluate(array![closed.rho].view()).expect("its optimum");
        let band = there.reml_score_roundoff + closed.reml_score_roundoff.expect("its rounding");
        assert!((there.reml_score - closed.reml_score).abs() <= band);
        assert!((there.edf - closed.edf).abs() < 1.0e-9);
        let (coefficients, _) = problem.coefficients(there.rho.view()).expect("coefficients");
        let apart = &coefficients - &closed.coefficients;
        assert!(frobenius_norm(apart.view()) < 1.0e-9);

        let fit = problem.fit(None).expect("a fit").evaluation;
        let apart = (fit.rho[0] - closed.rho).abs();
        let curvature = there.reml_hessian[[0, 0]];
        let hidden = there.reml_gradient[0].abs() / curvature + (2.0 * band / curvature).sqrt();
        assert!(apart <= radius(&fit) + hidden, "{} and {}", fit.rho, closed.rho);
    }

    /// At shared strengths each column is its own problem: the coefficients and determinants are the same, residuals
    /// and degrees of freedom add up, and at the shared variance the restricted likelihoods do. With a variance for
    /// each column it would be another criterion.
    #[test]
    fn columns_add_up_at_shared_strengths() {
        let (n, p) = (90, 7);
        let x = cosine_design(n, p);
        let y = responses(n, &[0.2, 0.5, 1.1], &mut StdRng::seed_from_u64(29_460_002));
        let joint = Problem::new(x.view(), y.view(), &two_penalties(p), 0).expect("a problem");
        let shared = joint.fit(None).expect("a fit").evaluation;
        let rho = shared.rho.view();
        let (coefficients, rounding) = joint.coefficients(rho).expect("coefficients");
        let (mut residual, mut dof, mut restricted, mut separate) = (0.0, 0.0, 0.0, 0.0);
        for (col, y) in y.axis_chunks_iter(Axis(1), 1).enumerate() {
            let column = Problem::new(x.view(), y, &two_penalties(p), 0).expect("one column");
            let alone = column.evaluate(rho).expect("the same strengths");
            let (own, own_rounding) = column.coefficients(rho).expect("its coefficients");
            let apart = &own - &coefficients.column(col).insert_axis(Axis(1));
            assert!(frobenius_norm(apart.view()) <= rounding + own_rounding, "column {col}");
            let (normal, penalty) =
                (alone.log_det_penalized_normal, alone.log_pseudo_det_penalty);
            assert!((normal - shared.log_det_penalized_normal).abs() < 1.0e-9);
            assert!((penalty - shared.log_pseudo_det_penalty).abs() < 1.0e-9);
            residual += alone.residual_quadratic;
            dof += alone.dispersion_dof;
            separate += alone.reml_score;
            restricted += 0.5
                * (alone.residual_quadratic / shared.sigma2
                    + alone.dispersion_dof * (2.0 * PI * shared.sigma2).ln()
                    + normal
                    - penalty);
        }
        assert_eq!(shared.dispersion_dof, dof);
        assert!((shared.residual_quadratic - residual).abs() < 1.0e-9);
        assert!((shared.reml_score - restricted).abs() < 1.0e-9);
        assert!((shared.reml_score - separate).abs() > 1.0);
    }

    /// Turned outputs have the same fit, and outputs in other units the same with `ν·ln c` on the criterion. The second
    /// ones have no noise: the basis nearly represents them, and the residual is small and still resolved.
    #[test]
    fn turned_or_rescaled_outputs_have_the_same_fit() {
        let mut rng = StdRng::seed_from_u64(29_460_003);
        let noise = Array1::from_shape_fn(10, |col| 0.3 + 0.1 * col as f64).to_vec();
        let noisy = responses(80, &noise, &mut rng);
        let draws = HouseholderQr::new(FaerArrayView::new(&normal_matrix(10, 10, &mut rng)).as_ref());
        let mut turn = faer::Mat::<f64>::identity(10, 10);
        draws.apply_transpose_on_the_left(turn.as_mut());
        let smooth = Array2::from_shape_fn((400, 2), |(row, col)| {
            let x = (row as f64 + 0.5) / 400.0;
            if col == 0 { x.powf(2.5) } else { (1.5 * x).exp() }
        });
        for (y, p, map, log_units) in [
            (noisy, 6, faer_to_array(turn.as_ref()), 0.0),
            (smooth, 8, Array2::<f64>::eye(2) * 1.0e3, 1.0e3_f64.ln()),
        ] {
            let x = cosine_design(y.nrows(), p);
            let problems = [&y, &fast_ab(&y, &map)].map(|y| {
                Problem::new(x.view(), y.view(), &two_penalties(p), 0).expect("a problem")
            });
            let fits = problems.each_ref().map(|problem| problem.fit(None).expect("a fit"));
            for fit in &fits {
                assert!(fit.certificate.is_some());
                let at = &fit.evaluation;
                assert!(at.residual_quadratic > at.residual_quadratic_roundoff);
            }
            let [at, moved] = [&fits[0].evaluation, &fits[1].evaluation];
            for (a, b) in at.rho.iter().zip(&moved.rho) {
                assert!((a - b).abs() <= radius(at) + radius(moved), "{} and {}", at.rho, moved.rho);
            }

            let there = problems[1].evaluate(at.rho.view()).expect("the same strengths");
            let band = at.reml_score_roundoff + there.reml_score_roundoff + 1.0e-9;
            assert!(band < 1.0e-3, "{band:e}");
            let shift = at.dispersion_dof * log_units;
            assert!((there.reml_score - at.reml_score - shift).abs() <= band);
            assert!((there.edf - at.edf).abs() <= at.edf_roundoff + there.edf_roundoff);
            let (coefficients, rounding) =
                problems[1].coefficients(at.rho.view()).expect("coefficients");
            let apart = &coefficients - &fast_ab(&fits[0].coefficients, &map);
            let band = rounding + fits[0].coefficients_roundoff * frobenius_norm(map.view());
            assert!(frobenius_norm(apart.view()) <= band + 1.0e-9);
        }
    }

    /// Coefficients drawn from the prior of planted strengths, at a variance of one: the curvature of the criterion at
    /// its minimum gives the standard errors of both strengths and of their ratio. Data planted at a fiftieth of the
    /// second strength reject the first one.
    #[test]
    fn planted_strengths_are_recovered_within_their_standard_errors() {
        // Three statements about each data set at a joint false alarm of one in a thousand.
        const Z: f64 = 3.6;
        let (n, p, m) = (200, 10, 40);
        let x = cosine_design(n, p);
        let penalties = two_penalties(p);
        let first = [-2.0_f64, 1.0];
        let second = [-2.0, 1.0 - 50.0_f64.ln()];
        for (planted, seed) in [(first, 29_460_004), (second, 29_460_005)] {
            let mut rng = StdRng::seed_from_u64(seed);
            let precision = &penalties[0] * planted[0].exp() + &penalties[1] * planted[1].exp();
            let beta = Array2::from_shape_fn((p, m), |(row, _)| {
                let draw: f64 = StandardNormal.sample(&mut rng);
                draw / precision[[row, row]].sqrt()
            });
            let y = fast_ab(&x, &beta) + normal_matrix(n, m, &mut rng);
            let fit = Problem::new(x.view(), y.view(), &penalties, 0)
                .and_then(|problem| problem.fit(None))
                .expect("a fit")
                .evaluation;
            let information = &fit.reml_hessian;
            let covariance =
                certified_spd_inverse(information, SymmetricAssembly::Mirrored, "information")
                    .expect("a minimum");
            let error = |along: [f64; 2]| {
                let along = Array1::from(along.to_vec());
                along.dot(&covariance.dot(&along)).sqrt()
            };
            let off = [fit.rho[0] - planted[0], fit.rho[1] - planted[1]];
            assert!(off[0].abs() <= Z * error([1.0, 0.0]), "{} for {planted:?}", fit.rho);
            assert!(off[1].abs() <= Z * error([0.0, 1.0]), "{} for {planted:?}", fit.rho);
            assert!((off[0] - off[1]).abs() <= Z * error([1.0, -1.0]), "{}", fit.rho);
            let rejected = (fit.rho[1] - first[1]).abs() > Z * error([0.0, 1.0]);
            assert_eq!(rejected, planted == second);
        }
    }

    /// A response without any penalized component: its part in the column space lies in the null space of the penalty,
    /// and the rest is orthogonal to every column. The criterion falls at every `ρ`, so its minimum over the domain is
    /// the upper edge. A cold start is certified inside, on the flat end of the descent, where the slope is within its
    /// band.
    #[test]
    fn a_cold_start_is_certified_on_the_flat_end_of_a_falling_criterion() {
        let (n, p, m) = (120, 8, 2);
        let x = cosine_design(n, p);
        let draws = normal_matrix(n, m, &mut StdRng::seed_from_u64(29_460_007)) * 0.1;
        let inverse = certified_spd_inverse(&fast_ata(&x), SymmetricAssembly::Mirrored, "design")
            .expect("cosines of full rank");
        let explained = fast_ab(&x, &fast_ab(&inverse, &fast_atb(&x, &draws)));
        let line = Array2::from_shape_fn((p, m), |(row, col)| {
            if row < 2 { 1.0 + row as f64 + col as f64 } else { 0.0 }
        });
        let y = fast_ab(&x, &line) + &(&draws - &explained);
        let fit = Problem::new(x.view(), y.view(), &[curvature_penalty(p, 2)], 2)
            .and_then(|problem| problem.fit(None))
            .expect("a fit");
        let certificate = fit.certificate.as_ref().expect("a certificate");
        assert!(certificate.is_stationary(), "{certificate:?}");
        assert!(fit.evaluation.reml_gradient[0] < 0.0);
        assert_eq!(fit.rho_placement, vec![GaussianRemlMultiPenaltyRhoPlacement::Interior]);
        assert!(fit.evaluation.rho[0] < fit.rho_upper[0]);
    }

    /// The value, its slope and its curvature in `ρ` belong together, and the value is known more finely than the
    /// `1/(2n)` that the outer search falls back to without an error of its own (#3455).
    #[test]
    fn the_derivatives_in_rho_match_central_differences() {
        let (n, p) = (60, 7);
        let x = cosine_design(n, p);
        let y = responses(n, &[0.3, 0.2, 0.4], &mut StdRng::seed_from_u64(29_460_021));
        let penalties = [curvature_penalty(p, 3), Array2::<f64>::eye(p)];
        let problem = Problem::new(x.view(), y.view(), &penalties, 0).expect("a problem");
        let step = 1.0e-5;
        for rho in [array![-0.2, 0.35], array![2.0, -3.0], array![-4.0, 4.0]] {
            let exact = problem.evaluate(rho.view()).expect("an evaluation");
            assert!(exact.coefficient_excess >= 0.0);
            assert!(exact.coefficient_excess < 0.5 / (3 * n) as f64);
            for j in 0..2 {
                let ends = [-step, step].map(|by| {
                    let mut moved = rho.clone();
                    moved[j] += by;
                    problem.evaluate(moved.view()).expect("an evaluation beside it")
                });
                let slope = (ends[1].reml_score - ends[0].reml_score) / (2.0 * step);
                assert!((exact.reml_gradient[j] - slope).abs() < 1.0e-6, "slope {j} at {rho}");
                for k in 0..2 {
                    let bend = (ends[1].reml_gradient[k] - ends[0].reml_gradient[k]) / (2.0 * step);
                    let error = (exact.reml_hessian[[k, j]] - bend).abs();
                    assert!(error < 1.0e-6, "curvature {k}, {j} at {rho}: {error:.1e}");
                }
            }
        }
    }

    /// The rows in another order are the same problem in other arithmetic. The stated error covers how far apart the
    /// values are, which is more than the last digit, and it stays far below what the rows resolve, also where a
    /// response that is a line makes the strength of its bend large (#4640).
    #[test]
    fn a_fit_states_the_rounding_of_its_criterion() {
        for (n, line) in [(120, false), (120, true), (5000, false), (5000, true)] {
            let p = 20;
            let x = cosine_design(n, p);
            let mut rng = StdRng::seed_from_u64(29_460_024);
            let y = if line {
                x.slice(ndarray::s![.., ..2]).dot(&array![[1.0, 0.5], [2.0, -1.0]])
                    + normal_matrix(n, 2, &mut rng) * 0.05
            } else {
                responses(n, &[0.05, 0.05], &mut rng)
            };
            let penalties = [curvature_penalty(p, 2)];
            let problem = Problem::new(x.view(), y.view(), &penalties, 2).expect("a problem");
            let fit = problem.fit(None).expect("a fit");
            let (value, stated) = (fit.evaluation.reml_score, fit.criterion_error);
            let resolved = 0.5 / (2 * n) as f64;
            assert!(stated < 0.01 * resolved, "n = {n}, line {line}: {stated:e} is stated");
            let mut apart = 0.0_f64;
            for stride in [7, 11, 13, 17] {
                let order: Vec<usize> = (0..n).map(|row| row * stride % n).collect();
                let (x, y) = (x.select(Axis(0), &order), y.select(Axis(0), &order));
                let moved = Problem::new(x.view(), y.view(), &penalties, 2)
                    .and_then(|problem| problem.evaluate(fit.evaluation.rho.view()))
                    .expect("the same strengths");
                apart = apart.max((moved.reml_score - value).abs());
            }
            assert!(apart > UNIT_ROUNDOFF * value.abs(), "the orders agree to {apart:e} at {value}");
            assert!(apart <= stated, "n = {n}, line {line}: {apart:e} apart, {stated:e} is stated");
        }
    }

    /// Without a penalty the criterion is `½[ν(1 + log 2πq/ν) + m·log|XᵀX|]` at the residual sum of squares `q`.
    #[test]
    fn without_a_penalty_the_fit_is_least_squares() {
        let (n, p) = (40, 4);
        let x = cosine_design(n, p);
        let y = responses(n, &[0.3, 0.2], &mut StdRng::seed_from_u64(29_460_022));
        let fit = Problem::new(x.view(), y.view(), &[], p)
            .and_then(|problem| problem.fit(None))
            .expect("least squares");
        let residual = &y - &x.dot(&fit.coefficients);
        let slope = x.t().dot(&residual);
        assert!(frobenius_norm(slope.view()) < 1.0e-10);
        let (nu, q) = ((2 * (n - p)) as f64, frobenius_norm(residual.view()).powi(2));
        assert!((fit.evaluation.sigma2 - q / nu).abs() < 1.0e-12);
        assert!((fit.evaluation.edf - p as f64).abs() < 1.0e-12);
        // The cosines are orthogonal, with squares that add up to `n`, `n/2`, `n/2`, `n/2`.
        let log_det = 4.0 * (n as f64).ln() - 3.0 * 2.0_f64.ln();
        let score = 0.5 * (nu * (1.0 + (2.0 * PI * q / nu).ln()) + 2.0 * log_det);
        assert!((fit.evaluation.reml_score - score).abs() < 1.0e-9);
    }

    #[test]
    fn a_root_of_the_rows_gives_the_problem_of_the_rows() {
        let (n, p) = (90, 6);
        let x = cosine_design(n, p);
        let y = responses(n, &[0.3, 0.2], &mut StdRng::seed_from_u64(29_460_023));
        let penalties = [curvature_penalty(p, 2)];
        let rows = ndarray::concatenate![Axis(1), x, y];
        let root = faer_to_array(HouseholderQr::new(FaerArrayView::new(&rows).as_ref()).r());
        let (root_x, root_y) = root.view().split_at(Axis(1), p);
        let whole = Problem::new(x.view(), y.view(), &penalties, 2).expect("a problem");
        let reduced = Problem::from_root(root_x, root_y, n, &penalties).expect("the same problem");
        let [a, b] = [whole, reduced]
            .map(|problem| problem.evaluate(array![0.4].view()).expect("an evaluation"));
        assert_eq!(a.dispersion_dof, b.dispersion_dof);
        assert!((a.reml_score - b.reml_score).abs() <= a.reml_score_roundoff + b.reml_score_roundoff);
        assert!((a.edf - b.edf).abs() <= a.edf_roundoff + b.edf_roundoff);
    }

    /// The null space that the penalties share is the only one that a caller can declare.
    #[test]
    fn a_wrong_null_space_is_refused() {
        let (n, p) = (40, 7);
        let x = cosine_design(n, p);
        let y = responses(n, &[0.3], &mut StdRng::seed_from_u64(29_460_013));
        for (penalties, shared) in [
            (vec![curvature_penalty(p, 3)], 3),
            (vec![curvature_penalty(p, 2), curvature_penalty(p, 1)], 1),
            (two_penalties(p).to_vec(), 0),
        ] {
            for declared in 0..=shared + 1 {
                let problem = Problem::new(x.view(), y.view(), &penalties, declared);
                let refusal = problem.err().map(|error| error.to_string());
                let named = format!("declared null space of dimension {declared}");
                assert_eq!(refusal.is_none(), declared == shared, "{refusal:?}");
                assert!(refusal.is_none_or(|refusal| refusal.contains(&named)));
            }
        }
    }
}
