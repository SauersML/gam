//! `log|C + EᵀE|`, its traces and its solves without the sum `C + EᵀE`.
//!
//! The rows of `E` are the penalties' roots times the square roots of their strengths, and `C` is
//! all other curvature. The sum rounds at `ε·λ‖S‖`, in the directions too that the penalty leaves
//! free. At `λ = e³¹` that is 3e-3, and where the data are weak it moves `log|H|` by more than the
//! outer search resolves. So the penalties are first turned to a basis that grades their rows
//! ([`gam_linalg::faer_ndarray::graded_basis`]). There a strong penalty is large, and rounds, only
//! along its own directions.

use super::*;
use gam_linalg::faer_ndarray::{
    FaerCholesky, FaerCholeskyFactor, FaerSvd, fast_ab, fast_abt, fast_ata, fast_atb, graded_basis,
};
use gam_linalg::matrix::symmetrize;
use gam_linalg::roundoff::{accumulation_band, accumulation_growth, basis_orthonormality_defect};
use ndarray::Axis;

/// The curvature `C + EᵀE` as its two parts.
#[derive(Clone, Debug)]
pub struct PenalizedCurvature {
    /// `C`, symmetric.
    curvature: Array2<f64>,
    /// `E`, a row `√λ·r` for each row `r` of each penalty's root.
    root: Array2<f64>,
}

impl PenalizedCurvature {
    pub fn new(curvature: Array2<f64>, root: Array2<f64>) -> Self {
        assert_eq!(curvature.nrows(), curvature.ncols(), "a curvature is square");
        assert_eq!(root.ncols(), curvature.ncols(), "penalty roots against the curvature");
        Self { curvature: symmetrize(&curvature), root }
    }

    /// These parts with `scale·added` in `C`.
    pub fn with_added(&self, scale: f64, added: &Array2<f64>) -> Self {
        let mut curvature = self.curvature.clone();
        curvature.scaled_add(scale, added);
        Self::new(curvature, self.root.clone())
    }

    /// `Zᵀ(C + EᵀE)Z` for an orthonormal `Z`, as its parts.
    pub fn on_tangent(&self, tangent: &Array2<f64>) -> Self {
        Self::new(
            fast_atb(tangent, &fast_ab(&self.curvature, tangent)),
            fast_ab(&self.root, tangent),
        )
    }

    pub fn sum(&self) -> Array2<f64> {
        symmetrize(&(&self.curvature + &fast_ata(&self.root)))
    }

    /// `log|C + EᵀE|` and the kernel `(C + EᵀE)⁻¹` that differentiates it, from the factor of the
    /// parts. `None` where the factor does not prove the sum positive definite.
    ///
    /// The kernel's eigenpairs are the left singular vectors of `D⁻¹QL⁻ᵀ` and its squared singular
    /// values. Those of the sum would carry its rounding.
    pub fn resolved_kernel(&self) -> Option<(f64, PenaltySubspaceTrace)> {
        let factor = PenalizedCholeskyOperator::new(Arc::new(self.clone())).ok()?;
        factor.softest_floor()?;
        let (directions, singular, _) = factor.inverse_root.factor.svd(true, false).ok()?;
        let kernel = PenaltySubspaceTrace {
            u_s: directions?,
            h_proj_inverse: Array2::from_diag(&singular.mapv(|value| value * value)),
            dropped_basis: Array2::zeros((factor.dim(), 0)),
            dropped_eigenvalues: Array1::zeros(0),
            logdet_correction: 0.0,
        };
        Some((factor.logdet, kernel))
    }
}

/// The Cholesky factor of `K = Qᵀ·D⁻¹(C + EᵀE)D⁻¹·Q`, positive definite.
///
/// `D` holds a power of two near the root of each coefficient's curvature in `C`, so neither the
/// factor nor its stated error depends on the units of a coefficient.
pub(crate) struct PenalizedCholeskyOperator {
    parts: Arc<PenalizedCurvature>,
    units: Array1<f64>,
    /// `Qᵀ`.
    turn: Array2<f64>,
    chol: FaerCholeskyFactor,
    logdet: f64,
    logdet_error: f64,
    /// A bound on the relative error of every eigenvalue of `C + EᵀE`.
    relative_error: f64,
    /// `D⁻¹·Q·L⁻ᵀ` with `K = LLᵀ`.
    inverse_root: InverseRoot,
}

impl PenalizedCholeskyOperator {
    /// The factor, or why there is none: `C + EᵀE` is then not positive definite.
    ///
    /// The stated error is that of `log|K|` for the computed `Q`, whatever its rounding. To first
    /// order a change `ΔK` moves it by `tr(K⁻¹ΔK)`, and there are four:
    ///
    /// - the Cholesky factorization and the products it reads, `|ΔK_ij| ≤ γ·s_i·s_j` with
    ///   `s_i² = (QᵀEᵀEQ)_ii + |QᵀCQ|_ii`: at most `p·γ·Σ s_i²(K⁻¹)_ii`,
    /// - the rows of `E`: row `e_j` was turned with an error of length `g_j`, which is measured:
    ///   at most `2·Σ g_j‖K⁻¹Qᵀe_j‖`, small however long `e_j` is,
    /// - the two products of `QᵀCQ`: at most `2√p·γ·‖C‖_F·tr K⁻¹`,
    /// - `log|QᵀQ|`, which is not exactly zero.
    ///
    /// The rounding `C` was formed with is not part of it.
    pub(crate) fn new(parts: Arc<PenalizedCurvature>) -> Result<Self, String> {
        let PenalizedCurvature { curvature, root } = &*parts;
        if !curvature.iter().chain(root).all(|value| value.is_finite()) {
            return Err("a penalized curvature has a non-finite entry".to_string());
        }
        let p = curvature.nrows();
        let units = Array1::from_shape_fn(p, |i| {
            let penalty = root.column(i).dot(&root.column(i));
            let size = curvature[[i, i]].abs().max(f64::EPSILON * penalty);
            if size > 0.0 { 2.0_f64.powi((0.5 * size.log2()).round() as i32) } else { 1.0 }
        });
        let root = root / &units;
        let curvature = &(curvature / &units) / &units.view().insert_axis(Axis(1));

        let (turn, turned_root) = graded_basis(&root);
        let turned_curvature = symmetrize(&fast_abt(&fast_ab(&turn, &curvature), &turn));
        let turned_penalty = fast_abt(&turned_root, &turned_root);
        let size = &turned_penalty.diag() + &turned_curvature.diag().mapv(f64::abs);
        let chol = symmetrize(&(turned_penalty + &turned_curvature))
            .cholesky(faer::Side::Lower)
            .map_err(|error| format!("a penalized curvature has no Cholesky factor: {error}"))?;
        let logs: Vec<f64> =
            chol.diag().iter().chain(&units).map(|value| 2.0 * value.ln()).collect();
        let half_inverse = DenseCholeskyOperator::inverse_transpose_root(&chol.lower_triangular());

        let lengths = |matrix: &Array2<f64>| {
            matrix.map_axis(Axis(0), |column| column.dot(&column).sqrt())
        };
        let inverse_diagonal = half_inverse.map_axis(Axis(1), |row| row.dot(&row));
        let inverse_trace = inverse_diagonal.sum();
        let factored = p as f64
            * accumulation_growth(p + root.nrows() + 2)
            * size.dot(&inverse_diagonal);
        let product = accumulation_growth(p + 3) * (p as f64).sqrt();
        let turned_product = 2.0
            * product
            * gam_linalg::utils::frobenius_norm(&curvature)
            * inverse_trace;
        let row_gaps =
            lengths(&(&turned_root - &fast_abt(&turn, &root))) + lengths(&turned_root) * product;
        let loads = fast_atb(&half_inverse, &turned_root);
        let solved = fast_ab(&half_inverse, &loads);
        let relative_error = factored
            + turned_product
            + 2.0 * inverse_trace.sqrt() * row_gaps.dot(&lengths(&loads));
        let second_order = if relative_error < 1.0 {
            relative_error * relative_error / (1.0 - relative_error)
        } else {
            f64::INFINITY
        };
        let defect = basis_orthonormality_defect(turn.t());
        let logdet_error = factored
            + turned_product
            + 2.0 * row_gaps.dot(&lengths(&solved))
            + second_order
            + (p as f64).sqrt() * defect / (1.0 - defect)
            + accumulation_band(2 * p, logs.iter().map(|value| value.abs()).sum());

        let mut factor = fast_atb(&turn, &half_inverse);
        factor /= &units.view().insert_axis(Axis(1));
        Ok(Self {
            logdet: logs.iter().sum(),
            logdet_error,
            relative_error,
            inverse_root: InverseRoot::new(factor),
            units,
            turn,
            chol,
            parts,
        })
    }

    /// A proved lower bound on the smallest eigenvalue of `C + EᵀE`.
    pub(crate) fn softest_floor(&self) -> Option<f64> {
        let inverse_trace: f64 = self.inverse_root.factor.iter().map(|entry| entry * entry).sum();
        Some((1.0 - self.relative_error) / inverse_trace)
            .filter(|floor| floor.is_finite() && *floor > 0.0)
    }
}

impl HessianFactorization for PenalizedCholeskyOperator {
    fn logdet(&self) -> f64 {
        self.logdet
    }

    fn logdet_forward_error(&self) -> Option<f64> {
        self.logdet_error.is_finite().then_some(self.logdet_error)
    }

    fn with_added(
        &self,
        scale: f64,
        added: &SignedRows,
    ) -> Result<Arc<dyn HessianFactorization>, String> {
        let parts = self.parts.with_added(scale, &added.curvature());
        factor_penalized_curvature(parts, PseudoLogdetMode::PositiveDefinite)
    }

    fn inverted_span(&self) -> Option<InvertedSpan> {
        self.inverse_root.span(self.relative_error)
    }

    fn assemble_h_dense_for_tangent_projection(&self) -> Result<Array2<f64>, String> {
        Ok(self.parts.sum())
    }

    fn trace_hinv_product(&self, a: &Array2<f64>) -> f64 {
        self.inverse_root.trace(a)
    }

    fn inverse_root(&self) -> Option<&InverseRoot> {
        Some(&self.inverse_root)
    }

    fn solve(&self, rhs: &Array1<f64>) -> Array1<f64> {
        let turned = self.turn.dot(&(rhs / &self.units));
        self.turn.t().dot(&self.chol.solvevec(&turned)) / &self.units
    }

    fn solve_multi(&self, rhs: &Array2<f64>) -> Array2<f64> {
        let units = self.units.view().insert_axis(Axis(1));
        let turned = fast_ab(&self.turn, &(rhs / &units));
        fast_atb(&self.turn, &self.chol.solve_mat(&turned)) / &units
    }

    fn active_rank(&self) -> usize {
        self.units.len()
    }

    fn dim(&self) -> usize {
        self.units.len()
    }
}

/// Factor `parts` the way `mode` asks, as [`factor_joint_hessian`] factors a sum. A pseudo-logdet
/// mode keeps the eigenpairs of the sum for its traces. Where every one is active and the parts
/// have a factor, `log|H|` is that factor's.
pub fn factor_penalized_curvature(
    parts: PenalizedCurvature,
    mode: PseudoLogdetMode,
) -> Result<Arc<dyn HessianFactorization>, String> {
    let parts = Arc::new(parts);
    let factor = PenalizedCholeskyOperator::new(Arc::clone(&parts));
    if mode == PseudoLogdetMode::PositiveDefinite {
        return Ok(Arc::new(factor?));
    }
    let spectral = DenseSpectralOperator::from_symmetric_with_mode(&parts.sum(), mode)
        .map_err(|error| format!("joint Hessian eigendecomposition: {error}"))?;
    Ok(Arc::new(spectral.with_parts(parts, factor.ok().as_ref())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// `ln λ` of the penalty that stopped the search of #3209.
    const LOG_STRENGTH: f64 = 31.0;

    /// `C = [2 1; 1 3]` and one penalty `λ·vvᵀ`, `v = (0.6, 0.8)`, along no axis:
    /// `|C + λvvᵀ| = |C| + λ·vᵀadj(C)v = 5 + 1.4·λ`.
    fn parts(log_strength: f64) -> PenalizedCurvature {
        let size = (0.5 * log_strength).exp();
        PenalizedCurvature::new(array![[2.0, 1.0], [1.0, 3.0]], array![[0.6 * size, 0.8 * size]])
    }

    fn exact_logdet(log_strength: f64) -> f64 {
        (5.0 + 1.4 * log_strength.exp()).ln()
    }

    #[test]
    fn a_strong_penalty_along_no_axis_leaves_the_log_determinant_exact_3209() {
        // The eigenpairs of the sum still show both modes at `e²⁰`.
        for (mode, strength) in
            [(PseudoLogdetMode::PositiveDefinite, LOG_STRENGTH), (PseudoLogdetMode::HardPseudo, 20.0)]
        {
            let exact = exact_logdet(strength);
            let operator =
                factor_penalized_curvature(parts(strength), mode).expect("positive definite");
            let stated = operator.logdet_forward_error().expect("a factor states its error");
            let gap = (operator.logdet() - exact).abs();
            let reference = 8.0 * f64::EPSILON * exact;
            assert!(gap <= stated + reference, "{mode:?}: off by {gap:.3e}, stated {stated:.3e}");
            assert!(stated < 1e-12, "{mode:?}: stated {stated:.3e}");
            let summed = DenseCholeskyOperator::from_positive_definite(&parts(strength).sum())
                .expect("the sum still factors");
            let lost = (summed.logdet() - exact).abs();
            assert!(lost > 100.0 * stated, "the sum must lose it: {lost:.3e} vs {stated:.3e}");
        }
    }

    #[test]
    fn traces_and_solves_come_from_the_same_factor_3209() {
        let operator = factor_penalized_curvature(parts(LOG_STRENGTH), PseudoLogdetMode::PositiveDefinite)
            .expect("positive definite");
        let strength = LOG_STRENGTH.exp();
        let determinant = 5.0 + 1.4 * strength;
        let trace = operator.trace_logdet_block_root(parts(LOG_STRENGTH).root.view(), 0, 2);
        assert!((trace - 1.4 * strength / determinant).abs() < 1e-8, "{trace:.17e}");
        // `(C + λvvᵀ)⁻¹ = (adj C + λ·adj vvᵀ)/|·|`.
        let rhs = array![1.0, -2.0];
        let adjugate = array![[3.0, -1.0], [-1.0, 2.0]]
            + &(array![[0.64, -0.48], [-0.48, 0.36]] * strength);
        let exact = adjugate.dot(&rhs) / determinant;
        let multi = operator.solve_multi(&rhs.view().insert_axis(Axis(1)).to_owned());
        for solved in [operator.solve(&rhs), multi.column(0).to_owned()] {
            assert!((&solved - &exact).iter().all(|gap| gap.abs() < 1e-13), "{solved} {exact}");
        }
    }

    #[test]
    fn neither_value_nor_error_depends_on_the_units_of_a_coefficient() {
        let exponent = 20;
        let units = array![1.0, 2.0_f64.powi(exponent)];
        let PenalizedCurvature { curvature, root } = parts(LOG_STRENGTH);
        let plain = PenalizedCholeskyOperator::new(Arc::new(parts(LOG_STRENGTH)))
            .expect("positive definite");
        let curvature = &(&curvature * &units) * &units.view().insert_axis(Axis(1));
        let graded = PenalizedCurvature::new(curvature, &root * &units);
        let graded = PenalizedCholeskyOperator::new(Arc::new(graded)).expect("positive definite");
        assert!(graded.logdet_error <= 4.0 * plain.logdet_error);
        let shift = 2.0 * f64::from(exponent) * std::f64::consts::LN_2;
        let gap = (graded.logdet - shift - plain.logdet).abs();
        assert!(gap <= graded.logdet_error + plain.logdet_error, "moved by {gap:.3e}");
    }

    #[test]
    fn a_curvature_without_a_penalty_and_an_indefinite_one() {
        let alone = |curvature: Array2<f64>| {
            PenalizedCurvature::new(curvature, Array2::zeros((0, 2)))
        };
        let operator = factor_penalized_curvature(
            alone(array![[2.0, 1.0], [1.0, 3.0]]),
            PseudoLogdetMode::PositiveDefinite,
        )
        .expect("positive definite");
        assert!((operator.logdet() - 5.0_f64.ln()).abs() < 1e-14);
        let saddle = alone(array![[1.0, 2.0], [2.0, 1.0]]);
        assert!(factor_penalized_curvature(saddle, PseudoLogdetMode::PositiveDefinite).is_err());
    }
}
