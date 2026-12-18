//! `log|C + EᵀE|`, its traces and its solves without the sum `C + EᵀE`.
//!
//! The rows of `E` are the penalties' roots times the square roots of their strengths, and `C` is
//! all other curvature. The sum rounds at `ε·λ‖S‖`, in the directions too that the penalty leaves
//! free. At `λ = e³¹` that is 3e-3, and where the data are weak it moves `log|H|` by more than the
//! outer search resolves. So the sum is formed in [`GradedCoordinates`], where a strong penalty is
//! large, and rounds, only along its own directions.

use super::*;
use gam_linalg::faer_ndarray::{
    FaerCholesky, FaerCholeskyFactor, fast_ab, fast_abt, fast_ata, fast_atb, rrqr_nullspace_basis,
};
use gam_linalg::graded::GradedCoordinates;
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
        let mut root = fast_ab(&self.root, tangent);
        // Of a row across every direction of `Z` only rounding is left, which holds none of them.
        let rounding = tangent.nrows() as f64 * f64::EPSILON;
        for (mut row, full) in root.rows_mut().into_iter().zip(self.root.rows()) {
            if row.dot(&row).sqrt() <= rounding * full.dot(&full).sqrt() {
                row.fill(0.0);
            }
        }
        Self::new(fast_atb(tangent, &fast_ab(&self.curvature, tangent)), root)
    }

    pub fn sum(&self) -> Array2<f64> {
        symmetrize(&(&self.curvature + &fast_ata(&self.root)))
    }

    /// `log|C + EᵀE|₊` over the directions with curvature, and its kernel `(C + EᵀE)⁺`. `None`
    /// where no direction has any, and an error where the sum is indefinite.
    pub fn identified_kernel(&self) -> Result<Option<(f64, PenaltySubspaceTrace)>, String> {
        Ok(self.identified(0.0)?.map(|identified| {
            let kernel = PenaltySubspaceTrace {
                u_s: identified.directions,
                h_proj_inverse: Array2::from_diag(&identified.curvatures.mapv(f64::recip)),
                dropped_eigenvalues: Array1::zeros(identified.left_out.ncols()),
                dropped_basis: identified.left_out,
                logdet_correction: 0.0,
            };
            (identified.logdet, kernel)
        }))
    }

    /// The sum on the directions with curvature, from the factor of its parts there.
    ///
    /// Where that factor proves every curvature to be above `floor`, all directions count. Else
    /// those without one are left out: no penalty reaches them, and `C` is flat along them, to
    /// `floor` or to its own rounding `p·ε·‖C‖`. The rounding of the sum is no measure for that. It
    /// grows with the strongest penalty, and a weak curvature of the data was then left out at one
    /// strength and counted at the next, a step of 3 in the criterion.
    fn identified(&self, floor: f64) -> Result<Option<IdentifiedCurvature>, String> {
        let factor = |parts: &Self| PenalizedCholeskyOperator::new(Arc::new(parts.clone()));
        let whole = factor(self);
        if let Ok(whole) = &whole
            && whole.softest_floor().is_some_and(|softest| softest > floor)
        {
            return IdentifiedCurvature::read(whole, None).map(Some);
        }
        if !self.curvature.iter().chain(&self.root).all(|value| value.is_finite()) {
            return Err("a penalized curvature has a non-finite entry".to_string());
        }
        let p = self.curvature.nrows();
        let rounding = p as f64 * f64::EPSILON;
        let band = floor.max(rounding * gam_linalg::utils::frobenius_norm(&self.curvature));
        let Some((flat, rest)) = self.flat_directions(band)? else {
            let whole = whole.map_err(|_| self.indefinite())?;
            return IdentifiedCurvature::read(&whole, None).map(Some);
        };
        if rest.ncols() == 0 {
            return Ok(None);
        }
        let on_rest = self.on_tangent(&rest);
        let on_rest = factor(&on_rest).map_err(|_| on_rest.indefinite())?;
        // A flat direction of a positive semidefinite sum is coupled to no other.
        let image = fast_ab(&self.curvature, &flat);
        let coupling = fast_atb(&on_rest.inverse_root.factor, &fast_atb(&rest, &image));
        let lowest = lowest_eigenvalue(&(fast_atb(&flat, &image) - fast_ata(&coupling)))?;
        if lowest < -band {
            return Err(saddle(lowest));
        }
        IdentifiedCurvature::read(&on_rest, Some((rest, flat))).map(Some)
    }

    /// Orthonormal bases of the directions that no penalty reaches and along which `C` is at most
    /// `band`, and of all others. `None` without such a direction.
    fn flat_directions(&self, band: f64) -> Result<Option<(Array2<f64>, Array2<f64>)>, String> {
        let p = self.curvature.nrows();
        let lengths = self.root.map_axis(Axis(1), |row| row.dot(&row).sqrt());
        let held: Vec<usize> = (0..lengths.len()).filter(|&row| lengths[row] > 0.0).collect();
        // Each row by its own length: a weak penalty beside a strong one still reaches its directions.
        let units = &self.root.select(Axis(0), &held)
            / &lengths.select(Axis(0), &held).insert_axis(Axis(1));
        let free = crate::active_set::free_basis_of_rows(&units)
            .map_err(|error| error.to_string())?
            .unwrap_or_else(|| Array2::eye(p));
        if free.ncols() == 0 {
            return Ok(None);
        }
        let along = symmetrize(&fast_atb(&free, &fast_ab(&self.curvature, &free)));
        let (curvatures, turns) = along
            .eigh(faer::Side::Lower)
            .map_err(|error| format!("the curvature that no penalty reaches: {error}"))?;
        let flat: Vec<usize> =
            (0..curvatures.len()).filter(|&index| curvatures[index] <= band).collect();
        if flat.is_empty() {
            return Ok(None);
        }
        let flat = fast_ab(&free, &turns.select(Axis(1), &flat));
        let (rest, _) = rrqr_nullspace_basis(&flat)
            .map_err(|error| format!("the directions with curvature: {error}"))?;
        Ok(Some((flat, rest)))
    }

    /// Why a sum without a Cholesky factor has none.
    fn indefinite(&self) -> String {
        lowest_eigenvalue(&self.sum()).map_or_else(|error| error, saddle)
    }
}

fn lowest_eigenvalue(matrix: &Array2<f64>) -> Result<f64, String> {
    let (values, _) = symmetrize(matrix)
        .eigh(faer::Side::Lower)
        .map_err(|error| format!("the lowest curvature: {error}"))?;
    Ok(values.iter().copied().fold(f64::INFINITY, f64::min))
}

fn saddle(lowest: f64) -> String {
    format!(
        "the penalized curvature is indefinite, its lowest eigenvalue is {lowest:.6e}: the mode is \
         a saddle, where no Laplace approximation exists, and the determinant of the positive part \
         would be another criterion (#3303)"
    )
}

/// A positive semidefinite `C + EᵀE` on the directions with curvature.
struct IdentifiedCurvature {
    logdet: f64,
    logdet_error: f64,
    /// A proved lower bound on the smallest curvature.
    softest_floor: Option<f64>,
    /// Its eigenpairs, the vectors as columns.
    directions: Array2<f64>,
    curvatures: Array1<f64>,
    /// An orthonormal basis of the directions without curvature.
    left_out: Array2<f64>,
}

impl IdentifiedCurvature {
    /// From the factor of the whole sum, or of the one on `split.0` with `split.1` left out.
    ///
    /// The eigenpairs are those of the inverse root. Those of the sum would carry its rounding. The
    /// root resolves a curvature `σ` only to a relative `p·ε·√(σ/σ_min)`, so where a penalty makes it
    /// larger than all of `C`, it is read along its own direction instead.
    fn read(
        factor: &PenalizedCholeskyOperator,
        split: Option<(Array2<f64>, Array2<f64>)>,
    ) -> Result<Self, String> {
        let InvertedSpan { basis, eigenvalues, .. } = factor
            .inverse_root
            .span(factor.relative_error)
            .ok_or("the inverse root of a penalized curvature has no singular values")?;
        let mut curvatures = Array1::from(eigenvalues);
        let PenalizedCurvature { curvature, root } = &*factor.parts;
        let size = gam_linalg::utils::frobenius_norm(curvature);
        for (value, direction) in curvatures.iter_mut().zip(basis.columns()) {
            if *value > size {
                let along = root.dot(&direction);
                *value = along.dot(&along) + direction.dot(&curvature.dot(&direction));
            }
        }
        let (directions, left_out) = match split {
            Some((rest, flat)) => (fast_ab(&rest, &basis), flat),
            None => {
                let none = Array2::zeros((basis.nrows(), 0));
                (basis, none)
            }
        };
        Ok(Self {
            logdet: factor.logdet,
            logdet_error: factor.logdet_error,
            softest_floor: factor.softest_floor(),
            directions,
            curvatures,
            left_out,
        })
    }

    /// The operator of `parts`, which this was read from. Value, traces and solves share its
    /// eigenpairs, and those left out have an eigenvalue of zero.
    fn operator(self, parts: Arc<PenalizedCurvature>) -> Result<DenseSpectralOperator, String> {
        let (p, rank) = self.directions.dim();
        let mut vectors = Array2::zeros((p, p));
        vectors.slice_mut(ndarray::s![.., ..rank]).assign(&self.directions);
        vectors.slice_mut(ndarray::s![.., rank..]).assign(&self.left_out);
        let mut eigenvalues = Array1::zeros(p);
        eigenvalues.slice_mut(ndarray::s![..rank]).assign(&self.curvatures);
        let operator = DenseSpectralOperator::from_eigenpairs(
            &parts.sum(),
            eigenvalues,
            vectors,
            PseudoLogdetMode::PositiveDefinite,
            Some(rank),
        )?;
        Ok(DenseSpectralOperator {
            parts: Some(parts),
            factored_logdet: Some((self.logdet, self.logdet_error)),
            softest_floor: self.softest_floor,
            ..operator
        })
    }
}

/// The Cholesky factor of `K = Qᵀ·D⁻¹(C + EᵀE)D⁻¹·Q`, positive definite.
///
/// `D` and `Q` are those of [`GradedCoordinates`], so neither the factor nor its stated error
/// depends on the units of a coefficient.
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
        let coordinates = GradedCoordinates::new(curvature.diag(), root);
        let curvature = coordinates.in_units(curvature);
        let turned_curvature = coordinates.turned(&curvature);
        let GradedCoordinates { units, turn, root: turned_root } = coordinates;
        let root = root / &units;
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

/// Factor `parts` the way `mode` asks, as [`factor_joint_hessian`] factors a sum.
///
/// [`PseudoLogdetMode::HardPseudo`] leaves out the directions without curvature and takes value,
/// traces and solves on all others from the factor of the parts. A mode on a constraint may have
/// negative curvature off its face. That sum has no such form, and either pseudo-logdet mode then
/// keeps the eigenpairs of the sum. Where every one is active and the parts have a factor, `log|H|`
/// is that factor's.
pub fn factor_penalized_curvature(
    parts: PenalizedCurvature,
    mode: PseudoLogdetMode,
) -> Result<Arc<dyn HessianFactorization>, String> {
    let parts = Arc::new(parts);
    if mode == PseudoLogdetMode::HardPseudo
        && let Ok(Some(identified)) = parts.identified(spectral_epsilon(parts.curvature.nrows()))
    {
        return Ok(Arc::new(identified.operator(parts)?));
    }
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
        // At `e³⁷` the rounding of the sum passes its softer curvature.
        for (mode, strength) in [
            (PseudoLogdetMode::PositiveDefinite, LOG_STRENGTH),
            (PseudoLogdetMode::HardPseudo, LOG_STRENGTH),
            (PseudoLogdetMode::HardPseudo, 37.0),
        ] {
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

    /// One direction that nothing reaches, a data curvature near `1e-3`, and one penalty along no
    /// axis. The rounding of the sum passes the weak curvature between `e²⁰` and `e³¹`.
    #[test]
    fn no_strength_decides_which_directions_count() {
        for strength in [1.0, 20.0, 28.0, LOG_STRENGTH, 37.0] {
            // `[2 1; 1 3]/1000` on the first and the last coefficient, `[2 2; 2 2]` between them.
            let curvature = array![
                [2e-3, 0.0, 0.0, 1e-3],
                [0.0, 2.0, 2.0, 0.0],
                [0.0, 2.0, 2.0, 0.0],
                [1e-3, 0.0, 0.0, 3e-3]
            ];
            let size = f64::exp(0.5 * strength);
            let root = array![[0.6 * size, 0.0, 0.0, 0.8 * size]];
            let parts = PenalizedCurvature::new(curvature.clone(), root.clone());
            let operator = factor_penalized_curvature(parts, PseudoLogdetMode::HardPseudo)
                .expect("semidefinite");
            assert_eq!(operator.active_rank(), 3, "at e^{strength}");
            let exact = (5e-6 + 1.4e-3 * strength.exp()).ln() + 4.0_f64.ln();
            let gap = (operator.logdet() - exact).abs();
            assert!(gap < 1e-11, "at e^{strength}: off by {gap:.3e}");
            // The penalty does not see `mode`, so `(C + EᵀE)·mode = C·mode`.
            let mode = array![0.8, 1.0, 1.0, -0.6];
            let solved = operator.solve(&curvature.dot(&mode));
            assert!((&solved - &mode).iter().all(|gap| gap.abs() < 1e-10), "{solved}");
            let across = operator.solve(&array![0.0, 1.0, -1.0, 0.0]);
            assert!(across.iter().all(|value| value.abs() < 1e-10), "{across}");
            // `∂/∂ log λ` of the determinant.
            let slope = 1.4e-3 * strength.exp() / (5e-6 + 1.4e-3 * strength.exp());
            let trace = operator.trace_logdet_block_root(root.view(), 0, 4);
            assert!((trace - slope).abs() < 1e-8, "at e^{strength}: {trace} against {slope}");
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
