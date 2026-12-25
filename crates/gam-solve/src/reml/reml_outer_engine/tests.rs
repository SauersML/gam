//! Unit tests for the REML outer engine.
#![cfg(test)]

use super::*;

use approx::assert_relative_eq;
use gam_problem::{BlockLocalDrift, ContractedPsiSecondOrder};
use ndarray::array;

/// The Laplace criterion at unit dispersion.
const LAPLACE: DispersionHandling =
    DispersionHandling::Fixed { phi: 1.0, include_logdet_h: true, include_logdet_s: true };

/// A `log|S|₊` of zero with these derivatives.
fn logdet_rates(first: Array1<f64>, second: Array2<f64>) -> PenaltyLogdetDerivs {
    PenaltyLogdetDerivs { value_error: 0.0, value: 0.0, first, second: Some(second) }
}

/// A solution with nothing optional and no coefficients; a test replaces the parts it is about.
pub(crate) fn plain_solution<'dp>() -> InnerSolution<'dp> {
    InnerSolution::new(
        0.0,
        0.0,
        Array1::zeros(0),
        0,
        smooth(&Array2::eye(1)),
        Vec::new(),
        PenaltyLogdetDerivs {
            value_error: 0.0,
            value: 0.0,
            first: Array1::zeros(0),
            second: None,
        },
        DispersionHandling::ProfiledGaussian,
    )
}

/// The slope of `f` at zero from central differences at steps `h` and `h/2`, Richardson-combined,
/// with a bar of the two estimates' disagreement plus the rounding the coarse one amplifies.
pub(super) fn richardson(f: &dyn Fn(f64) -> f64, h: f64) -> (f64, f64) {
    let (plus, minus) = (f(h), f(-h));
    let coarse = (plus - minus) / (2.0 * h);
    let fine = (f(0.5 * h) - f(-0.5 * h)) / h;
    let rounding = f64::EPSILON * (plus.abs() + minus.abs()) / h;
    ((4.0 * fine - coarse) / 3.0, (fine - coarse).abs() + 4.0 * rounding)
}

fn smooth(h: &Array2<f64>) -> Arc<dyn HessianFactorization> {
    Arc::new(DenseSpectralOperator::from_symmetric(h).expect("a finite symmetric matrix"))
}

/// `I − 2vvᵀ/|v|²`, an orthogonal matrix.
fn reflection(v: &Array1<f64>) -> Array2<f64> {
    let scale = 2.0 / v.dot(v);
    Array2::from_shape_fn((v.len(), v.len()), |(i, j)| {
        f64::from(u8::from(i == j)) - scale * v[i] * v[j]
    })
}

fn wave(len: usize, size: f64, rate: f64) -> Array1<f64> {
    Array1::from_shape_fn(len, |i| size * (rate * i as f64 + 0.3).cos())
}

/// A tridiagonal matrix whose diagonal grows by `slope` a row.
fn banded(p: usize, diagonal: f64, slope: f64, off: f64) -> Array2<f64> {
    Array2::from_shape_fn((p, p), |(row, col)| match row.abs_diff(col) {
        0 => diagonal + slope * row as f64,
        1 => off,
        _ => 0.0,
    })
}

fn dense_design(x: Array2<f64>) -> DesignMatrix {
    DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(x))
}

/// Three coefficients over 50 rows under two penalties that act apart, `S₁` on the first two and
/// `S₂` on the last, so that `log|S|₊ = 2ρ₁ + ρ₂ + ln 0.96`.
struct SmallGaussian {
    gram: Array2<f64>,
    penalties: [Array2<f64>; 2],
    moment: Array1<f64>,
}

impl SmallGaussian {
    fn new() -> Self {
        Self {
            gram: array![[10.0, 2.0, 1.0], [2.0, 8.0, 0.5], [1.0, 0.5, 6.0]],
            penalties: [
                array![[1.0, 0.2, 0.0], [0.2, 1.0, 0.0], [0.0, 0.0, 0.0]],
                Array2::from_diag(&array![0.0, 0.0, 1.0]),
            ],
            moment: array![5.0, 3.0, 2.0],
        }
    }

    fn precision(&self, rho: &[f64]) -> Array2<f64> {
        let [first, second] = &self.penalties;
        &self.gram + &(first * rho[0].exp()) + &(second * rho[1].exp())
    }

    fn factor(&self, rho: &[f64]) -> DenseSpectralOperator {
        DenseSpectralOperator::from_symmetric(&self.precision(rho))
            .expect("a positive definite precision")
    }

    fn mode(&self, rho: &[f64]) -> Array1<f64> {
        self.factor(rho).solve(&self.moment)
    }

    /// The gradient `Hβ − Xᵀy` of the inner objective.
    fn residual(&self, rho: &[f64], beta: &Array1<f64>) -> Array1<f64> {
        self.precision(rho).dot(beta) - &self.moment
    }

    /// The fit at any `beta`, with `yᵀy = 20` and the scale profiled out.
    fn at(&self, rho: &[f64], beta: Array1<f64>) -> InnerSolution<'static> {
        let quadratic = |matrix: &Array2<f64>| beta.dot(&matrix.dot(&beta));
        let [first, second] = &self.penalties;
        let deviance = 20.0 - 2.0 * beta.dot(&self.moment) + quadratic(&self.gram);
        let penalty_quadratic =
            rho[0].exp() * quadratic(first) + rho[1].exp() * quadratic(second);
        let coordinate = |penalty: &Array2<f64>| {
            PenaltyCoordinate::from_dense_root(penalty_matrix_root(penalty).unwrap())
        };
        InnerSolution {
            log_likelihood: -0.5 * deviance,
            penalty_quadratic,
            hessian_op: smooth(&self.precision(rho)),
            beta,
            penalty_coords: self.penalties.iter().map(coordinate).collect(),
            penalty_logdet: PenaltyLogdetDerivs {
                value: 2.0 * rho[0] + rho[1] + 0.96_f64.ln(),
                ..logdet_rates(array![2.0, 1.0], Array2::zeros((2, 2)))
            },
            n_observations: 50,
            ..plain_solution()
        }
    }
}

/// `D_βH[v] = rate·diag(v)`.
struct DiagonalDrift(f64);

impl HessianDerivativeProvider for DiagonalDrift {
    fn has_corrections(&self) -> bool {
        true
    }

    fn first(&self, responses: &[Array1<f64>]) -> Result<Vec<Option<DriftDerivResult>>, String> {
        let drift = |v: &Array1<f64>| DriftDerivResult::Dense(Array2::from_diag(&(v * self.0)));
        Ok(responses.iter().map(|v| Some(drift(v))).collect())
    }

    fn second(&self, pairs: &[PairResponse]) -> Result<Vec<Option<DriftDerivResult>>, String> {
        Err(format!("no second-order drift for {} pairs", pairs.len()))
    }
}

/// Two coefficients at an exact mode with this curvature, under a ridge.
fn drifting_solution(
    curvature: [f64; 2],
    deriv_provider: Arc<dyn HessianDerivativeProvider>,
) -> InnerSolution<'static> {
    let spectrum = DenseSpectralOperator::from_symmetric_with_mode(
        &Array2::from_diag(&Array1::from(curvature.to_vec())),
        PseudoLogdetMode::PositiveDefinite,
    );
    InnerSolution {
        hessian_op: Arc::new(spectrum.expect("a positive definite curvature")),
        beta: array![0.7, -1.3],
        penalty_coords: vec![PenaltyCoordinate::from_dense_root(Array2::eye(2))],
        penalty_logdet: logdet_rates(Array1::zeros(1), Array2::zeros((1, 1))),
        deriv_provider,
        n_observations: 20,
        dispersion: LAPLACE,
        kkt_residual: Some(ProjectedKktResidual::from_active_projected(Array1::zeros(2))),
        ..plain_solution()
    }
}

// The log-determinant's kernels.

/// gam#2952: where the kernel drops a nonzero (here negative) eigenvalue, the cross term of the
/// exact second derivative of the kept-spectrum `log|M|₊` is `−tr(K E K G)` plus the kept–dropped
/// rotation. `M(s, t) = M₀ + s E + t G` has `M̈ = 0`, so that cross term alone is the slope along
/// `s` of the first derivative `Σ_kept uᵀGu/σ`.
#[test]
fn pseudo_logdet_cross_differentiates_the_kept_spectrum_logdet_2952() {
    let q0 = array![[0.8, -0.6, 0.0], [0.36, 0.48, -0.8], [0.48, 0.64, 0.6]];
    let m0 = q0.dot(&Array2::from_diag(&array![2.0, 0.9, -0.3])).dot(&q0.t());
    let e = array![[0.3, -0.2, 0.5], [-0.2, 0.1, 0.4], [0.5, 0.4, -0.6]];
    let g = array![[-0.1, 0.6, 0.2], [0.6, 0.3, -0.5], [0.2, -0.5, 0.4]];
    let kept_slope = |s: f64| {
        let operator = DenseSpectralOperator::from_symmetric(&(&m0 + &(&e * s))).unwrap();
        let spectrum = &operator.raw_eigenvalues;
        let kept: Vec<usize> = (0..3).filter(|&j| spectrum[j] > 0.0).collect();
        assert_eq!(kept.len(), 2);
        let along = |j: usize| {
            let u = operator.eigenvectors.column(j);
            u.dot(&g.dot(&u)) / spectrum[j]
        };
        kept.into_iter().map(along).sum::<f64>()
    };
    let kernel = PenaltySubspaceTrace {
        u_s: q0.slice(ndarray::s![.., 0..2]).to_owned(),
        h_proj_inverse: array![[1.0 / 2.0, 0.0], [0.0, 1.0 / 0.9]],
        dropped_basis: q0.slice(ndarray::s![.., 2..3]).to_owned(),
        dropped_eigenvalues: array![-0.3],
        logdet_correction: 0.0,
    };
    let (reduced_e, reduced_g) = (kernel.reduce(&e), kernel.reduce(&g));
    let (coupled_e, coupled_g) = (kernel.couple_dropped(&e), kernel.couple_dropped(&g));
    let cross = kernel
        .pseudo_logdet_cross(&reduced_e, &reduced_g, &coupled_e, &coupled_g)
        .expect("spectral kernel");
    let (slope, bar) = richardson(&kept_slope, 1.0e-3);
    assert!((cross - slope).abs() <= bar, "cross term {cross} against {slope} (bar {bar})");
    let kept_only = -kernel.trace_projected_logdet_cross_reduced(&reduced_e, &reduced_g);
    assert!((kept_only - slope).abs() > 1.0e2 * bar, "the fixture must rotate the dropped mode");
}

/// `H(s, t) = L Lᵀ` with `L = L₀ + sE + tG` has a null space that rotates with `(s, t)` at a
/// fixed rank, and `log|H|₊ = log|LᵀL|` is an ordinary determinant, so its mixed second
/// derivative `tr(M⁻¹M̈) − tr(M⁻¹Ṁ_s M⁻¹Ṁ_t)`, `M = LᵀL`, is exact without a difference. The
/// operator's own `tr(G Ḧ) + Γ-cross(Ḣ_s, Ḣ_t)` must reproduce it, which it cannot while the
/// kernel prices nothing between a kept and a discarded eigenvector.
#[test]
fn rank_deficient_logdet_cross_prices_the_rotating_null_space() {
    let l = array![[1.3, 0.2], [-0.4, 0.9], [0.5, 0.7], [0.1, -0.6]];
    let e = array![[0.3, -0.5], [0.8, 0.1], [-0.2, 0.6], [0.7, 0.4]];
    let g = array![[-0.6, 0.2], [0.1, 0.5], [0.9, -0.3], [0.2, 0.8]];
    let sym = |a: &Array2<f64>, b: &Array2<f64>| {
        let ab = a.dot(&b.t());
        &ab + &ab.t()
    };
    let op = DenseSpectralOperator::from_symmetric_with_structural_rank(&l.dot(&l.t()), 2)
        .expect("positive semidefinite fixture");
    assert_eq!(op.active_rank(), 2);
    let (h_s, h_t, h_st) = (sym(&e, &l), sym(&g, &l), sym(&e, &g));

    let gram = |a: &Array2<f64>, b: &Array2<f64>| {
        let ab = a.t().dot(b);
        &ab + &ab.t()
    };
    let m = l.t().dot(&l);
    let det = m[[0, 0]] * m[[1, 1]] - m[[0, 1]] * m[[1, 0]];
    let m_inv = array![[m[[1, 1]], -m[[0, 1]]], [-m[[1, 0]], m[[0, 0]]]] / det;
    let trace = |a: &Array2<f64>| a.diag().sum();
    let exact = trace(&m_inv.dot(&gram(&e, &g)))
        - trace(&m_inv.dot(&gram(&l, &e)).dot(&m_inv).dot(&gram(&l, &g)));

    let mean = op.trace_logdet_gradient(&h_st);
    let analytic = mean + op.trace_logdet_hessian_cross(&h_s, &h_t);
    assert_relative_eq!(analytic, exact, epsilon = 1e-12, max_relative = 1e-12);

    // Positive control: `−tr(H⁺Ḣ_s H⁺Ḣ_t)` alone is a different number.
    let kept_only = mean - trace(&op.solve_multi(&h_s).dot(&op.solve_multi(&h_t)));
    assert!(
        (kept_only - exact).abs() > 1e-2,
        "the fixture must separate the two: kept-only {kept_only}, exact {exact}"
    );
}

fn second_difference_root(p: usize) -> Array2<f64> {
    let mut d2 = Array2::<f64>::zeros((p.saturating_sub(2), p));
    for i in 0..p.saturating_sub(2) {
        d2[[i, i]] = 1.0;
        d2[[i, i + 1]] = -2.0;
        d2[[i, i + 2]] = 1.0;
    }
    d2
}

/// A penalty of strength 1e6 leaves `tr(H⁻¹·λS)` a millionth away from its rank. That millionth is
/// the slope in `ln λ`, all the data still say about the direction, and the curvature is as small.
/// Both are those of exact rational arithmetic on `H`: for a penalty of full rank on its block, for
/// one with a null space, and for the slope of one that shares its block with a second penalty,
/// where `λ·tr(S_λ⁺S)` is no integer (#2298, #2331, #2348).
#[test]
fn a_strong_penalty_leaves_the_exact_slope_and_curvature_of_the_log_determinant() {
    let strength = 1.0e6_f64;
    let data = array![
        [0.90_f64, 0.10, -0.05, 0.02, 0.01],
        [0.10, 1.30, 0.08, -0.04, 0.03],
        [-0.05, 0.08, 1.10, 0.06, -0.02],
        [0.02, -0.04, 0.06, 0.80, 0.05],
        [0.01, 0.03, -0.02, 0.05, 1.20],
    ];
    let spectral =
        |h: &Array2<f64>| DenseSpectralOperator::from_symmetric(h).expect("a positive definite H");
    let close = |found: f64, exact: f64| {
        assert!((found - exact).abs() <= 1.0e-12, "{found:e}, exactly {exact:e}")
    };
    for (root, slope, curvature) in [
        (array![[3.0_f64.sqrt()]], -2.96179931434e-7, 2.96179843712e-7),
        (array![[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]], -1.38416950286e-6, 1.38416829291e-6),
    ] {
        let width = root.ncols();
        let mut h = data.clone();
        h.slice_mut(ndarray::s![..width, ..width]).scaled_add(strength, &root.t().dot(&root));
        let drift = BlockRootDrift { root: root.view(), start: 0, end: width, scale: strength };
        let op = spectral(&h);
        close(op.fused_logdet_gradient_minus_rank(0, &drift), slope);
        close(op.fused_logdet_hessian_diagonal_block(0, &drift), curvature);
    }

    let curved = second_difference_root(5);
    let sloped = Array2::from_shape_fn((4, 5), |(i, j)| match j.wrapping_sub(i) {
        0 => 1.0,
        1 => -1.0,
        _ => 0.0,
    });
    let penalties = [curved.t().dot(&curved), sloped.t().dot(&sloped)];
    let lambdas = [strength, 3.0];
    let mut h = data;
    for (penalty, lambda) in penalties.iter().zip(lambdas) {
        h.scaled_add(lambda, penalty);
    }
    let joint =
        super::super::penalty_logdet::PenaltyPseudologdet::from_components(&penalties, &lambdas)
            .expect("two penalties on one block");
    let drift = BlockRootDrift { root: curved.view(), start: 0, end: 5, scale: strength };
    let (slope, share) =
        spectral(&h).fused_logdet_gradient_weighted_block(0, &drift, &joint.w_factor, 0);
    close(slope, -1.63681105836e-6);
    assert!(
        (share - 2.9999925000292).abs() <= 1.0e-9,
        "the first penalty's share of log|S| is {share}"
    );
}

/// A direction the pseudo-determinant drops can lie in the block of a strong penalty: here
/// `Hv = 1e-12·v` in the block of one row `r`, and `H` is `I + λrrᵀ` on the rest. With `m = λ·rᵀr`,
/// `log|H|₊ − ln λ` has the slope `−1/(1 + m)` and the curvature `m/(1 + m)²` (#2354).
#[test]
fn a_dropped_direction_leaves_the_exact_slope_and_curvature_of_the_rest_2354() {
    let (p, strength) = (5, 1.0e6_f64);
    let root = second_difference_root(3);
    let mut h = Array2::<f64>::eye(p);
    let mut block = h.slice_mut(ndarray::s![..3, ..3]);
    block -= (1.0 - 1.0e-12) / 3.0;
    block.scaled_add(strength, &root.t().dot(&root));
    let op = DenseSpectralOperator::from_symmetric_with_mode(&h, PseudoLogdetMode::HardPseudo)
        .expect("a finite matrix");
    assert_eq!(op.active_rank(), p - 1);
    let drift = BlockRootDrift { root: root.view(), start: 0, end: 3, scale: strength };
    let m = strength * 6.0;
    let slope = op.fused_logdet_gradient_minus_rank(0, &drift);
    assert_relative_eq!(slope, -1.0 / (1.0 + m), epsilon = 1e-12);
    let curvature = op.fused_logdet_hessian_diagonal_block(0, &drift);
    assert_relative_eq!(curvature, m / (1.0 + m).powi(2), epsilon = 1e-12);
}

/// The fused diagonal is `tr(G·A)` plus the cross trace of `A` with itself for a spectrum with a
/// dropped mode too, where that cross trace pairs the kept modes with the dropped one.
#[test]
fn fused_logdet_hessian_diagonal_keeps_the_dropped_mode_coupling() {
    let (c, s) = (0.8, 0.6);
    let rotation = array![[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]];
    let h = (&rotation * &array![3.0, 0.0, 1.0]).dot(&rotation.t());
    let root = array![[1.0, 0.5, -0.3], [0.2, -0.7, 0.4]];
    let drift = BlockRootDrift { root: root.view(), start: 0, end: 3, scale: 0.7 };
    for op in [
        DenseSpectralOperator::from_symmetric_with_mode(&h, PseudoLogdetMode::HardPseudo),
        DenseSpectralOperator::from_symmetric_with_structural_rank(&h, 2),
    ] {
        let op = op.expect("a rank-two spectrum");
        assert_eq!(op.active_rank(), 2);
        let part = |root| EigenbasisDrift::Root { penalty: None, root };
        let cross = op.trace_logdet_hessian_crosses(vec![part(drift), part(drift)])[[0, 1]];
        let explicit = drift.scale * op.trace_logdet_block_root(root.view(), 0, 3);
        let fused = op.fused_logdet_hessian_diagonal_block(0, &drift);
        assert_relative_eq!(fused, explicit + cross, max_relative = 1e-12);
    }
}

/// #2644: `tr(G(H)·λS)` is read through the penalty's root. Its square carries a rounding of
/// `ε·‖λS‖` into the directions the penalty leaves free, where `H` divides by its smallest
/// curvature: with the spectrum of the fit that showed it, from `6.2e11` down to `0.16`, the trace
/// was off by `1e-3`.
#[test]
fn the_trace_of_a_stiff_penalty_is_read_through_its_root_2644() {
    let turn = reflection(&Array1::from_shape_fn(6, |i| (1.0 + i as f64).sqrt()));
    let stiff = [6.193e11, 0.7 * 6.193e11, 0.44 * 6.193e11];
    let data = array![105.0, 15.5, 8.1, 3.3, 1.03, 0.1627];
    let root = Array2::from_shape_fn((3, 6), |(i, j)| f64::sqrt(stiff[i]) * turn[[i, j]]);
    let h = root.t().dot(&root) + (&turn * &data).dot(&turn.t());
    let op = DenseSpectralOperator::from_symmetric(&h).unwrap();
    let exact: f64 = (0..3).map(|i| stiff[i] / (stiff[i] + data[i])).sum();
    assert_relative_eq!(op.trace_logdet_block_root(root.view(), 0, 6), exact, epsilon = 1e-9);
}

/// How many directions of an assembled penalty stand out of its own rounding.
fn directions_above_rounding(penalty: &Array2<f64>) -> usize {
    use gam_linalg::faer_ndarray::FaerEigh;
    let (values, _) = penalty.eigh(faer::Side::Lower).expect("a symmetric matrix");
    let values = values.to_vec();
    let floor = positive_eigenvalue_threshold(&values);
    values.iter().filter(|&&value| value > floor).count()
}

/// Three groups of modes: 20 under a penalty of 1e12, 279 under one of 8, and one that the second
/// penalty holds at 8e-4 only. The assembled `Σ λ_k S_k` rounds the last one away. The criterion's
/// `log|S|₊` counts it, so the gradient has to count it as well: it was ½ too high, and a search
/// could not end where the criterion is flat.
#[test]
fn a_mode_lost_in_the_assembled_penalty_stays_in_the_smoothing_gradient() {
    let p = 300usize;
    let rho = [12.0 * std::f64::consts::LN_10, 8.0_f64.ln()];
    let lambdas = rho.map(f64::exp);
    let turn = reflection(&Array1::from_shape_fn(p, |i| (1.0 + i as f64).sqrt()));
    let first = turn.slice(ndarray::s![..20, ..]).to_owned();
    let mut second = turn.slice(ndarray::s![20.., ..]).to_owned();
    second.row_mut(279).mapv_inplace(|v| 1e-2 * v);
    let assembled = first.t().dot(&first) * lambdas[0] + second.t().dot(&second) * lambdas[1];
    assert_eq!(directions_above_rounding(&assembled), p - 1);

    let hessian = assembled + Array2::<f64>::eye(p);
    let solution = InnerSolution {
        log_likelihood: -5.0,
        hessian_op: smooth(&hessian),
        beta: Array1::zeros(p),
        penalty_coords: [first, second].map(PenaltyCoordinate::from_dense_root).to_vec(),
        penalty_logdet: PenaltyLogdetDerivs {
            value: 20.0 * rho[0] + 280.0 * rho[1] + 1e-4_f64.ln(),
            ..logdet_rates(array![20.0, 280.0], Array2::zeros((2, 2)))
        },
        n_observations: 1000,
        ..plain_solution()
    };
    let gradient = reml_laml_evaluate(&solution, &rho, EvalMode::ValueAndGradient, None)
        .expect("the criterion")
        .gradient
        .expect("its gradient");
    let share = |penalty: f64| penalty / (penalty + 1.0);
    let expected = [
        10.0 * (share(lambdas[0]) - 1.0),
        0.5 * (279.0 * share(lambdas[1]) + share(1e-4 * lambdas[1]) - 280.0),
    ];
    // The assembled Hessian itself moves the second one by a few thousandths.
    for (found, expected) in gradient.iter().zip(expected) {
        assert!((found - expected).abs() < 0.05, "the gradient is {gradient:?}, not {expected}");
    }
}

/// Two penalties share one block, at strengths that put the weakest direction of
/// `S_λ` 1.6e16 below its strongest: under the assembled matrix's rounding band, and
/// 1.3e8 below at root scale, where it is resolved. `λ_k·‖R_k W‖²` is each penalty's
/// exact det derivative, its rank, because their ranges are orthogonal. The assembled
/// whitening is one short, which put the gradient ½ above the criterion's slope.
#[test]
fn an_overlapping_penalty_whitening_keeps_the_direction_the_assembled_matrix_loses() {
    let turn = |angle: f64, i: usize, j: usize| {
        let mut g = Array2::<f64>::eye(4);
        let (sin, cos) = angle.sin_cos();
        g[[i, i]] = cos;
        g[[j, j]] = cos;
        g[[i, j]] = -sin;
        g[[j, i]] = sin;
        g
    };
    let q = turn(0.7, 0, 1).dot(&turn(0.4, 1, 2)).dot(&turn(1.1, 2, 3));
    let root = |rows: &[(usize, f64)]| {
        Array2::from_shape_fn((rows.len(), 4), |(row, col)| {
            rows[row].1.sqrt() * q[[col, rows[row].0]]
        })
    };
    // Coefficients 2..6 of 7; the last mode is in neither range.
    let coords = [
        PenaltyCoordinate::from_block_root(root(&[(0, 1.0), (1, 2.7e-6)]), 2, 6, 7),
        PenaltyCoordinate::from_block_root(root(&[(2, 1.0)]), 2, 6, 7),
    ];
    let lambdas = [1.0, 4.3e10];
    let (whitening, first) = overlapping_penalty_whitening(&coords, &lambdas, &[0, 1])
        .expect("both penalties have roots");
    assert_eq!((first, whitening.dim()), (2, (4, 3)));
    let mut assembled = Array2::<f64>::zeros((4, 4));
    for (coord, lambda) in coords.iter().zip(lambdas) {
        assembled += &coord.scaled_block_local(lambda).0;
    }
    assert_eq!(directions_above_rounding(&assembled), 2, "the assembled matrix keeps it as well");
    let det1 = |k: usize, w: &Array2<f64>| {
        let through = coords[k].block_local_root().expect("a block root").0.dot(w);
        lambdas[k] * through.iter().map(|value| value * value).sum::<f64>()
    };
    for (k, rank) in [2.0, 1.0].into_iter().enumerate() {
        let got = det1(k, &whitening);
        assert!((got - rank).abs() <= 1.0e-6 * rank, "penalty {k}: {got} against {rank}");
    }
}

#[test]
fn structural_firth_rank_preserves_weaker_smooth_trace() {
    // An intercept, two independently penalized smooth directions, and an
    // actual structural alias. Increasing the first λ cannot remove the
    // second block from the Laplace integral or its mode response.
    let second_lambda = 1e4;
    for first_lambda in [1.0, 1e8, 1e13] {
        let h = Array2::from_diag(&array![3.0, 2.0 + first_lambda, 5.0 + second_lambda, 0.0]);
        let op = DenseSpectralOperator::from_symmetric_with_structural_rank(&h, 3).unwrap();
        let second_drift = Array2::from_diag(&array![0.0, 0.0, second_lambda, 0.0]);
        let expected = second_lambda / (5.0 + second_lambda);
        assert!((op.trace_logdet_gradient(&second_drift) - expected).abs() < 1e-12);
        assert!(
            (op.solve(&array![0.0, 0.0, 1.0, 0.0])[2] - 1.0 / (5.0 + second_lambda)).abs() < 1e-15
        );
        assert_eq!(op.solve(&array![0.0, 0.0, 0.0, 1.0])[3], 0.0);
        let expected_logdet =
            3.0_f64.ln() + (2.0_f64 + first_lambda).ln() + (5.0_f64 + second_lambda).ln();
        assert!((op.logdet() - expected_logdet).abs() < 1e-12);
    }
    let saddle_with_alias = Array2::from_diag(&array![-1.0, 1e-17, 2.0]);
    assert!(
        DenseSpectralOperator::from_symmetric_with_structural_rank(&saddle_with_alias, 2).is_err()
    );
}

// The residual an inner solve stops at.

/// What the reduced kernel annihilates changes no correction and is dropped, whatever its size
/// (here 4 against a tolerance of 1e-6). A basis that is not orthonormal would drop part of the
/// retained range with it, and is refused.
#[test]
fn a_residual_loses_only_what_the_reduced_kernel_annihilates() {
    let reduced = |basis: Array2<f64>| {
        ProjectedKktResidual::from_active_projected(array![3.0, 4.0])
            .with_metadata(1.0e-6, 1)
            .projected_into_reduced_range(&PenaltySubspaceTrace {
                dropped_basis: Array2::zeros((2, 0)),
                dropped_eigenvalues: Array1::zeros(0),
                u_s: basis,
                h_proj_inverse: array![[0.25]],
                logdet_correction: 0.0,
            })
    };
    let kept = reduced(array![[1.0], [0.0]]).expect("the dropped part is annihilated");
    assert_eq!(kept.subspace(), KktResidualSubspace::ReducedRange);
    assert_eq!((kept.as_array()[0], kept.as_array()[1]), (3.0, 0.0));
    assert_eq!(kept.residual_tol(), Some(1.0e-6));
    let leak = reduced(array![[2.0], [0.0]]).expect_err("the basis is twice too long");
    assert!(leak.contains("leaks retained-range mass"), "{leak}");
}

/// #740: the correction `C(θ) = −½r(θ)ᵀH(θ)⁻¹r(θ)` has the slopes of its value and all its second
/// derivatives, those of a pair with a ψ coordinate too. Here `r` and `H` are affine in three
/// coordinates; the outer Hessian carries `−rᵢᵀH⁻¹rⱼ` of `∂²C` without the correction.
#[test]
fn the_residual_correction_has_every_second_derivative_of_its_value_740() {
    let curvature = array![[4.0_f64, 0.5, 0.2], [0.5, 3.0, -0.3], [0.2, -0.3, 2.5]];
    let residual = array![0.30_f64, -0.20, 0.15];
    let drifts = [
        array![[1.0_f64, 0.1, 0.0], [0.1, 0.5, 0.0], [0.0, 0.0, 0.3]],
        array![[0.2, 0.0, 0.4], [0.0, 0.7, 0.1], [0.4, 0.1, 0.6]],
        array![[0.0, 0.3, 0.0], [0.3, 0.0, 0.2], [0.0, 0.2, 0.9]],
    ];
    let scores = [array![0.6_f64, -0.2, 0.1], array![-0.3, 0.5, 0.4], array![0.2, 0.1, -0.5]];
    let moved = |coordinate: usize, step: f64| {
        let h: Array2<f64> = &curvature + &(&drifts[coordinate] * step);
        let r: Array1<f64> = &residual + &(&scores[coordinate] * step);
        (DenseSpectralOperator::from_symmetric(&h).unwrap(), r)
    };
    let correction = |coordinate: usize, step: f64| {
        let (operator, r) = moved(coordinate, step);
        let drift = |i: usize, v: &Array1<f64>| drifts[i].dot(v);
        compute_kkt_residual_theta_corrections(&operator, &scores, drift, &r, true, &[false; 3])
            .expect("a finite correction")
    };
    let value = |coordinate: usize, step: f64| {
        let (operator, r) = moved(coordinate, step);
        -0.5 * r.dot(&operator.solve(&r))
    };
    let (operator, _) = moved(0, 0.0);
    let KktThetaCorrections { gradient, hessian } = correction(0, 0.0);
    let hessian = hessian.expect("the second order was asked for");
    for j in 0..3 {
        let (slope, bar) = richardson(&|t| value(j, t), 1.0e-2);
        assert!((gradient[j] - slope).abs() <= bar, "{j}: {} against {slope}", gradient[j]);
        for i in 0..3 {
            let (slope, bar) = richardson(&|t| correction(j, t).gradient[i], 1.0e-2);
            let second = hessian[[i, j]] - scores[i].dot(&operator.solve(&scores[j]));
            assert!((second - slope).abs() <= bar, "({i}, {j}): {second} against {slope}");
        }
    }
}

/// The value, gradient and Hessian beside the mode of a quadratic, corrected for the residual
/// `r = Hβ̂ − Xᵀy` there, are those at the mode. An outer search that was handed the curvature
/// without the correction followed a model of another function.
#[test]
fn a_residual_takes_the_criterion_and_its_derivatives_to_the_mode() {
    let fit = SmallGaussian::new();
    let rho = [0.5, 0.3];
    let mode = fit.mode(&rho);
    let read = |beta: &Array1<f64>, corrected: bool| {
        let residual = corrected.then(|| fit.residual(&rho, beta));
        let solution = InnerSolution {
            dispersion: LAPLACE,
            kkt_residual: residual.map(ProjectedKktResidual::from_active_projected),
            ..fit.at(&rho, beta.clone())
        };
        let read = reml_laml_evaluate(&solution, &rho, EvalMode::ValueGradientHessian, None)
            .expect("a finite criterion");
        let mut numbers = vec![read.cost];
        numbers.extend(read.gradient.expect("its gradient"));
        numbers.extend(read.hessian.expect("its Hessian"));
        numbers
    };
    let beside = &mode + &array![0.02, -0.015, 0.025];
    let exact = read(&mode, true);
    for (&corrected, &exact) in read(&beside, true).iter().zip(&exact) {
        assert_relative_eq!(corrected, exact, epsilon = 1e-12, max_relative = 1e-12);
    }
    let bare = read(&beside, false);
    let gaps = bare.iter().zip(&exact).map(|(bare, exact)| (bare - exact).abs());
    assert!(gaps.fold(0.0, f64::max) > 1e-3, "the residual must matter here");
}

/// The correction for an inner residual `r` carries a gradient taken beside the mode to the
/// gradient at the mode, up to third order in the distance. The coordinate here moves the design
/// of a logistic fit, so its drift of `H` has a family term.
#[test]
fn the_residual_correction_of_a_design_coordinate_is_exact_to_third_order() {
    let x = array![[1.0, 0.4], [1.0, -0.84], [1.0, 1.54], [1.0, 0.32], [1.0, -1.62], [1.0, 0.78]];
    // The coordinate moves the second column by `z`.
    let z = array![0.5, -0.2, 0.7, 1.1, 0.4, -0.6];
    let y = array![1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    let ridge = Array2::from_diag(&array![0.4, 0.9]);
    let weighted_gram =
        |weight: &Array1<f64>| x.t().dot(&(&x * &weight.view().insert_axis(ndarray::Axis(1))));
    let mean = |beta: &Array1<f64>| x.dot(beta).mapv(|eta| 1.0 / (1.0 + (-eta).exp()));
    let rate = |beta: &Array1<f64>| (mean(beta) - &y).dot(&z) * beta[1];
    let inner = |beta: &Array1<f64>| {
        let mu = mean(beta);
        let hessian = weighted_gram(&mu.mapv(|m| m * (1.0 - m))) + &ridge;
        let gradient = x.t().dot(&(mu - &y)) + ridge.dot(beta);
        (gradient, Arc::new(DenseSpectralOperator::from_symmetric(&hessian).unwrap()))
    };
    let mut mode = Array1::<f64>::zeros(2);
    for _ in 0..50 {
        let (gradient, hessian) = inner(&mode);
        mode -= &hessian.solve(&gradient);
    }

    let error = |distance: f64| {
        let beta = &mode + &(array![1.0, -0.7] * distance);
        let (gradient, hessian_op) = inner(&beta);
        let mu = mean(&beta);
        let weight = mu.mapv(|m| m * (1.0 - m));
        let slope = mu.mapv(|m| m * (1.0 - m) * (1.0 - 2.0 * m));
        let moved = &z * beta[1];
        let cross = x.t().dot(&(&weight * &z));
        let mut drift = weighted_gram(&(&slope * &moved));
        for row in 0..2 {
            drift[[row, 1]] += cross[row];
            drift[[1, row]] += cross[row];
        }
        let solution = InnerSolution {
            hessian_op,
            dispersion: DispersionHandling::Fixed {
                phi: 1.0,
                include_logdet_h: false,
                include_logdet_s: false,
            },
            deriv_provider: Arc::new(SinglePredictorGlmDerivatives {
                c_array: slope,
                d_array: None,
                x_transformed: dense_design(x.clone()),
                mode_response_rhs: None,
            }),
            ext_coords: vec![HyperCoord {
                a: rate(&beta),
                g: x.t().dot(&(&weight * &moved)) + array![0.0, (&mu - &y).dot(&z)],
                drift: HyperCoordDrift::from_dense(drift),
                ld_s: 0.0,
                b_depends_on_beta: true,
            }],
            n_observations: 6,
            kkt_residual: Some(ProjectedKktResidual::from_active_projected(gradient)),
            beta,
            ..plain_solution()
        };
        let corrected = reml_laml_evaluate(&solution, &[], EvalMode::ValueAndGradient, None)
            .expect("evaluation beside the mode")
            .gradient
            .expect("gradient");
        (corrected[0] - rate(&mode)).abs()
    };
    // A tenth of the distance leaves a thousandth of a third-order error, a hundredth of a second.
    let (far, near) = (error(0.1), error(0.01));
    assert!(near * 300.0 < far, "error {far:e} at 0.1 and {near:e} at 0.01");
}

/// #979: a slope of 1e20 beside a value of order one is no derivative of it. A caller that read the
/// withheld gradient as zeros handed the search a stationary point, which it certified. Every
/// request for derivatives is refused; only a value, whose gradient nobody reads, gets zeros.
#[test]
fn a_suppressed_envelope_gradient_is_refused_never_zeroed_979() {
    let solution = InnerSolution {
        log_likelihood: -1.25,
        penalty_quadratic: 0.4,
        hessian_op: smooth(&Array2::eye(2)),
        beta: array![0.5, -0.25],
        penalty_coords: vec![PenaltyCoordinate::from_dense_root(Array2::eye(2))],
        penalty_logdet: logdet_rates(array![1.0e20], Array2::zeros((1, 1))),
        n_observations: 2,
        ..plain_solution()
    };
    let gradient = |mode| {
        reml_laml_evaluate(&solution, &[0.0], mode, None)
            .expect("the value is finite")
            .gradient_for_mode(mode, 1)
    };
    for mode in [EvalMode::ValueAndGradient, EvalMode::ValueGradientHessian] {
        let refusal = gradient(mode).expect_err("a withheld gradient is refused");
        assert!(refusal.contains("envelope-gradient tripwire"), "{mode:?}: {refusal}");
    }
    assert_eq!(gradient(EvalMode::ValueOnly).expect("a placeholder"), Array1::<f64>::zeros(1));
}

// The outer gradient and Hessian.

fn sparse_operator(h: &Array2<f64>, with_hessian: bool) -> SparseCholeskyOperator {
    let h_sparse = gam_test_support::dense_to_upper_csc(h);
    let factor = Arc::new(gam_linalg::sparse_exact::factorize_sparse_spd(&h_sparse).unwrap());
    let op = SparseCholeskyOperator::new(factor, 0.0, h.nrows());
    if with_hessian {
        op.with_hessian(Arc::new(h_sparse))
    } else {
        op
    }
}

/// The outer Hessian of `solution`, assembled as the criterion assembles it.
fn assembled_outer_hessian(
    solution: &InnerSolution<'_>,
    lambdas: &[f64],
) -> Result<Array2<f64>, RemlLamlError> {
    let curvature_lambdas: Vec<f64> =
        lambdas.iter().map(|&lambda| rho_curvature_lambda(solution, lambda)).collect();
    let profiled = solution.profiled_scale()?;
    let first = OuterFirstOrder::new(solution, lambdas, &curvature_lambdas, profiled.as_ref())?;
    compute_outer_hessian(&first, None)
}

/// The outer Hessian by its definition: every drift a dense matrix, every trace and solve on its
/// own. The kernel of a penalty subspace must drop nothing the fixture's drifts reach.
fn outer_hessian_by_definition(solution: &InnerSolution<'_>, lambdas: &[f64]) -> Array2<f64> {
    let hop = &*solution.hessian_op;
    let response = solution.mode_response_operator();
    let correct = |drifts: Result<Vec<Option<DriftDerivResult>>, String>| {
        drifts.unwrap().pop().flatten().map_or_else(
            || Array2::zeros((hop.dim(), hop.dim())),
            |drift| drift.into_operator().to_dense(),
        )
    };
    let kernel = solution
        .penalty_subspace_trace
        .as_deref()
        .map(|kernel| kernel.u_s.dot(&kernel.h_proj_inverse).dot(&kernel.u_s.t()));
    let trace = |drift: &Array2<f64>| match &kernel {
        Some(kernel) => kernel.dot(drift).diag().sum(),
        None => hop.trace_logdet_gradient(drift),
    };
    let cross = |left: &Array2<f64>, right: &Array2<f64>| match &kernel {
        Some(kernel) => -kernel.dot(left).dot(&kernel.dot(right)).diag().sum(),
        None => hop.trace_logdet_hessian_cross(left, right),
    };

    let k = lambdas.len();
    let total = k + solution.ext_coords.len();
    let (mut a, mut g, mut frozen) = (Vec::new(), Vec::new(), Vec::new());
    for (penalty, &lambda) in solution.penalty_coords.iter().zip(lambdas) {
        let matrix = penalty.scaled_dense_matrix(lambda);
        g.push(matrix.dot(&solution.beta));
        a.push(0.5 * solution.beta.dot(&g[g.len() - 1]));
        frozen.push(matrix * solution.rho_curvature_scale);
    }
    for coord in &solution.ext_coords {
        a.push(coord.a);
        g.push(coord.g.clone());
        frozen.push(
            hyper_coord_total_drift_result(&coord.drift, None, hop.dim())
                .into_operator()
                .to_dense(),
        );
    }
    let rho_scale = |index: usize| if index < k { solution.rho_curvature_scale } else { 1.0 };
    let v: Vec<Array1<f64>> =
        g.iter().enumerate().map(|(i, g)| response.solve(&(g * rho_scale(i)))).collect();
    let moving: Vec<Array2<f64>> = frozen
        .iter()
        .zip(&v)
        .map(|(frozen, v)| {
            frozen + &correct(solution.deriv_provider.first(std::slice::from_ref(v)))
        })
        .collect();

    let mut hessian = Array2::<f64>::zeros((total, total));
    for i in 0..total {
        for j in 0..total {
            let pair = match (i.min(j), i.max(j)) {
                (row, column) if column < k => HyperCoordPair {
                    a: if i == j { a[i] } else { 0.0 },
                    g: if i == j { &g[i] * rho_scale(i) } else { Array1::zeros(hop.dim()) },
                    b_mat: if i == j { frozen[i].clone() } else { Array2::zeros((0, 0)) },
                    b_operator: None,
                    ld_s: solution.penalty_logdet.second.as_ref().unwrap()[[row, column]],
                },
                (row, column) if row < k => {
                    solution.rho_ext_pair_fn.as_ref().unwrap()(row, column - k).unwrap()
                }
                (row, column) => {
                    solution.ext_coord_pair_fn.as_ref().unwrap()(row - k, column - k).unwrap()
                }
            };
            let rhs = moving[j].dot(&v[i]) + frozen[i].dot(&v[j]) - &pair.g;
            let second = correct(solution.deriv_provider.second(&[(
                v[i].clone(),
                v[j].clone(),
                response.solve(&rhs),
            )]));
            let second_drift = match (&pair.b_operator, pair.b_mat.nrows()) {
                (Some(operator), _) => second + operator.to_dense(),
                (None, 0) => second,
                (None, _) => second + &pair.b_mat,
            };
            let data_fit = match solution.dispersion {
                DispersionHandling::ProfiledGaussian => {
                    let profile = solution.profiled_scale().unwrap().unwrap();
                    profile.data_fit_second_rate(a[i], a[j], pair.a - g[i].dot(&v[j]))
                }
                DispersionHandling::Fixed { .. } => pair.a - g[i].dot(&v[j]),
            };
            hessian[[i, j]] = data_fit
                + 0.5 * (trace(&second_drift) + cross(&moving[i], &moving[j]) - pair.ld_s);
        }
    }
    hessian
}

fn assert_outer_hessian_matches_its_definition(
    solution: &InnerSolution<'_>,
    lambdas: &[f64],
    tolerance: f64,
) -> Array2<f64> {
    let assembled = assembled_outer_hessian(solution, lambdas).expect("outer Hessian");
    let expected = outer_hessian_by_definition(solution, lambdas);
    assert_eq!(assembled.dim(), expected.dim());
    for ((row, col), &want) in expected.indexed_iter() {
        assert_relative_eq!(
            assembled[[row, col]],
            want,
            epsilon = tolerance,
            max_relative = tolerance
        );
    }
    assembled
}

/// Each pair of ψ coordinates has its own scale, so that a transposed or shifted one shows, and
/// its drift is a meaningful share of the ψ diagonal.
fn psi_pair(p: usize, i: usize, j: usize) -> HyperCoordPair {
    let scale = [1.0_f64, -0.6, 0.45][i + j];
    HyperCoordPair {
        a: 0.09 * scale,
        g: wave(p, 0.16, 0.4) * scale,
        b_mat: banded(p, 0.85, -0.005, 0.3) * scale,
        b_operator: None,
        ld_s: -0.05 * scale,
    }
}

/// A solution with every part an outer Hessian reads: the penalties, the curvature corrections of a
/// one-predictor GLM and one ψ coordinate per scale. The numbers are made up.
fn made_up_solution(
    hessian_op: Arc<dyn HessianFactorization>,
    penalty_coords: Vec<PenaltyCoordinate>,
    scales: &[f64],
) -> InnerSolution<'static> {
    let (p, k) = (hessian_op.dim(), penalty_coords.len());
    let x = Array2::from_shape_fn((p + 1, p), |(i, j)| ((i * p + j) as f64 * 0.9).cos());
    let psi = |&scale: &f64| HyperCoord {
        a: -0.21 * scale,
        g: wave(p, 0.42, 1.1) * scale,
        drift: HyperCoordDrift::from_operator(Arc::new(DenseMatrixHyperOperator {
            matrix: banded(p, 0.45, -0.1, -0.15) * scale,
        })),
        ld_s: 0.07 * scale,
        b_depends_on_beta: false,
    };
    InnerSolution {
        log_likelihood: -2.3,
        penalty_quadratic: 0.6,
        hessian_op,
        beta: wave(p, 0.6, 0.7),
        penalty_coords,
        penalty_logdet: logdet_rates(wave(k, 0.4, 1.3), banded(k, 0.13, -0.04, 0.02)),
        deriv_provider: Arc::new(SinglePredictorGlmDerivatives {
            c_array: wave(p + 1, 0.3, 2.1),
            d_array: Some(wave(p + 1, 0.2, 1.7)),
            x_transformed: dense_design(x),
            mode_response_rhs: None,
        }),
        n_observations: p + 1,
        dispersion: LAPLACE,
        ext_coords: scales.iter().map(psi).collect(),
        ext_coord_pair_fn: Some(Arc::new(move |i, j| Ok(psi_pair(p, i, j)))),
        rho_ext_pair_fn: Some(Arc::new(move |rho, _| {
            let scale = 1.0 + rho as f64;
            Ok(HyperCoordPair {
                a: -0.14 * scale,
                g: wave(p, 0.22, 0.9) * scale,
                b_mat: banded(p, 0.05, 0.001, -0.02) * scale,
                b_operator: None,
                ld_s: 0.04,
            })
        })),
        ..plain_solution()
    }
}

/// A nearly singular spectrum, a Cholesky factor, and a kernel of two directions that the
/// penalties and the ψ drift leave.
#[test]
fn the_outer_hessian_matches_its_definition() {
    let lambdas = [0.2_f64.exp(), (-0.1_f64).exp()];
    let firm = array![[1.3, 0.2], [0.2, 2.1]];
    for hessian_op in [
        smooth(&Array2::from_diag(&array![1.0e-7, 2.7])),
        factor_joint_hessian(&firm, PseudoLogdetMode::PositiveDefinite).unwrap(),
    ] {
        let ridge = PenaltyCoordinate::from_dense_root(array![[1.2, 0.1], [0.0, 0.8]]);
        let solution = made_up_solution(hessian_op, vec![ridge], &[1.0]);
        assert_outer_hessian_matches_its_definition(&solution, &lambdas[..1], 1e-10);
    }

    let penalties = [array![[0.7, 0.3, 0.6, 0.0]], array![[0.2, 0.5, 0.0, 0.4]]];
    let mut solution = made_up_solution(
        smooth(&banded(4, 3.0, 2.0, 0.1)),
        penalties.map(PenaltyCoordinate::from_dense_root).to_vec(),
        &[1.0],
    );
    // The kernel inverts the leading `[[3, 0.1], [0.1, 5]]`.
    solution.penalty_subspace_trace = Some(Arc::new(PenaltySubspaceTrace {
        dropped_basis: Array2::zeros((4, 0)),
        dropped_eigenvalues: Array1::zeros(0),
        u_s: Array2::<f64>::eye(4).slice(ndarray::s![.., ..2]).to_owned(),
        h_proj_inverse: array![[5.0, -0.1], [-0.1, 3.0]] / (3.0_f64 * 5.0 - 0.1 * 0.1),
        logdet_correction: 0.0,
    }));
    assert_outer_hessian_matches_its_definition(&solution, &lambdas, 1e-10);
}

/// #740: ψψ pairs read from the direction-contracted hook give the outer Hessian of the pairs. A ψψ
/// block without a source, or with one that fails, is refused and not left at zero.
#[test]
fn the_contracted_psi_hook_gives_the_outer_hessian_of_its_pairs_740() {
    let ridge = PenaltyCoordinate::from_dense_root(array![[1.2, 0.1], [0.0, 0.8]]);
    let hessian_op = smooth(&array![[1.3, 0.2], [0.2, 2.1]]);
    let mut solution = made_up_solution(hessian_op, vec![ridge], &[1.0, -0.7]);
    let lambdas = [0.2_f64.exp()];
    let by_pair = assert_outer_hessian_matches_its_definition(&solution, &lambdas, 1e-11);

    solution.ext_coord_pair_fn = None;
    let refusal = assembled_outer_hessian(&solution, &lambdas).unwrap_err().to_string();
    assert!(refusal.contains("pair callbacks"), "{refusal}");
    solution.contracted_psi_second_order = Some(Arc::new(|alpha: &[f64]| {
        let mut contracted = ContractedPsiSecondOrder {
            objective: Array1::zeros(2),
            score: Array2::zeros((2, 2)),
            hessian: Vec::new(),
            ld_s: Array1::zeros(2),
        };
        for i in 0..2 {
            let mut drift = Array2::<f64>::zeros((2, 2));
            for (j, &weight) in alpha.iter().enumerate() {
                let pair = psi_pair(2, i, j);
                contracted.objective[i] += weight * pair.a;
                contracted.score.row_mut(i).scaled_add(weight, &pair.g);
                contracted.ld_s[i] += weight * pair.ld_s;
                drift.scaled_add(weight, &pair.b_mat);
            }
            contracted.hessian.push(DriftDerivResult::Dense(drift));
        }
        Ok(Some(contracted))
    }));
    let by_hook = assembled_outer_hessian(&solution, &lambdas).unwrap();
    for (&hook, &pair) in by_hook.iter().zip(&by_pair) {
        assert_relative_eq!(hook, pair, epsilon = 1e-12, max_relative = 1e-12);
    }

    solution.contracted_psi_second_order = None;
    solution.ext_coord_pair_fn = Some(Arc::new(|i, j| Err(format!("no pair ({i}, {j})"))));
    let refusal = assembled_outer_hessian(&solution, &lambdas).unwrap_err().to_string();
    assert!(refusal.starts_with("no pair"), "{refusal}");
}

/// A Gaussian penalty confined to a coefficient block stays its root wherever the backend
/// contracts roots, beside a full-width penalty and a narrow ψ drift. The coefficients span
/// two column blocks of the factored backends, and the narrow drift lies across their border.
#[test]
fn the_profiled_gaussian_outer_hessian_matches_its_definition_on_every_backend() {
    let dim = SparseCholeskyOperator::OPERATOR_SOLVE_CHUNK + 6;
    let h = banded(dim, 2.4, 0.03, 0.4);
    let wide =
        Array2::from_shape_fn((3, dim), |(row, col)| 0.3 * ((row + 1) as f64 * col as f64).sin());
    let coords = vec![
        PenaltyCoordinate::from_dense_root(wide),
        PenaltyCoordinate::from_block_root(Array2::eye(20) * 0.9, 50, 70, dim),
    ];
    let mut solution = InnerSolution {
        deriv_provider: plain_solution().deriv_provider,
        n_observations: 320_000,
        nullspace_dim: 1.0,
        dispersion: DispersionHandling::ProfiledGaussian,
        ..made_up_solution(smooth(&h), coords, &[1.0])
    };
    solution.ext_coords[0].drift = HyperCoordDrift::from_operator(Arc::new(BlockLocalDrift {
        local: banded(8, 0.45, -0.01, -0.15),
        start: 60,
        end: 68,
        total_dim: dim,
    }));
    let lambdas = [0.2_f64.exp(), (-0.4_f64).exp()];
    assert_outer_hessian_matches_its_definition(&solution, &lambdas, 1e-10);
    solution.hessian_op = factor_joint_hessian(&h, PseudoLogdetMode::PositiveDefinite).unwrap();
    assert_outer_hessian_matches_its_definition(&solution, &lambdas, 1e-10);
    solution.hessian_op = Arc::new(sparse_operator(&h, true));
    assert_outer_hessian_matches_its_definition(&solution, &lambdas, 1e-10);
}

/// The profiled Gaussian gradient is the slope of its value up to `λ = e²⁴`. The true gradient
/// falls like `1/λ` there, so the bound is absolute: #2454 was a gap of `5e-8·λ`, which is lost in
/// any comparison near `ρ = 0` and is `2e-5` from `ρ = 6` on.
#[test]
fn the_gaussian_gradient_is_the_slope_of_its_value_up_the_smoothing_ladder_2454() {
    let fit = SmallGaussian::new();
    let read = |rho: &[f64], mode: EvalMode| {
        reml_laml_evaluate(&fit.at(rho, fit.mode(rho)), rho, mode, None).expect("a finite value")
    };
    for r in [0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0] {
        let gradient = read(&[r, r], EvalMode::ValueAndGradient).gradient.expect("a gradient");
        let along = [
            richardson(&|t| read(&[r + t, r], EvalMode::ValueOnly).cost, 1.0e-2),
            richardson(&|t| read(&[r, r + t], EvalMode::ValueOnly).cost, 1.0e-2),
        ];
        for (found, (slope, bar)) in gradient.iter().zip(along) {
            assert!((found - slope).abs() <= bar + 1.0e-9, "ρ = {r}: {found} against {slope}");
        }
    }
}

/// #200: a Hessian handed over as `s·(H + λS)` with the correction `−p·ln s` is priced and
/// differentiated as `H + λS`.
#[test]
fn a_scaled_curvature_is_priced_and_differentiated_as_the_unscaled_one_200() {
    let rho = 0.3_f64;
    let lambda = rho.exp();
    let curvature = array![[3.0 + lambda, 0.5], [0.5, 5.0 + lambda]];
    let determinant = (3.0 + lambda) * (5.0 + lambda) - 0.25;
    for scale in [1.0_f64, 2.0] {
        let solution = InnerSolution {
            hessian_op: smooth(&(&curvature * scale)),
            beta: Array1::zeros(2),
            penalty_coords: vec![PenaltyCoordinate::from_dense_root(Array2::eye(2))],
            penalty_logdet: logdet_rates(array![2.0], Array2::zeros((1, 1))),
            hessian_logdet_correction: -2.0 * scale.ln(),
            rho_curvature_scale: scale,
            n_observations: 10,
            dispersion: DispersionHandling::Fixed {
                phi: 1.0,
                include_logdet_h: true,
                include_logdet_s: false,
            },
            ..plain_solution()
        };
        let read = reml_laml_evaluate(&solution, &[rho], EvalMode::ValueAndGradient, None)
            .expect("a finite criterion");
        let slope = 0.5 * lambda * (8.0 + 2.0 * lambda) / determinant;
        assert_relative_eq!(read.cost, 0.5 * determinant.ln(), max_relative = 1e-12);
        assert_relative_eq!(read.gradient.expect("a gradient")[0], slope, max_relative = 1e-12);
    }
}

#[test]
fn the_criterion_subtracts_the_jeffreys_term() {
    let solution = InnerSolution {
        hessian_op: smooth(&Array2::eye(2)),
        beta: Array1::zeros(2),
        firth: Some(ExactJeffreysTerm::value_only(-1.7)),
        n_observations: 3,
        dispersion: LAPLACE,
        ..plain_solution()
    };
    let result = reml_laml_evaluate(&solution, &[], EvalMode::ValueOnly, None).unwrap();
    assert_relative_eq!(result.cost, 1.7, epsilon = 1e-12);
}

/// A row kernel that contracts `F` answers every pair in one pass. It is handed the factor of a
/// Cholesky-priced Hessian as it is that of a spectrum, and no pair's drift is formed.
#[test]
fn a_cholesky_factor_reaches_the_row_kernel_that_contracts_it() {
    struct RowKernel;
    impl HessianDerivativeProvider for RowKernel {
        fn has_corrections(&self) -> bool {
            true
        }

        fn first(
            &self,
            responses: &[Array1<f64>],
        ) -> Result<Vec<Option<DriftDerivResult>>, String> {
            DiagonalDrift(1.0).first(responses)
        }

        fn second(&self, pairs: &[PairResponse]) -> Result<Vec<Option<DriftDerivResult>>, String> {
            Err(format!("the drifts of {} pairs were formed", pairs.len()))
        }

        fn second_traces(
            &self,
            factor: &Array2<f64>,
            pairs: &[PairResponse],
        ) -> Result<Option<Vec<f64>>, String> {
            let kernel = factor.dot(&factor.t());
            Ok(Some(pairs.iter().map(|(_, _, u)| kernel.diag().dot(u)).collect()))
        }
    }
    let hessian = array![[3.0, 1.0], [1.0, 5.0]];
    let entry = |operator: Arc<dyn HessianFactorization>| {
        let mut solution = drifting_solution([1.0, 1.0], Arc::new(RowKernel));
        solution.hessian_op = operator;
        assembled_outer_hessian(&solution, &[1.3]).unwrap()[[0, 0]]
    };
    let mode = PseudoLogdetMode::PositiveDefinite;
    let spectral = DenseSpectralOperator::from_symmetric_with_mode(&hessian, mode).unwrap();
    let cholesky = factor_joint_hessian(&hessian, mode).unwrap();
    assert_relative_eq!(entry(cholesky), entry(Arc::new(spectral)), max_relative = 1e-13);
}

// The factored backends against the dense one.

/// A random-effect-shaped Hessian: a structurally diagonal level block `[0, 4)` coupled to two
/// dense fixed-effect columns `[4, 6)`.
fn random_effect_hessian() -> Array2<f64> {
    array![
        [3.0, 0.0, 0.0, 0.0, 1.0, 0.4],
        [0.0, 2.5, 0.0, 0.0, 1.0, -0.3],
        [0.0, 0.0, 4.0, 0.0, 1.0, 0.7],
        [0.0, 0.0, 0.0, 1.5, 1.0, 0.1],
        [1.0, 1.0, 1.0, 1.0, 6.0, 0.9],
        [0.4, -0.3, 0.7, 0.1, 0.9, 3.0],
    ]
}

/// A penalty root on the levels, one nonzero a row and so with a diagonal Gram, and one across the
/// two fixed columns with a full Gram.
fn level_and_fixed_roots() -> [Array2<f64>; 2] {
    [
        array![
            [0.0, 1.3, 0.0, 0.0],
            [0.7, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 2.0],
            [0.0, 0.0, 0.9, 0.0],
        ],
        array![[0.6, -0.4], [0.2, 0.9], [1.1, 0.3]],
    ]
}

/// `RᵀR` in its place among `p` coefficients.
fn embedded(p: usize, root: &Array2<f64>, start: usize) -> Array2<f64> {
    PenaltyCoordinate::from_block_root(root.clone(), start, start + root.ncols(), p)
        .scaled_dense_matrix(1.0)
}

fn assert_close(found: f64, expected: f64) {
    assert_relative_eq!(found, expected, epsilon = 1e-12, max_relative = 1e-12);
}

#[test]
fn the_selected_inverse_gives_the_traces_of_block_roots() {
    let h = random_effect_hessian();
    let h_sparse = gam_test_support::dense_to_upper_csc(&h);
    let factor = Arc::new(gam_linalg::sparse_exact::factorize_sparse_spd(&h_sparse).unwrap());
    let selected = Arc::new(factor.selected_inverse().unwrap());
    let sparse = SparseCholeskyOperator::new(factor, 0.0, h.nrows()).with_takahashi(selected);
    let dense = DenseSpectralOperator::from_symmetric(&h).unwrap();
    let [levels, fixed] = level_and_fixed_roots();
    for (root, start, diagonal) in [(&levels, 0, true), (&fixed, 4, false)] {
        let gram = gam_problem::penalty_coordinate::penalty_root_gram_diagonal(root.view());
        assert_eq!(gram.is_some(), diagonal);
        let end = start + root.ncols();
        let expected = dense.solve_multi(&embedded(h.nrows(), root, start)).diag().sum();
        assert_close(sparse.trace_logdet_block_root(root.view(), start, end), expected);
        let block = root.t().dot(root);
        assert_close(sparse.trace_logdet_block_local(&block, 1.7, start, end), 1.7 * expected);
    }
}

/// #3294: the sparse Cholesky operator publishes the componentwise bound on its `log|H|` forward
/// error, `p·γ_(r+1)·Σ_i H_ii·(H⁻¹)_ii` with `r` the most entries in a row of `L`, so the
/// Newton-decrement verdict is taken on the sparse exact path as it is on the dense one. It never
/// exceeds the dense Cholesky bound, which charges every inner product at the full `p`.
#[test]
fn the_sparse_factor_publishes_its_logdet_forward_error_3294() {
    let h = random_effect_hessian();
    let p = h.nrows();
    let h_sparse = Arc::new(gam_test_support::dense_to_upper_csc(&h));
    let factor = Arc::new(gam_linalg::sparse_exact::factorize_sparse_spd(&h_sparse).unwrap());
    let inverse =
        gam_linalg::sparse_exact::solve_sparse_spdmulti(&factor, &Array2::eye(p)).unwrap();
    let row_length = factor.factor_max_row_nnz();
    assert!((1..=p).contains(&row_length));
    let expected = p as f64
        * gam_linalg::roundoff::accumulation_growth(row_length + 1)
        * (0..p).map(|i| h[[i, i]] * inverse[[i, i]]).sum::<f64>();

    let bare = || SparseCholeskyOperator::new(Arc::clone(&factor), 0.0, p);
    assert_eq!(bare().logdet_forward_error(), None, "without `H` there is no diagonal to scale by");
    let selected = Arc::new(factor.selected_inverse().unwrap());
    for operator in [bare(), bare().with_takahashi(selected)] {
        let stated = operator.with_hessian(Arc::clone(&h_sparse)).logdet_forward_error();
        assert_relative_eq!(stated.expect("a bound"), expected, max_relative = 1e-12);
    }
    let dense = DenseCholeskyOperator::from_positive_definite(&h).unwrap();
    let dense = dense.logdet_forward_error().expect("the dense factor states its bound");
    assert!(expected <= dense * (1.0 + 1e-12), "sparse {expected:e}, dense {dense:e}");
}

/// The cross trace of two block roots, by the Schur complement of a diagonal level block where it
/// applies, by rows otherwise, and by the default that writes both drifts out.
#[test]
fn the_cross_trace_of_block_roots_is_the_dense_one() {
    fn drift(root: &Array2<f64>, start: usize, scale: f64) -> BlockRootDrift<'_> {
        BlockRootDrift { root: root.view(), start, end: start + root.ncols(), scale }
    }
    let [levels, fixed] = level_and_fixed_roots();
    let some_levels = array![[0.0, 1.9], [0.4, 0.0], [0.0, 0.5]];
    let last_level = array![[1.4]];
    // The levels apart, two of them coupled, and a last level that nothing couples to.
    let h = random_effect_hessian();
    let mut coupled = h.clone();
    let mut isolated = h.clone();
    for (row, col) in [(0, 1), (1, 0)] {
        coupled[[row, col]] = 0.2;
    }
    for (row, col) in [(3, 4), (3, 5), (4, 3), (5, 3)] {
        isolated[[row, col]] = 0.0;
    }
    for (hessian, (root_a, start_a), (root_b, start_b), schur_applies) in [
        (&h, (&levels, 0), (&levels, 0), true),
        (&h, (&levels, 0), (&some_levels, 1), true),
        (&h, (&some_levels, 1), (&some_levels, 1), true),
        (&h, (&levels, 0), (&fixed, 4), false),
        (&coupled, (&levels, 0), (&some_levels, 1), false),
        (&isolated, (&last_level, 3), (&last_level, 3), true),
    ] {
        let dense = DenseSpectralOperator::from_symmetric(hessian).unwrap();
        let solved = |root, start| dense.solve_multi(&embedded(hessian.nrows(), root, start));
        let expected = solved(root_a, start_a).dot(&solved(root_b, start_b)).diag().sum();
        let (a, b) = (drift(root_a, start_a, 1.0), drift(root_b, start_b, 1.0));
        let sparse = sparse_operator(hessian, true);
        let h_sparse = gam_test_support::dense_to_upper_csc(hessian);
        let schur = DiagonalBlockSchur::plan(&h_sparse, &a, &b);
        assert_eq!(schur.is_some(), schur_applies);
        if let Some(schur) = schur {
            assert_close(schur.trace(&sparse), expected);
        }
        assert_close(sparse.trace_hinv_block_root_crosses_solving(&a, &[b])[0], expected);

        // The operators' own entry carries both scales and the sign.
        let (a, b) = (drift(root_a, start_a, 1.7), drift(root_b, start_b, 0.3));
        for op in [sparse, sparse_operator(hessian, false)] {
            assert_close(op.trace_logdet_hessian_cross_block_roots(a, b), -1.7 * 0.3 * expected);
        }
        let written_out = DenseCholeskyOperator::from_positive_definite(hessian).unwrap();
        assert!(!written_out.contracts_block_root_drifts());
        let cross = written_out.trace_logdet_hessian_cross_block_roots(a, b);
        assert_close(cross, -1.7 * 0.3 * expected);
    }
}

/// The pairs of many roots share their solves, and each has the trace it has alone.
#[test]
fn the_cross_traces_of_many_block_roots_are_those_of_each_pair() {
    let [levels, fixed] = level_and_fixed_roots();
    let some_levels = array![[0.0, 1.9], [0.4, 0.0], [0.0, 0.5]];
    let last_level = array![[1.4]];
    let held = [(levels, 0, 1.7), (some_levels, 1, 0.3), (fixed, 4, 2.1), (last_level, 3, 0.9)];
    let roots: Vec<BlockRootDrift<'_>> = held
        .iter()
        .map(|(root, start, scale)| BlockRootDrift {
            root: root.view(),
            start: *start,
            end: start + root.ncols(),
            scale: *scale,
        })
        .collect();
    let pairs: Vec<(usize, usize)> =
        (0..roots.len()).flat_map(|a| (0..roots.len()).map(move |b| (a, b))).collect();
    let h = random_effect_hessian();
    let dense = DenseCholeskyOperator::from_positive_definite(&h).unwrap();
    for op in [sparse_operator(&h, true), sparse_operator(&h, false)] {
        let together = op.trace_logdet_hessian_crosses_block_roots(&roots, &pairs);
        assert_eq!(together.len(), pairs.len());
        for (&(a, b), together) in pairs.iter().zip(together) {
            assert_close(together, op.trace_logdet_hessian_cross_block_roots(roots[a], roots[b]));
            let alone = dense.trace_logdet_hessian_cross_block_roots(roots[a], roots[b]);
            assert_close(together, alone);
        }
    }
}

/// Two blocks of levels, one coupled to the intercept alone and one to nine more columns. The rows of
/// the first are solved for only if a pair needs them, so no pair counts on another to share them.
#[test]
fn block_roots_share_solves_only_where_one_of_them_solves() {
    let mut h = Array2::<f64>::eye(50) * 100.0;
    let couplings = (0..40)
        .map(|level| (level, 40))
        .chain((0..18).map(|level| (20 + level, 41 + level % 9)))
        .chain((41..50).map(|column| (40, column)));
    for (i, j) in couplings {
        h[[i, j]] = 1.0;
        h[[j, i]] = 1.0;
    }
    let (levels, across) = (Array2::<f64>::eye(20), Array2::<f64>::ones((20, 2)));
    let at = |root: &'static str, start: usize| {
        let root = if root == "levels" { levels.view() } else { across.view() };
        BlockRootDrift { root, start, end: start + root.ncols(), scale: 1.0 }
    };
    let roots = [at("levels", 0), at("levels", 20), at("across", 40)];
    let nonzeros = [20, 20, 40];
    let op = sparse_operator(&h, true);
    let by_schur = |others: &[usize]| -> Vec<bool> {
        op.schur_plans(&roots, &nonzeros, 0, others).iter().map(Option::is_some).collect()
    };
    assert_eq!(by_schur(&[0, 1]), [true, true], "neither pays for the rows");
    assert_eq!(by_schur(&[0, 1, 2]), [false, false, false], "the third pays for them");
}

/// #2612: a Cholesky factor in place of the full eigendecomposition changes no value, solve or
/// trace. A saddle has no Laplace mode, and an asymmetric matrix is no Hessian; it refuses both.
#[test]
fn a_dense_cholesky_factor_gives_the_numbers_of_the_spectrum_2612() {
    let h = array![
        [6.0, 2.0, 1.0, 0.5],
        [2.0, 5.0, 1.5, 0.25],
        [1.0, 1.5, 4.0, 0.75],
        [0.5, 0.25, 0.75, 3.0],
    ];
    let mode = PseudoLogdetMode::PositiveDefinite;
    let spectral = DenseSpectralOperator::from_symmetric_with_mode(&h, mode).unwrap();
    let cholesky = factor_joint_hessian(&h, mode).unwrap();
    assert!(cholesky.as_exact_dense_spectral().is_none());
    assert_eq!((cholesky.dim(), cholesky.active_rank()), (4, 4));
    assert_close(cholesky.logdet(), spectral.logdet());
    let rhs = array![1.0, 2.0, 3.0, 4.0];
    for (&found, &expected) in cholesky.solve(&rhs).iter().zip(&spectral.solve(&rhs)) {
        assert_close(found, expected);
    }
    let drift = banded(4, 2.0, 0.4, 0.7);
    assert_close(cholesky.trace_logdet_gradient(&drift), spectral.trace_logdet_gradient(&drift));
    let drift = DenseMatrixHyperOperator { matrix: drift };
    assert_close(cholesky.trace_logdet_operator(&drift), spectral.trace_logdet_operator(&drift));

    for (matrix, reason) in [
        (array![[2.0, 0.5], [0.1, 2.0]], "not symmetric"),
        (array![[1.0, 0.0], [0.0, -1.0]], "LLT failed"),
    ] {
        let refusal = DenseCholeskyOperator::from_positive_definite(&matrix).err();
        let refusal = refusal.expect("no positive definite matrix");
        assert!(refusal.contains(reason), "{refusal}");
    }
}

// Drifts.

/// The curvature drift `D_βH[−v]` of a one-predictor GLM, whose `c` is `dW/dη`, is the slope of the
/// logistic `H(β) = Xᵀdiag(μ(1 − μ))X` along `−v`.
#[test]
fn the_glm_drift_is_the_slope_of_its_hessian() {
    let x = array![[1.0_f64, 0.2], [-0.4, 1.1], [0.7, -0.8]];
    let beta = array![0.35_f64, -0.2];
    let v = array![0.5_f64, -0.3];
    let mean = |beta: &Array1<f64>| x.dot(beta).mapv(|eta| 1.0 / (1.0 + (-eta).exp()));
    let hessian = |t: f64| {
        let weight = mean(&(&beta - &(&v * t))).mapv(|m| m * (1.0 - m));
        x.t().dot(&(&x * &weight.insert_axis(ndarray::Axis(1))))
    };
    let provider = SinglePredictorGlmDerivatives {
        c_array: mean(&beta).mapv(|m| m * (1.0 - m) * (1.0 - 2.0 * m)),
        d_array: None,
        x_transformed: dense_design(x.clone()),
        mode_response_rhs: None,
    };
    let drift = provider.first(std::slice::from_ref(&v)).unwrap().pop().flatten();
    let drift = drift.expect("the weights move").into_operator().to_dense();
    for (index, &entry) in drift.indexed_iter() {
        let (slope, bar) = richardson(&|t| hessian(t)[index], 1.0e-2);
        assert!((entry - slope).abs() <= bar, "{index:?}: {entry} against {slope} (bar {bar})");
    }
}

fn moving_penalty(
    lambda: f64,
    derivative: impl Into<crate::estimate::reml::HyperPenaltyDerivative>,
) -> std::sync::Arc<crate::estimate::reml::PenaltyMotion> {
    let derivative = derivative.into();
    let p = derivative.nrows();
    let motion = crate::estimate::reml::PenaltyMotion::new([(lambda, derivative)], p);
    std::sync::Arc::new(motion.expect("one square derivative and its strength"))
}

/// `S = AᵀA` with `A = [[1, 1], [0, t]]` and `A' = A`, so `S' = 2S`. At `w = (1, −1)/t` the
/// products are `Aw = (0, −1)` and `wᵀS'w = 2`, while `1 + t²` rounds to one and the matrix `S'`
/// has a zero there.
#[test]
fn a_moving_penalty_is_read_off_its_factors_where_it_is_small() {
    let t = 2.0_f64.powi(-30);
    let factor = std::sync::Arc::new(array![[1.0, 1.0], [0.0, t]]);
    let local = gam_terms::basis::PenaltyPsiDerivative {
        matrix: factor.t().dot(&*factor) * 2.0,
        factors: vec![(factor.clone(), factor)],
    };
    let derivative = crate::estimate::reml::HyperPenaltyDerivative::from_embedded(local, 0..2, 2);
    let penalty = moving_penalty(3.0, derivative);
    let w = array![1.0 / t, -1.0 / t];
    assert_eq!(w.dot(&penalty.total.dot(&w)), 0.0);
    assert_eq!(penalty.at(&w), (3.0, array![0.0, -6.0 * t]));

    let design = gam_linalg::matrix::DenseDesignMatrix::from(Array2::<f64>::zeros((1, 2)));
    let drift = DesignDriftOperator {
        x: std::sync::Arc::new(gam_linalg::matrix::DesignMatrix::Dense(design)),
        moved: Vec::new(),
        cross: None,
        curvature: None,
        penalty: Some(penalty),
    };
    let w = w.insert_axis(ndarray::Axis(1));
    assert_eq!(drift.trace_projected_factor(&w), 6.0);
    assert_eq!(drift.projected_matrix(&w), array![[6.0]]);
}

/// `Fᵀ B_τ F` by row chunks, streamed and from the shared `XF`, against the
/// column products `B_τ F`; and the cached trace against the matrix's.
fn assert_design_drift_projections_agree(
    op: &DesignDriftOperator,
    factor: &Array2<f64>,
    column_products: &Array2<f64>,
    band: f64,
    cache: &ProjectedFactorCache,
) {
    let want = factor.t().dot(column_products);
    for got in [op.projected_matrix(factor), op.projected_matrix_cached(factor, cache)] {
        for (index, &value) in got.indexed_iter() {
            assert!((value - want[index]).abs() <= band, "projected entry {index:?}");
        }
    }
    for trace in [
        op.trace_projected_factor(factor),
        op.trace_projected_factor_cached(factor, cache),
    ] {
        assert!((trace - want.diag().sum()).abs() <= band);
    }
}

/// A drift through derivatives of the design equals the matrix written out from their dense rows,
/// by columns and by row chunks. The derivatives are a dense one and implicit ones of a term
/// spanning global columns 1..4 of 5 (#2735): the design alone, one moving derivative of either
/// kind, a pair with its mixed second derivative, and a derivative paired with itself. The cases
/// share a cache, so products kept for one must not reach another.
#[test]
fn a_design_drift_is_the_matrix_written_out_2735() {
    use crate::estimate::reml::HyperDesignDerivative;
    use gam_linalg::matrix::SignedWeightsArc;
    use gam_problem::PsiDerivative;

    let (n, n_knots, n_axes, p, rank) = (7usize, 3usize, 2usize, 5usize, 3usize);
    let pairs = n * n_knots;
    let around = |len: usize, base: f64, size: f64, rate: f64| wave(len, size, rate) + base;
    let implicit = Arc::new(gam_terms::basis::ImplicitDesignPsiDerivative::new(
        around(pairs, 0.5, 0.2, 0.9),
        around(pairs, 0.1, 0.8, 0.61),
        around(pairs, -0.2, 0.5, 0.47),
        Array2::from_shape_fn((pairs, n_axes), |(k, a)| 0.3 + ((2 * k + a) as f64 * 0.37).sin()),
        None,
        None,
        n,
        n_knots,
        0,
        n_axes,
    ));
    let derivative = |which: PsiDerivative| {
        Arc::new(HyperDesignDerivative::from_operator(implicit.clone(), which, n_axes, 1..4, p))
    };
    let dense = Arc::new(HyperDesignDerivative::from(Array2::from_shape_fn((n, p), |(i, j)| {
        ((i + 2 * j) as f64 * 0.23).cos() - 0.05 * i as f64
    })));
    let weights =
        |base: f64, size: f64, rate: f64| SignedWeightsArc::from_array(around(n, base, size, rate));
    let x = Array2::from_shape_fn((n, p), |(i, j)| ((i * p + j) as f64 * 0.43).cos());
    let design = Arc::new(dense_design(x.clone()));
    let penalty = banded(p, 0.2, 0.01, 0.03);
    let factor = Array2::from_shape_fn((p, rank), |(i, k)| ((i * rank + k) as f64 * 0.31).sin());
    let curvature = weights(0.0, 0.3, 1.1);
    let cross_weights = weights(0.6, 0.2, 0.9);
    // `LᵀWR + RᵀWL`.
    let gram = |left: &Array2<f64>, w: &Array1<f64>, right: &Array2<f64>| {
        let half = left.t().dot(&(right * &w.view().insert_axis(ndarray::Axis(1))));
        &half + &half.t()
    };

    let (first, second) = (PsiDerivative::First(0), PsiDerivative::First(1));
    let moving = || Some(weights(0.8, 0.1, 0.5));
    let mixed = vec![
        (derivative(PsiDerivative::First(0)), Some(weights(-0.1, 0.3, 0.7))),
        (derivative(PsiDerivative::First(1)), Some(weights(0.2, 0.4, 0.3))),
        (derivative(PsiDerivative::Second(0, 1)), moving()),
    ];
    let square = vec![
        (derivative(PsiDerivative::First(1)), None),
        (derivative(PsiDerivative::Second(1, 1)), moving()),
    ];
    let cache = ProjectedFactorCache::default();
    for (name, moved, cross) in [
        ("design alone", Vec::new(), None),
        ("dense", vec![(dense, moving())], None),
        ("first axis", vec![(derivative(first), moving())], None),
        ("second axis", vec![(derivative(second), moving())], None),
        ("mixed", mixed, Some((0, 1))),
        ("square", square, Some((0, 0))),
    ] {
        let mut want = &penalty + &(gram(&x, &curvature, &x) * 0.5);
        for (moving, w) in &moved {
            if let Some(w) = w {
                want += &gram(&moving.materialize(), w, &x);
            }
        }
        if let Some((a, b)) = cross {
            let (left, right) = (moved[a].0.materialize(), moved[b].0.materialize());
            want += &gram(&left, &cross_weights, &right);
        }
        let op = DesignDriftOperator {
            x: Arc::clone(&design),
            moved,
            cross: cross.map(|(a, b)| (a, b, cross_weights.clone())),
            curvature: Some(curvature.clone()),
            penalty: Some(moving_penalty(1.0, penalty.clone())),
        };
        // Both sides accumulate a few hundred rounded products.
        let scale = want.iter().fold(1.0_f64, |acc, value| acc.max(value.abs()));
        let band = 1.0e3 * f64::EPSILON * scale;
        for got in [op.mul_mat(&Array2::eye(p)), op.to_dense()] {
            for (index, &value) in got.indexed_iter() {
                assert!((value - want[index]).abs() <= band, "{name}, entry {index:?}");
            }
        }
        let columns = want.dot(&factor);
        assert_design_drift_projections_agree(&op, &factor, &columns, band, &cache);
    }
}

// Modes on active constraints, and modes at a fold.

/// gam#2765: a row that holds with equality at the unconstrained mode carries a zero multiplier.
/// Listing it in the active set describes the same fit, so the criterion does not move: it did by
/// 1.7 on the fit that showed it, when a solver recorded six tight rows and then five.
#[test]
fn the_criterion_does_not_see_an_active_row_without_a_multiplier_2765() {
    let fit = SmallGaussian::new();
    let rho = [0.4, -0.3];
    let evaluate = |active: Option<Array2<f64>>| {
        let block = |a| Arc::new(ActiveLinearConstraintBlock { a, sources: None });
        let solution = InnerSolution {
            dispersion: LAPLACE,
            active_constraints: active.map(block),
            ..fit.at(&rho, fit.mode(&rho))
        };
        reml_laml_evaluate(&solution, &rho, EvalMode::ValueOnly, None).expect("a value").cost
    };
    let free = evaluate(None);
    for row in [[1.0_f64, 0.0, 0.0], [0.6, 0.8, 0.0], [0.0, 0.0, 1.0]] {
        let listed = evaluate(Some(Array2::from(vec![row])));
        assert!((listed - free).abs() <= 1.0e-9, "{row:?}: {listed} against {free}");
    }
}

/// gam#2765: a face mode's response is the exact inverse of its tangent curvature, and it names the
/// span it inverts, so the mode is graded for a fold on the spectrum it was solved with. The
/// second tangent eigenvalue is `1e-9`, below the `√ε·p` floor a smoothed spectrum divides by, so
/// a floored inverse misses the closed form by orders of magnitude.
#[test]
fn a_face_mode_response_inverts_the_exact_tangent_curvature_2765() {
    let z = array![[1.0, 0.0], [0.0, 0.6], [0.0, 0.8]];
    let (stiff, soft) = (2.0, 1.0e-9);
    let normal = array![0.0, 0.8, -0.6];
    let mut m_true = Array2::<f64>::zeros((3, 3));
    for i in 0..3 {
        for j in 0..3 {
            m_true[[i, j]] = stiff * z[[i, 0]] * z[[j, 0]]
                + soft * z[[i, 1]] * z[[j, 1]]
                + 5.0 * normal[i] * normal[j];
        }
    }
    let op = FaceModeResponse::on_tangent(&z, &m_true, 1.0).expect("a resolved tangent minimum");
    assert_eq!(op.active_rank(), 2);
    let rhs = array![0.7, -1.1, 0.4];
    let along = z.t().dot(&rhs);
    let exact = &z.column(0) * (along[0] / stiff) + &z.column(1) * (along[1] / soft);
    let solved = op.solve(&rhs);
    let stacked = op.solve_multi(&rhs.clone().insert_axis(ndarray::Axis(1)));
    let span = op.inverted_span().expect("a face with a tangent names its span");
    let coordinates = span.basis.t().dot(&rhs) / &Array1::from(span.eigenvalues.clone());
    let through_span = span.basis.dot(&coordinates);
    // `m_true` is assembled at scale 5, so its `1e-9` eigenvalue carries `5ε/1e-9` relative error.
    for i in 0..3 {
        assert_relative_eq!(solved[i], exact[i], max_relative = 1e-5);
        assert_relative_eq!(stacked[[i, 0]], solved[i], max_relative = 1e-12);
        assert_relative_eq!(through_span[i], exact[i], max_relative = 1e-5);
    }
}

/// One heavily smoothed direction of the face must not hide a soft one from the mode response, as
/// `p·ε·‖M‖ = 6.7e-4` does here: the tangent block is well conditioned once its diagonal is scaled
/// away.
#[test]
fn stiffness_within_the_face_leaves_a_soft_tangent_resolved() {
    let z = array![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]];
    let (stiff, soft, coupling) = (1.0e12, 1.0e-6, 500.0);
    let m_true = array![[stiff, coupling, 3.0], [coupling, soft, 0.0], [3.0, 0.0, 4.0]];
    let response = FaceModeResponse::on_tangent(&z, &m_true, 1.0).expect("a tangent minimum");
    assert!(response.unresolved_tangent().is_none());
    let span = response.inverted_span().expect("a face with a tangent names its span");
    let fold = grade_inner_mode_fold(&span, 1.0, None).expect("a graded span");
    assert!(fold.is_valid(), "{fold}");
    let rhs = array![7.0e11, 0.3, 5.0];
    let determinant = stiff * soft - coupling * coupling;
    let exact = array![
        (soft * rhs[0] - coupling * rhs[1]) / determinant,
        (stiff * rhs[1] - coupling * rhs[0]) / determinant,
        0.0
    ];
    let solved = response.solve(&rhs);
    let stacked = response.solve_multi(&rhs.clone().insert_axis(ndarray::Axis(1)));
    for i in 0..3 {
        assert_relative_eq!(solved[i], exact[i], max_relative = 1e-12);
        assert_relative_eq!(stacked[[i, 0]], exact[i], max_relative = 1e-12);
    }
}

/// A stiff direction normal to the face rounds `ZᵀMZ` at its own scale. An exact
/// zero on the face then comes back as noise of either sign, which is neither a
/// saddle nor a curvature to divide by.
#[test]
fn stiffness_normal_to_the_face_leaves_a_tangent_zero_unresolved() {
    for seed in 1..40 {
        let v = Array1::from_shape_fn(6, |i| ((seed * 7 + i * 3) as f64 * 0.61).sin() + 0.1);
        let rotation = reflection(&v);
        let spectrum = array![1e8, 0.0, 0.2, 0.5, 0.8, 1.0];
        let hessian = (&rotation * &spectrum).dot(&rotation.t());
        let tangent = rotation.slice(ndarray::s![.., 1..]).to_owned();
        let response = FaceModeResponse::on_tangent(&tangent, &hessian, 1.0)
            .expect("a tangent zero is not a saddle");
        let null_response = response.solve(&rotation.column(1).to_owned());
        assert!(
            null_response.iter().all(|value| value.abs() < 1e-5),
            "seed {seed}: the unresolved direction answered with {null_response:?}"
        );
        let unresolved = response.unresolved_tangent().expect("one direction is left out");
        let exposed = |rhs: &Array1<f64>| unresolved.exposed_by(rhs, &response.solve(rhs));
        let (flat, pull) = (hessian.dot(&v), rotation.column(1).to_owned());
        assert!(exposed(&flat).is_none(), "seed {seed}");
        // The stiff normal component of `flat` must not hide a unit pull along the zero.
        for rhs in [&flat + &pull, pull] {
            let fold = exposed(&rhs).expect("a right-hand side along the unresolved direction");
            assert!(!fold.is_valid(), "seed {seed}: {fold}");
        }
    }
}

/// A constrained point whose tangent curvature is resolved below zero is a saddle of its face, not
/// a mode, and is refused with the typed fold verdict. A smoothed spectrum reads the same direction
/// as a small positive curvature and lets it through.
#[test]
fn a_saddle_on_the_active_face_is_refused_as_a_fold_2765() {
    let z = array![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]];
    let saddle = Array2::from_diag(&array![1.0, -0.25, 3.0]);
    let refusal = FaceModeResponse::on_tangent(&z, &saddle, 1.0)
        .err()
        .expect("a negative tangent curvature has no Laplace mode");
    let RemlLamlError::InnerModeFold(fold) = refusal else {
        panic!("the refusal must be the typed fold, got: {refusal}");
    };
    assert_relative_eq!(fold.sigma, -0.25, max_relative = 1e-12);
    assert!(!fold.is_valid());

    // Curvature that is negative only off the face does not concern the constrained mode.
    let off_face = Array2::from_diag(&array![1.0, 0.25, -3.0]);
    assert!(FaceModeResponse::on_tangent(&z, &off_face, 1.0).is_ok());

    let smoothed = DenseSpectralOperator::from_symmetric(&array![[1.0, 0.0], [0.0, -0.25]])
        .expect("the smoothed spectrum accepts an indefinite matrix");
    let span = InvertedSpan::from_dense_spectral(&smoothed).expect("a full smoothed span");
    assert!(
        span.eigenvalues.iter().all(|&sigma| sigma > 0.0),
        "positive control: the floor turns the saddle direction positive"
    );
}

/// A Cholesky-priced mode is graded by the factor's own error, which a change of a coefficient's
/// units does not move. In `D·A·D` with `D = diag(1e6, 1, 1e-4)` the softest curvature is
/// `1e-8·det A / det A₁₂ = 9.07e-9`, far below the eigensolver's band `3·ε·1e12 = 6.7e-4`.
#[test]
fn a_cholesky_priced_mode_is_graded_in_any_units() {
    let scale = [1.0e6, 1.0, 1.0e-4];
    let a = array![[1.0, 0.5, 0.2], [0.5, 1.0, 0.3], [0.2, 0.3, 1.0]];
    let h = Array2::from_shape_fn((3, 3), |(i, j)| scale[i] * a[[i, j]] * scale[j]);
    let operator = DenseCholeskyOperator::from_positive_definite(&h).expect("an SPD matrix");
    let span = operator.inverted_span().expect("a dense factor names its span");
    let fold = grade_inner_mode_fold(&span, 1.0, None).expect("a non-empty span is graded");
    assert!(fold.is_valid(), "{fold}");
    assert_relative_eq!(fold.sigma, 1.0e-8 * 0.68 / 0.75, max_relative = 1.0e-6);
    assert!(fold.rounding_band < 1.0e-12 * fold.sigma, "{fold}");
}

/// gam#2765, gam#979: a mode is refused for a curvature at or below its span's rounding band,
/// before `t₃` is priced, and for nothing else. The curvature `1e-7` along `e₀`, where `D_βH[e₀] =
/// e₀e₀ᵀ` makes `t₃ = 1`, has the cubic share `2.1e20`: it is recorded. The value goes out in every
/// mode, and the gradient at `1e-3` too. At `1e-7` the mode response puts `3.5e13` into it, and the
/// envelope tripwire withholds that whatever the record says. A curvature that does not move with
/// `β` is exact in the Laplace integral, however soft it is.
#[test]
fn a_fold_record_refuses_only_an_unresolved_curvature_2765() {
    let span = |soft: f64| InvertedSpan::from_eigenpairs(Array2::eye(2), vec![soft, 5.0]);
    let unresolved = grade_inner_mode_fold(
        &span(0.0),
        1.0,
        Some(&|_| panic!("an unresolved curvature is refused before t3 is priced")),
    )
    .expect("the rounding band grades without pricing");
    assert!(!unresolved.is_valid(), "{unresolved}");
    assert_eq!(
        (unresolved.third_derivative, unresolved.cubic_correction, unresolved.completion),
        (None, None, None)
    );
    let soft = grade_inner_mode_fold(
        &span(1.0e-7),
        1.0,
        Some(&|direction| Ok((direction[0].powi(3), CompletionShare::Priced))),
    )
    .expect("a resolved curvature is graded");
    assert!(soft.is_valid(), "a large cubic share is recorded, not refused: {soft}");
    let correction = soft.cubic_correction.expect("the cubic share is priced with t3");
    assert_relative_eq!(correction, 5.0 / (24.0 * 1.0e-21), max_relative = 1e-12);
    assert_eq!(soft.completion, Some(CompletionShare::Priced));

    let evaluate = |curvature: f64, rate: f64, mode: EvalMode| {
        let solution = drifting_solution([curvature, 5.0], Arc::new(DiagonalDrift(rate)));
        reml_laml_evaluate(&solution, &[0.0], mode, None)
            .unwrap_or_else(|error| panic!("curvature {curvature:e}, rate {rate}: {error}"))
    };
    for mode in [EvalMode::ValueOnly, EvalMode::ValueAndGradient] {
        assert!(evaluate(1.0e-7, 1.0, mode).cost.is_finite(), "{mode:?}");
    }
    let gradient = evaluate(1.0e-3, 1.0, EvalMode::ValueAndGradient)
        .gradient_for_mode(EvalMode::ValueAndGradient, 1)
        .expect("the evaluation hands its caller a gradient");
    assert!(gradient[0].is_finite());
    for curvature in [1.0e-3, 1.0e-7, 1.0e-10] {
        assert!(evaluate(curvature, 0.0, EvalMode::ValueOnly).cost.is_finite());
    }
}

/// A face direction without resolved curvature is left out of the mode response while the
/// penalty does not pull along it. When it does, the mode moves there at a rate nothing resolves,
/// so the value and the gradient are refused instead of being published without that motion.
#[test]
fn a_penalty_pulling_along_an_unresolved_face_direction_is_refused() {
    let flat = Array2::from_diag(&array![5.0, 0.0]);
    let evaluate = |penalty_root: Array2<f64>, mode: EvalMode| {
        let solution = InnerSolution {
            hessian_op: smooth(&flat),
            penalty_coords: vec![PenaltyCoordinate::from_dense_root(penalty_root)],
            active_constraints: Some(Arc::new(ActiveLinearConstraintBlock {
                a: array![[1.0, 0.0]],
                sources: None,
            })),
            ..drifting_solution([5.0, 1.0], Arc::new(DiagonalDrift(1.0)))
        };
        reml_laml_evaluate(&solution, &[0.0], mode, None)
    };
    for mode in [EvalMode::ValueOnly, EvalMode::ValueAndGradient] {
        if let Err(error) = evaluate(array![[1.0, 0.0]], mode) {
            panic!("{mode:?}: the penalty is flat along the unresolved direction, got {error}");
        }
        let refusal = evaluate(array![[1.0, 0.0], [0.0, 1.0]], mode)
            .err()
            .expect("the penalty pulls along the unresolved direction");
        assert!(matches!(refusal, RemlLamlError::InnerModeFold(_)), "{mode:?}: {refusal}");
    }
}

// The constrained Laplace term.

/// Where the first row of [`ConeFaceSwitch`] begins to bind: above it in the first coordinate.
const SWITCH: [f64; 2] = [0.5, 0.3];
const STEP: f64 = 1.0e-2;

/// [`SmallGaussian`] under two correlated rows `Aβ ≥ b`. The first row's bound is the unconstrained
/// mode's value at [`SWITCH`], so that crossing it changes the dimension of the active face. The
/// second row keeps half a posterior standard deviation of slack and never binds.
struct ConeFaceSwitch {
    fit: SmallGaussian,
    rows: Array2<f64>,
    bounds: Array1<f64>,
    /// Whether the criterion profiles the Gaussian scale out. At fixed dispersion the term
    /// truncates the objective's own posterior; at profiled dispersion it truncates `N(·, φ̂M⁻¹)`
    /// and `φ̂` moves with ρ (gam#3234).
    profiled: bool,
    /// `c` of the further summand `−½c(a₀ᵀβ − b₀)²` of the objective, on the first row.
    dent: f64,
}

impl ConeFaceSwitch {
    fn new(profiled: bool) -> Self {
        let fit = SmallGaussian::new();
        let rows = array![[1.0, -0.4, 0.2], [0.3, 1.0, -0.5]];
        let mut bounds = rows.dot(&fit.mode(&SWITCH));
        let second = rows.row(1).to_owned();
        bounds[1] -= 0.5 * second.dot(&fit.factor(&SWITCH).solve(&second)).sqrt();
        Self { fit, rows, bounds, profiled, dent: 0.0 }
    }

    /// The first row binds at [`SWITCH`], one posterior standard deviation from the free mode.
    fn bound(profiled: bool) -> Self {
        let mut fixture = Self::new(profiled);
        let deviation = fixture.variance_across().sqrt();
        fixture.bounds[0] += deviation;
        fixture
    }

    /// [`Self::bound`], where the objective curves down across the row. The further summand and its
    /// slope vanish on the row's face, so the mode and its multiplier `μ = 1/sd` stay. The
    /// curvature across the row falls from `1/sd²` to `−2μ²`, which the term lifts (gam#3173).
    fn dented(profiled: bool) -> Self {
        let mut fixture = Self::bound(profiled);
        fixture.dent = 3.0 / fixture.variance_across();
        fixture
    }

    /// `aᵀM⁻¹a` of the first row at [`SWITCH`].
    fn variance_across(&self) -> f64 {
        let row = self.rows.row(0).to_owned();
        row.dot(&self.fit.factor(&SWITCH).solve(&row))
    }

    /// The constrained mode: the one active set of the strictly convex quadratic whose multipliers
    /// are nonnegative and whose other rows are feasible.
    fn mode(&self, rho: &[f64]) -> (Array1<f64>, Vec<usize>) {
        let op = self.fit.factor(rho);
        let free = self.fit.mode(rho);
        for active in [vec![], vec![0], vec![1], vec![0, 1]] {
            let beta = if active.is_empty() {
                free.clone()
            } else {
                let face = self.rows.select(ndarray::Axis(0), &active);
                let normals = op.solve_multi(&face.t().to_owned());
                let deficit = &self.bounds.select(ndarray::Axis(0), &active) - &face.dot(&free);
                let multipliers = DenseSpectralOperator::from_symmetric(&face.dot(&normals))
                    .expect("the fixture rows are independent")
                    .solve(&deficit);
                if multipliers.iter().any(|&multiplier| multiplier < 0.0) {
                    continue;
                }
                &free + &normals.dot(&multipliers)
            };
            let slack = &self.rows.dot(&beta) - &self.bounds;
            if (0..self.rows.nrows()).all(|row| active.contains(&row) || slack[row] > 0.0) {
                return (beta, active);
            }
        }
        panic!("a strictly convex quadratic has a KKT active set at {rho:?}")
    }

    fn cone(&self, gradient: Array1<f64>, profiled_scale: Option<f64>) -> ConeNormalizerInput {
        ConeNormalizerInput {
            rows: self.rows.clone(),
            bounds: self.bounds.clone(),
            gradient,
            constraint_motion: None,
            profiled_scale,
        }
    }

    /// The engine's evaluation at this ρ, with the constrained Laplace term priced or not.
    ///
    /// `priced` installs what `InnerAssembly::build` installs in production: the term at this
    /// mode, the criterion's log-determinant taken on the precision the term publishes, and `M`
    /// left as the system the mode response is differentiated through. `!priced` is the face
    /// criterion the term replaces.
    fn evaluate(&self, rho: &[f64], request: EvalMode, priced: bool) -> RemlLamlResult {
        let (beta, active) = self.mode(rho);
        let gradient = self.fit.residual(rho, &beta);
        let mut solution = self.fit.at(rho, beta);
        if !self.profiled {
            solution.dispersion = LAPLACE;
        }
        if !active.is_empty() {
            solution.active_constraints = Some(Arc::new(ActiveLinearConstraintBlock {
                a: self.rows.select(ndarray::Axis(0), &active),
                sources: None,
            }));
        }
        if priced {
            // The production producer reads `φ̂` from this same function, from the same four
            // quantities, so the posterior the term truncates and the one the criterion's
            // `½ν·log(2πφ̂)` prices are one posterior (gam#3234).
            let profiled_scale = self.profiled.then(|| {
                profiled_gaussian_scale(
                    solution.log_likelihood,
                    solution.penalty_quadratic,
                    solution.n_observations,
                    solution.nullspace_dim,
                    solution.dp_floor_scale,
                )
                .expect("the fixture leaves residual degrees of freedom")
                .scale
            });
            let input = Arc::new(self.cone(gradient, profiled_scale));
            let first = self.rows.slice(ndarray::s![0..1, ..]);
            let precision = self.fit.precision(rho) - &(first.t().dot(&first) * self.dent);
            let term = ConeNormalizerTerm::price(&input, &solution.beta, &precision)
                .unwrap_or_else(|refusal| {
                    panic!("the fixture's constrained mode prices its term at {rho:?}: {refusal}")
                });
            assert_eq!(
                term.laplace.pair_loads().ncols() > 1,
                self.dent > 0.0,
                "the term lifts a curvature exactly where the objective curves down, at {rho:?}"
            );
            solution.mode_response_op = Some(smooth(&precision));
            let lambda = &precision + &term.added_rows().curvature();
            solution.hessian_op = factor_joint_hessian(&lambda, PseudoLogdetMode::PositiveDefinite)
                .expect("Λ = M + AᵀT̃A is positive definite at a strict cone minimum");
            solution.cone_normalizer = Some(Arc::new(term));
        }
        reml_laml_evaluate(&solution, rho, request, None)
            .unwrap_or_else(|error| panic!("the fixture evaluates at {rho:?}: {error}"))
    }

    fn cost(&self, rho: &[f64], priced: bool) -> f64 {
        self.evaluate(rho, EvalMode::ValueOnly, priced).cost
    }

    fn gradient(&self, rho: &[f64], priced: bool) -> Array1<f64> {
        self.evaluate(rho, EvalMode::ValueAndGradient, priced)
            .gradient
            .expect("an exact quadratic mode publishes its gradient")
    }

    /// The gradient at `rho` against the slope of the value and, where the criterion is `C²`, the
    /// Hessian against the slopes of the gradient. Returns the bar of each entry of the gradient.
    fn assert_derivatives(&self, rho: [f64; 2], priced: bool, twice: bool) -> [f64; 2] {
        let place = format!("{rho:?}, priced {priced}, profiled {}", self.profiled);
        let displaced = |coordinate: usize, t: f64| {
            let mut moved = rho;
            moved[coordinate] += t;
            moved
        };
        let gradient = self.gradient(&rho, priced);
        let hessian = twice.then(|| {
            let read = self.evaluate(&rho, EvalMode::ValueGradientHessian, priced);
            read.hessian.expect("a dense outer Hessian")
        });
        let mut bars = [0.0; 2];
        for coordinate in 0..2 {
            let cost = |t| self.cost(&displaced(coordinate, t), priced);
            let (slope, bar) = richardson(&cost, STEP);
            let found = gradient[coordinate];
            assert!(
                (found - slope).abs() <= bar,
                "{place}: gradient {coordinate} is {found}, the slope {slope} (bar {bar})"
            );
            bars[coordinate] = bar;
            let Some(hessian) = &hessian else { continue };
            for row in 0..2 {
                let entry = |t| self.gradient(&displaced(coordinate, t), priced)[row];
                let (slope, bar) = richardson(&entry, STEP);
                let found = hessian[[row, coordinate]];
                assert!(
                    (found - slope).abs() <= bar,
                    "{place}: Hessian {row}, {coordinate} is {found}, the slope {slope} (bar {bar})"
                );
            }
        }
        bars
    }
}

/// gam#2765, gam#3234: the criterion with the constrained Laplace term has the derivatives of its
/// value on both sides of the switch, two of the points so close to it that every difference
/// straddles it. For a quadratic the criterion is `F(β*) + L − ½log|S|₊`, with `L` the
/// log-normalizer of the Laplace integral over the cone. `L` is smooth across the switch; the
/// criterion without the term is so only on either side. The profiled scale is read off the face
/// criterion's deviance, whose second derivative jumps at the switch, so there the profiled Hessian
/// is no slope either. The term's share of each gradient entry stands above the difference's own
/// error, so that a wrong derivative of the term cannot pass.
#[test]
fn the_constrained_criterion_has_the_derivatives_of_its_value_beside_a_face_switch_2765() {
    for profiled in [false, true] {
        let fixture = ConeFaceSwitch::new(profiled);
        for steps in [-20.0, -0.25, 0.25, 20.0] {
            let rho = [SWITCH[0] + steps * STEP, SWITCH[1]];
            assert_eq!(fixture.mode(&rho).1.contains(&0), steps > 0.0);
            let one_sided = f64::abs(steps) > 1.0;
            let bars = fixture.assert_derivatives(rho, true, one_sided || !profiled);
            if one_sided {
                fixture.assert_derivatives(rho, false, true);
            }
            let share = fixture.gradient(&rho, true) - fixture.gradient(&rho, false);
            for (share, bar) in share.iter().zip(bars) {
                assert!(share.abs() > bar, "{rho:?}: the term's share {share} is within {bar}");
            }
        }
    }
}

/// gam#3173: a mode whose objective curves down across its binding row has a term of finite size,
/// and the criterion's derivatives there are those of its value. The lift adds the second drift
/// of the precision, read on loads of its own, to the outer Hessian.
#[test]
fn the_derivatives_hold_where_a_normal_curvature_is_lifted_3173() {
    for profiled in [false, true] {
        let fixture = ConeFaceSwitch::dented(profiled);
        for rho in [SWITCH, [-0.4, 1.0]] {
            assert_eq!(fixture.mode(&rho).1, vec![0], "the first row alone binds");
            fixture.assert_derivatives(rho, true, true);
        }
    }
}

/// gam#2765, gam#3234: across the change of the active face's dimension the constrained criterion
/// moves by what a continuous function can. Over `[ρ − δ, ρ + δ]` that is at most `2δ` times the
/// larger of the two end slopes plus their difference. For a unit row `a` and `Z` a basis of its
/// complement, `det M = det(ZᵀMZ)/(aᵀM⁻¹a)`, so a criterion priced on the active face alone jumps
/// by `½log(aᵀM⁻¹a)` when the row binds, for every `δ`; the bound has to be able to see that.
#[test]
fn the_constrained_criterion_is_continuous_across_a_face_switch_2765() {
    for profiled in [false, true] {
        let fixture = ConeFaceSwitch::new(profiled);
        let row = fixture.rows.row(0);
        let jump = 0.5 * (fixture.variance_across() / row.dot(&row)).ln().abs();
        for delta in [1.0e-2, 2.5e-3] {
            let below = [SWITCH[0] - delta, SWITCH[1]];
            let above = [SWITCH[0] + delta, SWITCH[1]];
            let moved = fixture.cost(&above, true) - fixture.cost(&below, true);
            let slopes = [below, above].map(|rho| fixture.gradient(&rho, true)[0]);
            let steepest = slopes[0].abs().max(slopes[1].abs());
            let bound = 2.0 * delta * (steepest + (slopes[1] - slopes[0]).abs());
            assert!(moved.abs() <= bound, "δ = {delta}: moved {moved}, bound {bound}");
            assert!(jump > bound, "δ = {delta}: the bound {bound} hides the jump {jump}");
        }
    }
}

/// The solution an engine caller hands over at the constrained mode `beta`, with its term priced.
fn priced_cone_solution(
    fit: &SmallGaussian,
    beta: Array1<f64>,
    hessian_op: Arc<dyn HessianFactorization>,
    cone: ConeNormalizerInput,
) -> InnerSolution<'static> {
    let solution = InnerSolution { hessian_op, dispersion: LAPLACE, ..fit.at(&SWITCH, beta) };
    crate::estimate::reml::assembly::InnerAssembly { solution, cone: Some(Arc::new(cone)) }
        .build()
        .unwrap_or_else(|error| panic!("the constrained mode prices its term: {error}"))
}

/// gam#3209: a penalty of strength `e³¹` along no axis leaves the constrained term's
/// log-determinant exact. Its rounding in the sum `Λ` is larger than the resolution of the outer
/// search, so the installed operator is the one of the parts.
///
/// The penalty's row `u` is orthogonal to the mode, which therefore stays the mode with the same
/// gradient. With `N` everything in `Λ` but that penalty, `ln|Λ| = ln|N| + ln(1 + λ·uᵀN⁻¹u)`.
#[test]
fn a_constrained_log_determinant_is_exact_under_a_strong_penalty_3209() {
    let fixture = ConeFaceSwitch::bound(false);
    let (beta, active) = fixture.mode(&SWITCH);
    assert_eq!(active, vec![0], "the first row alone binds");
    let precision = fixture.fit.precision(&SWITCH);
    let gradient = fixture.fit.residual(&SWITCH, &beta);
    // `β × (1, 1, 1)`.
    let across = array![beta[1] - beta[2], beta[2] - beta[0], beta[0] - beta[1]];
    let across = &across / across.dot(&across).sqrt();
    let strength = 31.0_f64.exp();
    let root = (&across * strength.sqrt()).insert_axis(ndarray::Axis(0));
    let parts = PenalizedCurvature::new(precision.clone(), root);
    let solution = priced_cone_solution(
        &fixture.fit,
        beta,
        factor_penalized_curvature(parts, PseudoLogdetMode::Smooth)
            .expect("a finite precision decomposes"),
        fixture.cone(gradient, None),
    );
    let term = solution.cone_normalizer.as_ref().expect("the term is priced");
    let rest = precision + term.added_rows().curvature();
    let rest = DenseCholeskyOperator::from_positive_definite(&rest)
        .expect("the rest is positive definite");
    let exact = rest.logdet() + (strength * across.dot(&rest.solve(&across))).ln_1p();
    let installed = solution.hessian_op.as_ref();
    let stated = installed.logdet_forward_error().expect("a factor states its error");
    assert!(stated < 1e-10, "stated {stated:.3e}");
    let bar = stated
        + rest.logdet_forward_error().expect("a factor states its error")
        + 64.0 * f64::EPSILON * exact.abs();
    let gap = (installed.logdet() - exact).abs();
    assert!(gap <= bar, "ln|Λ| is off by {gap:.3e}, stated {stated:.3e}");
    let summed = installed.assemble_h_dense_for_tangent_projection().expect("a dense operator");
    let summed = factor_joint_hessian(&summed, PseudoLogdetMode::PositiveDefinite)
        .expect("the sum still factors");
    let before = summed.logdet_forward_error().expect("an LLT states it");
    assert!(before > 1e6 * stated, "the sum states {before:.3e}, the parts {stated:.3e}");
}

/// gam#4567: recording one coefficient in units `2²⁰` times larger moves the constrained
/// criterion's `log|Λ|` by exactly `40·ln 2`, and neither its stated error nor its traces. An
/// eigensolver's error follows `‖Λ‖₂` instead: there it states a thousandth in place of `1e-14`.
#[test]
fn a_constrained_log_determinant_does_not_depend_on_coefficient_units_4567() {
    let fixture = ConeFaceSwitch::bound(false);
    let (beta, active) = fixture.mode(&SWITCH);
    assert_eq!(active, vec![0], "the first row alone binds");
    let gradient = fixture.fit.residual(&SWITCH, &beta);
    let exponent = 20;
    let units = array![1.0, 2.0_f64.powi(exponent), 1.0];
    let congruent = |matrix: &Array2<f64>, units: &Array1<f64>| {
        &(matrix * units) * &units.view().insert_axis(ndarray::Axis(1))
    };

    // Both forms a family may hand over give back the very matrix they decomposed.
    let graded = congruent(&fixture.fit.precision(&SWITCH), &units);
    for mode in [PseudoLogdetMode::Smooth, PseudoLogdetMode::HardPseudo] {
        let kept = factor_joint_hessian(&graded, mode)
            .expect("a finite precision decomposes")
            .assemble_h_dense_for_tangent_projection()
            .expect("a dense operator has its matrix");
        assert_eq!(kept, graded, "{mode:?}");
    }

    let mut cone = fixture.cone(&gradient * &units, None);
    cone.rows = &fixture.rows * &units;
    let solution = priced_cone_solution(
        &fixture.fit,
        &beta / &units,
        factor_joint_hessian(&graded, PseudoLogdetMode::Smooth)
            .expect("a finite precision decomposes"),
        cone,
    );
    let installed = solution.hessian_op.as_ref();
    let lambda = installed
        .assemble_h_dense_for_tangent_projection()
        .expect("a dense operator has its matrix");
    // Powers of two: the same matrix in the coefficient's own units, with no rounding.
    let plain_units = factor_joint_hessian(
        &congruent(&lambda, &units.mapv(f64::recip)),
        PseudoLogdetMode::PositiveDefinite,
    )
    .expect("a congruent positive definite matrix factors");

    let error = |op: &dyn HessianFactorization| op.logdet_forward_error().expect("an LLT has one");
    let (graded_error, plain_error) = (error(installed), error(plain_units.as_ref()));
    assert!(
        graded_error <= 2.0 * plain_error,
        "the stated error moved with the units: {graded_error:.3e} against {plain_error:.3e}"
    );
    let shift = 2.0 * f64::from(exponent) * std::f64::consts::LN_2;
    let gap = installed.logdet() - shift - plain_units.logdet();
    let bar = graded_error + plain_error + f64::EPSILON * installed.logdet().abs();
    assert!(gap.abs() <= bar, "log|Λ| moved by {gap:.3e} beyond the units (bar {bar:.3e})");
    let penalty = &fixture.fit.penalties[0];
    let graded_trace = installed.trace_logdet_gradient(&congruent(penalty, &units));
    let plain_trace = plain_units.trace_logdet_gradient(penalty);
    assert!(
        (graded_trace - plain_trace).abs() <= bar * plain_trace,
        "tr(Λ⁻¹S₁) is {graded_trace:.16e} in the larger units and {plain_trace:.16e} in its own"
    );
}
