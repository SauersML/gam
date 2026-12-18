//! A constrained mode whose active rows move with the outer coordinates: the criterion's analytic
//! derivatives against central differences of its value and of its slope.
#![cfg(test)]

use super::tests::richardson;
use super::*;
use crate::constrained_posterior::{ConeLaplaceRefusal, ConeRowMotion};
use crate::estimate::reml::assembly::InnerAssembly;
use ndarray::{Axis, array};

/// `ρ`, `ψ₀`, `ψ₁`.
const POINT: [f64; 3] = [0.3, 0.2, -0.3];
const STEP: f64 = 1e-2;

/// The objective
///
/// ```text
///   F = ½βᵀ(X + e^ρS + ψ₀P)β − (y + ψ₀d)ᵀβ + Σₖ(cₖβₖ³/6 + qₖβₖ⁴/24)
/// ```
///
/// under the rows `A(ψ)β ≥ b(ψ)`, where
///
/// ```text
///   A = A₀ + ψ₁A₁ + ½ψ₁²A₂ + ψ₀ψ₁A₃,    b = b₀ + ψ₀b₁ + ½ψ₀²b₂ + ψ₀ψ₁b₃
/// ```
#[derive(Clone, Debug)]
struct MovingRows {
    rows: [Array2<f64>; 4],
    bounds: [Array1<f64>; 4],
    /// The rows the mode is on.
    active: Vec<usize>,
    /// Independent ones among them, which fix it.
    held: Vec<usize>,
    /// Whether the active rows come with their places.
    numbered: bool,
    /// What the solve leaves on `β₁`.
    dust: f64,
}

fn data() -> Array2<f64> {
    array![[10.0, 2.0, 1.0], [2.0, 8.0, 0.5], [1.0, 0.5, 6.0]]
}

fn penalty_root() -> Array2<f64> {
    array![[1.0, 0.2, 0.0], [0.0, 0.9, 0.0]]
}

fn psi_curvature() -> Array2<f64> {
    array![[0.8, 0.1, 0.0], [0.1, 0.5, 0.2], [0.0, 0.2, 0.9]]
}

fn psi_pull() -> Array1<f64> {
    array![0.4, -0.3, 0.6]
}

fn cubic() -> Array1<f64> {
    array![0.9, -0.6, 0.7]
}

fn quartic() -> Array1<f64> {
    array![0.5, 0.8, 0.4]
}

fn quadratic_part(theta: &[f64; 3]) -> Array2<f64> {
    let root = penalty_root();
    data() + root.t().dot(&root) * theta[0].exp() + psi_curvature() * theta[1]
}

fn precision(theta: &[f64; 3], beta: &Array1<f64>) -> Array2<f64> {
    quadratic_part(theta) + Array2::from_diag(&(cubic() * beta + quartic() * beta * beta * 0.5))
}

fn objective_gradient(theta: &[f64; 3], beta: &Array1<f64>) -> Array1<f64> {
    quadratic_part(theta).dot(beta) - array![5.0, 3.0, 2.0] - psi_pull() * theta[1]
        + cubic() * beta * beta * 0.5
        + quartic() * beta * beta * beta / 6.0
}

/// `D_βH` and `D²_βH` of the separable third and fourth order.
struct SeparableDrift {
    third: Array1<f64>,
}

impl HessianDerivativeProvider for SeparableDrift {
    fn has_corrections(&self) -> bool {
        true
    }

    fn first(&self, responses: &[Array1<f64>]) -> Result<Vec<Option<DriftDerivResult>>, String> {
        let drift = |v: &Array1<f64>| Array2::from_diag(&-(&self.third * v));
        Ok(responses.iter().map(|v| Some(DriftDerivResult::Dense(drift(v)))).collect())
    }

    fn second(&self, pairs: &[PairResponse]) -> Result<Vec<Option<DriftDerivResult>>, String> {
        let drift = |(left, right, second): &PairResponse| {
            Array2::from_diag(&(&self.third * second + quartic() * left * right))
        };
        Ok(pairs.iter().map(|pair| Some(DriftDerivResult::Dense(drift(pair)))).collect())
    }
}

/// The system's motion at one `ψ`.
#[derive(Debug)]
struct RowMotionAt {
    system: MovingRows,
    psi: [f64; 2],
}

impl ConeRowMotionSource for RowMotionAt {
    fn first(&self, psi_index: usize) -> Result<Option<ConeRowMotion>, String> {
        let (MovingRows { rows: a, bounds: b, .. }, [p, q]) = (&self.system, self.psi);
        Ok(Some(match psi_index {
            0 => ConeRowMotion { rows: &a[3] * q, bounds: &b[1] + &b[2] * p + &b[3] * q },
            _ => ConeRowMotion { rows: &a[1] + &a[2] * q + &a[3] * p, bounds: &b[3] * p },
        }))
    }

    fn second(&self, left: usize, right: usize) -> Result<Option<ConeRowMotion>, String> {
        let MovingRows { rows: a, bounds: b, .. } = &self.system;
        Ok(Some(match (left, right) {
            (0, 0) => ConeRowMotion { rows: &a[2] * 0.0, bounds: b[2].clone() },
            (1, 1) => ConeRowMotion { rows: a[2].clone(), bounds: &b[2] * 0.0 },
            _ => ConeRowMotion { rows: a[3].clone(), bounds: b[3].clone() },
        }))
    }
}

impl MovingRows {
    /// Rows that hold the mode at [`POINT`] 0.3 beyond its free place on the `active` ones and
    /// leave the free mode 0.3 of slack on the others.
    fn new(active: Vec<usize>, rows_move: bool) -> Self {
        let share = if rows_move { 1.0 } else { 0.0 };
        let mut system = Self {
            rows: [
                array![[1.0, -0.4, 0.2], [0.3, 1.0, -0.5], [0.1, 0.2, 1.0]],
                array![[0.2, 0.1, -0.3], [-0.1, 0.3, 0.2], [0.25, -0.2, 0.1]] * share,
                array![[0.3, -0.2, 0.1], [0.1, 0.2, -0.3], [-0.2, 0.1, 0.3]] * share,
                array![[-0.1, 0.3, 0.2], [0.2, -0.1, 0.1], [0.1, 0.2, -0.2]] * share,
            ],
            bounds: [
                Array1::zeros(3),
                array![0.3, -0.2, 0.25],
                array![-0.4, 0.3, 0.2],
                array![0.2, 0.35, -0.3],
            ],
            held: active.clone(),
            active,
            numbered: true,
            dust: 0.0,
        };
        let mut free = Array1::<f64>::zeros(3);
        for _ in 0..40 {
            let step = factor(&precision(&POINT, &free)).solve(&objective_gradient(&POINT, &free));
            free -= &step;
        }
        let (rows, bounds) = system.at([POINT[1], POINT[2]]);
        let offset = Array1::from_shape_fn(3, |row| {
            if system.active.contains(&row) { 0.3 } else { -0.3 }
        });
        system.bounds[0] = rows.dot(&free) + offset - bounds;
        system
    }

    /// Rows `−β₀ − xβ₁ ≥ 0` at three `x`, all active: they hold both coefficients at zero, and any
    /// two of them fix the mode while every `x` moves its own way.
    fn at_zero(dust: f64) -> Self {
        let turned = |weight: f64, power: i32| {
            let mut rows = Array2::<f64>::zeros((3, 3));
            rows.column_mut(1).assign(&array![0.2_f64, 1.0, 2.0].mapv(|x| weight * x.powi(power)));
            rows
        };
        let mut start = turned(-1.0, 1);
        start.column_mut(0).fill(-1.0);
        Self {
            rows: [start, turned(-0.5, 2), turned(-0.2, 3), turned(0.3, 3)],
            bounds: std::array::from_fn(|_| Array1::zeros(3)),
            active: vec![0, 1, 2],
            held: vec![0, 1],
            numbered: true,
            dust,
        }
    }

    /// Row 1 becomes a copy of row 0 at [`POINT`] that moves its own way.
    fn with_a_copy_of_the_first_row(mut self) -> Self {
        let (rows, bounds) = self.at([POINT[1], POINT[2]]);
        let turn = &rows.row(0) - &rows.row(1);
        self.rows[0].row_mut(1).scaled_add(1.0, &turn);
        self.bounds[0][1] += bounds[0] - bounds[1];
        self.active = vec![0, 1];
        self
    }

    fn at(&self, [p, q]: [f64; 2]) -> (Array2<f64>, Array1<f64>) {
        let (a, b) = (&self.rows, &self.bounds);
        (
            &a[0] + &a[1] * q + &a[2] * (0.5 * q * q) + &a[3] * (p * q),
            &b[0] + &b[1] * p + &b[2] * (0.5 * p * p) + &b[3] * (p * q),
        )
    }

    fn evaluate(&self, theta: &[f64; 3], request: EvalMode) -> RemlLamlResult {
        self.try_evaluate(theta, request)
            .unwrap_or_else(|error| panic!("the fixture evaluates at {theta:?}: {error}"))
    }

    fn try_evaluate(
        &self,
        theta: &[f64; 3],
        request: EvalMode,
    ) -> Result<RemlLamlResult, RemlLamlError> {
        let psi = [theta[1], theta[2]];
        let (rows, bounds) = self.at(psi);
        let face = rows.select(Axis(0), &self.held);
        let target = bounds.select(Axis(0), &self.held);
        let mut beta = Array1::<f64>::zeros(3);
        let mut multipliers = Array1::<f64>::zeros(self.held.len());
        for _ in 0..40 {
            let operator = factor(&precision(theta, &beta));
            let gradient = objective_gradient(theta, &beta);
            let normals = operator.solve_multi(&face.t().to_owned());
            let deficit = &target - &face.dot(&beta) + normals.t().dot(&gradient);
            multipliers = factor(&face.dot(&normals)).solve(&deficit);
            beta = beta - operator.solve(&gradient) + normals.dot(&multipliers);
        }
        assert!(multipliers.iter().all(|&multiplier| multiplier > 0.0), "{multipliers}");
        beta[1] += self.dust;
        let slack = rows.dot(&beta) - &bounds;
        let free = (0..3).filter(|row| !self.active.contains(row));
        assert!(free.into_iter().all(|row| slack[row] > 0.05), "{slack}");

        let root = penalty_root();
        let penalty_quadratic = root.dot(&beta).mapv(|value| value * value).sum() * theta[0].exp();
        let likelihood_part = data() + psi_curvature() * theta[1];
        let pull = array![5.0, 3.0, 2.0] + psi_pull() * theta[1];
        let higher = (cubic() * &beta * &beta * &beta / 6.0).sum()
            + (quartic() * beta.mapv(|value| value.powi(4)) / 24.0).sum();
        let motion = RowMotionAt { system: self.clone(), psi };
        let assembly = InnerAssembly {
            log_likelihood: pull.dot(&beta) - 0.5 * beta.dot(&likelihood_part.dot(&beta)) - higher,
            penalty_quadratic,
            n_observations: 10,
            hessian_op: Arc::new(factor(&precision(theta, &beta))),
            mode_response_op: None,
            penalty_coords: vec![PenaltyCoordinate::from_dense_root(root)],
            penalty_logdet: PenaltyLogdetDerivs {
                value_error: 0.0,
                value: 2.0 * theta[0],
                first: array![2.0],
                second: Some(Array2::zeros((1, 1))),
            },
            dispersion: DispersionHandling::Fixed {
                phi: 1.0,
                include_logdet_h: true,
                include_logdet_s: true,
            },
            rho_curvature_scale: 1.0,
            rho_prior: gam_problem::RhoPrior::Flat,
            hessian_logdet_correction: 0.0,
            penalty_subspace_trace: None,
            free_curvature: None,
            deriv_provider: Some(Arc::new(SeparableDrift { third: cubic() + quartic() * &beta })),
            firth: None,
            nullspace_dim: None,
            kkt_residual: None,
            active_constraints: Some(Arc::new(ActiveLinearConstraintBlock {
                a: rows.select(Axis(0), &self.active),
                sources: self.numbered.then(|| self.active.clone()),
            })),
            cone_normalizer: Some(Arc::new(ConeNormalizerInput {
                rows,
                bounds,
                gradient: objective_gradient(theta, &beta),
                constraint_motion: Some(Arc::new(motion)),
                profiled_scale: None,
            })),
            ext_coords: vec![
                HyperCoord {
                    a: 0.5 * beta.dot(&psi_curvature().dot(&beta)) - psi_pull().dot(&beta),
                    g: psi_curvature().dot(&beta) - psi_pull(),
                    drift: HyperCoordDrift::from_dense(psi_curvature()),
                    ld_s: 0.0,
                    b_depends_on_beta: false,
                    is_penalty_like: false,
                },
                HyperCoord {
                    a: 0.0,
                    g: Array1::zeros(3),
                    drift: HyperCoordDrift::none(),
                    ld_s: 0.0,
                    b_depends_on_beta: false,
                    is_penalty_like: false,
                },
            ],
            ext_coord_pair_fn: Some(Box::new(|_, _| Ok(no_second_order()))),
            rho_ext_pair_fn: Some(Box::new(|_, _| Ok(no_second_order()))),
            fixed_drift_deriv: None,
            contracted_psi_second_order: None,
            beta,
        };
        assembly.evaluate(&theta[..1], request, None)
    }
}

fn factor(matrix: &Array2<f64>) -> DenseSpectralOperator {
    DenseSpectralOperator::from_symmetric_with_mode(matrix, PseudoLogdetMode::PositiveDefinite)
        .expect("a positive definite matrix")
}

fn no_second_order() -> HyperCoordPair {
    HyperCoordPair {
        a: 0.0,
        g: Array1::zeros(3),
        b_mat: Array2::zeros((3, 3)),
        b_operator: None,
        ld_s: 0.0,
    }
}

/// Every slope and every curvature of the criterion at [`POINT`] against central differences.
fn assert_derivatives_match(name: &str, system: &MovingRows) {
    let base = system.evaluate(&POINT, EvalMode::ValueGradientHessian);
    let gradient = base.gradient.expect("a gradient");
    let Some(hessian) = base.hessian else {
        panic!("{name}: no dense outer Hessian")
    };
    for axis in 0..POINT.len() {
        let moved = |step: f64| {
            let mut theta = POINT;
            theta[axis] += step;
            theta
        };
        let cost = |step| system.evaluate(&moved(step), EvalMode::ValueOnly).cost;
        let (slope, bar) = richardson(&cost, STEP);
        assert!(
            (gradient[axis] - slope).abs() <= bar + 1e-8,
            "{name}, slope {axis}: {} against {slope} (bar {bar:e})",
            gradient[axis]
        );
        for row in 0..POINT.len() {
            let slope_at = |step| {
                let at = system.evaluate(&moved(step), EvalMode::ValueAndGradient);
                at.gradient.expect("a gradient")[row]
            };
            let (curvature, bar) = richardson(&slope_at, STEP);
            assert!(
                (hessian[[row, axis]] - curvature).abs() <= bar + 1e-8,
                "{name}, curvature [{row}, {axis}]: {} against {curvature} (bar {bar:e})",
                hessian[[row, axis]]
            );
        }
    }
}

#[test]
fn the_criterion_differentiates_a_mode_whose_active_rows_move() {
    for (active, rows_move) in
        [(vec![0], false), (vec![0], true), (vec![0, 1], true), (vec![0, 1, 2], true)]
    {
        let name = format!("active rows {active:?}, moving normals {rows_move}");
        assert_derivatives_match(&name, &MovingRows::new(active, rows_move));
    }
}

/// Dependent rows that hold coefficients at zero move together, though the rounding a solve leaves
/// on those coefficients doesn't look like it.
#[test]
fn the_criterion_differentiates_dependent_rows_that_hold_coefficients_at_zero() {
    for dust in [1e-17, 1e-12] {
        assert_derivatives_match(&format!("{dust:e} off the face"), &MovingRows::at_zero(dust));
    }
}

/// A mode without a derivative refuses the trial point, as the constrained term's own refusals do,
/// and not the fit.
#[test]
fn a_face_that_cannot_be_followed_refuses_the_point() {
    let apart = MovingRows::new(vec![0], true).with_a_copy_of_the_first_row();
    let unnumbered = MovingRows { numbered: false, ..MovingRows::new(vec![0], true) };
    for (system, why) in [(apart, "move apart"), (unnumbered, "without their places")] {
        system.evaluate(&POINT, EvalMode::ValueOnly);
        let refusal = system
            .try_evaluate(&POINT, EvalMode::ValueAndGradient)
            .err()
            .expect("the mode has no derivative");
        let RemlLamlError::ConeNormalizer(ConeLaplaceRefusal::RowMotion { reason }) = &refusal
        else {
            panic!("not a refusal of the point: {refusal}")
        };
        assert!(reason.contains(why), "{reason}");
    }
}

/// Two copies of one row share its multiplier.
#[test]
fn dependent_active_rows_share_their_multiplier() {
    let face = active_constraint_face_geometry(&array![[3.0, 0.0, 4.0], [3.0, 0.0, 4.0]])
        .expect("a face");
    let multipliers = face.multipliers(&array![6.0, 1.0, 8.0]);
    assert!(multipliers.iter().all(|share| (share - 1.0).abs() < 1e-14), "{multipliers}");
}
