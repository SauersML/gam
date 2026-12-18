//! The slope of the criterion's own `½ log|H|` along a coordinate `ψ` that moves the curvature by
//! itself and through the mode (#2765), on a model where it is known:
//!
//! ```text
//!   H(β, ψ) = M + ψ·A + Σ_j β_j C_j + λS,    β̂(ψ) = b + ψ·d + ½ψ²·e
//! ```
//!
//! The score `g = −H·β̂′` makes `β̂′ = −H⁻¹g` exact at every `ψ`, so the slope along the path is
//! `½ tr(H⁻¹(A + Σ_j β̂′_j C_j))`. The rest of the criterion does not move with `ψ`.

use super::tests::{plain_solution, richardson};
use super::*;
use ndarray::array;

const RHO: f64 = 0.2;

/// `D_βH[u] = Σ_j u_j C_j`.
#[derive(Clone)]
struct Turning([Array2<f64>; 3]);

impl Turning {
    fn along(&self, u: &Array1<f64>) -> Array2<f64> {
        let [first, second, third] = &self.0;
        first * u[0] + second * u[1] + third * u[2]
    }
}

impl HessianDerivativeProvider for Turning {
    fn has_corrections(&self) -> bool {
        true
    }

    /// The engine hands over `v = −β̂′`.
    fn first(&self, responses: &[Array1<f64>]) -> Result<Vec<Option<DriftDerivResult>>, String> {
        Ok(responses.iter().map(|v| Some(DriftDerivResult::Dense(-self.along(v)))).collect())
    }

    fn second(&self, pairs: &[PairResponse]) -> Result<Vec<Option<DriftDerivResult>>, String> {
        let drift = |(_, _, both): &PairResponse| DriftDerivResult::Dense(-self.along(both));
        Ok(pairs.iter().map(|pair| Some(drift(pair))).collect())
    }
}

struct Path {
    /// `A`.
    own: Array2<f64>,
    turning: Turning,
    /// `d` and `e`.
    motion: [Array1<f64>; 2],
}

impl Path {
    fn velocity(&self, psi: f64) -> Array1<f64> {
        &self.motion[0] + &self.motion[1] * psi
    }

    fn mode(&self, psi: f64) -> Array1<f64> {
        array![0.4, -0.7, 0.25] + &self.motion[0] * psi + &self.motion[1] * (0.5 * psi * psi)
    }

    fn hessian(&self, psi: f64) -> Array2<f64> {
        let root = penalty_root();
        array![[2.0, 0.3, -0.1], [0.3, 1.7, 0.2], [-0.1, 0.2, 2.4]]
            + &self.own * psi
            + self.turning.along(&self.mode(psi))
            + root.t().dot(&root) * RHO.exp()
    }

    fn evaluate(&self, psi: f64, held: bool, mode: EvalMode) -> RemlLamlResult {
        let hessian = self.hessian(psi);
        let face = ActiveLinearConstraintBlock { a: array![[1.0, 0.0, 0.0]], sources: None };
        let solution = InnerSolution {
            hessian_op: Arc::new(DenseSpectralOperator::from_symmetric(&hessian).expect("H")),
            beta: self.mode(psi),
            penalty_coords: vec![PenaltyCoordinate::from_dense_root(penalty_root())],
            penalty_logdet: PenaltyLogdetDerivs {
                value_error: 0.0,
                value: 0.0,
                first: array![0.4],
                second: Some(array![[0.13]]),
            },
            deriv_provider: Arc::new(self.turning.clone()),
            n_observations: 64,
            dispersion: DispersionHandling::Fixed {
                phi: 1.0,
                include_logdet_h: true,
                include_logdet_s: true,
            },
            ext_coords: vec![HyperCoord {
                a: 0.0,
                g: -hessian.dot(&self.velocity(psi)),
                drift: HyperCoordDrift::from_dense(self.own.clone()),
                ld_s: 0.0,
                b_depends_on_beta: false,
            }],
            active_constraints: held.then(|| Arc::new(face)),
            ..plain_solution()
        };
        reml_laml_evaluate(&solution, &[RHO], mode, None).expect("the criterion")
    }
}

fn penalty_root() -> Array2<f64> {
    array![[1.2, 0.1, -0.2], [0.0, 0.8, 0.15], [0.0, 0.0, 0.6]]
}

/// Each half of the slope alone, so that no two errors cancel, then both, and both with the mode
/// held at a bound. A bound restricts how the mode moves and nothing else: the value is the same
/// to the last bit, and still that of all coefficients.
#[test]
fn the_slope_of_the_determinant_is_that_of_the_criterions_own_2765() {
    let psi = 0.3;
    for (name, own, through_the_mode, held) in [
        ("its own motion", 1.0, 0.0, false),
        ("the motion of the mode", 0.0, 1.0, false),
        ("both", 1.0, 1.0, false),
        ("both at a bound", 1.0, 1.0, true),
    ] {
        let free = if held { 0.0 } else { 1.0 };
        let turning = [
            array![[0.21, 0.07, -0.03], [0.07, -0.11, 0.05], [-0.03, 0.05, 0.17]],
            array![[-0.09, 0.13, 0.02], [0.13, 0.24, -0.06], [0.02, -0.06, -0.15]],
            array![[0.06, -0.04, 0.11], [-0.04, 0.08, 0.09], [0.11, 0.09, 0.19]],
        ];
        let path = Path {
            own: array![[0.5, -0.2, 0.1], [-0.2, 0.35, 0.05], [0.1, 0.05, -0.4]] * own,
            turning: Turning(turning.map(|axis| axis * through_the_mode)),
            motion: [array![0.31 * free, 0.52, -0.44], array![-0.18 * free, 0.27, 0.36]],
        };
        let determinant = |psi: f64, held: bool| {
            path.evaluate(psi, held, EvalMode::ValueOnly).criterion_components.logdet_h
        };
        let value = determinant(psi, held);
        assert_eq!(value.to_bits(), determinant(psi, false).to_bits(), "{name}");
        let (eigenvalues, _) = path.hessian(psi).eigh(faer::Side::Lower).expect("eigenvalues");
        let expected = 0.5 * eigenvalues.mapv(f64::ln).sum();
        assert!((value - expected).abs() <= 1e-9, "{name}: {value} and not {expected}");

        let gradient = path.evaluate(psi, held, EvalMode::ValueAndGradient).gradient;
        let slope = gradient.expect("a gradient")[1];
        let moved = &path.own + &path.turning.along(&path.velocity(psi));
        let operator = DenseSpectralOperator::from_symmetric(&path.hessian(psi)).expect("H");
        let expected = 0.5 * operator.trace_logdet_gradient(&moved);
        assert!(slope.abs() > 1e-3, "{name}: a slope of {slope}");
        assert!((slope - expected).abs() <= 1e-9, "{name}: {slope} and not {expected}");
        let (difference, _) = richardson(&|step| determinant(psi + step, held), 1e-3);
        assert!((slope - difference).abs() <= 1e-7, "{name}: {slope} beside {difference}");
    }
}
