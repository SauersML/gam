//! A start where the criterion has no value: the search raises every strength by one e-fold at a
//! time and starts at the first point that has one, or returns the start with its own refusal.

use super::*;
use ndarray::{Array1, array};

/// `(rho - 3)^2 / 2`, without a value below `defined_from` and with an error no strength changes
/// from `broken_from` on. It keeps the points evaluated and how often it was reset.
struct Partial {
    defined_from: f64,
    broken_from: f64,
    points: Vec<f64>,
    resets: usize,
}

impl Partial {
    fn new(defined_from: f64, broken_from: f64) -> Self {
        Self { defined_from, broken_from, points: Vec::new(), resets: 0 }
    }

    /// The start evaluation from rho = -2 under the ceiling 6, and the start it leaves.
    fn start(&mut self) -> (Result<f64, String>, f64) {
        let mut seed = array![-2.0];
        let upper = array![6.0];
        let value = eval_seed_walking_in(
            self,
            &OuterConfig::default(),
            &mut seed,
            OuterEvalOrder::ValueAndGradient,
            RayRestorationDomain { upper: &upper, rho_dim: 1 },
            "start without a value",
            0,
        );
        (value.map(|(eval, _)| eval.cost).map_err(|error| error.to_string()), seed[0])
    }
}

impl OuterObjective for Partial {
    fn capability(&self) -> OuterCapability {
        OuterCapability {
            gradient: Derivative::Analytic,
            hessian: DeclaredHessianForm::Unavailable,
            n_params: 1,
            psi_dim: 0,
            fixed_point_available: false,
            barrier_config: None,
            prefer_gradient_only: false,
            disable_fixed_point: false,
        }
    }

    fn eval_cost(&mut self, rho: &Array1<f64>) -> Result<f64, EstimationError> {
        self.eval(rho).map(|eval| eval.cost)
    }

    fn eval(&mut self, rho: &Array1<f64>) -> Result<OuterEval, EstimationError> {
        self.points.push(rho[0]);
        if rho[0] >= self.broken_from {
            return Err(EstimationError::InvalidInput(format!("broken at {}", rho[0])));
        }
        if rho[0] < self.defined_from {
            return Err(EstimationError::TrialPointRefused {
                reason: format!("no Laplace approximation at {}", rho[0]),
            });
        }
        let offset = rho[0] - 3.0;
        Ok(OuterEval {
            cost: 0.5 * offset * offset,
            gradient: array![offset],
            hessian: HessianValue::Unavailable,
            inner_beta_hint: None,
        })
    }

    fn reset(&mut self) {
        self.resets += 1;
    }

    fn seed_inner_state(&mut self, beta: &Array1<f64>) -> Result<SeedOutcome, EstimationError> {
        assert!(beta.iter().all(|value| value.is_finite()), "a start holds finite numbers");
        Ok(SeedOutcome::NoSlot)
    }
}

#[test]
fn a_start_without_a_value_moves_to_the_first_e_fold_that_has_one() {
    let mut objective = Partial::new(0.5, f64::INFINITY);
    assert_eq!(objective.start(), (Ok(2.0), 1.0));
    assert_eq!(objective.points, [-2.0, -1.0, 0.0, 1.0]);
    assert_eq!(objective.resets, 3, "each step starts from a reset objective");
}

#[test]
fn a_search_whose_start_has_no_value_reaches_the_optimum() {
    let problem = OuterProblem::new(1)
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Unavailable)
        .with_initial_rho(array![-2.0])
        .with_bounds(array![-6.0], array![6.0])
        .with_max_iter(60);
    let result = problem
        .run(&mut Partial::new(0.5, f64::INFINITY), "start without a value")
        .unwrap_or_else(|error| panic!("the optimum at 3 is well inside the domain: {error}"));
    assert!((result.rho[0] - 3.0).abs() < 1.0e-3, "optimum at 3, got {:?}", result.rho);
}

#[test]
fn a_start_that_finds_no_value_comes_back_with_its_own_refusal() {
    let nowhere = Partial::new(f64::INFINITY, f64::INFINITY);
    let broken = Partial::new(f64::INFINITY, 0.5);
    let to_ceiling = vec![-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    for (mut objective, points) in [(nowhere, to_ceiling), (broken, vec![-2.0, -1.0, 0.0, 1.0])] {
        let (value, seed) = objective.start();
        let refusal = value.expect_err("no point has a value");
        assert!(refusal.contains("no Laplace approximation at -2"), "{refusal}");
        assert_eq!(seed, -2.0);
        assert_eq!(objective.points, points);
    }
}
