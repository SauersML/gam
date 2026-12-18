//! A stall far from an optimum isn't called one (#2817). A line search along a curved valley stalls
//! at slopes of about 0.2, two to three times what the certificate admits there. The stall guard
//! once had a band of its own, wide enough to call both points converged.

use super::*;
use ndarray::array;

/// `1000 + ½·10⁴·(ρ₀ − ρ₁²)² + ½·10⁻²·(ρ₁ − 3)²`.
fn valley(rho: &Array1<f64>) -> OuterEval {
    let (wall, slope) = (1.0e4, 1.0e-2);
    let (across, along) = (rho[0] - rho[1] * rho[1], rho[1] - 3.0);
    let cross = -2.0 * wall * rho[1];
    let bend = wall * (4.0 * rho[1] * rho[1] - 2.0 * across) + slope;
    evaluation(
        1.0e3 + 0.5 * wall * across * across + 0.5 * slope * along * along,
        array![wall * across, cross * across + slope * along],
        Some(array![[wall, cross], [cross, bend]]),
    )
}

#[test]
fn a_stall_in_a_curved_valley_is_not_called_an_optimum_2817() {
    for start in [array![0.5, 0.0], array![4.0, -2.0]] {
        let problem = analytic(2, Derivative::Analytic)
            .with_prefer_gradient_only(true)
            .with_bounds(Array1::from_elem(2, -20.0), Array1::from_elem(2, 20.0))
            .with_initial_rho(start);
        let mut objective = problem.closed_form(|rho: &Array1<f64>| Ok(valley(rho)));
        match problem.run(&mut objective, "a curved valley") {
            Ok(found) => assert!(found.final_grad_norm.is_some_and(f64::is_finite)),
            Err(refusal) => {
                let told = refusal.to_string();
                let stalled = told.contains("origin=BfgsCostStallExit");
                assert!(!(stalled && told.contains("claimed_converged=true")), "{told}");
            }
        }
    }
}
