//! Structural keys out of order make the search run with its coordinates permuted. What it says is
//! in the caller's order.

use super::*;
use ndarray::array;

/// `10⁶·(ρ₀ − ½)⁴ + 3·10⁶·(ρ₁ + ¼)⁴`, which one iteration doesn't bring to its minimum.
fn quartics(rho: &Array1<f64>) -> OuterEval {
    let (weight, off) = (array![1.0e6, 3.0e6], rho - &array![0.5, -0.25]);
    let bend = 12.0 * &weight * off.mapv(|off| off.powi(2));
    let gradient = 4.0 * &weight * off.mapv(|off| off.powi(3));
    evaluation(weight.dot(&off.mapv(|off| off.powi(4))), gradient, Some(Array2::from_diag(&bend)))
}

/// The point a refusal names is where the next search starts, with the value the refusal reports
/// (#2902).
#[test]
fn a_refusal_names_its_point_in_the_callers_order_2902() {
    let search = |start: Array1<f64>| {
        let problem = analytic(2, Derivative::Analytic)
            .with_initial_rho(start)
            .with_max_iter(1)
            .with_rho_canonical_keys(Some(vec![20, 10]));
        let mut objective = problem.closed_form(|rho: &Array1<f64>| Ok(quartics(rho)));
        let outcome = problem.run(&mut objective, "keys out of order");
        (outcome, objective.asked[0].1.clone())
    };
    let refusal = search(array![5.0, -3.0]).0.expect_err("one iteration");
    let EstimationError::RemlDidNotConverge { rho_checkpoint, final_value, .. } = refusal else {
        panic!("{refusal}");
    };
    let named = Array1::from_vec(rho_checkpoint);
    assert_eq!(quartics(&named).cost, final_value, "at {named}");
    assert_ne!(quartics(&array![named[1], named[0]]).cost, final_value, "at {named}");
    assert_eq!(search(named.clone()).1, named);
}

/// A certificate made in the permuted search, whose coordinate 3 is the caller's 0 (#2817).
#[test]
fn an_edge_is_named_in_the_callers_order_2817() {
    let native = canonical_permutation(&[40, 10, 30, 20]).expect("keys out of order");
    assert_eq!(native, [1, 3, 2, 0]);
    let config = OuterConfig { native_coordinate_order: Some(native), ..cube(4, 30.0) };
    let rail = RailTest::evaluate(&array![0.0, 0.0, 0.0, 30.0], 3, &config);
    assert!(rail.is_railed() && rail.to_string().starts_with("#0 theta="), "{rail}");

    let certificate = OuterCriterionCertificate {
        stationarity: OuterStationarityCertificate::AnalyticGradient {
            grad_norm: 1.0,
            projected_grad_norm: 1.0,
            bound: 1.0e-3,
            rung: CertifiedRung { label: "solver-band".to_string(), derived_standard: false },
        },
        curvature: CurvatureEvidence::Measured { psd: true },
        lambdas_railed: vec![3],
        railed_facts: vec![RailedCoordinateFact {
            index: 3,
            theta: 30.0,
            lower: -30.0,
            upper: 30.0,
            margin: 0.5,
            face: crate::model_types::RailFaceKind::Representability,
        }],
        newton_polish: None,
        curvature_floor: None,
        criterion_error: None,
        value_band: None,
    };
    for (told, coordinate) in [
        (certificate.summary(), 3),
        (native_certificate_summary(&certificate, &config), 0),
    ] {
        assert!(told.contains(&format!("railed=[{coordinate}]")), "{told}");
        assert!(told.contains(&format!("#{coordinate} theta=")), "{told}");
    }
}
