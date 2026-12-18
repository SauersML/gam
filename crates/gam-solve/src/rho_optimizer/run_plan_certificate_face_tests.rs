// A child of `run_plan_tests`: what the certificate judges at a point, whichever coordinate is
// at its edge of the box and however cheaply the point is asked about.

use super::*;
use crate::model_types::CurvatureAdmissibility;
use ndarray::array;

/// The third coordinate belongs to a kernel. It is pushed to its edge, where the criterion bends
/// down along it, and the two strengths are at their minimum. The curvature is judged along the
/// strengths alone (#2425). The report lists strengths at their edge and stays empty; the
/// evidence names the coordinate that is held, with the interval it was judged in (#2624).
#[test]
fn a_kernel_coordinate_at_its_edge_is_held_and_named() {
    let edge = 30.0;
    let face = Array1::from_elem(3, edge);
    let problem = analytic(3, Derivative::Analytic).with_psi_dim(1).with_bounds(-&face, face);
    let mut objective = problem.closed_form(|theta: &Array1<f64>| {
        let bend = array![1.0, 1.0, -1.0];
        let gradient = &bend * theta + array![0.0, 0.0, -0.3];
        let value = 0.5 * theta.dot(&(&bend * theta)) - 0.3 * theta[2];
        Ok(evaluation(value, gradient, Some(Array2::from_diag(&bend))))
    });
    let end = array![0.0, 0.0, edge];
    let judged = audit_stationary_point_in(&mut objective, problem.config(), end, "held")
        .expect("a minimum in the box");
    let certificate = judged.criterion_certificate.expect("its certificate");
    let summary = certificate.summary();
    assert_eq!(certificate.curvature_verdict(), CurvatureAdmissibility::Admissible, "{summary}");
    assert_eq!(certificate.lambdas_railed, Vec::<usize>::new());
    let [held] = certificate.railed_facts.as_slice() else {
        panic!("one coordinate is at its edge: {summary}");
    };
    assert_eq!((held.index, held.theta), (2, edge));
    assert!(held.lower < held.upper && summary.contains("#2 theta="), "{summary}");
}

/// A candidate is screened by the standard its certificate will be held to, else the search drops
/// the optimum and keeps a corner of the box (#2596). Along a steep bowl a slope above the solver's
/// own band still leaves nothing to gain, which only the curvature shows. Screening asks for it
/// where the slope alone would refuse, and nowhere else.
#[test]
fn screening_refuses_nothing_the_certificate_accepts_2596() {
    use CertificationFidelity::{Mint, Screening};
    let config = OuterConfig { problem_size: sized(5_000, 1), ..OuterConfig::default() };
    let bend = 1.0e4;
    let judged = |offset: f64, fidelity: CertificationFidelity| {
        let bowl = |rho: &Array1<f64>| {
            let value = 1.0 + 0.5 * bend * rho[0] * rho[0];
            Ok(evaluation(value, bend * rho, Some(array![[bend]])))
        };
        let mut objective = analytic(1, Derivative::Analytic).closed_form(bowl);
        let value = 1.0 + 0.5 * bend * offset * offset;
        let plan = plan(&objective.capability());
        let mut claim = OuterResult::new(array![offset], value, 1, true, plan);
        let verdict = certify_outer_optimality_with_fidelity(
            &mut objective,
            &config,
            "a steep bowl",
            &mut claim,
            fidelity,
        );
        let stands = verdict.is_ok_and(|certificate| certificate.certifies());
        let asked = objective.derivatives_asked();
        (stands, asked.contains(&OuterEvalOrder::ValueGradientHessian))
    };
    assert_eq!(judged(0.0, Screening), (true, false));
    assert_eq!(judged(1.0e-8, Screening), (true, true));
    for offset in [1.0e-12, 1.0e-10, 1.0e-9, 1.0e-7] {
        assert!(judged(offset, Screening).0 || !judged(offset, Mint).0, "{offset:e}");
    }
}
