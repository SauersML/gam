// A child of `run_plan_tests`: what a strict saddle does to a certificate and to a search.

use super::*;
use ndarray::array;

/// A second derivative the criterion stands on, with the outer coordinates in `[−30, 30]`.
fn in_box(n_params: usize) -> OuterProblem {
    let face = Array1::from_elem(n_params, 30.0);
    analytic(n_params, Derivative::Analytic).with_bounds(-&face, face)
}

/// `½ρ₀² + Σⱼ(quarticⱼ·ρⱼ⁴ − ½bendⱼ·ρⱼ²)`, and `pull` along the last coordinate. At `ρⱼ = 0` the
/// criterion is stationary and falls along every axis that bends: to `ρⱼ² = bendⱼ/4quarticⱼ`, or,
/// without a quartic term, as far as the box lets it.
fn wells(axes: &[(f64, f64)], pull: f64, rho: &Array1<f64>) -> OuterEval {
    let (mut gradient, mut curvature) = (rho.clone(), Array1::<f64>::ones(rho.len()));
    let mut value = 0.5 * rho[0] * rho[0];
    for (j, (quartic, bend)) in (1_usize..).zip(axes) {
        let square = rho[j] * rho[j];
        value += quartic * square * square - 0.5 * bend * square;
        gradient[j] = (4.0 * quartic * square - bend) * rho[j];
        curvature[j] = 12.0 * quartic * square - bend;
    }
    let last = rho.len() - 1;
    value += pull * rho[last];
    gradient[last] += pull;
    evaluation(value, gradient, Some(Array2::from_diag(&curvature)))
}

/// `½|ρ|²`, whose curvature along `ρ₁` is given out as `declared`.
fn bowl(declared: f64, rho: &Array1<f64>) -> OuterEval {
    let hessian = array![[1.0, 0.0], [0.0, declared]];
    evaluation(0.5 * rho.dot(rho), rho.clone(), Some(hessian))
}

fn no_inner_solution(rho: &Array1<f64>) -> EstimationError {
    EstimationError::TrialPointRefused { reason: format!("no inner solution at {rho}") }
}

/// The certificate refuses a strict saddle and names a point below it on the axis of descent, as
/// far off as the criterion falls: at the bottom of a well (#2357), also where another strength is
/// held by its edge, which it keeps (#2155); in a well no wider than a twentieth of an e-fold; and
/// at the edge where there is no bottom (#2612).
#[test]
fn a_saddle_is_refused_with_a_point_below_it() {
    let bottom = 1.0e-6..=1.0 + 1.0e-9;
    let fine = in_box(2).with_problem_size(5_000_000, 2);
    for (problem, axes, pull, reach) in [
        (in_box(2), vec![(0.25, 1.0)], 0.0, bottom.clone()),
        (in_box(3), vec![(0.25, 1.0), (0.0, 0.0)], -0.3, bottom),
        (fine, vec![(2.0, 0.01)], 0.0, 1.0e-6..=0.05),
        (in_box(2), vec![(0.0, 1.0e-3)], 0.0, 30.0 - 1.0e-6..=30.0 + 1.0e-6),
    ] {
        let held = if pull == 0.0 { vec![] } else { vec![2] };
        let mut saddle = Array1::<f64>::zeros(axes.len() + 1);
        held.iter().for_each(|&edge: &usize| saddle[edge] = 30.0);
        let criterion = |rho: &Array1<f64>| wells(&axes, pull, rho);
        let mut objective = problem.closed_form(|rho: &Array1<f64>| Ok(criterion(rho)));
        let refused =
            audit_stationary_point_in(&mut objective, problem.config(), saddle.clone(), "a saddle")
                .expect_err("the criterion falls from here")
                .result;
        let certificate = refused.criterion_certificate.expect("what was measured");
        assert!(certificate.is_stationary(), "{}", certificate.summary());
        assert_eq!(certificate.hessian_psd(), Some(false), "{}", certificate.summary());
        assert_eq!(certificate.lambdas_railed, held);
        let next = refused.reseed.expect("a point below the saddle");
        assert_eq!(next.kind, CertifyReseedKind::SaddleEscape);
        let below = next.rho;
        assert!(criterion(&below).cost < criterion(&saddle).cost - 1.0e-12, "{below}");
        assert!(below[0].abs() < 1.0e-9 && reach.contains(&below[1].abs()), "{below}");
        assert!(held.iter().all(|&edge| (below[edge] - 30.0).abs() < 1.0e-12), "{below}");
    }
}

/// A negative curvature the criterion doesn't follow is a statement about the matrix, and the
/// point stands: where the criterion rises along that axis, at every step it could be evaluated at
/// (#2612, #2665), and where it falls by less than its resolution, here 1e-7. The well is 3.1e-8
/// deep, and the values are up to 3e-8 off, neither evenly nor oddly in the step (#2748). The
/// verdict is withdrawn and not turned into a minimum.
#[test]
fn a_curvature_the_criterion_contradicts_refuses_no_point_2612() {
    let risen = |rho: &Array1<f64>| {
        if rho[1].abs() < 0.1 { Ok(bowl(-1.0, rho)) } else { Err(no_inner_solution(rho)) }
    };
    let shallow = |rho: &Array1<f64>| {
        let mut told = wells(&[(0.02, 1.0e-4)], 0.0, rho);
        told.cost += 3.0e-8 * (1_048_576.0 * rho[1] + 1.0).sin();
        Ok(told)
    };
    let criteria: [fn(&Array1<f64>) -> Result<OuterEval, EstimationError>; 2] = [risen, shallow];
    for criterion in criteria {
        let problem = analytic(2, Derivative::Analytic).with_problem_size(5_000_000, 2);
        let mut objective = problem.closed_form(criterion);
        let origin = Array1::zeros(2);
        let stands = audit_stationary_point_in(&mut objective, problem.config(), origin, "a bowl")
            .unwrap_or_else(|refusal| panic!("{refusal}"));
        assert!(stands.reseed.is_none());
        let certificate = stands.criterion_certificate.expect("its certificate");
        assert!(certificate.certifies(), "{}", certificate.summary());
        assert_eq!(certificate.curvature, CurvatureEvidence::CriterionContradicted);
        assert_eq!(certificate.hessian_psd(), None);
    }
}

/// Along a curvature `−c` the longest step, one e-fold, promises `½c`. Under the criterion's
/// resolution, here 5e-6, no step could show the descent, so none is tried and the curvature
/// refuses nothing. Over it the steps are tried, and where none of them can be evaluated the
/// curvature stands and refuses the point (#2665).
#[test]
fn a_curvature_is_tried_only_where_the_criterion_could_show_it_3036() {
    for (curvature, resolvable) in [(-1.294787e-6, false), (-1.0e-4, true)] {
        let problem = analytic(1, Derivative::Analytic).with_problem_size(100_000, 1);
        let mut objective = problem.closed_form(|rho: &Array1<f64>| {
            let told = evaluation(-121.8631, array![0.0], Some(array![[curvature]]));
            if rho[0] == 0.0 { Ok(told) } else { Err(no_inner_solution(rho)) }
        });
        let origin = Array1::zeros(1);
        let verdict = audit_stationary_point_in(&mut objective, problem.config(), origin, "alone");
        assert_eq!(objective.asked.iter().any(|(_, rho)| rho[0] != 0.0), resolvable);
        match verdict {
            Err(refusal) => {
                assert!(resolvable && refusal.to_string().contains("hessian_psd=NO"), "{refusal}");
            }
            Ok(stands) => {
                let certificate = stands.criterion_certificate.expect("its certificate");
                assert!(!resolvable && certificate.certifies(), "{}", certificate.summary());
                assert_eq!(certificate.curvature, CurvatureEvidence::CriterionUnresolvable);
                assert_eq!(certificate.hessian_psd(), None);
            }
        }
    }
}

/// A Hessian that lacks a term neither certifies a curvature nor refuses a point, and it bounds no
/// gradient: a slope of 1e-4 is let through by the decrease a complete Hessian leaves it. Where the
/// criterion itself falls, the point is refused all the same.
#[test]
fn a_hessian_that_lacks_a_term_decides_nothing() {
    let lacking: fn(&OuterEval) = |_| {
        crate::estimate::outer_eval_capture::missing_curvature_record()
            .get_or_init(|| "one second derivative");
    };
    let complete: fn(&OuterEval) = |_| {};
    let audited = |criterion: fn(&Array1<f64>) -> OuterEval, published: fn(&OuterEval)| {
        let problem = analytic(2, Derivative::Analytic).with_problem_size(5_000_000, 2);
        let told = move |rho: &Array1<f64>| Ok(criterion(rho));
        let mut objective = problem.closed_form(told).publishing(published);
        let origin = Array1::zeros(2);
        audit_stationary_point_in(&mut objective, problem.config(), origin, "a term is missing")
    };
    let bowls: [fn(&Array1<f64>) -> OuterEval; 2] = [|rho| bowl(1.0, rho), |rho| bowl(-1.0, rho)];
    for criterion in bowls {
        let stands = audited(criterion, lacking).unwrap_or_else(|refusal| panic!("{refusal}"));
        let certificate = stands.criterion_certificate.expect("its certificate");
        let missing = "one second derivative";
        assert_eq!(certificate.curvature, CurvatureEvidence::Incomplete { missing });
        assert!(certificate.criterion_error.is_none() && !certificate.is_clean());
        let mint = CertificationFidelity::Mint;
        assert!(certificate_meets_curvature_requirement(&certificate, true, mint));
        let summary = certificate.summary();
        assert!(summary.contains("hessian_psd=not-checked (missing: one second"), "{summary}");
    }
    let refused = audited(|rho| wells(&[(0.25, 1.0)], 0.0, rho), lacking);
    let refused = refused.expect_err("the criterion falls along the second axis");
    let next = refused.result.reseed.expect("a point below the saddle");
    assert_eq!(next.kind, CertifyReseedKind::SaddleEscape);

    let tilted = |rho: &Array1<f64>| wells(&[(0.0, -1.0)], 1.0e-4, rho);
    assert!(audited(tilted, complete).is_ok());
    assert!(audited(tilted, lacking).is_err());
}

/// A search that starts at a saddle ends at a minimum: in a well (#2357), with a strength at its
/// edge that stays there (#2155), at the edge of a ridge, and in a corner, where every escape
/// takes one of five strengths to its edge (#2612). The last two have only the escapes to leave
/// by, because the search reads no curvature.
#[test]
fn a_search_from_a_saddle_ends_at_a_minimum() {
    let ridges = [5.0e-3, 4.0e-3, 3.0e-3, 2.0e-3, 1.0e-3].map(|bend| (0.0, bend));
    let edge = 30.0;
    for (first_order, axes, pull, start, end) in [
        (false, vec![(0.25, 1.0)], 0.0, array![0.0, 0.0], array![0.0, 1.0]),
        (
            false,
            vec![(0.25, 1.0), (0.0, 0.0)],
            -0.3,
            array![0.0, 0.0, edge],
            array![0.0, 1.0, edge],
        ),
        (true, vec![(0.0, 1.0e-3)], 0.0, array![0.0, 0.0], array![0.0, edge]),
        (true, ridges.to_vec(), 0.0, Array1::zeros(6), array![0.0, edge, edge, edge, edge, edge]),
    ] {
        let problem = in_box(start.len())
            .with_prefer_gradient_only(first_order)
            .with_initial_rho(start);
        let mut objective = problem.closed_form(|rho: &Array1<f64>| Ok(wells(&axes, pull, rho)));
        let found = problem
            .run(&mut objective, "from a saddle")
            .unwrap_or_else(|refusal| panic!("{end}: {refusal}"));
        assert!(found.converged());
        let off = found.rho.mapv(f64::abs) - &end;
        assert!(off.iter().all(|gap| gap.abs() < 1.0e-4), "{} is not {end}", found.rho);
        let certificate = found.criterion_certificate.expect("its certificate");
        assert!(certificate.certifies(), "{}", certificate.summary());
        assert_eq!(certificate.hessian_psd(), Some(true), "{}", certificate.summary());
    }
}

/// `3e4 + 8u² + ρ₁⁴/36 − ½ρ₁²` with `u = ρ₀ − ρ₁²`: a curved valley from the saddle at the origin
/// to the minima at `(9, ±3)`, 2.25 below it.
fn valley(rho: &Array1<f64>) -> OuterEval {
    let (along, square) = (rho[1], rho[1] * rho[1]);
    let off = rho[0] - square;
    let cross = -32.0 * along;
    let bend = 16.0 * (4.0 * square - 2.0 * off) + square / 3.0 - 1.0;
    evaluation(
        3.0e4 + 8.0 * off * off + square * square / 36.0 - 0.5 * square,
        array![16.0 * off, cross * off + along * square / 9.0 - along],
        Some(array![[16.0, cross], [cross, bend]]),
    )
}

/// In a wide band, 0.3, the escape from the saddle ends at `(0, ⅛)`: the gradient there, 0.26, is
/// within the band, and the curvature is still indefinite. A search that reads no curvature stops
/// there at once, and the next certificate finds a saddle again. So from a certified saddle the
/// search goes on with the declared Hessian. Where no saddle is certified it stays first-order,
/// and the Hessian is asked for once, by the certificate (#2898).
#[test]
fn a_certified_saddle_turns_the_search_to_the_hessian_2939() {
    let origin = array![0.0, 0.0];
    for (start, solver, saddles) in [
        (origin.clone(), Solver::Arc, vec![origin]),
        (array![8.8, 2.95], Solver::Bfgs, vec![]),
    ] {
        let band = 1.0e-5 * (1.0 + 3.0e4);
        let face = array![20.0, 20.0];
        let problem = analytic(2, Derivative::Analytic)
            .with_prefer_gradient_only(true)
            .with_tolerance(band)
            .with_problem_size(167, 2)
            .with_bounds(-&face, face)
            .with_initial_rho(start);
        let mut objective = problem.closed_form(|rho: &Array1<f64>| Ok(valley(rho)));
        let found = problem
            .run(&mut objective, "a curved valley")
            .unwrap_or_else(|refusal| panic!("{refusal}"));
        assert_eq!(found.plan_used.solver, solver);
        let certificate = found.criterion_certificate.as_ref().expect("its certificate");
        assert!(certificate.certifies(), "{}", certificate.summary());
        assert_eq!(certificate.hessian_psd(), Some(true), "{}", certificate.summary());
        // The least curvature at the minimum is 0.0539, so a gradient within the band leaves at
        // most this much to gain.
        let left = band * band / (2.0 * 0.0538);
        assert!(found.final_value < 3.0e4 - 2.25 + left, "{} at {}", found.final_value, found.rho);

        let mut ends = objective.installed.clone();
        ends.retain(|rho| {
            let hessian = valley(rho).hessian.expect("a second derivative");
            hessian[[0, 0]] * hessian[[1, 1]] < hessian[[0, 1]] * hessian[[1, 0]]
        });
        ends.dedup();
        assert_eq!(ends, saddles, "the saddles a search ended at");
        if solver == Solver::Bfgs {
            let orders = objective.derivatives_asked();
            let second = |order: &&OuterEvalOrder| **order == OuterEvalOrder::ValueGradientHessian;
            assert_eq!(orders.iter().filter(second).count(), 1, "{orders:?}");
        }
    }
}

/// `½ρ²` over an inner problem with two modes, 2.6 apart. Every solve starts from what the one
/// before it left and ends in the other mode; reading the value solves nothing.
struct TwoModes {
    owns_its_mode: bool,
    in_the_upper: bool,
    installed: f64,
}

impl OuterObjective for TwoModes {
    fn capability(&self) -> OuterCapability {
        analytic(1, Derivative::Unavailable).capability()
    }

    fn eval_cost(&mut self, rho: &Array1<f64>) -> Result<f64, EstimationError> {
        Ok(0.5 * rho.dot(rho) + if self.in_the_upper { 2.6 } else { 0.0 })
    }

    fn eval(&mut self, rho: &Array1<f64>) -> Result<OuterEval, EstimationError> {
        let value = self.eval_cost(rho)?;
        self.in_the_upper = !self.in_the_upper;
        Ok(evaluation(value, rho.clone(), None))
    }

    fn finalize_outer_result(
        &mut self,
        rho: &Array1<f64>,
        _: &OuterPlan,
    ) -> Result<(), EstimationError> {
        self.installed = self.eval(rho)?.cost;
        Ok(())
    }

    fn terminal_eval_order(&self) -> Option<OuterEvalOrder> {
        self.owns_its_mode.then_some(OuterEvalOrder::ValueAndGradient)
    }

    fn reset(&mut self) {
        self.in_the_upper = false;
    }

    fn seed_inner_state(&mut self, _: &Array1<f64>) -> Result<SeedOutcome, EstimationError> {
        Ok(SeedOutcome::NoSlot)
    }
}

/// An objective that owns its coefficients is reset before they are installed and again before
/// they are certified, so both are of one mode, bit for bit. Without that the two solves end 2.6
/// apart (#2334).
#[test]
fn the_installed_mode_is_the_certified_one_2334() {
    for owns_its_mode in [true, false] {
        let mut objective = TwoModes { owns_its_mode, in_the_upper: false, installed: f64::NAN };
        // The box leaves less than one e-fold to either side, so the walk along level tails
        // evaluates nothing: each of its evaluations would change the mode once more.
        let problem = analytic(1, Derivative::Unavailable)
            .with_bounds(array![-0.9], array![0.9])
            .with_initial_rho(array![0.0]);
        let found = problem.run(&mut objective, "two modes").expect("it starts at the minimum");
        assert!(found.converged());
        let gap = (objective.installed - found.final_value).abs();
        assert_eq!(objective.installed.to_bits() == found.final_value.to_bits(), owns_its_mode);
        assert!(owns_its_mode || gap > 2.5, "{gap}");
    }
}
