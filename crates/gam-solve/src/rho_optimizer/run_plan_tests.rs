use super::*;
use ndarray::array;

// ─── What the certificate of a finished search says ───────────────

/// A gradient of another function than the value leads the search to a point that function is
/// stationary at. The certificate compares the two values there (#748, #752, #901).
#[test]
fn a_search_is_certified_where_its_value_and_its_gradient_are_of_one_function() {
    let bowl = |center: [f64; 2], rho: &Array1<f64>| {
        let away = rho - &Array1::from(center.to_vec());
        evaluation(0.5 * away.dot(&away), away, None)
    };
    let center = [3.0, -2.0];
    let problem = analytic(2, Derivative::Unavailable).with_initial_rho(array![1.0, 1.0]);
    let search = |of_the_value: [f64; 2]| {
        let mut objective = problem.objective((), move |_: &mut (), rho: &Array1<f64>, order| {
            Ok(bowl(if order == OuterEvalOrder::Value { of_the_value } else { center }, rho))
        });
        problem.run(&mut objective, "a bowl")
    };
    let found = search(center).expect("one function");
    let certificate = found.criterion_certificate.as_ref().expect("its certificate");
    assert!(certificate.certifies(), "{}", certificate.summary());
    assert!(certificate.lambdas_railed.is_empty(), "{}", certificate.summary());
    let refusal = search([0.0, 0.0]).expect_err("two functions");
    assert!(matches!(refusal, EstimationError::RemlDidNotConverge { .. }), "{refusal}");
}

#[test]
fn terminal_certification_does_not_change_outer_solution() {
    let problem = analytic(1, Derivative::Analytic)
        .with_initial_rho(array![1.5])
        .with_problem_size(8, 3);
    let bowl = |rho: &Array1<f64>| {
        let away = rho[0] - 0.25;
        Ok(evaluation(0.5 * away * away, array![away], Some(array![[1.0]])))
    };
    let config = problem.config();
    let claimed = run_outer_uncertified(&mut problem.closed_form(bowl), &config, "a bowl")
        .expect("the search alone");
    let certified =
        run_outer(&mut problem.closed_form(bowl), &config, "a bowl").expect("its certificate too");
    assert_eq!(claimed.rho, certified.rho);
    assert_eq!(claimed.final_value, certified.final_value);
    assert_eq!(claimed.iterations, certified.iterations);
    assert_eq!(claimed.final_grad_norm, certified.final_grad_norm);
}

/// Screening the candidates of several starts reads no Hessian, though the criterion has one.
#[test]
fn analytic_hessian_candidate_screening_requires_only_first_order_evidence_2414() {
    let mut objective = analytic(1, Derivative::Analytic).closed_form(|rho: &Array1<f64>| {
        Ok(evaluation(0.5 * rho[0] * rho[0], rho.clone(), Some(array![[1.0]])))
    });
    let claim = OuterResult::new(array![0.0], 0.0, 1, true, plan(&objective.capability()));
    let config = OuterConfig::default();
    let screened =
        CertifiedOuterCandidate::from_solver_claim(&mut objective, &config, "screening", claim);
    let candidate = screened.unwrap_or_else(|(_, error)| panic!("{error}")).0;
    let certificate = candidate.criterion_certificate.expect("its certificate");
    assert!(certificate.certifies(), "{}", certificate.summary());
    assert_eq!(objective.asked[0].0, OuterEvalOrder::Value);
    assert_eq!(objective.derivatives_asked(), [OuterEvalOrder::ValueAndGradient]);
}

/// A first-order search asks for the Hessian once, at the point it returns (#2359). A Hessian that
/// isn't the criterion's is found out there: along its direction of descent the criterion doesn't
/// fall, and the verdict on the curvature is withdrawn (#2612, #2748). No minimum is shown then, so
/// the slope is followed further out; otherwise no other point is looked at. The plan names what
/// the search walked on, which isn't the certificate's evidence (#2641).
#[test]
fn the_hessian_is_asked_once_and_compared_with_the_criterion_2359() {
    for (bend, declared, first_order, solver) in [
        (2.0, 2.0, true, Solver::Bfgs),
        (2.0, -1.0, true, Solver::Bfgs),
        (0.0, -1.0, false, Solver::Arc),
    ] {
        let problem = analytic(1, Derivative::Analytic)
            .with_prefer_gradient_only(first_order)
            .with_initial_rho(array![0.0])
            .with_max_iter(1);
        let mut objective = problem.closed_form(|rho: &Array1<f64>| {
            let value = 1.0 + 0.5 * bend * rho[0] * rho[0];
            Ok(evaluation(value, array![bend * rho[0]], Some(array![[declared]])))
        });
        let found = problem.run(&mut objective, "a declared Hessian").expect("stationary at 0");
        assert_eq!(found.plan_used.solver, solver);
        assert!(found.plan_used.to_string().contains("search_hessian_source="));
        let curvature = found.criterion_certificate.expect("its certificate").curvature;
        let contradicted = matches!(curvature, CurvatureEvidence::CriterionContradicted);
        assert_eq!(contradicted, bend != declared, "{bend} declared as {declared}: {curvature:?}");
        if first_order {
            let second = OuterEvalOrder::ValueGradientHessian;
            let with_hessian = |(order, _): &&(OuterEvalOrder, Array1<f64>)| *order == second;
            let asked: Vec<_> = objective.asked.iter().filter(with_hessian).collect();
            assert!(matches!(asked[..], [(_, at)] if *at == found.rho), "{asked:?}");
            let mut after = objective.asked.iter().skip_while(|(order, _)| *order != second);
            let elsewhere = after.any(|(order, rho)| {
                *order != OuterEvalOrder::Value && *rho != found.rho
            });
            assert_eq!(elsewhere, contradicted);
        }
    }
}

#[test]
fn definiteness_is_told_only_of_a_finite_hessian() {
    for (hessian, definite) in [
        (Array2::eye(3), Some(true)),
        (array![[1.0, 2.0], [2.0, 1.0]], Some(false)),
        (Array2::zeros((0, 0)), None),
        (array![[f64::NAN]], None),
    ] {
        assert_eq!(certificate_hessian_is_psd_at_resolution(&hessian, 0.0), definite, "{hessian}");
    }
}

/// `½gᵀH⁻¹g`: a residual in a stiff direction promises nothing, one in a flat direction much
/// (#2253).
#[test]
fn a_newton_step_promises_less_the_stiffer_its_direction() {
    let promise = |hessian: Array2<f64>, gradient: Array1<f64>| {
        newton_predicted_decrease(&hessian, &gradient)
    };
    let mixed = promise(array![[4.0, 0.0], [0.0, 100.0]], array![2.0, 20.0]).expect("a decrease");
    assert!((mixed - 2.5).abs() < 1.0e-4, "{mixed}");
    let stiff = promise(array![[1.0e6, 0.0], [0.0, 1.0e6]], array![0.0717, 0.0]);
    assert!(stiff.is_some_and(|decrease| decrease < 1.0e-8), "{stiff:?}");
    let flat = promise(array![[1.0e-9, 0.0], [0.0, 1.0]], array![0.05, 0.0]);
    assert!(flat.is_some_and(|decrease| decrease > 1.0), "{flat:?}");
    assert_eq!(promise(Array2::eye(2), array![1.0]), None);
    assert_eq!(promise(array![[f64::NAN]], array![1.0]), None);
}

#[test]
fn certificate_rail_detection_uses_outer_box() {
    let ends = array![gam_problem::LOG_STRENGTH_MAX, 0.0, gam_problem::LOG_STRENGTH_MIN];
    for (config, rho, strengths, railed) in [
        (cube(3, 30.0), array![29.8, 0.0, -29.6], 3, vec![0, 2]),
        // Only the leading coordinates are log-strengths.
        (cube(3, 30.0), array![29.8, 0.0, -29.6], 1, vec![0]),
        (cube(3, 5.0), array![4.9, -4.7, 0.0], 3, vec![0, 1]),
        // Without a declared box the edges are those of the supported strengths.
        (OuterConfig::default(), ends, 3, vec![0, 2]),
    ] {
        assert_eq!(certificate_railed_lambdas(&rho, strengths, &config), railed, "{rho}");
    }
}

/// `½ρ₀² + slope·ρ₁`: a slope out of the box is balanced by the edge, and a slope inside is not.
#[test]
fn a_slope_out_of_the_box_is_no_descent() {
    for (edge, rho, slope, railed) in [
        (5.0, array![0.0, 5.0], -7.0, Some(vec![1])),
        (5.0, array![2.5, 5.0], -7.0, None),
        (30.0, array![0.0, 1.0], 0.0, Some(vec![])),
    ] {
        let mut objective =
            analytic(2, Derivative::Unavailable).closed_form(move |rho: &Array1<f64>| {
                let value = 0.5 * rho[0] * rho[0] + slope * rho[1];
                Ok(evaluation(value, array![rho[0], slope], None))
            });
        let (verdict, _) = objective.certified_at(&cube(2, edge), rho.clone());
        let Some(railed) = railed else {
            let refusal = verdict.expect_err("a slope inside the box");
            assert!(matches!(refusal, EstimationError::RemlDidNotConverge { .. }), "{refusal}");
            continue;
        };
        let certificate = verdict.unwrap_or_else(|error| panic!("{rho}: {error}"));
        assert!(certificate.certifies(), "{}", certificate.summary());
        assert_eq!(certificate.lambdas_railed, railed);
        let stationarity = &certificate.stationarity;
        assert!(stationarity.projected_norm() <= stationarity.bound());
        assert_eq!(stationarity.raw_norm() > stationarity.bound(), slope != 0.0);
    }
}

/// `1 + e^{−ρ₀} + ½ρ₁²` at the edge 6: what the tail has left, 2.5e-3, is below the resolution
/// `1/(2n)`. The certificate states the rounding of the value there as it does inside.
#[test]
fn a_certificate_at_an_edge_states_its_values_rounding() {
    let config = OuterConfig {
        model_domain_bounds: Some((array![-30.0, -30.0], array![6.0, 30.0])),
        problem_size: sized(100, 5),
        ..OuterConfig::default()
    };
    let mut objective = analytic(2, Derivative::Analytic).closed_form(|rho: &Array1<f64>| {
        let tail = (-rho[0]).exp();
        let hessian = array![[tail, 0.0], [0.0, 1.0]];
        let value = 1.0 + tail + 0.5 * rho[1] * rho[1];
        Ok(OuterEval {
            inner_beta_hint: Some(array![tail, 0.0]),
            ..evaluation(value, array![-tail, rho[1]], Some(hessian))
        })
    });
    let (verdict, _) = objective.certified_at(&config, array![6.0, 0.0]);
    let certificate = verdict.expect("a settled tail at its edge");
    assert_eq!(certificate.stationarity.rails().len(), 1, "{}", certificate.summary());
    let band = certificate.value_band.expect("the rounding of the value");
    assert!(band > 0.0 && band < 1.0e-12, "{band:e}");
}

/// Beside an unpolished coordinate the refusal says where to go on: the coordinate whose slope the
/// edge balances is held there (#2392), and one at an edge whose slope leads inside stays free
/// (#2454).
#[test]
fn only_a_coordinate_balanced_by_its_edge_is_frozen_2392() {
    let (edge, inside) = ((30.0, 30.0), (-30.0, 30.0));
    for (centers, rho, boxes) in [
        (vec![0.0], array![30.0, 5.0], vec![edge, inside]),
        (vec![26.0, 0.0], array![30.0, 30.0, 5.0], vec![edge, inside, inside]),
    ] {
        let n = rho.len();
        let mut objective = analytic(n, Derivative::Analytic).closed_form(|rho: &Array1<f64>| {
            let tail = (-rho[0]).exp();
            let mut told = evaluation(tail, Array1::zeros(n), Some(Array2::eye(n)));
            told.gradient[0] = -tail;
            for (k, center) in (1..n).zip(&centers) {
                told.gradient[k] = rho[k] - center;
                told.cost += 0.5 * told.gradient[k] * told.gradient[k];
            }
            if let Some(hessian) = told.hessian.as_mut() {
                hessian[[0, 0]] = tail;
            }
            let mut beta = Array1::zeros(n);
            beta[0] = tail;
            told.inner_beta_hint = Some(beta);
            Ok(told)
        });
        let (verdict, claim) = objective.certified_at(&cube(n, 30.0), rho.clone());
        assert!(verdict.is_err(), "ρ = {rho} is unpolished");
        let next = claim.reseed.expect("the edge is held");
        assert_eq!((next.kind, next.rho), (CertifyReseedKind::ActiveSet, rho));
        let (lower, upper) = next.bounds.expect("a smaller box");
        for (k, bounds) in boxes.into_iter().enumerate() {
            assert_eq!((lower[k], upper[k]), bounds, "coordinate {k} of {n}");
        }
    }
}

/// `A(−q + ½q²)` with `q = e^{12−ρ}` is least at 12 and level at its upper edge, where it falls
/// inwards. The refusal there names a lower point with a slope, and the search from it arrives. A
/// criterion without a Hessian gets there too.
#[test]
fn wrong_rail_pullback_recovers_gradient_only_objective_2392() {
    let criterion = |rho: &Array1<f64>| {
        let q = (12.0 - rho[0]).exp();
        OuterEval {
            inner_beta_hint: Some(array![q]),
            ..evaluation(1.0e4 * (-q + 0.5 * q * q), array![1.0e4 * (q - q * q)], None)
        }
    };
    let problem =
        analytic(1, Derivative::Unavailable).with_bounds(array![-30.0], array![30.0]);
    let formula = |rho: &Array1<f64>| Ok(criterion(rho));
    let edge = array![29.9];
    let refusal = audit_stationary_point_in(
        &mut problem.closed_form(formula),
        problem.config(),
        edge.clone(),
        "the wrong edge",
    )
    .expect_err("the criterion falls inwards");
    let next = refusal.result.reseed.expect("a point further in");
    assert_eq!(next.kind, CertifyReseedKind::WrongRail);
    let next = next.rho;
    let there = criterion(&next);
    assert!(next[0] < edge[0] && there.cost < criterion(&edge).cost, "{next}");
    assert!(there.gradient[0] > 1.0e-3, "{next} has the slope {}", there.gradient[0]);

    let problem = problem.with_initial_rho(next);
    let found =
        problem.run(&mut problem.closed_form(formula), "from there").expect("the minimum");
    assert!((found.rho[0] - 12.0).abs() < 1.0e-3, "{}", found.rho);
    let certificate = found.criterion_certificate.as_ref().expect("its certificate");
    assert!(certificate.certifies(), "{}", certificate.summary());
}

/// `½ρ²` with 5,000 rows at a tolerance of 1e-12: a projected gradient of 2e-6 is above the raw
/// band, but its Newton step has nothing left to win (#2091). At 1 it has.
#[test]
fn a_point_with_nothing_left_to_win_is_certified_above_the_raw_band() {
    let config = OuterConfig {
        tolerance: 1.0e-12,
        problem_size: sized(5_000, 1),
        ..OuterConfig::default()
    };
    for (rho, settled) in [(2.0e-6, true), (1.0, false)] {
        let mut objective = analytic(1, Derivative::Analytic).closed_form(|rho: &Array1<f64>| {
            Ok(evaluation(0.5 * rho[0] * rho[0], rho.clone(), Some(array![[1.0]])))
        });
        let (verdict, _) = objective.certified_at(&config, array![rho]);
        assert_eq!(verdict.is_ok(), settled, "at {rho}");
        if let Ok(certificate) = verdict {
            assert!(certificate.certifies(), "{}", certificate.summary());
            assert!(certificate.stationarity.projected_norm() > 1.0e-12);
        }
    }
}

/// The search's last evaluation started from another point's inner mode and says that the point is
/// all but stationary. The certificate resets the criterion and reads what it says afresh, of the
/// link parameter behind the strengths too.
#[test]
fn a_certificate_reads_nothing_the_search_left_behind_2309() {
    #[derive(Default)]
    struct Criterion {
        resets: usize,
        fresh: Vec<Array1<f64>>,
    }
    let problem = analytic(2, Derivative::Analytic)
        .with_psi_dim(1)
        .with_tolerance(1.0e-6);
    let mut objective = problem
        .objective(Criterion::default(), |state: &mut Criterion, theta: &Array1<f64>, order| {
            if order == OuterEvalOrder::Value {
                return Ok(OuterEval::value_only(10.0, 2, None));
            }
            let (slope, bend) = if state.resets == 0 { (0.5, 1.25e8) } else { (37.0, 1.0) };
            if state.resets > 0 {
                state.fresh.push(theta.clone());
            }
            Ok(evaluation(10.0, array![0.0, slope], Some(array![[1.0, 0.0], [0.0, bend]])))
        })
        .with_reset(|state: &mut Criterion| state.resets += 1)
        .with_terminal_eval_order(OuterEvalOrder::ValueGradientHessian);
    let theta = array![0.2, -0.8];
    let mut claim = OuterResult::new(theta.clone(), 10.0, 1, true, plan(&objective.capability()));
    let verdict =
        certify_outer_optimality(&mut objective, &problem.config(), "a stale claim", &mut claim);
    assert!(verdict.is_err(), "a slope of 37 is descent");
    assert_eq!(objective.state.resets, 1);
    assert_eq!(objective.state.fresh, [theta]);
    assert_eq!(claim.final_gradient(), Some(&array![0.0, 37.0]));
}

/// A criterion level at 80, whose score is the difference of two terms of that size. Without a
/// Hessian the score is judged by the rounding of its own terms (#2954), which is more than the
/// tolerance asked for.
#[test]
fn a_score_is_zero_within_the_rounding_of_its_own_terms_2269() {
    use crate::estimate::outer_eval_capture::{
        CertificateEvidence, RhoGradientParts, record_certificate_parts,
    };
    let parts = |residual: f64| RhoGradientParts {
        index: 0,
        lambda: 1.0,
        block_quadratic: 0.0,
        rank: 160,
        penalty_share: None,
        dim: 160,
        fixed_beta: 0.0,
        logdet_h: 80.0,
        frozen_logdet_h: 80.0,
        mode_response_logdet_h: 0.0,
        logdet_s: -80.0,
        total: residual,
    };
    let config = OuterConfig {
        tolerance: 1.0e-14,
        problem_size: sized(1_000, 10),
        ..OuterConfig::default()
    };
    let evidence = CertificateEvidence { parts: vec![parts(0.0)], ..Default::default() };
    let bands = outer_coordinate_bands(&config, 1, &evidence).expect("a declared size");
    let band = bands[0].as_ref().expect("the parts of the score");
    assert!(band.is_arithmetic_limited());
    let rounding = band.epsilon;

    let judged = |residual: f64| {
        let mut objective =
            analytic(1, Derivative::Unavailable).closed_form(move |_: &Array1<f64>| {
                record_certificate_parts(&[parts(residual)]);
                Ok(evaluation(80.0, array![residual], None))
            });
        objective.certified_at(&config, array![0.0]).0
    };
    let certificate = judged(0.5 * rounding).expect("a level criterion");
    assert!(certificate.certifies(), "{}", certificate.summary());
    let stationarity = &certificate.stationarity;
    // The residual is a term of the score too and widens the band by its own rounding.
    assert!((0.0..=1.0e-12 * rounding).contains(&(stationarity.bound() - rounding)));
    assert!(stationarity.projected_norm() <= stationarity.bound());
    assert_eq!(stationarity.rung().label, "arithmetic-limited");
    assert!(!stationarity.rung().derived_standard);
    assert!(judged(3.0 * rounding).is_err());
}

/// The gradient reports a slope of 3.2e-2 along a coordinate without curvature. Where the value
/// stays the same over a whole unit of log-strength the slope is an error and is left out; where
/// the value moves with it the point is not stationary.
#[test]
fn a_slope_the_value_does_not_follow_is_left_out_2299() {
    const SLOPE: f64 = 3.2e-2;
    let problem = analytic(2, Derivative::Analytic).with_tolerance(1.0e-6);
    for (followed, settled) in [(0.0, true), (SLOPE, false)] {
        let mut objective = problem.closed_form(move |rho: &Array1<f64>| {
            let value = 1.0 + 0.5 * rho[0] * rho[0] + followed * rho[1];
            let hessian = array![[1.0, 0.0], [0.0, 0.0]];
            Ok(evaluation(value, array![rho[0], SLOPE], Some(hessian)))
        });
        match objective.certified_at(&problem.config(), array![0.0, 0.0]).0 {
            Ok(certificate) => {
                assert!(settled && certificate.certifies(), "{}", certificate.summary());
                let stationarity = &certificate.stationarity;
                assert!(stationarity.projected_norm() <= stationarity.bound());
                assert!(stationarity.projected_norm() < 0.5 * SLOPE);
            }
            Err(refusal) => {
                assert!(!settled, "{refusal}");
                assert!(matches!(refusal, EstimationError::RemlDidNotConverge { .. }));
            }
        }
    }
}

/// A linear criterion is stationary nowhere, and the refusal names the standard it applied
/// (#2458, #2688).
#[test]
fn a_claimed_optimum_of_a_linear_criterion_is_refused_2458() {
    const SLOPE: f64 = 0.042;
    let problem = analytic(1, Derivative::Analytic)
        .with_tolerance(1.0e-10)
        .with_problem_size(1_000, 1);
    let band = outer_stationarity_band_and_rung(&problem.config());
    assert!(matches!(band.source, StationarityBoundSource::SolverBand));
    assert!(band.bound < SLOPE, "{:e}", band.bound);
    let mut objective = problem.closed_form(|rho: &Array1<f64>| {
        Ok(evaluation(-982.0 + SLOPE * rho[0], array![SLOPE], Some(array![[0.0]])))
    });
    let (verdict, _) = objective.certified_at(&problem.config(), array![0.0]);
    let refusal = verdict.expect_err("a slope everywhere").to_string();
    assert!(refusal.contains("NOT STATIONARY"), "{refusal}");
    assert!(refusal.contains("rung=curvature-resolvability derived_standard=true"), "{refusal}");
}

/// A search with a held coordinate has no descent along it. The model still has, where its slope
/// leads into the model's box, and both the screening and the certificate say so.
#[test]
fn a_held_coordinate_is_judged_in_the_models_box_2514() {
    let config = OuterConfig {
        search_bounds_override: Some((array![1.0], array![1.0])),
        ..cube(1, 5.0)
    };
    let (model, search) =
        (outer_model_domain_bounds_template(&config, 1), outer_search_bounds_template(&config, 1));
    let (rho, slope) = (array![1.0], array![26.0]);
    assert_eq!(rail_projected_gradient_norm(&rho, &slope, Some(&search)), 0.0);
    assert_eq!(rail_projected_gradient_norm(&rho, &slope, Some(&model)), 26.0);
    assert!(certificate_railed_coordinates(&rho, &config).is_empty());

    for (face, settled) in [(5.0, true), (-5.0, false)] {
        let problem = analytic(1, Derivative::Analytic)
            .with_bounds(array![-5.0], array![5.0])
            .with_initial_rho(array![face]);
        let mut objective = problem.closed_form(|rho: &Array1<f64>| {
            Ok(evaluation(-4.0 * rho[0], array![-4.0], Some(array![[1.0]])))
        });
        let mut config = problem.config();
        config.search_bounds_override = Some((array![face], array![face]));
        let capability = objective.capability();
        let the_plan = plan(&capability);
        let ended =
            run_outer_with_plan(&mut objective, &config, "held", &capability, &the_plan, false)
                .expect("a search");
        let mut end = match (ended, settled) {
            (PlanRunOutcome::Converged(end), true) | (PlanRunOutcome::Exhausted(end), false) => end,
            _ => panic!("the screening at {face} should say {settled}"),
        };
        assert!(objective.asked.contains(&(OuterEvalOrder::ValueAndGradient, array![face])));
        objective.asked.clear();
        let verdict = certify_outer_optimality(&mut objective, &config, "held", &mut end);
        assert!(objective.asked.contains(&(OuterEvalOrder::ValueGradientHessian, array![face])));
        assert_eq!(verdict.is_ok(), settled, "at {face}");
        let certificate = verdict.ok().or(end.criterion_certificate).expect("its measurement");
        assert_eq!(certificate.stationarity.raw_norm(), 4.0);
        assert_eq!(certificate.stationarity.projected_norm(), if settled { 0.0 } else { 4.0 });
    }
}

/// Curvature that is negative by less than the gradient's own error doesn't stand against a
/// certificate. A caller that asks for a local minimum asks for a measured one.
#[test]
fn a_local_minimum_is_certified_by_measured_curvature_alone_979() {
    use CertificationFidelity::{Mint, Screening};
    let certificate = |curvature, curvature_floor| OuterCriterionCertificate {
        stationarity: OuterStationarityCertificate::AnalyticGradient {
            grad_norm: 0.1,
            projected_grad_norm: 0.1,
            bound: 0.25,
            rung: CertifiedRung { label: "solver-band".to_string(), derived_standard: false },
        },
        curvature,
        lambdas_railed: Vec::new(),
        railed_facts: Vec::new(),
        newton_polish: None,
        curvature_floor,
        criterion_error: None,
        value_band: None,
    };
    let within_the_error = CurvatureFloorClearance {
        interior_min_eigenvalue: -0.05,
        gradient_floor: 0.1,
        floored_min_eigenvalue: 0.05,
        measured_resolution: 0.0,
        decided_at_resolution: f64::EPSILON.sqrt(),
        cleared: true,
    };
    let unresolved =
        certificate(CurvatureEvidence::Measured { psd: false }, Some(within_the_error));
    let measured = certificate(CurvatureEvidence::Measured { psd: true }, None);
    let absent = certificate(CurvatureEvidence::NotAvailable, None);
    assert!(unresolved.certifies());
    for (certificate, asked, fidelity, enough) in [
        (&unresolved, true, Screening, true),
        (&unresolved, true, Mint, false),
        (&unresolved, false, Mint, true),
        (&measured, true, Mint, true),
        (&absent, true, Mint, false),
    ] {
        let meets = certificate_meets_curvature_requirement(certificate, asked, fidelity);
        assert_eq!(meets, enough, "{:?}, asked: {asked}", certificate.curvature);
    }
}

/// One iteration doesn't reach the minimum of a quartic. The refusal carries the point the search
/// got to.
#[test]
fn a_search_out_of_iterations_hands_back_where_it_got() {
    let problem = analytic(1, Derivative::Analytic)
        .with_initial_rho(array![5.0])
        .with_max_iter(1);
    let mut objective = problem.closed_form(|rho: &Array1<f64>| {
        let away = rho[0] - 0.5;
        let bend = array![[12.0e6 * away.powi(2)]];
        Ok(evaluation(1.0e6 * away.powi(4), array![4.0e6 * away.powi(3)], Some(bend)))
    });
    let refusal = problem.run(&mut objective, "a quartic").expect_err("one iteration");
    let EstimationError::RemlDidNotConverge { rho_checkpoint, .. } = refusal else {
        panic!("{refusal}");
    };
    let reached = rho_checkpoint[0];
    assert!((reached - 0.5).abs() > 1.0e-6 && reached.abs() < 5.0, "{reached}");
}

#[test]
fn a_gradient_of_the_wrong_length_is_named() {
    let problem = analytic(2, Derivative::Unavailable)
        .with_initial_rho(Array1::zeros(2))
        .with_max_iter(1);
    let mut objective =
        problem.closed_form(|_: &Array1<f64>| Ok(evaluation(0.0, Array1::zeros(1), None)));
    let refusal =
        problem.run(&mut objective, "a short gradient").expect_err("one slope of two").to_string();
    for part in ["gradient length mismatch", "got 1", "expected 2"] {
        assert!(refusal.contains(part), "{refusal}");
    }
}

// ─── The bridges between the criterion and the solvers ────────────

/// Every request of the trust region is about a point it hasn't accepted. A row that can't be
/// represented there says that the step was too long; a broken criterion ends the fit.
#[test]
fn a_refused_point_shortens_the_step_and_a_broken_criterion_ends_the_fit_2627() {
    let at = array![1.0];
    for row_refused in [true, false] {
        let mut objective =
            analytic(1, Derivative::Analytic).closed_form(move |_: &Array1<f64>| {
                Err(if row_refused {
                    EstimationError::PirlsRowGeometryUnrepresentable {
                        row: 0,
                        quantity: "saturated Bernoulli row inconsistent with response",
                        eta: -10240.0,
                        value: 0.0,
                    }
                } else {
                    EstimationError::InvalidInput("broken at every point".to_string())
                })
            });
        let mut bridge = second_order_bridge(&mut objective, 1);
        let of_the_value = ZerothOrderObjective::eval_cost(&mut bridge, &at).err();
        let of_the_slope = FirstOrderObjective::eval_grad(&mut bridge, &at).err();
        let of_the_bend = SecondOrderObjective::eval_hessian(&mut bridge, &at).err();
        assert!(!row_refused || matches!(
            of_the_bend.as_ref().and_then(|error| error.downcast_ref::<EstimationError>()),
            Some(EstimationError::PirlsRowGeometryUnrepresentable { eta, .. }) if *eta == -10240.0
        ));
        for error in [of_the_value, of_the_slope, of_the_bend] {
            let error = error.expect("a refusal");
            assert_eq!(error.is_recoverable(), row_refused, "{}", error.message());
            assert_eq!(error.is_fatal(), !row_refused, "{}", error.message());
        }
    }
}

#[test]
fn the_trust_region_gets_the_order_it_asks_for_or_a_fatal_error() {
    let at = array![1.0];
    for hessian in [Some(array![[2.0]]), None] {
        let mut objective = analytic(1, Derivative::Analytic).closed_form(|rho: &Array1<f64>| {
            Ok(evaluation(rho[0] * rho[0], array![2.0 * rho[0]], hessian.clone()))
        });
        {
            let mut bridge = second_order_bridge(&mut objective, 1);
            let first = FirstOrderObjective::eval_grad(&mut bridge, &at).expect("a gradient");
            assert_eq!((first.value, first.gradient), (1.0, array![2.0]));
            match SecondOrderObjective::eval_hessian(&mut bridge, &at) {
                Ok(second) => {
                    assert_eq!((second.value, second.gradient), (1.0, array![2.0]));
                    assert!(second.hessian.is_some() && second.hessian == hessian);
                }
                Err(error) => {
                    assert!(hessian.is_none() && error.is_fatal(), "{}", error.message());
                    assert!(error.message().contains("declared an analytic outer Hessian"));
                }
            }
        }
        assert_eq!(
            objective.derivatives_asked(),
            [OuterEvalOrder::ValueAndGradient, OuterEvalOrder::ValueGradientHessian]
        );
    }
}

/// A stall at a finite point leaves the verdict to the trust region, which sees the Hessian: at an
/// edge the criterion is level at (#1237) or still falls out of (#1082), and at a saddle inside
/// (#979).
#[test]
fn a_finite_stall_hands_its_hessian_on_and_claims_nothing_1237() {
    for (at, slope, bend, fall, steps) in [
        (-10.0, 1.0, 1.0, 0.0, 2),
        (-10.0, 1.0, 1.0, 1.0, 8),
        (0.0, 0.0, -1.0, 0.0, 2),
    ] {
        let mut value = 1.0 + fall;
        let mut objective =
            analytic(1, Derivative::Analytic).closed_form(move |_: &Array1<f64>| {
                value -= fall;
                Ok(evaluation(value, array![slope], Some(array![[bend]])))
            });
        let (mut bridge, ledger, exit) =
            guarded_bridge(&mut objective, &claim_band_config(1.0e-3), (array![-10.0], array![10.0]));
        for step in 0..steps {
            let sample = eval_accepted_hessian_3017(&mut bridge, &ledger, &array![at], step)
                .unwrap_or_else(|stop| panic!("step {step}: {}", stop.message()));
            assert_eq!(sample.hessian, Some(array![[bend]]));
        }
        let published = exit.lock().unwrap().take().expect("a checkpoint");
        assert_eq!(published.rho, array![at]);
        assert!(!published.claim.converged());
    }
}

/// Two strengths rest at their edge and a third still descends: a stop falls back to the last
/// accepted step, not to the start.
#[test]
fn the_checkpoint_follows_accepted_steps_beside_bound_pinned_coordinates() {
    let mut objective = analytic(3, Derivative::Analytic).closed_form(|rho: &Array1<f64>| {
        let gradient = array![1.0, 1.0, rho[2]];
        Ok(evaluation(0.5 * rho[2] * rho[2], gradient, Some(Array2::eye(3))))
    });
    let bounds = (Array1::from_elem(3, -10.0), Array1::from_elem(3, 10.0));
    let (mut bridge, ledger, exit) =
        guarded_bridge(&mut objective, &claim_band_config(1.0e-3), bounds);
    for (step, last) in [4.0, 2.0, 1.0].into_iter().enumerate() {
        let point = array![-10.0, -10.0, last];
        eval_accepted_hessian_3017(&mut bridge, &ledger, &point, step).expect("an accepted step");
        let published = exit.lock().unwrap().clone().expect("a checkpoint");
        assert_eq!((published.rho, published.value), (point, 0.5 * last * last));
    }
}

/// After one feasible point every trial is refused, priced at infinity or by name (#2735). A
/// refusal whose model still promised something lets the trust region shorten its step (#3018);
/// the first that promised nothing ends the run at the feasible point, unclaimed.
#[test]
fn a_run_of_refused_trials_ends_at_the_feasible_point_1237() {
    const REASON: &str = "the classes are separated here";
    for named in [false, true] {
        let mut objective =
            analytic(1, Derivative::Analytic).closed_form(move |rho: &Array1<f64>| {
                if rho[0] == 0.0 {
                    Ok(evaluation(1.0, array![1.0e-9], Some(array![[1.0]])))
                } else if named {
                    Err(EstimationError::TrialPointRefused { reason: REASON.to_string() })
                } else {
                    Ok(OuterEval::infeasible(1))
                }
            });
        let (mut bridge, ledger, exit) =
            guarded_bridge(&mut objective, &claim_band_config(1.0e-3), (array![-10.0], array![10.0]));
        SecondOrderObjective::eval_hessian(&mut bridge, &array![0.0]).expect("the feasible point");
        report_accepted_trial_3017(&ledger, 0);
        let mut refused = || {
            SecondOrderObjective::eval_hessian(&mut bridge, &array![-10.0])
                .expect_err("no sample of a refused trial")
        };
        for promised in [ADAPTING_DECREASE, ADAPTING_DECREASE, NO_MODEL_DECREASE] {
            let error = refused();
            assert!(error.is_recoverable(), "{}", error.message());
            assert_eq!(error.message().contains(REASON), named, "{}", error.message());
            ledger.push_refused(promised);
        }
        assert_eq!(refused().into_message(), ARC_INFEASIBLE_STALL_SENTINEL);
        let published = exit.lock().unwrap().take().expect("a checkpoint");
        assert_eq!((published.rho, published.value), (array![0.0], 1.0));
        assert!(!published.claim.converged());
    }
}

/// A line search hears why a trial was refused, the second time without another evaluation.
#[test]
fn a_line_search_hears_why_its_trial_was_refused_2735() {
    const REASON: &str = "no inner mode at this trial";
    for named in [true, false] {
        let mut objective =
            analytic(1, Derivative::Unavailable).closed_form(move |_: &Array1<f64>| {
                if named {
                    Err(EstimationError::TrialPointRefused { reason: REASON.to_string() })
                } else {
                    Ok(OuterEval::infeasible(1))
                }
            });
        let mut bridge = first_order_bridge(&mut objective, 1);
        let mut refused = || {
            let error = ZerothOrderObjective::eval_cost(&mut bridge, &array![0.5])
                .expect_err("no value of a refused trial");
            assert!(error.is_recoverable());
            error.message().to_string()
        };
        let told = refused();
        assert!(told.contains(if named { REASON } else { "non-finite cost" }), "{told}");
        assert_eq!(refused(), told);
        assert_eq!(objective.asked.len(), 1);
    }
}

/// The line search's own model promises `5e-4·ρ` for a trial at `ρ`. A trial that promises more
/// than the resolution of the start's value, 1.1e-5, reaches no verdict; the first that doesn't
/// ends the search at its start (#3018).
#[test]
fn a_line_search_into_refused_points_ends_at_its_start() {
    let start = array![0.0];
    let mut objective = analytic(1, Derivative::Unavailable)
        .closed_form(|_: &Array1<f64>| Ok(OuterEval::infeasible(1)));
    let Stall { guard, exit } = Stall::starting(1.0e-3, start.clone(), 10.0, 5.0e-4, None);
    let mut bridge = OuterFirstOrderBridge {
        cost_stall: Some(guard),
        cost_stall_bounds: Some((array![-10.0], array![10.0])),
        incumbent: Some(OuterIncumbent {
            rho: start.clone(),
            cost: 10.0,
            gradient: array![-5.0e-4],
        }),
        ..first_order_bridge(&mut objective, 1)
    };
    let mut refused = |rho: f64| {
        ZerothOrderObjective::eval_cost(&mut bridge, &array![rho]).expect_err("a refused trial")
    };
    for rho in [4.0, 2.0, 1.0] {
        let error = refused(rho);
        assert!(error.is_recoverable(), "at {rho}: {}", error.message());
    }
    assert_eq!(refused(1.0e-3).into_message(), COST_STALL_CONVERGED_SENTINEL);
    let published = exit.lock().unwrap().take().expect("a checkpoint");
    assert_eq!((published.rho, published.value, published.grad_norm), (start, 10.0, 5.0e-4));
    assert!(published.claim.converged());
}

// ─── The stall guard ──────────────────────────────────────────────

/// A stall guard at the start of a search, and what it would end the search with. Each value it
/// sees is resolved to `1e-6·(1 + |V|)`.
struct Stall {
    guard: CostStallGuard,
    exit: Arc<Mutex<Option<CostStallExit>>>,
}

impl Stall {
    fn starting(
        band: f64,
        start: Array1<f64>,
        value: f64,
        residual: f64,
        convex: Option<bool>,
    ) -> Self {
        let exit: Arc<Mutex<Option<CostStallExit>>> = Arc::default();
        let mut guard = CostStallGuard::new(&claim_band_config(band), Arc::clone(&exit));
        let resolution = 1.0e-6 * (1.0 + value.abs());
        guard.observe_second_order_seed(&start, value, resolution, residual, convex);
        Self { guard, exit }
    }

    /// A refused trial whose model promised `decrease`.
    fn refused(&mut self, decrease: f64) -> CostStallVerdict {
        self.guard.observe_infeasible(&array![-10.0], decrease)
    }

    /// An accepted step to `rho` whose model promised nothing.
    fn stepped(
        &mut self,
        rho: f64,
        value: f64,
        residual: f64,
        convex: Option<bool>,
    ) -> CostStallVerdict {
        let point = array![rho];
        let sample = StallSample {
            point: &point,
            value,
            resolution: 1.0e-6 * (1.0 + value.abs()),
            grad_norm: residual,
            trusted: true,
            curvature_psd: convex,
        };
        self.guard.observe(sample, NO_MODEL_DECREASE)
    }

    fn published(&self) -> CostStallExit {
        self.exit.lock().unwrap().clone().expect("a checkpoint")
    }
}

/// The rule is [`opt::StallMonitor`]'s and tested there. The guard adds what is this criterion's:
/// the certificate's band, below which a stall is claimed and above which it never is.
#[test]
fn a_stall_is_claimed_below_the_certificates_band_alone_2817() {
    let mut stall = Stall::starting(1.0e-3, array![0.0], 10.0, 5.0e-4, None);
    assert!(matches!(stall.refused(ADAPTING_DECREASE), CostStallVerdict::Continue));
    assert!(matches!(stall.refused(NO_MODEL_DECREASE), CostStallVerdict::Converged));
    let published = stall.published();
    assert_eq!((published.rho, published.value), (array![0.0], 10.0));
    assert_eq!(published.grad_norm, 5.0e-4);
    assert!(published.claim.converged());

    // A gradient of an unfinished inner solve (#1426), one with descent left (#509), and one just
    // above the band: each is let go on once, and stopped unclaimed where it only repeats itself.
    for (value, residual) in [(10.0, 10.9), (-6.0e2, 2.0), (-1.0e3, 1.2e-3)] {
        let mut stall = Stall::starting(1.0e-3, array![0.0], value, residual, None);
        assert!(residual > stall.guard.stationarity_band());
        assert!(matches!(stall.refused(ADAPTING_DECREASE), CostStallVerdict::Continue));
        let first = stall.refused(NO_MODEL_DECREASE);
        assert!(matches!(first, CostStallVerdict::StuckKeepDescending { .. }), "{first:?}");
        assert!(matches!(stall.refused(ADAPTING_DECREASE), CostStallVerdict::Continue));
        let again = stall.refused(NO_MODEL_DECREASE);
        assert!(matches!(again, CostStallVerdict::FlatValleyStall { .. }), "{again:?}");
        assert_eq!(stall.guard.stuck_escapes(), 1);
        assert!(stall.guard.unprogressing_stop().is_some());
        assert!(!stall.published().claim.converged());
    }

    // Values that scatter by 1e-3 over steps of any size say nothing about the gradient (#2241,
    // #2456).
    for step in [1.0e-3, 1.0e-4, 1.0e-9] {
        let mut stall = Stall::starting(1.0e-9, array![0.0], 10.0, 0.5, None);
        for (k, scatter) in [(1.0, 8.0e-4), (2.0, 4.0e-4), (3.0, 1.0e-3)] {
            let verdict = stall.stepped(k * step, 10.0 + scatter, 0.5, None);
            assert!(!matches!(verdict, CostStallVerdict::Converged), "{verdict:?} at {step}");
        }
        assert!(!stall.published().claim.converged());
    }
}

/// A saddle isn't claimed however small its gradient is, over finite trials (#2357) and refused
/// ones (#2316). The minimum found behind it is.
#[test]
fn a_stall_at_a_saddle_goes_on_2357() {
    let mut stall = Stall::starting(1.0e-3, array![5.4], 100.0, 5.0e-4, Some(false));
    for rho in [10.7, 10.8, 10.9] {
        let verdict = stall.stepped(rho, 100.5, 5.0e-4, Some(true));
        assert!(matches!(verdict, CostStallVerdict::Continue), "{verdict:?} at {rho}");
        let verdict = stall.refused(NO_MODEL_DECREASE);
        assert!(matches!(verdict, CostStallVerdict::Continue), "{verdict:?} beside {rho}");
        assert!(!stall.published().claim.converged());
    }
    let settled = stall.stepped(6.1, 99.0, 4.0e-4, Some(true));
    assert!(matches!(settled, CostStallVerdict::Converged), "{settled:?}");
    let published = stall.published();
    assert_eq!(published.rho, array![6.1]);
    assert!(published.claim.converged());
}

/// A search led from a low start to a corner of the box where the criterion is flat and far higher
/// hands back its start: a slope of zero up there is no optimum.
#[test]
fn a_flat_corner_far_above_the_start_is_not_handed_back_1355() {
    let mut stall = Stall::starting(1.0e-3, array![0.0], -231.86, 2.5, None);
    let first = stall.stepped(10.0, 587.84, 0.0, None);
    assert!(matches!(first, CostStallVerdict::StuckKeepDescending { .. }), "{first:?}");
    let again = stall.stepped(10.0, 587.84, 0.0, None);
    assert!(matches!(again, CostStallVerdict::FlatValleyStall { .. }), "{again:?}");
    let published = stall.published();
    assert_eq!((published.rho, published.value), (array![0.0], -231.86));
    assert!(!published.claim.converged());
}

/// An edge without a multiplier holds nothing back: the direction into the box still counts.
#[test]
fn an_edge_takes_its_direction_out_only_with_a_slope_2316() {
    let (lower, upper) = (array![0.0, -2.0], array![2.0, 2.0]);
    let hessian = array![[-1.0, 0.0], [0.0, 2.0]];
    for (slope, convex) in [(0.0, false), (1.0, true)] {
        let verdict = reduced_hessian_psd_at_point(
            &array![0.0, 0.0],
            &array![slope, 0.0],
            &hessian,
            Some((&lower, &upper)),
            0.0,
        );
        assert_eq!(verdict, Some(convex), "slope {slope}");
    }
}

#[path = "run_plan_single_start_tests.rs"]
mod run_plan_single_start_tests;

#[path = "run_plan_dominated_plateau_2953_tests.rs"]
mod run_plan_dominated_plateau_2953_tests;

#[path = "run_plan_ladder_continuation_2980_tests.rs"]
mod run_plan_ladder_continuation_2980_tests;

#[path = "run_plan_saddle_escape_tests.rs"]
mod run_plan_saddle_escape_tests;

#[path = "stratum_boundary_2939_tests.rs"]
mod stratum_boundary_2939_tests;

#[path = "run_plan_certificate_face_tests.rs"]
mod run_plan_certificate_face_tests;

#[path = "criterion_invariance_certificate_tests_2676.rs"]
mod criterion_invariance_certificate_tests_2676;

#[path = "run_plan_stationarity_band_tests.rs"]
mod run_plan_stationarity_band_tests;

#[path = "newton_decrement_certificate_2954_tests.rs"]
mod newton_decrement_certificate_2954_tests;

#[path = "arc_curvature_stationary_2817_tests.rs"]
mod arc_curvature_stationary_2817_tests;

#[path = "arc_rejected_trials_3017_tests.rs"]
mod arc_rejected_trials_3017_tests;

#[path = "cost_stall_objective_band_3018_tests.rs"]
mod cost_stall_objective_band_3018_tests;

#[path = "run_plan_refusal_tests.rs"]
mod run_plan_refusal_tests;
