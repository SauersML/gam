//! What a projected gradient is held to: which evaluations a stall may be read from, the band of
//! each coordinate, and what an exact Hessian adds.

use super::*;
use crate::estimate::outer_eval_capture::{CertificateCriterion, CertificateEvidence};
use ndarray::array;

/// Below the band of 1e-3 that [`walk`] claims by, so that a stall certifies wherever it is.
const SLOPE: f64 = 5.0e-4;

/// Walk the bridge of a line search over `trials`. After its `i`-th evaluation the solver reports
/// a step to the trial `accepted(i)`, if there is one. Told are the number of trials answered,
/// what ended the walk, and what the stall guard would end the search with.
fn walk(
    criterion: fn(f64) -> f64,
    start: f64,
    trials: &[f64],
    accepted: fn(usize) -> Option<usize>,
) -> (usize, Option<String>, CostStallExit) {
    let problem = analytic(1, Derivative::Unavailable);
    let mut objective = problem.closed_form(|rho: &Array1<f64>| {
        Ok(evaluation(criterion(rho[0]), array![SLOPE], None))
    });
    let ledger: Arc<AcceptedStepLedger> = Arc::default();
    let exit: Arc<Mutex<Option<CostStallExit>>> = Arc::default();
    let mut guard = CostStallGuard::new(&claim_band_config(1.0e-3), Arc::clone(&exit));
    let (mut at, mut cost) = (start, criterion(start));
    guard.observe_seed(&array![at], cost, value_representation_band(cost), SLOPE);
    let mut bridge = OuterFirstOrderBridge {
        cost_stall: Some(guard),
        cost_stall_bounds: Some((array![-30.0], array![30.0])),
        accepted_steps: Arc::clone(&ledger),
        incumbent: Some(OuterIncumbent { rho: array![at], cost, gradient: array![SLOPE] }),
        ..first_order_bridge(&mut objective, 1)
    };
    let (mut answered, mut stop) = (0, None);
    for (iter, &trial) in trials.iter().enumerate() {
        if let Err(stopped) = FirstOrderObjective::eval_grad(&mut bridge, &array![trial]) {
            stop = Some(stopped.into_message());
            break;
        }
        answered += 1;
        if let Some(step) = accepted(iter) {
            let decrease = cost - criterion(trials[step]);
            ledger.push(AcceptedOuterStep {
                iter,
                step_norm: (trials[step] - at).abs(),
                actual_decrease: decrease,
                predicted_decrease: decrease,
            });
            (at, cost) = (trials[step], criterion(trials[step]));
        }
    }
    let published = exit.lock().expect("no panic").take().expect("the start is published");
    (answered, stop, published)
}

/// The trials of a line search that closes in on one point differ by less than the values resolve,
/// and none of them is a step. The same trials taken as steps are a stall at the first, which the
/// solver reports one evaluation late. A step is told by its cost: the trials a solver looks at
/// after it, before it reports, are not where it stands.
#[test]
fn a_stall_is_read_from_accepted_steps_alone_2613() {
    let shallow = |rho: f64| -4996.7 + SLOPE * (rho - 12.0);
    let closing_in = Array1::from_shape_fn(24, |i| 12.0 + 2.0e-6 * 0.5_f64.powi(i as i32));
    let trials = closing_in.as_slice().expect("one block");

    let (answered, stop, published) = walk(shallow, 12.0, trials, |_| None);
    assert_eq!((answered, stop), (24, None));
    assert_eq!((published.iterations, published.rho[0]), (1, 12.0));

    let (answered, stop, published) = walk(shallow, 12.0, trials, Some);
    assert_eq!((answered, stop.as_deref()), (1, Some(COST_STALL_CONVERGED_SENTINEL)));
    assert!(published.claim.converged(), "{published:?}");

    let valley = |rho: f64| -100.0 + 2.0 * (rho - 11.0).abs();
    let trials = [11.0, 11.5, 10.5, 11.0, 11.0, 11.0, 11.0];
    let first_of_three = |i: usize| (i >= 2).then_some(if i == 2 { 0 } else { i });
    let (_, stop, published) = walk(valley, 16.9, &trials, first_of_three);
    assert!(stop.is_some());
    assert_eq!((published.value, published.rho[0]), (-100.0, 11.0));
}

/// The evidence of an evaluation whose gradient has these terms: of each penalty the rank, half
/// the energy, and half the slope of the Hessian's log-determinant.
fn terms(of_each: &[(usize, f64, f64)]) -> CertificateEvidence {
    let mut parts = penalty_parts(&Array1::zeros(of_each.len()));
    for (part, &(rank, energy, logdet)) in parts.iter_mut().zip(of_each) {
        part.rank = rank;
        part.fixed_beta = energy;
        part.logdet_h = logdet;
        part.logdet_s = -0.5 * rank as f64;
    }
    CertificateEvidence { parts, ..CertificateEvidence::default() }
}

/// A slope in `ρ` is a difference of terms no larger than half the penalty's rank and half its
/// energy, and `τ = tolerance·(1 + rank/2 + energy)` is what it is resolved to. Its rounding is
/// taken off and grows with the rows; neither they nor the criterion's value widen the band
/// (#2954). So the certificate never asks more than the search was told to reach, which is the
/// tolerance itself, wherever the search starts (#2613).
#[test]
fn a_slope_is_judged_on_the_scale_of_its_own_terms_2954() {
    let tolerance = 1.0e-5;
    for (rank, energy, logdet) in [(1, 0.0, 0.4), (8, 1.5, 2.25), (40, 30.0, 12.0)] {
        let tau = tolerance * (1.0 + 0.5 * rank as f64 + energy);
        let mut narrowest = tau;
        for n_obs in [2_000, 200_000, 20_000_000] {
            let config = OuterConfig {
                tolerance,
                problem_size: sized(n_obs, 12),
                ..OuterConfig::default()
            };
            let told = outer_gradient_tolerance(&config);
            assert_eq!((told.abs, told.rel_cost, told.rel_initial_grad), (tolerance, None, None));

            let bounds = [-5.0e3, 0.0, 1.8e13].map(|cost| {
                let criterion = CertificateCriterion {
                    cost,
                    fixed_beta: cost,
                    logdet_h: 0.0,
                    logdet_s: 0.0,
                    kkt: 0.0,
                    inner_residual_energy: None,
                };
                let evidence = CertificateEvidence {
                    criterion: Some(criterion),
                    ..terms(&[(rank, energy, logdet)])
                };
                let band = outer_certificate_band_at(&config, &array![1.0e-6], &evidence);
                assert_eq!(band.source, StationarityBoundSource::CoordinateBand);
                band.bound
            });
            assert_eq!(bounds, [bounds[0]; 3]);
            assert!(0.99 * tau < bounds[0] && bounds[0] <= narrowest, "{n_obs}: {bounds:?}");
            narrowest = bounds[0];
        }
    }
}

/// The certificate passes a gradient when each slope is within its own band. A coordinate that
/// published no terms is held to the tolerance, and one whose slope is zero holds nothing. A run
/// that orders the coordinates in its own way takes their terms with them.
#[test]
fn every_coordinate_is_held_to_its_own_band_2954() {
    let config = OuterConfig {
        tolerance: 1.0e-6,
        problem_size: sized(5_000, 20),
        ..OuterConfig::default()
    };
    let evidence = terms(&[(2, 0.1, 0.9), (30, 12.0, 3.0)]);
    let bands = outer_coordinate_bands(&config, 2, &evidence).expect("a declared size");
    let [first, second] = [0_usize, 1].map(|k| bands[k].expect("published terms").band());
    for a in [0.0, 0.5, 0.99, 1.01, 3.0] {
        for b in [0.0, 0.25, 0.98, 1.02, 10.0] {
            let slopes = array![a * first, -b * second];
            let bound = outer_certificate_band_at(&config, &slopes, &evidence).bound;
            assert_eq!(slopes.dot(&slopes).sqrt() <= bound, a <= 1.0 && b <= 1.0, "{a}, {b}");
        }
    }
    let swapped =
        OuterConfig { native_coordinate_order: Some(vec![1, 0]), ..config.clone() };
    let of_the_run = outer_coordinate_bands(&swapped, 2, &evidence).expect("a declared size");
    assert_eq!(of_the_run, [bands[1], bands[0]]);

    let tolerance = config.tolerance;
    let unsized_config = OuterConfig { tolerance, ..OuterConfig::default() };
    let of_one = terms(&[(2, 0.1, 0.9)]);
    let by_terms = StationarityBoundSource::CoordinateBand;
    let by_tolerance = StationarityBoundSource::SolverBand;
    for (config, evidence, slopes, bound, source) in [
        (&config, &of_one, array![0.0, 2.0 * tolerance], tolerance, by_terms),
        (&config, &of_one, array![0.0, 0.0], tolerance, by_terms),
        (&config, &of_one, array![0.5 * first, 0.0], first, by_terms),
        (&config, &terms(&[]), array![0.5 * first, 0.0], tolerance, by_tolerance),
        (&unsized_config, &of_one, array![0.5 * first, 0.0], tolerance, by_tolerance),
    ] {
        let band = outer_certificate_band_at(config, &slopes, evidence);
        assert_eq!((band.bound, band.source), (bound, source), "{slopes}");
    }
}

/// Log-determinants of 1e10 that cancel leave more rounding than the band asks for. A pass there
/// proves the slope to twice its rounding and says so; the label is that of the coordinate that
/// decides.
#[test]
fn a_slope_lost_in_rounding_is_labelled_2954() {
    let config = OuterConfig {
        tolerance: 1.0e-5,
        problem_size: sized(1_000, 10),
        ..OuterConfig::default()
    };
    let evidence = terms(&[(4, 1.0, 1.0e10), (8, 1.5, 2.25)]);
    let bands = outer_coordinate_bands(&config, 2, &evidence).expect("a declared size");
    let [lost, resolved] = [0_usize, 1].map(|k| bands[k].expect("published terms"));
    assert!(lost.is_arithmetic_limited() && lost.band() == lost.epsilon, "{lost:?}");
    assert!(!resolved.is_arithmetic_limited(), "{resolved:?}");
    let (at_its_rounding, by_terms) =
        (StationarityBoundSource::ArithmeticLimited, StationarityBoundSource::CoordinateBand);
    for (slopes, passes, source) in [
        (array![0.5 * lost.epsilon, 0.0], true, at_its_rounding),
        (array![3.0 * lost.epsilon, 0.0], false, at_its_rounding),
        (array![0.1 * lost.epsilon, 2.0 * resolved.band()], false, by_terms),
    ] {
        let band = outer_certificate_band_at(&config, &slopes, &evidence);
        assert_eq!((slopes.dot(&slopes).sqrt() <= band.bound, band.source), (passes, source));
    }
    assert!(!at_its_rounding.is_derived_standard() && by_terms.is_derived_standard());
}

/// At `ρ = 2e-6` the slope of `½ρ²` is far above the tolerance, and the decrease a Newton step
/// promises, 2e-12, far below what 5000 rows resolve. The exact Hessian certifies the point.
/// Without one it is refused, and the refusal says that the standard was out of reach: no
/// curvature is estimated in the place of an exact one (#2458). At `ρ = 1` the decrease is a half,
/// and the bound that follows, `√(1e-4/0.5)`, refuses.
#[test]
fn a_small_predicted_decrease_certifies_only_by_an_exact_hessian_2458() {
    let config = OuterConfig {
        tolerance: 1.0e-12,
        problem_size: sized(5_000, 1),
        ..OuterConfig::default()
    };
    let verdict = |exact: bool, rho: f64| {
        let curvature = if exact { Derivative::Analytic } else { Derivative::Unavailable };
        let mut objective = analytic(1, curvature).closed_form(|rho: &Array1<f64>| {
            let hessian = exact.then(|| array![[1.0]]);
            Ok(evaluation(0.5 * rho[0] * rho[0], rho.clone(), hessian))
        });
        objective.certified_at(&config, array![rho]).0
    };
    let certificate = verdict(true, 2.0e-6).expect("no decrease to be had");
    let rung = certificate.stationarity.rung();
    assert!(certificate.certifies(), "{}", certificate.summary());
    let rung = (rung.label.as_str(), rung.derived_standard);
    assert_eq!(rung, ("curvature-resolvability", true));
    assert!(certificate.stationarity.projected_norm() > config.tolerance);

    for (exact, rho, said) in [
        (false, 2.0e-6, "derived_standard=false"),
        (true, 1.0, "|Pg|=1.000e0 > bound=1.414e-2"),
    ] {
        let refusal = verdict(exact, rho).expect_err("not stationary").to_string();
        assert!(refusal.contains("NOT STATIONARY") && refusal.contains(said), "{refusal}");
    }
}
