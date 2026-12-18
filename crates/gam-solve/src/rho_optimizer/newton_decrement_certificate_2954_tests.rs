//! Where the curvature is known and the route declares its size, the certificate asks how far the
//! criterion can still fall, by the Newton decrement `λ̂² = gᵀH⁻¹g`, and compares that with the
//! least decrease the data can tell from none, `τ = 1/(2n)`, less the error of the value itself
//! (#2954). A band on the slope that grows with the value, `10⁻³·(1 + |V|)`, stood here once: a
//! value summed over `n` rows grows with them, and so more and more went through it.

use super::*;
use crate::estimate::outer_eval_capture::{
    CertificateCriterion, CertificateEvidence, InnerFactorCondition, record_certificate_criterion,
};
use crate::model_types::{NewtonPolishRecord, RailFaceKind};
use crate::rho_optimizer::decrement_bands::{
    DecrementVerdictNotTaken, OuterDecrementDecision, outer_decrement_verdict,
};
use gam_linalg::roundoff::accumulation_growth;
use ndarray::array;

const ROWS: usize = 2_000;
const N: f64 = ROWS as f64;
const COEFFICIENTS: usize = 10;
const TAU: f64 = 0.5 / N;
/// More than the rounding of a difference of two values, which are all near `0.6·N`.
const ROUNDING: f64 = 64.0 * f64::EPSILON * 0.6 * N;

/// The value, the slope and the curvature of a criterion per row.
type Formula = fn(f64) -> [f64; 3];

/// A search that ends on a criterion summed over `rows` rows, with what its route declares.
#[derive(Clone, Copy)]
struct Claim {
    rows: usize,
    bounds: [f64; 2],
    /// Whether the lower and the upper bound are limits of the model. Any other bound is where the
    /// numbers end and says nothing about the data (#2627).
    limits: [bool; 2],
    /// The certified point of an earlier fit that the search was offered.
    parent: Option<f64>,
    published: fn(&OuterEval),
}

const CLAIM: Claim = Claim {
    rows: ROWS,
    bounds: [-20.0, 20.0],
    limits: [false; 2],
    parent: None,
    published: |told| publish(told, 0.0),
};

fn summed(rows: usize, n_params: usize) -> OuterProblem {
    OuterProblem::new(n_params)
        .with_gradient(Derivative::Analytic)
        .with_hessian(Derivative::Analytic)
        .with_tolerance(1.0e-3)
        .with_problem_size(rows, COEFFICIENTS)
}

impl Claim {
    /// The verdict on a search that ends at `start`, and where it leaves the search.
    fn judged(
        self,
        start: f64,
        formula: impl Fn(f64) -> [f64; 3],
    ) -> (Result<OuterCriterionCertificate, EstimationError>, f64) {
        let problem = summed(self.rows, 1)
            .with_bounds(array![self.bounds[0]], array![self.bounds[1]])
            .with_limit_faces(vec![self.limits[0]], vec![self.limits[1]]);
        let config = OuterConfig {
            initial_rho: self.parent.map(|rho| array![rho]),
            initial_rho_is_prior_terminal_certificate: self.parent.is_some(),
            ..problem.config()
        };
        let n = self.rows as f64;
        let criterion = |rho: &Array1<f64>| {
            let [value, slope, curvature] = formula(rho[0]).map(|part| n * part);
            Ok(evaluation(value, array![slope], Some(array![[curvature]])))
        };
        let mut search = problem.closed_form(criterion).publishing(self.published);
        let (verdict, end) = search.certified_at(&config, array![start]);
        (verdict, end.rho[0])
    }

    /// The Newton steps from `start` to the point the decrement certifies, and that point.
    fn polished(
        self,
        start: f64,
        formula: impl Fn(f64) -> [f64; 3],
    ) -> (NewtonPolishRecord, f64) {
        let (verdict, end) = self.judged(start, formula);
        let certificate = verdict.unwrap_or_else(|error| panic!("from {start:e}: {error}"));
        assert_eq!(certificate.stationarity.rung().label, "newton-decrement");
        (certificate.newton_polish.expect("the steps are recorded"), end)
    }
}

fn quadratic(rho: f64) -> [f64; 3] {
    [0.6 + 0.5 * rho * rho, rho, 1.0]
}

/// A criterion that falls towards `∞`: `3e-2` over all rows is left of it at 5, and a Newton step
/// goes one e-fold.
fn tail(rho: f64) -> [f64; 3] {
    let left = 3.0e-2 / N * (5.0 - rho).exp();
    [0.6 + left, -left, left]
}

// ─── What the verdict compares ───────────────────────────────

fn judge(
    rows: usize,
    curvature: f64,
    slope: f64,
    cost: f64,
    evidence: &CertificateEvidence,
) -> Result<OuterDecrementDecision, DecrementVerdictNotTaken> {
    let config = OuterConfig { problem_size: sized(rows, COEFFICIENTS), ..OuterConfig::default() };
    outer_decrement_verdict(&config, &array![[curvature]], &array![slope], &[], cost, evidence)
}

/// The evidence of an evaluation whose inner solve is exact and whose slope is one term.
fn exact(slope: f64) -> CertificateEvidence {
    CertificateEvidence {
        parts: penalty_parts(&array![slope]),
        inner_residual: Some(inner_error(0.0)),
        ..CertificateEvidence::default()
    }
}

/// Another unit of the response adds a constant to the criterion.
#[test]
fn a_constant_added_to_the_criterion_changes_no_verdict_2954() {
    for (rows, cost) in [(2_000, 10.0), (2_000, 1.0e6), (20_000, 10.0), (20_000, 1.0e6)] {
        for (share, certified) in [(0.9, true), (1.1, false)] {
            let slope = (share * 0.5 / rows as f64).sqrt();
            let found = judge(rows, 1.0, slope, cost, &exact(slope)).expect("all is published");
            assert_eq!(found.verdict.is_certified(), certified, "{found:?}");
        }
    }
}

/// A slope of `1e-9` along a curvature of `1e-13` leaves `λ̂² = 1e-5`, a fiftieth of `τ`. When it is
/// what two terms of `1e6` leave of each other, their rounding alone moves `λ̂²` by ten times `τ`.
#[test]
fn a_slope_is_as_uncertain_as_its_terms_2954() {
    let told = exact(1.0e-9);
    let [fixed_beta, logdet_h] = [1.0e6, -1.0e6 + 1.0e-9];
    let mut cancelling = told.clone();
    cancelling.parts[0].fixed_beta = fixed_beta;
    cancelling.parts[0].logdet_h = logdet_h;
    cancelling.parts[0].total = fixed_beta + logdet_h;
    for (evidence, certified) in [(told, true), (cancelling, false)] {
        let found = judge(1_000, 1.0e-13, 1.0e-9, 1.0, &evidence).expect("all is published");
        assert_eq!(found.verdict.is_certified(), certified, "{found:?}");
    }
}

/// The tolerance is `τ = 5e-4` less the error of the value: the rounding of its terms, half the
/// error of the log determinant's factor, and what the inner solve left. Where the arithmetic
/// cannot resolve half of `τ` its own error is the tolerance. An error above `τ`, or one that
/// nobody stated, gives no verdict.
#[test]
fn the_error_of_the_value_is_charged_term_by_term_2954() {
    let judged = |decrement: f64,
                  terms: Option<(f64, f64)>,
                  factor: Option<f64>,
                  inner: Option<f64>| {
        let slope = f64::sqrt(decrement);
        let evidence = CertificateEvidence {
            criterion: terms.map(|(fixed_beta, logdet_h)| CertificateCriterion {
                cost: fixed_beta + logdet_h,
                fixed_beta,
                logdet_h,
                logdet_s: 0.0,
                kkt: 0.0,
                inner_residual_energy: None,
            }),
            inner_factor: factor.map(|logdet_forward_error| InnerFactorCondition {
                logdet_forward_error,
                penalty_forward_error: 0.0,
            }),
            inner_residual: inner.map(inner_error),
            ..exact(slope)
        };
        judge(1_000, 1.0, slope, 1.0, &evidence)
    };
    let halves = Some((0.5, 0.5));
    let cancelling = |size: f64| Some((size, 1.0 - size));
    for (decrement, terms, factor, inner, certified, limited) in [
        (4.0e-4, None, None, 0.0, true, false),
        (4.0e-4, None, None, 2.0e-4, false, false),
        (4.0e-4, halves, Some(0.0), 0.0, true, false),
        (4.0e-4, halves, Some(4.0e-4), 0.0, false, false),
        (4.0e-4, cancelling(6.0e8), Some(0.0), 0.0, false, false),
        (3.0e-4, cancelling(1.4e9), Some(0.0), 0.0, true, true),
    ] {
        let found = judged(decrement, terms, factor, Some(inner)).expect("a verdict");
        assert_eq!(found.verdict.is_certified(), certified, "{found:?}");
        assert_eq!(found.tolerance.arithmetic_limited(), limited, "{found:?}");
    }
    let refused = |terms, factor, inner| {
        judged(4.0e-4, terms, factor, inner).expect_err("an error that is not known or too large")
    };
    let unstated = refused(halves, None, Some(0.0));
    assert_eq!(unstated, DecrementVerdictNotTaken::NoLogdetForwardError);
    assert_eq!(refused(None, None, None), DecrementVerdictNotTaken::NoInnerResidual);
    let hidden = refused(halves, Some(1.0), Some(0.0));
    let DecrementVerdictNotTaken::ObjectiveNotResolvable { band_f, tau_stat } = hidden else {
        panic!("{hidden}");
    };
    assert!(band_f > tau_stat);
}

// ─── What the certificate does with it ───────────────────────

/// Close to the minimum the decrease left is below the rounding of the value. An evaluation that
/// does not say what its slope is the sum of has no bands, and its slope is judged instead.
#[test]
fn the_decrement_decides_where_the_terms_are_published_2954() {
    let silent: fn(&OuterEval) = |_| {};
    for rows in [2_000, 20_000, 200_000] {
        for (published, decides) in [(CLAIM.published, true), (silent, false)] {
            let claim = Claim { rows, published, ..CLAIM };
            let certificate = claim.judged(1.0e-9, quadratic).0.expect("a minimum");
            let rung = certificate.stationarity.rung();
            assert_eq!(rung.label.starts_with("newton-decrement"), decides, "{rung:?}");
            assert!(rung.derived_standard || !decides, "{rung:?}");
        }
    }
}

/// The step from `5e-4` lowers the criterion by `n·1.25e-7`: by `τ` at 2,000 rows, and by a million
/// times `τ` at 2,000,000.
#[test]
fn a_decrease_the_data_can_tell_is_taken_2954() {
    let start = 5.0e-4;
    for rows in [2_000, 20_000, 200_000, 2_000_000] {
        let (polish, end) = Claim { rows, ..CLAIM }.polished(start, quadratic);
        assert!(end.abs() <= 4.0 * f64::EPSILON * start, "{rows} rows end at {end:e}");
        assert_eq!(polish.decreases.len(), 1, "{polish:?}");
        assert!(!polish.settled, "{polish:?}");
    }
}

/// `λ̂² = 1.8e-4` at `±3e-4` is within `τ`. The step to the minimum is taken all the same, so that a
/// fit does not depend on the side its search came from. Only the certified point of an earlier
/// fit stays bit by bit when the search resumes there (#3002), and so does a point whose step
/// raises the criterion.
#[test]
fn a_certified_point_takes_the_step_it_still_has_3002() {
    let start = 3.0e-4;
    let rising: Formula = |rho| [0.6 + 0.5 * (rho - 3.0e-4).powi(2), rho, 1.0];
    let cases: [(f64, Option<f64>, Formula, bool); 5] = [
        (start, None, quadratic, true),
        (-start, None, quadratic, true),
        (start, Some(2.0e-4), quadratic, true),
        (start, Some(start), quadratic, false),
        (start, None, rising, false),
    ];
    for (start, parent, formula, steps) in cases {
        let (verdict, end) = Claim { parent, ..CLAIM }.judged(start, formula);
        let polish = verdict.expect("certified where it starts").newton_polish;
        assert_eq!(polish.is_some(), steps, "{polish:?}");
        if steps {
            assert!(end.abs() <= 4.0 * f64::EPSILON * start.abs(), "{end:e}");
        } else {
            assert_eq!(end, start);
        }
    }
}

/// `λ̂² = 2.0e-4` is within `τ`, and not within what an inner solve that is `1e-4` off leaves of it.
/// The point is one an earlier fit certified, which stays where it is as long as it certifies.
#[test]
fn the_error_of_the_inner_solve_can_cost_a_point_its_certificate_2954() {
    let start = 3.16e-4;
    let claim = Claim { parent: Some(start), ..CLAIM };
    let (verdict, end) = claim.judged(start, quadratic);
    assert!(verdict.expect("within the tolerance").newton_polish.is_none());
    assert_eq!(end, start);
    let claim = Claim { published: |told| publish(told, 1.0e-4), ..claim };
    let (polish, end) = claim.polished(start, quadratic);
    assert_eq!(polish.decreases.len(), 1, "{polish:?}");
    assert!(end.abs() <= 1.0e-6 * start, "{end:e}");
}

/// With an error of `40·τ` in the value the curvature certifies, and the certificate still says how
/// far above the minimum its value can be: a basis fitted there is compared with a larger one by
/// that bound (#3993). The decrease left is `½·n·ρ²`, `4e-3` and `9e-3`, and `λ̂²` is twice that,
/// once below the error and once above it.
#[test]
fn a_point_certified_at_the_error_of_its_value_records_the_bound_3993() {
    for start in [2.0e-3, 3.0e-3] {
        let claim = Claim { published: |told| publish(told, 40.0 * TAU), ..CLAIM };
        let (verdict, end) = claim.judged(start, quadratic);
        let certificate = verdict.expect("the decrease left is below the error");
        assert_eq!(certificate.stationarity.rung().label, "curvature-resolvability");
        assert_eq!(end, start);
        let bound = certificate.criterion_error.expect("the decrement bounds the decrease left");
        let left = 0.5 * N * start * start;
        assert!((left..=2.1 * left).contains(&bound.decrease_left), "{bound:?}");
        assert!(bound.value_band >= 40.0 * TAU, "{bound:?}");
    }
}

/// `λ̂² = 1.5` tolerances is not certified, although the decrease left is half of it. At 180,000
/// rows the tolerance is the rounding of the value, and that decrease is below it: no trial could
/// show it. The full step is taken if it doesn't raise the value by more than the rounding and its
/// end certifies.
#[test]
fn a_step_whose_decrease_is_below_the_rounding_settles_the_point_3012() {
    let rows = 180_000;
    let n = rows as f64;
    let rounding = accumulation_growth(rows + COEFFICIENTS * COEFFICIENTS) * 0.6 * n;
    let tolerance = rounding.max(0.5 / n - rounding);
    assert_eq!(tolerance, rounding);
    let start = (1.5 * tolerance / n).sqrt();
    let published = |told: &OuterEval| {
        publish(told, 0.0);
        record_certificate_criterion(CertificateCriterion {
            cost: told.cost,
            fixed_beta: told.cost,
            logdet_h: 0.0,
            logdet_s: 0.0,
            kkt: 0.0,
            inner_residual_energy: None,
        });
    };
    let (polish, end) = Claim { rows, published, ..CLAIM }.polished(start, quadratic);
    assert_eq!(polish.decreases.len(), 1, "{polish:?}");
    assert!(polish.settled, "{polish:?}");
    assert!((polish.lambda_sq_before / (1.5 * tolerance) - 1.0).abs() <= 1.0e-12, "{polish:?}");
    assert!(end.abs() <= 4.0 * f64::EPSILON * start, "{end:e}");
}

/// Steps are taken as long as each lowers the criterion, also where the decrement shrinks slower
/// than at Newton's quadratic rate or grows (#3012): a third derivative as large as the second; a
/// tail that turns up again at 13, before its bound, which lies higher; and a narrow bump of the
/// curvature, off which the first step leads to five times the decrement.
#[test]
fn a_walk_goes_on_while_the_criterion_falls_3012() {
    let steep: Formula = |rho| {
        [0.6 + 5.0e-6 * (rho.exp() - 1.0 - rho), 5.0e-6 * (rho.exp() - 1.0), 5.0e-6 * rho.exp()]
    };
    let turning: Formula = |rho| {
        let [fall, rise] = [10.0 - rho, rho - 16.0].map(|way: f64| 1.5e-5 * way.exp());
        [0.6 + fall + rise, rise - fall, fall + rise]
    };
    let bump: Formula = |rho| {
        let z = (rho - 5.0) / 0.1;
        let ln_cosh = z.abs() + (-2.0 * z.abs()).exp().ln_1p() - std::f64::consts::LN_2;
        let height = z.cosh().powi(-2) / 0.1;
        [
            0.6 + 5.0e-6 * (0.5 * rho * rho + 0.1 * ln_cosh),
            5.0e-6 * (rho + z.tanh()),
            5.0e-6 * (1.0 + height),
        ]
    };
    for (formula, start, limits, minimum, steps) in [
        (steep, 1.5, [false; 2], 0.0, 3),
        (turning, 10.0, [true; 2], 13.0, 2),
        (bump, 5.0, [false; 2], 1.0, 2),
    ] {
        let (polish, end) = Claim { limits, ..CLAIM }.polished(start, formula);
        assert!(polish.decreases.len() >= steps && polish.rails.is_empty(), "{polish:?}");
        // One more step would lead to the minimum, up to the change of the curvature on the way.
        let step = (polish.lambda_sq_after / (N * formula(minimum)[2])).sqrt();
        let off = (end - minimum).abs();
        assert!(off <= 2.0 * step + 64.0 * f64::EPSILON * (1.0 + minimum), "{end} for {minimum}");
    }
}

/// The full step on `ln cosh ρ` leads from 1.5 to −3.5 and raises the criterion; half of it lowers
/// it. That counts as soon as it is above the rounding of the value, and on the second criterion,
/// where every step brings less than `τ`, too (#3012).
#[test]
fn a_step_that_raises_the_criterion_is_halved_3012() {
    for scale in [5.0e-4, 1.1e-7] {
        let (polish, end) = Claim { limits: [true; 2], ..CLAIM }.polished(1.5, |rho| {
            [0.6 + scale * rho.cosh().ln(), scale * rho.tanh(), scale * rho.cosh().powi(-2)]
        });
        let half = 1.5 - 0.5 * f64::sinh(1.5) * f64::cosh(1.5);
        let decrease = N * scale * (f64::cosh(1.5).ln() - half.cosh().ln());
        assert!((polish.decreases[0] - decrease).abs() <= ROUNDING, "{polish:?}");
        assert!(polish.decreases.len() >= 2, "{polish:?}");
        if scale < 1.0e-6 {
            assert!(polish.decreases.iter().all(|&step| step < TAU), "{polish:?}");
            assert!(!polish.settled, "{polish:?}");
        }
        // `λ̂² = n·scale·sinh²ρ`.
        let reach = (polish.lambda_sq_after / (N * scale)).sqrt();
        assert!(polish.lambda_sq_after <= TAU && end.abs() <= reach + 1.0e-14, "{end:e}");
    }
}

/// A level value whose slope and curvature promise a decrease is no evidence about the point: the
/// decrement is set aside and the slope is judged by its own band (#3228). On a way to a bound that
/// is no limit of the model the refusal names the decrement and that bound.
#[test]
fn a_decrement_the_criterion_contradicts_is_set_aside_3228() {
    let start = 5.0e-4;
    let refused = |limits| {
        let (verdict, end) = Claim { limits, ..CLAIM }.judged(start, |rho| [0.6, rho, 1.0]);
        assert_eq!(end, start);
        verdict.expect_err("a slope of one with nothing gained along it").to_string()
    };
    let named = refused([false; 2]);
    assert!(named.contains("Newton-decrement above tolerance after polish"), "{named}");
    assert!(named.contains("after 0 Newton step(s)"), "{named}");
    let judged = refused([true; 2]);
    assert!(judged.contains("NOT STATIONARY"), "{judged}");

    let claim = Claim { limits: [true; 2], ..CLAIM };
    let (verdict, end) = claim.judged(0.0, |_| [0.6, 2.5e-7, 5.0e-8]);
    let certificate = verdict.expect("a slope within its band");
    assert_eq!(certificate.stationarity.rung().label, "coordinate-band");
    assert_eq!(end, 0.0);
}

// ─── Bounds ──────────────────────────────────────────────────

/// One step along the tail takes `1 − 1/e` of the decrease left, which is no quadratic rate. The
/// bound ahead is a limit of the model and holds the rest, so the point is put on it.
#[test]
fn a_tail_is_put_on_the_bound_that_is_its_limit_2954() {
    let (verdict, end) = Claim { limits: [true; 2], ..CLAIM }.judged(5.0, tail);
    let certificate = verdict.expect("the bound certifies");
    assert_eq!(certificate.stationarity.rung().label, "newton-decrement");
    assert_eq!(end, 20.0);
    let on_the_limit = |fact: &crate::model_types::RailedCoordinateFact| {
        fact.index == 0 && fact.face == RailFaceKind::LimitModel
    };
    assert!(certificate.railed_facts.iter().any(on_the_limit), "{:?}", certificate.railed_facts);
    let polish = certificate.newton_polish.expect("the step and the rail are recorded");
    let [step] = polish.decreases[..] else { panic!("{polish:?}") };
    let share = 1.0 - (-1.0_f64).exp();
    assert!((step - polish.lambda_sq_before * share).abs() <= ROUNDING, "{polish:?}");
    let [rail] = &polish.rails[..] else { panic!("{polish:?}") };
    assert_eq!((rail.index, rail.to, rail.steps_before), (0, 20.0, 1));
    assert_eq!(rail.face, RailFaceKind::LimitModel);
    assert!(rail.decrease > TAU, "{rail:?}");
}

/// Penalties of one term ride out together, tied so that to put one alone on its bound costs more
/// than it gains: the two margins of a tensor smooth, and the end of a clamped tensor search with
/// two more strengths that sit a hair below their optimum and head outward too. The path of the
/// projected Newton step takes the tail to its bounds and leaves the others.
#[test]
fn a_tail_of_several_penalties_goes_to_its_bounds_together_2954() {
    let (tie, optimum) = (1.0e-3, -10.4 + 1.0e-5);
    for (inside, tails, start) in [(0_usize, 2_usize, 5.0_f64), (2, 3, 15.7)] {
        let strengths = inside + tails;
        let told = |rho: &Array1<f64>| {
            let mut value = 0.6;
            let mut gradient = Array1::<f64>::zeros(strengths);
            let mut hessian = Array2::<f64>::zeros((strengths, strengths));
            for k in 0..inside {
                let off = rho[k] - optimum;
                value += tie * off * off;
                gradient[k] += 2.0 * tie * off;
                hessian[[k, k]] += 2.0 * tie;
            }
            for k in inside..strengths {
                let left = 3.0e-2 / (tails as f64 * N) * (start - rho[k]).exp();
                value += left;
                gradient[k] -= left;
                hessian[[k, k]] += left;
            }
            for k in inside + 1..strengths {
                let gap = rho[k] - rho[k - 1];
                value += tie * gap * gap;
                for (i, side) in [(k, 1.0), (k - 1, -1.0)] {
                    gradient[i] += 2.0 * tie * gap * side;
                    hessian[[i, i]] += 2.0 * tie;
                }
                hessian[[k, k - 1]] -= 2.0 * tie;
                hessian[[k - 1, k]] -= 2.0 * tie;
            }
            evaluation(N * value, gradient * N, Some(hessian * N))
        };
        let bound = Array1::from_elem(strengths, 20.0);
        let problem = summed(ROWS, strengths)
            .with_bounds(-&bound, bound)
            .with_limit_faces(vec![true; strengths], vec![true; strengths]);
        let begin = Array1::from_shape_fn(strengths, |k| if k < inside { -10.4 } else { start });
        let mut search =
            problem.closed_form(|rho: &Array1<f64>| Ok(told(rho))).publishing(CLAIM.published);
        let (verdict, end) = search.certified_at(&problem.config(), begin.clone());
        let certificate = verdict.expect("the tail on its bounds certifies");
        assert_eq!(certificate.stationarity.rung().label, "newton-decrement");
        let rails = certificate.newton_polish.expect("the rails are recorded").rails;
        assert!(!rails.is_empty());
        for rail in &rails {
            assert!(rail.index >= inside && rail.to == 20.0, "{rails:?}");
            assert_eq!(rail.face, RailFaceKind::LimitModel);
        }
        assert!(end.rho.iter().take(inside).all(|rho| (rho - optimum).abs() < 1.0e-3));
        // The others of the tail arrive with the first one, up to the rounding of the step.
        let on_the_bounds =
            Array1::from_shape_fn(strengths, |k| if k < inside { end.rho[k] } else { 20.0 });
        assert!(end.final_value - told(&on_the_bounds).cost <= TAU, "{}", end.rho);
        assert!(end.final_value < told(&begin).cost);
    }
}

/// No point is put on a bound that is no limit of the model (#2627). The tail is followed until what
/// is left of it is below `τ`: up, and down where the data do not identify the fit without a
/// penalty. With the bound at 10 that is not reached, and the refusal names the bound.
#[test]
fn a_tail_is_followed_and_not_put_on_a_bound_that_is_no_limit_3012() {
    let falling: Formula = |rho| {
        let [value, slope, curvature] = tail(-rho);
        [value, -slope, curvature]
    };
    let cases: [(Formula, f64, [bool; 2]); 2] =
        [(tail, 5.0, [true, false]), (falling, -5.0, [false, true])];
    for (formula, start, limits) in cases {
        let (polish, end) = Claim { limits, ..CLAIM }.polished(start, formula);
        assert!(polish.rails.is_empty() && polish.decreases.len() > 1, "{polish:?}");
        assert!((7.0..20.0).contains(&end.abs()), "{end}");
        let left = N * (formula(end)[0] - 0.6);
        assert!((polish.lambda_sq_after - left).abs() <= ROUNDING, "{polish:?} and {left:e}");
    }
    let claim = Claim { bounds: [-20.0, 10.0], limits: [true, false], ..CLAIM };
    let (verdict, end) = claim.judged(5.0, tail);
    let refusal = verdict.expect_err("the tail goes on behind the bound");
    let EstimationError::RemlDidNotConverge { stationarity_standard, .. } = &refusal else {
        panic!("{refusal}");
    };
    let label = stationarity_standard.rung().map(|rung| rung.label);
    assert_eq!(label, Some("representability-face"), "{refusal}");
    assert!((8.5..9.5).contains(&end), "{end}");
}

/// A point on a bound whose slope leads inside by more than its rounding is no minimum there.
#[test]
fn a_point_leaves_its_bound_where_the_criterion_falls_inward_2954() {
    let minimum = 20.0 - 1.0e-3;
    let (polish, end) = Claim { limits: [true; 2], ..CLAIM }
        .polished(20.0, |rho| [0.6 + 0.5 * (rho - minimum).powi(2), rho - minimum, 1.0]);
    assert!((end - minimum).abs() <= 1.0e-12, "{end}");
    assert!(polish.decreases.len() == 1 && polish.rails.is_empty(), "{polish:?}");
}

// ─── Evaluations that differ ─────────────────────────────────

/// The search from `start` on a criterion with two routes to its value, as the Gaussian REML state
/// has them. A request for the value alone reads `apart` more than one with derivatives, except
/// where the value is stored already. A second request at a point is answered from the store and
/// publishes nothing.
fn two_routes(start: f64, apart: f64, formula: Formula) -> (NewtonPolishRecord, OuterResult) {
    let problem = summed(ROWS, 1);
    let mut search = problem.build_objective(
        Vec::<f64>::new(),
        move |stored: &mut Vec<f64>, rho: &Array1<f64>| {
            let known = rho[0] == start || stored.contains(&rho[0]);
            Ok(N * formula(rho[0])[0] + if known { 0.0 } else { apart })
        },
        move |stored: &mut Vec<f64>, rho: &Array1<f64>| {
            let [value, slope, curvature] = formula(rho[0]).map(|part| N * part);
            let told = evaluation(value, array![slope], Some(array![[curvature]]));
            if !stored.contains(&rho[0]) {
                stored.push(rho[0]);
                publish(&told, 0.0);
            }
            Ok(told)
        },
        None::<fn(&mut Vec<f64>)>,
    );
    let mut end =
        OuterResult::new(array![start], N * formula(start)[0], 1, true, plan(&search.capability()));
    let verdict = certify_outer_optimality(&mut search, &problem.config(), "two routes", &mut end);
    let certificate = verdict.unwrap_or_else(|error| panic!("from {start:e}: {error}"));
    assert_eq!(certificate.stationarity.rung().label, "newton-decrement");
    (certificate.newton_polish.expect("the steps are recorded"), end)
}

/// A step is judged by evaluations of one kind (#2954). A value read `0.02` too low would call the
/// full step on `√(1 + ρ²)`, from 1.5 to −3.4 and `0.017` up, a decrease; one read too high would
/// refuse the step to the minimum of a quadratic. The end of a step is certified on what its trial
/// published, since the store answers the certificate's own request.
#[test]
fn a_step_is_judged_by_evaluations_of_one_kind_2954() {
    let root: Formula = |rho| {
        let root = f64::hypot(1.0, rho);
        [0.6 + 5.0e-6 * root, 5.0e-6 * rho / root, 5.0e-6 * root.powi(-3)]
    };
    for (formula, start, apart, first) in [
        (root, 1.5, -0.02, 1.5 - 0.5 * 1.5 * (1.0 + 1.5 * 1.5)),
        (quadratic as Formula, 2.0e-3, 1.0, 0.0),
    ] {
        let (polish, end) = two_routes(start, apart, formula);
        let decrease = N * (formula(start)[0] - formula(first)[0]);
        assert!((polish.decreases[0] - decrease).abs() <= ROUNDING, "{polish:?}");
        assert_eq!(end.final_value, N * formula(end.rho[0])[0]);
        let reach = (polish.lambda_sq_after / (N * formula(0.0)[2])).sqrt();
        assert!(end.rho[0].abs() <= reach + 1.0e-14, "{}", end.rho);
    }
}
