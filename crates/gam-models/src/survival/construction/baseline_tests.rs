//! The parametric baselines: their laws, their derivatives and the coordinates of their search.

use super::*;
use crate::probability::{normal_cdf, normal_logcdf};
use crate::survival::OffsetChannelResiduals;

fn weibull(scale: f64, shape: f64) -> SurvivalBaselineConfig {
    SurvivalBaselineConfig {
        target: SurvivalBaselineTarget::Weibull,
        scale: Some(scale),
        shape: Some(shape),
        rate: None,
        makeham: None,
    }
}

fn gompertz(rate: f64, shape: f64, makeham: Option<f64>) -> SurvivalBaselineConfig {
    SurvivalBaselineConfig {
        target: match makeham {
            Some(_) => SurvivalBaselineTarget::GompertzMakeham,
            None => SurvivalBaselineTarget::Gompertz,
        },
        scale: None,
        shape: Some(shape),
        rate: Some(rate),
        makeham,
    }
}

/// Laws, each with the ages at which it is asked.
fn laws() -> Vec<(SurvivalBaselineConfig, Array1<f64>)> {
    vec![
        (gompertz(0.012, 0.07, Some(0.003)), array![2.0, 5.0, 11.5, 40.0]),
        (gompertz(0.25, 0.03, None), array![4.0, 12.0, 20.0]),
        // Without a slope the derivatives in the shape are 0/0, and take their series.
        (gompertz(0.4, 5e-11, Some(0.01)), array![17.0, 25.0]),
        (gompertz(0.4, -5e-11, None), array![17.0, 25.0]),
        (weibull(11.0, 1.4), array![5.0, 20.0, 80.0]),
        // At the first age exp(−H) rounds to one; the search refused such laws (#2930).
        (weibull(1.2093_f64.exp(), 0.5365_f64.exp()), array![SURVIVAL_TIME_FLOOR, 0.5, 5.0]),
        // At the later ages exp(−H) underflows to zero (#2969).
        (weibull((-132.0632_f64).exp(), (-3.0_f64).exp()), array![1.0, 3.0, 5.0]),
    ]
}

/// `(H, h)` of a law, written down from its definition.
fn hazards(law: &SurvivalBaselineConfig, age: f64) -> (f64, f64) {
    let shape = law.shape.expect("a shape");
    match law.target {
        SurvivalBaselineTarget::Weibull => {
            let cumulative = (shape * (age.ln() - law.scale.expect("a scale").ln())).exp();
            (cumulative, shape * cumulative / age)
        }
        _ => {
            let (rate, makeham) = (law.rate.expect("a rate"), law.makeham.unwrap_or(0.0));
            (
                rate * (shape * age).exp_m1() / shape + makeham * age,
                rate * (shape * age).exp() + makeham,
            )
        }
    }
}

#[track_caller]
fn assert_close(found: f64, expected: f64, relative: f64, what: &str) {
    assert!(
        (found - expected).abs() <= relative * (1.0 + expected.abs()),
        "{what}: {found:e} against {expected:e}"
    );
}

/// `η = ln H`, and the probit index has `Φ(−q) = exp(−H)`. The event probability is compared where
/// survival is likely, the logarithm of survival where it is not, so both ends count.
#[test]
fn both_offsets_have_the_survival_of_their_law() {
    for (law, ages) in laws() {
        for &age in &ages {
            let what = format!("{law:?} at {age}");
            let (cumulative, instant) = hazards(&law, age);
            let (eta, slope) = evaluate_survival_baseline(age, &law).expect("an offset");
            assert_close(eta, cumulative.ln(), 1e-12, &what);
            assert_close(slope, instant / cumulative, 1e-12, &what);
            let (q, slope) =
                evaluate_survival_marginal_slope_baseline(age, &law).expect("a probit offset");
            if cumulative < 0.5 {
                let event = -(-cumulative).exp_m1();
                assert_close(normal_cdf(q) / event, 1.0, 1e-12, &what);
            } else {
                assert_close(normal_logcdf(-q), -cumulative, 1e-12, &what);
            }
            // q′ = h·exp(−H)/φ(q), in logarithms.
            let log_density = -0.5 * (q * q + std::f64::consts::TAU.ln());
            assert_close(slope.ln(), instant.ln() - cumulative - log_density, 1e-10, &what);
        }
    }
}

/// The first derivatives against differences of the offsets, the second against differences of the
/// first, for both kinds of offset (#2969, #3413).
#[test]
fn the_offsets_have_the_derivatives_they_report() {
    fn channels(
        at: &SurvivalBaselineOffsetGeometry,
    ) -> [(&Array1<f64>, &Array2<f64>, &Array3<f64>); 2] {
        [
            (&at.offset_exit, &at.offset_exit_theta_first, &at.offset_exit_theta_second),
            (
                &at.derivative_offset_exit,
                &at.derivative_offset_exit_theta_first,
                &at.derivative_offset_exit_theta_second,
            ),
        ]
    }
    let step = 1e-5_f64;
    for (law, ages) in laws() {
        for probit in [true, false] {
            let scale = if probit {
                BaselineOffsetScale::Probit
            } else {
                HazardLoading::Full.into()
            };
            let none = Array1::zeros(ages.len());
            let chart = SurvivalBaselineOffsetChart::new(
                &ages, &ages, None, &law, scale, &none, &none, &none, &none,
            )
            .expect("a chart")
            .expect("coordinates");
            let theta = chart.initial_theta().clone();
            let at = chart.evaluate(&theta).expect("the seed");
            assert_eq!(at.offset_entry_theta_first, at.offset_exit_theta_first);
            for j in 0..theta.len() {
                let [up, down] = [step, -step].map(|step| {
                    let mut moved = theta.clone();
                    moved[j] += step;
                    chart.evaluate(&moved).expect("a law beside the seed")
                });
                let sides = channels(&up).into_iter().zip(channels(&down));
                for ((_, first, second), (up, down)) in channels(&at).into_iter().zip(sides) {
                    for i in 0..ages.len() {
                        let pairs = (0..theta.len())
                            .map(|k| (second[[i, j, k]], up.1[[i, k]], down.1[[i, k]]));
                        for (reported, up, down) in
                            std::iter::once((first[[i, j]], up.0[i], down.0[i])).chain(pairs)
                        {
                            // The second part is what a difference can resolve: the probit slope
                            // is 2e8 at the first age of #2930.
                            let allowed = 1e-5 * (1.0 + reported.abs()) + 1e-13 * up.abs() / step;
                            let difference = (up - down) / (2.0 * step);
                            assert!(
                                (reported - difference).abs() <= allowed,
                                "{law:?} at {}, probit {probit}, coordinate {j}: {reported:e} \
                                 against {difference:e}",
                                ages[i]
                            );
                        }
                    }
                }
            }
        }
    }
}

/// `ln H` of a steep Weibull law is as smooth at the first age of a row without delayed entry as at
/// any other, though `H²` is below the range of f64 there. The search refused these laws (#2714).
#[test]
fn a_steep_weibull_law_has_its_curvature_at_the_first_age() {
    let ages = array![1e-9, 1.4];
    let none = Array1::zeros(ages.len());
    for shape in [1.3, 17.5, 24.0, 60.0] {
        let law = weibull(1.8, shape);
        let chart = SurvivalBaselineOffsetChart::new(
            &ages,
            &ages,
            None,
            &law,
            HazardLoading::Full.into(),
            &none,
            &none,
            &none,
            &none,
        )
        .expect("a chart")
        .expect("coordinates");
        let at = chart.evaluate(chart.initial_theta()).expect("the seed");
        for (i, &age) in ages.iter().enumerate() {
            let what = format!("shape {shape} at {age:e}");
            let eta = &at.offset_exit_theta_second;
            let slope = &at.derivative_offset_exit_theta_second;
            assert_close(eta[[i, 1, 1]], shape * age.ln(), 1e-12, &what);
            assert_close(slope[[i, 1, 1]], shape / age, 1e-12, &what);
            for (j, k) in [(0, 0), (0, 1), (1, 0)] {
                assert_close(eta[[i, j, k]], 0.0, 1e-12, &what);
                assert_close(slope[[i, j, k]], 0.0, 1e-12, &what);
            }
        }
    }
}

/// `ln(exp(θ))` is another number, and a fit refuses a geometry of other coordinates (#2765). These
/// are the coordinates at which it did.
#[test]
fn a_chart_keeps_the_prepared_offsets_and_records_its_coordinates() {
    let entry = array![0.0, 0.75, 2.0];
    let exit = array![1.5, 3.0, 5.5];
    let prepared = [array![0.25, -0.5, 1.0], array![1.5, 0.5, -2.0], array![2.0, 1.0, 0.5]];
    let chart = SurvivalBaselineOffsetChart::new(
        &entry,
        &exit,
        None,
        &weibull(2.0, 1.3),
        BaselineOffsetScale::Probit,
        &prepared[0],
        &prepared[1],
        &prepared[2],
        &Array1::zeros(3),
    )
    .expect("a chart")
    .expect("coordinates");
    let at = chart.evaluate(chart.initial_theta()).expect("the seed");
    let kept = [&at.offset_entry, &at.offset_exit, &at.derivative_offset_exit];
    for (kept, prepared) in kept.into_iter().flatten().zip(prepared.iter().flatten()) {
        assert_close(*kept, *prepared, 1e-14, "a prepared offset");
    }
    let first = at.offset_entry_theta_first.row(0);
    assert!(first.iter().all(|value| *value == 0.0), "a row from the origin has no entry");
    for theta in [
        array![0.7574963781222602, 1.0e-5],
        array![0.7574963781222602, -1.0e-5],
        array![0.7574863781222603, 0.0],
    ] {
        assert_eq!(chart.evaluate(&theta).expect("a law").theta, theta);
    }
}

/// A prediction grid begins at the origin, where nobody has died: q = −∞ there, and the survival
/// curve sets S(0) = 1 itself (#1024).
#[test]
fn a_baseline_can_be_asked_at_the_origin() {
    let linear = SurvivalBaselineConfig {
        target: SurvivalBaselineTarget::Linear,
        scale: None,
        shape: None,
        rate: None,
        makeham: None,
    };
    for law in std::iter::once(linear).chain(laws().into_iter().map(|(law, _)| law)) {
        let probit = evaluate_survival_marginal_slope_baseline(0.0, &law).expect("the origin");
        assert_eq!(probit, (0.0, 0.0), "{law:?}");
        let (eta, slope) = evaluate_survival_baseline(0.0, &law).expect("the origin");
        assert!(slope.is_finite() && eta < f64::INFINITY, "{law:?}: {eta}, {slope}");
        let (entry, exit, slope) = build_survival_marginal_slope_baseline_offsets(
            &array![0.0, 0.0],
            &array![0.0, 1.5],
            &law,
        )
        .expect("offsets from the origin");
        assert_eq!(exit[0], 0.0);
        assert!([entry, exit, slope].iter().flatten().all(|value| value.is_finite()), "{law:?}");
    }
}

/// The gradient of a loss in the coordinates of the baseline: its derivative in each offset times
/// the derivative of that offset.
#[test]
fn the_gradient_adds_up_over_the_offsets() {
    let ages = [array![0.0, 5.0, 8.0], array![4.0, 12.0, 20.0], array![6.0, 15.0, 30.0]];
    let [entry, exit, right] = &ages;
    let residuals = OffsetChannelResiduals {
        entry: array![0.0, 0.31, -0.44],
        exit: array![0.42, -0.18, 0.73],
        derivative: array![1.04, -0.65, 0.18],
        right: array![0.0, 0.07, -0.51],
    };
    let none = Array1::zeros(3);
    for law in [weibull(11.0, 1.4), gompertz(0.25, 0.03, None), gompertz(0.012, 0.05, Some(0.003))] {
        let chart = SurvivalBaselineOffsetChart::new(
            entry,
            exit,
            Some(right),
            &law,
            HazardLoading::Full,
            &none,
            &none,
            &none,
            &none,
        )
        .expect("a chart")
        .expect("coordinates");
        let at = chart.evaluate(chart.initial_theta()).expect("the seed");
        let expected = at.offset_entry_theta_first.t().dot(&residuals.entry)
            + at.offset_exit_theta_first.t().dot(&residuals.exit)
            + at.derivative_offset_exit_theta_first.t().dot(&residuals.derivative)
            + at.offset_right_theta_first.t().dot(&residuals.right);
        let views = [entry.view(), exit.view(), right.view()];
        let [entry, exit, right] = views;
        let gradient = baseline_chain_rule_gradient(entry, exit, right, &law, &residuals)
            .expect("a gradient")
            .expect("coordinates");
        assert_eq!(gradient.len(), expected.len());
        for (found, expected) in gradient.iter().zip(&expected) {
            assert_close(*found, *expected, 1e-12, &format!("{law:?}"));
        }
    }
}

/// `∂H/∂shape = rate·t²·φ₁(x)` and `∂²H/∂shape² = rate·t³·φ₂(x)` with `x = shape·t` lose their
/// digits for small x, and take three terms of their series there. On both sides of the switch, and
/// far below it, they keep the error the switch was placed for.
#[test]
fn the_derivatives_in_a_small_shape_keep_their_digits() {
    let factorial = |n: i32| (1..=n).fold(1.0_f64, |product, k| product * f64::from(k));
    let sum = |term: &dyn Fn(i32) -> f64| (0..11).map(term).sum::<f64>();
    let (age, rate) = (30.0_f64, 0.7_f64);
    let first = gompertz_first_shape_series_switch();
    let second = gompertz_second_shape_series_switch();
    let first_error = 5.0 * f64::EPSILON / first + 32.0 * f64::EPSILON;
    let second_error = 9.0 * f64::EPSILON / (second * second) + 32.0 * f64::EPSILON;
    let sizes = [first, second].into_iter().flat_map(|x| [0.5 * x, 0.9 * x, 1.1 * x, 2.0 * x]);
    for x in sizes.chain([1e-9, 1e-7, 1e-5, 0.03]).flat_map(|x| [x, -x]) {
        let phi_1 = sum(&|k| f64::from(k + 1) * x.powi(k) / factorial(k + 2));
        let phi_2 = sum(&|k| f64::from((k + 2) * (k + 1)) * x.powi(k) / factorial(k + 3));
        let (found, _) = gompertz_cumulative_shape_derivative(age, rate, x / age);
        let ratio = found / (rate * age.powi(2) * phi_1);
        assert!((ratio - 1.0).abs() <= first_error, "first derivative at {x:e}: {ratio}");
        let (found, instant) = gompertz_cumulative_shape_second_derivative(age, rate, x / age);
        let ratio = found / (rate * age.powi(3) * phi_2);
        assert!((ratio - 1.0).abs() <= second_error, "second derivative at {x:e}: {ratio}");
        assert_close(instant / (rate * age.powi(2) * x.exp()), 1.0, 4.0 * f64::EPSILON, "hazard");
    }
}

/// As the shape falls at a fixed first coordinate b, the probit index becomes a line in ln t with
/// slope exp(b). In the scale and the shape this limit is a curve that no bound of the search meets;
/// here it is an axis (#2969). A law whose scale is no number any more is refused.
#[test]
fn the_weibull_coordinates_make_the_log_normal_limit_an_axis() {
    for (scale, shape) in [(0.5, 1.2), (2.0, 0.8), (0.1, 3.0), (50.0, 1.0)] {
        let [b, l] = weibull_chart_theta(scale, shape);
        let (found_scale, found_shape) = weibull_chart_scale_shape(b, l).expect("a law");
        assert_close(found_shape / shape, 1.0, 1e-14, "the shape");
        assert_close(found_scale.ln(), scale.ln(), 1e-12, "the scale");
    }
    let slope = 0.95_f64;
    let errors = [0.0, -1.0, -2.0, -3.0, -4.0].map(|l| {
        let (scale, shape) = weibull_chart_scale_shape(slope.ln(), l).expect("a law");
        let [early, late] = [2.0, 8.0].map(|age| {
            let law = weibull(scale, shape);
            evaluate_survival_marginal_slope_baseline(age, &law).expect("a probit offset").0
        });
        ((late - early) / 4.0_f64.ln() - slope).abs()
    });
    assert!(errors.windows(2).all(|pair| pair[1] < pair[0]), "{errors:?}");
    assert!(errors[4] < 0.05 * slope, "{errors:?}");
    let refusal = weibull_chart_scale_shape(slope.ln(), -5.0).expect_err("no such scale");
    assert!(refusal.contains("normal f64 range"), "{refusal}");
}

/// A linear fit in ln t is the Weibull law with that slope as its shape and the anchor as its scale.
#[test]
fn a_linear_fit_gives_its_weibull_law() {
    let law = fitted_weibull_baseline_from_linear_time_beta(&array![1.75], 4.5).expect("a law");
    assert_eq!(law.target, SurvivalBaselineTarget::Weibull);
    assert_eq!((law.scale, law.shape), (Some(4.5), Some(1.75)));
    for (beta, anchor) in [(array![], 4.5), (array![0.0], 4.5), (array![1.0], 0.0)] {
        assert!(fitted_weibull_baseline_from_linear_time_beta(&beta, anchor).is_none());
    }
}
