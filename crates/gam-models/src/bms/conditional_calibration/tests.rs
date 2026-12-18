//! The first stage: how each row moves the calibration of a score, how the correction carries that
//! to the second stage, and whether the interval built from it covers at its level.

use super::super::test_support::assert_uniform;
use super::*;
use gam_math::special::gauss_legendre;
use gam_test_support::calibration::{
    COVERAGE_FALSE_POSITIVE_RATE, COVERAGE_NOMINAL_LEVELS, COVERAGE_REPLICATIONS, CalibrationRng,
    CoverageClass, audit_coverage, standard_normal_quantile,
};
use ndarray::{Axis, array};

/// `E a²` of `a ~ U(−1, 1)`.
const A_SQUARE: f64 = 1.0 / 3.0;

/// The mean of the score at `a`. It is no line, so the fitted line leaves a residual that depends
/// on `a`, and what the mean stage gets wrong moves the variance stage.
fn mean(a: f64) -> f64 {
    0.8 * a * a + 0.3 * a
}

/// The standard deviation of the score at `a`.
fn deviation(a: f64) -> f64 {
    0.5 + 0.2 * a
}

/// Covariates `a ~ U(−1, 1)` and scores around [`mean`]. Their error is a standardized `U²`:
/// skewed, so that both stages' scores are correlated, and bounded, because the interval's width is
/// an average of fourth moments, which would still be a quarter off at 2000 rows with exponential
/// errors.
fn draw(rng: &mut CalibrationRng, rows: usize) -> (Array2<f64>, Array1<f64>) {
    let mut span = Array2::zeros((rows, 1));
    let score = Array1::from_shape_fn(rows, |i| {
        let a = 2.0 * rng.uniform_open01() - 1.0;
        let u = rng.uniform_open01();
        span[[i, 0]] = a;
        mean(a) + (u * u - 1.0 / 3.0) / (1.0_f64 / 5.0 - 1.0 / 9.0).sqrt() * deviation(a)
    });
    (span, score)
}

/// The root of `Σ w B (s·exp(−Bᵀγ) − 1)` with `B = [1, a]` over rows `(a, w, s)`, by Newton's
/// method from a start near it until a step is no shorter than the last.
fn log_variance_root(mut gamma: [f64; 2], rows: &[(f64, f64, f64)]) -> [f64; 2] {
    let mut last = f64::INFINITY;
    loop {
        let (mut score, mut information) = ([0.0; 2], [0.0; 3]);
        for &(a, w, s) in rows {
            let ratio = s * (-(gamma[0] + gamma[1] * a)).exp();
            for (power, basis) in [1.0, a, a * a].into_iter().enumerate() {
                information[power] += w * ratio * basis;
                if power < 2 {
                    score[power] += w * basis * (ratio - 1.0);
                }
            }
        }
        let [level, cross, slope] = information;
        let determinant = level * slope - cross * cross;
        let step = [
            (slope * score[0] - cross * score[1]) / determinant,
            (level * score[1] - cross * score[0]) / determinant,
        ];
        let length = step[0].hypot(step[1]);
        if !(length < last) {
            return gamma;
        }
        gamma = [gamma[0] + step[0], gamma[1] + step[1]];
        last = length;
    }
}

/// The influence of a row on the first stage is what a change of its weight does to the fit. That
/// holds the whole of it at once: how an error of the mean moves the variance (#3047), that a
/// constant variance is estimated too (#3030), and the skewness that ties the two stages (#2484).
#[test]
fn the_influence_of_a_row_is_what_its_weight_does_to_the_first_stage_3047() {
    const ROWS: usize = 60;
    for (fit_variance, width) in [(true, 4), (false, 3)] {
        let mut rng = CalibrationRng::new(0x3047_0001 + u64::from(fit_variance));
        let (span, z) = draw(&mut rng, ROWS);
        let weights = Array1::from_shape_fn(ROWS, |_| 0.5 + rng.uniform_open01());
        let fit = |weights: &Array1<f64>| {
            fit_conditional_latent_calibration(&z, weights, span.view(), fit_variance)
                .expect("a fit")
        };
        // A fit stops where its likelihood no longer changes, about `√ε` from the root, and a
        // difference would divide that by its step.
        let theta = |weights: &Array1<f64>| {
            let fitted = fit(weights);
            let mut theta = fitted.mean_coeffs.clone();
            if let [level, slope] = fitted.log_var_coeffs[..] {
                let row = |i: usize| {
                    let residual = z[i] - fitted.conditional_mean(span.row(i));
                    (span[[i, 0]], weights[i], residual * residual)
                };
                let rows: Vec<_> = (0..ROWS).map(row).collect();
                theta.extend(log_variance_root([level, slope], &rows));
            } else {
                theta.push(fitted.homoskedastic_var.ln());
            }
            Array1::from(theta)
        };
        let fitted = fit(&weights);
        let influence = fitted
            .theta1_row_influence(z.view(), span.view(), weights.view())
            .expect("an influence");
        assert_eq!((influence.dim(), fitted.theta1_dim()), ((ROWS, width), width));
        let scale = influence.iter().fold(0.0_f64, |scale, v| scale.max(v.abs()));
        for (i, influence) in influence.rows().into_iter().enumerate() {
            let slope = |h: f64| {
                let moved = |h: f64| {
                    let mut moved = weights.clone();
                    moved[i] *= 1.0 + h;
                    theta(&moved)
                };
                (moved(h) - moved(-h)) / (2.0 * h)
            };
            let slope = (slope(0.01) * 4.0 - slope(0.02)) / 3.0;
            assert!(
                (&slope - &influence).iter().all(|gap| gap.abs() < 1e-6 * scale),
                "variance fitted: {fit_variance}, row {i}: {influence} vs {slope}"
            );
        }
        let gaps = influence.t().dot(&influence) - &fitted.theta1_cov;
        assert!(gaps.iter().all(|gap| gap.abs() < 1e-12 * scale * scale * ROWS as f64), "{gaps}");
    }
}

/// Where the law of the score is estimated from the same rows, a row's influence through it is
/// added to its influence through the calibration before the two are squared (#3452): opposite ones
/// cancel. Without a second influence the correction is `Vb·(Σ φ_i φ_iᵀ)·Vb` of the first, on both
/// routes.
#[test]
fn the_correction_adds_the_influences_of_a_row_before_it_squares_them_3452() {
    const ROWS: usize = 43;
    let span = Array2::from_shape_fn((ROWS, 1), |(i, _)| (i as f64 * 0.47).sin());
    let z = Array1::from_shape_fn(ROWS, |i| {
        0.3 + 0.7 * span[[i, 0]] + (i as f64 * 1.37).cos() * (1.0 + 0.2 * span[[i, 0]])
    });
    let weights = Array1::from_shape_fn(ROWS, |i| {
        if i % 13 == 4 { 0.0 } else { 0.7 + (i % 5) as f64 * 0.13 }
    });
    let sensitivity = Array2::from_shape_fn((ROWS, 2), |(i, j)| {
        ((i + 3 * j) as f64 * 0.31).cos() / ROWS as f64
    });
    let vb = array![[1.0, 0.2], [0.2, 2.0]];
    for fit_variance in [false, true] {
        let fitted = fit_conditional_latent_calibration(&z, &weights, span.view(), fit_variance)
            .expect("a fit");
        let rows = fitted
            .theta1_row_influence(z.view(), span.view(), weights.view())
            .expect("an influence")
            .dot(&fitted.build_zeta_theta1_jacobian(z.view(), span.view()).t().dot(&sensitivity));
        assert!(rows.iter().map(|v| v * v).sum::<f64>() > 1e-8);
        let with = |through_the_law: &Array2<f64>| {
            fitted
                .generated_regressor_correction_with_measure_influence(
                    sensitivity.view(),
                    z.view(),
                    span.view(),
                    weights.view(),
                    vb.view(),
                    through_the_law.view(),
                )
                .expect("a correction")
        };
        let cancelled = with(&-&rows);
        assert!(cancelled.iter().all(|v| v.abs() < 1e-24), "{cancelled:e}");

        let want = vb.dot(&rows.t().dot(&rows)).dot(&vb);
        let alone = fitted
            .generated_regressor_correction(sensitivity.view(), z.view(), span.view(), vb.view())
            .expect("a correction");
        let scale = want.iter().fold(0.0_f64, |scale, v| scale.max(v.abs()));
        for got in [with(&Array2::zeros((ROWS, 2))), alone] {
            assert!((&got - &want).iter().all(|gap| gap.abs() < 1e-12 * scale), "{got} vs {want}");
        }
    }
}

/// The interval of a second-stage slope covers at its level, neither less nor more, and its
/// p-values are uniform. Every replication fits the first stage, then `y = ζ* + N(0, ¼)` on the
/// fitted score without an intercept, and widens the slope's variance by the correction. `ζ*` is
/// standardized by what the first stage converges to, so the slope is exactly one, and is not if
/// the residual keeps the width that the fitted mean left it (#2768). A reversed effect of the mean
/// on the variance covered too much (#3047), and a constant variance taken as known too little
/// (#3030).
fn check_the_slope_interval(fit_variance: bool, seed: u64) {
    const ROWS: usize = 2000;
    const NOISE: f64 = 0.5;
    // The first stage's limits. The best line through the mean leaves `s(a)`, and the variance
    // stage converges to the root of its expected score, a polynomial times an exponential.
    let line = [0.8 * A_SQUARE, 0.3];
    let (nodes, node_weights) = gauss_legendre(64);
    let rows: Vec<_> = nodes
        .iter()
        .zip(node_weights.iter())
        .map(|(&a, &w)| {
            let s = (mean(a) - line[0] - line[1] * a).powi(2) + deviation(a).powi(2);
            (a, 0.5 * w, s)
        })
        .collect();
    let constant = [rows.iter().map(|&(_, w, s)| w * s).sum::<f64>().ln(), 0.0];
    let log_variance = if fit_variance { log_variance_root(constant, &rows) } else { constant };

    let weights = Array1::<f64>::ones(ROWS);
    let mut rng = CalibrationRng::new(seed);
    let replicate = |_| {
        let (span, z) = draw(&mut rng, ROWS);
        let y = Array1::from_shape_fn(ROWS, |i| {
            let a = span[[i, 0]];
            let sd = (log_variance[0] + log_variance[1] * a).exp().sqrt();
            (z[i] - line[0] - line[1] * a) / sd + NOISE * rng.standard_normal()
        });
        let fitted = fit_conditional_latent_calibration(&z, &weights, span.view(), fit_variance)
            .expect("a fit");
        let zeta = fitted.apply(z.view(), span.view()).expect("a score");
        let slope = zeta.dot(&y) / zeta.dot(&zeta);
        let variance = NOISE * NOISE / zeta.dot(&zeta);
        // `∂²ℓ/∂β∂ζ` of `ℓ = −(y − βζ)²/(2σ²)`.
        let sensitivity = (&y - &(&zeta * (2.0 * slope))) / (NOISE * NOISE);
        let correction = fitted
            .generated_regressor_correction(
                sensitivity.insert_axis(Axis(1)).view(),
                z.view(),
                span.view(),
                array![[variance]].view(),
            )
            .expect("a correction");
        normal_two_sided_probability((slope - 1.0).abs() / (variance + correction[[0, 0]]).sqrt())
    };
    let p_values: Vec<f64> = (0..COVERAGE_REPLICATIONS).map(replicate).collect();
    for level in COVERAGE_NOMINAL_LEVELS {
        let covered = p_values.iter().filter(|&&p| p >= 1.0 - level).count();
        let verdict = audit_coverage(covered, COVERAGE_REPLICATIONS, level);
        assert_eq!(verdict.class, CoverageClass::Calibrated, "{}", verdict.describe());
    }
    assert_uniform("the slope", p_values, COVERAGE_FALSE_POSITIVE_RATE);
}

#[test]
fn the_slope_interval_covers_with_a_fitted_variance_3047() {
    check_the_slope_interval(true, 0x3047_c0de);
}

#[test]
fn the_slope_interval_covers_with_a_constant_variance_3030() {
    check_the_slope_interval(false, 0x3030_c0de);
}

/// A variance of `e^a` is found, and the score is standardized on every stretch of the span
/// (#4019). A variance linear in `a` was negative on the lowest sixth, and the floor under it left
/// the score there seven to eleven times too wide. The two coefficients and the six stretches share
/// the level. The root mean square of a stretch of `n` rows is off by `1/√(2n)` as in a normal
/// sample, and by half the error of the fitted log-variance, which is largest at an end.
#[test]
fn an_exponential_variance_standardizes_the_score_everywhere_4019() {
    const ROWS: usize = 20_000;
    let mut rng = CalibrationRng::new(0x4019_0001);
    let mut a = Array1::<f64>::zeros(ROWS);
    let z = Array1::from_shape_fn(ROWS, |i| {
        a[i] = rng.standard_normal();
        0.3 * a[i] + (0.5 * a[i]).exp() * rng.standard_normal()
    });
    let span = a.view().insert_axis(Axis(1));
    let fitted = fit_conditional_latent_calibration(&z, &Array1::ones(ROWS), span, true)
        .expect("a fit");
    let covariance = fitted.theta1_cov.slice(s![2.., 2..]);
    let wald = standard_normal_quantile(1.0 - COVERAGE_FALSE_POSITIVE_RATE / 16.0);
    for (k, want) in [0.0, 1.0].into_iter().enumerate() {
        let (got, error) = (fitted.log_var_coeffs[k], covariance[[k, k]].sqrt());
        assert!((got - want).abs() <= wald * error, "coefficient {k}: {got} ± {error}");
    }
    let zeta = fitted.apply(z.view(), span).expect("a score");
    let error_at = |a: f64| array![1.0, a].dot(&covariance.dot(&array![1.0, a])).sqrt();
    let ends = [f64::NEG_INFINITY, -2.0, -1.2, -0.8, 0.0, 1.0, f64::INFINITY];
    for stretch in ends.windows(2) {
        let within = stretch[0]..stretch[1];
        let rows: Vec<_> = (0..ROWS).filter(|&i| within.contains(&a[i])).collect();
        let count = rows.len() as f64;
        let size = (rows.iter().map(|&i| zeta[i] * zeta[i]).sum::<f64>() / count).sqrt();
        let error = rows.iter().fold(0.0_f64, |error, &i| error.max(error_at(a[i])));
        let bound = wald * (1.0 / (2.0 * count).sqrt() + 0.5 * error);
        assert!((size - 1.0).abs() <= bound, "{stretch:?}, {count} rows: {size}, bound {bound}");
    }
}

/// A score is calibrated where its mean moves with a covariate, and then no longer moves with it
/// (#905). The span may hold the covariate four times and the intercept three times: a direction
/// that the first stage cannot see adds no variance. A score that does not move is left alone.
#[test]
fn a_score_is_calibrated_where_its_mean_moves_905() {
    const ROWS: usize = 400;
    let a = Array1::linspace(-1.0, 1.0, ROWS);
    let residual = Array1::from_shape_fn(ROWS, |i| if i % 2 == 0 { 0.35 } else { -0.35 });
    let z = &a * 0.8 + &residual;
    let weights = Array1::ones(ROWS);
    let calibrate = |z: &Array1<f64>, span: &Array2<f64>| {
        fit_conditional_latent_calibration_if_needed(z, &weights, span.view()).expect("a decision")
    };
    let once = a.clone().insert_axis(Axis(1));
    let often = Array2::from_shape_fn((ROWS, 8), |(i, j)| if j < 4 { a[i] } else { 1.0 });
    for (span, bar) in [(&once, 1e-6), (&often, 1e-4)] {
        let width = span.ncols();
        let fitted = calibrate(&z, span).expect("the mean moves");
        assert_eq!(fitted.basis_ncols, width);
        let zeta = fitted.apply(z.view(), span.view()).expect("a score");
        let left = a.dot(&zeta) / ROWS as f64;
        assert!(left.abs() < bar && fitted.post_mean.abs() < bar, "{width} columns: {left}");
        let variances = fitted.theta1_cov.diag();
        assert!(fitted.theta1_cov.iter().all(|v| v.is_finite()), "{width} columns");
        assert!(variances.iter().all(|&v| v >= -1e-12), "{width} columns: {variances}");
    }
    assert!(calibrate(&residual, &once).is_none());
}

/// The sensitivity `∂β̂/∂θ₁ = Vb·G` of a slope to the first stage that its score comes from is that
/// of refits beside a moved first stage, with its sign: the correction is a square of it and would
/// not notice (#1131).
#[test]
fn a_slope_moves_with_its_first_stage_as_refits_do_1131() {
    const ROWS: usize = 400;
    const STEP: f64 = 1e-5;
    let a = Array1::linspace(-1.0, 1.0, ROWS);
    let wave = |rate: f64| {
        Array1::from_shape_fn(ROWS, |i| std::f64::consts::SQRT_2 * (rate * i as f64 + 0.4).sin())
    };
    let own = wave(2.3);
    let z = &a * 0.9 + &own * 0.8;
    let y = &own * 1.2 + &wave(1.1) * 0.4;
    let span = a.insert_axis(Axis(1));
    let first = fit_conditional_latent_calibration_if_needed(&z, &Array1::ones(ROWS), span.view())
        .expect("a decision")
        .expect("the mean moves");
    let refit = |first: &LatentZConditionalCalibration| {
        let zeta = first.apply(z.view(), span.view()).expect("a score");
        [zeta.dot(&y) / zeta.dot(&zeta), 1.0 / zeta.dot(&zeta)]
    };

    // Where the residual variance is one, a row's log-likelihood has `∂²/∂β∂ζ = y − 2βζ`, and the
    // slope has the variance `1/Σζ²`.
    let [slope, variance] = refit(&first);
    let zeta = first.apply(z.view(), span.view()).expect("a score");
    let by_score = (&y - &(&zeta * (2.0 * slope))).insert_axis(Axis(1));
    let width = first.theta1_dim();
    let rows: Vec<f64> =
        (0..ROWS).flat_map(|i| first.zeta_theta1_jacobian_row(z[i], span.row(i))).collect();
    let by_first = Array2::from_shape_vec((ROWS, width), rows).expect("a row for each score");
    let found = first
        .beta_theta1_sensitivity(by_score.view(), by_first.view(), array![[variance]].view())
        .expect("a sensitivity");
    assert_eq!(found.dim(), (1, width));

    // The coefficients of the mean come first, then those of the log-variance or the log of a
    // constant variance.
    let means = first.mean_coeffs.len();
    let moved = |k: usize, by: f64| {
        let mut first = first.clone();
        if k < means {
            first.mean_coeffs[k] += by;
        } else if first.log_var_coeffs.is_empty() {
            first.homoskedastic_var *= by.exp();
        } else {
            first.log_var_coeffs[k - means] += by;
        }
        refit(&first)[0]
    };
    let mut largest = 0.0_f64;
    for (k, &found) in found.iter().enumerate() {
        let want = (moved(k, STEP) - moved(k, -STEP)) / (2.0 * STEP);
        assert!((found - want).abs() <= 1e-7 * (1.0 + want.abs()), "{k}: {found}, not {want}");
        largest = largest.max(want.abs());
    }
    assert!(largest > 0.1, "the slope hardly moves: {largest:e}");
}
