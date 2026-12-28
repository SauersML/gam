//! What the uncertainty of the strengths adds to the covariance of the coefficients, `J V_ρ Jᵀ`
//! with `J = ∂β̂/∂ρ`.

use super::criterion_fixture::CriterionFixture;
use super::optimizer::ModeInverse;
use super::smoothing_correction::{first_order_correction, smoothing_correction_gram};
use super::*;
use crate::model_types::SmoothingCorrectionMethod;
use ndarray::array;
use rand::{RngExt, SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};
use std::f64::consts::{PI, TAU};

fn gaussian() -> LikelihoodSpec {
    LikelihoodSpec::new(ResponseFamily::Gaussian, InverseLink::Standard(StandardLink::Identity))
}

/// The inner mode at one log strength.
fn mode_at(state: &RemlState<'_>, rho: f64) -> Arc<PirlsResult> {
    Arc::clone(&state.obtain_eval_bundle(&array![rho]).expect("a fit").pirls_result)
}

fn length(of: &Array2<f64>) -> f64 {
    of.iter().map(|value| value * value).sum::<f64>().sqrt()
}

/// `y → c·y` moves `J = −H⁻¹λSβ̂` by `c` and leaves `V_ρ` where it is, so the correction moves by
/// `c²`, once by `c⁴` (#582). Where the certificate of a search judged a Hessian, that one is
/// inverted (#2748).
#[test]
fn the_correction_moves_with_the_square_of_the_response() {
    let n = 24;
    let at = |row: usize| row as f64 / (n - 1) as f64;
    let x = Array2::from_shape_fn((n, 4), |(row, column)| {
        [1.0, at(row), (TAU * at(row)).sin(), (TAU * at(row)).cos()][column]
    });
    let y = Array1::from_shape_fn(n, |row| {
        let noise = 0.05 * (row as f64 * 2.399_963).sin();
        0.7 + 0.9 * at(row) + 0.5 * (TAU * at(row)).sin() + noise
    });
    let correction = |scale: f64, judged: Option<f64>| {
        let ridge = BlockwisePenalty::new(1..4, Array2::eye(3));
        let fit = CriterionFixture::new(x.clone(), scale * &y, vec![(ridge, 0)], gaussian());
        let state = fit.state();
        let slope = |rho: f64| state.compute_gradient(&array![rho]).expect("a slope");
        // Off the optimum the slope may hide the one direction there is.
        let [mut below, mut above] = [-29.0, 29.0];
        assert!(slope(below)[0] < 0.0 && slope(above)[0] > 0.0, "no optimum between the ends");
        for _ in 0..60 {
            let middle = 0.5 * (below + above);
            if slope(middle)[0] > 0.0 { above = middle } else { below = middle }
        }
        let rho = array![below];
        let solved = mode_at(&state, below);
        let judged = judged.map(|value| array![[value]]);
        let correction = first_order_correction(
            &state,
            &rho,
            solved.as_ref(),
            &ModeInverse::of(&state, &solved, &rho.mapv(f64::exp)).expect("an inverse"),
            &slope(below),
            judged.as_ref(),
            &[],
            &[],
        )
        .expect("a correction at an optimum");
        assert_eq!(correction.factor.ncols(), 1);
        smoothing_correction_gram(&correction.factor)
    };
    let one = correction(1.0, None);
    let size = length(&one);
    assert!(size.is_finite() && size > 0.0);
    for (got, want) in correction(1e3, None).iter().zip(&one) {
        let gap = (got / 1e6 - want).abs();
        assert!(gap <= 1e-6 * want.abs().max(1e-12 * size), "{got:e} beside {want:e}");
    }
    for (once, half) in correction(1.0, Some(1.0)).iter().zip(&correction(1.0, Some(2.0))) {
        assert!((once - 2.0 * half).abs() <= 1e-12 * once.abs(), "{once:e} against {half:e}");
    }
}

/// The correction beside a bound is that of the fit without it. The criterion solves with the bound:
/// in other coordinates for a Gaussian response, and at another mode where the bound holds.
#[test]
fn the_coefficients_beside_a_bound_follow_the_strength_as_without_it() {
    let n = 40;
    let x = Array2::from_shape_fn((n, 3), |(row, column)| {
        [1.0, (3.0 * row as f64).sin(), (0.2 * row as f64).cos()][column]
    });
    let counts =
        LikelihoodSpec::new(ResponseFamily::Poisson, InverseLink::Standard(StandardLink::Log));
    for (family, slope) in [(gaussian(), 0.25), (counts, -0.4)] {
        let y = Array1::from_shape_fn(n, |row| {
            let mean = 1.0 + slope * x[[row, 1]] + 0.3 * x[[row, 2]];
            if family.is_gaussian_identity() {
                mean + 0.3 * (1.7 * (row * row) as f64).sin()
            } else {
                mean.exp().round()
            }
        });
        let ridge = BlockwisePenalty::new(1..3, array![[1.0, 0.0], [0.0, 4.0]]);
        let free = CriterionFixture::new(x.clone(), y, vec![(ridge, 0)], family.clone());
        let bound =
            crate::pirls::LinearInequalityConstraints::new(array![[0.0, 1.0, 0.0]], array![0.0])
                .expect("one bound on one coefficient");
        let bounded = CriterionFixture { constraints: Some(bound), ..free.clone() };
        let (alone, beside) = (free.state(), bounded.state());
        let at = |rho: f64| mode_at(&alone, rho);
        let coefficients = |rho: f64| {
            let fit = at(rho);
            let turned: &Array1<f64> = fit.beta_transformed.as_ref();
            fit.reparam_result.qs.dot(turned)
        };
        let (rho, step) = (1.0, 1e-3);
        let moved = (coefficients(rho + step) - coefficients(rho - step)) / (2.0 * step);
        let correction = first_order_correction(
            &beside,
            &array![rho],
            at(rho).as_ref(),
            &ModeInverse::of(&beside, &at(rho), &array![rho.exp()]).expect("an inverse"),
            &array![0.0],
            Some(&array![[1.0]]),
            &[],
            &[],
        )
        .expect("a correction beside a bound");
        let gap = &correction.slopes.column(0) - &moved;
        let (gap, size) = (gap.dot(&gap).sqrt(), moved.dot(&moved).sqrt());
        assert!(gap <= 1e-3 * size, "{family:?}: {} against {moved}", correction.slopes.column(0));
    }
}

/// Under a Jeffreys prior the coefficients follow the strength through the curvature of the whole
/// posterior. The rows are separated here, and without the prior's own curvature the slope is 8% off.
#[test]
fn separated_coefficients_follow_the_strength_under_a_jeffreys_prior() {
    let n = 24;
    let x = Array2::from_shape_fn((n, 3), |(row, column)| {
        [1.0, (3.0 * row as f64).sin(), (0.2 * row as f64).cos()][column]
    });
    let y = Array1::from_shape_fn(n, |row| if x[[row, 1]] > 0.0 { 1.0 } else { 0.0 });
    let binary =
        LikelihoodSpec::new(ResponseFamily::Binomial, InverseLink::Standard(StandardLink::Logit));
    let ridge = BlockwisePenalty::new(1..3, array![[1.0, 0.0], [0.0, 4.0]]);
    let plain = CriterionFixture::new(x, y, vec![(ridge, 0)], binary.clone());
    let config = RemlConfig::external(GlmLikelihoodSpec::canonical(binary), 1e-10, true);
    let with_prior = CriterionFixture { config, ..plain.clone() };
    let state = with_prior.state();
    let at = |rho: f64| mode_at(&state, rho);
    let coefficients = |rho: f64| {
        let fit = at(rho);
        let turned: &Array1<f64> = fit.beta_transformed.as_ref();
        fit.reparam_result.qs.dot(turned)
    };
    let (rho, step) = (-2.0_f64, 1e-3_f64);
    let moved = (coefficients(rho + step) - coefficients(rho - step)) / (2.0 * step);
    let fit = at(rho);
    let inverse = ModeInverse::of(&state, &fit, &array![rho.exp()]).expect("an inverse");
    let off = |state: &RemlState<'_>| {
        let slopes = inverse.slopes(state, &fit).expect("the slopes of the mode");
        let gap = &slopes.column(0) - &moved;
        (gap.dot(&gap) / moved.dot(&moved)).sqrt()
    };
    assert!(off(&state) < 1e-4, "{} of {moved}", off(&state));
    let without = off(&plain.state());
    assert!(without > 1e-2, "the prior does not show here: {without}");
}

/// Ten smooths, some of them flat, with ten strengths. No number of strengths turns the correction
/// off, and it reaches the smooths' own coefficients and not only those of a few.
#[test]
fn ten_smoothing_parameters_carry_the_rho_correction() {
    const SMOOTHS: usize = 10;
    const WAVES: usize = 6;
    let n = 400;
    let mut rng = StdRng::seed_from_u64(20_260_919);
    let covariates = Array2::from_shape_fn((n, SMOOTHS), |_| 2.0 * rng.random::<f64>() - 1.0);
    let x = Array2::from_shape_fn((n, 1 + SMOOTHS * WAVES), |(row, column)| {
        let Some(wave) = column.checked_sub(1) else { return 1.0 };
        let place = (covariates[[row, wave / WAVES]] + 1.0) / 2.0;
        (PI * (1 + wave % WAVES) as f64 * place).cos()
    });
    let truth = |smooth: usize, x: f64| match smooth % 4 {
        0 => (2.5 * x + 0.2 * smooth as f64).sin(),
        1 => 0.6 * x,
        2 => 0.8 * (-4.0 * (x - 0.1 * (smooth % 3) as f64).powi(2)).exp() - 0.35,
        _ => 0.0,
    };
    let y = Array1::from_shape_fn(n, |row| {
        let mean: f64 = (0..SMOOTHS).map(|smooth| truth(smooth, covariates[[row, smooth]])).sum();
        let noise: f64 = StandardNormal.sample(&mut rng);
        mean + 0.6 * noise
    });
    // The integral of the squared second derivative of `cos(πkx)`, up to a factor.
    let bend = Array2::from_diag(&Array1::from_shape_fn(WAVES, |wave| (1.0 + wave as f64).powi(4)));
    let columns = |smooth: usize| 1 + smooth * WAVES..1 + (smooth + 1) * WAVES;
    let penalties: Vec<_> =
        (0..SMOOTHS).map(|smooth| BlockwisePenalty::new(columns(smooth), bend.clone())).collect();
    let options = FitOptions {
        max_iter: 200,
        tol: 1e-10,
        nullspace_dims: vec![0; SMOOTHS],
        ..FitOptions::default()
    };
    let (weights, offset) = (Array1::<f64>::ones(n), Array1::<f64>::zeros(n));
    let fit = fit_gamwith_heuristic_log_lambdas(
        x,
        y.view(),
        weights.view(),
        offset.view(),
        &penalties,
        None,
        gaussian(),
        &options,
    )
    .expect("a fit of ten smooths");
    let averaged =
        SmoothingCorrectionMethod::AveragedOverStrengths { rho_dimension: SMOOTHS, first_order: 0, unbounded: 0 };
    assert_eq!(fit.smoothing_correction_method(), Some(averaged));

    let conditional = fit.beta_covariance().expect("the covariance at the strengths");
    let corrected = fit.beta_covariance_corrected().expect("the corrected covariance");
    let first_order = fit.smoothing_correction_first_order().expect("the first-order term");
    assert!(length(&(corrected - conditional)) > 1e-3 * length(conditional));
    assert!(length(first_order) > 1e-3 * length(conditional));
    for (covariance, root) in [
        (conditional, fit.beta_covariance_root()),
        (corrected, fit.beta_covariance_corrected_root()),
    ] {
        let root = root.expect("a fit without constraints has a root of each covariance");
        for ((a, b), value) in root.dot(&root.t()).indexed_iter() {
            let size = (covariance[[a, a]] * covariance[[b, b]]).sqrt();
            assert!((value - covariance[[a, b]]).abs() <= 1e-9 * size, "entry {a}, {b}");
        }
    }
    let own = |of: &Array2<f64>, smooth| columns(smooth).map(|j| of[[j, j]]).sum::<f64>();
    let reached = (0..SMOOTHS)
        .filter(|&smooth| own(first_order, smooth) > 1e-6 * own(conditional, smooth))
        .count();
    assert!(reached > 4, "{reached} of {SMOOTHS} smooths");
}
