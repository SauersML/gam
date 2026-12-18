//! The criterion of a fit with more coefficients than rows. Every direction but the intercept is
//! held by a penalty, so `XᵀWX + S_λ` is positive definite however wide `X` is, and what identifies
//! the fit is that the rows outnumber the unpenalized directions.

use super::criterion_fixture::{CriterionFixture, Probe};
use super::reml::outer_eval::SkewedDirections;
use super::*;
use crate::rho_optimizer::OuterEvalOrder;
use gam_terms::basis::{BasisOptions, Dense, KnotSource, create_basis};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};

const ROWS: usize = 40;
const SMOOTHS: usize = 6;
const BASIS: usize = 10;
const COLUMNS: usize = 1 + SMOOTHS * BASIS;

/// The two penalties of one double-penalized block: the second-difference
/// penalty `DᵀD` and the projector onto its null space `span{1, t}`.
fn double_penalty(k: usize) -> [Array2<f64>; 2] {
    let ones = Array1::from_elem(k, 1.0 / (k as f64).sqrt());
    let mut t = Array1::from_iter((0..k).map(|i| i as f64));
    t -= t.mean().expect("nonempty");
    t /= t.dot(&t).sqrt();
    let null_projector =
        Array2::from_shape_fn((k, k), |(i, j)| ones[i] * ones[j] + t[i] * t[j]);
    [gam_test_support::coefficient_difference_penalty(k, 2), null_projector]
}

/// An intercept and six cubic B-spline smooths, each under a bend penalty and one on what that
/// leaves free. A block is centred, so the design does not see its constant, which only the second
/// penalty identifies.
fn wide(response: ResponseFamily) -> CriterionFixture {
    let mut rng = StdRng::seed_from_u64(2026);
    let mut x = Array2::<f64>::ones((ROWS, COLUMNS));
    let mut penalties = Vec::new();
    let mut first = Array1::zeros(ROWS);
    for smooth in 0..SMOOTHS {
        let covariate = Array1::from_shape_fn(ROWS, |_| rng.random::<f64>());
        let knots = KnotSource::Generate { data_range: (0.0, 1.0), num_internal_knots: BASIS - 4 };
        let (block, _) = create_basis::<Dense>(covariate.view(), knots, 3, BasisOptions::value())
            .expect("cubic B-splines");
        let columns = 1 + smooth * BASIS..1 + (smooth + 1) * BASIS;
        let centred = &*block - &block.mean_axis(Axis(0)).expect("forty rows");
        x.slice_mut(s![.., columns.clone()]).assign(&centred);
        let both = double_penalty(BASIS);
        penalties.extend(both.map(|local| (BlockwisePenalty::new(columns.clone(), local), 0)));
        if smooth == 0 {
            first = covariate;
        }
    }
    let y = first.mapv(|at| {
        let signal = (std::f64::consts::TAU * at).sin();
        let noise: f64 = StandardNormal.sample(&mut rng);
        match response {
            ResponseFamily::Binomial => {
                let mean = 1.0 / (1.0 + (-1.5 * signal).exp());
                f64::from(u8::from(gam_math::probability::normal_cdf(noise) < mean))
            }
            _ => signal + 0.3 * noise,
        }
    });
    let link = match response {
        ResponseFamily::Binomial => StandardLink::Logit,
        _ => StandardLink::Identity,
    };
    let likelihood = LikelihoodSpec::new(response, InverseLink::Standard(link));
    CriterionFixture::new(x, y, penalties, likelihood)
}

/// Different in every coordinate, so that a derivative in the wrong place shows.
fn strengths(shift: f64) -> Array1<f64> {
    Array1::from_shape_fn(2 * SMOOTHS, |k| shift + 0.4 * ((k * 5) % 7) as f64 - 0.8)
}

fn logdet(a: &Array2<f64>) -> f64 {
    2.0 * a.cholesky(Side::Lower).expect("a positive definite matrix").diag().mapv(f64::ln).sum()
}

fn solve(a: &Array2<f64>, b: &Array1<f64>) -> Array1<f64> {
    a.cholesky(Side::Lower).expect("a positive definite matrix").solvevec(b)
}

/// `S_λ = Σ_k e^{ρ_k} S_k` embedded in the full coefficient space.
fn total_penalty(penalties: &[CanonicalPenalty], rho: &Array1<f64>) -> Array2<f64> {
    let mut s = Array2::<f64>::zeros((COLUMNS, COLUMNS));
    for (penalty, &log_lambda) in penalties.iter().zip(rho.iter()) {
        let range = penalty.col_range.clone();
        let mut block = s.slice_mut(ndarray::s![range.clone(), range]);
        block.scaled_add(log_lambda.exp(), &penalty.local);
    }
    s
}

/// The textbook Laplace criterion at `ρ`, up to an additive constant, taken
/// over the penalized range: the unpenalized intercept is dropped from
/// `log|S_λ|₊`, and the Gaussian scale is profiled from `n − M_p` contrasts.
fn textbook_criterion(
    family: &ResponseFamily,
    penalties: &[CanonicalPenalty],
    x: &Array2<f64>,
    y: &Array1<f64>,
    rho: &Array1<f64>,
) -> f64 {
    let s = total_penalty(penalties, rho);
    let penalized_logdet = logdet(&s.slice(ndarray::s![1.., 1..]).to_owned());
    match family {
        ResponseFamily::Binomial => {
            // Newton on the penalized log-likelihood; logit is canonical, so
            // the observed and expected information agree.
            let mut beta = Array1::<f64>::zeros(COLUMNS);
            let mut information = Array2::<f64>::zeros((COLUMNS, COLUMNS));
            for _ in 0..100 {
                let eta = x.dot(&beta);
                let mu = eta.mapv(|e| 1.0 / (1.0 + (-e).exp()));
                let w = mu.mapv(|m| m * (1.0 - m));
                let weighted = x * &w.view().insert_axis(ndarray::Axis(1));
                information = x.t().dot(&weighted) + &s;
                let score = x.t().dot(&(y - &mu)) - s.dot(&beta);
                let step = solve(&information, &score);
                beta += &step;
                if step.dot(&step).sqrt() <= 1e-13 * (1.0 + beta.dot(&beta).sqrt()) {
                    break;
                }
            }
            let eta = x.dot(&beta);
            let loglik: f64 = eta
                .iter()
                .zip(y.iter())
                .map(|(&e, &yi)| yi * e - (1.0 + e.exp()).ln())
                .sum();
            -loglik + 0.5 * beta.dot(&s.dot(&beta)) + 0.5 * logdet(&information)
                - 0.5 * penalized_logdet
        }
        _ => {
            let h = x.t().dot(x) + &s;
            let beta = solve(&h, &x.t().dot(y));
            let residual = y - &x.dot(&beta);
            let d_p = residual.dot(&residual) + beta.dot(&s.dot(&beta));
            let contrasts = (ROWS - 1) as f64;
            0.5 * contrasts * (d_p / contrasts).ln() + 0.5 * logdet(&h) - 0.5 * penalized_logdet
        }
    }
}

/// Between two points the criterion changes as the one assembled here does. The factors are built
/// in another order, so the two agree to the rounding accumulated over the pivots.
#[test]
fn wide_design_criterion_is_the_penalized_range_laplace_criterion() {
    let (a, b) = (strengths(0.0), strengths(1.5));
    for response in [ResponseFamily::Gaussian, ResponseFamily::Binomial] {
        let fit = wide(response.clone());
        let penalties = fit.canonical_penalties();
        let [(cost_a, book_a), (cost_b, book_b)] = [&a, &b].map(|rho| {
            // The textbook's criterion is Laplace's, without the integral over a skewed direction.
            let state = fit.state();
            state.set_skewed_directions(SkewedDirections::Deferred);
            let read = state.compute_outer_eval_with_order(rho, OuterEvalOrder::Value);
            let book = textbook_criterion(&response, &penalties, &fit.x, &fit.y, rho);
            (read.expect("a criterion with more coefficients than rows").cost, book)
        });
        let (engine, book) = (cost_b - cost_a, book_b - book_a);
        let bar = 1e3 * COLUMNS as f64 * f64::EPSILON * cost_a.abs().max(1.0);
        assert!((engine - book).abs() <= bar, "{response:?}: {engine:.12e} but {book:.12e}");
    }
}

/// A central difference is off by about the square of its step; ten times that is the bar.
#[test]
fn wide_design_derivatives_are_exact() {
    for response in [ResponseFamily::Gaussian, ResponseFamily::Binomial] {
        Probe {
            name: format!("{response:?} with more coefficients than rows"),
            fit: wide(response),
            searched: None,
            at: strengths(0.5).to_vec(),
            gradient: (1e-4, 5e-8),
            hessian: Some((1e-4, 1e-7)),
        }
        .check();
    }
}
