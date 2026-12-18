//! What the certificate of a search charges for the residual at which the inner solve stopped.

use super::criterion_fixture::CriterionFixture;
use super::*;
use crate::estimate::outer_eval_capture::{
    InnerResidualSource, begin_certificate_parts_capture, take_certificate_evidence,
};
use crate::rho_optimizer::OuterEvalOrder;
use ndarray::array;

/// A sine on twelve hat functions under a bend penalty: seen with noise, or as coins.
fn sine(response: ResponseFamily) -> CriterionFixture {
    const HATS: usize = 12;
    let n = 400;
    let at = |row: usize| (row as f64 * 0.618_033_988_75).fract();
    let x = Array2::from_shape_fn((n, HATS), |(row, hat)| {
        (1.0 - (at(row) * (HATS - 1) as f64 - hat as f64).abs()).max(0.0)
    });
    let y = Array1::from_shape_fn(n, |row| {
        let wave = (std::f64::consts::TAU * at(row)).sin();
        let even = (row as f64 * 0.754_877_666_25).fract();
        match response {
            ResponseFamily::Binomial => {
                f64::from(u8::from(even < 1.0 / (1.0 + (-2.0 * wave).exp())))
            }
            _ => wave + 0.3 * (even - 0.5),
        }
    });
    let link = match response {
        ResponseFamily::Binomial => StandardLink::Logit,
        _ => StandardLink::Identity,
    };
    let bend = gam_linalg_test_support::coefficient_difference_penalty(HATS, 2);
    let likelihood = LikelihoodSpec::new(response, InverseLink::Standard(link));
    let mut fit =
        CriterionFixture::new(x, y, vec![(BlockwisePenalty::new(0..HATS, bend), 2)], likelihood);
    // As a user's fit, which leaves a residual to charge.
    fit.config = RemlConfig::external(fit.config.likelihood, 1e-7, false);
    fit
}

/// The residual is handed over for the band of the certificate alone. The criterion does not move
/// by a bit, where the inner solve iterates and where it is direct.
#[test]
fn arming_the_capture_leaves_the_criterion_bit_identical_2954() {
    for (response, source) in [
        (ResponseFamily::Binomial, InnerResidualSource::InnerGradient),
        (ResponseFamily::Gaussian, InnerResidualSource::NormalEquations),
    ] {
        let fit = sine(response.clone());
        let read = || {
            let order = OuterEvalOrder::ValueGradientHessian;
            let read = fit.state().compute_outer_eval_with_order(&array![1.0], order);
            let read = read.expect("the criterion");
            (read.cost.to_bits(), read.gradient.mapv(f64::to_bits))
        };
        let unarmed = read();
        begin_certificate_parts_capture();
        assert_eq!(read(), unarmed, "{response:?}");
        let charge = take_certificate_evidence().inner_residual.expect("a charge");
        assert_eq!(charge.source, source, "{response:?}");
        assert!(charge.energy.is_finite() && charge.energy >= 0.0, "{response:?}: {charge:?}");
    }
}

/// A direct solve returns `β̂` from a backward-stable factorization of `H = XᵀWX + S_λ`, so its
/// residual is rounding: the solve's backward error `(H + ΔH)β̂ = b`, `|ΔH| ≤ γ_(3p+1)·|R̂ᵀ||R̂|`
/// (Higham Thm 10.4) with `‖|R̂ᵀ||R̂|‖ ≤ ‖R̂‖_F² = tr H ≤ √p·‖H‖_F ≤ p·‖H‖_F`, leaves
/// `‖Hβ̂ − b‖ ≤ p·γ_(3p+1)·‖H‖_F·‖β̂‖`. Forming `Hβ̂ − b` and carrying it through the orthogonal
/// reparameterization adds `γ_(p+1)·(‖H‖_F‖β̂‖ + ‖b‖) + γ_p·‖r‖`, at most
/// `3·γ_(p+1)·‖H‖_F·‖β̂‖` more.
#[test]
fn a_direct_gaussian_solve_leaves_a_rounding_level_residual_2954() {
    let fit = sine(ResponseFamily::Gaussian);
    let bundle = fit.state().obtain_eval_bundle(&array![1.0]).expect("a direct solve");
    let solved = &bundle.pirls_result;
    let length = |values: &[f64]| values.iter().map(|v| v * v).sum::<f64>().sqrt();
    let hessian = solved.penalized_hessian_transformed.to_dense();
    let beta: &Array1<f64> = solved.beta_transformed.as_ref();
    let sizes = length(&hessian.iter().copied().collect::<Vec<_>>()) * length(&beta.to_vec());
    let gamma = gam_linalg::roundoff::accumulation_growth;
    let p = beta.len();
    let bound = (p as f64 * gamma(3 * p + 1) + 3.0 * gamma(p + 1)) * sizes;
    let residual = length(&solved.penalized_gradient_transformed.to_vec());
    assert!(residual <= bound, "{residual:e} beside {bound:e}");
}
