//! The mixture link against its definition: softmax weights times the logit,
//! probit and cloglog inverse links, value and slope.

use gam::mixture_link::{mixture_inverse_link_jet, state_fromspec};
use gam::types::{LinkComponent, MixtureLinkSpec};
use ndarray::Array1;
use statrs::distribution::{Continuous, ContinuousCDF, Normal};

#[test]
fn mixture_link_is_the_weighted_sum_of_its_components() {
    // ---- target weights π = (0.40, 0.35, 0.25) over (logit, probit, cloglog) ----
    // gam's softmax fixes the LAST component's logit at 0, so the free logits are
    //   ρ_1 = ln(π_1/π_3) = ln(0.40/0.25) = ln(1.6)
    //   ρ_2 = ln(π_2/π_3) = ln(0.35/0.25) = ln(1.4)
    // which reproduce π exactly through softmax_last_fixedzero.
    let pi_target = [0.40_f64, 0.35, 0.25];
    let rho = Array1::from(vec![
        (pi_target[0] / pi_target[2]).ln(),
        (pi_target[1] / pi_target[2]).ln(),
    ]);
    let spec = MixtureLinkSpec {
        components: vec![
            LinkComponent::Logit,
            LinkComponent::Probit,
            LinkComponent::CLogLog,
        ],
        initial_rho: rho.clone(),
    };
    let state = state_fromspec(&spec).expect("construct mixture link state");

    // ---- simplex contract: π_j ≥ 0 and Σπ_j = 1 to machine precision ----------
    let pi = state.pi.to_vec();
    assert_eq!(pi.len(), 3, "three-component blend");
    let pi_sum: f64 = pi.iter().sum();
    for (j, &p) in pi.iter().enumerate() {
        assert!(
            p >= 0.0,
            "softmax weight π_{j} must be nonnegative, got {p}"
        );
    }
    assert!(
        (pi_sum - 1.0).abs() < 1e-15,
        "softmax weights must sum to 1 to machine precision, got Σπ={pi_sum:.17e}"
    );
    // Recovered weights match the intended simplex point.
    for (j, (&got, &want)) in pi.iter().zip(pi_target.iter()).enumerate() {
        assert!(
            (got - want).abs() < 1e-12,
            "weight π_{j} mismatch: got {got:.17e} want {want:.17e}"
        );
    }
    // Identifiability: free logits recover the optimized weights, π_j/π_K=exp(ρ_j).
    let pi_k = pi[2];
    for (j, &r) in rho.iter().enumerate() {
        let ratio = pi[j] / pi_k;
        assert!(
            (ratio - r.exp()).abs() < 1e-12,
            "identifiability: π_{j}/π_K should equal exp(ρ_{j}); got {ratio:.17e} vs {:.17e}",
            r.exp()
        );
    }

    // ---- realistic η grid: η = design·β from a cubic B-spline basis (k=5) ------
    // x ~ U(0,10) on a deterministic grid; a fixed cubic-spline basis (5 columns)
    // with a fixed β yields a smoothly varying linear predictor that exercises
    // both tails of all three inverse links. This is identical data fed to both
    // engines: we emit η itself to R, so there is zero basis-convention drift —
    // the comparison is strictly about the link blend, not the basis.
    let n = 600usize;
    let x: Vec<f64> = (0..n)
        .map(|i| 10.0 * (i as f64) / (n as f64 - 1.0))
        .collect();

    // Cubic (degree-3) B-spline-like basis with 5 columns over [0,10] using a
    // simple cardinal cubic on 5 equally spaced centers; this is only a vehicle
    // to generate a structured, wiggly η — its exact form is irrelevant because
    // η is shared verbatim with the reference.
    let centers = [1.0_f64, 3.25, 5.5, 7.75, 10.0];
    let scale = 2.25_f64;
    let beta = [1.4_f64, -2.1, 1.8, -1.6, 1.1];
    let eta: Vec<f64> = x
        .iter()
        .map(|&xi| {
            let mut e = -0.4; // intercept-like offset to spread η across (0,1) in μ
            for c in 0..5 {
                let z = (xi - centers[c]) / scale;
                // cubic radial-ish bump (cardinal cubic): max(0, 1-|z|)^3 weighting
                let t = (1.0 - z.abs()).max(0.0);
                e += beta[c] * t * t * t;
            }
            e
        })
        .collect();

    // ---- gam: μ̂ and μ̂' via the mixture inverse-link jet (pure link eval) ------
    // We capture BOTH the value (mu) and the analytic η-slope (d1 = dμ/dη). The
    // derivative channel is the strong correctness check: it pins the analytic
    // shape of the blend, not merely its level.
    let mut gam_mu: Vec<f64> = Vec::with_capacity(n);
    let mut gam_dmu: Vec<f64> = Vec::with_capacity(n);
    for &e in &eta {
        let jet = mixture_inverse_link_jet(&state, e);
        gam_mu.push(jet.mu);
        gam_dmu.push(jet.d1);
    }

    // STRUCTURE — proper-mean range: a binomial mean from a convex blend of
    // proper inverse links must lie strictly in (0,1) for finite η, and its slope
    // must be strictly positive (every component inverse link is increasing).
    for (i, (&m, &dm)) in gam_mu.iter().zip(gam_dmu.iter()).enumerate() {
        assert!(
            m > 0.0 && m < 1.0,
            "mixture μ must lie in (0,1); μ[{i}]={m:.17e} at η={:.6}",
            eta[i]
        );
        assert!(
            dm > 0.0,
            "mixture μ' must be strictly increasing; μ'[{i}]={dm:.17e} at η={:.6}",
            eta[i]
        );
    }

    let normal = Normal::new(0.0, 1.0).expect("standard normal");
    for (i, &e) in eta.iter().enumerate() {
        let logit = 1.0 / (1.0 + (-e).exp());
        let mu = pi_target[0] * logit + pi_target[1] * normal.cdf(e)
            - pi_target[2] * (-e.exp()).exp_m1();
        let slope = pi_target[0] * logit * (1.0 - logit)
            + pi_target[1] * normal.pdf(e)
            + pi_target[2] * (e - e.exp()).exp();
        assert!(
            (gam_mu[i] - mu).abs() < 1e-9,
            "blend at eta={e}: {} against {mu}",
            gam_mu[i]
        );
        assert!(
            (gam_dmu[i] - slope).abs() < 1e-9,
            "slope at eta={e}: {} against {slope}",
            gam_dmu[i]
        );
    }
}
