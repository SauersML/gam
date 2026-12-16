use gam::inference::quadrature::{QuadratureContext, integrated_family_moments_jet};
use gam::types::{GlmLikelihoodSpec, InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};
use rand::{RngExt, SeedableRng, rngs::StdRng};

#[test]
fn integrated_family_moments_jet_matches_lognormal_mean_for_poisson_log_link() {
    let mut rng = StdRng::seed_from_u64(42);
    let ctx = QuadratureContext::new();
    let likelihood = GlmLikelihoodSpec::canonical(LikelihoodSpec::new(
        ResponseFamily::Poisson,
        InverseLink::Standard(StandardLink::Log),
    ));

    for _ in 0..32 {
        let eta = rng.random_range(-2.0..2.0);
        let sigma = rng.random_range(0.01..1.2);
        let got = integrated_family_moments_jet(&ctx, &likelihood, eta, sigma)
            .expect("integrated family moments should evaluate for finite eta and sigma")
            .mean;
        let expected = (eta + 0.5 * sigma * sigma).exp();
        let rel_err = ((got - expected) / expected).abs();
        assert!(
            rel_err < 2e-8,
            "Poisson-log integrated mean should match exp(eta + sigma^2/2) within GHQ error; got rel_err={rel_err:.3e}, eta={eta:.4}, sigma={sigma:.4}"
        );
    }
}
