use gam::mixture_link::{
    sas_log_delta_domain_bound, state_from_beta_logisticspec, state_from_sasspec, state_fromspec,
};
use gam::types::{LinkComponent, MixtureLinkSpec, SasLinkSpec};
use ndarray::array;

#[test]
fn mixture_state_fromspec_uses_last_zero_logit_softmax_that_sums_to_one() {
    let spec = MixtureLinkSpec {
        components: vec![
            LinkComponent::Probit,
            LinkComponent::Logit,
            LinkComponent::CLogLog,
        ],
        initial_rho: array![2.0, -1.0],
    };
    let state =
        state_fromspec(&spec).expect("MixtureLinkSpec should build a valid MixtureLinkState");
    let exp_logits = [2.0_f64.exp(), (-1.0_f64).exp(), 0.0_f64.exp()];
    let z = exp_logits.iter().sum::<f64>();
    let expected = [exp_logits[0] / z, exp_logits[1] / z, exp_logits[2] / z];

    assert!(
        (state.pi.sum() - 1.0).abs() <= 1e-12,
        "MixtureLinkState pi should be a probability vector with sum exactly one"
    );
    for (i, expected_i) in expected.into_iter().enumerate() {
        assert!(
            (state.pi[i] - expected_i).abs() <= 1e-12,
            "MixtureLinkState pi should match softmax(rho with final fixed zero logit) for every component"
        );
    }
}

#[test]
fn sas_state_fromspec_bounds_delta_with_sas_log_delta_bound_transform() {
    let spec = SasLinkSpec {
        initial_epsilon: 0.3,
        initial_log_delta: 100.0,
    };
    let state =
        state_from_sasspec(spec).expect("SAS spec with finite parameters should be accepted");
    // `B` is the log-delta chart's own domain, read from its one definition so
    // this expectation cannot drift from the map it is about. The bounded latent
    // map is the interior-exact compact-support splice `smooth_bound_jet`, NOT
    // `B*tanh(x/B)`: it is the identity on `|x| <= SPLICE_INTERIOR_FRAC*B` and
    // saturates to exactly `+/-B` for `|x| >= (2 - SPLICE_INTERIOR_FRAC)*B`.
    // `log_delta = 100` is deep in the saturated branch, so the effective
    // log-delta is exactly `B` and `delta` is exactly `exp(B)` -- a bit-exact
    // expectation, which is strictly stronger than the old `tanh` form.
    let bound = sas_log_delta_domain_bound();
    assert!(
        spec.initial_log_delta.abs() >= (2.0 - 0.8) * bound,
        "fixture must sit in the saturated branch for the exact-saturation expectation to bite"
    );
    let expected_delta = bound.exp();

    assert!(
        (state.delta - expected_delta).abs() <= 1e-12,
        "SAS state delta must saturate to exp(B) at |log_delta| >= 1.2*B so raw log_delta is bounded; got {} want {}",
        state.delta,
        expected_delta
    );
}

#[test]
fn beta_logistic_state_fromspec_uses_same_bounded_delta_parameterization_as_sas() {
    let spec = SasLinkSpec {
        initial_epsilon: -0.2,
        initial_log_delta: 100.0,
    };
    let state = state_from_beta_logisticspec(spec)
        .expect("Beta-logistic spec with finite parameters should be accepted");
    // Same saturated-branch reasoning as the SAS test above: the shared bounded
    // map is the compact-support splice, exactly `+/-B` past `1.2*B`, with `B`
    // read from the chart's own definition.
    let bound = sas_log_delta_domain_bound();
    assert!(
        spec.initial_log_delta.abs() >= (2.0 - 0.8) * bound,
        "fixture must sit in the saturated branch for the exact-saturation expectation to bite"
    );
    let expected_delta = bound.exp();

    assert!(
        (state.delta - expected_delta).abs() <= 1e-12,
        "Beta-logistic state delta must use the same bounded SAS transform and saturate to exp(B); got {} want {}",
        state.delta,
        expected_delta
    );
}
