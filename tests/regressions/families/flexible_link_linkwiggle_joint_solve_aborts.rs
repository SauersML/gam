//! A learned binomial link (#872, #1596, #2668), with the default knots and with those of
//! `linkwiggle(...)`, either carries its fitted correction or is refused with a message that
//! names it. It is never the plain base link under another name.
//!
//! The base link is the limit of the learned one at large smoothing, so the learned link's
//! deviance is no worse. The comparison is with `link(type=probit)`: `flexible(probit)` alone
//! is a learned link too, and one with more knots than `linkwiggle(internal_knots=4)` can fit
//! the data more closely.

use csv::StringRecord;
use gam::{FitConfig, FitResult, encode_recordswith_inferred_schema, fit_from_formula};
use gam_math::probability::normal_cdf;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Uniform};

fn encode(x: &[f64], y: &[f64]) -> gam::inference::data::EncodedDataset {
    let headers: Vec<String> = ["y", "x"].into_iter().map(String::from).collect();
    let rows: Vec<StringRecord> = (0..x.len())
        .map(|i| StringRecord::from(vec![y[i].to_string(), x[i].to_string()]))
        .collect();
    encode_recordswith_inferred_schema(headers, rows).expect("encode")
}

fn binomial_cfg() -> FitConfig {
    FitConfig {
        family: Some("binomial".to_string()),
        ..FitConfig::default()
    }
}

fn in_sample_deviance(fit: &FitResult) -> f64 {
    match fit {
        FitResult::Standard(f) => f.fit.deviance,
        _ => panic!("expected a standard fit"),
    }
}

fn assert_wiggle_engages_or_fails_loud(mean: &str, ds: &gam::inference::data::EncodedDataset) {
    let cfg = binomial_cfg();
    let plain = format!("{mean} + link(type=probit)");
    let dev_plain = in_sample_deviance(
        &fit_from_formula(&plain, ds, &cfg).unwrap_or_else(|e| panic!("{plain} must fit: {e:?}")),
    );
    assert!(dev_plain.is_finite(), "{plain}: deviance {dev_plain}");

    for knots in ["", " + linkwiggle(internal_knots=4)"] {
        let formula = format!("{mean} + link(type=flexible(probit)){knots}");
        match fit_from_formula(&formula, ds, &cfg) {
            Ok(fit) => {
                let FitResult::Standard(learned) = &fit else {
                    panic!("{formula}: expected a standard fit");
                };
                assert!(
                    learned.wiggle_knots.is_some(),
                    "{formula} returned the plain base link without a word (#1596)"
                );
                let deviance = in_sample_deviance(&fit);
                assert!(
                    deviance <= dev_plain + 1e-3 * (1.0 + dev_plain.abs()),
                    "{formula}: deviance {deviance} is worse than {dev_plain} of the plain link"
                );
            }
            Err(e) => {
                let msg = format!("{e:?}").to_lowercase();
                assert!(
                    msg.contains("wiggle") || msg.contains("flexible") || msg.contains("converge"),
                    "{formula} was refused without naming the learned link: {e:?}"
                );
            }
        }
    }
}

#[test]
fn flexible_link_linkwiggle_smooth_mean_engages_or_fails_loud() {
    // Pure-probit DGP with a flexible smooth mean: the issue's exact repro.
    let n = 300usize;
    let mut rng = StdRng::seed_from_u64(0);
    let ux = Uniform::new(-2.5_f64, 2.5_f64).expect("uniform");
    let uu = Uniform::new(0.0_f64, 1.0_f64).expect("uniform01");
    let x: Vec<f64> = (0..n).map(|_| ux.sample(&mut rng)).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            let p = normal_cdf(0.8 * xi);
            if uu.sample(&mut rng) < p { 1.0 } else { 0.0 }
        })
        .collect();
    let ds = encode(&x, &y);
    assert_wiggle_engages_or_fails_loud("y ~ s(x)", &ds);
}

#[test]
fn flexible_link_linkwiggle_parametric_mean_engages_or_fails_loud() {
    // Parametric mean with a genuinely misspecified link: the monotone link
    // warp is NOT redundant with the (linear) mean term, so the joint solve has
    // real work to do. It must engage the warp or fail loudly — never silently
    // return the no-wiggle baseline (#1596).
    let n = 600usize;
    let mut rng = StdRng::seed_from_u64(7);
    let ux = Uniform::new(-3.0_f64, 3.0_f64).expect("uniform");
    let uu = Uniform::new(0.0_f64, 1.0_f64).expect("uniform01");
    let x: Vec<f64> = (0..n).map(|_| ux.sample(&mut rng)).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            let p = normal_cdf(1.8 * (0.7 * xi).tanh());
            if uu.sample(&mut rng) < p { 1.0 } else { 0.0 }
        })
        .collect();
    let ds = encode(&x, &y);
    assert_wiggle_engages_or_fails_loud("y ~ x", &ds);
}
