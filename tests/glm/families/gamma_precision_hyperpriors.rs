use approx::assert_relative_eq;
use csv::StringRecord;
use gam::{FitConfig, FitResult, encode_recordswith_inferred_schema, fit_from_formula};

fn grouped_fixture(n_per: usize) -> gam::data::EncodedDataset {
    let means = [-2.0_f64, -1.0, 1.0, 2.0];
    let headers = ["g", "y"].into_iter().map(String::from).collect();
    let mut rows = Vec::<StringRecord>::with_capacity(n_per * means.len());
    for (group, mean) in means.iter().enumerate() {
        for i in 0..n_per {
            let noise = 0.01 * ((i % 5) as f64 - 2.0);
            rows.push(StringRecord::from(vec![
                group.to_string(),
                (mean + noise).to_string(),
            ]));
        }
    }
    encode_recordswith_inferred_schema(headers, rows).expect("fixture encoding")
}

#[test]
fn penalty_block_gamma_prior_shrinks_random_effect_coefficients() {
    let data = grouped_fixture(50);
    let cfg = FitConfig {
        family: Some("gaussian".to_string()),
        penalty_block_gamma_priors: vec![("g".to_string(), 1_000.0, 1.0)],
        ..FitConfig::default()
    };
    let fit = match fit_from_formula("y ~ group(g)", &data, &cfg).expect("gamma-prior fit") {
        FitResult::Standard(fit) => fit,
        _ => panic!("expected standard fit"),
    };

    let lambda = fit.fit.lambdas[0];
    assert!(
        (lambda - 1_000.0).abs() / 1_000.0 < 0.10,
        "prior-dominated lambda should stay near shape/rate: {lambda}"
    );
    let re_range = fit.design.random_effect_ranges[0].1.clone();
    let max_abs = fit
        .fit
        .beta
        .slice(ndarray::s![re_range])
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_abs < 0.12,
        "high-precision Gamma prior should shrink group coefficients toward zero, max_abs={max_abs}"
    );
}

#[test]
fn omitted_gamma_prior_matches_uninformed_fit_bitwise() {
    let data = grouped_fixture(12);
    let base_cfg = FitConfig {
        family: Some("gaussian".to_string()),
        ..FitConfig::default()
    };
    let explicit_empty_cfg = FitConfig {
        family: Some("gaussian".to_string()),
        penalty_block_gamma_priors: Vec::new(),
        ..FitConfig::default()
    };
    let base = match fit_from_formula("y ~ group(g)", &data, &base_cfg).expect("base fit") {
        FitResult::Standard(fit) => fit,
        _ => panic!("expected standard fit"),
    };
    let empty =
        match fit_from_formula("y ~ group(g)", &data, &explicit_empty_cfg).expect("empty fit") {
            FitResult::Standard(fit) => fit,
            _ => panic!("expected standard fit"),
        };

    // Both arms route through the same uninformed code path, but two
    // independent fits sharing the global rayon pool can disagree at 1–2
    // ULPs from work-stealing reduction order — not a math error.
    for (b, e) in base.fit.lambdas.iter().zip(empty.fit.lambdas.iter()) {
        assert_relative_eq!(b, e, max_relative = 1e-12);
    }
    for (b, e) in base.fit.beta.iter().zip(empty.fit.beta.iter()) {
        assert_relative_eq!(b, e, max_relative = 1e-12);
    }
    assert_relative_eq!(
        base.fit.reml_score().expect("the fit reports a REML/LAML criterion"),
        empty.fit.reml_score().expect("the fit reports a REML/LAML criterion"),
        max_relative = 1e-12
    );
}

/// Four groups with their own level, a wave in `x`, an idle `z` and a noisy binary `b`.
fn wave_fixture() -> gam::data::EncodedDataset {
    let headers = ["g", "x", "z", "y", "b"].into_iter().map(String::from).collect();
    let rows = (0..200)
        .map(|i| {
            let (group, x) = (i % 4, ((i * 37) % 200) as f64 / 199.0);
            let noise = (i as f64 * 12.9898).sin();
            let y = group as f64 + (12.0 * x).sin() + 0.2 * noise;
            let b = f64::from(u8::from((12.0 * x).sin() + 2.0 * noise > 0.0));
            let z = (i as f64 * 0.618).fract();
            StringRecord::from([group as f64, x, z, y, b].map(|value| value.to_string()).to_vec())
        })
        .collect();
    encode_recordswith_inferred_schema(headers, rows).expect("fixture encoding")
}

fn with_priors(family: &str, priors: &[(&str, f64, f64)]) -> FitConfig {
    FitConfig {
        family: Some(family.to_string()),
        penalty_block_gamma_priors: priors
            .iter()
            .map(|&(label, shape, rate)| (label.to_string(), shape, rate))
            .collect(),
        ..FitConfig::default()
    }
}

/// A prior on the precision of `g` skipped the search for the length scale of the smooth.
#[test]
fn a_prior_on_one_term_leaves_the_search_for_a_length_scale_on() {
    let data = wave_fixture();
    let fit = |priors: &[(&str, f64, f64)]| {
        let config = with_priors("gaussian", priors);
        match fit_from_formula("y ~ matern(x, k=12) + group(g)", &data, &config) {
            Ok(FitResult::Standard(fit)) => fit,
            Ok(_) => panic!("expected a standard fit"),
            Err(error) => panic!("{priors:?}: {error}"),
        }
    };
    let without = fit(&[]);
    // Gamma(1, 0) on a precision is flat, so this is the same model.
    let flat = fit(&[("g", 1.0, 0.0)]);
    let score = |fit: &gam::StandardFitResult| fit.fit.reml_score().expect("a REML criterion");
    println!("criterion {} without a prior, {} with a flat one", score(&without), score(&flat));
    assert_relative_eq!(score(&without), score(&flat), max_relative = 1e-6);
    let fitted = |fit: &gam::StandardFitResult| {
        fit.design.apply(fit.fit.beta.view()).expect("the fitted values")
    };
    for (a, b) in fitted(&without).iter().zip(&fitted(&flat)) {
        assert!((a - b).abs() < 1e-3, "{a} without a prior, {b} with a flat one");
    }

    let strong = fit(&[("g", 100_000.0, 100.0)]);
    let block = strong
        .design
        .penaltyinfo
        .iter()
        .position(|info| info.termname.as_deref() == Some("g"))
        .expect("the ridge of g");
    let lambda = strong.fit.lambdas[block];
    assert!((lambda / 1_000.0 - 1.0).abs() < 0.05, "the prior sets this one: {lambda}");
    assert!(strong.kappa_timing.is_some(), "and the length scale is still searched");
}

/// Of these, the first was fitted without its bounds, the second without the prior, and the third
/// at the starting value of the curvature.
#[test]
fn priors_are_refused_where_the_fit_does_not_read_them() {
    let data = wave_fixture();
    let cases = [
        ("gaussian", "y ~ bounded(x, min=0, max=3) + group(g)", "g", "bounded()"),
        ("binomial", "b ~ x + group(g) + link(type=flexible(logit))", "g", "a flexible link"),
        ("gaussian", "y ~ curv(x, z)", "penalty:0", "curv()"),
    ];
    for (family, formula, label, part) in cases {
        let config = with_priors(family, &[(label, 2.0, 1.0)]);
        match fit_from_formula(formula, &data, &config) {
            Ok(_) => panic!("{formula}: fitted"),
            Err(error) => {
                let message = error.to_string();
                assert!(
                    message.contains("precision_hyperpriors is not supported") && message.contains(part),
                    "{formula}: {message}"
                );
            }
        }
    }
}

#[test]
fn block_specific_gamma_prior_overrides_term_wide_default() {
    // `g:0` names the random-effect block itself, `g` the whole term. The
    // block-specific key must win whatever the byte order of the two labels,
    // and the shadowed term-wide key is a known label, not an unknown one.
    let data = grouped_fixture(50);
    let cfg = FitConfig {
        family: Some("gaussian".to_string()),
        penalty_block_gamma_priors: vec![
            ("g".to_string(), 1.0, 1.0),
            ("g:0".to_string(), 1_000.0, 1.0),
        ],
        ..FitConfig::default()
    };
    let fit = match fit_from_formula("y ~ group(g)", &data, &cfg).expect("layered-prior fit") {
        FitResult::Standard(fit) => fit,
        _ => panic!("expected standard fit"),
    };
    let lambda = fit.fit.lambdas[0];
    assert!(
        (lambda - 1_000.0).abs() / 1_000.0 < 0.10,
        "the block-specific prior should dominate lambda: {lambda}"
    );
}

#[test]
fn two_block_specific_gamma_priors_for_one_block_are_ambiguous() {
    let data = grouped_fixture(12);
    let cfg = FitConfig {
        family: Some("gaussian".to_string()),
        penalty_block_gamma_priors: vec![
            ("g:0".to_string(), 1_000.0, 1.0),
            ("penalty:0".to_string(), 1.0, 1.0),
        ],
        ..FitConfig::default()
    };
    let message = match fit_from_formula("y ~ group(g)", &data, &cfg) {
        Ok(_) => panic!("two equally specific keys for one block must be rejected"),
        Err(err) => err.to_string(),
    };
    assert!(
        message.contains("ambiguous"),
        "expected an ambiguity error, got: {message}"
    );
}
