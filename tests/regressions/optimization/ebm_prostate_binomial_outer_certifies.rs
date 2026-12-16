//! Binomial-logit fit on the prostate benchmark whose pc2 range penalty runs
//! toward `λ = ∞` must return a certified outer optimum.
//!
//! This is the fit the EBM binomial-logit quality comparison makes
//! (`y ~ s(pc1, k=5) + s(pc2, k=5)` on the 3-of-4 training rows). Along
//! coordinate 2 the criterion falls as `−c·e^{−ρ}`, so a search may certify
//! anywhere on that tail once the rest of the fall is below its bound. #1561
//! recorded the fit refused with the coordinate held on its rail, and a later
//! search was refused where the block correction jumped on the same tail.
//!
//! The assertions are on the certificate itself, not on the route. A rail
//! certificate for coordinate 2 is as valid as a gradient certificate, but any
//! rail it reports must carry evidence its own well-formedness rule admits.

use gam::inference::data::EncodedDataset;
use gam::{FitConfig, FitResult, fit_from_formula, init_parallelism, load_csvwith_inferred_schema};
use ndarray::Array2;
use std::path::Path;

const PROSTATE_CSV: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/bench/datasets/prostate.csv");

#[test]
fn prostate_binomial_logit_outer_optimum_certifies() {
    init_parallelism();
    let ds = load_csvwith_inferred_schema(Path::new(PROSTATE_CSV)).expect("load prostate.csv");
    let train_rows: Vec<usize> = (0..ds.values.nrows()).filter(|i| i % 4 != 0).collect();
    let mut values = Array2::<f64>::zeros((train_rows.len(), ds.headers.len()));
    for (r, &i) in train_rows.iter().enumerate() {
        values.row_mut(r).assign(&ds.values.row(i));
    }
    let train = EncodedDataset {
        headers: ds.headers.clone(),
        values,
        schema: ds.schema.clone(),
        column_kinds: ds.column_kinds.clone(),
    };
    let config = FitConfig {
        family: Some("binomial".to_string()),
        link: Some("logit".to_string()),
        ..FitConfig::default()
    };
    let fit = fit_from_formula("y ~ s(pc1, k=5) + s(pc2, k=5)", &train, &config)
        .expect("prostate binomial-logit fit must return a certified outer optimum");
    let FitResult::Standard(standard) = &fit else {
        panic!("a two-smooth binomial formula fits as a standard model");
    };

    let lambdas = &standard.fit.lambdas;
    assert_eq!(lambdas.len(), 4, "two smooths, two penalties each: {lambdas:?}");
    assert!(
        lambdas.iter().all(|l| l.is_finite() && *l > 0.0),
        "every returned smoothing parameter is a finite positive number: {lambdas:?}"
    );
    assert!(
        lambdas.iter().all(|&lambda| lambda <= lambdas[2]),
        "pc2's range penalty is the coordinate running toward λ = ∞ that this \
         regression is about: {lambdas:?}"
    );
    let score = standard
        .fit
        .reml_score()
        .expect("a binomial fit with a positive-rank penalized Hessian has a LAML criterion");
    assert!(score.is_finite(), "LAML criterion {score}");

    let certificate = standard
        .fit
        .convergence_evidence()
        .outer_certificate()
        .expect("the outer optimum carries its certificate");
    assert!(
        certificate.certifies(),
        "outer certificate refused: {:?}\n{certificate:#?}",
        certificate.refusal()
    );
    let stationarity = &certificate.stationarity;
    assert!(
        stationarity.projected_norm() <= stationarity.bound(),
        "load-bearing residual {:.3e} exceeds its bound {:.3e} ({})",
        stationarity.projected_norm(),
        stationarity.bound(),
        stationarity.rung().label
    );
    for rail in stationarity.rails() {
        assert!(
            rail.evidence.admits(rail.tail_constant),
            "rail on coordinate {} carries {} evidence that does not admit its \
             tail constant {}: {rail:?}",
            rail.index,
            rail.evidence.route(),
            rail.tail_constant
        );
    }
}
