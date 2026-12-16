//! Without a family the response decides. Counts were once taken as Gaussian (#1065).

use crate::common::{config, dataset, fit_standard, grid};
use gam::test_support::rng::{Distributions, TestRng};
use gam::types::{InverseLink, ResponseColumnKind, ResponseFamily, StandardLink};
use gam::{FitConfig, resolve_family};
use ndarray::Array1;

#[test]
fn the_response_decides_about_the_family_1065() {
    use ResponseFamily::{Binomial, Gaussian, Poisson};
    use StandardLink::{Identity, Log, Logit};
    for (values, family, link) in [
        (vec![0.0, 1.0, 2.0, 3.0, 0.0, 5.0, 1.0, 12.0, 4.0, 2.0], Poisson, Log),
        // Each integer has an exact value, so its neighbors are no counts.
        (vec![0.0, 1.0 + 1e-12, 2.0 - 5e-10, 7.0, 3.0 + 1e-10], Gaussian, Identity),
        (vec![0.3, 1.7, 2.25, 3.9, 0.01, 5.5, 1.42, 12.8], Gaussian, Identity),
        (vec![0.0, 1.0, 2.0, -1.0, 3.0], Gaussian, Identity),
        (vec![0.0, 1.0, 1.0, 0.0, 1.0, 0.0], Binomial, Logit),
    ] {
        let y = Array1::from(values);
        let found = resolve_family(None, None, None, y.view(), ResponseColumnKind::Numeric, "y");
        let found = found.expect("a family");
        assert_eq!(found.response, family, "{y}");
        assert_eq!(found.link, InverseLink::Standard(link), "{y}");
    }
}

#[test]
fn counts_without_a_family_get_the_poisson_fit_1065() {
    let mut rng = TestRng::new(1065);
    let x = grid(300);
    let y: Vec<f64> =
        x.iter().map(|x| rng.poisson((1.0 + 0.7 * (6.0 * x).sin()).exp()) as f64).collect();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let [found, given] = [FitConfig::default(), config("poisson")]
        .map(|config| fit_standard("y ~ s(x, k=8)", &data, &config).fit.beta);
    assert_eq!(found, given);
}
