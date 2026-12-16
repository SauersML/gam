//! The standard error of a population effect beside random curves.
//!
//! Groups with the same rows give one slope each, and these slopes are independent draws. The
//! standard error of their mean is their standard deviation over the root of their number, and
//! REML's estimate of the variance between the groups reproduces it. Handing the average of the
//! random curves to `x` or `s(x)` leaves only the residual's share: the error for these groups,
//! not for the groups they were drawn from.

use csv::StringRecord;
use gam::{
    FitConfig, FitResult, encode_recordswith_inferred_schema, fit_from_formula, init_parallelism,
};
use ndarray::{Array1, s};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};

const GROUPS: usize = 18;
const ROWS: usize = 10;

#[test]
fn a_population_slope_is_as_uncertain_as_the_slopes_of_the_groups() {
    init_parallelism();
    let mut rng = StdRng::seed_from_u64(1);
    let mut normal = |sd: f64| Normal::new(0.0, sd).unwrap().sample(&mut rng);
    let centre = (ROWS - 1) as f64 / 2.0;
    let spread: f64 = (0..ROWS).map(|day| (day as f64 - centre).powi(2)).sum();
    let mut records = Vec::new();
    let mut slopes = Array1::<f64>::zeros(GROUPS);
    for group in 0..GROUPS {
        let (level, slope) = (250.0 + normal(25.0), 10.0 + normal(6.0));
        for day in 0..ROWS {
            let x = day as f64;
            let y = level + slope * x + normal(25.0);
            slopes[group] += (x - centre) * y / spread;
            records.push(StringRecord::from(vec![x.to_string(), format!("g{group}"), y.to_string()]));
        }
    }
    let expected = slopes.std(1.0) / (GROUPS as f64).sqrt();
    let headers = ["x", "g", "y"].map(String::from).to_vec();
    let data = encode_recordswith_inferred_schema(headers, records).expect("encode");
    let mut ratios = Vec::new();
    for formula in ["y ~ x + s(x, g, bs=re)", "y ~ x + fs(x, g, k=5)", "y ~ s(x) + fs(x, g, k=5)"] {
        let FitResult::Standard(fit) =
            fit_from_formula(formula, &data, &FitConfig::default()).expect(formula)
        else {
            panic!("{formula} is a standard fit");
        };
        // The change of the population's predictor from the first day of a group to its last.
        let design = fit.design.design.try_to_dense_by_chunks("test").expect("the design");
        let mut change = &design.row(ROWS - 1) - &design.row(0);
        for range in &fit.design.exchangeable_ranges {
            change.slice_mut(s![range.clone()]).fill(0.0);
        }
        let covariance = fit.fit.beta_covariance().expect("a covariance");
        let error = change.dot(&covariance.dot(&change)).sqrt() / (ROWS - 1) as f64;
        println!("{formula}: standard error {error:.4}, from the groups' slopes {expected:.4}");
        ratios.push((formula, error / expected));
    }
    assert!(ratios.iter().all(|(_, ratio)| (0.9..1.25).contains(ratio)), "{ratios:?}");
}
