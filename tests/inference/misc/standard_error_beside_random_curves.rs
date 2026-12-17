//! The standard error of a population effect beside random curves.
//!
//! Groups with the same rows give one slope each, and these slopes are independent draws. The
//! standard error of their mean is their standard deviation over the root of their number, and
//! REML's estimate of the variance between the groups reproduces it. Handing the average of the
//! random curves to `x` or `s(x)` leaves only the residual's share: the error for these groups,
//! not for the groups they were drawn from. The same holds for the levels of the groups and an arm
//! that each group is in.

use csv::StringRecord;
use gam::{
    FitConfig, FitResult, encode_recordswith_inferred_schema, fit_from_formula, init_parallelism,
};
use ndarray::{Array2, s};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};

const GROUPS: usize = 18;
const ROWS: usize = 10;

#[test]
fn a_population_effect_is_as_uncertain_as_the_groups_differ() {
    init_parallelism();
    let mut rng = StdRng::seed_from_u64(1);
    let mut normal = |sd: f64| Normal::new(0.0, sd).unwrap().sample(&mut rng);
    let centre = (ROWS - 1) as f64 / 2.0;
    let spread: f64 = (0..ROWS).map(|day| (day as f64 - centre).powi(2)).sum();
    let mut records = Vec::new();
    // Every group's level in the middle of `x`, and its slope.
    let mut lines = Array2::<f64>::zeros((GROUPS, 2));
    for group in 0..GROUPS {
        let arm = group % 2;
        let level = [250.0, 550.0][arm] + normal(25.0);
        let slope = 10.0 + normal(6.0);
        for day in 0..ROWS {
            let x = day as f64;
            let y = level + slope * x + normal(25.0);
            lines[[group, 0]] += y / ROWS as f64;
            lines[[group, 1]] += (x - centre) * y / spread;
            let name = ["control", "treated"][arm].to_string();
            records.push(StringRecord::from(vec![x.to_string(), format!("g{group}"), name, y.to_string()]));
        }
    }
    // The change from a group's first row to its last, and to the first row of the next group,
    // which is in the other arm.
    let last = (ROWS - 1) as f64;
    let along_x = (ROWS - 1, last * lines.column(1).std(1.0) / (GROUPS as f64).sqrt());
    let variance_in = |arm: usize| lines.slice(s![arm..;2, 0]).var(1.0) / (GROUPS / 2) as f64;
    let between_arms = (ROWS, (variance_in(0) + variance_in(1)).sqrt());
    let headers = ["x", "g", "arm", "y"].map(String::from).to_vec();
    let data = encode_recordswith_inferred_schema(headers, records).expect("encode");
    let mut ratios = Vec::new();
    for (formula, (row, expected)) in [
        ("y ~ x + s(x, g, bs=re)", along_x),
        ("y ~ x + fs(x, g, k=5)", along_x),
        ("y ~ s(x) + fs(x, g, k=5)", along_x),
        ("y ~ arm + s(x, g, bs=fs, k=5, by=arm)", between_arms),
    ] {
        let FitResult::Standard(fit) =
            fit_from_formula(formula, &data, &FitConfig::default()).expect(formula)
        else {
            panic!("{formula} is a standard fit");
        };
        let design = fit.design.design.try_to_dense_by_chunks("test").expect("the design");
        let mut change = &design.row(row) - &design.row(0);
        for range in &fit.design.exchangeable_ranges {
            change.slice_mut(s![range.clone()]).fill(0.0);
        }
        let covariance = fit.fit.beta_covariance().expect("a covariance");
        let error = change.dot(&covariance.dot(&change)).sqrt();
        println!("{formula}: standard error {error:.4}, from the groups' lines {expected:.4}");
        ratios.push((formula, error / expected));
    }
    assert!(ratios.iter().all(|(_, ratio)| (0.9..1.25).contains(ratio)), "{ratios:?}");
}
