use crate::common::{cli_fit, read_column, write_csv};
use gam::test_support::cli_harness::run_or_panic;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};
use statrs::distribution::{ContinuousCDF, FisherSnedecor};
use std::process::Command;

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn squares(values: &[f64], center: f64) -> f64 {
    values.iter().map(|v| (v - center).powi(2)).sum()
}

/// The p-value of equal means of the groups, by the analysis of variance.
fn equal_means(groups: &[Vec<f64>]) -> f64 {
    let all = groups.concat();
    let within: f64 = groups.iter().map(|group| squares(group, mean(group))).sum();
    let between = squares(&all, mean(&all)) - within;
    let [above, below] = [groups.len() - 1, all.len() - groups.len()].map(|count| count as f64);
    let law = FisherSnedecor::new(above, below).expect("a law");
    1.0 - law.cdf((between / above) / (within / below))
}

/// Five populations differ in two covariates that move a score. `gam fit` transforms the score to a
/// normal one, given the covariates, and then neither the means nor the variances of the populations
/// differ. `scales` is added to the options of the smooth. Returns the saved model.
fn equalized(scales: &str) -> String {
    let mut rng = StdRng::seed_from_u64(7);
    let mut x = vec![Vec::new(); 5];
    for i in 0..1500 {
        let draw: f64 = StandardNormal.sample(&mut rng);
        x[i % 5].push(draw);
    }
    let score: Vec<f64> = (0..300)
        .map(|i| {
            let (a, b) = (x[0][i], x[2][i]);
            let noise: f64 = StandardNormal.sample(&mut rng);
            1.4 * a + 0.6 * (a * a - 1.0) + b + 0.4 * b.tanh() + 0.6 * noise
        })
        .collect();
    let mut order: Vec<usize> = (0..300).collect();
    order.sort_by(|&i, &j| (x[0][i] + x[2][i]).total_cmp(&(x[0][j] + x[2][j])));

    let folder = tempfile::tempdir().expect("a folder");
    let [data, model, out] =
        ["data.csv", "model.json", "out.csv"].map(|name| folder.path().join(name));
    let mut columns: Vec<(&str, &[f64])> = vec![("score", &score)];
    let names = ["x1", "x2", "x3", "x4", "x5"];
    columns.extend(names.iter().zip(&x).map(|(name, values)| (*name, &values[..])));
    write_csv(&data, &columns);
    let smooth = format!(
        "duchon(x1, x2, x3, x4, x5, centers=12, order=0, power=8, length_scale=auto{scales})"
    );
    let options = ["--family", "transformation-normal"];
    cli_fit(&data, &format!("score ~ {smooth}"), &options, &model);
    // `gam predict` gives the mean of the response; the normal value of a row is its score.
    let mut command = Command::new(gam::gam_binary!());
    command.arg("transformation-score").arg(&model).arg(&data).arg("--out").arg(&out);
    run_or_panic(command, "gam transformation-score");

    let z = read_column(&out, "score");
    let variance = squares(&z, mean(&z)) / 300.0;
    assert!(mean(&z).abs() <= 0.15, "the mean is {}", mean(&z));
    assert!((0.5..=2.0).contains(&variance), "the variance is {variance}");
    let groups: Vec<Vec<f64>> =
        order.chunks(60).map(|rows| rows.iter().map(|&i| z[i]).collect()).collect();
    // Equal distances from the median mean equal variances (Brown and Forsythe).
    let distances: Vec<Vec<f64>> = groups
        .iter()
        .map(|group| {
            let mut sorted = group.clone();
            sorted.sort_by(f64::total_cmp);
            let median = 0.5 * (sorted[29] + sorted[30]);
            group.iter().map(|v| (v - median).abs()).collect()
        })
        .collect();
    let [means, variances] = [&groups, &distances].map(|groups| equal_means(groups));
    assert!(means >= 0.05, "the means differ, p = {means}");
    assert!(variances >= 0.05, "the variances differ, p = {variances}");
    std::fs::read_to_string(&model).expect("a saved model")
}

#[test]
fn a_transformed_score_has_one_law_in_every_population() {
    equalized("");
}

/// With a length scale for each covariate.
#[test]
fn a_transformed_score_has_one_law_in_every_population_with_scaled_axes_4567() {
    let model = equalized(", scale_dims=true");
    assert!(model.contains("\"aniso_log_scales\":["), "the axes have no scales of their own");
}
