//! `y ~ x` has a ridge on the slope. Its strength must be a minimum of the criterion over all
//! strengths: a count model once removed a slope of 2.8 standard errors, at a strength where the
//! criterion is nearly level and 2.4 above its minimum (#4572).
use gam::{
    FitConfig, FitResult, encode_recordswith_inferred_schema, fit_from_formula, init_parallelism,
};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rand_distr::{Distribution, Poisson};

const N: usize = 240;

/// The cumulant of a row and its two derivatives: the mean and the variance.
type Family = fn(f64) -> [f64; 3];

struct Rows {
    x: Vec<f64>,
    y: Vec<f64>,
    offset: Vec<f64>,
    family: Family,
}

/// The log-likelihood, the score and the information of an intercept and a slope.
fn at(rows: &Rows, [a, b]: [f64; 2]) -> (f64, [f64; 2], [f64; 3]) {
    let (mut value, mut score, mut information) = (0.0, [0.0; 2], [0.0; 3]);
    for ((x, y), offset) in rows.x.iter().zip(&rows.y).zip(&rows.offset) {
        let eta = offset + a + b * x;
        let [cumulant, mean, variance] = (rows.family)(eta);
        value += y * eta - cumulant;
        score[0] += y - mean;
        score[1] += x * (y - mean);
        information[0] += variance;
        information[1] += x * variance;
        information[2] += x * x * variance;
    }
    (value, score, information)
}

/// The criterion at one ridge, and the coefficients there.
fn criterion(rows: &Rows, ridge: f64) -> (f64, [f64; 2]) {
    let mut beta = [0.0; 2];
    // Newton steps from an intercept that matches the total: the likelihoods are concave.
    let total: f64 = rows.y.iter().sum();
    if rows.offset.iter().any(|offset| *offset != 0.0) {
        beta[0] = (total / rows.offset.iter().map(|offset| offset.exp()).sum::<f64>()).ln();
    }
    let mut last = f64::INFINITY;
    for _ in 0..60 {
        let (_, score, [h, k, l]) = at(rows, beta);
        let (score, l) = ([score[0], score[1] - ridge * beta[1]], l + ridge);
        let det = h * l - k * k;
        let step = [(l * score[0] - k * score[1]) / det, (h * score[1] - k * score[0]) / det];
        beta = [beta[0] + step[0], beta[1] + step[1]];
        last = step[0].abs() + step[1].abs();
        if last < 1e-12 {
            break;
        }
    }
    assert!(last < 1e-9, "the reference did not converge at the ridge {ridge:e}: {last:e}");
    let (value, _, [h, k, l]) = at(rows, beta);
    let logdet = (h * (l + ridge) - k * k).ln();
    (-value + 0.5 * (ridge * beta[1].powi(2) + logdet - ridge.ln()), beta)
}

#[test]
fn a_slope_is_not_removed_where_the_criterion_is_level_4572() {
    init_parallelism();
    let families: [(&str, Family); 2] = [
        ("poisson", |eta| [eta.exp(); 3]),
        ("binomial", |eta| {
            let mean = 1.0 / (1.0 + (-eta).exp());
            [-(-mean).ln_1p(), mean, mean * (1.0 - mean)]
        }),
    ];
    let (mut ran, mut wrong) = (0, Vec::new());
    for (name, family) in families {
        for seed in 0..30 {
            let mut rng = StdRng::seed_from_u64(4572 + seed);
            let x: Vec<f64> = (0..N).map(|_| rng.random::<f64>()).collect();
            let offset: Vec<f64> = match name {
                "poisson" => (0..N).map(|_| (1e3 + 4e3 * rng.random::<f64>()).ln()).collect(),
                _ => vec![0.0; N],
            };
            let y: Vec<f64> = x
                .iter()
                .zip(&offset)
                .map(|(x, offset)| match name {
                    "poisson" => {
                        let mean = (offset - 6.0 + (3.0 * x).sin()).exp();
                        Poisson::new(mean).expect("a mean").sample(&mut rng)
                    }
                    _ => f64::from(rng.random::<f64>() < 1.0 / (1.0 + (-1.5 * x).exp())),
                })
                .collect();
            let rows = Rows { x, y, offset, family };
            let headers = ["x", "y", "off"].map(String::from).to_vec();
            let records = (0..N)
                .map(|i| {
                    let row = [rows.x[i], rows.y[i], rows.offset[i]].map(|v| format!("{v:?}"));
                    csv::StringRecord::from(row.to_vec())
                })
                .collect();
            let data = encode_recordswith_inferred_schema(headers, records).expect("a table");
            let config = FitConfig {
                family: Some(name.to_string()),
                offset_column: (name == "poisson").then(|| "off".to_string()),
                ..FitConfig::default()
            };
            ran += 1;
            let fit = match fit_from_formula("y ~ x", &data, &config) {
                Ok(FitResult::Standard(fit)) => fit.fit,
                Ok(_) => panic!("{name}, seed {seed}: another kind of fit"),
                Err(error) => {
                    wrong.push(format!("{name}, seed {seed}: refused, {error}"));
                    continue;
                }
            };
            let beta = [fit.beta[0], fit.beta[1]];
            // At the optimum of the coefficients the score of the slope is the ridge times it.
            let found = at(&rows, beta).1[1] / beta[1];
            let best = (-40..=100)
                .map(|step| {
                    let ridge = (0.25 * f64::from(step)).exp();
                    let (value, beta) = criterion(&rows, ridge);
                    (value, ridge, beta[1])
                })
                .min_by(|one, other| one.0.total_cmp(&other.0))
                .expect("a grid");
            let excess = if found > 0.0 { criterion(&rows, found).0 - best.0 } else { f64::NAN };
            println!(
                "{name}, seed {seed}: slope {:.5} at the ridge {found:.3e}, best {:.5} at {:.3e}, \
                 criterion {excess:.4} above, lambdas {:.3e}",
                beta[1], best.2, best.1, fit.lambdas
            );
            // The library adds a small correction to this criterion. A criterion that is not a
            // number is a fault as well.
            if !(excess < 0.1) {
                wrong.push(format!("{name}, seed {seed}: {excess:.3} above the minimum"));
            }
        }
    }
    assert_eq!(ran, 60);
    assert!(wrong.is_empty(), "{} of {ran} fits:\n{}", wrong.len(), wrong.join("\n"));
}
