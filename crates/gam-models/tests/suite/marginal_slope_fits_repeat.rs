//! A marginal-slope fit gives the same coefficients, bit for bit, on one thread and
//! on eight.

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_linalg::utils::splitmix64;
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula};

fn unit(state: &mut u64) -> f64 {
    ((splitmix64(state) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn gauss(state: &mut u64) -> f64 {
    let (radius, angle) = (unit(state), unit(state));
    (-2.0 * radius.ln()).sqrt() * (std::f64::consts::TAU * angle).cos()
}

fn table(n: usize) -> EncodedDataset {
    let mut state = 0x5A7E_D0F1_7u64;
    let rows = (0..n)
        .map(|_| {
            let (x, z) = (unit(&mut state), gauss(&mut state));
            let index = 0.6 * (4.0 * x).sin() - 0.4 + 0.7 * z;
            let binary = f64::from(u8::from(index + gauss(&mut state) > 0.0));
            let event = 20.0 * (-unit(&mut state).ln() / (0.7 * x + 0.4 * z).exp()).powf(0.7);
            let censor = 5.0 + 60.0 * unit(&mut state);
            let row = [x, z, binary, event.min(censor), f64::from(u8::from(event <= censor))];
            StringRecord::from(row.map(|value| format!("{value:.17e}")).to_vec())
        })
        .collect();
    let headers = ["x", "z", "binary", "time", "event"].map(String::from).to_vec();
    encode_recordswith_inferred_schema(headers, rows).expect("the table encodes")
}

fn check(formula: &str, n: usize, config: FitConfig) {
    let data = table(n);
    let config = FitConfig {
        z_column: Some("z".to_string()),
        slope_formula: Some("1".to_string()),
        ..config
    };
    let fits = [1, 8, 8].map(|threads| {
        let fit = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .stack_size(64 << 20)
            .build()
            .expect("a pool")
            .install(|| fit_from_formula(formula, &data, &config))
            .unwrap_or_else(|error| panic!("{formula} on {threads} threads: {error}"));
        match fit {
            FitResult::BernoulliMarginalSlope(fit) => fit.fit.beta.to_vec(),
            FitResult::SurvivalMarginalSlope(fit) => fit.fit.beta.to_vec(),
            _ => panic!("{formula}: another family was fitted"),
        }
    });
    for other in &fits[1..] {
        assert_eq!(&fits[0], other, "{formula}, {n} rows: the fit depends on the threads");
    }
}

#[test]
fn a_bernoulli_marginal_slope_fit_does_not_depend_on_the_threads() {
    for n in [400, 3000] {
        let family = Some("bernoulli-marginal-slope".to_string());
        check("binary ~ s(x)", n, FitConfig { family, ..FitConfig::default() });
    }
}

#[test]
fn a_survival_marginal_slope_fit_does_not_depend_on_the_threads() {
    let config = FitConfig {
        time_num_internal_knots: 3,
        baseline_target: "weibull".to_string(),
        survival_likelihood: Some("marginal-slope".to_string()),
        ..FitConfig::default()
    };
    check("Surv(time, event) ~ 1", 500, config);
}
