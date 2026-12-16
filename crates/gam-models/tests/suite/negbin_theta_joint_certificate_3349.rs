//! An estimated-theta negative-binomial GAM is certified in the smoothing
//! parameters and `ln theta` together (gam#3349), also where a smoothing
//! coordinate is flat or shrunk out.

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_models::fit_orchestration::FitConfig;
use gam_models::inference::model_payload_builders::fit_formula_to_payload;
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Gamma, Normal, Poisson, Uniform};

const ROWS: usize = 400;

/// `y ~ Poisson(exp(1 + sin(2 pi x) + 0.3 z))`, `x ~ U(0, 1)`, `z ~ N(0, 1)`:
/// counts overdispersed by a lognormal frailty.
fn count_fixture(seed: u64) -> EncodedDataset {
    let mut rng = StdRng::seed_from_u64(seed);
    let normal = Normal::new(0.0, 1.0).expect("unit normal");
    let unit = Uniform::new(0.0, 1.0).expect("unit interval");
    let headers = ["y", "x"].iter().map(|name| name.to_string()).collect();
    let records = (0..ROWS)
        .map(|_| {
            let x: f64 = unit.sample(&mut rng);
            let z: f64 = normal.sample(&mut rng);
            let mean = (1.0 + (2.0 * std::f64::consts::PI * x).sin() + 0.3 * z).exp();
            let y: f64 = Poisson::new(mean).expect("positive mean").sample(&mut rng);
            StringRecord::from(vec![format!("{y}"), format!("{x:.17e}")])
        })
        .collect();
    encode_recordswith_inferred_schema(headers, records).expect("encode the fixture")
}

/// Five seeds an absolute bound on the theta score refused, and one it accepted.
const SEEDS: [u64; 6] = [
    0x3002_5001,
    0x3002_5002,
    0x3002_5003,
    0x5001,
    0x3002,
    0x57A2_7F20,
];

#[test]
fn estimated_theta_negative_binomial_certifies_its_accurate_joint_point() {
    let config = FitConfig {
        family: Some("negative-binomial".to_string()),
        ..FitConfig::default()
    };
    for seed in SEEDS {
        let data = count_fixture(seed);
        let payload = fit_formula_to_payload("y ~ s(x)".to_string(), &data, &config)
            .unwrap_or_else(|error| {
                panic!("seed {seed:#x}: the estimated-theta fit must certify: {error}")
            });
        let fit = payload.fit_result.as_ref().expect("the payload carries its fit");
        assert!(
            fit.reml_score().is_some_and(f64::is_finite),
            "seed {seed:#x}: the certified fit has a finite criterion"
        );
    }
}

/// `te(x, z)` on 300 rows at `theta = 3`: about two in three such draws have a
/// smoothing direction the counts hardly inform, and were refused while theta and
/// the smoothing parameters were estimated in turns.
#[test]
fn estimated_theta_tensor_smooths_are_certified() {
    let config = FitConfig {
        family: Some("negative-binomial".to_string()),
        ..FitConfig::default()
    };
    for seed in 1..=8_u64 {
        let mut rng = StdRng::seed_from_u64(seed);
        let unit = Uniform::new(0.0, 1.0).expect("unit interval");
        let records = (0..300)
            .map(|_| {
                let (x, z): (f64, f64) = (unit.sample(&mut rng), unit.sample(&mut rng));
                let mean = (1.0 + (2.0 * std::f64::consts::PI * x).sin() * z).exp();
                let rate: f64 = Gamma::new(3.0, mean / 3.0).expect("valid mixture").sample(&mut rng);
                let y: f64 = Poisson::new(rate).expect("positive rate").sample(&mut rng);
                StringRecord::from(vec![format!("{y}"), format!("{x:.17e}"), format!("{z:.17e}")])
            })
            .collect();
        let headers = ["y", "x", "z"].map(String::from).to_vec();
        let data = encode_recordswith_inferred_schema(headers, records).expect("encode the draw");
        let payload = fit_formula_to_payload("y ~ te(x, z, k=7)".to_string(), &data, &config)
            .unwrap_or_else(|error| panic!("seed {seed}: the fit must certify: {error}"));
        let theta = payload
            .fit_result
            .as_ref()
            .and_then(|fit| fit.likelihood_scale.negbin_theta())
            .expect("the payload carries the fitted theta");
        assert!((1.0..30.0).contains(&theta), "seed {seed}: theta_hat = {theta}");
    }
}
