//! A smooth for each group beside a level for each group. The smooths once contained the levels
//! too, so the penalty took most of the difference between the groups (#900).

use csv::StringRecord;
use gam::families::survival::construction::evaluate_survival_baseline;
use gam::smooth::build_term_collection_design;
use gam::test_support::reference::rmse;
use gam::{FitConfig, FitResult, encode_recordswith_inferred_schema, fit_from_formula};
use ndarray::{Array2, s};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Exp, Normal, Weibull};

/// Weibull times of the shape 1.1 with these scales, times `exp(slope · x)`.
const GROUPS: [(&str, f64, f64, f64); 2] = [("A", 0.8, 0.35, 0.25), ("B", 1.5, -0.25, 0.20)];

#[test]
fn each_group_keeps_its_level_900() {
    let mut rng = StdRng::seed_from_u64(20260609);
    let normal = Normal::new(0.0, 1.0).expect("a normal law");
    let mut rows = Vec::new();
    for (name, scale, slope, censoring) in GROUPS {
        let times = Weibull::new(scale, 1.1).expect("a Weibull law");
        let ends = Exp::new(censoring).expect("an exponential law");
        for _ in 0..100 {
            let x: f64 = normal.sample(&mut rng);
            let time = times.sample(&mut rng) * (slope * x).exp();
            let end = ends.sample(&mut rng) + 1e-3;
            let event = if time <= end { "1" } else { "0" };
            let time = time.min(end).to_string();
            rows.push(StringRecord::from(vec![&time, event, &x.to_string(), name]));
        }
    }
    let names = ["time", "event", "x", "group"].map(str::to_string).to_vec();
    let data = encode_recordswith_inferred_schema(names, rows).expect("the data");
    let weibull = FitConfig {
        survival_likelihood: Some("weibull".to_string()),
        ..FitConfig::default()
    };
    let formula = "Surv(time, event) ~ x + s(x, by=group) + survmodel(spec=\"net\")";
    let fit = match fit_from_formula(formula, &data, &weibull) {
        Ok(FitResult::SurvivalTransformation(fit)) => fit,
        Ok(_) => panic!("another kind of fit"),
        Err(error) => panic!("no fit: {error}"),
    };

    let at = [-1.0, 0.0, 1.0];
    let probes = Array2::from_shape_fn((6, 4), |(i, column)| match column {
        2 => at[i % 3],
        3 => (i / 3) as f64,
        _ => 0.0,
    });
    let design = build_term_collection_design(probes.view(), &fit.resolvedspec);
    let covariates = fit.fit.beta.slice(s![fit.time_base_ncols..]);
    let eta = design.expect("the design").design.to_dense().dot(&covariates);
    let times: Vec<f64> = (1..=10).map(|k| 0.25 * f64::from(k)).collect();
    let (mut found, mut truth) = (Vec::new(), Vec::new());
    for (i, eta) in eta.iter().enumerate() {
        let (_, scale, slope, _) = GROUPS[i / 3];
        for &time in &times {
            let (log_hazard, _) =
                evaluate_survival_baseline(time, &fit.baseline_cfg).expect("the baseline");
            found.push((-(log_hazard + eta).exp()).exp());
            truth.push((-(time * (-slope * at[i % 3]).exp() / scale).powf(1.1)).exp());
        }
    }
    let error = rmse(&found, &truth);
    assert!(error <= 0.15, "the error of the survival is {error}; it was 0.69");
    // At x = 0 the second group lives longer.
    let gaps = |survival: &[f64]| -> Vec<f64> {
        survival[40..50].iter().zip(&survival[10..20]).map(|(b, a)| b - a).collect()
    };
    let (found, truth) = (gaps(&found), gaps(&truth));
    assert!(found.iter().all(|gap| *gap > 0.0), "{found:?}");
    let [found, truth] = [found, truth].map(|gaps| gaps.iter().sum::<f64>());
    assert!(found >= 0.5 * truth, "the groups differ by {found}, not {truth}");
}
