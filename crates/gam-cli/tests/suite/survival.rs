//! Location-scale survival models through the program: they fit, are saved, and predict.

use crate::support::{Scratch, normal_draws};
use gam::estimate::BlockRole;
use gam::inference::model::FittedModel;
use gam::types::InverseLink;
use gam_math::probability::normal_cdf;
use serde_json::json;

/// The coefficients of the fitted link warp.
fn warp(model: &FittedModel) -> usize {
    let fit = model.fit_result.as_ref().expect("a fit");
    fit.block_by_role(BlockRole::LinkWiggle).map_or(0, |block| block.beta.len())
}

/// With a constant scale the time enters as the offset `−log t` (#892), and the link warp is composed
/// on top of it. The search needs a smoothing parameter for each penalty of the warp, and the saved
/// model has to predict (#3006). The times are log-normal, so the survival is known.
#[test]
fn a_fit_with_a_link_warp_predicts_the_survival_3006() {
    let mut normal = normal_draws(3006);
    let mut rows = String::from("entry,exit,event,x\n");
    for _ in 0..400 {
        let x = 2.0 * normal_cdf(normal()) - 1.0;
        let failure = (1.0 + 0.5 * x + 0.6 * normal()).exp();
        let censoring = (1.6 + 0.8 * normal()).exp();
        let event = u8::from(failure <= censoring);
        rows.push_str(&format!("0,{},{event},{x}\n", failure.min(censoring)));
    }
    let times = [0.5_f64, 1.0, 2.0, 4.0, 8.0, 16.0];
    let grid: String = times.iter().map(|time| format!("0,{time},0,0.25\n")).collect();
    for location in ["x", "s(x, k=6)"] {
        let scratch = Scratch::new();
        scratch.write("train.csv", &rows);
        scratch.write("grid.csv", &format!("entry,exit,event,x\n{grid}"));
        let formula =
            format!("Surv(entry, exit, event) ~ {location} + linkwiggle(internal_knots=4)");
        let model = scratch.fit_request(&formula, json!({"survival_likelihood": "location-scale"}));
        assert!(warp(&model) > 0, "{location}: the model has no warp");

        scratch.gam(&["predict", "model.gam", "grid.csv", "--out", "predicted.csv"]);
        let survival = scratch.column("predicted.csv", "survival_prob");
        assert!(survival.iter().all(|&at| 0.0 < at && at < 1.0), "{location}: {survival:?}");
        assert!(survival.is_sorted_by(|early, late| early > late), "{location}: {survival:?}");
        for (time, found) in times.iter().zip(&survival) {
            let truth = normal_cdf((1.0 + 0.5 * 0.25 - time.ln()) / 0.6);
            assert!((found - truth).abs() < 0.1, "{location}, t={time}: {found}, not {truth}");
        }
    }
}

/// Log-logistic times under a Gaussian link: only the warp of the link can take up the difference, so
/// the fit has to converge with one (#2695).
#[test]
fn a_wrong_link_is_bent_2695() {
    let scratch = Scratch::new();
    let rows: String = (0..240)
        .map(|i| {
            let u = (f64::from(i) + 0.5) / 240.0;
            let x = 2.0 * u - 1.0;
            let time = (u / (1.0 - u)).powf(1.0 / 1.6) * (0.4 * x).exp() * 10.0 + 1.0;
            format!("0,{time:.6},{},{x:.6}\n", u8::from(i % 5 != 0))
        })
        .collect();
    scratch.write("train.csv", &format!("entry,exit,event,x\n{rows}"));
    let model = scratch.fit_request(
        "Surv(entry, exit, event) ~ 1 + x + linkwiggle(degree=2, internal_knots=3)",
        json!({
            "survival_likelihood": "location-scale",
            "time_degree": 3,
            "time_num_internal_knots": 6,
        }),
    );
    assert!(warp(&model) > 0, "the model has no warp");
}

/// The shape of a beta-logistic link is found together with the smoothing parameters (#2904). The search
/// starts at the logistic law. The times are Weibull, whose log has a skewed law, so the shape has to
/// move, and the covariate is independent of the quantile.
#[test]
fn the_shape_of_a_survival_link_is_fitted_2904() {
    let scratch = Scratch::new();
    let golden = 0.5 * (5.0_f64.sqrt() - 1.0);
    let rows: String = (0..240)
        .map(|i| {
            let u = (f64::from(i) + 0.5) / 240.0;
            let x = 2.0 * (f64::from(i) * golden).fract() - 1.0;
            let time = (1.5 + 0.4 * x + 0.6 * (-(1.0 - u).ln()).ln()).exp();
            format!("0,{time:.6},{},{x:.6}\n", u8::from(i % 5 != 0))
        })
        .collect();
    scratch.write("train.csv", &format!("entry,exit,event,x\n{rows}"));
    let model = scratch.fit_request(
        "Surv(entry, exit, event) ~ 1 + x",
        json!({
            "survival_likelihood": "location-scale",
            "link": "beta-logistic",
            "time_degree": 3,
            "time_num_internal_knots": 6,
        }),
    );
    let Some(InverseLink::BetaLogistic(shape)) = &model.link else {
        panic!("the model has another link: {:?}", model.link);
    };
    let (epsilon, log_delta) = (shape.epsilon(), shape.log_delta());
    assert!(epsilon.is_finite() && log_delta.is_finite(), "{epsilon} and {log_delta}");
    assert!((epsilon, log_delta) != (0.0, 0.0), "the shape did not move");
}

/// Ages with a late entry, a scale that depends on six principal components, and predictions for lives
/// that begin at the lower end of an age band (#3037, #3038).
#[test]
fn a_scale_that_depends_on_the_ancestry_is_fitted_and_predicts_3037() {
    const COLUMNS: &str =
        "entry_age,exit_age,event,sex,PC1,PC2,PC3,PC4,PC5,PC6,admin_years,lookback_years,z\n";
    let mut normal = normal_draws(3037);
    let mut rows = String::from(COLUMNS);
    for _ in 0..3828 {
        let sex = u8::from(normal() < 0.0);
        let components: [f64; 6] = std::array::from_fn(|k| normal() / (1.0 + k as f64));
        let mut uniform = || normal_cdf(normal());
        let (admin_years, lookback_years) = (1.0 + 11.0 * uniform(), 10.0 * uniform());
        let (entry, exponential) = (18.0 + 57.0 * uniform(), -uniform().ln());
        let z = normal();
        let rate = (-8.4 + 0.45 * z + 0.2 * f64::from(sex) + 0.8 * components[0]
            - 0.5 * components[1]
            + 0.03 * lookback_years)
            .exp();
        // The hazard is Gompertz in age.
        let slope = 0.08_f64;
        let failure = ((slope * entry).exp() + slope * exponential / rate).ln() / slope;
        let end = entry + admin_years;
        let (exit, event) = (failure.min(end), u8::from(failure <= end));
        let components = components.map(|value| value.to_string()).join(",");
        rows.push_str(&format!(
            "{entry},{exit},{event},{sex},{components},{admin_years},{lookback_years},{z}\n"
        ));
    }
    let mut bands = String::from(COLUMNS);
    for lower in [18.0, 28.0, 38.0, 48.0, 58.0, 68.0] {
        for (entry, sex, z) in [(lower, 0, -1.5), (lower + 3.0, 1, 0.0), (lower + 6.0, 0, 1.5)] {
            let exit = entry + 3.0;
            bands.push_str(&format!(
                "{entry},{exit},0,{sex},0.3,-0.2,0.1,0.05,-0.05,0.02,5,4,{z}\n"
            ));
        }
    }
    let scratch = Scratch::new();
    scratch.write("train.csv", &rows);
    scratch.write("bands.csv", &bands);
    scratch.fit_request(
        "Surv(entry_age, exit_age, event) ~ sex + duchon(PC1, PC2, PC3, PC4, PC5, PC6, centers=24) \
         + admin_years + lookback_years + z",
        json!({
            "survival_likelihood": "location-scale",
            "noise_formula": "PC1 + PC2 + PC3 + PC4 + PC5 + PC6",
        }),
    );
    scratch.gam(&["predict", "model.gam", "bands.csv", "--out", "predicted.csv"]);
    let survival = scratch.column("predicted.csv", "survival_prob");
    assert_eq!(survival.len(), 18);
    assert!(survival.iter().all(|at| (0.0..=1.0).contains(at)), "{survival:?}");
}
