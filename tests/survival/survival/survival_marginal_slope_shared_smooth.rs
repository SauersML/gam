//! One duchon smooth on both formulas of a survival marginal-slope model. The two
//! copies differ only by the slope's row scaling with the score; that shape once
//! stalled a fit of 195,780 rows for an hour (#979).

use csv::StringRecord;
use gam::matrix::LinearOperator;
use gam::{
    FitConfig, FitResult, encode_recordswith_inferred_schema, fit_from_formula, init_parallelism,
};

use crate::fixtures::Splitmix64;

fn dataset(rows: usize) -> gam::inference::data::EncodedDataset {
    let headers = ["entry_age", "exit_age", "event", "prs", "PC1", "PC2", "PC3", "sex"];
    let mut rng = Splitmix64::new(0xB10B_A11C_5EED_2026_u64);
    let records = (0..rows)
        .map(|_| {
            let pc = [(); 3].map(|()| rng.next_gauss() * 0.5);
            let prs = rng.next_gauss();
            let sex = if rng.next_unit() < 0.5 { 1.0 } else { 0.0 };
            let entry = 40.0 + 5.0 * rng.next_unit();
            let exit = entry + 0.5 + 8.0 * rng.next_unit();
            let risk = 0.3 * prs + 0.4 * pc[0] - 0.3 * pc[1] + 0.2 * pc[2] + 0.15 * sex;
            let event = if risk + 0.2 * rng.next_gauss() > 0.0 { 1.0 } else { 0.0 };
            StringRecord::from(
                [entry, exit, event, prs, pc[0], pc[1], pc[2], sex]
                    .map(|value| value.to_string())
                    .to_vec(),
            )
        })
        .collect();
    encode_recordswith_inferred_schema(headers.map(str::to_string).to_vec(), records)
        .expect("encode data set")
}

/// Fit the shape and return the inner cycles it took. A returned fit is a converged
/// one, so what is left to check is that it is finite and at raw design width.
fn fit(rows: usize, centers: usize, extra: &str, slope_extra: &str) -> usize {
    init_parallelism();
    let duchon = format!("duchon(PC1, PC2, PC3, centers={centers}, order=1)");
    let gpu_policy = if cfg!(target_os = "macos") {
        gam::gpu::GpuPolicy::Off
    } else {
        gam::gpu::GpuPolicy::Auto
    };
    let config = FitConfig {
        survival_likelihood: Some("marginal-slope".to_string()),
        z_column: Some("prs".to_string()),
        slope_formula: Some(format!("{duchon}{slope_extra}")),
        baseline_target: "linear".to_string(),
        gpu_policy,
        ..FitConfig::default()
    };
    let formula = format!("Surv(entry_age, exit_age, event) ~ {duchon}{extra}");
    let outcome = fit_from_formula(&formula, &dataset(rows), &config).expect("fit");
    let FitResult::SurvivalMarginalSlope(result) = outcome else {
        panic!("not a survival marginal-slope fit");
    };
    for design in [&result.marginal_design.design, &result.slope_design.design] {
        let block = result
            .fit
            .blocks
            .iter()
            .find(|block| block.beta.len() == design.ncols())
            .expect("a block at the width of its design");
        assert!(design.apply(&block.beta).iter().all(|eta| eta.is_finite()));
    }
    for block in &result.fit.blocks {
        assert!(block.beta.iter().all(|coefficient| coefficient.is_finite()));
    }
    result.fit.inner_cycles
}

#[test]
fn shared_smooth_with_an_intercept_fits() {
    fit(300, 6, " + 1", "");
}

/// The stalled fit took 1000 to 1200 inner cycles; a healthy one takes a handful.
#[test]
fn shared_smooth_with_link_wiggles_needs_few_inner_cycles_979() {
    let cycles = fit(400, 6, " + sex + linkwiggle()", " + linkwiggle()");
    assert!(cycles <= 120, "{cycles} inner cycles");
}

/// The widths of the stalled fit, at a size where the data cannot hide an alias.
#[test]
fn shared_smooth_with_link_wiggles_fits_at_full_width() {
    fit(5_000, 10, " + sex + linkwiggle()", " + linkwiggle()");
}
