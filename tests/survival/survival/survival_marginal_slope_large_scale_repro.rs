//! Large-scale repro for the V+M-exact cutover (team `smgs-vm-exact`).
//!
//! Original failure: at n = 195_780 a survival marginal-slope fit using
//! the formulas
//!     Surv(entry_age, exit_age, event) ~ duchon(PC1, PC2, PC3, centers=10, order=1)
//!                                        + sex + linkwiggle()
//!     slope: duchon(PC1, PC2, PC3, centers=10, order=1) + linkwiggle()
//! stalled in "pilot ignored-error" after ~56 minutes. Under V-only the
//! canonicalize gate failed closed because the duplicated duchon term
//! across the marginal and slope formulas produced a multi-dimensional
//! null-space among shared-constant columns. Under V+M the joint design
//! reduces correctly and the fit completes.
//!
//! This test rebuilds the same *structural* shape (duplicated duchon +
//! linkwiggle on both formulas) at n = 400 and centers = 4 to keep RAM
//! safe, and asserts:
//!   * the fit converges (a minted fit is the sealed convergence proof, SPEC 20),
//!   * the V+M log line `[smgs phase-4b compiled-map] applying CompiledMap T: ...`
//!     fires, and every column it drops comes from the slope block,
//!   * fitted β block widths still match RAW design widths (T-lift ran),
//!   * every β coefficient is finite,
//!   * predictions on training rows are finite.

use csv::StringRecord;
use gam::matrix::LinearOperator;
use gam::{
    FitConfig, FitResult, encode_recordswith_inferred_schema, fit_from_formula, init_parallelism,
};

use crate::survival::fixtures::Splitmix64;
use gam::test_support::capture_logs;
use log::LevelFilter;
use std::time::Instant;

const COMPILED_MAP: &str = "[smgs phase-4b compiled-map] applying CompiledMap T:";

const N: usize = 400;
// Duchon order=1 in 3D has a 4-dimensional polynomial null space
// (constant + 3 linear coords), so `centers` must exceed 4 for the
// smooth's reproducing-kernel block to add any new directions on top
// of the parametric nullspace. Picking 6 keeps p_total small for a
// fast test while still letting V+M residualization see a real drop.
const CENTERS: usize = 6;

fn build_dataset() -> gam::inference::data::EncodedDataset {
    let headers = vec![
        "entry_age".to_string(),
        "exit_age".to_string(),
        "event".to_string(),
        "prs".to_string(),
        "PC1".to_string(),
        "PC2".to_string(),
        "PC3".to_string(),
        "sex".to_string(),
    ];

    let mut rng = Splitmix64::new(0xB10B_A11C_5EED_2026_u64);
    let mut rows: Vec<StringRecord> = Vec::with_capacity(N);

    for _ in 0..N {
        let pc1 = rng.next_gauss() * 0.5;
        let pc2 = rng.next_gauss() * 0.5;
        let pc3 = rng.next_gauss() * 0.5;
        let prs = rng.next_gauss();
        let sex = if rng.next_unit() < 0.5 { 1.0 } else { 0.0 };
        let entry = 40.0 + 5.0 * rng.next_unit();
        let followup = 0.5 + 8.0 * rng.next_unit();
        let exit = entry + followup;
        let score =
            0.3 * prs + 0.4 * pc1 - 0.3 * pc2 + 0.2 * pc3 + 0.15 * sex + 0.2 * rng.next_gauss();
        let event = if score > 0.0 { 1 } else { 0 };
        rows.push(StringRecord::from(vec![
            entry.to_string(),
            exit.to_string(),
            event.to_string(),
            prs.to_string(),
            pc1.to_string(),
            pc2.to_string(),
            pc3.to_string(),
            sex.to_string(),
        ]));
    }

    encode_recordswith_inferred_schema(headers, rows)
        .expect("encode synthetic large-scale survival marginal-slope dataset")
}

#[test]
fn survival_marginal_slope_large_scale_repro_vm_exact_engages_and_converges() {
    let capture = capture_logs(LevelFilter::Debug, |line| {
        line.contains(COMPILED_MAP)
            || line.contains("canonical-gauge pipeline will attribute")
            || line.contains("block 2 fully aliased")
    });
    init_parallelism();
    #[cfg(target_os = "macos")]
    gam::gpu::configure_global_policy(gam::gpu::GpuPolicy::Off);

    let data = build_dataset();

    // The duplicated duchon term across mean and slope formulas, plus
    // a parametric `sex` term and a `linkwiggle()` deviation block,
    // recreates the original large-scale failure shape that overwhelmed the
    // V-only canonicalize path. centers=CENTERS keeps p_total small.
    let duchon = format!("duchon(PC1, PC2, PC3, centers={}, order=1)", CENTERS);
    let formula = format!(
        "Surv(entry_age, exit_age, event) ~ {} + sex + linkwiggle()",
        duchon
    );
    let slope = format!("{} + linkwiggle()", duchon);

    let config = FitConfig {
        survival_likelihood: Some("marginal-slope".to_string()),
        z_column: Some("prs".to_string()),
        slope_formula: Some(slope),
        baseline_target: "linear".to_string(),
        gpu_policy: if cfg!(target_os = "macos") {
            gam::gpu::GpuPolicy::Off
        } else {
            gam::gpu::GpuPolicy::Auto
        },
        ..FitConfig::default()
    };

    // gam#979 regression guard: the survival `marginal-slope` path used to
    // HANG (rc=124) — the inner coupled joint-Newton ground to ~1000-1200
    // cycles and the generic pairwise `p(p+1)/2` Jeffreys completion turned
    // every near-converged polishing cycle into tens of seconds of full-data
    // row work. After the Moré–Sorensen trust-region step + the
    // contracted-hook gate on the completion (the generic pairwise fallback
    // no longer fires at production scale), this structural shape converges
    // in a handful of cycles.
    //
    // The guard below is the CYCLE COUNT, not the wall clock. This used to
    // assert `fit_elapsed < 120s`, which measures the CI runner rather than
    // the solver: a loaded shared runner fails it with the grind fixed, and a
    // fast runner passes it with the grind half back. The cycle count is the
    // quantity #979 actually reports (~1000-1200 cycles while hung vs a
    // handful once converged), it is invariant to machine speed and load, and
    // the budget sits an order of magnitude from both ends of that gap.
    // Elapsed time is still printed, as a profiling diagnostic only.
    let fit_start = Instant::now();
    let outcome = fit_from_formula(&formula, &data, &config)
        .expect("large-scale survival marginal-slope fit should succeed under V+M");
    let fit_elapsed = fit_start.elapsed();

    let result = match outcome {
        FitResult::SurvivalMarginalSlope(r) => r,
        other => panic!(
            "expected FitResult::SurvivalMarginalSlope, got {:?}",
            std::mem::discriminant(&other)
        ),
    };

    // Fit existence is the sealed convergence proof (SPEC 20).

    // gam#979 grind guard, machine-independent: a hard ceiling on inner
    // coupled joint-Newton cycles. The hang burned ~1000-1200 of them; the
    // converged fit takes a handful.
    const SURVIVAL_MARGSLOPE_CYCLE_BUDGET: usize = 120;
    eprintln!(
        "[SMGS-979-WORK] n={N} centers={CENTERS} inner_cycles={} outer_iterations={} \
         outer_cost_evals={} elapsed_s={:.3}",
        result.fit.inner_cycles,
        result.fit.outer_iterations,
        result.fit.outer_cost_evals,
        fit_elapsed.as_secs_f64(),
    );
    assert!(
        result.fit.inner_cycles <= SURVIVAL_MARGSLOPE_CYCLE_BUDGET,
        "survival marginal-slope fit burned {} inner joint-Newton cycles, over the \
         {SURVIVAL_MARGSLOPE_CYCLE_BUDGET}-cycle budget (gam#979 hang/grind \
         regression): the structural duplicated-duchon + linkwiggle shape at \
         n={N}, centers={CENTERS} must converge in a handful of cycles rather than \
         by exhausting the inner budget",
        result.fit.inner_cycles,
    );

    // The shared duchon aliases the marginal and slope blocks. The closed-form
    // compiled map must resolve it, and it must take the columns from the slope
    // block: gauge priority is time (200) > marginal (150) > slope (120).
    let (compiled_map_lines, unresolved): (Vec<String>, Vec<String>) = capture
        .lines()
        .into_iter()
        .partition(|line| line.contains(COMPILED_MAP));
    assert!(
        !compiled_map_lines.is_empty(),
        "the closed-form compiled map did not run on the duplicated-duchon shape"
    );
    for line in &compiled_map_lines {
        assert_eq!(dropped(line, "time"), Some(0), "time lost columns: {line}");
        assert_eq!(
            dropped(line, "marginal"),
            Some(0),
            "marginal lost columns: {line}"
        );
    }
    assert!(
        compiled_map_lines
            .iter()
            .any(|line| dropped(line, "slope").is_some_and(|count| count > 0)),
        "no compiled map dropped a slope column: {compiled_map_lines:?}"
    );
    // Both messages say that the alias reached the later diagnostics unresolved.
    assert!(unresolved.is_empty(), "{unresolved:?}");

    // After lift, β block widths must match RAW design widths.
    let raw_marginal_width = result.marginal_design.design.ncols();
    let raw_slope_width = result.slope_design.design.ncols();
    let block_widths: Vec<usize> = result.fit.blocks.iter().map(|b| b.beta.len()).collect();

    assert!(
        block_widths.contains(&raw_marginal_width),
        "no fitted block matches raw marginal design width {}: widths={:?}",
        raw_marginal_width,
        block_widths
    );
    assert!(
        block_widths.contains(&raw_slope_width),
        "no fitted block matches raw slope design width {}: widths={:?}",
        raw_slope_width,
        block_widths
    );

    for (idx, block) in result.fit.blocks.iter().enumerate() {
        for (j, &coef) in block.beta.iter().enumerate() {
            assert!(
                coef.is_finite(),
                "β block {idx} coef {j} non-finite: {coef}"
            );
        }
    }

    // Lightweight predict probe on training rows: η_marginal = X_marg β_marg.
    let marginal_beta_block = result
        .fit
        .blocks
        .iter()
        .find(|b| b.beta.len() == raw_marginal_width)
        .expect("locate marginal β block");
    let pred_marginal = result
        .marginal_design
        .design
        .apply(&marginal_beta_block.beta);
    for (i, &v) in pred_marginal.iter().enumerate() {
        assert!(v.is_finite(), "marginal η[{i}] non-finite: {v}");
    }
}

/// The count of `field` in a log line's `(drops time=T, marginal=M, slope=G)`
/// clause, or `None` when the line has no such clause.
fn dropped(line: &str, field: &str) -> Option<usize> {
    // Only search inside the drops parenthesis to avoid false matches on the
    // "time X→Y" section of the same line.
    let drops_start = line.find("(drops ")?;
    let drops_section = &line[drops_start..];
    let needle = format!("{field}=");
    let after_eq = drops_section.find(needle.as_str())? + needle.len();
    let rest = &drops_section[after_eq..];
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse::<usize>().ok()
}
