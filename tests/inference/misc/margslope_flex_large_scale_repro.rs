//! Repeatability and termination of a FLEX Bernoulli marginal-slope fit of the
//! large-scale shape: score-warp and link-deviation blocks, a joint 16D Duchon
//! smooth and a smooth age term. `bench/cargo_benches/margslope_flex_large_scale_hv.rs`
//! times the same shape at full size.

#[path = "../../test_support/misc/margslope_flex_equivalence.rs"]
mod margslope_flex_equivalence;

use gam::families::custom_family::BlockwiseFitOptions;
use gam_problem::outer_subsample::OuterScoreSubsample;
use margslope_flex_equivalence::{
    build_large_scale_shape_problem, cycle_capped_options, fit_problem,
};
use std::sync::Arc;

const FULL_OUTER_SMOKE_INNER_CYCLES: usize = 20;

/// Two fresh fits of one problem under a one-cycle cap end the same way: with the
/// same coefficients, or with the same refusal, which prints the terminal state of
/// the inner solve (gam#4590).
#[test]
fn margslope_flex_beta_equivalence_smoke() {
    gam::init_parallelism();
    let fit = || fit_problem(build_large_scale_shape_problem(2_000), cycle_capped_options(1));
    match (fit(), fit()) {
        (Ok((left, timing)), Ok((right, _))) => {
            assert!(timing.inner_cycles >= 1, "no joint-Newton cycle ran");
            let (left, right) = (left.fit.beta, right.fit.beta);
            assert_eq!(left.len(), right.len());
            for (j, (a, b)) in left.iter().zip(&right).enumerate() {
                let scale = a.abs().max(b.abs()).max(1.0);
                assert!((a - b).abs() <= 1e-10 * scale, "coefficient {j}: {a:e} against {b:e}");
            }
        }
        (Err(left), Err(right)) => {
            let capped = "custom-family inner solve did not converge after 1 cycle(s)";
            assert!(left.contains(capped), "refused for another reason: {left}");
            assert_eq!(left, right, "two fits of one problem refused differently");
        }
        (left, right) => panic!("only one fit converged: {:?} {:?}", left.err(), right.err()),
    }
}

/// gam#683 regression: multiple real REML outer iterations under
/// `linkwiggle()` must return. This allows several outer iterations so
/// the degree-15/21 BMS row-cell-moment derivative path fires repeatedly —
/// the exact regime #683 reported as
/// hanging (the outer LAML Hessian re-walked every cubic partition cell per
/// `(ρ-axis i, ρ-axis j)` pair, O(D²·n·cells·r²) per outer step). The
/// axis-projected per-row tensor cache collapses that to one O(n·cells·r²)
/// build reused across all pairs. `inner_max_cycles` uses a small fixed cap and
/// the outer derivative passes use a fixed row mask, so the debug regression
/// covers the hang surface without spending the full production convergence
/// tail or making CI pay every row.
#[test]
fn flex_full_outer_completes_under_budget_683() {
    gam::init_parallelism();
    let n = 96usize;
    let problem = build_large_scale_shape_problem(n);
    let outer_mask = (0..16usize).collect::<Vec<_>>();
    let options = BlockwiseFitOptions {
        inner_max_cycles: FULL_OUTER_SMOKE_INNER_CYCLES,
        outer_max_iter: 3,
        compute_covariance: false,
        outer_score_subsample: Some(Arc::new(OuterScoreSubsample::from_uniform_inclusion_mask(
            outer_mask, n, 683,
        ))),
        auto_outer_subsample: false,
        ..BlockwiseFitOptions::default()
    };
    match fit_problem(problem, options) {
        Ok((out, timing)) => {
            eprintln!(
                "elapsed={:?} outer_iterations={} inner_cycles={} converged={}",
                timing.elapsed,
                timing.outer_iterations,
                timing.inner_cycles,
                timing.outer_converged,
            );
            assert!(
                out.fit.beta.iter().all(|v| v.is_finite()),
                "non-finite beta from full-outer FLEX fit"
            );
            assert!(
                timing.inner_cycles >= 1,
                "fit did not enter the joint-Newton inner loop"
            );
        }
        Err(err) => {
            assert!(
                err.contains("outer smoothing optimization did not converge")
                    && !err.contains("exhausted the joint Newton budget")
                    && !err.contains("no candidate seeds passed outer startup validation"),
                "unexpected full-outer FLEX error: {err}"
            );
        }
    }
}
