//! gam#3290: an empirical-law FLEX row's derivatives are summed over its nodes
//! in span-local powers (`flex_row`) instead of carrying the row program's dense
//! `r`-wide jets. The dense jets stay here as the oracle: at two link widths and
//! two slopes, on a row with both deviation blocks active, the production
//! contractions match the dense row program contracted along the same directions
//! from the same intercept root.
//!
//! Ban-scanner-safe: a bare `#[cfg(test)] mod factored_link_block_3290_tests;`
//! in `bms/mod.rs` with the allowed `*_tests` name.

use super::family::*;
use super::flex_row::FOURTH_DEGREE;
use super::flex_row_program::BmsFlexRowProgram;
use super::hessian_paths::*;
use super::*;
use gam_linalg::matrix::{DenseDesignMatrix, DesignMatrix};
use gam_math::jet_scalar::{DynamicJetBatchWorkspace, DynamicOneSeedBatch, DynamicTwoSeedBatch};
use gam_math::roundoff::accumulation_growth;
use gam_problem::{InverseLink, ParameterBlockState, StandardLink};
use ndarray::{Array1, Array2};
use std::sync::Arc;

/// Rounded operations in one node term of the widest contraction, the fourth,
/// written out over the primaries: fifteen cubic coefficient
/// polynomials and the cell's cubic `η` evaluated by Horner's rule (six each),
/// the two Hermite weights `η² − 1` and `3η − η³` (five), the fourteen products
/// and sums of the Faà di Bruno combination (seven `3+1`/`2+2` products and
/// their sum, six `2+1+1` triple products and their sum, the quadruple
/// product), and the weighted accumulation (two). A contraction over `G` nodes
/// is then a sum of `G` such terms.
pub(super) const EMPIRICAL_NODE_TERM_OPERATIONS: usize = 16 * 6 + 5 + (7 * 2 + 6 * 3 + 4) + 2;

/// The dense oracle for a third contraction: the canonical row program in the
/// runtime-width one-seed jets, `lanes` directions per pass.
pub(super) fn dense_third_contracted(
    plan: &BmsFlexRowProgram,
    point: &[f64],
    directions: &[Array1<f64>],
    r: usize,
    lanes: usize,
) -> Result<Vec<Array2<f64>>, String> {
    let mut workspace = DynamicJetBatchWorkspace::new(lanes);
    let mut contracted = Vec::with_capacity(directions.len());
    for chunk in directions.chunks(lanes) {
        workspace.reset(chunk.len());
        let vars = workspace.alloc_slice_fill_with(r, |axis| {
            DynamicOneSeedBatch::seed_directions(point[axis], axis, r, &workspace, |lane| {
                chunk[lane][axis]
            })
        });
        let jet = plan.evaluate(vars, 3, &workspace)?;
        for lane in 0..chunk.len() {
            contracted.push(
                Array2::from_shape_vec((r, r), jet.contracted_third(lane).to_vec())
                    .map_err(|error| format!("dense third-contraction shape: {error}"))?,
            );
        }
    }
    Ok(contracted)
}

/// The dense oracle for ordered fourth contractions `T4[u, v, ·, ·]`: the
/// canonical row program in the runtime-width two-seed jets, `lanes` pairs per
/// pass.
pub(super) fn dense_fourth_contracted(
    plan: &BmsFlexRowProgram,
    point: &[f64],
    direction_pairs: &[(&Array1<f64>, &Array1<f64>)],
    r: usize,
    lanes: usize,
) -> Result<Vec<Array2<f64>>, String> {
    let mut workspace = DynamicJetBatchWorkspace::new(lanes);
    let mut contracted = Vec::with_capacity(direction_pairs.len());
    for pairs in direction_pairs.chunks(lanes) {
        workspace.reset(pairs.len());
        let vars = workspace.alloc_slice_fill_with(r, |axis| {
            DynamicTwoSeedBatch::seed_direction_pairs(point[axis], axis, r, &workspace, |lane| {
                (pairs[lane].0[axis], pairs[lane].1[axis])
            })
        });
        let jet = plan.evaluate(vars, 4, &workspace)?;
        for lane in 0..pairs.len() {
            contracted.push(
                Array2::from_shape_vec((r, r), jet.contracted_fourth(lane).to_vec())
                    .map_err(|error| format!("dense fourth-contraction shape: {error}"))?,
            );
        }
    }
    Ok(contracted)
}

/// A 65-node global empirical grid over `[−2.6, 2.6]` with bell-shaped
/// weights, the production grid size.
pub(super) fn grid() -> EmpiricalZGrid {
    const NODES: usize = 65;
    let nodes: Vec<f64> = (0..NODES)
        .map(|i| -2.6 + 5.2 * (i as f64) / ((NODES - 1) as f64))
        .collect();
    let raw: Vec<f64> = nodes.iter().map(|z| (-0.5 * z * z).exp()).collect();
    let total: f64 = raw.iter().sum();
    let weights: Vec<f64> = raw.iter().map(|w| w / total).collect();
    EmpiricalZGrid::new(nodes, weights, "gam#3290 grid").expect("valid 65-node grid")
}

/// A one-row global-empirical FLEX family with a score warp and a link
/// deviation of `link_internal_knots` internal knots, at the slope `slope` and a
/// state whose deviation coefficients are all nonzero.
pub(super) fn empirical_flex_fixture(
    link_internal_knots: usize,
    slope: f64,
) -> (BernoulliMarginalSlopeFamily, Vec<ParameterBlockState>) {
    let score_seed = Array1::linspace(-2.0, 2.0, 8);
    let link_seed = Array1::linspace(-1.8, 1.8, 8);
    let score = build_score_warp_deviation_block_from_seed(
        &score_seed,
        &DeviationBlockConfig {
            num_internal_knots: 3,
            ..DeviationBlockConfig::default()
        },
    )
    .expect("score-warp block");
    let link = build_link_deviation_block_from_knots_design_seed_and_weights(
        &link_seed,
        &link_seed,
        &DeviationBlockConfig {
            num_internal_knots: link_internal_knots,
            ..DeviationBlockConfig::default()
        },
    )
    .expect("link-deviation block");
    let marginal_x = Array2::ones((1, 1));
    let slope_x = Array2::ones((1, 1));
    let policy = gam_runtime::resource::ResourcePolicy::default_library();
    let family = BernoulliMarginalSlopeFamily {
        jeffreys_armed: true,
        residual: None,
        search: None,
        y: Arc::new(Array1::from_vec(vec![1.0])),
        weights: Arc::new(Array1::from_vec(vec![0.9])),
        z: Arc::new(Array1::from_vec(vec![0.35])),
        latent_measure: LatentMeasureKind::GlobalEmpirical { grid: grid() },
        gaussian_frailty_sd: None,
        base_link: InverseLink::Standard(StandardLink::Probit),
        marginal_design: DesignMatrix::Dense(DenseDesignMatrix::from(marginal_x.clone())),
        slope_design: DesignMatrix::Dense(DenseDesignMatrix::from(slope_x.clone())),
        score_warp: Some(score.runtime.clone()),
        link_dev: Some(link.runtime.clone()),
        policy: policy.clone(),
        intercept_warm_starts: None,
        outer_start_levels: None,
    };
    let marginal_beta = Array1::from_vec(vec![0.18]);
    let slope_beta = Array1::from_vec(vec![slope]);
    let score_beta =
        Array1::from_shape_fn(score.runtime.basis_dim(), |index| 0.015 * (index as f64 + 1.0));
    let link_beta =
        Array1::from_shape_fn(link.runtime.basis_dim(), |index| -0.01 * (index as f64 + 1.0));
    let states = vec![
        ParameterBlockState {
            eta: marginal_x.dot(&marginal_beta),
            beta: marginal_beta,
        },
        ParameterBlockState {
            eta: slope_x.dot(&slope_beta),
            beta: slope_beta,
        },
        ParameterBlockState {
            eta: Array1::zeros(1),
            beta: score_beta,
        },
        ParameterBlockState {
            eta: Array1::zeros(1),
            beta: link_beta,
        },
    ];
    (family, states)
}

/// The slopes of the comparisons: at the first the row's nodes stay inside the
/// link deviation's support, at the second the index falls along the score and the
/// outer nodes lie past both ends of the support.
pub(super) const SLOPES: [f64; 2] = [0.32, -1.4];

/// The production and dense contractions of one fixture row: the third along
/// `u`, and the ordered fourth along `(u, v)`, with the time each route took.
struct RowContractions {
    r: usize,
    link_width: usize,
    third: [Array2<f64>; 2],
    fourth: [Array2<f64>; 2],
    elapsed: [[std::time::Duration; 2]; 2],
    /// The intercept solve with the row's gradient and Hessian, and the third trace.
    order_two_and_trace: [std::time::Duration; 2],
}

fn row_contractions(link_internal_knots: usize, slope: f64, repetitions: usize) -> RowContractions {
    let row = 0usize;
    let (family, states) = empirical_flex_fixture(link_internal_knots, slope);
    let cache = family
        .build_exact_eval_cache(&states)
        .expect("empirical FLEX exact cache");
    let primary = cache.primary.clone();
    let r = primary.total;
    let h_range = primary.h.clone().expect("active score-warp range");
    let w_range = primary.w.clone().expect("active link-deviation range");
    let row_ctx = BernoulliMarginalSlopeFamily::row_ctx(&cache, row);
    let grid = family
        .training_row_grid(row)
        .expect("row grid")
        .expect("global-empirical fixture reads its grid");
    let (left, right) = family
        .link_dev
        .as_ref()
        .expect("active link deviation")
        .support_interval()
        .expect("link support");
    let index = |z: f64| row_ctx.intercept + slope * z;
    let ends = [grid.nodes[0], grid.nodes[grid.nodes.len() - 1]].map(index);
    if slope < 0.0 {
        assert!(ends[0] > right && ends[1] < left, "{ends:?} against {left}..{right}");
    } else {
        assert!(ends[0] > left && ends[1] < right, "{ends:?} against {left}..{right}");
    }

    // Two distinct directions through every primary, so the q, slope, score
    // and link blocks all cross in both contractions.
    let dir_u = Array1::from_shape_fn(r, |i| 0.5 + 0.3 * ((i % 3) as f64) - 0.2 * ((i % 2) as f64));
    let dir_v = Array1::from_shape_fn(r, |i| -0.4 + 0.3 * (((i + 1) % 4) as f64) - 0.1 * ((i % 2) as f64));
    assert!(dir_u[h_range.start] != 0.0 && dir_v[w_range.start] != 0.0);

    let third_call = || {
        family
            .row_thirds(row, &states, &cache, std::slice::from_ref(&dir_u))
            .expect("production third contraction")
            .remove(0)
    };
    let fourth_call = || {
        family
            .row_fourths(row, &states, &cache, &[(&dir_u, &dir_v)])
            .expect("production fourth contraction")
            .remove(0)
    };
    let (q, b) = (states[0].eta[row], states[1].eta[row]);
    let (beta_h, beta_w) = (&states[2].beta, &states[3].beta);
    let primary_point = BernoulliMarginalSlopeFamily::intercept_primary_point(q, b, Some(beta_h), Some(beta_w));
    // The dense route compiles the row program on every contraction, as its
    // production callers did, so its time includes the compile.
    let plan = || {
        family
            .compile_empirical_bms_row_program(
                row,
                &primary,
                q,
                b,
                Some(beta_h),
                Some(beta_w),
                row_ctx.intercept,
                &grid,
            )
            .expect("canonical empirical-flex row plan")
    };
    let dense_third_call = || {
        dense_third_contracted(&plan(), &primary_point, std::slice::from_ref(&dir_u), r, 1)
            .expect("dense third contraction")
            .remove(0)
    };
    let dense_fourth_call = || {
        dense_fourth_contracted(&plan(), &primary_point, &[(&dir_u, &dir_v)], r, 1)
            .expect("dense fourth contraction")
            .remove(0)
    };
    let third = third_call();
    let fourth = fourth_call();
    let dense_third = dense_third_call();
    let dense_fourth = dense_fourth_call();
    let order_two_call = || {
        let (intercept, m_a) = family
            .solve_row_intercept_base(row, q, b, Some(beta_h), Some(beta_w))
            .expect("intercept solve");
        let ctx = BernoulliMarginalSlopeRowExactContext { intercept, m_a };
        family
            .compute_row_primary_gradient_hessian(row, &states, &primary, &ctx)
            .expect("row gradient and Hessian")
            .2
    };
    let gram: Vec<f64> = (0..r * r).map(|index| (1.0 + 0.7 * index as f64).sin()).collect();
    let trace_call = || {
        let trace = family
            .row_third_trace_gradient(row, &states, &cache, &gram)
            .expect("third trace");
        Array2::from_shape_fn((1, r), |(_, c)| trace[c])
    };
    // After those warm calls, the median of `repetitions` calls per route.
    let median = |call: &dyn Fn() -> Array2<f64>| -> std::time::Duration {
        let mut times: Vec<std::time::Duration> = (0..repetitions)
            .map(|repetition| {
                let started = std::time::Instant::now();
                let value = call();
                let elapsed = started.elapsed();
                assert!(value.iter().all(|entry| entry.is_finite()), "repetition {repetition}");
                elapsed
            })
            .collect();
        times.sort_unstable();
        times[times.len() / 2]
    };
    let elapsed = [
        [median(&third_call), median(&dense_third_call)],
        [median(&fourth_call), median(&dense_fourth_call)],
    ];
    RowContractions {
        r,
        link_width: w_range.len(),
        third: [third, dense_third],
        fourth: [fourth, dense_fourth],
        elapsed,
        order_two_and_trace: [median(&order_two_call), median(&trace_call)],
    }
}

/// Both routes sum the same grid's contributions node by node, production
/// with at most [`EMPIRICAL_NODE_TERM_OPERATIONS`] rounded operations per node
/// term, then one `r`-wide implicit and observed finalizer each. The band is
/// Wilkinson's factor over that accumulation, `G·K + r²` rounded operations,
/// on the largest entry.
fn assert_matches_dense(label: &str, production: &Array2<f64>, dense: &Array2<f64>, grid_nodes: usize) {
    let r = dense.nrows();
    let scale = dense.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()));
    assert!(scale > 0.0, "{label}: the dense contraction is identically zero");
    let band = accumulation_growth(grid_nodes * EMPIRICAL_NODE_TERM_OPERATIONS + r * r) * scale;
    let mut worst = 0.0_f64;
    for ((index, &got), &want) in production.indexed_iter().zip(dense.iter()) {
        assert!(
            got.is_finite() && (got - want).abs() <= band,
            "{label} {index:?}: production {got:+.17e} vs dense {want:+.17e} (band {band:e})"
        );
        worst = worst.max((got - want).abs());
    }
    eprintln!("gam#3290 {label}: max |production − dense| = {worst:e}, relative {:e}", worst / scale);
}

#[test]
fn empirical_row_contractions_match_the_dense_row_program_3290() {
    let grid_nodes = grid().nodes.len();
    for (link_internal_knots, slope) in [2usize, 4].into_iter().flat_map(|k| SLOPES.map(|s| (k, s))) {
        let result = row_contractions(link_internal_knots, slope, 1);
        let label = format!("r={} link width={} slope={slope}", result.r, result.link_width);
        assert_matches_dense(
            &format!("{label} third"),
            &result.third[0],
            &result.third[1],
            grid_nodes,
        );
        assert_matches_dense(
            &format!("{label} fourth"),
            &result.fourth[0],
            &result.fourth[1],
            grid_nodes,
        );
    }
}

/// The second-correction traces read `Σ_ab G_ab·∂⁴ℓ[a, b, ·, ·]` from a root of
/// the row Gram. The dense program contracted along each root column, summed,
/// is the same matrix.
#[test]
fn empirical_fourth_trace_matches_the_dense_row_program_3290() {
    for slope in SLOPES {
        check_fourth_trace(slope);
    }
}

fn check_fourth_trace(slope: f64) {
    let (row, rank) = (0usize, 3usize);
    let (family, states) = empirical_flex_fixture(4, slope);
    let cache = family
        .build_exact_eval_cache(&states)
        .expect("empirical FLEX exact cache");
    let primary = cache.primary.clone();
    let r = primary.total;
    let row_ctx = BernoulliMarginalSlopeFamily::row_ctx(&cache, row);
    let grid = grid();
    let columns: Vec<Array1<f64>> = (0..rank)
        .map(|k| Array1::from_shape_fn(r, |axis| 0.4 - 0.15 * (((axis + 2 * k) % 5) as f64)))
        .collect();
    let mut root = vec![0.0; r * rank];
    for (k, column) in columns.iter().enumerate() {
        for (axis, &value) in column.iter().enumerate() {
            root[axis * rank + k] = value;
        }
    }
    let traced = family
        .with_flex_row(row, &states, &cache, FOURTH_DEGREE, |lowered| lowered.fourth_trace(&root, rank))
        .expect("empirical row lowering");
    let (q, b) = (states[0].eta[row], states[1].eta[row]);
    let (beta_h, beta_w) = (&states[2].beta, &states[3].beta);
    let primary_point =
        BernoulliMarginalSlopeFamily::intercept_primary_point(q, b, Some(beta_h), Some(beta_w));
    let plan = family
        .compile_empirical_bms_row_program(
            row,
            &primary,
            q,
            b,
            Some(beta_h),
            Some(beta_w),
            row_ctx.intercept,
            &grid,
        )
        .expect("canonical empirical-flex row plan");
    let pairs: Vec<_> = columns.iter().map(|column| (column, column)).collect();
    let dense = dense_fourth_contracted(&plan, &primary_point, &pairs, r, rank)
        .expect("dense fourth contractions")
        .into_iter()
        .reduce(|sum, fourth| sum + fourth)
        .expect("a nonempty root");
    assert_matches_dense(&format!("fourth trace slope={slope}"), &traced, &dense, rank * grid.nodes.len());
}

/// The per-contraction cost record for gam#3290: production and the dense
/// row program from the issue's link width (`internal_knots = 2`) past the
/// eight-knot default, one row, the median of nine warm calls per route, the
/// dense one including the row-program compile its callers paid per
/// contraction. Diagnostic only: wall time on
/// a shared runner is not asserted here; the acceptance measurement is the
/// #3011 fit's per-evaluation wall on its own hardware.
#[test]
fn zz_measure_3290_production_and_dense_contraction_cost() {
    for link_internal_knots in [0usize, 2, 4, 8, 16] {
        let result = row_contractions(link_internal_knots, SLOPES[0], 201);
        let [order_two, trace] = result.order_two_and_trace;
        let [[third, dense_third], [fourth, dense_fourth]] = result.elapsed;
        eprintln!(
            "gam#3290 cost r={} link width={}: order two {order_two:?} trace {trace:?}; third {third:?} dense {dense_third:?}; \
             fourth {fourth:?} dense {dense_fourth:?}",
            result.r, result.link_width
        );
    }
}
