use super::exact_eval_cache::*;

use super::family::*;

use super::empirical_measure_sensitivity::build_empirical_z_grid_with_alpha;
use super::gradient_paths::*;

use super::hessian_paths::*;

use super::install_flex::validate_spec;

use super::test_support::rigid_standard_normal_tower;

use super::*;

use super::exact_kernel::{DenestedCubicCell as ExactDenestedCubicCell, ExactCellBranch as ExactCellBranchShared, LocalSpanCubic, branch_cell as branch_exact_cell, denested_cell_coefficient_partials as exact_denested_cell_coefficient_partials, global_cubic_from_local as exact_global_cubic_from_local, transformed_link_cubic as exact_transformed_link_cubic};

use crate::custom_family::{
    CustomFamily, CustomFamilyBlockPsiDerivative, ExactOuterDerivativeOrder,
};

use ndarray::array;

fn rigid_test_design_hyper_layout(
    derivative_blocks: &[Vec<CustomFamilyBlockPsiDerivative>],
) -> crate::custom_family::CustomFamilyHyperLayout {
    let axis_count: usize = derivative_blocks.iter().map(Vec::len).sum();
    crate::custom_family::CustomFamilyHyperLayout::new(
        derivative_blocks.to_vec(),
        Vec::new(),
        Array1::zeros(axis_count),
    )
    .expect("rigid BMS test design-hyper layout")
}

/// A layout that also declares the sigma auxiliary FAMILY axis.
///
/// `CustomFamilyHyperLayout` orders its coordinates design-axes-first, and
/// `is_sigma_aux` recognizes the sigma channel by `family_axis(idx) == Some(0)`.
/// A layout built with no family axes therefore has no sigma coordinate at all:
/// every global index resolves to `DesignPenalty`, `is_sigma_aux` is false
/// everywhere, and a workspace asked for the sigma terms silently routes to a
/// design-psi axis instead. Tests that exercise the sigma path need this layout,
/// and its sigma coordinate is the global index returned alongside it.
fn rigid_test_sigma_aux_hyper_layout(
    derivative_blocks: &[Vec<CustomFamilyBlockPsiDerivative>],
) -> (crate::custom_family::CustomFamilyHyperLayout, usize) {
    let design_axis_count: usize = derivative_blocks.iter().map(Vec::len).sum();
    let layout = crate::custom_family::CustomFamilyHyperLayout::new(
        derivative_blocks.to_vec(),
        vec![0],
        Array1::zeros(design_axis_count + 1),
    )
    .expect("rigid BMS test sigma-aux hyper layout");
    (layout, design_axis_count)
}

#[inline]
fn bernoulli_marginal_slope_probit_link() -> InverseLink {
    InverseLink::Standard(StandardLink::Probit)
}

fn dense_design(matrix: Array2<f64>) -> DesignMatrix {
    DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(matrix))
}

fn test_family_with_dense_designs(
    y: Array1<f64>,
    weights: Array1<f64>,
    z: Array1<f64>,
    marginal_design: Array2<f64>,
    slope_design: Array2<f64>,
) -> BernoulliMarginalSlopeFamily {
    BernoulliMarginalSlopeFamily {
        jeffreys_armed: true,
        residual: None,
        y: Arc::new(y),
        weights: Arc::new(weights),
        z: Arc::new(z),
        marginal_design: dense_design(marginal_design),
        slope_design: dense_design(slope_design),
        ..default_test_family()
    }
}

fn test_family_with_zero_primary_designs(
    y: Array1<f64>,
    weights: Array1<f64>,
    z: Array1<f64>,
) -> BernoulliMarginalSlopeFamily {
    let n = z.len();
    test_family_with_dense_designs(y, weights, z, Array2::zeros((n, 0)), Array2::zeros((n, 0)))
}

fn test_family_with_intercept_designs(
    y: Array1<f64>,
    weights: Array1<f64>,
    z: Array1<f64>,
) -> BernoulliMarginalSlopeFamily {
    let n = z.len();
    let ones_col = Array2::ones((n, 1));
    test_family_with_dense_designs(y, weights, z, ones_col.clone(), ones_col)
}

fn default_test_family() -> BernoulliMarginalSlopeFamily {
    let empty_design = dense_design(Array2::zeros((0, 0)));
    BernoulliMarginalSlopeFamily {
        jeffreys_armed: true,
        residual: None,
        search: None,
        y: Arc::new(Array1::zeros(0)),
        weights: Arc::new(Array1::zeros(0)),
        z: Arc::new(Array1::zeros(0)),
        marginal_design: empty_design.clone(),
        slope_design: empty_design,
        latent_measure: LatentMeasureKind::StandardNormal,
        gaussian_frailty_sd: None,
        base_link: InverseLink::Standard(gam_problem::StandardLink::Probit),
        score_warp: None,
        link_dev: None,
        policy: gam_runtime::resource::ResourcePolicy::default_library(),
        cell_moment_lru: Arc::new(exact_kernel::CellMomentLruCache::new(1024)),
        cell_moment_cache_stats: Arc::new(exact_kernel::CellMomentCacheStats::default()),
        intercept_warm_starts: None,
        auto_subsample_phase_counter: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        outer_start_levels: None,
        auto_subsample_last_rho: Arc::new(std::sync::Mutex::new(None)),
    }
}

#[test]
fn persistent_fingerprint_refuses_invalid_block_rows_and_tolerance() {
    let family = test_family_with_intercept_designs(array![0.0, 1.0], array![1.0, 1.0], array![-1.0, 1.0]);
    let mut options = BlockwiseFitOptions::default();
    let mut specs = vec![dummy_blockspec(1, 2)];
    assert!(family.persistent_warm_start_fingerprint(&specs, &options).is_some());
    assert!(family.persistent_warm_start_fingerprint(&[], &options).is_none());
    assert!(family.persistent_warm_start_fingerprint(&[dummy_blockspec(1, 1)], &options).is_none());
    specs[0].offset = Array1::zeros(1);
    assert!(family.persistent_warm_start_fingerprint(&specs, &options).is_none());
    specs[0].offset = Array1::zeros(2);
    for tolerance in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        options.inner_tol = tolerance;
        assert!(family.persistent_warm_start_fingerprint(&specs, &options).is_none());
    }
}

#[test]
fn bernoulli_marginal_slope_declares_its_certified_multistart_levels() {
    // Every declared start gets its own full certified search in a parallel
    // multistart (gnomon#2359); the family names them, nothing ranks them.
    let family = default_test_family();
    let search = family
        .independent_outer_search()
        .expect("the Bernoulli marginal-slope family runs each outer search on its own member");
    let levels = search.additional_outer_start_levels();
    for anchor in [2.0, 4.0] {
        assert!(
            levels.contains(&anchor),
            "missing symmetric GLM startup level rho={anchor}: {levels:?}"
        );
    }
}

fn empty_termspec() -> TermCollectionSpec {
    TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![],
        level: Default::default(),
    }
}

fn dummy_blockspec(p: usize, n_rows: usize) -> ParameterBlockSpec {
    // Block names must be unique across a single `validate_blockspecs`
    // call (the family layer keys coefficient labels by name). Tests
    // commonly build `vec![dummy_blockspec(...), dummy_blockspec(...)]`,
    // so the helper draws a fresh suffix from a per-process counter
    // rather than hard-coding "dummy".
    use std::sync::atomic::{AtomicUsize, Ordering};
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let idx = SEQ.fetch_add(1, Ordering::Relaxed);
    ParameterBlockSpec {
        name: format!("dummy_{idx}"),
        design: dense_design(Array2::<f64>::zeros((n_rows, p))),
        offset: Array1::zeros(n_rows),
        penalties: vec![],
        nullspace_dims: vec![],
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: Some(Array1::zeros(p)),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    }
}

fn dummy_block_state(beta: Array1<f64>, n_rows: usize) -> ParameterBlockState {
    ParameterBlockState {
        beta,
        eta: Array1::zeros(n_rows),
    }
}

fn scalar_block_state(value: f64, n_rows: usize) -> ParameterBlockState {
    ParameterBlockState {
        beta: array![value],
        eta: Array1::from_elem(n_rows, value),
    }
}

fn flex_hessian_matvec_fixture(
    n: usize,
) -> Result<
    (
        BernoulliMarginalSlopeFamily,
        Vec<ParameterBlockState>,
        BernoulliMarginalSlopeExactEvalCache,
        Array1<f64>,
    ),
    String,
> {
    let z = Array1::from_iter((0..n).map(|i| {
        let t = (i as f64 + 0.5) / n as f64;
        (10.0 * t).sin() + 0.3 * (31.0 * t).cos()
    }));
    let y = Array1::from_iter((0..n).map(|i| if (i * 37 + 11) % 101 < 43 { 1.0 } else { 0.0 }));
    let weights = Array1::from_iter((0..n).map(|i| 0.75 + 0.5 * ((i % 7) as f64) / 6.0));
    let design = Array2::from_shape_fn((n, 2), |(row, col)| match col {
        0 => 1.0,
        1 => z[row],
        _ => unreachable!(),
    });
    let cfg = DeviationBlockConfig {
        num_internal_knots: 4,
        ..DeviationBlockConfig::default()
    };
    let score_prepared = build_score_warp_deviation_block_from_seed(&z, &cfg)?;
    let q_seed = Array1::from_iter(z.iter().map(|zi| 0.05 + 0.2 * zi));
    let link_seed = padded_deviation_seed(&q_seed, 1.0, 0.5);
    let link_prepared =
        build_link_deviation_block_from_knots_design_seed_and_weights(&link_seed, &q_seed, &cfg)?;
    let family = BernoulliMarginalSlopeFamily {
        jeffreys_armed: true,
        residual: None,
        score_warp: Some(score_prepared.runtime.clone()),
        link_dev: Some(link_prepared.runtime.clone()),
        ..test_family_with_dense_designs(y, weights, z.clone(), design.clone(), design)
    };
    let marginal_beta = array![0.05, 0.08];
    let slope_beta = array![-0.15, 0.04];
    let marginal_eta =
        Array1::from_iter(z.iter().map(|zi| marginal_beta[0] + marginal_beta[1] * zi));
    let slope_eta =
        Array1::from_iter(z.iter().map(|zi| slope_beta[0] + slope_beta[1] * zi));
    let states = vec![
        ParameterBlockState {
            beta: marginal_beta,
            eta: marginal_eta,
        },
        ParameterBlockState {
            beta: slope_beta,
            eta: slope_eta,
        },
        ParameterBlockState {
            beta: Array1::zeros(score_prepared.block.design.ncols()),
            eta: Array1::zeros(n),
        },
        ParameterBlockState {
            beta: Array1::zeros(link_prepared.block.design.ncols()),
            eta: Array1::zeros(n),
        },
    ];
    let mut cache = family.build_exact_eval_cache(&states)?;
    cache.row_primary_hessians = family.build_row_primary_hessian_cache(&states, &cache)?;
    let direction = Array1::from_iter((0..cache.slices.total).map(|j| {
        let x = j as f64 + 1.0;
        0.03 * x.sin() + 0.01 * (0.37 * x).cos()
    }));
    Ok((family, states, cache, direction))
}

/// Name, score warp, link deviation, and whether the marginal and slope
/// designs carry an intercept column or no column.
const FLEX_LAYOUTS: [(&str, bool, bool, bool); 5] = [
    ("score warp and link", true, true, true),
    ("score warp only", true, false, true),
    ("link only", false, true, true),
    ("score warp only, empty designs", true, false, false),
    ("link only, empty designs", false, true, false),
];

fn flex_layout(
    score_warp: bool,
    link_dev: bool,
    intercepts: bool,
) -> (BernoulliMarginalSlopeFamily, Vec<ParameterBlockState>) {
    let (mut family, mut states, link_seed, warp_step, link_step) = if intercepts {
        (
            test_family_with_intercept_designs(
                array![0.0, 1.0, 1.0],
                array![1.0, 0.7, 1.3],
                array![-0.8, 0.2, 1.1],
            ),
            vec![scalar_block_state(0.25, 3), scalar_block_state(0.6, 3)],
            array![-2.0, -0.5, 0.0, 0.5, 2.0],
            0.015,
            0.01,
        )
    } else {
        let z = array![-1.5, -0.5, 0.0, 0.5, 1.5];
        (
            test_family_with_zero_primary_designs(
                array![0.0, 1.0, 0.0, 1.0, 0.0],
                Array1::ones(5),
                z.clone(),
            ),
            vec![dummy_block_state(array![0.0], 5); 2],
            z,
            0.04,
            0.05,
        )
    };
    let cfg = DeviationBlockConfig {
        num_internal_knots: 4,
        ..DeviationBlockConfig::default()
    };
    let n = family.z.len();
    let ramp = |prepared: &DeviationPrepared, step: f64| {
        let width = prepared.block.design.ncols();
        dummy_block_state(Array1::from_shape_fn(width, |at| step * (at as f64 + 1.0)), n)
    };
    if score_warp {
        let prepared =
            build_score_warp_deviation_block_from_seed(&family.z, &cfg).expect("score warp block");
        states.push(ramp(&prepared, warp_step));
        family.score_warp = Some(prepared.runtime);
    }
    if link_dev {
        let prepared =
            build_test_link_deviation_block_from_seed(&link_seed, &cfg).expect("link block");
        states.push(ramp(&prepared, link_step));
        family.link_dev = Some(prepared.runtime);
    }
    (family, states)
}

/// Checks that the third and fourth derivatives contracted along `[u, v, w]`
/// are finite symmetric matrices, vanish along zero, and are linear and
/// symmetric in their directions. Returns the largest entry of each.
fn assert_contractions_are_multilinear(
    label: &str,
    [u, v, w]: &[Array1<f64>; 3],
    third: impl Fn(&Array1<f64>) -> Array2<f64>,
    fourth: impl Fn(&Array1<f64>, &Array1<f64>) -> Array2<f64>,
) -> (f64, f64) {
    let close = |rule: &str, left: &Array2<f64>, right: &Array2<f64>| {
        assert_eq!(left.dim(), (u.len(), u.len()), "{label}: {rule}");
        assert!(
            left.iter().zip(right).all(|(l, r)| (l - r).abs() < 1e-8),
            "{label}: {rule}\n{left}\nagainst\n{right}"
        );
    };
    let (along_u, along_uv) = (third(u), fourth(u, v));
    close("the third is symmetric", &along_u, &along_u.t().to_owned());
    close("the fourth is symmetric", &along_uv, &along_uv.t().to_owned());
    let zero = Array1::zeros(u.len());
    assert!(
        third(&zero).iter().all(|value| value.abs() <= 0.0)
            && fourth(&zero, &zero).iter().all(|value| value.abs() <= 0.0),
        "{label}: a zero direction must give an exact zero"
    );
    close("the third is odd", &third(&-u), &-&along_u);
    close("the fourth is odd in u", &fourth(&-u, v), &-&along_uv);
    close("the fourth is even in (u, v)", &fourth(&-u, &-v), &along_uv);
    close("the fourth is symmetric in (u, v)", &fourth(v, u), &along_uv);
    let sum = u + v;
    close("the third is additive", &third(&sum), &(&along_u + &third(v)));
    close("the fourth is additive in u", &fourth(&sum, w), &(fourth(u, w) + fourth(v, w)));
    let largest = |matrix: &Array2<f64>| matrix.iter().fold(0.0_f64, |top, x| top.max(x.abs()));
    (largest(&along_u), largest(&along_uv))
}

fn assert_allclose_relative(actual: &Array1<f64>, expected: &Array1<f64>, tol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let denom = a.abs().max(e.abs()).max(1.0);
        let rel = (a - e).abs() / denom;
        assert!(
            rel <= tol,
            "entry {idx}: actual={a:.17e}, expected={e:.17e}, rel={rel:.3e}, tol={tol:.3e}"
        );
    }
}

/// A link-deviation block and the linear predictor it is trained on.
struct LinkBlock {
    q0: Array1<f64>,
    cfg: DeviationBlockConfig,
    prepared: DeviationPrepared,
}

impl LinkBlock {
    fn new(n: usize, num_internal_knots: usize) -> Self {
        let q0 = Array1::linspace(-0.55, 0.65, n);
        let cfg = DeviationBlockConfig {
            num_internal_knots,
            ..DeviationBlockConfig::default()
        };
        let prepared = build_link_deviation_block_from_knots_design_seed_and_weights(
            &padded_deviation_seed(&q0, 1.0, 0.5),
            &q0,
            &cfg,
        )
        .expect("link block");
        Self { q0, cfg, prepared }
    }

    fn design(&self) -> Array2<f64> {
        self.prepared.runtime.design(&self.q0).expect("training design")
    }

    fn width(&self) -> usize {
        self.prepared.runtime.basis_dim()
    }

    /// Removes the span of a parametric and of a flexible anchor.
    fn compile(
        &mut self,
        parametric: Option<&Array2<f64>>,
        flexible: Option<&Array2<f64>>,
    ) -> FlexCompileOutcome {
        use super::deviation_runtime::ParametricAnchorBlock;
        let parametric = parametric.map(|anchor| dense_design(anchor.clone()));
        let parametric: Vec<_> = parametric
            .iter()
            .map(|anchor| (anchor, ParametricAnchorBlock::Marginal))
            .collect();
        install_compiled_flex_block_into_runtime(
            &mut self.prepared,
            &self.q0,
            &self.cfg,
            &parametric,
            flexible.as_slice(),
            &Array1::ones(self.q0.len()),
        )
        .expect("compiled link block")
    }

    fn assert_orthogonal_to(&self, anchor: &Array2<f64>) {
        let design = self
            .prepared
            .runtime
            .design_at_training_with_residual(&self.q0)
            .expect("residualised training design");
        assert_eq!(design.dim(), (self.q0.len(), self.width()));
        let norm = |matrix: &Array2<f64>| matrix.iter().map(|v| v * v).sum::<f64>().sqrt();
        let scale = (norm(anchor) * norm(&design)).max(1.0);
        let cross = anchor.t().dot(&design);
        assert!(
            cross.iter().all(|value| value.abs() <= 1.0e-9 * scale),
            "the block should be orthogonal to its anchor at scale {scale:.3e}: {cross}"
        );
    }
}

/// With more anchor columns than candidate columns `AᵀC` has no null space, yet
/// `(I − P_A) C` still has rank. An empty null space must not count as an alias.
#[test]
fn cross_block_identifiability_anchor_wider_than_candidate_no_false_alias() {
    let mut link = LinkBlock::new(64, 2);
    let anchor = Array2::from_shape_fn((64, 20), |(i, j)| {
        let (i, j) = (i as f64, j as f64);
        0.5 * (i * 0.13 + j * 0.91 + 1.0).sin() + 0.5 * (i * 0.07 - j * 0.31 + 2.0).cos()
    });
    link.compile(Some(&anchor), None);
    assert!(link.width() > 0);
    link.assert_orthogonal_to(&anchor);
}

/// An anchor equal to one candidate column removes that direction only, although
/// `AᵀC` again has no null space.
#[test]
fn cross_block_identifiability_minimal_counterexample_keeps_orthogonal_complement() {
    let mut link = LinkBlock::new(64, 3);
    let before = link.width();
    assert!(before >= 2, "the case needs two basis columns, got {before}");
    let anchor = link.design().slice(s![.., ..1]).to_owned();
    link.compile(Some(&anchor), None);
    assert_eq!(link.width(), before - 1);
    link.assert_orthogonal_to(&anchor);
}

/// An anchor that spans the whole candidate leaves nothing, whether it comes
/// from a parametric block or from another flexible block. The flexible kind
/// was once skipped without a word.
#[test]
fn cross_block_identifiability_true_alias_returns_fully_aliased_outcome() {
    for flexible in [false, true] {
        let mut link = LinkBlock::new(64, 2);
        let anchor = Some(link.design());
        let outcome = if flexible {
            link.compile(None, anchor.as_ref())
        } else {
            link.compile(anchor.as_ref(), None)
        };
        let FlexCompileOutcome::FullyAliased { reason } = outcome else {
            panic!("flexible anchor {flexible}: the block should be fully aliased");
        };
        assert!(reason.contains("zero directions remaining"), "{reason}");
    }
}

/// An anchor that shares half of the candidate's directions removes exactly
/// those. Its columns are orthonormal, so the count does not depend on how well
/// the raw basis columns are conditioned.
#[test]
fn cross_block_identifiability_partial_alias_keeps_residual_rank() {
    use gam_linalg::faer_ndarray::FaerQr;
    let n = 96;
    let mut link = LinkBlock::new(n, 4);
    let (q, _r) = link.design().qr().expect("thin QR of the candidate");
    let shared = (q.ncols() / 2).max(1);
    let wave =
        Array1::from_shape_fn(n, |i| ((i as f64 * 0.17).sin() + (i as f64 * 0.41).cos()) * 0.5);
    let outside = (&wave - &q.dot(&q.t().dot(&wave))).insert_axis(ndarray::Axis(1));
    let anchor = ndarray::concatenate![ndarray::Axis(1), q.slice(s![.., ..shared]), outside];

    // The column outside the candidate's span aliases nothing, so it leaves the
    // candidate's effective rank. The outermost ramps of a link basis are nearly
    // flat over the training rows, so that can be below the column count (#3011).
    let mut reference = LinkBlock::new(n, 4);
    reference.compile(Some(&outside), None);
    let effective = reference.width();
    assert!(
        shared < effective && effective <= link.width(),
        "the case needs {shared} < {effective} <= {}",
        link.width()
    );
    link.compile(Some(&anchor), None);
    assert_eq!(link.width(), effective - shared);
    link.assert_orthogonal_to(&anchor);
}

#[test]
fn flex_hessian_matvec_matches_dense_hessian() {
    let (family, states, cache, direction) = flex_hessian_matvec_fixture(96)
        .expect("flex Hv fixture");
    let dense = family
        .exact_newton_joint_hessian_dense_from_cache(&states, &cache)
        .expect("dense Hessian");
    let from_matvec = family
        .exact_newton_joint_hessian_matvec_from_cache(&direction, &states, &cache)
        .expect("parallel chunked Hv");
    let from_dense = dense.dot(&direction);
    assert_allclose_relative(&from_matvec, &from_dense, 1.0e-13);
}

#[test]
fn row_primary_third_trace_many_matches_single_direction_contracts() {
    let (family, states, cache, direction_a) = flex_hessian_matvec_fixture(24)
        .expect("flex trace fixture");
    let direction_b = Array1::from_iter((0..cache.slices.total).map(|j| {
        let x = j as f64 + 0.5;
        0.02 * (0.7 * x).sin() - 0.015 * (0.31 * x).cos()
    }));
    let r = cache.primary.total;
    let gram = (0..r * r)
        .map(|idx| {
            let x = idx as f64 + 1.0;
            0.03 * x.sin() + 0.01 * (0.17 * x).cos()
        })
        .collect::<Vec<_>>();
    for row in 0..6 {
        let row_ctx = BernoulliMarginalSlopeFamily::row_ctx(&cache, row);
        let row_dirs = vec![
            family
                .row_primary_direction_from_flat(row, &cache.slices, &cache.primary, &direction_a)
                .expect("row direction a"),
            family
                .row_primary_direction_from_flat(row, &cache.slices, &cache.primary, &direction_b)
                .expect("row direction b"),
        ];
        let many = family
            .row_primary_third_trace_many_with_moments(
                row, &states, &cache, row_ctx, &row_dirs, &gram,
            )
            .expect("many-direction row trace");
        for (dir_idx, row_dir) in row_dirs.iter().enumerate() {
            let third = family
                .row_primary_third_contracted(row, &states, &cache, row_ctx, row_dir)
                .expect("single-direction third contraction");
            let single = BernoulliMarginalSlopeFamily::row_primary_trace_contract(&third, &gram);
            let denom = single.abs().max(many[dir_idx].abs()).max(1.0);
            let rel = (single - many[dir_idx]).abs() / denom;
            assert!(
                rel <= 1.0e-12,
                "row {row} dir {dir_idx}: many={:.17e} single={:.17e} rel={:.3e}",
                many[dir_idx],
                single,
                rel
            );
        }
    }
}

#[test]
fn bernoulli_margslope_warm_start_cache_persists_across_eval_cache_builds() {
    let n = 256usize;
    let z = Array1::from_iter((0..n).map(|i| {
        let t = (i as f64 + 0.5) / n as f64;
        (12.0 * t).sin() + 0.25 * (37.0 * t).cos()
    }));
    let y = Array1::from_iter((0..n).map(|i| if i % 3 == 0 { 1.0 } else { 0.0 }));
    let weights = Array1::ones(n);
    let cfg = DeviationBlockConfig {
        num_internal_knots: 4,
        ..DeviationBlockConfig::default()
    };
    let score_prepared = build_score_warp_deviation_block_from_seed(&z, &cfg)
        .expect("score-warp deviation block");
    let q_seed = Array1::from_iter(z.iter().map(|zi| 0.1 + 0.25 * zi));
    let link_seed = padded_deviation_seed(&q_seed, 1.0, 0.5);
    let link_prepared =
        build_link_deviation_block_from_knots_design_seed_and_weights(&link_seed, &q_seed, &cfg)
            .expect("link-wiggle deviation block");

    let cache = new_intercept_warm_start_cache_on_law(&LatentMeasureKind::StandardNormal, n)
        .expect("an intercept cache on the standard-normal law");
    let make_family =
        |cache: Option<Arc<BernoulliInterceptWarmStartCache>>| BernoulliMarginalSlopeFamily {
            jeffreys_armed: true,
            residual: None,
            y: Arc::new(y.clone()),
            weights: Arc::new(weights.clone()),
            z: Arc::new(z.clone()),
            marginal_design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                Array2::ones((n, 1)),
            )),
            slope_design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                Array2::ones((n, 1)),
            )),
            score_warp: Some(score_prepared.runtime.clone()),
            link_dev: Some(link_prepared.runtime.clone()),
            intercept_warm_starts: cache,
            ..default_test_family()
        };
    let marginal_eta = Array1::from_iter((0..n).map(|i| 0.15 * ((i as f64) * 0.001).sin()));
    let slope_eta = Array1::from_iter((0..n).map(|i| 0.35 + 0.02 * ((i as f64) * 0.003).cos()));
    let states = vec![
        ParameterBlockState {
            beta: array![0.0],
            eta: marginal_eta,
        },
        ParameterBlockState {
            beta: array![0.0],
            eta: slope_eta,
        },
        ParameterBlockState {
            beta: Array1::zeros(score_prepared.block.design.ncols()),
            eta: Array1::zeros(n),
        },
        ParameterBlockState {
            beta: Array1::zeros(link_prepared.block.design.ncols()),
            eta: Array1::zeros(n),
        },
    ];

    let warm_family = make_family(Some(Arc::clone(&cache)));
    let first = warm_family
        .build_exact_eval_cache(&states)
        .expect("first warm eval cache");
    let nan_bits = f64::NAN.to_bits();
    for slot in cache.intercept_value.iter() {
        let bits = slot.load(Ordering::Relaxed);
        let v = f64::from_bits(bits);
        assert!(
            v.is_finite(),
            "cache slot should be populated with converged intercept after first build"
        );
        assert_ne!(bits, nan_bits);
    }

    let second = warm_family
        .build_exact_eval_cache(&states)
        .expect("second warm eval cache");

    let cold_family = make_family(None);
    let cold = cold_family
        .build_exact_eval_cache(&states)
        .expect("cold reference eval cache");
    for ((warm_a, warm_b), cold_ctx) in first
        .row_contexts
        .iter()
        .zip(second.row_contexts.iter())
        .zip(cold.row_contexts.iter())
    {
        assert!((warm_a.intercept - cold_ctx.intercept).abs() < 1e-9);
        assert!((warm_b.intercept - cold_ctx.intercept).abs() < 1e-9);
    }
}

#[test]
fn bernoulli_margslope_flex_ll_early_exit_is_exact_or_provably_rejected() {
    let n = 24_000usize;
    let z = Array1::from_iter((0..n).map(|i| {
        let t = (i as f64 + 0.5) / n as f64;
        (10.0 * t).sin() + 0.2 * (29.0 * t).cos()
    }));
    let y = Array1::from_iter((0..n).map(|i| if (i * 17 + 3) % 7 >= 4 { 1.0 } else { 0.0 }));
    let weights = Array1::ones(n);
    let cfg = DeviationBlockConfig {
        num_internal_knots: 4,
        ..DeviationBlockConfig::default()
    };
    let score_prepared = build_score_warp_deviation_block_from_seed(&z, &cfg)
        .expect("score-warp deviation block");
    let q_seed = Array1::from_iter(z.iter().map(|zi| 0.1 + 0.2 * zi));
    let link_seed = padded_deviation_seed(&q_seed, 1.0, 0.5);
    let link_prepared =
        build_link_deviation_block_from_knots_design_seed_and_weights(&link_seed, &q_seed, &cfg)
            .expect("link-wiggle deviation block");
    let family = BernoulliMarginalSlopeFamily {
        jeffreys_armed: true,
        residual: None,
        y: Arc::new(y),
        weights: Arc::new(weights),
        z: Arc::new(z),
        marginal_design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            Array2::ones((n, 1)),
        )),
        slope_design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            Array2::ones((n, 1)),
        )),
        score_warp: Some(score_prepared.runtime.clone()),
        link_dev: Some(link_prepared.runtime.clone()),
        ..default_test_family()
    };
    let states = vec![
        ParameterBlockState {
            beta: array![0.0],
            eta: Array1::from_iter((0..n).map(|i| 0.08 * ((i as f64) * 0.002).sin())),
        },
        ParameterBlockState {
            beta: array![0.0],
            eta: Array1::from_iter((0..n).map(|i| 0.30 + 0.03 * ((i as f64) * 0.003).cos())),
        },
        ParameterBlockState {
            beta: Array1::zeros(score_prepared.block.design.ncols()),
            eta: Array1::zeros(n),
        },
        ParameterBlockState {
            beta: Array1::zeros(link_prepared.block.design.ncols()),
            eta: Array1::zeros(n),
        },
    ];

    let exact = family
        .log_likelihood_only_with_options(&states, &BlockwiseFitOptions::default())
        .expect("exact full FLEX ll");
    let mut permissive = BlockwiseFitOptions::default();
    permissive.early_exit_threshold = Some((-exact) + 1.0);
    let accepted = family
        .log_likelihood_only_with_options(&states, &permissive)
        .expect("permissive threshold should compute full FLEX ll");
    let rel = ((accepted - exact) / exact.abs().max(1.0)).abs();
    assert!(
        rel < 1e-10,
        "accepted early-exit-enabled FLEX LL {accepted} differs from exact {exact} by rel {rel}"
    );

    let mut rejecting = BlockwiseFitOptions::default();
    rejecting.early_exit_threshold = Some(1e-6);
    let err = family
        .log_likelihood_only_with_options(&states, &rejecting)
        .expect_err("tight threshold should reject before the full FLEX row sweep");
    assert!(
        err.contains("line-search rejected early"),
        "unexpected early-exit error: {err}"
    );
}

#[test]
fn row_primary_fourth_contracted_rejects_bad_direction_lengths() {
    let family = test_family_with_zero_primary_designs(array![1.0], array![1.0], array![0.25]);
    let block_states = vec![
        ParameterBlockState {
            beta: Array1::zeros(0),
            eta: array![0.15],
        },
        ParameterBlockState {
            beta: Array1::zeros(0),
            eta: array![0.2],
        },
    ];
    let cache = family
        .build_exact_eval_cache(&block_states)
        .expect("exact eval cache");
    let row_ctx = family
        .build_row_exact_context(0, &block_states, None)
        .expect("row context");
    let bad_dir = array![1.0];
    let good_dir = array![0.0, 1.0];

    let err = family
        .row_primary_fourth_contracted_ordered(
            0,
            &block_states,
            &cache,
            &row_ctx,
            &bad_dir,
            &good_dir,
        )
        .expect_err("bad direction length should be rejected before indexing");

    assert!(
        err.contains("direction lengths (1,2) != 2"),
        "unexpected error: {err}"
    );
}

fn base_spec(
    y: Array1<f64>,
    weights: Array1<f64>,
    z: Array1<f64>,
) -> BernoulliMarginalSlopeTermSpec {
    let n = y.len();
    BernoulliMarginalSlopeTermSpec {
        y,
        weights,
        z,
        base_link: bernoulli_marginal_slope_probit_link(),
        marginalspec: empty_termspec(),
        slopespec: empty_termspec(),
        marginal_offset: Array1::zeros(n),
        slope_offset: Array1::zeros(n),
        frailty: FrailtySpec::None,
        score_warp: None,
        link_dev: None,
        latent_z_policy: LatentZPolicy::default(),
        score_influence_jacobian: None,
        residual: None,
        outer_start_levels: None,
        declared_latent_law: None,
    }
}

/// gam#2978: the probit marginal link map is never clamped. Its index is the
/// marginal η itself with unit slope, and the probability derivative is the
/// exact density — nonzero at the tail indices the refusing seeds stalled at
/// (η = −7.66, −12.31, 32.84), where the retired clamp zeroed every channel and
/// left the outer search on a false stationary point.
#[test]
fn bernoulli_marginal_link_map_is_exact_on_every_tail_2978() {
    let link = bernoulli_marginal_slope_probit_link();
    for &eta in &[-32.84, -12.31, -8.0, -7.66, 0.0, 7.66, 8.0, 12.31, 32.84] {
        let map = bernoulli_marginal_link_map(&link, eta)
            .unwrap_or_else(|e| panic!("link map at eta={eta}: {e}"));
        assert_eq!(map.q, eta, "q = η exactly at eta={eta}");
        assert_eq!([map.q1, map.q2, map.q3, map.q4], [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(map.mu, normal_cdf(eta), "μ = Φ(η) at eta={eta}");
        assert_eq!(map.mu1, normal_pdf(eta), "μ′ = φ(η) at eta={eta}");
        assert!(map.mu1 > 0.0, "the marginal density is positive at eta={eta}");
    }
    assert!(bernoulli_marginal_link_map(&link, f64::INFINITY).is_err());
    assert!(bernoulli_marginal_link_map(&link, f64::NAN).is_err());
}

#[test]
fn rigid_transformed_gradient_matches_negative_log_likelihood_derivative() {
    let link = bernoulli_marginal_slope_probit_link();
    let eta = 0.25;
    let g = -0.15;
    let z = 0.7;
    let y = 1.0;
    let weight = 1.3;
    let probit_scale = 1.0;
    let objective = |eta_value: f64, g_value: f64| {
        let marginal = bernoulli_marginal_link_map(&link, eta_value).unwrap();
        rigid_standard_normal_neglog_only(marginal.q, g_value, z, y, weight, probit_scale).unwrap()
    };
    let marginal = bernoulli_marginal_link_map(&link, eta)
        .expect("marginal map");
    let grad = rigid_standard_normal_row_kernel(marginal, g, z, y, weight, probit_scale)
        .expect("kernel")
        .1;
    let step = 1e-6;
    let finite_eta = (objective(eta + step, g) - objective(eta - step, g)) / (2.0 * step);
    let finite_g = (objective(eta, g + step) - objective(eta, g - step)) / (2.0 * step);

    assert!(
        (grad[0] - finite_eta).abs() < 1e-7,
        "eta gradient {} != finite difference {}",
        grad[0],
        finite_eta
    );
    assert!(
        (grad[1] - finite_g).abs() < 1e-7,
        "g gradient {} != finite difference {}",
        grad[1],
        finite_g
    );
    assert!(
        grad[0] < 0.0,
        "y=1 probit nll should decrease as eta increases"
    );
}

struct HandRigidProbitKernel {
    logcdf: f64,
    u1: f64,
    u2: f64,
    u3: f64,
    u4: f64,
    c1: f64,
    c2: f64,
    c3: f64,
    c4: f64,
    eta_q: f64,
    eta_g: f64,
}

impl HandRigidProbitKernel {
    #[inline]
    fn new(q: f64, g: f64, z: f64, y: f64, w: f64, probit_scale: f64) -> Result<Self, String> {
        let s = 2.0 * y - 1.0;
        let observed_slope = rigid_observed_slope(g, probit_scale);
        let g2 = observed_slope * observed_slope;
        let c = (1.0 + g2).sqrt();
        let c1 = probit_scale * observed_slope / c;
        let c_inv3 = 1.0 / (c * c * c);
        let c_inv5 = c_inv3 / (c * c);
        let c_inv7 = c_inv5 / (c * c);
        let eta = marginal_slope_standard_normal_scalar_eta(q, g, z, probit_scale);
        let m = s * eta;
        let (logcdf, _) = signed_probit_logcdf_and_mills_ratio(m);
        let (k1, k2, k3, k4) = signed_probit_neglog_derivatives_up_to_fourth(m, w)?;
        Ok(Self {
            logcdf,
            u1: s * k1,
            u2: k2,
            u3: s * k3,
            u4: k4,
            c1,
            c2: probit_scale * probit_scale * c_inv3,
            c3: -3.0 * probit_scale.powi(3) * observed_slope * c_inv5,
            c4: probit_scale.powi(4) * (12.0 * g2 - 3.0) * c_inv7,
            eta_q: c,
            eta_g: q * c1 + probit_scale * z,
        })
    }

    #[inline]
    fn primary_hessian(&self, q: f64) -> [[f64; 2]; 2] {
        let h00 = self.u2 * self.eta_q * self.eta_q;
        let h01 = self.u2 * self.eta_q * self.eta_g + self.u1 * self.c1;
        let h11 = self.u2 * self.eta_g * self.eta_g + self.u1 * q * self.c2;
        [[h00, h01], [h01, h11]]
    }

    #[inline]
    fn third_contracted(&self, q: f64, dq: f64, dg: f64) -> [[f64; 2]; 2] {
        let dd = self.eta_q * dq + self.eta_g * dg;
        let dd_q = self.c1 * dg;
        let dd_g = self.c1 * dq + q * self.c2 * dg;
        let dd_qg = self.c2 * dg;
        let dd_gg = self.c2 * dq + q * self.c3 * dg;
        let t00 = self.u3 * self.eta_q * self.eta_q * dd + self.u2 * 2.0 * self.eta_q * dd_q;
        let t01 = self.u3 * self.eta_q * self.eta_g * dd
            + self.u2 * (self.c1 * dd + self.eta_q * dd_g + self.eta_g * dd_q)
            + self.u1 * dd_qg;
        let t11 = self.u3 * self.eta_g * self.eta_g * dd
            + self.u2 * (q * self.c2 * dd + 2.0 * self.eta_g * dd_g)
            + self.u1 * dd_gg;
        [[t00, t01], [t01, t11]]
    }

    #[inline]
    fn fourth_contracted(&self, q: f64, uq: f64, ug: f64, vq: f64, vg: f64) -> [[f64; 2]; 2] {
        let du = self.eta_q * uq + self.eta_g * ug;
        let dv = self.eta_q * vq + self.eta_g * vg;
        let du_a = [self.c1 * ug, self.c1 * uq + q * self.c2 * ug];
        let dv_a = [self.c1 * vg, self.c1 * vq + q * self.c2 * vg];
        let du_ab = [
            [0.0, self.c2 * ug],
            [self.c2 * ug, self.c2 * uq + q * self.c3 * ug],
        ];
        let dv_ab = [
            [0.0, self.c2 * vg],
            [self.c2 * vg, self.c2 * vq + q * self.c3 * vg],
        ];
        let dduv = self.c1 * (uq * vg + ug * vq) + q * self.c2 * ug * vg;
        let dduv_a = [
            self.c2 * ug * vg,
            self.c2 * (uq * vg + ug * vq) + q * self.c3 * ug * vg,
        ];
        let dduv_ab = [
            [0.0, self.c3 * ug * vg],
            [
                self.c3 * ug * vg,
                self.c3 * (uq * vg + ug * vq) + q * self.c4 * ug * vg,
            ],
        ];
        let eta_a = [self.eta_q, self.eta_g];
        let eta_ab = [[0.0, self.c1], [self.c1, q * self.c2]];
        let mut f = [[0.0f64; 2]; 2];
        for a in 0..2 {
            for b in a..2 {
                let val = self.u4 * eta_a[a] * eta_a[b] * du * dv
                    + self.u3
                        * (eta_ab[a][b] * du * dv
                            + du_a[a] * eta_a[b] * dv
                            + dv_a[a] * eta_a[b] * du
                            + du_a[b] * eta_a[a] * dv
                            + dv_a[b] * eta_a[a] * du
                            + dduv * eta_a[a] * eta_a[b])
                    + self.u2
                        * (eta_ab[a][b] * dduv
                            + du_a[a] * dv_a[b]
                            + dv_a[a] * du_a[b]
                            + du_ab[a][b] * dv
                            + dv_ab[a][b] * du
                            + eta_a[b] * dduv_a[a]
                            + eta_a[a] * dduv_a[b])
                    + self.u1 * dduv_ab[a][b];
                f[a][b] = val;
                f[b][a] = val;
            }
        }
        f
    }
}

#[inline]
fn hand_rigid_transformed_gradient(
    marginal: BernoulliMarginalLinkMap,
    kernel: &HandRigidProbitKernel,
) -> [f64; 2] {
    [
        kernel.u1 * kernel.eta_q * marginal.q1,
        kernel.u1 * kernel.eta_g,
    ]
}

#[inline]
fn hand_rigid_transformed_hessian(
    marginal: BernoulliMarginalLinkMap,
    kernel: &HandRigidProbitKernel,
) -> [[f64; 2]; 2] {
    let h_q = kernel.primary_hessian(marginal.q);
    let grad_q = kernel.u1 * kernel.eta_q;
    [
        [
            h_q[0][0] * marginal.q1 * marginal.q1 + grad_q * marginal.q2,
            h_q[0][1] * marginal.q1,
        ],
        [h_q[1][0] * marginal.q1, h_q[1][1]],
    ]
}

#[inline]
fn hand_rigid_internal_third_components(
    marginal: BernoulliMarginalLinkMap,
    kernel: &HandRigidProbitKernel,
) -> (f64, f64, f64, f64) {
    let q_dir = kernel.third_contracted(marginal.q, 1.0, 0.0);
    let g_dir = kernel.third_contracted(marginal.q, 0.0, 1.0);
    (q_dir[0][0], q_dir[0][1], q_dir[1][1], g_dir[1][1])
}

#[inline]
fn hand_rigid_transformed_third_full(
    marginal: BernoulliMarginalLinkMap,
    kernel: &HandRigidProbitKernel,
) -> [[[f64; 2]; 2]; 2] {
    let h_q = kernel.primary_hessian(marginal.q);
    let grad_q = kernel.u1 * kernel.eta_q;
    let (f_qqq, f_qqg, f_qgg, f_ggg) = hand_rigid_internal_third_components(marginal, kernel);
    let q1_sq = marginal.q1 * marginal.q1;
    let q1_cu = q1_sq * marginal.q1;
    let f_etaetaeta =
        f_qqq * q1_cu + 3.0 * h_q[0][0] * marginal.q1 * marginal.q2 + grad_q * marginal.q3;
    let f_etaetag = f_qqg * q1_sq + h_q[0][1] * marginal.q2;
    let f_etagg = f_qgg * marginal.q1;
    hand_third_full_from_symmetric_components(f_etaetaeta, f_etaetag, f_etagg, f_ggg)
}

#[inline]
fn hand_third_full_from_symmetric_components(
    t_qqq: f64,
    t_qqg: f64,
    t_qgg: f64,
    t_ggg: f64,
) -> [[[f64; 2]; 2]; 2] {
    let mut t = [[[0.0; 2]; 2]; 2];
    t[0][0][0] = t_qqq;
    t[0][0][1] = t_qqg;
    t[0][1][0] = t_qqg;
    t[1][0][0] = t_qqg;
    t[0][1][1] = t_qgg;
    t[1][0][1] = t_qgg;
    t[1][1][0] = t_qgg;
    t[1][1][1] = t_ggg;
    t
}

#[inline]
fn hand_rigid_transformed_fourth_full(
    marginal: BernoulliMarginalLinkMap,
    kernel: &HandRigidProbitKernel,
) -> [[[[f64; 2]; 2]; 2]; 2] {
    let h_q = kernel.primary_hessian(marginal.q);
    let grad_q = kernel.u1 * kernel.eta_q;
    let (f_qqq, f_qqg, f_qgg, _) = hand_rigid_internal_third_components(marginal, kernel);
    let qq = kernel.fourth_contracted(marginal.q, 1.0, 0.0, 1.0, 0.0);
    let qg = kernel.fourth_contracted(marginal.q, 1.0, 0.0, 0.0, 1.0);
    let gg = kernel.fourth_contracted(marginal.q, 0.0, 1.0, 0.0, 1.0);
    let f_qqqq = qq[0][0];
    let f_qqqg = qq[0][1];
    let f_qqgg = qq[1][1];
    let f_qggg = qg[1][1];
    let f_gggg = gg[1][1];
    let q1_sq = marginal.q1 * marginal.q1;
    let q1_cu = q1_sq * marginal.q1;
    let q1_q = q1_sq * q1_sq;
    let f_eta4 = f_qqqq * q1_q
        + 6.0 * f_qqq * q1_sq * marginal.q2
        + 3.0 * h_q[0][0] * marginal.q2 * marginal.q2
        + 4.0 * h_q[0][0] * marginal.q1 * marginal.q3
        + grad_q * marginal.q4;
    let f_eta3g =
        f_qqqg * q1_cu + 3.0 * f_qqg * marginal.q1 * marginal.q2 + h_q[0][1] * marginal.q3;
    let f_eta2g2 = f_qqgg * q1_sq + f_qgg * marginal.q2;
    let f_etag3 = f_qggg * marginal.q1;
    hand_fourth_full_from_symmetric_components(f_eta4, f_eta3g, f_eta2g2, f_etag3, f_gggg)
}

#[inline]
fn hand_fourth_full_from_symmetric_components(
    t_qqqq: f64,
    t_qqqg: f64,
    t_qqgg: f64,
    t_qggg: f64,
    t_gggg: f64,
) -> [[[[f64; 2]; 2]; 2]; 2] {
    let mut t = [[[[0.0; 2]; 2]; 2]; 2];
    for a in 0..2 {
        for b in 0..2 {
            for c in 0..2 {
                for d in 0..2 {
                    let g_count = a + b + c + d;
                    t[a][b][c][d] = match g_count {
                        0 => t_qqqq,
                        1 => t_qqqg,
                        2 => t_qqgg,
                        3 => t_qggg,
                        _ => t_gggg,
                    };
                }
            }
        }
    }
    t
}

fn hand_rigid_standard_normal_row_kernel(
    marginal: BernoulliMarginalLinkMap,
    g: f64,
    z: f64,
    y: f64,
    w: f64,
    probit_scale: f64,
) -> Result<(f64, [f64; 2], [[f64; 2]; 2]), String> {
    let kernel = HandRigidProbitKernel::new(marginal.q, g, z, y, w, probit_scale)?;
    Ok((
        -w * kernel.logcdf,
        hand_rigid_transformed_gradient(marginal, &kernel),
        hand_rigid_transformed_hessian(marginal, &kernel),
    ))
}

fn hand_rigid_standard_normal_third_full(
    marginal: BernoulliMarginalLinkMap,
    g: f64,
    z: f64,
    y: f64,
    w: f64,
    probit_scale: f64,
) -> Result<[[[f64; 2]; 2]; 2], String> {
    let kernel = HandRigidProbitKernel::new(marginal.q, g, z, y, w, probit_scale)?;
    Ok(hand_rigid_transformed_third_full(marginal, &kernel))
}

fn hand_rigid_standard_normal_fourth_full(
    marginal: BernoulliMarginalLinkMap,
    g: f64,
    z: f64,
    y: f64,
    w: f64,
    probit_scale: f64,
) -> Result<[[[[f64; 2]; 2]; 2]; 2], String> {
    let kernel = HandRigidProbitKernel::new(marginal.q, g, z, y, w, probit_scale)?;
    Ok(hand_rigid_transformed_fourth_full(marginal, &kernel))
}

fn assert_scalar_close(actual: f64, expected: f64, tol: f64, context: &str) {
    let denom = actual.abs().max(expected.abs()).max(1.0);
    let rel = (actual - expected).abs() / denom;
    assert!(
        rel <= tol,
        "{context}: actual={actual:.17e}, expected={expected:.17e}, rel={rel:.3e}, tol={tol:.3e}"
    );
}

#[test]
fn rigid_standard_normal_tower_path_matches_hand_chain_witness() {
    let link = bernoulli_marginal_slope_probit_link();
    let eta_grid: [f64; 9] = [-8.0, -6.5, -2.0, -0.4, 0.0, 0.75, 2.25, 6.0, 8.0];
    let g_grid = [-1.4, -0.55, 0.0, 0.8, 1.7];
    let z_grid = [-2.25, -0.35, 0.4, 2.1];
    // Per-regime bounds (same construction as the CTN endpoint oracle): the
    // 3rd/4th-order chains are ill-conditioned EXPRESSIONS in the saturation
    // tail — at |eta| >= 6 the signed argument reaches |m| ~ 9-13 where the
    // Mills-ratio derivative stack has kappa ~ 1e7-1e9, so two exact paths
    // with different contraction orders (hand chain vs tower; arm64 vs
    // x86_64 FMA) can only agree to ~kappa*eps. The single worst-conditioned
    // interior component is the mixed `fourth[q,q,q,g]` (= f_eta3g) entry,
    // whose Faa-di-Bruno chain carries a q1^3 Mills-ratio-cubed factor; on
    // some FMA/contraction-order combinations it reassociates up to ~8.5e-10
    // (observed with compensated-FMA GEMV kernels in 92d25e154 — pure roundoff,
    // the value/gradient/Hessian/third channels all stay pinned tighter). Far
    // x86_64 tails (|eta|>=6) reach ~1.2e-7 due to extreme kappa. Both regimes
    // remain >=3 orders of magnitude below the >=1e-6 dropped-term signal this
    // witness exists to catch, so these bounds cover the worst-conditioned exact
    // reassociation with headroom without ever masking a missing/incorrect term.
    let interior_tol = 2.0e-9;
    let tail_tol = 5.0e-7;

    for eta in eta_grid {
        let tol = if eta.abs() >= 6.0 {
            tail_tol
        } else {
            interior_tol
        };
        let marginal = bernoulli_marginal_link_map(&link, eta)
            .expect("marginal map");
        for g in g_grid {
            for z in z_grid {
                for y in [0.0, 1.0] {
                    for weight in [1.0, 1.3] {
                        for probit_scale in [1.0, 0.7] {
                            let production = rigid_standard_normal_row_kernel(
                                marginal,
                                g,
                                z,
                                y,
                                weight,
                                probit_scale,
                            )
                            .expect("production row kernel");
                            let hand = hand_rigid_standard_normal_row_kernel(
                                marginal,
                                g,
                                z,
                                y,
                                weight,
                                probit_scale,
                            )
                            .expect("hand row kernel");
                            assert_scalar_close(
                                production.0,
                                hand.0,
                                tol,
                                &format!(
                                    "value eta={eta} g={g} z={z} y={y} w={weight} scale={probit_scale}"
                                ),
                            );
                            for i in 0..2 {
                                assert_scalar_close(
                                    production.1[i],
                                    hand.1[i],
                                    tol,
                                    &format!(
                                        "gradient[{i}] eta={eta} g={g} z={z} y={y} w={weight} scale={probit_scale}"
                                    ),
                                );
                                for j in 0..2 {
                                    assert_scalar_close(
                                        production.2[i][j],
                                        hand.2[i][j],
                                        tol,
                                        &format!(
                                            "hessian[{i},{j}] eta={eta} g={g} z={z} y={y} w={weight} scale={probit_scale}"
                                        ),
                                    );
                                }
                            }

                            let production_third = rigid_standard_normal_third_full(
                                marginal,
                                g,
                                z,
                                y,
                                weight,
                                probit_scale,
                            )
                            .expect("production third");
                            let hand_third = hand_rigid_standard_normal_third_full(
                                marginal,
                                g,
                                z,
                                y,
                                weight,
                                probit_scale,
                            )
                            .expect("hand third");
                            for a in 0..2 {
                                for b in 0..2 {
                                    for c in 0..2 {
                                        assert_scalar_close(
                                            production_third[a][b][c],
                                            hand_third[a][b][c],
                                            tol,
                                            &format!(
                                                "third[{a},{b},{c}] eta={eta} g={g} z={z} y={y} w={weight} scale={probit_scale}"
                                            ),
                                        );
                                    }
                                }
                            }

                            let production_fourth = rigid_standard_normal_fourth_full(
                                marginal,
                                g,
                                z,
                                y,
                                weight,
                                probit_scale,
                            )
                            .expect("production fourth");
                            let hand_fourth = hand_rigid_standard_normal_fourth_full(
                                marginal,
                                g,
                                z,
                                y,
                                weight,
                                probit_scale,
                            )
                            .expect("hand fourth");
                            for a in 0..2 {
                                for b in 0..2 {
                                    for c in 0..2 {
                                        for d in 0..2 {
                                            assert_scalar_close(
                                                production_fourth[a][b][c][d],
                                                hand_fourth[a][b][c][d],
                                                tol,
                                                &format!(
                                                    "fourth[{a},{b},{c},{d}] eta={eta} g={g} z={z} y={y} w={weight} scale={probit_scale}"
                                                ),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// #932 exactness contract for compiler-emitted rigid full tensors.
///
/// Production emits the four/five distinct symmetric third/fourth components
/// directly from the canonical row program. The dense `Tower4<2>` evaluation of
/// that same program remains an independent exact oracle, so every generated
/// component must agree to floating-point roundoff across the full stress grid.
#[test]
fn rigid_standard_normal_generated_full_tensors_match_tower_oracle_932() {
    let link = bernoulli_marginal_slope_probit_link();
    let eta_grid: [f64; 7] = [-6.0, -2.0, -0.4, 0.0, 0.75, 2.25, 6.0];
    let g_grid = [-1.4, -0.55, 0.0, 0.8, 1.7];
    let z_grid = [-2.25, -0.35, 0.4, 2.1];
    for eta in eta_grid {
        let marginal = bernoulli_marginal_link_map(&link, eta)
            .expect("marginal map");
        for g in g_grid {
            for z in z_grid {
                for y in [0.0, 1.0] {
                    for weight in [1.0, 1.3] {
                        for probit_scale in [1.0, 0.7] {
                            let tower = rigid_standard_normal_tower(
                                marginal,
                                g,
                                z,
                                y,
                                weight,
                                probit_scale,
                            )
                            .expect("tower");
                            let third = rigid_standard_normal_third_full(
                                marginal,
                                g,
                                z,
                                y,
                                weight,
                                probit_scale,
                            )
                            .expect("third");
                            let fourth = rigid_standard_normal_fourth_full(
                                marginal,
                                g,
                                z,
                                y,
                                weight,
                                probit_scale,
                            )
                            .expect("fourth");
                            for a in 0..2 {
                                for b in 0..2 {
                                    for c in 0..2 {
                                        let third_band = 3e-12
                                            * third[a][b][c]
                                                .abs()
                                                .max(tower.t3[a][b][c].abs())
                                                .max(1.0);
                                        assert!(
                                            (third[a][b][c] - tower.t3[a][b][c]).abs()
                                                <= third_band,
                                            "third[{a}][{b}][{c}] generated={} tower={} \
                                             (eta={eta} g={g} z={z} y={y} w={weight} scale={probit_scale})",
                                            third[a][b][c],
                                            tower.t3[a][b][c],
                                        );
                                        for d in 0..2 {
                                            let fourth_band = 3e-12
                                                * fourth[a][b][c][d]
                                                    .abs()
                                                    .max(tower.t4[a][b][c][d].abs())
                                                    .max(1.0);
                                            assert!(
                                                (fourth[a][b][c][d] - tower.t4[a][b][c][d]).abs()
                                                    <= fourth_band,
                                                "fourth[{a}][{b}][{c}][{d}] generated={} tower={} \
                                                 (eta={eta} g={g} z={z} y={y} w={weight} \
                                                 scale={probit_scale})",
                                                fourth[a][b][c][d],
                                                tower.t4[a][b][c][d],
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn pair_distance(lhs: (f64, f64), rhs: (f64, f64)) -> f64 {
    (lhs.0 - rhs.0).abs() + (lhs.1 - rhs.1).abs()
}

/// Build a tiny synthetic rigid-probit family with `n` rows. The marginal
/// and slope blocks each carry a single all-ones column so the
/// per-row eta is simply the scalar block beta. No flex deviations are
/// active, so `log_likelihood_only` takes the closed-form rigid path.
fn make_rigid_test_family(n: usize) -> BernoulliMarginalSlopeFamily {
    // Pseudo-random labels and weights uncorrelated with row parity, so a
    // half-data subsample over even rows is a representative subsample
    // for the Horvitz-Thompson rescaling check below.
    let y: Array1<f64> =
        Array1::from_iter((0..n).map(|i| if (i * 31 + 7) % 5 >= 3 { 1.0 } else { 0.0 }));
    let weights: Array1<f64> =
        Array1::from_iter((0..n).map(|i| 0.5 + ((i * 13 + 4) % 7) as f64 * 0.1));
    let z: Array1<f64> = Array1::from_iter(
        (0..n).map(|i| -1.5 + 3.0 * (((i * 17 + 5) % n) as f64 + 0.5) / (n as f64)),
    );
    let ones_col = Array2::from_shape_fn((n, 1), |_| 1.0);
    test_family_with_dense_designs(y, weights, z, ones_col.clone(), ones_col)
}

fn rigid_block_states(
    family: &BernoulliMarginalSlopeFamily,
    q: f64,
    b: f64,
) -> Vec<ParameterBlockState> {
    let n = family.y.len();
    vec![scalar_block_state(q, n), scalar_block_state(b, n)]
}

/// Checks how a sum over rows treats the outer row sample. `at` returns every
/// channel of the result. A mask of all rows must give the unsampled value, and
/// a half mask must give `n / m` times the plain sum over its rows. Returns the
/// unsampled and the half-mask values.
fn assert_row_mask_scales(
    n: usize,
    label: &str,
    at: impl Fn(&BlockwiseFitOptions) -> Vec<f64>,
) -> [Vec<f64>; 2] {
    use crate::outer_subsample::OuterScoreSubsample;
    let masked = |mask: OuterScoreSubsample| {
        let mut options = BlockwiseFitOptions::default();
        options.outer_score_subsample = Some(Arc::new(mask));
        at(&options)
    };
    let close = |mask: &str, got: &[f64], want: &[f64]| {
        assert_eq!(got.len(), want.len(), "{label}, {mask}");
        for (entry, (got, want)) in got.iter().zip(want).enumerate() {
            assert!(
                (got - want).abs() < 1e-12 * want.abs().max(1.0),
                "{label}, {mask}, entry {entry}: {got} against {want}"
            );
        }
    };
    let unsampled = at(&BlockwiseFitOptions::default());
    let every_row = OuterScoreSubsample::from_uniform_inclusion_mask((0..n).collect(), n, 1);
    close("every row", &masked(every_row), &unsampled);

    let even: Vec<usize> = (0..n).step_by(2).collect();
    let m = even.len();
    let plain = masked(OuterScoreSubsample::with_uniform_weight(even.clone(), m, 0, 1.0));
    let expected: Vec<f64> = plain.iter().map(|sum| sum * n as f64 / m as f64).collect();
    let half = masked(OuterScoreSubsample::from_uniform_inclusion_mask(even, n, 2));
    close("even rows", &half, &expected);
    [unsampled, half]
}

/// The objective, score and dense Hessian channels as one vector.
fn psi_channels(
    objective: f64,
    score: &Array1<f64>,
    hessian: &Array2<f64>,
    operator: Option<&Arc<dyn HyperOperator>>,
) -> Vec<f64> {
    let operator = operator.map(|operator| operator.to_dense()).unwrap_or_default();
    std::iter::once(&objective)
        .chain(score)
        .chain(hessian)
        .chain(&operator)
        .copied()
        .collect()
}

fn first_psi_channels(terms: ExactNewtonJointPsiTerms) -> Vec<f64> {
    psi_channels(
        terms.objective_psi,
        &terms.score_psi,
        &terms.hessian_psi,
        terms.hessian_psi_operator.as_ref(),
    )
}

fn second_psi_channels(terms: ExactNewtonJointPsiSecondOrderTerms) -> Vec<f64> {
    psi_channels(
        terms.objective_psi_psi,
        &terms.score_psi_psi,
        &terms.hessian_psi_psi,
        terms.hessian_psi_psi_operator.as_ref(),
    )
}

#[test]
fn row_mask_scales_the_log_likelihood() {
    let n = 200;
    let family = make_rigid_test_family(n);
    let states = rigid_block_states(&family, 0.3, 0.4);
    let [full, half] = assert_row_mask_scales(n, "log likelihood", |options| {
        vec![
            family
                .log_likelihood_only_with_options(&states, options)
                .expect("log likelihood"),
        ]
    });
    assert!(
        (half[0] - full[0]).abs() < 0.05 * full[0].abs().max(1.0),
        "half the rows should estimate the whole sum: {half:?} against {full:?}"
    );
}

#[test]
fn row_mask_scales_every_sigma_derivative() {
    let n = 200;
    let family = make_sigma_aware_test_family(n);
    let states = rigid_block_states(&family, 0.3, 0.4);
    let specs = vec![dummy_blockspec(1, n), dummy_blockspec(1, n)];
    assert_row_mask_scales(n, "first derivative", |options| {
        first_psi_channels(
            family
                .sigma_exact_joint_psi_terms_with_options(&states, &specs, options)
                .expect("sigma terms")
                .expect("sigma terms present"),
        )
    });
    assert_row_mask_scales(n, "second derivative", |options| {
        second_psi_channels(
            family
                .sigma_exact_joint_psisecond_order_terms_with_options(&states, options)
                .expect("second sigma terms")
                .expect("second sigma terms present"),
        )
    });
    assert_row_mask_scales(n, "Hessian drift", |options| {
        family
            .sigma_exact_joint_psihessian_directional_derivative_with_options(
                &states,
                &array![0.1, -0.2],
                options,
            )
            .expect("sigma Hessian drift")
            .expect("sigma Hessian drift present")
            .into_iter()
            .collect()
    });
}

/// Same shape as `make_rigid_test_family` but with a non-zero
/// gaussian_frailty_sd so the sigma-aware joint psi paths fire.
fn make_sigma_aware_test_family(n: usize) -> BernoulliMarginalSlopeFamily {
    let mut family = make_rigid_test_family(n);
    family.gaussian_frailty_sd = Some(0.7);
    family
}

/// The largest `|a - b| / max(|b|, 1)`, or NaN if any entry is NaN.
fn rel_diff<D: ndarray::Dimension>(
    a: &ndarray::Array<f64, D>,
    b: &ndarray::Array<f64, D>,
) -> f64 {
    assert_eq!(a.shape(), b.shape());
    a.iter().zip(b).fold(0.0, |max, (a, b)| {
        let gap = (a - b).abs() / b.abs().max(1.0);
        if gap.is_nan() || gap > max { gap } else { max }
    })
}

#[test]
fn bernoulli_psi_workspace_with_options_threads_subsample_to_first_order() {
    use crate::outer_subsample::OuterScoreSubsample;

    let n = 200usize;
    let family = make_sigma_aware_test_family(n);
    let states = rigid_block_states(&family, 0.3, 0.4);
    let specs = vec![dummy_blockspec(1, n), dummy_blockspec(1, n)];
    let empty = Array2::zeros((0, 0));
    let derivative_blocks = vec![
        Vec::new(),
        vec![CustomFamilyBlockPsiDerivative::new(None, empty.clone(), empty, None, None, None, None)],
    ];
    // The layout must declare the sigma family axis; `sigma_psi` is its global index.
    let (hyper_layout, sigma_psi) = rigid_test_sigma_aux_hyper_layout(&derivative_blocks);
    let through_workspace = |options: &BlockwiseFitOptions| {
        first_psi_channels(
            family
                .exact_newton_joint_psi_workspace_with_options(
                    &states,
                    &specs,
                    &hyper_layout,
                    options,
                )
                .expect("workspace")
                .expect("workspace present")
                .first_order_terms(sigma_psi)
                .expect("first order terms")
                .expect("first order terms present"),
        )
    };
    let mut half = BlockwiseFitOptions::default();
    half.outer_score_subsample = Some(Arc::new(OuterScoreSubsample::from_uniform_inclusion_mask(
        (0..n).step_by(2).collect(),
        n,
        0xBEEF_CAFE,
    )));
    let direct = first_psi_channels(
        family
            .sigma_exact_joint_psi_terms_with_options(&states, &specs, &half)
            .expect("direct sigma terms")
            .expect("direct sigma terms present"),
    );
    // Both take the same masked rows and weights, so they agree bit for bit.
    assert_eq!(through_workspace(&half), direct);
    let full = through_workspace(&BlockwiseFitOptions::default());
    assert!(
        (full[0] - direct[0]).abs() > 1e-9,
        "the row mask did not reach the workspace: {} {}",
        full[0],
        direct[0]
    );
}

fn build_test_link_deviation_block_from_seed(
    seed: &Array1<f64>,
    cfg: &DeviationBlockConfig,
) -> Result<DeviationPrepared, String> {
    build_link_deviation_block_from_knots_design_seed_and_weights(seed, seed, cfg)
}

/// The deviation bases leave out the null space of their highest-order
/// smoothness penalty, so that penalty has full rank and the penalised joint
/// Hessian stays well conditioned wherever the linear predictor lies.
#[test]
fn deviation_basis_smoothness_penalty_is_full_rank() {
    use gam_linalg::faer_ndarray::FaerEigh;
    let cfg = DeviationBlockConfig {
        num_internal_knots: 5,
        ..DeviationBlockConfig::default()
    };
    let order = cfg
        .penalty_orders
        .iter()
        .copied()
        .max()
        .unwrap_or(cfg.penalty_order);
    assert!(order > 0);
    let warp =
        build_score_warp_deviation_block_from_seed(&array![-2.0, -1.0, 0.0, 1.0, 2.0], &cfg);
    let link = build_test_link_deviation_block_from_seed(
        &array![-2.0, -0.8, -0.1, 0.4, 1.3, 2.1],
        &cfg,
    );
    for (label, prepared) in [("score warp", warp), ("link", link)] {
        let (penalty, nullity) = prepared
            .expect("deviation block")
            .runtime
            .integrated_derivative_penalty_with_nullity(order)
            .expect("integrated penalty");
        assert_eq!(nullity, 0, "{label}");
        let (values, _) = penalty.eigh(faer::Side::Lower).expect("penalty eigenvalues");
        let values = values.to_vec();
        let threshold =
            gam_solve::estimate::reml::reml_outer_engine::positive_eigenvalue_threshold(&values);
        assert!(
            values.iter().all(|value| *value > threshold),
            "{label}: eigenvalues {values:?} should exceed {threshold}"
        );
    }
}

#[test]
fn bernoulli_marginal_slope_rejects_nonprobit_base_link() {
    let y = array![0.0, 1.0];
    let weights = array![1.0, 1.0];
    let z = array![-0.4, 0.9];
    let design = DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![
        [1.0],
        [1.0]
    ]));
    let spec = BernoulliMarginalSlopeTermSpec {
        y,
        weights,
        z,
        base_link: InverseLink::Standard(StandardLink::Logit),
        marginalspec: empty_termspec(),
        slopespec: empty_termspec(),
        marginal_offset: Array1::zeros(2),
        slope_offset: Array1::zeros(2),
        frailty: FrailtySpec::None,
        score_warp: None,
        link_dev: None,
        latent_z_policy: LatentZPolicy::default(),
        score_influence_jacobian: None,
        residual: None,
        outer_start_levels: None,
        declared_latent_law: None,
    };
    let err = validate_spec(design.to_dense().view(), &spec)
        .expect_err("non-probit marginal-slope link should be rejected");
    assert!(err.contains("requires link(type=probit)"));
    let err = bernoulli_marginal_link_map(&InverseLink::Standard(StandardLink::Logit), 0.5)
        .expect_err("non-probit marginal-slope link map should be rejected");
    assert!(err.contains("requires link(type=probit)"));
}

fn expand_integer_weight_rows(
    y: &Array1<f64>,
    z: &Array1<f64>,
    weights: &Array1<f64>,
) -> (Array1<f64>, Array1<f64>) {
    let mut y_expanded = Vec::new();
    let mut z_expanded = Vec::new();
    for i in 0..y.len() {
        let reps = weights[i] as usize;
        assert!(
            (weights[i] - reps as f64).abs() < 1e-12,
            "test helper expects integer weights, got {}",
            weights[i]
        );
        for _ in 0..reps {
            y_expanded.push(y[i]);
            z_expanded.push(z[i]);
        }
    }
    (Array1::from_vec(y_expanded), Array1::from_vec(z_expanded))
}

#[test]
fn link_dev_without_score_warp_exposes_structural_derivative_lower_bounds() {
    let seed = array![-1.5, -0.5, 0.0, 0.5, 1.5];
    let prepared = build_test_link_deviation_block_from_seed(
        &seed,
        &DeviationBlockConfig {
            num_internal_knots: 4,
            ..DeviationBlockConfig::default()
        },
    )
    .expect("build link deviation block");
    let link_dim = prepared
        .block
        .initial_beta
        .as_ref()
        .expect("link block initial beta")
        .len();
    let beta_link = Array1::from_iter((0..link_dim).map(|idx| 0.1 * (idx as f64 + 1.0)));
    let family = BernoulliMarginalSlopeFamily {
        jeffreys_armed: true,
        residual: None,
        link_dev: Some(prepared.runtime.clone()),
        ..test_family_with_zero_primary_designs(
            Array1::zeros(seed.len()),
            Array1::ones(seed.len()),
            seed.clone(),
        )
    };
    let block_states = vec![
        dummy_block_state(array![0.0], seed.len()),
        dummy_block_state(array![0.0], seed.len()),
        dummy_block_state(beta_link.clone(), seed.len()),
    ];

    let slices = block_slices(&family);
    assert!(slices.h.is_none(), "score-warp slice should be absent");
    let link_slice = slices.w.as_ref().expect("link slice");
    assert_eq!(
        slices.marginal.len(),
        0,
        "zero-column marginal design should not contribute coefficient coordinates"
    );
    assert_eq!(
        slices.slope.len(),
        0,
        "zero-column slope design should not contribute coefficient coordinates"
    );
    assert_eq!(
        link_slice.start, 0,
        "link-only coefficients should start at 0"
    );
    assert_eq!(link_slice.len(), link_dim);

    let primary = primary_slices(&slices);
    assert!(primary.h.is_none(), "primary h slice should be absent");
    let primary_w = primary.w.as_ref().expect("primary link slice");
    assert_eq!(primary_w.start, 2, "primary link slice should start at 2");
    assert_eq!(primary.total, 2 + link_dim);

    // Verify that the analytic IFT path produces finite gradient/Hessian
    // for a link-dev-only family.
    family
        .build_exact_eval_cache(&block_states)
        .expect("eval cache");
    let row_ctx = family
        .build_row_exact_context(0, &block_states, None)
        .expect("row context");
    let (nll, grad, hess) = family
        .compute_row_primary_gradient_hessian(0, &block_states, &primary, &row_ctx)
        .expect("analytic flex eval");
    assert!(nll.is_finite(), "neglog should be finite for link-dev-only");
    assert!(
        grad.iter().all(|v| v.is_finite()),
        "gradient should be finite"
    );
    assert!(
        hess.iter().all(|v| v.is_finite()),
        "Hessian should be finite"
    );

    // Each lookup is posed against a spec as wide as its own block (#3546).
    let slope_spec = dummy_blockspec(1, seed.len());
    assert!(
        family
            .block_linear_constraints(&block_states, 1, &slope_spec)
            .expect("non-link constraint lookup")
            .is_none(),
        "non-link block should not expose auxiliary monotonicity constraints"
    );
    let link_spec = dummy_blockspec(link_dim, seed.len());
    let constraints = family
        .block_linear_constraints(&block_states, 2, &link_spec)
        .expect("link constraint lookup")
        .expect("link constraints");
    assert_eq!(constraints.ncols(), link_dim);
    let constraint_rows = constraints.nrows();
    assert!(
        constraint_rows >= link_dim,
        "anchored link constraints should be expressed in raw derivative-control rows"
    );
    let bounds = Array1::from_iter((0..constraint_rows).map(|row| {
        constraints
            .bound(row)
            .unwrap_or_else(|e| panic!("link constraint bound {row} failed: {e}"))
    }));
    assert_eq!(
        bounds,
        Array1::<f64>::from_elem(
            constraint_rows,
            prepared.runtime.monotonicity_eps() - 1.0
        )
    );
}

#[test]
fn zero_deviation_intercept_fast_path_matches_denested_calibration() {
    let seed = Array1::from_iter((0..25).map(|i| -2.4 + 4.8 * i as f64 / 24.0));
    let score_prepared = build_score_warp_deviation_block_from_seed(
        &seed,
        &DeviationBlockConfig {
            num_internal_knots: 8,
            ..DeviationBlockConfig::default()
        },
    )
    .expect("build score-warp block");
    let link_prepared = build_test_link_deviation_block_from_seed(
        &seed,
        &DeviationBlockConfig {
            num_internal_knots: 8,
            ..DeviationBlockConfig::default()
        },
    )
    .expect("build link-deviation block");
    let n = seed.len();
    let family = BernoulliMarginalSlopeFamily {
        jeffreys_armed: true,
        residual: None,
        gaussian_frailty_sd: Some(0.65),
        score_warp: Some(score_prepared.runtime.clone()),
        link_dev: Some(link_prepared.runtime.clone()),
        intercept_warm_starts: Some(
            new_intercept_warm_start_cache_on_law(&LatentMeasureKind::StandardNormal, n)
                .expect("an intercept cache on the standard-normal law"),
        ),
        ..test_family_with_zero_primary_designs(Array1::zeros(n), Array1::ones(n), seed.clone())
    };
    let marginal_eta = 0.35;
    let slope = -0.8;
    let beta_h = Array1::zeros(score_prepared.runtime.basis_dim());
    let beta_w = Array1::zeros(link_prepared.runtime.basis_dim());

    let marginal = family
        .marginal_link_map(marginal_eta)
        .expect("marginal map");
    let scale = family.probit_frailty_scale();
    let rigid_a = rigid_prescale_intercept_from_marginal(marginal.q, slope, scale);
    let calibration = family
        .evaluate_denested_calibration_tail(rigid_a, slope, Some(&beta_h), Some(&beta_w), false)
        .expect("denested zero-deviation calibration");
    // The tail is held in log form (gam#3639): `T = exp(log T)` and `P′ = (P′/T)·T`.
    let tail = calibration.log_tail.exp();
    let f_rigid = tail - marginal.mu;
    let f_a_rigid = calibration.density_ratio * tail;
    assert!(
        f_rigid.abs() <= 5e-13,
        "closed-form rigid intercept residual should be at machine epsilon, got {f_rigid}"
    );
    let analytic_deriv = rigid_prescale_intercept_derivative_abs(marginal.q, slope, scale);
    assert!(
        (f_a_rigid - analytic_deriv).abs() <= 5e-13,
        "denested derivative {f_a_rigid} != analytic {analytic_deriv}"
    );

    let (a_fast, deriv_fast, fast_path) = family
        .solve_row_intercept_base(0, marginal_eta, slope, Some(&beta_h), Some(&beta_w), None)
        .expect("zero-deviation solve");
    assert!(
        fast_path,
        "zero coefficients should take analytic fast path"
    );
    assert_eq!(a_fast, rigid_a);
    assert_eq!(deriv_fast, analytic_deriv);
}

#[test]
fn exact_layout_ignores_dummy_beta_widths_for_empty_design_blocks() {
    let seed = array![-1.5, -0.5, 0.0, 0.5, 1.5];
    let score_prepared = build_score_warp_deviation_block_from_seed(
        &seed,
        &DeviationBlockConfig {
            num_internal_knots: 4,
            ..DeviationBlockConfig::default()
        },
    )
    .expect("build score-warp block");
    let link_prepared = build_test_link_deviation_block_from_seed(
        &seed,
        &DeviationBlockConfig {
            num_internal_knots: 4,
            ..DeviationBlockConfig::default()
        },
    )
    .expect("build link deviation block");
    let family = BernoulliMarginalSlopeFamily {
        jeffreys_armed: true,
        residual: None,
        y: Arc::new(Array1::zeros(seed.len())),
        weights: Arc::new(Array1::ones(seed.len())),
        z: Arc::new(seed.clone()),
        marginal_design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            Array2::zeros((seed.len(), 0)),
        )),
        slope_design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            Array2::zeros((seed.len(), 0)),
        )),
        score_warp: Some(score_prepared.runtime.clone()),
        link_dev: Some(link_prepared.runtime.clone()),
        ..default_test_family()
    };
    let block_states = vec![
        dummy_block_state(array![0.0], seed.len()),
        dummy_block_state(array![0.0], seed.len()),
        dummy_block_state(
            Array1::zeros(score_prepared.runtime.basis_dim()),
            seed.len(),
        ),
        dummy_block_state(Array1::zeros(link_prepared.runtime.basis_dim()), seed.len()),
    ];

    let cache = family
        .build_exact_eval_cache(&block_states)
        .expect("exact eval cache");
    assert_eq!(cache.slices.marginal.len(), 0);
    assert_eq!(cache.slices.slope.len(), 0);
    assert_eq!(cache.slices.h.as_ref().expect("h slice").start, 0);
    assert_eq!(
        cache.slices.w.as_ref().expect("w slice").start,
        score_prepared.runtime.basis_dim()
    );
    assert_eq!(
        cache.slices.total,
        score_prepared.runtime.basis_dim() + link_prepared.runtime.basis_dim()
    );
    assert_eq!(cache.primary.q, 0);
    assert_eq!(cache.primary.slope, 1);
    assert_eq!(cache.primary.h.as_ref().expect("primary h").start, 2);
    assert_eq!(
        cache.primary.w.as_ref().expect("primary w").start,
        2 + score_prepared.runtime.basis_dim()
    );
}

#[test]
fn score_warp_block_exposes_structural_derivative_lower_bounds() {
    let seed = array![-1.5, -0.5, 0.0, 0.5, 1.5];
    let prepared = build_score_warp_deviation_block_from_seed(
        &seed,
        &DeviationBlockConfig {
            num_internal_knots: 4,
            ..DeviationBlockConfig::default()
        },
    )
    .expect("build score-warp block");
    let score_dim = prepared
        .block
        .initial_beta
        .as_ref()
        .expect("score-warp initial beta")
        .len();
    let family = BernoulliMarginalSlopeFamily {
        jeffreys_armed: true,
        residual: None,
        y: Arc::new(Array1::zeros(seed.len())),
        weights: Arc::new(Array1::ones(seed.len())),
        z: Arc::new(seed.clone()),
        marginal_design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            Array2::zeros((seed.len(), 0)),
        )),
        slope_design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            Array2::zeros((seed.len(), 0)),
        )),
        score_warp: Some(prepared.runtime.clone()),
        ..default_test_family()
    };
    let block_states = vec![
        dummy_block_state(array![0.0], seed.len()),
        dummy_block_state(array![0.0], seed.len()),
        dummy_block_state(Array1::zeros(score_dim), seed.len()),
    ];

    let dummy_spec = dummy_blockspec(score_dim, seed.len());
    let constraints = family
        .block_linear_constraints(&block_states, 2, &dummy_spec)
        .expect("constraint lookup")
        .expect("score-warp constraints");
    assert_eq!(constraints.ncols(), score_dim);
    let constraint_rows = constraints.nrows();
    assert!(
        constraint_rows >= score_dim,
        "anchored score-warp constraints should be expressed in raw derivative-control rows"
    );
    let bounds = Array1::from_iter((0..constraint_rows).map(|row| {
        constraints
            .bound(row)
            .unwrap_or_else(|e| panic!("score-warp constraint bound {row} failed: {e}"))
    }));
    assert_eq!(
        bounds,
        Array1::<f64>::from_elem(
            constraint_rows,
            prepared.runtime.monotonicity_eps() - 1.0
        )
    );
}

#[test]
fn post_update_block_beta_clamps_infeasible_score_warp_step_to_the_feasible_segment() {
    let seed = array![-1.5, -0.5, 0.0, 0.5, 1.5];
    let prepared = build_score_warp_deviation_block_from_seed(
        &seed,
        &DeviationBlockConfig {
            num_internal_knots: 4,
            ..DeviationBlockConfig::default()
        },
    )
    .expect("build score-warp block");
    let score_dim = prepared.block.design.ncols();
    let family = BernoulliMarginalSlopeFamily {
        jeffreys_armed: true,
        residual: None,
        y: Arc::new(Array1::zeros(seed.len())),
        weights: Arc::new(Array1::ones(seed.len())),
        z: Arc::new(seed.clone()),
        marginal_design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            Array2::zeros((seed.len(), 0)),
        )),
        slope_design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
            Array2::zeros((seed.len(), 0)),
        )),
        score_warp: Some(prepared.runtime.clone()),
        ..default_test_family()
    };
    let current = Array1::<f64>::zeros(score_dim);
    let mut proposed = current.clone();
    proposed[0] = -128.0;
    let block_states = vec![
        dummy_block_state(array![0.0], seed.len()),
        dummy_block_state(array![0.0], seed.len()),
        dummy_block_state(current.clone(), seed.len()),
    ];
    let spec = dummy_blockspec(score_dim, seed.len());
    // `post_update_block_beta` does not refuse an infeasible proposal, and it
    // does not "repair" it either: it clamps the accepted update to the last
    // feasible point of the SEGMENT from the certified `current` state toward
    // `proposed` (`project_monotone_feasible_beta`), then re-validates that
    // point against the structural monotonicity rows before returning it. That
    // is a globalization guard on the constrained Newton step, and it is exact
    // at any violation magnitude — there is no principled size threshold above
    // which the same segment clamp would stop being valid, and inventing one
    // would be an arbitrary knob. So the checkable contract is the one asserted
    // here: the returned point is feasible, lies on `current + alpha*(proposed -
    // current)` for a single `alpha` in [0, 1), and is therefore strictly short
    // of the infeasible proposal rather than an unconstrained alteration of it.
    let accepted = family
        .post_update_block_beta(&block_states, 2, &spec, proposed.clone())
        .unwrap_or_else(|e| panic!("feasible-segment clamp should succeed: {e:?}"));
    prepared
        .runtime
        .monotonicity_feasible(&accepted, "post-update accepted beta")
        .expect("the accepted point must satisfy the structural monotone rows");
    let direction = &proposed - &current;
    let alpha = (accepted[0] - current[0]) / direction[0];
    assert!(
        (0.0..1.0).contains(&alpha),
        "clamp must stop strictly short of the infeasible proposal, got alpha={alpha}"
    );
    for j in 0..accepted.len() {
        let on_segment = current[j] + alpha * direction[j];
        assert!(
            (accepted[j] - on_segment).abs() <= 1e-12 * on_segment.abs().max(1.0),
            "coefficient {j} left the segment: accepted={}, current+alpha*d={on_segment}",
            accepted[j]
        );
    }
}

#[test]
fn structural_deviation_runtime_is_c2_at_internal_breakpoints() {
    let seed = array![-1.5, -0.5, 0.0, 0.5, 1.5];
    let prepared = build_score_warp_deviation_block_from_seed(
        &seed,
        &DeviationBlockConfig {
            num_internal_knots: 4,
            ..DeviationBlockConfig::default()
        },
    )
    .expect("structural deviation basis");
    let dim = prepared.block.design.ncols();
    let beta = Array1::from_iter((0..dim).map(|idx| 0.015 * (idx as f64 + 1.0)));
    let n_spans = prepared.runtime.breakpoints().len().saturating_sub(1);
    for span_idx in 1..n_spans {
        let left_cubic = prepared
            .runtime
            .local_cubic_on_span(beta.view(), span_idx - 1)
            .expect("left span cubic");
        let right_cubic = prepared
            .runtime
            .local_cubic_on_span(beta.view(), span_idx)
            .expect("right span cubic");
        let knot = prepared.runtime.breakpoints()[span_idx];
        assert!(
            (left_cubic.evaluate(knot) - right_cubic.evaluate(knot)).abs() <= 1e-10,
            "deviation value should be continuous at breakpoint {span_idx}"
        );
        assert!(
            (left_cubic.first_derivative(knot) - right_cubic.first_derivative(knot)).abs() <= 1e-10,
            "deviation first derivative should be continuous at breakpoint {span_idx}"
        );
        assert!(
            (left_cubic.second_derivative(knot) - right_cubic.second_derivative(knot)).abs()
                <= 1e-10,
            "deviation second derivative should be continuous at breakpoint {span_idx}"
        );
    }
}

#[test]
fn structural_deviation_rejects_noncubic_degree() {
    let seed = array![-1.0, 0.0, 1.0];
    let err = build_score_warp_deviation_block_from_seed(
        &seed,
        &DeviationBlockConfig {
            degree: 4,
            ..DeviationBlockConfig::default()
        },
    )
    .expect_err("structural deviation block should reject non-cubic degree");
    assert!(err.contains("degree must be 3"));
}

#[test]
fn deviation_runtime_replays_exact_training_design() {
    let seed = array![-1.5, -0.5, 0.0, 0.5, 1.5];
    let prepared = build_score_warp_deviation_block_from_seed(
        &seed,
        &DeviationBlockConfig {
            num_internal_knots: 4,
            ..DeviationBlockConfig::default()
        },
    )
    .expect("build deviation block");
    let replayed = prepared
        .runtime
        .design(&seed)
        .expect("replayed design");
    let trained = prepared.block.design.to_dense();
    assert_eq!(replayed.dim(), trained.dim());
    for i in 0..replayed.nrows() {
        for j in 0..replayed.ncols() {
            assert!(
                (replayed[[i, j]] - trained[[i, j]]).abs() <= 1e-10,
                "training-basis replay mismatch at ({i},{j})"
            );
        }
    }
}

#[test]
fn structural_constraints_match_exact_monotonicity_guard() {
    let seed = array![-1.0, 0.0, 1.0, 2.0];
    let prepared =
        build_score_warp_deviation_block_from_seed(&seed, &DeviationBlockConfig::default())
            .expect("build deviation block");
    let constraints = prepared.runtime.structural_monotonicity_constraints();
    let dim = constraints.a.ncols();
    assert_eq!(dim, prepared.runtime.basis_dim());
    assert_eq!(
        constraints.a.nrows(),
        3 * prepared.runtime.breakpoints().len().saturating_sub(1)
    );
    assert_eq!(
        constraints.b,
        Array1::<f64>::from_elem(
            constraints.a.nrows(),
            prepared.runtime.monotonicity_eps() - 1.0
        )
    );
    let feasible = Array1::<f64>::zeros(dim);
    prepared
        .runtime
        .monotonicity_feasible(&feasible, "feasible structural beta")
        .expect("zero deviation should be feasible");
    let d1_design = prepared
        .runtime
        .first_derivative_design(&seed)
        .expect("derivative design");
    let row_idx = (0..d1_design.nrows())
        .find(|&idx| d1_design.row(idx).dot(&d1_design.row(idx)) > 0.0)
        .expect("derivative design should include a nonzero row");
    let derivative_row = d1_design.row(row_idx).to_owned();
    let row_norm_sq = derivative_row.dot(&derivative_row);
    let infeasible = derivative_row.mapv(|value| -2.0 * value / row_norm_sq);
    assert!(
        prepared
            .runtime
            .monotonicity_feasible(&infeasible, "infeasible structural beta")
            .is_err()
    );
}

#[test]
fn structural_constraints_are_quadratic_derivative_bernstein_controls() {
    let seed = array![-1.5, -0.5, 0.0, 0.5, 1.5];
    let prepared = build_score_warp_deviation_block_from_seed(
        &seed,
        &DeviationBlockConfig {
            num_internal_knots: 4,
            ..DeviationBlockConfig::default()
        },
    )
    .expect("build deviation block");
    let constraints = prepared.runtime.structural_monotonicity_constraints();
    let beta = Array1::from_iter((0..prepared.runtime.basis_dim()).map(|idx| {
        let centered = idx as f64 - 0.5 * (prepared.runtime.basis_dim() as f64 - 1.0);
        0.025 * centered
    }));
    let controls = constraints.a.dot(&beta);
    let n_spans = prepared.runtime.breakpoints().len().saturating_sub(1);
    for span_idx in 0..n_spans {
        let cubic = prepared
            .runtime
            .local_cubic_on_span(beta.view(), span_idx)
            .expect("local cubic");
        let left = cubic.left;
        let right = cubic.right;
        let mid = 0.5 * (left + right);
        let b0 = controls[3 * span_idx];
        let b1 = controls[3 * span_idx + 1];
        let b2 = controls[3 * span_idx + 2];
        assert!(
            (b0 - cubic.first_derivative(left)).abs() <= 1e-10,
            "left Bernstein control should equal derivative at span start"
        );
        assert!(
            (b2 - cubic.first_derivative(right)).abs() <= 1e-10,
            "right Bernstein control should equal derivative at span end"
        );
        let midpoint_from_bernstein = 0.25 * b0 + 0.5 * b1 + 0.25 * b2;
        assert!(
            (midpoint_from_bernstein - cubic.first_derivative(mid)).abs() <= 1e-10,
            "quadratic Bernstein controls should reconstruct derivative at span midpoint"
        );
    }
}

#[test]
fn deviation_penalties_are_integrated_function_penalties() {
    let seed = array![-1.5, -0.5, 0.0, 0.5, 1.5];
    let prepared = build_score_warp_deviation_block_from_seed(
        &seed,
        &DeviationBlockConfig {
            num_internal_knots: 4,
            penalty_order: 2,
            penalty_orders: vec![1, 2, 3],
            double_penalty: true,
            ..DeviationBlockConfig::default()
        },
    )
    .expect("build deviation block");

    let expected_orders = [1, 2, 3, 0];
    assert_eq!(prepared.block.penalties.len(), expected_orders.len());

    for ((penalty, &nullity), &order) in prepared
        .block
        .penalties
        .iter()
        .zip(prepared.block.nullspace_dims.iter())
        .zip(expected_orders.iter())
    {
        let gam_solve::estimate::PenaltySpec::Dense(actual) = penalty else {
            panic!("deviation penalties should be dense local Gram matrices");
        };
        let (expected, expected_nullity) = prepared
            .runtime
            .integrated_derivative_penalty_with_nullity(order)
            .expect("integrated function penalty");
        assert_eq!(nullity, expected_nullity);
        assert_eq!(actual.dim(), expected.dim());
        for i in 0..actual.nrows() {
            for j in 0..actual.ncols() {
                assert!(
                    (actual[[i, j]] - expected[[i, j]]).abs() <= 1e-10,
                    "penalty order {order} mismatch at ({i},{j}): got {}, expected {}",
                    actual[[i, j]],
                    expected[[i, j]]
                );
            }
        }
    }

    let gam_solve::estimate::PenaltySpec::Dense(l2_penalty) = &prepared.block.penalties[1] else {
        panic!("deviation double penalty should be dense");
    };
    let mut max_identity_diff = 0.0_f64;
    for i in 0..l2_penalty.nrows() {
        for j in 0..l2_penalty.ncols() {
            let identity = if i == j { 1.0 } else { 0.0 };
            max_identity_diff = max_identity_diff.max((l2_penalty[[i, j]] - identity).abs());
        }
    }
    assert!(
        max_identity_diff > 1e-6,
        "deviation double penalty must be integrated L2, not coefficient identity"
    );
}

#[test]
fn basis_span_cubic_reconstructs_basis_column_exactly() {
    let seed = array![-1.5, -0.5, 0.0, 0.5, 1.5];
    let prepared = build_score_warp_deviation_block_from_seed(
        &seed,
        &DeviationBlockConfig {
            num_internal_knots: 4,
            ..DeviationBlockConfig::default()
        },
    )
    .expect("build deviation block");
    let basis_idx = 0usize;
    let support_left = prepared.runtime.breakpoints()[0];
    let support_right = prepared.runtime.breakpoints()[prepared.runtime.breakpoints().len() - 1];
    let cubic = prepared
        .runtime
        .basis_span_cubic(0, basis_idx)
        .expect("basis span cubic");
    let x_eval = array![cubic.left, 0.5 * (cubic.left + cubic.right), cubic.right];
    let design = prepared
        .runtime
        .design(&x_eval)
        .expect("basis design");
    let d1 = prepared
        .runtime
        .first_derivative_design(&x_eval)
        .expect("basis d1 design");
    for i in 0..x_eval.len() {
        let x = x_eval[i];
        assert!((cubic.evaluate(x) - design[[i, basis_idx]]).abs() < 1e-10);
        assert!((cubic.first_derivative(x) - d1[[i, basis_idx]]).abs() < 1e-10);
        let selected = prepared
            .runtime
            .basis_cubic_at(basis_idx, x)
            .expect("basis cubic at x");
        if x < support_left || x > support_right {
            // Strictly outside support: tail saturation.
            assert!(selected.c1.abs() < 1e-12);
            assert!(selected.c2.abs() < 1e-12);
            assert!(selected.c3.abs() < 1e-12);
            assert!((selected.evaluate(x) - design[[i, basis_idx]]).abs() < 1e-10);
        } else {
            let expected_span_idx = 0;
            let expected_cubic = prepared
                .runtime
                .basis_span_cubic(expected_span_idx, basis_idx)
                .expect("expected basis span cubic");
            assert_eq!(selected, expected_cubic);
        }
    }
}

#[test]
fn deviation_runtime_saturates_outside_support() {
    let seed = array![-1.5, -0.5, 0.0, 0.5, 1.5];
    let prepared = build_score_warp_deviation_block_from_seed(
        &seed,
        &DeviationBlockConfig {
            num_internal_knots: 4,
            ..DeviationBlockConfig::default()
        },
    )
    .expect("build deviation block");
    let dim = prepared.block.design.ncols();
    let beta = Array1::from_iter((0..dim).map(|idx| 0.02 * (idx as f64 + 1.0)));
    let left = prepared.runtime.breakpoints()[0];
    let right = prepared.runtime.breakpoints()[prepared.runtime.breakpoints().len() - 1];

    let left_tail_near = prepared
        .runtime
        .local_cubic_at(beta.view(), left - 0.25)
        .expect("left tail");
    let left_tail_far = prepared
        .runtime
        .local_cubic_at(beta.view(), left - 3.0)
        .expect("left far tail");
    let right_tail_near = prepared
        .runtime
        .local_cubic_at(beta.view(), right + 0.25)
        .expect("right tail");
    let right_tail_far = prepared
        .runtime
        .local_cubic_at(beta.view(), right + 3.0)
        .expect("right far tail");

    for cubic in [
        left_tail_near,
        left_tail_far,
        right_tail_near,
        right_tail_far,
    ] {
        assert!(cubic.c1.abs() < 1e-12);
        assert!(cubic.c2.abs() < 1e-12);
        assert!(cubic.c3.abs() < 1e-12);
    }
    assert!((left_tail_near.c0 - left_tail_far.c0).abs() < 1e-12);
    assert!((right_tail_near.c0 - right_tail_far.c0).abs() < 1e-12);
}

#[test]
fn deviation_runtime_replays_the_exact_training_basis() {
    let seed = array![-2.0, -1.0, -0.25, 0.25, 1.0, 2.0];
    let prepared = build_score_warp_deviation_block_from_seed(
        &seed,
        &DeviationBlockConfig {
            num_internal_knots: 4,
            ..DeviationBlockConfig::default()
        },
    )
    .expect("build deviation block");

    let replayed = prepared
        .runtime
        .design(&seed)
        .expect("replay anchored deviation design");
    let trained = prepared.block.design.to_dense();
    assert_eq!(replayed.dim(), trained.dim());
    for i in 0..replayed.nrows() {
        for j in 0..replayed.ncols() {
            assert!(
                (replayed[[i, j]] - trained[[i, j]]).abs() <= 1e-10,
                "replayed anchored deviation design mismatch at ({i},{j})"
            );
        }
    }
}

#[test]
fn local_cubic_global_transform_reconstructs_same_function() {
    let cubic = exact_kernel::LocalSpanCubic {
        left: -1.3,
        right: 0.7,
        c0: 0.4,
        c1: -0.2,
        c2: 0.15,
        c3: -0.05,
    };
    let (g0, g1, g2, g3) = exact_global_cubic_from_local(LocalSpanCubic {
        left: cubic.left,
        right: cubic.right,
        c0: cubic.c0,
        c1: cubic.c1,
        c2: cubic.c2,
        c3: cubic.c3,
    });
    for &x in &[-1.3, -0.8, -0.1, 0.5, 0.7] {
        let direct = cubic.evaluate(x);
        let global = g0 + g1 * x + g2 * x * x + g3 * x * x * x;
        assert!(
            (direct - global).abs() < 1e-12,
            "global cubic transform should preserve the span polynomial at x={x}"
        );
    }
}

#[test]
fn denested_branch_selection_classifies_exact_polynomial_classes() {
    // `branch_cell` selects the EXACT polynomial class of the cell: it tests
    // `c2 == 0.0` and `c3 == 0.0` against zero, not against a relative band.
    // These are polynomial classes, not approximation bands — a cell with
    // `c3 = 1e-13` genuinely is a cubic, and its conditioning is handled inside
    // the evaluator rather than by erasing the term at classification time. This
    // fixture previously offered `c2 = 1e-13, c3 = -1e-13` as "affine" and
    // `c3 = 1e-13` as "quartic", i.e. it asserted a tolerance-band classifier;
    // under the exact contract both of those cells are Sextic, which is what the
    // affine arm reported. The negligible coefficients are now exact zeros, so
    // each arm names the class its own coefficients actually have.
    let affine = ExactDenestedCubicCell {
        left: -1.0,
        right: 1.0,
        c0: 0.2,
        c1: -0.4,
        c2: 0.0,
        c3: 0.0,
    };
    let quartic = ExactDenestedCubicCell {
        c2: 2e-4,
        c3: 0.0,
        ..affine
    };
    let sextic = ExactDenestedCubicCell {
        c2: 2e-4,
        c3: 5e-3,
        ..affine
    };
    assert_eq!(
        branch_exact_cell(affine).expect("affine branch"),
        ExactCellBranchShared::Affine
    );
    assert_eq!(
        branch_exact_cell(quartic)
            .expect("quartic branch"),
        ExactCellBranchShared::Quartic
    );
    assert_eq!(
        branch_exact_cell(sextic).expect("sextic branch"),
        ExactCellBranchShared::Sextic
    );
}

#[test]
fn denested_cell_coefficient_partials_match_finite_differences() {
    let score_span = exact_kernel::LocalSpanCubic {
        left: -0.75,
        right: 0.25,
        c0: 0.08,
        c1: -0.03,
        c2: 0.02,
        c3: -0.01,
    };
    let link_span = exact_kernel::LocalSpanCubic {
        left: -0.6,
        right: 0.9,
        c0: -0.05,
        c1: 0.04,
        c2: -0.02,
        c3: 0.015,
    };
    let a = 0.3;
    let b = -0.7;
    let eps = 1e-6;

    let coeffs = |aa: f64, bb: f64| {
        let (h0, h1, h2, h3) = exact_global_cubic_from_local(LocalSpanCubic {
            left: score_span.left,
            right: score_span.right,
            c0: score_span.c0,
            c1: score_span.c1,
            c2: score_span.c2,
            c3: score_span.c3,
        });
        let (d0, d1, d2, d3) = exact_transformed_link_cubic(
            LocalSpanCubic {
                left: link_span.left,
                right: link_span.right,
                c0: link_span.c0,
                c1: link_span.c1,
                c2: link_span.c2,
                c3: link_span.c3,
            },
            aa,
            bb,
        );
        [
            aa + bb * h0 + d0,
            bb + bb * h1 + d1,
            bb * h2 + d2,
            bb * h3 + d3,
        ]
    };
    let (dc_da, dc_db) = exact_denested_cell_coefficient_partials(
        LocalSpanCubic {
            left: score_span.left,
            right: score_span.right,
            c0: score_span.c0,
            c1: score_span.c1,
            c2: score_span.c2,
            c3: score_span.c3,
        },
        LocalSpanCubic {
            left: link_span.left,
            right: link_span.right,
            c0: link_span.c0,
            c1: link_span.c1,
            c2: link_span.c2,
            c3: link_span.c3,
        },
        a,
        b,
    );
    let plus_a = coeffs(a + eps, b);
    let minus_a = coeffs(a - eps, b);
    let plus_b = coeffs(a, b + eps);
    let minus_b = coeffs(a, b - eps);
    for j in 0..4 {
        let fd_a = (plus_a[j] - minus_a[j]) / (2.0 * eps);
        let fd_b = (plus_b[j] - minus_b[j]) / (2.0 * eps);
        assert!(
            (dc_da[j] - fd_a).abs() < 1e-6,
            "dc/da mismatch at coefficient {j}: analytic={}, fd={fd_a}",
            dc_da[j]
        );
        assert!(
            (dc_db[j] - fd_b).abs() < 1e-6,
            "dc/db mismatch at coefficient {j}: analytic={}, fd={fd_b}",
            dc_db[j]
        );
    }
}

#[test]
fn observed_denested_partials_include_third_a_derivative_for_piecewise_cubic_link() {
    let z = array![-0.8, 0.2, 1.1];
    let link_seed = array![-2.0, -0.5, 0.0, 0.5, 2.0];
    let link_prepared = build_test_link_deviation_block_from_seed(
        &link_seed,
        &DeviationBlockConfig {
            num_internal_knots: 4,
            ..DeviationBlockConfig::default()
        },
    )
    .expect("link block");
    // Not linear in the column index: on uniform simple-ended ramps a linear
    // coefficient sequence reproduces a quadratic `w`, whose `w'''` is zero.
    let beta_w = Array1::from_iter(
        (0..link_prepared.block.design.ncols())
            .map(|idx| 0.01 * (1.5 + (1.7 * idx as f64).sin())),
    );
    let family =
        BernoulliMarginalSlopeFamily {
            jeffreys_armed: true,
            residual: None,
            y: Arc::new(array![0.0, 1.0, 1.0]),
            weights: Arc::new(array![1.0, 0.7, 1.3]),
            z: Arc::new(z.clone()),
            marginal_design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                array![[1.0], [1.0], [1.0]],
            )),
            slope_design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                array![[1.0], [1.0], [1.0]],
            )),
            link_dev: Some(link_prepared.runtime.clone()),
            ..default_test_family()
        };

    let a = 0.35;
    let b = 0.6;
    let row = 1usize;
    let obs = family
        .observed_denested_cell_partials(row, a, b, None, Some(&beta_w))
        .expect("observed denested partials");
    let u_obs = a + b * z[row];
    let link_span = link_prepared
        .runtime
        .local_cubic_at(beta_w.view(), u_obs)
        .expect("local cubic at observed point");
    let expected_daaa = exact_kernel::denested_cell_third_partials(link_span).0;

    assert_eq!(obs.dc_daaa, expected_daaa);
    assert!(
        eval_coeff4_at(&obs.dc_daaa, z[row]).abs() > 1e-12,
        "piecewise-cubic link spans should contribute a third a-derivative"
    );
}

#[test]
fn pooled_probit_baseline_matches_expanded_integer_weight_fit() {
    let y = array![0.0, 1.0, 0.0, 1.0];
    let z = array![-1.5, -0.2, 0.4, 1.4];
    let weights = array![25.0, 2.0, 1.0, 20.0];
    let (y_expanded, z_expanded) = expand_integer_weight_rows(&y, &z, &weights);
    // The Jeffreys prior's information `Σ wᵢ ω(ηᵢ) xᵢxᵢᵀ` is weighted like the
    // likelihood, so the armed pilot is weight-consistent too.
    for armed in [false, true] {
        let weighted = pooled_probit_baseline(&y, &z, &weights, armed)
            .unwrap_or_else(|e| panic!("weighted baseline (armed={armed}) failed: {e:?}"));
        let unweighted = pooled_probit_baseline(&y, &z, &Array1::ones(y.len()), armed)
            .unwrap_or_else(|e| panic!("unweighted baseline (armed={armed}) failed: {e:?}"));
        let expanded = pooled_probit_baseline(
            &y_expanded,
            &z_expanded,
            &Array1::ones(y_expanded.len()),
            armed,
        )
        .unwrap_or_else(|e| panic!("expanded baseline (armed={armed}) failed: {e:?}"));

        assert!(
            pair_distance(expanded, unweighted) > 1e-2,
            "test data should distinguish weighted from unweighted seeding (armed={armed})"
        );
        assert!(
            pair_distance(weighted, expanded) < 1e-8,
            "weighted pilot baseline should match the expanded integer-weight fit (armed={armed})"
        );
    }
}

#[test]
fn validate_spec_rejects_nonfinite_or_negative_weights() {
    let data = Array2::<f64>::zeros((3, 0));
    let y = array![0.0, 1.0, 0.0];
    let z = array![-1.0, 0.0, 1.0];

    let err = validate_spec(
        data.view(),
        &base_spec(y.clone(), array![1.0, f64::NAN, 1.0], z.clone()),
    )
    .expect_err("non-finite weights should be rejected");
    assert!(err.contains("finite non-negative weights"));

    let err = validate_spec(data.view(), &base_spec(y, array![1.0, -0.5, 1.0], z))
        .expect_err("negative weights should be rejected");
    assert!(err.contains("finite non-negative weights"));
}

#[test]
fn validate_spec_admits_only_exact_binary_outcomes() {
    let data = Array2::<f64>::zeros((3, 0));
    let weights = array![1.0, 1.0, 1.0];
    let z = array![-1.0, 0.0, 1.0];
    // A value one part in 1e12 from an outcome is not an outcome: the likelihood
    // would read the value it carries, not the outcome it is near.
    for near_outcome in [1.0e-12, 1.0 - 1.0e-12] {
        let err = validate_spec(
            data.view(),
            &base_spec(array![0.0, near_outcome, 1.0], weights.clone(), z.clone()),
        )
        .expect_err("a response near but not at an outcome should be rejected");
        assert!(err.contains("binary y in {0,1}"), "{err}");
    }
    // Non-vacuity: exact outcomes, including a negative zero, are admitted.
    validate_spec(data.view(), &base_spec(array![0.0, 1.0, -0.0], weights, z))
        .unwrap_or_else(|e| panic!("exact binary outcomes should be admitted: {e}"));
}

#[test]
fn validate_spec_rejects_nonfinite_z_values() {
    let data = Array2::<f64>::zeros((3, 0));
    let err = validate_spec(
        data.view(),
        &base_spec(
            array![0.0, 1.0, 0.0],
            array![1.0, 1.0, 1.0],
            array![-1.0, f64::INFINITY, 1.0],
        ),
    )
    .expect_err("non-finite z should be rejected");
    assert!(err.contains("finite z values"));
}

#[test]
fn validate_spec_accepts_learnable_gaussian_shift_sigma() {
    let data = Array2::<f64>::zeros((3, 0));
    let mut spec = base_spec(
        array![0.0, 1.0, 0.0],
        array![1.0, 1.0, 1.0],
        array![-1.0, 0.0, 1.0],
    );
    spec.frailty = FrailtySpec::GaussianShift {
        scale: FrailtyScale::Learned { initial_sigma: 0.5 },
    };

    validate_spec(data.view(), &spec).expect("learnable GaussianShift sigma should validate");
}

#[test]
fn signed_probit_helpers_handle_nonfinite_boundaries_explicitly() {
    let (logcdf_pos, lambda_pos) = signed_probit_logcdf_and_mills_ratio(f64::INFINITY);
    assert_eq!(logcdf_pos, 0.0);
    assert_eq!(lambda_pos, 0.0);

    let (logcdf_neg, lambda_neg) = signed_probit_logcdf_and_mills_ratio(f64::NEG_INFINITY);
    assert_eq!(logcdf_neg, f64::NEG_INFINITY);
    assert_eq!(lambda_neg, f64::INFINITY);

    let (logcdf_nan, lambda_nan) = signed_probit_logcdf_and_mills_ratio(f64::NAN);
    assert!(logcdf_nan.is_nan());
    assert!(lambda_nan.is_nan());
}

#[test]
fn signed_probit_exact_derivative_helper_rejects_invalid_nonfinite_margins() {
    assert_eq!(
        signed_probit_neglog_derivatives_up_to_fourth(f64::INFINITY, 2.5)
            .expect("+inf should use the zero tail"),
        (0.0, 0.0, 0.0, 0.0)
    );

    let neg_inf_err = signed_probit_neglog_derivatives_up_to_fourth(f64::NEG_INFINITY, 2.5)
        .expect_err("-inf should be rejected in the exact derivative path");
    assert!(neg_inf_err.contains("non-finite signed margin"));

    let nan_err = signed_probit_neglog_derivatives_up_to_fourth(f64::NAN, 2.5)
        .expect_err("NaN should be rejected in the exact derivative path");
    assert!(nan_err.contains("non-finite signed margin"));
}

#[test]
fn unary_neglog_phi_preserves_negative_infinity_and_nan_boundaries() {
    assert_eq!(
        unary_derivatives_neglog_phi(f64::INFINITY, 1.75),
        [0.0, 0.0, 0.0, 0.0, 0.0]
    );
    assert_eq!(
        unary_derivatives_neglog_phi(f64::NEG_INFINITY, 1.75),
        [f64::INFINITY, f64::NEG_INFINITY, 1.75, 0.0, 0.0]
    );
    let nan_terms = unary_derivatives_neglog_phi(f64::NAN, 1.75);
    assert!(nan_terms.iter().all(|value| value.is_nan()));
}

#[test]
fn flexible_family_routes_outer_derivatives_by_scale() {
    let seed = array![-1.0, 0.0, 1.0];
    let score_prepared = build_score_warp_deviation_block_from_seed(
        &seed,
        &DeviationBlockConfig {
            num_internal_knots: 3,
            ..DeviationBlockConfig::default()
        },
    )
    .expect("score warp block");
    let family =
        BernoulliMarginalSlopeFamily {
            jeffreys_armed: true,
            residual: None,
            y: Arc::new(array![0.0, 1.0, 0.0]),
            weights: Arc::new(Array1::ones(3)),
            z: Arc::new(seed.clone()),
            marginal_design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                array![[1.0], [1.0], [1.0]],
            )),
            slope_design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                array![[1.0], [1.0], [1.0]],
            )),
            score_warp: Some(score_prepared.runtime.clone()),
            ..default_test_family()
        };
    let specs = vec![
        dummy_blockspec(1, 3),
        dummy_blockspec(1, 3),
        dummy_blockspec(2, 3),
    ];
    // Flex (`score_warp` active) now advertises the EXACT profiled outer θ-HVP:
    // `outer_hyper_hessian_hvp_available` returns true when the realized specs
    // match the family row count, and `exact_outer_derivative_order` falls
    // through to the HVP-aware order (`Second`) instead of demoting flex to a
    // first-order BFGS outer loop. The operator is the matrix-free exact
    // analytic θ-HVP assembled from the family's directional-derivative kernels,
    // so the REML optimum is unchanged; only the outer optimizer geometry
    // (ARC / exact Newton instead of BFGS) improves.
    assert!(family.outer_hyper_hessian_hvp_available(&specs));
    assert_eq!(
        family.exact_outer_derivative_order(&specs, &BlockwiseFitOptions::default()),
        ExactOuterDerivativeOrder::Second
    );
    assert!(family.exact_newton_joint_psi_workspace_for_first_order_terms());

    let n_large = 50_000;
    let mut large_flex_family = family.clone();
    large_flex_family.y = Arc::new(Array1::zeros(n_large));
    large_flex_family.weights = Arc::new(Array1::ones(n_large));
    large_flex_family.z = Arc::new(Array1::zeros(n_large));
    let large_flex_specs = vec![
        dummy_blockspec(1, n_large),
        dummy_blockspec(1, n_large),
        dummy_blockspec(2, n_large),
    ];
    // Large-scale flex keeps the matrix-free θ-HVP operator and the second-order
    // derivative order, and declares the outer Hessian at every scale. BMS arms a
    // Jeffreys term, whose exact outer curvature needs the family's third
    // information derivative; a standard-normal flex row serves it through the
    // hand cell-moment kernel (#2901), so the declaration does not depend on n.
    assert!(large_flex_family.outer_hyper_hessian_hvp_available(&large_flex_specs));
    assert_eq!(
        large_flex_family
            .exact_outer_derivative_order(&large_flex_specs, &BlockwiseFitOptions::default()),
        ExactOuterDerivativeOrder::Second
    );
    assert!(large_flex_family.jeffreys_third_information_derivative().is_some());
    let (large_flex_gradient, large_flex_hessian) = custom_family_outer_derivatives(
        &large_flex_family,
        &large_flex_specs,
        &BlockwiseFitOptions::default(),
    );
    assert_eq!(large_flex_gradient, gam_problem::Derivative::Analytic);
    assert_eq!(large_flex_hessian, gam_problem::DeclaredHessianForm::Either);

    let mut large_rigid_family = large_flex_family.clone();
    large_rigid_family.score_warp = None;
    let large_rigid_specs = vec![dummy_blockspec(1, n_large), dummy_blockspec(1, n_large)];
    assert_eq!(
        large_rigid_family
            .exact_outer_derivative_order(&large_rigid_specs, &BlockwiseFitOptions::default()),
        ExactOuterDerivativeOrder::Second
    );
}

#[test]
fn bms_advertises_exact_outer_hvp_and_plans_arc_outer_newton() {
    // Regression for the BMS outer-loop lever: the Bernoulli-marginal-slope
    // family used to report `outer_hvp_available=false` (trait default), which
    // forced the outer ρ-optimization onto BFGS — several outer iterations,
    // each a Value + ValueAndGradient + multiple StrongWolfe line-search
    // probes, every probe a full inner re-solve. BMS now mirrors its survival
    // twin and advertises the EXACT matrix-free profiled outer θ-HVP, lifting
    // the outer-derivative order to `Second` so the planner selects ARC /
    // exact outer Newton and converges the outer loop in ≤ a couple of iters.
    //
    // The advertised operator is the exact analytic θ-HVP assembled from the
    // family's `exact_newton_joint_hessian_directional_derivative` /
    // `...second_directional_derivative` / `exact_newton_joint_psi_terms`
    // kernels by the generic custom-family joint-hyper assembler — never a
    // finite-difference or quasi-Newton surrogate — so the REML/LAML optimum
    // is bit-identical to the first-order path.
    use gam_problem::{DeclaredHessianForm, Derivative};
    use gam_solve::rho_optimizer::{OuterCapability, Solver, plan};

    let arc_plan = |hessian: DeclaredHessianForm, n_params: usize, psi_dim: usize| {
        // `(Analytic, Either)` is matched as `(Analytic, Analytic)` by the
        // planner's `declared_hessian_for_planning`, which is the FIRST match
        // arm — so it routes to ARC regardless of EFS/HybridEfs eligibility
        // (the flex case carries ψ coords and would otherwise reach HybridEfs).
        let cap = OuterCapability {
            gradient: Derivative::Analytic,
            hessian,
            n_params,
            psi_dim,
            fixed_point_available: true,
            barrier_config: None,
            prefer_gradient_only: false,
            disable_fixed_point: false,
        };
        plan(&cap).solver
    };

    // Rigid two-block path (no ψ coords).
    let rigid_family = make_rigid_test_family(64);
    let rigid_specs = vec![dummy_blockspec(1, 64), dummy_blockspec(1, 64)];
    assert!(rigid_family.outer_hyper_hessian_hvp_available(&rigid_specs));
    assert_eq!(
        rigid_family.exact_outer_derivative_order(&rigid_specs, &BlockwiseFitOptions::default()),
        ExactOuterDerivativeOrder::Second
    );
    let (rigid_gradient, rigid_hessian) = custom_family_outer_derivatives(
        &rigid_family,
        &rigid_specs,
        &BlockwiseFitOptions::default(),
    );
    assert_eq!(rigid_gradient, Derivative::Analytic);
    assert_eq!(rigid_hessian, DeclaredHessianForm::Either);
    assert_eq!(arc_plan(rigid_hessian, rigid_specs.len(), 0), Solver::Arc);

    // Flex path (score-warp deviation block adds ψ coords). It advertises the exact
    // θ-HVP, the second-order derivative order and the outer Hessian: an armed
    // Jeffreys term's exact curvature needs the third information derivative, which
    // a standard-normal flex row serves through the hand cell-moment kernel
    // (#2901). With the Hessian declared, the ψ-bearing flex problem plans ARC.
    let seed = array![-1.0, 0.0, 1.0];
    let score_prepared = build_score_warp_deviation_block_from_seed(
        &seed,
        &DeviationBlockConfig {
            num_internal_knots: 3,
            ..DeviationBlockConfig::default()
        },
    )
    .expect("score warp block");
    let flex_family = BernoulliMarginalSlopeFamily {
        jeffreys_armed: true,
        residual: None,
        y: Arc::new(array![0.0, 1.0, 0.0]),
        weights: Arc::new(Array1::ones(3)),
        z: Arc::new(seed.clone()),
        marginal_design: dense_design(array![[1.0], [1.0], [1.0]]),
        slope_design: dense_design(array![[1.0], [1.0], [1.0]]),
        score_warp: Some(score_prepared.runtime.clone()),
        ..default_test_family()
    };
    let flex_specs = vec![
        dummy_blockspec(1, 3),
        dummy_blockspec(1, 3),
        dummy_blockspec(2, 3),
    ];
    assert!(flex_family.outer_hyper_hessian_hvp_available(&flex_specs));
    assert_eq!(
        flex_family.exact_outer_derivative_order(&flex_specs, &BlockwiseFitOptions::default()),
        ExactOuterDerivativeOrder::Second
    );
    assert!(flex_family.jeffreys_third_information_derivative().is_some());
    let (flex_gradient, flex_hessian) =
        custom_family_outer_derivatives(&flex_family, &flex_specs, &BlockwiseFitOptions::default());
    assert_eq!(flex_gradient, Derivative::Analytic);
    assert_eq!(flex_hessian, DeclaredHessianForm::Either);
    assert_eq!(arc_plan(flex_hessian, flex_specs.len(), 1), Solver::Arc);
}

#[test]
fn rigid_fast_path_matches_the_exact_row_derivatives() {
    let family = test_family_with_intercept_designs(array![1.0], array![1.2], array![0.3]);
    let states = vec![scalar_block_state(0.4, 1), scalar_block_state(0.7, 1)];
    let eval = family.evaluate(&states).expect("rigid family evaluation");
    let cache = family
        .build_exact_eval_cache(&states)
        .expect("rigid exact eval cache");
    let context = family
        .build_row_exact_context(0, &states, None)
        .expect("rigid row context");
    let (_, gradient, hessian) = family
        .compute_row_primary_gradient_hessian(0, &states, &cache.primary, &context)
        .expect("rigid exact row derivatives");
    assert_eq!(eval.blockworking_sets.len(), 2);
    for (block, working_set) in eval.blockworking_sets.iter().enumerate() {
        let BlockWorkingSet::ExactNewton {
            gradient: score,
            hessian: SymmetricMatrix::Dense(curvature),
        } = working_set
        else {
            panic!("block {block} should be exact Newton with a dense Hessian");
        };
        let expected =
            BernoulliMarginalSlopeFamily::exact_newton_score_component_from_objective_gradient(
                gradient[block],
            );
        assert!((score[0] - expected).abs() < 1e-10, "block {block}: {score} {expected}");
        assert!(
            (curvature[[0, 0]] - hessian[[block, block]]).abs() < 1e-10,
            "block {block}: {curvature} {hessian}"
        );
    }
}

#[test]
fn flex_row_hessian_is_finite_and_symmetric_in_every_layout() {
    for (label, score_warp, link_dev, intercepts) in FLEX_LAYOUTS {
        let (family, states) = flex_layout(score_warp, link_dev, intercepts);
        let slices = block_slices(&family);
        let primary = primary_slices(&slices);
        assert_eq!((slices.h.is_some(), slices.w.is_some()), (score_warp, link_dev), "{label}");
        assert_eq!((primary.h.is_some(), primary.w.is_some()), (score_warp, link_dev), "{label}");
        let deviations: usize = states[2..].iter().map(|state| state.beta.len()).sum();
        assert_eq!(primary.total, 2 + deviations, "{label}");
        for row in 0..family.z.len() {
            let context = family
                .build_row_exact_context(row, &states, None)
                .expect("row context");
            let (_, gradient, hessian) = family
                .compute_row_primary_gradient_hessian(row, &states, &primary, &context)
                .expect("row gradient and Hessian");
            assert_eq!(gradient.len(), primary.total, "{label}, row {row}");
            assert_eq!(hessian.dim(), (primary.total, primary.total), "{label}, row {row}");
            assert!(gradient.iter().all(|value| value.is_finite()), "{label}, row {row}");
            assert!(
                hessian
                    .indexed_iter()
                    .all(|((a, b), value)| (value - hessian[[b, a]]).abs() < 1e-10),
                "{label}, row {row}: {hessian}"
            );
        }
    }
}

/// The third and fourth derivatives, both summed over the data in the
/// coefficients and row by row in the primaries.
#[test]
fn flex_contractions_are_symmetric_and_multilinear_in_every_layout() {
    // Leading entries in the marginal, slope, score-warp and link blocks.
    const DIRECTIONS: [[[f64; 2]; 4]; 3] = [
        [[0.7, 0.0], [-0.2, 0.0], [0.1, -0.05], [0.08, 0.0]],
        [[-0.4, 0.0], [0.3, 0.0], [-0.03, 0.0], [0.06, -0.02]],
        [[0.11, 0.0], [-0.09, 0.0], [0.04, 0.0], [-0.05, 0.0]],
    ];
    let directions = |total: usize, blocks: [std::ops::Range<usize>; 4]| {
        DIRECTIONS.map(|entries| {
            let mut direction = Array1::zeros(total);
            for (block, values) in blocks.iter().zip(entries) {
                for (at, value) in block.clone().zip(values) {
                    direction[at] = value;
                }
            }
            direction
        })
    };
    for (label, score_warp, link_dev, intercepts) in FLEX_LAYOUTS {
        let (family, states) = flex_layout(score_warp, link_dev, intercepts);
        let slices = block_slices(&family);
        let summed = assert_contractions_are_multilinear(
            label,
            &directions(
                slices.total,
                [
                    slices.marginal.clone(),
                    slices.slope.clone(),
                    slices.h.clone().unwrap_or_default(),
                    slices.w.clone().unwrap_or_default(),
                ],
            ),
            |u| {
                family
                    .exact_newton_joint_hessian_directional_derivative(&states, u)
                    .expect("third derivative")
                    .expect("third derivative matrix")
            },
            |u, v| {
                family
                    .exact_newton_joint_hessiansecond_directional_derivative(&states, u, v)
                    .expect("fourth derivative")
                    .expect("fourth derivative matrix")
            },
        );
        // At a zero slope the score warp enters the likelihood only through the
        // slope direction, which an empty design cannot express.
        assert!(
            !intercepts || (summed.0 > 1e-10 && summed.1 > 1e-10),
            "{label}: the derivatives vanish, {summed:?}"
        );

        let cache = family.build_exact_eval_cache(&states).expect("exact eval cache");
        let primary = &cache.primary;
        let along = directions(
            primary.total,
            [
                primary.q..primary.q + 1,
                primary.slope..primary.slope + 1,
                primary.h.clone().unwrap_or_default(),
                primary.w.clone().unwrap_or_default(),
            ],
        );
        let mut largest = (0.0_f64, 0.0_f64);
        for row in 0..family.z.len() {
            let context = family
                .build_row_exact_context(row, &states, None)
                .expect("row context");
            let (third, fourth) = assert_contractions_are_multilinear(
                &format!("{label}, row {row}"),
                &along,
                |u| {
                    family
                        .row_primary_third_contracted(row, &states, &cache, &context, u)
                        .expect("row third derivative")
                },
                |u, v| {
                    family
                        .row_primary_fourth_contracted(row, &states, &cache, &context, u, v)
                        .expect("row fourth derivative")
                },
            );
            largest = (largest.0.max(third), largest.1.max(fourth));
        }
        assert!(
            largest.0 > 1e-10 && largest.1 > 1e-10,
            "{label}: the row derivatives vanish, {largest:?}"
        );
    }
}

#[test]
fn flex_block_gradients_match_loglik_finite_differences() {
    for (label, score_warp, link_dev, intercepts) in FLEX_LAYOUTS {
        if !intercepts {
            continue;
        }
        let (family, states) = flex_layout(score_warp, link_dev, intercepts);
        let eval = family.evaluate(&states).expect("family evaluation");
        assert_eq!(eval.blockworking_sets.len(), states.len(), "{label}");
        for (block, working_set) in eval.blockworking_sets.iter().enumerate() {
            let BlockWorkingSet::ExactNewton { gradient, .. } = working_set else {
                panic!("{label}: block {block} should be exact Newton");
            };
            for (at, &analytic) in gradient.iter().enumerate() {
                let value = |step: f64| {
                    let mut moved = states.clone();
                    moved[block].beta[at] += step;
                    if block < 2 {
                        moved[block].eta += step;
                    }
                    family.log_likelihood_only(&moved).expect("log likelihood")
                };
                let numeric = (value(1e-5) - value(-1e-5)) / 2e-5;
                assert!(
                    (analytic - numeric).abs() < 2e-4,
                    "{label}, block {block}, entry {at}: {analytic} against {numeric}"
                );
            }
        }
    }
}

#[test]
fn flexible_evaluate_block_diagonals_match_joint_exact_oracle() {
    let z = array![-1.1, -0.25, 0.35, 1.2];
    let y = array![0.0, 1.0, 0.0, 1.0];
    let weights = array![1.0, 0.8, 1.3, 0.7];
    let score_prepared = build_score_warp_deviation_block_from_seed(
        &z,
        &DeviationBlockConfig {
            num_internal_knots: 4,
            ..DeviationBlockConfig::default()
        },
    )
    .expect("score warp block");
    let link_seed = array![-1.8, -0.7, 0.1, 0.9, 1.7];
    let link_prepared = build_test_link_deviation_block_from_seed(
        &link_seed,
        &DeviationBlockConfig {
            num_internal_knots: 4,
            ..DeviationBlockConfig::default()
        },
    )
    .expect("link block");
    let marginal_x = array![[1.0, -0.4], [1.0, 0.2], [1.0, 0.7], [1.0, 1.1]];
    let slope_x = array![[1.0, 0.3], [1.0, -0.6], [1.0, 0.5], [1.0, -1.0]];
    let family = BernoulliMarginalSlopeFamily {
        score_warp: Some(score_prepared.runtime.clone()),
        link_dev: Some(link_prepared.runtime.clone()),
        ..test_family_with_dense_designs(y, weights, z.clone(), marginal_x.clone(), slope_x.clone())
    };
    let beta_m = array![0.18, -0.07];
    let beta_g = array![0.42, 0.05];
    let beta_h = Array1::from_iter(
        (0..score_prepared.block.design.ncols()).map(|idx| 0.006 * (idx as f64 + 1.0)),
    );
    let beta_w = Array1::from_iter(
        (0..link_prepared.block.design.ncols()).map(|idx| -0.004 * (idx as f64 + 1.0)),
    );
    let block_states = vec![
        ParameterBlockState {
            beta: beta_m.clone(),
            eta: marginal_x.dot(&beta_m),
        },
        ParameterBlockState {
            beta: beta_g.clone(),
            eta: slope_x.dot(&beta_g),
        },
        ParameterBlockState {
            beta: beta_h,
            eta: Array1::zeros(z.len()),
        },
        ParameterBlockState {
            beta: beta_w,
            eta: Array1::zeros(z.len()),
        },
    ];
    let eval = family
        .evaluate(&block_states)
        .expect("block evaluation");
    let joint_hessian = family
        .exact_newton_joint_hessian(&block_states)
        .expect("joint hessian result")
        .expect("dense joint hessian");
    let joint_gradient = family
        .exact_newton_joint_gradient_evaluation(&block_states, &[])
        .expect("joint gradient result")
        .expect("joint gradient");
    let slices = block_slices(&family);
    let ranges = [
        slices.marginal.clone(),
        slices.slope.clone(),
        slices.h.clone().expect("score-warp block"),
        slices.w.clone().expect("link-deviation block"),
    ];

    assert!((eval.log_likelihood - joint_gradient.log_likelihood).abs() < 2e-12);
    assert!(
        (eval.log_likelihood
            - family
                .log_likelihood_only(&block_states)
                .expect("log likelihood only"))
        .abs()
            < 2e-12
    );

    for (block_idx, range) in ranges.iter().enumerate() {
        let (gradient, hessian) = match &eval.blockworking_sets[block_idx] {
            BlockWorkingSet::ExactNewton { gradient, hessian } => (gradient, hessian),
            _ => panic!("expected exact-newton block {block_idx}"),
        };
        let expected_gradient = joint_gradient.gradient.slice(s![range.clone()]);
        for idx in 0..gradient.len() {
            assert!(
                (gradient[idx] - expected_gradient[idx]).abs() < 2e-10,
                "gradient mismatch block {block_idx} idx {idx}: got {} expected {}",
                gradient[idx],
                expected_gradient[idx]
            );
        }
        let dense_hessian = match hessian {
            SymmetricMatrix::Dense(h) => h,
            _ => panic!("expected dense hessian block {block_idx}"),
        };
        let expected_hessian = joint_hessian.slice(s![range.clone(), range.clone()]);
        for i in 0..dense_hessian.nrows() {
            for j in 0..dense_hessian.ncols() {
                assert!(
                    (dense_hessian[[i, j]] - expected_hessian[[i, j]]).abs() < 2e-9,
                    "hessian mismatch block {block_idx} ({i},{j}): got {} expected {}",
                    dense_hessian[[i, j]],
                    expected_hessian[[i, j]]
                );
            }
        }
    }
}

#[test]
fn latent_z_normalization_accepts_finite_sample_gaussian_scores() {
    let z = array![
        -0.85, -0.12, 0.31, 1.04, -1.21, 0.56, 0.77, -0.44, 1.33, -0.09, 0.28, -0.67
    ];
    let weights = Array1::from_elem(12, 1.0);
    let (standardized, normalization) = standardize_latent_z_with_policy(
        &z,
        &weights,
        "bernoulli-marginal-slope",
        &LatentZPolicy {
            check_mode: LatentZCheckMode::WarnOnly,
            normalization: LatentZNormalizationMode::FitWeighted,
            latent_measure: LatentMeasureSpec::auto_default(),
            mean_tol_multiplier: 8.0,
            sd_tol_multiplier: 8.0,
            max_abs_skew: 4.0,
            max_abs_excess_kurtosis: 20.0,
        },
    )
    .expect("normalize z");
    let replayed = normalization
        .apply(&z, "bernoulli-marginal-slope replay")
        .expect("replay normalized z");
    let mean = standardized.sum() / standardized.len() as f64;
    let var = standardized.iter().map(|v| v * v).sum::<f64>() / standardized.len() as f64;
    assert_eq!(replayed, standardized);
    assert!(mean.abs() < 1e-12);
    assert!((var.sqrt() - 1.0).abs() < 1e-12);
}

#[test]
fn latent_z_normalization_rejects_extreme_non_gaussian_scores() {
    let z = array![0.0, 0.0, 0.0, 0.0, 10.0, -10.0];
    let weights = Array1::from_elem(6, 1.0);
    let strict_policy = LatentZPolicy {
        check_mode: LatentZCheckMode::Strict,
        ..LatentZPolicy::default()
    };
    let err =
        standardize_latent_z_with_policy(&z, &weights, "bernoulli-marginal-slope", &strict_policy)
            .expect_err("expected non-gaussian rejection");
    assert!(err.contains("approximately latent N(0,1)"));
}

fn decide_latent_law(
    z: &Array1<f64>,
    weights: &Array1<f64>,
    latent_measure: LatentMeasureSpec,
    conditioning: Option<ArrayView2<'_, f64>>,
) -> Result<LatentMeasureDecision, String> {
    let policy = LatentZPolicy {
        check_mode: LatentZCheckMode::Off,
        normalization: LatentZNormalizationMode::None,
        latent_measure,
        ..LatentZPolicy::default()
    };
    build_latent_measure_decision(
        z,
        weights,
        &policy,
        conditioning,
        None,
        EmpiricalLatentMeasureSupport::Available,
        "rigid latent-law test",
    )
}

/// gam#2926: a skewed latent score is anchored on its own estimated law by
/// default — nothing makes it look Gaussian. A Gaussian declaration on it is
/// fitted, because its conditional law does not move, and it carries the failing
/// adequacy ledger and the estimated law its excess anchoring loss is measured
/// under: the shape screen warns a declaration, it does not refuse one.
#[test]
fn auto_latent_measure_anchors_a_skewed_score_on_its_estimated_law() {
    // Exponential quantiles: strongly skewed, every value distinct.
    let n = 100usize;
    let z = Array1::from_iter((1..=n).map(|i| -f64::ln(1.0 - (i as f64 - 0.5) / n as f64)));
    let weights = Array1::from_elem(n, 1.0);
    let decision = decide_latent_law(&z, &weights, LatentMeasureSpec::Auto { grid_size: 5 }, None)
        .unwrap_or_else(|e| panic!("auto latent law failed: {e}"));
    let LatentMeasureKind::GlobalEmpirical { grid } = &decision.kind else {
        panic!("a skewed score must be anchored on its estimated law, got {:?}", decision.kind)
    };
    assert!(
        matches!(decision.calibration, LatentMeasureCalibration::None),
        "the score must reach the kernel as given"
    );
    assert!(matches!(
        decision.consumed,
        LatentLawConsumed::EstimatedGlobal { .. }
    ));
    // The law sits on the score's own axis: its first two moments are the
    // sample's, not the standardised grid's.
    let sample_mean = z.sum() / n as f64;
    let sample_var = z.iter().map(|v| (v - sample_mean).powi(2)).sum::<f64>() / n as f64;
    let law_mean: f64 = grid.pairs().map(|(u, w)| w * u).sum();
    let law_var: f64 = grid.pairs().map(|(u, w)| w * (u - law_mean).powi(2)).sum();
    assert!(
        (law_mean - sample_mean).abs() < 1e-10 && (law_var - sample_var).abs() < 1e-10,
        "the estimated law must keep the score's location and scale: law mean {law_mean} var \
         {law_var} vs sample mean {sample_mean} var {sample_var}"
    );

    let declared = decide_latent_law(&z, &weights, LatentMeasureSpec::StandardNormal, None)
        .unwrap_or_else(|e| {
            panic!("a Gaussian declaration whose conditional law does not move must be fitted: {e}")
        });
    assert!(matches!(declared.kind, LatentMeasureKind::StandardNormal));
    match &declared.consumed {
        LatentLawConsumed::DeclaredGaussian {
            adequacy: Some(adequacy),
            residual: None,
            ..
        } => assert!(
            !adequacy.passes(),
            "an exponential score must fail the adequacy screen; ledger {}",
            adequacy.ledger()
        ),
        other => panic!("the declaration must carry its failing adequacy ledger, got {other:?}"),
    }
    assert!(
        declared.certificate_law.is_some(),
        "the declaration's excess anchoring loss is measured under the estimated law"
    );
}

/// A heavily tied score has a discrete law, and the default anchors on that law
/// as it is; there is no Gaussianising step for the ties to defeat.
#[test]
fn auto_latent_measure_anchors_a_tied_score_on_its_discrete_law() {
    let z = array![0.0, 0.0, 0.0, 0.0, 10.0, -10.0];
    let weights = Array1::from_elem(6, 1.0);
    let decision = decide_latent_law(&z, &weights, LatentMeasureSpec::Auto { grid_size: 5 }, None)
        .unwrap_or_else(|e| panic!("auto latent law failed: {e}"));
    assert!(
        matches!(decision.kind, LatentMeasureKind::GlobalEmpirical { .. }),
        "a tied score must be anchored on its estimated law, got {:?}",
        decision.kind
    );
    assert!(
        matches!(decision.calibration, LatentMeasureCalibration::None),
        "the estimated law models the raw score directly; no map applies"
    );
}

/// The weighted mid-distribution rank-INT depends only on *relative*
/// weights: rescaling every weight by a common factor must leave the
/// calibrated scores unchanged, and a two-point sample must map to
/// symmetric non-degenerate normal scores (the scale-dependent Blom
/// formula collapsed both to zero at total weight one).
#[test]
fn rank_int_calibration_is_invariant_to_common_weight_rescaling() {
    let z = array![-1.0, 1.0];
    for &scale in &[0.5_f64, 1.0, 100.0] {
        let weights = Array1::from_elem(2, scale * 0.5);
        let cal = LatentZRankIntCalibration::fit(&z, &weights)
            .unwrap_or_else(|e| panic!("rank-INT fit failed at weight scale {scale}: {e:?}"));
        // Mid-ranks are (0.25, 0.75) at every common weight scale.
        assert!(
            (cal.weighted_cdf[0] - 0.25).abs() < 1e-12
                && (cal.weighted_cdf[1] - 0.75).abs() < 1e-12,
            "mid-distribution ranks must be (0.25, 0.75) independent of weight scale, got {:?} at scale {scale}",
            cal.weighted_cdf
        );
        let lo = cal.apply_at_predict(-1.0);
        let hi = cal.apply_at_predict(1.0);
        assert!(
            (lo + hi).abs() < 1e-12 && hi > 0.5,
            "calibrated two-point scores must be symmetric and non-degenerate, got ({lo}, {hi}) at scale {scale}"
        );
    }
}

/// Zero-weight observations carry no probability mass: they must not become
/// knots of the weighted empirical distribution, and tie groups get the
/// midpoint of their pooled mass.
#[test]
fn rank_int_calibration_drops_zero_mass_knots_and_pools_tie_mass() {
    let z = array![-2.0, 0.0, 0.0, 5.0, 3.0];
    let weights = array![1.0, 1.0, 1.0, 0.0, 1.0];
    let cal = LatentZRankIntCalibration::fit(&z, &weights)
        .unwrap_or_else(|e| panic!("rank-INT fit failed: {e:?}"));
    assert_eq!(
        cal.sorted_z,
        vec![-2.0, 0.0, 3.0],
        "the zero-weight z=5 row must not become a knot"
    );
    // W=4: p(-2)=0.5/4, p(0)=(1+1)/4 (tie group of mass 2 centered at its
    // midpoint), p(3)=(3+0.5)/4.
    let expect = [0.125, 0.5, 0.875];
    for (got, want) in cal.weighted_cdf.iter().zip(expect.iter()) {
        assert!(
            (got - want).abs() < 1e-12,
            "mid-distribution ranks must be {expect:?}, got {:?}",
            cal.weighted_cdf
        );
    }
}

#[test]
fn empirical_intercept_calibrates_marginal_probability() {
    let nodes = vec![-2.0, -0.25, 0.5, 3.0];
    let weights = vec![0.2, 0.3, 0.1, 0.4];
    let target_q = -0.35;
    let target_mu = normal_cdf(target_q);
    let slope = 0.8;
    let scale = 0.9;
    let intercept = empirical_intercept(target_q, slope, scale, &nodes, &weights)
        .expect("empirical intercept");
    let calibrated = nodes
        .iter()
        .zip(weights.iter())
        .map(|(&node, &weight)| weight * normal_cdf(intercept + scale * slope * node))
        .sum::<f64>();
    assert!((calibrated - target_mu).abs() <= 1e-10);
}

#[test]
fn skewed_rigid_empirical_grid_calibrates_marginal_probability() {
    let z = array![-1.15, -1.05, -0.95, -0.8, -0.65, -0.45, 0.1, 0.9, 2.4, 4.7];
    let weights = array![1.0, 1.0, 1.0, 0.9, 0.9, 0.8, 0.5, 0.35, 0.2, 0.1];
    let grid = build_empirical_z_grid_with_alpha(z.view(), weights.view(), 7, "test skewed grid")
        .expect("grid")
        .grid;
    let target_q = 0.25;
    let target_mu = normal_cdf(target_q);
    let slope = 1.35;
    let scale = 0.82;

    let intercept = empirical_intercept(target_q, slope, scale, &grid.nodes, &grid.weights)
        .expect("empirical intercept");
    let calibrated = grid
        .nodes
        .iter()
        .zip(grid.weights.iter())
        .map(|(&node, &weight)| weight * normal_cdf(intercept + scale * slope * node))
        .sum::<f64>();

    assert!((calibrated - target_mu).abs() <= 1e-10);
}

/// Builds a 3-row family on a global empirical latent grid plus a closure
/// returning the closed-form `(neglog, grad, hess)` as a function of
/// `(m = marginal_eta, g = slope)`. Shared by the finite-difference
/// validation tests below.
fn empirical_rigid_fd_fixture() -> (
    BernoulliMarginalSlopeFamily,
    EmpiricalZGrid,
    [f64; 3],
    [f64; 3],
) {
    let grid_nodes = array![-1.15, -1.05, -0.95, -0.8, -0.65, -0.45, 0.1, 0.9, 2.4, 4.7];
    let grid_w = array![1.0, 1.0, 1.0, 0.9, 0.9, 0.8, 0.5, 0.35, 0.2, 0.1];
    let grid = build_empirical_z_grid_with_alpha(grid_nodes.view(), grid_w.view(), 7, "cf vs fd grid")
        .expect("grid")
        .grid;
    let family = BernoulliMarginalSlopeFamily {
        jeffreys_armed: true,
        residual: None,
        y: Arc::new(array![1.0, 0.0, 1.0]),
        weights: Arc::new(array![1.0, 0.7, 1.3]),
        z: Arc::new(array![0.3, -0.8, 1.6]),
        latent_measure: LatentMeasureKind::GlobalEmpirical { grid: grid.clone() },
        gaussian_frailty_sd: Some(0.82),
        ..default_test_family()
    };
    (family, grid, [0.25, -0.4, 0.7], [1.35, 0.9, 1.1])
}

/// Validates the §2 implicit-function-theorem closed form for the rigid
/// empirical-grid kernel against central finite differences of its own
/// exact row negative log-likelihood (ground truth, not a derivative): FD
/// of `nll` reproduces the analytic gradient, and FD of the gradient the
/// Hessian. An independent check sharing no derivative-formula code — a
/// sign or algebra slip in any intercept derivative breaks it.
#[test]
fn empirical_rigid_grad_hess_match_finite_differences() {
    let (family, grid, marginal_etas, slopes) = empirical_rigid_fd_fixture();
    let cf = |row: usize, m: f64, g: f64| {
        let marginal = family
            .marginal_link_map(m)
            .expect("link map");
        family
            .empirical_rigid_primary_grad_hess_closed_form(
                row,
                marginal,
                g,
                &grid.nodes,
                &grid.weights,
            )
            .expect("closed form")
    };
    let h = 1e-4;
    for row in 0..3 {
        let (m, g) = (marginal_etas[row], slopes[row]);
        let (_, grad_cf, hess_cf) = cf(row, m, g);

        // gradient vs FD of nll
        let grad_fd = [
            (cf(row, m + h, g).0 - cf(row, m - h, g).0) / (2.0 * h),
            (cf(row, m, g + h).0 - cf(row, m, g - h).0) / (2.0 * h),
        ];
        for k in 0..2 {
            assert!(
                (grad_cf[k] - grad_fd[k]).abs() <= 1e-5 + 1e-4 * grad_cf[k].abs(),
                "row {row}: grad[{k}] closed-form {} vs fd {}",
                grad_cf[k],
                grad_fd[k]
            );
        }
        // Hessian vs FD of gradient
        let (gpm, gmm) = (cf(row, m + h, g).1, cf(row, m - h, g).1);
        let (gpg, gmg) = (cf(row, m, g + h).1, cf(row, m, g - h).1);
        for k in 0..2 {
            let fd0 = (gpm[k] - gmm[k]) / (2.0 * h);
            let fd1 = (gpg[k] - gmg[k]) / (2.0 * h);
            assert!(
                (hess_cf[0][k] - fd0).abs() <= 1e-5 + 1e-4 * hess_cf[0][k].abs(),
                "row {row}: hess[0][{k}] closed-form {} vs fd {}",
                hess_cf[0][k],
                fd0
            );
            assert!(
                (hess_cf[1][k] - fd1).abs() <= 1e-5 + 1e-4 * hess_cf[1][k].abs(),
                "row {row}: hess[1][{k}] closed-form {} vs fd {}",
                hess_cf[1][k],
                fd1
            );
        }
    }
}

/// Higher-order analogue: the §2 IFT closed forms for the rigid
/// empirical-grid **third** and **fourth** derivative tensors must equal the
/// central finite differences of the analytic level below — FD of the
/// Hessian reproduces the third tensor, FD of the third the fourth. Every
/// level is thus tied transitively to the exact negative log-likelihood
/// (validated in `empirical_rigid_grad_hess_match_finite_differences`); a
/// sign or algebra slip in any single intercept derivative localises to one
/// component assertion.
#[test]
fn empirical_rigid_higher_order_match_finite_differences() {
    let (family, grid, marginal_etas, slopes) = empirical_rigid_fd_fixture();
    let hess = |row: usize, m: f64, g: f64| {
        let marginal = family
            .marginal_link_map(m)
            .expect("link map");
        family
            .empirical_rigid_primary_grad_hess_closed_form(
                row,
                marginal,
                g,
                &grid.nodes,
                &grid.weights,
            )
            .expect("closed form")
            .2
    };
    let third = |row: usize, m: f64, g: f64| {
        let marginal = family.marginal_link_map(m).expect("link map");
        family
            .empirical_rigid_third_full_closed_form(row, marginal, g, &grid.nodes, &grid.weights)
            .expect("third closed form")
    };
    let fourth = |row: usize, m: f64, g: f64| {
        let marginal = family.marginal_link_map(m).expect("link map");
        family
            .empirical_rigid_fourth_full_closed_form(row, marginal, g, &grid.nodes, &grid.weights)
            .expect("fourth closed form")
    };
    let h = 1e-4;
    for row in 0..3 {
        let (m, g) = (marginal_etas[row], slopes[row]);

        // third[i][j][k] vs ∂_i of hess[j][k]
        let t_cf = third(row, m, g);
        let (hpm, hmm) = (hess(row, m + h, g), hess(row, m - h, g));
        let (hpg, hmg) = (hess(row, m, g + h), hess(row, m, g - h));
        for j in 0..2 {
            for k in 0..2 {
                let fd0 = (hpm[j][k] - hmm[j][k]) / (2.0 * h);
                let fd1 = (hpg[j][k] - hmg[j][k]) / (2.0 * h);
                assert!(
                    (t_cf[0][j][k] - fd0).abs() <= 1e-4 + 1e-4 * t_cf[0][j][k].abs(),
                    "row {row}: third[0][{j}][{k}] cf {} vs fd {}",
                    t_cf[0][j][k],
                    fd0
                );
                assert!(
                    (t_cf[1][j][k] - fd1).abs() <= 1e-4 + 1e-4 * t_cf[1][j][k].abs(),
                    "row {row}: third[1][{j}][{k}] cf {} vs fd {}",
                    t_cf[1][j][k],
                    fd1
                );
            }
        }

        // fourth[i][j][k][l] vs ∂_i of third[j][k][l]
        let f_cf = fourth(row, m, g);
        let (tpm, tmm) = (third(row, m + h, g), third(row, m - h, g));
        let (tpg, tmg) = (third(row, m, g + h), third(row, m, g - h));
        for j in 0..2 {
            for k in 0..2 {
                for l in 0..2 {
                    let fd0 = (tpm[j][k][l] - tmm[j][k][l]) / (2.0 * h);
                    let fd1 = (tpg[j][k][l] - tmg[j][k][l]) / (2.0 * h);
                    assert!(
                        (f_cf[0][j][k][l] - fd0).abs() <= 1e-3 + 1e-3 * f_cf[0][j][k][l].abs(),
                        "row {row}: fourth[0][{j}][{k}][{l}] cf {} vs fd {}",
                        f_cf[0][j][k][l],
                        fd0
                    );
                    assert!(
                        (f_cf[1][j][k][l] - fd1).abs() <= 1e-3 + 1e-3 * f_cf[1][j][k][l].abs(),
                        "row {row}: fourth[1][{j}][{k}][{l}] cf {} vs fd {}",
                        f_cf[1][j][k][l],
                        fd1
                    );
                }
            }
        }
    }
}

#[test]
fn gaussian_rigid_intercept_miscalibrates_skewed_empirical_law() {
    let nodes = vec![-0.95, -0.7, -0.45, -0.2, 0.4, 1.3, 3.1];
    let weights = vec![0.28, 0.22, 0.17, 0.13, 0.1, 0.07, 0.03];
    let target_q = -0.15;
    let target_mu = normal_cdf(target_q);
    let slope = 1.4;
    let scale = 0.9;

    let gaussian_intercept = rigid_intercept_from_marginal(target_q, slope, scale);
    let gaussian_mu = nodes
        .iter()
        .zip(weights.iter())
        .map(|(&node, &weight)| weight * normal_cdf(gaussian_intercept + scale * slope * node))
        .sum::<f64>();
    assert!(
        (gaussian_mu - target_mu).abs() > 1e-3,
        "skewed empirical law should not be calibrated by Gaussian identity"
    );

    let empirical_intercept = empirical_intercept(target_q, slope, scale, &nodes, &weights)
        .expect("empirical intercept");
    let empirical_mu = nodes
        .iter()
        .zip(weights.iter())
        .map(|(&node, &weight)| weight * normal_cdf(empirical_intercept + scale * slope * node))
        .sum::<f64>();
    assert!((empirical_mu - target_mu).abs() <= 1e-10);
}

/// Pathological warm-start: a stale cached intercept buried so deep in
/// the left tail that every quadrature node `ηᵢ = a + b·zᵢ` underflows
/// `φ(ηᵢ)` and `Φ(ηᵢ)` to exactly zero in linear arithmetic. The legacy
/// linear-space evaluator computed `f' = Σ wᵢ φᵢ = 0.0` and rejected the
/// state as invalid; the log-space reformulation evaluates `log Φ(η)` via
/// `erfcx` with full precision in any tail and produces a globally
/// monotone, finite-derivative residual that the monotone-root solver
/// can drive back to the basin from any seed. This exercises that path
/// directly so a regression to the linear-space formulation breaks here.
#[test]
fn empirical_intercept_recovers_from_deep_tail_warm_start() {
    let nodes = vec![-2.0, -0.25, 0.5, 3.0];
    let weights = vec![0.2, 0.3, 0.1, 0.4];
    let target_q = -0.35;
    let target_mu = normal_cdf(target_q);
    let slope = 0.8;
    let scale = 0.9;
    // Warm start at a = -100: every η = -100 + 0.72·z lies in the deep
    // left tail, where linear-space φ and Φ both round to 0.0 in IEEE-754.
    let stale_warm_start = -100.0_f64;
    let grid = crate::latent_anchor::AnchorGridOwned::new(nodes.clone(), weights.clone());
    let intercept = crate::latent_anchor::solve_anchor_from(
        target_q,
        scale * slope,
        grid.view(),
        stale_warm_start,
    )
    .expect("empirical intercept must recover from deep-tail warm start");
    let calibrated = nodes
        .iter()
        .zip(weights.iter())
        .map(|(&node, &weight)| weight * normal_cdf(intercept + scale * slope * node))
        .sum::<f64>();
    assert!(
        (calibrated - target_mu).abs() <= 1e-10,
        "calibrated mu={calibrated} should match target_mu={target_mu} from any seed"
    );
}

/// Same recovery contract on the right tail (a +∞-side stale warm start),
/// where it is `1 − Φ` that underflows in linear arithmetic. The
/// log-space residual is bounded above by `−log μ★ < ∞`, and the natural
/// Newton step in this region is small (`F'(a) → 0` slowly), so the
/// solver still drives `F → 0` from any seed.
#[test]
fn empirical_intercept_recovers_from_far_right_warm_start() {
    let nodes = vec![-2.0, -0.25, 0.5, 3.0];
    let weights = vec![0.2, 0.3, 0.1, 0.4];
    let target_q = -0.35;
    let target_mu = normal_cdf(target_q);
    let slope = 0.8;
    let scale = 0.9;
    let stale_warm_start = 50.0_f64;
    let grid = crate::latent_anchor::AnchorGridOwned::new(nodes.clone(), weights.clone());
    let intercept = crate::latent_anchor::solve_anchor_from(
        target_q,
        scale * slope,
        grid.view(),
        stale_warm_start,
    )
    .expect("empirical intercept must recover from far-right warm start");
    let calibrated = nodes
        .iter()
        .zip(weights.iter())
        .map(|(&node, &weight)| weight * normal_cdf(intercept + scale * slope * node))
        .sum::<f64>();
    assert!(
        (calibrated - target_mu).abs() <= 1e-10,
        "calibrated mu={calibrated} should match target_mu={target_mu} from any seed"
    );
}

/// Weighted covariance of two equal-length vectors. Test helper for the
/// conditional latent-z calibration tests below.
fn weighted_cov_for_test(a: &Array1<f64>, b: &Array1<f64>, w: &Array1<f64>) -> f64 {
    let sw = w.sum();
    let ma = a.iter().zip(w.iter()).map(|(&x, &wi)| wi * x).sum::<f64>() / sw;
    let mb = b.iter().zip(w.iter()).map(|(&x, &wi)| wi * x).sum::<f64>() / sw;
    a.iter()
        .zip(b.iter())
        .zip(w.iter())
        .map(|((&x, &y), &wi)| wi * (x - ma) * (y - mb))
        .sum::<f64>()
        / sw
}

/// #905: the conditional `E[z|C]`/`Var(z|C)` Rao gate must fire when the
/// latent score has a conditional mean shift on the marginal-index span — the
/// `b(C)·m(C)` leakage the pooled-marginal gate cannot see — and the resulting
/// `ζ = (z − m(C))/√v(C)` must be conditionally centered (the leakage removed).
#[test]
fn conditional_latent_gate_detects_and_removes_conditional_mean_shift() {
    let n = 400usize;
    // Conditioning covariate c (the "PC"): a centered linspace.
    let c = Array1::from_iter((0..n).map(|i| (i as f64) / (n as f64 - 1.0) * 2.0 - 1.0));
    // z = 0.8·c + mean-zero noise decorrelated from c. Marginally this carries
    // a conditional mean shift E[z|c] = 0.8·c ≠ 0.
    let z = Array1::from_iter((0..n).map(|i| 0.8 * c[i] + if i % 2 == 0 { 0.35 } else { -0.35 }));
    let weights = Array1::ones(n);
    let a_block = c.clone().insert_axis(ndarray::Axis(1));

    // Pre-correction: z is strongly correlated with c.
    let cov_before = weighted_cov_for_test(&c, &z, &weights);
    assert!(
        cov_before.abs() > 0.1,
        "synthetic z must carry a conditional mean shift on c (cov={cov_before})"
    );

    let cal = fit_conditional_latent_calibration_if_needed(&z, &weights, a_block.view())
        .expect("conditional gate must not error")
        .expect("conditional Rao gate must fire on a clear conditional mean shift");
    assert_eq!(cal.basis_ncols, 1);

    let zeta = cal
        .apply(z.view(), a_block.view())
        .expect("conditional calibration applies");
    let cov_after = weighted_cov_for_test(&c, &zeta, &weights);
    assert!(
        cov_after.abs() < 1.0e-6,
        "ζ must be conditionally centered on c (cov_before={cov_before}, cov_after={cov_after})"
    );
    // The post-correction sanity-check moments are recorded.
    assert!(cal.post_mean.abs() < 1.0e-6, "post_mean={}", cal.post_mean);
}

/// Regression test on the first-stage sandwich directly: its HC0 mean block
/// must be FINITE on a numerically rank-deficient normal matrix, the smallest
/// failure mode behind the "conditional latent calibration sandwich covariance
/// is non-finite" production error. Two identical informative columns make
/// `AᵀWA` exactly rank 1 inside a 2-D system; even with a diagonal-relative
/// `1e-8` Tikhonov the explicit `M⁻¹` form blows up the sandwich, but the SPD
/// pseudo-inverse path projects out the non-identified direction and the
/// returned covariance is finite and PSD on the identifiable span.
#[test]
fn first_stage_sandwich_is_finite_on_rank_deficient_normal_matrix() {
    let n = 1_024usize;
    // Two perfectly collinear basis columns: `AᵀA` is rank 1 in a 2-D system.
    let mut basis = Array2::<f64>::zeros((n, 2));
    for i in 0..n {
        let x = (i as f64) / (n as f64 - 1.0) * 2.0 - 1.0;
        basis[[i, 0]] = x;
        basis[[i, 1]] = x;
    }
    let weights = Array1::ones(n);
    // Residuals carry signal in the (rank-1) identifiable direction.
    let residuals: Vec<f64> = (0..n)
        .map(|i| if i % 2 == 0 { 0.5 } else { -0.5 })
        .collect();
    let total = basis.column(0).iter().map(|x| x * x).sum::<f64>();
    // Match the caller's recipe: `M = AᵀWA + λ · diag(AᵀWA)` with `λ = 1e-8`.
    // Both diagonals equal `Σ x²`, both off-diagonals equal `Σ x²`, so M has
    // eigenvalues `(2 + 1e-8)·total` and `1e-8·total` — the second is barely
    // above zero, the ratio is 2/1e-8 = 2e8 cond.
    let mut normal_matrix = Array2::<f64>::from_elem((2, 2), total);
    normal_matrix[[0, 0]] *= 1.0 + AUTO_Z_CONDITIONAL_RIDGE_REL;
    normal_matrix[[1, 1]] *= 1.0 + AUTO_Z_CONDITIONAL_RIDGE_REL;

    // The constant log-variance stage (`B = 1`, `v ≡ v̂ = 0.25 = mean û²`, so
    // `N = Σ w û²/v = n`) rides along; the mean block of the stacked sandwich
    // is the standalone HC0 sandwich.
    let var_basis = Array2::<f64>::ones((n, 1));
    let var_fitted = vec![0.25; n];
    // The production covariance is the Gram of the stacked row influence
    // (gam#3452), so the test drives that path.
    let joint = stacked_first_stage_row_influence(
        basis.view(),
        var_basis.view(),
        weights.view(),
        &residuals,
        &var_fitted,
        &normal_matrix,
    )
    .and_then(|psi| first_stage_covariance_from_row_influence(&psi))
    .expect("rank-deficient normal matrix must yield a finite sandwich via pseudo-inverse");
    assert!(
        joint.iter().all(|v| v.is_finite()),
        "joint sandwich covariance must be finite; got {:?}",
        joint
    );
    let cov = joint.slice(ndarray::s![..2, ..2]).to_owned();

    assert_eq!(cov.dim(), (2, 2));
    assert!(
        cov.iter().all(|v| v.is_finite()),
        "sandwich covariance must be finite; got {:?}",
        cov
    );
    // Symmetric.
    assert!(
        (cov[[0, 1]] - cov[[1, 0]]).abs() < 1.0e-9,
        "sandwich covariance must be symmetric"
    );
    // The identifiable direction is `(1, 1)/√2`; its variance must be positive.
    let one = ndarray::array![1.0, 1.0];
    let projected = one.dot(&cov.dot(&one)) * 0.5;
    assert!(
        projected.is_finite() && projected > 0.0,
        "variance in the identifiable direction must be finite positive: {projected}"
    );
}

/// Regression test: the Murphy–Topel first-stage sandwich must be FINITE on a
/// wide rank-deficient conditioning basis. The large-scale benchmarks tripped
/// "conditional latent calibration sandwich covariance is non-finite" whenever
/// the marginal design (smooth + 16-D duchon + linkwiggle) contributed a
/// near-null direction to the conditioning span — the explicit `M⁻¹` of the
/// near-singular normal matrix blew the sandwich through f64 range. Replacing
/// it with the SPD pseudo-inverse `M⁺` makes the non-identified directions
/// contribute zero variance (the correct asymptotic answer for parameters not
/// identified by the first-stage data) and the sandwich finite.
#[test]
fn conditional_latent_gate_handles_rank_deficient_conditioning_basis() {
    let n = 2_000usize;
    let p_widen = 8usize;
    let informative: Vec<f64> = (0..n)
        .map(|i| (i as f64) / (n as f64 - 1.0) * 2.0 - 1.0)
        .collect();
    // Build a deliberately rank-deficient wide conditioning basis: one
    // informative column carrying the conditional mean shift, four duplicates
    // (perfect collinearity), and three constant-1 columns (collinear with the
    // prepended intercept). The weighted Gram of `[1 | a(C)]` therefore has
    // effective rank 2 inside a 9-dimensional system, mirroring the structural
    // collinearity the freeze + identifiability pipeline can leave in a wide
    // marginal design.
    let mut a_block = Array2::<f64>::zeros((n, p_widen));
    for j in 0..p_widen {
        for i in 0..n {
            a_block[[i, j]] = if j < p_widen / 2 { informative[i] } else { 1.0 };
        }
    }
    // z carries a conditional mean shift on the informative column so the gate
    // fires and the sandwich path is exercised end-to-end.
    let z = Array1::from_iter(
        (0..n).map(|i| 0.8 * informative[i] + if i % 2 == 0 { 0.35 } else { -0.35 }),
    );
    let weights = Array1::ones(n);

    let cal = fit_conditional_latent_calibration_if_needed(&z, &weights, a_block.view())
        .expect("conditional gate must not error on a rank-deficient conditioning basis")
        .expect("conditional Rao gate must fire on a clear conditional mean shift");

    // gam#2484: the two per-stage sandwiches became one joint `theta1_cov`, so
    // these assertions now cover the whole first-stage covariance -- including
    // the cross-block, which the block-diagonal pair could not express. Same
    // properties, strictly wider subject.
    assert!(
        cal.theta1_cov.iter().all(|v| v.is_finite()),
        "joint first-stage sandwich covariance must be finite on rank-deficient conditioning"
    );

    // The covariance is a valid PSD matrix in the identifiable subspace — its
    // diagonal entries must be non-negative.
    for j in 0..cal.theta1_cov.nrows() {
        assert!(
            cal.theta1_cov[[j, j]] >= -1.0e-12,
            "joint first-stage sandwich diagonal must be PSD: cov[{j},{j}]={}",
            cal.theta1_cov[[j, j]]
        );
    }

    // The calibration must still remove the conditional mean shift even when
    // some directions of the basis are non-identified: the Rao gate uses a
    // pseudo-inverse internally, and the fitted m̂(C) lives in the identifiable
    // span of the basis, so ζ = (z − m̂(C))/√v̂(C) must be conditionally
    // centered on the informative direction.
    let zeta = cal.apply(z.view(), a_block.view()).expect("conditional calibration applies on rank-deficient basis");
    let informative_arr = Array1::from(informative);
    let cov_after = weighted_cov_for_test(&informative_arr, &zeta, &weights);
    assert!(
        cov_after.abs() < 1.0e-4,
        "ζ must be conditionally centered on the informative direction (cov={cov_after})"
    );
}

/// #905: with NO conditional structure (z independent of the conditioning
/// span), the Rao gate must NOT fire — the conditional correction is reserved
/// for genuine conditional shifts, leaving the pooled-marginal gate in charge.
#[test]
fn conditional_latent_gate_silent_without_conditional_structure() {
    let n = 400usize;
    let c = Array1::from_iter((0..n).map(|i| (i as f64) / (n as f64 - 1.0) * 2.0 - 1.0));
    // z alternates sign independently of the smooth c: cov(c, z) ≈ 0 and the
    // squared residual is constant, so neither the mean nor the variance Rao
    // block has anything to detect.
    let z = Array1::from_iter((0..n).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }));
    let weights = Array1::ones(n);
    let a_block = c.insert_axis(ndarray::Axis(1));

    let result = fit_conditional_latent_calibration_if_needed(&z, &weights, a_block.view())
        .expect("conditional gate must not error");
    assert!(
        result.is_none(),
        "conditional gate must stay silent when z carries no conditional structure"
    );
}

/// #905/gam#2926: a conditional shift on the span makes the default a moving law —
/// refused by name when no context covariates are supplied — fitted first on the
/// simplest admissible location-scale arm and certified against the Gaussian,
/// location-scale Gaussian and local arms. The residual `ζ = ±0.35/σ` is two-point, so
/// it fails the adequacy screen and the location-scale Gaussian arm is not a
/// candidate: the fit starts on the location-scale empirical arm, whose local law tracks the shift by context; and the
/// declared conditional location-scale law routes the same score to the
/// conditional correction with an empirical residual law.
#[test]
fn a_conditional_shift_is_a_moving_law_by_default_and_location_scale_by_declaration() {
    let n = 400usize;
    let c = Array1::from_iter((0..n).map(|i| (i as f64) / (n as f64 - 1.0) * 2.0 - 1.0));
    let z = Array1::from_iter((0..n).map(|i| 0.8 * c[i] + if i % 2 == 0 { 0.35 } else { -0.35 }));
    let weights = Array1::ones(n);
    let a_block = c.insert_axis(ndarray::Axis(1));

    match decide_latent_law(
        &z,
        &weights,
        LatentMeasureSpec::Auto { grid_size: 5 },
        Some(a_block.view()),
    ) {
        Ok(_) => panic!("a moving conditional law with no context covariates must be refused"),
        Err(refusal) => assert!(
            refusal.contains("conditional law moves on the marginal-index span")
                && refusal.contains("conditional-location-scale"),
            "the refusal must say why and name the explicit alternatives; got {refusal}"
        ),
    }

    // With the covariate as context the default fits the simplest admissible
    // location-scale arm first, carrying the certificate's candidates, and its local
    // arm tracks the conditional mean `0.8·c` across the span.
    let policy = LatentZPolicy {
        check_mode: LatentZCheckMode::Off,
        normalization: LatentZNormalizationMode::None,
        latent_measure: LatentMeasureSpec::Auto { grid_size: 5 },
        ..LatentZPolicy::default()
    };
    let context = estimated_latent_law::LocalLawContext {
        features: a_block.view(),
        feature_cols: vec![0],
    };
    let provisional = build_latent_measure_decision(
        &z,
        &weights,
        &policy,
        Some(a_block.view()),
        Some(&context),
        EmpiricalLatentMeasureSupport::Available,
        "rigid latent-law test",
    )
    .unwrap_or_else(|e| panic!("moving latent law failed: {e}"));
    assert!(matches!(provisional.kind, LatentMeasureKind::GlobalEmpirical { .. }));
    assert!(
        matches!(
            provisional.calibration,
            LatentMeasureCalibration::ConditionalLocationScale(_)
        ),
        "a moving conditional mean must be fitted first on a location-scale arm"
    );
    assert!(matches!(
        provisional.consumed,
        LatentLawConsumed::EstimatedMovingLaw {
            arm: MovingLawArm::LocationScaleEmpirical,
            certificate: None,
            ..
        }
    ));
    let candidates = provisional
        .moving_law
        .as_ref()
        .unwrap_or_else(|| panic!("a provisional moving law must carry its certificate's candidates"));
    let location_scale_screen = candidates
        .screen_of(MovingLawArm::LocationScaleGaussian)
        .expect("the location-scale Gaussian arm is screened on ζ");
    assert!(
        !location_scale_screen.passes(),
        "a two-point residual must fail the adequacy screen: {}",
        location_scale_screen.ledger()
    );
    assert_eq!(candidates.fitted_arm(), MovingLawArm::LocationScaleEmpirical);
    assert_eq!(
        candidates.arms(),
        &[
            MovingLawArm::Gaussian,
            MovingLawArm::LocationScaleGaussian,
            MovingLawArm::LocationScaleEmpirical,
            MovingLawArm::Local,
        ]
    );
    let local = candidates
        .decision_for(MovingLawArm::Local, None)
        .unwrap_or_else(|e| panic!("local arm failed: {e}"));
    let LatentMeasureKind::LocalEmpirical {
        centers,
        train_row_mixtures,
        ..
    } = &local.kind
    else {
        panic!("the local arm must be local by context, got {:?}", local.kind)
    };
    assert!(centers.len() >= 2, "a local law needs at least two contexts");
    assert_eq!(train_row_mixtures.len(), n, "every training row carries its mixture");
    assert!(matches!(local.calibration, LatentMeasureCalibration::None));
    let row_law_mean = |row: usize| -> f64 {
        local
            .kind
            .empirical_grid_for_training_row(row)
            .unwrap_or_else(|e| panic!("row {row} law: {e}"))
            .unwrap_or_else(|| panic!("row {row} has no law"))
            .pairs()
            .map(|(u, w)| w * u)
            .sum()
    };
    let spread = row_law_mean(n - 1) - row_law_mean(0);
    assert!(
        spread > 0.8,
        "the local law must follow E[z|c] = 0.8·c (span 1.6 across c ∈ [−1, 1]); law means \
         differ by {spread:.4} between the two ends"
    );

    let declared = decide_latent_law(
        &z,
        &weights,
        LatentMeasureSpec::ConditionalLocationScale { grid_size: 5 },
        Some(a_block.view()),
    )
    .unwrap_or_else(|e| panic!("declared location-scale law failed: {e}"));
    // The residual is a TWO-POINT law (`± 0.35` once `m(C)` is removed), and a
    // two-point residual survives location-scale correction unchanged in shape,
    // so the residual law is empirical, never the closed form.
    assert!(matches!(
        declared.kind,
        LatentMeasureKind::GlobalEmpirical { .. }
    ));
    assert!(
        matches!(
            declared.calibration,
            LatentMeasureCalibration::ConditionalLocationScale(_)
        ),
        "a conditional shift under the declared location-scale law must route to the conditional \
         correction"
    );
    assert!(matches!(
        declared.consumed,
        LatentLawConsumed::ConditionalLocationScale {
            calibrated: true,
            ..
        }
    ));
    match decide_latent_law(
        &z,
        &weights,
        LatentMeasureSpec::ConditionalLocationScale { grid_size: 5 },
        None,
    ) {
        Ok(_) => panic!("the declared location-scale law needs the span"),
        Err(refusal) => assert!(refusal.contains("no span is available"), "got {refusal}"),
    }
}

/// A standard-normal score passes the Gaussian declaration and reaches the
/// closed form; by default the same score reaches the closed form by evidence,
/// with the adequacy statistics recorded (gam#2926).
#[test]
fn a_standard_normal_score_passes_the_gaussian_declaration() {
    let n = 2001usize;
    let z = Array1::from_iter((0..n).map(|idx| {
        let p = (idx as f64 + 0.5) / n as f64;
        standard_normal_quantile(p)
            .expect("normal quantile")
    }));
    let weights = Array1::ones(n);
    let declared = decide_latent_law(&z, &weights, LatentMeasureSpec::StandardNormal, None)
        .unwrap_or_else(|e| panic!("a standard-normal score must pass the declaration: {e}"));
    assert!(matches!(declared.kind, LatentMeasureKind::StandardNormal));
    assert!(matches!(declared.calibration, LatentMeasureCalibration::None));
    assert!(matches!(
        declared.consumed,
        LatentLawConsumed::DeclaredGaussian { .. }
    ));
    let estimated = decide_latent_law(&z, &weights, LatentMeasureSpec::Auto { grid_size: 17 }, None)
        .unwrap_or_else(|e| panic!("auto latent law failed: {e}"));
    assert!(
        matches!(estimated.kind, LatentMeasureKind::StandardNormal),
        "the default reaches the closed form on a score the evidence cannot tell from N(0, 1)"
    );
    let LatentLawConsumed::EstimatedGaussianAdequate { adequacy, .. } = &estimated.consumed else {
        panic!(
            "the default must record why it chose the closed form, got {:?}",
            estimated.consumed
        )
    };
    assert!(adequacy.passes(), "the recorded evidence must be the passing ledger");
    let slope = 0.7;
    let scale = 0.85;
    let target_q = 0.4;
    assert_eq!(
        rigid_intercept_from_marginal(target_q, slope, scale),
        target_q * (1.0 + (scale * slope).powi(2)).sqrt()
    );
}

#[test]
fn flexible_family_exposes_exact_newton_workspaces() {
    let (family, block_states) = flex_layout(true, true, true);
    let n = family.z.len();
    let specs = vec![
        dummy_blockspec(1, n),
        dummy_blockspec(1, n),
        dummy_blockspec(block_states[2].beta.len(), n),
        dummy_blockspec(block_states[3].beta.len(), n),
    ];
    let derivative_blocks = vec![Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let hyper_layout = rigid_test_design_hyper_layout(&derivative_blocks);

    assert!(
        family
            .exact_newton_joint_hessian_workspace(&block_states, &specs)
            .expect("flex hessian workspace")
            .is_some()
    );
    assert!(
        family
            .exact_newton_joint_psi_workspace(&block_states, &specs, &hyper_layout)
            .expect("flex psi workspace")
            .is_some()
    );
}

#[test]
fn sigma_exact_joint_psi_terms_returns_analytic_terms() {
    let z = array![-0.8, 0.2, 1.1];
    let y = array![0.0, 1.0, 1.0];
    let weights = array![1.0, 0.7, 1.3];
    let sigma = 0.7;
    let make_family = |sigma: f64| BernoulliMarginalSlopeFamily {
        jeffreys_armed: true,
        residual: None,
        gaussian_frailty_sd: Some(sigma),
        ..test_family_with_intercept_designs(y.clone(), weights.clone(), z.clone())
    };
    let family = make_family(sigma);
    let block_states = vec![
        scalar_block_state(0.25, z.len()),
        scalar_block_state(0.6, z.len()),
    ];
    let specs = vec![dummy_blockspec(1, z.len()), dummy_blockspec(1, z.len())];

    let terms = family
        .sigma_exact_joint_psi_terms(&block_states, &specs)
        .expect("analytic sigma psi terms")
        .expect("sigma terms present");
    assert!(terms.objective_psi.is_finite());
    assert_eq!(terms.score_psi.len(), 2);
    assert!(terms.score_psi.iter().all(|value| value.is_finite()));
    assert_eq!(
        terms
            .hessian_psi_operator
            .as_ref()
            .expect("sigma Hessian operator")
            .to_dense()
            .dim(),
        (2, 2)
    );

    let second = family
        .sigma_exact_joint_psisecond_order_terms(&block_states)
        .expect("analytic second sigma terms")
        .expect("second sigma terms present");
    assert!(second.objective_psi_psi.is_finite());
    assert_eq!(second.score_psi_psi.len(), 2);

    let drift = family
        .sigma_exact_joint_psihessian_directional_derivative(&block_states, &array![0.1, -0.2])
        .expect("analytic sigma Hessian directional derivative")
        .expect("sigma drift present");
    assert_eq!(drift.dim(), (2, 2));
    assert!(drift.iter().all(|value| value.is_finite()));

    let tau = sigma.ln();
    let eps = 1e-5;
    let ll_plus = make_family((tau + eps).exp())
        .log_likelihood_only(&block_states)
        .expect("ll plus sigma");
    let ll_minus = make_family((tau - eps).exp())
        .log_likelihood_only(&block_states)
        .expect("ll minus sigma");
    let objective_fd = -(ll_plus - ll_minus) / (2.0 * eps);
    assert!((terms.objective_psi - objective_fd).abs() < 1e-5);
}

/// `make_rigid_test_family` with one varying column in each design, so the
/// linear predictors differ between rows.
fn make_block_psi_test_family(n: usize) -> BernoulliMarginalSlopeFamily {
    let column = |low: f64, width: f64, step: usize, shift: usize| {
        dense_design(Array2::from_shape_fn((n, 1), |(i, _)| {
            low + width * ((i * step + shift) % n) as f64 / n as f64
        }))
    };
    BernoulliMarginalSlopeFamily {
        marginal_design: column(0.3, 0.4, 29, 11),
        slope_design: column(0.2, 0.5, 37, 9),
        ..make_rigid_test_family(n)
    }
}

fn block_psi_test_block_states(
    family: &BernoulliMarginalSlopeFamily,
    m_beta: f64,
    g_beta: f64,
) -> Vec<ParameterBlockState> {
    [(&family.marginal_design, m_beta), (&family.slope_design, g_beta)]
        .map(|(design, beta)| ParameterBlockState {
            beta: array![beta],
            eta: design.to_dense().dot(&array![beta]),
        })
        .to_vec()
}

/// One hyperparameter that moves the marginal design and one that moves the
/// slope design.
fn block_psi_test_dual_derivative_blocks(n: usize) -> Vec<Vec<CustomFamilyBlockPsiDerivative>> {
    let moving = |low: f64, width: f64, step: usize, shift: usize| {
        let design = Array2::from_shape_fn((n, 1), |(i, _)| {
            low + width * ((i * step + shift) % n) as f64 / n as f64
        });
        let penalty = Array2::zeros((1, 1));
        vec![CustomFamilyBlockPsiDerivative::new(None, design, penalty, None, None, None, None)]
    };
    vec![moving(0.4, 0.3, 41, 13), moving(0.2, 0.5, 43, 17)]
}

#[test]
fn row_mask_scales_every_design_derivative() {
    let n = 200;
    let family = make_block_psi_test_family(n);
    let states = block_psi_test_block_states(&family, 0.15, 0.25);
    let designs = block_psi_test_dual_derivative_blocks(n);
    let cache = family.build_exact_eval_cache(&states).expect("exact eval cache");
    let direction = array![0.05, -0.04];
    assert_eq!(cache.slices.total, direction.len());
    assert_row_mask_scales(n, "first derivative", |options| {
        first_psi_channels(
            family
                .exact_newton_joint_psi_terms_from_cache_with_options(
                    &states, &designs, 0, &cache, options,
                )
                .expect("design terms")
                .expect("design terms present"),
        )
    });
    assert_row_mask_scales(n, "second derivative", |options| {
        second_psi_channels(
            family
                .exact_newton_joint_psisecond_order_terms_from_cache_with_options(
                    &states, &designs, 0, 1, &cache, options,
                )
                .expect("second design terms")
                .expect("second design terms present"),
        )
    });
    assert_row_mask_scales(n, "Hessian drift", |options| {
        family
            .exact_newton_joint_psihessian_directional_derivative_from_cache_with_options(
                &states, &designs, 0, &direction, &cache, options,
            )
            .expect("Hessian drift")
            .expect("Hessian drift present")
            .into_iter()
            .collect()
    });
    assert_row_mask_scales(n, "Hessian drift operator", |options| {
        family
            .exact_newton_joint_psihessian_directional_derivative_operator_from_cache_with_options(
                &states, &designs, 0, &direction, &cache, options,
            )
            .expect("Hessian drift operator")
            .expect("Hessian drift operator present")
            .to_dense()
            .into_iter()
            .collect()
    });
    assert_row_mask_scales(n, "joint Hessian derivative", |options| {
        family
            .exact_newton_joint_hessian_directional_derivative_from_cache_with_options(
                &states, &direction, &cache, options,
            )
            .expect("joint Hessian derivative")
            .expect("joint Hessian derivative present")
            .into_iter()
            .collect()
    });
}
