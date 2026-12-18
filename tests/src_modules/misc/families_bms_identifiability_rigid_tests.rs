use super::family::*;

use super::empirical_measure_sensitivity::build_empirical_z_grid_with_alpha;
use super::gradient_paths::*;

use super::hessian_paths::*;

use super::install_flex::validate_spec;

use super::test_support::rigid_standard_normal_tower;

use super::*;

use super::exact_kernel::{
    LocalSpanCubic, denested_cell_coefficient_partials as exact_denested_cell_coefficient_partials,
    global_cubic_from_local as exact_global_cubic_from_local,
    transformed_link_cubic as exact_transformed_link_cubic,
};

use crate::custom_family::{CustomFamily, CustomFamilyBlockPsiDerivative};

use ndarray::array;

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
        intercept_warm_starts: None,
        outer_start_levels: None,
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
        initial_beta: Some(Array1::zeros(p)),
        ..ParameterBlockSpec::defaults()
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

    /// Removes the directions that `anchor` spans already.
    fn compile(&mut self, anchor: &Array2<f64>) -> FlexCompileOutcome {
        let design = self.design();
        install_bms_flex_block_on_total_jacobian(
            &mut self.prepared,
            &self.cfg,
            &design,
            std::slice::from_ref(anchor),
            &Array1::ones(self.q0.len()),
            &self.q0,
        )
        .expect("compiled link block")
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
    reference.compile(&outside);
    let effective = reference.width();
    assert!(
        shared < effective && effective <= link.width(),
        "the case needs {shared} < {effective} <= {}",
        link.width()
    );
    link.compile(&anchor);
    assert_eq!(link.width(), effective - shared);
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

/// Build a tiny synthetic rigid-probit family with `n` rows. The marginal
/// and slope blocks each carry a single all-ones column so the
/// per-row eta is simply the scalar block beta. No flex deviations are
/// active, so `log_likelihood_only` takes the closed-form rigid path.
fn make_rigid_test_family(n: usize) -> BernoulliMarginalSlopeFamily {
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
fn rigid_fast_path_matches_the_exact_row_derivatives() {
    let family = test_family_with_intercept_designs(array![1.0], array![1.2], array![0.3]);
    let states = vec![scalar_block_state(0.4, 1), scalar_block_state(0.7, 1)];
    let eval = family.evaluate(&states).expect("rigid family evaluation");
    let cache = family
        .build_exact_eval_cache(&states)
        .expect("rigid exact eval cache");
    let context = family
        .build_row_exact_context(0, &states)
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
        let expected = -gradient[block];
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
                .build_row_exact_context(row, &states)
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
            let (third, fourth) = assert_contractions_are_multilinear(
                &format!("{label}, row {row}"),
                &along,
                |u| {
                    family
                        .row_thirds(row, &states, &cache, std::slice::from_ref(u))
                        .expect("row third derivative")
                        .remove(0)
                },
                |u, v| {
                    family
                        .row_fourths(row, &states, &cache, &[(u, v)])
                        .expect("row fourth derivative")
                        .remove(0)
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
