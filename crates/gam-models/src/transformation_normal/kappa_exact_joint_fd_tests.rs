//! gam#979 — the exact-joint outer gradient of the transformation-normal
//! criterion, differenced against the criterion itself.
//!
//! `fit_transformation_normal` hands the spatial κ-optimizer a closure that
//! evaluates the profiled LAML criterion `V(ρ, ψ)` and its analytic gradient.
//! Every ψ-derivative ingredient of that gradient carries its own
//! finite-difference gate — the CTN ψ terms at fixed β, the `G_x(κ)` penalty
//! channel, the Duchon radial jets — but the ASSEMBLED gradient the line search
//! actually follows had none. The large-scale CTN preprocessor
//! (`duchon(pc1..pc16, centers=24, order=0, power=9, length_scale=1)`) then
//! spent every strong-Wolfe search walking a direction whose analytic slope
//! was `−74` while the criterion rose along it, fell back to Armijo
//! backtracking at ~55 evaluations per iteration, and never finished inside
//! its budget. That is what this gate measures: at the production chart's
//! orders, the ψ component of `∇V` against a Ridders-extrapolated central
//! difference of `V`, through the SAME geometry constructor the optimizer's
//! cache uses (`build_transformation_exact_geometry`).
//!
//! Every ρ component is differenced in the same pass, so a ρ↔ψ cross-term
//! defect cannot masquerade as a ψ-only one.

#![cfg(test)]

use super::*;
use gam_linalg_test_support::fd_checker::{FdVerdict, RiddersConfig, ridders_derivative};
use gam_linalg_test_support::numeric_derivative::{StencilErrorPowers, ridders_from_stencil};
use gam_test_support::FdDerivativeJudgement;
use gam_terms::basis::{
    CenterStrategy, DuchonBasisSpec, DuchonNullspaceOrder, DuchonOperatorPenaltySpec,
    OneDimensionalBoundary, SpatialIdentifiability,
};
use gam_terms::smooth::{
    ShapeConstraint, SmoothBasisSpec, SmoothTermSpec, set_spatial_length_scale,
    spatial_term_psi_to_length_scale_and_aniso,
};

/// One transformation-normal spatial fixture: the frozen boot chart the
/// κ-optimizer realizes designs from, the response basis it builds once, and
/// everything `fit_transformation_normal`'s `make_family` closure captures.
struct CtnKappaFixture {
    data: Array2<f64>,
    response: Array1<f64>,
    weights: Array1<f64>,
    offset: Array1<f64>,
    boot_spec: TermCollectionSpec,
    spatial_terms: Vec<usize>,
    rho_dim: usize,
    config: TransformationNormalConfig,
    resp_val: Array2<f64>,
    resp_deriv: Array2<f64>,
    resp_penalties: Vec<Array2<f64>>,
    resp_knots: Array1<f64>,
    resp_transform: Array2<f64>,
}

/// Deterministic, non-symmetric covariate cloud in `d` dimensions and a
/// response whose conditional law genuinely moves with every axis, so no ψ
/// direction is degenerate at the seed.
fn synthetic_ctn_rows(n: usize, d: usize) -> (Array2<f64>, Array1<f64>) {
    let mut data = Array2::<f64>::zeros((n, d));
    let mut response = Array1::<f64>::zeros(n);
    for i in 0..n {
        let u = i as f64 / (n as f64 - 1.0);
        for a in 0..d {
            let phase = 0.618_033_988_749_894_9 * (a as f64 + 1.0);
            data[[i, a]] = 1.6 * ((i as f64 * phase).fract() - 0.5) + 0.2 * (7.0 * u + a as f64).sin();
        }
        let x0 = data[[i, 0]];
        let x1 = if d > 1 { data[[i, 1]] } else { 0.0 };
        let x2 = if d > 2 { data[[i, 2]] } else { 0.0 };
        let location = 0.8 * (2.0 * x0).sin() + 0.4 * x1 + 0.3 * x0 * x2;
        let spread = (0.35 * x1).exp();
        let noise = 0.7 * (3.7 * i as f64 + 1.0).sin() + 0.3 * (1.3 * i as f64).cos();
        response[i] = location + spread * noise;
    }
    (data, response)
}

fn build_fixture(
    order: DuchonNullspaceOrder,
    power: f64,
    d: usize,
    n: usize,
    centers: usize,
) -> CtnKappaFixture {
    build_fixture_with_penalties(order, power, d, n, centers, DuchonOperatorPenaltySpec::default())
}

/// `operator_penalties`: `DuchonOperatorPenaltySpec::default()` (mass + tension,
/// the programmatic default) or `all_disabled()` — what a `duchon(...)` term
/// written in a CLI formula gets (`term_builder.rs`, gam#1718), i.e. the
/// large-scale CTN preprocessor's actual configuration (gam#979).
fn build_fixture_with_penalties(
    order: DuchonNullspaceOrder,
    power: f64,
    d: usize,
    n: usize,
    centers: usize,
    operator_penalties: DuchonOperatorPenaltySpec,
) -> CtnKappaFixture {
    let (data, response) = synthetic_ctn_rows(n, d);
    let weights = Array1::<f64>::ones(n);
    let offset = Array1::<f64>::zeros(n);
    let spec = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "duchon_pcs".to_string(),
            basis: SmoothBasisSpec::Duchon {
                feature_cols: (0..d).collect(),
                spec: DuchonBasisSpec {
                    radial_reparam: None,
                    periodic: None,
                    center_strategy: CenterStrategy::FarthestPoint {
                        num_centers: centers,
                    },
                    length_scale: Some(gam_terms::basis::MaternLengthScale::auto_resolved(1.0)),
                    power,
                    nullspace_order: order,
                    identifiability: SpatialIdentifiability::default(),
                    aniso_log_scales: None,
                    operator_penalties,
                    boundary: OneDimensionalBoundary::Open,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
            joint_null_rotation: None,
        }],
        level: Default::default(),
    };
    // Mirror `fit_transformation_normal`: a bootstrap build freezes the chart,
    // the response complexity is resolved against the bootstrap tensor width,
    // and the response basis is built ONCE — it never moves with κ.
    let boot_design =
        build_term_collection_design(data.view(), &spec).expect("bootstrap covariate design");
    let boot_spec = freeze_term_collection_from_design(&spec, &boot_design)
        .expect("freeze bootstrap covariate chart");
    let base_config = TransformationNormalConfig::default();
    let config = TransformationNormalConfig {
        response_num_internal_knots: effective_response_num_internal_knots(
            &base_config,
            response.len(),
            boot_design.design.ncols(),
            response.view(),
        ),
        ..base_config
    };
    let (resp_val, resp_deriv, resp_penalties, resp_knots, resp_transform) =
        build_response_basis(&response, &config).expect("response basis");
    let spatial_terms = spatial_length_scale_term_indices(&boot_spec);
    assert_eq!(spatial_terms, vec![0], "the Duchon term must enroll one κ axis");
    let mut fixture = CtnKappaFixture {
        data,
        response,
        weights,
        offset,
        boot_spec,
        spatial_terms,
        rho_dim: 0,
        config,
        resp_val,
        resp_deriv,
        resp_penalties,
        resp_knots,
        resp_transform,
    };
    // The ρ dimension is whatever the family's own penalty layout says it is
    // (covariate, response, double), read off a probe family over the
    // bootstrap design exactly as `fit_transformation_normal` does.
    let probe_family = fixture
        .make_family(&boot_design)
        .expect("probe transformation family");
    fixture.rho_dim = probe_family
        .penalty_scale_log_lambdas()
        .expect("probe penalty-scale seed")
        .len();
    assert!(fixture.rho_dim >= 2, "the tensor penalty layout must carry several ρ axes");
    fixture
}

impl CtnKappaFixture {
    fn make_family(&self, cov_design: &TermCollectionDesign) -> Result<TransformationNormalFamily, String> {
        let effective_offset = cov_design
            .compose_offset(self.offset.view(), "transformation-normal FD gate")
            .map_err(|error| error.to_string())?;
        TransformationNormalFamily::from_prebuilt_response_basis(
            &self.response,
            self.resp_val.clone(),
            self.resp_deriv.clone(),
            self.resp_penalties.clone(),
            self.resp_knots.clone(),
            self.config.response_degree,
            self.resp_transform.clone(),
            &self.weights,
            &effective_offset,
            cov_design.design.clone(),
            cov_design
                .penalties
                .iter()
                .map(|bp| bp.to_penalty_matrix(cov_design.design.ncols()))
                .collect(),
            &self.config,
        )
    }

    /// The geometry at `theta = (ρ, ψ)`, realized the way the κ-optimizer
    /// realizes it: the frozen boot chart with its length scale moved to
    /// `exp(−ψ)` (`spatial_term_psi_to_length_scale_and_aniso`), rebuilt, then
    /// frozen and rebuilt again through the production constructor.
    fn geometry_at(&self, theta: &Array1<f64>) -> TransformationExactGeometryCache {
        let rho = theta.slice(s![..self.rho_dim]).to_owned();
        let hyper_values = theta.slice(s![self.rho_dim..]).to_owned();
        let psi = hyper_values.as_slice().expect("contiguous ψ");
        let (length_scale, aniso) = spatial_term_psi_to_length_scale_and_aniso(psi);
        assert!(aniso.is_none(), "isotropic fixture must decode a scalar ψ");
        let mut spec_at_psi = self.boot_spec.clone();
        set_spatial_length_scale(
            &mut spec_at_psi,
            self.spatial_terms[0],
            length_scale.expect("scalar ψ decodes to a length scale"),
        )
        .expect("set Duchon length scale");
        let design_at_psi = build_term_collection_design(self.data.view(), &spec_at_psi)
            .expect("covariate design at ψ");
        let effective_spec = freeze_term_collection_from_design(&spec_at_psi, &design_at_psi)
            .expect("freeze transformation geometry");
        let key = transformation_spatial_geometry_key(&effective_spec, &self.spatial_terms)
            .expect("transformation geometry key");
        build_transformation_exact_geometry(
            self.data.view(),
            effective_spec,
            key,
            &rho,
            &hyper_values,
            &|design| self.make_family(design),
        )
        .expect("transformation exact geometry")
    }

    /// One criterion evaluation at `theta`, from `anchor` — the coefficient
    /// mode the probe restarts from. `fit_transformation_normal` freezes the
    /// mode selected at the first derivative-bearing evaluation as the branch
    /// anchor and restarts every later trial from it, because the finite-
    /// support criterion has several coefficient modes and a cold start at
    /// `ψ + h` can land on a different one than a cold start at `ψ`: the
    /// difference quotient then measures a mode switch, not a derivative. The
    /// gate therefore anchors every probe of one ladder to the mode converged
    /// at the ladder's base point, exactly as the optimizer's branch does.
    fn evaluate(
        &self,
        theta: &Array1<f64>,
        options: &BlockwiseFitOptions,
        anchor: Option<&CustomFamilyWarmStart>,
        eval_mode: gam_problem::EvalMode,
    ) -> CustomFamilyJointHyperModeSelection {
        let geometry = self.geometry_at(theta);
        let rho = theta.slice(s![..self.rho_dim]).to_owned();
        evaluate_custom_family_joint_hyper_best_mode_shared(
            &geometry.family,
            &geometry.blocks,
            options,
            &rho,
            Arc::clone(&geometry.hyper_layout),
            &[anchor.cloned()],
            eval_mode,
        )
        .expect("transformation exact joint evaluation")
    }

    /// The options `fit_transformation_normal` solves a probe with, so a probe
    /// stops on the same certificates production does.
    fn options(&self) -> BlockwiseFitOptions {
        BlockwiseFitOptions {
            // Far tighter than any gradient gap the oracle resolves, so the
            // differenced criterion is the criterion.
            inner_tol: 1e-10,
            compute_covariance: false,
            ..BlockwiseFitOptions::default()
        }
    }
}

struct CtnKappaFdReport {
    pass: bool,
    violations: Vec<String>,
    worst_psi_rel: f64,
}

/// Which outer directions a fixture differences.
///
/// Every CTN evaluation is a joint inner solve, so the ladder cost is
/// `probes × directions × rungs × 2` such solves. At the benchmark shape that
/// is minutes per direction; the ρ chain is already gated in full at 3-D here
/// and at 16-D by `iso_kappa_reml_gradient_fd_tests`, so the 16-D fixtures
/// spend their budget on the ψ chain that gam#979 is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CtnFdScope {
    /// ρ and ψ, the default Ridders ladder.
    AllDirections,
    /// ψ only, with a shorter ladder (8 rungs: 1e-2 … 7.8e-5, plenty for a
    /// criterion whose FD noise floor sits near 1e-9).
    PsiOnly,
}

fn ctn_kappa_fd_driver(
    label: &str,
    fixture: &CtnKappaFixture,
    scope: CtnFdScope,
) -> CtnKappaFdReport {
    let options = fixture.options();
    let theta_dim = fixture.rho_dim + 1;
    // Probe grid: the production seed (penalty-scale ρ, ψ = 0 for the
    // shipped `length_scale=1`), a shorter and a longer kernel, and a
    // heavily-smoothed ρ, so the ψ chain is measured where the optimizer
    // actually starts and where it is driven.
    let seed_geometry = fixture.geometry_at(&Array1::<f64>::zeros(theta_dim));
    let rho_seed = seed_geometry
        .family
        .penalty_scale_log_lambdas()
        .expect("penalty-scale ρ seed");
    assert_eq!(rho_seed.len(), fixture.rho_dim, "{label}: ρ dimension");
    let mut theta_seed = Array1::<f64>::zeros(theta_dim);
    theta_seed.slice_mut(s![..fixture.rho_dim]).assign(&rho_seed);
    let mut theta_short = theta_seed.clone();
    theta_short[fixture.rho_dim] = 0.3;
    let mut theta_long = theta_seed.clone();
    theta_long[fixture.rho_dim] = -0.3;
    let mut theta_smooth = theta_seed.clone();
    for j in 0..fixture.rho_dim {
        theta_smooth[j] = rho_seed[j] + 2.0;
    }
    theta_smooth[fixture.rho_dim] = 0.15;
    let probes: [(&str, &Array1<f64>); 4] = [
        ("seed", &theta_seed),
        ("short_kernel", &theta_short),
        ("long_kernel", &theta_long),
        ("smooth", &theta_smooth),
    ];

    let ridders = match scope {
        CtnFdScope::AllDirections => RiddersConfig::default(),
        CtnFdScope::PsiOnly => RiddersConfig {
            rungs: 8,
            ..RiddersConfig::default()
        },
    };
    let rel_tol = 5e-3_f64;
    let abs_floor = 1e-3_f64;
    let mut violations = Vec::new();
    let mut worst_psi_rel = 0.0_f64;
    for (probe, theta) in probes {
        // Cold start ONCE per probe, then anchor the whole ladder to the mode
        // that evaluation converged to.
        let analytic =
            fixture.evaluate(theta, &options, None, gam_problem::EvalMode::ValueAndGradient);
        let anchor = analytic.result.warm_start.clone();
        let cost_an = analytic.result.objective;
        let grad_an = analytic.result.gradient.clone();
        assert!(cost_an.is_finite(), "{label} {probe}: analytic cost not finite");
        assert_eq!(grad_an.len(), theta_dim, "{label} {probe}: gradient dimension");
        let cost_value_path = fixture
            .evaluate(theta, &options, Some(&anchor), gam_problem::EvalMode::ValueOnly)
            .result
            .objective;
        eprintln!(
            "[{label} {probe}] COST an={cost_an:+.10e} value_path={cost_value_path:+.10e} diff={:.3e}",
            (cost_an - cost_value_path).abs()
        );
        let first_direction = match scope {
            CtnFdScope::AllDirections => 0,
            CtnFdScope::PsiOnly => fixture.rho_dim,
        };
        for j in first_direction..theta_dim {
            let is_psi = j >= fixture.rho_dim;
            let measured = ridders_derivative(
                |t| {
                    let mut probe_theta = theta.clone();
                    probe_theta[j] += t;
                    fixture
                        .evaluate(
                            &probe_theta,
                            &options,
                            Some(&anchor),
                            gam_problem::EvalMode::ValueOnly,
                        )
                        .result
                        .objective
                },
                ridders,
            );
            let fd = measured.value;
            let analytic_j = grad_an[j];
            let denom = fd.abs().max(analytic_j.abs()).max(abs_floor);
            let rel = (analytic_j - fd).abs() / denom;
            let verdict = measured.judge(analytic_j, rel_tol, abs_floor);
            let kind = if is_psi { "psi" } else { "rho" };
            eprintln!(
                "[{label} {probe}] {kind} j={j} an={analytic_j:+.6e} fd={fd:+.6e} rel={rel:.3e} \
                 unc={:.3e} step={:.1e} order={} {verdict:?}",
                measured.uncertainty, measured.step, measured.order,
            );
            if verdict != FdVerdict::Agree {
                eprintln!("[{label} {probe}] {kind} j={j} LADDER {}", measured.ladder_report());
            }
            match verdict {
                FdVerdict::Unresolved => {}
                FdVerdict::Disagree => violations.push(format!(
                    "{probe} {kind} j={j}: analytic={analytic_j:+.6e} fd={fd:+.6e} rel={rel:.3e} \
                     (oracle unc={:.3e} at h={:.1e}, order {})",
                    measured.uncertainty, measured.step, measured.order
                )),
                FdVerdict::Agree => {
                    if is_psi {
                        worst_psi_rel = worst_psi_rel.max(rel);
                    }
                }
            }
        }
    }
    CtnKappaFdReport {
        pass: violations.is_empty(),
        violations,
        worst_psi_rel,
    }
}

/// gam#3173: a walk whose starts agreed follows one mode from step to step. Its last point is
/// solved from every start again, and so is every point the certificate moves on to: only an
/// accepted step lets a mode be followed. Here the length scale moves alone.
#[test]
fn nothing_is_followed_before_the_walk_has_accepted_a_step_3173() {
    use std::sync::atomic::Ordering;
    let fixture = build_fixture(DuchonNullspaceOrder::Linear, 2.0, 3, 240, 10);
    let options = fixture.options();
    let mut theta = Array1::<f64>::zeros(fixture.rho_dim + 1);
    let seed = fixture.geometry_at(&theta);
    let rho = seed.family.penalty_scale_log_lambdas().expect("penalty-scale ρ seed");
    theta.slice_mut(s![..fixture.rho_dim]).assign(&rho);
    let fixed_start = CustomFamilyWarmStart::from_cached_beta(
        &[seed.blocks[0].design.ncols()],
        seed.blocks[0].initial_beta.as_ref().expect("the block's own start"),
    )
    .expect("a start of the block's width");

    let signals = crate::exact_mode_branch::OuterWalkSignals::default();
    let mut branch = ExactCoefficientModeBranch::new(signals.clone());
    let mut follows = |psi: f64| {
        let eval_mode = gam_problem::EvalMode::ValueAndGradient;
        theta[fixture.rho_dim] = psi;
        let geometry = fixture.geometry_at(&theta);
        let (_, mut starts) = branch.candidates(eval_mode, &theta, &rho);
        starts.push(Some(fixed_start.clone()));
        let mode = evaluate_custom_family_joint_hyper_best_mode_shared(
            &geometry.family,
            &geometry.blocks,
            &options,
            &rho,
            Arc::clone(&geometry.hyper_layout),
            &starts,
            eval_mode,
        )
        .expect("the convex criterion has a mode")
        .result
        .warm_start;
        let followed = mode.was_followed();
        branch.record_value(eval_mode, &theta, mode, true);
        followed
    };
    let accept_step = || signals.accepted_steps.fetch_add(1, Ordering::Relaxed);

    assert!(!follows(0.0));
    assert!(!follows(0.1), "no step is accepted yet");
    accept_step();
    assert!(follows(0.2), "the starts agreed at the last step");
    accept_step();
    signals.walk_resets.fetch_add(1, Ordering::Relaxed);
    assert!(!follows(0.2), "the walk's last point");
    assert!(!follows(0.21), "a step of the certificate");
    accept_step();
    assert!(follows(0.22), "the next walk follows again");
}

/// The shipped large-scale CTN preprocessor chart: hybrid Duchon–Matérn with
/// the constant-only null space and spectral power 9, in three PC dimensions.
#[test]
fn ctn_exact_joint_gradient_matches_fd_duchon_order0_power9() {
    let fixture = build_fixture(DuchonNullspaceOrder::Zero, 9.0, 3, 240, 10);
    let CtnKappaFdReport { pass, violations, worst_psi_rel } =
        ctn_kappa_fd_driver("ctn_duchon_order0_power9_3d", &fixture, CtnFdScope::AllDirections);
    assert!(
        pass,
        "transformation-normal exact-joint gradient (order=0, power=9) disagrees with the \
         criterion; worst_psi_rel={worst_psi_rel:.3e}\n  {}",
        violations.join("\n  ")
    );
}

/// The `Linear` null-space control at the same power: the order the rest of
/// the Duchon ψ gates pin.
#[test]
fn ctn_exact_joint_gradient_matches_fd_duchon_linear_power2() {
    // Power 2 at 3-D (see `duchon_hybrid_psi_components_match_fd_linear_power2_3d`):
    // with `2p ≥ d` the power-9 hybrid kernel is a cancelling partial-fraction
    // sum and the objective is not smooth in ψ; power 2 is the well-conditioned
    // `Linear` control at this dimension.
    let fixture = build_fixture(DuchonNullspaceOrder::Linear, 2.0, 3, 240, 10);
    let CtnKappaFdReport { pass, violations, worst_psi_rel } =
        ctn_kappa_fd_driver("ctn_duchon_linear_power2_3d", &fixture, CtnFdScope::AllDirections);
    assert!(
        pass,
        "transformation-normal exact-joint gradient (order=1, power=2, 3-D) disagrees with the \
         criterion; worst_psi_rel={worst_psi_rel:.3e}\n  {}",
        violations.join("\n  ")
    );
}

/// Rows for the 16-D fixtures: the row-center sweeps take the certified
/// radial-profile path once `n · k ≥ RADIAL_PROFILE_MIN_PAIRS` (16 384), so
/// with 24 centers 700 rows (16 800 pairs) is the smallest fixture that runs
/// the production path, and every extra row is a pure ladder cost.
const CTN_16D_ROWS: usize = 700;

/// The benchmark's own shape: sixteen PC axes, 24 farthest-point centers, and
/// enough rows that the row-center sweeps take the certified radial-profile
/// path. This is the chart `gam fit --transformation-normal` runs in
/// `bench/large_scale`, where the shipped binary's line searches fail.
#[test]
fn ctn_exact_joint_gradient_matches_fd_duchon_order0_power9_16d() {
    let fixture = build_fixture(DuchonNullspaceOrder::Zero, 9.0, 16, CTN_16D_ROWS, 24);
    let CtnKappaFdReport { pass, violations, worst_psi_rel } =
        ctn_kappa_fd_driver("ctn_duchon_order0_power9_16d", &fixture, CtnFdScope::PsiOnly);
    assert!(
        pass,
        "transformation-normal exact-joint gradient (order=0, power=9, 16-D) disagrees with \
         the criterion; worst_psi_rel={worst_psi_rel:.3e}\n  {}",
        violations.join("\n  ")
    );
}

/// The benchmark's CTN preprocessor exactly: the formula-built term carries
/// the Primary penalty only.
#[test]
fn ctn_exact_joint_gradient_matches_fd_duchon_order0_power9_16d_formula_penalties() {
    let fixture = build_fixture_with_penalties(
        DuchonNullspaceOrder::Zero,
        9.0,
        16,
        CTN_16D_ROWS,
        24,
        DuchonOperatorPenaltySpec::all_disabled(),
    );
    let CtnKappaFdReport { pass, violations, worst_psi_rel } =
        ctn_kappa_fd_driver("ctn_duchon_order0_power9_16d_formula", &fixture, CtnFdScope::PsiOnly);
    assert!(
        pass,
        "transformation-normal exact-joint gradient (order=0, power=9, 16-D, Primary-only) disagrees \
         with the criterion; worst_psi_rel={worst_psi_rel:.3e}\n  {}",
        violations.join("\n  ")
    );
}

/// The `Linear` null-space control at the benchmark shape.
#[test]
fn ctn_exact_joint_gradient_matches_fd_duchon_linear_power9_16d() {
    let fixture = build_fixture(DuchonNullspaceOrder::Linear, 9.0, 16, CTN_16D_ROWS, 24);
    let CtnKappaFdReport { pass, violations, worst_psi_rel } =
        ctn_kappa_fd_driver("ctn_duchon_linear_power9_16d", &fixture, CtnFdScope::PsiOnly);
    assert!(
        pass,
        "transformation-normal exact-joint gradient (order=1, power=9, 16-D) disagrees with \
         the criterion; worst_psi_rel={worst_psi_rel:.3e}\n  {}",
        violations.join("\n  ")
    );
}

/// gam#3171: the monotonicity cone's rows are the covariate design rows, so they move with the
/// Duchon length scale, and the constrained Laplace term's outer derivatives contract that
/// motion. The rate the family publishes is graded against a Ridders central difference of the
/// rows themselves, which needs no fit and no criterion evaluation: the rows are a function of
/// the chart alone.
///
/// The whole matrix is graded through fixed contractions `uᵀA v` rather than entry by entry. A
/// cone on this fixture is `n·(p_resp − 1)` by `p_resp·p_cov` and a per-entry ladder would run
/// one Ridders sweep per entry; a contraction against dense deterministic vectors misses only a
/// rate whose whole error lies in the orthogonal complement of `u ⊗ v`, and two independent
/// pairs are differenced so that a single unlucky pair cannot be the verdict.
#[test]
fn ctn_monotonicity_cone_psi_rate_matches_central_differences_3171() {
    let fixture = build_fixture(DuchonNullspaceOrder::Linear, 2.0, 3, 240, 10);
    let theta_dim = fixture.rho_dim + 1;
    let mut theta = Array1::<f64>::zeros(theta_dim);
    theta[fixture.rho_dim] = 0.15;

    // The cone's rows at ψ, in the joint coefficient space of block 0, with the states the value
    // hook validates its width against. The rows are β-free (the cone is `Ψ_i·A[k,:] ≥ 0` with
    // `b ≡ 0`), so a zero state carries the same rows any mode does.
    let cone_rows = |theta: &Array1<f64>| -> Array2<f64> {
        let geometry = fixture.geometry_at(theta);
        let spec = &geometry.blocks[0];
        let states = vec![ParameterBlockState {
            beta: Array1::<f64>::zeros(spec.design.ncols()),
            eta: Array1::<f64>::zeros(spec.design.nrows()),
        }];
        geometry
            .family
            .block_linear_constraints(&states, 0, spec)
            .expect("CTN monotonicity cone")
            .expect("the fixture's response basis carries a monotone block")
            .to_dense()
            .expect("cone rows")
            .a
    };

    let base_rows = cone_rows(&theta);
    let (q, p) = base_rows.dim();
    assert!(q > 0 && p > 0, "the fixture's cone is non-empty");

    // Deterministic dense contractions: an alternating-sign ramp and a coprime-stride ramp, both
    // normalized, so neither is orthogonal to a coordinate direction of the other.
    let contraction = |len: usize, pair: usize| -> Array1<f64> {
        let mut v = Array1::<f64>::zeros(len);
        for (index, slot) in v.iter_mut().enumerate() {
            let phase = (index * (2 * pair + 1) + pair) % 7;
            *slot = ((phase as f64) - 3.0) * if index % 2 == 0 { 1.0 } else { -1.0 };
        }
        let norm = v.dot(&v).sqrt();
        assert!(norm > 0.0, "contraction {pair} is non-degenerate");
        v / norm
    };

    let geometry = fixture.geometry_at(&theta);
    let spec = &geometry.blocks[0];
    let states = vec![ParameterBlockState {
        beta: Array1::<f64>::zeros(spec.design.ncols()),
        eta: Array1::<f64>::zeros(spec.design.nrows()),
    }];
    let psi_dim = geometry.hyper_layout.len();
    assert_eq!(psi_dim, 1, "the isotropic fixture carries one ψ axis");

    let ridders = RiddersConfig::default();
    let rel_tol = 5e-3_f64;
    let abs_floor = 1e-6_f64;
    let mut violations: Vec<String> = Vec::new();

    for psi_index in 0..psi_dim {
        let rate = geometry
            .family
            .block_linear_constraint_psi_derivative(
                &states,
                &geometry.blocks,
                geometry.hyper_layout.as_ref(),
                0,
                psi_index,
            )
            .expect("CTN monotonicity cone psi rate")
            .expect("a CTN psi axis moves the covariate design the cone is built on")
            .to_dense()
            .expect("cone rate rows")
            .a;
        assert_eq!(
            rate.dim(),
            (q, p),
            "the rate differentiates the rows it is the rate of"
        );
        assert!(
            rate.iter().all(|value| value.is_finite()),
            "psi {psi_index}: the cone rate is finite"
        );

        // A relative tolerance on `uᵀAv` is a bar on the CONTRACTION, not on `A`. Whether the
        // contraction is a fair proxy for the entry scale of `A` or a cancelling one decides
        // how tight `rel_tol` actually is, and that is `|uᵀAv| / ‖A‖_F` — printed beside the
        // verdict, unconditionally, so a red can be read without re-running.
        let rate_norm = rate.iter().map(|value| value * value).sum::<f64>().sqrt();

        for pair in 0..2 {
            let left = contraction(q, pair);
            let right = contraction(p, pair + 1);
            let analytic = left.dot(&rate.dot(&right));
            let measured = ridders_derivative(
                |step| {
                    let mut probe = theta.clone();
                    probe[fixture.rho_dim + psi_index] += step;
                    left.dot(&cone_rows(&probe).dot(&right))
                },
                ridders,
            );
            let fd = measured.value;
            let denom = fd.abs().max(analytic.abs()).max(abs_floor);
            let rel = (analytic - fd).abs() / denom;
            let verdict = measured.judge(analytic, rel_tol, abs_floor);
            eprintln!(
                "[cone-psi-rate 3171] psi={psi_index} pair={pair} an={analytic:+.6e} \
                 fd={fd:+.6e} rel={rel:.3e} unc={:.3e} step={:.1e} order={} \
                 |rate|_F={rate_norm:.6e} an_over_norm={:.3e} {verdict:?}",
                measured.uncertainty,
                measured.step,
                measured.order,
                analytic.abs() / rate_norm.max(f64::MIN_POSITIVE),
            );
            if verdict == FdVerdict::Disagree {
                violations.push(format!(
                    "psi={psi_index} pair={pair}: analytic={analytic:+.6e} fd={fd:+.6e} \
                     rel={rel:.3e}"
                ));
            }
        }
    }

    assert!(
        violations.is_empty(),
        "the CTN monotonicity cone's psi rate disagrees with a central difference of its own \
         rows\n  {}",
        violations.join("\n  ")
    );
}

/// gam#3171 — the attribution gate behind
/// `ctn_monotonicity_cone_psi_rate_matches_central_differences_3171`.
///
/// A Khatri-Rao cone's dense rows are LINEAR in its factor: `ConstraintSet::gather_rows`
/// delegates to `KhatriRaoConeConstraints::gather_rows`, which writes `Ψ_i` into the block of
/// coupled row `k` RAW — no unit-normalization, no row drop, no reorder (the canonicalization
/// that would normalize lives in `LinearInequalityConstraints::canonicalized`, which
/// `to_dense` does not call). The value cone and the rate cone are built with the same
/// `coupled_rows` and the same `p_left`, so row for row and column for column the cone gate
/// grades exactly one identity:
///
///     `cov_first_axis_row_chunk`  ==  `d/dψ` of the rows `covariate_dense_arc` materializes,
///
/// contracted against two fixed vector pairs. Nothing on the cone side can move it. This gate
/// grades the same two objects ENTRY BY ENTRY, so a red cone gate has an attribution.
///
/// `duchon_hybrid_psi_components_match_fd_linear_power2_3d` is the positive control: it holds
/// these same two objects, at this same Duchon configuration (Linear, power 2, 3-D, n = 240),
/// to this same bar, and differs in exactly ONE thing — it realizes ψ through the iso-κ
/// cache's `ensure_theta`, while this one realizes it through `geometry_at`, the build →
/// freeze → build that `fit_transformation_normal`'s `ensure_exact_geometry` performs on
/// every rebuild. A red here beside a green there indicts the CTN realizer, which the
/// criterion's own ψ gradient shares; a green here leaves the cone gate's contraction, whose
/// `|uᵀAv| / ‖A‖_F` that gate now prints.
///
/// The ψ axis is one-dimensional on this fixture, so an axis-indexing defect is excluded by
/// construction and only the chart is left.
#[test]
fn ctn_covariate_psi_jet_matches_the_realized_design_3171() {
    let fixture = build_fixture(DuchonNullspaceOrder::Linear, 2.0, 3, 240, 10);
    let theta_dim = fixture.rho_dim + 1;
    let mut theta = Array1::<f64>::zeros(theta_dim);
    theta[fixture.rho_dim] = 0.15;

    // The rows the cone is built on at ψ — literally the factor `block_linear_constraints`
    // hands `KhatriRaoConeConstraints::new`.
    let rows_at = |theta: &Array1<f64>| -> Array2<f64> {
        fixture
            .geometry_at(theta)
            .family
            .covariate_dense_arc()
            .expect("CTN covariate rows")
            .as_ref()
            .clone()
    };

    // The rate the family publishes for those rows, reached through the same accessor
    // `block_linear_constraint_psi_derivative` reaches it through.
    let geometry = fixture.geometry_at(&theta);
    assert_eq!(
        geometry.hyper_layout.len(),
        1,
        "the isotropic fixture carries one ψ axis"
    );
    let (axis_block, _, deriv) = geometry
        .hyper_layout
        .design_derivative(0)
        .expect("the CTN ψ axis moves a block's covariate design");
    assert_eq!(axis_block, 0, "the CTN covariate design is block 0's");
    let op = deriv
        .implicit_operator
        .as_ref()
        .and_then(|op| op.as_any().downcast_ref::<TensorKroneckerPsiOperator>())
        .expect("CTN tensor psi derivatives stay operator-backed");
    let n_rows = geometry.family.response_val_basis.nrows();
    let analytic = op
        .cov_first_axis_row_chunk(deriv.implicit_axis, 0..n_rows)
        .expect("CTN covariate first-axis rows");
    let value = rows_at(&theta);
    assert_eq!(
        analytic.dim(),
        value.dim(),
        "the rate differentiates the rows it is the rate of"
    );

    // One Ridders ladder over the realized rows: each rung realizes the geometry twice, and
    // every entry is Neville-extrapolated along it together with the ladder's own error
    // estimate. No inner solve runs here — the rows are a function of the chart alone — so the
    // ladder costs `2 · rungs` design realizations, not `2 · rungs` criterion evaluations.
    let config = RiddersConfig::default();
    let mut ladder: Vec<Array2<f64>> = Vec::with_capacity(config.rungs);
    let mut step = config.initial_step;
    for _ in 0..config.rungs {
        let mut forward = theta.clone();
        forward[fixture.rho_dim] += step;
        let mut backward = theta.clone();
        backward[fixture.rho_dim] -= step;
        ladder.push((rows_at(&forward) - rows_at(&backward)) / (2.0 * step));
        step /= config.shrink;
    }
    let mut measured = Array2::<f64>::zeros(value.raw_dim());
    let mut uncertainty = Array2::<f64>::zeros(value.raw_dim());
    for i in 0..measured.nrows() {
        for j in 0..measured.ncols() {
            let mut rung = 0usize;
            let entry = ridders_from_stencil(
                |_| {
                    let rung_value = ladder[rung][(i, j)];
                    rung += 1;
                    rung_value
                },
                config,
                StencilErrorPowers::Even,
            );
            measured[(i, j)] = entry.value;
            uncertainty[(i, j)] = entry.uncertainty;
        }
    }

    let frobenius = |matrix: &Array2<f64>| matrix.iter().map(|v| v * v).sum::<f64>().sqrt();
    let scale = frobenius(&measured).max(f64::MIN_POSITIVE);
    let rel_gap = frobenius(&(&analytic - &measured)) / scale;
    let rel_uncertainty = frobenius(&uncertainty) / scale;
    let norm_ratio = frobenius(&analytic) / scale;
    // Worst single entry too: a Frobenius gap is dominated by whatever carries the norm, and
    // a defect confined to the ψ-independent null-space columns would hide inside it.
    let (worst_entry, worst_gap) = analytic.indexed_iter().zip(measured.iter()).fold(
        ((0usize, 0usize), 0.0_f64),
        |(worst_at, worst), ((index, an), fd)| {
            let gap = (an - fd).abs();
            if gap > worst { (index, gap) } else { (worst_at, worst) }
        },
    );
    eprintln!(
        "[ctn-psi-jet 3171] rows={} cols={} |an|_F={:.6e} |fd|_F={:.6e} rel_gap={rel_gap:.3e} \
         rel_unc={rel_uncertainty:.3e} norm_ratio={norm_ratio:.3e} worst_entry={worst_entry:?} \
         worst_gap={worst_gap:.3e}",
        value.nrows(),
        value.ncols(),
        frobenius(&analytic),
        frobenius(&measured),
    );

    // The bar is not chosen here. It is the one `assert_duchon_psi_components_at_axis` already
    // holds these two objects to at this Duchon configuration, so the two gates differ in the
    // realizer alone and a red here names it. The ladder's own error counts against the gap
    // (`|an − true| ≤ |an − fd| + |fd − true|`), so a pass means the published jet is within
    // the bar of the TRUE derivative of the realized rows.
    let control_bar = 1.0e-4_f64;
    assert!(
        rel_gap + rel_uncertainty < control_bar,
        "the CTN realizer's covariate rows move by {rel_gap:.3e} ± {rel_uncertainty:.3e} more \
         than the jet the monotonicity cone's psi rate publishes (norm ratio {norm_ratio:.3e}, \
         worst entry {worst_entry:?} off by {worst_gap:.3e}); \
         duchon_hybrid_psi_components_match_fd_linear_power2_3d holds the same two objects at \
         the same configuration to {control_bar:.1e} through the iso-κ realizer"
    );
}
