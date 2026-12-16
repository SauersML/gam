// End-to-end finite-difference oracles for the isotropic-κ (log-κ) joint REML
// outer gradient on real Duchon / Matérn spatial smooths — the #901 gate.
//
// These tests are the headline reproduction #901 was filed against: they
// differentiate the *production* joint REML cost (`evaluate_cost_only`) by
// central finite differences in ρ=log λ and ψ=log κ, and compare it against
// the analytic outer gradient the κ-optimizer actually follows
// (`evaluate_joint_reml_outer_eval_at_theta`). The bug class #901 tracks — the
// range(Sλ)-projected logdet dropping both the penalty-null Schur curvature
// (ρ sign flips) and the moving-subspace dU_S/dψ term (~1e5 ψ blow-ups) — is a
// REML-criterion gradient error that ONLY surfaces on a non-Gaussian GLM
// spatial smooth with a genuinely rank-deficient penalty subspace, which the
// synthetic-matrix unit tests in `gam-custom-family` cannot exercise.
//
// The fixture set was authored in the pre-#1521 monolith under
// `tests/src_modules/smooths/smooth_design_assembly_constraint_tests.rs`. The
// #1521 crate carve moved its private dependencies
// (`SingleBlockExactJointDesignCache`, `try_build_spatial_log_kappa_hyper_dirs`,
// `evaluate_joint_reml_outer_eval_at_theta`, `external_opts_for_design`,
// `spatial_dims_per_term`, `spatial_length_scale_term_indices`,
// `try_build_spatial_term_log_kappa_derivative`) DOWN into the gam-models
// `fit_orchestration::drivers` module, but #1601 commented the test `include!`
// out of `gam_terms::smooth::tests` "for relocation" and the relocation never
// happened — so the #901 gate compiled into NO binary. It is re-homed here,
// where every private driver symbol is in scope via `use super::*` (the
// `design_construction.rs` + `spatial_optimization.rs` files are `include!`d
// flat into one module namespace), and the only cross-crate paths
// (`crate::estimate::ExternalJointHyperEvaluator`,
// `crate::solver::rho_optimizer::OuterEvalOrder`) are rewritten to their carved
// homes `gam_solve::estimate` / `gam_solve::rho_optimizer`.
#[cfg(test)]
mod iso_kappa_reml_gradient_fd_tests {
    use super::*;
    use super::test_support::SingleBlockExactJointDesignCacheTestExt;
    use gam_terms::basis::{
        DuchonBasisSpec, DuchonNullspaceOrder, DuchonOperatorPenaltySpec, OperatorPenaltySpec, MaternBasisSpec, MaternNu,
        OneDimensionalBoundary, SpatialIdentifiability,
    };
    use gam_test_support::FdDerivativeJudgement;
    use gam_linalg_test_support::numeric_derivative::{RiddersConfig, StencilErrorPowers, ridders_from_stencil};
    use ndarray::{Array1, Array2, s};

/// gam#2735 — the PER-AXIS ψ gate, and the reason it lives beside the
/// isotropic one rather than in `gam-terms`.
///
/// The unit gate in `zz_duchon_axis_psi_2735_tests` verifies the per-axis
/// derivative of each penalty BLOCK. That is necessary and not sufficient: the
/// outer REML gradient the κ-optimizer follows also carries the design
/// derivative, the `tr(S⁺ Ṡ)` log-determinant term, and the moving-subspace
/// contribution, none of which a block-level test can see. This runs the SAME
/// self-certifying Ridders oracle the isotropic arm is gated by — central
/// differences of the production criterion `evaluate_cost_only` against
/// `evaluate_joint_reml_outer_eval_at_theta` — over a θ whose ψ half is now
/// TWO raw per-axis coordinates rather than one isotropic log-κ.
///
/// The fixture's own topology assertion (`dims_per_term == [2]`) is half the
/// gate: a regression that re-froze Duchon anisotropy would fail there, before
/// any gradient is compared.
#[test]
fn aniso_psi_duchon_gaussian_joint_gradient_matches_finite_difference_2735() {
    let IsoKappaFdReport { pass, worst_psi_rel: worst, violations, .. } = iso_kappa_fd_variant_driver(
        "duchon_gaussian_aniso_2d",
        80,
        LikelihoodSpec::gaussian_identity(),
        false,
        false,
        &[],
    );
    assert!(
        pass,
        "anisotropic Duchon Gaussian n=80 per-axis ψ FD failed; worst_psi_rel={worst:.3e}\n  {}",
        violations.join("\n  ")
    );
}

/// gam#979 — the benchmark's marginal-slope arms enrol PER-AXIS ψ on the
/// 16-D order-0 power-9 Duchon term (38 outer coordinates, 32 of them ψ), and
/// the pinned post-fix rigid arm stalled with `|g| ≈ 2.6` over its last thirty
/// BFGS iterations while every step passed the strong-Wolfe test — the
/// signature of a direction that is not the gradient. Every other gate here
/// is isotropic; this one differentiates all sixteen per-axis coordinates of
/// the charted design and the charted operator penalties at the benchmark's
/// shape.
#[test]
fn aniso_psi_duchon_order0_power9_16d_gaussian_identity_fd() {
    let IsoKappaFdReport { pass, worst_psi_rel: worst, violations, .. } = iso_kappa_fd_variant_driver(
        "duchon_gaussian_aniso_order0_power9_16d_centers24",
        1700,
        LikelihoodSpec::gaussian_identity(),
        false,
        false,
        &[],
    );
    assert!(
        pass,
        "anisotropic 16-D order-0 power-9 Duchon Gaussian per-axis ψ FD failed; worst_psi_rel={worst:.3e}\n  {}",
        violations.join("\n  ")
    );
}

/// gam#979 — the production configuration of the benchmark's term, exactly:
/// 16-D, order 0, power 9, 24 centers, Primary penalty only (the formula
/// builder's `all_disabled()` operator penalties), isotropic ψ (the CTN
/// preprocessor's arm).
#[test]
fn iso_kappa_duchon_order0_power9_16d_noops_gaussian_identity_fd() {
    let IsoKappaFdReport { pass, worst_psi_rel: worst, violations, .. } = iso_kappa_fd_variant_driver(
        "duchon_gaussian_order0_power9_16d_centers24_noops",
        1700,
        LikelihoodSpec::gaussian_identity(),
        false,
        false,
        &[],
    );
    assert!(
        pass,
        "16-D order-0 power-9 Primary-only iso-κ FD failed; worst_psi_rel={worst:.3e}\n  {}",
        violations.join("\n  ")
    );
}

/// gam#979 — the marginal-slope arms' configuration: the same term with the
/// CLI's `--scale-dims` sentinel, which enrols sixteen per-axis ψ coordinates
/// (the rigid arm's outer problem has 32 of them on two such terms, and its
/// BFGS stalled at `|g| ≈ 2.6` with every strong-Wolfe step accepted).
#[test]
fn aniso_psi_duchon_order0_power9_16d_noops_scaledims_gaussian_identity_fd() {
    let IsoKappaFdReport { pass, worst_psi_rel: worst, violations, .. } = iso_kappa_fd_variant_driver(
        "duchon_gaussian_scaledims_order0_power9_16d_centers24_noops",
        1700,
        LikelihoodSpec::gaussian_identity(),
        false,
        false,
        &[],
    );
    assert!(
        pass,
        "16-D order-0 power-9 Primary-only per-axis ψ FD failed; worst_psi_rel={worst:.3e}\n  {}",
        violations.join("\n  ")
    );
}

#[test]
fn iso_kappa_duchon_binomial_probit_joint_gradient_matches_finite_difference() {
    let IsoKappaFdReport { pass, worst_psi_rel: worst, violations, .. } = iso_kappa_fd_variant_driver(
        "duchon_probit_n80",
        80,
        LikelihoodSpec::binomial_probit(),
        false,
        false,
        &[],
    );
    assert!(
        pass,
        "Duchon BinomialProbit n=80 FD failed; worst_psi_rel={worst:.3e}\n  {}",
        violations.join("\n  ")
    );
}

/// Shared driver for iso-κ joint REML gradient FD variants. Returns the
/// worst psi rel_err across the four theta probes (zero / psi_only / base /
/// alt) and panics with full violations only if `assert_pass` is true.
/// Knobs let one-at-a-time variants of the original BinomialProbit Duchon
/// failure isolate which dimension triggers the analytic-vs-FD blow-up.
///
/// `well_conditioned` selects a label set that keeps the inner probit fit well
/// inside the smooth IRLS regime (μ near ½, max|η| small). This matters at
/// small n: the analytic ψ=log κ outer gradient is mathematically exact (the
/// #901 intrinsic-pseudo-logdet kernel), but its GLM cubic-curvature trace term
/// `tr(H_pen⁺ · Xᵀdiag(c⊙X_ψβ̂)X)` is the near-cancellation of two O(10³) halves,
/// so it amplifies the inner PIRLS stationarity floor (‖g‖≈2e-6, the LM-ridge
/// noise floor on near-separable binary data) by ~1.5e3 ≈ 3e-3. Under genuine
/// near-separation (max|η|≈8.8 at n=20 with the original boundary-split labels)
/// BOTH the analytic gradient and the FD oracle inherit that floor on the
/// converged β̂, and their independent ~2e-6 errors blow up to ~1e-2 in the
/// amplified cubic — the FD comparison is then ill-posed, not the gradient.
/// A balanced label set keeps the cancellation halves O(1) so the oracle
/// verifies the *gradient formula* rather than the *conditioning floor*. Proof:
/// the same n=20 Duchon-probit config matches FD to 6e-7 under balanced labels
/// vs 8e-3 under the separated labels (and ρ matches to 1e-5 in both).
///
/// `extra_rho_probes` appends probes at large ρ in addition to the historical
/// near-origin probes. Every historical probe sits at ‖ρ‖ ≤ 1, but the
/// asymptote-rail certificate (#2348) that decides whether a railed joint fit
/// may be minted reads the gradient AT the rail — so the analytic gradient in
/// the only region the certificate consults had never been FD-checked by any
/// gate. Pass `&[]` for the historical probe set. `#2425`.
/// What one run of the iso-κ FD probe grid concluded.
///
/// A struct rather than a tuple because the fourth thing a caller needs is
/// `unresolved` — the components the oracle declined to judge — and a gate that
/// asserts only `violations.is_empty()` cannot tell "everything agreed" from
/// "nothing could be measured". Both are named here so neither can be read as
/// the other.
struct IsoKappaFdReport {
    pass: bool,
    worst_psi_rel: f64,
    violations: Vec<String>,
    unresolved: Vec<String>,
    /// How many components the oracle resolved AND judged. `pass` already
    /// folds `judged > 0` in, but folded it cannot be read back: a gate that
    /// prints `violations` on a false `pass` prints an empty list when the
    /// truth is that nothing was measured. Named here so a gate can assert
    /// non-vacuity in its own sentence.
    judged: usize,
    /// Each probe's analytic outer gradient, by probe name, for gates that
    /// read the gradient itself rather than its agreement (#2450).
    analytic_by_probe: Vec<(String, Array1<f64>)>,
}

fn iso_kappa_fd_variant_driver(
    label: &str,
    n: usize,
    family: LikelihoodSpec,
    skip_psi: bool,
    well_conditioned: bool,
    extra_rho_probes: &[f64],
) -> IsoKappaFdReport {
    let fixture = build_iso_kappa_fixture(label, n, family, well_conditioned);
    let report =
        iso_kappa_fd_variant_driver_on(&fixture, label, skip_psi, extra_rho_probes, &[]);
    // Every component the oracle declined to judge is printed by name, so a
    // green verdict can be read together with what it did NOT measure.
    for row in &report.unresolved {
        eprintln!("[{label} UNRESOLVED] {row}");
    }
    report
}

/// The realized fixture behind [`iso_kappa_fd_variant_driver`], split out so a
/// targeted diagnostic can probe ONE θ with its own finite-difference stencil
/// instead of re-running the driver's whole probe grid at the driver's single
/// hard-wired step. Everything here is a pure function of
/// `(label, n, family, well_conditioned)`.
struct IsoKappaFixture {
    data: Array2<f64>,
    y: Array1<f64>,
    weights: Array1<f64>,
    offset: Array1<f64>,
    family: LikelihoodSpec,
    frozen: TermCollectionSpec,
    frozen_design: TermCollectionDesign,
    spatial_terms: Vec<usize>,
    dims_per_term: Vec<usize>,
    rho_dim: usize,
    psi_dim: usize,
}

fn build_iso_kappa_fixture(
    label: &str,
    n: usize,
    family: LikelihoodSpec,
    well_conditioned: bool,
) -> IsoKappaFixture {
    // A `"*_2d"` label builds an ordinary 2-D feature cloud (the production
    // `matern(x1, x2)` regime: operator triplet {mass, tension, stiffness}, with
    // the per-axis tension and mixed-curvature stiffness blocks that only carry
    // cross-axis structure when d ≥ 2). This is the fast unit-level reproduction
    // of the #1122 stall, whose end-to-end pin is
    // `matern_2d_iso_kappa_outer_gradient_matches_fd`.
    let d = duchon_dims_from_label(label);
    let two_d = d >= 2;
    // gam#2735: the anisotropic arm enrols `d` per-axis ψ coordinates instead
    // of one isotropic log-κ, so the same oracle differentiates every one of
    // them. Only meaningful for `d ≥ 2`.
    let aniso = (label.contains("_aniso") || label.contains("_scaledims")) && two_d;
    let mut data = Array2::<f64>::zeros((n, d));
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let t = i as f64 / (n as f64 - 1.0);
        data[[i, 0]] = t;
        let eta = if two_d {
            // A low-discrepancy second axis (golden-ratio fill) keeps the 2-D
            // cloud well-spread, and a genuinely 2-D truth exercises both the
            // signal and the cross-axis curvature blocks.
            let t2 = (i as f64 * 0.618_033_988_749_894_9).fract();
            data[[i, 1]] = t2;
            // gam#979 — axes beyond the second are the large-scale benchmark's
            // standardized-PC regime: a low-discrepancy fill per axis (distinct
            // irrational multipliers, so no two axes alias), spread to the
            // ±2 range of a standardized coordinate rather than [0, 1]. The
            // truth picks up a mild contribution from every extra axis so no
            // kernel direction is degenerate at the seed.
            let mut extra = 0.0;
            for a in 2..d {
                let multiplier = ((a + 2) as f64 * 2.0 + 1.0).sqrt().fract();
                let value = 4.0 * ((i as f64 * multiplier).fract() - 0.5);
                data[[i, a]] = value;
                extra += 0.1 * (3.0 * value + a as f64).sin();
            }
            1.4 * (2.0 * std::f64::consts::PI * t).sin()
                + 0.9 * (2.0 * std::f64::consts::PI * t2).cos()
                + 0.5 * (t - 0.5)
                + extra
        } else {
            1.4 * (2.0 * std::f64::consts::PI * t).sin() + 0.5 * (t - 0.5)
        };
        let raw = eta + 0.7 * (3.7 * (i as f64) + 1.0).sin();
        y[i] = if family.is_gaussian_identity() {
            raw
        } else if well_conditioned {
            // Smooth, non-separating Bernoulli labels: a deterministic
            // logistic-probability threshold against a fixed phase grid keeps
            // the fitted μ away from {0,1} so the inner Newton system — and the
            // cubic-curvature ψ-trace built from it — stays well-conditioned.
            let p = 1.0 / (1.0 + (-0.6 * (2.0 * std::f64::consts::PI * t).sin()).exp());
            let u = 0.5 * ((5.0 * (i as f64) + 0.5).sin() + 1.0);
            if u < p { 1.0 } else { 0.0 }
        } else if raw > 0.0 {
            1.0
        } else {
            0.0
        };
    }
    let weights = Array1::ones(n);
    let offset = Array1::zeros(n);
    // Duchon is the historical iso-κ FD probe basis; a `"matern_*"` label
    // routes the Matérn ν=5/2 kernel instead so the same gold-standard
    // analytic-vs-FD outer-gradient check covers the Matérn iso-κ REML
    // gradient assembly (which has no other end-to-end FD pin). Thin-plate
    // is deliberately excluded from κ-axis enrollment (see
    // `spatial_term_supports_hyper_optimization`).
    let basis = if label.starts_with("matern") {
        SmoothBasisSpec::Matern {
            feature_cols: (0..d).collect(),
            spec: MaternBasisSpec {
                center_strategy: CenterStrategy::FarthestPoint { num_centers: 8 },
                periodic: None,
                length_scale: gam_terms::basis::MaternLengthScale::auto_resolved(1.0),
                nu: MaternNu::FiveHalves,
                include_intercept: false,
                // The realized Matérn design ALWAYS carries the operator triplet
                // ({mass, tension, stiffness}, see
                // `matern_operator_penalty_triplet_at_length_scale`); the
                // `double_penalty` flag selects the COLD-build value-path penalty
                // but the κ-optimizer re-keys onto the operator triplet either
                // way. A `"*_dp"` label keeps the production default
                // `double_penalty: true` to mirror `matern(x1, x2)` exactly.
                double_penalty: label.contains("_dp"),
                identifiability: MaternIdentifiability::CenterSumToZero,
                aniso_log_scales: None,
            },
            input_scale: None,
        }
    } else {
        SmoothBasisSpec::Duchon {
            feature_cols: (0..d).collect(),
            spec: DuchonBasisSpec {
                radial_reparam: None,
                periodic: None,
                center_strategy: CenterStrategy::FarthestPoint {
                    num_centers: duchon_centers_from_label(label),
                },
                length_scale: Some(gam_terms::basis::MaternLengthScale::auto_resolved(1.0)),
                // gam#979 — the label can move the hybrid's two integer orders
                // off the historical `(Linear, 1)` pair. `bench/large_scale`'s
                // shared CTN preprocessor ships `duchon(pc1..pc16, order=0,
                // power=9, length_scale=1)`, i.e. `(Zero, 9)`: a Matérn-blend
                // whose polynomial null space is the constant alone. Every
                // Duchon ψ gate in this file and in `gam-terms` was pinned at
                // `Linear`, so an order-Zero-only defect in the κ chain had no
                // gate to fail; these two knobs let the same oracle walk the
                // shipped configuration.
                power: duchon_power_from_label(label),
                nullspace_order: duchon_nullspace_order_from_label(label),
                identifiability: SpatialIdentifiability::default(),
                // gam#2735 — an `"*_aniso*"` label asks for the per-axis η the
                // hybrid Duchon now enrols as OUTER ψ coordinates. The
                // contrasts are deliberately non-zero and unequal, so the
                // fixture starts away from the symmetric isotropic point
                // η = 0, which the Duchon forward keeps literal.
                aniso_log_scales: if label.contains("_scaledims") {
                    // gam#979 — the CLI's `--scale-dims` configuration: an
                    // all-zero η, kept literal by the Duchon forward (the
                    // isotropic start), exactly what the large-scale
                    // marginal-slope arms ship (32 per-axis ψ on two 16-D terms).
                    Some(vec![0.0; d])
                } else if aniso {
                    Some((0..d).map(|a| 0.25 - 0.5 * a as f64).collect())
                } else {
                    None
                },
                // gam#979 — a `duchon(...)` term written in a CLI FORMULA gets
                // `all_disabled()` operator penalties (`term_builder.rs`,
                // gam#1718), so the benchmark's terms carry the Primary penalty
                // only; `_noops` fixtures mirror that. Without the `_noops`
                // token the fixture keeps mass + tension, which is what makes
                // the operator-penalty jets observable.
                operator_penalties: if label.contains("_noops") {
                    DuchonOperatorPenaltySpec::all_disabled()
                } else {
                    DuchonOperatorPenaltySpec::default()
                },
                boundary: OneDimensionalBoundary::Open,
            },
            input_scale: None,
        }
    };
    let spec = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "variant_1d".to_string(),
            basis,
            shape: ShapeConstraint::None.into(),
            joint_null_rotation: None,
        }],
        level: Default::default(),
    };
    let design = build_term_collection_design(data.view(), &spec).unwrap_or_else(|e| panic!("{} failed: {:?}", "design", e));
    let frozen = freeze_term_collection_from_design(&spec, &design).unwrap_or_else(|e| panic!("{} failed: {:?}", "freeze", e));
    let frozen_design = build_term_collection_design(data.view(), &frozen).unwrap_or_else(|e| panic!("{} failed: {:?}", "frozen design", e));
    let spatial_terms = spatial_length_scale_term_indices(&frozen);
    let dims_per_term = spatial_dims_per_term(&frozen, &spatial_terms);
    // Isotropic κ: one log-κ axis regardless of feature dimension `d` (the 2-D
    // cloud still enrolls a single isotropic κ, not a per-axis η) — UNLESS the
    // term carries explicit per-axis contrasts, in which case gam#2735 enrols
    // one raw ψ_a per axis. This assertion is itself the enrollment gate: a
    // regression that re-froze Duchon anisotropy would report `[1]` here.
    let expected_dims = if aniso { vec![d] } else { vec![1] };
    assert_eq!(
        dims_per_term, expected_dims,
        "{label}: expect {expected_dims:?} spatial ψ axes"
    );
    let rho_dim = frozen_design.penalties.len();
    let psi_dim: usize = dims_per_term.iter().sum();
    assert!(psi_dim >= 1);
    eprintln!(
        "[{label} TOPOLOGY] d={d} rho_dim={rho_dim} psi_dim={psi_dim} \
         penalty_sources={:?}",
        frozen_design
            .penalties
            .iter()
            .map(|p| p.col_range.clone())
            .collect::<Vec<_>>()
    );

    IsoKappaFixture {
        data,
        y,
        weights,
        offset,
        family,
        frozen,
        frozen_design,
        spatial_terms,
        dims_per_term,
        rho_dim,
        psi_dim,
    }
}

/// `"*_order0*"` selects the constant-only Duchon null space (`p = 1`);
/// anything else keeps the historical `Linear` (`p = 2`) fixture (gam#979).
fn duchon_nullspace_order_from_label(label: &str) -> DuchonNullspaceOrder {
    if label.contains("_order0") {
        DuchonNullspaceOrder::Zero
    } else {
        DuchonNullspaceOrder::Linear
    }
}

/// `"*_power9*"` selects the spectral power the large-scale CTN preprocessor
/// ships; anything else keeps the historical `s = 1` fixture (gam#979).
fn duchon_power_from_label(label: &str) -> f64 {
    // `_power<N>` names the spectral power; absent, the historical fixtures
    // are power 1.
    label
        .split("_power")
        .nth(1)
        .and_then(|rest| {
            rest.chars()
                .take_while(char::is_ascii_digit)
                .collect::<String>()
                .parse::<f64>()
                .ok()
        })
        .unwrap_or(1.0)
}

/// `"*_16d*"` builds the benchmark's sixteen-PC cloud, `"*_2d"` the historical
/// two-axis fixture, anything else the 1-D line (gam#979).
fn duchon_dims_from_label(label: &str) -> usize {
    if label.contains("_16d") {
        16
    } else if label.contains("_3d") {
        3
    } else if label.ends_with("_2d") || label.contains("_2d_") {
        2
    } else {
        1
    }
}

/// `"*_centers24*"` selects the benchmark's 24 farthest-point centers; anything
/// else keeps the historical 8 (gam#979).
fn duchon_centers_from_label(label: &str) -> usize {
    if label.contains("_centers24") { 24 } else { 8 }
}

/// The `FitOptions` every iso-κ FD probe evaluates the production criterion
/// under: inference off, inner tolerance far below any gradient gap the oracle
/// resolves, and no shrinkage floor (so the criterion is the criterion, not a
/// regularized surrogate).
fn iso_kappa_fd_fit_options() -> FitOptions {
    FitOptions {
        compute_inference: false,
        max_iter: 200,
        tol: 1e-12,
        ..FitOptions::default()
    }
}

impl IsoKappaFixture {
    fn cache(&self) -> SingleBlockExactJointDesignCache<'_> {
        SingleBlockExactJointDesignCache::new(
            self.data.view(),
            self.frozen.clone(),
            self.frozen_design.clone(),
            self.spatial_terms.clone(),
            self.rho_dim,
            self.dims_per_term.clone(),
        )
        .unwrap_or_else(|e| panic!("{} failed: {:?}", "single-block cache", e))
    }

    fn evaluator<'a>(
        &'a self,
        external_opts: &'a ExternalOptimOptions,
    ) -> gam_solve::estimate::ExternalJointHyperEvaluator<'a> {
        gam_solve::estimate::ExternalJointHyperEvaluator::new(
            self.y.view(),
            self.weights.view(),
            &self.frozen_design.design,
            self.offset.view(),
            &self.frozen_design.penalties,
            external_opts,
            "iso-κ variant FD evaluator",
        )
        .unwrap_or_else(|e| panic!("{} failed: {:?}", "evaluator", e))
    }

    fn external_opts(&self) -> ExternalOptimOptions {
        external_opts_for_design(&self.family, &self.frozen_design, &iso_kappa_fd_fit_options())
    }
}

fn iso_kappa_fd_variant_driver_on(
    fixture: &IsoKappaFixture,
    label: &str,
    skip_psi: bool,
    extra_rho_probes: &[f64],
    only_probes: &[&str],
) -> IsoKappaFdReport {
    let IsoKappaFixture {
        data,
        rho_dim,
        psi_dim,
        ..
    } = fixture;
    let (rho_dim, psi_dim) = (*rho_dim, *psi_dim);
    let external_opts = fixture.external_opts();
    let mut cache = fixture.cache();
    let mut evaluator = fixture.evaluator(&external_opts);

    let cost_at = |theta: &Array1<f64>,
                   cache: &mut SingleBlockExactJointDesignCache<'_>,
                   evaluator: &mut gam_solve::estimate::ExternalJointHyperEvaluator<'_>|
     -> f64 {
        cache.ensure_theta(theta).unwrap_or_else(|e| panic!("{} failed: {:?}", "ensure_theta", e));
        let design = cache.design();
        evaluator
            .evaluate_cost_only(
                &design.design,
                &design.penalties,
                &design.nullspace_dims,
                design.linear_constraints.clone(),
                theta,
                rho_dim,
                None,
                "iso-κ variant FD cost-only",
                None,
            )
            .unwrap_or_else(|e| panic!("{} failed: {:?}", "cost-only eval", e))
    };

    let analytic_at = |theta: &Array1<f64>,
                       cache: &mut SingleBlockExactJointDesignCache<'_>,
                       evaluator: &mut gam_solve::estimate::ExternalJointHyperEvaluator<'_>|
     -> (f64, Array1<f64>) {
        cache.ensure_theta(theta).expect("ensure_theta");
        let hyper_dirs = try_build_spatial_log_kappa_hyper_dirs(
            data.view(),
            cache.spec(),
            cache.design(),
            &cache.spatial_terms,
        )
        .unwrap_or_else(|e| panic!("{} failed: {:?}", "hyper dirs build", e))
        .expect("hyper dirs present");
        let (cost, grad, _hess) = evaluate_joint_reml_outer_eval_at_theta(
            evaluator,
            cache.design(),
            theta,
            rho_dim,
            hyper_dirs,
            None,
            gam_solve::rho_optimizer::OuterEvalOrder::ValueAndGradient,
            None,
        )
        .unwrap_or_else(|e| panic!("{} failed: {:?}", "outer eval", e));
        (cost, grad)
    };

    let theta_dim = rho_dim + psi_dim;
    let theta_zero = Array1::<f64>::zeros(theta_dim);
    let mut theta_base = Array1::<f64>::zeros(theta_dim);
    for j in 0..rho_dim {
        theta_base[j] = 0.2 - 0.1 * j as f64;
    }
    let mut theta_psi_only = Array1::<f64>::zeros(theta_dim);
    for k in 0..psi_dim {
        theta_psi_only[rho_dim + k] = 0.4;
    }
    let mut theta_alt = theta_base.clone();
    for j in 0..rho_dim {
        theta_alt[j] = 1.0 + 0.05 * j as f64;
    }
    for k in 0..psi_dim {
        theta_alt[rho_dim + k] = 0.4;
    }
    // A LONGER kernel than the seed (gam#979): the CTN gate's `long_kernel`
    // probe at ψ = −0.3 is where its analytic ψ-gradient blew up (−998 against
    // a clean central difference of −0.2 at 16-D `Linear`); every probe above
    // shortens the kernel or leaves it alone.
    let mut theta_long = theta_base.clone();
    for k in 0..psi_dim {
        theta_long[rho_dim + k] = -0.3;
    }

    // Rail / ladder probes (#2425). For each requested ρ value the driver emits
    // one probe per ρ coordinate holding that coordinate at the value, plus an
    // all-ρ probe. `&[11.5]` sat a half e-fold inside the `±12` box the joint
    // route used to hand its optimizer (the domain is derived now, #2812); a
    // longer ladder deliberately walks PAST it, because the evaluator is defined on all of θ and the question
    // "does V saturate at a λ=∞ face" is only answerable outside 12.
    let mut rail_probes: Vec<(String, Array1<f64>)> = Vec::new();
    for &value in extra_rho_probes {
        for j in 0..rho_dim {
            let mut theta_rail = theta_base.clone();
            theta_rail[j] = value;
            rail_probes.push((format!("rho{j}@{value}"), theta_rail));
        }
        let mut theta_all_rail = theta_base.clone();
        for j in 0..rho_dim {
            theta_all_rail[j] = value;
        }
        rail_probes.push((format!("rhoALL@{value}"), theta_all_rail));
    }

    // The oracle is SELF-CERTIFYING; there is no step to pick (#2461).
    //
    // Every earlier revision of this driver differentiated the criterion at one
    // hard-wired step and reported the answer as fact. Both attempts to derive
    // that step (`1e-5`, then `3e-4`) fixed it from a noise measurement taken at
    // ONE probe — `psi_only`, `‖ρ‖ ≤ 1` — under the explicit assumption
    // `S''' = O(1)`. A central difference's error is
    //
    //     ν/h  +  h²·S'''/6            (evaluator noise)  +  (truncation)
    //
    // and BOTH coefficients move by many orders across the probe grid this
    // driver now walks. At `duchon_gaussian rho1@15` the ψ-direction third
    // derivative is `≈ −9.0e7`, not `O(1)`: the criterion's ψ-profile there has
    // characteristic scale `s = √(S'/S''') = 1.66e-3`, so a step of `3e-4` costs
    // the sinc defect `(h/s)²/6 = 5.4e-3` — larger than `rel_tol`, constant in
    // ρ (because the criterion saturates, so `S'` and `S'''` saturate together),
    // and therefore indistinguishable from a formula error. That artifact was
    // filed as #2461. At the other end, ρ ≈ 30, the evaluator's noise floor is
    // nowhere near the `ν ≈ 1.5e-11` measured near the origin, and the same
    // fixed step reports a confident `-1.9e-1` against a true gradient of
    // `+1.3e-7`.
    //
    // A gate cannot pick one step for a grid like that, so it must not try.
    // `ridders_derivative` runs a shrinking geometric ladder of central
    // differences, Neville-extrapolates across it, and returns the extrapolant
    // together with an estimate of ITS OWN error. Three consequences, all of
    // which this driver relies on:
    //
    //   * agreement is judged against `rel_tol·denom + oracle uncertainty`, so
    //     the oracle's error is never charged to the analytic gradient;
    //   * a component the ladder cannot resolve is reported UNRESOLVED and is
    //     not a violation — an unresolvable component is a fact about the
    //     objective at that θ, not about the gradient formula;
    //   * `worst_psi_rel` is measured against the extrapolant, so it is a
    //     property of the gradient rather than of the step.
    let ridders = gam_linalg_test_support::fd_checker::RiddersConfig::default();
    let rel_tol = 5e-3_f64;
    // Below this the `rel_tol` band would be tighter than the criterion's own
    // evaluation noise, which no oracle can see through; it is the historical
    // `denom` floor, kept because it plays the same role.
    let abs_floor = 1e-3_f64;
    let mut violations: Vec<String> = Vec::new();
    let mut worst_psi_rel = 0.0_f64;
    let mut unresolved: Vec<String> = Vec::new();
    let mut analytic_by_probe: Vec<(String, Array1<f64>)> = Vec::new();
    // Components the oracle resolved and judged (agree or disagree): the gate
    // is vacuous unless at least one component was actually measured.
    let mut judged = 0usize;
    let base_probes: [(&str, &Array1<f64>); 5] = [
        ("zero", &theta_zero),
        ("psi_only", &theta_psi_only),
        ("base", &theta_base),
        ("alt", &theta_alt),
        ("long", &theta_long),
    ];
    let every_probe: Vec<(&str, &Array1<f64>)> = base_probes
        .into_iter()
        .chain(rail_probes.iter().map(|(n, t)| (n.as_str(), t)))
        .collect();
    // An empty `only_probes` means the whole grid, which is what every caller
    // but the origin-probe gate passes. A named subset exists for ONE reason:
    // when a later probe REFUSES, this driver panics before rendering any
    // verdict, and the probes that already evaluated are never judged by
    // anything. Restricting the grid lets those be asserted while the refusal
    // is still open. It is not a way to drop a probe that disagrees: a name
    // matching no probe is a hard error here, so a subset cannot quietly
    // become empty, and no existing gate's grid is narrowed by its presence.
    for name in only_probes {
        assert!(
            every_probe.iter().any(|(probe, _)| probe == name),
            "{label}: requested probe {name:?} is not in this grid"
        );
    }
    let all_probes: Vec<(&str, &Array1<f64>)> = every_probe
        .into_iter()
        .filter(|(probe, _)| only_probes.is_empty() || only_probes.contains(probe))
        .collect();
    for (probe, theta) in all_probes {
        let (cost_an, grad_an) = analytic_at(theta, &mut cache, &mut evaluator);
        assert!(cost_an.is_finite(), "{label} {probe}: cost not finite");
        analytic_by_probe.push((probe.to_string(), grad_an.clone()));
        // Objective↔gradient desync probe: the analytic gradient path
        // (evaluate_joint_reml_outer_eval_at_theta) and the cost-only FD
        // path (evaluate_cost_only) must agree on the COST itself at the
        // unperturbed θ. If they disagree, FD differences a different
        // function than the gradient differentiates and no gradient fix
        // can make them match. eprintln for the diagnostic build only.
        let cost_via_fd_path = cost_at(theta, &mut cache, &mut evaluator);
        eprintln!(
            "[{label} {probe}] COST an={:+.10e} fd_path={:+.10e} diff={:.3e}",
            cost_an,
            cost_via_fd_path,
            (cost_an - cost_via_fd_path).abs()
        );
        // ψ-profile scan (gam#979 diagnostic): the criterion on a uniform
        // ladder around this probe's ψ, with its forward differences, so a
        // jump or kink in V(ψ) is read off directly instead of inferred from
        // an erratic Ridders ladder. Printed always; asserted nowhere.
        if fixture.psi_dim == 1 {
            let j = fixture.rho_dim;
            let h = 5.0e-4_f64;
            let mut previous: Option<f64> = None;
            let mut line = String::new();
            for k in -8..=8_i32 {
                let mut probe_theta = theta.clone();
                probe_theta[j] += f64::from(k) * h;
                let v = cost_at(&probe_theta, &mut cache, &mut evaluator);
                let slope = previous.map(|p| (v - p) / h);
                line.push_str(&format!(
                    " k={k:+}:dV={:+.3e}{}",
                    v - cost_via_fd_path,
                    slope.map(|s| format!("(D={s:+.4e})")).unwrap_or_default()
                ));
                previous = Some(v);
            }
            eprintln!("[{label} {probe}] PSI-SCAN h={h:.1e}{line}");
        }
        for j in 0..theta_dim {
            let is_psi = j >= rho_dim;
            if skip_psi && is_psi {
                continue;
            }
            let measured = gam_linalg_test_support::fd_checker::ridders_derivative(
                |t| {
                    let mut probe_theta = theta.clone();
                    probe_theta[j] += t;
                    cost_at(&probe_theta, &mut cache, &mut evaluator)
                },
                ridders,
            );
            let fd = measured.value;
            let analytic = grad_an[j];
            let denom = fd.abs().max(analytic.abs()).max(abs_floor);
            let gap = (analytic - fd).abs();
            let rel = gap / denom;
            let verdict = measured.judge(analytic, rel_tol, abs_floor);
            let kind = if is_psi { "psi" } else { "rho" };
            eprintln!(
                "[{label} {probe}] {kind} j={j} an={analytic:+.4e} fd={fd:+.4e} rel={rel:.3e} \
                 unc={:.3e} step={:.1e} order={} {verdict:?}",
                measured.uncertainty, measured.step, measured.order,
            );
            if verdict != gam_linalg_test_support::fd_checker::FdVerdict::Agree {
                // The ladder is the evidence for whichever way the verdict
                // went; printing it here is what let #2461 be settled from a
                // log instead of a re-run.
                eprintln!(
                    "[{label} {probe}] {kind} j={j} LADDER {}",
                    measured.ladder_report()
                );
            }
            match verdict {
                gam_linalg_test_support::fd_checker::FdVerdict::Unresolved => {
                    unresolved.push(format!(
                        "{probe} {kind} j={j}: analytic={analytic:+.6e} fd={fd:+.6e} \
                         unc={:.3e} at h={:.1e} (order {})",
                        measured.uncertainty, measured.step, measured.order
                    ));
                    continue;
                }
                gam_linalg_test_support::fd_checker::FdVerdict::Disagree => {
                    judged += 1;
                    violations.push(format!(
                        "{probe} {kind} j={j}: analytic={analytic:+.6e} fd={fd:+.6e} \
                         rel={rel:.3e} (oracle unc={:.3e} at h={:.1e}, order {})",
                        measured.uncertainty, measured.step, measured.order
                    ));
                }
                gam_linalg_test_support::fd_checker::FdVerdict::Agree => {
                    judged += 1;
                }
            }
            if is_psi && rel > worst_psi_rel {
                worst_psi_rel = rel;
            }
        }
    }
    let pass = violations.is_empty() && judged > 0;
    eprintln!(
        "[{label} SUMMARY] pass={pass} worst_psi_rel={worst_psi_rel:.3e} \
             judged={judged} violations={} unresolved={}",
        violations.len(),
        unresolved.len()
    );
    IsoKappaFdReport {
        pass,
        worst_psi_rel,
        violations,
        unresolved,
        judged,
        analytic_by_probe,
    }
}

/// gam#979 — the shipped large-scale CTN preprocessor chart, on the standard
/// Gaussian REML evaluator: hybrid Duchon–Matérn with the constant-only null
/// space (`order=0` ⇒ `p = 1`) and spectral power `s = 9`. Every other Duchon
/// ψ gate pins `(Linear, 1)`; this one differences the SAME production criterion
/// at the orders the benchmark actually runs, so a κ-derivative term that is
/// only wrong when the polynomial tail is a lone constant cannot hide behind
/// the `Linear` fixtures.
#[test]
fn iso_kappa_duchon_order0_power9_gaussian_identity_fd() {
    let IsoKappaFdReport { pass, worst_psi_rel: worst, violations, .. } = iso_kappa_fd_variant_driver(
        "duchon_gaussian_order0_power9",
        80,
        LikelihoodSpec::gaussian_identity(),
        false,
        false,
        &[],
    );
    assert!(
        pass,
        "hybrid Duchon (order=0, power=9) Gaussian iso-κ outer-gradient FD failed; \
         worst_psi_rel={worst:.3e}\n  {}",
        violations.join("\n  ")
    );
}

/// The 2-D twin of `iso_kappa_duchon_order0_power9_gaussian_identity_fd`: the
/// cross-axis operator blocks only carry off-diagonal structure when `d ≥ 2`
/// (gam#1122), and the constant-only null space leaves `d` more kernel columns
/// than `Linear` does, so the two dimensions probe different column layouts.
#[test]
fn iso_kappa_duchon_order0_power9_2d_gaussian_identity_fd() {
    let IsoKappaFdReport { pass, worst_psi_rel: worst, violations, .. } = iso_kappa_fd_variant_driver(
        "duchon_gaussian_order0_power9_2d",
        120,
        LikelihoodSpec::gaussian_identity(),
        false,
        false,
        &[],
    );
    assert!(
        pass,
        "hybrid Duchon (order=0, power=9) 2-D Gaussian iso-κ outer-gradient FD failed; \
         worst_psi_rel={worst:.3e}\n  {}",
        violations.join("\n  ")
    );
}

/// gam#979 — the benchmark's own shape: sixteen standardized-PC axes, 24
/// farthest-point centers, and enough rows that every row-center sweep runs
/// through the certified radial profile rather than pairwise exact kernel
/// evaluation (`RADIAL_PROFILE_MIN_PAIRS`). The 1-D and 2-D order-0 gates pass;
/// the shipped `gam fit --transformation-normal` and the standard Gaussian
/// joint search both fail their strong-Wolfe searches at THIS shape, so this is
/// the gate that has to fail before any repair is believed.
#[test]
fn iso_kappa_duchon_order0_power9_16d_gaussian_identity_fd() {
    let IsoKappaFdReport { pass, worst_psi_rel: worst, violations, .. } = iso_kappa_fd_variant_driver(
        "duchon_gaussian_order0_power9_16d_centers24",
        1700,
        LikelihoodSpec::gaussian_identity(),
        false,
        false,
        &[],
    );
    assert!(
        pass,
        "hybrid Duchon (order=0, power=9) 16-D Gaussian iso-κ outer-gradient FD failed; \
         worst_psi_rel={worst:.3e}\n  {}",
        violations.join("\n  ")
    );
}

/// The `Linear` null-space control at the benchmark shape: the same rows,
/// centers, and power, with the polynomial tail the other Duchon gates pin.
#[test]
fn iso_kappa_duchon_linear_power9_16d_gaussian_identity_fd() {
    let IsoKappaFdReport { pass, worst_psi_rel: worst, violations, .. } = iso_kappa_fd_variant_driver(
        "duchon_gaussian_linear_power9_16d_centers24",
        1700,
        LikelihoodSpec::gaussian_identity(),
        false,
        false,
        &[],
    );
    assert!(
        pass,
        "hybrid Duchon (order=1, power=9) 16-D Gaussian iso-κ outer-gradient FD failed; \
         worst_psi_rel={worst:.3e}\n  {}",
        violations.join("\n  ")
    );
}

#[test]
fn iso_kappa_duchon_gaussian_identity_fd() {
    let IsoKappaFdReport { pass, worst_psi_rel: worst, violations, .. } = iso_kappa_fd_variant_driver(
        "duchon_gaussian",
        80,
        LikelihoodSpec::gaussian_identity(),
        false,
        false,
        &[],
    );
    assert!(
        pass,
        "Gaussian Identity FD failed; worst_psi_rel={worst:.3e}\n  {}",
        violations.join("\n  ")
    );
}

/// The Matérn ν=5/2 analogue of `iso_kappa_duchon_gaussian_identity_fd`.
///
/// The isotropic-analytic κ optimizer was observed to stall at n≳1000 on a
/// well-conditioned 1-D Matérn Gaussian fit (grad_norm ≈ 0.5·|f|, nowhere
/// near stationary) while the Duchon path converges — and the Matérn iso-κ
/// *outer* REML gradient had no end-to-end FD pin (only basis-level log-κ
/// derivative tests). This closes that gap: it differences the same exact
/// analytic ψ=log κ outer gradient that the optimizer follows against a
/// central finite difference of the REML cost. If the analytic gradient is
/// wrong, the optimizer's stall is explained and this fails loudly.
#[test]
fn iso_kappa_matern_gaussian_identity_fd() {
    let IsoKappaFdReport { pass, worst_psi_rel: worst, violations, .. } = iso_kappa_fd_variant_driver(
        "matern_gaussian",
        80,
        LikelihoodSpec::gaussian_identity(),
        false,
        false,
        &[],
    );
    assert!(
        pass,
        "Matérn iso-κ Gaussian-identity outer-gradient FD failed; \
             worst_psi_rel={worst:.3e}\n  {}",
        violations.join("\n  ")
    );
}
/// Fast unit-level reproduction of the #1122 stall: an ordinary 2-D
/// `matern(x1, x2)` Gaussian fit whose isotropic-κ outer REML gradient must
/// match a central finite difference of the production REML cost. This is the
/// d=2 analogue of `iso_kappa_matern_gaussian_identity_fd`: the 1-D Matérn
/// already matched FD, so the desync that stalled the κ-optimizer at its
/// iteration cap (analytic ≠ FD on `psi_kappa`, #1122) lives in the cross-axis
/// tension / mixed-curvature stiffness operator blocks that only carry
/// #1561 / #2959: judge the Matérn iso-κ outer gradient at the ORIGIN probe,
/// which no gate in this file can reach today.
///
/// `iso_kappa_matern_gaussian_identity_fd` builds this exact fixture and walks
/// the five-probe grid, but dies inside `evaluate_joint_reml_outer_eval_at_theta`
/// on a later probe, before the driver renders any verdict. The FIRST probe was
/// measured all along and read by nobody: on the 2026-09-21 gam-models run the
/// #2450 rail gate, which walks the same grid on the same fixture, printed at
/// `zero`
///
///     rho j=0 an=+5.3729e-1 fd=+1.4523e0 rel=6.300e-1
///     rho j=1 an=+8.2965e-1 fd=+1.5110e0 rel=4.509e-1
///     rho j=2 an=+2.3546e-1 fd=+8.2897e-1 rel=7.160e-1
///     rho j=3 an=+6.6535e-2 fd=+7.3088e-1 rel=9.090e-1
///
/// and then panicked on a later probe, so those four rows reached a log and no
/// assertion. Two blockers in series: the refusal is not the gradient defect,
/// and fixing the refusal alone would leave this unmeasured. Each `fd` is a
/// Ridders extrapolant whose ladder is flat to nine digits from `h=1e-2` down
/// to `h=5e-6`, so the oracle is not what is in question here.
///
/// This gate judges the origin probe ALONE. It does not narrow the five-probe
/// gate, which is unchanged and still required; it is the part of that gate
/// which can render a verdict while the later probes refuse, so the gradient
/// defect is pinned by a test whose only failure mode is the disagreement.
///
/// What the four rows say: the analytic gradient is BELOW the oracle on every
/// coordinate, by 45% to 91%. That one-sidedness is the shape of an omitted
/// positive term in `∂log|S̃|₊/∂ρ_k = λ_k tr(S̃⁺S̃_k)`. A pseudo-inverse built
/// at too low a rank drops modes from the trace and can only UNDERSTATE it; it
/// cannot overstate it. This fixture's printed topology is
/// `rho_dim=4 psi_dim=1 penalty_sources=[1..8, 1..8, 1..8, 1..8]` — four
/// penalty blocks over ONE column span (the Matérn operator-penalty family;
/// the `_dp` double penalty is off for this label) — so the weighted sum's
/// rank is not the sum of the block ranks, and the frozen structural rank is
/// what decides it. That is the same quantity `6e89ef39e9` re-read from the
/// energy factor instead of from its squared Gram, one symptom further along:
/// a rank that refuses when it is unrealizable at a trial ψ, and silently
/// mis-differentiates when it is realizable but too low.
#[test]
fn matern_iso_kappa_outer_gradient_matches_fd_at_the_origin_probe_1561() {
    // Exactly the arguments `iso_kappa_matern_gaussian_identity_fd` and the
    // #2450 rail gate both pass — `("matern_gaussian", 80, gaussian_identity,
    // well_conditioned=false)`. The quoted rows above are this fixture's, and
    // they stay comparable only while the invocation is identical.
    let fixture = build_iso_kappa_fixture(
        "matern_gaussian",
        80,
        LikelihoodSpec::gaussian_identity(),
        false,
    );
    let IsoKappaFdReport {
        pass,
        violations,
        unresolved,
        judged,
        ..
    } = iso_kappa_fd_variant_driver_on(&fixture, "matern_gaussian_origin", false, &[], &["zero"]);
    // `pass` folds `judged > 0` in, so a false `pass` with an empty violation
    // list would read as a disagreement when it is really a dead measurement.
    assert!(
        judged > 0,
        "nothing was judged, so this gate measured nothing; unresolved: {}",
        unresolved.join("; ")
    );
    assert!(
        pass,
        "Matérn iso-κ outer gradient disagrees with FD at θ=0 (judged={judged}):\n  {}",
        violations.join("\n  ")
    );
}

/// off-diagonal structure when d ≥ 2.
#[test]
fn iso_kappa_matern_2d_gaussian_identity_fd() {
    let IsoKappaFdReport { pass, worst_psi_rel: worst, violations, .. } = iso_kappa_fd_variant_driver(
        "matern_gaussian_2d",
        120,
        LikelihoodSpec::gaussian_identity(),
        false,
        false,
        &[],
    );
    assert!(
        pass,
        "Matérn 2-D iso-κ Gaussian-identity outer-gradient FD failed (the #1122 \
             cross-axis operator-penalty ψ-derivative desync); worst_psi_rel={worst:.3e}\n  {}",
        violations.join("\n  ")
    );
}

/// DIAGNOSTIC (#1122): is the residual ~1.6e-3 relative gap in the production
/// end-to-end audit (`matern_2d_iso_kappa_outer_gradient_matches_fd`,
/// analytic=16.11 vs fd=16.08 at the small auto-init length scale) a genuine
/// missing derivative term, or a finite-difference truncation artifact of the
/// steep κ^{2m} operator penalty at the production-init `log κ ≈ 2.5`?
///
/// This sweeps the central-FD step `h` on the ψ=log κ axis at a high-κ θ that
/// mirrors the production init (the operator triplet scales like κ^{2m} with
/// m = ν + d/2 = 3.5, so V(ψ) has a large third derivative and the central-FD
/// truncation error ∝ h²·V''' dominates). A TRUNCATION artifact shrinks ≈ 100×
/// per 10× shrink in `h` (until the roundoff floor); a REAL derivative bug
/// leaves an `h`-independent floor. The analytic gradient is computed once;
/// only `h` changes. This is a diagnostic oracle (FD is sanctioned in tests).
///
/// ANSWERED (#2461): truncation. The question this sweep poses by hand is the
/// same one `ridders_derivative` now answers automatically for every component
/// — the production audit this diagnostic shadows extrapolates across the
/// ladder and reports its own uncertainty, so the ~1.6e-3 residual it was
/// written to explain is no longer in the comparison and the end-to-end gate's
/// tolerance came down from `5e-2` to `5e-3`. Kept because a printed sweep at
/// the production init is still the cheapest way to SEE the law, and because
/// its `V(ψ)` scaling argument (`κ^{2m}`, `m = ν + d/2 = 3.5`) is the reason
/// this fixture has a large third derivative in the first place.
#[test]
fn iso_kappa_matern_2d_psi_fd_step_sweep_diagnostic() {
    use ndarray::Array2 as NdArray2;
    let n = 150usize;
    let d = 2usize;
    // EXACT mirror of the end-to-end gate's dataset
    // (`matern_2d_iso_kappa_outer_gradient_matches_fd`): uniform-random 2-D
    // cloud via splitmix64 (seed 0x9A7E_7212_0001), truth sin(2πa)·sin(2πb) +
    // N(0, 0.05²). Reproducing the same X(ψ) is the only way the fast harness
    // sees the SAME analytic ψ-gradient (≈ +16.11) and the SAME h-flat gap.
    let mut st: u64 = 0x9A7E_7212_0001;
    use gam_linalg::utils::splitmix64;
    fn next_unit(s: &mut u64) -> f64 {
        (splitmix64(s) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn next_gauss(s: &mut u64) -> f64 {
        let u1 = next_unit(s).max(1.0e-12);
        let u2 = next_unit(s);
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
    let mut data = NdArray2::<f64>::zeros((n, d));
    let mut y = Array1::<f64>::zeros(n);
    let sigma = 0.05;
    for i in 0..n {
        let a = next_unit(&mut st);
        let b = next_unit(&mut st);
        data[[i, 0]] = a;
        data[[i, 1]] = b;
        y[i] = (2.0 * std::f64::consts::PI * a).sin() * (2.0 * std::f64::consts::PI * b).sin()
            + sigma * next_gauss(&mut st);
    }
    let weights = Array1::ones(n);
    let offset = Array1::zeros(n);
    // CRITICAL (#1122): the FrozenTransform `Z` and the nullspace-shrinkage
    // decision are computed ONCE at the BASE length scale the design is frozen
    // at, then held fixed across the κ-sweep. Production does a pilot ρ-fit /
    // data re-seed BEFORE freezing, so its frozen base ls is 0.28665832
    // (ψ_base = −ln(ls) = 1.2494 = the audit θ₀ ψ), NOT the raw
    // `auto_initial_length_scale` (0.0812 → ψ=2.51). Freezing the harness at the
    // auto-init ls gave a DIFFERENT `Z` (and a different objective: V≈16.31 vs
    // production ≈16.11), which is why the fast harness was internally
    // consistent yet never reproduced the production audit gap. Freeze at the
    // production base ls so the harness `Z` matches production byte-for-byte and
    // the probe ψ = 1.2494 lands AT the freeze point.
    let length_scale = 0.286_658_32_f64;
    eprintln!("[PSI-SWEEP] length_scale={length_scale:.6} log_kappa={:.4}", -length_scale.ln());
    // The production default center count for n=150, d=2 is 37 (see
    // `default_matern_center_count`/`default_num_centers`).
    let spec = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "matern_2d".to_string(),
            basis: SmoothBasisSpec::Matern {
                feature_cols: (0..d).collect(),
                spec: MaternBasisSpec {
                    center_strategy: CenterStrategy::FarthestPoint { num_centers: 37 },
                    periodic: None,
                    length_scale: gam_terms::basis::MaternLengthScale::auto_resolved(length_scale),
                    nu: MaternNu::FiveHalves,
                    include_intercept: false,
                    double_penalty: true,
                    identifiability: MaternIdentifiability::CenterSumToZero,
                    aniso_log_scales: None,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
            joint_null_rotation: None,
        }],
        level: Default::default(),
    };
    let fit_opts = FitOptions {
        compute_inference: false,
        max_iter: 200,
        tol: 1e-12,
        ..FitOptions::default()
    };
    let design = build_term_collection_design(data.view(), &spec).unwrap();
    let frozen = freeze_term_collection_from_design(&spec, &design).unwrap();
    let frozen_design = build_term_collection_design(data.view(), &frozen).unwrap();
    let spatial_terms = spatial_length_scale_term_indices(&frozen);
    let dims_per_term = spatial_dims_per_term(&frozen, &spatial_terms);
    let rho_dim = frozen_design.penalties.len();
    let psi_dim: usize = dims_per_term.iter().sum();
    let theta_dim = rho_dim + psi_dim;
    let family = LikelihoodSpec::gaussian_identity();
    let external_opts = external_opts_for_design(&family, &frozen_design, &fit_opts);
    let mut cache = SingleBlockExactJointDesignCache::new(
        data.view(),
        frozen.clone(),
        frozen_design.clone(),
        spatial_terms.clone(),
        rho_dim,
        dims_per_term.clone(),
    )
    .unwrap();
    let mut evaluator = gam_solve::estimate::ExternalJointHyperEvaluator::new(
        y.view(),
        weights.view(),
        &frozen_design.design,
        offset.view(),
        &frozen_design.penalties,
        &external_opts,
        "psi-sweep FD evaluator",
    )
    .unwrap();

    // TEMP #1122 diagnostic: HARNESS DESIGN FINGERPRINT, to diff against the
    // production `/tmp/gam_prod_fingerprint.txt`. The harness is internally
    // consistent (analytic≈FD to 4.5e-9) but evaluates V≈16.31 while production
    // evaluates V≈16.11 — so the mirror is structurally imperfect. This dumps
    // the SAME fields the production FINGERPRINT block dumps. Removed before
    // merge.
    {
        eprintln!("[FINGERPRINT] HARNESS design.design dims = ({}, {})", frozen_design.design.nrows(), frozen_design.design.ncols());
        eprintln!("[FINGERPRINT] HARNESS n_penalties = {}", frozen_design.penalties.len());
        for (pi, p) in frozen_design.penalties.iter().enumerate() {
            let fro: f64 = p.local.iter().map(|v| v * v).sum::<f64>().sqrt();
            eprintln!(
                "[FINGERPRINT] HARNESS penalty[{pi}] col_range={:?} local_dims={:?} hint={:?} fro={fro:.10e}",
                p.col_range, p.local.dim(), p.structure_hint
            );
        }
        eprintln!("[FINGERPRINT] HARNESS nullspace_dims = {:?}", frozen_design.nullspace_dims);
        for &ti in spatial_terms.iter() {
            if let Some(t) = frozen.smooth_terms.get(ti) {
                let s = match &t.basis {
                    SmoothBasisSpec::Matern { spec, .. } => format!(
                        "Matern{{nu={:?}, ls={:.8}, dp={}, ident={}, aniso={:?}, centers_kind={}}}",
                        spec.nu,
                        spec.length_scale.resolved().unwrap(),
                        spec.double_penalty,
                        match &spec.identifiability {
                            MaternIdentifiability::FrozenTransform { transform } =>
                                format!("FrozenTransform{{z_dims={:?}}}", transform.dim()),
                            other => format!("{other:?}"),
                        },
                        spec.aniso_log_scales,
                        match &spec.center_strategy {
                            CenterStrategy::UserProvided(c) => format!("UserProvided(n={})", c.nrows()),
                            other => format!("{other:?}"),
                        },
                    ),
                    other => format!("{other:?}"),
                };
                eprintln!("[FINGERPRINT] HARNESS term[{ti}] basis_kind={s}");
            }
            if let Some(t) = frozen_design.smooth.terms.get(ti) {
                if let gam_terms::basis::BasisMetadata::Matern {
                    centers, input_scale, length_scale, ..
                } = &t.metadata
                {
                    let csum: f64 = centers.iter().map(|v| v.abs()).sum();
                    let c00 = centers.get((0, 0)).copied().unwrap_or(f64::NAN);
                    let c01 = centers.get((0, 1)).copied().unwrap_or(f64::NAN);
                    eprintln!(
                        "[FINGERPRINT] HARNESS meta.Matern length_scale={length_scale:.10} input_scale={input_scale:?} centers_abs_sum={csum:.10e} c[0,0]={c00:.10} c[0,1]={c01:.10}"
                    );
                }
            }
        }
    }

    let cost_at = |theta: &Array1<f64>,
                   cache: &mut SingleBlockExactJointDesignCache<'_>,
                   evaluator: &mut gam_solve::estimate::ExternalJointHyperEvaluator<'_>|
     -> f64 {
        cache.ensure_theta(theta).unwrap();
        let design = cache.design();
        evaluator
            .evaluate_cost_only(
                &design.design,
                &design.penalties,
                &design.nullspace_dims,
                design.linear_constraints.clone(),
                theta,
                rho_dim,
                None,
                "psi-sweep cost-only",
                None,
            )
            .unwrap()
    };
    let analytic_at = |theta: &Array1<f64>,
                       cache: &mut SingleBlockExactJointDesignCache<'_>,
                       evaluator: &mut gam_solve::estimate::ExternalJointHyperEvaluator<'_>|
     -> Array1<f64> {
        cache.ensure_theta(theta).unwrap();
        let hyper_dirs = try_build_spatial_log_kappa_hyper_dirs(
            data.view(),
            cache.spec(),
            cache.design(),
            &cache.spatial_terms,
        )
        .unwrap()
        .expect("hyper dirs present");
        let (_c, grad, _h) = evaluate_joint_reml_outer_eval_at_theta(
            evaluator,
            cache.design(),
            theta,
            rho_dim,
            hyper_dirs,
            None,
            gam_solve::rho_optimizer::OuterEvalOrder::ValueAndGradient,
            None,
        )
        .unwrap();
        grad
    };

    // θ mirroring the production audit θ₀ captured from the end-to-end gate
    // (`matern_2d_iso_kappa_outer_gradient_matches_fd`): the warm-started ρ is
    // strongly negative (λ ≈ e^{-4..-6}, the penalty is nearly OFF, so the
    // criterion is data-fit + ½log|H+Sλ| dominated) and ψ = log κ ≈ 1.25. This
    // is the regime that exposed the residual ~1.6e-3 gap; the earlier (ρ=0,
    // ψ=2.5) probe did not. rho_dim is 3 in both (operator triplet), so the ρ
    // slots line up; if rho_dim differs we pad with the last value.
    let prod_rho = [-3.632_687_635_594_657, -5.970_607_752_248_795, -4.804_720_434_766_625];
    let prod_psi = 1.249_464_308_750_002_1;
    let mut theta = Array1::<f64>::zeros(theta_dim);
    for j in 0..rho_dim {
        theta[j] = prod_rho.get(j).copied().unwrap_or(*prod_rho.last().unwrap());
    }
    for k in 0..psi_dim {
        theta[rho_dim + k] = prod_psi;
    }
    eprintln!("[PSI-SWEEP] rho_dim={rho_dim} probing theta={:?}", theta.to_vec());
    let grad = analytic_at(&theta, &mut cache, &mut evaluator);
    let psi_idx = rho_dim;
    let analytic = grad[psi_idx];
    eprintln!("[PSI-SWEEP] analytic ∂V/∂ψ (ValueAndGradient) = {analytic:+.8e}");
    {
        // TEMP #1122: value + data checksums at θ₀, to diff vs production. The
        // designs now fingerprint-match, but the harness ∂V/∂ψ (≈41) ≠ production
        // (≈16). Same X/penalty/θ → the COST itself differs: isolate whether it
        // is the data (y/weights/offset) or the evaluator options.
        let v0 = cost_at(&theta, &mut cache, &mut evaluator);
        let y_abs_sum: f64 = y.iter().map(|v| v.abs()).sum();
        let y0 = y.get(0).copied().unwrap_or(f64::NAN);
        let xd = cache.design().design.to_dense();
        let x_abs_sum: f64 = xd.iter().map(|v| v.abs()).sum();
        let x00 = xd.get((0, 0)).copied().unwrap_or(f64::NAN);
        let x01 = xd.get((0, 1)).copied().unwrap_or(f64::NAN);
        let x_row0_sum: f64 = xd.row(0).iter().map(|v| v.abs()).sum();
        eprintln!(
            "[FINGERPRINT] HARNESS V(theta0)={v0:.10e} y_abs_sum={y_abs_sum:.10e} y[0]={y0:.10} X_abs_sum={x_abs_sum:.10e} X[0,0]={x00:.10} X[0,1]={x01:.10} X_row0_abs={x_row0_sum:.10e} dims=({},{}) n={n}",
            xd.nrows(), xd.ncols()
        );
    }
    // The PRODUCTION audit takes its analytic gradient from a
    // ValueGradientHessian eval, NOT ValueAndGradient. If the ψ-gradient
    // returned by the two orders differs, the audit differences the value path
    // against a gradient computed in a different lane → an objective↔gradient
    // desync that no FD step can close. Probe both at the SAME θ₀.
    {
        cache.ensure_theta(&theta).unwrap();
        let hyper_dirs = try_build_spatial_log_kappa_hyper_dirs(
            data.view(),
            cache.spec(),
            cache.design(),
            &cache.spatial_terms,
        )
        .unwrap()
        .expect("hyper dirs present");
        let (_c, grad_vgh, _h) = evaluate_joint_reml_outer_eval_at_theta(
            &mut evaluator,
            cache.design(),
            &theta,
            rho_dim,
            hyper_dirs,
            None,
            gam_solve::rho_optimizer::OuterEvalOrder::ValueGradientHessian,
            None,
        )
        .unwrap();
        eprintln!(
            "[PSI-SWEEP] analytic ∂V/∂ψ (ValueGradientHessian) = {:+.8e} (delta vs V&G = {:.3e})",
            grad_vgh[psi_idx],
            (grad_vgh[psi_idx] - analytic).abs()
        );
    }
    // VALUE oracle #2: the production audit differences `eval_full(Value)` →
    // `evaluate_joint_reml_outer_eval_at_theta(.., Value)`, NOT
    // `evaluate_cost_only`. If THIS value path disagrees with the gradient while
    // `evaluate_cost_only` agrees, the desync is between the two value lanes.
    let value_via_outer_eval = |theta: &Array1<f64>,
                                cache: &mut SingleBlockExactJointDesignCache<'_>,
                                evaluator: &mut gam_solve::estimate::ExternalJointHyperEvaluator<'_>|
     -> f64 {
        cache.ensure_theta(theta).unwrap();
        let hyper_dirs = try_build_spatial_log_kappa_hyper_dirs(
            data.view(),
            cache.spec(),
            cache.design(),
            &cache.spatial_terms,
        )
        .unwrap()
        .expect("hyper dirs present");
        let (c, _g, _h) = evaluate_joint_reml_outer_eval_at_theta(
            evaluator,
            cache.design(),
            theta,
            rho_dim,
            hyper_dirs,
            None,
            gam_solve::rho_optimizer::OuterEvalOrder::Value,
            None,
        )
        .unwrap();
        c
    };

    let mut prev_gap: Option<f64> = None;
    let mut min_gap = f64::INFINITY;
    for &h in &[1e-2_f64, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7] {
        let mut plus = theta.clone();
        plus[psi_idx] += h;
        let mut minus = theta.clone();
        minus[psi_idx] -= h;
        let cp = cost_at(&plus, &mut cache, &mut evaluator);
        let cm = cost_at(&minus, &mut cache, &mut evaluator);
        let fd = (cp - cm) / (2.0 * h);
        let gap = (analytic - fd).abs();
        // Second FD using the outer-eval Value lane (the production audit's lane).
        let cp2 = value_via_outer_eval(&plus, &mut cache, &mut evaluator);
        let cm2 = value_via_outer_eval(&minus, &mut cache, &mut evaluator);
        let fd2 = (cp2 - cm2) / (2.0 * h);
        let gap2 = (analytic - fd2).abs();
        min_gap = min_gap.min(gap);
        let shrink = prev_gap.map(|p| p / gap).unwrap_or(f64::NAN);
        eprintln!(
            "[PSI-SWEEP] h={h:.0e} fd_costonly={fd:+.8e} gap={gap:.3e} | fd_outereval={fd2:+.8e} gap2={gap2:.3e} shrink={shrink:.2}"
        );
        prev_gap = Some(gap);
    }
    eprintln!("[PSI-SWEEP] min_gap_over_sweep={min_gap:.3e} analytic={analytic:.8e} (truncation→shrinks ~100×/decade; real bug→h-flat floor)");
    // The gradient is correct iff some step drives the gap well below the
    // audit's 1e-3·|fd| DESYNC band — i.e. the residual is FD truncation, not a
    // missing derivative term. A real derivative bug would floor the gap
    // regardless of `h`.
    assert!(
        min_gap < 5e-3 * analytic.abs().max(1.0),
        "ψ=log κ outer gradient never matches FD across the h-sweep \
         (min_gap={min_gap:.3e}, analytic={analytic:.6e}): this is a REAL \
         derivative bug, not FD truncation"
    );
}

// No `iso_kappa_thinplate_*_fd` companion to the Duchon FD tests above:
// thin-plate is deliberately excluded from the spatial κ-axis enrollment
// by `spatial_term_supports_hyper_optimization` (a scalar TPS κ creates
// the flat ρ/κ valleys tracked in #718 / #721 / #731 / #732), so there
// is no analytic κ-gradient on which an FD comparison could land.

/// Owned 1-D Duchon BinomialProbit setup shared verbatim across the
/// `duchon_probit_*` mechanism pins. Holds only non-self-referential
/// owners; each test constructs its own `external_opts` / cache /
/// evaluator inline (the borrow-entangled, per-test-labelled parts).
struct DuchonProbitSetup {
    data: Array2<f64>,
    y: Array1<f64>,
    weights: Array1<f64>,
    offset: Array1<f64>,
    frozen: TermCollectionSpec,
    frozen_design: TermCollectionDesign,
    spatial_terms: Vec<usize>,
    dims_per_term: Vec<usize>,
    rho_dim: usize,
    psi_dim: usize,
}

/// Builds the verbatim 1-D Duchon BinomialProbit data + frozen design used
/// by the ψ-trace / per-row / PIRLS-determinism mechanism pins.
fn build_duchon_probit_setup() -> DuchonProbitSetup {
    let n = 80usize;
    let mut data = Array2::<f64>::zeros((n, 1));
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let t = i as f64 / (n as f64 - 1.0);
        data[[i, 0]] = t;
        let eta = 1.4 * (2.0 * std::f64::consts::PI * t).sin() + 0.5 * (t - 0.5);
        y[i] = if eta + 0.7 * (3.7 * (i as f64) + 1.0).sin() > 0.0 {
            1.0
        } else {
            0.0
        };
    }
    let weights = Array1::ones(n);
    let offset = Array1::zeros(n);
    let spec = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "duchon_1d".to_string(),
            basis: SmoothBasisSpec::Duchon {
                feature_cols: vec![0],
                spec: DuchonBasisSpec {
                    radial_reparam: None,
                    periodic: None,
                    center_strategy: CenterStrategy::FarthestPoint { num_centers: 8 },
                    length_scale: Some(gam_terms::basis::MaternLengthScale::auto_resolved(1.0)),
                    power: 1.0,
                    nullspace_order: DuchonNullspaceOrder::Linear,
                    identifiability: SpatialIdentifiability::default(),
                    aniso_log_scales: None,
                    operator_penalties: DuchonOperatorPenaltySpec {
                        mass: OperatorPenaltySpec::Active {
                            initial_log_lambda: 0.0,
                            prior: None,
                        },
                        tension: OperatorPenaltySpec::Active {
                            initial_log_lambda: 0.0,
                            prior: None,
                        },
                        stiffness: OperatorPenaltySpec::Active {
                            initial_log_lambda: 0.0,
                            prior: None,
                        },
                    },
                    boundary: OneDimensionalBoundary::Open,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
            joint_null_rotation: None,
        }],
        level: Default::default(),
    };
    let design = build_term_collection_design(data.view(), &spec).unwrap_or_else(|e| panic!("{} failed: {:?}", "design", e));
    let frozen = freeze_term_collection_from_design(&spec, &design).unwrap_or_else(|e| panic!("{} failed: {:?}", "freeze", e));
    let frozen_design = build_term_collection_design(data.view(), &frozen).unwrap_or_else(|e| panic!("{} failed: {:?}", "frozen design", e));
    let spatial_terms = spatial_length_scale_term_indices(&frozen);
    let dims_per_term = spatial_dims_per_term(&frozen, &spatial_terms);
    let rho_dim = frozen_design.penalties.len();
    let psi_dim: usize = dims_per_term.iter().sum();
    DuchonProbitSetup {
        data,
        y,
        weights,
        offset,
        frozen,
        frozen_design,
        spatial_terms,
        dims_per_term,
        rho_dim,
        psi_dim,
    }
}

/// The gradient at a point is the same whether or not a value trial came first.
#[test]
fn a_latent_value_trial_does_not_answer_for_the_gradient_at_its_point() {
    use gam_solve::rho_optimizer::OuterEvalOrder;

    let setup = build_duchon_probit_setup();
    let options = external_opts_for_design(
        &LikelihoodSpec::binomial_probit(),
        &setup.frozen_design,
        &FitOptions { compute_inference: false, tol: 1e-12, ..FitOptions::default() },
    );
    let points = gam_terms::latent::LatentCoordValues::new(
        setup.data.view(),
        gam_terms::latent::LatentIdMode::None,
    )
    .expect("the latent points");
    let latent = StandardLatentCoordConfig {
        values: Arc::new(points),
        term_index: gam_problem::types::SmoothTermIdx::new(0),
        feature_cols: vec![0],
        analytic_penalties: None,
    };
    let context = || LatentJointContext {
        rho_dim: setup.rho_dim,
        cache: SingleBlockLatentCoordDesignCache::new(
            setup.data.clone(), setup.frozen.clone(), setup.frozen_design.clone(),
            &latent, setup.rho_dim,
        ).expect("latent cache"),
        evaluator: gam_solve::estimate::ExternalJointHyperEvaluator::new(
            setup.y.view(), setup.weights.view(), &setup.frozen_design.design,
            setup.offset.view(), &setup.frozen_design.penalties, &options,
            "latent value trial",
        ).expect("joint evaluator"),
    };
    let mut theta = Array1::zeros(setup.rho_dim + latent.values.len());
    theta.slice_mut(s![setup.rho_dim..]).assign(latent.values.as_flat());

    let (cost, gradient, _) = context()
        .eval_full(&theta, OuterEvalOrder::ValueAndGradient)
        .expect("the gradient");
    let mut probed = context();
    let (value, _, _) = probed
        .eval_full(&theta, OuterEvalOrder::Value)
        .expect("the value trial");
    let (_, after_trial, _) = probed
        .eval_full(&theta, OuterEvalOrder::ValueAndGradient)
        .expect("the gradient after the trial");
    assert!((value - cost).abs() < 1e-8 * (1.0 + cost.abs()));
    let largest = |values: &Array1<f64>| values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(largest(&gradient) > 1e-3, "the point is not stationary: {gradient}");
    assert!(
        largest(&(&after_trial - &gradient)) < 1e-6 * largest(&gradient),
        "{after_trial} after a value trial, {gradient} without one"
    );
}

/// Value probes must preserve the exact objective without doing derivative work.
#[test]
fn spatial_value_trials_do_not_compute_or_cache_a_gradient_2735() {
    use gam_solve::rho_optimizer::OuterEvalOrder;

    let setup = build_duchon_probit_setup();
    let options = external_opts_for_design(
        &LikelihoodSpec::binomial_probit(),
        &setup.frozen_design,
        &FitOptions { compute_inference: false, tol: 1e-12, ..FitOptions::default() },
    );
    let mut context = SpatialJointContext {
        data: setup.data.view(),
        rho_dim: setup.rho_dim,
        kind: SpatialHyperKind::Isotropic,
        cache: SingleBlockExactJointDesignCache::new(
            setup.data.view(), setup.frozen.clone(), setup.frozen_design.clone(),
            setup.spatial_terms.clone(), setup.rho_dim, setup.dims_per_term.clone(),
        ).expect("spatial cache"),
        evaluator: gam_solve::estimate::ExternalJointHyperEvaluator::new(
            setup.y.view(), setup.weights.view(), &setup.frozen_design.design,
            setup.offset.view(), &setup.frozen_design.penalties, &options,
            "spatial value-only acceptance #2735",
        ).expect("joint evaluator"),
        value_realization_failures: 0,
        value_evaluation_failures: 0,
    };
    let mut theta = Array1::zeros(setup.rho_dim + setup.psi_dim);
    theta[setup.rho_dim] = 0.4;
    let value = context.eval_full(&theta, OuterEvalOrder::Value, false)
        .expect("value-only trial").0;
    assert!(value.is_finite());
    assert!(context.cache.memo.eval(&theta, OuterEvalOrder::ValueAndGradient).is_none(),
        "a value trial must not populate the derivative cache");
    let full = context.eval_full(&theta, OuterEvalOrder::ValueAndGradient, false)
        .expect("accepted-point gradient");
    assert!((value - full.0).abs() < 1e-8 * (1.0 + value.abs()));
    assert!(full.1.iter().any(|g| g.abs() > 1e-6));

    // Differentiate the actual value-only objective, and ensure that probing
    // another theta does not leave a fictitious gradient in the shared cache.
    let h = 1e-4;
    let mut plus = theta.clone();
    let mut minus = theta.clone();
    plus[setup.rho_dim] += h;
    minus[setup.rho_dim] -= h;
    let vp = context.eval_full(&plus, OuterEvalOrder::Value, false)
        .expect("positive value probe").0;
    let vm = context.eval_full(&minus, OuterEvalOrder::Value, false)
        .expect("negative value probe").0;
    assert!(context.cache.memo.eval(&minus, OuterEvalOrder::ValueAndGradient).is_none());
    let fd = (vp - vm) / (2.0 * h);
    let analytic = full.1[setup.rho_dim];
    assert!((fd - analytic).abs() < 1e-4 * (1.0 + analytic.abs()),
        "value/gradient disagreement: fd={fd}, analytic={analytic}");
    let repeated = context.eval_full(&theta, OuterEvalOrder::ValueAndGradient, false)
        .expect("gradient after value probes");
    assert!((repeated.0 - full.0).abs() < 1e-8 * (1.0 + full.0.abs()));
    assert!((&repeated.1 - &full.1).iter().all(|gap| gap.abs() < 1e-6));
}

/// #2425 MEASUREMENT (reports, never fails): is the marginal `psi_only` ρ₁
/// analytic-vs-FD gap central-difference TRUNCATION or a noise floor?
#[test]
fn zz_measure_psi_only_rho1_fd_step_law_2425() {
    // The one component that fails `iso_kappa_duchon_n_smaller_fd`, and it is
    // near-zero and marginal in EVERY config, not just at n=20:
    //
    //   duchon_probit_n20      an=-1.9454e-5 fd=-1.4377e-5  rel=5.077e-3  FAIL
    //   duchon_probit_rho_only an=-1.9108e-5 fd=-1.5746e-5  rel=3.362e-3  pass
    //   duchon_logit           an=+9.1413e-6 fd=+6.5455e-6  rel=2.596e-3  pass
    //   duchon_gaussian        an=+1.7330e-5 fd=+1.6750e-5  rel=5.799e-4  pass
    //
    // The driver's `denom = max(|fd|, |an|, 1e-3)` floors the denominator at
    // 1e-3, so on a component of size ~1.5e-5 the 5e-3 relative gate is really
    // an ABSOLUTE 5e-6 gate, and every config sits within a factor of two of it.
    // Before anyone moves that number, the h-law decides which side is wrong:
    //
    //   gap ∝ h²   → central-difference TRUNCATION. The analytic gradient is
    //                right and the ORACLE's fixed h=1e-5 is too coarse for a
    //                component with large third derivative; Richardson (or a
    //                smaller h) fixes it and no tolerance needs to move.
    //   gap flat, or growing as h shrinks → a noise floor (the inner PIRLS
    //                stationarity residual propagating into both sides). Then
    //                the absolute floor must be DERIVED from that residual
    //                rather than left at a magic 1e-3 denominator.
    //
    // Reports only. `ratio` is gap/h²: constant ⇒ truncation.
    //
    // The general form of this question — "which of the three laws is the gap
    // following, here, at this θ?" — is no longer asked by hand: the driver
    // measures every component with `ridders_derivative`, which walks the ladder
    // and reports its own uncertainty, so a component whose law is `ν/h` comes
    // back Unresolved rather than as a gradient violation (#2461). This
    // measurement survives because it PINS the noise floor `ν ≈ 1.5e-11` at a
    // known θ, which is a property of the evaluator worth keeping visible; the
    // conclusion it drew about which side to fix is now drawn automatically.
    let DuchonProbitSetup {
        data,
        y,
        weights,
        offset,
        frozen,
        frozen_design,
        spatial_terms,
        dims_per_term,
        rho_dim,
        psi_dim,
    } = build_duchon_probit_setup();
    let fit_opts = FitOptions {
        compute_inference: false,
        max_iter: 200,
        tol: 1e-12,
        ..FitOptions::default()
    };
    let external_opts = external_opts_for_design(
        &LikelihoodSpec::binomial_probit(),
        &frozen_design,
        &fit_opts,
    );
    let mut cache = SingleBlockExactJointDesignCache::new(
        data.view(),
        frozen.clone(),
        frozen_design.clone(),
        spatial_terms.clone(),
        rho_dim,
        dims_per_term.clone(),
    )
    .unwrap_or_else(|e| panic!("{} failed: {:?}", "cache", e));
    let mut evaluator = gam_solve::estimate::ExternalJointHyperEvaluator::new(
        y.view(),
        weights.view(),
        &frozen_design.design,
        offset.view(),
        &frozen_design.penalties,
        &external_opts,
        "psi_only rho1 FD step law",
    )
    .unwrap_or_else(|e| panic!("{} failed: {:?}", "evaluator", e));

    // The driver's `psi_only` probe: every ρ at 0, ψ at 0.4.
    let theta_dim = rho_dim + psi_dim;
    let mut theta = Array1::<f64>::zeros(theta_dim);
    for k in 0..psi_dim {
        theta[rho_dim + k] = 0.4;
    }
    const COORD: usize = 1;

    let eval_at = |theta: &Array1<f64>,
                   order: gam_solve::rho_optimizer::OuterEvalOrder,
                   cache: &mut SingleBlockExactJointDesignCache<'_>,
                   evaluator: &mut gam_solve::estimate::ExternalJointHyperEvaluator<'_>| {
        cache.ensure_theta(theta).unwrap_or_else(|e| panic!("{} failed: {:?}", "ensure_theta", e));
        let hyper_dirs = try_build_spatial_log_kappa_hyper_dirs(
            data.view(),
            cache.spec(),
            cache.design(),
            &cache.spatial_terms,
        )
        .unwrap_or_else(|e| panic!("{} failed: {:?}", "hyper dirs build", e))
        .expect("hyper dirs present");
        evaluate_joint_reml_outer_eval_at_theta(
            evaluator,
            cache.design(),
            theta,
            rho_dim,
            hyper_dirs,
            None,
            order,
            None,
        )
        .unwrap_or_else(|e| panic!("{} failed: {:?}", "outer eval", e))
    };

    let (cost, grad, _h) = eval_at(
        &theta,
        gam_solve::rho_optimizer::OuterEvalOrder::ValueAndGradient,
        &mut cache,
        &mut evaluator,
    );
    let analytic = grad[COORD];
    eprintln!(
        "[zz-steplaw-2425] cost={cost:.12e} analytic_rho{COORD}={analytic:+.10e}"
    );
    let mut previous: Option<(f64, f64)> = None;
    for h in [
        1.0e-3, 3.0e-4, 1.0e-4, 3.0e-5, 1.0e-5, 3.0e-6, 1.0e-6, 3.0e-7, 1.0e-7,
    ] {
        let mut plus = theta.clone();
        plus[COORD] += h;
        let mut minus = theta.clone();
        minus[COORD] -= h;
        let (cp, _, _) = eval_at(
            &plus,
            gam_solve::rho_optimizer::OuterEvalOrder::Value,
            &mut cache,
            &mut evaluator,
        );
        let (cm, _, _) = eval_at(
            &minus,
            gam_solve::rho_optimizer::OuterEvalOrder::Value,
            &mut cache,
            &mut evaluator,
        );
        let fd = (cp - cm) / (2.0 * h);
        let gap = analytic - fd;
        // Richardson against the previous (3x coarser) rung: for a clean
        // O(h²) stencil this cancels the leading truncation term.
        let richardson = previous.map(|(hc, fdc)| {
            let ratio = (hc / h).powi(2);
            (ratio * fd - fdc) / (ratio - 1.0)
        });
        eprintln!(
            "[zz-steplaw-2425] h={h:.1e} fd={fd:+.10e} gap={gap:+.4e} \
             gap/h2={:.4e} richardson={}",
            gap / (h * h),
            richardson
                .map(|r| format!("{r:+.10e} (gap {:+.4e})", analytic - r))
                .unwrap_or_else(|| "-".to_string())
        );
        previous = Some((h, fd));
    }
}

/// #2461 — the step-law discriminator the issue asks for, on the row that
/// actually fails: `duchon_gaussian`, ψ (`j = rho_dim`), at the `rho1@R` rung
/// of the #2425 saturation ladder.
///
/// The reported defect is a *constant* 0.54% analytic-vs-FD relative gap on a
/// ψ-gradient of magnitude ~249, stable to four digits over twelve e-folds of
/// ρ₁. The ladder measures it at ONE step (`h = 3e-4`), which cannot separate
/// the three candidate laws. This sweeps `h` at a fixed rung and reports both
/// `gap/h²` (constant ⇒ central-difference truncation, analytic side right)
/// and `gap·h` (constant ⇒ evaluator noise), plus a Richardson extrapolation
/// against the 3× coarser rung, which kills the leading `h²` term and so
/// converges to the true derivative if truncation is the story.
///
/// Reporting only — it is the measurement that decides which side to fix.
#[test]
fn zz_measure_duchon_psi_fd_step_law_at_rho1_2461() {
    const RUNG: f64 = 15.0;
    let fixture = build_iso_kappa_fixture(
        "duchon_gaussian",
        80,
        LikelihoodSpec::gaussian_identity(),
        false,
    );
    let rho_dim = fixture.rho_dim;
    let psi_dim = fixture.psi_dim;
    let external_opts = fixture.external_opts();
    let mut cache = fixture.cache();
    let mut evaluator = fixture.evaluator(&external_opts);
    let data = fixture.data.view();

    // The ladder's `rho1@RUNG` probe: `theta_base` with ρ₁ raised to the rung.
    let mut theta = Array1::<f64>::zeros(rho_dim + psi_dim);
    for j in 0..rho_dim {
        theta[j] = 0.2 - 0.1 * j as f64;
    }
    theta[1] = RUNG;
    let coord = rho_dim;

    let eval_at = |theta: &Array1<f64>,
                   order: gam_solve::rho_optimizer::OuterEvalOrder,
                       cache: &mut SingleBlockExactJointDesignCache<'_>,
                       evaluator: &mut gam_solve::estimate::ExternalJointHyperEvaluator<'_>|
     -> (f64, Array1<f64>) {
        cache
            .ensure_theta(theta)
            .unwrap_or_else(|e| panic!("{} failed: {:?}", "ensure_theta", e));
        let hyper_dirs = try_build_spatial_log_kappa_hyper_dirs(
            data,
            cache.spec(),
            cache.design(),
            &cache.spatial_terms,
        )
        .unwrap_or_else(|e| panic!("{} failed: {:?}", "hyper dirs build", e))
        .expect("hyper dirs present");
        let (cost, grad, _) = evaluate_joint_reml_outer_eval_at_theta(
            evaluator,
            cache.design(),
            theta,
            rho_dim,
            hyper_dirs,
            None,
            order,
            None,
        )
        .unwrap_or_else(|e| panic!("{} failed: {:?}", "outer eval", e));
        (cost, grad)
    };

    let (cost, grad) = eval_at(
        &theta,
        gam_solve::rho_optimizer::OuterEvalOrder::ValueAndGradient,
        &mut cache,
        &mut evaluator,
    );
    let analytic = grad[coord];
    eprintln!(
        "[zz-2461-steplaw] rung=rho1@{RUNG} cost={cost:.12e} analytic_psi={analytic:+.10e}"
    );
    let mut previous: Option<(f64, f64)> = None;
    for h in [
        3.0e-2, 1.0e-2, 3.0e-3, 1.0e-3, 3.0e-4, 1.0e-4, 3.0e-5, 1.0e-5, 3.0e-6, 1.0e-6,
    ] {
        let mut plus = theta.clone();
        plus[coord] += h;
        let mut minus = theta.clone();
        minus[coord] -= h;
        let (cp, _) = eval_at(
            &plus,
            gam_solve::rho_optimizer::OuterEvalOrder::Value,
            &mut cache,
            &mut evaluator,
        );
        let (cm, _) = eval_at(
            &minus,
            gam_solve::rho_optimizer::OuterEvalOrder::Value,
            &mut cache,
            &mut evaluator,
        );
        let fd = (cp - cm) / (2.0 * h);
        let gap = analytic - fd;
        let richardson = previous.map(|(hc, fdc): (f64, f64)| {
            let ratio = (hc / h).powi(2);
            (ratio * fd - fdc) / (ratio - 1.0)
        });
        eprintln!(
            "[zz-2461-steplaw] h={h:.1e} fd={fd:+.10e} gap={gap:+.6e} \
             gap/h2={:+.4e} gap*h={:+.4e} richardson={}",
            gap / (h * h),
            gap * h,
            richardson
                .map(|r| format!("{r:+.10e} (gap {:+.6e})", analytic - r))
                .unwrap_or_else(|| "-".to_string())
        );
        previous = Some((h, fd));
    }
}

/// Behavioral pin for the iso-κ Duchon ψ-axis under BinomialProbit: the
/// analytic outer gradient must agree with a centered finite difference of the
/// production objective.
#[test]
fn iso_kappa_duchon_outer_gradient_matches_centered_fd() {
    let DuchonProbitSetup {
        data,
        y,
        weights,
        offset,
        frozen,
        frozen_design,
        spatial_terms,
        dims_per_term,
        rho_dim,
        psi_dim,
    } = build_duchon_probit_setup();
    let fit_opts = FitOptions {
        compute_inference: false,
        max_iter: 200,
        tol: 1e-12,
        ..FitOptions::default()
    };

    let external_opts = external_opts_for_design(
        &LikelihoodSpec::binomial_probit(),
        &frozen_design,
        &fit_opts,
    );
    let mut cache = SingleBlockExactJointDesignCache::new(
        data.view(),
        frozen.clone(),
        frozen_design.clone(),
        spatial_terms.clone(),
        rho_dim,
        dims_per_term.clone(),
    )
    .unwrap_or_else(|e| panic!("{} failed: {:?}", "cache", e));
    let mut evaluator = gam_solve::estimate::ExternalJointHyperEvaluator::new(
        y.view(),
        weights.view(),
        &frozen_design.design,
        offset.view(),
        &frozen_design.penalties,
        &external_opts,
        "iso-kappa Duchon gradient FD pin",
    )
    .unwrap_or_else(|e| panic!("{} failed: {:?}", "evaluator", e));

    let theta_dim = rho_dim + psi_dim;
    let theta_zero = Array1::<f64>::zeros(theta_dim);

    let eval_at =
        |theta: &Array1<f64>,
         order: gam_solve::rho_optimizer::OuterEvalOrder,
         cache: &mut SingleBlockExactJointDesignCache<'_>,
         evaluator: &mut gam_solve::estimate::ExternalJointHyperEvaluator<'_>| {
            cache.ensure_theta(theta).unwrap_or_else(|e| panic!("{} failed: {:?}", "ensure_theta", e));
            let hyper_dirs = try_build_spatial_log_kappa_hyper_dirs(
                data.view(),
                cache.spec(),
                cache.design(),
                &cache.spatial_terms,
            )
            .unwrap_or_else(|e| panic!("{} failed: {:?}", "hyper dirs build", e))
            .expect("hyper dirs present");
            evaluate_joint_reml_outer_eval_at_theta(
                evaluator,
                cache.design(),
                theta,
                rho_dim,
                hyper_dirs,
                None,
                order,
                None,
            )
            .unwrap_or_else(|e| panic!("{} failed: {:?}", "outer eval", e))
        };

    let (cost_at_zero, grad_at_zero, _hess) = eval_at(
        &theta_zero,
        gam_solve::rho_optimizer::OuterEvalOrder::ValueAndGradient,
        &mut cache,
        &mut evaluator,
    );

    let h = 1e-5_f64;
    let psi_idx = rho_dim;
    let mut theta_p = theta_zero.clone();
    theta_p[psi_idx] += h;
    let mut theta_m = theta_zero.clone();
    theta_m[psi_idx] -= h;
    let (cost_p, _, _) = eval_at(
        &theta_p,
        gam_solve::rho_optimizer::OuterEvalOrder::Value,
        &mut cache,
        &mut evaluator,
    );
    let (cost_m, _, _) = eval_at(
        &theta_m,
        gam_solve::rho_optimizer::OuterEvalOrder::Value,
        &mut cache,
        &mut evaluator,
    );
    let fd_psi_gradient = (cost_p - cost_m) / (2.0 * h);
    let analytic_psi_gradient = grad_at_zero[psi_idx];
    let scale = 1.0 + analytic_psi_gradient.abs().max(fd_psi_gradient.abs());
    let rel = (analytic_psi_gradient - fd_psi_gradient).abs() / scale;
    assert!(
        rel < 1e-3,
        "Duchon ψ outer gradient must match centered FD of the production objective: \
             analytic={:+.4e}, fd={:+.4e}, rel={:+.3e}",
        analytic_psi_gradient,
        fd_psi_gradient,
        rel
    );

    assert!(
        cost_at_zero.is_finite() && grad_at_zero.iter().all(|v| v.is_finite()),
        "ψ-gradient and cost must be finite at θ=0"
    );
}
#[test]
fn iso_kappa_duchon_dx_dpsi_matches_fd() {
    // Compare the production frozen-spec design jets against centered FD in
    // the collection's invariant LOCAL chart.  The collection may choose a
    // different RRQR/whitened coefficient basis at every ψ, but differentiating
    // those arbitrary basis vectors is not statistical geometry.  Freeze the
    // current coefficient chart and apply the fixed row projector P_C to both
    // the analytic jet and the FD value path (gam#2760).
    let n = 80usize;
    let mut data = Array2::<f64>::zeros((n, 1));
    for i in 0..n {
        data[[i, 0]] = i as f64 / (n as f64 - 1.0);
    }
    let spec_orig = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "duchon_1d".to_string(),
            basis: SmoothBasisSpec::Duchon {
                feature_cols: vec![0],
                spec: DuchonBasisSpec {
                    radial_reparam: None,
                    periodic: None,
                    center_strategy: CenterStrategy::FarthestPoint { num_centers: 8 },
                    length_scale: Some(gam_terms::basis::MaternLengthScale::auto_resolved(1.0)),
                    power: 1.0,
                    nullspace_order: DuchonNullspaceOrder::Linear,
                    identifiability: SpatialIdentifiability::default(),
                    aniso_log_scales: None,
                    operator_penalties: DuchonOperatorPenaltySpec::default(),
                    boundary: OneDimensionalBoundary::Open,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
            joint_null_rotation: None,
        }],
        level: Default::default(),
    };
    let design = build_term_collection_design(data.view(), &spec_orig).unwrap_or_else(|e| panic!("{} failed: {:?}", "design", e));
    let frozen = freeze_term_collection_from_design(&spec_orig, &design).unwrap_or_else(|e| panic!("{} failed: {:?}", "freeze", e));

    let build_design_at = |psi: f64| -> Array2<f64> {
        // Rebuild design at psi via direct kernel build using frozen spec.
        let mut s = frozen.clone();
        if let SmoothBasisSpec::Duchon {
            spec: ref mut duchon,
            ..
        } = s.smooth_terms[0].basis
        {
            duchon.length_scale =
                Some(gam_terms::basis::MaternLengthScale::auto_resolved((-psi).exp()));
        }
        let d = build_term_collection_design(data.view(), &s).unwrap_or_else(|e| panic!("{} failed: {:?}", "rebuild", e));
        d.design.to_dense()
    };

    // Build derivative at psi=0.
    let psi_eval = 0.0_f64;
    let derivative_bundle =
        try_build_spatial_term_log_kappa_derivative(data.view(), &frozen, &design, 0)
            .unwrap_or_else(|e| panic!("{} failed: {:?}", "formula Duchon derivative should build", e))
            .expect("Duchon derivative should be available");
    let global_range = derivative_bundle.0;
    let p_total = derivative_bundle.1;
    let implicit_operator = derivative_bundle.8;
    let op = implicit_operator.unwrap_or_else(|| panic!("{} failed", "Duchon derivative should expose implicit operator"));
    let p = op.p_out();
    assert_eq!(p_total, design.design.ncols());
    assert_eq!(global_range.end - global_range.start, p);
    let smooth_start = global_range.start;
    let gauge = design.smooth.terms[0]
        .collection_gauge
        .as_ref()
        .expect("the intrinsic Duchon term must carry its collection gauge");
    let projector = FixedRowSpaceProjector::from_constraint_block(
        gauge.constraint_block.view(),
    )
    .expect("collection row-space projector");
    assert!(projector.rank() > 0, "the regression must arm a nonempty row gauge");
    let project_frozen_chart = |mut full: Array2<f64>| -> Array2<f64> {
        let mut smooth = full
            .slice(s![.., smooth_start..(smooth_start + p)])
            .to_owned();
        projector
            .project_matrix_in_place(&mut smooth)
            .expect("fixed-chart value projection");
        full.slice_mut(s![.., smooth_start..(smooth_start + p)])
            .assign(&smooth);
        full
    };

    // FD reference.
    let h = 1e-4_f64;
    let x_plus = project_frozen_chart(build_design_at(psi_eval + h));
    let x_minus = project_frozen_chart(build_design_at(psi_eval - h));
    eprintln!(
        "[DXDPSI_FD] X(+h)[0,0..3]={:?} X(-h)[0,0..3]={:?}",
        x_plus.row(0).iter().take(3).copied().collect::<Vec<_>>(),
        x_minus.row(0).iter().take(3).copied().collect::<Vec<_>>(),
    );
    eprintln!(
        "[DXDPSI_FD] X(+h) shape={:?} X(-h) shape={:?} p_out={}",
        x_plus.shape(),
        x_minus.shape(),
        p,
    );
    // Also build at psi_eval to compare cols.
    let x_at = project_frozen_chart(build_design_at(psi_eval));
    let orig_design = build_term_collection_design(data.view(), &spec_orig).unwrap_or_else(|e| panic!("{} failed: {:?}", "rebuild orig", e));
    eprintln!(
        "[DXDPSI_FD] X(psi_eval) shape={:?} orig_design.ncols={}",
        x_at.shape(),
        orig_design.design.ncols(),
    );

    // Multiply analytic operator by unit basis vectors.
    let mut analytic = Array2::<f64>::zeros((n, p));
    let mut basisv = Array1::<f64>::zeros(p);
    for j in 0..p {
        basisv[j] = 1.0;
        let col = op.forward_mul(0, &basisv.view()).unwrap_or_else(|e| panic!("{} failed: {:?}", "forward_mul", e));
        analytic.column_mut(j).assign(&col);
        basisv[j] = 0.0;
    }
    let mut analytic_second = Array2::<f64>::zeros((n, p));
    for j in 0..p {
        basisv[j] = 1.0;
        let col = op
            .forward_mul_second_diag(0, &basisv.view())
            .unwrap_or_else(|e| panic!("second forward_mul failed: {e:?}"));
        analytic_second.column_mut(j).assign(&col);
        basisv[j] = 0.0;
    }

    let relative_cross_residual = |jet: &Array2<f64>| -> f64 {
        let cross = gauge.constraint_block.t().dot(jet);
        let cross_norm = cross.iter().map(|value| value * value).sum::<f64>().sqrt();
        let constraint_norm = gauge
            .constraint_block
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        let jet_norm = jet.iter().map(|value| value * value).sum::<f64>().sqrt();
        cross_norm / (constraint_norm * jet_norm).max(f64::MIN_POSITIVE)
    };
    let first_orthogonality = relative_cross_residual(&analytic);
    let second_orthogonality = relative_cross_residual(&analytic_second);
    assert!(
        first_orthogonality <= 1e-8 && second_orthogonality <= 1e-8,
        "collection-gauged design jets must stay orthogonal to C: first={first_orthogonality:.3e}, second={second_orthogonality:.3e}"
    );

    // Also check transpose_mul: X_tau^T v for v of length n.
    // FD reference: X_tau^T v should be (X(+h)^T - X(-h)^T)/(2h) · v.
    let v_test = Array1::<f64>::from_shape_fn(n, |i| (i as f64 * 0.07).sin());
    let analytic_tv = op.transpose_mul(0, &v_test.view()).unwrap_or_else(|e| panic!("{} failed: {:?}", "transpose_mul", e));
    let fd_tv_full = (&x_plus.t() - &x_minus.t()) / (2.0 * h);
    let fd_tv = fd_tv_full.dot(&v_test);
    // Extract smooth portion only
    let fd_tv_smooth = fd_tv.slice(s![smooth_start..(smooth_start + p)]).to_owned();
    let max_tv_diff = analytic_tv
        .iter()
        .zip(fd_tv_smooth.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    let max_tv_abs = analytic_tv.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    eprintln!(
        "[DXDPSI_TV] max|analytic_tv - fd_tv|={:.3e}  max|analytic_tv|={:.3e}",
        max_tv_diff, max_tv_abs
    );
    eprintln!(
        "[DXDPSI_TV] analytic_tv={:?}",
        analytic_tv.iter().take(p).copied().collect::<Vec<_>>()
    );
    eprintln!(
        "[DXDPSI_TV] fd_tv_smooth={:?}",
        fd_tv_smooth.iter().take(p).copied().collect::<Vec<_>>()
    );
    let fd_full = (&x_plus - &x_minus) / (2.0 * h);
    let fd = fd_full
        .slice(s![.., smooth_start..(smooth_start + p)])
        .to_owned();
    let fd_second_full = (&x_plus - &(2.0 * &x_at) + &x_minus) / (h * h);
    let fd_second = fd_second_full
        .slice(s![.., smooth_start..(smooth_start + p)])
        .to_owned();
    let mut max_diff = 0.0_f64;
    let mut max_abs = 0.0_f64;
    for i in 0..n {
        for j in 0..p {
            let d = (analytic[[i, j]] - fd[[i, j]]).abs();
            if d > max_diff {
                max_diff = d;
            }
            if analytic[[i, j]].abs() > max_abs {
                max_abs = analytic[[i, j]].abs();
            }
        }
    }
    eprintln!(
        "[DXDPSI_FD] max|analytic - fd|={:.3e}  max|analytic|={:.3e}",
        max_diff, max_abs
    );
    eprintln!(
        "[DXDPSI_FD] analytic[0,..]={:?}",
        analytic.row(0).iter().take(p).copied().collect::<Vec<_>>(),
    );
    eprintln!(
        "[DXDPSI_FD] fd[0,..]={:?}",
        fd.row(0).iter().take(p).copied().collect::<Vec<_>>(),
    );
    assert!(max_diff < 5e-3 * max_abs.max(1e-3), "dX/dψ mismatch");
    let max_second_diff = analytic_second
        .iter()
        .zip(fd_second.iter())
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0_f64, f64::max);
    let max_second_abs = analytic_second
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_second_diff < 2e-2 * max_second_abs.max(1e-3),
        "d²X/dψ² mismatch: max_diff={max_second_diff:.3e}, scale={max_second_abs:.3e}"
    );
}

/// #2454 MEASUREMENT (reports, never fails): put the MONOTONE fixture's own spec
/// through an evaluator whose gradient can be finite-difference-checked.
///
/// Everything claiming `∂V/∂ρ = −c·λ` on #2454 came from the standard-REML
/// certificate's printed probe gradients, which have never been FD-verified.
/// Every ladder that HAS been FD-verified runs the joint iso-κ evaluator and
/// saturates correctly. The two disagree, so the discriminator is to run the
/// SAME fixture — `length_scale = 12.0`, 12 centers, n=60, d=2,
/// `double_penalty: true`, `CenterSumToZero` — through the checkable evaluator.
///
///   `|g|` decaying, FD agreeing ⇒ the criterion is bounded for this fixture and
///        the standard-REML path's printed gradient is the defect;
///   `|g| ∝ e^ρ` reproduced AND FD-confirmed ⇒ the criterion really is unbounded
///        and both of my mechanism hypotheses were wrong.
///
/// `ĉ = −e^ρ·∂V/∂ρ` is reported alongside so the tail law is directly readable.
/// The ψ = log κ a frozen single-Matérn fixture was built at, `−ln ℓ` for its frozen
/// length scale ℓ (#2901). Its penalty blocks are rooted at the structural ranks
/// frozen there (578b781e71). The #2454 fixture's Matérn Grams keep all eleven
/// eigenvalues resolved only near that ψ: one to two fall inside the rounding band by
/// ψ = 0 (lane probe 1283290), and those trials are refused. A ρ-gradient check on
/// that fixture is therefore taken at the ψ its model was fitted at.
fn frozen_matern_log_kappa(frozen: &TermCollectionSpec) -> f64 {
    match &frozen.smooth_terms[0].basis {
        SmoothBasisSpec::Matern { spec, .. } => -spec
            .length_scale
            .resolved()
            .expect("a frozen Matérn length scale")
            .ln(),
        other => panic!("the #2454 fixture is a single Matérn term, got {other:?}"),
    }
}

#[test]
fn zz_measure_monotone_fixture_through_checkable_evaluator_2454() {
    let n = 60usize;
    let d = 2usize;
    let mut data = Array2::<f64>::zeros((n, d));
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let x0 = i as f64 / (n as f64 - 1.0);
        let x1 = (i as f64 * 0.17).sin();
        data[[i, 0]] = x0;
        data[[i, 1]] = x1;
        y[i] = (3.0 * x0).cos() + 0.35 * x1;
    }
    let weights = Array1::ones(n);
    let offset = Array1::zeros(n);
    let spec = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "matern".to_string(),
            basis: SmoothBasisSpec::Matern {
                feature_cols: vec![0, 1],
                spec: MaternBasisSpec {
                    periodic: None,
                    center_strategy: CenterStrategy::FarthestPoint { num_centers: 12 },
                    length_scale: gam_terms::basis::MaternLengthScale::auto_resolved(12.0),
                    nu: MaternNu::FiveHalves,
                    include_intercept: false,
                    double_penalty: true,
                    identifiability: MaternIdentifiability::CenterSumToZero,
                    aniso_log_scales: None,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
            joint_null_rotation: None,
        }],
        level: Default::default(),
    };
    let fit_opts = FitOptions {
        compute_inference: false,
        max_iter: 200,
        tol: 1e-12,
        ..FitOptions::default()
    };
    let family = LikelihoodSpec::gaussian_identity();

    let design = build_term_collection_design(data.view(), &spec)
        .unwrap_or_else(|e| panic!("design failed: {e:?}"));
    let frozen = freeze_term_collection_from_design(&spec, &design)
        .unwrap_or_else(|e| panic!("freeze failed: {e:?}"));
    let frozen_design = build_term_collection_design(data.view(), &frozen)
        .unwrap_or_else(|e| panic!("frozen design failed: {e:?}"));
    let spatial_terms = spatial_length_scale_term_indices(&frozen);
    let dims_per_term = spatial_dims_per_term(&frozen, &spatial_terms);
    let rho_dim = frozen_design.penalties.len();
    let psi_dim: usize = dims_per_term.iter().sum();
    eprintln!("[zz-mono-2454] rho_dim={rho_dim} psi_dim={psi_dim} p={}", frozen_design.design.ncols());

    let external_opts = external_opts_for_design(&family, &frozen_design, &fit_opts);
    let mut cache = SingleBlockExactJointDesignCache::new(
        data.view(),
        frozen.clone(),
        frozen_design.clone(),
        spatial_terms.clone(),
        rho_dim,
        dims_per_term.clone(),
    )
    .unwrap_or_else(|e| panic!("cache failed: {e:?}"));
    let mut evaluator = gam_solve::estimate::ExternalJointHyperEvaluator::new(
        y.view(),
        weights.view(),
        &frozen_design.design,
        offset.view(),
        &frozen_design.penalties,
        &external_opts,
        "#2454 monotone fixture evaluator",
    )
    .unwrap_or_else(|e| panic!("evaluator failed: {e:?}"));

    let cost_at = |theta: &Array1<f64>,
                   cache: &mut SingleBlockExactJointDesignCache<'_>,
                   evaluator: &mut gam_solve::estimate::ExternalJointHyperEvaluator<'_>|
     -> f64 {
        cache.ensure_theta(theta).unwrap_or_else(|e| panic!("ensure_theta: {e:?}"));
        let design = cache.design();
        evaluator
            .evaluate_cost_only(
                &design.design,
                &design.penalties,
                &design.nullspace_dims,
                design.linear_constraints.clone(),
                theta,
                rho_dim,
                None,
                "#2454 cost-only",
                None,
            )
            .unwrap_or_else(|e| panic!("cost-only: {e:?}"))
    };
    let analytic_at = |theta: &Array1<f64>,
                       cache: &mut SingleBlockExactJointDesignCache<'_>,
                       evaluator: &mut gam_solve::estimate::ExternalJointHyperEvaluator<'_>|
     -> (f64, Array1<f64>) {
        cache.ensure_theta(theta).expect("ensure_theta");
        let hyper_dirs = try_build_spatial_log_kappa_hyper_dirs(
            data.view(),
            cache.spec(),
            cache.design(),
            &cache.spatial_terms,
        )
        .unwrap_or_else(|e| panic!("hyper dirs: {e:?}"))
        .expect("hyper dirs present");
        let (cost, grad, _h) = evaluate_joint_reml_outer_eval_at_theta(
            evaluator,
            cache.design(),
            theta,
            rho_dim,
            hyper_dirs,
            None,
            gam_solve::rho_optimizer::OuterEvalOrder::ValueAndGradient,
            None,
        )
        .unwrap_or_else(|e| panic!("outer eval: {e:?}"));
        (cost, grad)
    };

    // #2454 STEP-LAW at the sign-disagreement point. At rho=15 the analytic and
    // FD gradients disagree by 166% AND on the SIGN (an=+6.499e-2, fd=-9.835e-2,
    // gap 0.163). A cost-noise floor of nu~1e-11 gives nu/h ~ 3e-8 at h=3e-4,
    // seven orders too small, so either the inner solve's noise explodes here or
    // truncation needs a third derivative of order 1e7. Sweeping h separates
    // them WITHOUT needing a higher-precision reference:
    //     gap proportional to 1/h  => NOISE (inner PIRLS not resolving at rho=15)
    //     gap proportional to h^2  => TRUNCATION (FD wrong; analytic stands)
    //     gap flat in h            => the ANALYTIC gradient is wrong
    {
        let value = 15.0_f64;
        let mut theta = Array1::<f64>::zeros(rho_dim + psi_dim);
        for j in 0..rho_dim {
            theta[j] = value;
        }
        theta.slice_mut(s![rho_dim..]).fill(frozen_matern_log_kappa(&frozen));
        let (cost, grad) = analytic_at(&theta, &mut cache, &mut evaluator);
        let an = grad[0];
        eprintln!("[zz-steplaw15-2454] rho=15 COST={cost:+.12e} analytic_rho0={an:+.8e}");
        for hh in [1e-2_f64, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6] {
            let mut plus = theta.clone();
            plus[0] += hh;
            let mut minus = theta.clone();
            minus[0] -= hh;
            let cp = cost_at(&plus, &mut cache, &mut evaluator);
            let cm = cost_at(&minus, &mut cache, &mut evaluator);
            let fd = (cp - cm) / (2.0 * hh);
            let gap = an - fd;
            eprintln!(
                "[zz-steplaw15-2454] h={hh:.1e} fd={fd:+.8e} gap={gap:+.4e} \
                 gap_times_h={:.4e} gap_over_h2={:.4e}",
                gap * hh,
                gap / (hh * hh)
            );
        }
    }
    let h = 3e-4_f64;
    for value in [6.0_f64, 9.0, 12.0, 15.0, 18.0, 21.0] {
        let mut theta = Array1::<f64>::zeros(rho_dim + psi_dim);
        for j in 0..rho_dim {
            theta[j] = value;
        }
        theta.slice_mut(s![rho_dim..]).fill(frozen_matern_log_kappa(&frozen));
        let (cost, grad) = analytic_at(&theta, &mut cache, &mut evaluator);
        for j in 0..rho_dim {
            let mut plus = theta.clone();
            plus[j] += h;
            let mut minus = theta.clone();
            minus[j] -= h;
            let cp = cost_at(&plus, &mut cache, &mut evaluator);
            let cm = cost_at(&minus, &mut cache, &mut evaluator);
            let fd = (cp - cm) / (2.0 * h);
            let an = grad[j];
            let denom = fd.abs().max(an.abs()).max(1e-12);
            eprintln!(
                "[zz-mono-2454] rho={value:5.1} j={j} COST={cost:+.10e} an={an:+.6e} \
                 fd={fd:+.6e} rel={:.3e} chat_an={:+.6e}",
                (an - fd).abs() / denom,
                -value.exp() * an
            );
        }
    }
}

/// One rung of the #2454 ladder: the analytic outer gradient, the central
/// finite difference of the same criterion, and the two penalty-energy
/// spellings behind the `fixed_beta` channel, at one ρ and one ρ-coordinate.
#[derive(Clone, Copy, Debug)]
struct RhoGradientLadderRow2454 {
    rho: f64,
    coordinate: usize,
    lambda: f64,
    cost: f64,
    analytic_total: f64,
    finite_difference_total: f64,
    analytic_fixed_beta: f64,
    finite_difference_fixed_beta: f64,
    analytic_logdet_h: f64,
    finite_difference_logdet_h: f64,
    analytic_logdet_s: f64,
    finite_difference_logdet_s: f64,
    analytic_kkt: f64,
    finite_difference_kkt: f64,
    block_quadratic: f64,
    penalty_energy_criterion: f64,
    penalty_energy_blocks: f64,
    penalized_rank: usize,
    declared_null_dim: usize,
    beta_null_energy: f64,
    /// The rank the criterion's `−½log|S(λ)|₊` ranges over, and its value. The
    /// criterion's asymptotic slope in ρ is `½(penalized_rank − logdet_rank)`,
    /// so these two integers decide whether an interior optimum exists at all.
    logdet_rank: usize,
    logdet_value: f64,
}

/// Run the #2454 ladder on the fixture the issue was opened against: the
/// monotone spatial-length-scale spec (`matern` ν=5/2, `length_scale = 12.0`,
/// 12 `FarthestPoint` centers, n=60, d=2, `double_penalty: true`,
/// `CenterSumToZero`), put through the joint iso-κ evaluator so its gradient is
/// finite-difference-checkable.
///
/// Every ρ coordinate is held at the same `value` and each is differenced in
/// turn. The typed ρ-block audit (`enable_rho_outer_audit`) supplies both the
/// criterion VALUE split and the matching per-ρ analytic gradient split, so each
/// component can be graded against the gradient part that owns it instead of
/// only their sum.
fn rho_gradient_part_ladder_2454(
    rho_values: &[f64],
    step: f64,
) -> Vec<RhoGradientLadderRow2454> {
    rho_gradient_part_ladder_family_2454(rho_values, step, LikelihoodSpec::gaussian_identity())
}

/// The #2454 ladder over an arbitrary family.
///
/// #2623/#2644 DISCRIMINATOR. The Gaussian-identity ladder above can only grade
/// three of the four criterion channels: a Gaussian fit is dispersion-profiled
/// (`DispersionHandling::ProfiledGaussian`), and the inner-KKT envelope
/// correction `−½rᵀH⁻¹r` is gated on `DispersionHandling::Fixed` — so the `kkt`
/// column is identically zero on every Gaussian rung and its analytic-vs-FD
/// comparison is vacuous. Every non-Gaussian family takes the `Fixed` branch,
/// which is where the correction, and its ρ-derivative
/// `−a_kᵀq + ½qᵀA_kq`, actually run.
///
/// Threading the family through the SAME ladder (one fixture, one audit, one FD
/// stencil) is what makes the two arms comparable: a channel that is clean on
/// the Gaussian arm and dirty on the binomial arm is the KKT channel by
/// elimination, with no second code path to have drifted.
fn rho_gradient_part_ladder_family_2454(
    rho_values: &[f64],
    step: f64,
    family: LikelihoodSpec,
) -> Vec<RhoGradientLadderRow2454> {
    use gam_solve::estimate::outer_eval_capture::{
        enable_rho_outer_audit, take_rho_outer_audit, PenaltyEnergyAudit, RhoOuterAudit,
    };

    let n = 60usize;
    let d = 2usize;
    let mut data = Array2::<f64>::zeros((n, d));
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let x0 = i as f64 / (n as f64 - 1.0);
        let x1 = (i as f64 * 0.17).sin();
        data[[i, 0]] = x0;
        data[[i, 1]] = x1;
        let eta = (3.0 * x0).cos() + 0.35 * x1;
        y[i] = if family.is_gaussian_identity() {
            eta
        } else {
            // Smooth, non-separating Bernoulli labels (the `well_conditioned`
            // recipe from `build_iso_kappa_fixture`): a deterministic logistic
            // threshold against a fixed phase grid keeps fitted μ away from
            // {0,1}, so `H` stays well conditioned and the FD oracle grades the
            // KKT channel rather than the conditioning of the inner solve.
            let p = 1.0 / (1.0 + (-0.6 * eta).exp());
            let u = 0.5 * ((5.0 * (i as f64) + 0.5).sin() + 1.0);
            if u < p {
                1.0
            } else {
                0.0
            }
        };
    }
    let weights = Array1::ones(n);
    let offset = Array1::zeros(n);
    let spec = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "matern".to_string(),
            basis: SmoothBasisSpec::Matern {
                feature_cols: vec![0, 1],
                spec: MaternBasisSpec {
                    periodic: None,
                    center_strategy: CenterStrategy::FarthestPoint { num_centers: 12 },
                    length_scale: gam_terms::basis::MaternLengthScale::auto_resolved(12.0),
                    nu: MaternNu::FiveHalves,
                    include_intercept: false,
                    double_penalty: true,
                    identifiability: MaternIdentifiability::CenterSumToZero,
                    aniso_log_scales: None,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
            joint_null_rotation: None,
        }],
        level: Default::default(),
    };
    let fit_opts = FitOptions {
        compute_inference: false,
        max_iter: 200,
        tol: 1e-12,
        ..FitOptions::default()
    };
    let design = build_term_collection_design(data.view(), &spec)
        .unwrap_or_else(|e| panic!("design failed: {e:?}"));
    let frozen = freeze_term_collection_from_design(&spec, &design)
        .unwrap_or_else(|e| panic!("freeze failed: {e:?}"));
    let frozen_design = build_term_collection_design(data.view(), &frozen)
        .unwrap_or_else(|e| panic!("frozen design failed: {e:?}"));
    let spatial_terms = spatial_length_scale_term_indices(&frozen);
    let dims_per_term = spatial_dims_per_term(&frozen, &spatial_terms);
    let rho_dim = frozen_design.penalties.len();
    let psi_dim: usize = dims_per_term.iter().sum();

    let external_opts = external_opts_for_design(&family, &frozen_design, &fit_opts);
    let mut cache = SingleBlockExactJointDesignCache::new(
        data.view(),
        frozen.clone(),
        frozen_design.clone(),
        spatial_terms.clone(),
        rho_dim,
        dims_per_term.clone(),
    )
    .unwrap_or_else(|e| panic!("cache failed: {e:?}"));
    let mut evaluator = gam_solve::estimate::ExternalJointHyperEvaluator::new(
        y.view(),
        weights.view(),
        &frozen_design.design,
        offset.view(),
        &frozen_design.penalties,
        &external_opts,
        "#2454 part decomposition",
    )
    .unwrap_or_else(|e| panic!("evaluator failed: {e:?}"));

    // Cost-only evaluation that ALSO returns the criterion component split and
    // the two penalty-energy spellings.
    let cost_parts_at = |theta: &Array1<f64>,
                         cache: &mut SingleBlockExactJointDesignCache<'_>,
                         evaluator: &mut gam_solve::estimate::ExternalJointHyperEvaluator<'_>|
     -> (f64, [f64; 4], PenaltyEnergyAudit) {
        cache
            .ensure_theta(theta)
            .unwrap_or_else(|e| panic!("ensure_theta: {e:?}"));
        enable_rho_outer_audit();
        let design = cache.design();
        {
            // TEMPORARY 2454 diagnostic: what the criterion and the frame each see.
            let p = design.design.ncols();
            for (k, cp) in design.penalties.iter().enumerate() {
                let frob = cp.local.iter().map(|v| v * v).sum::<f64>().sqrt();
                let local_rank = gam_terms::construction::balanced_penalty_structural_rank(
                    std::iter::once((cp.local.view(), 0..cp.local.nrows())),
                    cp.local.nrows(),
                )
                .expect("single-penalty balanced rank");
                println!(
                    "[2454-DIAG] k={k} col_range={:?} local={}x{} local_frob={frob:.3e} local_rank={local_rank} hint={:?} op={}",
                    cp.col_range,
                    cp.local.nrows(),
                    cp.local.ncols(),
                    cp.structure_hint,
                    cp.op.is_some()
                );
            }
            let balanced = gam_terms::construction::balanced_penalty_structural_rank(
                design
                    .penalties
                    .iter()
                    .map(|cp| (cp.local.view(), cp.col_range.clone())),
                p,
            );
            println!(
                "[2454-DIAG] p={p} nullspace_dims={:?} balanced_structural_rank={:?}",
                design.nullspace_dims, balanced
            );
        }
        let cost = evaluator
            .evaluate_cost_only(
                &design.design,
                &design.penalties,
                &design.nullspace_dims,
                design.linear_constraints.clone(),
                theta,
                rho_dim,
                None,
                "#2454 cost-only parts",
                None,
            )
            .unwrap_or_else(|e| panic!("cost-only: {e:?}"));
        let audit: RhoOuterAudit = take_rho_outer_audit().expect("rho audit armed");
        let (audit_cost, components) = audit
            .criterion
            .expect("criterion components recorded for every eval");
        assert!(
            (audit_cost - cost).abs() <= 1e-9 * cost.abs().max(1.0),
            "audit cost {audit_cost:+.12e} disagrees with returned cost {cost:+.12e}"
        );
        (
            cost,
            components,
            audit.penalty_energy.expect("penalty energy recorded"),
        )
    };

    let analytic_at = |theta: &Array1<f64>,
                       cache: &mut SingleBlockExactJointDesignCache<'_>,
                       evaluator: &mut gam_solve::estimate::ExternalJointHyperEvaluator<'_>|
     -> (f64, RhoOuterAudit) {
        cache.ensure_theta(theta).expect("ensure_theta");
        let hyper_dirs = try_build_spatial_log_kappa_hyper_dirs(
            data.view(),
            cache.spec(),
            cache.design(),
            &cache.spatial_terms,
        )
        .unwrap_or_else(|e| panic!("hyper dirs: {e:?}"))
        .expect("hyper dirs present");
        enable_rho_outer_audit();
        let (cost, _grad, _h) = evaluate_joint_reml_outer_eval_at_theta(
            evaluator,
            cache.design(),
            theta,
            rho_dim,
            hyper_dirs,
            None,
            gam_solve::rho_optimizer::OuterEvalOrder::ValueAndGradient,
            None,
        )
        .unwrap_or_else(|e| panic!("outer eval: {e:?}"));
        (cost, take_rho_outer_audit().expect("rho audit armed"))
    };

    let mut rows = Vec::new();
    for &value in rho_values {
        let mut theta = Array1::<f64>::zeros(rho_dim + psi_dim);
        for j in 0..rho_dim {
            theta[j] = value;
        }
        theta.slice_mut(s![rho_dim..]).fill(frozen_matern_log_kappa(&frozen));
        let (cost, audit) = analytic_at(&theta, &mut cache, &mut evaluator);
        let energy = audit.penalty_energy.expect("penalty energy recorded");
        let frame = audit.penalty_frame.as_ref();
        for j in 0..rho_dim {
            let mut plus = theta.clone();
            plus[j] += step;
            let mut minus = theta.clone();
            minus[j] -= step;
            let (cost_plus, comp_plus, _) = cost_parts_at(&plus, &mut cache, &mut evaluator);
            let (cost_minus, comp_minus, _) = cost_parts_at(&minus, &mut cache, &mut evaluator);
            let part = audit
                .parts
                .iter()
                .find(|part| part.index == j)
                .copied()
                .expect("rho gradient part recorded");
            let fd = |idx: usize| (comp_plus[idx] - comp_minus[idx]) / (2.0 * step);
            rows.push(RhoGradientLadderRow2454 {
                rho: value,
                coordinate: j,
                lambda: part.lambda,
                cost,
                analytic_total: part.total,
                finite_difference_total: (cost_plus - cost_minus) / (2.0 * step),
                analytic_fixed_beta: part.fixed_beta,
                finite_difference_fixed_beta: fd(0),
                analytic_logdet_h: part.logdet_h,
                finite_difference_logdet_h: fd(1),
                analytic_logdet_s: part.logdet_s,
                finite_difference_logdet_s: fd(2),
                analytic_kkt: part.total
                    - (part.fixed_beta + part.logdet_h + part.logdet_s),
                finite_difference_kkt: fd(3),
                block_quadratic: part.block_quadratic,
                penalty_energy_criterion: energy.stable,
                penalty_energy_blocks: energy.block_sum,
                penalized_rank: frame.map_or(0, |f| f.e_rows),
                declared_null_dim: frame.map_or(0, |f| f.null_dim),
                beta_null_energy: frame.map_or(f64::NAN, |f| f.beta_null_energy),
                logdet_rank: frame.map_or(0, |f| f.penalty_logdet_rank),
                logdet_value: frame.map_or(f64::NAN, |f| f.penalty_logdet_value),
            });
        }
    }
    rows
}

/// #2454 GATE: the outer ρ-gradient must differentiate the penalty the
/// criterion applies, so its analytic-vs-FD error must NOT scale with λ.
///
/// The defect this pins was an additive `+5.0e-8·λ` in the `fixed_beta`
/// channel: the criterion's penalty is the split-projected `S̃(λ) = E(λ)ᵀE(λ)`
/// (the reparameterization keeps only balanced-penalty eigendirections above a
/// relative rank tolerance, so `H`, `log|S|₊` and the inner solve share one rank
/// structure), while the gradient read the UNPROJECTED blocks `S_k`, whose own
/// root ranks exceed the split's penalized rank on this fixture. β̂ is
/// unpenalized in the discarded directions, so `Σ_k λ_k β̂ᵀS_kβ̂` charged energy
/// the criterion never paid — and `∂/∂ρ_k` multiplied that phantom by `λ_k`.
///
/// The gate is deliberately expressed as a SCALING statement rather than a
/// tolerance on one rung. A tolerance at `ρ = 15` alone could be met by a
/// coincidentally small coefficient; only "the error at λ = 3.3e6 is the same
/// size as the error at λ = 4.0e2" rules out a term proportional to λ. The
/// measured pre-fix ratio across this span was ~8000× (i.e. exactly `λ`); the
/// post-fix ratio is ~1.7×, the central-difference truncation floor.
#[test]
fn outer_rho_gradient_error_does_not_scale_with_lambda_2454() {
    let step = 3e-4_f64;
    let rows = rho_gradient_part_ladder_2454(&[6.0, 9.0, 12.0, 15.0], step);
    assert!(!rows.is_empty(), "ladder produced no rungs");
    assert!(
        rows.iter().all(|row| row.penalized_rank > 0),
        "the penalty-frame audit did not report a penalized rank; the gate would \
         then be grading an unarmed instrument"
    );

    let worst_at = |rho: f64| -> f64 {
        rows.iter()
            .filter(|row| row.rho == rho)
            .map(|row| (row.analytic_total - row.finite_difference_total).abs())
            .fold(0.0_f64, f64::max)
    };
    let low = worst_at(6.0);
    let high = worst_at(15.0);
    let lambda_ratio = 15.0_f64.exp() / 6.0_f64.exp();

    let report = || -> String {
        rows.iter()
            .map(|row| {
                format!(
                    "rho={:5.1} j={} lambda={:.4e} an={:+.10e} fd={:+.10e} gap={:+.4e} \
                     gap/lambda={:+.4e} | fixed_beta an={:+.6e} fd={:+.6e} | \
                     energy criterion={:+.10e} blocks={:+.10e} ratio={:.9} | \
                     penalized_rank={} null_dim={} beta_null_energy={:.4e}",
                    row.rho,
                    row.coordinate,
                    row.lambda,
                    row.analytic_total,
                    row.finite_difference_total,
                    row.analytic_total - row.finite_difference_total,
                    (row.analytic_total - row.finite_difference_total) / row.lambda,
                    row.analytic_fixed_beta,
                    row.finite_difference_fixed_beta,
                    row.penalty_energy_criterion,
                    row.penalty_energy_blocks,
                    row.penalty_energy_criterion / row.penalty_energy_blocks,
                    row.penalized_rank,
                    row.declared_null_dim,
                    row.beta_null_energy,
                )
            })
            .collect::<Vec<_>>()
            .join("\n  ")
    };

    // 1. Absolute: the gradient must be usable in the saturated region at all.
    //    Pre-fix this reached 1.63e-1 against a true gradient of -1.77, i.e. it
    //    reported the wrong sign relative to FD.
    const ABSOLUTE_GAP_BOUND: f64 = 1.0e-4;
    assert!(
        high <= ABSOLUTE_GAP_BOUND,
        "#2454: worst |analytic - fd| at rho=15 is {high:.4e}, above {ABSOLUTE_GAP_BOUND:.1e}\n  {}",
        report()
    );

    // 2. Scaling: the error must not grow like lambda. Allow a generous 50x
    //    against a lambda ratio of 8103x, so the gate distinguishes "flat" from
    //    "proportional to lambda" without being brittle about the FD floor.
    const SCALING_HEADROOM: f64 = 50.0;
    let floor = 1.0e-9;
    assert!(
        high <= SCALING_HEADROOM * low.max(floor),
        "#2454: worst |analytic - fd| grew from {low:.4e} at rho=6 to {high:.4e} at rho=15 \
         (ratio {:.1}x) while lambda grew {lambda_ratio:.0}x -- that is a gradient error \
         proportional to lambda\n  {}",
        high / low.max(floor),
        report()
    );

    // 3. Structural: the two penalty-energy spellings must be ONE quantity. This
    //    is the mechanism itself rather than its symptom, and it holds at every
    //    lambda rather than only where the FD oracle is sharp.
    for row in &rows {
        let ratio = row.penalty_energy_criterion / row.penalty_energy_blocks;
        assert!(
            (ratio - 1.0).abs() <= 1.0e-9,
            "#2454: the criterion's penalty energy {:.12e} and the gradient's block sum \
             {:.12e} differ by {:.3e} relative at rho={:.1} -- the gradient is \
             differentiating a penalty the criterion does not apply\n  {}",
            row.penalty_energy_criterion,
            row.penalty_energy_blocks,
            ratio - 1.0,
            row.rho,
            report()
        );
    }
}

/// #2454 GATE: the criterion's two determinant terms must be two views of ONE
/// penalty, so `log|S|₊` may not charge a rank `log|H|` cannot inflate.
///
/// `V = −ℓ + ½β̂ᵀS̃β̂ + ½log|H| − ½log|S|₊` with `H = −∇²ℓ + S̃`, where
/// `S̃(λ) = Π(Σ_k λ_k S_k)Π` is the penalty the reparameterization built and the
/// inner solve minimized. `½log|H|` therefore grows at most `rank(S̃)/2` per
/// unit ρ, no matter how large λ becomes. If `−½log|S|₊` is taken on a penalty
/// of a DIFFERENT rank `r`, the two halves saturate at different rates and
///
/// ```text
/// ∂V/∂ρ → ½(rank(S̃) − r)   per unit ρ, forever,
/// ```
///
/// which for `r > rank(S̃)` is a criterion unbounded below: no interior
/// optimum, no λ=∞ face, and an outer search that arrives at the box edge.
/// That is what this fixture measured — `rank(S̃) = 8` against `r = 10`, giving
/// a `−1` per unit ρ tail that COST followed from ρ≈27 onward.
///
/// The gate is expressed as a rank identity rather than as a tolerance on the
/// criterion, because it is exact at EVERY λ — it does not need the FD oracle
/// to be sharp, or `log|H|` to have saturated, or the search to have reached
/// the tail. Both halves are read off the criterion's own recorded state: the
/// declared rank, and the growth of `log|S|₊` itself, which is affine in ρ at
/// fixed rank with slope exactly `rank(S)`.
///
/// Deliberately NOT read off the gradient's `logdet_s` part. That attribution
/// is route-dependent: the cancellation-free fused route returns
/// `tr(G_ε·Ḣ_k) − det1_k` as one number and books it whole to `logdet_h`, which
/// is honest but makes `logdet_s` zero. The criterion value carries the same
/// fact with no such ambiguity.
#[test]
fn penalty_logdet_ranks_the_same_subspace_the_hessian_carries_2454() {
    let rungs = [6.0_f64, 12.0, 18.0, 24.0];
    let rows = rho_gradient_part_ladder_2454(&rungs, 3e-4);
    assert!(!rows.is_empty(), "ladder produced no rungs");

    let report = || -> String {
        rows.iter()
            .filter(|row| row.coordinate == 0)
            .map(|row| {
                format!(
                    "rho={:5.1} COST={:+.10e} penalized_rank={} logdet_rank={} \
                     log|S|_+={:+.8e}",
                    row.rho, row.cost, row.penalized_rank, row.logdet_rank, row.logdet_value,
                )
            })
            .collect::<Vec<_>>()
            .join("\n  ")
    };

    for row in &rows {
        assert!(
            row.penalized_rank > 0 && row.logdet_rank > 0,
            "the penalty-frame audit did not report both ranks; the gate would then be \
             grading an unarmed instrument\n  {}",
            report()
        );
        // 1. The two ranks are one rank. `H` carries `S̃`; `log|S|₊` must too.
        assert_eq!(
            row.logdet_rank,
            row.penalized_rank,
            "#2454: the criterion's log|S|_+ ranges over rank {} while the penalty H \
             carries has rank {} at rho={:.1}. The LAML pair's asymptotic slope is then \
             {:+.1} per unit rho and the criterion has no interior optimum.\n  {}",
            row.logdet_rank,
            row.penalized_rank,
            row.rho,
            0.5 * (row.penalized_rank as f64 - row.logdet_rank as f64),
            report()
        );
    }

    // 2. The same statement as a RATE, which is what the tail actually feels.
    //    Every ρ coordinate moves together on this ladder, so
    //    `Δlog|S|₊/Δρ = Σ_k λ_k tr(S⁺S_k) = tr(S⁺S) = rank(S)` exactly, and
    //    `½log|H|` can answer at most `rank(S̃)` of it.
    let at = |rho: f64| -> Option<&RhoGradientLadderRow2454> {
        rows.iter().find(|row| row.rho == rho && row.coordinate == 0)
    };
    for pair in rungs.windows(2) {
        let (Some(low), Some(high)) = (at(pair[0]), at(pair[1])) else {
            continue;
        };
        let charged = (high.logdet_value - low.logdet_value) / (pair[1] - pair[0]);
        let carried = high.penalized_rank as f64;
        assert!(
            (charged - carried).abs() <= 1.0e-6 * carried.max(1.0),
            "#2454: over rho {:.1} -> {:.1} the criterion's log|S|_+ grows at \
             {charged:.9} per unit rho while H carries only {carried:.1} penalized \
             directions. The LAML pair therefore keeps a residual slope of {:+.4} per \
             unit rho that no lambda can cancel, and the criterion has no interior \
             optimum.\n  {}",
            pair[0],
            pair[1],
            0.5 * (carried - charged),
            report()
        );
    }
}

/// #2454 MEASUREMENT (reports, never fails): the full part decomposition.
///
/// Prints, per ρ and per ρ-coordinate, each criterion component's analytic
/// gradient part beside the central difference of the component it owns. This is
/// how the defect was localised to `fixed_beta` (its gap equalled the total's to
/// every digit, while `kkt` was exactly zero on both sides), and it is kept so a
/// future desync can be attributed to a channel in one run rather than graded
/// only as a sum.
#[test]
fn zz_measure_rho_gradient_part_decomposition_2454() {
    let rows = rho_gradient_part_ladder_2454(
        &[6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0, 27.0, 30.0],
        3e-4,
    );
    for row in &rows {
        if row.coordinate == 0 {
            eprintln!(
                "[zz-parts-2454] rho={:5.1} COST={:+.12e} penalized_rank={} null_dim={} \
                 logdet_rank={} logdet_S={:+.6e} \
                 beta_null_energy={:.4e} energy criterion={:+.12e} blocks={:+.12e} \
                 ratio={:.10}",
                row.rho,
                row.cost,
                row.penalized_rank,
                row.declared_null_dim,
                row.logdet_rank,
                row.logdet_value,
                row.beta_null_energy,
                row.penalty_energy_criterion,
                row.penalty_energy_blocks,
                row.penalty_energy_criterion / row.penalty_energy_blocks,
            );
        }
        eprintln!(
            "[zz-parts-2454]  j={} lambda={:.6e} q_k={:+.10e} lambda_q={:+.10e}",
            row.coordinate,
            row.lambda,
            row.block_quadratic,
            row.lambda * row.block_quadratic,
        );
        for (name, analytic, fd) in [
            ("total     ", row.analytic_total, row.finite_difference_total),
            (
                "fixed_beta",
                row.analytic_fixed_beta,
                row.finite_difference_fixed_beta,
            ),
            (
                "logdet_h  ",
                row.analytic_logdet_h,
                row.finite_difference_logdet_h,
            ),
            (
                "logdet_s  ",
                row.analytic_logdet_s,
                row.finite_difference_logdet_s,
            ),
            ("kkt       ", row.analytic_kkt, row.finite_difference_kkt),
        ] {
            eprintln!(
                "[zz-parts-2454]    {name} an={analytic:+.10e} fd={fd:+.10e} \
                 gap={:+.6e} gap_over_lambda={:+.6e}",
                analytic - fd,
                (analytic - fd) / row.lambda,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// gam#979 — component attribution: the Duchon ψ-derivative OBJECTS, differenced
// one at a time against the rebuilt forward objects.
//
// The criterion-level gates above answer "is ∇V right?". When one fails, the
// answer says nothing about WHICH of the assembled pieces moved: the design
// derivative `∂X/∂ψ`, or the penalty derivatives `∂S_k/∂ψ`. This harness
// differences each analytic block against a central difference of the SAME
// realized object the κ-optimizer rebuilds at `ψ ± h` (`ensure_theta`), and
// reports the Frobenius norms beside the gap — a derivative that is merely
// off by a factor and one that is missing altogether (norm ratio ≈ 0) are
// different defects, and the norm ratio is what tells them apart.
// ---------------------------------------------------------------------------

struct DuchonPsiComponentReport {
    design_rel_gap: f64,
    /// The Ridders ladder's own error estimate, relative to the same norm.
    design_rel_uncertainty: f64,
    design_norm_ratio: f64,
    penalty_rel_gaps: Vec<f64>,
    penalty_rel_uncertainties: Vec<f64>,
    penalty_norm_ratios: Vec<f64>,
}

fn frobenius(m: &Array2<f64>) -> f64 {
    m.iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn duchon_psi_component_report(label: &str, n: usize, axis: usize) -> DuchonPsiComponentReport {
    let fixture = build_iso_kappa_fixture(label, n, LikelihoodSpec::gaussian_identity(), false);
    assert!(axis < fixture.psi_dim, "{label}: requested ψ axis exists");
    let mut cache = fixture.cache();
    let theta_dim = fixture.rho_dim + fixture.psi_dim;
    // ψ = 0 is the shipped `length_scale=1` seed, where the large-scale line
    // searches fail.
    let theta = Array1::<f64>::zeros(theta_dim);
    let psi_slot = fixture.rho_dim + axis;
    cache.ensure_theta(&theta).expect("ensure_theta at the seed");
    let p_total = cache.design().design.ncols();
    let derivs = crate::spatial_psi_bridge::build_block_spatial_psi_derivatives(
        fixture.data.view(),
        cache.spec(),
        cache.design(),
    )
    .expect("spatial psi derivatives build")
    .expect("spatial psi derivatives present");
    assert_eq!(derivs.len(), fixture.psi_dim, "{label}: one block per ψ axis");
    let deriv = &derivs[axis];
    let x_psi_an: Array2<f64> = if deriv.x_psi.nrows() == n && deriv.x_psi.ncols() == p_total {
        deriv.x_psi.clone()
    } else {
        let op = deriv
            .implicit_operator
            .as_ref()
            .expect("dense x_psi placeholder implies an implicit operator");
        crate::custom_family::CustomFamilyPsiDerivativeOperator::as_materializable(op.as_ref())
            .expect("materializable implicit operator")
            .materialize_first(deriv.implicit_axis)
            .expect("materialize ∂X/∂ψ")
    };
    assert_eq!(x_psi_an.dim(), (n, p_total), "{label}: ∂X/∂ψ shape");
    // The criterion never materializes ∂X/∂ψ: it drives the operator's
    // streaming products. Pin them to the materialized block here so a defect
    // in one streaming branch cannot hide behind a passing materialized gate.
    if let Some(op) = deriv.implicit_operator.as_ref() {
        let op = op.as_ref();
        let axis = deriv.implicit_axis;
        let u = Array1::from_shape_fn(p_total, |j| ((j as f64) * 0.731 + 0.2).sin());
        let v = Array1::from_shape_fn(n, |i| ((i as f64) * 0.377 - 0.1).cos());
        let fwd = op.forward_mul(axis, &u.view()).expect("operator forward_mul");
        let fwd_dense = x_psi_an.dot(&u);
        let fwd_gap = (&fwd - &fwd_dense).mapv(f64::abs).sum() / fwd_dense.mapv(f64::abs).sum().max(1e-300);
        let tr = op.transpose_mul(axis, &v.view()).expect("operator transpose_mul");
        let tr_dense = x_psi_an.t().dot(&v);
        let tr_gap = (&tr - &tr_dense).mapv(f64::abs).sum() / tr_dense.mapv(f64::abs).sum().max(1e-300);
        let chunk = op.row_chunk_first(axis, 0..n).expect("operator row_chunk_first");
        let chunk_gap = frobenius(&(&chunk - &x_psi_an)) / frobenius(&x_psi_an).max(1e-300);
        eprintln!(
            "[{label} COMPONENT] streaming vs materialized ∂X/∂ψ: forward_mul rel={fwd_gap:.3e} \
             transpose_mul rel={tr_gap:.3e} row_chunk rel={chunk_gap:.3e}"
        );
        assert!(fwd_gap < 1e-10, "{label}: forward_mul disagrees with materialized ∂X/∂ψ by {fwd_gap:.3e}");
        assert!(tr_gap < 1e-10, "{label}: transpose_mul disagrees with materialized ∂X/∂ψ by {tr_gap:.3e}");
        assert!(chunk_gap < 1e-10, "{label}: row_chunk_first disagrees with materialized ∂X/∂ψ by {chunk_gap:.3e}");
    }
    // The spatial bridge emits the penalty ψ-derivatives as dense per-penalty
    // components (`s_psi_components`); the `PenaltyMatrix` form is only
    // populated by the transformation-normal assembler.
    let penalty_components: Vec<(usize, Array2<f64>)> = deriv
        .s_psi_components
        .as_ref()
        .expect("dense penalty psi components from the spatial bridge")
        .iter()
        .map(|(idx, component)| (*idx, component.clone()))
        .collect();
    assert!(!penalty_components.is_empty(), "{label}: at least one penalty ψ block");

    // The forward objects at ψ ± h, through the κ-optimizer's own realizer.
    let realize = |cache: &mut SingleBlockExactJointDesignCache<'_>,
                   psi: f64|
     -> (Array2<f64>, Vec<Array2<f64>>) {
        let mut probe = theta.clone();
        probe[psi_slot] = psi;
        cache.ensure_theta(&probe).expect("ensure_theta at ψ ± h");
        let design = cache.design();
        let x = design.design.to_dense();
        let penalties = penalty_components
            .iter()
            .map(|(idx, _)| design.penalties[*idx].to_penalty_matrix(p_total).to_dense())
            .collect();
        (x, penalties)
    };
    // One Ridders ladder (`gam_linalg_test_support::numeric_derivative`, the
    // default 12 rungs from h = 1e-2 at ratio 2): each rung realizes the design
    // and every penalty once at ψ ± h, and each entry is Neville-extrapolated
    // along that ladder together with an estimate of its own error. Two fixed
    // steps were not an oracle for this family: the order-0, power-9, 3-D mass
    // Gram's ψ-profile has f‴ ≈ −1e7 (its fingerprint's third differences are
    // constant at −1.93e-8 across 33 steps of 1.25e-5), so at h ∈ {2e-3, 1e-3}
    // its O(h²) and O(h⁴) terms were not small, and the Richardson gap still
    // fell from 8.3e-3 to 2.1e-7 as h went 2e-3 → 6.25e-5 (gam#2959 M6a).
    let config = RiddersConfig::default();
    let mut ladder: Vec<(Array2<f64>, Vec<Array2<f64>>)> = Vec::with_capacity(config.rungs);
    let mut h = config.initial_step;
    for _ in 0..config.rungs {
        let (x_plus, s_plus) = realize(&mut cache, h);
        let (x_minus, s_minus) = realize(&mut cache, -h);
        let s_fd: Vec<Array2<f64>> = s_plus
            .iter()
            .zip(s_minus.iter())
            .map(|(plus, minus)| (plus - minus) / (2.0 * h))
            .collect();
        ladder.push(((&x_plus - &x_minus) / (2.0 * h), s_fd));
        h /= config.shrink;
    }
    // Entry-wise extrapolation of one matrix along the ladder: its value and the
    // ladder's own error estimate, both as matrices.
    let extrapolate = |rung_matrix: &dyn Fn(usize) -> Array2<f64>| -> (Array2<f64>, Array2<f64>) {
        let rungs: Vec<Array2<f64>> = (0..config.rungs).map(rung_matrix).collect();
        let mut value = Array2::<f64>::zeros(rungs[0].raw_dim());
        let mut uncertainty = Array2::<f64>::zeros(rungs[0].raw_dim());
        for i in 0..value.nrows() {
            for j in 0..value.ncols() {
                let mut rung = 0usize;
                let fd = ridders_from_stencil(
                    |_| {
                        let entry = rungs[rung][(i, j)];
                        rung += 1;
                        entry
                    },
                    config,
                    StencilErrorPowers::Even,
                );
                value[(i, j)] = fd.value;
                uncertainty[(i, j)] = fd.uncertainty;
            }
        }
        (value, uncertainty)
    };
    let (x_fd, x_uncertainty) = extrapolate(&|rung| ladder[rung].0.clone());
    let design_rel_gap = frobenius(&(&x_psi_an - &x_fd)) / frobenius(&x_fd).max(1e-300);
    let design_rel_uncertainty = frobenius(&x_uncertainty) / frobenius(&x_fd).max(1e-300);
    let design_norm_ratio = frobenius(&x_psi_an) / frobenius(&x_fd).max(1e-300);
    eprintln!(
        "[{label} COMPONENT] design |an|={:.6e} |fd|={:.6e} rel_gap={design_rel_gap:.3e} \
         rel_uncertainty={design_rel_uncertainty:.3e}",
        frobenius(&x_psi_an),
        frobenius(&x_fd)
    );
    let mut penalty_rel_gaps = Vec::with_capacity(penalty_components.len());
    let mut penalty_rel_uncertainties = Vec::with_capacity(penalty_components.len());
    let mut penalty_norm_ratios = Vec::with_capacity(penalty_components.len());
    for (k, (idx, analytic)) in penalty_components.iter().enumerate() {
        let (s_fd, s_uncertainty) = extrapolate(&|rung| ladder[rung].1[k].clone());
        let gap = frobenius(&(analytic - &s_fd)) / frobenius(&s_fd).max(1e-300);
        let uncertainty = frobenius(&s_uncertainty) / frobenius(&s_fd).max(1e-300);
        eprintln!(
            "[{label} COMPONENT] penalty[{idx}] |an|={:.6e} |fd|={:.6e} rel_gap={gap:.3e} \
             rel_uncertainty={uncertainty:.3e}",
            frobenius(analytic),
            frobenius(&s_fd)
        );
        penalty_rel_gaps.push(gap);
        penalty_rel_uncertainties.push(uncertainty);
        penalty_norm_ratios.push(frobenius(analytic) / frobenius(&s_fd).max(1e-300));
    }
    // Restore the seed so the cache is left where it was found.
    cache.ensure_theta(&theta).expect("ensure_theta back at the seed");
    DuchonPsiComponentReport {
        design_rel_gap,
        design_rel_uncertainty,
        design_norm_ratio,
        penalty_rel_gaps,
        penalty_rel_uncertainties,
        penalty_norm_ratios,
    }
}

fn assert_duchon_psi_components_at_axis(label: &str, n: usize, axis: usize) {
    let report = duchon_psi_component_report(label, n, axis);
    eprintln!(
        "[{label} COMPONENT SUMMARY] design rel_gap={:.3e} norm_ratio={:.3e} penalties rel_gaps={:?} norm_ratios={:?}",
        report.design_rel_gap,
        report.design_norm_ratio,
        report.penalty_rel_gaps,
        report.penalty_norm_ratios
    );
    // 1e-4 leaves room for the evaluator's own rounding at the tiny-magnitude
    // high-dimensional kernels without admitting a defect. The ladder's own error
    // counts against it: |an − true| ≤ |an − fd| + |fd − true|, so a pass means the
    // analytic derivative is within the tolerance of the true one.
    let tol = 1e-4;
    assert!(
        report.design_rel_gap + report.design_rel_uncertainty < tol,
        "{label}: analytic ∂X/∂ψ differs from the rebuilt design by {:.3e} ± {:.3e} (norm ratio {:.3e})",
        report.design_rel_gap,
        report.design_rel_uncertainty,
        report.design_norm_ratio
    );
    for (k, gap) in report.penalty_rel_gaps.iter().enumerate() {
        assert!(
            *gap + report.penalty_rel_uncertainties[k] < tol,
            "{label}: analytic ∂S_{k}/∂ψ differs from the rebuilt penalty by {gap:.3e} ± {:.3e} (norm ratio {:.3e})",
            report.penalty_rel_uncertainties[k],
            report.penalty_norm_ratios[k]
        );
    }
}

fn assert_duchon_psi_components(label: &str, n: usize) {
    assert_duchon_psi_components_at_axis(label, n, 0);
}

#[test]
fn duchon_aniso_psi_components_match_rebuilt_design_and_penalties_2735() {
    for axis in 0..2 {
        assert_duchon_psi_components_at_axis("duchon_gaussian_aniso_2d", 80, axis);
    }
}

/// gam#979 — the `Linear` control at 3-D. Power 2, not 9: with `2p ≥ d` the
/// hybrid kernel takes the partial-fraction expansion (the stable integral
/// needs `2p < d`), and at power 9 that expansion cancels catastrophically —
/// its forward penalties are not smooth in ψ (the central difference of the
/// mass Gram changed 3.6× between `h = 1e-3` and `2e-3`), so no oracle exists
/// there. At power 2 the expansion is well-conditioned.
#[test]
fn duchon_hybrid_psi_components_match_fd_linear_power2_3d() {
    assert_duchon_psi_components("duchon_gaussian_linear_power2_3d", 240);
}

/// gam#979 — the shipped null-space order at 3-D, power 9.
#[test]
fn duchon_hybrid_psi_components_match_fd_order0_power9_3d() {
    assert_duchon_psi_components("duchon_gaussian_order0_power9_3d", 240);
}

/// gam#979 — the `Linear` control at the benchmark shape.
#[test]
fn duchon_hybrid_psi_components_match_fd_linear_power9_16d() {
    assert_duchon_psi_components("duchon_gaussian_linear_power9_16d_centers24", 1700);
}

/// gam#979 — the benchmark shape itself: sixteen axes, 24 centers, power 9,
/// constant-only null space, radial-profile row counts.
#[test]
fn duchon_hybrid_psi_components_match_fd_order0_power9_16d() {
    assert_duchon_psi_components("duchon_gaussian_order0_power9_16d_centers24", 1700);
}

/// gam#2959 D2: where the criterion prices `½log|H|` from the Hessian's root, its
/// analytic ρ-gradient agrees with central differences of its own value.
///
/// The fixture is `single_block_no_spatial_fast_path_returns_fully_frozen_spec`'s
/// (p = 13, an aliased constant), at ρ₁ = 17.2 on the line through its stall
/// checkpoint: the root prices every mode there, with penalty 1 railed at
/// λ ≈ 2.95e7 beside a mode at σ ≈ 6.1e-8. The penalty trace formed from the
/// operator's eigenvectors put the analytic ∂V/∂ρ₁ at +2.595e-3 against
/// differences of −1.352e-5 (lane probe job 1275539, the M4 hunk without D2); read
/// off the root's left singular vectors it is −1.351328e-5. Past the rounding-band
/// crossing (ρ₁ ≥ 17.23) the inner mode's softest curvature is inside its band and
/// the evaluation refuses the trial (gam#2765), so that side has no value to
/// difference.
///
/// The bar is four times the differences' own disagreement between h and 2h, the
/// same bar as the #2895 production route gate below.
#[test]
fn a_root_priced_rho_gradient_matches_its_value_2959() {
    let n = 48usize;
    let mut data = Array2::<f64>::zeros((n, 2));
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let t = i as f64 / (n as f64 - 1.0);
        data[[i, 0]] = t;
        data[[i, 1]] = (i % 4) as f64;
        y[i] = 0.5 + 1.5 * t + 0.1 * ((i as f64 * 0.754_877_666_246_692_7).fract() - 0.5);
    }
    let spec = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![RandomEffectTermSpec {
            name: "grp".to_string(),
            feature_col: 1,
            frozen_levels: None,
            lenient_unseen: true,
        }],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "ps".to_string(),
            basis: SmoothBasisSpec::BSpline1D {
                feature_col: 0,
                spec: gam_terms::basis::BSplineBasisSpec {
                    degree: 3,
                    penalty_order: 2,
                    knotspec: gam_terms::basis::BSplineKnotSpec::Generate {
                        data_range: (0.0, 1.0),
                        num_internal_knots: 4,
                    },
                    double_penalty: true,
                    identifiability: gam_terms::basis::BSplineIdentifiability::None,
                    boundary: OneDimensionalBoundary::Open,
                    boundary_conditions: gam_terms::basis::BSplineBoundaryConditions::default(),
                },
            },
            shape: ShapeConstraint::None.into(),
            joint_null_rotation: None,
        }],
        level: Default::default(),
    };
    let weights = Array1::<f64>::ones(n);
    let offset = Array1::<f64>::zeros(n);
    let family = LikelihoodSpec::gaussian_identity();
    let fit_opts = FitOptions {
        max_iter: 40,
        ..FitOptions::default()
    };
    let design = build_term_collection_design(data.view(), &spec)
        .unwrap_or_else(|e| panic!("design failed: {e:?}"));
    let frozen = freeze_term_collection_from_design(&spec, &design)
        .unwrap_or_else(|e| panic!("freeze failed: {e:?}"));
    let frozen_design = build_term_collection_design(data.view(), &frozen)
        .unwrap_or_else(|e| panic!("frozen design failed: {e:?}"));
    let rho_dim = frozen_design.penalties.len();
    let external_opts = external_opts_for_design(&family, &frozen_design, &fit_opts);
    let mut evaluator = gam_solve::estimate::ExternalJointHyperEvaluator::new(
        y.view(),
        weights.view(),
        &frozen_design.design,
        offset.view(),
        &frozen_design.penalties,
        &external_opts,
        "gam#2959 root-priced gradient",
    )
    .unwrap_or_else(|e| panic!("evaluator failed: {e:?}"));
    let checkpoint = [-12.477798750586413, 17.258195793239388, -16.32224909783324];
    assert_eq!(rho_dim, checkpoint.len(), "the stall checkpoint names every smoothing parameter");
    let mut evaluate = |value: f64| {
        let mut theta = Array1::from_vec(checkpoint.to_vec());
        theta[1] = value;
        evaluator
            .evaluate_with_order(
                &frozen_design.design,
                &frozen_design.penalties,
                &frozen_design.nullspace_dims,
                frozen_design.linear_constraints.clone(),
                &theta,
                rho_dim,
                Vec::new(),
                None,
                "gam#2959 root-priced gradient",
                gam_solve::rho_optimizer::OuterEvalOrder::ValueAndGradient,
                None,
            )
            .unwrap_or_else(|e| panic!("evaluation at rho1={value} failed: {e:?}"))
    };
    let center = 17.2_f64;
    let gradient = evaluate(center).1;
    let at_h = (evaluate(center + 1.0e-3).0 - evaluate(center - 1.0e-3).0) / 2.0e-3;
    let at_2h = (evaluate(center + 2.0e-3).0 - evaluate(center - 2.0e-3).0) / 4.0e-3;
    let bar = 4.0 * (at_h - at_2h).abs();
    assert!(
        (gradient[1] - at_h).abs() <= bar,
        "rho1={center}: analytic {:.12e} against central differences {at_h:.12e} (h) and \
         {at_2h:.12e} (2h), bar {bar:.3e}",
        gradient[1]
    );
}

/// gam#2895 acceptance: on the PRODUCTION spatial κ route at the Matérn monotone
/// fixture's θ0, the analytic ∂V/∂ψ agrees with central differences of the route's
/// own value, and its negation does not.
///
/// θ0 and the route are production's rather than a re-assembly:
/// `spatial_kappa_incumbent`, `exact_joint_spatial_seed`,
/// `exact_joint_spatial_inputs` and `prepare_exact_joint_spatial_route` are the
/// calls `fit_term_collectionwith_spatial_length_scale_optimization` makes. So the
/// gradient is `eval_full` and the differences are `eval_cost` of one context.
/// Before b8e85910a re-derived the Matérn triplet in the collection chart, the
/// design's tension block was amplified truncation, and at this θ0 the analytic
/// slope was −14.08 against differences of +3.24 (MSI job 399027).
///
/// The reference is a Richardson extrapolation of central differences at h and
/// 2h. The bar is four times its disagreement with the extrapolation at 2h and 4h,
/// the difference's own measured error, plus 1e-9 of the slope for a
/// coincidentally small disagreement. The negated control is only decisive when
/// the differences resolve the slope, so that is asserted first.
#[test]
fn production_kappa_route_psi_gradient_matches_its_value_2895() {
    let n = 60usize;
    let mut data = Array2::<f64>::zeros((n, 2));
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let x0 = i as f64 / (n as f64 - 1.0);
        let x1 = (i as f64 * 0.17).sin();
        data[[i, 0]] = x0;
        data[[i, 1]] = x1;
        y[i] = (3.0 * x0).cos() + 0.35 * x1;
    }
    assert_production_kappa_route_psi_gradient_matches_its_value(
        "#2895",
        &data,
        &y,
        &LikelihoodSpec::gaussian_identity(),
    );
}

/// gam#2817: the same gate under an estimated Gamma shape.
///
/// The frozen shape is part of the criterion's definition (#2363), and the
/// analytic ψ-gradient holds it fixed. While `reset_surface` zeroed the freeze,
/// every evaluation on a new design re-anchored the shape at ρ = 0 on that
/// design, so differences of the value carried ∂V/∂ν · dν/dψ, a channel the
/// analytic slope does not have. On the gamma-log `matern(x, z)` CLI fit (MSI job
/// 630400) the re-anchored shape alternated between 4.4642 and 4.2889 on adjacent
/// κ trials at ψ ≈ −0.5953, and the κ search spent 1133 evaluations with 23 failed
/// line searches.
#[test]
fn production_kappa_route_psi_gradient_matches_its_value_under_an_estimated_gamma_shape_2817() {
    let n = 120usize;
    let mut data = Array2::<f64>::zeros((n, 2));
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let x0 = i as f64 / (n as f64 - 1.0);
        let x1 = (i as f64 * 0.17).sin();
        data[[i, 0]] = x0;
        data[[i, 1]] = x1;
        // A positive response around a smooth log mean, with a deterministic
        // multiplicative spread so the estimated shape is finite.
        let spread = (0.45 * (2.3 * i as f64).sin()).exp();
        y[i] = (0.8 * (3.0 * x0).sin() + 0.5 * x1).exp() * spread;
    }
    assert_production_kappa_route_psi_gradient_matches_its_value(
        "#2817",
        &data,
        &y,
        &LikelihoodSpec::gamma_log(),
    );
}

/// Production's spatial κ route at the monotone Matérn fixture's θ0: the analytic
/// ∂V/∂ψ against a Richardson extrapolation of central differences of the route's
/// own value, and the negated slope as a control.
fn assert_production_kappa_route_psi_gradient_matches_its_value(
    label: &str,
    data: &Array2<f64>,
    y: &Array1<f64>,
    family: &LikelihoodSpec,
) {
    let n = y.len();
    let weights = Array1::<f64>::ones(n);
    let offset = Array1::<f64>::zeros(n);
    // The spec, fit options and κ options of
    // `spatial_length_scale_optimization_monotone_improves_or_keeps_score_for_matern`.
    let spec = TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "matern".to_string(),
            basis: SmoothBasisSpec::Matern {
                feature_cols: vec![0, 1],
                spec: MaternBasisSpec {
                    periodic: None,
                    center_strategy: CenterStrategy::FarthestPoint { num_centers: 12 },
                    length_scale: gam_terms::basis::MaternLengthScale::auto_resolved(12.0),
                    nu: MaternNu::FiveHalves,
                    include_intercept: false,
                    double_penalty: true,
                    identifiability: MaternIdentifiability::CenterSumToZero,
                    aniso_log_scales: None,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
            joint_null_rotation: None,
        }],
        level: Default::default(),
    };
    let fit_opts = FitOptions {
        max_iter: 40,
        ..FitOptions::default()
    };
    let kappa_options = SpatialLengthScaleOptimizationOptions {
        max_outer_iter: 16,
        rel_tol: 1e-5,
        ..SpatialLengthScaleOptimizationOptions::default()
    };
    let SpatialKappaIncumbent::Joint {
        resolvedspec,
        best,
        spatial_terms,
        ..
    } = spatial_kappa_incumbent(
        data.view(),
        y.view(),
        weights.view(),
        offset.view(),
        &spec,
        family,
        &fit_opts,
        &kappa_options,
        None,
    )
    .unwrap_or_else(|e| panic!("{label}: incumbent failed: {e:?}"))
    else {
        panic!("{label}: the monotone Matérn fixture enrolls a spatial coordinate");
    };
    let seed = exact_joint_spatial_seed(
        data.view(),
        &resolvedspec,
        &best,
        &spatial_terms,
    )
    .unwrap_or_else(|e| panic!("seed failed: {e:?}"));
    assert_eq!(
        seed.theta0.len(),
        seed.rho_dim + 1,
        "the fixture has exactly one isotropic psi coordinate"
    );
    let inputs = exact_joint_spatial_inputs(
        seed.kind.label(),
        y.view(),
        weights.view(),
        offset.view(),
        &best.design,
        family,
        &fit_opts,
    )
    .unwrap_or_else(|e| panic!("{label}: route inputs failed: {e:?}"));
    let mut route = prepare_exact_joint_spatial_route(
        seed.kind,
        data.view(),
        inputs.response(y.view()),
        weights.view(),
        inputs.offset.view(),
        &inputs.external_opts,
        &resolvedspec,
        &best.design,
        family,
        &fit_opts,
        &spatial_terms,
        &seed.dims_per_term,
        &seed.theta0,
        &seed.lower,
        &seed.upper,
        seed.rho_dim,
    )
    .unwrap_or_else(|e| panic!("route preparation failed: {e:?}"));
    let psi = seed.rho_dim;
    let (_, gradient, _) = route
        .ctx
        .eval_full(
            &seed.theta0,
            gam_solve::rho_optimizer::OuterEvalOrder::ValueAndGradient,
            route.analytic_outer_hessian_available,
        )
        .unwrap_or_else(|e| panic!("analytic evaluation failed: {e:?}"));
    let analytic = gradient[psi];
    let mut cost_at = |shift: f64| -> f64 {
        let mut theta = seed.theta0.clone();
        theta[psi] += shift;
        route
            .ctx
            .eval_cost(&theta)
            .unwrap_or_else(|e| panic!("value at psi shift {shift:e} failed: {e:?}"))
    };
    let h = 1e-3_f64;
    let central = [h, 2.0 * h, 4.0 * h].map(|step| (cost_at(step) - cost_at(-step)) / (2.0 * step));
    let reference = (4.0 * central[0] - central[1]) / 3.0;
    let coarse = (4.0 * central[1] - central[2]) / 3.0;
    let bar = 4.0 * (reference - coarse).abs() + 1.0e-9 * analytic.abs().max(reference.abs());
    eprintln!(
        "[{label} gate] theta0={:?} analytic={analytic:+.10e} central={central:?} \
         reference={reference:+.10e} coarse={coarse:+.10e} bar={bar:.3e}",
        seed.theta0.to_vec()
    );
    assert!(
        reference.abs() > bar,
        "{label}: the differences do not resolve the slope (|reference|={:.3e} <= bar={bar:.3e}), \
         so neither the gate nor its negated control decides anything",
        reference.abs()
    );
    assert!(
        (analytic - reference).abs() <= bar,
        "{label}: production's analytic dV/dpsi {analytic:+.10e} disagrees with differences of \
         its own value {reference:+.10e} (gap {:.3e} > measured difference bar {bar:.3e})",
        (analytic - reference).abs()
    );
    assert!(
        (-analytic - reference).abs() > bar,
        "{label}: the negated slope {:+.10e} also passes the bar {bar:.3e}, so the gate cannot \
         tell a sign error",
        -analytic
    );
}

/// #2444: the executable form of the #2425 rail measurement.
///
/// The analytic outer gradient must match a central finite difference **at the
/// rails**, on both faces of the box. The #2425 measurement computed exactly this
/// and printed `pass=false` into a run the harness recorded as `ok`, so the
/// violation was visible and unenforced —
/// the same shape as every other false green in #2422. A measurement nobody is
/// obliged to read does not constrain anything.
///
/// Currently RED for Duchon and green for Matérn, which is the point: the
/// separation is 64x through the same optimizer at the lower face, and
/// `fd - analytic` is positive in every violation across both faces and both
/// links. Matern is the control — its worst also rose ~20x when the lower probes
/// were added and it still passes, so the lower face is harder for both families
/// and only Duchon exceeds.
#[test]
fn iso_kappa_rail_gradient_matches_fd_at_both_faces_2444() {
    let mut summary: Vec<String> = Vec::new();
    let mut failing: Vec<String> = Vec::new();
    for (label, n, family) in [
        ("duchon_gaussian", 80usize, LikelihoodSpec::gaussian_identity()),
        ("matern_gaussian", 80, LikelihoodSpec::gaussian_identity()),
        (
            "duchon_logit",
            80,
            LikelihoodSpec::try_new(
                gam_problem::ResponseFamily::Binomial,
                gam_problem::InverseLink::Standard(gam_problem::StandardLink::Logit),
            )
            .expect("binomial logit is a legal likelihood cell"),
        ),
    ] {
        let IsoKappaFdReport { pass, worst_psi_rel: worst, violations, .. } =
            iso_kappa_fd_variant_driver(label, n, family, false, false, &[11.5, -11.5]);
        summary.push(format!(
            "{label}: pass={pass} worst_psi_rel={worst:.3e} violations={}",
            violations.len()
        ));
        for violation in &violations {
            failing.push(format!("{label}: {violation}"));
        }
    }
    assert!(
        failing.is_empty(),
        "analytic outer gradient must match FD at both rails; {} violation(s)\n  {}\n  {}",
        failing.len(),
        summary.join("\n  "),
        failing.join("\n  ")
    );
}

/// #2461 — the analytic iso-κ outer gradient is CERTIFIED six e-folds past the
/// box, on every fixture, in both blocks.
///
/// This region was unreachable before. `JOINT_RHO_BOUND = 12` is the widest ρ
/// any gate had ever probed (`..._at_both_faces_2444`, at ±11.5), and the #2425
/// ladder that walks out to 30 was reporting-only precisely because the
/// fixed-step oracle behind it manufactured verdicts out there: on the run that
/// opened #2461 it reported 31 violations on `duchon_gaussian` alone, of which
/// the headline one — a 0.54% ψ gap stable over twelve e-folds — was its own
/// `(h/s)²/6` truncation.
///
/// With a self-certifying oracle the same ladder is unambiguous. Measured at
/// this commit across all four fixtures and BOTH ρ and ψ components, every
/// probe at `ρ ≤ 18` returns `Agree`; the first non-`Agree` row anywhere is
/// `duchon_gaussian rho1@21 rho j=1`, and it is `Unresolved` (λ = e²¹ ≈ 1.3e9,
/// where the criterion's own evaluation noise, not its gradient, is the limit).
/// So `{15, 18}` is exactly the region the fix makes gateable, and this pins
/// it.
///
/// `unresolved` is asserted empty too. A gate that checks only `violations`
/// cannot distinguish "every component agreed" from "no component could be
/// measured" — an oracle that resolves nothing produces no violations at all.
#[test]
fn iso_kappa_gradient_is_certified_six_e_folds_past_the_box_2461() {
    // Six and nine e-folds outside `JOINT_RHO_BOUND = 12`. Not further: at 21
    // the criterion's evaluation noise starts to swallow ρ components that have
    // decayed to their λ=∞ face, and the honest verdict there is `Unresolved`,
    // which is not a property worth pinning as a pass.
    const CERTIFIABLE: [f64; 2] = [15.0, 18.0];
    let mut failures: Vec<String> = Vec::new();
    let mut summary: Vec<String> = Vec::new();
    for (label, n, family) in [
        ("matern_gaussian", 80usize, LikelihoodSpec::gaussian_identity()),
        ("duchon_gaussian", 80, LikelihoodSpec::gaussian_identity()),
        ("matern_gaussian_2d", 120, LikelihoodSpec::gaussian_identity()),
        ("matern_gaussian_2d_dp", 120, LikelihoodSpec::gaussian_identity()),
    ] {
        let report = iso_kappa_fd_variant_driver(label, n, family, false, false, &CERTIFIABLE);
        summary.push(format!(
            "{label}: worst_psi_rel={:.3e} violations={} unresolved={}",
            report.worst_psi_rel,
            report.violations.len(),
            report.unresolved.len()
        ));
        for violation in &report.violations {
            failures.push(format!("{label} DISAGREE {violation}"));
        }
        for row in &report.unresolved {
            failures.push(format!("{label} UNRESOLVED {row}"));
        }
    }
    assert!(
        failures.is_empty(),
        "every iso-κ gradient component must be CERTIFIED out to ρ=18; \
         {} row(s) were not\n  {}\n  {}",
        failures.len(),
        summary.join("\n  "),
        failures.join("\n  ")
    );
}

/// #2450 — the λ=∞ face EXISTS: at large ρ the outer gradient has decayed to
/// the criterion's own residual, seven orders below what a ρ-prior would leave.
///
/// This gate was landed inverted, as `outer_gradient_at_large_rho_is_exactly_
/// the_rho_prior_2450`, to make the #2450 derivation executable while the
/// defect was live: with `RhoPrior::default() = Normal { mean: 0, sd: 3 }` the
/// shipped criterion was `REML + Σρ²/18`, so once the REML part's own λ→∞ face
/// was reached the ENTIRE surviving gradient was the prior's `ρ/sd² = ρ/9`
/// (measured 2.3333 / 2.6667 / 3.0000 / 3.3333 at ρ = 21/24/27/30, FD agreeing
/// to 1e-10). Its doc said what to do if it ever failed: *"the default ρ-prior
/// or its scale changed, or the criterion stopped including it"*. The criterion
/// stopped including it — `RhoPrior::default()` is now `Flat` — so the gate is
/// turned around to pin the property that replaced it, rather than deleted.
///
/// Why this direction is the one worth pinning. Every rail path in
/// `rho_optimizer::run` decides by asking whether `ĉ = −e^ρ·∂V/∂ρ` is CONSTANT
/// over a probe run (`try_certify_asymptote_rail` #2348 Inc 1,
/// `detect_wrong_rail_pullback` #2392). That law is a
/// statement about a REML/LAML criterion, whose λ=∞ face gives
/// `∂V/∂ρ = O(e^{−ρ})`. A ρ-prior whose gradient survives into the tail makes
/// `ĉ` divergent and no coordinate can ever be certified at an asymptote — one
/// `Default` disabled the face certificate AND the pullback that repairs a
/// coordinate stuck on the wrong bound.
///
/// Measured under the fixed default (same fixture, same ladder, A10):
///
/// ```text
///   rhoALL@21  rho j=0/1/2  1.9959e-7  1.4371e-7  1.3320e-7   psi 2.9394e-7
///   rhoALL@24               1.3624e-7  1.3346e-7  1.3293e-7   psi 1.4634e-8
///   rhoALL@27               1.3330e-7  1.3316e-7  1.3314e-7   psi 7.2857e-10
///   rhoALL@30               1.3324e-7  1.3324e-7  1.3324e-7   psi 3.6220e-11
/// ```
///
/// Re-measured at 66539c4b5 (job 578200), after the #2818 restoration:
///
/// ```text
///   rhoALL@21  rho j=0/1/2  3.4849e-7  1.9127e-6  2.1448e-7   psi -1.0305e-5
///   rhoALL@24               1.4365e-7  2.2153e-7  1.3698e-7   psi -5.1308e-7
///   rhoALL@27               1.3367e-7  1.3755e-7  1.3334e-7   psi -2.5545e-8
///   rhoALL@30               1.3327e-7  1.3346e-7  1.3325e-7   psi -1.2718e-9
/// ```
///
/// The law held and the constants did not. The ρ residual's tail constant is
/// 2.3479e3 at ρ=21 against 87.5, and `c_psi = g_psi*e^rho` is −1.3591e4 at
/// every rung against +388. Nothing here isolates what moved them. The
/// assertions are therefore stated as tail laws, so a constant can neither make
/// them pass nor fail.
///
/// analytic against central FD to 6.5e-9 relative at ρ=30, so this is the
/// criterion itself and not a gradient artifact. Two things are worth reading
/// off it rather than leaving implicit:
///
/// * the ρ-gradient is **seven orders** below the `ρ/9` the prior used to
///   leave, which is what the assertion below is stated against — a relative
///   statement, so it cannot be satisfied by the fixture merely getting smaller;
/// * it settles on a FLOOR (1.3324e-7 identically at 24, 27 and 30) rather than
///   continuing to decay like `e^{−ρ}`. That floor is not the smoothing prior —
///   it is the same order on every coordinate and independent of ρ — and the
///   remaining suspect is the soft ρ-guard atom the objective adds alongside
///   the configured prior (`reml::objective`'s `soft_rho_guard_prior_atom`).
///   Naming it here because a future reader will otherwise re-derive it: the
///   floor is 1.1e-9 relative to `|V| ≈ 125`, far below any rail tolerance, but
///   it is not zero and it is not the thing this gate is about.
#[test]
fn outer_gradient_at_large_rho_has_a_lambda_infinity_face_2450() {
    /// The standard deviation the shipped default USED to carry. Kept as a
    /// literal, deliberately: the assertion is "at least four orders below what
    /// `Normal { 0, 3 }` would have contributed here", and that reference has
    /// to stay fixed even if some other prior is configured elsewhere.
    const RETIRED_PRIOR_SD: f64 = 3.0;
    /// How far below the retired prior's contribution the gradient must sit.
    /// The measurement is 5e-8 of it, so this is three orders of headroom — it
    /// discriminates "no prior in the criterion" from "a prior with a wider sd",
    /// which a purely absolute bound could not.
    const MAX_FRACTION_OF_RETIRED_PRIOR: f64 = 1.0e-4;
    /// ρ ≥ 21 is where the ladder measured the REML part's own ρ-derivative
    /// below 1e-10, so anything left is not the REML tail.
    const SATURATED: [f64; 4] = [21.0, 24.0, 27.0, 30.0];

    for (label, family) in [("matern_gaussian", LikelihoodSpec::gaussian_identity())] {
        let IsoKappaFdReport { analytic_by_probe: grads, .. } =
            iso_kappa_fd_variant_driver(label, 80, family, false, false, &SATURATED);
        let mut checked = 0usize;
        let mut worst_fraction = 0.0f64;
        // `(rho, max|g_rho|, c = max|g_rho|*e^rho)` per probe: the ρ tail, judged
        // after the loop.
        let mut face_tail: Vec<(f64, f64, f64)> = Vec::new();
        // `(rho, g_psi, c_psi = g_psi*e^rho)` per probe: the ψ tail, judged after the loop.
        let mut psi_tail: Vec<(f64, f64, f64)> = Vec::new();
        // The aggregate `worst_fraction` printed at the end is a max over probes
        // AND components, so the per-probe tail constant is printed too: it is the
        // number the face claim needs.
        for value in SATURATED {
            let probe = format!("rhoALL@{value}");
            let grad = &grads
                .iter()
                .find(|(name, _)| *name == probe)
                .unwrap_or_else(|| panic!("{label}: probe {probe} missing"))
                .1;
            let retired = value / (RETIRED_PRIOR_SD * RETIRED_PRIOR_SD);
            let mut rho_max = 0.0f64;
            for (j, &observed) in grad.iter().enumerate() {
                if j + 1 < grad.len() {
                    rho_max = rho_max.max(observed.abs());
                }
            }
            eprintln!(
                "[#2450-face] {probe}: max|g_rho|={rho_max:.6e}  c=max|g_rho|*e^rho={:.4e}",
                rho_max * value.exp()
            );
            face_tail.push((value, rho_max, rho_max * value.exp()));
            for (j, &observed) in grad.iter().enumerate() {
                if j + 1 == grad.len() {
                    // ψ carries no barrier, so on the λ=∞ face its whole value is the
                    // REML tail `c_psi*e^-rho`; its constant is judged after the loop.
                    psi_tail.push((value, observed, observed * value.exp()));
                    continue;
                }
                let fraction = observed.abs() / retired;
                worst_fraction = worst_fraction.max(fraction);
                assert!(
                    fraction <= MAX_FRACTION_OF_RETIRED_PRIOR,
                    "{label} {probe} rho j={j}: the criterion must have a \
                     lambda=infinity face, i.e. its rho-gradient at a saturated \
                     rho must be far below the {retired:.10e} (= rho/sd^2) that a \
                     Normal(0, sd={RETIRED_PRIOR_SD}) rho-prior would leave. Got \
                     {observed:.10e}, a fraction {fraction:.3e} of it. A prior in \
                     the deterministic criterion makes c-hat = -e^rho dV/drho \
                     divergent and NO rail can ever be certified. See #2450."
                );
                checked += 1;
            }
        }
        assert!(checked >= SATURATED.len(), "{label}: nothing was checked");
        eprintln!(
            "[#2450-gate] {label}: {checked} rho components, worst \
             {worst_fraction:.3e} of the retired Normal(0,3) contribution"
        );

        // ── ψ on the λ=∞ face: `g_psi = c_psi*e^-rho` with ONE constant ──
        //
        // The ψ gradient carries no barrier, so on the face it IS the REML tail. An
        // absolute bar on it encodes one fixture's tail constant: the #2545 ladder had
        // c_psi ≈ +388 (2.9394e-7 at ρ=21), while job 578200 at 66539c4b5 measured
        // −1.0305e-5 / −5.1308e-7 / −2.5545e-8 / −1.2718e-9 at ρ = 21/24/27/30, i.e.
        // c_psi = −1.3591e4 at every rung, with FD agreeing at 21, 27 and 30. The law is
        // what this gate is about, so it is asserted in the form the ρ tail uses below:
        // one sign, and one constant within 1%. A ψ term that survives saturation makes
        // c_psi grow like e^rho, a factor e^9 across the ladder.
        assert_eq!(
            psi_tail.len(),
            SATURATED.len(),
            "{label}: the psi decomposition must cover every saturated probe"
        );
        let psi_rows = psi_tail
            .iter()
            .map(|(rho, g, c)| format!("rho={rho} g_psi={g:+.6e} c_psi={c:+.5e}"))
            .collect::<Vec<_>>()
            .join("; ");
        let psi_c_max = psi_tail.iter().map(|(_, _, c)| c.abs()).fold(0.0f64, f64::max);
        let psi_c_min = psi_tail.iter().map(|(_, _, c)| c.abs()).fold(f64::MAX, f64::min);
        let psi_one_sign = psi_tail.iter().all(|(_, g, _)| g.is_finite() && *g < 0.0)
            || psi_tail.iter().all(|(_, g, _)| g.is_finite() && *g > 0.0);
        assert!(
            psi_one_sign && psi_c_max - psi_c_min <= 1.0e-2 * psi_c_max,
            "{label}: the psi gradient must follow the lambda=infinity tail law \
             g_psi = c_psi*e^-rho with ONE constant across the ladder. Got {psi_rows}"
        );
        eprintln!("[#2450-psi-face] {label}: {psi_rows}");

        // ── the saturated ρ-gradient IS the λ=∞ face ──
        //
        // 1. every max|g_ρ| is POSITIVE and finite;
        // 2. `c = max|g_ρ|·e^ρ` is CONSTANT across the ladder — the control that
        //    says this is the criterion's own tail and not the instrument's noise
        //    floor, and that refuses a divergent `ĉ` (the pre-#2450 failure this
        //    whole family is about). While the criterion carried the soft ρ-guard
        //    barrier the same constancy held only after subtracting its closed form
        //    `w·a·tanh(a·ρ)` (87.512 / 87.512 / 87.511 / 87.474 at ρ = 21/24/27/30,
        //    spread 4.3e-4 relative, so the 1% band is two orders of headroom). With
        //    the barrier deleted (#2902 row 8) it is a statement about the raw
        //    gradient.
        assert_eq!(
            face_tail.len(),
            SATURATED.len(),
            "{label}: the face decomposition must cover every saturated probe"
        );
        for (value, residual, _) in &face_tail {
            assert!(
                *residual > 0.0 && residual.is_finite(),
                "{label} rho={value}: the saturated rho-gradient must be a positive finite \
                 REML tail, got {residual:+.6e}"
            );
        }
        let c_min = face_tail.iter().map(|(_, _, c)| *c).fold(f64::MAX, f64::min);
        let c_max = face_tail.iter().map(|(_, _, c)| *c).fold(0.0f64, f64::max);
        assert!(
            c_max - c_min <= 1.0e-2 * c_max,
            "{label}: the pencil constant c = max|g_rho|*e^rho must be CONSTANT across the \
             probe ladder — that constancy is what makes the gradient the criterion's \
             lambda=infinity face tail rather than instrument noise. Got \
             [{c_min:.5e}, {c_max:.5e}], spread {:.3e} relative.",
            (c_max - c_min) / c_max
        );
        eprintln!("[#2450-accept] {label}: c in [{c_min:.5e}, {c_max:.5e}]");
    }
}

/// #2461, executable: the Duchon iso-κ ψ-gradient must be CERTIFIED at the
/// saturated rung the issue measured, by an oracle that can reject it.
///
/// Two assertions, and the second is the one that keeps the first honest.
///
///  1. `ridders_derivative` — which chooses its own step and reports its own
///     uncertainty — must RESOLVE the ψ component at `duchon_gaussian rho1@15`
///     and AGREE with the analytic gradient. The reported 0.54% is not a
///     property of the gradient, so no tolerance is being widened to admit it:
///     the realized agreement is ~1e-7 relative, four orders inside the band.
///
///  2. The same certified oracle must REJECT the analytic value moved just
///     outside the band, so agreement in (1) is a statement the oracle could
///     have refused. This replaced a control requiring a central difference at
///     the ladder's historical fixed `h = 3e-4` to be wrong here by more than
///     `rel_tol`: the fixture is no longer sharp in ψ. Measured on main on
///     2026-09-25, the ψ derivative is −42.3848 at every rung from 5 to 25,
///     and the fixed step agrees to 2e-7 (to 2e-5 even at `h = 3e-3`), also at
///     c32344c461 and its parent; no rung restores the sharpness the old
///     control needed. The fixed-step value is still printed beside the
///     certified one.
#[test]
fn iso_kappa_duchon_psi_gradient_is_certified_at_a_saturated_rho_2461() {
    use gam_linalg_test_support::fd_checker::{FdVerdict, RiddersConfig, ridders_derivative};

    const RUNG: f64 = 15.0;
    const REL_TOL: f64 = 5e-3;
    const ABS_FLOOR: f64 = 1e-3;
    // The step the driver used to hard-wire, measured beside the certified
    // derivative for the record.
    const RETIRED_FIXED_STEP: f64 = 3e-4;

    let fixture = build_iso_kappa_fixture(
        "duchon_gaussian",
        80,
        LikelihoodSpec::gaussian_identity(),
        false,
    );
    let rho_dim = fixture.rho_dim;
    let external_opts = fixture.external_opts();
    let mut cache = fixture.cache();
    let mut evaluator = fixture.evaluator(&external_opts);
    let data = fixture.data.view();

    let mut theta = Array1::<f64>::zeros(rho_dim + fixture.psi_dim);
    for j in 0..rho_dim {
        theta[j] = 0.2 - 0.1 * j as f64;
    }
    theta[1] = RUNG;
    let coord = rho_dim;

    let mut cost_at = |theta: &Array1<f64>,
                       cache: &mut SingleBlockExactJointDesignCache<'_>,
                       evaluator: &mut gam_solve::estimate::ExternalJointHyperEvaluator<'_>|
     -> f64 {
        cache
            .ensure_theta(theta)
            .unwrap_or_else(|e| panic!("{} failed: {:?}", "ensure_theta", e));
        let design = cache.design();
        evaluator
            .evaluate_cost_only(
                &design.design,
                &design.penalties,
                &design.nullspace_dims,
                design.linear_constraints.clone(),
                theta,
                rho_dim,
                None,
                "#2461 certified psi gate",
                None,
            )
            .unwrap_or_else(|e| panic!("{} failed: {:?}", "cost-only eval", e))
    };

    let analytic = {
        cache.ensure_theta(&theta).expect("ensure_theta");
        let hyper_dirs = try_build_spatial_log_kappa_hyper_dirs(
            data,
            cache.spec(),
            cache.design(),
            &cache.spatial_terms,
        )
        .unwrap_or_else(|e| panic!("{} failed: {:?}", "hyper dirs build", e))
        .expect("hyper dirs present");
        let (_, grad, _) = evaluate_joint_reml_outer_eval_at_theta(
            &mut evaluator,
            cache.design(),
            &theta,
            rho_dim,
            hyper_dirs,
            None,
            gam_solve::rho_optimizer::OuterEvalOrder::ValueAndGradient,
            None,
        )
        .unwrap_or_else(|e| panic!("{} failed: {:?}", "outer eval", e));
        grad[coord]
    };

    let probe_at = |t: f64,
                    cache: &mut SingleBlockExactJointDesignCache<'_>,
                    evaluator: &mut gam_solve::estimate::ExternalJointHyperEvaluator<'_>,
                    cost_at: &mut dyn FnMut(
        &Array1<f64>,
        &mut SingleBlockExactJointDesignCache<'_>,
        &mut gam_solve::estimate::ExternalJointHyperEvaluator<'_>,
    ) -> f64|
     -> f64 {
        let mut probe = theta.clone();
        probe[coord] += t;
        cost_at(&probe, cache, evaluator)
    };

    let measured = ridders_derivative(
        |t| probe_at(t, &mut cache, &mut evaluator, &mut cost_at),
        RiddersConfig::default(),
    );
    eprintln!(
        "[#2461-gate] rho1@{RUNG} psi: analytic={analytic:+.10e} certified={:+.10e} \
         unc={:.3e} step={:.1e} order={}",
        measured.value, measured.uncertainty, measured.step, measured.order
    );
    assert_eq!(
        measured.judge(analytic, REL_TOL, ABS_FLOOR),
        FdVerdict::Agree,
        "certified oracle must agree with the analytic psi gradient at rho1@{RUNG}: \
         analytic={analytic:+.6e} fd={:+.6e} unc={:.3e}\n  ladder: {}",
        measured.value,
        measured.uncertainty,
        measured.ladder_report()
    );

    let fixed = (probe_at(
        RETIRED_FIXED_STEP,
        &mut cache,
        &mut evaluator,
        &mut cost_at,
    ) - probe_at(
        -RETIRED_FIXED_STEP,
        &mut cache,
        &mut evaluator,
        &mut cost_at,
    )) / (2.0 * RETIRED_FIXED_STEP);
    let fixed_rel = (analytic - fixed).abs() / analytic.abs().max(fixed.abs()).max(ABS_FLOOR);
    eprintln!("[#2461-gate] fixed h={RETIRED_FIXED_STEP:.1e} fd={fixed:+.6e} rel={fixed_rel:.3e}");
    // Twice the band away: a gradient this wrong must not pass.
    let displaced = analytic * (1.0 + 2.0 * REL_TOL);
    assert_ne!(
        measured.judge(displaced, REL_TOL, ABS_FLOOR),
        FdVerdict::Agree,
        "the certified oracle accepted a gradient {:.1}% off, so its agreement in (1) \
         proves nothing: analytic={analytic:+.6e} displaced={displaced:+.6e} fd={:+.6e} \
         unc={:.3e}",
        200.0 * REL_TOL,
        measured.value,
        measured.uncertainty
    );
}

}
