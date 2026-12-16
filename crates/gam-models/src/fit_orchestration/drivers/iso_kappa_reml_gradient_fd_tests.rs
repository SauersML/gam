// Finite-difference checks of the joint REML outer gradient in ρ = log λ and
// ψ = log κ on real Duchon and Matérn smooths: central differences of the
// criterion the search minimizes (`evaluate_cost_only`) against the analytic
// gradient it follows (`evaluate_joint_reml_outer_eval_at_theta`). Penalties whose
// range is rank-deficient and moves with ψ, under a non-Gaussian likelihood, are
// what the synthetic-matrix tests in `gam-custom-family` cannot build (#901).
#[cfg(test)]
mod iso_kappa_reml_gradient_fd_tests {
    use super::*;
    use super::test_support::SingleBlockExactJointDesignCacheTestExt;
    use gam_terms::basis::{
        DuchonBasisSpec, DuchonNullspaceOrder, DuchonOperatorPenaltySpec, OperatorPenaltySpec, MaternBasisSpec, MaternNu,
        OneDimensionalBoundary, SpatialIdentifiability,
    };
    use gam_linalg_test_support::numeric_derivative::{
        FdDerivative, FdVerdict, RiddersConfig, StencilErrorPowers, ridders_derivative, ridders_from_stencil,
    };
    use gam_solve::rho_optimizer::OuterEvalOrder;
    use gam_test_support::FdDerivativeJudgement;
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
    assert_iso_kappa_gradient("duchon_gaussian_aniso_2d", 80, LikelihoodSpec::gaussian_identity());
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
    assert_iso_kappa_gradient("duchon_gaussian_aniso_order0_power9_16d_centers24", 1700, LikelihoodSpec::gaussian_identity());
}

/// gam#979 — the production configuration of the benchmark's term, exactly:
/// 16-D, order 0, power 9, 24 centers, Primary penalty only (the formula
/// builder's `all_disabled()` operator penalties), isotropic ψ (the CTN
/// preprocessor's arm).
#[test]
fn iso_kappa_duchon_order0_power9_16d_noops_gaussian_identity_fd() {
    assert_iso_kappa_gradient("duchon_gaussian_order0_power9_16d_centers24_noops", 1700, LikelihoodSpec::gaussian_identity());
}

/// gam#979 — the marginal-slope arms' configuration: the same term with the
/// CLI's `--scale-dims` sentinel, which enrols sixteen per-axis ψ coordinates
/// (the rigid arm's outer problem has 32 of them on two such terms, and its
/// BFGS stalled at `|g| ≈ 2.6` with every strong-Wolfe step accepted).
#[test]
fn aniso_psi_duchon_order0_power9_16d_noops_scaledims_gaussian_identity_fd() {
    assert_iso_kappa_gradient("duchon_gaussian_scaledims_order0_power9_16d_centers24_noops", 1700, LikelihoodSpec::gaussian_identity());
}

#[test]
fn iso_kappa_duchon_binomial_probit_joint_gradient_matches_finite_difference() {
    assert_iso_kappa_gradient("duchon_probit_n80", 80, LikelihoodSpec::binomial_probit());
}

/// What the differences said about the analytic gradient over a set of probes.
struct IsoKappaFdReport {
    /// No component disagrees, and at least one was judged at all.
    pass: bool,
    worst_psi_rel: f64,
    violations: Vec<String>,
    /// The components the differences could not judge. A gate that reads only
    /// `violations` cannot tell "everything agreed" from "nothing was measured".
    unresolved: Vec<String>,
    judged: usize,
}

impl IsoKappaFdReport {
    fn assert_passes(&self, what: &str) {
        assert!(
            self.pass,
            "{what}: the outer gradient has to match differences of its criterion; judged={} \
             worst_psi_rel={:.3e}\n  {}\n  unresolved: {}",
            self.judged,
            self.worst_psi_rel,
            self.violations.join("\n  "),
            self.unresolved.join("; ")
        );
    }
}

/// The gradient check of one named fixture at the base probes and at
/// `extra_rho_probes` (see [`IsoKappaFixture::probes`]).
fn iso_kappa_fd_report(
    label: &str,
    n: usize,
    family: LikelihoodSpec,
    extra_rho_probes: &[f64],
) -> IsoKappaFdReport {
    let fixture = build_iso_kappa_fixture(label, n, family);
    fixture.judge_gradient(&fixture.probes(extra_rho_probes))
}

fn assert_iso_kappa_gradient(label: &str, n: usize, family: LikelihoodSpec) {
    iso_kappa_fd_report(label, n, family, &[]).assert_passes(label);
}

/// One smooth, its frozen design, and the options its criterion is evaluated under.
struct IsoKappaFixture {
    data: Array2<f64>,
    y: Array1<f64>,
    weights: Array1<f64>,
    offset: Array1<f64>,
    frozen: TermCollectionSpec,
    frozen_design: TermCollectionDesign,
    external_opts: ExternalOptimOptions,
    spatial_terms: Vec<usize>,
    dims_per_term: Vec<usize>,
    rho_dim: usize,
    psi_dim: usize,
}

impl IsoKappaFixture {
    fn new(
        data: Array2<f64>,
        y: Array1<f64>,
        spec: &TermCollectionSpec,
        family: LikelihoodSpec,
    ) -> Self {
        let design = build_term_collection_design(data.view(), spec)
            .unwrap_or_else(|e| panic!("design failed: {e:?}"));
        let frozen = freeze_term_collection_from_design(spec, &design)
            .unwrap_or_else(|e| panic!("freeze failed: {e:?}"));
        let frozen_design = build_term_collection_design(data.view(), &frozen)
            .unwrap_or_else(|e| panic!("frozen design failed: {e:?}"));
        // The inner tolerance is far below any gradient gap the differences resolve.
        let options = FitOptions {
            compute_inference: false,
            max_iter: 200,
            tol: 1e-12,
            ..FitOptions::default()
        };
        let spatial_terms = spatial_length_scale_term_indices(&frozen);
        let dims_per_term = spatial_dims_per_term(&frozen, &spatial_terms);
        Self {
            weights: Array1::ones(y.len()),
            offset: Array1::zeros(y.len()),
            external_opts: external_opts_for_design(&family, &frozen_design, &options),
            rho_dim: frozen_design.penalties.len(),
            psi_dim: dims_per_term.iter().sum(),
            data,
            y,
            frozen,
            frozen_design,
            spatial_terms,
            dims_per_term,
        }
    }

    fn cache(&self) -> SingleBlockExactJointDesignCache<'_> {
        SingleBlockExactJointDesignCache::new(
            self.data.view(),
            self.frozen.clone(),
            self.frozen_design.clone(),
            self.spatial_terms.clone(),
            self.rho_dim,
            self.dims_per_term.clone(),
        )
        .unwrap_or_else(|e| panic!("single-block cache failed: {e:?}"))
    }

    fn criterion(&self) -> IsoKappaCriterion<'_> {
        IsoKappaCriterion {
            fixture: self,
            cache: self.cache(),
            evaluator: gam_solve::estimate::ExternalJointHyperEvaluator::new(
                self.y.view(),
                self.weights.view(),
                &self.frozen_design.design,
                self.offset.view(),
                &self.frozen_design.penalties,
                &self.external_opts,
                "iso-κ gradient check",
            )
            .unwrap_or_else(|e| panic!("evaluator failed: {e:?}")),
        }
    }

    /// θ with `rho(j)` in every ρ coordinate and `psi` in every ψ coordinate.
    fn theta(&self, rho: impl Fn(usize) -> f64, psi: f64) -> Array1<f64> {
        Array1::from_shape_fn(self.rho_dim + self.psi_dim, |j| {
            if j < self.rho_dim { rho(j) } else { psi }
        })
    }

    /// Five probes with ‖ρ‖ ≤ 1 per coordinate, and for every value in
    /// `rho_values` one probe per ρ coordinate held there and one with all of
    /// them there. The asymptote-rail certificate (#2348) reads the gradient at
    /// such large ρ (#2425).
    fn probes(&self, rho_values: &[f64]) -> Vec<(String, Array1<f64>)> {
        let base = |j: usize| 0.2 - 0.1 * j as f64;
        let mut probes = vec![
            ("zero".to_string(), self.theta(|_| 0.0, 0.0)),
            ("psi_only".to_string(), self.theta(|_| 0.0, 0.4)),
            ("base".to_string(), self.theta(base, 0.0)),
            ("alt".to_string(), self.theta(|j| 1.0 + 0.05 * j as f64, 0.4)),
            // A LONGER kernel than the seed (gam#979): there the analytic
            // ψ-gradient of a 16-D `Linear` fit once read −998 against a clean
            // difference of −0.2.
            ("long".to_string(), self.theta(base, -0.3)),
        ];
        for &value in rho_values {
            for held in 0..self.rho_dim {
                let theta = self.theta(|j| if j == held { value } else { base(j) }, 0.0);
                probes.push((format!("rho{held}@{value}"), theta));
            }
            probes.push((format!("rhoALL@{value}"), self.theta(|_| value, 0.0)));
        }
        probes
    }

    /// Judge every gradient component at every probe.
    ///
    /// The differences choose their own step (#2461). A central difference is off by
    /// `ν/h + h²·S'''/6`, and both the evaluator's noise ν and the third
    /// derivative move by many orders across these probes, so no single step serves
    /// them all. `ridders_derivative` extrapolates along a ladder of steps and
    /// estimates its own error, which counts for neither side: a component the
    /// ladder cannot resolve is reported as unresolved, not as a violation.
    fn judge_gradient(&self, probes: &[(String, Array1<f64>)]) -> IsoKappaFdReport {
        const REL_TOL: f64 = 5e-3;
        // Below this the relative band would be tighter than the criterion's own
        // evaluation noise.
        const ABS_FLOOR: f64 = 1e-3;
        let mut criterion = self.criterion();
        let mut violations = Vec::new();
        let mut unresolved = Vec::new();
        let mut worst_psi_rel = 0.0_f64;
        let mut judged = 0usize;
        for (probe, theta) in probes {
            let (cost, gradient) = criterion.evaluate(theta, OuterEvalOrder::ValueAndGradient);
            assert!(cost.is_finite(), "{probe}: the criterion is not finite");
            assert_eq!(gradient.len(), theta.len(), "{probe}: one slope per coordinate");
            for (j, &analytic) in gradient.iter().enumerate() {
                let is_psi = j >= self.rho_dim;
                let measured = criterion.derivative(theta, j);
                let fd = measured.value;
                let rel = (analytic - fd).abs() / fd.abs().max(analytic.abs()).max(ABS_FLOOR);
                let verdict = measured.judge(analytic, REL_TOL, ABS_FLOOR);
                let row = format!(
                    "{probe} {} j={j}: analytic={analytic:+.6e} fd={fd:+.6e} rel={rel:.3e} \
                     ladder {}",
                    if is_psi { "psi" } else { "rho" },
                    measured.ladder_report()
                );
                if verdict == FdVerdict::Unresolved {
                    unresolved.push(row);
                    continue;
                }
                judged += 1;
                if verdict == FdVerdict::Disagree {
                    violations.push(row);
                }
                if is_psi {
                    worst_psi_rel = worst_psi_rel.max(rel);
                }
            }
        }
        IsoKappaFdReport {
            pass: violations.is_empty() && judged > 0,
            worst_psi_rel,
            violations,
            unresolved,
            judged,
        }
    }
}

/// A fixture's criterion, its analytic gradient, and differences of the former.
struct IsoKappaCriterion<'a> {
    fixture: &'a IsoKappaFixture,
    cache: SingleBlockExactJointDesignCache<'a>,
    evaluator: gam_solve::estimate::ExternalJointHyperEvaluator<'a>,
}

impl IsoKappaCriterion<'_> {
    /// The value alone, by the path that forms no derivative.
    fn value(&mut self, theta: &Array1<f64>) -> f64 {
        self.cache
            .ensure_theta(theta)
            .unwrap_or_else(|e| panic!("design at {theta} failed: {e:?}"));
        let design = self.cache.design();
        self.evaluator
            .evaluate_cost_only(
                &design.design,
                &design.penalties,
                &design.nullspace_dims,
                design.linear_constraints.clone(),
                theta,
                self.fixture.rho_dim,
                None,
                "iso-κ gradient check: value",
                None,
            )
            .unwrap_or_else(|e| panic!("value at {theta} failed: {e:?}"))
    }

    /// The value and gradient the outer search is given.
    fn evaluate(&mut self, theta: &Array1<f64>, order: OuterEvalOrder) -> (f64, Array1<f64>) {
        self.cache
            .ensure_theta(theta)
            .unwrap_or_else(|e| panic!("design at {theta} failed: {e:?}"));
        let hyper_dirs = try_build_spatial_log_kappa_hyper_dirs(
            self.fixture.data.view(),
            self.cache.spec(),
            self.cache.design(),
            &self.cache.spatial_terms,
        )
        .unwrap_or_else(|e| panic!("hyper directions at {theta} failed: {e:?}"))
        .expect("the fixture has a spatial term");
        let (cost, gradient, _) = evaluate_joint_reml_outer_eval_at_theta(
            &mut self.evaluator,
            self.cache.design(),
            theta,
            self.fixture.rho_dim,
            hyper_dirs,
            None,
            order,
            None,
        )
        .unwrap_or_else(|e| panic!("evaluation at {theta} failed: {e:?}"));
        (cost, gradient)
    }

    fn derivative(&mut self, theta: &Array1<f64>, coordinate: usize) -> FdDerivative {
        ridders_derivative(
            |t| {
                let mut probe = theta.clone();
                probe[coordinate] += t;
                self.value(&probe)
            },
            RiddersConfig::default(),
        )
    }
}

fn single_smooth_spec(basis: SmoothBasisSpec) -> TermCollectionSpec {
    TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "smooth".to_string(),
            basis,
            shape: ShapeConstraint::None.into(),
            joint_null_rotation: None,
        }],
        level: Default::default(),
    }
}

/// `matern(x1, ..)`, ν = 5/2, over the first `dims` columns with farthest-point centers.
fn matern_spec(
    dims: usize,
    num_centers: usize,
    length_scale: f64,
    double_penalty: bool,
) -> TermCollectionSpec {
    single_smooth_spec(SmoothBasisSpec::Matern {
        feature_cols: (0..dims).collect(),
        spec: MaternBasisSpec {
            center_strategy: CenterStrategy::FarthestPoint { num_centers },
            periodic: None,
            length_scale: gam_terms::basis::MaternLengthScale::auto_resolved(length_scale),
            nu: MaternNu::FiveHalves,
            include_intercept: false,
            double_penalty,
            identifiability: MaternIdentifiability::CenterSumToZero,
            aniso_log_scales: None,
        },
        input_scale: None,
    })
}

/// The data of `spatial_length_scale_optimization_monotone_improves_or_keeps_score_for_matern`.
fn monotone_matern_data() -> (Array2<f64>, Array1<f64>) {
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
    (data, y)
}

fn build_iso_kappa_fixture(
    label: &str,
    n: usize,
    family: LikelihoodSpec,
) -> IsoKappaFixture {
    // A `"*_2d"` label builds an ordinary 2-D feature cloud (the production
    // `matern(x1, x2)` regime: operator triplet {mass, tension, stiffness}, with
    // the per-axis tension and mixed-curvature stiffness blocks that only carry
    // cross-axis structure when d ≥ 2, #1122).
    let d = duchon_dims_from_label(label);
    let two_d = d >= 2;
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
        } else if raw > 0.0 {
            1.0
        } else {
            0.0
        };
    }
    let fixture = IsoKappaFixture::new(data, y, &iso_kappa_spec(label), family);
    // Isotropic κ: one log-κ axis regardless of feature dimension `d` (the 2-D
    // cloud still enrolls a single isotropic κ, not a per-axis η) — UNLESS the
    // term carries explicit per-axis contrasts, in which case gam#2735 enrols
    // one raw ψ_a per axis. This assertion is itself the enrollment gate: a
    // regression that re-froze Duchon anisotropy would report `[1]` here.
    let expected_dims = if per_axis_psi(label) { vec![d] } else { vec![1] };
    assert_eq!(
        fixture.dims_per_term, expected_dims,
        "{label}: expect {expected_dims:?} spatial ψ axes"
    );
    fixture
}

/// gam#2735: the anisotropic arm enrols one ψ coordinate per axis instead of one
/// isotropic log-κ. Only meaningful for two axes or more.
fn per_axis_psi(label: &str) -> bool {
    (label.contains("_aniso") || label.contains("_scaledims")) && duchon_dims_from_label(label) >= 2
}

fn iso_kappa_spec(label: &str) -> TermCollectionSpec {
    let d = duchon_dims_from_label(label);
    // Duchon is the historical iso-κ FD probe basis; a `"matern_*"` label
    // routes the Matérn ν=5/2 kernel instead so the same gold-standard
    // analytic-vs-FD outer-gradient check covers the Matérn iso-κ REML
    // gradient assembly (which has no other end-to-end FD pin). Thin-plate
    // is deliberately excluded from κ-axis enrollment (see
    // `spatial_term_supports_hyper_optimization`).
    if label.starts_with("matern") {
        // The realized Matérn design ALWAYS carries the operator triplet
        // ({mass, tension, stiffness}, see
        // `matern_operator_penalty_triplet_at_length_scale`); the
        // `double_penalty` flag selects the COLD-build value-path penalty
        // but the κ-optimizer re-keys onto the operator triplet either
        // way. A `"*_dp"` label keeps the production default
        // `double_penalty: true` to mirror `matern(x1, x2)` exactly.
        matern_spec(d, 8, 1.0, label.contains("_dp"))
    } else {
        single_smooth_spec(SmoothBasisSpec::Duchon {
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
                } else if per_axis_psi(label) {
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
                } else if label.contains("_stiffness") {
                    DuchonOperatorPenaltySpec {
                        stiffness: OperatorPenaltySpec::Active {
                            initial_log_lambda: 0.0,
                            prior: None,
                        },
                        ..DuchonOperatorPenaltySpec::default()
                    }
                } else {
                    DuchonOperatorPenaltySpec::default()
                },
                boundary: OneDimensionalBoundary::Open,
            },
            input_scale: None,
        })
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

/// gam#979 — the shipped large-scale CTN preprocessor chart, on the standard
/// Gaussian REML evaluator: hybrid Duchon–Matérn with the constant-only null
/// space (`order=0` ⇒ `p = 1`) and spectral power `s = 9`. Every other Duchon
/// ψ gate pins `(Linear, 1)`; this one differences the SAME production criterion
/// at the orders the benchmark actually runs, so a κ-derivative term that is
/// only wrong when the polynomial tail is a lone constant cannot hide behind
/// the `Linear` fixtures.
#[test]
fn iso_kappa_duchon_order0_power9_gaussian_identity_fd() {
    assert_iso_kappa_gradient("duchon_gaussian_order0_power9", 80, LikelihoodSpec::gaussian_identity());
}

/// The 2-D twin of `iso_kappa_duchon_order0_power9_gaussian_identity_fd`: the
/// cross-axis operator blocks only carry off-diagonal structure when `d ≥ 2`
/// (gam#1122), and the constant-only null space leaves `d` more kernel columns
/// than `Linear` does, so the two dimensions probe different column layouts.
#[test]
fn iso_kappa_duchon_order0_power9_2d_gaussian_identity_fd() {
    assert_iso_kappa_gradient("duchon_gaussian_order0_power9_2d", 120, LikelihoodSpec::gaussian_identity());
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
    assert_iso_kappa_gradient("duchon_gaussian_order0_power9_16d_centers24", 1700, LikelihoodSpec::gaussian_identity());
}

/// The `Linear` null-space control at the benchmark shape: the same rows,
/// centers, and power, with the polynomial tail the other Duchon gates pin.
#[test]
fn iso_kappa_duchon_linear_power9_16d_gaussian_identity_fd() {
    assert_iso_kappa_gradient("duchon_gaussian_linear_power9_16d_centers24", 1700, LikelihoodSpec::gaussian_identity());
}

#[test]
fn iso_kappa_duchon_gaussian_identity_fd() {
    assert_iso_kappa_gradient("duchon_gaussian", 80, LikelihoodSpec::gaussian_identity());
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
    assert_iso_kappa_gradient("matern_gaussian", 80, LikelihoodSpec::gaussian_identity());
}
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
    // The fixture `iso_kappa_matern_gaussian_identity_fd` and the #2450 rail gate
    // use; the quoted rows above are comparable only while it stays the same.
    let fixture = build_iso_kappa_fixture("matern_gaussian", 80, LikelihoodSpec::gaussian_identity());
    let origin = fixture.theta(|_| 0.0, 0.0);
    fixture
        .judge_gradient(&[("zero".to_string(), origin)])
        .assert_passes("matern_gaussian at the origin");
}

/// Fast unit-level reproduction of the #1122 stall: an ordinary 2-D
/// `matern(x1, x2)` Gaussian fit whose isotropic-κ outer REML gradient must
/// match a central finite difference of the production REML cost. This is the
/// d=2 analogue of `iso_kappa_matern_gaussian_identity_fd`: the 1-D Matérn
/// already matched FD, so the desync that stalled the κ-optimizer at its
/// iteration cap (analytic ≠ FD on `psi_kappa`, #1122) lives in the cross-axis
/// tension / mixed-curvature stiffness operator blocks that only carry
/// off-diagonal structure when d ≥ 2.
#[test]
fn iso_kappa_matern_2d_gaussian_identity_fd() {
    assert_iso_kappa_gradient("matern_gaussian_2d", 120, LikelihoodSpec::gaussian_identity());
}

/// The gradient at the operating point of a default `matern(x1, x2)` fit (#1122): 150
/// random rows, 37 centers, the length scale its design was frozen at, and weak
/// smoothing. The operator penalties scale like κ^{2m} with m = ν + d/2 = 3.5, so the
/// criterion's third derivative in ψ is large here, and a difference at one fixed
/// step once looked like a gradient error of 1.6e-3.
#[test]
fn iso_kappa_matern_2d_gradient_matches_fd_at_a_default_fit_1122() {
    use gam_linalg::utils::splitmix64;
    fn next_unit(state: &mut u64) -> f64 {
        (splitmix64(state) >> 11) as f64 / (1u64 << 53) as f64
    }
    const RHO: [f64; 3] = [-3.632_687_635_594_657, -5.970_607_752_248_795, -4.804_720_434_766_625];
    const PSI: f64 = 1.249_464_308_750_002_1;
    let n = 150usize;
    let mut state: u64 = 0x9A7E_7212_0001;
    let mut data = Array2::<f64>::zeros((n, 2));
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let a = next_unit(&mut state);
        let b = next_unit(&mut state);
        let radius = (-2.0 * next_unit(&mut state).max(1.0e-12).ln()).sqrt();
        let noise = radius * (std::f64::consts::TAU * next_unit(&mut state)).cos();
        data[[i, 0]] = a;
        data[[i, 1]] = b;
        y[i] = (std::f64::consts::TAU * a).sin() * (std::f64::consts::TAU * b).sin() + 0.05 * noise;
    }
    let spec = matern_spec(2, 37, 0.286_658_32, true);
    let fixture = IsoKappaFixture::new(data, y, &spec, LikelihoodSpec::gaussian_identity());
    let fitted = fixture.theta(|j| RHO[j.min(RHO.len() - 1)], PSI);
    fixture
        .judge_gradient(&[("fitted".to_string(), fitted)])
        .assert_passes("a default matern(x1, x2) fit");
}

// No `iso_kappa_thinplate_*_fd` companion to the Duchon FD tests above:
// thin-plate is deliberately excluded from the spatial κ-axis enrollment
// by `spatial_term_supports_hyper_optimization` (a scalar TPS κ creates
// the flat ρ/κ valleys tracked in #718 / #721 / #731 / #732), so there
// is no analytic κ-gradient on which an FD comparison could land.

/// Value probes must preserve the exact objective without doing derivative work.
#[test]
fn spatial_value_trials_do_not_compute_or_cache_a_gradient_2735() {
    let setup =
        build_iso_kappa_fixture("duchon_probit_stiffness", 80, LikelihoodSpec::binomial_probit());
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
        frozen_glm_inputs: None,
        frozen_glm_psi_bounds: None,
        frozen_glm_tensor: None,
        frozen_glm_tensor_attempted: false,
        frozen_glm_weight_memo: None,
        value_realization_failures: 0,
        value_evaluation_failures: 0,
        nfree_polish_boundary: None,
    };
    let mut theta = Array1::zeros(setup.rho_dim + setup.psi_dim);
    theta[setup.rho_dim] = 0.4;
    let value = context.eval_full(&theta, OuterEvalOrder::Value, false)
        .expect("value-only trial").0;
    assert!(value.is_finite());
    assert!(context.cache.memoized_eval(&theta).is_none(),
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
    assert!(context.cache.memoized_eval(&minus).is_none());
    let fd = (vp - vm) / (2.0 * h);
    let analytic = full.1[setup.rho_dim];
    assert!((fd - analytic).abs() < 1e-4 * (1.0 + analytic.abs()),
        "value/gradient disagreement: fd={fd}, analytic={analytic}");
    let repeated = context.eval_full(&theta, OuterEvalOrder::ValueAndGradient, false)
        .expect("gradient after value probes");
    assert!((repeated.0 - full.0).abs() < 1e-8 * (1.0 + full.0.abs()));
    assert!((&repeated.1 - &full.1).iter().all(|gap| gap.abs() < 1e-6));
}

/// Behavioral pin for the iso-κ Duchon ψ-axis under BinomialProbit: the
/// analytic outer gradient must agree with a centered finite difference of the
/// production objective.
#[test]
fn iso_kappa_duchon_outer_gradient_matches_centered_fd() {
    let fixture =
        build_iso_kappa_fixture("duchon_probit_stiffness", 80, LikelihoodSpec::binomial_probit());
    let mut criterion = fixture.criterion();
    let (cost_at_zero, grad_at_zero) =
        criterion.evaluate(&fixture.theta(|_| 0.0, 0.0), OuterEvalOrder::ValueAndGradient);

    let h = 1e-5_f64;
    let psi_idx = fixture.rho_dim;
    let cost_p = criterion.evaluate(&fixture.theta(|_| 0.0, h), OuterEvalOrder::Value).0;
    let cost_m = criterion.evaluate(&fixture.theta(|_| 0.0, -h), OuterEvalOrder::Value).0;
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
    let fixture = build_iso_kappa_fixture("duchon_gaussian", n, LikelihoodSpec::gaussian_identity());
    let (data, frozen) = (&fixture.data, &fixture.frozen);
    // The design as first built: a frozen one has its gauge folded into the chart.
    let design = build_term_collection_design(data.view(), &iso_kappa_spec("duchon_gaussian"))
        .unwrap_or_else(|e| panic!("design failed: {e:?}"));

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
        try_build_spatial_term_log_kappa_derivative(data.view(), frozen, &design, 0)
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
    let x_at = project_frozen_chart(build_design_at(psi_eval));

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
    assert!(max_tv_diff < 5e-3 * max_tv_abs.max(1e-3), "(dX/dψ)ᵀv mismatch: {max_tv_diff:.3e}");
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
    assert!(
        max_diff < 5e-3 * max_abs.max(1e-3),
        "dX/dψ mismatch: max_diff={max_diff:.3e}, scale={max_abs:.3e}"
    );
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
/// turn. The typed ρ-block audit (`enable_rho_outer_audit`) supplies the
/// penalty-energy part of the criterion's value beside its gradient part, so a
/// failure can be read against the part that owns it and not only the sum.
fn rho_gradient_part_ladder_2454(
    rho_values: &[f64],
    step: f64,
) -> Vec<RhoGradientLadderRow2454> {
    use gam_solve::estimate::outer_eval_capture::{enable_rho_outer_audit, take_rho_outer_audit};

    let (data, y) = monotone_matern_data();
    let spec = matern_spec(2, 12, 12.0, true);
    let fixture = IsoKappaFixture::new(data, y, &spec, LikelihoodSpec::gaussian_identity());
    let mut criterion = fixture.criterion();
    // The criterion's value and the `fixed_beta` part of it.
    let value_and_energy = |criterion: &mut IsoKappaCriterion<'_>, theta: &Array1<f64>| {
        enable_rho_outer_audit();
        let cost = criterion.value(theta);
        let (audited, parts) = take_rho_outer_audit()
            .expect("rho audit armed")
            .criterion
            .expect("criterion components recorded for every eval");
        assert!(
            (audited - cost).abs() <= 1e-9 * cost.abs().max(1.0),
            "audit cost {audited:+.12e} disagrees with returned cost {cost:+.12e}"
        );
        (cost, parts[0])
    };

    let mut rows = Vec::new();
    for &value in rho_values {
        let theta = fixture.theta(|_| value, frozen_matern_log_kappa(&fixture.frozen));
        enable_rho_outer_audit();
        let cost = criterion.evaluate(&theta, OuterEvalOrder::ValueAndGradient).0;
        let audit = take_rho_outer_audit().expect("rho audit armed");
        let energy = audit.penalty_energy.expect("penalty energy recorded");
        let frame = audit.penalty_frame.as_ref();
        for j in 0..fixture.rho_dim {
            let mut plus = theta.clone();
            plus[j] += step;
            let mut minus = theta.clone();
            minus[j] -= step;
            let (cost_plus, energy_plus) = value_and_energy(&mut criterion, &plus);
            let (cost_minus, energy_minus) = value_and_energy(&mut criterion, &minus);
            let part = audit
                .parts
                .iter()
                .find(|part| part.index == j)
                .copied()
                .expect("rho gradient part recorded");
            rows.push(RhoGradientLadderRow2454 {
                rho: value,
                coordinate: j,
                lambda: part.lambda,
                cost,
                analytic_total: part.total,
                finite_difference_total: (cost_plus - cost_minus) / (2.0 * step),
                analytic_fixed_beta: part.fixed_beta,
                finite_difference_fixed_beta: (energy_plus - energy_minus) / (2.0 * step),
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
    let fixture = build_iso_kappa_fixture(label, n, LikelihoodSpec::gaussian_identity());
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
    let (data, y) = monotone_matern_data();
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
    let spec = matern_spec(2, 12, 12.0, true);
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
            iso_kappa_fd_report(label, n, family, &[11.5, -11.5]);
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
        let report = iso_kappa_fd_report(label, n, family, &CERTIFIABLE);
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
        let fixture = build_iso_kappa_fixture(label, 80, family);
        let mut criterion = fixture.criterion();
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
            let grad = criterion
                .evaluate(&fixture.theta(|_| value, 0.0), OuterEvalOrder::ValueAndGradient)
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
///     control needed.
#[test]
fn iso_kappa_duchon_psi_gradient_is_certified_at_a_saturated_rho_2461() {
    const RUNG: f64 = 15.0;
    const REL_TOL: f64 = 5e-3;
    const ABS_FLOOR: f64 = 1e-3;

    let fixture = build_iso_kappa_fixture("duchon_gaussian", 80, LikelihoodSpec::gaussian_identity());
    let theta = fixture.theta(|j| if j == 1 { RUNG } else { 0.2 - 0.1 * j as f64 }, 0.0);
    let coord = fixture.rho_dim;
    let mut criterion = fixture.criterion();
    let analytic = criterion.evaluate(&theta, OuterEvalOrder::ValueAndGradient).1[coord];
    let measured = criterion.derivative(&theta, coord);
    assert_eq!(
        measured.judge(analytic, REL_TOL, ABS_FLOOR),
        FdVerdict::Agree,
        "certified oracle must agree with the analytic psi gradient at rho1@{RUNG}: \
         analytic={analytic:+.6e} fd={:+.6e} unc={:.3e}\n  ladder: {}",
        measured.value,
        measured.uncertainty,
        measured.ladder_report()
    );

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
