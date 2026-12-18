// Finite-difference checks of the joint REML outer gradient in ρ = log λ and
// ψ = log κ on real Duchon and Matérn smooths: central differences of the
// criterion the search minimizes (`evaluate_cost_only`) against the analytic
// gradient it follows (`evaluate_joint_reml_outer_eval_at_theta`). Penalties whose
// range is rank-deficient and moves with ψ, under a non-Gaussian likelihood, are
// what the synthetic-matrix tests in `gam-custom-family` cannot build (#901).
#[cfg(test)]
mod iso_kappa_reml_gradient_fd_tests {
use super::*;
use gam_problem::PsiDerivative;
use gam_solve::estimate::ExternalJointHyperEvaluator;
use gam_solve::rho_optimizer::OuterEvalOrder;
use gam_terms::basis::{
    BSplineBasisSpec, BSplineBoundaryConditions, BSplineIdentifiability, BSplineKnotSpec,
    DuchonBasisSpec, DuchonNullspaceOrder, DuchonOperatorPenaltySpec, MaternBasisSpec,
    MaternLengthScale, MaternNu, OneDimensionalBoundary, SpatialIdentifiability,
};
use gam_test_support::numeric_derivative::{
    FdDerivative, FdVerdict, RiddersConfig, StencilErrorPowers, ridders_derivative,
    ridders_from_stencil,
};
use gam_test_support::rng::TestRng;
use ndarray::array;
use std::f64::consts::TAU;

/// The band a slope has to agree with its differences in, relative to the larger of the two or to
/// `ABS_FLOOR`, below which it would be tighter than the criterion's own evaluation noise.
const REL_TOL: f64 = 5e-3;
const ABS_FLOOR: f64 = 1e-3;

// ── Fixtures ─────────────────────────────────────────────────────────────

fn single_smooth_spec(basis: SmoothBasisSpec) -> TermCollectionSpec {
    TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "smooth".to_string(),
            basis,
            shape: ShapeConstraint::None.into(),
        }],
        level: Default::default(),
    }
}

/// `matern(x1, ..)`, ν = 5/2, over the first `dims` columns with farthest-point centers.
fn matern_spec(dims: usize, num_centers: usize, length_scale: f64) -> TermCollectionSpec {
    single_smooth_spec(SmoothBasisSpec::Matern {
        feature_cols: (0..dims).collect(),
        spec: MaternBasisSpec {
            center_strategy: CenterStrategy::FarthestPoint { num_centers },
            periodic: None,
            length_scale: MaternLengthScale::auto_resolved(length_scale),
            nu: MaternNu::FiveHalves,
            include_intercept: false,
            identifiability: MaternIdentifiability::CenterSumToZero,
            aniso_log_scales: None,
        },
        input_scale: None,
    })
}

fn matern_fixture(dims: usize, n: usize, family: LikelihoodSpec) -> IsoKappaFixture {
    IsoKappaFixture::on_cloud(dims, n, &matern_spec(dims, 8, 1.0), family)
}

/// The Duchon–Matérn hybrid of length scale one over the axes of a cloud.
struct Duchon {
    dims: usize,
    centers: usize,
    power: f64,
    nullspace: DuchonNullspaceOrder,
    /// A log scale per axis makes every axis a coordinate of the search (#2735).
    axis_log_scales: Option<Vec<f64>>,
}

const LINE: Duchon = Duchon {
    dims: 1,
    centers: 8,
    power: 1.0,
    nullspace: DuchonNullspaceOrder::Linear,
    axis_log_scales: None,
};

/// `duchon(pc1, .., order=0, power=9, length_scale=1)`, the shape large fits on principal
/// components use (#979). With a constant alone as null space, a κ-derivative that is wrong only
/// there shows.
fn order_zero() -> Duchon {
    Duchon { power: 9.0, nullspace: DuchonNullspaceOrder::Zero, ..LINE }
}

impl Duchon {
    fn fixture(self, n: usize, family: LikelihoodSpec) -> IsoKappaFixture {
        let axes = self.axis_log_scales.as_ref().map_or(1, Vec::len);
        let spec = single_smooth_spec(SmoothBasisSpec::Duchon {
            feature_cols: (0..self.dims).collect(),
            spec: DuchonBasisSpec {
                radial_reparam: None,
                periodic: None,
                center_strategy: CenterStrategy::FarthestPoint { num_centers: self.centers },
                length_scale: Some(MaternLengthScale::auto_resolved(1.0)),
                power: self.power,
                nullspace_order: self.nullspace,
                identifiability: SpatialIdentifiability::default(),
                aniso_log_scales: self.axis_log_scales,
                operator_penalties: DuchonOperatorPenaltySpec::all_disabled(),
                boundary: OneDimensionalBoundary::Open,
            },
            input_scale: None,
        });
        let fixture = IsoKappaFixture::on_cloud(self.dims, n, &spec, family);
        assert_eq!(fixture.dims_per_term, [axes], "the coordinates of the search");
        fixture
    }
}

/// A well-spread cloud and a truth with a part along every axis, so that no direction of the kernel
/// is idle. The first two axes are in `[0, 1]`; the others are standardized coordinates in ±2. The
/// response is a yes or no unless the family is Gaussian.
fn cloud(dims: usize, n: usize, family: &LikelihoodSpec) -> (Array2<f64>, Array1<f64>) {
    let fill = |i: usize, step: f64| (i as f64 * step).fract();
    let x = Array2::from_shape_fn((n, dims), |(i, axis)| match axis {
        0 => i as f64 / (n as f64 - 1.0),
        1 => fill(i, 0.618_033_988_749_894_9),
        // Distinct irrational steps, so that no two axes alias.
        _ => 4.0 * (fill(i, (2.0 * (axis + 2) as f64 + 1.0).sqrt().fract()) - 0.5),
    });
    let y = Array1::from_shape_fn(n, |i| {
        let along = |axis: usize| match axis {
            0 => 1.4 * (TAU * x[[i, 0]]).sin() + 0.5 * (x[[i, 0]] - 0.5),
            1 => 0.9 * (TAU * x[[i, 1]]).cos(),
            _ => 0.1 * (3.0 * x[[i, axis]] + axis as f64).sin(),
        };
        let raw = (0..dims).map(along).sum::<f64>() + 0.7 * (3.7 * i as f64 + 1.0).sin();
        if family.is_gaussian_identity() { raw } else { f64::from(raw > 0.0) }
    });
    (x, y)
}

/// `n` points on a curve in the plane, and a response of them.
fn curve(n: usize, response: impl Fn(usize, f64, f64) -> f64) -> (Array2<f64>, Array1<f64>) {
    let x = Array2::from_shape_fn((n, 2), |(i, axis)| match axis {
        0 => i as f64 / (n as f64 - 1.0),
        _ => (i as f64 * 0.17).sin(),
    });
    let y = Array1::from_shape_fn(n, |i| response(i, x[[i, 0]], x[[i, 1]]));
    (x, y)
}

/// The data of `spatial_length_scale_optimization_monotone_improves_or_keeps_score_for_matern`.
fn monotone_matern_data() -> (Array2<f64>, Array1<f64>) {
    curve(60, |_, x0, x1| (3.0 * x0).cos() + 0.35 * x1)
}

/// One model, its frozen design, and the options its criterion is evaluated under.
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
        let design = build_term_collection_design(data.view(), spec).unwrap();
        let frozen = freeze_term_collection_from_design(spec, &design).unwrap();
        let frozen_design = build_term_collection_design(data.view(), &frozen).unwrap();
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

    fn on_cloud(dims: usize, n: usize, spec: &TermCollectionSpec, family: LikelihoodSpec) -> Self {
        let (data, y) = cloud(dims, n, &family);
        Self::new(data, y, spec, family)
    }

    fn criterion(&self) -> IsoKappaCriterion<'_> {
        let cache = SingleBlockExactJointDesignCache::new(
            self.data.view(),
            self.frozen.clone(),
            self.frozen_design.clone(),
            self.spatial_terms.clone(),
            self.rho_dim,
            self.dims_per_term.clone(),
        );
        let evaluator = ExternalJointHyperEvaluator::new(
            self.y.view(),
            self.weights.view(),
            &self.frozen_design.design,
            self.offset.view(),
            &self.frozen_design.penalties,
            &self.external_opts,
            "iso-κ gradient check",
        );
        IsoKappaCriterion {
            fixture: self,
            cache: cache.unwrap(),
            evaluator: evaluator.unwrap(),
        }
    }

    /// θ with `rho(j)` in every ρ coordinate and `psi` in every ψ coordinate.
    fn theta(&self, rho: impl Fn(usize) -> f64, psi: f64) -> Array1<f64> {
        Array1::from_shape_fn(self.rho_dim + self.psi_dim, |j| {
            if j < self.rho_dim { rho(j) } else { psi }
        })
    }

    /// The gradient at five probes with every `|ρ_j|` near one or below.
    fn check_gradient(&self) {
        let probes = [
            ("zero", self.theta(|_| 0.0, 0.0)),
            ("psi_only", self.theta(|_| 0.0, 0.4)),
            ("base", self.theta(base_rho, 0.0)),
            ("alt", self.theta(|j| 1.0 + 0.05 * j as f64, 0.4)),
            // A LONGER kernel than the seed (#979): there the ψ-gradient of a 16-D `Linear` fit
            // once read −998 against a clean difference of −0.2.
            ("long", self.theta(base_rho, -0.3)),
        ];
        self.judge(probes).assert_agrees();
    }

    /// The gradient where one ρ, or all of them, are held at each of `values`. The certificate of
    /// an asymptote (#2348) reads the gradient at such large ρ (#2425).
    fn judge_rails(&self, values: &[f64]) -> Verdicts {
        self.judge(values.iter().flat_map(|&value| {
            let held = move |held: usize| {
                let rho = move |j: usize| if j == held { value } else { base_rho(j) };
                (format!("rho{held}@{value}"), self.theta(rho, 0.0))
            };
            let all = (format!("rhoALL@{value}"), self.theta(|_| value, 0.0));
            (0..self.rho_dim).map(held).chain([all])
        }))
    }

    /// Judge every gradient component at every probe.
    ///
    /// The differences choose their own step (#2461). A central difference is off by
    /// `ν/h + h²·S'''/6`, and both the evaluator's noise ν and the third derivative move by many
    /// orders across these probes, so no single step serves them all. `ridders_derivative`
    /// extrapolates along a ladder of steps and estimates its own error, which counts for neither
    /// side: a component the ladder cannot resolve is unresolved, not a violation.
    fn judge<P: std::fmt::Display>(
        &self,
        probes: impl IntoIterator<Item = (P, Array1<f64>)>,
    ) -> Verdicts {
        let mut criterion = self.criterion();
        let mut verdicts = Verdicts::default();
        for (probe, theta) in probes {
            let (cost, gradient) = criterion.evaluate(&theta);
            assert!(cost.is_finite(), "{probe}: the criterion is {cost}");
            assert_eq!(gradient.len(), theta.len(), "{probe}: one slope per coordinate");
            for (j, &slope) in gradient.iter().enumerate() {
                let measured = criterion.derivative(&theta, j);
                let row = format!(
                    "{probe} {} j={j}: {slope:+.6e} against {:+.6e} ± {:.1e}, ladder {}",
                    if j < self.rho_dim { "rho" } else { "psi" },
                    measured.value,
                    measured.uncertainty,
                    measured.ladder_report()
                );
                match measured.judge(slope, REL_TOL, ABS_FLOOR) {
                    FdVerdict::Agree => verdicts.agreeing += 1,
                    FdVerdict::Disagree => verdicts.disagreeing.push(row),
                    FdVerdict::Unresolved => verdicts.unresolved.push(row),
                }
            }
        }
        verdicts
    }
}

fn base_rho(j: usize) -> f64 {
    0.2 - 0.1 * j as f64
}

/// What the differences said about the analytic gradient over a set of probes.
#[derive(Default)]
struct Verdicts {
    agreeing: usize,
    disagreeing: Vec<String>,
    /// The components the differences could not judge.
    unresolved: Vec<String>,
}

impl Verdicts {
    fn assert_agrees(&self) {
        assert!(
            self.disagreeing.is_empty() && self.agreeing > 0,
            "{} slopes agree with the criterion's differences, these do not:\n  {}\n\
             unresolved:\n  {}",
            self.agreeing,
            self.disagreeing.join("\n  "),
            self.unresolved.join("\n  ")
        );
    }
}

/// A fixture's criterion, its analytic gradient, and differences of the former.
struct IsoKappaCriterion<'a> {
    fixture: &'a IsoKappaFixture,
    cache: SingleBlockExactJointDesignCache<'a>,
    evaluator: ExternalJointHyperEvaluator<'a>,
}

impl IsoKappaCriterion<'_> {
    /// The value alone, by the path that forms no derivative.
    fn value(&mut self, theta: &Array1<f64>) -> f64 {
        self.cache.ensure_theta(theta).unwrap_or_else(|e| panic!("design at {theta}: {e:?}"));
        let design = self.cache.design();
        self.evaluator
            .evaluate_cost_only(
                &design.design,
                &design.penalties,
                &design.nullspace_dims,
                design.linear_constraints.as_ref(),
                theta,
                self.fixture.rho_dim,
                None,
                "iso-κ gradient check: value",
                None,
            )
            .unwrap_or_else(|e| panic!("value at {theta}: {e:?}"))
    }

    /// The value and gradient the outer search is given.
    fn evaluate(&mut self, theta: &Array1<f64>) -> (f64, Array1<f64>) {
        self.cache.ensure_theta(theta).unwrap_or_else(|e| panic!("design at {theta}: {e:?}"));
        let hyper_dirs = try_build_spatial_log_kappa_hyper_dirs(
            self.fixture.data.view(),
            self.cache.spec(),
            self.cache.design(),
            &self.cache.spatial_terms,
        )
        .unwrap_or_else(|e| panic!("hyper directions at {theta}: {e:?}"))
        .expect("every spatial term has length-scale derivatives");
        let (cost, gradient, _) = evaluate_joint_reml_outer_eval_at_theta(
            &mut self.evaluator,
            self.cache.design(),
            theta,
            self.fixture.rho_dim,
            hyper_dirs,
            None,
            OuterEvalOrder::ValueAndGradient,
            None,
        )
        .unwrap_or_else(|e| panic!("evaluation at {theta}: {e:?}"));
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

// ── The gradient near the seed ───────────────────────────────────────────

#[test]
fn iso_kappa_duchon_gaussian_identity_fd() {
    LINE.fixture(80, LikelihoodSpec::gaussian_identity()).check_gradient();
}

#[test]
fn iso_kappa_duchon_binomial_probit_joint_gradient_matches_finite_difference() {
    LINE.fixture(80, LikelihoodSpec::binomial_probit()).check_gradient();
}

fn binomial_logit() -> LikelihoodSpec {
    let logit = InverseLink::Standard(StandardLink::Logit);
    LikelihoodSpec::try_new(ResponseFamily::Binomial, logit).unwrap()
}

#[test]
fn iso_kappa_duchon_binomial_logit_fd() {
    LINE.fixture(80, binomial_logit()).check_gradient();
}

#[test]
fn iso_kappa_duchon_order0_power9_gaussian_identity_fd() {
    order_zero().fixture(80, LikelihoodSpec::gaussian_identity()).check_gradient();
}

/// Sixteen axes, 24 centers, and enough rows that every sweep over rows and centers runs through
/// the certified radial profile rather than exact kernel values (`RADIAL_PROFILE_MIN_PAIRS`).
/// Searches once failed at THIS shape while the 1-D and 2-D gradients were right (#979).
#[test]
fn iso_kappa_duchon_order0_power9_16d_gaussian_identity_fd() {
    let kernel = Duchon { dims: 16, centers: 24, ..order_zero() };
    kernel.fixture(1700, LikelihoodSpec::gaussian_identity()).check_gradient();
}

/// The same with `--scale-dims`: one ψ per axis, all starting at zero.
#[test]
fn aniso_psi_duchon_order0_power9_16d_scaledims_gaussian_identity_fd() {
    let axis_log_scales = Some(vec![0.0; 16]);
    let kernel = Duchon { dims: 16, centers: 24, axis_log_scales, ..order_zero() };
    kernel.fixture(1700, LikelihoodSpec::gaussian_identity()).check_gradient();
}

/// One ψ per axis, away from the isotropic point (#2735). The derivative of each penalty block is
/// tested beside the basis; only the criterion shows the design's, the `tr(S⁺Ṡ)` term and the part
/// of the moving subspace.
#[test]
fn aniso_psi_duchon_gaussian_joint_gradient_matches_finite_difference_2735() {
    let kernel = Duchon { dims: 2, axis_log_scales: Some(vec![0.25, -0.25]), ..LINE };
    kernel.fixture(80, LikelihoodSpec::gaussian_identity()).check_gradient();
}

#[test]
fn iso_kappa_matern_gaussian_identity_fd() {
    matern_fixture(1, 80, LikelihoodSpec::gaussian_identity()).check_gradient();
}

/// Two axes are the least at which the tension and the mixed-curvature stiffness penalties have
/// parts across axes. The search once stalled there while the 1-D gradient was right (#1122).
#[test]
fn iso_kappa_matern_2d_gaussian_identity_fd() {
    matern_fixture(2, 120, LikelihoodSpec::gaussian_identity()).check_gradient();
}

/// The gradient at the operating point of a default `matern(x1, x2)` fit (#1122): 150 random rows,
/// 37 centers, the length scale its design was frozen at, and weak smoothing. The operator
/// penalties scale like κ^{2m} with m = ν + d/2 = 3.5, so the criterion's third derivative in ψ is
/// large here, and a difference at one fixed step once looked like a gradient error of 1.6e-3.
/// The recorded point has three strengths; the fourth penalty takes the third.
#[test]
fn iso_kappa_matern_2d_gradient_matches_fd_at_a_default_fit_1122() {
    const RHO: [f64; 4] = [
        -3.632_687_635_594_657,
        -5.970_607_752_248_795,
        -4.804_720_434_766_625,
        -4.804_720_434_766_625,
    ];
    const PSI: f64 = 1.249_464_308_750_002_1;
    let mut rng = TestRng::new(0x9A7E_7212_0001);
    let (mut data, mut y) = (Array2::zeros((150, 2)), Array1::zeros(150));
    for i in 0..150 {
        let (a, b) = (rng.unit(), rng.unit());
        data[[i, 0]] = a;
        data[[i, 1]] = b;
        y[i] = (TAU * a).sin() * (TAU * b).sin() + 0.05 * rng.normal();
    }
    let spec = matern_spec(2, 37, 0.286_658_32);
    let fixture = IsoKappaFixture::new(data, y, &spec, LikelihoodSpec::gaussian_identity());
    assert_eq!(fixture.rho_dim, RHO.len());
    fixture.judge([("fitted", fixture.theta(|j| RHO[j], PSI))]).assert_agrees();
}

// ── The gradient at large ρ ──────────────────────────────────────────────

/// At both faces of the box (#2444).
#[test]
fn iso_kappa_rail_gradient_matches_fd_at_both_faces_2444() {
    let gaussian = LikelihoodSpec::gaussian_identity;
    for fixture in [
        matern_fixture(1, 80, gaussian()),
        LINE.fixture(80, gaussian()),
        LINE.fixture(80, binomial_logit()),
    ] {
        fixture.judge_rails(&[11.5, -11.5]).assert_agrees();
    }
}

/// Six e-folds past the box the differences still resolve every component, and all of them agree
/// (#2461). Not further: at ρ = 21 the evaluation noise begins to swallow slopes that have decayed
/// to their λ = ∞ face.
#[test]
fn iso_kappa_gradient_is_certified_six_e_folds_past_the_box_2461() {
    let gaussian = LikelihoodSpec::gaussian_identity;
    for fixture in [
        matern_fixture(1, 80, gaussian()),
        matern_fixture(2, 120, gaussian()),
        LINE.fixture(80, gaussian()),
    ] {
        let verdicts = fixture.judge_rails(&[15.0, 18.0]);
        verdicts.assert_agrees();
        assert!(verdicts.unresolved.is_empty(), "unresolved: {:#?}", verdicts.unresolved);
    }
}

/// The check can refuse: at `λ₁ = e^15` it accepts the ψ-gradient, and not one a percent off
/// (#2461).
#[test]
fn iso_kappa_duchon_psi_gradient_is_certified_at_a_saturated_rho_2461() {
    let fixture = LINE.fixture(80, LikelihoodSpec::gaussian_identity());
    let theta = fixture.theta(|j| if j == 1 { 15.0 } else { base_rho(j) }, 0.0);
    let mut criterion = fixture.criterion();
    let slope = criterion.evaluate(&theta).1[fixture.rho_dim];
    let measured = criterion.derivative(&theta, fixture.rho_dim);
    let judge = |slope: f64| measured.judge(slope, REL_TOL, ABS_FLOOR);
    assert_eq!(judge(slope), FdVerdict::Agree, "{slope:+.6e}: {}", measured.ladder_report());
    assert_ne!(judge(slope * (1.0 + 2.0 * REL_TOL)), FdVerdict::Agree, "{slope:+.6e}");
}

/// The criterion has a λ = ∞ face: at large ρ the steepest ρ-slope and the ψ-slope fall like
/// `e^{−ρ}`, each with one sign and one constant (#2450).
///
/// The certificate of an asymptote (#2348) asks whether `−e^ρ·∂V/∂ρ` is constant over its probes. A
/// `Normal(0, 3)` prior on ρ in the criterion once left ρ/9 there, so no coordinate was ever
/// certified. Whatever survives saturation, like that prior, a barrier or a floor, multiplies a
/// constant by up to e⁹ over this ladder.
#[test]
fn outer_gradient_at_large_rho_has_a_lambda_infinity_face_2450() {
    let fixture = matern_fixture(1, 80, LikelihoodSpec::gaussian_identity());
    let mut criterion = fixture.criterion();
    let constants = [21.0_f64, 24.0, 27.0, 30.0].map(|rho| {
        let slopes = criterion.evaluate(&fixture.theta(|_| rho, 0.0)).1;
        assert!(slopes.iter().all(|slope| slope.is_finite()), "rho = {rho}: {slopes}");
        let steepest = slopes.iter().take(fixture.rho_dim).fold(0.0, |a: f64, b| a.max(b.abs()));
        [steepest, slopes[fixture.rho_dim]].map(|slope| slope * rho.exp())
    });
    for coordinate in [0, 1] {
        let tail = constants.map(|at_rho| at_rho[coordinate]);
        let low = tail.into_iter().fold(f64::INFINITY, f64::min);
        let high = tail.into_iter().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            low * high > 0.0 && high - low <= 1e-2 * high.abs().max(low.abs()),
            "e^ρ times the slope is not one constant: {tail:?}"
        );
    }
}

/// The ψ = log κ a frozen single-Matérn fixture was built at, `−ln ℓ` for its frozen length scale ℓ
/// (#2901). The #2454 fixture's Matérn Grams keep all eleven eigenvalues resolved only near that ψ:
/// one to two fall inside the rounding band by ψ = 0, and those trials are refused.
fn frozen_matern_log_kappa(frozen: &TermCollectionSpec) -> f64 {
    let SmoothBasisSpec::Matern { spec, .. } = &frozen.smooth_terms[0].basis else {
        panic!("the fixture is a single Matérn term");
    };
    -spec.length_scale.resolved().expect("a frozen length scale").ln()
}

/// Under strong smoothing the outer ρ-gradient is that of the criterion, and the criterion has no
/// slope that never ends (#2454).
///
/// The gradient once read the penalties `S_k` themselves, while the inner solve, `log|H|` and the
/// value have the part of them that the reduced basis keeps. The difference is energy the value
/// never paid, times `λ_k`: an error that grows like λ, which is why it is compared at two λ and
/// not only bounded at one. And `log|S|₊` once counted ten directions where `H` carries eight, so
/// the criterion fell by one per unit of ρ for ever.
#[test]
fn a_strong_penalty_keeps_the_criterions_gradient_and_one_rank_2454() {
    use gam_solve::estimate::outer_eval_capture::{enable_rho_outer_audit, take_rho_outer_audit};

    let (data, y) = monotone_matern_data();
    let spec = matern_spec(2, 12, 12.0);
    let fixture = IsoKappaFixture::new(data, y, &spec, LikelihoodSpec::gaussian_identity());
    let mut criterion = fixture.criterion();
    let at = |rho: f64| fixture.theta(|_| rho, frozen_matern_log_kappa(&fixture.frozen));
    let step = 3e-4;
    let mut error = |rho: f64| {
        let theta = at(rho);
        let gradient = criterion.evaluate(&theta).1;
        let mut worst = 0.0_f64;
        for j in 0..fixture.rho_dim {
            let [above, below] = [step, -step].map(|offset| {
                let mut moved = theta.clone();
                moved[j] += offset;
                criterion.value(&moved)
            });
            worst = worst.max((gradient[j] - (above - below) / (2.0 * step)).abs());
        }
        worst
    };
    // λ grows by a factor of 8103 between the two.
    let (low, high) = (error(6.0), error(15.0));
    assert!(
        high <= 1e-4 && high <= 50.0 * low.max(1e-9),
        "the gradient's error is {low:e} at rho = 6 and {high:e} at rho = 15"
    );

    let mut previous: Option<(f64, f64)> = None;
    for rho in [6.0, 12.0, 18.0, 24.0] {
        enable_rho_outer_audit();
        criterion.evaluate(&at(rho));
        let audit = take_rho_outer_audit().expect("the audit is armed");
        let frame = audit.penalty_frame.expect("the assembly publishes its penalty");
        assert!(frame.penalized_rank > 0);
        assert_eq!(frame.logdet_rank, frame.penalized_rank, "at rho = {rho}");
        // All ρ move together, so log|S|₊ grows by exactly its rank.
        if let Some((from, value)) = previous {
            let (growth, rank) = ((frame.logdet_value - value) / (rho - from), frame.logdet_rank);
            let gap = (growth - rank as f64).abs();
            assert!(gap <= 1e-6 * rank as f64, "log|S| grows by {growth}, not by {rank}");
        }
        previous = Some((rho, frame.logdet_value));
    }
}

/// Where the criterion prices `½log|H|` from the Hessian's root, its ρ-gradient is the slope of its
/// own value (#2959).
///
/// Thirteen coefficients, an aliased constant, and ρ₁ = 17.2 on the line through a stalled search:
/// penalty 1 is railed at λ ≈ 2.95e7 beside a mode at σ ≈ 6.1e-8. A penalty trace formed from the
/// operator's eigenvectors put ∂V/∂ρ₁ at +2.6e-3, where it is −1.35e-5; read off the root's left
/// singular vectors it is right. From ρ₁ = 17.23 on, the softest curvature is inside its rounding
/// band and the trial is refused (#2765). The bar is four times what the differences at h and 2h
/// disagree by, and the rounding of the two values the finer one is made of.
#[test]
fn a_root_priced_rho_gradient_matches_its_value_2959() {
    let n = 48;
    let at = |i: usize| i as f64 / (n as f64 - 1.0);
    let data = Array2::from_shape_fn((n, 2), |(i, j)| if j == 0 { at(i) } else { (i % 4) as f64 });
    let y = Array1::from_shape_fn(n, |i| {
        0.5 + 1.5 * at(i) + 0.1 * ((i as f64 * 0.754_877_666_246_692_7).fract() - 0.5)
    });
    let mut spec = single_smooth_spec(SmoothBasisSpec::BSpline1D {
        feature_col: 0,
        spec: BSplineBasisSpec {
            degree: 3,
            penalty_order: 2,
            knotspec: BSplineKnotSpec::Generate { data_range: (0.0, 1.0), num_internal_knots: 4 },
            double_penalty: true,
            identifiability: BSplineIdentifiability::None,
            boundary: OneDimensionalBoundary::Open,
            boundary_conditions: BSplineBoundaryConditions::default(),
        },
    });
    spec.random_effect_terms.push(RandomEffectTermSpec::of_factor("grp", 1, true));
    let family = LikelihoodSpec::gaussian_identity();
    let mut fixture = IsoKappaFixture::new(data, y, &spec, family.clone());
    let options = FitOptions { max_iter: 40, ..FitOptions::default() };
    fixture.external_opts = external_opts_for_design(&family, &fixture.frozen_design, &options);
    let mut criterion = fixture.criterion();
    let mut at = |rho: f64| {
        criterion.evaluate(&array![-12.477798750586413, rho, -16.32224909783324])
    };
    let (value, gradient) = at(17.2);
    let slope = gradient[1];
    let step = 1.0e-3;
    let [near, far] =
        [step, 2.0 * step].map(|h| (at(17.2 + h).0 - at(17.2 - h).0) / (2.0 * h));
    let bar = 4.0 * (near - far).abs() + f64::EPSILON * value.abs() / step;
    assert!(bar < 1e-3 * near.abs(), "{near:.12e} (h) and {far:.12e} (2h) resolve no slope");
    assert!(
        (slope - near).abs() <= bar,
        "{slope:.12e} against differences of {near:.12e} (h) and {far:.12e} (2h), bar {bar:.1e}"
    );
}

// ── The search's own route ───────────────────────────────────────────────

/// A value trial computes no derivative and leaves none behind, and the gradient at an accepted
/// point is the slope of those values (#2735).
#[test]
fn spatial_value_trials_do_not_compute_or_cache_a_gradient_2735() {
    let fixture = LINE.fixture(80, LikelihoodSpec::binomial_probit());
    let IsoKappaCriterion { cache, evaluator, .. } = fixture.criterion();
    let mut context = SpatialJointContext {
        data: fixture.data.view(),
        rho_dim: fixture.rho_dim,
        kind: SpatialHyperKind::Isotropic,
        cache,
        evaluator,
    };
    const BOTH: OuterEvalOrder = OuterEvalOrder::ValueAndGradient;
    let at = |shift: f64| fixture.theta(|_| 0.0, 0.4 + shift);
    let value = |context: &mut SpatialJointContext<'_>, shift: f64| {
        let value = context.eval_full(&at(shift), OuterEvalOrder::Value, false).unwrap().0;
        assert!(value.is_finite());
        assert!(context.cache.memo.eval(&at(shift), BOTH).is_none(), "a value left a gradient");
        value
    };
    let trial = value(&mut context, 0.0);
    let (accepted, gradient, _) = context.eval_full(&at(0.0), BOTH, false).unwrap();
    assert!((trial - accepted).abs() < 1e-8 * (1.0 + trial.abs()));
    assert!(gradient.iter().any(|slope| slope.abs() > 1e-6));

    let h = 1e-4;
    let measured = (value(&mut context, h) - value(&mut context, -h)) / (2.0 * h);
    let slope = gradient[fixture.rho_dim];
    assert!((measured - slope).abs() < 1e-4 * (1.0 + slope.abs()), "{slope} against {measured}");
    let (again, repeated, _) = context.eval_full(&at(0.0), BOTH, false).unwrap();
    assert!((again - accepted).abs() < 1e-8 * (1.0 + accepted.abs()));
    assert!((&repeated - &gradient).iter().all(|gap| gap.abs() < 1e-6));
}

/// On the monotone Matérn fixture (#2895). While the design's tension block was amplified
/// truncation, the slope at the start was −14.08 against differences of +3.24.
#[test]
fn production_kappa_route_psi_gradient_matches_its_value_2895() {
    let (data, y) = monotone_matern_data();
    check_production_route(&data, &y, &LikelihoodSpec::gaussian_identity());
}

/// Under an estimated Gamma shape (#2817). The shape is frozen, as part of the criterion's
/// definition (#2363), and the ψ-gradient holds it fixed. While every new design took a new shape,
/// differences of the value carried `∂V/∂ν·dν/dψ`, and a search spent 1133 evaluations.
#[test]
fn production_kappa_route_psi_gradient_matches_its_value_under_an_estimated_gamma_shape_2817() {
    let (data, y) = curve(120, |i, x0, x1| {
        // A deterministic spread around the smooth log mean, so that the shape is finite.
        let spread = (0.45 * (2.3 * i as f64).sin()).exp();
        (0.8 * (3.0 * x0).sin() + 0.5 * x1).exp() * spread
    });
    check_production_route(&data, &y, &LikelihoodSpec::gamma_log());
}

/// The ψ-gradient at the start of `fit_term_collectionwith_spatial_length_scale_optimization`, by
/// the calls it makes itself, against its own values.
///
/// The reference is a Richardson extrapolation of central differences at h and 2h. The bar is four
/// times its disagreement with the one at 2h and 4h, plus 1e-9 of the slope for a disagreement that
/// is small by coincidence. The negated slope has to fail it, which decides something only where
/// the differences resolve the slope.
fn check_production_route(data: &Array2<f64>, y: &Array1<f64>, family: &LikelihoodSpec) {
    let (weights, offset) = (Array1::ones(y.len()), Array1::zeros(y.len()));
    let options = FitOptions { max_iter: 40, ..FitOptions::default() };
    let kappa_options = SpatialLengthScaleOptimizationOptions {
        max_outer_iter: 16,
        rel_tol: 1e-5,
        ..SpatialLengthScaleOptimizationOptions::default()
    };
    let incumbent = spatial_kappa_incumbent(
        data.view(),
        y.view(),
        weights.view(),
        offset.view(),
        &matern_spec(2, 12, 12.0),
        family,
        &options,
        &kappa_options,
        None,
    );
    let SpatialKappaIncumbent::Joint { resolvedspec, best, spatial_terms } = incumbent.unwrap()
    else {
        panic!("the Matérn term has a searched length scale");
    };
    let seed = exact_joint_spatial_seed(data.view(), &resolvedspec, &best, family, &spatial_terms)
        .unwrap();
    let psi = seed.rho_dim;
    assert_eq!(seed.theta0.len(), psi + 1, "one isotropic coordinate");
    let inputs = exact_joint_spatial_inputs(
        seed.kind.label(),
        y.view(),
        weights.view(),
        offset.view(),
        &best.design,
        &seed.family,
        &options,
    )
    .unwrap();
    let mut route = prepare_exact_joint_spatial_route(
        seed.kind,
        data.view(),
        inputs.response(y.view()),
        weights.view(),
        inputs.offset.view(),
        &inputs.external_opts,
        &resolvedspec,
        &best.design,
        &spatial_terms,
        &seed.dims_per_term,
        &seed.theta0,
        &seed.lower,
        &seed.upper,
        seed.rho_dim,
    )
    .unwrap();
    let hessian = route.analytic_outer_hessian_available;
    let order = OuterEvalOrder::ValueAndGradient;
    let slope = route.ctx.eval_full(&seed.theta0, order, hessian).unwrap().1[psi];
    let mut value = |shift: f64| {
        let mut theta = seed.theta0.clone();
        theta[psi] += shift;
        route.ctx.eval_cost(&theta).unwrap_or_else(|e| panic!("value at {theta}: {e:?}"))
    };
    let central = [1e-3, 2e-3, 4e-3].map(|h| (value(h) - value(-h)) / (2.0 * h));
    let [reference, coarse] = [0_usize, 1].map(|k| (4.0 * central[k] - central[k + 1]) / 3.0);
    let bar = 4.0 * (reference - coarse).abs() + 1.0e-9 * slope.abs().max(reference.abs());
    assert!(reference.abs() > bar, "{central:?} do not resolve the slope");
    let gap = (slope - reference).abs();
    assert!(gap <= bar, "{slope:+.10e} against {reference:+.10e} ± {bar:.1e}");
    assert!((-slope - reference).abs() > bar, "the negated slope {:+.10e} passes too", -slope);
}

// ── The pieces of the gradient ───────────────────────────────────────────

/// `∂X/∂ψ` and every `∂S_k/∂ψ` against differences of the design and the penalties the search's own
/// realizer rebuilds at `ψ ± h` (#979). A gradient check says that a piece is wrong, this one
/// which. The ladder's own error counts against the derivative: within the bar means within it of
/// the truth. A penalty that the length scale leaves alone has to stand still to the last bit.
///
/// Power 2, not 9: with `2p ≥ d` the kernel takes the partial-fraction expansion, which at power 9
/// cancels catastrophically, so its penalties are not smooth in ψ and there is nothing to
/// difference.
#[test]
fn duchon_hybrid_psi_components_match_fd_linear_power2_3d() {
    fn norm<D: ndarray::Dimension>(a: &ndarray::Array<f64, D>) -> f64 {
        a.iter().map(|v| v * v).sum::<f64>().sqrt()
    }
    let n = 240;
    let kernel = Duchon { dims: 3, power: 2.0, ..LINE };
    let fixture = kernel.fixture(n, LikelihoodSpec::gaussian_identity());
    let mut cache = fixture.criterion().cache;
    let at = |psi: f64| fixture.theta(|_| 0.0, psi);
    cache.ensure_theta(&at(0.0)).unwrap();
    let blocks = crate::spatial_psi_bridge::build_block_spatial_psi_derivatives(
        fixture.data.view(),
        cache.spec(),
        cache.design(),
    );
    let blocks = blocks.unwrap().expect("the term has a length scale");
    assert_eq!(blocks.len(), 1);
    let block = &blocks[0];
    let operator = block.implicit_operator.as_ref().expect("the length scale moves the design");
    let first = PsiDerivative::First(block.implicit_axis);
    let design = operator.matrix(first).unwrap();
    let p = cache.design().design.ncols();
    assert_eq!(design.dim(), (n, p));

    // The criterion never forms ∂X/∂ψ: it takes the operator's products.
    let u = Array1::from_shape_fn(p, |j| (0.731 * j as f64 + 0.2).sin());
    let v = Array1::from_shape_fn(n, |i| (0.377 * i as f64 - 0.1).cos());
    let (forward, transpose) = (design.dot(&u), design.t().dot(&v));
    let gap = norm(&(operator.forward(first, &u.view()).unwrap() - &forward));
    assert!(gap < 1e-10 * norm(&forward), "forward: {gap:e}");
    let gap = norm(&(operator.transpose(first, &v.view()).unwrap() - &transpose));
    assert!(gap < 1e-10 * norm(&transpose), "transpose: {gap:e}");
    let gap = norm(&(operator.row_chunk(first, 0..n).unwrap() - &design));
    assert!(gap < 1e-10 * norm(&design), "row_chunk: {gap:e}");

    let mut derivatives = vec![design];
    derivatives.extend(block.penalties.iter().map(|(_, component)| component.whole().matrix));
    assert!(derivatives[1..].iter().any(|s| norm(s) > 0.0), "the length scale moves a penalty");
    let mut realize = |psi: f64| -> Vec<Array2<f64>> {
        cache.ensure_theta(&at(psi)).unwrap();
        let design = cache.design();
        let penalty = |k: usize| design.penalties[k].to_penalty_matrix(p).to_dense();
        let mut pieces = vec![design.design.to_dense()];
        pieces.extend(block.penalties.iter().map(|(k, _)| penalty(*k)));
        pieces
    };
    let config = RiddersConfig::default();
    let mut ladder = Vec::new();
    for rung in 0..config.rungs {
        let h = config.initial_step / config.shrink.powi(rung as i32);
        let (above, below) = (realize(h), realize(-h));
        let slopes = above.iter().zip(&below).map(|(above, below)| (above - below) / (2.0 * h));
        ladder.push(slopes.collect::<Vec<_>>());
    }
    for (index, derivative) in derivatives.iter().enumerate() {
        let mut squares = [0.0_f64; 3];
        for (entry, &analytic) in derivative.indexed_iter() {
            let mut rungs = ladder.iter().map(|slopes| slopes[index][entry]);
            let next = |_| rungs.next().expect("one difference per rung");
            let measured = ridders_from_stencil(next, config, StencilErrorPowers::Even);
            for (sum, part) in squares.iter_mut().zip([
                analytic - measured.value,
                measured.uncertainty,
                measured.value,
            ]) {
                *sum += part * part;
            }
        }
        let [gap, uncertainty, size] = squares.map(f64::sqrt);
        assert!(
            gap + uncertainty <= 1e-4 * size,
            "piece {index}, of size {size:.3e} by differences and {:.3e} here, is off by {gap:.3e} \
             ± {uncertainty:.3e}",
            norm(derivative)
        );
    }
}
}
