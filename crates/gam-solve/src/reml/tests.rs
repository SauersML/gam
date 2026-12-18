//! The criterion of a whole fit: its derivatives through the inner solve, the limits it has at the
//! ends of a smoothing parameter's range, its refusals and its replays.

use super::outer_eval::SkewedDirections;
use super::reml_outer_engine::EvalMode;
use super::{
    BundleRows, DirectionalHyperParam, HyperDesignDerivative, HyperPenaltyDerivative,
    PenaltyDerivativeComponent, RemlConfig, RemlState,
};
use crate::estimate::{EstimationError, PenaltySpec};
use crate::pirls::LinearInequalityConstraints;
use crate::rho_optimizer::OuterEvalOrder;
use gam_problem::{
    BetaLogisticState, GlmLikelihoodSpec, InverseLink, LikelihoodSpec, ResponseFamily, StandardLink,
};
use ndarray::{Array1, Array2, Axis, array, s};
use std::sync::Arc;
use std::sync::atomic::Ordering;

fn standard_spec(response: ResponseFamily, link: StandardLink) -> GlmLikelihoodSpec {
    GlmLikelihoodSpec::canonical(LikelihoodSpec::new(response, InverseLink::Standard(link)))
}

pub(crate) fn binomial_logit_glm_spec() -> GlmLikelihoodSpec {
    standard_spec(ResponseFamily::Binomial, StandardLink::Logit)
}

pub(crate) fn gaussian_identity_glm_spec() -> GlmLikelihoodSpec {
    standard_spec(ResponseFamily::Gaussian, StandardLink::Identity)
}

/// The criterion's state for one penalized design without an offset.
fn build_state<'a>(
    y: &'a Array1<f64>,
    w: &'a Array1<f64>,
    x: &Array2<f64>,
    penalties: &[Array2<f64>],
    cfg: &'a RemlConfig,
    constraints: Option<LinearInequalityConstraints>,
) -> RemlState<'a> {
    let p = x.ncols();
    let offset = Array1::<f64>::zeros(y.len());
    let specs: Vec<_> = penalties.iter().cloned().map(PenaltySpec::Dense).collect();
    let null_dims = vec![1; specs.len()];
    let canonical =
        gam_terms::construction::canonicalize_penalty_specs(&specs, &null_dims, p, "test")
            .expect("canonical penalties");
    RemlState::new(
        y.view(),
        x.clone(),
        w.view(),
        offset.view(),
        canonical,
        cfg.clone(),
        constraints,
    )
    .expect("a state")
}

pub(crate) fn build_logit_state<'a>(
    y: &'a Array1<f64>,
    w: &'a Array1<f64>,
    x: &Array2<f64>,
    s: &Array2<f64>,
    cfg: &'a RemlConfig,
) -> RemlState<'a> {
    build_state(y, w, x, std::slice::from_ref(s), cfg, None)
}

pub(crate) fn logit_reset_fixture() -> (Array1<f64>, Array1<f64>, Array2<f64>, Array2<f64>) {
    let y = array![0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0];
    let w = Array1::<f64>::ones(y.len());
    let x = array![
        [1.0, -1.0, 0.2],
        [1.0, -0.5, -0.4],
        [1.0, 0.0, 0.7],
        [1.0, 0.4, -0.3],
        [1.0, 0.9, 0.1],
        [1.0, 1.3, -0.6],
        [1.0, -0.8, 0.5],
        [1.0, 0.6, 0.9],
    ];
    let s0 = array![[0.0, 0.0, 0.0], [0.0, 1.1, 0.15], [0.0, 0.15, 0.8]];
    (y, w, x, s0)
}

/// Rows and a penalty that the Jeffreys term moves visibly.
fn firth_fixture() -> (Array1<f64>, Array1<f64>, Array2<f64>, Array2<f64>) {
    let y = array![0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0];
    let w = Array1::<f64>::ones(y.len());
    let x = array![
        [1.0, -1.0, 0.3],
        [1.0, -0.7, -0.2],
        [1.0, -0.3, 0.4],
        [1.0, 0.0, -0.5],
        [1.0, 0.2, 0.6],
        [1.0, 0.6, -0.4],
        [1.0, 0.9, 0.2],
        [1.0, 1.3, -0.1],
    ];
    let s0 = array![[0.0, 0.0, 0.0], [0.0, 1.2, 0.1], [0.0, 0.1, 0.7]];
    (y, w, x, s0)
}

fn inner_solves(state: &RemlState<'_>) -> u64 {
    state.arena.inner_pirls_solve_count.load(Ordering::Relaxed)
}

// Derivatives.

/// Rows whose design moves along two axes and bends along the first,
/// `X(ψ) = X₀ + ψ₁X₁ + ψ₂X₂ + (ψ₁ψ₂ + ψ₁²/2)X₁₂`, under one penalty that moves the same way.
struct MovingDesign {
    y: Array1<f64>,
    w: Array1<f64>,
    /// `X₀, X₁, X₂, X₁₂`.
    design: [Array2<f64>; 4],
    /// `S₀, S₁, S₂, S₁₂`.
    penalty: [Array2<f64>; 4],
    cfg: RemlConfig,
    constraints: Option<LinearInequalityConstraints>,
}

impl MovingDesign {
    fn new(
        likelihood: GlmLikelihoodSpec,
        firth: bool,
        constraints: Option<LinearInequalityConstraints>,
    ) -> Self {
        let n = 12;
        let row = |i: usize| i as f64 / (n - 1) as f64 * 2.0 - 1.0;
        let columns =
            |f: &dyn Fn(f64) -> [f64; 3]| Array2::from_shape_fn((n, 3), |(i, j)| f(row(i))[j]);
        let ones = [2, 4, 5, 7, 9, 10, 11];
        Self {
            y: Array1::from_shape_fn(n, |i| f64::from(u8::from(ones.contains(&i)))),
            w: Array1::from_shape_fn(n, |i| [1.0, 2.0, 0.5][i % 3]),
            design: [
                columns(&|t| [1.0, t, (3.0 * t).sin()]),
                columns(&|t| [0.0, 0.3 * t * t, 0.4 * t * (3.0 * t).cos()]),
                columns(&|t| [0.0, 0.2 * (2.0 * t).cos(), -0.3 * t]),
                columns(&|t| [0.0, 0.25 * t, 0.35 * (t - 0.2)]),
            ],
            penalty: [
                array![[0.0, 0.0, 0.0], [0.0, 1.1, 0.2], [0.0, 0.2, 0.8]],
                array![[0.0, 0.0, 0.0], [0.0, 0.3, -0.1], [0.0, -0.1, 0.2]],
                array![[0.0, 0.0, 0.0], [0.0, -0.2, 0.1], [0.0, 0.1, 0.4]],
                array![[0.0, 0.0, 0.0], [0.0, 0.2, 0.05], [0.0, 0.05, -0.1]],
            ],
            cfg: RemlConfig::external(likelihood, 1e-12, firth).with_max_iterations(500),
            constraints,
        }
    }

    /// The criterion's state at `(ρ, ψ₁, ψ₂)` and its two design directions there.
    fn state(&self, [_, psi_1, psi_2]: [f64; 3]) -> (RemlState<'_>, [DirectionalHyperParam; 2]) {
        let bend = psi_1 * psi_2 + 0.5 * psi_1 * psi_1;
        let at = |parts: &[Array2<f64>; 4]| {
            &parts[0] + &(&parts[1] * psi_1) + &(&parts[2] * psi_2) + &(&parts[3] * bend)
        };
        let direction = |axis: usize, bend_rate: f64| {
            let first = |parts: &[Array2<f64>; 4]| &parts[1 + axis] + &(&parts[3] * bend_rate);
            let second = |parts: &[Array2<f64>; 4]| {
                vec![Some(parts[3].clone()), (axis == 0).then(|| parts[3].clone())]
            };
            let of_penalty = |matrix: Array2<f64>| PenaltyDerivativeComponent {
                penalty_index: 0,
                matrix: HyperPenaltyDerivative::from(matrix),
            };
            let bends: Vec<_> =
                second(&self.penalty).into_iter().map(|matrix| matrix.map(of_penalty)).collect();
            DirectionalHyperParam {
                design: HyperDesignDerivative::from(first(&self.design)),
                penalties: vec![of_penalty(first(&self.penalty))],
                design_second: second(&self.design)
                    .into_iter()
                    .map(|matrix| matrix.map(HyperDesignDerivative::from))
                    .collect(),
                penalties_second: Arc::new(move |j| Ok(bends[j].iter().cloned().collect())),
            }
        };
        let state = build_state(
            &self.y,
            &self.w,
            &at(&self.design),
            &[at(&self.penalty)],
            &self.cfg,
            self.constraints.clone(),
        );
        (state, [direction(0, psi_1 + psi_2), direction(1, psi_1)])
    }

    /// Cost, gradient and Hessian of the criterion in `(ρ, ψ₁, ψ₂)`.
    fn criterion(
        &self,
        theta: [f64; 3],
        mode: EvalMode,
    ) -> (f64, Array1<f64>, Option<Array2<f64>>) {
        let (state, hyper_dirs) = self.state(theta);
        let result = state
            .evaluate_unified_with_psi_ext(
                &array![theta[0]],
                &Array1::from_iter(theta),
                mode,
                &hyper_dirs,
            )
            .expect("criterion");
        (result.cost, result.gradient.expect("gradient"), result.hessian)
    }

    fn assert_derivatives_match_central_differences(&self, label: &str) {
        let (theta, h) = ([0.4, 0.3, -0.2], 1e-4);
        let (_, gradient, hessian) = self.criterion(theta, EvalMode::ValueGradientHessian);
        let hessian = hessian.expect("the criterion has an outer Hessian");
        let (_, first_order, _) = self.criterion(theta, EvalMode::ValueAndGradient);
        for (j, (&found, &expected)) in first_order.iter().zip(&gradient).enumerate() {
            assert!(
                (found - expected).abs() <= 1e-8 * (1.0 + expected.abs()),
                "{label}: gradient[{j}] = {found:.12e} without a Hessian, {expected:.12e} with one"
            );
        }
        for j in 0..3 {
            let shifted = |step: f64| {
                let mut at = theta;
                at[j] += step;
                self.criterion(at, EvalMode::ValueAndGradient)
            };
            let (cost_plus, gradient_plus, _) = shifted(h);
            let (cost_minus, gradient_minus, _) = shifted(-h);
            let slope = (cost_plus - cost_minus) / (2.0 * h);
            assert!(
                (gradient[j] - slope).abs() <= 1e-6 * (1.0 + slope.abs()),
                "{label}: gradient[{j}] = {:.10e}, central difference {slope:.10e}",
                gradient[j]
            );
            for i in 0..3 {
                let curvature = (gradient_plus[i] - gradient_minus[i]) / (2.0 * h);
                assert!(
                    (hessian[[i, j]] - curvature).abs() <= 1e-5 * (1.0 + curvature.abs()),
                    "{label}: hessian[{i},{j}] = {:.10e}, central difference {curvature:.10e}",
                    hessian[[i, j]]
                );
            }
        }
    }
}

/// The penalty leaves the intercept free, and the curvature of a likelihood that is not Gaussian
/// moves with the mode and reaches that column too: the traces must be those of the determinant the
/// value takes (#901). A Gaussian fit profiles its scale instead.
#[test]
fn moving_design_derivatives_match_central_differences() {
    MovingDesign::new(gaussian_identity_glm_spec(), false, None)
        .assert_derivatives_match_central_differences("Gaussian");
    MovingDesign::new(binomial_logit_glm_spec(), false, None)
        .assert_derivatives_match_central_differences("logit");
}

/// The whole Firth criterion, its Laplace remainder included, has a Hessian over the smoothing and
/// the design-moving coordinates together (#4628). The solver's working response carries the
/// Jeffreys score `∂Φ/∂η`; read as the likelihood's, it would be priced twice along the design.
#[test]
fn firth_moving_design_derivatives_match_central_differences() {
    for link in [StandardLink::Logit, StandardLink::Probit, StandardLink::CLogLog] {
        MovingDesign::new(standard_spec(ResponseFamily::Binomial, link), true, None)
            .assert_derivatives_match_central_differences(&format!("Firth {link:?}"));
    }
}

/// The criterion of a link with a shape is priced on the expected weight, while its mode moves by
/// the observed one, and both follow the design.
#[test]
fn learned_link_moving_design_derivatives_match_central_differences() {
    let shape = BetaLogisticState::at(0.4, -0.3);
    let likelihood = GlmLikelihoodSpec::canonical(LikelihoodSpec::new(
        ResponseFamily::Binomial,
        InverseLink::BetaLogistic(shape),
    ));
    MovingDesign::new(likelihood, false, None)
        .assert_derivatives_match_central_differences("beta-logistic link");
}

/// A declared constraint, slack or active, keeps the mode, Hessian, constraint rows and ψ
/// coordinates in one coefficient basis, whether or not the evaluation carries a Hessian.
#[test]
fn constrained_moving_design_derivatives_match_central_differences() {
    for (bound, label) in [(-40.0, "slack bound"), (2.5, "active bound")] {
        let constraint =
            LinearInequalityConstraints { a: array![[0.0, 1.0, 0.0]], b: array![bound] };
        MovingDesign::new(binomial_logit_glm_spec(), false, Some(constraint))
            .assert_derivatives_match_central_differences(label);
    }
}

/// The Hessian over two smoothing parameters is the slope of the gradient. Every link but the logit
/// takes the fourth derivative of its observed weight from the Bernoulli log jet (#3203): without
/// it an entry is off by 1e-4 or more, and with it by less than 4e-8. In the last design a column
/// is twice another, and the Jeffreys term has a direction less than there are coefficients.
#[test]
fn the_firth_outer_hessian_is_the_slope_of_its_gradient_3203() {
    let (y, w, x, s0) = firth_fixture();
    let s1 = array![[0.0, 0.0, 0.0], [0.0, 0.4, -0.05], [0.0, -0.05, 0.9]];
    let repeated = x.dot(&array![[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 2.0], [0.0, 0.0, 1.0, 0.0]]);
    let widened = |s: &Array2<f64>, own: f64| {
        let mut wide = Array2::<f64>::zeros((4, 4));
        wide.slice_mut(s![..3, ..3]).assign(s);
        wide[[3, 3]] = own;
        wide
    };
    let wide = [widened(&s0, 0.5), widened(&s1, 0.3)];
    let penalties = [s0, s1];
    for (link, x, penalties, tolerance) in [
        (StandardLink::Logit, &x, &penalties, 2.0e-3),
        (StandardLink::Probit, &x, &penalties, 1.0e-6),
        (StandardLink::CLogLog, &x, &penalties, 1.0e-6),
        (StandardLink::LogLog, &x, &penalties, 1.0e-6),
        (StandardLink::Cauchit, &x, &penalties, 1.0e-6),
        (StandardLink::Logit, &repeated, &wide, 2.0e-3),
    ] {
        let cfg = RemlConfig::external(standard_spec(ResponseFamily::Binomial, link), 1e-9, true)
            .with_max_iterations(500);
        let state = build_state(&y, &w, x, penalties, &cfg, None);
        let evaluate = |rho: &Array1<f64>, order| {
            state.compute_outer_eval_with_order(rho, order).expect("an evaluation")
        };
        let rho = array![0.15, -0.25];
        let hessian = evaluate(&rho, OuterEvalOrder::ValueGradientHessian)
            .hessian
            .expect("the criterion has an outer Hessian");
        let delta = 2.0e-5;
        for col in 0..2 {
            let gradient = |step: f64| {
                let mut at = rho.clone();
                at[col] += step;
                evaluate(&at, OuterEvalOrder::ValueAndGradient).gradient
            };
            let slopes = (gradient(delta) - gradient(-delta)) / (2.0 * delta);
            for (row, &slope) in slopes.iter().enumerate() {
                let found: f64 = hessian[[row, col]];
                assert!(
                    (slope - found).abs() < tolerance * slope.abs().max(found.abs()).max(1e-6),
                    "{link:?}, {} columns, ({row}, {col}): {found:.9e}, the slope is {slope:.9e}",
                    x.ncols()
                );
            }
        }
    }
}

/// gam#1821: the envelope identity behind the gradient holds only at the Firth mode. A line search
/// that compared candidates without the Jeffreys term ended at the ordinary mode, and the gradient
/// was off by percents. The rows are nearly separable, which keeps the two modes far apart.
#[test]
fn the_firth_gradient_is_the_slope_of_the_cost_through_the_inner_solve_1821() {
    let x = array![[1.0, -6.0], [1.0, 0.2], [1.0, 5.8]];
    let y = array![0.0, 0.0, 1.0];
    let w = Array1::<f64>::ones(3);
    let cfg = RemlConfig::external(binomial_logit_glm_spec(), 1e-12, true);
    let state = build_logit_state(&y, &w, &x, &Array2::eye(2), &cfg);
    let delta = 1e-4;
    for rho in [-0.6, -0.3, 0.0, 0.3, 0.6] {
        let gradient = state.compute_gradient(&array![rho]).expect("a gradient")[0];
        let cost = |at: f64| state.compute_cost(&array![at]).expect("a cost");
        let slope = (cost(rho + delta) - cost(rho - delta)) / (2.0 * delta);
        assert!(
            (slope - gradient).abs() < 1e-4 * slope.abs().max(1e-3),
            "at {rho}: gradient {gradient:.6e}, slope of the cost {slope:.6e}"
        );
    }
}

// The value.

/// gam#2305: a value alone, asked for along a moving design, takes off the energy of what its inner
/// solve left over, and nothing at the mode.
#[test]
fn a_value_along_a_moving_design_is_corrected_for_the_inner_residual_2305() {
    let (y, w, x, s0) = logit_reset_fixture();
    let cfg = RemlConfig::external(binomial_logit_glm_spec(), 1e-12, false);
    let state = build_logit_state(&y, &w, &x, &s0, &cfg);
    // Along a moving design no direction is integrated, so both values are Laplace's.
    state.set_skewed_directions(SkewedDirections::Deferred);
    let rho = array![0.2];
    for (residual, off_the_mode) in
        [(array![0.18_f64, -0.11, 0.07], true), (Array1::zeros(3), false)]
    {
        let mut bundle = state
            .prepare_eval_bundlewithkey(&rho, None, BundleRows::Observed)
            .expect("inner mode");
        let mut fit = bundle.pirls_result.as_ref().clone();
        fit.lastgradient_norm = residual.dot(&residual).sqrt();
        fit.penalized_gradient_transformed = residual;
        bundle.pirls_result = Arc::new(fit);
        let plain = state
            .evaluate_unified(&rho, &bundle, EvalMode::ValueOnly)
            .expect("the value at a mode")
            .cost;
        let moving = state
            .evaluate_unified_value_only_with_synthetic_ext_count(&rho, &bundle, 1)
            .expect("the value along a design");
        let energy = moving.ift_residual_energy.expect("the residual is handed over");
        assert_eq!(energy.abs() > 1e-10, off_the_mode, "the energy is {energy:e}");
        assert!(
            (moving.cost - (plain - energy)).abs() <= 1e-12 * (1.0 + plain.abs()),
            "{:.12e} is not {plain:.12e} less {energy:.12e}",
            moving.cost
        );
    }
}

/// The profiled Gaussian criterion does not see a part of the response that the offset or an
/// unpenalized column explains, however large it is.
#[test]
fn a_response_shift_the_model_explains_leaves_the_gaussian_criterion_unchanged() {
    for n in [60, 100_000] {
        check_a_response_shift_the_model_explains(n);
    }
}

fn check_a_response_shift_the_model_explains(n: usize) {
    let waves = 8;
    let at = |row: usize| (row as f64 + 0.5) / n as f64;
    let x = Array2::from_shape_fn((n, 2 + waves), |(row, col)| match col {
        0 => 1.0,
        1 => at(row) - 0.5,
        wave => (wave as f64 * std::f64::consts::PI * at(row)).cos(),
    });
    let root = Array2::from_shape_fn((waves, 2 + waves), |(row, col)| {
        if col == row + 2 { (col * col) as f64 } else { 0.0 }
    });
    let y = Array1::from_shape_fn(n, |row| {
        (6.0 * at(row)).sin() + 0.1 * ((row * 7919 % 101) as f64 / 50.0 - 1.0)
    });
    let shift = x.column(1).mapv(|value| 1.0e5 * value);
    let none = Array1::<f64>::zeros(n);
    let w = Array1::<f64>::ones(n);
    let cfg = RemlConfig::external(gaussian_identity_glm_spec(), 1e-12, false);
    let criterion = |y: &Array1<f64>, offset: &Array1<f64>, rho: f64| {
        let p = x.ncols();
        let penalty = gam_terms::construction::CanonicalPenalty::from_dense_root(root.clone(), p);
        let state = RemlState::new(
            y.view(),
            x.clone(),
            w.view(),
            offset.view(),
            vec![penalty],
            cfg.clone(),
            None,
        )
        .expect("state");
        let rho = array![rho];
        // From the products, as the search does, then over the rows. The other way round the
        // search would be served the bundle made from the rows.
        [state.obtain_outer_eval_bundle(&rho), state.obtain_eval_bundle(&rho)].map(|bundle| {
            let mode = super::reml_outer_engine::EvalMode::ValueAndGradient;
            let bundle = bundle.expect("inner mode");
            let result = state.evaluate_unified(&rho, &bundle, mode).expect("criterion");
            (result.cost, result.gradient.expect("gradient")[0])
        })
    };
    let shifted = &y + &shift;
    // `V` holds `n/2·log D_p`.
    let tolerance = 1.0e-6 * (n as f64 / 60.0);
    for rho in [-8.0, -3.0, 2.0] {
        let [_, (value, slope)] = criterion(&y, &none, rho);
        for (carrier, y, offset) in [
            ("no shift", &y, &none),
            ("offset", &shifted, &shift),
            ("unpenalized column", &shifted, &none),
        ] {
            for (route, (other, other_slope)) in
                ["products", "rows"].into_iter().zip(criterion(y, offset, rho))
            {
                assert!(
                    (value - other).abs() <= tolerance
                        && (slope - other_slope).abs() <= tolerance,
                    "n={n}, {carrier}, {route}, rho={rho}: V {value:.12e} became {other:.12e}, \
                     V' {slope:.12e} became {other_slope:.12e}"
                );
            }
        }
    }
}

#[test]
fn every_firth_link_prices_the_laplace_remainder() {
    let (y, w, x, s0) = firth_fixture();
    let rho = array![0.15];
    for link in [StandardLink::Logit, StandardLink::Probit, StandardLink::CLogLog] {
        let cfg = RemlConfig::external(standard_spec(ResponseFamily::Binomial, link), 1e-9, true)
            .with_max_iterations(500);
        let state = build_logit_state(&y, &w, &x, &s0, &cfg);
        let bundle = state.obtain_eval_bundle(&rho).expect("Firth bundle");
        let remainder = state
            .build_assembly(&rho, &bundle, EvalMode::ValueOnly, false)
            .expect("Firth assembly")
            .solution
            .firth
            .and_then(|term| term.laplace)
            .expect("a Firth criterion carries its Laplace remainder")
            .value();
        assert!(remainder.abs() > 1e-12, "{link:?}: remainder {remainder}");

        // The certificate reads `total` less the parts as the inner solve's error, which
        // the remainder is no share of.
        crate::estimate::outer_eval_capture::enable_rho_outer_audit();
        state
            .compute_outer_eval_with_order(&rho, OuterEvalOrder::ValueAndGradient)
            .expect("Firth gradient");
        let part = crate::estimate::outer_eval_capture::take_rho_outer_audit()
            .expect("the audit was armed")
            .parts[0];
        let parts = part.fixed_beta + part.logdet_h + part.logdet_s;
        assert!(
            (part.total - parts).abs() <= 1e-12 * (1.0 + part.total.abs()),
            "{link:?}: gradient {} but its parts sum to {parts}",
            part.total
        );
    }
}

/// #893: with a fixed dispersion a prior weight of three is a row given three times. Every term is
/// a sum over the rows, so the value and the gradient differ by the order of summation only.
#[test]
fn a_prior_weight_is_a_repeated_row_893() {
    let (n, times) = (200usize, 3usize);
    let at = |row: usize| row as f64 / (n - 1) as f64;
    let x = Array2::from_shape_fn((n, 8), |(row, col)| {
        let turn = (col / 2) as f64 * std::f64::consts::TAU * at(row);
        match col {
            0 => 1.0,
            1 => at(row),
            _ if col % 2 == 0 => turn.sin(),
            _ => turn.cos(),
        }
    });
    // Counts near their mean.
    let y = Array1::from_shape_fn(n, |row| {
        let mean = (0.3 + 0.9 * (1.4 * (at(row) - 0.5)).sin()).exp();
        (mean + 0.5 * (row as f64 * 2.399_963).sin()).round().max(0.0)
    });
    let mut s = Array2::<f64>::eye(8);
    s[[0, 0]] = 0.0;
    let rows: Vec<usize> = (0..times * n).map(|row| row % n).collect();
    let (x_repeated, y_repeated) = (x.select(Axis(0), &rows), y.select(Axis(0), &rows));
    let (thrice, once) = (Array1::from_elem(n, times as f64), Array1::ones(times * n));

    let poisson = standard_spec(ResponseFamily::Poisson, StandardLink::Log);
    let cfg = RemlConfig::external(poisson, 1e-10, false);
    let weighted = build_logit_state(&y, &thrice, &x, &s, &cfg);
    let repeated = build_logit_state(&y_repeated, &once, &x_repeated, &s, &cfg);
    for rho in [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0] {
        let at = |state: &RemlState<'_>| {
            let rho = array![rho];
            let cost = state.compute_cost(&rho).expect("a cost");
            [cost, state.compute_gradient(&rho).expect("a gradient")[0]]
        };
        for (weighted, repeated) in at(&weighted).into_iter().zip(at(&repeated)) {
            assert!(
                (weighted - repeated).abs() <= 1e-9 * (1.0 + weighted.abs()),
                "at {rho}: {weighted:.12e} with a weight, {repeated:.12e} with repeated rows"
            );
        }
    }
}

/// gam#2457: a value-only probe and a derivative-bearing evaluation at one ρ price one criterion,
/// however strong the penalty.
#[test]
fn every_evaluation_order_prices_one_criterion_2457() {
    let (y, w, x, s0) = logit_reset_fixture();
    let cfg = RemlConfig::external(binomial_logit_glm_spec(), 1e-12, false)
        .with_max_iterations(500);
    let state = build_logit_state(&y, &w, &x, &s0, &cfg);
    for rho in [-8.0, 0.0, 14.0, 26.0] {
        let rho = array![rho];
        let bundle = state.obtain_eval_bundle(&rho).expect("inner mode");
        let cost =
            |mode| state.evaluate_unified(&rho, &bundle, mode).expect("criterion").cost;
        let value = cost(EvalMode::ValueOnly);
        for mode in [EvalMode::ValueAndGradient, EvalMode::ValueGradientHessian] {
            let other = cost(mode);
            assert!(
                (value - other).abs()
                    <= crate::rho_optimizer::outer_value_agreement_bound(value, other),
                "rho={rho}: value-only {value:.16e}, {mode:?} {other:.16e}"
            );
        }
    }
}

/// #3507: the Firth criterion is bounded in ρ, also where its mode forks.
///
/// A separated step on a design that is symmetric under `x ↦ 1 − x`, with cubic splines and second
/// differences of rank `r = 3`: below about −9.3 the symmetric stationary point is no minimum, and
/// the smallest eigenvalue of the Firth curvature passes zero at the fork. A criterion with the
/// determinant of that curvature was 5.3e3 at −9.25 and 34.9 at −20. This one takes the determinant
/// of `H₀ = XᵀWX + S_λ`, which is positive definite throughout. So
/// - it is finite everywhere;
/// - towards λ → 0 the mode has a limit, and all but `−½log|S_λ|₊` is `O(λ)`: the slope tends to
///   `−r/2` and the value to +∞;
/// - towards λ → ∞ the two determinants cancel and the value is flat, with a slope of `O(1/λ)`.
///
/// At ±20 the corrections are 2e-5 and 2e-9; the band of 1e-2 leaves room for the inner solve.
#[test]
fn the_firth_criterion_is_bounded_across_the_fork_of_its_mode_3507() {
    use gam_terms::basis::{BasisOptions, Dense, KnotSource, create_basis};
    let n = 64usize;
    let at = Array1::from_shape_fn(n, |i| i as f64 / (n - 1) as f64);
    let y = at.mapv(|x| if x > 0.5 { 1.0 } else { 0.0 });
    let w = Array1::<f64>::ones(n);
    let knots = array![0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0];
    let knots = KnotSource::Provided(knots.view());
    let (x, _) =
        create_basis::<Dense>(at.view(), knots, 3, BasisOptions::value()).expect("five splines");
    let differences = array![
        [1.0, -2.0, 1.0, 0.0, 0.0],
        [0.0, 1.0, -2.0, 1.0, 0.0],
        [0.0, 0.0, 1.0, -2.0, 1.0],
    ];
    let s = differences.t().dot(&differences);
    let cfg = RemlConfig::external(binomial_logit_glm_spec(), 1e-9, true).with_max_iterations(500);
    let state = build_logit_state(&y, &w, &x, &s, &cfg);

    // Both ends, and quarter steps through the fork.
    let scan = [
        -20.0, -16.0, -12.0, -10.0, -9.75, -9.5, -9.25, -9.0, -8.75, -8.5, -8.0, -6.0, -4.0, -2.0,
        0.0, 4.0, 8.0, 12.0, 16.0, 20.0,
    ]
    .map(|rho| {
        let rho = array![rho];
        let cost = state.compute_cost(&rho).unwrap_or_else(|e| panic!("cost at {rho}: {e}"));
        let slope = state.compute_gradient(&rho).unwrap_or_else(|e| panic!("slope at {rho}: {e}"));
        (rho[0], cost, slope[0])
    });
    assert!(scan.iter().all(|(_, cost, slope)| cost.is_finite() && slope.is_finite()), "{scan:?}");
    let half_rank = 1.5;
    let band = 1e-2 * half_rank;
    let (_, highest, falling) = scan[0];
    assert!((falling + half_rank).abs() <= band, "the lower end does not fall at −r/2: {scan:?}");
    assert!(
        scan[1..].iter().all(|(_, cost, _)| *cost < highest),
        "a value inside is above that at the lower end: {scan:?}"
    );
    let [(before, near, _), (last, end, flat)] = [scan[scan.len() - 2], scan[scan.len() - 1]];
    assert!(flat.abs() <= band, "the slope at the upper end is not flat: {scan:?}");
    assert!((end - near).abs() <= band * (last - before), "the value still moves: {scan:?}");
}

// Refusals and replays.

/// A rho whose inner solve is refused is refused by that solve's own error on
/// every outer route, so the reason reaches whoever reports the fit.
#[test]
fn a_refused_inner_solve_names_itself_on_every_outer_route() {
    let (y, w, x, s0) = logit_reset_fixture();
    // One step would be enough: the polish after the loop takes it to the mode.
    let cfg =
        RemlConfig::external(binomial_logit_glm_spec(), 1e-10, false).with_max_iterations(0);
    let state = build_logit_state(&y, &w, &x, &s0, &cfg);
    let rho = array![0.0];
    let named = |route: &str, cost: Result<f64, EstimationError>| {
        assert!(
            matches!(cost, Err(EstimationError::PirlsDidNotConverge { .. })),
            "{route} gave {cost:?}"
        );
    };
    named("the value", state.compute_cost(&rho));
    for order in [
        OuterEvalOrder::Value,
        OuterEvalOrder::ValueAndGradient,
        OuterEvalOrder::ValueGradientHessian,
    ] {
        let eval = state.compute_outer_eval_with_order(&rho, order);
        named(&format!("{order:?}"), eval.map(|eval| eval.cost));
    }
}

/// #4595: the certificate evaluates the last ρ again after a reset of the seed state, several
/// times. The cold solve there does not depend on a seed, so it is kept: no further solve runs, and
/// the numbers are to the bit those of a state that has seen no other ρ.
#[test]
fn certificate_reevaluations_after_a_reset_replay_the_cold_solve_4595() {
    let (y, w, x, s0) = logit_reset_fixture();
    let cfg = RemlConfig::external(binomial_logit_glm_spec(), 1e-10, false);
    let rho = array![0.4];
    let evaluate = |state: &RemlState<'_>| {
        let full = OuterEvalOrder::ValueGradientHessian;
        let eval = state.compute_outer_eval_with_order(&rho, full).expect("an evaluation");
        let bits = |values: &Array1<f64>| values.mapv(f64::to_bits);
        let start = eval.inner_beta_hint.as_ref().map(bits);
        (eval.cost.to_bits(), bits(&eval.gradient), start)
    };
    let value = |state: &RemlState<'_>| state.compute_cost(&rho).expect("a value").to_bits();

    let fresh_state = build_logit_state(&y, &w, &x, &s0, &cfg);
    let (fresh, fresh_value) = (evaluate(&fresh_state), value(&fresh_state));
    let state = build_logit_state(&y, &w, &x, &s0, &cfg);
    assert_eq!(evaluate(&state), fresh);
    let solves = inner_solves(&state);
    for pass in 0..3 {
        state.reset_outer_seed_state();
        assert_eq!(value(&state), fresh_value, "value, pass {pass}");
        assert_eq!(evaluate(&state), fresh, "evaluation and warm start, pass {pass}");
        assert_eq!(inner_solves(&state), solves, "pass {pass} ran an inner solve");
    }
}

/// A solve from given coefficients is the same whatever was solved before. Its first step once took
/// the weighted product of the last solve's mode.
#[test]
fn a_given_start_brings_nothing_of_another_mode() {
    let (y, w, x, s0) = logit_reset_fixture();
    let cfg = RemlConfig::external(binomial_logit_glm_spec(), 1e-10, false);
    let solve = |state: &RemlState<'_>, rho: f64| {
        let bundle = state.obtain_eval_bundle(&array![rho]).expect("an inner mode");
        let beta = state.current_original_basis_beta().expect("a mode to start from");
        (bundle.pirls_result.iteration, beta)
    };
    let (_, start) = solve(&build_logit_state(&y, &w, &x, &s0, &cfg), 1.0);
    let [fresh, used] = [false, true].map(|solved_before| {
        let state = build_logit_state(&y, &w, &x, &s0, &cfg);
        if solved_before {
            solve(&state, -4.0);
        }
        state.setwarm_start_original_beta(Some(start.view()));
        solve(&state, 0.4)
    });
    assert_eq!(used, fresh);
}

/// #4595: the kept solve is that of one problem. After the frozen scale has changed, as the
/// negative-binomial alternation changes it, a reset drops it and the next evaluation solves again.
#[test]
fn a_changed_inner_problem_is_not_replayed_across_a_reset_4595() {
    let (y, w, x, s0) = logit_reset_fixture();
    let cfg = RemlConfig::external(binomial_logit_glm_spec(), 1e-10, false);
    let state = build_logit_state(&y, &w, &x, &s0, &cfg);
    let evaluate = || {
        let order = OuterEvalOrder::ValueAndGradient;
        state.compute_outer_eval_with_order(&array![0.4], order).expect("an evaluation");
        inner_solves(&state)
    };
    let before = evaluate();
    state.frozen_scale.store(1.5_f64.to_bits(), Ordering::Relaxed);
    state.reset_outer_seed_state();
    let kept = super::held(&state.cache_manager.pirls_cache).entries.len();
    assert_eq!(kept, 0, "a solve of the previous problem must not survive the reset");
    state.frozen_scale.store(0, Ordering::Relaxed);
    assert_eq!(evaluate(), before + 1);
}

/// #1448: the search over `(ρ, ln θ)` pins every inner solve at its θ and resets the seed state
/// between searches. Without the pin the next inner solve would put its own θ in place of it.
#[test]
fn a_reset_keeps_the_pinned_negative_binomial_theta_1448() {
    let (y, w, x, s0) = logit_reset_fixture();
    let cfg = RemlConfig::external(binomial_logit_glm_spec(), 1e-10, false);
    let state = build_logit_state(&y, &w, &x, &s0, &cfg);
    let theta = 2.5_f64.to_bits();
    state.frozen_scale.store(theta, Ordering::Relaxed);
    state.reset_outer_seed_state();
    assert_eq!(state.frozen_scale.load(Ordering::Relaxed), theta);
}
