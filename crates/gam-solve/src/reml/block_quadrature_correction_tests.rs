//! What the #784 correction hands to its integration rules, seen through a stand-in for them.

use super::*;
use crate::estimate::evaluation::with_external_reml_state;
use crate::estimate::{ExternalOptimOptions, optimize_external_designwith_heuristic_log_lambdas};
use gam_linalg::matrix::DesignMatrix;
use gam_problem::laplace_sampler_contract::{
    AxisBreakpoint, BlockQuadratureMarginal, BlockQuadratureMoments, BlockQuadratureOrderRefusal,
    BlockQuadratureOrderStep, BlockQuadratureRefusal, CompositeAxisMarginal, CompositeNode,
};
use gam_terms::smooth::BlockwisePenalty;
use std::sync::Mutex;

type Fixture = (Array1<f64>, Array2<f64>, Vec<BlockwisePenalty>);

/// Flags directions by `skewness` of the Hessian's eigenvalues, shows every piece it is asked to
/// integrate to `seen`, with the orders of a Gauss–Hermite rule or `None` for the composite rule,
/// and corrects by zero, exactly.
struct StandIn<F, G> {
    skewness: F,
    seen: G,
}

fn no_correction(
    target: &dyn BlockExcessTarget,
    axis_orders: &[usize],
) -> Result<BlockQuadratureMarginal, BlockQuadratureRefusal> {
    let m = target.block_dim();
    let rows = target
        .base_neg_score()
        .map_err(BlockQuadratureRefusal::Integration)?
        .len();
    Ok(BlockQuadratureMarginal {
        value: 0.0,
        rho_gradient: Array1::zeros(target.rho_dim()),
        axis_orders: axis_orders.to_vec(),
        axis_quadrature_errors: vec![0.0; m],
        quadrature_error: 0.0,
        node_count: 1,
        chunk_nodes: 1,
        reservation_bytes: 0,
        moments: Some(BlockQuadratureMoments {
            e_t: Array1::zeros(m),
            e_tt: Array2::zeros((m, m)),
            e_neg_score: Array1::zeros(rows),
            e_t_neg_score: Array2::zeros((rows, m)),
        }),
    })
}

impl<F, G> LaplaceMarginalCorrector for StandIn<F, G>
where
    F: Fn(&Array1<f64>) -> Array1<f64> + Send + Sync,
    G: Fn(&dyn BlockExcessTarget, Option<&[usize]>) + Send + Sync,
{
    fn directional_cubic_diagnostic(
        &self,
        eigenvalues: &Array1<f64>,
        eigenvectors: &Array2<f64>,
        design: &DesignMatrix,
        c_weights: &Array1<f64>,
    ) -> Result<(f64, Array1<f64>), String> {
        let p = eigenvalues.len();
        assert_eq!(eigenvectors.dim(), (p, p));
        assert_eq!((design.nrows(), design.ncols()), (c_weights.len(), p));
        let skewness = (self.skewness)(eigenvalues);
        let largest = skewness.iter().fold(0.0_f64, |most, value| most.max(value.abs()));
        Ok((largest, skewness))
    }

    fn block_quadrature_marginal_correction(
        &self,
        target: &dyn BlockExcessTarget,
        axis_orders: &[usize],
    ) -> Result<BlockQuadratureMarginal, BlockQuadratureRefusal> {
        (self.seen)(target, Some(axis_orders));
        no_correction(target, axis_orders)
    }

    fn composite_axis_marginal_correction(
        &self,
        target: &dyn BlockExcessTarget,
        next_order_remainder: f64,
    ) -> Result<CompositeAxisMarginal, BlockQuadratureOrderRefusal> {
        (self.seen)(target, None);
        no_correction(target, &[1])
            .map(|marginal| CompositeAxisMarginal {
                marginal,
                breakpoints: Vec::new(),
                // The mode, where the excess is zero: the rule a zero correction integrates.
                nodes: vec![CompositeNode {
                    z: 0.0,
                    ln_weight: 0.0,
                }],
            })
            .map_err(|cause| BlockQuadratureOrderRefusal {
                axis: 0,
                axis_orders: vec![1],
                paired_error: f64::INFINITY,
                resolution_target: next_order_remainder,
                cause,
            })
    }

    fn composite_axis_marginal_correction_on_partition(
        &self,
        target: &dyn BlockExcessTarget,
        breakpoints: &[AxisBreakpoint],
    ) -> Result<CompositeAxisMarginal, BlockQuadratureOrderRefusal> {
        let mut out = self.composite_axis_marginal_correction(target, f64::INFINITY)?;
        out.breakpoints = breakpoints.to_vec();
        Ok(out)
    }

    fn publish_order_search_step(&self, step: &BlockQuadratureOrderStep) {
        panic!("every axis resolves at its first rule, so none is raised: {step}")
    }

    fn is_representable_order(&self, order: usize) -> bool {
        panic!("no axis is raised, so no order past the first is asked for, got {order}")
    }
}

fn options(family: ResponseFamily, link: StandardLink, firth: Option<bool>) -> ExternalOptimOptions {
    ExternalOptimOptions {
        family: LikelihoodSpec::new(family, InverseLink::Standard(link)),
        latent_cloglog: None,
        mixture_link: None,
        optimize_mixture: false,
        sas_link: None,
        optimize_sas: false,
        compute_inference: true,
        skip_rho_posterior_inference: false,
        max_iter: 300,
        tol: 1.0e-12,
        nullspace_dims: vec![0, 0],
        linear_constraints: None,
        firth_bias_reduction: firth,
        rho_prior: Default::default(),
        persistent_warm_start_store: None,
    }
}

/// The correction of the fit's criterion at `rho`, integrated by `rules`.
fn correct(
    (y, x, penalties): &Fixture,
    options: &ExternalOptimOptions,
    rho: &[f64],
    rules: &dyn LaplaceMarginalCorrector,
) {
    let rho = Array1::from(rho.to_vec());
    let (terms, _) = with_external_reml_state(
        y.view(),
        Array1::<f64>::ones(y.len()).view(),
        x.clone(),
        Array1::<f64>::zeros(y.len()).view(),
        penalties,
        options,
        &rho,
        "the block correction's tests",
        |state| {
            let bundle = state.obtain_eval_bundle(&rho)?;
            state.block_local_quadrature_correction_compute(&rho, &bundle, 0, false, 1e-9, rules)
        },
    )
    .expect("the correction evaluates");
    let gradient = terms.gradient.expect("the correction carries its gradient");
    assert!(gradient.iter().all(|value| value.is_finite()), "{gradient}");
}

/// An intercept and two covariates in [-2, 2], from low-discrepancy sequences.
fn two_covariates(n: usize) -> Array2<f64> {
    let inv_phi = 2.0 / (1.0 + 5.0_f64.sqrt());
    Array2::from_shape_fn((n, 3), |(i, j)| match j {
        0 => 1.0,
        1 => -2.0 + 4.0 * i as f64 / (n as f64 - 1.0),
        _ => -2.0 + 4.0 * (0.25 + i as f64 * inv_phi).fract(),
    })
}

fn two_ridges() -> Vec<BlockwisePenalty> {
    let ridge = || Array2::from_elem((1, 1), 1.0);
    vec![
        BlockwisePenalty::new(1..2, ridge()),
        BlockwisePenalty::new(2..3, ridge()),
    ]
}

/// The `i`-th draw of a mean-one Gamma variable of shape 20, by the Wilson–Hilferty cube of a
/// low-discrepancy normal sequence.
fn gamma_draw(i: usize) -> f64 {
    let shape = 20.0_f64;
    let u1 = (0.37 + i as f64 * 2.0 / (1.0 + 5.0_f64.sqrt())).fract();
    let u2 = (0.11 + i as f64 * 2.0_f64.sqrt()).fract();
    let normal = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
    (1.0 - 1.0 / (9.0 * shape) + normal / (3.0 * shape.sqrt())).powi(3)
}

/// Bernoulli responses about `logit μ = 0.8·x0 − 0.5·x1`.
fn binomial_fixture() -> Fixture {
    let x = two_covariates(120);
    let y = Array1::from_shape_fn(120, |i| {
        let mu = 1.0 / (1.0 + (-(0.8 * x[[i, 1]] - 0.5 * x[[i, 2]])).exp());
        let u = (0.37 + i as f64 * 2.0_f64.sqrt()).fract();
        f64::from(u8::from(u < mu))
    });
    (y, x, two_ridges())
}

/// Under Firth the mode is that of the Jeffreys-penalized objective, while the block target is
/// the plain penalized likelihood, so the correction is declined before its diagnostic runs.
#[test]
fn a_firth_fit_declines_the_correction_before_its_diagnostic_784() {
    let fixture = binomial_fixture();
    for (firth, consulted) in [(None, 1), (Some(true), 0)] {
        let calls = Mutex::new(0);
        let rules = StandIn {
            skewness: |eigenvalues: &Array1<f64>| {
                *calls.lock().expect("the call count") += 1;
                Array1::zeros(eigenvalues.len())
            },
            seen: |target: &dyn BlockExcessTarget, orders: Option<&[usize]>| {
                panic!("no direction is flagged, got {} axes and {orders:?}", target.block_dim())
            },
        };
        let options = options(ResponseFamily::Binomial, StandardLink::Logit, firth);
        correct(&fixture, &options, &[0.0, 0.5], &rules);
        assert_eq!(*calls.lock().expect("the call count"), consulted, "firth {firth:?}");
    }
}

/// On a reciprocal-power link the likelihood ends at `η = 0`. The Gauss–Hermite rule integrates
/// such an axis exactly to its cut; the composite rule would meet the cut as infeasible nodes.
/// The same fit on the log link has no cut and takes the composite rule.
#[test]
fn a_truncated_axis_keeps_the_gauss_hermite_rule_and_an_open_axis_takes_the_composite_784() {
    let x = two_covariates(160);
    for link in [StandardLink::Inverse, StandardLink::Log] {
        let cut = link == StandardLink::Inverse;
        // `η` stays in [1, 3], inside the inverse link's domain.
        let y = Array1::from_shape_fn(160, |i| {
            let slope = 0.3 * x[[i, 1]] - 0.2 * x[[i, 2]];
            let mu = if cut { (2.0 + slope).recip() } else { slope.exp() };
            mu * gamma_draw(i)
        });
        let pieces = Mutex::new(Vec::new());
        let rules = StandIn {
            // Only the stiffest direction, so the block has one axis.
            skewness: |eigenvalues: &Array1<f64>| {
                let most = eigenvalues.iter().fold(0.0_f64, |most, value| most.max(*value));
                eigenvalues.mapv(|value| f64::from(u8::from(value == most)))
            },
            seen: |target: &dyn BlockExcessTarget, orders: Option<&[usize]>| {
                let piece = (target.axis_truncation().is_some(), orders.is_some());
                pieces.lock().expect("the pieces").push(piece);
            },
        };
        let options = options(ResponseFamily::Gamma, link, None);
        correct(&(y, x.clone(), two_ridges()), &options, &[0.0, 0.5], &rules);
        let pieces = pieces.into_inner().expect("the pieces");
        assert_eq!(pieces, [(cut, cut)], "(truncated, Gauss–Hermite) on the {link:?} link");
    }
}

/// The correction integrates `ΔF(t) = F(β̂ + V_b t) − F(β̂) + (Sβ̂)·δ − ½ Σ_i W_i s_i²`. `W_i` are
/// the inner solve's observed weights, so the quadratic part of `F` cancels exactly when `F` is
/// scored at the solve's own likelihood scale. The solve estimates the Gamma shape, about 20
/// here; scoring at the configured shape of 1 leaves a coefficient of order one.
///
/// With `q(z) = [ΔF(z) + ΔF(−z)]/z² = 2(c₂ + c₄z² + c₆z⁴ + …)` in whitened units,
/// `ĉ₂ = (4q(h/2) − q(h))/6 = c₂ − c₆h⁴/4`. The same combination at half the step has a
/// sixteenth of that error, so their difference times 16/15 bounds it.
#[test]
fn the_remainder_has_no_quadratic_term_at_the_mode_784() {
    use std::f64::consts::{FRAC_PI_2, PI};
    let (n, k) = (240, 8);
    let first = |i: usize| -1.0 + 2.0 * i as f64 / (n as f64 - 1.0);
    let second = |i: usize| -1.0 + 2.0 * (0.25 + i as f64 * 2.0 / (1.0 + 5.0_f64.sqrt())).fract();
    let x = Array2::from_shape_fn((n, 1 + 2 * k), |(i, j)| match j {
        0 => 1.0,
        j if j <= k => (j as f64 * FRAC_PI_2 * (first(i) + 1.0)).sin(),
        j => ((j - k) as f64 * FRAC_PI_2 * (second(i) + 1.0)).cos(),
    });
    let y = Array1::from_shape_fn(n, |i| {
        (1.4 * (PI * first(i)).sin() + 0.6 * (PI * second(i)).cos()).exp() * gamma_draw(i)
    });
    let roughness = || gam_linalg_test_support::coefficient_difference_penalty(k, 2);
    let penalties = vec![
        BlockwisePenalty::new(1..1 + k, roughness()),
        BlockwisePenalty::new(1 + k..1 + 2 * k, roughness()),
    ];
    let mut options = options(ResponseFamily::Gamma, StandardLink::Log, None);
    options.nullspace_dims = vec![2, 2];

    let axes = Mutex::new(0);
    let rules = StandIn {
        skewness: |eigenvalues: &Array1<f64>| Array1::ones(eigenvalues.len()),
        seen: |target: &dyn BlockExcessTarget, orders: Option<&[usize]>| {
            for (axis, curvature) in target.block_curvatures().iter().enumerate() {
                let symmetric = |z: f64| {
                    let mut at = Array1::<f64>::zeros(target.block_dim());
                    at[axis] = z / curvature.sqrt();
                    let back = at.mapv(|value| -value);
                    let band = target.excess_rounding_band(&at) + target.excess_rounding_band(&back);
                    ((target.excess(&at) + target.excess(&back)) / (z * z), band / (z * z))
                };
                // One posterior standard deviation, the scale the correction integrates over.
                let [(q1, b1), (q2, b2), (q4, b4)] = [1.0, 0.5, 0.25].map(symmetric);
                let coarse = (4.0 * q2 - q1) / 6.0;
                let fine = (4.0 * q4 - q2) / 6.0;
                let truncation = (fine - coarse).abs() * 16.0 / 15.0;
                let rounding = (4.0 * b2 + b1) / 6.0 + (4.0 * b4 + b2) / 6.0 * 16.0 / 15.0;
                assert!(
                    coarse.abs() <= rounding + truncation,
                    "axis {axis}, curvature {curvature:.4e}: quadratic coefficient {coarse:+.6e} \
                     against rounding {rounding:.3e} and truncation {truncation:.3e}, orders \
                     {orders:?}"
                );
                *axes.lock().expect("the axis count") += 1;
            }
        },
    };
    correct(&(y, x, penalties), &options, &[-1.0, -0.95], &rules);
    assert_eq!(*axes.lock().expect("the axis count"), 1 + 2 * k, "every direction is probed");
}

/// The check of the smoothing parameters' posterior is registered from above. A fit that asks
/// for it without that is refused, and before its search: one iteration certifies nothing.
#[test]
fn a_posterior_check_nobody_registered_is_refused_before_the_search() {
    let (y, x, penalties) = binomial_fixture();
    let mut options = options(ResponseFamily::Binomial, StandardLink::Logit, None);
    options.max_iter = 1;
    let refusal = optimize_external_designwith_heuristic_log_lambdas(
        y.view(),
        Array1::<f64>::ones(y.len()).view(),
        x,
        Array1::<f64>::zeros(y.len()).view(),
        penalties,
        None,
        &options,
    )
    .err();
    assert!(
        matches!(refusal, Some(EstimationError::HookUnregistered { .. })),
        "{refusal:?}"
    );
}
