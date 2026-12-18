#![cfg(test)]

use super::*;
use crate::custom_family::BlockWorkingSet;
use gam_problem::SasLinkSpec;
use gam_solve::mixture_link::{state_from_beta_logisticspec, state_from_sasspec};
use ndarray::{Array1, array};

fn survival_ls_log_survival_stack(
    inverse_link: &InverseLink,
    eta: f64,
) -> Result<[f64; 5], String> {
    let (log_s, r, dr, ddr, dddr) =
        SurvivalLocationScaleFamily::exact_survival_neglog_derivatives_fourth_rescaled(
            inverse_link,
            eta,
            0.0,
        )?;
    Ok([log_s, -r, -dr, -ddr, -dddr])
}

fn survival_ls_log_pdf_stack(
    inverse_link: &InverseLink,
    eta: f64,
    deriv_log_scale: f64,
) -> Result<[f64; 5], String> {
    let (log_pdf, d1, d2, d3, d4) =
        SurvivalLocationScaleFamily::exact_log_pdf_derivatives_rescaled(
            inverse_link,
            eta,
            deriv_log_scale,
        )?;
    Ok([log_pdf, d1, d2, d3, d4])
}

fn survival_ls_positive_log_stack(value: f64) -> [f64; 5] {
    let (log_v, d1, d2, d3, d4) = SurvivalLocationScaleFamily::logwith_derivatives_positive(value);
    [log_v, d1, d2, d3, d4]
}

fn survival_exact_newton_test_family() -> SurvivalLocationScaleFamily {
    SurvivalLocationScaleFamily {
        n: 3,
        y: array![1.0, 0.0, 1.0],
        w: array![1.0, 0.8, 1.2],
        inverse_link: residual_distribution_inverse_link(ResidualDistribution::Gaussian),
        derivative_guard: 1e-8,
        x_time_entry: Arc::new(array![[1.0], [1.0], [1.0]]),
        x_time_exit: Arc::new(array![[1.2], [0.9], [1.4]]),
        x_time_deriv: Arc::new(array![[1.0], [1.0], [1.0]]),
        time_wiggle_knots: None,
        time_wiggle_degree: None,
        time_wiggle_ncols: 0,
        time_linear_constraints: lower_bound_constraints(&array![0.0]),
        x_threshold: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![
            [1.0],
            [0.4],
            [-0.6]
        ])),
        x_threshold_entry: None,
        x_threshold_deriv: None,
        x_log_sigma: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![
            [1.0],
            [-0.3],
            [0.5]
        ])),
        x_log_sigma_entry: None,
        x_log_sigma_deriv: None,
        x_link_wiggle: None,
        wiggle_knots: None,
        wiggle_degree: None,
        location_log_time: None,
        entry_active: Arc::from(vec![true; 3]),
        policy: gam_runtime::resource::ResourcePolicy::default_library(),
        jeffreys_armed: true,
        baseline_theta_tangents: None,
    }
}

fn survival_exact_newton_test_states(
    family: &SurvivalLocationScaleFamily,
    beta_t: f64,
    beta_thr: f64,
    beta_ls: f64,
) -> Vec<ParameterBlockState> {
    let n = family.n;
    // Stacked time eta layout is `[entry; exit; deriv]` (gam#1396): the entry
    // channel occupies `0..n`, the exit channel `n..2n`, matching the solver
    // design's `MultiChannelOperator` stacking and `validate_joint_states`.
    let mut eta_time = Array1::<f64>::zeros(3 * n);
    for i in 0..n {
        eta_time[i] = family.x_time_entry[[i, 0]] * beta_t;
        eta_time[n + i] = family.x_time_exit[[i, 0]] * beta_t;
        eta_time[2 * n + i] = family.x_time_deriv[[i, 0]] * beta_t;
    }
    let eta_thr =
        Array1::from_iter((0..n).map(|i| family.x_threshold.dot_row(i, &array![beta_thr])));
    let eta_ls = Array1::from_iter((0..n).map(|i| family.x_log_sigma.dot_row(i, &array![beta_ls])));
    vec![
        ParameterBlockState {
            beta: array![beta_t],
            eta: eta_time,
        },
        ParameterBlockState {
            beta: array![beta_thr],
            eta: eta_thr,
        },
        ParameterBlockState {
            beta: array![beta_ls],
            eta: eta_ls,
        },
    ]
}

/// Total data-fit log-likelihood `ℓ = Σ_i w_i·log L_i` of the survival
/// location-scale family at the given block states, evaluated with an
/// arbitrary inverse link (the rest of the family fixed). Mirrors the
/// family's row loop: the dynamic geometry (u0 = h0+q0,
/// u1 = h1+q1) depends only on the block states, so swapping the link
/// re-evaluates only the kernel coefficients. Used to finite-difference the
/// inverse-link data-fit θ-gradient.
fn survival_ls_total_log_likelihood_with_link(
    family: &SurvivalLocationScaleFamily,
    block_states: &[ParameterBlockState],
    link: &InverseLink,
) -> f64 {
    let mut probe = family.clone();
    probe.inverse_link = link.clone();
    let dynamic = probe
        .build_dynamic_geometry(block_states)
        .expect("dynamic geometry");
    let mut ll = 0.0;
    for i in 0..probe.n {
        if probe.w[i] <= 0.0 {
            continue;
        }
        let state = probe.row_predictor_state_at(&dynamic, i);
        if let Some(kernel) = probe.exact_row_kernel(i, state).expect("row kernel") {
            ll += kernel.log_likelihood_at(&state);
        }
    }
    ll
}

/// FD check for `SurvivalLocationScaleFamily::link_param_data_fit_gradient`:
/// the analytic `∂(−ℓ)/∂θ_link` for the SAS link `(ε, log δ)` must match a
/// central difference of the data-fit `−ℓ` at fixed β. This is the exact
/// data-fit term of the inverse-link profile-NLL gradient.
#[test]
fn link_param_data_fit_gradient_matches_finite_difference_sas() {
    let mut family = survival_exact_newton_test_family();
    let epsilon0 = 0.15;
    let log_delta0 = -0.25;
    family.inverse_link = InverseLink::Sas(
        state_from_sasspec(SasLinkSpec {
            initial_epsilon: epsilon0,
            initial_log_delta: log_delta0,
        })
        .expect("sas state"),
    );
    let states = survival_exact_newton_test_states(&family, 0.35, 0.3, -0.1);

    let analytic = family
        .link_param_data_fit_gradient(&states)
        .expect("link param data-fit gradient")
        .expect("SAS link has free parameters");
    assert_eq!(analytic.len(), 2, "SAS link has two parameters (ε, log δ)");

    let neg_ll = |epsilon: f64, log_delta: f64| -> f64 {
        let link = InverseLink::Sas(
            state_from_sasspec(SasLinkSpec {
                initial_epsilon: epsilon,
                initial_log_delta: log_delta,
            })
            .expect("sas state"),
        );
        -survival_ls_total_log_likelihood_with_link(&family, &states, &link)
    };

    let h = 1e-6;
    let fd_epsilon =
        (neg_ll(epsilon0 + h, log_delta0) - neg_ll(epsilon0 - h, log_delta0)) / (2.0 * h);
    let fd_log_delta =
        (neg_ll(epsilon0, log_delta0 + h) - neg_ll(epsilon0, log_delta0 - h)) / (2.0 * h);

    assert!(
        (analytic[0] - fd_epsilon).abs() <= 1e-5 * fd_epsilon.abs().max(1.0),
        "∂(−ℓ)/∂ε mismatch: analytic={}, fd={}",
        analytic[0],
        fd_epsilon
    );
    assert!(
        (analytic[1] - fd_log_delta).abs() <= 1e-5 * fd_log_delta.abs().max(1.0),
        "∂(−ℓ)/∂log δ mismatch: analytic={}, fd={}",
        analytic[1],
        fd_log_delta
    );
}

/// FD check for `SurvivalLocationScaleFamily::link_param_joint_psi_terms`
/// (#2904): each SAS shape axis's `score_psi` and `hessian_psi` must match a
/// central difference over that parameter of the row-kernel NLL gradient and
/// Hessian at fixed β, and its `objective_psi` must be the data-fit θ-gradient.
#[test]
fn link_param_joint_psi_terms_match_finite_difference_sas_2904() {
    let mut family = survival_exact_newton_test_family();
    let (epsilon0, log_delta0) = (0.15, -0.25);
    let sas = |epsilon: f64, log_delta: f64| {
        InverseLink::Sas(
            state_from_sasspec(SasLinkSpec {
                initial_epsilon: epsilon,
                initial_log_delta: log_delta,
            })
            .expect("sas state"),
        )
    };
    family.inverse_link = sas(epsilon0, log_delta0);
    let states = survival_exact_newton_test_states(&family, 0.35, 0.3, -0.1);
    let data_fit = family
        .link_param_data_fit_gradient(&states)
        .expect("link param data-fit gradient")
        .expect("SAS link has free parameters");
    let nll_gradient_and_hessian = |link: InverseLink| {
        let mut probe = family.clone();
        probe.inverse_link = link;
        let dynamic = probe
            .build_dynamic_geometry(&states)
            .expect("dynamic geometry");
        let kernel = probe.survival_ls_row_kernel_rescaled(&dynamic, 0.0);
        let p = *kernel.offsets.last().expect("joint block offsets");
        let mut gradient = Array1::<f64>::zeros(p);
        let mut hessian = Array2::<f64>::zeros((p, p));
        for row in 0..probe.n {
            let (_, row_gradient, row_hessian) =
                crate::row_kernel::RowKernel::<SLS_ROW_K>::row_kernel(&kernel, row)
                    .expect("row kernel");
            crate::row_kernel::RowKernel::<SLS_ROW_K>::jacobian_transpose_action(
                &kernel,
                row,
                &row_gradient,
                gradient.as_slice_mut().expect("contiguous gradient"),
            );
            crate::row_kernel::RowKernel::<SLS_ROW_K>::add_pullback_hessian(
                &kernel,
                row,
                &row_hessian,
                &mut hessian,
            );
        }
        (gradient, hessian)
    };
    let h = 1e-6;
    let probes = [
        (sas(epsilon0 + h, log_delta0), sas(epsilon0 - h, log_delta0)),
        (sas(epsilon0, log_delta0 + h), sas(epsilon0, log_delta0 - h)),
    ];
    for (axis, (plus, minus)) in probes.into_iter().enumerate() {
        let terms = family
            .link_param_joint_psi_terms(&states, axis)
            .expect("link-shape psi terms")
            .expect("SAS link has free parameters");
        assert_eq!(terms.objective_psi, data_fit[axis]);
        let (gradient_plus, hessian_plus) = nll_gradient_and_hessian(plus);
        let (gradient_minus, hessian_minus) = nll_gradient_and_hessian(minus);
        let fd_score = (&gradient_plus - &gradient_minus) / (2.0 * h);
        let fd_hessian = (&hessian_plus - &hessian_minus) / (2.0 * h);
        for (analytic, fd) in terms.score_psi.iter().zip(fd_score.iter()) {
            assert!(
                (analytic - fd).abs() <= 1e-5 * fd.abs().max(1.0),
                "axis {axis} score_psi mismatch: analytic={analytic}, fd={fd}"
            );
        }
        for (analytic, fd) in terms.hessian_psi.iter().zip(fd_hessian.iter()) {
            assert!(
                (analytic - fd).abs() <= 1e-5 * fd.abs().max(1.0),
                "axis {axis} hessian_psi mismatch: analytic={analytic}, fd={fd}"
            );
        }
    }
}

/// FD check for
/// `SurvivalLocationScaleFamily::link_param_joint_psihessian_directional_derivative`
/// (#2904): along a coefficient direction `u`, each SAS shape axis's mixed drift
/// `D_β H_θ[u]` must match a central difference over that parameter of the
/// observed-information drift `D_β H[u]` at fixed β.
#[test]
fn link_param_joint_psihessian_directional_derivative_matches_finite_difference_sas_2904() {
    let mut family = survival_exact_newton_test_family();
    let (epsilon0, log_delta0) = (0.15, -0.25);
    let sas = |epsilon: f64, log_delta: f64| {
        InverseLink::Sas(
            state_from_sasspec(SasLinkSpec {
                initial_epsilon: epsilon,
                initial_log_delta: log_delta,
            })
            .expect("sas state"),
        )
    };
    family.inverse_link = sas(epsilon0, log_delta0);
    let states = survival_exact_newton_test_states(&family, 0.35, 0.3, -0.1);
    let direction = array![0.4, -0.7, 0.25];
    let drift_at = |link: InverseLink| {
        let mut probe = family.clone();
        probe.inverse_link = link;
        probe
            .exact_newton_joint_hessian_directional_derivative_rescaled(&states, &direction, 0.0)
            .expect("observed-information drift")
            .expect("survival location-scale serves the observed-information drift")
    };
    let h = 1e-6;
    let probes = [
        (sas(epsilon0 + h, log_delta0), sas(epsilon0 - h, log_delta0)),
        (sas(epsilon0, log_delta0 + h), sas(epsilon0, log_delta0 - h)),
    ];
    for (axis, (plus, minus)) in probes.into_iter().enumerate() {
        let analytic = family
            .link_param_joint_psihessian_directional_derivative(
                &states,
                axis,
                direction.as_slice().expect("contiguous direction"),
                &crate::row_kernel::RowSet::All,
            )
            .expect("link-shape mixed drift")
            .expect("SAS link has free parameters");
        let finite_difference = (&drift_at(plus) - &drift_at(minus)) / (2.0 * h);
        let scale = finite_difference
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        assert!(
            scale > 1e-8,
            "axis {axis}: the mixed drift is not exercised (max {scale:e})"
        );
        for (analytic, fd) in analytic.iter().zip(finite_difference.iter()) {
            assert!(
                (analytic - fd).abs() <= 1e-5 * fd.abs().max(1.0),
                "axis {axis} mixed drift mismatch: analytic={analytic}, fd={fd}"
            );
        }
    }
}

/// #3413: the baseline θ hyper terms are the partials of the family's own row
/// program along the offset tangent. Shifting the stacked `[entry; exit;
/// deriv]` time predictor by `h·t_k` is the offset move of axis `k`, so central
/// differences of `−ℓ`, `∇_β(−ℓ)`, the observed information and its drift along
/// `u` reproduce `objective_psi`, `score_psi`, `hessian_psi` and the mixed
/// drift, for a location-only and a SAS link.
#[test]
fn baseline_theta_joint_psi_terms_match_offset_finite_difference_3413() {
    let tangents = Arc::new(SurvivalBaselineThetaTangents {
        entry: array![[0.3, -0.2], [0.0, 0.0], [-0.5, 0.4]],
        exit: array![[0.7, 0.1], [-0.4, 0.6], [0.2, -0.3]],
        deriv: array![[0.15, -0.05], [0.25, 0.1], [-0.1, 0.2]],
    });
    let sas = InverseLink::Sas(
        state_from_sasspec(SasLinkSpec {
            initial_epsilon: 0.15,
            initial_log_delta: -0.25,
        })
        .expect("sas state"),
    );
    let gaussian = survival_exact_newton_test_family().inverse_link;
    for link in [gaussian, sas] {
        let mut family = survival_exact_newton_test_family();
        family.inverse_link = link;
        family.baseline_theta_tangents = Some(tangents.clone());
        let states = survival_exact_newton_test_states(&family, 0.35, 0.3, -0.1);
        let n = family.n;
        let shifted = |axis: usize, step: f64| {
            let mut out = states.clone();
            let eta = &mut out[SurvivalLocationScaleFamily::BLOCK_TIME].eta;
            for i in 0..n {
                eta[i] += step * tangents.entry[[i, axis]];
                eta[n + i] += step * tangents.exit[[i, axis]];
                eta[2 * n + i] += step * tangents.deriv[[i, axis]];
            }
            out
        };
        let nll_and_gradient = |at: &[ParameterBlockState]| {
            let (ll, gradients) = family
                .evaluate_log_likelihood_and_block_gradients(at)
                .expect("block gradients");
            let flat: Vec<f64> = gradients.iter().flat_map(|g| g.iter().map(|v| -v)).collect();
            (-ll, Array1::from(flat))
        };
        let hessian_at = |at: &[ParameterBlockState]| {
            CustomFamily::exact_newton_joint_hessian(&family, at)
                .expect("joint hessian")
                .expect("exact joint hessian")
        };
        let direction = array![0.4, -0.7, 0.25];
        let drift_at = |at: &[ParameterBlockState]| {
            family
                .exact_newton_joint_hessian_directional_derivative_rescaled(at, &direction, 0.0)
                .expect("observed-information drift")
                .expect("survival location-scale serves the observed-information drift")
        };
        let close = |analytic: f64, fd: f64, what: &str| {
            assert!(
                (analytic - fd).abs() <= 1e-5 * fd.abs().max(1.0),
                "{what}: analytic={analytic}, fd={fd}"
            );
        };
        let h = 1e-6;
        for axis in 0..tangents.axis_count() {
            let terms = family
                .baseline_theta_joint_psi_terms(&states, axis)
                .expect("baseline θ psi terms")
                .expect("baseline θ axis");
            let drift = family
                .baseline_theta_joint_psihessian_directional_derivative(
                    &states,
                    axis,
                    direction.as_slice().expect("contiguous direction"),
                    &crate::row_kernel::RowSet::All,
                )
                .expect("baseline θ mixed drift")
                .expect("baseline θ axis");
            let (plus, minus) = (shifted(axis, h), shifted(axis, -h));
            let (nll_plus, gradient_plus) = nll_and_gradient(&plus);
            let (nll_minus, gradient_minus) = nll_and_gradient(&minus);
            close(
                terms.objective_psi,
                (nll_plus - nll_minus) / (2.0 * h),
                &format!("axis {axis} objective_psi"),
            );
            let fd_score = (&gradient_plus - &gradient_minus) / (2.0 * h);
            for (a, fd) in terms.score_psi.iter().zip(fd_score.iter()) {
                close(*a, *fd, &format!("axis {axis} score_psi"));
            }
            let fd_hessian = (&hessian_at(&plus) - &hessian_at(&minus)) / (2.0 * h);
            assert!(
                fd_hessian.iter().any(|v| v.abs() > 1e-6),
                "axis {axis}: the hessian_psi is not exercised"
            );
            for (a, fd) in terms.hessian_psi.iter().zip(fd_hessian.iter()) {
                close(*a, *fd, &format!("axis {axis} hessian_psi"));
            }
            let fd_drift = (&drift_at(&plus) - &drift_at(&minus)) / (2.0 * h);
            assert!(
                fd_drift.iter().any(|v| v.abs() > 1e-6),
                "axis {axis}: the mixed drift is not exercised"
            );
            for (a, fd) in drift.iter().zip(fd_drift.iter()) {
                close(*a, *fd, &format!("axis {axis} mixed drift"));
            }
        }
    }
}

/// #2904: the exact-joint LAML gradient along the SAS shape axes is the
/// derivative of the LAML value. The family serves the shape as family-owned
/// hyper coordinates evaluated gradient-only, and a central difference of the
/// profiled objective over each parameter, at the same ρ and warm-started from
/// the base mode, reproduces the analytic component.
#[test]
fn survival_location_scale_outer_link_shape_gradient_matches_finite_difference_sas_2904() {
    let (epsilon0, log_delta0) = (0.15, -0.25);
    let family_at = |epsilon: f64, log_delta: f64| {
        survival_exact_newton_test_familywith_inverse_link(InverseLink::Sas(
            state_from_sasspec(SasLinkSpec {
                initial_epsilon: epsilon,
                initial_log_delta: log_delta,
            })
            .expect("sas state"),
        ))
    };
    let layout_at = |epsilon: f64, log_delta: f64| {
        crate::custom_family::CustomFamilyHyperLayout::new(
            vec![Vec::new(), Vec::new(), Vec::new()],
            vec![0, 1],
            array![epsilon, log_delta],
        )
        .expect("shape-axis hyper layout")
    };
    // Every block carries a ridge. With the threshold and log-σ blocks unpenalized,
    // a run measured the base inner solve stalling after 20 cycles at residual
    // 19.6 against a tolerance of 5e-6, so no gradient was ever compared.
    let mut specs = survival_outergradient_testspecs();
    for spec in specs.iter_mut().skip(1) {
        spec.penalties = vec![PenaltyMatrix::Dense(Array2::eye(1))];
        spec.initial_log_lambdas = array![0.0];
    }
    let rho = array![0.0, 0.0, 0.0];
    let options = crate::custom_family::BlockwiseFitOptions {
        compute_covariance: false,
        ..crate::custom_family::BlockwiseFitOptions::default()
    };
    let base = crate::custom_family::evaluate_custom_family_joint_hyper_owned(
        &family_at(epsilon0, log_delta0),
        &specs,
        &options,
        &rho,
        &layout_at(epsilon0, log_delta0),
        None,
        gam_problem::EvalMode::ValueAndGradient,
    )
    .expect("exact-joint LAML value and gradient over the shape axes")
    .result;
    assert!(base.inner_converged, "the base inner solve did not converge");
    assert_eq!(base.gradient.len(), rho.len() + 2);
    let value_at = |epsilon: f64, log_delta: f64, rho: &Array1<f64>| {
        let probe = crate::custom_family::evaluate_custom_family_joint_hyper_owned(
            &family_at(epsilon, log_delta),
            &specs,
            &options,
            rho,
            &layout_at(epsilon, log_delta),
            Some(&base.warm_start),
            gam_problem::EvalMode::ValueOnly,
        )
        .expect("exact-joint LAML value over the shape axes")
        .result;
        assert!(probe.inner_converged, "a probe inner solve did not converge");
        probe.objective
    };
    // The base point again, warm-started from the base mode, value-only and with
    // the gradient. An objective or gradient that moves under a warm re-solve came
    // from a state the base solve had not settled; a value-only objective that
    // differs from the value-and-gradient objective at the same mode is a value
    // path that disagrees with the gradient path.
    // The fixture bounds its one time coefficient below at 0. A base mode on that
    // bound evaluates the Laplace criterion on the active face's tangent, so the
    // face this pin differentiates across is printed before anything is asserted.
    let base_time_coefficient = base
        .warm_start
        .block_beta_view(0)
        .expect("the time block's coefficients")[0];
    eprintln!(
        "[2695] base time coefficient={base_time_coefficient:.12e} (lower bound 0; on the bound: {})",
        base_time_coefficient <= f64::EPSILON
    );
    let warm_value = value_at(epsilon0, log_delta0, &rho);
    let warm = crate::custom_family::evaluate_custom_family_joint_hyper_owned(
        &family_at(epsilon0, log_delta0),
        &specs,
        &options,
        &rho,
        &layout_at(epsilon0, log_delta0),
        Some(&base.warm_start),
        gam_problem::EvalMode::ValueAndGradient,
    )
    .expect("warm exact-joint LAML value and gradient at the base point")
    .result;
    eprintln!(
        "[2695] base objective={:.12e}, warm value-only={:.12e}, warm value+gradient={:.12e} \
         (base converged {}, warm converged {})",
        base.objective, warm_value, warm.objective, base.inner_converged, warm.inner_converged
    );
    for k in 0..base.gradient.len() {
        eprintln!(
            "[2695] component {k}: base gradient={:.9e}, warm re-solve gradient={:.9e}",
            base.gradient[k], warm.gradient[k]
        );
    }
    // Component by component. The base point is evaluated again with the rho outer
    // audit armed, which records every rho coordinate's gradient split into the
    // criterion's parts; each ± value probe is armed for the criterion's four value
    // components. Each part is printed beside the central difference of its own
    // component before anything is asserted, so the misdifferentiated component is
    // named. The part count is printed first: an audit that records nothing shows.
    {
        use gam_solve::estimate::outer_eval_capture::{
            enable_rho_outer_audit, take_rho_outer_audit,
        };
        enable_rho_outer_audit();
        crate::custom_family::evaluate_custom_family_joint_hyper_owned(
            &family_at(epsilon0, log_delta0),
            &specs,
            &options,
            &rho,
            &layout_at(epsilon0, log_delta0),
            Some(&base.warm_start),
            gam_problem::EvalMode::ValueAndGradient,
        )
        .expect("audited exact-joint LAML value and gradient at the base point");
        let audit = take_rho_outer_audit().expect("rho outer audit armed");
        eprintln!(
            "[2695] audit: {} rho gradient parts recorded, criterion recorded: {}",
            audit.parts.len(),
            audit.criterion.is_some()
        );
        let components_at = |rho_probe: &Array1<f64>| {
            enable_rho_outer_audit();
            value_at(epsilon0, log_delta0, rho_probe);
            take_rho_outer_audit()
                .and_then(|probe_audit| probe_audit.criterion)
                .map(|(cost, components)| (cost, components))
        };
        // Raw values, not only their differences: whether each probe's inner solve
        // moved the coefficients off the base mode, and what the kkt and logdet_h
        // components are at the base and at each probe.
        let beta_at = |rho_probe: &Array1<f64>| -> [f64; 3] {
            let probe = crate::custom_family::evaluate_custom_family_joint_hyper_owned(
                &family_at(epsilon0, log_delta0),
                &specs,
                &options,
                rho_probe,
                &layout_at(epsilon0, log_delta0),
                Some(&base.warm_start),
                gam_problem::EvalMode::ValueOnly,
            )
            .expect("coefficient probe")
            .result;
            let coefficient = |block: usize| {
                probe.warm_start.block_beta_view(block).expect("block coefficients")[0]
            };
            [coefficient(0), coefficient(1), coefficient(2)]
        };
        let base_beta = [0, 1, 2].map(|block| {
            base.warm_start.block_beta_view(block).expect("block coefficients")[0]
        });
        let base_components = audit.criterion.map_or([f64::NAN; 4], |(_, components)| components);
        eprintln!(
            "[2695] base components fixed_beta={:.12e} logdet_h={:.12e} logdet_s={:.12e} \
             kkt={:.12e}; base beta={:.12e},{:.12e},{:.12e}",
            base_components[0],
            base_components[1],
            base_components[2],
            base_components[3],
            base_beta[0],
            base_beta[1],
            base_beta[2]
        );
        let step = 1e-4;
        for part in &audit.parts {
            let k = part.index;
            if k >= rho.len() {
                continue;
            }
            let mut plus = rho.clone();
            plus[k] += step;
            let mut minus = rho.clone();
            minus[k] -= step;
            match (components_at(&plus), components_at(&minus)) {
                (Some((cost_plus, plus_components)), Some((cost_minus, minus_components))) => {
                    let plus_beta = beta_at(&plus);
                    let minus_beta = beta_at(&minus);
                    eprintln!(
                        "[2695] rho {k} values: kkt base={:.12e} plus={:.12e} minus={:.12e}; \
                         logdet_h plus={:.12e} minus={:.12e}; beta plus-base={:.3e},{:.3e},{:.3e} \
                         minus-base={:.3e},{:.3e},{:.3e}",
                        base_components[3],
                        plus_components[3],
                        minus_components[3],
                        plus_components[1],
                        minus_components[1],
                        plus_beta[0] - base_beta[0],
                        plus_beta[1] - base_beta[1],
                        plus_beta[2] - base_beta[2],
                        minus_beta[0] - base_beta[0],
                        minus_beta[1] - base_beta[1],
                        minus_beta[2] - base_beta[2]
                    );
                    let fd = |idx: usize| (plus_components[idx] - minus_components[idx]) / (2.0 * step);
                    let analytic_kkt = part.total - (part.fixed_beta + part.logdet_h + part.logdet_s);
                    eprintln!(
                        "[2695] rho {k}: total analytic={:.9e} fd={:.9e}; fixed_beta analytic={:.9e} \
                         fd={:.9e}; logdet_h analytic={:.9e} (frozen {:.9e}, mode response {:.9e}) \
                         fd={:.9e}; logdet_s analytic={:.9e} fd={:.9e}; kkt analytic={:.9e} fd={:.9e}",
                        part.total,
                        (cost_plus - cost_minus) / (2.0 * step),
                        part.fixed_beta,
                        fd(0),
                        part.logdet_h,
                        part.frozen_logdet_h,
                        part.mode_response_logdet_h,
                        fd(1),
                        part.logdet_s,
                        fd(2),
                        analytic_kkt,
                        fd(3)
                    );
                }
                _ => eprintln!(
                    "[2695] rho {k}: a probe recorded no criterion components; analytic \
                     total={:.9e} fixed_beta={:.9e} logdet_h={:.9e} (frozen {:.9e}, mode \
                     response {:.9e}) logdet_s={:.9e}",
                    part.total,
                    part.fixed_beta,
                    part.logdet_h,
                    part.frozen_logdet_h,
                    part.mode_response_logdet_h,
                    part.logdet_s
                ),
            }
        }
    }
    // Discriminator: the rho 0 central difference with probes solved to a
    // tolerance tight enough that no one-step KKT correction remains to price.
    // With r → 0 the difference needs neither IFT correction term, so it is the
    // profiled derivative the analytic gradient must equal.
    {
        use gam_solve::estimate::outer_eval_capture::{
            enable_rho_outer_audit, take_rho_outer_audit,
        };
        let tight_options = crate::custom_family::BlockwiseFitOptions {
            inner_tol: 1e-12,
            outer_tol: 1e-12,
            ..options.clone()
        };
        let tight_at = |rho_probe: &Array1<f64>, mode: gam_problem::EvalMode| {
            enable_rho_outer_audit();
            let probe = crate::custom_family::evaluate_custom_family_joint_hyper_owned(
                &family_at(epsilon0, log_delta0),
                &specs,
                &tight_options,
                rho_probe,
                &layout_at(epsilon0, log_delta0),
                Some(&base.warm_start),
                mode,
            )
            .expect("tight exact-joint LAML evaluation")
            .result;
            let kkt = take_rho_outer_audit()
                .and_then(|probe_audit| probe_audit.criterion)
                .map_or(f64::NAN, |(_, components)| components[3]);
            (probe.objective, kkt, probe.inner_converged, probe.gradient)
        };
        let (tight_base_value, tight_base_kkt, tight_base_converged, tight_base_gradient) =
            tight_at(&rho, gam_problem::EvalMode::ValueAndGradient);
        for step in [1e-4, 1e-3] {
            let mut plus = rho.clone();
            plus[0] += step;
            let mut minus = rho.clone();
            minus[0] -= step;
            let (plus_value, plus_kkt, plus_converged, plus_gradient) =
                tight_at(&plus, gam_problem::EvalMode::ValueOnly);
            let (minus_value, minus_kkt, minus_converged, minus_gradient) =
                tight_at(&minus, gam_problem::EvalMode::ValueOnly);
            eprintln!(
                "[2695] tight rho 0 h={step:e}: fd={:.9e} (kkt plus={:.3e} minus={:.3e}, \
                 converged {} {}, gradient lengths {} {}); tight base value={:.12e} kkt={:.3e} \
                 converged {}, analytic rho 0={:.9e}",
                (plus_value - minus_value) / (2.0 * step),
                plus_kkt,
                minus_kkt,
                plus_converged,
                minus_converged,
                plus_gradient.len(),
                minus_gradient.len(),
                tight_base_value,
                tight_base_kkt,
                tight_base_converged,
                tight_base_gradient.get(0).copied().unwrap_or(f64::NAN)
            );
        }
    }
    let shape_difference = |axis: usize, h: f64| {
        let (plus, minus) = if axis == 0 {
            ((epsilon0 + h, log_delta0), (epsilon0 - h, log_delta0))
        } else {
            ((epsilon0, log_delta0 + h), (epsilon0, log_delta0 - h))
        };
        (value_at(plus.0, plus.1, &rho) - value_at(minus.0, minus.1, &rho)) / (2.0 * h)
    };
    let rho_difference = |k: usize, h: f64| {
        let mut plus = rho.clone();
        plus[k] += h;
        let mut minus = rho.clone();
        minus[k] -= h;
        (value_at(epsilon0, log_delta0, &plus) - value_at(epsilon0, log_delta0, &minus)) / (2.0 * h)
    };
    // Every component is printed before anything is asserted. The ρ components go
    // through the same evaluation path as the shape components, so they separate a
    // shape-axis defect from an evaluation-path defect. Each difference is taken at
    // two steps, so a step-size artefact shows as disagreement between them.
    let h = 1e-4;
    let mut mismatches = Vec::new();
    for k in 0..rho.len() + 2 {
        let (label, finite_difference, coarse) = if k < rho.len() {
            ("rho", rho_difference(k, h), rho_difference(k, 10.0 * h))
        } else {
            let axis = k - rho.len();
            (
                "shape",
                shape_difference(axis, h),
                shape_difference(axis, 10.0 * h),
            )
        };
        let analytic = base.gradient[k];
        eprintln!(
            "[2904] {label} component {k}: outer gradient={analytic:.9e}, finite difference \
             h={h:e} {finite_difference:.9e}, h={:e} {coarse:.9e}",
            10.0 * h
        );
        if (analytic - finite_difference).abs() > 1e-4 * finite_difference.abs().max(1.0) {
            mismatches.push(format!(
                "{label} component {k}: outer gradient={analytic}, finite difference={finite_difference}"
            ));
        }
    }
    assert!(mismatches.is_empty(), "outer gradient mismatches: {mismatches:?}");
}

/// Build a single-row survival LS family with the production default
/// derivative guard (1e-6) for monotonicity-floor probes.
fn survival_ls_default_guard_unit_family() -> SurvivalLocationScaleFamily {
    SurvivalLocationScaleFamily {
        n: 1,
        y: array![1.0],
        w: array![1.0],
        inverse_link: residual_distribution_inverse_link(ResidualDistribution::Gaussian),
        derivative_guard: DEFAULT_SURVIVAL_LOCATION_SCALE_DERIVATIVE_GUARD,
        x_time_entry: Arc::new(array![[1.0]]),
        x_time_exit: Arc::new(array![[1.0]]),
        x_time_deriv: Arc::new(array![[1.0]]),
        time_wiggle_knots: None,
        time_wiggle_degree: None,
        time_wiggle_ncols: 0,
        time_linear_constraints: lower_bound_constraints(&array![0.0]),
        x_threshold: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[
            1.0
        ]])),
        x_threshold_entry: None,
        x_threshold_deriv: None,
        x_log_sigma: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![[
            1.0
        ]])),
        x_log_sigma_entry: None,
        x_log_sigma_deriv: None,
        x_link_wiggle: None,
        wiggle_knots: None,
        wiggle_degree: None,
        location_log_time: None,
        entry_active: Arc::from(vec![true; 1]),
        policy: gam_runtime::resource::ResourcePolicy::default_library(),
        jeffreys_armed: true,
        baseline_theta_tangents: None,
    }
}

/// #1396 regression: the event Jacobian `g = d_raw + qdot` is formed as a
/// compensated subtraction of two near-equal-magnitude, opposite-sign operands
/// (the constrained `d_raw` and the unconstrained threshold/log-σ `qdot`). At a
/// feasible monotone boundary that cancellation can tip the reconstructed `g` a
/// hair below zero — strictly smaller in magnitude than the derivative guard —
/// which the monotonicity check must FLOOR to the guard rather than rejecting as
/// a non-monotone state (the `heart_failure_structural_time_small` abort). A
/// genuinely non-monotone state (g negative by far more than the guard) must
/// still hard-error.
#[test]
fn survival_ls_monotonicity_floors_near_cancellation_negative_velocity() {
    let family = survival_ls_default_guard_unit_family();
    let guard = family.derivative_guard;

    // A near-cancellation that lands g just barely negative: d_raw and qdot are
    // O(1) and opposite-signed, differing only at the ~1e-7 level — exactly the
    // boundary-cancellation regime. `survival_predictor_state` forms
    // g = compensated_difference(d_raw, -qdot1) = d_raw + qdot1.
    let d_raw = 1.0_f64;
    let qdot1 = -(1.0_f64 + 2.0e-7); // g = d_raw + qdot1 = -2.0e-7, within the guard band
    let state = survival_predictor_state(0.1, 0.2, d_raw, -0.3, -0.3, qdot1, 0.0, true);
    assert!(
        state.g < 0.0 && state.g.abs() < guard,
        "fixture must produce a tiny-negative velocity inside the guard band: g={}, guard={guard}",
        state.g,
    );
    let kernel = family
        .exact_row_kernel(0, state)
        .expect("near-cancellation negative velocity must be floored, not rejected")
        .expect("positive-weight row");
    // The #1396 property is that the row is ACCEPTED with a finite `log g`.
    // Since gam#2695 the guarded branch is the continued logarithm rather than
    // a substitution of `guard` for `g`, so the value is finite and BELOW
    // `log(guard)` — the whole point of the continuation is that leaving the
    // feasible region costs something instead of being free — and it is the
    // guarded channel's own value at this `g`, not at a different one.
    let expected =
        SurvivalLocationScaleFamily::log_with_derivatives_guarded(state.g, guard).0;
    assert!(
        kernel.log_g.is_finite() && (kernel.log_g - expected).abs() <= 1e-12,
        "a near-cancellation negative velocity must be admitted with the guarded \
         channel's own value: log_g={}, expected {expected}",
        kernel.log_g,
    );
    assert!(
        kernel.log_g < guard.ln(),
        "the continued branch must charge for g={} being below guard={guard}: \
         log_g={} is not below log(guard)={}",
        state.g,
        kernel.log_g,
        guard.ln(),
    );

    // A genuinely non-monotone state (g negative by far more than the guard)
    // must still be rejected — the floor does not mask real violations.
    let bad_state = survival_predictor_state(0.1, 0.2, 1.0, -0.3, -0.3, -1.5, 0.0, true);
    assert!(
        bad_state.g < -guard,
        "fixture must produce a large-negative velocity below -guard: g={}",
        bad_state.g,
    );
    let err = family
        .exact_row_kernel(0, bad_state)
        .expect_err("a genuinely non-monotone velocity must hard-error");
    assert!(
        err.contains("monotonicity violated"),
        "unexpected error for non-monotone velocity: {err}",
    );
}

/// Build a fully time-varying, non-wiggle survival LS family whose three
/// blocks are single-column designs carrying the fixture primaries
/// verbatim (every block coefficient is 1), so all nine kernel channels —
/// including the entry and derivative threshold/log-sigma channels — are
/// live and mutually distinct.
fn survival_ls_joint_oracle_family(
    inverse_link: &InverseLink,
    primaries: &[[f64; SLS_ROW_K]],
    event: &[f64],
    weight: &[f64],
) -> SurvivalLocationScaleFamily {
    let n = primaries.len();
    let col = |ch: usize| Array2::from_shape_fn((n, 1), |(r, _)| primaries[r][ch]);
    let dense =
        |ch: usize| DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(col(ch)));
    SurvivalLocationScaleFamily {
        n,
        y: Array1::from(event.to_vec()),
        w: Array1::from(weight.to_vec()),
        inverse_link: inverse_link.clone(),
        derivative_guard: 1e-8,
        x_time_entry: Arc::new(col(0)),
        x_time_exit: Arc::new(col(1)),
        x_time_deriv: Arc::new(col(2)),
        time_wiggle_knots: None,
        time_wiggle_degree: None,
        time_wiggle_ncols: 0,
        time_linear_constraints: lower_bound_constraints(&array![0.0]),
        x_threshold: dense(3),
        x_threshold_entry: Some(dense(4)),
        x_threshold_deriv: Some(dense(5)),
        x_log_sigma: dense(6),
        x_log_sigma_entry: Some(dense(7)),
        x_log_sigma_deriv: Some(dense(8)),
        x_link_wiggle: None,
        wiggle_knots: None,
        wiggle_degree: None,
        location_log_time: None,
        entry_active: Arc::from(vec![true; n]),
        policy: gam_runtime::resource::ResourcePolicy::default_library(),
        jeffreys_armed: true,
        baseline_theta_tangents: None,
    }
}

/// Block states matching [`survival_ls_joint_oracle_family`]: every block
/// coefficient is 1, and the eta vectors carry the stacked layout
/// `validate_joint_states` expects for time-varying blocks. The time block
/// stacks `[entry; exit; derivative]` (matching the solver design's
/// `MultiChannelOperator` order), while the threshold / log-sigma blocks stack
/// `[exit; entry; derivative]` — exactly the conventions the production
/// `prepare.rs` stacking and `validate_joint_states` slicing use (gam#1396).
fn survival_ls_joint_oracle_states(primaries: &[[f64; SLS_ROW_K]]) -> Vec<ParameterBlockState> {
    let n = primaries.len();
    let stacked = |first: usize, second: usize, deriv: usize| {
        let mut eta = Array1::<f64>::zeros(3 * n);
        for i in 0..n {
            eta[i] = primaries[i][first];
            eta[n + i] = primaries[i][second];
            eta[2 * n + i] = primaries[i][deriv];
        }
        eta
    };
    vec![
        // Time block: `[entry(ch0); exit(ch1); deriv(ch2)]`.
        ParameterBlockState {
            beta: array![1.0],
            eta: stacked(0, 1, 2),
        },
        // Threshold block: `[exit(ch3); entry(ch4); deriv(ch5)]`.
        ParameterBlockState {
            beta: array![1.0],
            eta: stacked(3, 4, 5),
        },
        // Log-sigma block: `[exit(ch6); entry(ch7); deriv(ch8)]`.
        ParameterBlockState {
            beta: array![1.0],
            eta: stacked(6, 7, 8),
        },
    ]
}

/// The hand-derived analytic joint-Hessian directional derivative
/// (`exact_newton_joint_hessian_directional_derivative_from_parts`) must agree
/// with the jet-tower-certified generic row-kernel directional derivative on a
/// FULLY TIME-VARYING family — i.e. with the derivative threshold/log-sigma
/// channels (the velocity / `qdot` coordinate) live. The pre-existing FD
/// coverage only exercises non-time-varying fixtures, where the velocity
/// coordinate is inert, so it cannot witness a dropped `qdot` third-order
/// contribution.
///
/// #932: `row_kernel_directional_supported()` is now enabled for non-wiggle
/// rows, so the row-kernel reference below is exactly the path a production fit
/// takes — and the generic row-kernel directional derivative now consumes the
/// PACKED `OneSeed<9>` scalar (no dense `Tower4<9>`). This test pins that packed
/// path against the hand path to 1e-7, so enabling the gate is behaviour-
/// preserving; both call sites are invoked explicitly here, independent of the
/// gate.
#[test]
fn survival_ls_joint_directional_derivative_matches_tower_time_varying() {
    let join_result = std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(survival_ls_joint_directional_derivative_time_varying_body)
        .expect("spawn wide-stack directional-derivative thread")
        .join();
    assert!(
        join_result.is_ok(),
        "survival LS joint directional-derivative time-varying oracle thread must complete"
    );
}

fn survival_ls_joint_directional_derivative_time_varying_body() {
    use crate::row_kernel::{RowSet, row_kernel_directional_derivative_generic};

    let primaries: Vec<[f64; SLS_ROW_K]> = vec![
        [0.2, 0.9, 1.3, 0.6, 0.4, 0.25, 0.3, 0.1, -0.2],
        [-0.4, 0.5, 0.9, -0.8, -0.5, 0.4, -0.25, 0.35, 0.3],
        [1.4, 2.1, 0.8, -1.1, -0.9, 0.2, 0.45, 0.55, -0.35],
        [0.1, 0.6, 1.0, 0.3, 0.2, -0.3, -0.2, 0.15, 0.25],
    ];
    let event = [1.0, 1.0, 1.0, 0.35];
    let weight = [1.0, 1.2, 1.1, 1.3];

    for distribution in [
        ResidualDistribution::Gaussian,
        ResidualDistribution::Gumbel,
        ResidualDistribution::Logistic,
    ] {
        let inverse_link = residual_distribution_inverse_link(distribution);
        let family = survival_ls_joint_oracle_family(&inverse_link, &primaries, &event, &weight);
        let states = survival_ls_joint_oracle_states(&primaries);
        let dynamic = family
            .build_dynamic_geometry(&states)
            .expect("dynamic geometry");
        let kernel = SurvivalLsRowKernel {
            family: &family,
            dynamic: &dynamic,
            deriv_log_scale: 0.0,
            offsets: family.joint_block_offsets(),
        };
        for direction in [
            array![0.7, -0.5, 0.9],
            array![-1.1, 0.8, 0.3],
            array![0.4, 1.2, -0.6],
            array![1.0, 0.0, 0.0],
            array![0.0, 1.0, 0.0],
            array![0.0, 0.0, 1.0],
        ] {
            let dir_slice = direction.as_slice().expect("contiguous direction");
            let reference =
                row_kernel_directional_derivative_generic(&kernel, &RowSet::All, dir_slice)
                    .expect("tower-certified directional derivative");
            let hand = family
                .exact_newton_joint_hessian_directional_derivative_rescaled_from_parts(
                    &direction, &dynamic, 0.0,
                )
                .expect("hand directional derivative")
                .expect("hand directional derivative present");
            assert_eq!(reference.dim(), hand.dim(), "directional dH shape");
            for ((a, b), &want) in reference.indexed_iter() {
                let got = hand[[a, b]];
                assert!(
                    (got - want).abs() <= 1e-7 * (1.0 + want.abs()),
                    "{distribution:?} dir={direction} joint directional dH[{a}][{b}] mismatch: \
                     hand={got} tower-reference={want}"
                );
            }
        }
    }
}

fn packed_sls_dense(
    family: &SurvivalLocationScaleFamily,
    states: &[ParameterBlockState],
    deriv_log_scale: f64,
) -> Array2<f64> {
    let dynamic = family
        .build_dynamic_geometry(states)
        .expect("packed SLS dynamic geometry");
    match family
        .survival_ls_coefficient_hessian(
            &dynamic,
            deriv_log_scale,
            None,
            SlsCoefficientHessianTarget::DenseFull,
        )
        .expect("packed SLS dense Hessian")
    {
        SlsCoefficientHessian::DenseFull(dense) => dense,
        _ => panic!("dense target returned another packed SLS shape"),
    }
}

/// #932: packed coefficient-level guard for the time-varying joint Hessian
/// across every residual distribution.
///
/// `survival_ls_row_kernel_matches_packed_coefficient_lowering` (#921) pins the
/// generic row-kernel joint Hessian (`row_kernel_hessian_dense`, sourced from
/// the once-written `sls_row_nll` through `Order2<9>`) to the packed coefficient
/// lowering. But that fixture is Gaussian-only and uses the simple block shape
/// (`x_{threshold,log_sigma}_{entry,deriv} = None`), so it only exercises the
/// smallest alias-resolved plan. Fully time-varying designs exercise all 24
/// structural pairs, including derivative-design cross terms — exactly the #736
/// dropped/sign-flipped genus — which previously had only a per-row oracle
/// (`survival_ls_joint_row_kernel_agrees_with_jet_tower_program_all_channels`),
/// never assembled into the joint matrix and compared.
///
/// This fills that gap. `survival_ls_joint_oracle_family` populates every
/// entry/deriv design, so the packed plan retains all 24 groups; the generic
/// engine builds the same joint Hessian from the single-sourced row
/// NLL. They must agree to ~1e-9 (no FD: both are analytic), for
/// Gaussian / Gumbel (Weibull AFT) / Logistic (log-logistic AFT). A dropped
/// structural pair shifts a joint entry well outside 1e-9 and fails loudly.
#[test]
fn survival_ls_time_varying_joint_hessian_matches_single_sourced_tower_932() {
    let join_result = std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(survival_ls_time_varying_joint_hessian_tower_body)
        .expect("spawn wide-stack assembler-tower oracle thread")
        .join();
    assert!(
        join_result.is_ok(),
        "survival LS time-varying assembler-vs-tower oracle thread must complete"
    );
}

fn survival_ls_time_varying_joint_hessian_tower_body() {
    use crate::row_kernel::{
        RowSet, build_row_kernel_cache, row_kernel_gradient, row_kernel_hessian_dense,
        row_kernel_log_likelihood,
    };

    // Same nine-channel fixture the all-channels per-row oracle uses: exact
    // deaths, right-censored rows, deep / effectively-absent left truncation,
    // extreme exit tails, and a fractional event weight — every channel and
    // cross block populated, all clear of the monotonicity guard.
    let primaries: Vec<[f64; SLS_ROW_K]> = vec![
        [0.2, 0.9, 1.3, 0.6, 0.4, 0.25, 0.3, 0.1, -0.2],
        [-0.4, 0.5, 0.9, -0.8, -0.5, 0.4, -0.25, 0.35, 0.3],
        [-6.5, 5.6, 1.1, -0.7, -0.3, -0.15, 0.2, 0.4, 0.1],
        [-1.0, -5.2, 0.7, 0.5, 0.6, 0.3, -0.1, -0.3, 0.25],
        [1.4, 2.1, 0.8, -1.1, -0.9, 0.2, 0.45, 0.55, -0.35],
        [0.1, 0.6, 1.0, 0.3, 0.2, -0.3, -0.2, 0.15, 0.25],
    ];
    let event = [1.0, 0.0, 1.0, 0.0, 1.0, 0.35];
    let weight = [1.0, 0.8, 1.2, 0.9, 1.1, 1.3];

    for distribution in [
        ResidualDistribution::Gaussian,
        ResidualDistribution::Gumbel,
        ResidualDistribution::Logistic,
    ] {
        let inverse_link = residual_distribution_inverse_link(distribution);
        let family = survival_ls_joint_oracle_family(&inverse_link, &primaries, &event, &weight);
        // Sanity: this fixture must drive the time-varying assembler branches.
        assert!(
            family.x_threshold_entry.is_some()
                && family.x_threshold_deriv.is_some()
                && family.x_log_sigma_entry.is_some()
                && family.x_log_sigma_deriv.is_some()
                && family.x_link_wiggle.is_none(),
            "fixture must populate every entry/deriv design and no link-wiggle so the \
             assembler takes its time-varying branches"
        );
        let states = survival_ls_joint_oracle_states(&primaries);

        let dynamic = family
            .build_dynamic_geometry(&states)
            .expect("dynamic geometry");
        let kernel = SurvivalLsRowKernel {
            family: &family,
            dynamic: &dynamic,
            deriv_log_scale: 0.0,
            offsets: family.joint_block_offsets(),
        };

        // Single-sourced tower joint Hessian: row kernel (Order2<9> over
        // sls_row_nll) → dense block assembly.
        let cache = build_row_kernel_cache(&kernel, &RowSet::All).expect("row kernel cache");
        let h_tower = row_kernel_hessian_dense(&kernel, &cache, &RowSet::All)
            .expect("single-sourced tower row-kernel Hessian");

        let h_packed = packed_sls_dense(&family, &states, 0.0);

        assert_eq!(
            h_tower.dim(),
            h_packed.dim(),
            "{distribution:?}: joint Hessian shape mismatch"
        );
        for ((a, b), &packed) in h_packed.indexed_iter() {
            let tower = h_tower[[a, b]];
            assert!(
                (tower - packed).abs() <= 1e-9 * (1.0 + packed.abs()),
                "{distribution:?}: joint Hessian [{a}][{b}] packed {packed} != \
                 generic single-sourced tower {tower}"
            );
        }

        // Gradient: the single-sourced engine's ∇(nll) must assemble at the
        // joint coefficient dimension and stay finite (the gradient and Hessian
        // share the one cache, so a consistent triple).
        let g_tower = row_kernel_gradient(&kernel, &cache, &RowSet::All);
        assert_eq!(
            g_tower.len(),
            *kernel.offsets.last().unwrap(),
            "{distribution:?}: gradient dimension"
        );
        assert!(
            g_tower.iter().all(|v| v.is_finite()),
            "{distribution:?}: single-sourced gradient must be finite"
        );

        // Log-likelihood consistency: the engine's ℓ = −Σ nll_i must match the
        // bespoke per-row `exact_row_kernel(row).log_likelihood()` sum.
        let ll_tower = row_kernel_log_likelihood(&cache, &RowSet::All);
        let mut ll_bespoke = 0.0;
        for i in 0..family.n {
            let state = family.row_predictor_state_at(&dynamic, i);
            if let Some(k) = family.exact_row_kernel(i, state).expect("row kernel") {
                ll_bespoke += k.log_likelihood_at(&state);
            }
        }
        assert!(
            (ll_tower - ll_bespoke).abs() <= 1e-9 * (1.0 + ll_bespoke.abs()),
            "{distribution:?}: log-likelihood single-sourced {ll_tower} != bespoke {ll_bespoke}"
        );
    }
}

/// #932: the production survival-LS log-likelihood block GRADIENT
/// (`evaluate_log_likelihood_and_block_gradients` — the LIVE outer-Newton
/// gradient path; the sparse hand assembler is the live joint-Hessian path as a
/// measured perf exception) must equal the single-sourced row-kernel gradient.
///
/// The joint Hessian is now pinned to the tower (the time-varying assembler
/// oracle above + the #921 simple-shape oracle), and the gradient-vs-FD SAS
/// test covers one link, but no exact oracle pinned the bespoke block gradient
/// to `row_kernel_gradient` (built from the same `sls_row_nll` the Hessian uses)
/// across distributions and the time-varying shape. `survival_joint_gradient
/// _evaluation_matches_evaluate_block_gradients` only checks the bespoke path
/// against itself.
///
/// `row_kernel_gradient` returns ∇(nll) = −∇ℓ (the cached per-row jets are of
/// the negative log-likelihood, pulled back), while
/// `evaluate_log_likelihood_and_block_gradients` returns the log-likelihood
/// gradient ∇ℓ; both block orders are `[time, threshold, log_sigma]`
/// (`block_gradients = vec![grad_time, grad_t, grad_ls]` and
/// `joint_block_offsets`), so the flattened bespoke ∇ℓ must equal `−g_tower`
/// to ~1e-9, for Gaussian / Gumbel / Logistic on the every-channel fixture. A
/// dropped term in the hand block gradient now fails loudly.
#[test]
fn survival_ls_block_gradient_matches_single_sourced_tower_932() {
    let join_result = std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(survival_ls_block_gradient_tower_body)
        .expect("spawn wide-stack gradient oracle thread")
        .join();
    assert!(
        join_result.is_ok(),
        "survival LS block-gradient-vs-tower oracle thread must complete"
    );
}

fn survival_ls_block_gradient_tower_body() {
    use crate::row_kernel::{RowSet, build_row_kernel_cache, row_kernel_gradient};

    let primaries: Vec<[f64; SLS_ROW_K]> = vec![
        [0.2, 0.9, 1.3, 0.6, 0.4, 0.25, 0.3, 0.1, -0.2],
        [-0.4, 0.5, 0.9, -0.8, -0.5, 0.4, -0.25, 0.35, 0.3],
        [-6.5, 5.6, 1.1, -0.7, -0.3, -0.15, 0.2, 0.4, 0.1],
        [-1.0, -5.2, 0.7, 0.5, 0.6, 0.3, -0.1, -0.3, 0.25],
        [1.4, 2.1, 0.8, -1.1, -0.9, 0.2, 0.45, 0.55, -0.35],
        [0.1, 0.6, 1.0, 0.3, 0.2, -0.3, -0.2, 0.15, 0.25],
    ];
    let event = [1.0, 0.0, 1.0, 0.0, 1.0, 0.35];
    let weight = [1.0, 0.8, 1.2, 0.9, 1.1, 1.3];

    for distribution in [
        ResidualDistribution::Gaussian,
        ResidualDistribution::Gumbel,
        ResidualDistribution::Logistic,
    ] {
        let inverse_link = residual_distribution_inverse_link(distribution);
        let family = survival_ls_joint_oracle_family(&inverse_link, &primaries, &event, &weight);
        let states = survival_ls_joint_oracle_states(&primaries);

        // Single-sourced tower gradient (∇nll = −∇ℓ).
        let dynamic = family
            .build_dynamic_geometry(&states)
            .expect("dynamic geometry");
        let kernel = SurvivalLsRowKernel {
            family: &family,
            dynamic: &dynamic,
            deriv_log_scale: 0.0,
            offsets: family.joint_block_offsets(),
        };
        let cache = build_row_kernel_cache(&kernel, &RowSet::All).expect("row kernel cache");
        let g_tower_nll = row_kernel_gradient(&kernel, &cache, &RowSet::All);

        // Bespoke production block gradients (∇ℓ), flattened in the joint
        // [time, threshold, log_sigma] layout.
        let (_ll, block_gradients) = family
            .evaluate_log_likelihood_and_block_gradients(&states)
            .expect("bespoke block gradients");
        let offsets = family.joint_block_offsets();
        let total = *offsets.last().unwrap();
        let mut g_bespoke_ll = vec![0.0_f64; total];
        let mut pos = 0usize;
        for block in &block_gradients {
            for &v in block.iter() {
                g_bespoke_ll[pos] = v;
                pos += 1;
            }
        }
        assert_eq!(
            pos, total,
            "{distribution:?}: flattened bespoke gradient width {pos} != joint total {total}"
        );
        assert_eq!(
            g_tower_nll.len(),
            total,
            "{distribution:?}: tower gradient width"
        );

        // ∇ℓ_bespoke == −∇nll_tower.
        for i in 0..total {
            let bespoke = g_bespoke_ll[i];
            let tower = -g_tower_nll[i];
            assert!(
                (bespoke - tower).abs() <= 1e-9 * (1.0 + tower.abs()),
                "{distribution:?}: block gradient[{i}] bespoke ∇ℓ {bespoke:.9e} != \
                 single-sourced −∇nll {tower:.9e}"
            );
        }
    }
}

mod derivative_identities;
mod packed_hessian_directional;
mod time_block_identification;

fn survival_exact_newton_test_familywith_inverse_link(
    inverse_link: InverseLink,
) -> SurvivalLocationScaleFamily {
    SurvivalLocationScaleFamily {
        inverse_link,
        ..survival_exact_newton_test_family()
    }
}

fn survival_exact_newton_rebuild_states(
    beta_time: &Array1<f64>,
    beta_threshold: &Array1<f64>,
    beta_log_sigma: &Array1<f64>,
) -> Vec<ParameterBlockState> {
    vec![
        ParameterBlockState {
            beta: beta_time.clone(),
            eta: array![
                beta_time[0],
                beta_time[0],
                beta_time[0],
                1.2 * beta_time[0],
                0.9 * beta_time[0],
                1.4 * beta_time[0],
                beta_time[0] + 0.5,
                beta_time[0] + 0.7,
                beta_time[0] + 0.6
            ],
        },
        ParameterBlockState {
            beta: beta_threshold.clone(),
            eta: array![
                beta_threshold[0],
                0.4 * beta_threshold[0],
                -0.6 * beta_threshold[0]
            ],
        },
        ParameterBlockState {
            beta: beta_log_sigma.clone(),
            eta: array![
                beta_log_sigma[0],
                -0.3 * beta_log_sigma[0],
                0.5 * beta_log_sigma[0]
            ],
        },
    ]
}

fn survival_outergradient_testspecs() -> Vec<ParameterBlockSpec> {
    vec![
        ParameterBlockSpec {
            name: "time_transform".to_string(),
            design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![
                [1.0],
                [1.0],
                [1.0],
                [1.2],
                [0.9],
                [1.4],
                [1.0],
                [1.0],
                [1.0]
            ])),
            offset: Array1::zeros(9),
            penalties: vec![PenaltyMatrix::Dense(Array2::eye(1))],
            initial_log_lambdas: array![0.0],
            initial_beta: Some(array![0.2]),
            ..ParameterBlockSpec::defaults()
        },
        ParameterBlockSpec {
            name: "threshold".to_string(),
            design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![
                [1.0],
                [0.4],
                [-0.6]
            ])),
            offset: Array1::zeros(3),
            initial_beta: Some(array![0.35]),
            ..ParameterBlockSpec::defaults()
        },
        ParameterBlockSpec {
            name: "log_sigma".to_string(),
            design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![
                [1.0],
                [-0.3],
                [0.5]
            ])),
            offset: Array1::zeros(3),
            initial_beta: Some(array![-0.15]),
            ..ParameterBlockSpec::defaults()
        },
    ]
}

fn survival_non_probit_test_links() -> Vec<(&'static str, InverseLink)> {
    vec![
        (
            "logistic",
            residual_distribution_inverse_link(ResidualDistribution::Logistic),
        ),
        (
            "cloglog",
            residual_distribution_inverse_link(ResidualDistribution::Gumbel),
        ),
        (
            "sas",
            InverseLink::Sas(
                state_from_sasspec(SasLinkSpec {
                    initial_epsilon: 0.1,
                    initial_log_delta: -0.2,
                })
                .expect("sas state"),
            ),
        ),
        (
            "beta-logistic",
            InverseLink::BetaLogistic(
                state_from_beta_logisticspec(SasLinkSpec {
                    initial_epsilon: 0.05,
                    initial_log_delta: 0.1,
                })
                .expect("beta-logistic state"),
            ),
        ),
    ]
}

#[test]
fn survival_exact_row_kernel_rejects_invalid_event_target_instead_of_clamping() {
    let mut family = survival_exact_newton_test_family();
    family.y[0] = 1.5;
    let states = survival_exact_newton_rebuild_states(&array![0.1], &array![0.2], &array![-0.15]);
    let err = match family.log_likelihood_only(&states) {
        Ok(_) => panic!("invalid event target should error"),
        Err(err) => err,
    };
    assert!(
        err.contains("event target must lie in [0,1]"),
        "expected explicit event-target validation error, got: {err}"
    );
}

#[test]
fn exact_newton_block_directional_derivatives_matchfd_for_non_probit_links() {
    let extracthessian = |eval: FamilyEvaluation, block_idx: usize| -> Array2<f64> {
        match &eval.blockworking_sets[block_idx] {
            BlockWorkingSet::ExactNewton { hessian, .. } => hessian.to_dense(),
            BlockWorkingSet::Diagonal { .. } | BlockWorkingSet::NaturalDiagonal { .. } => {
                panic!("expected exact newton block")
            }
        }
    };

    let beta_time = array![0.2];
    let beta_threshold = array![0.35];
    let beta_log_sigma = array![-0.15];
    let eps = 1e-6;

    for (label, inverse_link) in survival_non_probit_test_links() {
        let family = survival_exact_newton_test_familywith_inverse_link(inverse_link);
        let states =
            survival_exact_newton_rebuild_states(&beta_time, &beta_threshold, &beta_log_sigma);
        let base_eval = family.evaluate(&states).expect("base eval");

        for (block_idx, direction) in [
            (SurvivalLocationScaleFamily::BLOCK_TIME, array![1.0]),
            (SurvivalLocationScaleFamily::BLOCK_THRESHOLD, array![1.0]),
            (SurvivalLocationScaleFamily::BLOCK_LOG_SIGMA, array![1.0]),
        ] {
            let analytic = family
                .exact_newton_hessian_directional_derivative(&states, block_idx, &direction)
                .expect("analytic dH")
                .expect("expected exact dH");

            let mut beta_time_plus = beta_time.clone();
            let mut beta_threshold_plus = beta_threshold.clone();
            let mut beta_log_sigma_plus = beta_log_sigma.clone();
            match block_idx {
                SurvivalLocationScaleFamily::BLOCK_TIME => {
                    beta_time_plus += &(eps * &direction);
                }
                SurvivalLocationScaleFamily::BLOCK_THRESHOLD => {
                    beta_threshold_plus += &(eps * &direction);
                }
                SurvivalLocationScaleFamily::BLOCK_LOG_SIGMA => {
                    beta_log_sigma_plus += &(eps * &direction);
                }
                _ => panic!("unexpected block"),
            }

            let plus_states = survival_exact_newton_rebuild_states(
                &beta_time_plus,
                &beta_threshold_plus,
                &beta_log_sigma_plus,
            );
            let h_plus =
                extracthessian(family.evaluate(&plus_states).expect("plus eval"), block_idx);
            let h_base = extracthessian(base_eval.clone(), block_idx);
            let fd = (h_plus - h_base) / eps;
            gam_test_support::assert_matrix_derivativefd(
                &fd,
                &analytic,
                5e-4,
                &format!("survival {label} block {} dH", block_idx),
            );
        }
    }
}

#[test]
fn joint_exact_newton_hessian_matches_negative_gradient_jacobian_for_non_probit_links() {
    let beta_time = array![0.2];
    let beta_threshold = array![0.35];
    let beta_log_sigma = array![-0.15];
    let eps = 1e-6;

    for (label, inverse_link) in survival_non_probit_test_links() {
        let family = survival_exact_newton_test_familywith_inverse_link(inverse_link);
        let states =
            survival_exact_newton_rebuild_states(&beta_time, &beta_threshold, &beta_log_sigma);
        let analytic = family
            .exact_newton_joint_hessian(&states)
            .expect("joint exact hessian")
            .expect("expected exact joint hessian");

        let flattengrad = |eval: FamilyEvaluation| -> Array1<f64> {
            let mut out = Array1::<f64>::zeros(3);
            for (block_idx, slot) in out.iter_mut().enumerate() {
                *slot = match &eval.blockworking_sets[block_idx] {
                    BlockWorkingSet::ExactNewton { gradient, .. } => gradient[0],
                    BlockWorkingSet::Diagonal { .. }
                    | BlockWorkingSet::NaturalDiagonal { .. } => {
                        panic!("expected exact newton block")
                    }
                };
            }
            out
        };

        let mut fd = Array2::<f64>::zeros((3, 3));
        for j in 0..3 {
            let mut beta_time_plus = beta_time.clone();
            let mut beta_threshold_plus = beta_threshold.clone();
            let mut beta_log_sigma_plus = beta_log_sigma.clone();
            let mut beta_time_minus = beta_time.clone();
            let mut beta_threshold_minus = beta_threshold.clone();
            let mut beta_log_sigma_minus = beta_log_sigma.clone();
            match j {
                0 => {
                    beta_time_plus[0] += eps;
                    beta_time_minus[0] -= eps;
                }
                1 => {
                    beta_threshold_plus[0] += eps;
                    beta_threshold_minus[0] -= eps;
                }
                2 => {
                    beta_log_sigma_plus[0] += eps;
                    beta_log_sigma_minus[0] -= eps;
                }
                other => panic!("FD probe block {other} out of range (expected 0..3)"),
            }
            let grad_plus = flattengrad(
                family
                    .evaluate(&survival_exact_newton_rebuild_states(
                        &beta_time_plus,
                        &beta_threshold_plus,
                        &beta_log_sigma_plus,
                    ))
                    .expect("eval plus"),
            );
            let grad_minus = flattengrad(
                family
                    .evaluate(&survival_exact_newton_rebuild_states(
                        &beta_time_minus,
                        &beta_threshold_minus,
                        &beta_log_sigma_minus,
                    ))
                    .expect("eval minus"),
            );
            let col = -(grad_plus - grad_minus) / (2.0 * eps);
            fd.column_mut(j).assign(&col);
        }

        gam_test_support::assert_matrix_derivativefd(
            &fd,
            &analytic,
            2e-4,
            &format!("survival {label} joint H"),
        );
    }
}

#[test]
fn joint_exact_newton_score_matches_loglikelihoodfd_for_non_probit_links() {
    let beta_time = array![0.2];
    let beta_threshold = array![0.35];
    let beta_log_sigma = array![-0.15];
    let eps = 1e-6;

    for (label, inverse_link) in survival_non_probit_test_links() {
        let family = survival_exact_newton_test_familywith_inverse_link(inverse_link);
        let states =
            survival_exact_newton_rebuild_states(&beta_time, &beta_threshold, &beta_log_sigma);
        let eval = family.evaluate(&states).expect("evaluate");
        let analytic = Array1::from_vec(vec![
            match &eval.blockworking_sets[SurvivalLocationScaleFamily::BLOCK_TIME] {
                BlockWorkingSet::ExactNewton { gradient, .. } => gradient[0],
                _ => panic!("expected exact newton block"),
            },
            match &eval.blockworking_sets[SurvivalLocationScaleFamily::BLOCK_THRESHOLD] {
                BlockWorkingSet::ExactNewton { gradient, .. } => gradient[0],
                _ => panic!("expected exact newton block"),
            },
            match &eval.blockworking_sets[SurvivalLocationScaleFamily::BLOCK_LOG_SIGMA] {
                BlockWorkingSet::ExactNewton { gradient, .. } => gradient[0],
                _ => panic!("expected exact newton block"),
            },
        ]);

        let objective = |bt: &Array1<f64>, bth: &Array1<f64>, bls: &Array1<f64>| -> f64 {
            family
                .evaluate(&survival_exact_newton_rebuild_states(bt, bth, bls))
                .expect("eval objective")
                .log_likelihood
        };

        let mut fd = Array1::<f64>::zeros(3);
        fd[0] = (objective(
            &array![beta_time[0] + eps],
            &beta_threshold,
            &beta_log_sigma,
        ) - objective(
            &array![beta_time[0] - eps],
            &beta_threshold,
            &beta_log_sigma,
        )) / (2.0 * eps);
        fd[1] = (objective(
            &beta_time,
            &array![beta_threshold[0] + eps],
            &beta_log_sigma,
        ) - objective(
            &beta_time,
            &array![beta_threshold[0] - eps],
            &beta_log_sigma,
        )) / (2.0 * eps);
        fd[2] = (objective(
            &beta_time,
            &beta_threshold,
            &array![beta_log_sigma[0] + eps],
        ) - objective(
            &beta_time,
            &beta_threshold,
            &array![beta_log_sigma[0] - eps],
        )) / (2.0 * eps);

        for j in 0..3 {
            let abs = (analytic[j] - fd[j]).abs();
            if analytic[j].abs().max(fd[j].abs()) >= 1e-8 {
                assert_eq!(
                    analytic[j].signum(),
                    fd[j].signum(),
                    "survival {label} joint score sign mismatch at {j}: analytic={} fd={}",
                    analytic[j],
                    fd[j]
                );
            }
            assert!(
                abs <= 1e-5,
                "survival {label} joint score mismatch at {j}: analytic={} fd={} abs={}",
                analytic[j],
                fd[j],
                abs
            );
        }
    }
}

#[test]
fn joint_exact_newton_log_sigma_block_matches_fd_in_far_exp_tail() {
    // Row 1 (censored, x_t = 0.4, x_σ = −0.3) is outside f64's range at this
    // fixture: η_t = 0.4·1.01e303 = 4.06e302 and η_σ = −210.3, so its index
    // `u = (h − η_t)·e^{−η_σ} ≈ −4.06e302 · 2.15e91 ≈ −8.7e393` overflows to
    // −∞. Its curvature weight then comes out as NaN (seen at the FD points
    // `β_σ = 701 ± 1e-4`), which the dense Hessian assembly refuses by name
    // (#3650) instead of silently zeroing it. The row carries nothing the test
    // pins (the score below is rows 0 and 2 only, and `log S(−∞) = 0`), so it
    // is given prior weight 0, which drops it exactly at the row-kernel entry
    // (`w <= 0` builds no kernel) on every path.
    let mut family = survival_exact_newton_test_family();
    family.w[1] = 0.0;
    let beta_time = array![0.2];
    let beta_threshold = array![0.1 * crate::sigma_link::safe_exp(700.0)];
    let beta_log_sigma0 = 701.0_f64;
    let beta_log_sigma = array![beta_log_sigma0];

    let states = survival_exact_newton_rebuild_states(&beta_time, &beta_threshold, &beta_log_sigma);
    let eval = family.evaluate(&states).expect("evaluate");
    let (analytic_score, analytic_info) =
        match &eval.blockworking_sets[SurvivalLocationScaleFamily::BLOCK_LOG_SIGMA] {
            BlockWorkingSet::ExactNewton { gradient, hessian } => {
                (gradient[0], hessian.to_dense()[[0, 0]])
            }
            _ => panic!("expected exact newton log-sigma block"),
        };

    let objective = |beta_ls: &Array1<f64>| -> f64 {
        family
            .evaluate(&survival_exact_newton_rebuild_states(
                &beta_time,
                &beta_threshold,
                beta_ls,
            ))
            .expect("eval objective")
            .log_likelihood
    };
    let score_at = |beta_ls: f64| -> f64 {
        let eval = family
            .evaluate(&survival_exact_newton_rebuild_states(
                &beta_time,
                &beta_threshold,
                &array![beta_ls],
            ))
            .expect("eval score");
        match &eval.blockworking_sets[SurvivalLocationScaleFamily::BLOCK_LOG_SIGMA] {
            BlockWorkingSet::ExactNewton { gradient, .. } => gradient[0],
            _ => panic!("expected exact newton log-sigma block"),
        }
    };
    let h = 1e-4;
    let ll_plus = objective(&array![beta_log_sigma0 + h]);
    let ll_minus = objective(&array![beta_log_sigma0 - h]);
    let score_fd = (ll_plus - ll_minus) / (2.0 * h);
    let info_fd = -(score_at(beta_log_sigma0 + h) - score_at(beta_log_sigma0 - h)) / (2.0 * h);

    // The scale divides the time transform too (#2695), so at this fixture the
    // far-tail rows are moderate again: row 2 has u0 ≈ u1 ≈ 3.7e150 but its
    // entry and exit indices differ only by the scaled time gap
    // `(h1 − h0)·e^{−η_σ} ≈ 5e−154`, and the log-sigma score is O(1)
    // (≈ −2.168: −0.970 from row 0, −1.198 from row 2, of which the
    // `u·δu ≈ 1.8e−3` share is what the #2342 regroup must carry). `|ℓ| ≈ 7e2`
    // comes from the event log-densities' `−η_σ` terms.
    //
    // Central-difference FD error at h=1e-4: the score's truncation is
    // `h²/6·|ℓ'''| = O(1e-9)` and its rounding `ε·|ℓ|/h ≈ 1.6e-9`. A second
    // difference of `ℓ` would lose `ε·|ℓ|/h² ≈ 1.6e-5` to rounding against an
    // O(3e-2) information, so the information is checked against the central
    // difference of the analytic score instead (rounding `ε·|score|/h ≈ 5e-12`),
    // which the first assertion pins to the objective. A score that drops the
    // regroup's scaled time gap is off by `1.2·u·δu/2 ≈ 1.1e-3` and fails the
    // first bound by five orders; the sign checks are kept absolute.
    const SCORE_REL_TOL: f64 = 1e-8;
    const INFO_REL_TOL: f64 = 1e-6;
    assert_eq!(
        analytic_score.signum(),
        score_fd.signum(),
        "survival log-sigma score sign mismatch: analytic={analytic_score} fd={score_fd}"
    );
    assert!(
        (analytic_score - score_fd).abs() <= SCORE_REL_TOL * score_fd.abs().max(1.0),
        "the exact-newton survival log-sigma score should match the far-tail finite difference at beta_log_sigma={beta_log_sigma0}; got {} vs {} (rel budget {})",
        analytic_score,
        score_fd,
        SCORE_REL_TOL * score_fd.abs().max(1.0)
    );
    assert_eq!(
        analytic_info.signum(),
        info_fd.signum(),
        "survival log-sigma information sign mismatch: analytic={analytic_info} fd={info_fd}"
    );
    assert!(
        (analytic_info - info_fd).abs() <= INFO_REL_TOL * info_fd.abs().max(1.0),
        "the exact-newton survival log-sigma information should match the far-tail finite difference at beta_log_sigma={beta_log_sigma0}; got {} vs {} (rel budget {})",
        analytic_info,
        info_fd,
        INFO_REL_TOL * info_fd.abs().max(1.0)
    );
}

#[test]
fn survival_q_chain_derivatives_match_exact_exp_link_in_far_tails() {
    let eta_t = 2.0;
    for &eta_ls in &[701.0_f64, -30.0_f64] {
        let inv_sigma = exp_sigma_inverse_from_eta_scalar(eta_ls);
        let (q_t, q_ls, q_tl, q_ll, q_tl_ls, q_ll_ls) = q_chain_derivs_scalar(eta_t, eta_ls);
        assert!((q_t + inv_sigma).abs() <= 1e-15);
        assert!((q_ls - eta_t * inv_sigma).abs() <= 1e-15);
        assert!((q_tl - inv_sigma).abs() <= 1e-15);
        assert!((q_ll + eta_t * inv_sigma).abs() <= 1e-15);
        assert!((q_tl_ls + inv_sigma).abs() <= 1e-15);
        assert!((q_ll_ls - eta_t * inv_sigma).abs() <= 1e-15);
        let h = 1e-6;
        let q = |ls: f64| -eta_t * exp_sigma_inverse_from_eta_scalar(ls);
        let q_fd = (q(eta_ls + h) - q(eta_ls - h)) / (2.0 * h);
        assert!(
            (q_ls - q_fd).abs() <= (1e-8 * q_fd.abs()).max(1e-8),
            "q_s finite difference mismatch at eta_ls={eta_ls}: analytic={q_ls} fd={q_fd}"
        );
    }
}

#[test]
fn row_derivative_identities_hold_for_non_probit_links() {
    let beta_time = array![0.8153913537182474];
    let beta_threshold = array![0.35];
    let beta_log_sigma = array![0.4];

    for (label, inverse_link) in survival_non_probit_test_links() {
        let family = survival_exact_newton_test_familywith_inverse_link(inverse_link);
        let states =
            survival_exact_newton_rebuild_states(&beta_time, &beta_threshold, &beta_log_sigma);
        let (h0, h1, d_raw, eta_t_exit, eta_ls_exit, eta_t_entry, eta_ls_entry, .., etaw) =
            family.validate_joint_states(&states).expect("joint states");
        // For time-invariant blocks, eta_ls_entry == eta_ls_exit.
        let inv_sigma = eta_ls_exit.mapv(exp_sigma_inverse_from_eta_scalar);
        let inv_sigma_entry = eta_ls_entry.mapv(exp_sigma_inverse_from_eta_scalar);

        for i in 0..family.n {
            let state = survival_predictor_state(
                h0[i],
                h1[i],
                d_raw[i],
                -eta_t_entry[i] * inv_sigma_entry[i] + etaw.map_or(0.0, |w| w[i]),
                -eta_t_exit[i] * inv_sigma[i] + etaw.map_or(0.0, |w| w[i]),
                0.0,
                -eta_ls_exit[i],
                family.entry_active[i],
            );
            let row = family
                .row_derivatives(i, state)
                .expect("row derivatives")
                .expect("active row");

            let ell_h0 = row.grad_time_eta_h0;
            let ell_h1 = row.grad_time_eta_h1;
            let ell_q = row.d1_q0 + row.d1_q1;
            assert!(
                (ell_q - ell_h0 - ell_h1).abs() <= 1e-10,
                "survival {label} row {i} violated ell_q = ell_h0 + ell_h1: q={} h0={} h1={}",
                ell_q,
                ell_h0,
                ell_h1
            );
        }
    }
}

/// Full-path structural monotonicity regression for the
/// heart_failure_survival workflow setup.
#[test]
fn heart_failure_full_fit_structural_time_coefficients() {
    // 20 rows with realistic-ish I-spline-like structure.
    let n = 20;
    let p_time = 8; // 8 time basis columns

    // Entry times all near zero (left-truncation at 0) — like __entry=0.
    let age_entry = Array1::from_elem(n, 1e-9_f64);
    // Exit times spread out like real survival data.
    let mut age_exit = Array1::<f64>::zeros(n);
    for i in 0..n {
        age_exit[i] = 4.0 + (i as f64) * 14.0; // 4 to 270
    }

    // Events: ~1/3 event rate.
    let mut event_target = Array1::<f64>::zeros(n);
    for i in [0, 3, 5, 8, 12, 17] {
        event_target[i] = 1.0;
    }
    let weights = Array1::ones(n);

    // Build I-spline-like time designs.
    // Entry design is all zeros (I-spline = 0 below knot range).
    let design_entry = Array2::<f64>::zeros((n, p_time));

    // Exit design: monotonically increasing I-spline-like columns.
    let mut design_exit = Array2::<f64>::zeros((n, p_time));
    for i in 0..n {
        let t = (i as f64) / ((n - 1) as f64); // 0 to 1
        for j in 0..p_time {
            let center = (j as f64 + 0.5) / (p_time as f64);
            // Smooth sigmoid-like I-spline approximation.
            let x = 8.0 * (t - center);
            design_exit[[i, j]] = 1.0 / (1.0 + (-x).exp());
        }
    }

    // Derivative design: derivative of I-spline columns.
    let mut design_derivative_exit = Array2::<f64>::zeros((n, p_time));
    for i in 0..n {
        let t = (i as f64) / ((n - 1) as f64);
        for j in 0..p_time {
            let center = (j as f64 + 0.5) / (p_time as f64);
            let x = 8.0 * (t - center);
            let sigmoid = 1.0 / (1.0 + (-x).exp());
            // Derivative of sigmoid * chain_rule (1/t).
            let deriv = 8.0 * sigmoid * (1.0 - sigmoid);
            let chain = 1.0 / age_exit[i];
            design_derivative_exit[[i, j]] = deriv * chain;
        }
    }

    // The workflow carries the derivative floor in the offsets, so the
    // structural time coefficients only need to stay non-negative.
    let derivative_offset_exit =
        Array1::from_elem(n, DEFAULT_SURVIVAL_LOCATION_SCALE_DERIVATIVE_GUARD);
    let offset_entry = Array1::<f64>::zeros(n);
    let offset_exit = Array1::<f64>::zeros(n);

    // Simple difference penalty.
    let mut penalty = Array2::<f64>::zeros((p_time, p_time));
    for i in 0..(p_time - 1) {
        penalty[[i, i]] += 1.0;
        penalty[[i, i + 1]] -= 1.0;
        penalty[[i + 1, i]] -= 1.0;
        penalty[[i + 1, i + 1]] += 1.0;
    }

    let spec = SurvivalLocationScaleSpec {
        age_entry,
        age_exit,
        event_target,
        weights,
        inverse_link: residual_distribution_inverse_link(ResidualDistribution::Gaussian),
        derivative_guard: DEFAULT_SURVIVAL_LOCATION_SCALE_DERIVATIVE_GUARD,
        time_block: TimeBlockInput {
            design_entry: DesignMatrix::from(design_entry),
            design_exit: DesignMatrix::from(design_exit),
            design_derivative_exit: DesignMatrix::from(design_derivative_exit.clone()),
            offset_entry,
            offset_exit,
            derivative_offset_exit: derivative_offset_exit.clone(),
            penalties: vec![penalty.clone()],
            nullspace_dims: vec![],
            initial_log_lambdas: Some(array![0.0]),
            initial_beta: None,
        },
        threshold_block: CovariateBlockKind::Static(ParameterBlockInput {
            design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(Array2::ones(
                (n, 1),
            ))),
            offset: Array1::zeros(n),
            penalties: Vec::new(),
            nullspace_dims: vec![],
            initial_log_lambdas: None,
            initial_beta: None,
        }),
        log_sigma_block: CovariateBlockKind::Static(ParameterBlockInput {
            design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(Array2::ones(
                (n, 1),
            ))),
            offset: Array1::zeros(n),
            penalties: Vec::new(),
            nullspace_dims: vec![],
            initial_log_lambdas: None,
            initial_beta: None,
        }),
        timewiggle_block: None,
        linkwiggle_block: None,
        baseline_theta_tangents: None,
    };

    match fit_survival_location_scale_spec(spec) {
        Ok(result) => {
            // Structural-monotonicity invariant implied by the test's
            // name: the I-spline-like time block carries structural
            // lower bounds of zero (see
            // `structural_time_coefficient_lower_bounds`), and
            // the constrained solve/max-step limiter represents that
            // cone directly. Every accepted coefficient must therefore
            // satisfy β ≥ 0 — the precondition for the monotone
            // I-spline reconstruction the workflow consumes downstream.
            assert!(
                result.beta_time().iter().all(|&b| b.is_finite()),
                "structural time coefficients must be finite: {:?}",
                result.beta_time(),
            );
            assert!(
                result.beta_time().iter().all(|&b| b >= 0.0),
                "structural time coefficients must be non-negative after constrained solve: {:?}",
                result.beta_time(),
            );
            // Parallel invariant for BLOCK_LINK_WIGGLE: monotone-link
            // wiggle coefficients are structurally non-negative. This
            // test configures `linkwiggle_block: None`, so the block is
            // absent — but if it is ever enabled here the represented
            // block constraint must enforce the same invariant.
            if let Some(beta_link_wiggle) = result.beta_link_wiggle() {
                assert!(
                    beta_link_wiggle.iter().all(|&b| b.is_finite()),
                    "link-wiggle coefficients must be finite: {beta_link_wiggle:?}",
                );
                assert!(
                    beta_link_wiggle.iter().all(|&b| b >= 0.0),
                    "link-wiggle coefficients must be non-negative after constrained solve: {beta_link_wiggle:?}",
                );
            }
        }
        Err(e) => {
            panic!("fit_survival_location_scale failed: {e}");
        }
    }
}

#[test]
fn logistic_residual_tail_derivatives_should_match_stable_closed_forms() {
    let z = 50.0_f64;
    let e = (-z).exp();
    let denom = 1.0_f64 + e;
    let stable_pdf = e / denom.powi(2);
    let stable_d1 = e * (e - 1.0) / denom.powi(3);
    let stable_d2 = e * (e * e - 4.0 * e + 1.0) / denom.powi(4);
    let stable_d3 = e * (e * e * e - 11.0 * e * e + 11.0 * e - 1.0) / denom.powi(5);

    let dist = ResidualDistribution::Logistic;
    assert!(
        (dist.pdf(z) - stable_pdf).abs() < 1e-30,
        "logistic residual pdf should equal the stable tail formula at z={z}; got {} vs {}",
        dist.pdf(z),
        stable_pdf
    );
    assert!(
        (dist.pdf_derivative(z) - stable_d1).abs() < 1e-30,
        "logistic residual pdf' should equal the stable tail formula at z={z}; got {} vs {}",
        dist.pdf_derivative(z),
        stable_d1
    );
    assert!(
        (dist.pdfsecond_derivative(z) - stable_d2).abs() < 1e-30,
        "logistic residual pdf'' should equal the stable tail formula at z={z}; got {} vs {}",
        dist.pdfsecond_derivative(z),
        stable_d2
    );
    assert!(
        (dist.pdfthird_derivative(z) - stable_d3).abs() < 1e-30,
        "logistic residual pdf''' should equal the stable tail formula at z={z}; got {} vs {}",
        dist.pdfthird_derivative(z),
        stable_d3
    );
}

#[test]
fn gumbel_cdf_negative_tail_should_match_expm1_form() {
    let z = -50.0_f64;
    let ez = z.exp();
    let stable_cdf = -(-ez).exp_m1();
    let dist = ResidualDistribution::Gumbel;
    assert!(stable_cdf > 0.0);
    assert!(
        (dist.cdf(z) - stable_cdf).abs() < 1e-30,
        "gumbel cdf should equal -expm1(-exp(z)) in the negative tail at z={z}; got {} vs {}",
        dist.cdf(z),
        stable_cdf
    );
}

#[test]
fn probit_survival_helper_matches_upper_tail_probability() {
    let eta = 10.0_f64;
    let stable_survival = 0.5 * libm::erfc(eta / std::f64::consts::SQRT_2);
    assert!(stable_survival > 0.0);
    let helper = inverse_link_survival_probvalue(&InverseLink::Standard(StandardLink::Probit), eta);
    assert!(
        (helper - stable_survival).abs() < 1e-30,
        "probit survival helper should use the upper-tail erfc form at eta={eta}; got {} vs {}",
        helper,
        stable_survival
    );
}

#[test]
fn cloglog_survival_helper_matches_negative_tail_function() {
    let eta = -100.0_f64;
    let stable_survival = (-(eta.exp())).exp();
    let helper =
        inverse_link_survival_probvalue(&InverseLink::Standard(StandardLink::CLogLog), eta);
    assert_eq!(stable_survival, 1.0);
    assert!(
        (helper - stable_survival).abs() < 1e-30,
        "cloglog survival helper should evaluate exp(-exp(eta)) itself, not a clamped surrogate, at eta={eta}; got {} vs {}",
        helper,
        stable_survival
    );
}

/// #932 (survival link-wiggle — the issue's named next step): the survival
/// location-scale JOINT row NLL written ONCE over [`JetScalar`] is extended with
/// the link-wiggle warp `q = q0 + Σ_j βw_j·B_j(q0)` (and the qdot coupling
/// `g = hdot + m1·qdot0`, `m1 = 1 + Σ_j βw_j·B'_j(q0_exit)`), with the βw amplitudes as
/// extra jet primaries. The mechanically-derived joint Hessian — including the
/// `(η, βw)` and `(βw, βw)` cross blocks a fixed `JᵀHJ` pullback would drop —
/// is pinned against central finite differences of the SAME program's value,
/// across the three residual distributions. This validates the nonlinear
/// link-wiggle pullback (the issue's §5/§13 map-inside-the-program) in the
/// survival row program — the foundation of the single-sourced link-wiggle
/// joint Hessian (`survival_ls_wiggle_joint_hessian_dense`) shipped in
/// production.
#[test]
fn survival_ls_wiggle_jet_program_joint_hessian_matches_fd_932() {
    use gam_math::jet_scalar::JetScalar;
    use gam_math::jet_tower::{RowProgram, program_row_kernel};

    const PW: usize = 2;
    const KW: usize = SLS_ROW_K + PW; // 9 base channels + 2 wiggle amplitudes

    // Smooth wiggle basis B_j and its first three derivatives at q (any C^3
    // basis exercises the warp; the production spline supplies the same stack).
    fn basis(j: usize, q: f64) -> [f64; 4] {
        match j {
            0 => [0.5 * q * q, q, 1.0, 0.0],
            _ => [q * q * q / 6.0, 0.5 * q * q, q, 1.0],
        }
    }

    struct WiggleProg {
        link: InverseLink,
        w: f64,
        d: f64,
        p: [f64; KW],
    }
    impl RowProgram<KW> for WiggleProg {
        fn n_rows(&self) -> usize {
            1
        }
        fn primaries(&self, row: usize) -> Result<[f64; KW], String> {
            if row != 0 {
                return Err(format!("wiggle program: row {row} out of range"));
            }
            Ok(self.p)
        }
        fn eval<S: JetScalar<KW>>(&self, row: usize, p: &[S; KW]) -> Result<S, String> {
            if row != 0 {
                return Err(format!("wiggle program: row {row} out of range"));
            }
            // Base nine-channel survival indices (exactly `sls_row_nll`).
            let inv_sigma_entry = p[7].neg().exp();
            let q0 = p[4].mul(&inv_sigma_entry).neg();
            let inv_sigma_exit = p[6].neg().exp();
            let q1 = p[3].mul(&inv_sigma_exit).neg();
            let qdot0 = inv_sigma_exit.mul(&p[3].mul(&p[8]).sub(&p[5]));

            // Link-wiggle warp: amplitudes are primaries 9..9+PW; each basis is
            // composed onto the BASE index jet (so it carries the η-dependence).
            let q0v = gam_math::nested_dual::JetField::value(&q0);
            let q1v = gam_math::nested_dual::JetField::value(&q1);
            let mut q0w = q0;
            let mut q1w = q1;
            let mut m1 = S::constant(1.0);
            for j in 0..PW {
                let bw = p[SLS_ROW_K + j];
                let b0 = basis(j, q0v);
                q0w = q0w.add(&bw.mul(&q0.compose_unary([b0[0], b0[1], b0[2], 0.0, 0.0])));
                let b1 = basis(j, q1v);
                q1w = q1w.add(&bw.mul(&q1.compose_unary([b1[0], b1[1], b1[2], b1[3], 0.0])));
                m1 = m1.add(&bw.mul(&q1.compose_unary([b1[1], b1[2], b1[3], 0.0, 0.0])));
            }
            // The scale divides the time transform too (#2695).
            let u0w = p[0].mul(&inv_sigma_entry).add(&q0w);
            let u1w = p[1].mul(&inv_sigma_exit).add(&q1w);
            let g = inv_sigma_exit
                .mul(&p[2].sub(&p[1].mul(&p[8])))
                .add(&m1.mul(&qdot0));

            let mut nll = u0w
                .compose_unary(survival_ls_log_survival_stack(
                    &self.link,
                    gam_math::nested_dual::JetField::value(&u0w),
                )?)
                .scale(self.w);
            let censored_weight = self.w * (1.0 - self.d);
            if censored_weight != 0.0 {
                nll = nll.add(
                    &u1w.compose_unary(survival_ls_log_survival_stack(
                        &self.link,
                        gam_math::nested_dual::JetField::value(&u1w),
                    )?)
                    .scale(-censored_weight),
                );
            }
            let event_weight = self.w * self.d;
            if event_weight != 0.0 {
                nll = nll
                    .add(
                        &u1w.compose_unary(survival_ls_log_pdf_stack(
                            &self.link,
                            gam_math::nested_dual::JetField::value(&u1w),
                            0.0,
                        )?)
                        .scale(-event_weight),
                    )
                    .add(
                        &g.compose_unary(survival_ls_positive_log_stack(
                            gam_math::nested_dual::JetField::value(&g),
                        ))
                        .scale(-event_weight),
                    );
            }
            Ok(nll)
        }
    }

    // η-rich, moderate-tail base primaries; βw amplitudes nonzero so the warp
    // and every wiggle cross block are exercised (event row d=1 → entry logS +
    // exit logφ + qdot log_g all live).
    let p0: [f64; KW] = [
        0.25, 0.9, 1.3, 0.6, -0.1, 0.1, -0.2, -0.05, 0.3, // 9 base channels
        0.3, -0.2, // βw_0, βw_1
    ];

    for distribution in [
        ResidualDistribution::Gaussian,
        ResidualDistribution::Gumbel,
        ResidualDistribution::Logistic,
    ] {
        let link = residual_distribution_inverse_link(distribution);
        let value = |p: [f64; KW]| -> f64 {
            program_row_kernel(
                &WiggleProg {
                    link: link.clone(),
                    w: 1.0,
                    d: 1.0,
                    p,
                },
                0,
            )
            .expect("wiggle program value")
            .0
        };
        let h_jet = program_row_kernel(
            &WiggleProg {
                link: link.clone(),
                w: 1.0,
                d: 1.0,
                p: p0,
            },
            0,
        )
        .expect("wiggle program jet")
        .2;

        let hs = 1e-4;
        for a in 0..KW {
            for b in 0..KW {
                let mut pp = p0;
                pp[a] += hs;
                pp[b] += hs;
                let mut pm = p0;
                pm[a] += hs;
                pm[b] -= hs;
                let mut mp = p0;
                mp[a] -= hs;
                mp[b] += hs;
                let mut mm = p0;
                mm[a] -= hs;
                mm[b] -= hs;
                let fd = (value(pp) - value(pm) - value(mp) + value(mm)) / (4.0 * hs * hs);
                let scale = h_jet[a][b].abs().max(fd.abs()).max(1.0);
                assert!(
                    (h_jet[a][b] - fd).abs() <= 2e-3 * scale,
                    "{distribution:?}: wiggle joint Hessian [{a}][{b}] jet {} vs FD {}",
                    h_jet[a][b],
                    fd
                );
            }
        }
    }
}

/// #4278: a zero prior weight is valid input (`prepare.rs` refuses only negative or
/// non-finite weights), and a zero-weight row carries no likelihood term. The
/// link-wiggle row kernel must treat it as the structural zero every other
/// consumer does rather than refusing it, and the joint Hessian and its contracted
/// third and fourth must stay additive in the weights: the NLL is `Σ_i w_i ℓ_i`,
/// so `D(w_a) + D(w_b) = D(w_a + w_b)` for every derivative `D`, up to the
/// roundoff of reassociating a four-row sum.
#[test]
fn survival_ls_wiggle_zero_weight_row_is_a_structural_zero() {
    use super::row_kernel::{
        survival_ls_wiggle_directional_derivative_dense, survival_ls_wiggle_joint_hessian_dense,
        survival_ls_wiggle_second_directional_derivative_dense,
    };
    use crate::row_kernel::RowSet;

    let primaries: Vec<[f64; SLS_ROW_K]> = vec![
        [0.2, 0.9, 1.3, 0.6, 0.4, 0.25, 0.3, 0.1, -0.2],
        [-0.4, 0.5, 0.9, -0.8, -0.5, 0.4, -0.25, 0.35, 0.3],
        [1.4, 2.1, 0.8, -1.1, -0.9, 0.2, 0.45, 0.55, -0.35],
        [0.1, 0.6, 1.0, 0.3, 0.2, -0.3, -0.2, 0.15, 0.25],
    ];
    let event = [1.0, 1.0, 1.0, 1.0];
    let q0_exit = Array1::from_shape_fn(primaries.len(), |i| {
        primaries[i][1] - primaries[i][3] * (-primaries[i][6]).exp()
    });
    let knots = array![-2.5, -2.5, -2.5, -2.5, 3.2, 3.2, 3.2, 3.2];
    let degree = 3usize;
    let xwiggle =
        monotone_wiggle_basis_with_derivative_order(q0_exit.view(), &knots, degree, 0)
            .expect("wiggle design");
    let pw = xwiggle.ncols();
    let inverse_link = residual_distribution_inverse_link(ResidualDistribution::Gaussian);

    // (Hessian, contracted third, contracted fourth) of the wiggle row program at
    // the prior weights `weight`, with monotone-feasible nonzero `βw`.
    let derivatives = |weight: &[f64]| {
        let mut family =
            survival_ls_joint_oracle_family(&inverse_link, &primaries, &event, weight);
        family.x_link_wiggle = Some(DesignMatrix::Dense(
            gam_linalg::matrix::DenseDesignMatrix::from(xwiggle.clone()),
        ));
        family.wiggle_knots = Some(knots.clone());
        family.wiggle_degree = Some(degree);
        let mut states = survival_ls_joint_oracle_states(&primaries);
        let betaw = Array1::from_shape_fn(pw, |b| 0.02 + 0.005 * b as f64);
        states.push(ParameterBlockState {
            eta: xwiggle.dot(&betaw),
            beta: betaw,
        });
        let dynamic = family
            .build_dynamic_geometry(&states)
            .expect("wiggle dynamic geometry");
        family
            .evaluate(&states)
            .expect("a zero-weight row must not refuse the wiggle family evaluation");
        let p: usize = states.iter().map(|state| state.beta.len()).sum();
        let u: Vec<f64> = (0..p).map(|axis| 0.01 * (axis as f64 + 1.0)).collect();
        let v: Vec<f64> = (0..p).map(|axis| -0.007 * (axis as f64 + 0.5)).collect();
        let hessian = survival_ls_wiggle_joint_hessian_dense(&family, &dynamic, 0.0)
            .expect("a zero-weight row must not refuse the wiggle joint Hessian");
        let third = survival_ls_wiggle_directional_derivative_dense(
            &family,
            &dynamic,
            0.0,
            &RowSet::All,
            &u,
        )
        .expect("a zero-weight row must not refuse the wiggle contracted third");
        let fourth = survival_ls_wiggle_second_directional_derivative_dense(
            &family,
            &dynamic,
            0.0,
            &RowSet::All,
            &u,
            &v,
        )
        .expect("a zero-weight row must not refuse the wiggle contracted fourth");
        [hessian, third, fourth]
    };

    let full = derivatives(&[1.0, 0.8, 1.2, 1.1]);
    let without_row = derivatives(&[1.0, 0.0, 1.2, 1.1]);
    let row_alone = derivatives(&[0.0, 0.8, 0.0, 0.0]);
    for (order, ((whole, left), right)) in full
        .iter()
        .zip(without_row.iter())
        .zip(row_alone.iter())
        .enumerate()
    {
        let scale = whole
            .iter()
            .chain(left.iter())
            .chain(right.iter())
            .fold(1.0_f64, |acc, value| acc.max(value.abs()));
        let tolerance = 64.0 * f64::EPSILON * scale;
        for ((&w, &a), &b) in whole.iter().zip(left.iter()).zip(right.iter()) {
            assert!(a.is_finite() && b.is_finite());
            assert!(
                (a + b - w).abs() <= tolerance,
                "derivative order {}: D(w_a) + D(w_b) = {:.12e} but D(w_a + w_b) = {w:.12e}",
                order + 2,
                a + b
            );
        }
    }
}

/// #932 gap (c): a DIRECT third- AND fourth-order oracle on the PRODUCTION
/// survival-LS link-wiggle path. The existing direct wiggle tests pin only the
/// value/gradient/Hessian; the higher-order channels the log-det adjoint
/// consumes (`Γ_a = tr(H⁻¹ ∂H/∂θ_a)` and its second directional) had no
/// independent production witness. This drives the two live higher-order
/// entry points —
///   * third order: [`survival_ls_wiggle_directional_derivative_dense`],
///     the contracted `D_dir H = Σ_c ℓ_abc dir_c`,
///   * fourth order: [`survival_ls_wiggle_second_directional_derivative_dense`],
///     the contracted `D_u D_v H = Σ_cd ℓ_abcd u_c v_d`,
/// — and pins each against an INDEPENDENT Richardson-extrapolated 5-point
/// central-difference witness built from OTHER production entry points, exactly as
/// `flex_verify_932_tests` differences the hand path's own returned value:
///   * `D_dir H` is cross-checked against a Richardson derivative of the
///     production joint Hessian [`survival_ls_wiggle_joint_hessian_dense`]
///     along the coefficient direction `dir` (the coefficient→KW-primary map is
///     linear, so `d/ds H(β + s·dir)|₀` IS `D_dir H`, with no dropped `dJ/dβ`
///     term), and
///   * `D_u D_v H` against a Richardson derivative of the production directional
///     `D_u H(β + s·v)` along `v`.
/// FD stencils use independent arithmetic (analytic packed `OneSeed`/`TwoSeed`
/// jets vs finite differences of the `Order2` Hessian), so agreement is a true
/// correctness proof of the higher-order jets; a dropped warp-coupling term
/// would show O(1) relative error, far above the bounds asserted here.
#[test]
fn survival_ls_wiggle_third_and_fourth_directional_match_fd_932() {
    use super::row_kernel::{
        survival_ls_wiggle_directional_derivative_dense, survival_ls_wiggle_joint_hessian_dense,
        survival_ls_wiggle_second_directional_derivative_dense,
    };
    use crate::row_kernel::RowSet;

    // Event and mixed censoring rows; moderate-tail primaries clear of the monotonicity guard,
    // matching the joint-Hessian oracle's regime so the ±h·dir stencils stay in
    // the smooth interior of the warp basis and the residual link.
    let primaries: Vec<[f64; SLS_ROW_K]> = vec![
        [0.2, 0.9, 1.3, 0.6, 0.4, 0.25, 0.3, 0.1, -0.2],
        [-0.4, 0.5, 0.9, -0.8, -0.5, 0.4, -0.25, 0.35, 0.3],
        [1.4, 2.1, 0.8, -1.1, -0.9, 0.2, 0.45, 0.55, -0.35],
        [0.1, 0.6, 1.0, 0.3, 0.2, -0.3, -0.2, 0.15, 0.25],
    ];
    let event = [1.0, 1.0, 1.0, 1.0];
    let weight = [1.0, 0.8, 1.2, 1.1];
    let n = primaries.len();

    let q0_exit = Array1::from_shape_fn(n, |i| {
        primaries[i][1] - primaries[i][3] * (-primaries[i][6]).exp()
    });
    let knots = array![-2.5, -2.5, -2.5, -2.5, 3.2, 3.2, 3.2, 3.2];
    let degree = 3usize;
    let xwiggle =
        monotone_wiggle_basis_with_derivative_order(q0_exit.view(), &knots, degree, 0)
            .expect("wiggle design B(q0_exit)");
    let pw = xwiggle.ncols();
    // Wiggle amplitude must keep the survival monotonicity contract
    // (d_eta/dt > 0 at every row) satisfied at the base point AND across the
    // FD stencil's ±s sweeps; 0.25-scale coefficients drove row 1 to
    // d_eta/dt = -2.6e-3 and production (correctly) refused the fixture.
    let betaw = Array1::from_shape_fn(pw, |b| 0.06 - 0.02 * b as f64);
    // Coefficient layout: [time(1), threshold(1), log_sigma(1), wiggle(pw)].
    let ncoef = 3 + pw;

    for (distribution, event) in [
        ResidualDistribution::Gaussian,
        ResidualDistribution::Gumbel,
        ResidualDistribution::Logistic,
    ]
    .into_iter()
    .flat_map(|distribution| [event, [0.0, 1.0, 0.0, 1.0]].map(|event| (distribution, event)))
    {
        let inverse_link = residual_distribution_inverse_link(distribution);
        let mut family =
            survival_ls_joint_oracle_family(&inverse_link, &primaries, &event, &weight);
        family.x_link_wiggle = Some(DesignMatrix::Dense(
            gam_linalg::matrix::DenseDesignMatrix::from(xwiggle.clone()),
        ));
        family.wiggle_knots = Some(knots.clone());
        family.wiggle_degree = Some(degree);

        // Build dynamic geometry at the perturbed coefficient vector `β + δ`. The
        // oracle-family eta vectors are the raw primary channels at β = 1, so a
        // base-block coefficient `1 + δ_k` scales that block's eta linearly; the
        // wiggle block re-forms `etaw = X·(βw + δw)`.
        let build = |bt: f64, bthr: f64, bls: f64, bw: &Array1<f64>| {
            let mut states = survival_ls_joint_oracle_states(&primaries);
            states[0].eta.mapv_inplace(|e| e * bt);
            states[0].beta = array![bt];
            states[1].eta.mapv_inplace(|e| e * bthr);
            states[1].beta = array![bthr];
            states[2].eta.mapv_inplace(|e| e * bls);
            states[2].beta = array![bls];
            let etaw = xwiggle.dot(bw);
            states.push(ParameterBlockState {
                beta: bw.clone(),
                eta: etaw,
            });
            let dynamic = family
                .build_dynamic_geometry(&states)
                .expect("dynamic geometry");
            dynamic
        };

        // Coefficient vector `β + s·dir` split back into per-block pieces.
        let perturbed = |s: f64, dir: &[f64], bw: &mut Array1<f64>| -> (f64, f64, f64) {
            for b in 0..pw {
                bw[b] = betaw[b] + s * dir[3 + b];
            }
            (1.0 + s * dir[0], 1.0 + s * dir[1], 1.0 + s * dir[2])
        };

        let hessian_at = |s: f64, dir: &[f64]| {
            let mut bw = betaw.clone();
            let (bt, bthr, bls) = perturbed(s, dir, &mut bw);
            let dynamic = build(bt, bthr, bls, &bw);
            survival_ls_wiggle_joint_hessian_dense(&family, &dynamic, 0.0)
                .expect("§13 dense wiggle Hessian")
        };
        let directional_at = |s: f64, dir_v: &[f64], dir_u: &[f64]| {
            let mut bw = betaw.clone();
            let (bt, bthr, bls) = perturbed(s, dir_v, &mut bw);
            let dynamic = build(bt, bthr, bls, &bw);
            survival_ls_wiggle_directional_derivative_dense(
                &family,
                &dynamic,
                0.0,
                &RowSet::All,
                dir_u,
            )
            .expect("§13 dense wiggle directional")
        };
        // Fourth-order 5-point first derivative of a matrix-valued map at s = 0:
        // f'(0) ≈ (−f(2h) + 8 f(h) − 8 f(−h) + f(−2h)) / (12 h).
        let five_point = |fph: &Array2<f64>,
                          fp2h: &Array2<f64>,
                          fmh: &Array2<f64>,
                          fm2h: &Array2<f64>,
                          h: f64| {
            for matrix in [fph, fp2h, fmh, fm2h] {
                assert_eq!(matrix.dim(), (ncoef, ncoef));
                assert!(
                    matrix.iter().all(|value| value.is_finite()),
                    "{distribution:?} event={event:?}: non-finite stencil input"
                );
            }
            (fp2h.mapv(|x| -x) + fph.mapv(|x| 8.0 * x) - fmh.mapv(|x| 8.0 * x) + fm2h) / (12.0 * h)
        };

        let dynamic0 = build(1.0, 1.0, 1.0, &betaw);

        // DIAGNOSTIC (#932): report max relative error per direction family to
        // localize the coeff-space FD vs analytic pullback convention gap.
        let mk = |du: &[f64], dv: &[f64], label: &str| {
            let d_dir_analytic = survival_ls_wiggle_directional_derivative_dense(
                &family,
                &dynamic0,
                0.0,
                &RowSet::All,
                du,
            )
            .expect("analytic first directional");
            let d2_analytic = survival_ls_wiggle_second_directional_derivative_dense(
                &family,
                &dynamic0,
                0.0,
                &RowSet::All,
                du,
                dv,
            )
            .expect("analytic second directional");
            let h3 = 1e-2;
            let coarse_third = five_point(
                &hessian_at(h3, du),
                &hessian_at(2.0 * h3, du),
                &hessian_at(-h3, du),
                &hessian_at(-2.0 * h3, du),
                h3,
            );
            let fine_h3 = 0.5 * h3;
            let fine_third = five_point(
                &hessian_at(fine_h3, du),
                &hessian_at(2.0 * fine_h3, du),
                &hessian_at(-fine_h3, du),
                &hessian_at(-2.0 * fine_h3, du),
                fine_h3,
            );
            // The 5-point stencil has leading error C h^4. Extrapolating the
            // h and h/2 estimates cancels that term exactly, leaving O(h^6).
            let coarse_extrap_third = (fine_third.mapv(|x| 16.0 * x) - &coarse_third) / 15.0;
            let finer_h3 = 0.5 * fine_h3;
            let finer_third = five_point(
                &hessian_at(finer_h3, du),
                &hessian_at(2.0 * finer_h3, du),
                &hessian_at(-finer_h3, du),
                &hessian_at(-2.0 * finer_h3, du),
                finer_h3,
            );
            let middle_extrap_third = (finer_third.mapv(|x| 16.0 * x) - &fine_third) / 15.0;
            let fd_third = middle_extrap_third;
            let mut third_max = 0.0_f64;
            let mut third_at = (0, 0);
            let mut third_remainder = 0.0_f64;
            let mut third_coarse_change = 0.0_f64;
            let mut third_fine_change = 0.0_f64;
            for ((a, b), &analytic) in d_dir_analytic.indexed_iter() {
                assert!(
                    [analytic, fd_third[[a, b]], coarse_extrap_third[[a, b]]]
                        .iter()
                        .all(|value| value.is_finite()),
                    "{distribution:?} event={event:?} {label}: non-finite third[{a},{b}]"
                );
                let e = (analytic - fd_third[[a, b]]).abs() / (1.0 + analytic.abs());
                if e > third_max {
                    third_max = e;
                    third_at = (a, b);
                }
                third_remainder = third_remainder.max(
                    (fd_third[[a, b]] - coarse_extrap_third[[a, b]]).abs()
                        / (63.0 * (1.0 + fd_third[[a, b]].abs())),
                );
                let scale = 1.0 + finer_third[[a, b]].abs();
                third_coarse_change = third_coarse_change
                    .max((fine_third[[a, b]] - coarse_third[[a, b]]).abs() / scale);
                third_fine_change =
                    third_fine_change.max((finer_third[[a, b]] - fine_third[[a, b]]).abs() / scale);
            }
            let third_ratio = third_coarse_change / third_fine_change;
            // An order-four stencil should contract by 2^4=16 under step
            // halving. Once both changes are already below the correctness
            // gate, roundoff dominates and no order estimate is needed;
            // otherwise require observed order in [3,5].
            let third_order_observed =
                third_fine_change < 1.0e-5 || (8.0..=32.0).contains(&third_ratio);
            let h4 = 2e-2;
            let coarse_fourth = five_point(
                &directional_at(h4, dv, du),
                &directional_at(2.0 * h4, dv, du),
                &directional_at(-h4, dv, du),
                &directional_at(-2.0 * h4, dv, du),
                h4,
            );
            let fine_h4 = 0.5 * h4;
            let fine_fourth = five_point(
                &directional_at(fine_h4, dv, du),
                &directional_at(2.0 * fine_h4, dv, du),
                &directional_at(-fine_h4, dv, du),
                &directional_at(-2.0 * fine_h4, dv, du),
                fine_h4,
            );
            let coarse_extrap_fourth = (fine_fourth.mapv(|x| 16.0 * x) - &coarse_fourth) / 15.0;
            let finer_h4 = 0.5 * fine_h4;
            let finer_fourth = five_point(
                &directional_at(finer_h4, dv, du),
                &directional_at(2.0 * finer_h4, dv, du),
                &directional_at(-finer_h4, dv, du),
                &directional_at(-2.0 * finer_h4, dv, du),
                finer_h4,
            );
            let middle_extrap_fourth = (finer_fourth.mapv(|x| 16.0 * x) - &fine_fourth) / 15.0;
            let fd_fourth = middle_extrap_fourth;
            let mut fourth_max = 0.0_f64;
            let mut fourth_at = (0, 0);
            let mut fourth_remainder = 0.0_f64;
            let mut fourth_coarse_change = 0.0_f64;
            let mut fourth_fine_change = 0.0_f64;
            for ((a, b), &analytic) in d2_analytic.indexed_iter() {
                assert!(
                    [analytic, fd_fourth[[a, b]], coarse_extrap_fourth[[a, b]]]
                        .iter()
                        .all(|value| value.is_finite()),
                    "{distribution:?} event={event:?} {label}: non-finite fourth[{a},{b}]"
                );
                let e = (analytic - fd_fourth[[a, b]]).abs() / (1.0 + analytic.abs());
                if e > fourth_max {
                    fourth_max = e;
                    fourth_at = (a, b);
                }
                fourth_remainder = fourth_remainder.max(
                    (fd_fourth[[a, b]] - coarse_extrap_fourth[[a, b]]).abs()
                        / (63.0 * (1.0 + fd_fourth[[a, b]].abs())),
                );
                let scale = 1.0 + finer_fourth[[a, b]].abs();
                fourth_coarse_change = fourth_coarse_change
                    .max((fine_fourth[[a, b]] - coarse_fourth[[a, b]]).abs() / scale);
                fourth_fine_change = fourth_fine_change
                    .max((finer_fourth[[a, b]] - fine_fourth[[a, b]]).abs() / scale);
            }
            let fourth_ratio = fourth_coarse_change / fourth_fine_change;
            let fourth_order_observed =
                fourth_fine_change < 1.0e-4 || (8.0..=32.0).contains(&fourth_ratio);
            eprintln!(
                "ZZ932 {distribution:?} event={event:?} {label}: third_max={third_max:.3e} at {third_at:?} \
                 (analytic={:+.9e}, fd={:+.9e}, remainder={third_remainder:.3e}, \
                 raw_ratio={third_ratio:.3}), \
                 fourth_max={fourth_max:.3e} at {fourth_at:?} \
                 (analytic={:+.9e}, fd={:+.9e}, remainder={fourth_remainder:.3e}, \
                 raw_ratio={fourth_ratio:.3})",
                d_dir_analytic[third_at],
                fd_third[third_at],
                d2_analytic[fourth_at],
                fd_fourth[fourth_at],
            );
            (
                third_max,
                third_at,
                third_remainder,
                third_order_observed,
                fourth_max,
                fourth_at,
                fourth_remainder,
                fourth_order_observed,
            )
        };

        let full_u: Vec<f64> = (0..ncoef)
            .map(|c| match c {
                0 => 0.7,
                1 => -0.5,
                2 => 0.4,
                _ => 0.3 - 0.11 * (c - 3) as f64,
            })
            .collect();
        let full_v: Vec<f64> = (0..ncoef)
            .map(|c| match c {
                0 => -0.35,
                1 => 0.6,
                2 => -0.45,
                _ => -0.12 + 0.09 * (c - 3) as f64,
            })
            .collect();
        let wig = |base: &[f64]| -> Vec<f64> {
            (0..ncoef)
                .map(|c| if c < 3 { 0.0 } else { base[c] })
                .collect()
        };
        let baseonly = |base: &[f64]| -> Vec<f64> {
            (0..ncoef)
                .map(|c| if c < 3 { base[c] } else { 0.0 })
                .collect()
        };
        let wiggle_u = wig(&full_u);
        let wiggle_v = wig(&full_v);
        let base_u = baseonly(&full_u);
        let base_v = baseonly(&full_v);
        let cases = [
            ("FULL", mk(&full_u, &full_v, "FULL")),
            ("WIGGLE_ONLY", mk(&wiggle_u, &wiggle_v, "WIGGLE_ONLY")),
            ("BASE_ONLY", mk(&base_u, &base_v, "BASE_ONLY")),
        ];
        let mut failures = Vec::new();
        for (
            label,
            (
                third_max,
                third_at,
                third_remainder,
                third_order_observed,
                fourth_max,
                fourth_at,
                fourth_remainder,
                fourth_order_observed,
            ),
        ) in cases
        {
            // The header's contract: a dropped warp-coupling term shows O(1)
            // relative error, so these bounds gate correctness while leaving
            // generous room for the extrapolated stencils' own truncation/
            // cancellation noise (coarse h=1e-2 / 2e-2).
            if third_max >= 1.0e-5 {
                failures.push(format!("{label} third={third_max:.3e} at {third_at:?}"));
            }
            if third_remainder >= 1.0e-5 {
                failures.push(format!(
                    "{label} third Richardson remainder={third_remainder:.3e}"
                ));
            }
            if !third_order_observed {
                failures.push(format!(
                    "{label} third stencil did not show order-four convergence"
                ));
            }
            if fourth_max >= 1.0e-4 {
                failures.push(format!("{label} fourth={fourth_max:.3e} at {fourth_at:?}"));
            }
            if fourth_remainder >= 1.0e-4 {
                failures.push(format!(
                    "{label} fourth Richardson remainder={fourth_remainder:.3e}"
                ));
            }
            if !fourth_order_observed {
                failures.push(format!(
                    "{label} fourth stencil did not show order-four convergence"
                ));
            }
        }
        assert!(
            failures.is_empty(),
            "{distribution:?} analytic higher directional mismatch(es): {}",
            failures.join(", ")
        );
    }
}

/// #932 link-wiggle DOUBLE-WARP guard (the decisive production oracle for the
/// single-warp fix). The link warp is a SINGLE warp of the residual index:
/// `build_dynamic_geometry` composes `q = q0 + Σ βw·B(q0)` ONCE and the family's
/// direct log-likelihood (`log_likelihood_only`, replicated per-row below via the
/// production `row_predictor_state_at` + `exact_row_kernel` at the once-warped
/// `dynamic.q_exit`) is the correct single-warp objective. The single-source
/// wiggle jet kernel reconstructs that SAME warp from the UNWARPED base
/// predictors (`q_base_exit`/`q_base_entry`) with βw a live differentiable
/// variable. So the kernel's row NLL VALUE must equal `-log_likelihood` per row.
///
/// This is the invariant a re-warp violates: the previous kernel read the
/// already-warped primaries AND composed the warp a second time, so this oracle
/// would have failed by O(1). It calls PRODUCTION on both sides (the wiggle
/// kernel value vs the direct-objective log-likelihood) — not a replay — so it is
/// the true cross-check that the double-warp is gone and the reconstructed warp
/// matches the geometry's single warp exactly.
#[test]
fn survival_ls_wiggle_kernel_value_matches_direct_loglik_932() {
    use super::row_kernel::SurvivalLsWiggleRowKernel;
    use gam_math::jet_scalar::{DynamicJetArena, RuntimeJetScalar};

    // Reuse the directional oracle's regime: event rows, moderate-tail primaries
    // clear of the monotonicity guard, cubic wiggle with nonzero amplitudes so
    // the warp (and the h≠0 baseline that distinguishes residual-index warping
    // from full-index warping) is genuinely exercised.
    let primaries: Vec<[f64; SLS_ROW_K]> = vec![
        [0.2, 0.9, 1.3, 0.6, 0.4, 0.25, 0.3, 0.1, -0.2],
        [-0.4, 0.5, 0.9, -0.8, -0.5, 0.4, -0.25, 0.35, 0.3],
        [1.4, 2.1, 0.8, -1.1, -0.9, 0.2, 0.45, 0.55, -0.35],
        [0.1, 0.6, 1.0, 0.3, 0.2, -0.3, -0.2, 0.15, 0.25],
    ];
    let event = [1.0, 0.0, 1.0, 0.0]; // mix event + censored so both loglik arms are pinned
    let weight = [1.0, 0.8, 1.2, 1.1];
    let n = primaries.len();

    let q0_exit = Array1::from_shape_fn(n, |i| {
        primaries[i][1] - primaries[i][3] * (-primaries[i][6]).exp()
    });
    let knots = array![-2.5, -2.5, -2.5, -2.5, 3.2, 3.2, 3.2, 3.2];
    let degree = 3usize;
    let xwiggle =
        monotone_wiggle_basis_with_derivative_order(q0_exit.view(), &knots, degree, 0)
            .expect("wiggle design B(q0_exit)");
    let pw = xwiggle.ncols();
    let betaw = Array1::from_shape_fn(pw, |b| 0.06 - 0.02 * b as f64);

    for distribution in [
        ResidualDistribution::Gaussian,
        ResidualDistribution::Gumbel,
        ResidualDistribution::Logistic,
    ] {
        let inverse_link = residual_distribution_inverse_link(distribution);
        let mut family =
            survival_ls_joint_oracle_family(&inverse_link, &primaries, &event, &weight);
        family.x_link_wiggle = Some(DesignMatrix::Dense(
            gam_linalg::matrix::DenseDesignMatrix::from(xwiggle.clone()),
        ));
        family.wiggle_knots = Some(knots.clone());
        family.wiggle_degree = Some(degree);

        let mut states = survival_ls_joint_oracle_states(&primaries);
        // Base blocks at the identity coefficient (β=1: the oracle-family eta
        // vectors ARE the raw primary channels), mirroring the directional oracle.
        states[0].beta = array![1.0];
        states[1].beta = array![1.0];
        states[2].beta = array![1.0];
        states.push(ParameterBlockState {
            beta: betaw.clone(),
            eta: xwiggle.dot(&betaw),
        });
        let dynamic = family
            .build_dynamic_geometry(&states)
            .expect("dynamic geometry");

        // Wiggle jet kernel: single warp reconstructed from the UNWARPED base
        // predictors, βw live.
        let kernel =
            SurvivalLsWiggleRowKernel::new(&family, &dynamic, 0.0).expect("wiggle row kernel");

        for row in 0..n {
            let arena = DynamicJetArena::new();
            let kernel_nll = kernel
                .row_jet_order2(row, &arena)
                .expect("wiggle kernel value")
                .value();
            // Direct single-warp objective: exactly `log_likelihood_only`'s per-row
            // body, reading the geometry's ONCE-warped index `dynamic.q_exit`.
            let state = family.row_predictor_state_at(&dynamic, row);
            let direct_ll = family
                .exact_row_kernel(row, state)
                .expect("exact row kernel")
                .map_or(0.0, |kernel| kernel.log_likelihood_at(&state));
            // kernel value is the row NLL = -log_likelihood; equality proves the
            // reconstructed single warp == the geometry's single warp.
            assert!(
                (kernel_nll + direct_ll).abs() <= 1e-9,
                "{distribution:?} row {row}: wiggle kernel NLL {kernel_nll} != -direct log-lik {}; \
                 a double-warp would make these differ by O(1)",
                -direct_ll
            );
        }
    }
}

/// #1569: the post-update monotone-cone feasibility check
/// ([`validate_linear_constraints`]) must accept any β the DOWNSTREAM gates
/// (`check_linear_feasibility` / `project_onto_linear_constraints`) already
/// certify as feasible — both certify to the absolute
/// [`MONOTONE_CONE_FEASIBILITY_GATE_TOL`] (`1e-8`, gam#797/#1108). A binding
/// guard row left at slack ~-5e-9 by accumulated inner-solve round-off is
/// numerically AT the boundary, not a violation; the previous `1e-10·scale`
/// threshold hard-errored it, failing an otherwise-feasible survival-LS fit on a
/// pure numerical-precision mismatch. The floor at the gate tolerance fixes that
/// while still rejecting a genuine violation an order of magnitude past the gate.
#[test]
fn validate_linear_constraints_accepts_roundoff_feasible_iterate_1569() {
    // One guard row `β_0 ≥ 0`: A = [[1]], b = [0], so the row scale is 1 and the
    // effective tolerance is `max(1e-10·1, 1e-8) = 1e-8`.
    let constraints = LinearInequalityConstraints {
        a: array![[1.0]],
        b: array![0.0],
    };

    // Round-off-feasible: slack = -5e-9, INSIDE the 1e-8 downstream gate. The
    // rest of the pipeline treats this iterate as feasible, so the post-update
    // sanity check must NOT reject it.
    let roundoff = Array1::from_vec(vec![-5e-9]);
    assert!(
        validate_linear_constraints("test", &roundoff, &constraints).is_ok(),
        "a β at slack -5e-9 (feasible to the 1e-8 gate) must not be rejected"
    );

    // Strictly interior: trivially accepted.
    let interior = Array1::from_vec(vec![0.5]);
    assert!(validate_linear_constraints("test", &interior, &constraints).is_ok());

    // Round-off-feasible exactly at the previous (too-strict) 1e-10 boundary —
    // also accepted now (it is well inside the gate).
    let near_old_floor = Array1::from_vec(vec![-9e-10]);
    assert!(validate_linear_constraints("test", &near_old_floor, &constraints).is_ok());

    // Genuine violation an order of magnitude PAST the gate: slack = -1e-7. Must
    // still be REJECTED — the floor only relaxes round-off, not real violations.
    let violation = Array1::from_vec(vec![-1e-7]);
    let err = validate_linear_constraints("test", &violation, &constraints)
        .expect_err("a β at slack -1e-7 (10x past the 1e-8 gate) must be rejected");
    assert!(
        err.contains("violates represented linear constraint"),
        "unexpected error message: {err}"
    );
}

/// Regression for gam#2112: the reduced constant-scale parametric-AFT MLE must
/// CONVERGE on benign fully-observed lognormal data and recover the closed-form
/// lognormal MLE, `μ̂ = mean(log t)` and `σ̂ = sd(log t)` (population/MLE `1/n`
/// variance).
///
/// Before the fix, `fit_parametric_aft_direct_mle` certified stationarity with
/// an ABSOLUTE tolerance on the sup-norm of the SUMMED log-likelihood gradient
/// `g = ∇ℓ`, floored at `REDUCED_AFT_*_TOL_FLOOR = 1e-8`. Because `g` is a sum
/// over the `n` rows, its attainable round-off floor at the true MLE grows like
/// `n·ε`, so for `n ≳ 1000` that floor exceeds the fixed tolerance and the loop
/// runs all `max_iter` iterations and hard-errors "failed to converge" on data
/// whose MLE is closed-form. Empirically, on this `n = 2000` sample the summed
/// gradient plateaus at a sup-norm of `≈ 2.3e-7` at the numerical optimum (where
/// the half-Newton-decrement `½·gᵀH⁻¹g ≈ 1e-17`, i.e. machine-zero suboptimality
/// and `μ̂/σ̂` recovered to `~1e-6`). With `tol = 1e-8` the OLD gate demanded
/// `|g|_∞ ≤ 1e-8`, which that `2.3e-7` floor can NEVER reach → a spurious
/// 200-iteration hard error. The fix stops on the affine-invariant, sample-size-
/// invariant Newton decrement instead, so this converges. The survival location-scale
/// fit solves to `SURVIVAL_LAML_STATIONARITY_RELATIVE_TOL = 1e-8`, which is therefore
/// exactly the pre-fix failing regime and gives the test teeth.
#[test]
fn reduced_parametric_aft_converges_and_recovers_lognormal_mle_2112() {
    // Deterministic lognormal sample: log t ~ N(mu0, sigma0), all fully observed.
    let n = 2000usize;
    let mu0 = 1.5_f64;
    let sigma0 = 0.7_f64;
    // Seeded LCG + Box-Muller: reproducible standard normals, no RNG dependency.
    let mut state: u64 = 0x2112_2112_dead_beef;
    let mut next_u = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut z = Vec::with_capacity(n);
    while z.len() < n {
        let u1 = next_u().max(1e-300);
        let u2 = next_u();
        let r = (-2.0 * u1.ln()).sqrt();
        z.push(r * (std::f64::consts::TAU * u2).cos());
        z.push(r * (std::f64::consts::TAU * u2).sin());
    }
    z.truncate(n);
    let logt: Vec<f64> = z.iter().map(|zi| mu0 + sigma0 * zi).collect();
    let age_exit = Array1::from_iter(logt.iter().map(|l| l.exp()));
    // Left-truncation entry ~1e-4·t is far below the mass (~9σ), so S(entry) ≈ 1
    // and the fit is the standard uncensored lognormal MLE.
    let age_entry = Array1::from_iter(age_exit.iter().map(|t| t * 1e-4));
    let event_target = Array1::ones(n);
    let weights = Array1::ones(n);

    // Closed-form lognormal MLE (all events, negligible truncation).
    let mean_logt = logt.iter().sum::<f64>() / n as f64;
    let var_logt = logt.iter().map(|l| (l - mean_logt).powi(2)).sum::<f64>() / n as f64;
    let sd_logt = var_logt.sqrt();

    // Time block: 2 columns with a diag(0, 1) penalty whose 1-D null space is the
    // leading (log-t) column. Under constant scale the block reduces to the pinned
    // unit-log-t warp with zero free columns, so the fit routes through the reduced
    // parametric-AFT direct MLE (the code path fixed for gam#2112).
    let mut design_entry = Array2::<f64>::zeros((n, 2));
    let mut design_exit = Array2::<f64>::zeros((n, 2));
    let mut design_deriv = Array2::<f64>::zeros((n, 2));
    for i in 0..n {
        design_entry[[i, 0]] = age_entry[i].ln();
        design_exit[[i, 0]] = age_exit[i].ln();
        design_deriv[[i, 0]] = 1.0 / age_exit[i];
    }
    let penalty = array![[0.0, 0.0], [0.0, 1.0]];

    let spec = SurvivalLocationScaleSpec {
        age_entry,
        age_exit,
        event_target,
        weights,
        inverse_link: residual_distribution_inverse_link(ResidualDistribution::Gaussian),
        derivative_guard: DEFAULT_SURVIVAL_LOCATION_SCALE_DERIVATIVE_GUARD,
        time_block: TimeBlockInput {
            design_entry: DesignMatrix::from(design_entry),
            design_exit: DesignMatrix::from(design_exit),
            design_derivative_exit: DesignMatrix::from(design_deriv),
            offset_entry: Array1::zeros(n),
            offset_exit: Array1::zeros(n),
            derivative_offset_exit: Array1::from_elem(
                n,
                DEFAULT_SURVIVAL_LOCATION_SCALE_DERIVATIVE_GUARD,
            ),
            penalties: vec![penalty],
            nullspace_dims: vec![],
            initial_log_lambdas: None,
            initial_beta: None,
        },
        threshold_block: CovariateBlockKind::Static(ParameterBlockInput {
            design: DesignMatrix::from(Array2::ones((n, 1))),
            offset: Array1::zeros(n),
            penalties: Vec::new(),
            nullspace_dims: Vec::new(),
            initial_log_lambdas: None,
            initial_beta: None,
        }),
        log_sigma_block: CovariateBlockKind::Static(ParameterBlockInput {
            design: DesignMatrix::from(Array2::ones((n, 1))),
            offset: Array1::zeros(n),
            penalties: Vec::new(),
            nullspace_dims: Vec::new(),
            initial_log_lambdas: None,
            initial_beta: None,
        }),
        timewiggle_block: None,
        linkwiggle_block: None,
        baseline_theta_tangents: None,
    };

    // The fit must take the reduced parametric-AFT route (the fixed code path);
    // otherwise this would not exercise gam#2112 at all.
    let prepared = prepare_survival_location_scale_model(&spec).expect("prepare succeeds");
    assert!(
        prepared.is_reduced_parametric_aft(),
        "test must exercise the reduced parametric-AFT direct MLE (the gam#2112 code path)"
    );

    // The crux of gam#2112: on benign fully-observed lognormal data at n=2000 the
    // fit must CONVERGE (pre-fix it hard-errored after 200 Newton iterations).
    let fit = fit_survival_location_scale_spec(spec)
        .expect("reduced parametric-AFT MLE must converge on benign lognormal data (gam#2112)");
    // The fit existing at all is the convergence proof: the sealed
    // `FitConvergenceEvidence` constructor refuses non-converged assembly.

    // Closed-form MLE recovery: μ̂ = mean(log t), σ̂ = sd(log t).
    let mu_hat = fit.beta_threshold()[0];
    let sigma_hat = fit.beta_log_sigma()[0].exp();
    assert!(
        (mu_hat - mean_logt).abs() < 1e-4,
        "location MLE μ̂={mu_hat} must match closed-form mean(log t)={mean_logt}"
    );
    assert!(
        (sigma_hat - sd_logt).abs() < 1e-4,
        "scale MLE σ̂={sigma_hat} must match closed-form sd(log t)={sd_logt}"
    );
}

// ---------------------------------------------------------------------------
// gam#2112: the reduced parametric-AFT (constant-scale location-scale survival)
// direct Newton MLE must certify stationarity with a SCALE-INVARIANT criterion
// (the Newton decrement ½·gᵀH⁻¹g), not an absolute tolerance on the SUMMED
// log-likelihood gradient — whose attainable floor grows like n·ε, so an
// absolute tolerance spuriously fails to converge on benign data as n (or the
// total weight) grows. These tests drive the real reduced-AFT path
// (`prepare_survival_location_scale_model` → `is_reduced_parametric_aft` →
// `fit_reduced_parametric_aft` → `fit_parametric_aft_direct_mle`).
// ---------------------------------------------------------------------------

/// Deterministic lognormal AFT sample: `log t ~ Normal(mu, sigma)`, fully
/// observed. Returns `(age_exit, event, log_t)`.
fn reduced_aft_lognormal_sample(
    n: usize,
    mu: f64,
    sigma: f64,
    seed: u64,
) -> (Array1<f64>, Array1<f64>, Array1<f64>) {
    let mut state = seed;
    let next_u01 = |state: &mut u64| -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut log_t = Array1::<f64>::zeros(n);
    for i in 0..n {
        let u1 = next_u01(&mut state).max(1e-12);
        let u2 = next_u01(&mut state);
        let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
        log_t[i] = mu + sigma * z;
    }
    let age_exit = log_t.mapv(f64::exp);
    let event = Array1::<f64>::ones(n);
    (age_exit, event, log_t)
}

/// Build a constant-scale lognormal-AFT `SurvivalLocationScaleSpec` from event
/// times: a monotone I-spline-like time basis over `log t` (rank-1 penalty null
/// space → the reduced log-t warp), an intercept location and constant log-σ
/// (both unpenalized). `weights` scales every row's likelihood contribution.
fn reduced_aft_lognormal_spec(
    age_exit: &Array1<f64>,
    event: &Array1<f64>,
    weight: f64,
) -> SurvivalLocationScaleSpec {
    let n = age_exit.len();
    let p_time = 6usize;
    let age_entry = Array1::from_elem(n, 1e-9_f64);
    let log_t: Vec<f64> = age_exit.iter().map(|&t| t.max(1e-12).ln()).collect();
    let lo = log_t.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = log_t.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let span = (hi - lo).max(1e-6);
    // Monotone I-spline-like value / derivative rows over log t.
    let mut design_exit = Array2::<f64>::zeros((n, p_time));
    let mut design_derivative_exit = Array2::<f64>::zeros((n, p_time));
    for i in 0..n {
        let lt = log_t[i];
        for j in 0..p_time {
            let center = lo + span * (j as f64 + 0.5) / (p_time as f64);
            let x = 6.0 / span * (lt - center);
            let sigmoid = 1.0 / (1.0 + (-x).exp());
            design_exit[[i, j]] = sigmoid;
            // d/dt = d/d(log t) * d(log t)/dt = sigmoid'(x)*(6/span) * (1/t).
            let dsig = sigmoid * (1.0 - sigmoid) * (6.0 / span);
            design_derivative_exit[[i, j]] = dsig / age_exit[i].max(1e-12);
        }
    }
    // I-spline is 0 below the knot range: entry near t=0 contributes nothing.
    let design_entry = Array2::<f64>::zeros((n, p_time));
    // 1st-difference penalty: null space = the constant vector (rank 1), the
    // affine log-t baseline the reduce collapses onto.
    let mut penalty = Array2::<f64>::zeros((p_time, p_time));
    for j in 0..(p_time - 1) {
        penalty[[j, j]] += 1.0;
        penalty[[j, j + 1]] -= 1.0;
        penalty[[j + 1, j]] -= 1.0;
        penalty[[j + 1, j + 1]] += 1.0;
    }
    let derivative_offset_exit =
        Array1::from_elem(n, DEFAULT_SURVIVAL_LOCATION_SCALE_DERIVATIVE_GUARD);
    SurvivalLocationScaleSpec {
        age_entry,
        age_exit: age_exit.clone(),
        event_target: event.clone(),
        weights: Array1::from_elem(n, weight),
        inverse_link: residual_distribution_inverse_link(ResidualDistribution::Gaussian),
        derivative_guard: DEFAULT_SURVIVAL_LOCATION_SCALE_DERIVATIVE_GUARD,
        time_block: TimeBlockInput {
            design_entry: DesignMatrix::from(design_entry),
            design_exit: DesignMatrix::from(design_exit),
            design_derivative_exit: DesignMatrix::from(design_derivative_exit),
            offset_entry: Array1::zeros(n),
            offset_exit: Array1::zeros(n),
            derivative_offset_exit,
            penalties: vec![penalty],
            nullspace_dims: vec![],
            initial_log_lambdas: Some(array![0.0]),
            initial_beta: None,
        },
        threshold_block: CovariateBlockKind::Static(ParameterBlockInput {
            design: DesignMatrix::from(Array2::ones((n, 1))),
            offset: Array1::zeros(n),
            penalties: Vec::new(),
            nullspace_dims: Vec::new(),
            initial_log_lambdas: None,
            initial_beta: None,
        }),
        log_sigma_block: CovariateBlockKind::Static(ParameterBlockInput {
            design: DesignMatrix::from(Array2::ones((n, 1))),
            offset: Array1::zeros(n),
            penalties: Vec::new(),
            nullspace_dims: Vec::new(),
            initial_log_lambdas: None,
            initial_beta: None,
        }),
        timewiggle_block: None,
        linkwiggle_block: None,
        baseline_theta_tangents: None,
    }
}

/// Closed-form uncensored lognormal MLE: `mu_hat = mean(log t)`,
/// `sigma_hat = population sd(log t)`.
fn lognormal_closed_form_mle(log_t: &Array1<f64>) -> (f64, f64) {
    let mu = log_t.mean().unwrap();
    let sigma = (log_t.mapv(|v| (v - mu).powi(2)).sum() / (log_t.len() as f64)).sqrt();
    (mu, sigma)
}

/// gam#2112 (the mechanism, from a second angle): the stopping criterion must be
/// invariant to the TOTAL WEIGHT, exactly as it must be invariant to `n`. The
/// per-row weights multiply every likelihood contribution, so a uniform weight
/// `W` scales the summed log-likelihood — and hence the summed gradient `g = ∇ℓ`
/// and Hessian `H = −∇²ℓ` — by `W`, while leaving the MLE `θ̂ = argmax ℓ`
/// unchanged. The removed absolute test on `‖g‖∞` therefore fails to converge
/// for large `W` (the summed gradient's floor scales with `W`), whereas the
/// Newton-decrement test `gᵀH⁻¹g` cancels the `W` and certifies stationarity at
/// the SAME `θ̂`. Fitting the identical sample at `W = 1` and a large `W` must
/// converge to the same coefficients.
#[test]
fn reduced_parametric_aft_stopping_criterion_is_weight_scale_invariant() {
    let (age_exit, event, _log_t) = reduced_aft_lognormal_sample(1500, 1.2, 0.6, 7);

    let fit_at_weight = |w: f64| -> (f64, f64) {
        let spec = reduced_aft_lognormal_spec(&age_exit, &event, w);
        let prepared = prepare_survival_location_scale_model(&spec).expect("prepare");
        assert!(
            prepared.is_reduced_parametric_aft(),
            "expected reduced parametric-AFT regime"
        );
        let fit = fit_survival_location_scale_spec(spec).unwrap_or_else(|e| {
            panic!("reduced parametric-AFT MLE must converge at total-weight scale w={w}: {e}")
        });
        (fit.beta_threshold()[0], fit.beta_log_sigma()[0])
    };

    let (loc1, ls1) = fit_at_weight(1.0);
    // W = 500 makes the summed gradient 500× larger — well past the regime where
    // the old absolute 1e-7 gradient tolerance could ever be met — yet the MLE
    // is identical, so a scale-invariant criterion converges to the same point.
    let (loc500, ls500) = fit_at_weight(500.0);

    assert!(
        (loc1 - loc500).abs() < 1e-6,
        "location must be weight-scale invariant: w=1 -> {loc1:.9}, w=500 -> {loc500:.9}"
    );
    assert!(
        (ls1 - ls500).abs() < 1e-6,
        "log-sigma must be weight-scale invariant: w=1 -> {ls1:.9}, w=500 -> {ls500:.9}"
    );
}

// ---------------------------------------------------------------------------
// #2446: the exact response-moment rule integrates the joint Gaussian
// `N(E_π[β], Σ_π)` and nothing else. The `β_w ≥ 0` cone is corrected for ONCE,
// upstream; `cone_clipped_coordinate_displacement` was a third application of
// it and is gone, so its three unit tests went with it (the code under test
// left the call graph — retaining them would require retaining dead code
// `-D warnings` forbids).
// ---------------------------------------------------------------------------

/// gam#2695 — FD ORACLE on the LINK-WIGGLE joint block gradient.
///
/// `survival_ls_block_gradient_matches_single_sourced_tower_932` pins the block
/// gradient against the §13 tower for the THREE-block family
/// (`x_link_wiggle: None`). The wiggle path has no such witness: the wiggle row
/// kernel exposes `hessian_dense`, `directional_derivative_dense` and
/// `second_directional_derivative_dense`, but NO gradient, so nothing compares
/// `evaluate_log_likelihood_and_block_gradients` against a second source once a
/// link warp is installed — and that is the one arm where the design is
/// `beta`-dependent (`q = q0 + Σ_j βw_j·B_j(q0)`, `m1 = 1 + Σ_j βw_j·B'_j(q0)`),
/// i.e. the one arm where a dropped chain-rule term is possible.
///
/// This differentiates the routine against ITSELF: the same call returns `ℓ` and
/// `∇ℓ`, so a central difference of the returned value must reproduce the
/// returned gradient at every coefficient of every block. The step is
/// `ε^(1/3)·(1+|x|)` — the central-difference optimum, derived from `f64::EPSILON`
/// and the coefficient scale, not chosen — and the bound is
/// `64·ε^(2/3)·(1+|analytic|)`, the matching truncation+roundoff floor.
#[test]
fn survival_ls_link_wiggle_block_gradient_matches_finite_difference_2695() {
    let primaries: Vec<[f64; SLS_ROW_K]> = vec![
        [0.2, 0.9, 1.3, 0.6, 0.4, 0.25, 0.3, 0.1, -0.2],
        [-0.4, 0.5, 0.9, -0.8, -0.5, 0.4, -0.25, 0.35, 0.3],
        [1.4, 2.1, 0.8, -1.1, -0.9, 0.2, 0.45, 0.55, -0.35],
        [0.1, 0.6, 1.0, 0.3, 0.2, -0.3, -0.2, 0.15, 0.25],
    ];
    let event = [1.0, 0.0, 1.0, 1.0];
    let weight = [1.0, 0.8, 1.2, 1.1];
    let n = primaries.len();
    let q0_exit = Array1::from_shape_fn(n, |i| -primaries[i][3] * (-primaries[i][6]).exp());
    let knots = Array1::from_vec(vec![
        -3.0, -3.0, -3.0, -3.0, -1.5, 0.0, 1.5, 3.0, 3.0, 3.0, 3.0,
    ]);
    let degree = 3usize;
    let xwiggle =
        monotone_wiggle_basis_with_derivative_order(q0_exit.view(), &knots, degree, 0)
            .expect("link wiggle design");
    let pw = xwiggle.ncols();
    assert!(pw >= 2, "the fixture must install a real wiggle block, got pw={pw}");

    let inverse_link = residual_distribution_inverse_link(ResidualDistribution::Gaussian);
    // BOTH channel layouts. `evaluate_log_likelihood_and_block_gradients` takes a
    // different branch for the threshold and log-sigma blocks depending on
    // whether the family carries separate entry/derivative designs: the `Some`
    // arm contracts the three channels independently, the `None` arm uses the
    // #2342 regrouped `S1·dq_exit + d1_q0·(dq_entry − dq_exit)` sum. The witness
    // fit (an intercept threshold and an intercept log-sigma) takes the `None`
    // arm, so a fixture that only exercises `Some` would leave the live branch
    // unwitnessed.
    for time_varying_channels in [true, false] {
    let mut family = survival_ls_joint_oracle_family(&inverse_link, &primaries, &event, &weight);
    if !time_varying_channels {
        family.x_threshold_entry = None;
        family.x_threshold_deriv = None;
        family.x_log_sigma_entry = None;
        family.x_log_sigma_deriv = None;
    }
    family.x_link_wiggle = Some(DesignMatrix::Dense(
        gam_linalg::matrix::DenseDesignMatrix::from(xwiggle.clone()),
    ));
    family.wiggle_knots = Some(knots.clone());
    family.wiggle_degree = Some(degree);

        // The oracle family's three additive designs are single columns holding the
        // primary channels, so `eta_channel = channel · beta` exactly and the states
        // can be rebuilt from the coefficients alone.
        // Small positive amplitudes. The warp multiplies the event-time Jacobian by
        // `m1 = 1 + sum_j betaw_j * B'_j(q0)`, and the family REFUSES any state whose
        // `d_eta/dt` falls to zero (structural monotonicity, floor 1e-8); at
        // `0.05 + 0.03*j` this fixture's row 1 lands at `d_eta/dt = -1.243e-2` and the
        // gradient call errs before any derivative is compared. These amplitudes keep
        // `m1` within a few percent of 1 while leaving every wiggle column live.
        let beta_w0 = Array1::from_shape_fn(pw, |j| 0.002 + 0.001 * (j as f64));
        let build = |betas: [f64; 3], beta_w: &Array1<f64>| -> Vec<ParameterBlockState> {
            let stacked = |first: usize, second: usize, deriv: usize, scale: f64| {
                let mut eta = Array1::<f64>::zeros(3 * n);
                for i in 0..n {
                    eta[i] = primaries[i][first] * scale;
                    eta[n + i] = primaries[i][second] * scale;
                    eta[2 * n + i] = primaries[i][deriv] * scale;
                }
                eta
            };
            let flat = |channel: usize, scale: f64| {
                Array1::from_shape_fn(n, |i| primaries[i][channel] * scale)
            };
            vec![
                ParameterBlockState {
                    beta: array![betas[0]],
                    eta: stacked(0, 1, 2, betas[0]),
                },
                ParameterBlockState {
                    beta: array![betas[1]],
                    eta: if time_varying_channels {
                        stacked(3, 4, 5, betas[1])
                    } else {
                        flat(3, betas[1])
                    },
                },
                ParameterBlockState {
                    beta: array![betas[2]],
                    eta: if time_varying_channels {
                        stacked(6, 7, 8, betas[2])
                    } else {
                        flat(6, betas[2])
                    },
                },
                ParameterBlockState {
                    beta: beta_w.clone(),
                    eta: xwiggle.dot(beta_w),
                },
            ]
        };

    let betas0 = [1.0_f64, 1.0, 1.0];
    let states = build(betas0, &beta_w0);
    let (ll0, block_gradients) = family
        .evaluate_log_likelihood_and_block_gradients(&states)
        .expect("wiggle block gradients");
    assert_eq!(
        block_gradients.len(),
        4,
        "the wiggle family must report four blocks"
    );
    assert!(ll0.is_finite(), "fixture log-likelihood must be finite");
    let analytic: Vec<f64> = block_gradients
        .iter()
        .flat_map(|block| block.iter().copied())
        .collect();
    assert_eq!(analytic.len(), 3 + pw);

    // DISCRIMINATOR (gam#2695). The trust-region ratio's numerator and
    // denominator do not come from the same evaluator: `actual_reduction` is
    // built from `log_likelihood_only` (the backtracking fast path) while the
    // Newton RHS is built from `evaluate`'s block gradients. If those two
    // evaluate different functions of beta, no gradient fix repairs the ratio.
    // Pin them at the same state before differentiating either.
    {
        use crate::custom_family::CustomFamily;
        let fast = family
            .log_likelihood_only(&states)
            .expect("fast-path log-likelihood");
        assert!(
            (fast - ll0).abs() <= 1e-9 * (1.0 + ll0.abs()),
            "the backtracking fast path `log_likelihood_only` reports {fast:.9e} where \
             `evaluate_log_likelihood_and_block_gradients` reports {ll0:.9e} at the SAME \
             state (arm time_varying_channels={time_varying_channels}); the trust-region ratio \
             compares two different objectives"
        );
    }

    let ll_at = |betas: [f64; 3], beta_w: &Array1<f64>| -> f64 {
        family
            .evaluate_log_likelihood_and_block_gradients(&build(betas, beta_w))
            .expect("perturbed log-likelihood")
            .0
    };

        let cbrt_eps = f64::EPSILON.cbrt();
        let bound_scale = 64.0 * cbrt_eps * cbrt_eps;
        let mut worst = 0.0_f64;
        let mut worst_index = 0usize;
        for index in 0..analytic.len() {
            let base = if index < 3 {
                betas0[index]
            } else {
                beta_w0[index - 3]
            };
            let h = cbrt_eps * (1.0 + base.abs());
            let shift = |delta: f64| -> f64 {
                let mut betas = betas0;
                let mut beta_w = beta_w0.clone();
                if index < 3 {
                    betas[index] = base + delta;
                } else {
                    beta_w[index - 3] = base + delta;
                }
                ll_at(betas, &beta_w)
            };
            let fd = (shift(h) - shift(-h)) / (2.0 * h);
            let tol = bound_scale * (1.0 + analytic[index].abs());
            let drift = (fd - analytic[index]).abs();
            if drift > worst {
                worst = drift;
                worst_index = index;
            }
            assert!(
                drift <= tol,
                "arm time_varying_channels={time_varying_channels}, coefficient {index} \
             (block {}): analytic ∂ℓ/∂β = {:.9e} but the central \
             difference of the SAME call's ℓ is {:.9e} (drift {:.3e} > {:.3e}); the joint \
             gradient does not differentiate the log-likelihood it returns",
                if index < 3 { index } else { 3 },
                analytic[index],
                fd,
                drift,
                tol
            );
        }
        // Non-vacuity: the gradient must not be the zero vector at this fixture, or
        // the loop above would pass on an empty claim.
        assert!(
            analytic.iter().any(|value| value.abs() > 1e-6),
            "arm time_varying_channels={time_varying_channels}: fixture must produce a non-trivial \
         gradient (worst drift {worst:.3e} at {worst_index})"
        );
    }
}

/// gam#2695 — the same oracle at a warp that is actually ON.
///
/// `survival_ls_link_wiggle_block_gradient_matches_finite_difference_2695` runs
/// at `betaw_j = 0.002 + 0.001·j`, i.e. `m1 = 1 + Σ_j βw_j·B'_j(q0)` within a
/// few percent of 1, because at larger amplitudes THAT fixture's row 1 drives
/// `dη/dt` negative and the family refuses before any derivative is compared.
/// A warp that is off is exactly the state in which a dropped warp chain-rule
/// term is invisible, and that is why the oracle is green while the production
/// witness is not: measured on
/// `survival_location_scale_saved_fit_preserves_linkwiggle_metadata`, the
/// coordinates whose analytic `∂ℓ/∂β` disagrees with a central difference of
/// the solver's own objective are exactly the ones evaluated at `βw = O(1)`,
/// and the ones at `βw ≈ 1e-6` agree to nine digits.
///
/// The refusal is avoidable rather than intrinsic. `qdot = m1·r` with
/// `r = inv_sigma·(η_t·η_ls' − η_t')`, so on the layout the production witness
/// actually uses — a time-INVARIANT threshold and log-sigma, i.e.
/// `x_threshold_deriv = x_log_sigma_deriv = None` — `r ≡ 0`, the warp cannot
/// touch the event Jacobian at all, and `βw` is free to be O(1). This test
/// therefore reproduces the witness's own channel layout AND its warp
/// magnitude, which is the pair the existing oracle cannot hold at once.
#[test]
fn survival_ls_link_wiggle_block_gradient_matches_finite_difference_at_a_real_warp_2695() {
    survival_ls_link_wiggle_real_warp_oracle_2695(3.0);
}

/// gam#2695 — the same real warp, with the knot domain DELIBERATELY narrower
/// than the range of `q0` the rows sit at.
///
/// The wiggle knots are frozen at fit setup from the seed `q0`, and `q0`
/// depends on the threshold and log-sigma coefficients
/// (`q0 = −η_t·e^{−η_ls}`), which move by orders of magnitude during the outer
/// search. So a production fit spends most of its iterates with rows OUTSIDE
/// the warp's own knot domain, and that is where `create_ispline_dense`'s
/// saturating convention and `create_ispline_derivative_dense`'s
/// linear-extension convention disagree. Every arm with the rows inside the
/// span — including the wide-span arm above — is blind to it.
#[test]
fn survival_ls_link_wiggle_block_gradient_matches_finite_difference_outside_the_knot_domain_2695() {
    survival_ls_link_wiggle_real_warp_oracle_2695(0.5);
}

fn survival_ls_link_wiggle_real_warp_oracle_2695(knot_half_span: f64) {
    let primaries: Vec<[f64; SLS_ROW_K]> = vec![
        [0.2, 0.9, 1.3, 0.6, 0.4, 0.25, 0.3, 0.1, -0.2],
        [-0.4, 0.5, 0.9, -0.8, -0.5, 0.4, -0.25, 0.35, 0.3],
        [1.4, 2.1, 0.8, -1.1, -0.9, 0.2, 0.45, 0.55, -0.35],
        [0.1, 0.6, 1.0, 0.3, 0.2, -0.3, -0.2, 0.15, 0.25],
    ];
    let event = [1.0, 0.0, 1.0, 1.0];
    let weight = [1.0, 0.8, 1.2, 1.1];
    let n = primaries.len();
    let q0_exit = Array1::from_shape_fn(n, |i| -primaries[i][3] * (-primaries[i][6]).exp());
    let half = knot_half_span;
    let knots = Array1::from_vec(vec![
        -half,
        -half,
        -half,
        -half,
        -0.5 * half,
        0.0,
        0.5 * half,
        half,
        half,
        half,
        half,
    ]);
    // State which regime this arm is in, so neither can silently become the
    // other: `[-half, half]` is the modelling interval the I-spline is
    // saturating outside of.
    let outside = q0_exit.iter().filter(|q| q.abs() > half).count();
    if half < 1.0 {
        assert!(
            outside > 0 && outside < n,
            "the narrow-span arm must STRADDLE the knot domain [{:.3}, {:.3}] — rows outside \
             it exercise the saturating branch and rows inside it keep the warp multiplier \
             materially away from 1; got {outside} of {n} outside, q0 = {q0_exit:?}",
            -half,
            half
        );
    } else {
        assert_eq!(
            outside, 0,
            "the wide-span arm must keep every row inside the knot domain"
        );
    }
    let degree = 3usize;
    let xwiggle =
        monotone_wiggle_basis_with_derivative_order(q0_exit.view(), &knots, degree, 0)
            .expect("link wiggle design");
    let pw = xwiggle.ncols();
    assert!(pw >= 2, "the fixture must install a real wiggle block, got pw={pw}");

    let inverse_link = residual_distribution_inverse_link(ResidualDistribution::Gaussian);
    let mut family = survival_ls_joint_oracle_family(&inverse_link, &primaries, &event, &weight);
    // The witness's layout: time-invariant threshold and log-sigma. This is the
    // `None` arm of `evaluate_log_likelihood_and_block_gradients`, and it is
    // what makes `r ≡ 0` so a real warp is admissible.
    family.x_threshold_entry = None;
    family.x_threshold_deriv = None;
    family.x_log_sigma_entry = None;
    family.x_log_sigma_deriv = None;
    family.x_link_wiggle = Some(DesignMatrix::Dense(
        gam_linalg::matrix::DenseDesignMatrix::from(xwiggle.clone()),
    ));
    family.wiggle_knots = Some(knots.clone());
    family.wiggle_degree = Some(degree);

    let beta_w0 = Array1::from_shape_fn(pw, |j| 0.30 + 0.10 * (j as f64));
    let build = |betas: [f64; 3], beta_w: &Array1<f64>| -> Vec<ParameterBlockState> {
        let stacked = |first: usize, second: usize, deriv: usize, scale: f64| {
            let mut eta = Array1::<f64>::zeros(3 * n);
            for i in 0..n {
                eta[i] = primaries[i][first] * scale;
                eta[n + i] = primaries[i][second] * scale;
                eta[2 * n + i] = primaries[i][deriv] * scale;
            }
            eta
        };
        let flat = |channel: usize, scale: f64| {
            Array1::from_shape_fn(n, |i| primaries[i][channel] * scale)
        };
        vec![
            ParameterBlockState {
                beta: array![betas[0]],
                eta: stacked(0, 1, 2, betas[0]),
            },
            ParameterBlockState {
                beta: array![betas[1]],
                eta: flat(3, betas[1]),
            },
            ParameterBlockState {
                beta: array![betas[2]],
                eta: flat(6, betas[2]),
            },
            ParameterBlockState {
                beta: beta_w.clone(),
                eta: xwiggle.dot(beta_w),
            },
        ]
    };

    let betas0 = [1.0_f64, 1.0, 1.0];
    let states = build(betas0, &beta_w0);
    let (ll0, block_gradients) = family
        .evaluate_log_likelihood_and_block_gradients(&states)
        .expect("wiggle block gradients at a real warp");
    assert!(ll0.is_finite(), "fixture log-likelihood must be finite");

    // Non-vacuity: the warp must actually be ON. `m1 = 1 + Σ_j βw_j·B'_j(q0)`
    // is the factor every threshold / log-sigma channel is scaled by, so if it
    // is 1 to a few percent this test measures the same thing the existing
    // oracle already does.
    let warp = family
        .wiggle_geometry(q0_exit.view(), beta_w0.view())
        .expect("wiggle geometry")
        .expect("the fixture installs knots and a degree");
    let max_warp = warp
        .dq_dq0
        .iter()
        .map(|value| (value - 1.0).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_warp > 0.2,
        "the warp must be materially on for this test to differ from the small-amplitude \
         oracle; max |m1 - 1| = {max_warp:.3e}"
    );

    let analytic: Vec<f64> = block_gradients
        .iter()
        .flat_map(|block| block.iter().copied())
        .collect();
    assert_eq!(analytic.len(), 3 + pw);

    let ll_at = |betas: [f64; 3], beta_w: &Array1<f64>| -> f64 {
        family
            .evaluate_log_likelihood_and_block_gradients(&build(betas, beta_w))
            .expect("perturbed log-likelihood")
            .0
    };

    let cbrt_eps = f64::EPSILON.cbrt();
    let bound_scale = 64.0 * cbrt_eps * cbrt_eps;
    for index in 0..analytic.len() {
        let base = if index < 3 {
            betas0[index]
        } else {
            beta_w0[index - 3]
        };
        let h = cbrt_eps * (1.0 + base.abs());
        let shift = |delta: f64| -> f64 {
            let mut betas = betas0;
            let mut beta_w = beta_w0.clone();
            if index < 3 {
                betas[index] = base + delta;
            } else {
                beta_w[index - 3] = base + delta;
            }
            ll_at(betas, &beta_w)
        };
        let fd = (shift(h) - shift(-h)) / (2.0 * h);
        let tol = bound_scale * (1.0 + analytic[index].abs());
        assert!(
            (fd - analytic[index]).abs() <= tol,
            "coefficient {index} (block {}) at a REAL warp (max |m1-1| = {max_warp:.3e}): \
             analytic ∂ℓ/∂β = {:.9e} but the central difference of the SAME call's ℓ is \
             {fd:.9e} (drift {:.3e} > {tol:.3e})",
            if index < 3 { index } else { 3 },
            analytic[index],
            (fd - analytic[index]).abs(),
        );
    }
}

/// gam#2695 — the OBSERVED INFORMATION must be a continuous function of β as a
/// row's `q₀` crosses a knot of the link warp.
///
/// This is the contract taken from the side the inner solve actually refuses
/// on. `Φ = ½ Σ g(λ(Z_JᵀHZ_J))` is part of the objective the trust region
/// accepts on, so a step in `H` is a step in the OBJECTIVE and
/// `actual/predicted` cannot approach `1` at any step size — the `[0,0,2,0]`
/// signature this issue is named for.
///
/// Three things the fixture has to get right, each of which silently defeats
/// the measurement when it does not:
///
/// * **The crossing row must be an EVENT row.** `m1 = 1 + Σ βw_j I′_j(q1)`
///   reaches the likelihood only through `log g`, which is added when
///   `w·d ≠ 0`. A censored crossing row measures the warp's VALUE channel alone
///   and reports "continuous" for the wrong reason.
/// * **The warp must be ON.** The `I″` channel that survives at `βw = 0` is
///   real, but the `I‴` one is `βw`-weighted, and only the second is what the
///   knot vector fixes at degree 3.
/// * **The knots must be the ones production builds.** The negative control
///   below is the same fixture on a CLAMPED vector, where the measurement fails.
///
/// The assertion is scale-free: the gap across the knot must FALL with the
/// step. A step leaves it flat.
#[test]
fn joint_hessian_is_continuous_as_q0_crosses_a_link_warp_knot_2695() {
    let (warp_coarse, warp_fine) = link_warp_hessian_gap_across_a_knot_2695(3, true, 3.0e-2);
    assert!(
        warp_coarse > 0.0,
        "the Hessian must respond to β at all for this measurement to mean anything"
    );
    // A step leaves the gap flat in `h`; a continuous `H` divides it by the same
    // factor the step was divided by. Allow half an order against the exact
    // 100× so the pin reads the ORDER, not a rate.
    assert!(
        warp_fine <= warp_coarse / 50.0,
        "the joint Hessian does not close across a link-warp knot: the gap is \
         {warp_coarse:.6e} at h=1e-3 and {warp_fine:.6e} at h=1e-5, a ratio of {:.3e} \
         against the 100x a continuous H must give",
        warp_coarse / warp_fine.max(f64::MIN_POSITIVE),
    );
}

/// gam#2695 — the optimizer consumes `∇Φ`, not only `Φ`, so the realized
/// composed-warp degree must make that analytic gradient continuous when an
/// EVENT row's model-dependent index crosses an interior knot.
///
/// This pin reads the production Jeffreys gradient across an event-row
/// crossing. Measured on this fixture for degrees 3 to 6, that gradient steps
/// at degree 3 and is continuous from degree 4 on, which is what sets the floor.
#[test]
fn the_objective_jeffreys_gradient_closes_across_a_link_warp_knot_at_the_built_degree_2695() {
    let degree = crate::wiggle::composed_warp_minimum_degree();
    for amplitude in [1.0e-6_f64, 3.0e-2] {
        let (coarse, fine) = link_warp_knot_crossing_gap_2695(
            degree,
            true,
            amplitude,
            LinkWarpKnotReading::ObjectiveJeffreysGradient,
        );
        assert!(
            coarse > 0.0,
            "∇Φ must respond to the event-row knot crossing for this measurement to \
             mean anything (degree {degree}, βw={amplitude:.1e})"
        );
        assert!(
            fine <= coarse / 50.0,
            "the inner objective's Jeffreys gradient does not close across a link-warp \
             knot at degree {degree}, βw={amplitude:.1e}: gap {coarse:.6e} at h=1e-3 \
             and {fine:.6e} at h=1e-5, a ratio of {:.3e} against the 100x a continuous \
             gradient must give",
            coarse / fine.max(f64::MIN_POSITIVE),
        );
    }
}

/// `(gap at h=1e-3, gap at h=1e-5)` of the joint Hessian across a knot that one
/// EVENT row's exit `q₀` crosses as `β_thr` moves through `1`.
///
/// `q₀ = −η_t·e^{−η_ls}` and both predictors are linear in their single
/// coefficient here, so at `β_ls = 1` every row's exit `q₀` is exactly linear in
/// `β_thr`: the knot is placed ON row 2's `q₀` at `β_thr = 1` and the crossing
/// is known rather than searched for.
fn link_warp_hessian_gap_across_a_knot_2695(
    degree: usize,
    warp_knots: bool,
    warp_amplitude: f64,
) -> (f64, f64) {
    link_warp_knot_crossing_gap_2695(
        degree,
        warp_knots,
        warp_amplitude,
        LinkWarpKnotReading::ObservedInformation,
    )
}

/// `(gap at h=1e-3, gap at h=1e-5)` of `read` across a knot that one EVENT row's
/// exit `q₀` crosses as `β_thr` moves through `1`.
fn link_warp_knot_crossing_gap_2695(
    degree: usize,
    warp_knots: bool,
    warp_amplitude: f64,
    read: LinkWarpKnotReading,
) -> (f64, f64) {
    let primaries: Vec<[f64; SLS_ROW_K]> = vec![
        [0.2, 0.9, 1.3, 0.6, 0.4, 0.25, 0.3, 0.1, -0.2],
        [-0.4, 0.5, 0.9, -0.8, -0.5, 0.4, -0.25, 0.35, 0.3],
        [1.4, 2.1, 0.8, -1.1, -0.9, 0.2, 0.45, 0.55, -0.35],
        [0.1, 0.6, 1.0, 0.3, 0.2, -0.3, -0.2, 0.15, 0.25],
    ];
    let event = [1.0, 0.0, 1.0, 1.0];
    let weight = [1.0, 0.8, 1.2, 1.1];
    let n = primaries.len();
    let q0_slope = |row: usize| -> f64 { -primaries[row][3] * (-primaries[row][6]).exp() };
    const B_STAR: f64 = 1.0;
    // event = 1.0, so the `log g` channel that carries `m1` is live on the row
    // that crosses.
    const CROSSING_ROW: usize = 2;
    assert_eq!(event[CROSSING_ROW], 1.0, "the crossing row must be an event row");

    let centre = q0_slope(CROSSING_ROW) * B_STAR;
    let knots = if warp_knots {
        // A simple-knot grid of unit spans whose interior lands on `centre`.
        let spans = 4usize;
        Array1::from_shape_fn(spans + 1 + 2 * degree, |i| {
            centre + (i as f64 - (degree + 2) as f64)
        })
    } else {
        let left = centre - 2.0;
        let right = centre + 2.0;
        let mut values = vec![left; degree + 1];
        values.push(centre - 1.0);
        values.push(centre);
        values.push(centre + 1.0);
        values.extend(std::iter::repeat_n(right, degree + 1));
        Array1::from_vec(values)
    };

    let seed_q0 = Array1::from_shape_fn(n, |i| q0_slope(i) * B_STAR);
    let xwiggle =
        monotone_wiggle_basis_with_derivative_order(seed_q0.view(), &knots, degree, 0)
            .expect("link wiggle design");
    let pw = xwiggle.ncols();
    assert!(pw >= 2, "the fixture must install a real wiggle block, got pw={pw}");

    let inverse_link = residual_distribution_inverse_link(ResidualDistribution::Gaussian);
    let mut family = survival_ls_joint_oracle_family(&inverse_link, &primaries, &event, &weight);
    family.x_link_wiggle = Some(DesignMatrix::Dense(
        gam_linalg::matrix::DenseDesignMatrix::from(xwiggle.clone()),
    ));
    family.wiggle_knots = Some(knots.clone());
    family.wiggle_degree = Some(degree);
    let beta_w = Array1::from_shape_fn(pw, |j| warp_amplitude * (1.0 + 0.3 * (j as f64)));

    let states_at = |beta_thr: f64| -> Vec<ParameterBlockState> {
        let stacked = |first: usize, second: usize, deriv: usize, scale: f64| {
            let mut eta = Array1::<f64>::zeros(3 * n);
            for i in 0..n {
                eta[i] = primaries[i][first] * scale;
                eta[n + i] = primaries[i][second] * scale;
                eta[2 * n + i] = primaries[i][deriv] * scale;
            }
            eta
        };
        vec![
            ParameterBlockState {
                beta: array![1.0],
                eta: stacked(0, 1, 2, 1.0),
            },
            ParameterBlockState {
                beta: array![beta_thr],
                eta: stacked(3, 4, 5, beta_thr),
            },
            ParameterBlockState {
                beta: array![1.0],
                eta: stacked(6, 7, 8, 1.0),
            },
            ParameterBlockState {
                beta: beta_w.clone(),
                eta: xwiggle.dot(&beta_w),
            },
        ]
    };
    let hessian_at = |beta_thr: f64| -> Array2<f64> {
        let states = states_at(beta_thr);
        family
            .exact_newton_joint_hessian(&states)
            .expect("joint hessian across the knot")
            .expect("the family exposes an exact joint hessian")
    };
    let jeffreys_gradient_at =
        |beta_thr: f64, h_joint: &Array2<f64>| -> Array1<f64> {
            let states = states_at(beta_thr);
            let p = h_joint.nrows();
            let z = Array2::<f64>::eye(p);
            let weight = gam_solve::estimate::reml::jeffreys_subspace::JointJeffreysPlan::prepare(
                h_joint.view(),
                z.view(),
            )
            .expect("joint Jeffreys plan across the knot")
            .contracted_trace_weight();
            (0..p)
                .map(|k| {
                    let moved = family
                        .exact_newton_joint_hessian_directional_derivative_rescaled(
                            &states,
                            &z.column(k).to_owned(),
                            0.0,
                        )
                        .expect("joint hessian derivative across the knot")
                        .expect("the family exposes the derivative of its joint hessian");
                    0.5 * (&weight * &moved).sum()
                })
                .collect()
        };

    let straddles = |h: f64| {
        // Confirm the step really straddles the knot before reading the gap.
        let q0_plus = q0_slope(CROSSING_ROW) * (B_STAR + h);
        let q0_minus = q0_slope(CROSSING_ROW) * (B_STAR - h);
        assert!(
            (q0_plus - centre).signum() != (q0_minus - centre).signum(),
            "step h={h:.1e} must straddle the knot {centre:.9e}; got q0 {q0_minus:.9e} \
             and {q0_plus:.9e}"
        );
    };
    let gap = |h: f64| -> f64 {
        straddles(h);
        let plus = hessian_at(B_STAR + h);
        let minus = hessian_at(B_STAR - h);
        match read {
            LinkWarpKnotReading::ObservedInformation => plus
                .iter()
                .zip(minus.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max),
            // The OBJECTIVE's own term, not a matrix norm of its input. `Φ` is
            // what `trial_penalty` subtracts and what the accept test therefore
            // compares, so this is the quantity whose continuity the trust
            // region needs — read on the FULL identifiable span (`Z_J = I`),
            // which is what the inner solve installs for this family.
            LinkWarpKnotReading::ObjectiveJeffreysTerm => {
                (jeffreys_value_2695(&plus) - jeffreys_value_2695(&minus)).abs()
            }
            LinkWarpKnotReading::ObjectiveJeffreysGradient => {
                let plus_gradient = jeffreys_gradient_at(B_STAR + h, &plus);
                let minus_gradient = jeffreys_gradient_at(B_STAR - h, &minus);
                plus_gradient
                    .iter()
                    .zip(minus_gradient.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max)
            }
        }
    };
    (gap(1.0e-3), gap(1.0e-5))
}

/// Which quantity a knot-crossing measurement reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LinkWarpKnotReading {
    /// The joint observed information `H` the Jeffreys term is built from.
    ObservedInformation,
    /// `Φ = ½ Σ g(λ(Z_JᵀHZ_J))`, the term of the inner objective itself.
    ObjectiveJeffreysTerm,
    /// `∇Φ`, the analytic gradient used by the Newton right-hand side and KKT gate.
    ObjectiveJeffreysGradient,
}

/// `Φ` at a joint Hessian, on the full identifiable span, through the SAME entry
/// point the inner solve's accept test uses.
fn jeffreys_value_2695(h_joint: &Array2<f64>) -> f64 {
    let p = h_joint.nrows();
    let z = Array2::<f64>::eye(p);
    gam_solve::estimate::reml::jeffreys_subspace::JointJeffreysPlan::prepare(
        h_joint.view(),
        z.view(),
    )
    .expect("joint Jeffreys term at the crossing fixture")
    .value()
}

// The INDEPENDENT dense oracle `SurvivalLsJointNllProgram` is restored here
// too: `d484a091a` deleted it (a test-only `RowProgram<9>` impl, so vacuously
// unreachable from any binary) and only a doc comment elsewhere in this file
// still named it. It re-enters verbatim, because its whole value is that it is
// a SECOND, generic expression of the row NLL that the production hand path is
// graded against — rewriting it would forfeit that independence. A trait impl
// needs a named type, so this one item cannot be a closure; the two gates that
// consume it own nothing else a sweep can name.

/// #932 (survival follow-up, the issue's named next step): the survival
/// location-scale JOINT row NLL written ONCE over generic jet scalars in the
/// production kernel's nine linear-predictor primaries
/// `(h0, h1, d_raw, eta_t_exit, eta_t_entry, eta_t_deriv, eta_ls_exit,
/// eta_ls_entry, eta_ls_deriv)` — the exact `SLS_ROW_K` channel layout of
/// [`SurvivalLsRowKernel`]. The whole nonlinear composition that the
/// production path hand-writes is expressed here as generic `JetScalar`
/// arithmetic:
///
/// ```text
///   u0 = (h0 − eta_t_entry) · exp(−eta_ls_entry)          (entry index)
///   u1 = (h1 − eta_t_exit)  · exp(−eta_ls_exit)           (exit index)
///   g  = exp(−eta_ls_exit)·(d_raw − eta_t_deriv − (h1 − eta_t_exit)·eta_ls_deriv)
///   nll = w·[ log S(u0) − (1−d)·log S(u1) − d·(log f(u1) + log g) ]
/// ```
///
/// so the tower mechanizes EXACTLY the calculus the hand path splits
/// across `q_chain_derivs_scalar` + `compose_survival_dynamic_q` (the
/// per-row `D/D2/D3` map tensors of `SurvivalLsRowKernel::row_maps`) and
/// the `row_kernel` / `row_third_contracted` Faà di Bruno accumulation
/// loops — the entry/exit/qdot cross blocks where the #736 bug genus
/// lives. Tail-critical primitives enter through the family's OWN
/// hand-certified stacks (`survival_ls_log_survival_stack` /
/// `_log_pdf_stack` / `_positive_log_stack`), so no probit/CLogLog/logit
/// primitive is re-derived: only the composition is mechanized.
struct SurvivalLsJointNllProgram<'a> {
    inverse_link: &'a InverseLink,
    primaries: Vec<[f64; SLS_ROW_K]>,
    event: Vec<f64>,
    weight: Vec<f64>,
}

impl gam_math::jet_tower::RowProgram<SLS_ROW_K> for SurvivalLsJointNllProgram<'_> {
    fn n_rows(&self) -> usize {
        self.primaries.len()
    }

    fn primaries(&self, row: usize) -> Result<[f64; SLS_ROW_K], String> {
        self.primaries
            .get(row)
            .copied()
            .ok_or_else(|| format!("survival LS joint program: row {row} out of range"))
    }

    fn eval<S: gam_math::jet_scalar::JetScalar<SLS_ROW_K>>(
        &self,
        row: usize,
        p: &[S; SLS_ROW_K],
    ) -> Result<S, String> {
        let w = *self
            .weight
            .get(row)
            .ok_or_else(|| format!("survival LS joint program: weight row {row} missing"))?;
        let d = self.event[row];
        if w <= 0.0 {
            return Ok(S::constant(0.0));
        }

        // Entry index: u0 = (h0 − eta_t_entry) · exp(−eta_ls_entry): the scale
        // divides the whole residual, time transform included (#2695).
        let inv_sigma_entry = p[7].neg().exp();
        let u0 = p[0].sub(&p[4]).mul(&inv_sigma_entry);
        // Exit index: u1 = (h1 − eta_t_exit) · exp(−eta_ls_exit).
        let inv_sigma_exit = p[6].neg().exp();
        let residual_exit = p[1].sub(&p[3]);
        let u1 = residual_exit.mul(&inv_sigma_exit);
        // Event Jacobian g = du1/dt
        //   = exp(−eta_ls_exit)·(d_raw − eta_t_deriv − (h1 − eta_t_exit)·eta_ls_deriv).
        let g = inv_sigma_exit.mul(&p[2].sub(&p[5]).sub(&residual_exit.mul(&p[8])));

        // NLL = w·log S(u0) − w(1−d)·log S(u1) − w·d·(log f(u1) + log g),
        // term-for-term the sign layout of `SurvivalExactRowKernel::
        // log_likelihood` / `nll_index_tower` (left truncation divides the
        // likelihood by S(u0), so its log ADDS to the NLL).
        let mut nll = u0
            .compose_unary(survival_ls_log_survival_stack(
                self.inverse_link,
                u0.value(),
            )?)
            .scale(w);

        let censored_weight = w * (1.0 - d);
        if censored_weight != 0.0 {
            nll = nll.add(
                &u1.compose_unary(survival_ls_log_survival_stack(
                    self.inverse_link,
                    u1.value(),
                )?)
                .scale(-censored_weight),
            );
        }

        let event_weight = w * d;
        if event_weight != 0.0 {
            nll = nll
                .add(
                    &u1.compose_unary(survival_ls_log_pdf_stack(
                        self.inverse_link,
                        u1.value(),
                        0.0,
                    )?)
                    .scale(-event_weight),
                )
                .add(
                    &g.compose_unary(survival_ls_positive_log_stack(g.value()))
                        .scale(-event_weight),
                );
        }

        Ok(nll)
    }
}

// ─── #932 packed-directional oracle, restored (#2818) ───────────────────────
//
// `c0a21b554` deleted both gates below because they no longer compiled, and they
// no longer compiled because `d484a091a` had deleted `Tower4::third_contracted`
// and `Tower4::fourth_contracted` from `gam-math` — two `pub` Rust-library
// methods whose only callers were tests, so neither emits a symbol in the CLI or
// pyffi binary and the sweep's criterion ("no production artifact links this
// function") held vacuously. The oracle they served —
// `SurvivalLsJointNllProgram` as an INDEPENDENT `RowProgram<9>`, and the
// production `RowKernel::row_third_contracted` / `row_fourth_contracted` under
// test — survived untouched.
//
// The rebuild contracts the dense tower from its `pub` `t3` / `t4` fields in the
// definitional full-nest form, inside the test. That is strictly stronger than
// what was lost: the oracle no longer routes through a shared `gam-math` helper
// the code under test could have been co-wrong with, and neither gate owns a
// named test-only item for a future sweep to prune — the fixture and the whole
// body are closures.

/// #932 STRESS hardening of [`survival_ls_packed_directional_matches_dense_tower_932`].
///
/// The benign-fixture oracle above proves the packed `OneSeed`/`TwoSeed`
/// contractions equal the independent dense `Tower4<9>` on moderate primaries.
/// This arm hardens that gate in two ways a benign equality check cannot:
///
///   1. HIGH-CURVATURE / NEAR-DEGENERATE fixture. The primaries are pushed into
///      the regime where the per-row NLL stacks saturate and their high-order
///      jets blow up — exactly where a dropped/mis-scaled 3rd-or-4th-order term
///      hides on a benign point:
///        * deep-tail exit/entry indices `u0,u1` (large negative → `log S`
///          curvature large; the `compose_unary` survival stack is evaluated far
///          from 0 where its 3rd/4th derivatives dominate);
///        * extreme `log-σ` channels (`exp(−η_lσ)` spans ~e^−2..e^2), so the
///          threshold contributions to `u0,u1,g` are strongly amplified;
///        * a deliberately SMALL-but-positive event Jacobian `g` (near the
///          `log g` singularity, where `∂ⁿ log g = (−1)ⁿ⁻¹(n−1)!/gⁿ` is huge),
///          stressing the `survival_ls_positive_log_stack` chain at 3rd/4th order.
///      A vacuity guard asserts the fixture actually reaches this regime (small
///      `g`, large `|u|`) so the stress is real, not nominal.
///
///   2. PLANTED SIGN-FLIP tripwire. Equality `packed == dense` alone does not
///      prove the oracle could SEE a wrong packed value. After the exact match we
///      negate a representative 4th-order cross entry and assert the packed value
///      does NOT match the flip — i.e. the oracle has genuine resolving power
///      against a sign/term error on the very block it guards.
#[test]
fn survival_ls_packed_directional_matches_dense_tower_high_curvature_932() {
    let join_result = std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(|| {
            use crate::row_kernel::RowKernel;
            use gam_math::jet_tower::{Tower4, program_full_tower};

            let dense_third = |tower: &Tower4<SLS_ROW_K>, dir: &[f64; SLS_ROW_K]| {
                let mut out = [[0.0_f64; SLS_ROW_K]; SLS_ROW_K];
                for a in 0..SLS_ROW_K {
                    for b in 0..SLS_ROW_K {
                        let mut acc = 0.0;
                        for c in 0..SLS_ROW_K {
                            acc += tower.t3[a][b][c] * dir[c];
                        }
                        out[a][b] = acc;
                    }
                }
                out
            };
            let dense_fourth =
                |tower: &Tower4<SLS_ROW_K>, u: &[f64; SLS_ROW_K], v: &[f64; SLS_ROW_K]| {
                    let mut out = [[0.0_f64; SLS_ROW_K]; SLS_ROW_K];
                    for a in 0..SLS_ROW_K {
                        for b in 0..SLS_ROW_K {
                            let mut acc = 0.0;
                            for c in 0..SLS_ROW_K {
                                for d in 0..SLS_ROW_K {
                                    acc += tower.t4[a][b][c][d] * u[c] * v[d];
                                }
                            }
                            out[a][b] = acc;
                        }
                    }
                    out
                };

            // Channel layout (matches `SurvivalLsJointNllProgram::eval`):
            //   [0]=t_entry [1]=t_exit [2]=t_deriv [3]=thr_exit [4]=thr_entry
            //   [5]=thr_deriv [6]=lσ_exit [7]=lσ_entry [8]=lσ_deriv.
            // These rows drive `u0,u1` deep into the tail and `g` small-positive:
            //   inv_σ_exit = e^{−p6}, u1 = (p1 − p3)·inv_σ_exit,
            //   du1/dt = inv_σ_exit·g, g = p2 − p5 − (p1 − p3)·p8 (must stay > 0
            //   for log g). The scale's `−p6` enters `log(du1/dt)` linearly, so
            //   `g` alone sets the size of the log g jets (#2695).
            let primaries: Vec<[f64; SLS_ROW_K]> = vec![
                // Large log-σ swing (p6=1.8 ⇒ inv_σ_exit≈0.165; p7=−1.6 ⇒
                // inv_σ_entry≈4.95), big thresholds ⇒ |u0|,|u1| large.
                [2.4, -3.1, 0.9, 2.2, 3.5, 0.7, 1.8, -1.6, 0.5],
                // Deep-tail censored row with a SMALL event-Jacobian-style g build
                // and a strongly negative exit index.
                [-2.8, -4.2, 0.35, -2.6, -3.4, 1.3, -1.7, 1.5, 0.9],
                // Near-degenerate g: p2=0.12, g=0.12−0.18−2.4·(−0.6)=1.38 → still
                // positive but with large threshold curvature feeding u1.
                [0.6, 3.8, 0.12, 1.4, 2.1, 0.18, 0.4, -0.5, -0.6],
                // Tiny g with big tail: p2=0.05, g=0.05−0.05−3.7·(−0.04)=0.148
                // (small ⇒ huge log g jets).
                [-1.2, 4.6, 0.05, 0.9, -2.3, 0.05, 1.1, -1.3, -0.04],
            ];
            let event = [1.0, 0.0, 1.0, 1.0];
            let weight = [1.0, 0.9, 1.2, 0.8];
            let n = primaries.len();

            let dirs: [[f64; SLS_ROW_K]; 3] = [
                [0.7, -1.3, 0.5, 0.9, -0.6, 0.3, -1.1, 0.4, 0.8],
                [-0.4, 0.6, -1.1, 0.3, 1.2, -0.7, 0.5, -0.9, 0.2],
                [1.2, 0.2, -0.7, -0.5, 0.4, 1.0, -0.3, 0.6, -1.2],
            ];

            // Vacuity guard: confirm at least one event row actually reaches the
            // high-curvature regime — a small-positive `g` and a large-magnitude
            // exit index `u1` — so the stress is genuine, not a nominal
            // relabelling of a benign point.
            let mut min_event_g = f64::INFINITY;
            let mut max_abs_u1 = 0.0_f64;
            for (row, p) in primaries.iter().enumerate() {
                let inv_sigma_exit = (-p[6]).exp();
                let u1 = (p[1] - p[3]) * inv_sigma_exit;
                let g = p[2] - p[5] - (p[1] - p[3]) * p[8];
                assert!(
                    g > 0.0,
                    "fixture row {row} has non-positive event Jacobian g={g:.4e}; log g undefined"
                );
                if event[row] != 0.0 {
                    min_event_g = min_event_g.min(g);
                }
                max_abs_u1 = max_abs_u1.max(u1.abs());
            }
            assert!(
                min_event_g < 0.2,
                "high-curvature fixture vacuous: smallest event-row g={min_event_g:.4e} is not \
                 near the log g singularity (want < 0.2); the small-g 3rd/4th-order stress is \
                 absent"
            );
            assert!(
                max_abs_u1 > 3.0,
                "high-curvature fixture vacuous: largest |u1|={max_abs_u1:.4e} is not deep in \
                 the survival tail (want > 3.0); the saturated log-survival curvature stress is \
                 absent"
            );

            for distribution in [
                ResidualDistribution::Gaussian,
                ResidualDistribution::Gumbel,
                ResidualDistribution::Logistic,
            ] {
                let inverse_link = residual_distribution_inverse_link(distribution);
                let family =
                    survival_ls_joint_oracle_family(&inverse_link, &primaries, &event, &weight);
                let states = survival_ls_joint_oracle_states(&primaries);
                let dynamic = family
                    .build_dynamic_geometry(&states)
                    .expect("dynamic geometry");
                let kernel = SurvivalLsRowKernel {
                    family: &family,
                    dynamic: &dynamic,
                    deriv_log_scale: 0.0,
                    offsets: family.joint_block_offsets(),
                };
                let program = SurvivalLsJointNllProgram {
                    inverse_link: &inverse_link,
                    primaries: primaries.clone(),
                    event: event.to_vec(),
                    weight: weight.to_vec(),
                };

                // A slightly looser relative tolerance than the benign oracle's
                // 1e-9: the deep-tail/small-g jets have magnitudes up to ~1e3, so
                // the `(1+|want|)` relative band already scales with that; the
                // absolute floor stays tight. A genuine dropped term is
                // O(magnitude), far outside this.
                let rel_tol = 1e-8_f64;

                for row in 0..n {
                    let tower = program_full_tower(&program, row)
                        .expect("dense row tower (high curvature)");
                    for u in &dirs {
                        let dense_third_row = dense_third(&*tower, u);
                        let packed_third =
                            RowKernel::row_third_contracted(&kernel, row, u).expect("packed third");
                        for a in 0..SLS_ROW_K {
                            for b in 0..SLS_ROW_K {
                                let want = dense_third_row[a][b];
                                let got = packed_third[a][b];
                                assert!(
                                    (got - want).abs() <= rel_tol * (1.0 + want.abs()),
                                    "{distribution:?} HC row {row} third[{a}][{b}]: packed \
                                     OneSeed {got} vs dense Tower4 {want}"
                                );
                            }
                        }
                        for v in &dirs {
                            let dense_fourth_row = dense_fourth(&*tower, u, v);
                            let packed_fourth =
                                RowKernel::row_fourth_contracted(&kernel, row, u, v)
                                    .expect("packed fourth");
                            for a in 0..SLS_ROW_K {
                                for b in 0..SLS_ROW_K {
                                    let want = dense_fourth_row[a][b];
                                    let got = packed_fourth[a][b];
                                    assert!(
                                        (got - want).abs() <= rel_tol * (1.0 + want.abs()),
                                        "{distribution:?} HC row {row} fourth[{a}][{b}]: packed \
                                         TwoSeed {got} vs dense Tower4 {want}"
                                    );
                                }
                            }
                        }
                    }
                }

                // ── Planted sign-flip tripwire ──────────────────────────────
                // Pick the event row with the smallest g (max log-g curvature)
                // and a 4th-order cross entry that is genuinely nonzero, then
                // assert that negating the dense truth leaves the packed band:
                // the oracle can SEE a sign/term error on the block it guards
                // (not just confirm equality).
                let trip_row = 3usize; // tiny-g, deep-tail event row
                let du = &dirs[0];
                let dv = &dirs[1];
                let trip_tower = program_full_tower(&program, trip_row).expect("trip tower");
                let dense_fourth_trip = dense_fourth(&*trip_tower, du, dv);
                let packed_fourth = RowKernel::row_fourth_contracted(&kernel, trip_row, du, dv)
                    .expect("trip packed fourth");
                // (t_deriv, lσ_deriv) = [2][8]: a cross block that genuinely
                // couples the event Jacobian's time and scale rates through g.
                // (`[2][6]` is structurally zero: the scale enters `log(du1/dt)`
                // as the linear `−lσ_exit`, #2695.)
                let (ca, cb) = (2usize, 8usize);
                let want = dense_fourth_trip[ca][cb];
                assert!(
                    want.abs() > 1e-6,
                    "{distribution:?} the tripwire entry fourth[{ca}][{cb}] = {want:+.9e} is \
                     numerically zero, so the sign-flip control never ran"
                );
                let flipped = -packed_fourth[ca][cb];
                assert!(
                    (flipped - want).abs() > 1e-8 * (1.0 + want.abs()),
                    "{distribution:?} oracle failed to reject a planted fourth[{ca}][{cb}] sign \
                     flip: flipped {flipped:+.9e} vs dense truth {want:+.9e} — the \
                     high-curvature gate has no resolving power against a cross-block sign error"
                );
            }
        })
        .expect("spawn wide-stack high-curvature packed-directional oracle thread")
        .join();
    assert!(
        join_result.is_ok(),
        "survival LS high-curvature #932 oracle thread must complete"
    );
}

/// #2695: the scale divides the whole standardized residual, time transform
/// included, so `log g` carries `−η_σ` and a covariate-dependent σ is identified.
///
/// The family's log-likelihood must equal the heteroscedastic Gaussian-residual
/// likelihood written out here from the textbook form
/// `u = (h − η_t)/σ`, `g = ḣ/σ`, `ℓ = w·[d(log φ(u1) + log g) + (1−d)·log S(u1) − log S(u0)]`.
/// The former residual `u = h − η_t·e^{−η_σ}` with `g = ḣ` depended on
/// `(η_t, η_σ)` only through `η_t·e^{−η_σ}`, so the per-row reparameterization
/// `(η_t, η_σ) → (c·η_t, η_σ + ln c)` left it exactly unchanged: σ(x) had no
/// likelihood of its own. The negative control computes that former closed form
/// and shows it is blind to the reparameterization while the family is not.
#[test]
fn the_scale_divides_the_time_transform_so_a_covariate_scale_is_identified_2695() {
    let family = survival_exact_newton_test_family();
    let n = family.n;
    let beta_time = 0.6;
    let base = survival_exact_newton_test_states(&family, beta_time, 0.0, 0.0);
    let h_entry: Vec<f64> = (0..n).map(|i| base[0].eta[i]).collect();
    let h_exit: Vec<f64> = (0..n).map(|i| base[0].eta[n + i]).collect();
    let hdot: Vec<f64> = (0..n).map(|i| base[0].eta[2 * n + i]).collect();
    let states_at = |eta_t: &Array1<f64>, eta_ls: &Array1<f64>| {
        let mut states = base.clone();
        states[1].eta = eta_t.clone();
        states[2].eta = eta_ls.clone();
        states
    };
    let log_pdf = |u: f64| -0.5 * u * u - 0.5 * (2.0 * std::f64::consts::PI).ln();
    let log_survival = |u: f64| gam_math::probability::normal_logsf(u);
    // `scaled == true` is the model; `false` is the former ratio-only residual.
    let closed_form = |eta_t: &Array1<f64>, eta_ls: &Array1<f64>, scaled: bool| -> f64 {
        (0..n)
            .map(|i| {
                let s = (-eta_ls[i]).exp();
                let (u0, u1, g) = if scaled {
                    (
                        (h_entry[i] - eta_t[i]) * s,
                        (h_exit[i] - eta_t[i]) * s,
                        hdot[i] * s,
                    )
                } else {
                    (h_entry[i] - eta_t[i] * s, h_exit[i] - eta_t[i] * s, hdot[i])
                };
                let d = family.y[i];
                family.w[i]
                    * (d * (log_pdf(u1) + g.ln()) + (1.0 - d) * log_survival(u1)
                        - log_survival(u0))
            })
            .sum()
    };

    let eta_t = array![0.3, -0.2, 0.5];
    let eta_ls = array![0.4, -0.7, 0.9];
    let c = array![1.7, 0.6, 2.3];
    let eta_t_moved = &eta_t * &c;
    let eta_ls_moved = &eta_ls + &c.mapv(f64::ln);

    let family_base = family
        .log_likelihood_only(&states_at(&eta_t, &eta_ls))
        .expect("family log-likelihood at the base point");
    let family_moved = family
        .log_likelihood_only(&states_at(&eta_t_moved, &eta_ls_moved))
        .expect("family log-likelihood at the reparameterized point");
    let model_base = closed_form(&eta_t, &eta_ls, true);
    let model_moved = closed_form(&eta_t_moved, &eta_ls_moved, true);
    let former_base = closed_form(&eta_t, &eta_ls, false);
    let former_moved = closed_form(&eta_t_moved, &eta_ls_moved, false);

    // Agreement to rounding: every term is O(1), so the band is a few ulps of
    // the magnitudes summed.
    let band = |a: f64, b: f64| 64.0 * f64::EPSILON * (1.0 + a.abs() + b.abs());
    assert!(
        (family_base - model_base).abs() <= band(family_base, model_base),
        "family {family_base:.17e} vs heteroscedastic closed form {model_base:.17e}"
    );
    assert!(
        (family_moved - model_moved).abs() <= band(family_moved, model_moved),
        "family {family_moved:.17e} vs heteroscedastic closed form {model_moved:.17e} \
         at the reparameterized point"
    );
    // Negative control: the former residual cannot see the move ...
    assert!(
        (former_base - former_moved).abs() <= band(former_base, former_moved),
        "the ratio-only residual must be invariant under (c·η_t, η_σ + ln c): \
         {former_base:.17e} vs {former_moved:.17e}"
    );
    // ... while the model resolves it far beyond rounding, so σ(x) is identified.
    assert!(
        (family_base - family_moved).abs() > 1.0e6 * band(family_base, family_moved),
        "σ(x) is not identified: the family is blind to (c·η_t, η_σ + ln c): \
         {family_base:.17e} vs {family_moved:.17e}"
    );
}

/// #2695: a row entering at the origin is not left-truncated, so its likelihood
/// carries no `S(entry)` factor (`survival/base.rs` drops it by the same
/// `age_entry > ENTRY_AT_ORIGIN_THRESHOLD` predicate). The family's
/// log-likelihood and the kernel's entry stack must both see the entry term on
/// the left-truncated row alone. The control conditions every row on its entry
/// and must differ by far more than rounding, so the fixture's entry term is
/// live.
#[test]
fn a_row_entering_at_the_origin_carries_no_entry_factor_2695() {
    let active = [false, true, false];
    let family = SurvivalLocationScaleFamily {
        entry_active: Arc::from(active.to_vec()),
        ..survival_exact_newton_test_family()
    };
    let control = survival_exact_newton_test_family();
    let n = family.n;
    let states = survival_exact_newton_test_states(&family, 0.6, 0.2, -0.3);
    let h_entry: Vec<f64> = (0..n).map(|i| states[0].eta[i]).collect();
    let h_exit: Vec<f64> = (0..n).map(|i| states[0].eta[n + i]).collect();
    let hdot: Vec<f64> = (0..n).map(|i| states[0].eta[2 * n + i]).collect();
    let log_pdf = |u: f64| -0.5 * u * u - 0.5 * (2.0 * std::f64::consts::PI).ln();
    let log_survival = |u: f64| gam_math::probability::normal_logsf(u);
    let closed_form = |entry_on: &[bool]| -> f64 {
        (0..n)
            .map(|i| {
                let (eta_t, s) = (states[1].eta[i], (-states[2].eta[i]).exp());
                let (u0, u1) = ((h_entry[i] - eta_t) * s, (h_exit[i] - eta_t) * s);
                let d = family.y[i];
                let entry = if entry_on[i] { log_survival(u0) } else { 0.0 };
                family.w[i]
                    * (d * (log_pdf(u1) + (hdot[i] * s).ln()) + (1.0 - d) * log_survival(u1)
                        - entry)
            })
            .sum()
    };
    let band = |a: f64, b: f64| 64.0 * f64::EPSILON * (1.0 + a.abs() + b.abs());

    let masked = family.log_likelihood_only(&states).expect("masked log-likelihood");
    let expected = closed_form(&active);
    assert!(
        (masked - expected).abs() <= band(masked, expected),
        "an origin row must carry no S(entry): family {masked:.17e} vs closed form {expected:.17e}"
    );
    let conditioned = control.log_likelihood_only(&states).expect("control log-likelihood");
    let expected_conditioned = closed_form(&[true, true, true]);
    assert!(
        (conditioned - expected_conditioned).abs() <= band(conditioned, expected_conditioned),
        "control: family {conditioned:.17e} vs closed form {expected_conditioned:.17e}"
    );
    assert!(
        (masked - conditioned).abs() > 1.0e6 * band(masked, conditioned),
        "the fixture's entry term must be live: {masked:.17e} vs {conditioned:.17e}"
    );

    // The entry stack of an origin row is exactly zero.
    let dynamic = family.build_dynamic_geometry(&states).expect("dynamic geometry");
    for (row, &on) in active.iter().enumerate() {
        let state = family.row_predictor_state_at(&dynamic, row);
        let kernel = family
            .exact_row_kernel(row, state)
            .expect("row kernel")
            .expect("positive-weight row");
        let entry_stack = [
            kernel.log_s0,
            kernel.r0,
            kernel.dr0,
            kernel.ddr0,
            kernel.dddr0,
        ];
        assert_eq!(
            entry_stack.iter().all(|value| *value == 0.0),
            !on,
            "row {row}: entry stack {entry_stack:?} with entry_active={on}"
        );
    }
}

/// #3090: the direct parametric-AFT step on an indefinite Hessian.
mod absolute_newton_3090;

/// #3185: the direct parametric-AFT backtracking floor and stall.
mod line_search_3185;

/// gam#2695: where the search for a link warp's strengths starts.
mod warp_start_2695;
