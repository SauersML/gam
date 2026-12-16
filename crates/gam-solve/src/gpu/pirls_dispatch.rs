//! Which fixed-ρ P-IRLS fits run on a device, and what the CPU accepts back from it.
//!
//! The device loop is a fast path to the CPU loop's answer and to nothing else. It proposes a mode; the working
//! model then rebuilds its own state there and the CPU loop's certificates decide. A fit the device declines, or
//! whose mode does not certify, runs on the CPU from the caller's start. A fault of an admitted device is an
//! error and is never retried on the CPU.

use crate::estimate::EstimationError;
use crate::gpu::pirls_gpu::{self, cuda::DeviceMode};
use crate::gpu_kernels::pirls_row::PirlsRowModel;
use crate::pirls::{
    ExportedLaplaceCurvature, GamWorkingModel, HessianCurvatureKind, PirlsPenalty, PirlsStatus,
    WorkingModel, WorkingModelPirlsOptions, WorkingModelPirlsResult, array1_l2_norm,
    certify_observed_curvature, penalized_objective_value,
};
use gam_gpu::device_runtime::GpuRuntime;
use gam_problem::Coefficients;
use ndarray::{Array1, Array2};

/// Run `model`'s solve on the device from `start`, which like the model's penalty is in the coordinates of the
/// reparameterisation `qs`. `None` when the CPU loop has to run it.
pub(crate) fn solve_on_device(
    model: &mut GamWorkingModel<'_>,
    options: &WorkingModelPirlsOptions,
    qs: Option<&Array2<f64>>,
    start: &Array1<f64>,
) -> Result<Option<WorkingModelPirlsResult>, EstimationError> {
    let constrained =
        options.linear_constraints.is_some() || options.coefficient_lower_bounds.is_some();
    if constrained || model.firth_bias_reduction {
        return Ok(None);
    }
    let Some(design) = model.x_original.as_dense() else {
        return Ok(None);
    };
    let Some(rows) = PirlsRowModel::for_likelihood(&model.likelihood, &model.link_kind)? else {
        return Ok(None);
    };
    let runtime = GpuRuntime::resolve(gam_gpu::global_policy())
        .map_err(|error| EstimationError::InvalidInput(format!("P-IRLS device: {error}")))?;
    let (n, p) = design.dim();
    if !runtime.is_some_and(|runtime| runtime.policy().dense_hessian_work_target_is_gpu(n, p)) {
        return Ok(None);
    }
    let PirlsPenalty::Dense { s_transformed, .. } = &model.penalty;
    let mode = pirls_gpu::solve_pirls_on_device(
        design.view(),
        model.y,
        model.priorweights,
        model.offset.view(),
        qs.map(|qs| qs.view()),
        &rows,
        start.view(),
        s_transformed.view(),
        options.max_iterations,
        options.convergence_tolerance,
    )
    .map_err(|error| EstimationError::RemlOptimizationFailed(format!("P-IRLS device: {error}")))?;
    match mode {
        Some(mode) => certify_device_mode(model, options, rows.curvature, mode),
        None => Ok(None),
    }
}

/// The CPU loop's report of `mode`: its state is `model`'s own at `mode.beta`, with only `XᵀWX + S_λ` taken from
/// the device. `None` when the state cannot be built, is not stationary by the CPU loop's test, or has another
/// Hessian than the device.
fn certify_device_mode(
    model: &mut GamWorkingModel<'_>,
    options: &WorkingModelPirlsOptions,
    curvature: HessianCurvatureKind,
    mode: DeviceMode,
) -> Result<Option<WorkingModelPirlsResult>, EstimationError> {
    let beta = Coefficients::new(mode.beta);
    model.assembled_hessian = Some(mode.penalized_hessian);
    let state = model.update_with_curvature(&beta, curvature);
    model.assembled_hessian = None;
    let Ok(state) = state else {
        return Ok(None);
    };
    let gradient_norm = array1_l2_norm(&state.gradient);
    if !state.certifies_kkt(gradient_norm, options.convergence_tolerance)
        || !state.hessian.as_dense().is_some_and(|hessian| is_hessian_of(model, hessian))
    {
        return Ok(None);
    }
    let exported_laplace_curvature = match curvature {
        HessianCurvatureKind::Observed => certify_observed_curvature(&state, gradient_norm),
        HessianCurvatureKind::Fisher => ExportedLaplaceCurvature::ExpectedInformationSurrogate,
    };
    Ok(Some(WorkingModelPirlsResult {
        beta,
        status: PirlsStatus::Converged,
        iterations: mode.iterations,
        lastgradient_norm: gradient_norm,
        // The CPU loop's objective is half of `D + βᵀSβ`.
        last_deviance_change: 0.5 * mode.last_objective_change,
        last_step_size: mode.last_step_size,
        last_step_halving: mode.last_step_halving,
        max_abs_eta: gam_linalg::utils::inf_norm(state.eta.iter().copied()),
        min_penalized_deviance: penalized_objective_value(
            &state,
            model.penalized_deviance_scale()?,
            false,
        ),
        constraint_kkt: None,
        final_kkt_tolerance: Some(options.convergence_tolerance),
        // No damping was exercised: 0 reads as no hint (#2469).
        final_lm_lambda: 0.0,
        final_accept_rho: None,
        exported_laplace_curvature,
        state,
    }))
}

/// Whether `hessian` is `XᵀWX + S_λ` at `model`'s own curvature weights, by its product with one vector. The
/// gradient does not depend on this matrix, but `log|H|` and the standard errors are read from it.
fn is_hessian_of(model: &GamWorkingModel<'_>, hessian: &Array2<f64>) -> bool {
    let weights = &model.lasthessian_weights;
    let scale = hessian.diag().mapv(f64::sqrt);
    // Every column takes part in proportion to its own size.
    let probe = Array1::from_shape_fn(scale.len(), |j| (1.0 + (j as f64).sin().abs()) / scale[j]);
    let mut rows = Array1::zeros(weights.len());
    model.transformed_matvec_array_into(&probe, &mut rows);
    rows *= weights;
    let PirlsPenalty::Dense { s_transformed, .. } = &model.penalty;
    let expected = model.transformed_transpose_matvec(&rows) + s_transformed.dot(&probe);
    // Entry `(i, j)` is at most `scale_i·scale_j`, and each of the two products accumulates over the rows and the
    // columns twice.
    let rounding = 4.0
        * gam_linalg::roundoff::accumulation_growth(weights.len() + scale.len())
        * probe.dot(&scale);
    (hessian.dot(&probe) - expected)
        .iter()
        .zip(&scale)
        .all(|(gap, scale)| gap.abs() <= rounding * scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pirls::{PirlsCoordinateFrame, PirlsWorkspace, runworking_model_pirls};
    use gam_linalg::matrix::DesignMatrix;
    use gam_problem::{
        GlmLikelihoodSpec, InverseLink, LikelihoodScaleMetadata, LikelihoodSpec, ResponseFamily,
        StandardLink,
    };

    /// A mode proposed by another engine is reported as the CPU loop reports its own: same score weights, working
    /// response, gradient scale, deviance and curvature label. Probit, complementary log-log and Gamma-log score
    /// with Fisher weights but curve with observed ones. A point that is not the mode is declined, and so is
    /// a Hessian that is not the model's.
    #[test]
    fn a_device_mode_is_certified_and_reported_as_the_cpu_loop_reports_its_own() {
        let n = 400;
        let x = Array2::from_shape_fn((n, 3), |(i, j)| {
            (i as f64 / n as f64 * std::f64::consts::PI * j as f64).cos()
        });
        let binary = Array1::from_shape_fn(n, |i| f64::from((i as f64 * 0.618).fract() < 0.4));
        let positive = Array1::from_shape_fn(n, |i| 0.2 + 3.0 * (i as f64 * 0.618).fract());
        let ones = Array1::<f64>::ones(n);
        let offset = Array1::<f64>::zeros(n);
        let start = Array1::<f64>::zeros(3);
        let unit = LikelihoodScaleMetadata::FixedDispersion { phi: 1.0 };
        for (response, link, scale, y) in [
            (
                ResponseFamily::Binomial,
                StandardLink::Logit,
                unit.clone(),
                &binary,
            ),
            (
                ResponseFamily::Binomial,
                StandardLink::Probit,
                unit.clone(),
                &binary,
            ),
            (
                ResponseFamily::Binomial,
                StandardLink::CLogLog,
                unit,
                &binary,
            ),
            (
                ResponseFamily::Gamma,
                StandardLink::Log,
                LikelihoodScaleMetadata::FixedGammaShape { shape: 2.0 },
                &positive,
            ),
        ] {
            let link = InverseLink::Standard(link);
            let likelihood = GlmLikelihoodSpec {
                spec: LikelihoodSpec::new(response, link.clone()),
                scale,
            };
            let model = || {
                GamWorkingModel::new(
                    Some(DesignMatrix::from(x.clone())),
                    DesignMatrix::from(x.clone()),
                    PirlsCoordinateFrame::TransformedQs,
                    offset.view(),
                    y.view(),
                    ones.view(),
                    PirlsPenalty::Dense {
                        s_transformed: Array2::eye(3),
                        e_transformed: Array2::eye(3),
                    },
                    PirlsWorkspace::new(n, 3),
                    likelihood.clone(),
                    link.clone(),
                    false,
                    None,
                    None,
                )
            };
            let options = WorkingModelPirlsOptions {
                max_iterations: 50,
                convergence_tolerance: 1e-9,
                max_step_halving: 30,
                firth_bias_reduction: false,
                coefficient_lower_bounds: None,
                linear_constraints: None,
                initial_lm_lambda: None,
            };
            let mut cpu = model();
            let expected =
                runworking_model_pirls(&mut cpu, Coefficients::new(start.clone()), &options, None)
                    .expect("a ridged fit converges");
            let curvature = expected.state.hessian_curvature;
            let mode = |beta: &Array1<f64>| DeviceMode {
                beta: beta.clone(),
                penalized_hessian: expected.state.hessian.to_dense(),
                iterations: expected.iterations,
                last_objective_change: 0.0,
                last_step_size: 1.0,
                last_step_halving: 0,
            };

            let mut device = model();
            let reported = certify_device_mode(
                &mut device,
                &options,
                curvature,
                mode(expected.beta.as_ref()),
            )
            .expect("the state is representable")
            .unwrap_or_else(|| panic!("{link:?}: the CPU loop's own mode was declined"));
            assert_eq!(reported.state.gradient, expected.state.gradient);
            assert_eq!(reported.state.deviance, expected.state.deviance);
            assert_eq!(reported.state.log_likelihood, expected.state.log_likelihood);
            assert_eq!(
                reported.state.gradient_natural_scale,
                expected.state.gradient_natural_scale
            );
            assert_eq!(
                std::mem::discriminant(&reported.exported_laplace_curvature),
                std::mem::discriminant(&expected.exported_laplace_curvature)
            );
            cpu.refresh_working_arrays_for_state(&expected.beta, &expected.state, "test")
                .expect("the CPU arrays rebuild at its own mode");
            let (device, cpu) = (device.into_final_state(), cpu.into_final_state());
            assert_eq!(device.scoreweights, cpu.scoreweights);
            assert_eq!(device.finalweights, cpu.finalweights);
            assert_eq!(device.finalz, cpu.finalz);
            assert_eq!(device.finalmu, cpu.finalmu);

            let mut elsewhere = model();
            let declined = certify_device_mode(&mut elsewhere, &options, curvature, mode(&start))
                .expect("a decline is not an error");
            assert!(
                declined.is_none(),
                "{link:?}: a point that is not stationary was accepted"
            );
            assert!(elsewhere.assembled_hessian.is_none());

            let mut miscounted = mode(expected.beta.as_ref());
            miscounted.penalized_hessian[[1, 1]] *= 1.0 + 1e-8;
            let declined = certify_device_mode(&mut model(), &options, curvature, miscounted)
                .expect("a decline is not an error");
            assert!(declined.is_none(), "{link:?}: a wrong Hessian was accepted");
        }
    }
}
