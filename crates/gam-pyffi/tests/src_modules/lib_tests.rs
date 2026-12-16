use super::*;
// Payload-construction names the lib no longer imports: the fit-dispatch and
// payload assembly moved to `gam::inference::model_payload_builders` (#2470),
// so only these tests still reach them.
use gam::inference::model::{FittedModelPayload, MODEL_PAYLOAD_VERSION};
use ndarray::array;

#[test]
fn pyffi_sources_use_canonical_gam_module_paths() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut source_paths = std::fs::read_dir(manifest.join("src"))
        .expect("read gam-pyffi src directory")
        .map(|entry| entry.expect("read gam-pyffi src entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "rs"))
        .collect::<Vec<_>>();
    source_paths.push(manifest.join("tests/src_modules/lib_tests.rs"));

    let stale_paths = [
        concat!("gam::", "gaussian_reml::"),
        concat!("gam::", "basis::"),
        concat!("gam::", "smooth::"),
        concat!("gam::", "predict::"),
        concat!("gam::", "estimate::"),
        concat!("gam::", "pirls::"),
        concat!("gam::", "probability::"),
        concat!("gam::", "hmc::"),
        concat!("gam::", "gamlss::"),
        concat!("gam::", "transformation_normal::"),
        concat!("gam::", "faer_ndarray::"),
        concat!("gam::", "generative::"),
        concat!("gam::", "sample::"),
        concat!("gam::", "construction::"),
        concat!("gam::", "FitConfig"),
        concat!("gam::", "FitRequest"),
        concat!("gam::", "FitResult"),
        concat!("gam::", "WorkflowError"),
        concat!("gam::", "fit_model"),
        concat!("gam::", "materialize"),
        concat!("gam::", "resolve_offset_column"),
        concat!("gam::", "spline_scan_fast_path"),
        concat!("gam::", "DispersionLocationScaleFitResult"),
        concat!("gam::", "SurvivalLocationScaleFitResult"),
        concat!("gam::", "SurvivalTransformationFitResult"),
        concat!("use gam::", "{"),
    ];

    let mut hits = Vec::new();
    for path in source_paths {
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
        for stale in stale_paths {
            if text.contains(stale) {
                hits.push(format!("{} contains {stale}", path.display()));
            }
        }
    }

    assert!(
        hits.is_empty(),
        "PyFFI sources must use canonical gam module paths:\n{}",
        hits.join("\n")
    );
}

#[test]
fn symmetric_curvature_solve_preserves_exact_negative_modes() {
    let matrix = array![[2.0, 0.0, 0.0], [0.0, -4.0, 0.0], [0.0, 0.0, -1.0e-15]];
    let rhs = array![8.0, -8.0, 1.0];
    let solved = gam::linalg::utils::certified_symmetric_solve(
        &matrix,
        gam::linalg::roundoff::SymmetricAssembly::Mirrored,
        &rhs,
        "indefinite symmetric curvature solve",
    )
    .expect("indefinite symmetric curvature solve")
    .into_solution();

    assert!((solved[0] - 4.0).abs() <= 1.0e-12);
    assert!((solved[1] - 2.0).abs() <= 1.0e-12);
    assert!((solved[2] + 1.0e15).abs() <= 0.25);
}

#[test]
fn load_model_rejects_payload_version_mismatch() {
    let model = FittedModel::from_payload(FittedModelPayload::new(
        "y ~ x".to_string(),
        FittedFamily::Standard {
            likelihood: LikelihoodSpec::new(
                ResponseFamily::Gaussian,
                InverseLink::Standard(StandardLink::Identity),
            ),
            link: Some(StandardLink::Identity),
            latent_cloglog_state: None,
            mixture_state: None,
            sas_state: None,
        },
        "gaussian".to_string(),
    ));
    let mismatched_bytes = serde_json::to_vec(&serde_json::json!({
        "kind": "gam",
        "version": MODEL_PAYLOAD_VERSION + 1,
        "model": model,
    }))
    .expect("mismatched model should serialize");

    let err = match load_model_impl(&mismatched_bytes) {
        Ok(_) => panic!("load_model_impl should reject mismatched payload versions"),
        Err(e) => e,
    };
    assert!(
        matches!(err, gam::inference::model::FittedModelError::SchemaMismatch { .. })
            && err.to_string().contains("refit"),
        "unexpected error: {err:?}"
    );
}

#[derive(Clone, Copy, Debug)]
enum RemlForwardScalar {
    Lambda,
    RemlScore,
    Coefficient(usize, usize),
    Fitted(usize, usize),
}

fn by_gate_fd_design() -> Array2<f64> {
    Array2::from_shape_fn((20, 5), |(row, col)| {
        let t = (row as f64 - 9.5) / 8.0;
        match col {
            0 => 1.0,
            1 => t,
            2 => t * t - 0.45,
            3 => (0.9 * t).sin() + 0.05 * t,
            4 => (1.2 * t).cos() - 0.15 * t * t,
            _ => unreachable!(),
        }
    })
}

fn by_gate_fd_response() -> Array2<f64> {
    // The truth must NOT lie (essentially) in span(X). The design here is
    // {1, t, t² - 0.45, sin(0.9t) + 0.05t, cos(1.2t) - 0.15t²}; a smooth
    // polynomial plus low-frequency cos would be fit nearly to machine
    // precision, driving σ² → 0 and ∂(score)/∂y ≈ ν w r / dp → ∞, at which
    // point central FD with Richardson extrapolation cannot resolve the
    // (analytic, exact) gradient at 1e-6 relative because the truncation
    // term scales with f⁽⁵⁾(y). The high-frequency sin term below lies
    // outside that span on t ∈ [-1.19, 1.31] and leaves a genuine residual
    // so the analytic-vs-FD comparison is meaningful at strict tolerance.
    Array2::from_shape_fn((20, 3), |(row, output)| {
        let t = (row as f64 - 9.5) / 8.0;
        let phase = output as f64 + 1.0;
        0.2 + 0.35 * phase * t
            + 0.18 * t * t
            + (0.4 + 0.1 * phase) * (0.8 * t + 0.25 * phase).cos()
            + 0.07 * (6.5 * t + 0.4 * phase).sin()
    })
}

fn by_gate_fd_values() -> Array1<f64> {
    Array1::from_shape_fn(20, |row| {
        let t = (row as f64 - 9.5) / 8.0;
        0.85 + 0.12 * (0.7 * t).sin() + 0.03 * t
    })
}

fn by_gate_fd_weights() -> Array1<f64> {
    Array1::from_shape_fn(20, |row| {
        let t = (row as f64 - 9.5) / 8.0;
        1.0 + 0.07 * (1.3 * t).cos() + 0.025 * t
    })
}

fn by_gate_fd_penalty() -> Array2<f64> {
    Array2::from_diag(&array![0.0, 0.4, 1.1, 1.9, 3.0])
}

fn by_gate_objective(
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    by: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    target: RemlForwardScalar,
    init_lambda: Option<f64>,
) -> f64 {
    let gated_x = apply_by_gate(x, by, 1).expect("by-gated design");
    let fit = gaussian_reml_multi_closed_form_with_cache(
        gated_x.view(),
        y,
        penalty,
        Some(weights),
        init_lambda,
        None,
    )
    .expect("by-gated finite-difference forward fit");
    match target {
        RemlForwardScalar::Lambda => fit.lambda,
        RemlForwardScalar::RemlScore => fit.reml_score,
        RemlForwardScalar::Coefficient(row, col) => fit.coefficients[[row, col]],
        RemlForwardScalar::Fitted(row, col) => fit.fitted[[row, col]],
    }
}

fn by_gate_backward(
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    by: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    target: RemlForwardScalar,
) -> (Array2<f64>, Array2<f64>, Array1<f64>, Array1<f64>) {
    let mut grad_coefficients = Array2::<f64>::zeros((x.ncols(), y.ncols()));
    let mut grad_fitted = Array2::<f64>::zeros(y.dim());
    let (grad_lambda, grad_score, coefficient_upstream, fitted_upstream) = match target {
        RemlForwardScalar::Lambda => (1.0, 0.0, None, None),
        RemlForwardScalar::RemlScore => (0.0, 1.0, None, None),
        RemlForwardScalar::Coefficient(row, col) => {
            grad_coefficients[[row, col]] = 1.0;
            (0.0, 0.0, Some(grad_coefficients.view()), None)
        }
        RemlForwardScalar::Fitted(row, col) => {
            grad_fitted[[row, col]] = 1.0;
            (0.0, 0.0, None, Some(grad_fitted.view()))
        }
    };
    let gated_x = apply_by_gate(x, by, 1).expect("by-gated design");
    let backward = gaussian_reml_multi_closed_form_backward(
        gated_x.view(),
        y,
        penalty,
        Some(weights),
        Some(0.85),
        grad_lambda,
        coefficient_upstream,
        fitted_upstream,
        grad_score,
        0.0,
    )
    .expect("by-gated analytic backward");
    let (grad_x, grad_by) =
        apply_by_gate_backward(x, by, 1, backward.grad_x.view()).expect("by-gate backward");
    (grad_x, backward.grad_y, grad_by, backward.grad_weights)
}

fn assert_fd_estimate_close(
    label: &str,
    analytic: f64,
    finite_difference: f64,
    finite_difference_error: f64,
) {
    let rel_tol = 1.0e-6_f64;
    let abs_tol = 1.0e-6_f64;
    // Loosen the tolerance by the caller's own FD-error estimate so the
    // assertion does not flag differences that the FD discretization
    // itself cannot resolve. The base abs/rel envelope handles
    // analytic-side rounding; `finite_difference_error` covers
    // truncation error from the FD stencil.
    let tol = abs_tol
        .max(rel_tol * analytic.abs().max(finite_difference.abs()))
        .max(finite_difference_error.abs());
    let diff = (analytic - finite_difference).abs();
    assert!(
        diff <= tol,
        "{label}: analytic={analytic:.12e}, finite_difference={finite_difference:.12e}, diff={diff:.3e}, tol={tol:.3e}"
    );
}

fn adaptive_finite_difference<F>(center: f64, step: f64, mut objective: F) -> (f64, f64)
where
    F: FnMut(f64) -> f64,
{
    let multipliers = [100.0_f64, 50.0, 25.0, 12.5, 6.25];
    let scale = step * center.abs().max(1.0);
    let mut best = f64::NAN;
    let mut best_delta = f64::INFINITY;
    let mut previous: Option<f64> = None;
    for multiplier in multipliers {
        let h = multiplier * scale;
        let coarse = (objective(center + h) - objective(center - h)) / (2.0 * h);
        let half_h = 0.5 * h;
        let fine = (objective(center + half_h) - objective(center - half_h)) / (2.0 * half_h);
        let estimate = fine + (fine - coarse) / 3.0;
        if let Some(prev) = previous {
            let delta = (estimate - prev).abs();
            if delta < best_delta {
                best_delta = delta;
                best = estimate;
            }
        } else {
            best = estimate;
        }
        previous = Some(estimate);
    }
    (best, best_delta)
}

fn blocks_reml_sign_inputs() -> (Vec<Array2<f64>>, Vec<Array2<f64>>, Array1<f64>, Array1<f64>) {
    let n = 18;
    let x1 = Array2::from_shape_fn((n, 3), |(row, col)| {
        let t = (row as f64 + 0.5) / n as f64;
        match col {
            0 => 1.0,
            1 => t - 0.45,
            2 => (4.3 * t).sin() + 0.2 * t,
            _ => unreachable!(),
        }
    });
    let x2 = Array2::from_shape_fn((n, 2), |(row, col)| {
        let t = (row as f64 + 0.5) / n as f64;
        match col {
            0 => (2.1 * t).cos() - 0.1,
            1 => (7.7 * t + 0.3).sin(),
            _ => unreachable!(),
        }
    });
    let s1 = array![[0.7, 0.08, 0.02], [0.08, 1.3, -0.04], [0.02, -0.04, 2.1],];
    let s2 = array![[0.9, -0.06], [-0.06, 1.8]];
    let y = Array1::from_shape_fn(n, |row| {
        let t = (row as f64 + 0.5) / n as f64;
        0.25 + 0.35 * t + 0.18 * (5.0 * t).sin() + 0.09 * (11.0 * t + 0.2).cos()
    });
    let weights = Array1::from_shape_fn(n, |row| {
        let t = (row as f64 + 0.5) / n as f64;
        0.9 + 0.16 * (1.7 * t).cos()
    });
    (vec![x1, x2], vec![s1, s2], y, weights)
}

/// The forward `gaussian_reml_fit_blocks_backward_analytic` pairs with, the one
/// the Python `gaussian_reml_fit_blocks_forward` calls: exact block REML.
/// Returns `(log_lambdas, reml_score)`. The backward's score channel is the
/// envelope-theorem derivative, exact only where `∂V/∂ρ = 0`, so the profile it
/// is compared against must be this certified optimum and not a route that
/// stops at the criterion's statistical resolution.
fn gaussian_reml_fit_blocks_forward_native(
    designs: &[Array2<f64>],
    penalties: &[Array2<f64>],
    y: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    init_rhos: &[f64],
) -> Result<(Array1<f64>, f64), EstimationError> {
    let fit = gam::solver::gaussian_reml::gaussian_reml_fit_blocks_exact(
        designs,
        penalties,
        y,
        Some(weights),
        Some(init_rhos),
    )?;
    Ok((fit.log_lambdas, fit.reml_score))
}

fn blocks_profile_reml_score(
    designs: &[Array2<f64>],
    penalties: &[Array2<f64>],
    y: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    init_rhos: &[f64],
) -> f64 {
    let (_, reml_score) =
        gaussian_reml_fit_blocks_forward_native(designs, penalties, y, weights, init_rhos)
            .expect("multi-block Gaussian REML profile score");
    reml_score
}

#[test]
fn blocks_negative_reml_score_backward_sign_matches_profile_perturbations() {
    let (designs, penalties, y, weights) = blocks_reml_sign_inputs();
    let init_rhos = vec![0.2, -0.4];
    let (log_lambdas, _) = gaussian_reml_fit_blocks_forward_native(
        &designs,
        &penalties,
        y.view(),
        weights.view(),
        init_rhos.as_slice(),
    )
    .expect("base multi-block Gaussian REML fit");
    let rhos = log_lambdas.to_vec();
    let backward = gam::solver::gaussian_reml::gaussian_reml_fit_blocks_backward_analytic(
        &designs,
        &penalties,
        y.view(),
        weights.view(),
        rhos.as_slice(),
        None,
        None,
        None,
        None,
        1.0,
        None,
    )
    .expect("negative REML score analytic VJP");
    let eps = 1.0e-5;

    for row in [2_usize, 11] {
        let (fd, fd_error) = adaptive_finite_difference(y[row], eps, |candidate| {
            let mut yp = y.clone();
            yp[row] = candidate;
            blocks_profile_reml_score(
                &designs,
                &penalties,
                yp.view(),
                weights.view(),
                rhos.as_slice(),
            )
        });
        assert_fd_estimate_close(
            &format!("negative REML y[{row}] sign"),
            backward.grad_y[[row, 0]],
            fd,
            fd_error,
        );
    }

    for (block, row, col) in [(0_usize, 5_usize, 2_usize), (1, 12, 1)] {
        let center = designs[block][[row, col]];
        let (fd, fd_error) = adaptive_finite_difference(center, eps, |candidate| {
            let mut xp = designs.clone();
            xp[block][[row, col]] = candidate;
            blocks_profile_reml_score(&xp, &penalties, y.view(), weights.view(), rhos.as_slice())
        });
        assert_fd_estimate_close(
            &format!("negative REML X{block}[{row},{col}] sign"),
            backward.grad_designs[block][[row, col]],
            fd,
            fd_error,
        );
    }

    for (block, row, col) in [(0_usize, 1_usize, 1_usize), (1, 0, 1)] {
        let center = penalties[block][[row, col]];
        let (fd, fd_error) = adaptive_finite_difference(center, eps, |candidate| {
            let mut sp = penalties.clone();
            sp[block][[row, col]] = candidate;
            sp[block][[col, row]] = candidate;
            blocks_profile_reml_score(&designs, &sp, y.view(), weights.view(), rhos.as_slice())
        });
        let analytic = if row == col {
            backward.grad_penalties[block][[row, col]]
        } else {
            backward.grad_penalties[block][[row, col]] + backward.grad_penalties[block][[col, row]]
        };
        assert_fd_estimate_close(
            &format!("negative REML S{block}[{row},{col}] sign"),
            analytic,
            fd,
            fd_error,
        );
    }

    for row in [3_usize, 14] {
        let (fd, fd_error) = adaptive_finite_difference(weights[row], eps, |candidate| {
            let mut wp = weights.clone();
            wp[row] = candidate;
            blocks_profile_reml_score(&designs, &penalties, y.view(), wp.view(), rhos.as_slice())
        });
        assert_fd_estimate_close(
            &format!("negative REML weight[{row}] sign"),
            backward.grad_weights[row],
            fd,
            fd_error,
        );
    }
}

#[test]
fn by_gate_backward_matches_forward_finite_difference_for_all_x_y_gate_and_weight_entries() {
    let x = by_gate_fd_design();
    let y = by_gate_fd_response();
    let by = by_gate_fd_values();
    let weights = by_gate_fd_weights();
    let penalty = by_gate_fd_penalty();
    let targets = [
        RemlForwardScalar::Lambda,
        RemlForwardScalar::RemlScore,
        RemlForwardScalar::Coefficient(4, 2),
        RemlForwardScalar::Fitted(11, 1),
    ];
    let eps = 1.0e-5;
    let gated_x = apply_by_gate(x.view(), by.view(), 1).expect("by-gated design");
    let base_fit = gaussian_reml_multi_closed_form_with_cache(
        gated_x.view(),
        y.view(),
        penalty.view(),
        Some(weights.view()),
        Some(0.85),
        None,
    )
    .expect("base by-gated finite-difference fit");
    let fd_init_lambda = Some(base_fit.lambda);

    for target in targets {
        let fd_scale = 1.0_f64;
        let (grad_x, grad_y, grad_by, grad_weights) = by_gate_backward(
            x.view(),
            y.view(),
            by.view(),
            weights.view(),
            penalty.view(),
            target,
        );

        for row in 0..x.nrows() {
            for col in 0..x.ncols() {
                let (fd, fd_error) = adaptive_finite_difference(x[[row, col]], eps, |candidate| {
                    let mut perturbed = x.clone();
                    perturbed[[row, col]] = candidate;
                    by_gate_objective(
                        perturbed.view(),
                        y.view(),
                        by.view(),
                        weights.view(),
                        penalty.view(),
                        target,
                        fd_init_lambda,
                    )
                });
                assert_fd_estimate_close(
                    &format!("target={target:?} x[{row},{col}]"),
                    grad_x[[row, col]],
                    fd_scale * fd,
                    fd_scale.abs() * fd_error,
                );
            }
        }

        for row in 0..y.nrows() {
            for col in 0..y.ncols() {
                let (fd, fd_error) = adaptive_finite_difference(y[[row, col]], eps, |candidate| {
                    let mut perturbed = y.clone();
                    perturbed[[row, col]] = candidate;
                    by_gate_objective(
                        x.view(),
                        perturbed.view(),
                        by.view(),
                        weights.view(),
                        penalty.view(),
                        target,
                        fd_init_lambda,
                    )
                });
                assert_fd_estimate_close(
                    &format!("target={target:?} y[{row},{col}]"),
                    grad_y[[row, col]],
                    fd_scale * fd,
                    fd_scale.abs() * fd_error,
                );
            }
        }

        for row in 0..by.len() {
            let (fd, fd_error) = adaptive_finite_difference(by[row], eps, |candidate| {
                let mut perturbed = by.clone();
                perturbed[row] = candidate;
                by_gate_objective(
                    x.view(),
                    y.view(),
                    perturbed.view(),
                    weights.view(),
                    penalty.view(),
                    target,
                    fd_init_lambda,
                )
            });
            assert_fd_estimate_close(
                &format!("target={target:?} by[{row}]"),
                grad_by[row],
                fd_scale * fd,
                fd_scale.abs() * fd_error,
            );
        }

        for row in 0..weights.len() {
            let (fd, fd_error) = adaptive_finite_difference(weights[row], eps, |candidate| {
                let mut perturbed = weights.clone();
                perturbed[row] = candidate;
                by_gate_objective(
                    x.view(),
                    y.view(),
                    by.view(),
                    perturbed.view(),
                    penalty.view(),
                    target,
                    fd_init_lambda,
                )
            });
            assert_fd_estimate_close(
                &format!("target={target:?} weights[{row}]"),
                grad_weights[row],
                fd_scale * fd,
                fd_scale.abs() * fd_error,
            );
        }
    }
}

#[test]
fn batched_state_round_trip_matches_refit() {
    // Document the Task 3 state round-trip contract on the BATCHED
    // pyffi entry: backward called with `forward_state` set to the dict
    // returned by the matching forward must produce gradients that are
    // bit-exact identical to backward called without `forward_state`
    // (which refits internally). Guards against drift between
    // `_from_fit` and `_backward` for the batched path under any future
    // change to either branch.
    use ndarray::{array, s};

    let x = array![
        [1.0, -1.0],
        [1.0, -0.5],
        [1.0, 0.0],
        [1.0, 0.5],
        [1.0, 1.0],
        [1.0, -0.8],
        [1.0, -0.2],
        [1.0, 0.3],
        [1.0, 0.7],
        [1.0, 1.2],
    ];
    let y = array![
        [0.4, -0.2],
        [0.6, 0.1],
        [0.9, 0.3],
        [1.3, 0.4],
        [1.8, 0.6],
        [0.5, -0.1],
        [0.7, 0.2],
        [1.0, 0.3],
        [1.4, 0.5],
        [1.9, 0.7]
    ];
    let weights = array![1.0, 0.95, 1.05, 1.0, 0.98, 1.02, 0.99, 1.0, 1.01, 0.97];
    let row_offsets = array![0usize, 5, 10];
    let penalty = array![[0.0, 0.0], [0.0, 1.0]];
    let init_lambda = Some(0.85_f64);

    let forward = gaussian_reml_fit_batched_impl(
        x.view(),
        y.view(),
        row_offsets.view(),
        penalty.view(),
        Some(weights.view()),
        init_lambda,
    )
    .expect("batched forward");
    let prebuilt_fits = (0..(row_offsets.len() - 1))
        .map(|b| {
            let start = row_offsets[b];
            let end = row_offsets[b + 1];
            let cache = gam::solver::gaussian_reml::GaussianRemlEigenCache {
                penalty_eigenvalues: forward
                    .cache_penalty_eigenvalues
                    .slice(s![b, ..])
                    .to_owned(),
                eigenvectors: forward.cache_eigenvectors.slice(s![b, .., ..]).to_owned(),
                coefficient_basis: forward
                    .cache_coefficient_basis
                    .slice(s![b, .., ..])
                    .to_owned(),
                data_null_basis: forward
                    .cache_data_null_basis
                    .slice(s![b, .., 0..0])
                    .to_owned(),
                xtwx_fingerprint: forward.cache_xtwx_fingerprints[b],
                penalty_fingerprint: forward.cache_penalty_fingerprints[b],
                logdet_xtwx: forward.cache_logdet_xtwx[b],
                logdet_penalty_positive: forward.cache_logdet_penalty_positive[b],
                penalty_rank: forward.cache_penalty_ranks[b] as usize,
                nullity: forward.cache_nullities[b] as usize,
            };
            Some(gam::solver::gaussian_reml::GaussianRemlMultiResult {
                rho_domain: cache.resolvability_rho_domain(),
                lambda: forward.lambdas[b],
                rho: forward.rhos[b],
                coefficients: forward.coefficients.slice(s![b, .., ..]).to_owned(),
                fitted: forward.fitted.slice(s![start..end, ..]).to_owned(),
                reml_score: forward.reml_scores[b],
                reml_score_roundoff: Some(forward.reml_score_roundoffs[b])
                    .filter(|value| !value.is_nan()),
                reml_hess_rho_roundoff: Some(forward.reml_hess_rho_roundoffs[b])
                    .filter(|value| !value.is_nan()),
                reml_grad_lambda: forward.reml_grad_lambdas[b],
                reml_hess_lambda: forward.reml_hess_lambdas[b],
                reml_grad_rho: forward.reml_grad_rhos[b],
                reml_hess_rho: forward.reml_hess_rhos[b],
                edf: forward.edf[b],
                sigma2: forward.sigma2.slice(s![b, ..]).to_owned(),
                cache,
            })
        })
        .collect::<Vec<_>>();

    let grad_lambda = array![0.2, -0.1];
    let grad_reml_score = array![-0.05, 0.08];

    let refit = gaussian_reml_fit_batched_backward_impl(
        x.view(),
        y.view(),
        row_offsets.view(),
        penalty.view(),
        Some(weights.view()),
        init_lambda,
        Some(grad_lambda.view()),
        None,
        None,
        Some(grad_reml_score.view()),
        None,
        None,
    )
    .expect("refit backward");
    let from_fits = gaussian_reml_fit_batched_backward_impl(
        x.view(),
        y.view(),
        row_offsets.view(),
        penalty.view(),
        Some(weights.view()),
        init_lambda,
        Some(grad_lambda.view()),
        None,
        None,
        Some(grad_reml_score.view()),
        None,
        Some(&prebuilt_fits),
    )
    .expect("from_fits backward");

    for (a, b) in refit.grad_x.iter().zip(from_fits.grad_x.iter()) {
        assert!((a - b).abs() <= 1.0e-12);
    }
    for (a, b) in refit.grad_y.iter().zip(from_fits.grad_y.iter()) {
        assert!((a - b).abs() <= 1.0e-12);
    }
    for (a, b) in refit.grad_weights.iter().zip(from_fits.grad_weights.iter()) {
        assert!((a - b).abs() <= 1.0e-12);
    }
}

#[test]
fn gaussian_log_loss_value_matches_closed_form() {
    // log-loss = mean of 0.5·log(2π σ²) + 0.5·((y-μ)/σ)²
    // With y = μ everywhere, the squared-residual term vanishes and the
    // loss is exactly 0.5·log(2π σ²).
    let y = vec![1.0, 2.0, 3.0, 4.0];
    let mu = vec![1.0, 2.0, 3.0, 4.0];
    let sigma_scalar = vec![1.5];
    let got = gaussian_log_loss_value(&y, &mu, &sigma_scalar).expect("log-loss");
    let expected = 0.5 * (std::f64::consts::TAU * 1.5 * 1.5).ln();
    assert!(
        (got - expected).abs() < 1.0e-12,
        "log-loss with y=μ should equal 0.5·log(2π σ²) = {expected}, got {got}"
    );

    // Per-row σ matches the scalar broadcast when all entries agree.
    let sigma_vec = vec![1.5; y.len()];
    let got_vec = gaussian_log_loss_value(&y, &mu, &sigma_vec).expect("vec sigma");
    assert!((got_vec - got).abs() < 1.0e-12);
}

#[test]
fn gaussian_log_loss_value_rejects_invalid_sigma_length() {
    let y = vec![0.0, 1.0, 2.0];
    let mu = vec![0.0, 1.0, 2.0];
    let bad_sigma = vec![1.0, 2.0]; // length 2 with n=3
    assert!(gaussian_log_loss_value(&y, &mu, &bad_sigma).is_err());
}

/// Regression for #2033: a model fitted with prior weights must retain its
/// weight column through the prediction/replicate projection. The #2025 fix
/// made `generative_replicates_impl` resolve per-row weights, but the column was
/// projected away by `project_frame_to_model_columns` (its consumable set kept
/// only offset + response, not the weight), so `Model.sample_replicates` raised
/// "weights column 'w' not found in data" for EVERY weighted model — even when
/// the caller's frame carried the column. The consumable set must include the
/// model's weight column, and projection must keep it while still dropping
/// unrelated bookkeeping columns.
#[test]
fn weighted_model_projection_retains_weight_column_2033() {
    let mut payload = FittedModelPayload::new(
        "y ~ x".to_string(),
        FittedFamily::Standard {
            likelihood: LikelihoodSpec::new(
                ResponseFamily::Gaussian,
                InverseLink::Standard(StandardLink::Identity),
            ),
            link: Some(StandardLink::Identity),
            latent_cloglog_state: None,
            mixture_state: None,
            sas_state: None,
        },
        "gaussian".to_string(),
    );
    payload.weight_column = Some("w".to_string());
    let model = FittedModel::from_payload(payload);

    // The consumable-column contract must include the weight column so it
    // survives projection when the model was fitted with weights.
    let consumable = prediction_consumable_columns(&model)
        .expect("consumable columns should resolve for a well-formed model");
    assert!(
        consumable.contains("w"),
        "weight column 'w' must be in the consumable set, got {consumable:?}"
    );

    // Projecting a frame that carries the weight column (plus an unrelated `id`
    // column) must keep `w` and drop only `id`.
    let headers = vec![
        "y".to_string(),
        "x".to_string(),
        "w".to_string(),
        "id".to_string(),
    ];
    let rows = vec![
        vec![
            "1.0".to_string(),
            "0.5".to_string(),
            "2.0".to_string(),
            "a".to_string(),
        ],
        vec![
            "2.0".to_string(),
            "1.5".to_string(),
            "3.0".to_string(),
            "b".to_string(),
        ],
    ];
    let (kept_headers, kept_rows) =
        project_frame_to_model_columns(&model, &headers, &rows).expect("projection should succeed");
    assert!(
        kept_headers.contains(&"w".to_string()),
        "projection must retain the weight column, kept {kept_headers:?}"
    );
    assert!(
        !kept_headers.contains(&"id".to_string()),
        "projection must drop the unrelated id column, kept {kept_headers:?}"
    );
    for row in &kept_rows {
        assert_eq!(
            row.len(),
            kept_headers.len(),
            "each projected row width must match the retained header count"
        );
    }
}
