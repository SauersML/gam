fn set_aux_strength_items<'py>(
    py: Python<'py>,
    out: &Bound<'py, PyDict>,
    state: Option<LatentAuxStrengthState>,
) -> PyResult<()> {
    if let Some(state) = state {
        out.set_item("aux_strength", state.mu)?;
        out.set_item("aux_log_strength", state.log_mu)?;
        out.set_item("log_mu", state.log_mu)?;
        out.set_item(
            "aux_strength_mode",
            if state.auto { "auto" } else { "fixed" },
        )?;
    } else {
        out.set_item("aux_strength", py.None())?;
        out.set_item("aux_log_strength", py.None())?;
        out.set_item("log_mu", py.None())?;
        out.set_item("aux_strength_mode", py.None())?;
    }
    Ok(())
}

#[cfg(test)]
mod dim_selection_precision_domain_tests {
    use super::ValidatedDimSelectionPrecisions;
    use ndarray::array;

    #[test]
    fn validates_the_complete_vector_in_axis_order_on_the_shared_domain() {
        let logs = array![0.0, 701.0, f64::NAN];
        let error = ValidatedDimSelectionPrecisions::new(logs.view(), 3).unwrap_err();
        assert!(error.contains("dim_selection_log_precision[1]"));
        assert!(error.contains("[-700, 700]"));
    }

    #[test]
    fn caches_exact_endpoint_precisions_and_scales_large_coordinate_energy() {
        let logs = array![-700.0, 700.0];
        let precisions = ValidatedDimSelectionPrecisions::new(logs.view(), 2).unwrap();
        for axis in 0..2 {
            assert_eq!(
                precisions.physical()[axis].to_bits(),
                gam::checked_exp_log_strength(logs[axis]).unwrap().to_bits()
            );
        }

        // Squaring 1e200 first overflows, while alpha=exp(-700) makes the final
        // normalized prior energy representable. The scaled norm preserves it.
        let tiny = ValidatedDimSelectionPrecisions::new(array![-700.0].view(), 1).unwrap();
        let coordinates = array![[1.0e200], [-1.0e200]];
        let energy = tiny.axis_energy(coordinates.view(), 0).unwrap();
        let scaled_coordinate = (0.5 * tiny.physical()[0]).sqrt() * 1.0e200;
        let expected = 2.0 * scaled_coordinate * scaled_coordinate;
        assert!(
            (energy - expected).abs() <= 1e-12 * expected,
            "scaled large-coordinate energy: expected {expected}, got {energy}"
        );
    }
}

fn dense_fisher_gaussian_fit_to_pydict<'py>(
    py: Python<'py>,
    design: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    fisher_w: ArrayView3<'_, f64>,
    init_lambda: Option<f64>,
    latent_prior_score: f64,
    aux_strength_state: Option<LatentAuxStrengthState>,
) -> PyResult<Py<PyDict>> {
    let n_obs = design.nrows();
    let k = design.ncols();
    let n_outputs = y.ncols();
    validate_dense_fisher_w(n_obs, n_outputs, fisher_w).map_err(py_value_error)?;
    if y.nrows() != n_obs {
        return Err(py_value_error(format!(
            "dense Fisher Gaussian row mismatch: X has {n_obs}, y has {}",
            y.nrows()
        )));
    }
    let row_weights = latent_row_weights(n_obs, weights).map_err(py_value_error)?;
    let lambda = init_lambda.unwrap_or(1.0);
    if !(lambda.is_finite() && lambda > 0.0) {
        return Err(py_value_error(format!(
            "init_lambda must be finite and positive for dense Fisher fit; got {lambda}"
        )));
    }
    // Closed-form fixed-λ multi-output Gaussian fit under the dense Fisher-Rao
    // metric lives in core; this shim validates inputs and packs the PyDict.
    let fit = gam::solver::gaussian_reml::dense_fisher_gaussian_fit(
        design,
        y,
        penalty,
        row_weights.view(),
        fisher_w,
        lambda,
        latent_prior_score,
    )
    .map_err(|err| py_value_error(err.to_string()))?;
    let coefficients = fit.coefficients;
    let fitted = fit.fitted;
    let sigma2 = fit.sigma2;
    let objective = fit.objective;
    let out = PyDict::new(py);
    out.set_item("status", "ok")?;
    out.set_item("lambda", lambda)?;
    out.set_item("rho", lambda.ln())?;
    out.set_item("reml_score", objective)?;
    out.set_item("reml_grad_lambda", f64::NAN)?;
    out.set_item("reml_hess_lambda", f64::NAN)?;
    out.set_item("reml_grad_rho", f64::NAN)?;
    out.set_item("reml_hess_rho", f64::NAN)?;
    out.set_item("reml_score_roundoff", None::<f64>)?;
    out.set_item("reml_hess_rho_roundoff", None::<f64>)?;
    out.set_item("edf", (k * n_outputs) as f64)?;
    out.set_item("coefficients", coefficients.into_pyarray(py))?;
    out.set_item("fitted", fitted.into_pyarray(py))?;
    out.set_item("sigma2", sigma2.into_pyarray(py))?;
    out.set_item(
        "cache_penalty_eigenvalues",
        Array1::<f64>::zeros(0).into_pyarray(py),
    )?;
    out.set_item(
        "cache_eigenvectors",
        Array2::<f64>::zeros((0, 0)).into_pyarray(py),
    )?;
    out.set_item(
        "cache_coefficient_basis",
        Array2::<f64>::zeros((0, 0)).into_pyarray(py),
    )?;
    out.set_item(
        "cache_data_null_basis",
        Array2::<f64>::zeros((0, 0)).into_pyarray(py),
    )?;
    out.set_item("cache_xtwx_fingerprint", 0_u64)?;
    out.set_item("cache_penalty_fingerprint", 0_u64)?;
    out.set_item("cache_logdet_xtwx", f64::NAN)?;
    out.set_item("cache_logdet_penalty_positive", f64::NAN)?;
    out.set_item("cache_penalty_rank", 0_usize)?;
    out.set_item("cache_nullity", 0_usize)?;
    set_aux_strength_items(py, &out, aux_strength_state)?;
    Ok(out.unbind())
}

/// Numerically stable logistic CDF used by `numerics_sigmoid_stable` (a
/// scalar Python helper exposed to the gamfit numerics module). The
/// multi-output penalised fitter no longer needs this helper directly —
/// it routes through `gam::families::binomial_multi` whose internal
/// `sigmoid_stable` lives in the Rust core.
fn sigmoid_stable(eta: f64) -> f64 {
    if eta >= 0.0 {
        let e = (-eta).exp();
        1.0 / (1.0 + e)
    } else {
        let e = eta.exp();
        e / (1.0 + e)
    }
}

/// FFI shim wrapping the canonical multi-output penalized fitters at fixed λ.
///
/// Dispatches to either
/// [`gam::families::multinomial::fit_penalized_multinomial`] (softmax
/// reference-coded multinomial-logit, `K − 1` active classes coupled by the
/// dense per-row Fisher block `μ_a δ_{ab} − μ_a μ_b`) or
/// [`gam::families::binomial_multi::fit_penalized_binomial_multi`] (`K`
/// independent binomial-logit columns with row-diagonal Fisher
/// `μ_a (1 − μ_a)`). REML / LAML λ selection is not performed on this
/// latent-coordinate path; `init_lambda` is taken as the fixed smoothing
/// parameter and the `reml_grad_*` / `reml_hess_*` diagnostic fields stay
/// NaN, matching the prior `dense_fisher_glm_fit_to_pydict` dict-shape
/// contract that downstream Python callers consume.
fn latent_multi_output_fit_to_pydict<'py>(
    py: Python<'py>,
    design: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    fisher_w: Option<ArrayView3<'_, f64>>,
    init_lambda: Option<f64>,
    family_name: &str,
    latent_prior_score: f64,
    aux_strength_state: Option<LatentAuxStrengthState>,
) -> PyResult<Py<PyDict>> {
    let n_obs = design.nrows();
    let p = design.ncols();
    let n_outputs = y.ncols();
    if y.nrows() != n_obs || n_outputs == 0 {
        return Err(py_value_error(format!(
            "multi-output GLM latent response shape mismatch: X has {n_obs} rows, y is {}x{}",
            y.nrows(),
            y.ncols()
        )));
    }
    // Both supported families (binomial-logit and softmax multinomial-logit)
    // consume probability-valued targets: the per-entry binomial term
    // y log μ + (1 − y) log(1 − μ) and the softmax cross-entropy − Σ y_a log μ_a
    // are bounded log-likelihoods only when every observed entry lies in [0, 1].
    // A finite-but-out-of-range entry (e.g. y = 2) makes the objective unbounded
    // in η, so reject it before calling the solver.
    for ((n, a), &v) in y.indexed_iter() {
        if !(v.is_finite() && (0.0..=1.0).contains(&v)) {
            return Err(py_value_error(format!(
                "multi-output GLM latent response must be a probability in [0,1]; \
                 got y[{n},{a}] = {v}"
            )));
        }
    }
    let row_weights = latent_row_weights(n_obs, weights).map_err(py_value_error)?;
    let lambda = init_lambda.unwrap_or(1.0);
    if !(lambda.is_finite() && lambda > 0.0) {
        return Err(py_value_error(format!(
            "init_lambda must be finite and positive for multi-output GLM latent fit; got {lambda}"
        )));
    }
    let normalized = family_name.to_ascii_lowercase().replace('_', "-");
    let multinomial = gam::families::fit_orchestration::is_multinomial_family_name(&normalized);
    let binomial_multi = matches!(
        normalized.as_str(),
        "binomial" | "binomial-logit" | "logistic"
    );
    if multinomial && n_outputs < 2 {
        return Err(py_value_error(
            "multinomial-logit requires at least two response columns".to_string(),
        ));
    }
    if !(multinomial || binomial_multi) {
        return Err(py_value_error(format!(
            "multi-output GLM latent supports binomial-logit and multinomial-logit; got {family_name:?}"
        )));
    }

    // Per-class smoothing pulled from `init_lambda`: the latent path is a
    // fixed-λ inner solve, so every class shares the same λ. REML selection
    // per class is a separate slice (issue #349 follow-up).
    let active_outputs = if multinomial {
        n_outputs - 1
    } else {
        n_outputs
    };
    // #2344: the multinomial fixed-λ contract is K per-CLASS lambdas
    // (reference class included; the equivariant metric collapses to the
    // shared Centered penalty at uniform λ, so a uniform vector preserves the
    // intended "one shared λ" semantics reference-freely). Binomial-multi
    // keeps one λ per independent output column. Both are `n_outputs` long —
    // the wire K — with different meanings per family.
    let lambdas_vec = Array1::<f64>::from_elem(n_outputs, lambda);

    let max_iter = 50usize;
    let tol = 1.0e-7_f64;

    // Per-row Fisher-block override (issue #349). The wire-level array is
    // `(N, K, K)`; validate finiteness + non-negative diagonal here, then adapt
    // to each branch's curvature gauge:
    //   - multinomial: the fitter consumes the active `(N, K-1, K-1)` leading
    //     sub-block (the reference class K-1 is dropped) through its symmetric
    //     part, the only part the block's quadratic form reads.
    //   - binomial-multi: the K columns are fit independently, so off-diagonal
    //     cross terms cannot be represented — require them to be zero — and the
    //     full `(N, K, K)` array is forwarded for its diagonal.
    let multinomial_fisher_active: Option<Array3<f64>> = match fisher_w.as_ref() {
        Some(fw) => {
            validate_dense_fisher_w(n_obs, n_outputs, *fw).map_err(py_value_error)?;
            if multinomial {
                let mut active = Array3::<f64>::zeros((n_obs, active_outputs, active_outputs));
                for n in 0..n_obs {
                    for a in 0..active_outputs {
                        for b in 0..active_outputs {
                            active[[n, a, b]] = fw[[n, a, b]];
                        }
                    }
                }
                Some(active)
            } else {
                for n in 0..n_obs {
                    for a in 0..n_outputs {
                        for b in 0..n_outputs {
                            if a != b && fw[[n, a, b]] != 0.0 {
                                return Err(py_value_error(format!(
                                    "fisher_w block[{n}] off-diagonal [{a},{b}] must be zero for \
                                     the binomial-multi path (each response column is fit \
                                     independently); got {}",
                                    fw[[n, a, b]]
                                )));
                            }
                        }
                    }
                }
                None
            }
        }
        None => None,
    };

    // Coefficients matrix `(P, K)` with reference-class column zeroed for
    // the multinomial branch (so the wire-level shape matches the prior
    // `dense_fisher_glm_fit_to_pydict` contract).
    let mut coefficients = Array2::<f64>::zeros((p, n_outputs));
    let fitted: Array2<f64>;
    let iterations: usize;
    let penalized_neg_log_likelihood: f64;

    if multinomial {
        let outputs = gam::families::multinomial::fit_penalized_multinomial(
            gam::families::multinomial::MultinomialFitInputs {
                design,
                y_one_hot: y,
                penalty,
                lambdas: lambdas_vec.view(),
                row_weights: Some(row_weights.view()),
                fisher_w_override: multinomial_fisher_active.as_ref().map(|a| a.view()),
                max_iter,
                tol,
                resume_from: None,
            },
        )
        .map_err(|err| py_value_error(err.to_string()))?;
        // Pack the (P, K-1) active coefficients into the (P, K) wire shape;
        // reference class column K-1 stays zero by construction.
        for a in 0..active_outputs {
            for col in 0..p {
                coefficients[[col, a]] = outputs.coefficients_active[[col, a]];
            }
        }
        fitted = outputs.fitted_probabilities;
        iterations = outputs.iterations;
        penalized_neg_log_likelihood = outputs.penalized_neg_log_likelihood;
    } else {
        let outputs = gam::families::binomial_multi::fit_penalized_binomial_multi(
            gam::families::binomial_multi::BinomialMultiFitInputs {
                design,
                y,
                link: gam::InverseLink::Standard(gam::StandardLink::Logit),
                offset: None,
                penalty,
                lambdas: lambdas_vec.view(),
                measure: gam::SeparableCellMeasure::row_weighted(row_weights.view()),
                fisher_w_override: fisher_w,
                max_iter,
                tol,
            },
        )
        .map_err(|err| py_value_error(err.to_string()))?;
        coefficients = outputs.coefficients;
        fitted = outputs.fitted_probabilities;
        iterations = outputs.iterations;
        penalized_neg_log_likelihood = outputs.penalized_neg_log_likelihood;
    }

    // `reml_score` on this fixed-λ path is the penalized negative
    // log-likelihood plus the latent prior / analytic penalty contribution
    // pre-summed in `latent_prior_score`. The full REML log-marginal would
    // additionally include the log|H| / log|S| Laplace terms; those are
    // not computed here (consistent with the prior contract, which left
    // every `reml_grad_*` / `reml_hess_*` field NaN).
    let reml_score = penalized_neg_log_likelihood + latent_prior_score;

    let out = PyDict::new(py);
    // Both core adapters are convergence-only result boundaries: a stalled
    // vector solve is a typed error above and can never reach this dictionary.
    out.set_item("status", "ok")?;
    out.set_item("lambda", lambda)?;
    out.set_item("rho", lambda.ln())?;
    out.set_item("reml_score", reml_score)?;
    out.set_item("reml_grad_lambda", f64::NAN)?;
    out.set_item("reml_hess_lambda", f64::NAN)?;
    out.set_item("reml_grad_rho", f64::NAN)?;
    out.set_item("reml_hess_rho", f64::NAN)?;
    out.set_item("reml_score_roundoff", None::<f64>)?;
    out.set_item("reml_hess_rho_roundoff", None::<f64>)?;
    out.set_item("edf", (p * active_outputs) as f64)?;
    out.set_item("coefficients", coefficients.into_pyarray(py))?;
    out.set_item("fitted", fitted.into_pyarray(py))?;
    out.set_item("sigma2", Array1::<f64>::ones(n_outputs).into_pyarray(py))?;
    out.set_item("iterations", iterations)?;
    out.set_item(
        "cache_penalty_eigenvalues",
        Array1::<f64>::zeros(0).into_pyarray(py),
    )?;
    out.set_item(
        "cache_eigenvectors",
        Array2::<f64>::zeros((0, 0)).into_pyarray(py),
    )?;
    out.set_item(
        "cache_coefficient_basis",
        Array2::<f64>::zeros((0, 0)).into_pyarray(py),
    )?;
    out.set_item(
        "cache_data_null_basis",
        Array2::<f64>::zeros((0, 0)).into_pyarray(py),
    )?;
    out.set_item("cache_xtwx_fingerprint", 0_u64)?;
    out.set_item("cache_penalty_fingerprint", 0_u64)?;
    out.set_item("cache_logdet_xtwx", f64::NAN)?;
    out.set_item("cache_logdet_penalty_positive", f64::NAN)?;
    out.set_item("cache_penalty_rank", 0_usize)?;
    out.set_item("cache_nullity", 0_usize)?;
    set_aux_strength_items(py, &out, aux_strength_state)?;
    Ok(out.unbind())
}

/// Penalized multinomial-logit GAM fit at fixed λ.
///
/// Reference-coded softmax with class `K - 1` as the implicit reference
/// (`η_{K-1} ≡ 0`). The penalty matrix `S` is replicated per active class
/// with per-class smoothing `lambdas[a]`; the joint penalized Hessian is
/// `Xᵀ W X + diag_a(λ_a) ⊗ S` in output-major coefficient ordering
/// `β = [β_0; β_1; …; β_{K-2}]`.
///
/// Routes through `gam::families::multinomial::fit_penalized_multinomial`,
/// which uses `MultinomialLogitLikelihood: VectorLikelihood` (canonical
/// observed = Fisher per-row dense `(K-1)×(K-1)` block
/// `p_a δ_{ab} − p_a p_b`) and `gam::solver::pirls::dense_block_xtwx` for the
/// stacked Newton solve.
///
/// REML / LAML λ selection is a separate slice (the multinomial CustomFamily
/// outer that lifts this driver into the ρ loop). Callers pass an explicit
/// `lambdas` vector of length `K` — one λ per CLASS, reference included
/// (#2344: the permutation-equivariant per-class contract; the penalty is
/// `Σ_c λ_c·γ_cᵀSγ_c` on the centered class functions, reference-free).
#[pyfunction(signature = (
    design,
    y_one_hot,
    penalty,
    lambdas,
    row_weights = None,
    max_iter = 50,
    tol = 1.0e-7,
))]
fn fit_penalized_multinomial_pyfunc<'py>(
    py: Python<'py>,
    design: PyReadonlyArray2<'py, f64>,
    y_one_hot: PyReadonlyArray2<'py, f64>,
    penalty: PyReadonlyArray2<'py, f64>,
    lambdas: PyReadonlyArray1<'py, f64>,
    row_weights: Option<PyReadonlyArray1<'py, f64>>,
    max_iter: usize,
    tol: f64,
) -> PyResult<Py<PyDict>> {
    let design_view = design.as_array();
    let y_view = y_one_hot.as_array();
    let penalty_view = penalty.as_array();
    let lambdas_view = lambdas.as_array();
    let row_weights_view = row_weights.as_ref().map(|w| w.as_array());

    let outputs = gam::families::multinomial::fit_penalized_multinomial(
        gam::families::multinomial::MultinomialFitInputs {
            design: design_view,
            y_one_hot: y_view,
            penalty: penalty_view,
            lambdas: lambdas_view,
            row_weights: row_weights_view,
            fisher_w_override: None,
            max_iter,
            tol,
            resume_from: None,
        },
    )
    .map_err(|err| py_value_error(err.to_string()))?;

    let out = PyDict::new(py);
    // Non-convergence is a typed error from the core entry point (SPEC: a fit
    // only ever comes from a converged optimization), so reaching here means
    // the solve converged.
    out.set_item("status", "ok")?;
    out.set_item("iterations", outputs.iterations)?;
    // The objective the fit maximized, chosen from the data before fitting
    // (#4173): `penalized_neg_log_likelihood` is the negative of this objective.
    out.set_item("objective", outputs.objective.name())?;
    out.set_item(
        "coefficients_active",
        outputs.coefficients_active.into_pyarray(py),
    )?;
    out.set_item(
        "fitted_probabilities",
        outputs.fitted_probabilities.into_pyarray(py),
    )?;
    out.set_item(
        "penalized_neg_log_likelihood",
        outputs.penalized_neg_log_likelihood,
    )?;
    out.set_item("deviance", outputs.deviance)?;
    Ok(out.unbind())
}

// ---------------------------------------------------------------------------
// Formula-driven multinomial pipeline (Slice A of #328)
// ---------------------------------------------------------------------------
//
// The high-level `gamfit.fit(data, formula, family='multinomial')` Python
// entry routes through `fit_table`, which calls `fit_multinomial_dataset`
// below. The Rust core
// in `gam::families::multinomial::fit_penalized_multinomial_formula` parses
// the formula, materialises the term-collection design + penalty blocks the
// same way the standard workflow does, one-hot-encodes the categorical
// response, and runs `fit_penalized_multinomial` at a uniform initial
// smoothing parameter. REML / LAML λ selection is the next slice.
//
// Round-trip format: `serde_json::to_vec(&MultinomialModelEnvelope { ... })`
// keyed by `model_class = "multinomial"` so the Python `_model.load` path
// can dispatch by inspecting the JSON discriminator without deserialising
// the whole `FittedModel` struct.

// The multinomial persistence envelope (the `model_class`-discriminated wrapper
// that lets the Python load path tell a `MultinomialSavedModel` apart from the
// scalar `FittedModel` payload) is defined once in the core so the CLI and the
// FFI share one on-disk contract.
use gam::families::multinomial::MultinomialModelEnvelope;

/// Fit a penalized multinomial-logit GAM from a Wilkinson formula against an
/// encoded table and return the serde-JSON `MultinomialModelEnvelope` that
/// `gamfit.MultinomialModel` stores under `_model_bytes`.
///
/// `fit_table` calls this when the config family names the multinomial
/// family (`is_multinomial_family_name`), the same predicate the CLI routes
/// on. `fit_config` is the canonical fit-config document every formula family
/// consumes; the typed core request honors `weights` as per-row case weights
/// and rejects fields the softmax family cannot consume (offsets, noise
/// formulas, manual Firth, ...) instead of silently dropping them. An automatic
/// `.` term is expanded with the engine rule every front door shares.
fn fit_multinomial_dataset(
    dataset: &EncodedDataset,
    formula: &str,
    fit_config: &FitConfig,
) -> PyResult<Vec<u8>> {
    let automatic =
        gam::families::fit_orchestration::expand_automatic_fit_formula(formula, dataset, fit_config)
            .map_err(|err| py_value_error(err.to_string()))?;
    // Typed engine path: `EstimationError` → matching `gamfit.*Error`
    // subclass via `estimation_error_to_pyerr` (issue #343). The request
    // carries the same defaults the CLI's `run_fit_multinomial` uses.
    let saved = gam::families::multinomial::fit_penalized_multinomial_formula(
        &gam::families::multinomial::MultinomialFitRequest::new(
            dataset,
            &automatic.formula,
            fit_config,
        ),
    )
    .map_err(estimation_error_to_pyerr)?;
    MultinomialModelEnvelope::new(saved)
        .map_err(estimation_error_to_pyerr)?
        .to_json_bytes()
        .map_err(estimation_error_to_pyerr)
}

/// Predict class probabilities for a saved multinomial model. The returned
/// `(N_new, K)` numpy array column-aligns with `MultinomialSavedModel.class_levels`.
#[pyfunction(signature = (model_bytes, headers, rows))]
fn predict_multinomial_formula_pyfunc<'py>(
    py: Python<'py>,
    model_bytes: Vec<u8>,
    headers: Vec<String>,
    rows: PyRef<'py, PyEncodedTable>,
) -> PyResult<Py<PyArray2<f64>>> {
    rows.require_headers(&headers).map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    let probs = detach_pyresult(py, "predict_multinomial_formula", move || {
        let envelope = MultinomialModelEnvelope::from_json_bytes(&model_bytes)
            .map_err(estimation_error_to_pyerr)?;
        // Typed engine path: `EstimationError` → matching `gamfit.*Error`
        // subclass via `estimation_error_to_pyerr` (issue #343).
        gam::families::multinomial::predict_multinomial_formula(&envelope.saved, &dataset)
            .map_err(estimation_error_to_pyerr)
    })?;
    Ok(probs.into_pyarray(py).unbind())
}

/// Predict posterior-mean class probabilities WITH integrated per-class
/// standard errors and simplex-clamped confidence bounds for a saved
/// multinomial model (#1101). Returns a dict with `probs`, `prob_se`,
/// `mean_lower`, `mean_upper` (all `(N_new, K)` arrays, columns aligned with
/// `class_levels`) plus the `level` used. Center and spread both come from the
/// same deterministic logistic-normal posterior integral (SPEC 3: the estimand
/// is `E[softmax(η) | data]`, never the plug-in `softmax(E[η])`); a model
/// without stored posterior covariance is a typed error. Every row also carries
/// its measured `mass_defect`, and `declined[row]` is `None` where the row's
/// interval published, or a dict naming why it did not (#1082); a declined row's
/// `prob_se`, `mean_lower` and `mean_upper` are NaN.
#[pyfunction(signature = (model_bytes, headers, rows, level = 0.95))]
fn predict_multinomial_intervals_pyfunc<'py>(
    py: Python<'py>,
    model_bytes: Vec<u8>,
    headers: Vec<String>,
    rows: PyRef<'py, PyEncodedTable>,
    level: f64,
) -> PyResult<Py<PyDict>> {
    rows.require_headers(&headers).map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    let intervals = detach_pyresult(py, "predict_multinomial_intervals", move || {
        let envelope = MultinomialModelEnvelope::from_json_bytes(&model_bytes)
            .map_err(estimation_error_to_pyerr)?;
        gam::families::multinomial::predict_multinomial_formula_with_intervals(
            &envelope.saved,
            &dataset,
            level,
        )
        .map_err(estimation_error_to_pyerr)
    })?;
    let out = PyDict::new(py);
    out.set_item("level", intervals.level)?;
    out.set_item("probs", intervals.mean.into_pyarray(py))?;
    out.set_item("prob_se", intervals.standard_error.into_pyarray(py))?;
    out.set_item("mean_lower", intervals.mean_lower.into_pyarray(py))?;
    out.set_item("mean_upper", intervals.mean_upper.into_pyarray(py))?;
    // #2296: label the band with the definition actually integrated, so the
    // uncertainty is never presented as something it is not. This used to be
    // the literal `"conditional"` because a multinomial fit persisted only the
    // conditional joint-Laplace covariance; it now persists the first-order
    // ρ-uncertainty correction too (gam#2612), so the answer is the payload's
    // own measured provenance rather than a constant that was true when it was
    // written.
    out.set_item("covariance_source", intervals.covariance_source.as_str())?;
    out.set_item("mass_defect", intervals.mass_defect.into_pyarray(py))?;
    let declined = PyList::empty(py);
    for decline in &intervals.declined {
        match decline {
            None => declined.append(py.None())?,
            Some(gam::families::multinomial::MultinomialIntervalDecline::MassDefectExceedsAlpha {
                mass_defect,
                alpha,
            }) => {
                let item = PyDict::new(py);
                item.set_item("reason", "mass_defect_exceeds_alpha")?;
                item.set_item("mass_defect", *mass_defect)?;
                item.set_item("alpha", *alpha)?;
                declined.append(item)?;
            }
            Some(gam::families::multinomial::MultinomialIntervalDecline::SpreadDeclined(spread)) => {
                let item = PyDict::new(py);
                item.set_item("reason", "negative_variance")?;
                item.set_item("class", spread.class)?;
                item.set_item("variance", spread.variance)?;
                item.set_item("envelope", spread.envelope)?;
                declined.append(item)?;
            }
        }
    }
    out.set_item("declined", declined)?;
    Ok(out.unbind())
}

/// Draw posterior-predictive replicate class assignments for a saved
/// multinomial model on fresh rows (#1101). Each of `n_draws` replicates samples
/// every row's class from `Categorical(softmax(X·β̂))` — the plug-in predictive
/// (categorical observation noise around the fitted mean). Returns a dict with
/// `draws` (an `(n_draws, N_new)` int64 array of class INDICES `0..K`) and
/// `class_levels` (the label list those indices index). Deterministic in `seed`.
#[pyfunction(signature = (model_bytes, headers, rows, n_draws, seed = 0))]
fn posterior_predict_multinomial_pyfunc<'py>(
    py: Python<'py>,
    model_bytes: Vec<u8>,
    headers: Vec<String>,
    rows: PyRef<'py, PyEncodedTable>,
    n_draws: usize,
    seed: u64,
) -> PyResult<Py<PyDict>> {
    rows.require_headers(&headers).map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    let (draws, class_levels) = detach_pyresult(py, "posterior_predict_multinomial", move || {
        let envelope = MultinomialModelEnvelope::from_json_bytes(&model_bytes)
            .map_err(estimation_error_to_pyerr)?;
        let draws = gam::families::multinomial::posterior_predict_multinomial_formula(
            &envelope.saved,
            &dataset,
            n_draws,
            seed,
        )
        .map_err(estimation_error_to_pyerr)?;
        // Map u32 class indices to i64 for a natural numpy integer dtype.
        let draws_i64 = draws.mapv(|v| v as i64);
        Ok((draws_i64, envelope.saved.class_levels.clone()))
    })?;
    let out = PyDict::new(py);
    out.set_item("draws", draws.into_pyarray(py))?;
    out.set_item("class_levels", class_levels)?;
    Ok(out.unbind())
}

/// Variance-component score-test smooth-significance table for a saved
/// multinomial model (#1101, #3569). Returns a list of dicts, one per
/// `(active class, smooth term)` plus one joint row per term when `K ≥ 3`:
/// `contrast` (`"class"` or `"joint"`), `class` (the active class label, `None`
/// on a joint row), `term`, `edf` (`None` without a stored influence matrix),
/// `ref_df`, `statistic`, `p_value`, and `p_value_unavailable`, the typed
/// reason when the row has no test (its numeric fields are then `None`).
#[pyfunction(signature = (model_bytes))]
fn multinomial_smooth_significance_pyfunc<'py>(
    py: Python<'py>,
    model_bytes: Vec<u8>,
) -> PyResult<Py<pyo3::types::PyList>> {
    use gam::families::multinomial::MultinomialSmoothContrast;
    let envelope = MultinomialModelEnvelope::from_json_bytes(&model_bytes)
        .map_err(estimation_error_to_pyerr)?;
    let rows = envelope
        .saved
        .smooth_significance()
        .map_err(estimation_error_to_pyerr)?;
    let list = pyo3::types::PyList::empty(py);
    for r in rows {
        let row = PyDict::new(py);
        match r.contrast {
            MultinomialSmoothContrast::Class(label) => {
                row.set_item("contrast", "class")?;
                row.set_item("class", label)?;
            }
            MultinomialSmoothContrast::Joint => {
                row.set_item("contrast", "joint")?;
                row.set_item("class", py.None())?;
            }
        }
        row.set_item("term", r.term_label)?;
        row.set_item("edf", r.edf)?;
        match r.test {
            Ok(test) => {
                row.set_item("ref_df", test.ref_df)?;
                row.set_item("statistic", test.statistic)?;
                row.set_item("p_value", test.p_value)?;
                row.set_item("p_value_unavailable", py.None())?;
            }
            Err(reason) => {
                row.set_item("ref_df", py.None())?;
                row.set_item("statistic", py.None())?;
                row.set_item("p_value", py.None())?;
                row.set_item("p_value_unavailable", reason.label())?;
            }
        }
        list.append(row)?;
    }
    Ok(list.unbind())
}

/// Render the summary of a saved multinomial model through
/// `MultinomialSavedModel::summary_text`.
#[pyfunction(signature = (model_bytes))]
fn multinomial_summary_text_pyfunc(model_bytes: Vec<u8>) -> PyResult<String> {
    let envelope = MultinomialModelEnvelope::from_json_bytes(&model_bytes)
        .map_err(estimation_error_to_pyerr)?;
    envelope
        .saved
        .summary_text()
        .map_err(estimation_error_to_pyerr)
}

/// Inspect a multinomial saved-model byte blob and return the class-level
/// metadata needed by `MultinomialModel.summary()` and `.classes_`. Keeping
/// this on the FFI side avoids re-encoding the serde envelope in Python.
#[pyfunction(signature = (model_bytes))]
fn multinomial_model_metadata_pyfunc<'py>(
    py: Python<'py>,
    model_bytes: Vec<u8>,
) -> PyResult<Py<PyDict>> {
    let envelope = MultinomialModelEnvelope::from_json_bytes(&model_bytes)
        .map_err(estimation_error_to_pyerr)?;
    let out = PyDict::new(py);
    out.set_item("formula", &envelope.saved.formula)?;
    out.set_item("class_levels", envelope.saved.class_levels.clone())?;
    out.set_item(
        "reference_class_index",
        envelope.saved.reference_class_index,
    )?;
    out.set_item("p_per_class", envelope.saved.p_per_class)?;
    out.set_item("n_active_classes", envelope.saved.n_active_classes)?;
    let training_headers: Vec<&str> = envelope
        .saved
        .training_schema
        .columns
        .iter()
        .map(|column| column.name.as_str())
        .collect();
    out.set_item("training_headers", training_headers)?;
    out.set_item("training_table_kind", &envelope.saved.training_table_kind)?;
    out.set_item("lambdas", envelope.saved.lambdas.clone())?;
    out.set_item(
        "lambdas_per_block",
        envelope.saved.lambdas_per_block.clone(),
    )?;
    let smooth_term_labels: Vec<String> = envelope
        .saved
        .smooth_term_spans
        .iter()
        .map(|span| span.label.clone())
        .collect();
    out.set_item("smooth_term_labels", smooth_term_labels)?;
    // Per-penalty-component λ labels, parallel to a single class block's λ slice
    // (#1544). With the Marra–Wood double penalty a smooth term emits two
    // components (primary wiggliness + null-space shrinkage), so this is NOT 1:1
    // with `smooth_term_labels`; the summary renderer pairs each λ with the
    // label here component-for-component instead of assuming one λ per term.
    out.set_item("lambda_labels", envelope.saved.lambda_labels.clone())?;
    out.set_item("iterations", envelope.saved.iterations)?;
    // #2612: which estimand this model publishes. `None` is the unbiased
    // penalized-REML mode; a string is the certificate that armed the
    // Jeffreys/Firth proper prior, whose `O(1/n)` pull toward the uniform
    // simplex the coefficients then carry. Exported unconditionally, including
    // the `None` case, because "the prior was disarmed" and "this model predates
    // the field" are different facts and a missing key cannot tell them apart.
    out.set_item(
        "separation_evidence",
        envelope.saved.separation_evidence.clone(),
    )?;
    out.set_item(
        "penalized_neg_log_likelihood",
        envelope.saved.penalized_neg_log_likelihood,
    )?;
    out.set_item("deviance", envelope.saved.deviance)?;
    out.set_item(
        "coefficients_flat",
        envelope.saved.coefficients_flat.clone(),
    )?;
    if let Some(edf) = envelope.saved.edf_per_class.as_ref() {
        out.set_item("edf_per_class", edf.clone())?;
    }
    if let Some(edf_pen) = envelope.saved.edf_per_penalty.as_ref() {
        out.set_item("edf_per_penalty", edf_pen.clone())?;
    }
    Ok(out.unbind())
}

/// Forward fit: build the latent design at the current latent `t`,
/// solve the Gaussian REML inner problem, and return the standard
/// REML fit dictionary plus the materialized design (for warm-starts).
///
/// `t` is a flat row-major `(n_obs * latent_dim)` array; `n_obs` and
/// `latent_dim` must be passed explicitly because the flat vector cannot
/// carry shape.
#[pyfunction(signature = (
    t,
    y,
    n_obs,
    latent_dim,
    centers,
    penalty,
    m = 2,
    weights = None,
    fisher_w = None,
    init_lambda = None,
    aux_u = None,
    aux_family = "ridge".to_string(),
    aux_strength = None,
    dim_selection_log_precision = None,
    analytic_penalties = None,
    basis_kind = "duchon".to_string(),
    tensor_knots_concat = None,
    tensor_knot_offsets = None,
    tensor_degrees = None,
))]
fn gaussian_reml_fit_latent<'py>(
    py: Python<'py>,
    t: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray2<'py, f64>,
    n_obs: usize,
    latent_dim: usize,
    centers: PyReadonlyArray2<'py, f64>,
    penalty: PyReadonlyArray2<'py, f64>,
    m: usize,
    weights: Option<PyReadonlyArray1<'py, f64>>,
    fisher_w: Option<PyReadonlyArray3<'py, f64>>,
    init_lambda: Option<f64>,
    aux_u: Option<PyReadonlyArray2<'py, f64>>,
    aux_family: String,
    aux_strength: Option<f64>,
    dim_selection_log_precision: Option<PyReadonlyArray1<'py, f64>>,
    analytic_penalties: Option<String>,
    basis_kind: String,
    tensor_knots_concat: Option<PyReadonlyArray1<'py, f64>>,
    tensor_knot_offsets: Option<Vec<usize>>,
    tensor_degrees: Option<Vec<usize>>,
) -> PyResult<Py<PyDict>> {
    let analytic_penalties: Option<serde_json::Value> = match analytic_penalties {
        Some(s) => Some(serde_json::from_str(&s).map_err(serde_json_error_to_pyerr)?),
        None => None,
    };
    let latent_payload = serde_json::json!({"t": {"name": "t", "n": n_obs, "d": latent_dim}});
    let registry = build_analytic_penalty_registry_from_json(
        Some(&latent_payload),
        analytic_penalties.as_ref(),
    )
    .map_err(py_value_error)?;
    let family = AuxPriorFamily::from_name(&aux_family).map_err(py_value_error)?;
    let t_values = t.as_array().to_owned();
    let y_values = y.as_array().to_owned();
    let centers_values = centers.as_array().to_owned();
    let penalty_values = penalty.as_array().to_owned();
    let weight_values = weights.as_ref().map(|w| w.as_array().to_owned());
    let fisher_values = fisher_w.as_ref().map(|w| w.as_array().to_owned());
    let aux_u_values = aux_u.as_ref().map(|a| a.as_array().to_owned());
    let dim_selection_values = dim_selection_log_precision
        .as_ref()
        .map(|values| ValidatedDimSelectionPrecisions::new(values.as_array(), latent_dim))
        .transpose()
        .map_err(py_value_error)?;
    let tensor_knots_values = tensor_knots_concat
        .as_ref()
        .map(|a| a.as_array().to_owned());
    if let Some(fw) = fisher_values.as_ref() {
        let n_outputs = y_values.ncols();
        if fw.shape() == [n_obs, n_outputs, n_outputs] && n_outputs > 1 {
            let (design, t_mat, _jet) = build_latent_forward_design(
                &basis_kind,
                t_values.view(),
                n_obs,
                latent_dim,
                centers_values.view(),
                m,
                tensor_knots_values.as_ref().map(|a| a.view()),
                tensor_knot_offsets.as_deref(),
                tensor_degrees.as_deref(),
                // Standalone fit entrypoint: no manifold/chart concept, so the
                // latent design stays the open Euclidean basis (unchanged).
                None,
            )
            .map_err(py_value_error)?;
            let (prior_score, aux_strength_state) = latent_prior_score_and_aux_state_for_t(
                t_mat.view(),
                aux_u_values.as_ref().map(|a| a.view()),
                family,
                aux_strength,
                dim_selection_values.as_ref(),
            )
            .map_err(py_value_error)?;
            let analytic_score =
                latent_analytic_penalty_value(&registry, t_values.view()).map_err(py_value_error)?;
            return dense_fisher_gaussian_fit_to_pydict(
                py,
                design.view(),
                y_values.view(),
                penalty_values.view(),
                weight_values.as_ref().map(|w| w.view()),
                fw.view(),
                init_lambda,
                prior_score + analytic_score,
                aux_strength_state,
            );
        }
    }
    let analytic_penalties_for_thread = analytic_penalties.clone();
    let latent_payload_for_thread = latent_payload.clone();
    let t_for_echo = t_values.clone();
    let (fit, _design, aux_strength_state) =
        detach_py_result(py, "gaussian_reml_fit_latent", move || {
            let registry = build_analytic_penalty_registry_from_json(
                Some(&latent_payload_for_thread),
                analytic_penalties_for_thread.as_ref(),
            )?;
            let effective_weights = latent_scalar_weights_with_fisher(
                n_obs,
                weight_values.as_ref().map(|w| w.view()),
                fisher_values.as_ref().map(|w| w.view()),
            )?;
            gaussian_reml_fit_latent_impl(
                t_values.view(),
                y_values.view(),
                n_obs,
                latent_dim,
                centers_values.view(),
                m,
                &basis_kind,
                tensor_knots_values.as_ref().map(|a| a.view()),
                tensor_knot_offsets.as_deref(),
                tensor_degrees.as_deref(),
                penalty_values.view(),
                effective_weights.as_ref().map(|w| w.view()),
                init_lambda,
                aux_u_values.as_ref().map(|a| a.view()),
                family,
                aux_strength,
                dim_selection_values.as_ref(),
                Some(&registry),
                // Standalone fit entrypoint: no manifold/chart, open Euclidean.
                None,
            )
        })?;
    let out = PyDict::new(py);
    set_ok_gaussian_reml_items(py, &out, fit)?;
    set_aux_strength_items(py, &out, aux_strength_state)?;
    // Echo the latent this fit was evaluated at. The forward primitive solves a
    // single `β | t`; it does not move `t`, so the returned `t` equals the input.
    // Callers driving the outer loop (or `gaussian_reml_optimize_latent`) read
    // it back rather than having to thread the input through themselves.
    let t_matrix = t_for_echo
        .into_shape_with_order((n_obs, latent_dim))
        .map_err(shape_error_to_pyerr)?;
    out.set_item("t", t_matrix.into_pyarray(py))?;
    Ok(out.unbind())
}
