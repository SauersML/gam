#[pyfunction]
fn poincare_distance_batch<'py>(
    py: Python<'py>,
    left: PyReadonlyArray2<'py, f64>,
    right: PyReadonlyArray2<'py, f64>,
    dimension: usize,
    curvature: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let left_owned = left.as_array().to_owned();
    let right_owned = right.as_array().to_owned();
    let out = detach_geometry_result(py, "poincare_distance_batch", move || {
        poincare_distance_batch_impl(left_owned.view(), right_owned.view(), dimension, curvature)
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction]
fn poincare_exp_map_batch<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    tangents: PyReadonlyArray2<'py, f64>,
    dimension: usize,
    curvature: f64,
) -> PyResult<Py<PyArray2<f64>>> {
    let points_owned = points.as_array().to_owned();
    let tangents_owned = tangents.as_array().to_owned();
    let out = detach_geometry_result(py, "poincare_exp_map_batch", move || {
        poincare_exp_map_batch_impl(
            points_owned.view(),
            tangents_owned.view(),
            dimension,
            curvature,
        )
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction]
fn poincare_log_map_batch<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    targets: PyReadonlyArray2<'py, f64>,
    dimension: usize,
    curvature: f64,
) -> PyResult<Py<PyArray2<f64>>> {
    let points_owned = points.as_array().to_owned();
    let targets_owned = targets.as_array().to_owned();
    let out = detach_geometry_result(py, "poincare_log_map_batch", move || {
        poincare_log_map_batch_impl(
            points_owned.view(),
            targets_owned.view(),
            dimension,
            curvature,
        )
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction]
fn poincare_project_into_ball_batch<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    dimension: usize,
    curvature: f64,
) -> PyResult<Py<PyArray2<f64>>> {
    let points_owned = points.as_array().to_owned();
    let out = detach_geometry_result(py, "poincare_project_into_ball_batch", move || {
        poincare_project_into_ball_batch_impl(points_owned.view(), dimension, curvature)
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction]
fn poincare_metric_tensor_batch<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    dimension: usize,
    curvature: f64,
) -> PyResult<Py<PyArray3<f64>>> {
    let points_owned = points.as_array().to_owned();
    let out = detach_geometry_result(py, "poincare_metric_tensor_batch", move || {
        poincare_metric_tensor_batch_impl(points_owned.view(), dimension, curvature)
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction(signature = (values, base, coordinates, reference = -1))]
fn response_geometry_simplex_log_map<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    base: PyReadonlyArray1<'py, f64>,
    coordinates: String,
    reference: isize,
) -> PyResult<Py<PyArray2<f64>>> {
    let arr = values.as_array().to_owned();
    let base_owned = base.as_array().to_owned();
    let out = detach_py_result(py, "response_geometry_simplex_log_map", move || {
        let coord = gam::geometry::simplex::parse_simplex_coord(&coordinates)?;
        gam::geometry::simplex::simplex_log_map(arr.view(), base_owned.view(), coord, reference)
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction(signature = (tangent, base, coordinates, reference = -1))]
fn response_geometry_simplex_exp_map<'py>(
    py: Python<'py>,
    tangent: PyReadonlyArray2<'py, f64>,
    base: PyReadonlyArray1<'py, f64>,
    coordinates: String,
    reference: isize,
) -> PyResult<Py<PyArray2<f64>>> {
    let t_owned = tangent.as_array().to_owned();
    let base_owned = base.as_array().to_owned();
    let out = detach_py_result(py, "response_geometry_simplex_exp_map", move || {
        let coord = gam::geometry::simplex::parse_simplex_coord(&coordinates)?;
        gam::geometry::simplex::simplex_exp_map(t_owned.view(), base_owned.view(), coord, reference)
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction]
fn response_geometry_sphere_log_map<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    base: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArray2<f64>>> {
    let arr = values.as_array().to_owned();
    let base_owned = base.as_array().to_owned();
    let out = detach_py_result(py, "response_geometry_sphere_log_map", move || {
        gam::geometry::sphere::response_sphere_log_map(arr.view(), base_owned.view())
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction]
fn response_geometry_sphere_exp_map<'py>(
    py: Python<'py>,
    tangent: PyReadonlyArray2<'py, f64>,
    base: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArray2<f64>>> {
    let t_owned = tangent.as_array().to_owned();
    let base_owned = base.as_array().to_owned();
    let out = detach_py_result(py, "response_geometry_sphere_exp_map", move || {
        gam::geometry::sphere::response_sphere_exp_map(t_owned.view(), base_owned.view())
    })?;
    Ok(out.into_pyarray(py).unbind())
}

/// Consolidated response-geometry log map. Owns geometry-kind routing,
/// coordinate resolution, and base-point selection (intrinsic Fréchet mean when
/// `base` is `None`) so the Python wrapper marshals arrays only. Returns
/// `(tangent, base_point, resolved_coordinate_label)`.
#[pyfunction(signature = (values, geometry, base=None, coordinates=None, reference=-1, weights=None))]
fn response_geometry_log_map<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    geometry: String,
    base: Option<PyReadonlyArray1<'py, f64>>,
    coordinates: Option<String>,
    reference: isize,
    weights: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray1<f64>>, String)> {
    let arr = values.as_array().to_owned();
    let base_owned = base.as_ref().map(|b| b.as_array().to_owned());
    let weights_owned = weights.as_ref().map(|w| w.as_array().to_owned());
    let (tangent, base_point, coord_label) =
        detach_py_result(py, "response_geometry_log_map", move || {
            gam::geometry::response_geometry::log_map(
                arr.view(),
                &geometry,
                base_owned.as_ref().map(|b| b.view()),
                coordinates.as_deref(),
                reference,
                weights_owned.as_ref().map(|w| w.view()),
            )
        })?;
    Ok((
        tangent.into_pyarray(py).unbind(),
        base_point.into_pyarray(py).unbind(),
        coord_label,
    ))
}

/// Consolidated response-geometry exponential map. Dispatches tangent
/// coordinates back to the response manifold given the geometry kind and the
/// (already resolved) coordinate label.
#[pyfunction(signature = (tangent, geometry, base, coordinates=None, reference=-1))]
fn response_geometry_exp_map<'py>(
    py: Python<'py>,
    tangent: PyReadonlyArray2<'py, f64>,
    geometry: String,
    base: PyReadonlyArray1<'py, f64>,
    coordinates: Option<String>,
    reference: isize,
) -> PyResult<Py<PyArray2<f64>>> {
    let t_owned = tangent.as_array().to_owned();
    let base_owned = base.as_array().to_owned();
    let out = detach_py_result(py, "response_geometry_exp_map", move || {
        gam::geometry::response_geometry::exp_map(
            t_owned.view(),
            &geometry,
            base_owned.view(),
            coordinates.as_deref(),
            reference,
        )
    })?;
    Ok(out.into_pyarray(py).unbind())
}

/// Fit curvature as an estimand on a constant-curvature response geometry
/// (#944 stage 4 / #1104). The user requests `response_geometry="constant_
/// curvature(dim=d)"`; κ is NOT supplied — it is estimated from the manifold-
/// valued responses by the REML/evidence outer loop (the profiled Fréchet-
/// dispersion criterion), and the fit reports κ̂ with a profile-likelihood CI,
/// the geometry verdict, and the interior-point Wilks flatness test of κ = 0.
///
/// Returns the summary tuple
/// `(kappa_hat, ci_lo, ci_hi, lo_at_bound, hi_at_bound, verdict, lr_stat,
///   p_value, railed_at_resolution_limit, kappa_r2, characteristic_radius,
///   base_point)` for the response-geometry fit summary.
///
/// `railed_at_resolution_limit` (#1104): `true` when the cloud is curved BEYOND
/// what its spread can resolve (it fills the sphere), so κ̂ railed to the chart
/// conjugate cap — κ̂/`ci_hi` are then a LOWER BOUND on |κ|, an honest "curvature
/// exceeds chart-resolvable range at this scale", NOT a resolved point estimate.
/// `kappa_r2 = κ̂·r²` is the scale-FREE invariant the cloud determines (invariant
/// under `y ↦ αy`); `characteristic_radius = r` is the κ=0 doubled-gauge spread it
/// is dimensionless to. Read these (not the scale-dependent κ̂ alone) when the data
/// have been arbitrarily rescaled — e.g. unit-normalised OLMo activations.
#[pyfunction(signature = (values, geometry, level=0.95))]
fn response_geometry_fit_curvature<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    geometry: String,
    level: f64,
) -> PyResult<Py<PyDict>> {
    let arr = values.as_array().to_owned();
    let fit = detach_py_result(py, "response_geometry_fit_curvature", move || {
        let manifold =
            gam::geometry::response_geometry::ResponseManifold::parse(&geometry, arr.ncols())?;
        let dim = match manifold {
            gam::geometry::response_geometry::ResponseManifold::ConstantCurvature {
                dim, ..
            } => dim,
            other => {
                return Err(format!(
                    "response_geometry_fit_curvature requires a constant_curvature geometry; \
                     got {}",
                    other.canonical_label()
                ));
            }
        };
        gam::geometry::response_geometry::fit_response_curvature(arr.view(), dim, level)
            .map_err(|error| error.to_string())
    })?;
    let verdict = match fit.profile_ci.verdict {
        gam::geometry::CurvatureVerdict::Spherical => "spherical",
        gam::geometry::CurvatureVerdict::Hyperbolic => "hyperbolic",
        gam::geometry::CurvatureVerdict::Flat => "flat",
    }
    .to_string();
    // Named payload: PyO3 tuples cap at 12 elements, and a positional tuple
    // is an arity trap every added field re-arms. Keys mirror the Rust field
    // names one-to-one.
    let out = PyDict::new(py);
    out.set_item("kappa_hat", fit.kappa_hat)?;
    out.set_item("ci_lo", fit.profile_ci.ci_lo)?;
    out.set_item("ci_hi", fit.profile_ci.ci_hi)?;
    out.set_item("ci_lo_at_bound", fit.profile_ci.lo_at_bound)?;
    out.set_item("ci_hi_at_bound", fit.profile_ci.hi_at_bound)?;
    // gam#2687: whether κ̂ ITSELF is a box endpoint. The two flags above answer
    // "is this CI endpoint real?"; this answers "is κ̂ an estimate at all?".
    out.set_item(
        "kappa_hat_support",
        fit.profile_ci.kappa_hat_support.label(),
    )?;
    out.set_item("verdict", verdict)?;
    out.set_item("flatness_lr", fit.flatness.lr_stat)?;
    out.set_item("flatness_pvalue", fit.flatness.p_value)?;
    out.set_item("railed_at_resolution_limit", fit.railed_at_resolution_limit)?;
    out.set_item(
        "railed_at_hyperbolic_resolution_limit",
        fit.railed_at_hyperbolic_resolution_limit,
    )?;
    out.set_item("kappa_r2", fit.kappa_r2)?;
    out.set_item("characteristic_radius", fit.characteristic_radius)?;
    out.set_item("base_point", fit.base.into_pyarray(py).unbind())?;
    Ok(out.unbind())
}

#[pyfunction]
fn sinkhorn_circular_cost<'py>(py: Python<'py>, m: usize) -> PyResult<Py<PyArray2<f64>>> {
    let out = py.detach_on_pool(move || sinkhorn_circular_cost_impl(m));
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction]
fn sinkhorn_euclidean_cost<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
) -> PyResult<Py<PyArray2<f64>>> {
    let owned = points.as_array().to_owned();
    let out = detach_py_result(py, "sinkhorn_euclidean_cost", move || {
        sinkhorn_euclidean_cost_impl(owned.view())
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction]
fn sinkhorn_geodesic_sphere_cost<'py>(
    py: Python<'py>,
    directions: PyReadonlyArray2<'py, f64>,
) -> PyResult<Py<PyArray2<f64>>> {
    let owned = directions.as_array().to_owned();
    let out = detach_py_result(py, "sinkhorn_geodesic_sphere_cost", move || {
        sinkhorn_geodesic_sphere_cost_impl(owned.view())
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction]
fn sinkhorn_barycenter_forward<'py>(
    py: Python<'py>,
    atoms: PyReadonlyArray2<'py, f64>,
    weights: PyReadonlyArray1<'py, f64>,
    cost: PyReadonlyArray2<'py, f64>,
    eps: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let atoms_owned = atoms.as_array().to_owned();
    let weights_owned = weights.as_array().to_owned();
    let cost_owned = cost.as_array().to_owned();
    let out = detach_py_result(py, "sinkhorn_barycenter_forward", move || {
        sinkhorn_barycenter_impl(
            atoms_owned.view(),
            weights_owned.view(),
            cost_owned.view(),
            eps,
        )
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction]
fn sinkhorn_barycenter_vjp<'py>(
    py: Python<'py>,
    atoms: PyReadonlyArray2<'py, f64>,
    weights: PyReadonlyArray1<'py, f64>,
    cost: PyReadonlyArray2<'py, f64>,
    eps: f64,
    cotangent: PyReadonlyArray1<'py, f64>,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray1<f64>>)> {
    let atoms_owned = atoms.as_array().to_owned();
    let weights_owned = weights.as_array().to_owned();
    let cost_owned = cost.as_array().to_owned();
    let cot_owned = cotangent.as_array().to_owned();
    let result = detach_py_result(py, "sinkhorn_barycenter_vjp", move || {
        sinkhorn_barycenter_vjp_impl(
            atoms_owned.view(),
            weights_owned.view(),
            cost_owned.view(),
            eps,
            cot_owned.view(),
        )
    })?;
    let d_atoms = result.d_atoms.into_pyarray(py).unbind();
    let d_weights = result.d_weights.into_pyarray(py).unbind();
    Ok((d_atoms, d_weights))
}

#[pyfunction]
fn response_geometry_normalize_fisher_rao<'py>(
    py: Python<'py>,
    value: PyReadonlyArrayDyn<'py, f64>,
    n_rows: usize,
    dim: usize,
) -> PyResult<Py<PyArray3<f64>>> {
    let arr = value.as_array().to_owned();
    let out = detach_py_result(py, "response_geometry_normalize_fisher_rao", move || {
        gam::inference::fisher_rao::normalize_fisher_rao_blocks(arr.view(), n_rows, dim)
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction(signature = (values, weights = None))]
fn sphere_frechet_mean<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Py<PyArray1<f64>>> {
    let arr = values.as_array().to_owned();
    let w_owned = weights.as_ref().map(|w| w.as_array().to_owned());
    let mean = detach_py_result(py, "sphere_frechet_mean", move || {
        gam::geometry::sphere::sphere_frechet_mean(arr.view(), w_owned.as_ref().map(|w| w.view()))
    })?;
    Ok(Array1::from(mean).into_pyarray(py).unbind())
}

#[pymodule(name = "_rust", gil_used = false)]
fn rust_extension(module: &Bound<'_, PyModule>) -> PyResult<()> {
    gam::init_parallelism();
    // Engine diagnostics go to Python `logging` (the `gamfit` logger), never
    // straight to stderr: silent by default, shown by
    // `logging.getLogger("gamfit").setLevel(logging.DEBUG)`.
    crate::ffi::python_log::install();
    module.add("__doc__", "PyO3 boundary for the gam Rust engine.")?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    // gamfit exception hierarchy (see `ffi/ffi_errors.rs`). Registering the
    // classes here makes them addressable as `gamfit._rust.GamfitError`,
    // `gamfit._rust.RemlConvergenceError`, etc.; `gamfit/_exceptions.py`
    // re-exports each one under its public `gamfit.errors.*` name so the class
    // identity caught by `pytest.raises(gamfit.errors.RemlConvergenceError)` and
    // constructed by `RemlConvergenceError::new_err(...)` on the Rust side is
    // exactly the same object.
    module.add("GamfitError", module.py().get_type::<GamfitError>())?;
    module.add("FormulaError", module.py().get_type::<FormulaError>())?;
    module.add("DataError", module.py().get_type::<DataError>())?;
    module.add(
        "ConvergenceError",
        module.py().get_type::<ConvergenceError>(),
    )?;
    module.add("NotFittedError", module.py().get_type::<NotFittedError>())?;
    module.add("InternalError", module.py().get_type::<InternalError>())?;
    module.add(
        "ColumnNotFoundError",
        module.py().get_type::<ColumnNotFoundError>(),
    )?;
    module.add(
        "InvalidSpecificationError",
        module.py().get_type::<InvalidSpecificationError>(),
    )?;
    module.add(
        "InvalidConfigurationError",
        module.py().get_type::<InvalidConfigurationError>(),
    )?;
    module.add("BasisError", module.py().get_type::<BasisError>())?;
    module.add(
        "MissingDependencyError",
        module.py().get_type::<MissingDependencyError>(),
    )?;
    module.add(
        "SchemaMismatchError",
        module.py().get_type::<SchemaMismatchError>(),
    )?;
    module.add("PredictionError", module.py().get_type::<PredictionError>())?;
    module.add(
        "PredictInputError",
        module.py().get_type::<PredictInputError>(),
    )?;
    module.add(
        "PerfectSeparationError",
        module.py().get_type::<PerfectSeparationError>(),
    )?;
    module.add(
        "ModelOverparameterizedError",
        module.py().get_type::<ModelOverparameterizedError>(),
    )?;
    module.add(
        "IllConditionedError",
        module.py().get_type::<IllConditionedError>(),
    )?;
    module.add(
        "InvalidInputError",
        module.py().get_type::<InvalidInputError>(),
    )?;
    module.add("GeometryError", module.py().get_type::<GeometryError>())?;
    module.add("FitInputError", module.py().get_type::<FitInputError>())?;
    module.add(
        "FitConvergenceError",
        module.py().get_type::<FitConvergenceError>(),
    )?;
    module.add(
        "PirlsConvergenceError",
        module.py().get_type::<PirlsConvergenceError>(),
    )?;
    module.add(
        "RemlConvergenceError",
        module.py().get_type::<RemlConvergenceError>(),
    )?;
    module.add(
        "InnerModeConvergenceError",
        module.py().get_type::<InnerModeConvergenceError>(),
    )?;
    module.add("FitSeedError", module.py().get_type::<FitSeedError>())?;
    module.add(
        "FitNumericalError",
        module.py().get_type::<FitNumericalError>(),
    )?;
    module.add(
        "LinearSystemSolveError",
        module.py().get_type::<LinearSystemSolveError>(),
    )?;
    module.add(
        "EigendecompositionError",
        module.py().get_type::<EigendecompositionError>(),
    )?;
    module.add(
        "PenaltySpectrumError",
        module.py().get_type::<PenaltySpectrumError>(),
    )?;
    module.add(
        "ParameterConstraintError",
        module.py().get_type::<ParameterConstraintError>(),
    )?;
    module.add(
        "HessianNotPositiveDefiniteError",
        module.py().get_type::<HessianNotPositiveDefiniteError>(),
    )?;
    module.add(
        "MonotoneRootError",
        module.py().get_type::<MonotoneRootError>(),
    )?;
    module.add(
        "IntegrationError",
        module.py().get_type::<IntegrationError>(),
    )?;
    module.add("CalibratorError", module.py().get_type::<CalibratorError>())?;
    module.add(
        "DictionaryConvergenceError",
        module.py().get_type::<DictionaryConvergenceError>(),
    )?;
    module.add(
        "FitInvariantError",
        module.py().get_type::<FitInvariantError>(),
    )?;
    module.add(
        "GradientUnavailableError",
        module.py().get_type::<GradientUnavailableError>(),
    )?;
    module.add("LayoutError", module.py().get_type::<LayoutError>())?;

    // #773: `create_exception!` stamps every gamfit exception with
    // `__module__ = "_rust"`, but the compiled extension is importable only as
    // `gamfit._rust` (see `gamfit._binding.rust_module`). Pickle records a class
    // by `(__module__, __qualname__)` and reconstructs it with `import _rust;
    // getattr(...)`, which fails — so any `_rust.*` exception raised inside a
    // `ProcessPoolExecutor` worker is masked by an opaque `PicklingError` that
    // hides the real failure and takes down the whole pool. Repoint each
    // exception class at its true importable module so the type round-trips
    // through pickle. Walking the module dict for `GamfitError` subclasses keeps
    // this correct as exceptions are added — no parallel name list to drift.
    {
        let gam_error = module.py().get_type::<GamfitError>();
        for (_name, value) in module.dict().iter() {
            let Ok(ty) = value.cast::<PyType>() else {
                continue;
            };
            if ty.is_subclass(gam_error.as_any())? {
                ty.as_any().setattr("__module__", "gamfit._rust")?;
            }
        }
    }

    module.add_class::<EuclideanManifold>()?;
    module.add_class::<CircleManifold>()?;
    module.add_class::<SphereManifold>()?;
    module.add_class::<TorusManifold>()?;
    module.add_class::<GrassmannManifold>()?;
    module.add_class::<StiefelManifold>()?;
    module.add_class::<SpdManifold>()?;
    module.add_class::<ProductManifold>()?;
    module.add_class::<PyEncodedTable>()?;
    module.add_function(wrap_pyfunction!(
        predict_multinomial_formula_pyfunc,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(multinomial_model_metadata_pyfunc, module)?)?;
    module.add_function(wrap_pyfunction!(
        predict_multinomial_intervals_pyfunc,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        multinomial_smooth_significance_pyfunc,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(multinomial_summary_text_pyfunc, module)?)?;
    module.add_function(wrap_pyfunction!(
        posterior_predict_multinomial_pyfunc,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(sklearn_fit_metadata, module)?)?;
    module.add_function(wrap_pyfunction!(response_column_name, module)?)?;
    module.add_function(wrap_pyfunction!(build_info, module)?)?;
    module.add_function(wrap_pyfunction!(
        crate::ffi::python_log::sync_log_level_from_python,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(survival_curve_at, module)?)?;
    module.add_function(wrap_pyfunction!(survival_chunk_ranges, module)?)?;
    module.add_function(wrap_pyfunction!(write_survival_csv, module)?)?;
    module.add_function(wrap_pyfunction!(numeric_matrix_f64, module)?)?;
    module.add_function(wrap_pyfunction!(encoded_table_from_columns, module)?)?;
    module.add_function(wrap_pyfunction!(encoded_table_from_arrow, module)?)?;
    module.add_function(wrap_pyfunction!(extract_row_ids, module)?)?;
    module.add_function(wrap_pyfunction!(fit_table, module)?)?;
    module.add_function(wrap_pyfunction!(fit_array, module)?)?;
    module.add_class::<PyFittedModel>()?;
    module.add_function(wrap_pyfunction!(compile_model, module)?)?;
    module.add_function(wrap_pyfunction!(evidence_ratio, module)?)?;
    module.add_function(wrap_pyfunction!(student_t_parameters_from_model, module)?)?;
    module.add_function(wrap_pyfunction!(saved_model_kind, module)?)?;
    module.add_function(wrap_pyfunction!(write_saved_model_file, module)?)?;
    module.add_function(wrap_pyfunction!(is_multinomial_family_name, module)?)?;
    module.add("RESPONSE_GEOMETRY_SCHEMA", RESPONSE_GEOMETRY_SCHEMA)?;
    module.add_function(wrap_pyfunction!(saved_model_class_traits, module)?)?;
    module.add_function(wrap_pyfunction!(extend_model_with_group, module)?)?;
    module.add_function(wrap_pyfunction!(validate_formula_json, module)?)?;
    module.add_function(wrap_pyfunction!(predict_table, module)?)?;
    module.add_function(wrap_pyfunction!(transformation_score_table, module)?)?;
    module.add_function(wrap_pyfunction!(latent_conditional_residual_table, module)?)?;
    module.add_function(wrap_pyfunction!(residuals_table, module)?)?;
    module.add_function(wrap_pyfunction!(fit_table_columns, module)?)?;
    module.add_function(wrap_pyfunction!(positional_prediction_headers, module)?)?;
    module.add_function(wrap_pyfunction!(predict_table_conformal, module)?)?;
    // #1098: exact Gaussian full-conformal prediction set (no calibration fold).
    module.add_function(wrap_pyfunction!(predict_table_full_conformal, module)?)?;
    // #1057: posterior-predictive replicate sampling from the fitted model.
    module.add_function(wrap_pyfunction!(generative_replicates, module)?)?;
    module.add_function(wrap_pyfunction!(predict_array, module)?)?;
    module.add_function(wrap_pyfunction!(competing_risks_cif, module)?)?;
    module.add_function(wrap_pyfunction!(sheaf_harmonic_modes, module)?)?;
    module.add_function(wrap_pyfunction!(sample_table, module)?)?;
    module.add_function(wrap_pyfunction!(affine_design_table, module)?)?;
    module.add_function(wrap_pyfunction!(affine_design_array, module)?)?;
    module.add_function(wrap_pyfunction!(bspline_basis, module)?)?;
    module.add_function(wrap_pyfunction!(bspline_basis_derivative, module)?)?;
    module.add_function(wrap_pyfunction!(periodic_spline_curve_basis, module)?)?;
    module.add_function(wrap_pyfunction!(duchon_basis_with_jets, module)?)?;
    module.add_function(wrap_pyfunction!(duchon_basis, module)?)?;
    module.add_function(wrap_pyfunction!(matern_basis, module)?)?;
    module.add_function(wrap_pyfunction!(smoothness_penalty, module)?)?;
    module.add_function(wrap_pyfunction!(duchon_function_norm_penalty, module)?)?;
    module.add_function(wrap_pyfunction!(sphere_basis, module)?)?;
    module.add_function(wrap_pyfunction!(sphere_basis_size, module)?)?;
    module.add_function(wrap_pyfunction!(sphere_basis_with_centers, module)?)?;
    module.add_function(wrap_pyfunction!(
        sphere_select_farthest_point_centers,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(sphere_basis_jet, module)?)?;
    module.add_function(wrap_pyfunction!(sphere_basis_jet_with_centers, module)?)?;
    module.add_function(wrap_pyfunction!(sphere_basis_hessian, module)?)?;
    module.add_function(wrap_pyfunction!(resolve_basis_locations_1d, module)?)?;
    module.add_function(wrap_pyfunction!(gaussian_weighted_ridge_array, module)?)?;
    module.add_function(wrap_pyfunction!(gaussian_weighted_ridge_batch, module)?)?;
    module.add_function(wrap_pyfunction!(select_topology_table, module)?)?;
    module.add_function(wrap_pyfunction!(stack_topologies_gaussian, module)?)?;
    module.add_function(wrap_pyfunction!(stacked_predictive_mean, module)?)?;
    module.add_function(wrap_pyfunction!(compare_models, module)?)?;
    module.add_function(wrap_pyfunction!(gaussian_reml_fit, module)?)?;
    module.add_function(wrap_pyfunction!(gaussian_reml_fit_backward, module)?)?;
    module.add_function(wrap_pyfunction!(fit_response_geometry_table, module)?)?;
    module.add_function(wrap_pyfunction!(response_geometry_predict_table, module)?)?;
    module.add_function(wrap_pyfunction!(response_geometry_summary, module)?)?;
    module.add_function(wrap_pyfunction!(response_geometry_model_fields, module)?)?;
    module.add_function(wrap_pyfunction!(gaussian_reml_fit_blocks_forward, module)?)?;
    module.add_function(wrap_pyfunction!(
        gaussian_reml_fit_blocks_orthogonal_forward,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(gaussian_reml_fit_blocks_backward, module)?)?;
    module.add_function(wrap_pyfunction!(
        gaussian_reml_fit_with_constraints_forward,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        gaussian_reml_fit_with_constraints_backward,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(gaussian_reml_fit_batched, module)?)?;
    module.add_function(wrap_pyfunction!(
        gaussian_reml_fit_batched_backward,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(gaussian_reml_fit_latent, module)?)?;
    module.add_function(wrap_pyfunction!(gaussian_reml_optimize_latent, module)?)?;
    module.add_function(wrap_pyfunction!(analytic_penalty_value_grad, module)?)?;
    module.add_function(wrap_pyfunction!(analytic_penalty_hvp, module)?)?;
    module.add_function(wrap_pyfunction!(manifold_exp_map, module)?)?;
    module.add_function(wrap_pyfunction!(manifold_exp_map_vjp, module)?)?;
    module.add_function(wrap_pyfunction!(manifold_log_map, module)?)?;
    module.add_function(wrap_pyfunction!(manifold_metric_tensor, module)?)?;
    module.add_function(wrap_pyfunction!(manifold_dimension, module)?)?;
    module.add_function(wrap_pyfunction!(manifold_ambient_dimension, module)?)?;
    module.add_function(wrap_pyfunction!(sphere_frechet_mean, module)?)?;
    module.add_function(wrap_pyfunction!(response_geometry_closure, module)?)?;
    module.add_function(wrap_pyfunction!(response_geometry_clr, module)?)?;
    module.add_function(wrap_pyfunction!(response_geometry_alr, module)?)?;
    module.add_function(wrap_pyfunction!(response_geometry_inverse_alr, module)?)?;
    module.add_function(wrap_pyfunction!(
        response_geometry_simplex_frechet_mean,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(poincare_distance_batch, module)?)?;
    module.add_function(wrap_pyfunction!(poincare_exp_map_batch, module)?)?;
    module.add_function(wrap_pyfunction!(poincare_log_map_batch, module)?)?;
    module.add_function(wrap_pyfunction!(poincare_project_into_ball_batch, module)?)?;
    module.add_function(wrap_pyfunction!(poincare_metric_tensor_batch, module)?)?;
    module.add_function(wrap_pyfunction!(response_geometry_simplex_log_map, module)?)?;
    module.add_function(wrap_pyfunction!(response_geometry_simplex_exp_map, module)?)?;
    module.add_function(wrap_pyfunction!(response_geometry_sphere_log_map, module)?)?;
    module.add_function(wrap_pyfunction!(response_geometry_sphere_exp_map, module)?)?;
    module.add_function(wrap_pyfunction!(response_geometry_log_map, module)?)?;
    module.add_function(wrap_pyfunction!(response_geometry_exp_map, module)?)?;
    module.add_function(wrap_pyfunction!(response_geometry_fit_curvature, module)?)?;
    module.add_function(wrap_pyfunction!(sinkhorn_circular_cost, module)?)?;
    module.add_function(wrap_pyfunction!(sinkhorn_euclidean_cost, module)?)?;
    module.add_function(wrap_pyfunction!(sinkhorn_geodesic_sphere_cost, module)?)?;
    module.add_function(wrap_pyfunction!(sinkhorn_barycenter_forward, module)?)?;
    module.add_function(wrap_pyfunction!(sinkhorn_barycenter_vjp, module)?)?;
    module.add_function(wrap_pyfunction!(
        response_geometry_normalize_fisher_rao,
        module
    )?)?;
    inference_instruments::register(module)?;
    crate::joint_event_ffi::register(module)?;
    crate::event_history_ffi::register(module)?;
    module.add_function(wrap_pyfunction!(gaussian_reml_fit_latent_backward, module)?)?;
    module.add_function(wrap_pyfunction!(glm_reml_fit_latent, module)?)?;
    module.add_function(wrap_pyfunction!(glm_reml_fit_latent_backward, module)?)?;
    module.add_function(wrap_pyfunction!(posterior_predict_table, module)?)?;
    module.add_function(wrap_pyfunction!(posterior_predict_bands_table, module)?)?;
    module.add_function(wrap_pyfunction!(posterior_draw_bands, module)?)?;
    module.add_function(wrap_pyfunction!(posterior_credible_interval, module)?)?;
    module.add_function(wrap_pyfunction!(curvature_inference_json, module)?)?;
    module.add_function(wrap_pyfunction!(smooth_term_lr_inference_json, module)?)?;
    module.add_function(wrap_pyfunction!(basis_adequacy_json, module)?)?;
    module.add_function(wrap_pyfunction!(model_debiased_functional_json, module)?)?;
    module.add_function(wrap_pyfunction!(summary_payload_from_model, module)?)?;
    module.add_function(wrap_pyfunction!(smoothing_parameters_from_model, module)?)?;
    module.add_function(wrap_pyfunction!(model_group_metadata, module)?)?;
    module.add_function(wrap_pyfunction!(model_deployment_extensions, module)?)?;
    module.add_function(wrap_pyfunction!(summary_repr, module)?)?;
    module.add_function(wrap_pyfunction!(summary_html, module)?)?;
    module.add_function(wrap_pyfunction!(coefficient_state_json, module)?)?;
    module.add_function(wrap_pyfunction!(term_blocks_for_model, module)?)?;
    module.add_function(wrap_pyfunction!(model_partial_effect, module)?)?;
    module.add_function(wrap_pyfunction!(model_variance_share, module)?)?;
    module.add_function(wrap_pyfunction!(difference_smooth_rows, module)?)?;
    module.add_function(wrap_pyfunction!(
        cross_fit_shared_precision_groups_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(check_payload_from_model, module)?)?;
    module.add_function(wrap_pyfunction!(report_html, module)?)?;
    module.add_function(wrap_pyfunction!(diagnostics_from_predictions, module)?)?;
    module.add_function(wrap_pyfunction!(auc_from_predictions, module)?)?;
    module.add_function(wrap_pyfunction!(brier_from_predictions, module)?)?;
    module.add_function(wrap_pyfunction!(log_loss_from_predictions, module)?)?;
    module.add_function(wrap_pyfunction!(nagelkerke_r2_from_predictions, module)?)?;
    module.add_function(wrap_pyfunction!(
        gaussian_log_loss_from_predictions,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        gaussian_prediction_scores_from_predictions,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(classification_metrics, module)?)?;
    module.add_function(wrap_pyfunction!(survival_concordance, module)?)?;
    module.add_function(wrap_pyfunction!(survival_score_grid_from_times, module)?)?;
    module.add_function(wrap_pyfunction!(survival_null_curve_from_train, module)?)?;
    module.add_function(wrap_pyfunction!(
        survival_lifted_metrics_from_predictions,
        module
    )?)?;
    // LatentCoord input-location derivative helpers (one per basis kind).
    // The Duchon descriptor differentiates the *built* design (kernel-nullspace
    // projection + polynomial columns + amplification) via `duchon_basis_with_jets`,
    // not the raw centerwise radial kernel, so no Duchon raw-radial FFI is
    // registered here. The Matérn descriptor has no nullspace projection /
    // polynomial tail, so its input-location jet and Hessian are the full
    // metric-aware kernel derivatives (anisotropy threaded through, matching the
    // forward design exactly — issue #437); the assembly lives in Rust, Python
    // only contracts the returned tensors with upstream gradients.
    module.add_function(wrap_pyfunction!(matern_input_location_first_jet, module)?)?;
    module.add_function(wrap_pyfunction!(matern_input_location_hessian, module)?)?;
    module.add_function(wrap_pyfunction!(diagnostics_aux_richness, module)?)?;
    module.add_function(wrap_pyfunction!(diagnostics_jacobian_sparsity, module)?)?;
    module.add_function(wrap_pyfunction!(
        diagnostics_anchor_consistency_report,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(diagnostics_concat_decoder_blocks, module)?)?;
    Ok(())
}

/// iVAE auxiliary-richness metrics (Khemakhem et al. 2020 Theorem 1).
///
/// Returns a dict with keys:
/// `aux_observed` (bool), `n_nonfinite_aux` (int), `aux_dim` (int),
/// `latent_dim` (int), `n_rows` (int), `constant_columns` (list[int]),
/// `aux_is_discrete` (bool), `n_distinct_levels` (int),
/// `jacobian_rank` (int), `jacobian_rank_estimated` (bool).
#[pyfunction(signature = (aux, latents))]
fn diagnostics_aux_richness<'py>(
    py: Python<'py>,
    aux: PyReadonlyArray2<'py, f64>,
    latents: PyReadonlyArray2<'py, f64>,
) -> PyResult<Py<PyDict>> {
    let m = gam::identifiability::kernel::aux_richness_metrics(aux.as_array(), latents.as_array());
    let dict = PyDict::new(py);
    dict.set_item("aux_observed", m.aux_observed)?;
    dict.set_item("n_nonfinite_aux", m.n_nonfinite_aux)?;
    dict.set_item("aux_dim", m.aux_dim)?;
    dict.set_item("latent_dim", m.latent_dim)?;
    dict.set_item("n_rows", m.n_rows)?;
    dict.set_item("constant_columns", m.constant_columns)?;
    dict.set_item("aux_is_discrete", m.aux_is_discrete)?;
    dict.set_item("n_distinct_levels", m.n_distinct_levels)?;
    // Map usize::MAX sentinel to Python None when rank not estimated.
    if m.jacobian_rank_estimated {
        dict.set_item("jacobian_rank", m.jacobian_rank)?;
    } else {
        dict.set_item("jacobian_rank", py.None())?;
    }
    dict.set_item("jacobian_rank_estimated", m.jacobian_rank_estimated)?;
    Ok(dict.unbind())
}

/// Decoder-Jacobian sparsity metrics (Hyvarinen-Morioka 2017; Lachapelle 2024).
///
/// `jacobians_flat` has shape `(n_samples * P, latent_dim)`. Returns a dict
/// with keys: `n_samples`, `p_features`, `latent_dim`, `mean_sparsity`,
/// `max_abs`, `ranks` (list[int] of length n_samples).
#[pyfunction(signature = (jacobians_flat, n_samples, zero_threshold))]
fn diagnostics_jacobian_sparsity<'py>(
    py: Python<'py>,
    jacobians_flat: PyReadonlyArray2<'py, f64>,
    n_samples: usize,
    zero_threshold: f64,
) -> PyResult<Py<PyDict>> {
    if n_samples == 0 {
        return Err(py_value_error(
            "diagnostics_jacobian_sparsity: n_samples must be >= 1".into(),
        ));
    }
    let (rows, _) = jacobians_flat.as_array().dim();
    if rows % n_samples != 0 {
        return Err(py_value_error(format!(
            "diagnostics_jacobian_sparsity: rows {} not divisible by n_samples {}",
            rows, n_samples
        )));
    }
    let m = gam::identifiability::kernel::jacobian_sparsity_metrics(
        jacobians_flat.as_array(),
        n_samples,
        zero_threshold,
    )
    .map_err(PyValueError::new_err)?;
    let dict = PyDict::new(py);
    dict.set_item("n_samples", m.n_samples)?;
    dict.set_item("p_features", m.p_features)?;
    dict.set_item("latent_dim", m.latent_dim)?;
    dict.set_item("mean_sparsity", m.mean_sparsity)?;
    dict.set_item("max_abs", m.max_abs)?;
    dict.set_item("ranks", m.ranks)?;
    Ok(dict.unbind())
}

/// Full anchor-consistency identifiability verdict for an assignment matrix.
///
/// Marshals `gam::identifiability::kernel::anchor_consistency_report` — the
/// single core implementation of the pass/fail logic — into a dict with keys
/// `preconditions` (dict[str, bool]), `violations` (list[str]),
/// `recommendations` (list[str]), `anchor_dominance`, and `details`
/// (`n_samples`, `K`, `n_anchors`, `anchor_fraction`, `anchors_per_atom`,
/// `uncovered_atoms`).
#[pyfunction(signature = (assignments, anchor_dominance=None))]
fn diagnostics_anchor_consistency_report<'py>(
    py: Python<'py>,
    assignments: PyReadonlyArray2<'py, f64>,
    anchor_dominance: Option<f64>,
) -> PyResult<Py<PyDict>> {
    let report = gam::identifiability::kernel::anchor_consistency_report(
        assignments.as_array(),
        anchor_dominance,
    )
    .map_err(py_value_error)?;
    let preconditions = PyDict::new(py);
    preconditions.set_item(
        "enough_anchors_total",
        report.preconditions.enough_anchors_total,
    )?;
    preconditions.set_item(
        "anchors_cover_all_atoms",
        report.preconditions.anchors_cover_all_atoms,
    )?;
    let details = PyDict::new(py);
    details.set_item("n_samples", report.metrics.n_rows)?;
    details.set_item("K", report.metrics.n_atoms)?;
    details.set_item("n_anchors", report.metrics.n_anchors)?;
    details.set_item("anchor_fraction", report.anchor_fraction)?;
    details.set_item("anchors_per_atom", report.metrics.anchors_per_atom.clone())?;
    details.set_item("uncovered_atoms", report.uncovered_atoms.clone())?;
    details.set_item("anchor_dominance", report.anchor_dominance)?;
    let dict = PyDict::new(py);
    dict.set_item("preconditions", preconditions)?;
    dict.set_item("violations", report.violations.clone())?;
    dict.set_item("recommendations", report.recommendations.clone())?;
    dict.set_item("anchor_dominance", report.anchor_dominance)?;
    dict.set_item("details", details)?;
    Ok(dict.unbind())
}

/// Concatenate a list of `(basis_size_k, P)` per-atom decoder blocks into a
/// single `(P, sum_k basis_size_k)` Jacobian matrix. Saves a numpy
/// concatenation in the Python diagnostics dispatcher.
#[pyfunction(signature = (blocks))]
fn diagnostics_concat_decoder_blocks<'py>(
    py: Python<'py>,
    blocks: Vec<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Py<PyArray2<f64>>> {
    let views: Vec<_> = blocks.iter().map(|b| b.as_array()).collect();
    let out =
        gam::identifiability::kernel::concat_decoder_blocks(&views).map_err(py_value_error)?;
    Ok(out.into_pyarray(py).unbind())
}

fn inject_scalar_fisher_rao_weight(
    dataset: &mut EncodedDataset,
    fit_config: &mut FitConfig,
    fisher_rao_w: ArrayView3<'_, f64>,
) -> Result<(), String> {
    let n = dataset.values.nrows();
    if fisher_rao_w.shape() != [n, 1, 1] {
        return Err(format!(
            "fit_table fisher_rao_w requires scalar blocks of shape ({n}, 1, 1); got {:?}",
            fisher_rao_w.shape()
        ));
    }
    let weight_name = "__gamfit_fisher_rao_weight".to_string();
    if dataset.headers.iter().any(|name| name == &weight_name) {
        return Err(format!(
            "reserved fisher_rao_w column already exists: {weight_name}"
        ));
    }
    let col_map = dataset.column_map();
    let base_weight_col = fit_config
        .weight_column
        .as_ref()
        .map(|name| {
            col_map
                .get(name)
                .copied()
                .ok_or_else(|| format!("weights column {name:?} is not present"))
        })
        .transpose()?;
    let mut combined = Array1::<f64>::zeros(n);
    for row in 0..n {
        let mut value = fisher_rao_w[[row, 0, 0]];
        if let Some(col) = base_weight_col {
            value *= dataset.values[[row, col]];
        }
        if !(value.is_finite() && value >= 0.0) {
            return Err(format!(
                "fisher_rao_w scalar row {row} produced invalid non-negative weight {value}"
            ));
        }
        combined[row] = value;
    }
    let old_cols = dataset.values.ncols();
    let mut values = Array2::<f64>::zeros((n, old_cols + 1));
    values.slice_mut(s![.., ..old_cols]).assign(&dataset.values);
    values.column_mut(old_cols).assign(&combined);
    dataset.values = values;
    dataset.headers.push(weight_name.clone());
    dataset.schema.columns.push(SchemaColumn {
        name: weight_name.clone(),
        kind: ColumnKindTag::Continuous,
        levels: Vec::new(),
    });
    dataset.column_kinds.push(ColumnKindTag::Continuous);
    fit_config.weight_column = Some(weight_name);
    Ok(())
}

fn fit_dataset_impl(
    mut dataset: EncodedDataset,
    formula: String,
    config_json: Option<&str>,
    fisher_rao_w: Option<ArrayView3<'_, f64>>,
    warm_start_model: Option<&[u8]>,
) -> Result<Vec<u8>, WorkflowError> {
    // Solver progress (`[OUTER step]`, …) reaches Python as `debug` records on
    // the `gamfit` logger (`ffi::python_log`).
    let mut fit_config = parse_fit_config(config_json)?;
    if let Some(w) = fisher_rao_w {
        inject_scalar_fisher_rao_weight(&mut dataset, &mut fit_config, w)?;
    }
    // `warm_start_from` (gam#3002): the saved model's certified outer point,
    // resolved against exactly the data and request this fit runs on.
    if let Some(model_bytes) = warm_start_model {
        let prior = load_model_impl(model_bytes).map_err(String::from)?;
        fit_config.warm_start = Some(gam::families::fit_orchestration::resolve_warm_start(
            prior.payload(),
            &formula,
            &dataset,
            &fit_config,
        )?);
    }
    let payload = gam::inference::model_payload_builders::fit_formula_to_payload(
        formula,
        &dataset,
        &fit_config,
    )?;
    let model = FittedModel::from_payload(payload);
    // A fitted model the engine cannot serialize breaks its own persistence
    // contract; it is not a solver failure of the fit (#2937).
    model.to_saved_bytes().map_err(|err| {
        gam::families::fit_orchestration::WorkflowError::Fit(
            gam::families::fit_orchestration::FitFailure::raised(
                gam::FailureCategory::Invariant,
                format!("failed to serialize model: {err}"),
            ),
        )
    })
}

/// A saved model's bytes, parsed and validated, or the typed refusal that says
/// why they are not a model this binary can read (gam#3008). Callers raise it
/// through `saved_model_error_to_pyerr`, as the class of its category.
fn load_model_impl(
    model_bytes: &[u8],
) -> Result<FittedModel, gam::inference::model::FittedModelError> {
    FittedModel::from_saved_bytes(model_bytes)
}

fn extend_model_with_group_impl(
    model: &FittedModel,
    request_json: &str,
) -> Result<Vec<u8>, String> {
    let mut model = model.clone();
    // Refuse non-standard model classes here rather than leaning on the core
    // guard, so the Python error keeps naming the fine-grained saved-family
    // label (`competing risks survival`, `latent binary`, …) that only the FFI
    // layer's `prediction_model_class_label` reconstructs.
    if !matches!(model.predict_model_class(), PredictModelClass::Standard) {
        return Err(format!(
            "extend_with_group currently supports standard GAM models only; got '{}'",
            prediction_model_class_label(&model)
        ));
    }
    let request: ExtendGroupRequest = serde_json::from_str(request_json)
        .map_err(|err| format!("failed to parse extend_with_group request: {err}"))?;
    // The mutation, its guards and the two save-time validations live in
    // gam-models so the CLI and Rust library callers reach the same capability
    // (SPEC rule 9); this boundary only speaks JSON.
    model.extend_with_group(request)?;
    model
        .to_saved_bytes()
        .map_err(|err| format!("failed to serialize extended model: {err}"))
}

fn validate_formula_dataset_json_impl(
    mut dataset: EncodedDataset,
    formula: String,
    config_json: Option<&str>,
) -> Result<String, String> {
    let mut fit_config = parse_fit_config(config_json)?;
    if fit_config.ctn_stage1.is_some() || fit_config.frozen_ctn.is_some() {
        (dataset, fit_config) =
            gam::inference::ctn::structural_inputs(&formula, &dataset, &fit_config)?;
    }
    // Structural-only: validate must NOT fit. The survival baseline-θ resolution
    // (a real BFGS-over-`fit_model` inner fit for location-scale / latent modes)
    // is skipped, so a non-converging baseline fit can no longer surface as a
    // validation error. Metadata (family / model_class / schema) is
    // unchanged by the baseline-θ optimization, so the payload is identical.
    let materialized = materialize_structural(&formula, &dataset, &fit_config)?;
    let (family_name, model_class) = request_metadata(&materialized.request);
    let response_column = response_column_name(&formula);
    let payload = ValidationPayload {
        formula,
        family_name: family_name.to_string(),
        model_class: model_class.to_string(),
        response_column,
        columns: dataset.headers.clone(),
        n_rows: dataset.values.nrows(),
        n_columns: dataset.values.ncols(),
    };
    serde_json::to_string(&payload)
        .map_err(|err| format!("failed to serialize validation payload: {err}"))
}

fn predict_encoded_table_impl(
    model: &FittedModel,
    source: EncodedDataset,
    mut options: PyPredictOptions,
) -> Result<TablePrediction, PredictError> {
    let model_class = model.predict_model_class();
    // A survival prediction evaluates every row at the caller's own times when it
    // supplies them (a study reads each row's own follow-up window, not the
    // whole training range) and at the model's default grid otherwise.
    options.time_grid = match options.time_grid {
        None => default_survival_time_grid_from_model(model, &source).map_err(PredictError::Other)?,
        Some(times) => {
            if !matches!(model_class, PredictModelClass::Survival) {
                return Err(PredictError::Other(
                    "time_grid applies to survival models only".to_string(),
                ));
            }
            if times.is_empty() || times.iter().any(|t| !t.is_finite()) {
                return Err(PredictError::Other(
                    "time_grid needs at least one finite time".to_string(),
                ));
            }
            Some(times)
        }
    };
    let dataset =
        dataset_with_model_schema_from_encoded(model, &source)?;
    let table_options = options.for_table();
    match &options.time_grid {
        Some(times) => gam_predict::predict_survival_surfaces(model, &dataset, &table_options, times)
            .map(|surfaces| TablePrediction::Survival { surfaces, level: options.interval }),
        None => gam_predict::predict_table(model, &dataset, &table_options)
            .map(TablePrediction::Point),
    }
    .map_err(PredictError::Other)
}

fn predict_array_impl(
    model: &FittedModel,
    x: ArrayView2<'_, f64>,
    options: &PyPredictOptions,
) -> Result<Array2<f64>, String> {
    let model_class = model.predict_model_class();
    let dataset = dataset_from_x_array_with_model_schema(&model, x)?;
    if matches!(model_class, PredictModelClass::Survival) {
        return Err("predict_array does not support survival prediction payloads".to_string());
    }
    let prediction = gam_predict::predict_table(model, &dataset, &options.for_table())?;
    // Without an interval the array is the point alone (#1537): one column, or one curve per level of
    // a joint expectile fit.
    let points = match model.expectile_curve_columns() {
        Some(curves) => Some(curves),
        None if options.interval.is_none() => Some(vec![model_class.point_column().to_string()]),
        None => None,
    };
    let columns: Vec<&[f64]> = match &points {
        Some(names) => names
            .iter()
            .map(|name| {
                prediction
                    .column(name)
                    .ok_or_else(|| format!("predict_array: the prediction has no column `{name}`"))
            })
            .collect::<Result<_, _>>()?,
        None => prediction
            .columns
            .iter()
            .map(|(_, values)| values.as_slice())
            .collect(),
    };
    Ok(Array2::from_shape_fn(
        (dataset.values.nrows(), columns.len()),
        |(row, column)| columns[column][row],
    ))
}

fn predict_encoded_table_conformal_impl(
    model: &FittedModel,
    source: EncodedDataset,
    calibration_source: EncodedDataset,
    conformal_level: f64,
    covariance_mode: Option<gam_predict::InferenceCovarianceMode>,
    observation_interval: bool,
) -> Result<gam_predict::Prediction, String> {
    gam_predict::conformal_routes::split_conformal_prediction(
        model,
        &dataset_with_model_schema_from_encoded(model, &source)?,
        &dataset_with_model_schema_from_encoded(model, &calibration_source)?,
        &gam_predict::PredictOptions {
            level: Some(conformal_level),
            covariance_mode,
            observation_interval,
            ..Default::default()
        },
    )
}

/// A full-conformal predict failure: a schema or input rejection of either
/// table, or a conformal-route refusal or numerical failure, each kept typed
/// until it is mapped to its Python class.
enum FullConformalPredictError {
    Predict(PredictError),
    Conformal(gam_predict::conformal_routes::FullConformalError),
}

fn predict_encoded_table_full_conformal_impl(
    model: &FittedModel,
    source: EncodedDataset,
    training_source: EncodedDataset,
    conformal_level: f64,
) -> Result<gam_predict::Prediction, FullConformalPredictError> {
    let on_schema = |source: &EncodedDataset| {
        dataset_with_model_schema_from_encoded(model, source)
            .map_err(FullConformalPredictError::Predict)
    };
    gam_predict::conformal_routes::full_conformal_prediction(
        model,
        &on_schema(&source)?,
        &on_schema(&training_source)?,
        &gam_predict::PredictOptions {
            level: Some(conformal_level),
            ..Default::default()
        },
    )
    .map_err(FullConformalPredictError::Conformal)
}

/// Full-conformal prediction intervals — no held-out calibration fold required
/// (#1098 / #942 Layers 1 and 3).
///
/// Routes `predict(interval='conformal', training_data=...)` to a certified
/// full-conformal set: the saved model carries only the frozen `p x p` penalty
/// `Sλ`, and the labeled `(training_headers, training_rows)` — which must
/// contain the response column — supply the design and responses the set
/// augments. Gaussian-identity, Bernoulli-logit, Poisson-log,
/// negative-binomial-log and Gamma-log standard models are supported, with or
/// without an offset. A Gaussian row's set is that of the fit that re-selects
/// the smoothing strength by REML on the augmented rows, which carries the
/// distribution-free finite-sample ≥`conformal_level` marginal-coverage
/// theorem under the symmetry assumptions below. A one-strength Bernoulli row
/// re-selects that strength by augmented LAML for each label, propagating a
/// failed selection. Other GLM rows use the certified augmented refit at the frozen
/// penalty. The returned `conformal_certificate` column is `0` (exact_frozen:
/// representable-f64 membership for the stored affine coefficients), `1`
/// (honest_refit enclosure), or `2` (conservative_frozen enclosure), with
/// negative refusal codes otherwise. Layer-1 coordinates do not claim exact
/// real-valued roots; endpoint flags define membership at their f64 values.
/// Coverage statements require exchangeability and a symmetric fixed basis
/// and penalty construction. Returns
/// the same column payload as `predict_table` plus `conformal_set_components`
/// and that column.
///
/// Raises `InvalidConfigurationError` for ineligible models (prior weights —
/// pointing to split conformal with `calibration=` — unsupported family,
/// scan-routed, …) and `PredictionError` for a numerical failure.
#[pyfunction(signature = (model, headers, rows, training_headers, training_rows, conformal_level=0.9))]
fn predict_table_full_conformal(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    headers: Vec<String>,
    rows: PyRef<'_, PyEncodedTable>,
    training_headers: Vec<String>,
    training_rows: PyRef<'_, PyEncodedTable>,
    conformal_level: f64,
) -> PyResult<PyObject> {
    use gam_predict::conformal_routes::FullConformalError;
    let model = Arc::clone(&model.model);
    rows.require_headers(&headers).map_err(py_value_error)?;
    training_rows
        .require_headers(&training_headers)
        .map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    let training = training_rows.dataset.clone();
    let predicting = Arc::clone(&model);
    let prediction = detach_typed_py_result(
        py,
        "predict_table_full_conformal",
        move || {
            predict_encoded_table_full_conformal_impl(&predicting, dataset, training, conformal_level)
        },
        |_, err| match err {
            FullConformalPredictError::Predict(err) => predict_error_to_pyerr(err),
            FullConformalPredictError::Conformal(
                err @ (FullConformalError::PriorWeights { .. } | FullConformalError::Unsupported(_)),
            ) => InvalidConfigurationError::new_err(err.to_string()),
            FullConformalPredictError::Conformal(FullConformalError::Failed(msg)) => {
                PredictionError::new_err(msg)
            }
        },
    )?;
    prediction_into_py(py, &model, prediction)
}

/// Rows `draw_start..draw_start + n_draws` of the saved model's stream of synthetic responses at the
/// table's rows. Every draw has its own seeded generator, so a caller may cut the stream anywhere.
#[pyfunction]
fn generative_replicates(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    headers: Vec<String>,
    rows: PyRef<'_, PyEncodedTable>,
    draw_start: usize,
    n_draws: usize,
    seed: u64,
) -> PyResult<PyObject> {
    let model = Arc::clone(&model.model);
    rows.require_headers(&headers).map_err(py_value_error)?;
    let source = rows.dataset.clone();
    let draws = py.detach_on_pool(|| -> Result<ndarray::Array2<f64>, String> {
        let dataset = dataset_with_model_schema_from_encoded(&model, &source)?;
        let spec = gam_predict::generative_spec_for_saved_model(&model, &dataset)?;
        gam::inference::generative::sampleobservation_seeded_replicates(
            &spec, draw_start, n_draws, seed,
        )
        .map_err(|error| error.to_string())
    });
    let draws = draws.map_err(|error| py_value_error(format!("generative_replicates: {error}")))?;
    Ok(draws.into_pyarray(py).into_any().unbind())
}

/// A table prediction as the library returned it.
enum TablePrediction {
    Point(gam_predict::Prediction),
    Survival {
        surfaces: gam_predict::SurvivalSurfaces,
        level: Option<f64>,
    },
}

impl TablePrediction {
    fn into_py(self, py: Python<'_>, model: &FittedModel) -> PyResult<PyObject> {
        match self {
            Self::Point(prediction) => prediction_into_py(py, model, prediction),
            Self::Survival { surfaces, level } => {
                survival_surfaces_into_py(py, &prediction_model_class_label(model), surfaces, level)
            }
        }
    }
}

/// Whether the model predicts the probability of each row's own window, and so has no surfaces over
/// a time grid.
fn predicts_own_window(model: &FittedModel) -> bool {
    matches!(
        model.payload().family_state,
        FittedFamily::LatentSurvival { .. } | FittedFamily::LatentBinary { .. }
    )
}

/// Hands a prediction to Python: the facts its shaper reads off the model, the provenance that is
/// set, and `columns` as an insertion-ordered dict of float64 arrays moved without a copy.
fn prediction_into_py(
    py: Python<'_>,
    model: &FittedModel,
    prediction: gam_predict::Prediction,
) -> PyResult<PyObject> {
    let out = PyDict::new(py);
    out.set_item("model_class", prediction_model_class_label(model))?;
    out.set_item("point_column", model.prediction_point_column())?;
    if let Some(curves) = model.expectile_curve_columns() {
        out.set_item("point_columns", curves)?;
    }
    out.set_item("family", family_link_kind(&model_likelihood_spec(model)))?;
    for (key, value) in [
        ("interval_method", prediction.interval_method.as_deref()),
        (
            "covariance_source",
            prediction.uncertainty_covariance.map(|mode| mode.as_str()),
        ),
        (
            "point_covariance_source",
            prediction.point_covariance.map(|mode| mode.as_str()),
        ),
        ("point_covariance_note", prediction.point_note.as_deref()),
    ] {
        if let Some(value) = value {
            out.set_item(key, value)?;
        }
    }
    let columns = PyDict::new(py);
    for (name, values) in prediction.columns {
        columns.set_item(name, values.into_pyarray(py))?;
    }
    out.set_item("columns", columns)?;
    Ok(out.into_any().unbind())
}

fn resolve_nuts_config(
    model: &FittedModel,
    samples: Option<usize>,
    seed: Option<u64>,
) -> NutsConfig {
    // Mirror the CLI's adaptive sizing: NUTS draws needed grow with the
    // coefficient count, so we anchor on the saved beta length.
    let n_base_params = model
        .fit_result
        .as_ref()
        .map(|fr| fr.beta.len())
        .unwrap_or(0);
    let adaptive = NutsConfig::for_dimension(n_base_params);
    NutsConfig {
        n_samples: samples.unwrap_or(adaptive.n_samples),
        seed: seed.unwrap_or(adaptive.seed),
        ..adaptive
    }
}

struct DenseAffineDesign {
    offset: Array1<f64>,
    matrix: Array2<f64>,
    coefficients: Array1<f64>,
    coefficient_frame: &'static str,
    coefficient_start: usize,
    coefficient_stop: usize,
    covariance_conditional: Option<Array2<f64>>,
    covariance_smoothing_corrected: Option<Array2<f64>>,
    covariance_frequentist: Option<Array2<f64>>,
    /// `∂η/∂β` when it differs from `matrix`. `None` means the fitted predictor
    /// is linear in its coefficients, so the value operator IS the derivative
    /// and the Python surface binds the one array under both names rather than
    /// shipping a duplicate `n x p` buffer.
    eta_gradient: Option<Array2<f64>>,
}

fn affine_design_for_dataset(
    model: &FittedModel,
    dataset: EncodedDataset,
) -> Result<DenseAffineDesign, String> {
    let affine = gam_predict::model_frame::affine_design_for_model_frame(model, &dataset)?;
    let matrix = affine
        .matrix
        .try_to_dense_by_chunks("public affine prediction design")?;
    let eta_gradient = match &affine.eta_gradient {
        gam_predict::AffineEtaGradient::Design => None,
        gam_predict::AffineEtaGradient::Distinct(gradient) => {
            Some(gradient.try_to_dense_by_chunks("public affine prediction eta gradient")?)
        }
    };
    Ok(DenseAffineDesign {
        offset: affine.offset,
        matrix,
        coefficients: affine.coefficients,
        coefficient_frame: affine.coefficient_frame.name(),
        coefficient_start: affine.coefficient_range.start,
        coefficient_stop: affine.coefficient_range.end,
        covariance_conditional: affine.covariances.conditional,
        covariance_smoothing_corrected: affine.covariances.smoothing_corrected,
        covariance_frequentist: affine.covariances.frequentist,
        eta_gradient,
    })
}

fn affine_design_encoded_table_impl(
    model: &FittedModel,
    source: EncodedDataset,
) -> Result<DenseAffineDesign, String> {
    let dataset = dataset_with_model_schema_from_encoded(&model, &source)?;
    affine_design_for_dataset(&model, dataset)
}

fn affine_design_array_impl(
    model: &FittedModel,
    x: ArrayView2<'_, f64>,
) -> Result<DenseAffineDesign, String> {
    let dataset = dataset_from_x_array_with_model_schema(&model, x)?;
    affine_design_for_dataset(&model, dataset)
}

/// Per-term variance share for each non-intercept term block (or the single
/// `term` when supplied), evaluated by
/// `gam_predict::term_diagnostics::term_variance_shares` on the model's
/// mean-block design at the caller's grid rows.
fn model_variance_share_encoded_impl(
    model: &FittedModel,
    source: EncodedDataset,
    term: Option<String>,
) -> Result<Vec<(String, f64)>, String> {
    let dataset = dataset_with_model_schema_from_encoded(&model, &source)?;
    let x = gam_predict::partial_effect::standard_mean_design(&model, dataset)?;
    let fit = gam::families::survival::predict::saved_fit_result(model)?;
    let selected: Vec<(String, std::ops::Range<usize>)> = term_blocks_for_model_impl(model)?
        .into_iter()
        .filter(|(name, kind, _, _)| {
            kind.as_str() != "intercept" && term.as_deref().is_none_or(|t| name.as_str() == t)
        })
        .map(|(name, _, start, end)| (name, start..end))
        .collect();
    gam_predict::term_diagnostics::term_variance_shares(x.view(), fit.beta.view(), &selected)
}

/// A term's partial effect with pointwise and simultaneous bands at `level`,
/// from `gam_predict::partial_effect::partial_effect` — the function the CLI's
/// `partial-effect` command also reads.
#[pyfunction]
fn model_partial_effect<'py>(
    py: Python<'py>,
    model: PyRef<'_, PyFittedModel>,
    term: String,
    grid: Option<PyReadonlyArray2<'py, f64>>,
    n_points: usize,
    level: f64,
) -> PyResult<Py<PyDict>> {
    let model = Arc::clone(&model.model);
    use gam::inference::partial_dependence::PartialDependenceGrid;
    let grid = match grid {
        Some(points) => PartialDependenceGrid::Explicit(points.as_array().to_owned()),
        None => PartialDependenceGrid::TrainingRange { n_points },
    };
    let effect = detach_py_result(py, "model_partial_effect", move || {
        gam_predict::partial_effect::partial_effect(&model, &term, grid, level)
    })?;
    let record = effect.record();
    let out = PyDict::new(py);
    out.set_item("term", record.term)?;
    out.set_item("grid", effect.table.grid.into_pyarray(py))?;
    out.set_item("axes", record.axes)?;
    let axis_levels = PyList::empty(py);
    for levels in record.axis_levels {
        match levels {
            Some(levels) => {
                let entry = PyDict::new(py);
                entry.set_item("values", levels.values)?;
                entry.set_item("labels", levels.labels)?;
                axis_levels.append(entry)?;
            }
            None => axis_levels.append(py.None())?,
        }
    }
    out.set_item("axis_levels", axis_levels)?;
    out.set_item("axis_values", record.axis_values)?;
    let bands = effect.bands;
    out.set_item("fit", bands.fit.into_pyarray(py))?;
    out.set_item("se", bands.se.into_pyarray(py))?;
    out.set_item("lower", bands.lower.into_pyarray(py))?;
    out.set_item("upper", bands.upper.into_pyarray(py))?;
    out.set_item(
        "simultaneous_lower",
        bands.simultaneous_lower.into_pyarray(py),
    )?;
    out.set_item(
        "simultaneous_upper",
        bands.simultaneous_upper.into_pyarray(py),
    )?;
    out.set_item("level", record.level)?;
    out.set_item("pointwise_critical", record.pointwise_critical)?;
    out.set_item("simultaneous_critical", record.simultaneous_critical)?;
    out.set_item("simulations", record.simulations)?;
    out.set_item("seed", record.seed)?;
    out.set_item("covariance_source", record.covariance_source)?;
    out.set_item("scale", record.scale)?;
    out.set_item("quantity", record.quantity)?;
    out.set_item("contribution", record.contribution)?;
    let held = PyDict::new(py);
    for (column, value) in record.held {
        match value {
            gam_predict::partial_effect::PartialEffectCell::Level(label) => {
                held.set_item(column, label)?
            }
            gam_predict::partial_effect::PartialEffectCell::Number(number) => {
                held.set_item(column, number)?
            }
        }
    }
    out.set_item("held", held)?;
    Ok(out.unbind())
}

#[pyfunction(signature = (model, headers, rows, term = None))]
fn model_variance_share(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    headers: Vec<String>,
    rows: PyRef<'_, PyEncodedTable>,
    term: Option<String>,
) -> PyResult<Vec<(String, f64)>> {
    let model = Arc::clone(&model.model);
    rows.require_headers(&headers).map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    detach_py_result(py, "model_variance_share", move || {
        model_variance_share_encoded_impl(&model, dataset, term)
    })
}

fn posterior_credible_interval_impl(
    samples: Array2<f64>,
    level: f64,
) -> Result<Array2<f64>, String> {
    let (n_draws, n_coeffs) = samples.dim();
    let contiguous = samples
        .as_slice()
        .ok_or_else(|| "posterior samples must use contiguous row-major storage".to_string())?;
    let intervals =
        gam::inference::posterior::credible_interval(contiguous, n_draws, n_coeffs, level)?;
    Array2::from_shape_vec((n_coeffs, 2), intervals)
        .map_err(|err| format!("failed to shape posterior credible intervals: {err}"))
}

