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

#[pyfunction]
fn response_geometry_sphere_normalize_base<'py>(
    py: Python<'py>,
    base: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArray1<f64>>> {
    let owned = base.as_array().to_owned();
    let normalized = py.detach_on_pool(move || gam::geometry::response_geometry::normalize_sphere_base(owned.view()));
    let normalized = normalized.map_err(PyValueError::new_err)?;
    Ok(normalized.into_pyarray(py).unbind())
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
fn numerics_sigmoid_stable<'py>(
    py: Python<'py>,
    x: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Py<PyArrayDyn<f64>>> {
    let owned = x.as_array().to_owned();
    let out = py.detach_on_pool(move || owned.mapv(sigmoid_stable));
    Ok(out.into_pyarray(py).unbind())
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

#[pyclass(module = "gamfit._rust", name = "SparsityPenalty")]
struct SparsityPenalty {
    #[pyo3(get, set)]
    target: PyObject,
    #[pyo3(get, set)]
    kind: String,
    #[pyo3(get, set)]
    weight: PyObject,
    #[pyo3(get, set)]
    eps: f64,
    #[pyo3(get, set)]
    eps_weight: String,
}

#[pymethods]
impl SparsityPenalty {
    #[new]
    #[pyo3(signature = (kind = "smooth_l1".to_string(), weight = None, eps = 1.0e-3, eps_weight = "fixed".to_string(), *, target = None))]
    fn new(
        py: Python<'_>,
        kind: String,
        weight: Option<&Bound<'_, PyAny>>,
        eps: f64,
        eps_weight: String,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let weight = py_object_or_string_default(py, weight, "auto");
        let target = py_object_or_string_default(py, target, "t");
        validate_sparsity_weight(weight.bind(py), "SparsityPenalty")?;
        if !matches!(kind.as_str(), "smooth_l1" | "hoyer" | "log") {
            return Err(PyValueError::new_err(format!(
                "SparsityPenalty.kind must be one of 'smooth_l1' | 'hoyer' | 'log', got {kind:?}"
            )));
        }
        if kind == "hoyer" && eps_weight == "auto" {
            return Err(PyValueError::new_err(
                "SparsityPenalty(kind='hoyer'): Hoyer has no smoothing scale, so eps_weight='auto' is not meaningful.",
            ));
        }
        if eps <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "SparsityPenalty.eps must be > 0, got {eps}"
            )));
        }
        if !matches!(eps_weight.as_str(), "auto" | "fixed") {
            return Err(PyValueError::new_err(format!(
                "SparsityPenalty.eps_weight must be 'auto' or 'fixed', got {eps_weight:?}"
            )));
        }
        Ok(Self {
            target,
            kind,
            weight,
            eps,
            eps_weight,
        })
    }

    #[classattr]
    const KIND_TAG: &'static str = "sparsity";

    fn to_rust_descriptor(&self, py: Python<'_>) -> PyResult<PyObject> {
        let payload = PyDict::new(py);
        payload.set_item("kind", Self::KIND_TAG)?;
        payload.set_item("target", target_descriptor(py, self.target.bind(py))?)?;
        payload.set_item("sparsity_kind", &self.kind)?;
        payload.set_item("weight", self.weight.bind(py))?;
        payload.set_item("eps", self.eps)?;
        payload.set_item("eps_weight", &self.eps_weight)?;
        Ok(payload.into())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "SparsityPenalty(kind={}, weight={}, eps={}, eps_weight={}, target={})",
            self.kind.as_str(),
            py_repr(self.weight.bind(py))?,
            self.eps,
            self.eps_weight.as_str(),
            py_repr(self.target.bind(py))?,
        ))
    }
}

fn validate_sparsity_weight(weight: &Bound<'_, PyAny>, name: &str) -> PyResult<()> {
    if let Ok(value) = weight.extract::<String>() {
        if value == "auto" {
            return Ok(());
        }
        return Err(PyValueError::new_err(format!(
            "{name}.weight: only 'auto' is accepted as a string, got {value:?}"
        )));
    }
    if let Ok(value) = weight.extract::<f64>() {
        if value > 0.0 {
            return Ok(());
        }
        return Err(PyValueError::new_err(format!(
            "{name}.weight must be > 0, got {}",
            py_repr(weight)?
        )));
    }
    Err(PyTypeError::new_err(format!(
        "{name}.weight must be 'auto' or a positive float, got {}",
        weight.get_type().name()?
    )))
}

fn py_object_or_string_default(
    py: Python<'_>,
    value: Option<&Bound<'_, PyAny>>,
    default: &str,
) -> PyObject {
    match value {
        Some(value) => value.clone().unbind(),
        None => pyo3::types::PyString::new(py, default).into_any().unbind(),
    }
}

fn target_descriptor(py: Python<'_>, target: &Bound<'_, PyAny>) -> PyResult<PyObject> {
    if target.is_instance_of::<PyString>() || target.extract::<isize>().is_ok() {
        return Ok(target.clone().unbind());
    }
    if let Ok(name) = target.getattr("name") {
        return Ok(name.str()?.into_pyobject(py)?.unbind().into());
    }
    Err(PyTypeError::new_err(
        "analytic penalty target must be a latent block name, latent block index, or object exposing a 'name' attribute",
    ))
}

/// Eagerly validate that an analytic-penalty `target` keyword argument is well
/// formed at construction time, rather than deferring the check until
/// `to_rust_descriptor` is invoked. This lets users see configuration errors
/// at the moment they create the penalty object, with the offending class
/// named in the message so the source of the bad target is obvious.
fn validate_target_eager(
    py: Python<'_>,
    class_name: &str,
    target: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let Some(target) = target else {
        return Ok(());
    };
    if target.is_none() {
        return Ok(());
    }
    if target.is_instance_of::<PyString>() || target.extract::<isize>().is_ok() {
        return Ok(());
    }
    if let Ok(name) = target.getattr("name") {
        // Require that `.name` actually resolves to a string-coercible value.
        name.str()?.into_pyobject(py)?;
        return Ok(());
    }
    Err(PyTypeError::new_err(format!(
        "{class_name}.target must be a latent block name (str), index (int), or object exposing a 'name' attribute; got {}",
        target.get_type().name()?
    )))
}

fn py_repr(value: &Bound<'_, PyAny>) -> PyResult<String> {
    value.repr()?.extract()
}

#[pyclass(module = "gamfit._rust", name = "ARDPenalty")]
struct ARDPenalty {
    #[pyo3(get, set)]
    target: PyObject,
    #[pyo3(get, set)]
    weight: f64,
}

#[pymethods]
impl ARDPenalty {
    #[new]
    #[pyo3(signature = (weight = 1.0, *, target = None))]
    fn new(py: Python<'_>, weight: f64, target: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        validate_target_eager(py, "ARDPenalty", target)?;
        Ok(Self {
            target: py_object_or_string_default(py, target, "t"),
            weight,
        })
    }

    #[classattr]
    const KIND_TAG: &'static str = "ard";

    fn to_rust_descriptor(&self, py: Python<'_>) -> PyResult<PyObject> {
        let payload = PyDict::new(py);
        payload.set_item("kind", Self::KIND_TAG)?;
        payload.set_item("target", target_descriptor(py, self.target.bind(py))?)?;
        payload.set_item("weight", self.weight)?;
        Ok(payload.into())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "ARDPenalty(weight={}, target={})",
            self.weight,
            py_repr(self.target.bind(py))?,
        ))
    }
}

#[pyclass(module = "gamfit._rust", name = "TopKActivationPenalty")]
struct PyTopKActivationPenalty {
    #[pyo3(get, set)]
    target: PyObject,
    #[pyo3(get, set)]
    k: i64,
    #[pyo3(get, set)]
    weight: f64,
}

#[pymethods]
impl PyTopKActivationPenalty {
    #[new]
    #[pyo3(signature = (k, weight = 1.0, *, target = None))]
    fn new(
        py: Python<'_>,
        k: &Bound<'_, PyAny>,
        weight: f64,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let k = k.call_method0("__index__")?.extract::<i64>()?;
        if k <= 0 {
            return Err(PyValueError::new_err(format!(
                "TopKActivationPenalty.k must be > 0, got {k}"
            )));
        }
        if !(weight > 0.0) {
            return Err(PyValueError::new_err(format!(
                "TopKActivationPenalty.weight must be finite and > 0, got {weight}"
            )));
        }
        Ok(Self {
            target: py_object_or_string_default(py, target, "t"),
            k,
            weight,
        })
    }

    #[classattr]
    const KIND_TAG: &'static str = "topk_activation";

    fn to_rust_descriptor(&self, py: Python<'_>) -> PyResult<PyObject> {
        let payload = PyDict::new(py);
        payload.set_item("kind", Self::KIND_TAG)?;
        payload.set_item("target", target_descriptor(py, self.target.bind(py))?)?;
        payload.set_item("k", self.k)?;
        payload.set_item("weight", self.weight)?;
        Ok(payload.into())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "TopKActivationPenalty(k={}, weight={}, target={})",
            self.k,
            self.weight,
            py_repr(self.target.bind(py))?,
        ))
    }
}

#[pyclass(module = "gamfit._rust", name = "SmoothThresholdPenalty")]
struct SmoothThresholdPenalty {
    #[pyo3(get, set)]
    target: PyObject,
    #[pyo3(get, set)]
    thresholds: Vec<f64>,
    #[pyo3(get, set)]
    weight: f64,
    #[pyo3(get, set)]
    smoothing_eps: f64,
}

#[pymethods]
impl SmoothThresholdPenalty {
    #[new]
    #[pyo3(signature = (thresholds, weight = 1.0, smoothing_eps = 1.0e-3, *, target = None))]
    fn new(
        py: Python<'_>,
        thresholds: &Bound<'_, PyAny>,
        weight: f64,
        smoothing_eps: f64,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let numpy = py.import("numpy")?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("dtype", "float")?;
        let thresholds_array = numpy
            .call_method("asarray", (thresholds,), Some(&kwargs))?
            .call_method1("reshape", (-1,))?;
        let thresholds = thresholds_array
            .call_method0("tolist")?
            .extract::<Vec<f64>>()?;
        if thresholds.is_empty() {
            return Err(PyValueError::new_err(
                "SmoothThresholdPenalty.thresholds must be non-empty",
            ));
        }
        if thresholds
            .iter()
            .any(|threshold| !threshold.is_finite() || *threshold <= 0.0)
        {
            return Err(PyValueError::new_err(
                "SmoothThresholdPenalty.thresholds must be finite and > 0",
            ));
        }
        if !(weight > 0.0) {
            return Err(PyValueError::new_err(format!(
                "SmoothThresholdPenalty.weight must be finite and > 0, got {weight}"
            )));
        }
        if !(smoothing_eps > 0.0) {
            return Err(PyValueError::new_err(format!(
                "SmoothThresholdPenalty.smoothing_eps must be finite and > 0, got {smoothing_eps}"
            )));
        }
        Ok(Self {
            target: py_object_or_string_default(py, target, "t"),
            thresholds,
            weight,
            smoothing_eps,
        })
    }

    #[classattr]
    const KIND_TAG: &'static str = "smooth_threshold";

    fn to_rust_descriptor(&self, py: Python<'_>) -> PyResult<PyObject> {
        let payload = PyDict::new(py);
        payload.set_item("kind", Self::KIND_TAG)?;
        payload.set_item("target", target_descriptor(py, self.target.bind(py))?)?;
        payload.set_item("thresholds", self.thresholds.clone())?;
        payload.set_item("weight", self.weight)?;
        payload.set_item("smoothing_eps", self.smoothing_eps)?;
        Ok(payload.into())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "SmoothThresholdPenalty(thresholds={:?}, weight={}, smoothing_eps={}, target={})",
            self.thresholds,
            self.weight,
            self.smoothing_eps,
            py_repr(self.target.bind(py))?,
        ))
    }
}

fn aux_conditional_prior_float_array<'py>(
    py: Python<'py>,
    value: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let numpy = py.import("numpy")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", "float")?;
    numpy.call_method("asarray", (value,), Some(&kwargs))
}

fn validate_aux_conditional_prior_lambda(
    lambda_per_row: &Bound<'_, PyAny>,
    weight: f64,
    n_eff: i64,
) -> PyResult<()> {
    if !(weight > 0.0) {
        return Err(PyValueError::new_err(format!(
            "AuxConditionalPriorPenalty.weight must be > 0, got {weight}"
        )));
    }
    if n_eff <= 0 {
        return Err(PyValueError::new_err(format!(
            "AuxConditionalPriorPenalty.n_eff must be > 0, got {n_eff}"
        )));
    }

    let array = lambda_per_row.extract::<PyReadonlyArrayDyn<'_, f64>>()?;
    let view = array.as_array();
    let shape = view.shape();
    if view.ndim() != 3 {
        return Err(PyValueError::new_err(format!(
            "AuxConditionalPriorPenalty.lambda_per_row must have shape (N, d, d), got ndim={}",
            view.ndim()
        )));
    }

    let n_obs = shape[0];
    let rows = shape[1];
    let cols = shape[2];
    if n_obs as i64 != n_eff {
        return Err(PyValueError::new_err(format!(
            "AuxConditionalPriorPenalty.lambda_per_row first dimension must equal n_eff={n_eff}, got {n_obs}"
        )));
    }
    if rows == 0 || cols == 0 || rows != cols {
        return Err(PyValueError::new_err(format!(
            "AuxConditionalPriorPenalty.lambda_per_row must have square non-empty row matrices, got shape ({n_obs}, {rows}, {cols})"
        )));
    }
    if !view.iter().all(|value| value.is_finite()) {
        return Err(PyValueError::new_err(
            "AuxConditionalPriorPenalty.lambda_per_row must be finite",
        ));
    }
    Ok(())
}

#[pyclass(module = "gamfit._rust", name = "BlockSparsityPenalty")]
struct BlockSparsityPenalty {
    #[pyo3(get, set)]
    target: PyObject,
    #[pyo3(get, set)]
    groups: Vec<Vec<usize>>,
    #[pyo3(get, set)]
    weight: f64,
    #[pyo3(get, set)]
    n_eff: i64,
    #[pyo3(get, set)]
    smoothing_eps: f64,
    #[pyo3(get, set)]
    learnable: bool,
}

#[pymethods]
impl BlockSparsityPenalty {
    #[new]
    #[pyo3(signature = (groups, weight, n_eff, smoothing_eps = 1e-6, learnable = false, *, target = None))]
    fn new(
        py: Python<'_>,
        groups: &Bound<'_, PyAny>,
        weight: f64,
        n_eff: i64,
        smoothing_eps: f64,
        learnable: bool,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let groups = block_sparsity_coerce_groups(groups)?;
        if weight <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "BlockSparsityPenalty.weight must be > 0, got {weight}"
            )));
        }
        if n_eff <= 0 {
            return Err(PyValueError::new_err(format!(
                "BlockSparsityPenalty.n_eff must be > 0, got {n_eff}"
            )));
        }
        if smoothing_eps <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "BlockSparsityPenalty.smoothing_eps must be > 0, got {smoothing_eps}"
            )));
        }
        Ok(Self {
            target: py_object_or_string_default(py, target, "t"),
            groups,
            weight,
            n_eff,
            smoothing_eps,
            learnable,
        })
    }

    #[classattr]
    const KIND_TAG: &'static str = "block_sparsity";

    fn to_rust_descriptor(&self, py: Python<'_>) -> PyResult<PyObject> {
        let payload = PyDict::new(py);
        payload.set_item("kind", Self::KIND_TAG)?;
        payload.set_item("target", target_descriptor(py, self.target.bind(py))?)?;
        payload.set_item("groups", self.groups.clone())?;
        payload.set_item("weight", self.weight)?;
        payload.set_item("n_eff", self.n_eff)?;
        payload.set_item("smoothing_eps", self.smoothing_eps)?;
        payload.set_item("learnable", self.learnable)?;
        Ok(payload.into())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "BlockSparsityPenalty(groups={:?}, weight={}, n_eff={}, smoothing_eps={}, learnable={}, target={})",
            self.groups,
            self.weight,
            self.n_eff,
            self.smoothing_eps,
            self.learnable,
            py_repr(self.target.bind(py))?,
        ))
    }
}

fn block_sparsity_groups_type_error() -> PyErr {
    PyTypeError::new_err("BlockSparsityPenalty.groups must be a sequence of integer sequences")
}

fn block_sparsity_coerce_groups(groups: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<usize>>> {
    let group_iter = groups
        .try_iter()
        .map_err(|_| block_sparsity_groups_type_error())?;
    let mut coerced = Vec::new();
    for group in group_iter {
        let group = group.map_err(|_| block_sparsity_groups_type_error())?;
        let axis_iter = group
            .try_iter()
            .map_err(|_| block_sparsity_groups_type_error())?;
        let mut axes = Vec::new();
        for axis in axis_iter {
            let axis = axis.map_err(|_| block_sparsity_groups_type_error())?;
            axes.push(
                axis.call_method0("__index__")
                    .and_then(|value| value.extract::<isize>())
                    .map_err(|_| block_sparsity_groups_type_error())?,
            );
        }
        coerced.push(axes);
    }
    if coerced.is_empty() {
        return Err(PyValueError::new_err(
            "BlockSparsityPenalty.groups must not be empty",
        ));
    }

    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(coerced.len());
    for (group_idx, group) in coerced.into_iter().enumerate() {
        if group.is_empty() {
            return Err(PyValueError::new_err(format!(
                "BlockSparsityPenalty.groups[{group_idx}] must not be empty"
            )));
        }
        let mut out_group = Vec::with_capacity(group.len());
        for axis in group {
            if axis < 0 {
                return Err(PyValueError::new_err(format!(
                    "BlockSparsityPenalty.groups entries must be non-negative; got {axis}"
                )));
            }
            let axis = axis as usize;
            if !seen.insert(axis) {
                return Err(PyValueError::new_err(format!(
                    "BlockSparsityPenalty.groups axis {axis} appears more than once"
                )));
            }
            out_group.push(axis);
        }
        out.push(out_group);
    }
    let max_axis = seen.iter().next_back().copied().unwrap_or(0);
    for axis in 0..=max_axis {
        if !seen.contains(&axis) {
            return Err(PyValueError::new_err(format!(
                "BlockSparsityPenalty.groups must partition contiguous axes from 0; missing axis {axis}"
            )));
        }
    }
    Ok(out)
}

#[pyclass(module = "gamfit._rust", name = "SoftmaxAssignmentSparsityPenalty")]
struct SoftmaxAssignmentSparsityPenalty {
    #[pyo3(get, set)]
    target: PyObject,
    #[pyo3(get, set)]
    k_atoms: i64,
    #[pyo3(get, set)]
    temperature: f64,
}

#[pymethods]
impl SoftmaxAssignmentSparsityPenalty {
    #[new]
    #[pyo3(signature = (k_atoms, temperature = 1.0, *, target = None))]
    fn new(
        py: Python<'_>,
        k_atoms: &Bound<'_, PyAny>,
        temperature: f64,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let builtins = PyModule::import(py, "builtins")?;
        let k_atoms = builtins
            .getattr("int")?
            .call1((k_atoms,))?
            .extract::<i64>()?;
        if k_atoms <= 0 {
            return Err(PyValueError::new_err(format!(
                "SoftmaxAssignmentSparsityPenalty.k_atoms must be > 0, got {k_atoms}"
            )));
        }
        if temperature <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "SoftmaxAssignmentSparsityPenalty.temperature must be > 0, got {temperature}"
            )));
        }
        Ok(Self {
            target: py_object_or_string_default(py, target, "t"),
            k_atoms,
            temperature,
        })
    }

    #[classattr]
    const KIND_TAG: &'static str = "softmax_assignment_sparsity";

    fn to_rust_descriptor(&self, py: Python<'_>) -> PyResult<PyObject> {
        let payload = PyDict::new(py);
        payload.set_item("kind", Self::KIND_TAG)?;
        payload.set_item("target", target_descriptor(py, self.target.bind(py))?)?;
        payload.set_item("k_atoms", self.k_atoms)?;
        payload.set_item("temperature", self.temperature)?;
        Ok(payload.into())
    }

    fn _to_rust_payload(&self, py: Python<'_>) -> PyResult<PyObject> {
        self.to_rust_descriptor(py)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "SoftmaxAssignmentSparsityPenalty(target={}, k_atoms={}, temperature={})",
            py_repr(self.target.bind(py))?,
            self.k_atoms,
            self.temperature,
        ))
    }
}

#[pyclass(module = "gamfit._rust", name = "IsometryPenalty")]
struct IsometryPenalty {
    #[pyo3(get, set)]
    target: PyObject,
    #[pyo3(get, set)]
    weight: PyObject,
}

#[pymethods]
impl IsometryPenalty {
    #[new]
    #[pyo3(signature = (weight = None, *, target = None))]
    fn new(
        py: Python<'_>,
        weight: Option<&Bound<'_, PyAny>>,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let weight = py_object_or_string_default(py, weight, "auto");
        let target = py_object_or_string_default(py, target, "t");
        validate_sparsity_weight(weight.bind(py), "IsometryPenalty")?;
        Ok(Self { target, weight })
    }

    #[classattr]
    const KIND_TAG: &'static str = "isometry";

    fn to_rust_descriptor(&self, py: Python<'_>) -> PyResult<PyObject> {
        let payload = PyDict::new(py);
        payload.set_item("kind", Self::KIND_TAG)?;
        payload.set_item("target", target_descriptor(py, self.target.bind(py))?)?;
        payload.set_item("weight", self.weight.bind(py))?;
        Ok(payload.into())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "IsometryPenalty(weight={}, target={})",
            py_repr(self.weight.bind(py))?,
            py_repr(self.target.bind(py))?,
        ))
    }
}

#[pyclass(module = "gamfit._rust", name = "OrderedBetaBernoulliPenalty")]
struct PyOrderedBetaBernoulliPenalty {
    #[pyo3(get, set)]
    target: PyObject,
    #[pyo3(get, set)]
    k_max: i64,
    #[pyo3(get, set)]
    alpha: f64,
    #[pyo3(get, set)]
    tau: f64,
    #[pyo3(get, set)]
    learnable: bool,
    #[pyo3(get, set)]
    temperature_schedule: Option<PyObject>,
}

#[pymethods]
impl PyOrderedBetaBernoulliPenalty {
    #[new]
    #[pyo3(signature = (k_max, alpha = 1.0, tau = 1.0, learnable = false, *, target = None, temperature_schedule = None))]
    fn new(
        py: Python<'_>,
        k_max: &Bound<'_, PyAny>,
        alpha: f64,
        tau: f64,
        learnable: bool,
        target: Option<&Bound<'_, PyAny>>,
        temperature_schedule: Option<PyObject>,
    ) -> PyResult<Self> {
        let builtins = PyModule::import(py, "builtins")?;
        let k_max = builtins.getattr("int")?.call1((k_max,))?.extract::<i64>()?;
        if k_max <= 0 {
            return Err(PyValueError::new_err(format!(
                "OrderedBetaBernoulliPenalty.k_max must be > 0, got {k_max}"
            )));
        }
        if alpha <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "OrderedBetaBernoulliPenalty.alpha must be > 0, got {alpha}"
            )));
        }
        if tau <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "OrderedBetaBernoulliPenalty.tau must be > 0, got {tau}"
            )));
        }
        Ok(Self {
            target: py_object_or_string_default(py, target, "t"),
            k_max,
            alpha,
            tau,
            learnable,
            temperature_schedule,
        })
    }

    #[classattr]
    const KIND_TAG: &'static str = "ordered_beta_bernoulli";

    fn to_rust_descriptor(&self, py: Python<'_>) -> PyResult<PyObject> {
        let payload = PyDict::new(py);
        payload.set_item("kind", Self::KIND_TAG)?;
        payload.set_item("target", target_descriptor(py, self.target.bind(py))?)?;
        payload.set_item("k_max", self.k_max)?;
        payload.set_item("alpha", self.alpha)?;
        payload.set_item("tau", self.tau)?;
        payload.set_item("learnable", self.learnable)?;
        if let Some(schedule) = &self.temperature_schedule {
            payload.set_item("temperature_schedule", schedule.bind(py))?;
        }
        Ok(payload.into())
    }

    fn _to_rust_payload(&self, py: Python<'_>) -> PyResult<PyObject> {
        self.to_rust_descriptor(py)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "OrderedBetaBernoulliPenalty(target={}, k_max={}, alpha={}, tau={}, learnable={}, temperature_schedule={})",
            py_repr(self.target.bind(py))?,
            self.k_max,
            self.alpha,
            self.tau,
            self.learnable,
            match &self.temperature_schedule {
                Some(schedule) => py_repr(schedule.bind(py))?,
                None => "None".to_string(),
            },
        ))
    }
}

fn total_variation_difference_op_type_error() -> PyErr {
    PyTypeError::new_err(
        "TotalVariationPenalty.difference_op must be 'forward_1d' or a sequence of (from_row, to_row) edges",
    )
}

fn total_variation_coerce_edges(edges: &Bound<'_, PyAny>) -> PyResult<Vec<(i64, i64)>> {
    let edge_iter = edges
        .try_iter()
        .map_err(|_| total_variation_difference_op_type_error())?;
    let mut out = Vec::new();
    for edge in edge_iter {
        let edge = edge.map_err(|_| total_variation_difference_op_type_error())?;
        let mut endpoints = edge
            .try_iter()
            .map_err(|_| total_variation_difference_op_type_error())?;
        let a = endpoints
            .next()
            .ok_or_else(total_variation_difference_op_type_error)?
            .map_err(|_| total_variation_difference_op_type_error())?
            .call_method0("__index__")
            .and_then(|value| value.extract::<i64>())
            .map_err(|_| total_variation_difference_op_type_error())?;
        let b = endpoints
            .next()
            .ok_or_else(total_variation_difference_op_type_error)?
            .map_err(|_| total_variation_difference_op_type_error())?
            .call_method0("__index__")
            .and_then(|value| value.extract::<i64>())
            .map_err(|_| total_variation_difference_op_type_error())?;
        if endpoints.next().is_some() {
            return Err(total_variation_difference_op_type_error());
        }
        out.push((a, b));
    }
    Ok(out)
}

#[pyclass(module = "gamfit._rust", name = "TotalVariationPenalty")]
struct TotalVariationPenalty {
    #[pyo3(get, set)]
    target: PyObject,
    #[pyo3(get, set)]
    weight: f64,
    #[pyo3(get, set)]
    n_eff: i64,
    #[pyo3(get, set)]
    difference_op: PyObject,
    #[pyo3(get, set)]
    smoothing_eps: f64,
    #[pyo3(get, set)]
    learnable: bool,
    #[pyo3(get, set)]
    _edges: Option<Vec<(i64, i64)>>,
}

#[pymethods]
impl TotalVariationPenalty {
    #[new]
    #[pyo3(signature = (weight, n_eff, difference_op = None, smoothing_eps = 1.0e-6, learnable = false, *, target = None))]
    fn new(
        py: Python<'_>,
        weight: f64,
        n_eff: i64,
        difference_op: Option<&Bound<'_, PyAny>>,
        smoothing_eps: f64,
        learnable: bool,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if weight <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "TotalVariationPenalty.weight must be > 0, got {weight}"
            )));
        }
        if n_eff <= 0 {
            return Err(PyValueError::new_err(format!(
                "TotalVariationPenalty.n_eff must be > 0, got {n_eff}"
            )));
        }
        if smoothing_eps <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "TotalVariationPenalty.smoothing_eps must be > 0, got {smoothing_eps}"
            )));
        }

        let difference_op = py_object_or_string_default(py, difference_op, "forward_1d");
        let target = py_object_or_string_default(py, target, "t");
        let bound_difference_op = difference_op.bind(py);
        let edges = if let Ok(op) = bound_difference_op.extract::<String>() {
            if op != "forward_1d" {
                return Err(PyValueError::new_err(format!(
                    "TotalVariationPenalty.difference_op string must be 'forward_1d', got {op:?}"
                )));
            }
            None
        } else {
            let parsed_edges = total_variation_coerce_edges(bound_difference_op)?;
            if parsed_edges.is_empty() {
                return Err(PyValueError::new_err(
                    "TotalVariationPenalty graph edges must not be empty",
                ));
            }
            for (a, b) in &parsed_edges {
                if *a < 0 || *b < 0 || *a >= n_eff || *b >= n_eff {
                    return Err(PyValueError::new_err(format!(
                        "TotalVariationPenalty graph edges must be within [0, n_eff); got ({a}, {b}) for n_eff={n_eff}"
                    )));
                }
                if a == b {
                    return Err(PyValueError::new_err(format!(
                        "TotalVariationPenalty graph edge ({a}, {b}) is self-referential"
                    )));
                }
            }
            Some(parsed_edges)
        };

        Ok(Self {
            target,
            weight,
            n_eff,
            difference_op,
            smoothing_eps,
            learnable,
            _edges: edges,
        })
    }

    #[classattr]
    const KIND_TAG: &'static str = "total_variation";

    fn to_rust_descriptor(&self, py: Python<'_>) -> PyResult<PyObject> {
        let payload = PyDict::new(py);
        payload.set_item("kind", Self::KIND_TAG)?;
        payload.set_item("target", target_descriptor(py, self.target.bind(py))?)?;
        payload.set_item("weight", self.weight)?;
        payload.set_item("n_eff", self.n_eff)?;
        payload.set_item("smoothing_eps", self.smoothing_eps)?;
        payload.set_item("learnable", self.learnable)?;
        if let Some(edges) = &self._edges {
            payload.set_item("difference_op", "graph_edges")?;
            payload.set_item("edges", edges)?;
        } else {
            payload.set_item("difference_op", "forward_1d")?;
        }
        Ok(payload.into())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "TotalVariationPenalty(weight={}, n_eff={}, difference_op={}, smoothing_eps={}, learnable={}, target={})",
            self.weight,
            self.n_eff,
            py_repr(self.difference_op.bind(py))?,
            self.smoothing_eps,
            self.learnable,
            py_repr(self.target.bind(py))?,
        ))
    }
}

fn validate_parametric_aux_conditional_prior(
    aux: &Bound<'_, PyAny>,
    alpha_init: &Bound<'_, PyAny>,
    beta_init: &Bound<'_, PyAny>,
    mu_init: &Bound<'_, PyAny>,
    weight: f64,
    n_eff: i64,
) -> PyResult<()> {
    if weight <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "ParametricAuxConditionalPriorPenalty.weight must be > 0, got {weight}"
        )));
    }
    if n_eff <= 0 {
        return Err(PyValueError::new_err(format!(
            "ParametricAuxConditionalPriorPenalty.n_eff must be > 0, got {n_eff}"
        )));
    }

    let aux_array = aux.extract::<PyReadonlyArrayDyn<'_, f64>>()?;
    let alpha_array = alpha_init.extract::<PyReadonlyArrayDyn<'_, f64>>()?;
    let beta_array = beta_init.extract::<PyReadonlyArrayDyn<'_, f64>>()?;
    let mu_array = mu_init.extract::<PyReadonlyArrayDyn<'_, f64>>()?;
    let aux_view = aux_array.as_array();
    let alpha_view = alpha_array.as_array();
    let beta_view = beta_array.as_array();
    let mu_view = mu_array.as_array();

    if aux_view.ndim() != 2 {
        return Err(PyValueError::new_err(format!(
            "ParametricAuxConditionalPriorPenalty.aux must have shape (N, du), got ndim={}",
            aux_view.ndim()
        )));
    }
    if alpha_view.ndim() != 1 {
        return Err(PyValueError::new_err(format!(
            "ParametricAuxConditionalPriorPenalty.alpha_init must have shape (d,), got ndim={}",
            alpha_view.ndim()
        )));
    }
    if beta_view.ndim() != 1 {
        return Err(PyValueError::new_err(format!(
            "ParametricAuxConditionalPriorPenalty.beta_init must have shape (d,), got ndim={}",
            beta_view.ndim()
        )));
    }
    if mu_view.ndim() != 2 {
        return Err(PyValueError::new_err(format!(
            "ParametricAuxConditionalPriorPenalty.mu_init must have shape (d, du), got ndim={}",
            mu_view.ndim()
        )));
    }

    let aux_shape = aux_view.shape();
    let alpha_shape = alpha_view.shape();
    let beta_shape = beta_view.shape();
    let mu_shape = mu_view.shape();
    let n_obs = aux_shape[0];
    let aux_dim = aux_shape[1];
    let latent_dim = alpha_shape[0];
    if n_obs as i64 != n_eff {
        return Err(PyValueError::new_err(format!(
            "ParametricAuxConditionalPriorPenalty.aux first dimension must equal n_eff={n_eff}, got {n_obs}"
        )));
    }
    if aux_dim == 0 {
        return Err(PyValueError::new_err(
            "ParametricAuxConditionalPriorPenalty.aux must have du > 0",
        ));
    }
    if latent_dim == 0 {
        return Err(PyValueError::new_err(
            "ParametricAuxConditionalPriorPenalty.alpha_init must be non-empty",
        ));
    }
    if beta_shape[0] != latent_dim {
        return Err(PyValueError::new_err(format!(
            "ParametricAuxConditionalPriorPenalty.beta_init shape must match alpha_init shape ({latent_dim},), got ({},)",
            beta_shape[0]
        )));
    }
    if mu_shape[0] != latent_dim || mu_shape[1] != aux_dim {
        return Err(PyValueError::new_err(format!(
            "ParametricAuxConditionalPriorPenalty.mu_init must have shape ({latent_dim}, {aux_dim}), got ({}, {})",
            mu_shape[0], mu_shape[1]
        )));
    }
    if !aux_view.iter().all(|value| value.is_finite()) {
        return Err(PyValueError::new_err(
            "ParametricAuxConditionalPriorPenalty.aux must be finite",
        ));
    }
    if !alpha_view.iter().all(|value| value.is_finite()) {
        return Err(PyValueError::new_err(
            "ParametricAuxConditionalPriorPenalty.alpha_init must be finite",
        ));
    }
    if !beta_view.iter().all(|value| value.is_finite()) {
        return Err(PyValueError::new_err(
            "ParametricAuxConditionalPriorPenalty.beta_init must be finite",
        ));
    }
    if !mu_view.iter().all(|value| value.is_finite()) {
        return Err(PyValueError::new_err(
            "ParametricAuxConditionalPriorPenalty.mu_init must be finite",
        ));
    }
    if !alpha_view.iter().all(|value| *value > 0.0) {
        return Err(PyValueError::new_err(
            "ParametricAuxConditionalPriorPenalty.alpha_init must be > 0",
        ));
    }
    if !beta_view.iter().all(|value| *value > 0.0) {
        return Err(PyValueError::new_err(
            "ParametricAuxConditionalPriorPenalty.beta_init must be > 0",
        ));
    }
    Ok(())
}

use gam_math::special::softplus_inverse;

#[pyclass(
    module = "gamfit._rust",
    name = "ParametricAuxConditionalPriorPenalty"
)]
struct ParametricAuxConditionalPriorPenalty {
    #[pyo3(get, set)]
    target: PyObject,
    #[pyo3(get, set)]
    aux: PyObject,
    #[pyo3(get, set)]
    alpha_init: PyObject,
    #[pyo3(get, set)]
    beta_init: PyObject,
    #[pyo3(get, set)]
    mu_init: PyObject,
    #[pyo3(get, set)]
    weight: f64,
    #[pyo3(get, set)]
    n_eff: i64,
    #[pyo3(get, set)]
    learnable: bool,
}

#[pymethods]
impl ParametricAuxConditionalPriorPenalty {
    #[new]
    #[pyo3(signature = (aux, alpha_init, beta_init, mu_init, weight, n_eff, learnable = false, *, target = None))]
    fn new(
        py: Python<'_>,
        aux: &Bound<'_, PyAny>,
        alpha_init: &Bound<'_, PyAny>,
        beta_init: &Bound<'_, PyAny>,
        mu_init: &Bound<'_, PyAny>,
        weight: f64,
        n_eff: i64,
        learnable: bool,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let aux = aux_conditional_prior_float_array(py, aux)?;
        let alpha_init = aux_conditional_prior_float_array(py, alpha_init)?;
        let beta_init = aux_conditional_prior_float_array(py, beta_init)?;
        let mu_init = aux_conditional_prior_float_array(py, mu_init)?;
        validate_parametric_aux_conditional_prior(
            &aux,
            &alpha_init,
            &beta_init,
            &mu_init,
            weight,
            n_eff,
        )?;
        Ok(Self {
            target: py_object_or_string_default(py, target, "t"),
            aux: aux.unbind(),
            alpha_init: alpha_init.unbind(),
            beta_init: beta_init.unbind(),
            mu_init: mu_init.unbind(),
            weight,
            n_eff,
            learnable,
        })
    }

    #[classattr]
    const KIND_TAG: &'static str = "parametric_aux_conditional_prior";

    fn to_rust_descriptor(&self, py: Python<'_>) -> PyResult<PyObject> {
        let aux_array = self.aux.bind(py).extract::<PyReadonlyArrayDyn<'_, f64>>()?;
        let alpha_array = self
            .alpha_init
            .bind(py)
            .extract::<PyReadonlyArrayDyn<'_, f64>>()?;
        let beta_array = self
            .beta_init
            .bind(py)
            .extract::<PyReadonlyArrayDyn<'_, f64>>()?;
        let mu_array = self
            .mu_init
            .bind(py)
            .extract::<PyReadonlyArrayDyn<'_, f64>>()?;
        let aux_view = aux_array.as_array();
        let alpha_view = alpha_array.as_array();
        let beta_view = beta_array.as_array();
        let mu_view = mu_array.as_array();

        let payload = PyDict::new(py);
        payload.set_item("kind", Self::KIND_TAG)?;
        payload.set_item("target", target_descriptor(py, self.target.bind(py))?)?;
        payload.set_item(
            "aux",
            PyList::new(py, aux_view.iter().copied().collect::<Vec<_>>())?,
        )?;
        payload.set_item("aux_shape", PyList::new(py, aux_view.shape())?)?;
        payload.set_item(
            "log_alpha",
            PyList::new(
                py,
                alpha_view
                    .iter()
                    .map(|value| value.ln())
                    .collect::<Vec<_>>(),
            )?,
        )?;
        payload.set_item(
            "raw_beta",
            PyList::new(
                py,
                beta_view
                    .iter()
                    .map(|value| softplus_inverse(*value))
                    .collect::<Vec<_>>(),
            )?,
        )?;
        payload.set_item(
            "mu",
            PyList::new(py, mu_view.iter().copied().collect::<Vec<_>>())?,
        )?;
        payload.set_item("mu_shape", PyList::new(py, mu_view.shape())?)?;
        payload.set_item("weight", self.weight)?;
        payload.set_item("n_eff", self.n_eff)?;
        payload.set_item("learnable", self.learnable)?;
        Ok(payload.into())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "ParametricAuxConditionalPriorPenalty(aux={}, alpha_init={}, beta_init={}, mu_init={}, weight={}, n_eff={}, learnable={}, target={})",
            py_repr(self.aux.bind(py))?,
            py_repr(self.alpha_init.bind(py))?,
            py_repr(self.beta_init.bind(py))?,
            py_repr(self.mu_init.bind(py))?,
            self.weight,
            self.n_eff,
            self.learnable,
            py_repr(self.target.bind(py))?,
        ))
    }

    /// Evaluate the parametric iVAE-style row-precision prior value and
    /// gradient at latent block `t` of shape `(n_eff, latent_dim)`. Returns
    /// `(value, grad)` with `grad` having the same shape as `t`.
    #[pyo3(signature = (t))]
    fn value_grad<'py>(
        &self,
        py: Python<'py>,
        t: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(f64, Py<PyArray2<f64>>)> {
        let view = t.as_array();
        let (n_rows, latent_dim) = view.dim();
        if n_rows as i64 != self.n_eff {
            return Err(PyValueError::new_err(format!(
                "ParametricAuxConditionalPriorPenalty.value_grad: t first dim {n_rows} must match n_eff={}",
                self.n_eff
            )));
        }
        if latent_dim == 0 {
            return Err(PyValueError::new_err(
                "ParametricAuxConditionalPriorPenalty.value_grad: t must have latent_dim > 0",
            ));
        }
        let aux_array = self.aux.bind(py).extract::<PyReadonlyArray2<'_, f64>>()?;
        let aux_owned: Array2<f64> = aux_array.as_array().to_owned();
        let alpha_array = self
            .alpha_init
            .bind(py)
            .extract::<PyReadonlyArray1<'_, f64>>()?;
        let beta_array = self
            .beta_init
            .bind(py)
            .extract::<PyReadonlyArray1<'_, f64>>()?;
        let mu_array = self
            .mu_init
            .bind(py)
            .extract::<PyReadonlyArray2<'_, f64>>()?;
        let log_alpha: Array1<f64> = alpha_array.as_array().iter().map(|v| v.ln()).collect();
        let raw_beta: Array1<f64> = beta_array
            .as_array()
            .iter()
            .map(|v| softplus_inverse(*v))
            .collect();
        let mu_owned: Array2<f64> = mu_array.as_array().to_owned();
        let slice = PsiSlice::full(n_rows * latent_dim, Some(latent_dim));
        let penalty = ParametricRowPrecisionPriorPenalty::new(
            slice,
            aux_owned,
            log_alpha,
            raw_beta,
            mu_owned,
            self.weight,
            n_rows,
            false,
        )
        .map_err(py_value_error)?;
        let flat: Array1<f64> = view.iter().copied().collect();
        let rho = Array1::<f64>::zeros(0);
        penalty.validate_rho(rho.view()).map_err(py_value_error)?;
        let value = penalty.value(flat.view(), rho.view());
        let grad_flat = penalty.grad_target(flat.view(), rho.view());
        let grad = grad_flat
            .into_shape_with_order((n_rows, latent_dim))
            .map_err(|err| {
                py_value_error(format!(
                    "ParametricAuxConditionalPriorPenalty.value_grad: gradient reshape failed: {err}"
                ))
            })?;
        Ok((value, grad.into_pyarray(py).unbind()))
    }
}

#[pyclass(module = "gamfit._rust", name = "OrthogonalityPenalty")]
struct OrthogonalityPenalty {
    #[pyo3(get, set)]
    target: PyObject,
    #[pyo3(get, set)]
    weight: f64,
    #[pyo3(get, set)]
    n_eff: i64,
    #[pyo3(get, set)]
    learnable: bool,
}

#[pymethods]
impl OrthogonalityPenalty {
    #[new]
    #[pyo3(signature = (weight, n_eff, learnable = false, *, target = None))]
    fn new(
        py: Python<'_>,
        weight: f64,
        n_eff: i64,
        learnable: bool,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if weight <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "OrthogonalityPenalty.weight must be > 0, got {weight:?}"
            )));
        }
        if n_eff <= 0 {
            return Err(PyValueError::new_err(format!(
                "OrthogonalityPenalty.n_eff must be > 0, got {n_eff}"
            )));
        }
        Ok(Self {
            target: py_object_or_string_default(py, target, "t"),
            weight,
            n_eff,
            learnable,
        })
    }

    #[classattr]
    const KIND_TAG: &'static str = "orthogonality";

    fn to_rust_descriptor(&self, py: Python<'_>) -> PyResult<PyObject> {
        let payload = PyDict::new(py);
        payload.set_item("kind", Self::KIND_TAG)?;
        payload.set_item("target", target_descriptor(py, self.target.bind(py))?)?;
        payload.set_item("weight", self.weight)?;
        payload.set_item("n_eff", self.n_eff)?;
        payload.set_item("learnable", self.learnable)?;
        Ok(payload.into())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "OrthogonalityPenalty(weight={:?}, n_eff={}, learnable={}, target={})",
            self.weight,
            self.n_eff,
            if self.learnable { "True" } else { "False" },
            py_repr(self.target.bind(py))?,
        ))
    }
}

#[pyclass(module = "gamfit._rust", name = "ScadMcpPenalty")]
struct ScadMcpPenalty {
    #[pyo3(get, set)]
    target: PyObject,
    #[pyo3(get, set)]
    weight: f64,
    #[pyo3(get, set)]
    n_eff: i64,
    #[pyo3(get, set)]
    gamma: f64,
    #[pyo3(get, set)]
    variant: String,
    #[pyo3(get, set)]
    smoothing_eps: f64,
    #[pyo3(get, set)]
    learnable: bool,
}

#[pymethods]
impl ScadMcpPenalty {
    #[new]
    #[pyo3(signature = (weight, n_eff, gamma = None, variant = "mcp".to_string(), smoothing_eps = 1.0e-6, learnable = false, *, target = None))]
    fn new(
        py: Python<'_>,
        weight: f64,
        n_eff: i64,
        gamma: Option<f64>,
        variant: String,
        smoothing_eps: f64,
        learnable: bool,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let gamma = match gamma {
            Some(value) => value,
            None => match variant.as_str() {
                "mcp" => 2.5,
                "scad" => 3.7,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "ScadMcpPenalty.variant must be 'mcp' or 'scad', got {variant:?}"
                    )));
                }
            },
        };
        let penalty = Self {
            target: py_object_or_string_default(py, target, "t"),
            weight,
            n_eff,
            gamma,
            variant,
            smoothing_eps,
            learnable,
        };
        penalty.validate()?;
        Ok(penalty)
    }

    #[classattr]
    const KIND_TAG: &'static str = "scad_mcp";

    fn to_rust_descriptor(&self, py: Python<'_>) -> PyResult<PyObject> {
        let payload = PyDict::new(py);
        payload.set_item("kind", Self::KIND_TAG)?;
        payload.set_item("target", target_descriptor(py, self.target.bind(py))?)?;
        payload.set_item("weight", self.weight)?;
        payload.set_item("n_eff", self.n_eff)?;
        payload.set_item("gamma", self.gamma)?;
        payload.set_item("variant", &self.variant)?;
        payload.set_item("smoothing_eps", self.smoothing_eps)?;
        payload.set_item("learnable", self.learnable)?;
        Ok(payload.into())
    }

    fn _to_rust_payload(&self, py: Python<'_>) -> PyResult<PyObject> {
        self.to_rust_descriptor(py)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "ScadMcpPenalty(weight={}, n_eff={}, gamma={}, variant={}, smoothing_eps={}, learnable={}, target={})",
            self.weight,
            self.n_eff,
            self.gamma,
            self.variant.as_str(),
            self.smoothing_eps,
            self.learnable,
            py_repr(self.target.bind(py))?,
        ))
    }
}

impl ScadMcpPenalty {
    fn validate(&self) -> PyResult<()> {
        if !self.weight.is_finite() || self.weight <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "ScadMcpPenalty.weight must be > 0, got {}",
                self.weight
            )));
        }
        if self.n_eff <= 0 {
            return Err(PyValueError::new_err(format!(
                "ScadMcpPenalty.n_eff must be > 0, got {}",
                self.n_eff
            )));
        }
        if !self.gamma.is_finite() || self.gamma <= 1.0 {
            return Err(PyValueError::new_err(format!(
                "ScadMcpPenalty.gamma must be > 1, got {}",
                self.gamma
            )));
        }
        if !matches!(self.variant.as_str(), "mcp" | "scad") {
            return Err(PyValueError::new_err(format!(
                "ScadMcpPenalty.variant must be 'mcp' or 'scad', got {:?}",
                self.variant
            )));
        }
        if !self.smoothing_eps.is_finite() || self.smoothing_eps <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "ScadMcpPenalty.smoothing_eps must be > 0, got {}",
                self.smoothing_eps
            )));
        }
        Ok(())
    }
}

#[pyclass(module = "gamfit._rust", name = "IvaeRidgeMeanGauge")]
struct IvaeRidgeMeanGauge {
    #[pyo3(get, set)]
    target: PyObject,
    #[pyo3(get, set)]
    aux: PyObject,
    #[pyo3(get, set)]
    ridge_eps: f64,
    #[pyo3(get, set)]
    weight: f64,
    #[pyo3(get, set)]
    n_eff: i64,
    #[pyo3(get, set)]
    learnable: bool,
}

#[pymethods]
impl IvaeRidgeMeanGauge {
    #[new]
    #[pyo3(signature = (aux, weight, n_eff, ridge_eps = 1.0e-6, learnable = false, *, target = None))]
    fn new(
        py: Python<'_>,
        aux: &Bound<'_, PyAny>,
        weight: &Bound<'_, PyAny>,
        n_eff: &Bound<'_, PyAny>,
        ridge_eps: f64,
        learnable: bool,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let builtins = py.import("builtins")?;
        let weight = builtins
            .getattr("float")?
            .call1((weight,))?
            .extract::<f64>()?;
        let n_eff = builtins.getattr("int")?.call1((n_eff,))?.extract::<i64>()?;
        let aux = aux_conditional_prior_float_array(py, aux)?;
        validate_ivae_ridge_mean_gauge_aux(&aux, weight, n_eff, ridge_eps)?;
        Ok(Self {
            target: py_object_or_string_default(py, target, "t"),
            aux: aux.unbind(),
            ridge_eps,
            weight,
            n_eff,
            learnable,
        })
    }

    #[classattr]
    const KIND_TAG: &'static str = "ivae_ridge_mean_gauge";

    fn to_rust_descriptor(&self, py: Python<'_>) -> PyResult<PyObject> {
        let payload = PyDict::new(py);
        payload.set_item("kind", Self::KIND_TAG)?;
        payload.set_item("target", target_descriptor(py, self.target.bind(py))?)?;

        let aux = aux_conditional_prior_float_array(py, self.aux.bind(py))?;
        let array = aux.extract::<PyReadonlyArrayDyn<'_, f64>>()?;
        let view = array.as_array();
        payload.set_item(
            "aux",
            PyList::new(py, view.iter().copied().collect::<Vec<_>>())?,
        )?;
        payload.set_item("aux_shape", PyList::new(py, view.shape())?)?;
        payload.set_item("ridge_eps", self.ridge_eps)?;
        payload.set_item("weight", self.weight)?;
        payload.set_item("n_eff", self.n_eff)?;
        payload.set_item("learnable", self.learnable)?;
        Ok(payload.into())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "IvaeRidgeMeanGauge(aux={}, weight={}, n_eff={}, ridge_eps={}, learnable={}, target={})",
            py_repr(self.aux.bind(py))?,
            self.weight,
            self.n_eff,
            self.ridge_eps,
            self.learnable,
            py_repr(self.target.bind(py))?,
        ))
    }

    /// Evaluate the iVAE ridge conditional-mean gauge penalty value and
    /// gradient at latent block `t` of shape `(n_eff, latent_dim)`. Returns
    /// `(value, grad)` with `grad` having the same shape as `t`.
    #[pyo3(signature = (t))]
    fn value_grad<'py>(
        &self,
        py: Python<'py>,
        t: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(f64, Py<PyArray2<f64>>)> {
        let view = t.as_array();
        let (n_rows, latent_dim) = view.dim();
        if n_rows as i64 != self.n_eff {
            return Err(PyValueError::new_err(format!(
                "IvaeRidgeMeanGauge.value_grad: t first dim {n_rows} must match n_eff={}",
                self.n_eff
            )));
        }
        if latent_dim == 0 {
            return Err(PyValueError::new_err(
                "IvaeRidgeMeanGauge.value_grad: t must have latent_dim > 0",
            ));
        }
        let aux_bound = aux_conditional_prior_float_array(py, self.aux.bind(py))?;
        let aux_array = aux_bound.extract::<PyReadonlyArray2<'_, f64>>()?;
        let aux_owned: Array2<f64> = aux_array.as_array().to_owned();
        let slice = PsiSlice::full(n_rows * latent_dim, Some(latent_dim));
        let penalty = IvaeRidgeMeanGaugePenalty::new(
            slice,
            aux_owned,
            self.ridge_eps,
            self.weight,
            n_rows,
            false,
        )
        .map_err(py_value_error)?;
        let flat: Array1<f64> = view.iter().copied().collect();
        let rho = Array1::<f64>::zeros(0);
        penalty.validate_rho(rho.view()).map_err(py_value_error)?;
        let value = penalty.value(flat.view(), rho.view());
        let grad_flat = penalty.grad_target(flat.view(), rho.view());
        let grad = grad_flat
            .into_shape_with_order((n_rows, latent_dim))
            .map_err(|err| {
                py_value_error(format!(
                    "IvaeRidgeMeanGauge.value_grad: gradient reshape failed: {err}"
                ))
            })?;
        Ok((value, grad.into_pyarray(py).unbind()))
    }
}

fn validate_ivae_ridge_mean_gauge_aux(
    aux: &Bound<'_, PyAny>,
    weight: f64,
    n_eff: i64,
    ridge_eps: f64,
) -> PyResult<()> {
    if !(weight > 0.0) {
        return Err(PyValueError::new_err(format!(
            "IvaeRidgeMeanGauge.weight must be > 0, got {weight}"
        )));
    }
    if n_eff <= 0 {
        return Err(PyValueError::new_err(format!(
            "IvaeRidgeMeanGauge.n_eff must be > 0, got {n_eff}"
        )));
    }
    if !ridge_eps.is_finite() || ridge_eps <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "IvaeRidgeMeanGauge.ridge_eps must be finite and > 0, got {ridge_eps}"
        )));
    }

    let array = aux.extract::<PyReadonlyArrayDyn<'_, f64>>()?;
    let view = array.as_array();
    let shape = view.shape();
    if view.ndim() != 2 {
        return Err(PyValueError::new_err(format!(
            "IvaeRidgeMeanGauge.aux must have shape (N, q), got ndim={}",
            view.ndim()
        )));
    }

    let n_obs = shape[0];
    let aux_dim = shape[1];
    if n_obs as i64 != n_eff {
        return Err(PyValueError::new_err(format!(
            "IvaeRidgeMeanGauge.aux first dimension must equal n_eff={n_eff}, got {n_obs}"
        )));
    }
    if aux_dim == 0 {
        return Err(PyValueError::new_err(
            "IvaeRidgeMeanGauge.aux must have q > 0",
        ));
    }
    if !view.iter().all(|value| value.is_finite()) {
        return Err(PyValueError::new_err(
            "IvaeRidgeMeanGauge.aux must be finite",
        ));
    }
    Ok(())
}

#[pyclass(module = "gamfit._rust", name = "MechanismSparsityPenalty")]
struct MechanismSparsityPenalty {
    #[pyo3(get, set)]
    target: PyObject,
    #[pyo3(get, set)]
    feature_groups: Vec<Vec<usize>>,
    #[pyo3(get, set)]
    weight: f64,
    #[pyo3(get, set)]
    smoothing_eps: f64,
    #[pyo3(get, set)]
    n_eff: f64,
    #[pyo3(get, set)]
    learnable: bool,
}

#[pymethods]
impl MechanismSparsityPenalty {
    #[new]
    #[pyo3(
        signature = (
            feature_groups,
            weight,
            n_eff,
            smoothing_eps = 1.0e-6,
            learnable = false,
            *,
            target = None
        ),
        text_signature = "(feature_groups, weight, n_eff, smoothing_eps=1e-06, learnable=False, *, target=None)"
    )]
    fn new(
        py: Python<'_>,
        feature_groups: &Bound<'_, PyAny>,
        weight: f64,
        n_eff: f64,
        smoothing_eps: f64,
        learnable: bool,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if weight <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "MechanismSparsityPenalty.weight must be > 0, got {weight}"
            )));
        }
        if smoothing_eps <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "MechanismSparsityPenalty.smoothing_eps must be > 0, got {smoothing_eps}"
            )));
        }
        if !n_eff.is_finite() || n_eff <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "MechanismSparsityPenalty.n_eff must be > 0, got {n_eff}"
            )));
        }
        Ok(Self {
            target: py_object_or_string_default(py, target, "t"),
            feature_groups: coerce_mechanism_feature_groups(feature_groups)?,
            weight,
            smoothing_eps,
            n_eff,
            learnable,
        })
    }

    #[classattr]
    const KIND_TAG: &'static str = "mechanism_sparsity";

    fn to_rust_descriptor(&self, py: Python<'_>) -> PyResult<PyObject> {
        let payload = PyDict::new(py);
        payload.set_item("kind", Self::KIND_TAG)?;
        set_mechanism_target_descriptor(py, &payload, &self.target)?;
        payload.set_item("feature_groups", self.feature_groups.clone())?;
        payload.set_item("weight", self.weight)?;
        payload.set_item("smoothing_eps", self.smoothing_eps)?;
        payload.set_item("n_eff", self.n_eff)?;
        payload.set_item("learnable", self.learnable)?;
        Ok(payload.unbind().into_any())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let target_repr = self.target.bind(py).repr()?.extract::<String>()?;
        let learnable = if self.learnable { "True" } else { "False" };
        Ok(format!(
            "MechanismSparsityPenalty(target={target_repr}, feature_groups={:?}, weight={}, smoothing_eps={}, n_eff={}, learnable={learnable})",
            self.feature_groups, self.weight, self.smoothing_eps, self.n_eff
        ))
    }

    /// Evaluate the group-lasso mechanism-sparsity penalty value and gradient
    /// at decoder weight matrix `t` of shape `(d_latent, p_features)`.
    /// Returns `(value, grad)` with `grad` having the same shape as `t`.
    #[pyo3(signature = (t))]
    fn value_grad<'py>(
        &self,
        py: Python<'py>,
        t: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(f64, Py<PyArray2<f64>>)> {
        let view = t.as_array();
        let (d_latent, p_features) = view.dim();
        if d_latent == 0 || p_features == 0 {
            return Err(PyValueError::new_err(
                "MechanismSparsityPenalty.value_grad: t must have non-zero dimensions",
            ));
        }
        let total = d_latent * p_features;
        let slice = PsiSlice::full(total, Some(d_latent));
        let penalty = CoreMechanismSparsityPenalty::new(
            slice,
            self.feature_groups.clone(),
            self.weight,
            self.smoothing_eps,
            self.n_eff,
            false,
        )
        .map_err(py_value_error)?;
        let flat: Array1<f64> = view.iter().copied().collect();
        let rho = Array1::<f64>::zeros(0);
        penalty.validate_rho(rho.view()).map_err(py_value_error)?;
        let value = penalty.value(flat.view(), rho.view());
        let grad_flat = penalty.grad_target(flat.view(), rho.view());
        let grad = grad_flat
            .into_shape_with_order((d_latent, p_features))
            .map_err(|err| {
                py_value_error(format!(
                    "MechanismSparsityPenalty.value_grad: gradient reshape failed: {err}"
                ))
            })?;
        Ok((value, grad.into_pyarray(py).unbind()))
    }
}

fn coerce_mechanism_feature_groups(feature_groups: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<usize>>> {
    let groups_iter = feature_groups.try_iter().map_err(|_| {
        PyTypeError::new_err(
            "MechanismSparsityPenalty.feature_groups must be a sequence of integer sequences",
        )
    })?;
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    let mut max_feature = None::<usize>;
    for (group_idx, raw_group) in groups_iter.enumerate() {
        let raw_group = raw_group?;
        let features_iter = raw_group.try_iter().map_err(|_| {
            PyTypeError::new_err(
                "MechanismSparsityPenalty.feature_groups must be a sequence of integer sequences",
            )
        })?;
        let mut group = Vec::new();
        for raw_feature in features_iter {
            let raw_feature = raw_feature?;
            let indexed = raw_feature.call_method0("__index__").map_err(|_| {
                PyTypeError::new_err(
                    "MechanismSparsityPenalty.feature_groups must be a sequence of integer sequences",
                )
            })?;
            let feature = indexed.extract::<isize>().map_err(|_| {
                PyTypeError::new_err(
                    "MechanismSparsityPenalty.feature_groups must be a sequence of integer sequences",
                )
            })?;
            if feature < 0 {
                return Err(PyValueError::new_err(format!(
                    "MechanismSparsityPenalty.feature_groups entries must be non-negative; got {feature}"
                )));
            }
            let feature = usize::try_from(feature).map_err(|_| {
                PyValueError::new_err(format!(
                    "MechanismSparsityPenalty.feature_groups entries must be non-negative; got {feature}"
                ))
            })?;
            if !seen.insert(feature) {
                return Err(PyValueError::new_err(format!(
                    "MechanismSparsityPenalty.feature_groups feature {feature} appears more than once"
                )));
            }
            max_feature = Some(max_feature.map_or(feature, |current| current.max(feature)));
            group.push(feature);
        }
        if group.is_empty() {
            return Err(PyValueError::new_err(format!(
                "MechanismSparsityPenalty.feature_groups[{group_idx}] must not be empty"
            )));
        }
        out.push(group);
    }
    if out.is_empty() {
        return Err(PyValueError::new_err(
            "MechanismSparsityPenalty.feature_groups must not be empty",
        ));
    }
    if let Some(max_feature) = max_feature {
        for feature in 0..=max_feature {
            if !seen.contains(&feature) {
                return Err(PyValueError::new_err(format!(
                    "MechanismSparsityPenalty.feature_groups must partition contiguous features from 0; missing feature {feature}"
                )));
            }
        }
    }
    Ok(out)
}

fn set_mechanism_target_descriptor(
    py: Python<'_>,
    payload: &Bound<'_, PyDict>,
    target: &PyObject,
) -> PyResult<()> {
    let target = target.bind(py);
    if let Ok(target_name) = target.extract::<String>() {
        payload.set_item("target", target_name)?;
        return Ok(());
    }
    if let Ok(target_index) = target.extract::<isize>() {
        payload.set_item("target", target_index)?;
        return Ok(());
    }
    if let Ok(name) = target.getattr("name") {
        payload.set_item("target", name.str()?.to_str()?)?;
        return Ok(());
    }
    Err(PyTypeError::new_err(
        "analytic penalty target must be a latent block name, latent block index, or object exposing a 'name' attribute",
    ))
}

#[pyclass(module = "gamfit._rust", name = "BlockOrthogonalityPenalty")]
struct BlockOrthogonalityPenalty {
    #[pyo3(get, set)]
    target: PyObject,
    #[pyo3(get, set)]
    groups: Vec<Vec<i64>>,
    #[pyo3(get, set)]
    weight: f64,
    #[pyo3(get, set)]
    n_eff: i64,
    #[pyo3(get, set)]
    learnable: bool,
}

fn block_orthogonality_groups(groups: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<i64>>> {
    let group_iter = groups.try_iter().map_err(|_| {
        PyTypeError::new_err(
            "BlockOrthogonalityPenalty.groups must be a sequence of integer sequences",
        )
    })?;
    let mut coerced = Vec::new();
    for group in group_iter {
        let group = group.map_err(|_| {
            PyTypeError::new_err(
                "BlockOrthogonalityPenalty.groups must be a sequence of integer sequences",
            )
        })?;
        let axis_iter = group.try_iter().map_err(|_| {
            PyTypeError::new_err(
                "BlockOrthogonalityPenalty.groups must be a sequence of integer sequences",
            )
        })?;
        let mut axes = Vec::new();
        for axis in axis_iter {
            let axis = axis.map_err(|_| {
                PyTypeError::new_err(
                    "BlockOrthogonalityPenalty.groups must be a sequence of integer sequences",
                )
            })?;
            axes.push(axis.call_method0("__index__")?.extract::<i64>()?);
        }
        coerced.push(axes);
    }
    if coerced.len() < 2 {
        return Err(PyValueError::new_err(
            "BlockOrthogonalityPenalty.groups must contain at least two groups",
        ));
    }
    let mut seen = BTreeSet::new();
    for (group_idx, group) in coerced.iter().enumerate() {
        if group.is_empty() {
            return Err(PyValueError::new_err(format!(
                "BlockOrthogonalityPenalty.groups[{group_idx}] must not be empty"
            )));
        }
        for &axis in group {
            if axis < 0 {
                return Err(PyValueError::new_err(format!(
                    "BlockOrthogonalityPenalty.groups entries must be non-negative; got {axis}"
                )));
            }
            if !seen.insert(axis) {
                return Err(PyValueError::new_err(format!(
                    "BlockOrthogonalityPenalty.groups axis {axis} appears more than once"
                )));
            }
        }
    }
    let max_axis = seen.iter().next_back().copied().unwrap_or(0);
    for axis in 0..=max_axis {
        if !seen.contains(&axis) {
            return Err(PyValueError::new_err(format!(
                "BlockOrthogonalityPenalty.groups must partition contiguous axes from 0; missing axis {axis}"
            )));
        }
    }
    Ok(coerced)
}

fn block_orthogonality_target_descriptor(target: &Bound<'_, PyAny>) -> PyResult<PyObject> {
    if target.is_instance_of::<PyString>() || target.extract::<isize>().is_ok() {
        return Ok(target.clone().unbind());
    }
    if target.hasattr("to_rust_descriptor")? {
        return Ok(target.call_method0("to_rust_descriptor")?.unbind().into());
    }
    Err(PyTypeError::new_err(
        "target must be a string, integer, or object with to_rust_descriptor()",
    ))
}

#[pymethods]
impl BlockOrthogonalityPenalty {
    #[new]
    #[pyo3(signature = (groups, weight, n_eff, learnable = false, *, target = None))]
    fn new(
        py: Python<'_>,
        groups: &Bound<'_, PyAny>,
        weight: f64,
        n_eff: &Bound<'_, PyAny>,
        learnable: bool,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let groups = block_orthogonality_groups(groups)?;
        let n_eff = n_eff.call_method0("__index__")?.extract::<i64>()?;
        if weight <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "BlockOrthogonalityPenalty.weight must be > 0, got {weight}"
            )));
        }
        if n_eff <= 0 {
            return Err(PyValueError::new_err(format!(
                "BlockOrthogonalityPenalty.n_eff must be > 0, got {n_eff}"
            )));
        }
        Ok(Self {
            target: py_object_or_string_default(py, target, "t"),
            groups,
            weight,
            n_eff,
            learnable,
        })
    }

    #[classattr]
    const KIND_TAG: &'static str = "block_orthogonality";

    fn to_rust_descriptor(&self, py: Python<'_>) -> PyResult<PyObject> {
        let payload = PyDict::new(py);
        payload.set_item("kind", Self::KIND_TAG)?;
        payload.set_item(
            "target",
            block_orthogonality_target_descriptor(self.target.bind(py))?,
        )?;
        payload.set_item("groups", &self.groups)?;
        payload.set_item("weight", self.weight)?;
        payload.set_item("n_eff", self.n_eff)?;
        payload.set_item("learnable", self.learnable)?;
        Ok(payload.into())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "BlockOrthogonalityPenalty(target={}, groups={:?}, weight={}, n_eff={}, learnable={})",
            py_repr(self.target.bind(py))?,
            self.groups,
            self.weight,
            self.n_eff,
            self.learnable,
        ))
    }
}

// ---------------------------------------------------------------------------
// SheafConsistencyPenalty — cellular-sheaf consistency loss.
// ---------------------------------------------------------------------------

#[pyclass(module = "gamfit._rust", name = "SheafConsistencyPenalty")]
struct SheafConsistencyPenalty {
    inner: CoreSheafConsistencyPenalty,
    #[pyo3(get)]
    weight: f64,
    #[pyo3(get)]
    target: PyObject,
}

fn sheaf_extract_edges(edges: &Bound<'_, PyAny>) -> PyResult<Vec<(usize, usize)>> {
    let iter = edges.try_iter().map_err(|_| {
        PyTypeError::new_err(
            "SheafConsistencyPenalty.edges must be a sequence of (u, v) integer pairs",
        )
    })?;
    let mut out = Vec::new();
    for item in iter {
        let item = item.map_err(|_| {
            PyTypeError::new_err(
                "SheafConsistencyPenalty.edges must be a sequence of (u, v) integer pairs",
            )
        })?;
        let pair = item.try_iter().map_err(|_| {
            PyTypeError::new_err(
                "SheafConsistencyPenalty.edges entries must be (u, v) sequences of length 2",
            )
        })?;
        let pair_vec: Vec<i64> = pair
            .map(|x| {
                x.and_then(|v| v.call_method0("__index__")?.extract::<i64>())
                    .map_err(|_| {
                        PyTypeError::new_err(
                            "SheafConsistencyPenalty.edges entries must contain integers",
                        )
                    })
            })
            .collect::<PyResult<_>>()?;
        if pair_vec.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "SheafConsistencyPenalty.edges entries must have length 2, got {}",
                pair_vec.len()
            )));
        }
        if pair_vec[0] < 0 || pair_vec[1] < 0 {
            return Err(PyValueError::new_err(
                "SheafConsistencyPenalty.edges entries must be non-negative",
            ));
        }
        out.push((pair_vec[0] as usize, pair_vec[1] as usize));
    }
    Ok(out)
}

fn sheaf_extract_array2(obj: &Bound<'_, PyAny>, label: &str) -> PyResult<Array2<f64>> {
    let arr = obj.cast::<PyArray2<f64>>().map_err(|_| {
        PyTypeError::new_err(format!(
            "SheafConsistencyPenalty: {label} must be a 2-D numpy.ndarray of float64"
        ))
    })?;
    let readonly = arr.readonly();
    Ok(readonly.as_array().to_owned())
}

fn sheaf_extract_restrictions(
    restrictions: &Bound<'_, PyAny>,
) -> PyResult<Vec<CoreEdgeRestriction>> {
    let iter = restrictions.try_iter().map_err(|_| {
        PyTypeError::new_err("SheafConsistencyPenalty.restriction_ops must be a sequence")
    })?;
    let mut out = Vec::new();
    for (e, item) in iter.enumerate() {
        let item = item.map_err(|_| {
            PyTypeError::new_err(
                "SheafConsistencyPenalty.restriction_ops entries must be numpy arrays or (W_uv, W_vu) tuples",
            )
        })?;
        // Try direct 2-D array first → single-restriction edge.
        if item.cast::<PyArray2<f64>>().is_ok() {
            let r = sheaf_extract_array2(&item, &format!("restriction_ops[{e}]"))?;
            out.push(CoreEdgeRestriction::single(r));
            continue;
        }
        // Otherwise expect a (W_uv, W_vu) pair.
        let pair = item.try_iter().map_err(|_| {
            PyTypeError::new_err(format!(
                "SheafConsistencyPenalty.restriction_ops[{e}] must be a 2-D ndarray or a (W_uv, W_vu) tuple"
            ))
        })?;
        let parts: Vec<Bound<'_, PyAny>> = pair.collect::<PyResult<_>>()?;
        if parts.len() != 2 {
            return Err(PyValueError::new_err(format!(
                "SheafConsistencyPenalty.restriction_ops[{e}] tuple must have length 2, got {}",
                parts.len()
            )));
        }
        let r_uv = sheaf_extract_array2(&parts[0], &format!("restriction_ops[{e}].W_uv"))?;
        // Allow None for the second slot via Python's None object.
        if parts[1].is_none() {
            out.push(CoreEdgeRestriction::single(r_uv));
        } else {
            let r_vu = sheaf_extract_array2(&parts[1], &format!("restriction_ops[{e}].W_vu"))?;
            out.push(CoreEdgeRestriction::paired(r_uv, r_vu));
        }
    }
    Ok(out)
}

fn sheaf_extract_stalk_dims(stalk_dims: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let iter = stalk_dims.try_iter().map_err(|_| {
        PyTypeError::new_err(
            "SheafConsistencyPenalty.stalk_dims must be a sequence of positive integers",
        )
    })?;
    let mut out = Vec::new();
    for item in iter {
        let item = item.map_err(|_| {
            PyTypeError::new_err("SheafConsistencyPenalty.stalk_dims entries must be integers")
        })?;
        let d = item.call_method0("__index__")?.extract::<i64>()?;
        if d <= 0 {
            return Err(PyValueError::new_err(format!(
                "SheafConsistencyPenalty.stalk_dims entries must be > 0, got {d}"
            )));
        }
        out.push(d as usize);
    }
    Ok(out)
}

#[pymethods]
impl SheafConsistencyPenalty {
    #[new]
    #[pyo3(signature = (edges, restriction_ops, stalk_dims, weight = 1.0, *, target = None))]
    fn new(
        py: Python<'_>,
        edges: &Bound<'_, PyAny>,
        restriction_ops: &Bound<'_, PyAny>,
        stalk_dims: &Bound<'_, PyAny>,
        weight: f64,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if !(weight.is_finite() && weight > 0.0) {
            return Err(PyValueError::new_err(format!(
                "SheafConsistencyPenalty.weight must be > 0, got {weight}"
            )));
        }
        let edges = sheaf_extract_edges(edges)?;
        let restrictions = sheaf_extract_restrictions(restriction_ops)?;
        let stalk_dims = sheaf_extract_stalk_dims(stalk_dims)?;
        let inner = CoreSheafConsistencyPenalty::new(edges, restrictions, weight, stalk_dims)
            .map_err(PyValueError::new_err)?;
        let target_obj = py_object_or_string_default(py, target, "z");
        Ok(Self {
            inner,
            weight,
            target: target_obj,
        })
    }

    #[classattr]
    const KIND_TAG: &'static str = "sheaf_consistency";

    #[getter]
    fn total_dim(&self) -> usize {
        self.inner.total_dim()
    }

    #[getter]
    fn num_edges(&self) -> usize {
        self.inner.num_edges()
    }

    #[getter]
    fn num_vertices(&self) -> usize {
        self.inner.num_vertices()
    }

    #[getter]
    fn stalk_dims(&self) -> Vec<usize> {
        self.inner.stalk_dims().to_vec()
    }

    fn __call__<'py>(&self, s: PyReadonlyArray1<'py, f64>) -> PyResult<f64> {
        let view = s.as_array();
        if view.len() != self.inner.total_dim() {
            return Err(PyValueError::new_err(format!(
                "SheafConsistencyPenalty: input length {} != total stalk dim {}",
                view.len(),
                self.inner.total_dim()
            )));
        }
        Ok(self.inner.value(view))
    }

    fn value<'py>(&self, s: PyReadonlyArray1<'py, f64>) -> PyResult<f64> {
        self.__call__(s)
    }

    fn gradient<'py>(
        &self,
        py: Python<'py>,
        s: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let view = s.as_array();
        if view.len() != self.inner.total_dim() {
            return Err(PyValueError::new_err(format!(
                "SheafConsistencyPenalty.gradient: input length {} != total stalk dim {}",
                view.len(),
                self.inner.total_dim()
            )));
        }
        let g = self.inner.gradient(view);
        Ok(g.into_pyarray(py))
    }

    fn hessian_diag<'py>(
        &self,
        py: Python<'py>,
        s: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let view = s.as_array();
        if view.len() != self.inner.total_dim() {
            return Err(PyValueError::new_err(format!(
                "SheafConsistencyPenalty.hessian_diag: input length {} != total stalk dim {}",
                view.len(),
                self.inner.total_dim()
            )));
        }
        let h = self.inner.hessian_diag(view);
        Ok(h.into_pyarray(py))
    }

    fn hvp<'py>(
        &self,
        py: Python<'py>,
        s: PyReadonlyArray1<'py, f64>,
        v: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let sv = s.as_array();
        let vv = v.as_array();
        if sv.len() != self.inner.total_dim() || vv.len() != self.inner.total_dim() {
            return Err(PyValueError::new_err(format!(
                "SheafConsistencyPenalty.hvp: input lengths ({}, {}) != total stalk dim {}",
                sv.len(),
                vv.len(),
                self.inner.total_dim()
            )));
        }
        let hv = self.inner.hvp(sv, vv);
        Ok(hv.into_pyarray(py))
    }

    fn harmonic_modes(&self) -> PyResult<usize> {
        self.inner.harmonic_modes().map_err(PyValueError::new_err)
    }

    fn __repr__(&self) -> String {
        format!(
            "SheafConsistencyPenalty(K={}, edges={}, total_dim={}, weight={})",
            self.inner.num_vertices(),
            self.inner.num_edges(),
            self.inner.total_dim(),
            self.weight,
        )
    }
}

#[pyclass(module = "gamfit._rust", name = "AuxConditionalPriorPenalty")]
struct AuxConditionalPriorPenalty {
    #[pyo3(get, set)]
    target: PyObject,
    #[pyo3(get, set)]
    lambda_per_row: PyObject,
    #[pyo3(get, set)]
    weight: f64,
    #[pyo3(get, set)]
    n_eff: i64,
    #[pyo3(get, set)]
    learnable: bool,
}

#[pymethods]
impl AuxConditionalPriorPenalty {
    #[new]
    #[pyo3(signature = (lambda_per_row, weight, n_eff, learnable = false, *, target = None))]
    fn new(
        py: Python<'_>,
        lambda_per_row: &Bound<'_, PyAny>,
        weight: &Bound<'_, PyAny>,
        n_eff: &Bound<'_, PyAny>,
        learnable: bool,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let builtins = py.import("builtins")?;
        let weight = builtins
            .getattr("float")?
            .call1((weight,))?
            .extract::<f64>()?;
        let n_eff = builtins.getattr("int")?.call1((n_eff,))?.extract::<i64>()?;
        let lambda_per_row = aux_conditional_prior_float_array(py, lambda_per_row)?;
        validate_aux_conditional_prior_lambda(&lambda_per_row, weight, n_eff)?;
        Ok(Self {
            target: py_object_or_string_default(py, target, "t"),
            lambda_per_row: lambda_per_row.unbind(),
            weight,
            n_eff,
            learnable,
        })
    }

    #[classattr]
    const KIND_TAG: &'static str = "aux_conditional_prior";

    fn to_rust_descriptor(&self, py: Python<'_>) -> PyResult<PyObject> {
        let payload = PyDict::new(py);
        payload.set_item("kind", Self::KIND_TAG)?;
        payload.set_item("target", target_descriptor(py, self.target.bind(py))?)?;

        let array = self
            .lambda_per_row
            .bind(py)
            .extract::<PyReadonlyArrayDyn<'_, f64>>()?;
        let view = array.as_array();
        let flattened = view.iter().copied().collect::<Vec<_>>();
        payload.set_item("lambda_per_row", PyList::new(py, flattened)?)?;
        payload.set_item("lambda_per_row_shape", PyList::new(py, view.shape())?)?;
        payload.set_item("weight", self.weight)?;
        payload.set_item("n_eff", self.n_eff)?;
        payload.set_item("learnable", self.learnable)?;
        Ok(payload.into())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "AuxConditionalPriorPenalty(lambda_per_row={}, weight={}, n_eff={}, learnable={}, target={})",
            py_repr(self.lambda_per_row.bind(py))?,
            self.weight,
            self.n_eff,
            self.learnable,
            py_repr(self.target.bind(py))?,
        ))
    }

    /// Evaluate the fixed-precomputed row-precision prior value and gradient
    /// at latent block `t` of shape `(n_eff, latent_dim)`. Returns
    /// `(value, grad)` with `grad` having the same shape as `t`.
    #[pyo3(signature = (t))]
    fn value_grad<'py>(
        &self,
        py: Python<'py>,
        t: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<(f64, Py<PyArray2<f64>>)> {
        let view = t.as_array();
        let (n_rows, latent_dim) = view.dim();
        if n_rows as i64 != self.n_eff {
            return Err(PyValueError::new_err(format!(
                "AuxConditionalPriorPenalty.value_grad: t first dim {n_rows} must match n_eff={}",
                self.n_eff
            )));
        }
        if latent_dim == 0 {
            return Err(PyValueError::new_err(
                "AuxConditionalPriorPenalty.value_grad: t must have latent_dim > 0",
            ));
        }
        let lambda_array = self
            .lambda_per_row
            .bind(py)
            .extract::<PyReadonlyArray3<'_, f64>>()?;
        let lambda_owned: Array3<f64> = lambda_array.as_array().to_owned();
        let slice = PsiSlice::full(n_rows * latent_dim, Some(latent_dim));
        let n_eff_usize = usize::try_from(self.n_eff).map_err(|_| {
            py_value_error(format!(
                "AuxConditionalPriorPenalty.value_grad: n_eff={} does not fit in usize",
                self.n_eff
            ))
        })?;
        let penalty =
            RowPrecisionPriorPenalty::new(slice, lambda_owned, self.weight, n_eff_usize, false)
                .map_err(py_value_error)?;
        let flat: Array1<f64> = view.iter().copied().collect();
        let rho = Array1::<f64>::zeros(0);
        penalty.validate_rho(rho.view()).map_err(py_value_error)?;
        let value = penalty.value(flat.view(), rho.view());
        let grad_flat = penalty.grad_target(flat.view(), rho.view());
        let grad = grad_flat
            .into_shape_with_order((n_rows, latent_dim))
            .map_err(|err| {
                py_value_error(format!(
                    "AuxConditionalPriorPenalty.value_grad: gradient reshape failed: {err}"
                ))
            })?;
        Ok((value, grad.into_pyarray(py).unbind()))
    }
}

#[pyclass(module = "gamfit._rust", name = "NuclearNormPenalty")]
struct NuclearNormPenalty {
    #[pyo3(get, set)]
    target: PyObject,
    #[pyo3(get, set)]
    weight: f64,
    #[pyo3(get, set)]
    n_eff: i64,
    #[pyo3(get, set)]
    smoothing_eps: f64,
    #[pyo3(get, set)]
    max_rank: Option<i64>,
    #[pyo3(get, set)]
    learnable: bool,
}

#[pymethods]
impl NuclearNormPenalty {
    #[new]
    #[pyo3(signature = (weight, n_eff, smoothing_eps = 1.0e-6, max_rank = None, learnable = false, *, target = None))]
    fn new(
        py: Python<'_>,
        weight: f64,
        n_eff: &Bound<'_, PyAny>,
        smoothing_eps: f64,
        max_rank: Option<&Bound<'_, PyAny>>,
        learnable: bool,
        target: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let n_eff = n_eff.call_method0("__index__")?.extract::<i64>()?;
        let max_rank = match max_rank {
            Some(rank) => Some(rank.call_method0("__index__")?.extract::<i64>()?),
            None => None,
        };
        if !weight.is_finite() || weight <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "NuclearNormPenalty.weight must be > 0, got {weight}"
            )));
        }
        if n_eff <= 0 {
            return Err(PyValueError::new_err(format!(
                "NuclearNormPenalty.n_eff must be > 0, got {n_eff}"
            )));
        }
        if !(smoothing_eps > 0.0) {
            return Err(PyValueError::new_err(format!(
                "NuclearNormPenalty.smoothing_eps must be > 0, got {smoothing_eps}"
            )));
        }
        if let Some(rank) = max_rank {
            if rank <= 0 {
                return Err(PyValueError::new_err(format!(
                    "NuclearNormPenalty.max_rank must be > 0, got {rank}"
                )));
            }
        }
        Ok(Self {
            target: py_object_or_string_default(py, target, "t"),
            weight,
            n_eff,
            smoothing_eps,
            max_rank,
            learnable,
        })
    }

    #[classattr]
    const KIND_TAG: &'static str = "nuclear_norm";

    fn to_rust_descriptor(&self, py: Python<'_>) -> PyResult<PyObject> {
        let payload = PyDict::new(py);
        payload.set_item("kind", Self::KIND_TAG)?;
        payload.set_item("target", target_descriptor(py, self.target.bind(py))?)?;
        payload.set_item("weight", self.weight)?;
        payload.set_item("n_eff", self.n_eff)?;
        payload.set_item("smoothing_eps", self.smoothing_eps)?;
        payload.set_item("max_rank", self.max_rank)?;
        payload.set_item("learnable", self.learnable)?;
        Ok(payload.into())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "NuclearNormPenalty(weight={}, n_eff={}, smoothing_eps={}, max_rank={}, learnable={}, target={})",
            self.weight,
            self.n_eff,
            self.smoothing_eps,
            match self.max_rank {
                Some(rank) => rank.to_string(),
                None => "None".to_string(),
            },
            self.learnable,
            py_repr(self.target.bind(py))?,
        ))
    }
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
    module.add_function(wrap_pyfunction!(fit_penalized_multinomial_pyfunc, module)?)?;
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
    module.add_function(wrap_pyfunction!(interpolate_rows, module)?)?;
    module.add_function(wrap_pyfunction!(survival_chunk_defaults, module)?)?;
    module.add_function(wrap_pyfunction!(survival_chunk_ranges, module)?)?;
    module.add_function(wrap_pyfunction!(survival_should_chunk, module)?)?;
    module.add_function(wrap_pyfunction!(survival_chunk_iter_collect, module)?)?;
    module.add_function(wrap_pyfunction!(write_survival_csv, module)?)?;
    module.add_function(wrap_pyfunction!(survival_coerce_times, module)?)?;
    module.add_function(wrap_pyfunction!(survival_parameters_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(hazard_from_cumulative_knots, module)?)?;
    module.add_function(wrap_pyfunction!(survival_cumulative_from_survival, module)?)?;
    module.add_function(wrap_pyfunction!(survival_failure_from_survival, module)?)?;
    module.add_function(wrap_pyfunction!(survival_block, module)?)?;
    module.add_function(wrap_pyfunction!(survival_block_hazard, module)?)?;
    module.add_function(wrap_pyfunction!(survival_block_cumulative_hazard, module)?)?;
    module.add_function(wrap_pyfunction!(survival_block_failure, module)?)?;
    module.add_function(wrap_pyfunction!(survival_ffi_surface, module)?)?;
    module.add_function(wrap_pyfunction!(numeric_matrix_validate, module)?)?;
    module.add_function(wrap_pyfunction!(numeric_matrix_f64, module)?)?;
    module.add_function(wrap_pyfunction!(encoded_table_from_columns, module)?)?;
    module.add_function(wrap_pyfunction!(encoded_table_from_arrow, module)?)?;
    module.add_function(wrap_pyfunction!(marginal_slope_clip_probabilities, module)?)?;
    module.add_function(wrap_pyfunction!(column_stack_f64, module)?)?;
    module.add_function(wrap_pyfunction!(
        survival_prediction_payload_from_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(flat_to_matrix_f64, module)?)?;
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
    module.add_function(wrap_pyfunction!(build_extend_group_payload_json, module)?)?;
    module.add_function(wrap_pyfunction!(extend_model_with_group, module)?)?;
    module.add_function(wrap_pyfunction!(validate_formula_json, module)?)?;
    module.add_function(wrap_pyfunction!(
        apply_shape_constraints_to_formula,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        formula_validation_supported_by_python_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(formula_validation_repr_json, module)?)?;
    module.add_function(wrap_pyfunction!(formula_validation_html_json, module)?)?;
    module.add_function(wrap_pyfunction!(build_predict_payload_json, module)?)?;
    module.add_function(wrap_pyfunction!(build_model_predict_payload_json, module)?)?;
    module.add_function(wrap_pyfunction!(predict_table, module)?)?;
    module.add_function(wrap_pyfunction!(transformation_score_table, module)?)?;
    module.add_function(wrap_pyfunction!(latent_conditional_residual_table, module)?)?;
    module.add_function(wrap_pyfunction!(residuals_table, module)?)?;
    module.add_function(wrap_pyfunction!(ctn_required_fit_columns, module)?)?;
    module.add_function(wrap_pyfunction!(required_model_columns, module)?)?;
    module.add_function(wrap_pyfunction!(positional_prediction_headers, module)?)?;
    module.add_function(wrap_pyfunction!(predict_table_conformal, module)?)?;
    // #1098: exact Gaussian full-conformal prediction set (no calibration fold).
    module.add_function(wrap_pyfunction!(predict_table_full_conformal, module)?)?;
    // #1057: posterior-predictive replicate sampling from the fitted model.
    module.add_function(wrap_pyfunction!(generative_replicates, module)?)?;
    module.add_function(wrap_pyfunction!(generative_replicate_chunk, module)?)?;
    module.add_function(wrap_pyfunction!(predict_array, module)?)?;
    module.add_function(wrap_pyfunction!(competing_risks_cif, module)?)?;
    module.add_function(wrap_pyfunction!(
        competing_risks_prediction_payload_from_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        competing_risks_cif_from_predictions,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(build_sample_payload_json, module)?)?;
    module.add_function(wrap_pyfunction!(
        build_analytic_penalty_registry_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(sample_table, module)?)?;
    module.add_function(wrap_pyfunction!(affine_design_table, module)?)?;
    module.add_function(wrap_pyfunction!(affine_design_array, module)?)?;
    module.add_function(wrap_pyfunction!(
        build_difference_smooth_request_json,
        module
    )?)?;
    // The overcomplete K>P representation is a separate public type, not a
    // variant of the dense one; leaving it unregistered is what let two classes
    // share one `__name__` (#2567).
    module.add_function(wrap_pyfunction!(bspline_basis, module)?)?;
    module.add_function(wrap_pyfunction!(bspline_basis_derivative, module)?)?;
    module.add_function(wrap_pyfunction!(periodic_basis_with_jet, module)?)?;
    module.add_function(wrap_pyfunction!(periodic_spline_curve_basis, module)?)?;
    module.add_function(wrap_pyfunction!(cyclic_bspline_roughness_penalty, module)?)?;
    module.add_function(wrap_pyfunction!(duchon_basis_with_jet, module)?)?;
    module.add_function(wrap_pyfunction!(duchon_basis_with_jets, module)?)?;
    module.add_function(wrap_pyfunction!(duchon_basis, module)?)?;
    module.add_function(wrap_pyfunction!(matern_basis, module)?)?;
    module.add_function(wrap_pyfunction!(smoothness_penalty, module)?)?;
    module.add_function(wrap_pyfunction!(duchon_function_norm_penalty, module)?)?;
    module.add_function(wrap_pyfunction!(duchon_operator_penalties, module)?)?;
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
    module.add_function(wrap_pyfunction!(thin_plate_penalty, module)?)?;
    module.add_function(wrap_pyfunction!(resolve_basis_locations_1d, module)?)?;
    module.add_function(wrap_pyfunction!(_block_diag, module)?)?;
    module.add_function(wrap_pyfunction!(gaussian_weighted_ridge_array, module)?)?;
    module.add_function(wrap_pyfunction!(gaussian_weighted_ridge_batch, module)?)?;
    module.add_function(wrap_pyfunction!(
        gaussian_weighted_ridge_batch_backward,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(gaussian_reml_score, module)?)?;
    module.add_function(wrap_pyfunction!(tierney_kadane_normalized_score, module)?)?;
    module.add_function(wrap_pyfunction!(select_topology_table, module)?)?;
    module.add_function(wrap_pyfunction!(stacking_weights_from_log_density, module)?)?;
    module.add_function(wrap_pyfunction!(stack_topologies_gaussian, module)?)?;
    module.add_function(wrap_pyfunction!(stacked_predictive_mean, module)?)?;
    module.add_function(wrap_pyfunction!(compare_models, module)?)?;
    module.add_function(wrap_pyfunction!(gaussian_reml_fit, module)?)?;
    module.add_function(wrap_pyfunction!(gaussian_reml_fit_backward, module)?)?;
    module.add_function(wrap_pyfunction!(gaussian_reml_fit_formula_table, module)?)?;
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
    module.add_function(wrap_pyfunction!(gaussian_reml_fit_positions, module)?)?;
    module.add_function(wrap_pyfunction!(
        gaussian_reml_fit_positions_backward,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        gaussian_reml_fit_positions_batched,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        gaussian_reml_fit_positions_batched_backward,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(gaussian_reml_fit_latent, module)?)?;
    module.add_function(wrap_pyfunction!(gaussian_reml_optimize_latent, module)?)?;
    module.add_function(wrap_pyfunction!(register_analytic_penalties, module)?)?;
    module.add_function(wrap_pyfunction!(analytic_penalty_value_grad, module)?)?;
    module.add_function(wrap_pyfunction!(analytic_penalty_hvp, module)?)?;
    module.add_function(wrap_pyfunction!(manifold_exp_map, module)?)?;
    module.add_function(wrap_pyfunction!(manifold_exp_map_vjp, module)?)?;
    module.add_function(wrap_pyfunction!(manifold_log_map, module)?)?;
    module.add_function(wrap_pyfunction!(manifold_metric_tensor, module)?)?;
    module.add_function(wrap_pyfunction!(manifold_dimension, module)?)?;
    module.add_function(wrap_pyfunction!(manifold_ambient_dimension, module)?)?;
    module.add_function(wrap_pyfunction!(periodic_harmonic_basis, module)?)?;
    module.add_function(wrap_pyfunction!(
        periodic_harmonic_basis_derivative,
        module
    )?)?;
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
    module.add_function(wrap_pyfunction!(
        response_geometry_sphere_normalize_base,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(sinkhorn_circular_cost, module)?)?;
    module.add_function(wrap_pyfunction!(sinkhorn_euclidean_cost, module)?)?;
    module.add_function(wrap_pyfunction!(sinkhorn_geodesic_sphere_cost, module)?)?;
    module.add_function(wrap_pyfunction!(sinkhorn_barycenter_forward, module)?)?;
    module.add_function(wrap_pyfunction!(sinkhorn_barycenter_vjp, module)?)?;
    module.add_function(wrap_pyfunction!(numerics_sigmoid_stable, module)?)?;
    module.add_function(wrap_pyfunction!(
        response_geometry_normalize_fisher_rao,
        module
    )?)?;
    inference_instruments::register(module)?;
    crate::joint_event_ffi::register(module)?;
    crate::event_history_ffi::register(module)?;
    crate::term_realization_ffi::register(module)?;
    module.add_function(wrap_pyfunction!(gaussian_reml_fit_latent_backward, module)?)?;
    module.add_function(wrap_pyfunction!(glm_reml_fit_latent, module)?)?;
    module.add_function(wrap_pyfunction!(glm_reml_fit_latent_backward, module)?)?;
    module.add_function(wrap_pyfunction!(posterior_predict_table, module)?)?;
    module.add_function(wrap_pyfunction!(posterior_predict_bands_table, module)?)?;
    module.add_function(wrap_pyfunction!(posterior_draw_bands, module)?)?;
    module.add_function(wrap_pyfunction!(posterior_credible_interval, module)?)?;
    module.add_function(wrap_pyfunction!(posterior_coefficient_names_json, module)?)?;
    module.add_function(wrap_pyfunction!(posterior_trace_selection_json, module)?)?;
    module.add_function(wrap_pyfunction!(apply_inverse_link_array, module)?)?;
    module.add_function(wrap_pyfunction!(summary_json, module)?)?;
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
    module.add_function(wrap_pyfunction!(difference_smooth_json, module)?)?;
    module.add_function(wrap_pyfunction!(difference_smooth_rows, module)?)?;
    module.add_function(wrap_pyfunction!(
        cross_fit_shared_precision_groups_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(check_json, module)?)?;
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
    module.add_function(wrap_pyfunction!(matern_basis_gradient_streaming, module)?)?;
    module.add_function(wrap_pyfunction!(
        sphere_input_location_first_derivative,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        periodic_bspline_input_location_first_derivative,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        bspline_tensor_input_location_first_derivative,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(diagnostics_aux_richness, module)?)?;
    module.add_function(wrap_pyfunction!(diagnostics_jacobian_sparsity, module)?)?;
    module.add_function(wrap_pyfunction!(
        diagnostics_anchor_consistency_report,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(diagnostics_concat_decoder_blocks, module)?)?;
    module.add_class::<IsometryPenalty>()?;
    module.add_class::<SparsityPenalty>()?;
    module.add_class::<PyTopKActivationPenalty>()?;
    module.add_class::<SmoothThresholdPenalty>()?;
    module.add_class::<ARDPenalty>()?;
    module.add_class::<AuxConditionalPriorPenalty>()?;
    module.add_class::<IvaeRidgeMeanGauge>()?;
    module.add_class::<ParametricAuxConditionalPriorPenalty>()?;
    module.add_class::<BlockSparsityPenalty>()?;
    module.add_class::<BlockOrthogonalityPenalty>()?;
    module.add_class::<OrthogonalityPenalty>()?;
    module.add_class::<SheafConsistencyPenalty>()?;
    module.add_class::<SoftmaxAssignmentSparsityPenalty>()?;
    module.add_class::<PyOrderedBetaBernoulliPenalty>()?;
    module.add_class::<ScadMcpPenalty>()?;
    module.add_class::<TotalVariationPenalty>()?;
    module.add_class::<NuclearNormPenalty>()?;
    module.add_class::<MechanismSparsityPenalty>()?;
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
    let multinomial = fit_config
        .family
        .as_deref()
        .is_some_and(gam::families::fit_orchestration::is_multinomial_family_name);
    for (given, name) in [
        (fisher_rao_w.is_some(), "fisher_rao_w"),
        (warm_start_model.is_some(), "warm_start_from"),
    ] {
        if multinomial && given {
            return Err(format!("{name} is not supported for multinomial fits").into());
        }
    }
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
    let model = gam::Model::fit(&formula, &dataset, &fit_config)?;
    // A fitted model the engine cannot serialize breaks its own persistence
    // contract; it is not a solver failure of the fit (#2937).
    model.to_bytes().map_err(|err| {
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
    // validation error. Metadata (family / model_class / support / schema) is
    // unchanged by the baseline-θ optimization, so the payload is identical.
    let materialized = materialize_structural(&formula, &dataset, &fit_config)?;
    let (family_name, model_class, supported_by_python) = request_metadata(&materialized.request);
    let response_column = response_column_name(&formula);
    let payload = ValidationPayload {
        formula,
        family_name: family_name.to_string(),
        model_class: model_class.to_string(),
        response_column,
        columns: dataset.headers.clone(),
        n_rows: dataset.values.nrows(),
        n_columns: dataset.values.ncols(),
        supported_by_python,
    };
    serde_json::to_string(&payload)
        .map_err(|err| format!("failed to serialize validation payload: {err}"))
}

fn parse_formula_validation_payload_json(
    payload_json: &str,
) -> Result<serde_json::Map<String, serde_json::Value>, String> {
    let payload: serde_json::Value = serde_json::from_str(payload_json)
        .map_err(|err| format!("failed to parse FormulaValidation payload: {err}"))?;
    match payload {
        serde_json::Value::Object(map) => Ok(map),
        _ => Err("FormulaValidation payload must be a JSON object".to_string()),
    }
}

fn json_payload_truthy(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Null => false,
        serde_json::Value::Bool(value) => *value,
        serde_json::Value::Number(value) => {
            value.as_f64().map(|number| number != 0.0).unwrap_or(true)
        }
        serde_json::Value::String(value) => !value.is_empty(),
        serde_json::Value::Array(value) => !value.is_empty(),
        serde_json::Value::Object(value) => !value.is_empty(),
    }
}

fn python_repr_json_value(value: Option<&serde_json::Value>) -> String {
    match value {
        None | Some(serde_json::Value::Null) => "None".to_string(),
        Some(serde_json::Value::Bool(value)) => {
            if *value {
                "True".to_string()
            } else {
                "False".to_string()
            }
        }
        Some(serde_json::Value::Number(value)) => value.to_string(),
        Some(serde_json::Value::String(value)) => python_repr_string(value),
        Some(value @ serde_json::Value::Array(_)) | Some(value @ serde_json::Value::Object(_)) => {
            python_str_json_value(value)
        }
    }
}

fn python_repr_string(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('\'');
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\'' => out.push_str("\\'"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ch if ch.is_control() => {
                out.push_str(&format!("\\x{:02x}", ch as u32));
            }
            ch => out.push(ch),
        }
    }
    out.push('\'');
    out
}

fn python_str_json_value(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::Null => "None".to_string(),
        serde_json::Value::Bool(value) => {
            if *value {
                "True".to_string()
            } else {
                "False".to_string()
            }
        }
        serde_json::Value::Number(value) => value.to_string(),
        serde_json::Value::String(value) => value.clone(),
        serde_json::Value::Array(values) => {
            let inner = values
                .iter()
                .map(|value| match value {
                    serde_json::Value::String(value) => python_repr_string(value),
                    value => python_str_json_value(value),
                })
                .collect::<Vec<_>>()
                .join(", ");
            format!("[{inner}]")
        }
        serde_json::Value::Object(values) => {
            let inner = values
                .iter()
                .map(|(key, value)| {
                    format!(
                        "{}: {}",
                        python_repr_string(key),
                        match value {
                            serde_json::Value::String(value) => python_repr_string(value),
                            value => python_str_json_value(value),
                        }
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            format!("{{{inner}}}")
        }
    }
}

fn escape_html(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            ch => out.push(ch),
        }
    }
    out
}

fn predict_encoded_table_configured_impl(
    model: &FittedModel,
    source: EncodedDataset,
    interval: Option<f64>,
    covariance_mode: Option<String>,
    observation_interval: Option<bool>,
    time_grid: Option<Vec<f64>>,
) -> Result<TablePrediction, PredictError> {
    let model_class = model.predict_model_class();
    parse_covariance_mode(covariance_mode.as_deref()).map_err(PredictError::Other)?;
    // A survival prediction evaluates every row at the caller's own times when it
    // supplies them (a study reads each row's own follow-up window, not the
    // whole training range) and at the model's default grid otherwise.
    let time_grid = match time_grid {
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
    let options = PyPredictOptions {
        interval,
        time_grid,
        covariance_mode,
        observation_interval,
    };
    let expected_names = required_prediction_columns(model).map_err(PredictError::Other)?;
    let present_names = source.headers.iter().cloned().collect::<BTreeSet<_>>();
    let missing = expected_names
        .difference(&present_names)
        .map(|name| format!("missing required column '{name}'"))
        .collect::<Vec<_>>();
    if !missing.is_empty() {
        return Err(PredictError::SchemaMismatch(missing.join(" ")));
    }
    let dataset =
        dataset_with_model_schema_from_encoded(model, &source)?;
    predict_dataset_with_options_impl(model, model_class, dataset, &options)
        .map_err(PredictError::Other)
}

fn predict_array_impl(
    model: &FittedModel,
    x: ArrayView2<'_, f64>,
    options_json: Option<&str>,
) -> Result<Array2<f64>, String> {
    let model_class = model.predict_model_class();
    let dataset = dataset_from_x_array_with_model_schema(&model, x)?;
    if matches!(model_class, PredictModelClass::Survival) {
        return Err("predict_array does not support survival prediction payloads".to_string());
    }
    let options = parse_predict_options(options_json)?;
    let (columns, _provenance) = predict_columns(&model, dataset, &options)?;
    // Parity with `predict()` (#1537): with no interval requested, return the
    // single response-scale point column as an `(n, 1)` array — the Python
    // wrapper ravels it to the documented 1-D response-scale prediction vector.
    // Classes on the estimand-explicit schema name that estimand
    // `posterior_mean` (#2785); the remaining classes retain their
    // class-specific point column. `PredictModelClass::point_column` owns
    // that choice, together with `predict_columns` below.
    if let Some(curve_columns) = model.expectile_curve_columns() {
        // A joint expectile fit's point is one curve per level: `(n, K)` in
        // increasing level order, with or without an interval request.
        let n = columns
            .get(model_class.point_column())
            .map_or(0, Vec::len);
        let mut out = Array2::<f64>::zeros((n, curve_columns.len()));
        for (k, name) in curve_columns.iter().enumerate() {
            let curve = columns
                .get(name)
                .ok_or_else(|| format!("predict_array: expectile curve `{name}` missing"))?;
            out.column_mut(k).assign(&ndarray::ArrayView1::from(curve.as_slice()));
        }
        return Ok(out);
    }
    if options.interval.is_none() {
        let point_column = model_class.point_column();
        let mean = columns
            .get(point_column)
            .ok_or_else(|| format!("predict_array: response `{point_column}` column missing"))?;
        return Array2::from_shape_vec((mean.len(), 1), mean.clone())
            .map_err(|err| format!("predict_array: failed to shape mean column: {err}"));
    }
    columns_to_array(columns)
}

fn predict_dataset_with_options_impl(
    model: &FittedModel,
    model_class: PredictModelClass,
    dataset: EncodedDataset,
    options: &PyPredictOptions,
) -> Result<TablePrediction, String> {
    if matches!(model_class, PredictModelClass::Survival) {
        return predict_table_survival(model, &dataset, options);
    }
    let (columns, provenance) = predict_columns(model, dataset, options)?;
    Ok(TablePrediction::Point(PredictionPayload {
        columns,
        model_class: prediction_model_class_label(model),
        point_column: model_class.point_column(),
        point_shape: model.prediction_point_shape(),
        point_columns: model.expectile_curve_columns(),
        family: family_link_kind(&model_likelihood_spec(model)).to_string(),
        // The plain dataset predict path returns the model-based credible /
        // predictive band (or no interval at all); a conformal provenance tag
        // is only attached by the dedicated conformal predict entries.
        interval_method: None,
        // Result-owned provenance (#2296): both fields come from what the
        // evaluator reports it consumed, never from the request string. The
        // curved-link posterior-mean point is conditional by definition even
        // when the band is smoothing-corrected, so the two are separate tags.
        covariance_source: provenance
            .uncertainty
            .map(|source| source.as_str().to_string()),
        point_covariance_source: provenance.point.map(|source| source.as_str().to_string()),
        point_covariance_note: provenance.point_note,
    }))
}

/// Result-owned covariance provenance for a `predict_columns` call (#2296):
/// what the evaluator actually consumed for the point estimate and for the
/// attached SE/band. Presenters serialize these values; the request string is
/// never evidence.
#[derive(Clone, Debug, Default)]
pub(crate) struct PredictColumnsCovarianceProvenance {
    pub(crate) point: Option<gam_predict::InferenceCovarianceMode>,
    pub(crate) uncertainty: Option<gam_predict::InferenceCovarianceMode>,
    /// What the posterior-mean point is conditional on when the fit withheld its
    /// covariance (gam#2985).
    pub(crate) point_note: Option<String>,
}

fn predict_columns(
    model: &FittedModel,
    dataset: EncodedDataset,
    options: &PyPredictOptions,
) -> Result<
    (
        BTreeMap<String, Vec<f64>>,
        PredictColumnsCovarianceProvenance,
    ),
    String,
> {
    let col_map = dataset.column_map();
    // Spline-scan saved model (#1030/#1034): replay the exact Gaussian bridge
    // per row (identity link, η == mean). No design reconstruction, no
    // predictor. SE/intervals come from the exact posterior variance.
    if let Some((feature_column, fit)) = model.saved_spline_scan().map_err(String::from)? {
        // #2296: the scan bridge's exact posterior variance is conditional on
        // the profiled smoothing parameter — the COMPLETE uncertainty story
        // for this model class (lambda is profiled; no corrected object
        // exists to misrepresent). An EXPLICIT smoothing-corrected request
        // therefore refuses rather than silently delivering conditional
        // bands under a corrected policy, while the DEFAULT (no mode named)
        // resolves to the class's best-available definition and is labeled
        // `conditional` in the result-owned provenance below — never an ad
        // hoc scan label, never an unlabeled substitution.
        if options.interval.is_some()
            && parse_covariance_mode(options.covariance_mode.as_deref())?
                == Some(gam_predict::InferenceCovarianceMode::SmoothingCorrected)
        {
            return Err(
                "exact spline-scan uncertainty carries only the conditional-on-\u{3bb}\u{302} \
                 posterior variance; a smoothing-corrected (Vp) band is not persisted for \
                 scan fits (#2296). Pass covariance_mode=\"conditional\" (or omit the mode) to accept \
                 labeled conditional intervals."
                    .to_string(),
            );
        }
        let col = *col_map.get(feature_column).ok_or_else(|| {
            format!("prediction data is missing the model's feature column '{feature_column}'")
        })?;
        let n = dataset.values.nrows();
        let mut eta = Vec::with_capacity(n);
        let mut se = Vec::with_capacity(n);
        for (i, &x) in dataset.values.column(col).iter().enumerate() {
            let (m, v) = fit
                .predict(x)
                .map_err(|e| format!("spline-scan predict failed at row {i}: {e}"))?;
            eta.push(m);
            se.push(v.max(0.0).sqrt());
        }
        let mut columns = BTreeMap::<String, Vec<f64>>::new();
        columns.insert("linear_predictor_plugin".to_string(), eta.clone());
        columns.insert("mean_plugin".to_string(), eta.clone());
        columns.insert("posterior_mean".to_string(), eta.clone());
        if let Some(confidence_level) = options.interval {
            // `σ̂²` is profiled from the training data, so both bands' pivot is
            // Student-t on the scan's restricted degrees of freedom, not normal.
            let z = gam_predict::IntervalReference::StudentT {
                degrees_of_freedom: fit.residual_degrees_of_freedom(),
            }
            .central_multiplier(confidence_level)
            .map_err(|error| error.to_string())?;
            let lower: Vec<f64> = eta.iter().zip(&se).map(|(m, s)| m - z * s).collect();
            let upper: Vec<f64> = eta.iter().zip(&se).map(|(m, s)| m + z * s).collect();
            // Observation (predictive) interval (#1047): the scan IS the exact
            // Gaussian smoothing-spline posterior, so the response-scale
            // predictive variance is `Var(f(x*)) + σ²` where `Var(f(x*)) = se²`
            // is the off-knot posterior variance from the bridge and
            // `fit.sigma2` is the profiled Gaussian observation variance. The
            // confidence band uses `se` alone; the observation band inflates by
            // σ². Both scale with σ², so both read the same Student-t `z`.
            // Identity link means no response-scale transform is needed.
            if options.observation_interval.unwrap_or(false) {
                let obs_se: Vec<f64> = se
                    .iter()
                    .map(|s| (s * s + fit.sigma2).max(0.0).sqrt())
                    .collect();
                let obs_lower: Vec<f64> = eta.iter().zip(&obs_se).map(|(m, s)| m - z * s).collect();
                let obs_upper: Vec<f64> = eta.iter().zip(&obs_se).map(|(m, s)| m + z * s).collect();
                columns.insert("observation_lower".to_string(), obs_lower);
                columns.insert("observation_upper".to_string(), obs_upper);
            }
            // Identity link: the response IS the linear predictor, so both
            // scales share one posterior SD.
            columns.insert("linear_predictor_standard_error".to_string(), se.clone());
            columns.insert("posterior_mean_standard_error".to_string(), se);
            columns.insert("posterior_mean_lower".to_string(), lower);
            columns.insert("posterior_mean_upper".to_string(), upper);
        }
        return Ok((
            columns,
            PredictColumnsCovarianceProvenance {
                point: None,
                uncertainty: options
                    .interval
                    .map(|_| gam_predict::InferenceCovarianceMode::Conditional),
                point_note: None,
            },
        ));
    }
    let offset = resolve_offset_column(&dataset, &col_map, model.offset_column.as_deref())?;
    let offset_noise =
        resolve_offset_column(&dataset, &col_map, model.noise_offset_column.as_deref())?;
    // Resolve the analytic prior-weights column from the PREDICTION frame exactly
    // as `generative_replicates_impl`/`sample_replicates` does (#2077). A weighted
    // Gaussian fit has `Var(y_i) = σ²/w_i`, so the analytic observation
    // (prediction) interval's conditional response variance is per-row `σ̂²/w_i`,
    // not the pooled scalar `σ̂²` broadcast to every row. `resolve_weight_column`
    // returns unit weights when the model carried no weight column, and we only
    // forward weights when the model was actually fitted with a weight column that
    // is present in the prediction frame — so unweighted fits stay byte-identical
    // and a missing column degrades to unit weights (the correct default).
    let weight_column = model
        .weight_column
        .as_deref()
        .filter(|name| col_map.contains_key(*name));
    let observation_prior_weights = match weight_column {
        Some(_) => Some(resolve_weight_column(&dataset, &col_map, weight_column)?),
        None => None,
    };
    let predict_input = build_predict_input_for_model(
        &model,
        dataset.values.view(),
        &col_map,
        model.training_headers.as_ref(),
        &offset,
        &offset_noise,
        false,
    )?;
    let predictor = model
        .predictor()
        .map_err(|reason| format!("saved model could not construct a predictor: {reason}"))?;
    let fit = fit_result_from_saved_model_for_prediction(model)?;

    let mut columns = BTreeMap::<String, Vec<f64>>::new();
    // SPEC: the posterior mean `E[g⁻¹(Xβ)]` is *always* the default point
    // estimate (never the plug-in mode `g⁻¹(Xβ̂)`). The integral is only
    // observably distinct from the plug-in when the inverse link is curved
    // over the posterior's support, so `FittedModel::prediction_uses_posterior_mean`
    // — the single predicate shared with the CLI's `gam predict` — selects the
    // posterior-mean path for exactly those models and keeps the cheaper,
    // exact plug-in for effectively-linear ones (identity-link Gaussian, …).
    // Reported point estimates therefore match the CLI default row-for-row.
    let uses_posterior_mean = model.prediction_uses_posterior_mean();
    // Issue #342 — single uncertainty knob: `interval` is the only switch.
    // `Some(level)` means "quantify uncertainty at this coverage and return
    // SE + CI bounds"; `None` means "point predictions only". The earlier
    // overlapping `with_uncertainty` boolean has been removed: it was
    // strictly weaker than `interval` (SE is a strict subset of
    // SE + bounds), and supporting both forced callers to learn two
    // partially-redundant flags. Migration: `with_uncertainty=True` →
    // `interval=0.95`.
    //
    // Issue #398: the point prediction is a property of the model and the
    // inputs, never of whether an interval was requested — `interval` only
    // *adds* std_error/mean_lower/mean_upper columns and never shifts `mean`
    // or `linear_predictor`. That invariant holds on both axes here: the
    // posterior-mean vs plug-in choice is driven solely by the model
    // (`uses_posterior_mean`), and within each axis the interval and
    // no-interval branches report the identical point.
    //
    // User-facing column names follow issue #310: the engine's internal labels
    // ("eta", "effective_se", "effective_variance") are renamed at the FFI
    // boundary to linear_predictor / std_error, and effective_variance is
    // dropped (== std_error ** 2). The internal Rust fields keep their
    // theoretic names because they describe the math object.
    // The `(interval × curved link)` decision table is owned by
    // `gam_predict::interval_policy::resolve_prediction_request` and shared with
    // the CLI's `gam predict`. Both surfaces used to carry their own copy of
    // these four arms and had diverged (issue #2470); the FFI's copy silently
    // substituted the LINK-scale `eta_standard_error` when the response-scale SE
    // was absent, emitting a dimensionally different quantity under the
    // documented response-scale `std_error` column. The shared table refuses
    // instead, which is the CLI's rule and the correct one.
    // No mode named means the definition the fit PUBLISHES (the one
    // `summary()` prices its SEs from), never a silent substitution: the
    // result carries the resolved source (#2296, #2779). An explicit mode is
    // a requirement and refuses when the fit cannot supply it.
    let covariance_mode = parse_covariance_mode(options.covariance_mode.as_deref())?
        .unwrap_or_else(|| fit.published_covariance_mode());
    // V∞ §5: price the measure-jet terms' off-support ignorance over the RAW rows;
    // the predict input above clips the design input to the training ranges.
    // Only an interval consumes it.
    let extrapolation_variance = if options.interval.is_some() {
        model
            .measure_jet_extrapolation_variance(dataset.values.view(), &col_map)
            .map_err(String::from)?
    } else {
        None
    };
    let request = gam_predict::interval_policy::PredictionRequest {
        interval: options.interval,
        covariance_mode,
        observation_interval: options.observation_interval.unwrap_or(false),
        // Weighted-Gaussian observation band is heteroscedastic in the per-row
        // prior weight `Var(y_i) = σ̂²/w_i` (#2077); unweighted fits pass `None`
        // and stay byte-identical.
        observation_prior_weights: observation_prior_weights.clone(),
        extrapolation_variance,
        // This entry point exposes no plug-in switch, so a curved link always
        // reports the posterior mean (SPEC: it is always the default).
    };
    let resolved = gam_predict::interval_policy::resolve_prediction_request(
        &*predictor,
        &predict_input,
        &fit,
        uses_posterior_mean,
        &request,
    )
    .map_err(|err| format!("prediction failed: {err}"))?;
    let provenance = PredictColumnsCovarianceProvenance {
        point: resolved.point_covariance_source,
        uncertainty: resolved.uncertainty_covariance_source,
        point_note: resolved
            .point_covariance_provenance
            .as_ref()
            .map(gam_predict::PointCovarianceProvenance::explain),
    };
    let posterior_mean = resolved.posterior_mean.ok_or_else(|| {
        "default prediction did not produce the required posterior mean".to_string()
    })?;
    if model
        .predict_model_class()
        .publishes_estimand_explicit_schema()
    {
        // #2785: publish the complete plug-in pair and the posterior estimand
        // under names that make their different meanings explicit. In
        // particular, `mean_plugin` is exactly the inverse link of
        // `linear_predictor_plugin`; `posterior_mean` remains the SPEC-mandated
        // default point and is not generally their inverse-link image. The
        // location-scale classes are on this schema too (their scale is the
        // separate `noise_scale` column below); the class enum owns the set.
        columns.insert(
            "linear_predictor_plugin".to_string(),
            resolved.linear_predictor_plugin.to_vec(),
        );
        columns.insert("mean_plugin".to_string(), resolved.mean_plugin.to_vec());
        columns.insert("posterior_mean".to_string(), posterior_mean.to_vec());
        if let Some(eta_standard_error) = resolved.linear_predictor_standard_error {
            columns.insert(
                "linear_predictor_standard_error".to_string(),
                eta_standard_error.to_vec(),
            );
        }
        if let Some(standard_error) = resolved.posterior_mean_standard_error {
            columns.insert(
                "posterior_mean_standard_error".to_string(),
                standard_error.to_vec(),
            );
        }
        if let (Some(lower), Some(upper)) =
            (resolved.posterior_mean_lower, resolved.posterior_mean_upper)
        {
            columns.insert("posterior_mean_lower".to_string(), lower.to_vec());
            columns.insert("posterior_mean_upper".to_string(), upper.to_vec());
        }
    } else {
        // Specialised predictors retain their class-specific external schema;
        // only the shared Rust contract changed so they can consume it.
        columns.insert(
            "linear_predictor".to_string(),
            resolved.linear_predictor_plugin.to_vec(),
        );
        columns.insert("mean".to_string(), posterior_mean.to_vec());
        if let Some(standard_error) = resolved.posterior_mean_standard_error {
            columns.insert("std_error".to_string(), standard_error.to_vec());
        }
        if let (Some(lower), Some(upper)) =
            (resolved.posterior_mean_lower, resolved.posterior_mean_upper)
        {
            columns.insert("mean_lower".to_string(), lower.to_vec());
            columns.insert("mean_upper".to_string(), upper.to_vec());
        }
    }
    // The posterior mean's analytic derivative in the score column, from the
    // same posterior nodes as the point; present where the predictor has one.
    if let Some(score_derivative) = resolved.score_derivative {
        columns.insert(
            "mean_score_derivative".to_string(),
            score_derivative.mean.to_vec(),
        );
        columns.insert(
            "probit_score_derivative".to_string(),
            score_derivative.probit.to_vec(),
        );
    }
    // Observation (prediction) interval: present only when the request was made
    // AND the family exposes a conditional response variance. Separate columns
    // keep the standard schema untouched when off and never overwrite the
    // credible bounds.
    if let (Some(lower), Some(upper)) = (resolved.observation_lower, resolved.observation_upper) {
        columns.insert("observation_lower".to_string(), lower.to_vec());
        columns.insert("observation_upper".to_string(), upper.to_vec());
    }

    // Issue #365 (secondary defect): location-scale / GAMLSS families fit a
    // per-observation distribution scale (e.g. Gaussian `sigma = exp(noise η)`)
    // that was previously unreachable from Python — `predict_columns` only ever
    // emitted the location block (`mean` / `linear_predictor`), so a user could
    // fit a smooth `noise_formula` but never retrieve the scale function it
    // learned. The scale is a model property independent of the uncertainty
    // knob, so it is emitted in both branches. Families without a response-side
    // scale (single-block GLMs, binomial location-scale, survival, …) return
    // `None` from `predict_noise_scale` and contribute no column, leaving the
    // standard prediction schema untouched.
    if let Some(noise_scale) = predictor
        .predict_noise_scale(&predict_input)
        .map_err(|err| format!("noise-scale prediction failed: {err}"))?
    {
        columns.insert("noise_scale".to_string(), noise_scale.to_vec());
    }
    // A joint expectile fit publishes its level curves `E[μ] + c_k·E[σ]`.
    if let Some(curves) =
        gam_predict::joint_expectile_curves(model, &*predictor, &predict_input, &posterior_mean)
            .map_err(|err| format!("expectile curve prediction failed: {err}"))?
    {
        for (name, curve) in curves {
            columns.insert(name, curve.to_vec());
        }
    }

    Ok((columns, provenance))
}

fn predict_encoded_table_conformal_impl(
    model: &FittedModel,
    source: EncodedDataset,
    calibration_source: EncodedDataset,
    conformal_level: f64,
    options_json: Option<&str>,
) -> Result<PredictionPayload, String> {
    let options = parse_predict_options(options_json)?;
    let dataset = dataset_with_model_schema_from_encoded(&model, &source)?;
    let calibration = dataset_with_model_schema_from_encoded(&model, &calibration_source)?;
    let test_col_map = dataset.column_map();
    let test_offset =
        resolve_offset_column(&dataset, &test_col_map, model.offset_column.as_deref())?;
    let test_noise_offset = resolve_offset_column(
        &dataset,
        &test_col_map,
        model.noise_offset_column.as_deref(),
    )?;
    let calibration_col_map = calibration.column_map();
    let calibration_offset = resolve_offset_column(
        &calibration,
        &calibration_col_map,
        model.offset_column.as_deref(),
    )?;
    let calibration_noise_offset = resolve_offset_column(
        &calibration,
        &calibration_col_map,
        model.noise_offset_column.as_deref(),
    )?;
    let columns = gam_predict::conformal_routes::split_conformal_prediction_columns(
        &model,
        &gam_predict::conformal_routes::ConformalRows {
            data: dataset.values.view(),
            col_map: &test_col_map,
            offset: &test_offset,
            noise_offset: &test_noise_offset,
        },
        &gam_predict::conformal_routes::ConformalRows {
            data: calibration.values.view(),
            col_map: &calibration_col_map,
            offset: &calibration_offset,
            noise_offset: &calibration_noise_offset,
        },
        conformal_level,
        parse_covariance_mode(options.covariance_mode.as_deref())?,
        options.observation_interval.unwrap_or(false),
    )?;
    Ok(PredictionPayload {
        columns,
        model_class: prediction_model_class_label(&model),
        point_column: model.predict_model_class().point_column(),
        point_shape: model.predict_model_class().point_shape(),
        point_columns: None,
        family: family_link_kind(&model_likelihood_spec(&model)).to_string(),
        interval_method: Some(
            "split-conformal (distribution-free, finite-sample marginal coverage)".to_string(),
        ),
        covariance_source: None,
        point_covariance_source: None,
        point_covariance_note: None,
    })
}

/// A full-conformal predict failure: a schema or input rejection of either
/// table, or a conformal-route refusal or numerical failure, each kept typed
/// until it is mapped to its Python class.
enum FullConformalPredictError {
    Predict(PredictError),
    Conformal(gam_predict::conformal_routes::FullConformalError),
}

/// #1098 full-conformal prediction set at the frozen penalty — no calibration
/// fold.
///
/// Evaluated by `gam_predict::conformal_routes::full_conformal_prediction_columns`
/// on the prediction rows and the labeled rows, both projected onto the model
/// schema, with the model's offset column resolved on each.
fn predict_encoded_table_full_conformal_impl(
    model: &FittedModel,
    source: EncodedDataset,
    training_source: EncodedDataset,
    conformal_level: f64,
) -> Result<PredictionPayload, FullConformalPredictError> {
    let dataset = dataset_with_model_schema_from_encoded(model, &source)
        .map_err(FullConformalPredictError::Predict)?;
    let training = dataset_with_model_schema_from_encoded(model, &training_source)
        .map_err(FullConformalPredictError::Predict)?;
    let test_col_map = dataset.column_map();
    let training_col_map = training.column_map();
    let test_offset =
        resolve_offset_column(&dataset, &test_col_map, model.offset_column.as_deref()).map_err(
            |err| FullConformalPredictError::Predict(PredictError::Other(err.to_string())),
        )?;
    let training_offset =
        resolve_offset_column(&training, &training_col_map, model.offset_column.as_deref())
            .map_err(|err| {
                FullConformalPredictError::Predict(PredictError::Other(err.to_string()))
            })?;
    let columns = gam_predict::conformal_routes::full_conformal_prediction_columns(
        model,
        &gam_predict::conformal_routes::DesignRows {
            data: dataset.values.view(),
            col_map: &test_col_map,
            offset: &test_offset,
        },
        &gam_predict::conformal_routes::DesignRows {
            data: training.values.view(),
            col_map: &training_col_map,
            offset: &training_offset,
        },
        conformal_level,
    )
    .map_err(FullConformalPredictError::Conformal)?;
    let likelihood = model_likelihood_spec(&model);
    let interval_method = if likelihood.is_gaussian_identity() {
        format!(
            "full-conformal with REML re-selection of the smoothing strength on the \
             augmented rows (finite-sample ≥{:.0}% coverage wherever \
             conformal_certificate ≥ 0 under exchangeable supplied rows and a symmetric \
             fitting map; numerical enclosures can over-cover; a negative code refuses \
             that guarantee. Empty sets retain NaN bounds and zero components; finite \
             endpoint membership is conformal_lower_closed/conformal_upper_closed)",
            conformal_level * 100.0
        )
    } else {
        format!(
            "full-conformal by certified augmented refits and per-label LAML re-selection \
             for one-strength Bernoulli models \
             (conservative numerical enclosure at nominal {:.0}% marginal coverage under \
             exchangeable supplied rows and a fixed symmetric fitting map; independent tie \
             randomization; conformal_certificate 1 for Bernoulli re-selection, 2 for a \
             frozen map with no selected strength, and a negative code for a refused \
             guarantee; endpoint membership is reported by \
             conformal_lower_closed/conformal_upper_closed)",
            conformal_level * 100.0
        )
    };
    Ok(PredictionPayload {
        columns,
        model_class: prediction_model_class_label(&model),
        point_column: model.predict_model_class().point_column(),
        point_shape: model.predict_model_class().point_shape(),
        point_columns: None,
        family: family_link_kind(&likelihood).to_string(),
        interval_method: Some(interval_method),
        covariance_source: None,
        point_covariance_source: None,
        point_covariance_note: None,
    })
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
    let payload = detach_typed_py_result(
        py,
        "predict_table_full_conformal",
        move || {
            predict_encoded_table_full_conformal_impl(&model, dataset, training, conformal_level)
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
    prediction_payload_into_py(py, payload)
}

/// #1057 Posterior-predictive replicate sampling — `model.sample_replicates`.
///
/// Draws `n_draws` synthetic response vectors from the fitted predictive
/// distribution via `gam::inference::generative`:
///   1. Run the plug-in predictor to get `mean` (response scale).
///   2. Derive the `NoiseModel` from the saved `LikelihoodSpec` + fitted
///      dispersion (`standard_deviation` / `likelihood_scale`).
///   3. Draw the seekable, independently seeded global replicate range.
///
/// Returns a row-major flat `Vec<f64>` of shape `(n_draws, n_rows)` plus the
/// two dimensions, so the Python side can reshape into a numpy array without
/// a copy. Family/model-class capability dispatch lives in `gam-predict`; this
/// FFI boundary never keeps its own allowlist or substitutes a different fit.
#[pyfunction]
fn generative_replicates(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    headers: Vec<String>,
    rows: PyRef<'_, PyEncodedTable>,
    n_draws: usize,
    seed: u64,
) -> PyResult<PyObject> {
    let model = Arc::clone(&model.model);
    rows.require_headers(&headers).map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    let result =
        py.detach_on_pool(|| generative_replicates_encoded_impl(&model, dataset, 0, n_draws, seed));
    match result {
        Ok((flat, n_rows)) => {
            let arr = ndarray::Array2::<f64>::from_shape_vec((n_draws, n_rows), flat)
                .map_err(|e| py_value_error(format!("generative_replicates reshape: {e}")))?;
            Ok(arr.into_pyarray(py).into_any().unbind())
        }
        Err(e) => Err(py_value_error(e)),
    }
}

/// Seekable bounded-memory chunk of the saved-model replicate stream.
///
/// Each global draw index owns an independent deterministic RNG stream, so
/// adjacent calls concatenate bit-for-bit to `generative_replicates` and the
/// caller may change chunk size without changing any draw.
#[pyfunction]
fn generative_replicate_chunk(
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
    let dataset = rows.dataset.clone();
    let result = py.detach_on_pool(|| {
        generative_replicates_encoded_impl(&model, dataset, draw_start, n_draws, seed)
    });
    match result {
        Ok((flat, n_rows)) => {
            let array = ndarray::Array2::<f64>::from_shape_vec((n_draws, n_rows), flat).map_err(
                |error| py_value_error(format!("generative_replicate_chunk reshape: {error}")),
            )?;
            Ok(array.into_pyarray(py).into_any().unbind())
        }
        Err(error) => Err(py_value_error(error)),
    }
}

fn generative_replicates_encoded_impl(
    model: &FittedModel,
    source: EncodedDataset,
    draw_start: usize,
    n_draws: usize,
    seed: u64,
) -> Result<(Vec<f64>, usize), String> {
    use gam::inference::generative::sampleobservation_seeded_replicates;
    let dataset = dataset_with_model_schema_from_encoded(&model, &source)?;
    let col_map = dataset.column_map();
    let offset = resolve_offset_column(&dataset, &col_map, model.offset_column.as_deref())?;
    let offset_noise =
        resolve_offset_column(&dataset, &col_map, model.noise_offset_column.as_deref())?;
    // `None` means the SAVED fit is genuinely unweighted. A saved weight-column
    // name must resolve in the requested rows; changing it to unit weights would
    // change the fitted Gaussian observation law `sigma^2 / w_i`.
    let prior_weights = match model.weight_column.as_deref() {
        Some(column) => Some(resolve_weight_column(&dataset, &col_map, Some(column))?),
        None => None,
    };
    let spec = gam_predict::generative_spec_for_saved_model(
        &model,
        gam_predict::SavedGenerativeInput {
            data: dataset.values.view(),
            col_map: &col_map,
            training_headers: model.training_headers.as_ref(),
            offset: &offset,
            offset_noise: &offset_noise,
            noise_offset_supplied: model.noise_offset_column.is_some(),
            prior_weights: prior_weights.as_ref(),
        },
    )
    .map_err(|error| format!("generative_replicates: {error}"))?;
    let n_rows = spec.nobs();
    let draws = sampleobservation_seeded_replicates(&spec, draw_start, n_draws, seed)
        .map_err(|e| format!("generative_replicates: sampling failed: {e}"))?;
    Ok((draws.into_raw_vec_and_offset().0, n_rows))
}

fn columns_to_array(columns: BTreeMap<String, Vec<f64>>) -> Result<Array2<f64>, String> {
    let ordered = ordered_prediction_column_entries(columns);
    let n_cols = ordered.len();
    let n_rows = ordered.first().map(|(_, values)| values.len()).unwrap_or(0);
    let mut out = Array2::<f64>::zeros((n_rows, n_cols));
    for (j, (_, values)) in ordered.into_iter().enumerate() {
        if values.len() != n_rows {
            return Err("prediction columns have inconsistent lengths".to_string());
        }
        for (i, value) in values.into_iter().enumerate() {
            out[[i, j]] = value;
        }
    }
    Ok(out)
}

fn ordered_prediction_column_entries(
    mut columns: BTreeMap<String, Vec<f64>>,
) -> Vec<(String, Vec<f64>)> {
    // Single source of truth for the user-facing column order; the numpy
    // (Array2) path and the Python dict path (`prediction_payload_into_py`)
    // must agree, so both read `PREFERRED_PREDICTION_COLUMNS`. The columns are
    // moved, never copied.
    let mut out = Vec::with_capacity(columns.len());
    for key in PREFERRED_PREDICTION_COLUMNS.iter().copied() {
        if let Some(entry) = columns.remove_entry(key) {
            out.push(entry);
        }
    }
    out.extend(columns);
    out
}

/// A table prediction as the engine produced it. Point payloads cross to
/// Python as a dict of numpy columns; survival and competing-risks payloads
/// keep their structured serializers and are decoded here, in Rust, so every
/// `predict_table` result reaches Python as the same kind of object.
enum TablePrediction {
    Point(PredictionPayload),
    Survival(String),
    CompetingRisks(String),
}

impl TablePrediction {
    fn into_py(self, py: Python<'_>) -> PyResult<PyObject> {
        let (decoded, class) = match self {
            Self::Point(payload) => return prediction_payload_into_py(py, payload),
            Self::Survival(raw) => (
                survival_prediction_payload_from_json(py, &raw)?,
                "survival_prediction",
            ),
            Self::CompetingRisks(raw) => (
                competing_risks_prediction_payload_from_json(py, &raw)?,
                "competing_risks_prediction",
            ),
        };
        decoded.bind(py).cast::<PyDict>()?.set_item("class", class)?;
        Ok(decoded)
    }
}

/// Hand a point payload to Python without a JSON round trip: scalar metadata
/// as `str` values and `columns` as an insertion-ordered dict of float64
/// arrays, each built from its moved `Vec<f64>` without a copy. Optional
/// provenance keys are present only when set, matching the omitted-when-`None`
/// wire shape the payload has always had.
fn prediction_payload_into_py(py: Python<'_>, payload: PredictionPayload) -> PyResult<PyObject> {
    let PredictionPayload {
        columns,
        model_class,
        point_column,
        point_shape,
        point_columns,
        family,
        interval_method,
        covariance_source,
        point_covariance_source,
        point_covariance_note,
    } = payload;
    let out = PyDict::new(py);
    out.set_item("model_class", model_class)?;
    out.set_item("point_column", point_column)?;
    out.set_item("point_shape", point_shape)?;
    if let Some(point_columns) = point_columns {
        out.set_item("point_columns", point_columns)?;
    }
    out.set_item("family", family)?;
    for (key, value) in [
        ("interval_method", interval_method),
        ("covariance_source", covariance_source),
        ("point_covariance_source", point_covariance_source),
        ("point_covariance_note", point_covariance_note),
    ] {
        if let Some(value) = value {
            out.set_item(key, value)?;
        }
    }
    let ordered = PyDict::new(py);
    for (key, values) in ordered_prediction_column_entries(columns) {
        ordered.set_item(key, values.into_pyarray(py))?;
    }
    out.set_item("columns", ordered)?;
    Ok(out.into_any().unbind())
}

fn parse_sample_options(options_json: Option<&str>) -> Result<PySampleOptions, String> {
    match options_json {
        Some(raw) if !raw.trim().is_empty() => serde_json::from_str(raw)
            .map_err(|err| format!("failed to parse sample options json: {err}")),
        _ => Ok(PySampleOptions::default()),
    }
}

fn resolve_nuts_config(model: &FittedModel, options: PySampleOptions) -> NutsConfig {
    // Mirror the CLI's adaptive sizing: NUTS draws needed grow with the
    // coefficient count, so we anchor on the saved beta length.
    let n_base_params = model
        .fit_result
        .as_ref()
        .map(|fr| fr.beta.len())
        .unwrap_or(0);
    let adaptive = NutsConfig::for_dimension(n_base_params);
    NutsConfig {
        n_samples: options.samples.unwrap_or(adaptive.n_samples),
        seed: options.seed.unwrap_or(adaptive.seed),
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

#[derive(Deserialize)]
struct PosteriorCoefficientNamesRequest {
    coefficient_names: Option<serde_json::Value>,
    n_coeffs: usize,
}

fn coefficient_name_from_json(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::String(name) => name.clone(),
        other => other.to_string(),
    }
}

fn default_coefficient_names(n_coeffs: usize) -> Vec<String> {
    (0..n_coeffs).map(|j| format!("beta_{j}")).collect()
}
