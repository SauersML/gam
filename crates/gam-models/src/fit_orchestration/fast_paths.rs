//! Which requests the exact spline scan and the residual cascade fit.

use super::*;
use gam_problem::FailureCategory;

/// An exact smoothing-spline scan refusal, under its category.
pub(super) fn spline_scan_failure(error: gam_solve::spline_scan::SplineScoreProofError) -> WorkflowError {
    use gam_solve::spline_scan::SplineScoreProofError as E;
    let category = match &error {
        E::InnovationContainsZero { .. }
        | E::NonPositiveInnovation { .. }
        | E::NonPositiveProfileResidual { .. }
        | E::InvalidArithmetic { .. }
        | E::AccumulatorDiverged { .. } => FailureCategory::Numerical,
        E::InvalidInput(_) => FailureCategory::Input,
        E::MissingEndpointCertificate { .. }
        | E::GlobalValueOrderingUnresolved { .. }
        | E::OptimumKktUncertified { .. }
        | E::Search(_) => FailureCategory::Convergence,
        // Prose from several kinds of computation.
        E::Computation(_) => FailureCategory::Unclassified,
    };
    raised_fit_failure(category, error.to_string())
}

/// A residual-cascade proof or convergence refusal, under its category.
pub(super) fn residual_cascade_failure(
    error: gam_solve::residual_cascade::ResidualCascadeError,
) -> WorkflowError {
    use gam_solve::residual_cascade::ResidualCascadeError as E;
    let category = match &error {
        // "Invalid input or a numerical failure": prose from two kinds.
        E::Computation(_) => FailureCategory::Unclassified,
        E::RemlScoreProofUnavailable { .. }
        | E::RemlOptimumResolutionFlat { .. }
        | E::RemlScoreSearchUndecomposable { .. }
        | E::RemlValueOrderingUnresolved { .. }
        | E::Underresolved { .. } => FailureCategory::Convergence,
    };
    raised_fit_failure(category, error.to_string())
}

/// The one smooth of a request an exact fast path may take: a Gaussian identity
/// fit of a single unconstrained smooth, with no other term, no offset, positive
/// finite weights, a finite response and none of the link, constraint, prior or
/// latent-coordinate machinery that only the dense path carries.
fn lone_gaussian_smooth<'r>(
    request: &'r StandardFitRequest<'_>,
) -> Option<&'r gam_terms::smooth::SmoothTermSpec> {
    let StandardFitRequest { options, spec, .. } = request;
    let [term] = spec.smooth_terms.as_slice() else {
        return None;
    };
    let eligible = request.family.is_gaussian_identity()
        && request.wiggle.is_none()
        && request.latent_coord.is_none()
        && request.coefficient_groups.is_empty()
        && request.penalty_block_gamma_priors.is_empty()
        && options.latent_cloglog.is_none()
        && options.mixture_link.is_none()
        && options.sas_link.is_none()
        && options.linear_constraints.is_none()
        && !options.firth_bias_reduction
        && options.nullspace_dims.is_empty()
        && spec.linear_terms.is_empty()
        && spec.random_effect_terms.is_empty()
        && term.shape.is_none()
        && term.joint_null_rotation.is_none()
        && request.y.len() == request.data.nrows()
        && request.y.iter().all(|value| value.is_finite())
        && request.offset.iter().all(|&value| value == 0.0)
        && request.weights.iter().all(|&weight| weight.is_finite() && weight > 0.0);
    eligible.then_some(term)
}

/// Detection seam for the exact O(n) cubic-smoothing-spline fast path.
///
/// This is the EARLIEST point in the standard workflow where a materialized
/// fit request carries everything needed to prove the model is exactly the
/// problem the scan solves: a Gaussian likelihood with identity link over
/// `intercept + one 1-D cubic-class penalized smooth` — i.e. the penalized
/// least-squares problem `min Σ w_i (y_i − f(x_i))² + λ∫f″²` with an
/// unpenalized `{1, x}` null space. The Kalman/RTS scan computes that
/// posterior (mean, pointwise variance, exact diffuse REML for λ) in O(n) per
/// λ-trial instead of the dense design/Gram O(n·k²) + O(k³) route.
///
/// Returns `Some` only when ALL of the following hold; everything else falls
/// through to the dense path:
/// - family is Gaussian + identity link;
/// - no link wiggle, no latent coordinates, no coefficient groups, no penalty
///   hyperpriors, no linear/box constraints, no Firth, no externally
///   injected null-space dims;
/// - the term collection is exactly one smooth term — no linear terms, no
///   random effects, no by-variables / factor interactions;
/// - that smooth is a plain 1-D B-spline whose penalty order is compatible
///   with the exact scan and whose null space is unshrunk
///   (`double_penalty=false`). `double_penalty` (mgcv `select = TRUE`) on a free
///   B-spline emits a second REML coordinate — the Marra & Wood (2011) null-space
///   shrinkage block — that the scan cannot represent (its polynomial null space
///   is an improper diffuse prior it can never shrink); routing such a fit
///   through the scan would silently drop that penalty and select λ from the
///   bending penalty alone, which is exactly the EDF inflation #1266 reports.
///   Those fits fall through to the dense two-rho path, which owns both penalties
///   jointly. Natural cubic regression (`bs="cr"`) terms also fall
///   through: their knot-value parameterization is a finite-rank regression
///   spline, not the scan's full smoothing-spline state-space posterior;
/// - the offset is identically zero and every weight is finite and positive;
/// - at least `order + 1` distinct finite abscissae (the scan's `order`
///   diffuse innovations plus one proper innovation to profile σ²).
///
/// λ-mapping note: the scan's penalty is exactly `λ∫f″²` (state-space
/// `q = 1/λ` at unit σ²). The dense 1-D B-spline path penalizes the same
/// cubic class through a reduced-rank discrete-difference Gram whose
/// normalization differs by a basis-dependent constant, so a λ selected by
/// one parameterization does not transfer numerically to the other. The scan
/// therefore always re-selects λ by its own exact diffuse REML criterion
/// (the optimizer of the same restricted likelihood, expressed in the scan's
/// parameterization); user-pinned smoothing parameters are not representable
/// at this seam (the formula DSL exposes none for this term class), so no
/// pinned-λ mapping arises.
///
/// Only two identifiability policies are eligible: `none` and sum-to-zero
/// centring. Each removes at most the constant, and the intercept puts it
/// back, so the model spans the same `{1, x, …} ⊕ wiggle` the scan solves.
/// Linear-trend removal (`identifiability="linear"`) takes the `x` direction
/// out of the model. Design-column orthogonality and a frozen transform can
/// impose any constraint. The scan honours none of these, so they fall through
/// to the dense path (#3870).
pub fn spline_scan_fast_path(request: &StandardFitRequest<'_>) -> Option<SplineScanInputs> {
    let term = lone_gaussian_smooth(request)?;
    let gam_terms::smooth::SmoothBasisSpec::BSpline1D {
        feature_col,
        spec: bspec,
    } = &term.basis
    else {
        return None;
    };
    // Smoothing-spline order m = penalty_order ∈ {1, 2, 3}. The exact scan
    // integrates the order-m integrated-Wiener prior whose natural spline has
    // degree 2m−1 (m=1 → linear, m=2 → cubic, m=3 → quintic), so require that
    // degree to match user intent. The de Jong exact diffuse leading-block
    // smoother (#1044) handles the m−1 partially-diffuse leading nodes for all
    // m ≤ MAX_ORDER; m > MAX_ORDER falls through to the dense path.
    let order = bspec.penalty_order;
    // Double-penalty (mgcv `select = TRUE`) is NOT representable by the scan and
    // must fall through to the dense two-rho path (#1266). On a free B-spline the
    // double penalty emits a *second* REML coordinate — the Marra & Wood (2011)
    // null-space shrinkage block, in its function-space form `G Z (ZᵀGZ)⁻¹ ZᵀG`
    // with `G` the basis Gram (see `bspline_penalty_candidates`) —
    // whose entire purpose is to let REML shrink the unpenalized `{1, x, …}`
    // polynomial null space toward `EDF → 0` for an unsupported term. The scan,
    // by construction, carries that null space as an *improper diffuse* prior it
    // can never shrink (its EDF floor is the null-space dimension `order`), so
    // routing a `double_penalty` fit through it silently DROPS the second penalty
    // and selects λ from the single bending penalty alone. The scan's own exact
    // diffuse REML then genuinely prefers a mildly wiggly fit at finite λ for
    // some noise realizations (an interior REML optimum, EDF ≈ 3–4), which is the
    // EDF inflation #1266 reports. The dense path owns both penalties jointly and
    // its outer REML, seeded into the over-smoothing basin, drives the null space
    // out (EDF → null-space dim) when the data are truly polynomial. Excluding
    // `double_penalty` here keeps such a fit on the dense path; single-penalty
    // and boundary-conditioned single-penalty B-splines keep the exact O(n) scan.
    if !(1..=3).contains(&order)
        || bspec.degree != 2 * order - 1
        || bspec.double_penalty
        || !matches!(
            bspec.identifiability,
            gam_terms::basis::BSplineIdentifiability::None
                | gam_terms::basis::BSplineIdentifiability::WeightedSumToZero { .. }
        )
        || !bspec.boundary_conditions.is_free()
        || !matches!(bspec.boundary, gam_terms::basis::OneDimensionalBoundary::Open)
        || matches!(
            bspec.knotspec,
            gam_terms::basis::BSplineKnotSpec::PeriodicUniform { .. }
        )
        // `bs="cr"` materialises a `NaturalCubicRegression` value-knot
        // spec: a Lancaster–Salkauskas cubic-regression basis whose columns
        // index `f(x*_i)` at `k` quantile knots — a genuinely DIFFERENT finite
        // basis (and hence a different penalized posterior) from the free
        // integrated-Wiener natural spline the exact scan solves on the raw data
        // points. The scan builds its own knots from `x` and ignores this spec,
        // so routing a cr fit through it would silently solve the wrong model and
        // (per #1844) return a non-`Standard` `SplineScan` result the predict-time
        // design replay cannot reconstruct. Keep cr/cs on the dense path.
        || matches!(
            bspec.knotspec,
            gam_terms::basis::BSplineKnotSpec::NaturalCubicRegression { .. }
        )
    {
        return None;
    }
    if *feature_col >= request.data.ncols() {
        return None;
    }
    let x: Vec<f64> = request.data.column(*feature_col).iter().copied().collect();
    let y: Vec<f64> = request.y.iter().copied().collect();
    let w: Vec<f64> = request.weights.iter().copied().collect();
    if x.iter().any(|v| !v.is_finite()) {
        return None;
    }
    // The diffuse polynomial null space consumes `order` innovations; the scan
    // needs at least one proper innovation beyond them to profile σ².
    let mut sorted = x.clone();
    sorted.sort_by(f64::total_cmp);
    sorted.dedup();
    if sorted.len() < order + 1 {
        return None;
    }
    Some(SplineScanInputs { x, y, w, order })
}

/// Whether the `n x K` design of an automatically sized radial smooth is past
/// the basis layer's memory budget, so that the dense fit cannot hold it.
fn past_dense_kernel_cliff(n: usize, d: usize) -> bool {
    let bytes = n
        .saturating_mul(gam_terms::basis::default_num_centers(n, d))
        .saturating_mul(std::mem::size_of::<f64>());
    bytes > gam_terms::basis::SPATIAL_CENTER_CENTER_MAX_BYTES
}

/// Map a Duchon/Matérn smoothness order onto the cascade's Sobolev order,
/// clamped into the Wendland-(3,1) native window `(d/2, (d+3)/2]` (issue
/// caveat 1: the multilevel frame can only represent up to `H^{(d+3)/2}`).
fn cascade_sobolev_order(requested: f64, d: usize) -> f64 {
    let lo = d as f64 / 2.0;
    let hi = (d as f64 + 3.0) / 2.0;
    // Nudge strictly inside the open lower bound when the request lands on it.
    let eps = 1e-6 * (hi - lo);
    requested.clamp(lo + eps, hi)
}

/// Structural signature of a residual-cascade-eligible request: the scattered
/// radial smooth's coordinate columns and the Sobolev order it requests
/// (before the Wendland native-window clamp). Produced by
/// [`residual_cascade_structural_signature`]; carries no size information.
#[derive(Clone, Debug, PartialEq)]
pub struct ResidualCascadeSignature {
    pub feature_cols: Vec<usize>,
    pub requested_sobolev_order: f64,
}

/// Every eligibility rule of [`residual_cascade_fast_path`] except its size gate:
/// one Gaussian Duchon or Matérn smooth of two or three coordinates that asks for
/// nothing the cascade would drop. The cascade fits in open coordinates under a
/// unit metric at its own resolution, so a periodic axis, per-axis length scales,
/// a chosen `length_scale=` and a chosen `centers=` all stay on the dense path.
///
/// Separate from the size gate so that each rule can be tested at small `n`
/// (#3550).
pub fn residual_cascade_structural_signature(
    request: &StandardFitRequest<'_>,
) -> Option<ResidualCascadeSignature> {
    let term = lone_gaussian_smooth(request)?;
    let (feature_cols, requested_s, centers, length_scale, periodic, aniso) = match &term.basis {
        gam_terms::smooth::SmoothBasisSpec::Duchon {
            feature_cols, spec, ..
        } => {
            // The native order is `p + s`: the polynomial nullspace degree plus the
            // spectral power (kernel exponent `2(p+s) − d`).
            let p = match spec.nullspace_order {
                gam_terms::basis::DuchonNullspaceOrder::Zero => 0.0,
                gam_terms::basis::DuchonNullspaceOrder::Linear => 1.0,
                gam_terms::basis::DuchonNullspaceOrder::Degree(k) => k as f64,
            };
            (
                feature_cols,
                spec.power + p,
                &spec.center_strategy,
                spec.length_scale,
                spec.periodic.as_deref(),
                spec.aniso_log_scales.as_deref(),
            )
        }
        gam_terms::smooth::SmoothBasisSpec::Matern {
            feature_cols, spec, ..
        } => (
            // Smoothness ν has native order `ν + d/2`.
            feature_cols,
            spec.nu.half_integer_value() + feature_cols.len() as f64 / 2.0,
            &spec.center_strategy,
            Some(spec.length_scale),
            spec.periodic.as_deref(),
            spec.aniso_log_scales.as_deref(),
        ),
        _ => return None,
    };
    if !gam_terms::basis::center_strategy_is_auto(centers)
        || length_scale.is_some_and(|scale| scale.is_fixed())
        || periodic.is_some_and(|axes| axes.iter().any(Option::is_some))
        || aniso.is_some()
    {
        return None;
    }
    let d = feature_cols.len();
    if !(2..=3).contains(&d) {
        return None;
    }
    if feature_cols.iter().any(|&c| {
        c >= request.data.ncols() || request.data.column(c).iter().any(|v| !v.is_finite())
    }) {
        return None;
    }
    Some(ResidualCascadeSignature {
        feature_cols: feature_cols.to_vec(),
        requested_sobolev_order: requested_s,
    })
}

/// The inputs of the O(n log n) multiresolution residual cascade (#1032) when it
/// fits this request, else `None`.
///
/// The cascade is a different estimator from the radial smooth the formula names,
/// with a multilevel Wendland frame for a basis. It stands in only where the dense
/// design cannot be held, and the fit says so. A refusal by the cascade itself is
/// the fit's error.
pub fn residual_cascade_fast_path(
    request: &StandardFitRequest<'_>,
) -> Option<ResidualCascadeInputs> {
    let signature = residual_cascade_structural_signature(request)?;
    let d = signature.feature_cols.len();
    if !past_dense_kernel_cliff(request.y.len(), d) {
        return None;
    }
    let coords: Vec<Vec<f64>> = signature
        .feature_cols
        .iter()
        .map(|&c| request.data.column(c).iter().copied().collect())
        .collect();
    let y: Vec<f64> = request.y.iter().copied().collect();
    let w: Vec<f64> = request.weights.iter().copied().collect();
    let metric = vec![1.0_f64; d];
    let sobolev_s = cascade_sobolev_order(signature.requested_sobolev_order, d);
    Some(ResidualCascadeInputs {
        coords,
        y,
        w,
        metric,
        sobolev_s,
    })
}

#[cfg(test)]
mod residual_cascade_geometry_tests {
    use super::*;

    /// Deterministic scattered 2-D sample on the unit square.
    fn scattered_2d(n: usize) -> Dataset {
        let golden = 0.618_033_988_749_894_9_f64;
        let root2 = std::f64::consts::SQRT_2.fract();
        let rows = (0..n)
            .map(|i| {
                let a = ((i + 1) as f64 * golden).fract();
                let b = ((i + 1) as f64 * root2).fract();
                let u = ((i + 3) as f64 * golden).fract();
                let y = (std::f64::consts::TAU * a).sin() * (std::f64::consts::TAU * b).cos()
                    + 0.1 * (u - 0.5);
                csv::StringRecord::from(vec![a.to_string(), b.to_string(), y.to_string()])
            })
            .collect();
        let headers = ["x1", "x2", "y"].into_iter().map(String::from).collect();
        gam_data::encode_recordswith_inferred_schema(headers, rows).expect("encode fixture")
    }

    fn gaussian(scale_dimensions: bool) -> FitConfig {
        FitConfig {
            family: Some("gaussian".to_string()),
            scale_dimensions,
            ..FitConfig::default()
        }
    }

    fn standard_request<'a>(
        formula: &str,
        data: &'a Dataset,
        config: &FitConfig,
    ) -> StandardFitRequest<'a> {
        let mat = materialize(formula, data, config).expect("materialize");
        let FitRequest::Standard(request) = mat.request else {
            panic!("`{formula}` must materialize as a standard request");
        };
        request
    }

    /// The cascade fits open coordinates under a unit metric. A term that asks
    /// for learned per-axis length scales must stay on the dense radial path,
    /// whether it asks per term or through the global flag; the isotropic
    /// control on the same data stays eligible.
    #[test]
    fn anisotropic_radial_smooth_is_not_a_cascade_candidate() {
        let data = scattered_2d(600);
        for formula in ["y ~ duchon(x1, x2)", "y ~ matern(x1, x2)"] {
            let control = standard_request(formula, &data, &gaussian(false));
            assert!(
                residual_cascade_structural_signature(&control).is_some(),
                "`{formula}` (isotropic) is the eligible control"
            );
            let global = standard_request(formula, &data, &gaussian(true));
            assert!(
                residual_cascade_structural_signature(&global).is_none(),
                "`{formula}` with scale_dimensions must not take the unit-metric cascade"
            );
        }
        let per_term = standard_request(
            "y ~ duchon(x1, x2, scale_dims=true)",
            &data,
            &gaussian(false),
        );
        assert!(
            residual_cascade_structural_signature(&per_term).is_none(),
            "duchon(scale_dims=true) must not take the unit-metric cascade"
        );
    }

    /// The cascade never reads a kernel range, so a chosen one keeps the radial fit.
    #[test]
    fn radial_smooth_with_a_chosen_length_scale_is_not_a_cascade_candidate() {
        let data = scattered_2d(600);
        for basis in ["duchon", "matern"] {
            let eligible = |option: &str| {
                let formula = format!("y ~ {basis}(x1, x2{option})");
                let request = standard_request(&formula, &data, &gaussian(false));
                residual_cascade_structural_signature(&request).is_some()
            };
            assert!(eligible(""), "{basis} without a range is the eligible control");
            assert!(!eligible(", length_scale=0.3"), "{basis} dropped its length_scale");
        }
    }

    /// A wrapped axis has no representation in the cascade's open Euclidean
    /// frame, so a periodic radial spec must not be structurally eligible.
    #[test]
    fn periodic_radial_smooth_is_not_a_cascade_candidate() {
        let data = scattered_2d(600);
        for formula in ["y ~ duchon(x1, x2)", "y ~ matern(x1, x2)"] {
            let mut request = standard_request(formula, &data, &gaussian(false));
            assert!(residual_cascade_structural_signature(&request).is_some());
            match &mut request.spec.smooth_terms[0].basis {
                gam_terms::smooth::SmoothBasisSpec::Duchon { spec, .. } => {
                    spec.periodic = Some(vec![Some(1.0), None]);
                }
                gam_terms::smooth::SmoothBasisSpec::Matern { spec, .. } => {
                    spec.periodic = Some(vec![Some(1.0), None]);
                }
                _ => panic!("`{formula}` must materialize a radial basis"),
            }
            assert!(
                residual_cascade_structural_signature(&request).is_none(),
                "`{formula}` with a periodic axis must not take the open-domain cascade"
            );
        }
    }
}

#[cfg(test)]
mod spline_scan_identifiability_routing_tests {
    use super::*;
    use csv::StringRecord;
    use gam_data::encode_recordswith_inferred_schema;

    fn trend_data() -> Dataset {
        let headers: Vec<String> = ["x", "y"].iter().map(|h| h.to_string()).collect();
        let rows = (0..60)
            .map(|i| {
                let x = i as f64 / 59.0;
                let y = 2.0 * x + 0.3 * (7.0 * x).sin() + 0.05 * ((i * 37 % 11) as f64 - 5.0);
                StringRecord::from(vec![x.to_string(), y.to_string()])
            })
            .collect();
        encode_recordswith_inferred_schema(headers, rows).expect("encode")
    }

    fn routes_to_scan(identifiability: &str) -> bool {
        let data = trend_data();
        let config = FitConfig {
            family: Some("gaussian".to_string()),
            ..FitConfig::default()
        };
        let formula = format!(
            "y ~ s(x, bs=\"ps\", degree=3, penalty_order=2, double_penalty=False{identifiability})"
        );
        match materialize(&formula, &data, &config)
            .expect("materialize")
            .request
        {
            FitRequest::Standard(request) => spline_scan_fast_path(&request).is_some(),
            _ => panic!("a Gaussian s(x) formula materializes a standard request"),
        }
    }

    /// Sum-to-zero centring spans `{1, x} ⊕ wiggle` with the intercept, which
    /// is exactly the scan's model.
    #[test]
    fn centred_smooths_keep_the_scan() {
        assert!(routes_to_scan(""));
        assert!(routes_to_scan(", identifiability=\"sum_tozero\""));
    }

    /// `identifiability="linear"` removes the `x` direction, which the scan's
    /// unpenalized null space would fit back in (#3870).
    #[test]
    fn linear_trend_removal_falls_through_to_the_dense_path() {
        assert!(!routes_to_scan(", identifiability=\"linear\""));
    }
}
