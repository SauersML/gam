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

/// Derived dense-kernel cliff: the cascade auto-route fires once the dense
/// radial design the smooth would otherwise build no longer fits the basis
/// layer's declared materialization budget, so the dense `O(n·K² + K³)` kernel
/// solve cannot be formed at the resolution the data asks for and the
/// streaming cascade's `O(n·polylog)` is the only path left. Derived from the
/// dense sizing rule and a stated budget, NOT a magic `n` constant or a user
/// flag.
///
/// It used to read `default_num_centers(n, d) >= 2000`, i.e. "the center count
/// has SATURATED at its cap". That cap was one of the seven hand-set constants
/// #3149 removed, and the rule that replaced it is a resolution RATE with no
/// saturation point at all — so a saturation test against it is a branch that
/// can never fire. The fact the cliff always meant is a materialization one:
/// the dense route holds an `n x K` design of `f64`, and past
/// [`gam_terms::basis::SPATIAL_CENTER_CENTER_MAX_BYTES`] it cannot hold it.
/// At `d = 3` that crossover is `n ≈ 1.9e5`, against `n ≈ 5.1e5` under the
/// deleted cap.
fn past_dense_kernel_cliff(n: usize, d: usize) -> bool {
    let centers = gam_terms::basis::default_num_centers(n, d);
    dense_radial_design_bytes(n, centers) > gam_terms::basis::SPATIAL_CENTER_CENTER_MAX_BYTES
}

/// Bytes the dense radial route holds for its `n x centers` `f64` design, the
/// object [`past_dense_kernel_cliff`] prices. Saturating, so a width that
/// overflows `usize` reads as "does not fit" rather than wrapping to a small
/// number and reporting that it does.
fn dense_radial_design_bytes(n: usize, centers: usize) -> usize {
    n.saturating_mul(centers)
        .saturating_mul(std::mem::size_of::<f64>())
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

/// Whether a radial spec asks for geometry the cascade cannot represent. The
/// cascade fits in open Euclidean coordinates under one unit per-axis metric,
/// so a wrapped axis (`period=[…]`) or learned per-axis length scales
/// (`scale_dims=true`, `FitConfig::scale_dimensions`) would be silently
/// dropped. Such a term stays on the dense radial path, which honours both.
fn radial_geometry_leaves_cascade_metric(
    periodic: Option<&[Option<f64>]>,
    aniso_log_scales: Option<&[f64]>,
) -> bool {
    periodic.is_some_and(|axes| axes.iter().any(Option::is_some)) || aniso_log_scales.is_some()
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

/// Pure structural predicate for the O(n log n) multiresolution
/// residual-cascade fast path (issue #1032): every eligibility guard of
/// [`residual_cascade_fast_path`] EXCEPT the dense-kernel size gate. It returns
/// `Some` only when ALL of the following hold:
/// - family is Gaussian + identity link (the scattered low-d smooth the
///   cascade solves);
/// - none of the exotic-link / constraint / Firth / coefficient-group /
///   hyperprior machinery is engaged;
/// - the model is exactly one smooth term — no linear terms, no random
///   effects, no by-variables;
/// - that smooth is a scattered radial spatial smooth (`Duchon` or `Matern`)
///   over `d ∈ {2, 3}` coordinates with no shape constraint, no periodic axis
///   and no per-axis anisotropy (the cascade's open unit metric represents
///   neither);
/// - the offset is identically zero, every weight is finite and positive, and
///   every coordinate and response value is finite.
///
/// Kept separate from the size gate so each structural guard is observable on
/// its own at small `n` (issue #3550): below the cliff the full fast path is
/// `None` for every input, which would mask a mis-firing structural guard.
pub fn residual_cascade_structural_signature(
    request: &StandardFitRequest<'_>,
) -> Option<ResidualCascadeSignature> {
    let term = lone_gaussian_smooth(request)?;
    // Only scattered radial spatial smooths (Duchon / Matérn) over 2–3 axes.
    // The Duchon spectral power `p + s` and the Matérn order set the requested
    // Sobolev smoothness; both clamp into the Wendland native window.
    let (feature_cols, requested_s) = match &term.basis {
        gam_terms::smooth::SmoothBasisSpec::Duchon {
            feature_cols, spec, ..
        } => {
            // Pure-Duchon native order is `p + s` (kernel exponent 2(p+s)−d);
            // the multilevel frame targets the same continuum smoothness. `p`
            // is the polynomial nullspace degree, `s` the spectral power.
            if radial_geometry_leaves_cascade_metric(
                spec.periodic.as_deref(),
                spec.aniso_log_scales.as_deref(),
            ) {
                return None;
            }
            let p = match spec.nullspace_order {
                gam_terms::basis::DuchonNullspaceOrder::Zero => 0.0,
                gam_terms::basis::DuchonNullspaceOrder::Linear => 1.0,
                gam_terms::basis::DuchonNullspaceOrder::Degree(k) => k as f64,
            };
            (feature_cols, spec.power + p)
        }
        gam_terms::smooth::SmoothBasisSpec::Matern {
            feature_cols, spec, ..
        } => {
            if radial_geometry_leaves_cascade_metric(
                spec.periodic.as_deref(),
                spec.aniso_log_scales.as_deref(),
            ) {
                return None;
            }
            // Matérn smoothness ν sets native Sobolev order ν + d/2; the cascade
            // frame represents up to (d+3)/2, so the fast path's clamp applies
            // the ceiling. (d is known just below from feature_cols.)
            let nu = spec.nu.half_integer_value();
            (feature_cols, nu + feature_cols.len() as f64 / 2.0)
        }
        _ => return None,
    };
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

/// Detection seam for the O(n log n) multiresolution residual-cascade fast path
/// (issue #1032).
///
/// This mirrors [`spline_scan_fast_path`] in shape but carries one CRITICAL
/// difference dictated by the issue: the cascade is **not** the same posterior
/// as the Duchon/Matérn term it stands in for (a different finite basis — the
/// multilevel Wendland frame, not the reduced-rank radial kernel). So unlike
/// the 1-D scan, which silently swaps an identical posterior, this path must
/// only fire as an explicit alternative estimator on the structural signature
/// the issue names, never as a transparent replacement. It returns `Some` only
/// when the request carries the structural signature
/// ([`residual_cascade_structural_signature`]) AND `n` is past the derived
/// dense-kernel cliff (`past_dense_kernel_cliff`) — below it the dense radial
/// path is both exact-posterior and cheap, so there is no reason to change
/// estimators.
///
/// The returned [`ResidualCascadeInputs`] carry a unit per-axis metric, which
/// is the spec's own radial distance because the structural signature refuses
/// periodic and anisotropic specs; the quasi-uniformity guard inside
/// [`gam_solve::residual_cascade::fit_residual_cascade`] (issue caveat 2)
/// is the no-regression gate that refuses the selected route when a
/// near-degenerate metric would break the BPX iteration bound. That refusal is
/// propagated; it never silently changes the estimator.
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
