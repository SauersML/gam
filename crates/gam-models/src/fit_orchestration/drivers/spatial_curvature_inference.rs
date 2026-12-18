/// The end-to-end curvature-as-an-estimand report for one `curv(...)` smooth:
/// the fitted κ̂, its profile-likelihood confidence interval, the interior
/// κ = 0 likelihood-ratio flatness test, and the topology-free geometry
/// verdict. This is the #944 headline — it turns "we chose hyperbolic space"
/// into "κ̂ = −1.8 (95% CI −2.6, −1.1), flat rejected at p = …".
#[derive(Clone, Debug)]
pub struct CurvatureInference {
    /// Smooth-term index of the `curv(...)` term this report is about.
    pub term_idx: usize,
    /// The fitted signed sectional curvature κ̂ (the bounded analytic
    /// curvature profile optimum).
    pub kappa_hat: f64,
    /// Profile-likelihood CI for κ and the geometry verdict from its sign.
    pub ci: gam_geometry::curvature_estimand::KappaProfileCi,
    /// Interior-point κ = 0 likelihood-ratio flatness test (full χ²₁, no
    /// half-χ² boundary correction — κ = 0 is an interior point of the
    /// `S^d ← ℝ^d → H^d` family).
    pub flatness: gam_geometry::curvature_estimand::FlatnessTest,
    /// The kernel range `ℓ̂` the criterion profiles to AT `κ̂` — the smooth's
    /// second outer coordinate (gam#2747).
    ///
    /// It is reported rather than hidden because every statistic above is a
    /// PROFILE over it: `κ̂` is the argmin of `V_p(κ) = min_η V(κ, η)`, the CI
    /// is a profile-likelihood interval, and the flatness LR compares two
    /// range-profiled values. A reader who cannot see `ℓ̂` cannot tell an
    /// estimate anchored at a sensible resolution from one anchored at a
    /// degenerate corner of the range window.
    pub length_scale_hat: f64,
    /// Was `ℓ̂` estimated, or pinned by an explicit `length_scale=`?
    pub length_scale_estimated: bool,
    /// WHERE `ℓ̂` sits in the range chart (gam#2747). `length_scale_hat` alone
    /// cannot distinguish an interior minimum from an arrival at the
    /// geodesic-distance face from a stop at the evaluability wall, and the
    /// three support different claims about the magnitude — see
    /// [`gam_geometry::curvature_estimand::RangeEstimateSupport`]. This is the
    /// range's version of `ci.kappa_hat_support`, and it exists for the same
    /// reason: a provenance a reader has to infer is one they will get wrong.
    pub length_scale_support: gam_geometry::curvature_estimand::RangeEstimateSupport,
}

/// Compute the #944 curvature inference for the constant-curvature smooth at
/// `term_idx`, given the already-fitted resolved spec (carrying κ̂) and the same
/// fit inputs used to produce it.
///
/// The point estimate and inference share the same continuously smoothing-
/// profiled Gaussian REML evidence and its analytic profile jet. Each CI
/// endpoint solves the Wilks likelihood-ratio equation directly inside the
/// chart-bound bracket with safeguarded Newton steps; bisection is the
/// guaranteed-progress fallback.
///
/// Every decision here is made in the criterion's own units against its
/// statistical resolution `τ` ([`gam_solve::rho_optimizer::criterion_statistical_resolution`],
/// `1/(2n)`, #3245): an endpoint is resolved once the likelihood-ratio residual
/// at one end of the bracket is within `τ` of the threshold, and a descent is
/// refused only when the exact profile jet predicts a decrease larger than `τ`.
/// There is no separate relative or absolute tolerance to choose.
fn curvature_profile_lr_endpoint<F>(
    profile: &mut F,
    kappa_hat: f64,
    value_hat: f64,
    bound: f64,
    half_threshold: f64,
    resolution: f64,
) -> Result<(f64, bool), String>
where
    F: FnMut(f64) -> Result<(f64, f64, f64), String>,
{
    let direction = (bound - kappa_hat).signum();
    if direction == 0.0 {
        return Ok((bound, true));
    }

    // Nothing lies beyond the chart bound, so the profile's slope there makes
    // no claim about the likelihood set; only its value does.
    let (bound_value, bound_score, _) = profile(bound)?;
    if bound_value < value_hat - resolution {
        return Err(format!(
            "fitted curvature is not the minimum of its inference profile: \
             V(bound={bound})={bound_value:.6e} < V(kappa_hat)={value_hat:.6e} \
             by more than the criterion resolution {resolution:.6e}"
        ));
    }
    let bound_residual = bound_value - value_hat - half_threshold;
    if bound_residual < 0.0 {
        return Ok((bound, true));
    }
    if bound_residual == 0.0 {
        return Ok((bound, false));
    }

    // `inside` is in the connected likelihood set and `outside` is beyond its
    // first threshold crossing. Newton uses the exact profile score. It is
    // accepted only in the central half of the current bracket, so every other
    // iteration is a bisection-quality contraction even on a nearly flat score.
    // The bracket is resolved once either end's residual is within the
    // criterion resolution of the threshold: a value that close to the crossing
    // is not statistically distinguishable from it.
    let mut inside_x = kappa_hat;
    let mut inside_residual = -half_threshold;
    let mut outside_x = bound;
    let mut outside_residual = bound_residual;
    let mut outside_score = bound_score;
    while outside_residual > resolution && inside_residual < -resolution {
        let lo = inside_x.min(outside_x);
        let hi = inside_x.max(outside_x);
        let width = hi - lo;
        let central_lo = lo + 0.25 * width;
        let central_hi = hi - 0.25 * width;
        let newton = outside_x - outside_residual / outside_score;
        let probe = if newton.is_finite() && newton > central_lo && newton < central_hi {
            newton
        } else {
            lo + 0.5 * width
        };
        if !(probe > lo && probe < hi) {
            break;
        }
        let (value, score, curvature) = profile(probe)?;
        let residual = value - value_hat - half_threshold;
        if residual >= 0.0 {
            // Outside the likelihood set at any slope: the first crossing is in
            // (inside_x, probe], and what the profile does past the probe has
            // no bearing on it (gam#3509). On a multimodal profile it falls
            // toward another basin there, which the jet's model over the rest
            // of the bracket reads as a decrease (#1464).
            outside_x = probe;
            outside_residual = residual;
            outside_score = score;
        } else {
            // The search assumes the profile rises outward through the
            // likelihood set. A downward outward slope at a point inside it is
            // refused when the exact jet predicts a decrease larger than the
            // resolution over the part of the bracket still outward of the
            // point: that is an interior maximum past which the walk could
            // report a later crossing, a different component.
            let outward_score = direction * score;
            let outward_decrease =
                profile_model_decrease(outward_score, curvature, 0.0, (outside_x - probe).abs());
            if outward_decrease > resolution {
                return Err(format!(
                    "curvature profile changed direction inside its likelihood-ratio set at \
                     kappa={probe}: outward score {outward_score:.6e} and curvature \
                     {curvature:.6e} predict a decrease of {outward_decrease:.6e}, above the \
                     criterion resolution {resolution:.6e} (V(kappa)={value:.9e}, \
                     V(kappa) - V(kappa_hat) - half_threshold = {residual:.6e})"
                ));
            }
            inside_x = probe;
            inside_residual = residual;
        }
    }
    // `outside_x` already holds the analytic score and residual evaluated
    // there, so one final Newton step costs no additional profile evaluation
    // and resolves the crossing to the accuracy of the score itself. It is
    // taken only when it lands inside the certified bracket; otherwise the
    // midpoint stands.
    let midpoint = inside_x + 0.5 * (outside_x - inside_x);
    let refined = outside_x - outside_residual / outside_score;
    let lo = inside_x.min(outside_x);
    let hi = inside_x.max(outside_x);
    let endpoint = if refined.is_finite() && refined >= lo && refined <= hi {
        refined
    } else {
        midpoint
    };
    Ok((endpoint, false))
}

/// The largest decrease the exact second-order model `m(t) = s·t + ½·c·t²` of
/// the profile predicts over the feasible displacements `t ∈ [lower, upper]`
/// (`lower ≤ 0 ≤ upper`).
///
/// `c` enters with its own sign. A quadratic attains its minimum over an
/// interval either at its stationary point, which exists and is a minimum only
/// for `c > 0`, or at an endpoint, so the minimum is the least of those three
/// candidates. `t = 0` is feasible and `m(0) = 0`, so the decrease is never
/// negative.
///
/// Dropping a negative `c` instead — judging a concave point by its slope alone
/// — is NOT the conservative reading: it deletes the `½·c·t²` term that makes
/// `m` fall away, so it reports a SMALLER decrease and certifies a local
/// MAXIMUM along κ as an optimum whenever the slope there is small (#3453).
///
/// At an interior minimum this is `s²/(2c)`, half the squared Newton decrement
/// the outer certificate bounds; at a rail with the slope pointing out of the
/// box the feasible side has zero length and the decrease is exactly zero.
fn profile_model_decrease(score: f64, curvature: f64, lower: f64, upper: f64) -> f64 {
    let model = |t: f64| score * t + 0.5 * curvature * t * t;
    let mut lowest = model(lower).min(model(upper));
    if curvature > 0.0 {
        let stationary = -score / curvature;
        if stationary > lower && stationary < upper {
            lowest = lowest.min(model(stationary));
        }
    }
    -lowest
}

/// `value_ceiling` is a κ-free upper bound on the profile over the whole chart,
/// `V_p(κ) ≤ value_ceiling` for every κ in `[kappa_min, kappa_max]` (for the
/// constant-curvature smooth, [`ConstantCurvatureProfile::value_ceiling`]; pass
/// `f64::INFINITY` when none is known). When it sits within the Wilks level of
/// `V_p(κ̂)`, every κ in the chart satisfies `r(κ) = V_p(κ) − V_p(κ̂) − ½z² ≤ 0`:
/// the likelihood-ratio set IS the chart, exactly, so the interval is the chart
/// with both ends open and no endpoint search is needed (gam#3509). This is the
/// Wilks set itself, so it is calibrated rather than conservative, and it is the
/// only thing that identifies the set when the profile has an interior maximum
/// between κ̂ and a chart bound that no probe visits — the bound's own value and
/// slope cannot see such a bump.
fn curvature_profile_ci_from_analytic_score<F>(
    profile: &mut F,
    kappa_hat: f64,
    kappa_min: f64,
    kappa_max: f64,
    level: f64,
    resolution: f64,
    value_ceiling: f64,
) -> Result<gam_geometry::curvature_estimand::KappaProfileCi, String>
where
    F: FnMut(f64) -> Result<(f64, f64, f64), String>,
{
    if !(kappa_min < kappa_max && kappa_hat >= kappa_min && kappa_hat <= kappa_max) {
        return Err("curvature profile requires kappa_hat inside valid chart bounds".to_string());
    }
    if !(level > 0.0 && level < 1.0) {
        return Err("curvature profile level must lie in (0, 1)".to_string());
    }
    if !(resolution.is_finite() && resolution > 0.0) {
        return Err(format!(
            "curvature profile resolution must be finite and positive, got {resolution}"
        ));
    }
    let half_threshold = 0.5 * gam_geometry::curvature_estimand::chi2_1_quantile(level);
    let (value_hat, score_hat, curvature_hat) = profile(kappa_hat)?;
    // The bounded solve projects onto the box, so a railed κ̂ sits EXACTLY on
    // its face; no proximity tolerance is needed to recognise it. The rail is
    // carried on the report (#2687) because κ̂ there is a box readout, not an
    // estimate.
    let at_lower = kappa_hat == kappa_min;
    let at_upper = kappa_hat == kappa_max;
    let kappa_hat_support = if at_lower {
        gam_geometry::curvature_estimand::KappaEstimateSupport::RailedAtLowerBound
    } else if at_upper {
        gam_geometry::curvature_estimand::KappaEstimateSupport::RailedAtUpperBound
    } else {
        gam_geometry::curvature_estimand::KappaEstimateSupport::Interior
    };
    // Stationarity on the box: the decrease the exact profile jet predicts for
    // any feasible move away from κ̂ must be below the criterion resolution. At
    // a rail the infeasible side has zero length, so a score pointing out of
    // the box is stationary by construction — the rail relaxation is the
    // feasible set, not a separate rule.
    //
    // Except that the quadratic model, extrapolated across the whole box, is not
    // a statement about κ̂ (#1464). At a rail on a derived wall with the score
    // pointing out, every feasible move RAISES the profile to first order, and on
    // a concave profile the model first rises to `s²/(2|c|)` at `t = −s/c` before
    // it can fall. When that rise is itself resolvable, κ̂ is a box-KKT local
    // minimum that the model's far-side descent cannot reach without crossing it:
    // the far side is another basin, not a failure of this point's stationarity,
    // and whether it is LOWER is a question of value that the likelihood-ratio
    // walk below answers at the opposite bound (it refuses κ̂ if the bound is
    // below it). Measured: a five-centre κ*=+2 draw railed at the fold with
    // s = −12.8, c = −7.38 — a rise of 11.1 against a resolution of 8.3e-4 — and
    // the whole-box model's decrease of 13.7 refused it. A rise at or below the resolution is not
    // separated from a maximum along κ (#3453), so that case keeps the whole-box
    // model.
    let score_points_out = (at_upper && score_hat < 0.0) || (at_lower && score_hat > 0.0);
    let resolvable_rise = curvature_hat >= 0.0
        || score_hat * score_hat / (2.0 * curvature_hat.abs()) > resolution;
    let predicted_decrease = if score_points_out && resolvable_rise {
        0.0
    } else {
        profile_model_decrease(
            score_hat,
            curvature_hat,
            kappa_min - kappa_hat,
            kappa_max - kappa_hat,
        )
    };
    if predicted_decrease > resolution {
        // Name what was refused AGAINST, not just that something was refused.
        // A κ̂ that failed this check is either a genuine interior non-optimum or
        // a rail the solver did not land on, and the two need opposite repairs —
        // so the message has to carry the box and both gaps (#2687).
        return Err(format!(
            "curvature inference rejected a non-stationary point estimate: \
             kappa_hat={kappa_hat}, score={score_hat:.6e}, curvature={curvature_hat:.6e}, \
             predicted_decrease={predicted_decrease:.6e} > resolution={resolution:.6e}; \
             box=[{kappa_min}, {kappa_max}], gap_to_lower={:.6e}, gap_to_upper={:.6e}, \
             classified={}",
            kappa_hat - kappa_min,
            kappa_max - kappa_hat,
            kappa_hat_support.label()
        ));
    }

    if value_ceiling.is_nan() || value_hat > value_ceiling + resolution {
        // The ceiling is a theorem about the profile, so a κ̂ above it means the
        // ceiling's premise (the smooth switched off leaves only the intercept)
        // does not hold for this profile, not that κ̂ is fine.
        return Err(format!(
            "curvature profile exceeds its kappa-free ceiling: V(kappa_hat={kappa_hat})=\
             {value_hat:.9e}, ceiling={value_ceiling:.9e}, resolution={resolution:.6e}"
        ));
    }

    let ((ci_lo, lo_at_bound), (ci_hi, hi_at_bound)) =
        if value_ceiling - value_hat <= half_threshold {
            // sup_κ r(κ) ≤ value_ceiling − V_p(κ̂) − ½z² ≤ 0: the whole chart is
            // in the likelihood-ratio set, and both ends are the chart's walls.
            ((kappa_min, true), (kappa_max, true))
        } else {
            (
                curvature_profile_lr_endpoint(
                    profile,
                    kappa_hat,
                    value_hat,
                    kappa_min,
                    half_threshold,
                    resolution,
                )?,
                curvature_profile_lr_endpoint(
                    profile,
                    kappa_hat,
                    value_hat,
                    kappa_max,
                    half_threshold,
                    resolution,
                )?,
            )
        };
    let verdict = if ci_lo > 0.0 {
        gam_geometry::curvature_estimand::CurvatureVerdict::Spherical
    } else if ci_hi < 0.0 {
        gam_geometry::curvature_estimand::CurvatureVerdict::Hyperbolic
    } else {
        gam_geometry::curvature_estimand::CurvatureVerdict::Undetermined
    };
    Ok(gam_geometry::curvature_estimand::KappaProfileCi {
        kappa_hat,
        ci_lo,
        ci_hi,
        lo_at_bound,
        hi_at_bound,
        kappa_hat_support,
        verdict,
    })
}

pub fn curvature_inference_forspec(
    data: ArrayView2<'_, f64>,
    y: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    offset: ArrayView1<'_, f64>,
    resolvedspec: &TermCollectionSpec,
    term_idx: usize,
    family: LikelihoodSpec,
    level: f64,
) -> Result<CurvatureInference, EstimationError> {
    let kappa_hat = get_constant_curvature_kappa(resolvedspec, term_idx).ok_or_else(|| {
        EstimationError::InvalidInput(format!(
            "curvature_inference_forspec: term {term_idx} is not a constant-curvature smooth"
        ))
    })?;
    if constant_curvature_kappa_is_fixed(resolvedspec, term_idx) {
        crate::bail_invalid_estim!(
            "curvature inference requires an estimated curvature; term {term_idx} has user-pinned kappa={kappa_hat}"
        );
    }
    if y.len() != data.nrows() || weights.len() != data.nrows() || offset.len() != data.nrows() {
        crate::bail_invalid_estim!(
            "curvature inference row mismatch: data={}, y={}, weights={}, offset={}",
            data.nrows(),
            y.len(),
            weights.len(),
            offset.len(),
        );
    }
    validate_constant_curvature_profile_inputs(resolvedspec, term_idx, weights, offset, &family)?;
    let (kappa_min, kappa_max) = constant_curvature_kappa_bounds(data, resolvedspec, term_idx);
    let (feature_cols, base_spec) = match resolvedspec
        .smooth_terms
        .get(term_idx)
        .map(|term| &term.basis)
    {
        Some(SmoothBasisSpec::ConstantCurvature {
            feature_cols, spec, ..
        }) => (feature_cols, spec.clone()),
        _ => {
            return Err(EstimationError::InvalidInput(format!(
                "constant-curvature κ profile: smooth term {term_idx} is not a \
                 constant-curvature basis"
            )));
        }
    };
    let x_term = select_columns(data, feature_cols).map_err(EstimationError::from)?;
    let profile = ConstantCurvatureProfile::new(x_term.view(), y, base_spec)?;
    let value_ceiling = profile.value_ceiling()?;

    // The profile is a total negative log-evidence, so its resolution is the
    // one the outer certificate that produced κ̂ used.
    let resolution = gam_solve::rho_optimizer::criterion_statistical_resolution(y.len() as f64)
        .ok_or_else(|| {
            EstimationError::InvalidInput("curvature inference requires observations".to_string())
        })?;
    // CI and flatness revisit κ̂ and κ=0. The shared profile caches each joint
    // value/analytic-jet triple so every statistic consumes the same evaluation.
    let mut v_p = |kappa: f64| -> Result<(f64, f64, f64), String> {
        if !kappa.is_finite() {
            return Err(format!("V_p probed a non-finite κ = {kappa}"));
        }
        profile.evaluate(kappa).map_err(|error| {
            format!("analytic curvature profile at kappa={kappa} failed: {error}")
        })
    };
    let ci = curvature_profile_ci_from_analytic_score(
        &mut v_p,
        kappa_hat,
        kappa_min,
        kappa_max,
        level,
        resolution,
        value_ceiling,
    )
    .map_err(EstimationError::RemlOptimizationFailed)?;
    let flatness = gam_geometry::curvature_estimand::flatness_lr_test(
        |kappa| v_p(kappa).map(|(value, _, _)| value),
        kappa_hat,
    )
    .map_err(EstimationError::RemlOptimizationFailed)?;

    let (eta_hat, _, range_outcome) = profile.minimize_over_eta(kappa_hat)?;
    Ok(CurvatureInference {
        term_idx,
        kappa_hat,
        ci,
        flatness,
        length_scale_hat: eta_hat.exp(),
        length_scale_estimated: profile.eta_bounds.is_some(),
        length_scale_support: range_outcome.support(),
    })
}

/// The interval of a curvature on profiles whose crossings are known.
#[cfg(test)]
mod curvature_profile_score_tests {
    use super::*;
    use gam_geometry::curvature_estimand::{
        CurvatureVerdict, KappaEstimateSupport, KappaProfileCi, chi2_1_quantile,
    };

    /// The criterion resolution of a fit of 1000 rows.
    const RESOLUTION: f64 = 0.5 / 1000.0;
    const LEVEL: f64 = 0.95;

    /// `level + slope·t + ½·curvature·t² + quartic·t⁴` at the distance `t = κ − origin`.
    #[derive(Clone, Copy, Default)]
    struct Profile {
        origin: f64,
        level: f64,
        slope: f64,
        curvature: f64,
        quartic: f64,
    }

    impl Profile {
        /// The value and its two derivatives.
        fn jet(self, kappa: f64) -> (f64, f64, f64) {
            let t = kappa - self.origin;
            let bend = self.quartic * t * t;
            (
                self.level + t * (self.slope + t * (0.5 * self.curvature + bend)),
                self.slope + t * (self.curvature + 4.0 * bend),
                self.curvature + 12.0 * bend,
            )
        }

        /// How far from its origin, a minimum, the profile first reaches the threshold.
        fn crossing(self) -> f64 {
            let (a, threshold) = (0.5 * self.curvature, half_threshold());
            let root = (a * a + 4.0 * self.quartic * threshold).sqrt();
            (2.0 * threshold / (a + root)).sqrt()
        }

        /// The interval around `kappa_hat` in a chart, for a profile that is nowhere in it above
        /// `ceiling`, and how often the profile was evaluated.
        fn interval_under(
            self,
            ceiling: f64,
            kappa_hat: f64,
            [low, high]: [f64; 2],
        ) -> (Result<KappaProfileCi, String>, usize) {
            let mut evaluations = 0;
            let mut profile = |kappa: f64| -> Result<(f64, f64, f64), String> {
                evaluations += 1;
                Ok(self.jet(kappa))
            };
            let interval = curvature_profile_ci_from_analytic_score(
                &mut profile,
                kappa_hat,
                low,
                high,
                LEVEL,
                RESOLUTION,
                ceiling,
            );
            (interval, evaluations)
        }

        fn interval(self, kappa_hat: f64, chart: [f64; 2]) -> KappaProfileCi {
            let interval = self.interval_under(f64::INFINITY, kappa_hat, chart).0;
            interval.unwrap_or_else(|refusal| panic!("κ̂ = {kappa_hat} in {chart:?}: {refusal}"))
        }

        /// `kappa_hat` is refused, because the profile descends from it.
        fn assert_descends(self, kappa_hat: f64, chart: [f64; 2]) {
            let refusal = self
                .interval_under(f64::INFINITY, kappa_hat, chart)
                .0
                .expect_err("a point the profile descends from");
            assert!(refusal.contains("non-stationary"), "κ̂ = {kappa_hat} in {chart:?}: {refusal}");
        }
    }

    fn half_threshold() -> f64 {
        0.5 * chi2_1_quantile(LEVEL)
    }

    /// An end is the first crossing, whatever the profile does past it: it may fall again at the
    /// bound of the chart (#3509) or at a point the search visits before (#1464).
    #[test]
    fn an_end_is_the_first_crossing_of_the_threshold_1464_3509() {
        let parabola = Profile { origin: -0.37, level: 7.0, curvature: 16.0, ..Profile::default() };
        let falls_at_the_bound = Profile { curvature: 16.0, quartic: -5.0, ..Profile::default() };
        let falls_before = Profile { curvature: 12.0, quartic: -3.0, ..Profile::default() };
        let (at_bound, slope, _) = falls_at_the_bound.jet(1.0);
        assert!(at_bound > half_threshold() && slope < 0.0);
        // The search halves [0, 1.2] twice and so visits 0.9.
        let (visited, slope, curvature) = falls_before.jet(0.9);
        assert!(visited > half_threshold() && falls_before.jet(1.2).0 > half_threshold());
        assert!(profile_model_decrease(slope, curvature, 0.0, 0.3) > RESOLUTION);

        for (profile, half_width) in
            [(parabola, 3.0 - 0.37), (falls_at_the_bound, 1.0), (falls_before, 1.2)]
        {
            let (origin, crossing) = (profile.origin, profile.crossing());
            let ci = profile.interval(origin, [origin - half_width, origin + half_width]);
            // The search ends once its value is within the resolution of the threshold.
            let allowed = RESOLUTION / profile.jet(origin + crossing).1;
            for (end, exact) in [(ci.ci_lo, origin - crossing), (ci.ci_hi, origin + crossing)] {
                assert!((end - exact).abs() <= allowed, "{end} instead of {exact} ± {allowed:e}");
            }
            assert!(!ci.lo_at_bound && !ci.hi_at_bound, "{ci:?}");
        }
    }

    /// A chart can end before the profile reaches the threshold. That is a statement about the
    /// interval and not about the estimate.
    #[test]
    fn an_end_without_a_crossing_is_the_bound_of_the_chart() {
        let ci = Profile { curvature: 1.0, ..Profile::default() }.interval(0.0, [-0.1, 0.1]);
        assert_eq!((ci.ci_lo, ci.ci_hi), (-0.1, 0.1));
        assert!(ci.lo_at_bound && ci.hi_at_bound);
        assert_eq!(ci.kappa_hat_support, KappaEstimateSupport::Interior);
    }

    /// Where the profile still falls at a bound, κ̂ is that bound and no estimate, and the report
    /// says so (#2687). What makes such a point a minimum is local: the slope points out of the
    /// chart, and the profile rises by more than the resolution before it can fall again (#1464).
    #[test]
    fn a_minimum_at_a_bound_is_accepted_and_reported_as_one_1464_2687() {
        let end = 1.388_888_888_888_888_9_f64;
        let chart = [-end, end];
        let falling = Profile { slope: -1.0, ..Profile::default() };
        let rising = Profile { slope: 1.0, ..Profile::default() };
        let [upper, lower] = [(falling, end), (rising, -end)]
            .map(|(profile, bound)| profile.interval(bound, chart).kappa_hat_support);
        assert_eq!(upper, KappaEstimateSupport::RailedAtUpperBound);
        assert_eq!(lower, KappaEstimateSupport::RailedAtLowerBound);
        falling.assert_descends(0.0, chart);

        // Concave at the upper bound, where the quartic term vanishes with its first three
        // derivatives. With the slope −3 the quadratic model of the point rises to 9/8 and falls to
        // −2 at the other bound; the profile itself stays above its value at the point.
        let chart = [-1.0, 1.0];
        let concave =
            |slope| Profile { origin: 1.0, level: 0.0, slope, curvature: -4.0, quartic: 1.0 };
        assert!(profile_model_decrease(-3.0, -4.0, -2.0, 0.0) > RESOLUTION);
        let ci = concave(-3.0).interval(1.0, chart);
        assert_eq!(ci.kappa_hat_support, KappaEstimateSupport::RailedAtUpperBound);
        // The slope points into the chart.
        concave(3.0).assert_descends(1.0, chart);
        // A rise of half the resolution, `slope²/8`, does not tell the point from a maximum.
        concave(-(4.0 * RESOLUTION).sqrt()).assert_descends(1.0, chart);
        // Away from the bound the decrease counts, here 0.52.
        concave(-3.0).assert_descends(0.25, chart);
    }

    /// κ̂ is judged by the decrease the criterion could still have, against the criterion's own
    /// resolution. A bar on the slope that grew with the level of the criterion refused points that
    /// the fit had certified, and answered otherwise when a constant was added.
    #[test]
    fn a_certified_estimate_is_accepted_at_every_level_of_the_criterion_3453() {
        let (origin, curvature, chart) = (-1.1759, 59.0, [-3.0, 3.0]);
        let decrease = |slope: f64| slope * slope / (2.0 * curvature);
        // The slope of the reported fit, and one a tenth above what the resolution allows.
        let certified = -4.04e-3;
        let resolvable = 1.1 * (2.0 * RESOLUTION * curvature).sqrt();
        assert!(decrease(certified) < RESOLUTION && decrease(resolvable) > RESOLUTION);
        for level in [0.0, 5.8e2, 1.0e7] {
            let at = |slope| Profile { origin, level, slope, curvature, quartic: 0.0 };
            let ci = at(certified).interval(origin, chart);
            assert_eq!(ci.kappa_hat_support, KappaEstimateSupport::Interior, "level {level}");
            assert!(ci.ci_lo < origin && origin < ci.ci_hi && ci.ci_hi < 0.0, "{level}: {ci:?}");
            at(resolvable).assert_descends(origin, chart);
        }
        // A maximum with almost no slope. Without its negative curvature the decrease would be
        // 4e-9; it is 8.7.
        let maximum = Profile { origin, slope: -1.0e-9, curvature: -1.0, ..Profile::default() };
        maximum.assert_descends(origin, chart);
    }

    /// Where not even the ceiling of the profile reaches the threshold, the interval is the whole
    /// chart. This needs no search for its ends, which could miss a maximum between two points.
    #[test]
    fn a_ceiling_below_the_threshold_settles_the_interval_3509() {
        let bump = Profile { curvature: 1.0, quartic: -0.3, ..Profile::default() };
        let (ceiling, chart) = (0.5 * 0.5 / (4.0 * 0.3), [-1.0, 1.0]);
        assert!(ceiling < half_threshold() && bump.jet(1.0).1 < 0.0);
        let (ci, evaluations) = bump.interval_under(ceiling, 0.0, chart);
        let ci = ci.expect("the whole chart");
        assert_eq!((ci.ci_lo, ci.ci_hi, evaluations), (-1.0, 1.0, 1));
        assert!(ci.lo_at_bound && ci.hi_at_bound);
        assert_eq!(ci.verdict, CurvatureVerdict::Undetermined);
        // A profile above its ceiling at κ̂ contradicts it.
        let raised = Profile { level: 1.0, ..bump };
        let refusal = raised.interval_under(ceiling, 0.0, chart).0.expect_err("no ceiling");
        assert!(refusal.contains("ceiling"), "{refusal}");
    }
}
