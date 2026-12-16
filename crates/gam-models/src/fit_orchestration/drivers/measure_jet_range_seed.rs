// #2750 — the measure-jet representer range is SCREENED against the response
// before the outer ψ search refines it.
//
// `include!`d into `drivers/mod.rs` exactly like `constant_curvature_profile.rs`,
// whose machinery this file reuses: the λ-profiled Gaussian REML ψ-jet, driven
// by the workspace's outer engine over a derived window.
//
// ## The defect this closes
//
// `ℓ` is the ONE design-moving coordinate of a measure-jet term: it decides
// which span the representers occupy, and λ cannot move a span. #2761 made it
// REML-selected, but the selection is a local descent seeded at a pure geometry
// heuristic (the median nearest-node spacing), and the profiled criterion in
// `ln ℓ` is not unimodal — as `ℓ` grows past a few node spacings the Gaussian
// columns become collinear, the rank-revealing identifiability section drops
// columns, and the criterion steps. Measured end-to-end on
// `measure_jet_formula_fit_robustness_sweep` seed 1:
//
// ```text
//   ℓ (orig)   profiled V     held-out RMSE
//   0.0204      -234.5           0.0173     <- auto seed: LOCAL minimum
//   0.0345      -231.1           0.0185     <- barrier (+3.4)
//   0.0757      -236.4           0.0161
//   0.2163      -246.4           0.0110
//   0.8030      -256.3           0.0084     <- GLOBAL minimum, 21.7 deeper
//   1.0438      -198.5           0.0538     <- past the diameter: block collapses
//   s(x, bs="tps")  -247.4        0.0123
// ```
//
// The free search lands at `V = -234.6`: it never leaves the first basin. The
// criterion's ranking tracks the truth at every node, so the criterion is right
// and the search is caged — and the λ that comes back is a faithful readout of
// a range nothing could move. That is the "1-D fits select a too-large λ" of
// gam#2750, and the same cage is what leaves the term behind a same-size
// Matérn in gam#2761.
//
// ## What this does, and what it deliberately does NOT do
//
// The screen replaces a heuristic SEED with a data-chosen one. It does not
// replace the outer search, does not add a coordinate, and does not fire when
// the user pinned `length_scale=` (an explicit range is a request, not a seed —
// the same mgcv-`sp=` convention the range already follows).
//
// The screening criterion is the closed-form profiled Gaussian REML of the term
// ALONE against the response, with the double-penalty component off — the same
// object `constant_curvature_psi_profile_jet` differentiates, for the same
// reason: a full-collection multi-ρ solve at every trial range would multiply
// the cost of every measure-jet fit by the number of trials. It is minimized
// from each node of the term's scale band by the outer engine on its exact
// `ln ℓ` jet, and only certified searches compete (see
// `screen_measure_jet_range`). Two consequences are accepted openly:
//
//   * on a multi-term formula the screen ranks the term's own fit to `y`, not
//     its fit to the partial residual. It is a seed; the joint ψ/ρ search that
//     follows is the estimator.
//   * on a non-Gaussian family the screen is Gaussian-REML on the response
//     scale. Still strictly more informed than the geometry-only heuristic it
//     replaces, which never looks at `y` at all.

/// The screening criterion and its exact `ln ℓ` derivatives at one range:
/// `(V, V′, V″)` for the profiled Gaussian REML of `X(ℓ)`, whose affine head carries the
/// constant, with the term's single jet-energy penalty and λ profiled out.
///
/// `data` holds the term's feature columns in the STANDARDIZED frame the basis is
/// realized in, and `ln_ell` is a standardized log range, so this never has to
/// reason about the input-frame conversion the term-collection builder owns.
///
/// The design and penalty jets come from
/// [`gam_terms::basis::build_measure_jet_basis_psi_derivatives`], realized in the
/// basis chart at this ℓ. [`profiled_gaussian_reml_psi_jet`] turns them into
/// the λ-profiled jet: the envelope gradient and the Schur-complemented
/// curvature. That routine carries two coordinates `(κ, η)`. The screen has only
/// `η = ln ℓ`, so the κ blocks are exact zeros and only the η entries are read.
fn measure_jet_range_screen_jet(
    data: ArrayView2<'_, f64>,
    y: ArrayView1<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    spec: &gam_terms::basis::MeasureJetBasisSpec,
    ln_ell: f64,
) -> Result<(f64, f64, f64), EstimationError> {
    let ell = ln_ell.exp();
    if !(ell.is_finite() && ell > 0.0) {
        crate::bail_invalid_estim!(
            "measure-jet range screen probed a non-representable range ln ℓ = {ln_ell}"
        );
    }
    let mut screen = spec.clone();
    screen.length_scale = ell;
    // The screen ranks SPANS. The null-component candidate is a second REML
    // coordinate, not a property of the span, and carrying it would make every
    // evaluation a multi-ρ solve; the shipped fit still gets it.
    screen.double_penalty = false;
    // The only section with an `ln ℓ` jet: the shipped fit's section also keeps
    // directions whose motion the arithmetic does not resolve (#4586).
    screen.identifiability = gam_terms::basis::MeasureJetIdentifiability::ResolvedSection;
    // Enrols the `ln ℓ` coordinate in the jet producer. The realized basis is
    // the same either way.
    screen.learn_length_scale = true;
    let basis = gam_terms::basis::build_measure_jet_basis(data, &screen)
        .map_err(EstimationError::from)?;
    if basis.active_penalties.len() != 1 {
        crate::bail_invalid_estim!(
            "measure-jet range screen expected one active penalty; got {}",
            basis.active_penalties.len()
        );
    }
    let jets = gam_terms::basis::build_measure_jet_basis_psi_derivatives(data, &screen)
        .map_err(EstimationError::from)?;
    let candidate = basis.active_penalties[0].info.original_index;
    let (Some(design_first), Some(design_second), Some(penalty_first), Some(penalty_second)) = (
        jets.design_first.first(),
        jets.design_second_diag.first(),
        jets.penalties_first
            .first()
            .and_then(|blocks| blocks.get(candidate)),
        jets.penalties_second_diag
            .first()
            .and_then(|blocks| blocks.get(candidate)),
    ) else {
        crate::bail_invalid_estim!(
            "measure-jet range screen: the ψ jets carry no ln ℓ coordinate for the primary penalty"
        );
    };
    let mut design = basis.design.to_dense();
    let (n, p) = design.dim();
    if n != y.len()
        || p == 0
        || design_first.dim() != (n, p)
        || design_second.dim() != (n, p)
        || penalty_first.dim() != (p, p)
        || penalty_second.dim() != (p, p)
    {
        crate::bail_invalid_estim!("measure-jet range screen: design and jet shapes disagree");
    }
    let mut first = design_first.clone();
    let mut second = design_second.clone();
    let mut response = y.to_owned();
    // `√w` on every row: weighted Gaussian REML is ordinary REML on the scaled
    // rows, up to a `log|W|` constant that does not move with ℓ.
    if let Some(weights) = weights {
        for (row, &weight) in weights.iter().enumerate() {
            let root = weight.sqrt();
            design.row_mut(row).mapv_inplace(|value| value * root);
            first.row_mut(row).mapv_inplace(|value| value * root);
            second.row_mut(row).mapv_inplace(|value| value * root);
            response[row] *= root;
        }
    }
    let chart = whitening_chart(&design).ok_or_else(|| {
        EstimationError::InvalidInput(
            "measure-jet range screen: the representer design is collinear to half the mantissa"
                .to_string(),
        )
    })?;
    let on_chart = |block: &Array2<f64>| fast_ab(block, &chart);
    // The evaluator refuses a penalty that is not exactly symmetric.
    let pulled_back = |block: &Array2<f64>| -> Array2<f64> {
        let full = fast_atb(&chart, &fast_ab(block, &chart));
        (&full + &full.t()) * 0.5
    };
    let zero_design = Array2::<f64>::zeros((n, p));
    let zero_penalty = Array2::<f64>::zeros((p, p));
    let jet = profiled_gaussian_reml_psi_jet(
        &on_chart(&design),
        &pulled_back(&basis.active_penalties[0].matrix),
        &PsiCoordinateBlocks {
            design_first: [&zero_design, &on_chart(&first)],
            design_second: [&zero_design, &zero_design, &on_chart(&second)],
            penalty_first: [&zero_penalty, &pulled_back(penalty_first)],
            penalty_second: [&zero_penalty, &zero_penalty, &pulled_back(penalty_second)],
        },
        response.view(),
    )?;
    Ok((jet.value, jet.gradient[1], jet.hessian[1][1]))
}

/// An invertible chart `T` with `(XT)ᵀ(XT) = I`, so the evaluator, which classifies the
/// penalty in the metric of the design's Gram, factors an identity.
///
/// The profiled criterion does not change under an invertible change of columns, so `T` is
/// held fixed when `X(ℓ)T` is differentiated in `ln ℓ`. No direction is dropped here: the
/// section already dropped what the arithmetic does not resolve
/// ([`gam_terms::basis::MeasureJetIdentifiability::ResolvedSection`]).
///
/// `None` when the unit-norm columns are collinear to half the mantissa, past which a
/// direction does not survive being squared into the Gram.
fn whitening_chart(design: &Array2<f64>) -> Option<Array2<f64>> {
    let scales = design.map_axis(ndarray::Axis(0), |column| column.dot(&column).sqrt());
    let (values, vectors) = gam_linalg::faer_ndarray::strict_symmetric_eigh(
        // `fast_ata` accumulates one triangle and mirrors it.
        &gam_linalg::faer_ndarray::fast_ata(&(design / &scales)),
        gam_linalg::roundoff::SymmetricAssembly::Mirrored,
        faer::Side::Lower,
    )
    .ok()?;
    let bar = values.iter().copied().fold(0.0_f64, f64::max) * f64::EPSILON.sqrt();
    values
        .iter()
        .all(|&value| value > bar)
        .then(|| vectors / &values.mapv(f64::sqrt) / &scales.insert_axis(ndarray::Axis(1)))
}

/// The screened range for ONE measure-jet term, in standardized units, or
/// `None` when no search converged.
///
/// The range is searched over the term's own `ln ℓ` window
/// ([`gam_terms::basis::measure_jet_ln_range_window`]: the node-spacing floor and
/// the feasibility ceiling) by the workspace's outer engine, on the exact
/// criterion jet [`measure_jet_range_screen_jet`] supplies. The criterion is not
/// unimodal in `ln ℓ` (see the module docs), so one search from one seed is
/// caged in its first basin. So the engine starts from each node of the term's
/// realized scale band ([`gam_terms::basis::measure_jet_range_bracket`]): lengths
/// the basis already derived, not a lattice this screen chose. Only a search the
/// engine certifies converged, at an interior stationary point or at a face of
/// the window, may compete, and the lowest certified criterion wins. No node's
/// value is ever the answer.
///
/// This replaces a scan of the band nodes, an upward walk at the band's log step
/// while the value improved, and one parabolic step through three values
/// (#2902: SPEC rules 18 and 19).
fn screen_measure_jet_range(
    data: ArrayView2<'_, f64>,
    y: ArrayView1<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    spec: &gam_terms::basis::MeasureJetBasisSpec,
) -> Option<f64> {
    use gam_problem::{Derivative, HessianValue, OuterEval};
    use gam_solve::rho_optimizer::OuterProblem;
    let bracket = gam_terms::basis::measure_jet_range_bracket(data, spec).ok()?;
    let (lower, upper) = gam_terms::basis::measure_jet_ln_range_window(data, spec).ok()?;
    if !(lower.is_finite() && upper.is_finite() && upper > lower) {
        return None;
    }
    // A range whose basis or jet cannot be realized is a property of that trial,
    // so the search retreats from it instead of abandoning the screen.
    let refuse = |error: EstimationError| EstimationError::TrialPointRefused {
        reason: error.to_string(),
    };
    // The coefficient count the engine sizes its resolution by, at the first range.
    let p_coefficients = {
        let mut sizing = spec.clone();
        sizing.length_scale = bracket.nodes.iter().copied().find(|node| node.is_finite() && *node > 0.0)?;
        sizing.double_penalty = false;
        gam_terms::basis::build_measure_jet_basis(data, &sizing).ok()?.design.ncols()
    };
    let mut best: Option<(f64, f64)> = None;
    for &node in &bracket.nodes {
        let start = node.ln();
        if !start.is_finite() {
            continue;
        }
        let problem = OuterProblem::new(1)
            .with_problem_size(y.len(), p_coefficients)
            .with_gradient(Derivative::Analytic)
            .with_hessian(gam_problem::DeclaredHessianForm::Dense)
            .with_bounds(Array1::from_vec(vec![lower]), Array1::from_vec(vec![upper]))
            .with_initial_rho(Array1::from_vec(vec![start.clamp(lower, upper)]));
        let mut objective = problem.build_objective(
            (),
            |_: &mut (), rho: &Array1<f64>| {
                measure_jet_range_screen_jet(data, y, weights, spec, rho[0])
                    .map(|(value, _, _)| value)
                    .map_err(refuse)
            },
            |_: &mut (), rho: &Array1<f64>| {
                let (cost, gradient, curvature) =
                    measure_jet_range_screen_jet(data, y, weights, spec, rho[0]).map_err(refuse)?;
                Ok(OuterEval {
                    cost,
                    gradient: Array1::from_vec(vec![gradient]),
                    hessian: HessianValue::Dense(Array2::from_elem((1, 1), curvature)),
                    inner_beta_hint: None,
                })
            },
            None::<fn(&mut ())>,
            None::<fn(&mut (), &Array1<f64>) -> Result<gam_problem::EfsEval, EstimationError>>,
        );
        let Ok(result) = problem.run(&mut objective, "measure-jet representer range screen") else {
            continue;
        };
        if !result.converged() {
            continue;
        }
        let (ln_ell, value) = (result.rho[0], result.final_value);
        if ln_ell.is_finite()
            && value.is_finite()
            && best.is_none_or(|(_, incumbent)| value < incumbent)
        {
            best = Some((ln_ell, value));
        }
    }
    best.map(|(ln_ell, _)| ln_ell.exp())
}

/// The screening response for the SLOPE surface of a marginal-slope family.
///
/// The marginal-slope construction is `η_i = α(x_i) + β(x_i)·z_i` with a
/// binomial link `F`, so the slope surface `β` never appears in `E[y | x]`
/// and screening its span against `y` would rank spans by how well they carry
/// the MARGINAL surface — the wrong function. What `β` does appear in is the
/// conditional covariance of the response with the latent driver: for
/// `z ⟂ x` with `E[z] = 0`, `Var(z) = 1`,
///
/// ```text
///   Cov(y, z | x) = E[ z·F(α(x) + β(x)·z) ]
///                 = F'(α(x))·β(x)·E[z²] + O(β³·E[z⁴])
///                 = F'(α(x))·β(x) + O(β³),
/// ```
///
/// by expanding `F` about `α(x)` (the odd moments of `z` kill the even terms).
/// So the empirical cross-product `s_i = (y_i − ȳ)·(z_i − z̄)` has conditional
/// mean `F'(α(x))·β(x)` to first order: the planted slope surface times a
/// strictly positive, smooth modulation. A span that represents `β` well
/// represents `F'(α)·β` well, which is exactly the ranking a SEED needs — the
/// joint ψ/ρ search that follows is the estimator.
///
/// Two properties make this usable as-is rather than as an approximation to be
/// corrected: the profiled Gaussian REML the screen ranks with is invariant to
/// a global rescaling of its response (a rescale shifts the criterion by a
/// constant and moves `argmin` nowhere), so the unknown `E[z²]` factor and the
/// `F'` scale are both free; and `ȳ`/`z̄` are the weighted means, so a
/// weighted fit screens on its own measure.
///
/// The `z ⟂ x` step is the one assumption. When the latent driver correlates
/// with the covariates the surrogate picks up `(E[y|x] − ȳ)(E[z|x] − z̄)`,
/// which is a marginal-surface term. That is a bias in a SEED's ranking, not in
/// an estimand — the alternative on offer is screening against `y`, which is
/// that same wrong function with none of the right one added, or not screening
/// at all, which is the pure-geometry heuristic gam#2750 measured landing in
/// the wrong basin.
pub(crate) fn marginal_slope_screen_response(
    y: ArrayView1<'_, f64>,
    z: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
) -> Option<Array1<f64>> {
    let n = y.len();
    if n == 0 || z.len() != n || weights.len() != n {
        return None;
    }
    if !y.iter().chain(z.iter()).all(|v| v.is_finite()) {
        return None;
    }
    let total: f64 = weights.iter().filter(|w| w.is_finite()).sum();
    if !(total.is_finite() && total > 0.0) {
        return None;
    }
    let mean = |v: ArrayView1<'_, f64>| -> f64 {
        v.iter()
            .zip(weights.iter())
            .map(|(a, w)| if w.is_finite() { a * w } else { 0.0 })
            .sum::<f64>()
            / total
    };
    let (y_bar, z_bar) = (mean(y), mean(z));
    let surrogate =
        Array1::from_iter((0..n).map(|i| (y[i] - y_bar) * (z[i] - z_bar)));
    // A degenerate driver (no variation left after centering) carries no
    // slope signal at all; screening on a constant would rank every span
    // identically and is better declined than reported. The surrogate mean is
    // hoisted: this runs once per fit on every row, so recomputing it inside the
    // scan would make a linear check quadratic.
    let surrogate_mean = surrogate.sum() / n as f64;
    let spread = surrogate
        .iter()
        .map(|v| (v - surrogate_mean).abs())
        .fold(0.0_f64, f64::max);
    (spread > 0.0).then_some(surrogate)
}

/// Screen every AUTO measure-jet representer range in `spec` against the
/// response and write the winner back, in the spec's own ORIGINAL input units.
///
/// Returns the number of terms whose range moved. A term is eligible only when
/// its range is the auto sentinel (`length_scale == 0.0`) and its quadrature is
/// not frozen: an explicit `length_scale=` is a request, and a frozen term is a
/// replay with nothing left to seed.
///
/// Failure to screen is never an error. Every refusal path leaves the term at
/// the geometry heuristic, which is exactly the pre-#2750 behaviour.
///
/// # Where this is reached from, and where it is not (#2754/#2761)
///
/// `length_scale == 0.0` has ONE resolver, and the whole point of that sentence
/// is that it holds no matter which family entry point a model takes. The
/// builder's geometry heuristic is what makes a miss silent — a path that never
/// screens still fits, just to a different span — so the reached/unreached
/// inventory belongs here, in the resolver, where it can be read in one place:
///
/// | entry point | screening response | status |
/// |---|---|---|
/// | `fit_standard_model` | `y` | screened (#2750) |
/// | `fit_bernoulli_marginal_slope_terms` | marginal: `y`; slope: `(y−ȳ)(z−z̄)` | screened (#2754) |
/// | `fit_transformation_normal` | `response` | screened (#2754) |
/// | the CTN cross-fit Stage-1 builder | full `response`, BEFORE the freeze | screened (#2754) |
/// | `fit_survival_marginal_slope_terms` | — | **not derived** |
/// | `fit_latent_survival_terms`, `fit_latent_binary_terms` | — | **not derived** |
/// | the `*_location_scale` families | — | **not derived** |
///
/// "Not derived" is a statement about the screening TARGET, not an oversight
/// left unexamined. Each of those families' surfaces enters a likelihood in
/// which the response is not a direct readout of the surface — a survival
/// marginal-slope block is modulated by the risk set carried in
/// `age_entry`/`age_exit`, and a location-scale scale block enters through a
/// variance rather than a mean — so screening them against the raw response
/// would rank spans by their fit to a function the surface is not. Inventing
/// one per family without a fixture that can grade it would be landing an
/// unmeasured modelling choice in five places at once; the honest state is that
/// they still take the geometry heuristic, and that this table says so.
pub(crate) fn seed_measure_jet_auto_ranges(
    data: ArrayView2<'_, f64>,
    y: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    spec: &mut TermCollectionSpec,
) -> usize {
    let n = data.nrows();
    if y.len() != n || weights.len() != n || n == 0 {
        return 0;
    }
    let positive_weights = weights.iter().all(|w| w.is_finite() && *w > 0.0);
    let mut seeded = 0usize;
    for term in spec.smooth_terms.iter_mut() {
        let SmoothBasisSpec::MeasureJet {
            feature_cols,
            spec: mj,
            input_scale,
        } = &mut term.basis
        else {
            continue;
        };
        if mj.length_scale != 0.0 || mj.frozen_quadrature.is_some() || input_scale.is_some() {
            continue;
        }
        let Ok(columns) = select_columns(data, feature_cols) else {
            continue;
        };
        // The basis is realized in the auto-standardized frame; screen there,
        // then hand the winner back in original units because a FRESH spec's
        // `length_scale` is an original-units request (the scale contract's
        // asymmetric fresh/replay rule).
        let Ok(scale) =
            gam_terms::smooth::input_standardization::estimate_isotropic_scale(columns.view())
        else {
            continue;
        };
        let mut standardized = columns;
        scale.standardize(&mut standardized);
        let mut screen_spec = mj.clone();
        // Center selection happens in the standardized frame here, so a
        // resolved (already-standardized-by-the-builder) strategy would be
        // double-converted. Only auto strategies reach this path; anything
        // carrying explicit coordinates is left to the builder.
        if matches!(
            screen_spec.center_strategy,
            gam_terms::basis::CenterStrategy::UserProvided(_)
        ) {
            continue;
        }
        screen_spec.identifiability = gam_terms::basis::MeasureJetIdentifiability::CenterSumToZero;
        let screened = screen_measure_jet_range(
            standardized.view(),
            y,
            positive_weights.then_some(weights),
            &screen_spec,
        );
        let Some(ell) = screened else {
            continue;
        };
        let original = scale
            .to_original_units(gam_terms::StandardizedUnits::new(ell))
            .original_value();
        if original.is_finite() && original > 0.0 {
            mj.length_scale = original;
            seeded += 1;
        }
    }
    seeded
}

#[cfg(test)]
mod marginal_slope_screen_response_tests {
    use super::*;
    use gam_math::probability::{normal_cdf, normal_pdf};

    fn splitmix(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(state: &mut u64) -> f64 {
        ((splitmix(state) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(state: &mut u64) -> f64 {
        // `unit` draws from the open interval (0, 1), so `ln u1` is finite.
        let u1 = unit(state);
        let u2 = unit(state);
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    fn pearson(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len() as f64;
        let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
        let mut sab = 0.0;
        let mut saa = 0.0;
        let mut sbb = 0.0;
        for (x, y) in a.iter().zip(b) {
            sab += (x - ma) * (y - mb);
            saa += (x - ma) * (x - ma);
            sbb += (y - mb) * (y - mb);
        }
        sab / (saa.sqrt() * sbb.sqrt())
    }

    /// The derivation the slope screening surrogate rests on, checked
    /// against a probit sample rather than asserted: binning `s = (y−ȳ)(z−z̄)`
    /// by `x` must recover `F'(α(x))·β(x)`, NOT `α(x)`.
    ///
    /// This is the property that makes the surrogate the right ranking target
    /// for the slope span. Screening against `y` — the only other response
    /// on hand at that point in the fit — recovers `α` instead, which is a
    /// different function; the test pins the separation by scoring the binned
    /// surrogate against BOTH candidate truths on the same bins.
    #[test]
    fn slope_screen_surrogate_tracks_the_slope_surface_not_the_marginal_2754() {
        const N: usize = 200_000;
        const BINS: usize = 20;
        let alpha_true = |x: f64| -0.2 + 0.7 * (std::f64::consts::PI * x).sin();
        let beta_true = |x: f64| 0.2 + 0.9 * x;

        let mut state = 0x2754_2026_0811_0001_u64;
        let mut xs = vec![0.0; N];
        let mut zs = vec![0.0; N];
        let mut ys = vec![0.0; N];
        for i in 0..N {
            let x = unit(&mut state);
            let z = normal(&mut state);
            let p = normal_cdf(alpha_true(x) + beta_true(x) * z);
            xs[i] = x;
            zs[i] = z;
            ys[i] = f64::from(unit(&mut state) < p);
        }
        let weights = Array1::<f64>::ones(N);
        let y = Array1::from(ys.clone());
        let z = Array1::from(zs.clone());
        let surrogate =
            marginal_slope_screen_response(y.view(), z.view(), weights.view())
                .expect("a non-degenerate driver must produce a surrogate");
        assert_eq!(surrogate.len(), N);

        // Bin by x and average, so what is compared is the CONDITIONAL mean the
        // derivation is about rather than the per-row noise it sits under.
        let mut bin_sum = vec![0.0; BINS];
        let mut bin_count = vec![0.0; BINS];
        let mut bin_x = vec![0.0; BINS];
        for i in 0..N {
            let b = ((xs[i] * BINS as f64) as usize).min(BINS - 1);
            bin_sum[b] += surrogate[i];
            bin_x[b] += xs[i];
            bin_count[b] += 1.0;
        }
        let binned: Vec<f64> = (0..BINS).map(|b| bin_sum[b] / bin_count[b]).collect();
        let centers: Vec<f64> = (0..BINS).map(|b| bin_x[b] / bin_count[b]).collect();
        // The derivation's predicted conditional mean, and the response the
        // surrogate exists to avoid.
        let predicted: Vec<f64> = centers
            .iter()
            .map(|&x| normal_pdf(alpha_true(x)) * beta_true(x))
            .collect();
        let marginal: Vec<f64> = centers.iter().map(|&x| normal_cdf(alpha_true(x))).collect();

        let to_predicted = pearson(&binned, &predicted);
        let to_marginal = pearson(&binned, &marginal);
        println!(
            "[#2754 surrogate] corr(binned s, F'(alpha)*beta)={to_predicted:.4} \
             corr(binned s, marginal E[y|x])={to_marginal:.4}"
        );
        assert!(
            to_predicted > 0.95,
            "the slope screening surrogate must track F'(alpha)*beta (got {to_predicted:.4}); \
             the derivation behind `marginal_slope_screen_response` is what the screen's \
             ranking rests on"
        );
        assert!(
            to_predicted > to_marginal + 0.2,
            "the surrogate must separate the slope surface from the marginal one: \
             corr to F'(alpha)*beta = {to_predicted:.4} vs corr to E[y|x] = {to_marginal:.4}"
        );
    }

    /// A driver with no variation carries no slope signal, so the surrogate
    /// declines instead of handing the screen a constant every span fits equally.
    #[test]
    fn slope_screen_surrogate_declines_a_degenerate_driver_2754() {
        let y = Array1::from(vec![0.0, 1.0, 1.0, 0.0]);
        let z = Array1::from(vec![0.5, 0.5, 0.5, 0.5]);
        let w = Array1::<f64>::ones(4);
        assert!(
            marginal_slope_screen_response(y.view(), z.view(), w.view()).is_none(),
            "a constant latent driver must not be screened against"
        );
        // Weighted means, not arithmetic ones: a weighted fit screens on its own
        // measure. With all mass on rows 0 and 1 the centering must use those.
        let w2 = Array1::from(vec![1.0, 1.0, 0.0, 0.0]);
        let z2 = Array1::from(vec![-1.0, 1.0, 7.0, -7.0]);
        let s = marginal_slope_screen_response(y.view(), z2.view(), w2.view())
            .expect("a varying driver must produce a surrogate");
        // y_bar = 0.5, z_bar = 0.0 under w2.
        assert!((s[0] - 0.5).abs() < 1e-12, "s[0]={} != 0.5", s[0]);
        assert!((s[1] - 0.5).abs() < 1e-12, "s[1]={} != 0.5", s[1]);
    }
}

#[cfg(test)]
mod range_screen_tests {
    use super::*;

    /// A 1-D scatter with a deterministic irregular spacing, so the median nearest
    /// node spacing is a real median rather than a constant grid step.
    fn chart() -> Array2<f64> {
        Array2::from_shape_fn((240, 1), |(i, _)| {
            let t = i as f64 / 239.0;
            t + 0.04 * (7.0 * t).sin()
        })
    }

    fn response(data: &Array2<f64>) -> Array1<f64> {
        Array1::from_shape_fn(data.nrows(), |i| {
            (4.0 * data[(i, 0)]).sin() + 0.1 * (i as f64 * 1.618).sin()
        })
    }

    fn spec() -> gam_terms::basis::MeasureJetBasisSpec {
        gam_terms::basis::MeasureJetBasisSpec {
            center_strategy: gam_terms::basis::CenterStrategy::FarthestPoint { num_centers: 40 },
            ..gam_terms::basis::MeasureJetBasisSpec::default()
        }
    }

    /// The slope at the middle of equally spaced samples, by the least-squares cubic, and
    /// the half-width of its two-sided Student-t interval at level `1e-9`.
    ///
    /// The samples carry the criterion's rounding, which is set by the conditioning of
    /// everything between `ln ℓ` and the value and not by the size of the value (#4586). The
    /// residual about the cubic measures it here. Anything a cubic misses lands in the
    /// same residual, so it widens the interval too.
    fn measured_slope(samples: &[f64], step: f64) -> (f64, f64) {
        let half = samples.len() / 2;
        // Offsets from the middle sample, so the sums below round at the variation of the
        // samples and not at their level.
        let points: Vec<(f64, f64)> = samples
            .iter()
            .enumerate()
            .map(|(i, value)| (i as f64 - half as f64, value - samples[half]))
            .collect();
        let power = |k: i32| points.iter().map(|(t, _)| t.powi(k)).sum::<f64>();
        let moment = |k: i32| points.iter().map(|(t, value)| t.powi(k) * value).sum::<f64>();
        // Even and odd powers are orthogonal on a symmetric grid.
        let solve = |a: f64, b: f64, c: f64, f: f64, g: f64| {
            let determinant = a * c - b * b;
            ((c * f - b * g) / determinant, (a * g - b * f) / determinant)
        };
        let (even0, even2) = solve(power(0), power(2), power(4), moment(0), moment(2));
        let (odd1, odd3) = solve(power(2), power(4), power(6), moment(1), moment(3));
        let residual = points
            .iter()
            .map(|(t, value)| (value - even0 - t * (odd1 + t * (even2 + t * odd3))).powi(2))
            .sum::<f64>();
        let freedom = (points.len() - 4) as f64;
        let slope_variance = power(6) / (power(2) * power(6) - power(4).powi(2));
        let quantile = gam_math::probability::student_t_quantile(1.0 - 0.5e-9, freedom)
            .expect("a Student-t quantile at positive degrees of freedom");
        (
            odd1 / step,
            quantile * (residual / freedom * slope_variance).sqrt() / step,
        )
    }

    /// #2902, #4586: the screen's exact `ln ℓ` jet against slopes measured on its own
    /// value and gradient, a few node spacings above the window floor, where the section
    /// keeps every direction, and further up, where it drops some. The certified
    /// multi-start screen then returns a range inside the window.
    #[test]
    fn range_screen_jet_matches_its_measured_slopes_2902() {
        let data = chart();
        let y = response(&data);
        let spec = spec();
        let (lower, upper) =
            gam_terms::basis::measure_jet_ln_range_window(data.view(), &spec).expect("window");
        let step = 1e-3 / 16.0;
        for offset in [0.4_f64, 1.0, 1.6] {
            let at = lower + offset;
            let jets: Vec<(f64, f64, f64)> = (-16..=16)
                .map(|k| {
                    measure_jet_range_screen_jet(
                        data.view(),
                        y.view(),
                        None,
                        &spec,
                        at + f64::from(k) * step,
                    )
                    .expect("the screen jet at a representable range")
                })
                .collect();
            let (_, first, second) = jets[16];
            let values: Vec<f64> = jets.iter().map(|jet| jet.0).collect();
            let gradients: Vec<f64> = jets.iter().map(|jet| jet.1).collect();
            for (name, jet, (slope, band)) in [
                ("V′", first, measured_slope(&values, step)),
                ("V″", second, measured_slope(&gradients, step)),
            ] {
                eprintln!(
                    "[4586] ln ℓ = {at:.4}: {name} {jet} vs measured {slope}, apart by {:.3e}, \
                     band {band:.3e}",
                    (jet - slope).abs()
                );
                assert!(
                    (jet - slope).abs() <= band,
                    "ln ℓ = {at}: {name} {jet} vs measured slope {slope}, band {band:e}"
                );
                assert!(
                    band <= 1e-2 * (1.0 + slope.abs()),
                    "ln ℓ = {at}: {name} is measured only to {band:e}, too coarsely to test \
                     a jet of size {slope:e}"
                );
            }
        }
        let screened = screen_measure_jet_range(data.view(), y.view(), None, &spec)
            .expect("at least one certified range search");
        let ln_screened = screened.ln();
        // The screen answers in ℓ and the window is stated in `ln ℓ`, so the only
        // slack a containment check is owed is that round trip: `exp` then `ln`,
        // each correctly rounded, against the bound's own formation. Eight
        // roundings is a generous count of that path, and lands about five
        // decades under the `1e-9` this replaces, which stood for no arithmetic
        // at all.
        let round_trip =
            gam_linalg::roundoff::accumulation_growth(8) * (1.0 + ln_screened.abs().max(1.0));
        assert!(
            ln_screened >= lower - round_trip && ln_screened <= upper + round_trip,
            "the screened range ln ℓ = {ln_screened} left the window [{lower}, {upper}] \
             by more than the {round_trip:e} the ℓ round trip costs"
        );
    }
}
