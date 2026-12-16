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
// columns become collinear and their directions leave the design one after
// another. Measured end-to-end on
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
// `ln ℓ` jet, and the lowest range those searches visit is the seed (see
// `screen_measure_jet_range`). Two consequences are accepted openly:
//
//   * on a multi-term formula the screen ranks the term's own fit to `y`, not
//     its fit to the partial residual. It is a seed; the joint ψ/ρ search that
//     follows is the estimator.
//   * on a non-Gaussian family the screen is Gaussian-REML on the response
//     scale. Still strictly more informed than the geometry-only heuristic it
//     replaces, which never looks at `y` at all.

/// The screening criterion and its exact `ln ℓ` derivatives at one range:
/// `(V, V′, V″)` for the profiled Gaussian REML of `[1 | X(ℓ)]` with the term's
/// single jet-energy penalty, with λ profiled out.
///
/// `data` holds the term's feature columns in the STANDARDIZED frame the basis is
/// realized in, and `ln_ell` is a standardized log range, so this never has to
/// reason about the input-frame conversion the term-collection builder owns.
///
/// The design jets come from
/// [`gam_terms::basis::build_measure_jet_basis_psi_derivatives`]; the penalty does not
/// depend on ℓ. [`profiled_gaussian_reml_psi_jet`] turns them into
/// the λ-profiled jet: the envelope gradient and the Schur-complemented
/// curvature. That routine carries two coordinates `(κ, η)`. The screen has only
/// `η = ln ℓ`, so the κ blocks are exact zeros and only the η entries are read.
///
/// The evaluator inverts the design's Gram, which the longest ranges make singular. So the
/// design is first written in coefficients in which a direction can leave without moving the
/// rest: the unpenalized columns are orthonormal, the penalized ones are orthogonal to them
/// and carry the identity as their penalty. A direction with Gram eigenvalue `μ` then takes
/// `½ log(1 + μ/λ)` of the criterion and nothing else, and [`identifiable_subspace_chart_jet`]
/// drops it once `μ` is negligible.
fn measure_jet_range_screen_jet(
    data: ArrayView2<'_, f64>,
    y: ArrayView1<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    spec: &gam_terms::basis::MeasureJetBasisSpec,
    ln_ell: f64,
) -> Result<(f64, f64, f64), EstimationError> {
    use gam_linalg::faer_ndarray::{FaerEigh, FaerQr};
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
    let (Some(design_first), Some(design_second)) =
        (jets.design_first.first(), jets.design_second_diag.first())
    else {
        crate::bail_invalid_estim!("measure-jet range screen: the ψ jets carry no ln ℓ coordinate");
    };
    let smooth_design = basis.design.to_dense();
    let (n, p) = smooth_design.dim();
    if n != y.len()
        || p == 0
        || design_first.dim() != (n, p)
        || design_second.dim() != (n, p)
    {
        crate::bail_invalid_estim!("measure-jet range screen: design and jet shapes disagree");
    }
    // `X = [X₀ | X₁]` with `X₀` the penalty's null space, the affine functions and so the
    // intercept among them, and `X₁` scaled so that its penalty is the identity.
    let (values, vectors) = basis.active_penalties[0]
        .matrix
        .eigh(faer::Side::Lower)
        .map_err(EstimationError::LinearSystemSolveFailed)?;
    let nullity = basis.active_penalties[0].nullity;
    let root = Array1::from_shape_fn(n, |row| weights.map_or(1.0, |weights| weights[row].sqrt()));
    // `√w` on every row: weighted Gaussian REML is ordinary REML on the scaled
    // rows, up to a `log|W|` constant that does not move with ℓ.
    let rows = |block: &Array2<f64>| block * &root.view().insert_axis(ndarray::Axis(1));
    let mut scaled = vectors.slice(s![.., nullity..]).to_owned();
    for (mut column, &value) in scaled.columns_mut().into_iter().zip(values.slice(s![nullity..])) {
        column /= value.sqrt();
    }
    let (free, _) = rows(&fast_ab(&smooth_design, &vectors.slice(s![.., ..nullity])))
        .qr()
        .map_err(EstimationError::LinearSystemSolveFailed)?;
    let residualized = |block: &Array2<f64>| {
        let block = rows(&fast_ab(block, &scaled));
        &block - &fast_ab(&free, &fast_atb(&free, &block))
    };
    let design = residualized(&smooth_design);
    let first = residualized(design_first);
    let second = residualized(design_second);
    let response = &y * &root;
    let chart_jet = identifiable_subspace_chart_jet(&design, &first, &second).ok_or_else(|| {
        EstimationError::InvalidInput(
            "measure-jet range screen: the representer design identifies no curved direction"
                .to_string(),
        )
    })?;
    let IdentifiableChartJet {
        value: transform,
        first: transform_first,
        second: transform_second,
    } = &chart_jet;
    // `X(ℓ)T(ℓ)` and its first two ℓ-derivatives.
    let design_first_chart = fast_ab(&first, transform) + fast_ab(&design, transform_first);
    let design_second_chart = fast_ab(&second, transform)
        + fast_ab(&first, transform_first) * 2.0
        + fast_ab(&design, transform_second);
    let design_chart = fast_ab(&design, transform);
    // `T(ℓ)ᵀT(ℓ)`, the penalty in this chart, and its first two ℓ-derivatives; each mixed
    // pair is twice the symmetric part of one product. The free columns take zeros.
    let bordered = |block: Array2<f64>| {
        let mut out = Array2::<f64>::zeros((nullity + block.nrows(), nullity + block.ncols()));
        out.slice_mut(s![nullity.., nullity..]).assign(&((&block + &block.t()) * 0.5));
        out
    };
    let penalty = bordered(fast_atb(transform, transform));
    let penalty_first = bordered(fast_atb(transform_first, transform) * 2.0);
    let penalty_second = bordered(
        fast_atb(transform_first, transform_first) * 2.0
            + fast_atb(transform_second, transform) * 2.0,
    );
    let still = Array2::<f64>::zeros((n, nullity));
    let beside = |left: &Array2<f64>, right: &Array2<f64>| {
        ndarray::concatenate![ndarray::Axis(1), left.view(), right.view()]
    };
    let design = beside(&free, &design_chart);
    let first = beside(&still, &design_first_chart);
    let second = beside(&still, &design_second_chart);
    let kept = design.ncols();
    let zero_design = Array2::<f64>::zeros((n, kept));
    let zero_penalty = Array2::<f64>::zeros((kept, kept));
    let jet = profiled_gaussian_reml_psi_jet(
        &design,
        &penalty,
        &PsiCoordinateBlocks {
            design_first: [&zero_design, &first],
            design_second: [&zero_design, &zero_design, &second],
            penalty_first: [&zero_penalty, &penalty_first],
            penalty_second: [&zero_penalty, &zero_penalty, &penalty_second],
        },
        response.view(),
    )?;
    Ok((jet.value, jet.gradient[1], jet.hessian[1][1]))
}

/// The chart `T` (`p × k`) that restricts a design to the subspace it actually
/// identifies, with the Gram the identity there: `(XT)ᵀ(XT) = I`, and its first
/// two derivatives along the design's `ln ℓ` jet.
///
/// ## Why this is needed at all
///
/// A Gaussian representer design LOSES RANK as the range grows — that is the
/// whole reason the range is worth screening — and the profiled evaluator
/// classifies the penalty in the `XᵀWX` metric (`L⁻¹ S L⁻ᵀ`, `L` the Cholesky
/// of the Gram). On a rank-deficient design that congruence turns an
/// exactly-PSD penalty into one with a negative eigenvalue and the evaluation
/// REFUSES: measured on the gam#2750 fixture, `-8.9e-8` at `ℓ = 0.166` and
/// `-2.8e-7` at `ℓ = 0.298`. A screen that refuses at exactly the ranges it
/// exists to reach would report the seed basin as the optimum for the second
/// time, which is the defect rather than a measurement of it.
///
/// The kept directions are the Gram eigendirections above `√ε` of the leading
/// eigenvalue — the half-mantissa bar, past which a direction cannot survive
/// being squared into a Gram and inverted back out with any significant digits.
///
/// ## Why the chart must move with ℓ (gam#2959)
///
/// For an invertible `A`, `T → TA` leaves the profiled criterion exactly
/// unchanged: `log|Aᵀ Tᵀ(XᵀWX + λS)T A|` and `log|λAᵀTᵀSTA|₊` both pick up
/// `2 ln|det A|`, which cancels in their difference, and the deviance is
/// invariant. So the criterion depends on `T` only through its SPAN, the kept
/// eigenspace of the Gram `G(ℓ) = XᵀX` — and that span rotates with `ℓ`
/// wherever a direction is dropped. A jet pushed through a frozen `T` differentiates
/// a criterion on a frozen subspace, which is not the criterion the screen
/// evaluates at a neighbouring range (#2959 measured V′ 9.620 against a central
/// difference of 9.635).
///
/// The chart used is `T(ℓ) = P(ℓ)·T₀`, with `P` the spectral projector onto the kept
/// eigenspace and `T₀` the whitened kept eigenvectors at this `ℓ`. It equals `T₀`
/// here and spans the kept eigenspace at every nearby `ℓ` on the same rank, so by
/// the invariance above its jet is the criterion's exact jet. The projector's
/// derivatives follow from `P² = P` and `GP = PG` differentiated twice; in the
/// eigenbasis of `G`, with `i` kept and `j` dropped,
///
/// ```text
/// Ṗᵢⱼ = Ġᵢⱼ / (λᵢ − λⱼ),     P̈ᵢⱼ = (G̈ + 2(ṖĠ − ĠṖ))ᵢⱼ / (λᵢ − λⱼ),
/// P̈_KK = −2 (Ṗ²)_KK,        Ṗ_KK = Ṗ_DD = 0,
/// ```
///
/// where `Ġ = ẊᵀX + XᵀẊ` and `G̈ = ẌᵀX + 2ẊᵀẊ + XᵀẌ`. Every denominator spans the
/// `√ε` cut, `λᵢ > cut ≥ λⱼ`; where it closes, a direction is crossing the cut and
/// the criterion itself steps there.
struct IdentifiableChartJet {
    value: Array2<f64>,
    first: Array2<f64>,
    second: Array2<f64>,
}

fn identifiable_subspace_chart_jet(
    design: &Array2<f64>,
    design_first: &Array2<f64>,
    design_second: &Array2<f64>,
) -> Option<IdentifiableChartJet> {
    use gam_linalg::faer_ndarray::{fast_ab, fast_ata, fast_atb};
    let p = design.ncols();
    if p == 0 {
        return None;
    }
    let gram = fast_ata(design);
    let (values, vectors) = gam_linalg::faer_ndarray::strict_symmetric_eigh(
        &gram,
        // `fast_ata` accumulates one triangle and mirrors it.
        gam_linalg::roundoff::SymmetricAssembly::Mirrored,
        faer::Side::Lower,
    )
    .ok()?;
    let leading = values.iter().copied().fold(0.0_f64, |a, v| a.max(v));
    if !(leading.is_finite() && leading > 0.0) {
        return None;
    }
    let cut = leading * f64::EPSILON.sqrt();
    let kept: Vec<usize> = (0..p).filter(|&i| values[i] > cut).collect();
    if kept.is_empty() {
        return None;
    }
    let is_kept: Vec<bool> = (0..p).map(|i| values[i] > cut).collect();
    // The Gram's ℓ-jet in its own eigenbasis.
    let rotated = fast_ab(design, &vectors);
    let rotated_first = fast_ab(design_first, &vectors);
    let rotated_second = fast_ab(design_second, &vectors);
    let cross = fast_atb(&rotated_first, &rotated);
    let gram_first = &cross + &cross.t();
    let cross_second = fast_atb(&rotated_second, &rotated);
    let gram_second =
        &cross_second + &cross_second.t() + fast_atb(&rotated_first, &rotated_first) * 2.0;
    // `Ṗ`: nonzero only on the kept × dropped blocks.
    let mut projector_first = Array2::<f64>::zeros((p, p));
    for i in 0..p {
        for j in 0..p {
            if is_kept[i] && !is_kept[j] {
                let entry = gram_first[(i, j)] / (values[i] - values[j]);
                projector_first[(i, j)] = entry;
                projector_first[(j, i)] = entry;
            }
        }
    }
    // `P̈` on the kept columns: the kept × kept block and the dropped × kept block.
    let commutator = fast_ab(&projector_first, &gram_first) - fast_ab(&gram_first, &projector_first);
    let projector_square = fast_ab(&projector_first, &projector_first);
    let mut projector_second_kept = Array2::<f64>::zeros((p, kept.len()));
    for (column, &k) in kept.iter().enumerate() {
        for row in 0..p {
            projector_second_kept[(row, column)] = if is_kept[row] {
                -2.0 * projector_square[(row, k)]
            } else {
                // `P̈` is symmetric, so its dropped × kept entry is the kept × dropped one.
                (gram_second[(k, row)] + 2.0 * commutator[(k, row)]) / (values[k] - values[row])
            };
        }
    }
    // `T₀`, `Ṗ T₀` and `P̈ T₀` in the eigenbasis: column `c` reads the projector
    // derivatives' kept column `kept[c]`, scaled by `λ^{-1/2}`.
    let mut value = Array2::<f64>::zeros((p, kept.len()));
    let mut first = Array2::<f64>::zeros((p, kept.len()));
    let mut second = Array2::<f64>::zeros((p, kept.len()));
    for (column, &k) in kept.iter().enumerate() {
        let inverse_root = values[k].sqrt().recip();
        value[(k, column)] = inverse_root;
        for row in 0..p {
            first[(row, column)] = projector_first[(row, k)] * inverse_root;
            second[(row, column)] = projector_second_kept[(row, column)] * inverse_root;
        }
    }
    Some(IdentifiableChartJet {
        value: fast_ab(&vectors, &value),
        first: fast_ab(&vectors, &first),
        second: fast_ab(&vectors, &second),
    })
}

/// The screened range for ONE measure-jet term, in standardized units, or
/// `None` when no trial range could be evaluated.
///
/// The range is searched over the term's own `ln ℓ` window
/// ([`gam_terms::basis::measure_jet_ln_range_window`]: the node-spacing floor and
/// the feasibility ceiling) by the workspace's outer engine, on the exact
/// criterion jet [`measure_jet_range_screen_jet`] supplies. The criterion is not
/// unimodal in `ln ℓ` (see the module docs), so one search from one seed is
/// caged in its first basin. So the engine starts from each node of the term's
/// realized scale band ([`gam_terms::basis::measure_jet_range_bracket`]): lengths
/// the basis already derived, not a lattice this screen chose.
///
/// The lowest range the searches visited is the answer, whatever each of them
/// certified. It is a starting range; the joint ψ/ρ search that follows is the one
/// that certifies.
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
    // The screen's REML is over `X(ℓ)`, which holds the intercept, and keeps
    // `X(ℓ)` at one column per center for every ℓ > 0, so the coefficient
    // count the engine sizes its resolution by is fixed across the window.
    let p_coefficients = {
        let mut sizing = spec.clone();
        sizing.length_scale = bracket.nodes.iter().copied().find(|node| node.is_finite() && *node > 0.0)?;
        sizing.double_penalty = false;
        gam_terms::basis::build_measure_jet_basis(data, &sizing).ok()?.design.ncols()
    };
    // The lowest `(V, ln ℓ)` visited so far, handed from one search to the next.
    let mut lowest: Option<(f64, f64)> = None;
    let visit = |lowest: &mut Option<(f64, f64)>, ln_ell: f64| {
        let jet = measure_jet_range_screen_jet(data, y, weights, spec, ln_ell).map_err(refuse)?;
        if jet.0.is_finite() && lowest.is_none_or(|(value, _)| jet.0 < value) {
            *lowest = Some((jet.0, ln_ell));
        }
        Ok::<_, EstimationError>(jet)
    };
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
            lowest,
            |lowest: &mut Option<(f64, f64)>, rho: &Array1<f64>| {
                visit(lowest, rho[0]).map(|(value, _, _)| value)
            },
            |lowest: &mut Option<(f64, f64)>, rho: &Array1<f64>| {
                let (cost, gradient, curvature) = visit(lowest, rho[0])?;
                Ok(OuterEval {
                    cost,
                    gradient: Array1::from_vec(vec![gradient]),
                    hessian: HessianValue::Dense(Array2::from_elem((1, 1), curvature)),
                    inner_beta_hint: None,
                })
            },
            None::<fn(&mut Option<(f64, f64)>)>,
            None::<
                fn(
                    &mut Option<(f64, f64)>,
                    &Array1<f64>,
                ) -> Result<gam_problem::EfsEval, EstimationError>,
            >,
        );
        if let Err(error) = problem.run(&mut objective, "measure-jet representer range screen") {
            log::debug!("measure-jet range search from ln ℓ = {start:.4}: {error}");
        }
        lowest = objective.state;
    }
    lowest.map(|(_, ln_ell)| ln_ell.exp())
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
            center_strategy: gam_terms::basis::CenterStrategy::FarthestPoint {
                num_centers: 40,
            },
            ..gam_terms::basis::MeasureJetBasisSpec::default()
        }
    }

    /// Integral of equally spaced samples, by Simpson's rule.
    fn simpson(samples: impl ExactSizeIterator<Item = f64>, step: f64) -> f64 {
        let last = samples.len() - 1;
        assert!(last.is_multiple_of(2), "Simpson's rule needs an even number of intervals");
        let sum: f64 = samples
            .enumerate()
            .map(|(i, value)| match i {
                0 => value,
                i if i == last => value,
                i if i % 2 == 1 => 4.0 * value,
                _ => 2.0 * value,
            })
            .sum();
        sum * step / 3.0
    }

    /// The criterion is a continuous function of the range: between neighbours of a fine grid
    /// over the whole window it changes by what its slope says. A basis that dropped its
    /// unresolved directions made it jump by 0.5 to 2 instead, at a dozen ranges.
    #[test]
    fn the_criterion_does_not_jump_anywhere_in_the_window() {
        let data = chart();
        let y = response(&data);
        let spec = spec();
        let (lower, upper) =
            gam_terms::basis::measure_jet_ln_range_window(data.view(), &spec).expect("window");
        let steps = 800;
        let step = (upper - lower) / f64::from(steps);
        let jets: Vec<(f64, f64, f64)> = (0..=steps)
            .map(|k| {
                let ln_ell = lower + step * f64::from(k);
                measure_jet_range_screen_jet(data.view(), y.view(), None, &spec, ln_ell)
                    .expect("the screen jet at a representable range")
            })
            .collect();
        let (mut worst, mut place) = (0.0_f64, lower);
        for (k, pair) in jets.windows(2).enumerate() {
            let jump = pair[1].0 - pair[0].0 - 0.5 * step * (pair[0].1 + pair[1].1);
            if !(jump.abs() <= worst) {
                (worst, place) = (jump.abs(), lower + step * k as f64);
            }
        }
        eprintln!("largest jump {worst:.1e} at ln ℓ = {place:.3}");
        assert!(worst < 0.02, "the criterion jumps by {worst} at ln ℓ = {place}");
    }

    /// #2902, #4586: the screen's `ln ℓ` jet against the changes of its own value. On a
    /// stretch `[c − h, c + h]`,
    ///
    /// ```text
    /// V(c + h) − V(c − h)         = ∫ V′(c + t) dt,
    /// V(c + h) − 2V(c) + V(c − h) = ∫ (h − |t|) V″(c + t) dt.
    /// ```
    ///
    /// The integrals average the rounding of single values out. The first stretch keeps every
    /// direction; in the later ones more and more of them have faded out, so the jet has to
    /// carry how the columns turn and scale. The screen then returns a range inside the window
    /// that no node of the scale band beats.
    #[test]
    fn range_screen_jet_integrates_to_the_change_of_the_value_2902() {
        let data = chart();
        let y = response(&data);
        let spec = spec();
        let (lower, upper) =
            gam_terms::basis::measure_jet_ln_range_window(data.view(), &spec).expect("window");
        let jet = |ln_ell: f64| {
            measure_jet_range_screen_jet(data.view(), y.view(), None, &spec, ln_ell)
                .expect("the screen jet at a representable range")
        };
        for (offset, half) in [(0.4, 0.02), (0.965, 0.02), (1.57, 0.02), (3.17, 0.02), (3.785, 0.01)] {
            let step = half / 16.0;
            let jets: Vec<(f64, f64, f64)> = (-16..=16)
                .map(|k| jet(lower + offset + f64::from(k) * step))
                .collect();
            let (first, middle, last) = (jets[0].0, jets[16].0, jets[32].0);
            // The weight h − |t| has a corner in the middle: one integral on each side.
            let bent = |side: &[(f64, f64, f64)], rising: bool| {
                let weighted = side.iter().enumerate().map(|(k, jet)| {
                    let t = if rising { k } else { 16 - k };
                    t as f64 * step * jet.2
                });
                simpson(weighted, step)
            };
            for (name, change, integral, size, tolerance) in [
                (
                    "V′",
                    last - first,
                    simpson(jets.iter().map(|jet| jet.1), step),
                    2.0 * half * (1.0 + jets[16].1.abs()),
                    1e-5,
                ),
                (
                    "V″",
                    (last - middle) - (middle - first),
                    bent(&jets[..=16], true) + bent(&jets[16..], false),
                    half * half * (1.0 + jets[16].2.abs()),
                    3e-3,
                ),
            ] {
                let gap = (integral - change).abs() / size;
                eprintln!("[4586] offset {offset}: {name} is off by {gap:.1e} of its size");
                assert!(
                    gap <= tolerance,
                    "around ln ℓ = {}: {name} integrates to {integral:e}, but the value changes \
                     by {change:e}",
                    lower + offset
                );
            }
        }
        let screened = screen_measure_jet_range(data.view(), y.view(), None, &spec)
            .expect("a range the screen could evaluate");
        let ln_screened = screened.ln();
        // The screen answers in `ℓ` and the window is stated in `ln ℓ`: `exp` then `ln`.
        let round_trip =
            gam_linalg::roundoff::accumulation_growth(8) * (1.0 + ln_screened.abs().max(1.0));
        assert!(
            ln_screened >= lower - round_trip && ln_screened <= upper + round_trip,
            "the screened range ln ℓ = {ln_screened} left the window [{lower}, {upper}] \
             by more than the {round_trip:e} the ℓ round trip costs"
        );
        let reached = jet(ln_screened).0;
        let bracket = gam_terms::basis::measure_jet_range_bracket(data.view(), &spec)
            .expect("the scale band of the fixture");
        for &node in &bracket.nodes {
            let value = jet(node.ln().clamp(lower, upper)).0;
            assert!(
                reached <= value,
                "the screen returned V = {reached} at ln ℓ = {ln_screened}, but the band node \
                 {node} has V = {value}"
            );
        }
    }
}
