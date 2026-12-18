use super::*;
use approx::assert_abs_diff_eq;
use ndarray::{Array1, Array2, array};

fn evaluate_splines_at_point(x: f64, degree: usize, knots: ArrayView1<f64>) -> Array1<f64> {
    let rows = BsplineRows::new(knots, degree, 0).expect("valid knots");
    rows.dense(ndarray::aview1(&[x])).row(0).to_owned()
}

#[test]
fn test_thin_plate_kernel_matches_dimensionspecific_forms() {
    let dist2 = 4.0;
    assert_abs_diff_eq!(ThinPlateOrder::full(1).kernel().eval(dist2).unwrap(), 8.0);
    assert_abs_diff_eq!(
        ThinPlateOrder::full(2).kernel().eval(dist2).unwrap(),
        0.5 * dist2 * dist2.ln(),
        epsilon = 1e-12
    );
    assert_abs_diff_eq!(ThinPlateOrder::full(3).kernel().eval(dist2).unwrap(), -2.0);
    assert_abs_diff_eq!(ThinPlateOrder::full(3).kernel().eval(0.0).unwrap(), 0.0);

    // d=4: general kernel with m=3, power = 2*3-4 = 2, d even & m>=d/2
    let val4 = ThinPlateOrder::full(4).kernel().eval(dist2).unwrap();
    assert!(val4.is_finite(), "d=4 kernel should be finite, got {val4}");
    assert_ne!(val4, 0.0, "d=4 kernel at dist2=4 should be nonzero");

    // d=5: m=3, power = 2*3-5 = 1 (odd) → c * r^1
    let val5 = ThinPlateOrder::full(5).kernel().eval(dist2).unwrap();
    assert!(val5.is_finite(), "d=5 kernel should be finite, got {val5}");

    // d=19: m=10, power = 1 → c * r
    let val19 = ThinPlateOrder::full(19).kernel().eval(dist2).unwrap();
    assert!(
        val19.is_finite(),
        "d=19 kernel should be finite, got {val19}"
    );

    // Zero distance always returns zero
    assert_abs_diff_eq!(ThinPlateOrder::full(7).kernel().eval(0.0).unwrap(), 0.0);
}

/// The range the double-penalty null-space ridge `P` ships with.
enum RidgeRange {
    /// An uncentered smooth of order 1 or 2: the constant or line with the mean
    /// and the mean slope of `f`.
    MeanAndSlope { order: usize },
    /// `range(P) = span(φ_c)`, the mean slope over the constrained chart (#1561).
    MeanSlope,
}

/// `P = c·φ_cφ_cᵀ` with `c > 0`, where `φ_c = Zᵀφ` is the mean slope
/// `(f(b) − f(a))/(b − a)` as a row over the constrained coefficients. So `P`
/// charges the null function, whose ends differ, and leaves `{f : f(b) = f(a)}`
/// unpenalized (#1561). The knots are clamped, so `f(a) = β₁` and `f(b) = β_p`
/// and `φ = (e_p − e₁)/(b − a)` is read off the knot vector without evaluating the
/// basis.
fn assert_ridge_range_is_mean_slope(result: &BasisBuildResult, label: &str) {
    let BasisMetadata::BSpline1D {
        knots,
        identifiability_transform: Some(transform),
        degree: Some(degree),
        ..
    } = &result.metadata
    else {
        panic!("{label}: a centered B-spline must carry its knots, degree and transform");
    };
    let n_basis = knots.len() - degree - 1;
    let (left, right) = (knots[*degree], knots[n_basis]);
    assert!(
        knots.iter().take(degree + 1).all(|&t| t == left)
            && knots.iter().skip(n_basis).all(|&t| t == right),
        "{label}: an open smooth's knots must be clamped at [{left}, {right}]; got {knots:?}"
    );
    let mut raw_mean_slope = Array1::<f64>::zeros(n_basis);
    raw_mean_slope[0] = -1.0 / (right - left);
    raw_mean_slope[n_basis - 1] = 1.0 / (right - left);
    let phi = transform.t().dot(&raw_mean_slope);
    let p_null = &result.active_penalties[1].matrix;
    let p = phi.len();
    let phi_sq = phi.dot(&phi);
    let charge = phi.dot(&p_null.dot(&phi)) / (phi_sq * phi_sq);
    assert!(
        charge > 0.0,
        "{label}: P must charge the mean slope; got φᵀPφ/‖φ‖⁴ = {charge:e}"
    );
    let rank_one = Array2::from_shape_fn((p, p), |(i, j)| charge * phi[i] * phi[j]);
    let residual = (p_null - &rank_one)
        .iter()
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt();
    let p_norm = p_null.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(
        residual <= 1e-9 * p_norm,
        "{label}: P must be c·φ_cφ_cᵀ along the mean slope; got ‖P − c·φ_cφ_cᵀ‖_F = \
         {residual:e} against ‖P‖_F = {p_norm:e}"
    );
}

/// `P = c·∫(Πf)²` on an uncentered smooth, with `Πf` the constant (order 1) or the
/// line (order 2) that has the mean `m` and the mean slope `s/L` of `f`. Then
/// `∫(Πf)²/L = m² + s²/12`. On clamped knots `s = β_p − β₁`, and
/// `m = Σ βᵢ (tᵢ₊d₊₁ − tᵢ)/((d + 1)L)`, so the knots alone give the matrix.
fn assert_ridge_charges_mean_and_slope(result: &BasisBuildResult, order: usize, label: &str) {
    let BasisMetadata::BSpline1D {
        knots,
        identifiability_transform: None,
        degree: Some(degree),
        ..
    } = &result.metadata
    else {
        panic!("{label}: an uncentered B-spline must carry its knots and degree");
    };
    let p = knots.len() - degree - 1;
    let length = knots[p] - knots[*degree];
    let mean = Array1::from_shape_fn(p, |i| {
        (knots[i + degree + 1] - knots[i]) / ((degree + 1) as f64 * length)
    });
    let mut step = Array1::<f64>::zeros(p);
    if order == 2 {
        step[0] = -1.0;
        step[p - 1] = 1.0;
    }
    let want = Array2::from_shape_fn((p, p), |(i, j)| {
        mean[i] * mean[j] + step[i] * step[j] / 12.0
    });
    let want_norm = want.iter().map(|v| v * v).sum::<f64>().sqrt();
    let error = (&result.active_penalties[1].matrix - &(want / want_norm))
        .iter()
        .fold(0.0_f64, |worst, v| worst.max(v.abs()));
    assert!(
        error < 1e-9,
        "{label}: P must charge the mean and mean slope of f; largest error {error:e}"
    );
}

/// Shared contract probe for the double-penalty null-space shrinkage ridge `P`
/// produced by `build_bspline_basis_1d` (#1476/#1477).
///
/// Asserts the ridge contract directly from the SHIPPED constrained-chart
/// penalties:
///   * `rank(P) == nullity(S_c)` (one penalized direction per null direction)
///   * the function the ridge charges, `ridge_range`
///   * `rank(S_c) + rank(P) == p_constrained` (no unpenalized direction left,
///     so REML can shrink — never inflate — the null space, #1266)
///
/// `expected_nullity` pins the adapt-to-actual-null behavior: centered smooths
/// have `nullity(S_c)=1` (constant removed); an uncentered / constraint-free
/// smooth keeps its genuine polynomial null space, so the rebuilt ridge must
/// follow and produce `rank(P)=2` for an order-2 penalty.
fn assert_double_penalty_projector_contract(
    result: &BasisBuildResult,
    expected_nullity: usize,
    ridge_range: RidgeRange,
    label: &str,
) {
    assert_eq!(
        result.active_penalties.len(),
        2,
        "{label}: a free double-penalty basis must ship the bend penalty + the \
         null-space shrinkage ridge as two separate REML coordinates"
    );
    assert!(
        matches!(
            result.active_penalties[0].info.source,
            PenaltySource::Primary
        ),
        "{label}: first block must be the primary wiggliness penalty"
    );
    assert!(
        matches!(
            result.active_penalties[1].info.source,
            PenaltySource::DoublePenaltyNullspace
        ),
        "{label}: second block must be the double-penalty null-space ridge"
    );

    let s_c = &result.active_penalties[0].matrix;
    let p_null = &result.active_penalties[1].matrix;
    let p_constrained = result.design.ncols();

    let s_c_block = analyze_penalty_block(s_c)
        .unwrap_or_else(|e| panic!("{label}: S_c analyzes failed: {e:?}"));
    let p_block = analyze_penalty_block(p_null)
        .unwrap_or_else(|e| panic!("{label}: P analyzes failed: {e:?}"));

    assert_eq!(
        s_c_block.nullity, expected_nullity,
        "{label}: nullity(S_c) must be {expected_nullity}"
    );
    // The ridge penalizes one direction per constrained null direction of S_c —
    // this is the adapt-to-actual-null property: rank(P) tracks nullity(S_c), 1
    // when centered, 2 for an uncentered order-2 smooth.
    assert_eq!(
        p_block.rank, expected_nullity,
        "{label}: rank(P) must equal nullity(S_c) = {expected_nullity}"
    );
    assert_eq!(
        result.active_penalties[1].info.effective_rank, expected_nullity,
        "{label}: reported ridge effective_rank must equal nullity(S_c)"
    );

    match ridge_range {
        RidgeRange::MeanAndSlope { order } => {
            assert_ridge_charges_mean_and_slope(result, order, label)
        }
        RidgeRange::MeanSlope => assert_ridge_range_is_mean_slope(result, label),
    }

    // The two blocks together leave NO unpenalized direction: rank(S_c)+rank(P)
    // = p_constrained, the clean partition that lets REML shrink (#1266).
    let summed = s_c + p_null;
    let joint_rank = analyze_penalty_block(&summed)
        .unwrap_or_else(|e| panic!("{label}: summed penalty analyzes failed: {e:?}"))
        .rank;
    assert_eq!(
        joint_rank, p_constrained,
        "{label}: assembled S_bend + P must have full structural rank"
    );
    assert_eq!(
        s_c_block.rank + p_block.rank,
        p_constrained,
        "{label}: rank(S_c) + rank(P) must equal p_constrained"
    );
}

fn double_penalty_spec(
    num_internal_knots: usize,
    penalty_order: usize,
    identifiability: BSplineIdentifiability,
    boundary_conditions: BSplineBoundaryConditions,
) -> BSplineBasisSpec {
    BSplineBasisSpec {
        degree: 3,
        penalty_order,
        knotspec: BSplineKnotSpec::Generate {
            data_range: (0.0, 1.0),
            num_internal_knots,
        },
        double_penalty: true,
        identifiability,
        boundary: OneDimensionalBoundary::Open,
        boundary_conditions,
    }
}

/// #1476/#1477: the constrained-chart ridge contract must hold across MANY
/// basis sizes (k), not just the single k=10 case. For a sum-to-zero-centered
/// order-2 P-spline the constant direction is removed by centering but the
/// residual linear trend survives, so the constrained wiggliness penalty keeps a
/// single null direction at every k — `nullity(S_c)=1` and a rank-1 ridge along
/// the mean slope (#1561). Order-1 is exercised uncentered
/// below, where its constant null direction is unambiguously kept; under
/// sum-to-zero centering an order-1 null space can vanish entirely (a different,
/// correct, single-penalty outcome covered by the non-free / cyclic tests).
#[test]
fn double_penalty_projector_contract_across_k() {
    // k = degree + 1 + num_internal_knots. degree=3 ⇒ k = 4 + n_knots.
    // n_knots {4,6,16} ⇒ k {8,10,20}.
    for &num_internal_knots in &[4usize, 6, 16] {
        let k = 4 + num_internal_knots;
        let x = Array::linspace(0.0, 1.0, 64);
        let spec = double_penalty_spec(
            num_internal_knots,
            2,
            BSplineIdentifiability::default(),
            BSplineBoundaryConditions::default(),
        );
        let result = build_bspline_basis_1d(x.view(), &spec)
            .unwrap_or_else(|e| panic!("k={k} build failed: {e:?}"));
        let label = format!("centered k={k} order=2");
        // After sum-to-zero centering the order-2 P-spline keeps nullity(S_c)=1
        // (constant removed, residual linear trend survives) at every k.
        assert_double_penalty_projector_contract(&result, 1, RidgeRange::MeanSlope, &label);
    }
}

/// #1476/#1477/#874: in the CENTERED cyclic chart — the one every `cyclic(...)`
/// / `bs="cyclic"` term the formula DSL builds actually ships — the harmonic cyclic
/// roughness leaves the constant and the fundamental harmonic unpenalized. The
/// centering removes the constant and the fundamental survives, so with
/// `double_penalty: true` the rebuild ships the primary roughness plus a rank-2
/// null-function ridge with an identified smoothing parameter. Assert that
/// topology and that the design still closes the seam (period boundary
/// continuity).
///
/// The fixture pins `WeightedSumToZero` deliberately. The uncentered chart's
/// behaviour is pinned by its own test below (#2783).
#[test]
fn double_penalty_on_centered_cyclic_basis_ships_the_fundamental_harmonic_ridge() {
    let x = Array1::from_vec(vec![0.0, 0.25, 0.5, 0.75, 1.0]);
    let spec = BSplineBasisSpec {
        degree: 3,
        penalty_order: 2,
        knotspec: BSplineKnotSpec::Generate {
            data_range: (0.0, 1.0),
            num_internal_knots: 8,
        },
        double_penalty: true,
        identifiability: BSplineIdentifiability::WeightedSumToZero { weights: None },
        boundary: OneDimensionalBoundary::Cyclic {
            start: 0.0,
            end: 1.0,
        },
        boundary_conditions: BSplineBoundaryConditions::default(),
    };
    let result = build_bspline_basis_1d(x.view(), &spec)
        .unwrap_or_else(|e| panic!("cyclic double-penalty build failed: {e:?}"));
    assert_eq!(
        result.active_penalties.len(),
        2,
        "a centered cyclic basis ships its roughness and the fundamental-harmonic ridge"
    );
    assert!(
        result
            .active_penalties
            .iter()
            .any(|active| matches!(active.info.source, PenaltySource::Primary)),
        "centered cyclic basis must still ship its roughness penalty"
    );
    let ridge = result
        .active_penalties
        .iter()
        .find(|active| matches!(active.info.source, PenaltySource::DoublePenaltyNullspace))
        .expect("centered cyclic basis must ship a DoublePenaltyNullspace ridge");
    // The centering removes one direction of the {1, sin, cos} null space; the
    // surviving centered fundamental harmonic is two-dimensional.
    assert_eq!(
        ridge.info.effective_rank, 2,
        "the centered cyclic ridge shrinks exactly the fundamental harmonic"
    );
    // Seam closes: first and last evaluation rows agree column-wise.
    let dense = result.design.to_dense();
    for j in 0..dense.ncols() {
        assert!(
            (dense[[0, j]] - dense[[dense.nrows() - 1, j]]).abs() < 1e-12,
            "cyclic seam must close in column {j}"
        );
    }
}

/// #2783: the UNCENTERED cyclic chart is the other half of the same rule. With
/// `identifiability: None` no constraint removes any direction of the harmonic
/// roughness's null space `{1, sin θ, cos θ}`, so under `double_penalty` the
/// null-function ridge is a genuine, identified second REML coordinate of rank
/// three and must be shipped.
///
/// This is not cosmetic. The constant direction of an uncentered cyclic basis is
/// exactly aliased with the model's global intercept; with no ridge on it the
/// pre-fit rank audit refuses the whole model ("rank 1 < 2 unpenalized
/// columns"), which is how `cyclic(x, identifiability='none')` was unfittable.
/// Together with the centered test above, the two fixtures pin the actual rule:
/// the ridge is decided by whether the CHART leaves a null direction, not by the
/// basis being cyclic.
#[test]
fn double_penalty_on_uncentered_cyclic_basis_ships_the_null_function_ridge() {
    let x = Array1::from_vec(vec![0.0, 0.125, 0.25, 0.5, 0.75, 1.0]);
    let spec = BSplineBasisSpec {
        degree: 3,
        penalty_order: 2,
        knotspec: BSplineKnotSpec::Generate {
            data_range: (0.0, 1.0),
            num_internal_knots: 8,
        },
        double_penalty: true,
        identifiability: BSplineIdentifiability::None,
        boundary: OneDimensionalBoundary::Cyclic {
            start: 0.0,
            end: 1.0,
        },
        boundary_conditions: BSplineBoundaryConditions::default(),
    };
    let result = build_bspline_basis_1d(x.view(), &spec)
        .unwrap_or_else(|e| panic!("uncentered cyclic double-penalty build failed: {e:?}"));
    assert_eq!(
        result.active_penalties.len(),
        2,
        "an uncentered cyclic basis keeps its constant direction, so the null-function \
         ridge is identified and must ship alongside the wiggliness penalty"
    );
    let ridge = result
        .active_penalties
        .iter()
        .find(|active| matches!(active.info.source, PenaltySource::DoublePenaltyNullspace))
        .expect("uncentered cyclic basis must ship a DoublePenaltyNullspace ridge");
    // The harmonic roughness's null space is {1, sin θ, cos θ}, so the ridge that
    // shrinks it has rank three.
    assert_eq!(
        ridge.info.effective_rank, 3,
        "the cyclic null-function ridge shrinks the constant and the fundamental harmonic"
    );
    // And it really is the constant it shrinks: a constant coefficient vector
    // carries strictly positive ridge energy, while the wiggliness penalty is
    // blind to it.
    let ones = Array1::<f64>::ones(ridge.matrix.nrows());
    let ridge_energy = ones.dot(&ridge.matrix.dot(&ones));
    assert!(
        ridge_energy > 1e-8,
        "ridge must penalize the constant direction, got energy {ridge_energy}"
    );
    let primary = result
        .active_penalties
        .iter()
        .find(|active| matches!(active.info.source, PenaltySource::Primary))
        .expect("uncentered cyclic basis must still ship its wiggliness penalty");
    let primary_energy = ones.dot(&primary.matrix.dot(&ones));
    assert!(
        primary_energy.abs() < 1e-8,
        "the cyclic wiggliness penalty must remain blind to the constant, got {primary_energy}"
    );
}

// Boundary-condition emission moved from the basis builder to the
// smooth-level paired linear-constraint path (see smooth.rs
// `bspline_boundary_conditions_emit_paired_equality_constraints` and
// `bspline_boundary_conditions_follow_frozen_identifiability_transform`).
// The basis builder no longer bakes boundary conditions into the null
// space (#823), so the former basis-level boundary-projection tests were
// removed along with that legacy path.

#[test]
fn test_clamped_bspline_curvature_penalty_null_space_is_exactly_linear() {
    // End-to-end guard on the root cause: the curvature penalty of a clamped
    // uniform B-spline must annihilate exactly the functions linear in x.
    // Build the (unconstrained) marginal basis + penalty the way a tensor
    // margin does, then verify every null-space coefficient vector maps to a
    // function with zero deviation from its best linear-in-x fit.
    let x = Array1::<f64>::linspace(0.0, 1.0, 50);
    let spec = BSplineBasisSpec {
        degree: 3,
        penalty_order: 2,
        knotspec: BSplineKnotSpec::Generate {
            data_range: (0.0, 1.0),
            num_internal_knots: 4,
        },
        double_penalty: false,
        identifiability: BSplineIdentifiability::None,
        boundary: OneDimensionalBoundary::Open,
        boundary_conditions: BSplineBoundaryConditions::default(),
    };
    let built = build_bspline_basis_1d(x.view(), &spec).unwrap();
    let design = built.design.to_dense();
    let s = &built.active_penalties[0].matrix;
    // Null space of S (curvature penalty): eigenvectors with ~zero eigenvalue.
    let (evals, evecs) = FaerEigh::eigh(s, Side::Lower).unwrap();
    let max_ev = evals.iter().cloned().fold(f64::MIN, f64::max);
    let mut worst_rel_dev = 0.0_f64;
    let n = x.len();
    // Least-squares onto span{1, x} via the 2x2 normal equations.
    let sx: f64 = x.sum();
    let sxx: f64 = x.iter().map(|v| v * v).sum();
    let nn = n as f64;
    let det = nn * sxx - sx * sx;
    let mut null_count = 0usize;
    for (idx, &ev) in evals.iter().enumerate() {
        if ev > 1e-9 * max_ev {
            continue;
        }
        null_count += 1;
        let coef = evecs.column(idx).to_owned();
        let f = design.dot(&coef);
        let sf: f64 = f.sum();
        let sxf: f64 = x.iter().zip(f.iter()).map(|(xi, fi)| xi * fi).sum();
        // beta = (A'A)^{-1} A'f for A = [1, x]
        let b0 = (sxx * sf - sx * sxf) / det;
        let b1 = (nn * sxf - sx * sf) / det;
        let mut resid = 0.0_f64;
        let mut amp = 0.0_f64;
        for i in 0..n {
            let fit = b0 + b1 * x[i];
            resid += (f[i] - fit) * (f[i] - fit);
            amp += f[i] * f[i];
        }
        let rel = (resid.sqrt()) / amp.sqrt().max(1e-30);
        worst_rel_dev = worst_rel_dev.max(rel);
    }
    assert_eq!(
        null_count, 2,
        "curvature penalty must have exactly the const+linear null space"
    );
    assert!(
        worst_rel_dev < 1e-8,
        "clamped B-spline curvature penalty null space deviates from linear-in-x \
             by rel {worst_rel_dev:.3e} (must be ~0; integer-difference penalties on a \
             clamped basis contaminate the null space)"
    );
}

#[test]
fn test_bspline_identifiability_weighted_sum_tozero_respects_weights() {
    // Pin the centering identity itself: every column of the constrained
    // basis is orthogonal to the supplied weight vector. Storage type is
    // a separate concern (covered by
    // `..._default_identifiability_densifies_via_orthonormal_centering`).
    let x = Array::linspace(0.0, 1.0, 30);
    let weights = Array1::from_iter((0..x.len()).map(|idx| 1.0 + idx as f64 / 10.0));
    let spec = BSplineBasisSpec {
        degree: 3,
        penalty_order: 2,
        knotspec: BSplineKnotSpec::Generate {
            data_range: (0.0, 1.0),
            num_internal_knots: 4,
        },
        double_penalty: false,
        identifiability: BSplineIdentifiability::WeightedSumToZero {
            weights: Some(weights.clone()),
        },
        boundary: OneDimensionalBoundary::Open,
        boundary_conditions: BSplineBoundaryConditions::default(),
    };

    let built = build_bspline_basis_1d(x.view(), &spec).unwrap();
    let built_design = built.design.to_dense();
    for j in 0..built_design.ncols() {
        let weighted_sum = built_design.column(j).dot(&weights);
        assert!(
            weighted_sum.abs() < 1e-8,
            "weighted sum-to-zero failed for column {j}: {weighted_sum}"
        );
    }
}

/// The circular periodization must reproduce the direct spectral sum
///     K_per(r) = (2/P) Σ_{k≥1} ρ_k^{−2p}(κ²+ρ_k²)^{−s} cos(2πk r/P),  ρ_k = 2πk/P
/// to machine precision, and its center Gram must be genuinely PSD — the
/// property the cut-and-wrap kernel lacked (gam#2372). Checks a spread of length
/// scales spanning the well-conditioned regime and the long-length-scale tail.
#[test]
fn periodic_hybrid_duchon_kernel_matches_spectral_sum_and_is_psd_2372() {
    use gam_linalg::faer_ndarray::FaerEigh;
    let period = 1.0_f64;
    let p_order = 1usize;
    // Brute-force circular spectral sum (converges like k^{-2(p+s)}).
    let brute = |r: f64, kappa: f64, s: usize| -> f64 {
        let mut acc = 0.0_f64;
        for k in 1..=4_000_000usize {
            let rho = 2.0 * std::f64::consts::PI * (k as f64) / period;
            let f = rho.powi(-2 * p_order as i32) * (kappa * kappa + rho * rho).powi(-(s as i32));
            acc += f * (2.0 * std::f64::consts::PI * (k as f64) * r / period).cos();
        }
        (2.0 / period) * acc
    };
    for &ls in &[0.5_f64, 0.25, 0.1, 2.0, 5.0] {
        let kappa = 1.0 / ls;
        for &s in &[1usize, 2, 3] {
            for &r in &[0.03_f64, 0.17, 0.31, 0.5] {
                let closed =
                    periodic_hybrid_duchon_kernel_value(r, kappa, p_order, s, period).unwrap();
                let reference = brute(r, kappa, s);
                let rel = (closed - reference).abs() / reference.abs().max(1e-30);
                assert!(
                    rel < 1e-6,
                    "periodized kernel mismatch ls={ls} s={s} r={r}: closed={closed:.6e} \
                     brute={reference:.6e} rel={rel:.2e}"
                );
            }
        }
    }
    // Center Gram on an odd, irregular circle lattice must be PSD (mod the
    // constant mode): every spectral coefficient is positive, so the Gram is a
    // nonnegative sum of rank-one cos/sin outer products.
    let centers = [0.0_f64, 0.11, 0.27, 0.53, 0.68, 0.9];
    for &ls in &[0.5_f64, 0.2, 3.0] {
        let kappa = 1.0 / ls;
        let s = 2usize;
        let k = centers.len();
        let mut gram = Array2::<f64>::zeros((k, k));
        for i in 0..k {
            for j in 0..k {
                let dx = (centers[i] - centers[j]).rem_euclid(period).abs();
                let r = dx.min(period - dx);
                gram[[i, j]] =
                    periodic_hybrid_duchon_kernel_value(r, kappa, p_order, s, period).unwrap();
            }
        }
        let (evals, _) = FaerEigh::eigh(&gram, faer::Side::Lower).unwrap();
        let max_abs = evals.iter().fold(0.0_f64, |a, &v| a.max(v.abs()));
        let min_ev = evals.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(
            min_ev > -1e-10 * max_abs.max(1.0),
            "periodic hybrid center Gram not PSD at ls={ls}: λ_min={min_ev:.3e} (λ_max={max_abs:.3e})"
        );
    }
}

#[test]
fn test_bspline_basis_sums_to_one() {
    let data = Array::linspace(0.1, 9.9, 100);
    let (basis, _) = create_basis::<Dense>(
        data.view(),
        KnotSource::Generate {
            data_range: (0.0, 10.0),
            num_internal_knots: 10,
        },
        3,
        BasisOptions::value(),
    )
    .unwrap();

    let sums = basis.sum_axis(Axis(1));

    // Every row should sum to 1.0 (with floating point tolerance)
    for &sum in sums.iter() {
        assert!(
            (sum - 1.0).abs() < 1e-9,
            "Basis did not sum to 1, got {}",
            sum
        );
    }
}

/// Validates the basis functions against Example 1 in Starkey's "Cox-deBoor" notes.
///
/// This example is a linear spline (degree=1, order=2) with a uniform knot vector.
/// We test the values of the blending functions at specific points to ensure they
/// match the manually derived formulas in the literature.
///
/// Reference: Denbigh Starkey, "Cox-deBoor Equations for B-Splines", pg. 8.
#[test]
fn test_starkey_notes_example_1() {
    let degree = 1;
    // The book uses knot vector (0, 1, 2, 3, 4, 5).
    // Our setup requires boundary knots. For num_internal_knots = 4, range (0,5),
    // we get internal knots {1,2,3,4}, full vector {0,0, 1,2,3,4, 5,5}.
    let knots = array![0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 5.0];
    let num_basis = knots.len() - degree - 1; // 8 - 1 - 1 = 6 basis functions

    // Test case 1: u = 1.5, which is in the span [1, 2].
    // Expected: Two non-zero basis functions, each with value 0.5
    let basis_at_1_5 = evaluate_splines_at_point(1.5, degree, knots.view());
    assert_eq!(basis_at_1_5.len(), num_basis);
    assert_abs_diff_eq!(basis_at_1_5.sum(), 1.0, epsilon = 1e-9);

    // Validate that exactly 2 basis functions are non-zero with value 0.5 each
    let nonzero_count = basis_at_1_5.iter().filter(|&&x| x > 1e-12).count();
    assert_eq!(
        nonzero_count, 2,
        "Should have exactly 2 non-zero basis functions at x=1.5"
    );

    // Check that the non-zero values are at indices 1 and 2 (as determined empirically)
    // and both have value 0.5 (from linear interpolation)
    assert_abs_diff_eq!(basis_at_1_5[1], 0.5, epsilon = 1e-9);
    assert_abs_diff_eq!(basis_at_1_5[2], 0.5, epsilon = 1e-9);

    // Test case 2: u = 2.5, which is in the span [2, 3].
    // Expected: Two non-zero basis functions, each with value 0.5
    let basis_at_2_5 = evaluate_splines_at_point(2.5, degree, knots.view());
    assert_eq!(basis_at_2_5.len(), num_basis);
    assert_abs_diff_eq!(basis_at_2_5.sum(), 1.0, epsilon = 1e-9);

    // Validate that exactly 2 basis functions are non-zero with value 0.5 each
    let nonzero_count_2_5 = basis_at_2_5.iter().filter(|&&x| x > 1e-12).count();
    assert_eq!(
        nonzero_count_2_5, 2,
        "Should have exactly 2 non-zero basis functions at x=2.5"
    );

    // Check that the non-zero values are at indices 2 and 3 (as determined empirically)
    // and both have value 0.5 (from linear interpolation)
    assert_abs_diff_eq!(basis_at_2_5[2], 0.5, epsilon = 1e-9);
    assert_abs_diff_eq!(basis_at_2_5[3], 0.5, epsilon = 1e-9);
}

#[test]
fn hybrid_duchon_fractional_power_is_refused_in_every_dimension_3541() {
    // #3541: the hybrid Duchon–Matérn kernel is the partial-fraction split of
    // 1/(ρ^{2p}(κ²+ρ²)^s), which exists only for integer s. A fractional
    // hybrid power used to be read as s = 0 and built silently (d = 1, d = 2),
    // or rejected only by accident when the truncated order failed
    // 2(p+s) > d (the gh#750 d = 4 case). Every dimension must refuse it for
    // the real reason.
    for &(dim, power) in &[(1usize, 0.5f64), (2, 1.5), (2, 0.5), (4, 1.5)] {
        let n = 12usize;
        let mut data = Array2::<f64>::zeros((n, dim));
        for i in 0..n {
            for a in 0..dim {
                data[[i, a]] = ((i * (a + 3) + a) % n) as f64 / n as f64 + 0.01 * i as f64;
            }
        }
        let spec = DuchonBasisSpec {
            radial_reparam: None,
            center_strategy: CenterStrategy::FarthestPoint { num_centers: 8 },
            length_scale: Some(MaternLengthScale::fixed(1.0)),
            power,
            nullspace_order: DuchonNullspaceOrder::Linear,
            identifiability: SpatialIdentifiability::None,
            aniso_log_scales: None,
            operator_penalties: DuchonOperatorPenaltySpec::default(),
            periodic: None,
            boundary: OneDimensionalBoundary::Open,
        };
        let err = build_duchon_basis(data.view(), &spec).expect_err(&format!(
            "d={dim}: hybrid Duchon with fractional power={power} must be refused"
        ));
        let msg = err.to_string();
        assert!(
            msg.contains("requires a non-negative integer spectral power s"),
            "d={dim}, power={power}: unexpected error: {msg}"
        );
        // The same power without a length scale is the scale-free kernel,
        // which takes a fractional power literally wherever it exists (2s < d).
        if 2.0 * power < dim as f64 {
            let pure = DuchonBasisSpec {
                length_scale: None,
                ..spec.clone()
            };
            build_duchon_basis(data.view(), &pure).unwrap_or_else(|e| {
                panic!("d={dim}: scale-free Duchon with power={power} must build: {e}")
            });
        }
    }
}

#[test]
/// A derivative the kernel does not have at a centre has no collocation, and the builder
/// says so. It must not answer in a null space of another order: that penalty would belong
/// to a different basis than the design.
fn duchon_collocation_refuses_a_derivative_the_kernel_does_not_have() {
    let grid = Array2::from_shape_fn((27, 3), |(i, axis)| (i / 3usize.pow(axis as u32) % 3) as f64);
    for (dim, order, power, missing) in [
        (3usize, DuchonNullspaceOrder::Zero, 1.0, "D1 collocation"),
        (2, DuchonNullspaceOrder::Linear, 0.0, "D2 collocation"),
    ] {
        let centers = grid.slice(s![..3usize.pow(dim as u32), ..dim]);
        let refusal = build_duchon_collocation_operator_matriceswithworkspace(
            centers,
            centers,
            None,
            None,
            power,
            order,
            None,
            None,
            2,
            None,
            &mut BasisWorkspace::default(),
        )
        .err()
        .expect("the kernel has no such derivative");
        assert!(refusal.to_string().contains(missing), "d={dim}: {refusal}");
    }
}

/// #1090: a FrozenTransform Matérn build replays a fit whose centers and
/// identifiability transform were already rank-reduced and frozen mutually
/// consistently at train time. The prediction/replay data cloud differs (and
/// can be degenerate), so re-running the #755 RRQR center reduction here would
/// prune the pinned centers to a *different* count, leaving a stale N-row
/// transform over a reduced-column basis and a hard "centers vs transform
/// rows" dimension mismatch. The frozen path must keep the pinned centers
/// verbatim and build cleanly on the degenerate cloud.
#[test]
fn matern_frozen_transform_skips_rank_reduction_on_degenerate_cloud() {
    // Four well-separated centers; the transform is built over all four.
    let centers = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    let z =
        matern_identifiability_transform(centers.view(), &MaternIdentifiability::CenterSumToZero)
            .expect("transform builds")
            .expect("center sum-to-zero yields a transform");
    let transform_rows = z.nrows();
    assert_eq!(
        transform_rows,
        centers.nrows(),
        "center sum-to-zero transform spans every center"
    );
    let spec = MaternBasisSpec {
        periodic: None,
        center_strategy: CenterStrategy::UserProvided(centers.clone()),
        length_scale: MaternLengthScale::fixed(1.1),
        nu: MaternNu::ThreeHalves,
        include_intercept: false,
        identifiability: MaternIdentifiability::FrozenTransform {
            transform: z.clone(),
        },
        aniso_log_scales: None,
    };
    // Degenerate replay cloud: many rows packed into a near-singleton point
    // at a length_scale that, under the cold RRQR reduction, would collapse
    // the kernel design to a rank far below the four frozen centers. Without
    // the #1090 fix the rebuild would re-reduce the pinned centers and then
    // hit the frozen-transform row mismatch.
    let n = 80usize;
    let mut data = Array2::<f64>::zeros((n, 2));
    for i in 0..n {
        let t = i as f64 / (n as f64 - 1.0);
        data[[i, 0]] = 0.5 + 1e-6 * t;
        data[[i, 1]] = 0.5 + 1e-6 * t;
    }
    let out = build_matern_basis(data.view(), &spec).expect("frozen Matérn must replay on a degenerate cloud without re-reducing centers");
    // The realized design width matches the frozen transform's column space,
    // not some re-reduced count.
    assert_eq!(
        out.design.ncols(),
        z.ncols(),
        "frozen replay design width must equal the frozen transform's column space"
    );
    match &out.metadata {
        BasisMetadata::Matern { centers: meta, .. } => assert_eq!(
            meta.nrows(),
            centers.nrows(),
            "frozen replay must keep all {} pinned centers, not re-reduce them",
            centers.nrows()
        ),
        other => panic!("expected Matérn metadata, got {other:?}"),
    }
}

/// #1090 companion: a *cold* (non-frozen) Matérn whose data-supported rank is
/// 0 (every center numerically collinear at the chosen length_scale) must fail
/// loudly with an actionable error rather than emit a silent 0-center basis.
#[test]
fn matern_cold_zero_rank_cloud_fails_loudly() {
    // Realized kernel rank 0: place the data cloud astronomically far from
    // both centers at a tiny length_scale, so every Matérn kernel evaluation
    // `(…)·exp(-√(2ν)·r/ℓ)` underflows to exactly 0.0. The whole n×2 kernel
    // design block is then numerically zero (rank 0) — a degenerate term that
    // must hard-error instead of emitting a silent 0-center basis (#1090).
    let centers = array![[0.0, 0.0], [1.0, 0.0]];
    let n = 40usize;
    let mut data = Array2::<f64>::zeros((n, 2));
    for i in 0..n {
        // ~1e6 away on a 1e-3 length scale → exp argument ~1e9 → underflow 0.
        data[[i, 0]] = 1.0e6 + i as f64;
        data[[i, 1]] = 1.0e6 - i as f64;
    }
    let spec = MaternBasisSpec {
        periodic: None,
        center_strategy: CenterStrategy::UserProvided(centers),
        length_scale: MaternLengthScale::fixed(1.0e-3),
        nu: MaternNu::FiveHalves,
        include_intercept: false,
        identifiability: MaternIdentifiability::None,
        aniso_log_scales: None,
    };
    let err = build_matern_basis(data.view(), &spec)
        .expect_err("rank-0 Matérn cloud must fail loudly, not emit a degenerate basis");
    let msg = err.to_string();
    assert!(
        msg.contains("numerical rank 0"),
        "expected a rank-0 degeneracy error, got: {msg}"
    );
}

/// Compare analytic D0_psi/D1_psi/D2_psi (from
/// `build_duchon_operator_penalty_psi_derivatives` internals) against
/// FD of the cost-side collocation operators. Isolates whether the
/// bug lives in the operator-derivative formulas
/// (duchon_radial_core_value_jet + jets) vs the gram chain rule.
#[test]
fn test_duchon_operator_psi_derivatives_fd_dim1() {
    use ndarray::array;
    let centers = array![[0.0_f64], [0.2], [0.45], [0.7]];
    let nullspace_order = DuchonNullspaceOrder::Linear;
    let power = 1.0;
    let length_scale = 1.0_f64;
    let mut workspace = BasisWorkspace::default();
    let eps: f64 = 1e-5;
    let ls_plus = 1.0 / eps.exp();
    let ls_minus = 1.0 / (-eps).exp();
    let ops_plus = build_duchon_collocation_operator_matriceswithworkspace(
        centers.view(),
        centers.view(),
        None,
        Some(ls_plus),
        power,
        nullspace_order,
        None,
        None,
        2,
        None,
        &mut workspace,
    )
    .expect("plus ops");
    let ops_minus = build_duchon_collocation_operator_matriceswithworkspace(
        centers.view(),
        centers.view(),
        None,
        Some(ls_minus),
        power,
        nullspace_order,
        None,
        None,
        2,
        None,
        &mut workspace,
    )
    .expect("minus ops");
    let fd_d0 = (&ops_plus.d0 - &ops_minus.d0) / (2.0 * eps);
    let fd_d1 = (&ops_plus.d1 - &ops_minus.d1) / (2.0 * eps);
    let fd_d2 = (&ops_plus.d2 - &ops_minus.d2) / (2.0 * eps);
    eprintln!(
        "[op_psi_fd_d1] D0_plus[0..,0..] sample = {:?}",
        ops_plus.d0.row(0).to_vec()
    );
    eprintln!(
        "[op_psi_fd_d1] D0_minus[0..,0..] sample = {:?}",
        ops_minus.d0.row(0).to_vec()
    );
    eprintln!(
        "[op_psi_fd_d1] fd_D0 shape=({} x {}) norm={:.4e}",
        fd_d0.nrows(),
        fd_d0.ncols(),
        fd_d0.iter().map(|v| v * v).sum::<f64>().sqrt()
    );
    eprintln!(
        "[op_psi_fd_d1] fd_D1 norm={:.4e}",
        fd_d1.iter().map(|v| v * v).sum::<f64>().sqrt()
    );
    eprintln!(
        "[op_psi_fd_d1] fd_D2 norm={:.4e}",
        fd_d2.iter().map(|v| v * v).sum::<f64>().sqrt()
    );
    // Print a few values of fd_D0 vs analytic.
    // Analytic d0_psi (kernel cols only): the same internals as
    // build_duchon_operator_penalty_psi_derivatives reach out for.
    let p_order = 2usize;
    let s_order = duchon_power_to_usize(power);
    let d = 1usize;
    let coeffs = duchon_partial_fraction_coeffs(p_order, s_order, 1.0 / length_scale);
    let z_kernel =
        kernel_constraint_nullspace(centers.view(), nullspace_order, &mut workspace.cache)
            .expect("z kernel");
    let p = centers.nrows();
    let kernel_cols = z_kernel.ncols();
    let value_and_psi = |r: f64| {
        let core =
            duchon_radial_core_value_jet(r, length_scale, p_order, s_order, d, &coeffs).unwrap();
        let (phi_psi, _) = duchon_direction_derivatives(
            DuchonPsiDirection::Global,
            core.value,
            core.first,
            core.second,
            core.exponent,
            r,
            d,
            &[],
        );
        (core.value, phi_psi)
    };
    // The forward operators ship `α·Φ·Z`, with `α = 1/|φ(r*)|` at the chart's
    // frozen farthest center pair (`duchon_kernel_chart`, gam#2735), here (0, 3).
    // So `∂(α·Φ·Z)/∂ψ = α·(Φ_ψ + (ln α)_ψ·Φ)·Z` with `(ln α)_ψ = −φ_ψ(r*)/φ(r*)`.
    let amplification = duchon_kernel_amplification(
        centers.view(),
        Some(length_scale),
        p_order,
        s_order,
        d,
        None,
        Some(&coeffs),
        None,
    );
    let (reference_value, reference_psi) =
        value_and_psi((centers[[0, 0]] - centers[[p - 1, 0]]).abs());
    let log_amplification_psi = -reference_psi / reference_value;
    let mut d0_psi_analytic = ndarray::Array2::<f64>::zeros((p, kernel_cols));
    for k in 0..p {
        for j in 0..p {
            let (phi, phi_psi) = value_and_psi((centers[[k, 0]] - centers[[j, 0]]).abs());
            let charted = amplification * (phi_psi + log_amplification_psi * phi);
            for col in 0..kernel_cols {
                d0_psi_analytic[[k, col]] += charted * z_kernel[[j, col]];
            }
        }
    }
    // FD of D0 is the cost-side D0 (which after `fast_ab(d0_raw, z)` gives
    // the same kernel-col matrix as analytic_kernel). Account for the
    // polynomial padding: cost-side D0 has total_cols = kernel + poly.
    // Take only the first kernel_cols columns.
    let fd_d0_kernel = fd_d0.slice(ndarray::s![.., 0..kernel_cols]).to_owned();
    let err = (&d0_psi_analytic - &fd_d0_kernel)
        .iter()
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt();
    let a_norm = d0_psi_analytic.iter().map(|v| v * v).sum::<f64>().sqrt();
    let fd_norm = fd_d0_kernel.iter().map(|v| v * v).sum::<f64>().sqrt();
    eprintln!(
        "[op_psi_fd_d1] analytic D0_psi vs FD D0_psi: analytic_norm={:.4e} fd_norm={:.4e} err={:.4e}",
        a_norm, fd_norm, err
    );
    // Gate the residual this test has always printed and never checked.
    //
    // Step: central difference in psi = log(kappa) at eps = 1e-5, taken as
    // kappa*e^{+eps} vs kappa*e^{-eps}, so the stencil is exactly symmetric
    // in psi. Error floor of that stencil:
    //   truncation = (eps^2/6)*|d3 D0/dpsi3| = 1.7e-11 * O(1)
    //   roundoff   = f64_eps*|D0|/eps = 2.2e-16/1e-5 = 2.2e-11 per entry,
    //                over a 4x2 kernel block that is 2.8x that in Frobenius,
    //                ~6e-11
    // so the honest floor is ~1e-10 absolute. The bound below is 1e-6, four
    // orders above it.
    //
    // Scaling: RELATIVE to max(1, ||analytic||, ||fd||). The kernel columns of
    // D0 are alpha*Phi(r;kappa)*Z with entries of order 1, so max(1.0) neither
    // inflates nor deflates the gate here; it is present so a legitimately
    // near-zero derivative cannot divide the roundoff by itself and read as
    // rel = 1 (the failure mode documented at the frozen sibling below).
    //
    // The comparison is exact in the limit, with no chart motion to absorb:
    // D0 = [Phi(r;kappa)*Z | P(collocation)], Z comes from
    // `kernel_constraint_nullspace(centers, ...)` and the polynomial block from
    // the collocation coordinates -- both kappa-independent -- and the test
    // slices only the first `kernel_cols` columns.
    let tol = 1e-6_f64;
    let scale = a_norm.max(fd_norm).max(1.0);
    assert!(
        err.is_finite() && a_norm.is_finite() && fd_norm.is_finite(),
        "[op_psi_fd_d1] non-finite norms: err={err} analytic={a_norm} fd={fd_norm}"
    );
    assert!(
        err <= tol * scale,
        "[op_psi_fd_d1] analytic dD0/dpsi disagrees with its central difference: \
         err={err:.6e} analytic_norm={a_norm:.6e} fd_norm={fd_norm:.6e} \
         rel={:.6e} tol={tol:.1e}",
        err / scale,
    );
}
