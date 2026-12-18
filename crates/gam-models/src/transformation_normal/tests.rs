#![cfg(test)]
//! The transformation model's likelihood against exact derivatives, and its penalties against the
//! roughness of the transformation that they stand for.

use super::*;
use crate::test_support::{assert_derivatives, design_derivative, entries, moved};
use ndarray::array;

fn test_design_hyper_layout(
    derivative_blocks: &[Vec<CustomFamilyBlockPsiDerivative>],
) -> CustomFamilyHyperLayout {
    let axis_count = derivative_blocks.iter().map(Vec::len).sum::<usize>();
    CustomFamilyHyperLayout::new(
        derivative_blocks.to_vec(),
        Vec::new(),
        Array1::zeros(axis_count),
    )
    .expect("test CTN hyper layout")
}

fn toy_covariate_design_and_derivs(
    psi: &Array1<f64>,
) -> (Array2<f64>, Vec<CustomFamilyBlockPsiDerivative>) {
    let x0 = array![[1.00, 0.40], [1.10, 0.35], [1.20, 0.45], [0.95, 0.50],];
    let x_a = array![[0.10, -0.02], [0.08, 0.01], [0.12, -0.01], [0.09, 0.03],];
    let x_b = array![[-0.04, 0.06], [-0.02, 0.05], [-0.03, 0.04], [-0.01, 0.07],];
    let x_aa = array![[0.02, 0.00], [0.01, 0.01], [0.02, -0.01], [0.01, 0.02],];
    let x_ab = array![[0.01, -0.01], [0.00, 0.02], [0.01, 0.01], [0.00, -0.01],];
    let x_bb = array![[-0.01, 0.02], [-0.02, 0.01], [-0.01, 0.00], [-0.02, 0.02],];
    let design = &x0
        + &(x_a.clone() * psi[0])
        + &(x_b.clone() * psi[1])
        + &(x_aa.clone() * (0.5 * psi[0] * psi[0]))
        + &(x_ab.clone() * (psi[0] * psi[1]))
        + &(x_bb.clone() * (0.5 * psi[1] * psi[1]));
    let d_a = &x_a + &(x_aa.clone() * psi[0]) + &(x_ab.clone() * psi[1]);
    let d_b = &x_b + &(x_ab.clone() * psi[0]) + &(x_bb.clone() * psi[1]);
    let deriv_a = design_derivative(0, d_a, vec![x_aa.clone(), x_ab.clone()]);
    let deriv_b = design_derivative(1, d_b, vec![x_ab, x_bb]);
    (design, vec![deriv_a, deriv_b])
}

/// Minimal SCOP-CTN config used by every toy fixture in this test module:
/// degree-1 I-splines on 2 internal knots produce the smallest valid
/// SCOP-CTN configuration (p_resp = 4 monotone basis columns).
fn toy_scop_ctn_config() -> TransformationNormalConfig {
    TransformationNormalConfig {
        double_penalty: false,
        response_degree: 1,
        response_num_internal_knots: 2,
        ..TransformationNormalConfig::default()
    }
}

/// The toy response basis without its roughness penalties, so that a family over
/// it carries only the penalties the test gives it.
fn toy_response_basis(response: &Array1<f64>) -> ResponseBasis {
    let mut basis = build_response_basis(response, &toy_scop_ctn_config())
        .expect("toy response basis builds");
    basis.penalties.clear();
    basis
}

fn family_on(
    basis: ResponseBasis,
    weights: &Array1<f64>,
    offset: &Array1<f64>,
    covariate: &Array2<f64>,
    covariate_penalties: Vec<PenaltyMatrix>,
    config: &TransformationNormalConfig,
) -> TransformationNormalFamily {
    TransformationNormalFamily::new(
        Arc::new(basis),
        weights,
        offset,
        &DesignMatrix::Dense(DenseDesignMatrix::from(covariate.clone())),
        covariate_penalties,
        config,
    )
    .expect("CTN family")
}

/// An intercept-only family with unit weights over the default response basis.
fn intercept_only_family(response: &Array1<f64>) -> TransformationNormalFamily {
    let n = response.len();
    let config = TransformationNormalConfig::default();
    let basis = build_response_basis(response, &config).expect("response basis builds");
    family_on(
        basis,
        &Array1::ones(n),
        &Array1::zeros(n),
        &Array2::ones((n, 1)),
        vec![],
        &config,
    )
}

/// A vector of `p_total` pseudo-random entries within ±0.4, another one for each seed.
fn toy_probe_vector(p_total: usize, seed: u64) -> Array1<f64> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    Array1::from_iter((0..p_total).map(|_| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (state >> 11) as f64 / (1u64 << 53) as f64;
        (bits - 0.5) * 0.8
    }))
}

fn toy_family_and_derivatives_with_penalty_mode(
    psi: &Array1<f64>,
    include_response_penalties: bool,
) -> (
    TransformationNormalFamily,
    Vec<Vec<CustomFamilyBlockPsiDerivative>>,
    ParameterBlockState,
    ParameterBlockSpec,
) {
    let response = array![-1.0, -0.2, 0.6, 1.3];
    let config = toy_scop_ctn_config();
    let mut basis = build_response_basis(&response, &config).expect("toy response basis builds");
    if !include_response_penalties {
        basis.penalties.clear();
    }
    let (cov_design, cov_derivs) = toy_covariate_design_and_derivs(psi);
    let (p_resp, p_cov) = (basis.p_resp(), cov_design.ncols());
    let p_total = p_resp * p_cov;
    let family = family_on(
        basis,
        &array![0.7, 1.3, 0.4, 2.0],
        &array![0.70, -0.20, 0.40, -0.50],
        &cov_design,
        vec![],
        &config,
    );
    let derivative_blocks =
        vec![build_tensor_psi_derivatives(&family, &cov_derivs).expect("tensor psi derivs")];
    // Positive alpha across the response axis with mild covariate variation so
    // h' = (M ⊗_row B_cov)·β stays strictly positive on every row (M-splines
    // are non-negative; the toy covariate design is positive-valued).
    let mut beta_vec = Vec::with_capacity(p_total);
    for k in 0..p_resp {
        let base = 0.6 + 0.05 * k as f64;
        for j in 0..p_cov {
            if j == 0 {
                beta_vec.push(base);
            } else {
                beta_vec.push(0.05 + 0.02 * k as f64 * (j as f64));
            }
        }
    }
    let beta = Array1::from(beta_vec);
    assert_eq!(beta.len(), p_total);
    let h_prime = family
        .row_rates(&family.covariate_rows, &beta)
        .expect("toy row rates")
        .h_prime;
    assert!(
        h_prime.iter().all(|v| *v > 0.25),
        "toy beta must keep h' positive, got {h_prime:?}"
    );
    let state = ParameterBlockState {
        beta,
        eta: Array1::zeros(h_prime.len()),
    };
    let rho0 = family
        .penalty_scale_log_lambdas()
        .expect("toy smoothing seed");
    let spec = family.block_spec(&rho0).expect("toy coefficient block");
    (family, derivative_blocks, state, spec)
}

fn toy_family_and_derivatives(
    psi: &Array1<f64>,
) -> (
    TransformationNormalFamily,
    Vec<Vec<CustomFamilyBlockPsiDerivative>>,
    ParameterBlockState,
    ParameterBlockSpec,
) {
    toy_family_and_derivatives_with_penalty_mode(psi, false)
}

/// The row derivatives a leave-one-out replay uses are the family's own: summed
/// over the rows they are its gradient and Hessian.
#[test]
fn row_nll_derivatives_sum_to_the_family_gradient_and_hessian() {
    let (family, _, state, _) = toy_family_and_derivatives(&array![0.15, -0.10]);
    let row = family.row_quantities(&state.beta).expect("row quantities");
    let alpha = family
        .fields(&family.covariate_rows, &state.beta)
        .expect("row coordinates");
    let (p_cov, p_total) = (family.p_cov(), family.p_total());
    let mut gradient = Array1::<f64>::zeros(p_total);
    let mut hessian = Array2::<f64>::zeros((p_total, p_total));
    for i in 0..family.n_obs() {
        let (score, curvature) = ctn_row_nll_derivatives(
            alpha.row(i),
            family.basis.value.row(i),
            family.basis.slope.row(i),
            family.offset[i],
            family.response_chart().floor(family.basis.response[i]),
            family.weights[i],
        )
        .expect("row derivatives");
        let psi = family.covariate_rows.row(i);
        for a in 0..p_total {
            gradient[a] -= score[a / p_cov] * psi[a % p_cov];
            for b in 0..p_total {
                hessian[[a, b]] +=
                    curvature[[a / p_cov, b / p_cov]] * psi[a % p_cov] * psi[b % p_cov];
            }
        }
    }
    let close = |ours: &f64, theirs: &f64| (ours - theirs).abs() <= 1e-12 * (1.0 + theirs.abs());
    assert!(
        gradient
            .iter()
            .zip(&family.log_likelihood_gradient(&row))
            .all(|(ours, theirs)| close(ours, theirs))
    );
    assert!(
        hessian
            .iter()
            .zip(&family.hessian(&row))
            .all(|(ours, theirs)| close(ours, theirs))
    );
}

#[test]
fn ctn_row_quantities_reject_nonrepresentable_exact_derivatives() {
    let one = array![1.0];
    let refusal = RowQuantities::new(&one, array![0.0], array![1.0e-100], &one)
        .err()
        .expect("w/h'^4 overflows f64 and must not be clamped");
    assert!(
        refusal.contains("row 0") && refusal.contains("outside the finite range"),
        "unexpected error: {refusal}"
    );
}

/// A sample as skewed as an exponential law, so the number of rows alone limits the knots.
fn skewed_response(n: usize) -> Array1<f64> {
    Array1::from_iter((0..n).map(|i| {
        let u = (i as f64 + 0.5) / n as f64;
        -(1.0 - u).ln()
    }))
}

/// Every penalty is made of the transformation `h` itself, summed over the rows by their weights:
/// a covariate's from `x ↦ h(yᵢ, x)`, and those of the response from the second derivative of
/// `y ↦ h(y, xᵢ)` and from what its first strays from its mean. So units, knots and the choice of
/// a basis change none of them.
#[test]
fn a_penalty_is_the_roughness_of_the_transformation_2306() {
    let rows = 64;
    let config = TransformationNormalConfig::default();
    let basis = build_response_basis(&skewed_response(rows), &config).expect("response basis");
    let weights = Array1::from_shape_fn(rows, |i| 0.5 + (i % 3) as f64);
    let covariate =
        Array2::from_shape_fn((rows, 2), |(i, j)| [1.0, (0.7 * i as f64).sin()][j]);
    let roughness = array![[2.0, -1.0], [-1.0, 1.5]];
    let family = family_on(
        basis,
        &weights,
        &Array1::zeros(rows),
        &covariate,
        vec![PenaltyMatrix::Dense(roughness.clone())],
        &config,
    );
    let beta = toy_probe_vector(family.p_total(), 2306);
    let coefficients = beta.view().into_shape_with_order((family.p_resp(), 2)).expect("a matrix");

    let along_x = family.basis.value.dot(&coefficients);
    let of_the_covariate: f64 = (0..rows)
        .map(|i| weights[i] * along_x.row(i).dot(&roughness.dot(&along_x.row(i))))
        .sum();

    // Four Gauss points are exact for the squares of cubics between two knots.
    let knots = family.basis.chart.knots();
    let points = [
        (-0.861_136_311_594_052_6, 0.347_854_845_137_453_8),
        (-0.339_981_043_584_856_3, 0.652_145_154_862_546_1),
        (0.339_981_043_584_856_3, 0.652_145_154_862_546_1),
        (0.861_136_311_594_052_6, 0.347_854_845_137_453_8),
    ];
    let (mut at, mut lengths) = (Vec::new(), Vec::new());
    for (&from, &to) in knots.iter().zip(knots.iter().skip(1)).filter(|(from, to)| to > from) {
        let half = 0.5 * (to - from);
        for (point, weight) in points {
            at.push(from + half * (1.0 + point));
            lengths.push(half * weight);
        }
    }
    let (at, lengths) = (Array1::from(at), Array1::from(lengths));
    let of_the_response = |order: usize| -> f64 {
        let derivative = gam_terms::basis::create_ispline_derivative_dense(
            at.view(),
            knots,
            config.response_degree,
            order,
        )
        .expect("a derivative of the basis");
        let along_y = derivative.dot(&coefficients.slice(s![1.., ..])).dot(&covariate.t());
        (0..rows)
            .map(|i| {
                let along_y = along_y.column(i);
                let free = if order == 1 { lengths.dot(&along_y) / lengths.sum() } else { 0.0 };
                weights[i] * lengths.dot(&along_y.mapv(|value| (value - free).powi(2)))
            })
            .sum()
    };
    let wanted = [of_the_covariate, of_the_response(2), of_the_response(1)];
    for (index, want) in wanted.into_iter().enumerate() {
        let got = beta.dot(&family.tensor_penalties[index].to_dense().dot(&beta));
        assert!((got - want).abs() <= 1e-10 * want, "penalty {index}: {got} for {want}");
    }
}

/// A transformation of constant slope costs nothing, however strong the smoothing. Penalties of
/// the slope itself once made the constant transformation the best one, which sends every response
/// to one score.
#[test]
fn an_affine_transformation_is_free_of_every_penalty_2600() {
    let family = intercept_only_family(&skewed_response(64));
    let chart = family.response_chart();
    let affine =
        affine_shape_direction(chart.knots().view(), chart.degree(), family.p_resp() - 1)
            .expect("an affine direction");
    let mut beta = Array1::<f64>::zeros(family.p_resp());
    beta.slice_mut(s![1..]).assign(&affine);
    let slope = family.basis.slope.dot(&beta);
    assert!(slope.iter().all(|slope| (slope - 1.0).abs() < 1e-10), "{slope}");
    // Two orders of roughness, and the ridge of the double penalty.
    assert_eq!(family.tensor_penalties.len(), 3);
    for (index, penalty) in family.tensor_penalties.iter().enumerate() {
        let penalty = penalty.to_dense();
        let cost = |beta: &Array1<f64>| beta.dot(&penalty.dot(beta));
        let largest = penalty.iter().fold(0.0_f64, |most, entry| most.max(entry.abs()));
        let free = cost(&beta);
        assert!(free.abs() <= 1e-12 * largest * beta.dot(&beta), "penalty {index}: {free:e}");
        assert!(cost(&toy_probe_vector(beta.len(), 211)) > 0.0, "penalty {index} is zero");
    }
}

/// The penalties of the response hold the covariates' masses, which move with a length scale.
#[test]
fn the_penalties_have_their_derivatives_along_a_moving_design_2306() {
    let at = array![0.15, -0.10];
    let toy = |psi: &Array1<f64>| toy_family_and_derivatives_with_penalty_mode(psi, true);
    let zero = {
        let p = toy(&at).0.p_total();
        Array2::<f64>::zeros((p, p))
    };
    // A strength of its own for each penalty shows a derivative of the wrong one.
    let strength = |index: usize| 1.0 + index as f64;
    let penalty = |psi: &Array1<f64>| {
        let mut sum = zero.clone();
        for (index, penalty) in toy(psi).0.tensor_penalties.iter().enumerate() {
            sum.scaled_add(strength(index), &penalty.to_dense());
        }
        sum
    };
    let first = |psi: &Array1<f64>, axis: usize| {
        let mut sum = zero.clone();
        for (index, rate) in &toy(psi).1[0][axis].penalties {
            sum.scaled_add(strength(*index), &rate.whole().matrix);
        }
        sum
    };
    let second = |axis: usize, other: usize| {
        let mut sum = zero.clone();
        for (index, rate) in &toy(&at).1[0][axis].penalties_second[other] {
            sum.scaled_add(strength(*index), &rate.whole().matrix);
        }
        sum
    };
    assert_derivatives(
        "a moving design",
        &[("penalty", 1e-8), ("first derivative of the penalty", 1e-8)],
        at.len(),
        |axis| {
            vec![entries([first(&at, axis)]), entries([second(0, axis), second(1, axis)])]
        },
        |axis, step| {
            let psi = moved(&at, axis, step);
            vec![entries([penalty(&psi)]), entries([first(&psi, 0), first(&psi, 1)])]
        },
    );
}

/// `½h² − log h′` is convex in the coefficients, since `h` and `h′` are linear in them. So a fit
/// has one optimum, and it is not led there from an easier problem (#4567). A density normalized
/// between two ends had negative curvature (#2600).
#[test]
fn the_likelihood_is_convex_where_the_transformation_rises_2600_4567() {
    let (family, _, state, _) = toy_family_and_derivatives(&array![0.15, -0.10]);
    assert!(family.inner_coefficient_objective_is_globally_convex());
    let beta = state.beta;
    // A larger shift with a smaller slope is where the normalized density bent down.
    let outwards = |factor: f64| {
        Array1::from_shape_fn(beta.len(), |i| {
            if i < family.p_cov() { beta[i] * factor } else { beta[i] / factor }
        })
    };
    let mut points = vec![beta.clone(), outwards(4.0), outwards(64.0)];
    points.extend((0..6).map(|seed| &beta + &(toy_probe_vector(beta.len(), 4000 + seed) * 0.05)));
    for (index, beta) in points.iter().enumerate() {
        let rows = family.row_quantities(beta).expect("a rising transformation");
        let (curvatures, _) = gam_linalg::faer_ndarray::strict_symmetric_eigh(
            &family.hessian(&rows),
            gam_linalg::roundoff::SymmetricAssembly::Mirrored,
            faer::Side::Lower,
        )
        .expect("eigenvalues");
        let least = curvatures.iter().copied().fold(f64::INFINITY, f64::min);
        let most = curvatures.iter().copied().fold(0.0, f64::max);
        assert!(least >= -1e-12 * most, "point {index}: {least:e} beside {most:e}");
    }
}

/// Without an intercept the first covariate can change its sign, and no multiple of it alone lets
/// the transformation rise at every row. The start uses the column that is constant.
#[test]
fn a_fit_without_an_intercept_starts_from_a_rising_transformation_4567() {
    let covariate = array![[-1.0, 1.0], [-0.5, 1.0], [0.5, 1.0], [1.0, 1.0]];
    let family = family_on(
        toy_response_basis(&array![2.0, 3.0, 4.0, 5.0]),
        &Array1::ones(4),
        &Array1::zeros(4),
        &covariate,
        vec![],
        &toy_scop_ctn_config(),
    );
    family.row_quantities(&family.initial_beta).expect("a rising transformation");
    let fields = family.fields(&covariate, &family.initial_beta).expect("the shape at each row");
    assert!(fields.slice(s![.., 1..]).iter().all(|&shape| shape >= 0.0), "{fields}");
}

/// The most-likely-transformation negative log-likelihood, without its constant:
/// `f(C, β) = Σ_i w_i (½ h_i² − log h'_i)` on the chart
/// `h_i = Σ_k val_ik α_ik + offset_i + floor_i`,
/// `h'_i = Σ_k slope_ik α_ik + ε`,
/// `α_ik = Σ_j C_ij β_{k·p_cov + j}`, with `C` row-major.
fn scop_negative_log_likelihood<D: num_dual::DualNum<f64> + Copy>(
    family: &TransformationNormalFamily,
    design: &[D],
    coefficients: &[D],
) -> D {
    let (p_resp, p_cov) = (family.p_resp(), family.p_cov());
    let mut total = D::zero();
    for i in 0..family.n_obs() {
        let mut h = D::from(family.offset[i] + family.basis.floor_offset[i]);
        let mut h_prime = D::from(family.response_chart().floor(0.0)[1]);
        for k in 0..p_resp {
            let mut alpha = D::zero();
            for j in 0..p_cov {
                alpha += design[i * p_cov + j] * coefficients[k * p_cov + j];
            }
            h += D::from(family.basis.value[[i, k]]) * alpha;
            h_prime += D::from(family.basis.slope[[i, k]]) * alpha;
        }
        total += D::from(family.weights[i]) * (D::from(0.5) * h * h - h_prime.ln());
    }
    total
}

/// `f`, its β gradient and its β Hessian at `s = t = 0`, each with its exact
/// `∂_s`, `∂_t` and `∂_s∂_t`, along `C(s, t) = C₀ + s C₁ + t C₂ + s t C₃` and
/// `β(s, t) = β₀ + s β₁ + t β₂`.
struct LikelihoodJet {
    value: [f64; 4],
    score: [Array1<f64>; 4],
    hessian: [Array2<f64>; 4],
}

impl LikelihoodJet {
    fn new(
        family: &TransformationNormalFamily,
        design: [&Array2<f64>; 4],
        beta: [&Array1<f64>; 3],
    ) -> Self {
        use num_dual::{Dual2, HyperDual, second_derivative, second_partial_derivative};
        type Outer = HyperDual<f64, f64>;

        // Every channel of one scalar that depends on the point along the path.
        let along = |inner: &dyn Fn(&[Outer], &[Outer]) -> Outer| -> [f64; 4] {
            second_partial_derivative(
                |(s, t): (Outer, Outer)| {
                    let lift = |value: f64| Outer::from(value);
                    let rows: Vec<Outer> = design[0]
                        .iter()
                        .zip(design[1])
                        .zip(design[2].iter().zip(design[3]))
                        .map(|((&c0, &c1), (&c2, &c3))| {
                            lift(c0) + s * lift(c1) + t * lift(c2) + s * t * lift(c3)
                        })
                        .collect();
                    let point: Vec<Outer> = (0..beta[0].len())
                        .map(|k| lift(beta[0][k]) + s * lift(beta[1][k]) + t * lift(beta[2][k]))
                        .collect();
                    inner(&rows, &point)
                },
                (0.0, 0.0),
            )
            .into()
        };
        let p = beta[0].len();
        let mut jet = Self {
            value: along(&|rows, point| scop_negative_log_likelihood(family, rows, point)),
            score: std::array::from_fn(|_| Array1::zeros(p)),
            hessian: std::array::from_fn(|_| Array2::zeros((p, p))),
        };
        for a in 0..p {
            let on_diagonal = |rows: &[Outer], point: &[Outer]| {
                second_derivative(
                    |x: Dual2<Outer, f64>| {
                        let rows: Vec<_> = rows.iter().map(|&c| Dual2::from_re(c)).collect();
                        let mut at: Vec<_> = point.iter().map(|&b| Dual2::from_re(b)).collect();
                        at[a] = x;
                        scop_negative_log_likelihood(family, &rows, &at)
                    },
                    point[a],
                )
            };
            let score = along(&|rows, point| on_diagonal(rows, point).1);
            let diagonal = along(&|rows, point| on_diagonal(rows, point).2);
            for channel in 0..4 {
                jet.score[channel][a] = score[channel];
                jet.hessian[channel][[a, a]] = diagonal[channel];
            }
            for b in a + 1..p {
                let entry = along(&|rows, point| {
                    second_partial_derivative(
                        |(x, y): (HyperDual<Outer, f64>, HyperDual<Outer, f64>)| {
                            let rows: Vec<_> =
                                rows.iter().map(|&c| HyperDual::from_re(c)).collect();
                            let mut at: Vec<_> =
                                point.iter().map(|&b| HyperDual::from_re(b)).collect();
                            (at[a], at[b]) = (x, y);
                            scop_negative_log_likelihood(family, &rows, &at)
                        },
                        (point[a], point[b]),
                    )
                    .3
                });
                for channel in 0..4 {
                    jet.hessian[channel][[a, b]] = entry[channel];
                    jet.hessian[channel][[b, a]] = entry[channel];
                }
            }
        }
        jet
    }
}

/// #932. Every β and ψ derivative the family and its workspaces publish, against
/// exact derivatives of the one expression they all differentiate
/// ([`scop_negative_log_likelihood`]). num-dual supplies the derivatives, so
/// nothing is compared with a lowering of itself, and the bar is rounding.
#[test]
fn ctn_scop_curvature_producers_match_exact_derivatives_of_the_likelihood_932() {
    let psi = array![0.15, -0.10];
    let (family, derivative_blocks, state, spec) = toy_family_and_derivatives(&psi);
    let beta = state.beta.clone();
    let p_total = beta.len();
    let cov = family.covariate_rows.as_ref();
    let (still_rows, still) = (Array2::zeros(cov.dim()), Array1::zeros(p_total));
    let u = toy_probe_vector(p_total, 9_321);
    let v = toy_probe_vector(p_total, 9_322);
    let exact = LikelihoodJet::new(
        &family,
        [cov, &still_rows, &still_rows, &still_rows],
        [&beta, &u, &v],
    );
    let score = &exact.score[0];
    let [hessian, hessian_u, _, hessian_uv] = &exact.hessian;

    let (states, specs) = ([state], [spec]);
    let evaluation = family.evaluate(&states).expect("family evaluation");
    let [BlockWorkingSet::ExactNewton { gradient, hessian: information }] =
        &evaluation.blockworking_sets[..]
    else {
        panic!("CTN publishes one exact-Newton block");
    };
    let joint = family
        .exact_newton_joint_gradient_evaluation(&states, &specs)
        .expect("joint gradient evaluation")
        .expect("joint gradient present");
    let workspace = family
        .exact_newton_joint_hessian_workspace(&states, &specs)
        .expect("Hessian workspace")
        .expect("Hessian workspace present");

    let assert_close = |label: &str, got: f64, want: f64| {
        let tolerance = 1.0e-11 * got.abs().max(want.abs()).max(1.0);
        assert!(
            (got - want).abs() <= tolerance,
            "{label}: {got:+.17e} against the exact {want:+.17e}"
        );
    };
    let assert_vector = |label: &str, got: &Array1<f64>, want: &Array1<f64>| {
        assert_eq!(got.len(), want.len(), "{label}");
        for (a, (&got, &want)) in got.iter().zip(want).enumerate() {
            assert_close(&format!("{label}[{a}]"), got, want);
        }
    };
    let assert_matrix = |label: &str, got: &Array2<f64>, want: &Array2<f64>| {
        assert_eq!(got.dim(), want.dim(), "{label}");
        for ((index, &got), &want) in got.indexed_iter().zip(want) {
            assert_close(&format!("{label}{index:?}"), got, want);
        }
    };

    let normal_constant =
        0.5 * (2.0 * std::f64::consts::PI).ln() * family.weights.iter().sum::<f64>();
    let value = -exact.value[0] - normal_constant;
    for (label, got) in [
        ("evaluate", evaluation.log_likelihood),
        ("joint gradient", joint.log_likelihood),
        (
            "log-likelihood only",
            family.log_likelihood_only(&states).expect("log-likelihood"),
        ),
        (
            "workspace",
            workspace
                .joint_log_likelihood_evaluation()
                .expect("workspace log-likelihood")
                .expect("workspace log-likelihood present"),
        ),
    ] {
        assert_close(label, got, value);
    }
    // The published gradient is the log-likelihood's, `−∇f`.
    assert_vector("gradient", gradient, &-score);
    assert_vector("joint gradient", &joint.gradient, &-score);
    assert_matrix("information", &information.to_dense(), hessian);

    let present = |result: Result<Option<Array2<f64>>, String>| {
        result.expect("workspace matrix").expect("workspace matrix present")
    };
    assert_matrix("H", &present(workspace.hessian_dense()), hessian);
    assert_matrix("dH[u]", &present(workspace.directional_derivative(&u)), hessian_u);
    assert_matrix(
        "d2H[u,v]",
        &present(workspace.second_directional_derivative(&u, &v)),
        hessian_uv,
    );

    // The outer engine's projected traces, `tr(Fᵀ M F)`.
    let columns = |vectors: &[&Array1<f64>]| {
        Array2::from_shape_fn((p_total, vectors.len()), |(i, j)| vectors[j][i])
    };
    let probes: Vec<Array1<f64>> = (0..3).map(|k| toy_probe_vector(p_total, 7_100 + k)).collect();
    let factor = columns(&probes.iter().collect::<Vec<_>>());
    let trace = |matrix: &Array2<f64>| (&factor * &matrix.dot(&factor)).sum();
    assert_vector(
        "tr F'(dH[u] + d2H[u,v]) F",
        &workspace
            .projected_second_correction_traces(
                &factor,
                &columns(&[&u]),
                &columns(&[&u, &v]),
                &[(0, 1)],
            )
            .expect("workspace traces")
            .expect("workspace traces present"),
        &array![trace(hessian_u) + trace(hessian_uv)],
    );

    // ψ: the design moves, `C(s, t) = C + s C_i + t C_j + s t C_ij`.
    let (_, moved) = toy_covariate_design_and_derivs(&psi);
    let design_moves = |derivative: PsiDerivative| {
        let (PsiDerivative::First(axis) | PsiDerivative::Second(axis, _)) = derivative;
        let operator = moved[axis].implicit_operator.as_ref().expect("the design moves");
        operator.matrix(derivative).expect("a stored matrix")
    };
    let first_moves = [0, 1].map(|axis| design_moves(PsiDerivative::First(axis)));
    let layout = test_design_hyper_layout(&derivative_blocks);
    let assert_not_flat = |label: &str, value: f64, score: &Array1<f64>, hessian: &Array2<f64>| {
        assert!(
            value.abs() > 1.0e-4
                && score.iter().any(|entry| entry.abs() > 1.0e-4)
                && hessian.iter().any(|entry| entry.abs() > 1.0e-4),
            "the exact {label} is flat, so comparing with it shows nothing"
        );
    };
    let motion = family
        .exact_newton_joint_psi_workspace(&states, &specs, &layout)
        .expect("psi workspace")
        .expect("the design moves");
    assert_not_flat("likelihood", exact.value[0], score, hessian);
    assert_not_flat("dH[u]", exact.value[1], &exact.score[1], hessian_u);
    assert_not_flat("d2H[u,v]", exact.value[3], &exact.score[3], hessian_uv);
    for i in 0..moved.len() {
        for j in 0..moved.len() {
            let mixed = &design_moves(PsiDerivative::Second(i, j));
            let exact = LikelihoodJet::new(
                &family,
                [cov, &first_moves[i], &first_moves[j], mixed],
                [&beta, &still, &still],
            );
            assert_not_flat("psi", exact.value[1], &exact.score[1], &exact.hessian[1]);
            assert_not_flat("psi-psi", exact.value[3], &exact.score[3], &exact.hessian[3]);
            let first = motion
                .first_order_terms(i)
                .expect("psi terms")
                .expect("psi terms present");
            assert_close(&format!("V_{i}"), first.objective_psi, exact.value[1]);
            assert_vector(&format!("g_{i}"), &first.score_psi, &exact.score[1]);
            assert_matrix(&format!("H_{i}"), &first.hessian_psi, &exact.hessian[1]);
            let second = motion
                .second_order_terms(i, j)
                .expect("psi-psi terms")
                .expect("psi-psi terms present");
            assert_close(&format!("V_{i}{j}"), second.objective_psi_psi, exact.value[3]);
            assert_vector(&format!("g_{i}{j}"), &second.score_psi_psi, &exact.score[3]);
            assert_matrix(&format!("H_{i}{j}"), &second.hessian_psi_psi, &exact.hessian[3]);
        }
        let exact = LikelihoodJet::new(
            &family,
            [cov, &first_moves[i], &still_rows, &still_rows],
            [&beta, &still, &u],
        );
        assert_not_flat("psi drift", exact.value[3], &exact.score[3], &exact.hessian[3]);
        let drift = motion
            .hessian_directional_derivative(i, &u)
            .expect("psi Hessian drift")
            .expect("psi Hessian drift present");
        assert_matrix(&format!("dH_{i}[u]"), &drift.into_dense(), &exact.hessian[3]);
    }
}
