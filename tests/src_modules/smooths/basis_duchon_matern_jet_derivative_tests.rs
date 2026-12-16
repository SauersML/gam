// Kernels of the Matérn and Duchon splines, their derivatives and the penalties made of them.

use super::closed_form_penalty::{
    AnisoMetricPowers, DUCHON_SMALL_CHI_SERIES_MAX, PairBlockBundle, analytic_self_pair_bundle,
    aniso_invariants_with_powers, bessel_k, duchon_small_chi_riesz_series_radial_derivatives,
    hybrid_self_pair_bundle_odd_d, radial_derivatives_of_isotropic_duchon,
    radial_derivatives_of_isotropic_duchon_kappa_partial,
    radial_derivatives_of_isotropic_duchon_kappa_partial2, schoenberg_self_pair_bundle,
    schwinger_radial_is_convergent, use_duchon_small_chi_riesz_series,
};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::f64::consts::PI;

/// The first derivative of `f` at 0, with an error of the order of `h⁴`.
fn slope(f: impl Fn(f64) -> f64, h: f64) -> f64 {
    (8.0 * (f(h) - f(-h)) - f(2.0 * h) + f(-2.0 * h)) / (12.0 * h)
}

/// The second derivative, likewise.
fn curvature(f: impl Fn(f64) -> f64, h: f64) -> f64 {
    let sides = 16.0 * (f(h) + f(-h)) - f(2.0 * h) - f(-2.0 * h);
    (sides - 30.0 * f(0.0)) / (12.0 * h * h)
}

#[track_caller]
fn assert_near(got: f64, expected: f64, relative: f64, what: impl std::fmt::Display) {
    let limit = relative * got.abs().max(expected.abs());
    assert!((got - expected).abs() <= limit, "{what}: {got:e} is not {expected:e}");
}

fn moved(values: &[f64], axis: usize, step: f64) -> Vec<f64> {
    let mut values = values.to_vec();
    values[axis] += step;
    values
}

/// The kernel with the transform `ρ^{-2p} (κ² + ρ²)^{-s}` in `d` dimensions.
#[derive(Clone, Copy)]
struct Hybrid {
    p: usize,
    s: usize,
    d: usize,
    length_scale: f64,
}

impl Hybrid {
    fn coefficients(self) -> DuchonPartialFractionCoeffs {
        duchon_partial_fraction_coeffs(self.p, self.s, 1.0 / self.length_scale)
    }

    fn value(self, r: f64) -> f64 {
        let Self { p, s, d, length_scale } = self;
        let coefficients = Some(self.coefficients());
        duchon_matern_kernel_general_from_distance(
            r,
            Some(length_scale),
            p,
            s,
            d,
            coefficients.as_ref(),
        )
        .expect("the kernel")
    }

    fn jets(self, r: f64) -> DuchonRadialJets {
        let Self { p, s, d, length_scale } = self;
        duchon_radial_jets(r, length_scale, p, s, d, &self.coefficients()).expect("the jets")
    }

    fn triplet(self, r: f64) -> (f64, f64, f64) {
        let Self { p, s, d, length_scale } = self;
        let coefficients = Some(self.coefficients());
        duchon_kernel_radial_triplet(
            r,
            Some(length_scale),
            p,
            s as f64,
            d,
            coefficients.as_ref(),
        )
        .expect("the kernel and its derivatives")
    }
}

/// `q = φ'/r` and `t = q'/r`.
#[test]
fn duchon_radial_jets_are_derivatives() {
    let kernel = Hybrid { p: 2, s: 3, d: 4, length_scale: 0.85 };
    for r in [0.1, 0.5, 1.0, 2.0] {
        let jets = kernel.jets(r);
        let t = slope(|h| kernel.jets(r + h).q, 1e-3 * r) / r;
        assert_near(jets.t, t, 1e-3, format_args!("t at {r}"));
        let t_r = slope(|h| kernel.jets(r + h).t, 1e-2 * r);
        assert_near(jets.t_r, t_r, 1e-2, format_args!("t' at {r}"));
        let t_rr = slope(|h| kernel.jets(r + h).t_r, 1e-2 * r);
        assert_near(jets.t_rr, t_rr, 1e-2, format_args!("t'' at {r}"));
    }
}

#[test]
fn duchon_radial_jets_have_their_limits_at_a_center() {
    let kernel = |s| Hybrid { p: 2, s, d: 4, length_scale: 0.85 };
    let smooth = kernel(4);
    assert_near(smooth.jets(0.0).t, smooth.jets(0.85e-4).t, 1e-2, "t");
    let smoother = kernel(5);
    let sixth = duchon_phi_rrrrrr_collision(0.85, 2, 5, 4, &smoother.coefficients());
    let jets = smoother.jets(0.0);
    assert!(jets.t_r.abs() < 1e-12, "t' is {}", jets.t_r);
    assert!((jets.t_rr - sixth.expect("the limit") / 15.0).abs() < 1e-12, "t'' is {}", jets.t_rr);
    let (_, first, second) = kernel(3).triplet(0.0);
    let limit = duchonphi_rr_collision_psi_triplet(0.85, 2, 3, 4, &kernel(3).coefficients());
    assert!(first.abs() < 1e-12, "φ' is {first}");
    assert!((second - limit.expect("the limit").0).abs() < 1e-12, "φ'' is {second}");
}

/// A single Matérn part in 16 dimensions is not a kernel of a spline, and goes as `r⁻¹⁴`. Its
/// jets were once 0, from a factor `1 / Γ(0)`.
#[test]
fn duchon_radial_jets_near_a_center_in_16_dimensions() {
    let single = Hybrid { p: 0, s: 1, d: 16, length_scale: 1.0 };
    for kernel in [single, Hybrid { p: 2, s: 4, ..single }] {
        let r = 1e-5;
        let jets = kernel.jets(r);
        for value in [jets.phi, jets.q, jets.t, jets.t_r, jets.t_rr] {
            assert!(value.is_finite() && value != 0.0, "{value}");
        }
        assert_near(jets.phi_rr, jets.q + r * r * jets.t, 1e-10, "φ''");
        assert_near(jets.lap, 16.0 * jets.q + r * r * jets.t, 1e-10, "Δφ");
    }
    let [below, floor] =
        [0.25, 1.0].map(|part| single.jets(part * DUCHON_DERIVATIVE_R_FLOOR_REL));
    assert_near(below.q, floor.q, 1e-12, "q");
    assert_near(below.t, floor.t, 1e-12, "t");
    assert_near(below.lap, floor.lap, 1e-12, "Δφ");
}

#[test]
fn radial_triplets_are_derivatives() {
    let matern = |r| {
        let nu = MaternNu::FiveHalves;
        let (value, first, second, _) =
            matern_kernel_radial_tripletwith_safe_ratio(r, 0.9, nu).expect("the triplet");
        assert_near(value, matern_kernel_from_distance(r, 0.9, nu).expect("φ"), 1e-14, "φ");
        (value, first, second)
    };
    let duchon = |p, s, d, length_scale| move |r| Hybrid { p, s, d, length_scale }.triplet(r);
    let kernels: [(f64, &dyn Fn(f64) -> (f64, f64, f64)); 4] = [
        (0.37, &matern),
        (0.42, &duchon(2, 3, 4, 1.1)),
        // This one has a form with Bessel functions, and the next has no Matérn part.
        (2.0, &duchon(1, 4, 10, 1.0)),
        (0.73, &duchon(1, 0, 3, 1.0)),
    ];
    for (r, triplet) in kernels {
        let (_, first, second) = triplet(r);
        let value = |h| triplet(r + h).0;
        assert_near(first, slope(value, 1e-2 * r), 1e-5, format_args!("φ' at {r}"));
        assert_near(second, curvature(value, 1e-2 * r), 1e-4, format_args!("φ'' at {r}"));
    }
}

#[test]
fn matern_kernels_are_polynomials_times_an_exponential() {
    for (nu, square, value, ratio, second) in [
        (
            MaternNu::FiveHalves,
            5.0_f64,
            &[1.0, 1.0, 1.0 / 3.0][..],
            &[-5.0 / 3.0, -5.0 / 3.0][..],
            &[-5.0 / 3.0, -5.0 / 3.0, 5.0 / 3.0][..],
        ),
        (
            MaternNu::SevenHalves,
            7.0,
            &[1.0, 1.0, 0.4, 1.0 / 15.0],
            &[-1.4, -1.4, -7.0 / 15.0],
            &[-1.4, -1.4, 0.0, 7.0 / 15.0],
        ),
        (
            MaternNu::NineHalves,
            9.0,
            &[1.0, 1.0, 3.0 / 7.0, 2.0 / 21.0, 1.0 / 105.0],
            &[-9.0 / 7.0, -9.0 / 7.0, -18.0 / 35.0, -3.0 / 35.0],
            &[-9.0 / 7.0, -9.0 / 7.0, -9.0 / 35.0, 6.0 / 35.0, 3.0 / 35.0],
        ),
    ] {
        // At a distance of one length scale, in one dimension.
        let a = square.sqrt();
        let expected = [value, ratio, second]
            .map(|c: &[f64]| c.iter().rev().fold(0.0_f64, |sum, c| sum * a + c) * (-a).exp());
        let operators = matern_operator_psi_triplet(1.0, 1.0, nu, 1).expect("the operators");
        let matrices = build_matern_collocation_operator_matrices(
            array![[0.0], [1.0]].view(),
            None,
            1.0,
            nu,
            false,
            None,
            None,
        )
        .expect("the matrices");
        assert_eq!(matrices.d2.nrows(), 2);
        for (got, expected) in [
            (operators.3, expected[1]),
            (operators.6, expected[2]),
            (matrices.d0[[1, 0]], expected[0]),
            (matrices.d1[[1, 0]], expected[1]),
            (matrices.d2[[1, 0]], expected[2]),
        ] {
            assert!((got - expected).abs() < 1e-14, "{nu:?}: {got} is not {expected}");
        }
        // The limit of φ'(r)/r at a center.
        let limit = matern_kernel_radial_tripletwith_safe_ratio(0.0, 1.7, nu).expect("a limit").3;
        assert!((limit - ratio[0] / (1.7 * 1.7)).abs() < 1e-12, "{nu:?}: {limit}");
    }
    let limit = matern_kernel_radial_tripletwith_safe_ratio(0.0, 1.7, MaternNu::ThreeHalves);
    assert!((limit.expect("a limit").3 + 3.0 / (1.7 * 1.7)).abs() < 1e-12);
    let polynomial = [0.0, 0.0, -2.0 / 7.0, -2.0 / 7.0, -3.0 / 35.0, 1.0 / 105.0, 1.0 / 105.0];
    let expected = polynomial.iter().rev().fold(0.0_f64, |sum, c| sum * 3.0 + c) * (-3.0_f64).exp();
    let got =
        matern_kernel_log_kappasecond_derivative_from_distance(1.0, 1.0, MaternNu::NineHalves);
    assert!((got.expect("a derivative") - expected).abs() < 1e-15);
}

#[test]
fn matern_kernels_vanish_far_away() {
    let (r, nu) = (1e308, MaternNu::NineHalves);
    let value = matern_kernel_from_distance(r, 1.0, nu).expect("the kernel");
    let first = matern_kernel_log_kappa_derivative_from_distance(r, 1.0, nu).expect("∂");
    let second = matern_kernel_log_kappasecond_derivative_from_distance(r, 1.0, nu).expect("∂²");
    assert_eq!([value, first, second], [0.0; 3]);
    assert_eq!(maternvalue_psi_triplet(r, 1.0, nu).expect("the triplet"), (0.0, 0.0, 0.0));
    let t = matern_operator_psi_triplet(r, 1.0, nu, 3).expect("the operators");
    assert_eq!([t.0, t.1, t.2, t.3, t.4, t.5, t.6, t.7, t.8], [0.0; 9]);
}

/// `exp(−r)` has a cusp at a center, where `φ'(r)/r` has no limit. It was once the value at a
/// distance of 1e-12 (#2469).
#[test]
fn the_roughest_matern_kernel_has_no_ratio_at_a_center() {
    let (scale, nu) = (1.3, MaternNu::Half);
    for r in [1e-3_f64, 1e-13, 1e-200] {
        let (_, _, _, ratio) =
            matern_kernel_radial_tripletwith_safe_ratio(r, scale, nu).expect("the ratio");
        assert_near(ratio, -(-r / scale).exp() / (scale * r), 1e-12, r);
    }
    assert!(matern_kernel_radial_tripletwith_safe_ratio(0.0, scale, nu).is_err());
    let center = array![[0.4, -0.2]];
    let hessian = |point: Array2<f64>| {
        matern_input_location_hessian_nd(point.view(), center.view(), scale, nu, None)
    };
    let refused = hessian(center.clone());
    assert!(matches!(refused, Err(BasisError::DegenerateAtCollision { dim: 2, .. })));
    let beside = hessian(array![[0.9, 0.1]]).expect("a Hessian");
    assert!(beside.iter().all(|v| v.is_finite()));
}

#[test]
fn collocation_matrices_are_finite_at_centers_and_carry_the_weights() {
    let centers = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let nu = MaternNu::FiveHalves;
    let matern = |weights: Option<ArrayView1<'_, f64>>| {
        build_matern_collocation_operator_matrices(
            centers.view(),
            weights,
            0.8,
            nu,
            false,
            None,
            None,
        )
        .expect("the matrices")
    };
    let duchon = build_duchon_collocation_operator_matrices(
        centers.view(),
        None,
        Some(0.8),
        3.0,
        DuchonNullspaceOrder::Linear,
        None,
        None,
        2,
    )
    .expect("the matrices");
    let plain = matern(None);
    for matrix in [&plain.d1, &plain.d2, &duchon.d1, &duchon.d2] {
        assert!(matrix.iter().all(|v| v.is_finite()));
    }
    let mut expected = plain.d0.clone();
    expected.row_mut(0).mapv_inplace(|v| 2.0 * v);
    let gap = &matern(Some(array![4.0, 1.0, 1.0].view())).d0 - &expected;
    assert!(gap.iter().all(|v| v.abs() < 1e-12), "{gap}");
}

#[test]
fn matern_penalties_have_mixed_derivatives_for_two_axes() {
    let data = array![[0.0, 0.0], [1.0, 0.2], [0.3, 1.1], [0.9, 0.8], [0.4, 0.5], [0.7, 0.1]];
    let spec = MaternBasisSpec {
        periodic: None,
        center_strategy: CenterStrategy::UserProvided(array![
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0]
        ]),
        length_scale: MaternLengthScale::fixed(0.9),
        nu: MaternNu::FiveHalves,
        include_intercept: false,
        double_penalty: false,
        identifiability: MaternIdentifiability::CenterSumToZero,
        aniso_log_scales: Some(vec![0.1, -0.1]),
    };
    let width = build_matern_basis(data.view(), &spec).expect("a basis").design.ncols();
    let derivatives = build_matern_basis_log_kappa_aniso_derivatives(data.view(), &spec)
        .expect("the derivatives");
    assert_eq!(derivatives.penalties_cross_pairs, vec![(0, 1)]);
    let mixed = derivatives.penalties_cross_provider.as_ref().expect("a source").evaluate(0, 1);
    let mixed = mixed.expect("the mixed derivatives");
    assert!(!mixed.is_empty() && mixed.iter().all(|penalty| penalty.dim() == (width, width)));
}

/// With this power and only the constants free, some weights on three centers have a negative
/// penalty.
#[test]
fn a_duchon_kernel_that_is_not_definite_is_refused() {
    let zero = DuchonNullspaceOrder::Zero;
    let order = pure_duchon_block_order(duchon_p_from_nullspace_order(zero), 2.0);
    // The weights are −2, 1 and 1, and the kernel is 0 at distances 0 and 1.
    assert!(2.0 * polyharmonic_kernel(2.0_f64.sqrt(), order as f64, 2) < 0.0);
    let centers = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let spec = DuchonBasisSpec {
        radial_reparam: None,
        periodic: None,
        center_strategy: CenterStrategy::UserProvided(centers.clone()),
        length_scale: None,
        power: 2.0,
        nullspace_order: zero,
        identifiability: SpatialIdentifiability::None,
        aniso_log_scales: None,
        operator_penalties: DuchonOperatorPenaltySpec::default(),
        boundary: OneDimensionalBoundary::Open,
    };
    let refused = build_duchon_basis(centers.view(), &spec).err().expect("a refusal").to_string();
    assert!(refused.contains("power < dimension/2"), "{refused}");
}

#[test]
fn a_singular_polyharmonic_kernel_is_infinite_at_a_center() {
    assert_eq!(polyharmonic_kernel(0.0, 2.0, 10), f64::INFINITY);
    assert_near(polyharmonic_kernel(1e-3, 2.0, 10), 1e18 / (8.0 * PI.powi(5)), 1e-12, "1e-3");
}

#[test]
fn each_axis_has_its_scale_in_the_distance() {
    // The scales are 2, 1/2 and 1, and the third axis has no distance.
    let (x, center) = ([3.0, 5.0, 7.0], [2.0, 3.0, 7.0]);
    let eta = [2.0_f64.ln(), -(2.0_f64.ln()), 0.0];
    let (r, parts) = aniso_distance_and_components(&x, &center, &eta);
    assert_eq!(parts[2], 0.0);
    for (got, expected) in [
        (parts[0], 4.0),
        (parts[1], 1.0),
        (r, 5.0_f64.sqrt()),
        (aniso_distance(&x, &center, &eta), 5.0_f64.sqrt()),
        (aniso_distance(&x, &center, &[0.0; 3]), 5.0_f64.sqrt()),
    ] {
        assert_abs_diff_eq!(got, expected, epsilon = 1e-12);
    }
}

#[test]
fn the_centers_give_a_scale_for_each_axis() {
    // The second axis is constant and takes the mean of the others.
    let centers = array![[1.0, 5.0, 10.0], [2.0, 5.0, 20.0], [3.0, 5.0, 30.0], [4.0, 5.0, 40.0]];
    let sd = (5.0_f64 / 3.0).sqrt();
    let scales = knot_cloud_axis_scales(centers.view());
    for (got, factor) in scales.iter().zip([1.0, 10.0_f64.sqrt(), 10.0]) {
        assert_near(*got, factor * sd, 1e-12, factor);
    }
    assert_eq!(knot_cloud_axis_scales(centers.slice(s![..1, ..])), vec![1.0; 3]);
    let half = 0.5 * 10.0_f64.ln();
    let expected = [half, 0.0, -half];
    let zeros = [0.0; 3];
    let given = [0.1, -0.05, -0.05];
    let small = centers.mapv(|v| 1e-9 * v);
    for eta in [
        initial_aniso_contrasts(centers.view()),
        initial_aniso_contrasts(small.view()),
        auto_seed_aniso_contrasts(centers.view(), Some(&zeros)).expect("contrasts"),
    ] {
        assert_eq!(eta.len(), 3);
        for (got, expected) in eta.iter().zip(expected) {
            assert_abs_diff_eq!(*got, expected, epsilon = 1e-12);
        }
    }
    assert!(initial_aniso_contrasts(centers.slice(s![.., ..1])).is_empty());
    assert_eq!(auto_seed_aniso_contrasts(centers.view(), Some(&given)), Some(given.to_vec()));
    assert_eq!(auto_seed_aniso_contrasts(centers.view(), None), None);
}

/// Only the Duchon spline takes zeros as a request for the scales of the centers (#1042).
#[test]
fn given_contrasts_are_centered() {
    for (given, expected) in [
        (Some(&[0.0, 0.0, 0.0][..]), Some(vec![0.0; 3])),
        (Some(&[0.5, 0.5]), Some(vec![0.0; 2])),
        (Some(&[0.7]), Some(vec![0.7])),
        (None, None),
    ] {
        assert_eq!(centered_aniso_contrasts(given), expected);
    }
}

#[test]
fn overlaps_of_two_combinations_are_weighted_by_the_components() {
    let combination = [(0, 1.0), (2, -1.0)];
    let overlap = ImplicitDesignPsiDerivative::transformed_combo_overlap_streaming(
        &combination,
        &combination,
        &[1.3, 0.7, 2.1],
    );
    assert!((overlap - 3.4).abs() < 1e-14, "{overlap}");
}

/// The kernel with the transform `ρ^{-2a} (κ² + ρ²)^{-b}`, for `a = 2m − q` and `b = 2s`.
fn isotropic_duchon_penalty(q: usize, d: usize, m: usize, s: usize, kappa: f64, r: f64) -> f64 {
    let (a, b) = (2 * m - q, 2 * s);
    if use_duchon_small_chi_riesz_series(kappa, r) {
        return duchon_small_chi_riesz_series_radial_derivatives(d, a, b, kappa, r, 0, 0)[0];
    }
    hybrid_partial_fraction_value(d, a, b, kappa, r)
}

/// The same kernel as a sum of Riesz and Matérn kernels. The terms cancel for small `κr`.
fn hybrid_partial_fraction_value(d: usize, a: usize, b: usize, kappa: f64, r: f64) -> f64 {
    let binomial = gam_math::special::binomial_coefficient_f64;
    let sign = |n: usize| if n.is_multiple_of(2) { 1.0 } else { -1.0 };
    let power = |j: usize| kappa.powi(-2 * (a + b - j) as i32);
    let mut sum = gam_math::sparse_grid::CompensatedSum::default();
    for j in 1..=a {
        let factor = sign(a - j) * binomial(a + b - j - 1, a - j) * power(j);
        sum.add(factor * riesz_kernel_value(d, j as f64, r));
    }
    for j in 1..=b {
        let factor = sign(a) * binomial(a + b - j - 1, b - j) * power(j);
        sum.add(factor * matern_kernel_value(d, j, kappa, r));
    }
    sum.value()
}

/// `−Δ R_j = R_{j−1}` fixes the sign, the size and, in even dimensions, the constant next to
/// the logarithm.
#[test]
fn riesz_kernels_are_inverse_powers_of_the_laplacian() {
    for r in [0.1, 1.0, 10.0] {
        assert_near(riesz_kernel_value(3, 1.0, r), 1.0 / (4.0 * PI * r), 1e-12, r);
    }
    for (d, j) in [
        (3, 2),
        (3, 3),
        (5, 2),
        (5, 3),
        (7, 3),
        (7, 4),
        (2, 2),
        (4, 2),
        (4, 3),
        (6, 3),
        (6, 4),
    ] {
        for r in [0.37, 0.9, 2.4] {
            let value = |h: f64| riesz_kernel_value(d, j as f64, r + h);
            let first = slope(value, 1e-3 * r) * (d as f64 - 1.0) / r;
            let second = curvature(value, 1e-3 * r);
            let expected = riesz_kernel_value(d, (j - 1) as f64, r);
            let scale = first.abs().max(second.abs()).max(expected.abs());
            let gap = (first + second + expected).abs();
            assert!(gap < 1e-6 * scale, "{d} dimensions, order {j}, {r}: {gap}");
        }
    }
}

/// In odd dimensions the Bessel function is a polynomial in `1/x` times an exponential.
#[test]
fn matern_kernels_have_their_forms_in_odd_dimensions() {
    let gamma = statrs::function::gamma::gamma;
    for (d, order) in [(3, 1), (3, 2), (3, 3), (3, 4), (5, 3), (5, 4)] {
        for kappa in [0.5_f64, 1.0, 2.0] {
            for r in [0.3_f64, 1.0, 3.0] {
                let x = kappa * r;
                let nu = order as f64 - 0.5 * d as f64;
                let k = nu.abs() - 0.5;
                let term = |i: f64| {
                    let below = gamma(i + 1.0) * gamma(k - i + 1.0) * (2.0 * x).powf(i);
                    gamma(k + i + 1.0) / below
                };
                let polynomial: f64 = (0..=k as usize).map(|i| term(i as f64)).sum();
                let bessel = (PI / (2.0 * x)).sqrt() * (-x).exp() * polynomial;
                let factor = 2.0 * (2.0 * PI).powf(-0.5 * d as f64)
                    / (2.0_f64.powi(order) * gamma(f64::from(order)));
                let expected = factor * (r / kappa).powf(nu) * bessel;
                let got = matern_kernel_value(d, order as usize, kappa, r);
                assert_near(got, expected, 1e-10, format_args!("{d}, {order}, {kappa}, {r}"));
            }
        }
    }
}

/// The transform back, for a case where the integral exists at both ends.
#[test]
fn the_hybrid_kernel_is_the_transform_of_its_spectrum() {
    let (nodes, weights) = gam_math::special::gauss_legendre(64);
    for r in [0.5, 1.5, 3.0] {
        let mut integral = 0.0;
        for k in 0..200 {
            for (node, weight) in nodes.iter().zip(&weights) {
                let rho = 0.5 * (f64::from(k) + 0.5 * (node + 1.0));
                integral += 0.25 * weight * (rho * r).sin() / (rho * (1.0 + rho * rho).powi(4));
            }
        }
        let expected = integral / (2.0 * PI * PI * r);
        assert_near(isotropic_duchon_penalty(1, 3, 1, 2, 1.0, r), expected, 1e-3, r);
    }
}

/// Below `κr = 1/8` the kernel is a series of Riesz kernels and one of even powers of `r`.
/// Without the second, close pairs came out near zero (#4135). The values are sums of partial
/// fractions with 60 digits; in seven dimensions their terms are 5e7 times the sum.
#[test]
fn the_series_of_the_hybrid_kernel_has_its_exact_values() {
    for (d, a, b, exact) in [
        (3, 1, 4, 1185179.6100889352),
        (3, 3, 2, 9501200.1649995824),
        (4, 1, 4, 8044.4308277115019),
        (5, 1, 4, 80.397356449010056),
        (7, 3, 4, 2001.9920264057397),
    ] {
        let value = duchon_small_chi_riesz_series_radial_derivatives(d, a, b, 0.08, 1.5625, 0, 0);
        assert_near(value[0], exact, 1e-12, format_args!("{d} dimensions, powers {a} and {b}"));
    }
}

/// Two cases with elementary forms: `(1 − e^{−κr})/(4πκ⁴r) − e^{−κr}/(8πκ³)` for the transform
/// `ρ⁻²(κ²+ρ²)⁻²` in three dimensions, and `r K₁(κr)/(4πκ)` for `(κ²+ρ²)⁻²` in two.
#[test]
fn the_series_of_the_hybrid_kernel_has_its_elementary_forms() {
    let close = |got: &[f64], expected: &[f64], what: &str| {
        let size = got.iter().chain(expected).map(|v| v.abs()).sum::<f64>();
        let gap = got.iter().sum::<f64>() - expected.iter().sum::<f64>();
        assert!(gap.abs() <= 1e-12 * size, "{what}: {got:?} is not {expected:?}");
    };
    let k = 0.7_f64;
    for r in [0.01, 0.05, 0.1, 0.17, DUCHON_SMALL_CHI_SERIES_MAX / k] {
        let f = radial_derivatives_of_isotropic_duchon(3, 1, 1.0, k, r, 2);
        let (decay, rest) = ((-k * r).exp(), -(-k * r).exp_m1());
        let expected = [rest / (4.0 * PI * k.powi(4) * r), -decay / (8.0 * PI * k.powi(3))];
        close(&[-f[2], -2.0 * f[1] / r], &expected, &format!("the kernel at {r}"));
        let f = radial_derivatives_of_isotropic_duchon_kappa_partial(3, 1, 1, k, r, 2);
        let expected = [
            5.0 * decay / (8.0 * PI * k.powi(4)),
            -rest / (PI * k.powi(5) * r),
            r * decay / (8.0 * PI * k.powi(3)),
        ];
        close(&[-f[2], -2.0 * f[1] / r], &expected, &format!("the derivative at {r}"));
    }
    let k = 0.4;
    for r in [0.02, 0.1, 0.25, DUCHON_SMALL_CHI_SERIES_MAX / k] {
        let f = radial_derivatives_of_isotropic_duchon(2, 1, 1.0, k, r, 4);
        let got = [f[4], 2.0 * f[3] / r, -f[2] / (r * r), f[1] / r.powi(3)];
        close(&got, &[r * bessel_k(1.0, k * r) / (4.0 * PI * k)], &format!("two dimensions, {r}"));
    }
}

/// For `κ → 0` the kernel goes to the one of Riesz if the dimension is above `2(a + b)`.
/// Below that a constant grows without limit, here as `κ⁻⁵`, which the constraint on the
/// coefficients takes out. The next term is `−κ²r²/10` of it.
#[test]
fn the_hybrid_kernel_has_its_limits_for_long_length_scales() {
    let (kappa, r) = (1e-3_f64, 1.3_f64);
    let limit = riesz_kernel_value(13, 5.0, r);
    assert_near(isotropic_duchon_penalty(1, 13, 1, 2, kappa, r), limit, 1e-6, "13 dimensions");
    let gamma = statrs::function::gamma::gamma;
    let constant = gamma(2.5) * gamma(1.5) / (gamma(4.0) * (4.0 * PI).powf(2.5) * gamma(2.5));
    let value = isotropic_duchon_penalty(1, 5, 1, 2, kappa, r) * kappa.powi(5) / constant;
    assert!((value - (1.0 - 0.1 * (kappa * r).powi(2))).abs() < 1e-12, "{value:e}");
}

/// Above four times the order the kernel is an integral, and the derivatives for `κ` have to
/// be taken under it: the other form lost all digits (#2735). Differences with two steps tell
/// their own error. They do not resolve the fourth radial derivative.
#[test]
fn derivatives_for_kappa_are_those_of_the_value() {
    let grid = |(d, m, s): (usize, usize, usize), kappas: &[f64], products: &[f64]| {
        let pairs = kappas.iter().flat_map(|&k| products.iter().map(move |&x| (k, x / k)));
        pairs.map(|(k, r)| (d, m, s, k, r)).collect::<Vec<_>>()
    };
    let mut cases = grid((16, 2, 9), &[0.607, 1.0, 1.65], &[0.3, 0.6, 1.0, 2.0]);
    cases.push((5, 1, 2, 0.01, 1.3));
    for (d, m, s, kappa, r) in cases {
        let value = |k: f64| radial_derivatives_of_isotropic_duchon(d, m, s as f64, k, r, 5);
        let first =
            |k: f64| radial_derivatives_of_isotropic_duchon_kappa_partial(d, m, s, k, r, 5);
        let second = radial_derivatives_of_isotropic_duchon_kappa_partial2(d, m, s, kappa, r, 5);
        let step = 3e-4 * kappa;
        for order in 0..=3 {
            let size = value(kappa)[order].abs();
            let check = |got: f64, below: &dyn Fn(f64) -> Vec<f64>, size: f64, what: &str| {
                let [fine, coarse] =
                    [step, 2.0 * step].map(|h| slope(|h| below(kappa + h)[order], h));
                let scale = got.abs().max(fine.abs()).max(size);
                let limit = 4.0 * (fine - coarse).abs() + 1e-9 * scale;
                let gap = (got - fine).abs();
                assert!(gap <= limit, "{what}, order {order}, κ = {kappa}, r = {r}: {gap:e}");
            };
            check(first(kappa)[order], &value, size / kappa, "∂κ");
            check(second[order], &first, size / (kappa * kappa), "∂²κ");
        }
    }
}

#[test]
fn radial_derivatives_are_derivatives() {
    let (d, m, s, kappa, r) = (3, 2, 1, 1.5, 0.7);
    let all = |h: f64| radial_derivatives_of_isotropic_duchon(d, m, s as f64, kappa, r + h, 4);
    assert_near(all(0.0)[0], isotropic_duchon_penalty(0, d, m, s, kappa, r), 1e-12, "the value");
    for order in 1..=4 {
        assert_near(all(0.0)[order], slope(|h| all(h)[order - 1], 5e-3), 1e-6, order);
    }
}

/// `(−Δ)^q` of the radial kernel, and a bound of the rounding of that and of the form for
/// several scales, whose terms are counted together.
fn radial_laplacian(q: usize, d: usize, m: usize, s: usize, kappa: f64, r: f64) -> (f64, f64) {
    let f = radial_derivatives_of_isotropic_duchon(d, m, s as f64, kappa, r, 2 * q);
    let d = d as f64;
    let (value, size) = match q {
        0 => (f[0], 0.0),
        1 => {
            let size = 2.0 * f[2].abs() + 2.0 * d * (f[1] / r).abs();
            (-(f[2] + (d - 1.0) * f[1] / r), size)
        }
        _ => {
            let outer = f[4] + 2.0 * (d - 1.0) * f[3] / r;
            let inner = (d - 1.0) * (d - 3.0) * (f[2] / r - f[1] / (r * r)) / r;
            let low = f[2].abs() / (r * r) + f[1].abs() / r.powi(3);
            let size = 2.0 * f[4].abs()
                + (4.0 * d + 8.0) * (f[3] / r).abs()
                + (2.0 * d * d + 8.0 * d + 30.0) * low;
            (outer + inner, size)
        }
    };
    (value, gam_linalg::roundoff::accumulation_growth(19) * size)
}

fn along_an_axis(d: usize, r: f64) -> Vec<f64> {
    moved(&vec![0.0; d], 0, r)
}

/// With equal scales the penalty between two centers is the Laplacian of the radial kernel
/// (#4587), and without a length scale it is a Riesz kernel, also close to a center.
#[test]
fn penalties_of_pairs_with_equal_scales_are_radial() {
    for q in 0..=2 {
        for d in [1, 3, 5, 7, 9, 11] {
            for (m, s) in (1..=3).flat_map(|m| (1..=4).map(move |s| (m, s))) {
                if 2 * m < q + 1 || 4 * (m + s) <= d + 2 * q {
                    continue;
                }
                let kappas = [0.1, 0.5, 1.0, 2.0];
                for (kappa, r) in kappas.into_iter().flat_map(|k| [(k, 0.5), (k, 5.0)]) {
                    let (eta, lag) = (vec![0.0; d], along_an_axis(d, r));
                    let got = anisotropic_duchon_penalty_radial(q, m, s as f64, kappa, &eta, &lag);
                    let (expected, rounding) = radial_laplacian(q, d, m, s, kappa, r);
                    let gap = (got - expected).abs();
                    assert!(gap <= rounding, "{q} {d} {m} {s} {kappa} {r}: {gap:e}, {rounding:e}");
                }
            }
        }
    }
    for (q, d, m, s) in [(0, 3, 2, 0), (1, 3, 1, 0), (2, 3, 2, 0), (2, 4, 2, 0), (2, 5, 2, 2)] {
        for r in [1e-5, 1e-2, 0.4, 2.5] {
            let lag = along_an_axis(d, r);
            let got = anisotropic_duchon_penalty_radial(q, m, s as f64, 0.0, &vec![0.0; d], &lag);
            let expected = riesz_kernel_value(d, (2 * m + 2 * s - q) as f64, r);
            assert_near(got, expected, 1e-10, format_args!("{q} {d} {m} {s} at {r}"));
        }
    }
    for (q, d, m, s, kappa, eta) in
        [(0, 3, 1, 2, 0.5, 0.2), (1, 7, 1, 2, 0.1, -0.35), (2, 5, 2, 2, 0.8, 0.15_f64)]
    {
        let lag: Vec<f64> = (0..d).map(|axis| 0.25 + 0.08 * axis as f64).collect();
        let norm = lag.iter().map(|v| v * v).sum::<f64>().sqrt();
        let got = anisotropic_duchon_penalty_radial(q, m, s as f64, kappa, &vec![eta; d], &lag);
        let radial = radial_laplacian(q, d, m, s, kappa, (-eta).exp() * norm).0;
        let expected = (-2.0 * q as f64 * eta).exp() * radial;
        assert_near(got, expected, 1e-12, format_args!("{q} {d} {m} {s} {kappa} {eta}"));
    }
}

/// Each further power of the Laplacian acts on the distance between the centers.
#[test]
fn penalties_of_pairs_with_different_scales_are_laplacians() {
    let mut rng = StdRng::seed_from_u64(0xFEED_FACE);
    for (d, m, s, kappa) in [(3, 2, 1, 0.8), (5, 2, 2, 0.7), (5, 2, 3, 1.1), (7, 2, 3, 0.5)] {
        let eta: Vec<f64> = (0..d).map(|_| rng.random_range(-0.3..0.3)).collect();
        let lag: Vec<f64> = (0..d).map(|_| rng.random_range(0.4..1.4)).collect();
        for q in 0..2 {
            let at = |q: usize, lag: &[f64]| {
                anisotropic_duchon_penalty_radial(q, m, s as f64, kappa, &eta, lag)
            };
            let parts: Vec<f64> = (0..d)
                .map(|axis| curvature(|h| at(q, &moved(&lag, axis, h)), 0.02))
                .collect();
            let size = parts.iter().map(|v| v.abs()).sum::<f64>();
            let gap = (at(q + 1, &lag) + parts.iter().sum::<f64>()).abs();
            assert!(gap <= 1e-4 * size, "{q} {d} {m} {s} {kappa}: {gap:e} of {size:e}");
        }
    }
}

/// A common factor of all scales is a change of the length scale.
#[test]
fn a_common_scale_is_a_length_scale() {
    let mut rng = StdRng::seed_from_u64(0xC0_FFEE);
    for (q, d, m, s, kappa) in [
        (0, 3, 1, 1, 0.7),
        (1, 3, 1, 1, 1.3),
        (1, 5, 1, 2, 0.4),
        (2, 5, 2, 2, 0.9),
        (0, 7, 1, 1, 1.1),
    ] {
        for _ in 0..6 {
            let eta: Vec<f64> = (0..d).map(|_| rng.random_range(-0.8..0.8)).collect();
            let lag: Vec<f64> = (0..d).map(|_| rng.random_range(0.4..2.0)).collect();
            let mean = eta.iter().sum::<f64>() / d as f64;
            let centered: Vec<f64> = eta.iter().map(|v| v - mean).collect();
            let at = |kappa: f64, eta: &[f64]| {
                let factor = eta.iter().sum::<f64>().exp();
                factor * anisotropic_duchon_penalty_radial(q, m, s as f64, kappa, eta, &lag)
            };
            let power = 2.0 * d as f64 - 4.0 * (m + s) as f64;
            let expected = (power * mean).exp() * at(kappa * (-mean).exp(), &centered);
            assert_near(at(kappa, &eta), expected, 1e-9, format_args!("{q} {d} {m} {s} {kappa}"));
        }
    }
}

/// Four free directions are left after the constraint of a linear null space.
#[test]
fn penalties_are_positive_on_the_constrained_coefficients() {
    let mut rng = StdRng::seed_from_u64(0xDEAD_BEEF);
    for (q, d, m, s, kappa) in
        [(1, 3, 1, 1, 0.7), (1, 5, 1, 2, 1.0), (2, 5, 2, 2, 0.6), (2, 7, 2, 3, 1.1)]
    {
        for _ in 0..3 {
            let centers = Array2::from_shape_simple_fn((d + 5, d), || rng.random::<f64>());
            let eta: Vec<f64> = (0..d).map(|_| rng.random_range(-0.2..0.2)).collect();
            let linear =
                polynomial_block_from_order(centers.view(), DuchonNullspaceOrder::Linear);
            let free = kernel_constraint_nullspace_from_matrix(linear.view()).expect("a basis");
            assert_eq!(free.ncols(), 4);
            // As the fits do. The kernel itself is so large that its constant part would leave
            // only rounding in the constrained matrix.
            let penalty = closed_form_operator_penalty_in_total_basis(
                centers.view(),
                q,
                m,
                s,
                kappa,
                Some(&eta),
                Some(&free),
                0,
                None,
                0.0,
            );
            let (values, _) = symmetrize(&penalty).eigh(faer::Side::Lower).expect("eigenvalues");
            let greatest = values.fold(0.0_f64, |a, v| a.max(v.abs()));
            let least = values.fold(f64::INFINITY, |a, v| a.min(*v));
            assert!(least > -1e-9 * greatest, "{q} {d} {m} {s} {kappa}: {least} of {greatest}");
        }
    }
}

#[test]
fn penalties_are_finite_and_symmetric_with_resolved_orders() {
    let mut rng = StdRng::seed_from_u64(0xFACE_FEED);
    for d in [4, 8, 16] {
        let (_, s) = resolve_duchon_orders(d, DuchonNullspaceOrder::Linear, 2, Some(1.0));
        let centers = Array2::from_shape_simple_fn((4, d), || rng.random::<f64>());
        let penalty =
            closed_form_anisotropic_pair_block(centers.view(), 2, 2, s, 1.0, Some(&vec![0.0; d]))
                .expect("a penalty");
        assert_eq!(penalty.dim(), (4, 4));
        for ((i, j), value) in penalty.indexed_iter() {
            assert!(value.is_finite());
            assert_near(*value, penalty[[j, i]], 1e-12, format_args!("{d} dimensions, {i}, {j}"));
        }
    }
}

/// The kernel is infinite at a center here and the integral over its square is not.
#[test]
fn derivatives_of_penalties_start_from_the_same_penalty() {
    let centers = array![[0.0, 0.0, 0.0], [0.4, 0.1, 0.2], [0.2, 0.7, 0.3], [0.5, 0.3, 0.9]];
    let (eta, kappa) = ([0.12, -0.08, 0.04], 0.8);
    let penalty = closed_form_anisotropic_pair_block(centers.view(), 1, 1, 1, kappa, Some(&eta))
        .expect("a penalty");
    let (value, _, _) = closed_form_psi_derivatives_in_total_basis(
        centers.view(),
        1,
        1,
        1,
        kappa,
        Some(&eta),
        None,
        0,
        None,
    )
    .expect("the derivatives");
    for (at, expected) in penalty.indexed_iter() {
        assert_near(value[at], *expected, 1e-12, format_args!("{at:?}"));
    }
    let own = pair_block_radial_with_j_second_derivatives(1, 1, 1, kappa, &eta, &[0.0; 3]);
    assert_near(own.value, penalty[[0, 0]], 1e-12, "the diagonal");
}

/// All derivatives for `κ` and for the first and last scale are those of `value`.
fn assert_bundle(
    what: &str,
    eta: &[f64],
    kappa: f64,
    bundle: &PairBlockBundle,
    value: impl Fn(&[f64], f64) -> f64,
) {
    let size = value(eta, kappa).abs();
    assert_near(bundle.value, value(eta, kappa), 1e-13, format_args!("{what}, the value"));
    let check = |got: f64, expected: f64, relative: f64, name: String| {
        let scale = got.abs().max(expected.abs()).max(1e-8 * size);
        let gap = (got - expected).abs();
        assert!(gap <= relative * scale, "{what}, {name}: {got:e} is not {expected:e}");
        got.abs()
    };
    let (step, wide) = (2e-3, 2e-3 * kappa);
    let last = eta.len() - 1;
    let shift = |i: usize, h: f64| moved(eta, i, h);
    let mut first = 0.0_f64;
    let mut second = 0.0_f64;
    let mut mixed = 0.0_f64;
    for i in [0, last] {
        let along = |h: f64| value(&shift(i, h), kappa);
        first = first.max(check(bundle.d_eta[i], slope(along, step), 5e-5, format!("∂{i}")));
        for j in [0, last] {
            let expected = if i == j {
                curvature(along, step)
            } else {
                slope(|a| slope(|b| value(&moved(&shift(i, a), j, b), kappa), step), step)
            };
            let got = check(bundle.d2_eta[i][j], expected, 2e-3, format!("∂{i}∂{j}"));
            second = second.max(got);
        }
        let expected = slope(|a| slope(|b| value(&shift(i, a), kappa + b), wide), step);
        mixed = mixed.max(check(bundle.d2_eta_kappa[i], expected, 2e-3, format!("∂{i}∂κ")));
    }
    assert_near(bundle.d2_eta[0][last], bundle.d2_eta[last][0], 1e-13, what);
    let along = |h: f64| value(eta, kappa + h);
    let by_kappa = check(bundle.d_kappa, slope(along, wide), 5e-5, "∂κ".to_string());
    let twice = check(bundle.d2_kappa, curvature(along, wide), 2e-3, "∂²κ".to_string());
    for part in [first, second, mixed, by_kappa, twice] {
        assert!(part > 1e-10 * size, "{what}: a derivative is 0");
    }
}

/// Every form of the penalty between two centers (#2315): at one center by an integral over
/// the spectrum or, when that diverges, by a series in odd dimensions (#2291), and between two
/// by the sum of kernels, the integral in high dimensions, and the series for close ones.
#[test]
fn derivatives_of_penalties_of_pairs_are_derivatives_2315() {
    for (d, m, s, spectral) in [(5, 1, 2, true), (6, 1, 2, true), (3, 2, 2, false)] {
        let eta: Vec<f64> = (0..d).map(|axis| 0.06 * axis as f64 - 0.1).collect();
        for q in 0..=2 {
            let kappa = 0.9;
            assert_eq!(schoenberg_self_pair_bundle(q, m, s, kappa, &eta).is_some(), spectral);
            assert!(spectral || hybrid_self_pair_bundle_odd_d(q, m, s, kappa, &eta).is_some());
            let bundle =
                pair_block_radial_with_j_second_derivatives(q, m, s, kappa, &eta, &vec![0.0; d]);
            let what = format!("one center, power {q}, {d} dimensions");
            assert_bundle(&what, &eta, kappa, &bundle, |eta, kappa| {
                analytic_self_pair_bundle(q, m, s, kappa, eta).expect("the value").value
            });
        }
    }
    let eta = [0.12, -0.08, 0.04, -0.02, 0.05, -0.04];
    let lag = [0.7, -0.5, 0.4, 0.3, -0.2, 0.6];
    for (d, s, factor, close, high) in [
        (3, 1, 1.0, false, false),
        (4, 2, 1.0, false, false),
        (5, 2, 1.0, false, true),
        (6, 2, 1.0, false, true),
        (3, 1, 0.04, true, false),
        (4, 2, 0.04, true, false),
    ] {
        let (eta, kappa) = (&eta[..d], 0.8);
        let lag: Vec<f64> = lag[..d].iter().map(|v| factor * v).collect();
        let distance = aniso_invariants_with_powers(&AnisoMetricPowers::new(eta), &lag).0;
        assert_eq!(use_duchon_small_chi_riesz_series(kappa, distance), close);
        assert_eq!(schwinger_radial_is_convergent(d, 1), high);
        for q in 0..=2 {
            let at = |eta: &[f64], kappa: f64| {
                pair_block_radial_with_j_second_derivatives(q, 1, s, kappa, eta, &lag)
            };
            let what = format!("two centers, power {q}, {d} dimensions, {factor}");
            assert_bundle(&what, eta, kappa, &at(eta, kappa), |eta, kappa| at(eta, kappa).value);
        }
    }
}

#[test]
fn penalties_without_a_length_scale_do_not_depend_on_kappa_2315() {
    for d in [3, 4] {
        let eta: Vec<f64> = (0..d).map(|axis| 0.05 * axis as f64 - 0.08).collect();
        let lag: Vec<f64> = (0..d).map(|axis| [0.7, -0.4][axis % 2]).collect();
        for q in 0..=2 {
            let at =
                |kappa| pair_block_radial_with_j_second_derivatives(q, 2, 0, kappa, &eta, &lag);
            let one = at(1.0);
            assert!(one.value != 0.0 && one.d_eta.iter().any(|v| *v != 0.0));
            for other in [at(1e-9), at(1e9)] {
                assert_eq!(other.value, one.value);
                assert_eq!((&other.d_eta, &other.d2_eta), (&one.d_eta, &one.d2_eta));
                assert_eq!((other.d_kappa, other.d2_kappa), (0.0, 0.0));
                assert!(other.d2_eta_kappa.iter().all(|v| *v == 0.0));
            }
        }
    }
}

/// In even dimensions the terms with `r^{2j}` have logarithms that cancel. The differences
/// stay out of the range where the kernel itself is made from these derivatives (#2315).
#[test]
fn even_derivatives_at_a_center_are_derivatives_in_even_dimensions_2315() {
    for (d, p, s, j, h, limit) in [
        (2, 2, 2, 1, 5e-3_f64, 1e-5),
        (4, 3, 2, 1, 5e-3, 1e-5),
        (2, 3, 2, 2, 4e-2, 1e-3),
        (4, 4, 2, 2, 4e-2, 1e-3),
    ] {
        let kernel = Hybrid { p, s, d, length_scale: 1.0 };
        let coefficients = kernel.coefficients();
        let (pure, logarithm) =
            super::duchon_psi_derivatives::duchon_polyharmonic_block_taylor_r2j(d / 2 + j, d, j);
        assert!(pure == 0.0 && logarithm != 0.0 && coefficients.a[d / 2 + j] != 0.0);
        assert!(0.5 * h > super::duchon_kernel_math::DUCHON_COLLISION_TAYLOR_REL);
        let got = super::duchon_psi_derivatives::duchon_phi_even_derivative_collision(
            1.0,
            p,
            s,
            d,
            &coefficients,
            j,
        )
        .expect("a derivative");
        let center = kernel.value(0.0);
        let expected = if j == 1 {
            2.0 * (kernel.value(h) - center) / (h * h)
        } else {
            let fourth = |h: f64| {
                let sides = 2.0 * kernel.value(2.0 * h) - 8.0 * kernel.value(h);
                (sides + 6.0 * center) / h.powi(4)
            };
            (4.0 * fourth(0.5 * h) - fourth(h)) / 3.0
        };
        let scale = got.abs().max(center.abs()).max(1.0);
        assert!((got - expected).abs() <= limit * scale, "{d} {p} {s} {j}: {got}, {expected}");
    }
}

/// The product of the first derivatives of the basis, by a rule for all of space: Gauss and
/// Legendre for `u` with `r = u / (1 − u)` and for the height, and equal steps around the axis.
fn quadrature_tension(centers: ArrayView2<'_, f64>, rule: [usize; 3]) -> Array2<f64> {
    let (radial, radial_weights) = gam_math::special::gauss_legendre(rule[0]);
    let (heights, height_weights) = gam_math::special::gauss_legendre(rule[1]);
    let step = 2.0 * PI / rule[2] as f64;
    let mut points = Vec::new();
    let mut weights = Vec::new();
    for (u, radial_weight) in radial.iter().map(|u| 0.5 * (u + 1.0)).zip(&radial_weights) {
        let r = u / (1.0 - u);
        for (height, height_weight) in heights.iter().zip(&height_weights) {
            let around = r * (1.0 - height * height).sqrt();
            for k in 0..rule[2] {
                let angle = step * k as f64;
                points.extend([around * angle.cos(), around * angle.sin(), r * height]);
                let volume = r * r * 0.5 * radial_weight / (1.0 - u).powi(2);
                weights.push(volume * height_weight * step);
            }
        }
    }
    let points = Array2::from_shape_vec((weights.len(), 3), points).expect("points");
    let operators = build_duchon_collocation_operator_matriceswithworkspace(
        centers,
        points.view(),
        Some(Array1::from(weights).view()),
        Some(1.0),
        2.0,
        DuchonNullspaceOrder::Zero,
        None,
        None,
        1,
        None,
        &mut BasisWorkspace::default(),
    )
    .expect("the matrices");
    symmetrize(&fast_ata(&operators.d1))
}

/// The error of the finer rule is at most its distance from the coarser one, if it is at most
/// half of the error of that one (#3890).
#[test]
fn the_tension_penalty_is_its_integral() {
    let mut rng = StdRng::seed_from_u64(0xC0FF_EEBE);
    let centers = Array2::from_shape_simple_fn((60, 3), || rng.random_range(-0.5..0.5));
    let zero = DuchonNullspaceOrder::Zero;
    let operators = build_duchon_collocation_operator_matrices(
        centers.view(),
        None,
        Some(1.0),
        2.0,
        zero,
        None,
        None,
        1,
    )
    .expect("the matrices");
    let penalty = closed_form_operator_penalty_in_total_basis(
        centers.view(),
        1,
        1,
        2,
        1.0,
        None,
        operators.kernel_nullspace_transform.as_ref(),
        operators.polynomial_block_cols,
        None,
        closed_form_diagonal_lag(centers.view(), 1, 1, 2, 1.0, None).expect("separate centers"),
    ) * operators.kernel_amplification.powi(2);
    assert_eq!(penalty.dim(), (60, 60));
    let norm = |matrix: &Array2<f64>| matrix.iter().map(|v| v * v).sum::<f64>().sqrt();
    let fine = quadrature_tension(centers.view(), [24, 16, 32]);
    let distance = norm(&(&fine - &quadrature_tension(centers.view(), [16, 12, 24])));
    assert!(distance < norm(&fine), "the rule is off by {distance}");
    let error = norm(&(&fine - &penalty));
    assert!(error <= distance, "the penalty is off by {error}, the rule by {distance}");
}

/// Centering takes out the constant, and the ridge keeps the first wave (#874).
#[test]
fn periodic_splines_wrap_around() {
    let x = array![0.0, 0.25, 0.5, 0.75, 1.0, 1.25];
    let centered = BSplineIdentifiability::WeightedSumToZero { weights: None };
    for (identifiability, double_penalty, columns) in
        [(BSplineIdentifiability::None, false, 7), (centered, true, 6)]
    {
        let spec = BSplineBasisSpec {
            degree: 3,
            penalty_order: 2,
            knotspec: BSplineKnotSpec::PeriodicUniform {
                data_range: (0.0, 1.0),
                num_basis: 7,
                adaptive: false,
            },
            double_penalty,
            identifiability,
            boundary_conditions: Default::default(),
            boundary: OneDimensionalBoundary::Open,
        };
        let basis = build_bspline_basis_1d(x.view(), &spec).expect("a basis");
        let design = basis.design.to_dense();
        assert_eq!(design.dim(), (6, columns));
        for column in design.columns() {
            assert_abs_diff_eq!(column[0], column[4], epsilon = 1e-12);
            assert_abs_diff_eq!(column[1], column[5], epsilon = 1e-12);
            assert!(!double_penalty || column.sum().abs() < 1e-10, "{column}");
        }
        assert_eq!(basis.active_penalties.len(), 1 + usize::from(double_penalty));
        for penalty in &basis.active_penalties {
            assert_eq!(penalty.matrix.dim(), (columns, columns));
        }
    }
}

/// Both refuse the first order at distance 0, where the kernel is infinite (#2475, #2489).
#[test]
fn wahba_sphere_kernel_simd_matches_scalar_within_documented_tolerance() {
    let cosines = [
        [-1.0, -0.999_999_999, -0.9, -0.5],
        [-0.123_456, -1e-6, 0.0, 1e-6],
        [0.123_456, 0.5, 0.7, 0.9],
        [0.999_9, 0.999_999_9, 1.0 - 1e-12, 1.0],
    ];
    let kind = SphereWahbaKernel::Sobolev;
    let mut refused = Vec::new();
    for m in 1..=4 {
        for cosines in cosines {
            let [u, v] = [cosines.map(|c| 0.5 * (1.0 - c)), cosines.map(|c| 0.5 * (1.0 + c))];
            let (wide_u, wide_v) = (wide::f64x4::from(u), wide::f64x4::from(v));
            let lanes: [f64; 4] = wahba_sphere_kernel_simd_kind(wide_u, wide_v, m, kind).into();
            for i in 0..4 {
                let pair = super::sphere_half_angle::HalfAngleSeparation { u: u[i], v: v[i] };
                let what = format!("order {m}, cosine {}", cosines[i]);
                match wahba_sphere_kernel_kind(pair, m, kind) {
                    Ok(value) => {
                        assert_near(lanes[i], value, 1e-11, &what);
                        assert!((lanes[i] - value).abs() < 1e-11, "{what}");
                    }
                    Err(_) => {
                        assert!(!lanes[i].is_finite(), "{what}");
                        refused.push((m, cosines[i]));
                    }
                }
            }
        }
    }
    assert_eq!(refused, [(1, 1.0)]);
}

/// A design goes in chunks of rows from the first size that is above the limit for a matrix.
#[test]
fn designs_above_the_memory_limit_are_streamed() {
    use gam_runtime::resource::{ResourcePolicy, byte_balanced_row_chunk};
    let limit = ResourcePolicy::default_library().max_single_materialization_bytes;
    let rows = limit / (200 * 8);
    assert!(rows > 0);
    assert_eq!(auto_streaming_chunk_size_for_dense(100, 10), None);
    assert_eq!(auto_streaming_chunk_size_for_dense(rows, 200), None);
    let chunk = byte_balanced_row_chunk(200, rows + 1);
    assert_eq!(auto_streaming_chunk_size_for_dense(rows + 1, 200), Some(chunk));
}
