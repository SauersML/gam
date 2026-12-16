// Kernels of the Matérn and Duchon splines, their derivatives and the penalties made of them.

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
    let off = OperatorPenaltySpec::Disabled;
    let spec = DuchonOperatorPenaltySpec {
        mass: off.clone(),
        tension: OperatorPenaltySpec::Active { initial_log_lambda: 0.0, prior: None },
        stiffness: off,
    };
    let penalties = duchon_operator_penalty_candidates(
        centers.view(),
        centers.view(),
        &spec,
        Some(1.0),
        2.0,
        DuchonNullspaceOrder::Zero,
        false,
        None,
        None,
        &mut BasisWorkspace::default(),
    )
    .expect("the penalty");
    let [tension] = penalties.as_slice() else { panic!("one penalty") };
    let penalty = tension.normalization_scale * tension.matrix.dense();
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
