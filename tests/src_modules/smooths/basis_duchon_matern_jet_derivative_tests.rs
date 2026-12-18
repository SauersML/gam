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

/// `φ, q, t, t', t''` at a part of the length scale: the sums of the kernel's parts with 150 digits,
/// `NAN` where they have no finite limit at the center. With `2p < d` the library takes the constant
/// `φ(0)` off the value, which no constrained basis sees, and the table has no value either.
#[test]
fn duchon_radial_jets_are_exact_near_a_center() {
    const NAN: f64 = f64::NAN;
    let table = [
        (2, 3, 4, 0.0, [-0.005748286044745337, -0.00041320539936482874, 9.531843122602739e-05, NAN, NAN]),
        (2, 3, 4, 2e-05, [-0.005748286044805045, -0.0004132053993510552, 9.531843111424388e-05, -1.2590304843091547e-08, -0.0006746418550658351]),
        (2, 3, 4, 0.01, [-0.005748300971728196, -0.00041320195623454443, 9.530529440447455e-05, -2.810692462361824e-06, -0.0002647161667392774]),
        (2, 3, 4, 1.0, [-0.005892060568059317, -0.0003841419316172705, 7.074811454170126e-05, -3.477707823178864e-05, 5.756958741153179e-06]),
        (2, 1, 4, 0.0, [-0.004148983335452923, NAN, NAN, NAN, NAN]),
        (2, 1, 4, 2e-05, [-0.004148983341028232, -0.037000310896423284, 10956010.333291305, -1288942393127.422, 2.274604223216586e+17]),
        (2, 1, 4, 0.01, [-0.00414966632575356, -0.017323240082455726, 43.81992350930026, -10311.453222060147, 3639356.647233003]),
        (2, 1, 4, 1.0, [-0.00579841029079546, -0.003162206243580502, 0.0035501969762682145, -0.009586260419964975, 0.03533455139214573]),
        (3, 2, 2, 0.0, [-0.015622868202767405, -0.07223509283561871, -0.020286159188225482, 0.0, -0.0011978067331655665]),
        (3, 2, 2, 2e-05, [-0.015622868213205377, -0.07223509283855006, -0.020286159188398566, -2.0362714451620034e-08, -0.0011978067310734694]),
        (3, 2, 2, 0.01, [-0.015625477708732977, -0.07223582567390095, -0.020286202457367605, -1.0180623817815923e-05, -0.0011975628528396631]),
        (3, 2, 2, 1.0, [-0.04305038216954997, -0.07963632973733147, -0.020679033245287155, -0.0008593466048336265, -0.0007670980495096838]),
        (2, 1, 3, 0.0, [-0.04887051471315511, -0.02254695027135184, NAN, NAN, NAN]),
        (2, 1, 3, 2e-05, [-0.04887051471641313, -0.02254678117012668, 585.1222259183063, -34419321.60062394, 4049331953284.533]),
        (2, 1, 3, 0.01, [-0.048871327189527976, -0.022462624208412926, 1.1640350239640704, -137.67500225130738, 32394.654398922514]),
        (2, 1, 3, 1.0, [-0.05532731442729641, -0.015946931388643528, 0.007036154670879874, -0.012285145092887136, 0.03166798237319731]),
        (2, 3, 1, 0.0, [0.5066620699945067, 0.3005410202636718, 0.027731582031249997, 0.0, -0.0025588541666666663]),
        (2, 3, 1, 2e-05, [0.5066620700379348, 0.30054102026767904, 0.02773158203088024, -4.350052082960475e-08, -0.002558854166008684]),
        (2, 3, 1, 0.01, [0.5066729270569588, 0.30054202206540304, 0.027731489593629796, -2.1749796598850144e-05, -0.0025586907312898036]),
        (2, 3, 1, 1.0, [0.6170227253607924, 0.3104007493024794, 0.026875456701006894, -0.001882374658127467, -0.0016790664398410008]),
        (1, 9, 3, 0.0, [NAN, -3.0336126328967637e-05, 1.937894681648186e-06, 0.0, -1.7416929687216877e-07]),
        (1, 9, 3, 2e-05, [NAN, -3.0336126328687615e-05, 1.9378946816230183e-06, -2.9608780467756935e-12, -1.7416929686313776e-07]),
        (1, 9, 3, 0.01, [NAN, -3.0336056322635912e-05, 1.9378883897959296e-06, -1.4804326264733839e-09, -1.7416703913301963e-07]),
        (1, 9, 3, 1.0, [NAN, -2.9647265221081245e-05, 1.8763094408321625e-06, -1.418287738724989e-07, -1.526497957509236e-07]),
        (1, 9, 16, 2e-05, [NAN, -1.8010195714636004e-15, 2.4354305652302247e-14, -1.3034042627365297e-10, 7.667083928772384e-06]),
        (1, 9, 16, 0.01, [NAN, -1.8005971980314034e-15, 1.058434397529888e-14, -2.606190188962452e-13, 3.067423036571903e-11]),
        (1, 9, 16, 1.0, [NAN, -1.129644484904836e-15, 1.0097778469111175e-15, -1.627989124230774e-15, 3.163257783526846e-15]),
    ];
    for (p, s, d, part, exact) in table {
        let kernel = Hybrid { p, s, d, length_scale: 0.85 };
        let r = part * kernel.length_scale;
        let jets = kernel.jets(r);
        let got = [jets.phi, jets.q, jets.t, jets.t_r, jets.t_rr, kernel.value(r)];
        for (order, (got, exact)) in got.into_iter().zip(exact.into_iter().chain([exact[0]])).enumerate() {
            if !exact.is_nan() {
                assert_near(got, exact, 1e-12, format_args!("({p}, {s}, {d}) at {part}, {order}"));
            }
        }
    }
}

/// The slope in the length scale reads the kernel's radial derivatives, which are infinite at the
/// center of a kernel this rough. The slope itself is finite there and is the limit from outside.
#[test]
fn the_length_scale_slope_of_a_rough_kernel_has_its_limit_at_a_center() {
    for (p, s, d) in [(2, 1, 4), (2, 0, 2), (2, 1, 3), (2, 1, 2), (3, 2, 4)] {
        let kernel = Hybrid { p, s, d, length_scale: 0.85 };
        let coefficients = kernel.coefficients();
        let at = |r: f64| {
            duchon_partial_fraction_kernel_psi_triplet(r, 0.85, p, s, d, &coefficients)
                .expect("the kernel and its slopes")
        };
        let ((value, first, second), beside) = (at(0.0), at(1e-7));
        for (order, (center, near)) in
            [(value, beside.0), (first, beside.1), (second, beside.2)].into_iter().enumerate()
        {
            assert!(
                (center - near).abs() < 1e-6,
                "({p}, {s}, {d}), order {order}: {center:e} at the center, {near:e} beside it"
            );
        }
    }
}

/// `q = φ'/r` and `t = q'/r`.
#[test]
fn duchon_radial_jets_are_derivatives() {
    let kernel = Hybrid { p: 2, s: 3, d: 4, length_scale: 0.85 };
    for r in [0.5, 1.0, 2.0] {
        let jets = kernel.jets(r);
        let t = slope(|h| kernel.jets(r + h).q, 1e-2 * r) / r;
        assert_near(jets.t, t, 1e-7, format_args!("t at {r}"));
        let t_r = slope(|h| kernel.jets(r + h).t, 1e-2 * r);
        assert_near(jets.t_r, t_r, 1e-7, format_args!("t' at {r}"));
        let t_rr = slope(|h| kernel.jets(r + h).t_r, 1e-2 * r);
        assert_near(jets.t_rr, t_rr, 1e-6, format_args!("t'' at {r}"));
    }
}

#[test]
fn duchon_radial_jets_have_their_limits_at_a_center() {
    let kernel = |s| Hybrid { p: 2, s, d: 4, length_scale: 0.85 };
    let smooth = kernel(4);
    assert_near(smooth.jets(0.0).t, smooth.jets(0.85e-4).t, 1e-2, "t");
    let smoother = kernel(5);
    let coefficients = smoother.coefficients();
    let sixth = super::duchon_psi_derivatives::duchon_phi_even_derivative_collision_psi_triplet(
        0.85,
        2,
        5,
        4,
        &coefficients,
        3,
    );
    let jets = smoother.jets(0.0);
    assert!(jets.t_r.abs() < 1e-12, "t' is {}", jets.t_r);
    assert!((jets.t_rr - sixth.expect("the limit").0 / 15.0).abs() < 1e-12, "t'' is {}", jets.t_rr);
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
            // `d1` leaves out the decay to the nearest center.
            (matrices.d1[[1, 0]] * (-matrices.decay).exp(), expected[1]),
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
    let got = matern_operator_psi_triplet(1.0, 1.0, MaternNu::NineHalves, 1).expect("φ_ψψ").2;
    assert!((got - expected).abs() < 1e-14, "{got} is not {expected}");
}

#[test]
fn matern_kernels_vanish_far_away() {
    let (r, nu) = (1e308, MaternNu::NineHalves);
    assert_eq!(matern_kernel_from_distance(r, 1.0, nu).expect("the kernel"), 0.0);
    let t = matern_operator_psi_triplet(r, 1.0, nu, 3).expect("the operators");
    assert_eq!([t.0, t.1, t.2, t.3, t.4, t.5, t.6, t.7, t.8], [0.0; 9]);
}

/// `(1 + a + a²/3)·e^{−a} − 1 = −a²/6 + a⁴/24 − a⁵/45 + …`, and `exp(−a) − 1` has all its powers.
#[test]
fn a_long_matern_kernel_keeps_its_distance_from_one() {
    for a in [1e-9_f64, 1e-6, 1e-4] {
        let value = |nu: MaternNu, root: f64| {
            matern_kernel_value(a, root, nu, true).expect("the kernel less one")
        };
        let smooth = -a * a / 6.0 * (1.0 - a * a / 4.0);
        let got = value(MaternNu::FiveHalves, 5.0_f64.sqrt());
        assert!((got - smooth).abs() <= 1e-11 * smooth.abs(), "{a}: {got} is not {smooth}");
        let rough = (-a).exp_m1();
        let got = value(MaternNu::Half, 1.0);
        assert!((got - rough).abs() <= 2e-15 * rough.abs(), "{a}: {got} is not {rough}");
    }
    let every = [
        MaternNu::Half,
        MaternNu::ThreeHalves,
        MaternNu::FiveHalves,
        MaternNu::SevenHalves,
        MaternNu::NineHalves,
    ];
    for (nu, r) in every.into_iter().flat_map(|nu| [0.0, 0.1, 0.3, 0.6, 1.0, 4.0].map(|r| (nu, r))) {
        let value = matern_kernel_from_distance(r, 1.0, nu).expect("the kernel");
        let less_one = matern_kernel_value(r, 1.0, nu, true).expect("the kernel less one");
        assert!((value - 1.0 - less_one).abs() < 2e-15, "{nu:?} at {r}: {less_one}");
        assert_eq!(matern_kernel_value(r, 1.0, nu, false).expect("the kernel"), value);
    }
}

/// `ℓ²·K(ℓ)Z` has a limit as the length scale grows. Values rounded beside `1` miss it by `ε·ℓ²`,
/// a part in a hundred here (#2668).
#[test]
fn the_columns_of_a_very_long_matern_smooth_are_exact() {
    let data = Array2::from_shape_fn((40, 1), |(row, _)| row as f64 / 39.0);
    let centers = data.slice(s![..;8, ..]).to_owned();
    let chart =
        matern_identifiability_transform(centers.view(), &MaternIdentifiability::CenterSumToZero)
            .expect("the chart")
            .expect("coefficients that sum to zero");
    assert!(sums_to_zero(Some(chart.view())));
    assert!(!sums_to_zero(Some(Array2::eye(5).view())));
    let columns = |length_scale: f64| {
        // A frozen chart keeps every center, however alike they are at this length scale.
        let spec = MaternBasisSpec {
            periodic: None,
            center_strategy: CenterStrategy::UserProvided(centers.clone()),
            length_scale: MaternLengthScale::fixed(length_scale),
            nu: MaternNu::FiveHalves,
            include_intercept: false,
            identifiability: MaternIdentifiability::FrozenTransform { transform: chart.clone() },
            aniso_log_scales: None,
        };
        let built = build_matern_basis(data.view(), &spec).expect("the smooth");
        built.design.to_dense() * (length_scale * length_scale)
    };
    let (long, longer) = (columns(1e6), columns(1e7));
    let largest = long.iter().fold(0.0_f64, |most, value| most.max(value.abs()));
    let apart = (&long - &longer).iter().fold(0.0_f64, |most, value| most.max(value.abs()));
    assert!(apart < 1e-9 * largest, "{apart} of {largest}");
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
    let duchon = build_duchon_collocation_operator_matriceswithworkspace(
        centers.view(),
        centers.view(),
        None,
        Some(0.8),
        3.0,
        DuchonNullspaceOrder::Linear,
        None,
        None,
        2,
        None,
        &mut BasisWorkspace::default(),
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
        identifiability: MaternIdentifiability::CenterSumToZero,
        aniso_log_scales: Some(vec![0.1, -0.1]),
    };
    let width = build_matern_basis(data.view(), &spec).expect("a basis").design.ncols();
    let derivatives = build_matern_basis_log_kappa_aniso_derivatives(data.view(), &spec)
        .expect("the derivatives");
    assert_eq!(derivatives.penalties_cross_pairs, vec![(0, 1)]);
    let mixed = derivatives.penalties_cross_provider.as_ref().expect("a source").evaluate(0, 1);
    let mixed = mixed.expect("the mixed derivatives");
    assert!(!mixed.is_empty() && mixed.iter().all(|penalty| penalty.matrix.dim() == (width, width)));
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
        (aniso_distance_with_scales(&x, &center, &aniso_axis_scales(&eta)), 5.0_f64.sqrt()),
        (aniso_distance_with_scales(&x, &center, &[1.0; 3]), 5.0_f64.sqrt()),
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

/// In even dimensions the terms with `r^{2j}` have logarithms that cancel (#2315).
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
        let got = super::duchon_psi_derivatives::duchon_phi_even_derivative_collision_psi_triplet(
            1.0,
            p,
            s,
            d,
            &coefficients,
            j,
        )
        .expect("a derivative")
        .0;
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
    let on = OperatorPenaltySpec::Active { initial_log_lambda: 0.0, prior: None };
    let penalties = duchon_operator_penalty_candidates(
        centers.view(),
        centers.view(),
        &DuchonOperatorPenaltySpec { mass: off.clone(), tension: on, stiffness: off },
        Some(1.0),
        2.0,
        DuchonNullspaceOrder::Zero,
        false,
        None,
        None,
        &mut BasisWorkspace::default(),
    )
    .expect("the penalties");
    assert_eq!(penalties.len(), 1);
    let penalty = penalties[0].normalization_scale * penalties[0].matrix.dense();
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
