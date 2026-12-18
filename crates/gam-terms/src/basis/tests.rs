//! Kernels of the Matérn, Duchon and thin-plate splines, their derivatives and the penalties made
//! of them, and what the splines of one variable leave free.

use super::*;
use approx::assert_abs_diff_eq;
use ndarray::array;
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
    fn kernel(self) -> BlendedKernel {
        BlendedKernel::new(self.length_scale, self.p, self.s, self.d).expect("the kernel")
    }

    fn value(self, r: f64) -> f64 {
        self.kernel().value(r).expect("the value")
    }

    fn jets(self, r: f64) -> DuchonRadialJets {
        self.kernel().jets(r).expect("the jets")
    }
}

/// `φ, q, t` at a part of the length scale: the sums of the kernel's parts with 150 digits,
/// `NAN` where they have no finite limit at the center. With `2p < d` the library takes the constant
/// `φ(0)` off the value, which no constrained basis sees, and the table has no value either.
#[test]
fn duchon_radial_jets_are_exact_near_a_center() {
    const NAN: f64 = f64::NAN;
    let table = [
        (2, 3, 4, 0.0, [-0.005748286044745337, -0.00041320539936482874, 9.531843122602739e-05]),
        (2, 3, 4, 2e-05, [-0.005748286044805045, -0.0004132053993510552, 9.531843111424388e-05]),
        (2, 3, 4, 0.01, [-0.005748300971728196, -0.00041320195623454443, 9.530529440447455e-05]),
        (2, 3, 4, 1.0, [-0.005892060568059317, -0.0003841419316172705, 7.074811454170126e-05]),
        (2, 1, 4, 0.0, [-0.004148983335452923, NAN, NAN]),
        (2, 1, 4, 2e-05, [-0.004148983341028232, -0.037000310896423284, 10956010.333291305]),
        (2, 1, 4, 0.01, [-0.00414966632575356, -0.017323240082455726, 43.81992350930026]),
        (2, 1, 4, 1.0, [-0.00579841029079546, -0.003162206243580502, 0.0035501969762682145]),
        (3, 2, 2, 0.0, [-0.015622868202767405, -0.07223509283561871, -0.020286159188225482]),
        (3, 2, 2, 2e-05, [-0.015622868213205377, -0.07223509283855006, -0.020286159188398566]),
        (3, 2, 2, 0.01, [-0.015625477708732977, -0.07223582567390095, -0.020286202457367605]),
        (3, 2, 2, 1.0, [-0.04305038216954997, -0.07963632973733147, -0.020679033245287155]),
        (2, 1, 3, 0.0, [-0.04887051471315511, -0.02254695027135184, NAN]),
        (2, 1, 3, 2e-05, [-0.04887051471641313, -0.02254678117012668, 585.1222259183063]),
        (2, 1, 3, 0.01, [-0.048871327189527976, -0.022462624208412926, 1.1640350239640704]),
        (2, 1, 3, 1.0, [-0.05532731442729641, -0.015946931388643528, 0.007036154670879874]),
        (2, 3, 1, 0.0, [0.5066620699945067, 0.3005410202636718, 0.027731582031249997]),
        (2, 3, 1, 2e-05, [0.5066620700379348, 0.30054102026767904, 0.02773158203088024]),
        (2, 3, 1, 0.01, [0.5066729270569588, 0.30054202206540304, 0.027731489593629796]),
        (2, 3, 1, 1.0, [0.6170227253607924, 0.3104007493024794, 0.026875456701006894]),
        (1, 9, 3, 0.0, [NAN, -3.0336126328967637e-05, 1.937894681648186e-06]),
        (1, 9, 3, 2e-05, [NAN, -3.0336126328687615e-05, 1.9378946816230183e-06]),
        (1, 9, 3, 0.01, [NAN, -3.0336056322635912e-05, 1.9378883897959296e-06]),
        (1, 9, 3, 1.0, [NAN, -2.9647265221081245e-05, 1.8763094408321625e-06]),
        (1, 9, 16, 2e-05, [NAN, -1.8010195714636004e-15, 2.4354305652302247e-14]),
        (1, 9, 16, 0.01, [NAN, -1.8005971980314034e-15, 1.058434397529888e-14]),
        (1, 9, 16, 1.0, [NAN, -1.129644484904836e-15, 1.0097778469111175e-15]),
    ];
    for (p, s, d, part, exact) in table {
        let kernel = Hybrid { p, s, d, length_scale: 0.85 };
        let r = part * kernel.length_scale;
        let jets = kernel.jets(r);
        let got = [jets.phi, jets.q, jets.t, kernel.value(r)];
        let exact = exact.into_iter().chain([exact[0]]);
        for (order, (got, exact)) in got.into_iter().zip(exact).enumerate() {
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
        let kernel = Hybrid { p, s, d, length_scale: 0.85 }.kernel();
        let at = |r: f64| kernel.psi_triplet(r).expect("the kernel and its slopes");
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
    }
}

#[test]
fn duchon_radial_jets_have_their_limits_at_a_center() {
    let kernel = Hybrid { p: 2, s: 4, d: 4, length_scale: 0.85 };
    assert_near(kernel.jets(0.0).t, kernel.jets(0.85e-4).t, 1e-2, "t");
}

/// A single Matérn part in 16 dimensions is not a kernel of a spline, and goes as `r⁻¹⁴`. Its
/// jets were once 0, from a factor `1 / Γ(0)`.
#[test]
fn duchon_radial_jets_near_a_center_in_16_dimensions() {
    let single = Hybrid { p: 0, s: 1, d: 16, length_scale: 1.0 };
    for kernel in [single, Hybrid { p: 2, s: 4, ..single }] {
        let r = 1e-5;
        let jets = kernel.jets(r);
        for value in [jets.phi, jets.q, jets.t] {
            assert!(value.is_finite() && value != 0.0, "{value}");
        }
        assert_near(jets.phi_rr, jets.q + r * r * jets.t, 1e-10, "φ''");
    }
    let [below, floor] =
        [0.25, 1.0].map(|part| single.jets(part * DUCHON_DERIVATIVE_R_FLOOR_REL));
    assert_near(below.q, floor.q, 1e-12, "q");
    assert_near(below.t, floor.t, 1e-12, "t");
}

#[test]
fn radial_triplets_are_derivatives() {
    let matern = |r| {
        let ladder = MaternLadder::new(r, 0.9, MaternNu::FiveHalves, 0.0).expect("the ladder");
        (ladder.rung(0, 0), ladder.rung(1, 1), ladder.rung(1, 2) + ladder.rung(2, 2))
    };
    let duchon = |p, s, d, length_scale| {
        move |r| {
            let jets = Hybrid { p, s, d, length_scale }.jets(r);
            (jets.phi, jets.phi_r, jets.phi_rr)
        }
    };
    let scale_free = |r| {
        let kernel = PolyharmonicBlockCoeff::new(1.0, 3);
        let [value, first, second] = kernel.derivatives(r).expect("the derivatives");
        (value, first, second)
    };
    let kernels: [(f64, &dyn Fn(f64) -> (f64, f64, f64)); 4] = [
        (0.37, &matern),
        (0.42, &duchon(2, 3, 4, 1.1)),
        // This one is an integral over Bessel functions.
        (2.0, &duchon(1, 4, 10, 1.0)),
        (0.73, &scale_free),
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
        let ladder = MaternLadder::new(1.0, 1.0, nu, 0.0).expect("the ladder");
        for (got, expected) in [
            (ladder.rung(0, 0), expected[0]),
            (ladder.rung(1, 2), expected[1]),
            (ladder.rung(1, 2) + ladder.rung(2, 2), expected[2]),
        ] {
            assert!((got - expected).abs() < 1e-14, "{nu:?}: {got} is not {expected}");
        }
        // The limit of φ'(r)/r at a center.
        let limit = MaternLadder::new(0.0, 1.7, nu, 0.0).expect("the ladder").rung(1, 2);
        assert!((limit - ratio[0] / (1.7 * 1.7)).abs() < 1e-12, "{nu:?}: {limit}");
    }
    let ladder = MaternLadder::new(0.0, 1.7, MaternNu::ThreeHalves, 0.0).expect("the ladder");
    assert!((ladder.rung(1, 2) + 3.0 / (1.7 * 1.7)).abs() < 1e-12);
}

#[test]
fn matern_kernels_vanish_far_away() {
    let (r, nu) = (1e308, MaternNu::NineHalves);
    assert_eq!(matern_kernel_from_distance(r, 1.0, nu).expect("the kernel"), 0.0);
    let ladder = MaternLadder::new(r, 1.0, nu, 0.0).expect("the ladder");
    for order in 0..4 {
        assert!((0..6).all(|k| ladder.rung(k, order) == 0.0));
    }
}

/// `exp(−r)` has a cusp at a center, where `φ'(r)/r` has no limit. It was once the value at a
/// distance of 1e-12 (#2469).
#[test]
fn the_roughest_matern_kernel_has_no_ratio_at_a_center() {
    let (scale, nu) = (1.3, MaternNu::Half);
    for r in [1e-3_f64, 1e-13, 1e-200] {
        let ratio = MaternLadder::new(r, scale, nu, 0.0).expect("the ladder").rung(1, 2);
        assert_near(ratio, -(-r / scale).exp() / (scale * r), 1e-12, r);
    }
    let ladder = MaternLadder::new(0.0, scale, nu, 0.0).expect("the ladder");
    assert_eq!(ladder.rung(1, 2), f64::NEG_INFINITY);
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
    for (got, expected) in [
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
        assert!(kernel.kernel().coefficients.a[d / 2 + j] != 0.0);
        let jets = kernel.jets(0.0);
        let got = if j == 1 { jets.phi_rr } else { 3.0 * jets.t };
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

/// A design goes in chunks of rows from the first size that is above the limit for a matrix.
#[test]
fn designs_above_the_memory_limit_are_streamed() {
    use gam_runtime::resource::{MemoryGovernor, byte_balanced_row_chunk};
    let limit = MemoryGovernor::global().single_materialization_cap_bytes();
    let rows = limit / (200 * 8);
    assert!(rows > 0);
    assert_eq!(auto_streaming_chunk_size_for_dense(100, 10), None);
    assert_eq!(auto_streaming_chunk_size_for_dense(rows, 200), None);
    let chunk = byte_balanced_row_chunk(200, rows + 1);
    assert_eq!(auto_streaming_chunk_size_for_dense(rows + 1, 200), Some(chunk));
}

/// `r³` on a line, `r²·ln r` in the plane and `−r` in space. In more dimensions the order is the
/// smallest with a finite kernel at a center, `r` in odd dimensions and `r²·ln r` in even ones.
#[test]
fn a_thin_plate_has_the_kernel_of_its_dimension() {
    let at = |dimension: usize, r: f64| {
        ThinPlateOrder::full(dimension).kernel().eval(r * r).expect("the kernel")
    };
    for (dimension, value) in [(1, 8.0), (2, 4.0 * 2.0_f64.ln()), (3, -2.0)] {
        assert_near(at(dimension, 2.0), value, 1e-14, format_args!("{dimension} dimensions"));
    }
    for dimension in 1..=19 {
        let doubled = if dimension > 1 && dimension % 2 == 1 { 2.0 } else { 8.0 };
        let near = at(dimension, 2.0);
        assert!(near != 0.0);
        assert_near(at(dimension, 4.0), doubled * near, 1e-12, format_args!("{dimension}, r = 4"));
        assert_eq!(at(dimension, 0.0), 0.0);
    }
}

/// The bend penalty leaves the constant and the line free, or the constant and the first wave on a
/// circle, less the constant in a centered smooth. A second penalty takes exactly these, so the
/// data can shrink the whole smooth to zero (#1266, #1476). Without it, an uncentered smooth has
/// the constant of the intercept and isn't fitted (#2783). An end without a slope leaves no line.
#[test]
fn a_double_penalty_leaves_no_function_free() {
    let x = Array1::linspace(0.0, 1.0, 64);
    let centered = BSplineIdentifiability::WeightedSumToZero { weights: None };
    let circle = OneDimensionalBoundary::Cyclic { start: 0.0, end: 1.0 };
    let line = OneDimensionalBoundary::Open;
    let (open, flat) =
        (BSplineEndpointBoundaryCondition::Free, BSplineEndpointBoundaryCondition::Clamped);
    for (identifiability, boundary, left, num_internal_knots, free) in [
        (centered.clone(), line.clone(), open, 4, 1),
        (centered.clone(), line.clone(), open, 16, 1),
        (BSplineIdentifiability::None, line.clone(), open, 6, 2),
        (BSplineIdentifiability::None, line, flat, 5, 1),
        (centered, circle.clone(), open, 8, 2),
        (BSplineIdentifiability::None, circle, open, 8, 3),
    ] {
        let case =
            format!("{identifiability:?}, {boundary:?}, {left:?}, {num_internal_knots} knots");
        let spec = BSplineBasisSpec {
            degree: 3,
            penalty_order: 2,
            knotspec: BSplineKnotSpec::Generate { data_range: (0.0, 1.0), num_internal_knots },
            double_penalty: true,
            identifiability,
            boundary,
            boundary_conditions: BSplineBoundaryConditions { left, right: open },
        };
        let built = build_bspline_basis_1d(x.view(), &spec).expect("a basis");
        let [bend, ridge] = &built.active_penalties[..] else {
            panic!("{case}: {} penalties", built.active_penalties.len());
        };
        assert_eq!(bend.info.source, PenaltySource::Primary, "{case}");
        assert_eq!(ridge.info.source, PenaltySource::DoublePenaltyNullspace, "{case}");
        let columns = built.design.ncols();
        let ranks = (bend.info.effective_rank, ridge.info.effective_rank);
        assert_eq!(ranks, (columns - free, free), "{case}");
        let rank = |penalty: &Array2<f64>| analyze_penalty_block(penalty).expect("a rank").rank;
        assert_eq!(rank(&ridge.matrix), free, "{case}");
        assert_eq!(rank(&(&bend.matrix + &ridge.matrix)), columns, "{case}");
    }
}

#[test]
fn a_centered_smooth_has_no_weighted_mean() {
    let x = Array1::linspace(0.0, 1.0, 30);
    let weights = Array1::from_shape_fn(30, |row| 1.0 + 0.1 * row as f64);
    let spec = BSplineBasisSpec {
        degree: 3,
        penalty_order: 2,
        knotspec: BSplineKnotSpec::Generate { data_range: (0.0, 1.0), num_internal_knots: 4 },
        double_penalty: false,
        identifiability: BSplineIdentifiability::WeightedSumToZero {
            weights: Some(weights.clone()),
        },
        boundary: OneDimensionalBoundary::Open,
        boundary_conditions: BSplineBoundaryConditions::default(),
    };
    let design = build_bspline_basis_1d(x.view(), &spec).expect("a basis").design.to_dense();
    for column in design.columns() {
        assert!(column.dot(&weights).abs() < 1e-8, "{column}");
    }
}

/// With a length scale the kernel is a sum over the parts of `1/(ρ^{2p}(κ² + ρ²)^s)`, which exist
/// for whole `s` alone. A half was once taken for 0. Without a length scale it is a power of its
/// own.
#[test]
fn a_duchon_spline_with_a_length_scale_needs_a_whole_power_3541() {
    for (dimension, power) in [(1, 0.5), (2, 1.5), (2, 0.5), (4, 1.5)] {
        let data = Array2::from_shape_fn((12, dimension), |(i, a)| {
            ((i * (a + 3) + a) % 12) as f64 / 12.0 + 0.01 * i as f64
        });
        let mut spec = DuchonBasisSpec {
            radial_reparam: None,
            center_strategy: CenterStrategy::FarthestPoint { num_centers: 8 },
            length_scale: Some(MaternLengthScale::fixed(1.0)),
            power,
            nullspace_order: DuchonNullspaceOrder::Linear,
            identifiability: SpatialIdentifiability::None,
            aniso_log_scales: None,
            operator_penalties: DuchonOperatorPenaltySpec::all_disabled(),
            periodic: None,
            boundary: OneDimensionalBoundary::Open,
        };
        let refused = build_duchon_basis(data.view(), &spec).err().expect("a refusal").to_string();
        let reason = "requires a non-negative integer spectral power s";
        assert!(refused.contains(reason), "{dimension}, {power}: {refused}");
        spec.length_scale = None;
        // The power on its own exists below half the dimension.
        if 2.0 * power < dimension as f64 {
            build_duchon_basis(data.view(), &spec).expect("a spline without a length scale");
        }
    }
}

/// A fit drops the centers that its data can't tell apart. A prediction keeps the centers of the
/// fit, though its rows may lie on one point (#1090).
#[test]
fn a_fitted_matern_smooth_keeps_its_centers_in_a_prediction() {
    let centers = array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    let centered = MaternIdentifiability::CenterSumToZero;
    let transform = matern_identifiability_transform(centers.view(), &centered)
        .expect("a transform")
        .expect("one that centers");
    let columns = transform.ncols();
    let mut spec = MaternBasisSpec {
        periodic: None,
        center_strategy: CenterStrategy::UserProvided(centers.clone()),
        length_scale: MaternLengthScale::fixed(1.1),
        nu: MaternNu::ThreeHalves,
        include_intercept: false,
        identifiability: MaternIdentifiability::FrozenTransform { transform },
        aniso_log_scales: None,
    };
    let one_point = Array2::from_shape_fn((80, 2), |(row, _)| 0.5 + 1e-6 * row as f64 / 79.0);
    let built = build_matern_basis(one_point.view(), &spec).expect("the basis of the fit");
    assert_eq!(built.design.ncols(), columns);
    let BasisMetadata::Matern { centers: kept, .. } = &built.metadata else {
        panic!("{:?}", built.metadata);
    };
    assert_eq!(kept.nrows(), centers.nrows());

    // A fit on data so far away that the kernel is 0 has nothing to estimate, and says so.
    spec.identifiability = MaternIdentifiability::None;
    let far = one_point.mapv(|v| 1e6 * v);
    let refused = build_matern_basis(far.view(), &spec).err().expect("a refusal").to_string();
    assert!(refused.contains("numerical rank 0"), "{refused}");
}
