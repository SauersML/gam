use super::*;
use std::f64::consts::PI;

const ZETA3: f64 = 1.202_056_903_159_594_3;

fn spec(penalty_order: usize, lmax: Option<u16>) -> SphericalSplineBasisSpec {
    SphericalSplineBasisSpec {
        penalty_order,
        wahba_kernel: match lmax {
            Some(lmax) => SphereWahbaKernel::SobolevTruncated { lmax },
            None => SphereWahbaKernel::Sobolev,
        },
        ..Default::default()
    }
}

fn kernel(penalty_order: usize, lmax: Option<u16>) -> Kernel {
    Kernel::new(&spec(penalty_order, lmax)).expect("a kernel")
}

fn from_cosine(cos_gamma: f64) -> HalfAngle {
    HalfAngle { u: 0.5 * (1.0 - cos_gamma), v: 0.5 * (1.0 + cos_gamma) }
}

/// The first `degrees` terms of the sum that defines the kernel.
fn partial_sum(gamma: f64, m: i32, degrees: usize) -> f64 {
    let x = gamma.cos();
    let (mut before, mut p, mut sum) = (1.0, x, 0.0);
    for degree in 1..=degrees {
        let l = degree as f64;
        sum += (2.0 * l + 1.0) * p / (4.0 * PI * (l * (l + 1.0)).powi(m));
        (before, p) = (p, ((2.0 * l + 1.0) * x * p - l * before) / (l + 1.0));
    }
    sum
}

#[test]
fn a_kernel_is_its_sum_over_the_degrees() {
    // The tolerance is what the sum over so many degrees leaves out, or its rounding.
    for (m, lmax, degrees, tolerance) in [
        (2, None, 4_000, 6e-9),
        (3, None, 1_000, 1e-13),
        (4, None, 200, 1e-13),
        (1, Some(200), 200, 1e-12),
        (2, Some(20), 20, 1e-14),
        (3, Some(5), 5, 1e-14),
    ] {
        let kernel = kernel(m, lmax);
        for gamma in [0.0, 0.3, 0.6, 1.0, 0.5 * PI, 1.8, 2.4, 2.9, PI] {
            let half = 0.5 * gamma;
            let angle = HalfAngle { u: half.sin().powi(2), v: half.cos().powi(2) };
            let gap = kernel.derivative::<0>(angle) - partial_sum(gamma, m as i32, degrees);
            assert!(gap.abs() < tolerance, "m = {m}, lmax = {lmax:?}, γ = {gamma}: {gap:e}");
        }
    }
}

/// At the center, and the published formulas at `γ = π/6` in 40 digits.
#[test]
fn closed_forms_have_all_their_digits() {
    let (at_center, beside) = (HalfAngle { u: 0.0, v: 1.0 }, 15.0_f64.to_radians());
    let beside = HalfAngle { u: beside.sin().powi(2), v: beside.cos().powi(2) };
    for (m, angle, expected) in [
        (2, at_center, 1.0 / (4.0 * PI)),
        (3, at_center, (2.0 * ZETA3 - 2.0) / (4.0 * PI)),
        (2, beside, 0.059_239_237_216_339_744),
        (3, beside, 0.027_085_169_433_674_185),
    ] {
        let found = kernel(m, None).derivative::<0>(angle);
        assert!((found / expected - 1.0).abs() < 8e-15, "m = {m}: {found:e}, not {expected:e}");
    }
}

/// `dK/d(cos γ)` in 40 digits by `mpmath`, for the closed forms and for the first 64 degrees at
/// `m = 2`. Both ends of the interval are in it.
#[test]
fn slopes_have_all_their_digits() {
    for (m, lmax, cos_gamma, expected) in [
        (2, None, -1.0, 0.039788735772973834),
        (2, None, -0.9999999999, 0.039788735773968552),
        (2, None, -0.999, 0.039798686273888954),
        (2, None, -0.5, 0.045786023869621704),
        (2, None, 0.0, 0.055158900038162898),
        (2, None, 0.5, 0.073545200050883864),
        (2, None, 0.999, 0.30258159039406385),
        (2, None, 0.99999999, 0.76051505250115565),
        (3, None, -1.0, 0.025661111176813525),
        (3, None, -0.9999999999, 0.025661111177101862),
        (3, None, -0.999, 0.02566399516138079),
        (3, None, -0.5, 0.027281025216225471),
        (3, None, 0.0, 0.029407564933744697),
        (3, None, 0.5, 0.032525947199281328),
        (3, None, 0.999, 0.039718052462181445),
        (3, None, 0.99999999, 0.03978873392142211),
        (2, Some(64), -1.0, 0.039176601376466544),
        (2, Some(64), -0.9999999999, 0.039176601442087355),
        (2, Some(64), -0.9999, 0.039239990051586801),
        (2, Some(64), 0.0, 0.055157001437210544),
        (2, Some(64), 0.5, 0.073546528978107252),
        (2, Some(64), 0.9999, 0.33421830105231071),
        (2, Some(64), 0.9999999999, 0.338330237845485),
        (2, Some(64), 1.0, 0.33833024203025926),
    ] {
        let found = -0.5 * kernel(m, lmax).derivative::<1>(from_cosine(cos_gamma));
        let gap = (found / expected - 1.0).abs();
        assert!(gap < 1e-13, "m = {m}, lmax = {lmax:?}, cos γ = {cos_gamma}: {gap:e}");
    }
}

/// Close to a center `4π K'(u)` is `ln u` at `m = 2` and `−1` at `m = 3`, up to terms of the size
/// `u ln u`. A sum over finitely many degrees stops growing with `ln u`.
#[test]
fn a_slope_is_exact_up_to_the_center() {
    let slope = |m, u| 4.0 * PI * kernel(m, None).derivative::<1>(HalfAngle { u, v: 1.0 - u });
    for u in [1e-10_f64, 5e-11, 1e-11, 1e-16, 1e-30, 1e-300] {
        for (m, expected) in [(2, u.ln()), (3, -1.0)] {
            let gap = (slope(m, u) / expected - 1.0).abs();
            assert!(gap < 13.0 * u + 1e-12, "m = {m}, u = {u:e}: off by {gap:e}");
        }
    }
    assert_eq!(slope(3, 0.0), -1.0);
}

/// Between two places on a meridian `u = sin²(Δφ/2)`. The sines and cosines are off by `ε`, which
/// is `ε/γ` of the distance.
#[test]
fn the_angle_between_neighbors_keeps_its_digits() {
    let place = |lat: f64, lon: f64| Place::new(lat.to_radians(), lon.to_radians());
    for offset in [1e-2_f64, 1e-4, 1e-6, 1e-8, 1e-10] {
        let angle = HalfAngle::between(place(37.7749, -122.4194), place(37.7749 + offset, -122.4194));
        // The two latitudes are this far apart after their own rounding.
        let gap = ((37.7749 + offset).to_radians() - 37.7749_f64.to_radians()).abs();
        let expected = (0.5 * gap).sin().powi(2);
        let error = (angle.u / expected - 1.0).abs();
        assert!(error < 8.0 * f64::EPSILON / gap, "{offset:e} degrees: {error:e}");
    }
    for (lat, lon) in [(0.0, 0.0), (37.5, 12.25), (-64.0, -90.0), (90.0, 0.0), (1e-9, 1e-9)] {
        let here = place(lat, lon);
        let same = HalfAngle::between(here, here);
        assert_eq!(same.u, 0.0);
        assert!((same.v - 1.0).abs() < 4.0 * f64::EPSILON);
        assert_eq!(HalfAngle::partials(here, here).0, [0.0, 0.0]);
        assert!(HalfAngle::between(here, place(-lat, lon + 180.0)).v < 1e-30);
    }
}

/// The kernel depends on the distance alone, so every place has the same `K(0)`, to the last bit.
#[test]
fn a_kernel_matrix_is_symmetric_with_one_diagonal() {
    let places = Array2::from_shape_fn((24, 2), |(row, column)| match column {
        0 => -85.0 + 170.0 * (row as f64 * 0.0416667).fract(),
        _ => -180.0 + 360.0 * (row as f64 * 0.137).fract(),
    });
    for spec in [spec(2, None), spec(3, None)] {
        let matrix = sphere_kernel_partials(places.view(), places.view(), &spec, 0)
            .expect("a kernel matrix")
            .index_axis_move(Axis(2), 0);
        assert!(matrix.diag().iter().all(|value| *value == matrix[[0, 0]]));
        assert_eq!(matrix, matrix.t());
    }
}

#[test]
fn the_first_order_needs_a_last_degree() {
    let Err(refused) = Kernel::new(&spec(1, None)) else {
        panic!("a kernel that is infinite at its center");
    };
    assert!(refused.to_string().contains("lmax="), "{refused}");
}
