//! Over which directions of the outer Hessian the covariance of `ρ` is taken, and when there is
//! none.

use super::optimizer::inference::{
    certificate_contradicted_curvature_error, certificate_curvature_verdict_resolution,
};
use super::smoothing_correction::{
    EigenClassification, InvertedRhoHessian, invert_identified_rho_hessian,
};
use crate::model_types::{
    CertifiedRung, CurvatureEvidence, CurvatureFloorClearance, OuterCriterionCertificate,
    OuterStationarityCertificate,
};
use gam_linalg::curvature_resolution::MeasuredHessianError;
use ndarray::{Array1, Array2, array, s};

/// How many directions are active, flat by the penalty map, flat within the gradient, flat within
/// the measured error, and railed.
fn classes(found: &InvertedRhoHessian) -> [usize; 5] {
    [
        EigenClassification::Active,
        EigenClassification::StructuralZero,
        EigenClassification::BelowGradientFloor,
        EigenClassification::UnresolvableCurvature,
        EigenClassification::Railed,
    ]
    .map(|class| found.classifications.iter().filter(|&&own| own == class).count())
}

/// An orthogonal matrix without a zero: the reflection along `(√1, √2, …)`.
fn axes(n: usize) -> Array2<f64> {
    let along = Array1::from_shape_fn(n, |i| (1.0 + i as f64).sqrt());
    Array2::from_shape_fn((n, n), |(i, j)| {
        f64::from(u8::from(i == j)) - 2.0 * along[i] * along[j] / along.dot(&along)
    })
}

/// The matrix with this spectrum on those axes, symmetric to the last bit.
fn with_spectrum(spectrum: &[f64]) -> Array2<f64> {
    let axes = axes(spectrum.len());
    Array2::from_shape_fn(axes.dim(), |(i, j)| {
        let share = |(k, size): (usize, &f64)| size * (axes[[i, k]] * axes[[j, k]]);
        spectrum.iter().enumerate().map(share).sum::<f64>()
    })
}

/// What the outer search hands over at its optimum.
struct Optimum {
    hessian: Array2<f64>,
    gradient: Vec<f64>,
    nullity: usize,
    invariance: Option<Array2<f64>>,
    railed: Vec<usize>,
}

fn optimum(hessian: Array2<f64>, gradient: &[f64]) -> Optimum {
    let gradient = gradient.to_vec();
    Optimum { hessian, gradient, nullity: 0, invariance: None, railed: Vec::new() }
}

/// Curvatures of one and of `−saddle` beside a direction `t` along which the penalty map leaves the
/// criterion constant. Its curvature is `Σ_k g_kt_k²` in exact arithmetic, and here `error` more,
/// which is what the assembly of this matrix got wrong. The gradient has `slope` everywhere.
fn beside_an_invariance(saddle: f64, error: f64, slope: f64) -> Optimum {
    let (own, along) = (0.5, 0.5 * (error - slope));
    Optimum {
        nullity: 1,
        invariance: Some(array![[0.5_f64.sqrt()], [0.0], [-0.5_f64.sqrt()]]),
        ..optimum(
            array![
                [own + along, 0.0, own - along],
                [0.0, -saddle, 0.0],
                [own - along, 0.0, own + along]
            ],
            &[-slope; 3],
        )
    }
}

/// Three curved directions, and a strength at its rail that couples to them.
fn with_a_rail() -> Optimum {
    let mut hessian = Array2::<f64>::zeros((4, 4));
    hessian.slice_mut(s![..3, ..3]).assign(&with_spectrum(&[9.0, 4.0, 1.5]));
    for k in 0..3 {
        hessian[[k, 3]] = 1e-5 * (k as f64 + 1.0);
        hessian[[3, k]] = hessian[[k, 3]];
    }
    hessian[[3, 3]] = -1e-4;
    optimum(hessian, &[])
}

/// A direction is inverted where its curvature exceeds what the gradient and the measured error can
/// feign. Where it is negative by more than their sum, the point was no minimum, and nothing is
/// inverted. The outer certificate accepts a point by that same sum, so what it accepts must not be
/// refused here:
///
/// - #2428, a fit to earthquakes: a strength of e^24 had left a curvature of −7e-9 beside a gradient
///   of 4e-6, and the whole fit was lost over it.
/// - #2748: the assembly was wrong by more than the curvature, which its own flat direction shows.
///   In the third row the curvature is above either bound and below their sum.
/// - #2665 was a real saddle, ten orders above all of that.
#[test]
fn each_direction_is_inverted_or_set_aside_or_the_point_is_refused() {
    let flat = || optimum(with_spectrum(&[10.0, 5.0, 2.0, 0.0]), &[]);
    let last_axis = Some(axes(4).slice(s![.., 3..]).to_owned());
    let earthquakes =
        with_spectrum(&[1.1937700717145632, 0.8037012804437051, 0.45313450067234573, -7.2687e-9]);
    let their_gradient = [1.403e-7, -3.505e-6, 4.084e-7, 1.266e-6];
    let mut unknown = Array2::<f64>::eye(4);
    unknown[[1, 1]] = f64::NAN;
    let mut infinite = Array2::<f64>::eye(4);
    infinite[[2, 2]] = f64::INFINITY;
    let half = 0.5_f64.sqrt();
    let rail_and_invariance = Optimum {
        nullity: 1,
        invariance: Some(array![[half], [-half], [0.0], [0.0]]),
        railed: vec![3],
        ..optimum(
            array![
                [2.0, 2.0, 0.0, 0.0],
                [2.0, 2.0, 0.0, 0.0],
                [0.0, 0.0, 3.0, 0.0],
                [0.0, 0.0, 0.0, -1e-4]
            ],
            &[],
        )
    };
    let saddle = Err("negative curvature");
    let miscounted = Err("penalty map certifies");
    for (name, point, outcome) in [
        ("a minimum", optimum(with_spectrum(&[10.0, 5.0, 2.0, 1.0]), &[1e-9; 4]), Ok([4, 0, 0, 0, 0])),
        ("a weak one", optimum(with_spectrum(&[10.0, 5.0, 2.0, 1e-9]), &[]), Ok([4, 0, 0, 0, 0])),
        ("a saddle", optimum(with_spectrum(&[10.0, 5.0, 2.0, -0.066]), &[]), saddle),
        ("not a number", optimum(unknown, &[]), Err("non-finite")),
        ("infinite", optimum(infinite, &[]), Err("non-finite")),
        ("a flat direction, counted", Optimum { nullity: 1, ..flat() }, Ok([3, 0, 0, 1, 0])),
        (
            "a flat direction, known",
            Optimum { nullity: 1, invariance: last_axis, ..flat() },
            Ok([3, 1, 0, 0, 0]),
        ),
        ("two counted, one there", Optimum { nullity: 2, ..flat() }, miscounted),
        ("one there, none counted", Optimum { gradient: vec![1e-6; 4], ..flat() }, Ok([3, 0, 0, 1, 0])),
        ("#2428", optimum(earthquakes.clone(), &their_gradient), Ok([3, 0, 1, 0, 0])),
        ("#2428 without its gradient", optimum(earthquakes, &[]), saddle),
        (
            "below the gradient",
            optimum(with_spectrum(&[3.0, 2.0, 1.0, -5e-7]), &[1e-5, 2e-5, 1e-5, 3e-5]),
            Ok([3, 0, 1, 0, 0]),
        ),
        (
            "above the gradient",
            optimum(with_spectrum(&[1.19, 0.80, 0.45, -1e-3]), &their_gradient),
            saddle,
        ),
        ("#2748", beside_an_invariance(1e-8, 1e-7, 1e-9), Ok([1, 1, 0, 1, 0])),
        (
            "#2748 without its invariance",
            Optimum { nullity: 0, invariance: None, ..beside_an_invariance(1e-8, 1e-7, 1e-9) },
            saddle,
        ),
        ("#2748, a sum", beside_an_invariance(4.746e-7, 1.013e-7, 4.407e-7), Ok([1, 1, 1, 0, 0])),
        ("#2748, too much", beside_an_invariance(1e-6, 1e-7, 1e-9), Err("invariance residual")),
        ("#2665", beside_an_invariance(1.6e3, 1e-7, 1e-9), saddle),
        ("a rail judged with the rest", with_a_rail(), saddle),
        ("a rail", Optimum { railed: vec![3], ..with_a_rail() }, Ok([3, 0, 0, 0, 1])),
        ("nothing but rails", Optimum { railed: vec![0, 1, 2, 3], ..with_a_rail() }, Ok([0, 0, 0, 0, 4])),
        ("a rail and a known direction", rail_and_invariance, Ok([2, 1, 0, 0, 1])),
    ] {
        let found = invert_identified_rho_hessian(
            &point.hessian,
            point.nullity,
            &Array1::from(point.gradient),
            point.invariance.as_ref(),
            &point.railed,
            &[],
        );
        let found = match (found, outcome) {
            (Ok(found), Ok(expected)) => {
                assert_eq!(classes(&found), expected, "{name}");
                found
            }
            (Err(error), Err(word)) => {
                assert!(error.contains(word), "{name}: {error}");
                continue;
            }
            (found, _) => panic!("{name}: {found:?}"),
        };
        // `RᵀHR = I`: the inverse on the active directions, and nothing on the ones set aside.
        let unit = found.root.t().dot(&point.hessian).dot(&found.root);
        let active = found.root.ncols();
        assert_eq!(active, classes(&found)[0], "{name}");
        let off = (unit - Array2::<f64>::eye(active)).iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        // Rounding in `H` counts against the weakest curvature, `RRᵀ` has its inverse.
        let rounding = 1e-13 * (1.0 + found.root.iter().map(|value| value * value).sum::<f64>());
        assert!(off < rounding, "{name}: the inverse is off by {off:e}");
        for &k in &point.railed {
            assert!(found.root.row(k).iter().all(|&value| value == 0.0), "{name}");
        }
        if let Some(invariance) = &point.invariance {
            assert!(invariance.t().dot(&found.root).iter().all(|v| v.abs() < 1e-12), "{name}");
        }
    }
}

/// A certificate over a solver's gradient with this verdict on the curvature.
fn certificate(
    curvature: CurvatureEvidence,
    curvature_floor: Option<CurvatureFloorClearance>,
) -> OuterCriterionCertificate {
    OuterCriterionCertificate {
        stationarity: OuterStationarityCertificate::AnalyticGradient {
            grad_norm: 1.0e-6,
            projected_grad_norm: 1.0e-6,
            bound: 1.0e-5,
            rung: CertifiedRung { label: "solver-band".to_string(), derived_standard: false },
        },
        curvature,
        lambdas_railed: Vec::new(),
        railed_facts: Vec::new(),
        newton_polish: None,
        curvature_floor,
        criterion_error: None,
        value_band: None,
    }
}

/// What the certificate went by goes with its verdict. Two binomial fits were certified and then
/// refused over a curvature of −2e-6: the first certificate calls a matrix positive by a test with a
/// shift, the second found that the criterion does not fall along its negative direction, which
/// measures how wrong the matrix is there.
#[test]
fn what_the_certificate_went_by_goes_with_its_verdict_1561() {
    for (spectrum, slope, positive) in [
        (&[500.0, 30.0, 3.0, -1.755e-6][..], 1.330e-7, true),
        (&[0.4, 0.05, -1.651e-6][..], 1.333e-7, false),
    ] {
        let hessian = with_spectrum(spectrum);
        let gradient = Array1::from_elem(spectrum.len(), slope);
        let verdict =
            crate::rho_optimizer::certificate_hessian_is_psd_off_railed(&hessian, &[], None);
        assert_eq!(verdict, Some(positive));
        let clearance =
            crate::rho_optimizer::interior_curvature_floor_clearance(&hessian, &[], &gradient, None)
                .expect("a measured curvature");
        assert_eq!(clearance.cleared, positive, "{clearance:?}");
        assert!(clearance.interior_min_eigenvalue < -clearance.gradient_floor, "{clearance:?}");
        let invert = |error: &[MeasuredHessianError]| {
            invert_identified_rho_hessian(&hessian, 0, &gradient, None, &[], error)
        };
        assert!(invert(&[]).is_err_and(|error| error.contains("negative curvature")));

        let error = if positive {
            let certificate =
                certificate(CurvatureEvidence::Measured { psd: true }, Some(clearance));
            let shift = certificate_curvature_verdict_resolution(Some(&certificate));
            assert_eq!(shift, Some(clearance.decided_at_resolution));
            clearance.decided_at_resolution
        } else {
            let certificate = certificate(CurvatureEvidence::CriterionContradicted, None);
            let error =
                certificate_contradicted_curvature_error(Some(&certificate), Some(&hessian), None)
                    .expect("the curvature that the criterion contradicts");
            assert!((error - 1.651e-6).abs() <= 1.0e-14, "{error:e}");
            error
        };
        let found = invert(&[MeasuredHessianError::new("what the certificate went by", error)])
            .expect("a point that the certificate accepted");
        assert_eq!(found.root.ncols(), spectrum.len() - 1);
    }
}

/// A shift goes along where the curvature was measured and passed by it, the size of a negative
/// curvature where the criterion contradicted it, and nothing otherwise.
#[test]
fn no_other_verdict_excuses_a_curvature_1561() {
    let cleared = CurvatureFloorClearance {
        interior_min_eigenvalue: -0.05,
        gradient_floor: 0.1,
        floored_min_eigenvalue: 0.05,
        measured_resolution: 0.0,
        decided_at_resolution: f64::EPSILON.sqrt(),
        cleared: true,
    };
    let refused = CurvatureFloorClearance { cleared: false, ..cleared };
    let saddle = with_spectrum(&[0.4, 0.05, -1.651e-6]);
    let minimum = with_spectrum(&[0.4, 0.05, 2.0e-3]);
    for (curvature, floor, by_its_shift, contradicted) in [
        (CurvatureEvidence::Measured { psd: true }, Some(cleared), true, false),
        (CurvatureEvidence::Measured { psd: false }, Some(cleared), true, false),
        (CurvatureEvidence::Measured { psd: false }, Some(refused), false, false),
        (CurvatureEvidence::Measured { psd: true }, None, false, false),
        (CurvatureEvidence::NotAvailable, Some(cleared), false, false),
        (CurvatureEvidence::CriterionContradicted, None, false, true),
    ] {
        let certificate = certificate(curvature, floor);
        let own = Some(&certificate);
        assert_eq!(
            certificate_curvature_verdict_resolution(own),
            by_its_shift.then_some(cleared.decided_at_resolution)
        );
        let excused = certificate_contradicted_curvature_error(own, Some(&saddle), None);
        assert_eq!(excused.is_some(), contradicted);
        assert_eq!(certificate_contradicted_curvature_error(own, Some(&minimum), None), None);
        assert_eq!(certificate_contradicted_curvature_error(own, None, None), None);
    }
    assert_eq!(certificate_curvature_verdict_resolution(None), None);
    assert_eq!(certificate_contradicted_curvature_error(None, Some(&saddle), None), None);
}
