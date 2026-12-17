//! The energy of a function on the centers is what the best straight functions around each
//! center leave of it. Also the cost of the basis.

use gam::basis::{
    BasisMetadata, CenterStrategy, MeasureJetBand, MeasureJetBasisSpec, build_measure_jet_basis,
    measure_jet_band, measure_jet_energy_form,
};
use gam::test_support::rng::TestRng;
use ndarray::{Array1, Array2, array};
use std::f64::consts::TAU;
use std::time::Instant;

/// The distance of the centers on a line.
const H: f64 = 0.25;

/// The energies at the default order, for centers of equal mass.
fn energies<const K: usize>(
    centers: &Array2<f64>,
    functions: [Array1<f64>; K],
) -> ([f64; K], MeasureJetBand) {
    let masses = Array1::from_elem(centers.nrows(), 1.0 / centers.nrows() as f64);
    let band = measure_jet_band(centers.view(), 0).expect("scales");
    let form = measure_jet_energy_form(centers.view(), masses.view(), &band, 1.5, 1.0);
    let form = form.expect("an energy");
    (functions.map(|values| values.dot(&form.dot(&values))), band)
}

/// Two parallel lines see each other at all scales, but a step from one to the other is a
/// straight function on them.
#[test]
fn straight_functions_have_no_energy() {
    let lattice = Array2::from_shape_fn((49, 2), |(i, k)| {
        let (x, y) = ((i % 7) as f64 / 6.0, (i / 7) as f64 / 6.0);
        if k == 0 { x + 0.17 * y } else { y - 0.11 * x }
    });
    let lines = Array2::from_shape_fn((40, 2), |(i, k)| {
        if k == 0 { (i % 20) as f64 * H } else { (i / 20) as f64 * 2.0 * H }
    });
    let plane = lattice.dot(&array![1.3, -0.7]) + 0.4;
    let step = &lines.column(1) / (2.0 * H);
    for (columns, centers, straight) in [(7, lattice, plane), (20, lines, step)] {
        let rough = Array1::from_shape_fn(centers.nrows(), |i| {
            if (i % columns + i / columns) % 2 == 0 { 1.0 } else { -1.0 }
        });
        let ([flat, rough], band) = energies(&centers, [straight, rough]);
        // A center sees those up to three times the scale away.
        assert!(band.eps.iter().any(|scale| 3.0 * scale >= 2.0 * H));
        assert!(rough > 0.0 && (0.0..=1e-8 * rough).contains(&flat), "{flat:e} of {rough:e}");
    }
}

/// Two lines with a center each at their crossing, and a step from one line to the other. A fit
/// that sees both centers leaves at least half of the smaller weight. All centers within a
/// scale `ε` of the crossing count at places within `1.5 ε`, where that weight is at least
/// `exp(−1.5²/2)` of the mass.
#[test]
fn a_step_between_crossing_lines_has_energy() {
    let centers = Array2::from_shape_fn((22, 2), |(i, k)| {
        if i / 11 == k { ((i % 11) as f64 - 5.0) * H } else { 0.0 }
    });
    let step = Array1::from_shape_fn(22, |i| (i / 11) as f64);
    let ([energy], band) = energies(&centers, [step]);
    let least: f64 = band
        .eps
        .iter()
        .map(|&scale| {
            let near = centers.rows().into_iter().filter(|c| c.dot(c).sqrt() <= scale).count();
            band.log_step * scale.powi(-3) * near as f64 / 22.0 * (-1.125_f64).exp() / 44.0
        })
        .sum();
    assert!(least > 1e-4 && energy >= least, "the energy is {energy:e}, not above {least:e}");
}

/// Four times the rows take at most eight times as long. With a step for each pair of rows it
/// would be sixteen.
#[test]
fn the_time_to_build_the_basis_is_linear_in_the_rows() {
    let build = |n: usize| {
        let mut rng = TestRng::new(5);
        let along: Vec<f64> = (0..n).map(|_| rng.unit()).collect();
        let rows = Array2::from_shape_fn((n, 8), |(i, k)| {
            let k = k as f64;
            (TAU * (0.35 + 0.16 * k) * along[i] + 0.37 * k).sin() + 1e-3 * rng.unit()
        });
        let spec = MeasureJetBasisSpec {
            center_strategy: CenterStrategy::FarthestPoint { num_centers: 100 },
            multiscale: true,
            ..Default::default()
        };
        let start = Instant::now();
        let built = build_measure_jet_basis(rows.view(), &spec).expect("a basis");
        (start.elapsed().as_secs_f64(), built)
    };
    let [(few, _), (many, built)] = [20_000, 80_000].map(build);
    assert!(many < 8.0 * few, "{few} seconds became {many}");
    let BasisMetadata::MeasureJet { eps_band, .. } = &built.metadata else {
        panic!("another basis");
    };
    assert!(!eps_band.is_empty());
    assert_eq!(built.active_penalties.len(), eps_band.len() + 1, "one for each scale and a ridge");
    assert_eq!((built.design.nrows(), built.design.ncols()), (80_000, 100));
}
