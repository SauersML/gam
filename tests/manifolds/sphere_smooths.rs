//! `sphere(lat, lon)` smooths: the Sobolev kernel, which is the default, and spherical
//! harmonics.

use crate::common::recovery::{Truth, assert_best_fit, assert_recovery};
use crate::common::{
    cli_fit, cli_predict, config, dataset, eta_at, fit_standard, grid, refusal, write_csv,
};
use gam::smooth::build_term_collection_design;
use gam::test_support::cli_harness::read_prediction_means;
use gam::test_support::rng::TestRng;
use gam_math::special::logistic;
use ndarray::array;

/// The north, 0° east and 90° east coordinates of a row.
fn place(row: &[f64]) -> [f64; 3] {
    let (lat, lon) = (row[0].to_radians(), row[1].to_radians());
    [lat.sin(), lat.cos() * lon.cos(), lat.cos() * lon.sin()]
}

/// Harmonics of degree 1.
const TILT: Truth = |row| {
    let [z, x, _] = place(row);
    0.5 + 0.6 * z + 0.3 * x
};

/// Harmonics up to degree 2.
const SADDLE: Truth = |row| {
    let [z, x, y] = place(row);
    0.5 + 0.7 * z + 0.4 * (x * x - y * y) + 0.3 * x * y
};

/// `n` random rows with latitudes from `south` to `north`.
fn scatter(n: usize, south: f64, north: f64) -> Vec<Vec<f64>> {
    let mut rng = TestRng::new(7);
    (0..n).map(|_| vec![south + (north - south) * rng.unit(), 358.0 * rng.unit() - 179.0]).collect()
}

/// A grid of latitudes up to `limit` and of all longitudes.
fn lattice(lats: usize, lons: usize, limit: f64) -> Vec<Vec<f64>> {
    let (lats, lons) = (grid(lats), grid(lons));
    let row = |lat: &f64, lon: &f64| vec![limit * (2.0 * lat - 1.0), 350.0 * lon - 175.0];
    lats.iter().flat_map(|lat| lons.iter().map(move |lon| row(lat, lon))).collect()
}

fn column(rows: &[Vec<f64>], j: usize) -> Vec<f64> {
    rows.iter().map(|row| row[j]).collect()
}

/// The kernel of order 4 once gave a flat fit here.
#[test]
fn sphere_smooths_recover_the_truth() {
    let cases: [(&str, Truth); 18] = [
        ("y ~ sphere(lat, lon, k=30, penalty_order=1, lmax=200)", TILT),
        ("y ~ sphere(lat, lon, k=30, penalty_order=2)", TILT),
        ("y ~ sphere(lat, lon, k=30, penalty_order=3)", TILT),
        ("y ~ sphere(lat, lon, k=30, penalty_order=4)", TILT),
        ("y ~ sphere(lat, lon, method=harmonic, max_degree=4, penalty_order=1)", TILT),
        ("y ~ sphere(lat, lon, method=harmonic, max_degree=4, penalty_order=2)", TILT),
        ("y ~ sphere(lat, lon, method=harmonic, max_degree=4, penalty_order=3)", TILT),
        ("y ~ sphere(lat, lon, method=harmonic, max_degree=4, penalty_order=4)", TILT),
        ("y ~ sphere(lat, lon, method=harmonic, k=30)", TILT),
        ("y ~ sphere(lat, lon, k=48, method=sobolev)", SADDLE),
        ("y ~ sphere(lat, lon, method=harmonic, max_degree=6)", SADDLE),
        ("y ~ sphere(lat, lon, method=harmonic, max_degree=8)", SADDLE),
        ("y ~ sphere(lat, lon, method=harmonic, max_degree=10)", SADDLE),
        ("y ~ sphere(lat, lon, method=harmonic, max_degree=12)", SADDLE),
        ("y ~ sphere(lat, lon, max_degree=2)", SADDLE),
        ("y ~ sphere(lat, lon, centers=20)", TILT),
        ("y ~ sphere(lat, lon, k=20, double_penalty=false)", TILT),
        ("y ~ s(lat, lon, bs=sphere, k=40)", TILT),
    ];
    let names = ["lat", "lon"];
    assert_recovery(&names, &scatter(500, -80.0, 80.0), &lattice(15, 15, 75.0), 0.05, &cases);

    let radians = |rows: Vec<Vec<f64>>| -> Vec<Vec<f64>> {
        rows.iter().map(|row| row.iter().map(|angle| angle.to_radians()).collect()).collect()
    };
    let train = radians(scatter(400, -80.0, 80.0));
    let cases: [(&str, Truth); 1] = [("y ~ sphere(lat, lon, radians=true, k=20)", |row| {
        TILT(&[row[0].to_degrees(), row[1].to_degrees()])
    })];
    assert_recovery(&names, &train, &radians(lattice(9, 9, 75.0)), 0.05, &cases);
}

/// The truth has harmonics of degree 2, which only the second group can hold.
#[test]
fn small_sphere_smooths_recover_the_truth_up_to_the_poles() {
    let probes = [[0.0, 0.0], [45.0, 90.0], [-30.0, -45.0], [89.0, 0.0], [-89.0, 180.0]];
    let probes = probes.map(Vec::from);
    let (names, train) = (["lat", "lon"], lattice(12, 24, 75.0));
    let formula = |size: &str| format!("y ~ sphere(lat, lon, {size})");
    let small = ["k=2", "k=3", "k=4", "k=5", "k=6", "k=8", "k=12", "max_degree=1"].map(formula);
    let cases = small.each_ref().map(|formula| (formula.as_str(), SADDLE));
    assert_best_fit(&names, &train, &probes, 0.05, &cases);
    let enough = [2, 3, 4, 6].map(|degree| formula(&format!("max_degree={degree}")));
    let cases = enough.each_ref().map(|formula| (formula.as_str(), SADDLE));
    assert_recovery(&names, &train, &probes, 0.05, &cases);
}

/// A level and an amplitude far from 1, and half of the rows in one place.
#[test]
fn sphere_smooths_recover_other_units_and_repeated_rows() {
    let rows = scatter(400, -80.0, 80.0);
    let heap = [vec![vec![30.0, 45.0]; 200], scatter(200, -80.0, 80.0)].concat();
    let cases: [(_, _, Truth); 3] = [
        (&rows, 0.05, |row| 0.6 * place(row)[0] - 10.0),
        (&rows, 1.0, |row| 50.0 * place(row)[0]),
        (&heap, 0.05, TILT),
    ];
    for (train, sd, truth) in cases {
        let case = [("y ~ sphere(lat, lon, k=20)", truth)];
        assert_recovery(&["lat", "lon"], train, &lattice(10, 10, 75.0), sd, &case);
    }
}

/// Some of these have more functions than rows.
#[test]
fn sphere_smooths_recover_the_truth_from_few_rows() {
    let cases: [(usize, &[&str]); 6] = [
        (20, &["k=10", "max_degree=2"]),
        (30, &["max_degree=8"]),
        (50, &["k=10", "max_degree=2", "max_degree=10"]),
        (100, &["k=10", "k=50", "max_degree=2", "max_degree=10", "max_degree=12"]),
        (200, &["k=10", "max_degree=2"]),
        (400, &["k=10", "max_degree=2"]),
    ];
    for (n, sizes) in cases {
        let formulas: Vec<String> =
            sizes.iter().map(|size| format!("y ~ sphere(lat, lon, {size})")).collect();
        let cases: Vec<(&str, Truth)> = formulas.iter().map(|f| (f.as_str(), TILT)).collect();
        let train = scatter(n, -80.0, 80.0);
        assert_recovery(&["lat", "lon"], &train, &lattice(12, 5, 75.0), 0.1, &cases);
    }
    // Bumps around centers have no harmonics. As many of them as rows, or more, can go through
    // every row, and the rows say nothing about their sum elsewhere.
    for (n, size) in [(30, 50), (50, 50), (100, 100)] {
        let formula = format!("y ~ sphere(lat, lon, k={size})");
        let (case, train) = ([(formula.as_str(), TILT)], scatter(n, -80.0, 80.0));
        assert_best_fit(&["lat", "lon"], &train, &lattice(12, 5, 75.0), 0.1, &case);
    }
}

#[test]
fn sphere_smooths_of_noise_are_flat() {
    let rows = scatter(500, -80.0, 80.0);
    let probes = lattice(15, 30, 75.0);
    let [lat, lon, north, east] =
        [column(&rows, 0), column(&rows, 1), column(&probes, 0), column(&probes, 1)];
    // The truth is constant, or small next to the noise.
    for (slope, sd, bound) in [(0.0, 0.1, 0.02), (0.3, 2.0, 0.3)] {
        let mut rng = TestRng::new(41);
        let y: Vec<f64> =
            rows.iter().map(|row| 0.5 + slope * place(row)[0] + sd * rng.normal()).collect();
        let data = dataset(&[("lat", &lat), ("lon", &lon), ("y", &y)]);
        for size in ["k=20", "max_degree=6"] {
            let formula = format!("y ~ sphere(lat, lon, {size})");
            let fit = fit_standard(&formula, &data, &config("gaussian"));
            let predicted = eta_at(&fit, 3, &[(0, &north), (1, &east)]);
            let n = predicted.len() as f64;
            let mean = predicted.iter().sum::<f64>() / n;
            let spread = (predicted.iter().map(|p| (p - mean).powi(2)).sum::<f64>() / n).sqrt();
            assert!(spread < bound, "{formula}: {spread} with noise {sd}");
            assert!((mean - 0.5).abs() < 0.5 * sd, "{formula}: the mean is {mean}");
        }
    }
}

/// A high penalty order has a Gram matrix on a tiny scale, which once made the smooth
/// of a binary response flat.
#[test]
fn sphere_smooths_recover_a_probability() {
    let truth = |row: &[f64]| {
        let [z, x, _] = place(row);
        -0.5 + 1.5 * z + 0.8 * x
    };
    let rows = scatter(800, -80.0, 80.0);
    let probes = lattice(10, 20, 60.0);
    let mut rng = TestRng::new(17);
    let y: Vec<f64> = rows.iter().map(|row| f64::from(rng.unit() < logistic(truth(row)))).collect();
    let data = dataset(&[("lat", &column(&rows, 0)), ("lon", &column(&rows, 1)), ("y", &y)]);
    for options in [
        "k=30",
        "k=30, penalty_order=4",
        "method=harmonic, max_degree=4",
        "method=harmonic, k=30, penalty_order=4",
    ] {
        let formula = format!("y ~ sphere(lat, lon, {options})");
        let fit = fit_standard(&formula, &data, &config("binomial"));
        let predicted = eta_at(&fit, 3, &[(0, &column(&probes, 0)), (1, &column(&probes, 1))]);
        let squares = probes.iter().zip(predicted).map(|(row, eta)| (eta - truth(row)).powi(2));
        let error = (squares.sum::<f64>() / probes.len() as f64).sqrt();
        assert!(error < 0.5, "{formula}: the logit is off by {error}");
    }
}

/// A pole has every longitude, and any other point has one longitude per turn.
#[test]
fn sphere_smooths_do_not_depend_on_the_coordinates_of_a_point() {
    let rows = lattice(15, 30, 80.0);
    let mut rng = TestRng::new(7);
    let y: Vec<f64> = rows.iter().map(|row| SADDLE(row) + 0.05 * rng.normal()).collect();
    for (unit, option) in [(1.0, "false"), (1.0_f64.to_radians(), "true")] {
        let scaled = |angles: Vec<f64>| -> Vec<f64> { angles.iter().map(|a| a * unit).collect() };
        let [lat, lon] = [0, 1].map(|j| scaled(column(&rows, j)));
        let data = dataset(&[("lat", &lat), ("lon", &lon), ("y", &y)]);
        for size in ["k=48", "max_degree=6"] {
            let formula = format!("y ~ sphere(lat, lon, {size}, radians={option})");
            let fit = fit_standard(&formula, &data, &config("gaussian"));
            let at = |lat: &[f64], turns: f64| {
                let lon: Vec<f64> = [-170.0, -90.0, 0.0, 90.0, 180.0]
                    .iter()
                    .map(|lon| lon + 360.0 * turns)
                    .collect();
                let (lat, lon) = (scaled(lat.to_vec()), scaled(lon));
                eta_at(&fit, 3, &[(0, &lat), (1, &lon)])
            };
            for pole in [90.0, -90.0] {
                let values = at(&[pole; 5], 0.0);
                let gap = values.iter().map(|value| (value - values[0]).abs()).fold(0.0, f64::max);
                assert!(gap < 1e-8, "{formula}: the pole {pole} has the values {values:?}");
            }
            for lat in [-60.0, -30.0, 0.0, 30.0, 60.0] {
                for turns in [-1.0, 1.0] {
                    for (value, other) in at(&[lat; 5], 0.0).into_iter().zip(at(&[lat; 5], turns)) {
                        let gap = (value - other).abs();
                        assert!(gap < 1e-6, "{formula}: {value} is {other} after a turn at {lat}");
                    }
                }
            }
            let near: Vec<f64> =
                [89.0, 89.9, 89.99, 89.9999, 90.0].iter().map(|lat| lat * unit).collect();
            let near = eta_at(&fit, 3, &[(0, &near), (1, &[0.0; 5])]);
            assert!(near.iter().all(|value| (value - near[4]).abs() < 0.1), "{formula}: {near:?}");
            assert!((near[3] - near[4]).abs() < 1e-3, "{formula}: {near:?} jumps at the pole");
        }
    }
}

/// Saved models once clamped a pole to the greatest latitude of the training data.
#[test]
fn a_saved_sphere_model_has_one_value_at_each_pole() {
    let folder = tempfile::tempdir().expect("tempdir");
    let [train, model, new, out] =
        ["train.csv", "model.gam", "new.csv", "out.csv"].map(|name| folder.path().join(name));
    // A Fibonacci lattice. The response has a different limit at the pole from each side.
    let turn = 180.0 * (3.0 - 5.0_f64.sqrt());
    let rows: Vec<Vec<f64>> = (0..800)
        .map(|i| (1.0 - f64::from(2 * i + 1) / 800.0, turn * f64::from(i)))
        .map(|(z, lon)| vec![z.asin().to_degrees(), (lon + 180.0) % 360.0 - 180.0])
        .collect();
    let y: Vec<f64> = rows.iter().map(|row| row[1].to_radians().cos()).collect();
    let longitudes: Vec<f64> = (0..24).map(|i| 15.0 * f64::from(i) - 180.0).collect();
    for (unit, option) in [(1.0, "false"), (1.0_f64.to_radians(), "true")] {
        let scaled = |angles: &[f64]| -> Vec<f64> { angles.iter().map(|a| a * unit).collect() };
        let [lat, lon] = [0, 1].map(|j| scaled(&column(&rows, j)));
        write_csv(&train, &[("lat", &lat), ("lon", &lon), ("y", &y)]);
        let formula = format!("y ~ sphere(lat, lon, radians={option})");
        cli_fit(&train, &formula, &["--family", "gaussian"], &model);
        let spread = |lat: f64| {
            write_csv(&new, &[("lat", &scaled(&[lat; 24])), ("lon", &scaled(&longitudes))]);
            cli_predict(&model, &new, &[], &out);
            let values = read_prediction_means(&out);
            let most = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            most - values.iter().copied().fold(f64::INFINITY, f64::min)
        };
        assert!(spread(0.0) > 1.0, "{formula}: flat at the equator");
        for pole in [90.0, -90.0] {
            assert!(spread(pole) < 1e-6, "{formula}: {} at the pole {pole}", spread(pole));
        }
    }
}

/// The centers once stayed on parallels of the coordinates (#2127).
#[test]
fn sphere_smooths_do_not_depend_on_the_axes() {
    // A turn about the poles and then one about the axis through 0° north and 0° east.
    let turned = |rows: &[Vec<f64>], spin: f64, tilt: f64| -> [Vec<f64>; 2] {
        let (sin, cos) = tilt.to_radians().sin_cos();
        let (lat, lon) = rows
            .iter()
            .map(|row| place(&[row[0], row[1] + spin]))
            .map(|[z, x, y]| ((cos * z + sin * y).clamp(-1.0, 1.0), x, cos * y - sin * z))
            .map(|(z, x, y)| (z.asin().to_degrees(), y.atan2(x).to_degrees()))
            .unzip();
        [lat, lon]
    };
    let (rows, probes) = (scatter(300, -90.0, 90.0), lattice(14, 14, 70.0));
    let mut rng = TestRng::new(7);
    let y: Vec<f64> = rows.iter().map(|row| SADDLE(row) + 0.05 * rng.normal()).collect();
    // Turned harmonics are other combinations of the same functions.
    for (options, limit) in [("", 1e-6), (", method=harmonic, max_degree=4", 5e-3)] {
        let formula = format!("y ~ sphere(lat, lon{options})");
        let fitted = |spin, tilt| {
            let [lat, lon] = turned(&rows, spin, tilt);
            let data = dataset(&[("lat", &lat), ("lon", &lon), ("y", &y)]);
            let fit = fit_standard(&formula, &data, &config("gaussian"));
            let [lat, lon] = turned(&probes, spin, tilt);
            eta_at(&fit, 3, &[(0, &lat), (1, &lon)])
        };
        let base = fitted(0.0, 0.0);
        for (spin, tilt) in [(0.0, 34.0), (0.0, 69.0), (57.0, 52.0), (115.0, -40.0)] {
            let other = fitted(spin, tilt);
            let gap = base.iter().zip(&other).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(gap < limit, "{formula} moves by {gap} after turns of {spin} and {tilt}");
        }
    }
}

/// The layouts leave most of the sphere without data, or most data in one place.
#[test]
fn sphere_smooths_stay_bounded_on_poor_layouts() {
    let spiral: Vec<Vec<f64>> =
        grid(60).iter().map(|u| vec![140.0 * u - 70.0, 340.0 * u - 170.0]).collect();
    let heap = |lat: f64| [vec![vec![lat, 0.0]; 100], spiral.clone()].concat();
    let caps = [scatter(200, 75.0, 82.0), scatter(200, -82.0, -75.0)].concat();
    let rough: Truth = |row| {
        (8.0 * row[0].to_radians()).cos() * (12.0 * row[1].to_radians()).sin()
    };
    let level: Truth = |_| 0.5;
    let layouts: [(&str, Vec<Vec<f64>>, Truth, [&str; 2], f64); 8] = [
        ("one parallel", scatter(200, 30.0, 33.0), TILT, ["k=15", "max_degree=4"], 10.0),
        ("one cap", scatter(200, 85.0, 90.0), level, ["k=10", "max_degree=3"], 5.0),
        ("one hemisphere", scatter(500, 10.0, 80.0), TILT, ["k=40", "max_degree=6"], 5.0),
        ("a heap at the equator", heap(0.0), TILT, ["k=20", "max_degree=4"], 5.0),
        ("a heap at the pole", heap(90.0), TILT, ["k=20", "max_degree=4"], 5.0),
        ("ten rows", scatter(10, -80.0, 80.0), TILT, ["k=10", "method=harmonic, k=10"], 5.0),
        ("a rough truth", lattice(20, 30, 75.0), rough, ["k=20", "max_degree=12"], 3.0),
        ("two caps", caps, |row| row[0].signum(), ["k=20", "max_degree=4"], 5.0),
    ];
    let probes = lattice(7, 6, 90.0);
    let [north, east] = [0, 1].map(|j| column(&probes, j));
    for (layout, rows, truth, sizes, bound) in layouts {
        let mut rng = TestRng::new(31);
        let y: Vec<f64> = rows.iter().map(|row| truth(row) + 0.05 * rng.normal()).collect();
        let data = dataset(&[("lat", &column(&rows, 0)), ("lon", &column(&rows, 1)), ("y", &y)]);
        for size in sizes {
            let formula = format!("y ~ sphere(lat, lon, {size})");
            let fit = fit_standard(&formula, &data, &config("gaussian"));
            let predicted = eta_at(&fit, 3, &[(0, &north), (1, &east)]);
            let bounded = predicted.iter().all(|value| value.abs() < bound);
            assert!(bounded, "{formula} on {layout}: {predicted:?}");
            if layout == "two caps" {
                let at = eta_at(&fit, 3, &[(0, &[80.0, 0.0, -80.0]), (1, &[0.0; 3])]);
                for (value, expected) in at.iter().zip([1.0, 0.0, -1.0]) {
                    assert!((value - expected).abs() < 0.6, "{formula}: {at:?} from cap to cap");
                }
            }
        }
    }
}

/// A latitude just over 90° is not clamped either.
#[test]
fn a_latitude_beyond_the_poles_is_refused() {
    let data = |last: f64| {
        let rows = [scatter(80, -80.0, 80.0), vec![vec![last, 0.0]]].concat();
        let y: Vec<f64> = rows.iter().map(|row| TILT(row)).collect();
        dataset(&[("lat", &column(&rows, 0)), ("lon", &column(&rows, 1)), ("y", &y)])
    };
    for lat in [95.0, -100.0, 90.0 + 1e-12] {
        let error = refusal("y ~ sphere(lat, lon, k=10)", &data(lat));
        assert!(error.contains("latitudes are from -90 to 90 degrees"), "{lat}: {error}");
    }
    for size in ["k=10", "max_degree=4"] {
        let formula = format!("y ~ sphere(lat, lon, {size})");
        for pole in [90.0, -90.0] {
            fit_standard(&formula, &data(pole), &config("gaussian"));
        }
        let fit = fit_standard(&formula, &data(0.0), &config("gaussian"));
        for lat in [95.0, -91.0] {
            let row = array![[lat, 0.0, 0.0]];
            let error = build_term_collection_design(row.view(), &fit.resolvedspec)
                .expect_err("a latitude beyond the pole");
            assert!(error.to_string().contains("latitude"), "{formula} at {lat}: {error}");
        }
    }
}

#[test]
fn unknown_sphere_options_are_refused() {
    let rows = scatter(100, -80.0, 80.0);
    let y: Vec<f64> = rows.iter().map(|row| TILT(row)).collect();
    let data = dataset(&[("lat", &column(&rows, 0)), ("lon", &column(&rows, 1)), ("y", &y)]);
    for (options, reasons) in [
        ("k=10, penalty_order=0", ["penalty_order", "not 0"]),
        ("k=10, penalty_order=5", ["penalty_order", "not 5"]),
        ("method=harmonic, max_degree=33", ["max_degree from 1 to 32", "1088 functions"]),
        ("k=10, method=harmonic, max_degree=3", ["max_degree= or k=", "not both"]),
        // A sphere has no end.
        ("k=10, bc=clamped", ["does not accept", "`bc`"]),
        ("k=10, bc_left=clamped", ["does not accept", "`bc_left`"]),
        ("k=10, bc_right=anchored", ["does not accept", "`bc_right`"]),
        ("k=10, method='pseudo'", ["method", "sobolev"]),
        ("k=10, method='wahba'", ["unknown sphere method `wahba`", "use `sobolev`"]),
        ("k=10, kernel=sobolev", ["unknown option `kernel`", "use `method`"]),
    ] {
        let error = refusal(&format!("y ~ sphere(lat, lon, {options})"), &data);
        assert!(reasons.iter().all(|reason| error.contains(reason)), "{options}: {error}");
    }
}
