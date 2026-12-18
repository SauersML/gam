//! Thin-plate splines with few rows or few centers.

use crate::common::{config, dataset, eta_at, fit_standard, grid, spectrum, term_spec};
use faer::Side;
use gam::faer_ndarray::FaerCholesky;
use gam::smooth::{
    SmoothBasisSpec, build_term_collection_design, freeze_term_collection_from_design,
};
use gam::test_support::rng::{Distributions, TestRng};
use ndarray::{Array1, Axis, s};
use std::f64::consts::TAU;

/// The share of the variance of `truth` that `values` explain.
fn explained(truth: &[f64], values: &[f64]) -> f64 {
    let mean = truth.iter().sum::<f64>() / truth.len() as f64;
    let total: f64 = truth.iter().map(|t| (t - mean).powi(2)).sum();
    let left: f64 = truth.iter().zip(values).map(|(t, value)| (t - value).powi(2)).sum();
    1.0 - left / total
}

/// Centers in poor places once left the basis without functions for these truths. Five
/// functions are the fewest that can follow a full wave.
#[test]
fn small_thin_plate_splines_follow_a_wave() {
    let mut rng = TestRng::new(118);
    let mut sample = |n: usize| (0..n).map(|_| rng.unit()).collect::<Vec<f64>>();
    let [x, z, more_x, more_z] = [120, 120, 300, 300].map(&mut sample);
    let mut noise = TestRng::new(100);
    let cases: [(&str, usize, fn(f64, f64) -> f64, f64); 2] = [
        ("s(x, z, bs='tps', k=18)", 120, |x, z| (TAU * x).sin() + 0.5 * (z - 0.5).powi(2), 0.85),
        ("s(x, bs='tps', k=5)", 40, |x, _| (TAU * x).sin() + 0.3 * x, 0.7),
    ];
    for (term, n, truth, least) in cases {
        let y: Vec<f64> =
            x.iter().zip(&z).take(n).map(|(&x, &z)| truth(x, z) + 0.05 * noise.normal()).collect();
        let data = dataset(&[("x", &x[..n]), ("z", &z[..n]), ("y", &y)]);
        let fit = fit_standard(&format!("y ~ {term}"), &data, &config("gaussian"));
        let values = eta_at(&fit, 3, &[(0, &more_x), (1, &more_z)]);
        let expected: Vec<f64> =
            more_x.iter().zip(&more_z).map(|(&x, &z)| truth(x, z)).collect();
        let share = explained(&expected, &values);
        assert!(share >= least, "{term} on {n} rows explains {share:.3} of new rows");
    }
}

/// Two covariates with long tails, and a saw with jumps. Least squares in the same basis
/// says how much a fit can explain.
#[test]
fn a_thin_plate_fit_keeps_what_its_basis_can_hold() {
    let mut rng = TestRng::new(1180);
    let [x, z] = [0, 1].map(|_| (0..120).map(|_| rng.exponential() - 1.0).collect::<Vec<f64>>());
    let standard = |values: Vec<f64>| -> Array1<f64> {
        let values = Array1::from(values);
        let centered = &values - values.sum() / values.len() as f64;
        let sd = (centered.dot(&centered) / values.len() as f64).sqrt();
        centered / sd
    };
    let saw = x.iter().map(|x| 3.5 * x / TAU).map(|u| u - (0.5 + u).floor()).collect();
    let bend = |z: &f64| 0.35 * z.powi(4) - 0.8 * z.powi(3) + 0.25 * z * z + 0.5 * z;
    let truth = (standard(saw) + 0.75 * standard(z.iter().map(bend).collect())).to_vec();
    let y: Vec<f64> = truth.iter().map(|mean| mean + 0.02 * rng.normal()).collect();
    let data = dataset(&[("x", &x), ("z", &z), ("y", &y)]);
    let formula = "y ~ s(x, bs='tps', k=18) + s(z, bs='tps', k=18)";
    let fit = fit_standard(formula, &data, &config("gaussian"));

    let design = fit.design.design.to_dense();
    let mut gram = design.t().dot(&design);
    let ridge = 1e-10 * gram.diag().fold(1.0, |most: f64, v| most.max(*v));
    gram.diag_mut().mapv_inplace(|v| v + ridge);
    let gram = gram.cholesky(Side::Lower).expect("a positive definite matrix");
    let free = design.dot(&gram.solvevec(&design.t().dot(&Array1::from(y))));

    let most = explained(&truth, &free.to_vec());
    let share = explained(&truth, &eta_at(&fit, 3, &[(0, &x), (1, &z)]));
    eprintln!("the fit explains {share:.3}, least squares {most:.3}");
    assert!(most >= 0.7, "the basis holds only {most:.3} of the truth");
    assert!(share >= most - 0.1, "the fit explains {share:.3} of the possible {most:.3}");
}

/// Six centers do not determine the seven linear functions of six covariates, so only the
/// constant is free. Once nothing of the kernel was left here (#1091).
#[test]
fn a_thin_plate_spline_of_six_covariates_keeps_its_kernel() {
    let mut rng = TestRng::new(1091);
    let names = ["a", "b", "c", "d", "e", "f"];
    let columns = names.map(|_| (0..767).map(|_| rng.normal()).collect::<Vec<f64>>());
    let y = grid(767);
    let mut named: Vec<(&str, &[f64])> =
        names.into_iter().zip(columns.iter().map(Vec::as_slice)).collect();
    named.push(("y", &y));
    let data = dataset(&named);
    let spec = term_spec("y ~ tps(a, b, c, d, e, f, centers=6)", &data).expect("a smooth");
    let design = build_term_collection_design(data.values.view(), &spec).expect("a design");
    let columns = design.smooth.term_designs[0].to_dense();
    let centered = &columns - &(columns.sum_axis(Axis(0)) / 767.0);
    let (least, greatest) = spectrum(&centered.t().dot(&centered));
    assert!(columns.ncols() >= 2, "{} columns", columns.ncols());
    assert!(greatest > 1e-6 * 767.0 && least > 1e-9 * greatest, "from {least} to {greatest}");
}

/// The thin plate of `d` covariates leaves 2, 3, 4, 15, 21 and 84 polynomials free. With
/// fewer centers, or with centers that cannot tell these polynomials apart, it once became a
/// spline of another kind with a length scale of its own, or got more centers than it was
/// asked for (#1813). Now it is a thin plate on the centers asked for, and one that was saved
/// has the same columns on new rows.
#[test]
fn a_thin_plate_stays_one_on_any_centers() {
    let mut rng = TestRng::new(1813);
    let names = ["a", "b", "c", "d", "e", "f"];
    let mut columns = names.map(|_| (0..300).map(|_| rng.unit()).collect::<Vec<f64>>()).to_vec();
    let twice = columns[0].iter().map(|a| 2.0 * a).collect();
    let flag = columns[1].iter().map(|b| f64::from(*b > 0.4)).collect();
    columns.extend([twice, flag, grid(300)]);
    let named: Vec<(&str, &[f64])> = names
        .into_iter()
        .chain(["twice", "flag", "y"])
        .zip(columns.iter().map(Vec::as_slice))
        .collect();
    let data = dataset(&named);

    let mut cases = vec![("a, twice".to_string(), 10), ("a, c, d, flag".to_string(), 20)];
    for (d, polynomials) in [(1, 2), (2, 3), (3, 4), (4, 15), (5, 21), (6, 84)] {
        let counts = [2, d + 1, d + 2, polynomials, polynomials + 1];
        cases.extend(counts.map(|k| (names[..d].join(", "), k)));
    }
    for (covariates, k) in cases {
        let case = format!("s({covariates}, bs=tps, centers={k})");
        let spec = term_spec(&format!("y ~ {case}"), &data).expect(&case);
        let design = build_term_collection_design(data.values.view(), &spec).expect(&case);
        let SmoothBasisSpec::ThinPlate { spec: built, .. } = &design.smooth.terms[0].basis else {
            panic!("{case} became {:?}", design.smooth.terms[0].basis);
        };
        assert_eq!(built.center_strategy.centers().expect(&case).nrows(), k, "{case}");
        let columns = design.smooth.term_designs[0].to_dense();
        let centered = &columns - &(columns.sum_axis(Axis(0)) / 300.0);
        let (least, greatest) = spectrum(&centered.t().dot(&centered));
        assert!(greatest > 0.0 && least > 1e-13 * greatest, "{case}: from {least} to {greatest}");

        let frozen = freeze_term_collection_from_design(&spec, &design).expect(&case);
        let few = data.values.slice(s![40..90, ..]);
        let again = build_term_collection_design(few, &frozen).expect(&case);
        let gap = (&again.design.to_dense() - &design.design.to_dense().slice(s![40..90, ..]))
            .iter()
            .fold(0.0_f64, |most, gap| most.max(gap.abs()));
        assert!(gap < 1e-9, "{case}: the saved spline is off by {gap}");
    }
}

/// The lines stay free, and what bends is followed as far as the centers allow.
#[test]
fn a_thin_plate_with_fewer_centers_than_polynomials_fits() {
    let names = ["a", "b", "c", "d", "e", "f", "g", "h"];
    let mut rng = TestRng::new(18131);
    let mut sample =
        |n: usize| names.map(|_| (0..n).map(|_| rng.unit()).collect::<Vec<f64>>());
    let (rows, fresh) = (sample(400), sample(1000));
    let truth = |columns: &[Vec<f64>; 8], row: usize| {
        let [a, b, c, d] = [0, 1, 2, 3].map(|column| columns[column][row]);
        (2.0 * a).exp() / 2.0 + 2.0 * b * c - d
    };
    let mut noise = TestRng::new(18132);
    let y: Vec<f64> = (0..400).map(|row| truth(&rows, row) + 0.1 * noise.normal()).collect();
    let expected: Vec<f64> = (0..1000).map(|row| truth(&fresh, row)).collect();
    let mut named: Vec<(&str, &[f64])> =
        names.into_iter().zip(rows.iter().map(Vec::as_slice)).collect();
    named.push(("y", &y));
    let data = dataset(&named);
    for (d, k) in [(4, 12), (5, 10), (6, 40), (8, 20)] {
        let formula = format!("y ~ tps({}, centers={k})", names[..d].join(", "));
        let fit = fit_standard(&formula, &data, &config("gaussian"));
        let new: Vec<(usize, &[f64])> = fresh.iter().map(Vec::as_slice).enumerate().collect();
        let share = explained(&expected, &eta_at(&fit, 9, &new));
        eprintln!("{formula} explains {share:.4} of new rows");
        assert!(share >= 0.85, "{formula} explains {share:.3} of new rows");
    }
}
