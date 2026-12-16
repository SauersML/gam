//! A fit is a function of a set of rows. The order of the rows and of the terms may not
//! change it, and neither may the units, the origin and the axes of the data.

use crate::common::{
    config, dataset, design_at, eta_at, fit_standard, grid, noisy_curve, numbers, read_column,
    spectrum, table,
};
use gam::estimate::{BlockRole, UnifiedFitResult};
use gam::gamlss::GaussianLocationScaleFitResult;
use gam::matrix::LinearOperator;
use gam::smooth::build_term_collection_design;
use gam::test_support::rng::TestRng;
use gam::{FitConfig, FitResult, StandardFitResult, fit_from_formula};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Poisson, Uniform};
use std::f64::consts::{FRAC_PI_3, TAU};
use std::path::Path;

/// A fitted curve and, unless an exact solver made it, its fit.
struct Curve {
    values: Vec<f64>,
    fit: Option<StandardFitResult>,
}

impl Curve {
    #[track_caller]
    fn fit(&self) -> &UnifiedFitResult {
        &self.fit.as_ref().expect("a standard fit").fit
    }

    fn edf(&self) -> Option<f64> {
        self.fit.as_ref().map(|fit| fit.fit.edf_total().expect("degrees of freedom"))
    }
}

/// Fit `y ~ {terms}` to the covariates `x` and `z` and predict at `probes`.
#[track_caller]
fn curve(terms: &str, covariates: &[Vec<f64>], y: &[f64], probes: &[Vec<f64>]) -> Curve {
    let mut columns: Vec<(&str, &[f64])> =
        ["x", "z"].into_iter().zip(covariates.iter().map(Vec::as_slice)).collect();
    columns.push(("y", y));
    match fit_from_formula(&format!("y ~ {terms}"), &dataset(&columns), &config("gaussian")) {
        Ok(FitResult::Standard(fit)) => {
            let at: Vec<(usize, &[f64])> = probes.iter().map(Vec::as_slice).enumerate().collect();
            Curve { values: eta_at(&fit, columns.len(), &at), fit: Some(fit) }
        }
        Ok(FitResult::SplineScan(scan)) => {
            let predict = |&x: &f64| scan.predict(x).expect("a prediction").0;
            Curve { values: probes[0].iter().map(predict).collect(), fit: None }
        }
        Ok(_) => panic!("`{terms}` returned another kind of fit"),
        Err(error) => panic!("`{terms}` failed: {error:?}"),
    }
}

/// Require two curves that differ by at most `gap` and `edf` degrees of freedom.
#[track_caller]
fn assert_same(what: &str, one: &Curve, other: &Curve, [gap, edf]: [f64; 2]) {
    let range = one.values.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &v| {
        (low.min(v), high.max(v))
    });
    assert!(range.1 - range.0 > 0.3, "{what}: a flat curve shows nothing");
    let differences = one.values.iter().zip(&other.values).map(|(a, b)| (a - b).abs());
    let found = [
        differences.fold(0.0, f64::max),
        one.edf().zip(other.edf()).map_or(0.0, |(a, b)| (a - b).abs()),
    ];
    eprintln!("{what}: the curves differ by {:.1e}, the edf by {:.1e}", found[0], found[1]);
    assert_eq!(one.fit.is_some(), other.fit.is_some(), "{what}: two kinds of fit");
    assert!(found[0] <= gap && found[1] <= edf, "{what}: {found:?} is over {:?}", [gap, edf]);
}

/// Require smoothing parameters and a criterion that differ by at most the share `gap`.
#[track_caller]
fn assert_same_choice(what: &str, one: &Curve, other: &Curve, gap: f64) {
    let (one, other) = (one.fit(), other.fit());
    assert_eq!(one.lambdas.len(), other.lambdas.len(), "{what}: the numbers of penalties");
    for (a, b) in one.lambdas.iter().zip(&other.lambdas) {
        assert!((a / b).ln().abs() <= gap, "{what}: the smoothing parameters {a} and {b}");
    }
    let [a, b] = [one, other].map(|fit| fit.reml_score().expect("a criterion"));
    assert!((a - b).abs() <= gap * (1.0 + a.abs()), "{what}: the criteria {a} and {b}");
}

fn each(values: &[f64], map: impl Fn(f64) -> f64) -> Vec<f64> {
    values.iter().map(|&value| map(value)).collect()
}

/// The penalty or the smoothing parameter was once in units of the covariate (#1214,
/// #1215, #1392), and the null space of a thin plate depended on its origin (#1269).
#[test]
fn a_smooth_does_not_depend_on_the_units_and_the_origin_of_its_covariate() {
    let [x, y] = noisy_curve(400, 616, 0.2, |x| (TAU * x).sin());
    let probes = each(&grid(15), |u| 0.05 + 0.9 * u);
    let units: [(f64, f64); 4] = [(1e3, 0.0), (1e-3, 0.0), (1e6, 0.0), (1e-6, 0.0)];
    let years = (46.0, 1952.0);
    let cases: [(&str, f64, &[(f64, f64)]); 8] = [
        ("s(x, bs=\"cr\")", 1e-6, &units),
        ("s(x, double_penalty=false)", 1e-6, &units[..2]),
        ("s(x, bs=\"tps\")", 1e-4, &[(10.0, 0.0), (1e3, 0.0), (1e-2, 0.0), (1e-3, 0.0)]),
        ("s(x, bs=\"tps\")", 1e-5, &[(1.0, 1.0), (1.0, 10.0), (1.0, 50.0), (1.0, 100.0)]),
        ("s(x, bs=\"tps\")", 1e-3, &[(1.0, 1e3)]),
        ("s(x, bs=\"cr\")", 1e-3, &[(1.0, 1.0), (1.0, 1e3)]),
        ("s(x, bs=\"ps\", k=10)", 1e-3, &[(100.0, 0.0), years]),
        ("s(x, bs=\"ps\", k=10, double_penalty=false)", 1e-3, &[(100.0, 0.0), years]),
    ];
    for (terms, gap, maps) in cases {
        let fit = |unit: f64, origin: f64| {
            let [x, probes] = [&x, &probes].map(|values| each(values, |x| origin + unit * x));
            curve(terms, &[x], &y, &[probes])
        };
        let base = fit(1.0, 0.0);
        for &(unit, origin) in maps {
            let what = format!("{terms} of {origin} + {unit} x");
            assert_same(&what, &base, &fit(unit, origin), [gap, 1e-2]);
        }
    }
}

/// The two penalties of a P-spline leave a flat ridge in the criterion, and the search once
/// ended on another side of it for the mirror image (#1548). The five samples are from the
/// report; the third showed the error.
#[test]
fn a_smooth_of_the_mirror_image_is_the_mirror_image() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/datasets/refl1548");
    let probes = each(&grid(60), |u| 3.6 * u - 1.8);
    for sample in 0..5 {
        let path = folder.join(format!("seed{sample}.csv"));
        let [x, y] = ["x", "y"].map(|name| read_column(&path, name));
        let fit = |sign: f64| {
            let [x, probes] = [&x, &probes].map(|values| each(values, |x| sign * x));
            curve("s(x, bs=\"ps\")", &[x], &y, &[probes])
        };
        let (what, one, other) = (format!("sample {sample}"), fit(1.0), fit(-1.0));
        assert_same(&what, &one, &other, [1e-3, 1e-2]);
        assert_same_choice(&what, &one, &other, 2e-3);
    }
}

/// These kernels read distances alone. The covariates were once scaled one by one (#1818),
/// the range of the Matérn kernel started from the widths along the axes (#2252), and the
/// null space of the Duchon spline depended on the origin (#1375). The default Duchon spline
/// once had parts in the frame of the axes (#2319): now only rounding tells the turned fit.
#[test]
fn a_radial_smooth_does_not_depend_on_the_origin_and_the_axes() {
    // Three times as long as wide: a round cloud would hide a scale for each axis.
    let mut rng = TestRng::new(4242);
    let cloud: [Vec<f64>; 2] = [3.0, 1.0].map(|side| (0..320).map(|_| side * rng.unit()).collect());
    let y: Vec<f64> = (0..320)
        .map(|i| (cloud[0][i] - 1.5).powi(2) + (cloud[1][i] - 0.5).powi(2))
        .map(|square| 2.0 * (-square / 0.72).exp() + 0.1 * rng.normal())
        .collect();
    let u = grid(12);
    let probes: [Vec<f64>; 2] = [
        (0..144).map(|i| 1.15 + 0.7 * u[i / 12]).collect(),
        (0..144).map(|i| 0.35 + 0.3 * u[i % 12]).collect(),
    ];
    let turned = |[x, z]: &[Vec<f64>; 2], angle: f64| {
        let (sin, cos) = angle.sin_cos();
        let turn = |a: f64, b: f64| {
            x.iter().zip(z).map(|(x, z)| a * (x - 1.5) + b * (z - 0.5)).collect::<Vec<f64>>()
        };
        [turn(cos, -sin), turn(sin, cos)]
    };
    let moved = |points: &[Vec<f64>; 2], by: f64| [0, 1].map(|j| each(&points[j], |x| x + by));
    for terms in ["duchon(x, z, k=49)", "duchon(x, z)", "tps(x, z)", "matern(x, z)"] {
        let base = curve(terms, &cloud, &y, &probes);
        for angle in [0.4, FRAC_PI_3, 2.2] {
            let other = curve(terms, &turned(&cloud, angle), &y, &turned(&probes, angle));
            let what = format!("{terms} turned by {angle}");
            if terms == "duchon(x, z)" {
                assert_same(&what, &base, &other, [2e-8, 1e-7]);
                assert_same_choice(&what, &base, &other, 1e-7);
            } else {
                assert_same(&what, &base, &other, [1e-4, 1e-3]);
            }
        }
        if terms.starts_with("duchon") {
            for by in [10.0, 100.0, 1000.0] {
                let other = curve(terms, &moved(&cloud, by), &y, &moved(&probes, by));
                assert_same(&format!("{terms} moved by {by}"), &base, &other, [1e-6, 1e-4]);
            }
        }
    }
}

/// The covariance of a Gaussian fit is φ H⁻¹, so the variances of the fitted values add up to
/// φ tr(H⁻¹ XᵀX), which is φ times the degrees of freedom. A ridge added to H breaks this.
#[track_caller]
fn assert_the_variances_add_up(what: &str, curve: &Curve, rows: &[Vec<f64>]) {
    let rows: Vec<(usize, &[f64])> = rows.iter().map(Vec::as_slice).enumerate().collect();
    let model = curve.fit.as_ref().expect("a standard fit");
    let design = design_at(model, rows.len() + 1, &rows).to_dense();
    let covariance = curve.fit().beta_covariance().expect("a covariance");
    let total = (design.dot(covariance) * &design).sum();
    let edf = curve.edf().expect("degrees of freedom");
    let expected = curve.fit().standard_deviation.powi(2) * edf;
    let (least, greatest) = spectrum(covariance);
    assert!(least > 0.0, "{what}: the covariance has the eigenvalue {least:e}");
    let rounding = design.ncols() as f64 * f64::EPSILON * greatest / least;
    let gap = (total / expected - 1.0).abs();
    assert!(gap <= rounding, "{what}: {total} is not {expected}, off by {gap:e} > {rounding:e}");
}

/// Equal distances between knots were once resolved by the row (#1378). In the sample of
/// #2123 a loss of accuracy made the search stop early for one order of the rows only,
/// with 52 degrees of freedom in place of 13, and a ridge had shrunk the covariance.
#[test]
fn a_fit_does_not_depend_on_the_order_of_the_rows() {
    let [x, y] = noisy_curve(300, 7, 0.2, |x| (8.0 * x).sin() + 1.2 * x);
    let line = (vec![x], y, vec![grid(40)]);
    let mut rng = TestRng::new(23);
    let square: Vec<Vec<f64>> = (0..2).map(|_| (0..250).map(|_| rng.unit()).collect()).collect();
    let bump = |x: f64, z: f64| 1.5 * (-((x - 0.5).powi(2) + (z - 0.5).powi(2)) / 0.125).exp();
    let y: Vec<f64> =
        (0..250).map(|i| bump(square[0][i], square[1][i]) + 0.1 * rng.normal()).collect();
    let plane = (square.clone(), y, square);
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/te_2123_orig.csv");
    let report: Vec<Vec<f64>> = ["x", "z"].map(|name| read_column(&path, name)).to_vec();
    let report = (report.clone(), read_column(&path, "y"), report);
    for (terms, (covariates, y, probes), bounds) in [
        ("s(x, bs=\"tps\")", &line, [1e-4, 1e-2]),
        ("s(x, bs=\"cr\")", &line, [1e-4, 1e-2]),
        ("s(x, bs=\"ps\")", &line, [1e-4, 1e-2]),
        ("duchon(x, z, k=49)", &plane, [1e-7, 1e-6]),
        ("te(x, z)", &report, [1e-2, 0.5]),
    ] {
        let base = curve(terms, covariates, y, probes);
        for shuffle in 0..4 {
            let mut order: Vec<usize> = (0..y.len()).collect();
            for i in (1..order.len()).rev() {
                order.swap(i, rng.next_u64() as usize % (i + 1));
            }
            let shuffled = |values: &Vec<f64>| -> Vec<f64> {
                order.iter().map(|&i| values[i]).collect()
            };
            let covariates: Vec<Vec<f64>> = covariates.iter().map(shuffled).collect();
            let other = curve(terms, &covariates, &shuffled(y), probes);
            let what = format!("{terms}, shuffle {shuffle}");
            assert_same(&what, &base, &other, bounds);
            if terms == "te(x, z)" {
                assert_the_variances_add_up(&what, &other, &covariates);
            }
        }
    }
}

/// 1,000 noisy rows of a surface that is a sum of two curves and `product` times x z.
fn surface(seed: u64, product: f64) -> ([Vec<f64>; 2], Vec<f64>) {
    let mut rng = TestRng::new(seed);
    let points: [Vec<f64>; 2] = [0, 1].map(|_| (0..1000).map(|_| rng.unit()).collect());
    let y = (0..1000)
        .map(|i| (points[0][i], points[1][i]))
        .map(|(x, z)| (3.0 * x).sin() + 0.8 * z * z + (2.0 * z).cos() + product * x * z)
        .map(|mean| mean + 0.3 * rng.normal())
        .collect();
    (points, y)
}

#[test]
fn a_tensor_product_does_not_depend_on_the_units_of_one_margin() {
    let (points, y) = surface(1, 1.5);
    let moved = [points[0].clone(), each(&points[1], |z| 7.0 + 100.0 * z)];
    let [one, other] = [&points, &moved].map(|points| curve("te(x, z)", points, &y, points));
    assert_same("te(x, 7 + 100 z)", &one, &other, [1e-4, 1e-2]);
}

/// The search once ended at other smoothing parameters, and moved the fit by 2 to 10 % of
/// its range (#1593).
#[test]
fn a_fit_does_not_depend_on_the_order_of_the_terms_and_the_margins() {
    for (terms, swapped, product, gap) in [
        ("s(x) + s(z)", "s(z) + s(x)", 0.0, 1e-2),
        ("te(x, z, k=[8,8])", "te(z, x, k=[8,8])", 1.5, 1e-2),
        ("s(x) + s(z) + ti(x, z, k=[6,6])", "s(z) + s(x) + ti(z, x, k=[6,6])", 1.5, 1e-3),
    ] {
        for seed in [1, 3, 5] {
            let (points, y) = surface(seed, product);
            let [one, other] = [terms, swapped].map(|terms| curve(terms, &points, &y, &points));
            assert_same(&format!("{terms}, seed {seed}"), &one, &other, [gap, 0.5]);
        }
    }
}

/// The level with the first name has no column of its own beside the constant (#1593).
#[test]
fn a_fit_does_not_depend_on_the_names_of_the_levels() {
    let truths: [fn(f64) -> f64; 3] =
        [|x| 1.8 * (1.5 * x).sin(), |x| 0.9 * x, |x| 1.3 * (2.0 * x).cos()];
    let mut rng = TestRng::new(1593);
    let x: Vec<f64> = (0..900).map(|_| 6.0 * rng.unit() - 3.0).collect();
    let y: Vec<f64> =
        x.iter().enumerate().map(|(i, &x)| truths[i % 3](x) + 0.15 * rng.normal()).collect();
    for terms in ["g + s(x)", "g + s(x, by=g)"] {
        let fit = |names: [&str; 3]| {
            let g = (0..900).map(|i| names[i % 3].to_string()).collect();
            let data = table(&[("x", numbers(&x)), ("g", g), ("y", numbers(&y))]);
            let fit = fit_standard(&format!("y ~ {terms}"), &data, &config("gaussian"));
            let design = build_term_collection_design(data.values.view(), &fit.resolvedspec);
            let values = design.expect("the design").design.apply(&fit.fit.beta).to_vec();
            Curve { values, fit: Some(fit) }
        };
        let base = fit(["a", "b", "c"]);
        for names in [["b", "c", "a"], ["c", "a", "b"]] {
            assert_same(&format!("{terms}, {names:?}"), &base, &fit(names), [1e-3, 0.1]);
        }
    }
}

/// This smooth has one curvature penalty for each level. Beside a line its null-space ridge was
/// rebuilt from the penalty of the first level alone.
#[test]
fn a_sum_to_zero_smooth_beside_a_line_ignores_the_names_of_the_levels() {
    let mut rng = StdRng::seed_from_u64(3);
    let uniform = Uniform::new(0.0, 1.0).expect("an interval");
    let noise = Normal::new(0.0, 0.4).expect("a normal law");
    let mut levels = Vec::new();
    let [mut x, mut y, mut count] = [(); 3].map(|()| Vec::<f64>::new());
    for i in 0..360 {
        let level = [170, 290, 355].iter().filter(|&&end| i >= end).count();
        let at: f64 = uniform.sample(&mut rng);
        let line = [0.0, 0.8, -0.6, 0.3][level] + [0.5, -0.7, 1.1, 0.2][level] * at;
        let eta = (TAU * at).sin() + line;
        levels.push(level);
        x.push(at);
        count.push(Poisson::new((0.5 + 0.5 * eta).exp()).expect("a mean").sample(&mut rng));
        y.push(eta + noise.sample(&mut rng));
    }
    for (family, response) in [("gaussian", &y), ("poisson", &count)] {
        let predictor = |names: [&str; 4]| {
            let g = levels.iter().map(|&level| names[level].to_string()).collect();
            let data = table(&[("x", numbers(&x)), ("g", g), ("y", numbers(response))]);
            let fit = fit_standard("y ~ s(x, g, bs=sz) + x", &data, &config(family));
            fit.design.design.apply(&fit.fit.beta)
        };
        let named = predictor(["a", "b", "c", "d"]);
        let moved = &named - &predictor(["d", "c", "b", "a"]);
        let most = moved.iter().fold(0.0_f64, |most, value| most.max(value.abs()));
        assert!(most < 0.01 * named.std(0.0), "{family}: other names move the predictor by {most}");
    }
}

/// A fixed floor under the deviance once changed the smoothing parameter of a small response
/// (#1127), and the correction for that parameter once carried the dispersion twice (#582).
#[test]
fn a_gaussian_fit_moves_and_scales_with_its_response() {
    let [x, y] = noisy_curve(400, 615, 0.3, |x| (TAU * x).sin());
    let probes = each(&grid(25), |u| 0.02 + 0.96 * u);
    let fit = |unit: f64, level: f64| {
        let y = each(&y, |y| level + unit * y);
        let fit = fit_standard("y ~ s(x)", &dataset(&[("x", &x), ("y", &y)]), &config("gaussian"));
        let values = each(&eta_at(&fit, 2, &[(0, &probes)]), |value| (value - level) / unit);
        Curve { values, fit: Some(fit) }
    };
    let base = fit(1.0, 0.0);
    let reference = base.fit();
    let variances = |fit: &UnifiedFitResult| {
        [fit.beta_covariance(), fit.beta_covariance_corrected()]
            .map(|matrix| matrix.expect("a covariance").diag().to_vec())
    };
    let expected = variances(reference);
    let correction = expected[0].iter().zip(&expected[1]).map(|(a, b)| (b / a - 1.0).abs());
    assert!(correction.fold(0.0, f64::max) > 1e-6, "there is no correction to check");
    for unit in [1e8, 1e4, 1e2, 1e-2, 1e-4, 1e-5, 1e-6, 1e-8, 1e-13] {
        let scaled = fit(unit, 0.0);
        assert_same(&format!("{unit} y"), &base, &scaled, [1e-3, 1e-2]);
        let result = scaled.fit();
        for (found, wanted) in result.lambdas.iter().zip(&reference.lambdas) {
            assert!((found / wanted).ln().abs() < 5e-3, "{unit} y: λ = {found}, not {wanted}");
        }
        let scale = result.standard_deviation / (unit * reference.standard_deviation);
        assert!((scale - 1.0).abs() < 1e-4, "{unit} y: the residual scale is off by {scale}");
        for (found, wanted) in variances(result).iter().flatten().zip(expected.iter().flatten()) {
            let ratio = found / (unit * unit * wanted);
            assert!((ratio - 1.0).abs() < 1e-2, "{unit} y: a variance is off by {ratio}");
        }
    }
    assert_same("y + 1e4", &base, &fit(1.0, 1e4), [1e-6, 1e-4]);
    assert_same("1 + 1e-6 y", &base, &fit(1e-6, 1.0), [1e-3, 1e-2]);
}

/// The exact search for a quintic spline refused half of such samples, and took them again after
/// a constant was added.
#[test]
fn an_exact_quintic_fit_moves_with_its_response() {
    for seed in 0..6 {
        let [x, y] = noisy_curve(100, seed, 0.2, |x| (TAU * x).sin());
        let fit = |level: f64| {
            let terms = "s(x, degree=5, penalty_order=3, double_penalty=false)";
            let Curve { values, fit } =
                curve(terms, &[x.clone()], &each(&y, |y| level + y), &[grid(60)]);
            assert!(fit.is_none(), "this was not the exact solver");
            Curve { values: each(&values, |value| value - level), fit }
        };
        assert_same(&format!("sample {seed}"), &fit(0.0), &fit(1000.0), [1e-3, 0.0]);
    }
}

/// The variance of a row is the dispersion over its weight. A constant times every weight once
/// changed the smoothing parameter (#877).
#[test]
fn a_constant_times_every_weight_goes_into_the_dispersion() {
    let [x, noise] = noisy_curve(300, 81, 0.3, |_| 0.0);
    let mut rng = TestRng::new(877);
    let weights: Vec<f64> = x.iter().map(|_| 0.5 + 1.5 * rng.unit()).collect();
    let y: Vec<f64> =
        (0..300).map(|i| (TAU * x[i]).sin() + noise[i] / weights[i].sqrt()).collect();
    let config = FitConfig { weight_column: Some("w".to_string()), ..config("gaussian") };
    let fit = |factor: f64| {
        let data = dataset(&[("x", &x), ("y", &y), ("w", &each(&weights, |w| factor * w))]);
        let fit = fit_standard("y ~ s(x)", &data, &config);
        Curve { values: eta_at(&fit, 3, &[(0, &grid(40))]), fit: Some(fit) }
    };
    let errors = |curve: &Curve| curve.fit().beta_standard_errors().expect("standard errors");
    let base = fit(1.0);
    for factor in [1e-3, 7.0, 1e3] {
        let other = fit(factor);
        assert_same(&format!("{factor} w"), &base, &other, [1e-5, 1e-3]);
        for (one, scaled) in base.fit().lambdas.iter().zip(&other.fit().lambdas) {
            let off = (scaled / (factor * one)).ln().abs();
            assert!(off < 1e-2, "{factor} w: λ is {scaled}, not {factor} times {one}");
        }
        for (one, scaled) in errors(&base).iter().zip(&errors(&other)) {
            assert!((scaled / one - 1.0).abs() < 1e-4, "{factor} w: the error {scaled}, not {one}");
        }
    }
}

/// The dispersion counts the rows and not their weights, so equal rows in place of a weight give
/// the same line with other errors (#1617, #1618). The dispersion of counts is known: there
/// `poisson_integer_weights_fit_the_replicated_rows` asks for the same fit.
#[test]
fn equal_rows_in_place_of_a_weight_change_the_errors_only() {
    let mut rng = TestRng::new(80);
    let x: Vec<f64> = (0..300).map(|_| rng.unit()).collect();
    let y: Vec<f64> = x.iter().map(|x| 2.0 + 1.5 * x + 0.7 * rng.normal()).collect();
    let copies = |i: usize| 1 + i % 3;
    let weights: Vec<f64> = (0..300).map(|i| copies(i) as f64).collect();
    let repeated = |values: &[f64]| -> Vec<f64> {
        (0..300).flat_map(|i| vec![values[i]; copies(i)]).collect()
    };
    let formula = "y ~ linear(x, double_penalty=false)";
    let weighted = FitConfig { weight_column: Some("w".to_string()), ..config("gaussian") };
    let data = dataset(&[("x", &x), ("y", &y), ("w", &weights)]);
    let one = fit_standard(formula, &data, &weighted).fit;
    let data = dataset(&[("x", &repeated(&x)), ("y", &repeated(&y))]);
    let other = fit_standard(formula, &data, &config("gaussian")).fit;
    let errors = |fit: &UnifiedFitResult| fit.beta_standard_errors().expect("standard errors");
    // Two coefficients, 300 rows with the weights and 600 without.
    let expected = (598.0_f64 / 298.0).sqrt();
    for ((a, b), ratio) in one.beta.iter().zip(&other.beta).zip(errors(&one) / errors(&other)) {
        assert!((a - b).abs() < 1e-9, "the coefficients {a} and {b}");
        assert!((ratio - expected).abs() < 1e-6, "the errors differ by {ratio}, not {expected}");
    }
}

/// The conditions for a minimum under a constraint have the units of the response. They were
/// once compared with a fixed number, and a large response was refused.
#[test]
fn a_shaped_fit_scales_with_its_response() {
    let [x, y] = noisy_curve(300, 1, 0.4, |x| (1.0 + 10.0 * x).ln());
    let fit = |unit: f64| {
        let y = each(&y, |y| unit * y);
        let Curve { values, fit } =
            curve("s(x, shape=monotone_increasing)", &[x.clone()], &y, &[grid(60)]);
        Curve { values: each(&values, |value| value / unit), fit }
    };
    let base = fit(1.0);
    for unit in [1e6, 1e-6] {
        assert_same(&format!("{unit} y"), &base, &fit(unit), [2e-3, 1e-2]);
    }
}

/// The least sigma was once a fixed number in raw units (#884).
#[test]
fn a_location_scale_fit_scales_with_its_response() {
    let wave = |x: f64| (TAU * x).sin();
    let [x, noise] = noisy_curve(200, 42, 1.0, |_| 0.0);
    let y: Vec<f64> =
        x.iter().zip(&noise).map(|(&x, z)| wave(x) + (0.3 + 0.2 * wave(x)) * z).collect();
    let noise_formula = Some("1 + s(x, bs='tps')".to_string());
    let config = FitConfig { noise_formula, ..config("gaussian") };
    let sigma = |unit: f64| -> Vec<f64> {
        let data = dataset(&[("x", &x), ("y", &each(&y, |y| unit * y))]);
        let fit = fit_from_formula("y ~ s(x, bs='tps')", &data, &config).expect("a fit");
        let FitResult::GaussianLocationScale(fit) = fit else {
            panic!("not a Gaussian location-scale fit");
        };
        let GaussianLocationScaleFitResult { fit, response_scale, sigma_floor, .. } = fit;
        let floor = response_scale * sigma_floor;
        assert!(floor > 0.0, "the least sigma is {floor}");
        let design = build_term_collection_design(data.values.view(), &fit.noisespec_resolved);
        let noise = &fit.fit.block_by_role(BlockRole::Scale).expect("a scale block").beta;
        let eta = design.expect("the design of sigma").design.apply(noise);
        let sigma = eta.iter().map(|eta| floor + eta.exp());
        [floor].into_iter().chain(sigma).map(|sigma| sigma / unit).collect()
    };
    let base = sigma(1.0);
    for unit in [1e-4, 0.05, 1e4] {
        for (found, wanted) in sigma(unit).iter().zip(&base) {
            assert!((found / wanted - 1.0).abs() < 1e-6, "{unit} y: {found}, not {wanted}");
        }
    }
}
