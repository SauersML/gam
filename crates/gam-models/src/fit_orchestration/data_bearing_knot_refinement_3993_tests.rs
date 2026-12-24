//! #3993: the adaptive open B-spline refines along data-bearing intervals.
//!
//! A covariate stretched by one outlier (`x ~ U(0, 1)` plus `x = 1e6`) puts
//! every uniform knot in the data-free span, and uniform `2K + 1` refinement
//! needs about `log2(1e6) = 20` levels before the bulk gains a single knot.
//! [`BSplineKnotPlacement::Refined`] splits only the intervals that hold two
//! distinct values, each at its coarsest separating dyadic point. These tests pin
//! the chain's properties (uniform on covered data, nested in `K`, the bulk
//! resolved) and the issue's end-to-end reproducer.

use super::fit_from_formula;
use super::request::{FitConfig, FitResult, StandardFitResult};
use csv::StringRecord;
use gam_data::encode_recordswith_inferred_schema;
use gam_terms::basis::{
    BSplineBasisSpec, BSplineBoundaryConditions, BSplineIdentifiability, BSplineKnotPlacement,
    BSplineKnotSpec, RealizedKnotPlacement, build_bspline_basis_1d, generate_full_knot_vector,
};
use gam_terms::smooth::build_term_collection_design;
use ndarray::{Array1, Array2};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Uniform};

const DEGREE: usize = 3;
/// The number of even knots the chain begins with.
const ROOT: usize = 7;

fn outlier_covariate(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = StdRng::seed_from_u64(seed);
    let unif = Uniform::new(0.0_f64, 1.0).expect("the unit interval is a valid uniform range");
    let mut x: Vec<f64> = (0..n).map(|_| unif.sample(&mut rng)).collect();
    x[0] = 1.0e6;
    x
}

/// The chain's first `num_internal_knots` internal knots.
fn chain_internal_knots(x: &[f64], num_internal_knots: usize) -> Vec<f64> {
    chain(x, num_internal_knots).0
}

/// The same, with the name of where they are.
fn chain(x: &[f64], num_internal_knots: usize) -> (Vec<f64>, RealizedKnotPlacement) {
    let spec = BSplineBasisSpec {
        degree: DEGREE,
        penalty_order: 2,
        knotspec: BSplineKnotSpec::Automatic {
            num_internal_knots,
            placement: BSplineKnotPlacement::Refined { root: Some(ROOT) },
            adaptive: false,
        },
        double_penalty: false,
        identifiability: BSplineIdentifiability::None,
        boundary_conditions: BSplineBoundaryConditions::default(),
    };
    let data = Array1::from_vec(x.to_vec());
    // SAFETY: test helper; a chain that cannot build, or builds a basis other
    // than the 1-D B-spline it was asked for, is a fixture defect.
    let built = build_bspline_basis_1d(data.view(), &spec)
        .unwrap_or_else(|e| panic!("chain at K={num_internal_knots}: {e:?}"));
    let BSplineKnotSpec::Placed { knots, placement } = built.spec.knotspec else {
        panic!("expected an open B-spline");
    };
    assert_eq!(knots.len(), num_internal_knots + 2 * (DEGREE + 1));
    (knots.slice(ndarray::s![DEGREE + 1..knots.len() - DEGREE - 1]).to_vec(), placement)
}

#[test]
fn chain_is_the_uniform_refinement_on_covered_data_3993() {
    // Every interval of a level holds more values than any of the next, so
    // `2^j - 1` knots are exactly the uniform grid (#3078's designs).
    let x: Vec<f64> = (0..=2000).map(|i| i as f64 / 2000.0).collect();
    for k in [1, 3, 7, 15, 31, 63] {
        let chain = chain_internal_knots(&x, k);
        let uniform = generate_full_knot_vector((0.0, 1.0), k, DEGREE).expect("uniform grid");
        let uniform = &uniform.as_slice().unwrap()[DEGREE + 1..uniform.len() - DEGREE - 1];
        for (a, b) in chain.iter().zip(uniform) {
            // Midpoint bisection and `min + i h` round differently; both are
            // within a few ulps of the exact dyadic point on [0, 1].
            assert!((a - b).abs() <= 4.0 * f64::EPSILON, "K={k}: {a} vs {b}");
        }
    }
}

/// #4666: `knot_placement=uniform` gives a chain's knots while they are even, also far from zero.
/// Its name says so, and is another one when they are not.
#[test]
fn a_chain_is_called_uniform_while_its_knots_are_even_4666() {
    use RealizedKnotPlacement::{Refined, Uniform};
    for (start, width) in [(0.0, 1.0), (-0.3, 0.7), (1.7e9, 3.1), (1e-9, 1e-9)] {
        let x: Vec<f64> = (0..=2000).map(|i| start + width * f64::from(i) / 2000.0).collect();
        for k in [3, ROOT, 15, 31, 63] {
            assert_eq!(chain(&x, k).1, Uniform, "{start} + {width}, K={k}");
        }
        assert_eq!(chain(&x, 20).1, Refined, "{start} + {width}");
    }
    // No row left of the middle of an interval: its knot is elsewhere, by few steps of rounding.
    let x: Vec<f64> = (0..=1000)
        .map(|i| f64::from(i) / 1000.0)
        .filter(|share| !(0.39..0.51).contains(share))
        .map(|share| 1.7e9 + 1e-4 * share)
        .collect();
    assert_eq!(chain(&x, 2 * ROOT + 1).1, Refined);
    let x = outlier_covariate(300, 3993);
    assert_eq!(chain(&x, ROOT).1, Uniform);
    assert_eq!(chain(&x, 15).1, Refined);
}

#[test]
fn chain_is_nested_in_the_knot_count_3993() {
    let x = outlier_covariate(300, 3993);
    let mut previous = chain_internal_knots(&x, ROOT);
    for k in ROOT + 1..=60 {
        let next = chain_internal_knots(&x, k);
        assert!(
            previous.iter().all(|knot| next.contains(knot)),
            "the chain at K={k} must keep every knot of K={}",
            k - 1
        );
        previous = next;
    }
}

#[test]
fn chain_spends_its_knots_on_the_bulk_3993() {
    let x = outlier_covariate(300, 3993);
    // The even knots lie between the bulk and the outlier, and all later ones part the bulk.
    assert!(chain_internal_knots(&x, ROOT).iter().all(|&knot| knot > 1.0));
    for k in [15, 60] {
        let knots = chain_internal_knots(&x, k);
        let bulk = knots.iter().filter(|&&knot| knot < 1.0).count();
        assert_eq!(bulk, k - ROOT, "{knots:?}");
    }
    // The chain reaches the support bound K = u - degree - 1.
    let mut distinct = x.clone();
    distinct.sort_by(f64::total_cmp);
    distinct.dedup();
    let support = distinct.len() - DEGREE - 1;
    let saturated = chain_internal_knots(&x, support);
    assert!(saturated.windows(2).all(|w| w[0] < w[1]));
}

fn fit_on_bulk_grid(formula: &str, x: &[f64], y: &[f64], grid: &[f64]) -> (Vec<f64>, f64) {
    let headers: Vec<String> = ["x", "y"].iter().map(|s| s.to_string()).collect();
    let rows = x
        .iter()
        .zip(y)
        .map(|(a, b)| StringRecord::from(vec![a.to_string(), b.to_string()]))
        .collect();
    let ds = encode_recordswith_inferred_schema(headers, rows).expect("encode");
    let col = ds.column_map()["x"];
    let cfg = FitConfig {
        family: Some("gaussian".to_string()),
        ..FitConfig::default()
    };
    // SAFETY: test helper; the outlier design is a Gaussian standard fit by
    // construction, so a refusal or another result kind is a fixture defect.
    let result = fit_from_formula(formula, &ds, &cfg)
        .unwrap_or_else(|e| panic!("{formula} must fit the outlier design: {e:?}"));
    let StandardFitResult {
        fit, resolvedspec, ..
    } = match result {
        FitResult::Standard(s) => s,
        _ => panic!("expected Standard fit"),
    };
    let edf = fit.edf_total().expect("edf_total");
    let mut mat = Array2::<f64>::zeros((grid.len(), ds.headers.len()));
    for (row, &g) in grid.iter().enumerate() {
        mat[[row, col]] = g;
    }
    let design = build_term_collection_design(mat.view(), &resolvedspec).expect("grid design");
    let predicted: Array1<f64> = design.design.matrixvectormultiply(&fit.beta);
    (predicted.to_vec(), edf)
}

/// Waves of one length along a skewed covariate reach into its thin tail. A smooth without a size
/// follows them there as well as one with even knots. So does one with a given number of knots,
/// which are at the quantiles first and change to even ones.
#[test]
fn a_smooth_follows_waves_into_a_thin_tail() {
    let mut rng = StdRng::seed_from_u64(20);
    let normal = Normal::new(0.0_f64, 1.0).expect("a positive spread");
    let x: Vec<f64> = (0..3000).map(|_| (1.2 * normal.sample(&mut rng)).exp()).collect();
    let truth = |x: f64| (0.5 * std::f64::consts::PI * x).sin();
    let y: Vec<f64> = x.iter().map(|&x| truth(x) + 0.3 * normal.sample(&mut rng)).collect();
    let error = |formula: &str| {
        let (fitted, _) = fit_on_bulk_grid(formula, &x, &y, &x);
        let squares = fitted.iter().zip(&x).map(|(fitted, &x)| (fitted - truth(x)).powi(2));
        (squares.sum::<f64>() / x.len() as f64).sqrt()
    };
    let (default, even) = (error("y ~ s(x)"), error("y ~ s(x, knot_placement=uniform)"));
    assert!(default < 1.1 * even, "{default} beside {even} with even knots");
    let [given, even, quantile] = ["", ", knot_placement=uniform", ", knot_placement=quantile"]
        .map(|placement| error(&format!("y ~ s(x, k=90{placement})")));
    assert!(given < 1.01 * even, "{given} beside {even} with 86 even knots");
    assert!(even < 0.5 * quantile, "{even} beside {quantile} with 86 knots at quantiles");
}

#[test]
fn default_smooth_resolves_the_bulk_behind_an_outlier_3993() {
    (0..8).for_each(resolves_the_bulk);
}

fn resolves_the_bulk(seed: u64) {
    let n = 300usize;
    let sigma = 0.2f64;
    let x = outlier_covariate(n, seed);
    let mut rng = StdRng::seed_from_u64(39930 + seed);
    let noise = Normal::new(0.0, sigma).expect("a positive noise");
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| (6.0 * xi).sin() + noise.sample(&mut rng))
        .collect();
    let grid: Vec<f64> = (0..50).map(|i| 0.05 + 0.9 * i as f64 / 49.0).collect();
    let rmse = |predicted: &[f64]| {
        (predicted
            .iter()
            .zip(&grid)
            .map(|(p, g)| (p - (6.0 * g).sin()).powi(2))
            .sum::<f64>()
            / grid.len() as f64)
            .sqrt()
    };
    let (default_fit, edf_default) = fit_on_bulk_grid("y ~ s(x)", &x, &y, &grid);
    let (quantile_fit, edf_quantile) =
        fit_on_bulk_grid("y ~ s(x, knot_placement=quantile)", &x, &y, &grid);
    let (rmse_default, rmse_quantile) = (rmse(&default_fit), rmse(&quantile_fit));
    let (given_fit, edf_given) = fit_on_bulk_grid("y ~ s(x, k=12)", &x, &y, &grid);
    let rmse_given = rmse(&given_fit);
    // Each resolved fit's error about the truth has the variance scale
    // sigma * sqrt(edf / n) (the mean of the smoother's pointwise variance
    // sigma^2 tr(A) / n), so by the triangle inequality the two RMSEs differ
    // by at most the sum of those scales when both resolve the bulk. A basis
    // with no knot in the bulk is flat there, off by the truth's own spread
    // (about 0.6), far outside this bound.
    let bound = |edf: f64| {
        rmse_quantile + sigma * ((edf / n as f64).sqrt() + (edf_quantile / n as f64).sqrt())
    };
    assert!(
        rmse_given <= bound(edf_given),
        "set {seed}: s(x, k=12) has rmse {rmse_given:.4} beside {rmse_quantile:.4} at quantiles"
    );
    let bound = bound(edf_default);
    eprintln!(
        "#3993 outlier design {seed}: default rmse={rmse_default:.4} (edf {edf_default:.2}), \
         quantile rmse={rmse_quantile:.4} (edf {edf_quantile:.2}), bound={bound:.4}"
    );
    assert!(
        rmse_default <= bound,
        "set {seed}: default s(x) rmse {rmse_default:.4} exceeds the quantile fit's {rmse_quantile:.4} \
         plus the variance scale (bound {bound:.4})"
    );
}
