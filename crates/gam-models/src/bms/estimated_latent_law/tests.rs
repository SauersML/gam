//! Whether the law of a score moves on the marginal-index span, and the finite laws that follow it
//! by context.

use super::super::gradient_paths::empirical_intercept;
use super::super::test_support::assert_uniform;
use super::*;
use gam_test_support::calibration::{COVERAGE_FALSE_POSITIVE_RATE, CalibrationRng};
use gam_test_support::rng::TestRng;
use std::f64::consts::{FRAC_PI_2, TAU};

/// The tests of 2000 rows with a curved mean, `z = a/2 − 0.6 a² + (1 + slope·a)·e` for
/// `a ~ U(−√3, √3)`. The error `e` is 2 one time in five and else −½: mean zero, variance one and
/// skewness 3/2.
fn evidence_under_a_curved_mean(rng: &mut CalibrationRng, slope: f64) -> ConditionalLawEvidence {
    const ROWS: usize = 2000;
    let mut span = Array2::zeros((ROWS, 1));
    let mut weights = Array1::zeros(ROWS);
    let z = Array1::from_shape_fn(ROWS, |i| {
        let a = 3.0_f64.sqrt() * (2.0 * rng.uniform_open01() - 1.0);
        let e = if rng.uniform_open01() < 0.2 { 2.0 } else { -0.5 };
        span[[i, 0]] = a;
        weights[i] = 0.5 + rng.uniform_open01();
        0.5 * a - 0.6 * a * a + (1.0 + slope * a) * e
    });
    conditional_law_evidence(&z, &weights, Some(span.view())).expect("three tests")
}

/// The variance is tested on what the fitted mean leaves (#3335). Around the pooled mean the curve
/// hid this slope, and one replicate in a hundred saw it. Here the score has the noncentrality 70,
/// and a miss at the level of 1e-3 the probability 2e-7.
#[test]
fn a_moving_variance_is_seen_under_a_curved_mean_3335() {
    let mut rng = CalibrationRng::new(0x3335_0001);
    for replicate in 0..200 {
        let evidence = evidence_under_a_curved_mean(&mut rng, 0.2);
        assert!(
            ConditionalLawEvidence::fires(evidence.variance_p_value, evidence.alpha),
            "{replicate}: {}",
            evidence.summary()
        );
    }
}

/// Where neither moves, the tests of the variance and of the skewness have their level (#3335):
/// around the pooled mean the curve looks like a moving variance, and with the fitted mean taken as
/// known the score has another variance.
#[test]
fn the_tests_of_the_moments_keep_their_level_under_a_curved_mean_3335() {
    let mut rng = CalibrationRng::new(0x3335_0002);
    let (variance, skewness) = (0..1000)
        .map(|_| {
            let evidence = evidence_under_a_curved_mean(&mut rng, 0.0);
            let tested = "a direction to test";
            (evidence.variance_p_value.expect(tested), evidence.skewness_p_value.expect(tested))
        })
        .unzip();
    assert_uniform("variance", variance, COVERAGE_FALSE_POSITIVE_RATE);
    assert_uniform("skewness", skewness, COVERAGE_FALSE_POSITIVE_RATE);
}

/// A column that is zero on every row, such as a B-spline whose support holds no data, changes no
/// p-value. Its entry of the pseudo-inverse overflowed, and the mean stage it carries was `0·∞`.
#[test]
fn a_zero_column_does_not_change_the_conditional_law_tests() {
    const ROWS: usize = 240;
    let at = |i: usize| i as f64 / ROWS as f64;
    let span = Array2::from_shape_fn((ROWS, 3), |(i, j)| [at(i), (9.0 * at(i)).sin(), 0.0][j]);
    let z = Array1::from_shape_fn(ROWS, |i| at((i * 101) % ROWS) - 0.5 + 0.3 * at(i));
    let evidence = |span: ArrayView2<'_, f64>| {
        let evidence = conditional_law_evidence(&z, &Array1::ones(ROWS), Some(span));
        let evidence = evidence.expect("three tests");
        [evidence.mean_p_value, evidence.variance_p_value, evidence.skewness_p_value]
            .map(|p| p.expect("a direction to test"))
    };
    let without = evidence(span.slice(s![.., ..2]));
    for (with, without) in evidence(span.view()).into_iter().zip(without) {
        assert!((with - without).abs() <= 1e-9 * without, "{with} vs {without}");
    }
}

fn law(nodes: &[f64], weights: &[f64]) -> EmpiricalZGrid {
    EmpiricalZGrid::new(nodes.to_vec(), weights.to_vec(), "a test").expect("a law")
}

/// The law of a row is a continuous function of its covariates (#2926). Every path crosses a point
/// where the nearest centres have no order: two of them change places at the last rank that enters
/// a mixture, or all are equally far and every truncated weight is zero. The steepest slope of the
/// anchor and of the risk along it stays as it is when the step shrinks tenfold.
#[test]
fn a_local_law_is_continuous_where_centres_change_places_2926() {
    const SLOPE: f64 = 1.2;
    // Three nodes for each context, all different, and the pooled law.
    let laws = |contexts: usize| {
        let mut laws: Vec<_> = (0..contexts)
            .map(|context| {
                let (shift, tilt) = (0.45 * context as f64, 0.1 + 0.08 * context as f64);
                let nodes = [shift - 1.5, shift - 0.2, 2.0 * shift + 0.9];
                law(&nodes, &[tilt, 0.6 - tilt, 0.4])
            })
            .collect();
        laws.push(law(&[-1.0, 0.0, 1.0], &[0.25, 0.5, 0.25]));
        laws
    };
    let triangle = (vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![0.0, 1.0]], laws(3), 2);
    let corner = |j: usize| FRAC_PI_2 + TAU * j as f64 / 5.0;
    let corners = (0..5).map(|j| vec![corner(j).cos(), corner(j).sin()]).collect();
    let pentagon = (corners, laws(5), 4);

    let second = |s: f64| {
        nearest_centres(&[0.2, 0.2 + s], &triangle.0, triangle.2).expect("the nearest centres")[1].0
    };
    assert_ne!(second(-1e-5), second(1e-5));
    for (what, (centers, laws, top_k), origin, direction) in [
        ("two of three change places", &triangle, [0.2, 0.2], [0.0, 1.0]),
        ("three equally far", &triangle, [0.5, 0.5], [1.0, 0.37]),
        ("five equally far", &pentagon, [0.0, 0.0], [1.0, 0.0]),
    ] {
        let length = f64::hypot(direction[0], direction[1]);
        let at = |s: f64| {
            let point = [0, 1].map(|k| origin[k] + s * direction[k] / length);
            let resolution = LocalLawResolution { bandwidth: 0.5, floor: 1e-3 };
            let mixture = local_empirical_mixture_for_point(&point, centers, *top_k, resolution)
                .expect("a mixture");
            let law = combine_empirical_grids(laws, &mixture).expect("a law");
            let anchor = empirical_intercept(-0.3, SLOPE, 1.0, &law.nodes, &law.weights)
                .expect("an anchor");
            [anchor, normal_cdf(anchor + SLOPE * 0.4)]
        };
        let steepest = |h: f64| {
            (-100..=100).fold([0.0_f64; 2], |steepest, step| {
                let s = 2e-4 * f64::from(step);
                let (left, right) = (at(s - 0.5 * h), at(s + 0.5 * h));
                [0, 1].map(|k| steepest[k].max((right[k] - left[k]).abs() / h))
            })
        };
        let (coarse, fine) = (steepest(1e-4), steepest(1e-5));
        let steady = |k: usize| fine[k] <= 1.1 * coarse[k] + 1e-6;
        assert!(steady(0) && steady(1), "{what}: {coarse:?}, then {fine:?}");
    }
}

/// A bin that holds one value has that value as its node, up to rounding on either side. Several
/// such bins in a row gave a node one ulp below the one before it, which a law refuses (#2926).
#[test]
fn a_tie_over_several_bins_keeps_the_nodes_in_order_2926() {
    const ROWS: usize = 4000;
    let mut rng = TestRng::new(0x2926_0071_E000_0001);
    let z = Array1::from_shape_fn(ROWS, |row| match row {
        0..400 => -2.0 + 1e-3 * row as f64,
        400..3600 => -0.709_314_748_167_235_8,
        _ => 1.0 + 1e-3 * row as f64,
    });
    let weights = Array1::from_shape_simple_fn(ROWS, || 0.25 + rng.unit());
    let law = build_empirical_law_on_own_axis(z.view(), weights.view(), 65, "a tied score")
        .expect("a law");
    assert!(law.nodes.is_sorted(), "{:?}", law.nodes);
}

/// Passes that skip rows end on the contexts and centres of passes that compare every row with
/// every centre, to the last bit. Few distinct values and repeated starting centres put rows
/// exactly as far from two centres; the first of them has the row.
#[test]
fn skipping_rows_changes_no_context_and_no_centre() {
    const ROWS: usize = 3000;
    // Covariates, distinct values of each (none: continuous), and contexts.
    for (dim, levels, contexts) in [
        (1, Some(9), 5),
        (2, Some(3), 6),
        (2, Some(5), 9),
        (6, Some(4), 24),
        (1, None, 12),
        (5, None, 40),
    ] {
        let mut rng = TestRng::new(0x7135);
        let points = Array2::from_shape_simple_fn((ROWS, dim), || match levels {
            Some(levels) => (rng.unit() * f64::from(levels)).floor(),
            None => rng.unit(),
        });
        let weights = Array1::from_shape_simple_fn(ROWS, || {
            if rng.unit() < 0.1 { 0.0 } else { 0.5 + rng.unit() }
        });
        let active: Vec<usize> = (0..ROWS).filter(|&row| weights[row] > 0.0).collect();
        let start: Vec<Vec<f64>> =
            active[..contexts].iter().map(|&row| points.row(row).to_vec()).collect();

        let mut every = start.clone();
        let mut expected = vec![usize::MAX; active.len()];
        let (mut ties, mut passes) = (0, 0);
        for _ in 0..LOCAL_LAW_MAX_LLOYD_PASSES {
            passes += 1;
            let mut nearest = |&row: &usize| {
                let distance = |center: &Vec<f64>| squared_distance(points.row(row), center);
                let distances: Vec<f64> = every.iter().map(distance).collect();
                let least = distances.iter().copied().fold(f64::INFINITY, f64::min);
                ties += usize::from(distances.iter().filter(|&&d| d == least).count() > 1);
                distances.iter().position(|&d| d == least).expect("a nearest centre")
            };
            let next: Vec<usize> = active.iter().map(&mut nearest).collect();
            let moved = next != expected;
            expected = next;
            recompute_centers(&points, &weights, &active, expected.iter().copied(), &mut every);
            if !moved {
                break;
            }
        }
        assert!(passes > 2, "no row moves in {dim} covariates");
        assert!(levels.is_none() || ties > 0, "no ties in {dim} covariates");

        let mut centers = start;
        let found = lloyd(&points, &weights, &active, &mut centers);
        assert_eq!(found, expected, "{dim} covariates, levels {levels:?}");
        let bits = |centers: &[Vec<f64>]| -> Vec<u64> {
            centers.iter().flatten().map(|x| x.to_bits()).collect()
        };
        assert_eq!(bits(&centers), bits(&every), "{dim} covariates, levels {levels:?}");
    }
}

/// The law of a row has every node once, in ascending order, with the weights of all laws that
/// share it, and nothing of a centre whose kernel weight is zero (#2926).
#[test]
fn a_mixture_of_laws_joins_the_nodes_they_share_2926() {
    let laws = [
        law(&[-1.0, 0.0, 2.0], &[0.25, 0.5, 0.25]),
        law(&[-1.0, 1.0, 2.0], &[0.5, 0.25, 0.25]),
        law(&[5.0, 6.0], &[0.5, 0.5]),
    ];
    let mixed = combine_empirical_grids(&laws, &[(1, 0.25), (0, 0.75), (2, 0.0)]);
    let want = law(&[-1.0, 0.0, 1.0, 2.0], &[0.3125, 0.375, 0.0625, 0.25]);
    assert_eq!(mixed, Ok(want));
}
