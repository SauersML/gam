use super::{
    AsymmetrySteps, ExpectileSignCycle, expectile_kkt_residual, weighted_empirical_expectile,
};
use gam_linalg::matrix::{DenseDesignMatrix, DesignMatrix};
use ndarray::{Array1, array};

#[test]
fn brent_detector_finds_fixed_sign_state() {
    let mut detector = ExpectileSignCycle::default();
    let sign = vec![true, false, true, true];
    assert_eq!(detector.observe(&sign), None);
    assert_eq!(detector.observe(&sign), Some(1));
}

#[test]
fn brent_detector_finds_longer_cycle_without_storing_history() {
    let mut detector = ExpectileSignCycle::default();
    let cycle = [
        vec![true, false, false],
        vec![false, true, false],
        vec![false, false, true],
    ];
    let mut detected = None;
    for sign in cycle.iter().cycle().take(9) {
        detected = detector.observe(sign);
        if detected.is_some() {
            break;
        }
    }
    assert_eq!(detected, Some(3));
    assert_eq!(detector.anchor.as_ref().map(Vec::len), Some(3));
}

/// Move the rows from `start` until each residual vanishes or agrees with the
/// endpoint its row is at. The box is `[0.05, 0.95]`, a positive residual asks
/// for the upper end, and `newton` gets the free rows.
fn asymmetries_from<const ROWS: usize>(
    start: [f64; ROWS],
    residual: impl Fn(&Array1<f64>) -> [f64; ROWS],
    newton: impl Fn(&Array1<f64>, &[usize]) -> Array1<f64>,
) -> (Array1<f64>, usize) {
    let mut at = Array1::from_iter(start);
    let mut steps = AsymmetrySteps::new(0.05, 0.95);
    for iteration in 0..200 {
        let r = residual(&at);
        let target = Array1::from_iter(r.map(|r| if r > 0.0 { 0.95 } else { 0.05 }));
        let free: Vec<usize> = (0..ROWS).filter(|&i| at[i] != target[i]).collect();
        if free.iter().all(|&i| r[i].abs() <= 1.0e-9) {
            return (at, iteration);
        }
        let defect = |worst: f64, &i: &usize| worst.max((r[i] * (at[i] - target[i])).abs());
        let kkt = free.iter().fold(0.0, defect);
        let step = newton(&at, &free);
        steps.advance(&mut at, &target, &free, &step, kkt);
    }
    panic!("no solution after 200 iterations; the last asymmetries were {at}");
}

/// Two rows with the residuals `-slope·(at - roots)`, moved with the exact
/// Newton step of the free ones.
fn linear_pair(start: [f64; 2], slope: [[f64; 2]; 2], roots: [f64; 2]) -> (f64, usize) {
    let residual = |at: &Array1<f64>| {
        slope.map(|[a, b]| -(a * (at[0] - roots[0]) + b * (at[1] - roots[1])))
    };
    let newton = |at: &Array1<f64>, free: &[usize]| {
        let r = residual(at);
        let [[a, b], [c, d]] = slope;
        match free {
            &[i] => array![r[i] / slope[i][i]],
            _ => array![d * r[0] - b * r[1], a * r[1] - c * r[0]] / (a * d - b * c),
        }
    };
    let (at, iterations) = asymmetries_from(start, residual, newton);
    let error = (at[0] - roots[0]).abs().max((at[1] - roots[1]).abs());
    (error, iterations)
}

#[test]
fn a_row_whose_residual_never_turns_goes_to_its_own_endpoint() {
    // The row's weight shrinks a negative residual, so Newton points up and
    // the solution is the lower end.
    let residual = |a: &Array1<f64>| [-1.0 / (1.0 + a[0])];
    let newton = |a: &Array1<f64>, _: &[usize]| a + 1.0;
    for start in [0.95, 0.5] {
        assert_eq!(asymmetries_from([start], residual, newton), (array![0.05], 1));
    }
}

#[test]
fn a_row_whose_newton_steps_leave_the_box_both_ways_still_finds_its_root() {
    // Flat at both ends and steep at the root: from either end the tangent
    // reaches past the other one.
    let residual = |a: &Array1<f64>| [-(20.0 * (a[0] - 0.3)).tanh()];
    let newton = |a: &Array1<f64>, _: &[usize]| {
        a.mapv(|a| {
            let u = 20.0 * (a - 0.3);
            -u.sinh() * u.cosh() / 20.0
        })
    };
    for start in [0.05, 0.95, 0.6] {
        let (at, iterations) = asymmetries_from([start], residual, newton);
        assert!((at[0] - 0.3).abs() < 1.0e-9, "{at} after {iterations} iterations");
    }
}

#[test]
fn rows_that_move_each_others_root_find_both_without_newton() {
    // The step points out of the box all the time. An interval kept around one
    // row's root loses it when the other row moves.
    for (coupling, roots) in [(0.5, [0.3, 0.6]), (0.5, [0.7, 0.4]), (-0.5, [0.7, 0.4])] {
        let residual = |a: &Array1<f64>| {
            let off = [a[0] - roots[0], a[1] - roots[1]];
            [-(off[0] + coupling * off[1]), -(off[1] + coupling * off[0])]
        };
        let outward = |_: &Array1<f64>, free: &[usize]| Array1::from_elem(free.len(), 2.0);
        let (at, iterations) = asymmetries_from([0.95, 0.05], residual, outward);
        let error = (at[0] - roots[0]).abs().max((at[1] - roots[1]).abs());
        assert!(error < 1.0e-8, "{at} after {iterations} iterations");
    }
}

#[test]
fn rows_that_nearly_share_a_root_take_the_joint_newton_step() {
    // The solution is not between a row and the endpoint its residual asks
    // for. Row by row the two are not there after 200 iterations.
    let (error, iterations) = linear_pair([0.95, 0.05], [[1.0, 0.9], [0.9, 1.0]], [0.6, 0.5]);
    assert!(error < 1.0e-8 && iterations <= 3, "{error:e} after {iterations} iterations");
}

#[test]
fn rows_that_chase_each_other_around_the_corners_of_the_box_stop() {
    // One row's residual follows the other's asymmetry, the other's opposes
    // it: each corner sends one row to the next corner, and a row agrees with
    // its endpoint in between.
    let (error, iterations) = linear_pair([0.95, 0.95], [[1.0, 2.0], [-2.0, 1.0]], [0.5, 0.5]);
    assert!(error < 1.0e-8, "{error:e} after {iterations} iterations");
}

#[test]
fn normalized_kkt_residual_handles_a_cancelling_frozen_score() {
    let design = DesignMatrix::Dense(DenseDesignMatrix::from(array![[1.0], [1.0]]));
    // The frozen intercept score is exactly zero. A score-relative ratio
    // would divide the tiny target defect by itself and report O(1); the
    // Cauchy–Schwarz normalization correctly recognizes a near-tie.
    let residual = array![-1.0, 1.0];
    let frozen = array![1.0, 1.0];
    let target = array![1.0, 1.0 + 1.0e-12];
    let kkt = expectile_kkt_residual(&design, residual.view(), frozen.view(), target.view())
        .expect("finite KKT audit");
    assert!(kkt < 1.0e-10, "normalized residual was {kkt:.3e}");
}

#[test]
fn normalized_kkt_residual_is_column_and_weight_scale_invariant() {
    let residual = array![-2.0, 1.0, 1.0];
    let frozen = array![1.0, 1.0, 1.0];
    let target = array![1.0, 1.25, 0.75];
    let x = array![[1.0], [2.0], [-1.0]];
    let base = DesignMatrix::Dense(DenseDesignMatrix::from(x.clone()));
    let scaled = DesignMatrix::Dense(DenseDesignMatrix::from(x * 1.0e6));
    let base_kkt = expectile_kkt_residual(&base, residual.view(), frozen.view(), target.view())
        .expect("base KKT audit");
    let scaled_kkt = expectile_kkt_residual(
        &scaled,
        residual.view(),
        (frozen.clone() * 1.0e4).view(),
        (target.clone() * 1.0e4).view(),
    )
    .expect("scaled KKT audit");
    assert!((base_kkt - scaled_kkt).abs() <= f64::EPSILON.sqrt());
}

/// `g(c)` from the doc comment of `weighted_empirical_expectile`.
fn expectile_estimating_function(z: &[f64], p: &[f64], tau: f64, c: f64) -> f64 {
    z.iter()
        .zip(p)
        .map(|(&v, &w)| {
            if v > c {
                tau * w * (v - c)
            } else {
                -(1.0 - tau) * w * (c - v)
            }
        })
        .sum()
}

#[test]
fn weighted_expectile_is_the_exact_root_of_the_estimating_function() {
    let z = [0.3, -1.7, 2.4, 0.3, -0.2, 5.1, -3.3];
    let p = [1.0, 0.5, 2.0, 0.0, 1.5, 0.25, 1.0];
    for tau in [0.02, 0.1, 0.3, 0.5, 0.7, 0.9, 0.98] {
        let c = weighted_empirical_expectile(&z, &p, tau).expect("expectile");
        let scale: f64 = z.iter().zip(&p).map(|(v, w)| w * v.abs()).sum();
        let g = expectile_estimating_function(&z, &p, tau, c);
        assert!(g.abs() <= 1.0e-13 * scale, "tau={tau}: g(c)={g:e}");
    }
}

#[test]
fn weighted_expectile_at_one_half_is_the_weighted_mean() {
    let z = [4.0, -2.0, 1.0, 7.5];
    let p = [1.0, 3.0, 0.5, 2.0];
    let mean = z.iter().zip(&p).map(|(v, w)| v * w).sum::<f64>() / p.iter().sum::<f64>();
    let c = weighted_empirical_expectile(&z, &p, 0.5).expect("expectile");
    assert!((c - mean).abs() <= 1.0e-14 * mean.abs().max(1.0));
}

#[test]
fn weighted_expectile_is_strictly_increasing_in_the_level() {
    let z = [0.9, -0.4, 1.3, -2.2, 0.1, 3.0];
    let p = [1.0; 6];
    let levels = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99];
    let values: Vec<f64> = levels
        .iter()
        .map(|&tau| weighted_empirical_expectile(&z, &p, tau).expect("expectile"))
        .collect();
    assert!(
        values.windows(2).all(|pair| pair[0] < pair[1]),
        "expectiles not strictly increasing: {values:?}"
    );
    assert!(values[0] > -2.2 && values[values.len() - 1] < 3.0);
}

#[test]
fn weighted_expectile_ignores_zero_weight_rows_and_rejects_bad_input() {
    let with_dead = weighted_empirical_expectile(&[1.0, 100.0, 3.0], &[1.0, 0.0, 1.0], 0.8)
        .expect("expectile");
    let without =
        weighted_empirical_expectile(&[1.0, 3.0], &[1.0, 1.0], 0.8).expect("expectile");
    assert!((with_dead - without).abs() <= 1.0e-15);
    assert!(weighted_empirical_expectile(&[], &[], 0.5).is_err());
    assert!(weighted_empirical_expectile(&[1.0], &[1.0, 1.0], 0.5).is_err());
    assert!(weighted_empirical_expectile(&[1.0, 2.0], &[0.0, 0.0], 0.5).is_err());
    assert!(weighted_empirical_expectile(&[1.0, f64::NAN], &[1.0, 1.0], 0.5).is_err());
    assert!(weighted_empirical_expectile(&[1.0, 2.0], &[1.0, -1.0], 0.5).is_err());
}
