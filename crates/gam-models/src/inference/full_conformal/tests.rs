use super::test_support::{contains, keeps_last_row, penalized_fit, with_row, with_value};
use super::*;
use ndarray::array;
use std::f64::consts::PI;

type Engine = ExactGaussianFullConformal;

fn engine(
    x: &Array2<f64>,
    y: &Array1<f64>,
    penalty: &Array2<f64>,
    x_star: &Array1<f64>,
    u: f64,
) -> Result<Engine, String> {
    Engine::new_with_uniform(x, y, &Array1::ones(y.len()), penalty, x_star, u)
}

/// The engine of one labeled row and one coefficient.
fn one_row(x: f64, y: f64, penalty: f64, x_star: f64, u: f64) -> Result<Engine, String> {
    engine(&array![[x]], &array![y], &array![[penalty]], &array![x_star], u)
}

/// The engine whose residuals are `u + w·z`, the test row's last.
fn from_residuals(u: Array1<f64>, w: Array1<f64>, tie_uniform: f64) -> Engine {
    Engine { n: u.len() - 1, u, w, tie_uniform }
}

fn ends(set: &FullConformalSet) -> Vec<(f64, f64)> {
    set.intervals.iter().map(|piece| (piece.lo, piece.hi)).collect()
}

const WHOLE_LINE: (f64, f64) = (f64::NEG_INFINITY, f64::INFINITY);

/// The breakpoint sweep against a refit of the augmented rows at every point of a grid reaching two
/// units past the set. The fitted value of the training rows is in its own set.
#[test]
fn exact_set_matches_brute_force_refits() {
    let (n, p, alpha) = (24, 5, 0.2);
    let entry = |t: f64, j: usize| (t * (j as f64 + 1.0) * PI).sin();
    let at = |i: usize| i as f64 / (n as f64 - 1.0);
    let x = Array2::from_shape_fn((n, p), |(i, j)| entry(at(i), j));
    let y = Array1::from_shape_fn(n, |i| {
        1.2 * (2.0 * PI * at(i)).sin() + 0.3 * (17.0 * i as f64 + 0.5).sin()
    });
    let penalty = Array2::<f64>::eye(p) * 0.7;
    let x_star = Array1::from_shape_fn(p, |j| entry(0.37, j));
    let set = engine(&x, &y, &penalty, &x_star, 0.5).unwrap().prediction_set(alpha).unwrap();
    let (lo, hi) = (set.intervals[0].lo - 2.0, set.intervals.last().unwrap().hi + 2.0);
    let lo = if lo.is_finite() { lo } else { -50.0 };
    let hi = if hi.is_finite() { hi } else { 50.0 };
    let rows = with_row(&x, &x_star);
    for step in 0..=4000 {
        let z = lo + (hi - lo) * f64::from(step) / 4000.0;
        let responses = with_value(&y, z);
        let beta = penalized_fit(&rows, &responses, &penalty);
        let kept = keeps_last_row(&rows, &responses, &beta, alpha, 0.5);
        assert_eq!(contains(&set, z), kept, "z={z}");
    }
    assert!(contains(&set, x_star.dot(&penalized_fit(&x, &y, &penalty))));
}

#[test]
fn affine_inversion_matches_augmented_refits_and_permutations() {
    let x = array![[1.0, -1.0], [1.0, -0.4], [1.0, 0.1], [1.0, 0.6], [1.0, 1.2]];
    let y = array![-1.0, 0.5, -0.3, 1.2, 0.7];
    let penalty = array![[0.4, 0.0], [0.0, 0.8]];
    let x_star = array![1.0, 0.35];
    let order = [2, 4, 0, 3, 1];
    let reordered = (x.select(ndarray::Axis(0), &order), y.select(ndarray::Axis(0), &order));
    let rows = with_row(&x, &x_star);
    for u in [0.1, 0.5, 0.9] {
        let ours = engine(&x, &y, &penalty, &x_star, u).unwrap();
        let theirs = engine(&reordered.0, &reordered.1, &penalty, &x_star, u).unwrap();
        for alpha in [0.15, 0.4, 0.8] {
            let ours = ours.prediction_set(alpha).unwrap();
            let theirs = theirs.prediction_set(alpha).unwrap();
            for z in (-32..=32).map(|k| f64::from(k) / 8.0) {
                let responses = with_value(&y, z);
                let beta = penalized_fit(&rows, &responses, &penalty);
                let kept = keeps_last_row(&rows, &responses, &beta, alpha, u);
                assert_eq!(contains(&ours, z), kept, "z={z}, U={u}, alpha={alpha}");
                assert_eq!(contains(&theirs, z), kept, "reordered: z={z}, U={u}, alpha={alpha}");
            }
        }
    }
}

/// Sets of one row by hand: a boundary tie is a closed point, a boundary that is not a member is
/// left out, and rows that tie or are separated everywhere give the whole line.
#[test]
fn sets_of_a_single_row_have_the_ends_worked_out_by_hand() {
    let set = |engine: Engine, alpha: f64| engine.prediction_set(alpha).unwrap();
    let point = set(one_row(0.0, 0.0, 1.0, 1.0, 0.5).unwrap(), 0.25);
    assert_eq!(point.intervals, [ConformalInterval::closed(0.0, 0.0)]);
    let open = set(one_row(1.0, 1.0, 1.0, 1.0, 0.5).unwrap(), 0.6);
    let (lo_closed, hi_closed) = (false, false);
    assert_eq!(open.intervals, [ConformalInterval { lo: -1.0, hi: 1.0, lo_closed, hi_closed }]);
    let tied = set(one_row(1.0, 0.0, 0.0, 1.0, 0.5).unwrap(), 0.25);
    assert_eq!(ends(&tied), [WHOLE_LINE]);
    let separated = from_residuals(array![1.0, 1.0, 0.0], array![1.0, -1.0, 0.1], 0.5);
    assert_eq!(ends(&set(separated, 0.25)), [WHOLE_LINE]);
}

#[test]
fn persistent_ties_and_singletons_follow_the_same_uniform() {
    for u in [0.0, 0.25, 0.5, 0.75, 1.0 - f64::EPSILON] {
        let tied = one_row(1.0, 0.0, 0.0, 1.0, u).unwrap().prediction_set(0.5).unwrap();
        let single = one_row(0.0, 0.0, 1.0, 1.0, u).unwrap().prediction_set(0.5).unwrap();
        if u > 0.5 {
            assert_eq!(ends(&tied), [WHOLE_LINE], "U={u}");
            assert!(contains(&tied, 0.0) && !contains(&tied, f64::INFINITY));
            assert_eq!(single.intervals, [ConformalInterval::closed(0.0, 0.0)], "U={u}");
        } else {
            assert!(tied.intervals.is_empty() && single.intervals.is_empty(), "U={u}");
        }
    }
}

#[test]
fn invalid_uniform_alpha_and_overflow_are_refused() {
    for u in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.1, 1.0] {
        assert!(one_row(1.0, 0.0, 1.0, 1.0, u).is_err());
    }
    let refusal = |engine: Result<Engine, String>| engine.err().expect("a refusal");
    assert!(refusal(one_row(1.0, 0.0, 0.0, 1e200, 0.5)).contains("leverage"));
    // An SPD augmented normal matrix is not enough when the training one is singular.
    assert!(refusal(one_row(0.0, 0.0, 0.0, 1.0, 0.5)).contains("training normal"));
    // Rounding a nonzero root to zero would misclassify an atom at zero.
    let underflow = from_residuals(array![1e-200, 0.0], array![1e200, 1.0], 0.5);
    assert!(underflow.prediction_set(0.6).unwrap_err().contains("breakpoint"));

    let leveraged = one_row(1.0, 0.0, 0.0, 1e100, 0.5).unwrap();
    assert!(leveraged.w[1] > 0.0);
    let set = leveraged.prediction_set(0.6).unwrap();
    assert_eq!(set.intervals.len(), 2);
    assert!(set.intervals[0].contains(-1.0) && set.intervals[1].contains(1.0));
    assert!(!contains(&set, 0.0));
    for alpha in [0.0, 1.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(leveraged.prediction_set(alpha).is_err());
    }
}

/// Exchangeability needs weights that ARE one. A tolerance `|w − 1| > tol` is also false for NaN
/// and admitted it as unity.
#[test]
fn full_conformal_admits_only_exact_unit_prior_weights() {
    let x = Array2::from_shape_fn((6, 2), |(i, j)| if j == 0 { 1.0 } else { i as f64 });
    let y = Array1::from_shape_fn(6, |i| (i % 3) as f64);
    let build = |weight: f64| {
        let mut weights = Array1::ones(6);
        weights[2] = weight;
        let x_star = array![1.0, (0.37 * PI).cos()];
        Engine::new_with_uniform(&x, &y, &weights, &Array2::eye(2), &x_star, 0.5)
    };
    assert!(build(1.0).is_ok());
    for weight in [1.0 + 1.0e-13, f64::NAN] {
        let error = build(weight).err().expect("a weight that is not exactly one");
        assert!(error.contains("unit prior weights"), "{error}");
    }
}

#[test]
fn honest_frozen_path_preserves_uniform_and_empty_set() {
    let (x, y, penalty, x_star) = (array![[1.0]], array![0.0], array![[0.0]], array![1.0]);
    let honest = |u: f64| {
        let weights = array![1.0];
        honest::honest_full_conformal_with_uniform(&x, &y, &weights, &penalty, 0, &x_star, 0.5, u)
    };
    for u in [0.0, 0.2, 0.8] {
        let direct = engine(&x, &y, &penalty, &x_star, u).unwrap().prediction_set(0.5).unwrap();
        assert_eq!(honest(u).unwrap().set.intervals, direct.intervals);
    }
    assert!(honest(1.0).is_err());
}

#[test]
fn the_tie_uniform_is_splitmix64_output_of_the_row_position() {
    // SplitMix64 seeded at zero first outputs 0xE220A8397B1DCDAF.
    let first = (0xE220_A839_7B1D_CDAFu64 >> 11) as f64 / (1u64 << 53) as f64;
    assert_eq!(conformal_tie_uniform(0), first);
    assert_eq!(conformal_tie_uniform(2), 0.026433771592597743);
    for index in [0, 1, 2, 7, u64::MAX] {
        let u = conformal_tie_uniform(index);
        assert!((0.0..1.0).contains(&u), "index {index}: {u}");
    }
}

#[test]
fn a_row_of_a_request_takes_the_uniform_of_its_position() {
    let substrate = ExactFullConformalSubstrate {
        x: array![[1.0, -0.8], [1.0, -0.3], [1.0, 0.1], [1.0, 0.5], [1.0, 0.9], [1.0, 1.4]],
        y: array![-0.6, 0.2, -0.1, 0.7, 0.4, 1.3],
        s_lambda: array![[0.0, 0.0], [0.0, 0.5]],
        penalty_count: 0,
    };
    let x_star = array![1.0, 0.3];
    for position in [0, 2, 7] {
        let row = substrate.interval(&x_star, 0.3, position).unwrap();
        let u = conformal_tie_uniform(position);
        let pinned = substrate.interval_with_uniform(&x_star, 0.3, u).unwrap();
        assert_eq!(row.set.intervals, pinned.set.intervals, "row {position}");
        assert_eq!((row.lo, row.hi), (pinned.lo, pinned.hi), "row {position}");
    }
}

#[test]
fn empty_randomized_set_has_no_point_envelope() {
    let (x, y, s_lambda) = (array![[1.0]], array![0.0], array![[0.0]]);
    let substrate = ExactFullConformalSubstrate { x, y, s_lambda, penalty_count: 0 };
    let at = |u: f64| substrate.interval_with_uniform(&array![1.0], 0.5, u).unwrap();
    let empty = at(0.25);
    assert!(empty.set.intervals.is_empty() && empty.lo.is_nan() && empty.hi.is_nan());
    let whole = at(0.75);
    assert_eq!((whole.lo, whole.hi), WHOLE_LINE);
    assert!(contains(&whole.set, 0.0));
}

/// The set around `root` against the signs of `r_i ∓ r_*`, each from one fused product, so without
/// the false zero of a separate multiplication and addition.
fn assert_ranked_by_exact_signs(engine: &Engine, alpha: f64, root: f64) {
    let set = engine.prediction_set(alpha).unwrap();
    let (u_star, w_star) = (engine.u[engine.n], engine.w[engine.n]);
    for z in [root.next_down(), root, root.next_up()] {
        let (mut greater, mut tied) = (0, 1);
        for (u, w) in engine.u.iter().zip(&engine.w).take(engine.n) {
            let difference = (w - w_star).mul_add(z, u - u_star);
            let sum = (w + w_star).mul_add(z, u + u_star);
            let is_tied = difference == 0.0 || sum == 0.0;
            tied += usize::from(is_tied);
            greater += usize::from(!is_tied && difference.signum() == sum.signum());
        }
        let rank = greater as f64 + engine.tie_uniform * tied as f64;
        let member = rank > alpha * (engine.n + 1) as f64;
        assert_eq!(contains(&set, z), member, "U={}, z={z:.18e}", engine.tie_uniform);
    }
}

#[test]
fn rounded_rational_roots_use_actual_endpoint_rank() {
    for (slope, u, alpha) in [(3.0, 0.4, 0.6), (10.0, 0.8, 0.6_f64)] {
        let root = 1.0 / slope;
        assert_ne!(f64::mul_add(-slope, root, 1.0), 0.0);
        let engine = from_residuals(array![1.0, 0.0], array![0.0, slope], u);
        assert_ranked_by_exact_signs(&engine, alpha, root);
    }
}

#[test]
fn colliding_rounded_roots_do_not_create_false_ties() {
    let root = 1.0_f64 / 3.0;
    let intercept = 1.0_f64.next_up();
    let denominator = 3.0_f64.next_up().next_up();
    assert_eq!(intercept / denominator, root);
    assert!((-3.0_f64).mul_add(root, 1.0) > 0.0);
    assert!((-denominator).mul_add(root, intercept) < 0.0);
    for (u, alpha) in [(0.2, 0.3), (0.8, 0.7)] {
        let slopes = array![1.0, 4.0 - denominator, 4.0];
        let engine = from_residuals(array![1.0, intercept, 0.0], slopes, u);
        assert_ranked_by_exact_signs(&engine, alpha, root);
    }
}

/// `r_0(z) ∓ r_*(z)` is `1 − z` (subtract) and `1 + z` (add). A slope handed in at three times its
/// magnitude leaves the four corrections short of the crossing, on either side depending on the
/// factor, with neighbours of one sign, which was refused.
#[test]
fn a_corrected_root_whose_neighbours_share_a_sign_is_isolated_on_the_lattice_3338() {
    let around = |engine: &Engine, subtract: bool, root: f64| {
        [root.next_down(), root, root.next_up()]
            .map(|z| engine.endpoint_factor_sign(0, z, subtract).unwrap())
    };
    let engine = from_residuals(array![1.0, 0.0], array![0.0, 1.0], 0.5);
    for (subtract, slope, crossing) in [(true, -3.0, 1.0), (false, 3.0, -1.0)] {
        let corrected = engine.corrected_score_root(0, subtract, slope, 1.0).unwrap();
        let signs = around(&engine, subtract, corrected);
        assert!(signs == [1; 3] || signs == [-1; 3], "premise: {signs:?}");
        assert_eq!(engine.isolated_score_root(0, subtract, slope, 1.0).unwrap(), crossing);
    }

    // A crossing between two representable candidates: 1 − 3z at 1/3.
    let engine = from_residuals(array![1.0, 0.0], array![0.0, 3.0], 0.5);
    let [below, _, above] =
        around(&engine, true, engine.corrected_score_root(0, true, -9.0, 1.0).unwrap());
    assert_eq!(below, above);
    let root = engine.isolated_score_root(0, true, -9.0, 1.0).unwrap();
    assert_eq!(around(&engine, true, root)[1..], [1, -1]);
    assert!((lattice_key(root) - lattice_key(1.0 / 3.0)).abs() <= 1);

    // At the accurate slope the neighbours bracket, and the root is kept as it is.
    let corrected = engine.corrected_score_root(0, true, -3.0, 1.0).unwrap();
    let [below, _, above] = around(&engine, true, corrected);
    assert_eq!((below, above), (1, -1));
    assert_eq!(engine.isolated_score_root(0, true, -3.0, 1.0).unwrap(), corrected);
}

#[test]
fn lattice_keys_order_adjacent_values() {
    let tiny = 5e-324;
    for value in [-f64::MAX, -1.0, -f64::MIN_POSITIVE, -0.0, 0.0, tiny, 1.0 / 3.0, f64::MAX] {
        let key = i128::from(lattice_key(value));
        assert_eq!(lattice_value(key), value);
        if value < f64::MAX {
            assert_eq!(lattice_value(key + 1), value.next_up());
        }
    }
}
