//! A posterior cut by linear rows as a user meets it: its mean and covariance, the intervals read
//! from it, and that these hold the truth. The references integrate the density itself or draw
//! from it, and share nothing with the module.

use super::*;
use faer::Side;
use gam_linalg::faer_ndarray::FaerCholesky;
use gam_math::probability::normal_cdf;
use ndarray::array;
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, StandardNormal};

fn rows(a: Array2<f64>, b: Array1<f64>) -> LinearInequalityConstraints {
    LinearInequalityConstraints::new(a, b).expect("rows")
}

fn correction_of(
    covariance: &Array2<f64>,
    center: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
) -> ConstrainedPosteriorCorrection {
    constrained_posterior_correction_from_covariance(covariance, center, constraints)
        .expect("the moments")
        .expect("rows within reach")
}

fn covariance_under(
    correction: &ConstrainedPosteriorCorrection,
    covariance: &Array2<f64>,
    constraints: &LinearInequalityConstraints,
) -> Array2<f64> {
    correction.truncated_covariance_psd(covariance, constraints).expect("a covariance")
}

/// The reported intervals of `contrasts`; `mode` is a point the rows allow.
fn intervals(
    covariance: &Array2<f64>,
    center: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
    mode: Array1<f64>,
    contrasts: &Array2<f64>,
) -> Vec<(f64, f64)> {
    let correction =
        constrained_posterior_correction_from_covariance(covariance, center, constraints).expect("the moments");
    let geometry = ConstrainedPosteriorGeometry::with_moments(constraints.clone(), mode, center.clone(), correction);
    ConstrainedProjectionLaw::new(covariance, &geometry)
        .expect("the law of a contrast")
        .equal_tailed_intervals(contrasts.view(), 0.95)
        .expect("intervals")
}

fn simpson(from: f64, to: f64, panels: usize, mut visit: impl FnMut(f64, f64)) {
    let step = (to - from) / panels as f64;
    for k in 0..=panels {
        let weight = if k == 0 || k == panels { 1.0 } else { 2.0 + 2.0 * (k % 2) as f64 };
        visit(from + step * k as f64, weight * step.abs());
    }
}

/// The means of `values` under a normal law of two coefficients inside `constraints`. Simpson's
/// rule runs over the density relative to its highest point there, down to `exp(−40)` of it, so
/// a law far outside a row keeps its digits.
fn plane_means<const N: usize>(
    center: &Array1<f64>,
    covariance: &Array2<f64>,
    constraints: &LinearInequalityConstraints,
    values: impl Fn(f64, f64) -> [f64; N],
) -> [f64; N] {
    const DROP: f64 = 40.0;
    let slope = covariance[[0, 1]] / covariance[[0, 0]];
    let variance = covariance[[1, 1]] - slope * covariance[[0, 1]];
    let walls = || constraints.a.outer_iter().zip(&constraints.b);
    // At `x`: the second coefficient's lowest and highest value, its conditional mean, and
    // the allowed value nearest to that.
    let slice = |x: f64| {
        let (mut low, mut high) = (f64::NEG_INFINITY, f64::INFINITY);
        for (row, bound) in walls() {
            let wall = (bound - row[0] * x) / row[1];
            if row[1] > 0.0 {
                low = low.max(wall);
            } else if row[1] < 0.0 {
                high = high.min(wall);
            }
        }
        let middle = center[1] + slope * (x - center[0]);
        (low, high, middle, middle.max(low).min(high))
    };
    let depth = |x: f64| {
        let (_, _, middle, nearest) = slice(x);
        0.5 * ((x - center[0]).powi(2) / covariance[[0, 0]] + (nearest - middle).powi(2) / variance)
    };
    let (mut from, mut to) = (f64::NEG_INFINITY, f64::INFINITY);
    for (row, bound) in walls().filter(|(row, _)| row[1] == 0.0) {
        if row[0] > 0.0 {
            from = from.max(bound / row[0]);
        } else {
            to = to.min(bound / row[0]);
        }
    }
    from = from.max(center[0].min(to) - 1e3);
    to = to.min(center[0].max(from) + 1e3);
    // The depth is convex.
    let (mut left, mut right) = (from, to);
    for _ in 0..200 {
        let third = (right - left) / 3.0;
        if depth(left + third) < depth(right - third) {
            right -= third;
        } else {
            left += third;
        }
    }
    let top = 0.5 * (left + right);
    let (_, _, top_middle, top_nearest) = slice(top);
    let end = |wall: f64| {
        let (mut inside, mut outside) = (top, wall);
        if depth(wall) - depth(top) < DROP {
            return wall;
        }
        for _ in 0..100 {
            let half = 0.5 * (inside + outside);
            if depth(half) - depth(top) < DROP {
                inside = half;
            } else {
                outside = half;
            }
        }
        inside
    };
    let (mut mass, mut sums) = (0.0, [0.0; N]);
    for wall in [from, to] {
        simpson(top, end(wall), 1200, |x, weight_x| {
            let (low, high, middle, nearest) = slice(x);
            let reach = ((nearest - middle).powi(2) + 2.0 * DROP * variance).sqrt();
            simpson(low.max(middle - reach), high.min(middle + reach), 600, |y, weight_y| {
                let (away, at_top) = (y - middle, top_nearest - top_middle);
                let further = (x - top) * (x + top - 2.0 * center[0]) / covariance[[0, 0]]
                    + (y - top_nearest - slope * (x - top)) * (away + at_top) / variance;
                let share = weight_x * weight_y * (-0.5 * further).exp();
                mass += share;
                for (sum, value) in sums.iter_mut().zip(values(x, y)) {
                    *sum += share * value;
                }
            });
        });
    }
    sums.map(|sum| sum / mass)
}

/// Every way two coefficients can meet their rows, against the density itself: two walls (#2523),
/// a law far out in a tail (#2529), rows that depend on each other. A single row has a closed form;
/// the others are cubatures, accurate to a share of the spread before the cut.
#[test]
fn moments_are_those_of_the_density_inside_the_rows() {
    let from_zero = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let with_sum = |least: f64| vec![from_zero[0], from_zero[1], [1.0, 1.0, least]];
    // Name, centre, correlation, rows `a₀β₀ + a₁β₁ ≥ b`, and what mean and covariance may be off.
    let cases = [
        ("a mode on its bound", [0.0, 0.4], 0.4, vec![from_zero[0]], 1e-8),
        ("a mode beside its bound", [1.5, 0.4], -0.6, vec![from_zero[0]], 1e-8),
        ("eight deviations outside", [-8.0, 0.4], 0.4, vec![from_zero[0]], 1e-8),
        ("a thousand deviations outside", [-1e3, 0.4], 0.0, vec![from_zero[0]], 1e-8),
        ("between two walls", [0.6, 0.0], 0.0, vec![from_zero[0], [-1.0, 0.0, -2.0]], 1e-8),
        ("beyond the lower of two walls", [-3.0, 0.0], 0.3, vec![[1.0, 0.0, -1.0], [-1.0, 0.0, -1.0]], 1e-8),
        ("far beyond the upper wall", [12.0, 0.0], 0.0, vec![from_zero[0], [-1.0, 0.0, -2.0]], 1e-8),
        (
            "far beyond both upper walls",
            [12.0, 12.0],
            0.0,
            vec![from_zero[0], from_zero[1], [-1.0, 0.0, -2.0], [0.0, -1.0, -2.0]],
            3e-3,
        ),
        ("a corner", [-0.2, 0.3], 0.4, from_zero.to_vec(), 4e-3),
        ("a corner cut off by a third row", [-0.3, 0.4], 0.5, with_sum(1.5), 4e-3),
        ("a row that the other one carries to its wall", [-50.0, 10.0], -0.9, from_zero.to_vec(), 2e-5),
        ("a third row that only the centre violates", [-50.0, 3.0], -0.9, with_sum(-44.0), 2e-5),
        ("a third row that touches the corner", [-50.0, 3.0], -0.9, with_sum(0.0), 2e-5),
        ("the same row twice", [-0.2, -0.3], 0.2, vec![from_zero[0], [2.0, 0.0, 0.0], from_zero[1]], 4e-3),
        ("two rows almost parallel", [0.0, 0.0], 0.0, vec![from_zero[0], [1.0, 3e-7, 0.0]], 4e-3),
    ];
    for (name, center, correlation, cut, tolerance) in cases {
        let covariance = array![[1.0, correlation], [correlation, 1.0]];
        let center = Array1::from_iter(center);
        let constraints = rows(
            Array2::from_shape_fn((cut.len(), 2), |(row, k)| cut[row][k]),
            cut.iter().map(|row| row[2]).collect(),
        );
        let [x, y, xx, xy, yy] =
            plane_means(&center, &covariance, &constraints, |x, y| [x, y, x * x, x * y, y * y]);
        let wanted = array![[xx - x * x, xy - x * y], [xy - x * y, yy - y * y]];
        let correction = correction_of(&covariance, &center, &constraints);
        let mean = correction.posterior_mean(&center);
        let found = covariance_under(&correction, &covariance, &constraints);
        assert!(
            (mean[0] - x).abs() < tolerance && (mean[1] - y).abs() < tolerance,
            "{name}: mean {mean}, not [{x}, {y}]"
        );
        assert!((&found - &wanted).iter().all(|off| off.abs() < tolerance), "{name}: {found}, not {wanted}");
    }
}

/// Coefficients that are independent before the cut stay so when each has walls of its own.
#[test]
fn walls_on_single_coefficients_leave_them_independent() {
    let (center, variances, upper) = ([0.4, -1.2, 0.9], [1.0, 0.5, 2.0], [1.5, 0.8, f64::INFINITY]);
    let walls: Vec<([f64; 3], f64)> = (0..3)
        .flat_map(|k| [(1.0, 0.0), (-1.0, -upper[k])].map(|(sign, bound)| {
            let mut row = [0.0; 3];
            row[k] = sign;
            (row, bound)
        }))
        .filter(|(_, bound)| bound.is_finite())
        .collect();
    let constraints = rows(
        Array2::from_shape_fn((walls.len(), 3), |(row, k)| walls[row].0[k]),
        walls.iter().map(|(_, bound)| *bound).collect(),
    );
    let covariance = Array2::from_diag(&Array1::from_iter(variances));
    let correction = correction_of(&covariance, &Array1::from_iter(center), &constraints);
    let mean = correction.posterior_mean(&Array1::from_iter(center));
    let found = covariance_under(&correction, &covariance, &constraints);
    for i in 0..3 {
        let alone = walls.iter().filter(|(row, _)| row[i] != 0.0);
        let (a, b): (Vec<_>, Vec<_>) = alone.map(|(row, bound)| ([row[i], 0.0], *bound)).unzip();
        let [x, xx] = plane_means(
            &array![center[i], 0.0],
            &array![[variances[i], 0.0], [0.0, 1.0]],
            &rows(Array2::from(a), Array1::from(b)),
            |x, _| [x, x * x],
        );
        assert!((mean[i] - x).abs() < 4e-3 * variances[i].sqrt(), "{i}: {mean}, not {x}");
        for j in 0..3 {
            let wanted = if i == j { xx - x * x } else { 0.0 };
            let scale = (variances[i] * variances[j]).sqrt();
            assert!((found[[i, j]] - wanted).abs() < 4e-3 * scale, "({i}, {j}): {found}, not {wanted}");
        }
    }
}

/// How often each rank falls on each cell when a `side × side` table is filled in every order
/// that increases along rows and columns.
fn count_rankings(side: usize, filled: &mut Vec<usize>, placed: &mut Vec<usize>, counts: &mut Array2<f64>) {
    if placed.len() == side * side {
        for (rank, &cell) in placed.iter().enumerate() {
            counts[[cell, rank]] += 1.0;
        }
    }
    for row in 0..side {
        if filled[row] < side && (row == 0 || filled[row - 1] > filled[row]) {
            placed.push(row * side + filled[row]);
            filled[row] += 1;
            count_rankings(side, filled, placed, counts);
            filled[row] -= 1;
            placed.pop();
        }
    }
}

/// The rows of a `side × side` table of coefficients that rises both ways.
fn rising_surface(side: usize) -> LinearInequalityConstraints {
    let cells = side * side;
    let along = (0..cells).filter(|cell| cell % side + 1 < side).map(|cell| (cell, cell + 1));
    let across = (0..cells - side).map(|cell| (cell, cell + side));
    let pairs: Vec<_> = along.chain(across).collect();
    let a = Array2::from_shape_fn((pairs.len(), cells), |(row, cell)| {
        f64::from(u8::from(pairs[row].1 == cell)) - f64::from(u8::from(pairs[row].0 == cell))
    });
    rows(a, Array1::zeros(pairs.len()))
}

/// Such a surface has `2k(k − 1)` rows over `k² − 1` directions, and they all meet where it is
/// flat. Independent standard normal coefficients conditioned on them are `k²` ranked draws in
/// one of the orders the rows allow, each as likely as the others, so the moments follow from
/// those of the order statistics.
#[test]
fn a_corner_with_more_rows_than_directions_has_the_law_of_ranked_draws() {
    for side in [2, 3, 4] {
        let cells = side * side;
        let (covariance, center) = (Array2::<f64>::eye(cells), Array1::<f64>::zeros(cells));
        let rising = rising_surface(side);
        let correction = correction_of(&covariance, &center, &rising);
        let mut counts = Array2::<f64>::zeros((cells, cells));
        count_rankings(side, &mut vec![0; side], &mut Vec::new(), &mut counts);
        let orders = counts.row(0).sum();
        let mut moments = Array2::<f64>::zeros((cells, 3));
        simpson(-9.0, 9.0, 1800, |x, weight| {
            for rank in 0..cells {
                let density = weight
                    * normal_cdf(x).powi(rank as i32)
                    * normal_cdf(-x).powi((cells - 1 - rank) as i32)
                    * (-0.5 * x * x).exp();
                for power in 0..3 {
                    moments[[rank, power]] += density * x.powi(power as i32);
                }
            }
        });
        let mean = correction.posterior_mean(&center);
        let found = covariance_under(&correction, &covariance, &rising);
        for cell in 0..cells {
            let [first, second] = [1, 2].map(|power| {
                (0..cells)
                    .map(|rank| counts[[cell, rank]] / orders * moments[[rank, power]] / moments[[rank, 0]])
                    .sum::<f64>()
            });
            let (off_mean, off_variance) = (mean[cell] - first, found[[cell, cell]] - (second - first * first));
            assert!(
                off_mean.abs() < 10.0 * ORTHANT_MOMENT_RELATIVE_TOLERANCE
                    && off_variance.abs() < 10.0 * ORTHANT_MOMENT_RELATIVE_TOLERANCE,
                "side {side}, cell {cell}: mean off by {off_mean}, variance by {off_variance}"
            );
        }
    }
}

/// A bound at each of 20,000 directions is a round cone, `β₀ ≥ |(β₁, β₂)|`. A standard normal draw
/// inside it has a uniform cosine to the axis and an independent length, which gives the moments.
#[test]
fn a_bound_at_very_many_points_has_the_moments_of_all() {
    const ROWS: usize = 20_000;
    let a = Array2::from_shape_fn((ROWS, 3), |(row, column)| {
        let angle = std::f64::consts::TAU * row as f64 / ROWS as f64;
        [1.0, angle.cos(), angle.sin()][column]
    });
    let (covariance, center) = (Array2::<f64>::eye(3), Array1::<f64>::zeros(3));
    let cone = rows(a, Array1::zeros(ROWS));
    let correction = correction_of(&covariance, &center, &cone);
    let edge = std::f64::consts::FRAC_1_SQRT_2;
    let along = (2.0 / std::f64::consts::PI).sqrt() * (1.0 + edge);
    let along_square = 1.0 + edge + edge * edge;
    let across = (3.0 - along_square) / 2.0;
    let off_mean = correction.posterior_mean(&center) - array![along, 0.0, 0.0];
    let off = covariance_under(&correction, &covariance, &cone)
        - Array2::from_diag(&array![along_square - along * along, across, across]);
    assert!(
        off_mean.iter().chain(&off).all(|off| off.abs() < 10.0 * ORTHANT_MOMENT_RELATIVE_TOLERANCE),
        "mean off by {off_mean}, covariance by {off}"
    );
}

/// The mean keeps every row where far more rows than coefficients meet: two walls at each of many
/// close points of a quartic, and a rising surface against data that fall by twelve deviations
/// each way (#2714, #2523).
#[test]
fn the_mean_keeps_every_row() {
    const SIDE: usize = 5;
    let quartic = |points: usize, spacing: f64| {
        let a = Array2::from_shape_fn((2 * points, 5), |(row, power)| {
            let side = if row < points { 1.0 } else { -1.0 };
            side * ((row % points) as f64 * spacing).powi(power as i32)
        });
        let b = Array1::from_shape_fn(2 * points, |row| if row < points { 0.0 } else { -3.0 });
        (Array2::eye(5), array![1.0, 0.0, 0.0, 0.0, 0.0], rows(a, b))
    };
    let neighbours = Array2::from_shape_fn((SIDE * SIDE, SIDE * SIDE), |(one, two)| {
        let apart = (one / SIDE).abs_diff(two / SIDE) + (one % SIDE).abs_diff(two % SIDE);
        0.5_f64.powi(apart as i32)
    });
    let falling = Array1::from_shape_fn(SIDE * SIDE, |cell| -3.0 * (cell / SIDE + cell % SIDE) as f64);
    for (covariance, center, constraints) in
        [quartic(7, 1e-2), quartic(40, 2e-2), (neighbours, falling, rising_surface(SIDE))]
    {
        let mean = correction_of(&covariance, &center, &constraints).posterior_mean(&center);
        for (row, slack) in (constraints.a.dot(&mean) - &constraints.b).iter().enumerate() {
            assert!(*slack > 0.0, "row {row} of {} is {slack} at {mean}", constraints.b.len());
        }
    }
}

/// Far outside its bound, a coefficient's mean is nearer to the bound than its centre is resolved,
/// and comes out on either side of it.
#[test]
fn a_mean_never_rounds_past_the_bound_of_its_coefficient() {
    let covariance = array![[1.0, 0.3], [0.3, 2.0]];
    for sign in [1.0, -1.0] {
        let constraints = rows(array![[3.0 * sign, 0.0]], array![0.0]);
        let mut rounded = 0;
        for step in 1..100 {
            let center = array![-1.37e8 * sign * f64::from(step).sqrt(), 1.0];
            let correction = correction_of(&covariance, &center, &constraints);
            rounded += usize::from(sign * correction.posterior_mean(&center)[0] < 0.0);
            let mean = ConstrainedPosteriorGeometry::with_moments(
                constraints.clone(),
                array![0.0, 1.0],
                center,
                Some(correction),
            )
            .posterior_mean()
            .expect("a mean");
            assert!(sign * mean[0] >= 0.0, "step {step}, sign {sign}: {:e}", mean[0]);
        }
        assert!(rounded > 0, "sign {sign}: no centre rounds past the bound");
    }
}

/// A row far from the law changes nothing, and two walls without width between them are refused.
#[test]
fn a_row_out_of_reach_changes_nothing_and_walls_without_width_are_refused() {
    let covariance = Array2::<f64>::eye(2);
    let moments = |center: f64, low: f64, high: f64| {
        let walls = rows(array![[1.0, 0.0], [-1.0, 0.0]], array![low, -high]);
        constrained_posterior_correction_from_covariance(&covariance, &array![center, 0.0], &walls)
    };
    assert!(moments(40.0, 0.0, 80.0).expect("the moments").is_none());
    let error = moments(0.5, 0.25, 0.25).expect_err("an equality has no density");
    assert!(error.contains("no width between them"), "{error}");
}

/// A correction reloads as it was, with and without walls (#2601).
#[test]
fn a_correction_survives_the_json_round_trip_2601() {
    let (covariance, center) = (Array2::<f64>::eye(2), array![0.6, 0.0]);
    for far in [2.0, 40.0] {
        let walls = rows(array![[1.0, 0.0], [-1.0, 0.0]], array![0.0, -far]);
        let saved = correction_of(&covariance, &center, &walls);
        let json = serde_json::to_string(&saved).expect("serialize");
        let back: ConstrainedPosteriorCorrection = serde_json::from_str(&json).expect("a correction must reload");
        assert_eq!((&back.walls.a, &back.walls.b), (&saved.walls.a, &saved.walls.b));
        assert_eq!(back.posterior_mean(&center), saved.posterior_mean(&center));
        let [again, before] = [&back, &saved].map(|law| covariance_under(law, &covariance, &walls));
        assert_eq!(again, before);
    }
}

/// The interval of one coefficient leaves a fortieth of its law on either side, wherever the
/// centre lies, and is never wider than without the walls.
#[test]
fn the_interval_of_a_bounded_coefficient_leaves_equal_tails() {
    let half_line = [-8.0_f64, -2.0, 0.0, 0.5, 1.5, 3.0].map(|center| (center, f64::INFINITY));
    let boxes = [(0.6, 1.0), (-3.0, 2.0), (12.0, 2.0)];
    for (center, upper) in half_line.into_iter().chain(boxes) {
        let walls = [([1.0], 0.0), ([-1.0], -upper)];
        let walls: Vec<_> = walls.into_iter().filter(|(_, bound)| bound.is_finite()).collect();
        let constraints = rows(
            Array2::from_shape_fn((walls.len(), 1), |(row, _)| walls[row].0[0]),
            walls.iter().map(|(_, bound)| *bound).collect(),
        );
        let mode = array![center.clamp(0.0, upper)];
        let (low, high) =
            intervals(&array![[1.0]], &array![center], &constraints, mode, &array![[1.0]])[0];
        // Read in the tail that the interval lies in.
        let between = |from: f64, to: f64| {
            if center > to {
                normal_cdf(to - center) - normal_cdf(from - center)
            } else {
                normal_cdf(center - from) - normal_cdf(center - to)
            }
        };
        let (below, above) = (between(0.0, low), between(high, upper));
        let all = between(0.0, upper);
        assert!(
            (below / all - 0.025).abs() < 1e-7 && (above / all - 0.025).abs() < 1e-7,
            "centre {center}, upper wall {upper}: [{low}, {high}] leaves {} and {}",
            below / all,
            above / all
        );
        assert!(low >= 0.0 && high <= upper && high - low < 3.92, "[{low}, {high}]");
    }
}

/// Two walls that both bind, so that neither a closed form nor a normal law applies: intervals of
/// several contrasts are those of each alone, and leave the tails that independent draws of the
/// law do. The last contrast is carried by the walls alone.
#[test]
fn intervals_beside_two_walls_leave_the_tails_of_independent_draws() {
    let covariance = array![[1.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 1.0]];
    let center = array![0.0, -0.2, 0.1];
    let constraints = rows(array![[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0]], array![0.0, 0.0]);
    let mode = array![-0.05, -0.05, 0.1];
    let contrasts =
        array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.5, -0.3, 0.8], [-1.0, 1.0, 0.0]];
    let together = intervals(&covariance, &center, &constraints, mode.clone(), &contrasts);

    let factor = covariance.cholesky(Side::Lower).expect("a covariance").lower_triangular();
    let mut rng = StdRng::seed_from_u64(20_260_919);
    let mut draws = Vec::new();
    while draws.len() < 400_000 {
        let normal = Array1::from_shape_simple_fn(3, || StandardNormal.sample(&mut rng));
        let draw = &center + &factor.dot(&normal);
        if constraints.a.dot(&draw).iter().all(|slack| *slack >= 0.0) {
            draws.push(draw);
        }
    }
    for (row, contrast) in contrasts.outer_iter().enumerate() {
        let one = contrast.to_owned().insert_axis(Axis(0));
        assert_eq!(together[row], intervals(&covariance, &center, &constraints, mode.clone(), &one)[0]);
        let (low, high) = together[row];
        let share = |beyond: &dyn Fn(f64) -> bool| {
            draws.iter().filter(|draw| beyond(contrast.dot(*draw))).count() as f64 / draws.len() as f64
        };
        let (below, above) = (share(&|value| value < low), share(&|value| value > high));
        // Five standard errors of a share near a fortieth.
        assert!(
            (below - 0.025).abs() < 1.25e-3 && (above - 0.025).abs() < 1.25e-3,
            "contrast {contrast}: [{low}, {high}] leaves {below} and {above}"
        );
    }
}

/// The estimate of a coefficient that is truly positive scatters around it; the interval of the law
/// cut at zero holds the truth as often as it says, and is shorter than the ordinary one (#2417).
/// The last case has two correlated coefficients with a bound each.
#[test]
fn intervals_beside_a_bound_hold_the_truth_and_are_shorter() {
    let mut rng = StdRng::seed_from_u64(91_137);
    for (truth, correlation, repeats, least) in
        [(0.5, None, 4000, 0.94), (1.5, None, 4000, 0.94), (3.0, None, 4000, 0.94), (0.5, Some(0.7), 400, 0.92)]
    {
        let size = 1 + usize::from(correlation.is_some());
        let shared = correlation.unwrap_or(0.0);
        let covariance = Array2::from_shape_fn((size, size), |(i, j)| if i == j { 1.0 } else { shared });
        let constraints = rows(Array2::eye(size), Array1::zeros(size));
        let contrast = Array2::from_shape_fn((1, size), |(_, k)| if k == 0 { 1.0 } else { 0.0 });
        let (mut held, mut width) = (0, 0.0);
        for _ in 0..repeats {
            let [one, two]: [f64; 2] = std::array::from_fn(|_| StandardNormal.sample(&mut rng));
            let errors = [one, shared * one + (1.0 - shared * shared).sqrt() * two];
            let center = Array1::from_shape_fn(size, |k| truth + errors[k]);
            let mode = center.mapv(|value| value.max(0.0));
            let (low, high) = intervals(&covariance, &center, &constraints, mode, &contrast)[0];
            held += usize::from(low <= truth && truth <= high);
            width += (high - low) / f64::from(repeats);
        }
        let held = held as f64 / f64::from(repeats);
        assert!(held >= least, "truth {truth}, correlation {shared}: {held} of the intervals hold it");
        assert!(width < 3.92 * if truth < 1.0 { 0.85 } else { 1.0 }, "truth {truth}: width {width}");
    }
}

/// The nodes a response is averaged over (#2679): a contrast of two bounded coefficients plus an
/// independent normal part, through a logistic. Every node keeps the bounds, the normal part has
/// its own mean and variance under the weights, and the average is far nearer to that of the
/// density than a normal law with the same two moments.
#[test]
fn a_response_is_averaged_over_the_law_and_not_over_its_moments_2679() {
    const POINTS: usize = 1 << 13;
    let covariance = array![[0.40, 0.24], [0.24, 0.36]];
    let (center, contrast, own) = (array![0.05, -0.10], array![0.70, 0.30], 0.6);
    let constraints = rows(Array2::eye(2), Array1::zeros(2));
    let correction = correction_of(&covariance, &center, &constraints);
    let order = &correction.rows;
    assert_eq!(order.len(), 2, "both bounds are kept");
    let rule = ConstrainedPosteriorJointRule::new(
        &center.select(Axis(0), order),
        &covariance.select(Axis(0), order).select(Axis(1), order),
        &correction.walls,
        1,
    )
    .expect("a rule");
    let response = |eta: f64| 1.0 / (1.0 + (eta - 0.5).exp());
    let mut nodes = Vec::new();
    rule.visit_nodes(0, 0, POINTS, |log_weight, bounded, normal| {
        assert!(bounded.iter().all(|&value| value >= 0.0), "{bounded}");
        nodes.push((log_weight, contrast.select(Axis(0), order).dot(bounded), normal[0]));
        Ok(())
    })
    .expect("the first replicate");
    assert_eq!(nodes.len(), POINTS);
    let heaviest = nodes.iter().map(|node| node.0).fold(f64::NEG_INFINITY, f64::max);
    let mean = |value: &dyn Fn(f64, f64) -> f64| {
        let weights = nodes.iter().map(|node| (node.0 - heaviest).exp());
        let sum: f64 = nodes.iter().zip(weights.clone()).map(|(node, weight)| weight * value(node.1, node.2)).sum();
        sum / weights.sum::<f64>()
    };
    assert!(mean(&|_, normal| normal).abs() < 2e-2);
    assert!((mean(&|_, normal| normal * normal) - 1.0).abs() < 5e-2);

    let hermite = gam_math::quadrature::gauss_hermite_rule(32).expect("a Gauss-Hermite rule");
    let normal_mean = |middle: f64, deviation: f64| {
        let terms = hermite.nodes.iter().zip(&hermite.weights);
        terms
            .map(|(&node, &weight)| weight * response(middle + deviation * std::f64::consts::SQRT_2 * node))
            .sum::<f64>()
            / std::f64::consts::PI.sqrt()
    };
    let [wanted] = plane_means(&center, &covariance, &constraints, |x, y| {
        [normal_mean(contrast[0] * x + contrast[1] * y, own)]
    });
    let variance = contrast.dot(&covariance_under(&correction, &covariance, &constraints).dot(&contrast)) + own * own;
    let by_moments = normal_mean(contrast.dot(&correction.posterior_mean(&center)), variance.sqrt()) - wanted;
    let by_nodes = mean(&|bounded, normal| response(bounded + own * normal)) - wanted;
    assert!(by_moments.abs() > 1e-4, "the two laws differ here: {by_moments:e}");
    assert!(by_nodes.abs() < 0.2 * by_moments.abs(), "{by_nodes:e} against {by_moments:e}");
}
