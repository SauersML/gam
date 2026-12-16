use super::filter::{NOISE_FACTOR, TRANSITION, noise_pivots, process_noise, shift_matrix};
use super::select::{Criterion, Point, log_lambda_domain};
use super::*;

/// Run a block once per supported order, with the order as the constant `$M`.
macro_rules! for_each_order {
    ($M:ident => $body:block) => {{
        {
            const $M: usize = 1;
            $body
        }
        {
            const $M: usize = 2;
            $body
        }
        {
            const $M: usize = 3;
            $body
        }
    }};
}

struct Uniform(u64);

impl Uniform {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let radius = (-2.0 * self.next().max(1e-300).ln()).sqrt();
        radius * (std::f64::consts::TAU * self.next()).cos()
    }
}

type Rows = (Vec<f64>, Vec<f64>, Vec<f64>);

/// The weighted DGP of #2300, whose search once did not terminate.
fn dgp_2300() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = 180usize;
    let mut state: u64 = 0x2300_2300_2300_2300;
    let mut next_unit = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut w = Vec::with_capacity(n);
    for i in 0..n {
        let xi = -2.0 + 4.0 * (i as f64) / ((n - 1) as f64);
        let wi: f64 = if xi < 0.0 { 1.0 } else { 9.0 };
        let u1 = next_unit().max(1e-12);
        let u2 = next_unit();
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        x.push(xi);
        w.push(wi);
        y.push(0.4 + (1.3 * xi).sin() + (0.45 / wi.sqrt()) * z);
    }
    (x, y, w)
}

/// `sin(frequency·x) + x²/2` plus noise on irregular abscissae.
fn noisy_curve(n: usize, frequency: f64, noise: f64, seed: u64) -> Rows {
    let mut uniform = Uniform(seed);
    let x: Vec<f64> = (0..n).map(|_| uniform.next()).collect();
    let y = x
        .iter()
        .map(|&x| (frequency * x).sin() + 0.5 * x * x + noise * uniform.normal())
        .collect();
    (x, y, vec![1.0; n])
}

/// The restricted likelihood by dense generalized least squares on the pooled
/// nodes: `−½[ln|V| + ln|GᵀV⁻¹G| + ν ln(R/ν)]` with `V = q K₀ + W⁻¹`, `K₀` the
/// covariance of the integrated Wiener process started at zero, and `G` the
/// polynomials of degree below `M`.
fn dense_restricted_likelihood<const M: usize>(data: &PooledData, rho: f64) -> f64 {
    let nodes = &data.nodes;
    let n = nodes.len();
    let width = n + M + 1;
    let q = (-rho).exp();
    let mut rows: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let mut row = vec![0.0; width];
            for j in 0..n {
                let (first, second) = if i < j { (i, j) } else { (j, i) };
                let start = process_noise::<M>(nodes[first].x - nodes[0].x);
                let step = shift_matrix::<M>(&TRANSITION, nodes[second].x - nodes[first].x);
                row[j] = q * (0..M).map(|k| step[0][k] * start[k][0]).sum::<f64>();
            }
            row[i] += nodes[i].w.recip();
            for k in 0..M {
                row[n + k] = (nodes[i].x - nodes[0].x).powi(k as i32);
            }
            row[n + M] = nodes[i].y;
            row
        })
        .collect();
    let mut log_determinant = 0.0;
    let mut whitened: Vec<Vec<f64>> = Vec::with_capacity(n);
    for column in 0..n {
        let pivot_row = rows[column].clone();
        let pivot = pivot_row[column];
        log_determinant += pivot.ln();
        for row in rows.iter_mut().skip(column + 1) {
            let factor = row[column] / pivot;
            for j in column..width {
                row[j] -= factor * pivot_row[j];
            }
        }
        whitened.push(
            pivot_row[n..]
                .iter()
                .map(|value| value / pivot.sqrt())
                .collect(),
        );
    }
    let mut gram: Vec<Vec<f64>> = (0..=M)
        .map(|a| {
            (0..=M)
                .map(|b| whitened.iter().map(|row| row[a] * row[b]).sum())
                .collect()
        })
        .collect();
    for column in 0..M {
        let pivot_row = gram[column].clone();
        log_determinant += pivot_row[column].ln();
        for row in gram.iter_mut().skip(column + 1) {
            let factor = row[column] / pivot_row[column];
            for j in column..=M {
                row[j] -= factor * pivot_row[j];
            }
        }
    }
    let dof = (data.rows - M) as f64;
    -0.5 * (log_determinant + dof * ((gram[M][M] + data.within_ties) / dof).ln())
}

fn point<const M: usize>(data: &PooledData, rho: f64) -> Point {
    Criterion::<M> { data }.evaluate(&[rho]).expect("criterion")[0]
}

/// The value agrees with a dense computation that shares no recursion with the
/// filter, and both derivatives agree with central differences.
#[test]
fn criterion_matches_dense_likelihood_and_differences() {
    let mut uniform = Uniform(0x51ab_77);
    let mut x: Vec<f64> = (0..16).map(|_| uniform.next()).collect();
    (x[3], x[5], x[10]) = (x[7], x[7], x[2]);
    let y: Vec<f64> = x
        .iter()
        .map(|&x| (6.0 * x).sin() + 0.3 * uniform.normal())
        .collect();
    let w: Vec<f64> = x.iter().map(|_| 0.4 + 2.0 * uniform.next()).collect();
    for_each_order!(M => {
        let data = PooledData::new(&x, &y, &w, M).expect("pooled data");
        assert_eq!(data.nodes.len(), 13);
        let anchor = -2.0;
        let shift = point::<M>(&data, anchor).value - dense_restricted_likelihood::<M>(&data, anchor);
        for rho in [-9.0, -5.0, -1.0, 3.0] {
            let at = point::<M>(&data, rho);
            let dense = dense_restricted_likelihood::<M>(&data, rho) + shift;
            assert!(
                (at.value - dense).abs() <= 1e-9 * (1.0 + dense.abs()),
                "order {M}, rho {rho}: value {} against dense {dense}", at.value
            );
            let h = 1e-4;
            let (below, above) = (point::<M>(&data, rho - h), point::<M>(&data, rho + h));
            let slope = (above.value - below.value) / (2.0 * h);
            let curvature = (above.slope - below.slope) / (2.0 * h);
            assert!(
                (at.slope - slope).abs() <= 1e-6 * (1.0 + slope.abs()),
                "order {M}, rho {rho}: slope {} against {slope}", at.slope
            );
            assert!(
                (at.curvature - curvature).abs() <= 1e-6 * (1.0 + curvature.abs()),
                "order {M}, rho {rho}: curvature {} against {curvature}", at.curvature
            );
        }
    });
}

/// The two inequalities the cell bounds rest on, `|(ln R)⁽⁵⁾| ≤ 12.25 pq` and
/// `|(ln R)″| ≤ pq`, on random mixtures. The ratios `s⁽ᵏ⁾/s` are the
/// complete Bell polynomials of the derivatives of `ln s`.
#[test]
fn log_mixture_derivative_bounds_hold() {
    let mut uniform = Uniform(0x9e37_79b9);
    let mut tightest = 0.0_f64;
    for _ in 0..20_000 {
        let atoms = 1 + (4.0 * uniform.next()) as usize;
        let mut moments = [0.0; 6];
        let mut mass = 0.0;
        for _ in 0..atoms {
            let u = 1.0 / (1.0 + (12.0 * uniform.next() - 6.0).exp());
            let weight = (8.0 * uniform.next() - 4.0).exp();
            let (s, us) = (1.0 - u, u * (1.0 - u));
            let l1 = u;
            let l2 = -us;
            let l3 = -us * (u - s);
            let l4 = -us * (1.0 - 6.0 * us);
            let l5 = -us * (u - s) * (1.0 - 12.0 * us);
            let ratios = [
                1.0,
                l1,
                l1 * l1 + l2,
                l1.powi(3) + 3.0 * l1 * l2 + l3,
                l1.powi(4) + 6.0 * l1 * l1 * l2 + 4.0 * l1 * l3 + 3.0 * l2 * l2 + l4,
                l1.powi(5)
                    + 10.0 * l1.powi(3) * l2
                    + 10.0 * l1 * l1 * l3
                    + 15.0 * l1 * l2 * l2
                    + 5.0 * l1 * l4
                    + 10.0 * l2 * l3
                    + l5,
            ];
            mass += weight;
            for (moment, ratio) in moments.iter_mut().zip(ratios) {
                *moment += weight * ratio;
            }
        }
        let [_, r1, r2, r3, r4, r5] = moments.map(|moment| moment / mass);
        let second = r2 - r1 * r1;
        let fifth = r5 - 5.0 * r4 * r1 - 10.0 * r3 * r2 + 20.0 * r3 * r1 * r1 + 30.0 * r2 * r2 * r1
            - 60.0 * r2 * r1.powi(3)
            + 24.0 * r1.powi(5);
        let product = r1 * (1.0 - r1);
        assert!(
            second.abs() <= product + 1e-13,
            "second derivative {second} above {product}"
        );
        assert!(
            fifth.abs() <= 12.25 * product + 1e-12,
            "fifth derivative {fifth} above bound"
        );
        tightest = tightest.max(fifth.abs() / product);
    }
    assert!(
        tightest > 0.9,
        "the sample must reach the bound's own scale, got {tightest}"
    );
}

/// The factored process noise reproduces the closed form, and reversing time
/// flips the sign of its step.
#[test]
fn process_noise_factor_matches_closed_form() {
    for_each_order!(M => {
        let delta = 0.7;
        let unit = shift_matrix::<M>(&NOISE_FACTOR, delta);
        let pivots = noise_pivots::<M>(delta);
        let noise = process_noise::<M>(delta);
        let back = shift_matrix::<M>(&TRANSITION, -delta);
        let reversed = product(&back, &unit);
        let mirrored = shift_matrix::<M>(&NOISE_FACTOR, -delta);
        for i in 0..M {
            for j in 0..M {
                let entry: f64 = (0..M).map(|k| unit[i][k] * pivots[k] * unit[j][k]).sum();
                assert!((entry - noise[i][j]).abs() <= 1e-15, "order {M} noise ({i},{j})");
                assert!(
                    (reversed[i][j] - mirrored[i][j]).abs() <= 1e-15,
                    "order {M} reversal ({i},{j})"
                );
            }
        }
        assert!((filter::unit_level_variance(M) - process_noise::<M>(1.0)[0][0]).abs() <= 1e-16);
    });
}

/// Data the search must handle: several local maxima, optima on either edge,
/// ties, near-ties, uneven gaps and weights over many orders of magnitude.
fn search_fixtures() -> Vec<Rows> {
    let mut fixtures = vec![dgp_2300()];
    let payload: Vec<f64> = (0..40).map(|i| f64::from(i) / 39.0).collect();
    let noise_free = payload.iter().map(|&x| (4.0 * x).sin() + 0.1 * x).collect();
    fixtures.push((payload, noise_free, vec![1.0; 40]));
    let mut uniform = Uniform(0x1234_5678_9abc);
    for case in 0..60 {
        let n = [5, 8, 12, 25][case % 4];
        let mut x: Vec<f64> = (0..n).map(|_| uniform.next()).collect();
        if case % 5 == 0 {
            x.iter_mut().for_each(|x| *x = (8.0 * *x).round() / 8.0);
        } else if case % 5 == 1 {
            x.iter_mut().for_each(|x| *x = x.powi(4));
        } else if case % 5 == 2 {
            for i in (2..n).step_by(3) {
                x[i] = x[i - 1] + 1e-9 * (1.0 + uniform.next());
            }
        }
        let frequency = [0.0, 3.0, 9.0, 30.0][(case / 4) % 4];
        let noise = [0.02, 0.5, 3.0][case % 3];
        let y = x
            .iter()
            .map(|&x| (frequency * x).sin() + noise * uniform.normal())
            .collect();
        let spread = [0.0, 1.5, 6.0][(case / 3) % 3];
        let w = (0..n).map(|_| (spread * uniform.normal()).exp()).collect();
        fixtures.push((x, y, w));
    }
    fixtures
}

/// No point of a dense scan beats the selected one, and the selection costs a
/// handful of passes whatever the data look like.
#[test]
fn search_reaches_the_global_maximum_in_few_evaluations() {
    for (case, (x, y, w)) in search_fixtures().into_iter().enumerate() {
        for_each_order!(M => {
            let mut distinct = x.clone();
            distinct.sort_by(f64::total_cmp);
            distinct.dedup();
            if distinct.len() > M + 1 {
                let data = PooledData::new(&x, &y, &w, M).expect("pooled data");
                let criterion = Criterion::<M> { data: &data };
                let selection = criterion.maximize().expect("selection");
                assert!(
                    selection.evaluations <= 96,
                    "case {case}, order {M}: {} evaluations", selection.evaluations
                );
                let (lo, hi) = log_lambda_domain(&data.nodes, M).expect("domain");
                let scan: Vec<f64> =
                    (0..=400).map(|i| lo + (hi - lo) * f64::from(i) / 400.0).collect();
                for rival in criterion.evaluate(&scan).expect("scan") {
                    let chosen = selection.point;
                    assert!(
                        rival.value <= chosen.value + 1e-8 * (1.0 + chosen.value.abs()),
                        "case {case}, order {M}: {} at {} beats {} at {}",
                        rival.value, rival.rho, chosen.value, chosen.rho
                    );
                }
            }
        });
    }
}

/// The evaluation count is set by the shape of the criterion, not by `n`, so a
/// fit is linear in the number of rows.
#[test]
fn evaluation_count_does_not_grow_with_the_data() {
    for_each_order!(M => {
        let count = |n: usize| {
            let (x, y, w) = noisy_curve(n, 6.0, 0.3, 0xfeed_beef);
            let data = PooledData::new(&x, &y, &w, M).expect("pooled data");
            Criterion::<M> { data: &data }.maximize().expect("selection").evaluations
        };
        let (small, large) = (count(1_000), count(16_000));
        assert!(
            small <= 64 && large <= 64,
            "order {M}: {small} evaluations at n = 1,000 and {large} at n = 16,000"
        );
    });
}

/// Two of the first abscissae a millionth of the range apart carry almost the
/// information of a tie, so the posterior must be that of the tie. A recursion
/// that subtracts covariances of the size of the unresolved slope's loses it.
#[test]
fn near_tied_leading_abscissae_match_the_tie() {
    let (mut x, y, w) = noisy_curve(24, 5.0, 0.2, 0x0dd_ba11);
    x.sort_by(f64::total_cmp);
    x[1] = x[0];
    let mut near = x.clone();
    near[1] = x[0] + 1e-6 * (x[23] - x[0]);
    for order in 1..=MAX_ORDER {
        for log_lambda in [-12.0, -4.0, 4.0] {
            let tied = fit_spline_scan_at(&x, &y, &w, log_lambda, Some(1.0), order).expect("tied");
            let split =
                fit_spline_scan_at(&near, &y, &w, log_lambda, Some(1.0), order).expect("near-tied");
            assert_eq!(split.knots.len(), tied.knots.len() + 1);
            for knot in 1..tied.knots.len() {
                let gap = (split.mean[knot + 1] - tied.mean[knot]).abs();
                let scale = tied.var[knot].sqrt();
                assert!(
                    gap <= 1e-4 * scale
                        && (split.var[knot + 1] - tied.var[knot]).abs() <= 1e-4 * tied.var[knot],
                    "order {order}, log lambda {log_lambda}, knot {knot}: mean gap {gap:e}, \
                     variance {} against {}",
                    split.var[knot + 1],
                    tied.var[knot]
                );
            }
        }
    }
}

/// Leading abscissae that differ by rounding give the fit of the exact tie. Where
/// the pair would fix a slope it is pooled; order 1 has none and keeps both.
#[test]
fn leading_abscissae_equal_to_rounding_fit_as_the_tie() {
    let (mut x, y, w) = noisy_curve(24, 5.0, 0.2, 0x0dd_ba11);
    x.sort_by(f64::total_cmp);
    x[1] = x[0];
    let mut near = x.clone();
    near[1] = x[0].next_up();
    for order in 1..=MAX_ORDER {
        let tied = fit_spline_scan(&x, &y, &w, order).expect("tied");
        let split = fit_spline_scan(&near, &y, &w, order).expect("rounded");
        assert_eq!(
            split.knots.len(),
            tied.knots.len() + usize::from(order == 1)
        );
        assert!((split.log_lambda() - tied.log_lambda()).abs() <= 1e-6);
        assert!((split.sigma2 - tied.sigma2).abs() <= 1e-9 * tied.sigma2);
    }
}

/// A leading cluster far tighter than the gap behind it fixes a slope so large
/// that the level after the gap keeps no digits below its standard error. Noise
/// far below the response is no such case: the curve passes through the data.
#[test]
fn only_lost_digits_are_refused() {
    let (mut x, mut y, w) = noisy_curve(1_000, 6.0, 0.3, 0x0dd_ba11);
    for (i, x) in x.iter_mut().enumerate() {
        *x = if i < 4 { 1e-14 * i as f64 } else { 0.05 + 0.95 * *x };
    }
    for order in 2..=MAX_ORDER {
        let error = fit_spline_scan(&x, &y, &w, order).expect_err("a cluster before a gap");
        assert!(
            matches!(error, SplineScanError::UnresolvedSpacing { .. }),
            "order {order}: {error}"
        );
    }
    let (x, _, _) = noisy_curve(1_000, 6.0, 0.3, 0x0dd_ba11);
    for (x, y) in x.iter().zip(&mut y) {
        *y = (6.0 * x).sin();
    }
    for order in 1..=MAX_ORDER {
        let fit = fit_spline_scan(&x, &y, &w, order).expect("a curve without noise");
        let worst = x
            .iter()
            .zip(&y)
            .map(|(&x, y)| (fit.predict(x).expect("prediction").0 - y).abs())
            .fold(0.0_f64, f64::max);
        assert!(worst < 1e-8, "order {order}: misses a data point by {worst:e}");
    }
}

/// A response the null space reproduces has no noise to estimate.
#[test]
fn polynomial_response_reports_no_residual() {
    let x: Vec<f64> = (0..12).map(|i| f64::from(i) / 4.0).collect();
    let y: Vec<f64> = x.iter().map(|&x| 1.0 + 2.0 * x).collect();
    let w = vec![1.0; x.len()];
    for order in 2..=MAX_ORDER {
        let error = fit_spline_scan(&x, &y, &w, order).expect_err("a line has no residual");
        assert!(
            matches!(error, SplineScanError::NoResidual { .. }),
            "order {order}: {error}"
        );
    }
}

/// The derived domain contains the resolvability interval of the pencil's exact
/// spectrum (#2902), formed densely from the definition the `O(n)` bounds stand
/// in for: the zero-start level covariance `K₀`, whitened by `W^{1/2}` and
/// compressed onto the contrasts orthogonal to `√w·(x − x₀)^k` for `k < m`.
#[test]
fn log_lambda_domain_contains_the_exact_spectrum_resolvability_interval_2902() {
    use faer::Side;
    use gam_linalg::faer_ndarray::FaerEigh;
    use ndarray::{Array1, Array2, Axis};

    let x = [0.0, 0.3, 0.55, 1.1, 1.4, 2.0, 2.6, 2.8, 3.4, 4.0];
    let w = [0.5, 2.0, 1.0, 3.0, 0.7, 1.3, 2.2, 0.4, 1.8, 1.1];
    let y = x.map(f64::sin);
    let n = x.len();
    for_each_order!(M => {
        let data = PooledData::new(&x, &y, &w, M).expect("pooled data");
        let covariance = Array2::from_shape_fn((n, n), |(s, t)| {
            let (first, second) = if s < t { (s, t) } else { (t, s) };
            let start = process_noise::<M>(x[first] - x[0]);
            let step = shift_matrix::<M>(&TRANSITION, x[second] - x[first]);
            let level: f64 = (0..M).map(|k| step[0][k] * start[k][0]).sum();
            (w[s] * w[t]).sqrt() * level
        });
        let mut projector = Array2::<f64>::eye(n);
        for power in 0..M {
            let polynomial =
                Array1::from_shape_fn(n, |t| w[t].sqrt() * (x[t] / x[n - 1]).powi(power as i32));
            let mut direction = projector.dot(&polynomial);
            direction /= direction.dot(&direction).sqrt();
            for i in 0..n {
                for j in 0..n {
                    projector[[i, j]] -= direction[i] * direction[j];
                }
            }
        }
        let (kept, vectors) = projector.eigh(Side::Lower).expect("projector eigenvectors");
        let columns: Vec<usize> = (0..n).filter(|&j| kept[j] > 0.5).collect();
        assert_eq!(columns.len(), n - M, "order {M} contrast frame");
        let frame = vectors.select(Axis(1), &columns);
        let (kappas, _) = frame
            .t()
            .dot(&covariance)
            .dot(&frame)
            .eigh(Side::Lower)
            .expect("pencil eigenvalues");
        let least = kappas.iter().copied().fold(f64::INFINITY, f64::min);
        let greatest = kappas.iter().copied().fold(0.0, f64::max);
        assert!(least > 0.0, "order {M}: every penalized mode carries curvature");
        let resolution = gam_problem::log_gradient_resolution();
        let (lo, hi) = log_lambda_domain(&data.nodes, M).expect("derived domain");
        assert!(gam_problem::LOG_STRENGTH_MIN < lo && hi < gam_problem::LOG_STRENGTH_MAX);
        assert!(
            lo <= resolution + least.ln() && greatest.ln() - resolution <= hi,
            "order {M}: [{lo}, {hi}] must contain the spectrum's interval"
        );
    });
}

/// `x → a·x` moves every pencil eigenvalue by `a^{2m−1}` and `w → c·w` by
/// `c`, so both domain edges must move by exactly `(2m−1)·ln a + ln c`
/// (#1214, #2902).
#[test]
fn log_lambda_domain_is_covariate_and_weight_scale_equivariant_2902() {
    let (x, y, w) = dgp_2300();
    let covariate_scale = 1.0e3_f64;
    let weight_scale = 1.0e-2_f64;
    let scaled_x: Vec<f64> = x.iter().map(|value| covariate_scale * value).collect();
    let scaled_w: Vec<f64> = w.iter().map(|value| weight_scale * value).collect();
    for order in 1..=MAX_ORDER {
        let data = PooledData::new(&x, &y, &w, order).expect("pooled data");
        let scaled_data =
            PooledData::new(&scaled_x, &y, &scaled_w, order).expect("scaled pooled data");
        let (lo, hi) = log_lambda_domain(&data.nodes, order).expect("derived domain");
        let (scaled_lo, scaled_hi) =
            log_lambda_domain(&scaled_data.nodes, order).expect("scaled derived domain");
        let shift = (2 * order - 1) as f64 * covariate_scale.ln() + weight_scale.ln();
        let tolerance = f64::EPSILON.sqrt() * (1.0 + shift.abs() + lo.abs().max(hi.abs()));
        assert!(
            (scaled_lo - lo - shift).abs() <= tolerance
                && (scaled_hi - hi - shift).abs() <= tolerance,
            "order-{order} domain [{lo}, {hi}] must move by {shift} under the rescale, \
             got [{scaled_lo}, {scaled_hi}]"
        );
    }
}

/// A hand-built persisted state, valid by `from_state`'s own structural
/// rules: `state` is `order` per knot, `cov` the `order(order+1)/2` upper
/// triangle per knot, `gain` the full `order²` per knot, one weight per
/// knot, strictly increasing knots, `sigma2 > 0`, and an in-range
/// `log_lambda`. No fitting is involved.
fn hand_built_state(order: usize) -> SplineScanState {
    let knots = vec![0.0, 0.25, 0.6, 1.0, 1.4];
    let knot_count = knots.len();
    let tri = order * (order + 1) / 2;
    SplineScanState {
        order,
        state: (0..order * knot_count)
            .map(|i| 0.1 + 0.07 * i as f64)
            .collect(),
        // Diagonal-leading per knot so restored variances stay positive.
        cov: (0..tri * knot_count)
            .map(|i| {
                if i % tri == 0 {
                    0.5 + 0.01 * i as f64
                } else {
                    0.02
                }
            })
            .collect(),
        gain: (0..order * order * knot_count)
            .map(|i| 0.03 * ((i % 5) as f64))
            .collect(),
        node_weight: (0..knot_count).map(|i| 1.0 + 0.25 * i as f64).collect(),
        knots,
        log_lambda: 0.35,
        sigma2: 1.75,
        restricted_loglik: -12.5,
        log_likelihood: -8.25,
        training_sample_size: std::num::NonZeroU64::new(64).expect("64 is nonzero"),
        data_sse: 3.25,
    }
}

/// The persistence contract (#1034, #1044) holds for any valid state, whoever
/// produced it, so it is tested without a fit.
#[test]
fn persistence_seam_round_trips_without_the_optimizer_2614() {
    for order in 1..=MAX_ORDER {
        let built = hand_built_state(order);
        let fit = SplineScanFit::from_state(&built).expect("hand-built state must restore");
        let json = serde_json::to_string(&fit.to_state()).expect("serialize state");
        let parsed: SplineScanState = serde_json::from_str(&json).expect("deserialize state");
        let restored = SplineScanFit::from_state(&parsed).expect("restore fit");

        assert_eq!(fit.order, restored.order, "order drifted (m={order})");
        assert_eq!(fit.knots, restored.knots, "knots drifted (m={order})");
        assert_eq!(fit.log_lambda.to_bits(), restored.log_lambda.to_bits());
        assert_eq!(fit.sigma2.to_bits(), restored.sigma2.to_bits());
        assert_eq!(
            fit.log_likelihood.to_bits(),
            restored.log_likelihood.to_bits()
        );
        assert_eq!(fit.edf().to_bits(), restored.edf().to_bits());
        assert_eq!(fit.deviance().to_bits(), restored.deviance().to_bits());
        assert_eq!(fit.training_sample_size(), restored.training_sample_size());

        // Off-knot bridge, exact knot hits, and both extrapolation sides.
        for &xq in &[-0.3, 0.0, 0.13, 0.6, 1.0, 1.4, 1.9] {
            let (m0, v0) = fit.predict(xq).expect("predict original");
            let (m1, v1) = restored.predict(xq).expect("predict restored");
            assert_eq!(
                m0.to_bits(),
                m1.to_bits(),
                "mean drift at x={xq} (m={order})"
            );
            assert_eq!(
                v0.to_bits(),
                v1.to_bits(),
                "variance drift at x={xq} (m={order})"
            );
        }

        // Corrupt payloads fail loudly, not inside a later predict.
        let mut bad = fit.to_state();
        bad.cov.truncate(bad.cov.len() - 1);
        SplineScanFit::from_state(&bad).expect_err("length mismatch must error");
        let mut bad = fit.to_state();
        bad.sigma2 = -1.0;
        SplineScanFit::from_state(&bad).expect_err("non-positive sigma2 must error");
        let mut bad = fit.to_state();
        bad.knots[2] = bad.knots[1];
        SplineScanFit::from_state(&bad).expect_err("non-increasing knots must error");
    }
}

/// The unit of the response changes neither `λ` nor whether there is a fit.
#[test]
fn the_unit_of_the_response_does_not_matter() {
    let (x, y, w) = noisy_curve(200, 6.0, 0.1, 19);
    for order in 1..=MAX_ORDER {
        let plain = fit_spline_scan(&x, &y, &w, order).expect("plain");
        for unit in [1e-13, 1e13] {
            let y: Vec<f64> = y.iter().map(|value| unit * value).collect();
            let scaled = fit_spline_scan(&x, &y, &w, order).expect("scaled");
            assert!((scaled.log_lambda - plain.log_lambda).abs() < 1e-6);
            assert!((scaled.sigma2 / (unit * unit * plain.sigma2) - 1.0).abs() < 1e-6);
        }
    }
}

/// A constant response shift is an exact null-space transformation for
/// every supported spline order. Pin that theorem at the fixed-lambda
/// evaluator seam, including tied rows with non-unit weights: all invariant
/// quantities must be bit-identical, and the only moving state coordinate
/// must be the published function level. Ties are essential here because
/// centering only after their weighted pooling leaves the old origin leak
/// alive before the recurrence starts.
#[test]
fn fixed_scan_evaluator_uses_a_response_translation_free_chart_2790() {
    let x = [0.0, 0.0, 0.25, 0.5, 0.5, 1.0, 1.5, 2.0];
    let y: [f64; 8] = [0.0, 0.25, -0.5, 0.75, 1.0, -0.25, 0.5, 0.125];
    let shift = 1024.0_f64;
    let shifted_y = y.map(|value| value + shift);
    let w = [0.3, 1.7, 2.25, 0.6, 1.4, 3.1, 0.75, 2.6];

    for order in 1..=MAX_ORDER {
        let plain =
            fit_spline_scan_at(&x, &y, &w, -1.25, None, order).expect("plain fixed-lambda scan");
        let shifted = fit_spline_scan_at(&x, &shifted_y, &w, -1.25, None, order)
            .expect("shifted fixed-lambda scan");
        assert!(
            plain.knots.len() < x.len(),
            "fixture must exercise tied-row pooling"
        );
        assert_eq!(plain.knots, shifted.knots);
        assert_eq!(plain.node_weight, shifted.node_weight);

        for (label, left, right) in [
            ("sigma2", plain.sigma2, shifted.sigma2),
            (
                "restricted log likelihood",
                plain.restricted_loglik,
                shifted.restricted_loglik,
            ),
            (
                "Gaussian log likelihood",
                plain.log_likelihood,
                shifted.log_likelihood,
            ),
            ("data SSE", plain.data_sse, shifted.data_sse),
            ("EDF", plain.edf(), shifted.edf()),
        ] {
            assert_eq!(
                left.to_bits(),
                right.to_bits(),
                "order {order}: {label} moved under a constant response shift"
            );
        }
        for node in 0..plain.knots.len() {
            assert_eq!(
                shifted.mean[node].to_bits(),
                (plain.mean[node] + shift).to_bits(),
                "order {order}: fitted level at node {node} is not exactly equivariant"
            );
            assert_eq!(
                shifted.var[node].to_bits(),
                plain.var[node].to_bits(),
                "order {order}: posterior variance moved at node {node}"
            );
        }
        assert_eq!(shifted.deriv, plain.deriv);
    }
}

/// `deviance()` must be the weighted DATA residual sum of squares at the
/// fitted values, not the profiled REML quadratic. For order 1 on
/// `x = (0, 1)`, `y = (0, 1)`, unit weights, λ = 1, the posterior mean is
/// `(1/3, 2/3)`: the data SSE is `2·(1/3)² = 2/9`, while
/// `σ̂²·(n − order) = 1/3` carries an extra `1/9` of process/roughness
/// energy.
#[test]
fn deviance_is_data_sse_not_penalized_quadratic() {
    let x = [0.0, 1.0];
    let y = [0.0, 1.0];
    let w = [1.0, 1.0];
    let fit = fit_spline_scan_at(&x, &y, &w, 0.0, None, 1).expect("order-1 fit");
    // Self-consistency against a direct recomputation at the fitted values.
    let manual: f64 = x
        .iter()
        .zip(&y)
        .zip(&w)
        .map(|((&xi, &yi), &wi)| {
            let (m, _) = fit.predict(xi).expect("predict at knot");
            wi * (yi - m) * (yi - m)
        })
        .sum();
    assert!(
        (fit.deviance() - manual).abs() <= 1e-12 * manual.max(1e-300),
        "deviance {} != recomputed data SSE {manual}",
        fit.deviance()
    );
    assert!(
        (fit.deviance() - 2.0 / 9.0).abs() < 1e-10,
        "deviance {} != 2/9",
        fit.deviance()
    );
    // The old proxy is strictly larger: it includes penalty energy.
    let reml_quadratic = fit.sigma2 * (fit.training_sample_size() as f64 - fit.order as f64);
    assert!(fit.deviance() < reml_quadratic);
}

#[test]
fn full_gaussian_log_likelihood_keeps_raw_weight_normalizer_and_round_trips() {
    // The first two rows share an abscissa. Their individual log-weight
    // normalizers cannot be recovered from the pooled node weight.
    let x = [0.0, 0.0, 1.0, 2.0];
    let y = [0.2, -0.1, 0.8, 1.4];
    let w = [0.5, 2.0, 1.5, 3.0];
    let sigma2 = 1.7;
    let fit = fit_spline_scan_at(&x, &y, &w, 0.2, Some(sigma2), 1).expect("weighted order-1 fit");

    let sum_log_weights = w.iter().map(|weight| weight.ln()).sum::<f64>();
    let expected = -0.5
        * (fit.deviance() / sigma2 + x.len() as f64 * (std::f64::consts::TAU.ln() + sigma2.ln())
            - sum_log_weights);
    assert!((fit.log_likelihood - expected).abs() <= 1e-12 * expected.abs().max(1.0));

    let pooled_log_weights = fit
        .node_weight
        .iter()
        .map(|weight| weight.ln())
        .sum::<f64>();
    let pooled_wrong = -0.5
        * (fit.deviance() / sigma2 + x.len() as f64 * (std::f64::consts::TAU.ln() + sigma2.ln())
            - pooled_log_weights);
    assert!(
        (fit.log_likelihood - pooled_wrong).abs() > 1e-3,
        "raw-row weight normalizer must not collapse to pooled weights"
    );

    let restored = SplineScanFit::from_state(&fit.to_state()).expect("restore fit");
    assert_eq!(
        fit.log_likelihood.to_bits(),
        restored.log_likelihood.to_bits()
    );

    let mut incomplete = serde_json::to_value(fit.to_state()).expect("serialize state");
    incomplete
        .as_object_mut()
        .expect("state serializes as an object")
        .remove("log_likelihood");
    let error = serde_json::from_value::<SplineScanState>(incomplete)
        .expect_err("log_likelihood is a required wire field");
    assert!(error.to_string().contains("missing field `log_likelihood`"));
}

/// The off-knot law is continuous where its three formulas meet, and reduces to
/// the stored posterior at the knots.
#[test]
fn prediction_is_continuous_across_knots() {
    let (x, y, w) = noisy_curve(30, 6.0, 0.2, 0xabc_def);
    for order in 1..=MAX_ORDER {
        let fit = fit_spline_scan(&x, &y, &w, order).expect("fit");
        for (knot, &at) in fit.knots.iter().enumerate() {
            assert_eq!(
                fit.predict(at).expect("knot"),
                (fit.mean[knot], fit.var[knot])
            );
            for beside in [at - 1e-11, at + 1e-11] {
                let (mean, variance) = fit.predict(beside).expect("beside a knot");
                assert!(
                    (mean - fit.mean[knot]).abs() <= 1e-6 * fit.var[knot].sqrt()
                        && (variance - fit.var[knot]).abs() <= 1e-6 * fit.var[knot],
                    "order {order}, knot {knot}: ({mean}, {variance}) against ({}, {})",
                    fit.mean[knot],
                    fit.var[knot]
                );
            }
        }
    }
}
