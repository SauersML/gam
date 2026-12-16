//! The inner solver: a trust-region Newton method on all coefficient blocks at
//! once. The parent module prepares the start; every solve runs here.

use super::*;
use crate::face_model::FaceModel;

/// How far rounding can move each coordinate of `∇F = S_λβ − ∇ℓ − ∇Φ` (#2812): `data`, the band
/// of `∇ℓ`, with those of the penalty products and of the Jeffreys score (#3345).
///
/// A sum of `k` terms rounds by `γ_k` times the sum of their magnitudes, which cancellation does
/// not reduce. The coefficients enter: a band from `‖S‖` alone certified a residual of 0.15.
fn stationarity_bands(
    mut data: Array1<f64>,
    s_lambdas: &[Array2<f64>],
    states: &[ParameterBlockState],
    joint_bundle: Option<&gam_problem::JointPenaltyBundle>,
    jeffreys_score_band: Option<&Array1<f64>>,
) -> Result<Array1<f64>, CustomFamilyError> {
    let growth = gam_linalg::roundoff::accumulation_growth;
    let magnitude = |matrix: &Array2<f64>, beta: &Array1<f64>| {
        matrix.mapv(f64::abs).dot(&beta.mapv(f64::abs))
    };
    let mut start = 0;
    for (s_lambda, state) in s_lambdas.iter().zip(states) {
        let end = start + state.beta.len();
        data.slice_mut(s![start..end])
            .scaled_add(growth(end - start + 1), &magnitude(s_lambda, &state.beta));
        start = end;
    }
    if let Some(bundle) = joint_bundle {
        let beta: Array1<f64> =
            states.iter().flat_map(|state| state.beta.iter().copied()).collect();
        let depth = beta.len() + bundle.specs().len() + 2;
        for (spec, lambda) in bundle.specs().iter().zip(bundle.lambdas()) {
            data.scaled_add(growth(depth) * lambda, &magnitude(&spec.matrix, &beta));
        }
        if let Some(held) = bundle.held() {
            let direction = held.direction.mapv(f64::abs);
            let along = direction.dot(&beta.mapv(f64::abs)) + held.place.abs();
            data.scaled_add(growth(depth + 2) * held.strength * along, &direction);
        }
    }
    if let Some(score_band) = jeffreys_score_band {
        data += score_band;
    }
    if data.iter().any(|band| !band.is_finite()) {
        return Err(CustomFamilyError::trial_point(
            "joint Newton: the rounding bands of the gradient are not finite".to_string(),
        ));
    }
    Ok(data)
}

/// The band of `∇ℓ` from the sum over its rows, where the workspace measures their magnitudes
/// (#2976). Near a mode the gradient is small while its rows are not, so a band read off the
/// gradient is too narrow.
fn row_sum_bands(
    workspace: Option<&Arc<dyn ExactNewtonJointHessianWorkspace>>,
    total_p: usize,
) -> Result<Option<Array1<f64>>, CustomFamilyError> {
    let Some(workspace) = workspace else {
        return Ok(None);
    };
    let Some(accumulation) = workspace.joint_gradient_accumulation()? else {
        return Ok(None);
    };
    if accumulation.absolute_sums.len() != total_p {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "joint Newton: the measured gradient sums do not have {total_p} coordinates"
            ),
        });
    }
    let growth = gam_linalg::roundoff::accumulation_growth(accumulation.accumulation_depth);
    Ok(Some(accumulation.absolute_sums * growth))
}

/// The band of `∇ℓ` from the rounding of the predictors it is evaluated at.
///
/// `η = Xβ` is formed to within `γ_{p+1}|X||β|`, and an error `δη` moves the score by `XᵀWδη`. For
/// `W ⪰ 0` Cauchy and Schwarz bound that by `γ_{p+1}·√H_ii·Σ_j |β_j|√H_jj` with `H = XᵀWX`, so the
/// diagonal of the likelihood's Hessian is enough. The band is an estimate where that curvature is
/// indefinite, and where one coefficient moves several predictors of a row: each rounds by itself,
/// while their parts of `H_jj` can cancel. Rounding in the offsets is not in it.
fn predictor_rounding_bands(hessian: &Array2<f64>, beta: &Array1<f64>) -> Array1<f64> {
    let root = hessian.diag().mapv(|curvature| curvature.abs().sqrt());
    let size = root.dot(&beta.mapv(f64::abs));
    root * (gam_linalg::roundoff::accumulation_growth(beta.len() + 1) * size)
}

#[cfg(test)]
mod rounding_tests {
    use super::{inf_norm, predictor_rounding_bands, stationarity_bands};
    use gam_problem::{JointPenaltyBundle, JointPenaltySpec, ParameterBlockState};
    use ndarray::{Array1, Array2, array};
    use std::sync::Arc;

    #[test]
    fn joint_penalty_cancellation_retains_its_arithmetic_budget() {
        let matrix = array![[1.0, -1.0], [-1.0, 1.0]];
        let beta = array![1.0, 1.0];
        let log_lambda = 1e12_f64.ln();
        let bundle = JointPenaltyBundle::new(
            Arc::new(vec![JointPenaltySpec {
                label: None,
                matrix: matrix.clone(),
                initial_log_lambda: log_lambda,
                nullspace_dim: 1,
                group: None,
            }]),
            vec![log_lambda],
            2,
        ).expect("rank-one difference penalty is valid");
        let band = |s_lambda: Array2<f64>, beta: &Array1<f64>, bundle: Option<&JointPenaltyBundle>| {
            let state = ParameterBlockState { beta: beta.clone(), eta: Array1::zeros(1) };
            let bands = stationarity_bands(Array1::zeros(2), &[s_lambda], &[state], bundle, None)
                .expect("finite bands");
            inf_norm(&bands)
        };
        // S beta vanishes, but the dense product subtracts two large terms.
        let local = band(matrix * log_lambda.exp(), &beta, None);
        let joint = band(Array2::zeros((2, 2)), &beta, Some(&bundle));
        assert!(local > 0.0);
        assert!(joint >= local, "full-width representation lost the local rounding budget");
        assert_eq!(
            band(Array2::zeros((2, 2)), &array![0.0, 0.0], Some(&bundle)),
            0.0,
            "matrix norm alone must not certify a nonstationary mode",
        );
    }

    /// Two predictors of one row are coupled, and their weights lie twelve decades apart.
    #[test]
    fn the_predictor_band_holds_the_rounding_of_every_row_4592() {
        let design = array![[1.0, 0.3, -2.0], [1.0, -0.7, 0.5], [1.0, 1.1, 40.0]];
        let output = [0, 1, 1];
        let weights = [
            [[1e12, 9e5], [9e5, 1.0]],
            [[2.0, -1.0], [-1.0, 3e6]],
            [[0.0, 0.0], [0.0, 5.0]],
        ];
        let beta = array![12.0, -7.0, 0.01];
        let weighted = |row: usize, i: usize, j: usize| {
            design[[row, i]] * weights[row][output[i]][output[j]] * design[[row, j]]
        };
        let hessian = Array2::from_shape_fn((3, 3), |(i, j)| {
            (0..3).map(|row| weighted(row, i, j)).sum::<f64>()
        });
        let bands = predictor_rounding_bands(&hessian, &beta);
        for i in 0..3 {
            let moved: f64 = (0..3)
                .flat_map(|row| (0..3).map(move |j| (row, j)))
                .map(|(row, j)| (weighted(row, i, j) * beta[j]).abs())
                .sum();
            assert!(bands[i] >= gam_linalg::roundoff::accumulation_growth(4) * moved, "{i}");
        }
    }
}

/// What the last accepted step says about the direction the solve was still
/// descending when a stall or divergence guard stopped it (gam#2695, gam#4592).
enum DescendingRayReading {
    /// A penalty rises along the step, and raising its strengths by the named ratio
    /// makes the step stationary.
    Closable(gam_problem::RayRestoration),
    /// The step descends the penalized objective and no penalty rises along it, so no
    /// strength closes the ray.
    Unpenalized {
        likelihood_slope: f64,
        penalty_slope: f64,
        step_inf: f64,
    },
    /// The step does not descend the penalized objective to first order, or the
    /// shapes do not line up: no ray is read.
    NoRay,
}

/// Read the direction the last accepted step was descending.
///
/// Along `δ` the penalized objective changes to first order by `D = L + Σ_k P_k`, with the
/// likelihood slope `L = −∇ℓ·δ` and the slope `P_k = (S_k β)·δ` of what one ratio of
/// strengths scales: all penalties of one block, or one penalty that spans the blocks, as a
/// multinomial's do. Raising `k` by the ratio `1 − D/P_k` makes the step stationary, and that
/// ratio exceeds 1 exactly when `D < 0` and `P_k > 0`. The smallest such raise is reported.
///
/// Where `D < 0` and no penalty rises, no strength closes the ray. It is a ray only while the
/// objective still falls by more than its tolerance. Below that the solve is parked at its
/// resolution and the slope is rounding (gam#2977).
fn descending_ray_reading(
    from: &[Array1<f64>],
    states: &[ParameterBlockState],
    gradient: &Array1<f64>,
    ranges: &[(usize, usize)],
    s_lambdas: &[Array2<f64>],
    specs: &[ParameterBlockSpec],
    joint_bundle: Option<&gam_problem::JointPenaltyBundle>,
    realized_decrease: f64,
    objective_tol: f64,
) -> DescendingRayReading {
    let start: Array1<f64> = from.iter().flatten().copied().collect();
    let end: Array1<f64> = states.iter().flat_map(|state| state.beta.iter().copied()).collect();
    let delta = &end - &start;
    // The slope of `½βᵀSβ` along the step, zero where the products only round to it.
    let slope_of = |penalty: &Array2<f64>, first: usize, last: usize| {
        let (beta, step) = (start.slice(s![first..last]), delta.slice(s![first..last]));
        let slope = penalty.dot(&beta).dot(&step);
        let size = penalty.mapv(f64::abs).dot(&beta.mapv(f64::abs)).dot(&step.mapv(f64::abs));
        let rounding = gam_linalg::roundoff::accumulation_growth(2 * step.len().max(1)) * size;
        if slope.abs() > rounding { slope } else { 0.0 }
    };
    // The carrying block, the first strength, the number of strengths, and the slope.
    let mut penalties = Vec::<(usize, usize, usize, f64)>::new();
    let mut rho_first = 0;
    for (block, ((spec, s_lambda), &(first, last))) in
        specs.iter().zip(s_lambdas).zip(ranges).enumerate()
    {
        let rho_count = spec.penalties.len();
        penalties.push((block, rho_first, rho_count, slope_of(s_lambda, first, last)));
        rho_first += rho_count;
    }
    // The strengths of penalties across blocks follow those of the blocks.
    if let Some(bundle) = joint_bundle {
        for (spec, &lambda) in bundle.specs().iter().zip(bundle.lambdas()) {
            let rise = spec.matrix.dot(&start) * &delta;
            let share = |block: usize| rise.slice(s![ranges[block].0..ranges[block].1]).sum();
            let block = (0..ranges.len()).max_by(|&a, &b| share(a).total_cmp(&share(b)));
            let slope = lambda * slope_of(&spec.matrix, 0, start.len());
            penalties.push((block.unwrap_or(0), rho_first, 1, slope));
            rho_first += 1;
        }
        // A held direction has no strength to raise.
        if let Some(held) = bundle.held() {
            let off_place = held.direction.dot(&start) - held.place;
            penalties.push((0, rho_first, 0, held.strength * off_place * held.direction.dot(&delta)));
        }
    }
    let likelihood_slope = -gradient.dot(&delta);
    let penalty_slope = penalties.iter().map(|penalty| penalty.3).sum::<f64>();
    let objective_slope = likelihood_slope + penalty_slope;
    if !(objective_slope < 0.0) {
        return DescendingRayReading::NoRay;
    }
    let closing = penalties
        .into_iter()
        .filter(|&(_, _, rho_count, slope)| rho_count > 0 && slope > 0.0)
        .max_by(|left, right| left.3.total_cmp(&right.3));
    match closing {
        Some((block, rho_first, rho_count, slope)) => {
            let (first, last) = ranges[block];
            DescendingRayReading::Closable(gam_problem::RayRestoration {
                block,
                rho_indices: (rho_first..rho_first + rho_count).collect(),
                log_strength_ratio: (-objective_slope / slope).ln_1p(),
                likelihood_slope,
                penalty_slope: slope,
                block_step_inf: inf_norm(&delta.slice(s![first..last]).to_owned()),
                direction: delta.iter().copied().collect(),
            })
        }
        None if realized_decrease > objective_tol => DescendingRayReading::Unpenalized {
            likelihood_slope,
            penalty_slope,
            step_inf: inf_norm(&delta),
        },
        None => DescendingRayReading::NoRay,
    }
}

#[cfg(test)]
mod descending_ray_reading_4592_tests {
    use super::*;
    use ndarray::array;

    /// The #3467 fixture's three blocks: a penalized time block, a penalized
    /// marginal block, and the unpenalized constant slope.
    fn fixture_specs() -> (Vec<ParameterBlockSpec>, Vec<(usize, usize)>, Vec<Array2<f64>>) {
        let block = |name: &str, width: usize, penalized: bool| ParameterBlockSpec {
            penalties: if penalized {
                vec![PenaltyMatrix::Dense(Array2::eye(width))]
            } else {
                Vec::new()
            },
            nullspace_dims: if penalized { vec![0] } else { Vec::new() },
            initial_log_lambdas: if penalized { array![0.0] } else { Array1::zeros(0) },
            ..gam_problem::test_support::spec_from_dense(name, Array2::zeros((1, width)))
        };
        let specs = vec![block("time", 2, true), block("marginal", 1, true), block("slope", 1, false)];
        let ranges = vec![(0, 2), (2, 3), (3, 4)];
        let s_lambdas = vec![Array2::eye(2), Array2::eye(1), Array2::zeros((1, 1))];
        (specs, ranges, s_lambdas)
    }

    fn read(time_step: f64, slope_step: f64, realized_decrease: f64) -> DescendingRayReading {
        let (specs, ranges, s_lambdas) = fixture_specs();
        let old_beta = vec![array![1.0, 0.0], array![0.0], array![0.0]];
        let states = vec![
            ParameterBlockState { beta: array![1.0 + time_step, 0.0], eta: Array1::zeros(1) },
            ParameterBlockState { beta: array![0.0], eta: Array1::zeros(1) },
            ParameterBlockState { beta: array![slope_step], eta: Array1::zeros(1) },
        ];
        // ∇ℓ at β_old: the time coordinate's likelihood rises toward smaller
        // coefficients, the slope's toward larger ones.
        let grad_joint = array![-0.5, 0.0, 0.0, 0.2];
        descending_ray_reading(
            &old_beta, &states, &grad_joint, &ranges, &s_lambdas, &specs, None, realized_decrease, 1e-9,
        )
    }

    /// A coupled step: the unpenalized slope carries the descent
    /// (`∇(−ℓ)·δ = −0.02` there) while the time block climbs its likelihood
    /// (`+5e-4`) and its penalty (`P_0 = 1e-3`). The block-local reading saw no
    /// descending block; the whole step is closed by the time block at
    /// `r_0 = −(L + P_1)/P_0 = 0.0195/0.001`.
    #[test]
    fn a_coupled_ray_is_closed_by_the_block_whose_penalty_rises_4592() {
        let DescendingRayReading::Closable(ray) = read(1.0e-3, 0.1, 1.0e-2) else {
            panic!("the time block's penalty closes the coupled ray");
        };
        assert_eq!((ray.block, ray.rho_indices), (0, vec![0]));
        assert!((ray.likelihood_slope - (-0.0195)).abs() <= 1e-15);
        assert!((ray.penalty_slope - 1.0e-3).abs() <= 1e-15);
        assert!((ray.log_strength_ratio - 19.5_f64.ln()).abs() <= 1e-12);
    }

    /// The #4592 outer-evaluation stall: the step descends through the slope
    /// while the time block moves toward its penalty's null space
    /// (`P_0 = −1e-3`). No penalty rises along the step, so no strength
    /// closes it.
    #[test]
    fn a_ray_no_penalty_rises_along_is_unpenalized_4592() {
        let DescendingRayReading::Unpenalized { likelihood_slope, penalty_slope, step_inf } =
            read(-1.0e-3, 0.1, 1.0e-2)
        else {
            panic!("no block's penalty rises along this step");
        };
        assert!((likelihood_slope - (-0.0205)).abs() <= 1e-15);
        assert!((penalty_slope - (-1.0e-3)).abs() <= 1e-15);
        assert_eq!(step_inf, 0.1);
    }

    /// A solve parked at its resolution reads no ray from a rounding-scale
    /// descent, however unpenalized its direction (gam#2977).
    #[test]
    fn an_unresolved_decrease_reads_no_ray_4592() {
        assert!(matches!(read(-1.0e-3, 0.1, 1.0e-10), DescendingRayReading::NoRay));
    }

    /// A step that climbs the penalized objective descends no ray.
    #[test]
    fn an_ascending_step_reads_no_ray_4592() {
        assert!(matches!(read(0.0, -0.1, 1.0e-2), DescendingRayReading::NoRay));
    }

    /// The step of two unpenalized coefficients from `beta` under penalties that span
    /// both, where the likelihood falls by 10 per unit of the first one's step.
    fn read_across(penalties: Vec<Array2<f64>>, beta: [f64; 2], step: [f64; 2]) -> DescendingRayReading {
        let block = fixture_specs().0.remove(2);
        let strengths = vec![0.0; penalties.len()];
        let penalties = penalties
            .into_iter()
            .map(|matrix| gam_problem::JointPenaltySpec {
                label: None,
                matrix,
                initial_log_lambda: 0.0,
                nullspace_dim: 1,
                group: None,
            })
            .collect();
        let bundle = gam_problem::JointPenaltyBundle::new(Arc::new(penalties), strengths, 2)
            .expect("rank-one penalties");
        let states = [0, 1].map(|b| ParameterBlockState {
            beta: array![beta[b] + step[b]],
            eta: Array1::zeros(1),
        });
        descending_ray_reading(
            &beta.map(|value| array![value]),
            &states,
            &array![10.0 * step[0].signum(), 0.0],
            &[(0, 1), (1, 2)],
            &[Array2::zeros((1, 1)), Array2::zeros((1, 1))],
            &[block.clone(), block],
            Some(&bundle),
            1.0e-2,
            1.0e-9,
        )
    }

    /// A multinomial's class blocks carry no penalty of their own: every strength belongs
    /// to a penalty across them. Here `β = (1, 0)` and `δ = (0.1, 0.05)`, so the penalties
    /// `(β₀ − β₁)²` and `(β₀ + β₁)²` rise by 0.05 and 0.15 and `D = −0.8`.
    #[test]
    fn a_penalty_across_blocks_closes_the_ray_by_its_own_strength() {
        let across = || vec![array![[1.0, -1.0], [-1.0, 1.0]], array![[1.0, 1.0], [1.0, 1.0]]];
        let DescendingRayReading::Closable(ray) = read_across(across(), [1.0, 0.0], [0.1, 0.05])
        else {
            panic!("both penalties rise along this step");
        };
        assert_eq!((ray.block, ray.rho_indices), (0, vec![1]));
        assert!((ray.penalty_slope - 0.15).abs() <= 1e-14);
        assert!((ray.log_strength_ratio - (1.0_f64 + 0.8 / 0.15).ln()).abs() <= 1e-12);

        let DescendingRayReading::Unpenalized { penalty_slope, .. } =
            read_across(across(), [1.0, 0.0], [-0.1, -0.05])
        else {
            panic!("both penalties fall along this step");
        };
        assert!((penalty_slope + 0.2).abs() <= 1e-14);
    }

    /// `0.1 + 0.2` is not `0.3`, so the difference penalty rises by 5e-18 along a step
    /// that it does not resist.
    #[test]
    fn a_slope_within_its_rounding_closes_no_ray() {
        let difference = vec![array![[1.0, -1.0], [-1.0, 1.0]]];
        assert!(difference[0].dot(&array![0.1 + 0.2, 0.3])[0] > 0.0, "the rounding is there");
        let DescendingRayReading::Unpenalized { penalty_slope, .. } =
            read_across(difference, [0.1 + 0.2, 0.3], [0.1, 0.0])
        else {
            panic!("nothing resists this step");
        };
        assert_eq!(penalty_slope, 0.0);
    }

    /// From 1e6 times its target a residual that loses 1 % per cycle needs about 1,375
    /// cycles, and one that halves needs 20 (gam#979). One that settles just below its
    /// target slows down all the way and still arrives.
    #[test]
    fn only_a_rate_that_misses_the_budget_is_too_slow_979() {
        let too_slow = |oldest: f64, now: f64, remaining: usize| {
            slow_contraction(&[oldest, 0.0, 0.0], &[now, 0.0, 0.0], &[1.0, 0.0, 0.0], remaining)
                .is_some()
        };
        let window = RATE_WINDOW as i32;
        assert!(too_slow(1e6, 1e6 * 0.99_f64.powi(window), 1000));
        assert!(!too_slow(1e6, 1e6 * 0.5_f64.powi(window), 1000));
        assert!(too_slow(150.0, 150.0, 1000));
        assert!(!too_slow(10.0, 1.0, 0), "a target that is met is not missed");
        let settling = |cycle: i32| 0.98 + 0.52 * 0.98_f64.powi(cycle);
        let above = (window..).take_while(|&cycle| settling(cycle) > 1.0).collect::<Vec<_>>();
        assert!(above.len() > 100, "the residual must stay above its target for long");
        for cycle in above {
            let remaining = 400 - cycle as usize;
            assert!(!too_slow(settling(cycle - window), settling(cycle), remaining), "{cycle}");
        }
    }

    /// Two readings of one convex solve, sixteen cycles apart. The trust radius cut half of the
    /// steps between them, and the residual hardly moved. By the residual the solve would need
    /// 1,188 more cycles, by the decrement 60.
    #[test]
    fn a_falling_decrement_is_progress_while_the_residual_stands_still_4592() {
        let now = [1.703e3, 1.142, 5.552];
        let targets = [1.704e-3, 1.947e-6, 6.447e-5];
        assert!(slow_contraction(&[2.051e3, 40.68, 17.35], &now, &targets, 1150).is_none());
        assert!(slow_contraction(&[2.051e3, now[1], now[2]], &now, &targets, 1150).is_some());
    }

    /// The residual stands still while the decrement falls into its target from further away.
    #[test]
    fn a_refusal_reports_the_rate_of_the_measure_it_rests_on() {
        let refused = slow_contraction(&[1e3, 1e12, 0.0], &[1e3, 1.0, 0.0], &[1.0; 3], 1000);
        assert_eq!(refused, Some((1.0, 1e3)));
    }

    /// Newton in one coefficient from `start`, on the value, gradient and curvature that `at` gives.
    /// `Ok` is the cycle that reaches the mode, `Err` the one at which the solve is refused.
    fn newton(start: f64, at: impl Fn(f64) -> [f64; 3]) -> Result<usize, usize> {
        let budget = 64;
        let mut beta = start;
        let mut readings = Vec::new();
        for cycle in 0..budget {
            let [value, gradient, curvature] = at(beta);
            let reading = [gradient.abs(), gradient * gradient / curvature, 0.0];
            let targets =
                [1.0e-6 * (1.0 + gradient.abs()), f64::EPSILON * (1.0 + value.abs()), 0.0];
            if certificate_distance(&reading, &targets) <= 1.0 {
                return Ok(cycle);
            }
            readings.push(reading);
            let remaining = budget - cycle;
            let flat = slow_contraction(&reading, &reading, &targets, remaining);
            assert!(flat.is_some(), "flat");
            if let Some(start) = cycle.checked_sub(RATE_WINDOW)
                && slow_contraction(&readings[start], &reading, &targets, remaining).is_some()
            {
                return Err(cycle);
            }
            beta -= gradient / curvature;
        }
        panic!("Newton neither converged nor was refused");
    }

    /// The log scale `h` of `n` residuals, `n·h + ½S·exp(−2h)`, from far below the scale: the
    /// gradient falls by `e²` per cycle for longer than a window before the root is near. That is
    /// progress, a flat gradient is not.
    #[test]
    fn a_falling_gradient_is_progress_while_its_target_falls_with_it() {
        let (n, square_sum) = (200.0_f64, 200.0e10);
        let log_scale = |h: f64| {
            let tail = square_sum * (-2.0 * h).exp();
            [n * h + 0.5 * tail, n - tail, 2.0 * tail]
        };
        assert!(newton(0.0, log_scale).is_ok_and(|cycle| cycle > RATE_WINDOW));
    }

    /// On `−n·log β + ½sβ²` Newton doubles a small `β` each cycle. The gradient halves, and the
    /// decrement stays at `n` until the mode `√(n/s)` is near. Without the penalty there is no
    /// mode, and the decrement alone is left once the gradient is within its target.
    #[test]
    fn a_falling_gradient_is_progress_while_the_decrement_stands_still() {
        let logarithm = |n: f64, s: f64| {
            move |beta: f64| {
                [
                    0.5 * s * beta * beta - n * beta.ln(),
                    s * beta - n / beta,
                    s + n / (beta * beta),
                ]
            }
        };
        for (n, start) in [(1.0, 1.0e-6), (1.0, 1.0e-8), (200.0, 1.0e-6)] {
            let end = newton(start, logarithm(n, 1.0));
            assert!(end.is_ok_and(|cycle| cycle > RATE_WINDOW), "n={n} from {start:e}: {end:?}");
        }
        assert_eq!(newton(1.0, logarithm(1.0, 0.0)), Err(20));
    }
}

/// Accepted steps over which the contraction toward a certified mode is measured.
const RATE_WINDOW: usize = 16;

/// The trust radius before any step has been judged, in the metric of the curvature's diagonal.
const START_RADIUS: f64 = 1.0;

/// Where one cycle's steps come from.
enum StepModel {
    /// The exact spectrum on the pinned face, re-solved at every radius.
    Dense(Box<FaceModel>),
    /// A conjugate-gradient Newton step and the Cauchy point of the same model.
    Iterative {
        newton: Array1<f64>,
        cauchy: Array1<f64>,
    },
}

/// The last accepted step, for reading the ray a stalled solve descends.
struct AcceptedStep {
    from: Vec<Array1<f64>>,
    gradient: Array1<f64>,
    decrease: f64,
}

/// Why a trial step was refused; the index into the terminal rejection counts.
#[derive(Clone, Copy)]
enum Refusal {
    Model = 0,
    Likelihood = 1,
    Objective = 2,
    Feasibility = 3,
}

/// The largest magnitude in `values`, NaN when one is NaN.
fn inf_norm(values: &Array1<f64>) -> f64 {
    values
        .iter()
        .map(|value| value.abs())
        .max_by(f64::total_cmp)
        .unwrap_or(0.0)
}

/// How far `value` is above the `bound` it has to reach, at least one.
fn excess(value: f64, bound: f64) -> f64 {
    if value <= bound {
        1.0
    } else if value.is_nan() {
        f64::INFINITY
    } else {
        value / bound
    }
}

/// How far the residual and the larger decrement of `[residual, decrement, weakly identified
/// decrement]` are above the targets that certify a mode, each at least one. A decrement is
/// quadratic in the residual.
fn excesses(reading: &[f64; 3], targets: &[f64; 3]) -> [f64; 2] {
    let decrement = excess(reading[1], targets[1]).max(excess(reading[2], targets[2]));
    [excess(reading[0], targets[0]), decrement.sqrt()]
}

/// The larger of the two [`excesses`].
fn certificate_distance(reading: &[f64; 3], targets: &[f64; 3]) -> f64 {
    let [residual, decrement] = excesses(reading, targets);
    residual.max(decrement)
}

/// The rate per cycle of a solve that read `oldest` one window ago and how far it still is from
/// `targets`, when it cannot meet them in the cycles left at that rate. The targets scale with the
/// gradient and the objective, so both ends are measured against the current ones: against its own,
/// an iterate whose gradient falls by a constant factor per cycle would show no progress.
///
/// Far from a mode one of the residual and the decrement can stand still while the other falls:
/// the residual where the trust radius cuts the steps (#4592), the decrement where Newton doubles
/// the argument of a logarithm. So every one that is not yet within its target has to be late,
/// and the one furthest from its target is reported.
fn slow_contraction(
    oldest: &[f64; 3],
    reading: &[f64; 3],
    targets: &[f64; 3],
    remaining_cycles: usize,
) -> Option<(f64, f64)> {
    let late = |&(then, now): &(f64, f64)| {
        let cycles_needed = RATE_WINDOW as f64 * now.ln() / (then / now).ln();
        now.is_finite()
            && (!then.is_finite() || now >= then || cycles_needed > remaining_cycles as f64)
    };
    let mut measures = excesses(oldest, targets).into_iter().zip(excesses(reading, targets));
    let furthest = measures.clone().max_by(|a, b| a.1.total_cmp(&b.1))?;
    let missed = furthest.1 > 1.0 && measures.all(|measure| measure.1 <= 1.0 || late(&measure));
    missed.then(|| ((furthest.1 / furthest.0).powf(1.0 / RATE_WINDOW as f64), furthest.1))
}

/// The Newton step by preconditioned conjugate gradients, when that is the only
/// affordable route or a measured spectrum prices it below a dense solve.
fn conjugate_gradient_step(
    source: &JointHessianSource,
    ranges: &[(usize, usize)],
    s_lambdas: &[Array2<f64>],
    joint_bundle: Option<&gam_problem::JointPenaltyBundle>,
    preconditioner: &Array1<f64>,
    rhs: &Array1<f64>,
    relative_tolerance: f64,
    attempt: gam_linalg::pcg::PcgAttempt,
    condition: &mut Option<JointPcgConditionRecord>,
) -> Result<Option<Array1<f64>>, CustomFamilyError> {
    let max_iterations = match attempt {
        gam_linalg::pcg::PcgAttempt::Only => JOINT_PCG_MAX_ITER_MULTIPLIER * rhs.len().max(1),
        gam_linalg::pcg::PcgAttempt::Budgeted { products } => {
            let Some(iterations) = condition.as_ref().and_then(|record| {
                record.cg_iterations(preconditioner, relative_tolerance, products)
            }) else {
                return Ok(None);
            };
            iterations
        }
    };
    let scratch = RefCell::new(Array1::<f64>::zeros(rhs.len()));
    let failure = RefCell::new(None::<CustomFamilyError>);
    let solved = gam_linalg::utils::solve_spd_pcg_bounded_into(
        |v, out| {
            if let Err(error) = apply_joint_penalized_hessian_into(
                source,
                ranges,
                s_lambdas,
                v,
                out,
                &mut scratch.borrow_mut(),
                joint_bundle,
            ) {
                failure.borrow_mut().get_or_insert(error);
                out.fill(0.0);
            }
        },
        rhs,
        preconditioner,
        relative_tolerance,
        max_iterations,
    );
    if let Some(error) = failure.into_inner() {
        return Err(error);
    }
    let Some((mut solution, info, stop)) = solved else {
        return Err(CustomFamilyError::trial_point(
            "joint Newton: the conjugate-gradient solve of the penalized system returned no \
             finite step"
                .to_string(),
        ));
    };
    if stop != gam_linalg::pcg::PcgStop::Converged {
        if matches!(attempt, gam_linalg::pcg::PcgAttempt::Only) {
            return Err(CustomFamilyError::trial_point(format!(
                "joint Newton: the conjugate-gradient solve of the penalized system stopped with \
                 {stop:?} after {} iterations (relative residual {:.3e}, target \
                 {relative_tolerance:.3e}), and the dense Hessian exceeds the materialization cap",
                info.iterations, info.relative_residual_norm,
            )));
        }
        // The spectrum that priced this route no longer describes the system.
        *condition = None;
        if solution.iter().all(|value| *value == 0.0) {
            solution = rhs / preconditioner;
        }
    }
    Ok(Some(solution))
}

/// The Jeffreys information at `states`, `None` where the conditioning gate holds the term at
/// zero. Where the information is the observed Hessian it is read off `source`, which often
/// shows without a dense matrix that the gate is shut.
fn acting_information<F: CustomFamily + ?Sized>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    basis: &Array2<f64>,
    source: &JointHessianSource,
    shares_hessian: bool,
) -> Result<Option<JeffreysInformation>, CustomFamilyError> {
    let total_p = basis.nrows();
    let information = if !shares_hessian {
        JeffreysInformation::at(family, states, specs, basis)?
    } else if jeffreys_term_skippable_for_source(source, total_p).unwrap_or(false) {
        None
    } else {
        let matrix = materialize_joint_hessian_source(
            source,
            total_p,
            "joint Newton Jeffreys information",
        )?;
        Some(JeffreysInformation::of(matrix, family, states, specs, basis)?)
    };
    Ok(information.filter(JeffreysInformation::is_active))
}

/// The likelihood curvature at `states`. The exact-Newton working sets of a separable
/// likelihood already hold it, so such a family is not evaluated again. The caller
/// decides what a non-finite entry means: a refusal at the start, a stop later.
fn joint_hessian_source_at<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    states: &[ParameterBlockState],
    ranges: &[(usize, usize)],
    workspace: Option<&Arc<dyn ExactNewtonJointHessianWorkspace>>,
    eval: Option<&FamilyEvaluation>,
) -> Result<JointHessianSource, CustomFamilyError> {
    let total_p = ranges.last().map_or(0, |range| range.1);
    if let Some(workspace) = workspace {
        return exact_newton_joint_hessian_source_from_workspace(
            workspace,
            total_p,
            "joint Newton Hessian source",
        )?
        .ok_or_else(|| {
            CustomFamilyError::from(
                "joint Newton exact Hessian workspace supplied no inner-solve curvature source"
                    .to_string(),
            )
        });
    }
    let separable = specs.len() == 1 || family.likelihood_blocks_uncoupled();
    let blocks = eval.filter(|_| separable).and_then(|eval| {
        eval.blockworking_sets
            .iter()
            .map(|block| match block {
                BlockWorkingSet::ExactNewton { hessian, .. } => Some(hessian),
                BlockWorkingSet::Diagonal { .. } | BlockWorkingSet::NaturalDiagonal { .. } => None,
            })
            .collect::<Option<Vec<_>>>()
    });
    let context = "joint Newton Hessian source";
    let Some(blocks) = blocks else {
        return exact_newton_joint_hessian_symmetrized(family, states, specs, total_p, context)
            .map(JointHessianSource::Dense);
    };
    let mut hessian = Array2::<f64>::zeros((total_p, total_p));
    for (block, &(start, end)) in blocks.into_iter().zip(ranges) {
        let block = block.to_dense();
        if block.dim() != (end - start, end - start) {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "{context}: got {:?} for a block of {} coefficients",
                    block.dim(),
                    end - start
                ),
            });
        }
        hessian
            .slice_mut(s![start..end, start..end])
            .assign(&block);
    }
    symmetrize_dense_in_place(&mut hessian);
    Ok(JointHessianSource::Dense(hessian))
}

/// Name a solve that cannot reach a mode with the cycles it has left, from the ray
/// its last step descends and the null modes of its curvature. The rate names it only
/// where neither is found: far from a mode it says nothing about a ray.
fn stalled_reason(
    ray: DescendingRayReading,
    rate_per_cycle: f64,
    distance: f64,
    nullity: usize,
    cycles: usize,
    residual: f64,
    residual_tol: f64,
) -> gam_problem::JointNewtonTerminalReason {
    use gam_problem::JointNewtonTerminalReason as Reason;
    match ray {
        DescendingRayReading::Closable(ray) => Reason::StalledOnDescendingRay {
            residual,
            residual_tol,
            cycles,
            ray,
        },
        DescendingRayReading::Unpenalized {
            likelihood_slope,
            penalty_slope,
            step_inf,
        } => Reason::StalledOnUnpenalizedRay {
            residual,
            residual_tol,
            cycles,
            likelihood_slope,
            penalty_slope,
            step_inf,
        },
        DescendingRayReading::NoRay if nullity > 0 => Reason::NullPenalizedHessian {
            residual,
            residual_tol,
            nullity,
        },
        DescendingRayReading::NoRay if rate_per_cycle < 1.0 => Reason::SlowGeometricRate {
            rate_per_cycle,
            window_cycles: RATE_WINDOW,
            projected_cycles_to_tolerance: (distance.ln() / -rate_per_cycle.ln()).ceil() as usize,
            residual,
            residual_tol,
        },
        DescendingRayReading::NoRay => Reason::ResidualNotContracting {
            rate_per_cycle,
            window_cycles: RATE_WINDOW,
            residual,
            residual_tol,
        },
    }
}

/// Minimize `F(β) = −ℓ(β) + ½βᵀSβ − Φ(β)` over `Aβ ≥ b` by Newton's method in a
/// trust region.
///
/// Each cycle builds one model at the iterate: the exact Hessian of `F`, its
/// gradient, and the spectrum on the face the iterate is pressed against. The
/// iterate is a certified mode when its residual is within target, both Newton
/// decrements are within their own rounding resolution, and the face has no
/// resolvable negative curvature. Otherwise the radius shrinks until a step of
/// that same model is accepted.
///
/// The solve gives up when the cycles left cannot reach a mode at the rate its
/// distance to the certificate contracts, or when no step is accepted down to the
/// smallest radius. That distance contracts only on the way into one basin. Over a
/// window with an indefinite model in it, the solve may have left one basin for
/// another, so there a falling `F` is the progress (gam#4592).
pub(super) fn fit_exact_joint<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    mut states: Vec<ParameterBlockState>,
    penalty_roots: BlockPenaltyRoots,
) -> Result<BlockwiseInnerResult, CustomFamilyError> {
    use gam_problem::JointNewtonTerminalReason as Reason;
    let inner_tol = options.inner_tol;
    let inner_max_cycles = options.inner_max_cycles.max(1);
    let joint_bundle = options.joint_penalties.as_deref();
    let s_lambdas = penalty_roots.s_lambdas();
    let ranges = block_param_ranges(specs);
    let total_p = ranges.last().map_or(0, |range| range.1);
    let total_n = joint_observation_count(&states);
    let use_workspace = family.inner_coefficient_hessian_hvp_available(specs);
    // An operator-served solve tries preconditioned CG within the dense route's cost
    // before it materializes the Hessian (gam#2900).
    let pcg_attempt =
        JointHessianWork::row_pullback(total_n as u64, total_p as u64).pcg_attempt(total_p);
    let (mut log_likelihood, mut gradient, mut eval, mut workspace) =
        load_joint_gradient_evaluation(family, specs, options, &states, use_workspace, None)?;
    let mut hessian_source: Option<JointHessianSource> = None;
    let jeffreys_basis = if family.joint_jeffreys_term_required() {
        build_joint_jeffreys_subspace(family, total_p)?
    } else {
        None
    };
    let penalty_entries = penalty_roots.accumulation_depth();
    let mut penalty = penalty_roots.value(&states);
    // Where the Jeffreys information is the observed Hessian, one matrix serves both.
    let shares_hessian = options.outer_score_subsample.is_none()
        && family.joint_jeffreys_information_matches_observed_hessian();
    // The information at the iterate where the gate lets the term act. `None` is not known yet.
    let mut acting: Option<Option<JeffreysInformation>> = None;
    let mut phi = JointJeffreysValue::default();
    let mut trust_radius = START_RADIUS;
    // The objective where an escape was last sought from the start radius.
    let mut sought_escape_at: Option<f64> = None;
    let mut resolution = ObjectiveResolutionWitness::default();
    let mut pcg_condition: Option<JointPcgConditionRecord> = None;
    let mut previous_residual: Option<f64> = None;
    let mut best_residual = f64::INFINITY;
    let mut best_residual_cycle = 0usize;
    let mut step_inf = f64::INFINITY;
    let mut last_step: Option<AcceptedStep> = None;
    // The readings, the objective and whether the model was convex, of each cycle.
    let mut window =
        std::collections::VecDeque::<([f64; 3], f64, bool)>::with_capacity(RATE_WINDOW + 1);
    let mut window_reads_decrements = false;
    let mut terminal: Option<gam_problem::InnerConvergenceTerminalState> = None;
    let mut reason = Reason::CycleBudget;
    let mut saddle = false;
    let mut kkt_gradient = gradient.clone();
    // The residual target the certified mode met, and its curvature.
    let mut certified: Option<(f64, CertifiedCurvature)> = None;
    let mut certified_jeffreys: Option<JeffreysTerm> = None;
    let mut cycles = 0usize;

    for cycle in 0..=inner_max_cycles {
        cycles = cycle;
        // ---- the model at this iterate
        let block_constraints = collect_block_linear_constraints(family, &states, specs)?;
        let constraints = assemble_joint_linear_constraints(&block_constraints, &ranges, total_p)?;
        let beta = flatten_state_betas(&states, specs);
        let source = match hessian_source.take() {
            Some(source) => source,
            None => joint_hessian_source_at(
                family,
                specs,
                &states,
                &ranges,
                workspace.as_ref(),
                eval.as_ref(),
            )?,
        };
        if let Err(error) = joint_hessian_source_finite_check(&source) {
            if cycle == 0 {
                return Err(error);
            }
            reason = Reason::NonFiniteCurvature { cycle };
            break;
        }
        let diagonal = match &source {
            JointHessianSource::Dense(hessian) => hessian.diag().to_owned(),
            JointHessianSource::Operator(operator) => operator.diagonal.clone(),
        };
        let metric =
            joint_penalty_preconditioner_diag(&diagonal, &ranges, s_lambdas, joint_bundle);
        let information = match (jeffreys_basis.as_ref(), acting.take()) {
            (Some(_), Some(information)) => information,
            (Some(basis), None) => {
                acting_information(family, &states, specs, basis, &source, shares_hessian)?
            }
            (None, _) => None,
        };
        let jeffreys_acts = information.is_some();
        phi = information.as_ref().map(JeffreysInformation::value).unwrap_or_default();
        let jeffreys = match (jeffreys_basis.as_ref(), information) {
            (Some(basis), Some(information)) => information.into_term(
                family,
                &states,
                specs,
                basis,
                workspace.as_ref().filter(|_| options.outer_score_subsample.is_none()),
            )?,
            _ => None,
        };
        kkt_gradient = match jeffreys.as_ref() {
            Some(jeffreys) => &gradient + &jeffreys.term.gradient,
            None => gradient.clone(),
        };
        let objective = -log_likelihood + penalty.value - phi.phi;
        let penalty_score =
            joint_penalty_gradient(&ranges, s_lambdas, &beta, joint_bundle);
        let rhs = &kkt_gradient - &penalty_score;
        let residual = inf_norm(&projected_stationarity(-&rhs, &states, &block_constraints));
        let gradient_inf = inf_norm(&gradient);
        let stationarity_scale = gradient_inf.max(inf_norm(&penalty_score));
        let assembled_band = Array1::from_elem(
            total_p,
            gam_linalg::roundoff::accumulation_growth(total_n.max(1)) * gradient_inf,
        );
        let rounding_band = if gradient_inf.is_finite() {
            inf_norm(&stationarity_bands(
                assembled_band.clone(),
                s_lambdas,
                &states,
                joint_bundle,
                None,
            )?)
        } else {
            0.0
        };
        let residual_tol = (inner_tol * (1.0 + stationarity_scale)).max(rounding_band);
        if residual < best_residual {
            best_residual = residual;
            best_residual_cycle = cycle;
        }
        terminal = Some(gam_problem::InnerConvergenceTerminalState::JointNewton {
            cycle,
            stationarity_residual: residual,
            residual_tol,
            stationarity_scale,
            step_inf,
            step_tol: inner_tol * (1.0 + inf_norm(&beta)),
            resolvable_negative_curvature: false,
            best_stationarity_residual: best_residual,
            cycles_since_best_residual: cycle - best_residual_cycle,
            termination_reason: Reason::CycleBudget,
        });
        if !(residual.is_finite() && objective.is_finite()) {
            reason = Reason::NonFiniteInnerState {
                residual,
                objective,
                log_likelihood,
            };
            break;
        }
        // A certificate needs the spectrum, so conjugate gradients serve only an
        // iterate that is not yet stationary.
        let iterative = if constraints.is_none()
            && jeffreys.is_none()
            && residual > residual_tol
            && matches!(source, JointHessianSource::Operator(_))
        {
            conjugate_gradient_step(
                &source,
                &ranges,
                s_lambdas,
                joint_bundle,
                &metric,
                &rhs,
                joint_pcg_eisenstat_walker_forcing(
                    previous_residual,
                    residual,
                    joint_pcg_forcing_floor(rounding_band, rhs.dot(&rhs).sqrt(), total_p),
                ),
                pcg_attempt,
                &mut pcg_condition,
            )?
        } else {
            None
        };
        previous_residual = Some(residual);
        let curvature_along = |delta: &Array1<f64>| -> Result<Array1<f64>, CustomFamilyError> {
            let mut out = Array1::<f64>::zeros(total_p);
            let mut scratch = Array1::<f64>::zeros(total_p);
            apply_joint_penalized_hessian_into(
                &source,
                &ranges,
                s_lambdas,
                delta,
                &mut out,
                &mut scratch,
                joint_bundle,
            )?;
            Ok(out)
        };
        let (model, measured) = match iterative {
            Some(newton) => {
                let descent = &rhs / &metric;
                let cauchy = joint_cauchy_step(&rhs, &descent, &curvature_along(&descent)?);
                (StepModel::Iterative { newton, cauchy }, None)
            }
            None => {
                let likelihood = materialize_joint_hessian_source(
                    &source,
                    total_p,
                    "joint Newton inner dense Hessian materialization",
                )?;
                let mut hessian = likelihood.clone();
                add_joint_penalty_to_matrix(&mut hessian, &ranges, s_lambdas, joint_bundle);
                if let Some(jeffreys) = jeffreys.as_ref() {
                    hessian += &jeffreys.term.curvature;
                    hessian += &jeffreys.completion;
                }
                let row_bands =
                    row_sum_bands(workspace.as_ref(), total_p)?.unwrap_or(assembled_band);
                let gradient_bands = stationarity_bands(
                    row_bands + predictor_rounding_bands(&likelihood, &beta),
                    s_lambdas,
                    &states,
                    joint_bundle,
                    jeffreys.as_ref().map(|jeffreys| &jeffreys.term.score_rounding_band),
                )?;
                let model = FaceModel::new(
                    hessian,
                    rhs.clone(),
                    &gradient_bands,
                    &metric,
                    &beta,
                    constraints.as_ref(),
                )?;
                pcg_condition = if jeffreys.is_none() {
                    JointPcgConditionRecord::from_spectrum(&model.spectrum)
                } else {
                    None
                };
                (StepModel::Dense(Box::new(model)), Some((likelihood, gradient_bands)))
            }
        };

        // ---- the certificate
        let mut reading = [residual, 0.0, 0.0];
        let mut targets = [residual_tol, 0.0, 0.0];
        let mut nullity = 0;
        saddle = false;
        if let (StepModel::Dense(model), Some((likelihood, gradient_bands))) = (&model, measured) {
            let spectrum = &model.spectrum;
            // No trust region can referee a decrement below what one evaluation of the
            // objective resolves (#2695).
            let floor = joint_objective_roundoff_slack(objective, objective, resolution.measured());
            let mut bands = spectrum.decrement_rounding_bands();
            bands.identified = bands.identified.max(floor);
            bands.weakly_identified = bands.weakly_identified.max(floor);
            let decrement = spectrum.newton_decrement();
            let weak_decrement = spectrum.weakly_identified_decrement();
            nullity = spectrum
                .gamma
                .iter()
                .filter(|curvature| curvature.abs() <= spectrum.null_cutoff)
                .count();
            reading = [residual, decrement, weak_decrement];
            targets = [residual_tol, bands.identified, bands.weakly_identified];
            // With both decrements at their resolution, a true gradient within the bands of the
            // computed one may meet the target where the computed one does not (#2976). The band
            // enters per coordinate: a norm would let one settle on another's rounding.
            if residual > residual_tol
                && decrement <= bands.identified
                && weak_decrement <= bands.weakly_identified
            {
                let shrunk = ndarray::Zip::from(&rhs)
                    .and(&gradient_bands)
                    .map_collect(|&value, &band| (value.abs() - band).max(0.0).copysign(-value));
                let shrunk = projected_stationarity(shrunk, &states, &block_constraints);
                reading[0] = residual.min(inf_norm(&shrunk));
            }
            let distance = certificate_distance(&reading, &targets);
            let escapes_within = |radius: f64| {
                spectrum.negative_curvature_escape_is_resolvable(
                    radius,
                    (inner_tol * (1.0 + objective.abs())).max(resolution.measured()),
                )
            };
            saddle = escapes_within(trust_radius);
            // Refusals at earlier iterates can leave a radius that hides an escape. It is sought
            // from the start radius once for every objective value the solve can tell apart.
            if distance <= 1.0
                && !saddle
                && escapes_within(START_RADIUS)
                && sought_escape_at.is_none_or(|value| value - objective > resolution.measured())
            {
                sought_escape_at = Some(objective);
                trust_radius = START_RADIUS;
                saddle = true;
            }
            log::debug!(
                "[joint-newton] cycle={cycle} F={objective:.9e} residual={residual:.3e}/\
                 {residual_tol:.3e} decrement={decrement:.3e}/{:.3e} weak={weak_decrement:.3e}/\
                 {:.3e} distance={distance:.3e} saddle={saddle} radius={trust_radius:.3e} \
                 step={step_inf:.3e}",
                bands.identified,
                bands.weakly_identified,
            );
            if distance <= 1.0 && !saddle {
                let complete =
                    jeffreys.as_ref().map(|value| &value.term.curvature + &value.completion);
                certified =
                    Some((residual_tol, CertifiedCurvature { likelihood, jeffreys: complete }));
                certified_jeffreys = jeffreys;
                break;
            }
        }
        if cycle == inner_max_cycles {
            break;
        }

        let convex = match &model {
            StepModel::Dense(model) => !model.spectrum.has_resolvable_negative_curvature(),
            StepModel::Iterative { .. } => true,
        };

        // ---- the rate
        // An iterative step reads no decrements, so its readings are not comparable.
        let reads_decrements = matches!(model, StepModel::Dense(_));
        if reads_decrements != window_reads_decrements {
            window.clear();
            window_reads_decrements = reads_decrements;
        }
        if window.len() > RATE_WINDOW {
            window.pop_front();
        }
        window.push_back((reading, objective, convex));
        if window.len() > RATE_WINDOW
            && let Some((oldest, oldest_objective, _)) = window.front()
            && let Some(step) = last_step.as_ref()
        {
            let remaining_cycles = inner_max_cycles - cycle;
            let falling = oldest_objective - objective > resolution.measured();
            let one_basin = window.iter().all(|&(_, _, convex)| convex);
            if (one_basin || !falling)
                && let Some((rate, distance)) =
                    slow_contraction(oldest, &reading, &targets, remaining_cycles)
            {
                let ray = descending_ray_reading(
                    &step.from,
                    &states,
                    &step.gradient,
                    &ranges,
                    s_lambdas,
                    specs,
                    joint_bundle,
                    step.decrease,
                    inner_tol * (1.0 + objective.abs()),
                );
                reason = stalled_reason(ray, rate, distance, nullity, cycle, residual, residual_tol);
                break;
            }
        }

        // ---- the step
        let step_within = |radius: f64| match &model {
            StepModel::Dense(model) => model.step(&beta, constraints.as_ref(), radius),
            StepModel::Iterative { newton, cauchy } => {
                Ok(joint_dogleg_step(newton, cauchy, &metric, radius))
            }
        };
        // The first radius admits the whole step, unless a null mode sets its length.
        if cycle == 0 && nullity == 0 {
            let whole = joint_trust_region_metric_step_norm(&step_within(f64::INFINITY)?, &metric);
            if whole.is_finite() {
                trust_radius = trust_radius.max(whole);
            }
        }
        let radius_before = trust_radius;
        let resolution_before = resolution.measured();
        resolution.start_ladder();
        let mut refusals = [0usize; 4];
        let mut attempt = 0usize;
        let accepted = 'attempts: loop {
            let mut delta = step_within(trust_radius)?;
            let mut step_norm = joint_trust_region_metric_step_norm(&delta, &metric);
            let refusal = 'trial: {
                // A family barrier it does not state as linear rows. A step of the
                // face model already satisfies the rows.
                match compute_joint_feasibility_alpha(family, &states, &ranges, &delta) {
                    Ok((fraction, block)) if fraction <= 0.0 => {
                        let stated_as_rows = block
                            .and_then(|index| block_constraints.get(index))
                            .is_some_and(Option::is_some);
                        if !stated_as_rows {
                            break 'trial Refusal::Feasibility;
                        }
                    }
                    Ok((fraction, _)) if fraction < 1.0 => delta *= fraction,
                    Ok(_) => {}
                    Err(_) => break 'trial Refusal::Feasibility,
                }
                step_norm = joint_trust_region_metric_step_norm(&delta, &metric);
                let curvature = match &model {
                    StepModel::Dense(model) => model.curvature_along(&delta),
                    StepModel::Iterative { .. } => curvature_along(&delta)?,
                };
                let predicted = joint_quadratic_predicted_reduction(&rhs, &curvature, &delta);
                if !(predicted.is_finite() && predicted > 0.0) {
                    break 'trial Refusal::Model;
                }
                let mut trial = states.clone();
                for (b, &(start, end)) in ranges.iter().enumerate() {
                    let raw = &states[b].beta + &delta.slice(s![start..end]);
                    let updated =
                        family.post_update_block_beta(&trial, b, &specs[b], raw.clone())?;
                    reject_constrained_post_update_repair(
                        b,
                        &specs[b],
                        &raw,
                        &updated,
                        block_constraints[b].as_ref(),
                    )?;
                    trial[b].beta.assign(&updated);
                }
                refresh_all_block_etas(family, specs, &mut trial)?;
                let trial_penalty = penalty_roots.value(&trial);
                let mut trial_information = None;
                if jeffreys_acts && let Some(basis) = jeffreys_basis.as_ref() {
                    match JeffreysInformation::at(family, &trial, specs, basis) {
                        Ok(information) => trial_information = information,
                        Err(_) => break 'trial Refusal::Likelihood,
                    }
                }
                let value_of = |information: &Option<JeffreysInformation>| {
                    information.as_ref().map(JeffreysInformation::value).unwrap_or_default()
                };
                let mut trial_phi = value_of(&trial_information);
                let accumulation_to = |other: f64, trial_phi: JointJeffreysValue| {
                    ObjectiveAccumulation::between_endpoints(
                        total_n,
                        penalty_entries,
                        [objective, other],
                        [penalty.magnitude, trial_penalty.magnitude],
                        [phi.roundoff, trial_phi.roundoff],
                    )
                };
                let early_exit_slack =
                    joint_objective_roundoff_slack(objective, objective, resolution.measured())
                        .max(accumulation_to(objective, trial_phi).roundoff_ceiling());
                let fused = if attempt == 0 && use_workspace {
                    joint_line_search_log_likelihood_with_workspace(family, options, specs, &trial)
                } else {
                    Ok(None)
                };
                let evaluated = match fused {
                    Ok(Some((value, workspace))) => Ok((value, Some(workspace))),
                    Ok(None) => joint_line_search_log_likelihood(
                        family,
                        &coefficient_line_search_options(
                            options,
                            objective + early_exit_slack - trial_penalty.value + trial_phi.phi,
                        ),
                        &trial,
                    ),
                    Err(error) => Err(error),
                };
                let (trial_log_likelihood, trial_workspace) = match evaluated {
                    Ok(evaluated) => evaluated,
                    Err(error) => {
                        log::debug!("[joint-newton] cycle={cycle} trial refused: {error}");
                        break 'trial Refusal::Likelihood;
                    }
                };
                // Where the gate holds the term at zero at the iterate, it can still act at the
                // trial. The Hessian there decides, and an accepted step needs it next anyway.
                let mut trial_source = None;
                let mut trial_evaluation = None;
                let mut trial_workspace = trial_workspace;
                if !jeffreys_acts && let Some(basis) = jeffreys_basis.as_ref() {
                    if -trial_log_likelihood + trial_penalty.value > objective + early_exit_slack {
                        break 'trial Refusal::Objective;
                    }
                    let curvature = load_joint_gradient_evaluation(
                        family,
                        specs,
                        options,
                        &trial,
                        use_workspace,
                        trial_workspace.take(),
                    )
                    .and_then(|evaluation| {
                        let source = joint_hessian_source_at(
                            family,
                            specs,
                            &trial,
                            &ranges,
                            evaluation.3.as_ref(),
                            evaluation.2.as_ref(),
                        )?;
                        Ok((evaluation, source))
                    });
                    let (evaluation, source) = match curvature {
                        Ok(curvature) => curvature,
                        // The step is not taken yet: a point without a curvature is refused as
                        // one without a likelihood is.
                        Err(error)
                            if error.is_trial_point_infeasible()
                                || matches!(error, CustomFamilyError::NumericalFailure { .. }) =>
                        {
                            log::debug!("[joint-newton] cycle={cycle} trial refused: {error}");
                            break 'trial Refusal::Likelihood;
                        }
                        Err(error) => return Err(error),
                    };
                    match acting_information(family, &trial, specs, basis, &source, shares_hessian) {
                        Ok(information) => trial_information = information,
                        Err(_) => break 'trial Refusal::Likelihood,
                    }
                    trial_phi = value_of(&trial_information);
                    trial_source = Some(source);
                    trial_evaluation = Some(evaluation);
                }
                let trial_objective =
                    -trial_log_likelihood + trial_penalty.value - trial_phi.phi;
                let actual = objective - trial_objective;
                let accumulation = accumulation_to(trial_objective, trial_phi);
                resolution.observe(step_norm, actual, predicted, accumulation);
                let ceiling = accumulation.roundoff_ceiling();
                let band = joint_objective_evaluation_band(resolution.measured(), ceiling);
                let update = update_joint_trust_region_radius(
                    trust_radius,
                    step_norm,
                    actual,
                    predicted,
                    band,
                );
                let slack = joint_objective_roundoff_slack(
                    objective,
                    trial_objective,
                    resolution.measured(),
                )
                .max(2.0 * band);
                if !(update.accepted && trial_objective <= objective + slack) {
                    break 'trial Refusal::Objective;
                }
                trust_radius = update.new_radius;
                step_inf = inf_norm(&delta);
                break 'attempts Some((
                    trial,
                    trial_workspace,
                    trial_evaluation,
                    trial_source,
                    trial_penalty,
                    trial_information,
                    actual,
                ));
            };
            refusals[refusal as usize] += 1;
            attempt += 1;
            if trust_radius <= JOINT_TRUST_RADIUS_FLOOR {
                break None;
            }
            trust_radius = shrunk_trust_radius(trust_radius, step_norm);
        };
        // The ladder measured how finely F can be read, so shrinks that rested on a
        // finer reading did not happen.
        let resolution_rose = resolution.measured() > resolution_before;
        if resolution_rose {
            trust_radius = radius_before;
        }
        let Some((
            trial,
            trial_workspace,
            trial_evaluation,
            trial_source,
            trial_penalty,
            trial_information,
            decrease,
        )) = accepted
        else {
            // No radius down to the floor gave the escape sought here, so the next cycle judges
            // this iterate without it.
            if resolution_rose || sought_escape_at == Some(objective) {
                hessian_source = Some(source);
                continue;
            }
            reason = Reason::FullyRejectedAtTrustRegionFloor {
                joint_trust_radius: trust_radius,
                rejection_counts: refusals,
            };
            break;
        };
        let from = states.iter().map(|state| state.beta.clone()).collect();
        states = trial;
        penalty = trial_penalty;
        hessian_source = match (trial_source, trial_information.as_ref()) {
            (Some(source), _) => Some(source),
            (None, Some(information)) if shares_hessian => {
                Some(JointHessianSource::Dense(information.matrix.clone()))
            }
            _ => None,
        };
        acting = Some(trial_information.filter(JeffreysInformation::is_active));
        let (value, loaded_gradient, loaded_eval, loaded_workspace) = match trial_evaluation {
            Some(evaluation) => evaluation,
            None => load_joint_gradient_evaluation(
                family,
                specs,
                options,
                &states,
                use_workspace,
                trial_workspace,
            )?,
        };
        log_likelihood = value;
        eval = loaded_eval;
        workspace = loaded_workspace;
        last_step = Some(AcceptedStep {
            from,
            gradient: std::mem::replace(&mut gradient, loaded_gradient),
            decrease,
        });
    }

    // ---- the result at the last iterate
    let block_constraints = collect_block_linear_constraints(family, &states, specs)?;
    let beta = flatten_state_betas(&states, specs);
    let active_constraints =
        match assemble_joint_linear_constraints(&block_constraints, &ranges, total_p)? {
            Some(constraints) => tight_face(&constraints, &beta)?.map(Arc::new),
            None => None,
        };
    let stationarity =
        joint_penalty_gradient(&ranges, s_lambdas, &beta, joint_bundle) - &kkt_gradient;
    let converged = certified.is_some();
    if let Some(gam_problem::InnerConvergenceTerminalState::JointNewton {
        resolvable_negative_curvature,
        termination_reason,
        ..
    }) = terminal.as_mut()
    {
        *resolvable_negative_curvature = saddle;
        *termination_reason = reason;
    }
    log::debug!(
        "[joint-newton] terminal converged={converged} cycles={cycles}/{inner_max_cycles} \
         best_residual={best_residual:.3e} refused_resolution={:?} state={terminal:?}",
        resolution.refused(),
    );
    let mut kkt_residual = None;
    let mut terminal_carrying_block = None;
    let mut curvature = None;
    let working = match eval.map(|eval| eval.blockworking_sets).as_deref() {
        Some([BlockWorkingSet::Diagonal { working_response, working_weights }]) => {
            Some(WorkingGeometry {
                weights: working_weights.clone(),
                response: working_response.clone(),
            })
        }
        _ => None,
    };
    let gradient = stationarity.clone();
    if let Some((residual_tol, certified)) = certified {
        curvature = Some(certified);
        let active_rows = active_constraints.as_ref().map_or(0, |face| face.a.nrows());
        kkt_residual = Some(
            exact_newton_joint_kkt_residual_for_ift(stationarity, &states, &block_constraints)?
                .with_metadata(residual_tol, total_p.saturating_sub(active_rows)),
        );
    } else {
        let projected = projected_stationarity(stationarity, &states, &block_constraints);
        terminal_carrying_block = ranges
            .iter()
            .map(|&(start, end)| inf_norm(&projected.slice(s![start..end]).to_owned()))
            .zip(specs)
            .max_by(|(left, _), (right, _)| left.total_cmp(right))
            .map(|(_, spec)| spec.name.clone());
    }
    Ok(BlockwiseInnerResult {
        cone_normalizer: None,
        solved_inner_tol: inner_tol,
        block_states: states,
        working,
        gradient,
        curvature,
        jeffreys: certified_jeffreys,
        log_likelihood,
        penalty_value: penalty.value,
        objective: PenalizedObjective::new(
            log_likelihood,
            total_n,
            &penalty,
            phi,
        ),
        cycles,
        converged,
        terminal_convergence_state: terminal,
        penalties: penalty_roots,
        joint_workspace: workspace,
        terminal_carrying_block,
        kkt_residual,
        active_constraints,
    })
}
