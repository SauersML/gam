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
    beta: &Array1<f64>,
    joint_bundle: Option<&gam_problem::JointPenaltyBundle>,
    jeffreys_score_band: Option<&Array1<f64>>,
) -> Result<Array1<f64>, CustomFamilyError> {
    let growth = gam_linalg::roundoff::accumulation_growth;
    let size = beta.mapv(f64::abs);
    let mut start = 0;
    for s_lambda in s_lambdas {
        let end = start + s_lambda.nrows();
        let magnitude = s_lambda.mapv(f64::abs).dot(&size.slice(s![start..end]));
        data.slice_mut(s![start..end]).scaled_add(growth(end - start + 1), &magnitude);
        start = end;
    }
    if let Some(bundle) = joint_bundle {
        let depth = beta.len() + bundle.specs().len() + 2;
        for (spec, lambda) in bundle.specs().iter().zip(bundle.lambdas()) {
            data.scaled_add(growth(depth) * lambda, &spec.matrix.mapv(f64::abs).dot(&size));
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
    use gam_problem::{JointPenaltyBundle, JointPenaltySpec};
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
            let bands = stationarity_bands(Array1::zeros(2), &[s_lambda], beta, bundle, None)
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

/// Read the direction the last accepted step was descending, `delta` from `start`.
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
    start: &Array1<f64>,
    delta: &Array1<f64>,
    gradient: &Array1<f64>,
    ranges: &[(usize, usize)],
    s_lambdas: &[Array2<f64>],
    specs: &[ParameterBlockSpec],
    joint_bundle: Option<&gam_problem::JointPenaltyBundle>,
    realized_decrease: f64,
    objective_tol: f64,
) -> DescendingRayReading {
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
            let rise = spec.matrix.dot(start) * delta;
            let share = |block: usize| rise.slice(s![ranges[block].0..ranges[block].1]).sum();
            let block = (0..ranges.len()).max_by(|&a, &b| share(a).total_cmp(&share(b)));
            let slope = lambda * slope_of(&spec.matrix, 0, start.len());
            penalties.push((block.unwrap_or(0), rho_first, 1, slope));
            rho_first += 1;
        }
        // A held direction has no strength to raise.
        if let Some(held) = bundle.held() {
            let off_place = held.direction.dot(start) - held.place;
            penalties.push((0, rho_first, 0, held.strength * off_place * held.direction.dot(delta)));
        }
    }
    let likelihood_slope = -gradient.dot(delta);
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
            step_inf: inf_norm(delta),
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
        let start = array![1.0, 0.0, 0.0, 0.0];
        let delta = array![time_step, 0.0, 0.0, slope_step];
        // ∇ℓ at the start: the time coordinate's likelihood rises toward smaller
        // coefficients, the slope's toward larger ones.
        let grad_joint = array![-0.5, 0.0, 0.0, 0.2];
        descending_ray_reading(
            &start, &delta, &grad_joint, &ranges, &s_lambdas, &specs, None, realized_decrease, 1e-9,
        )
    }

    /// A coupled step: the unpenalized slope carries the descent
    /// (`∇(−ℓ)·δ = −0.02` there) while the time block climbs its likelihood
    /// (`+5e-4`) and its penalty (`P_0 = 1e-3`). The whole step is closed by the
    /// time block at `r_0 = −(L + P_1)/P_0 = 0.0195/0.001`.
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

    /// Neither a descent at the scale of rounding (gam#2977) nor a step that climbs
    /// the penalized objective reads a ray.
    #[test]
    fn an_unresolved_or_ascending_step_reads_no_ray_2977_4592() {
        assert!(matches!(read(-1.0e-3, 0.1, 1.0e-10), DescendingRayReading::NoRay));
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
        descending_ray_reading(
            &Array1::from(beta.to_vec()),
            &Array1::from(step.to_vec()),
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

    /// The residual stands still. While the decrement falls into its target that is one Newton
    /// step from the mode, and once the decrement has been there for a window it is a stall.
    #[test]
    fn a_decrement_that_arrives_is_progress_and_one_that_has_arrived_is_none() {
        let refused = |oldest: f64| {
            slow_contraction(&[1e3, oldest, 0.0], &[1e3, 1.0, 0.0], &[1.0; 3], 1000)
        };
        assert_eq!(refused(1e12), None);
        assert_eq!(refused(1.0), Some((1.0, 1e3)));
    }

    /// The first solve of a separated survival table: the trust radius cut its steps and doubled
    /// after each, the objective fell from 718.6 to 550.2 in a window, and neither the residual
    /// nor the larger decrement did. The same readings are a stall after whole Newton steps, or
    /// where the objective falls by a thousandth of that.
    #[test]
    fn a_falling_objective_is_progress_while_the_radius_cuts_the_steps_4592() {
        let targets = [2.7e-2, 2.9e-3, 2.2e-3];
        let refused = |end: f64, cut: bool| {
            let mut window = Window::default();
            (0..=RATE_WINDOW).find_map(|cycle| {
                let share = cycle as f64 / RATE_WINDOW as f64;
                let between = |from: f64, to: f64| from + share * (to - from);
                let now = Reading {
                    measures: [between(6.0e3, 2.7e4), between(514.0, 704.0), between(447.0, 73.0)],
                    objective: between(718.6, end),
                    convex: true,
                    cut,
                    radius: 1.0,
                };
                window.stalls(now, &targets, 1200 - 8 - cycle, 1e-10)
            })
        };
        assert!(refused(550.2, true).is_none());
        assert!(refused(550.2, false).is_some());
        assert!(refused(718.43, true).is_some());
    }

    /// A start whose objective of 6e15 is all penalty: every step was cut, and the radius doubled
    /// from 1 to 65536 in a window. The fall of the window reaches the mode only if it is
    /// extended with the radius, and a radius that stands still does not reach it.
    #[test]
    fn a_growing_radius_is_progress() {
        let refused = |grows: bool| {
            let mut window = Window::default();
            (0..=RATE_WINDOW).find_map(|cycle| {
                let doubled = 2.0_f64.powi(cycle as i32);
                let objective = 6.026e15 - 9.05e7 * (doubled - 1.0);
                let now = Reading {
                    measures: [1.059e16, objective, 1.08e4],
                    objective,
                    convex: true,
                    cut: true,
                    radius: if grows { doubled } else { 1.0 },
                };
                window.stalls(now, &[1.06e5, 2.24e3, 1.71e2], 1200 - cycle, 1.7e2)
            })
        };
        assert!(refused(true).is_none());
        assert!(refused(false).is_some());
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
    /// mode, and the decrement alone is left a window after the gradient came within its target.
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
        assert_eq!(newton(1.0, logarithm(1.0, 0.0)), Err(20 + RATE_WINDOW));
    }
}

/// Accepted steps over which the contraction toward a certified mode is measured.
const RATE_WINDOW: usize = 16;

/// The trust radius before any step has been judged, in the metric of the curvature's diagonal.
const START_RADIUS: f64 = 1.0;

/// The last accepted step, for reading the ray a stalled solve descends.
struct AcceptedStep {
    from: Array1<f64>,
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
/// the argument of a logarithm. So every one has to be late, and the one furthest from its target
/// is reported. One that came within its target in this window moved, and a solve one Newton step
/// from its mode can have a residual that has not (gam#4592).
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
    let stands = |measure: &(f64, f64)| {
        if measure.1 <= 1.0 { measure.0 <= 1.0 } else { late(measure) }
    };
    let missed = furthest.1 > 1.0 && measures.all(|measure| stands(&measure));
    missed.then(|| ((furthest.1 / furthest.0).powf(1.0 / RATE_WINDOW as f64), furthest.1))
}

/// What one cycle read at its iterate.
#[derive(Clone, Copy)]
struct Reading {
    /// The residual and the two decrements.
    measures: [f64; 3],
    objective: f64,
    convex: bool,
    /// Whether the trust radius cut the step that led here.
    cut: bool,
    /// The trust radius for the next step.
    radius: f64,
}

/// The readings of the last cycles.
#[derive(Default)]
struct Window(std::collections::VecDeque<Reading>);

impl Window {
    /// Add a cycle. Where the cycles left cannot reach a mode at the rate of the window, that rate
    /// per cycle and how far the solve still is from its targets ([`slow_contraction`]).
    ///
    /// The distance to the certificate contracts only where whole Newton steps lead into one
    /// basin. Elsewhere the falling `F` is the progress (gam#4592). Over a window with an
    /// indefinite model in it any fall counts, because the solve may have left one basin for
    /// another. Where the trust radius cut a step, the fall has to reach the decrease that the
    /// decrements still predict in the cycles left. A step that is cut falls in proportion to the
    /// radius, so the next window falls by as many times more as the radius grew over this one.
    fn stalls(
        &mut self,
        now: Reading,
        targets: &[f64; 3],
        remaining_cycles: usize,
        resolution: f64,
    ) -> Option<(f64, f64)> {
        if self.0.len() > RATE_WINDOW {
            self.0.pop_front();
        }
        self.0.push_back(now);
        let oldest = self.0.front().filter(|_| self.0.len() > RATE_WINDOW)?;
        let fall = oldest.objective - now.objective;
        let indefinite = self.0.iter().any(|reading| !reading.convex);
        let cut = self.0.iter().skip(1).any(|reading| reading.cut);
        let predicted = now.measures[1] + now.measures[2];
        let growth = (now.radius / oldest.radius).max(1.0);
        let arrives = fall * growth * remaining_cycles as f64 >= predicted * RATE_WINDOW as f64;
        if fall > resolution && (indefinite || cut && arrives) {
            return None;
        }
        slow_contraction(&oldest.measures, &now.measures, targets, remaining_cycles)
    }
}

/// The trust radius, and whether it cut the last accepted step.
struct Search {
    radius: f64,
    cut: bool,
}

impl Search {
    /// Whether a step of metric length `length` lowers `F` as `predicted`, to what the two
    /// values resolve.
    fn accepts_values(
        &mut self,
        from: &PenalizedObjective,
        to: &PenalizedObjective,
        predicted: f64,
        length: f64,
    ) -> bool {
        let actual = from.value - to.value;
        // The sum of the terms at both ends bounds the rounding of the difference, so half of it
        // is one value's share. Where the bound is not finite it bounds nothing.
        let rounding = from.accumulation_with(to).roundoff_ceiling();
        let rounding = if rounding.is_finite() { rounding } else { 0.0 };
        let slack = joint_objective_roundoff_slack(from.value, to.value).max(rounding);
        to.value <= from.value + slack && self.accepts(actual, predicted, length, 0.5 * rounding)
    }

    /// Whether a step of metric length `length` that lowers `F` by `actual`, known to `band`,
    /// lowers it as `predicted`. A step that does sets the next radius.
    fn accepts(&mut self, actual: f64, predicted: f64, length: f64, band: f64) -> bool {
        let update =
            update_joint_trust_region_radius(self.radius, length, actual, predicted, band);
        if update.accepted {
            self.cut = reaches_trust_boundary(length, self.radius);
            self.radius = update.new_radius;
        }
        update.accepted
    }
}

/// One coefficient vector and what is known of `F` there.
struct Iterate {
    states: Vec<ParameterBlockState>,
    log_likelihood: f64,
    /// `∇ℓ`.
    gradient: Array1<f64>,
    eval: Option<FamilyEvaluation>,
    workspace: Option<Arc<dyn ExactNewtonJointHessianWorkspace>>,
    /// The likelihood curvature, where judging the iterate already took it.
    hessian: Option<Array2<f64>>,
    penalty: PenaltyValue,
    /// The Jeffreys information, where the data leave some direction to the prior.
    information: Option<JeffreysInformation>,
    /// Its term, where judging the iterate already took it.
    jeffreys: Option<JeffreysTerm>,
    objective: PenalizedObjective,
}

/// What one solve minimizes.
struct Problem<'a, F> {
    family: &'a F,
    specs: &'a [ParameterBlockSpec],
    options: &'a BlockwiseFitOptions,
    roots: BlockPenaltyRoots,
    ranges: Vec<(usize, usize)>,
    total_p: usize,
    total_n: usize,
    jeffreys_basis: Option<Array2<f64>>,
    /// Whether the Jeffreys information is the observed Hessian, so that one matrix serves both.
    shares_hessian: bool,
}

impl<F: CustomFamily + Clone + Send + Sync + 'static> Problem<'_, F> {
    fn objective(
        &self,
        log_likelihood: f64,
        penalty: &PenaltyValue,
        information: Option<&JeffreysInformation>,
    ) -> PenalizedObjective {
        let phi = information.map(JeffreysInformation::value).unwrap_or_default();
        PenalizedObjective::new(log_likelihood, self.total_n, penalty, phi)
    }

    /// What the family computes once at `states` for all that is read there, if it does.
    fn workspace(
        &self,
        states: &[ParameterBlockState],
    ) -> Result<Option<Arc<dyn ExactNewtonJointHessianWorkspace>>, CustomFamilyError> {
        Ok(self.family.exact_newton_joint_hessian_workspace(states, self.specs)?)
    }

    /// The log-likelihood of a trial, with the workspace it was read off, where the step is
    /// expected to be taken and will read its gradient there too. Any other trial is refused as
    /// soon as its log-likelihood is certain to stay below `−highest`.
    fn trial_log_likelihood(
        &self,
        states: &[ParameterBlockState],
        highest: f64,
        expected: bool,
    ) -> Result<(f64, Option<Arc<dyn ExactNewtonJointHessianWorkspace>>), CustomFamilyError> {
        let workspace = if expected { self.workspace(states)? } else { None };
        if let Some(workspace) = workspace.as_ref()
            && let Some(log_likelihood) = workspace.joint_log_likelihood_evaluation()?
        {
            return Ok((log_likelihood, Some(Arc::clone(workspace))));
        }
        let options =
            BlockwiseFitOptions { early_exit_threshold: Some(highest), ..self.options.clone() };
        self.family
            .log_likelihood_only_with_options(states, &options)
            .map(|log_likelihood| (log_likelihood, workspace))
            .map_err(CustomFamilyError::trial_point)
    }

    /// The iterate at `states`, with the `workspace` and Jeffreys `information` already built there.
    fn iterate(
        &self,
        states: Vec<ParameterBlockState>,
        workspace: Option<Arc<dyn ExactNewtonJointHessianWorkspace>>,
        information: Option<JeffreysInformation>,
    ) -> Result<Iterate, CustomFamilyError> {
        let workspace = match workspace {
            Some(workspace) => Some(workspace),
            None => self.workspace(&states)?,
        };
        let JointScore { log_likelihood, gradient, eval } =
            JointScore::at(self.family, self.specs, &states, workspace.as_ref())?;
        let penalty = self.roots.value(&states);
        let shared = information.as_ref().filter(|_| self.shares_hessian);
        let hessian = shared.map(|information| information.matrix.clone());
        let information = information.filter(JeffreysInformation::is_active);
        let objective = self.objective(log_likelihood, &penalty, information.as_ref());
        Ok(Iterate {
            states,
            log_likelihood,
            gradient,
            eval,
            workspace,
            hessian,
            penalty,
            information,
            jeffreys: None,
            objective,
        })
    }

    /// `at` with its Hessian, which decides whether the Jeffreys term acts.
    fn with_curvature(
        &self,
        mut at: Iterate,
        hessian: Array2<f64>,
    ) -> Result<Iterate, CustomFamilyError> {
        if let Some(basis) = self.jeffreys_basis.as_ref() {
            let (family, states, specs) = (self.family, &at.states, self.specs);
            let information = if self.shares_hessian {
                Some(JeffreysInformation::of(hessian.clone(), family, states, specs, basis)?)
            } else {
                JeffreysInformation::at(family, states, specs, basis)?
            };
            at.information = information.filter(JeffreysInformation::is_active);
            at.objective =
                self.objective(at.log_likelihood, &at.penalty, at.information.as_ref());
        }
        at.hessian = Some(hessian);
        Ok(at)
    }

    /// The likelihood curvature at `at`, from its workspace where that holds it. The exact-Newton
    /// working sets of a separable likelihood hold it too, so such a family is not evaluated again.
    fn hessian(&self, at: &Iterate) -> Result<Array2<f64>, CustomFamilyError> {
        let context = "joint Newton Hessian source";
        if let Some(workspace) = at.workspace.as_ref()
            && let Some(hessian) =
                exact_newton_joint_hessian_from_workspace(workspace, self.total_p, context)?
        {
            return Ok(hessian);
        }
        let separable = self.specs.len() == 1 || self.family.likelihood_blocks_uncoupled();
        let blocks = at.eval.as_ref().filter(|_| separable).and_then(|eval| {
            eval.blockworking_sets
                .iter()
                .map(|block| match block {
                    BlockWorkingSet::ExactNewton { hessian, .. } => Some(hessian),
                    BlockWorkingSet::Diagonal { .. } | BlockWorkingSet::NaturalDiagonal { .. } => {
                        None
                    }
                })
                .collect::<Option<Vec<_>>>()
        });
        let Some(blocks) = blocks else {
            return exact_newton_joint_hessian_symmetrized(
                self.family,
                &at.states,
                self.specs,
                self.total_p,
                context,
            );
        };
        let mut hessian = Array2::<f64>::zeros((self.total_p, self.total_p));
        for (block, &(start, end)) in blocks.into_iter().zip(&self.ranges) {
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
        symmetrize_in_place(&mut hessian);
        Ok(hessian)
    }

    fn jeffreys_term(&self, at: &Iterate) -> Result<Option<JeffreysTerm>, CustomFamilyError> {
        let Some(information) = at.information.as_ref() else {
            return Ok(None);
        };
        information.term(self.family, &at.states, self.specs, at.workspace.as_ref())
    }

    /// `−∇F` at a trial, which keeps the Jeffreys term for the next cycle.
    fn downhill(&self, trial: &mut Iterate) -> Result<Array1<f64>, CustomFamilyError> {
        let beta = flatten_state_betas(&trial.states, self.specs);
        let joint = self.options.joint_penalties.as_deref();
        let penalty =
            joint_penalty_gradient(&self.ranges, self.roots.s_lambdas(), &beta, joint);
        let mut downhill = &trial.gradient - &penalty;
        trial.jeffreys = self.jeffreys_term(trial)?;
        if let Some(jeffreys) = trial.jeffreys.as_ref() {
            downhill += &jeffreys.term.gradient;
        }
        Ok(downhill)
    }

    /// Try the step `delta` from `at`, which a family barrier may shorten in place. The `first`
    /// trial of a cycle is usually accepted, so its likelihood is read off a workspace that its
    /// gradient then reads too.
    ///
    /// The fall of `F` is the difference of its two values, unless the model predicts less than
    /// half of their digits show. Terms that cancel within a row round by more than any bound on
    /// the sum of the rows says, and near the mode that rounding would refuse every step. A fall
    /// that small is read off the slopes at both ends (Hager and Zhang 2005), and the values only
    /// have to agree in those digits.
    fn try_step(
        &self,
        at: &Iterate,
        model: &FaceModel,
        block_constraints: &[Option<ConstraintSet>],
        delta: &mut Array1<f64>,
        search: &mut Search,
        first: bool,
    ) -> Result<Result<Iterate, Refusal>, CustomFamilyError> {
        // A family barrier it does not state as linear rows. A step of the
        // face model already satisfies the rows.
        match compute_joint_feasibility_alpha(self.family, &at.states, &self.ranges, delta) {
            Ok((fraction, block)) if fraction <= 0.0 => {
                let stated_as_rows = block
                    .and_then(|index| block_constraints.get(index))
                    .is_some_and(Option::is_some);
                if !stated_as_rows {
                    return Ok(Err(Refusal::Feasibility));
                }
            }
            Ok((fraction, _)) if fraction < 1.0 => *delta *= fraction,
            Ok(_) => {}
            Err(_) => return Ok(Err(Refusal::Feasibility)),
        }
        let length = model.length(delta);
        // No step is feasible too, so the model rises along its own step only by what the rounding
        // of a bound costs its multiplier. One Newton step from a mode that is more than the step
        // gains, and less than `F` resolves.
        let predicted = model.reduction(delta);
        let start = at.objective.value;
        let readable = joint_objective_roundoff_slack(start, start);
        if !(predicted.is_finite() && predicted > -readable) {
            return Ok(Err(Refusal::Model));
        }
        let half_digits = f64::EPSILON.sqrt() * (1.0 + start.abs());
        let by_slopes = predicted <= half_digits;
        let mut states = at.states.clone();
        for (b, &(start, end)) in self.ranges.iter().enumerate() {
            let raw = &at.states[b].beta + &delta.slice(s![start..end]);
            let updated =
                self.family.post_update_block_beta(&states, b, &self.specs[b], raw.clone())?;
            reject_constrained_post_update_repair(
                b,
                &self.specs[b],
                &raw,
                &updated,
                block_constraints[b].as_ref(),
            )?;
            states[b].beta.assign(&updated);
        }
        refresh_all_block_etas(self.family, self.specs, &mut states)?;
        let penalty = self.roots.value(&states);
        let mut information = None;
        if at.information.is_some()
            && let Some(basis) = self.jeffreys_basis.as_ref()
        {
            match JeffreysInformation::at(self.family, &states, self.specs, basis) {
                Ok(found) => information = found,
                Err(_) => return Ok(Err(Refusal::Likelihood)),
            }
        }

        // The likelihood, which may stop early once `F` is resolvably above the iterate's.
        let without_likelihood = self.objective(0.0, &penalty, information.as_ref());
        let level = PenalizedObjective { value: at.objective.value, ..without_likelihood };
        let highest = level.value
            + readable
                .max(at.objective.accumulation_with(&level).roundoff_ceiling())
                .max(if by_slopes { half_digits } else { 0.0 });
        let evaluated =
            self.trial_log_likelihood(&states, highest - without_likelihood.value, first);
        let refuse = |error: CustomFamilyError| {
            log::debug!("[joint-newton] trial refused: {error}");
            Ok(Err(Refusal::Likelihood))
        };
        let (log_likelihood, workspace) = match evaluated {
            Ok(evaluated) => evaluated,
            Err(error) => return refuse(error),
        };
        let knows_term = self.jeffreys_basis.is_none() || at.information.is_some();
        if knows_term && !by_slopes {
            let objective = self.objective(log_likelihood, &penalty, information.as_ref());
            return if search.accepts_values(&at.objective, &objective, predicted, length) {
                self.iterate(states, workspace, information).map(Ok)
            } else {
                Ok(Err(Refusal::Objective))
            };
        }
        if without_likelihood.value - log_likelihood > highest {
            return Ok(Err(Refusal::Objective));
        }
        type Verdict = Result<Result<Iterate, Refusal>, CustomFamilyError>;
        let mut judge = |mut trial: Iterate| -> Verdict {
            let accepted = if by_slopes {
                let actual = model.fall_by_slopes(delta, &self.downhill(&mut trial)?);
                search.accepts(actual, predicted, length, readable)
            } else {
                search.accepts_values(&at.objective, &trial.objective, predicted, length)
            };
            Ok(if accepted { Ok(trial) } else { Err(Refusal::Objective) })
        };
        if knows_term {
            return judge(self.iterate(states, workspace, information)?);
        }

        // Where the term is zero at the iterate, it can still act at the trial. The Hessian there
        // decides, and an accepted step needs it next anyway.
        let loaded = self.iterate(states, workspace, None).and_then(|trial| {
            let hessian = self.hessian(&trial)?;
            Ok((trial, hessian))
        });
        let (trial, hessian) = match loaded {
            Ok(loaded) => loaded,
            // The step is not taken yet: a point without a curvature is refused as
            // one without a likelihood is.
            Err(error)
                if error.is_trial_point_infeasible()
                    || matches!(error, CustomFamilyError::NumericalFailure { .. }) =>
            {
                return refuse(error);
            }
            Err(error) => return Err(error),
        };
        match self.with_curvature(trial, hessian) {
            Ok(trial) => judge(trial),
            Err(error) => refuse(error),
        }
    }

    /// What the solve returns at its last iterate, where `∇F` is `gradient`. A certified mode
    /// comes with the residual target it met.
    fn result(
        self,
        at: Iterate,
        gradient: Array1<f64>,
        certified: Option<(f64, CertifiedCurvature, Option<JeffreysTerm>)>,
        terminal_convergence_state: Option<gam_problem::InnerConvergenceTerminalState>,
        cycles: usize,
    ) -> Result<BlockwiseInnerResult, CustomFamilyError> {
        let block_constraints =
            collect_block_linear_constraints(self.family, &at.states, self.specs)?;
        let constraints =
            assemble_joint_linear_constraints(&block_constraints, &self.ranges, self.total_p)?;
        let active_constraints = match constraints {
            Some(constraints) => {
                tight_face(&constraints, &flatten_state_betas(&at.states, self.specs))?.map(Arc::new)
            }
            None => None,
        };
        let converged = certified.is_some();
        let (mut kkt_residual, mut terminal_carrying_block) = (None, None);
        let (mut curvature, mut jeffreys) = (None, None);
        if let Some((residual_tol, certified, term)) = certified {
            curvature = Some(certified);
            jeffreys = term;
            let active_rows = active_constraints.as_ref().map_or(0, |face| face.a.nrows());
            kkt_residual = Some(
                exact_newton_joint_kkt_residual_for_ift(
                    gradient.clone(),
                    &at.states,
                    &block_constraints,
                )?
                .with_metadata(residual_tol, self.total_p.saturating_sub(active_rows)),
            );
        } else {
            let projected =
                projected_stationarity(gradient.clone(), &at.states, &block_constraints);
            terminal_carrying_block = self
                .ranges
                .iter()
                .map(|&(start, end)| inf_norm(&projected.slice(s![start..end]).to_owned()))
                .zip(self.specs)
                .max_by(|(left, _), (right, _)| left.total_cmp(right))
                .map(|(_, spec)| spec.name.clone());
        }
        Ok(BlockwiseInnerResult {
            is_average: false,
            cone_normalizer: None,
            solved_inner_tol: self.options.inner_tol,
            block_states: at.states,
            gradient,
            curvature,
            jeffreys,
            log_likelihood: at.log_likelihood,
            penalty_value: at.penalty.value,
            objective: at.objective,
            cycles,
            converged,
            terminal_convergence_state,
            penalties: self.roots,
            joint_workspace: at.workspace,
            terminal_carrying_block,
            kkt_residual,
            active_constraints,
        })
    }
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
/// The solve gives up when the cycles left cannot reach a mode at the rate it nears
/// one ([`Window::stalls`]), or when no step is accepted down to the smallest radius.
pub(super) fn fit_exact_joint<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    states: Vec<ParameterBlockState>,
    roots: BlockPenaltyRoots,
) -> Result<BlockwiseInnerResult, CustomFamilyError> {
    use gam_problem::JointNewtonTerminalReason as Reason;
    let inner_tol = options.inner_tol;
    let inner_max_cycles = options.inner_max_cycles.max(1);
    let joint_bundle = options.joint_penalties.as_deref();
    let ranges = block_param_ranges(specs);
    let total_p = ranges.last().map_or(0, |range| range.1);
    let total_n = joint_observation_count(&states);
    let problem = Problem {
        family,
        specs,
        options,
        roots,
        ranges,
        total_p,
        total_n,
        jeffreys_basis: if family.joint_jeffreys_term_required() {
            build_joint_jeffreys_subspace(family, specs)?
        } else {
            None
        },
        shares_hessian: family.joint_jeffreys_information_matches_observed_hessian(),
    };
    let (ranges, s_lambdas) = (problem.ranges.as_slice(), problem.roots.s_lambdas());
    let start = problem.iterate(states, None, None)?;
    let hessian = problem.hessian(&start)?;
    joint_hessian_finite_check(&hessian)?;
    let mut at = problem.with_curvature(start, hessian)?;
    let mut search = Search {
        radius: START_RADIUS,
        cut: false,
    };
    // The objective where an escape was last sought from the start radius.
    let mut sought_escape_at: Option<f64> = None;
    let mut best_residual = f64::INFINITY;
    let mut best_residual_cycle = 0usize;
    let mut step_inf = f64::INFINITY;
    let mut last_step: Option<AcceptedStep> = None;
    let mut window = Window::default();
    let mut terminal: Option<gam_problem::InnerConvergenceTerminalState> = None;
    let mut reason = Reason::CycleBudget;
    let mut saddle = false;
    // `−∇F` at the iterate.
    let mut rhs = at.gradient.clone();
    let mut certified = None;
    let mut cycles = 0usize;

    for cycle in 0..=inner_max_cycles {
        cycles = cycle;
        // ---- the model at this iterate
        let objective = at.objective.value;
        let beta = flatten_state_betas(&at.states, specs);
        let block_constraints = collect_block_linear_constraints(family, &at.states, specs)?;
        let constraints = assemble_joint_linear_constraints(&block_constraints, ranges, total_p)?;
        let penalty_score = joint_penalty_gradient(ranges, s_lambdas, &beta, joint_bundle);
        rhs = &at.gradient - &penalty_score;
        let likelihood = match at.hessian.take() {
            Some(hessian) => hessian,
            None => problem.hessian(&at)?,
        };
        if joint_hessian_finite_check(&likelihood).is_err() {
            reason = Reason::NonFiniteCurvature { cycle };
            break;
        }
        let jeffreys = match at.jeffreys.take() {
            Some(term) => Some(term),
            None => problem.jeffreys_term(&at)?,
        };
        if let Some(jeffreys) = jeffreys.as_ref() {
            rhs += &jeffreys.term.gradient;
        }
        let residual = inf_norm(&projected_stationarity(-&rhs, &at.states, &block_constraints));
        let gradient_inf = inf_norm(&at.gradient);
        let stationarity_scale = gradient_inf.max(inf_norm(&penalty_score));
        let assembled_band = Array1::from_elem(
            total_p,
            gam_linalg::roundoff::accumulation_growth(total_n.max(1)) * gradient_inf,
        );
        let rounding_band = if gradient_inf.is_finite() {
            let band = assembled_band.clone();
            inf_norm(&stationarity_bands(band, s_lambdas, &beta, joint_bundle, None)?)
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
            let log_likelihood = at.log_likelihood;
            reason = Reason::NonFiniteInnerState { residual, objective, log_likelihood };
            break;
        }
        let metric = joint_penalty_preconditioner_diag(
            &likelihood.diag().to_owned(),
            ranges,
            s_lambdas,
            joint_bundle,
        );
        let mut hessian = likelihood.clone();
        add_joint_penalty_to_matrix(&mut hessian, ranges, s_lambdas, joint_bundle);
        if let Some(jeffreys) = jeffreys.as_ref() {
            hessian += &jeffreys.term.curvature;
            hessian += &jeffreys.completion;
        }
        let row_bands = row_sum_bands(at.workspace.as_ref(), total_p)?.unwrap_or(assembled_band);
        let gradient_bands = stationarity_bands(
            row_bands + predictor_rounding_bands(&likelihood, &beta),
            s_lambdas,
            &beta,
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

        // ---- the certificate
        let spectrum = &model.spectrum;
        // No trust region can referee a decrement below what one evaluation of the
        // objective resolves (#2695).
        let floor = joint_objective_roundoff_slack(objective, objective);
        let mut bands = spectrum.decrement_rounding_bands();
        bands.identified = bands.identified.max(floor);
        bands.weakly_identified = bands.weakly_identified.max(floor);
        let decrement = spectrum.newton_decrement();
        let weak_decrement = spectrum.weakly_identified_decrement();
        let nullity = spectrum
            .gamma
            .iter()
            .filter(|curvature| curvature.abs() <= spectrum.null_cutoff)
            .count();
        let mut reading = [residual, decrement, weak_decrement];
        let targets = [residual_tol, bands.identified, bands.weakly_identified];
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
            let shrunk = projected_stationarity(shrunk, &at.states, &block_constraints);
            reading[0] = residual.min(inf_norm(&shrunk));
        }
        let distance = certificate_distance(&reading, &targets);
        let objective_tol = inner_tol * (1.0 + objective.abs());
        let escapes_within = |radius: f64| {
            spectrum.negative_curvature_escape_is_resolvable(radius, objective_tol)
        };
        saddle = escapes_within(search.radius);
        // Refusals at earlier iterates can leave a radius that hides an escape. It is sought
        // from the start radius once for every objective value the solve can tell apart.
        if distance <= 1.0
            && !saddle
            && escapes_within(START_RADIUS)
            && sought_escape_at.is_none_or(|value| value - objective > floor)
        {
            sought_escape_at = Some(objective);
            search.radius = START_RADIUS;
            saddle = true;
        }
        log::debug!(
            "[joint-newton] cycle={cycle} F={objective:.9e} residual={residual:.3e}/\
             {residual_tol:.3e} decrement={decrement:.3e}/{:.3e} weak={weak_decrement:.3e}/\
             {:.3e} distance={distance:.3e} saddle={saddle} radius={:.3e} step={step_inf:.3e}",
            bands.identified,
            bands.weakly_identified,
            search.radius,
        );
        if distance <= 1.0 && !saddle {
            let complete =
                jeffreys.as_ref().map(|value| &value.term.curvature + &value.completion);
            let curvature = CertifiedCurvature { likelihood, jeffreys: complete };
            certified = Some((residual_tol, curvature, jeffreys));
            break;
        }
        if cycle == inner_max_cycles {
            break;
        }
        let now = Reading {
            measures: reading,
            objective,
            convex: !spectrum.has_resolvable_negative_curvature(),
            cut: search.cut,
            radius: search.radius,
        };
        if let Some((rate, distance)) =
            window.stalls(now, &targets, inner_max_cycles - cycle, floor)
        {
            let ray = last_step.as_ref().map_or(DescendingRayReading::NoRay, |step| {
                descending_ray_reading(
                    &step.from,
                    &(&beta - &step.from),
                    &step.gradient,
                    ranges,
                    s_lambdas,
                    specs,
                    joint_bundle,
                    step.decrease,
                    objective_tol,
                )
            });
            reason = stalled_reason(ray, rate, distance, nullity, cycle, residual, residual_tol);
            break;
        }

        // ---- the step
        let step_within = |radius: f64| model.step(&beta, constraints.as_ref(), radius);
        // The first radius admits Newton's step along the identified modes. The metric holds the
        // penalties' curvature, so a step that only takes a strong penalty off its start is long.
        // A weakly identified mode gets what they leave: rounding can set the length of its step.
        if cycle == 0 {
            let whole = spectrum.identified_step_length();
            search.radius = search.radius.max(whole).min(JOINT_TRUST_RADIUS_CEILING);
        }
        let mut refusals = [0usize; 4];
        let accepted = loop {
            let mut delta = step_within(search.radius)?;
            let first = refusals == [0; 4];
            match problem.try_step(&at, &model, &block_constraints, &mut delta, &mut search, first)?
            {
                Ok(next) => break Some((next, inf_norm(&delta))),
                Err(refusal) => refusals[refusal as usize] += 1,
            }
            if search.radius <= JOINT_TRUST_RADIUS_FLOOR {
                break None;
            }
            search.radius = shrunk_trust_radius(search.radius, model.length(&delta));
        };
        let Some((next, length)) = accepted else {
            // No radius down to the floor gave the escape sought here, so the next cycle judges
            // this iterate without it.
            if sought_escape_at == Some(objective) {
                at.hessian = Some(likelihood);
                continue;
            }
            reason = Reason::FullyRejectedAtTrustRegionFloor {
                joint_trust_radius: search.radius,
                rejection_counts: refusals,
            };
            break;
        };
        step_inf = length;
        last_step = Some(AcceptedStep {
            from: beta,
            gradient: at.gradient,
            decrease: objective - next.objective.value,
        });
        at = next;
    }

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
        "[joint-newton] terminal converged={} cycles={cycles}/{inner_max_cycles} \
         best_residual={best_residual:.3e} state={terminal:?}",
        certified.is_some(),
    );
    problem.result(at, -rhs, certified, terminal, cycles)
}
