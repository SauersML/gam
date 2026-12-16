//! The inner solver: a trust-region Newton method on all coefficient blocks at
//! once. The parent module prepares the start; every solve runs here.

use super::*;
use crate::face_model::FaceModel;
use gam_solve::estimate::reml::jeffreys_subspace::JointJeffreysTerm;

/// The rounding band of the joint stationarity residual `∇L − Sβ` on this
/// arithmetic, in the `∞`-norm the certificate measures it in (#2812).
///
/// Per coordinate the data gradient accumulates `n` rows. Each local penalty
/// product accumulates `p_k` terms; each full-width joint penalty accumulates
/// `p` terms followed by strength scaling and summation across penalties.
/// Both representations contribute their absolute summand magnitudes to the
/// rounding budget. A residual target below it asks the solve for digits the
/// arithmetic does not have — which is how the strengths a derived ρ domain
/// admits left the joint Newton refusing a stationary mode. The data term is
/// the assembled gradient's magnitude, a LOWER bound on its summands', which is
/// the safe direction: this band can only fail to certify a stationary point,
/// never certify a non-stationary one. It is not built from the penalty's
/// entries — a band from `‖S‖` alone certified a residual of `0.15`.
pub(super) fn joint_stationarity_rounding_band(
    s_lambdas: &[Array2<f64>],
    block_betas: &[&Array1<f64>],
    joint_bundle: Option<&gam_problem::JointPenaltyBundle>,
    data_gradient_inf: f64,
    total_n: usize,
) -> f64 {
    let (local_bands, joint_bands) = penalty_rounding_bands(s_lambdas, block_betas, joint_bundle);
    let largest = |bands: &[f64]| bands.iter().copied().fold(0.0_f64, f64::max);
    let penalty_band = largest(&local_bands) + largest(&joint_bands);
    let data_band =
        gam_linalg::roundoff::accumulation_growth(total_n.max(1)) * data_gradient_inf.abs();
    data_band + penalty_band
}

/// The rounding band of the penalty product `Sβ` per coefficient in flattened
/// block order, returned as the local penalties' band and the full-width joint
/// penalty's band.
///
/// Each local penalty product accumulates `p_k` terms; each full-width joint
/// penalty accumulates `p` terms followed by strength scaling and summation
/// across penalties. Both are charged on their absolute summand magnitudes.
pub(super) fn penalty_rounding_bands(
    s_lambdas: &[Array2<f64>],
    block_betas: &[&Array1<f64>],
    joint_bundle: Option<&gam_problem::JointPenaltyBundle>,
) -> (Vec<f64>, Vec<f64>) {
    let total_p: usize = block_betas.iter().map(|beta| beta.len()).sum();
    // `accumulation_growth` is Wilkinson's `γ_k = k·u/(1 − k·u)`: the unit
    // roundoff is inside it already (#2668 found the same `γ·u` in P-IRLS).
    let mut local_bands = vec![0.0_f64; total_p];
    let mut offset = 0usize;
    for (s_lambda, beta) in s_lambdas.iter().zip(block_betas.iter()) {
        let p_k = beta.len();
        if p_k > 0 && s_lambda.nrows() == p_k && s_lambda.ncols() == p_k {
            let growth = gam_linalg::roundoff::accumulation_growth(p_k + 1);
            for j in 0..p_k {
                let mut magnitude = 0.0_f64;
                for l in 0..p_k {
                    magnitude += (s_lambda[[j, l]] * beta[l]).abs();
                }
                local_bands[offset + j] = growth * magnitude;
            }
        }
        offset += p_k;
    }
    let mut joint_bands = vec![0.0_f64; total_p];
    if let Some(bundle) = joint_bundle {
        let beta: Vec<f64> = block_betas.iter().flat_map(|b| b.iter().copied()).collect();
        for (spec, lambda) in bundle.specs().iter().zip(bundle.lambdas()) {
            for (row, magnitude) in joint_bands.iter_mut().enumerate() {
                *magnitude += lambda.abs()
                    * spec.matrix.row(row).iter().zip(&beta)
                        .map(|(entry, coefficient)| (entry * coefficient).abs())
                        .sum::<f64>();
            }
        }
        let growth = gam_linalg::roundoff::accumulation_growth(
            beta.len() + bundle.specs().len() + 2,
        );
        joint_bands.iter_mut().for_each(|magnitude| *magnitude *= growth);
    }
    (local_bands, joint_bands)
}

/// The data term of the stationarity rounding band per coefficient, where the
/// workspace measures the row summands of its gradient: `γ_depth · Σ|products|ⱼ`
/// (#2976), plus the error those summands inherit from their predictors where the
/// workspace also measures that
/// ([`ExactNewtonJointHessianWorkspace::joint_gradient_formation_bands`]). `None`
/// when it measures no summands.
fn measured_gradient_rounding_bands(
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
        return Err(CustomFamilyError::DimensionMismatch { reason: format!(
            "joint Newton gradient accumulation has {} coordinates for {total_p} coefficients",
            accumulation.absolute_sums.len()
        ) });
    }
    if !accumulation.absolute_sums.iter().all(|value| value.is_finite()) {
        return Err(CustomFamilyError::trial_point(
            "joint Newton gradient accumulation is not finite at the returned mode".to_string(),
        ));
    }
    let growth = gam_linalg::roundoff::accumulation_growth(accumulation.accumulation_depth);
    let mut bands = accumulation.absolute_sums.mapv(|sum| growth * sum);
    // The terms' own error from the predictors they are evaluated at, which a
    // high signal-to-noise residual term carries in excess of the sum's.
    if let Some(formation) = workspace.joint_gradient_formation_bands()? {
        if formation.len() != total_p {
            return Err(CustomFamilyError::DimensionMismatch { reason: format!(
                "joint Newton gradient formation bands have {} coordinates for {total_p} coefficients",
                formation.len()
            ) });
        }
        if !formation.iter().all(|value| value.is_finite() && *value >= 0.0) {
            return Err(CustomFamilyError::trial_point(
                "joint Newton gradient formation bands are not finite and non-negative at the \
                 returned mode"
                    .to_string(),
            ));
        }
        bands += &formation;
    }
    Ok(Some(bands))
}

/// `data_bands` plus the penalty product's band per coefficient
/// ([`penalty_rounding_bands`]).
fn with_penalty_rounding_bands(
    mut data_bands: Array1<f64>,
    s_lambdas: &[Array2<f64>],
    block_betas: &[&Array1<f64>],
    joint_bundle: Option<&gam_problem::JointPenaltyBundle>,
) -> Result<Array1<f64>, CustomFamilyError> {
    let (local_bands, joint_bands) = penalty_rounding_bands(s_lambdas, block_betas, joint_bundle);
    if local_bands.len() != data_bands.len() {
        return Err(CustomFamilyError::DimensionMismatch { reason: format!(
            "joint Newton penalty rounding bands have {} coordinates for {} coefficients",
            local_bands.len(),
            data_bands.len()
        ) });
    }
    for (j, band) in data_bands.iter_mut().enumerate() {
        *band += local_bands[j] + joint_bands[j];
    }
    Ok(data_bands)
}

/// `bands` plus the Jeffreys score's rounding band per coefficient
/// ([`JointJeffreysTerm::score_rounding_band`](gam_solve::estimate::reml::jeffreys_subspace::JointJeffreysTerm::score_rounding_band)),
/// the band of the `∇Φ` the stationarity system adds at the same β (#3345). `None`
/// means the term is gated off or skipped there, so the system carries no score.
fn with_jeffreys_score_band(
    mut bands: Array1<f64>,
    jeffreys_score_band: Option<&Array1<f64>>,
) -> Result<Array1<f64>, CustomFamilyError> {
    let Some(score_band) = jeffreys_score_band else {
        return Ok(bands);
    };
    if score_band.len() != bands.len() {
        return Err(CustomFamilyError::DimensionMismatch { reason: format!(
            "joint Newton Jeffreys score rounding band has {} coordinates for {} coefficients",
            score_band.len(),
            bands.len()
        ) });
    }
    if !score_band.iter().all(|value| value.is_finite() && *value >= 0.0) {
        return Err(CustomFamilyError::trial_point(
            "joint Newton Jeffreys score rounding band is not finite and non-negative".to_string(),
        ));
    }
    bands += score_band;
    Ok(bands)
}

/// The resolution a returned mode's Newton decrements settle within, read off
/// `spectrum`, whose right-hand side is the full-width stationarity system
/// `∇ℓ − Sβ + ∇Φ` at `states` (#2977). One owner for the two settling heads and
/// the two decrement certificates that mark states for them.
///
/// The right-hand side's rounding band per coefficient is its data term (the
/// measured row-sum band where the workspace measures its summands, otherwise
/// `γ_n · ‖∇ℓ‖∞`, the lower bound [`joint_stationarity_rounding_band`] reads), the
/// penalty product's band, and the Jeffreys score's band at `states`
/// (`jeffreys_score_band`, [`with_jeffreys_score_band`], #3345). `tangent` maps it
/// onto a spectrum decomposed on an active face, `Zᵀ rhs`, as `|Z|ᵀ b`. Each
/// decrement's band is then
/// [`whitened_spectrum::WhitenedHessianSpectrum::decrement_rounding_bands`], raised
/// to `objective_resolution`, the change one evaluation of the objective
/// resolves there ([`joint_objective_roundoff_slack`]); the certificate that
/// reports bands alone passes `0`.
pub(super) fn spectrum_decrement_resolution(
    spectrum: &whitened_spectrum::WhitenedHessianSpectrum,
    tangent: Option<&Array2<f64>>,
    workspace: Option<&Arc<dyn ExactNewtonJointHessianWorkspace>>,
    data_gradient_inf: f64,
    total_n: usize,
    s_lambdas: &[Array2<f64>],
    states: &[ParameterBlockState],
    joint_bundle: Option<&gam_problem::JointPenaltyBundle>,
    jeffreys_score_band: Option<&Array1<f64>>,
    objective_resolution: f64,
) -> Result<DecrementResolution, CustomFamilyError> {
    let block_betas: Vec<&Array1<f64>> = states.iter().map(|state| &state.beta).collect();
    let total_p: usize = block_betas.iter().map(|beta| beta.len()).sum();
    let data_bands = match measured_gradient_rounding_bands(workspace, total_p)? {
        Some(bands) => bands,
        None => Array1::from_elem(
            total_p,
            gam_linalg::roundoff::accumulation_growth(total_n.max(1)) * data_gradient_inf.abs(),
        ),
    };
    let rhs_band = with_jeffreys_score_band(
        with_penalty_rounding_bands(data_bands, s_lambdas, &block_betas, joint_bundle)?,
        jeffreys_score_band,
    )?;
    let chart_band = match tangent {
        Some(z) => z.t().mapv(f64::abs).dot(&rhs_band),
        None => rhs_band,
    };
    Ok(spectrum
        .decrement_rounding_bands(&chart_band)?
        .with_objective_resolution(objective_resolution))
}

/// The stationarity residual a returned mode settles on where the workspace
/// measures the row summands of its gradient (#2976).
///
/// Near a mode the assembled gradient is small while every row's term is not, so
/// `residual_tol`'s band, built on the assembled gradient, sits below what the row
/// sum resolves. An anchored survival marginal-slope seed at n = 3e5 stalled at
/// residual 2.98e-11 against a target of 1.03e-11, and 1469 of its 1625 cycles
/// marked "no model-resolvable descent remains" only for the head to revoke the
/// mark, until the cycle budget ended the seed.
///
/// A computed coordinate `r̂ⱼ = rⱼ + eⱼ` with `|eⱼ| ≤ bⱼ` is what any true residual
/// within `bⱼ` of it could have produced. So the settlement measures
/// `r′ⱼ = sign(r̂ⱼ)·(|r̂ⱼ| − bⱼ)₊` through the certificate's own KKT projection, by
/// handing that projection the gradient that yields `r′`. If the projected `r′`
/// meets the caller's target, a residual consistent with the arithmetic meets it,
/// whatever the projection. The band enters per coordinate and never through a
/// norm, which would let one coordinate settle on another's rounding. `bⱼ` is the
/// data term `γ_depth · Σ|products|ⱼ`, the error the row terms inherit from their
/// predictors where the workspace measures it, the penalty product's band
/// ([`penalty_rounding_bands`]), and the band of the Jeffreys score `kkt_gradient`
/// carries at `states` (`jeffreys_score_band`, [`with_jeffreys_score_band`], #3345).
/// It omits the rest of each row term's formation, so it can only fail to settle a
/// state.
///
/// Only a returned-mode settlement reads it, where the Newton decrement is also at
/// the objective's resolution; every residual-only exit keeps its residual. `None`
/// means the workspace measures nothing, and the caller keeps its residual.
fn returned_mode_band_shrunk_residual(
    workspace: Option<&Arc<dyn ExactNewtonJointHessianWorkspace>>,
    kkt_gradient: &Array1<f64>,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    s_lambdas: &[Array2<f64>],
    joint_bundle: Option<&gam_problem::JointPenaltyBundle>,
    block_constraints: &[Option<ConstraintSet>],
    joint_lower_bounds: Option<&Array1<f64>>,
    jeffreys_score_band: Option<&Array1<f64>>,
) -> Result<Option<f64>, CustomFamilyError> {
    let total_p = kkt_gradient.len();
    let Some(data_bands) = measured_gradient_rounding_bands(workspace, total_p)? else {
        return Ok(None);
    };
    let joint_score = joint_penalty_stationarity_score(options, specs, states);
    let mut residual =
        exact_newton_joint_stationarity_vector_from_gradient(kkt_gradient, states, specs, s_lambdas)?;
    if let Some(score) = joint_score.as_ref() {
        residual += score;
    }
    let block_betas: Vec<&Array1<f64>> = states.iter().map(|state| &state.beta).collect();
    let bands = with_jeffreys_score_band(
        with_penalty_rounding_bands(data_bands, s_lambdas, &block_betas, joint_bundle)?,
        jeffreys_score_band,
    )?;
    // The projection forms `r = Sβ − g + score`, so the gradient that yields `r′`
    // is `g + (r̂ − r′)`.
    let mut shrunk_gradient = kkt_gradient.clone();
    for j in 0..total_p {
        let shrunk = (residual[j].abs() - bands[j]).max(0.0).copysign(residual[j]);
        shrunk_gradient[j] += residual[j] - shrunk;
    }
    exact_newton_joint_stationarity_inf_norm_from_gradient(
        &shrunk_gradient,
        states,
        specs,
        s_lambdas,
        block_constraints,
        joint_lower_bounds,
        joint_score.as_ref(),
    )
    .map(Some)
}

#[cfg(test)]
mod rounding_tests {
    use super::joint_stationarity_rounding_band;
    use gam_problem::{JointPenaltyBundle, JointPenaltySpec};
    use ndarray::{Array2, array};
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
        // S beta vanishes, but the dense product subtracts two large terms.
        let local = joint_stationarity_rounding_band(
            &[matrix * log_lambda.exp()], &[&beta], None, 0.0, 1,
        );
        let joint = joint_stationarity_rounding_band(
            &[Array2::zeros((2, 2))], &[&beta], Some(&bundle), 0.0, 1,
        );
        assert!(local > 0.0);
        assert!(joint >= local, "full-width representation lost the local rounding budget");
        let zero_beta = array![0.0, 0.0];
        assert_eq!(joint_stationarity_rounding_band(
            &[Array2::zeros((2, 2))], &[&zero_beta], Some(&bundle), 0.0, 1,
        ), 0.0, "matrix norm alone must not certify a nonstationary mode");
    }
}

/// What the last accepted step says about the direction the solve was still
/// descending when a stall or divergence guard stopped it (gam#2695, gam#4592).
enum DescendingRayReading {
    /// A block's penalty rises along the step, and raising that block's
    /// strengths by the named ratio makes the step stationary.
    Closable(gam_problem::RayRestoration),
    /// The step descends the penalized objective and no block's penalty rises
    /// along it, so no strength closes the ray.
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
/// Along `δ = β_new − β_old` the penalized objective changes to first order by
/// `D = L + Σ_b P_b`, where `L = ∇(−ℓ)·δ` over the whole step and
/// `P_b = (λ_b S_b β)·δ` is block `b`'s penalty slope. Multiplying block `b`'s
/// strength by `r` changes only its own term, so the step is stationary at
/// `r_b = −(L + Σ_{c≠b} P_c) / P_b`, which exceeds 1 exactly when `D < 0` and
/// `P_b > 0`. A ray a coupled step carries is therefore read on the whole
/// step's likelihood slope, not on one block's share of it: the unpenalized
/// slope coefficient of the #3467 fixture descends while the time block's
/// penalty is the one that rises. Of the blocks that close the ray, the one
/// needing the smallest raise is reported: any one of them closes it at first
/// order, and the smallest raise moves the seed least.
///
/// When `D < 0` and no block's penalty rises along `δ`, raising any strength
/// adds nothing that resists the step. That is a ray only while the objective
/// is still falling: the step's realized decrease must exceed the objective's
/// own tolerance, or the solve is parked at its resolution (gam#2977) and the
/// slope is a rounding-scale reading. Then the reading is
/// [`DescendingRayReading::Unpenalized`].
///
/// This is ONE owner deliberately: the quantity is a property of the accepted
/// step, not of the exit that noticed it, and computing it at only one of the
/// three non-converged exits is what left the #2695 seeds refusing "as
/// evaluated" when they were merely under-penalized.
fn descending_ray_reading(
    old_beta: &[Array1<f64>],
    states: &[ParameterBlockState],
    grad_joint: &Array1<f64>,
    ranges: &[(usize, usize)],
    s_lambdas: &[Array2<f64>],
    specs: &[ParameterBlockSpec],
    joint_bundle: Option<&gam_problem::JointPenaltyBundle>,
    total_p: usize,
    realized_decrease: f64,
    objective_tol: f64,
) -> DescendingRayReading {
    let beta_old_joint = Array1::from_iter(old_beta.iter().flat_map(|b| b.iter().copied()));
    let beta_new_joint = Array1::from_iter(states.iter().flat_map(|s| s.beta.iter().copied()));
    if beta_old_joint.len() != total_p
        || beta_new_joint.len() != total_p
        || grad_joint.len() != total_p
    {
        return DescendingRayReading::NoRay;
    }
    let delta = &beta_new_joint - &beta_old_joint;
    let s_beta =
        apply_joint_block_penalty(ranges, s_lambdas, &beta_old_joint, 0.0, joint_bundle);
    let likelihood_slope: f64 = -grad_joint.dot(&delta);
    let block_penalty_slopes: Vec<f64> = ranges
        .iter()
        .map(|&(start, end)| (start..end).map(|i| s_beta[i] * delta[i]).sum())
        .collect();
    let penalty_slope: f64 = block_penalty_slopes.iter().sum();
    let objective_slope = likelihood_slope + penalty_slope;
    if !(objective_slope < 0.0) {
        return DescendingRayReading::NoRay;
    }
    let direction: std::sync::Arc<[f64]> = delta.iter().copied().collect();
    let mut closing: Option<gam_problem::RayRestoration> = None;
    let mut rho_offset = 0usize;
    for (block, &(start, end)) in ranges.iter().enumerate() {
        let n_pen = specs.get(block).map_or(0, |spec| spec.penalties.len());
        let rho_first = rho_offset;
        rho_offset += n_pen;
        let block_penalty_slope = block_penalty_slopes[block];
        if n_pen == 0 || !(block_penalty_slope > 0.0) {
            continue;
        }
        let ratio = -(objective_slope - block_penalty_slope) / block_penalty_slope;
        if !(ratio.is_finite() && ratio > 1.0) {
            continue;
        }
        let candidate = gam_problem::RayRestoration {
            block,
            rho_first,
            rho_count: n_pen,
            log_strength_ratio: ratio.ln(),
            likelihood_slope,
            penalty_slope: block_penalty_slope,
            block_step_inf: delta
                .slice(ndarray::s![start..end])
                .iter()
                .fold(0.0_f64, |acc, v| acc.max(v.abs())),
            direction: std::sync::Arc::clone(&direction),
        };
        if closing
            .as_ref()
            .is_none_or(|c| candidate.log_strength_ratio < c.log_strength_ratio)
        {
            closing = Some(candidate);
        }
    }
    match closing {
        Some(ray) => DescendingRayReading::Closable(ray),
        None if block_penalty_slopes.iter().all(|slope| *slope <= 0.0)
            && realized_decrease > objective_tol =>
        {
            DescendingRayReading::Unpenalized {
                likelihood_slope,
                penalty_slope,
                step_inf: delta.iter().fold(0.0_f64, |acc, v| acc.max(v.abs())),
            }
        }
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
            name: name.to_string(),
            design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(
                Array2::zeros((1, width)),
            )),
            offset: Array1::zeros(1),
            penalties: if penalized {
                vec![PenaltyMatrix::Dense(Array2::eye(width))]
            } else {
                Vec::new()
            },
            nullspace_dims: if penalized { vec![0] } else { Vec::new() },
            initial_log_lambdas: if penalized { array![0.0] } else { Array1::zeros(0) },
            initial_beta: None,
            gauge_priority: 100,
            jacobian_callback: None,
            stacked_design: None,
            stacked_offset: None,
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
            &old_beta, &states, &grad_joint, &ranges, &s_lambdas, &specs, None, 4, realized_decrease, 1e-9,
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
        assert_eq!((ray.block, ray.rho_first, ray.rho_count), (0, 0, 1));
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

    /// Newton on `n·h + ½S·exp(−2h)`, the log scale of `n` residuals, from far
    /// below the scale: the gradient falls by `e²` per cycle for longer than a
    /// window before the root is near. That is progress, a flat gradient is not.
    #[test]
    fn a_falling_gradient_is_progress_while_its_target_falls_with_it() {
        let (n, inner_tol, budget) = (200.0_f64, 1.0e-6, 64);
        let square_sum = n * 1.0e10;
        let mut h = 0.0_f64;
        let mut readings = Vec::new();
        for cycle in 0..budget {
            let tail = square_sum * (-2.0 * h).exp();
            let (gradient, curvature) = (n - tail, 2.0 * tail);
            let reading = [gradient.abs(), gradient * gradient / curvature, 0.0];
            let targets = [
                inner_tol * (1.0 + gradient.abs()),
                f64::EPSILON * (n * h + 0.5 * tail),
                0.0,
            ];
            if certificate_distance(&reading, &targets) <= 1.0 {
                assert!(cycle > RATE_WINDOW, "the solve must outlast one window");
                return;
            }
            readings.push(reading);
            if let Some(start) = cycle.checked_sub(RATE_WINDOW) {
                assert!(
                    !contracts_too_slowly(&readings[start], &reading, &targets, budget - cycle),
                    "stopped at cycle {cycle}"
                );
                assert!(contracts_too_slowly(&reading, &reading, &targets, budget - cycle));
            }
            h -= gradient / curvature;
        }
        panic!("Newton did not converge");
    }
}

/// Accepted steps over which the contraction toward a certified mode is measured.
const RATE_WINDOW: usize = 16;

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

/// The Jeffreys term at one iterate: score, divided-difference curvature and score
/// band, with the exact remainder of its coefficient Hessian.
struct JeffreysAtIterate {
    term: JointJeffreysTerm,
    completion: Array2<f64>,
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

fn inf_norm(values: &Array1<f64>) -> f64 {
    values.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()))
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

/// How far `[residual, decrement, weakly identified decrement]` is above the targets
/// that certify a mode, at least one. A decrement is quadratic in the residual.
fn certificate_distance(reading: &[f64; 3], targets: &[f64; 3]) -> f64 {
    let decrements = excess(reading[1], targets[1]).max(excess(reading[2], targets[2]));
    excess(reading[0], targets[0]).max(decrements.sqrt())
}

/// Whether a solve that read `oldest` one window ago cannot meet `targets` in the
/// cycles left. The targets scale with the gradient and the objective, so both ends
/// are measured against the current ones: against its own, an iterate whose gradient
/// falls by a constant factor per cycle would show no progress.
fn contracts_too_slowly(
    oldest: &[f64; 3],
    reading: &[f64; 3],
    targets: &[f64; 3],
    remaining_cycles: usize,
) -> bool {
    gam_solve::loop_guard::slow_geometric_rate_exceeds_projection_cap(
        certificate_distance(reading, targets),
        certificate_distance(oldest, targets),
        RATE_WINDOW,
        1.0,
        remaining_cycles,
    )
}

fn jeffreys_at<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    ranges: &[(usize, usize)],
    basis: &Array2<f64>,
    workspace: Option<&Arc<dyn ExactNewtonJointHessianWorkspace>>,
    total_p: usize,
) -> Result<Option<JeffreysAtIterate>, CustomFamilyError> {
    let from_workspace = match workspace {
        Some(workspace) if family.joint_jeffreys_information_matches_observed_hessian() => {
            custom_family_joint_jeffreys_term_from_workspace(
                workspace.as_ref(),
                total_p,
                basis,
                family.joint_jeffreys_term_strength(),
                family
                    .joint_jeffreys_information_assembly_band_with_specs(states, specs)?
                    .as_ref(),
            )?
        }
        _ => None,
    };
    let term = match from_workspace {
        Some(term) => Some(term),
        None => custom_family_joint_jeffreys_term_with_score_band(
            family, states, specs, ranges, basis,
        )?,
    };
    term.map(|term| {
        let completion = exact_joint_jeffreys_completion_at(
            family,
            states,
            specs,
            basis,
            total_p,
            "joint Newton Jeffreys curvature",
        )?;
        Ok(JeffreysAtIterate { term, completion })
    })
    .transpose()
}

/// The Newton step by preconditioned conjugate gradients, when that is the only
/// affordable route or a measured spectrum prices it below a dense solve.
fn conjugate_gradient_step(
    source: &JointHessianSource,
    ranges: &[(usize, usize)],
    s_lambdas: &[Array2<f64>],
    joint_bundle: Option<&gam_problem::JointPenaltyBundle>,
    ridge: f64,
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
                record.cg_iterations(preconditioner, ridge, relative_tolerance, products)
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
                ridge,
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

/// The likelihood curvature at `states`. The exact-Newton working sets of a separable
/// likelihood already hold it, so such a family is not evaluated again.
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
            MaterializationIntent::InnerSolve,
            "joint Newton inner exact-newton operator mismatch",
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
    let hessian = match blocks {
        Some(blocks) => {
            let mut joint = Array2::<f64>::zeros((total_p, total_p));
            for (block, &(start, end)) in blocks.into_iter().zip(ranges) {
                let block = symmetrized_square_matrix(
                    block.to_dense(),
                    end - start,
                    "joint Newton block Hessian shape mismatch",
                )?;
                joint
                    .slice_mut(s![start..end, start..end])
                    .assign(&block);
            }
            joint
        }
        None => symmetrized_square_matrix(
            family
                .exact_newton_joint_hessian_with_specs(states, specs)?
                .ok_or_else(|| CustomFamilyError::UnsupportedConfiguration {
                    reason: "a likelihood that couples its blocks must supply its joint Hessian \
                             (`exact_newton_joint_hessian` with `has_explicit_joint_hessian`); \
                             one that does not couple them must declare \
                             `likelihood_blocks_uncoupled`"
                        .to_string(),
                })?,
            total_p,
            "joint Newton inner exact-newton Hessian shape mismatch",
        )?,
    };
    Ok(JointHessianSource::Dense(hessian))
}

/// Name a solve that cannot reach a mode with the cycles it has left, from the ray
/// its last step descends and the null modes of its curvature.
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
    if rate_per_cycle < 1.0 {
        return Reason::SlowGeometricRate {
            rate_per_cycle,
            window_cycles: RATE_WINDOW,
            projected_cycles_to_tolerance: (distance.ln() / -rate_per_cycle.ln()).ceil() as usize,
            residual,
            residual_tol,
            ray: match ray {
                DescendingRayReading::Closable(ray) => Some(ray),
                DescendingRayReading::Unpenalized { .. } | DescendingRayReading::NoRay => None,
            },
        };
    }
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
/// smallest radius. Where the curvature is indefinite that distance says nothing,
/// and a falling `F` is the progress.
pub(super) fn fit_exact_joint<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    block_log_lambdas: &[Array1<f64>],
    options: &BlockwiseFitOptions,
    mut states: Vec<ParameterBlockState>,
    penalty_roots: &BlockPenaltyRoots,
    objective_state: crate::assembly::InnerObjectiveState,
    product: InnerFitProduct,
) -> Result<BlockwiseInnerResult, CustomFamilyError> {
    use gam_problem::JointNewtonTerminalReason as Reason;
    let inner_tol = options.inner_tol;
    let inner_max_cycles = options.inner_max_cycles.max(1);
    let joint_bundle = options.joint_penalties.as_deref();
    let s_lambdas = penalty_roots.s_lambdas().to_vec();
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
        build_joint_jeffreys_subspace(family, specs, &ranges)?
    } else {
        None
    };
    let penalty_entries = penalty_roots.accumulation_depth();
    let mut penalty = penalty_roots.value_of_states(&states);
    let mut phi: Option<JointJeffreysValue> = None;
    let mut trust_radius = 1.0_f64;
    let mut resolution = ObjectiveResolutionWitness::default();
    let mut pcg_condition: Option<JointPcgConditionRecord> = None;
    let mut previous_residual: Option<f64> = None;
    let mut best_residual = f64::INFINITY;
    let mut best_residual_cycle = 0usize;
    let mut step_inf = f64::INFINITY;
    let mut last_step: Option<AcceptedStep> = None;
    let mut window = std::collections::VecDeque::<([f64; 3], f64)>::with_capacity(RATE_WINDOW + 1);
    let mut terminal: Option<gam_problem::InnerConvergenceTerminalState> = None;
    let mut reason = Reason::CycleBudget;
    let mut saddle = false;
    let mut kkt_gradient = gradient.clone();
    // The residual target and the Jeffreys curvature at the certified mode.
    let mut certified: Option<(f64, Option<Array2<f64>>)> = None;
    let mut cycles = 0usize;

    for cycle in 0..=inner_max_cycles {
        cycles = cycle;
        // ---- the model at this iterate
        let block_constraints = collect_block_linear_constraints(family, &states, specs)?;
        let constraints = assemble_joint_linear_constraints(&block_constraints, &ranges, total_p)?;
        let lower_bounds = constraints
            .as_ref()
            .and_then(|set| extract_simple_lower_bounds(set, total_p).ok().flatten())
            .map(|bounds| bounds.lower_bounds);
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
        if !joint_hessian_source_curvature_is_finite(&source) {
            if cycle == 0 {
                joint_hessian_source_finite_check(&source)?;
            }
            reason = Reason::NonFiniteCurvature { cycle };
            break;
        }
        let ridge = stabilized_joint_solver_diagonal_ridge(
            family,
            &source,
            &ranges,
            &s_lambdas,
            JOINT_TRACE_STABILITY_RIDGE,
            options.ridge_floor,
            joint_bundle,
        );
        let diagonal = match &source {
            JointHessianSource::Dense(hessian) => hessian.diag().to_owned(),
            JointHessianSource::Operator { diagonal, .. } => diagonal.clone(),
        };
        let metric =
            joint_penalty_preconditioner_diag(&diagonal, &ranges, &s_lambdas, ridge, joint_bundle);
        // Off the conditioning gate the Jeffreys term is zero; the source shows it
        // without building the term.
        let basis = jeffreys_basis.as_ref().filter(|_| {
            !(family.joint_jeffreys_information_matches_observed_hessian()
                && jeffreys_term_skippable_for_source(&source, total_p).unwrap_or(false))
        });
        let jeffreys = match basis {
            Some(basis) => jeffreys_at(
                family,
                &states,
                specs,
                &ranges,
                basis,
                workspace.as_ref(),
                total_p,
            )?,
            None => None,
        };
        kkt_gradient = match jeffreys.as_ref() {
            Some(jeffreys) => &gradient + &jeffreys.term.gradient,
            None => gradient.clone(),
        };
        let phi_here = match (basis, phi.take()) {
            (None, _) => JointJeffreysValue::default(),
            (Some(_), Some(value)) => value,
            (Some(basis), None) => {
                custom_family_joint_jeffreys_value(family, &states, specs, &ranges, basis)?
            }
        };
        let objective = -log_likelihood + penalty.value - phi_here.phi;
        let penalty_score =
            apply_joint_block_penalty(&ranges, &s_lambdas, &beta, 0.0, joint_bundle);
        let rhs = &kkt_gradient - &penalty_score;
        let residual = exact_newton_joint_stationarity_inf_norm_from_gradient(
            &kkt_gradient,
            &states,
            specs,
            &s_lambdas,
            &block_constraints,
            lower_bounds.as_ref(),
            joint_penalty_stationarity_score(options, specs, &states).as_ref(),
        )?;
        let gradient_inf = inf_norm(&gradient);
        let stationarity_scale = gradient_inf.max(inf_norm(&penalty_score));
        let rounding_band = {
            let block_betas: Vec<&Array1<f64>> = states.iter().map(|state| &state.beta).collect();
            joint_stationarity_rounding_band(
                &s_lambdas,
                &block_betas,
                joint_bundle,
                gradient_inf,
                total_n,
            )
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
            && matches!(source, JointHessianSource::Operator { .. })
        {
            conjugate_gradient_step(
                &source,
                &ranges,
                &s_lambdas,
                joint_bundle,
                ridge,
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
                &s_lambdas,
                0.0,
                delta,
                &mut out,
                &mut scratch,
                joint_bundle,
            )?;
            Ok(out)
        };
        let model = match iterative {
            Some(newton) => {
                let floor = crate::covariance::joint_metric_resolution_floor(metric.view());
                let descent = Array1::from_shape_fn(total_p, |i| {
                    rhs[i] / positive_joint_diagonal_entry(metric[i], floor)
                });
                let cauchy = joint_cauchy_step(&rhs, &descent, &curvature_along(&descent)?);
                StepModel::Iterative { newton, cauchy }
            }
            None => {
                if let Some(constraints) = constraints.as_ref() {
                    check_linear_feasibility(&beta, constraints)?;
                }
                let mut hessian = materialize_joint_hessian_source(
                    &source,
                    total_p,
                    "joint Newton inner dense Hessian materialization",
                )?;
                add_joint_penalty_to_matrix(&mut hessian, &ranges, &s_lambdas, 0.0, joint_bundle);
                if let Some(jeffreys) = jeffreys.as_ref() {
                    hessian += &jeffreys.term.curvature;
                    hessian += &jeffreys.completion;
                }
                let model =
                    FaceModel::new(hessian, rhs.clone(), &metric, &beta, constraints.as_ref())?;
                pcg_condition = if jeffreys.is_none() {
                    JointPcgConditionRecord::from_spectrum(&model.spectrum)
                } else {
                    None
                };
                StepModel::Dense(Box::new(model))
            }
        };

        // ---- the certificate
        let mut reading = [residual, 0.0, 0.0];
        let mut targets = [residual_tol, 0.0, 0.0];
        let mut nullity = 0;
        saddle = false;
        if let StepModel::Dense(model) = &model {
            let spectrum = &model.spectrum;
            let bands = spectrum_decrement_resolution(
                spectrum,
                None,
                workspace.as_ref(),
                gradient_inf,
                total_n,
                &s_lambdas,
                &states,
                joint_bundle,
                jeffreys
                    .as_ref()
                    .map(|jeffreys| &jeffreys.term.score_rounding_band),
                joint_objective_roundoff_slack(objective, objective, resolution.measured()),
            )?;
            let decrement = spectrum.newton_decrement();
            let weak_decrement = spectrum.weakly_identified_decrement();
            nullity = spectrum
                .gamma
                .iter()
                .filter(|curvature| curvature.abs() <= spectrum.null_cutoff)
                .count();
            reading = [residual, decrement, weak_decrement];
            targets = [residual_tol, bands.identified, bands.weakly_identified];
            if residual > residual_tol
                && decrement <= bands.identified
                && weak_decrement <= bands.weakly_identified
            {
                let shrunk = returned_mode_band_shrunk_residual(
                    workspace.as_ref(),
                    &kkt_gradient,
                    &states,
                    specs,
                    options,
                    &s_lambdas,
                    joint_bundle,
                    &block_constraints,
                    lower_bounds.as_ref(),
                    jeffreys
                        .as_ref()
                        .map(|jeffreys| &jeffreys.term.score_rounding_band),
                )?;
                reading[0] = shrunk.map_or(residual, |shrunk| residual.min(shrunk));
            }
            let distance = certificate_distance(&reading, &targets);
            saddle = spectrum.has_resolvable_negative_curvature()
                && spectrum.negative_curvature_escape_is_resolvable(
                    trust_radius,
                    (inner_tol * (1.0 + objective.abs())).max(resolution.measured()),
                );
            log::debug!(
                "[joint-newton] cycle={cycle} F={objective:.9e} residual={residual:.3e}/\
                 {residual_tol:.3e} decrement={decrement:.3e}/{:.3e} weak={weak_decrement:.3e}/\
                 {:.3e} distance={distance:.3e} saddle={saddle} radius={trust_radius:.3e} \
                 step={step_inf:.3e}",
                bands.identified,
                bands.weakly_identified,
            );
            if distance <= 1.0 && !saddle {
                certified = Some((residual_tol, jeffreys.map(|jeffreys| jeffreys.term.curvature)));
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
        if window.len() > RATE_WINDOW {
            window.pop_front();
        }
        window.push_back((reading, objective));
        if window.len() > RATE_WINDOW
            && let Some((oldest, oldest_objective)) = window.front()
            && let Some(step) = last_step.as_ref()
        {
            let remaining_cycles = inner_max_cycles - cycle;
            let falling = oldest_objective - objective > resolution.measured();
            if !(falling && !convex)
                && contracts_too_slowly(oldest, &reading, &targets, remaining_cycles)
            {
                let ray = descending_ray_reading(
                    &step.from,
                    &states,
                    &step.gradient,
                    &ranges,
                    &s_lambdas,
                    specs,
                    joint_bundle,
                    total_p,
                    step.decrease,
                    inner_tol * (1.0 + objective.abs()),
                );
                let distance = certificate_distance(&reading, &targets);
                let rate = (distance / certificate_distance(oldest, &targets))
                    .powf(1.0 / RATE_WINDOW as f64);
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
                match apply_joint_feasibility_limit(family, &states, &ranges, &mut delta) {
                    Ok(JointFeasibilityLimit::BlockedByActiveFace { block })
                        if !block
                            .and_then(|index| block_constraints.get(index))
                            .is_some_and(Option::is_some) =>
                    {
                        break 'trial Refusal::Feasibility;
                    }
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
                let trial_penalty = penalty_roots.value_of_states(&trial);
                let Ok(trial_phi) = basis
                    .map(|basis| {
                        custom_family_joint_jeffreys_value(family, &trial, specs, &ranges, basis)
                    })
                    .transpose()
                else {
                    break 'trial Refusal::Likelihood;
                };
                let trial_phi_value = trial_phi.unwrap_or_default();
                let trial_offset = trial_penalty.value - trial_phi_value.phi;
                let accumulation_to = |other: f64| {
                    ObjectiveAccumulation::between_endpoints(
                        total_n,
                        penalty_entries,
                        [objective, other],
                        [penalty.magnitude, trial_penalty.magnitude],
                        [phi_here.roundoff, trial_phi_value.roundoff],
                    )
                };
                let early_exit_slack =
                    joint_objective_roundoff_slack(objective, objective, resolution.measured())
                        .max(accumulation_to(objective).roundoff_ceiling());
                let evaluated = match fused_first_attempt_log_likelihood(
                    family,
                    options,
                    specs,
                    &trial,
                    attempt,
                    use_workspace,
                ) {
                    Ok(Some((value, workspace))) => Ok((value, Some(workspace))),
                    Ok(None) => joint_line_search_log_likelihood(
                        family,
                        &coefficient_line_search_options(
                            options,
                            objective + early_exit_slack - trial_offset,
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
                let trial_objective = -trial_log_likelihood + trial_offset;
                let actual = objective - trial_objective;
                let accumulation = accumulation_to(trial_objective);
                resolution.observe(step_norm, actual, predicted, accumulation);
                let ceiling = accumulation.roundoff_ceiling();
                let update = update_joint_trust_region_radius(
                    trust_radius,
                    step_norm,
                    actual,
                    predicted,
                    if convex {
                        joint_quadratic_reduction_along_ray(&rhs, &curvature, &delta)
                    } else {
                        predicted
                    },
                    0.0,
                    resolution.measured(),
                    ceiling,
                    true,
                );
                let slack = joint_objective_roundoff_slack(
                    objective,
                    trial_objective,
                    resolution.measured(),
                )
                .max(2.0 * joint_objective_evaluation_band(resolution.measured(), ceiling));
                if !(update.accepted && trial_objective <= objective + slack) {
                    break 'trial Refusal::Objective;
                }
                trust_radius = update.radius;
                step_inf = inf_norm(&delta);
                break 'attempts Some((
                    trial,
                    trial_workspace,
                    trial_penalty,
                    trial_phi,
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
        let Some((trial, trial_workspace, trial_penalty, trial_phi, decrease)) = accepted else {
            if resolution_rose {
                hessian_source = Some(source);
                phi = basis.map(|_| phi_here);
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
        phi = trial_phi;
        let (value, loaded_gradient, loaded_eval, loaded_workspace) =
            load_joint_gradient_evaluation(
                family,
                specs,
                options,
                &states,
                use_workspace,
                trial_workspace,
            )?;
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
    let active_sets = match assemble_joint_linear_constraints(&block_constraints, &ranges, total_p)?
    {
        Some(constraints) => scatter_joint_active_set(
            &canonical_accepted_active_rows(&constraints, &flatten_state_betas(&states, specs))?,
            &block_constraints,
        ),
        None => vec![None; specs.len()],
    };
    let active_constraints = assemble_active_constraint_block(
        &block_constraints,
        &crate::blockwise_solve::widen_active_sets_to_tight_face(
            &block_constraints,
            &states,
            &active_sets,
        )?,
        &ranges,
        total_p,
    )
    .map(Arc::new);
    let joint_score = joint_penalty_stationarity_score(options, specs, &states);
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
    let (mut block_logdet_h, mut block_logdet_s, mut kkt_residual) = (None, None, None);
    let mut terminal_carrying_block = None;
    if let Some((residual_tol, jeffreys_curvature)) = certified {
        if product.requires_laplace_artifacts() {
            let (h, s) = blockwise_logdet_terms_with_workspace(
                family,
                specs,
                &mut states,
                block_log_lambdas,
                options,
                workspace.clone(),
                jeffreys_curvature.as_ref(),
                active_constraints.as_deref(),
            )?;
            (block_logdet_h, block_logdet_s) = (Some(h), Some(s));
        }
        let active_rows: usize = active_sets.iter().flatten().map(Vec::len).sum();
        kkt_residual = Some(
            exact_newton_joint_kkt_residual_for_ift(
                &kkt_gradient,
                specs,
                &states,
                &s_lambdas,
                &block_constraints,
                joint_score.as_ref(),
            )?
            .with_metadata(residual_tol, total_p.saturating_sub(active_rows)),
        );
    } else {
        let projected = exact_newton_joint_projected_stationarity_vector_from_gradient(
            &kkt_gradient,
            &states,
            specs,
            &s_lambdas,
            &block_constraints,
            joint_score.as_ref(),
        )?;
        terminal_carrying_block = ranges
            .iter()
            .map(|&(start, end)| {
                projected
                    .slice(s![start..end])
                    .iter()
                    .fold(0.0_f64, |acc, value| acc.max(value.abs()))
            })
            .zip(specs)
            .max_by(|(left, _), (right, _)| left.total_cmp(right))
            .map(|(_, spec)| spec.name.clone());
    }
    Ok(BlockwiseInnerResult {
        cone_normalizer: None,
        solved_inner_tol: inner_tol,
        terminal_likelihood_score: Some(TerminalLikelihoodScore {
            beta: TerminalLikelihoodScore::joint_beta(&states),
            score: gradient,
        }),
        block_states: states,
        terminal_working_sets: eval.map(|eval| eval.blockworking_sets),
        active_sets: normalize_active_sets(active_sets),
        log_likelihood,
        penalty_value: penalty.value,
        cycles,
        converged,
        terminal_convergence_state: terminal,
        block_logdet_h,
        block_logdet_s,
        s_lambdas,
        joint_workspace: workspace,
        terminal_carrying_block,
        kkt_residual,
        active_constraints,
        objective_state,
    })
}
