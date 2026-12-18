//! The posterior of a fit averaged over the places at which one direction of it is held.
//!
//! Where a likelihood stays finite while its coefficients run away, it has no best fit, although
//! the posterior is proper: the volume the coefficients can take shrinks along the way. A
//! [`gam_problem::HeldDirection`] holds such a fit at a place `c` with `h_c(β) = ½τ(vᵀβ − c)²`.
//! Where the places have weights with `∫ e^{−h_c(β)} w(c) dc = 1` for every `β`, the posterior is
//! the average of the held ones, and its integral, its mean and its covariance come from theirs.
//! Each held fit has an ordinary mode. The caller chooses the places and knows their shares; here
//! they become the one point a fit is assembled from.

use super::*;

/// The mode with the direction held at one place, and its share of the average.
pub struct HeldMode {
    pub share: f64,
    /// The options that hold the direction there.
    pub options: BlockwiseFitOptions,
    pub solved: CustomFamilyJointHyperOwnedResult,
}

/// The mean and the covariance of the coefficients under the law at one mode, which `options` solved.
fn law_at<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    mode: &CustomFamilyOwnedMode,
) -> Result<(Array1<f64>, Array2<f64>), CustomFamilyError> {
    let options = BlockwiseFitOptions { compute_covariance: true, ..options.clone() };
    let law = compute_joint_posterior(family, specs, &mode.inner, &options)?;
    let covariance = law.covariance_conditional.ok_or_else(|| {
        let declined = law
            .geometry
            .constrained_posterior
            .as_ref()
            .and_then(|geometry| geometry.decline())
            .map_or_else(|| "no reason was given".to_string(), |decline| decline.summary());
        CustomFamilyError::Optimization {
            context: "the law at one mode of an average",
            reason: format!("it has no covariance: {declined}"),
        }
    })?;
    let mean = law
        .reported_beta
        .unwrap_or_else(|| flatten_state_betas(&mode.inner.block_states, specs));
    Ok((mean, covariance))
}

/// The mean and the standard deviation of `vᵀβ`, with `v` the `direction`, under the law at `mode`,
/// which `options` solved.
pub fn extent_along<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    mode: &CustomFamilyJointHyperModeSelection,
    direction: &Array1<f64>,
) -> Result<[f64; 2], CustomFamilyError> {
    let (mean, covariance) = law_at(family, specs, options, &mode.mode)?;
    Ok([direction.dot(&mean), direction.dot(&covariance.dot(direction)).sqrt()])
}

/// The average of `places` as one normal law with its mean and covariance, which the fit's
/// assembly cuts at the family's bounds like every other law. `specs` and the `joint` penalties
/// hold no direction, and `objective` is the criterion the fit reports. The shares add up to one.
///
/// The published coefficients are a mean and not a mode, so nothing is stationary at them but the
/// law itself. Its precision is `C⁻¹`, and what the penalties do not account for is the data's.
pub fn average_of_held_modes<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    joint: Option<&gam_problem::JointPenaltyBundle>,
    places: Vec<HeldMode>,
    objective: f64,
) -> Result<CustomFamilyOwnedMode, CustomFamilyError> {
    let context = "the average over the places of a held direction";
    let failed = |reason: String| CustomFamilyError::Optimization { context, reason };
    let penalty_counts = validate_blockspecs(specs)?;
    let rho = flatten_log_lambdas(specs);
    let ranges = block_param_ranges(specs);
    let width = ranges.last().map_or(0, |(_, end)| *end);

    let mut laws = Vec::with_capacity(places.len());
    for place in &places {
        let owned = &place.solved.mode;
        if !same_bits(&owned.rho, &rho) {
            return Err(CustomFamilyError::InvalidInput {
                context,
                reason: "a place was solved at other smoothing strengths".to_string(),
            });
        }
        laws.push(law_at(family, specs, &place.options, owned)?);
    }
    let mut mean = Array1::<f64>::zeros(width);
    for (place, (at, _)) in places.iter().zip(&laws) {
        mean.scaled_add(place.share, at);
    }
    let mut covariance = Array2::<f64>::zeros((width, width));
    for (place, (at, within)) in places.iter().zip(&laws) {
        covariance.scaled_add(place.share, within);
        let away = at - &mean;
        for (mut row, &part) in covariance.rows_mut().into_iter().zip(&away) {
            row.scaled_add(place.share * part, &away);
        }
    }
    symmetrize_in_place(&mut covariance);
    let precision = spd_covariance_from_precision(&covariance, "covariance of the average")?;
    let psi_scores = averaged_psi_scores(&places, &laws, &mean, &precision, rho.len());

    let cycles: usize = places.iter().map(|place| place.solved.mode.inner.cycles).sum();
    let CustomFamilyOwnedMode { hyper_values, mut inner, .. } = places
        .into_iter()
        .max_by(|left, right| left.share.total_cmp(&right.share))
        .ok_or_else(|| failed("it has no places".to_string()))?
        .solved
        .mode;
    set_states_from_flat_beta(&mut inner.block_states, specs, &mean)?;
    refresh_all_block_etas(family, specs, &mut inner.block_states)?;
    let log_likelihood = family.log_likelihood_only(&inner.block_states).map_err(failed)?;
    let penalties = BlockPenaltyRoots::new(specs, &split_log_lambdas(&rho, &penalty_counts)?, joint)?;
    let penalty = penalties.value(&inner.block_states);
    let mut of_the_penalties = Array2::<f64>::zeros((width, width));
    add_joint_penalty_to_matrix(&mut of_the_penalties, &ranges, penalties.s_lambdas(), joint);
    let mode_objective = PenalizedObjective::new(
        log_likelihood,
        joint_observation_count(&inner.block_states),
        &penalty,
        JointJeffreysValue::default(),
    );
    Ok(CustomFamilyOwnedMode {
        objective,
        rho,
        hyper_values,
        inner: BlockwiseInnerResult {
            gradient: Array1::zeros(width),
            curvature: Some(CertifiedCurvature {
                likelihood: precision - of_the_penalties,
                jeffreys: None,
            }),
            jeffreys: None,
            log_likelihood,
            penalty_value: penalty.value,
            objective: mode_objective,
            cycles,
            penalties,
            joint_workspace: None,
            kkt_residual: None,
            active_constraints: None,
            cone_normalizer: None,
            is_average: true,
            ..inner
        },
        psi_scores,
    })
}

/// The scores `g_j` with `∂b/∂ψ_j = −C·g_j` for the average's mean `b` and covariance `C`.
///
/// A place's mean moves by `−C_c·g_{c,j}`, and its share by the share times `E[V′_j] − V′_{c,j}`.
/// So `∂b/∂ψ_j = −Σ_c w_c (C_c·g_{c,j} + (b_c − b)·V′_{c,j})`. `None` where a place recorded no
/// scores.
fn averaged_psi_scores(
    places: &[HeldMode],
    laws: &[(Array1<f64>, Array2<f64>)],
    mean: &Array1<f64>,
    precision: &Array2<f64>,
    strengths: usize,
) -> Option<Array2<f64>> {
    let mut moved: Option<Array2<f64>> = None;
    for (place, (at, within)) in places.iter().zip(laws) {
        let scores = place.solved.mode.psi_scores.as_ref()?;
        let slopes = place.solved.result.gradient.slice(s![strengths..]);
        let away = at - mean;
        let moved = moved.get_or_insert_with(|| Array2::zeros(scores.dim()));
        moved.scaled_add(place.share, &within.dot(scores));
        for (mut column, &slope) in moved.columns_mut().into_iter().zip(&slopes) {
            column.scaled_add(place.share * slope, &away);
        }
    }
    moved.map(|moved| precision.dot(&moved))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{certified_mode, exact_newton_block};
    use gam_problem::test_support::spec_from_dense;
    use ndarray::array;

    /// `ℓ = −½‖β − m‖²` with the centre `m`.
    #[derive(Clone)]
    struct Normal(Array1<f64>);

    impl CustomFamily for Normal {
        fn evaluate(&self, states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
            let residual = &self.0 - &states[0].beta;
            Ok(FamilyEvaluation {
                log_likelihood: -0.5 * residual.dot(&residual),
                blockworking_sets: vec![exact_newton_block(residual, Array2::eye(2))],
            })
        }
    }

    fn inverse(matrix: &Array2<f64>) -> Array2<f64> {
        let [a, b, c, d] = [[0, 0], [0, 1], [1, 0], [1, 1]].map(|at| matrix[at]);
        array![[d, -b], [-c, a]] / (a * d - b * c)
    }

    /// Over an even line of places the holds `e^{−½τ(vᵀβ − c)²}` add up to one constant for every
    /// `β`, so the average of the held normal fits is the free one: its mean, its curvature, and
    /// its answer to a centre that moves.
    #[test]
    fn the_average_of_held_normal_fits_is_the_free_fit() {
        let centre = array![1.3, -0.4];
        let family = Normal(centre.clone());
        let penalty = array![[1.0, -3.0], [-3.0, 9.0]];
        let specs = [ParameterBlockSpec {
            penalties: vec![PenaltyMatrix::Dense(penalty.clone())],
            nullspace_dims: vec![1],
            initial_log_lambdas: array![0.0],
            ..spec_from_dense("normal", Array2::eye(2))
        }];
        let free = Array2::<f64>::eye(2) + &penalty;
        let mean = inverse(&free).dot(&centre);
        let direction = array![0.6, 0.8];
        let strength = 50.0;
        // The centre moves along `a`, so `∂_ψ∇F = −a`.
        let a = array![0.7, -1.1];
        let spread = (direction.dot(&inverse(&free).dot(&direction)) + 1.0 / strength).sqrt();

        let mut places: Vec<HeldMode> = (-40..=40)
            .map(|step| {
                let place = direction.dot(&mean) + 0.25 * spread * f64::from(step);
                let mut precision = free.clone();
                for ((row, column), value) in precision.indexed_iter_mut() {
                    *value += strength * direction[row] * direction[column];
                }
                let beta = inverse(&precision).dot(&(&centre + &(&direction * (strength * place))));
                let away = &beta - &centre;
                let objective = 0.5 * away.dot(&away)
                    + 0.5 * beta.dot(&penalty.dot(&beta))
                    + 0.5 * strength * (direction.dot(&beta) - place).powi(2);
                let hold = gam_problem::HeldDirection {
                    direction: direction.clone(),
                    strength,
                    place,
                };
                let bundle = gam_problem::JointPenaltyBundle::new(Arc::new(Vec::new()), Vec::new(), 2)
                    .and_then(|bundle| bundle.holding(hold))
                    .expect("a held direction");
                let rho = array![0.0];
                let inner = certified_mode(
                    vec![ParameterBlockState { eta: beta.clone(), beta }],
                    BlockPenaltyRoots::new(&specs, std::slice::from_ref(&rho), Some(&bundle))
                        .expect("the penalty's root"),
                    Array2::eye(2),
                    Array1::zeros(2),
                );
                let options = BlockwiseFitOptions {
                    joint_penalties: Some(Arc::new(bundle)),
                    ..BlockwiseFitOptions::default()
                };
                let solved = CustomFamilyJointHyperOwnedResult {
                    result: CustomFamilyJointHyperResult {
                        objective,
                        gradient: array![0.0, -a.dot(&away)],
                        outer_hessian: None,
                        hyper_values: array![0.0],
                        warm_start: CustomFamilyWarmStart {
                            inner: constrained_warm_start_from_inner(&rho, &inner),
                        },
                        inner_converged: true,
                    },
                    mode: CustomFamilyOwnedMode {
                        objective,
                        rho,
                        hyper_values: array![0.0],
                        inner,
                        psi_scores: Some(array![[-a[0]], [-a[1]]]),
                    },
                };
                HeldMode { share: (-objective).exp(), options, solved }
            })
            .collect();
        let total: f64 = places.iter().map(|place| place.share).sum();
        places.iter_mut().for_each(|place| place.share /= total);

        let average = average_of_held_modes(&family, &specs, None, places, 0.25).expect("the average");
        let near = |found: &Array2<f64>, exact: &Array2<f64>, what: &str| {
            for (found, exact) in found.iter().zip(exact) {
                assert!((found - exact).abs() < 1e-9, "{what}: {found}, exactly {exact}");
            }
        };
        let as_column = |vector: &Array1<f64>| vector.clone().insert_axis(ndarray::Axis(1));
        near(&as_column(&average.inner.block_states[0].beta), &as_column(&mean), "mean");
        let curvature = average.inner.certified_curvature().expect("a curvature");
        near(&curvature.likelihood, &Array2::eye(2), "curvature of the data");
        near(&average.psi_scores.expect("scores"), &array![[-a[0]], [-a[1]]], "score");
        assert_eq!(average.objective, 0.25);
        assert!(average.inner.is_average);
    }
}
