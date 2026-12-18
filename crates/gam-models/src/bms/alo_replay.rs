//! The family of a saved Bernoulli marginal-slope fit on the rows it was fitted to, and those rows
//! for leave-one-out.

use std::sync::Arc;

use super::family::BernoulliMarginalSlopeFamily;
use super::hessian_paths::{block_slices, primary_slices};
use super::residual_repair::ResidualBlockRuntime;
use super::residual_repair_kernel::{ResidualDriveKernel, residual_row_geometry};
use super::LatentMeasureKind;
use crate::inference::predict_io::{BernoulliMarginalSlopePredictor, PredictInput};
use gam_problem::{EstimationError, ParameterBlockState};
use gam_solve::inference::alo::{AloRowGeometry, AloRowProgram};
use ndarray::{Array1, Array2};

impl BernoulliMarginalSlopePredictor {
    /// The fitted family on the rows of the fit, and its blocks at the fitted coefficients.
    ///
    /// Its rows have the likelihood of the fit. A Jeffreys prior belongs to the fit as a whole and
    /// is not armed here.
    pub(super) fn family_at_fit(
        &self,
        input: &PredictInput,
        response: &Array1<f64>,
        prior_weights: &Array1<f64>,
    ) -> Result<(BernoulliMarginalSlopeFamily, Vec<ParameterBlockState>), EstimationError> {
        let z = self.prediction_latent_z(input)?;
        let (marginal_eta, slope) = self.anchored_primaries(input, &self.theta())?;
        let n = z.len();
        if n == 0 || response.len() != n || prior_weights.len() != n {
            return Err(EstimationError::InvalidInput(format!(
                "a saved marginal-slope model on {n} rows got {} responses and {} prior weights",
                response.len(),
                prior_weights.len(),
            )));
        }
        for row in 0..n {
            let (y, weight) = (response[row], prior_weights[row]);
            let primaries = [marginal_eta[row], slope[row], z[row]];
            if (y != 0.0 && y != 1.0)
                || !(weight.is_finite() && weight >= 0.0)
                || primaries.iter().any(|value| !value.is_finite())
            {
                return Err(EstimationError::InvalidInput(format!(
                    "row {row} of a saved marginal-slope model needs a response of 0 or 1, a \
                     finite prior weight that is not negative, and a finite marginal index, slope \
                     and score; it has {y}, {weight} and {primaries:?}"
                )));
            }
        }
        let residual = match self.residual_repair.as_ref() {
            None => None,
            Some(geometry) => {
                let features = self.residual_feature_view(input, geometry)?.to_owned();
                let span = self.conditioning_span(input)?;
                ResidualBlockRuntime::from_geometry(geometry.clone(), features, span)
                    .map(|runtime| Some(Arc::new(runtime)))
                    .map_err(EstimationError::InvalidInput)?
            }
        };
        let latent_measure = match &self.latent_measure {
            // The rule that rebuilds a survival model's local law too (gam#2929), so neither can
            // weigh a row's grids otherwise than the fit did.
            LatentMeasureKind::LocalEmpirical { centers, .. } => self
                .latent_measure
                .with_rebuilt_training_mixtures(self.local_conditioning(input, centers)?)
                .map_err(EstimationError::InvalidInput)?,
            shared => shared.clone(),
        };
        let family = BernoulliMarginalSlopeFamily {
            jeffreys_armed: false,
            residual,
            search: None,
            y: Arc::new(response.clone()),
            weights: Arc::new(prior_weights.clone()),
            z: Arc::new(z),
            latent_measure,
            gaussian_frailty_sd: self.gaussian_frailty_sd,
            base_link: self.base_link.clone(),
            marginal_design: input.design.clone(),
            slope_design: Self::slope_design(input)?.clone(),
            score_warp: self.score_warp_runtime.clone(),
            link_dev: self.link_deviation_runtime.clone(),
            intercept_warm_starts: None,
            outer_start_levels: None,
        };
        let mut blocks = vec![
            ParameterBlockState { beta: self.beta_marginal.clone(), eta: marginal_eta },
            ParameterBlockState { beta: self.beta_slope.clone(), eta: slope },
        ];
        // A row reads the coefficients of the other blocks themselves; their eta is only a shape.
        let others = [&self.beta_residual, &self.beta_score_warp, &self.beta_link_dev];
        blocks.extend(others.into_iter().flatten().map(|beta| ParameterBlockState {
            beta: beta.clone(),
            eta: Array1::zeros(n),
        }));
        family
            .validate_exact_block_state_shapes(&blocks)
            .map_err(EstimationError::InvalidInput)?;
        Ok((family, blocks))
    }

    /// Each row's likelihood in its own coordinates `[marginal index, slope, coefficients of the
    /// residual repair block (gam#2924), of the score warp, of the link deviation]`, by the row
    /// program the fit was optimized with.
    pub fn saved_alo_replay(
        &self,
        input: &PredictInput,
        response: &Array1<f64>,
        prior_weights: &Array1<f64>,
    ) -> Result<AloRowProgram, EstimationError> {
        let (family, block_states) = self.family_at_fit(input, response, prior_weights)?;
        let primary = primary_slices(&block_slices(&family));
        let coefficients: Vec<f64> =
            block_states[2..].iter().flat_map(|state| state.beta.iter().copied()).collect();
        let (marginal_eta, slope) = (block_states[0].eta.clone(), block_states[1].eta.clone());
        type RowDerivatives = (f64, Array1<f64>, Array2<f64>);
        let geometry = move |row: usize, derivatives: RowDerivatives| {
            let (nll, nll_score, observed_hessian) = derivatives;
            if !nll.is_finite() {
                return Err(format!(
                    "saved marginal-slope row {row} has negative log-likelihood {nll}"
                ));
            }
            let indices = [marginal_eta[row], slope[row]];
            Ok(AloRowGeometry {
                nll_score,
                observed_hessian,
                coordinate_values: indices.iter().chain(&coefficients).copied().collect(),
            })
        };
        let row: AloRowProgram = if family.residual.is_some() {
            // gam#2924: pulled back from the five-primary residual kernel with the curvature of its
            // quadratic primary.
            let kernel = ResidualDriveKernel::new(family, block_states)
                .map_err(EstimationError::InvalidInput)?;
            Box::new(move |row| geometry(row, residual_row_geometry(&kernel, row)?))
        } else {
            Box::new(move |row| {
                let context = family.build_row_exact_context(row, &block_states)?;
                let derivatives = family
                    .compute_row_primary_gradient_hessian(row, &block_states, &primary, &context)?;
                geometry(row, derivatives)
            })
        };
        Ok(row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bms::{DeviationRuntime, EmpiricalZGrid};
    use crate::inference::model::SavedLatentZNormalization;
    use gam_math::probability::normal_cdf;
    use gam_problem::{InverseLink, StandardLink};
    use ndarray::array;

    fn assert_close(label: &str, actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{label}: actual={actual:.16e}, expected={expected:.16e}, tolerance={tolerance:.3e}"
        );
    }

    fn independent_empirical_score_warp_nll(point: [f64; 3]) -> f64 {
        let [marginal_eta, slope, score_beta] = point;
        let nodes = [-0.8_f64, 0.9_f64];
        let grid_weights = [0.35_f64, 0.65_f64];
        let target = normal_cdf(marginal_eta);
        let calibration = |intercept: f64| {
            nodes
                .iter()
                .zip(grid_weights.iter())
                .map(|(&z, &weight)| weight * normal_cdf(intercept + slope * (z + score_beta * z)))
                .sum::<f64>()
                - target
        };
        let mut lower = -40.0_f64;
        let mut upper = 40.0_f64;
        assert!(calibration(lower) < 0.0 && calibration(upper) > 0.0);
        for _iteration in 0..180 {
            let midpoint = 0.5 * (lower + upper);
            if calibration(midpoint) < 0.0 {
                lower = midpoint;
            } else {
                upper = midpoint;
            }
        }
        let intercept = 0.5 * (lower + upper);
        let observed_z = 0.25_f64;
        let observed_eta = intercept + slope * (observed_z + score_beta * observed_z);
        -1.3 * normal_cdf(observed_eta).ln()
    }

    #[test]
    fn empirical_flex_saved_alo_matches_independent_resolved_likelihood_oracle() {
        let marginal_eta = 0.2_f64;
        let slope = -0.35_f64;
        let score_beta = 0.12_f64;
        // One cubic that is h(z) = z on the entire empirical and observed support. The
        // independent oracle above uses the global expression and never calls this runtime.
        let score_runtime = DeviationRuntime::from_tables(
            vec![-2.0, 2.0],
            0.0,
            [-2.0, 1.0, 0.0, 0.0].map(|entry| Array2::from_elem((1, 1), entry)).to_vec(),
        )
        .expect("the identity as a deviation");
        let law = EmpiricalZGrid::new(vec![-0.8, 0.9], vec![0.35, 0.65], "two atoms");
        let predictor = BernoulliMarginalSlopePredictor {
            beta_marginal: array![marginal_eta],
            beta_slope: array![slope],
            beta_score_warp: Some(array![score_beta]),
            beta_link_dev: None,
            base_link: InverseLink::Standard(StandardLink::Probit),
            z_column: "z".to_string(),
            latent_z_normalization: SavedLatentZNormalization { mean: 0.0, sd: 1.0 },
            latent_measure: LatentMeasureKind::GlobalEmpirical { grid: law.expect("a law") },
            prepared_law: Default::default(),
            baseline_marginal: 0.0,
            baseline_slope: 0.0,
            score_warp_runtime: Some(score_runtime),
            link_deviation_runtime: None,
            gaussian_frailty_sd: None,
            latent_z_conditional_calibration: None,
            residual_repair: None,
            beta_residual: None,
        };
        let input = PredictInput {
            design: array![[1.0]].into(),
            offset: array![0.0],
            design_noise: Some(array![[1.0]].into()),
            offset_noise: None,
            auxiliary_scalar: Some(array![0.25]),
            auxiliary_matrix: None,
        };
        let replay = predictor
            .saved_alo_replay(&input, &array![1.0], &array![1.3])
            .expect("saved empirical-flex row must replay");
        let row = replay(0).expect("row 0");
        assert_eq!(
            row.coordinate_values.to_vec(),
            vec![marginal_eta, slope, score_beta]
        );

        let point = [marginal_eta, slope, score_beta];
        let gradient_step = 2.0e-5_f64;
        for axis in 0..3 {
            let mut plus = point;
            let mut minus = point;
            plus[axis] += gradient_step;
            minus[axis] -= gradient_step;
            let expected = (independent_empirical_score_warp_nll(plus)
                - independent_empirical_score_warp_nll(minus))
                / (2.0 * gradient_step);
            assert_close(
                &format!("empirical-flex score[{axis}]"),
                row.nll_score[axis],
                expected,
                3.0e-7,
            );
        }

        let hessian_step = 3.0e-4_f64;
        let center = independent_empirical_score_warp_nll(point);
        for first in 0..3 {
            for second in first..3 {
                let expected = if first == second {
                    let mut plus = point;
                    let mut minus = point;
                    plus[first] += hessian_step;
                    minus[first] -= hessian_step;
                    (independent_empirical_score_warp_nll(plus) - 2.0 * center
                        + independent_empirical_score_warp_nll(minus))
                        / hessian_step.powi(2)
                } else {
                    let mut plus_plus = point;
                    let mut plus_minus = point;
                    let mut minus_plus = point;
                    let mut minus_minus = point;
                    plus_plus[first] += hessian_step;
                    plus_plus[second] += hessian_step;
                    plus_minus[first] += hessian_step;
                    plus_minus[second] -= hessian_step;
                    minus_plus[first] -= hessian_step;
                    minus_plus[second] += hessian_step;
                    minus_minus[first] -= hessian_step;
                    minus_minus[second] -= hessian_step;
                    (independent_empirical_score_warp_nll(plus_plus)
                        - independent_empirical_score_warp_nll(plus_minus)
                        - independent_empirical_score_warp_nll(minus_plus)
                        + independent_empirical_score_warp_nll(minus_minus))
                        / (4.0 * hessian_step.powi(2))
                };
                assert_close(
                    &format!("empirical-flex Hessian[{first},{second}]"),
                    row.observed_hessian[[first, second]],
                    expected,
                    4.0e-5,
                );
                assert_close(
                    &format!("empirical-flex symmetry[{second},{first}]"),
                    row.observed_hessian[[second, first]],
                    expected,
                    4.0e-5,
                );
            }
        }
        let score_meat = row.nll_score[0] * row.nll_score[0];
        assert!(
            (row.observed_hessian[[0, 0]] - score_meat).abs() > 1.0e-3,
            "observed Hessian W and empirical score meat C must remain separate"
        );
    }
}
