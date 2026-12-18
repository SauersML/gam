//! A generalized additive model of one coefficient block, behind an optional fitted link warp.

use crate::predict::PredictInput;
use crate::predict::linear_block::LinearBlock;
use crate::predict::observation::MeanMoments;
use crate::predict::predictor::{EtaPosterior, Predictor, add_to, law_moments};
use gam_models::family_runtime::{
    ResolvedFamilyStrategy, strategy_for_spec, strategy_from_fit,
};
use gam_models::inference::model::SavedLinkWiggleRuntime;
use gam_problem::{BlockRole, EstimationError, InverseLink, LikelihoodSpec};
use gam_solve::mixture_link::{
    beta_logistic_inverse_link_jetwith_param_partials, mixture_inverse_link_jetwith_rho_partials_into,
};
use gam_solve::model_types::{FittedLinkState, UnifiedFitResult};
use ndarray::{Array1, Array2, array};
use std::ops::Range;

#[derive(Clone)]
pub(crate) struct StandardPredictor {
    beta: Array1<f64>,
    warp: Option<SavedLinkWiggleRuntime>,
    law: ResolvedFamilyStrategy,
    /// The covariance of an adaptive link's own fitted parameters.
    link_covariance: Option<Array2<f64>>,
}

impl StandardPredictor {
    pub(crate) fn new(
        fit: &UnifiedFitResult,
        family: &LikelihoodSpec,
        warp: Option<SavedLinkWiggleRuntime>,
    ) -> Result<Self, EstimationError> {
        let block = match (&warp, fit.blocks.as_slice()) {
            (Some(_), _) => fit.block_by_role(BlockRole::Mean),
            (None, [block]) if block.role != BlockRole::LinkWiggle => Some(block),
            (None, _) => None,
        };
        let block = block.ok_or_else(|| {
            EstimationError::InvalidInput(format!(
                "a standard predictor {} a link warp reads one mean block; the fit has the blocks \
                 {:?}",
                if warp.is_some() { "with" } else { "without" },
                fit.blocks.iter().map(|block| block.role).collect::<Vec<_>>()
            ))
        })?;
        let link_covariance = match fit.fitted_link_state(family)? {
            FittedLinkState::BetaLogistic { covariance, .. }
            | FittedLinkState::Mixture { covariance, .. } => covariance,
            FittedLinkState::Standard(_) | FittedLinkState::LatentCLogLog { .. } => None,
        };
        Ok(Self {
            beta: block.beta.clone(),
            warp,
            law: strategy_from_fit(family, fit)?,
            link_covariance,
        })
    }

    pub(crate) fn from_coefficients(beta: Array1<f64>, family: LikelihoodSpec) -> Self {
        Self {
            beta,
            warp: None,
            law: strategy_for_spec(&family),
            link_covariance: None,
        }
    }

    fn mean<'a>(&'a self, input: &'a PredictInput) -> LinearBlock<'a> {
        LinearBlock {
            design: &input.design,
            offset: &input.offset,
            beta: &self.beta,
            warp: self.warp.as_ref(),
        }
    }
}

/// `∂g⁻¹(η)/∂θ` in the fitted parameters `θ` of an adaptive link.
fn link_parameter_gradient(link: &InverseLink, eta: f64) -> Result<Array1<f64>, EstimationError> {
    Ok(match link {
        InverseLink::BetaLogistic(state) => {
            let jets = beta_logistic_inverse_link_jetwith_param_partials(eta, state);
            array![jets.djet_depsilon.mu, jets.djet_dlog_delta.mu]
        }
        InverseLink::Mixture(state) => {
            let zero = gam_solve::mixture_link::InverseLinkJet {
                mu: 0.0,
                d1: 0.0,
                d2: 0.0,
                d3: 0.0,
            };
            let mut partials = vec![zero; state.rho.len()];
            mixture_inverse_link_jetwith_rho_partials_into(state, eta, &mut partials);
            partials.iter().map(|jet| jet.mu).collect()
        }
        InverseLink::Standard(_) | InverseLink::LatentCLogLog(_) => Array1::zeros(0),
    })
}

impl Predictor for StandardPredictor {
    fn law(&self) -> ResolvedFamilyStrategy {
        self.law.clone()
    }

    fn coefficients(&self) -> usize {
        self.beta.len() + self.warp.as_ref().map_or(0, |warp| warp.beta.len())
    }

    fn moved(&self, shift: &Array1<f64>) -> Box<dyn Predictor> {
        let mut moved = self.clone();
        add_to(moved.beta.iter_mut().chain(moved.warp.iter_mut().flat_map(|warp| &mut warp.beta)), shift);
        Box::new(moved)
    }

    fn linear_predictor(&self, input: &PredictInput) -> Result<Array1<f64>, EstimationError> {
        self.mean(input).linear_predictor()
    }

    fn gradient(
        &self,
        input: &PredictInput,
        rows: Range<usize>,
    ) -> Result<Array2<f64>, EstimationError> {
        self.mean(input).gradient(rows, self.coefficients())
    }

    /// The link's own parameters are fitted beside the coefficients, and their variance reaches `μ`
    /// at first order.
    fn posterior_moments(
        &self,
        posterior: &EtaPosterior<'_>,
    ) -> Result<MeanMoments, EstimationError> {
        let mut moments = law_moments(&self.law, posterior)?;
        if let Some(covariance) = &self.link_covariance {
            let link = &self.law.spec.link;
            for (variance, &eta) in moments.variance.iter_mut().zip(posterior.eta) {
                let gradient = link_parameter_gradient(link, eta)?;
                if covariance.dim() != (gradient.len(), gradient.len()) {
                    return Err(EstimationError::InvalidInput(format!(
                        "the covariance of {} fitted link parameters is {:?}",
                        gradient.len(),
                        covariance.dim()
                    )));
                }
                *variance += gradient.dot(&covariance.dot(&gradient));
            }
        }
        Ok(moments)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::predict::linalg::PredictionCovarianceBackend;
    use crate::predict::test_support::{input_of, mean_fit};
    use gam_problem::{BetaLogisticState, ResponseFamily, StandardLink};

    #[test]
    fn the_plugin_mean_is_the_inverse_link_of_the_linear_predictor() {
        let beta = array![1.0, -0.5];
        let input = input_of(array![[1.0, 0.3], [1.0, -0.2]], array![0.1, -0.2]);
        let eta = [0.95, 0.9];
        let cases: [(ResponseFamily, StandardLink, fn(f64) -> f64); 3] = [
            (ResponseFamily::Gaussian, StandardLink::Identity, |eta| eta),
            (ResponseFamily::Poisson, StandardLink::Log, f64::exp),
            (ResponseFamily::Binomial, StandardLink::Logit, |eta| 1.0 / (1.0 + (-eta).exp())),
        ];
        for (response, link, mean) in cases {
            let family = LikelihoodSpec::new(response, InverseLink::Standard(link));
            let found = StandardPredictor::from_coefficients(beta.clone(), family)
                .predict_plugin_response(&input)
                .expect("a prediction");
            for row in 0..2 {
                assert!((found.eta[row] - eta[row]).abs() < 1e-15);
                assert!((found.mean[row] - mean(eta[row])).abs() < 1e-15);
            }
        }
    }

    /// With certain coefficients the variance of `μ` is that of the link's own fitted parameters,
    /// `∇μ·C·∇μᵀ`, here against a difference quotient of the inverse link.
    #[test]
    fn the_fitted_parameters_of_an_adaptive_link_reach_the_mean() {
        let (raw, covariance) = ([0.3, -0.2], array![[0.02, 0.005], [0.005, 0.03]]);
        let state = |[epsilon, log_delta]: [f64; 2]| BetaLogisticState::at(epsilon, log_delta);
        let family = |raw: [f64; 2]| {
            LikelihoodSpec::new(ResponseFamily::Binomial, InverseLink::BetaLogistic(state(raw)))
        };
        let fitted = family(raw);
        let mut fit = mean_fit(array![0.4], array![[0.0]]);
        fit.fitted_link = FittedLinkState::BetaLogistic {
            state: state(raw),
            covariance: Some(covariance.clone()),
        };
        let predictor = StandardPredictor::new(&fit, &fitted, None).expect("a predictor");
        let input = input_of(array![[1.0]], array![0.0]);
        let certain = Array2::zeros((1, 1));
        let posterior = EtaPosterior {
            input: &input,
            eta: &array![0.4],
            standard_error: array![0.0],
            covariance: &PredictionCovarianceBackend::from_dense(&certain),
            truncated: None,
        };
        let moments = predictor.posterior_moments(&posterior).expect("moments");
        let step = 1e-5;
        let gradient = Array1::from_shape_fn(2, |parameter| {
            let at = |shift: f64| {
                let mut moved = raw;
                moved[parameter] += shift;
                strategy_for_spec(&family(moved)).inverse_link(0.4).expect("a mean")
            };
            (at(step) - at(-step)) / (2.0 * step)
        });
        let expected = gradient.dot(&covariance.dot(&gradient));
        assert!(expected > 1e-5);
        assert!((moments.variance[0] / expected - 1.0).abs() < 1e-6);
    }
}
