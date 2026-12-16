//! The GLM working state: one row rule per response family and inverse link,
//! and the working vectors and `\eta`-derivatives read from it.

use super::*;
use ndarray::Zip;

/// One certified PIRLS row.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct WorkingRow {
    pub(crate) mu: f64,
    /// Fisher working weight `W`.
    pub(crate) weight: f64,
    /// Working response.
    pub(crate) z: f64,
    /// `dW/d\eta`.
    pub(crate) c: f64,
    /// `d^2W/d\eta^2`.
    pub(crate) d: f64,
    /// `d\mu/d\eta`, `d^2\mu/d\eta^2` and `d^3\mu/d\eta^3`.
    pub(crate) link: [f64; 3],
}

impl WorkingRow {
    /// A row that carries no information at `eta`.
    #[inline]
    pub(crate) fn weightless(eta: f64, mu: f64, link: [f64; 3]) -> Self {
        Self { mu, weight: 0.0, z: eta, c: 0.0, d: 0.0, link }
    }
}

/// The exact row map of a response family under an inverse link, with its
/// nuisance scale resolved.
pub(crate) enum WorkingRowRule<'a> {
    Bernoulli(&'a InverseLink),
    /// Gaussian identity. A fixed dispersion enters the weight as `1/\phi`; a
    /// profiled one leaves it at the prior weight.
    Identity { inv_phi: f64 },
    LogLink(LogLinkRule),
    Generic { cell: EdmCell, phi: f64 },
    BetaLogit { phi: f64 },
    StudentT(StudentTScale),
}

impl<'a> WorkingRowRule<'a> {
    pub(crate) fn new(
        likelihood: &GlmLikelihoodSpec,
        inverse_link: &'a InverseLink,
    ) -> Result<Self, EstimationError> {
        let response = &likelihood.spec.response;
        if let Some(cell) = EdmCell::classify(response, inverse_link) {
            return Ok(Self::Generic { cell, phi: fixed_glm_dispersion(likelihood)? });
        }
        let invalid = |error: gam_problem::InvalidLikelihoodScale| {
            EstimationError::InvalidInput(error.to_string())
        };
        Ok(match *response {
            ResponseFamily::Binomial => Self::Bernoulli(inverse_link),
            ResponseFamily::Gaussian => {
                let phi = fixed_glm_dispersion(likelihood)?;
                let inv_phi = 1.0 / phi;
                if !(inv_phi.is_finite() && inv_phi > 0.0) {
                    crate::bail_invalid_estim!(
                        "Gaussian reciprocal dispersion is not representable for phi={phi}: {inv_phi:?}"
                    );
                }
                Self::Identity { inv_phi }
            }
            ResponseFamily::StudentT { .. } => {
                Self::StudentT(StudentTScale::from_likelihood(likelihood)?)
            }
            ResponseFamily::Beta { .. } => Self::BetaLogit {
                phi: likelihood.resolved_beta_precision().map_err(invalid)?,
            },
            ResponseFamily::Poisson => Self::LogLink(LogLinkRule::Poisson),
            ResponseFamily::Gamma => Self::LogLink(LogLinkRule::Gamma {
                shape: likelihood.resolved_gamma_shape().map_err(invalid)?,
            }),
            ResponseFamily::Tweedie { p } => {
                if !is_valid_tweedie_power(p) {
                    crate::bail_invalid_estim!(
                        "Tweedie variance power must be finite and strictly between 1 and 2; got {p}"
                    );
                }
                Self::LogLink(LogLinkRule::Tweedie { p, phi: fixed_glm_dispersion(likelihood)? })
            }
            ResponseFamily::NegativeBinomial { .. } => {
                Self::LogLink(LogLinkRule::NegativeBinomial {
                    theta: likelihood.resolved_negbin_theta().map_err(invalid)?,
                })
            }
            ResponseFamily::InverseGaussian => Self::LogLink(LogLinkRule::InverseGaussian {
                phi: fixed_glm_dispersion(likelihood)?,
            }),
            ResponseFamily::RoystonParmar => crate::bail_invalid_estim!(
                "RoystonParmar is survival-specific and not a GLM IRLS family"
            ),
        })
    }

    fn row(&self, row: usize, y: f64, eta: f64, prior_weight: f64) -> Result<WorkingRow, EstimationError> {
        let prior_weight = certified_prior_weight(row, eta, prior_weight)?;
        match self {
            Self::Bernoulli(InverseLink::Standard(StandardLink::Logit)) => {
                bernoulli_logit_row(row, eta, y, prior_weight)
            }
            Self::Bernoulli(link) => {
                let jet = crate::mixture_link::inverse_link_jet_for_inverse_link(link, eta)?;
                let one_minus_mu =
                    crate::mixture_link::inverse_link_complement_for_inverse_link(link, eta, jet.mu);
                bernoulli_row_from_jet(row, eta, y, prior_weight, jet, one_minus_mu)
            }
            Self::Identity { inv_phi } => {
                require_finite_eta("standard identity inverse link", eta)?;
                let link = [1.0, 0.0, 0.0];
                if prior_weight == 0.0 {
                    return Ok(WorkingRow::weightless(eta, eta, link));
                }
                let z = finite_row_value(row, "identity-link response", eta, y)?;
                Ok(WorkingRow { mu: eta, weight: prior_weight * inv_phi, z, c: 0.0, d: 0.0, link })
            }
            Self::LogLink(rule) => rule.row(row, eta, y, prior_weight),
            Self::Generic { cell, phi } => cell.fisher_row(*phi, row, y, eta, prior_weight),
            Self::BetaLogit { phi } => exact_beta_logit_row(row, eta, y, prior_weight, *phi),
            Self::StudentT(scale) => scale.working_row(row, y, eta, prior_weight),
        }
    }

    /// `[W, W′, W″, W‴]` of one row's observed information `W = −ℓ″` and its
    /// `η`-derivatives. A finite `W <= 0` is a valid row: away from the
    /// canonical link the residual can flip its sign.
    pub(crate) fn observed_row(
        &self,
        row: usize,
        y: f64,
        eta: f64,
        prior_weight: f64,
    ) -> Result<[f64; 4], EstimationError> {
        let prior_weight = certified_prior_weight(row, eta, prior_weight)?;
        if prior_weight == 0.0 {
            return Ok([0.0; 4]);
        }
        let jet = match self {
            Self::Bernoulli(InverseLink::Standard(StandardLink::Logit)) => {
                let jet = logit_inverse_link_jet5(eta);
                [jet.d1, jet.d2, jet.d3, jet.d4].map(|value| prior_weight * value)
            }
            Self::Bernoulli(link) => {
                let [w, c, d, e, _] =
                    bernoulli_observed_information_jet(link, eta, y, 1.0, prior_weight)?;
                [w, c, d, e]
            }
            Self::Identity { inv_phi } => [prior_weight * inv_phi, 0.0, 0.0, 0.0],
            Self::LogLink(rule) => {
                rule.observed_information(y, crate::mixture_link::log_link_solver_exp(eta)?, prior_weight)
            }
            Self::Generic { cell, phi } => cell.observed_row(*phi, row, y, eta, prior_weight)?,
            Self::BetaLogit { phi } => {
                beta_logit_observed_information(y, eta, *phi).map(|value| prior_weight * value)
            }
            Self::StudentT(scale) => {
                scale.observed_information(row, y, eta)?.map(|value| prior_weight * value)
            }
        };
        finite_row_value(row, "observed Hessian weight", eta, jet[0])?;
        finite_row_value(row, "observed Hessian dW/deta", eta, jet[1])?;
        finite_row_value(row, "observed Hessian d2W/deta2", eta, jet[2])?;
        Ok(jet)
    }

    /// Every row, or the error of the first row whose geometry is not
    /// representable.
    pub(crate) fn rows(
        &self,
        y: ArrayView1<f64>,
        eta: &Array1<f64>,
        priorweights: ArrayView1<f64>,
    ) -> Result<Vec<WorkingRow>, EstimationError> {
        match self {
            Self::LogLink(LogLinkRule::Poisson) => certify_responses(
                &y,
                &priorweights,
                &format!("Poisson response requires {}", gam_problem::POISSON_RESPONSE_SUPPORT_REQUIREMENT),
                gam_problem::is_poisson_response,
            ),
            Self::LogLink(LogLinkRule::Tweedie { .. }) => certify_responses(
                &y,
                &priorweights,
                "Tweedie response must be finite and non-negative",
                valid_tweedie_response,
            ),
            Self::LogLink(LogLinkRule::NegativeBinomial { .. }) => {
                certify_count_responses(&y, &priorweights, "negative-binomial")
            }
            Self::BetaLogit { .. } => certify_responses(
                &y,
                &priorweights,
                "beta-regression response must be finite and strictly inside (0, 1)",
                valid_beta_response,
            ),
            _ => Ok(()),
        }
        .map_err(EstimationError::InvalidInput)?;
        super::par_certified_rows(eta.len(), |i| self.row(i, y[i], eta[i], priorweights[i]))
    }

    /// Fill the working vectors. They keep their contents when a row is refused.
    pub(crate) fn fill(
        &self,
        y: ArrayView1<f64>,
        eta: &Array1<f64>,
        priorweights: ArrayView1<f64>,
        mu: &mut Array1<f64>,
        weights: &mut Array1<f64>,
        z: &mut Array1<f64>,
        derivatives: Option<WorkingDerivativeBuffersMut<'_>>,
    ) -> Result<(), EstimationError> {
        let rows = self.rows(y, eta, priorweights)?;
        Zip::from(mu).and(weights).and(z).and(&rows).par_for_each(|mu, weight, z, row| {
            *mu = row.mu;
            *weight = row.weight;
            *z = row.z;
        });
        if let Some(derivatives) = derivatives {
            derivatives.fill(&rows);
        }
        Ok(())
    }
}

impl WorkingDerivativeBuffersMut<'_> {
    fn fill(self, rows: &[WorkingRow]) {
        Zip::from(self.c)
            .and(self.d)
            .and(self.dmu_deta)
            .and(self.d2mu_deta2)
            .and(self.d3mu_deta3)
            .and(rows)
            .par_for_each(|c, d, dmu, d2mu, d3mu, row| {
                *c = row.c;
                *d = row.d;
                [*dmu, *d2mu, *d3mu] = row.link;
            });
    }
}

/// The working vectors of `likelihood` under its own inverse link.
pub fn update_glmvectors_by_family(
    y: ArrayView1<f64>,
    eta: &Array1<f64>,
    likelihood: &GlmLikelihoodSpec,
    priorweights: ArrayView1<f64>,
    mu: &mut Array1<f64>,
    weights: &mut Array1<f64>,
    z: &mut Array1<f64>,
) -> Result<(), EstimationError> {
    WorkingRowRule::new(likelihood, &likelihood.spec.link)?
        .fill(y, eta, priorweights, mu, weights, z, None)
}

/// `(dW/d\eta, d^2W/d\eta^2, d\mu/d\eta, d^2\mu/d\eta^2, d^3\mu/d\eta^3)` of
/// the working weight at `eta`.
///
/// `dW/d\eta` enters `dH/d\rho` (outer gradient) and `d^2W/d\eta^2` enters
/// `d^2H/d\rho^2` (outer Hessian). For a canonical link they are minus the third
/// and fourth derivatives of the row log-likelihood.
pub(crate) fn computeworkingweight_derivatives_from_eta(
    likelihood: &GlmLikelihoodSpec,
    inverse_link: &InverseLink,
    y: ArrayView1<f64>,
    eta: &Array1<f64>,
    priorweights: ArrayView1<f64>,
) -> Result<
    (
        Array1<f64>,
        Array1<f64>,
        Array1<f64>,
        Array1<f64>,
        Array1<f64>,
    ),
    EstimationError,
> {
    let rows = WorkingRowRule::new(likelihood, inverse_link)?.rows(y, eta, priorweights)?;
    let [mut c, mut d, mut dmu_deta, mut d2mu_deta2, mut d3mu_deta3] =
        std::array::from_fn(|_| Array1::zeros(rows.len()));
    WorkingDerivativeBuffersMut {
        c: &mut c,
        d: &mut d,
        dmu_deta: &mut dmu_deta,
        d2mu_deta2: &mut d2mu_deta2,
        d3mu_deta3: &mut d3mu_deta3,
    }
    .fill(&rows);
    Ok((c, d, dmu_deta, d2mu_deta2, d3mu_deta3))
}
