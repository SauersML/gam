use crate::model_types::{EstimationError, FittedLinkState, UnifiedFitResult};
use crate::quadrature::{
    QuadratureContext, cloglog_posterior_meanvariance,
    integrated_family_moments_jet, integrated_inverse_link_jetwith_state,
    integrated_inverse_link_mean_and_derivative, logit_posterior_meanvariance,
    logit_posterior_meanwith_deriv,
    normal_expectation_1d_adaptive, normal_expectation_1d_adaptive_pair,
    probit_posterior_meanvariance, reciprocal_link_posterior_meanvariance, survival_posterior_mean, survival_posterior_meanvariance,
};
use crate::survival::lognormal_kernel::latent_cloglog_inverse_link_jet;
use gam_math::half_line_normal::{ExponentialMoments, exponential_moments};
use gam_problem::{InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};
use gam_solve::mixture_link::{InverseLinkJet, inverse_link_jet_for_family_public};
use ndarray::{Array1, ArrayView1};

/// The response scale of a fitted likelihood: its inverse link, and the
/// posterior moments of the mean under `η ~ N(eta, se_eta²)`.
#[derive(Clone, Debug)]
pub struct ResolvedFamilyStrategy {
    pub spec: LikelihoodSpec,
}

/// The strategy of a (response, link) pair.
pub fn strategy_for_spec(spec: &LikelihoodSpec) -> ResolvedFamilyStrategy {
    ResolvedFamilyStrategy { spec: spec.clone() }
}

/// Build a `ResolvedFamilyStrategy` from a fitted result, lifting the
/// fitted link state (`FittedLinkState`) into an `InverseLink` variant
/// suitable for predict-time evaluation.  Returns an error when the
/// recorded link state and the supplied `family` are mutually
/// inconsistent (propagated from `fit.fitted_link_state`).
pub fn strategy_from_fit(
    family: &LikelihoodSpec,
    fit: &UnifiedFitResult,
) -> Result<ResolvedFamilyStrategy, EstimationError> {
    let inverse_link = match fit.fitted_link_state(family)? {
        FittedLinkState::Standard(Some(link)) => Some(InverseLink::Standard(link)),
        FittedLinkState::Standard(None) => None,
        FittedLinkState::LatentCLogLog { state } => Some(InverseLink::LatentCLogLog(state)),
        FittedLinkState::Sas { state, .. } => Some(InverseLink::Sas(state)),
        FittedLinkState::BetaLogistic { state, .. } => Some(InverseLink::BetaLogistic(state)),
        FittedLinkState::Mixture { state, .. } => Some(InverseLink::Mixture(state)),
    };
    let spec = if let Some(link) = inverse_link {
        LikelihoodSpec::new(family.response.clone(), link)
    } else {
        family.clone()
    };
    Ok(strategy_for_spec(&spec))
}

impl ResolvedFamilyStrategy {
    pub fn inverse_link(&self, eta: f64) -> Result<f64, EstimationError> {
        self.inverse_link_jet(eta).map(|jet| jet.mu)
    }

    pub fn inverse_link_array(&self, eta: ArrayView1<'_, f64>) -> Result<Array1<f64>, EstimationError> {
        eta.iter().map(|&eta| self.inverse_link(eta)).collect()
    }

    /// The exact inverse-link jet. The log link reports `exp(eta)` wherever
    /// IEEE-754 can represent it, past the `[-700, 700]` domain the solver's own
    /// jet refuses to leave (issue #963).
    pub fn inverse_link_jet(&self, eta: f64) -> Result<InverseLinkJet, EstimationError> {
        inverse_link_jet_for_family_public(&self.spec, eta)
    }

    /// Whether the mean is `exp(η)` on the whole line. A log-link Binomial mean
    /// is a probability only for `η < 0`.
    fn has_lognormal_mean(&self) -> bool {
        matches!(self.spec.link, InverseLink::Standard(StandardLink::Log))
            && !matches!(self.spec.response, ResponseFamily::Binomial)
    }

    /// Whether the variance of the mean over `N(eta, se_eta²)` is not a finite number. Only the
    /// exponential of a normal gets there, whose variance grows as `e^{2(eta + se_eta²)}`.
    pub fn variance_overflows(&self, eta: f64, se_eta: f64) -> bool {
        self.has_lognormal_mean() && !lognormal_meanvariance(eta, se_eta).1.is_finite()
    }

    pub fn posterior_mean(
        &self,
        quadctx: &QuadratureContext,
        eta: f64,
        se_eta: f64,
    ) -> Result<f64, EstimationError> {
        let link_function = self.spec.link.link_function();
        match (&self.spec.response, &self.spec.link) {
            (ResponseFamily::StudentT { .. }, _) => Ok(eta),
            (ResponseFamily::Beta { .. }, _) => {
                logit_posterior_meanwith_deriv(eta, se_eta).map(|(mean, _)| mean)
            }
            (ResponseFamily::RoystonParmar, _) => Ok(survival_posterior_mean(quadctx, eta, se_eta)),
            // An exponent past the f64 range gives +inf, the correctly rounded
            // value of the integral.
            _ if self.has_lognormal_mean() => Ok((eta + 0.5 * se_eta * se_eta).exp()),
            (ResponseFamily::Binomial, InverseLink::Standard(StandardLink::Log)) => {
                log_probability_moments(eta, se_eta).map(|moments| moments.mean)
            }
            (_, InverseLink::Standard(_)) => {
                integrated_inverse_link_mean_and_derivative(quadctx, link_function, eta, se_eta)
                    .map(|v| v.mean)
            }
            (_, InverseLink::LatentCLogLog(state)) => {
                latent_cloglog_inverse_link_jet(quadctx, eta, se_eta.hypot(state.latent_sd))
                    .map(|v| v.mean)
            }
            (_, InverseLink::Sas(state) | InverseLink::BetaLogistic(state)) => {
                integrated_inverse_link_jetwith_state(
                    quadctx,
                    link_function,
                    eta,
                    se_eta,
                    None,
                    Some(state),
                )
                .map(|v| v.mean)
            }
            (_, InverseLink::Mixture(state)) => {
                let likelihood = gam_problem::GlmLikelihoodSpec::canonical(
                    LikelihoodSpec::binomial_mixture(state.clone()),
                );
                integrated_family_moments_jet(quadctx, &likelihood, eta, se_eta).map(|v| v.mean)
            }
        }
    }

    pub fn posterior_meanvariance(
        &self,
        quadctx: &QuadratureContext,
        eta: f64,
        se_eta: f64,
    ) -> Result<(f64, f64), EstimationError> {
        match (&self.spec.response, &self.spec.link) {
            (ResponseFamily::Beta { .. }, _) => logit_posterior_meanvariance(eta, se_eta),
            (ResponseFamily::RoystonParmar, _) => {
                Ok(survival_posterior_meanvariance(quadctx, eta, se_eta))
            }
            _ if self.has_lognormal_mean() => Ok(lognormal_meanvariance(eta, se_eta)),
            (ResponseFamily::StudentT { .. }, _)
            | (_, InverseLink::Standard(StandardLink::Identity)) => Ok((eta, se_eta * se_eta)),
            (_, InverseLink::Standard(StandardLink::Sqrt)) => {
                // For `μ = η²`, `Var = E[η⁴] − E[η²]² = 2s²(2m² + s²)`. The shared
                // mean refuses a predictor outside `η > 0`.
                let mean = self.posterior_mean(quadctx, eta, se_eta)?;
                let s2 = se_eta * se_eta;
                Ok((mean, 2.0 * s2 * (2.0 * eta * eta + s2)))
            }
            (
                _,
                InverseLink::Standard(
                    reciprocal @ (StandardLink::Inverse | StandardLink::InverseSquared),
                ),
            ) => reciprocal_link_posterior_meanvariance(reciprocal.as_link_function(), eta, se_eta),
            (_, InverseLink::Standard(StandardLink::Logit)) => {
                logit_posterior_meanvariance(eta, se_eta)
            }
            (_, InverseLink::Standard(StandardLink::Probit)) => {
                Ok(probit_posterior_meanvariance(eta, se_eta))
            }
            (_, InverseLink::Standard(StandardLink::CLogLog)) => {
                Ok(cloglog_posterior_meanvariance(quadctx, eta, se_eta))
            }
            (ResponseFamily::Binomial, InverseLink::Standard(StandardLink::Log)) => {
                log_probability_moments(eta, se_eta)
                    .map(|moments| (moments.mean, moments.variance))
            }
            (
                _,
                InverseLink::Standard(_) | InverseLink::Sas(_) | InverseLink::BetaLogistic(_),
            ) => self.quadrature_meanvariance(eta, se_eta),
            (_, InverseLink::LatentCLogLog(_) | InverseLink::Mixture(_)) => {
                let mean = self.posterior_mean(quadctx, eta, se_eta)?;
                let (_, variance) = self.quadrature_meanvariance(eta, se_eta)?;
                Ok((mean, variance))
            }
        }
    }

    /// Mean and variance of `p(η) = g⁻¹(η)` under `η ~ N(eta, se_eta²)`, for a link
    /// with no closed second moment.
    ///
    /// Both are moments of the departure `p(η) − p(eta)`. `E[p²] − E[p]²` is smaller
    /// than its terms by about `(p′·se_eta/p)²`, so at a small `se_eta` no digit of
    /// it is left. A node the link refuses makes the variance NaN, not zero.
    fn quadrature_meanvariance(&self, eta: f64, se_eta: f64) -> Result<(f64, f64), EstimationError> {
        let centre = self.inverse_link(eta)?;
        let (shift, square) = normal_expectation_1d_adaptive_pair(eta, se_eta, |x| {
            let departure = self.inverse_link(x).unwrap_or(f64::NAN) - centre;
            (departure, departure * departure)
        });
        let variance = square - shift * shift;
        Ok((centre + shift, if variance < 0.0 { 0.0 } else { variance }))
    }

    /// `E[1 − g⁻¹(η)]` under `η ~ N(eta, se_eta²)` for a response whose mean is a
    /// probability (Binomial, Beta, Royston–Parmar's survival probability).
    ///
    /// The complement is integrated as its own function of `η`, never formed as
    /// `1 − E[g⁻¹(η)]`: where the mean rounds to one, `1 − mean` is exactly zero
    /// while the complement is a representable positive number, and the Bernoulli
    /// variance `μ(1 − μ)` an observation band is built from lives on it (#3140).
    pub fn posterior_complement_mean(
        &self,
        quadctx: &QuadratureContext,
        eta: f64,
        se_eta: f64,
    ) -> Result<f64, EstimationError> {
        match (&self.spec.response, &self.spec.link) {
            // The logistic is point-symmetric, `1 − σ(η) = σ(−η)`, so the complement's
            // posterior mean is the mean at the reflected centre. Beta's mean is the
            // logistic of η whatever its link tag, as `posterior_mean` integrates it.
            (ResponseFamily::Binomial, InverseLink::Standard(StandardLink::Logit))
            | (ResponseFamily::Beta { .. }, _) => {
                logit_posterior_meanwith_deriv(-eta, se_eta).map(|(mean, _)| mean)
            }
            (ResponseFamily::Binomial, InverseLink::Standard(StandardLink::Probit)) => {
                // E[Φ(η)] = Φ(eta / √(1 + se²)), so E[1 − Φ(η)] = Φ(−eta / √(1 + se²)).
                Ok(gam_math::probability::normal_cdf(
                    -eta / (1.0 + se_eta * se_eta).sqrt(),
                ))
            }
            (ResponseFamily::Binomial, InverseLink::Standard(StandardLink::Log)) => {
                log_probability_moments(eta, se_eta).map(|moments| moments.complement)
            }
            // cloglog: 1 − μ = exp(−exp η), the survival term the survival path owns.
            (ResponseFamily::Binomial, InverseLink::Standard(StandardLink::CLogLog)) => {
                Ok(survival_posterior_mean(quadctx, eta, se_eta))
            }
            // The latent-cloglog mean is `1 − S(eta, √(se² + σ_L²))` with the
            // lognormal-Laplace survival `S(m, σ) = E[exp(−exp η)]`, `η ~ N(m, σ²)`
            // (`posterior_mean` forms it as `−expm1(ln S)`), so the complement is
            // `S` itself, on the same survival surface.
            (ResponseFamily::Binomial, InverseLink::LatentCLogLog(state)) => {
                let total_sigma = se_eta.hypot(state.latent_sd);
                if !eta.is_finite() || !total_sigma.is_finite() {
                    return Err(EstimationError::InvalidInput(format!(
                        "latent cloglog posterior complement requires finite eta and \
                         sigma, got eta={eta}, sigma={total_sigma}"
                    )));
                }
                Ok(survival_posterior_mean(quadctx, eta, total_sigma))
            }
            (ResponseFamily::Binomial, link) => {
                let spec = &self.spec;
                Ok(normal_expectation_1d_adaptive(eta, se_eta, |x| {
                    inverse_link_jet_for_family_public(spec, x)
                        .map(|jet| {
                            gam_solve::mixture_link::inverse_link_complement_for_inverse_link(
                                link, x, jet.mu,
                            )
                        })
                        .unwrap_or(f64::NAN)
                }))
            }
            // S = exp(−exp η), so 1 − S = −expm1(−exp η), whose digits survive where
            // S rounds to one.
            (ResponseFamily::RoystonParmar, _) => {
                Ok(normal_expectation_1d_adaptive(eta, se_eta, |x| {
                    -(-x.exp()).exp_m1()
                }))
            }
            (
                ResponseFamily::Gaussian
                | ResponseFamily::StudentT { .. }
                | ResponseFamily::Poisson
                | ResponseFamily::Tweedie { .. }
                | ResponseFamily::NegativeBinomial { .. }
                | ResponseFamily::Gamma
                | ResponseFamily::InverseGaussian,
                _,
            ) => Err(EstimationError::InvalidInput(format!(
                "{} has no probability-valued mean, so it has no posterior complement mean",
                self.spec.pretty_name()
            ))),
        }
    }
}

#[cfg(test)]
mod log_link_public_jet_tests {
    use super::*;
    use gam_problem::LikelihoodSpec;
    use ndarray::Array1;

    /// The PUBLIC predict surface for a log-link family (Poisson/Gamma/Tweedie/
    /// NB) accepts representable eta beyond the solver derivative domain. This
    /// drives the exact funnel the predict path uses —
    /// `ResolvedFamilyStrategy::inverse_link` / `inverse_link_array` /
    /// `inverse_link_jet` — and pins a finite eta the solver correctly refuses.
    #[test]
    fn public_predict_log_inverse_link_is_exact_exp_at_boundary() {
        let strategy = strategy_for_spec(&LikelihoodSpec::poisson_log());

        // eta = 705 is outside the solver derivative domain but exact exp(705)
        // is representable and therefore valid on this public surface.
        let exact = 705.0_f64.exp();
        assert!(exact.is_finite(), "exp(705) must be representable in f64");
        let jet = strategy.inverse_link_jet(705.0).expect("jet");
        assert_eq!(jet.mu, exact, "predict mean must be exact exp(705)");
        // All derivatives of exp are exp; the delta-method SE reads `d1`.
        assert_eq!(jet.d1, exact, "predict dmu/deta must be exact exp(705)");
        assert_eq!(jet.d2, exact);
        assert_eq!(jet.d3, exact);
        let historical_projection = 700.0_f64.exp();
        assert!(
            jet.mu > historical_projection * 100.0,
            "exact exp(705) must not regress to the historical exp(700) projection"
        );

        // Array entry point used by `predict_plugin_response`/`response`.
        let arr = strategy
            .inverse_link_array(Array1::from(vec![705.0]).view())
            .expect("array");
        assert_eq!(arr[0], exact, "inverse_link_array must be exact exp(705)");

        // eta = -720 is likewise valid on the public response transform.
        let exact_neg = (-720.0_f64).exp();
        let jet = strategy.inverse_link_jet(-720.0).expect("jet");
        assert_eq!(jet.mu, exact_neg, "predict mean must be exact exp(-720)");
        let historical_projection_neg = (-700.0_f64).exp();
        assert!(
            jet.mu < historical_projection_neg,
            "exact exp(-720) must not regress to the historical exp(-700) projection"
        );

        // True IEEE limits honored exactly on the public surface.
        let over = strategy.inverse_link_jet(710.0).expect("jet");
        assert!(over.mu.is_infinite() && over.mu > 0.0, "exp(710) -> +inf");
        let under = strategy.inverse_link_jet(-746.0).expect("jet");
        assert_eq!(under.mu, 0.0, "exp(-746) -> 0.0");
    }

    /// The latent-cloglog posterior complement is the survival `S(eta, σ)`,
    /// `σ = √(se² + σ_L²)`, not `1 − mean`: at `(eta, σ) = (8, 0.5)` the mean
    /// rounds to one while `ln S = −70.97988851759840` (the #2714 high-precision
    /// reference row, which `ln S` meets to `1e-13` relative).
    #[test]
    fn latent_cloglog_posterior_complement_keeps_the_survival_tail() {
        let state = gam_problem::LatentCLogLogState::new(0.4).expect("latent SD");
        let strategy = strategy_for_spec(&LikelihoodSpec::new(
            ResponseFamily::Binomial,
            InverseLink::LatentCLogLog(state),
        ));
        let quadctx = QuadratureContext::new();
        let (eta, se_eta) = (8.0, 0.3);
        let mean = strategy
            .posterior_mean(&quadctx, eta, se_eta)
            .expect("posterior mean");
        assert_eq!(mean, 1.0, "the mean saturates, so 1 - mean carries nothing");
        let complement = strategy
            .posterior_complement_mean(&quadctx, eta, se_eta)
            .expect("posterior complement");
        assert!(
            complement > 0.0,
            "the complement must keep the representable survival tail, got {complement:e}"
        );
        let reference_log_survival = -7.097_988_851_759_84e1;
        let relative =
            (complement.ln() - reference_log_survival).abs() / reference_log_survival.abs();
        assert!(
            relative <= 1.0e-12,
            "ln complement = {:.17e}, reference {reference_log_survival:.17e} \
             (relative {relative:.3e})",
            complement.ln()
        );

        // Where the mean does not saturate, the complement and the mean share
        // one `ln S`, so they add to one up to the rounding of each.
        let (eta, se_eta) = (0.35, 0.3);
        let mean = strategy
            .posterior_mean(&quadctx, eta, se_eta)
            .expect("posterior mean");
        let complement = strategy
            .posterior_complement_mean(&quadctx, eta, se_eta)
            .expect("posterior complement");
        assert!(
            (mean + complement - 1.0).abs() <= 4.0 * f64::EPSILON,
            "mean {mean:.17e} + complement {complement:.17e} must be one"
        );

        assert!(
            strategy
                .posterior_complement_mean(&quadctx, f64::NAN, se_eta)
                .is_err(),
            "a non-finite eta is refused, as the mean refuses it"
        );
    }

    fn standard_strategy(response: ResponseFamily, link: StandardLink) -> ResolvedFamilyStrategy {
        strategy_for_spec(&LikelihoodSpec::new(response, InverseLink::Standard(link)))
    }

    /// A count family's posterior response moments are those of ITS inverse
    /// link: identity-, sqrt- and inverse-link Poisson/Tweedie/NB fits are
    /// generic EDM cells, and none of their means is the log-normal
    /// `exp(eta + se²/2)` the log link implies.
    #[test]
    fn count_family_posterior_moments_follow_the_link() {
        let quadctx = QuadratureContext::new();
        let (eta, se) = (5.0_f64, 0.3_f64);
        for response in [
            ResponseFamily::Poisson,
            ResponseFamily::Tweedie { p: 1.5 },
            ResponseFamily::NegativeBinomial {
                theta: 2.0,
                theta_fixed: true,
            },
        ] {
            let identity = standard_strategy(response.clone(), StandardLink::Identity);
            assert_eq!(identity.posterior_mean(&quadctx, eta, se).unwrap(), eta);
            assert_eq!(
                identity.posterior_meanvariance(&quadctx, eta, se).unwrap(),
                (eta, se * se)
            );

            let sqrt = standard_strategy(response.clone(), StandardLink::Sqrt);
            let (m1, m2) = normal_expectation_1d_adaptive_pair(eta, se, |x| {
                let mu = x * x;
                (mu, mu * mu)
            });
            let mean = sqrt.posterior_mean(&quadctx, eta, se).unwrap();
            let (mv_mean, variance) = sqrt.posterior_meanvariance(&quadctx, eta, se).unwrap();
            assert!((mean - (eta * eta + se * se)).abs() <= 1e-14 * mean);
            assert_eq!(mv_mean, mean);
            assert!(
                (mean - m1).abs() <= 1e-12 * m1,
                "sqrt mean {mean} vs quadrature {m1}"
            );
            let quadrature_variance = m2 - m1 * m1;
            assert!(
                (variance - quadrature_variance).abs() <= 1e-9 * quadrature_variance,
                "sqrt variance {variance} vs quadrature {quadrature_variance}"
            );
            assert!(sqrt.posterior_mean(&quadctx, -1.0, se).is_err());

            for link in [StandardLink::Inverse, StandardLink::InverseSquared] {
                let strategy = standard_strategy(response.clone(), link);
                let expected =
                    reciprocal_link_posterior_meanvariance(link.as_link_function(), eta, se)
                        .unwrap();
                assert_eq!(
                    strategy.posterior_meanvariance(&quadctx, eta, se).unwrap(),
                    expected
                );
                assert_eq!(
                    strategy.posterior_mean(&quadctx, eta, se).unwrap(),
                    expected.0
                );
            }

            let log = standard_strategy(response, StandardLink::Log);
            assert_eq!(
                log.posterior_mean(&quadctx, eta, se).unwrap(),
                (eta + 0.5 * se * se).exp()
            );
            assert_eq!(
                log.posterior_meanvariance(&quadctx, eta, se).unwrap(),
                lognormal_meanvariance(eta, se)
            );
        }
    }

    /// At `se = 1e-7` the variance is the delta method's `(p′·se)²`; `E[p²] − E[p]²`
    /// has no digit of it. At a wide `se` the two agree.
    #[test]
    fn quadrature_variances_survive_a_small_standard_error() {
        use gam_problem::{LatentCLogLogState, LinkComponent, MixtureLinkState, SasLinkState};
        let shape = SasLinkState { epsilon: 0.2, log_delta: -0.1, delta: (-0.1_f64).exp() };
        let links = [
            InverseLink::Standard(StandardLink::LogLog),
            InverseLink::Standard(StandardLink::Cauchit),
            InverseLink::Sas(shape),
            InverseLink::BetaLogistic(shape),
            InverseLink::LatentCLogLog(LatentCLogLogState::new(0.4).unwrap()),
            InverseLink::Mixture(MixtureLinkState {
                components: vec![LinkComponent::Probit, LinkComponent::CLogLog],
                rho: ndarray::array![0.0],
                pi: ndarray::array![0.5, 0.5],
            }),
        ];
        let quadctx = QuadratureContext::new();
        let eta = 0.4;
        for link in links {
            let strategy = strategy_for_spec(&LikelihoodSpec::new(ResponseFamily::Binomial, link));
            let name = strategy.spec.pretty_name();
            let se = 1.0e-7;
            let (_, variance) = strategy.posterior_meanvariance(&quadctx, eta, se).unwrap();
            let delta = (strategy.inverse_link_jet(eta).unwrap().d1 * se).powi(2);
            assert!((variance / delta - 1.0).abs() < 1.0e-5, "{name}: {variance:e} vs {delta:e}");

            let (mean, variance) = strategy.posterior_meanvariance(&quadctx, eta, 0.3).unwrap();
            let second = normal_expectation_1d_adaptive(eta, 0.3, |x| {
                strategy.inverse_link(x).unwrap().powi(2)
            });
            let direct = second - mean * mean;
            assert!((variance / direct - 1.0).abs() < 1.0e-6, "{name}: {variance:e} vs {direct:e}");
        }
    }

    /// A log-link probability stays a probability at every spread, and its complement is
    /// the rest of one. `exp(eta + se²/2)` is 1.49 at the first row and 90 at the last.
    #[test]
    fn log_link_binomial_mean_is_a_probability() {
        let quadctx = QuadratureContext::new();
        let strategy = standard_strategy(ResponseFamily::Binomial, StandardLink::Log);
        for (eta, se) in [(-0.1_f64, 1.0_f64), (-0.01, 0.5), (-2.0, 1.0), (-0.3, 0.1), (-1e-3, 3.0)] {
            let mean = strategy.posterior_mean(&quadctx, eta, se).unwrap();
            let (same_mean, variance) = strategy.posterior_meanvariance(&quadctx, eta, se).unwrap();
            let complement = strategy.posterior_complement_mean(&quadctx, eta, se).unwrap();
            let (lower, upper) = ((eta - 1.96 * se).exp(), (eta + 1.96 * se).exp().min(1.0));
            assert!(lower < mean && mean < upper, "eta={eta} se={se}: mean {mean}");
            assert!((mean + complement - 1.0).abs() <= 1e-14, "eta={eta} se={se}: {complement}");
            assert_eq!(mean, same_mean);
            assert!(variance > 0.0 && variance < mean * complement, "eta={eta} se={se}: {variance}");
        }
        // Far from the boundary the law is the normal, and the moments are log-normal.
        let (eta, se) = (-4.0, 0.3);
        let (mean, variance) = strategy.posterior_meanvariance(&quadctx, eta, se).unwrap();
        let (exact_mean, exact_variance) = lognormal_meanvariance(eta, se);
        assert!((mean / exact_mean - 1.0).abs() <= 1e-13);
        assert!((variance / exact_variance - 1.0).abs() <= 1e-11);
        assert!(strategy.posterior_mean(&quadctx, 0.0, se).is_err());
    }

    /// Sqrt-link Gaussian/Gamma/inverse-Gaussian fits have a posterior mean,
    /// so they have the posterior variance `2se²(2eta² + se²)` of `η²` too.
    #[test]
    fn sqrt_link_continuous_families_report_posterior_variance() {
        let quadctx = QuadratureContext::new();
        let (eta, se) = (2.0_f64, 0.25_f64);
        for response in [
            ResponseFamily::Gaussian,
            ResponseFamily::Gamma,
            ResponseFamily::InverseGaussian,
        ] {
            let strategy = standard_strategy(response, StandardLink::Sqrt);
            let (mean, variance) = strategy.posterior_meanvariance(&quadctx, eta, se).unwrap();
            let s2 = se * se;
            assert_eq!(mean, strategy.posterior_mean(&quadctx, eta, se).unwrap());
            assert!((mean - (eta * eta + s2)).abs() <= 1e-14 * mean);
            assert_eq!(variance, 2.0 * s2 * (2.0 * eta * eta + s2));
            assert!(strategy.posterior_meanvariance(&quadctx, 0.0, se).is_err());
        }
    }

}

/// The moments of a log-link probability `exp(η)`, `η < 0`, on the law of a normal
/// kept on that half-line. Averaged over the whole normal, `exp(eta + se²/2)` can
/// exceed one.
fn log_probability_moments(eta: f64, se_eta: f64) -> Result<ExponentialMoments, EstimationError> {
    if !(eta.is_finite() && eta < 0.0 && se_eta.is_finite() && se_eta >= 0.0) {
        return Err(EstimationError::InvalidInput(format!(
            "a log-link probability requires a finite linear predictor eta < 0 and a finite \
             nonnegative standard error; got eta = {eta}, se = {se_eta}"
        )));
    }
    Ok(exponential_moments(-eta, se_eta))
}

/// Log-normal moments: `E[exp(η)] = exp(μ + σ²/2)`,
/// `Var[exp(η)] = exp(2μ + σ²)·expm1(σ²)`. `expm1` keeps the variance factor
/// exact for tiny `σ²` (`σ² = 1e-20`: `exp(σ²) − 1` rounds to 0, `expm1`
/// returns 1e-20), so small but nonzero posterior uncertainty is never
/// reported as exactly zero.
fn lognormal_meanvariance(eta: f64, se_eta: f64) -> (f64, f64) {
    let s2 = se_eta * se_eta;
    let m1 = (eta + 0.5 * s2).exp();
    let variance = (2.0 * eta + s2).exp() * s2.exp_m1();
    (m1, variance)
}
