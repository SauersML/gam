//! Row partials in the parameters of a likelihood that are searched with ρ on
//! the LAML: `(ln σ, ln ν)` of a Student-t response, `ln θ` of a negative
//! binomial, and the shape of a learned link.

use super::*;
use crate::mixture_link::InverseLinkJet;

/// Partials of one row in the parameters `θ` of its likelihood at fixed `η`: of
/// `ℓ`, of its score `u = ∂ℓ/∂η`, and of the weight `w` that the criterion prices. That
/// is the observed information `W = −∂²ℓ/∂η²`, except for a learned link, which is priced
/// on the expected one.
pub(crate) trait RowPartials {
    /// `∂/∂θ_i` of `ℓ`, `u` and `w`, then `∂²w/∂θ_i∂η`.
    fn first(&self, i: usize) -> [f64; 4];
    /// `∂²/∂θ_i∂θ_j` of `ℓ`, `u` and `w`.
    fn second(&self, i: usize, j: usize) -> [f64; 3];
    /// `∂(W − w)/∂θ_i`.
    fn bend(&self, i: usize) -> f64;
}

/// [`RowPartials`] in closed form.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ParameterJet<const N: usize> {
    /// `∂ℓ/∂θ_i`.
    pub(crate) log_likelihood: [f64; N],
    /// `∂²ℓ/∂θ_i∂θ_j`.
    pub(crate) log_likelihood2: [[f64; N]; N],
    /// `∂u/∂θ_i`.
    pub(crate) score: [f64; N],
    /// `∂²u/∂θ_i∂θ_j`.
    pub(crate) score2: [[f64; N]; N],
    /// `∂W/∂θ_i`.
    pub(crate) weight: [f64; N],
    /// `∂²W/∂θ_i∂θ_j`.
    pub(crate) weight2: [[f64; N]; N],
    /// `∂²W/∂θ_i∂η`.
    pub(crate) weight_eta: [f64; N],
}

impl<const N: usize> RowPartials for ParameterJet<N> {
    fn first(&self, i: usize) -> [f64; 4] {
        [self.log_likelihood[i], self.score[i], self.weight[i], self.weight_eta[i]]
    }

    fn second(&self, i: usize, j: usize) -> [f64; 3] {
        [self.log_likelihood2[i][j], self.score2[i][j], self.weight2[i][j]]
    }

    fn bend(&self, _: usize) -> f64 {
        0.0
    }
}

impl<const N: usize> ParameterJet<N> {
    fn entries(&self) -> impl Iterator<Item = &f64> {
        [&self.log_likelihood, &self.score, &self.weight, &self.weight_eta]
            .into_iter()
            .chain(&self.log_likelihood2)
            .chain(&self.score2)
            .chain(&self.weight2)
            .flatten()
    }

    pub(crate) fn is_finite(&self) -> bool {
        self.entries().all(|value| value.is_finite())
    }
}

/// The [`RowPartials`] of all rows under their prior weights, by column: the
/// partials of `ℓ` summed, the others one vector for each parameter `i` or pair
/// `i·N + j`.
pub(crate) struct ParameterColumns {
    pub(crate) log_likelihood: Array1<f64>,
    pub(crate) log_likelihood2: Array2<f64>,
    pub(crate) score: Vec<Array1<f64>>,
    pub(crate) score2: Vec<Array1<f64>>,
    pub(crate) weight: Vec<Array1<f64>>,
    pub(crate) weight2: Vec<Array1<f64>>,
    pub(crate) weight_eta: Vec<Array1<f64>>,
    pub(crate) bend: Vec<Array1<f64>>,
}

impl ParameterColumns {
    /// The columns of `parameters` parameters. A `row` without partials is `None`.
    pub(crate) fn of<R: RowPartials + Clone + Send>(
        parameters: usize,
        prior_weights: ArrayView1<'_, f64>,
        row: impl Fn(usize) -> Result<Option<R>, EstimationError> + Sync + Send,
    ) -> Result<Self, EstimationError> {
        let rows = par_certified_rows(prior_weights.len(), |i| {
            if prior_weights[i] == 0.0 { Ok(None) } else { row(i) }
        })?;
        let zeros = |columns: usize| vec![Array1::<f64>::zeros(rows.len()); columns];
        let mut out = Self {
            log_likelihood: Array1::zeros(parameters),
            log_likelihood2: Array2::zeros((parameters, parameters)),
            score: zeros(parameters),
            score2: zeros(parameters * parameters),
            weight: zeros(parameters),
            weight2: zeros(parameters * parameters),
            weight_eta: zeros(parameters),
            bend: zeros(parameters),
        };
        for (n, (row, &prior)) in rows.iter().zip(&prior_weights).enumerate() {
            let Some(row) = row else { continue };
            for i in 0..parameters {
                let [value, score, weight, weight_eta] = row.first(i).map(|partial| prior * partial);
                out.log_likelihood[i] += value;
                out.score[i][n] = score;
                out.weight[i][n] = weight;
                out.weight_eta[i][n] = weight_eta;
                out.bend[i][n] = prior * row.bend(i);
                for j in 0..parameters {
                    let [value, score, weight] = row.second(i, j).map(|partial| prior * partial);
                    out.log_likelihood2[[i, j]] += value;
                    out.score2[i * parameters + j][n] = score;
                    out.weight2[i * parameters + j][n] = weight;
                }
            }
        }
        Ok(out)
    }
}

/// One binomial row in the shape parameters of its inverse link `μ(η; θ)`.
///
/// With `h_k = ∂ᵏμ/∂ηᵏ` and `V = μ(1 − μ)` the row has `u = ℓ'h₁`, `W = −(ℓ''h₁² + ℓ'h₂)` and
/// `w = h₁²/V`, primes in `μ`. Every derivative of `μ` is held over `V` and `ℓ⁽ᵏ⁾` times `Vᵏ`,
/// which is a polynomial in `μ` and `1 − μ`. The partials are then products without a division, and
/// those of a row that the link predicts with near certainty tend to zero. Written with
/// powers of `1/V` they are `0/0` from `V ≈ 1e-81` on, which a SAS link reaches at a probit
/// argument of 19.
#[derive(Clone, Debug)]
pub(crate) struct BinomialLinkRow {
    /// `V` and `∂V/∂μ = 1 − 2μ`.
    variance: [f64; 2],
    /// `Vᵏ·ℓ⁽ᵏ⁾`, `k = 1..3`.
    likelihood: [f64; 3],
    /// `(h₁, h₂)/V`.
    along_eta: [f64; 2],
    /// `∂(μ, h₁, h₂)/∂θ_i / V`.
    first: Vec<[f64; 3]>,
    /// `∂²(μ, h₁)/∂θ_i∂θ_j / V` at `i·N + j`.
    second: Vec<[f64; 2]>,
}

impl BinomialLinkRow {
    /// The row at `jet`, with `complement` its `1 − μ`, `first` the partials of the jet and
    /// `second` the second partials of `μ` and `h₁`. `None` where the link predicts the
    /// response with certainty, and a refusal where it rules the response out.
    pub(crate) fn at(
        row: usize,
        y: f64,
        eta: f64,
        complement: f64,
        jet: InverseLinkJet,
        first: &[InverseLinkJet],
        second: [&Array2<f64>; 2],
    ) -> Result<Option<Self>, EstimationError> {
        let (mu, parameters) = (jet.mu, first.len());
        let variance = mu * complement;
        let (success, failure) = (y * complement, (1.0 - y) * mu);
        if !(variance > 0.0) {
            return if success == failure {
                Ok(None)
            } else {
                Err(EstimationError::pirls_row_geometry_unrepresentable(
                    row,
                    "outer binomial likelihood jet",
                    eta,
                    mu,
                ))
            };
        }
        let over = |value: f64| value / variance;
        Ok(Some(Self {
            variance: [variance, complement - mu],
            likelihood: [
                success - failure,
                -(success * complement + failure * mu),
                2.0 * (success * complement.powi(2) - failure * mu.powi(2)),
            ],
            along_eta: [jet.d1, jet.d2].map(over),
            first: first.iter().map(|p| [p.mu, p.d1, p.d2].map(over)).collect(),
            second: (0..parameters * parameters)
                .map(|ij| second.map(|of| over(of[[ij / parameters, ij % parameters]])))
                .collect(),
        }))
    }

    /// `∂²w` along two directions in which `(μ, h₁)` moves at `p` and `q`, with the mixed partials
    /// `pq`, all over `V`.
    fn weight_along(&self, p: [f64; 2], q: [f64; 2], pq: [f64; 2]) -> f64 {
        let ([variance, tilt], h1) = (self.variance, self.along_eta[0]);
        let cross = p[0] * q[1] + q[0] * p[1];
        variance
            * (2.0 * (p[1] * q[1] + h1 * pq[1])
                - tilt * h1 * (2.0 * cross + h1 * pq[0])
                + 2.0 * h1 * h1 * p[0] * q[0] * (1.0 - 3.0 * variance))
    }

    /// `∂w/∂θ_i`.
    fn weight(&self, i: usize) -> f64 {
        let ([variance, tilt], h1, [mu, d1, _]) = (self.variance, self.along_eta[0], self.first[i]);
        variance * h1 * (2.0 * d1 - tilt * h1 * mu)
    }
}

impl RowPartials for BinomialLinkRow {
    fn first(&self, i: usize) -> [f64; 4] {
        let ([l1, l2, _], [mu, d1, d2]) = (self.likelihood, self.first[i]);
        [
            l1 * mu,
            l2 * mu * self.along_eta[0] + l1 * d1,
            self.weight(i),
            self.weight_along([mu, d1], self.along_eta, [d1, d2]),
        ]
    }

    fn second(&self, i: usize, j: usize) -> [f64; 3] {
        let ([l1, l2, l3], h1) = (self.likelihood, self.along_eta[0]);
        let ([mu_i, d1_i, _], [mu_j, d1_j, _]) = (self.first[i], self.first[j]);
        let [mu, d1] = self.second[i * self.first.len() + j];
        let both = mu_i * mu_j;
        [
            l2 * both + l1 * mu,
            (l3 * both + l2 * mu) * h1 + l2 * (mu_i * d1_j + mu_j * d1_i) + l1 * d1,
            self.weight_along([mu_i, d1_i], [mu_j, d1_j], [mu, d1]),
        ]
    }

    fn bend(&self, i: usize) -> f64 {
        let ([l1, l2, l3], [h1, h2], [mu, d1, d2]) =
            (self.likelihood, self.along_eta, self.first[i]);
        -(l3 * mu * h1 * h1 + l2 * (2.0 * h1 * d1 + mu * h2) + l1 * d2) - self.weight(i)
    }
}

/// The [`ParameterJet`] in `ln θ` of one negative-binomial row on the log link.
///
/// With `p = μ/(θ + μ)` and `q = 1 − p`,
///
/// ```text
///   ℓ = lnΓ(y + θ) − lnΓ(θ) − lnΓ(y + 1) + θ ln q + y ln p,
///   u = (y − μ)q,    W = (y + θ)pq,    ∂p/∂η = −∂p/∂ln θ = pq,
/// ```
///
/// which gives every partial below. Toward the Poisson limit `θ → ∞` the two
/// polygamma values of a gap agree to more and more digits, so the gaps are
/// formed as such.
pub(crate) fn negbin_log_theta_jet(
    row: usize,
    y: f64,
    eta: f64,
    theta: f64,
) -> Result<ParameterJet<1>, EstimationError> {
    let mu = crate::mixture_link::log_link_solver_exp(eta)?;
    let (p, q) = (mu / (theta + mu), theta / (theta + mu));
    let [digamma_gap, trigamma_gap, ..] = gam_math::special::polygamma_shift_gap_stack(theta, y, 2);
    let log_q = -(mu / theta).ln_1p();
    let (residual, pq, tilt) = (y - mu, p * q, p - q);
    let (theta_pq, weight) = (theta * pq, (y + theta) * pq);
    let bend = tilt * tilt - 2.0 * pq;
    let jet = ParameterJet {
        log_likelihood: [theta * (digamma_gap + log_q) - residual * q],
        log_likelihood2: [[
            theta * (digamma_gap + theta * trigamma_gap + log_q + p) - residual * pq
        ]],
        score: [residual * pq],
        score2: [[residual * pq * tilt]],
        weight: [theta_pq + weight * tilt],
        weight2: [[theta_pq * (1.0 + 2.0 * tilt) + weight * bend]],
        weight_eta: [-theta_pq * tilt - weight * bend],
    };
    if jet.is_finite() {
        Ok(jet)
    } else {
        Err(EstimationError::pirls_row_geometry_unrepresentable(
            row,
            "negative-binomial ln θ jet",
            eta,
            y,
        ))
    }
}

/// Where the search over a negative-binomial `θ` starts: `1/θ` at its moment
/// estimate about the null model `μ_i ∝ exp(offset_i)`,
/// `Σw((y − μ)² − μ)/Σwμ²`, and no closer to the Poisson limit `1/θ = 0` than
/// one standard error of `1/θ` there, `(½Σwμ²)^{−½}`. Past that the criterion is
/// too flat in `ln θ` to leave.
pub(crate) fn negbin_start_theta(
    y: ArrayView1<'_, f64>,
    offset: ArrayView1<'_, f64>,
    prior_weights: ArrayView1<'_, f64>,
) -> Result<f64, EstimationError> {
    let rows = || {
        y.iter().zip(&offset).zip(&prior_weights).filter(|&(_, &w)| w > 0.0).map(|((&y, &o), &w)| (y, o.exp(), w))
    };
    let (counts, exposure) =
        rows().fold((0.0, 0.0), |(counts, exposure), (y, e, w)| (counts + w * y, exposure + w * e));
    let rate = counts / exposure;
    let (excess, square) = rows().fold((0.0, 0.0), |(excess, square), (y, e, w)| {
        let mu = rate * e;
        (excess + w * ((y - mu) * (y - mu) - mu), square + w * mu * mu)
    });
    let theta = (excess / square).max((0.5 * square).sqrt().recip()).recip();
    if theta.is_finite() && theta > 0.0 {
        Ok(theta)
    } else {
        Err(EstimationError::InvalidInput(format!(
            "a negative-binomial θ cannot be started from these counts: null rate {rate:?}, \
             Σwμ² = {square:?}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mixture_link::{sas_inverse_link_jetwith_param_partials, sas_link_complement};

    /// The row of a SAS link at `(ε, ln δ, η)`, and its log-likelihood.
    fn sas_row(
        y: f64,
        [epsilon, log_delta, eta]: [f64; 3],
    ) -> Result<(Option<BinomialLinkRow>, f64), EstimationError> {
        let jets = sas_inverse_link_jetwith_param_partials(eta, epsilon, log_delta)?;
        let complement = sas_link_complement(eta, epsilon, log_delta, jets.jet.mu);
        let part = |share: f64, p: f64| if share > 0.0 { share * p.ln() } else { 0.0 };
        let row = BinomialLinkRow::at(
            0,
            y,
            eta,
            complement,
            jets.jet,
            &[jets.djet_depsilon, jets.djet_dlog_delta],
            [&jets.d2mu_dparams2, &jets.d2d1_dparams2],
        )?;
        Ok((row, part(y, jets.jet.mu) + part(1.0 - y, complement)))
    }

    /// Every partial against a difference of one order less, down to the log-likelihood. The
    /// priced weight has its value from the working weight that the solve reads.
    /// The last two links predict a success, or a failure, with probability 1e-89. There the
    /// partials are small differences of large terms, and a shorter step measures their rounding.
    #[test]
    fn a_learned_link_row_matches_differences_up_to_certainty() {
        const STEP: f64 = 1e-3;
        for point in [[-0.23, 0.17, 0.41], [-3.7, 0.2, 0.1], [3.7, 0.2, 0.1]] {
            for y in [0.0, 0.3, 1.0] {
                let at = |axis: usize, step: f64| {
                    let mut moved = point;
                    moved[axis] += step;
                    let (row, value) = sas_row(y, moved).expect("a possible response");
                    (row.expect("a row with partials"), value)
                };
                let slope = |axis: usize, of: &dyn Fn(&(BinomialLinkRow, f64)) -> f64| {
                    (of(&at(axis, STEP)) - of(&at(axis, -STEP))) / (2.0 * STEP)
                };
                let priced_slope = |axis: usize| {
                    let weight = |step: f64| {
                        let mut moved = point;
                        moved[axis] += step;
                        let [epsilon, log_delta, eta] = moved;
                        let spec = gam_problem::SasLinkSpec {
                            initial_epsilon: epsilon,
                            initial_log_delta: log_delta,
                        };
                        let link = gam_problem::InverseLink::Sas(
                            crate::mixture_link::state_from_sasspec(spec).expect("a SAS state"),
                        );
                        crate::mixture_link::fisher_weight_jet5_for_inverse_link(&link, eta)
                            .expect("a weight")
                            .0
                    };
                    (weight(STEP) - weight(-STEP)) / (2.0 * STEP)
                };
                let (row, _) = at(0, 0.0);
                for i in 0..2 {
                    let [value, score, weight, weight_eta] = row.first(i);
                    let mut pairs = vec![
                        ("ℓ", value, slope(i, &|at| at.1)),
                        ("u", score, slope(2, &|at| at.0.first(i)[0])),
                        ("w", weight, priced_slope(i)),
                        ("w by η", weight_eta, slope(2, &|at| at.0.first(i)[2])),
                        ("W", weight + row.bend(i), -slope(2, &|at| at.0.first(i)[1])),
                    ];
                    for j in 0..2 {
                        let second = row.second(i, j);
                        assert_eq!(second, row.second(j, i));
                        for (k, name) in ["ℓ''", "u''", "w''"].into_iter().enumerate() {
                            pairs.push((name, second[k], slope(j, &|at| at.0.first(i)[k])));
                        }
                    }
                    for (name, analytic, reference) in pairs {
                        assert!(
                            (analytic - reference).abs() <= 1e-5 * (1.0 + reference.abs()),
                            "{name} in parameter {i} at {point:?}, y {y}: {analytic:e} against \
                             {reference:e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_certain_response_has_no_partials_and_an_impossible_one_is_refused() {
        for (epsilon, certain) in [(6.0, 1.0), (-6.0, 0.0)] {
            let (row, _) = sas_row(certain, [epsilon, 0.2, 0.1]).expect("the certain response");
            assert!(row.is_none());
            for y in [1.0 - certain, 0.5] {
                let refused = sas_row(y, [epsilon, 0.2, 0.1]);
                assert!(
                    matches!(refused, Err(EstimationError::PirlsRowGeometryUnrepresentable { .. })),
                    "response {y} at ε = {epsilon}: {refused:?}"
                );
            }
        }
    }

    /// Central differences of the published row kernels, from strong
    /// overdispersion to the edge of the Poisson limit.
    #[test]
    fn negative_binomial_jet_matches_differences_of_its_row() {
        const STEP: f64 = 1e-4;
        let score = |y: f64, eta: f64, tau: f64| {
            let (mu, theta) = (eta.exp(), tau.exp());
            (y - mu) * theta / (theta + mu)
        };
        let weight = |y: f64, eta: f64, tau: f64| {
            let (mu, theta) = (eta.exp(), tau.exp());
            (y + theta) * mu * theta / (theta + mu).powi(2)
        };
        for (y, eta, tau) in [(0.0, 0.4, -2.0), (3.0, 1.1, 0.7), (40.0, 2.5, 2.0), (2.0, 0.9, 6.0)] {
            let at = |eta: f64, tau: f64| negbin_log_theta_jet(0, y, eta, tau.exp()).unwrap();
            let jet = at(eta, tau);
            let slope = |f: &dyn Fn(f64) -> f64| (f(tau + STEP) - f(tau - STEP)) / (2.0 * STEP);
            let along_eta = (at(eta + STEP, tau).weight[0] - at(eta - STEP, tau).weight[0]) / (2.0 * STEP);
            // `∂ℓ/∂ln θ` itself is held to the row likelihood through `∂²ℓ/∂η∂ln θ`
            // here and through the criterion in `negative_binomial_laml_tests`.
            let score_along_eta = (at(eta + STEP, tau).log_likelihood[0]
                - at(eta - STEP, tau).log_likelihood[0])
                / (2.0 * STEP);
            for (label, analytic, reference) in [
                ("score", jet.score[0], slope(&|t| score(y, eta, t))),
                ("score, by η", jet.score[0], score_along_eta),
                ("weight", jet.weight[0], slope(&|t| weight(y, eta, t))),
                ("ℓ''", jet.log_likelihood2[0][0], slope(&|t| at(eta, t).log_likelihood[0])),
                ("score''", jet.score2[0][0], slope(&|t| at(eta, t).score[0])),
                ("weight''", jet.weight2[0][0], slope(&|t| at(eta, t).weight[0])),
                ("weight by η", jet.weight_eta[0], along_eta),
            ] {
                assert!(
                    (analytic - reference).abs() <= 1e-6 * (1.0 + reference.abs()),
                    "y {y}, η {eta}, ln θ {tau}, {label}: {analytic:e} against {reference:e}"
                );
            }
        }
    }
}
