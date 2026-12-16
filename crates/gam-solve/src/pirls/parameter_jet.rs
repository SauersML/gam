//! Row partials in the parameters of a likelihood that are searched with ρ on
//! the LAML: `(ln σ, ln ν)` of a Student-t response and `ln θ` of a negative
//! binomial.

use super::*;

/// Partials of one row in the parameters `θ` of its likelihood at fixed `η`: of
/// `ℓ`, of its score `u = ∂ℓ/∂η`, and of its observed information
/// `W = −∂²ℓ/∂η²`.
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

impl<const N: usize> Default for ParameterJet<N> {
    fn default() -> Self {
        Self {
            log_likelihood: [0.0; N],
            log_likelihood2: [[0.0; N]; N],
            score: [0.0; N],
            score2: [[0.0; N]; N],
            weight: [0.0; N],
            weight2: [[0.0; N]; N],
            weight_eta: [0.0; N],
        }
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

/// The [`ParameterJet`]s of all rows under their prior weights, by column: the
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
}

impl ParameterColumns {
    pub(crate) fn of<const N: usize>(
        prior_weights: ArrayView1<'_, f64>,
        row: impl Fn(usize) -> Result<ParameterJet<N>, EstimationError> + Sync + Send,
    ) -> Result<Self, EstimationError> {
        let jets = par_certified_rows(prior_weights.len(), |i| {
            if prior_weights[i] == 0.0 { Ok(ParameterJet::default()) } else { row(i) }
        })?;
        let column = |entry: &dyn Fn(&ParameterJet<N>) -> f64| {
            Array1::from_iter(jets.iter().zip(&prior_weights).map(|(jet, w)| w * entry(jet)))
        };
        let first = |of: fn(&ParameterJet<N>) -> &[f64; N]| -> Vec<Array1<f64>> {
            (0..N).map(|i| column(&|jet| of(jet)[i])).collect()
        };
        let second = |of: fn(&ParameterJet<N>) -> &[[f64; N]; N]| -> Vec<Array1<f64>> {
            (0..N * N).map(|ij| column(&|jet| of(jet)[ij / N][ij % N])).collect()
        };
        let totals = |columns: Vec<Array1<f64>>| Array1::from_iter(columns.iter().map(|column| column.sum()));
        Ok(Self {
            log_likelihood: totals(first(|jet| &jet.log_likelihood)),
            log_likelihood2: totals(second(|jet| &jet.log_likelihood2))
                .into_shape_with_order((N, N))
                .expect("N² totals"),
            score: first(|jet| &jet.score),
            score2: second(|jet| &jet.score2),
            weight: first(|jet| &jet.weight),
            weight2: second(|jet| &jet.weight2),
            weight_eta: first(|jet| &jet.weight_eta),
        })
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
