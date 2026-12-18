//! A flexible row's negative log-likelihood alone, as a trial step reads it.

use super::flex_row::require_positive_chi;
use super::*;

impl FlexRows<'_> {
    /// The value of [`Self::at`].
    pub(crate) fn value(&self, row: usize, q: [f64; 3], slope: f64) -> Result<f64, String> {
        let (family, [q0, q1, qd1]) = (self.family, q);
        family.require_rising_index(row, qd1)?;
        let index = self.deviations.at_slope(slope);
        let z = family.observed_score_projection(row);
        let log_survival = |eta: f64| crate::probability::normal_logcdf(-eta);
        let mut value = 0.0;
        let entry_weight = family.entry_weight(row);
        if entry_weight != 0.0 {
            let (a, _) = self.intercept(q0, slope, Some((row, SurvivalInterceptSlotKind::Entry)))?;
            value += entry_weight * log_survival(index.at(a, z)[0]);
        }
        let (a, rate) = self.intercept(q1, slope, Some((row, SurvivalInterceptSlotKind::Exit)))?;
        let [eta, chi, _] = index.at(a, z);
        let event = family.weights[row] * family.event[row];
        let censored = family.weights[row] * (1.0 - family.event[row]);
        if censored != 0.0 {
            value -= censored * log_survival(eta);
        }
        if event != 0.0 {
            require_positive_chi(row, chi)?;
            // The calibration's slope in the intercept, `|T_a| = |T_a/T|·T` with `T = Φ(−|q₁|)`.
            let log_density = rate.abs().ln() + crate::latent_anchor::smaller_tail_log_target(q1);
            value += event
                * (0.5 * (eta * eta + q1 * q1) + std::f64::consts::TAU.ln() - chi.ln() + log_density
                    - qd1.ln());
        }
        Ok(value)
    }
}
