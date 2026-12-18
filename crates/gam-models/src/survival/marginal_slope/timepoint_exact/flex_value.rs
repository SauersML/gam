//! A flexible row's negative log-likelihood alone, as a trial step reads it.

use super::flex_row::{FlexRowPoint, require_positive_chi};
use super::*;

impl SurvivalMarginalSlopeFamily {
    /// Row `row`'s negative log-likelihood at the fit's current states.
    pub(crate) fn flex_row_value(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
    ) -> Result<f64, String> {
        let q = self.row_dynamic_q_values(row, block_states)?;
        self.flex_row_value_at(row, &self.flex_row_point(row, block_states, [q.q0, q.q1, q.qd1])?)
    }

    /// [`Self::flex_row_value`] at an explicit point: the value of [`Self::flex_row_at`].
    pub(crate) fn flex_row_value_at(
        &self,
        row: usize,
        point: &FlexRowPoint<'_>,
    ) -> Result<f64, String> {
        let FlexRowPoint { q: [q0, q1, qd1], slope, beta_h, beta_w } = *point;
        self.require_rising_index(row, qd1)?;
        let deviations = self.flex_deviations(beta_h, beta_w)?;
        let index = deviations.at_slope(slope);
        let z = self.observed_score_projection(row);
        let intercept = |q: f64, slot: SurvivalInterceptSlotKind| {
            self.solve_row_survival_intercept_with_slot(q, slope, beta_h, beta_w, Some((row, slot)))
        };
        let log_survival = |eta: f64| crate::probability::normal_logcdf(-eta);
        let mut value = 0.0;
        let entry_weight = self.entry_weight(row);
        if entry_weight != 0.0 {
            let (a, _) = intercept(q0, SurvivalInterceptSlotKind::Entry)?;
            value += entry_weight * log_survival(index.at(a, z)[0]);
        }
        let (a, rate) = intercept(q1, SurvivalInterceptSlotKind::Exit)?;
        let [eta, chi, _] = index.at(a, z);
        let event = self.weights[row] * self.event[row];
        let censored = self.weights[row] * (1.0 - self.event[row]);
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
