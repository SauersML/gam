//! The intercept of a survival row, started from the root its cache holds for the same equation.

use super::*;

impl SurvivalMarginalSlopeFamily {
    /// The intercept at the marginal index `q`, and `T_a/T` there, from the index's own solve.
    pub(crate) fn solve_row_survival_intercept_with_slot(
        &self,
        q: f64,
        slope: f64,
        beta_h: Option<&Array1<f64>>,
        beta_w: Option<&Array1<f64>>,
        slot: Option<(usize, SurvivalInterceptSlotKind)>,
    ) -> Result<(f64, f64), String> {
        // gam#2948: a family anchored on a declared finite law solves the identity on that law.
        let law = self.flex_law_grid(slot.map(|(row, _)| row))?;
        let index = self.flex_index(slope, beta_h, beta_w)?;
        let scale = index.scale;
        // The key covers every input of the equation, so a hit is a root of this very equation, and
        // a rejected trust-region trial or a subsampled probe cannot poison another's.
        let key = hash_intercept_warm_start_key(q, slope, scale, law, beta_h, beta_w);
        let slot = slot.zip(self.intercept_warm_starts.as_ref());
        // Without one the search starts at the root of the row without deviations, on its own law.
        let start = match (slot.and_then(|((row, kind), cache)| cache.load(row, kind, key)), law) {
            (Some(root), _) => root,
            (None, Some(grid)) => solve_anchor(q, scale * slope, grid)? / scale,
            (None, None) => q * rigid_observed_scale(slope, scale) / scale,
        };
        let (a, rate) = index.solve(CalibrationLaw::declared(law), q, start)?;
        if let Some(((row, kind), cache)) = slot {
            cache.store(row, kind, a, key);
        }
        Ok((a, rate))
    }
}
