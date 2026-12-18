//! The intercept of a survival row, started from the root its cache holds for the same equation.

use super::timepoint_exact::flex_row::TERMS;
use super::*;

impl SurvivalMarginalSlopeFamily {
    /// The declared finite law that `row`'s calibration averages over, or `None` on the Gaussian law
    /// (gam#2948).
    pub(crate) fn flex_law_grid(&self, row: Option<usize>) -> Result<Option<AnchorGrid<'_>>, String> {
        self.latent_law.as_deref().map(|law| law.scalar_grid(row)).transpose()
    }

    /// Both deviations at their coefficients.
    pub(crate) fn flex_deviations<'a>(
        &'a self,
        beta_h: Option<&'a Array1<f64>>,
        beta_w: Option<&'a Array1<f64>>,
    ) -> Result<Deviations<'a, TERMS>, String> {
        self.ensure_scalar_flex_exact_score_geometry("flexible index")?;
        Deviations::new(
            self.probit_frailty_scale(),
            self.score_warp.as_ref().zip(beta_h),
            self.link_dev.as_ref().zip(beta_w),
        )
    }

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
        let deviations = self.flex_deviations(beta_h, beta_w)?;
        let index = deviations.at_slope(slope);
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
