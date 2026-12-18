//! A fit's flexible rows at fixed coefficients of its deviations, and the intercept of each row,
//! started from the root its cache holds for the same equation.

use super::timepoint_exact::flex_row::TERMS;
use super::*;

/// The flexible rows of a family at one set of coefficients of its deviations: what all rows of an
/// evaluation share.
pub(crate) struct FlexRows<'a> {
    pub(crate) family: &'a SurvivalMarginalSlopeFamily,
    pub(crate) deviations: Deviations<'a, TERMS>,
    pub(crate) primary: FlexPrimarySlices,
    /// The hash of the frailty scale and of the deviations' coefficients.
    coefficients: Fnv1a,
}

impl SurvivalMarginalSlopeFamily {
    /// The declared finite law that `row`'s calibration averages over, or `None` on the Gaussian law
    /// (gam#2948).
    pub(crate) fn flex_law_grid(&self, row: Option<usize>) -> Result<Option<AnchorGrid<'_>>, String> {
        self.latent_law.as_deref().map(|law| law.scalar_grid(row)).transpose()
    }

    /// The flexible rows at the coefficients of the score warp and of the link deviation.
    pub(crate) fn flex_rows<'a>(
        &'a self,
        beta_h: Option<&'a Array1<f64>>,
        beta_w: Option<&'a Array1<f64>>,
    ) -> Result<FlexRows<'a>, String> {
        self.ensure_scalar_flex_exact_score_geometry("flexible index")?;
        let scale = self.probit_frailty_scale();
        let mut coefficients = Fnv1a::new();
        coefficients.mix_f64(scale);
        coefficients.mix_opt_beta(0xa1, beta_h);
        coefficients.mix_opt_beta(0xa2, beta_w);
        Ok(FlexRows {
            family: self,
            deviations: Deviations::new(
                scale,
                self.score_warp.as_ref().zip(beta_h),
                self.link_dev.as_ref().zip(beta_w),
            )?,
            primary: flex_primary_slices(self),
            coefficients,
        })
    }

    /// The flexible rows at the block states, `None` of a fit without a deviation.
    pub(crate) fn flex_rows_at<'a>(
        &'a self,
        block_states: &'a [ParameterBlockState],
    ) -> Result<Option<FlexRows<'a>>, String> {
        if !self.flex_active() {
            return Ok(None);
        }
        let [beta_h, beta_w] = [self.flex_score_beta(block_states)?, self.flex_link_beta(block_states)?];
        self.flex_rows(beta_h, beta_w).map(Some)
    }
}

impl FlexRows<'_> {
    /// The key of the calibration at the marginal index `q` and the slope. Beside these it holds all
    /// that a row's equation reads except the row's law, which is one for the life of a cache. So equal
    /// keys of a row and a slot mean the same equation, and its cached root is a root of this one.
    pub(crate) fn key(&self, q: f64, slope: f64) -> u64 {
        let mut key = self.coefficients;
        key.mix_f64(q);
        key.mix_f64(slope);
        key.finish_nonzero()
    }

    /// The intercept at the marginal index `q`, and `T_a/T` there, from the index's own solve.
    pub(crate) fn intercept(
        &self,
        q: f64,
        slope: f64,
        slot: Option<(usize, SurvivalInterceptSlotKind)>,
    ) -> Result<(f64, f64), String> {
        // gam#2948: a family anchored on a declared finite law solves the identity on that law.
        let law = self.family.flex_law_grid(slot.map(|(row, _)| row))?;
        let index = self.deviations.at_slope(slope);
        let scale = index.scale;
        let slot = slot
            .zip(self.family.intercept_warm_starts.as_ref())
            .map(|((row, kind), cache)| (row, kind, cache, self.key(q, slope)));
        // Without a cached root the search starts at the root of the row without deviations, on its own
        // law.
        let start = match (slot.and_then(|(row, kind, cache, key)| cache.load(row, kind, key)), law) {
            (Some(root), _) => root,
            (None, Some(grid)) => solve_anchor(q, scale * slope, grid)? / scale,
            (None, None) => q * rigid_observed_scale(slope, scale) / scale,
        };
        let (a, rate) = index.solve(CalibrationLaw::declared(law), q, start)?;
        if let Some((row, kind, cache, key)) = slot {
            cache.store(row, kind, a, key);
        }
        Ok((a, rate))
    }
}
