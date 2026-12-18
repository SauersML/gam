//! Where the λ search starts: the data curvature at the cold P-IRLS start, and
//! the start point read from it.

use super::rho_domain::PenaltyRangeGrams;
use super::*;
use gam_problem::OrderedRhoBounds;

impl RemlState<'_> {
    /// The row weights `W` of the data curvature `XᵀWX` that the λ search's
    /// penalized Hessian `XᵀWX + S_λ` starts from: the Fisher working weight
    /// `w·(dμ/dη)²/V(μ)` at the cold P-IRLS start, under the search's likelihood
    /// with every captured λ-search nuisance pinned
    /// ([`pirls::start_working_weights`]). No inner solve runs, so the weights
    /// exist at every ρ, including where the solve refuses; they refuse only when
    /// the start itself is outside the family's domain (a non-positive mean
    /// under a reciprocal link), where no fit exists either.
    pub(crate) fn start_curvature_weights(&self) -> Result<Array1<f64>, EstimationError> {
        let mut pirls_config = self.config.as_pirls_config();
        pirls_config.link_kind = self.runtime_inverse_link();
        self.apply_lambda_search_freezes(&mut pirls_config.likelihood)?;
        pirls::start_working_weights(
            self.x(),
            self.y,
            self.weights,
            self.offset.view(),
            &pirls_config,
        )
    }

    /// The data curvature `X_rᵀWX_r` on each penalty's columns at the start
    /// weights. The λ search's domain and its start point both read it.
    ///
    /// A Gaussian identity fit has the prior weights as its working weights at
    /// every η, so its curvature is the fixed `XᵀWX` every inner solve reads and
    /// no further pass over the rows is made.
    pub(crate) fn start_curvature(&self) -> Result<PenaltyRangeGrams, EstimationError> {
        if let Some(cache) = self.gaussian_fixed_cache_if_eligible() {
            return Ok(PenaltyRangeGrams::from_gram(
                &cache.xtwx_orig,
                &self.canonical_penalties,
            ));
        }
        let weights = self.start_curvature_weights()?;
        PenaltyRangeGrams::from_design(weights.view(), &self.x, &self.canonical_penalties)
            .map_err(EstimationError::LayoutError)
    }

    /// mgcv-style analytic initial smoothing-parameter seed (`initial.sp`).
    ///
    /// For each penalty block `j` this sets
    /// `ρ_j = ln( tr(XᵀWX over block j's columns) / tr(S_j) )` — the
    /// *commensurate-curvature* start that balances the Fisher-information block
    /// against the penalty block, so `λ_j S_j` and the data curvature enter the
    /// penalized Hessian `XᵀWX + λ_j S_j` at the same scale. Because `tr(XᵀWX)`
    /// carries the working-weight magnitude, `exp(ρ_j)` is already the correctly
    /// scaled `λ_j` (no separate weight anchoring needed).
    ///
    /// `W` is the Fisher working weight `w·(dμ/dη)²/V(μ)` at the cold P-IRLS
    /// start ([`Self::start_curvature`]), not the prior weight: only a
    /// working weight makes the seed equivariant under a change of units of
    /// `y`. Rescaling `y → c·y` scales the working weight of a non-log link by a
    /// power of `c` (`μ³/4` for the inverse-Gaussian `1/μ²` link, `μ²` for the
    /// Gamma inverse link) and the optimal `λ` with it; a prior-weight seed
    /// stays put, so in small units it sits on the over-smoothing plateau
    /// `λ → ∞`, where the REML gradient vanishes and the outer solve certifies
    /// the intercept-only fit. The start weight needs no pilot solve, so the
    /// seed exists even where the inner solve at `base` refuses, which is where
    /// a second start matters most.
    ///
    /// This replaces the banned log-λ **grid** prepass (#2069 / #1575): a single
    /// data-derived estimate, no lattice search. A smooth whose penalized
    /// subspace carries little data support has a small `tr(XᵀWX)` there and so
    /// receives a *large* `λ_j` by construction — landing the high-λ
    /// (over-smoothing) basin of a double-penalty null-space smooth (#1266) or a
    /// collapsing-kernel spatial smooth (#1464) analytically, which is exactly
    /// what the grid was bolted on to reach.
    ///
    /// `ρ[j] ↔ canonical_penalties[j]` for the leading smoothing coordinates (the
    /// same 1:1 layout the λ-assembly uses); any trailing ext/ψ coordinates in
    /// `base` are not smoothing parameters and are passed through unchanged.
    /// Returns `None` only when there is no smoothing coordinate to seed.
    /// `curvature` is [`Self::start_curvature`].
    pub(crate) fn analytic_initial_sp_rho(
        &self,
        base: &Array1<f64>,
        bounds: OrderedRhoBounds,
        curvature: &PenaltyRangeGrams,
    ) -> Option<Array1<f64>> {
        let n_pen = self.canonical_penalties.len();
        let n_rho = base.len().min(n_pen);
        if n_rho == 0 {
            return None;
        }
        // `bounds` is ordered by construction (`OrderedRhoBounds`); no defensive
        // swap — an inverted box was refused where the start bounds are built (#2379).
        let mut rho = base.clone();
        for j in 0..n_rho {
            let pen = &self.canonical_penalties[j];
            // tr(S_j): the penalty is PSD, so its trace is the sum of its
            // positive eigenvalues (cached at construction).
            let tr_s: f64 = pen.positive_eigenvalues.iter().sum();
            let start = curvature.diagonal(&pen.col_range).and_then(|diagonal| {
                crate::seeding::commensurate_curvature_rho(
                    diagonal.view(),
                    0..diagonal.len(),
                    tr_s,
                )
            });
            if let Some(rho_j) = start {
                rho[j] = bounds.clamp(rho_j);
            }
        }
        Some(rho)
    }
}
