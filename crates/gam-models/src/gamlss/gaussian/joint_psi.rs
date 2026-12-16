// Real concern-organized submodule of the gamlss family stack.
// Cross-module items are re-exported flat through the parent (`gamlss.rs`),
// so `use super::*;` makes the sibling-concern symbols this module references
// resolve through the parent namespace.
use super::*;
use gam_row_macros::row_atom;

// Stable local coordinates for the Gaussian location-scale row NLL. At the
// expansion point `delta_mu = delta_eta = 0`, the log-b link gives
// `sigma(eta + delta_eta) / sigma(eta) = (1-kappa) + kappa*exp(delta_eta)`.
// The perturbed standardized residual is therefore
// `(standardized_residual - delta_mu*inv_sigma) / scale_ratio`. Every runtime
// constant is already certified by `gaussian_diagonal_row_kernel`, so this one
// expression retains the production extreme-value semantics while build-time
// differentiation emits exact observed H, contracted t3, and contracted t4.
row_atom! {
    pub(crate) fn gaussian_normalized_row [generic, order2_at_zero, third_at_zero, fourth_at_zero](
        delta_mu,
        delta_eta;
        obs_weight: f64,
        standardized_residual: f64,
        inv_sigma: f64,
        kappa: f64
    ) {
        obs_weight * ln((1.0 - kappa) + kappa * exp(delta_eta))
            + 0.5
                * obs_weight
                * (standardized_residual - delta_mu * inv_sigma)
                * (standardized_residual - delta_mu * inv_sigma)
                / ((1.0 - kappa) + kappa * exp(delta_eta))
                / ((1.0 - kappa) + kappa * exp(delta_eta))
    }
}

pub(crate) struct LocationScaleJointPsiDirection {
    pub(crate) block_idx: usize,
    pub(crate) local_idx: usize,
    pub(crate) x_primary_psi: PsiDesignMap,
    pub(crate) x_ls_psi: PsiDesignMap,
    pub(crate) z_primary_psi: Array1<f64>,
    pub(crate) z_ls_psi: Array1<f64>,
}

pub(crate) struct LocationScaleJointPsiSecondDrifts {
    pub(crate) x_primary_ab_action: Option<CustomFamilyPsiSecondDesignAction>,
    pub(crate) x_ls_ab_action: Option<CustomFamilyPsiSecondDesignAction>,
    pub(crate) x_primary_ab: Option<Array2<f64>>,
    pub(crate) x_ls_ab: Option<Array2<f64>>,
    pub(crate) z_primary_ab: Array1<f64>,
    pub(crate) z_ls_ab: Array1<f64>,
}

/// Shared interface that the Gaussian and Binomial location-scale families (and
/// their wiggle variants) expose to the unified joint ψ workspace.
///
/// The four families are structurally identical at the workspace level: each
/// owns two dense block designs (location + log-scale), produces a per-ψ
/// direction, and assembles second-order ψ terms and a ψ-Hessian directional
/// derivative from those parts. They differ only in (1) the family-name
/// fragment in the dense-designs error message, and (2) whether an optional
/// Horvitz–Thompson outer-row subsample is threaded into the per-row weight
/// arrays (Gaussian does; Binomial ignores it and runs the full-data exact
/// path). All four produce the same concrete
/// [`LocationScaleJointPsiDirection`], so the direction is a plain type here,
/// not an associated one. This single trait gives the generic
/// [`LocationScaleJointPsiWorkspace`] one dispatch surface; each family's impl
/// is a thin delegation to inherent methods it already owns.
pub(crate) trait LocationScaleJointPsiFamily: Clone + Send + Sync + 'static {

    /// Family-name fragment used in the workspace's dense-designs error
    /// message so the originating family stays visible after unification.
    const LABEL: &'static str;

    fn ws_policy(&self) -> &gam_runtime::resource::ResourcePolicy;

    fn ws_exact_joint_dense_block_designs<'a>(
        &'a self,
        specs: Option<&'a [ParameterBlockSpec]>,
    ) -> Result<Option<(Cow<'a, Array2<f64>>, Cow<'a, Array2<f64>>)>, String>;

    fn ws_psi_direction(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_index: usize,
        design_loc: &Array2<f64>,
        design_scale: &Array2<f64>,
        policy: &gam_runtime::resource::ResourcePolicy,
    ) -> Result<Option<LocationScaleJointPsiDirection>, String>;

    fn ws_psi_second_order_terms_from_parts(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_a: &LocationScaleJointPsiDirection,
        psi_b: &LocationScaleJointPsiDirection,
        design_loc: &Array2<f64>,
        design_scale: &Array2<f64>,
        subsample: Option<&[crate::outer_subsample::WeightedOuterRow]>,
    ) -> Result<ExactNewtonJointPsiSecondOrderTerms, String>;

    fn ws_psi_hessian_directional_from_parts(
        &self,
        block_states: &[ParameterBlockState],
        psi_dir: &LocationScaleJointPsiDirection,
        d_beta_flat: &Array1<f64>,
        design_loc: &Array2<f64>,
        design_scale: &Array2<f64>,
        subsample: Option<&[crate::outer_subsample::WeightedOuterRow]>,
    ) -> Result<Array2<f64>, String>;

    /// First-order fixed-β ψ terms `V_ψ`, `g_ψ`, `H_ψ` from the workspace's
    /// cached direction, on the workspace's outer row measure.
    ///
    /// `Ok(None)` sends the caller to the family's own
    /// `exact_newton_joint_psi_terms`, which sums every row. A family that
    /// masks its second-order and drift ψ calculus under `subsample` must
    /// implement this too, or its outer ψ gradient pairs a full-data first
    /// derivative with a Horvitz–Thompson value.
    fn ws_psi_first_order_terms_from_parts(
        &self,
        _block_states: &[ParameterBlockState],
        _psi_dir: &LocationScaleJointPsiDirection,
        _design_loc: &Array2<f64>,
        _design_scale: &Array2<f64>,
        _subsample: Option<&[crate::outer_subsample::WeightedOuterRow]>,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiTerms>, String> {
        Ok(None)
    }

    /// Wire label for this family's primary (first) parameter block: `"mu"` for
    /// the Gaussian families, `"threshold"` for the Binomial ones. The shared
    /// direction/drift helpers name it in their diagnostics, so it is the one
    /// token that distinguished four otherwise byte-identical copies.
    const PRIMARY_LABEL: &'static str;

    /// Index of the primary parameter block (each family's `BLOCK_MU` /
    /// `BLOCK_T`). Zero for every family that exists today; carried as a named
    /// const rather than a literal so a family that reorders its blocks cannot
    /// silently disagree with the helpers it delegates to.
    const PRIMARY_BLOCK: usize;

    /// Index of the log-scale block. One for all four families; defaulted so a
    /// family only restates it if that ever stops being true.
    const LOG_SIGMA_BLOCK: usize = 1;

    /// Parameter-block count: two for the location-scale families, three for
    /// the wiggle variants, which append the wiggle block.
    const N_BLOCKS: usize;

    /// Fitted response row count, used to size the per-row ψ parts.
    fn ws_n_obs(&self) -> usize;

    /// Per-ψ joint direction from the already-realised block designs.
    ///
    /// Shared default (#2470): the four families' copies of this body were
    /// identical up to `PRIMARY_BLOCK`, `N_BLOCKS`, `LABEL`, `PRIMARY_LABEL`,
    /// the local name of the primary design, and the order of two fields in
    /// the returned struct literal. Nothing else differed, so there is one
    /// body now and the consts above carry the difference.
    fn exact_newton_joint_psi_direction(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_index: usize,
        x_primary: &Array2<f64>,
        x_ls: &Array2<f64>,
        policy: &gam_runtime::resource::ResourcePolicy,
    ) -> Result<Option<LocationScaleJointPsiDirection>, String> {
        let Some(parts) = locscale_joint_psi_direction_parts(
            block_states,
            derivative_blocks,
            psi_index,
            self.ws_n_obs(),
            x_primary.ncols(),
            x_ls.ncols(),
            Self::PRIMARY_BLOCK,
            Self::LOG_SIGMA_BLOCK,
            Self::N_BLOCKS,
            Self::LABEL,
            Self::PRIMARY_LABEL,
            policy,
        )?
        else {
            return Ok(None);
        };
        Ok(Some(LocationScaleJointPsiDirection {
            block_idx: parts.block_idx,
            local_idx: parts.local_idx,
            z_primary_psi: parts.primary_z,
            z_ls_psi: parts.log_sigma_z,
            x_primary_psi: parts.primary_psi,
            x_ls_psi: parts.log_sigma_psi,
        }))
    }

    /// Second-order ψ design drifts from the already-realised block designs.
    ///
    /// Shared default (#2470): the four copies differed only in `LABEL`,
    /// `PRIMARY_BLOCK`, `PRIMARY_LABEL` and the local name of the primary
    /// design — a byte-identical body otherwise.
    fn exact_newton_joint_psisecond_design_drifts(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_a: &LocationScaleJointPsiDirection,
        psi_b: &LocationScaleJointPsiDirection,
        x_primary: &Array2<f64>,
        x_ls: &Array2<f64>,
    ) -> Result<LocationScaleJointPsiSecondDrifts, String> {
        locscale_joint_psisecond_design_drifts(
            block_states,
            derivative_blocks,
            psi_a,
            psi_b,
            LocScalePsiDriftConfig {
                n: self.ws_n_obs(),
                p_primary: x_primary.ncols(),
                p_log_sigma: x_ls.ncols(),
                primary_block_idx: Self::PRIMARY_BLOCK,
                log_sigma_block_idx: Self::LOG_SIGMA_BLOCK,
                family_name: Self::LABEL,
                primary_label: Self::PRIMARY_LABEL,
                policy: self.ws_policy(),
            },
        )
    }

    /// ψ-Hessian directional derivative from already-realised block designs.
    ///
    /// Shared default (#2470). The four copies differed only in the local name
    /// of the primary design and in a trailing `None`: the Gaussian
    /// location-scale family's inherent `_from_parts` takes an
    /// outer-subsample argument and the other three do not, so only that copy
    /// passed one. Routing through [`Self::ws_psi_hessian_directional_from_parts`]
    /// — which every family already implements and which normalises that
    /// argument — makes the arity uniform without adding a subsample parameter
    /// to the three inherent bodies that deliberately lack one (see the
    /// full-data rationale on the wiggle impls below).
    fn exact_newton_joint_psihessian_directional_derivative_from_designs(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
        x_primary: &Array2<f64>,
        x_ls: &Array2<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let Some(dir_a) = self.exact_newton_joint_psi_direction(
            block_states,
            derivative_blocks,
            psi_index,
            x_primary,
            x_ls,
            self.ws_policy(),
        )?
        else {
            return Ok(None);
        };
        Ok(Some(self.ws_psi_hessian_directional_from_parts(
            block_states,
            &dir_a,
            d_beta_flat,
            x_primary,
            x_ls,
            None,
        )?))
    }

    /// ψ-Hessian directional derivative for a realised spec list.
    ///
    /// Shared default (#2470). Three of the four families already took
    /// `derivative_blocks` directly; `GaussianLocationScaleFamily` alone still
    /// took a `CustomFamilyHyperLayout` and re-checked `family_axis_count()`
    /// before forwarding `design_derivative_blocks()`. That inner check was
    /// unreachable-when-true: this method's only caller, on every family, is
    /// that family's own `CustomFamily` entry point, which performs the
    /// byte-identical check immediately before forwarding. The surviving guard
    /// is the outer one; the signature here is the three-family majority.
    fn exact_newton_joint_psihessian_directional_derivative_for_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let Some((x_primary, x_ls)) = self.ws_exact_joint_dense_block_designs(Some(specs))? else {
            return Ok(None);
        };
        self.exact_newton_joint_psihessian_directional_derivative_from_designs(
            block_states,
            derivative_blocks,
            psi_index,
            d_beta_flat,
            &x_primary,
            &x_ls,
        )
    }
}

impl LocationScaleJointPsiFamily for GaussianLocationScaleFamily {
    const LABEL: &'static str = "GaussianLocationScaleFamily";

    const PRIMARY_LABEL: &'static str = "mu";
    const PRIMARY_BLOCK: usize = Self::BLOCK_MU;
    const N_BLOCKS: usize = 2;

    fn ws_n_obs(&self) -> usize {
        self.y.len()
    }

    fn ws_policy(&self) -> &gam_runtime::resource::ResourcePolicy {
        &self.policy
    }

    fn ws_exact_joint_dense_block_designs<'a>(
        &'a self,
        specs: Option<&'a [ParameterBlockSpec]>,
    ) -> Result<Option<(Cow<'a, Array2<f64>>, Cow<'a, Array2<f64>>)>, String> {
        self.exact_joint_dense_block_designs(specs)
    }

    fn ws_psi_direction(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_index: usize,
        design_loc: &Array2<f64>,
        design_scale: &Array2<f64>,
        policy: &gam_runtime::resource::ResourcePolicy,
    ) -> Result<Option<LocationScaleJointPsiDirection>, String> {
        self.exact_newton_joint_psi_direction(
            block_states,
            derivative_blocks,
            psi_index,
            design_loc,
            design_scale,
            policy,
        )
    }

    fn ws_psi_second_order_terms_from_parts(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_a: &LocationScaleJointPsiDirection,
        psi_b: &LocationScaleJointPsiDirection,
        design_loc: &Array2<f64>,
        design_scale: &Array2<f64>,
        subsample: Option<&[crate::outer_subsample::WeightedOuterRow]>,
    ) -> Result<ExactNewtonJointPsiSecondOrderTerms, String> {
        self.exact_newton_joint_psisecond_order_terms_from_parts(
            block_states,
            derivative_blocks,
            psi_a,
            psi_b,
            design_loc,
            design_scale,
            subsample,
        )
    }

    fn ws_psi_hessian_directional_from_parts(
        &self,
        block_states: &[ParameterBlockState],
        psi_dir: &LocationScaleJointPsiDirection,
        d_beta_flat: &Array1<f64>,
        design_loc: &Array2<f64>,
        design_scale: &Array2<f64>,
        subsample: Option<&[crate::outer_subsample::WeightedOuterRow]>,
    ) -> Result<Array2<f64>, String> {
        self.exact_newton_joint_psihessian_directional_derivative_from_parts(
            block_states,
            psi_dir,
            d_beta_flat,
            design_loc,
            design_scale,
            subsample,
        )
    }

    fn ws_psi_first_order_terms_from_parts(
        &self,
        block_states: &[ParameterBlockState],
        psi_dir: &LocationScaleJointPsiDirection,
        design_loc: &Array2<f64>,
        design_scale: &Array2<f64>,
        subsample: Option<&[crate::outer_subsample::WeightedOuterRow]>,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiTerms>, String> {
        Ok(Some(self.exact_newton_joint_psi_terms_from_parts(
            block_states,
            psi_dir,
            design_loc,
            design_scale,
            subsample,
        )?))
    }
}

impl LocationScaleJointPsiFamily for GaussianLocationScaleWiggleFamily {
    const LABEL: &'static str = "GaussianLocationScaleWiggleFamily";

    const PRIMARY_LABEL: &'static str = "mu";
    const PRIMARY_BLOCK: usize = Self::BLOCK_MU;
    const N_BLOCKS: usize = 3;

    fn ws_n_obs(&self) -> usize {
        self.y.len()
    }

    fn ws_policy(&self) -> &gam_runtime::resource::ResourcePolicy {
        &self.policy
    }

    fn ws_exact_joint_dense_block_designs<'a>(
        &'a self,
        specs: Option<&'a [ParameterBlockSpec]>,
    ) -> Result<Option<(Cow<'a, Array2<f64>>, Cow<'a, Array2<f64>>)>, String> {
        self.exact_joint_dense_block_designs(specs)
    }

    fn ws_psi_direction(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_index: usize,
        design_loc: &Array2<f64>,
        design_scale: &Array2<f64>,
        policy: &gam_runtime::resource::ResourcePolicy,
    ) -> Result<Option<LocationScaleJointPsiDirection>, String> {
        self.exact_newton_joint_psi_direction(
            block_states,
            derivative_blocks,
            psi_index,
            design_loc,
            design_scale,
            policy,
        )
    }

    fn ws_psi_second_order_terms_from_parts(
        &self,
        block_states: &[ParameterBlockState],
        derivative_blocks: &[Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>],
        psi_a: &LocationScaleJointPsiDirection,
        psi_b: &LocationScaleJointPsiDirection,
        design_loc: &Array2<f64>,
        design_scale: &Array2<f64>,
        subsample_rows: Option<&[crate::outer_subsample::WeightedOuterRow]>,
    ) -> Result<ExactNewtonJointPsiSecondOrderTerms, String> {
        // This path runs full-data (see the rationale below), but a mask that
        // cannot even index into the design is a caller defect rather than a
        // deliberate full-data choice.
        if let Some(rows) = subsample_rows {
            if rows.len() > design_loc.nrows() {
                return Err(format!(
                    "ws_psi_second_order_terms_from_parts: {} weighted outer rows for a \
                     {}-row design",
                    rows.len(),
                    design_loc.nrows()
                ));
            }
        }
        // Wiggle ψ path: full-data exact (= trivially unbiased). The outer
        // score remains unbiased without touching this path: HT-unbiased LL
        // (`log_likelihood_only_with_options`) + HT-unbiased ρ-Hessian
        // (`exact_newton_joint_hessian_workspace_with_options`) +
        // exact-unbiased ψ (this path) = unbiased.
        self.exact_newton_joint_psisecond_order_terms_from_parts(
            block_states,
            derivative_blocks,
            psi_a,
            psi_b,
            design_loc,
            design_scale,
        )
    }

    fn ws_psi_hessian_directional_from_parts(
        &self,
        block_states: &[ParameterBlockState],
        psi_dir: &LocationScaleJointPsiDirection,
        d_beta_flat: &Array1<f64>,
        design_loc: &Array2<f64>,
        design_scale: &Array2<f64>,
        subsample_rows: Option<&[crate::outer_subsample::WeightedOuterRow]>,
    ) -> Result<Array2<f64>, String> {
        // Same full-data rationale, same shape precondition on the mask.
        if let Some(rows) = subsample_rows {
            if rows.len() > design_loc.nrows() {
                return Err(format!(
                    "ws_psi_hessian_directional_from_parts: {} weighted outer rows for a \
                     {}-row design",
                    rows.len(),
                    design_loc.nrows()
                ));
            }
        }
        self.exact_newton_joint_psihessian_directional_derivative_from_parts(
            block_states,
            psi_dir,
            d_beta_flat,
            design_loc,
            design_scale,
        )
    }
}

/// Generic joint exact-Newton ψ workspace shared by every location-scale
/// family (Gaussian / Binomial, with or without a wiggle block) via the
/// [`LocationScaleJointPsiFamily`] trait.
///
/// The workspace owns the two dense block designs as `Arc<Array2<f64>>` (the
/// per-family `ws_exact_joint_dense_block_designs` hands back a `Cow`, which is
/// materialized once here), the per-ψ direction cache, and an optional
/// Horvitz–Thompson outer-row subsample. When the subsample is `Some`, every
/// per-row weight array produced inside the second-order ψ Hessian and the
/// ψ-Hessian directional-derivative computations is masked: each sampled row's
/// contribution is scaled by `WeightedOuterRow.weight = 1/π_i` and non-sampled
/// rows are zeroed. Because every downstream assembly is row-linear in those
/// arrays, the resulting ψ score and ψ Hessian remain unbiased estimators of
/// the full-data quantities. Families that do not thread the subsample (the
/// Binomial families) construct with `new` and the field stays `None`.
pub(crate) struct LocationScaleJointPsiWorkspace<F: LocationScaleJointPsiFamily> {
    pub(crate) family: F,
    pub(crate) block_states: Vec<ParameterBlockState>,
    pub(crate) derivative_blocks: Vec<Vec<CustomFamilyBlockPsiDerivative>>,
    pub(crate) design_loc: Arc<Array2<f64>>,
    pub(crate) design_scale: Arc<Array2<f64>>,
    pub(crate) psi_directions: ExactNewtonJointPsiDirectCache<LocationScaleJointPsiDirection>,
    pub(crate) outer_score_subsample: Option<Arc<crate::outer_subsample::OuterScoreSubsample>>,
}

impl<F: LocationScaleJointPsiFamily> LocationScaleJointPsiWorkspace<F> {
    pub(crate) fn new(
        family: F,
        block_states: Vec<ParameterBlockState>,
        specs: &[ParameterBlockSpec],
        derivative_blocks: Vec<Vec<CustomFamilyBlockPsiDerivative>>,
    ) -> Result<Self, String> {
        Self::new_with_subsample(family, block_states, specs, derivative_blocks, None)
    }

    pub(crate) fn new_with_subsample(
        family: F,
        block_states: Vec<ParameterBlockState>,
        specs: &[ParameterBlockSpec],
        derivative_blocks: Vec<Vec<CustomFamilyBlockPsiDerivative>>,
        outer_score_subsample: Option<Arc<crate::outer_subsample::OuterScoreSubsample>>,
    ) -> Result<Self, String> {
        let Some((design_loc, design_scale)) =
            family.ws_exact_joint_dense_block_designs(Some(specs))?
        else {
            return Err(GamlssError::UnsupportedConfiguration {
                reason: format!(
                    "{} exact joint psi workspace requires dense block designs",
                    F::LABEL,
                ),
            }
            .into());
        };
        let design_loc = shared_dense_arc(design_loc.as_ref());
        let design_scale = shared_dense_arc(design_scale.as_ref());
        let psi_dim = derivative_blocks.iter().map(Vec::len).sum();
        Ok(Self {
            family,
            block_states,
            derivative_blocks,
            design_loc,
            design_scale,
            psi_directions: ExactNewtonJointPsiDirectCache::new(psi_dim),
            outer_score_subsample,
        })
    }

    pub(crate) fn psi_direction(
        &self,
        psi_index: usize,
    ) -> Result<Option<Arc<LocationScaleJointPsiDirection>>, String> {
        self.psi_directions
            .get_or_try_init(psi_index, || {
                self.family
                    .ws_psi_direction(
                        &self.block_states,
                        &self.derivative_blocks,
                        psi_index,
                        self.design_loc.as_ref(),
                        self.design_scale.as_ref(),
                        self.family.ws_policy(),
                    )
                    .map_err(gam_problem::CustomFamilyError::trial_point)
            })
            // Display boundary (gam#2689): this accessor's `String` is the
            // family-local currency shared with `GamlssError`.
            .map_err(|error| error.to_string())
    }

    pub(crate) fn subsample_rows(&self) -> Option<&[crate::outer_subsample::WeightedOuterRow]> {
        self.outer_score_subsample
            .as_ref()
            .map(|s| s.rows.as_ref().as_slice())
    }
}

impl<F> ExactNewtonJointPsiWorkspace for LocationScaleJointPsiWorkspace<F>
where
    F: LocationScaleJointPsiFamily,
{
    fn first_order_terms(
        &self,
        psi_index: usize,
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiTerms>, String> {
        let Some(dir) = self.psi_direction(psi_index)? else {
            return Ok(None);
        };
        self.family.ws_psi_first_order_terms_from_parts(
            &self.block_states,
            dir.as_ref(),
            self.design_loc.as_ref(),
            self.design_scale.as_ref(),
            self.subsample_rows(),
        )
    }

    fn second_order_terms(
        &self,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<ExactNewtonJointPsiSecondOrderTerms>, String> {
        let Some(dir_i) = self.psi_direction(psi_i)? else {
            return Ok(None);
        };
        let Some(dir_j) = self.psi_direction(psi_j)? else {
            return Ok(None);
        };
        Ok(Some(self.family.ws_psi_second_order_terms_from_parts(
            &self.block_states,
            &self.derivative_blocks,
            dir_i.as_ref(),
            dir_j.as_ref(),
            self.design_loc.as_ref(),
            self.design_scale.as_ref(),
            self.subsample_rows(),
        )?))
    }

    fn hessian_directional_derivative(
        &self,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<gam_problem::DriftDerivResult>, String> {
        let Some(dir) = self.psi_direction(psi_index)? else {
            return Ok(None);
        };
        Ok(Some(gam_problem::DriftDerivResult::Dense(
            self.family.ws_psi_hessian_directional_from_parts(
                &self.block_states,
                dir.as_ref(),
                d_beta_flat,
                self.design_loc.as_ref(),
                self.design_scale.as_ref(),
                self.subsample_rows(),
            )?,
        )))
    }
}

pub(crate) type GaussianLocationScaleExactNewtonJointPsiWorkspace =
    LocationScaleJointPsiWorkspace<GaussianLocationScaleFamily>;

pub(crate) type GaussianLocationScaleWiggleExactNewtonJointPsiWorkspace =
    LocationScaleJointPsiWorkspace<GaussianLocationScaleWiggleFamily>;

#[derive(Clone)]
pub struct GaussianJointRowScalars {
    pub(crate) obs_weight: Array1<f64>,
    /// Stable `(y - mu) / sigma` at the expansion point.
    pub(crate) standardized_residual: Array1<f64>,
    /// Stable `1 / sigma` at the expansion point.
    pub(crate) inv_sigma: Array1<f64>,
    /// κ = (dσ/dη_ls)/σ for the active sigma link.
    /// The cross Hessian block H_{μ,ls} carries an overall κ factor and the
    /// scale-scale block H_{ls,ls} carries κ².
    pub(crate) kappa: Array1<f64>,
}

impl GaussianJointRowScalars {
    #[inline(always)]
    pub(crate) fn row(&self, row: usize) -> GaussianLsRow {
        GaussianLsRow {
            obs_weight: self.obs_weight[row],
            standardized_residual: self.standardized_residual[row],
            inv_sigma: self.inv_sigma[row],
            kappa: self.kappa[row],
        }
    }
}

/// One row of [`gaussian_normalized_row`] at its expansion point.
#[derive(Clone, Copy)]
pub(crate) struct GaussianLsRow {
    obs_weight: f64,
    standardized_residual: f64,
    inv_sigma: f64,
    kappa: f64,
}

impl GaussianLsRow {
    #[inline(always)]
    pub(crate) fn order2(&self) -> gam_math::jet_scalar::StaticOrder2Atom<2, 3, 3, 7> {
        gaussian_normalized_row_order2_at_zero(
            self.obs_weight,
            self.standardized_residual,
            self.inv_sigma,
            self.kappa,
        )
    }
}

impl ChannelRow<2> for GaussianLsRow {
    const TAYLOR_ORDER: [i32; 2] = [0, 0];

    #[inline(always)]
    fn gradient_hessian(&self) -> ([f64; 2], [[f64; 2]; 2]) {
        let atom = self.order2();
        (
            atom.gradient(),
            std::array::from_fn(|c| std::array::from_fn(|d| atom.hessian_at(c, d))),
        )
    }

    #[inline(always)]
    fn third(&self, z: &[f64; 2]) -> [[f64; 2]; 2] {
        gaussian_normalized_row_third_contracted_at_zero(
            self.obs_weight,
            self.standardized_residual,
            self.inv_sigma,
            self.kappa,
            z,
        )
    }

    #[inline(always)]
    fn fourth(&self, z: &[f64; 2], w: &[f64; 2]) -> [[f64; 2]; 2] {
        gaussian_normalized_row_fourth_contracted_at_zero(
            self.obs_weight,
            self.standardized_residual,
            self.inv_sigma,
            self.kappa,
            z,
            w,
        )
    }
}

/// Production [`gam_math::jet_tower::RowProgram`] for the normalized Gaussian
/// location-scale row NLL.
///
/// The program borrows the exact certified row constants consumed by the live
/// observed-Hessian and directional-weight paths. Its generic evaluator and
/// those specialized order-2/third/fourth paths are emitted from the same
/// `gaussian_normalized_row` declaration, so the parity oracle cannot retain
/// an independent copy of the likelihood expression.
pub struct GaussianJointRowProgram<'a> {
    rows: &'a GaussianJointRowScalars,
}

impl<'a> GaussianJointRowProgram<'a> {
    /// Bind the generic row program to one certified production scalar batch.
    pub fn new(rows: &'a GaussianJointRowScalars) -> Self {
        Self { rows }
    }

    fn require_row(&self, row: usize) -> Result<(), String> {
        if row >= self.rows.obs_weight.len() {
            return Err(format!(
                "GaussianJointRowProgram row {row} out of range for {} rows",
                self.rows.obs_weight.len()
            ));
        }
        Ok(())
    }
}

impl gam_math::jet_tower::RowProgram<2> for GaussianJointRowProgram<'_> {
    fn n_rows(&self) -> usize {
        self.rows.obs_weight.len()
    }

    fn primaries(&self, row: usize) -> Result<[f64; 2], String> {
        self.require_row(row)?;
        Ok([0.0, 0.0])
    }

    fn eval<S: gam_math::jet_scalar::JetScalar<2>>(
        &self,
        row: usize,
        p: &[S; 2],
    ) -> Result<S, String> {
        self.require_row(row)?;
        Ok(gaussian_normalized_row(
            &p[0],
            &p[1],
            self.rows.obs_weight[row],
            self.rows.standardized_residual[row],
            self.rows.inv_sigma[row],
            self.rows.kappa[row],
        ))
    }
}

pub(crate) fn gaussian_jointrow_scalars(
    y: &Array1<f64>,
    etamu: &Array1<f64>,
    eta_ls: &Array1<f64>,
    weights: &Array1<f64>,
    sigma_floor: f64,
) -> Result<GaussianJointRowScalars, String> {
    let nobs = y.len();
    if etamu.len() != nobs || eta_ls.len() != nobs || weights.len() != nobs {
        return Err(GamlssError::DimensionMismatch {
            reason: "Gaussian joint row scalar input size mismatch".to_string(),
        }
        .into());
    }
    let mut obs_weight = Array1::<f64>::uninit(nobs);
    let mut standardized_residual = Array1::<f64>::uninit(nobs);
    let mut inv_sigma = Array1::<f64>::uninit(nobs);
    let mut kappa = Array1::<f64>::uninit(nobs);
    let ln2pi = (2.0 * std::f64::consts::PI).ln();
    // Compute into an indexed temporary first. Parallel collection preserves
    // row order; scanning the results afterward reports the smallest failing
    // row deterministically and publishes no partially initialized scalar set.
    let certified: Vec<Result<GaussianDiagonalRowKernel, String>> = (0..nobs)
        .into_par_iter()
        .map(|i| {
            gaussian_diagonal_row_kernel(i, y[i], etamu[i], eta_ls[i], weights[i], sigma_floor, ln2pi)
        })
        .collect();
    for (i, row) in certified.into_iter().enumerate() {
        let row = row?;
        obs_weight[i].write(weights[i]);
        standardized_residual[i].write(row.standardized_residual);
        inv_sigma[i].write(row.inv_sigma);
        kappa[i].write(row.kappa);
    }
    // SAFETY: every `MaybeUninit` slot in each of these arrays was written
    // exactly once in the `for i in 0..nobs` loop above; no slot is read,
    // moved, or dropped before this point.
    let (obs_weight, standardized_residual, inv_sigma, kappa) = unsafe {
        (
            obs_weight.assume_init(),
            standardized_residual.assume_init(),
            inv_sigma.assume_init(),
            kappa.assume_init(),
        )
    };
    Ok(GaussianJointRowScalars {
        obs_weight,
        standardized_residual,
        inv_sigma,
        kappa,
    })
}

/// Live third-order observed-Hessian contraction emitted from the same stable
/// [`gaussian_normalized_row`] expression as the observed Hessian.
pub(crate) fn gaussian_joint_first_directionalweights(
    scalars: &GaussianJointRowScalars,
    dotmu: &Array1<f64>,
    dot_eta: &Array1<f64>,
) -> (Array1<f64>, Array1<f64>, Array1<f64>) {
    let nobs = scalars.obs_weight.len();
    let mut w_u = Array1::<f64>::zeros(nobs);
    let mut c_u = Array1::<f64>::zeros(nobs);
    let mut d_u = Array1::<f64>::zeros(nobs);
    for i in 0..nobs {
        let matrix = scalars.row(i).third(&[dotmu[i], dot_eta[i]]);
        w_u[i] = matrix[0][0];
        c_u[i] = matrix[0][1];
        d_u[i] = matrix[1][1];
    }
    (w_u, c_u, d_u)
}

/// Live fourth-order observed-Hessian contraction emitted from the same stable
/// [`gaussian_normalized_row`] expression as every lower curvature channel.
pub(crate) fn gaussian_jointsecond_directionalweights(
    scalars: &GaussianJointRowScalars,
    dotmu_u: &Array1<f64>,
    dot_eta_u: &Array1<f64>,
    dotmuv: &Array1<f64>,
    dot_etav: &Array1<f64>,
) -> (Array1<f64>, Array1<f64>, Array1<f64>) {
    let nobs = scalars.obs_weight.len();
    let mut w_uv = Array1::<f64>::zeros(nobs);
    let mut c_uv = Array1::<f64>::zeros(nobs);
    let mut d_uv = Array1::<f64>::zeros(nobs);
    for i in 0..nobs {
        let matrix = scalars
            .row(i)
            .fourth(&[dotmu_u[i], dot_eta_u[i]], &[dotmuv[i], dot_etav[i]]);
        w_uv[i] = matrix[0][0];
        c_uv[i] = matrix[0][1];
        d_uv[i] = matrix[1][1];
    }
    (w_uv, c_uv, d_uv)
}

/// Canonical Gaussian location-scale OBSERVED joint-Hessian row coefficients
/// `(mm, ml, ll)` — the SINGLE source of truth for this curvature, shared by
/// every representation that assembles the value Hessian (the dense
/// `exact_newton_joint_hessian_from_designs` and the matrix-free
/// `GaussianLocationScaleHessianWorkspace`). Exact second derivatives of the
/// row NLL (`r = y−μ`, `w = a/σ²`, `m = rw`, `n = r²w`, `κ = dlogσ/dη`):
///   `mm = ∂²ℓ/∂η_μ²      = w`             (observed ≡ expected — exact),
///   `ml = ∂²ℓ/∂η_μ∂η_ls  = 2κm`           (expectation 0 at the truth),
///   `ll = ∂²ℓ/∂η_ls²     = κ′(a−n) + 2κ²n` (expectation 2κ²a).
/// The LAML criterion `−½log|H+S|` requires the OBSERVED penalized Hessian at
/// β̂ (Wood–Pya–Säfken 2016): the earlier block-Fisher object (#684/#566)
/// zeroed `ml` and expected `ll`, which drops the cross-block Schur deficit
/// `H_σμ(H_μμ+S_μ)⁻¹H_μσ` and the fitted-residual shrinkage `E[n̂]≈a(1−h_μ)`
/// — both overstate σ-block information and bias λ̂_σ upward on the flat scale
/// surface (#1561: log-σ over-smoothing; same dof genus as #2133). At a
/// true-null/flat σ surface `n→a`, `m→0`, so observed → Fisher and null
/// behavior is unchanged (SPEC: defaults recover the null). Indefiniteness of
/// the observed joint Hessian is handled by the existing #365 modified-Newton
/// reflection on the inner path and the spectral PD-floor on the criterion
/// log-det. Routing every path through this one constructor keeps the #684
/// cross-block drift structurally impossible.
pub(crate) fn gaussian_locscale_observed_joint_row_coeffs(
    rows: &GaussianJointRowScalars,
) -> (Array1<f64>, Array1<f64>, Array1<f64>) {
    let n = rows.obs_weight.len();
    let mut mm = Array1::<f64>::zeros(n);
    let mut ml = Array1::<f64>::zeros(n);
    let mut ll = Array1::<f64>::zeros(n);
    for row in 0..n {
        let atom = rows.row(row).order2();
        mm[row] = atom.hessian_at(0, 0);
        ml[row] = atom.hessian_at(0, 1);
        ll[row] = atom.hessian_at(1, 1);
    }
    (mm, ml, ll)
}

pub(crate) fn gaussian_joint_hessian_from_designs(
    xmu: &DenseOrOperator<'_>,
    x_ls: &DenseOrOperator<'_>,
    hmumu_coeff: &Array1<f64>,
    hmu_ls_coeff: &Array1<f64>,
    h_ls_ls_coeff: &Array1<f64>,
) -> Result<Array2<f64>, String> {
    if xmu.nrows() != hmumu_coeff.len()
        || xmu.nrows() != hmu_ls_coeff.len()
        || xmu.nrows() != h_ls_ls_coeff.len()
        || x_ls.nrows() != xmu.nrows()
    {
        return Err(GamlssError::DimensionMismatch { reason: format!(
            "gaussian_joint_hessian_from_designs dimension mismatch: xmu {}x{}, x_ls {}x{}, coeffs {}/{}/{}",
            xmu.nrows(),
            xmu.ncols(),
            x_ls.nrows(),
            x_ls.ncols(),
            hmumu_coeff.len(),
            hmu_ls_coeff.len(),
            h_ls_ls_coeff.len()
        ) }.into());
    }

    let n = xmu.nrows();
    let pmu = xmu.ncols();
    let p_ls = x_ls.ncols();
    let total = pmu + p_ls;
    let mut out = Array2::<f64>::zeros((total, total));
    for rows in exact_design_row_chunks(n, pmu.max(p_ls)) {
        let xmu_chunk = xmu.row_chunk(rows.clone())?;
        let xls_chunk = x_ls.row_chunk(rows.clone())?;
        let hmumu = hmumu_coeff.slice(s![rows.clone()]);
        let hmu_ls = hmu_ls_coeff.slice(s![rows.clone()]);
        let h_ls_ls = h_ls_ls_coeff.slice(s![rows.clone()]);
        let chunk_hessian =
            fast_joint_hessian_2x2(&xmu_chunk, &xls_chunk, &hmumu, &hmu_ls, &h_ls_ls);
        out += &chunk_hessian;
    }
    Ok(out)
}

#[cfg(test)]
mod observed_single_source_oracle_tests {
    //! #932 doctrine oracle for the generated Gaussian location-scale row
    //! program and its OBSERVED joint-Hessian tower.
    //!
    //! Every non-wiggle live score/Hessian/ψ channel is a chain-rule projection
    //! of the symbolic order2/third/fourth lowerings emitted from
    //! `gaussian_normalized_row`. The generic nested-jet evaluator and the
    //! likelihood-only finite differences below are independent witnesses.
    //!
    //! MECHANICAL SOURCE (no hand math reused):
    //!  * The per-row negative log-likelihood is `ρ(μ,η)=−ℓ(μ,η)`, evaluated by
    //!    the production row kernel `gaussian_diagonal_row_kernel`.
    //!  * Its OBSERVED 2×2 Hessian in `(μ,η_ls)` and every directional chain are
    //!    taken by central finite differences of that likelihood alone.

    use super::*;
    use ndarray::array;

    /// The σ floor b these oracles evaluate the link at. The identities they
    /// check hold for every b > 0; a fixed fixture value keeps κ = e^η/(b+e^η)
    /// below 1 so the link's curvature terms are exercised.
    const ORACLE_SIGMA_FLOOR: f64 = 0.01;

    /// Row negative log-likelihood from the production kernel (likelihood only,
    /// no curvature coefficients involved).
    fn row_nll(y: f64, mu: f64, eta_ls: f64, a: f64) -> f64 {
        let ln2pi = (2.0 * std::f64::consts::PI).ln();
        -gaussian_diagonal_row_kernel(0, y, mu, eta_ls, a, ORACLE_SIGMA_FLOOR, ln2pi)
            .expect("representable Gaussian oracle row")
            .log_likelihood
    }

    fn gradient_fd(y: f64, mu: f64, eta_ls: f64, a: f64, h: f64) -> [f64; 2] {
        [
            (row_nll(y, mu + h, eta_ls, a) - row_nll(y, mu - h, eta_ls, a)) / (2.0 * h),
            (row_nll(y, mu, eta_ls + h, a) - row_nll(y, mu, eta_ls - h, a)) / (2.0 * h),
        ]
    }

    /// Observed 2×2 Hessian of the row NLL in `(μ, η_ls)` by central FD.
    /// Returns `(H_μμ, H_{μ,ls}, H_{ls,ls})`.
    fn observed_hessian_fd(y: f64, mu: f64, eta_ls: f64, a: f64, h: f64) -> (f64, f64, f64) {
        let hmm = (row_nll(y, mu + h, eta_ls, a) - 2.0 * row_nll(y, mu, eta_ls, a)
            + row_nll(y, mu - h, eta_ls, a))
            / (h * h);
        let hll = (row_nll(y, mu, eta_ls + h, a) - 2.0 * row_nll(y, mu, eta_ls, a)
            + row_nll(y, mu, eta_ls - h, a))
            / (h * h);
        let hml = (row_nll(y, mu + h, eta_ls + h, a)
            - row_nll(y, mu + h, eta_ls - h, a)
            - row_nll(y, mu - h, eta_ls + h, a)
            + row_nll(y, mu - h, eta_ls - h, a))
            / (4.0 * h * h);
        (hmm, hml, hll)
    }

    fn hessian_fd(y: f64, mu: f64, eta_ls: f64, a: f64, h: f64) -> [[f64; 2]; 2] {
        let (mm, ml, ll) = observed_hessian_fd(y, mu, eta_ls, a, h);
        [[mm, ml], [ml, ll]]
    }

    fn path_point(
        base: [f64; 2],
        direction_a: [f64; 2],
        direction_b: [f64; 2],
        direction_ab: [f64; 2],
        s: f64,
        t: f64,
    ) -> [f64; 2] {
        [
            base[0] + s * direction_a[0] + t * direction_b[0] + s * t * direction_ab[0],
            base[1] + s * direction_a[1] + t * direction_b[1] + s * t * direction_ab[1],
        ]
    }

    fn mixed_value_fd(
        y: f64,
        base: [f64; 2],
        a: f64,
        direction_a: [f64; 2],
        direction_b: [f64; 2],
        direction_ab: [f64; 2],
        h: f64,
    ) -> f64 {
        let pp = path_point(base, direction_a, direction_b, direction_ab, h, h);
        let pm = path_point(base, direction_a, direction_b, direction_ab, h, -h);
        let mp = path_point(base, direction_a, direction_b, direction_ab, -h, h);
        let mm = path_point(base, direction_a, direction_b, direction_ab, -h, -h);
        (row_nll(y, pp[0], pp[1], a) - row_nll(y, pm[0], pm[1], a) - row_nll(y, mp[0], mp[1], a)
            + row_nll(y, mm[0], mm[1], a))
            / (4.0 * h * h)
    }

    fn mixed_gradient_fd(
        y: f64,
        base: [f64; 2],
        a: f64,
        direction_a: [f64; 2],
        direction_b: [f64; 2],
        direction_ab: [f64; 2],
        outer_h: f64,
        inner_h: f64,
    ) -> [f64; 2] {
        let pp = path_point(
            base,
            direction_a,
            direction_b,
            direction_ab,
            outer_h,
            outer_h,
        );
        let pm = path_point(
            base,
            direction_a,
            direction_b,
            direction_ab,
            outer_h,
            -outer_h,
        );
        let mp = path_point(
            base,
            direction_a,
            direction_b,
            direction_ab,
            -outer_h,
            outer_h,
        );
        let mm = path_point(
            base,
            direction_a,
            direction_b,
            direction_ab,
            -outer_h,
            -outer_h,
        );
        let gpp = gradient_fd(y, pp[0], pp[1], a, inner_h);
        let gpm = gradient_fd(y, pm[0], pm[1], a, inner_h);
        let gmp = gradient_fd(y, mp[0], mp[1], a, inner_h);
        let gmm = gradient_fd(y, mm[0], mm[1], a, inner_h);
        std::array::from_fn(|axis| {
            (gpp[axis] - gpm[axis] - gmp[axis] + gmm[axis]) / (4.0 * outer_h * outer_h)
        })
    }

    fn mixed_hessian_fd(
        y: f64,
        base: [f64; 2],
        a: f64,
        direction_a: [f64; 2],
        direction_b: [f64; 2],
        direction_ab: [f64; 2],
        outer_h: f64,
        inner_h: f64,
    ) -> [[f64; 2]; 2] {
        let pp = path_point(
            base,
            direction_a,
            direction_b,
            direction_ab,
            outer_h,
            outer_h,
        );
        let pm = path_point(
            base,
            direction_a,
            direction_b,
            direction_ab,
            outer_h,
            -outer_h,
        );
        let mp = path_point(
            base,
            direction_a,
            direction_b,
            direction_ab,
            -outer_h,
            outer_h,
        );
        let mm = path_point(
            base,
            direction_a,
            direction_b,
            direction_ab,
            -outer_h,
            -outer_h,
        );
        let hpp = hessian_fd(y, pp[0], pp[1], a, inner_h);
        let hpm = hessian_fd(y, pm[0], pm[1], a, inner_h);
        let hmp = hessian_fd(y, mp[0], mp[1], a, inner_h);
        let hmm = hessian_fd(y, mm[0], mm[1], a, inner_h);
        std::array::from_fn(|row| {
            std::array::from_fn(|column| {
                (hpp[row][column] - hpm[row][column] - hmp[row][column] + hmm[row][column])
                    / (4.0 * outer_h * outer_h)
            })
        })
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64, label: &str) {
        let band = tolerance * actual.abs().max(expected.abs()).max(1.0);
        assert!(
            (actual - expected).abs() <= band,
            "{label}: actual={actual:+.15e} expected={expected:+.15e} band={band:.3e}"
        );
    }

    fn assert_matrix_close(
        actual: &[[f64; 2]; 2],
        expected: &[[f64; 2]; 2],
        tolerance: f64,
        label: &str,
    ) {
        for row in 0..2 {
            for column in 0..2 {
                assert_close(
                    actual[row][column],
                    expected[row][column],
                    tolerance,
                    &format!("{label}[{row},{column}]"),
                );
            }
        }
    }

    /// Production observed joint-Hessian coefficients for a single row.
    fn production_observed_row(y: f64, mu: f64, eta_ls: f64, a: f64) -> (f64, f64, f64) {
        let rows = gaussian_jointrow_scalars(&array![y], &array![mu], &array![eta_ls], &array![a], ORACLE_SIGMA_FLOOR)
            .expect("row scalars");
        let (mm, ml, ll) = gaussian_locscale_observed_joint_row_coeffs(&rows);
        (mm[0], ml[0], ll[0])
    }

    #[test]
    fn generated_gaussian_row_matches_generic_nested_jet_932() {
        use gam_math::jet_tower::{
            program_fourth_contracted, program_row_kernel, program_third_contracted,
        };

        let rows =
            gaussian_jointrow_scalars(&array![0.55], &array![0.3], &array![-0.4], &array![1.7], ORACLE_SIGMA_FLOOR)
                .expect("row scalars");
        let program = GaussianJointRowProgram::new(&rows);
        let direction_a = [0.5, -0.7];
        let direction_b = [-0.3, 0.8];

        let atom = rows.row(0).order2();
        let (jet_value, jet_score, jet_hessian) =
            program_row_kernel(&program, 0).expect("generic order2");
        assert_close(atom.value(), jet_value, 1e-12, "row value");
        for axis in 0..2 {
            assert_close(
                atom.gradient()[axis],
                jet_score[axis],
                1e-12,
                &format!("row score[{axis}]"),
            );
        }
        let generated_hessian = [
            [atom.hessian_at(0, 0), atom.hessian_at(0, 1)],
            [atom.hessian_at(1, 0), atom.hessian_at(1, 1)],
        ];
        assert_matrix_close(&generated_hessian, &jet_hessian, 1e-12, "row Hessian");

        let jet_third_a =
            program_third_contracted(&program, 0, &direction_a).expect("generic third a");
        let jet_fourth_ab = program_fourth_contracted(&program, 0, &direction_a, &direction_b)
            .expect("generic fourth ab");
        assert_matrix_close(
            &rows.row(0).third(&direction_a),
            &jet_third_a,
            1e-9,
            "generated dH",
        );
        assert_matrix_close(
            &rows.row(0).fourth(&direction_a, &direction_b),
            &jet_fourth_ab,
            1e-9,
            "generated d2H",
        );
    }

    #[test]
    fn gaussian_motion_terms_match_likelihood_finite_differences_932() {
        let y = 0.55;
        let base = [0.3, -0.4];
        let weight = 1.7;
        let direction_a = [0.5, -0.7];
        let direction_b = [-0.3, 0.8];
        let direction_ab = [0.2, -0.15];
        let drift = [0.6, 0.25];
        let psi = [-0.4, 0.75];
        let rows = gaussian_jointrow_scalars(
            &array![y],
            &array![base[0]],
            &array![base[1]],
            &array![weight],
            ORACLE_SIGMA_FLOOR,
        )
        .expect("row scalars");
        let atom = rows.row(0).order2();

        let normalized_value =
            0.5 * weight * rows.standardized_residual[0] * rows.standardized_residual[0];
        assert_close(
            atom.value(),
            normalized_value,
            1e-12,
            "normalized row value",
        );
        let score_fd = gradient_fd(y, base[0], base[1], weight, 2e-5);
        let hessian_fd0 = hessian_fd(y, base[0], base[1], weight, 1e-3);
        for axis in 0..2 {
            assert_close(
                atom.gradient()[axis],
                score_fd[axis],
                2e-8,
                &format!("score FD {axis}"),
            );
        }
        let atom_hessian = [
            [atom.hessian_at(0, 0), atom.hessian_at(0, 1)],
            [atom.hessian_at(1, 0), atom.hessian_at(1, 1)],
        ];
        assert_matrix_close(&atom_hessian, &hessian_fd0, 3e-6, "Hessian FD");

        // With unit designs the coefficients are the predictors, and a motion that
        // carries values alone moves the row and not its designs.
        let unit = array![[1.0]];
        let channels = channel_rows::Channels::new(&[&unit, &unit], []);
        let values = |direction: [f64; 2]| direction.map(|value| array![value]);
        fn motion(values: &[Array1<f64>; 2]) -> channel_rows::Motion<'_, 2> {
            channel_rows::Motion {
                designs: [CustomFamilyPsiLinearMapRef::Zero { nrows: 1, ncols: 1 }; 2],
                values: values.each_ref(),
            }
        }
        let row = |i: usize| Ok(rows.row(i));
        let [z_a, z_b, z_ab] = [direction_a, direction_b, direction_ab].map(values);
        let entries = |matrix: &Array2<f64>| -> [[f64; 2]; 2] {
            std::array::from_fn(|c| std::array::from_fn(|d| matrix[[c, d]]))
        };

        let first =
            channel_rows::first_order(&channels, motion(&z_a), None, row).expect("first order");
        let first_step = 1e-2;
        let plus = [
            base[0] + first_step * direction_a[0],
            base[1] + first_step * direction_a[1],
        ];
        let minus = [
            base[0] - first_step * direction_a[0],
            base[1] - first_step * direction_a[1],
        ];
        let objective_first_fd = (row_nll(y, plus[0], plus[1], weight)
            - row_nll(y, minus[0], minus[1], weight))
            / (2.0 * first_step);
        let gradient_plus = gradient_fd(y, plus[0], plus[1], weight, 2e-5);
        let gradient_minus = gradient_fd(y, minus[0], minus[1], weight, 2e-5);
        let score_first_fd: [f64; 2] = std::array::from_fn(|axis| {
            (gradient_plus[axis] - gradient_minus[axis]) / (2.0 * first_step)
        });
        let hessian_plus = hessian_fd(y, plus[0], plus[1], weight, 1e-3);
        let hessian_minus = hessian_fd(y, minus[0], minus[1], weight, 1e-3);
        let hessian_first_fd: [[f64; 2]; 2] = std::array::from_fn(|row| {
            std::array::from_fn(|column| {
                (hessian_plus[row][column] - hessian_minus[row][column]) / (2.0 * first_step)
            })
        });
        assert_close(first.objective_psi, objective_first_fd, 2e-4, "first objective FD");
        for axis in 0..2 {
            assert_close(
                first.score_psi[axis],
                score_first_fd[axis],
                2e-4,
                &format!("first score FD {axis}"),
            );
        }
        assert_matrix_close(&entries(&first.hessian_psi), &hessian_first_fd, 2e-3, "first H FD");

        let second = channel_rows::second_order(
            &channels,
            motion(&z_a),
            motion(&z_b),
            motion(&z_ab),
            None,
            row,
        )
        .expect("second order");
        let objective_second_fd = mixed_value_fd(
            y,
            base,
            weight,
            direction_a,
            direction_b,
            direction_ab,
            5e-3,
        );
        let score_second_fd = mixed_gradient_fd(
            y,
            base,
            weight,
            direction_a,
            direction_b,
            direction_ab,
            1e-2,
            2e-5,
        );
        let hessian_second_fd = mixed_hessian_fd(
            y,
            base,
            weight,
            direction_a,
            direction_b,
            direction_ab,
            2e-2,
            1e-3,
        );
        assert_close(second.objective_psi_psi, objective_second_fd, 5e-4, "second objective FD");
        for axis in 0..2 {
            assert_close(
                second.score_psi_psi[axis],
                score_second_fd[axis],
                2e-3,
                &format!("second score FD {axis}"),
            );
        }
        assert_matrix_close(
            &entries(&second.hessian_psi_psi),
            &hessian_second_fd,
            3e-2,
            "second H FD",
        );

        let mixed = channel_rows::hessian_drift(
            &channels,
            motion(&values(psi)),
            &array![drift[0], drift[1]],
            None,
            row,
        )
        .expect("Hessian drift");
        let mixed_fd = mixed_hessian_fd(y, base, weight, drift, psi, [0.0, 0.0], 2e-2, 1e-3);
        assert_matrix_close(&entries(&mixed), &mixed_fd, 3e-2, "mixed H FD");
    }

    #[test]
    fn observed_joint_row_coeffs_match_likelihood_fd_single_source() {
        // Residual-dependent cases: y ≠ μ so the cross and (ls,ls) observed
        // weights are material (not the Fisher limit m→0, n→a).
        let cases = [
            (0.3_f64, -0.4_f64, 1.0_f64, 0.55_f64),
            (-1.2, 0.7, 2.5, -0.9),
            (0.0, 1.5, 0.4, 0.35),
            (2.4, -1.1, 0.8, 1.7),
            (-0.6, 0.2, 3.3, -1.1),
        ];
        let h = 1e-4;
        for &(mu, eta_ls, a, y) in &cases {
            let (mm_hand, ml_hand, ll_hand) = production_observed_row(y, mu, eta_ls, a);
            let (mm_fd, ml_fd, ll_fd) = observed_hessian_fd(y, mu, eta_ls, a, h);
            assert!(
                (mm_hand - mm_fd).abs() <= 1e-5 * mm_hand.abs().max(1.0),
                "H_μμ observed μ={mu} η={eta_ls} y={y}: hand={mm_hand} fd={mm_fd}"
            );
            assert!(
                (ml_hand - ml_fd).abs() <= 1e-5 * ml_hand.abs().max(1.0),
                "H_μls observed μ={mu} η={eta_ls} y={y}: hand={ml_hand} fd={ml_fd}"
            );
            assert!(
                (ll_hand - ll_fd).abs() <= 1e-5 * ll_hand.abs().max(1.0),
                "H_lsls observed μ={mu} η={eta_ls} y={y}: hand={ll_hand} fd={ll_fd}"
            );
        }
    }

    #[test]
    fn first_directional_weights_match_observed_finite_difference() {
        // Pin (w_u, c_u, d_u) to a central FD of the observed coefficients
        // along the β-direction (μ += t·ξμ, η_ls += t·ξls).
        let cases = [
            (0.3_f64, -0.4_f64, 1.0_f64, 0.5_f64, -0.7_f64, 0.55_f64),
            (-1.2, 0.7, 2.5, 1.1, 0.3, -0.9),
            (0.0, 1.5, 0.4, -0.2, 0.9, 0.35),
            (2.4, -1.1, 0.8, 0.6, -0.4, 1.7),
        ];
        let t = 1e-6;
        for &(mu, eta_ls, a, xi_mu, xi_ls, y) in &cases {
            let rows =
                gaussian_jointrow_scalars(&array![y], &array![mu], &array![eta_ls], &array![a], ORACLE_SIGMA_FLOOR)
                    .expect("row scalars");
            let (w_u, c_u, d_u) =
                gaussian_joint_first_directionalweights(&rows, &array![xi_mu], &array![xi_ls]);
            let coeffs_at =
                |m: f64, e: f64| -> (f64, f64, f64) { production_observed_row(y, m, e, a) };
            let (mmp, mlp, llp) = coeffs_at(mu + t * xi_mu, eta_ls + t * xi_ls);
            let (mmm, mlm, llm) = coeffs_at(mu - t * xi_mu, eta_ls - t * xi_ls);
            let fd_w = (mmp - mmm) / (2.0 * t);
            let fd_c = (mlp - mlm) / (2.0 * t);
            let fd_d = (llp - llm) / (2.0 * t);
            assert!(
                (w_u[0] - fd_w).abs() <= 1e-5 * fd_w.abs().max(1.0),
                "dH_μμ drift μ={mu} η={eta_ls}: hand={} fd={fd_w}",
                w_u[0]
            );
            assert!(
                (c_u[0] - fd_c).abs() <= 1e-5 * fd_c.abs().max(1.0),
                "dH_μls drift μ={mu} η={eta_ls}: hand={} fd={fd_c}",
                c_u[0]
            );
            assert!(
                (d_u[0] - fd_d).abs() <= 1e-5 * fd_d.abs().max(1.0),
                "dH_lsls drift μ={mu} η={eta_ls}: hand={} fd={fd_d}",
                d_u[0]
            );
        }
    }

    #[test]
    fn second_directional_weights_match_first_directional_finite_difference() {
        // Pin (w_uv, c_uv, d_uv) to a central FD of the FIRST-directional
        // observed drifts along the v-direction.
        let cases = [
            (
                0.3_f64, -0.4_f64, 1.0_f64, 0.5_f64, -0.7_f64, 0.8_f64, 0.2_f64, 0.55_f64,
            ),
            (-1.2, 0.7, 2.5, 1.1, 0.3, -0.6, 0.9, -0.9),
            (0.0, 1.5, 0.4, -0.2, 0.9, 0.4, -0.5, 0.35),
        ];
        let t = 1e-5;
        for &(mu, eta_ls, a, xi_mu_u, xi_ls_u, xi_mu_v, xi_ls_v, y) in &cases {
            let rows =
                gaussian_jointrow_scalars(&array![y], &array![mu], &array![eta_ls], &array![a], ORACLE_SIGMA_FLOOR)
                    .expect("row scalars");
            let (w_uv, c_uv, d_uv) = gaussian_jointsecond_directionalweights(
                &rows,
                &array![xi_mu_u],
                &array![xi_ls_u],
                &array![xi_mu_v],
                &array![xi_ls_v],
            );
            let first_at = |m: f64, e: f64| -> (f64, f64, f64) {
                let r = gaussian_jointrow_scalars(&array![y], &array![m], &array![e], &array![a], ORACLE_SIGMA_FLOOR)
                    .expect("row scalars");
                let (w_u, c_u, d_u) =
                    gaussian_joint_first_directionalweights(&r, &array![xi_mu_u], &array![xi_ls_u]);
                (w_u[0], c_u[0], d_u[0])
            };
            let (wp, cp, dp) = first_at(mu + t * xi_mu_v, eta_ls + t * xi_ls_v);
            let (wm, cm, dm) = first_at(mu - t * xi_mu_v, eta_ls - t * xi_ls_v);
            let fd_w = (wp - wm) / (2.0 * t);
            let fd_c = (cp - cm) / (2.0 * t);
            let fd_d = (dp - dm) / (2.0 * t);
            assert!(
                (w_uv[0] - fd_w).abs() <= 1e-4 * fd_w.abs().max(1.0),
                "d²H_μμ drift μ={mu} η={eta_ls}: hand={} fd={fd_w}",
                w_uv[0]
            );
            assert!(
                (c_uv[0] - fd_c).abs() <= 1e-4 * fd_c.abs().max(1.0),
                "d²H_μls drift μ={mu} η={eta_ls}: hand={} fd={fd_c}",
                c_uv[0]
            );
            assert!(
                (d_uv[0] - fd_d).abs() <= 1e-4 * fd_d.abs().max(1.0),
                "d²H_lsls drift μ={mu} η={eta_ls}: hand={} fd={fd_d}",
                d_uv[0]
            );
        }
    }

    /// #932 jet oracle for the LIVE gaulss third/fourth directional Hessian
    /// drifts. The FD tests above are the independent numerical witness; these
    /// two pin the SAME live hand closed forms
    /// (`gaussian_joint_first_directionalweights` /
    /// `gaussian_jointsecond_directionalweights`) against the universal gam-math
    /// Taylor jet — the mechanical single source — at ≤1e-9, closing the audit
    /// gap that the gam-math gaulss oracle covered only value/∇/observed-H.
    mod jet_third_fourth_oracle {
        use super::*;
        use gam_math::jet_tower::{program_fourth_contracted, program_third_contracted};

        fn close(hand: f64, jet: f64, label: &str) {
            let band = 1e-9 + 1e-9 * hand.abs().max(jet.abs());
            assert!(
                (hand - jet).abs() <= band,
                "{label}: hand {hand:+.15e} vs jet {jet:+.15e} (band {band:.3e})"
            );
        }

        /// `gaussian_joint_first_directionalweights` (the LIVE third-order ∂_dir
        /// of the observed Hessian) equals the jet's contracted third at ≤1e-9.
        #[test]
        fn first_directional_weights_match_jet_third() {
            let cases = [
                (0.3_f64, -0.4_f64, 1.0_f64, 0.5_f64, -0.7_f64, 0.55_f64),
                (-1.2, 0.7, 2.5, 1.1, 0.3, -0.9),
                (0.0, 1.5, 0.4, -0.2, 0.9, 0.35),
                (2.4, -1.1, 0.8, 0.6, -0.4, 1.7),
                (-0.6, 0.2, 3.3, 0.8, -1.0, -1.1),
            ];
            for &(mu, eta_ls, a, xi_mu, xi_ls, y) in &cases {
                let rows =
                    gaussian_jointrow_scalars(&array![y], &array![mu], &array![eta_ls], &array![a], ORACLE_SIGMA_FLOOR)
                        .expect("row scalars");
                let (w_u, c_u, d_u) =
                    gaussian_joint_first_directionalweights(&rows, &array![xi_mu], &array![xi_ls]);
                let prog = crate::gamlss::GaussianJointRowProgram::new(&rows);
                let jt = program_third_contracted(&prog, 0, &[xi_mu, xi_ls]).expect("jet third");
                close(w_u[0], jt[0][0], &format!("dH_μμ μ={mu} η={eta_ls}"));
                close(c_u[0], jt[0][1], &format!("dH_μls μ={mu} η={eta_ls}"));
                close(c_u[0], jt[1][0], &format!("dH_lsμ μ={mu} η={eta_ls}"));
                close(d_u[0], jt[1][1], &format!("dH_lsls μ={mu} η={eta_ls}"));
            }
        }

        /// `gaussian_jointsecond_directionalweights` (the LIVE fourth-order
        /// ∂_u∂_v of the observed Hessian) equals the jet's contracted fourth at
        /// ≤1e-9.
        #[test]
        fn second_directional_weights_match_jet_fourth() {
            let cases = [
                (
                    0.3_f64, -0.4_f64, 1.0_f64, 0.5_f64, -0.7_f64, 0.8_f64, 0.2_f64, 0.55_f64,
                ),
                (-1.2, 0.7, 2.5, 1.1, 0.3, -0.6, 0.9, -0.9),
                (0.0, 1.5, 0.4, -0.2, 0.9, 0.4, -0.5, 0.35),
                (2.4, -1.1, 0.8, 0.6, -0.4, -0.3, 0.7, 1.7),
            ];
            for &(mu, eta_ls, a, xi_mu_u, xi_ls_u, xi_mu_v, xi_ls_v, y) in &cases {
                let rows =
                    gaussian_jointrow_scalars(&array![y], &array![mu], &array![eta_ls], &array![a], ORACLE_SIGMA_FLOOR)
                        .expect("row scalars");
                let (w_uv, c_uv, d_uv) = gaussian_jointsecond_directionalweights(
                    &rows,
                    &array![xi_mu_u],
                    &array![xi_ls_u],
                    &array![xi_mu_v],
                    &array![xi_ls_v],
                );
                let prog = crate::gamlss::GaussianJointRowProgram::new(&rows);
                let jt =
                    program_fourth_contracted(&prog, 0, &[xi_mu_u, xi_ls_u], &[xi_mu_v, xi_ls_v])
                        .expect("jet fourth");
                close(w_uv[0], jt[0][0], &format!("d²H_μμ μ={mu} η={eta_ls}"));
                close(c_uv[0], jt[0][1], &format!("d²H_μls μ={mu} η={eta_ls}"));
                close(c_uv[0], jt[1][0], &format!("d²H_lsμ μ={mu} η={eta_ls}"));
                close(d_uv[0], jt[1][1], &format!("d²H_lsls μ={mu} η={eta_ls}"));
            }
        }

        /// #932 release speed gate for the Gaussian location-scale joint row.
        /// The production structure-compiled order-2/third/fourth lowerings
        /// ([`GaussianLsRow::order2`] / `third` / `fourth`, all emitted from
        /// the one [`gaussian_normalized_row`] declaration) are timed against
        /// the generic gam-math forward-mode jet tower ([`program_row_kernel`]
        /// / [`program_third_contracted`] / [`program_fourth_contracted`]) —
        /// the naive automatic-differentiation baseline the retained
        /// specialization must beat; #932 keeps no separate `cfg(test)` hand
        /// restatement for this family. Emits one harness-parsed
        /// `generic_tower_over_production` diagnostic (generic-tower time over production
        /// time) per derivative channel; the MSI release harness fails closed
        /// whenever any measured cell is `<= 1`.
        ///
        /// The batch carries distinct certified per-row scalars and distinct
        /// per-row directions, so the optimizer cannot hoist the pure row
        /// calls out of the sweeps, and the finite checksum over every
        /// returned channel keeps each sweep live without
        /// `std::hint::black_box`.
        #[test]
        fn release_measure_gaussian_joint_specialized_vs_generic_tower_932() {
            use gam_math::jet_tower::program_row_kernel;
            use gam_math::paired_timing::{SpeedGate, paired_interleaved};

            const ROWS: usize = 512;
            let y = Array1::from_shape_fn(ROWS, |i| {
                let f = i as f64;
                1.4 * (f * 0.17 + 0.3).sin() - 0.5 * (f * 0.09).cos()
            });
            let mu = Array1::from_shape_fn(ROWS, |i| {
                let f = i as f64;
                0.9 * (f * 0.13 + 0.7).cos() + 0.3 * (f * 0.05).sin()
            });
            let eta_ls = Array1::from_shape_fn(ROWS, |i| {
                let f = i as f64;
                0.8 * (f * 0.11 + 0.2).sin() - 0.25 * (f * 0.07).cos()
            });
            let weight = Array1::from_shape_fn(ROWS, |i| {
                let f = i as f64;
                0.6 + 0.4 * (f * 0.19 + 1.0).sin().abs()
            });
            let rows = gaussian_jointrow_scalars(&y, &mu, &eta_ls, &weight, ORACLE_SIGMA_FLOOR)
                .expect("certified release-measure Gaussian joint rows");
            let program = crate::gamlss::GaussianJointRowProgram::new(&rows);
            let dir_u: Vec<[f64; 2]> = (0..ROWS)
                .map(|i| {
                    let f = i as f64;
                    [
                        0.7 * (f * 0.23 + 0.4).cos() - 0.2 * (f * 0.03).sin(),
                        -0.6 * (f * 0.29 + 0.1).sin() + 0.25 * (f * 0.15).cos(),
                    ]
                })
                .collect();
            let dir_v: Vec<[f64; 2]> = (0..ROWS)
                .map(|i| {
                    let f = i as f64;
                    [
                        -0.5 * (f * 0.21 + 0.9).sin() + 0.3 * (f * 0.06).cos(),
                        0.8 * (f * 0.27 + 0.5).cos() - 0.15 * (f * 0.04).sin(),
                    ]
                })
                .collect();

            // Warm both paths and pin equal V/G/H plus equal contracted
            // third/fourth, so each timed pair measures equal work.
            for row in 0..ROWS {
                let atom = rows.row(row).order2();
                let (tower_value, tower_gradient, tower_hessian) =
                    program_row_kernel(&program, row).expect("tower warm kernel");
                close(atom.value(), tower_value, "release-measure value parity");
                let production_gradient = atom.gradient();
                for a in 0..2 {
                    close(
                        production_gradient[a],
                        tower_gradient[a],
                        "release-measure gradient parity",
                    );
                    for b in 0..2 {
                        close(
                            atom.hessian_at(a, b),
                            tower_hessian[a][b],
                            "release-measure hessian parity",
                        );
                    }
                }
                let production_third = rows.row(row).third(&dir_u[row]);
                let tower_third = program_third_contracted(&program, row, &dir_u[row])
                    .expect("tower warm third");
                let production_fourth =
                    rows.row(row).fourth(&dir_u[row], &dir_v[row]);
                let tower_fourth =
                    program_fourth_contracted(&program, row, &dir_u[row], &dir_v[row])
                        .expect("tower warm fourth");
                for a in 0..2 {
                    for b in 0..2 {
                        close(
                            production_third[a][b],
                            tower_third[a][b],
                            "release-measure third parity",
                        );
                        close(
                            production_fourth[a][b],
                            tower_fourth[a][b],
                            "release-measure fourth parity",
                        );
                    }
                }
            }

            // Speed contract, release profile only (`SpeedGate::open` documents
            // why): on every channel the structure-compiled lowering must beat
            // the generic tower it specialises. One arm call is one sweep over
            // the batch; the batch carries distinct rows and the nudge perturbs
            // each row's direction (or the fold, for the direction-free
            // order-2 sweep), so no sweep is loop-invariant across calls.
            if cfg!(debug_assertions) {
                return;
            }
            let mut gate = SpeedGate::open("GAUSSIAN-JOINT-RELEASE-932");
            let reps = 15usize;
            let sweeps = 20usize;
            let order2 = paired_interleaved(
                reps,
                sweeps,
                0x9320_6A55_0002,
                |nudge| {
                    let mut checksum = nudge;
                    for row in 0..ROWS {
                        let atom = rows.row(row).order2();
                        checksum += atom.value() + atom.gradient()[0] + atom.hessian_at(0, 0);
                    }
                    checksum
                },
                |nudge| {
                    let mut checksum = nudge;
                    for row in 0..ROWS {
                        let (value, gradient, hessian) =
                            program_row_kernel(&program, row).expect("tower kernel");
                        checksum += value + gradient[0] + hessian[0][0];
                    }
                    checksum
                },
            );
            gate.faster(
                &format!("channel=order2 rows={ROWS}"),
                &order2,
                "production",
                "generic_tower",
            );
            let third = paired_interleaved(
                reps,
                sweeps,
                0x9320_6A55_0003,
                |nudge| {
                    let mut checksum = 0.0_f64;
                    for row in 0..ROWS {
                        let mut direction = dir_u[row];
                        direction[0] += nudge;
                        let third = rows.row(row).third(&direction);
                        checksum += third[0][0] + third[0][1] + third[1][1];
                    }
                    checksum
                },
                |nudge| {
                    let mut checksum = 0.0_f64;
                    for row in 0..ROWS {
                        let mut direction = dir_u[row];
                        direction[0] += nudge;
                        let third = program_third_contracted(&program, row, &direction)
                            .expect("tower third");
                        checksum += third[0][0] + third[0][1] + third[1][1];
                    }
                    checksum
                },
            );
            gate.faster(
                &format!("channel=third rows={ROWS}"),
                &third,
                "production",
                "generic_tower",
            );
            let fourth = paired_interleaved(
                reps,
                sweeps,
                0x9320_6A55_0004,
                |nudge| {
                    let mut checksum = 0.0_f64;
                    for row in 0..ROWS {
                        let mut direction = dir_u[row];
                        direction[0] += nudge;
                        let fourth = rows.row(row).fourth(&direction, &dir_v[row]);
                        checksum += fourth[0][0] + fourth[0][1] + fourth[1][1];
                    }
                    checksum
                },
                |nudge| {
                    let mut checksum = 0.0_f64;
                    for row in 0..ROWS {
                        let mut direction = dir_u[row];
                        direction[0] += nudge;
                        let fourth =
                            program_fourth_contracted(&program, row, &direction, &dir_v[row])
                                .expect("tower fourth");
                        checksum += fourth[0][0] + fourth[0][1] + fourth[1][1];
                    }
                    checksum
                },
            );
            gate.faster(
                &format!("channel=fourth rows={ROWS}"),
                &fourth,
                "production",
                "generic_tower",
            );
            gate.finish();
        }
    }
}

/// The three `CustomFamily` joint-ψ hooks, generated once for every
/// location-scale family already on the normalised `_for_specs` signature.
///
/// These three hooks are a family's exact likelihood-side contribution to the
/// unified full `[rho, psi]` outer Hessian:
///
///   `exact_newton_joint_psi_terms(..)`                          -> `D_a`, `D_{beta a}`, `D_{beta beta a}`
///   `exact_newton_joint_psisecond_order_terms(..)`              -> `D_ab`, `D_{beta ab}`, `D_{beta beta ab}`
///   `exact_newton_joint_psihessian_directional_derivative(..)`  -> `T_a[u]`
///
/// Generic exact-joint code in `custom_family.rs` adds all realized penalty
/// motion `S_a` / `S_ab` and combines these likelihood-only objects with the
/// joint mode solves `beta_i`, `beta_ij` and the total Hessian drifts
/// `dot H_i`, `ddot H_ij`. Keeping this contract explicit is what makes a
/// wiggle family's full `[rho, psi]` Hessian real rather than a gradient-only
/// or block-local surrogate.
///
/// (That contract was written out on exactly one of the four copies, in
/// `binomial/wiggle_custom_family.rs`. Collapsing the copies would have
/// deleted the only statement of it in the tree, so it moved here — #2470.)
///
/// Each body is a family-axis guard plus a forward into the family's
/// `_for_specs` entry. The guard is the one that survives: the `_for_specs`
/// methods themselves no longer re-check `family_axis_count()`, because these
/// hooks are their only callers.
macro_rules! impl_location_scale_joint_psi_custom_family_hooks {
    ($label:literal) => {
        fn exact_newton_joint_psi_terms(
            &self,
            block_states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
            hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
            psi_index: usize,
        ) -> Result<Option<gam_problem::ExactNewtonJointPsiTerms>, String> {
            if hyper_layout.family_axis_count() != 0 {
                return Err(concat!($label, " does not declare family-owned hyper axes").to_string());
            }
            self.exact_newton_joint_psi_terms_for_specs(
                block_states,
                specs,
                hyper_layout.design_derivative_blocks(),
                psi_index,
            )
        }

        fn exact_newton_joint_psisecond_order_terms(
            &self,
            block_states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
            hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
            psi_i: usize,
            psi_j: usize,
        ) -> Result<Option<gam_problem::ExactNewtonJointPsiSecondOrderTerms>, String> {
            if hyper_layout.family_axis_count() != 0 {
                return Err(concat!($label, " does not declare family-owned hyper axes").to_string());
            }
            self.exact_newton_joint_psisecond_order_terms_for_specs(
                block_states,
                specs,
                hyper_layout.design_derivative_blocks(),
                psi_i,
                psi_j,
            )
        }

        fn exact_newton_joint_psihessian_directional_derivative(
            &self,
            block_states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
            hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
            psi_index: usize,
            d_beta_flat: &Array1<f64>,
        ) -> Result<Option<Array2<f64>>, String> {
            if hyper_layout.family_axis_count() != 0 {
                return Err(concat!($label, " does not declare family-owned hyper axes").to_string());
            }
            self.exact_newton_joint_psihessian_directional_derivative_for_specs(
                block_states,
                specs,
                hyper_layout.design_derivative_blocks(),
                psi_index,
                d_beta_flat,
            )
        }
    };
}

pub(crate) use impl_location_scale_joint_psi_custom_family_hooks;
