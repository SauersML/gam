//! What a ψ that moves designs adds to the joint criterion of a family with
//! likelihood rows: the derivatives of the loss `V`, of its score `s` and of its
//! Hessian `H` at fixed coefficients.
//!
//! ```text
//! first_order_terms(a)                  V_a,   s_a,   H_a
//! second_order_terms(a, b)              V_ab,  s_ab,  H_ab
//! hessian_directional_derivative(a, u)  D_u H_a
//! …_all_beta_axes(a, u), (a, b)         D_e D_u H_a,  D_e H_ab  along every axis e
//! ```
//!
//! The caller adds the motion of the penalties and the response of the
//! coefficients. With an outer row subsample every sum runs over the sampled
//! rows, each weighted by its inverse inclusion probability, as the value does.

use super::channel_rows::{self, Channels, Motion};
use super::*;
use crate::custom_family::CustomFamilyHyperLayout;
use crate::outer_subsample::{OuterScoreSubsample, WeightedOuterRow};
use gam_problem::{CustomFamilyError, DriftDerivResult, ExactNewtonJointPsiTerms};
use gam_runtime::resource::ResourcePolicy;
use std::ops::Range;
use std::sync::OnceLock;

struct DesignMotionWorkspace<const K: usize, F: ChannelRowFamily<K>> {
    family: F,
    policy: ResourcePolicy,
    block_states: Vec<ParameterBlockState>,
    hyper_layout: CustomFamilyHyperLayout,
    designs: Vec<ChannelDesign>,
    subsample: Option<Arc<OuterScoreSubsample>>,
    /// By ψ, `None` for one that moves no design.
    motions: Vec<Option<Motion>>,
    /// The rows for one coefficient direction, for two and for three.
    rows: [OnceLock<LikelihoodRows<F::Row>>; 3],
}

/// The design-motion terms of `family` at `block_states`.
pub(crate) fn workspace<const K: usize, F: ChannelRowFamily<K>>(
    family: &F,
    policy: &ResourcePolicy,
    block_states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    hyper_layout: &CustomFamilyHyperLayout,
    subsample: Option<Arc<OuterScoreSubsample>>,
) -> Result<Option<Arc<dyn ExactNewtonJointPsiWorkspace>>, String> {
    let blocks = [block_states.len(), hyper_layout.block_count()];
    if specs.len() < F::PREDICTORS || blocks != [specs.len(); 2] {
        return Err(GamlssError::DimensionMismatch {
            reason: format!(
                "design motion of {} predictors needs one state, spec and derivative list per \
                 block, got {}, {} and {}",
                F::PREDICTORS,
                blocks[0],
                specs.len(),
                blocks[1]
            ),
        }
        .into());
    }
    let mut workspace = DesignMotionWorkspace {
        family: family.clone(),
        policy: policy.clone(),
        block_states: block_states.to_vec(),
        hyper_layout: hyper_layout.clone(),
        designs: family.channel_designs(block_states, specs, policy)?,
        subsample,
        motions: Vec::new(),
        rows: [const { OnceLock::new() }; 3],
    };
    workspace.motions = (0..hyper_layout.len())
        .map(|psi| workspace.first_motion(psi))
        .collect::<Result<_, _>>()?;
    Ok(Some(Arc::new(workspace)))
}

impl<const K: usize, F: ChannelRowFamily<K>> DesignMotionWorkspace<K, F> {
    /// The motion in which only the designs of `block` move: `map` takes how many
    /// rows its derivative has and which of them a channel reads.
    fn motion(
        &self,
        block: usize,
        map: impl Fn(usize, Range<usize>) -> Result<PsiDesignMap, CustomFamilyError>,
    ) -> Result<Motion, String> {
        let designs = self.designs.iter().map(|channel| {
            let design = channel.design.matrix();
            let (n, p) = (design.nrows(), design.ncols());
            if channel.block == block && p > 0 {
                map(n * channel.copies, n * channel.copy..n * (channel.copy + 1))
            } else {
                Ok(PsiDesignMap::Zero { nrows: n, ncols: p })
            }
        });
        let designs = designs
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| error.to_string())?;
        let coefficients = self.designs.iter();
        Motion::new(
            designs,
            coefficients.map(|channel| self.block_states[channel.block].beta.view()),
        )
    }

    fn first_motion(&self, psi: usize) -> Result<Option<Motion>, String> {
        let Some((block, _, derivative)) = self.hyper_layout.design_derivative(psi) else {
            return Ok(None);
        };
        if block >= F::PREDICTORS {
            return Ok(None);
        }
        let p = self.block_states[block].beta.len();
        let label = format!("design of block {block} along ψ {psi}");
        self.motion(block, |n, rows| {
            resolve_custom_family_x_psi_map(derivative, n, p, rows, &label, &self.policy)
        })
        .map(Some)
    }

    /// The second derivative along `a` and `b`. A ψ moves one block, so two ψ of
    /// different blocks have none.
    fn second_motion(&self, a: usize, b: usize) -> Result<Option<Motion>, String> {
        let layout = &self.hyper_layout;
        let (Some((block, _, first)), Some((other, place, second))) =
            (layout.design_derivative(a), layout.design_derivative(b))
        else {
            return Ok(None);
        };
        let p = self.block_states[block].beta.len();
        let label = format!("design of block {block} along ψ {a} and ψ {b}");
        self.motion(block, |n, rows| {
            if block != other {
                return Ok(PsiDesignMap::Zero { nrows: rows.len(), ncols: p });
            }
            resolve_custom_family_x_psi_psi_map(
                first, second, place, n, p, rows, &label, &self.policy,
            )
        })
        .map(Some)
    }

    fn first(&self, psi: usize) -> Result<Option<&Motion>, String> {
        let motion = self.motions.get(psi).ok_or_else(|| {
            format!("ψ {psi} is out of range for {} axes", self.motions.len())
        })?;
        Ok(motion.as_ref())
    }

    /// The rows for `directions` directions. Deeper rows serve as well, and of
    /// two concurrent first requests the second is dropped.
    fn rows(&self, directions: usize) -> Result<&LikelihoodRows<F::Row>, String> {
        if directions > F::DIRECTIONS {
            return Err(format!(
                "the likelihood rows go to {} coefficient directions, {directions} are needed",
                F::DIRECTIONS
            ));
        }
        let kept = &self.rows[directions - 1..];
        if let Some(rows) = kept.iter().find_map(OnceLock::get) {
            return Ok(rows);
        }
        let rows = self.family.likelihood_rows(&self.block_states, directions)?;
        Ok(kept[0].get_or_init(|| rows))
    }

    fn channels(&self, rows: &LikelihoodRows<F::Row>) -> Channels {
        let start = |block: usize| -> usize {
            self.block_states[..block].iter().map(|state| state.beta.len()).sum()
        };
        let predictors = self.designs.iter();
        let predictors = predictors.map(|channel| (start(channel.block), channel.design.clone()));
        let wiggle = rows.basis.iter();
        let wiggle = wiggle.map(|basis| (start(F::PREDICTORS), SharedDesign::new(basis.clone())));
        Channels::reading(predictors.chain(wiggle))
    }

    /// `term` along the unit vector of every coefficient.
    fn along_every_axis(
        channels: &Channels,
        term: impl Fn(&Array1<f64>) -> Result<Array2<f64>, String> + Sync,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        let total = channels.coefficient_count();
        (0..total)
            .into_par_iter()
            .map(|axis| {
                let mut unit = Array1::zeros(total);
                unit[axis] = 1.0;
                term(&unit)
            })
            .collect::<Result<_, _>>()
            .map(Some)
    }

    fn sampled(&self) -> Option<&[WeightedOuterRow]> {
        self.subsample.as_ref().map(|sample| sample.rows.as_slice())
    }
}

impl<const K: usize, F: ChannelRowFamily<K>> ExactNewtonJointPsiWorkspace
    for DesignMotionWorkspace<K, F>
{
    fn first_order_terms(&self, psi: usize) -> Result<Option<ExactNewtonJointPsiTerms>, String> {
        let Some(motion) = self.first(psi)? else {
            return Ok(None);
        };
        let rows = self.rows(1)?;
        channel_rows::first_order(&self.channels(rows), motion, self.sampled(), &rows.rows)
            .map(Some)
    }

    fn second_order_terms(
        &self,
        a: usize,
        b: usize,
    ) -> Result<Option<ExactNewtonJointPsiSecondOrderTerms>, String> {
        let (Some(first), Some(second)) = (self.first(a)?, self.first(b)?) else {
            return Ok(None);
        };
        let Some(both) = self.second_motion(a, b)? else {
            return Ok(None);
        };
        let rows = self.rows(2)?;
        channel_rows::second_order(
            &self.channels(rows),
            first,
            second,
            &both,
            self.sampled(),
            &rows.rows,
        )
        .map(Some)
    }

    fn hessian_directional_derivative(
        &self,
        psi: usize,
        u: &Array1<f64>,
    ) -> Result<Option<DriftDerivResult>, String> {
        let Some(motion) = self.first(psi)? else {
            return Ok(None);
        };
        let rows = self.rows(2)?;
        channel_rows::hessian_drift(&self.channels(rows), motion, u, self.sampled(), &rows.rows)
            .map(|drift| Some(DriftDerivResult::Dense(drift)))
    }

    fn hessian_second_directional_derivative_all_beta_axes(
        &self,
        psi: usize,
        u: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        let Some(motion) = self.first(psi)? else {
            return Ok(None);
        };
        let rows = self.rows(3)?;
        let channels = self.channels(rows);
        Self::along_every_axis(&channels, |axis| {
            let sampled = self.sampled();
            channel_rows::hessian_second_drift(&channels, motion, u, axis, sampled, &rows.rows)
        })
    }

    fn second_order_hessian_directional_derivative_all_beta_axes(
        &self,
        a: usize,
        b: usize,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        let (Some(first), Some(second)) = (self.first(a)?, self.first(b)?) else {
            return Ok(None);
        };
        let Some(both) = self.second_motion(a, b)? else {
            return Ok(None);
        };
        let rows = self.rows(3)?;
        let channels = self.channels(rows);
        let motions = [first, second, &both];
        Self::along_every_axis(&channels, |axis| {
            let sampled = self.sampled();
            channel_rows::second_order_drift(&channels, motions, axis, sampled, &rows.rows)
        })
    }
}

/// The ψ hooks of a [`ChannelRowFamily`] with a `policy` field. A gradient-only
/// evaluation uses the workspace too: it evaluates the rows once for all ψ.
macro_rules! design_motion_hooks {
    () => {
        fn exact_newton_joint_psi_workspace(
            &self,
            block_states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
            hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        ) -> Result<Option<Arc<dyn ExactNewtonJointPsiWorkspace>>, String> {
            design_motion::workspace(self, &self.policy, block_states, specs, hyper_layout, None)
        }

        fn exact_newton_joint_psi_workspace_with_options(
            &self,
            block_states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
            hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
            options: &BlockwiseFitOptions,
        ) -> Result<Option<Arc<dyn ExactNewtonJointPsiWorkspace>>, String> {
            design_motion::workspace(
                self,
                &self.policy,
                block_states,
                specs,
                hyper_layout,
                options.outer_score_subsample.clone(),
            )
        }

        fn exact_newton_joint_psi_workspace_for_first_order_terms(&self) -> bool {
            true
        }
    };
}
pub(crate) use design_motion_hooks;
