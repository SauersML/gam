//! What a ψ that moves designs, or a hyperparameter of the family itself, adds to the
//! joint criterion of a family with likelihood rows: the derivatives of the loss `V`, of
//! its score `s` and of its Hessian `H` at fixed coefficients.
//!
//! ```text
//! first_order_terms(a)                  V_a,   s_a,   H_a
//! second_order_terms(a, b)              V_ab,  s_ab,  H_ab
//! hessian_directional_derivative(a, u)  D_u H_a
//! …_all_beta_axes(a, u), (a, b)         D_e D_u H_a,  D_e H_ab  along every axis e
//! ```
//!
//! A family's own hyperparameter moves the values of the channels, as the offset of a
//! parametric baseline does, or the likelihood of the rows, as the shape of a link does
//! ([`ChannelRowFamily::own_motion`]). The partial of the likelihood is a loss with rows of
//! its own, so what holds for `V` holds for it.
//!
//! The caller adds the motion of the penalties and the response of the
//! coefficients.

use super::channel_rows::{self, Channels, Motion, RowLoss};
use super::likelihood_rows::{PointDerivatives, PointRows};
use super::*;
use crate::custom_family::CustomFamilyHyperLayout;
use gam_problem::{CustomFamilyError, DriftDerivResult, ExactNewtonJointPsiTerms};
use std::ops::Range;
use std::sync::OnceLock;

/// What one ψ moves at fixed coefficients.
pub(crate) enum PsiMotion<const K: usize, R: RowLoss<K>> {
    /// The values of the channels, and their designs where it is one of those.
    Channels(Motion),
    /// The likelihood of every row.
    Likelihood(Partial<K, R>),
}

/// A derivative of the loss along hyperparameters, which is a loss of its own in the coefficients.
pub(crate) struct Partial<const K: usize, R: RowLoss<K>> {
    pub(crate) value: f64,
    pub(crate) loss: PointRows<K, R>,
}

/// The second derivatives along two ψ, with what they are made of.
enum Pair<'a, const K: usize, R: RowLoss<K>> {
    /// Both move the channels, by the motions of each and of both.
    Channels([&'a Motion; 2], Motion),
    /// One moves the likelihood, and its partial moves with the channels like any loss.
    Mixed(&'a Partial<K, R>, &'a Motion),
    /// Both move the likelihood.
    Likelihood(Partial<K, R>),
}

struct DesignMotionWorkspace<const K: usize, F: ChannelRowFamily<K>> {
    family: F,
    block_states: Vec<ParameterBlockState>,
    hyper_layout: CustomFamilyHyperLayout,
    designs: Vec<ChannelDesign>,
    /// By ψ, `None` for one that moves neither a design nor the family.
    motions: Vec<Option<PsiMotion<K, F::Row>>>,
    /// The rows for one coefficient direction, for two and for three.
    rows: [OnceLock<LikelihoodRows<F::Row>>; 3],
}

/// The design-motion terms of `family` at `block_states`.
pub(crate) fn workspace<const K: usize, F: ChannelRowFamily<K>>(
    family: &F,
    block_states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    hyper_layout: &CustomFamilyHyperLayout,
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
        block_states: block_states.to_vec(),
        hyper_layout: hyper_layout.clone(),
        designs: family.channel_designs(block_states, specs)?,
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
        Ok(Motion::new(
            designs,
            coefficients.map(|channel| self.block_states[channel.block].beta.view()),
        ))
    }

    fn first_motion(&self, psi: usize) -> Result<Option<PsiMotion<K, F::Row>>, String> {
        if let Some(axis) = self.hyper_layout.family_axis(psi) {
            return self.family.own_motion(&self.block_states, &[axis]).map(Some);
        }
        let Some((block, _, derivative)) = self.hyper_layout.design_derivative(psi) else {
            return Ok(None);
        };
        if block >= F::PREDICTORS {
            return Ok(None);
        }
        let p = self.block_states[block].beta.len();
        let label = format!("design of block {block} along ψ {psi}");
        self.motion(block, |n, rows| {
            resolve_custom_family_x_psi_map(derivative, n, p, rows, &label)
        })
        .map(|motion| Some(PsiMotion::Channels(motion)))
    }

    /// The second derivative along `a` and `b`. A ψ of the designs moves one block, so there is
    /// none along two of different blocks, or along one of them and one of the family's own.
    fn second_motion(&self, a: usize, b: usize) -> Result<PsiMotion<K, F::Row>, String> {
        let layout = &self.hyper_layout;
        if let (Some(a), Some(b)) = (layout.family_axis(a), layout.family_axis(b)) {
            return self.family.own_motion(&self.block_states, &[a, b]);
        }
        let (Some((block, _, first)), Some((other, _, second))) =
            (layout.design_derivative(a), layout.design_derivative(b))
        else {
            return Ok(PsiMotion::Channels(Motion::of_values(Vec::new())));
        };
        let p = self.block_states[block].beta.len();
        let label = format!("design of block {block} along ψ {a} and ψ {b}");
        self.motion(block, |n, rows| {
            if block != other {
                return Ok(PsiDesignMap::Zero { nrows: rows.len(), ncols: p });
            }
            resolve_custom_family_x_psi_psi_map(first, second, n, p, rows, &label)
        })
        .map(PsiMotion::Channels)
    }

    fn first(&self, psi: usize) -> Result<Option<&PsiMotion<K, F::Row>>, String> {
        let motion = self.motions.get(psi).ok_or_else(|| {
            format!("ψ {psi} is out of range for {} axes", self.motions.len())
        })?;
        Ok(motion.as_ref())
    }

    /// What `a` moves, what `b` moves, and the second derivative along both. `None` where one of
    /// them moves nothing.
    fn pair(&self, a: usize, b: usize) -> Result<Option<Pair<'_, K, F::Row>>, String> {
        let (Some(first), Some(second)) = (self.first(a)?, self.first(b)?) else {
            return Ok(None);
        };
        match (first, second, self.second_motion(a, b)?) {
            (PsiMotion::Channels(a), PsiMotion::Channels(b), PsiMotion::Channels(both)) => {
                Ok(Some(Pair::Channels([a, b], both)))
            }
            (PsiMotion::Likelihood(partial), PsiMotion::Channels(motion), _)
            | (PsiMotion::Channels(motion), PsiMotion::Likelihood(partial), _) => {
                Ok(Some(Pair::Mixed(partial, motion)))
            }
            (PsiMotion::Likelihood(_), PsiMotion::Likelihood(_), PsiMotion::Likelihood(both)) => {
                Ok(Some(Pair::Likelihood(both)))
            }
            _ => Err(format!("ψ {a} and ψ {b} move one thing, and both together another")),
        }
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
        let mut starts = Vec::with_capacity(self.block_states.len());
        let mut end = 0;
        for state in &self.block_states {
            starts.push(end);
            end += state.beta.len();
        }
        rows.reading(&self.designs, &starts)
    }
}

impl<const K: usize, F: ChannelRowFamily<K>> ExactNewtonJointPsiWorkspace
    for DesignMotionWorkspace<K, F>
{
    fn first_order_terms(&self, psi: usize) -> Result<Option<ExactNewtonJointPsiTerms>, String> {
        match self.first(psi)? {
            None => Ok(None),
            Some(PsiMotion::Channels(motion)) => {
                let rows = self.rows(1)?;
                channel_rows::first_order(&self.channels(rows), motion, &rows.rows).map(Some)
            }
            Some(PsiMotion::Likelihood(Partial { value, loss })) => {
                Ok(Some(ExactNewtonJointPsiTerms {
                    objective_psi: *value,
                    score_psi: loss.gradient()?,
                    hessian_psi: loss.hessian()?,
                    hessian_psi_operator: None,
                }))
            }
        }
    }

    fn second_order_terms(
        &self,
        a: usize,
        b: usize,
    ) -> Result<Option<ExactNewtonJointPsiSecondOrderTerms>, String> {
        let Some(pair) = self.pair(a, b)? else {
            return Ok(None);
        };
        let terms = match pair {
            Pair::Channels([a, b], both) => {
                let rows = self.rows(2)?;
                channel_rows::second_order(&self.channels(rows), a, b, &both, &rows.rows)?
            }
            Pair::Mixed(Partial { loss, .. }, motion) => {
                let moved = channel_rows::first_order(&loss.channels, motion, &loss.rows)?;
                ExactNewtonJointPsiSecondOrderTerms {
                    objective_psi_psi: moved.objective_psi,
                    score_psi_psi: moved.score_psi,
                    hessian_psi_psi: moved.hessian_psi,
                    hessian_psi_psi_operator: moved.hessian_psi_operator,
                }
            }
            Pair::Likelihood(Partial { value, loss }) => ExactNewtonJointPsiSecondOrderTerms {
                objective_psi_psi: value,
                score_psi_psi: loss.gradient()?,
                hessian_psi_psi: loss.hessian()?,
                hessian_psi_psi_operator: None,
            },
        };
        Ok(Some(terms))
    }

    fn hessian_directional_derivative(
        &self,
        psi: usize,
        u: &Array1<f64>,
    ) -> Result<Option<DriftDerivResult>, String> {
        let drift = match self.first(psi)? {
            None => return Ok(None),
            Some(PsiMotion::Channels(motion)) => {
                let rows = self.rows(2)?;
                channel_rows::hessian_drift(&self.channels(rows), motion, u, &rows.rows)?
            }
            Some(PsiMotion::Likelihood(partial)) => partial.loss.hessian_along(u)?,
        };
        Ok(Some(DriftDerivResult::Dense(drift)))
    }

    fn hessian_second_directional_derivative_all_beta_axes(
        &self,
        psi: usize,
        u: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        let motion = match self.first(psi)? {
            None => return Ok(None),
            Some(PsiMotion::Channels(motion)) => motion,
            Some(PsiMotion::Likelihood(partial)) => return partial.loss.along_each(&[u]).map(Some),
        };
        let rows = self.rows(3)?;
        let channels = self.channels(rows);
        let along = |axis: &Array1<f64>| {
            channel_rows::hessian_second_drift(&channels, motion, u, axis, &rows.rows)
        };
        channels.along_every_axis(along).map(Some)
    }

    fn second_order_hessian_directional_derivative_all_beta_axes(
        &self,
        a: usize,
        b: usize,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        let Some(pair) = self.pair(a, b)? else {
            return Ok(None);
        };
        let axes = match pair {
            Pair::Channels([a, b], both) => {
                let rows = self.rows(3)?;
                let channels = self.channels(rows);
                let motions = [a, b, &both];
                channels.along_every_axis(|axis| {
                    channel_rows::second_order_drift(&channels, motions, axis, &rows.rows)
                })?
            }
            Pair::Mixed(Partial { loss, .. }, motion) => {
                loss.channels.along_every_axis(|axis| {
                    channel_rows::hessian_drift(&loss.channels, motion, axis, &loss.rows)
                })?
            }
            Pair::Likelihood(partial) => partial.loss.along_each(&[])?,
        };
        Ok(Some(axes))
    }
}

/// The ψ hook of a [`ChannelRowFamily`].
macro_rules! design_motion_hooks {
    () => {
        fn exact_newton_joint_psi_workspace(
            &self,
            block_states: &[ParameterBlockState],
            specs: &[ParameterBlockSpec],
            hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        ) -> Result<Option<Arc<dyn ExactNewtonJointPsiWorkspace>>, String> {
            design_motion::workspace(self, block_states, specs, hyper_layout)
        }
    };
}
pub(crate) use design_motion_hooks;
