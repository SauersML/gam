//! The Jeffreys term of the outer criterion at one mode, and the derivatives of its curvature.
//!
//! The criterion's log-determinant reads `H_Φ`, the divided-difference curvature of
//! `Φ = ½ log|Zᵀ I Z|₊`, and where it prices the completion `C` of `−∇²Φ` it reads `H_Φ + C`.
//! Both are functions of the information `I(β, ψ)` and its coefficient derivatives, so a drift
//! along a coefficient vector and a drift along a ψ axis are one formula, fed with the
//! derivatives of `I` along another [`Direction`]. The information, its spectrum and its
//! coefficient-axis derivatives are formed once per mode, and every drift reads them.
use super::*;
use gam_solve::estimate::reml::jeffreys_subspace::{
    JeffreysDirectionFrame, JeffreysHphiDriftBase, JeffreysRotatedAxes,
    JointJeffreysExplicitMixedTraceWeights, JointJeffreysPlan,
};
use std::sync::PoisonError;

/// What the curvature is differentiated along.
#[derive(Clone, Copy)]
pub(crate) enum Direction<'a> {
    Beta(&'a Array1<f64>),
    Psi(usize),
}

/// The derivatives the evaluator reads, for a family it is not generic over.
pub(crate) trait JeffreysDrifts: Send + Sync {
    /// `D H_Φ[δ]` along each `δ`, plus `D C[δ]` with `completion`.
    fn first(
        &self,
        deltas: &[Array1<f64>],
        completion: bool,
    ) -> Result<Vec<Array2<f64>>, CustomFamilyError>;

    /// `D² H_Φ[u, v]` for each pair, plus `D² C[u, v]` with `completion`.
    fn second(
        &self,
        pairs: &[(Array1<f64>, Array1<f64>)],
        completion: bool,
    ) -> Result<Vec<Array2<f64>>, CustomFamilyError>;

    /// `D C[along]·v`, the completion's motion in a second mode response.
    fn completion_action(
        &self,
        along: Direction<'_>,
        v: &Array1<f64>,
    ) -> Result<Array1<f64>, CustomFamilyError>;

    /// Whether the family supplies the third information derivative
    /// [`Self::completion_action`] reads.
    fn completion_action_is_supplied(&self) -> bool;
}

/// The Jeffreys term of the outer criterion at one mode, from one information matrix.
///
/// `H_Φ` depends on ρ only through the mode, so the gradient of `½ log|H + S_λ + H_Φ|` carries
/// `½ tr[(·)⁻¹ D H_Φ[β̇]]` beside the likelihood's drift. `H + S_λ + H_Φ + C` is the Hessian of
/// the objective the mode minimizes, so the mode response is always solved on it (gam#979). The
/// criterion prices it too where the family supplies the completion's derivatives (gam#2894);
/// elsewhere its log-determinant keeps `H_Φ`, whose drift is exact.
pub(crate) struct OuterJeffreys<F> {
    pub(crate) value: f64,
    pub(crate) curvature: Array2<f64>,
    /// `C`, or `None` while the conditioning gate holds the term at zero.
    pub(crate) completion: Option<Array2<f64>>,
    /// `Some` with `completion`.
    pub(crate) calculus: Option<Arc<JeffreysCalculus<F>>>,
}

impl<F: CustomFamily + Clone + Send + Sync + 'static> OuterJeffreys<F> {
    /// `None` when the family has no Jeffreys term or no exact information.
    ///
    /// The completion is formed at every derivative order, so value screening and derivatives
    /// price one objective (#2460).
    pub(crate) fn at(
        family: &F,
        states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        ranges: &[(usize, usize)],
    ) -> Result<Option<Self>, CustomFamilyError> {
        if !family.joint_jeffreys_term_required() {
            return Ok(None);
        }
        let total = ranges.last().map_or(0, |(_, end)| *end);
        let Some(basis) = build_joint_jeffreys_subspace(family, specs, ranges)?
            .filter(|basis| total > 0 && basis.ncols() > 0)
        else {
            return Ok(None);
        };
        let Some(information) = family
            .joint_jeffreys_information_with_specs(states, specs)?
            .filter(|information| information.dim() == (total, total))
        else {
            return Ok(None);
        };
        let band = family.joint_jeffreys_information_assembly_band_with_specs(states, specs)?;
        let plan = JointJeffreysPlan::prepare_with_assembly_band(
            information.view(),
            basis.view(),
            band.as_ref().map(|band| band.view()),
        )?;
        if !plan.is_active() {
            return Ok(Some(Self {
                value: 0.0,
                curvature: Array2::zeros((total, total)),
                completion: None,
                calculus: None,
            }));
        }
        let eigenbasis = plan.ambient_eigenbasis();
        let rows = jeffreys_first_rotated_rows(family, states, specs, eigenbasis.view())?;
        let motion = if plan.hessian_motion_active() {
            Some(plan.hessian_motion_from_rotated_rows(&rows)?)
        } else {
            None
        };
        let completion = jeffreys_completion_on_plan(
            family,
            states,
            specs,
            &information,
            &basis,
            &plan,
            motion.as_ref(),
        )?;
        let base = JeffreysHphiDriftBase::prepare_with_plan_rotated_rows(plan.clone(), rows)?
            .ok_or_else(|| missing("first information derivatives"))?;
        let strength = family.joint_jeffreys_term_strength();
        Ok(Some(Self {
            value: plan.value() * strength,
            curvature: base.curvature() * strength,
            completion: Some(completion),
            calculus: Some(Arc::new(JeffreysCalculus {
                family: family.clone(),
                states: states.to_vec(),
                specs: specs.to_vec(),
                strength,
                total,
                plan,
                base,
                trace_snapshot: OnceLock::new(),
                kept: Mutex::new(Vec::new()),
                psi: OnceLock::new(),
                psi_second: OnceLock::new(),
            })),
        }))
    }

    /// Whether the criterion can carry the completion: it exists here, and the family supplies
    /// its derivatives.
    pub(crate) fn completion_is_differentiable(&self) -> bool {
        self.calculus.as_ref().is_some_and(|calculus| {
            calculus.family.jeffreys_completion_outer_derivatives().is_some()
        })
    }

    pub(crate) fn into_criterion(self, completion_priced: bool) -> JeffreysCriterion {
        JeffreysCriterion {
            value: self.value,
            curvature: self.curvature,
            completion: self.completion,
            completion_priced,
            drifts: self
                .calculus
                .map(|calculus| calculus as Arc<dyn JeffreysDrifts>),
        }
    }
}

/// The Jeffreys term as one evaluation of the criterion prices it.
pub(crate) struct JeffreysCriterion {
    pub(crate) value: f64,
    pub(crate) curvature: Array2<f64>,
    pub(crate) completion: Option<Array2<f64>>,
    pub(crate) completion_priced: bool,
    /// `Some` while the term is active.
    pub(crate) drifts: Option<Arc<dyn JeffreysDrifts>>,
}

/// `∂_s` of `Φ`, of `∂_βΦ` and of the criterion's Jeffreys curvature at fixed β, for a ψ axis or
/// a pair of them.
pub(crate) struct PsiMotion {
    pub(crate) value: f64,
    pub(crate) score: Array1<f64>,
    pub(crate) curvature: Array2<f64>,
}

/// The rows the information's ψ motion is read from (gam#4313).
///
/// `Φ` is a log-determinant of the full-data information, not a row sum, so reweighting a
/// subsample of its rows estimates neither `Φ` nor its motion. The likelihood's ψ terms may
/// follow the outer score subsample; the Jeffreys terms differentiate the `Φ` that is priced.
pub(crate) enum JeffreysPsiWorkspace {
    /// The likelihood's ψ workspace reads every row and serves `Φ` too.
    Likelihood,
    /// The likelihood's reads a subsample. `Φ` reads this one, or the family's per-axis hooks.
    FullData(Option<Arc<dyn ExactNewtonJointPsiWorkspace>>),
}

impl JeffreysPsiWorkspace {
    pub(crate) fn for_evaluation<F: CustomFamily + ?Sized>(
        family: &F,
        states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        layout: &CustomFamilyHyperLayout,
        options: &BlockwiseFitOptions,
        likelihood: Option<&Arc<dyn ExactNewtonJointPsiWorkspace>>,
    ) -> Result<Self, CustomFamilyError> {
        if likelihood.is_none()
            || options.outer_score_subsample.is_none()
            || !family.joint_jeffreys_term_required()
            || !family.joint_jeffreys_information_matches_observed_hessian()
        {
            return Ok(Self::Likelihood);
        }
        Ok(Self::FullData(
            family.exact_newton_joint_psi_workspace(states, specs, layout)?,
        ))
    }
}

/// One direction's first derivative of the information, and the share of every pair it enters.
struct Along {
    information: Array2<f64>,
    frame: JeffreysDirectionFrame,
}

/// The information's explicit motion along the ψ axes.
struct PsiInformation {
    layout: SharedCustomFamilyHyperLayout,
    workspace: Option<Arc<dyn ExactNewtonJointPsiWorkspace>>,
    /// `∂_ψ I`.
    first: Vec<Array2<f64>>,
    weights: Vec<JointJeffreysExplicitMixedTraceWeights>,
    /// The axes whose moved trace Hessian the workspace contracts in one pass.
    traced: Vec<usize>,
}

/// What a second derivative reads of one ψ axis.
struct PsiSecond {
    /// `{∂_ψ D I[e_a]}`.
    axes: Vec<Array2<f64>>,
    along: Arc<Along>,
}

/// The ψ direction `Σ_j α_j ψ_j`.
pub(crate) struct PsiDirection {
    alpha: Vec<f64>,
    /// `Some(j)` for the axis `ψ_j` itself.
    axis: Option<usize>,
    along: Arc<Along>,
}

pub(crate) struct JeffreysCalculus<F> {
    family: F,
    states: Vec<ParameterBlockState>,
    specs: Vec<ParameterBlockSpec>,
    strength: f64,
    total: usize,
    plan: JointJeffreysPlan,
    base: JeffreysHphiDriftBase,
    /// The family's trace contraction prepared at this mode, where it has one (gam#2979).
    trace_snapshot: OnceLock<Option<Arc<dyn ContractedTraceHessianAtSnapshot>>>,
    /// The coordinate responses a mixed drift has met, matched by exact bit pattern (#979).
    kept: Mutex<Vec<(Vec<u64>, Arc<Along>)>>,
    psi: OnceLock<PsiInformation>,
    /// Set for a Hessian evaluation only.
    psi_second: OnceLock<Vec<PsiSecond>>,
}

fn missing(derivative: &str) -> CustomFamilyError {
    CustomFamilyError::trial_point(format!(
        "the active Jeffreys term requires exact {derivative}, which the family does not supply"
    ))
}

fn bits(direction: &Array1<f64>) -> Vec<u64> {
    direction.iter().map(|entry| entry.to_bits()).collect()
}

/// `{Uᵀ D I[e_a] U}` as rows in the information's eigenbasis. A family that forms them itself
/// builds no `p × p` axis matrix (#1082).
pub(crate) fn jeffreys_first_rotated_rows<F: CustomFamily + Sync>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    basis: ndarray::ArrayView2<'_, f64>,
) -> Result<Array2<f64>, CustomFamilyError> {
    if let Some(rotated) = family.jeffreys_rotated_first_derivative() {
        return Ok(rotated.first_directional_rotated_all_axes(states, specs, basis)?);
    }
    let axes = family
        .joint_jeffreys_information_directional_derivative_all_axes_with_specs(states, specs)?
        .ok_or_else(|| missing("first information derivatives"))?;
    Ok(jeffreys_rotated_axis_rows(&axes, basis)?)
}

/// The motion a family publishes for an information that is not the observed Hessian (gam#2922).
/// The observed Hessian's motion would differentiate another matrix than the value prices.
fn published<T>(motion: JeffreysInformationMotion<T>, psi: usize) -> Result<T, CustomFamilyError> {
    motion
        .published()
        .map_err(|reason| CustomFamilyError::UnsupportedConfiguration {
            reason: format!(
                "hyper axis {psi}: the Jeffreys information is not the observed joint Hessian and \
                 moves with this hyperparameter, but {reason}"
            ),
        })
}

fn combination(
    weights: impl Iterator<Item = f64>,
    matrices: &[Array2<f64>],
    total: usize,
) -> Array2<f64> {
    let mut sum = Array2::zeros((total, total));
    for (weight, matrix) in weights.zip(matrices).filter(|(weight, _)| *weight != 0.0) {
        sum.scaled_add(weight, matrix);
    }
    sum
}

impl<F: CustomFamily + Clone + Send + Sync + 'static> JeffreysCalculus<F> {
    fn observed(&self) -> bool {
        self.family.joint_jeffreys_information_matches_observed_hessian()
    }

    fn psi(&self) -> Result<&PsiInformation, CustomFamilyError> {
        self.psi
            .get()
            .ok_or_else(|| missing("psi derivatives of the information"))
    }

    fn psi_second(&self, psi: usize) -> Result<&PsiSecond, CustomFamilyError> {
        self.psi_second
            .get()
            .and_then(|axes| axes.get(psi))
            .ok_or_else(|| missing("mixed psi-coefficient information derivatives"))
    }

    /// `D I[u]`.
    fn information(&self, u: &Array1<f64>) -> Result<Array2<f64>, CustomFamilyError> {
        self.family
            .joint_jeffreys_information_directional_derivative_with_specs(
                &self.states,
                &self.specs,
                u,
            )?
            .ok_or_else(|| missing("first information derivatives"))
    }

    /// Hand `consume` the rotated `{D²I[u, e_a]}` of every direction, all from one family request
    /// (#979, #1082).
    fn each_rotated(
        &self,
        directions: &[Array1<f64>],
        consume: &mut dyn FnMut(usize, JeffreysRotatedAxes) -> Result<(), String>,
    ) -> Result<(), CustomFamilyError> {
        let complete = self
            .family
            .joint_jeffreys_information_second_directional_rotated_all_axes_each_with_specs(
                &self.states,
                &self.specs,
                directions,
                self.base.ambient_eigenbasis(),
                &mut |index, rows| consume(index, self.base.rotated_axes_from_rows(rows)?),
            )?;
        if complete {
            Ok(())
        } else {
            Err(missing("second information derivatives"))
        }
    }

    fn alongs(&self, directions: &[Array1<f64>]) -> Result<Vec<Arc<Along>>, CustomFamilyError> {
        let informations = directions
            .iter()
            .map(|direction| self.information(direction))
            .collect::<Result<Vec<_>, _>>()?;
        let mut frames: Vec<Option<JeffreysDirectionFrame>> = Vec::new();
        frames.resize_with(directions.len(), || None);
        self.each_rotated(directions, &mut |index, axes| {
            frames[index] = Some(self.base.direction_frame_from_rotated(&informations[index], axes)?);
            Ok(())
        })?;
        informations
            .into_iter()
            .zip(frames)
            .map(|(information, frame)| {
                Ok(Arc::new(Along {
                    information,
                    frame: frame.ok_or_else(|| missing("second information derivatives"))?,
                }))
            })
            .collect()
    }

    /// The derivatives along a coordinate response, kept for the pairs that repeat it.
    fn kept_along(&self, u: &Array1<f64>) -> Result<Arc<Along>, CustomFamilyError> {
        let key = bits(u);
        let kept = || self.kept.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((_, along)) = kept().iter().find(|(seen, _)| *seen == key) {
            return Ok(Arc::clone(along));
        }
        let along = self
            .alongs(std::slice::from_ref(u))?
            .pop()
            .ok_or_else(|| missing("second information derivatives"))?;
        kept().push((key, Arc::clone(&along)));
        Ok(along)
    }

    /// `D² I[u, v]`.
    fn mixed_information(
        &self,
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Array2<f64>, CustomFamilyError> {
        self.family
            .joint_jeffreys_information_second_directional_derivative_with_specs(
                &self.states,
                &self.specs,
                u,
                v,
            )?
            .ok_or_else(|| missing("second information derivatives"))
    }

    /// The rotated `{D³ I[d, v, e_a]}`.
    fn third(
        &self,
        d: Direction<'_>,
        v: &Array1<f64>,
    ) -> Result<JeffreysRotatedAxes, CustomFamilyError> {
        let absent = || missing("third information derivatives (fifth likelihood derivatives)");
        let psi = match d {
            Direction::Beta(u) => {
                let rows = self
                    .family
                    .jeffreys_third_information_derivative()
                    .ok_or_else(absent)?
                    .third_directional_rotated_all_axes(
                        &self.states,
                        &self.specs,
                        u,
                        v,
                        self.base.ambient_eigenbasis(),
                    )?
                    .ok_or_else(absent)?;
                return Ok(self.base.rotated_axes_from_rows(rows)?);
            }
            Direction::Psi(psi) => psi,
        };
        let motion = self.psi()?;
        let axes = if !self.observed() {
            published(
                self.family.joint_jeffreys_information_psi_directional_second_all_axes(
                    &self.states,
                    &self.specs,
                    &motion.layout,
                    psi,
                    v,
                )?,
                psi,
            )?
        } else {
            match motion.workspace.as_ref() {
                Some(workspace) => {
                    workspace.hessian_second_directional_derivative_all_beta_axes(psi, v)?
                }
                None => self
                    .family
                    .exact_newton_joint_psihessian_second_directional_derivative_all_beta_axes(
                        &self.states,
                        &self.specs,
                        &motion.layout,
                        psi,
                        v,
                    )?,
            }
            .ok_or_else(absent)?
        };
        Ok(self.base.rotate_axes(&axes)?)
    }

    /// `∂_{ψ_i}∂_{ψ_j} I`.
    pub(crate) fn psi_psi_information(
        &self,
        i: usize,
        j: usize,
    ) -> Result<Array2<f64>, CustomFamilyError> {
        let motion = self.psi()?;
        if !self.observed() {
            return published(
                self.family.joint_jeffreys_information_psi_second_derivative(
                    &self.states,
                    &self.specs,
                    &motion.layout,
                    i,
                    j,
                )?,
                i,
            );
        }
        let terms = second_order_terms(
            &self.family,
            &self.states,
            &self.specs,
            &motion.layout,
            motion.workspace.as_ref(),
            i,
            j,
        )?;
        Ok(terms.map_or_else(
            || Array2::zeros((self.total, self.total)),
            |terms| dense_hessian(&terms.hessian_psi_psi, terms.hessian_psi_psi_operator.as_ref()),
        ))
    }

    /// `{∂_{ψ_i}∂_{ψ_j} D I[e_a]}`.
    fn psi_psi_axes(&self, i: usize, j: usize) -> Result<Vec<Array2<f64>>, CustomFamilyError> {
        let motion = self.psi()?;
        if !self.observed() {
            return published(
                self.family.joint_jeffreys_information_psi_second_derivative_all_axes(
                    &self.states,
                    &self.specs,
                    &motion.layout,
                    i,
                    j,
                )?,
                i,
            );
        }
        match motion.workspace.as_ref() {
            Some(workspace) => {
                workspace.second_order_hessian_directional_derivative_all_beta_axes(i, j)?
            }
            None => self
                .family
                .exact_newton_joint_psisecond_order_hessian_directional_derivative_all_beta_axes(
                    &self.states,
                    &self.specs,
                    &motion.layout,
                    i,
                    j,
                )?,
        }
        .ok_or_else(|| missing("third information derivatives"))
    }

    /// `{∂_ψ D I[e_a]}`, from the workspace that supplied `∂_ψ I` so that one row measure serves
    /// both, and from the family only when there is none.
    fn psi_axes(
        &self,
        motion: &PsiInformation,
        psi: usize,
    ) -> Result<Vec<Array2<f64>>, CustomFamilyError> {
        let total = self.total;
        let axes = if !self.observed() {
            published(
                self.family.joint_jeffreys_information_psi_derivative_all_axes(
                    &self.states,
                    &self.specs,
                    &motion.layout,
                    psi,
                )?,
                psi,
            )?
        } else {
            match motion.workspace.as_ref() {
                Some(workspace) => workspace
                    .hessian_directional_derivatives_all_beta_axes(psi, total)?
                    .map(|axes| axes.iter().map(dense_drift).collect()),
                None => self
                    .family
                    .exact_newton_joint_psihessian_directional_derivatives_all_beta_axes(
                        &self.states,
                        &self.specs,
                        &motion.layout,
                        psi,
                    )?,
            }
            .ok_or_else(|| missing("mixed psi-coefficient information derivatives"))?
        };
        if axes.len() != total || axes.iter().any(|axis| axis.dim() != (total, total)) {
            return Err(CustomFamilyError::trial_point(format!(
                "hyper axis {psi}: the information's {} coefficient-axis derivatives do not have \
                 the shape of {total} coefficients",
                axes.len()
            )));
        }
        Ok(axes)
    }

    /// Give the calculus the information's ψ motion, and return the first-order motion of the
    /// term along every ψ axis (gam#1607, gam#854). The curvature's includes the completion's
    /// with `completion`; `second_order` keeps what the pairs read.
    ///
    /// `likelihood` holds the likelihood's first-order terms, which `∂_ψ I` is read from when
    /// both read the same rows.
    pub(crate) fn psi_motion(
        &self,
        layout: &SharedCustomFamilyHyperLayout,
        rows: &JeffreysPsiWorkspace,
        likelihood_workspace: Option<&Arc<dyn ExactNewtonJointPsiWorkspace>>,
        likelihood: &[ExactNewtonJointPsiTerms],
        completion: bool,
        second_order: bool,
    ) -> Result<Vec<PsiMotion>, CustomFamilyError> {
        let total = self.total;
        let base = &self.base;
        let dense = |terms: &[ExactNewtonJointPsiTerms]| -> Vec<Array2<f64>> {
            terms
                .iter()
                .map(|terms| dense_hessian(&terms.hessian_psi, terms.hessian_psi_operator.as_ref()))
                .collect()
        };
        let (workspace, first) = match rows {
            _ if !self.observed() => {
                let first = (0..layout.len())
                    .map(|psi| {
                        published(
                            self.family.joint_jeffreys_information_psi_derivative(
                                &self.states,
                                &self.specs,
                                layout,
                                psi,
                            )?,
                            psi,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                (None, first)
            }
            JeffreysPsiWorkspace::Likelihood => (likelihood_workspace.cloned(), dense(likelihood)),
            JeffreysPsiWorkspace::FullData(workspace) => {
                let terms = first_order_terms(
                    &self.family,
                    &self.states,
                    &self.specs,
                    layout,
                    workspace.as_ref(),
                    total,
                )?;
                (workspace.clone(), dense(&terms))
            }
        };
        let weights = first
            .iter()
            .map(|information| self.plan.explicit_param_mixed_trace_weights(information))
            .collect::<Result<Vec<_>, String>>()?;
        let completion_reads_axes = completion && base.hessian_motion_active();
        // gam#979: one row pass that contracts `{∂_ψ D I[e_a]}` on the two weights a gradient
        // reads replaces forming them.
        let contracted = match workspace
            .as_ref()
            .filter(|_| !second_order && !completion_reads_axes)
            .and_then(|workspace| workspace.all_beta_axes_contractions())
        {
            Some(contractor) => {
                let mixed: Vec<Array2<f64>> = weights
                    .iter()
                    .map(|weights| weights.mixed_information.clone())
                    .collect();
                contractor
                    .hessian_all_beta_axes_contractions(&|| base.ambient_axis_kernels(), &mixed)?
            }
            None => None,
        };
        if let Some(contracted) = contracted.as_ref()
            && (contracted.len() != layout.len()
                || contracted.iter().any(|(kernel, mixed)| {
                    kernel.dim() != (total, total) || mixed.len() != total
                }))
        {
            return Err(CustomFamilyError::trial_point(format!(
                "the hyper workspace returned {} explicit Jeffreys contractions of the wrong shape \
                 for {} hyper axes",
                contracted.len(),
                layout.len()
            )));
        }
        let traced = match workspace.as_ref() {
            Some(workspace) => workspace.contracted_trace_hessian_psi_axes()?,
            None => Vec::new(),
        };
        let motion = self.psi.get_or_init(|| PsiInformation {
            layout: Arc::clone(layout),
            workspace,
            first,
            weights,
            traced,
        });
        let mut motions = Vec::with_capacity(layout.len());
        let mut kept = Vec::new();
        for (psi, information) in motion.first.iter().enumerate() {
            let (score, mut curvature, axes) = match contracted.as_ref() {
                Some(contracted) => {
                    let (kernel, mixed) = &contracted[psi];
                    (
                        base.explicit_score(information, None)? + mixed,
                        base.perturbation_derivative_from_axis_contractions(information, kernel)?,
                        None,
                    )
                }
                None => {
                    let axes = self.psi_axes(motion, psi)?;
                    let rotated = base.rotate_axes(&axes)?;
                    (
                        base.explicit_score(information, Some(&rotated))?,
                        base.perturbation_derivative_from_rotated_axes(information, &rotated)?,
                        Some((axes, rotated)),
                    )
                }
            };
            if completion {
                let rotated = axes.as_ref().map(|(_, rotated)| rotated);
                let rotated = rotated.filter(|_| completion_reads_axes);
                curvature += &self.completion_psi(psi, information, rotated)?;
            }
            if let Some((axes, rotated)) = axes.filter(|_| second_order) {
                let along = Arc::new(Along {
                    information: information.clone(),
                    frame: base.direction_frame_from_rotated(information, rotated)?,
                });
                kept.push(PsiSecond { axes, along });
            }
            motions.push(self.scaled(PsiMotion {
                value: self.plan.explicit_param_derivative(information)?,
                score,
                curvature,
            })?);
        }
        if second_order {
            self.psi_second.get_or_init(|| kept);
        }
        Ok(motions)
    }

    fn scaled(&self, mut motion: PsiMotion) -> Result<PsiMotion, CustomFamilyError> {
        motion.value *= self.strength;
        motion.score *= self.strength;
        motion.curvature *= self.strength;
        if motion.value.is_finite() && motion.score.iter().all(|entry| entry.is_finite()) {
            Ok(motion)
        } else {
            Err(CustomFamilyError::trial_point(
                "the Jeffreys term's explicit psi derivative is not finite",
            ))
        }
    }

    pub(crate) fn psi_direction(&self, alpha: &[f64]) -> Result<PsiDirection, CustomFamilyError> {
        let mut moved = alpha.iter().enumerate().filter(|(_, weight)| **weight != 0.0);
        let (axis, along) = match (moved.next(), moved.next()) {
            (Some((psi, &1.0)), None) => (Some(psi), Arc::clone(&self.psi_second(psi)?.along)),
            _ => {
                let mut axes = vec![Array2::zeros((self.total, self.total)); self.total];
                for (psi, &weight) in alpha.iter().enumerate().filter(|(_, weight)| **weight != 0.0) {
                    for (sum, axis) in axes.iter_mut().zip(&self.psi_second(psi)?.axes) {
                        sum.scaled_add(weight, axis);
                    }
                }
                let information = combination(alpha.iter().copied(), &self.psi()?.first, self.total);
                let frame = self
                    .base
                    .direction_frame_from_rotated(&information, self.base.rotate_axes(&axes)?)?;
                (None, Arc::new(Along { information, frame }))
            }
        };
        Ok(PsiDirection {
            alpha: alpha.to_vec(),
            axis,
            along,
        })
    }

    /// The explicit second-order motion along `ψ_i` and `along`, where `mixed` is the
    /// information's own. The curvature's includes the completion's with `completion`, which a
    /// single axis `along` serves (gam#2930).
    pub(crate) fn psi_pair(
        &self,
        i: usize,
        along: &PsiDirection,
        mixed: &Array2<f64>,
        completion: bool,
    ) -> Result<PsiMotion, CustomFamilyError> {
        let own = &self.psi_second(i)?.along;
        let mut third = vec![Array2::zeros((self.total, self.total)); self.total];
        for (j, &weight) in along.alpha.iter().enumerate().filter(|(_, weight)| **weight != 0.0) {
            for (sum, axis) in third.iter_mut().zip(self.psi_psi_axes(i, j)?) {
                sum.scaled_add(weight, &axis);
            }
        }
        let third = self.base.rotate_axes(&third)?;
        let completed = match along.axis {
            _ if !completion => None,
            Some(j) => Some((Direction::Psi(i), Direction::Psi(j))),
            None => return Err(missing("completion derivatives along a combination of psi axes")),
        };
        self.scaled(PsiMotion {
            value: self.psi()?.weights[i].contract(&along.along.information, mixed)?,
            score: self.base.explicit_score_pair(
                &own.information,
                &along.along.information,
                mixed,
                own.frame.axes(),
                along.along.frame.axes(),
                &third,
            )?,
            curvature: self.along_both(own, &along.along, mixed, &third, completed)?,
        })
    }

    /// `∂_ψ D_β` of the criterion's Jeffreys curvature along `v`.
    pub(crate) fn psi_drift(
        &self,
        psi: usize,
        v: &Array1<f64>,
        completion: bool,
    ) -> Result<Array2<f64>, CustomFamilyError> {
        let second = self.psi_second(psi)?;
        let mixed = combination(v.iter().copied(), &second.axes, self.total);
        let third = self.third(Direction::Psi(psi), v)?;
        let completed = completion.then_some((Direction::Psi(psi), Direction::Beta(v)));
        Ok(self.along_both(&second.along, &*self.kept_along(v)?, &mixed, &third, completed)?
            * self.strength)
    }

    /// `D² H_Φ` along two directions, plus `D² C` along the two that `completed` names. Before
    /// the strength.
    fn along_both(
        &self,
        d: &Along,
        e: &Along,
        mixed: &Array2<f64>,
        third: &JeffreysRotatedAxes,
        completed: Option<(Direction<'_>, Direction<'_>)>,
    ) -> Result<Array2<f64>, CustomFamilyError> {
        let base = &self.base;
        let mut drift =
            base.mixed_perturbation_derivative_from_frames(&d.frame, &e.frame, mixed, third)?;
        if let Some((along_d, along_e)) = completed {
            let moving = base.hessian_motion_active();
            drift += &base.completion_second_drift_matrix(
                &d.information,
                &e.information,
                mixed,
                moving.then(|| d.frame.axes()),
                moving.then(|| e.frame.axes()),
                moving.then_some(third),
                &|weight| self.trace_hessian(weight),
                &|weight| self.trace_along(along_d, weight),
                &|weight| self.trace_along(along_e, weight),
                &|weight| self.trace_along_both(along_d, along_e, weight),
            )?;
        }
        Ok(drift)
    }

    fn trace_snapshot(
        &self,
    ) -> Result<Option<&Arc<dyn ContractedTraceHessianAtSnapshot>>, String> {
        if self.trace_snapshot.get().is_none() {
            let prepared = self
                .family
                .joint_jeffreys_information_contracted_trace_hessian_at_snapshot(
                    &self.states,
                    &self.specs,
                )?;
            self.trace_snapshot.get_or_init(|| prepared);
        }
        Ok(self.trace_snapshot.get().and_then(Option::as_ref))
    }

    /// `∇²_β tr(W·I)`.
    fn trace_hessian(&self, weight: &Array2<f64>) -> Result<Array2<f64>, String> {
        match self.trace_snapshot()? {
            Some(prepared) => prepared.contract(weight),
            None => self
                .family
                .joint_jeffreys_information_contracted_trace_hessian_with_specs(
                    &self.states,
                    &self.specs,
                    weight,
                ),
        }?
        .ok_or_else(|| missing("contracted trace Hessian").to_string())
    }

    /// [`Self::trace_hessian`] differentiated along `d`.
    fn trace_along(&self, d: Direction<'_>, weight: &Array2<f64>) -> Result<Array2<f64>, String> {
        let absent = || missing("directional contracted trace Hessian").to_string();
        match d {
            Direction::Beta(u) => self
                .family
                .jeffreys_completion_outer_derivatives()
                .ok_or_else(absent)?
                .contracted_trace_hessian_directional(&self.states, &self.specs, weight, u)?,
            Direction::Psi(psi) => self
                .psi_workspace()?
                .contracted_trace_hessian_psi(psi, weight)?,
        }
        .ok_or_else(absent)
    }

    /// [`Self::trace_hessian`] differentiated along `d` and `e`.
    fn trace_along_both(
        &self,
        d: Direction<'_>,
        e: Direction<'_>,
        weight: &Array2<f64>,
    ) -> Result<Array2<f64>, String> {
        let absent = || missing("second directional contracted trace Hessian").to_string();
        match (d, e) {
            (Direction::Beta(u), Direction::Beta(v)) => self
                .family
                .jeffreys_completion_outer_derivatives()
                .ok_or_else(absent)?
                .contracted_trace_hessian_second_directional(&self.states, &self.specs, weight, u, v)?,
            (Direction::Psi(i), Direction::Psi(j)) => self
                .psi_workspace()?
                .contracted_trace_hessian_psi_pair(i, j, weight)?,
            (Direction::Psi(psi), Direction::Beta(v)) | (Direction::Beta(v), Direction::Psi(psi)) => self
                .psi_workspace()?
                .contracted_trace_hessian_psi_directional(psi, weight, v)?,
        }
        .ok_or_else(absent)
    }

    fn psi_workspace(&self) -> Result<&Arc<dyn ExactNewtonJointPsiWorkspace>, String> {
        self.psi
            .get()
            .and_then(|motion| motion.workspace.as_ref())
            .ok_or_else(|| missing("psi-moved contracted trace Hessian").to_string())
    }

    /// `D C[d]` before the strength; `axes` is `{D²I[d, e_a]}` where the gate or the floor moves.
    fn completion_drift(
        &self,
        d: Direction<'_>,
        information: &Array2<f64>,
        axes: Option<&JeffreysRotatedAxes>,
    ) -> Result<Array2<f64>, String> {
        self.base.completion_drift_matrix(
            information,
            axes,
            &|weight| self.trace_hessian(weight),
            &|weight| self.trace_along(d, weight),
        )
    }

    /// `∂C/∂ψ` at fixed β before the strength (gam#2930): in one pass where the workspace
    /// contracts the moved trace Hessian, and column by column from the completion's action
    /// elsewhere.
    fn completion_psi(
        &self,
        psi: usize,
        information: &Array2<f64>,
        axes: Option<&JeffreysRotatedAxes>,
    ) -> Result<Array2<f64>, CustomFamilyError> {
        let along = Direction::Psi(psi);
        if self.psi()?.traced.contains(&psi) {
            return Ok(self.completion_drift(along, information, axes)?);
        }
        let mut columns = Array2::<f64>::zeros((self.total, self.total));
        let mut unit = Array1::<f64>::zeros(self.total);
        for axis in 0..self.total {
            unit[axis] = 1.0;
            let third = self.third(along, &unit)?;
            self.each_rotated(std::slice::from_ref(&unit), &mut |_, axes_unit| {
                columns
                    .column_mut(axis)
                    .assign(&self.base.completion_drift_action_from_rotated(
                        &unit,
                        information,
                        &axes_unit,
                        axes,
                        &third,
                    )?);
                Ok(())
            })?;
            unit[axis] = 0.0;
        }
        Ok((&columns + &columns.t()) * 0.5)
    }

    /// Whether the completion's `∂²/∂ψ∂ψ` and `∂_ψ D_β` exist for every ψ axis.
    pub(crate) fn completion_psi_curvature_is_served(&self) -> bool {
        self.psi.get().is_some_and(|motion| {
            (0..motion.first.len()).all(|psi| motion.traced.contains(&psi))
        })
    }
}

impl<F: CustomFamily + Clone + Send + Sync + 'static> JeffreysDrifts for JeffreysCalculus<F> {
    fn first(
        &self,
        deltas: &[Array1<f64>],
        completion: bool,
    ) -> Result<Vec<Array2<f64>>, CustomFamilyError> {
        if deltas.is_empty() {
            return Ok(Vec::new());
        }
        let base = &self.base;
        let informations = deltas
            .iter()
            .map(|delta| self.information(delta))
            .collect::<Result<Vec<_>, _>>()?;
        let completion_reads_axes = completion && base.hessian_motion_active();
        let mut drifts: Vec<Option<Array2<f64>>> = vec![None; deltas.len()];
        let mut close = |index: usize,
                         mut drift: Array2<f64>,
                         axes: Option<&JeffreysRotatedAxes>|
         -> Result<(), String> {
            if completion {
                drift += &self.completion_drift(
                    Direction::Beta(&deltas[index]),
                    &informations[index],
                    axes.filter(|_| completion_reads_axes),
                )?;
            }
            drifts[index] = Some(drift * self.strength);
            Ok(())
        };
        match self
            .family
            .jeffreys_axis_contractions()
            .filter(|_| !completion_reads_axes)
        {
            // The contractions `⟨D²I[δ, e_a], K_b⟩` close the drift without forming any
            // direction's axes (#2668).
            Some(contractor) => contractor.second_directional_axis_contractions_each(
                &self.states,
                &self.specs,
                deltas,
                &|| base.ambient_axis_kernels(),
                &mut |index, kernel| {
                    let drift = base.perturbation_derivative_from_axis_contractions(
                        &informations[index],
                        &kernel,
                    )?;
                    close(index, drift, None)
                },
            )?,
            None => self.each_rotated(deltas, &mut |index, axes| {
                let drift =
                    base.perturbation_derivative_from_rotated_axes(&informations[index], &axes)?;
                close(index, drift, Some(&axes))
            })?,
        }
        drifts
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| missing("second information derivatives"))
    }

    fn second(
        &self,
        pairs: &[(Array1<f64>, Array1<f64>)],
        completion: bool,
    ) -> Result<Vec<Array2<f64>>, CustomFamilyError> {
        use rayon::iter::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator};
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        // The `k(k+1)/2` pairs of an outer Hessian draw on `k` mode responses, so each
        // response's derivatives are formed once for the batch (#979).
        let mut keys: Vec<Vec<u64>> = Vec::new();
        let mut directions: Vec<Array1<f64>> = Vec::new();
        let mut slot = |direction: &Array1<f64>| {
            let key = bits(direction);
            keys.iter().position(|seen| *seen == key).unwrap_or_else(|| {
                keys.push(key);
                directions.push(direction.clone());
                keys.len() - 1
            })
        };
        let ends: Vec<(usize, usize)> = pairs.iter().map(|(u, v)| (slot(u), slot(v))).collect();
        let alongs = self.alongs(&directions)?;
        if completion {
            // The pairs share one snapshot, so none of them prepares it.
            self.trace_snapshot()?;
        }
        // Every pair is evaluated and the first refusal in pair order is returned (#1082).
        let drifts: Vec<Result<Array2<f64>, CustomFamilyError>> = pairs
            .par_iter()
            .zip(ends.par_iter())
            .map(|((u, v), &(at_u, at_v))| {
                let mixed = self.mixed_information(u, v)?;
                let third = self.third(Direction::Beta(u), v)?;
                let completed = completion.then_some((Direction::Beta(u), Direction::Beta(v)));
                Ok(self.along_both(&alongs[at_u], &alongs[at_v], &mixed, &third, completed)?
                    * self.strength)
            })
            .collect();
        drifts.into_iter().collect()
    }

    fn completion_action(
        &self,
        along: Direction<'_>,
        v: &Array1<f64>,
    ) -> Result<Array1<f64>, CustomFamilyError> {
        let moved = match along {
            Direction::Beta(u) => self.kept_along(u)?,
            Direction::Psi(psi) => Arc::clone(&self.psi_second(psi)?.along),
        };
        Ok(self.base.completion_drift_action_from_rotated(
            v,
            &moved.information,
            self.kept_along(v)?.frame.axes(),
            self.base
                .hessian_motion_active()
                .then(|| moved.frame.axes()),
            &self.third(along, v)?,
        )? * self.strength)
    }

    fn completion_action_is_supplied(&self) -> bool {
        self.family.jeffreys_third_information_derivative().is_some()
    }
}
