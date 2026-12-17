//! Joint second-derivative correction, the `HessianDerivativeProvider`
//! implementations (borrowed / owned / Jeffreys-aware), scaled hyper-
//! operators, and the ext-coord bundle, split out of `outer_objective.rs`
//! by concern (#1145). Re-exported via `custom_family`.

use super::*;
use gam_solve::estimate::reml::reml_outer_engine::formed_second_derivative_corrections_applied;
use std::sync::PoisonError;

/// `D_βH[δ]` along one direction.
pub(crate) type DriftFn = Arc<
    dyn Fn(&Array1<f64>) -> Result<Option<DriftDerivResult>, CustomFamilyError> + Send + Sync,
>;

/// `D_βH[δ]` along many directions, from one pass over the rows.
pub(crate) type DriftManyFn = Arc<
    dyn Fn(&[Array1<f64>]) -> Result<Vec<Option<DriftDerivResult>>, CustomFamilyError>
        + Send
        + Sync,
>;

/// `D²_βH[u, v]` for one pair.
pub(crate) type SecondDriftFn = Arc<
    dyn Fn(&Array1<f64>, &Array1<f64>) -> Result<Option<DriftDerivResult>, CustomFamilyError>
        + Send
        + Sync,
>;

/// `D²_βH[u, v]` for many pairs, from one pass over the rows.
pub(crate) type SecondDriftManyFn = Arc<
    dyn Fn(&[(Array1<f64>, Array1<f64>)]) -> Result<Vec<Option<DriftDerivResult>>, CustomFamilyError>
        + Send
        + Sync,
>;

/// `tr(Fᵀ·C·F)` of each `(v_k, v_l, u_kl)` triple's second-order correction
/// `C` against the logdet factor `F` (gam#2922); `None` when unavailable.
pub(crate) type SecondCorrectionTracesFn = Arc<
    dyn Fn(
            &Array2<f64>,
            &[(Array1<f64>, Array1<f64>, Array1<f64>)],
        ) -> Result<Option<Vec<f64>>, CustomFamilyError>
        + Send
        + Sync,
>;

/// `inner + drift`, where an operator keeps its form and gains a dense companion.
pub(crate) fn add_dense(
    inner: Option<DriftDerivResult>,
    drift: Array2<f64>,
    dim_hint: usize,
) -> DriftDerivResult {
    match inner {
        None => DriftDerivResult::Dense(drift),
        Some(DriftDerivResult::Dense(dense)) => DriftDerivResult::Dense(dense + &drift),
        Some(DriftDerivResult::Operator(operator)) => {
            DriftDerivResult::Operator(Arc::new(CompositeHyperOperator {
                dense: Some(drift),
                operators: vec![operator],
                dim_hint,
            }))
        }
    }
}

/// The β-derivatives of the likelihood curvature `H` at one mode.
///
/// The evaluator hands over `v_k = H⁻¹(A_k β̂)`, and `∂β̂/∂ρ_k = −v_k`. Every closure here
/// takes the perturbation `δβ` itself, so the provider negates `v_k` before it calls one.
pub(crate) struct JointDerivProvider {
    pub(crate) compute_dh: DriftFn,
    pub(crate) compute_dh_many: Option<DriftManyFn>,
    pub(crate) compute_d2h: SecondDriftFn,
    pub(crate) compute_d2h_many: Option<SecondDriftManyFn>,
    /// The second-order corrections' logdet traces from the workspace's row
    /// kernels (gam#2922), for the drifts `compute_dh` and `compute_d2h` form.
    pub(crate) second_correction_traces: Option<SecondCorrectionTracesFn>,
    /// Where `H` is not the inner objective's Hessian, what the latter has beyond it.
    pub(crate) stationarity: Option<StationarityRemainder>,
}

/// `C = M_stationarity − M_criterion` of a family with a
/// [`CustomFamily::criterion_curvature_family`] (gam#2748): the inner solve's curvature is the
/// criterion's plus `C`.
pub(crate) struct StationarityRemainder {
    /// `C` at the mode, which the operator of the mode response adds.
    pub(crate) curvature: Array2<f64>,
    /// `Ċ_j v_i + ∂_iC v_j`, which the second mode response's right-hand side adds.
    pub(crate) motion: ModeResponseRhsCorrectionFn,
}

impl StationarityRemainder {
    /// What `family`'s curvature at the `solved` mode has beyond the `criterion`'s, and the same
    /// mode with the latter.
    pub(crate) fn between<F: CustomFamily + Clone + Send + Sync + 'static>(
        family: &F,
        criterion: &F,
        solved: &ModeCurvature,
        specs: &[ParameterBlockSpec],
        hyper_layout: &SharedCustomFamilyHyperLayout,
        options: &BlockwiseFitOptions,
    ) -> Result<(Self, ModeCurvature), CustomFamilyError> {
        let unsupported = |reason: String| CustomFamilyError::UnsupportedConfiguration { reason };
        let missing = move |part: &str| {
            unsupported(format!(
                "a criterion with a curvature of its own needs {part} of both curvatures"
            ))
        };
        if solved.likelihood.rescaled {
            return Err(unsupported(
                "a criterion with a curvature of its own takes no rescaled one".to_string(),
            ));
        }
        let stationarity = solved
            .workspace
            .clone()
            .ok_or_else(|| missing("the Hessian workspace"))?;
        let workspace = criterion
            .exact_newton_joint_hessian_workspace_with_options(&solved.states, specs, options)?
            .ok_or_else(|| missing("the Hessian workspace"))?;
        let hessian = symmetrized_square_matrix(
            workspace.hessian_dense()?.ok_or_else(|| missing("the Hessian"))?,
            solved.beta.len(),
            "the criterion's own joint Hessian",
        )?;
        let curvature = &solved.likelihood.hessian - &hessian;

        // `D_βC[u]`, formed once for each response the pairs share.
        let drifting = Arc::clone(&workspace);
        let kept = Mutex::new(Vec::<(Array1<f64>, Arc<Array2<f64>>)>::new());
        let along = move |u: &Array1<f64>| -> Result<Arc<Array2<f64>>, CustomFamilyError> {
            let kept = || kept.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some((_, drift)) = kept().iter().find(|(seen, _)| seen == u) {
                return Ok(Arc::clone(drift));
            }
            let drift = |workspace: &Arc<dyn ExactNewtonJointHessianWorkspace>| {
                workspace
                    .directional_derivative(u)?
                    .ok_or_else(|| missing("the Hessian's derivative"))
            };
            let drift = Arc::new(drift(&stationarity)? - drift(&drifting)?);
            kept().push((u.clone(), Arc::clone(&drift)));
            Ok(drift)
        };
        let families = [family.clone(), criterion.clone()];
        let (states, layout) = (Arc::clone(&solved.states), Arc::clone(hyper_layout));
        let (specs, options) = (specs.to_vec(), options.clone());
        let moved = OnceLock::<Vec<Array2<f64>>>::new();
        // `∂C/∂ψ` for every ψ. Neither family answers for one that moves no design.
        let along_psi = move |psi: usize, v: &Array1<f64>| {
            if let Some(moved) = moved.get() {
                return Ok::<_, CustomFamilyError>(moved[psi].dot(v));
            }
            let mut curvatures = vec![Array2::<f64>::zeros((v.len(), v.len())); layout.len()];
            for (family, sign) in families.iter().zip([1.0, -1.0]) {
                let workspace = family
                    .exact_newton_joint_psi_workspace_with_options(
                        &states, &specs, &layout, &options,
                    )?
                    .ok_or_else(|| missing("the ψ workspace"))?;
                for (psi, curvature) in curvatures.iter_mut().enumerate() {
                    if let Some(terms) = workspace.first_order_terms(psi)? {
                        let operator = terms.hessian_psi_operator.as_ref();
                        let hessian = operator.map(|operator| operator.to_dense());
                        curvature.scaled_add(sign, &hessian.unwrap_or(terms.hessian_psi));
                    }
                }
            }
            Ok(moved.get_or_init(|| curvatures)[psi].dot(v))
        };
        let motion = move |i: Option<usize>,
                           j: Option<usize>,
                           v_i: &Array1<f64>,
                           v_j: &Array1<f64>| {
            let mut rate = -along(v_j)?.dot(v_i);
            for (psi, v) in [(j, v_i), (i, v_j)] {
                if let Some(psi) = psi {
                    rate += &along_psi(psi, v)?;
                }
            }
            Ok::<_, CustomFamilyError>(rate)
        };
        let mode = ModeCurvature {
            beta: solved.beta.clone(),
            states: Arc::clone(&solved.states),
            workspace: Some(workspace),
            likelihood: LikelihoodCurvature::unscaled(hessian),
        };
        // Display boundary: the evaluator's callbacks are `String`-erroring (gam#2689).
        let motion: ModeResponseRhsCorrectionFn = Arc::new(move |i, j, v_i, v_j| {
            motion(i, j, v_i, v_j).map_err(|error| error.to_string())
        });
        Ok((Self { curvature, motion }, mode))
    }
}

/// `vectors` as the columns of one matrix with `dim` rows.
fn as_columns<'v>(
    dim: usize,
    vectors: impl ExactSizeIterator<Item = &'v Array1<f64>>,
) -> Array2<f64> {
    let mut columns = Array2::<f64>::zeros((dim, vectors.len()));
    for (mut column, vector) in columns.columns_mut().into_iter().zip(vectors) {
        column.assign(vector);
    }
    columns
}

impl JointDerivProvider {
    /// The corrections `D_βH[u_kl] + D²_βH[v_l, v_k]` of
    /// [`HessianDerivativeProvider::hessian_second_derivative_correction_result`],
    /// each applied to every load `x`, from `1 + K` drifts per load instead of two per triple
    /// (`K` distinct `v_k`).
    ///
    /// `H` is the exact coefficient Hessian of one scalar objective
    /// (`ExactNewtonJointHessianWorkspace`), so `D_βH` and `D²_βH` are its third
    /// and fourth derivative tensors, symmetric in every slot:
    /// `D_βH[u]x = D_βH[x]u` and `D²_βH[v_l, v_k]x = D²_βH[x, v_k]v_l`. One drift
    /// `D_βH[x]` and one `D²_βH[x, v_k]` per distinct `v_k` then give every
    /// triple, each drift in one product with all the vectors it meets, where the
    /// operator form costs a full row pass per triple for each term. `None` when a
    /// drift is unavailable, so the caller forms the operators.
    fn symmetric_second_derivative_corrections_applied(
        &self,
        triples: &[(Array1<f64>, Array1<f64>, Array1<f64>)],
        loads: &Array2<f64>,
    ) -> Result<Option<Vec<Option<Array2<f64>>>>, CustomFamilyError> {
        // The triples that share each distinct first response.
        let mut firsts: Vec<(&Array1<f64>, Vec<usize>)> = Vec::new();
        for (index, (v_k, _, _)) in triples.iter().enumerate() {
            match firsts.iter_mut().find(|(first, _)| *first == v_k) {
                Some((_, sharing)) => sharing.push(index),
                None => firsts.push((v_k, vec![index])),
            }
        }
        let dim = loads.nrows();
        let second_modes = as_columns(dim, triples.iter().map(|(_, _, u_kl)| u_kl));
        let seconds: Vec<Array2<f64>> = firsts
            .iter()
            .map(|(_, sharing)| as_columns(dim, sharing.iter().map(|&index| &triples[index].1)))
            .collect();
        let mut applied = vec![Array2::<f64>::zeros(loads.raw_dim()); triples.len()];
        for (column, load) in loads.columns().into_iter().enumerate() {
            let x = load.to_owned();
            let Some(drift_at_x) = (self.compute_dh)(&x)? else {
                return Ok(None);
            };
            let second_drifts: Vec<Option<DriftDerivResult>> = match self.compute_d2h_many.as_ref() {
                Some(many) => {
                    let pairs: Vec<(Array1<f64>, Array1<f64>)> =
                        firsts.iter().map(|(v_k, _)| (x.clone(), (*v_k).clone())).collect();
                    many(&pairs)?
                }
                None => {
                    use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
                    firsts
                        .par_iter()
                        .map(|(v_k, _)| {
                            gam_problem::with_nested_parallel(|| (self.compute_d2h)(&x, v_k))
                        })
                        .collect::<Result<_, CustomFamilyError>>()?
                }
            };
            if second_drifts.len() != firsts.len() {
                return Err(CustomFamilyError::trial_point(format!(
                    "second-derivative drifts: {} returned for {} directions",
                    second_drifts.len(),
                    firsts.len()
                )));
            }
            let Some(second_drifts) = second_drifts.into_iter().collect::<Option<Vec<_>>>() else {
                return Ok(None);
            };
            let along_modes = drift_at_x.apply_to_columns(&second_modes);
            for (image, share) in applied.iter_mut().zip(along_modes.columns()) {
                image.column_mut(column).assign(&share);
            }
            for ((drift, (_, sharing)), seconds) in second_drifts.iter().zip(&firsts).zip(&seconds) {
                let along_seconds = drift.apply_to_columns(seconds);
                for (&index, share) in sharing.iter().zip(along_seconds.columns()) {
                    let mut image = applied[index].column_mut(column);
                    image += &share;
                }
            }
        }
        Ok(Some(applied.into_iter().map(Some).collect()))
    }
}

impl HessianDerivativeProvider for JointDerivProvider {
    fn mode_response_rhs_correction(&self) -> Option<ModeResponseRhsCorrectionFn> {
        self.stationarity.as_ref().map(|remainder| Arc::clone(&remainder.motion))
    }

    fn hessian_derivative_correction(
        &self,
        v_k: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        Ok(self
            .hessian_derivative_correction_result(v_k)?
            .map(|result| result.into_operator().to_dense()))
    }

    fn hessian_derivative_correction_result(
        &self,
        v_k: &Array1<f64>,
    ) -> Result<Option<DriftDerivResult>, String> {
        let neg_v = -v_k;
        // Display boundary: `HessianDerivativeProvider` (gam-solve) is a
        // `String`-erroring trait, so the typed error is rendered HERE and
        // visibly, rather than by a silent blanket `From` (gam#2689).
        (self.compute_dh)(&neg_v).map_err(|error| error.to_string())
    }

    fn hessian_derivative_corrections_result(
        &self,
        v_ks: &[Array1<f64>],
    ) -> Result<Vec<Option<DriftDerivResult>>, String> {
        let neg_vs: Vec<Array1<f64>> = v_ks.iter().map(|v_k| -v_k).collect();
        if let Some(compute_dh_many) = self.compute_dh_many.as_ref() {
            compute_dh_many(&neg_vs).map_err(|error| error.to_string())
        } else {
            neg_vs
                .iter()
                .map(|neg_v| (self.compute_dh)(neg_v).map_err(|error| error.to_string()))
                .collect()
        }
    }

    fn has_batched_hessian_derivative_corrections(&self) -> bool {
        self.compute_dh_many.is_some()
    }

    fn hessian_second_derivative_correction(
        &self,
        v_k: &Array1<f64>,
        v_l: &Array1<f64>,
        u_kl: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        Ok(self
            .hessian_second_derivative_correction_result(v_k, v_l, u_kl)?
            .map(|result| result.into_operator().to_dense()))
    }

    fn hessian_second_derivative_correction_result(
        &self,
        v_k: &Array1<f64>,
        v_l: &Array1<f64>,
        u_kl: &Array1<f64>,
    ) -> Result<Option<DriftDerivResult>, String> {
        let Some(first) = (self.compute_dh)(u_kl).map_err(|error| error.to_string())? else {
            return Ok(None);
        };
        let second = (self.compute_d2h)(&-v_l, &-v_k).map_err(|error| error.to_string())?;
        Ok(second.map(|second| {
            DriftDerivResult::Operator(Arc::new(CompositeHyperOperator {
                dense: None,
                operators: vec![first.into_operator(), second.into_operator()],
                dim_hint: u_kl.len(),
            }))
        }))
    }

    fn hessian_second_derivative_corrections_result(
        &self,
        triples: &[(Array1<f64>, Array1<f64>, Array1<f64>)],
    ) -> Result<Vec<Option<DriftDerivResult>>, String> {
        if let Some(compute_d2h_many) = self.compute_d2h_many.as_ref() {
            let u_kls: Vec<Array1<f64>> = triples.iter().map(|(_, _, u_kl)| u_kl.clone()).collect();
            let term1s = self.hessian_derivative_corrections_result(
                &u_kls.iter().map(|u| -u).collect::<Vec<_>>(),
            )?;
            let pairs: Vec<(Array1<f64>, Array1<f64>)> =
                triples.iter().map(|(v_k, v_l, _)| (-v_l, -v_k)).collect();
            let term2s = compute_d2h_many(&pairs).map_err(|error| error.to_string())?;
            triples
                .iter()
                .enumerate()
                .map(|(idx, (_, _, u_kl))| match (&term1s[idx], &term2s[idx]) {
                    (Some(t1), Some(t2)) => {
                        let op = CompositeHyperOperator {
                            dense: None,
                            operators: vec![t1.clone().into_operator(), t2.clone().into_operator()],
                            dim_hint: u_kl.len(),
                        };
                        Ok(Some(DriftDerivResult::Operator(Arc::new(op))))
                    }
                    _ => Ok(None),
                })
                .collect()
        } else {
            triples
                .iter()
                .map(|(v_k, v_l, u_kl)| {
                    self.hessian_second_derivative_correction_result(v_k, v_l, u_kl)
                })
                .collect()
        }
    }

    fn has_batched_hessian_second_derivative_corrections(&self) -> bool {
        self.compute_d2h_many.is_some()
    }

    fn hessian_second_derivative_corrections_applied(
        &self,
        triples: &[(Array1<f64>, Array1<f64>, Array1<f64>)],
        loads: &Array2<f64>,
    ) -> Result<Vec<Option<Array2<f64>>>, String> {
        // The derivatives of a curvature that is no objective's Hessian are not symmetric.
        if self.stationarity.is_none()
            && let Some(applied) = self
                .symmetric_second_derivative_corrections_applied(triples, loads)
                .map_err(|error| error.to_string())?
        {
            return Ok(applied);
        }
        formed_second_derivative_corrections_applied(self, triples, loads)
    }

    fn hessian_second_derivative_correction_traces(
        &self,
        factor: &Array2<f64>,
        triples: &[(Array1<f64>, Array1<f64>, Array1<f64>)],
    ) -> Result<Option<Vec<f64>>, String> {
        // Display boundary: `HessianDerivativeProvider` is `String`-erroring (gam#2689).
        match self.second_correction_traces.as_ref() {
            Some(traces) => traces(factor, triples).map_err(|error| error.to_string()),
            None => Ok(None),
        }
    }

    fn has_hessian_second_derivative_correction_traces(&self) -> bool {
        self.second_correction_traces.is_some()
    }

    fn has_corrections(&self) -> bool {
        true
    }
}

/// The drift of the Jeffreys curvature a criterion prices, on that criterion's scale.
#[derive(Clone)]
pub(crate) struct CriterionJeffreysDrifts {
    pub(crate) drifts: Arc<dyn JeffreysDrifts>,
    /// Whether the criterion prices the completion. Otherwise only the mode response reads it.
    pub(crate) completion_priced: bool,
    /// The factor on the criterion's whole curvature.
    pub(crate) scale: f64,
}

impl CriterionJeffreysDrifts {
    fn on_scale(
        &self,
        drifts: Result<Vec<Array2<f64>>, CustomFamilyError>,
    ) -> Result<Vec<Array2<f64>>, String> {
        // Display boundary: `HessianDerivativeProvider` is `String`-erroring (gam#2689).
        let mut drifts = drifts.map_err(|error| error.to_string())?;
        if self.scale != 1.0 {
            for drift in &mut drifts {
                *drift *= self.scale;
            }
        }
        Ok(drifts)
    }

    fn first(&self, deltas: &[Array1<f64>]) -> Result<Vec<Array2<f64>>, String> {
        self.on_scale(self.drifts.first(deltas, self.completion_priced))
    }

    fn second(&self, pairs: &[(Array1<f64>, Array1<f64>)]) -> Result<Vec<Array2<f64>>, String> {
        self.on_scale(self.drifts.second(pairs, self.completion_priced))
    }

    /// `D[u_kl] + D²[v_k, v_l]` of each triple.
    fn second_order(
        &self,
        triples: &[(Array1<f64>, Array1<f64>, Array1<f64>)],
    ) -> Result<Vec<Array2<f64>>, String> {
        let deltas: Vec<_> = triples.iter().map(|(_, _, u_kl)| u_kl.clone()).collect();
        let pairs: Vec<_> = triples
            .iter()
            .map(|(v_k, v_l, _)| (v_k.clone(), v_l.clone()))
            .collect();
        let mut drifts = self.first(&deltas)?;
        for (drift, mixed) in drifts.iter_mut().zip(self.second(&pairs)?) {
            *drift += &mixed;
        }
        Ok(drifts)
    }
}

/// The likelihood's corrections plus the drift of the criterion's Jeffreys curvature: the
/// criterion's log-determinant reads `H + S_λ + H_Φ`, and `H_Φ` moves with the mode as `H` does.
///
/// The trait hands over `v_k = H⁻¹(A_k β̂)`, so the response is `−v_k`, while the second response
/// `u_kl` arrives as the perturbation itself. `D²[−v_k, −v_l] = D²[v_k, v_l]`.
pub(crate) struct JeffreysAwareJointDerivatives<'a> {
    pub(crate) inner: Box<dyn HessianDerivativeProvider + 'a>,
    pub(crate) jeffreys: CriterionJeffreysDrifts,
    pub(crate) p: usize,
}

impl HessianDerivativeProvider for JeffreysAwareJointDerivatives<'_> {
    /// `D(C)` for `C = M_stationarity − M_logdet`, which is the completion where the criterion
    /// does not price it and zero where it does (gam#2894).
    fn mode_response_rhs_correction(&self) -> Option<ModeResponseRhsCorrectionFn> {
        if self.jeffreys.completion_priced {
            return None;
        }
        let CriterionJeffreysDrifts { drifts, scale, .. } = self.jeffreys.clone();
        Some(Arc::new(move |i, j, vi, vj| {
            let action = |along: Direction<'_>, v: &Array1<f64>| {
                drifts
                    .completion_action(along, v)
                    .map_err(|error| error.to_string())
            };
            let mut correction = -action(Direction::Beta(vj), vi)?;
            if let Some(j) = j {
                correction += &action(Direction::Psi(j), vi)?;
            }
            if let Some(i) = i {
                correction += &action(Direction::Psi(i), vj)?;
            }
            Ok(correction * scale)
        }))
    }

    /// The completion's motion needs the family's third information derivative (gam#2765).
    fn mode_response_rhs_correction_supplied(&self) -> bool {
        self.jeffreys.drifts.completion_action_is_supplied()
    }

    fn hessian_derivative_correction(
        &self,
        v_k: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        Ok(self
            .hessian_derivative_correction_result(v_k)?
            .map(|drift| drift.into_operator().to_dense()))
    }

    fn hessian_derivative_correction_result(
        &self,
        v_k: &Array1<f64>,
    ) -> Result<Option<DriftDerivResult>, String> {
        Ok(self
            .hessian_derivative_corrections_result(std::slice::from_ref(v_k))?
            .pop()
            .flatten())
    }

    fn hessian_derivative_corrections_result(
        &self,
        v_ks: &[Array1<f64>],
    ) -> Result<Vec<Option<DriftDerivResult>>, String> {
        let inner = self.inner.hessian_derivative_corrections_result(v_ks)?;
        let responses: Vec<_> = v_ks.iter().map(|v_k| -v_k).collect();
        let drifts = self.jeffreys.first(&responses)?;
        Ok(self.fold(inner, drifts))
    }

    fn has_batched_hessian_derivative_corrections(&self) -> bool {
        self.inner.has_batched_hessian_derivative_corrections()
    }

    fn hessian_second_derivative_correction(
        &self,
        v_k: &Array1<f64>,
        v_l: &Array1<f64>,
        u_kl: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        Ok(self
            .hessian_second_derivative_correction_result(v_k, v_l, u_kl)?
            .map(|drift| drift.into_operator().to_dense()))
    }

    fn hessian_second_derivative_correction_result(
        &self,
        v_k: &Array1<f64>,
        v_l: &Array1<f64>,
        u_kl: &Array1<f64>,
    ) -> Result<Option<DriftDerivResult>, String> {
        Ok(self
            .hessian_second_derivative_corrections_result(&[(
                v_k.clone(),
                v_l.clone(),
                u_kl.clone(),
            )])?
            .pop()
            .flatten())
    }

    fn hessian_second_derivative_corrections_result(
        &self,
        triples: &[(Array1<f64>, Array1<f64>, Array1<f64>)],
    ) -> Result<Vec<Option<DriftDerivResult>>, String> {
        let inner = self
            .inner
            .hessian_second_derivative_corrections_result(triples)?;
        Ok(self.fold(inner, self.jeffreys.second_order(triples)?))
    }

    fn hessian_second_derivative_corrections_applied(
        &self,
        triples: &[(Array1<f64>, Array1<f64>, Array1<f64>)],
        loads: &Array2<f64>,
    ) -> Result<Vec<Option<Array2<f64>>>, String> {
        let inner = self
            .inner
            .hessian_second_derivative_corrections_applied(triples, loads)?;
        Ok(inner
            .into_iter()
            .zip(self.jeffreys.second_order(triples)?)
            .map(|(inner, drift)| {
                let applied = gam_linalg::faer_ndarray::fast_ab(&drift, loads);
                Some(match inner {
                    Some(inner) => inner + &applied,
                    None => applied,
                })
            })
            .collect())
    }

    /// The inner provider's traces from its rows, plus the traces of the formed `H_Φ` drifts.
    fn hessian_second_derivative_correction_traces(
        &self,
        factor: &Array2<f64>,
        triples: &[(Array1<f64>, Array1<f64>, Array1<f64>)],
    ) -> Result<Option<Vec<f64>>, String> {
        let Some(mut traces) =
            self.inner.hessian_second_derivative_correction_traces(factor, triples)?
        else {
            return Ok(None);
        };
        let drifts = self.jeffreys.second_order(triples)?;
        for (trace, drift) in traces.iter_mut().zip(&drifts) {
            *trace += (factor * &gam_linalg::faer_ndarray::fast_ab(drift, factor)).sum();
        }
        Ok(Some(traces))
    }

    fn has_hessian_second_derivative_correction_traces(&self) -> bool {
        self.inner.has_hessian_second_derivative_correction_traces()
    }

    fn has_batched_hessian_second_derivative_corrections(&self) -> bool {
        true
    }

    fn has_corrections(&self) -> bool {
        true
    }
}

impl JeffreysAwareJointDerivatives<'_> {
    fn fold(
        &self,
        inner: Vec<Option<DriftDerivResult>>,
        drifts: Vec<Array2<f64>>,
    ) -> Vec<Option<DriftDerivResult>> {
        inner
            .into_iter()
            .zip(drifts)
            .map(|(inner, drift)| Some(add_dense(inner, drift, self.p)))
            .collect()
    }
}

pub type PsiPairFn =
    Box<dyn Fn(usize, usize) -> Result<HyperCoordPair, CustomFamilyError> + Send + Sync>;

/// The ψ coordinates of a gradient or Hessian evaluation, and for a Hessian their callbacks.
#[derive(Default)]
pub struct ExtCoordBundle {
    pub coords: Vec<HyperCoord>,
    pub ext_ext_fn: Option<PsiPairFn>,
    pub rho_ext_fn: Option<PsiPairFn>,
    pub drift_fn: Option<FixedDriftDerivFn>,
    /// The ψψ block applied to one direction in one row pass (#740). Without it the evaluator
    /// assembles every pair through `ext_ext_fn`.
    pub contracted_psi_fn: Option<ContractedPsiSecondOrderFn>,
}

pub(crate) struct ScaledHyperOperator {
    pub(crate) inner: Arc<dyn HyperOperator>,
    pub(crate) scale: f64,
}

impl HyperOperator for ScaledHyperOperator {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn mul_vec(&self, v: &Array1<f64>) -> Array1<f64> {
        self.inner.mul_vec(v).mapv(|value| self.scale * value)
    }

    fn bilinear(&self, v: &Array1<f64>, u: &Array1<f64>) -> f64 {
        self.scale * self.inner.bilinear(v, u)
    }

    fn to_dense(&self) -> Array2<f64> {
        self.inner.to_dense().mapv(|value| self.scale * value)
    }

    fn is_implicit(&self) -> bool {
        false
    }
}

pub(crate) fn scale_hypercoord_drift(mut drift: HyperCoordDrift, scale: f64) -> HyperCoordDrift {
    if scale == 1.0 {
        return drift;
    }
    if let Some(ref mut dense) = drift.dense {
        *dense *= scale;
    }
    if let Some(ref mut block_local) = drift.block_local {
        block_local.local *= scale;
    }
    if let Some(operator) = drift.operator.take() {
        drift.operator = Some(Arc::new(ScaledHyperOperator {
            inner: operator,
            scale,
        }));
    }
    drift
}

pub(crate) fn scale_hypercoord(mut coord: HyperCoord, scale: f64) -> HyperCoord {
    if scale == 1.0 {
        return coord;
    }
    coord.g *= scale;
    coord.drift = scale_hypercoord_drift(coord.drift, scale);
    coord
}

pub(crate) fn scale_hypercoord_pair(mut pair: HyperCoordPair, scale: f64) -> HyperCoordPair {
    if scale == 1.0 {
        return pair;
    }
    pair.g *= scale;
    pair.b_mat *= scale;
    if let Some(operator) = pair.b_operator.take() {
        pair.b_operator = Some(Arc::new(ScaledHyperOperator {
            inner: operator,
            scale,
        }));
    }
    pair
}

pub(crate) fn scale_drift_deriv_result(result: DriftDerivResult, scale: f64) -> DriftDerivResult {
    if scale == 1.0 {
        return result;
    }
    match result {
        DriftDerivResult::Dense(mut dense) => {
            dense *= scale;
            DriftDerivResult::Dense(dense)
        }
        DriftDerivResult::Operator(operator) => {
            DriftDerivResult::Operator(Arc::new(ScaledHyperOperator {
                inner: operator,
                scale,
            }))
        }
    }
}

impl ExtCoordBundle {
    /// The bundle of a criterion whose curvature is `scale` times the natural one. The objective
    /// and the penalty's log-determinant are not curvature and keep their scale.
    pub(crate) fn scaled(self, scale: f64) -> Self {
        if scale == 1.0 {
            return self;
        }
        let scale_pairs = |callback: PsiPairFn| -> PsiPairFn {
            Box::new(move |i, j| callback(i, j).map(|pair| scale_hypercoord_pair(pair, scale)))
        };
        Self {
            coords: self
                .coords
                .into_iter()
                .map(|coord| scale_hypercoord(coord, scale))
                .collect(),
            ext_ext_fn: self.ext_ext_fn.map(scale_pairs),
            rho_ext_fn: self.rho_ext_fn.map(scale_pairs),
            drift_fn: self.drift_fn.map(|callback| {
                Box::new(move |psi: usize, direction: &Array1<f64>| {
                    Ok(callback(psi, direction)?.map(|drift| scale_drift_deriv_result(drift, scale)))
                }) as FixedDriftDerivFn
            }),
            contracted_psi_fn: self.contracted_psi_fn.map(|callback| {
                Arc::new(move |alpha: &[f64]| {
                    Ok(callback(alpha)?.map(|block| ContractedPsiSecondOrder {
                        objective: block.objective,
                        score: block.score * scale,
                        hessian: block
                            .hessian
                            .into_iter()
                            .map(|drift| scale_drift_deriv_result(drift, scale))
                            .collect(),
                        ld_s: block.ld_s,
                    }))
                }) as ContractedPsiSecondOrderFn
            }),
        }
    }
}

#[cfg(test)]
mod jeffreys_drift_composition_tests {
    //! #2612: the Jeffreys wrapper must fold `H_Φ`'s drift into BOTH orders of
    //! the trace correction, and along the direction each order is actually
    //! evaluated at.
    //!
    //! The sign convention is the trap. `HessianDerivativeProvider` hands the
    //! first-order hook the raw mode response `v_k`, and the perturbation
    //! direction is `δβ = −v_k`; but the second-order hook's third argument
    //! `u_kl` is ALREADY the perturbation (the inner provider passes it to
    //! `compute_dh` unnegated, while it negates `v_k`/`v_l`). Routing `u_kl`
    //! through the first-order helper would silently price `−u_kl` — a term of
    //! the right magnitude and the wrong sign, which is worse than the omission
    //! it replaced.

    use super::*;
    use gam_solve::estimate::reml::reml_outer_engine::{
        CompletionShare, inner_mode_third_derivative,
    };
    use ndarray::array;

    /// An inner provider that contributes nothing, so the composed result IS the
    /// Jeffreys drift and the test reads it directly rather than by subtraction.
    struct SilentInner;

    impl HessianDerivativeProvider for SilentInner {
        fn hessian_derivative_correction(
            &self,
            mode_response: &Array1<f64>,
        ) -> Result<Option<Array2<f64>>, String> {
            assert!(mode_response.iter().all(|v| v.is_finite()));
            Ok(None)
        }

        fn hessian_second_derivative_correction(
            &self,
            v_k: &Array1<f64>,
            v_l: &Array1<f64>,
            u_kl: &Array1<f64>,
        ) -> Result<Option<Array2<f64>>, String> {
            assert!(v_k.len() == v_l.len() && v_l.len() == u_kl.len());
            Ok(None)
        }

        fn has_corrections(&self) -> bool {
            true
        }
    }

    /// `D H_Φ[δ] = diag(δ)` and `D² H_Φ[u, v] = diag(u ⊙ v)`, so the direction a drift was taken
    /// along reads straight off the matrix. The completion adds `2 diag(δ)` and `diag(u ⊙ v)`,
    /// and its motion along `u` acts on `v` as `u ⊙ v`.
    struct DiagonalDrifts {
        completion_action_supplied: bool,
    }

    impl JeffreysDrifts for DiagonalDrifts {
        fn first(
            &self,
            deltas: &[Array1<f64>],
            completion: bool,
        ) -> Result<Vec<Array2<f64>>, CustomFamilyError> {
            let weight = if completion { 3.0 } else { 1.0 };
            Ok(deltas
                .iter()
                .map(|delta| Array2::from_diag(&(delta * weight)))
                .collect())
        }

        fn second(
            &self,
            pairs: &[(Array1<f64>, Array1<f64>)],
            completion: bool,
        ) -> Result<Vec<Array2<f64>>, CustomFamilyError> {
            let weight = if completion { 2.0 } else { 1.0 };
            Ok(pairs
                .iter()
                .map(|(u, v)| Array2::from_diag(&(u * v * weight)))
                .collect())
        }

        fn completion_action(
            &self,
            along: Direction<'_>,
            v: &Array1<f64>,
        ) -> Result<Array1<f64>, CustomFamilyError> {
            assert!(
                self.completion_action_supplied,
                "a completion declared without derivatives is never asked for its motion"
            );
            match along {
                Direction::Beta(u) => Ok(u * v),
                Direction::Psi(psi) => panic!("the fixture has no psi axis {psi}"),
            }
        }

        fn completion_action_is_supplied(&self) -> bool {
            self.completion_action_supplied
        }
    }

    fn wrapper(
        completion_priced: bool,
        completion_action_supplied: bool,
        scale: f64,
    ) -> JeffreysAwareJointDerivatives<'static> {
        JeffreysAwareJointDerivatives {
            inner: Box::new(SilentInner),
            jeffreys: CriterionJeffreysDrifts {
                drifts: Arc::new(DiagonalDrifts {
                    completion_action_supplied,
                }),
                completion_priced,
                scale,
            },
            p: 2,
        }
    }

    #[test]
    fn first_order_correction_prices_the_negated_mode_response_2612() {
        let correction = wrapper(false, true, 1.0)
            .hessian_derivative_correction(&array![0.25, -1.5])
            .expect("the composed correction evaluates")
            .expect("the drift contributes");
        assert_eq!(correction, Array2::from_diag(&array![-0.25, 1.5]));
    }

    /// `diag(u_kl + v_k ⊙ v_l)`: the second response unnegated (#2612) and the bilinear motion of
    /// the curvature (#979), formed and applied.
    #[test]
    fn second_order_correction_prices_the_second_response_and_the_bilinear_motion_2612_979() {
        let (v_k, v_l, u_kl) = (array![0.25, -1.5], array![-0.75, 0.5], array![2.0, -3.0]);
        let expected = Array2::from_diag(&(&u_kl + &(&v_k * &v_l)));
        let provider = wrapper(false, true, 1.0);
        let correction = provider
            .hessian_second_derivative_correction(&v_k, &v_l, &u_kl)
            .expect("the composed correction evaluates")
            .expect("the drift contributes");
        assert_eq!(correction, expected);
        let loads = array![[0.5, 1.0], [-2.0, 0.25]];
        let applied = provider
            .hessian_second_derivative_corrections_applied(&[(v_k, v_l, u_kl)], &loads)
            .expect("the applied correction evaluates");
        assert_eq!(applied, vec![Some(expected.dot(&loads))]);
    }

    /// gam#2894: a criterion priced on the complete Jeffreys curvature adds the completion's drift
    /// along the same negated mode response and the same unnegated second response. Its two
    /// operators are one, so no right-hand-side correction exists (gam#2765) and the third
    /// derivative along `v` is the drift's `3 Σ vᵢ³`.
    #[test]
    fn priced_completion_drifts_ride_with_the_jeffreys_drifts_2894() {
        let provider = wrapper(true, true, 1.0);
        let v_k = array![0.25, -1.5];
        let first = provider
            .hessian_derivative_correction(&v_k)
            .expect("the composed correction evaluates")
            .expect("the drifts contribute");
        assert_eq!(first, Array2::from_diag(&array![-0.75, 4.5]));
        let second = provider
            .hessian_second_derivative_correction(&v_k, &array![-0.75, 0.5], &array![2.0, -3.0])
            .expect("the composed correction evaluates")
            .expect("the drifts contribute");
        assert_eq!(second, Array2::from_diag(&array![5.625, -10.5]));

        assert!(provider.mode_response_rhs_correction().is_none());
        let direction = array![0.6, 0.8];
        let (third, completion) = inner_mode_third_derivative(&provider, &direction)
            .expect("t3 along the direction");
        assert_eq!(completion, CompletionShare::Priced);
        let expected = 3.0 * (0.6_f64.powi(3) + 0.8_f64.powi(3));
        assert!((third - expected).abs() <= 1e-12 * expected, "t3={third} expected={expected}");
    }

    /// A family that puts a factor on its curvature prices `scale · (H + S_λ + H_Φ)`, so the
    /// drifts and the right-hand-side correction carry the factor the operator carries.
    #[test]
    fn jeffreys_drifts_carry_the_scale_of_the_curvature_they_move() {
        let (v_k, v_l, u_kl) = (array![0.25, -1.5], array![-0.75, 0.5], array![2.0, -3.0]);
        let (natural, scaled) = (wrapper(false, true, 1.0), wrapper(false, true, 0.25));
        for (natural, scaled) in [
            (
                natural.hessian_derivative_correction(&v_k),
                scaled.hessian_derivative_correction(&v_k),
            ),
            (
                natural.hessian_second_derivative_correction(&v_k, &v_l, &u_kl),
                scaled.hessian_second_derivative_correction(&v_k, &v_l, &u_kl),
            ),
        ] {
            assert_eq!(
                scaled.unwrap().unwrap(),
                natural.unwrap().unwrap() * 0.25
            );
        }
        let correction = |provider: &JeffreysAwareJointDerivatives<'_>| {
            provider.mode_response_rhs_correction().expect("an unpriced completion moves")(
                None, None, &v_k, &v_l,
            )
            .expect("the correction evaluates")
        };
        assert_eq!(correction(&scaled), correction(&natural) * 0.25);
    }

    /// The objective and the penalty's log-determinant are not curvature, so neither the pairs
    /// nor the contracted hook put the family's curvature factor on them.
    #[test]
    fn a_scaled_bundle_leaves_the_objective_and_the_penalty_logdet_alone() {
        let bundle = ExtCoordBundle {
            coords: Vec::new(),
            ext_ext_fn: Some(Box::new(|_, _| {
                Ok(HyperCoordPair {
                    a: 2.0,
                    g: array![4.0],
                    b_mat: array![[8.0]],
                    b_operator: None,
                    ld_s: 16.0,
                })
            })),
            rho_ext_fn: None,
            drift_fn: None,
            contracted_psi_fn: Some(Arc::new(|_: &[f64]| {
                Ok(Some(ContractedPsiSecondOrder {
                    objective: array![2.0],
                    score: array![[4.0]],
                    hessian: vec![DriftDerivResult::Dense(array![[8.0]])],
                    ld_s: array![16.0],
                }))
            })),
        }
        .scaled(0.5);
        let pair = bundle.ext_ext_fn.expect("pairs")(0, 0).expect("pair");
        assert_eq!((pair.a, pair.g[0], pair.b_mat[[0, 0]], pair.ld_s), (2.0, 2.0, 4.0, 16.0));
        let block = bundle.contracted_psi_fn.expect("hook")(&[1.0])
            .expect("contracted block")
            .expect("served direction");
        assert_eq!((block.objective[0], block.score[[0, 0]], block.ld_s[0]), (2.0, 2.0, 16.0));
        assert_eq!(block.hessian[0].apply(&array![1.0]), array![4.0]);
    }

    /// gam#2765: a completion that is present but whose derivatives the family does not supply is
    /// recorded as not supplied, and its motion is never requested. With the derivatives supplied,
    /// the same completion's motion `D_β C[−v]·v` enters `t₃`.
    #[test]
    fn a_present_completion_is_priced_only_where_its_derivatives_are_supplied_2765() {
        let direction = array![0.6, 0.8];
        let likelihood_share = 0.6_f64.powi(3) + 0.8_f64.powi(3);
        for (supplied, share, expected) in [
            (false, CompletionShare::NotSupplied, likelihood_share),
            (true, CompletionShare::Priced, 2.0 * likelihood_share),
        ] {
            let provider = wrapper(false, supplied, 1.0);
            assert!(
                provider.mode_response_rhs_correction().is_some(),
                "the completion moves, so the correction exists"
            );
            assert_eq!(provider.mode_response_rhs_correction_supplied(), supplied);
            let (third, completion) = inner_mode_third_derivative(&provider, &direction)
                .expect("t3 along the direction");
            assert_eq!(completion, share);
            assert!(
                (third - expected).abs() <= 1e-12 * expected,
                "t3={third} expected={expected}"
            );
        }
    }
}

#[cfg(test)]
mod applied_second_corrections_tests {
    //! #4564: the cone term's outer Hessian reads each pair's second-order
    //! correction only against a few loads `x`, and the joint providers form those
    //! products from `D_βH[x]` and one `D²_βH[x, v_k]` per direction by the
    //! symmetry of an exact Hessian's derivatives. Here `H` is the Hessian of
    //! `f(β) = Σ_i w_i·g(a_iᵀβ)` with `g''' = sinh`, `g'''' = cosh`, so
    //! `D_βH[u] = Σ w_i sinh(t_i)(a_iᵀu)a_ia_iᵀ` and
    //! `D²_βH[u, v] = Σ w_i cosh(t_i)(a_iᵀu)(a_iᵀv)a_ia_iᵀ` exactly.

    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const P: usize = 5;
    const ROWS: usize = 9;

    fn design() -> (Array2<f64>, Array1<f64>, Array1<f64>) {
        let a = Array2::from_shape_fn((ROWS, P), |(i, j)| {
            ((1 + i * 7 + j * 3) as f64 * 0.37).sin() + 0.2 * (j as f64 - 2.0)
        });
        let w = Array1::from_shape_fn(ROWS, |i| 0.5 + 0.1 * i as f64);
        let beta = Array1::from_shape_fn(P, |j| 0.3 * (j as f64 - 2.0));
        (a, w, beta)
    }

    fn vector(seed: usize) -> Array1<f64> {
        Array1::from_shape_fn(P, |j| ((seed * 11 + j * 5 + 1) as f64 * 0.73).cos())
    }

    fn weighted_outer(a: &Array2<f64>, weight: impl Fn(usize) -> f64) -> Array2<f64> {
        let mut out = Array2::zeros((P, P));
        for i in 0..ROWS {
            let row = a.row(i);
            let scale = weight(i);
            for r in 0..P {
                for c in 0..P {
                    out[[r, c]] += scale * row[r] * row[c];
                }
            }
        }
        out
    }

    fn provider(
        first_calls: Arc<AtomicUsize>,
        second_calls: Arc<AtomicUsize>,
    ) -> JointDerivProvider {
        let (a, w, beta) = design();
        let t = a.dot(&beta);
        let (a1, w1, t1) = (a.clone(), w.clone(), t.clone());
        let (a2, w2, t2) = (a, w, t);
        JointDerivProvider {
            compute_dh: Arc::new(move |u: &Array1<f64>| {
                first_calls.fetch_add(1, Ordering::Relaxed);
                let au = a1.dot(u);
                Ok(Some(DriftDerivResult::Dense(weighted_outer(&a1, |i| {
                    w1[i] * t1[i].sinh() * au[i]
                }))))
            }),
            compute_dh_many: None,
            compute_d2h: Arc::new(move |u: &Array1<f64>, v: &Array1<f64>| {
                second_calls.fetch_add(1, Ordering::Relaxed);
                let (au, av) = (a2.dot(u), a2.dot(v));
                Ok(Some(DriftDerivResult::Dense(weighted_outer(&a2, |i| {
                    w2[i] * t2[i].cosh() * au[i] * av[i]
                }))))
            }),
            compute_d2h_many: None,
            second_correction_traces: None,
            stationarity: None,
        }
    }

    #[test]
    fn applied_corrections_match_the_formed_operators_from_k_plus_one_drifts_4564() {
        let directions = 4;
        let responses: Vec<Array1<f64>> = (0..directions).map(vector).collect();
        let mut triples = Vec::new();
        for i in 0..directions {
            for j in i..directions {
                triples.push((
                    responses[i].clone(),
                    responses[j].clone(),
                    vector(100 + 10 * i + j),
                ));
            }
        }
        let loads = as_columns(P, [vector(999), vector(998)].iter());

        let (formed_first, formed_second) =
            (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let formed = formed_second_derivative_corrections_applied(
            &provider(Arc::clone(&formed_first), Arc::clone(&formed_second)),
            &triples,
            &loads,
        )
        .expect("formed corrections");
        // The formed route prices two drifts per triple, however many loads there are.
        assert_eq!(formed_first.load(Ordering::Relaxed), triples.len());
        assert_eq!(formed_second.load(Ordering::Relaxed), triples.len());

        let (first, second) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let applied = provider(Arc::clone(&first), Arc::clone(&second))
            .hessian_second_derivative_corrections_applied(&triples, &loads)
            .expect("applied corrections");
        assert_eq!(first.load(Ordering::Relaxed), loads.ncols(), "one D_βH[x] per load");
        assert_eq!(
            second.load(Ordering::Relaxed),
            loads.ncols() * directions,
            "one D²_βH[x, v_k] per load and direction"
        );

        // Both routes sum the same products of exact inputs in different orders: each entry is
        // a dot product over P of row sums over ROWS of products of `a_iᵀ·` (2P operations each),
        // `w_i`, `g(t_i)` and two row entries, so each side carries at most
        // k = ROWS + 3P + 8 rounded operations per term and the two differ by at most
        // 2γ_k times the entry's absolute-value majorant (Higham, Lemma 3.1).
        let (a, w, beta) = design();
        let t = a.dot(&beta);
        let abs_a = a.mapv(f64::abs);
        let growth = 2.0 * gam_linalg::roundoff::accumulation_growth(ROWS + 3 * P + 8);
        assert_eq!(applied.len(), formed.len());
        let compared = applied.iter().zip(&formed).zip(&triples).enumerate().flat_map(
            |(index, ((fast, slow), triple))| {
                let (fast, slow) = (fast.as_ref().expect("fast"), slow.as_ref().expect("formed"));
                let columns = fast.columns().into_iter().zip(slow.columns()).zip(loads.columns());
                columns.map(move |((fast, slow), x)| (index, fast, slow, x, triple))
            },
        );
        for (index, fast, slow, x, (v_k, v_l, u_kl)) in compared {
            let reach = |v: &Array1<f64>| abs_a.dot(&v.mapv(f64::abs));
            let (ru, rk, rl, rx) = (reach(u_kl), reach(v_k), reach(v_l), reach(&x.to_owned()));
            let weights = Array1::from_shape_fn(ROWS, |i| {
                w[i].abs() * rx[i] * (t[i].sinh().abs() * ru[i] + t[i].cosh() * rk[i] * rl[i])
            });
            let majorant = abs_a.t().dot(&weights);
            for (entry, ((f, s), m)) in fast.iter().zip(slow.iter()).zip(majorant.iter()).enumerate() {
                let band = growth * m;
                assert!(
                    (f - s).abs() <= band,
                    "triple {index} entry {entry}: {f:e} vs {s:e} (band {band:e})"
                );
            }
            // Premise: the correction is not vanishing, so the comparison is not vacuous.
            assert!(slow.iter().any(|value| value.abs() > 1e3 * growth * majorant.sum()));
        }
    }
}
