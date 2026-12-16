use super::*;
use super::reml_outer_engine::DesignDriftOperator;
use gam_linalg::matrix::{DesignMatrix, SignedWeightsArc};
use ndarray::Zip;

#[inline]
pub(crate) fn directional_curvature_weights(
    c_array: &Array1<f64>,
    eta_direction: &Array1<f64>,
) -> Array1<f64> {
    let crate::pirls::DirectionalWorkingCurvature::Diagonal(weights) =
        crate::pirls::directionalworking_curvature_from_c_array(c_array, eta_direction);
    weights
}

// ─── Binomial auxiliary terms for link-parameter ext_coord construction ───
//
// Mirrors the `BinomialAuxTerms` in estimate.rs but is local to the REML
// module so that hyper.rs can compute per-observation likelihood derivatives
// without depending on the estimate module's private helpers.

/// `(i, j) ↦` the fixed-β second partials of one coordinate pair.
pub(crate) type HyperPairFn =
    Box<dyn Fn(usize, usize) -> super::reml_outer_engine::HyperCoordPairResult + Send + Sync>;

/// The fixed-β objects of every ψ coordinate at one evaluation.
pub(crate) struct TauObjects {
    pub(crate) coords: Vec<super::reml_outer_engine::HyperCoord>,
    /// Present on a second-order request.
    second_order: Option<TauSecondOrder>,
    /// What a Jeffreys term differentiates along the design; absent without one.
    jeffreys: Option<Arc<TauGeometry>>,
}

struct TauSecondOrder {
    ext_pair: HyperPairFn,
    rho_ext_pair: HyperPairFn,
    /// `D_β B_τ[·]`, absent where the working weights do not move with `β`.
    fixed_drift: Option<super::reml_outer_engine::FixedDriftDerivFn>,
}

impl TauObjects {
    /// Make these the design-moving coordinates of `assembly`.
    pub(crate) fn install(
        self,
        assembly: &mut super::assembly::InnerAssembly<'_>,
    ) -> Result<(), EstimationError> {
        assembly.ext_coords = self.coords;
        if let Some(second_order) = self.second_order {
            assembly.ext_coord_pair_fn = Some(second_order.ext_pair);
            assembly.rho_ext_pair_fn = Some(second_order.rho_ext_pair);
            assembly.fixed_drift_deriv = second_order.fixed_drift;
        }
        if let Some(geometry) = self.jeffreys
            && let Some(laplace) = assembly.firth.as_ref().and_then(|term| term.laplace.as_ref())
        {
            laplace.move_design(geometry)?;
        }
        Ok(())
    }
}

/// One ψ direction's inputs at the converged mode.
pub(super) struct TauDirection {
    x_tau: Arc<HyperDesignDerivative>,
    pub(super) s_tau: Arc<Array2<f64>>,
    /// `X_τ β̂`.
    pub(super) eta_tau: Array1<f64>,
    /// `c ⊙ X_τ β̂`, absent where the working weights do not move with `η`.
    c_eta_tau: Option<SignedWeightsArc>,
    /// The rows of `X_τ`, held exactly when the criterion carries the Jeffreys
    /// term, whose partials read them.
    pub(super) rows: Option<Arc<Array2<f64>>>,
    /// The Jeffreys term's motion along `τ` at a fixed `β`.
    pub(super) jeffreys: Option<super::firth::JeffreysMotion>,
}

/// `(a, g)` of one design-moving coordinate from the exact ψ-derivatives
/// `(∂(XᵀWX)/∂ψ, ∂(XᵀWz)/∂ψ)`, with `s_tau_beta = S_τβ̂`.
fn gram_first_partials(
    (gram, rhs): &(Array2<f64>, Array1<f64>),
    beta: &Array1<f64>,
    s_tau_beta: &Array1<f64>,
) -> (f64, Array1<f64>) {
    let gram_beta = gram.dot(beta);
    let a = 0.5 * beta.dot(&(&gram_beta + s_tau_beta)) - rhs.dot(beta);
    (a, gram_beta + s_tau_beta - rhs)
}

/// `X_{τ_iτ_j}` and `S_{τ_iτ_j}`, each absent where it is zero.
pub(super) struct TauSecondPartials {
    pub(super) x: Option<Arc<HyperDesignDerivative>>,
    pub(super) s: Option<Arc<Array2<f64>>>,
}

/// What every ψ object of one evaluation reads, in the original basis.
pub(super) struct TauGeometry {
    x: Arc<DesignMatrix>,
    pub(super) beta: Array1<f64>,
    /// `u = ∂ℓ/∂η`.
    score: Array1<f64>,
    /// Observed-information working weights, signed for non-canonical links.
    weights: SignedWeightsArc,
    /// `∂W/∂η` and `∂²W/∂η²`.
    c: Array1<f64>,
    d: Array1<f64>,
    firth: Option<Arc<super::FirthDenseOperator>>,
    pld: Arc<super::penalty_logdet::PenaltyPseudologdet>,
    pub(super) directions: Vec<TauDirection>,
    /// The upper triangle by columns; empty on a first-order request.
    second: Vec<TauSecondPartials>,
    /// `∂S_k/∂τ_j`, by direction and then by penalty; empty on a first-order request.
    pub(super) penalty_partials: Vec<Vec<Option<Array2<f64>>>>,
}

impl TauGeometry {
    /// `X_τ v`.
    pub(super) fn forward(&self, index: usize, v: &Array1<f64>) -> Result<Array1<f64>, String> {
        self.directions[index]
            .x_tau
            .forward_mul_original(v)
            .map_err(|error| format!("ψ coordinate {index}: {error}"))
    }

    pub(super) fn second(&self, i: usize, j: usize) -> &TauSecondPartials {
        let (row, col) = (i.min(j), i.max(j));
        &self.second[col * (col + 1) / 2 + row]
    }

    /// The fixed-β second partials of `F = −ℓ + ½βᵀSβ − Φ` in `(τ_i, τ_j)`:
    ///
    /// | Field  | Formula |
    /// | `a`    | `η_iᵀWη_j − uᵀη_ij + ½βᵀS_ijβ − Φ_ij` |
    /// | `g`    | `X_iᵀWη_j + X_jᵀWη_i + Xᵀ(c⊙η_i⊙η_j + Wη_ij) − X_ijᵀu + S_ijβ − (g_Φ)_ij` |
    /// | `B`    | `X_iᵀWX_j + X_ijᵀWX + X_iᵀdiag(c⊙η_j)X + X_jᵀdiag(c⊙η_i)X` and its transpose, `+ Xᵀdiag(d⊙η_i⊙η_j + c⊙η_ij)X + S_ij` |
    /// | `ld_s` | `∂²log\|S\|₊/∂τ_i∂τ_j` |
    ///
    /// with `η_i = X_{τ_i}β̂` and `η_ij = X_{τ_iτ_j}β̂`.
    fn tau_tau_pair(
        &self,
        i: usize,
        j: usize,
    ) -> super::reml_outer_engine::HyperCoordPairResult {
        let shape = |error: EstimationError| error.to_string();
        let (di, dj) = (&self.directions[i], &self.directions[j]);
        let second = self.second(i, j);
        let w = &*self.weights;
        let w_eta_j = w * &dj.eta_tau;
        let mut a = di.eta_tau.dot(&w_eta_j);
        let mut g = di.x_tau.transpose_mul_original(&w_eta_j).map_err(shape)?
            + dj.x_tau.transpose_mul_original(&(w * &di.eta_tau)).map_err(shape)?;
        let mut under_x = Array1::<f64>::zeros(self.score.len());
        let mut curvature = di.c_eta_tau.as_ref().map(|c_eta_i| {
            under_x += &(&**c_eta_i * &dj.eta_tau);
            &(&self.d * &di.eta_tau) * &dj.eta_tau
        });
        if let Some(x_ij) = second.x.as_ref() {
            let eta_ij = x_ij.forward_mul_original(&self.beta).map_err(shape)?;
            a -= self.score.dot(&eta_ij);
            g -= &x_ij.transpose_mul_original(&self.score).map_err(shape)?;
            under_x += &(w * &eta_ij);
            if let Some(curvature) = curvature.as_mut() {
                *curvature += &(&self.c * &eta_ij);
            }
        }
        g += &self.x.transpose_vector_multiply(&under_x);
        if let Some(s_ij) = second.s.as_ref() {
            let s_beta = s_ij.dot(&self.beta);
            a += 0.5 * self.beta.dot(&s_beta);
            g += &s_beta;
        }
        if let (Some(op), Some(along_i), Some(along_j)) =
            (self.firth.as_ref(), di.jeffreys.as_ref(), dj.jeffreys.as_ref())
        {
            let x_ij = second.x.as_ref().map(|x| x.materialize());
            let eta_ij = x_ij.as_ref().map(|x| x.dot(&self.beta));
            let (phi, g_phi) = op.curvature(along_i, along_j, x_ij.as_ref(), eta_ij.as_ref());
            a -= phi;
            g -= &g_phi;
        }
        let mut moved = vec![(Arc::clone(&di.x_tau), dj.c_eta_tau.clone())];
        if i == j {
            // Both terms are one, so its rows are formed once.
            moved[0].1 = di
                .c_eta_tau
                .as_ref()
                .map(|c_eta| SignedWeightsArc::from_array(&**c_eta * 2.0));
        } else {
            moved.push((Arc::clone(&dj.x_tau), di.c_eta_tau.clone()));
        }
        let cross = Some((0, moved.len() - 1, self.weights.clone()));
        if let Some(x_ij) = second.x.as_ref() {
            moved.push((Arc::clone(x_ij), Some(self.weights.clone())));
        }
        Ok(super::reml_outer_engine::HyperCoordPair {
            a,
            g,
            b_mat: Array2::zeros((0, 0)),
            b_operator: Some(Arc::new(DesignDriftOperator {
                x: Arc::clone(&self.x),
                moved,
                cross,
                curvature: curvature.map(SignedWeightsArc::from_array),
                dense: second.s.clone(),
            })),
            ld_s: self
                .pld
                .tau_hessian_component(&di.s_tau, &dj.s_tau, second.s.as_deref()),
        })
    }

    /// `D_β B_τ[δ] = X_τᵀdiag(c⊙Xδ)X + Xᵀdiag(c⊙Xδ)X_τ
    ///              + Xᵀdiag(c⊙X_τδ + d⊙Xδ⊙X_τβ̂)X`.
    fn fixed_drift_derivative(
        &self,
        index: usize,
        delta: &Array1<f64>,
    ) -> Result<Option<super::reml_outer_engine::DriftDerivResult>, String> {
        use super::reml_outer_engine::DriftDerivResult;
        let direction = &self.directions[index];
        let x_delta = self.x.matrixvectormultiply(delta);
        let mut under_x = self.forward(index, delta)?;
        Zip::from(&mut under_x)
            .and(&self.c)
            .and(&self.d)
            .and(&x_delta)
            .and(&direction.eta_tau)
            .par_for_each(|value, &c, &d, &xd, &eta| *value = c * *value + d * xd * eta);
        let c_x_delta = &self.c * &x_delta;
        Ok(c_x_delta
            .iter()
            .chain(under_x.iter())
            .any(|value| *value != 0.0)
            .then(|| {
                DriftDerivResult::Operator(Arc::new(DesignDriftOperator {
                    x: Arc::clone(&self.x),
                    moved: vec![(
                        Arc::clone(&direction.x_tau),
                        Some(SignedWeightsArc::from_array(c_x_delta)),
                    )],
                    cross: None,
                    curvature: Some(SignedWeightsArc::from_array(under_x)),
                    dense: None,
                }))
            }))
    }
}

impl<'a> RemlState<'a> {
    pub(crate) fn get_pairwisesecond_penalty_components(
        hyper_dirs: &[DirectionalHyperParam],
        i: usize,
        j: usize,
    ) -> Result<Vec<PenaltyDerivativeComponent>, EstimationError> {
        if let Some(components) = hyper_dirs
            .get(i)
            .map(|dir| dir.penaltysecond_components_for(j))
            .transpose()?
            .flatten()
        {
            return Ok(components);
        }
        Ok(hyper_dirs
            .get(j)
            .map(|dir| dir.penaltysecond_components_for(i))
            .transpose()?
            .flatten()
            .unwrap_or_default())
    }

    pub(crate) fn validate_penalty_component_shapes(
        components: &[PenaltyDerivativeComponent],
        p: usize,
        label: &str,
    ) -> Result<(), EstimationError> {
        for component in components {
            if component.matrix.nrows() != p || component.matrix.ncols() != p {
                crate::bail_invalid_estim!(
                    "{} shape mismatch for penalty {}: expected {}x{}, got {}x{}",
                    label,
                    component.penalty_index,
                    p,
                    p,
                    component.matrix.nrows(),
                    component.matrix.ncols()
                );
            }
        }
        Ok(())
    }

    pub(crate) fn canonical_penalty_matrices(
        penalties: &[gam_terms::construction::CanonicalPenalty],
    ) -> Vec<Array2<f64>> {
        penalties
            .iter()
            .map(|cp| {
                let r = cp.full_width_root();
                r.t().dot(&r)
            })
            .collect()
    }

    pub(in crate::estimate) fn compute_joint_hyper_eval_with_order(
        &self,
        theta: &Array1<f64>,
        rho_dim: usize,
        hyper_dirs: &[DirectionalHyperParam],
        order: crate::rho_optimizer::OuterEvalOrder,
    ) -> Result<(f64, Array1<f64>, gam_problem::HessianValue), EstimationError> {
        let t_outer_start = std::time::Instant::now();
        let rho = theta.slice(s![..rho_dim]).to_owned();

        if !hyper_dirs.is_empty() {
            let requested_hessian = matches!(
                order,
                crate::rho_optimizer::OuterEvalOrder::ValueGradientHessian
            );
            let eval_mode = match order {
                crate::rho_optimizer::OuterEvalOrder::Value => {
                    super::reml_outer_engine::EvalMode::ValueOnly
                }
                crate::rho_optimizer::OuterEvalOrder::ValueAndGradient => {
                    super::reml_outer_engine::EvalMode::ValueAndGradient
                }
                crate::rho_optimizer::OuterEvalOrder::ValueGradientHessian => {
                    super::reml_outer_engine::EvalMode::ValueGradientHessian
                }
            };
            let mut result =
                self.evaluate_unified_with_psi_ext(&rho, Some(theta), eval_mode, hyper_dirs)?;
            let cost = result.cost;
            let grad = result
                .gradient_for_mode(eval_mode, theta.len())
                .map_err(|reason| EstimationError::TrialPointRefused { reason })?;
            log::debug!(
                "[outer-timing] compute_joint_hyper_eval (unified, rho_dim={}, psi_dim={}): {:.3}s  cost={:.6e}",
                rho_dim,
                hyper_dirs.len(),
                t_outer_start.elapsed().as_secs_f64(),
                cost,
            );
            Ok((
                cost,
                grad,
                if requested_hessian {
                    result.hessian
                } else {
                    gam_problem::HessianValue::Unavailable
                },
            ))
        } else {
            let eval = self.compute_outer_eval_with_order(&rho, order)?;
            log::trace!(
                "[outer-timing] compute_joint_hyper_eval (rho-only, dim={}): {:.3}s  cost={:.6e}",
                rho_dim,
                t_outer_start.elapsed().as_secs_f64(),
                eval.cost,
            );
            Ok((eval.cost, eval.gradient, eval.hessian))
        }
    }

    /// The fixed-β objects of every ψ (directional) coordinate, in the original
    /// coefficient basis every criterion assembly is priced in.
    ///
    /// For each direction `τ`, holding `β` at `β̂`, the partials of
    /// `F = −ℓ + ½βᵀSβ − Φ`, its score, the curvature `XᵀWX + S` and `log|S|₊`:
    ///
    /// | Field   | Formula |
    /// | `a`     | `−uᵀX_τβ̂ + ½β̂ᵀS_τβ̂ − Φ_τ` |
    /// | `g`     | `XᵀWX_τβ̂ + S_τβ̂ − X_τᵀu − (g_Φ)_τ` |
    /// | `B`     | `X_τᵀWX + XᵀWX_τ + Xᵀdiag(c⊙X_τβ̂)X + S_τ` |
    /// | `ld_s`  | `tr(S⁺S_τ)` |
    ///
    /// Every lane calls this one builder, so the value, gradient, Hessian and
    /// EFS lanes cannot price different coordinate sets (gam#2987, gam#3572).
    pub(crate) fn build_tau_objects(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        hyper_dirs: &[DirectionalHyperParam],
        second_order: bool,
    ) -> Result<TauObjects, EstimationError> {
        use super::reml_outer_engine::{HyperCoord, HyperCoordDrift, HyperCoordPair};
        if hyper_dirs.is_empty() {
            return Ok(TauObjects {
                coords: Vec::new(),
                second_order: None,
                jeffreys: None,
            });
        }
        let pirls_result = bundle.pirls_result.as_ref();
        let beta = self.sparse_exact_beta_original(pirls_result);
        let p = beta.len();
        let n = self.y.len();
        for (j, dir) in hyper_dirs.iter().enumerate() {
            if (dir.x_tau_original.nrows(), dir.x_tau_original.ncols()) != (n, p) {
                crate::bail_invalid_estim!(
                    "X_tau shape mismatch for tau coord {j}: expected {n}x{p}, got {}x{}",
                    dir.x_tau_original.nrows(),
                    dir.x_tau_original.ncols()
                );
            }
            Self::validate_penalty_component_shapes(dir.penalty_first_components(), p, "S_tau")?;
        }

        let is_gaussian_identity = self.config.likelihood.spec.is_gaussian_identity();
        let firth = bundle.firth_dense_operator.clone();
        let lambdas = gam_problem::checked_exp_log_strengths(rho.iter().copied())?;
        // The one factorization of `S_λ` the ρ-side criterion prices (#931).
        let pld = bundle.penalty_pseudologdet_original(
            &self.canonical_penalties,
            &self.penalty_unit_spectra(),
            &lambdas,
            p,
        )?;

        // A certified ψ-Gram tensor gives `∂(XᵀWX)/∂ψ` and `∂(XᵀWz)/∂ψ` in this
        // basis, so a gradient-only evaluation of one design-moving coordinate
        // reads no rows for `a` and `g`, nor for `B` where `W` is fixed
        // (#1033b, #1111).
        let installed = if second_order || hyper_dirs.len() != 1 || firth.is_some() {
            None
        } else if is_gaussian_identity {
            self.gaussian_psi_gram_deriv()
        } else {
            self.glm_psi_gram_deriv()
        };
        let gram_deriv = installed.filter(|pair| pair.0.dim() == (p, p) && pair.1.len() == p);
        if is_gaussian_identity && let Some(pair) = gram_deriv.as_ref() {
            let s_tau = hyper_dirs[0].penalty_total_at(rho, p)?;
            let (a, g) = gram_first_partials(pair, &beta, &s_tau.dot(&beta));
            return Ok(TauObjects {
                coords: vec![HyperCoord {
                    a,
                    g,
                    drift: HyperCoordDrift::from_dense(&pair.0 + &s_tau),
                    ld_s: pld.tau_gradient_component(&s_tau),
                    b_depends_on_beta: false,
                    is_penalty_like: hyper_dirs[0].is_penalty_like,
                }],
                second_order: None,
                jeffreys: None,
            });
        }

        let c = pirls_result.solve_c_array.to_owned();
        let directions = hyper_dirs
            .iter()
            .map(|dir| {
                let eta_tau = dir.x_tau_original.forward_mul_original(&beta)?;
                let rows = firth.as_ref().map(|_| Arc::new(dir.x_tau_dense()));
                Ok(TauDirection {
                    x_tau: Arc::new(dir.x_tau_original.clone()),
                    s_tau: Arc::new(dir.penalty_total_at(rho, p)?),
                    c_eta_tau: (!is_gaussian_identity).then(|| {
                        SignedWeightsArc::from_array(directional_curvature_weights(&c, &eta_tau))
                    }),
                    jeffreys: firth.as_ref().map(|op| op.motion(rows.as_ref(), eta_tau.clone())),
                    eta_tau,
                    rows,
                })
            })
            .collect::<Result<Vec<_>, EstimationError>>()?;
        let mut second = Vec::new();
        let mut penalty_partials = Vec::new();
        if second_order {
            for dir in hyper_dirs {
                let mut partials = vec![None; lambdas.len()];
                for component in dir.penalty_first_components() {
                    partials[component.penalty_index] =
                        Some(component.matrix.scaled_materialize(1.0));
                }
                penalty_partials.push(partials);
            }
            for j in 0..hyper_dirs.len() {
                for i in 0..=j {
                    let components = Self::get_pairwisesecond_penalty_components(hyper_dirs, i, j)?;
                    Self::validate_penalty_component_shapes(&components, p, "S_tau_tau")?;
                    let mut s = (!components.is_empty()).then(|| Array2::<f64>::zeros((p, p)));
                    if let Some(s) = s.as_mut() {
                        for component in &components {
                            let Some(&lambda) = lambdas.get(component.penalty_index) else {
                                crate::bail_invalid_estim!(
                                    "penalty_index {} out of bounds for rho dimension {}",
                                    component.penalty_index,
                                    lambdas.len()
                                );
                            };
                            component.matrix.scaled_add_to(s, lambda)?;
                        }
                    }
                    let x = hyper_dirs[i]
                        .x_tau_tau_entry_at(j)
                        .or_else(|| hyper_dirs[j].x_tau_tau_entry_at(i));
                    second.push(TauSecondPartials {
                        x: x.map(Arc::new),
                        s: s.map(Arc::new),
                    });
                }
            }
        }
        let geometry = Arc::new(TauGeometry {
            x: Arc::new(self.x().clone()),
            score: pirls_result.likelihood_score(),
            weights: SignedWeightsArc::from_array(pirls_result.finalweights.to_owned()),
            c,
            d: pirls_result.solve_d_array.to_owned(),
            beta,
            firth,
            pld,
            directions,
            second,
            penalty_partials,
        });
        let beta = &geometry.beta;

        let mut coords = Vec::with_capacity(hyper_dirs.len());
        for (dir, direction) in hyper_dirs.iter().zip(&geometry.directions) {
            let s_tau_beta = direction.s_tau.dot(beta);
            let (mut a, mut g) = match gram_deriv.as_ref() {
                Some(pair) => gram_first_partials(pair, beta, &s_tau_beta),
                None => (
                    0.5 * beta.dot(&s_tau_beta) - geometry.score.dot(&direction.eta_tau),
                    geometry
                        .x
                        .transpose_vector_multiply(&(&*geometry.weights * &direction.eta_tau))
                        + &s_tau_beta
                        - &direction.x_tau.transpose_mul_original(&geometry.score)?,
                ),
            };
            if let (Some(op), Some(along)) = (geometry.firth.as_ref(), direction.jeffreys.as_ref())
            {
                a -= op.value_slope(along);
                g -= &op.score_slope(along);
            }
            coords.push(HyperCoord {
                a,
                g,
                drift: HyperCoordDrift::from_operator(Arc::new(DesignDriftOperator {
                    x: Arc::clone(&geometry.x),
                    moved: vec![(Arc::clone(&direction.x_tau), Some(geometry.weights.clone()))],
                    cross: None,
                    curvature: direction.c_eta_tau.clone(),
                    dense: Some(Arc::clone(&direction.s_tau)),
                })),
                ld_s: geometry.pld.tau_gradient_component(&direction.s_tau),
                b_depends_on_beta: !is_gaussian_identity,
                is_penalty_like: dir.is_penalty_like,
            });
        }
        let jeffreys = geometry.firth.is_some().then(|| Arc::clone(&geometry));
        if !second_order {
            return Ok(TauObjects {
                coords,
                second_order: None,
                jeffreys,
            });
        }

        // `ld_s` contracts the components the factorization was built from: the
        // split-projected `S̃_k`, not the term layer's raw blocks (#2454).
        let s_k = Self::canonical_penalty_matrices(
            &bundle.applied_canonical_penalties(&self.canonical_penalties)?,
        );
        let ext_geometry = Arc::clone(&geometry);
        let rho_geometry = Arc::clone(&geometry);
        Ok(TauObjects {
            coords,
            jeffreys,
            second_order: Some(TauSecondOrder {
                ext_pair: Box::new(move |i: usize, j: usize| ext_geometry.tau_tau_pair(i, j)),
                rho_ext_pair: Box::new(move |k: usize, j: usize| {
                    let partial = rho_geometry.penalty_partials[j][k].as_ref();
                    let b_mat = partial.map_or_else(
                        || Array2::zeros((p, p)),
                        |matrix| matrix * lambdas[k],
                    );
                    let g = b_mat.dot(&rho_geometry.beta);
                    Ok(HyperCoordPair {
                        a: 0.5 * rho_geometry.beta.dot(&g),
                        g,
                        b_mat,
                        b_operator: None,
                        ld_s: rho_geometry.pld.rho_tau_hessian_component(
                            &s_k[k],
                            lambdas[k],
                            &rho_geometry.directions[j].s_tau,
                            partial,
                        ),
                    })
                }),
                fixed_drift: (!is_gaussian_identity).then(
                    || -> super::reml_outer_engine::FixedDriftDerivFn {
                        Box::new(move |index: usize, delta: &Array1<f64>| {
                            geometry.fixed_drift_derivative(index, delta)
                        })
                    },
                ),
            }),
        })
    }

    // ═══════════════════════════════════════════════════════════════════════════
    //  Unified HyperCoord builders for the parameters of the likelihood
    // ═══════════════════════════════════════════════════════════════════════════

    /// The row partials at the converged `η̂` in the likelihood parameters that are
    /// searched with ρ: the shape of a learned link, `(ln σ, ln ν)` of a Student-t
    /// response and `ln θ` of an estimated negative binomial. `None` for every other
    /// likelihood.
    fn likelihood_parameter_columns(
        &self,
        bundle: &EvalShared,
    ) -> Result<Option<crate::pirls::ParameterColumns>, EstimationError> {
        use crate::mixture_link as links;
        use crate::pirls::{BinomialLinkRow, ParameterColumns};

        let (y, eta) = (&self.y, &bundle.pirls_result.final_eta);
        let likelihood = &self.config.likelihood;
        let mixture = self.runtime_mixture_link_state.as_ref().filter(|mix| !mix.rho.is_empty());
        let columns = if let Some(shape) = &self.runtime_sas_link_state {
            let (epsilon, log_delta) = (shape.epsilon, shape.log_delta);
            let beta_logistic = matches!(
                self.config.link_function(),
                gam_problem::LinkFunction::BetaLogistic
            );
            ParameterColumns::of(2, self.weights, |i| {
                let (jets, complement) = if beta_logistic {
                    (
                        links::beta_logistic_inverse_link_jetwith_param_partials(
                            eta[i], log_delta, epsilon,
                        ),
                        links::beta_logistic_link_complement(eta[i], log_delta, epsilon),
                    )
                } else {
                    let jets =
                        links::sas_inverse_link_jetwith_param_partials(eta[i], epsilon, log_delta)?;
                    let complement =
                        links::sas_link_complement(eta[i], epsilon, log_delta, jets.jet.mu);
                    (jets, complement)
                };
                BinomialLinkRow::at(
                    i,
                    y[i],
                    eta[i],
                    complement,
                    jets.jet,
                    &[jets.djet_depsilon, jets.djet_dlog_delta],
                    [&jets.d2mu_dparams2, &jets.d2d1_dparams2, &jets.d2d2_dparams2],
                )
            })
        } else if let Some(mixture) = mixture {
            ParameterColumns::of(mixture.rho.len(), self.weights, |i| {
                let jets = links::mixture_inverse_link_jetwith_rho_partials(mixture, eta[i]);
                BinomialLinkRow::at(
                    i,
                    y[i],
                    eta[i],
                    1.0 - jets.jet.mu,
                    jets.jet,
                    &jets.djet_drho,
                    [&jets.d2mu_drho2, &jets.d2d1_drho2, &jets.d2d2_drho2],
                )
            })
        } else if likelihood.student_t_parameters().is_some() {
            let scale = crate::pirls::StudentTScale::from_likelihood(likelihood)?;
            ParameterColumns::of(2, self.weights, |i| {
                scale.theta_jet(i, y[i], eta[i]).map(Some)
            })
        } else if let gam_problem::ResolvedLikelihoodScale::NegativeBinomial {
            theta,
            estimated: true,
        } = likelihood
            .resolved_scale()
            .map_err(|error| EstimationError::InvalidInput(error.to_string()))?
        {
            let theta = theta.value();
            ParameterColumns::of(1, self.weights, |i| {
                crate::pirls::negbin_log_theta_jet(i, y[i], eta[i], theta).map(Some)
            })
        } else {
            return Ok(None);
        };
        columns.map(Some)
    }

    /// The dense design, in the original basis, that every link-parameter
    /// coordinate and pair is contracted against.
    fn link_ext_design(&self) -> Result<Arc<Array2<f64>>, EstimationError> {
        self.x()
            .try_to_dense_arc("link-parameter outer derivatives require a dense design")
            .map_err(EstimationError::InvalidInput)
    }

    /// Build [`HyperCoord`] objects for the parameters of
    /// [`Self::likelihood_parameter_columns`]; none where the likelihood has no such
    /// parameter.
    ///
    /// At fixed β they are `a = −Σ w ∂ℓ/∂θ`, `g = −Xᵀ(w ∂u/∂θ)` and
    /// `B = Xᵀ diag(w ∂W/∂θ) X`, with `W` the observed information, the curvature the
    /// Laplace approximation carries for these families.
    pub(crate) fn build_link_ext_coords(
        &self,
        bundle: &EvalShared,
    ) -> Result<Vec<super::reml_outer_engine::HyperCoord>, EstimationError> {
        let Some(columns) = self.likelihood_parameter_columns(bundle)? else {
            return Ok(Vec::new());
        };
        let x = self.link_ext_design()?;
        Ok(columns
            .score
            .iter()
            .zip(&columns.weight)
            .zip(&columns.log_likelihood)
            .map(|((score, weight), log_likelihood)| super::reml_outer_engine::HyperCoord {
                a: -log_likelihood,
                g: -x.t().dot(score),
                drift: super::reml_outer_engine::HyperCoordDrift::from_dense(
                    super::assembly::xt_diag_x_dense(&x, weight),
                ),
                // The penalties do not depend on a parameter of the likelihood.
                ld_s: 0.0,
                b_depends_on_beta: true,
                is_penalty_like: false,
            })
            .collect())
    }

    /// Build the ext-ext (link-link) second-order pair callback and the
    /// matching β-dependent drift derivative.
    ///
    /// This is the link-parameter analogue of [`TauGeometry::tau_tau_pair`].
    /// For a link-shape parameter pair `(θ_i, θ_j)` the unified Hessian builder
    /// consumes three fixed-β second derivatives of the penalized objective
    /// `F(β, θ) = −ℓ(β, θ) + ½ βᵀS(λ)β`:
    ///
    /// ```text
    ///   pair.a     = ∂²F/∂θ_i∂θ_j |_β        = −∂²ℓ/∂θ_i∂θ_j
    ///   pair.g     = ∂³F/∂β∂θ_i∂θ_j |_β      = −Xᵀ ∂²u/∂θ_i∂θ_j
    ///   pair.b_mat = ∂²H/∂θ_i∂θ_j |_β        =  Xᵀ diag(∂²W_obs/∂θ_i∂θ_j) X
    ///   pair.ld_s  = ∂²log|S(λ)|₊/∂θ_i∂θ_j   =  0
    /// ```
    ///
    /// with `u_n = ∂ℓ_n/∂η_n` the per-observation score and `W_obs` the
    /// observed-information working weight, matching the first-order
    /// quantities `build_link_ext_coords` installs on the coords themselves.
    /// Only `ld_s` is zero, and it is zero for the reason the ρ-link block is
    /// zero: the penalty matrices do not depend on the link parameters.
    ///
    /// The second returned value is the `fixed_drift_deriv` hook. The total
    /// second Hessian drift is
    ///
    /// ```text
    ///   d²H/dθ_i dθ_j = ∂²H/∂θ_i∂θ_j|_β  +  D_β B_i[β_j] + D_β B_j[β_i]  +  (IFT)
    /// ```
    ///
    /// and the middle pair — the cross term between explicit θ-movement and β̂
    /// movement — is exactly what the outer Hessian asks this hook
    /// for. `W_obs` depends on β only through `η = Xβ`, so
    /// `D_β B_i[δ] = Xᵀ diag((∂²W_obs/∂θ_i∂η) ⊙ (Xδ)) X`.
    pub(crate) fn build_link_ext_pair_objects(
        &self,
        bundle: &EvalShared,
    ) -> Result<Option<LinkExtPairObjects>, EstimationError> {
        let Some(columns) = self.likelihood_parameter_columns(bundle)? else {
            return Ok(None);
        };
        Ok(Some(link_ext_pair_objects_from_rows(
            columns.score.len(),
            self.link_ext_design()?,
            -columns.log_likelihood2,
            columns.score2,
            columns.weight2,
            columns.weight_eta,
        )))
    }
}

/// Assemble the ext-ext pair callback and drift derivative from per-row
/// second-order partials: `a_pairs[i,j] = ∂²F/∂θ_i∂θ_j`, and per pair index
/// `i·aux_dim + j` the row vectors `∂²u/∂θ_i∂θ_j` and `∂²W_obs/∂θ_i∂θ_j`, plus
/// `∂²W_obs/∂θ_i∂η` per parameter.
fn link_ext_pair_objects_from_rows(
    aux_dim: usize,
    x_eff: std::sync::Arc<Array2<f64>>,
    a_pairs: Array2<f64>,
    d2u: Vec<Array1<f64>>,
    d2w: Vec<Array1<f64>>,
    dw_deta: Vec<Array1<f64>>,
) -> LinkExtPairObjects {
    let p_dim = x_eff.ncols();
    let mut g_pairs: Vec<Array1<f64>> = Vec::with_capacity(aux_dim * aux_dim);
    let mut b_pairs: Vec<Array2<f64>> = Vec::with_capacity(aux_dim * aux_dim);
    for idx in 0..aux_dim * aux_dim {
        if p_dim == 0 {
            g_pairs.push(Array1::<f64>::zeros(0));
            b_pairs.push(Array2::<f64>::zeros((0, 0)));
            continue;
        }
        g_pairs.push(-x_eff.t().dot(&d2u[idx]));
        b_pairs.push(super::assembly::xt_diag_x_dense(&x_eff, &d2w[idx]));
    }

    let a_pairs = std::sync::Arc::new(a_pairs);
    let g_pairs = std::sync::Arc::new(g_pairs);
    let b_pairs = std::sync::Arc::new(b_pairs);
    let pair_fn: Box<
        dyn Fn(usize, usize) -> super::reml_outer_engine::HyperCoordPairResult + Send + Sync,
    > = Box::new(
        move |i: usize, j: usize| -> super::reml_outer_engine::HyperCoordPairResult {
            if i >= aux_dim || j >= aux_dim {
                return Err(format!(
                    "link-ext pair index ({i},{j}) out of range for {aux_dim} link parameters"
                ));
            }
            let idx = i * aux_dim + j;
            Ok(super::reml_outer_engine::HyperCoordPair {
                a: a_pairs[[i, j]],
                g: g_pairs[idx].clone(),
                b_mat: b_pairs[idx].clone(),
                b_operator: None,
                // The penalty matrices do not depend on the link-shape
                // parameters, so the penalty pseudo-logdet has no second
                // partial in them. This is the ONLY structurally-zero
                // ingredient of the link-link block.
                ld_s: 0.0,
            })
        },
    );

    let drift_x = std::sync::Arc::clone(&x_eff);
    let dw_deta = std::sync::Arc::new(dw_deta);
    let drift_fn: super::reml_outer_engine::FixedDriftDerivFn = Box::new(
        move |i: usize,
              delta: &Array1<f64>|
              -> Result<Option<super::reml_outer_engine::DriftDerivResult>, String> {
            let Some(mixed) = dw_deta.get(i) else {
                return Err(format!(
                    "link-ext drift-derivative index {i} out of range for {} link parameters",
                    dw_deta.len()
                ));
            };
            if drift_x.ncols() == 0 || drift_x.nrows() == 0 {
                return Ok(None);
            }
            if delta.len() != drift_x.ncols() {
                return Err(format!(
                    "link-ext drift-derivative direction has length {} but the design has \
                     {} columns",
                    delta.len(),
                    drift_x.ncols()
                ));
            }
            let eta_dir = drift_x.dot(delta);
            let diag = mixed * &eta_dir;
            Ok(Some(super::reml_outer_engine::DriftDerivResult::Dense(
                super::assembly::xt_diag_x_dense(&drift_x, &diag),
            )))
        },
    );

    LinkExtPairObjects { pair_fn, drift_fn }
}

/// The ext-ext pair callback and its companion β-dependent drift derivative.
///
/// They are returned together because they are two halves of one second-order
/// object: `pair.b_mat` is `∂²H/∂θ_i∂θ_j` at fixed β and `drift_fn` supplies
/// `D_β B_i[·]`, and the Hessian entry needs both. Installing one without the
/// other leaves the same class of silent omission this pair of functions
/// exists to close (#2665).
pub(crate) struct LinkExtPairObjects {
    pub(crate) pair_fn:
        Box<dyn Fn(usize, usize) -> super::reml_outer_engine::HyperCoordPairResult + Send + Sync>,
    pub(crate) drift_fn: super::reml_outer_engine::FixedDriftDerivFn,
}
