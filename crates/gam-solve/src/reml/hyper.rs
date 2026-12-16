use super::*;
use gam_linalg::matrix::DesignMatrix;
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

#[derive(Clone, Copy, Debug)]
pub(crate) struct LinkBinomialAux {
    /// dℓ_i/dμ_i = w_i (y_i/μ_i − (1−y_i)/(1−μ_i))
    pub(crate) a1: f64,
    /// d²ℓ_i/dμ_i² = w_i (−y_i/μ_i² − (1−y_i)/(1−μ_i)²)
    pub(crate) a2: f64,
    /// d³ℓ_i/dμ_i³ = w_i (2y_i/μ_i³ − 2(1−y_i)/(1−μ_i)³).
    ///
    /// Only the SECOND-order link-parameter block needs this: the score
    /// `u = (dℓ/dμ)(dμ/dη)` differentiated twice in the link parameters picks
    /// up `a3·(dμ/dθ_i)(dμ/dθ_j)·(dμ/dη)`.
    pub(crate) a3: f64,
    /// μ(1−μ) — binomial variance function
    pub(crate) variance: f64,
    /// dVar/dμ = 1−2μ
    pub(crate) variancemu_scale: f64,
}

#[inline]
pub(crate) fn link_binomial_aux(
    row: usize,
    eta: f64,
    yi: f64,
    wi: f64,
    mu: f64,
    omm: f64,
) -> Result<LinkBinomialAux, EstimationError> {
    if !(wi.is_finite() && wi >= 0.0) {
        return Err(EstimationError::PirlsRowGeometryUnrepresentable {
            row,
            quantity: "prior weight",
            eta,
            value: wi,
        });
    }
    // `mu` may sit on a saturated boundary (0 or 1); `omm` is the stable
    // complement `1 - mu` evaluated directly from `eta`. Reject only genuinely
    // malformed values here and decide saturation via the finiteness of the
    // likelihood jet below.
    if !(mu.is_finite()
        && (0.0..=1.0).contains(&mu)
        && omm.is_finite()
        && (0.0..=1.0).contains(&omm))
    {
        return Err(EstimationError::PirlsRowGeometryUnrepresentable {
            row,
            quantity: "outer binomial mean",
            eta,
            value: mu,
        });
    }
    // dℓ/dμ = w (y/μ − (1−y)/(1−μ)) and d²ℓ/dμ² reconstructed from the stable
    // complement. The guards drop the opposite-tail term when the response sits
    // exactly on a boundary, so a *consistent* saturated observation keeps finite
    // derivatives even as its denominator underflows (`(1−y)/omm` with `y == 1`,
    // or `y/μ` with `y == 0`, is `0`, not `0/0`). An *inconsistent* saturated
    // observation leaves the surviving tail as `±inf` — a `−inf` log-likelihood —
    // and is refused by the finiteness check below.
    let hi = if yi >= 1.0 { 0.0 } else { (1.0 - yi) / omm };
    let lo = if yi <= 0.0 { 0.0 } else { yi / mu };
    let hi2 = if yi >= 1.0 {
        0.0
    } else {
        (1.0 - yi) / (omm * omm)
    };
    let lo2 = if yi <= 0.0 { 0.0 } else { yi / (mu * mu) };
    let hi3 = if yi >= 1.0 {
        0.0
    } else {
        (1.0 - yi) / (omm * omm * omm)
    };
    let lo3 = if yi <= 0.0 {
        0.0
    } else {
        yi / (mu * mu * mu)
    };
    let a1 = wi * (lo - hi);
    let a2 = wi * (-lo2 - hi2);
    let a3 = wi * 2.0 * (lo3 - hi3);
    let out = LinkBinomialAux {
        a1,
        a2,
        a3,
        variance: mu * omm,
        variancemu_scale: 1.0 - 2.0 * mu,
    };
    // A consistent saturated row keeps finite a1/a2 with `variance -> 0` (the row
    // is perfectly predicted); the caller contributes zero Fisher weight for it,
    // the analytic `eta -> ±inf` limit. An inconsistent one is refused here.
    if !(out.a1.is_finite()
        && out.a2.is_finite()
        && out.a3.is_finite()
        && out.variance.is_finite())
    {
        return Err(EstimationError::PirlsRowGeometryUnrepresentable {
            row,
            quantity: "outer binomial likelihood jet",
            eta,
            value: out.a2,
        });
    }
    Ok(out)
}

/// `(i, j) ↦` the fixed-β second partials of one coordinate pair.
pub(crate) type HyperPairFn =
    Box<dyn Fn(usize, usize) -> super::reml_outer_engine::HyperCoordPairResult + Send + Sync>;

/// The fixed-β objects of every ψ coordinate at one evaluation.
pub(crate) struct TauObjects {
    pub(crate) coords: Vec<super::reml_outer_engine::HyperCoord>,
    /// Present on a second-order request.
    pub(crate) second_order: Option<TauSecondOrder>,
}

pub(crate) struct TauSecondOrder {
    pub(crate) ext_pair: HyperPairFn,
    pub(crate) rho_ext_pair: HyperPairFn,
    /// `D_β B_τ[·]`, absent where the working weights do not move with `β`.
    pub(crate) fixed_drift: Option<super::reml_outer_engine::FixedDriftDerivFn>,
}

/// One ψ direction's inputs at the converged mode.
struct TauDirection {
    x_tau: Arc<HyperDesignDerivative>,
    s_tau: Array2<f64>,
    /// `X_τ β̂`.
    eta_tau: Array1<f64>,
    /// `c ⊙ X_τ β̂`, absent where the working weights do not move with `η`.
    c_eta_tau: Option<Array1<f64>>,
    /// The rows of `X_τ`, held exactly when the criterion carries the Jeffreys
    /// term, whose partials read them.
    rows: Option<Array2<f64>>,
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
struct TauSecondPartials {
    x: Option<HyperDesignDerivative>,
    s: Option<Array2<f64>>,
}

/// What every ψ object of one evaluation reads, in the original basis.
struct TauGeometry {
    x: Arc<DesignMatrix>,
    beta: Array1<f64>,
    /// `u = ∂ℓ/∂η`.
    score: Array1<f64>,
    /// Observed-information working weights, signed for non-canonical links.
    weights: gam_linalg::matrix::SignedWeightsArc,
    /// `∂W/∂η` and `∂²W/∂η²`.
    c: Array1<f64>,
    d: Array1<f64>,
    firth: Option<Arc<super::FirthDenseOperator>>,
    pld: Arc<super::penalty_logdet::PenaltyPseudologdet>,
    directions: Vec<TauDirection>,
    /// The upper triangle by columns; empty on a first-order request.
    second: Vec<TauSecondPartials>,
}

impl TauGeometry {
    fn second(&self, i: usize, j: usize) -> &TauSecondPartials {
        let (row, col) = (i.min(j), i.max(j));
        &self.second[col * (col + 1) / 2 + row]
    }

    /// The fixed-β second partials of `F = −ℓ + ½βᵀSβ − Φ` in `(τ_i, τ_j)`:
    ///
    /// | Field  | Formula |
    /// | `a`    | `η_iᵀWη_j − uᵀη_ij + ½βᵀS_ijβ − Φ_ij` |
    /// | `g`    | `X_iᵀWη_j + X_jᵀWη_i + Xᵀ(c⊙η_i⊙η_j + Wη_ij) − X_ijᵀu + S_ijβ − (g_Φ)_ij` |
    /// | `B`    | [`TauTauPairHyperOperator`] |
    /// | `ld_s` | `∂²log\|S\|₊/∂τ_i∂τ_j` |
    ///
    /// with `η_i = X_{τ_i}β̂` and `η_ij = X_{τ_iτ_j}β̂`.
    fn tau_tau_pair(
        self: &Arc<Self>,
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
            under_x += &(c_eta_i * &dj.eta_tau);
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
        let mut dense = second.s.clone();
        if let (Some(op), Some(x_i), Some(x_j)) =
            (self.firth.as_ref(), di.rows.as_ref(), dj.rows.as_ref())
        {
            let x_ij = second.x.as_ref().map(HyperDesignDerivative::materialize);
            let partials = op.exact_tau_tau_kernel(x_i, x_j, x_ij.as_ref(), &self.beta, true);
            a -= partials.phi_tau_tau_partial;
            g -= &partials.gphi_tau_tau;
            if let Some(kernel) = partials.tau_tau_kernel.as_ref() {
                let p = self.beta.len();
                let hphi = op.hphi_tau_tau_partial_apply(x_i, x_j, kernel, &Array2::eye(p));
                *dense.get_or_insert_with(|| Array2::zeros((p, p))) -= &hphi;
            }
        }
        Ok(super::reml_outer_engine::HyperCoordPair {
            a,
            g,
            b_mat: Array2::zeros((0, 0)),
            b_operator: Some(Arc::new(TauTauPairHyperOperator {
                geometry: Arc::clone(self),
                i,
                j,
                curvature,
                dense,
            })),
            ld_s: self
                .pld
                .tau_hessian_component(&di.s_tau, &dj.s_tau, second.s.as_ref()),
        })
    }

    /// `D_β B_τ[δ] = X_τᵀdiag(c⊙Xδ)X + Xᵀdiag(c⊙Xδ)X_τ
    ///              + Xᵀdiag(c⊙X_τδ + d⊙Xδ⊙X_τβ̂)X − D_β(H_φ,τ)[δ]`.
    fn fixed_drift_derivative(
        &self,
        index: usize,
        delta: &Array1<f64>,
    ) -> Result<Option<super::reml_outer_engine::DriftDerivResult>, String> {
        use super::reml_outer_engine::{CompositeHyperOperator, DriftDerivResult, HyperOperator};
        let direction = &self.directions[index];
        let x_delta = self.x.matrixvectormultiply(delta);
        let mut under_x = direction
            .x_tau
            .forward_mul_original(delta)
            .map_err(|error| format!("tau fixed-drift derivative coordinate {index}: {error}"))?;
        Zip::from(&mut under_x)
            .and(&self.c)
            .and(&self.d)
            .and(&x_delta)
            .and(&direction.eta_tau)
            .par_for_each(|value, &c, &d, &xd, &eta| *value = c * *value + d * xd * eta);
        let c_x_delta = &self.c * &x_delta;
        let operator = c_x_delta
            .iter()
            .chain(under_x.iter())
            .any(|value| *value != 0.0)
            .then(|| -> Arc<dyn HyperOperator> {
                Arc::new(TauBetaDriftDerivOperator {
                    x_tau: Arc::clone(&direction.x_tau),
                    x_design: Arc::clone(&self.x),
                    c_x_u: c_x_delta,
                    c_x_tau_u_plus_d_cross: under_x,
                    p: delta.len(),
                })
            });
        let jeffreys = match (self.firth.as_ref(), direction.rows.as_ref()) {
            (Some(op), Some(rows)) => op
                .d_beta_hphi_tau_partial_dense(rows, &self.beta, delta)
                .map(|matrix| -matrix),
            _ => None,
        };
        Ok(match (jeffreys, operator) {
            (None, None) => None,
            (Some(dense), None) => Some(DriftDerivResult::Dense(dense)),
            (None, Some(operator)) => Some(DriftDerivResult::Operator(operator)),
            (dense, Some(operator)) => {
                Some(DriftDerivResult::Operator(Arc::new(CompositeHyperOperator {
                    dense,
                    operators: vec![operator],
                    dim_hint: delta.len(),
                })))
            }
        })
    }
}

/// `∂²H/∂τ_i∂τ_j|_β`, with `H = XᵀWX + S − H_φ`:
///
/// ```text
///   X_iᵀWX_j + X_ijᵀWX + X_iᵀdiag(c⊙η_j)X + X_jᵀdiag(c⊙η_i)X  + transposes
///   + Xᵀdiag(d⊙η_i⊙η_j + c⊙η_ij)X + S_ij − (H_φ)_ij
/// ```
struct TauTauPairHyperOperator {
    geometry: Arc<TauGeometry>,
    i: usize,
    j: usize,
    /// `d⊙η_i⊙η_j + c⊙η_ij`.
    curvature: Option<Array1<f64>>,
    /// `S_ij − (H_φ)_ij`.
    dense: Option<Array2<f64>>,
}

impl super::reml_outer_engine::HyperOperator for TauTauPairHyperOperator {
    fn dim(&self) -> usize {
        self.geometry.beta.len()
    }

    fn mul_vec(&self, v: &Array1<f64>) -> Array1<f64> {
        let geometry = self.geometry.as_ref();
        let (di, dj) = (
            &geometry.directions[self.i],
            &geometry.directions[self.j],
        );
        let second = geometry.second(self.i, self.j);
        let forward = |x: &HyperDesignDerivative| {
            x.forward_mul_original(v)
                .expect("a ψ design derivative has the model's width")
        };
        let transpose = |x: &HyperDesignDerivative, rows: &Array1<f64>| {
            x.transpose_mul_original(rows)
                .expect("a ψ design derivative has the model's rows")
        };
        let w = &*geometry.weights;
        let x_v = geometry.x.dot(v);
        let xi_v = forward(&di.x_tau);
        let xj_v = forward(&dj.x_tau);
        // The row weights gathered under each transpose, so each is applied once.
        let mut under_i = w * &xj_v;
        let mut under_j = w * &xi_v;
        let mut under_x = match self.curvature.as_ref() {
            Some(curvature) => curvature * &x_v,
            None => Array1::zeros(x_v.len()),
        };
        if let (Some(c_eta_i), Some(c_eta_j)) = (di.c_eta_tau.as_ref(), dj.c_eta_tau.as_ref()) {
            under_i += &(c_eta_j * &x_v);
            under_j += &(c_eta_i * &x_v);
            under_x += &(c_eta_i * &xj_v);
            under_x += &(c_eta_j * &xi_v);
        }
        let mut out = transpose(&di.x_tau, &under_i) + transpose(&dj.x_tau, &under_j);
        if let Some(x_ij) = second.x.as_ref() {
            under_x += &(w * &forward(x_ij));
            out += &transpose(x_ij, &(w * &x_v));
        }
        out += &geometry.x.transpose_vector_multiply(&under_x);
        if let Some(dense) = self.dense.as_ref() {
            out += &dense.dot(v);
        }
        out
    }

    fn is_implicit(&self) -> bool {
        let geometry = self.geometry.as_ref();
        geometry.directions[self.i].x_tau.uses_implicit_storage()
            || geometry.directions[self.j].x_tau.uses_implicit_storage()
            || geometry
                .second(self.i, self.j)
                .x
                .as_ref()
                .is_some_and(HyperDesignDerivative::uses_implicit_storage)
    }
}

pub(crate) struct TauBetaDriftDerivOperator {
    /// Shared by every drift derivative taken at this evaluation.
    pub(crate) x_tau: Arc<HyperDesignDerivative>,
    pub(crate) x_design: Arc<DesignMatrix>,
    pub(crate) c_x_u: Array1<f64>,
    pub(crate) c_x_tau_u_plus_d_cross: Array1<f64>,
    pub(crate) p: usize,
}

impl super::reml_outer_engine::HyperOperator for TauBetaDriftDerivOperator {
    fn dim(&self) -> usize {
        self.p
    }

    fn mul_vec(&self, v: &Array1<f64>) -> Array1<f64> {
        assert_eq!(v.len(), self.p);
        let x_v = self.x_design.matrixvectormultiply(v);
        let x_tau_v = self
            .x_tau
            .forward_mul_original(v)
            .expect("tau fixed-drift derivative forward product should be shape-consistent");
        let under_x = &self.c_x_u * &x_tau_v + &self.c_x_tau_u_plus_d_cross * &x_v;
        self.x_tau
            .transpose_mul_original(&(&self.c_x_u * &x_v))
            .expect("tau fixed-drift derivative transpose product should be shape-consistent")
            + self.x_design.transpose_vector_multiply(&under_x)
    }

    fn is_implicit(&self) -> bool {
        false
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
            // Rho-only fallback (no tau hyper-directions). Route through
            // `compute_outer_eval_with_order` so the unified evaluator's
            // representation choice (Operator vs Analytic) is preserved
            // end-to-end. The previous hand-rolled assembly forced a dense
            // materialization via `compute_lamlhessian_consistent`, which
            // bypassed the matrix-free routing in `outer_hessian_route_plan`
            // and silently degraded large-K joint-hyper outers to the dense
            // path even when the eval-side had elected Operator.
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
    /// `F = −ℓ + ½βᵀSβ − Φ`, its score, its Hessian and `log|S|₊`:
    ///
    /// | Field   | Formula |
    /// | `a`     | `−uᵀX_τβ̂ + ½β̂ᵀS_τβ̂ − Φ_τ` |
    /// | `g`     | `XᵀWX_τβ̂ + S_τβ̂ − X_τᵀu − (g_Φ)_τ` |
    /// | `B`     | `X_τᵀWX + XᵀWX_τ + Xᵀdiag(c⊙X_τβ̂)X + S_τ − (H_φ)_τ` |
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
        use super::reml_outer_engine::{
            HyperCoord, HyperCoordDrift, HyperCoordPair, SparseDirectionalHyperOperator,
        };
        if hyper_dirs.is_empty() {
            return Ok(TauObjects {
                coords: Vec::new(),
                second_order: None,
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
                    firth_g: None,
                    tk_eta_fixed: None,
                    tk_x_fixed: None,
                }],
                second_order: None,
            });
        }

        let c = pirls_result.solve_c_array.to_owned();
        let directions = hyper_dirs
            .iter()
            .map(|dir| {
                let eta_tau = dir.x_tau_original.forward_mul_original(&beta)?;
                Ok(TauDirection {
                    x_tau: Arc::new(dir.x_tau_original.clone()),
                    s_tau: dir.penalty_total_at(rho, p)?,
                    c_eta_tau: (!is_gaussian_identity)
                        .then(|| directional_curvature_weights(&c, &eta_tau)),
                    eta_tau,
                    rows: firth.as_ref().map(|_| dir.x_tau_dense()),
                })
            })
            .collect::<Result<Vec<_>, EstimationError>>()?;
        let mut second = Vec::new();
        if second_order {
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
                    second.push(TauSecondPartials { x, s });
                }
            }
        }
        let geometry = Arc::new(TauGeometry {
            x: Arc::new(self.x().clone()),
            score: &pirls_result.solveweights
                * &(&pirls_result.solveworking_response - &pirls_result.final_eta),
            weights: gam_linalg::matrix::SignedWeightsArc::from_array(
                pirls_result.finalweights.to_owned(),
            ),
            c,
            d: pirls_result.solve_d_array.to_owned(),
            beta,
            firth,
            pld,
            directions,
            second,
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
            let mut firth_g = None;
            let mut firth_hphi_tau_partial = None;
            if let (Some(op), Some(rows)) = (geometry.firth.as_ref(), direction.rows.as_ref()) {
                let partials =
                    Self::firth_exact_tau_kernel(op, rows, beta, dir.x_tau_original.any_nonzero());
                a -= partials.phi_tau_partial;
                g -= &partials.gphi_tau;
                firth_hphi_tau_partial = partials.tau_kernel.as_ref().map(|kernel| {
                    Self::firth_hphi_tau_partial_apply(op, rows, kernel, &Array2::eye(p))
                });
                firth_g = Some(partials.gphi_tau);
            }
            coords.push(HyperCoord {
                a,
                g,
                drift: HyperCoordDrift::from_operator(Arc::new(SparseDirectionalHyperOperator {
                    x_tau: Arc::clone(&direction.x_tau),
                    x_design: self.x().clone(),
                    w_diag: geometry.weights.clone(),
                    s_tau: direction.s_tau.clone(),
                    c_x_tau_beta: direction.c_eta_tau.clone(),
                    firth_hphi_tau_partial,
                    p,
                })),
                ld_s: geometry.pld.tau_gradient_component(&direction.s_tau),
                b_depends_on_beta: !is_gaussian_identity,
                is_penalty_like: dir.is_penalty_like,
                firth_g,
                tk_eta_fixed: Some(direction.eta_tau.clone()),
                tk_x_fixed: direction.rows.clone(),
            });
        }
        if !second_order {
            return Ok(TauObjects {
                coords,
                second_order: None,
            });
        }

        // `ld_s` contracts the components the factorization was built from: the
        // split-projected `S̃_k`, not the term layer's raw blocks (#2454).
        let s_k = Self::canonical_penalty_matrices(
            &bundle.applied_canonical_penalties(&self.canonical_penalties)?,
        );
        // `∂S_k/∂τ_j`, by direction and then by penalty.
        let mut s_k_tau: Vec<Vec<Option<Array2<f64>>>> =
            vec![vec![None; lambdas.len()]; hyper_dirs.len()];
        for (row, dir) in s_k_tau.iter_mut().zip(hyper_dirs) {
            for component in dir.penalty_first_components() {
                row[component.penalty_index] = Some(component.matrix.scaled_materialize(1.0));
            }
        }
        let ext_geometry = Arc::clone(&geometry);
        let rho_geometry = Arc::clone(&geometry);
        Ok(TauObjects {
            coords,
            second_order: Some(TauSecondOrder {
                ext_pair: Box::new(move |i: usize, j: usize| ext_geometry.tau_tau_pair(i, j)),
                rho_ext_pair: Box::new(move |k: usize, j: usize| {
                    let partial = s_k_tau[j][k].as_ref();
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
    //  Unified HyperCoord builders for link parameters (SAS ε/log δ, mixture ρ)
    // ═══════════════════════════════════════════════════════════════════════════

    /// Build [`HyperCoord`] objects for the SAS and beta-logistic link
    /// parameters `(ε, log δ)`. See [`LinkParamPartials`] for the formulas.
    pub(crate) fn build_sas_link_ext_coords(
        &self,
        bundle: &EvalShared,
        sas_state: &gam_problem::SasLinkState,
        is_beta_logistic: bool,
    ) -> Result<Vec<super::reml_outer_engine::HyperCoord>, EstimationError> {
        use crate::mixture_link::{
            beta_logistic_inverse_link_jetwith_param_partials, beta_logistic_link_complement,
            sas_inverse_link_jetwith_param_partials, sas_link_complement,
        };

        let final_eta = &bundle.pirls_result.final_eta;
        let (epsilon, log_delta) = (sas_state.epsilon, sas_state.log_delta);
        let mut partials = LinkParamPartials::zeros(2, final_eta.len());
        for i in 0..final_eta.len() {
            let eta = final_eta[i];
            // The complement `1 − μ` comes from `η`, so a saturating row keeps
            // its likelihood jet exact.
            let (jets, omm) = if is_beta_logistic {
                let jets =
                    beta_logistic_inverse_link_jetwith_param_partials(eta, log_delta, epsilon);
                let omm = beta_logistic_link_complement(eta, log_delta, epsilon, jets.jet.mu);
                (jets, omm)
            } else {
                let jets = sas_inverse_link_jetwith_param_partials(eta, epsilon, log_delta)?;
                let omm = sas_link_complement(eta, epsilon, log_delta, jets.jet.mu);
                (jets, omm)
            };
            partials.add_row(
                i,
                eta,
                (self.y[i], self.weights[i]),
                &jets.jet,
                omm,
                &[jets.djet_depsilon, jets.djet_dlog_delta],
            )?;
        }
        Ok(partials.into_coords(self.link_ext_design()?.as_ref()))
    }

    /// Build [`HyperCoord`] objects for the free logits of a blended inverse
    /// link. See [`LinkParamPartials`] for the formulas.
    pub(crate) fn build_mixture_link_ext_coords(
        &self,
        bundle: &EvalShared,
        mix_state: &gam_problem::MixtureLinkState,
    ) -> Result<Vec<super::reml_outer_engine::HyperCoord>, EstimationError> {
        use crate::mixture_link::{InverseLinkJet, mixture_inverse_link_jetwith_rho_partials_into};

        let aux_dim = mix_state.rho.len();
        if aux_dim == 0 {
            return Ok(Vec::new());
        }
        let final_eta = &bundle.pirls_result.final_eta;
        let mut partials = LinkParamPartials::zeros(aux_dim, final_eta.len());
        let mut parameter_jets = vec![
            InverseLinkJet {
                mu: 0.0,
                d1: 0.0,
                d2: 0.0,
                d3: 0.0,
            };
            aux_dim
        ];
        for i in 0..final_eta.len() {
            let eta = final_eta[i];
            let jet =
                mixture_inverse_link_jetwith_rho_partials_into(mix_state, eta, &mut parameter_jets);
            // Mixture links carry no closed-form tail complement. `1 − μ` stays
            // interior unless every component saturates, where the row's zero
            // weight is the correct limit.
            partials.add_row(
                i,
                eta,
                (self.y[i], self.weights[i]),
                &jet,
                1.0 - jet.mu,
                &parameter_jets,
            )?;
        }
        Ok(partials.into_coords(self.link_ext_design()?.as_ref()))
    }

    /// Prior-weighted fixed-β θ-jets of the Student-t likelihood at the
    /// converged `η̂`, `θ = (ln σ, ln ν)`, or `None` for any other family.
    fn student_t_theta_jets(
        &self,
        bundle: &EvalShared,
    ) -> Result<Option<Vec<crate::pirls::StudentTThetaJet>>, EstimationError> {
        let Some(parameters) = self.config.likelihood.student_t_parameters() else {
            return Ok(None);
        };
        let (sigma, nu) = parameters.map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
        let scale = crate::pirls::StudentTScale::new(sigma, nu)?;
        let eta = &bundle.pirls_result.final_eta;
        let mut jets = Vec::with_capacity(eta.len());
        for i in 0..eta.len() {
            let w = self.weights[i];
            let mut jet = scale.theta_jet(i, self.y[i], eta[i])?;
            jet.scale_by(w);
            jets.push(jet);
        }
        Ok(Some(jets))
    }

    /// The Student-t `θ = (ln σ, ln ν)` coordinates, from the closed-form jets of
    /// [`crate::pirls::StudentTScale::theta_jet`]; empty for any other family.
    pub(crate) fn build_student_t_ext_coords(
        &self,
        bundle: &EvalShared,
    ) -> Result<Vec<super::reml_outer_engine::HyperCoord>, EstimationError> {
        let Some(jets) = self.student_t_theta_jets(bundle)? else {
            return Ok(Vec::new());
        };
        let mut partials = LinkParamPartials::zeros(2, jets.len());
        for (i, jet) in jets.iter().enumerate() {
            for j in 0..2 {
                partials.log_likelihood[j] += jet.log_likelihood[j];
                partials.score[j][i] = jet.score[j];
                partials.weight[j][i] = jet.weight[j];
            }
        }
        Ok(partials.into_coords(self.link_ext_design()?.as_ref()))
    }

    /// The dense design, in the original basis, that every link-parameter
    /// coordinate and pair is contracted against.
    fn link_ext_design(&self) -> Result<Arc<Array2<f64>>, EstimationError> {
        self.x()
            .try_to_dense_arc("link-parameter outer derivatives require a dense design")
            .map_err(EstimationError::InvalidInput)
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
    /// quantities `build_sas_link_ext_coords` /
    /// `build_mixture_link_ext_coords` install on the coords themselves.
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
    /// movement — is exactly what `compute_drift_deriv_traces` asks this hook
    /// for. `W_obs` depends on β only through `η = Xβ`, so
    /// `D_β B_i[δ] = Xᵀ diag((∂²W_obs/∂θ_i∂η) ⊙ (Xδ)) X`. Leaving the hook at
    /// `None` (as this path did) silently drops that term at every ρψ and ψψ
    /// entry.
    ///
    /// Everything here is a likelihood quantity, and the chain to second order
    /// runs through the exact parameter Hessians the link jets already carry
    /// (`d2mu`, `d2d1`, `d2d2`) — no differencing.
    pub(crate) fn build_link_ext_pair_objects(
        &self,
        bundle: &EvalShared,
    ) -> Result<Option<LinkExtPairObjects>, EstimationError> {
        if let Some(t_jets) = self.student_t_theta_jets(bundle)? {
            return self.student_t_pair_objects(&t_jets).map(Some);
        }
        let Some(jets) = self.build_link_param_jets2(bundle)? else {
            return Ok(None);
        };
        let aux_dim = jets.aux_dim;
        let x_eff = self.link_ext_design()?;
        let nobs = jets.rows.len();

        let mut a_pairs = Array2::<f64>::zeros((aux_dim, aux_dim));
        let mut d2u: Vec<Array1<f64>> = (0..aux_dim * aux_dim)
            .map(|_| Array1::<f64>::zeros(nobs))
            .collect();
        let mut d2w: Vec<Array1<f64>> = (0..aux_dim * aux_dim)
            .map(|_| Array1::<f64>::zeros(nobs))
            .collect();
        let mut dw_deta: Vec<Array1<f64>> = (0..aux_dim)
            .map(|_| Array1::<f64>::zeros(nobs))
            .collect();

        for (row_idx, row) in jets.rows.iter().enumerate() {
            let Some(row) = row.as_ref() else {
                // A saturated, perfectly-predicted row carries zero Fisher
                // weight and contributes nothing at any order — the same
                // `eta → ±inf` limit the first-order builders take.
                continue;
            };
            for i in 0..aux_dim {
                dw_deta[i][row_idx] = row.weight_eta_mixed(i);
                for j in i..aux_dim {
                    let terms = row.second_order(i, j);
                    a_pairs[[i, j]] -= terms.log_likelihood;
                    if i != j {
                        a_pairs[[j, i]] -= terms.log_likelihood;
                    }
                    d2u[i * aux_dim + j][row_idx] = terms.score;
                    d2w[i * aux_dim + j][row_idx] = terms.weight;
                    if i != j {
                        d2u[j * aux_dim + i][row_idx] = terms.score;
                        d2w[j * aux_dim + i][row_idx] = terms.weight;
                    }
                }
            }
        }

        Ok(Some(link_ext_pair_objects_from_rows(
            aux_dim, x_eff, a_pairs, d2u, d2w, dw_deta,
        )))
    }

    /// Student-t `(ln σ, ln ν)` pair objects: the second θ-partials of the
    /// prior-weighted jets and `∂²W_obs/∂θ∂η` for the drift derivative.
    fn student_t_pair_objects(
        &self,
        jets: &[crate::pirls::StudentTThetaJet],
    ) -> Result<LinkExtPairObjects, EstimationError> {
        let aux_dim = 2usize;
        let x_eff = self.link_ext_design()?;
        let mut a_pairs = Array2::<f64>::zeros((aux_dim, aux_dim));
        let mut d2u = Vec::with_capacity(aux_dim * aux_dim);
        let mut d2w = Vec::with_capacity(aux_dim * aux_dim);
        for i in 0..aux_dim {
            for j in 0..aux_dim {
                a_pairs[[i, j]] = -jets.iter().map(|jet| jet.log_likelihood2[i][j]).sum::<f64>();
                d2u.push(Array1::from_iter(jets.iter().map(|jet| jet.score2[i][j])));
                d2w.push(Array1::from_iter(jets.iter().map(|jet| jet.weight2[i][j])));
            }
        }
        let dw_deta = (0..aux_dim)
            .map(|i| Array1::from_iter(jets.iter().map(|jet| jet.weight_eta[i])))
            .collect();
        Ok(link_ext_pair_objects_from_rows(
            aux_dim, x_eff, a_pairs, d2u, d2w, dw_deta,
        ))
    }
}

/// First partials of the likelihood in the link parameters `θ`, at fixed `β`.
///
/// They give each parameter's fixed-β objects:
///
/// | Field   | Formula |
/// | `a`     | `−∂ℓ/∂θ_j` |
/// | `g`     | `−Xᵀ(∂u/∂θ_j)` |
/// | `B`     | `Xᵀdiag(∂W_obs/∂θ_j)X` |
/// | `ld_s`  | `0`, since no penalty depends on a link parameter |
///
/// `W_obs = W_F − (y−μ)·B` is the observed information, with
/// `B = (h''V − h'²V')/V²`, so for a non-canonical link
/// `∂W_obs/∂θ = ∂W_F/∂θ + (∂μ/∂θ)·B − (y−μ)·∂B/∂θ`.
struct LinkParamPartials {
    log_likelihood: Vec<f64>,
    score: Vec<Array1<f64>>,
    weight: Vec<Array1<f64>>,
}

impl LinkParamPartials {
    fn zeros(aux_dim: usize, nobs: usize) -> Self {
        Self {
            log_likelihood: vec![0.0; aux_dim],
            score: vec![Array1::zeros(nobs); aux_dim],
            weight: vec![Array1::zeros(nobs); aux_dim],
        }
    }

    /// Add binomial row `i`, with response and prior weight `(yi, wi)`, inverse
    /// link jet `jet`, complement `omm = 1 − μ` and `∂jet/∂θ_j` in `partials`.
    fn add_row(
        &mut self,
        i: usize,
        eta: f64,
        (yi, wi): (f64, f64),
        jet: &crate::mixture_link::InverseLinkJet,
        omm: f64,
        partials: &[crate::mixture_link::InverseLinkJet],
    ) -> Result<(), EstimationError> {
        let aux = link_binomial_aux(i, eta, yi, wi, jet.mu, omm)?;
        // A saturated, perfectly predicted row carries zero Fisher weight: the
        // `η → ±∞` limit, where it adds nothing at any order.
        if !(aux.variance > 0.0) {
            return Ok(());
        }
        let (d1, h2) = (jet.d1, jet.d2);
        let variance = aux.variance;
        let var_sq = variance * variance;
        let v_prime = aux.variancemu_scale;
        let numerator = d1 * d1;
        let b_val = (h2 * variance - numerator * v_prime) / var_sq;
        for (j, dj) in partials.iter().enumerate() {
            let (dmu, dd1, dd2) = (dj.mu, dj.d1, dj.d2);
            self.log_likelihood[j] += aux.a1 * dmu;
            self.score[j][i] = aux.a2 * dmu * d1 + aux.a1 * dd1;
            let d_var = v_prime * dmu;
            let dw_fisher = wi * (2.0 * d1 * dd1 * variance - numerator * d_var) / var_sq;
            // `V'' = −2`, so `∂V'/∂θ = −2 ∂μ/∂θ`.
            let db_num = dd2 * variance + h2 * d_var - 2.0 * d1 * dd1 * v_prime
                + 2.0 * numerator * dmu;
            let db_val = (db_num - 2.0 * b_val * d_var * variance) / var_sq;
            self.weight[j][i] = dw_fisher + wi * (dmu * b_val - (yi - jet.mu) * db_val);
        }
        Ok(())
    }

    fn into_coords(self, x: &Array2<f64>) -> Vec<super::reml_outer_engine::HyperCoord> {
        self.log_likelihood
            .into_iter()
            .zip(self.score)
            .zip(self.weight)
            .map(
                |((log_likelihood, score), weight)| super::reml_outer_engine::HyperCoord {
                    a: -log_likelihood,
                    g: -x.t().dot(&score),
                    drift: super::reml_outer_engine::HyperCoordDrift::from_dense(
                        super::assembly::xt_diag_x_dense(x, &weight),
                    ),
                    ld_s: 0.0,
                    // The weights depend on β through η.
                    b_depends_on_beta: true,
                    is_penalty_like: false,
                    firth_g: None,
                    tk_eta_fixed: None,
                    tk_x_fixed: None,
                },
            )
            .collect()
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

impl<'a> RemlState<'a> {
    /// Per-observation link jets carried to second parameter order, for
    /// whichever flexible-link family is active.
    fn build_link_param_jets2(
        &self,
        bundle: &EvalShared,
    ) -> Result<Option<LinkParamJets2>, EstimationError> {
        use crate::mixture_link::{
            beta_logistic_inverse_link_jetwith_param_partials,
            mixture_inverse_link_jetwith_rho_partials, sas_inverse_link_jetwith_param_partials,
        };

        let pirls_result = bundle.pirls_result.as_ref();
        let nobs = pirls_result.final_eta.len();

        if let Some(sas_state) = &self.runtime_sas_link_state {
            let is_beta_logistic = matches!(
                self.config.link_function(),
                gam_problem::LinkFunction::BetaLogistic
            );
            let mut rows = Vec::with_capacity(nobs);
            for i in 0..nobs {
                let eta_i = pirls_result.final_eta[i];
                let jets = if is_beta_logistic {
                    beta_logistic_inverse_link_jetwith_param_partials(
                        eta_i,
                        sas_state.log_delta,
                        sas_state.epsilon,
                    )
                } else {
                    sas_inverse_link_jetwith_param_partials(
                        eta_i,
                        sas_state.epsilon,
                        sas_state.log_delta,
                    )?
                };
                let mu = jets.jet.mu;
                let omm = if is_beta_logistic {
                    crate::mixture_link::beta_logistic_link_complement(
                        eta_i,
                        sas_state.log_delta,
                        sas_state.epsilon,
                        mu,
                    )
                } else {
                    crate::mixture_link::sas_link_complement(
                        eta_i,
                        sas_state.epsilon,
                        sas_state.log_delta,
                        mu,
                    )
                };
                let aux = link_binomial_aux(i, eta_i, self.y[i], self.weights[i], mu, omm)?;
                if !(aux.variance > 0.0) {
                    rows.push(None);
                    continue;
                }
                rows.push(Some(LinkParamJetRow::new(
                    aux,
                    self.y[i],
                    self.weights[i],
                    jets.jet,
                    vec![jets.djet_depsilon, jets.djet_dlog_delta],
                    jets.d2mu_dparams2,
                    jets.d2d1_dparams2,
                    jets.d2d2_dparams2,
                )));
            }
            return Ok(Some(LinkParamJets2 { aux_dim: 2, rows }));
        }

        if let Some(mix_state) = &self.runtime_mixture_link_state {
            let aux_dim = mix_state.rho.len();
            if aux_dim == 0 {
                return Ok(None);
            }
            let mut rows = Vec::with_capacity(nobs);
            for i in 0..nobs {
                let eta_i = pirls_result.final_eta[i];
                let jets = mixture_inverse_link_jetwith_rho_partials(mix_state, eta_i);
                let mu = jets.jet.mu;
                let omm = 1.0 - mu;
                let aux = link_binomial_aux(i, eta_i, self.y[i], self.weights[i], mu, omm)?;
                if !(aux.variance > 0.0) {
                    rows.push(None);
                    continue;
                }
                rows.push(Some(LinkParamJetRow::new(
                    aux,
                    self.y[i],
                    self.weights[i],
                    jets.jet,
                    jets.djet_drho,
                    jets.d2mu_drho2,
                    jets.d2d1_drho2,
                    jets.d2d2_drho2,
                )));
            }
            return Ok(Some(LinkParamJets2 { aux_dim, rows }));
        }

        Ok(None)
    }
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

/// The observed working weight as a function of the link jet.
///
/// `W_obs = w·G(μ, h₁, h₂)` with
///
/// ```text
///   G = h₁²/V − (y−μ)·B,     B = (h₂V − h₁²V')/V²
/// ```
///
/// and, for the binomial, `V = μ(1−μ)`, `V' = 1−2μ`, `V'' = −2`, `V''' = 0`.
/// Every parameter derivative of the weight — first, second, and the mixed
/// `∂²/∂θ∂η` the drift derivative needs — is a contraction of this gradient
/// and Hessian with the link jet's own derivatives, so the three consumers
/// cannot drift apart.
struct ObservedWeightJet {
    /// `∂G/∂(μ, h₁, h₂)`.
    g: [f64; 3],
    /// `∂²G/∂(μ, h₁, h₂)²`.
    h: [[f64; 3]; 3],
}

impl ObservedWeightJet {
    fn new(yi: f64, mu: f64, h1: f64, h2: f64, variance: f64, v_prime: f64) -> Self {
        let v = variance;
        let vp = v_prime;
        let vpp = -2.0_f64;
        let v2 = v * v;
        let v3 = v2 * v;
        let v4 = v2 * v2;
        let resid = yi - mu;

        // P = h₁²/V.
        let p_m = -h1 * h1 * vp / v2;
        let p_1 = 2.0 * h1 / v;
        let p_mm = -h1 * h1 * (vpp / v2 - 2.0 * vp * vp / v3);
        let p_m1 = -2.0 * h1 * vp / v2;
        let p_11 = 2.0 / v;

        // N = h₂V − h₁²V',  B = N/V².
        let n = h2 * v - h1 * h1 * vp;
        let n_m = h2 * vp - h1 * h1 * vpp;
        let n_mm = h2 * vpp; // V''' = 0
        let b = n / v2;
        let b_m = n_m / v2 - 2.0 * n * vp / v3;
        let b_1 = -2.0 * h1 * vp / v2;
        let b_2 = 1.0 / v;
        let b_mm = n_mm / v2 - 4.0 * n_m * vp / v3 - 2.0 * n * vpp / v3 + 6.0 * n * vp * vp / v4;
        let b_m1 = -2.0 * h1 * (vpp / v2 - 2.0 * vp * vp / v3);
        let b_m2 = -vp / v2;
        let b_11 = -2.0 * vp / v2;

        // G = P − (y−μ)B, so ∂G/∂x = P_x − r B_x + [x=μ] B and
        // ∂²G/∂x∂z = P_xz − r B_xz + [x=μ] B_z + [z=μ] B_x.
        let g = [p_m + b - resid * b_m, p_1 - resid * b_1, -resid * b_2];
        let g_mm = p_mm + 2.0 * b_m - resid * b_mm;
        let g_m1 = p_m1 + b_1 - resid * b_m1;
        let g_m2 = b_2 - resid * b_m2;
        let g_11 = p_11 - resid * b_11;
        let h = [
            [g_mm, g_m1, g_m2],
            [g_m1, g_11, 0.0],
            [g_m2, 0.0, 0.0],
        ];
        Self { g, h }
    }
}

#[inline]
fn dot3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn quad3(h: &[[f64; 3]; 3], a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let mut out = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            out += h[i][j] * a[i] * b[j];
        }
    }
    out
}

/// One observation's link-parameter jet, carried to second parameter order.
struct LinkParamJetRow {
    aux: LinkBinomialAux,
    wi: f64,
    jet: crate::mixture_link::InverseLinkJet,
    djet: Vec<crate::mixture_link::InverseLinkJet>,
    d2mu: Array2<f64>,
    d2d1: Array2<f64>,
    d2d2: Array2<f64>,
    weight_jet: ObservedWeightJet,
}

/// The three per-observation second-order link-parameter quantities.
struct LinkParamSecondOrder {
    /// `∂²ℓ_n/∂θ_i∂θ_j` at fixed `η` (prior weight already folded in).
    log_likelihood: f64,
    /// `∂²u_n/∂θ_i∂θ_j`.
    score: f64,
    /// `∂²W_obs,n/∂θ_i∂θ_j`.
    weight: f64,
}

impl LinkParamJetRow {
    fn new(
        aux: LinkBinomialAux,
        yi: f64,
        wi: f64,
        jet: crate::mixture_link::InverseLinkJet,
        djet: Vec<crate::mixture_link::InverseLinkJet>,
        d2mu: Array2<f64>,
        d2d1: Array2<f64>,
        d2d2: Array2<f64>,
    ) -> Self {
        let weight_jet = ObservedWeightJet::new(
            yi,
            jet.mu,
            jet.d1,
            jet.d2,
            aux.variance,
            aux.variancemu_scale,
        );
        Self {
            aux,
            wi,
            jet,
            djet,
            d2mu,
            d2d1,
            d2d2,
            weight_jet,
        }
    }

    /// `∂(μ, h₁, h₂)/∂θ_i`.
    #[inline]
    fn p(&self, i: usize) -> [f64; 3] {
        [self.djet[i].mu, self.djet[i].d1, self.djet[i].d2]
    }

    /// `∂²(μ, h₁, h₂)/∂θ_i∂θ_j`.
    #[inline]
    fn p_pair(&self, i: usize, j: usize) -> [f64; 3] {
        [self.d2mu[[i, j]], self.d2d1[[i, j]], self.d2d2[[i, j]]]
    }

    /// `∂²(μ, h₁, h₂)/∂θ_i∂η` — one more `η` derivative of `p(i)`.
    #[inline]
    fn p_eta(&self, i: usize) -> [f64; 3] {
        [self.djet[i].d1, self.djet[i].d2, self.djet[i].d3]
    }

    /// `∂(μ, h₁, h₂)/∂η`.
    #[inline]
    fn q(&self) -> [f64; 3] {
        [self.jet.d1, self.jet.d2, self.jet.d3]
    }

    /// Second parameter derivatives of the likelihood, the score and the
    /// observed working weight.
    fn second_order(&self, i: usize, j: usize) -> LinkParamSecondOrder {
        let p_i = self.p(i);
        let p_j = self.p(j);
        let p_ij = self.p_pair(i, j);
        let h1 = self.jet.d1;

        // ℓ as a function of μ alone at fixed η.
        let log_likelihood = self.aux.a2 * p_i[0] * p_j[0] + self.aux.a1 * p_ij[0];

        // u = (dℓ/dμ)·h₁.
        let score = self.aux.a3 * p_i[0] * p_j[0] * h1
            + self.aux.a2 * p_ij[0] * h1
            + self.aux.a2 * p_i[0] * p_j[1]
            + self.aux.a2 * p_j[0] * p_i[1]
            + self.aux.a1 * p_ij[1];

        let weight = self.wi
            * (quad3(&self.weight_jet.h, &p_i, &p_j) + dot3(&self.weight_jet.g, &p_ij));

        LinkParamSecondOrder {
            log_likelihood,
            score,
            weight,
        }
    }

    /// `∂²W_obs/∂θ_i∂η` — the ingredient of `D_β B_i[δ]`, since `W_obs`
    /// depends on `β` only through `η = Xβ`.
    fn weight_eta_mixed(&self, i: usize) -> f64 {
        let p_i = self.p(i);
        let q = self.q();
        let p_i_eta = self.p_eta(i);
        self.wi * (quad3(&self.weight_jet.h, &q, &p_i) + dot3(&self.weight_jet.g, &p_i_eta))
    }
}

struct LinkParamJets2 {
    aux_dim: usize,
    /// `None` for a saturated, perfectly-predicted row (zero Fisher weight).
    rows: Vec<Option<LinkParamJetRow>>,
}

#[cfg(test)]
mod tests {
    use super::super::reml_outer_engine::HyperOperator;
    use super::*;
    use std::sync::Arc;

    /// `TauBetaDriftDerivOperator` over an implicit `X_τ` equals the same operator
    /// over the materialized derivative (#2735). The term spans global columns
    /// 1..4 of 5.
    #[test]
    pub(crate) fn tau_beta_drift_deriv_operator_multiplies_implicit_terms_like_their_dense_rows_2735()
    {
        use gam_terms::basis::ImplicitDesignPsiDerivative;

        let n = 6usize;
        let n_knots = 3usize;
        let n_axes = 2usize;
        let p_full = 5usize;
        let pairs = n * n_knots;
        let implicit = HyperDesignDerivative::from_implicit(
            Arc::new(ImplicitDesignPsiDerivative::new(
                Array1::from_shape_fn(pairs, |k| 0.45 + 0.25 * (k as f64 * 0.8).cos()),
                Array1::from_shape_fn(pairs, |k| (k as f64 * 0.57).sin()),
                Array1::zeros(pairs),
                Array2::from_shape_fn((pairs, n_axes), |(k, a)| {
                    0.25 + ((3 * k + a) as f64 * 0.33).cos()
                }),
                None,
                None,
                n,
                n_knots,
                0,
                n_axes,
            )),
            crate::estimate::reml::ImplicitDerivLevel::First(1),
            1..4,
            p_full,
        );
        let x_design = Arc::new(DesignMatrix::Dense(
            gam_linalg::matrix::DenseDesignMatrix::from(Array2::from_shape_fn(
                (n, p_full),
                |(i, j)| ((i * p_full + j) as f64 * 0.47).sin(),
            )),
        ));
        let make = |x_tau: HyperDesignDerivative| TauBetaDriftDerivOperator {
            x_tau: Arc::new(x_tau),
            x_design: Arc::clone(&x_design),
            c_x_u: Array1::from_shape_fn(n, |i| 0.2 * (i as f64 * 0.9).cos()),
            c_x_tau_u_plus_d_cross: Array1::from_shape_fn(n, |i| 0.1 + 0.05 * i as f64),
            p: p_full,
        };
        let from_dense = make(HyperDesignDerivative::from(implicit.materialize()));
        let from_implicit = make(implicit);
        for probe in 0..p_full {
            let v = Array1::from_shape_fn(p_full, |j| ((probe * p_full + j) as f64 * 0.53).sin());
            let got = from_implicit.mul_vec(&v);
            let want = from_dense.mul_vec(&v);
            let scale = want.iter().fold(1.0_f64, |acc, value| acc.max(value.abs()));
            // Both sides accumulate a few hundred rounded products.
            let band = 1.0e3 * f64::EPSILON * scale;
            for j in 0..p_full {
                assert!(
                    (got[j] - want[j]).abs() <= band,
                    "probe {probe} component {j}: implicit {:.15e} vs dense {:.15e}",
                    got[j],
                    want[j]
                );
            }
        }
    }

}

/// #2665 — the per-observation second-order link-parameter chain rule.
///
/// These sit below the block-level finite-difference gate
/// (`estimate::link_ext_hessian_2665_tests`) and localize a failure: if the
/// block gate is red and these are green, the defect is in the assembly, not
/// in the derivatives. Each second derivative is differenced against the
/// analytic FIRST derivative rather than against the raw value, and the first
/// derivative is itself pinned to the expressions the shipping coord builders
/// compute inline.
#[cfg(test)]
mod link_param_second_order_tests {
    use super::*;

    /// The first-order per-observation quantities the coord builders install.
    ///
    /// Test-only, and it lives here rather than beside the second-order terms
    /// because production reads the first-order quantities off the coords the
    /// builders already install. Its purpose is to give the second-order terms
    /// a first derivative to be differenced against — one pinned, by
    /// `first_order_helper_matches_the_shipping_coord_builder_expressions`, to
    /// the expressions that actually ship.
    struct LinkParamFirstOrder {
        /// `∂ℓ_n/∂θ_i` at fixed `η`.
        log_likelihood: f64,
        /// `∂u_n/∂θ_i` with `u_n = ∂ℓ_n/∂η_n`.
        score: f64,
        /// `∂W_obs,n/∂θ_i`.
        weight: f64,
    }

    impl LinkParamJetRow {
        /// The first-order quantities, written as contractions of the same
        /// gradient `second_order` differentiates.
        fn first_order(&self, i: usize) -> LinkParamFirstOrder {
            let p_i = self.p(i);
            LinkParamFirstOrder {
                log_likelihood: self.aux.a1 * p_i[0],
                score: self.aux.a2 * p_i[0] * self.jet.d1 + self.aux.a1 * p_i[1],
                weight: self.wi * dot3(&self.weight_jet.g, &p_i),
            }
        }
    }

    const ETA: f64 = 0.41;
    const YI: f64 = 1.0;
    const WI: f64 = 1.0;
    const EPSILON: f64 = -0.23;
    const LOG_DELTA: f64 = 0.17;

    fn sas_row(eta: f64, epsilon: f64, log_delta: f64) -> LinkParamJetRow {
        let jets = crate::mixture_link::sas_inverse_link_jetwith_param_partials(
            eta, epsilon, log_delta,
        )
        .expect("finite SAS eta");
        let mu = jets.jet.mu;
        let omm = crate::mixture_link::sas_link_complement(eta, epsilon, log_delta, mu);
        let aux = link_binomial_aux(0, eta, YI, WI, mu, omm).expect("representable row");
        LinkParamJetRow::new(
            aux,
            YI,
            WI,
            jets.jet,
            vec![jets.djet_depsilon, jets.djet_dlog_delta],
            jets.d2mu_dparams2,
            jets.d2d1_dparams2,
            jets.d2d2_dparams2,
        )
    }

    /// `first_order` must reproduce, bit for bit in the sense of a 1e-12
    /// relative tolerance, the inline expressions
    /// `build_sas_link_ext_coords` installs on the coords. Without this the
    /// second-order terms could be differencing a helper that agrees with
    /// nothing that ships.
    #[test]
    fn first_order_helper_matches_the_shipping_coord_builder_expressions() {
        let row = sas_row(ETA, EPSILON, LOG_DELTA);
        for j in 0..2 {
            let aux = &row.aux;
            let d1 = row.jet.d1;
            let h2 = row.jet.d2;
            let dmu = row.djet[j].mu;
            let dd1 = row.djet[j].d1;
            let dd2 = row.djet[j].d2;

            // Verbatim from `build_sas_link_ext_coords`.
            let direct_ll = aux.a1 * dmu;
            let du = aux.a2 * dmu * d1 + aux.a1 * dd1;
            let variance = aux.variance;
            let variance_param = aux.variancemu_scale * dmu;
            let numerator = d1 * d1;
            let numerator_param = 2.0 * d1 * dd1;
            let dw_fisher =
                WI * (numerator_param * variance - numerator * variance_param)
                    / (variance * variance);
            let resid = YI - row.jet.mu;
            let v_prime = aux.variancemu_scale;
            let v_dprime = -2.0_f64;
            let b_num = h2 * variance - numerator * v_prime;
            let var_sq = variance * variance;
            let b_val = b_num / var_sq;
            let d_var = v_prime * dmu;
            let d_vprime = v_dprime * dmu;
            let db_num =
                dd2 * variance + h2 * d_var - 2.0 * d1 * dd1 * v_prime - numerator * d_vprime;
            let db_val = (db_num - 2.0 * b_val * d_var * variance) / var_sq;
            let dw = dw_fisher + WI * (dmu * b_val - resid * db_val);

            let got = row.first_order(j);
            for (label, want, have) in [
                ("log_likelihood", direct_ll, got.log_likelihood),
                ("score", du, got.score),
                ("weight", dw, got.weight),
            ] {
                assert!(
                    (want - have).abs() <= 1e-12 * (1.0 + want.abs()),
                    "{label}[{j}]: helper {have:e} vs shipping expression {want:e}"
                );
            }
        }
    }

    /// Every second parameter derivative against a central difference of the
    /// corresponding first derivative.
    #[test]
    fn second_order_terms_match_finite_differences_of_the_first_order_terms() {
        let row = sas_row(ETA, EPSILON, LOG_DELTA);
        let h = 1e-6;
        let shifted = |k: usize, delta: f64| {
            if k == 0 {
                sas_row(ETA, EPSILON + delta, LOG_DELTA)
            } else {
                sas_row(ETA, EPSILON, LOG_DELTA + delta)
            }
        };
        for i in 0..2 {
            for k in 0..2 {
                let plus = shifted(k, h).first_order(i);
                let minus = shifted(k, -h).first_order(i);
                let got = row.second_order(i, k);
                for (label, want, have) in [
                    (
                        "log_likelihood",
                        (plus.log_likelihood - minus.log_likelihood) / (2.0 * h),
                        got.log_likelihood,
                    ),
                    ("score", (plus.score - minus.score) / (2.0 * h), got.score),
                    (
                        "weight",
                        (plus.weight - minus.weight) / (2.0 * h),
                        got.weight,
                    ),
                ] {
                    assert!(
                        (want - have).abs() <= 1e-5 * (1.0 + want.abs()),
                        "d2 {label}/d th{i} d th{k}: analytic {have:e} vs FD {want:e}"
                    );
                }
            }
        }
    }

    /// The mixed `∂²W_obs/∂θ_i∂η` that `D_β B_i[·]` is built from.
    #[test]
    fn weight_eta_mixed_matches_a_finite_difference_in_eta() {
        let row = sas_row(ETA, EPSILON, LOG_DELTA);
        let h = 1e-6;
        for i in 0..2 {
            let plus = sas_row(ETA + h, EPSILON, LOG_DELTA).first_order(i).weight;
            let minus = sas_row(ETA - h, EPSILON, LOG_DELTA).first_order(i).weight;
            let want = (plus - minus) / (2.0 * h);
            let have = row.weight_eta_mixed(i);
            assert!(
                (want - have).abs() <= 1e-5 * (1.0 + want.abs()),
                "d2 W/d th{i} d eta: analytic {have:e} vs FD {want:e}"
            );
        }
    }
}
