//! The λ→∞ limit of the REML/LAML criterion, built analytically (#2348 Inc 5;
//! LAML extension per #2349 rounds 9–10b).
//!
//! [`RemlState::rail_face_limit`] answers one question exactly: *what is this
//! fit when the smoothing parameters on a rail face are literally infinite?*
//! It does not evaluate the criterion at a huge finite λ — at ρ ≈ 30 the
//! logdet pair `½log|H| − ½log|S_λ|₊` is cancelling `r_F·log λ ≈ 400` against
//! itself and its ρ-derivative is instrument noise. Instead it forms the limit
//! objects directly:
//!
//! * the **limit fit** — the model restricted to `N = ⋂_{j∈F} null(S_j)`,
//!   solved with the surviving penalties. This is the λ=∞ model, and its
//!   criterion value is `V_∞` (the divergent `log|QᵀS_FQ|` cancels exactly
//!   between the two logdets, so the limit is finite);
//! * the **limit score** `g_c = ∇ℓ(β̂_∞) − S_Rβ̂_∞`, the Lagrange force the
//!   constraint carries, computed from `O(1)` quantities rather than read off
//!   a `λ⁻¹`-scale coefficient tail;
//! * the **first-order form** `C` on the released subspace, whose positive
//!   definiteness is the whole face certificate (see
//!   [`crate::rho_optimizer::rail_face`] for both derivations and what
//!   `C ≻ 0` proves).
//!
//! # Scope: two closed forms, one dispatch
//!
//! *Profiled-Gaussian REML* (identity link, dense design): the working weights
//! do not move with `β̂`, the limit fit is a linear solve, and
//! `C = Schur_Z(K) − Schur_Z(S_R) − g_Qg_Qᵀ/φ̂`.
//!
//! *Fixed-unit-dispersion LAML* (binomial, poisson; dense design): the working
//! weights move with `β̂`, so the Laplace logdet contributes the symmetric
//! rank-2 drift term `g_Q d_Qᵀ + d_Q g_Qᵀ` with `d = ½Xᵀ(c ⊙ a)` built from
//! the limit fit's own third-derivative array and leverage. The limit fit is
//! an ordinary P-IRLS solve of the null-space-restricted model, run by the
//! same inner engine as every other fit, so the closed form expands exactly
//! the criterion production minimizes.
//!
//! Everything else declines, TYPED: `OutsideClosedForm` says this fit's
//! criterion is not one the forms model (a future form may still apply), while
//! `FaceUnavailable` is a statement about the face that no other form rescues.
//! Either way the caller keeps whatever authority it already had.

use super::*;
use crate::rho_optimizer::rail_face::{
    LamlFaceParts, RailFaceLimitOutcome, face_release_bases, gaussian_rail_face_limit,
    laml_rail_face_limit, released_rank, split_face_penalties,
};
use crate::rho_optimizer::zero_smoothing_face::{
    ZeroSmoothingFaceOutcome, gaussian_zero_smoothing_face,
};

impl RemlState<'_> {
    /// Build the analytic λ→∞ limit data for the rail face `face` (ρ-block
    /// indices), at the smoothing parameters `rho`.
    ///
    /// This is the gate; the algebra lives in
    /// [`crate::rho_optimizer::rail_face`], which any caller holding the same
    /// parts can use directly. A decline is never an error, and it is TYPED
    /// (see the module doc).
    pub(crate) fn rail_face_limit(
        &self,
        rho: &Array1<f64>,
        face: &[usize],
    ) -> Result<RailFaceLimitOutcome, EstimationError> {
        // Scope clauses shared by BOTH closed forms: each names a criterion
        // term (or a geometry) neither form models.
        let outside = if self.linear_constraints.is_some()
            || self.coefficient_lower_bounds.is_some()
        {
            Some("the fit carries coefficient constraints, so the limit is a constrained optimum")
        } else if self.runtime_mixture_link_state.is_some() || self.runtime_beta_logistic_state.is_some()
        {
            Some(
                "the link carries runtime state, so the criterion is not one the closed forms model",
            )
        } else if !self
            .rho_prior
            .upper_tail_gradient_vanishes_everywhere(rho.len())
        {
            // Not `matches!(prior, Flat)`: `Gamma(1, 0)` is the same flat
            // coordinate spelled differently, and an `Independent` prior can be
            // flat on the face and configured elsewhere. The question is the
            // one the λ=∞ law actually asks — does the prior's gradient survive
            // into the tail — and `RhoPrior` carries the answer (#2450/#2427).
            Some(
                "the rho-prior's gradient survives into the lambda -> infinity tail, so this \
                 criterion has no lambda = infinity face for the closed form to describe",
            )
        } else if !matches!(self.x, DesignMatrix::Dense(_)) {
            Some("the design is not dense")
        } else {
            None
        };
        if let Some(reason) = outside {
            return Ok(RailFaceLimitOutcome::OutsideClosedForm {
                reason: reason.to_string(),
            });
        }
        let design = self
            .x
            .try_to_dense_by_chunks("rail face limit")
            .map_err(EstimationError::RemlOptimizationFailed)?;
        if design.ncols() != self.p {
            return Ok(RailFaceLimitOutcome::OutsideClosedForm {
                reason: format!(
                    "the densified design has {} columns against a coefficient layout of {}",
                    design.ncols(),
                    self.p
                ),
            });
        }

        if reml_is_gaussian_identity(&self.config.likelihood) {
            // The builder wants the response already net of any offset.
            let mut response = self.y.to_owned();
            if self.offset.len() == response.len() {
                response -= &self.offset;
            }
            return Ok(gaussian_rail_face_limit(
                design.view(),
                response.view(),
                self.weights,
                self.canonical_penalties.as_slice(),
                rho,
                face,
            ));
        }

        // ── the LAML closed form ────────────────────────────────────────
        // Restricted to families whose dispersion is exactly 1, so the
        // criterion is `−ℓ + ½β̂ᵀSβ̂ + ½log|H| − ½log|S|₊` with `−ℓ` and `H`
        // in the same units and no profiled/estimated scale anywhere.
        if !matches!(
            self.config.likelihood.spec.response,
            ResponseFamily::Binomial | ResponseFamily::Poisson
        ) {
            return Ok(RailFaceLimitOutcome::OutsideClosedForm {
                reason: "the LAML closed form is derived for fixed-unit-dispersion families \
                         (binomial, poisson); this family's dispersion enters the criterion \
                         through terms the form does not carry"
                    .to_string(),
            });
        }
        if self.config.firth_bias_reduction {
            return Ok(RailFaceLimitOutcome::OutsideClosedForm {
                reason: "the Jeffreys/Firth term is armed: the criterion carries a logdet \
                         prior this closed form does not model"
                    .to_string(),
            });
        }
        if self.block_correction_latched() {
            return Ok(RailFaceLimitOutcome::OutsideClosedForm {
                reason: "the criterion carries the block quadrature correction, whose lambda -> \
                         infinity limit and slope this closed form does not model"
                    .to_string(),
            });
        }
        self.laml_rail_face_limit_via_limit_fit(&design, rho, face)
    }

    /// Build the analytic λ→0 (zero-smoothing) face law for `face` (ρ-block
    /// indices) at `rho`: the exact slopes `c′_j = ∂V/∂λ_j` at `λ_face = 0`
    /// (see [`crate::rho_optimizer::zero_smoothing_face`]).
    ///
    /// Profiled-Gaussian REML only; every other criterion declines TYPED. The
    /// ρ-prior must be exactly linear in `λ` on each face coordinate, which is
    /// the only way it can leave a finite slope at `λ = 0`.
    pub(crate) fn zero_smoothing_face(
        &self,
        rho: &Array1<f64>,
        face: &[usize],
    ) -> Result<ZeroSmoothingFaceOutcome, EstimationError> {
        let outside = if self.linear_constraints.is_some()
            || self.coefficient_lower_bounds.is_some()
        {
            Some("the fit carries coefficient constraints, so the limit is a constrained optimum")
        } else if self.runtime_mixture_link_state.is_some() || self.runtime_beta_logistic_state.is_some()
        {
            Some(
                "the link carries runtime state, so the criterion is not one the closed form models",
            )
        } else if !reml_is_gaussian_identity(&self.config.likelihood) {
            Some(
                "the zero-smoothing closed form is derived for profiled-Gaussian REML; this \
                 family's criterion carries terms the form does not",
            )
        } else if !matches!(self.x, DesignMatrix::Dense(_)) {
            Some("the design is not dense")
        } else {
            None
        };
        if let Some(reason) = outside {
            return Ok(ZeroSmoothingFaceOutcome::OutsideClosedForm {
                reason: reason.to_string(),
            });
        }
        let mut prior_rates = Vec::with_capacity(face.len());
        for &coordinate in face.iter() {
            match self.rho_prior.lower_tail_linear_rate(coordinate) {
                Some(rate) => prior_rates.push(rate),
                None => {
                    return Ok(ZeroSmoothingFaceOutcome::OutsideClosedForm {
                        reason: format!(
                            "the rho-prior on coordinate {coordinate} is not linear in lambda, so \
                             its gradient does not vanish into the lambda -> 0 tail and there is \
                             no zero-smoothing face for the closed form to describe"
                        ),
                    });
                }
            }
        }
        let design = self
            .x
            .try_to_dense_by_chunks("zero-smoothing face")
            .map_err(EstimationError::RemlOptimizationFailed)?;
        if design.ncols() != self.p {
            return Ok(ZeroSmoothingFaceOutcome::OutsideClosedForm {
                reason: format!(
                    "the densified design has {} columns against a coefficient layout of {}",
                    design.ncols(),
                    self.p
                ),
            });
        }
        let mut response = self.y.to_owned();
        if self.offset.len() == response.len() {
            response -= &self.offset;
        }
        Ok(gaussian_zero_smoothing_face(
            design.view(),
            response.view(),
            self.weights,
            self.canonical_penalties.as_slice(),
            rho,
            face,
            &prior_rates,
        ))
    }

    /// Solve the λ=∞ limit model — the fit restricted to the face's common
    /// null space with the surviving penalties, through the SAME inner engine
    /// as every production fit — and hand its converged row bundle to the
    /// LAML face form.
    fn laml_rail_face_limit_via_limit_fit(
        &self,
        design: &Array2<f64>,
        rho: &Array1<f64>,
        face: &[usize],
    ) -> Result<RailFaceLimitOutcome, EstimationError> {
        let split =
            match split_face_penalties(self.canonical_penalties.as_slice(), rho, face, self.p) {
                Ok(split) => split,
                Err(outcome) => return Ok(outcome),
            };
        let bases = match face_release_bases(&split.s_face_unit) {
            Ok(bases) => bases,
            Err(outcome) => return Ok(outcome),
        };
        let pinned = bases.z_basis.ncols();
        if pinned == 0 {
            return Ok(RailFaceLimitOutcome::FaceUnavailable {
                reason:
                    "the face releases every direction: the lambda=infinity limit model is empty"
                        .to_string(),
            });
        }

        // The limit model's penalties: `ZᵀS_jZ` for each survivor at its own
        // λ. A survivor whose penalty vanishes on the null space constrains
        // only released directions and drops out of the limit model.
        let reduced_design = design.dot(&bases.z_basis);
        let mut reduced_specs = Vec::new();
        let mut reduced_null_dims = Vec::new();
        let mut reduced_rho = Vec::new();
        for (j, penalty) in self.canonical_penalties.iter().enumerate() {
            if split.face_sorted.contains(&j) {
                continue;
            }
            let mut full = Array2::<f64>::zeros((self.p, self.p));
            let cols = penalty.col_range.clone();
            for (li, gi) in cols.clone().enumerate() {
                for (lj, gj) in cols.clone().enumerate() {
                    full[[gi, gj]] += penalty.local[[li, lj]];
                }
            }
            let reduced = bases.z_basis.t().dot(&full).dot(&bases.z_basis);
            let rank = match released_rank(&reduced) {
                Ok(rank) => rank,
                Err(reason) => return Ok(RailFaceLimitOutcome::FaceUnavailable { reason }),
            };
            if rank == 0 {
                continue;
            }
            reduced_specs.push(crate::estimate::PenaltySpec::Dense(reduced));
            reduced_null_dims.push(pinned - rank);
            reduced_rho.push(rho[j]);
        }
        let (reduced_penalties, _) = gam_terms::construction::canonicalize_penalty_specs(
            &reduced_specs,
            &reduced_null_dims,
            pinned,
            "laml rail-face limit fit",
        )?;
        if reduced_penalties.len() != reduced_rho.len() {
            // We filtered rank-0 blocks ourselves, so canonicalization must
            // keep every spec; a drop here means the two rank scans disagree
            // and the reduced ρ vector would be misaligned.
            return Ok(RailFaceLimitOutcome::FaceUnavailable {
                reason: "reduced-penalty canonicalization dropped a block the rank scan kept"
                    .to_string(),
            });
        }

        let mut pirls_config = self.config.as_pirls_config();
        pirls_config.link_kind = self.runtime_inverse_link();
        let problem = crate::pirls::PirlsProblem {
            x: reduced_design,
            offset: self.offset.view(),
            y: self.y,
            priorweights: self.weights,
            gaussian_fixed_cache: None,
            glm_first_step_gram: None,
        };
        let penalty = crate::pirls::PenaltyConfig {
            canonical_penalties: &reduced_penalties,
            reparam_invariant: None,
            p: pinned,
            coefficient_lower_bounds: None,
            linear_constraints_original: None,
        };
        let reduced_rho = Array1::from(reduced_rho);
        let rho_view = gam_problem::LogSmoothingParamsView::new(reduced_rho.view())?;
        let limit_fit = match crate::pirls::fit_model_for_fixed_rho(
            rho_view,
            problem,
            penalty,
            &pirls_config,
            None,
        ) {
            Ok((result, _working)) => result,
            Err(err) => {
                // The λ=∞ model failing to solve is a statement about the
                // face (LIMIT_INNER_DIVERGED in the design's taxonomy), not
                // an error in the caller's fit: decline and leave the
                // measured-tail path its authority.
                return Ok(RailFaceLimitOutcome::FaceUnavailable {
                    reason: format!("the lambda=infinity limit fit did not solve: {err}"),
                });
            }
        };
        if !matches!(limit_fit.status, crate::pirls::PirlsStatus::Converged) {
            return Ok(RailFaceLimitOutcome::FaceUnavailable {
                reason: format!(
                    "the lambda=infinity limit fit did not converge: {:?}",
                    limit_fit.status
                ),
            });
        }
        // Both honest labels are inside the form. `ObservedExact` is the
        // exact Laplace curvature; `ExpectedInformationSurrogate` on these
        // families means either a canonical link (Observed ≡ Fisher, so the
        // "surrogate" IS exact) or a by-design Fisher family — and in every
        // case the criterion's `½log|H|` and this row bundle come from the
        // SAME exported state, so the form expands the criterion as shipped.
        // Only an indefinite observed Hessian is a real refusal: its logdet
        // is not trustworthy by the exporter's own diagnosis.
        if let crate::pirls::ExportedLaplaceCurvature::InvalidObservedCurvature { .. } =
            limit_fit.exported_laplace_curvature
        {
            return Ok(RailFaceLimitOutcome::FaceUnavailable {
                reason: format!(
                    "the limit fit's observed curvature is invalid ({:?}); its Laplace \
                     logdet is not trustworthy",
                    limit_fit.exported_laplace_curvature
                ),
            });
        }

        // Reduced coefficients back to the reduced-original basis, then to
        // the model basis: `β̂_∞ = Z · (Qs · β_transformed)`.
        let alpha = limit_fit
            .reparam_result
            .qs
            .dot(limit_fit.beta_transformed.as_ref());
        let limit_beta = bases.z_basis.dot(&alpha);
        // `∇ℓ = XᵀW_s(z − η)`: the score-side identity, on the limit fit's
        // own converged rows. Row order is the design's, so these arrays are
        // valid against the FULL design too — the reduced model differs only
        // in its coefficient basis.
        let n = design.nrows();
        let mut score_residuals = Array1::<f64>::zeros(n);
        for i in 0..n {
            score_residuals[i] = limit_fit.solveweights[i]
                * (limit_fit.solveworking_response[i] - limit_fit.final_eta[i]);
        }
        Ok(laml_rail_face_limit(
            design.view(),
            self.canonical_penalties.as_slice(),
            rho,
            face,
            LamlFaceParts {
                limit_beta,
                working_weights: limit_fit.finalweights.view(),
                score_residuals: score_residuals.view(),
                weight_eta_derivatives: limit_fit.solve_c_array.view(),
                convergence_tolerance: pirls_config.convergence_tolerance,
            },
        ))
    }
}

#[cfg(test)]
mod rail_face_limit_tests {
    use super::*;
    use crate::rho_optimizer::OuterEvalOrder;
    use crate::rho_optimizer::rail_face::{
        FaceCoordinateKind, RailFaceLimit, RailFaceProof, RailFaceVerdict, certify_rail_face,
    };

    /// A response on the columns `1, t, t², t³`.
    struct Cubic {
        x: Array2<f64>,
        y: Array1<f64>,
        ones: Array1<f64>,
        config: RemlConfig,
    }

    /// Too little curvature to pay for the directions that would follow it.
    const FLAT: f64 = 0.004;

    fn config(response: ResponseFamily, link: StandardLink, jeffreys: bool) -> RemlConfig {
        let family = LikelihoodSpec::new(response, InverseLink::Standard(link));
        RemlConfig::external(GlmLikelihoodSpec::canonical(family), 1e-10, jeffreys)
    }

    fn gaussian_config() -> RemlConfig {
        config(ResponseFamily::Gaussian, StandardLink::Identity, false)
    }

    impl Cubic {
        fn new(n: usize, y: impl FnMut(f64) -> f64, config: RemlConfig) -> Self {
            let x = Array2::from_shape_fn((n, 4), |(i, power)| {
                (i as f64 / (n as f64 - 1.0)).powi(power as i32)
            });
            let y = x.column(1).iter().copied().map(y).collect();
            Self { x, y, ones: Array1::ones(n), config }
        }

        /// The noise is a fourth difference again and again, which no cubic can follow: what the
        /// bend would gain is the curvature's alone. There is no slope, because the ridge on it
        /// would leave a bias that the bend can take up. `n` is a multiple of five.
        fn gaussian(n: usize, curvature: f64) -> Self {
            let mut noise = [1.0_f64, -4.0, 6.0, -4.0, 1.0].into_iter().cycle();
            let y = |t: f64| {
                0.8 + curvature * t * t + 0.0935 * noise.next().expect("a cycle has no end")
            };
            Self::new(n, y, gaussian_config())
        }

        /// Coins that carry their rounding error on, so that they follow `μ` in every smooth
        /// direction. `μ` crosses a half, where the drift of the weights changes its sign.
        fn binomial(curvature: f64) -> Self {
            let mut carry = 0.0_f64;
            let y = |t: f64| {
                carry += 1.0 / (1.0 + (0.9 - 1.8 * t - curvature * t * t).exp());
                let coin = f64::from(u8::from(carry >= 0.5));
                carry -= coin;
                coin
            };
            Self::new(192, y, config(ResponseFamily::Binomial, StandardLink::Logit, false))
        }

        /// The model with these penalties, each with the dimension it leaves free.
        fn state(&self, penalties: Vec<(Array2<f64>, usize)>) -> RemlState<'_> {
            let (specs, free): (Vec<_>, Vec<_>) = penalties
                .into_iter()
                .map(|(penalty, free)| (crate::estimate::PenaltySpec::Dense(penalty), free))
                .unzip();
            let (penalties, _) =
                gam_terms::construction::canonicalize_penalty_specs(&specs, &free, 4, "a cubic")
                    .expect("penalties of a cubic");
            let offset = Array1::<f64>::zeros(self.y.len());
            RemlState::newwith_offset(
                self.y.view(),
                self.x.clone(),
                self.ones.view(),
                offset.view(),
                penalties,
                4,
                &self.config,
                Some(free),
                None,
                None,
            )
            .expect("a state")
        }
    }

    const BEND: [f64; 4] = [0.0, 0.0, 1.0, 2.0];
    const SLOPE: [f64; 4] = [0.0, 1.0, 0.0, 0.0];

    fn ridge(weights: [f64; 4]) -> (Array2<f64>, usize) {
        let free = weights.iter().filter(|&&weight| weight == 0.0).count();
        (Array2::from_diag(&Array1::from(weights.to_vec())), free)
    }

    /// One direction within the bend's two.
    fn inside_the_bend() -> (Array2<f64>, usize) {
        (Array2::from_shape_fn((4, 4), |(i, j)| if i.min(j) > 1 { 0.5 } else { 0.0 }), 3)
    }

    /// The face's coordinates at `depth`, the others at one.
    fn point(state: &RemlState<'_>, face: &[usize], depth: f64) -> Array1<f64> {
        Array1::from_shape_fn(state.canonical_penalties.len(), |j| {
            if face.contains(&j) { depth } else { 1.0 }
        })
    }

    fn limit(state: &RemlState<'_>, face: &[usize], depth: f64) -> RailFaceLimit {
        match state.rail_face_limit(&point(state, face, depth), face).expect("a gate, no error") {
            RailFaceLimitOutcome::Available(limit) => *limit,
            other => panic!("{other:?}"),
        }
    }

    fn proof(state: &RemlState<'_>, face: &[usize], depth: f64) -> RailFaceProof {
        match certify_rail_face(&limit(state, face, depth)) {
            RailFaceVerdict::Certified(proof) => proof,
            RailFaceVerdict::Refused { reason } => panic!("{reason}"),
        }
    }

    /// `∂V/∂ρ` on the face.
    fn slopes(state: &RemlState<'_>, face: &[usize], depth: f64) -> Vec<f64> {
        let at = point(state, face, depth);
        let found = state
            .compute_outer_eval_with_order(&at, OuterEvalOrder::ValueAndGradient)
            .expect("the criterion's gradient");
        face.iter().map(|&j| found.gradient[j]).collect()
    }

    fn close(found: f64, wanted: f64, tolerance: f64) -> bool {
        (found - wanted).abs() <= tolerance * wanted.abs()
    }

    /// Towards `λ = ∞` the criterion is `V_∞ + c e^{−ρ}`, and `c` is made of the fit at `λ = ∞`
    /// alone. So it is the same number from every depth, the gradient approaches it by another
    /// `e^{−ρ}`, and the values fall by the gaps it predicts. A soft guard on ρ in the criterion
    /// would grow against it by `e^ρ` (#2902).
    #[test]
    fn the_criterion_falls_to_its_limit_by_the_faces_constant() {
        let (gaussian, binomial) = (Cubic::gaussian(95, FLAT), Cubic::binomial(0.02));
        let one = gaussian.state(vec![ridge(BEND), ridge(SLOPE)]);
        let overlapping = gaussian.state(vec![ridge(BEND), inside_the_bend(), ridge(SLOPE)]);
        let weighted = binomial.state(vec![ridge(BEND)]);
        for (state, face, gradients, [near, far], tolerance) in [
            (&one, &[0][..], &[(10.0_f64, 1e-3), (14.0, 2e-5)][..], [10.0, 14.0], 1e-2),
            (&overlapping, &[0, 1][..], &[(10.0, 1e-3), (14.0, 2e-5)][..], [10.0, 14.0], 1e-2),
            (&weighted, &[0][..], &[(9.0, 5e-3)][..], [9.0, 13.0], 2e-2),
        ] {
            let (shallow, deep) = (proof(state, face, near), proof(state, face, far));
            assert_eq!(shallow.tail_constants, deep.tail_constants);
            let constant = shallow.joint_tail_constant;
            for &(depth, tolerance) in gradients {
                let measured = -depth.exp() * slopes(state, face, depth).iter().sum::<f64>();
                assert!(close(measured, constant, tolerance), "{depth}: {measured}, {constant}");
            }
            let value = |depth| state.compute_cost(&point(state, face, depth)).expect("a value");
            let (fall, gap) = (value(near) - value(far), shallow.value_gap - deep.value_gap);
            assert!(gap > 0.0 && close(fall, gap, tolerance), "{fall}, {gap}");
        }
    }

    /// A face is a subspace and no list of coordinates. The bend as one penalty, or its two halves
    /// railed together, has one constant, one gap and one travel, and the constants of the halves
    /// add up. A penalty within the range of another releases nothing of its own: it has no
    /// constant and is no obstacle, and the joint constant is a sum no more.
    #[test]
    fn a_face_is_its_subspace_and_not_its_coordinates() {
        let data = Cubic::gaussian(95, FLAT);
        let one = proof(&data.state(vec![ridge(BEND), ridge(SLOPE)]), &[0], 10.0);
        let halves = [[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 2.0], SLOPE].map(ridge);
        let halves = data.state(halves.to_vec());
        let two = proof(&halves, &[0, 1], 10.0);
        for (one, two) in [
            (one.joint_tail_constant, two.joint_tail_constant),
            (one.value_gap, two.value_gap),
            (one.estimand_travel, two.estimand_travel),
            (two.joint_tail_constant, two.tail_constants.iter().sum()),
        ] {
            assert!(close(two, one, 1e-9), "{two} against {one}");
        }
        assert_eq!(two.coordinate_kinds, [FaceCoordinateKind::StrictOutward; 2]);
        for (slope, &constant) in slopes(&halves, &[0, 1], 10.0).iter().zip(&two.tail_constants) {
            let measured = -10.0_f64.exp() * slope;
            assert!(close(measured, constant, 5e-3), "{measured} against {constant}");
        }

        let overlapping = data.state(vec![ridge(BEND), inside_the_bend(), ridge(SLOPE)]);
        let inner = proof(&overlapping, &[0, 1], 10.0);
        let kinds = [FaceCoordinateKind::StrictOutward, FaceCoordinateKind::Unidentified];
        assert_eq!(inner.coordinate_kinds, kinds);
        assert_eq!(inner.tail_constants[1], 0.0);
        assert!(!close(inner.tail_constants[0], inner.joint_tail_constant, 1e-3), "{inner:?}");
    }

    /// Directions that the data want are worth more than they cost. Their face is refused, and the
    /// criterion agrees: it still falls inwards.
    #[test]
    fn a_face_that_the_data_want_released_is_refused() {
        let (gaussian, binomial) = (Cubic::gaussian(95, 6.0), Cubic::binomial(5.0));
        for (state, depth) in [
            (gaussian.state(vec![ridge(BEND), ridge(SLOPE)]), 12.0),
            (binomial.state(vec![ridge(BEND)]), 11.0),
        ] {
            match certify_rail_face(&limit(&state, &[0], depth)) {
                RailFaceVerdict::Refused { reason } => {
                    assert!(reason.contains("lowers the criterion"), "{reason}");
                }
                RailFaceVerdict::Certified(proof) => panic!("{proof:?}"),
            }
            assert!(slopes(&state, &[0], depth)[0] > 0.0);
        }
    }

    /// `½ tr(A⁻¹C)` for two released directions: the constant, whether or not the face is optimal.
    fn half_trace(a: &Array2<f64>, c: &Array2<f64>) -> f64 {
        let determinant = a[[0, 0]] * a[[1, 1]] - a[[0, 1]] * a[[1, 0]];
        let trace = a[[1, 1]] * c[[0, 0]] - a[[0, 1]] * c[[1, 0]] - a[[1, 0]] * c[[0, 1]]
            + a[[0, 0]] * c[[1, 1]];
        0.5 * trace / determinant
    }

    /// The profiled scale divides by `n − p + rank Σ S`. The ranks of penalties that overlap add up
    /// to more than that, which moves this constant by half on ten rows. The criterion's gradient
    /// says which rank is right.
    #[test]
    fn the_scale_of_an_overlapping_face_counts_the_joint_rank() {
        let data = Cubic::gaussian(10, 0.5);
        let state = data.state(vec![ridge(BEND), inside_the_bend(), ridge(SLOPE)]);
        let found = limit(&state, &[0, 1], 12.0);
        let released = &found.released_penalties[0] + &found.released_penalties[1];
        let constant = half_trace(&released, &found.first_order_form);
        let measured = -12.0_f64.exp() * slopes(&state, &[0, 1], 12.0).iter().sum::<f64>();
        assert!(close(measured, constant, 1e-3), "{measured} against {constant}");
        assert!(matches!(certify_rail_face(&found), RailFaceVerdict::Refused { .. }));
    }

    /// The weights of a binomial fit move with its coefficients, which adds `g dᵀ + d gᵀ` to the
    /// form. That is as large as the score `g` of the released directions, so a curved truth shows
    /// it: without it the constant misses the gradient by more than three times as much.
    #[test]
    fn the_drift_of_the_weights_is_part_of_the_constant() {
        let data = Cubic::binomial(5.0);
        let state = data.state(vec![ridge(BEND)]);
        // The closed form is the limit of the Laplace criterion, which a search prices until
        // it decides on the block correction at its optimum.
        state.defer_block_correction_admission();
        let found = limit(&state, &[0], 9.0);
        let (form, score) = (&found.first_order_form, &found.released_score);
        let drift = found.released_curvature_drift.as_ref().expect("the weights' drift");
        let still = Array2::from_shape_fn(form.dim(), |(i, j)| {
            form[[i, j]] - score[i] * drift[j] - drift[i] * score[j]
        });
        let measured = -9.0_f64.exp() * slopes(&state, &[0], 9.0)[0];
        let miss = |form: &Array2<f64>| {
            (half_trace(&found.released_penalties[0], form) / measured - 1.0).abs()
        };
        // The constant is close to its own change of sign here, where relative errors grow.
        assert!(miss(form) < 2.5e-2 && miss(&still) > 3.0 * miss(form), "{}", miss(form));
    }

    /// A criterion with a term that the closed forms don't have is declined, and the term named.
    #[test]
    fn a_criterion_without_a_closed_form_is_declined_by_name() {
        let mut gamma = Cubic::gaussian(95, FLAT);
        gamma.y.mapv_inplace(|y| y.abs() + 0.5);
        let mut firth = Cubic::binomial(0.02);
        gamma.config = config(ResponseFamily::Gamma, StandardLink::Log, false);
        firth.config = config(ResponseFamily::Binomial, StandardLink::Logit, true);
        let corrected = Cubic::binomial(0.02);
        let corrected = corrected.state(vec![ridge(BEND)]);
        corrected.block_correction_admission.store(2, std::sync::atomic::Ordering::Relaxed);
        for (state, term) in [
            (&gamma.state(vec![ridge(BEND), ridge(SLOPE)]), "dispersion"),
            (&firth.state(vec![ridge(BEND)]), "Firth"),
            (&corrected, "block quadrature"),
        ] {
            match state.rail_face_limit(&point(state, &[0], 12.0), &[0]).expect("a gate, no error") {
                RailFaceLimitOutcome::OutsideClosedForm { reason } => {
                    assert!(reason.contains(term), "{reason}");
                }
                other => panic!("{term}: {other:?}"),
            }
        }
    }

    // ── the λ → 0 end ───────────────────────────────────────────────────────

    /// Where the other penalties cover the bend, the criterion is smooth in its `λ` down to zero.
    /// The slope there is made of the fit at `λ = 0` alone, and the gradient approaches it by `λ`.
    #[test]
    fn the_criterion_leaves_zero_smoothing_by_the_faces_slope() {
        let data = Cubic::gaussian(95, 6.0);
        let state = data.state(vec![ridge(BEND), ridge([0.0, 1.0, 1.0, 1.0])]);
        for (depth, tolerance) in [(-10.0_f64, 1e-3), (-14.0, 2e-5)] {
            let law = match state.zero_smoothing_face(&point(&state, &[0], depth), &[0]) {
                Ok(ZeroSmoothingFaceOutcome::Available(law)) => law,
                other => panic!("{other:?}"),
            };
            let measured = (-depth).exp() * slopes(&state, &[0], depth)[0];
            assert!(law.slopes[0] > law.slope_bands[0]);
            assert!(close(measured, law.slopes[0], tolerance), "{measured}, {}", law.slopes[0]);
        }
    }

    /// A bend that nothing else covers adds rank, and `V → ∞` at `λ = 0`. A response that the rest
    /// of the model fits exactly takes `V → −∞` there. Neither is a face.
    #[test]
    fn a_barrier_and_an_exact_fit_are_no_faces() {
        let data = Cubic::gaussian(95, 6.0);
        let line = Cubic::new(95, |t| 0.8 + 0.3 * t, gaussian_config());
        for (state, word) in [
            (data.state(vec![ridge(BEND), ridge(SLOPE)]), "barrier"),
            (line.state(vec![ridge(BEND), ridge([0.0, 0.0, 1.0, 1.0])]), "exact"),
        ] {
            match state.zero_smoothing_face(&point(&state, &[0], -12.0), &[0]) {
                Ok(ZeroSmoothingFaceOutcome::FaceUnavailable { reason }) => {
                    assert!(reason.contains(word), "{reason}");
                }
                other => panic!("{word}: {other:?}"),
            }
        }
    }
}
