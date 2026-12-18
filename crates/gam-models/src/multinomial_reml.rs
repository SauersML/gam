//! `MultinomialFamily` — the `CustomFamily` adapter that lifts the inner
//! penalized multinomial-logit driver in [`crate::multinomial`]
//! into the joint exact-Newton outer REML/LAML surface.
//!
//! # Geometry
//!
//! For `K` classes with class `K − 1` as the reference, the parameter space
//! is partitioned into `K − 1` blocks, one per active class:
//!
//! ```text
//!     β = [ β_0 ; β_1 ; … ; β_{K-2} ],     β_a ∈ ℝ^P
//! ```
//!
//! Each block shares the same design matrix `X ∈ ℝ^{N×P}` and the same
//! list of per-smooth-term penalty components `S_t ∈ ℝ^{P×P}` (one `S_t` per
//! smooth term `t`, each embedded at the term's `col_range` within the shared
//! `P`-column coefficient space). Every active class block receives the FULL
//! list, and the outer REML/LAML loop selects an **independent** smoothing
//! parameter `λ_{a,t} = exp(ρ_{a,t})` per `(class a, term t)` — matching
//! mgcv/VGAM per-term smoothing. The full per-class penalty is therefore
//! `Σ_t λ_{a,t} S_t`, and the block-replicated penalty is
//! `I_{K-1} ⊗ (Σ_t λ_{a,t} S_t)`. Pre-summing the terms into one fused `S`
//! scaled by a single `λ_a` per class is exactly the multi-term fusion that
//! over-smooths a rough term while under-smoothing a smooth one (#561), so the
//! per-term list is carried through verbatim. The single-term case (`n_terms =
//! 1`) degenerates to the classic `I_{K-1} ⊗ (λ_a S)` Kronecker form, which a
//! matrix-free Kronecker penalty operator can apply once the outer solve
//! switches to matrix-free penalty application.
//!
//! # Likelihood
//!
//! The per-row log-likelihood, gradient, and dense Fisher / observed-information
//! block all flow through [`MultinomialLogitLikelihood`], which is the canonical
//! softmax-with-implicit-reference implementation. Because the logit is the
//! canonical link of the multinomial family, observed = expected information
//! row-wise, so the same Fisher blocks that drive the inner Newton
//! step also serves the outer Laplace / REML curvature.
//!
//! Stacked-coefficient ordering uses output-major layout
//! `flat[a · P + i] = β[i, a]`, matching [`gam_solve::pirls::dense_block_xtwx`].
//! The joint Hessian is then exactly
//!
//! ```text
//!     H(β) = block( dense_block_xtwx(X, fisher_blocks(η)) )
//!          + diag_a( λ_a · S )
//! ```
//!
//! and its β-dependence is genuine: row weights inside the blocks are
//! `w_n · (δ_ab p_a − p_a p_b)`, so `D_β H` along a direction `d_β`
//! contracts the softmax derivative `∂p_a/∂η_c = p_a (δ_ac − p_c)` against
//! the row of `X d_β`. The directional-derivative kernels below implement
//! this analytically.
//!
//! # Reference-class gauge
//!
//! Fixing `η_{K-1} ≡ 0` removes the softmax invariance under shifting all
//! `η_a` by a common constant. No additional sum-to-zero projection is
//! required at the η level. The cross-block gauge audit invoked by
//! `fit_custom_family_with_rho_prior` still sees `K − 1` block designs that
//! all share the same column span; the canonicaliser assigns ownership
//! deterministically via the per-block `gauge_priority` listed below.

use crate::block_layout::block_count::validate_block_count;
use crate::custom_family::{
    AdditiveBlockJacobian, BlockEffectiveJacobian, BlockWorkingSet, CustomFamily,
    ExactNewtonJointGradientEvaluation, ExactNewtonJointHessianWorkspace, FamilyEvaluation,
    FamilyLinearizationState, GradientAccumulation, JeffreysRotatedFirstDerivative,
    JeffreysThirdInformationDerivative, ParameterBlockSpec, ParameterBlockState, PenaltyMatrix,
};
use crate::vector_response::{
    MultinomialLogitLikelihood, validate_multinomial_simplex,
};
use gam_linalg::faer_ndarray::{fast_ab, fast_atb};
use gam_linalg::matrix::{DenseDesignMatrix, DesignMatrix, SymmetricMatrix};
use gam_math::jet_scalar::JetScalar;
use gam_math::nested_dual::JetField;
use gam_problem::penalty_matrix::kronecker_product;
use gam_problem::{HyperOperator, PseudoLogdetMode};
use gam_solve::pirls::dense_block_xtwx;
use ndarray::{Array1, Array2, Array3, ArrayView2};
use rayon::prelude::*;
use std::sync::Arc;

#[inline]
fn multinomial_stable_shift(eta: &[f64]) -> f64 {
    eta.iter().copied().fold(0.0_f64, f64::max)
}

/// Canonical stable normalization for active logits plus an implicit zero
/// reference logit. Every probability consumer, including prediction and the
/// higher-order Fisher schedule, receives its base state from this function.
/// The returned `(shift, log_centered_denominator)` keeps scalar likelihood
/// lowerings in the same cancellation-free coordinates without repeating the
/// exponential pass.
#[inline(always)]
pub(crate) fn multinomial_logit_probabilities_into(
    eta: &[f64],
    probabilities: &mut [f64],
) -> (f64, f64) {
    assert_eq!(probabilities.len(), eta.len() + 1);
    let shift = multinomial_stable_shift(eta);
    let active_classes = eta.len();
    let reference_mass = (-shift).exp();
    let mut denominator = reference_mass;
    for (axis, &logit) in eta.iter().enumerate() {
        let mass = (logit - shift).exp();
        probabilities[axis] = mass;
        denominator += mass;
    }
    let inverse_denominator = denominator.recip();
    for probability in &mut probabilities[..active_classes] {
        *probability *= inverse_denominator;
    }
    probabilities[active_classes] = reference_mass * inverse_denominator;
    (shift, denominator.ln())
}

/// Production [`gam_math::jet_tower::RowProgram`] for one reference-coded
/// multinomial-logit row.
///
/// Active-class logits are the `M` primaries and class `M` is the implicit
/// reference with logit zero. The generic row NLL is the mechanical tower
/// oracle for the retained normalized-softmax/Fisher lowerings in this module;
/// production parity tests invoke this type directly rather than restating its
/// expression under `cfg(test)`.
#[derive(Clone, Copy, Debug)]
pub struct MultinomialLogitRowProgram<'row> {
    eta: &'row [f64],
    response: &'row [f64],
    weight: f64,
}

impl<'row> MultinomialLogitRowProgram<'row> {

    fn require_row(row: usize) -> Result<(), String> {
        if row != 0 {
            return Err(format!(
                "MultinomialLogitRowProgram holds exactly one row; got row {row}"
            ));
        }
        Ok(())
    }

    /// Stable shift shared by the semantic row expression and its compiled
    /// probability/Fisher schedule. Including the reference logit zero keeps
    /// every exponential argument non-positive.
    #[inline]
    fn stable_shift(&self) -> f64 {
        multinomial_stable_shift(self.eta)
    }

    /// The one semantic row NLL over an arbitrary scalar field. Constants enter
    /// through `constant`, allowing the same body to evaluate plain `f64` and
    /// every fixed Taylor scalar selected by [`gam_math::jet_tower::RowProgram`].
    ///
    /// Centering the response term before adding the reference-class share avoids
    /// the catastrophic `shift - observed_logit` cancellation that a conventional
    /// `shift + log(sum(exp(eta-shift))) - y'eta` spelling suffers in saturated
    /// tails. The identity uses `sum(response) = 1`:
    ///
    /// `NLL/w = log(D) - sum_active y_a(eta_a-shift) + y_ref*shift`.
    fn eval_expression<S: JetField>(&self, primaries: &[S], constant: impl Fn(f64) -> S) -> S {
        assert_eq!(primaries.len(), self.eta.len());
        if self.weight == 0.0 {
            return constant(0.0);
        }
        let shift = self.stable_shift();
        let mut denominator = constant((-shift).exp());
        let mut centered_response = constant(0.0);
        for (axis, primary) in primaries.iter().enumerate() {
            let centered = primary.add(&constant(-shift));
            let exponential_value = centered.value().exp();
            let exponential = centered.compose_unary([
                exponential_value,
                exponential_value,
                exponential_value,
                exponential_value,
                exponential_value,
            ]);
            denominator = denominator.add(&exponential);
            let response = self.response[axis];
            if response != 0.0 {
                centered_response = centered_response.add(&centered.scale(response));
            }
        }
        let denominator_value = denominator.value();
        let reciprocal = 1.0 / denominator_value;
        let log_denominator = denominator.compose_unary([
            denominator_value.ln(),
            reciprocal,
            -reciprocal * reciprocal,
            2.0 * reciprocal * reciprocal * reciprocal,
            -6.0 * reciprocal * reciprocal * reciprocal * reciprocal,
        ]);
        let reference_response = self.response[self.eta.len()];
        let nll = log_denominator.sub(&centered_response);
        let nll = if reference_response == 0.0 {
            nll
        } else {
            nll.add(&constant(reference_response * shift))
        };
        nll.scale(self.weight)
    }

    /// Stable scalar NLL from the exact semantic expression.
    #[inline]
    pub(crate) fn negative_log_likelihood(&self) -> f64 {
        self.eval_expression(self.eta, |value| value)
    }

    /// Compile the semantic normalized-softmax row into probabilities. The
    /// returned shift and centered log-denominator use the same representation as
    /// [`Self::eval_expression`]; no probability clamp or alternate tail policy
    /// exists anywhere in the live likelihood.
    #[inline(always)]
    pub(crate) fn probabilities_into(&self, probabilities: &mut [f64]) -> (f64, f64) {
        assert_eq!(probabilities.len(), self.response.len());
        multinomial_logit_probabilities_into(self.eta, probabilities)
    }

    /// Scalar structure-compiled lowering of [`Self::eval_expression`] from a
    /// normalization already produced for gradient/Hessian channels.
    #[inline]
    fn negative_log_likelihood_from_normalization(
        &self,
        shift: f64,
        log_centered_denominator: f64,
    ) -> f64 {
        if self.weight == 0.0 {
            return 0.0;
        }
        let mut centered_response = 0.0_f64;
        for (axis, &response) in self.response[..self.eta.len()].iter().enumerate() {
            if response != 0.0 {
                centered_response += response * (self.eta[axis] - shift);
            }
        }
        let reference_response = self.response[self.eta.len()];
        let reference_term = if reference_response == 0.0 {
            0.0
        } else {
            reference_response * shift
        };
        self.weight * (log_centered_denominator - centered_response + reference_term)
    }

    /// Structure-compiled value/gradient lowering of the semantic row. The
    /// gradient is the NLL gradient; callers needing the log-likelihood negate
    /// both channels. `inline(always)` so the const-hinted V/G/H shapes see
    /// through to the normalization loops.
    #[inline(always)]
    pub(crate) fn value_gradient_into(
        &self,
        probabilities: &mut [f64],
        gradient: &mut [f64],
    ) -> f64 {
        let active_classes = self.eta.len();
        assert_eq!(gradient.len(), active_classes);
        let (shift, log_centered_denominator) = self.probabilities_into(probabilities);
        for axis in 0..active_classes {
            gradient[axis] = self.weight * (probabilities[axis] - self.response[axis]);
        }
        self.negative_log_likelihood_from_normalization(shift, log_centered_denominator)
    }

    /// Value, gradient and Hessian of the row's negative log likelihood; the Hessian is row-major.
    pub(crate) fn value_gradient_hessian_into(
        &self,
        probabilities: &mut [f64],
        gradient: &mut [f64],
        hessian: &mut [f64],
    ) -> f64 {
        let active_classes = self.eta.len();
        assert_eq!(hessian.len(), active_classes * active_classes);
        let value = self.value_gradient_into(probabilities, gradient);
        for row in 0..active_classes {
            for column in 0..active_classes {
                let factor = if row == column { 1.0 - probabilities[column] } else { -probabilities[column] };
                hessian[row * active_classes + column] = self.weight * (probabilities[row] * factor);
            }
        }
        value
    }

    /// Construct one validated row. `eta` contains the active-class logits and
    /// `response` contains the complete simplex row, including the implicit
    /// reference class in its last slot.
    pub fn new(eta: &'row [f64], response: &'row [f64], weight: f64) -> Result<Self, String> {
        let active_classes = eta.len();
        if active_classes == 0 {
            return Err("MultinomialLogitRowProgram requires at least one active class".into());
        }
        if response.len() != active_classes + 1 {
            return Err(format!(
                "MultinomialLogitRowProgram response length {} must equal active classes + reference = {}",
                response.len(),
                active_classes + 1,
            ));
        }
        if !weight.is_finite() || weight < 0.0 {
            return Err(format!(
                "MultinomialLogitRowProgram weight must be finite and non-negative, got {weight}"
            ));
        }
        if let Some((axis, value)) = eta
            .iter()
            .copied()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
        {
            return Err(format!(
                "MultinomialLogitRowProgram eta[{axis}] must be finite, got {value}"
            ));
        }
        if let Some((class, value)) = response
            .iter()
            .copied()
            .enumerate()
            .find(|(_, value)| !value.is_finite() || *value < 0.0)
        {
            return Err(format!(
                "MultinomialLogitRowProgram response[{class}] must be finite and non-negative, got {value}"
            ));
        }
        let response_mass: f64 = response.iter().sum();
        let simplex_tolerance = 1.0e-10 * (1.0 + response.len() as f64);
        if (response_mass - 1.0).abs() > simplex_tolerance {
            return Err(format!(
                "MultinomialLogitRowProgram response must sum to one, got {response_mass}"
            ));
        }
        Ok(Self {
            eta,
            response,
            weight,
        })
    }
}

impl<const M: usize> gam_math::jet_tower::RowProgram<M> for MultinomialLogitRowProgram<'_> {
    fn n_rows(&self) -> usize {
        1
    }

    fn primaries(&self, row: usize) -> Result<[f64; M], String> {
        Self::require_row(row)?;
        self.eta.try_into().map_err(|_| {
            format!(
                "MultinomialLogitRowProgram has {} active logits but RowProgram dimension is {M}",
                self.eta.len()
            )
        })
    }

    fn eval<S: JetScalar<M>>(&self, row: usize, p: &[S; M]) -> Result<S, String> {
        Self::require_row(row)?;
        if self.eta.len() != M {
            return Err(format!(
                "MultinomialLogitRowProgram has {} active logits but RowProgram dimension is {M}",
                self.eta.len()
            ));
        }
        Ok(self.eval_expression(p, S::constant))
    }
}

/// The derivative of a row's Fisher block `W_ab = w (δ_ab p_a − p_a p_b)` along one, two or three
/// directions of the row's predictor.
///
/// About their means under `p`, directions `u`, `v`, `z` move a class probability by
///
/// ```text
/// D[u] p_a       = p_a u_a
/// D[u, v] p_a    = p_a (u_a v_a − E[uv])
/// D[u, v, z] p_a = p_a (u_a v_a z_a − u_a E[vz] − v_a E[uz] − z_a E[uv] − E[uvz]),
/// ```
///
/// and the product rule gives the block: `w (δ_ab D[all] p_a − Σ_S D[S] p_a · D[all∖S] p_b)`.
struct FisherDerivative {
    directions: usize,
    /// Per class, the reference last: its entry of each direction less the mean.
    centred: Vec<[f64; 3]>,
    /// Per active class, `D[S] p_a`; bit `d` of the index `S` stands for direction `d`.
    moved: Vec<[f64; 8]>,
}

impl FisherDerivative {
    fn new(active_classes: usize, directions: usize) -> Self {
        Self {
            directions,
            centred: vec![[0.0; 3]; active_classes + 1],
            moved: vec![[0.0; 8]; active_classes],
        }
    }

    /// Writes the block, row-major in the active classes. `probability` is asked for every class,
    /// the reference last; `direction(class, d)` only for active classes, since the predictor of
    /// the reference stays at zero.
    fn write(
        &mut self,
        weight: f64,
        probability: impl Fn(usize) -> f64,
        direction: impl Fn(usize, usize) -> f64,
        fisher: &mut [f64],
    ) {
        let active = self.moved.len();
        let entry = |class: usize, d: usize| if class < active { direction(class, d) } else { 0.0 };
        let mut mean = [0.0; 8];
        for class in 0..=active {
            // Pair differences instead of `x − E[x]`: where one probability rounds to one, the
            // subtraction would lose the small complement it stands for.
            for d in 0..self.directions {
                self.centred[class][d] = (0..=active)
                    .map(|other| probability(other) * (entry(class, d) - entry(other, d)))
                    .sum();
            }
            let [u, v, z] = self.centred[class];
            let products = [1.0, u, v, u * v, z, u * z, v * z, u * v * z];
            for (mean, product) in mean.iter_mut().zip(products) {
                *mean += probability(class) * product;
            }
        }
        let [_, _, _, uv, _, uz, vz, uvz] = mean;
        for (class, moved) in self.moved.iter_mut().enumerate() {
            let [u, v, z] = self.centred[class];
            let all = u * v * z - u * vz - v * uz - z * uv - uvz;
            *moved = [1.0, u, v, u * v - uv, z, u * z - uz, v * z - vz, all]
                .map(|relative| probability(class) * relative);
        }
        let all: usize = (1 << self.directions) - 1;
        for a in 0..active {
            for b in 0..=a {
                let products: f64 =
                    (0..=all).map(|s| self.moved[a][s] * self.moved[b][all ^ s]).sum();
                let diagonal = if a == b { self.moved[a][all] } else { 0.0 };
                fisher[a * active + b] = weight * (diagonal - products);
                fisher[b * active + a] = fisher[a * active + b];
            }
        }
    }
}

/// Numerical rank of a symmetric PSD penalty matrix, using the SAME relative
/// zero classification as [`gam_problem::JointPenaltySpec::validate`]
/// (`tol = 100·p·ε·max|eig|`), so the `nullspace_dim` a joint-spec builder
/// declares from this rank always agrees with the spectrum the validator
/// measures. A caller-declared structural nullity cannot be used for that
/// purpose: identifiability-absorbed smooth penalties carry more
/// numerical-zero directions than their structural claim (which is why the
/// family no longer carries one).
pub(crate) fn measured_penalty_rank(s: &Array2<f64>) -> Result<usize, String> {
    Ok(s.nrows() - measured_penalty_nullspace(s)?.ncols())
}

/// An orthonormal basis of the numerical NULL SPACE of a PSD penalty operator —
/// the directions no smoothing parameter reaches, because `S v = 0` implies
/// `(H + S_λ)v = Hv` for every `λ` (#715's derivation, gam#2612).
///
/// This is the same measurement [`measured_penalty_rank`] reports as a count,
/// and the two share one classification rule so a caller that needs the
/// SUBSPACE and a caller that needs its DIMENSION can never disagree about
/// which directions are penalized. The rule is the relative one a PSD Gram
/// admits: an eigenvalue at or below `100·p·ε·λ_max` is zero at the precision
/// its own assembly carries.
///
/// Returns a `p × k` matrix whose columns span `ker(S)`; `k = 0` means every
/// direction is penalized, and `k = p` (the zero operator) means none is.
pub(crate) fn measured_penalty_nullspace(s: &Array2<f64>) -> Result<Array2<f64>, String> {
    // The Jeffreys geometry owns this classification, because the same subspace
    // is what the term's own `Z_J` is built from; asking there keeps one rule
    // for "which directions does this penalty reach" across both crates.
    gam_solve::estimate::reml::jeffreys_subspace::jeffreys_subspace_from_penalty(s.view())
}

/// The directions a symmetric PSD curvature `A` fails to bound: an orthonormal
/// basis of the span of `A`'s eigenvectors whose eigenvalue is below ONE
/// observation-equivalent of curvature (gam#2612).
///
/// One observation contributes at most `O(1)` curvature to a unit-scale
/// direction: a binomial Fisher weight `p(1−p) ≤ ¼`, a Gaussian unit weight `1`.
/// A direction holding less than that is not determined by the model, whether
/// the missing curvature is the likelihood's or the penalty's. The separation
/// certificate asks the same question of the directions no penalty reaches.
///
/// `A` is expected in the reduced (identifiable) coordinates, so the returned
/// columns are too; the caller lifts them through the same identifiable span it
/// reduced with.
pub(crate) fn under_identified_subspace(
    a: &Array2<f64>,
    metric: &Array2<f64>,
) -> Result<Array2<f64>, String> {
    gam_solve::estimate::reml::jeffreys_subspace::under_identified_subspace_in_metric(
        a.view(),
        metric.view(),
    )
}

/// The reference-symmetric metric on the raw joint coefficient space,
/// `M ⊗ I_P` in the class-major layout `θ[a·P + i] = β[i, a]` (gam#2612).
///
/// This is the CLR whitening factor of the softmax gauge — the same `M` the
/// reference-symmetric penalty `M ⊗ S_t` is built from (gam#1587) — and it is
/// what makes a curvature THRESHOLD a statement about the model rather than
/// about which class happens to be the arbitrary baseline. Relabelling classes
/// acts on `θ` by a non-orthogonal contrast change `R`, so `H + S_λ` transforms
/// by congruence and its eigenvalues move; `M ⊗ I_P` transforms the same way, so
/// generalized eigenvalues against it do not. See
/// `under_identified_subspace_in_metric`.
pub(crate) fn centered_class_coefficient_metric(m: usize, k: usize, p: usize) -> Array2<f64> {
    // Scaled by `1/K`, and the scale is DERIVED rather than chosen.
    //
    // Any positive multiple of `M` is equally gauge-covariant, and the multiple
    // moves every generalized eigenvalue — so it decides what the threshold
    // MEANS, and picking it by what makes a fixture pass would be choosing an
    // estimand on a curve. The derivation of one observation-equivalent names
    // the multiple: "one observation contributes at most `O(1)` curvature to a
    // unit-scale direction (a binomial Fisher weight `p(1−p) ≤ ¼`, a Gaussian
    // unit weight `1`)". The softmax's version of that quantity is exact. One
    // observation's Fisher block in the ALR active frame is
    // `W_ab = p_a(δ_ab − p_b)`, which at the most-informative point `p_c = 1/K`
    // is
    //
    // ```text
    //     W_ab = (1/K)(δ_ab − 1/K) = (1/K) · M_ab
    // ```
    //
    // so `M/K` IS one maximally-informative observation's curvature per unit of
    // design, and a generalized eigenvalue against it is literally "how many
    // such observations does this direction hold". That is the constant's own
    // sentence, transported into this family's geometry instead of borrowed from
    // a binomial's.
    let class_metric = centered_class_metric(m, k).mapv(|value| value / k as f64);
    kronecker_product(&class_metric, &Array2::eye(p))
}

/// The reference-symmetric class-space metric `M = I_m − J_m/K` (`m = K−1`
/// active classes, `J` = all-ones), the closed-form CLR whitening factor of
/// the softmax gauge (gam#1587). Symmetric positive-definite with eigenvalues
/// `1` (multiplicity `m−1`) and `1/K` (once).
pub(crate) fn centered_class_metric(m: usize, k: usize) -> Array2<f64> {
    let inv_k = 1.0 / k as f64;
    let mut metric = Array2::<f64>::from_elem((m, m), -inv_k);
    for a in 0..m {
        metric[[a, a]] += 1.0;
    }
    metric
}

/// The multinomial's per-class output-channel declaration, LOCKED to the raw
/// coefficient width.
///
/// [`MultinomialFamily`] materialises its own shared design `X` at construction
/// and every quantity it serves — the per-block working sets, the stacked joint
/// gradient and Hessian, the Jeffreys/Firth information and all of their
/// directional derivatives — is assembled from that captured `X` at the RAW
/// width `P`, with the flat layout `(K−1)·P` ([`MultinomialFamily::beta_flat_dim`])
/// as its single definition. The [`AdditiveBlockJacobian`] wrapped here exists
/// only to tell the identifiability audit WHICH softmax output channel a block
/// drives, so the audit does not mistake the `K−1` copies of the shared `X` for
/// aliases (#363); it is not the source of the family's geometry.
///
/// That distinction is exactly what [`BlockEffectiveJacobian::locks_raw_width_reduction`]
/// exists to express. Without it the canonicaliser took the `#933`
/// gauge-composed reduction path, which is sound only for a family whose
/// geometry is DERIVED from its callback: it column-reduced each class block to
/// a full-rank subset (a rank-deficient shared design — `s(x) + s(z) +
/// te(x, z)`, where the tensor term re-spans its own marginals — reduces to
/// `15` of `19` columns per class) while the family kept assembling at `P = 19`.
/// The two layouts then disagreed at the family's own guard,
///
/// ```text
/// MultinomialFamily joint gradient: 2 block specs carry 30 coefficients but the
/// family's flat layout is 2 classes x 19 columns = 38
/// ```
///
/// and the fit refused every trial point (#2744). Locking the width makes the
/// family's design the ONE layout definition again: the specs, the assemblies
/// and the guard all read `P`. The weak directions the audit finds are handled
/// where every other raw-width family handles them — by the penalty nullspace
/// and the Levenberg-damped / Firth inner solve — not by design surgery the
/// family cannot see.
struct MultinomialClassChannelJacobian {
    inner: AdditiveBlockJacobian,
}

impl MultinomialClassChannelJacobian {

    fn new(inner: AdditiveBlockJacobian) -> Self {
        Self { inner }
    }
}

impl BlockEffectiveJacobian for MultinomialClassChannelJacobian {
    fn effective_jacobian_rows(
        &self,
        state: &FamilyLinearizationState<'_>,
        rows: std::ops::Range<usize>,
    ) -> Result<Array2<f64>, String> {
        self.inner.effective_jacobian_rows(state, rows)
    }

    fn n_outputs(&self) -> usize {
        self.inner.n_outputs()
    }

    fn locks_raw_width_reduction(&self) -> bool {
        true
    }
}

/// Joint-coupled multinomial-logit family with shared design and shared
/// smoothing penalty across active classes.
///
/// # Block layout
///
/// `K − 1` parameter blocks, indexed `a = 0..K-1`, each carrying coefficient
/// vector `β_a ∈ ℝ^P`. Class `K − 1` is the reference (`β_{K-1} ≡ 0`) and
/// does not appear in the block list.
///
/// # Invariants
///
/// * `y_one_hot.dim() == (N, K)`, with `K = total_classes ≥ 2`.
/// * `weights.len() == N`, finite and non-negative.
/// * `design.nrows() == N`, `design.ncols() == P`.
/// * every penalty in `penalties` has shape `(P, P)` (symmetric, PSD).
///
/// All are validated by [`MultinomialFamily::new`].
#[derive(Clone, Debug)]
pub struct MultinomialFamily {
    /// Categorical response matrix `Y ∈ ℝ^{N × K}`. Each row must be a point on
    /// the probability simplex (`y_c ≥ 0`, `Σ_c y_c = 1`): a one-hot indicator
    /// or a label-smoothed probability vector. Rows whose mass departs from 1
    /// are rejected by [`MultinomialFamily::new`] — the softmax residual and
    /// Fisher block are the derivatives of `Σ_c y_c log p_c` only under the
    /// simplex constraint. Column `K − 1` is the reference class.
    pub y_one_hot: Array2<f64>,
    /// Per-row weights `w ∈ ℝ^N`, finite and non-negative.
    pub weights: Array1<f64>,
    /// Total class count `K ≥ 2`. Active classes are `0..K-1`; class
    /// `K − 1` is the reference.
    pub total_classes: usize,
    /// Shared design matrix `X ∈ ℝ^{N × P}`, identical across all active
    /// classes. Carried as `Arc<Array2<f64>>` so the per-block specs and the
    /// family share storage with zero copies.
    pub design: Arc<Array2<f64>>,
    /// Per-smooth-term penalty components, each a `P × P` operator expressed in
    /// block-local form (`PenaltyMatrix::Blockwise` embedding the term's local
    /// `S_t` at its `col_range` within the shared `P`-column coefficient
    /// space). **Every active class block receives this entire list**, so the
    /// outer REML/LAML loop selects an *independent* smoothing parameter per
    /// `(class, term)` — matching mgcv/VGAM per-term smoothing. The full
    /// block-replicated penalty is `I_{K-1} ⊗ (Σ_t λ_{a,t} S_t)`; pre-summing
    /// the terms (one fused λ per class) is exactly the multi-term fusion that
    /// over-smooths one term while under-smoothing another (#561). Carried as
    /// `Arc<Vec<…>>` so per-block specs share storage with zero copies.
    pub penalties: Arc<Vec<PenaltyMatrix>>,
    /// Cached likelihood evaluator. Constructed once with the same row
    /// weights as `weights` and reused across every `evaluate` call.
    likelihood: MultinomialLogitLikelihood,
    /// Whether this family instance contributes the full-span Jeffreys/Firth
    /// correction to the coupled custom-family solve.
    ///
    /// The formula REML entry (`fit_penalized_multinomial_formula`) arms this
    /// CONDITIONALLY (#715/#753): attempt 1 fits with it disarmed (the unbiased
    /// criterion — no Firth shrinkage toward the uniform simplex on interior
    /// data); on separation evidence (failed solve, non-finite or saturated
    /// logits) the fit is re-run once with it armed, because a penalty-null
    /// direction `v` (`Sv = 0`) under softmax saturation has `(H + S_λ)v → 0`
    /// for EVERY ρ — only a proper prior on that quotient-null subspace can
    /// bound it, never a smoothing parameter.
    joint_jeffreys_term_strength: f64,
    /// Warm-start seed `log λ` for the reference-symmetric joint smoothing
    /// penalties (gam#1587). The formula REML driver overrides this from its
    /// `init_lambda` so the joint-penalty outer ρ starts at the same seed the
    /// per-block path used historically; the outer loop then selects the true
    /// optimum. Defaults to `0.0` (`λ = 1`).
    initial_log_lambda: f64,
    /// Optional PER-SPEC warm-start seeds for the joint smoothing penalties,
    /// overriding the shared `initial_log_lambda` (one entry per joint spec, in
    /// the builders' term-major spec order). This is how a caller follows the
    /// outer refusal's "resume by seeding the outer search at rho_checkpoint"
    /// hint for a joint-penalty family — the checkpoint is a PER-SPEC ρ vector
    /// a single shared seed cannot express — and how fixed-ρ diagnostics pin
    /// the joint λs when probing the criterion surface (#2349).
    joint_initial_log_lambdas: Option<Vec<f64>>,
    /// The MEASURED directions the model fails to bound at the smoothing it
    /// selected, as an orthonormal `(K−1)P × m` basis in the raw joint
    /// coefficient order — the span the Jeffreys/Firth term acts on (gam#2612).
    ///
    /// `None` (the default) falls back to `jeffreys_span_aggregate_penalty`,
    /// i.e. `ker(S_λ)`. The formula REML driver sets this from the separation
    /// certificate, which measures it ONCE at the unbiased probe's certified
    /// mode and at the λ that probe selected, so it is constant for the lifetime
    /// of the armed refit — the constancy every `Φ` derivative formula needs.
    /// See `CustomFamily::jeffreys_span_basis` for why a penalty kernel is the
    /// wrong object to derive this from.
    ///
    /// `Arc` because the family is cloned per homotopy waypoint and per outer
    /// evaluation, and this basis never changes within a fit.
    joint_jeffreys_span: Option<Arc<Array2<f64>>>,
}

impl MultinomialFamily {
    /// Total number of active blocks, `M = K − 1`.
    pub(crate) const fn active_classes(&self) -> usize {
        self.total_classes - 1
    }

    /// Install the MEASURED Jeffreys/Firth span (gam#2612).
    ///
    /// The caller is promising the basis is orthonormal, is expressed in the raw
    /// joint coefficient order, and does not change for the lifetime of the fit.
    /// See `Self::joint_jeffreys_span` and `CustomFamily::jeffreys_span_basis`.
    pub(crate) fn with_joint_jeffreys_span(mut self, span: Option<Arc<Array2<f64>>>) -> Self {
        self.joint_jeffreys_span = span;
        self
    }

    /// Select whether this multinomial adapter instance contributes the
    /// full-span Jeffreys/Firth correction.
    pub fn with_joint_jeffreys_term(mut self, enabled: bool) -> Self {
        self.joint_jeffreys_term_strength = f64::from(enabled);
        self
    }

    /// Seed the warm-start `log λ` carried into the reference-symmetric joint
    /// smoothing penalties (gam#1587). The formula REML driver sets this from its
    /// `init_lambda` so the joint-penalty outer ρ starts at the same seed the
    /// per-block path used historically; the outer loop then selects the optimum.
    pub fn with_initial_log_lambda(mut self, log_lambda: f64) -> Self {
        self.initial_log_lambda = log_lambda;
        self
    }

    /// Seed PER-SPEC warm-start `log λ` values for the joint smoothing
    /// penalties, in the builders' term-major spec order (equivariant carrier:
    /// `s = t·K + c`; shared centered carrier: `s = t`). Overrides the shared
    /// [`Self::with_initial_log_lambda`] seed entry-by-entry; the spec builders
    /// reject a wrong length. This is the resume path for a joint-penalty
    /// `rho_checkpoint` and the fixed-ρ pin for criterion diagnostics (#2349).
    pub(crate) fn with_joint_initial_log_lambdas(mut self, seeds: Vec<f64>) -> Self {
        self.joint_initial_log_lambdas = Some(seeds);
        self
    }

    /// Per-spec joint warm-start seed: the override entry when present, else
    /// the shared `initial_log_lambda`.
    fn joint_seed(&self, spec_index: usize) -> f64 {
        self.joint_initial_log_lambdas
            .as_ref()
            .and_then(|seeds| seeds.get(spec_index))
            .copied()
            .unwrap_or(self.initial_log_lambda)
    }

    /// Validate an override seed vector against the joint-spec count the
    /// builder is about to produce.
    fn validate_joint_seed_len(&self, expected: usize, carrier: &str) -> Result<(), String> {
        match self.joint_initial_log_lambdas.as_ref() {
            Some(seeds) if seeds.len() != expected => Err(format!(
                "multinomial {carrier} carrier: joint_initial_log_lambdas has {} entries, \
                 expected {expected} (one per joint spec, term-major)",
                seeds.len()
            )),
            _ => Ok(()),
        }
    }

    /// Build the canonical block specs for this family.
    ///
    /// One [`ParameterBlockSpec`] per active class, all sharing the same
    /// design (zero-copy through `Arc<Array2<f64>>`) and an independent
    /// `PenaltyMatrix::Dense` copy of `S`. The `gauge_priority` is set so
    /// that the active class **closest to the reference** owns shared
    /// affine / null-space directions: class `a` gets priority
    /// `100 + (M − a)`. Class `0` (farthest from the reference) is the most
    /// likely to retain a shared direction in canonicalisation; class
    /// `M − 1` is the least likely. This matches the task's
    /// "descending priorities" gauge convention.
    ///
    /// `initial_log_lambdas` is initialised to zeros (one entry per penalty
    /// term per block: each block carries one `λ_{a,t}` per smooth term `t`).
    /// Callers that want a custom warm start override per-block before passing
    /// to `fit_custom_family_with_rho_prior`.
    pub fn build_block_specs(&self) -> Vec<ParameterBlockSpec> {
        let m = self.active_classes();
        (0..m)
            .map(|a| {
                let priority = 100u8.saturating_add(u8::try_from(m - a).unwrap_or(u8::MAX));
                // Each active class drives a *separate* softmax channel
                // `η_a = X β_a`. The K−1 blocks share the identical design `X`,
                // but they are **not** gauge-redundant aliases: the true joint
                // Jacobian is block-diagonal `blkdiag(X, …, X)` with full rank
                // `(K−1)·P`. Supplying an `AdditiveBlockJacobian` that places
                // block `a`'s design in its own output channel says so; without it
                // the audit would see `[X | X | … | X]` over the same N rows and
                // strip every block past `class_0` to width 0 (#363). The declaration
                // is wrapped in `MultinomialClassChannelJacobian` so it ALSO
                // says the block owns its geometry at raw width: this family
                // assembles from the `X` it captured, never from the callback,
                // so a column-reduced block would denominate β in a width the
                // family's flat layout does not know about (#2744).
                //
                // The per-class blocks attach NO smooth penalty: the sole
                // smoothing carrier is the permutation-equivariant per-class
                // centered joint family `λ_{t,c}·(C_cᵀC_c ⊗ S_t)` (see
                // `equivariant_class_penalty_specs`). Penalizing the ALR
                // contrasts β_a here would re-anchor smoothness to the
                // arbitrary reference class (#1587) — and attaching both
                // carriers would double-count. Heterogeneous per-class
                // smoothness (#1855) survives as the per-class λ_{t,c} on the
                // gauge-free centered functions.
                let mut spec = ParameterBlockSpec {
                    name: format!("class_{a}"),
                    design: DesignMatrix::Dense(DenseDesignMatrix::from(self.design.clone())),
                    offset: Array1::<f64>::zeros(self.design.nrows()),
                    penalties: Vec::new(),
                    nullspace_dims: Vec::new(),
                    initial_log_lambdas: Array1::<f64>::zeros(0),
                    initial_beta: None,
                    gauge_priority: priority,
                    jacobian_callback: None,
                    ..ParameterBlockSpec::defaults()
                };
                spec.jacobian_callback = Some(Arc::new(MultinomialClassChannelJacobian::new(
                    AdditiveBlockJacobian {
                        design: Arc::clone(&self.design),
                        own_output: a,
                        n_family_outputs: m,
                    },
                )));
                spec
            })
            .collect()
    }

    /// Total stacked-coefficient dimension `(K − 1) · P`.
    pub fn beta_flat_dim(&self) -> usize {
        self.active_classes() * self.design.ncols()
    }

    /// Cross-check the caller's per-block specs against this family's flat
    /// coefficient layout.
    ///
    /// Every exact-Newton joint quantity we hand back (gradient, Hessian
    /// operator) is laid out as `m` contiguous `p`-wide blocks in spec order,
    /// so a spec list whose combined coefficient width disagrees with
    /// [`Self::beta_flat_dim`] would silently misalign the caller's flattened
    /// `β`. Callers are allowed to omit the specs entirely (the trait passes an
    /// empty slice when it has none to offer); an empty list carries no layout
    /// claim and is accepted.
    fn check_spec_coefficient_width(
        &self,
        specs: &[ParameterBlockSpec],
        what: &str,
    ) -> Result<(), String> {
        if specs.is_empty() {
            return Ok(());
        }
        let spec_width: usize = specs.iter().map(|spec| spec.design.ncols()).sum();
        let flat_dim = self.beta_flat_dim();
        if spec_width != flat_dim {
            return Err(format!(
                "MultinomialFamily {what}: {} block specs carry {spec_width} coefficients but the \
                 family's flat layout is {} classes x {} columns = {flat_dim}",
                specs.len(),
                self.active_classes(),
                self.design.ncols()
            ));
        }
        Ok(())
    }

    /// Build the reference-symmetric ("centered") full-width smoothing
    /// penalties `λ_t · (M ⊗ S_t)`, one per smooth term `t`, in raw stacked
    /// (class-major) coordinates `[β_0; …; β_{K-2}]` (gam#1587).
    ///
    /// `M = I_{K-1} − J_{K-1}/K` is the closed-form CLR whitening metric of the
    /// softmax class gauge (the multinomial analogue of the resolved ALR
    /// sibling #1549). The quadratic form `βᵀ (M ⊗ S_t) β` equals the symmetric
    /// CLR penalty `Σ_{k=0}^{K-1} β̃_{k}ᵀ S_t β̃_{k}` over centered coefficients
    /// `β̃_k = β_k − (1/K)Σ_b β_b` (`β_{K-1} ≡ 0`), a symmetric function of all
    /// `K` classes — so the penalized fit no longer depends on which class is
    /// the arbitrary softmax reference. Block `(a, b)` of the returned
    /// `(M·P)×(M·P)` matrix is `M[a,b]·S_t`; `M` is SPD (eigenvalues `1` with
    /// multiplicity `K−2` and `1/K` once), so each `M ⊗ S_t` is PSD with
    /// `nullspace_dim = (K−1)·nullspace_dim(S_t)`.
    ///
    /// Every spec carries the per-term precision label `multinomial_term_{t}`
    /// so the outer loop ties one shared `λ_t` across all classes (the gauge
    /// the centered metric requires; an untied per-(class,term) `λ` is itself a
    /// second source of reference dependence).
    pub fn centered_joint_penalty_specs(
        &self,
    ) -> Result<Vec<gam_problem::JointPenaltySpec>, String> {
        let m = self.active_classes();
        let k = self.total_classes;
        let p = self.design.ncols();
        let metric = centered_class_metric(m, k);
        let raw_total = m * p;
        self.validate_joint_seed_len(self.penalties.len(), "shared centered")?;
        self.penalties
            .iter()
            .enumerate()
            .map(|(t, pen)| {
                let s_t = pen.to_dense();
                // rank(M ⊗ S_t) = m · rank(S_t); measure rank(S_t) with the
                // validator's own zero classification (a structural nullity
                // claim understates the numerical nullity for
                // identifiability-absorbed smooths).
                let rank_s = measured_penalty_rank(&s_t)
                    .map_err(|e| format!("multinomial centered penalty term {t}: {e}"))?;
                Ok(gam_problem::JointPenaltySpec {
                    label: Some(format!("multinomial_term_{t}")),
                    matrix: kronecker_product(&metric, &s_t),
                    initial_log_lambda: self.joint_seed(t),
                    nullspace_dim: raw_total - m * rank_s,
                    // One spec per term here, but declare it anyway so the
                    // shared-centered and equivariant carriers group alike.
                    group: Some(t),
                })
            })
            .collect()
    }

    /// The number of smoothing coordinates the OUTER search actually has.
    ///
    /// This is the length of the joint penalty spec list, and it is NOT
    /// `(K − 1) · n_penalties`. Under the equivariant carrier (#1587) each
    /// penalty component emits ONE spec PER CLASS (`s = t·K + c`), so a `K = 3`
    /// model carries `3·n_penalties` coordinates, not `2·n_penalties`; the
    /// `K ≤ 2` arm emits one shared centered spec per component. Any policy
    /// keyed on "how many ρ are there" — a cost estimate, a box — and any
    /// caller that sizes a ρ vector must read THIS and not the per-block
    /// count the pre-#1587 layout had, which is a different number for every
    /// `K > 2` model.
    ///
    /// Computed from the shapes alone, so a caller deciding a policy does not
    /// have to materialize `n_penalties · K` dense `(m·p)²` matrices to find out
    /// how many there will be.
    pub fn joint_smoothing_dimension(&self) -> usize {
        if self.total_classes <= 2 {
            self.penalties.len()
        } else {
            self.penalties.len().saturating_mul(self.total_classes)
        }
    }

    /// Build the permutation-EQUIVARIANT heterogeneous smoothing penalties:
    /// for each smooth term `t`, `K` per-class penalties
    /// `λ_{t,c} · γ_cᵀ S_t γ_c` on the CENTERED class functions
    /// `γ_c = β_c − (1/K)Σ_b β_b` (with `β_ref ≡ 0`), one λ per class —
    /// including the softmax reference class.
    ///
    /// This is the resolution of the #1587 (reference invariance) vs #1855
    /// (heterogeneous per-class smoothness) tension. The reverted per-block
    /// carrier penalized the ALR contrasts `β_a = γ_a − γ_ref`, whose
    /// "per-class" smoothness is an artifact of which class is the baseline
    /// (the family of diagonal ALR precisions is not closed under reference
    /// changes). Penalizing the centered functions is reference-free by
    /// construction: relabeling classes permutes the (γ_c, λ_{t,c}) pairs
    /// together, so the fitted probabilities after label alignment are
    /// identical, while REML still selects genuinely heterogeneous per-class
    /// smoothness (a wiggly class takes a small λ_c, an easy class shrinks its
    /// centered deviation toward the mean function).
    ///
    /// In stacked ALR coordinates `[β_0; …; β_{m−1}]` (`m = K−1`), class `c`'s
    /// centering row is `C_a = e_aᵀ − 𝟙ᵀ/K` for an active class and
    /// `C_ref = −𝟙ᵀ/K` for the reference, so spec `(t, c)` carries the PSD
    /// rank-`rank(S_t)` matrix `(C_cᵀC_c) ⊗ S_t`. With all `λ_{t,c}` equal the
    /// sum collapses exactly to the shared centered metric:
    /// `Σ_c C_cᵀC_c = I − J/K = M`, so this family strictly generalizes
    /// [`Self::centered_joint_penalty_specs`].
    ///
    /// `K = 2` is the degenerate case: `γ_ref = −γ_0`, both centered functions
    /// have identical wiggliness, and the two per-class metrics are
    /// proportional (only `λ_0 + λ_1` would be identified). The shared
    /// centered spec is the correct model there, so this builder returns it.
    pub fn equivariant_class_penalty_specs(
        &self,
    ) -> Result<Vec<gam_problem::JointPenaltySpec>, String> {
        let m = self.active_classes();
        let k = self.total_classes;
        let p = self.design.ncols();
        if k <= 2 {
            return self.centered_joint_penalty_specs();
        }
        let raw_total = m * p;
        self.validate_joint_seed_len(self.penalties.len() * k, "equivariant per-class")?;
        let mut specs = Vec::with_capacity(self.penalties.len() * k);
        for (t, pen) in self.penalties.iter().enumerate() {
            let s_t = pen.to_dense();
            // rank(C_cᵀC_c ⊗ S_t) = 1 · rank(S_t). The rank must agree with
            // the spectrum the joint-penalty validator measures (a structural
            // nullity claim understates the numerical nullity for
            // identifiability-absorbed smooths), so measure it with the
            // validator's own relative classification.
            let rank_s = measured_penalty_rank(&s_t)
                .map_err(|e| format!("multinomial equivariant penalty term {t}: {e}"))?;
            let nullspace_dim = raw_total - rank_s;
            for c in 0..k {
                // Centering row for class c over the m active coordinates.
                let row: Vec<f64> = (0..m)
                    .map(|b| {
                        let indicator = if c == b { 1.0 } else { 0.0 };
                        indicator - 1.0 / (k as f64)
                    })
                    .collect();
                let contrast = Array2::from_shape_fn((m, m), |(a, b)| row[a] * row[b]);
                specs.push(gam_problem::JointPenaltySpec {
                    label: Some(format!("multinomial_term_{t}_class_{c}")),
                    matrix: kronecker_product(&contrast, &s_t),
                    initial_log_lambda: self.joint_seed(t * k + c),
                    nullspace_dim,
                    // #2579: the K per-class specs of term `t` are one term seen
                    // through K contrasts. A relabeling permutes them among
                    // themselves, so a consumer needing a reference-invariant
                    // per-term quantity aggregates over this group.
                    group: Some(t),
                });
            }
        }
        Ok(specs)
    }

    /// Whether the solver's block specs describe the SAME geometry this family
    /// will assemble its joint workspace from.
    ///
    /// This predicate gates the three `*_available` capability answers below,
    /// and through them the solver's routing: `inner_blockwise_fit` reaches its
    /// coupled joint-Newton path when the family has an HVP workspace OR when
    /// there are at least two blocks.
    ///
    /// # What "workspace shape" is, and what it is not (gam#2612)
    ///
    /// The workspace assembles `X_aᵀ diag(w_ab) X_b` from the design, the row
    /// weights and the block count this family captured. Those are the only
    /// things it can disagree with a spec about, so those are the only things
    /// checked: row count, column count, offset length, block count, and the
    /// absence of a stacked design the workspace does not know how to index.
    ///
    /// It used to ALSO require `spec.penalties.len() == self.penalties.len()`
    /// and the same of `initial_log_lambdas`. Penalties are not part of the
    /// workspace's geometry — no penalty ever enters `X_aᵀ diag(w_ab) X_b`; the
    /// solver adds `s_lambdas` and the joint bundle itself, from the specs, on
    /// the other side of this call. The clause was a leftover from before
    /// gam#1587 moved this family's entire smoothing onto the JOINT penalty and
    /// made `build_block_specs` attach `penalties: Vec::new()` deliberately (see
    /// its comment: "The per-class blocks attach NO smooth penalty").
    ///
    /// So from #1587 onward the predicate was FALSE for every penalized
    /// multinomial — the family was declaring "I cannot serve a joint workspace"
    /// about the workspace it does in fact serve. For `K ≥ 3` that is invisible
    /// in the verdict (`specs.len() >= 2` reaches the joint path anyway) and
    /// costs only the workspace gradient/log-likelihood fast paths. For `K = 2`
    /// there is ONE block, so the stale clause was the whole routing decision:
    /// a two-class smooth multinomial fell onto the block-coordinate path,
    /// whose line search rejected every step, and the zero iterate was published
    /// as a converged mode — `edf_per_class = 4.09` with `β ≡ 0`, so every
    /// predicted probability was the uniform simplex.
    fn specs_match_workspace_shape(&self, specs: &[ParameterBlockSpec]) -> bool {
        let n = self.weights.len();
        let p = self.design.ncols();
        specs.len() == self.active_classes()
            && specs.iter().all(|spec| {
                spec.design.nrows() == n
                    && spec.design.ncols() == p
                    && spec.offset.len() == n
                    && spec.stacked_design.is_none()
                    && spec.stacked_offset.is_none()
            })
    }

    /// Reshape the K-1 per-block `ParameterBlockState.eta` slices into the
    /// `(N, M)` matrix the likelihood expects. Validates lengths.
    fn collect_eta_matrix(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Array2<f64>, String> {
        let m = self.active_classes();
        validate_block_count::<String>("MultinomialFamily", m, block_states.len())?;
        let n = self.weights.len();
        let mut eta = Array2::<f64>::zeros((n, m));
        let eta_values = eta
            .as_slice_mut()
            .expect("fresh multinomial logits are contiguous");
        for (a, state) in block_states.iter().enumerate() {
            if state.eta.len() != n {
                return Err(format!(
                    "MultinomialFamily block {a} eta length {} != N = {n}",
                    state.eta.len()
                ));
            }
            let state_eta = state.eta.as_standard_layout();
            let state_values = state_eta
                .as_slice()
                .expect("standard-layout coefficient-block logits are contiguous");
            for row in 0..n {
                eta_values[row * m + a] = state_values[row];
            }
        }
        Ok(eta)
    }

    /// Evaluate likelihood, per-row Fisher block, and per-row residual at
    /// the current `η`. Centralises the softmax-driven kernel so every
    /// downstream assembly (gradient, dense Hessian, directional derivative)
    /// reads from the same source.
    fn evaluate_row_kernels(
        &self,
        eta: ArrayView2<'_, f64>,
    ) -> Result<(f64, Array3<f64>, Array2<f64>), String> {
        let (log_lik, grad_eta_logl, fisher) = self
            .likelihood
            .value_gradient_hessian(eta, self.y_one_hot.view())
            .map_err(|error| error.to_string())?;
        Ok((log_lik, fisher, grad_eta_logl))
    }

    /// Assemble the per-block gradient `∂(−log L)/∂β_a = X^T (p_a − y_a)`
    /// and the per-block dense Hessian `X^T diag_n(w_n · p_a(1 − p_a)) X`
    /// (= the block-diagonal piece of `−∇²log L`).
    ///
    /// Off-diagonal block coupling (`X^T diag_n(−w_n p_a p_b) X` for
    /// `a ≠ b`) lives in [`Self::exact_newton_joint_hessian`] — see the
    /// `ExactNewton` working-set contract on [`BlockWorkingSet`].
    fn assemble_block_diagonal_working_sets(
        &self,
        fisher: &Array3<f64>,
        grad_eta_logl: &Array2<f64>,
    ) -> Result<Vec<BlockWorkingSet>, String> {
        let n = self.weights.len();
        let p = self.design.ncols();
        let m = self.active_classes();
        let design = self.design.as_standard_layout();
        let design_values = design
            .as_slice()
            .expect("standard-layout multinomial design is contiguous");
        let fisher = fisher.as_standard_layout();
        let fisher_values = fisher
            .as_slice()
            .expect("standard-layout multinomial Fisher blocks are contiguous");
        let grad_eta_logl = grad_eta_logl.as_standard_layout();
        let grad_eta_values = grad_eta_logl
            .as_slice()
            .expect("standard-layout multinomial eta gradient is contiguous");

        let mut sets = Vec::with_capacity(m);
        for a in 0..m {
            // Gradient of −log L wrt β_a: −X^T (y − p)_a = X^T (p − y)_a.
            let mut grad = Array1::<f64>::zeros(p);
            let grad_values = grad
                .as_slice_mut()
                .expect("fresh block gradient is contiguous");
            for i in 0..p {
                let mut acc = 0.0_f64;
                for row in 0..n {
                    acc += design_values[row * p + i] * (-grad_eta_values[row * m + a]);
                }
                grad_values[i] = acc;
            }
            // Dense block-diagonal Hessian: X^T diag(W_aa) X.
            let mut hess = Array2::<f64>::zeros((p, p));
            let hess_values = hess
                .as_slice_mut()
                .expect("fresh block Hessian is contiguous");
            for row in 0..n {
                let w_aa = fisher_values[(row * m + a) * m + a];
                if w_aa == 0.0 {
                    continue;
                }
                let design_row = &design_values[row * p..(row + 1) * p];
                for i in 0..p {
                    let xi = design_row[i];
                    if xi == 0.0 {
                        continue;
                    }
                    let scaled = w_aa * xi;
                    for j in 0..p {
                        hess_values[i * p + j] += scaled * design_row[j];
                    }
                }
            }
            // Symmetrise to cancel any accumulator drift.
            for i in 0..p {
                for j in (i + 1)..p {
                    let ij = i * p + j;
                    let ji = j * p + i;
                    let avg = 0.5 * (hess_values[ij] + hess_values[ji]);
                    hess_values[ij] = avg;
                    hess_values[ji] = avg;
                }
            }
            sets.push(BlockWorkingSet::ExactNewton {
                gradient: grad,
                hessian: SymmetricMatrix::Dense(hess),
            });
        }
        Ok(sets)
    }

    /// Assemble the full joint stacked Hessian `H ∈ ℝ^{(M·P) × (M·P)}` via
    /// the canonical [`dense_block_xtwx`] helper. The ordering matches
    /// `flat[a · P + i] = β[i, a]` — output-major.
    fn assemble_joint_hessian(&self, fisher: &Array3<f64>) -> Result<Array2<f64>, String> {
        dense_block_xtwx(self.design.view(), fisher.view(), None)
            .map_err(|e| format!("MultinomialFamily joint Hessian assembly: {e}"))
    }

    /// Stacked log-likelihood gradient `∂log L / ∂β_a = X^T (y − p)_a`,
    /// laid out in the same output-major flat order used by
    /// [`Self::assemble_joint_hessian`].
    fn assemble_joint_gradient(&self, grad_eta_logl: &Array2<f64>) -> Array1<f64> {
        let n = self.weights.len();
        let p = self.design.ncols();
        let m = self.active_classes();
        let design = self.design.as_standard_layout();
        let design_values = design
            .as_slice()
            .expect("standard-layout multinomial design is contiguous");
        let grad_eta_logl = grad_eta_logl.as_standard_layout();
        let grad_eta_values = grad_eta_logl
            .as_slice()
            .expect("standard-layout multinomial eta gradient is contiguous");
        let mut out = Array1::<f64>::zeros(m * p);
        let out_values = out
            .as_slice_mut()
            .expect("fresh joint gradient is contiguous");
        for a in 0..m {
            for i in 0..p {
                let mut acc = 0.0_f64;
                for row in 0..n {
                    acc += design_values[row * p + i] * grad_eta_values[row * m + a];
                }
                out_values[a * p + i] = acc;
            }
        }
        out
    }

    /// Joint log-likelihood and stacked gradient evaluated from cached softmax
    /// probabilities, without re-collecting η or re-running the row kernels.
    ///
    /// `eta` and `probs_full` are the frozen row program's logits and `(N, K)`
    /// normalized masses. The value is re-evaluated through the canonical stable
    /// row expression (probabilities can underflow to exact zero, so taking their
    /// logarithm is not a valid tail representation); the gradient reuses the
    /// cached normalized masses. The gradient of `log L` wrt the active blocks is
    /// `∂log L/∂β_a = X^T (w ⊙ (y − p))_a`, laid out output-major to match
    /// [`Self::assemble_joint_hessian`]. Reused by the frozen-β workspace so the
    /// inner joint-Newton gradient load and line-search log-likelihood reads
    /// share the same cached probabilities.
    ///
    /// The same loop measures the gradient's accumulation (#2976): each
    /// coordinate is one sequential sum of `N` formed products `X_{row,i} ·
    /// w_row (y − p)_{row,a}`, so its depth is `N`, and the absolute value of
    /// every product is summed beside it.
    fn joint_loglik_and_gradient_from_probs(
        &self,
        eta: ArrayView2<'_, f64>,
        probs_full: ArrayView2<'_, f64>,
    ) -> Result<MultinomialGradientPass, String> {
        let n = self.weights.len();
        let p = self.design.ncols();
        let m = self.active_classes();
        let k = self.total_classes;
        assert_eq!(eta.dim(), (n, m));
        assert_eq!(probs_full.dim(), (n, k));
        let eta = eta.as_standard_layout();
        let eta_values = eta
            .as_slice()
            .expect("standard-layout multinomial logits are contiguous");
        let probs_full = probs_full.as_standard_layout();
        let probability_values = probs_full
            .as_slice()
            .expect("standard-layout multinomial probabilities are contiguous");
        let response = self.y_one_hot.as_standard_layout();
        let response_values = response
            .as_slice()
            .expect("standard-layout multinomial response is contiguous");
        let design = self.design.as_standard_layout();
        let design_values = design
            .as_slice()
            .expect("standard-layout multinomial design is contiguous");
        let mut log_lik = 0.0_f64;
        let mut eta_row = vec![0.0_f64; m];
        let mut response_row = vec![0.0_f64; k];
        for row in 0..n {
            let w = self.weights[row];
            if w == 0.0 {
                continue;
            }
            eta_row.copy_from_slice(&eta_values[row * m..(row + 1) * m]);
            response_row.copy_from_slice(&response_values[row * k..(row + 1) * k]);
            let program = MultinomialLogitRowProgram::new(&eta_row, &response_row, w)
                .map_err(|error| format!("invalid frozen multinomial row {row}: {error}"))?;
            log_lik -= program.negative_log_likelihood();
        }
        let mut grad = Array1::<f64>::zeros(m * p);
        let mut absolute_sums = Array1::<f64>::zeros(m * p);
        let grad_values = grad
            .as_slice_mut()
            .expect("fresh joint gradient is contiguous");
        let absolute_values = absolute_sums
            .as_slice_mut()
            .expect("fresh absolute sums are contiguous");
        for a in 0..m {
            for i in 0..p {
                let mut acc = 0.0_f64;
                let mut absolute = 0.0_f64;
                for row in 0..n {
                    let resid = self.weights[row]
                        * (response_values[row * k + a] - probability_values[row * k + a]);
                    let product = design_values[row * p + i] * resid;
                    acc += product;
                    absolute += product.abs();
                }
                grad_values[a * p + i] = acc;
                absolute_values[a * p + i] = absolute;
            }
        }
        Ok(MultinomialGradientPass {
            log_likelihood: log_lik,
            gradient: grad,
            accumulation: GradientAccumulation {
                accumulation_depth: n,
                absolute_sums,
            },
        })
    }

    /// Apply a coefficient-space direction `d_β` to the design to obtain
    /// the per-row η-direction `(N × M)` matrix
    /// `d_η[n, a] = (X · d_β_a)[n]`.
    fn d_eta_from_d_beta(&self, d_beta_flat: &Array1<f64>) -> Result<Array2<f64>, String> {
        let p = self.design.ncols();
        let m = self.active_classes();
        let n = self.design.nrows();
        if d_beta_flat.len() != m * p {
            return Err(format!(
                "MultinomialFamily direction length {} != (K-1)·P = {}",
                d_beta_flat.len(),
                m * p
            ));
        }
        let design = self.design.as_standard_layout();
        let design_values = design
            .as_slice()
            .expect("standard-layout multinomial design is contiguous");
        let d_beta = d_beta_flat.as_standard_layout();
        let d_beta_values = d_beta
            .as_slice()
            .expect("standard-layout multinomial direction is contiguous");
        let mut d_eta = Array2::<f64>::zeros((n, m));
        let d_eta_values = d_eta
            .as_slice_mut()
            .expect("fresh multinomial eta direction is contiguous");
        for a in 0..m {
            for row in 0..n {
                let mut acc = 0.0_f64;
                for i in 0..p {
                    acc += design_values[row * p + i] * d_beta_values[a * p + i];
                }
                d_eta_values[row * m + a] = acc;
            }
        }
        Ok(d_eta)
    }

    /// Compute the per-row softmax probabilities `p[n, c]` over all `K`
    /// classes. The reference class column lives at index `K − 1`.
    fn row_probabilities(&self, eta: ArrayView2<'_, f64>) -> Array2<f64> {
        self.likelihood.probabilities(eta)
    }

    /// Every row's Fisher block differentiated along the coefficient directions `along`, so that the
    /// information moves by `Σ_row out[row,a,b] · X[row,i] · X[row,j]`. `probabilities` is
    /// [`Self::row_probabilities`] at the point.
    fn fisher_derivative_rows(
        &self,
        probabilities: ArrayView2<'_, f64>,
        along: &[&Array1<f64>],
    ) -> Result<Array3<f64>, String> {
        let m = self.active_classes();
        let moves = self.predictor_moves(along)?;
        let mut kernel = FisherDerivative::new(m, along.len());
        let mut rows = Array3::<f64>::zeros((self.weights.len(), m, m));
        for (row, mut fisher) in rows.outer_iter_mut().enumerate() {
            if self.weights[row] != 0.0 {
                kernel.write(
                    self.weights[row],
                    |class| probabilities[[row, class]],
                    |class, d| moves[d][[row, class]],
                    fisher.as_slice_mut().expect("a row's block is contiguous"),
                );
            }
        }
        Ok(rows)
    }

    fn predictor_moves(&self, along: &[&Array1<f64>]) -> Result<Vec<Array2<f64>>, String> {
        along.iter().map(|direction| self.d_eta_from_d_beta(direction)).collect()
    }

    /// The joint Hessian differentiated along the coefficient directions `along`.
    fn information_derivative(
        &self,
        block_states: &[ParameterBlockState],
        along: &[&Array1<f64>],
    ) -> Result<Array2<f64>, String> {
        let eta = self.collect_eta_matrix(block_states)?;
        let rows = self.fisher_derivative_rows(self.row_probabilities(eta.view()).view(), along)?;
        dense_block_xtwx(self.design.view(), rows.view(), None)
            .map_err(|error| format!("multinomial information derivative: {error}"))
    }

    /// [`Self::information_derivative`] as an operator that holds only the rows' `M × M` blocks.
    fn information_derivative_operator(
        &self,
        probabilities: ArrayView2<'_, f64>,
        along: &[&Array1<f64>],
        projection_cache: Arc<gam_runtime::resource::RayonSafeOnce<MultinomialClassProjection>>,
    ) -> Result<MultinomialDirectionalHyperOperator, String> {
        Ok(MultinomialDirectionalHyperOperator {
            design: Arc::clone(&self.design),
            jet: self.fisher_derivative_rows(probabilities, along)?,
            m: self.active_classes(),
            p: self.design.ncols(),
            projection_cache,
        })
    }

    /// Exact one-pass assembly of
    /// `∇²_β tr(A H_Fisher(β))` for a fixed coefficient-space trace weight
    /// `A`.
    ///
    /// The generic Jeffreys completion asks for every pair
    /// `tr(A H''[e_u,e_v])`, which is `p_joint(p_joint+1)/2` dense Fisher builds.
    /// Softmax Fisher information has a row-factored representation that makes
    /// the same contraction one design Gram:
    ///
    /// ```text
    /// H_cd = Σ_r W_r[c,d] x_r x_rᵀ
    /// C_r[c,d] = x_rᵀ A_cd x_r
    /// tr(A H) = Σ_r <C_r, W_r>
    /// ∇²_β tr(A H) = X_blockᵀ { ∇²_η <C_r,W_r> } X_block.
    /// ```
    ///
    /// Contracting each row block's second derivative, from [`FisherDerivative`],
    /// with `C_r` for the `M(M+1)/2` eta-axis pairs produces one
    /// `(N,M,M)` row kernel, which [`dense_block_xtwx`] scatters once. This is
    /// algebraically identical to the defining pairwise contraction while
    /// changing the penguins Firth completion from thousands of dense Gram
    /// assemblies to one.
    fn contracted_fisher_trace_hessian(
        &self,
        eta: ArrayView2<'_, f64>,
        trace_weight: &Array2<f64>,
    ) -> Result<Array2<f64>, String> {
        let n = self.weights.len();
        let p = self.design.ncols();
        let m = self.active_classes();
        let dim = m * p;
        if trace_weight.dim() != (dim, dim) {
            return Err(format!(
                "multinomial contracted Fisher trace Hessian weight shape {:?} != ({dim}, {dim})",
                trace_weight.dim()
            ));
        }
        if trace_weight.iter().any(|value| !value.is_finite()) {
            return Err(
                "multinomial contracted Fisher trace Hessian weight is non-finite".to_string(),
            );
        }
        let probabilities = self.row_probabilities(eta);
        let design = self.design.view();
        let mut eta_hessian = Array3::<f64>::zeros((n, m, m));
        let mut coefficient_contraction = vec![0.0_f64; m * m];
        let mut kernel = FisherDerivative::new(m, 2);
        let mut fisher_second = vec![0.0_f64; m * m];
        for row in 0..n {
            let row_weight = self.weights[row];
            if row_weight == 0.0 {
                continue;
            }
            coefficient_contraction.fill(0.0);
            for c in 0..m {
                let coefficient_row = c * p;
                for d in 0..m {
                    let coefficient_column = d * p;
                    let mut contraction = 0.0_f64;
                    for i in 0..p {
                        let x_i = design[[row, i]];
                        if x_i == 0.0 {
                            continue;
                        }
                        for j in 0..p {
                            contraction += x_i
                                * trace_weight[[coefficient_row + i, coefficient_column + j]]
                                * design[[row, j]];
                        }
                    }
                    coefficient_contraction[c * m + d] = contraction;
                }
            }
            for a in 0..m {
                for b in a..m {
                    kernel.write(
                        row_weight,
                        |class| probabilities[[row, class]],
                        |class, d| f64::from(class == [a, b][d]),
                        &mut fisher_second,
                    );
                    let value = coefficient_contraction
                        .iter()
                        .zip(fisher_second.iter())
                        .map(|(&coefficient, &second)| coefficient * second)
                        .sum::<f64>();
                    eta_hessian[[row, a, b]] = value;
                    eta_hessian[[row, b, a]] = value;
                }
            }
        }
        dense_block_xtwx(self.design.view(), eta_hessian.view(), None)
            .map_err(|error| format!("multinomial contracted Fisher trace Hessian: {error}"))
    }

    /// `vec(sym(Uᵀ A_a U))` with `U = basis`, where `A_a` is the information differentiated along
    /// the coefficient directions `along` and then along the axis `a = moving_class·P + column`,
    /// for every axis. `probabilities` is [`Self::row_probabilities`] at the point.
    ///
    /// The axis moves only the predictor of `moving_class`, by `X[row, column]` on each row. That
    /// factor leaves the derivative of the row's Fisher block, so one row kernel per moving class
    /// serves all of its `P` axes:
    ///
    /// ```text
    /// A_a[(c,i), (d,j)] = Σ_row kernel_cd(row) · X[row, column] · X[row, i] · X[row, j].
    /// ```
    ///
    /// With the class blocks of the basis projected through the design once, `Z_c = X U_c`
    /// (`n × r`),
    ///
    /// ```text
    /// Uᵀ A_a U = Σ_row X[row, column] · Σ_{c,d} kernel_cd(row) · Z_c[row]ᵀ Z_d[row],
    /// ```
    ///
    /// so no `(M·P) × (M·P)` axis matrix is formed (#1082): `O(n·M²·r²)` row work per moving
    /// class and one `P × n × r²` product.
    fn rotated_axis_derivatives(
        &self,
        probabilities: &Array2<f64>,
        along: &[&Array1<f64>],
        basis: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        let n = self.weights.len();
        let p = self.design.ncols();
        let m = self.active_classes();
        let dim = m * p;
        let (basis_rows, r) = basis.dim();
        if basis_rows != dim {
            return Err(format!(
                "multinomial rotated Jeffreys derivative basis has {basis_rows} rows, expected (K-1)·P = {dim}"
            ));
        }
        let squared = r * r;
        let projected: Vec<Array2<f64>> = (0..m)
            .map(|class| {
                fast_ab(
                    self.design.as_ref(),
                    &basis.slice(ndarray::s![class * p..(class + 1) * p, ..]),
                )
            })
            .collect();
        let moves = self.predictor_moves(along)?;
        let mut derivative = FisherDerivative::new(m, along.len() + 1);
        let mut rows = Array2::<f64>::zeros((dim, squared));
        let mut weighted = Array2::<f64>::zeros((n, squared));
        let mut row_kernel = vec![0.0_f64; m * m];
        for moving_class in 0..m {
            let weighted_values = weighted
                .as_slice_mut()
                .expect("row-weighted basis products are contiguous");
            for row in 0..n {
                let output = &mut weighted_values[row * squared..(row + 1) * squared];
                output.fill(0.0);
                if self.weights[row] == 0.0 {
                    continue;
                }
                derivative.write(
                    self.weights[row],
                    |class| probabilities[[row, class]],
                    |class, d| match moves.get(d) {
                        Some(direction) => direction[[row, class]],
                        None => f64::from(class == moving_class),
                    },
                    &mut row_kernel,
                );
                for c in 0..m {
                    for d in 0..m {
                        let kernel = row_kernel[c * m + d];
                        if kernel == 0.0 {
                            continue;
                        }
                        for s in 0..r {
                            let scale = kernel * projected[c][[row, s]];
                            let target = &mut output[s * r..(s + 1) * r];
                            for (entry, &z_t) in target.iter_mut().zip(projected[d].row(row).iter()) {
                                *entry += scale * z_t;
                            }
                        }
                    }
                }
            }
            let moments = fast_atb(self.design.as_ref(), &weighted);
            rows.slice_mut(ndarray::s![moving_class * p..(moving_class + 1) * p, ..])
                .assign(&moments);
        }
        let values = rows
            .as_slice_mut()
            .expect("rotated axis rows are contiguous");
        for axis in values.chunks_exact_mut(squared) {
            for s in 0..r {
                for t in (s + 1)..r {
                    let average = 0.5 * (axis[s * r + t] + axis[t * r + s]);
                    axis[s * r + t] = average;
                    axis[t * r + s] = average;
                }
            }
        }
        Ok(rows)
    }

    /// Validate inputs and construct the family.
    ///
    /// All shape and finiteness invariants are checked here so the
    /// `CustomFamily` methods can rely on pre-validated geometry.
    pub fn new(
        y_one_hot: Array2<f64>,
        weights: Array1<f64>,
        total_classes: usize,
        design: Arc<Array2<f64>>,
        penalties: Arc<Vec<PenaltyMatrix>>,
    ) -> Result<Self, String> {
        if total_classes < 2 {
            return Err(format!(
                "MultinomialFamily requires K ≥ 2 classes (got {total_classes})"
            ));
        }
        let (n, k) = y_one_hot.dim();
        if k != total_classes {
            return Err(format!(
                "MultinomialFamily: y_one_hot has {k} columns but total_classes = {total_classes}"
            ));
        }
        if weights.len() != n {
            return Err(format!(
                "MultinomialFamily: weights length {} != N = {n}",
                weights.len()
            ));
        }
        for (i, &v) in weights.iter().enumerate() {
            if !(v.is_finite() && v >= 0.0) {
                return Err(format!(
                    "MultinomialFamily: weights[{i}] must be finite and non-negative (got {v})"
                ));
            }
        }
        if design.nrows() != n {
            return Err(format!(
                "MultinomialFamily: design has {} rows, expected {n}",
                design.nrows()
            ));
        }
        let p = design.ncols();
        for (t, penalty) in penalties.iter().enumerate() {
            if penalty.shape() != (p, p) {
                return Err(format!(
                    "MultinomialFamily: penalties[{t}] shape {:?} != (P, P) = ({p}, {p})",
                    penalty.shape()
                ));
            }
            for ((i, j), &v) in penalty.to_dense().indexed_iter() {
                if !v.is_finite() {
                    return Err(format!(
                        "MultinomialFamily: penalties[{t}][{i},{j}] must be finite (got {v})"
                    ));
                }
            }
        }
        validate_multinomial_simplex(y_one_hot.view(), "MultinomialFamily")
            .map_err(|e| e.to_string())?;
        for ((i, j), &v) in design.indexed_iter() {
            if !v.is_finite() {
                return Err(format!(
                    "MultinomialFamily: design[{i},{j}] must be finite (got {v})"
                ));
            }
        }

        // Likelihood owns its own copy of the row weights so the family is
        // self-contained — `evaluate` does not need to refresh it.
        let likelihood = MultinomialLogitLikelihood::with_classes(total_classes)
            .map_err(|e| format!("MultinomialFamily: {e}"))?
            .with_row_weights(weights.clone())
            .map_err(|e| format!("MultinomialFamily: {e}"))?;

        Ok(Self {
            y_one_hot,
            weights,
            total_classes,
            design,
            penalties,
            likelihood,
            joint_jeffreys_term_strength: 1.0,
            initial_log_lambda: 0.0,
            joint_initial_log_lambdas: None,
            joint_jeffreys_span: None,
        })
    }
}

impl JeffreysThirdInformationDerivative for MultinomialFamily {
    fn third_directional_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        let p = self.beta_flat_dim();
        self.third_directional_rotated_all_axes(block_states, specs, u, v, Array2::eye(p).view())?
            .map(|rows| {
                rows.outer_iter()
                    .map(|axis| axis.to_owned().into_shape_with_order((p, p)))
                    .collect::<Result<_, _>>()
                    .map_err(|error| error.to_string())
            })
            .transpose()
    }

    fn third_directional_rotated_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        u: &Array1<f64>,
        v: &Array1<f64>,
        basis: ArrayView2<'_, f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.check_spec_coefficient_width(specs, "third information derivatives")?;
        let eta = self.collect_eta_matrix(block_states)?;
        self.rotated_axis_derivatives(&self.row_probabilities(eta.view()), &[u, v], basis).map(Some)
    }
}

impl JeffreysRotatedFirstDerivative for MultinomialFamily {
    /// #1082: the Jeffreys term reads only `vec(sym(Uᵀ Hdot[e_a] U))`, so the rows are formed
    /// through the row kernel instead of from `p` dense axis matrices.
    fn first_directional_rotated_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        basis: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        self.check_spec_coefficient_width(specs, "first information derivatives")?;
        let eta = self.collect_eta_matrix(block_states)?;
        self.rotated_axis_derivatives(&self.row_probabilities(eta.view()), &[], basis)
    }
}

impl CustomFamily for MultinomialFamily {
    fn joint_jeffreys_term_required(&self) -> bool {
        self.joint_jeffreys_term_strength > 0.0
    }

    fn joint_jeffreys_term_strength(&self) -> f64 {
        self.joint_jeffreys_term_strength
    }

    fn jeffreys_span_basis(&self) -> Result<Option<Array2<f64>>, String> {
        let Some(span) = self.joint_jeffreys_span.as_ref() else {
            return Ok(None);
        };
        let expected = self.beta_flat_dim();
        if span.nrows() != expected {
            return Err(format!(
                "multinomial measured Jeffreys span is {:?}, expected ({expected}, m)",
                span.dim()
            ));
        }
        Ok(Some(span.as_ref().clone()))
    }

    fn coefficient_mode_homotopy_member(&self, progress: f64) -> Result<Option<Self>, String> {
        if !progress.is_finite() || !(0.0..=1.0).contains(&progress) {
            return Err(format!(
                "multinomial Jeffreys homotopy progress must lie in [0, 1], got {progress}"
            ));
        }
        if self.joint_jeffreys_term_strength == 0.0 {
            return Ok(None);
        }
        let mut member = self.clone();
        member.joint_jeffreys_term_strength = progress * self.joint_jeffreys_term_strength;
        Ok(Some(member))
    }

    fn joint_penalty_specs(&self) -> Result<Vec<gam_problem::JointPenaltySpec>, String> {
        // The smoothing carrier is the permutation-equivariant per-class
        // centered penalty family: K per-term λ_{t,c} on the CENTERED class
        // functions γ_c (see `equivariant_class_penalty_specs`). This restores
        // the #1587 reference invariance the per-block ALR carrier broke
        // (relabeling the arbitrary baseline changed fitted probabilities)
        // while keeping the heterogeneous per-class smoothness #1855 requires
        // — per-CLASS λ on gauge-free functions, not per-contrast λ in the
        // reference-anchored frame. The per-class blocks attach NO smooth
        // penalty (see `build_block_specs`); double-carrying both would
        // penalize (I + Σ_c C_cᵀC_c) ⊗ S_t.
        self.equivariant_class_penalty_specs()
    }

    /// The directions the multinomial's smoothing reaches, as one λ-free
    /// aggregate (#2612).
    ///
    /// Every joint spec is `(r_c r_cᵀ) ⊗ S_t` for a term `t` and a class
    /// contrast `r_c`, and `Σ_c r_c r_cᵀ` is exactly the centered class metric
    /// `M = I − J/K`, which is positive definite. So
    ///
    /// ```text
    ///     Σ_{t,c} (r_c r_cᵀ) ⊗ S_t  =  M ⊗ Σ_t S_t
    /// ```
    ///
    /// and, because `M` is PD, `ker(M ⊗ Σ_t S_t) = ℝ^{K−1} ⊗ ker(Σ_t S_t)` —
    /// the unpenalized columns of the shared design, replicated across the
    /// active classes. Every positive combination `Σ λ_{t,c} (r_c r_cᵀ) ⊗ S_t`
    /// has the SAME kernel, so this aggregate answers "which directions does the
    /// smoothing reach" without knowing a single λ; it is therefore constant in
    /// both `β` and `ρ`, which is what keeps the Jeffreys derivative tower valid
    /// unchanged.
    ///
    /// Built directly rather than by summing `equivariant_class_penalty_specs`,
    /// which materialises `K · T` dense `(K−1)P`-square matrices and is called
    /// on paths that run per inner-Newton cycle: this is one `P`-square sum and
    /// one `(K−1)`-square metric.
    fn jeffreys_span_aggregate_penalty(&self) -> Result<Option<Array2<f64>>, String> {
        if self.penalties.is_empty() {
            // No penalized component: nothing is reached, and the span stays the
            // full identifiable one exactly as before.
            return Ok(None);
        }
        let p = self.design.ncols();
        let m = self.active_classes();
        let mut term_sum = Array2::<f64>::zeros((p, p));
        for penalty in self.penalties.iter() {
            let dense = penalty.to_dense();
            if dense.dim() != (p, p) {
                return Err(format!(
                    "multinomial Jeffreys span aggregate: penalty component is {:?}, expected \
                     ({p}, {p})",
                    dense.dim()
                ));
            }
            term_sum += &dense;
        }
        let metric = centered_class_metric(m, self.total_classes);
        Ok(Some(kronecker_product(&metric, &term_sum)))
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        // H = X^T W(β) X with W depending on softmax probabilities of β.
        true
    }

    fn inner_coefficient_objective_is_globally_convex(&self) -> bool {
        // The ordinary multinomial negative log-likelihood has Fisher Hessian
        // Xᵀ(diag(p) - ppᵀ)X ≽ 0, and every smoothing penalty is PSD. The
        // Jeffreys prior is not covered by that convexity proof, so armed Firth
        // fits retain the anchored continuation while the unbiased separation
        // probe bypasses it.
        self.joint_jeffreys_term_strength == 0.0
    }

    fn pseudo_logdet_mode(&self) -> PseudoLogdetMode {
        // A Laplace approximation exists only at a strict local coefficient
        // mode. The reference-coded softmax gauge is removed structurally and
        // the inner KKT certificate is minted on that identifiable span, so its
        // accepted penalized Hessian must be positive definite. Price the exact
        // determinant there; never turn a singular mode or saddle into a
        // different objective through pseudo-spectral flooring.
        PseudoLogdetMode::PositiveDefinite
    }

    fn has_explicit_joint_hessian(&self) -> bool {
        true
    }

    fn inner_coefficient_hessian_hvp_available(&self, specs: &[ParameterBlockSpec]) -> bool {
        self.specs_match_workspace_shape(specs)
    }

    fn inner_joint_workspace_gradient_available(&self, specs: &[ParameterBlockSpec]) -> bool {
        self.specs_match_workspace_shape(specs)
    }

    fn inner_joint_workspace_log_likelihood_available(&self, specs: &[ParameterBlockSpec]) -> bool {
        self.specs_match_workspace_shape(specs)
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let eta = self.collect_eta_matrix(block_states)?;
        let (log_lik, fisher, grad_eta_logl) = self.evaluate_row_kernels(eta.view())?;
        let working_sets = self.assemble_block_diagonal_working_sets(&fisher, &grad_eta_logl)?;
        Ok(FamilyEvaluation {
            log_likelihood: log_lik,
            blockworking_sets: working_sets,
        })
    }

    fn log_likelihood_only(&self, block_states: &[ParameterBlockState]) -> Result<f64, String> {
        let eta = self.collect_eta_matrix(block_states)?;
        self.likelihood
            .log_lik(eta.view(), self.y_one_hot.view())
            .map_err(|error| error.to_string())
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        let eta = self.collect_eta_matrix(block_states)?;
        let (_, fisher, _) = self.evaluate_row_kernels(eta.view())?;
        let hessian = self.assemble_joint_hessian(&fisher)?;
        Ok(Some(hessian))
    }

    /// The rounding the Jeffreys information `H = Σ_n x_n x_nᵀ ⊗ W_n` carries, with
    /// `W_n = w_n(diag(p) − p pᵀ)` on the active classes, entrywise and to first order.
    ///
    /// With `t_b = η_b − s` the centred logits (reference `−s`) and `δt` their error,
    /// `d log p_a = dt_a − Σ_b p_b dt_b`, so the logits move `p_a` by at most
    /// `2(1 − p_a)·(δt + u)` relatively (each mass's own `exp` rounding enters the same
    /// way), and the normalizer, its reciprocal and the product add `γ_{M+3}`
    /// unscaled. `δt ≤ 2·max_a e_a + u·max_b|t_b|`, where `e_a ≤ γ_{P+1}·Σ_j|X_nj β_aj|
    /// + u|η_a|` is the predictor's own formation. Then `1 − p_a` is off by
    /// `p_a ρ_a + u(1 − p_a)`, and
    ///
    /// ```text
    /// |δW_aa| ≤ w·( 2γ_{M+3}·p_a + p_a(1 − p_a)·(4(δt + u) + 3u) )
    /// |δW_ab| ≤ w·p_a p_b·( 4(δt + u) + 2γ_{M+3} + 3u ),   a ≠ b.
    /// ```
    ///
    /// The `2γ_{M+3}·p_a` floor is what survives on a saturated row: `W_aa` is
    /// `O(e^{−|η|})` there but formed as `p_a(1 − p_a)` with `p_a` rounded at `u`.
    /// [`dense_block_xtwx`] sums the `n` rows after two products and the off-diagonal
    /// average, `γ_{n+4}·Σ_n |x_nj x_nk|·|W_n,ab|`. The band is both, summed with
    /// `|X|` by the same kernel.
    fn joint_jeffreys_information_assembly_band_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Array2<f64>>, String> {
        self.check_spec_coefficient_width(specs, "Jeffreys information assembly band")?;
        let eta = self.collect_eta_matrix(block_states)?;
        let n = self.weights.len();
        let p = self.design.ncols();
        let m = self.active_classes();
        let u = gam_linalg::roundoff::UNIT_ROUNDOFF;
        let predictor_growth = gam_linalg::roundoff::accumulation_growth(p + 1);
        let normalizer_growth = gam_linalg::roundoff::accumulation_growth(m + 3);
        let sum_growth = gam_linalg::roundoff::accumulation_growth(n + 4);
        let design = self.design.as_standard_layout();
        let mut row_bands = Array3::<f64>::zeros((n, m, m));
        let mut eta_row = vec![0.0_f64; m];
        let mut probabilities = vec![0.0_f64; m + 1];
        for row in 0..n {
            let weight = self.weights[row];
            if weight == 0.0 {
                continue;
            }
            let mut predictor_error = 0.0_f64;
            for (a, state) in block_states.iter().enumerate() {
                eta_row[a] = eta[[row, a]];
                let magnitude: f64 = (0..p)
                    .map(|j| (design[[row, j]] * state.beta[j]).abs())
                    .sum();
                predictor_error =
                    predictor_error.max(predictor_growth * magnitude + u * eta_row[a].abs());
            }
            let (shift, _) = multinomial_logit_probabilities_into(&eta_row, &mut probabilities);
            let centred_magnitude = eta_row
                .iter()
                .map(|logit| (logit - shift).abs())
                .fold(shift.abs(), f64::max);
            let centred_error = 2.0 * predictor_error + u * centred_magnitude;
            let logit_share = 4.0 * (centred_error + u);
            for a in 0..m {
                let p_a = probabilities[a];
                for b in 0..m {
                    let p_b = probabilities[b];
                    row_bands[[row, a, b]] = weight
                        * if a == b {
                            let curvature = p_a * (1.0 - p_a);
                            sum_growth * curvature
                                + 2.0 * normalizer_growth * p_a
                                + curvature * (logit_share + 3.0 * u)
                        } else {
                            p_a * p_b
                                * (sum_growth + logit_share + 2.0 * normalizer_growth + 3.0 * u)
                        };
                }
            }
        }
        let abs_design = design.mapv(f64::abs);
        dense_block_xtwx(abs_design.view(), row_bands.view(), None)
            .map(Some)
            .map_err(|e| format!("MultinomialFamily Jeffreys information assembly band: {e}"))
    }

    fn exact_newton_joint_gradient_evaluation(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<ExactNewtonJointGradientEvaluation>, String> {
        self.check_spec_coefficient_width(specs, "joint gradient")?;
        let eta = self.collect_eta_matrix(block_states)?;
        let (log_lik, grad_eta_logl) = self
            .likelihood
            .value_gradient(eta.view(), self.y_one_hot.view())
            .map_err(|error| error.to_string())?;
        let gradient = self.assemble_joint_gradient(&grad_eta_logl);
        Ok(Some(ExactNewtonJointGradientEvaluation {
            log_likelihood: log_lik,
            gradient,
        }))
    }

    fn exact_newton_joint_hessian_workspace(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Arc<dyn ExactNewtonJointHessianWorkspace>>, String> {
        self.check_spec_coefficient_width(specs, "joint Hessian workspace")?;
        // The gradient and every derivative operator read the probabilities frozen here.
        let eta = self.collect_eta_matrix(block_states)?;
        let probs = self.row_probabilities(eta.view());
        Ok(Some(Arc::new(MultinomialHessianWorkspace {
            family: self.clone(),
            block_states: block_states.to_vec(),
            eta,
            probs,
            projection_cache: Arc::new(gam_runtime::resource::RayonSafeOnce::new()),
            gradient_pass: gam_runtime::resource::RayonSafeOnce::new(),
        })))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.information_derivative(block_states, &[d_beta_flat]).map(Some)
    }

    fn jeffreys_rotated_first_derivative(
        &self,
    ) -> Option<&dyn JeffreysRotatedFirstDerivative> {
        Some(self)
    }

    fn joint_jeffreys_information_second_directional_rotated_all_axes_each_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        directions: &[Array1<f64>],
        basis: ArrayView2<'_, f64>,
        consume: &mut dyn FnMut(usize, Array2<f64>) -> Result<(), String>,
    ) -> Result<bool, String> {
        // The row probabilities belong to the snapshot, so the directions share them (#1082).
        self.check_spec_coefficient_width(specs, "second information derivatives")?;
        let eta = self.collect_eta_matrix(block_states)?;
        let probabilities = self.row_probabilities(eta.view());
        for (index, direction) in directions.iter().enumerate() {
            consume(index, self.rotated_axis_derivatives(&probabilities, &[direction], basis)?)?;
        }
        Ok(true)
    }

    fn jeffreys_third_information_derivative(
        &self,
    ) -> Option<&dyn JeffreysThirdInformationDerivative> {
        Some(self)
    }

    fn joint_jeffreys_information_contracted_trace_hessian_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: &Array2<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.check_spec_coefficient_width(specs, "contracted Jeffreys-information trace Hessian")?;
        let eta = self.collect_eta_matrix(block_states)?;
        self.contracted_fisher_trace_hessian(eta.view(), weight)
            .map(Some)
    }

    fn exact_newton_joint_hessiansecond_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.information_derivative(block_states, &[d_beta_u_flat, d_beta_v_flat]).map(Some)
    }
}

/// Workspace holding a frozen `(family, β)` snapshot from which the outer
/// exact-Newton driver pulls dense and directional-derivative
/// views of the joint penalized Hessian.
///
/// Equivalent in spirit to `LatentHessianWorkspace` in
/// [`crate::survival::latent`]; the multinomial case keeps a
/// single workspace type because the family has no per-block
/// configuration to specialise on.
struct MultinomialHessianWorkspace {
    family: MultinomialFamily,
    block_states: Vec<ParameterBlockState>,
    /// Frozen active logits. Values cannot be reconstructed from probabilities
    /// after tail underflow, so the canonical row expression retains them for
    /// exact value/gradient workspace queries.
    eta: Array2<f64>,
    /// Per-row softmax probabilities `(N, K)` (including the reference column
    /// at index `K − 1`), frozen at the construction `β`. The Fisher block and
    /// its derivatives are functions of these alone.
    probs: Array2<f64>,
    /// One exact class-projected factor shared by every first- and
    /// second-directional operator built from this frozen workspace. The outer
    /// trace kernels query all directional operators with the same factor, so
    /// `X·F_a` is workspace geometry, not direction-specific work.
    projection_cache: Arc<gam_runtime::resource::RayonSafeOnce<MultinomialClassProjection>>,
    /// The value, gradient and gradient accumulation at the frozen state, from
    /// one pass of [`MultinomialFamily::joint_loglik_and_gradient_from_probs`],
    /// so the accumulation always describes the gradient the solve read.
    gradient_pass: gam_runtime::resource::RayonSafeOnce<Result<MultinomialGradientPass, String>>,
}

/// The joint log-likelihood, its gradient and that gradient's accumulation
/// (#2976), formed in one row pass.
struct MultinomialGradientPass {
    log_likelihood: f64,
    gradient: Array1<f64>,
    accumulation: GradientAccumulation,
}

impl MultinomialHessianWorkspace {
    fn gradient_pass(&self) -> Result<&MultinomialGradientPass, String> {
        self.gradient_pass
            .get_or_compute(|| {
                self.family
                    .joint_loglik_and_gradient_from_probs(self.eta.view(), self.probs.view())
            })
            .as_ref()
            .map_err(Clone::clone)
    }
}

impl ExactNewtonJointHessianWorkspace for MultinomialHessianWorkspace {
    fn hessian_dense(&self) -> Result<Option<Array2<f64>>, String> {
        self.family.exact_newton_joint_hessian(&self.block_states)
    }

    fn joint_log_likelihood_evaluation(&self) -> Result<Option<f64>, String> {
        Ok(Some(self.gradient_pass()?.log_likelihood))
    }

    fn joint_gradient_evaluation(
        &self,
    ) -> Result<Option<ExactNewtonJointGradientEvaluation>, String> {
        let pass = self.gradient_pass()?;
        Ok(Some(ExactNewtonJointGradientEvaluation {
            log_likelihood: pass.log_likelihood,
            gradient: pass.gradient.clone(),
        }))
    }

    fn joint_gradient_accumulation(&self) -> Result<Option<GradientAccumulation>, String> {
        let accumulation = &self.gradient_pass()?.accumulation;
        Ok(Some(GradientAccumulation {
            accumulation_depth: accumulation.accumulation_depth,
            absolute_sums: accumulation.absolute_sums.clone(),
        }))
    }

    fn directional_derivative(
        &self,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.family
            .exact_newton_joint_hessian_directional_derivative(&self.block_states, d_beta_flat)
    }

    fn directional_derivative_operator(
        &self,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Arc<dyn HyperOperator>>, String> {
        // #932 cutover: the matrix-free `MultinomialDirectionalHyperOperator` is
        // the sole production path. It stores only the per-row `M×M` Fisher jet
        // and contracts against the design on the fly, never materializing the
        // dense `(M·P)×(M·P)` block matrix nor paying the generic dense
        // projection — the multinomial analogue of the primary-GLM matrix-free
        // `trace_projected_factor_all_axes_with_xf`.
        //
        // The single-direction hook is what the outer Hessian's per-pair IFT
        // correction calls, once per ρ pair. Left to the
        // trait default it wrapped `directional_derivative`, a dense
        // `dense_block_xtwx` assembly over every row for every pair (#1082).
        self.family
            .information_derivative_operator(
                self.probs.view(),
                &[d_beta_flat],
                Arc::clone(&self.projection_cache),
            )
            .map(|op| Some(Arc::new(op) as Arc<dyn HyperOperator>))
    }

    fn directional_derivative_operators(
        &self,
        d_beta_flats: &[Array1<f64>],
    ) -> Result<Vec<Option<Arc<dyn HyperOperator>>>, String> {
        d_beta_flats
            .par_iter()
            .map(|direction| self.directional_derivative_operator(direction))
            .collect()
    }

    fn second_directional_derivative(
        &self,
        d_beta_u: &Array1<f64>,
        d_beta_v: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.family
            .exact_newton_joint_hessiansecond_directional_derivative(
                &self.block_states,
                d_beta_u,
                d_beta_v,
            )
    }

    fn second_directional_derivative_operator(
        &self,
        d_beta_u: &Array1<f64>,
        d_beta_v: &Array1<f64>,
    ) -> Result<Option<Arc<dyn HyperOperator>>, String> {
        // #932 cutover: matrix-free second-directional operator is the sole
        // production path, for the per-pair single-pair hook too (see
        // `directional_derivative_operator`).
        self.family
            .information_derivative_operator(
                self.probs.view(),
                &[d_beta_u, d_beta_v],
                Arc::clone(&self.projection_cache),
            )
            .map(|op| Some(Arc::new(op) as Arc<dyn HyperOperator>))
    }

    fn second_directional_derivative_operators(
        &self,
        d_beta_pairs: &[(Array1<f64>, Array1<f64>)],
    ) -> Result<Vec<Option<Arc<dyn HyperOperator>>>, String> {
        d_beta_pairs
            .par_iter()
            .map(|(u, v)| self.second_directional_derivative_operator(u, v))
            .collect()
    }
}

/// Exact key and value for the workspace-wide `X·F_a` projection.
///
/// The factor itself is retained rather than represented by a hash: trace
/// geometry is a numerical contract, so a cache hit must be collision-free.
/// `projected` is separately reference-counted because every directional
/// operator consumes it concurrently.
struct MultinomialClassProjection {
    factor: Array2<f64>,
    projected: Arc<Array2<f64>>,
}

impl MultinomialClassProjection {
    fn matches(&self, factor: &Array2<f64>) -> bool {
        self.factor.dim() == factor.dim()
            && self
                .factor
                .iter()
                .zip(factor.iter())
                .all(|(&cached, &requested)| cached.to_bits() == requested.to_bits())
    }
}

/// Matrix-free directional / second-directional joint-Hessian operator for the
/// multinomial-logit family (issue #932) — the sole production path for the
/// outer-Hessian directional terms (the dense `DenseMatrixHyperOperator`
/// assembly was cut over to this operator).
///
/// The dense form would materialize the full `(M·P)×(M·P)` block matrix
///
/// ```text
///   B_d[(a,i),(b,j)] = Σ_row Ĵ[row,a,b] · X[row,i] · X[row,j]
/// ```
///
/// (an `O(N·M²·P²)` assembly) and then runs the generic dense projection
/// `Fᵀ B_d F` (an `O((M·P)²·rank)` GEMM pair). This operator instead stores only
/// the cheap per-row `M×M` Fisher jet `Ĵ` (`O(N·M²)`) and contracts against the
/// design on the fly: precompute
/// `X·F` once per projection, contract per row over the `M×M` jet, and never
/// build the `(M·P)²` matrix or pay the dense projection. The projected matrix is
///
/// ```text
///   (Fᵀ B_d F)[k,l] = Σ_row Σ_{a,b} Ĵ[row,a,b] · g[row,a,k] · g[row,b,l],
///   where  g[row,a,k] = Σ_i X[row,i] · F[a·P+i, k].
/// ```
///
/// `is_implicit()` is `false` so the outer kernel treats this exactly like the
/// dense operator it replaces — the exact projected/trace path, never the
/// stochastic Hutch++ estimator (which would violate the ≤1e-10 contract).
struct MultinomialDirectionalHyperOperator {
    /// Shared `N×P` design (zero-copy clone of the family's `Arc`).
    design: Arc<Array2<f64>>,
    /// Per-row `M×M` Fisher-derivative jet `Ĵ[row]` (symmetric in `a,b`).
    jet: Array3<f64>,
    /// Active class count `M = K−1`.
    m: usize,
    /// Per-class feature count `P`.
    p: usize,
    /// Shared workspace cache for the factor projection. `RayonSafeOnce`
    /// computes outside its publication lock, so the nested BLAS/Rayon
    /// projection cannot deadlock a parallel operator batch.
    projection_cache: Arc<gam_runtime::resource::RayonSafeOnce<MultinomialClassProjection>>,
}

impl MultinomialDirectionalHyperOperator {
    /// Compute `G_a = X F_a` for every active-class block `F_a` and stack the
    /// results class-major as an `(M*N) × rank` matrix.
    ///
    /// Every projection surface uses this same contraction.  Keeping it in a
    /// dense matrix multiply avoids repeating `N*M*rank` scalar dot products
    /// through bounds-checked ndarray indexing in debug/quality builds.
    fn compute_projected_design_by_class(&self, factor: &Array2<f64>) -> Array2<f64> {
        let dim = self.m * self.p;
        assert_eq!(factor.nrows(), dim);
        let n = self.design.nrows();
        let rank = factor.ncols();
        let mut projected = Array2::<f64>::zeros((self.m * n, rank));
        for class in 0..self.m {
            let factor_block = factor.slice(ndarray::s![class * self.p..(class + 1) * self.p, ..]);
            let class_projection = fast_ab(self.design.as_ref(), &factor_block);
            projected
                .slice_mut(ndarray::s![class * n..(class + 1) * n, ..])
                .assign(&class_projection);
        }
        projected
    }

    /// Return the exact class-projected factor, sharing the workspace result
    /// when the requested factor is bit-identical. A later distinct factor is
    /// computed directly: a single frozen outer evaluation has one canonical
    /// projection factor, while retaining exact behavior for diagnostic calls
    /// that intentionally query several factors through the same workspace.
    fn projected_design_by_class(&self, factor: &Array2<f64>) -> Arc<Array2<f64>> {
        if let Some(cached) = self.projection_cache.get() {
            return if cached.matches(factor) {
                Arc::clone(&cached.projected)
            } else {
                Arc::new(self.compute_projected_design_by_class(factor))
            };
        }

        let cached = self
            .projection_cache
            .get_or_compute(|| MultinomialClassProjection {
                factor: factor.clone(),
                projected: Arc::new(self.compute_projected_design_by_class(factor)),
            });
        if cached.matches(factor) {
            Arc::clone(&cached.projected)
        } else {
            Arc::new(self.compute_projected_design_by_class(factor))
        }
    }

    /// Apply each row's `M × M` Fisher jet to the class axis of stacked
    /// projected designs.
    fn apply_jet_to_projected_design(&self, projected: &Array2<f64>) -> Array2<f64> {
        let n = self.design.nrows();
        let rank = projected.ncols();
        assert_eq!(projected.nrows(), self.m * n);
        let projected_values = projected
            .as_slice()
            .expect("class-projected design is standard-layout");
        let jet_values = self
            .jet
            .as_slice()
            .expect("directional Fisher jet is standard-layout");
        let mut weighted = Array2::<f64>::zeros(projected.raw_dim());
        let weighted_values = weighted
            .as_slice_mut()
            .expect("weighted class-projected design is standard-layout");

        for class in 0..self.m {
            for row in 0..n {
                let target = (class * n + row) * rank;
                for source_class in 0..self.m {
                    let weight = jet_values[(row * self.m + class) * self.m + source_class];
                    let source = (source_class * n + row) * rank;
                    for column in 0..rank {
                        weighted_values[target + column] +=
                            weight * projected_values[source + column];
                    }
                }
            }
        }
        weighted
    }
}

impl HyperOperator for MultinomialDirectionalHyperOperator {
    fn dim(&self) -> usize {
        self.m * self.p
    }

    fn as_any(&self) -> &(dyn std::any::Any + 'static) {
        self
    }

    fn is_implicit(&self) -> bool {
        false
    }

    fn mul_vec(&self, v: &Array1<f64>) -> Array1<f64> {
        let dim = self.m * self.p;
        assert_eq!(v.len(), dim);
        let n = self.design.nrows();
        let (m, p) = (self.m, self.p);
        let design = self.design.as_standard_layout();
        let design_values = design
            .as_slice()
            .expect("standard-layout multinomial design is contiguous");
        let jet = self.jet.as_standard_layout();
        let jet_values = jet
            .as_slice()
            .expect("standard-layout directional Fisher jet is contiguous");
        let v = v.as_standard_layout();
        let v_values = v
            .as_slice()
            .expect("standard-layout directional-operator input is contiguous");
        let mut out = Array1::<f64>::zeros(dim);
        let out_values = out
            .as_slice_mut()
            .expect("fresh directional-operator output is contiguous");
        let mut t = vec![0.0_f64; m];
        let mut u = vec![0.0_f64; m];
        for row in 0..n {
            // t[b] = X[row] · v_block_b
            for b in 0..m {
                let base = b * p;
                let mut acc = 0.0_f64;
                for i in 0..p {
                    acc += design_values[row * p + i] * v_values[base + i];
                }
                t[b] = acc;
            }
            // u[a] = Σ_b Ĵ[row,a,b] · t[b]
            for a in 0..m {
                let mut acc = 0.0_f64;
                for b in 0..m {
                    acc += jet_values[(row * m + a) * m + b] * t[b];
                }
                u[a] = acc;
            }
            // out[a·P+i] += u[a] · X[row,i]
            for a in 0..m {
                let ua = u[a];
                if ua == 0.0 {
                    continue;
                }
                let base = a * p;
                for i in 0..p {
                    out_values[base + i] += ua * design_values[row * p + i];
                }
            }
        }
        out
    }

    fn projected_matrix(&self, factor: &Array2<f64>) -> Array2<f64> {
        let dim = self.m * self.p;
        assert_eq!(factor.nrows(), dim);
        // With class-major row stacking this is exactly
        //
        //   Σ_a G_aᵀ (Σ_b diag(J_ab) G_b) = Fᵀ B_d F.
        //
        // The former scalar loop recomputed every X·F block one row and one
        // rank coordinate at a time, then accumulated the rank² result through
        // bounds-checked indexing.  These two matrix products implement the
        // algebra stated in the operator's contract directly.
        let projected = self.projected_design_by_class(factor);
        let weighted = self.apply_jet_to_projected_design(projected.as_ref());
        fast_atb(projected.as_ref(), &weighted)
    }

    fn trace_projected_factor(&self, factor: &Array2<f64>) -> f64 {
        // tr(Fᵀ B_d F) = Σ_row Σ_a,b J[row,a,b] <G[row,a],G[row,b]>.
        //
        // A trace has only `rank` diagonal terms.  Materializing the complete
        // `rank × rank` projection here made this nominally matrix-free
        // operation O(N*M*rank²), dominating the penguins quality fit.  The
        // direct contraction is exact and costs O(N*M²*rank).
        let dim = self.m * self.p;
        assert_eq!(factor.nrows(), dim);
        let projected = self.projected_design_by_class(factor);
        let projected_values = projected
            .as_slice()
            .expect("class-projected design is standard-layout");
        let jet_values = self
            .jet
            .as_slice()
            .expect("directional Fisher jet is standard-layout");
        let n = self.design.nrows();
        let rank = factor.ncols();
        let mut trace = 0.0_f64;
        for row in 0..n {
            for class in 0..self.m {
                let left = (class * n + row) * rank;
                for source_class in 0..self.m {
                    let right = (source_class * n + row) * rank;
                    let mut dot = 0.0_f64;
                    for column in 0..rank {
                        dot += projected_values[left + column] * projected_values[right + column];
                    }
                    trace += jet_values[(row * self.m + class) * self.m + source_class] * dot;
                }
            }
        }
        trace
    }

    fn to_dense(&self) -> Array2<f64> {
        // B_d[(a,i),(b,j)] = Σ_row Ĵ[row,a,b] · X[row,i] · X[row,j].
        let dim = self.m * self.p;
        let design = self.design.view();
        let n = design.nrows();
        let (m, p) = (self.m, self.p);
        let mut out = Array2::<f64>::zeros((dim, dim));
        for row in 0..n {
            for a in 0..m {
                for b in 0..m {
                    let jab = self.jet[[row, a, b]];
                    if jab == 0.0 {
                        continue;
                    }
                    let ra = a * p;
                    let rb = b * p;
                    for i in 0..p {
                        let xi = design[[row, i]];
                        if xi == 0.0 {
                            continue;
                        }
                        let scaled = jab * xi;
                        for j in 0..p {
                            out[[ra + i, rb + j]] += scaled * design[[row, j]];
                        }
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom_family::{BlockwiseFitOptions, fit_custom_family_fixed_log_lambdas};
    use gam_linalg::roundoff::accumulation_growth;
    use gam_problem::DenseMatrixHyperOperator;
    use ndarray::{Axis, array, s};

    fn one_hot(rows: usize, classes: usize, class: impl Fn(usize) -> usize) -> Array2<f64> {
        Array2::from_shape_fn((rows, classes), |(row, c)| f64::from(u8::from(class(row) == c)))
    }

    /// A family on a smooth design with `terms` penalties, of which the `t`-th leaves `t` columns
    /// free.
    fn weighted_family(
        n: usize,
        p: usize,
        k: usize,
        terms: usize,
        weights: Array1<f64>,
    ) -> MultinomialFamily {
        let design = Array2::from_shape_fn((n, p), |(i, j)| {
            0.7 * ((i + 1) as f64 * 0.31 + j as f64 * 0.53).sin() - 0.2 * j as f64
        });
        let penalties = (0..terms)
            .map(|t| {
                let diagonal = Array1::from_shape_fn(p, |j| f64::from(u8::from(j >= t)));
                PenaltyMatrix::Dense(Array2::from_diag(&diagonal))
            })
            .collect();
        let response = one_hot(n, k, |row| row % k);
        MultinomialFamily::new(response, weights, k, Arc::new(design), Arc::new(penalties))
            .expect("a valid family")
    }

    fn family(n: usize, p: usize, k: usize, terms: usize) -> MultinomialFamily {
        weighted_family(n, p, k, terms, Array1::ones(n))
    }

    fn states_at(family: &MultinomialFamily, betas: &[Array1<f64>]) -> Vec<ParameterBlockState> {
        betas
            .iter()
            .map(|beta| ParameterBlockState { beta: beta.clone(), eta: family.design.dot(beta) })
            .collect()
    }

    fn sample_betas(family: &MultinomialFamily, scale: f64) -> Vec<Array1<f64>> {
        (0..family.active_classes())
            .map(|a| {
                Array1::from_shape_fn(family.design.ncols(), |i| {
                    scale * (0.41 * (a + 1) as f64 - 0.23 * i as f64 + 0.13).sin()
                })
            })
            .collect()
    }

    fn moved(betas: &[Array1<f64>], along: &Array1<f64>, by: f64) -> Vec<Array1<f64>> {
        let p = betas[0].len();
        betas
            .iter()
            .enumerate()
            .map(|(a, beta)| {
                Array1::from_shape_fn(p, |i| beta[i] + by * along[a * p + i])
            })
            .collect()
    }

    /// The gradient `Xᵀw(p − y)` of the negative log likelihood, class after class, written out
    /// from the probabilities.
    fn score(family: &MultinomialFamily, states: &[ParameterBlockState]) -> Array1<f64> {
        let eta = family.collect_eta_matrix(states).expect("one predictor per class");
        let probabilities = family.row_probabilities(eta.view());
        let residual = Array2::from_shape_fn(eta.dim(), |(row, a)| {
            family.weights[row] * (probabilities[[row, a]] - family.y_one_hot[[row, a]])
        });
        family.design.t().dot(&residual).t().iter().copied().collect()
    }

    /// The value, gradient and Hessian of a row and the Hessian's derivatives along `v` and along
    /// `u` and `v`: by the generic jet of the row's likelihood, and as a fit reads them (#932). The
    /// family has this one row and the design `1`, so its coefficients are the logits.
    fn assert_row_is_its_jet<const M: usize>(
        eta: [f64; M],
        response: &[f64],
        weight: f64,
        u: [f64; M],
        v: [f64; M],
    ) {
        use gam_math::jet_tower::{
            program_fourth_contracted, program_row_kernel, program_third_contracted,
        };
        let program = MultinomialLogitRowProgram::new(&eta, response, weight).expect("a valid row");
        let (value, gradient, hessian) =
            program_row_kernel::<M, _>(&program, 0).expect("the jet of a row");
        let third = program_third_contracted(&program, 0, &v).expect("the jet of a row");
        let fourth = program_fourth_contracted(&program, 0, &u, &v).expect("the jet of a row");
        let jet: Vec<f64> = std::iter::once(value)
            .chain(gradient)
            .chain([hessian, third, fourth].into_iter().flatten().flatten())
            .collect();

        let row = |values: &[f64]| {
            Array2::from_shape_vec((1, values.len()), values.to_vec()).expect("one row")
        };
        let family = MultinomialFamily::new(
            row(response),
            array![weight],
            M + 1,
            Arc::new(array![[1.0]]),
            Arc::new(Vec::new()),
        )
        .expect("a valid family");
        let logits = row(&eta);
        let (log_likelihood, fisher, slope) =
            family.evaluate_row_kernels(logits.view()).expect("finite logits");
        let probabilities = family.row_probabilities(logits.view());
        let (u, v) = (Array1::from(u.to_vec()), Array1::from(v.to_vec()));
        let derivative = |along: &[&Array1<f64>]| {
            family.fisher_derivative_rows(probabilities.view(), along).expect("one logit per class")
        };
        let read: Vec<f64> = std::iter::once(-log_likelihood)
            .chain(slope.iter().map(|x| -x))
            .chain(fisher)
            .chain(derivative(&[&v]))
            .chain(derivative(&[&u, &v]))
            .collect();

        assert_eq!(jet.len(), read.len());
        for (index, (jet, read)) in jet.iter().zip(&read).enumerate() {
            assert!(
                (jet - read).abs() <= 1.0e-12 * (1.0 + jet.abs()),
                "entry {index} at {eta:?}: the jet gives {jet}, the family {read}"
            );
        }
    }

    #[test]
    fn a_row_is_its_jet() {
        fn moderate_logits<const M: usize>() {
            for trial in 0..24 {
                let at = |salt: usize| {
                    std::array::from_fn(|a| 2.0 * ((17 * trial + 5 * salt + a) as f64 * 1.7).sin())
                };
                let response: Vec<f64> =
                    (0..=M).map(|c| f64::from(u8::from(c == trial % (M + 1)))).collect();
                let weight = 0.25 + 0.09 * trial as f64;
                assert_row_is_its_jet::<M>(at(0), &response, weight, at(1), at(2));
            }
        }
        moderate_logits::<2>();
        moderate_logits::<3>();
        moderate_logits::<6>();
        // Probabilities that round to zero or one, a response that isn't one class, and a row
        // without weight.
        for (eta, response, weight) in [
            ([1_000.0, -1_000.0, -750.0], [0.0, 0.0, 0.0, 1.0], 1.25),
            ([-1_000.0, -900.0, -800.0], [0.0, 0.0, 1.0, 0.0], 0.75),
            ([1_000.0, 1_000.0, -1_000.0], [0.2, 0.3, 0.1, 0.4], 2.0),
            ([f64::MAX, -f64::MAX, 0.0], [1.0, 0.0, 0.0, 0.0], 1.0),
            ([f64::MAX, -f64::MAX, 0.0], [0.0, 0.0, 0.0, 1.0], 0.0),
        ] {
            assert_row_is_its_jet(eta, &response, weight, [-0.3, 0.9, 0.2], [0.7, -0.4, 1.1]);
        }
    }

    #[test]
    fn a_family_refuses_other_shapes() {
        let one_class = MultinomialFamily::new(
            array![[1.0], [1.0]],
            Array1::ones(2),
            1,
            Arc::new(array![[1.0], [1.0]]),
            Arc::new(Vec::new()),
        );
        assert!(one_class.is_err());
        let family = family(4, 2, 3, 1);
        assert!(family.collect_eta_matrix(&states_at(&family, &[Array1::zeros(2)])).is_err());
    }

    /// The gauge priority falls with the class, so that a direction the classes share stays with
    /// the class farthest from the reference.
    #[test]
    fn every_class_is_one_block_of_the_shared_design() {
        let family = family(8, 3, 5, 2);
        let specs = family.build_block_specs();
        assert_eq!(specs.len(), 4);
        assert_eq!(family.beta_flat_dim(), 12);
        for (a, spec) in specs.iter().enumerate() {
            assert_eq!(spec.name, format!("class_{a}"));
            assert_eq!((spec.design.nrows(), spec.design.ncols()), (8, 3));
            assert!(spec.penalties.is_empty() && spec.initial_log_lambdas.is_empty());
        }
        assert!(specs.windows(2).all(|pair| pair[0].gauge_priority > pair[1].gauge_priority));

        let start = vec![Array1::zeros(3); 4];
        let evaluation = family.evaluate(&states_at(&family, &start)).expect("finite logits");
        assert_eq!(evaluation.blockworking_sets.len(), 4);
        assert!((evaluation.log_likelihood + 8.0 * 5.0_f64.ln()).abs() < 1.0e-12);
    }

    /// The family assembles from the design it was built with, so a block keeps its width where the
    /// audit finds a column in the span of two others (#2744).
    #[test]
    fn a_rank_deficient_design_keeps_its_width() {
        use gam_custom_family::identifiability::canonical::canonicalize_for_identifiability_with_operating_scalars;
        let mut family = family(48, 4, 3, 1);
        let mut design = (*family.design).clone();
        let mixed = &design.column(0) * 0.75 + &design.column(1) * 0.5;
        design.column_mut(3).assign(&mixed);
        family.design = Arc::new(design);
        let specs = family.build_block_specs();
        let spanning = vec![gam_problem::CoefficientCoordinate::Spanning; specs.len()];
        let canonical =
            canonicalize_for_identifiability_with_operating_scalars(&specs, &spanning, None, &[])
                .expect("a deficient design is not refused");
        assert!(!canonical.audit.dropped_columns.is_empty(), "nothing was deficient");
        for spec in &canonical.reduced_specs {
            assert_eq!(spec.design.ncols(), 4, "{}", spec.name);
        }
        family.check_spec_coefficient_width(&canonical.reduced_specs, "the test").expect("its width");
    }

    /// Term `t` smooths class `c` by `γ_cᵀS_tγ_c` on the functions about their mean over all
    /// classes, each with its own `λ` (#1855). So the choice of the reference moves no penalty and
    /// only changes their order (#1587). Two classes are equally far from their mean and share one.
    #[test]
    fn a_class_is_smoothed_about_the_mean_of_all_classes() {
        let p = 5;
        for (k, terms) in [(2, 2), (3, 1), (4, 3)] {
            let family = family(9, p, k, terms);
            let specs = family.joint_penalty_specs().expect("penalties");
            assert_eq!(specs.len(), family.joint_smoothing_dimension());
            for spec in &specs {
                spec.validate().expect("the null space it declares");
            }
            let functions =
                Array2::from_shape_fn((k, p), |(c, j)| ((3 * c + 2 * j + 1) as f64).sin());
            let centred = &functions - &functions.mean_axis(Axis(0)).expect("classes");
            for reference in 0..k {
                let classes: Vec<usize> =
                    (0..k).filter(|&c| c != reference).chain([reference]).collect();
                let beta: Array1<f64> = classes[..k - 1]
                    .iter()
                    .flat_map(|&c| &functions.row(c) - &functions.row(reference))
                    .collect();
                for (index, spec) in specs.iter().enumerate() {
                    let (term, smoothed) = if k == 2 {
                        (index, &classes[..])
                    } else {
                        (index / k, &classes[index % k..index % k + 1])
                    };
                    assert_eq!(spec.group, Some(term));
                    let expected: f64 = smoothed
                        .iter()
                        .map(|&c| centred.slice(s![c, term..]).mapv(|x| x * x).sum())
                        .sum();
                    let found = beta.dot(&spec.matrix.dot(&beta));
                    assert!(
                        (found - expected).abs() <= 1.0e-12,
                        "{k} classes, reference {reference}, penalty {index}: {found} against \
                         {expected}"
                    );
                }
            }
        }
    }

    /// The likelihood and the penalties are convex and the Jeffreys prior isn't, so a fit with it
    /// starts at the prior's strength zero.
    #[test]
    fn only_the_prior_makes_the_objective_nonconvex() {
        let prior = family(8, 3, 4, 1);
        assert!(!prior.inner_coefficient_objective_is_globally_convex());
        for (progress, convex) in [(0.0, true), (0.5, false), (1.0, false)] {
            let member = prior
                .coefficient_mode_homotopy_member(progress)
                .expect("a share of the way")
                .expect("the prior is on");
            assert_eq!(member.joint_jeffreys_term_strength(), progress);
            assert_eq!(member.inner_coefficient_objective_is_globally_convex(), convex);
        }
        let plain = prior.with_joint_jeffreys_term(false);
        assert!(plain.inner_coefficient_objective_is_globally_convex());
        assert!(plain.coefficient_mode_homotopy_member(0.5).expect("a share of the way").is_none());
    }

    /// On a saturated row `p_a(1 − p_a)` cancels. The same weight without cancellation, `p_a` times
    /// the mass of the other classes, gives an information within twice the band (#2668).
    #[test]
    fn the_information_band_covers_saturated_rows() {
        let family = family(240, 2, 3, 1);
        let states = states_at(&family, &[array![90.0, 50.0], array![-60.0, 10.0]]);
        let specs = family.build_block_specs();
        let information = family
            .joint_jeffreys_information_with_specs(&states, &specs)
            .expect("finite logits")
            .expect("an information");
        let band = family
            .joint_jeffreys_information_assembly_band_with_specs(&states, &specs)
            .expect("finite logits")
            .expect("a band");
        let mut saturated = 0;
        let mut weights = Array3::<f64>::zeros((240, 2, 2));
        for (row, mut block) in weights.outer_iter_mut().enumerate() {
            let mut p = [0.0; 3];
            multinomial_logit_probabilities_into(&[states[0].eta[row], states[1].eta[row]], &mut p);
            saturated += usize::from(p.iter().any(|&mass| mass > 1.0 - 1.0e-12));
            for a in 0..2 {
                block[[a, a]] = p[a] * (p[1 - a] + p[2]);
                block[[a, 1 - a]] = -p[a] * p[1 - a];
            }
        }
        assert!(saturated > 120, "{saturated} of 240 rows are saturated");
        let uncancelled = dense_block_xtwx(family.design.view(), weights.view(), None)
            .expect("one block per row");
        let gaps = (&information - &uncancelled).mapv(f64::abs);
        assert!(gaps.iter().zip(&band).all(|(gap, band)| *gap <= 2.0 * band), "{gaps:e} {band:e}");
        assert!(gaps.iter().any(|&gap| gap > 0.0), "nothing cancelled");
    }

    /// The operator that never forms the matrix gives the matrix's numbers: projected on a factor,
    /// the trace of that, times a vector, and written out (#932).
    #[test]
    fn a_derivative_operator_is_its_matrix() {
        for (n, p, k, rank) in [(11, 4, 3, 2), (9, 5, 4, 3), (7, 6, 3, 1), (17, 10, 3, 20)] {
            let family = family(n, p, k, 1);
            let dim = family.beta_flat_dim();
            let states = states_at(&family, &sample_betas(&family, 0.9));
            let eta = family.collect_eta_matrix(&states).expect("one predictor per class");
            let probabilities = family.row_probabilities(eta.view());
            let wave = |salt: usize| {
                Array1::from_shape_fn(dim, |i| 0.3 * ((i + 3 * salt + 1) as f64).sin())
            };
            let (u, v, probe) = (wave(0), wave(1), wave(2));
            let factor = Array2::from_shape_fn((dim, rank), |(r, c)| {
                0.4 * ((r + 2 * c + 1) as f64).sin() - 0.1 * ((3 * r + c) as f64).cos()
            });
            let read = |operator: &dyn HyperOperator| -> Vec<f64> {
                operator
                    .projected_matrix(&factor)
                    .into_iter()
                    .chain([operator.trace_projected_factor(&factor)])
                    .chain(operator.mul_vec(&probe))
                    .chain(operator.to_dense())
                    .collect()
            };
            for along in [vec![&u], vec![&u, &v]] {
                let matrix = family.information_derivative(&states, &along).expect("a derivative");
                let free = family
                    .information_derivative_operator(
                        probabilities.view(),
                        &along,
                        Arc::new(gam_runtime::resource::RayonSafeOnce::new()),
                    )
                    .expect("a derivative");
                let expected = read(&DenseMatrixHyperOperator { matrix });
                for (index, (found, expected)) in read(&free).iter().zip(&expected).enumerate() {
                    assert!(
                        (found - expected).abs() <= 1.0e-10 * (1.0 + expected.abs()),
                        "{n} rows, {k} classes, entry {index}: {found} against {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_workspace_has_the_likelihood_and_the_gradient_of_its_family() {
        let family = family(11, 4, 3, 1);
        let specs = family.build_block_specs();
        let states = states_at(&family, &sample_betas(&family, 0.9));
        let workspace = family
            .exact_newton_joint_hessian_workspace(&states, &specs)
            .expect("finite logits")
            .expect("a workspace");
        let expected = family.log_likelihood_only(&states).expect("finite logits");
        let alone = workspace.joint_log_likelihood_evaluation().expect("finite logits");
        let read = [
            workspace.joint_gradient_evaluation(),
            family.exact_newton_joint_gradient_evaluation(&states, &specs),
        ]
        .map(|evaluation| evaluation.expect("finite logits").expect("a gradient"));
        for likelihood in [alone.expect("a value"), read[0].log_likelihood, read[1].log_likelihood] {
            assert!((likelihood - expected).abs() <= 1.0e-12 * (1.0 + expected.abs()));
        }
        let descent = score(&family, &states);
        for gradient in read.map(|evaluation| evaluation.gradient) {
            let off = &gradient + &descent;
            assert!(off.iter().all(|x| x.abs() <= 1.0e-12), "{gradient} against {descent}");
        }
    }

    /// At equal probabilities the summands of the gradient are `X·w·(y − 1/3)`. In the first column
    /// they cancel within each class, so a band read off the gradient itself would be zero (#2976).
    #[test]
    fn a_workspace_measures_the_summands_of_its_gradient() {
        let family = MultinomialFamily::new(
            one_hot(4, 3, |row| row / 2),
            array![1.0, 1.0, 3.0, 3.0],
            3,
            Arc::new(array![[2.0, 1.0], [-2.0, 0.5], [1.0, -2.0], [-1.0, 4.0]]),
            Arc::new(Vec::new()),
        )
        .expect("a valid family");
        let states = states_at(&family, &[Array1::zeros(2), Array1::zeros(2)]);
        let (gradient, accumulation) = gradient_and_accumulation(&family, &states);
        assert_eq!(accumulation.accumulation_depth, 4);
        let expected = [(0.0, 14.0 / 3.0), (-1.0, 7.0), (0.0, 16.0 / 3.0), (3.5, 12.5)];
        for (index, (sum, absolute)) in expected.into_iter().enumerate() {
            let found = accumulation.absolute_sums[index];
            assert!((found - absolute).abs() <= 8.0 * f64::EPSILON * absolute, "{index}: {found}");
            assert!((gradient[index] - sum).abs() <= accumulation_growth(4) * found, "{index}");
        }
    }

    fn gradient_and_accumulation(
        family: &MultinomialFamily,
        states: &[ParameterBlockState],
    ) -> (Array1<f64>, GradientAccumulation) {
        let workspace = family
            .exact_newton_joint_hessian_workspace(states, &family.build_block_specs())
            .expect("finite logits")
            .expect("a workspace");
        let evaluation = workspace.joint_gradient_evaluation().expect("finite logits");
        let accumulation = workspace.joint_gradient_accumulation().expect("finite logits");
        (evaluation.expect("a gradient").gradient, accumulation.expect("the summands' size"))
    }

    /// Each row of this fit stands for a million observations and all rows share one softmax, so the
    /// gradient stops at the rounding of its summands, six decades above the target. The mode
    /// settles there, and a state above that band doesn't (#2976).
    #[test]
    fn a_mode_settles_on_the_rounding_of_its_gradient() {
        let (rows, weight, target) = (15_000, 1.0e6, 1.0e-11);
        let class = |row: usize| match row % 15 {
            0..=6 => 0,
            7..=11 => 1,
            _ => 2,
        };
        let family = MultinomialFamily::new(
            one_hot(rows, 3, class),
            Array1::from_elem(rows, weight),
            3,
            Arc::new(Array2::ones((rows, 1))),
            Arc::new(Vec::new()),
        )
        .expect("a valid family")
        .with_joint_jeffreys_term(false);
        let specs = family.build_block_specs();
        let solve = |inner_max_cycles: usize| {
            let options = BlockwiseFitOptions {
                inner_max_cycles,
                inner_tol: target,
                compute_covariance: false,
                ..BlockwiseFitOptions::default()
            };
            fit_custom_family_fixed_log_lambdas(&family, &specs, &options)
        };

        let fit = solve(BlockwiseFitOptions::default().inner_max_cycles).expect("a settled mode");
        let betas: Vec<Array1<f64>> = fit.blocks.iter().map(|block| block.beta.clone()).collect();
        let (gradient, accumulation) =
            gradient_and_accumulation(&family, &states_at(&family, &betas));
        let growth = accumulation_growth(accumulation.accumulation_depth);
        let bands = accumulation.absolute_sums.mapv(|sum| growth * sum);
        let residual = gradient.iter().fold(0.0_f64, |largest, x| largest.max(x.abs()));
        assert!(residual > target * (1.0 + residual), "the target was reached: {residual:e}");
        assert!(
            gradient.iter().zip(&bands).all(|(x, band)| x.abs() <= *band),
            "{gradient:e} against {bands:e}"
        );

        // Two cycles stop above the band of any state, whose summands add to at most N·W.
        let widest = accumulation_growth(rows) * rows as f64 * weight;
        let Err(gam_problem::CustomFamilyError::InnerSolveNotConverged {
            terminal:
                Some(gam_problem::InnerConvergenceTerminalState::JointNewton {
                    stationarity_residual,
                    ..
                }),
            ..
        }) = solve(2)
        else {
            panic!("two cycles are not a settled mode");
        };
        assert!(stationarity_residual > widest, "{stationarity_residual:e} against {widest:e}");
    }

    /// The joint Hessian times a direction is the central difference of the gradient along it, which
    /// reads only softmax probabilities: with one active class and with three, and with rows of
    /// weight zero (#347).
    #[test]
    fn joint_hessian_is_the_difference_quotient_of_the_gradient() {
        let (n, p, eps) = (12, 3, 1.0e-6);
        for k in [2, 4] {
            let weights = Array1::from_shape_fn(n, |i| {
                if i % 5 == 2 { 0.0 } else { 0.4 + 0.3 * ((i as f64) * 0.6).sin().abs() }
            });
            let family = weighted_family(n, p, k, 1, weights);
            let betas = sample_betas(&family, 0.5);
            let v = Array1::from_shape_fn((k - 1) * p, |i| 0.5 * (i as f64 * 1.3 + 0.7).sin());
            let hessian = family
                .exact_newton_joint_hessian(&states_at(&family, &betas))
                .expect("finite logits")
                .expect("a joint Hessian");
            let gradient = |step: f64| score(&family, &states_at(&family, &moved(&betas, &v, step)));
            let quotient = (gradient(eps) - gradient(-eps)) / (2.0 * eps);
            let scale = quotient.iter().fold(0.0_f64, |scale, value| scale.max(value.abs()));
            for (index, (product, expected)) in hessian.dot(&v).iter().zip(&quotient).enumerate() {
                assert!(
                    (product - expected).abs() <= 1.0e-5 * scale + 1.0e-7,
                    "{k} classes, coefficient {index}: H v = {product}, quotient {expected}"
                );
            }
        }
    }

    /// Each derivative of the information is the central difference quotient of the one before it:
    /// the first of the Hessian, the second of the first, the third of the second. The batches over
    /// all axes, which the Jeffreys term reads in the basis `U`, are the same derivatives rotated
    /// (#932, #979, #1082).
    #[test]
    fn each_information_derivative_is_the_difference_quotient_of_the_one_before_it() {
        let (n, p, k, rank) = (10, 3, 4, 5);
        let family = weighted_family(n, p, k, 1, Array1::from_shape_fn(n, |i| 0.6 + i as f64 / 20.0));
        let specs = family.build_block_specs();
        let dim = family.beta_flat_dim();
        let u = Array1::from_shape_fn(dim, |i| (0.3 + i as f64).sin());
        let v = Array1::from_shape_fn(dim, |i| (0.7 + 0.4 * i as f64).cos());
        let basis = Array2::from_shape_fn((dim, rank), |(r, c)| {
            0.31 * ((r + 3 * c + 1) as f64).sin() + 0.07 * ((2 * r + c + 2) as f64).cos()
        });
        let hessian = |at: &[ParameterBlockState]| family.exact_newton_joint_hessian(at).unwrap().unwrap();
        let first = |at: &[ParameterBlockState], along: &Array1<f64>| {
            family.exact_newton_joint_hessian_directional_derivative(at, along).unwrap().unwrap()
        };
        let second = |at: &[ParameterBlockState], along: &Array1<f64>| {
            family
                .exact_newton_joint_hessiansecond_directional_derivative(at, &u, along)
                .unwrap()
                .unwrap()
        };
        for scale in [0.5, 6.0] {
            let betas = sample_betas(&family, scale);
            let states = states_at(&family, &betas);
            let quotients = |before: &dyn Fn(&[ParameterBlockState]) -> Array2<f64>| -> Vec<Array2<f64>> {
                let step = 1.0e-5;
                (0..dim)
                    .map(|a| {
                        let axis = Array1::from_shape_fn(dim, |i| f64::from(u8::from(i == a)));
                        let at = |by| before(&states_at(&family, &moved(&betas, &axis, by)));
                        (at(step) - at(-step)) / (2.0 * step)
                    })
                    .collect()
            };
            let near = |what: &str, found: &Array2<f64>, expected: &Array2<f64>| {
                assert_eq!(found.dim(), expected.dim(), "{what}");
                let largest = expected.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                assert!(largest > 1.0e-4, "{what} vanishes at scale {scale}: {largest:e}");
                for (found, expected) in found.iter().zip(expected) {
                    assert!(
                        (found - expected).abs() <= 1.0e-6 * (1.0 + largest),
                        "{what} at scale {scale}: {found} against {expected}"
                    );
                }
            };
            let rotated = |axes: &[Array2<f64>]| {
                gam_problem::custom_family::jeffreys_rotated_axis_rows(axes, basis.view()).unwrap()
            };

            let of_hessian = quotients(&hessian);
            let of_first = quotients(&|at| first(at, &u));
            let of_second = quotients(&|at| second(at, &v));
            for (a, (one, two)) in of_hessian.iter().zip(&of_first).enumerate() {
                let axis = Array1::from_shape_fn(dim, |i| f64::from(u8::from(i == a)));
                near("the first derivative", &first(&states, &axis), one);
                near("the second derivative", &second(&states, &axis), two);
            }
            let batch = family.first_directional_rotated_all_axes(&states, &specs, basis.view());
            near("the first derivatives in the basis", &batch.unwrap(), &rotated(&of_hessian));
            let given = family
                .joint_jeffreys_information_second_directional_rotated_all_axes_each_with_specs(
                    &states,
                    &specs,
                    std::slice::from_ref(&u),
                    basis.view(),
                    &mut |_, rows| {
                        near("the second derivatives in the basis", &rows, &rotated(&of_first));
                        Ok(())
                    },
                );
            assert_eq!(given, Ok(true));
            let batch =
                family.third_directional_rotated_all_axes(&states, &specs, &u, &v, basis.view());
            near("the third derivatives in the basis", &batch.unwrap().unwrap(), &rotated(&of_second));
        }
    }

    /// Classes that a threshold separates leave the likelihood without a maximum. There the prior is
    /// finite, bends upward along the least determined direction, and costs more than the likelihood
    /// gains when the slope doubles, so the mode is finite (#753).
    #[test]
    fn the_prior_bounds_a_separated_fit() {
        use gam_linalg::faer_ndarray::FaerEigh;
        use gam_solve::estimate::reml::jeffreys_subspace::JointJeffreysPlan;
        let x = |row: usize| -3.0 + 6.0 * row as f64 / 59.0;
        let class = |row: usize| {
            if x(row) < -1.0 {
                0
            } else if x(row) > 1.0 {
                1
            } else {
                2
            }
        };
        let family = MultinomialFamily::new(
            one_hot(60, 3, class),
            Array1::ones(60),
            3,
            Arc::new(Array2::from_shape_fn((60, 2), |(row, j)| if j == 0 { 1.0 } else { x(row) })),
            Arc::new(Vec::new()),
        )
        .expect("a valid family");
        let at = |slope: f64| states_at(&family, &[array![-slope, -slope], array![-slope, slope]]);
        let information = |states: &[ParameterBlockState]| {
            family.exact_newton_joint_hessian(states).expect("finite logits").expect("an information")
        };
        let identity = Array2::<f64>::eye(4);
        let plan = |information: &Array2<f64>| {
            JointJeffreysPlan::prepare(information.view(), identity.view()).expect("a spectrum")
        };

        let near = at(30.0);
        let hessian = information(&near);
        let (spectrum, vectors) = hessian.eigh(faer::Side::Lower).expect("a finite matrix");
        assert!(spectrum[0] < 1.0e-2, "the classes are not separated: {spectrum}");
        let prior = plan(&hessian);
        assert!(prior.is_active());
        let axes: Vec<Array2<f64>> = identity
            .outer_iter()
            .map(|axis| family.information_derivative(&near, &[&axis.to_owned()]).expect("an axis"))
            .collect();
        let rows = gam_problem::custom_family::jeffreys_rotated_axis_rows(
            &axes,
            prior.ambient_eigenbasis().view(),
        )
        .expect("one matrix per axis");
        let term = prior.term_from_rotated_rows(&rows).expect("the rows of this plan");
        assert!(term.value.is_finite());
        assert!(term.gradient.iter().chain(&term.curvature).all(|x| x.is_finite()));
        let weakest = vectors.column(0);
        assert!(weakest.dot(&term.curvature.dot(&weakest)) > 0.0);

        let far = at(60.0);
        let likelihood = |states: &[ParameterBlockState]| family.log_likelihood_only(states).expect("finite logits");
        let gained = likelihood(&far) - likelihood(&near);
        let lost = term.value - plan(&information(&far)).value();
        assert!(gained > 0.0 && lost > gained, "gained {gained}, lost {lost}");
    }
}
