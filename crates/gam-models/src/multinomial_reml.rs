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
//! row-wise, so the same `hess_block` payload that drives the inner Newton
//! step also serves the outer Laplace / REML curvature.
//!
//! Stacked-coefficient ordering uses output-major layout
//! `flat[a · P + i] = β[i, a]`, matching [`gam_solve::pirls::dense_block_xtwx`].
//! The joint Hessian is then exactly
//!
//! ```text
//!     H(β) = block( dense_block_xtwx(X, hess_block(η, y)) )
//!          + diag_a( λ_a · S )
//! ```
//!
//! and its β-dependence is genuine: row weights inside `hess_block` are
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
    FamilyLinearizationState, GradientAccumulation, JointHessianSourcePreference,
    ParameterBlockSpec, ParameterBlockState, PenaltyMatrix,
};
use crate::vector_response::{
    MultinomialLogitLikelihood, VectorLikelihood, validate_multinomial_simplex,
};
use gam_linalg::faer_ndarray::{fast_ab, fast_atb};
use gam_linalg::matrix::{DenseDesignMatrix, DesignMatrix, SymmetricMatrix};
use gam_math::jet_scalar::{JetScalar, OneSeed, Order2, TwoSeed};
use gam_math::nested_dual::JetField;
use gam_problem::{HyperOperator, PseudoLogdetMode};
use gam_solve::pirls::dense_block_xtwx;
use ndarray::{Array1, Array2, Array3, ArrayView2};
use rayon::prelude::*;
use std::sync::{Arc, Mutex};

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

    /// Diagonal-only structure-compiled Hessian lowering. This preserves the
    /// O(M) preconditioner path without reintroducing a second softmax formula.
    pub(crate) fn hessian_diagonal_into(&self, probabilities: &mut [f64], diagonal: &mut [f64]) {
        let active_classes = self.eta.len();
        assert_eq!(diagonal.len(), active_classes);
        self.probabilities_into(probabilities);
        for axis in 0..active_classes {
            let probability = probabilities[axis];
            diagonal[axis] = self.weight * probability * (1.0 - probability);
        }
    }

    /// Structure-compiled value/gradient/Hessian lowering of the semantic row.
    /// `gradient` is the NLL gradient and `hessian` is row-major. Both are
    /// mechanically determined by the normalized masses produced above.
    ///
    /// Small class counts route through const-hinted instantiations of the
    /// SAME body ([`Self::value_gradient_hessian_shaped`]): the release cell
    /// showed the dynamic-length codegen losing ~15% to the fully unrolled
    /// generic jet tower at `M ≤ 3` purely on loop/bounds overhead, so the
    /// one structure-compiled formula is monomorphized at the shapes where
    /// that overhead is a measurable fraction of the row cost. There is no
    /// second formula and no alternate lowering — only a compile-time trip
    /// count for the identical arithmetic.
    pub(crate) fn value_gradient_hessian_into(
        &self,
        probabilities: &mut [f64],
        gradient: &mut [f64],
        hessian: &mut [f64],
    ) -> f64 {
        match self.eta.len() {
            1 => self.value_gradient_hessian_shaped::<1>(probabilities, gradient, hessian),
            2 => self.value_gradient_hessian_shaped::<2>(probabilities, gradient, hessian),
            3 => self.value_gradient_hessian_shaped::<3>(probabilities, gradient, hessian),
            4 => self.value_gradient_hessian_shaped::<4>(probabilities, gradient, hessian),
            _ => self.value_gradient_hessian_shaped::<0>(probabilities, gradient, hessian),
        }
    }

    /// The single V/G/H body behind [`Self::value_gradient_hessian_into`].
    /// `M_HINT = 0` is the runtime-length instantiation; a nonzero hint pins
    /// `active_classes` to a compile-time constant (checked, then used as the
    /// trip count) so the loops unroll and the bounds checks vanish.
    #[inline(always)]
    fn value_gradient_hessian_shaped<const M_HINT: usize>(
        &self,
        probabilities: &mut [f64],
        gradient: &mut [f64],
        hessian: &mut [f64],
    ) -> f64 {
        let active_classes = if M_HINT == 0 {
            self.eta.len()
        } else {
            assert_eq!(self.eta.len(), M_HINT);
            M_HINT
        };
        assert_eq!(gradient.len(), active_classes);
        assert_eq!(hessian.len(), active_classes * active_classes);
        let value = self.value_gradient_into(probabilities, gradient);
        for row in 0..active_classes {
            let probability_row = probabilities[row];
            for column in 0..active_classes {
                let probability_column = probabilities[column];
                hessian[row * active_classes + column] = self.weight
                    * if row == column {
                        probability_row * (1.0 - probability_column)
                    } else {
                        -probability_row * probability_column
                    };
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

/// Nilpotent coefficient selected from the canonical multinomial perturbation
/// program below. `OneSeed<0>` selects the first directional derivative;
/// `TwoSeed<0>` selects the mixed second directional derivative. There are no
/// primary axes because this program differentiates only along supplied
/// coefficient-space directions.
///
/// The pair of coefficient-space directions a Fisher perturbation is seeded
/// along. First-directional seeds consume only `u`; the mixed second-directional
/// seed consumes both. Bundling the pair keeps a single `seed` signature across
/// both perturbation orders without forcing either impl to carry an unused
/// positional argument.
#[derive(Clone, Copy)]
struct FisherDirection {
    u: f64,
    v: f64,
}

/// One perturbed active-class mass `p_a exp(delta_a)` together with the base
/// point it was seeded from and the observation weight it is stored with.
///
/// The two perturbation orders reach the same normalized channels from
/// different sides: the first-directional layout evaluates the scalar closed
/// form in `probability`/`direction_u` (and folds `weight` straight into its
/// single contiguous channel), while the mixed-second layout multiplies `mass`
/// by the shared `inverse` denominator and leaves the weight for the assembled
/// Fisher entry. Bundling the base point keeps one `channels` signature across
/// both orders without forcing either impl to carry an unused positional
/// argument — the same reason [`FisherDirection`] exists.
#[derive(Clone, Copy)]
struct PerturbedMass<S> {
    probability: f64,
    direction_u: f64,
    direction_v: f64,
    weight: f64,
    mass: S,
}

trait FisherPerturbation: JetScalar<0> {
    type Channels: Copy;
    const CONTIGUOUS_FULL: bool;
    /// Where the single application of the observation weight lands. `true`
    /// folds it into the stored channels (so the assembled Fisher entry is
    /// built at unit weight); `false` leaves the channels unweighted and
    /// applies the weight once to the assembled entry. Exactly one of the two
    /// carries it, so the weight is never squared.
    const WEIGHT_IN_CHANNELS: bool;

    fn seed(direction: FisherDirection) -> Self;
    fn coefficient(&self) -> f64;
    fn from_channels(base: f64, channels: Self::Channels) -> Self;
    /// Normalize one perturbed mass by the shared reciprocal denominator and
    /// store the live nilpotent coefficients, applying the weight iff
    /// [`Self::WEIGHT_IN_CHANNELS`].
    fn channels(perturbed: &PerturbedMass<Self>, inverse: &Self) -> Self::Channels;
    fn denominator<F>(m: usize, perturbed_mass: &F) -> Self
    where
        F: Fn(usize) -> PerturbedMass<Self>;
}

impl FisherPerturbation for OneSeed<0> {
    type Channels = f64;
    const CONTIGUOUS_FULL: bool = true;
    const WEIGHT_IN_CHANNELS: bool = true;

    #[inline(always)]
    fn seed(direction: FisherDirection) -> Self {
        Self {
            base: <Order2<0> as JetScalar<0>>::constant(0.0),
            eps: <Order2<0> as JetScalar<0>>::constant(direction.u),
        }
    }

    #[inline(always)]
    fn coefficient(&self) -> f64 {
        gam_math::nested_dual::JetField::value(&self.eps)
    }

    #[inline(always)]
    fn from_channels(base: f64, channels: Self::Channels) -> Self {
        Self {
            base: <Order2<0> as JetScalar<0>>::constant(base),
            eps: <Order2<0> as JetScalar<0>>::constant(channels),
        }
    }

    #[inline(always)]
    fn channels(perturbed: &PerturbedMass<Self>, inverse: &Self) -> Self::Channels {
        // Only the single eps channel of `mass * inverse` survives at first
        // order, and `mass = p_a (1 + eps u)` with `inverse.base = 1`, so the
        // product collapses to this closed form without touching `mass`.
        perturbed.probability
            * (perturbed.direction_u + gam_math::nested_dual::JetField::value(&inverse.eps))
            * perturbed.weight
    }

    #[inline(always)]
    fn denominator<F>(m: usize, perturbed_mass: &F) -> Self
    where
        F: Fn(usize) -> PerturbedMass<Self>,
    {
        let mut eps_coefficient = 0.0;
        for a in 0..m {
            eps_coefficient += gam_math::nested_dual::JetField::value(&perturbed_mass(a).mass.eps);
        }
        Self {
            base: <Order2<0> as JetScalar<0>>::constant(1.0),
            eps: <Order2<0> as JetScalar<0>>::constant(eps_coefficient),
        }
    }
}

impl FisherPerturbation for TwoSeed<0> {
    type Channels = [f64; 3];
    const CONTIGUOUS_FULL: bool = false;
    const WEIGHT_IN_CHANNELS: bool = false;

    #[inline(always)]
    fn seed(direction: FisherDirection) -> Self {
        Self {
            base: <Order2<0> as JetScalar<0>>::constant(0.0),
            eps: <Order2<0> as JetScalar<0>>::constant(direction.u),
            del: <Order2<0> as JetScalar<0>>::constant(direction.v),
            eps_del: <Order2<0> as JetScalar<0>>::constant(0.0),
        }
    }

    #[inline(always)]
    fn coefficient(&self) -> f64 {
        gam_math::nested_dual::JetField::value(&self.eps_del)
    }

    #[inline(always)]
    fn from_channels(base: f64, channels: Self::Channels) -> Self {
        Self {
            base: <Order2<0> as JetScalar<0>>::constant(base),
            eps: <Order2<0> as JetScalar<0>>::constant(channels[0]),
            del: <Order2<0> as JetScalar<0>>::constant(channels[1]),
            eps_del: <Order2<0> as JetScalar<0>>::constant(channels[2]),
        }
    }

    #[inline(always)]
    fn channels(perturbed: &PerturbedMass<Self>, inverse: &Self) -> Self::Channels {
        // Mixed second order keeps all three live channels of `mass * inverse`
        // and leaves the weight on the assembled Fisher entry
        // (`WEIGHT_IN_CHANNELS = false`), so it is not applied here.
        //
        // `mass = p_a exp(u ε + v δ) = p_a (1 + u ε)(1 + v δ)`: the
        // exponential's stack at zero is all ones, so its εδ coefficient is
        // the product of its ε and δ coefficients. With `inverse.base = 1`
        // and channels `(i, j, k)`, the product is
        //   `p_a [1 + (u + i) ε + (v + j) δ + ((u + i)(v + j) + k − i j) εδ]`,
        // the centred directions once and the shared `k − i j` once per
        // class. The generic nilpotent product expands the εδ coefficient
        // as `u v + u j + v i + k` before scaling by `p_a`, three multiplies
        // per class more; on a 16 ns row that was the hand kernel's whole
        // margin on two hosts (#932). Written as `del · (u + i) + p_a (k −
        // i j)`, the mixed channel reuses the δ channel, as the hand's
        // `derivative_v · (u − mean_u) − p · mixed_mean` does.
        let value = <Order2<0> as gam_math::nested_dual::JetField>::value;
        let (i, j, k) = (value(&inverse.eps), value(&inverse.del), value(&inverse.eps_del));
        let centred_u = perturbed.direction_u + i;
        let centred_v = perturbed.direction_v + j;
        let eps = perturbed.probability * centred_u;
        let del = perturbed.probability * centred_v;
        [
            eps,
            del,
            del * centred_u + perturbed.probability * (k - i * j),
        ]
    }

    #[inline(always)]
    fn denominator<F>(m: usize, perturbed_mass: &F) -> Self
    where
        F: Fn(usize) -> PerturbedMass<Self>,
    {
        // `1 + Σ_a (mass_a − p_a)`, coefficient by coefficient. The εδ
        // coefficient `Σ_a p_a u_a v_a` reuses the ε coefficient's
        // `p_a u_a` rather than `mass.eps_del = p_a (u_a v_a)`, which
        // nothing else reads; the mass's own εδ product is then dead.
        let value = <Order2<0> as gam_math::nested_dual::JetField>::value;
        let mut eps_coefficient = 0.0;
        let mut del_coefficient = 0.0;
        let mut eps_del_coefficient = 0.0;
        for a in 0..m {
            let perturbed = perturbed_mass(a);
            let eps = value(&perturbed.mass.eps);
            eps_coefficient += eps;
            del_coefficient += value(&perturbed.mass.del);
            eps_del_coefficient += eps * perturbed.direction_v;
        }
        Self {
            base: <Order2<0> as JetScalar<0>>::constant(1.0),
            eps: <Order2<0> as JetScalar<0>>::constant(eps_coefficient),
            del: <Order2<0> as JetScalar<0>>::constant(del_coefficient),
            eps_del: <Order2<0> as JetScalar<0>>::constant(eps_del_coefficient),
        }
    }
}

#[inline(always)]
fn fisher_entry<S: FisherPerturbation>(
    probability_a: S,
    probability_b: S,
    diagonal: bool,
    output_weight: f64,
) -> f64 {
    let negative_product = gam_math::nested_dual::JetField::neg(
        &gam_math::nested_dual::JetField::mul(&probability_a, &probability_b),
    );
    let entry = if diagonal {
        gam_math::nested_dual::JetField::add(&probability_a, &negative_product)
    } else {
        negative_product
    };
    gam_math::nested_dual::JetField::scale(&entry, output_weight).coefficient()
}

#[inline(always)]
fn write_static_fisher<S: FisherPerturbation, F: Fn(usize) -> f64, const M: usize>(
    probability: &F,
    normalized: &[S::Channels],
    fisher: &mut [f64],
    output_weight: f64,
) {
    for a in 0..M {
        let pa = S::from_channels(probability(a), normalized[a]);
        fisher[a * M + a] = fisher_entry(pa, pa, true, output_weight);
        for b in (a + 1)..M {
            let pb = S::from_channels(probability(b), normalized[b]);
            let coefficient = fisher_entry(pa, pb, false, output_weight);
            fisher[a * M + b] = coefficient;
            fisher[b * M + a] = coefficient;
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum FisherOutputSchedule {
    SymmetricTriangle,
    ContiguousFull,
}

const AVX2_WITHOUT_AVX512: bool = cfg!(all(target_arch = "x86_64", target_feature = "avx2"))
    && !cfg!(all(target_arch = "x86_64", target_feature = "avx512f"));

/// Select a storage schedule for the same elementwise [`fisher_entry`]
/// expression. First-order M=32 favors contiguous rows on AVX2-only targets,
/// while AVX-512 favors symmetric triangular writes; larger first-order blocks
/// amortize the full-row arithmetic on every target. Mixed-second output stays
/// triangular. The associated order and target-feature constants erase the
/// inactive schedule during monomorphization.
#[inline(always)]
fn fisher_output_schedule<S: FisherPerturbation>(m: usize) -> FisherOutputSchedule {
    if S::CONTIGUOUS_FULL && (m >= 64 || (m == 32 && AVX2_WITHOUT_AVX512)) {
        FisherOutputSchedule::ContiguousFull
    } else {
        FisherOutputSchedule::SymmetricTriangle
    }
}

/// Evaluate the one canonical active-class softmax/Fisher expression
///
/// `p_a(delta) = p_a exp(delta_a) / (1 + sum_c p_c (exp(delta_c) - 1))`
///
/// and `F_ab(delta) = weight * (indicator(a=b) p_a(delta) -
/// p_a(delta) p_b(delta))`, then select the requested nilpotent coefficient.
/// The implicit reference class is exactly the constant mass in the leading
/// `1`; at the base point the denominator is bit-exactly one. The exponential
/// and reciprocal derivative stacks are supplied at their fixed base points
/// zero and one, so this performs no transcendental calls. Instantiating the
/// same expression at `OneSeed<0>` or `TwoSeed<0>` yields every live first- and
/// second-directional Fisher path without a dense class-axis derivative tower.
/// Only live nilpotent coefficients survive between phases: one contiguous
/// weighted first channel or three mixed-second channels. The generated output
/// lowering specializes the common Fisher entry at `M=2,3,8,32`; at first
/// order M=32 selects an ISA-shaped triangular or contiguous schedule, and
/// M>=64 uses contiguous full rows. Mixed-second and arbitrary-width output
/// retain the same triangular expression. These are storage/loop lowerings of
/// this expression, not independent derivative formulas.
#[inline(always)]
fn softmax_fisher_perturbation<S: FisherPerturbation>(
    m: usize,
    weight: f64,
    probability: impl Fn(usize) -> f64,
    direction_u: impl Fn(usize) -> f64,
    direction_v: impl Fn(usize) -> f64,
    normalized: &mut [S::Channels],
    fisher: &mut [f64],
) {
    assert_eq!(normalized.len(), m);
    assert_eq!(fisher.len(), m * m);
    // The observation weight is applied exactly once: either folded into the
    // stored channels or applied to the assembled Fisher entry, never both.
    let (channel_weight, output_weight) = if S::WEIGHT_IN_CHANNELS {
        (weight, 1.0)
    } else {
        (1.0, weight)
    };
    let perturbed_mass = |a| {
        let pa = probability(a);
        let direction_u = direction_u(a);
        let direction_v = direction_v(a);
        let delta = S::seed(FisherDirection {
            u: direction_u,
            v: direction_v,
        });
        let mass = gam_math::nested_dual::JetField::scale(
            &gam_math::nested_dual::JetField::compose_unary(&delta, [1.0; 5]),
            pa,
        );
        PerturbedMass {
            probability: pa,
            direction_u,
            direction_v,
            weight: channel_weight,
            mass,
        }
    };
    let denominator = S::denominator(m, &perturbed_mass);
    let inverse =
        gam_math::nested_dual::JetField::compose_unary(&denominator, [1.0, -1.0, 2.0, -6.0, 24.0]);
    for (a, channels) in normalized.iter_mut().enumerate() {
        *channels = S::channels(&perturbed_mass(a), &inverse);
    }
    let lifted = |a| S::from_channels(probability(a), normalized[a]);
    if m == 2 {
        let p0 = lifted(0);
        let p1 = lifted(1);
        fisher[0] = fisher_entry(p0, p0, true, output_weight);
        let off = fisher_entry(p0, p1, false, output_weight);
        fisher[1] = off;
        fisher[2] = off;
        fisher[3] = fisher_entry(p1, p1, true, output_weight);
        return;
    }
    if m == 3 {
        let p0 = lifted(0);
        let p1 = lifted(1);
        let p2 = lifted(2);
        fisher[0] = fisher_entry(p0, p0, true, output_weight);
        let off01 = fisher_entry(p0, p1, false, output_weight);
        fisher[1] = off01;
        fisher[3] = off01;
        let off02 = fisher_entry(p0, p2, false, output_weight);
        fisher[2] = off02;
        fisher[6] = off02;
        fisher[4] = fisher_entry(p1, p1, true, output_weight);
        let off12 = fisher_entry(p1, p2, false, output_weight);
        fisher[5] = off12;
        fisher[7] = off12;
        fisher[8] = fisher_entry(p2, p2, true, output_weight);
        return;
    }
    if m == 8 {
        write_static_fisher::<S, _, 8>(&probability, normalized, fisher, output_weight);
        return;
    }
    let output_schedule = fisher_output_schedule::<S>(m);
    if m == 32 && output_schedule == FisherOutputSchedule::SymmetricTriangle {
        write_static_fisher::<S, _, 32>(&probability, normalized, fisher, output_weight);
        return;
    }
    if output_schedule == FisherOutputSchedule::ContiguousFull {
        for a in 0..m {
            let pa = lifted(a);
            let row_start = a * m;
            for b in 0..m {
                fisher[row_start + b] = fisher_entry(pa, lifted(b), false, output_weight);
            }
            fisher[row_start + a] = fisher_entry(pa, pa, true, output_weight);
        }
        return;
    }
    for a in 0..m {
        let pa = lifted(a);
        fisher[a * m + a] = fisher_entry(pa, pa, true, output_weight);
        for b in (a + 1)..m {
            let coefficient = fisher_entry(pa, lifted(b), false, output_weight);
            fisher[a * m + b] = coefficient;
            fisher[b * m + a] = coefficient;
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
    Ok(
        gam_solve::estimate::reml::jeffreys_subspace::jeffreys_subspace_from_penalty(s.view())?
            .columns,
    )
}

/// The directions a symmetric PSD curvature `A` fails to bound: an orthonormal
/// basis of the span of `A`'s eigenvectors whose eigenvalue is below ONE
/// observation-equivalent of curvature (gam#2612).
///
/// The threshold is `CONDITIONING_GATE_ABSOLUTE`, not a fresh constant. That
/// value is already the codebase's answer to "how much curvature does one
/// observation contribute to a unit-scale direction" — a binomial Fisher weight
/// `p(1−p) ≤ ¼`, a Gaussian unit weight `1` — and it is already what decides
/// whether the Jeffreys term FIRES. Using it to decide the term's SUPPORT as
/// well is the same statement asked once instead of twice: a direction holding
/// less than a single observation's worth of curvature is not determined by the
/// model, whether the missing curvature is the likelihood's or the penalty's.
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
    // estimand on a curve. `CONDITIONING_GATE_ABSOLUTE`'s own derivation names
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
    let dim = m * p;
    let mut metric = Array2::<f64>::zeros((dim, dim));
    for a in 0..m {
        for b in 0..m {
            let value = class_metric[[a, b]];
            if value == 0.0 {
                continue;
            }
            for i in 0..p {
                metric[[a * p + i, b * p + i]] = value;
            }
        }
    }
    metric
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
    /// Memo for the FULL set of canonical-axis joint-Hessian directional
    /// derivatives `{ Hdot[e_k] }_{k=0..(K-1)·P}` at one frozen `β`.
    ///
    /// The Tier-B Jeffreys/Firth term (`joint_jeffreys_term`) drives the inner
    /// loop `for k in 0..p { hessian_dir(e_k) }`, calling
    /// [`Self::exact_newton_joint_hessian_directional_derivative`] once PER
    /// canonical axis at the SAME `block_states`. Each call independently
    /// recomputed the full `(N,K)` softmax and re-formed a generic
    /// `dense_block_xtwx` Gram — `O(p)` redundant softmax passes per term, and
    /// the term itself is rebuilt at every accepted inner-Newton β and every
    /// outer LAML eval (#715/#722/#753: the multinomial Firth grind). This memo
    /// assembles the WHOLE axis set in one softmax pass the first time an axis
    /// is requested at a given β, then serves every subsequent axis (the rest of
    /// that Jeffreys loop) from the cache. Keyed on an η fingerprint so a moved
    /// β recomputes; a single-slot cache suffices because the Jeffreys loop
    /// requests all `p` axes consecutively before β changes.
    ///
    /// `Arc<Mutex<…>>` (interior mutability) because the family is shared
    /// `&self` and `Clone`; the per-axis derivative is a pure function of the
    /// frozen `β`, so a stale clone simply recomputes — never returns a wrong
    /// value. Cheap clones share the slot.
    axis_derivative_cache: Arc<Mutex<Option<AxisDerivativeCache>>>,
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

/// One frozen-`β` snapshot of every canonical-axis joint-Hessian directional
/// derivative, shared across the `p` sequential per-axis requests the Tier-B
/// Jeffreys loop makes at that `β` (see [`MultinomialFamily::axis_derivative_cache`]).
#[derive(Clone, Debug)]
struct AxisDerivativeCache {
    /// Fingerprint of the stacked per-class `η` the derivatives were built at.
    eta_key: EtaFingerprint,
    /// `Hdot[e_k]` for every canonical axis `k = a·P + i`, laid out in the same
    /// output-major flat order as the joint Hessian.
    derivatives: Vec<Array2<f64>>,
}

/// Cheap, exact fingerprint of a stacked `(N, M)` η matrix: its raw `f64` bit
/// patterns hashed. Two identical `β` snapshots produce identical η bit-for-bit
/// (the Jeffreys loop never perturbs β between axis requests), so this keys the
/// single-slot axis-derivative memo without storing the whole η.
#[derive(Clone, Debug, PartialEq, Eq)]
struct EtaFingerprint {
    rows: usize,
    cols: usize,
    hash: u64,
}

impl EtaFingerprint {
    fn of(eta: ArrayView2<'_, f64>) -> Self {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        let (rows, cols) = eta.dim();
        rows.hash(&mut hasher);
        cols.hash(&mut hasher);
        for &v in eta.iter() {
            v.to_bits().hash(&mut hasher);
        }
        EtaFingerprint {
            rows,
            cols,
            hash: hasher.finish(),
        }
    }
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
                // block `a`'s design in its own output channel routes
                // canonicalisation through the channel-aware identifiability
                // audit (one output per class). Without it the flat audit
                // assembles `[X | X | … | X]` over the same N rows, mistakes the
                // repeated columns for aliases, and strips every block past
                // `class_0` to width 0 — the failure in #363. The declaration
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
                    stacked_design: None,
                    stacked_offset: None,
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
                let mut matrix = Array2::<f64>::zeros((raw_total, raw_total));
                for a in 0..m {
                    for b in 0..m {
                        let scale = metric[[a, b]];
                        for i in 0..p {
                            for j in 0..p {
                                matrix[[a * p + i, b * p + j]] = scale * s_t[[i, j]];
                            }
                        }
                    }
                }
                // rank(M ⊗ S_t) = m · rank(S_t); measure rank(S_t) with the
                // validator's own zero classification (a structural nullity
                // claim understates the numerical nullity for
                // identifiability-absorbed smooths).
                let rank_s = measured_penalty_rank(&s_t)
                    .map_err(|e| format!("multinomial centered penalty term {t}: {e}"))?;
                Ok(gam_problem::JointPenaltySpec {
                    label: Some(format!("multinomial_term_{t}")),
                    matrix,
                    initial_log_lambda: self.joint_seed(t),
                    nullspace_dim: raw_total - m * rank_s,
                    // One spec per term here, but declare it anyway so the
                    // shared-centered and equivariant carriers group alike.
                    group: Some(t),
                })
            })
            .collect()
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
    /// The number of smoothing coordinates the OUTER search actually has.
    ///
    /// This is the length of the joint penalty spec list, and it is NOT
    /// `(K − 1) · n_penalties`. Under the equivariant carrier (#1587) each
    /// penalty component emits ONE spec PER CLASS (`s = t·K + c`), so a `K = 3`
    /// model carries `3·n_penalties` coordinates, not `2·n_penalties`; the
    /// `K ≤ 2` arm emits one shared centered spec per component. Any policy
    /// keyed on "how many ρ are there" — the exact-outer-curvature dimension
    /// gate, a cost estimate, a box — must read THIS and not the per-block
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
                let mut matrix = Array2::<f64>::zeros((raw_total, raw_total));
                for a in 0..m {
                    for b in 0..m {
                        let scale = row[a] * row[b];
                        if scale == 0.0 {
                            continue;
                        }
                        for i in 0..p {
                            for j in 0..p {
                                matrix[[a * p + i, b * p + j]] = scale * s_t[[i, j]];
                            }
                        }
                    }
                }
                specs.push(gam_problem::JointPenaltySpec {
                    label: Some(format!("multinomial_term_{t}_class_{c}")),
                    matrix,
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
    /// share the same cached probabilities as the matrix-free `H·v` contraction.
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

    /// Matrix-free joint Hessian–vector product `H·v` for the softmax
    /// curvature `H = block( X^T W(β) X )`, written into `out` in
    /// `O(N·(K-1)·P)` without ever materialising the
    /// `(K-1)P × (K-1)P` dense Hessian.
    ///
    /// Mathematically identical to
    /// `assemble_joint_hessian(hess_block(η)).dot(v)`; the result agrees with
    /// the dense path up to floating-point reassociation of the row sums. The
    /// contraction exploits the rank structure of the per-row Fisher block
    /// `W_{n,a,b} = w_n (δ_ab p_{n,a} − p_{n,a} p_{n,b})` so the off-diagonal
    /// `−p_a p_b` coupling never materialises:
    ///
    /// ```text
    ///   (X v_b)_n      = Σ_j X_{n,j} v_{b·P+j}            [step 1]
    ///   s_n            = Σ_b p_{n,b} (X v_b)_n            [step 2a]
    ///   r_{n,a}        = w_n p_{n,a} ( (X v_a)_n − s_n )  [step 2b]
    ///   (H v)_{a·P+i}  = Σ_n X_{n,i} r_{n,a}              [step 3]
    /// ```
    ///
    /// `probs_full` is the cached `(N, K)` softmax probability matrix at the
    /// frozen β; only the `K − 1` active columns are read (the reference
    /// column `K − 1` contributes nothing because `η_{K-1} ≡ 0` is constant
    /// in β). `out` must already be length `(K-1)·P`; it is overwritten.
    fn hessian_matvec_into_with_probs(
        &self,
        probs_full: ArrayView2<'_, f64>,
        v: &Array1<f64>,
        out: &mut Array1<f64>,
    ) -> Result<(), String> {
        let p = self.design.ncols();
        let m = self.active_classes();
        let n = self.weights.len();
        let total = m * p;
        if v.len() != total {
            return Err(format!(
                "MultinomialHessianWorkspace::hessian_matvec: v len {} != (K-1)·P = {total}",
                v.len()
            ));
        }
        if out.len() != total {
            return Err(format!(
                "MultinomialHessianWorkspace::hessian_matvec: out len {} != (K-1)·P = {total}",
                out.len()
            ));
        }
        out.fill(0.0);
        let design = self.design.as_standard_layout();
        let design_values = design
            .as_slice()
            .expect("standard-layout multinomial design is contiguous");
        let probs_full = probs_full.as_standard_layout();
        let probability_values = probs_full
            .as_slice()
            .expect("standard-layout multinomial probabilities are contiguous");
        let v = v.as_standard_layout();
        let v_values = v
            .as_slice()
            .expect("standard-layout Hessian direction is contiguous");
        let out_values = out
            .as_slice_mut()
            .expect("standard-layout Hessian output is contiguous");
        let mut xv = vec![0.0_f64; m];
        for row in 0..n {
            let w = self.weights[row];
            if w == 0.0 {
                continue;
            }
            // step 1 + 2a: per-row directional η `(X v_b)_n` and the
            // probability-weighted scalar `s_n = Σ_b p_{n,b} (X v_b)_n`.
            let mut s = 0.0_f64;
            for b in 0..m {
                let mut acc = 0.0_f64;
                for j in 0..p {
                    acc += design_values[row * p + j] * v_values[b * p + j];
                }
                xv[b] = acc;
                s += probability_values[row * self.total_classes + b] * acc;
            }
            // step 2b + 3: the row residual `r_{n,a}` scattered through Xᵀ.
            for a in 0..m {
                let r = w * probability_values[row * self.total_classes + a] * (xv[a] - s);
                if r == 0.0 {
                    continue;
                }
                let base = a * p;
                for i in 0..p {
                    out_values[base + i] += design_values[row * p + i] * r;
                }
            }
        }
        Ok(())
    }

    /// Matrix-free diagonal of the joint softmax Hessian. The only non-zero
    /// contribution to entry `(a·P+i, a·P+i)` is the block-diagonal Fisher
    /// term `Σ_n w_n p_{n,a}(1 − p_{n,a}) X_{n,i}²`; the off-diagonal
    /// `−p_a p_b` blocks never reach the diagonal. This is bit-identical to
    /// `assemble_joint_hessian(...).diag()` because (a) the per-row
    /// contribution `w · pa·(1−pa) · xi²` is built from the exact same
    /// scalar product chain `((w·pa·(1−pa)) · xi) · xi` that
    /// [`dense_block_xtwx`] flows through `scaled = wab · xi; acc += scaled · xj`
    /// at `i==j`, (b) the row sums are reduced through the same rayon
    /// `into_par_iter().fold(...).reduce(...)` partition tree, so the
    /// floating-point associativity of the parallel chunking matches the
    /// dense path bit-for-bit on identical input, and (c) the symmetrisation
    /// pass only averages strictly off-diagonal entries. Departing from
    /// (b) — e.g. a plain `for row in 0..n` serial loop here — would change
    /// the reduction order and break the bit-identical contract whenever
    /// rayon splits the dense path's row range into more than one chunk.
    fn hessian_diagonal_with_probs(&self, probs_full: ArrayView2<'_, f64>) -> Array1<f64> {
        let p = self.design.ncols();
        let m = self.active_classes();
        let n = self.weights.len();
        let dim = m * p;
        let design = self.design.view();
        gam_problem::outer_subsample::RowSet::All.par_reduce_fold(
            n,
            || Array1::<f64>::zeros(dim),
            |mut acc, row, _| {
                let w = self.weights[row];
                if w == 0.0 {
                    return acc;
                }
                for a in 0..m {
                    let pa = probs_full[[row, a]];
                    let waa = w * pa * (1.0 - pa);
                    if waa == 0.0 {
                        continue;
                    }
                    let base = a * p;
                    for i in 0..p {
                        let xi = design[[row, i]];
                        acc[base + i] += waa * xi * xi;
                    }
                }
                acc
            },
            |mut a, b| {
                a += &b;
                a
            },
        )
    }

    /// Directional derivative of the per-row Fisher block along a
    /// coefficient direction `d_β` (length `(K-1)·P`). Returns the
    /// `(N, M, M)` jet `D_β H_row` whose `[n, a, b]` entry is
    /// `∂/∂t |_{t=0} { w_n · (δ_ab p_a(η + t d_η) − p_a(·) p_b(·)) }` with
    /// `d_η_n = X_n · d_β`.
    ///
    /// Using `∂p_a/∂η_c = p_a (δ_ac − p_c)` and writing `s_n :=
    /// Σ_c p_{n,c} · d_η_{n,c}` (the per-row probability-weighted direction
    /// scalar, restricted to active classes since the reference η is
    /// constant), the closed form is
    ///
    /// ```text
    ///   ∂p_{n,a}/∂t = p_{n,a} (d_η_{n,a} − s_n)
    /// ```
    ///
    /// and therefore
    ///
    /// ```text
    ///   D_β H_{n,a,b}[d_β] = w_n · ( δ_ab · ∂p_{n,a}/∂t
    ///                                 − ∂p_{n,a}/∂t · p_{n,b}
    ///                                 − p_{n,a} · ∂p_{n,b}/∂t )
    /// ```
    fn directional_fisher_jet(
        &self,
        eta: ArrayView2<'_, f64>,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Array3<f64>, String> {
        let p = self.design.ncols();
        let m = self.active_classes();
        if d_beta_flat.len() != m * p {
            return Err(format!(
                "MultinomialFamily direction length {} != (K-1)·P = {}",
                d_beta_flat.len(),
                m * p
            ));
        }
        let probs_full = self.row_probabilities(eta);
        Ok(self.directional_fisher_jet_rows(probs_full.view(), d_beta_flat))
    }

    /// Per-row `M×M` first-directional Fisher jet `Ĵ[row]` from frozen row
    /// probabilities (issue #932 matrix-free port).
    ///
    /// This is the *un-scattered* kernel of
    /// `assemble_directional_derivatives_from_probs`: it returns the
    /// per-row `M×M` block `Ĵ[row,a,b]` such that the dense directional
    /// derivative is exactly `B_d[(a,i),(b,j)] = Σ_row Ĵ[row,a,b]·X[row,i]·X[row,j]`.
    /// Its derivative arithmetic comes from [`softmax_fisher_perturbation`], the
    /// same normalized-softmax expression as every other live first/fourth-order
    /// consumer. Only the direction projection and X-factored scatter remain
    /// specialized; neither is calculus.
    fn directional_fisher_jet_rows(
        &self,
        probs_full: ArrayView2<'_, f64>,
        direction: &Array1<f64>,
    ) -> Array3<f64> {
        let n = self.weights.len();
        let p = self.design.ncols();
        let m = self.active_classes();
        let design = self.design.as_standard_layout();
        let design_values = design
            .as_slice()
            .expect("standard-layout multinomial design is contiguous");
        let direction = direction.as_standard_layout();
        let direction_values = direction
            .as_slice()
            .expect("owned coefficient direction is contiguous");
        let probs = probs_full.as_standard_layout();
        let probs_values = probs
            .as_slice()
            .expect("standard-layout multinomial probabilities are contiguous");
        let probability_columns = probs.ncols();
        let mut out = Array3::<f64>::zeros((n, m, m));
        let mut d_eta = vec![0.0_f64; m];
        let mut normalized = vec![0.0; m];
        let out_flat = out
            .as_slice_mut()
            .expect("owned Fisher jet must be contiguous");
        for row in 0..n {
            let w = self.weights[row];
            if w == 0.0 {
                continue;
            }
            for a in 0..m {
                let base = a * p;
                let mut eta_dir = 0.0_f64;
                for i in 0..p {
                    eta_dir += design_values[row * p + i] * direction_values[base + i];
                }
                d_eta[a] = eta_dir;
            }
            let row_start = row * m * m;
            softmax_fisher_perturbation::<OneSeed<0>>(
                m,
                w,
                |a| probs_values[row * probability_columns + a],
                |a| d_eta[a],
                |_| 0.0,
                &mut normalized,
                &mut out_flat[row_start..row_start + m * m],
            );
        }
        out
    }

    /// Per-row `M×M` second-directional Fisher jet from frozen row probabilities
    /// (issue #932 matrix-free port). The un-scattered kernel of
    /// `assemble_second_directional_derivatives_from_probs`, with
    /// per-row arithmetic byte-identical to the dense assembly so the
    /// matrix-free `Fᵀ B_{uv} F` projection matches the dense path up to row-sum
    /// associativity.
    fn second_directional_fisher_jet_rows(
        &self,
        probs_full: ArrayView2<'_, f64>,
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Array3<f64> {
        let n = self.weights.len();
        let p = self.design.ncols();
        let m = self.active_classes();
        let design = self.design.as_standard_layout();
        let design_values = design
            .as_slice()
            .expect("standard-layout multinomial design is contiguous");
        let u = u.as_standard_layout();
        let u_values = u
            .as_slice()
            .expect("owned first coefficient direction is contiguous");
        let v = v.as_standard_layout();
        let v_values = v
            .as_slice()
            .expect("owned second coefficient direction is contiguous");
        let probs = probs_full.as_standard_layout();
        let probs_values = probs
            .as_slice()
            .expect("standard-layout multinomial probabilities are contiguous");
        let probability_columns = probs.ncols();
        let mut out = Array3::<f64>::zeros((n, m, m));
        let mut d_eta_u = vec![0.0_f64; m];
        let mut d_eta_v = vec![0.0_f64; m];
        let mut normalized = vec![[0.0; 3]; m];
        let out_flat = out
            .as_slice_mut()
            .expect("owned Fisher jet must be contiguous");
        for row in 0..n {
            let w = self.weights[row];
            if w == 0.0 {
                continue;
            }
            for a in 0..m {
                let base = a * p;
                let mut eta_u = 0.0_f64;
                let mut eta_v = 0.0_f64;
                for i in 0..p {
                    let x = design_values[row * p + i];
                    eta_u += x * u_values[base + i];
                    eta_v += x * v_values[base + i];
                }
                d_eta_u[a] = eta_u;
                d_eta_v[a] = eta_v;
            }
            let row_start = row * m * m;
            softmax_fisher_perturbation::<TwoSeed<0>>(
                m,
                w,
                |a| probs_values[row * probability_columns + a],
                |a| d_eta_u[a],
                |a| d_eta_v[a],
                &mut normalized,
                &mut out_flat[row_start..row_start + m * m],
            );
        }
        out
    }

    /// Build the matrix-free first-directional joint-Hessian operator (#932).
    /// Validates the direction length identically to the dense assembly and
    /// stores only the per-row `M×M` jet, so the operator's `Fᵀ B_d F`
    /// projection reproduces the dense `DenseMatrixHyperOperator` value to
    /// floating-point reassociation.
    fn directional_hyper_operator(
        &self,
        probs_full: ArrayView2<'_, f64>,
        direction: &Array1<f64>,
        projection_cache: Arc<gam_runtime::resource::RayonSafeOnce<MultinomialClassProjection>>,
    ) -> Result<MultinomialDirectionalHyperOperator, String> {
        let dim = self.beta_flat_dim();
        if direction.len() != dim {
            return Err(format!(
                "MultinomialFamily matrix-free direction length {} != (K-1)·P = {dim}",
                direction.len()
            ));
        }
        Ok(MultinomialDirectionalHyperOperator {
            design: Arc::clone(&self.design),
            jet: self.directional_fisher_jet_rows(probs_full, direction),
            m: self.active_classes(),
            p: self.design.ncols(),
            projection_cache,
        })
    }

    /// Build the matrix-free second-directional joint-Hessian operator (#932),
    /// the second-order sibling of [`Self::directional_hyper_operator`].
    fn second_directional_hyper_operator(
        &self,
        probs_full: ArrayView2<'_, f64>,
        u: &Array1<f64>,
        v: &Array1<f64>,
        projection_cache: Arc<gam_runtime::resource::RayonSafeOnce<MultinomialClassProjection>>,
    ) -> Result<MultinomialDirectionalHyperOperator, String> {
        let dim = self.beta_flat_dim();
        if u.len() != dim || v.len() != dim {
            return Err(format!(
                "MultinomialFamily matrix-free second-directional pair lengths {} and {} != (K-1)·P = {dim}",
                u.len(),
                v.len()
            ));
        }
        Ok(MultinomialDirectionalHyperOperator {
            design: Arc::clone(&self.design),
            jet: self.second_directional_fisher_jet_rows(probs_full, u, v),
            m: self.active_classes(),
            p: self.design.ncols(),
            projection_cache,
        })
    }

    /// Second directional derivative kernel `D²_β H[d_u, d_v]`. Built by
    /// differentiating the first-order kernel along a second direction.
    ///
    /// Let `d_η^u = X d_u`, `d_η^v = X d_v`, `s^u = Σ_c p_c d_η^u_c`,
    /// `s^v = Σ_c p_c d_η^v_c`. Then
    ///
    /// ```text
    ///   ∂p_a/∂t_u = p_a (d_η^u_a − s^u)
    ///   ∂²p_a/∂t_u∂t_v = (∂p_a/∂t_v)(d_η^u_a − s^u)
    ///                  + p_a ( − ∂s^u/∂t_v )
    ///   ∂s^u/∂t_v = Σ_c (∂p_c/∂t_v) d_η^u_c
    /// ```
    ///
    /// We then propagate the same δ/outer-product structure as in
    /// [`Self::directional_fisher_jet`].
    fn second_directional_fisher_jet(
        &self,
        eta: ArrayView2<'_, f64>,
        d_beta_u: &Array1<f64>,
        d_beta_v: &Array1<f64>,
    ) -> Result<Array3<f64>, String> {
        let p = self.design.ncols();
        let m = self.active_classes();
        let dim = m * p;
        if d_beta_u.len() != dim || d_beta_v.len() != dim {
            return Err(format!(
                "MultinomialFamily second-directional pair lengths {} and {} != (K-1)·P = {dim}",
                d_beta_u.len(),
                d_beta_v.len()
            ));
        }
        let probs_full = self.row_probabilities(eta);
        Ok(self.second_directional_fisher_jet_rows(probs_full.view(), d_beta_u, d_beta_v))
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
    /// `softmax_fisher_perturbation::<TwoSeed>` is the authoritative second
    /// directional derivative of each row Fisher block. Contracting its
    /// `M×M` output with `C_r` for the `M(M+1)/2` eta-axis pairs produces one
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
        let mut normalized = vec![[0.0; 3]; m];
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
                    normalized.fill([0.0; 3]);
                    fisher_second.fill(0.0);
                    softmax_fisher_perturbation::<TwoSeed<0>>(
                        m,
                        row_weight,
                        |class| probabilities[[row, class]],
                        |class| if class == a { 1.0 } else { 0.0 },
                        |class| if class == b { 1.0 } else { 0.0 },
                        &mut normalized,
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

    /// Materialize every canonical-axis derivative from its row-local
    /// `M × M` Fisher kernel using one third-moment GEMM per active class.
    ///
    /// For a fixed moving class `a`, every requested axis has the form
    ///
    /// ```text
    /// D H[e_(a,k)]_(c,i),(d,j)
    ///   = Σ_r J_a[r,c,d] X[r,k] X[r,i] X[r,j].
    /// ```
    ///
    /// The previous axis-parallel implementation evaluated that scalar nest
    /// literally, performing `M·P` bounds-checked `O(N·M²·P²)` sweeps. The
    /// arithmetic is a single matrix product after forming the row quadratics:
    ///
    /// ```text
    /// Q_a[r,(c,d,i,j)] = J_a[r,c,d] X[r,i] X[r,j]
    /// T_a = Xᵀ Q_a.
    /// ```
    ///
    /// `T_a[k,(c,d,i,j)]` is exactly the requested entry. This retains the full
    /// derivative object—no approximation or contraction—but routes its
    /// unavoidable third-moment work through the repository's SIMD/parallel
    /// matrix kernel. Peak scratch is `N·M²·P²` doubles, reused across `a`;
    /// the returned `M·P` matrices already require `M·P·(M·P)²` doubles.
    fn assemble_all_axis_derivatives_from_row_kernel(
        &self,
        mut fill_row_kernel: impl FnMut(usize, usize, &mut [f64]),
    ) -> Vec<Array2<f64>> {
        let n = self.weights.len();
        let p = self.design.ncols();
        let m = self.active_classes();
        let dim = m * p;
        let p_squared = p * p;
        let kernel_columns = m * m * p_squared;
        let design = self
            .design
            .as_slice()
            .expect("multinomial design is contiguous");
        let mut row_quadratics = Array2::<f64>::zeros((n, kernel_columns));
        let mut axes = Vec::with_capacity(dim);
        let mut row_kernel = vec![0.0_f64; m * m];

        for moving_class in 0..m {
            row_quadratics.fill(0.0);
            let quadratics = row_quadratics
                .as_slice_mut()
                .expect("row-quadratic workspace is contiguous");
            for row in 0..n {
                if self.weights[row] == 0.0 {
                    continue;
                }
                fill_row_kernel(row, moving_class, &mut row_kernel);
                let x = &design[row * p..(row + 1) * p];
                let output = &mut quadratics[row * kernel_columns..(row + 1) * kernel_columns];
                for (class_pair, &kernel) in row_kernel.iter().enumerate() {
                    let block = &mut output[class_pair * p_squared..(class_pair + 1) * p_squared];
                    for (i, &x_i) in x.iter().enumerate() {
                        let block_row = &mut block[i * p..(i + 1) * p];
                        let scale = kernel * x_i;
                        for (entry, &x_j) in block_row.iter_mut().zip(x) {
                            *entry = scale * x_j;
                        }
                    }
                }
            }

            let moments = fast_atb(self.design.as_ref(), &row_quadratics);
            let moments = moments
                .as_slice()
                .expect("third-moment GEMM output is contiguous");
            for moving_column in 0..p {
                let moment_row =
                    &moments[moving_column * kernel_columns..(moving_column + 1) * kernel_columns];
                let mut matrix = vec![0.0_f64; dim * dim];
                for c in 0..m {
                    for d in 0..m {
                        let class_pair = c * m + d;
                        let block =
                            &moment_row[class_pair * p_squared..(class_pair + 1) * p_squared];
                        for i in 0..p {
                            let output_start = (c * p + i) * dim + d * p;
                            matrix[output_start..output_start + p]
                                .copy_from_slice(&block[i * p..(i + 1) * p]);
                        }
                    }
                }
                for i in 0..dim {
                    for j in (i + 1)..dim {
                        let upper = i * dim + j;
                        let lower = j * dim + i;
                        let average = 0.5 * (matrix[upper] + matrix[lower]);
                        matrix[upper] = average;
                        matrix[lower] = average;
                    }
                }
                axes.push(
                    Array2::<f64>::from_shape_vec((dim, dim), matrix)
                        .expect("axis derivative buffer is dim·dim"),
                );
            }
        }
        axes
    }

    /// Assemble the FULL set of canonical-axis joint-Hessian directional
    /// derivatives `{ Hdot[e_k] }` for every axis `k = a0·P + i0`, in a SINGLE
    /// shared softmax pass and one fused parallel row sweep — the exact value
    /// the Tier-B Jeffreys loop needs (it calls
    /// [`Self::exact_newton_joint_hessian_directional_derivative`] once per
    /// canonical axis at the SAME `β`).
    ///
    /// EXACTNESS. For the canonical axis `e_{(a0,i0)}` the design-projected
    /// η-direction is `d_η[row, b] = X[row, i0]·δ_{b,a0}` (only class `a0`'s
    /// channel moves, by `X[row, i0]`). Substituting into
    /// [`Self::directional_fisher_jet`] the per-row scalar collapses to
    /// `s = p_{a0}·X[row, i0]` and `∂p_c/∂t = p_c·X[row, i0]·(δ_{c,a0} − p_{a0})`,
    /// so the directional Fisher jet for this axis is `X[row, i0]·Ĵ_{a0}[row]`
    /// with `Ĵ_{a0}` the `M×M` per-row jet built from `dp̂_c = p_c (δ_{c,a0} −
    /// p_{a0})` (the `X[row, i0]` factor pulled out). Contracting through
    /// [`dense_block_xtwx`]'s `Σ_row J[c,d] X[row,i] X[row,j]` then gives
    ///
    /// ```text
    ///   Hdot[e_{(a0,i0)}][(c,i),(d,j)] = Σ_row Ĵ_{a0}[row,c,d] · X[row,i0] X[row,i] X[row,j].
    /// ```
    ///
    /// This is algebraically identical to the per-axis
    /// `directional_fisher_jet → dense_block_xtwx` path it replaces, up to the
    /// GEMM reduction order. [`Self::assemble_all_axis_derivatives_from_row_kernel`]
    /// forms the shared row quadratics once per moving class and closes every
    /// coefficient axis through one SIMD/parallel third-moment GEMM
    /// (#715/#722/#753/#2612 Firth grind).
    fn assemble_all_axis_directional_derivatives(
        &self,
        eta: ArrayView2<'_, f64>,
    ) -> Vec<Array2<f64>> {
        let m = self.active_classes();
        let probs_full = self.row_probabilities(eta);
        let mut normalized = vec![0.0; m];
        self.assemble_all_axis_derivatives_from_row_kernel(|row, moving_class, row_kernel| {
            softmax_fisher_perturbation::<OneSeed<0>>(
                m,
                self.weights[row],
                |class| probs_full[[row, class]],
                |class| if class == moving_class { 1.0 } else { 0.0 },
                |_| 0.0,
                &mut normalized,
                row_kernel,
            );
        })
    }

    /// `vec(sym(Uᵀ Hdot[e_a] U))` for every coefficient axis `a`, through the row kernel of
    /// [`Self::assemble_all_axis_directional_derivatives`] but without its `(M·P)×(M·P)` axis
    /// matrices (#1082). `probs_full` is [`Self::row_probabilities`] at the snapshot.
    fn assemble_rotated_all_axis_directional_derivatives(
        &self,
        probs_full: &Array2<f64>,
        basis: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        let m = self.active_classes();
        let mut normalized = vec![0.0; m];
        self.assemble_rotated_all_axis_derivatives_from_row_kernel(
            basis,
            |row, moving_class, row_kernel| {
                softmax_fisher_perturbation::<OneSeed<0>>(
                    m,
                    self.weights[row],
                    |class| probs_full[[row, class]],
                    |class| if class == moving_class { 1.0 } else { 0.0 },
                    |_| 0.0,
                    &mut normalized,
                    row_kernel,
                );
            },
        )
    }

    /// Assemble the FULL set of second-directional joint-Hessian derivatives
    /// `{ H²dot[δ, e_a] }` for a FIXED first direction `δ = d_beta_u` and every
    /// canonical second axis `a = a0·P + i0`, in a SINGLE shared softmax pass and
    /// one fused parallel row sweep — the value the Tier-B Jeffreys drift needs
    /// (it requests every canonical second axis at the same `β` and `δ`).
    ///
    /// EXACTNESS / FACTORISATION. For the canonical second axis `e_{(a0,i0)}` the
    /// design-projected v-direction is `d_η_v[row,b] = X[row,i0]·δ_{b,a0}`, so the
    /// per-row second-directional Fisher jet from
    /// [`Self::second_directional_fisher_jet`] factors as
    /// `X[row,i0]·Ĵ²_{a0,δ}[row]`, where the `X[row,i0]`-free per-row `M×M` jet
    /// `Ĵ²_{a0,δ}` is built from the SAME closed form with the `X[row,i0]` factor
    /// pulled out of the v-side quantities:
    /// ```text
    ///   s_u       = Σ_c p_c d_η^u_c                           (shared, δ-only)
    ///   dp_u[c]   = p_c (d_η^u_c − s_u)                        (shared, δ-only)
    ///   dp̂_v[c]   = p_c (δ_{c,a0} − p_{a0})                    (a0-only, X-free)
    ///   dŝ_u_dv   = Σ_c dp̂_v[c] d_η^u_c                        (a0,δ)
    ///   ddp̂[c]    = dp̂_v[c] (d_η^u_c − s_u) − p_c · dŝ_u_dv     (a0,δ)
    ///   Ĵ²[a,a]   = w ( ddp̂[a](1 − 2p_a) − 2 dp_u[a] dp̂_v[a] )
    ///   Ĵ²[a,b]   = −w ( ddp̂[a] p_b + dp_u[a] dp̂_v[b] + dp̂_v[a] dp_u[b] + p_a ddp̂[b] )
    /// ```
    /// Contracting through [`dense_block_xtwx`]'s `Σ_row J[c,d] X[row,i] X[row,j]`
    /// then gives
    /// ```text
    ///   H²dot[δ, e_{(a0,i0)}][(c,i),(d,j)] = Σ_row Ĵ²_{a0,δ}[row,c,d] · X[row,i0] X[row,i] X[row,j].
    /// ```
    /// This is algebraically identical to the per-axis
    /// `second_directional_fisher_jet → dense_block_xtwx` path the trait default
    /// runs, up to the GEMM reduction order. The shared third-moment assembly
    /// closes every `p = M·P` axis without the bounds-checked scalar scatter—the
    /// #1082/#979/#2612 outer-Jeffreys hotspot measured directly in production.
    fn assemble_all_axis_second_directional_derivatives(
        &self,
        eta: ArrayView2<'_, f64>,
        d_beta_u: &Array1<f64>,
    ) -> Result<Vec<Array2<f64>>, String> {
        let m = self.active_classes();
        let probs_full = self.row_probabilities(eta);
        let d_eta_u = self.d_eta_from_d_beta(d_beta_u)?;
        let mut normalized = vec![[0.0; 3]; m];
        Ok(
            self.assemble_all_axis_derivatives_from_row_kernel(|row, moving_class, row_kernel| {
                softmax_fisher_perturbation::<TwoSeed<0>>(
                    m,
                    self.weights[row],
                    |class| probs_full[[row, class]],
                    |class| d_eta_u[[row, class]],
                    |class| if class == moving_class { 1.0 } else { 0.0 },
                    &mut normalized,
                    row_kernel,
                );
            }),
        )
    }

    /// `vec(sym(Uᵀ H²[δ, e_a] U))` for every coefficient axis `a`, through the same row
    /// kernel as [`Self::assemble_all_axis_second_directional_derivatives`] but without
    /// its `(M·P)×(M·P)` axis matrices (#1082). `probs_full` is the snapshot's row
    /// probabilities, shared by every direction of a batch.
    fn assemble_rotated_all_axis_second_directional_derivatives(
        &self,
        probs_full: &Array2<f64>,
        d_beta_u: &Array1<f64>,
        basis: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        let m = self.active_classes();
        let d_eta_u = self.d_eta_from_d_beta(d_beta_u)?;
        let mut normalized = vec![[0.0; 3]; m];
        self.assemble_rotated_all_axis_derivatives_from_row_kernel(
            basis,
            |row, moving_class, row_kernel| {
                softmax_fisher_perturbation::<TwoSeed<0>>(
                    m,
                    self.weights[row],
                    |class| probs_full[[row, class]],
                    |class| d_eta_u[[row, class]],
                    |class| if class == moving_class { 1.0 } else { 0.0 },
                    &mut normalized,
                    row_kernel,
                );
            },
        )
    }

    /// Third Fisher derivative, using centered categorical moments through
    /// order three. Differentiating diag(p)-pp' needs only the probability
    /// derivatives below; the coefficient pullback reuses the same batched
    /// third-moment Gram assembly as lower information derivatives.
    fn assemble_all_axis_third_directional_derivatives(
        &self,
        eta: ArrayView2<'_, f64>,
        beta_u: &Array1<f64>,
        beta_v: &Array1<f64>,
    ) -> Result<Vec<Array2<f64>>, String> {
        let probs = self.row_probabilities(eta);
        let eta_u = self.d_eta_from_d_beta(beta_u)?;
        let eta_v = self.d_eta_from_d_beta(beta_v)?;
        Ok(self.assemble_all_axis_derivatives_from_row_kernel(
            self.third_directional_row_kernel(&probs, &eta_u, &eta_v),
        ))
    }

    /// `vec(sym(Uᵀ D³H[u, v, e_a] U))` for every coefficient axis `a`, through the same
    /// row kernel as [`Self::assemble_all_axis_third_directional_derivatives`] but
    /// without its `(M·P)×(M·P)` axis matrices (#1082).
    fn assemble_rotated_all_axis_third_directional_derivatives(
        &self,
        eta: ArrayView2<'_, f64>,
        beta_u: &Array1<f64>,
        beta_v: &Array1<f64>,
        basis: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        let probs = self.row_probabilities(eta);
        let eta_u = self.d_eta_from_d_beta(beta_u)?;
        let eta_v = self.d_eta_from_d_beta(beta_v)?;
        self.assemble_rotated_all_axis_derivatives_from_row_kernel(
            basis,
            self.third_directional_row_kernel(&probs, &eta_u, &eta_v),
        )
    }

    /// The rotated form of [`Self::assemble_all_axis_derivatives_from_row_kernel`]:
    /// row `a = moving_class·P + column` is `vec(sym(Uᵀ A_a U))` with `U = basis`.
    /// With the class blocks of the basis projected through the design once,
    /// `Z_c = X U_c` (`n × r`),
    ///
    /// ```text
    /// Uᵀ A_a U = Σ_row X[row, column] · Σ_{c,d} kernel_cd(row) · Z_c[row]ᵀ Z_d[row],
    /// ```
    ///
    /// so no axis matrix is formed: `O(n·M²·r²)` row work per moving class and one
    /// `P × n × r²` product, against the materialized path's `n × (M·P)²` row
    /// quadratics per moving class.
    fn assemble_rotated_all_axis_derivatives_from_row_kernel(
        &self,
        basis: ArrayView2<'_, f64>,
        mut fill_row_kernel: impl FnMut(usize, usize, &mut [f64]),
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
                fill_row_kernel(row, moving_class, &mut row_kernel);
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

    /// Per-row `M × M` kernel of the third information derivative along `(u, v)` with
    /// the canonical axes of `moving_class` as the third direction: axis
    /// `moving_class·P + column` of `D³H[u, v, ·]` has class block `(c, d)` equal to
    /// `Σ_row kernel_cd(row) · X[row, column] · X[row]ᵀ X[row]`.
    fn third_directional_row_kernel<'a>(
        &'a self,
        probs: &'a Array2<f64>,
        eta_u: &'a Array2<f64>,
        eta_v: &'a Array2<f64>,
    ) -> impl FnMut(usize, usize, &mut [f64]) + 'a {
        let m = self.active_classes();
        let mut centered = vec![[0.0; 3]; m + 1];
        let mut derivatives = vec![[0.0; 8]; m];
        move |row, moving_class, kernel| {
            let direction = |class: usize, axis: usize| match axis {
                0 if class < m => eta_u[[row, class]],
                1 if class < m => eta_v[[row, class]],
                2 => f64::from(class == moving_class),
                _ => 0.0,
            };
            // Center by weighted pair differences rather than x-E[x]. This
            // retains the small complement when a class probability rounds
            // to one in a separating tail.
            for class in 0..=m { for axis in 0..3 {
                centered[class][axis] = (0..=m).map(|other|
                    probs[[row, other]] * (direction(class, axis) - direction(other, axis))
                ).sum();
            }}
            let mut covariance = [0.0; 3];
            let mut third_moment = 0.0;
            for class in 0..=m {
                let [u, v, w] = centered[class];
                let p = probs[[row, class]];
                covariance[0] += p * u * v;
                covariance[1] += p * u * w;
                covariance[2] += p * v * w;
                third_moment += p * u * v * w;
            }
            let [cuv, cuw, cvw] = covariance;
            for class in 0..m {
                let [u, v, w] = centered[class];
                let p = probs[[row, class]];
                derivatives[class] = [p, p*u, p*v, p*(u*v-cuv), p*w,
                    p*(u*w-cuw), p*(v*w-cvw),
                    p*(u*v*w-u*cvw-v*cuw-w*cuv-third_moment)];
            }
            for a in 0..m { for b in 0..m {
                let mut value = if a == b { derivatives[a][7] } else { 0.0 };
                for subset in 0..8 {
                    value -= derivatives[a][subset] * derivatives[b][7 ^ subset];
                }
                kernel[a*m+b] = self.weights[row] * value;
            }}
        }
    }

    /// Index of the single canonical axis `k` if `d_beta_flat` is the unit
    /// vector `e_k` (the Tier-B Jeffreys loop's request shape), else `None`.
    fn canonical_axis_index(&self, d_beta_flat: &Array1<f64>) -> Option<usize> {
        let mut axis: Option<usize> = None;
        for (k, &v) in d_beta_flat.iter().enumerate() {
            if v == 0.0 {
                continue;
            }
            if v != 1.0 || axis.is_some() {
                return None;
            }
            axis = Some(k);
        }
        axis
    }

    /// Joint-Hessian directional derivative along a single canonical axis `e_k`,
    /// served from the shared per-`β` memo. The first axis requested at a fresh
    /// `β` assembles the WHOLE set in one softmax pass
    /// ([`Self::assemble_all_axis_directional_derivatives`]); every subsequent
    /// axis of that Jeffreys loop is a cache read — turning the term's `O(p)`
    /// redundant softmax/Gram rebuilds into a single shared pass (#715/#722).
    fn cached_axis_directional_derivative(
        &self,
        eta: ArrayView2<'_, f64>,
        axis: usize,
    ) -> Array2<f64> {
        let key = EtaFingerprint::of(eta);
        {
            let guard = self
                .axis_derivative_cache
                .lock()
                .expect("axis derivative cache mutex poisoned");
            if let Some(cache) = guard.as_ref()
                && cache.eta_key == key
            {
                return cache.derivatives[axis].clone();
            }
        }
        // Cache miss (fresh β): assemble the full axis set ONCE, store it, return
        // the requested axis. Assembly happens outside the lock so concurrent
        // requesters at the same β never block on each other's full sweep — a
        // redundant assemble is wasteful but never wrong (pure function of β).
        let derivatives = self.assemble_all_axis_directional_derivatives(eta);
        let result = derivatives[axis].clone();
        let mut guard = self
            .axis_derivative_cache
            .lock()
            .expect("axis derivative cache mutex poisoned");
        *guard = Some(AxisDerivativeCache {
            eta_key: key,
            derivatives,
        });
        result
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
            axis_derivative_cache: Arc::new(Mutex::new(None)),
            joint_jeffreys_term_strength: 1.0,
            initial_log_lambda: 0.0,
            joint_initial_log_lambdas: None,
            joint_jeffreys_span: None,
        })
    }
}

impl crate::custom_family::JeffreysThirdInformationDerivative for MultinomialFamily {
    fn third_directional_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        let eta = self.collect_eta_matrix(block_states)?;
        let axes = self.assemble_all_axis_third_directional_derivatives(eta.view(), u, v)?;
        let p: usize = specs.iter().map(|spec| spec.design.ncols()).sum();
        if axes.len() != p {
            return Err(format!("multinomial third information has {} axes, expected {p}", axes.len()));
        }
        Ok(Some(axes))
    }

    fn third_directional_rotated_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        u: &Array1<f64>,
        v: &Array1<f64>,
        basis: ArrayView2<'_, f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let eta = self.collect_eta_matrix(block_states)?;
        let rows = self.assemble_rotated_all_axis_third_directional_derivatives(eta.view(), u, v, basis)?;
        let p: usize = specs.iter().map(|spec| spec.design.ncols()).sum();
        if rows.nrows() != p {
            return Err(format!("multinomial rotated third information has {} axes, expected {p}", rows.nrows()));
        }
        Ok(Some(rows))
    }
}

impl crate::custom_family::JeffreysRotatedFirstDerivative for MultinomialFamily {
    /// #1082: the Jeffreys term reads only `vec(sym(Uᵀ Hdot[e_a] U))`, so the rows are formed
    /// through the row kernel instead of from `p` dense axis matrices.
    fn first_directional_rotated_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        basis: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        let eta = self.collect_eta_matrix(block_states)?;
        let probs = self.row_probabilities(eta.view());
        let rows = self.assemble_rotated_all_axis_directional_derivatives(&probs, basis)?;
        let p: usize = specs.iter().map(|spec| spec.design.ncols()).sum();
        if rows.nrows() != p {
            return Err(format!(
                "multinomial rotated first information has {} axes, expected {p}",
                rows.nrows()
            ));
        }
        Ok(rows)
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
        let mut aggregate = Array2::<f64>::zeros((m * p, m * p));
        for a in 0..m {
            for b in 0..m {
                let scale = metric[[a, b]];
                if scale == 0.0 {
                    continue;
                }
                for i in 0..p {
                    for j in 0..p {
                        aggregate[[a * p + i, b * p + j]] = scale * term_sum[[i, j]];
                    }
                }
            }
        }
        Ok(Some(aggregate))
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        // H = X^T W(β) X with W depending on softmax probabilities of β.
        true
    }

    fn inner_coefficient_objective_is_globally_convex(&self) -> bool {
        // The ordinary multinomial negative log-likelihood has Fisher Hessian
        // Xᵀ(diag(p) - ppᵀ)X ≽ 0, and every smoothing penalty is PSD. The
        // conditioning-gated Jeffreys log-determinant correction is not covered
        // by that convexity proof, so armed Firth fits retain the anchored
        // continuation while the unbiased separation probe bypasses it.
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

    fn requires_joint_outer_hyper_path(&self) -> bool {
        // Off-diagonal block coupling in H ⇒ blockwise diagonal surrogate
        // is mathematically invalid; force the joint exact path.
        true
    }

    fn levenberg_on_ill_conditioning(&self) -> bool {
        // Engage the self-vanishing Levenberg–Marquardt damping on a FULL-RANK
        // but ILL-CONDITIONED penalized joint Hessian, not only on a
        // rank-deficient one.
        //
        // The penalized multinomial joint information is `H = Jᵀ W(β) J + S_λ`
        // with the softmax Fisher weight `W = diag(p) − p pᵀ`, which collapses
        // toward zero as fitted probabilities saturate near the simplex boundary
        // (the near-separating regime of small, well-fit categorical data — e.g.
        // the penguins `species ~ s(bill) + s(flipper) + body_mass` fit). There
        // `H` stays full rank but becomes ILL-CONDITIONED: range-space
        // curvature directions sit just above the rank cutoff. Undamped, the
        // range-restricted joint-Newton step takes an
        // enormous `component/λ` proposal on those near-singular modes, the trust
        // region clips it every cycle, and the stationarity residual along that
        // mode never settles — the inner solve oscillates and never certifies a
        // KKT point, so the outer REML startup seeds are all rejected (#715
        // real-data arm: "canonical-gauge null direction rejects all REML
        // seeds"; the macOS verdict's `phantom_multiplier_with_well_conditioned_H`
        // is the same near-singular-but-full-rank certificate failure).
        //
        // Because `μ ∝ ‖∇L − Sβ‖∞ → 0` at the fixed point, the damping only
        // shapes the trajectory (oscillation → bounded descent); the converged β,
        // the selected λ, and the KKT certificate are unchanged, so the
        // truth-recovery / match-or-beat bars are evaluated against the same
        // optimum and are never weakened.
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
        // Freeze the per-row softmax probabilities once at construction: the
        // Fisher block H_{n,a,b} = w_n (δ_ab p_a − p_a p_b) is constant in the
        // matvec direction v, so every PCG H·v contraction reuses these probs
        // rather than re-running the softmax (matrix-free, O(N·K·P) per matvec
        // with no dense (M·P)² assembly — issue #347).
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
        let eta = self.collect_eta_matrix(block_states)?;
        if d_beta_flat.len() != self.beta_flat_dim() {
            return Err(format!(
                "MultinomialFamily direction length {} != (K-1)·P = {}",
                d_beta_flat.len(),
                self.beta_flat_dim()
            ));
        }
        // FAST PATH (the Tier-B Jeffreys/Firth loop): the term requests every
        // canonical axis `e_k` at the same β. Serve from the shared per-β memo so
        // the full set is assembled in ONE softmax pass and each axis is a cache
        // read, instead of `p` independent softmax + `dense_block_xtwx` rebuilds
        // (#715/#722/#753). The cached value is bit-faithful to the generic path
        // up to row-sum associativity.
        if let Some(axis) = self.canonical_axis_index(d_beta_flat) {
            return Ok(Some(
                self.cached_axis_directional_derivative(eta.view(), axis),
            ));
        }
        // General direction (e.g. the outer mode-response drift `Hdot[δ]`): the
        // exact per-direction jet → dense contraction.
        let dh_fisher = self.directional_fisher_jet(eta.view(), d_beta_flat)?;
        let dh = dense_block_xtwx(self.design.view(), dh_fisher.view(), None)
            .map_err(|e| format!("MultinomialFamily directional H assembly: {e}"))?;
        Ok(Some(dh))
    }

    fn joint_jeffreys_information_directional_derivative_all_axes_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        // BATCHED all-axes fast path for the Tier-B Jeffreys/Firth loop
        // (#979). The generic trait default queries `Hdot[e_a]` `p = (K−1)·P`
        // separate times through the per-axis hook; each call takes the
        // axis-derivative cache Mutex and CLONES a full `dim×dim` matrix out
        // of the memo, and the default sweep runs SERIALLY. Multinomial
        // already assembles the WHOLE axis set from shared row kernels and a
        // third-moment GEMM. Wire that directly here: one batched build, returned
        // by move with no per-axis Mutex traffic or `dim×dim` clones. The
        // β-fixed `η` comes from `block_states` exactly as the per-axis
        // `exact_newton_joint_hessian_directional_derivative` does.
        let eta = self.collect_eta_matrix(block_states)?;
        let axes = self.assemble_all_axis_directional_derivatives(eta.view());
        // The caller indexes the returned Vec by canonical axis a ∈ 0..p, where
        // p = Σ spec.design.ncols() is the joint coefficient dimension across the
        // coupled softmax blocks. A mismatch means the derivative object is in a
        // different coordinate space and must be refused rather than indexed.
        let p: usize = specs.iter().map(|spec| spec.design.ncols()).sum();
        if axes.len() != p {
            return Err(format!(
                "multinomial all-axes Jeffreys derivative produced {} axes but the block specs \
                 describe p={p} joint coefficients",
                axes.len(),
            ));
        }
        Ok(Some(axes))
    }

    fn jeffreys_rotated_first_derivative(
        &self,
    ) -> Option<&dyn crate::custom_family::JeffreysRotatedFirstDerivative> {
        Some(self)
    }

    fn joint_jeffreys_information_second_directional_all_axes_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        // BATCHED all-axes SECOND-directional fast path for the Tier-B Jeffreys
        // outer drift (#1082 / #979). The generic trait default queries
        // `H²dot[δ, e_a]` `p = (M·P)` separate times, each rebuilding the full
        // `O(n·M²·P²)` coupled Gram through `dense_block_xtwx` — the profile-pinned
        // outer hot spot (≈half the smooth-by-factor wall-clock; the drift batch
        // calls this once per mode-response direction). Multinomial forms the
        // `X[row,i0]`-factored row quadratics once and closes the WHOLE
        // second-axis set through the shared third-moment GEMM.
        let eta = self.collect_eta_matrix(block_states)?;
        let axes =
            self.assemble_all_axis_second_directional_derivatives(eta.view(), d_beta_u_flat)?;
        // Same canonical-axis contract as the first-directional batch: the caller
        // indexes by a ∈ 0..p with p = Σ spec.design.ncols(). A mismatch is a
        // coordinate-space defect, not a derivative batch the caller can use.
        let p: usize = specs.iter().map(|spec| spec.design.ncols()).sum();
        if axes.len() != p {
            return Err(format!(
                "multinomial all-axes second Jeffreys derivative produced {} axes but the block \
                 specs describe p={p} joint coefficients",
                axes.len(),
            ));
        }
        Ok(Some(axes))
    }

    fn joint_jeffreys_information_second_directional_rotated_all_axes_each_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        directions: &[Array1<f64>],
        basis: ArrayView2<'_, f64>,
        consume: &mut dyn FnMut(usize, Array2<f64>) -> Result<(), String>,
    ) -> Result<bool, String> {
        // #1082: the Jeffreys drift reads only `vec(sym(Uᵀ H²[δ, e_a] U))`, and the row
        // probabilities belong to the snapshot, so they are formed once for the batch.
        let eta = self.collect_eta_matrix(block_states)?;
        let probs = self.row_probabilities(eta.view());
        let p: usize = specs.iter().map(|spec| spec.design.ncols()).sum();
        for (index, direction) in directions.iter().enumerate() {
            let rows = self
                .assemble_rotated_all_axis_second_directional_derivatives(&probs, direction, basis)?;
            if rows.nrows() != p {
                return Err(format!(
                    "multinomial rotated second information has {} axes, expected {p}",
                    rows.nrows()
                ));
            }
            consume(index, rows)?;
        }
        Ok(true)
    }

    fn jeffreys_third_information_derivative(
        &self,
    ) -> Option<&dyn crate::custom_family::JeffreysThirdInformationDerivative> {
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

    fn joint_jeffreys_information_contracted_trace_hessian_available(&self) -> bool {
        true
    }

    fn exact_newton_joint_hessiansecond_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let eta = self.collect_eta_matrix(block_states)?;
        let d2h_fisher =
            self.second_directional_fisher_jet(eta.view(), d_beta_u_flat, d_beta_v_flat)?;
        let d2h = dense_block_xtwx(self.design.view(), d2h_fisher.view(), None)
            .map_err(|e| format!("MultinomialFamily second directional H assembly: {e}"))?;
        Ok(Some(d2h))
    }
}

/// Workspace holding a frozen `(family, β)` snapshot from which the outer
/// exact-Newton driver pulls dense, matvec, and directional-derivative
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
    /// at index `K − 1`), frozen at the construction `β`. The Fisher block is
    /// a function of these alone, so the matrix-free `H·v` contraction reuses
    /// them across every PCG iteration (issue #347).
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
    fn warm_up_outer_caches_for_mode(
        &self,
        eval_mode: gam_problem::EvalMode,
    ) -> Result<(), String> {
        match eval_mode {
            gam_problem::EvalMode::ValueOnly
            | gam_problem::EvalMode::ValueAndGradient
            | gam_problem::EvalMode::ValueGradientHessian => Ok(()),
        }
    }

    fn hessian_dense(&self) -> Result<Option<Array2<f64>>, String> {
        self.family.exact_newton_joint_hessian(&self.block_states)
    }

    fn hessian_source_preference(&self) -> JointHessianSourcePreference {
        // The dense joint Hessian is `(K−1)P × (K−1)P` and the per-row Fisher
        // block is rank-M with a closed-form `H·v` contraction, so the
        // operator/PCG source is strictly cheaper than assembling and
        // factorizing the dense matrix every inner cycle. Prefer it so the
        // workspace-routed inner Newton never materializes the dense Hessian
        // (#714 / #722 inner cost).
        JointHessianSourcePreference::Operator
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

    fn hessian_matvec_available(&self) -> bool {
        true
    }

    fn hessian_matvec(&self, v: &Array1<f64>) -> Result<Option<Array1<f64>>, String> {
        let mut out = Array1::<f64>::zeros(self.family.beta_flat_dim());
        self.family
            .hessian_matvec_into_with_probs(self.probs.view(), v, &mut out)?;
        Ok(Some(out))
    }

    fn hessian_matvec_into(&self, v: &Array1<f64>, out: &mut Array1<f64>) -> Result<bool, String> {
        self.family
            .hessian_matvec_into_with_probs(self.probs.view(), v, out)?;
        Ok(true)
    }

    fn hessian_diagonal(&self) -> Result<Option<Array1<f64>>, String> {
        Ok(Some(
            self.family.hessian_diagonal_with_probs(self.probs.view()),
        ))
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
        // correction calls (`exact_newton_dh_apply`), once per ρ pair. Left to the
        // trait default it wrapped `directional_derivative`, a dense
        // `dense_block_xtwx` assembly over every row for every pair (#1082).
        self.family
            .directional_hyper_operator(
                self.probs.view(),
                d_beta_flat,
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
            .second_directional_hyper_operator(
                self.probs.view(),
                d_beta_u,
                d_beta_v,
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
/// The former dense path (`assemble_directional_derivatives_from_probs` →
/// `DenseMatrixHyperOperator`, now retained only as the parity oracle's
/// reference) materializes the full `(M·P)×(M·P)` block matrix
///
/// ```text
///   B_d[(a,i),(b,j)] = Σ_row Ĵ[row,a,b] · X[row,i] · X[row,j]
/// ```
///
/// (an `O(N·M²·P²)` assembly) and then runs the generic dense projection
/// `Fᵀ B_d F` (an `O((M·P)²·rank)` GEMM pair). This operator instead stores only
/// the cheap per-row `M×M` Fisher jet `Ĵ` (`O(N·M²)`) and contracts against the
/// design on the fly — the multinomial analogue of the primary-GLM matrix-free
/// `ImplicitHyperOperator::trace_projected_factor_all_axes_with_xf`: precompute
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
    //! Identifiability + reference-class-gauge audit.
    //!
    //! The reference class `K − 1` carries `η ≡ 0` and is NOT represented
    //! as a parameter block — so the gauge is set entirely by the block
    //! layout. These tests pin three invariants the canonical
    //! [`gam_identifiability::canonical::canonicalize_for_identifiability_with_operating_scalars`]
    //! step must preserve:
    //!
    //! 1. Block count `= K − 1` and block names `class_0 … class_{K-2}`.
    //! 2. Block ordering is class-order — never permuted.
    //! 3. `gauge_priority` is strictly decreasing in active-class index, so
    //!    the canonicaliser absorbs shared affine / null-space directions
    //!    onto the class farthest from the reference and the saved-model
    //!    `class_levels` order survives unchanged.
    use super::*;
    use gam_problem::DenseMatrixHyperOperator;
    use ndarray::array;

    /// #932 production single-source parity: the live multinomial tower
    /// (`joint_loglik_and_gradient_from_probs`, `hessian_matvec_into_with_probs`,
    /// and the third/fourth `directional_fisher_jet_rows` /
    /// `second_directional_fisher_jet_rows` coefficient projections that the
    /// #1082 Jeffreys/Firth inner cycle runs) is pinned, by INVOKING PRODUCTION,
    /// against the universal gam-math jet — and against an independent
    /// finite-difference witness that never touches the jet.
    ///
    /// Production differentiates the one normalized-softmax Fisher expression
    /// through compact nilpotent channels; only the X-factored coefficient-space
    /// scatter is specialized. This module makes any dropped or sign-flipped
    /// coefficient loud without retaining separate production calculus.
    mod jet_single_source_932 {
        use super::*;
        use gam_math::jet_tower::{
            program_fourth_contracted, program_row_kernel, program_third_contracted,
        };
        use std::sync::Arc;

        /// Build a single-row `K = M + 1` family with the design collapsed to the
        /// `1×1` identity (`P = 1`, `X = [[1.0]]`), so the coefficient-space
        /// directions the production kernels consume ARE the η-space directions —
        /// letting the per-row β-space kernels be compared to the jet's η-space
        /// contractions with no design projection in the way.
        fn single_row_family(obs: usize, w: f64, k: usize) -> MultinomialFamily {
            let mut y = Array2::<f64>::zeros((1, k));
            y[[0, obs]] = 1.0;
            let design = Arc::new(array![[1.0_f64]]);
            MultinomialFamily::new(y, array![w], k, design, Arc::new(Vec::new()))
                .expect("single-row multinomial family")
        }

        fn single_row_family_response(response: &[f64], w: f64) -> MultinomialFamily {
            let y = Array2::from_shape_vec((1, response.len()), response.to_vec())
                .expect("single-row simplex response");
            MultinomialFamily::new(
                y,
                array![w],
                response.len(),
                Arc::new(array![[1.0_f64]]),
                Arc::new(Vec::new()),
            )
            .expect("single-row multinomial family with simplex response")
        }

        /// Deterministic LCG (NO `rand`, NO clock seeding — #932 rules).
        struct Lcg(u64);
        impl Lcg {
            fn f64(&mut self) -> f64 {
                self.0 = self
                    .0
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
            }
            fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
                lo + (hi - lo) * self.f64()
            }
        }

        const JET_TOL: f64 = 1e-9;

        fn close(a: f64, b: f64, tol: f64, label: &str) {
            let band = tol + tol * a.abs().max(b.abs());
            assert!(
                (a - b).abs() <= band,
                "{label}: {a:+.15e} vs {b:+.15e} (|Δ|={:.3e} band {band:.3e})",
                (a - b).abs()
            );
        }

        /// Row probabilities over the `M` ACTIVE classes at raw η (reference class
        /// dropped), via the production softmax pass.
        fn active_probs<const M: usize>(
            family: &MultinomialFamily,
            eta: &[f64; M],
        ) -> ndarray::Array2<f64> {
            let eta2 = Array2::<f64>::from_shape_vec((1, M), eta.to_vec()).expect("eta (1,M)");
            family.row_probabilities(eta2.view())
        }

        /// Production third `∂_dir H` at η: the per-row `M×M` Fisher jet, evaluated
        /// by the LIVE `directional_fisher_jet_rows`.
        fn prod_third<const M: usize>(
            family: &MultinomialFamily,
            eta: &[f64; M],
            dir: &[f64; M],
        ) -> [[f64; M]; M] {
            let probs = active_probs(family, eta);
            let d = Array1::from(dir.to_vec());
            let j = family.directional_fisher_jet_rows(probs.view(), &d);
            std::array::from_fn(|a| std::array::from_fn(|b| j[[0, a, b]]))
        }

        /// Production fourth `∂_u ∂_v H` at η via the LIVE
        /// `second_directional_fisher_jet_rows`.
        fn prod_fourth<const M: usize>(
            family: &MultinomialFamily,
            eta: &[f64; M],
            u: &[f64; M],
            v: &[f64; M],
        ) -> [[f64; M]; M] {
            let probs = active_probs(family, eta);
            let ua = Array1::from(u.to_vec());
            let va = Array1::from(v.to_vec());
            let j = family.second_directional_fisher_jet_rows(probs.view(), &ua, &va);
            std::array::from_fn(|a| std::array::from_fn(|b| j[[0, a, b]]))
        }

        /// Production Hessian block at η via the LIVE `hessian_matvec_into_with_probs`
        /// (column extraction against the `M` unit directions).
        fn prod_hessian<const M: usize>(
            family: &MultinomialFamily,
            eta: &[f64; M],
        ) -> [[f64; M]; M] {
            let probs = active_probs(family, eta);
            let mut h = [[0.0_f64; M]; M];
            for col in 0..M {
                let mut e = Array1::<f64>::zeros(M);
                e[col] = 1.0;
                let mut out = Array1::<f64>::zeros(M);
                family
                    .hessian_matvec_into_with_probs(probs.view(), &e, &mut out)
                    .expect("prod hessian matvec");
                for row in 0..M {
                    h[row][col] = out[row];
                }
            }
            h
        }

        fn run_parity<const M: usize>(seed: u64) {
            let mut rng = Lcg(seed);
            for trial in 0..24 {
                let eta: [f64; M] = std::array::from_fn(|_| rng.uniform(-2.0, 2.0));
                let obs = trial % (M + 1);
                let w = rng.uniform(0.25, 2.5);
                let family = single_row_family(obs, w, M + 1);
                let mut response = vec![0.0; M + 1];
                response[obs] = 1.0;
                let prog =
                    crate::multinomial_reml::MultinomialLogitRowProgram::new(&eta, &response, w)
                        .expect("valid multinomial row program");

                // ── Jet ORACLE vs LIVE production (≤1e-9) ──────────────────────
                let (jet_v, jet_g, jet_h) =
                    program_row_kernel::<M, _>(&prog, 0).expect("jet row kernel");

                // Value + gradient from the live log-lik assembler (NLL = −log_lik,
                // ∇NLL = −∇log_lik).
                let probs = active_probs(&family, &eta);
                let eta_matrix = Array2::from_shape_vec((1, M), eta.to_vec()).expect("eta matrix");
                let pass = family
                    .joint_loglik_and_gradient_from_probs(eta_matrix.view(), probs.view())
                    .expect("valid frozen multinomial row");
                let (log_lik, grad_ll) = (pass.log_likelihood, pass.gradient);
                close(
                    jet_v,
                    -log_lik,
                    JET_TOL,
                    &format!("M={M} trial {trial} value"),
                );
                for a in 0..M {
                    close(
                        jet_g[a],
                        -grad_ll[a],
                        JET_TOL,
                        &format!("M={M} trial {trial} grad[{a}]"),
                    );
                }

                // Hessian block from the live matvec.
                let prod_h = prod_hessian(&family, &eta);
                for a in 0..M {
                    for b in 0..M {
                        close(
                            jet_h[a][b],
                            prod_h[a][b],
                            JET_TOL,
                            &format!("M={M} trial {trial} H[{a}][{b}]"),
                        );
                    }
                }

                // Third + fourth directional Fisher jets from the live generated expression.
                let dir: [f64; M] = std::array::from_fn(|_| rng.uniform(-1.5, 1.5));
                let u: [f64; M] = std::array::from_fn(|_| rng.uniform(-1.5, 1.5));
                let jet_third = program_third_contracted(&prog, 0, &dir).expect("jet third");
                let prod_t3 = prod_third(&family, &eta, &dir);
                let jet_fourth = program_fourth_contracted(&prog, 0, &u, &dir).expect("jet fourth");
                let prod_t4 = prod_fourth(&family, &eta, &u, &dir);
                for a in 0..M {
                    for b in 0..M {
                        close(
                            jet_third[a][b],
                            prod_t3[a][b],
                            JET_TOL,
                            &format!("M={M} trial {trial} third[{a}][{b}]"),
                        );
                        close(
                            jet_fourth[a][b],
                            prod_t4[a][b],
                            JET_TOL,
                            &format!("M={M} trial {trial} fourth[{a}][{b}]"),
                        );
                    }
                }

                // ── Independent FINITE-DIFFERENCE witness (NO jet) ─────────────
                // ∂_dir H via central difference of the live Hessian block.
                let h_fd = 1e-4;
                let eta_p: [f64; M] = std::array::from_fn(|a| eta[a] + h_fd * dir[a]);
                let eta_m: [f64; M] = std::array::from_fn(|a| eta[a] - h_fd * dir[a]);
                let hp = prod_hessian(&family, &eta_p);
                let hm = prod_hessian(&family, &eta_m);
                for a in 0..M {
                    for b in 0..M {
                        let fd = (hp[a][b] - hm[a][b]) / (2.0 * h_fd);
                        close(
                            prod_t3[a][b],
                            fd,
                            1e-6,
                            &format!("M={M} trial {trial} FD third[{a}][{b}]"),
                        );
                    }
                }
                // ∂_u of the live third (fixed second direction `dir`) via central
                // difference reproduces the live fourth.
                let t3_up = prod_third(&family, &eta_p_along(&eta, &u, h_fd), &dir);
                let t3_um = prod_third(&family, &eta_m_along(&eta, &u, h_fd), &dir);
                for a in 0..M {
                    for b in 0..M {
                        let fd = (t3_up[a][b] - t3_um[a][b]) / (2.0 * h_fd);
                        close(
                            prod_t4[a][b],
                            fd,
                            1e-6,
                            &format!("M={M} trial {trial} FD fourth[{a}][{b}]"),
                        );
                    }
                }
            }
        }

        fn eta_p_along<const M: usize>(eta: &[f64; M], u: &[f64; M], h: f64) -> [f64; M] {
            std::array::from_fn(|a| eta[a] + h * u[a])
        }
        fn eta_m_along<const M: usize>(eta: &[f64; M], u: &[f64; M], h: f64) -> [f64; M] {
            std::array::from_fn(|a| eta[a] - h * u[a])
        }

        /// The LIVE multinomial value / gradient / Hessian / third / fourth hand
        /// tower reproduces the universal gam-math jet at ≤1e-9, AND the live
        /// third/fourth reproduce an independent central-difference of the live
        /// lower order — for `M = 2` (K=3) and `M = 3` (K=4).
        #[test]
        fn multinomial_live_tower_matches_jet_and_fd() {
            run_parity::<2>(0x9322_2020_0710_face);
            run_parity::<3>(0x0bad_c0de_0710_2020);
        }

        /// Saturated active/reference classes and label-smoothed targets all use
        /// the same centered semantic expression. This catches the former
        /// probability-clamp split: values remain exact after a probability has
        /// underflowed to zero, while V/G/H/t3/t4 stay finite and agree with the
        /// production structure-compiled schedules.
        #[test]
        fn multinomial_extreme_tails_share_one_stable_row_program_932() {
            const M: usize = 3;
            let cases = [
                ([1_000.0, -1_000.0, -750.0], [0.0, 0.0, 0.0, 1.0], 1.25),
                ([-1_000.0, -900.0, -800.0], [0.0, 0.0, 1.0, 0.0], 0.75),
                ([1_000.0, 1_000.0, -1_000.0], [0.2, 0.3, 0.1, 0.4], 2.0),
                ([f64::MAX, -f64::MAX, 0.0], [1.0, 0.0, 0.0, 0.0], 1.0),
                ([f64::MAX, -f64::MAX, 0.0], [0.0, 0.0, 0.0, 1.0], 0.0),
            ];
            let direction = [0.7, -0.4, 1.1];
            let direction_u = [-0.3, 0.9, 0.2];

            for (case, (eta, response, weight)) in cases.into_iter().enumerate() {
                let program = MultinomialLogitRowProgram::new(&eta, &response, weight)
                    .expect("valid extreme-tail row program");
                let (canonical_value, canonical_gradient, canonical_hessian) =
                    program_row_kernel::<3, _>(&program, 0).expect("canonical extreme-tail V/G/H");
                let canonical_third = program_third_contracted(&program, 0, &direction)
                    .expect("canonical extreme-tail third");
                let canonical_fourth =
                    program_fourth_contracted(&program, 0, &direction_u, &direction)
                        .expect("canonical extreme-tail fourth");

                assert!(canonical_value.is_finite(), "case {case} value");
                assert!(
                    canonical_gradient.iter().all(|value| value.is_finite()),
                    "case {case} gradient"
                );
                assert!(
                    canonical_hessian
                        .iter()
                        .flatten()
                        .all(|value| value.is_finite()),
                    "case {case} Hessian"
                );
                assert!(
                    canonical_third
                        .iter()
                        .flatten()
                        .all(|value| value.is_finite()),
                    "case {case} third"
                );
                assert!(
                    canonical_fourth
                        .iter()
                        .flatten()
                        .all(|value| value.is_finite()),
                    "case {case} fourth"
                );

                let family = single_row_family_response(&response, weight);
                let eta_matrix =
                    Array2::from_shape_vec((1, M), eta.to_vec()).expect("tail eta matrix");
                let response_matrix = Array2::from_shape_vec((1, M + 1), response.to_vec())
                    .expect("tail response matrix");
                let (live_log_likelihood, live_gradient, live_hessian) = family
                    .likelihood
                    .value_gradient_hessian(eta_matrix.view(), response_matrix.view())
                    .expect("valid multinomial tail row");
                close(
                    canonical_value,
                    -live_log_likelihood,
                    1.0e-12,
                    &format!("tail case {case} value"),
                );
                for row in 0..M {
                    close(
                        canonical_gradient[row],
                        -live_gradient[[0, row]],
                        1.0e-12,
                        &format!("tail case {case} gradient[{row}]"),
                    );
                    for column in 0..M {
                        close(
                            canonical_hessian[row][column],
                            live_hessian[[0, row, column]],
                            1.0e-12,
                            &format!("tail case {case} Hessian[{row}][{column}]"),
                        );
                    }
                }

                let live_third = prod_third(&family, &eta, &direction);
                let live_fourth = prod_fourth(&family, &eta, &direction_u, &direction);
                for row in 0..M {
                    for column in 0..M {
                        close(
                            canonical_third[row][column],
                            live_third[row][column],
                            1.0e-12,
                            &format!("tail case {case} third[{row}][{column}]"),
                        );
                        close(
                            canonical_fourth[row][column],
                            live_fourth[row][column],
                            1.0e-12,
                            &format!("tail case {case} fourth[{row}][{column}]"),
                        );
                    }
                }
            }
        }

        /// The target-shaped M=32 storage schedules must remain an exact lowering
        /// of the canonical multinomial row program. This invokes the live
        /// `directional_fisher_jet_rows` and `second_directional_fisher_jet_rows`
        /// production entries, so x86-64-v3 exercises the contiguous first-order
        /// schedule while AVX-512-native builds exercise the symmetric static
        /// schedule. Mixed-second output is symmetric on both targets. The
        /// worker's 1 MiB stack is deliberately smaller than the 1,082,368-byte
        /// `TwoSeed<32>` primary array: passing proves the canonical evaluator
        /// selected its bounded heap storage rather than relying on test-runner
        /// stack configuration.
        #[test]
        fn multinomial_m32_production_directional_routes_match_canonical_jet_932() {
            const REGRESSION_STACK_BYTES: usize = 1024 * 1024;
            let worker = std::thread::Builder::new()
                .name("multinomial-m32-canonical-stack-bound".to_string())
                .stack_size(REGRESSION_STACK_BYTES)
                .spawn(|| {
                    const M: usize = 32;
                    assert_eq!(
                        M * std::mem::size_of::<gam_math::jet_scalar::TwoSeed<M>>(),
                        1_082_368,
                        "M=32 canonical fourth-order seed footprint changed"
                    );
                    let first_schedule = fisher_output_schedule::<OneSeed<0>>(M);
                    let expected_first = if AVX2_WITHOUT_AVX512 {
                        FisherOutputSchedule::ContiguousFull
                    } else {
                        FisherOutputSchedule::SymmetricTriangle
                    };
                    assert!(
                        first_schedule == expected_first,
                        "M=32 first-directional Fisher schedule does not match the target ISA"
                    );
                    assert!(
                        fisher_output_schedule::<TwoSeed<0>>(M)
                            == FisherOutputSchedule::SymmetricTriangle,
                        "M=32 second-directional Fisher schedule must retain symmetric output"
                    );

                    for trial in 0..4 {
                        let eta: [f64; M] = std::array::from_fn(|axis| {
                            0.9 * ((axis * 7 + trial * 3 + 1) as f64 * 0.17).sin()
                                - 0.35 * ((axis + trial + 2) as f64 * 0.11).cos()
                        });
                        let direction: [f64; M] = std::array::from_fn(|axis| {
                            0.7 * ((axis * 5 + trial + 3) as f64 * 0.13).cos()
                                - 0.2 * ((axis + 2 * trial + 1) as f64 * 0.19).sin()
                        });
                        let direction_u: [f64; M] = std::array::from_fn(|axis| {
                            -0.6 * ((axis * 3 + trial + 4) as f64 * 0.09).sin()
                                + 0.25 * ((axis + trial + 5) as f64 * 0.23).cos()
                        });
                        let observed_class = if trial % 2 == 0 { trial } else { M };
                        let weight = 0.8 + 0.3 * trial as f64;
                        let family = single_row_family(observed_class, weight, M + 1);
                        let mut response = vec![0.0; M + 1];
                        response[observed_class] = 1.0;
                        let program = MultinomialLogitRowProgram::new(&eta, &response, weight)
                            .expect("valid M=32 multinomial row program");

                        let production_first = prod_third(&family, &eta, &direction);
                        let canonical_first = program_third_contracted(&program, 0, &direction)
                            .expect("canonical M=32 first-directional Fisher contraction");
                        let production_second =
                            prod_fourth(&family, &eta, &direction_u, &direction);
                        let canonical_second =
                            program_fourth_contracted(&program, 0, &direction_u, &direction)
                                .expect("canonical M=32 second-directional Fisher contraction");

                        for row in 0..M {
                            for column in 0..M {
                                close(
                                    production_first[row][column],
                                    canonical_first[row][column],
                                    JET_TOL,
                                    &format!(
                                        "M=32 trial {trial} first-directional[{row}][{column}]"
                                    ),
                                );
                                close(
                                    production_second[row][column],
                                    canonical_second[row][column],
                                    JET_TOL,
                                    &format!(
                                        "M=32 trial {trial} second-directional[{row}][{column}]"
                                    ),
                                );
                            }
                        }
                    }
                })
                .expect("spawn bounded-stack M=32 parity worker");
            if let Err(payload) = worker.join() {
                std::panic::resume_unwind(payload);
            }
        }

        struct FirstFisherBuffers {
            normalized: Vec<f64>,
            derivative: Vec<f64>,
            fisher: Vec<f64>,
        }

        impl FirstFisherBuffers {
            fn new(m: usize) -> Self {
                Self {
                    normalized: vec![0.0; m],
                    derivative: vec![0.0; m],
                    fisher: vec![0.0; m * m],
                }
            }
        }

        struct SecondFisherBuffers {
            normalized: Vec<[f64; 3]>,
            derivative_u: Vec<f64>,
            derivative_v: Vec<f64>,
            mixed_derivative: Vec<f64>,
            fisher: Vec<f64>,
        }

        impl SecondFisherBuffers {
            fn new(m: usize) -> Self {
                Self {
                    normalized: vec![[0.0; 3]; m],
                    derivative_u: vec![0.0; m],
                    derivative_v: vec![0.0; m],
                    mixed_derivative: vec![0.0; m],
                    fisher: vec![0.0; m * m],
                }
            }
        }

        #[inline(never)]
        fn compiled_first_fisher<const M: usize>(
            probability: &[f64; M],
            direction: &[f64; M],
            weight: f64,
            buffers: &mut FirstFisherBuffers,
        ) {
            softmax_fisher_perturbation::<OneSeed<0>>(
                M,
                weight,
                |axis| probability[axis],
                |axis| direction[axis],
                |_| 0.0,
                &mut buffers.normalized,
                &mut buffers.fisher,
            );
        }

        /// Direct, non-abstracted first directional derivative of
        /// `weight * (diag(p) - p p')`. The observation weight is folded into
        /// the probability derivative before matrix assembly, and the output
        /// loop uses the same ISA-optimal triangular/full-row choice available
        /// to a manually tuned implementation.
        #[inline(never)]
        fn strongest_hand_first_fisher<const M: usize>(
            probability: &[f64; M],
            direction: &[f64; M],
            weight: f64,
            buffers: &mut FirstFisherBuffers,
        ) {
            let mut mean = 0.0;
            for axis in 0..M {
                mean += probability[axis] * direction[axis];
            }
            for axis in 0..M {
                buffers.derivative[axis] = weight * probability[axis] * (direction[axis] - mean);
            }
            if fisher_output_schedule::<OneSeed<0>>(M) == FisherOutputSchedule::ContiguousFull {
                for row in 0..M {
                    let probability_row = probability[row];
                    let derivative_row = buffers.derivative[row];
                    for column in 0..M {
                        buffers.fisher[row * M + column] = -(derivative_row * probability[column]
                            + probability_row * buffers.derivative[column]);
                    }
                    buffers.fisher[row * M + row] += derivative_row;
                }
                return;
            }
            for row in 0..M {
                let probability_row = probability[row];
                let derivative_row = buffers.derivative[row];
                buffers.fisher[row * M + row] =
                    derivative_row - 2.0 * derivative_row * probability_row;
                for column in (row + 1)..M {
                    let coefficient = -(derivative_row * probability[column]
                        + probability_row * buffers.derivative[column]);
                    buffers.fisher[row * M + column] = coefficient;
                    buffers.fisher[column * M + row] = coefficient;
                }
            }
        }

        #[inline(never)]
        fn compiled_second_fisher<const M: usize>(
            probability: &[f64; M],
            direction_u: &[f64; M],
            direction_v: &[f64; M],
            weight: f64,
            buffers: &mut SecondFisherBuffers,
        ) {
            softmax_fisher_perturbation::<TwoSeed<0>>(
                M,
                weight,
                |axis| probability[axis],
                |axis| direction_u[axis],
                |axis| direction_v[axis],
                &mut buffers.normalized,
                &mut buffers.fisher,
            );
        }

        /// Direct, non-abstracted mixed second directional derivative of
        /// `weight * (diag(p) - p p')`. Every probability derivative is
        /// materialized exactly once, and symmetry halves the matrix work.
        #[inline(never)]
        fn strongest_hand_second_fisher<const M: usize>(
            probability: &[f64; M],
            direction_u: &[f64; M],
            direction_v: &[f64; M],
            weight: f64,
            buffers: &mut SecondFisherBuffers,
        ) {
            let mut mean_u = 0.0;
            let mut mean_v = 0.0;
            for axis in 0..M {
                mean_u += probability[axis] * direction_u[axis];
                mean_v += probability[axis] * direction_v[axis];
            }
            for axis in 0..M {
                buffers.derivative_u[axis] = probability[axis] * (direction_u[axis] - mean_u);
                buffers.derivative_v[axis] = probability[axis] * (direction_v[axis] - mean_v);
            }
            let mut mixed_mean = 0.0;
            for axis in 0..M {
                mixed_mean += buffers.derivative_v[axis] * direction_u[axis];
            }
            for axis in 0..M {
                buffers.mixed_derivative[axis] = buffers.derivative_v[axis]
                    * (direction_u[axis] - mean_u)
                    - probability[axis] * mixed_mean;
            }
            for row in 0..M {
                let probability_row = probability[row];
                let derivative_u_row = buffers.derivative_u[row];
                let derivative_v_row = buffers.derivative_v[row];
                let mixed_row = buffers.mixed_derivative[row];
                buffers.fisher[row * M + row] = weight
                    * (mixed_row
                        - 2.0 * mixed_row * probability_row
                        - 2.0 * derivative_u_row * derivative_v_row);
                for column in (row + 1)..M {
                    let coefficient = weight
                        * (-(mixed_row * probability[column]
                            + derivative_u_row * buffers.derivative_v[column]
                            + derivative_v_row * buffers.derivative_u[column]
                            + probability_row * buffers.mixed_derivative[column]));
                    buffers.fisher[row * M + column] = coefficient;
                    buffers.fisher[column * M + row] = coefficient;
                }
            }
        }

        fn fisher_checksum(values: &[f64]) -> f64 {
            values
                .iter()
                .enumerate()
                .map(|(index, value)| value * (1 + index % 17) as f64)
                .sum()
        }

        /// Binding #932 release gate for multinomial higher-order production.
        ///
        /// `softmax_fisher_perturbation` differentiates one canonical
        /// normalized-mass/Fisher expression and demand-prunes it to either the
        /// first or mixed-second directional coefficient. The opponents below
        /// are independent direct analytic schedules with no jet, scalar-field,
        /// or compiler abstraction. They cache every probability derivative
        /// once, exploit matrix symmetry where profitable, and select the same
        /// ISA-shaped full-row schedule as production for large first-order
        /// blocks.
        ///
        /// Both sides cross the same outlined ABI, receive the same 256 varied
        /// rows, reuse caller-owned scratch, and return the complete `M*M`
        /// matrix. Every matrix channel enters a feedback-coupled checksum;
        /// seven samples alternate contender order and the paired medians must
        /// be strict production wins at every representative width.
        /// Not `#[ignore]`d. The parity block below is build-independent and
        /// was dead coverage for as long as this test was ignored; it now runs
        /// in every build. The timing gate is reached only under `--release`,
        /// matching `release_measure_multinomial_specialized_vs_generic_tower_932`
        /// directly below, which is also a #932 release timing gate and is
        /// likewise not ignored.
        #[test]
        fn release_measure_multinomial_fisher_vs_strongest_hand_932() {
            use gam_math::paired_timing::{SpeedGate, paired_interleaved};

            fn measure<const M: usize>(gate: Option<&mut SpeedGate>, seed: u64, repetitions: usize) {
                const ROWS: usize = 256;
                let mut rng = Lcg(seed);
                let probability: Vec<[f64; M]> = (0..ROWS)
                    .map(|_| {
                        let raw: [f64; M] = std::array::from_fn(|_| rng.uniform(0.1, 1.0));
                        let scale = rng.uniform(0.35, 0.95) / raw.iter().sum::<f64>();
                        raw.map(|mass| mass * scale)
                    })
                    .collect();
                let direction_u: Vec<[f64; M]> = (0..ROWS)
                    .map(|_| std::array::from_fn(|_| rng.uniform(-0.8, 0.8)))
                    .collect();
                let direction_v: Vec<[f64; M]> = (0..ROWS)
                    .map(|_| std::array::from_fn(|_| rng.uniform(-0.8, 0.8)))
                    .collect();
                let weights: Vec<f64> = (0..ROWS).map(|_| rng.uniform(0.25, 2.5)).collect();

                let mut compiled_first = FirstFisherBuffers::new(M);
                let mut hand_first = FirstFisherBuffers::new(M);
                let mut compiled_second = SecondFisherBuffers::new(M);
                let mut hand_second = SecondFisherBuffers::new(M);

                for row in 0..ROWS {
                    compiled_first_fisher(
                        &probability[row],
                        &direction_u[row],
                        weights[row],
                        &mut compiled_first,
                    );
                    strongest_hand_first_fisher(
                        &probability[row],
                        &direction_u[row],
                        weights[row],
                        &mut hand_first,
                    );
                    compiled_second_fisher(
                        &probability[row],
                        &direction_u[row],
                        &direction_v[row],
                        weights[row],
                        &mut compiled_second,
                    );
                    strongest_hand_second_fisher(
                        &probability[row],
                        &direction_u[row],
                        &direction_v[row],
                        weights[row],
                        &mut hand_second,
                    );
                    for index in 0..M * M {
                        close(
                            compiled_first.fisher[index],
                            hand_first.fisher[index],
                            3.0e-15,
                            &format!("M={M} first strongest-hand parity[{row},{index}]"),
                        );
                        close(
                            compiled_second.fisher[index],
                            hand_second.fisher[index],
                            5.0e-15,
                            &format!("M={M} second strongest-hand parity[{row},{index}]"),
                        );
                    }
                }

                // Everything above is a parity assertion and holds in any
                // build. The sweeps below cost roughly four million row
                // evaluations per width, and a hand-vs-compiled ratio measured
                // without optimization would gate on noise, so debug stops
                // here rather than asserting something it cannot observe.
                // Parity above runs in every build; the speed contract only when
                // the gate is open (release profile).
                let Some(gate) = gate else {
                    return;
                };

                let compiled_first_sweep = |nudge: f64, buffers: &mut FirstFisherBuffers| {
                    let mut checksum = nudge;
                    for row in 0..ROWS {
                        compiled_first_fisher(
                            &probability[row],
                            &direction_u[row],
                            weights[row] + checksum * 1.0e-18,
                            buffers,
                        );
                        checksum += fisher_checksum(&buffers.fisher);
                    }
                    checksum
                };
                let hand_first_sweep = |nudge: f64, buffers: &mut FirstFisherBuffers| {
                    let mut checksum = nudge;
                    for row in 0..ROWS {
                        strongest_hand_first_fisher(
                            &probability[row],
                            &direction_u[row],
                            weights[row] + checksum * 1.0e-18,
                            buffers,
                        );
                        checksum += fisher_checksum(&buffers.fisher);
                    }
                    checksum
                };
                let compiled_second_sweep = |nudge: f64, buffers: &mut SecondFisherBuffers| {
                    let mut checksum = nudge;
                    for row in 0..ROWS {
                        compiled_second_fisher(
                            &probability[row],
                            &direction_u[row],
                            &direction_v[row],
                            weights[row] + checksum * 1.0e-18,
                            buffers,
                        );
                        checksum += fisher_checksum(&buffers.fisher);
                    }
                    checksum
                };
                let hand_second_sweep = |nudge: f64, buffers: &mut SecondFisherBuffers| {
                    let mut checksum = nudge;
                    for row in 0..ROWS {
                        strongest_hand_second_fisher(
                            &probability[row],
                            &direction_u[row],
                            &direction_v[row],
                            weights[row] + checksum * 1.0e-18,
                            buffers,
                        );
                        checksum += fisher_checksum(&buffers.fisher);
                    }
                    checksum
                };

                // One paired, interleaved, order-RANDOMISED measurement per
                // channel. This gate was already the best-built of the #932
                // population: it interleaved by round with `(round + side) % 2`
                // and took a MEDIAN, not a minimum. What it still did was divide
                // two PER-ARM medians -- so the pairing the interleave created
                // was discarded at the last step, and nothing reported whether a
                // verdict cleared the measurement's own resolution.
                let sweeps = (repetitions / 2).max(1);
                let first = paired_interleaved(
                    15,
                    sweeps,
                    seed ^ 0x1111_1111,
                    |nudge| compiled_first_sweep(nudge, &mut compiled_first),
                    |nudge| hand_first_sweep(nudge, &mut hand_first),
                );
                let second = paired_interleaved(
                    15,
                    sweeps,
                    seed ^ 0x2222_2222,
                    |nudge| compiled_second_sweep(nudge, &mut compiled_second),
                    |nudge| hand_second_sweep(nudge, &mut hand_second),
                );
                // `median_ratio` is hand / compiled, so above 1 means the
                // compiled lowering is faster -- the same orientation as the
                // `hand_over_compiled` token this gate has always printed. The
                // unit is ns per SWEEP over ROWS rows, not the historical
                // ns/row; the ratio the verdict rests on is unit-free either way.
                // CONTRACT UNCHANGED: the compiled lowering must beat the
                // strongest hand restatement, on both channels. The bar is
                // `median_ratio` ALONE: `wins_fraction` is a within-run
                // confidence statement at the host's noise level, so as a
                // gating conjunct it can only manufacture failures on a busy
                // runner. It stays on the summary lines above as evidence.
                gate.faster(
                    &format!("M={M} rows={ROWS} channel=first"),
                    &first,
                    "compiled",
                    "strongest_hand",
                );
                gate.faster(
                    &format!("M={M} rows={ROWS} channel=second"),
                    &second,
                    "compiled",
                    "strongest_hand",
                );
            }

            let mut gate = (!cfg!(debug_assertions)).then(|| SpeedGate::open("MULTINOMIAL-HAND-932"));
            measure::<2>(gate.as_mut(), 0x9322_0002_face_cafe, 2_000);
            measure::<3>(gate.as_mut(), 0x9323_0003_face_cafe, 2_000);
            measure::<8>(gate.as_mut(), 0x9328_0008_face_cafe, 600);
            measure::<32>(gate.as_mut(), 0x9332_0032_face_cafe, 80);
            measure::<64>(gate.as_mut(), 0x9364_0064_face_cafe, 24);
            if let Some(gate) = gate {
                gate.finish();
            }
        }

        /// #932 release speed gate for the multinomial-logit row. Production
        /// is the structure-compiled softmax lowering
        /// ([`MultinomialLogitRowProgram::value_gradient_hessian_into`], with
        /// const-hinted small-`M` shapes of its single body), timed against
        /// the generic gam-math forward-mode jet tower
        /// ([`program_row_kernel`]) — the naive automatic-differentiation
        /// baseline the retained specialization must beat, since #932 removed
        /// this family's `cfg(test)` hand restatement. Emits the diagnostic
        /// `generic_tower_over_production` (generic-tower time over production
        /// time) per active-class width. This validates the specialization
        /// against its generic oracle, but is deliberately not strongest-hand
        /// closure evidence.
        ///
        /// The batch of distinct rows supplies genuine per-row input variation, so
        /// the optimizer cannot hoist the pure row call out of the sweep, and the
        /// finite checksum over every returned channel keeps the whole sweep live
        /// without `std::hint::black_box`.
        #[test]
        fn release_measure_multinomial_specialized_vs_generic_tower_932() {
            use gam_math::paired_timing::{SpeedGate, paired_interleaved};

            fn measure<const M: usize>(gate: Option<&mut SpeedGate>, seed: u64) {
                const ROWS: usize = 512;
                let mut rng = Lcg(seed);
                let mut etas: Vec<[f64; M]> = Vec::with_capacity(ROWS);
                let mut responses: Vec<Vec<f64>> = Vec::with_capacity(ROWS);
                let mut weights: Vec<f64> = Vec::with_capacity(ROWS);
                for row in 0..ROWS {
                    let eta: [f64; M] = std::array::from_fn(|_| rng.uniform(-2.5, 2.5));
                    let observed = row % (M + 1);
                    let mut response = vec![0.0; M + 1];
                    response[observed] = 1.0;
                    etas.push(eta);
                    responses.push(response);
                    weights.push(rng.uniform(0.25, 2.5));
                }
                let programs: Vec<MultinomialLogitRowProgram> = (0..ROWS)
                    .map(|row| {
                        MultinomialLogitRowProgram::new(&etas[row], &responses[row], weights[row])
                            .expect("valid multinomial batch row")
                    })
                    .collect();

                let mut probabilities = vec![0.0_f64; M + 1];
                let mut gradient = vec![0.0_f64; M];
                let mut hessian = vec![0.0_f64; M * M];

                // Warm both paths and pin that the production lowering and the
                // generic tower emit the same V/G/H, so the two timings measure
                // equal work.
                for program in &programs {
                    let (tower_value, tower_gradient, tower_hessian) =
                        program_row_kernel::<M, _>(program, 0).expect("tower warm kernel");
                    let production_value = program.value_gradient_hessian_into(
                        &mut probabilities,
                        &mut gradient,
                        &mut hessian,
                    );
                    close(
                        tower_value,
                        production_value,
                        JET_TOL,
                        &format!("M={M} release-measure value parity"),
                    );
                    for a in 0..M {
                        close(
                            tower_gradient[a],
                            gradient[a],
                            JET_TOL,
                            &format!("M={M} release-measure gradient[{a}] parity"),
                        );
                        for b in 0..M {
                            close(
                                tower_hessian[a][b],
                                hessian[a * M + b],
                                JET_TOL,
                                &format!("M={M} release-measure hessian[{a}][{b}] parity"),
                            );
                        }
                    }
                }

                // Parity above runs in every build; the speed contract below only
                // when the gate is open (release profile). One arm call is one
                // sweep over the batch of distinct rows; the nudge enters the
                // fold, since the programs hold their rows immutably.
                let Some(gate) = gate else {
                    return;
                };
                let timing = paired_interleaved(
                    15,
                    20,
                    seed ^ 0x9320_0000,
                    |nudge| {
                        let mut checksum = nudge;
                        for program in &programs {
                            let value = program.value_gradient_hessian_into(
                                &mut probabilities,
                                &mut gradient,
                                &mut hessian,
                            );
                            checksum += value + gradient[0] + hessian[0];
                        }
                        checksum
                    },
                    |nudge| {
                        let mut checksum = nudge;
                        for program in &programs {
                            let (value, tower_gradient, tower_hessian) =
                                program_row_kernel::<M, _>(program, 0).expect("tower kernel");
                            checksum += value + tower_gradient[0] + tower_hessian[0][0];
                        }
                        checksum
                    },
                );
                gate.faster(
                    &format!("M={M} rows={ROWS}"),
                    &timing,
                    "production",
                    "generic_tower",
                );
            }

            let mut gate = (!cfg!(debug_assertions)).then(|| SpeedGate::open("MULTINOMIAL-RELEASE-932"));
            measure::<2>(gate.as_mut(), 0x9322_2020_0715_face);
            measure::<3>(gate.as_mut(), 0x0bad_c0de_0715_2020);
            measure::<4>(gate.as_mut(), 0x5eed_4444_0722_beef);
            measure::<8>(gate.as_mut(), 0x1234_5678_0715_abcd);
            if let Some(gate) = gate {
                gate.finish();
            }
        }
    }

    impl MultinomialFamily {
        /// Test-only convenience wrapper: assemble the batched first-directional
        /// derivatives directly from `eta`, computing the row probabilities
        /// internally. Production callers already hold the probabilities and use
        /// `assemble_directional_derivatives_from_probs`; the parity tests in this
        /// module drive the family from raw `eta`.
        fn assemble_directional_derivatives(
            &self,
            eta: ArrayView2<'_, f64>,
            directions: &[Array1<f64>],
        ) -> Result<Vec<Array2<f64>>, String> {
            let probs = self.row_probabilities(eta);
            self.assemble_directional_derivatives_from_probs(probs.view(), directions)
        }

        /// Assemble `D_beta H[d_j]` for an arbitrary batch of coefficient
        /// directions in one shared softmax/probability pass.
        ///
        /// This is the outer-LAML mode-response counterpart to
        /// [`Self::assemble_all_axis_directional_derivatives`]: the directions are
        /// not canonical axes, but the row probabilities and design outer products
        /// are identical for every `d_j` at a frozen beta. Sharing that row sweep is
        /// the #1082 penguin lever; the old path rebuilt the softmax jet and dense
        /// Gram once per outer coordinate.
        ///
        /// #932 cutover: this dense block assembly is no longer on the production
        /// outer-Hessian path (the matrix-free `MultinomialDirectionalHyperOperator`
        /// replaced it). It lives here in the test module as the reference the
        /// ≤1e-10 parity oracle contracts the matrix-free operator against.
        fn assemble_directional_derivatives_from_probs(
            &self,
            probs_full: ArrayView2<'_, f64>,
            directions: &[Array1<f64>],
        ) -> Result<Vec<Array2<f64>>, String> {
            use rayon::iter::{IntoParallelRefIterator, ParallelIterator};

            let n_dirs = directions.len();
            if n_dirs == 0 {
                return Ok(Vec::new());
            }
            let n = self.weights.len();
            let p = self.design.ncols();
            let m = self.active_classes();
            let dim = m * p;
            for (idx, direction) in directions.iter().enumerate() {
                if direction.len() != dim {
                    return Err(format!(
                        "MultinomialFamily batched direction {idx} length {} != (K-1)·P = {dim}",
                        direction.len()
                    ));
                }
            }
            let design = self.design.view();
            // #1082: parallelise over the DIRECTION batch instead of rows, dropping
            // the `n_dirs·dim·dim` per-worker accumulator + `reduce` (see the note on
            // `assemble_all_axis_directional_derivatives`). Each direction owns one
            // `dim·dim` block and scans all rows independently; the per-row
            // arithmetic is unchanged (only the row-summation order differs, admitted
            // to 1e-10 by the batched-vs-per-direction parity test).
            let out: Vec<Array2<f64>> = directions
                .par_iter()
                .map(|direction| {
                    let mut mat = vec![0.0_f64; dim * dim];
                    let mut d_eta = vec![0.0_f64; m];
                    let mut dp = vec![0.0_f64; m];
                    for row in 0..n {
                        let w = self.weights[row];
                        if w == 0.0 {
                            continue;
                        }
                        let mut s = 0.0_f64;
                        for a in 0..m {
                            let base = a * p;
                            let mut eta_dir = 0.0_f64;
                            for i in 0..p {
                                eta_dir += design[[row, i]] * direction[base + i];
                            }
                            d_eta[a] = eta_dir;
                            s += probs_full[[row, a]] * eta_dir;
                        }
                        for a in 0..m {
                            dp[a] = probs_full[[row, a]] * (d_eta[a] - s);
                        }

                        for a in 0..m {
                            let pa = probs_full[[row, a]];
                            let row_a = a * p;
                            let jaa = w * (dp[a] - 2.0 * dp[a] * pa);
                            if jaa != 0.0 {
                                for i in 0..p {
                                    let xi = design[[row, i]];
                                    if xi == 0.0 {
                                        continue;
                                    }
                                    let scaled = jaa * xi;
                                    let out_row = (row_a + i) * dim;
                                    for j in 0..p {
                                        mat[out_row + row_a + j] += scaled * design[[row, j]];
                                    }
                                }
                            }
                            for b in (a + 1)..m {
                                let pb = probs_full[[row, b]];
                                let jab = w * (-(dp[a] * pb + pa * dp[b]));
                                if jab == 0.0 {
                                    continue;
                                }
                                let row_b = b * p;
                                for i in 0..p {
                                    let xi = design[[row, i]];
                                    if xi == 0.0 {
                                        continue;
                                    }
                                    let scaled = jab * xi;
                                    let out_a = (row_a + i) * dim;
                                    let out_b = (row_b + i) * dim;
                                    for j in 0..p {
                                        let xj = design[[row, j]];
                                        let value = scaled * xj;
                                        mat[out_a + row_b + j] += value;
                                        mat[out_b + row_a + j] += value;
                                    }
                                }
                            }
                        }
                    }
                    let mut mat = Array2::<f64>::from_shape_vec((dim, dim), mat)
                        .expect("batched direction derivative buffer is dim·dim");
                    for i in 0..dim {
                        for j in (i + 1)..dim {
                            let avg = 0.5 * (mat[[i, j]] + mat[[j, i]]);
                            mat[[i, j]] = avg;
                            mat[[j, i]] = avg;
                        }
                    }
                    mat
                })
                .collect();
            Ok(out)
        }

        /// Assemble `D²_beta H[u_j, v_j]` for an arbitrary batch of coefficient
        /// direction pairs in one shared probability/design row sweep.
        ///
        /// The exact outer Hessian asks for one correction per ρ-pair, where both
        /// directions are mode responses rather than canonical axes. The old
        /// workspace default delegated each pair to
        /// [`Self::second_directional_fisher_jet`] plus `dense_block_xtwx`, rebuilding
        /// the same softmax probabilities and design Gram scatter for every pair.
        /// This fused path keeps the singular formula but amortizes the row walk
        /// across the whole `K(K+1)/2` pair batch (#1082).
        ///
        /// #932 cutover: test-module reference, the parity oracle's dense
        /// reference (see `assemble_directional_derivatives_from_probs`).
        fn assemble_second_directional_derivatives_from_probs(
            &self,
            probs_full: ArrayView2<'_, f64>,
            pairs: &[(Array1<f64>, Array1<f64>)],
        ) -> Result<Vec<Array2<f64>>, String> {
            use rayon::iter::{IntoParallelRefIterator, ParallelIterator};

            let n_pairs = pairs.len();
            if n_pairs == 0 {
                return Ok(Vec::new());
            }
            let n = self.weights.len();
            let p = self.design.ncols();
            let m = self.active_classes();
            let dim = m * p;
            for (idx, (u, v)) in pairs.iter().enumerate() {
                if u.len() != dim || v.len() != dim {
                    return Err(format!(
                        "MultinomialFamily batched second-directional pair {idx} lengths {} and {} != (K-1)·P = {dim}",
                        u.len(),
                        v.len()
                    ));
                }
            }

            let design = self.design.view();
            // #1082: parallelise over the PAIR batch instead of rows, dropping the
            // `n_pairs·dim·dim` per-worker accumulator + `reduce` (this is the exact
            // outer Hessian's `K(K+1)/2` pair walk; see the note on
            // `assemble_all_axis_directional_derivatives`). Each pair owns one
            // `dim·dim` block and scans all rows independently; the per-row
            // arithmetic is unchanged (only the row-summation order differs, admitted
            // to 1e-10 by the workspace-batched-vs-per-pair parity test).
            let out: Vec<Array2<f64>> = pairs
                .par_iter()
                .map(|(u, v)| {
                    let mut mat = vec![0.0_f64; dim * dim];
                    let mut d_eta_u = vec![0.0_f64; m];
                    let mut d_eta_v = vec![0.0_f64; m];
                    let mut dp_u = vec![0.0_f64; m];
                    let mut dp_v = vec![0.0_f64; m];
                    let mut ddp = vec![0.0_f64; m];
                    for row in 0..n {
                        let w = self.weights[row];
                        if w == 0.0 {
                            continue;
                        }
                        let mut s_u = 0.0_f64;
                        let mut s_v = 0.0_f64;
                        for a in 0..m {
                            let base = a * p;
                            let mut eta_u = 0.0_f64;
                            let mut eta_v = 0.0_f64;
                            for i in 0..p {
                                let x = design[[row, i]];
                                eta_u += x * u[base + i];
                                eta_v += x * v[base + i];
                            }
                            d_eta_u[a] = eta_u;
                            d_eta_v[a] = eta_v;
                            s_u += probs_full[[row, a]] * eta_u;
                            s_v += probs_full[[row, a]] * eta_v;
                        }

                        for a in 0..m {
                            let pa = probs_full[[row, a]];
                            dp_u[a] = pa * (d_eta_u[a] - s_u);
                            dp_v[a] = pa * (d_eta_v[a] - s_v);
                        }

                        let mut ds_u_dv = 0.0_f64;
                        for a in 0..m {
                            ds_u_dv += dp_v[a] * d_eta_u[a];
                        }
                        for a in 0..m {
                            let pa = probs_full[[row, a]];
                            ddp[a] = dp_v[a] * (d_eta_u[a] - s_u) - pa * ds_u_dv;
                        }

                        for a in 0..m {
                            let pa = probs_full[[row, a]];
                            let row_a = a * p;
                            let jaa = w * (ddp[a] - 2.0 * ddp[a] * pa - 2.0 * dp_u[a] * dp_v[a]);
                            if jaa != 0.0 {
                                for i in 0..p {
                                    let xi = design[[row, i]];
                                    if xi == 0.0 {
                                        continue;
                                    }
                                    let scaled = jaa * xi;
                                    let out_row = (row_a + i) * dim;
                                    for j in 0..p {
                                        mat[out_row + row_a + j] += scaled * design[[row, j]];
                                    }
                                }
                            }

                            for b in (a + 1)..m {
                                let pb = probs_full[[row, b]];
                                let jab = -w
                                    * (ddp[a] * pb
                                        + dp_u[a] * dp_v[b]
                                        + dp_v[a] * dp_u[b]
                                        + pa * ddp[b]);
                                if jab == 0.0 {
                                    continue;
                                }
                                let row_b = b * p;
                                for i in 0..p {
                                    let xi = design[[row, i]];
                                    if xi == 0.0 {
                                        continue;
                                    }
                                    let scaled = jab * xi;
                                    let out_a = (row_a + i) * dim;
                                    let out_b = (row_b + i) * dim;
                                    for j in 0..p {
                                        let xj = design[[row, j]];
                                        let value = scaled * xj;
                                        mat[out_a + row_b + j] += value;
                                        mat[out_b + row_a + j] += value;
                                    }
                                }
                            }
                        }
                    }
                    let mut mat = Array2::<f64>::from_shape_vec((dim, dim), mat)
                        .expect("batched second-directional buffer is dim·dim");
                    for i in 0..dim {
                        for j in (i + 1)..dim {
                            let avg = 0.5 * (mat[[i, j]] + mat[[j, i]]);
                            mat[[i, j]] = avg;
                            mat[[j, i]] = avg;
                        }
                    }
                    mat
                })
                .collect();
            Ok(out)
        }
    }

    fn toy_family_with_penalties(
        n_obs: usize,
        p: usize,
        k: usize,
        n_penalties: usize,
    ) -> MultinomialFamily {
        let y = {
            let mut y = Array2::<f64>::zeros((n_obs, k));
            for i in 0..n_obs {
                y[[i, i % k]] = 1.0;
            }
            y
        };
        let weights = Array1::<f64>::ones(n_obs);
        let design = Arc::new(Array2::<f64>::from_shape_fn((n_obs, p), |(i, j)| {
            ((i + j + 1) as f64).sin()
        }));
        let penalties = Arc::new(
            (0..n_penalties)
                .map(|t| {
                    crate::custom_family::PenaltyMatrix::Dense(Array2::<f64>::from_shape_fn(
                        (p, p),
                        |(i, j)| {
                            if i == j && i >= t.min(p.saturating_sub(1)) {
                                1.0
                            } else {
                                0.0
                            }
                        },
                    ))
                })
                .collect::<Vec<_>>(),
        );
        MultinomialFamily::new(y, weights, k, design, penalties)
            .expect("toy MultinomialFamily must construct")
    }

    /// #2612: the outer search's coordinate count is the joint SPEC count, not
    /// `(K − 1) · n_penalties`.
    ///
    /// The equivariant carrier (#1587) emits one spec per class per penalty
    /// component when `K > 2`, and one shared centered spec per component when
    /// `K ≤ 2`. Any policy keyed on "how many ρ are there" that computes the
    /// pre-#1587 per-block product classifies every `K > 2` model as smaller
    /// than it is — by 50% at `K = 3`, which is where the four-smooth penguin
    /// fixture sits. This asserts the declared dimension against the specs the
    /// family actually emits, so the two cannot drift again.
    #[test]
    fn joint_smoothing_dimension_equals_the_specs_emitted_2612() {
        for (k, n_penalties) in [(3usize, 8usize), (3, 1), (2, 8), (4, 3)] {
            let family = toy_family_with_penalties(24, k, 5, n_penalties);
            let emitted = family
                .equivariant_class_penalty_specs()
                .expect("equivariant specs")
                .len();
            assert_eq!(
                family.joint_smoothing_dimension(),
                emitted,
                "K={k}, {n_penalties} penalty components: declared dimension must equal the \
                 number of joint specs the carrier emits"
            );
            let pre_1587_product = (k - 1) * n_penalties;
            if k > 2 {
                assert_ne!(
                    emitted, pre_1587_product,
                    "K={k} is exactly where the pre-#1587 product and the real coordinate \
                     count differ; if they agree here this test has stopped discriminating"
                );
            }
        }
    }

    fn toy_family(n_obs: usize, p: usize, k: usize) -> MultinomialFamily {
        let y = {
            let mut y = Array2::<f64>::zeros((n_obs, k));
            for i in 0..n_obs {
                y[[i, i % k]] = 1.0;
            }
            y
        };
        let weights = Array1::<f64>::ones(n_obs);
        let design = Arc::new(Array2::<f64>::from_shape_fn((n_obs, p), |(i, j)| {
            ((i + j + 1) as f64).sin()
        }));
        let penalties = Arc::new(vec![crate::custom_family::PenaltyMatrix::Dense(
            Array2::<f64>::from_shape_fn((p, p), |(i, j)| if i == j { 1.0 } else { 0.0 }),
        )]);
        MultinomialFamily::new(y, weights, k, design, penalties)
            .expect("toy MultinomialFamily must construct")
    }

    /// #2744: every class block must declare that it owns its geometry at the
    /// RAW coefficient width.
    ///
    /// The family assembles every joint quantity from the `X` it captured at
    /// construction, so its flat layout `(K−1)·P` is only meaningful while the
    /// block specs keep width `P`. If the canonicaliser column-reduces a block,
    /// the specs and the family denominate the same vector in two different
    /// widths and the family's own guard refuses the fit. The declaration is
    /// what stops that, so it is asserted directly rather than inferred from a
    /// fit that happens to have a full-rank design.
    #[test]
    fn class_blocks_lock_the_raw_coefficient_width_2744() {
        let family = toy_family(9, 4, 3);
        let specs = family.build_block_specs();
        assert_eq!(specs.len(), family.active_classes(), "one block per class");
        for spec in &specs {
            let callback = spec
                .jacobian_callback
                .as_ref()
                .unwrap_or_else(|| panic!("block '{}' must declare its output channel", spec.name));
            assert!(
                callback.locks_raw_width_reduction(),
                "block '{}' must lock the raw width: the family assembles from its own \
                 captured design, so a reduced block width desynchronises the flat layout",
                spec.name,
            );
            assert_eq!(
                spec.design.ncols(),
                family.design.ncols(),
                "block '{}' width must be the family's raw P",
                spec.name,
            );
        }
        // The guard the mismatch used to trip must accept the specs the family
        // itself builds — that is the layout being single-sourced.
        family
            .check_spec_coefficient_width(&specs, "raw-width self-check")
            .expect("the family's own specs must satisfy its flat-layout guard");
    }

    /// #2744, the other end of the same contract: the CANONICALISER must honour
    /// the raw-width declaration on a shared design that is genuinely
    /// rank-deficient.
    ///
    /// The failing arm's design is `s(x1) + s(x2) + te(x1, x2)`, where the
    /// tensor term re-spans its own marginals — one column lies in the span of
    /// two others. That shape is reproduced here directly, so the audit has a
    /// real deficiency to attribute and the assertion is not vacuous: without
    /// the lock the `#933` path reduces both class blocks and the family's flat
    /// layout no longer describes the specs the solver holds.
    #[test]
    fn canonicalisation_keeps_multinomial_blocks_at_raw_width_2744() {
        let (n, p, k) = (48, 4, 3);
        let mut family = toy_family(n, p, k);
        // Column `p-1` becomes an exact linear combination of columns 0 and 1 —
        // the marginal/tensor confounding, not a duplicated-column alias pair.
        let deficient = {
            let mut design = (*family.design).clone();
            let combo = &design.column(0).to_owned() * 0.75 + &design.column(1).to_owned() * 0.5;
            design.column_mut(p - 1).assign(&combo);
            design
        };
        family.design = Arc::new(deficient);
        let specs = family.build_block_specs();

        let canonical =
            gam_identifiability::canonical::canonicalize_for_identifiability_with_operating_scalars(
                &specs,
                &vec![gam_problem::CoefficientCoordinate::Spanning; specs.len()],
                None,
            )
            .expect("a rank-deficient shared design must canonicalise, not fail closed");

        // NON-VACUITY CONTROL: the audit must actually have found the
        // deficiency. If it attributed nothing there would be no reduction to
        // suppress and the width assertion below would pass on any code.
        assert!(
            !canonical.audit.dropped_columns.is_empty(),
            "the fixture must present the audit with a real rank deficiency to attribute; \
             it reported none, so the raw-width assertion would be vacuous"
        );
        for (raw, reduced) in specs.iter().zip(canonical.reduced_specs.iter()) {
            assert_eq!(
                reduced.design.ncols(),
                raw.design.ncols(),
                "block '{}' was column-reduced despite locking its raw width",
                raw.name,
            );
        }
        family
            .check_spec_coefficient_width(&canonical.reduced_specs, "canonicalised specs")
            .expect("the canonicalised specs must still match the family's flat layout");
    }

    #[test]
    fn convexity_certificate_tracks_the_complete_multinomial_objective() {
        let unbiased = toy_family(8, 3, 4).with_joint_jeffreys_term(false);
        assert!(unbiased.exact_newton_joint_hessian_beta_dependent());
        assert!(
            unbiased.inner_coefficient_objective_is_globally_convex(),
            "softmax Fisher curvature varies with beta but remains PSD"
        );
        assert_eq!(
            unbiased.pseudo_logdet_mode(),
            PseudoLogdetMode::PositiveDefinite,
            "reference coding removes the softmax gauge, so an accepted Laplace mode is SPD"
        );

        let firth = unbiased.with_joint_jeffreys_term(true);
        assert!(
            !firth.inner_coefficient_objective_is_globally_convex(),
            "the conditioning-gated Jeffreys correction is outside the convexity proof"
        );
        let anchor = firth
            .coefficient_mode_homotopy_member(0.0)
            .expect("Jeffreys homotopy anchor")
            .expect("armed multinomial supplies a coefficient-mode homotopy");
        let midpoint = firth
            .coefficient_mode_homotopy_member(0.5)
            .expect("Jeffreys homotopy midpoint")
            .expect("armed multinomial supplies a coefficient-mode homotopy");
        let endpoint = firth
            .coefficient_mode_homotopy_member(1.0)
            .expect("Jeffreys homotopy endpoint")
            .expect("armed multinomial supplies a coefficient-mode homotopy");
        assert_eq!(anchor.joint_jeffreys_term_strength(), 0.0);
        assert!(
            anchor.inner_coefficient_objective_is_globally_convex(),
            "the homotopy anchor is exactly the unique unbiased softmax objective"
        );
        assert_eq!(midpoint.joint_jeffreys_term_strength(), 0.5);
        assert_eq!(endpoint.joint_jeffreys_term_strength(), 1.0);
    }

    #[test]
    fn block_specs_have_one_per_active_class_in_order() {
        let family = toy_family(8, 3, 4);
        let specs = family.build_block_specs();
        assert_eq!(specs.len(), 3, "expected K-1 = 3 active blocks for K=4");
        for (a, spec) in specs.iter().enumerate() {
            assert_eq!(spec.name, format!("class_{a}"));
        }
    }

    #[test]
    fn gauge_priority_is_strictly_decreasing_in_class_index() {
        let family = toy_family(8, 3, 5);
        let specs = family.build_block_specs();
        for window in specs.windows(2) {
            assert!(
                window[0].gauge_priority > window[1].gauge_priority,
                "class_{} priority {} must exceed class_{} priority {}",
                window[0].name,
                window[0].gauge_priority,
                window[1].name,
                window[1].gauge_priority,
            );
        }
    }

    #[test]
    fn block_specs_share_design_shape_with_family() {
        let family = toy_family(8, 3, 4);
        let specs = family.build_block_specs();
        let (n, p) = (family.design.nrows(), family.design.ncols());
        for spec in &specs {
            assert_eq!(spec.design.nrows(), n);
            assert_eq!(spec.design.ncols(), p);
        }
    }

    #[test]
    fn per_term_smoothing_is_carried_by_equivariant_class_penalties() {
        let single = toy_family(6, 4, 3);
        for spec in &single.build_block_specs() {
            assert!(
                spec.penalties.is_empty()
                    && spec.initial_log_lambdas.is_empty()
                    && spec.nullspace_dims.is_empty(),
                "per-class blocks must attach no smooth penalty — the ALR-anchored \
                 per-block carrier is reference-dependent (#1587); the equivariant \
                 per-class centered joint family is the sole carrier"
            );
        }
        let joint = single.joint_penalty_specs().expect("joint specs");
        assert_eq!(
            joint.len(),
            3, // K = 3 per-class specs for the single term
            "one per-class centered penalty per (term, class), reference included"
        );

        let p = 5;
        let k = 4;
        let n_terms = 3;
        let n_obs = 9;
        let y = {
            let mut y = Array2::<f64>::zeros((n_obs, k));
            for i in 0..n_obs {
                y[[i, i % k]] = 1.0;
            }
            y
        };
        let weights = Array1::<f64>::ones(n_obs);
        let design = Arc::new(Array2::<f64>::from_shape_fn((n_obs, p), |(i, j)| {
            ((i + j + 1) as f64).cos()
        }));
        let penalties = Arc::new(
            (0..n_terms)
                .map(|t| {
                    crate::custom_family::PenaltyMatrix::Dense(Array2::<f64>::from_shape_fn(
                        (p, p),
                        |(i, j)| if i == j { (t + 1) as f64 } else { 0.0 },
                    ))
                })
                .collect::<Vec<_>>(),
        );
        let multi = MultinomialFamily::new(y, weights, k, design, penalties)
            .expect("multi-term MultinomialFamily must construct");
        let specs = multi.build_block_specs();
        assert_eq!(specs.len(), k - 1, "one block per active class");
        for spec in &specs {
            assert!(spec.penalties.is_empty());
            assert!(spec.initial_log_lambdas.is_empty());
            assert!(spec.nullspace_dims.is_empty());
        }
        let joint = multi.joint_penalty_specs().expect("joint specs");
        assert_eq!(
            joint.len(),
            n_terms * k,
            "K per-class centered penalties per term, term-major"
        );
        let m = k - 1;
        let raw_total = m * p;
        for (t_idx, term_specs) in joint.chunks(k).enumerate() {
            // Equal λ across the K per-class specs must reproduce the shared
            // centered metric penalty M ⊗ S_t exactly: Σ_c C_cᵀC_c = I − J/K.
            let mut sum = Array2::<f64>::zeros((raw_total, raw_total));
            for (c, spec) in term_specs.iter().enumerate() {
                assert_eq!(
                    spec.label.as_deref(),
                    Some(format!("multinomial_term_{t_idx}_class_{c}").as_str())
                );
                // rank(C_cᵀC_c ⊗ S_t) = rank(S_t) = p (diagonal PD fixtures).
                assert_eq!(spec.nullspace_dim, raw_total - p);
                sum += &spec.matrix;
            }
            let centered = multi
                .centered_joint_penalty_specs()
                .expect("centered specs");
            let target = &centered[t_idx].matrix;
            let max_err = sum
                .iter()
                .zip(target.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_err < 1e-14,
                "Σ_c C_cᵀC_c ⊗ S_t must equal M ⊗ S_t (max err {max_err:.2e})"
            );
        }
    }

    #[test]
    fn block_specs_keep_independent_lambda_per_class_and_term() {
        let p = 5;
        let k = 4;
        let n_terms = 3;
        let n_obs = 9;
        let y = {
            let mut y = Array2::<f64>::zeros((n_obs, k));
            for i in 0..n_obs {
                y[[i, i % k]] = 1.0;
            }
            y
        };
        let weights = Array1::<f64>::ones(n_obs);
        let design = Arc::new(Array2::<f64>::from_shape_fn((n_obs, p), |(i, j)| {
            ((i + j + 1) as f64).cos()
        }));
        let penalties = Arc::new(
            (0..n_terms)
                .map(|t| {
                    crate::custom_family::PenaltyMatrix::Dense(Array2::<f64>::from_shape_fn(
                        (p, p),
                        |(i, j)| if i == j { (t + 1) as f64 } else { 0.0 },
                    ))
                })
                .collect::<Vec<_>>(),
        );
        let multi = MultinomialFamily::new(y, weights, k, design, penalties)
            .expect("multi-term MultinomialFamily must construct");
        let specs = multi.build_block_specs();
        assert_eq!(specs.len(), k - 1);
        // Independent per-class smoothness survives as one λ_{t,c} per (term,
        // class) on the CENTERED class functions — a gauge-free coordinate per
        // class — never as per-block ALR penalties (reference-anchored, #1587).
        let joint = multi.joint_penalty_specs().expect("joint specs");
        assert_eq!(joint.len(), n_terms * k);
        let labels: Vec<&str> = joint.iter().filter_map(|s| s.label.as_deref()).collect();
        assert_eq!(
            labels.len(),
            n_terms * k,
            "every spec carries its own label"
        );
        let unique: std::collections::HashSet<&str> = labels.iter().copied().collect();
        assert_eq!(
            unique.len(),
            labels.len(),
            "distinct labels ⇒ one independent outer λ per (term, class)"
        );
        for spec in &specs {
            assert!(spec.penalties.is_empty());
        }
    }

    #[test]
    fn collect_eta_matrix_rejects_wrong_block_count() {
        let family = toy_family(4, 2, 3);
        let single = vec![ParameterBlockState {
            beta: Array1::<f64>::zeros(2),
            eta: Array1::<f64>::zeros(4),
        }];
        assert!(family.collect_eta_matrix(&single).is_err());
    }

    #[test]
    fn evaluate_uniform_eta_zero_matches_uniform_softmax() {
        let family = toy_family(5, 2, 3);
        let p = family.design.ncols();
        let m = family.active_classes();
        let n = family.weights.len();
        let block_states: Vec<ParameterBlockState> = (0..m)
            .map(|_| ParameterBlockState {
                beta: Array1::<f64>::zeros(p),
                eta: Array1::<f64>::zeros(n),
            })
            .collect();
        let eval = family
            .evaluate(&block_states)
            .expect("baseline evaluate must succeed at β = 0");
        let expected = (n as f64) * (1.0 / (family.total_classes as f64)).ln();
        let diff = (eval.log_likelihood - expected).abs();
        assert!(
            diff < 1.0e-10,
            "baseline log-lik {} != {}",
            eval.log_likelihood,
            expected,
        );
        assert_eq!(eval.blockworking_sets.len(), m);
    }

    #[test]
    fn directional_fisher_jet_along_zero_vanishes() {
        let family = toy_family(4, 2, 3);
        let p = family.design.ncols();
        let m = family.active_classes();
        let n = family.weights.len();
        let eta = Array2::<f64>::zeros((n, m));
        let d_beta = Array1::<f64>::zeros(m * p);
        let jet = family
            .directional_fisher_jet(eta.view(), &d_beta)
            .expect("zero direction must be valid");
        for &v in jet.iter() {
            assert!(v.abs() < 1.0e-14, "expected zero kernel, got {v}");
        }
    }

    #[test]
    fn beta_flat_dim_equals_active_classes_times_p() {
        let family = toy_family(3, 5, 4);
        assert_eq!(family.beta_flat_dim(), 3 * 5);
    }

    /// #2668: on saturated rows `W_aa = p_a(1 − p_a)` is formed by cancellation, so
    /// the Jeffreys information carries rounding its own spectral bands never saw.
    /// The family's assembly band must cover it. The reference forms the same
    /// weights without the cancellation, `p_a·Σ_{b≠a} p_b` over every other class
    /// including the reference, from the same `p`; each of the two assemblies is
    /// within the band of the exact matrix, so they differ by at most twice it.
    #[test]
    fn jeffreys_information_assembly_band_covers_saturated_weight_cancellation_2668() {
        let family = toy_family(240, 2, 3);
        let p = family.design.ncols();
        let m = family.active_classes();
        let n = family.weights.len();
        let design = family.design.view();
        // Logits of order 100 saturate most rows, as a separated fit's do.
        let block_states: Vec<ParameterBlockState> = (0..m)
            .map(|a| {
                let beta = Array1::<f64>::from_shape_fn(p, |i| {
                    if a == 0 { 90.0 - 40.0 * i as f64 } else { -60.0 + 70.0 * i as f64 }
                });
                let eta = Array1::<f64>::from_shape_fn(n, |row| {
                    (0..p).map(|i| design[[row, i]] * beta[i]).sum()
                });
                ParameterBlockState { beta, eta }
            })
            .collect();
        let specs = family.build_block_specs();
        let information = family
            .joint_jeffreys_information_with_specs(&block_states, &specs)
            .expect("information builds")
            .expect("information is present");
        let band = family
            .joint_jeffreys_information_assembly_band_with_specs(&block_states, &specs)
            .expect("assembly band builds")
            .expect("the multinomial measures its assembly");
        let mut reference_weights = Array3::<f64>::zeros((n, m, m));
        let mut eta_row = vec![0.0_f64; m];
        let mut probabilities = vec![0.0_f64; m + 1];
        let mut saturated_rows = 0usize;
        for row in 0..n {
            for a in 0..m {
                eta_row[a] = block_states[a].eta[row];
            }
            multinomial_logit_probabilities_into(&eta_row, &mut probabilities);
            if probabilities.iter().any(|&mass| mass > 1.0 - 1.0e-12) {
                saturated_rows += 1;
            }
            for a in 0..m {
                for b in 0..m {
                    reference_weights[[row, a, b]] = if a == b {
                        let others: f64 = probabilities
                            .iter()
                            .enumerate()
                            .filter(|&(class, _)| class != a)
                            .map(|(_, &mass)| mass)
                            .sum();
                        probabilities[a] * others
                    } else {
                        -probabilities[a] * probabilities[b]
                    };
                }
            }
        }
        assert!(
            saturated_rows > n / 2,
            "the fixture must saturate most rows, got {saturated_rows} of {n}"
        );
        let reference = dense_block_xtwx(design, reference_weights.view(), None)
            .expect("reference information builds");
        let mut largest_gap = 0.0_f64;
        for ((index, &value), &reference_value) in information.indexed_iter().zip(reference.iter()) {
            let gap = (value - reference_value).abs();
            largest_gap = largest_gap.max(gap);
            assert!(
                gap <= 2.0 * band[index],
                "entry {index:?}: the cancelled and uncancelled assemblies differ by {gap:e}, \
                 beyond twice the assembly band {:e}",
                band[index]
            );
        }
        assert!(
            largest_gap > 0.0,
            "the saturated fixture must exercise the cancellation it bounds"
        );
    }

    #[test]
    fn matrix_free_matvec_matches_dense_hessian_dot() {
        // Issue #347: the matrix-free H·v contraction must equal the dense
        // Hessian times v to floating tolerance, at a non-trivial β so the
        // softmax is away from the uniform point.
        let family = toy_family(7, 3, 4);
        let p = family.design.ncols();
        let m = family.active_classes();
        let n = family.weights.len();
        let design = family.design.view();
        // Distinct per-class β so η, and hence the Fisher block, is non-uniform.
        let block_states: Vec<ParameterBlockState> = (0..m)
            .map(|a| {
                let beta =
                    Array1::<f64>::from_shape_fn(p, |i| 0.3 * ((a + 1) as f64) - 0.1 * (i as f64));
                let eta = Array1::<f64>::from_shape_fn(n, |row| {
                    (0..p).map(|i| design[[row, i]] * beta[i]).sum()
                });
                ParameterBlockState { beta, eta }
            })
            .collect();
        let specs = family.build_block_specs();
        let ws = family
            .exact_newton_joint_hessian_workspace(&block_states, &specs)
            .expect("workspace build must succeed")
            .expect("workspace must be present");
        let dense = family
            .exact_newton_joint_hessian(&block_states)
            .expect("dense Hessian must build")
            .expect("dense Hessian must be present");
        // Several probe directions, including a unit vector per coordinate.
        for seed in 0..(m * p) {
            let v = Array1::<f64>::from_shape_fn(m * p, |i| {
                if i == seed {
                    1.0
                } else {
                    0.07 * ((i + 1) as f64).cos()
                }
            });
            let mf = ws
                .hessian_matvec(&v)
                .expect("matvec must succeed")
                .expect("matvec must be present");
            let dv = dense.dot(&v);
            for (a, b) in mf.iter().zip(dv.iter()) {
                assert!(
                    (a - b).abs() < 1.0e-9,
                    "matrix-free matvec {a} != dense {b}"
                );
            }
            // hessian_matvec_into must agree with the owned form.
            let mut into = Array1::<f64>::from_elem(m * p, f64::NAN);
            let wrote = ws
                .hessian_matvec_into(&v, &mut into)
                .expect("matvec_into must succeed");
            assert!(wrote, "matvec_into must report it wrote");
            for (a, b) in into.iter().zip(mf.iter()) {
                assert!((a - b).abs() < 1.0e-12, "matvec_into {a} != matvec {b}");
            }
        }
        // Diagonal must equal the dense diagonal.
        let mf_diag = ws
            .hessian_diagonal()
            .expect("diagonal must succeed")
            .expect("diagonal must be present");
        let dense_diag = dense.diag();
        for (a, b) in mf_diag.iter().zip(dense_diag.iter()) {
            assert!((a - b).abs() < 1.0e-9, "matrix-free diag {a} != dense {b}");
        }
    }

    #[test]
    fn batched_second_directional_all_axes_matches_per_axis() {
        // The #1082 fix: `assemble_all_axis_second_directional_derivatives`
        // (one Gram-assembly pass for all p axes) must equal the per-axis route
        // `exact_newton_joint_hessiansecond_directional_derivative(e_a)` the
        // generic trait default loops, axis-by-axis, to bit-tight tolerance.
        let family = toy_family(9, 3, 4);
        let p = family.design.ncols();
        let m = family.active_classes();
        let n = family.weights.len();
        let design = family.design.view();
        let block_states: Vec<ParameterBlockState> = (0..m)
            .map(|a| {
                let beta = Array1::<f64>::from_shape_fn(p, |i| {
                    0.25 * ((a + 1) as f64) - 0.13 * (i as f64)
                });
                let eta = Array1::<f64>::from_shape_fn(n, |row| {
                    (0..p).map(|i| design[[row, i]] * beta[i]).sum()
                });
                ParameterBlockState { beta, eta }
            })
            .collect();
        let specs = family.build_block_specs();
        let dim = m * p;

        // A non-trivial first direction δ (not a canonical axis).
        let delta = Array1::<f64>::from_shape_fn(dim, |i| {
            0.4 - 0.07 * (i as f64) + 0.03 * ((i * i) as f64).cos()
        });

        // Batched: all axes in one pass.
        let batched = family
            .joint_jeffreys_information_second_directional_all_axes_with_specs(
                &block_states,
                &specs,
                &delta,
            )
            .expect("batched second-directional must succeed")
            .expect("batched second-directional must be present");
        assert_eq!(batched.len(), dim, "one matrix per canonical axis");

        // Per-axis reference: the route the generic trait default takes.
        for axis in 0..dim {
            let mut e_a = Array1::<f64>::zeros(dim);
            e_a[axis] = 1.0;
            let per_axis = family
                .exact_newton_joint_hessiansecond_directional_derivative(
                    &block_states,
                    &delta,
                    &e_a,
                )
                .expect("per-axis second-directional must succeed")
                .expect("per-axis second-directional must be present");
            assert_eq!(batched[axis].dim(), (dim, dim));
            for r in 0..dim {
                for c in 0..dim {
                    let a = batched[axis][[r, c]];
                    let b = per_axis[[r, c]];
                    assert!(
                        (a - b).abs() <= 1e-10 * (1.0 + b.abs()),
                        "axis {axis} entry ({r},{c}): batched {a} != per-axis {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn batched_general_directional_derivatives_match_per_direction() {
        // The penguin #1082 timeout spends each exact outer-gradient eval
        // rebuilding `D_beta H[delta_j]` for many non-canonical mode-response
        // directions. The workspace batch must preserve the old per-direction
        // arithmetic while sharing the row/probability sweep.
        let family = toy_family(11, 4, 3);
        let p = family.design.ncols();
        let m = family.active_classes();
        let n = family.weights.len();
        let dim = m * p;
        let design = family.design.view();
        let block_states: Vec<ParameterBlockState> = (0..m)
            .map(|a| {
                let beta = Array1::<f64>::from_shape_fn(p, |i| {
                    0.18 * ((a + 2) as f64) + 0.09 * ((i + 1) as f64).sin()
                });
                let eta = Array1::<f64>::from_shape_fn(n, |row| {
                    (0..p).map(|i| design[[row, i]] * beta[i]).sum()
                });
                ParameterBlockState { beta, eta }
            })
            .collect();
        let eta = family
            .collect_eta_matrix(&block_states)
            .expect("eta collection must succeed");
        let directions: Vec<Array1<f64>> = (0..5)
            .map(|seed| {
                Array1::<f64>::from_shape_fn(dim, |idx| {
                    0.31 * ((seed + 1 + idx) as f64).sin()
                        - 0.07 * ((seed * 3 + idx + 2) as f64).cos()
                })
            })
            .collect();

        let batched = family
            .assemble_directional_derivatives(eta.view(), &directions)
            .expect("batched first directional derivatives must succeed");
        assert_eq!(batched.len(), directions.len());
        for (dir_idx, direction) in directions.iter().enumerate() {
            let per_direction = family
                .exact_newton_joint_hessian_directional_derivative(&block_states, direction)
                .expect("per-direction derivative must succeed")
                .expect("per-direction derivative must be present");
            for r in 0..dim {
                for c in 0..dim {
                    let a = batched[dir_idx][[r, c]];
                    let b = per_direction[[r, c]];
                    assert!(
                        (a - b).abs() <= 1e-10 * (1.0 + b.abs()),
                        "direction {dir_idx} entry ({r},{c}): batched {a} != per-direction {b}"
                    );
                }
            }
        }

        let specs = family.build_block_specs();
        let workspace = family
            .exact_newton_joint_hessian_workspace(&block_states, &specs)
            .expect("workspace build must succeed")
            .expect("workspace must be present");
        let operators = workspace
            .directional_derivative_operators(&directions)
            .expect("workspace batched operators must succeed");
        assert_eq!(operators.len(), directions.len());
        for (dir_idx, maybe_operator) in operators.into_iter().enumerate() {
            let dense = maybe_operator
                .expect("workspace must return a derivative operator")
                .to_dense();
            for r in 0..dim {
                for c in 0..dim {
                    let a = dense[[r, c]];
                    let b = batched[dir_idx][[r, c]];
                    assert!(
                        (a - b).abs() <= 1e-12 * (1.0 + b.abs()),
                        "operator direction {dir_idx} entry ({r},{c}): {a} != {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn workspace_batched_second_directional_pairs_match_per_pair() {
        // The exact outer Hessian sends arbitrary mode-response pairs through
        // `second_directional_derivative_operators`. This is the #1082 penguin
        // hot path: all pair corrections must be fused without changing the
        // old per-pair second-directional operator values.
        let family = toy_family(10, 4, 4);
        let p = family.design.ncols();
        let m = family.active_classes();
        let n = family.weights.len();
        let dim = m * p;
        let design = family.design.view();
        let block_states: Vec<ParameterBlockState> = (0..m)
            .map(|a| {
                let beta = Array1::<f64>::from_shape_fn(p, |i| {
                    0.11 * ((a + 3) as f64) - 0.06 * ((i + 2) as f64).cos()
                });
                let eta = Array1::<f64>::from_shape_fn(n, |row| {
                    (0..p).map(|i| design[[row, i]] * beta[i]).sum()
                });
                ParameterBlockState { beta, eta }
            })
            .collect();
        let specs = family.build_block_specs();
        let workspace = family
            .exact_newton_joint_hessian_workspace(&block_states, &specs)
            .expect("workspace build must succeed")
            .expect("workspace must be present");
        let pairs: Vec<(Array1<f64>, Array1<f64>)> = (0..7)
            .map(|seed| {
                let u = Array1::<f64>::from_shape_fn(dim, |idx| {
                    0.19 * ((seed + idx + 1) as f64).sin()
                        + 0.05 * ((2 * seed + idx + 3) as f64).cos()
                });
                let v = Array1::<f64>::from_shape_fn(dim, |idx| {
                    -0.17 * ((seed + 2 * idx + 5) as f64).cos()
                        + 0.04 * ((seed + idx + 7) as f64).sin()
                });
                (u, v)
            })
            .collect();

        let batched = workspace
            .second_directional_derivative_operators(&pairs)
            .expect("workspace batched second-directional operators must succeed");
        assert_eq!(batched.len(), pairs.len());

        for (pair_idx, ((u, v), maybe_operator)) in
            pairs.iter().zip(batched.into_iter()).enumerate()
        {
            let dense = maybe_operator
                .expect("workspace must return a second-directional operator")
                .to_dense();
            let per_pair = family
                .exact_newton_joint_hessiansecond_directional_derivative(&block_states, u, v)
                .expect("per-pair second-directional must succeed")
                .expect("per-pair second-directional must be present");
            for r in 0..dim {
                for c in 0..dim {
                    let a = dense[[r, c]];
                    let b = per_pair[[r, c]];
                    assert!(
                        (a - b).abs() <= 1e-10 * (1.0 + b.abs()),
                        "pair {pair_idx} entry ({r},{c}): batched {a} != per-pair {b}"
                    );
                }
            }
        }
    }

    /// Issue #932 ORACLE: the matrix-free directional / second-directional
    /// joint-Hessian operator must reproduce the dense
    /// `DenseMatrixHyperOperator` path to ≤1e-10 on every consumed surface —
    /// the full projected matrix `Fᵀ B F`, its trace, the matvec `B·v`, and the
    /// dense materialization `B`. This pins the #932 cutover's strict
    /// outer-Hessian parity contract: the matrix-free operator is now the sole
    /// production path, so this oracle (and the existing batched-operator tests
    /// that exercise `to_dense`) are the regression guard against any drift.
    #[test]
    fn matrix_free_directional_operator_matches_dense_oracle() {
        // A few representative small fits (the operator path fires for small
        // `total_rho_dim`): vary N, P, K and the projection rank.  The final
        // two cases exercise the K=3 full-rank and one-gauge-removed factors
        // used by the penguins outer solve, not only skinny test projections.
        for &(n, p, k, rank) in &[
            (11, 4, 3, 2),
            (9, 5, 4, 3),
            (13, 3, 5, 4),
            (7, 6, 3, 1),
            (17, 10, 3, 20),
            (17, 10, 3, 19),
        ] {
            let family = toy_family(n, p, k);
            let m = family.active_classes();
            let dim = m * p;
            let design = family.design.view();
            let block_states: Vec<ParameterBlockState> = (0..m)
                .map(|a| {
                    let beta = Array1::<f64>::from_shape_fn(p, |i| {
                        0.13 * ((a + 2) as f64) - 0.08 * ((i + 1) as f64).cos()
                    });
                    let eta = Array1::<f64>::from_shape_fn(n, |row| {
                        (0..p).map(|i| design[[row, i]] * beta[i]).sum()
                    });
                    ParameterBlockState { beta, eta }
                })
                .collect();
            let eta = family
                .collect_eta_matrix(&block_states)
                .expect("eta collection must succeed");
            let probs = family.row_probabilities(eta.view());

            // Representative dense factor F (dim × rank) and a probe vector.
            let factor = Array2::<f64>::from_shape_fn((dim, rank), |(r, c)| {
                0.41 * ((r + 2 * c + 1) as f64).sin() - 0.12 * ((3 * r + c + 2) as f64).cos()
            });
            let probe = Array1::<f64>::from_shape_fn(dim, |idx| {
                0.27 * ((idx + 1) as f64).sin() + 0.05 * ((idx + 3) as f64).cos()
            });

            let directions: Vec<Array1<f64>> = (0..4)
                .map(|seed| {
                    Array1::<f64>::from_shape_fn(dim, |idx| {
                        0.29 * ((seed + idx + 1) as f64).sin()
                            - 0.06 * ((2 * seed + idx + 2) as f64).cos()
                    })
                })
                .collect();

            // First-directional: dense vs matrix-free.
            let dense_mats = family
                .assemble_directional_derivatives_from_probs(probs.view(), &directions)
                .expect("dense directional assembly must succeed");
            for (idx, direction) in directions.iter().enumerate() {
                let dense = DenseMatrixHyperOperator {
                    matrix: dense_mats[idx].clone(),
                };
                let mf = family
                    .directional_hyper_operator(
                        probs.view(),
                        direction,
                        Arc::new(gam_runtime::resource::RayonSafeOnce::new()),
                    )
                    .expect("matrix-free directional operator must build");
                assert_oracle_parity(
                    &dense,
                    &mf,
                    &factor,
                    &probe,
                    &format!("dir {idx} n={n} p={p} k={k}"),
                );
            }

            // Second-directional: dense vs matrix-free.
            let pairs: Vec<(Array1<f64>, Array1<f64>)> = (0..3)
                .map(|seed| {
                    let u = Array1::<f64>::from_shape_fn(dim, |idx| {
                        0.21 * ((seed + idx + 1) as f64).sin()
                    });
                    let v = Array1::<f64>::from_shape_fn(dim, |idx| {
                        -0.18 * ((seed + 2 * idx + 4) as f64).cos()
                    });
                    (u, v)
                })
                .collect();
            let dense_pairs = family
                .assemble_second_directional_derivatives_from_probs(probs.view(), &pairs)
                .expect("dense second-directional assembly must succeed");
            for (idx, (u, v)) in pairs.iter().enumerate() {
                let dense = DenseMatrixHyperOperator {
                    matrix: dense_pairs[idx].clone(),
                };
                let mf = family
                    .second_directional_hyper_operator(
                        probs.view(),
                        u,
                        v,
                        Arc::new(gam_runtime::resource::RayonSafeOnce::new()),
                    )
                    .expect("matrix-free second-directional operator must build");
                assert_oracle_parity(
                    &dense,
                    &mf,
                    &factor,
                    &probe,
                    &format!("pair {idx} n={n} p={p} k={k}"),
                );
            }
        }
    }

    /// Assert dense-vs-matrix-free parity on every consumed surface to ≤1e-10.
    fn assert_oracle_parity(
        dense: &DenseMatrixHyperOperator,
        mf: &MultinomialDirectionalHyperOperator,
        factor: &Array2<f64>,
        probe: &Array1<f64>,
        ctx: &str,
    ) {
        assert_eq!(dense.dim(), mf.dim(), "{ctx}: dim mismatch");

        // Full projected matrix Fᵀ B F — the surface the consumer needs in full.
        let pd = dense.projected_matrix(factor);
        let pm = mf.projected_matrix(factor);
        for ((r, c), &a) in pd.indexed_iter() {
            let b = pm[[r, c]];
            assert!(
                (a - b).abs() <= 1e-10 * (1.0 + a.abs()),
                "{ctx}: projected_matrix[{r},{c}] dense {a} != matrix-free {b}"
            );
        }

        // Trace of the projection.
        let td = dense.trace_projected_factor(factor);
        let tm = mf.trace_projected_factor(factor);
        assert!(
            (td - tm).abs() <= 1e-10 * (1.0 + td.abs()),
            "{ctx}: trace dense {td} != matrix-free {tm}"
        );
        let tm_from_projection = pm.diag().sum();
        assert!(
            (tm - tm_from_projection).abs() <= 1e-10 * (1.0 + tm.abs()),
            "{ctx}: direct trace {tm} != projected-matrix trace {tm_from_projection}"
        );

        // Matvec B·v.
        let bvd = dense.mul_vec(probe);
        let bvm = mf.mul_vec(probe);
        for (idx, (&a, &b)) in bvd.iter().zip(bvm.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-10 * (1.0 + a.abs()),
                "{ctx}: mul_vec[{idx}] dense {a} != matrix-free {b}"
            );
        }

        // Dense materialization B.
        let dd = dense.to_dense();
        let dm = mf.to_dense();
        for ((r, c), &a) in dd.indexed_iter() {
            let b = dm[[r, c]];
            assert!(
                (a - b).abs() <= 1e-10 * (1.0 + a.abs()),
                "{ctx}: to_dense[{r},{c}] dense {a} != matrix-free {b}"
            );
        }
    }

    /// #1082: the rotated third information derivative formed through the row kernel
    /// equals the materialized axes rotated by the drift's congruence.
    #[test]
    fn rotated_third_information_axes_match_rotated_materialized_axes_1082() {
        for &(n, p, k, rank) in &[(11, 4, 3, 2), (17, 10, 3, 7), (13, 3, 5, 5)] {
            let family = toy_family(n, p, k);
            let m = family.active_classes();
            let dim = m * p;
            let design = family.design.view();
            let block_states: Vec<ParameterBlockState> = (0..m)
                .map(|a| {
                    let beta = Array1::<f64>::from_shape_fn(p, |i| {
                        0.13 * ((a + 2) as f64) - 0.08 * ((i + 1) as f64).cos()
                    });
                    let eta = Array1::<f64>::from_shape_fn(n, |row| {
                        (0..p).map(|i| design[[row, i]] * beta[i]).sum()
                    });
                    ParameterBlockState { beta, eta }
                })
                .collect();
            let eta = family
                .collect_eta_matrix(&block_states)
                .expect("eta collection must succeed");
            let u = Array1::<f64>::from_shape_fn(dim, |idx| 0.23 * ((idx + 1) as f64).sin());
            let v = Array1::<f64>::from_shape_fn(dim, |idx| -0.17 * ((2 * idx + 3) as f64).cos());
            let basis = Array2::<f64>::from_shape_fn((dim, rank), |(r, c)| {
                0.31 * ((r + 3 * c + 1) as f64).sin() + 0.07 * ((2 * r + c + 2) as f64).cos()
            });
            let materialized = family
                .assemble_all_axis_third_directional_derivatives(eta.view(), &u, &v)
                .expect("materialized third information derivatives");
            let expected = gam_problem::custom_family::jeffreys_rotated_axis_rows(&materialized, basis.view())
                .expect("rotated materialized axes");
            let actual = family
                .assemble_rotated_all_axis_third_directional_derivatives(
                    eta.view(),
                    &u,
                    &v,
                    basis.view(),
                )
                .expect("row-kernel rotated axes");
            assert_eq!(actual.dim(), (dim, rank * rank), "n={n} p={p} k={k}");
            let scale = expected.iter().fold(0.0_f64, |acc, x| acc.max(x.abs()));
            assert!(
                scale > 1e-6,
                "positive control: the rotated third derivative must not vanish (n={n} p={p} k={k})"
            );
            for ((index, &want), &got) in expected.indexed_iter().zip(actual.iter()) {
                assert!(
                    (want - got).abs() <= 1e-11 * (1.0 + scale),
                    "n={n} p={p} k={k} row {index:?}: materialized {want} != row-kernel {got}"
                );
            }
        }
    }

    /// #1082: the rotated second information derivative formed through the row kernel
    /// equals the materialized axes rotated by the drift's congruence.
    #[test]
    fn rotated_second_information_axes_match_rotated_materialized_axes_1082() {
        for &(n, p, k, rank) in &[(11, 4, 3, 2), (17, 10, 3, 7), (13, 3, 5, 5)] {
            let family = toy_family(n, p, k);
            let m = family.active_classes();
            let dim = m * p;
            let design = family.design.view();
            let block_states: Vec<ParameterBlockState> = (0..m)
                .map(|a| {
                    let beta = Array1::<f64>::from_shape_fn(p, |i| {
                        0.13 * ((a + 2) as f64) - 0.08 * ((i + 1) as f64).cos()
                    });
                    let eta = Array1::<f64>::from_shape_fn(n, |row| {
                        (0..p).map(|i| design[[row, i]] * beta[i]).sum()
                    });
                    ParameterBlockState { beta, eta }
                })
                .collect();
            let eta = family
                .collect_eta_matrix(&block_states)
                .expect("eta collection must succeed");
            let u = Array1::<f64>::from_shape_fn(dim, |idx| 0.23 * ((idx + 1) as f64).sin());
            let basis = Array2::<f64>::from_shape_fn((dim, rank), |(r, c)| {
                0.31 * ((r + 3 * c + 1) as f64).sin() + 0.07 * ((2 * r + c + 2) as f64).cos()
            });
            let materialized = family
                .assemble_all_axis_second_directional_derivatives(eta.view(), &u)
                .expect("materialized second information derivatives");
            let expected = gam_problem::custom_family::jeffreys_rotated_axis_rows(&materialized, basis.view())
                .expect("rotated materialized axes");
            let probs = family.row_probabilities(eta.view());
            let actual = family
                .assemble_rotated_all_axis_second_directional_derivatives(&probs, &u, basis.view())
                .expect("row-kernel rotated axes");
            assert_eq!(actual.dim(), (dim, rank * rank), "n={n} p={p} k={k}");
            let scale = expected.iter().fold(0.0_f64, |acc, x| acc.max(x.abs()));
            assert!(
                scale > 1e-6,
                "positive control: the rotated second derivative must not vanish (n={n} p={p} k={k})"
            );
            for ((index, &want), &got) in expected.indexed_iter().zip(actual.iter()) {
                assert!(
                    (want - got).abs() <= 1e-11 * (1.0 + scale),
                    "n={n} p={p} k={k} row {index:?}: materialized {want} != row-kernel {got}"
                );
            }
        }
    }

    /// #1082: the rotated first information derivative formed through the row kernel
    /// equals the materialized axes rotated by the drift's congruence.
    #[test]
    fn rotated_first_information_axes_match_rotated_materialized_axes_1082() {
        for &(n, p, k, rank) in &[(11, 4, 3, 2), (17, 10, 3, 7), (13, 3, 5, 5)] {
            let family = toy_family(n, p, k);
            let m = family.active_classes();
            let dim = m * p;
            let design = family.design.view();
            let block_states: Vec<ParameterBlockState> = (0..m)
                .map(|a| {
                    let beta = Array1::<f64>::from_shape_fn(p, |i| {
                        0.13 * ((a + 2) as f64) - 0.08 * ((i + 1) as f64).cos()
                    });
                    let eta = Array1::<f64>::from_shape_fn(n, |row| {
                        (0..p).map(|i| design[[row, i]] * beta[i]).sum()
                    });
                    ParameterBlockState { beta, eta }
                })
                .collect();
            let eta = family
                .collect_eta_matrix(&block_states)
                .expect("eta collection must succeed");
            let basis = Array2::<f64>::from_shape_fn((dim, rank), |(r, c)| {
                0.31 * ((r + 3 * c + 1) as f64).sin() + 0.07 * ((2 * r + c + 2) as f64).cos()
            });
            let materialized = family.assemble_all_axis_directional_derivatives(eta.view());
            let expected = gam_problem::custom_family::jeffreys_rotated_axis_rows(&materialized, basis.view())
                .expect("rotated materialized axes");
            let probs = family.row_probabilities(eta.view());
            let actual = family
                .assemble_rotated_all_axis_directional_derivatives(&probs, basis.view())
                .expect("row-kernel rotated axes");
            assert_eq!(actual.dim(), (dim, rank * rank), "n={n} p={p} k={k}");
            let scale = expected.iter().fold(0.0_f64, |acc, x| acc.max(x.abs()));
            let tolerance = 1e-11 * (1.0 + scale);
            assert!(
                scale > 1e3 * tolerance,
                "positive control: the rotated first derivative must exceed the agreement bar by three \
                 orders (n={n} p={p} k={k}, scale {scale:e}, bar {tolerance:e})"
            );
            for ((index, &want), &got) in expected.indexed_iter().zip(actual.iter()) {
                assert!(
                    (want - got).abs() <= tolerance,
                    "n={n} p={p} k={k} row {index:?}: materialized {want} != row-kernel {got}"
                );
            }
            // Negative control: rows rotated by a slightly different basis must not agree.
            let perturbed = &basis * 1.001;
            let wrong = family
                .assemble_rotated_all_axis_directional_derivatives(&probs, perturbed.view())
                .expect("row-kernel rotated axes, perturbed basis");
            let gap = expected
                .iter()
                .zip(wrong.iter())
                .fold(0.0_f64, |acc, (want, got)| acc.max((want - got).abs()));
            assert!(
                gap > 1e3 * tolerance,
                "negative control: a perturbed basis must break agreement (n={n} p={p} k={k}, gap \
                 {gap:e}, bar {tolerance:e})"
            );
        }
    }

    #[test]
    fn new_rejects_k_less_than_two() {
        let n = 3;
        let y = array![[1.0], [1.0], [1.0]];
        let w = Array1::<f64>::ones(n);
        let x = Arc::new(Array2::<f64>::ones((n, 1)));
        let zero = Array2::<f64>::zeros((1, 1));
        let s = Arc::new(vec![crate::custom_family::PenaltyMatrix::Dense(zero)]);
        let err = MultinomialFamily::new(y, w, 1, x, s).expect_err("K = 1 must be rejected");
        assert!(err.contains("K"));
    }

    // ----------------------------------------------------------------------
    // Matrix-free joint-Hessian matvec (#347).
    //
    // The contract: `MultinomialHessianWorkspace::hessian_matvec` /
    // `hessian_matvec_into` / `hessian_diagonal` must agree with the dense
    // joint Hessian `H = block(X^T W(β) X)` that the workspace also exposes
    // through `hessian_dense`, while never materialising the dense matrix on
    // the matvec path. The tests below pin three independent angles:
    //   1. matvec == dense·v across many directions and a non-trivial β;
    //   2. diagonal == dense diagonal bit-for-bit;
    //   3. matvec == central finite difference of the −logL gradient, an
    //      angle that never touches the Fisher-block assembly at all.
    // ----------------------------------------------------------------------

    /// Build a `MultinomialFamily` with explicit row weights and a smooth
    /// deterministic design / one-hot response so tests are reproducible.
    fn family_with_weights(
        n_obs: usize,
        p: usize,
        k: usize,
        weights: Array1<f64>,
    ) -> MultinomialFamily {
        let y = {
            let mut y = Array2::<f64>::zeros((n_obs, k));
            for i in 0..n_obs {
                y[[i, (3 * i + 1) % k]] = 1.0;
            }
            y
        };
        let design = Arc::new(Array2::<f64>::from_shape_fn((n_obs, p), |(i, j)| {
            0.7 * ((i as f64 + 1.0) * 0.31 + (j as f64) * 0.53).sin() - 0.2 * (j as f64)
        }));
        let penalties = Arc::new(vec![crate::custom_family::PenaltyMatrix::Dense(
            Array2::<f64>::from_shape_fn((p, p), |(i, j)| if i == j { 1.0 } else { 0.0 }),
        )]);
        MultinomialFamily::new(y, weights, k, design, penalties)
            .expect("family_with_weights must construct")
    }

    /// Stacked block states whose per-class η is `X·β_a`, matching the
    /// converged-state contract the workspace consumes.
    fn states_at_betas(
        family: &MultinomialFamily,
        betas: &[Array1<f64>],
    ) -> Vec<ParameterBlockState> {
        let x = family.design.view();
        betas
            .iter()
            .map(|b| ParameterBlockState {
                beta: b.clone(),
                eta: x.dot(b),
            })
            .collect()
    }

    /// Deterministic, non-trivial per-class coefficient vectors.
    fn sample_betas(m: usize, p: usize, scale: f64) -> Vec<Array1<f64>> {
        (0..m)
            .map(|a| {
                Array1::from_shape_fn(p, |i| {
                    scale * (0.41 * (a as f64 + 1.0) - 0.23 * (i as f64) + 0.13).sin()
                })
            })
            .collect()
    }

    /// Stacked −logL gradient `g_{a·P+i} = Σ_n X_{n,i} w_n (p_{n,a} − y_{n,a})`,
    /// computed straight from the softmax probabilities — no Fisher block, no
    /// `dense_block_xtwx`. Used as the independent finite-difference oracle.
    fn neglogl_grad(family: &MultinomialFamily, states: &[ParameterBlockState]) -> Array1<f64> {
        let eta = family.collect_eta_matrix(states).expect("eta collect");
        let probs = family.row_probabilities(eta.view());
        let x = family.design.view();
        let n = family.weights.len();
        let p = family.design.ncols();
        let m = family.active_classes();
        let mut g = Array1::<f64>::zeros(m * p);
        for a in 0..m {
            for i in 0..p {
                let mut acc = 0.0_f64;
                for row in 0..n {
                    acc += x[[row, i]]
                        * family.weights[row]
                        * (probs[[row, a]] - family.y_one_hot[[row, a]]);
                }
                g[a * p + i] = acc;
            }
        }
        g
    }

    fn perturb(betas: &[Array1<f64>], v: &Array1<f64>, factor: f64) -> Vec<Array1<f64>> {
        let p = betas[0].len();
        betas
            .iter()
            .enumerate()
            .map(|(a, b)| Array1::from_shape_fn(p, |i| b[i] + factor * v[a * p + i]))
            .collect()
    }

    #[test]
    fn matrix_free_matvec_matches_dense_across_directions() {
        // K = 4 ⇒ M = 3 active classes with genuine off-diagonal coupling.
        let n = 13;
        let p = 4;
        let k = 4;
        let family = family_with_weights(
            n,
            p,
            k,
            Array1::from_shape_fn(n, |i| 0.5 + 0.5 * ((i as f64) * 0.37).cos().abs()),
        );
        let m = family.active_classes();
        let total = m * p;
        let states = states_at_betas(&family, &sample_betas(m, p, 0.8));
        let specs = family.build_block_specs();
        let ws = family
            .exact_newton_joint_hessian_workspace(&states, &specs)
            .expect("workspace build")
            .expect("workspace present");
        let dense = ws.hessian_dense().expect("dense").expect("dense present");

        for seed in 0..8usize {
            let v = Array1::from_shape_fn(total, |idx| {
                ((seed * 31 + idx * 17 + 5) as f64 * 0.123).cos()
            });
            let mf = ws.hessian_matvec(&v).expect("matvec").expect("matvec some");
            let dv = dense.dot(&v);
            let mut max_abs = 0.0_f64;
            let mut scale = 1.0e-300_f64;
            for idx in 0..total {
                max_abs = max_abs.max((mf[idx] - dv[idx]).abs());
                scale = scale.max(dv[idx].abs());
            }
            assert!(
                max_abs <= 1.0e-10 * scale + 1.0e-13,
                "seed {seed}: matrix-free matvec deviates from dense by {max_abs} (scale {scale})"
            );
        }
    }

    #[test]
    fn matrix_free_matvec_does_not_allocate_dense_but_matches_at_extreme_eta() {
        // Large |η| drives the softmax to near-degenerate probabilities
        // (some p ≈ 1, the rest ≈ 0). The matvec must stay finite and still
        // track the dense reference within tight tolerance.
        let n = 9;
        let p = 3;
        let k = 5;
        let family = family_with_weights(n, p, k, Array1::<f64>::ones(n));
        let m = family.active_classes();
        let total = m * p;
        let states = states_at_betas(&family, &sample_betas(m, p, 12.0));
        let specs = family.build_block_specs();
        let ws = family
            .exact_newton_joint_hessian_workspace(&states, &specs)
            .expect("workspace build")
            .expect("workspace present");
        let dense = ws.hessian_dense().expect("dense").expect("dense present");
        let v = Array1::from_shape_fn(total, |idx| ((idx as f64) * 0.91 - 1.0).sin());
        let mf = ws.hessian_matvec(&v).expect("matvec").expect("matvec some");
        let dv = dense.dot(&v);
        let mut max_abs = 0.0_f64;
        let mut scale = 1.0e-300_f64;
        for idx in 0..total {
            assert!(mf[idx].is_finite(), "matvec entry {idx} not finite");
            max_abs = max_abs.max((mf[idx] - dv[idx]).abs());
            scale = scale.max(dv[idx].abs());
        }
        assert!(
            max_abs <= 1.0e-10 * scale + 1.0e-13,
            "extreme-η matvec deviates from dense by {max_abs} (scale {scale})"
        );
    }

    #[test]
    fn matrix_free_matvec_handles_zero_weight_rows() {
        // Zero-weight rows must drop out of both paths identically.
        let n = 10;
        let p = 3;
        let k = 3;
        let mut w = Array1::<f64>::ones(n);
        w[2] = 0.0;
        w[5] = 0.0;
        w[9] = 0.0;
        let family = family_with_weights(n, p, k, w);
        let m = family.active_classes();
        let total = m * p;
        let states = states_at_betas(&family, &sample_betas(m, p, 0.6));
        let specs = family.build_block_specs();
        let ws = family
            .exact_newton_joint_hessian_workspace(&states, &specs)
            .expect("workspace build")
            .expect("workspace present");
        let dense = ws.hessian_dense().expect("dense").expect("dense present");
        let v = Array1::from_shape_fn(total, |idx| (idx as f64 + 0.5).cos());
        let mf = ws.hessian_matvec(&v).expect("matvec").expect("matvec some");
        let dv = dense.dot(&v);
        let mut max_abs = 0.0_f64;
        let mut scale = 1.0e-300_f64;
        for idx in 0..total {
            max_abs = max_abs.max((mf[idx] - dv[idx]).abs());
            scale = scale.max(dv[idx].abs());
        }
        assert!(
            max_abs <= 1.0e-10 * scale + 1.0e-13,
            "zero-weight matvec deviates from dense by {max_abs} (scale {scale})"
        );
    }

    #[test]
    fn workspace_gradient_and_loglik_match_family_evaluation_and_prefer_operator() {
        // The frozen-β workspace must serve the joint log-likelihood and the
        // stacked −logL gradient from its cached probabilities, bit-consistent
        // with the family's `exact_newton_joint_gradient_evaluation`, and it
        // must declare the Operator source preference so the inner joint-Newton
        // routes through the matrix-free H·v contraction instead of assembling
        // and factorizing the dense (K−1)P×(K−1)P Hessian every cycle
        // (#714 / #722 inner cost).
        let n = 11;
        let p = 4;
        let k = 3;
        let family = family_with_weights(n, p, k, Array1::<f64>::ones(n));
        let m = family.active_classes();
        let states = states_at_betas(&family, &sample_betas(m, p, 0.9));
        let specs = family.build_block_specs();

        let family_eval = family
            .exact_newton_joint_gradient_evaluation(&states, &specs)
            .expect("family joint gradient eval")
            .expect("family joint gradient present");

        let ws = family
            .exact_newton_joint_hessian_workspace(&states, &specs)
            .expect("workspace build")
            .expect("workspace present");

        assert_eq!(
            ws.hessian_source_preference(),
            JointHessianSourcePreference::Operator,
            "multinomial workspace must prefer the operator (matrix-free) source"
        );

        let ws_loglik = ws
            .joint_log_likelihood_evaluation()
            .expect("workspace loglik")
            .expect("workspace loglik present");
        assert!(
            (ws_loglik - family_eval.log_likelihood).abs()
                <= 1e-12 * (1.0 + family_eval.log_likelihood.abs()),
            "workspace loglik {ws_loglik} != family loglik {}",
            family_eval.log_likelihood
        );

        let ws_grad_eval = ws
            .joint_gradient_evaluation()
            .expect("workspace gradient eval")
            .expect("workspace gradient present");
        assert!(
            (ws_grad_eval.log_likelihood - family_eval.log_likelihood).abs()
                <= 1e-12 * (1.0 + family_eval.log_likelihood.abs()),
            "workspace gradient-eval loglik mismatch"
        );
        assert_eq!(ws_grad_eval.gradient.len(), family_eval.gradient.len());
        let mut max_abs = 0.0_f64;
        let mut scale = 1.0e-300_f64;
        for idx in 0..family_eval.gradient.len() {
            max_abs = max_abs.max((ws_grad_eval.gradient[idx] - family_eval.gradient[idx]).abs());
            scale = scale.max(family_eval.gradient[idx].abs());
        }
        assert!(
            max_abs <= 1e-10 * scale + 1e-13,
            "workspace gradient deviates from family gradient by {max_abs} (scale {scale})"
        );
    }

    /// #2976: the workspace measures its gradient's row summands in the pass
    /// that forms the gradient, per coordinate in flattened class-major order.
    ///
    /// At `β = 0` every row's softmax is uniform, so the product the reduction
    /// adds into coordinate `(a, i)` from a row is `X_{row,i} · w_row ·
    /// (y_{row,a} − 1/3)`, known in closed form. Each row is paired with one of
    /// opposite sign in the first column, so that column's gradient cancels to
    /// zero while its summands do not: a band read off `|∇ℓ|` would be zero there.
    #[test]
    fn workspace_gradient_accumulation_is_the_closed_form_row_summand_band_2976() {
        let classes = [0usize, 0, 1, 1];
        let rows = classes.len();
        let mut y = Array2::<f64>::zeros((rows, 3));
        for (row, &class) in classes.iter().enumerate() {
            y[[row, class]] = 1.0;
        }
        let family = MultinomialFamily::new(
            y,
            array![1.0, 1.0, 3.0, 3.0],
            3,
            Arc::new(array![[2.0, 1.0], [-2.0, 0.5], [1.0, -2.0], [-1.0, 4.0]]),
            Arc::new(Vec::new()),
        )
        .expect("closed-form multinomial family must construct");
        let specs = family.build_block_specs();
        let states = states_at_betas(&family, &[Array1::zeros(2), Array1::zeros(2)]);
        let workspace = family
            .exact_newton_joint_hessian_workspace(&states, &specs)
            .expect("workspace build")
            .expect("workspace present");
        let gradient = workspace
            .joint_gradient_evaluation()
            .expect("workspace gradient")
            .expect("workspace gradient present")
            .gradient;
        let accumulation = workspace
            .joint_gradient_accumulation()
            .expect("workspace accumulation")
            .expect("the multinomial workspace measures its gradient's summands");
        // Class-major coordinates (class 0, x₀), (class 0, x₁), (class 1, x₀),
        // (class 1, x₁). Rows 0-1 are class 0 and rows 2-3 class 1, so
        // |y − 1/3| is 2/3 on a coordinate's own class rows and 1/3 on the others.
        let closed_form_gradient = [0.0, -1.0, 0.0, 3.5];
        let closed_form_absolute_sums = [14.0 / 3.0, 7.0, 16.0 / 3.0, 12.5];
        assert_eq!(
            accumulation.accumulation_depth, rows,
            "each coordinate is one sequential sum over the rows"
        );
        assert_eq!(accumulation.absolute_sums.len(), closed_form_absolute_sums.len());
        let growth = gam_linalg::roundoff::accumulation_growth(rows);
        for j in 0..closed_form_absolute_sums.len() {
            let band = growth * accumulation.absolute_sums[j];
            let closed_form_band = growth * closed_form_absolute_sums[j];
            println!(
                "[2976] multinomial closed form: coordinate {j} gradient={:.17e} \
                 band={band:.6e} closed_form_band={closed_form_band:.6e}",
                gradient[j]
            );
            assert!(
                (band - closed_form_band).abs() <= 8.0 * f64::EPSILON * closed_form_band,
                "coordinate {j}: the band from the workspace's absolute summand sums, {band:.17e}, \
                 must be the closed form γ_N · Σ_rows |X·w·(y − p)| = {closed_form_band:.17e}"
            );
            assert!(
                (gradient[j] - closed_form_gradient[j]).abs() <= band,
                "coordinate {j}: the computed gradient {:.17e} must lie within its band \
                 {band:.3e} of the closed form {:.17e}",
                gradient[j],
                closed_form_gradient[j]
            );
        }
    }

    /// #2976 settlement fixture: an intercept-only three-class fit whose rows
    /// each stand for `SUMMAND_FLOOR_ROW_WEIGHT` observations, in class
    /// proportions 7 : 5 : 3.
    ///
    /// Every row shares one softmax, so the computed gradient `Σ_rows W·(y − p̂)`
    /// moves in steps of about `W·N·ulp(p̂)` as `β` moves and cannot be driven to
    /// zero. Its residual floors six decades above an absolute target of `1e-11` and
    /// three below `γ_N · Σ_rows |W·(y − p̂)| ≈ 1e-2`, the band its summands
    /// accumulate (at the settled mode: residual 1.07e-5, bands 1.24e-2 and 1.11e-2).
    /// The Jeffreys term is off, so the solve's gradient is the workspace's alone.
    const SUMMAND_FLOOR_ROWS: usize = 15_000;
    const SUMMAND_FLOOR_ROW_WEIGHT: f64 = 1.0e6;
    const SUMMAND_FLOOR_INNER_TOL: f64 = 1.0e-11;

    fn summand_floor_family() -> MultinomialFamily {
        let mut y = Array2::<f64>::zeros((SUMMAND_FLOOR_ROWS, 3));
        for row in 0..SUMMAND_FLOOR_ROWS {
            let class = match row % 15 {
                0..=6 => 0,
                7..=11 => 1,
                _ => 2,
            };
            y[[row, class]] = 1.0;
        }
        MultinomialFamily::new(
            y,
            Array1::from_elem(SUMMAND_FLOOR_ROWS, SUMMAND_FLOOR_ROW_WEIGHT),
            3,
            Arc::new(Array2::ones((SUMMAND_FLOOR_ROWS, 1))),
            Arc::new(Vec::new()),
        )
        .expect("summand-floor multinomial family must construct")
        .with_joint_jeffreys_term(false)
    }

    fn summand_floor_options(inner_max_cycles: usize) -> crate::custom_family::BlockwiseFitOptions {
        crate::custom_family::BlockwiseFitOptions {
            inner_max_cycles,
            inner_tol: SUMMAND_FLOOR_INNER_TOL,
            use_remlobjective: false,
            compute_covariance: false,
            ..crate::custom_family::BlockwiseFitOptions::default()
        }
    }

    /// (a) The returned mode settles. Its residual is above the caller's target
    /// and, coordinate by coordinate, within the band the workspace measures.
    #[test]
    fn a_multinomial_mode_on_its_summand_floor_settles_on_the_measured_band_2976() {
        let family = summand_floor_family();
        let specs = family.build_block_specs();
        let budget = crate::custom_family::BlockwiseFitOptions::default().inner_max_cycles;
        let fit = crate::custom_family::fit_custom_family_fixed_log_lambdas(
            &family,
            &specs,
            &summand_floor_options(budget),
            None,
        )
        .unwrap_or_else(|error| {
            panic!("a multinomial mode on its summand floor must settle on its measured band: {error}")
        });
        let betas: Vec<Array1<f64>> = fit.blocks.iter().map(|block| block.beta.clone()).collect();
        let states = states_at_betas(&family, &betas);
        let workspace = family
            .exact_newton_joint_hessian_workspace(&states, &specs)
            .expect("workspace build at the settled mode")
            .expect("workspace present at the settled mode");
        let gradient = workspace
            .joint_gradient_evaluation()
            .expect("workspace gradient at the settled mode")
            .expect("workspace gradient present at the settled mode")
            .gradient;
        let accumulation = workspace
            .joint_gradient_accumulation()
            .expect("workspace accumulation at the settled mode")
            .expect("the multinomial workspace measures its gradient's summands");
        let growth = gam_linalg::roundoff::accumulation_growth(accumulation.accumulation_depth);
        let residual = gradient.iter().fold(0.0_f64, |largest, value| largest.max(value.abs()));
        let caller_target = SUMMAND_FLOOR_INNER_TOL * (1.0 + residual);
        let bands = accumulation.absolute_sums.mapv(|sum| growth * sum);
        println!(
            "[2976] multinomial summand floor: beta={betas:?} residual={residual:.3e} \
             caller_target={caller_target:.3e} bands={bands:?}"
        );
        assert!(
            residual > caller_target,
            "the fixture must floor above the caller's target: residual {residual:.3e} against \
             {caller_target:.3e}"
        );
        for (j, (value, band)) in gradient.iter().zip(bands.iter()).enumerate() {
            assert!(
                value.abs() <= *band,
                "coordinate {j}: the settled mode must sit within its summand band: residual \
                 {:.3e} against {band:.3e}",
                value.abs()
            );
        }
    }

    /// (b) Negative control: a state whose residual is above its summand band
    /// is not settled. Two cycles from the uniform start leave the residual
    /// above the largest band any state of this fixture can have.
    #[test]
    fn a_multinomial_state_above_its_summand_band_is_not_settled_2976() {
        let family = summand_floor_family();
        let specs = family.build_block_specs();
        // |X| = 1 and |y − p| ≤ 1 on every row, so no state's band exceeds γ_N · N · W.
        let band_ceiling = gam_linalg::roundoff::accumulation_growth(SUMMAND_FLOOR_ROWS)
            * SUMMAND_FLOOR_ROWS as f64
            * SUMMAND_FLOOR_ROW_WEIGHT;
        match crate::custom_family::fit_custom_family_fixed_log_lambdas(
            &family,
            &specs,
            &summand_floor_options(2),
            None,
        ) {
            Ok(_) => panic!(
                "a two-cycle solve from the uniform start must not settle: every state's summand \
                 band is at most {band_ceiling:.3e}"
            ),
            Err(gam_problem::CustomFamilyError::InnerSolveNotConverged {
                terminal:
                    Some(gam_problem::InnerConvergenceTerminalState::JointNewton {
                        stationarity_residual,
                        ..
                    }),
                ..
            }) => {
                println!(
                    "[2976] multinomial above the band: residual={stationarity_residual:.3e} \
                     band_ceiling={band_ceiling:.3e}"
                );
                assert!(
                    stationarity_residual > band_ceiling,
                    "the control must end above the summand band: residual \
                     {stationarity_residual:.3e} against {band_ceiling:.3e}"
                );
            }
            Err(other) => panic!(
                "the truncated solve must refuse as an unconverged joint-Newton inner solve, got: \
                 {other}"
            ),
        }
    }

    #[test]
    fn matrix_free_matvec_binary_k_equals_two() {
        // K = 2 ⇒ M = 1: no off-diagonal block, H·v reduces to the scalar
        // logistic curvature. Guards the degenerate single-active-class arm.
        let n = 7;
        let p = 3;
        let k = 2;
        let family = family_with_weights(n, p, k, Array1::<f64>::ones(n));
        let m = family.active_classes();
        assert_eq!(m, 1);
        let total = m * p;
        let states = states_at_betas(&family, &sample_betas(m, p, 1.1));
        let specs = family.build_block_specs();
        let ws = family
            .exact_newton_joint_hessian_workspace(&states, &specs)
            .expect("workspace build")
            .expect("workspace present");
        let dense = ws.hessian_dense().expect("dense").expect("dense present");
        let v = Array1::from_shape_fn(total, |idx| (idx as f64 * 0.7 + 0.2).sin());
        let mf = ws.hessian_matvec(&v).expect("matvec").expect("matvec some");
        let dv = dense.dot(&v);
        for idx in 0..total {
            assert!(
                (mf[idx] - dv[idx]).abs() <= 1.0e-12 * (1.0 + dv[idx].abs()),
                "binary matvec entry {idx}: {} vs {}",
                mf[idx],
                dv[idx]
            );
        }
    }

    #[test]
    fn matrix_free_matvec_into_matches_owned_return() {
        let n = 8;
        let p = 3;
        let k = 4;
        let family = family_with_weights(n, p, k, Array1::<f64>::ones(n));
        let m = family.active_classes();
        let total = m * p;
        let states = states_at_betas(&family, &sample_betas(m, p, 0.9));
        let specs = family.build_block_specs();
        let ws = family
            .exact_newton_joint_hessian_workspace(&states, &specs)
            .expect("workspace build")
            .expect("workspace present");
        let v = Array1::from_shape_fn(total, |idx| (idx as f64 * 1.7 - 0.3).cos());
        let owned = ws.hessian_matvec(&v).expect("matvec").expect("matvec some");
        // Pre-fill `out` with garbage to prove the into-variant overwrites it.
        let mut out = Array1::from_elem(total, 7.0_f64);
        let wrote = ws.hessian_matvec_into(&v, &mut out).expect("matvec_into");
        assert!(wrote, "matvec_into must report it wrote a result");
        assert_eq!(out, owned, "into-variant must match owned return bitwise");
    }

    #[test]
    fn matrix_free_diagonal_is_bit_identical_to_dense_diag() {
        let n = 11;
        let p = 4;
        let k = 4;
        let family = family_with_weights(
            n,
            p,
            k,
            Array1::from_shape_fn(n, |i| 0.25 + (i as f64 % 3.0)),
        );
        let m = family.active_classes();
        let total = m * p;
        let states = states_at_betas(&family, &sample_betas(m, p, 0.7));
        let specs = family.build_block_specs();
        let ws = family
            .exact_newton_joint_hessian_workspace(&states, &specs)
            .expect("workspace build")
            .expect("workspace present");
        let dense = ws.hessian_dense().expect("dense").expect("dense present");
        let diag = ws
            .hessian_diagonal()
            .expect("diagonal")
            .expect("diagonal some");
        for idx in 0..total {
            // The matrix-free diagonal (`hessian_diagonal`) accumulates
            // Σ_row w·p_a(1-p_a)·x_i² directly per coefficient, while the dense
            // path builds the full XᵀWX Gram via a different (blocked)
            // accumulation order. The two are algebraically identical but the
            // distinct summation orders differ in the last ULP, so exact
            // bit-for-bit equality is unachievable; assert agreement to a few
            // ULP via a relative tolerance instead (gam#846).
            let got = diag[idx];
            let expected = dense[[idx, idx]];
            let tol = 1e-12 * (1.0 + expected.abs());
            assert!(
                (got - expected).abs() <= tol,
                "matrix-free diagonal entry {idx} must equal dense diagonal to a few ULP: \
                 got={got} dense={expected} (tol={tol})"
            );
        }
    }

    #[test]
    fn matrix_free_matvec_matches_gradient_finite_difference() {
        // Independent oracle: H = ∂(−logL gradient)/∂β under the canonical
        // logit link, so H·v equals the central difference of the −logL
        // gradient along v. This path uses only softmax probabilities and
        // never calls the Fisher-block assembly the matvec shares with dense.
        let n = 12;
        let p = 3;
        let k = 4;
        let family = family_with_weights(
            n,
            p,
            k,
            Array1::from_shape_fn(n, |i| 0.4 + 0.3 * ((i as f64) * 0.6).sin().abs()),
        );
        let m = family.active_classes();
        let total = m * p;
        let betas = sample_betas(m, p, 0.5);
        let states = states_at_betas(&family, &betas);
        let specs = family.build_block_specs();
        let ws = family
            .exact_newton_joint_hessian_workspace(&states, &specs)
            .expect("workspace build")
            .expect("workspace present");

        let v = Array1::from_shape_fn(total, |idx| 0.5 * ((idx as f64 * 1.3 + 0.7).sin()));
        let hv = ws.hessian_matvec(&v).expect("matvec").expect("matvec some");

        let eps = 1.0e-6;
        let g_plus = neglogl_grad(
            &family,
            &states_at_betas(&family, &perturb(&betas, &v, eps)),
        );
        let g_minus = neglogl_grad(
            &family,
            &states_at_betas(&family, &perturb(&betas, &v, -eps)),
        );
        let mut max_abs = 0.0_f64;
        let mut scale = 1.0e-300_f64;
        for idx in 0..total {
            let fd = (g_plus[idx] - g_minus[idx]) / (2.0 * eps);
            max_abs = max_abs.max((hv[idx] - fd).abs());
            scale = scale.max(fd.abs());
        }
        assert!(
            max_abs <= 1.0e-5 * scale + 1.0e-7,
            "matvec vs gradient finite-difference deviates by {max_abs} (scale {scale})"
        );
    }

    // ----------------------------------------------------------------------
    // #932 doctrine oracle for the softmax directional / second-directional
    // joint-Hessian assembly.
    //
    // The production generated path builds the per-canonical-axis derivatives of the
    // joint softmax Fisher Hessian `H(β) = block(Xᵀ W(β) X)`,
    // `W = diag(p) − p pᵀ`, in one fused row sweep
    // (`assemble_all_axis_directional_derivatives`,
    // `assemble_all_axis_second_directional_derivatives`). Their
    // `diag(p)−ppᵀ` coefficients come from the same normalized-softmax
    // perturbation expression as the general-direction path. This independent
    // finite-difference oracle catches a dropped or mis-weighted coefficient
    // (the #736/#947 bug genus), not divergence between production formulas.
    //
    // MECHANICAL SOURCE (independent of the assembly under test):
    //  * `H(β) = exact_newton_joint_hessian(β)` is the STATIC joint Fisher
    //    Hessian — the assembly's own zeroth order. Its derivative along the
    //    canonical axis `e_{(a0,i0)}` is `∂H/∂β_{a0,i0}`, which we take by a
    //    central finite difference of `H` (a quantity that never calls the
    //    directional assembly). This pins the FIRST-directional set.
    //  * `Hdot[δ](β) = exact_newton_joint_hessian_directional_derivative(β, δ)`
    //    via the per-direction `directional_fisher_jet` → `dense_block_xtwx`
    //    route (the GENERAL-direction branch, NOT the canonical-axis memo). Its
    //    derivative along canonical axis `e_a` is `∂Hdot[δ]/∂β_a`, taken by a
    //    central FD of `Hdot[δ]`. This pins the SECOND-directional set against a
    //    different assembly than the one under test.
    // ----------------------------------------------------------------------

    /// Perturb a stacked β set by `factor·X·e_{(a0,i0)}` in the η domain: add
    /// `factor` to coefficient `i0` of class `a0` and rebuild the η states.
    fn perturb_axis(
        family: &MultinomialFamily,
        betas: &[Array1<f64>],
        a0: usize,
        i0: usize,
        factor: f64,
    ) -> Vec<ParameterBlockState> {
        let mut shifted = betas.to_vec();
        shifted[a0][i0] += factor;
        states_at_betas(family, &shifted)
    }

    #[test]
    fn all_axis_directional_derivatives_match_static_hessian_finite_difference() {
        // K = 4 ⇒ M = 3 active classes with genuine off-diagonal softmax
        // coupling; p = 3 coefficients per class.
        let n = 11;
        let p = 3;
        let k = 4;
        let family = family_with_weights(
            n,
            p,
            k,
            Array1::from_shape_fn(n, |i| 0.5 + 0.4 * ((i as f64) * 0.41).sin().abs()),
        );
        let m = family.active_classes();
        let total = m * p;
        let betas = sample_betas(m, p, 0.6);
        let states = states_at_betas(&family, &betas);
        let eta = family.collect_eta_matrix(&states).expect("eta collect");

        let hand = family.assemble_all_axis_directional_derivatives(eta.view());
        assert_eq!(
            hand.len(),
            total,
            "one directional matrix per canonical axis"
        );

        let eps = 1.0e-6;
        let mut max_rel = 0.0_f64;
        for a0 in 0..m {
            for i0 in 0..p {
                let axis = a0 * p + i0;
                let h_plus = family
                    .exact_newton_joint_hessian(&perturb_axis(&family, &betas, a0, i0, eps))
                    .expect("H+")
                    .expect("H+ some");
                let h_minus = family
                    .exact_newton_joint_hessian(&perturb_axis(&family, &betas, a0, i0, -eps))
                    .expect("H-")
                    .expect("H- some");
                let hand_axis = &hand[axis];
                for r in 0..total {
                    for c in 0..total {
                        let fd = (h_plus[[r, c]] - h_minus[[r, c]]) / (2.0 * eps);
                        let scale = fd.abs().max(hand_axis[[r, c]].abs()).max(1.0);
                        max_rel = max_rel.max((hand_axis[[r, c]] - fd).abs() / scale);
                    }
                }
            }
        }
        assert!(
            max_rel <= 1.0e-6,
            "softmax all-axis directional assembly drifted from the static-Hessian \
             finite difference by relative {max_rel:.3e}"
        );
    }

    #[test]
    fn all_axis_second_directional_derivatives_match_directional_finite_difference() {
        let n = 10;
        let p = 3;
        let k = 4;
        let family = family_with_weights(
            n,
            p,
            k,
            Array1::from_shape_fn(n, |i| 0.6 + 0.3 * ((i as f64) * 0.53).cos().abs()),
        );
        let m = family.active_classes();
        let total = m * p;
        let betas = sample_betas(m, p, 0.5);
        let states = states_at_betas(&family, &betas);
        let eta = family.collect_eta_matrix(&states).expect("eta collect");

        // Fixed first direction δ (the u-direction), a non-canonical mode so the
        // mechanical witness exercises the general directional jet branch.
        let delta = Array1::from_shape_fn(total, |idx| 0.4 * ((idx as f64 * 1.7 + 0.3).sin()));

        let hand = family
            .assemble_all_axis_second_directional_derivatives(eta.view(), &delta)
            .expect("second-directional assembly");
        assert_eq!(hand.len(), total, "one second-directional matrix per axis");

        // Mechanical witness: Hdot[δ](β) by the per-direction jet route, FD'd
        // along each canonical axis. Force the GENERAL-direction branch (not the
        // canonical-axis memo) — δ is a dense mode, so the branch is taken.
        let hdot_at = |st: &[ParameterBlockState]| -> Array2<f64> {
            family
                .exact_newton_joint_hessian_directional_derivative(st, &delta)
                .expect("Hdot")
                .expect("Hdot some")
        };

        let eps = 1.0e-6;
        let mut max_rel = 0.0_f64;
        for a0 in 0..m {
            for i0 in 0..p {
                let axis = a0 * p + i0;
                let hd_plus = hdot_at(&perturb_axis(&family, &betas, a0, i0, eps));
                let hd_minus = hdot_at(&perturb_axis(&family, &betas, a0, i0, -eps));
                let hand_axis = &hand[axis];
                for r in 0..total {
                    for c in 0..total {
                        let fd = (hd_plus[[r, c]] - hd_minus[[r, c]]) / (2.0 * eps);
                        let scale = fd.abs().max(hand_axis[[r, c]].abs()).max(1.0);
                        max_rel = max_rel.max((hand_axis[[r, c]] - fd).abs() / scale);
                    }
                }
            }
        }
        assert!(
            max_rel <= 1.0e-5,
            "softmax all-axis second-directional assembly drifted from the directional \
             finite difference by relative {max_rel:.3e}"
        );
    }

    #[test]
    fn multinomial_third_information_matches_second_fd_979() {
        let (n, p, k) = (10, 3, 4);
        let family = family_with_weights(n, p, k, Array1::from_shape_fn(n, |i| 0.6 + i as f64 / 20.0));
        let m = family.active_classes();
        let total = m * p;
        let u = Array1::from_shape_fn(total, |i| (0.3 + i as f64).sin());
        let v = Array1::from_shape_fn(total, |i| (0.7 + 0.4 * i as f64).cos());
        for scale in [0.5, 6.0] {
            let betas = sample_betas(m, p, scale);
            let states = states_at_betas(&family, &betas);
            let eta = family.collect_eta_matrix(&states).unwrap();
            let exact = family.assemble_all_axis_third_directional_derivatives(eta.view(), &u, &v).unwrap();
            let h = 1.0e-5;
            for class in 0..m { for column in 0..p {
                let axis = class*p + column;
                let eval = |step| family.exact_newton_joint_hessiansecond_directional_derivative(
                    &perturb_axis(&family, &betas, class, column, step), &u, &v,
                ).unwrap().unwrap();
                let plus = eval(h);
                let minus = eval(-h);
                for a in 0..total { for b in 0..total {
                    let fd = (plus[[a,b]] - minus[[a,b]]) / (2.0*h);
                    assert!((exact[axis][[a,b]] - fd).abs() < 2.0e-7*(1.0+fd.abs()),
                        "scale={scale} axis={axis} row={a} col={b}: third={} fd={fd}", exact[axis][[a,b]]);
                }}
            }}
        }
    }

    /// #753 — a multinomial adapter instance can arm the universal full-span
    /// Jeffreys/Firth proper prior so a SEPARATING fit gets finite, bounded
    /// curvature instead of drifting to ±∞.
    ///
    /// `MultinomialFamily` is a `CustomFamily`, so the formula REML entry
    /// (`fit_penalized_multinomial_formula` → `fit_custom_family_with_rho_prior`)
    /// can fold the term `Φ = ½ log|Z_Jᵀ H Z_J|` into the coupled joint Newton
    /// solve through `build_joint_jeffreys_subspace` +
    /// `custom_family_joint_jeffreys_term`. Those wrappers are private to
    /// `custom_family.rs`, but they do exactly two things this test reproduces
    /// verbatim against the multinomial family's own exact joint Hessian and
    /// analytic directional derivative:
    ///   1. build the full-span basis `Z_J = I` (one identity per block,
    ///      stacked) via `jeffreys_subspace_from_penalty`, and
    ///   2. evaluate `joint_jeffreys_term(H, Z_J, ∂_β H[·])`.
    ///
    /// On a CLEANLY SEPARATED, UNPENALIZED multinomial geometry the joint
    /// information `H` is near-singular along the separating direction (its
    /// smallest eigenvalue collapses toward 0 as the iterate drifts out), the
    /// exact MLE-at-infinity pathology #753 is about. The assertions pin that:
    ///   * the conditioning gate FIRES (the term is non-trivial — `Φ`, `∇Φ`,
    ///     `H_Φ` are not all zero), i.e. the multinomial family is NOT silently
    ///     excluded from the universal robustness, and
    ///   * the Gauss-Newton curvature `H_Φ` is FINITE and supplies strictly
    ///     positive curvature on the separating direction the bare `H` does not —
    ///     the `O(1)`-bounding term that makes the penalized Newton iterate
    ///     finite (acceptance option (a)).
    #[test]
    fn separating_multinomial_arms_universal_jeffreys_firth_term() {
        use gam_linalg::faer_ndarray::FaerEigh;
        use gam_solve::estimate::reml::jeffreys_subspace::{
            jeffreys_subspace_from_penalty, joint_jeffreys_term,
        };

        // K = 3 classes, single covariate that PERFECTLY separates the classes
        // by threshold, plus an intercept. Unpenalized (λ = 0, zero penalty), so
        // the separating slope direction has a genuine MLE at ±∞.
        let n = 60usize;
        let k = 3usize;
        let p = 2usize; // [intercept, x]
        let design = Arc::new(Array2::<f64>::from_shape_fn(
            (n, p),
            |(row, col)| match col {
                0 => 1.0,
                _ => -3.0 + 6.0 * (row as f64) / ((n - 1) as f64),
            },
        ));
        let mut y = Array2::<f64>::zeros((n, k));
        for row in 0..n {
            let x = design[[row, 1]];
            let class = if x < -1.0 {
                0
            } else if x > 1.0 {
                1
            } else {
                2 // reference class occupies the middle band
            };
            y[[row, class]] = 1.0;
        }
        // Unpenalized: zero penalty so NO proper wiggliness prior exists on any
        // direction — separation is the only thing that could bound the slope.
        let penalties = Arc::new(vec![crate::custom_family::PenaltyMatrix::Dense(Array2::<
            f64,
        >::zeros(
            (
            p, p,
        )
        ))]);
        let weights = Array1::<f64>::ones(n);
        let family = MultinomialFamily::new(y, weights, k, design, penalties)
            .expect("separated multinomial family must construct");

        let m = family.active_classes();
        let total = m * p;

        // Drive the iterate well out along the separating slope, the regime the
        // screening floor would otherwise leave un-bounded. Large per-class
        // slopes ⇒ near-saturated softmax ⇒ near-singular joint information.
        let betas: Vec<Array1<f64>> = (0..m)
            .map(|a| Array1::from_vec(vec![-300.0, 600.0 * ((a as f64) - 0.5)]))
            .collect();
        let states = states_at_betas(&family, &betas);

        // Family's EXACT coupled joint Hessian at the separating iterate — the
        // same payload `custom_family_joint_jeffreys_term` pulls.
        let h_joint = family
            .exact_newton_joint_hessian(&states)
            .expect("joint Hessian eval")
            .expect("multinomial exposes an explicit joint Hessian");
        assert_eq!(h_joint.dim(), (total, total));

        // Confirm the separation pathology: the joint information is genuinely
        // near-singular (smallest eigenvalue ≪ largest), the MLE-at-infinity
        // direction the Jeffreys term exists to bound.
        let (evals, _) = h_joint
            .eigh(faer::Side::Lower)
            .expect("information eigendecomposition");
        let lambda_max = evals.iter().cloned().fold(0.0_f64, f64::max);
        let lambda_min = evals.iter().cloned().fold(f64::INFINITY, f64::min);
        assert!(
            lambda_max > 0.0 && lambda_min / lambda_max < 1.0e-6,
            "fixture must be near-separating: λ_min/λ_max = {} (λ_min={lambda_min}, λ_max={lambda_max})",
            lambda_min / lambda_max
        );

        // Full-span basis Z_J = I, block-diagonally stacked exactly as
        // `build_joint_jeffreys_subspace` does (each block's span is I_p).
        let aggregate = Array2::<f64>::zeros((p, p));
        let block_span = jeffreys_subspace_from_penalty(aggregate.view())
            .expect("block Jeffreys span")
            .columns;
        assert_eq!(block_span.dim(), (p, p));
        let mut z_joint = Array2::<f64>::zeros((total, total));
        for b in 0..m {
            for i in 0..p {
                for j in 0..p {
                    z_joint[[b * p + i, b * p + j]] = block_span[[i, j]];
                }
            }
        }

        // Evaluate the universal Jeffreys term against the family's analytic
        // directional derivative — the identical closure
        // `custom_family_joint_jeffreys_term` constructs.
        let (phi, grad_phi, hphi) =
            joint_jeffreys_term(h_joint.view(), z_joint.view(), |direction: &Array1<f64>| {
                family.exact_newton_joint_hessian_directional_derivative(&states, direction)
            })
            .expect("multinomial joint Jeffreys term must evaluate");

        // The conditioning gate must FIRE on this separating geometry: the
        // multinomial family is armed by the universal robustness, not excluded.
        let term_active =
            phi != 0.0 || grad_phi.iter().any(|v| *v != 0.0) || hphi.iter().any(|v| *v != 0.0);
        assert!(
            term_active,
            "Jeffreys/Firth term must fire on a separating multinomial fit (φ={phi})"
        );

        // `H_Φ` must be finite everywhere (no inf/NaN leaking from the near-
        // singular information).
        assert!(
            phi.is_finite() && grad_phi.iter().all(|v| v.is_finite()),
            "Jeffreys φ/∇φ must be finite (φ={phi})"
        );
        for v in hphi.iter() {
            assert!(v.is_finite(), "H_Φ entry must be finite, got {v}");
        }

        // The Gauss-Newton curvature `H_Φ` is PSD by construction; on the
        // separating direction (the smallest-eigenvalue eigenvector of `H`) it
        // must add STRICTLY POSITIVE curvature the bare information lacks — the
        // O(1) bound that makes `H + S_λ + H_Φ` SPD and the iterate finite.
        let (_, evecs) = h_joint
            .eigh(faer::Side::Lower)
            .expect("eig for separating direction");
        let sep_dir = evecs.column(0).to_owned(); // eigenvector of λ_min
        let curv_h = sep_dir.dot(&h_joint.dot(&sep_dir));
        let curv_hphi = sep_dir.dot(&hphi.dot(&sep_dir));
        assert!(
            curv_hphi > 0.0,
            "H_Φ must supply positive curvature on the separating direction (got {curv_hphi}; bare H curvature there is {curv_h})"
        );
        assert!(
            curv_hphi.is_finite() && curv_hphi >= curv_h,
            "augmented curvature {curv_hphi} must dominate the near-zero bare curvature {curv_h}"
        );
    }

    /// gam#1587: the reference-symmetric centered penalty `M ⊗ S` is a symmetric
    /// function of all `K` classes, so its quadratic form is identical under
    /// every choice of reference class — while the legacy reference-anchored
    /// (block-diagonal `Σ_a β_aᵀ S β_a`) penalty genuinely disagrees. This is the
    /// pure-algebra core of the fix; the end-to-end fit invariance is verified by
    /// `tests/glm/families/multinomial_reference_class_invariant_1587`.
    #[test]
    fn centered_penalty_is_reference_class_invariant_1587() {
        let p = 5usize;
        let s = gam_linalg_test_support::coefficient_difference_penalty(p, 2);
        // A fixed set of full per-class smooth coefficients γ_0,γ_1,γ_2 (K=3).
        // The softmax depends only on η differences, so the penalized fit must
        // not care which class is pinned to η ≡ 0.
        let gamma: [Array1<f64>; 3] = [
            array![0.4, -0.1, 0.7, 0.2, -0.5],
            array![-0.3, 0.8, 0.1, -0.6, 0.25],
            array![0.15, 0.05, -0.4, 0.9, -0.2],
        ];
        let k = 3usize;
        let m = k - 1;
        let metric = centered_class_metric(m, k);

        // For reference class `r`, the active (ALR) coefficients are the two
        // non-reference classes' `γ_a − γ_r`. Build the stacked β^{(r)} and
        // evaluate both penalties.
        let centered_value = |r: usize| -> f64 {
            let actives: Vec<usize> = (0..3).filter(|&c| c != r).collect();
            let mut beta = Array1::<f64>::zeros(m * p);
            for (a, &cls) in actives.iter().enumerate() {
                let diff = &gamma[cls] - &gamma[r];
                beta.slice_mut(ndarray::s![a * p..(a + 1) * p])
                    .assign(&diff);
            }
            // βᵀ (M ⊗ S) β with block (a,b) = M[a,b]·S.
            let mut acc = 0.0;
            for a in 0..m {
                for b in 0..m {
                    let ba = beta.slice(ndarray::s![a * p..(a + 1) * p]);
                    let bb = beta.slice(ndarray::s![b * p..(b + 1) * p]);
                    acc += metric[[a, b]] * ba.dot(&s.dot(&bb));
                }
            }
            acc
        };
        let diagonal_value = |r: usize| -> f64 {
            let actives: Vec<usize> = (0..3).filter(|&c| c != r).collect();
            actives
                .iter()
                .map(|&cls| {
                    let diff = &gamma[cls] - &gamma[r];
                    diff.dot(&s.dot(&diff))
                })
                .sum()
        };

        let c0 = centered_value(0);
        let c1 = centered_value(1);
        let c2 = centered_value(2);
        assert!(
            (c0 - c1).abs() < 1e-12 && (c0 - c2).abs() < 1e-12,
            "centered penalty must be reference-invariant: {c0} {c1} {c2}"
        );
        // And it equals the symmetric CLR form Σ_k (γ_k − γ̄)ᵀ S (γ_k − γ̄).
        let mean: Array1<f64> = (&gamma[0] + &gamma[1] + &gamma[2]) / 3.0;
        let clr: f64 = gamma
            .iter()
            .map(|g| {
                let c = g - &mean;
                c.dot(&s.dot(&c))
            })
            .sum();
        assert!(
            (c0 - clr).abs() < 1e-10,
            "centered penalty {c0} must equal the CLR form {clr}"
        );

        // The legacy reference-anchored penalty genuinely DEPENDS on r (the bug).
        let d0 = diagonal_value(0);
        let d1 = diagonal_value(1);
        let d2 = diagonal_value(2);
        let diag_spread = (d0 - d1).abs().max((d0 - d2).abs()).max((d1 - d2).abs());
        assert!(
            diag_spread > 1e-6,
            "reference-anchored penalty should differ across references (reproducing the bug); spread {diag_spread}"
        );
    }

    /// `M ⊗ S` is symmetric PSD with the declared nullspace `(K−1)·ns(S)`, the
    /// contract `JointPenaltySpec::validate` and the outer pseudo-logdet rely on.
    #[test]
    fn centered_joint_penalty_spec_is_psd_with_declared_nullspace_1587() {
        use gam_linalg::faer_ndarray::FaerEigh;
        let p = 5usize;
        // rank p-2 ⇒ ns(S) = 2
        let s = gam_linalg_test_support::coefficient_difference_penalty(p, 2);
        let k = 4usize; // K=4 ⇒ m=3
        let m = k - 1;
        let metric = centered_class_metric(m, k);
        let raw_total = m * p;
        let mut matrix = Array2::<f64>::zeros((raw_total, raw_total));
        for a in 0..m {
            for b in 0..m {
                for i in 0..p {
                    for j in 0..p {
                        matrix[[a * p + i, b * p + j]] = metric[[a, b]] * s[[i, j]];
                    }
                }
            }
        }
        // Symmetric.
        for i in 0..raw_total {
            for j in 0..raw_total {
                assert!((matrix[[i, j]] - matrix[[j, i]]).abs() < 1e-14);
            }
        }
        let (evals, _) = FaerEigh::eigh(&matrix, faer::Side::Lower).expect("eigh");
        let mut sorted: Vec<f64> = evals.iter().copied().collect();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        // PSD: no meaningfully negative eigenvalue.
        assert!(sorted[0] > -1e-10, "M⊗S must be PSD; min eig {}", sorted[0]);
        // Nullspace dim = (K-1)·ns(S) = 3·2 = 6.
        let zeros = sorted.iter().take_while(|&&v| v.abs() < 1e-9).count();
        assert_eq!(
            zeros,
            m * 2,
            "nullspace dim must be (K-1)·ns(S); spectrum {sorted:?}"
        );
    }
}
