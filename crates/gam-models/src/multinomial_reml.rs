//! The multinomial logit as a [`CustomFamily`]: `K − 1` coefficient blocks on one shared design.
//!
//! Class `K − 1` is the reference, `η_{K−1} ≡ 0`, which takes out the common shift that the softmax
//! does not see. The coefficients are stacked class after class, `β[a·P + i]`, as in
//! [`dense_block_xtwx`], and the information is
//!
//! ```text
//! H(β) = Σ_row W_row ⊗ x_row x_rowᵀ,     W_row = w (diag(p) − p pᵀ) on the active classes.
//! ```
//!
//! The logit is the canonical link, so observed and expected information agree row by row, and these
//! blocks serve the inner Newton step and the outer criterion alike.
//!
//! The blocks carry no penalty. The smoothing is in [`MultinomialFamily::class_penalty_specs`]: every
//! smooth has a strength of its own for every class. One strength for all smooths of a class would
//! over-smooth a rough one and under-smooth a smooth one (#561).

use crate::block_layout::block_count::validate_block_count;
use crate::custom_family::{
    AdditiveBlockJacobian, BlockEffectiveJacobian, BlockWorkingSet, CustomFamily,
    ExactNewtonJointGradientEvaluation, ExactNewtonJointHessianWorkspace, FamilyEvaluation,
    FamilyLinearizationState, GradientAccumulation, JeffreysRotatedFirstDerivative,
    JeffreysThirdInformationDerivative, ParameterBlockSpec, ParameterBlockState, PenaltyMatrix,
    build_joint_jeffreys_subspace,
};
use crate::vector_response::{
    MultinomialLogitLikelihood, validate_multinomial_simplex,
};
use gam_linalg::faer_ndarray::{fast_ab, fast_atb, fast_xt_diag_x};
use gam_linalg::matrix::{DenseDesignMatrix, DesignMatrix, SymmetricMatrix};
use gam_problem::penalty_matrix::kronecker_product;
use gam_problem::{HyperOperator, PseudoLogdetMode};
use gam_solve::estimate::reml::jeffreys_subspace::JointJeffreysPlan;
use gam_solve::pirls::dense_block_xtwx;
use gam_solve::seeding::commensurate_curvature_rho;
use ndarray::{Array1, Array2, Array3, ArrayView2};
use rayon::prelude::*;
use std::sync::Arc;

#[inline]
fn multinomial_stable_shift(eta: &[f64]) -> f64 {
    eta.iter().copied().fold(0.0_f64, f64::max)
}

/// The probabilities of the active logits `eta` and, in the last place, of the reference with its
/// logit zero.
///
/// Returns the largest logit `s`, the reference's zero included, and `log Σ_b e^{η_b − s}`. In these
/// a likelihood needs neither the difference of two large numbers nor a second pass of exponentials.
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

/// One row of the likelihood with its active logits.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MultinomialLogitRow<'row> {
    pub(crate) eta: &'row [f64],
    /// A point of the simplex over all classes, the reference last.
    pub(crate) response: &'row [f64],
    pub(crate) weight: f64,
}

impl MultinomialLogitRow<'_> {
    /// The row's negative log likelihood from what [`multinomial_logit_probabilities_into`] returned.
    /// The response sums to one, so
    ///
    /// ```text
    /// NLL / w = log Σ_b e^{η_b − s} − Σ_active y_a (η_a − s) + y_ref·s.
    /// ```
    ///
    /// The usual `s + log Σ_b e^{η_b − s} − yᵀη` loses `s − η_a` in a saturated row.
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

    /// The value and the gradient of the row's negative log likelihood.
    #[inline(always)]
    pub(crate) fn value_gradient_into(
        &self,
        probabilities: &mut [f64],
        gradient: &mut [f64],
    ) -> f64 {
        let active_classes = self.eta.len();
        assert_eq!(gradient.len(), active_classes);
        let (shift, log_centered_denominator) = multinomial_logit_probabilities_into(self.eta, probabilities);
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

/// `g = ⟨T, W⟩` of one row, for its Fisher block `W` and a table `T` that does not move, with the
/// derivatives of `g` in the row's predictors.
///
/// Only the symmetric part of `T` counts. With `s = diag T`, `t = Tp`, `q = pᵀTp` and `E` the mean
/// under `p`, `g = w (E[s] − q)`. The values about their means, `σ = s − E[s]` and `τ = t − q`, give
///
/// ```text
/// ∂_a g     = w p_a h_a,                        h_a  = σ_a − 2τ_a,
/// ∂_a ∂_b g = w (δ_ab p_a h_a + p_a p_b B_ab),  B_ab = 4(τ_a + τ_b) − σ_a − σ_b − 2(T_ab − q).
/// ```
///
/// Along a direction `u`, about its mean, a probability moves by `p_c u_c`. So `E[s]` moves by
/// `E[uσ]`, `t` by `T(p∘u)` and `q` by `2E[uτ]`, and the product rule gives the third derivative.
/// One row costs `O(K²)`; [`FisherDerivative`] writes a whole block for every pair of classes.
struct TracedFisher {
    active: usize,
    /// The symmetric part of `T`, row-major in the active classes.
    table: Vec<f64>,
    /// `t` with a zero for the reference, whose row of `T` is zero.
    image: Vec<f64>,
    /// `σ`, `τ` and `T_aa − q`, the reference last where it has an entry.
    diagonal: Vec<f64>,
    centred: Vec<f64>,
    own: Vec<f64>,
    /// `u` about its mean, and how `τ` moves along it.
    direction: Vec<f64>,
    moved: Vec<f64>,
}

/// `x_a − E[x]` under `p`, as a mean of differences: where one probability rounds to one, the
/// subtraction would lose the small complement it stands for.
fn about_its_mean(p: &[f64], x: impl Fn(usize) -> f64, a: usize) -> f64 {
    p.iter().enumerate().map(|(c, p)| p * (x(a) - x(c))).sum()
}

impl TracedFisher {
    fn new(active: usize) -> Self {
        let classes = || vec![0.0; active + 1];
        Self {
            active,
            table: vec![0.0; active * active],
            image: classes(),
            diagonal: classes(),
            centred: classes(),
            own: vec![0.0; active],
            direction: classes(),
            moved: vec![0.0; active],
        }
    }

    fn entry(&self, a: usize, b: usize) -> f64 {
        if a < self.active && b < self.active { self.table[a * self.active + b] } else { 0.0 }
    }

    /// Reads `T` at the probabilities `p`, the reference last.
    fn read(&mut self, p: &[f64], table: ArrayView2<'_, f64>) {
        let active = self.active;
        for a in 0..active {
            for b in 0..active {
                self.table[a * active + b] = 0.5 * (table[[a, b]] + table[[b, a]]);
            }
            self.image[a] = (0..active).map(|b| self.table[a * active + b] * p[b]).sum();
        }
        for a in 0..=active {
            self.diagonal[a] = about_its_mean(p, |c| self.entry(c, c), a);
            self.centred[a] = about_its_mean(p, |c| self.image[c], a);
            if a < active {
                self.own[a] = about_its_mean(p, |c| self.entry(a, c), a) + self.centred[a];
            }
        }
    }

    /// `h_a`.
    fn pull(&self, a: usize) -> f64 {
        self.diagonal[a] - 2.0 * self.centred[a]
    }

    /// `B_ab`.
    fn pair(&self, a: usize, b: usize) -> f64 {
        let apart = if a == b {
            self.own[a]
        } else {
            self.entry(a, b) - self.image[a] + self.centred[a]
        };
        4.0 * (self.centred[a] + self.centred[b])
            - (self.diagonal[a] + self.diagonal[b])
            - 2.0 * apart
    }

    /// `∂_a g / w`.
    fn slope(&self, p: &[f64], a: usize) -> f64 {
        p[a] * self.pull(a)
    }

    /// `∂_a ∂_b g / w`.
    fn curvature(&self, p: &[f64], a: usize, b: usize) -> f64 {
        let diagonal = if a == b { p[a] * self.pull(a) } else { 0.0 };
        diagonal + p[a] * p[b] * self.pair(a, b)
    }

    /// Adds `D_u ∂_a ∂_b g / w` to `out`, row-major. `along(c)` is asked only for active classes,
    /// since the predictor of the reference stays at zero.
    fn add_curvature_along(&mut self, p: &[f64], along: impl Fn(usize) -> f64, out: &mut [f64]) {
        let active = self.active;
        let along = |class: usize| if class < active { along(class) } else { 0.0 };
        for a in 0..=active {
            self.direction[a] = about_its_mean(p, &along, a);
        }
        let u = &self.direction;
        let mean = |of: &[f64]| (0..=active).map(|c| p[c] * u[c] * of[c]).sum::<f64>();
        // How `E[s]` and `q` move.
        let diagonal = mean(&self.diagonal);
        let form = 2.0 * mean(&self.centred);
        for (a, moved) in self.moved.iter_mut().enumerate() {
            let image: f64 = (0..active).map(|c| self.table[a * active + c] * p[c] * u[c]).sum();
            *moved = image - form;
        }
        for a in 0..active {
            let pull = -diagonal - 2.0 * self.moved[a];
            out[a * active + a] += p[a] * (u[a] * self.pull(a) + pull);
            for b in 0..=a {
                let pair = 4.0 * (self.moved[a] + self.moved[b]) + 2.0 * (diagonal + form);
                let moved = p[a] * p[b] * ((u[a] + u[b]) * self.pair(a, b) + pair);
                out[a * active + b] += moved;
                if a != b {
                    out[b * active + a] += moved;
                }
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

/// `I − J/K` on the active classes: the squared length of a class function about its mean, whichever
/// class is the reference (#1587).
pub(crate) fn centered_class_metric(m: usize, k: usize) -> Array2<f64> {
    let inv_k = 1.0 / k as f64;
    let mut metric = Array2::<f64>::from_elem((m, m), -inv_k);
    for a in 0..m {
        metric[[a, a]] += 1.0;
    }
    metric
}

/// Says which logit a class' block drives, so that the identifiability audit does not take the
/// `K − 1` copies of the shared design for aliases of each other (#363).
///
/// The family assembles everything from the design it holds, at that design's width, and never from
/// this callback. A block reduced to fewer columns would carry coefficients the family has no place
/// for, so the width is locked (#2744). Columns that the data leave open are the penalty's and the
/// prior's to bound.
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

/// The multinomial logit on one design, which all classes share. [`Self::new`] checks the shapes and
/// that every number is finite.
#[derive(Clone, Debug)]
pub struct MultinomialFamily {
    /// `(N, K)`, the reference last. Every row is a point of the simplex, one class or shares of
    /// several: only then are the residual and the Fisher block derivatives of `Σ_c y_c log p_c`.
    pub y_one_hot: Array2<f64>,
    /// One weight per row, finite and not negative.
    pub weights: Array1<f64>,
    /// `K ≥ 2`, the reference included.
    pub total_classes: usize,
    /// `X`, `(N, P)`.
    pub design: Arc<Array2<f64>>,
    /// One penalty per smooth on the `P` columns.
    pub penalties: Arc<Vec<PenaltyMatrix>>,
    /// With the weights of the rows.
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
    /// Where the search for each smoothing parameter starts, as `log λ`: one
    /// entry per joint spec, in the builders' term-major spec order, or all at
    /// zero. This is how a caller follows the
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

/// `X·F_a` for each class' block `F_a` of a stacked factor, one class under the other, `(M·N, rank)`.
fn projected_by_class(design: &Array2<f64>, factor: ArrayView2<'_, f64>, m: usize) -> Array2<f64> {
    let (n, p) = design.dim();
    let mut projected = Array2::<f64>::zeros((m * n, factor.ncols()));
    for class in 0..m {
        let block = factor.slice(ndarray::s![class * p..(class + 1) * p, ..]);
        projected
            .slice_mut(ndarray::s![class * n..(class + 1) * n, ..])
            .assign(&fast_ab(design, &block));
    }
    projected
}

/// `x_rᵀ A_cd x_r` for every row `x_r` and pair of classes, `(N, M, M)`.
pub(crate) fn row_forms(design: ArrayView2<'_, f64>, matrix: ArrayView2<'_, f64>, m: usize) -> Array3<f64> {
    let (n, p) = design.dim();
    let mut forms = Array3::<f64>::zeros((n, m, m));
    for c in 0..m {
        for d in 0..m {
            let block = matrix.slice(ndarray::s![c * p..(c + 1) * p, d * p..(d + 1) * p]);
            let images = fast_ab(&design, &block);
            for row in 0..n {
                forms[[row, c, d]] = images.row(row).dot(&design.row(row));
            }
        }
    }
    forms
}

/// The stacked coefficients `[a·P + i]` as a matrix with a column for each of `m` classes.
fn by_class(stacked: &Array1<f64>, m: usize) -> Array2<f64> {
    let p = stacked.len() / m;
    Array2::from_shape_fn((p, m), |(i, a)| stacked[a * p + i])
}

/// The columns of `by_class` one under the other: the inverse of [`by_class`].
pub(crate) fn stacked(by_class: &Array2<f64>) -> Array1<f64> {
    by_class.t().iter().copied().collect()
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

    /// Start the search for every smoothing parameter at `multiple` of the strength at which its
    /// penalty weighs as much as the rows do.
    ///
    /// Where all classes are equally likely, the information of the rows is
    /// `K⁻¹Σ_c γ_cᵀXᵀdiag(w)Xγ_c`, the form that the penalties `Σ_c λ_{t,c}γ_cᵀS_tγ_c` have
    /// ([`Self::class_penalty_specs`]). So that strength is `tr(Xᵀdiag(w)X)/(K·tr S_t)` over the
    /// columns that `S_t` reaches. The unit of a penalty does not move the start, nor does a weight
    /// in place of repeated rows (gam#4639).
    pub(crate) fn starting_in_balance(self, multiple: f64) -> Self {
        let squares = self.design.mapv(|x| x * x).t().dot(&self.weights);
        let classes = if self.total_classes == 2 { 1 } else { self.total_classes };
        let mut starts = Vec::with_capacity(self.penalties.len() * classes);
        for penalty in self.penalties.iter() {
            let diagonal = penalty.to_dense().into_diag();
            let reached = (0..diagonal.len()).filter(|&column| diagonal[column] > 0.0);
            let trace = self.total_classes as f64 * diagonal.sum();
            // A penalty that reaches no data has no balance, and any start serves it.
            let balance = commensurate_curvature_rho(squares.view(), reached, trace).unwrap_or(0.0);
            starts.extend(std::iter::repeat_n(balance + multiple.ln(), classes));
        }
        self.with_joint_initial_log_lambdas(starts)
    }

    /// Seed each smoothing parameter on its own, in the order of [`Self::class_penalty_specs`].
    pub(crate) fn with_joint_initial_log_lambdas(mut self, seeds: Vec<f64>) -> Self {
        self.joint_initial_log_lambdas = Some(seeds);
        self
    }

    /// One block per active class on the shared design, without a penalty: the smoothing is in
    /// [`Self::class_penalty_specs`]. A direction that the blocks share stays with the class
    /// farthest from the reference, whose priority is the highest.
    pub fn build_block_specs(&self) -> Vec<ParameterBlockSpec> {
        let m = self.active_classes();
        (0..m)
            .map(|a| {
                let priority = 100u8.saturating_add(u8::try_from(m - a).unwrap_or(u8::MAX));
                // The blocks have one design and are still no aliases: each drives a logit of its own,
                // so their joint Jacobian is `blkdiag(X, …, X)`. The callback says so.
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

    /// Refuses specs whose widths don't add up to the stacked coefficients: the caller's `β` would be
    /// read shifted. A caller without specs passes none.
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

    /// The smoothing penalties `λ_{t,c}·γ_cᵀS_tγ_c`, term by term and within a term class by class,
    /// on the class functions about their mean, `γ_c = β_c − (1/K)Σ_b β_b` with `β_{K−1} = 0`.
    ///
    /// A penalty on `β_c` itself would smooth the contrast with the reference, and the fit would
    /// depend on which class that is (#1587). Relabelling the classes permutes the pairs
    /// `(γ_c, λ_{t,c})` instead, and every class, the reference too, keeps a smoothness of its own
    /// (#1855). In stacked coordinates `γ_c = (r_cᵀ ⊗ I)β` with `r_c = e_c − 𝟙/K`, and `−𝟙/K` for
    /// the reference, so the penalty is `r_c r_cᵀ ⊗ S_t`.
    ///
    /// Two classes are equally far from their mean: their penalties are proportional and only the
    /// sum of the strengths would be identified, so they share one.
    pub fn class_penalty_specs(&self) -> Result<Vec<gam_problem::JointPenaltySpec>, String> {
        let (m, k) = (self.active_classes(), self.total_classes);
        let contrast = |c: usize| {
            let row = |b: usize| f64::from(b == c) - 1.0 / k as f64;
            Array2::from_shape_fn((m, m), |(a, b)| row(a) * row(b))
        };
        let classes: Vec<(String, Array2<f64>)> = if k == 2 {
            vec![(String::new(), centered_class_metric(m, k))]
        } else {
            (0..k).map(|c| (format!("_class_{c}"), contrast(c))).collect()
        };
        let count = self.penalties.len() * classes.len();
        if self.joint_initial_log_lambdas.as_ref().is_some_and(|seeds| seeds.len() != count) {
            return Err(format!("{count} smoothing parameters need as many starting values"));
        }
        let mut specs = Vec::with_capacity(count);
        for (t, penalty) in self.penalties.iter().enumerate() {
            let s_t = penalty.to_dense();
            // Measured by the validator's own rule: the constraints leave a smooth more null
            // directions than its structure says.
            let rank = measured_penalty_rank(&s_t)
                .map_err(|e| format!("multinomial penalty of term {t}: {e}"))?;
            for (class, contrast) in &classes {
                let (seeds, own) = (self.joint_initial_log_lambdas.as_ref(), specs.len());
                specs.push(gam_problem::JointPenaltySpec {
                    label: Some(format!("multinomial_term_{t}{class}")),
                    matrix: kronecker_product(contrast, &s_t),
                    initial_log_lambda: seeds.map_or(0.0, |s| s[own]),
                    nullspace_dim: self.beta_flat_dim() - rank,
                    // The penalties of one term are one term seen through its contrasts. What is to
                    // be reference-invariant per term is summed over this group (#2579).
                    group: Some(t),
                });
            }
        }
        Ok(specs)
    }

    /// The predictors of the blocks as one `(N, M)` matrix.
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

    /// The log-likelihood at the logits `eta`, every row's Fisher block and every row's score.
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

    /// How many observations the Jeffreys prior counts for on each row at a mode (see
    /// [`crate::multinomial_predictive`]): `h_i·K/(2(K − 1))`, with `h_i = tr(W_iH_i)` and `H_i` the
    /// form of the row's logits under the matrix that contracts the information's derivatives to the
    /// prior's gradient.
    pub(crate) fn jeffreys_row_weights(
        &self,
        specs: &[ParameterBlockSpec],
        block_states: &[ParameterBlockState],
    ) -> Result<Array1<f64>, String> {
        let mut leverage = Array1::<f64>::zeros(self.weights.len());
        let directions =
            build_joint_jeffreys_subspace(self, specs).map_err(|error| error.to_string())?;
        let Some(directions) = directions else {
            return Ok(leverage);
        };
        let eta = self.collect_eta_matrix(block_states)?;
        let (_, fisher, _) = self.evaluate_row_kernels(eta.view())?;
        let information = self.assemble_joint_hessian(&fisher)?;
        let prior = JointJeffreysPlan::prepare(information.view(), directions.view())?;
        let weight = prior.contracted_trace_weight();
        let forms = row_forms(self.design.view(), weight.view(), self.active_classes());
        for (row, total) in leverage.iter_mut().enumerate() {
            let of = |blocks: &Array3<f64>| blocks.index_axis(ndarray::Axis(0), row).to_owned();
            *total = (of(&fisher) * of(&forms)).sum();
        }
        Ok(leverage * (0.5 * self.total_classes as f64 / self.active_classes() as f64))
    }

    /// Every class' own gradient of `−log L` and its own diagonal block of the Hessian. The blocks
    /// between classes are in [`Self::exact_newton_joint_hessian`].
    fn assemble_block_diagonal_working_sets(
        &self,
        fisher: &Array3<f64>,
        grad_eta_logl: &Array2<f64>,
    ) -> Vec<BlockWorkingSet> {
        let gradients = -fast_atb(self.design.as_ref(), grad_eta_logl);
        let set = |a: usize| {
            let weights = fisher.slice(ndarray::s![.., a, a]);
            BlockWorkingSet::ExactNewton {
                gradient: gradients.column(a).to_owned(),
                hessian: SymmetricMatrix::Dense(fast_xt_diag_x(self.design.as_ref(), &weights)),
            }
        };
        (0..self.active_classes()).map(set).collect()
    }

    /// The Hessian of `−log L` over the stacked coefficients.
    fn assemble_joint_hessian(&self, fisher: &Array3<f64>) -> Result<Array2<f64>, String> {
        dense_block_xtwx(self.design.view(), fisher.view(), None)
            .map_err(|e| format!("MultinomialFamily joint Hessian assembly: {e}"))
    }

    /// The gradient `Xᵀ(y − p)` of `log L` over the stacked coefficients.
    fn assemble_joint_gradient(&self, grad_eta_logl: &Array2<f64>) -> Array1<f64> {
        stacked(&fast_atb(self.design.as_ref(), grad_eta_logl))
    }

    /// The joint log-likelihood at the logits `eta`, its gradient, and the size of what the gradient
    /// sums (#2976): each coordinate adds `N` products `X_{row,i}·w_row(y − p)_{row,a}`, whose
    /// absolute values are summed beside it.
    fn gradient_pass(&self, eta: ArrayView2<'_, f64>) -> Result<MultinomialGradientPass, String> {
        let (log_likelihood, residual) = self
            .likelihood
            .value_gradient(eta, self.y_one_hot.view())
            .map_err(|error| error.to_string())?;
        let sizes = fast_atb(&self.design.mapv(f64::abs), &residual.mapv(f64::abs));
        Ok(MultinomialGradientPass {
            log_likelihood,
            gradient: self.assemble_joint_gradient(&residual),
            accumulation: GradientAccumulation {
                accumulation_depth: eta.nrows(),
                absolute_sums: stacked(&sizes),
            },
        })
    }

    /// How the logits move along a direction of the stacked coefficients, `(N, M)`.
    fn d_eta_from_d_beta(&self, d_beta_flat: &Array1<f64>) -> Result<Array2<f64>, String> {
        let p = self.design.ncols();
        let m = self.active_classes();
        if d_beta_flat.len() != m * p {
            return Err(format!(
                "MultinomialFamily direction length {} != (K-1)·P = {}",
                d_beta_flat.len(),
                m * p
            ));
        }
        Ok(fast_ab(self.design.as_ref(), &by_class(d_beta_flat, m)))
    }

    /// `(N, K)`, the reference last.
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
        projection: Arc<gam_runtime::resource::RayonSafeOnce<Arc<MultinomialClassProjection>>>,
    ) -> Result<MultinomialDirectionalHyperOperator, String> {
        Ok(MultinomialDirectionalHyperOperator {
            design: Arc::clone(&self.design),
            jet: self.fisher_derivative_rows(probabilities, along)?,
            projection,
        })
    }

    /// `{∂_a ⟨T, W⟩}`, `(N, M)`, and `{∂_a ∂_b ⟨T, W⟩}`, `(N, M, M)`, for the Fisher block `W` of
    /// every row and its predictors `a`, `b`. `T` is the row's `M × M` block in `tables`.
    fn traced_fisher_derivatives(
        &self,
        probabilities: &Array2<f64>,
        tables: &Array3<f64>,
    ) -> (Array2<f64>, Array3<f64>) {
        self.each_traced_row(probabilities, |traced, row, p, slope, curvature| {
            traced.read(p, tables.index_axis(ndarray::Axis(0), row));
            let m = slope.len();
            for a in 0..m {
                slope[a] = traced.slope(p, a);
                for b in 0..m {
                    curvature[a * m + b] = traced.curvature(p, a, b);
                }
            }
        })
    }

    /// `{Σ_e ∂_e ∂_a ⟨T_e, W⟩}` and `{Σ_e ∂_e ∂_a ∂_b ⟨T_e, W⟩}`: one table per class, which meets
    /// the derivative along that class' predictor.
    fn moved_traced_fisher_derivatives(
        &self,
        probabilities: &Array2<f64>,
        tables: &[Array3<f64>],
    ) -> (Array2<f64>, Array3<f64>) {
        self.each_traced_row(probabilities, |traced, row, p, slope, curvature| {
            for (moving, table) in tables.iter().enumerate() {
                traced.read(p, table.index_axis(ndarray::Axis(0), row));
                for (a, slope) in slope.iter_mut().enumerate() {
                    *slope += traced.curvature(p, moving, a);
                }
                traced.add_curvature_along(p, |class| f64::from(class == moving), curvature);
            }
        })
    }

    /// `write(kernel, row, p, slope, curvature)` for every row with weight, which then multiplies
    /// what was written into the zeros.
    fn each_traced_row(
        &self,
        probabilities: &Array2<f64>,
        write: impl Fn(&mut TracedFisher, usize, &[f64], &mut [f64], &mut [f64]) + Sync,
    ) -> (Array2<f64>, Array3<f64>) {
        let (n, m) = (self.weights.len(), self.active_classes());
        let mut slope = Array2::<f64>::zeros((n, m));
        let mut curvature = Array3::<f64>::zeros((n, m, m));
        let p = probabilities.as_slice().expect("the probabilities are contiguous");
        let slopes = slope.as_slice_mut().expect("contiguous").par_chunks_mut(m);
        let curvatures = curvature.as_slice_mut().expect("contiguous").par_chunks_mut(m * m);
        slopes.zip(curvatures).zip(p.par_chunks(m + 1)).enumerate().for_each_init(
            || TracedFisher::new(m),
            |traced, (row, ((slope, curvature), p))| {
                let weight = self.weights[row];
                if weight != 0.0 {
                    write(traced, row, p, slope, curvature);
                    slope.iter_mut().chain(curvature).for_each(|value| *value *= weight);
                }
            },
        );
        (slope, curvature)
    }

    /// The row derivatives of [`Self::traced_fisher_derivatives`] over the coefficients: the
    /// first as a gradient, the second for every pair of the columns of `directions`.
    fn over_coefficients(
        &self,
        (slope, curvature): (Array2<f64>, Array3<f64>),
        directions: &Array2<f64>,
    ) -> (Array1<f64>, Array2<f64>) {
        let (n, m) = (self.weights.len(), self.active_classes());
        let moved = projected_by_class(self.design.as_ref(), directions.view(), m);
        let mut turned = Array2::<f64>::zeros(moved.dim());
        for (at, mut target) in turned.outer_iter_mut().enumerate() {
            let (class, row) = (at / n, at % n);
            for other in 0..m {
                target.scaled_add(curvature[[row, class, other]], &moved.row(other * n + row));
            }
        }
        (stacked(&fast_atb(self.design.as_ref(), &slope)), fast_atb(&moved, &turned))
    }

    /// `∇²_β tr(A·H(β))` for a fixed weight `A` over the coefficients.
    ///
    /// Asking for each pair `tr(A·D²H[e_u, e_v])` would build a dense matrix for every one of
    /// them. The rows give the same in one Gram:
    ///
    /// ```text
    /// H_cd = Σ_r W_r[c,d] x_r x_rᵀ,   C_r[c,d] = x_rᵀ A_cd x_r,   tr(A H) = Σ_r ⟨C_r, W_r⟩,
    /// ∇²_β tr(A H) = X_blockᵀ {∇²_η ⟨C_r, W_r⟩} X_block.
    /// ```
    fn contracted_fisher_trace_hessian(
        &self,
        eta: ArrayView2<'_, f64>,
        trace_weight: &Array2<f64>,
    ) -> Result<Array2<f64>, String> {
        let forms = self.trace_forms(trace_weight)?;
        let (_, curvature) = self.traced_fisher_derivatives(&self.row_probabilities(eta), &forms);
        self.over_classes(&curvature)
    }

    /// `C_r[c, d]` of [`Self::contracted_fisher_trace_hessian`].
    fn trace_forms(&self, trace_weight: &Array2<f64>) -> Result<Array3<f64>, String> {
        let dim = self.beta_flat_dim();
        if trace_weight.dim() != (dim, dim) || trace_weight.iter().any(|value| !value.is_finite()) {
            return Err(format!(
                "a multinomial trace weight must be {dim}x{dim} and finite, got shape {:?}",
                trace_weight.dim()
            ));
        }
        Ok(row_forms(self.design.view(), trace_weight.view(), self.active_classes()))
    }

    /// `X_blockᵀ {R_r} X_block` for one `M × M` block `R_r` per row.
    fn over_classes(&self, rows: &Array3<f64>) -> Result<Array2<f64>, String> {
        dense_block_xtwx(self.design.view(), rows.view(), None)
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
    /// so no `(M·P) × (M·P)` axis matrix is formed (#1082). The kernel is symmetric in the classes
    /// and the sum over them in `r × r`, so the upper triangle is formed: per moving class
    /// `O(n·M·r·(M + r))` row work and one `P × n × r(r+1)/2` product.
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
        let projected = projected_by_class(self.design.as_ref(), basis, m);
        let moves = self.predictor_moves(along)?;
        let pairs = move || (0..r).flat_map(move |s| (s..r).map(move |t| (s, t)));
        let mut rows = Array2::<f64>::zeros((dim, r * r));
        let mut weighted = Array2::<f64>::zeros((n, pairs().count()));
        for moving_class in 0..m {
            weighted.outer_iter_mut().into_par_iter().enumerate().for_each_init(
                || {
                    let derivative = FisherDerivative::new(m, along.len() + 1);
                    (derivative, vec![0.0_f64; m * m], Array1::<f64>::zeros(r))
                },
                |(derivative, kernel, turned), (row, mut output)| {
                    output.fill(0.0);
                    if self.weights[row] == 0.0 {
                        return;
                    }
                    derivative.write(
                        self.weights[row],
                        |class| probabilities[[row, class]],
                        |class, d| match moves.get(d) {
                            Some(direction) => direction[[row, class]],
                            None => f64::from(class == moving_class),
                        },
                        kernel,
                    );
                    for c in 0..m {
                        turned.fill(0.0);
                        for d in 0..m {
                            turned.scaled_add(kernel[c * m + d], &projected.row(d * n + row));
                        }
                        let own = projected.row(c * n + row);
                        for (entry, (s, t)) in output.iter_mut().zip(pairs()) {
                            *entry += own[s] * turned[t];
                        }
                    }
                },
            );
            let moments = fast_atb(self.design.as_ref(), &weighted);
            for (column, upper) in moments.outer_iter().enumerate() {
                let mut axis = rows.row_mut(moving_class * p + column);
                for (&entry, (s, t)) in upper.iter().zip(pairs()) {
                    axis[s * r + t] = entry;
                    axis[t * r + s] = entry;
                }
            }
        }
        Ok(rows)
    }

    /// `y_one_hot` is `(N, total_classes)`, and every penalty covers all columns of `design`.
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

    /// Each axis `(e, column)` moves the predictor of class `e` by `X[row, column]`, so its weight
    /// `W` enters row by row through `T_e[c, d] = Z_c[row]ᵀ (Σ_column X[row, column]·W) Z_d[row]`
    /// with `Z_c = X U_c`, and every trace through these `N·M³` numbers.
    fn traced_axis_derivatives(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        basis: ArrayView2<'_, f64>,
        weights: &Array2<f64>,
        directions: &Array2<f64>,
    ) -> Result<Option<(Array1<f64>, Array2<f64>)>, String> {
        self.check_spec_coefficient_width(specs, "traced information derivatives")?;
        let (n, p) = self.design.dim();
        let (m, dim, r) = (self.active_classes(), self.beta_flat_dim(), basis.ncols());
        if basis.nrows() != dim || weights.dim() != (dim, r * r) || directions.nrows() != dim {
            return Err(format!(
                "traced information derivatives: a basis of shape {:?}, weights of shape {:?} and \
                 directions of shape {:?} for {dim} coefficients",
                basis.dim(),
                weights.dim(),
                directions.dim()
            ));
        }
        let projected = projected_by_class(self.design.as_ref(), basis, m);
        let tables: Vec<Array3<f64>> = (0..m)
            .map(|moving| {
                let own = weights.slice(ndarray::s![moving * p..(moving + 1) * p, ..]);
                let summed = fast_ab(self.design.as_ref(), &own);
                let mut table = Array3::<f64>::zeros((n, m, m));
                table.axis_iter_mut(ndarray::Axis(0)).into_par_iter().enumerate().for_each(
                    |(row, mut block)| {
                        let weight = summed.row(row);
                        let weight =
                            weight.to_shape((r, r)).expect("an axis weight is one r x r block");
                        for d in 0..m {
                            let turned = weight.dot(&projected.row(d * n + row));
                            for c in 0..m {
                                block[[c, d]] = projected.row(c * n + row).dot(&turned);
                            }
                        }
                    },
                );
                table
            })
            .collect();
        let eta = self.collect_eta_matrix(block_states)?;
        let probabilities = self.row_probabilities(eta.view());
        let rows = self.moved_traced_fisher_derivatives(&probabilities, &tables);
        Ok(Some(self.over_coefficients(rows, directions)))
    }

    fn contracted_trace_hessian_directional(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: &Array2<f64>,
        u: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.check_spec_coefficient_width(specs, "moved contracted trace Hessian")?;
        let eta = self.collect_eta_matrix(block_states)?;
        let forms = self.trace_forms(weight)?;
        let moves = self.d_eta_from_d_beta(u)?;
        let probabilities = self.row_probabilities(eta.view());
        let (_, curvature) =
            self.each_traced_row(&probabilities, |traced, row, p, _, curvature| {
                traced.read(p, forms.index_axis(ndarray::Axis(0), row));
                traced.add_curvature_along(p, |class| moves[[row, class]], curvature);
            });
        self.over_classes(&curvature).map(Some)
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
    fn observation_count(&self, _: &[ParameterBlockSpec]) -> f64 {
        self.weights.sum()
    }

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
        self.class_penalty_specs()
    }

    /// The penalties are `r_c r_cᵀ ⊗ S_t`, and `Σ_c r_c r_cᵀ` is [`centered_class_metric`]. That is
    /// positive definite, so `M ⊗ Σ_t S_t` has the kernel of every positive combination of them. It
    /// is built from the terms: the specs hold `K·T` dense matrices over all coefficients (#2612).
    fn jeffreys_span_aggregate_penalty(&self) -> Result<Option<Array2<f64>>, String> {
        if self.penalties.is_empty() {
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
        // The reference class has taken the softmax' free direction out, and the inner solve ends only
        // at a strict mode, so the exact determinant exists there. A floor under the spectrum would
        // give a saddle a criterion of its own.
        PseudoLogdetMode::PositiveDefinite
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let eta = self.collect_eta_matrix(block_states)?;
        let (log_lik, fisher, grad_eta_logl) = self.evaluate_row_kernels(eta.view())?;
        let working_sets = self.assemble_block_diagonal_working_sets(&fisher, &grad_eta_logl);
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
            projection: Arc::new(gam_runtime::resource::RayonSafeOnce::new()),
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

/// The family at one point `β`, from which the outer derivatives read the Hessian and its own.
struct MultinomialHessianWorkspace {
    family: MultinomialFamily,
    block_states: Vec<ParameterBlockState>,
    /// The likelihood reads the logits: a probability in the tail can round to zero.
    eta: Array2<f64>,
    /// `(N, K)`. The Fisher blocks and their derivatives read nothing else.
    probs: Array2<f64>,
    /// The outer traces ask every directional operator for the same factor, so they share it.
    projection: Arc<gam_runtime::resource::RayonSafeOnce<Arc<MultinomialClassProjection>>>,
    /// One pass forms all three, so the accumulation is that of the gradient the solve read.
    gradient_pass: gam_runtime::resource::RayonSafeOnce<Result<MultinomialGradientPass, String>>,
}

/// The log-likelihood, its gradient and the sizes of what the gradient sums (#2976).
struct MultinomialGradientPass {
    log_likelihood: f64,
    gradient: Array1<f64>,
    accumulation: GradientAccumulation,
}

impl MultinomialHessianWorkspace {
    fn gradient_pass(&self) -> Result<&MultinomialGradientPass, String> {
        self.gradient_pass
            .get_or_compute(|| self.family.gradient_pass(self.eta.view()))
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
        // The outer Hessian's correction asks for one of these per pair of smoothing parameters;
        // the trait's default assembles a dense matrix over all rows for each (#1082).
        self.family
            .information_derivative_operator(
                self.probs.view(),
                &[d_beta_flat],
                Arc::clone(&self.projection),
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
        self.family
            .information_derivative_operator(
                self.probs.view(),
                &[d_beta_u, d_beta_v],
                Arc::clone(&self.projection),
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

    fn projected_second_correction_traces(
        &self,
        factor: &Array2<f64>,
        second_modes: &Array2<f64>,
        directions: &Array2<f64>,
        pairs: &[(usize, usize)],
    ) -> Result<Option<Array1<f64>>, String> {
        let family = &self.family;
        let new = || {
            Arc::new(MultinomialClassProjection::new(&family.design, factor, family.active_classes()))
        };
        let kept = self.projection.get_or_compute(new);
        let own = if kept.is_of(factor) { Arc::clone(kept) } else { new() };
        let rows = family.traced_fisher_derivatives(&self.probs, &own.row_products);
        let (slope, curvature) = family.over_coefficients(rows, directions);
        let trace = |(mode, &pair): (ndarray::ArrayView1<'_, f64>, &(usize, usize))| {
            slope.dot(&mode) + curvature[pair]
        };
        Ok(Some(second_modes.columns().into_iter().zip(pairs).map(trace).collect()))
    }
}

/// A factor `F` carried to the rows of the design, which is all that the traces and projections of
/// one outer evaluation read of it. They ask for one factor along every direction and every pair of
/// directions, so the workspace keeps it.
struct MultinomialClassProjection {
    /// Kept itself and not as a hash: another factor must never be taken for it.
    factor: Array2<f64>,
    /// `X·F_a`, the classes one under the other, `(M·N, rank)`.
    projected: Array2<f64>,
    /// `⟨(X·F_a)[row], (X·F_b)[row]⟩`, `(N, M, M)`.
    row_products: Array3<f64>,
}

impl MultinomialClassProjection {
    fn new(design: &Array2<f64>, factor: &Array2<f64>, m: usize) -> Self {
        let n = design.nrows();
        let projected = projected_by_class(design, factor.view(), m);
        let mut row_products = Array3::<f64>::zeros((n, m, m));
        row_products.axis_iter_mut(ndarray::Axis(0)).into_par_iter().enumerate().for_each(
            |(row, mut products)| {
                for a in 0..m {
                    for b in 0..=a {
                        let product = projected.row(a * n + row).dot(&projected.row(b * n + row));
                        products[[a, b]] = product;
                        products[[b, a]] = product;
                    }
                }
            },
        );
        Self { factor: factor.clone(), projected, row_products }
    }

    fn is_of(&self, factor: &Array2<f64>) -> bool {
        self.factor.dim() == factor.dim()
            && self.factor.iter().zip(factor).all(|(own, other)| own.to_bits() == other.to_bits())
    }
}

/// A derivative of the joint information along one or two directions, without its matrix (#932):
///
/// ```text
///     B[(a,i),(b,j)] = Σ_row J[row,a,b] · X[row,i] · X[row,j]
/// ```
///
/// with `J` the derivative of each row's Fisher block. A projection contracts `J` with the rows of
/// `X·F` and never forms the `(M·P)²` matrix. `is_implicit()` is `false`, so the outer kernel takes
/// the exact traces and never the stochastic ones.
struct MultinomialDirectionalHyperOperator {
    design: Arc<Array2<f64>>,
    /// `J`, `(N, M, M)`, symmetric in the classes.
    jet: Array3<f64>,
    /// Of the workspace. `RayonSafeOnce` computes outside its publication lock, so the products
    /// inside it cannot deadlock a parallel batch of operators.
    projection: Arc<gam_runtime::resource::RayonSafeOnce<Arc<MultinomialClassProjection>>>,
}

impl MultinomialDirectionalHyperOperator {
    fn classes(&self) -> usize {
        self.jet.dim().1
    }

    fn projection(&self, factor: &Array2<f64>) -> Arc<MultinomialClassProjection> {
        assert_eq!(factor.nrows(), self.dim());
        let new = || Arc::new(MultinomialClassProjection::new(&self.design, factor, self.classes()));
        let kept = self.projection.get_or_compute(new);
        if kept.is_of(factor) { Arc::clone(kept) } else { new() }
    }
}

impl HyperOperator for MultinomialDirectionalHyperOperator {
    fn dim(&self) -> usize {
        self.classes() * self.design.ncols()
    }

    fn as_any(&self) -> &(dyn std::any::Any + 'static) {
        self
    }

    fn is_implicit(&self) -> bool {
        false
    }

    fn mul_vec(&self, v: &Array1<f64>) -> Array1<f64> {
        assert_eq!(v.len(), self.dim());
        let along = fast_ab(self.design.as_ref(), &by_class(v, self.classes()));
        let turned = Array2::from_shape_fn(along.dim(), |(row, a)| {
            self.jet.slice(ndarray::s![row, a, ..]).dot(&along.row(row))
        });
        stacked(&fast_atb(self.design.as_ref(), &turned))
    }

    /// `FᵀBF = Σ_a (XF_a)ᵀ Σ_b diag(J_ab)(XF_b)`.
    fn projected_matrix(&self, factor: &Array2<f64>) -> Array2<f64> {
        let (n, m) = (self.design.nrows(), self.classes());
        let projected = &self.projection(factor).projected;
        let mut turned = Array2::<f64>::zeros(projected.dim());
        turned.axis_iter_mut(ndarray::Axis(0)).into_par_iter().enumerate().for_each(
            |(at, mut target)| {
                let (class, row) = (at / n, at % n);
                for other in 0..m {
                    let weight = self.jet[[row, class, other]];
                    target.scaled_add(weight, &projected.row(other * n + row));
                }
            },
        );
        fast_atb(projected, &turned)
    }

    /// `tr(FᵀBF) = Σ_row Σ_ab J[row,a,b]·⟨(XF_a)[row], (XF_b)[row]⟩`. The products are those of the
    /// factor alone, so a direction costs `O(N·M²)`, whatever the rank of the factor is.
    fn trace_projected_factor(&self, factor: &Array2<f64>) -> f64 {
        let projection = self.projection(factor);
        self.jet.iter().zip(&projection.row_products).map(|(weight, of)| weight * of).sum()
    }

    fn to_dense(&self) -> Array2<f64> {
        dense_block_xtwx(self.design.view(), self.jet.view(), None)
            .expect("a finite jet of the shape of its design")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::custom_family::{BlockwiseFitOptions, fit_custom_family_fixed_log_lambdas};
    use gam_linalg::roundoff::accumulation_growth;
    use gam_math::jet_scalar::{JetField, JetScalar};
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

    /// The row's negative log likelihood over any scalar. The jets of this one expression are what the
    /// family's own gradient, Fisher block and derivatives are held against.
    impl MultinomialLogitRow<'_> {
        fn negative_log_likelihood<S: JetField>(&self, primaries: &[S], constant: impl Fn(f64) -> S) -> S {
            assert_eq!(primaries.len(), self.eta.len());
            if self.weight == 0.0 {
                return constant(0.0);
            }
            let shift = multinomial_stable_shift(self.eta);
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
    }

    impl<const M: usize> gam_math::jet_tower::RowProgram<M> for MultinomialLogitRow<'_> {
        fn n_rows(&self) -> usize {
            1
        }

        fn primaries(&self, row: usize) -> Result<[f64; M], String> {
            assert_eq!(row, 0);
            self.eta.try_into().map_err(|_| format!("{} logits are not {M}", self.eta.len()))
        }

        fn eval<S: JetScalar<M>>(&self, row: usize, p: &[S; M]) -> Result<S, String> {
            assert_eq!(row, 0);
            Ok(self.negative_log_likelihood(p, S::constant))
        }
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
        let program = MultinomialLogitRow { eta: &eta, response, weight };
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
            assert_eq!(specs.len(), if k == 2 { terms } else { terms * k });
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
                // The kept rows belong to `factor`; another factor gets its own.
                let traces = [&factor * -2.0, factor.clone()].map(|f| free.trace_projected_factor(&f));
                assert_eq!(traces[0], 4.0 * traces[1]);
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
            let third = batch.unwrap().unwrap();
            near("the third derivatives in the basis", &third, &rotated(&of_second));

            // What an outer Hessian reads: the second and third derivatives against one weight per
            // axis, and the information's first and second against one factor.
            let weights = Array2::from_shape_fn((dim, rank * rank), |(a, at)| {
                let (s, t) = (at / rank, at % rank);
                ((1 + a + 2 * s.max(t) + 5 * s.min(t)) as f64 * 0.37).sin()
            });
            let directions = ndarray::stack(Axis(1), &[u.view(), v.view()]).unwrap();
            let (slope, curvature) = family
                .traced_axis_derivatives(&states, &specs, basis.view(), &weights, &directions)
                .unwrap()
                .unwrap();
            let of_u = (&weights * &rotated(&of_first)).sum();
            let close = |what: &str, found: f64, expected: f64| {
                assert!(
                    (found - expected).abs() <= 1.0e-5 * (1.0 + expected.abs()),
                    "{what} at scale {scale}: {found} against {expected}"
                );
            };
            close("the traced second derivatives", slope.dot(&u), of_u);
            close("the traced third derivatives", curvature[[0, 1]], (&weights * &third).sum());
            let kernel = weights.row(0);
            let kernel = kernel.to_shape((rank, rank)).unwrap();
            let moved = family
                .contracted_trace_hessian_directional(
                    &states,
                    &specs,
                    &basis.dot(&kernel).dot(&basis.t()),
                    &u,
                )
                .unwrap()
                .expect("the family contracts its third derivative")
                .dot(&v);
            for (found, expected) in moved.iter().zip(third.dot(&weights.row(0))) {
                close("the third derivatives against one weight", *found, expected);
            }
            let workspace = family
                .exact_newton_joint_hessian_workspace(&states, &specs)
                .unwrap()
                .expect("the family has a workspace");
            let modes = ndarray::stack(Axis(1), &[v.view()]).unwrap();
            let traces = workspace
                .projected_second_correction_traces(&basis, &modes, &directions, &[(1, 0)])
                .unwrap()
                .expect("the family contracts its rows");
            let of = |drift: Array2<f64>| (&basis * &drift.dot(&basis)).sum();
            let expected = of(first(&states, &v)) + of(second(&states, &v));
            close("the likelihood's traces", traces[0], expected);
        }
    }

    /// Where groups have their own parameters and the data say little, the prior is half an
    /// observation of every class in every group, whatever the number of its rows, their weights and
    /// the probabilities are. Where the data say enough it is none.
    #[test]
    fn the_prior_is_half_an_observation_of_each_class_of_a_group() {
        let group = |row: usize| [0, 0, 1, 0, 2, 0, 0, 1][row % 8];
        let design = Array2::from_shape_fn((40, 3), |(row, j)| {
            f64::from(u8::from(j == 0 || group(row) == j))
        });
        let design = Arc::new(design);
        for (weight, expected, tolerance) in [(1e-2, 2.0, 0.05), (1e4, 0.0, 1e-9)] {
            let family = MultinomialFamily::new(
                one_hot(40, 4, |row| row % 4),
                Array1::from_shape_fn(40, |row| weight * (0.5 + (row % 3) as f64)),
                4,
                Arc::clone(&design),
                Arc::new(Vec::new()),
            )
            .expect("a valid family");
            let states = states_at(&family, &sample_betas(&family, 1.0));
            let counts = family
                .jeffreys_row_weights(&family.build_block_specs(), &states)
                .expect("an informed design");
            for of in 0..3 {
                let own = (0..40).filter(|&row| group(row) == of);
                let total: f64 = own.map(|row| counts[row]).sum();
                assert!(
                    (total - expected).abs() <= tolerance,
                    "group {of} of weight {weight} has {total} observations"
                );
            }
        }
    }

    /// Classes that a threshold separates leave the likelihood without a maximum. There the prior is
    /// finite, bends upward along the least determined direction, and costs more than the likelihood
    /// gains when the slope doubles, so the mode is finite (#753).
    #[test]
    fn the_prior_bounds_a_separated_fit() {
        use gam_linalg::faer_ndarray::FaerEigh;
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
