//! What the closed-form Gaussian anchor costs against the estimated law, measured on the rows of a
//! converged fit (gam#2926).

use super::*;
use crate::fit_orchestration::FitFailure;

/// The closed form's anchoring choice at a converged fit (gam#2926): whichever of
/// the closed form and the estimated law's own anchor is expected to be the more
/// accurate on the rows of the fit.
///
/// Per anchor `i`, the residual `r_i = Σ_k w_k Φ(a_cf,i + h_k) − π_i` under the
/// estimated law `Ĝ`, at the closed-form intercept, is `bias_i + ε_i`. `bias_i` is
/// the closed form's probability error under the true law `G`, and
/// `ε_i = (E_Ĝ − E_G)[Φ(a_cf,i + h)]` is `Ĝ`'s sampling error, with variance
/// `se_i² = Var_Ĝ(Φ(a_cf,i + h))/n_eff`. The estimated law's own anchor errs by
/// about `−(E_Ĝ − E_G)[Φ(a_emp,i + h)]`, whose variance is `se_i²` to first order,
/// so the closed form's excess risk on the anchor is `bias_i² − se_i²`. Because
/// `E[r_i²] = bias_i² + se_i²`, `r_i² − 2·se_i²` estimates it without bias, whatever
/// the correlation between anchors that share `Ĝ`. Weighted by the log-loss
/// curvature, `KL ≈ Δp²/(2π(1−π))`, and summed over the fit:
///
/// ```text
/// D̂ = Σ_i w_i (r_i² − 2·se_i²) / (π_i(1−π_i))
/// ```
///
/// `D̂` is recorded, but the decision is not its sign. On an exactly Gaussian score
/// `bias = 0`, so the residuals are `Ĝ`'s sampling error alone, `r ~ N(0, Σ)`, and
/// `T = Σ_i c_i r_i²` (`c_i = w_i/(π_i(1−π_i))`, `T` the residual energy) is the
/// weighted chi-square `Σ_k λ_k χ²_1` over the eigenvalues `λ_k` of `C^{1/2} Σ C^{1/2}`.
/// Anchors that share `Ĝ` share its error, and on one law of `M` atoms
/// `Σ_ij = Σ_m w_m (p_im − p̄_i)(p_jm − p̄_j)/n_eff`, so the `λ_k` are those of the
/// `M × M` Gram `Σ_i c_i a_i a_iᵀ`, `a_im = √(w_m/n_eff)·(p_im − p̄_i)`
/// (`AnchorNoiseGram`). Their sum is the noise energy. One mode carries most of
/// it, so the sign of `D̂ = T − 2 Σ_k λ_k` would fire on about `P(χ²_1 > 2) ≈ 16%` of exact
/// Gaussian fits. The closed form is kept unless `T` exceeds the null law's
/// upper [`CLOSED_FORM_CERTIFICATE_ALPHA`] quantile, read from the null tail and its
/// derived error bound ([`crate::probability::signed_weighted_chi_square_sf`]), that
/// is unless its anchoring error is resolved above the estimated law's own sampling
/// error at this `n`. The design false-fire rate is that level at every `n`, and the
/// fire is where the data show the closed form's error.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClosedFormAnchorResidual {
    /// `D̂`.
    pub excess_kl: f64,
    /// `Σ_i w_i r_i² / (π_i(1−π_i))`.
    pub residual_energy: f64,
    /// `Σ_i w_i se_i² / (π_i(1−π_i))`.
    pub noise_energy: f64,
    /// Kish effective size of the scores the estimated law was compressed from.
    pub effective_n: f64,
    /// Anchors measured: positive prior weight and `π(1−π) > 0`.
    pub anchors: usize,
    /// Nodes of the estimated law.
    pub nodes: usize,
    /// `P(Σ_k λ_k χ²_1 > residual_energy)`: the residual energy's upper tail under
    /// an exactly Gaussian score, `0` below the subnormal range.
    pub null_p_value: f64,
    /// The relative error bound on `null_p_value`
    /// ([`crate::probability::TailProbability::relative_error`]); `1` where the tail
    /// is not resolved, as below the subnormal range.
    pub null_p_value_relative_error: f64,
    /// `(Σλ)²/Σλ²`, the null law's effective number of modes.
    pub null_modes: f64,
    /// The decision, `closed_form_kept_by_null_tail`: the closed form was kept.
    pub closed_form_chosen: bool,
}

/// The closed-form certificate's design false-fire rate (gam#2926): the probability
/// that the certificate prefers the estimated law on an exactly Gaussian score. A
/// stated policy, not a tuning knob, at the adequacy screen's level
/// `AUTO_Z_NORMAL_SCREEN_ALPHA`.
pub const CLOSED_FORM_CERTIFICATE_ALPHA: f64 = AUTO_Z_NORMAL_SCREEN_ALPHA;

/// Whether the closed-form certificate keeps the closed form (gam#2926), from the
/// null tail `tail = P(Q > statistic)` of `Q = Σ_k λ_k χ²_1`, whose mean is
/// `mean = Σλ` and variance `variance = 2Σλ²`, or `None` where no bound decides it.
///
/// A resolved tail (`relative_error = ε < 1`) puts `P` in `[p/(1 + ε), p/(1 − ε)]`.
/// The closed form is kept when all of it is at least
/// [`CLOSED_FORM_CERTIFICATE_ALPHA`], and the certificate fires when all of it is
/// below. An unresolved tail says only `0 ≤ P ≤ 1`. That happens below the
/// subnormal range, far beyond the rate, and there Cantelli's inequality
/// `P(Q − μ ≥ s) ≤ σ²/(σ² + s²)` decides it when its bound is below the rate.
/// Everything else, a bound that straddles the rate or a tail that is not a number,
/// is undecided.
pub(crate) fn closed_form_kept_by_null_tail(
    tail: crate::probability::TailProbability,
    statistic: f64,
    mean: f64,
    variance: f64,
) -> Option<bool> {
    let alpha = CLOSED_FORM_CERTIFICATE_ALPHA;
    if tail.probability.is_nan() || tail.relative_error.is_nan() {
        return None;
    }
    if tail.relative_error < 1.0 {
        if tail.probability / (1.0 + tail.relative_error) >= alpha {
            return Some(true);
        }
        return (tail.probability / (1.0 - tail.relative_error) < alpha).then_some(false);
    }
    let excess = statistic - mean;
    (excess > 0.0 && variance / (variance + excess * excess) < alpha).then_some(false)
}

/// The Gram `Σ_i c_i a_i a_iᵀ` of the closed-form certificate's anchors on the `M`
/// atoms of one estimated law (gam#2926): `c_i = w_i/(π_i(1−π_i))` and
/// `a_im = √(w_m/n_eff)·(p_im − Σ_k w_k p_ik)`, where `p_im` is the anchor's
/// probability at atom `m`. Its eigenvalues are the weights of the certificate's
/// null law ([`ClosedFormAnchorResidual`]). Only the lower triangle is accumulated.
#[derive(Clone, Debug)]
pub(crate) struct AnchorNoiseGram {
    gram: Array2<f64>,
}

impl AnchorNoiseGram {
    pub(crate) fn new(atoms: usize) -> Self {
        Self {
            gram: Array2::zeros((atoms, atoms)),
        }
    }

    /// Add the anchor with certificate coefficient `c = w/(π(1−π))` whose
    /// probabilities at the law's atoms are `probabilities`.
    pub(crate) fn add_anchor(
        &mut self,
        coefficient: f64,
        law_weights: &[f64],
        probabilities: &[f64],
        effective_n: f64,
    ) -> Result<(), String> {
        let atoms = self.gram.nrows();
        if law_weights.len() != atoms || probabilities.len() != atoms {
            return Err(format!(
                "closed-form certificate noise Gram of {atoms} atoms read an anchor over {} \
                 weights and {} probabilities",
                law_weights.len(),
                probabilities.len()
            ));
        }
        let mean: f64 = law_weights
            .iter()
            .zip(probabilities)
            .map(|(w, p)| w * p)
            .sum();
        let centered: Vec<f64> = law_weights
            .iter()
            .zip(probabilities)
            .map(|(w, p)| (w / effective_n).sqrt() * (p - mean))
            .collect();
        for i in 0..atoms {
            let scaled = coefficient * centered[i];
            for j in 0..=i {
                self.gram[[i, j]] += scaled * centered[j];
            }
        }
        Ok(())
    }

    pub(crate) fn merge(&mut self, other: &Self) {
        self.gram += &other.gram;
    }

    /// The null law's weights: the Gram's eigenvalues, the round-off below zero of
    /// a positive semidefinite Gram dropped.
    fn null_weights(&self) -> Result<Vec<f64>, String> {
        let atoms = self.gram.nrows();
        let mut full = self.gram.clone();
        for i in 0..atoms {
            for j in 0..i {
                full[[j, i]] = full[[i, j]];
            }
        }
        let (eigenvalues, _) = gam_linalg::faer_ndarray::FaerEigh::eigh(&full, faer::Side::Lower)
            .map_err(|error| {
                format!("closed-form certificate noise Gram eigendecomposition failed: {error:?}")
            })?;
        if let Some(eigenvalue) = eigenvalues.iter().find(|l| !l.is_finite()) {
            return Err(format!(
                "closed-form certificate noise Gram has a non-finite eigenvalue {eigenvalue}"
            ));
        }
        Ok(eigenvalues.iter().copied().filter(|&l| l > 0.0).collect())
    }

    /// The declared-Gaussian loss test ([`declared_gaussian_loss_test`]) of the
    /// residual energy `residual_energy` against this Gram's null weights.
    pub(crate) fn declared_gaussian_loss_test(
        &self,
        residual_energy: f64,
    ) -> Result<DeclaredGaussianLossTest, String> {
        declared_gaussian_loss_test(&self.null_weights()?, residual_energy)
    }
}

/// The test of a declared Gaussian law's excess anchoring loss (gam#2968), at the
/// conditional-law gate's level [`AUTO_Z_CONDITIONAL_RAO_ALPHA`].
///
/// Under the declaration each anchor's residual is `r = b + e`: `b` the Gaussian
/// anchor's bias against the true law, `e ~ N(0, Σ)` the estimated law's sampling
/// error ([`ClosedFormAnchorResidual`]). The declaration's excess loss is
/// `D = bᵀCb − N`, the Gaussian anchor's weighted squared error beyond the estimated
/// law's own, `N = tr(CΣ) = Σ_k λ_k` the noise energy, and `D̂ = T − 2N` estimates it
/// without bias. The declaration is refused when `H₀: D ≤ 0` is rejected, which
/// needs the law of `T = ‖C^{1/2}(b + e)‖²` at its least favourable null bias.
/// In the eigenbasis of `C^{1/2}ΣC^{1/2}`,
///
/// ```text
/// T = Σ_k λ_k (z_k + μ_k)² + ‖β_⊥‖²,    Σ_k λ_k μ_k² + ‖β_⊥‖² = bᵀCb ≤ N,
/// ```
///
/// `z_k` independent standard normals, `β_⊥` the part of `C^{1/2}b` outside the
/// noise's range. `T`'s tail grows with the bias energy, so the supremum over the
/// null is on its boundary `bᵀCb = N`. A budget `B` on one mode gives
/// `(√λ·z + √B)²`, and `P(|√λ·z + √B| > √t)` grows with `λ` wherever `t > B`, so the
/// top mode `λ₁` carries the heaviest tail and the bias outside the range
/// (`λ → 0`, the constant `B`) the lightest. The least-favourable law is
///
/// ```text
/// T_LF = λ₁·χ²₁(N/λ₁) + Σ_{k≥2} λ_k χ²₁,
/// ```
///
/// with mean `2N` and variance `2Σλ² + 4λ₁N`; a bias split over modes is checked
/// against it by simulation in the tests. The noncentral term is the Poisson mixture
/// `χ²₁(δ) = Σ_j Pois(j; δ/2)·χ²_{1+2j}`, so the p-value `P(T_LF > T)` is
/// `Σ_j π_j P_j`, each `P_j` a central weighted chi-square tail
/// ([`crate::probability::signed_weighted_chi_square_sf`]) with `1 + 2j` degrees of
/// freedom on `λ₁` ([`least_favourable_declaration_tail`] bounds it). Cantelli's
/// inequality on the mean and variance above is a second upper bound. The declaration
/// is refused when the upper bound is below the level and kept when the lower bound
/// is at least it, and a bound that straddles the level is an error by name.
///
/// The test has size exactly `α` at the least-favourable bias and less everywhere
/// else in the null: on an exactly Gaussian score, `b = 0`, it is far below `α`.
/// No positive weight means no anchor varies over the law's atoms, every law gives
/// the same anchors, and there is nothing to refuse.
pub(crate) fn declared_gaussian_loss_test(
    weights: &[f64],
    residual_energy: f64,
) -> Result<DeclaredGaussianLossTest, String> {
    let alpha = AUTO_Z_CONDITIONAL_RAO_ALPHA;
    let top_weight = weights.iter().copied().fold(0.0, f64::max);
    let (noise_energy, weight_sq_sum) = weights
        .iter()
        .fold((0.0, 0.0), |(s, q), &l| (s + l, q + l * l));
    if weights.is_empty() {
        return Ok(DeclaredGaussianLossTest {
            p_value_lower: 1.0,
            p_value_upper: 1.0,
            top_weight,
            noise_energy,
            refused: false,
        });
    }
    let (p_value_lower, series_upper) = least_favourable_declaration_tail(weights, residual_energy)?;
    let excess = residual_energy - 2.0 * noise_energy;
    let variance = 2.0 * weight_sq_sum + 4.0 * top_weight * noise_energy;
    let cantelli = if excess > 0.0 {
        variance / (variance + excess * excess)
    } else {
        1.0
    };
    let p_value_upper = series_upper.min(cantelli);
    let refused = if p_value_upper < alpha {
        true
    } else if p_value_lower >= alpha {
        false
    } else {
        return Err(format!(
            "declared-Gaussian loss test does not decide against the level {alpha}: the \
             least-favourable p-value lies in [{p_value_lower:.6e}, {p_value_upper:.6e}] at \
             residual energy {residual_energy}, top null weight {top_weight} of {} summing to \
             {noise_energy}",
            weights.len()
        ));
    };
    Ok(DeclaredGaussianLossTest {
        p_value_lower,
        p_value_upper,
        top_weight,
        noise_energy,
        refused,
    })
}

/// Bounds `[lower, upper]` on `P(λ₁·χ²₁(N/λ₁) + Σ_{k≥2} λ_k χ²₁ > statistic)`, `λ₁`
/// the largest of the positive `weights` and `N` their sum (gam#2968,
/// [`declared_gaussian_loss_test`]).
///
/// With Poisson mean `μ = N/(2λ₁)` the tail is `Σ_j π_j P_j`, `π_j = e^{−μ} μ^j/j!`
/// and `P_j` the central tail with `1 + 2j` degrees of freedom on `λ₁`. Each bound
/// is derived:
/// - `π_j` is formed by `π_j = π_{j−1}·μ/j` from `e^{−μ}` (the exponential within one
///   ulp), so it carries at most `2j + 2` roundings, `γ_{2j+2}` relative;
/// - a resolved `P_j` (`relative_error ε < 1`) lies in `[p/(1 + ε), p/(1 − ε)]`. An
///   unresolved one says only `0 ≤ P_j ≤ 1`, but `χ²_{1+2j}` is stochastically
///   increasing in `j`, so `P_j` lies between the last resolved lower bound before it
///   and the first resolved upper bound after it;
/// - once `J + 2 > μ` the Poisson mass beyond `J` is at most
///   `π_{J+1}/(1 − μ/(J + 2))` (the ratio of consecutive terms is `μ/(j+1)`), charged
///   at `P_j ≤ 1`.
///
/// The series stops when that remainder is no wider than the interval the evaluated
/// terms already leave, or has underflowed to zero. The two sums round by at most
/// `γ` of twice their length. `e^{−μ}` underflows only past about 1400 null modes,
/// far beyond any estimated or joint law here, and is refused by name there.
fn least_favourable_declaration_tail(weights: &[f64], statistic: f64) -> Result<(f64, f64), String> {
    use crate::probability::{WeightedChiSquareTerm, signed_weighted_chi_square_sf};
    use gam_linalg::roundoff::accumulation_growth;
    if !(statistic > 0.0) {
        return if statistic.is_nan() {
            Err("declared-Gaussian loss test read a residual energy that is not a number".to_string())
        } else {
            Ok((1.0, 1.0))
        };
    }
    let (top_index, top_weight) = weights
        .iter()
        .copied()
        .enumerate()
        .fold((0, 0.0), |best, (index, weight)| {
            if weight > best.1 { (index, weight) } else { best }
        });
    let noise_energy: f64 = weights.iter().sum();
    let mean = 0.5 * noise_energy / top_weight;
    let mut mass = (-mean).exp();
    if !(mass > 0.0) {
        return Err(format!(
            "declared-Gaussian loss test: the least-favourable law's Poisson mixture of mean \
             {mean} ({} null weights, top {top_weight} of {noise_energy}) underflows at its \
             first term",
            weights.len()
        ));
    }
    let mut terms: Vec<WeightedChiSquareTerm> = weights
        .iter()
        .map(|&weight| WeightedChiSquareTerm {
            weight,
            degrees_of_freedom: 1.0,
        })
        .collect();
    let (mut lower, mut upper) = (0.0, 0.0);
    // Upper Poisson mass of the unresolved terms since the last resolved one, and
    // that resolved term's lower bound.
    let (mut pending, mut last_lower) = (0.0, 0.0);
    let mut resolved = false;
    let mut j = 0usize;
    loop {
        terms[top_index].degrees_of_freedom = 1.0 + 2.0 * j as f64;
        let tail = signed_weighted_chi_square_sf(&terms, statistic);
        if tail.probability.is_nan() || tail.relative_error.is_nan() {
            return Err(format!(
                "declared-Gaussian loss test: the central tail with {} degrees of freedom on the \
                 top null weight is not a number at residual energy {statistic}",
                1 + 2 * j
            ));
        }
        let rounding = accumulation_growth(2 * j + 2);
        let (mass_lower, mass_upper) = (mass / (1.0 + rounding), mass * (1.0 + rounding));
        if tail.relative_error < 1.0 {
            let p_lower = tail.probability / (1.0 + tail.relative_error);
            let p_upper = (tail.probability / (1.0 - tail.relative_error)).min(1.0);
            lower += mass_lower * p_lower;
            upper += (mass_upper + pending) * p_upper;
            pending = 0.0;
            last_lower = p_lower;
            resolved = true;
        } else {
            lower += mass_lower * last_lower;
            pending += mass_upper;
        }
        let next = mass * mean / (j as f64 + 1.0);
        let ratio = mean / (j as f64 + 2.0);
        if ratio < 1.0 {
            let remainder = next * (1.0 + accumulation_growth(2 * j + 6)) / (1.0 - ratio);
            if (resolved && remainder <= upper + pending - lower) || remainder == 0.0 {
                let summed = accumulation_growth(2 * j + 2);
                return Ok((
                    (lower / (1.0 + summed)).min(1.0),
                    ((upper + pending + remainder) * (1.0 + summed)).min(1.0),
                ));
            }
        }
        mass = next;
        j += 1;
    }
}

/// The outcome of `declared_gaussian_loss_test` (gam#2968).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeclaredGaussianLossTest {
    /// Lower bound on the least-favourable p-value `P(T_LF > T)`.
    pub p_value_lower: f64,
    /// Upper bound on it: the Poisson-mixture series' or Cantelli's, the tighter.
    pub p_value_upper: f64,
    /// `λ₁`, the null weight the least-favourable bias sits on.
    pub top_weight: f64,
    /// `N = Σλ`, the bias energy at the null's boundary.
    pub noise_energy: f64,
    /// `H₀: D ≤ 0` is rejected at `AUTO_Z_CONDITIONAL_RAO_ALPHA`.
    pub refused: bool,
}

impl DeclaredGaussianLossTest {
    pub fn summary(&self) -> String {
        format!(
            "P(T beyond the least-favourable loss-free declaration's, λ₁ = {:.4e} carrying all \
             of N = {:.4e}) in [{:.3e}, {:.3e}] against α = {}: {}",
            self.top_weight,
            self.noise_energy,
            self.p_value_lower,
            self.p_value_upper,
            AUTO_Z_CONDITIONAL_RAO_ALPHA,
            if self.refused {
                "the excess anchoring loss is beyond its sampling noise"
            } else {
                "the excess anchoring loss is within its sampling noise"
            }
        )
    }
}

impl ClosedFormAnchorResidual {
    /// The certificate from `(residual, standard error, π(1−π), prior weight)` of every anchor and the
    /// noise Gram of those with a positive weight and `π(1−π)`. The others have no probability to
    /// anchor and are not measured.
    fn from_rows(
        rows: &[(f64, f64, f64, f64)],
        noise: &AnchorNoiseGram,
        nodes: usize,
        effective_n: f64,
    ) -> Result<Self, String> {
        let mut residual_energy = 0.0;
        let mut noise_energy = 0.0;
        let mut anchors = 0usize;
        for &(residual, standard_error, scale, weight) in rows {
            if !(weight > 0.0 && scale > 0.0) {
                continue;
            }
            if !(residual.is_finite() && standard_error.is_finite() && scale.is_finite()) {
                return Err(format!(
                    "closed-form anchoring residual is not measurable at an anchor: \
                     residual={residual}, standard error={standard_error}, π(1−π)={scale}"
                ));
            }
            residual_energy += weight * residual * residual / scale;
            noise_energy += weight * standard_error * standard_error / scale;
            anchors += 1;
        }
        if anchors == 0 {
            return Err(
                "closed-form anchoring residual pass saw no measurable positive-weight anchor"
                    .to_string(),
            );
        }
        let excess_kl = residual_energy - 2.0 * noise_energy;
        let weights = noise.null_weights()?;
        let (sum, sum_sq) = weights
            .iter()
            .fold((0.0, 0.0), |(s, q), &l| (s + l, q + l * l));
        let terms: Vec<crate::probability::WeightedChiSquareTerm> = weights
            .iter()
            .map(|&weight| crate::probability::WeightedChiSquareTerm {
                weight,
                degrees_of_freedom: 1.0,
            })
            .collect();
        // No positive weight means no anchor's probability varies over the law's
        // atoms, so every anchor is the same under any law of the score and there is
        // nothing to prefer.
        let (null_p_value, relative_error, closed_form_chosen) = if terms.is_empty() {
            (1.0, 0.0, true)
        } else {
            let tail = crate::probability::signed_weighted_chi_square_sf(&terms, residual_energy);
            let decided = closed_form_kept_by_null_tail(tail, residual_energy, sum, 2.0 * sum_sq);
            let kept = decided.ok_or_else(|| {
                format!(
                    "closed-form certificate null tail does not decide against the design rate \
                     {CLOSED_FORM_CERTIFICATE_ALPHA}: P = {} with relative error bound {}, \
                     residual energy = {residual_energy}, {} null weights summing to {sum} \
                     (squares {sum_sq})",
                    tail.probability,
                    tail.relative_error,
                    weights.len()
                )
            })?;
            (tail.probability, tail.relative_error.min(1.0), kept)
        };
        Ok(Self {
            excess_kl,
            residual_energy,
            noise_energy,
            effective_n,
            anchors,
            nodes,
            null_p_value,
            null_p_value_relative_error: relative_error,
            null_modes: if sum_sq > 0.0 { sum * sum / sum_sq } else { 0.0 },
            closed_form_chosen,
        })
    }

    pub(crate) fn summary(&self) -> String {
        format!(
            "D̂ = Σ w (r² − 2·se²)/π(1−π) = {:.4e} (Σ w r²/π(1−π) = {:.4e}, Σ w se²/π(1−π) = \
             {:.4e}) over {} anchors, n_eff = {:.1}, estimated law of {} nodes; P(Σ w r²/π(1−π) \
             beyond an exactly Gaussian score's) = {:.3e} (relative error {:.1e}) over {:.2} null \
             modes, against {}: {}",
            self.excess_kl,
            self.residual_energy,
            self.noise_energy,
            self.anchors,
            self.effective_n,
            self.nodes,
            self.null_p_value,
            self.null_p_value_relative_error,
            self.null_modes,
            CLOSED_FORM_CERTIFICATE_ALPHA,
            if self.closed_form_chosen {
                "the closed form is kept"
            } else {
                "the estimated law is the more accurate anchor"
            }
        )
    }
}

/// Rows per chunk of the closed-form certificate's pass. A fixed size, so the
/// order the noise Gram sums in, and with it every recorded bit, is the same at
/// any thread count.
const CERTIFICATE_ROW_CHUNK: usize = 256;

/// Measures the closed form on the training rows of a converged fit (gam#2926).
///
/// `measure(workspace, row)` gives the row's `K` anchors as `(residual, law sd, π(1−π), probabilities
/// at the law's atoms)`, and `init` builds one workspace per chunk. The law was compressed from the
/// weighted scores, so its sampling error is `law sd/√n_eff` at their Kish effective size `n_eff`.
pub(crate) fn closed_form_certificate<const K: usize, W>(
    row_weights: ArrayView1<'_, f64>,
    law_weights: &[f64],
    init: impl Fn() -> Result<W, String> + Sync,
    measure: impl Fn(&mut W, usize) -> Result<[(f64, f64, f64, Vec<f64>); K], String> + Sync,
) -> Result<(ClosedFormAnchorResidual, AnchorNoiseGram), String> {
    let rows = row_weights.len();
    let root_effective_n =
        row_weights.iter().sum::<f64>() / row_weights.iter().map(|w| w * w).sum::<f64>().sqrt();
    let effective_n = root_effective_n * root_effective_n;
    let root_n = effective_n.sqrt();
    let atoms = law_weights.len();
    let partials = (0..rows.div_ceil(CERTIFICATE_ROW_CHUNK))
        .into_par_iter()
        .map(|chunk| -> Result<(Vec<(f64, f64, f64, f64)>, AnchorNoiseGram), String> {
            let mut workspace = init()?;
            let mut noise = AnchorNoiseGram::new(atoms);
            let start = chunk * CERTIFICATE_ROW_CHUNK;
            let end = (start + CERTIFICATE_ROW_CHUNK).min(rows);
            let mut measured = Vec::with_capacity((end - start) * K);
            for row in start..end {
                let weight = row_weights[row];
                for (residual, law_sd, scale, probabilities) in measure(&mut workspace, row)? {
                    if weight > 0.0 && scale > 0.0 {
                        noise.add_anchor(weight / scale, law_weights, &probabilities, effective_n)?;
                    }
                    measured.push((residual, law_sd / root_n, scale, weight));
                }
            }
            Ok((measured, noise))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mut measured = Vec::with_capacity(rows * K);
    let mut noise = AnchorNoiseGram::new(atoms);
    for (chunk, gram) in partials {
        measured.extend(chunk);
        noise.merge(&gram);
    }
    let certificate =
        ClosedFormAnchorResidual::from_rows(&measured, &noise, atoms, effective_n)?;
    Ok((certificate, noise))
}

impl LatentLawConsumed {
    /// Whether the closed form is still to be measured at the converged fit: the default's, and a
    /// declared one whose score failed the adequacy screen.
    pub(crate) fn awaits_closed_form_certificate(&self) -> bool {
        matches!(
            self,
            Self::EstimatedGaussianAdequate { residual: None, .. }
                | Self::DeclaredGaussian { adequacy: Some(_), residual: None, .. }
        )
    }

    /// Settles a closed form by what [`closed_form_certificate`] measured (gam#2926).
    ///
    /// A declaration is refused when its excess loss is beyond the measurement's noise at the least
    /// favourable null law (gam#2968), and kept otherwise. The default keeps the closed form that the
    /// certificate chose; where it chose the estimated law, `Some` is the record of the fit to solve on
    /// that law, or `no_finite_law` says why this kernel can't and the closed form stays uncertified.
    pub(crate) fn settle_closed_form(
        &mut self,
        context: &str,
        (certificate, noise): (ClosedFormAnchorResidual, AnchorNoiseGram),
        no_finite_law: Option<&str>,
    ) -> Result<Option<Self>, FitFailure> {
        log::debug!(
            "[{context} latent-z] the closed form at the converged fit: {} (gam#2926)",
            certificate.summary()
        );
        match self {
            Self::DeclaredGaussian { adequacy: Some(adequacy), residual, .. } => {
                let test = noise
                    .declared_gaussian_loss_test(certificate.residual_energy)
                    .map_err(FitFailure::numerical)?;
                let adequacy = adequacy.ledger();
                if test.refused {
                    return Err(FitFailure::input(
                        LatentLawRefusal::DeclaredGaussianAnchoringLoss {
                            context: context.to_string(),
                            certificate,
                            test,
                            adequacy,
                        }
                        .to_string(),
                    ));
                }
                log::debug!(
                    "[{context} latent-z] the declared Gaussian law is kept although the score fails \
                     the standard-normal adequacy screen (statistic / bound, at most 1 passes: \
                     {adequacy}); {} (gam#2968)",
                    test.summary()
                );
                *residual = Some(certificate);
                Ok(None)
            }
            Self::EstimatedGaussianAdequate { residual, .. } if certificate.closed_form_chosen => {
                *residual = Some(certificate);
                Ok(None)
            }
            Self::EstimatedGaussianAdequate { evidence, adequacy, .. } => {
                let (evidence, adequacy) = (evidence.clone(), adequacy.clone());
                let Some(reason) = no_finite_law else {
                    return Ok(Some(Self::EstimatedGlobalByResidual {
                        evidence,
                        adequacy,
                        residual: certificate,
                    }));
                };
                let missing = format!(
                    "at the converged closed-form fit the estimated law is expected to be the more \
                     accurate anchor ({}), and nothing on this configuration can re-solve on it: \
                     {reason}",
                    certificate.summary()
                );
                *self = Self::GaussianUncertified {
                    evidence,
                    adequacy: Some(adequacy),
                    certificate: Some(certificate),
                    missing,
                };
                Ok(None)
            }
            _ => Ok(None),
        }
    }
}

#[cfg(test)]
mod tests;
