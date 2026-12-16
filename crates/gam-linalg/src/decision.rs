//! Decision-currency primitives (theory master design §9-step-6, issue #2337).
//!
//! A "decision" here is a discrete claim extracted from floating-point data —
//! the numerical rank of a design, whether a Newton step is stationary, whether
//! a reduction is real or roundoff. The theme of this module is that such a
//! claim is trustworthy only when it is expressed in a *currency* that is
//! invariant under the symmetries of the problem and is decided with a margin
//! wider than the backward error committed forming the quantity we decide on.
//! Each item below carries its derivation as a doc comment.
//!
//! The currencies (the list is not numbered on purpose — it grows, and a count
//! in this header has already gone stale once):
//!   * [`equilibrate_gram`] — a Gram/rank decision must be gauge-invariant under
//!     positive per-column rescaling; equilibration puts it in that gauge.
//!   * [`certified_rank`] — a rank claim with a two-sided multiplicative gap is
//!     stable (bitwise-reproducible) under perturbations below the band width.
//!   * [`projector_error_bar`] — a claim about the SUBSPACE realizing a rank is
//!     a different claim from the rank, conditioned by a different quantity (the
//!     eigen-GAP, not the distance to the cutoff). Certifying the integer does
//!     not certify the eigenspace, and a subspace comparison run below this bar
//!     is deciding on roundoff (#2448).

use ndarray::{Array1, Array2};

/// Diagonally equilibrate a symmetric Gram matrix into its column-scale gauge.
///
/// Returns `(C, s)` with `C = D^{-1/2} · G · D^{-1/2}`, `D = diag(G)`, and the
/// per-column scale vector `s_j = sqrt(G_jj)`. A column with `G_jj ≤ 0` (a null
/// or numerically empty direction) is given unit scale `s_j = 1`, leaving its
/// row/column of `C` unchanged.
///
/// # Why this is the right currency for a rank decision
///
/// **Congruence preserves the decision (Sylvester's law of inertia).** With
/// `Δ = D^{-1/2} = diag(1/s_j) ≻ 0`, `C = ΔGΔ` is a *congruence* of `G`. By
/// Sylvester's law of inertia a congruence `C = MᵀGM` with `M` nonsingular
/// preserves the inertia `(n₊, n₀, n₋)` of `G`, hence its rank and the sign of
/// every eigenvalue. Deciding the rank of `C` therefore decides the rank of
/// `G` exactly — equilibration changes the conditioning, never the answer.
///
/// **Gauge invariance.** For any positive diagonal `Λ = diag(λ_j) ≻ 0`, the map
/// `G ↦ ΛGΛ` sends `D ↦ Λ D Λ`, so `s_j ↦ λ_j s_j` and
/// `(ΛGΛ)_{ij} / (λ_i s_i · λ_j s_j) = G_{ij}/(s_i s_j) = C_{ij}`. Thus `C` is
/// *invariant* under the column-scale gauge `G ↦ ΛGΛ`: it is the canonical
/// representative of `G`'s congruence orbit under positive diagonal scaling.
/// A rank test on `C` cannot be fooled by a single stiff column.
///
/// **Near-optimal conditioning (van der Sluis).** Among all positive diagonal
/// scalings `Δ`, equilibrating so that `diag(ΔGΔ)` is constant (here, unit) is
/// within a factor of `p` of the minimum achievable spectral condition number:
/// `κ(D^{-1/2}GD^{-1/2}) ≤ p · min_{Δ≻0 diagonal} κ(ΔGΔ)` for a `p×p` SPD `G`
/// (van der Sluis, 1969). So this cheap choice is provably close to the best a
/// diagonal preconditioner can do, and the residual decision then reads the
/// true correlation structure rather than the column magnitudes.
pub fn equilibrate_gram(g: &Array2<f64>) -> (Array2<f64>, Array1<f64>) {
    let p = g.nrows();
    let scale: Array1<f64> = Array1::from_shape_fn(p, |j| {
        let d = g[[j, j]];
        if d > 0.0 { d.sqrt() } else { 1.0 }
    });
    let mut c = Array2::<f64>::zeros((p, p));
    for i in 0..p {
        for j in 0..p {
            c[[i, j]] = g[[i, j]] / (scale[i] * scale[j]);
        }
    }
    (c, scale)
}

/// Outcome of a certified numerical-rank decision.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RankDecision {
    /// The rank is certified: every kept singular value clears the upper band
    /// edge and every dropped one falls below the lower band edge.
    Certified {
        /// Certified numerical rank `r`.
        rank: usize,
        /// Smallest kept singular value `σ_r` (`+∞` when `rank == 0`).
        sigma_r: f64,
        /// Largest dropped singular value `σ_{r+1}` (`0` when `rank == n`).
        sigma_next: f64,
        /// Multiplicative slack of the dropped side below the lower edge,
        /// `low / σ_{r+1}` (`+∞` when `σ_{r+1} = 0`); `≥ 1` by construction.
        margin_low: f64,
        /// Multiplicative slack of the kept side above the upper edge,
        /// `σ_r / high` (`+∞` when `rank == 0`); `≥ 1` by construction.
        margin_high: f64,
        /// Tolerance the decision was posed at.
        tol: f64,
        /// Multiplicative half-gap the decision was posed with.
        gap: f64,
    },
    /// The rank is undecidable at this tolerance: a singular value lands inside
    /// the open guard band `(tol/(1+gap), tol·(1+gap))`, or a value (or the band
    /// itself) is `NaN` and so has no position against the band at all.
    Ambiguous {
        /// Rank if every undecided value is treated as dropped: `#{σ ≥ high}`.
        rank_floor: usize,
        /// Rank if every undecided value is treated as kept: `#{σ > low}` plus
        /// the `NaN` count.
        rank_ceil: usize,
        /// The offending value: one sitting inside the band, or `NaN`.
        sigma_in_band: f64,
        /// Tolerance the decision was posed at.
        tol: f64,
        /// Multiplicative half-gap the decision was posed with.
        gap: f64,
    },
}

/// Certify the numerical rank of a spectrum against a two-sided guard band.
///
/// The rank `r` is [`Certified`](RankDecision::Certified) iff
/// `σ_r ≥ tol·(1+gap)` **and** `σ_{r+1} ≤ tol/(1+gap)` (with `σ_{n+1} := 0`);
/// otherwise the outcome is [`Ambiguous`](RankDecision::Ambiguous), naming the
/// value that fell inside the band. Inputs need not be sorted; they are ordered
/// descending internally.
///
/// # Why the two-sided gap is the decision's currency
///
/// **Perturbation invariance ⇒ host stability.** Write the band edges as
/// `high = tol·(1+gap)`, `low = tol/(1+gap)`. A Certified decision keeps every
/// `σ ≥ high` and drops every `σ ≤ low`; the open interval `(low, high)` is
/// empty of data. Any perturbation `|Δσ_i|` strictly smaller than the distance
/// from each `σ_i` to the nearer band edge leaves the partition — and hence the
/// integer `r` — unchanged. The decision is therefore a locally constant
/// function of the spectrum: identical (bitwise) integer outputs for any inputs
/// agreeing to within the margins. Given reproducible inputs it is
/// host-stable. An `Ambiguous` outcome is the honest report that no such
/// margin exists, so the integer would be host-dependent.
///
/// **Decide in the design's currency, not its square.** Forming the raw Gram
/// `G = XᵀX` and deciding on its eigenvalues squares the condition number:
/// `κ(G) = κ(X)²`, and the eigenvalues are computed with backward error
/// `O(u · σ_max(X)²)` (u the unit roundoff) — the decision inherits an error
/// bar quadratic in the design's scale. Deciding on the *equilibrated* design
/// or its equilibrated Gram (see [`equilibrate_gram`]) commits only
/// `O(u · σ_max)` in the decision's own linear currency, so a gap of a few `u`
/// suffices to certify. This is why the caller equilibrates first, then
/// certifies.
///
/// **A `NaN` is never a dropped value.** Every comparison against a `NaN` is
/// false, so a `NaN` singular value (or a `NaN` band edge) would otherwise fall
/// through both `σ ≥ high` and the in-band test and be counted as dropped: a
/// Certified rank that silently lost a direction the spectrum never resolved.
/// Such a value has no position against the band, so the decision is
/// Ambiguous, bracketed by treating every `NaN` as dropped and as kept.
pub fn certified_rank(singular_values: &[f64], tol: f64, gap: f64) -> RankDecision {
    let mut sv: Vec<f64> = singular_values.to_vec();
    let n = sv.len();
    let high = tol * (1.0 + gap);
    let low = tol / (1.0 + gap);

    if high.is_nan() || low.is_nan() {
        return RankDecision::Ambiguous {
            rank_floor: 0,
            rank_ceil: n,
            sigma_in_band: f64::NAN,
            tol,
            gap,
        };
    }
    let unresolved = sv.iter().filter(|s| s.is_nan()).count();
    if unresolved > 0 {
        return RankDecision::Ambiguous {
            rank_floor: sv.iter().filter(|&&s| s >= high).count(),
            rank_ceil: sv.iter().filter(|&&s| s > low).count() + unresolved,
            sigma_in_band: f64::NAN,
            tol,
            gap,
        };
    }
    sv.sort_by(|a, b| b.total_cmp(a));

    // A singular value strictly inside the open band makes `r` undecidable.
    if let Some(&sigma_in_band) = sv.iter().find(|&&s| s > low && s < high) {
        let rank_floor = sv.iter().filter(|&&s| s >= high).count();
        let rank_ceil = sv.iter().filter(|&&s| s > low).count();
        return RankDecision::Ambiguous {
            rank_floor,
            rank_ceil,
            sigma_in_band,
            tol,
            gap,
        };
    }

    // Clean split: everything is either `≥ high` (kept) or `≤ low` (dropped).
    let rank = sv.iter().filter(|&&s| s >= high).count();
    let sigma_r = if rank == 0 {
        f64::INFINITY
    } else {
        sv[rank - 1]
    };
    let sigma_next = if rank < n { sv[rank] } else { 0.0 };
    let margin_high = if rank == 0 {
        f64::INFINITY
    } else {
        sigma_r / high
    };
    let margin_low = if sigma_next == 0.0 {
        f64::INFINITY
    } else {
        low / sigma_next
    };
    RankDecision::Certified {
        rank,
        sigma_r,
        sigma_next,
        margin_low,
        margin_high,
        tol,
        gap,
    }
}

/// Davis–Kahan resolution bar on a SPECTRAL PROJECTOR (#2448).
///
/// Returns a certified upper bound on `‖P̂ − P‖₂` — the distance between the
/// projector computed from a perturbed symmetric operator and the projector of
/// the exact one, onto the same kept/dropped partition. `f64::INFINITY` when the
/// partition is not resolved at all, which every consumer must read as "refuse".
///
/// `gap` is the MEASURED eigenvalue separation `λ_min(kept) − λ_max(dropped)`;
/// `backward_error` is an absolute bar `‖E‖₂` on those eigenvalues (for a
/// backward-stable symmetric eigensolver, `p(k)·ε·λ_max`). Both live in the
/// operator's own units, so the returned bar is dimensionless and directly
/// comparable to whatever subspace tolerance the caller is about to gate on.
///
/// # Why this is a currency of its own, distinct from the rank
///
/// [`certified_rank`] certifies an INTEGER: how many directions clear a cutoff.
/// It says nothing about WHICH directions those are. The
/// two claims are conditioned by different quantities — the rank by the distance
/// from `λ_r` to the cutoff, the eigenspace by the gap from `λ_r` down to
/// `λ_{r+1}` — and an operator can have a comfortably certified rank whose
/// eigenspace is individually undetermined. That happens exactly when the
/// spectrum DECAYS SMOOTHLY through the cutoff instead of cliffing at it, which
/// is the common case for kernel Grams, and it is invisible to a rank test.
///
/// So: any gate that compares two computed subspaces to a tolerance must first
/// establish that it can resolve that tolerance. Otherwise the comparison
/// returns roundoff, and roundoff is not monotone in anything — a bisection over
/// such a predicate has no crossing to find, and the "edge" it converges to is a
/// property of the last bits of the eigensolver.
///
/// # Derivation (the denominator is the part that is easy to get wrong)
///
/// The `sinΘ` theorem in its mixed form (Stewart & Sun, Thm V.3.6) bounds the
/// rotation by `‖E‖₂ / η`, where `η` separates the spectrum of the PERTURBED
/// kept block from that of the UNPERTURBED dropped block: `η = λ̂_r − λ_{r+1}`.
/// Only computed eigenvalues are ever in hand, so `η` must be bounded below by
/// them. Weyl gives `λ_{r+1} ≤ λ̂_{r+1} + ‖E‖₂`, hence
///
/// ```text
///   η ≥ λ̂_r − λ̂_{r+1} − ‖E‖₂ = gap − ‖E‖₂
/// ```
///
/// so `‖P̂ − P‖₂ ≤ ‖E‖₂ / (gap − ‖E‖₂)` with a SINGLE `−‖E‖₂`, `gap` being the
/// measured separation. This is already rigorous: it is not the asymptotic
/// `‖E‖/gap` awaiting a correction factor, and it does not need a second or
/// third `‖E‖₂` subtracted to account for "the measured gap is not the true
/// gap". That step is precisely what the mixed form absorbs.
///
/// # Refusal
///
/// When `gap ≤ ‖E‖₂` the kept and dropped blocks are not separated: the computed
/// eigenvectors are an arbitrary rotation inside a numerically degenerate
/// cluster and no subspace claim is available at any tolerance. Malformed input
/// (either argument non-finite) refuses identically — returning `NaN` would be
/// worse than useless, since `NaN <= atol` is `false` in a refuse-on-false gate
/// but `atol <= NaN` is also `false` in an accept-on-false one, so the direction
/// of the mistake would depend on how the caller spelled the comparison.
///
/// Callers holding TWO computed projectors and a measured distance between them
/// should gate on `measured + bar_a + bar_b` (the triangle inequality), not on
/// `measured` alone: that sum is a certified upper bound on the true subspace
/// distance, and it degrades to the measurement itself wherever both gaps are
/// wide — in particular to exactly `0` at full rank, where the projector is the
/// identity on every host.
pub fn projector_error_bar(gap: f64, backward_error: f64) -> f64 {
    if !(gap.is_finite() && backward_error.is_finite()) {
        return f64::INFINITY;
    }
    let separation = gap - backward_error;
    if !(separation > 0.0) {
        return f64::INFINITY;
    }
    backward_error / separation
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::faer_ndarray::{FaerEigh, fast_ata};
    use faer::Side;
    use ndarray::Array2;

    fn eigenvalues(m: &Array2<f64>) -> Vec<f64> {
        let (evals, _) = m.eigh(Side::Lower).expect("eigh");
        evals.to_vec()
    }

    /// #2448 — the Davis–Kahan bar must DOMINATE the true projector rotation,
    /// graded against the one case where that rotation is known in closed form.
    ///
    /// For `A = diag(a, b)` with `a > b` and the symmetric off-diagonal
    /// perturbation `E = [[0, e], [e, 0]]`, the eigenvectors of `A + E` are those
    /// of `A` turned by exactly `θ = ½·atan(2e/(a−b))`, so the distance between
    /// the rank-1 leading projectors is `sinθ`. Here `‖E‖₂ = |e|` and the gap is
    /// `δ = a − b`, and the bar must dominate at every ratio `e/δ` — including
    /// ratios far outside the small-`e` regime the asymptotic form is derived in.
    ///
    /// Tightness is asserted too. A bound that simply returned `+∞` would pass
    /// every domination check while making the whole currency useless, so the
    /// bar is also required to stay within 5% of the truth for `e ≪ δ` — the
    /// regime in which a real gate has to be able to CERTIFY, not just refuse.
    #[test]
    fn projector_error_bar_dominates_the_closed_form_rotation_and_stays_tight_2448() {
        let gap = 1.0_f64;
        let (a, b) = (2.0_f64, 2.0 - gap);
        // Leading-eigenvector projector of the symmetric 2×2 [[a, e], [e, b]],
        // and the spectral norm of its difference from the unperturbed one.
        let rotation = |e: f64| -> f64 {
            let leading = |off: f64| -> Array2<f64> {
                let m = ndarray::arr2(&[[a, off], [off, b]]);
                let (evals, evecs) = m.eigh(Side::Lower).expect("2x2 eigh");
                let top = evals
                    .iter()
                    .enumerate()
                    .max_by(|(_, x), (_, y)| x.total_cmp(y))
                    .map(|(i, _)| i)
                    .expect("non-empty spectrum");
                let u = evecs.column(top);
                let mut p = Array2::<f64>::zeros((2, 2));
                for i in 0..2 {
                    for j in 0..2 {
                        p[[i, j]] = u[i] * u[j];
                    }
                }
                p
            };
            let diff = &leading(e) - &leading(0.0);
            let dsym = 0.5 * (&diff + &diff.t());
            let (evals, _) = dsym.eigh(Side::Lower).expect("difference eigh");
            evals.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()))
        };

        for &e in &[1e-12_f64, 1e-8, 1e-4, 1e-2, 0.1, 0.4, 0.9] {
            let measured = rotation(e);
            let exact = (0.5 * (2.0 * e / gap).atan()).sin();
            assert!(
                (measured - exact).abs() <= 1e-12 + 1e-9 * exact,
                "the 2×2 oracle disagrees with the measured projector distance at \
                 e={e}: measured={measured}, closed form={exact} — the oracle, not \
                 the bound, is what is wrong here"
            );
            let bar = projector_error_bar(gap, e);
            assert!(
                bar >= measured,
                "the bar must DOMINATE the true rotation at e={e} (gap={gap}): \
                 bar={bar}, measured={measured}"
            );
            if e <= 1e-2 {
                // `e/(δ−e)` against a truth of `≈ e/δ`: at most a factor
                // `δ/(δ−e)`, here ≤ 1.02.
                assert!(
                    bar <= 1.05 * measured.max(f64::MIN_POSITIVE),
                    "the bar must stay tight for e ≪ δ, else it would refuse \
                     decidable subspace claims: e={e}, bar={bar}, measured={measured}"
                );
            }
        }

        // A perturbation wide enough to span the gap leaves the kept/dropped
        // split undetermined: refuse, never report a finite rotation.
        for &(g, e) in &[(1.0_f64, 1.0_f64), (1.0, 2.0), (0.0, 1e-30), (-1.0, 1e-30)] {
            assert!(
                projector_error_bar(g, e).is_infinite(),
                "gap={g} with ‖E‖={e} determines no subspace; the bar must refuse"
            );
        }
        // Malformed input refuses rather than producing a NaN, whose comparison
        // verdict would depend on how the caller spelled the `<=`.
        assert!(projector_error_bar(f64::NAN, 1.0).is_infinite());
        assert!(projector_error_bar(1.0, f64::NAN).is_infinite());
        assert!(projector_error_bar(f64::INFINITY, f64::INFINITY).is_infinite());

        // A certified RANK does not imply a certified EIGENSPACE — the point of
        // the currency being separate. A spectrum decaying smoothly through the
        // cutoff certifies its integer with margin to spare while leaving the
        // eigenspace realizing it undetermined at the same backward error.
        let lambda_max = 1.0_f64;
        let spectrum = [lambda_max, 1.3e-2, 4.4e-4, 5.1e-6, 3.6e-8, 1.2e-10, 3.0e-13];
        let rank_tol = 1.0e-10 * lambda_max;
        let backward_error = 8.0 * (spectrum.len() as f64) * f64::EPSILON * lambda_max;
        let decision = certified_rank(&spectrum, rank_tol, backward_error / rank_tol);
        let RankDecision::Certified { rank, .. } = decision else {
            panic!("the integer is decidable here: {decision:?}");
        };
        assert_eq!(rank, 6, "six eigenvalues clear the cutoff with margin");
        let bar = projector_error_bar(spectrum[rank - 1] - spectrum[rank], backward_error);
        assert!(
            bar > 1e-6,
            "the rank-6 eigenspace of a smoothly decaying spectrum is NOT resolved \
             even though the rank is certified; got bar={bar:e}, which would mean \
             the two currencies had collapsed into one"
        );
    }

    #[test]
    fn equilibration_certifies_full_rank_where_raw_gram_would_kill_eleven_columns() {
        // A 12-column design whose first column is stiffened by 2.4e6 so the
        // Gram anisotropy is (2.4e6)² ≈ 5.76e12. Columns are orthonormal (rows
        // 0..11 form an identity block; extra rows are zero) so the raw Gram is
        // diagonal: eigenvalues [ (2.4e6)², 1, …, 1 ].
        let n = 50usize;
        let p = 12usize;
        let stiff = 2.4e6_f64;
        let mut x = Array2::<f64>::zeros((n, p));
        for j in 0..p {
            x[[j, j]] = if j == 0 { stiff } else { 1.0 };
        }
        let g = fast_ata(&x);

        // Raw-Gram decision with the codebase-style size-scaled machine-epsilon
        // cutoff τ = λ_max · 64 · n · ε (the schematic "u·p·λ_max" of the
        // design; here the size factor is n): the eleven unit eigenvalues sit
        // below τ and are killed, leaving rank 1.
        let raw_evals = eigenvalues(&g);
        let raw_lambda_max = raw_evals.iter().cloned().fold(0.0_f64, f64::max);
        let raw_tol = raw_lambda_max * 64.0 * (n as f64) * f64::EPSILON;
        let raw_rank = raw_evals.iter().filter(|&&e| e > raw_tol).count();
        assert_eq!(raw_rank, 1, "raw size-scaled cutoff must kill 11 columns");

        // Equilibrated decision: D^{-1/2} G D^{-1/2} = I_12, every eigenvalue is
        // 1, and certified_rank returns the full rank 12 with a huge margin.
        let (g_eq, _) = equilibrate_gram(&g);
        let eq_evals = eigenvalues(&g_eq);
        for &e in &eq_evals {
            assert!((e - 1.0).abs() < 1e-9, "equilibrated spectrum must be ~1");
        }
        let eq_lambda_max = eq_evals.iter().cloned().fold(0.0_f64, f64::max);
        let nk = (n.max(p)) as f64;
        let eq_tol = eq_lambda_max * 64.0 * nk * f64::EPSILON;
        match certified_rank(&eq_evals, eq_tol, 1.0) {
            RankDecision::Certified {
                rank, margin_high, ..
            } => {
                assert_eq!(rank, 12, "equilibrated Gram is full rank");
                assert!(
                    margin_high > 1e10,
                    "kept side must clear the band by a huge factor, got {margin_high}"
                );
            }
            other => panic!("expected Certified full rank, got {other:?}"),
        }
    }

    #[test]
    fn spectrum_inside_two_sided_band_is_ambiguous() {
        // tol = 1, gap = 1 ⇒ band (0.5, 2). The value 1.0 lands inside it.
        let sv = [10.0_f64, 3.0, 1.0, 0.2];
        match certified_rank(&sv, 1.0, 1.0) {
            RankDecision::Ambiguous {
                rank_floor,
                rank_ceil,
                sigma_in_band,
                ..
            } => {
                assert_eq!(rank_floor, 2, "#{{σ ≥ 2}} = 2");
                assert_eq!(rank_ceil, 3, "#{{σ > 0.5}} = 3");
                assert_eq!(sigma_in_band, 1.0);
            }
            other => panic!("expected Ambiguous, got {other:?}"),
        }
    }

    /// A `NaN` compares false against both band edges; counted as dropped it
    /// would certify a rank that lost an unresolved direction.
    #[test]
    fn a_nan_singular_value_or_band_is_never_certified() {
        // tol = 1, gap = 1 ⇒ band (0.5, 2); without the NaN this certifies 2.
        let clean = [10.0_f64, 3.0, 0.2];
        assert!(matches!(
            certified_rank(&clean, 1.0, 1.0),
            RankDecision::Certified { rank: 2, .. }
        ));
        for sv in [
            [10.0_f64, f64::NAN, 3.0, 0.2],
            [f64::NAN, 10.0, 3.0, 0.2],
            [10.0, 3.0, 0.2, f64::NAN],
        ] {
            match certified_rank(&sv, 1.0, 1.0) {
                RankDecision::Ambiguous {
                    rank_floor,
                    rank_ceil,
                    sigma_in_band,
                    ..
                } => {
                    assert_eq!(rank_floor, 2);
                    assert_eq!(rank_ceil, 3);
                    assert!(sigma_in_band.is_nan());
                }
                other => panic!("a NaN singular value must not certify: {other:?}"),
            }
        }
        for (tol, gap) in [(f64::NAN, 1.0), (1.0, f64::NAN)] {
            assert!(matches!(
                certified_rank(&clean, tol, gap),
                RankDecision::Ambiguous { rank_floor: 0, rank_ceil: 3, .. }
            ));
        }
    }
}
