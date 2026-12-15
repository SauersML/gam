#![cfg(test)]
//! #4077 — finite-difference receipts for the half-line mass's DERIVATIVE channels.
//!
//! `pinned_half_line_channels` hands every exact-`A` route three legs: the θ-adjoint
//! (σ-leg through the `PinnedSlotWeight` adjoint + gradient-leg rows
//! `2κ₁·sign(g)·[A_raw]_u`), the ρ curvature trace, and — when crosscoder pricing
//! spans are installed — the #2231 span probe. The maintainer's suite FDs the ARD
//! ρ-partial end to end (`pinned_half_line_mass_enters_the_outer_gradient_4077`),
//! which contracts the θ-adjoint along ONE response direction. What it never
//! measures, and these tests do:
//!
//! 1. the θ-adjoint AS A VECTOR: `Σ_u c_u` displaced along an arbitrary inner
//!    direction `d` (zero on the pinned slots, where production responses are
//!    zero) must differentiate to `⟨gamma, d⟩` in FULL `log|A|` units — the
//!    module's own units convention, verified rather than trusted;
//! 2. the per-slot Jacobian claim `d g_u = ⟨row_curvature, d_t⟩ +
//!    ⟨border_curvature, d_β⟩` at GENUINELY pinned slots (the operands test
//!    checks the rows against dense `A` at an interior slot named as pinned —
//!    equality with `A`, not the derivative of `g`);
//! 3. the #2231 crosscoder span leg: the probe scales the block's target columns
//!    by `1.5` and reads `σ(1.5) − σ(1)` as `∂σ/∂log λ`. Since `c = √λ` and
//!    `A_raw` is affine in the target, `[σ(1+δ/2) − σ(1−δ/2)]/(2δ)` must
//!    reproduce it to rounding — an independent measurement with different
//!    probe points. The block's implicit right-hand side entries at the pinned
//!    slots are checked the same way against `∂g_u/∂log λ`;
//! 4. the ASSEMBLY: the complete block-coordinate gradient (data channel +
//!    Jacobian `−n·p_ℓ/2` + `½tr(A⁺∂A/∂log λ_ℓ)` trace + implicit `−½Γᵀθ̂`
//!    adjoint, the last two carrying the half-line legs) against a central
//!    difference of the value `fit_at_fixed_rho` itself re-prices at
//!    `log λ = ±δ` — each arm through its own authoritative inner solve on the
//!    objective's own `√λ`-scaled target. The factor-wise #2231 receipt runs on
//!    a fixture WITHOUT pinned slots; this one runs where the half-line
//!    channels are live.

use super::*;
use crate::basis::EuclideanPatchEvaluator;
use gam_terms::latent::LatentManifold;
use ndarray::{Array1, Array2, ArrayView2, array, s};
use std::sync::Arc;

const LO: f64 = -1.0;
const HI: f64 = 1.0;

fn interval_fixture() -> (SaeManifoldTerm, Array2<f64>, SaeManifoldRho) {
    interval_fixture_with_gram(|width| Array2::<f64>::eye(width))
}

/// #2822 — the same interval fixture at a caller-provided reference gram, so a
/// rank-deficient roughness can be installed without forking the generator.
fn interval_fixture_with_gram(
    gram: impl FnOnce(usize) -> Array2<f64>,
) -> (SaeManifoldTerm, Array2<f64>, SaeManifoldRho) {
    let n = 8usize;
    let p = 2usize;
    let evaluator = Arc::new(EuclideanPatchEvaluator::new(1, 2).expect("patch basis"));
    // Generating latent: three rows sit beyond the interval's upper end, so the
    // fitted coordinates of those rows are pushed onto `hi` with `g < 0` there.
    let truth: [f64; 8] = [-0.7, -0.3, 0.1, 0.4, 1.6, 1.8, 2.0, 0.8];
    let coords = Array2::<f64>::from_shape_fn((n, 1), |(row, _)| 0.8 * truth[row].clamp(-0.9, 0.9));
    let (phi, jet) = evaluator.evaluate(coords.view()).expect("coords evaluate");
    let width = phi.ncols();
    let decoder = Array2::<f64>::from_shape_fn((width, p), |(b, o)| {
        [[0.1, -0.2], [1.0, 0.6], [0.2, -0.3]][b][o]
    });
    let mut target = Array2::<f64>::zeros((n, p));
    for row in 0..n {
        let s = truth[row];
        for o in 0..p {
            target[[row, o]] = decoder[[0, o]]
                + decoder[[1, o]] * s
                + decoder[[2, o]] * s * s
                + 0.03 * (1.7 * row as f64 + 0.9 * o as f64).sin();
        }
    }
    let atom = SaeManifoldAtom::new_with_provided_function_gram(
        "interval".to_string(),
        SaeAtomBasisKind::EuclideanPatch,
        1,
        phi,
        jet,
        decoder,
        gram(width),
    )
    .expect("atom shapes agree")
    .with_basis_second_jet(evaluator);
    let assignment = SaeAssignment::from_blocks_with_mode_and_manifolds(
        Array2::<f64>::zeros((n, 1)),
        vec![coords],
        vec![LatentManifold::Interval { lo: LO, hi: HI }],
        AssignmentMode::softmax(1.0),
    )
    .expect("assignment");
    let term = SaeManifoldTerm::new(vec![atom], assignment).expect("term");
    let rho = SaeManifoldRho::new(0.0, 1.0, vec![array![-3.0]]);
    (term, target, rho)
}

/// The fixture converged at its seed `ρ`, the state every #4077 half-line check
/// reads (mirrors `converged_interval_state` in `tests_interval_active_bound_3438`).
fn converged_interval_state() -> (SaeManifoldTerm, Array2<f64>, SaeManifoldRho) {
    let (mut term, target, rho) = interval_fixture();
    term.penalized_quasi_laplace_criterion_with_cache(
        target.view(),
        &rho,
        None,
        60,
        0.4,
        1.0e-8,
        1.0e-8,
    )
    .expect("the criterion prices the interval fixture");
    (term, target, rho)
}

/// #2822 — the interval fixture with a rank-deficient reference gram whose
/// null space SURVIVES production's entry stages:
///
/// `prepare_entry_stages` (construction.rs) runs the #1117 data-supported
/// basis reduction before every criterion built over the supplied state; it
/// screens the weighted data Gram `G_k = Φ_kᵀ diag(a_k²) Φ_k` and
/// reparametrizes any atom whose Gram is rank-deficient onto the span above
/// `SAE_MANIFOLD_SPECTRAL_RANK_CUTOFF`, contracting the penalty to `QᵀSQ`.
/// A planted null survives iff it lies in that span — and on this fixture the
/// Gram is numerically rank 2/3, with the data-null direction mixing every
/// basis axis, so an AXIS-ALIGNED planted null (span{1}, span{s}, span{s²}
/// were each tried) is generically absorbed and `QᵀSQ` comes back full rank:
/// the hand-derived `M_null` assert caught exactly that (the fold-in then
/// correctly prices `M_null = 0` for the reduced model — the receipt doing
/// its job).
///
/// So the null is planted on the TOP eigenvector of the production Gram
/// itself — the maximally data-supported direction, provably retained by any
/// cutoff-relative reduction — computed here through the SAME accumulator the
/// reduction reads (`empty_decoder_gram_accumulator` +
/// `accumulate_decoder_gram`), then `S = I − vvᵀ`. Exactly one null survives
/// whether the reduction fires (`2·(2−1)`) or not (`2·(3−2)`): the
/// hand-derived `M_null = r_k·1` is reduction-invariant.
fn rank_deficient_interval_fixture() -> (SaeManifoldTerm, Array2<f64>, SaeManifoldRho) {
    let (probe, _, _) = interval_fixture_with_gram(|width| Array2::<f64>::eye(width));
    let mut grams = probe.empty_decoder_gram_accumulator();
    probe
        .accumulate_decoder_gram(&mut grams)
        .expect("the probe term accumulates its decoder gram");
    let mut gram = grams
        .first()
        .expect("the probe term carries the fixture atom")
        .clone();
    for i in 0..gram.nrows() {
        for j in 0..i {
            let sym = 0.5 * (gram[[i, j]] + gram[[j, i]]);
            gram[[i, j]] = sym;
            gram[[j, i]] = sym;
        }
    }
    let (evals, evecs) = gram
        .eigh(Side::Lower)
        .expect("the fixture's data gram eigendecomposes");
    let top = evals
        .iter()
        .enumerate()
        .max_by(|x, y| x.1.partial_cmp(y.1).expect("finite eigenvalues"))
        .expect("the data gram has a spectrum")
        .0;
    let v = evecs.column(top).to_owned();
    interval_fixture_with_gram(move |width| {
        let mut planted = Array2::<f64>::eye(width);
        for i in 0..width {
            for j in 0..width {
                planted[[i, j]] -= v[i] * v[j];
            }
        }
        planted
    })
}

/// The rank-deficient fixture converged at its seed `ρ` — the state the
/// assembly receipt below re-prices. The structural asserts pin the
/// hand-derivation: exactly the one planted null survives the entry stages,
/// and no decoder frame re-profiles the border (the derived `M_null = 2`
/// assumes `r_k = output_dim = 2`).
fn converged_rank_deficient_penalty_state() -> (SaeManifoldTerm, Array2<f64>, SaeManifoldRho) {
    let (mut term, target, rho) = rank_deficient_interval_fixture();
    term.penalized_quasi_laplace_criterion_with_cache(
        target.view(),
        &rho,
        None,
        60,
        0.4,
        1.0e-8,
        1.0e-8,
    )
    .expect("the criterion prices the rank-deficient interval fixture");
    let rank_s = SaeManifoldTerm::symmetric_rank(term.atoms[0].smooth_penalty())
        .expect("the fixture's penalty has a symmetric rank");
    let m_k = term.atoms[0].smooth_penalty().nrows();
    assert_eq!(
        rank_s + 1,
        m_k,
        "exactly the one planted null (the top data-Gram direction) may survive the entry stages"
    );
    assert_eq!(
        term.atoms[0].border_frame_rank(),
        2,
        "the decoder frame re-profiled the border; the hand-derived M_null = 2·1 assumes r_k = 2"
    );
    (term, target, rho)
}

/// #2822 — a TWO-ATOM interval fixture at caller-provided per-atom reference
/// grams, so the fold-in's per-atom SUM can be priced at distinct per-atom
/// null counts. Atom A carries the single-atom fixture's truth (rows 4–6
/// beyond `hi`); atom B mirrors it (rows 1–3 beyond), so BOTH atoms pin bound
/// slots at the converged state. Zero logits keep the softmax weights at the
/// canonicalizer's exact ½/½ (`canonicalize_softmax_logits` pins the last
/// column to 0), and the target is the atoms' exact additive mixture
/// `Σ_k a_k·Φ_k B_k` plus the same small sine perturbation.
///
/// The decoders are CHANNEL-SEPARATED (atom A's response lives on output 0,
/// atom B's on output 1) — a cosmetic-looking choice that is load-bearing:
/// with both decoders spread over both outputs, the rank-1-penalized atom B
/// chased the ½/½ mixture target, its coordinates collapsed mid-fit, and a
/// stage re-entering `prepare_entry_stages` snapshotted a numerically rank-2
/// data Gram — the #1117 reduction fired and PERMANENTLY contracted the atom
/// (wrapped evaluator: the contraction survives every basis refresh), taking
/// one planted null with it. Channel separation keeps each atom's projection
/// of the mixture on its own signal, the coordinates stay spread, the data
/// Gram stays rank 3, and no reduction fires.
fn two_atom_interval_fixture_with_grams(
    gram_a: impl FnOnce(usize) -> Array2<f64>,
    gram_b: impl FnOnce(usize) -> Array2<f64>,
) -> (SaeManifoldTerm, Array2<f64>, SaeManifoldRho) {
    let n = 8usize;
    let p = 2usize;
    let evaluator = Arc::new(EuclideanPatchEvaluator::new(1, 2).expect("patch basis"));
    let truth_a: [f64; 8] = [-0.7, -0.3, 0.1, 0.4, 1.6, 1.8, 2.0, 0.8];
    let truth_b: [f64; 8] = [0.8, 2.0, 1.8, 1.6, 0.4, 0.1, -0.3, -0.7];
    let coords_a =
        Array2::<f64>::from_shape_fn((n, 1), |(row, _)| 0.8 * truth_a[row].clamp(-0.9, 0.9));
    let coords_b =
        Array2::<f64>::from_shape_fn((n, 1), |(row, _)| 0.8 * truth_b[row].clamp(-0.9, 0.9));
    let (phi_a, jet_a) = evaluator
        .evaluate(coords_a.view())
        .expect("coords evaluate");
    let (phi_b, jet_b) = evaluator
        .evaluate(coords_b.view())
        .expect("coords evaluate");
    let width_a = phi_a.ncols();
    let width_b = phi_b.ncols();
    let decoder_a = Array2::<f64>::from_shape_fn((width_a, p), |(b, o)| {
        [[0.12, 0.01], [1.0, 0.03], [0.25, -0.02]][b][o]
    });
    let decoder_b = Array2::<f64>::from_shape_fn((width_b, p), |(b, o)| {
        [[0.02, -0.15], [-0.03, 0.7], [0.01, -0.3]][b][o]
    });
    let mut target = Array2::<f64>::zeros((n, p));
    for row in 0..n {
        let (s_a, s_b) = (truth_a[row], truth_b[row]);
        for o in 0..p {
            let decode = |d: &Array2<f64>, s: f64| d[[0, o]] + d[[1, o]] * s + d[[2, o]] * s * s;
            target[[row, o]] = 0.5 * decode(&decoder_a, s_a)
                + 0.5 * decode(&decoder_b, s_b)
                + 0.03 * (1.7 * row as f64 + 0.9 * o as f64).sin();
        }
    }
    let atom_a = SaeManifoldAtom::new_with_provided_function_gram(
        "interval_a".to_string(),
        SaeAtomBasisKind::EuclideanPatch,
        1,
        phi_a,
        jet_a,
        decoder_a,
        gram_a(width_a),
    )
    .expect("atom A shapes agree")
    .with_basis_second_jet(evaluator.clone());
    let atom_b = SaeManifoldAtom::new_with_provided_function_gram(
        "interval_b".to_string(),
        SaeAtomBasisKind::EuclideanPatch,
        1,
        phi_b,
        jet_b,
        decoder_b,
        gram_b(width_b),
    )
    .expect("atom B shapes agree")
    .with_basis_second_jet(evaluator);
    let assignment = SaeAssignment::from_blocks_with_mode_and_manifolds(
        Array2::<f64>::zeros((n, 2)),
        vec![coords_a, coords_b],
        vec![
            LatentManifold::Interval { lo: LO, hi: HI },
            LatentManifold::Interval { lo: LO, hi: HI },
        ],
        AssignmentMode::softmax(1.0),
    )
    .expect("assignment");
    let term = SaeManifoldTerm::new(vec![atom_a, atom_b], assignment).expect("term");
    // One ARD entry per atom (`log_ard.len()` is the atom count the ρ
    // constructor broadcasts over).
    let rho = SaeManifoldRho::new(0.0, 1.0, vec![array![-3.0], array![-3.0]]);
    (term, target, rho)
}

/// #2822 — the two-atom fixture with rank-deficient penalties planted on each
/// atom's OWN data-supported directions: atom A nulls the TOP eigenvector of
/// its weighted Gram `G_A`, atom B the top TWO of `G_B`, each computed
/// through the same `accumulate_decoder_gram` accumulator the #1117
/// reduction reads (so the planted nulls provably survive it). The per-atom
/// fold-in then prices `M_null = r_A·1 + r_B·2 = 2 + 4 = 6` — a SUM no
/// single-atom install can produce, which is the point: with one atom,
/// `null_dims += …` inside the fold-in loop is indistinguishable from `=`,
/// and a dropped or double-counted atom passes. Distinct per-atom counts
/// (1 vs 2) also catch a swapped accumulation order.
fn two_atom_rank_deficient_interval_fixture() -> (SaeManifoldTerm, Array2<f64>, SaeManifoldRho) {
    let eye = |width: usize| Array2::<f64>::eye(width);
    // Converge an identity-gram probe FIRST: `prepare_entry_stages` seeds the
    // coords by decoder projection BEFORE the #1117 reduction screens each
    // atom's weighted Gram, so the data-supported span that decides a null's
    // survival lives at the FITTED state, not at the seed state the fixture
    // hands over — planting atom B's two-dim null plane on the SEED Gram lost
    // one null to a reduction firing at the moved state (the single-atom
    // fixture never hit this: its one planted null rides the top eigenvector,
    // the most rotation-robust direction). Planting on the converged probe's
    // Grams aligns each null space with the span the final reduction sees:
    // whether the reduction fires or not, exactly the planted count survives.
    let (mut probe, probe_target, probe_rho) = two_atom_interval_fixture_with_grams(eye, eye);
    probe
        .penalized_quasi_laplace_criterion_with_cache(
            probe_target.view(),
            &probe_rho,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .expect("the identity-gram probe converges before planting");
    let mut grams = probe.empty_decoder_gram_accumulator();
    probe
        .accumulate_decoder_gram(&mut grams)
        .expect("the probe term accumulates both atoms' decoder grams");
    assert_eq!(
        grams.len(),
        2,
        "the two-atom probe must carry one Gram accumulator per atom"
    );
    let symmetrized_eig = |gram: &Array2<f64>| -> (Array1<f64>, Array2<f64>) {
        let mut sym = gram.clone();
        for i in 0..sym.nrows() {
            for j in 0..i {
                let value = 0.5 * (sym[[i, j]] + sym[[j, i]]);
                sym[[i, j]] = value;
                sym[[j, i]] = value;
            }
        }
        sym.eigh(Side::Lower)
            .expect("the fixture's data gram eigendecomposes")
    };
    // Atom A: null the TOP eigenvector of its own Gram (one null).
    let (evals_a, evecs_a) = symmetrized_eig(&grams[0]);
    let top_a = evals_a
        .iter()
        .enumerate()
        .max_by(|x, y| x.1.partial_cmp(y.1).expect("finite eigenvalues"))
        .expect("the data gram has a spectrum")
        .0;
    let v_a = evecs_a.column(top_a).to_owned();
    // Atom B: null the top TWO eigenvectors of its own Gram (two nulls — a
    // count distinct from atom A's, so the SUM is unambiguous about which
    // atom contributed which term).
    let (evals_b, evecs_b) = symmetrized_eig(&grams[1]);
    let mut order_b: Vec<usize> = (0..evals_b.len()).collect();
    order_b.sort_by(|&x, &y| {
        evals_b[y]
            .partial_cmp(&evals_b[x])
            .expect("finite eigenvalues")
    });
    let v_b1 = evecs_b.column(order_b[0]).to_owned();
    let v_b2 = evecs_b.column(order_b[1]).to_owned();
    two_atom_interval_fixture_with_grams(
        move |width| {
            let mut planted = Array2::<f64>::eye(width);
            for i in 0..width {
                for j in 0..width {
                    planted[[i, j]] -= v_a[i] * v_a[j];
                }
            }
            planted
        },
        move |width| {
            let mut planted = Array2::<f64>::eye(width);
            for i in 0..width {
                for j in 0..width {
                    planted[[i, j]] -= v_b1[i] * v_b1[j] + v_b2[i] * v_b2[j];
                }
            }
            planted
        },
    )
}

/// The two-atom rank-deficient fixture converged at its seed ρ, with the
/// hand-derivation pinned PER ATOM: atom A retains exactly its one planted
/// null, atom B exactly its two, both at the unre-profiled border frame
/// `r_k = 2` — so the hand-derived sum is `M_null = 2·1 + 2·2 = 6`.
fn converged_two_atom_rank_deficient_state() -> (SaeManifoldTerm, Array2<f64>, SaeManifoldRho) {
    let (mut term, target, rho) = two_atom_rank_deficient_interval_fixture();
    term.penalized_quasi_laplace_criterion_with_cache(
        target.view(),
        &rho,
        None,
        60,
        0.4,
        1.0e-8,
        1.0e-8,
    )
    .expect("the criterion prices the two-atom rank-deficient interval fixture");
    for (k, planted) in [1usize, 2usize].iter().enumerate() {
        let rank_s = SaeManifoldTerm::symmetric_rank(term.atoms[k].smooth_penalty())
            .expect("the fixture's penalty has a symmetric rank");
        let m_k = term.atoms[k].smooth_penalty().nrows();
        assert_eq!(
            rank_s + planted,
            m_k,
            "atom {k}: exactly its {planted} planted null(s) may survive the entry stages"
        );
        assert_eq!(
            term.atoms[k].border_frame_rank(),
            2,
            "atom {k}: the decoder frame re-profiled the border; the hand-derived M_null = 2·1 + 2·2 assumes r_k = 2"
        );
    }
    (term, target, rho)
}

/// The fitted state's `B` system and its evidence factor.
fn fitted_cache(
    term: &mut SaeManifoldTerm,
    target: &Array2<f64>,
    rho: &SaeManifoldRho,
) -> ArrowFactorCache {
    let system = term
        .assemble_arrow_schur(target.view(), rho, None)
        .expect("the inner system assembles at the fitted state");
    let options = term.evidence_factor_options();
    let (_, _, cache) = solve_arrow_newton_step_with_options(&system, 0.0, 0.0, &options)
        .expect("the evidence factor holds at the fitted state");
    cache
}

/// The term moved by `scale·d` over the inner coordinates `(t, β)` — one
/// coordinate per row for `t`, the basis-major decoder for `β` — with the basis
/// refreshed at the displaced coordinates, so every operand the half-line mass
/// reads moves with the state.
fn displaced(term: &SaeManifoldTerm, d: &SaeArrowVector, scale: f64) -> SaeManifoldTerm {
    let mut moved = term.clone();
    let coords = moved.assignment.coords[0].as_matrix();
    let coordinate_step =
        Array2::from_shape_vec(coords.dim(), d.t.to_vec()).expect("one coordinate per row");
    moved.assignment.coords[0] = LatentCoordValues::from_matrix_with_manifold(
        (&coords + &(coordinate_step * scale)).view(),
        LatentIdMode::None,
        LatentManifold::Interval { lo: LO, hi: HI },
    );
    let decoder = moved.atoms[0].decoder_coefficients().clone();
    let decoder_step =
        Array2::from_shape_vec(decoder.dim(), d.beta.to_vec()).expect("basis-major decoder");
    moved.atoms[0]
        .set_decoder_coefficients(&decoder + &(decoder_step * scale))
        .expect("the decoder keeps its shape");
    moved
        .refresh_basis_from_current_coords()
        .expect("the basis refreshes at the displaced coordinates");
    moved
}

/// The pinned slots' `Σ_u c_u` in full `log|A|` units, at the term's state.
fn half_line_mass(
    term: &SaeManifoldTerm,
    rho: &SaeManifoldRho,
    target: ArrayView2<'_, f64>,
    cache: &ArrowFactorCache,
) -> f64 {
    term.pinned_half_line_slots(rho, target, cache)
        .expect("half-line operands")
        .iter()
        .map(|slot| slot.log_det_correction())
        .sum()
}

/// #4077 — the θ-adjoint channel is the inner-coordinate derivative of the
/// half-line mass, in FULL `log|A|` units, with the gradient leg the raw
/// curvature rows and the σ-leg the weight-adjoint.
#[test]
fn half_line_theta_adjoint_is_the_inner_coordinate_derivative_4077() {
    let (mut term, target, rho) = converged_interval_state();
    let cache = fitted_cache(&mut term, &target, &rho);
    let slots = term
        .pinned_half_line_slots(&rho, target.view(), &cache)
        .expect("half-line operands");
    assert!(!slots.is_empty(), "no slot is pinned at the fitted state");
    let Some((_, gamma)) = term
        .pinned_half_line_channels(&rho, target.view(), &cache)
        .expect("the channels price at the fitted state")
    else {
        panic!("the fitted state pins slots, so the channels must be Some");
    };

    // A deterministic direction over `(t, β)`, ZERO on the pinned slots: the
    // production IFT response is projected to zero there, so the adjoint's
    // components on those coordinates are never contracted against motion.
    let pinned_rows: Vec<usize> = term
        .last_pinned_bound_slots
        .iter()
        .map(|&(row, _)| row)
        .collect();
    let mut d = SaeArrowVector {
        t: Array1::from_shape_fn(term.n_obs(), |row| {
            (pinned_rows.contains(&row))
                .then(|| 0.0)
                .unwrap_or(0.7 - 0.11 * row as f64)
        }),
        beta: Array1::from_shape_fn(cache.k, |j| 0.31 - 0.07 * j as f64),
    };
    // Normalise so `‖d‖_∞ = 1`: the step sizes below are in state units.
    let direction_scale =
        d.t.iter()
            .chain(d.beta.iter())
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
    d.t.mapv_inplace(|value| value / direction_scale);
    d.beta.mapv_inplace(|value| value / direction_scale);

    let mass =
        |scale: f64| half_line_mass(&displaced(&term, &d, scale), &rho, target.view(), &cache);
    let operand = |scale: f64| {
        displaced(&term, &d, scale)
            .pinned_half_line_slots(&rho, target.view(), &cache)
            .expect("half-line operands at the displaced state")
    };
    let richardson = |coarse: f64, fine: f64| ((4.0 * fine - coarse) / 3.0, (coarse - fine).abs());
    let fd = |eps: f64, probe: &dyn Fn(f64) -> f64| (probe(eps) - probe(-eps)) / (2.0 * eps);
    let step = 1.0e-4_f64;
    let (mass_fd, mass_spread) = richardson(fd(step, &mass), fd(0.5 * step, &mass));
    let gamma_dot_d = gamma.t.dot(&d.t) + gamma.beta.dot(&d.beta);

    // 1. The vector claim: the FULL-units derivative of `Σ_u c_u` along `d`.
    println!(
        "[#4077 θ-adjoint] ⟨gamma, d⟩ = {gamma_dot_d:.12e}, FD of Σc_u = {mass_fd:.12e} \
         (spread {mass_spread:.3e})"
    );
    let mass_tolerance = 10.0 * mass_spread + 1.0e-6 * mass_fd.abs().max(1.0);
    assert!(
        (gamma_dot_d - mass_fd).abs() <= mass_tolerance,
        "the θ-adjoint {gamma_dot_d} is not the full-units inner derivative of the \
         half-line mass {mass_fd} (|Δ| = {:.3e}, tolerance {mass_tolerance:.3e})",
        (gamma_dot_d - mass_fd).abs()
    );

    // 2. The per-slot gradient-leg Jacobian at the GENUINELY pinned slots, and
    //    the σ-leg by subtraction (leg 3).
    let plus = operand(step);
    let minus = operand(-step);
    let mut gradient_leg = 0.0_f64;
    let mut sigma_leg_fd = 0.0_f64;
    for (position, slot) in slots.iter().enumerate() {
        let dg_fd = (plus[position].gradient - minus[position].gradient) / (2.0 * step);
        let d_sigma_fd = (plus[position].curvature - minus[position].curvature) / (2.0 * step);
        let border_dot: f64 = slot
            .border_curvature
            .iter()
            .zip(d.beta.iter())
            .map(|(&(_, value), &step_value)| value * step_value)
            .sum();
        // `row_curvature` is ROW-LOCAL (`q` entries); the joint offset is the
        // row's block start, exactly where the channels scatter it
        // (`theta.t[base + other]`).
        let base = cache.row_offsets[slot.row];
        let q = slot.row_curvature.len();
        let dg_analytic = slot.row_curvature.dot(&d.t.slice(s![base..base + q])) + border_dot;
        println!(
            "[#4077 θ-adjoint] slot {}: dg FD {dg_fd:.12e} vs rows {dg_analytic:.12e}; \
             dσ FD {d_sigma_fd:.12e} (κ₂+κ₁² = {:.12e})",
            slot.index,
            slot.curvature_coefficient()
        );
        let gradient_tolerance = 1.0e-6 * dg_fd.abs().max(1.0e-3);
        assert!(
            (dg_fd - dg_analytic).abs() <= gradient_tolerance,
            "slot {}: the raw curvature rows are not the Jacobian of g_u: FD {dg_fd:.12e} \
             vs analytic {dg_analytic:.12e}",
            slot.index
        );
        gradient_leg += slot.gradient_coefficient() * dg_fd;
        sigma_leg_fd += slot.curvature_coefficient() * d_sigma_fd;
    }

    // 3. The σ-leg by subtraction: what the weight-adjoint must have contributed.
    let sigma_leg_analytic = gamma_dot_d - gradient_leg;
    println!(
        "[#4077 θ-adjoint] σ-leg by subtraction {sigma_leg_analytic:.12e} vs FD \
         {sigma_leg_fd:.12e}; gradient leg {gradient_leg:.12e}"
    );
    let sigma_tolerance = 10.0 * mass_spread + 1.0e-6 * sigma_leg_fd.abs().max(1.0e-3);
    assert!(
        (sigma_leg_analytic - sigma_leg_fd).abs() <= sigma_tolerance,
        "the weight-adjoint σ-leg {sigma_leg_analytic} is not Σ(κ₂+κ₁²)·dσ = {sigma_leg_fd} \
         (|Δ| = {:.3e})",
        (sigma_leg_analytic - sigma_leg_fd).abs()
    );
}

/// #2231/#4077 — with crosscoder pricing spans installed, the span leg's `1.5`
/// probe reads `∂σ_u/∂log λ` exactly (affine target, `c = √λ`), and the block's
/// implicit right-hand side carries `∂g_u/∂log λ` on the pinned slots.
#[test]
fn crosscoder_span_leg_prices_exact_sigma_and_gradient_derivatives_4077() {
    let (mut term, target, mut rho) = converged_interval_state();
    let p = target.ncols();
    let cache = fitted_cache(&mut term, &target, &rho);
    let base = term
        .pinned_half_line_slots(&rho, target.view(), &cache)
        .expect("half-line operands");
    assert!(!base.is_empty(), "no slot is pinned at the fitted state");

    // One crosscoder block over every output column, weight `λ = 1`
    // (`log λ = 0`), exactly as the outer objective installs pricing spans.
    rho.log_lambda_block = vec![0.0];
    term.crosscoder_pricing_spans = Some((0, vec![p]));
    let block = rho.block_flat_range().start;
    let Some((trace, _)) = term
        .pinned_half_line_channels(&rho, target.view(), &cache)
        .expect("the channels price with spans installed")
    else {
        panic!("the fitted state pins slots, so the channels must be Some");
    };

    // The block's target columns scaled by `factor`, everything else fixed.
    let scaled = |factor: f64| {
        let mut shifted = target.clone();
        shifted
            .slice_mut(s![.., 0..p])
            .mapv_inplace(|value| factor * value);
        term.pinned_half_line_slots(&rho, shifted.view(), &cache)
            .expect("half-line operands at the scaled target")
    };
    // `c = 1 ± δ/2` moves `log λ` by `±δ` (c = √λ), so the central difference
    // over `2δ` IS `∂/∂log λ` — with the affineness making it exact to rounding.
    let delta = 1.0e-6_f64;
    let plus = scaled(1.0 + delta / 2.0);
    let minus = scaled(1.0 - delta / 2.0);
    let moved = scaled(1.5);

    let mut probe_gap = 0.0_f64;
    let mut sigma_leg = 0.0_f64;
    let mut gradient_leg_fd = 0.0_f64;
    for (position, slot) in base.iter().enumerate() {
        let d_sigma_fd = (plus[position].curvature - minus[position].curvature) / (2.0 * delta);
        let d_sigma_probe = moved[position].curvature - slot.curvature;
        println!(
            "[#4077 span] slot {}: ∂σ/∂log λ probe {d_sigma_probe:.12e} vs FD {d_sigma_fd:.12e}",
            slot.index
        );
        let sigma_scale = d_sigma_fd.abs().max(1.0e-6);
        assert!(
            (d_sigma_probe - d_sigma_fd).abs() <= 1.0e-7 * sigma_scale,
            "slot {}: the 1.5 probe {d_sigma_probe} is not ∂σ/∂log λ = {d_sigma_fd}",
            slot.index
        );
        probe_gap = probe_gap.max((d_sigma_probe - d_sigma_fd).abs());
        sigma_leg += 0.5 * slot.curvature_coefficient() * d_sigma_fd;

        let d_gradient_fd = (plus[position].gradient - minus[position].gradient) / (2.0 * delta);
        gradient_leg_fd += 0.5 * slot.gradient_coefficient() * d_gradient_fd;
    }

    // The trace's block entry is the criterion-unit σ-leg (and nothing else:
    // no prior operator owns a block coordinate).
    println!(
        "[#4077 span] trace[block] = {:.12e}, σ-leg FD {sigma_leg:.12e} (max probe gap \
         {probe_gap:.3e}); gradient leg FD {gradient_leg_fd:.12e}",
        trace[block]
    );
    let trace_tolerance = 1.0e-7 * sigma_leg.abs().max(1.0e-6);
    assert!(
        (trace[block] - sigma_leg).abs() <= trace_tolerance,
        "trace[block] {} is not the span σ-leg {} (|Δ| = {:.3e})",
        trace[block],
        sigma_leg,
        (trace[block] - sigma_leg).abs()
    );

    // The block's implicit right-hand side carries `∂g_u/∂log λ` on the pinned
    // slots — the entries the outer gradient's half-line leg multiplies.
    let rhs = term
        .crosscoder_block_ift_rhs(&cache, target.view(), 0..p)
        .expect("the block implicit right-hand side");
    for (position, slot) in base.iter().enumerate() {
        let d_gradient_fd = (plus[position].gradient - minus[position].gradient) / (2.0 * delta);
        let rhs_entry = rhs.t[slot.index];
        println!(
            "[#4077 span] slot {}: rhs ∂g/∂log λ {rhs_entry:.12e} vs FD {d_gradient_fd:.12e}",
            slot.index
        );
        let rhs_tolerance = 1.0e-6 * d_gradient_fd.abs().max(1.0e-3);
        assert!(
            (rhs_entry - d_gradient_fd).abs() <= rhs_tolerance,
            "slot {}: the block rhs entry {rhs_entry} is not ∂g_u/∂log λ = {d_gradient_fd}",
            slot.index
        );
    }
}

/// #4077/#2231 — the COMPLETE block-coordinate gradient is the derivative of
/// the value the objective itself re-prices.
///
/// `log λ` enters the reported cost through the target scaling `√λ·Y` (applied
/// by `fit_at_fixed_rho`'s authoritative lane), the change-of-variables
/// Jacobian `−(n·p_ℓ/2)·log λ_ℓ`, and the inner re-solve — and the analytic
/// entry assembles four channels ([`outer_objective`] documents them at the
/// `block_log_lambda_gradient` doc): the envelope data derivative `D_ℓ`, the
/// Jacobian `−n·p_ℓ/2`, the `½tr(A⁺∂A/∂log λ_ℓ)` trace, and the implicit
/// `−½·Γᵀθ̂_ρ` adjoint — the last two carrying the half-line legs this module's
/// other two receipts verified in isolation (the span σ-probe and the block
/// rhs entries). `tests_crosscoder_block_gradient_2231` checks the channels
/// factor-wise at a frozen state WITHOUT pinned slots; here the state pins
/// slots (the half-line channels are live), each perturbed arm runs its own
/// authoritative inner solve, and the central difference of the reported costs
/// meets the complete analytic entry in one shot.
///
/// [`outer_objective`]: super::outer_objective
#[test]
fn block_coordinate_complete_gradient_is_the_repriced_value_derivative_4077() {
    use super::tests_kappa_outer_gradient_2935::richardson;

    let (state, target, rho_seed) = converged_interval_state();
    let n = target.nrows() as f64;
    let p = target.ncols();
    let mut template = rho_seed.clone();
    template.log_lambda_block = vec![0.0];

    // One anchor column and one output relevance block, as #2231 installs.
    let mut objective = SaeManifoldOuterObjective::new(
        state.clone(),
        target.clone(),
        None,
        template.clone(),
        60,
        0.4,
        1.0e-8,
        1.0e-8,
    )
    .with_crosscoder_blocks(1, vec![p - 1])
    .expect("one anchor column and one output block");
    let baseline = objective.baseline_rho.clone();
    let block = baseline.block_flat_range().start;
    let flat = baseline
        .to_flat(&objective.term.assignment)
        .expect("the typed flat layout");

    // Base arm: re-price at log λ = 0 through the production lane.
    objective
        .fit_at_fixed_rho(flat.view())
        .expect("the base arm re-prices");
    let base_cost = objective
        .terminal_penalized_quasi_laplace_criterion
        .expect("the base arm prices a finite value");

    // The dense route re-prices the installed state; the Jacobian vanishes at
    // log λ = 0, so its cost must be the fixed-rho cost.
    let evaluation = objective
        .evaluate_outer_criterion_route(&baseline, true, false)
        .expect("the dense route prices the fitted state");
    assert!(
        (evaluation.cost - base_cost).abs() <= 1.0e-9 * base_cost.abs().max(1.0),
        "the dense route's cost {} and the fixed-rho cost {} disagree at log λ = 0",
        evaluation.cost,
        base_cost
    );
    // The state the gradient differentiates pins slots — the half-line
    // channels contribute to its block entry, they are not dormant here.
    let mut fitted = objective.term.clone();
    let cache = fitted_cache(&mut fitted, &target, &baseline);
    let pinned = fitted
        .pinned_half_line_slots(&baseline, target.view(), &cache)
        .expect("half-line operands at the fitted state");
    assert!(!pinned.is_empty(), "the re-priced state pins no slot");
    let analytic = objective
        .analytic_gradient_for_outer_evaluation(&baseline, &evaluation)
        .expect("the dense route differentiates the fitted state")[block];

    // FD arms: fresh objectives re-pricing at log λ = ±δ, each through its own
    // authoritative lane (own target scaling, own inner solve, own Jacobian).
    let repriced = |delta: f64| -> f64 {
        let mut arm = SaeManifoldOuterObjective::new(
            state.clone(),
            target.clone(),
            None,
            template.clone(),
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .with_crosscoder_blocks(1, vec![p - 1])
        .expect("one anchor column and one output block");
        let mut shifted = flat.clone();
        shifted[block] += delta;
        arm.fit_at_fixed_rho(shifted.view())
            .unwrap_or_else(|err| panic!("the arm at log λ = {delta} re-prices: {err}"));
        arm.terminal_penalized_quasi_laplace_criterion
            .unwrap_or_else(|| panic!("the arm at log λ = {delta} prices a finite value"))
    };
    let central = |delta: f64| (repriced(delta) - repriced(-delta)) / (2.0 * delta);
    let coarse = central(1.25e-2);
    let fine = central(6.25e-3);
    let (derivative, spread) = richardson(coarse, fine);
    println!(
        "[#4077 assembly] complete dV/dlog λ = {analytic:.12e}; re-priced FD {derivative:.12e} \
         (coarse {coarse:.12e}, fine {fine:.12e}, spread {spread:.3e}); base cost {base_cost:.9e}; \
         Jacobian channel −n·p_ℓ/2 = {}",
        -0.5 * n * (p - 1) as f64
    );
    let tolerance = 10.0 * spread + 1.0e-8 * derivative.abs().max(1.0);
    assert!(
        (analytic - derivative).abs() <= tolerance,
        "the complete block gradient {analytic} is not the re-priced value's log λ derivative \
         {derivative} (|Δ| = {}, tolerance {tolerance})",
        (analytic - derivative).abs()
    );
}

/// #2822/#4077 — the global-dispersion coordinate's COMPLETE gradient is
/// the derivative of the value the objective itself re-prices — the second
/// coordinate family of the assembly ladder.
///
/// `with_global_dispersion` installs the SAME four-channel assembly over a
/// different coordinate: one `log λ` over every output column (`p_x = 0`, no
/// anchor column), and a Jacobian that prices the flat-prior decoder
/// directions the change of variables does not normalize
/// (`M_null = extra + Σ_k r_k·(M_k − rank S_k)`, folded in at install from the
/// atoms — `with_crosscoder_blocks` prices null dims as 0).
/// `tests_crosscoder_block_gradient_2231` checks this family's dense/streaming
/// route parity at one frozen state; the crosscoder family's assembly receipt
/// is the test above. Here the #2822 coordinate is verified at the assembly
/// level at TWO installs: this fixture's atoms price `Σ_k r_k·(M_k − rank S_k)
/// = 0` (a full-rank penalty), so the second pass adds `extra_null_dims = 1`
/// — the peeled-per-column-mean semantic the builder's doc names — to run the
/// Jacobian's null-dims channel at a nonzero value (a hardcoded 0 there
/// passes the crosscoder family, whose null dims are all 0, but not this
/// arm). Both passes pin slots (the half-line channels ride the global
/// coordinate too, not only a per-column block), each perturbed arm re-scales
/// the whole target and re-runs its own authoritative inner solve, and the
/// central difference of the reported costs meets the complete analytic entry
/// in one shot.
#[test]
fn global_dispersion_complete_gradient_is_the_repriced_value_derivative_2822() {
    assert_global_dispersion_complete_gradient_is_repriced_derivative(
        converged_interval_state(),
        60,
        0,
        0.0,
        "M_null = 0",
    );
    assert_global_dispersion_complete_gradient_is_repriced_derivative(
        converged_interval_state(),
        60,
        1,
        1.0,
        "one peeled-mean null dim",
    );
}

/// #2822 — the per-atom fold-in `r_k·(M_k − rank S_k)` at a GENUINELY
/// rank-deficient penalty: the fixture's gram `I − vvᵀ`, with `v` the TOP
/// eigenvector of the production data Gram, carries a one-dimensional null
/// space planted on the maximally data-supported direction — so it survives
/// the #1117 data-supported basis reduction (see the fixture's doc for the
/// axis-aligned attempts that did not) — and `with_global_dispersion` prices
/// `M_null = 2·1 = 2` from the atoms alone, no `extra_null_dims`. The FD
/// receipt verifies value≡gradient at that install, the exact `M_null == 2`
/// (then `3` with one peeled-mean dim beside the geometric null) checks the
/// fold-in against hand-derived geometry, and the two analytic entries over
/// identical states differ by exactly the one null-dim channel's `+0.5` —
/// the same isolation #4608 observed by print, now asserted on top of a
/// geometric null space rather than a constant.
#[test]
fn global_dispersion_gradient_prices_the_penalty_null_space_2822() {
    let geometric = assert_global_dispersion_complete_gradient_is_repriced_derivative(
        converged_rank_deficient_penalty_state(),
        60,
        0,
        2.0,
        "geometric penalty null space",
    );
    let beside_geometric = assert_global_dispersion_complete_gradient_is_repriced_derivative(
        converged_rank_deficient_penalty_state(),
        60,
        1,
        3.0,
        "one peeled-mean null dim beside the geometric null space",
    );
    assert!(
        (beside_geometric - geometric - 0.5).abs() <= 1.0e-12,
        "one extra null dim shifts dV/dlog λ by {:+e}, not the Jacobian channel's exact +0.5 \
         ({geometric:.12e} → {beside_geometric:.12e} over identical states)",
        beside_geometric - geometric - 0.5
    );
}

/// #2822 — the per-atom fold-in SUM, at the VALUE level, on the envelope lane
/// alone. Two atoms with DISTINCT planted null counts (one and two) at the
/// unre-profiled frame `r_k = 2` price `M_null = 2·1 + 2·2 = 6` from the
/// atoms — the fixture's structural asserts pin each atom's surviving null
/// count individually, so a fold-in that overwrote instead of accumulated,
/// dropped an atom, or swapped the per-atom counts fails them.
///
/// The value receipt isolates the null-dims channel exactly: installs at
/// `extra_null_dims = e` and `e' > e` have BIT-IDENTICAL inner fits (`e`
/// only enters the Jacobian fold-in, never the criterion the fit optimizes),
/// so the central difference of each install's re-priced value differs by
/// exactly `+0.5·(e' − e)` — the Jacobian channel `−(n·p − M_null)/2`'s null
/// slope, measured through the production value lane (`fit_at_fixed_rho`,
/// each arm its own authoritative inner solve at `√λ`-scaled target).
///
/// Why not the complete analytic-gradient receipt (#4609's shape): on this
/// fixture the DENSE route (`evaluate_outer_criterion_route`) re-solves from
/// the restored state and lands ~5.6 above the envelope's discovered basin at
/// inner budget 60 (~1.8 at 120, and at 400 the deeper walk stalls on the
/// shallow valley the rank-1 penalty leaves — the engine's fail-closed
/// refusal, KKT ‖g‖ ≈ 4× over tolerance). Two-atom mixtures genuinely expose
/// dense-vs-envelope basin divergence here; that is recorded as a finding for
/// the #3355 dead-basin lane, not papered over in this fixture.
#[test]
fn global_dispersion_value_prices_the_two_atom_null_sum_2822() {
    // One central difference per step size: the envelope lane's basin choice
    // can flip between FD arms on this fixture (the coarse and fine slopes
    // below need not agree — that is the recorded basin-divergence finding),
    // but the ISOLATION between installs at the SAME step size is exact,
    // because the installs' inner fits are bit-identical.
    let repriced_slopes = |extra_null_dims: usize| -> (f64, f64) {
        let (state, target, rho_seed) = converged_two_atom_rank_deficient_state();
        let mut template = rho_seed.clone();
        template.log_lambda_block = vec![0.0];
        let build = || {
            SaeManifoldOuterObjective::new(
                state.clone(),
                target.clone(),
                None,
                template.clone(),
                60,
                0.4,
                1.0e-8,
                1.0e-8,
            )
            .with_global_dispersion(extra_null_dims)
            .expect("one global dispersion coordinate over every column")
        };
        let objective = build();
        let baseline = objective.baseline_rho.clone();
        let block = baseline.block_flat_range().start;
        let flat = baseline
            .to_flat(&objective.term.assignment)
            .expect("the typed flat layout");
        let value_at = |delta: f64| -> f64 {
            let mut arm = build();
            let mut shifted = flat.clone();
            shifted[block] += delta;
            arm.fit_at_fixed_rho(shifted.view())
                .unwrap_or_else(|err| panic!("the arm at log λ = {delta} re-prices: {err}"));
            arm.terminal_penalized_quasi_laplace_criterion
                .unwrap_or_else(|| panic!("the arm at log λ = {delta} prices a finite value"))
        };
        let central = |delta: f64| (value_at(delta) - value_at(-delta)) / (2.0 * delta);
        let coarse = central(1.25e-2);
        let fine = central(6.25e-3);
        println!(
            "[#2822 two-atom value, extra = {extra_null_dims}] FD slopes: coarse {coarse:.12e}, \
             fine {fine:.12e} (basin flips between step sizes are the recorded divergence, \
             not a receipt input)"
        );
        (coarse, fine)
    };
    let (base_coarse, base_fine) = repriced_slopes(0);
    let (one_coarse, one_fine) = repriced_slopes(1);
    assert!(
        (one_coarse - base_coarse - 0.5).abs() <= 1.0e-9
            && (one_fine - base_fine - 0.5).abs() <= 1.0e-9,
        "one extra null dim shifts the value's log λ central difference by (coarse {:+e}, fine \
         {:+e}), not the Jacobian channel's exact +0.5 at BOTH step sizes over identical \
         two-atom fits ({base_coarse:.12e}/{base_fine:.12e} → {one_coarse:.12e}/{one_fine:.12e})",
        one_coarse - base_coarse - 0.5,
        one_fine - base_fine - 0.5
    );
}

fn assert_global_dispersion_complete_gradient_is_repriced_derivative(
    fixture: (SaeManifoldTerm, Array2<f64>, SaeManifoldRho),
    inner_budget: usize,
    extra_null_dims: usize,
    expected_m_null: f64,
    label: &str,
) -> f64 {
    use super::tests_kappa_outer_gradient_2935::richardson;

    let (state, target, rho_seed) = fixture;
    let n = target.nrows() as f64;
    let p = target.ncols();
    let mut template = rho_seed.clone();
    template.log_lambda_block = vec![0.0];

    // One log-noise-precision coordinate over every output column, as #2822
    // installs (p_x = 0; the whole target is the one block).
    let mut objective = SaeManifoldOuterObjective::new(
        state.clone(),
        target.clone(),
        None,
        template.clone(),
        inner_budget,
        0.4,
        1.0e-8,
        1.0e-8,
    )
    .with_global_dispersion(extra_null_dims)
    .expect("one global dispersion coordinate over every column");
    let baseline = objective.baseline_rho.clone();
    let block = baseline.block_flat_range().start;
    let flat = baseline
        .to_flat(&objective.term.assignment)
        .expect("the typed flat layout");

    // Base arm: re-price at log λ = 0 through the production lane.
    objective
        .fit_at_fixed_rho(flat.view())
        .expect("the base arm re-prices");
    let base_cost = objective
        .terminal_penalized_quasi_laplace_criterion
        .expect("the base arm prices a finite value");

    // The dense route re-prices the installed state; the Jacobian vanishes at
    // log λ = 0, so its cost must be the fixed-rho cost.
    let evaluation = objective
        .evaluate_outer_criterion_route(&baseline, true, false)
        .expect("the dense route prices the fitted state");
    assert!(
        (evaluation.cost - base_cost).abs() <= 1.0e-9 * base_cost.abs().max(1.0),
        "the dense route's cost {} and the fixed-rho cost {} disagree at log λ = 0",
        evaluation.cost,
        base_cost
    );
    // The state the gradient differentiates pins slots — the half-line
    // channels contribute to the global coordinate's entry, they are not
    // dormant here either.
    let mut fitted = objective.term.clone();
    let cache = fitted_cache(&mut fitted, &target, &baseline);
    let pinned = fitted
        .pinned_half_line_slots(&baseline, target.view(), &cache)
        .expect("half-line operands at the fitted state");
    assert!(!pinned.is_empty(), "the re-priced state pins no slot");
    let analytic = objective
        .analytic_gradient_for_outer_evaluation(&baseline, &evaluation)
        .expect("the dense route differentiates the fitted state")[block];

    // The M_null the install priced from the atoms (the same sum
    // with_global_dispersion folds into the Jacobian channel); read from the
    // pre-fit clone the install itself saw, so the print cannot drift.
    let m_null: f64 = extra_null_dims as f64
        + state
            .atoms
            .iter()
            .map(|atom| {
                let rank_s = SaeManifoldTerm::symmetric_rank(atom.smooth_penalty())
                    .expect("the fixture's penalty has a symmetric rank");
                let m_k = atom.smooth_penalty().nrows();
                (atom.border_frame_rank() * m_k.saturating_sub(rank_s)) as f64
            })
            .sum::<f64>();

    // The fold-in's output, checked against the HAND-DERIVED null count of the
    // fixture's construction — not the same sum re-run. `block_jacobian` feeds
    // this `null_dims` to the value every FD arm re-prices AND to the analytic
    // gradient, so the FD receipt below is blind to a wrong fold-in (a
    // misranked penalty, a wrong frame multiplicity, a dropped atom); this
    // exact assertion is that independent receipt.
    assert_eq!(
        m_null, expected_m_null,
        "the install's per-atom fold-in M_null ({label}) disagrees with the hand-derived null count"
    );

    // FD arms: fresh objectives re-pricing at log λ = ±δ, each through its own
    // authoritative lane (own whole-target scaling, own inner solve, own
    // Jacobian with the M_null correction).
    let repriced = |delta: f64| -> f64 {
        let mut arm = SaeManifoldOuterObjective::new(
            state.clone(),
            target.clone(),
            None,
            template.clone(),
            inner_budget,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .with_global_dispersion(extra_null_dims)
        .expect("one global dispersion coordinate over every column");
        let mut shifted = flat.clone();
        shifted[block] += delta;
        arm.fit_at_fixed_rho(shifted.view())
            .unwrap_or_else(|err| panic!("the arm at log λ = {delta} re-prices: {err}"));
        arm.terminal_penalized_quasi_laplace_criterion
            .unwrap_or_else(|| panic!("the arm at log λ = {delta} prices a finite value"))
    };
    let central = |delta: f64| (repriced(delta) - repriced(-delta)) / (2.0 * delta);
    let coarse = central(1.25e-2);
    let fine = central(6.25e-3);
    let (derivative, spread) = richardson(coarse, fine);
    println!(
        "[#2822 assembly, {label}] complete dV/dlog λ = {analytic:.12e}; re-priced FD {derivative:.12e} \
         (coarse {coarse:.12e}, fine {fine:.12e}, spread {spread:.3e}); base cost {base_cost:.9e}; \
         Jacobian channel −(n·p − M_null)/2 = {} (M_null = {m_null} over p = {p} columns)",
        -0.5 * (n * p as f64 - m_null)
    );
    let tolerance = 10.0 * spread + 1.0e-8 * derivative.abs().max(1.0);
    assert!(
        (analytic - derivative).abs() <= tolerance,
        "the complete global-dispersion gradient {analytic} ({label}) is not the re-priced value's \
         log λ derivative {derivative} (|Δ| = {}, tolerance {tolerance})",
        (analytic - derivative).abs()
    );
    analytic
}

/// #2822 (with #4611/#1117 and #2080/#2087/#2267) — the two-atom mixture's
/// recorded dense-vs-envelope basin divergence, decomposed to its trigger and
/// its guard. The 11-12 expedition could only observe the pair
/// (dense-route re-solve 12.18 vs the value lane 5.7956 at inner budget 60);
/// this receipt separates the three roles:
///
/// 1. **The guard holds.** `eval_with_order(Value)` (the basin lower envelope)
///    and `eval_with_order(ValueAndGradient)` (the analytic lane through
///    `install_authoritative_envelope_basin`, which consumes the envelope
///    argmin's exact-ρ priced handoff) price the SAME basin bit-identically:
///    5.795637927011, sizes [3, 3]. Even a COLD
///    `evaluate_outer_criterion_route` from the seam-installed argmin state
///    re-prices the same value — the dense walk is stable from a converged
///    state, so the seam's state installation is sufficient, not just the
///    handoff's cached evaluation.
/// 2. **The remedy (was: the hazard).** `fit_at_fixed_rho`'s one
///    authoritative inner drive USED TO contract atom B (sizes [3, 2],
///    value 6.588791252543 > the envelope's 5.795637927011, with a cold
///    dense route from the contracted state degrading further to
///    12.18035167808 — the 12-06 receipt, #4611 firing in vivo). Since the
///    12-09 warm-start basin guard (`apply_warm_start_basin_guard`,
///    construction.rs, wired at `evaluate_authoritative_inner`), the
///    drive's seed is priced on a CLONE (one budgeted probe round — the
///    criterion's own initial fit) and rejected before the walk can
///    commit: the drive stays [3, 3] and re-prices the envelope basin.
/// 3. **The trigger is the amortized-encoder warm start.** Replicated on the
///    term directly: the plain criterion entry from the fixture's converged
///    state prices 5.795637927011 ([3, 3], bit-identical to the envelope);
///    one `warm_start_latents_from_amortized_encoder` (7 of 8 rows seeded)
///    followed by the SAME entry contracts ([3, 2], 10.60797767319). The warm
///    start's per-row acceptance guard is monotone in the row's
///    RECONSTRUCTION SSE, but the encoder re-seeds coords toward the
///    UNPENALIZED per-row reconstruction optimum, while the inner solve's
///    optimum is the PENALIZED one — on atom B's rank-deficient penalty those
///    differ materially, the SSE guard is penalty-blind, and the moved state
///    trips the #1117 data-supported rank screen
///    (`reduce_atoms_to_data_supported_rank`, fit_drivers.rs:6244), which
///    contracts the atom permanently.
///
/// The shipped FD helper never ran its dense-route cost agreement on this
/// fixture (the 11-12 pivot replaced it with the value-level +0.5 isolation);
/// this test pins the decomposed comparison instead.
#[test]
fn dense_vs_envelope_basin_divergence_decomposed_2822() {
    use gam_solve::rho_optimizer::{OuterEvalOrder, OuterObjective};

    let (state, target, rho_seed) = converged_two_atom_rank_deficient_state();
    let mut template = rho_seed.clone();
    template.log_lambda_block = vec![0.0];
    let build = || {
        SaeManifoldOuterObjective::new(
            state.clone(),
            target.clone(),
            None,
            template.clone(),
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .with_global_dispersion(0)
        .expect("one global dispersion coordinate over every column")
    };
    let sizes = |obj: &SaeManifoldOuterObjective| -> Vec<usize> {
        obj.term.atoms.iter().map(|a| a.basis_size()).collect()
    };

    // (1) The guard: value lane, then the gradient lane on the SAME objective
    // (the seam consumes the value lane's argmin handoff).
    let mut o_env = build();
    let baseline = o_env.baseline_rho.clone();
    let flat = baseline
        .to_flat(&o_env.term.assignment)
        .expect("the typed flat layout");
    let v_env = o_env
        .eval_with_order(&flat, OuterEvalOrder::Value)
        .expect("the value lane prices the seed");
    assert!(
        v_env.cost.is_finite(),
        "the envelope value lane prices a finite value at the seed (got {})",
        v_env.cost
    );
    let v_grad = o_env
        .eval_with_order(&flat, OuterEvalOrder::ValueAndGradient)
        .expect("the gradient lane prices the seed");
    assert!(
        (v_grad.cost - v_env.cost).abs() <= 1.0e-9 * v_env.cost.abs().max(1.0),
        "the desync guard broke: the value lane priced {} and the gradient lane \
         {} at the same rho (sizes {:?} vs {:?}) — they must price the same \
         envelope basin (#2080/#2087/#2267)",
        v_env.cost,
        v_grad.cost,
        sizes(&o_env),
        sizes(&o_env)
    );
    assert_eq!(
        sizes(&o_env),
        vec![3, 3],
        "the production lanes never contract atom B on this fixture"
    );
    // A cold dense walk from the seam-installed argmin state re-prices the
    // same basin: the walk is stable from a converged state.
    let e_cold = o_env
        .evaluate_outer_criterion_route(&baseline, true, false)
        .expect("the dense route prices the installed argmin");
    assert!(
        (e_cold.cost - v_env.cost).abs() <= 1.0e-9 * v_env.cost.abs().max(1.0),
        "a cold dense route from the seam-installed argmin priced {} against \
         the envelope's {} — the dense walk is stable from a converged state, \
         so this disagreement would be a new failure mode (sizes {:?})",
        e_cold.cost,
        v_env.cost,
        sizes(&o_env)
    );

    // (2) The remedy: the guarded single-trajectory drive stays full-width
    // and re-prices the envelope. (The 12-06 receipt this block used to pin
    // — the drive contracting atom B to [3, 2] at 6.588791252543, with a
    // cold dense route from the contracted state degrading further to
    // 12.18035167808 — was the #4611 hazard firing in vivo; the 12-09
    // warm-start basin guard rejects the contraction-committed seed before
    // the walk can commit, and the drive proceeds cold from the pre-warm
    // state.)
    let mut o_cold = build();
    o_cold
        .fit_at_fixed_rho(flat.view())
        .expect("the base arm re-prices");
    let v_fit = o_cold
        .terminal_penalized_quasi_laplace_criterion
        .expect("the base arm prices a finite value");
    assert_eq!(
        sizes(&o_cold),
        vec![3, 3],
        "the guarded single authoritative drive stays full-width — the #4611 \
         firing on the two-atom fixture is remediated by the warm-start basin \
         guard (got sizes {:?}, value {})",
        sizes(&o_cold),
        v_fit
    );
    assert!(
        (v_fit - v_env.cost).abs() <= 1.0e-9 * v_env.cost.abs().max(1.0),
        "the guarded single-trajectory drive's value {} must re-price the \
         envelope's {} — the guard rejected the contraction-committed seed and \
         the walk proceeded cold from the pre-warm state",
        v_fit,
        v_env.cost
    );

    // (3) The trigger, on the term directly: the plain criterion entry prices
    // the fixture's converged state; the warm start plus the SAME entry
    // contracts it.
    let rho_state = baseline
        .from_flat(flat.view())
        .expect("the baseline rho at flat");
    let term_sizes = |term: &SaeManifoldTerm| -> Vec<usize> {
        term.atoms.iter().map(|a| a.basis_size()).collect()
    };
    let (mut t_plain, target_g, _) = converged_two_atom_rank_deficient_state();
    let g_plain = t_plain
        .penalized_quasi_laplace_criterion_with_cache(
            target_g.view(),
            &rho_state,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .expect("the plain criterion entry prices the fixture state");
    assert!(
        (g_plain.0 - v_env.cost).abs() <= 1.0e-9 * v_env.cost.abs().max(1.0),
        "the plain criterion entry (no warm start) priced {} against the \
         envelope's {} — from the fixture's own converged state the entry \
         alone must not move the basin (sizes {:?})",
        g_plain.0,
        v_env.cost,
        term_sizes(&t_plain)
    );
    assert_eq!(
        term_sizes(&t_plain),
        vec![3, 3],
        "the plain criterion entry does not contract atom B"
    );
    let (mut t_warm, target_w, _) = converged_two_atom_rank_deficient_state();
    let warm_rows = t_warm
        .warm_start_latents_from_amortized_encoder(target_w.view(), &rho_state)
        .expect("the amortized warm start runs on the fixture state");
    assert!(
        warm_rows > 0,
        "the warm start's per-row SSE guard must ACCEPT seeds on this fixture \
         (0 rows seeded would make the trigger story vacuous)"
    );
    let g_warm = t_warm
        .penalized_quasi_laplace_criterion_with_cache(
            target_w.view(),
            &rho_state,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .expect("the criterion entry prices the warm-started state");
    assert_eq!(
        term_sizes(&t_warm),
        vec![3, 2],
        "the warm start plus the plain criterion entry must contract atom B — \
         the #4611 trigger is the warm start's coordinate move, not the \
         criterion entry itself ({} rows seeded, value {})",
        warm_rows,
        g_warm.0
    );
    assert!(
        g_warm.0 - g_plain.0 > 2.0,
        "the warm-started drive priced {} against the plain entry's {} — the \
         contraction damage must be material",
        g_warm.0,
        g_plain.0
    );
    println!(
        "[#2822 decomposition] envelope {} [3,3]; gradient lane {} (|Δ| \
         {:.3e}); cold dense from argmin {}; guarded single drive {} [3,3] \
         (the 12-06 hazard receipt it replaces: contracted 6.588791252543 \
         [3,2], cold dense from contracted 12.18035167808); plain entry {} \
         [3,3]; warm-started un-guarded entry {} [3,2] ({} rows seeded)",
        v_env.cost,
        v_grad.cost,
        (v_grad.cost - v_env.cost).abs(),
        e_cold.cost,
        v_fit,
        g_plain.0,
        g_warm.0,
        warm_rows
    );
}

/// Apply the amortized encoder's converged coordinate seeds to exactly the rows
/// in `mask` (all atoms — the production seeding couples atoms within a row),
/// then refresh the basis caches exactly as
/// `warm_start_latents_from_amortized_encoder` (construction.rs:4896) does. No
/// acceptance guard here: the mask IS the dose.
fn apply_encoder_seed_mask(
    term: &mut SaeManifoldTerm,
    encodes: &crate::encode::JointEncodeResult,
    mask: &[bool],
) {
    let n = term.n_obs();
    let k_atoms = term.k_atoms();
    for atom_idx in 0..k_atoms {
        let d = term.atoms[atom_idx].latent_dim();
        if d == 0 {
            continue;
        }
        let mut coords = term.assignment.coords[atom_idx].as_matrix();
        for row in 0..n {
            if !mask[row] || !encodes.converged[row] {
                continue;
            }
            for axis in 0..d {
                coords[[row, axis]] = encodes.coords[atom_idx][[row, axis]];
            }
        }
        let flat = Array1::from_iter(coords.iter().copied());
        term.assignment.coords[atom_idx].set_flat(flat.view());
    }
    term.refresh_basis_from_current_coords()
        .expect("the basis caches refresh at the seeded coords");
}

/// The symmetrised decoder Gram's ascending eigenvalues per atom — the exact
/// operand `reduce_atoms_to_data_supported_rank` (fit_drivers.rs:6244)
/// eigendecomposes and thresholds at `SAE_MANIFOLD_SPECTRAL_RANK_CUTOFF`
/// (term.rs:178). This is the quantity the #1117 screen READS, measured
/// directly rather than inferred from the contraction it causes.
fn decoder_gram_spectrum(term: &SaeManifoldTerm) -> Vec<Vec<f64>> {
    let mut grams = term.empty_decoder_gram_accumulator();
    term.accumulate_decoder_gram(&mut grams)
        .expect("the decoder gram accumulates");
    grams
        .iter()
        .map(|gram| {
            let mut sym = gram.clone();
            for i in 0..sym.nrows() {
                for j in 0..i {
                    let value = 0.5 * (sym[[i, j]] + sym[[j, i]]);
                    sym[[i, j]] = value;
                    sym[[j, i]] = value;
                }
            }
            let (evals, _evecs) = sym
                .eigh(Side::Lower)
                .expect("the decoder gram eigendecomposes");
            let mut sorted = evals.to_vec();
            sorted.sort_by(|a, b| a.partial_cmp(b).expect("finite eigenvalues"));
            sorted
        })
        .collect()
}

/// The rank the screen would retain for one atom's spectrum: eigenvalues above
/// `CUTOFF·λ_max` (the screen's own kept-column criterion,
/// fit_drivers.rs:6296–6301). `m` (full rank) means no reduction fires.
fn screen_retained_rank(evals: &[f64], m: usize) -> usize {
    let lambda_max = evals.last().copied().unwrap_or(0.0);
    if evals.len() != m || !(lambda_max > 0.0) {
        return m;
    }
    let kept = evals
        .iter()
        .filter(|&&lambda| {
            lambda.is_finite() && lambda > SAE_MANIFOLD_SPECTRAL_RANK_CUTOFF * lambda_max
        })
        .count();
    // The screen's own degenerate guards: full rank and all-null both leave the
    // atom unchanged (fit_drivers.rs:6302–6310).
    if kept == 0 { m } else { kept }
}

/// #2822/#4611 — the warm-start trigger's DOSE-RESPONSE and its GRAM-SPECTRUM
/// causal chain, the two scope notes PR #4614's decomposition left open — and
/// the place where the decomposition's mechanism attribution got CORRECTED by
/// measurement:
///
/// 1. the SPECTRUM the #1117 screen reads. The decomposition attributed the
///    contraction to "the moved coords trip the rank screen." Measured, that
///    is only half right: at every dose — including the full production seed —
///    the HANDED Gram `G_k = Φ_kᵀ diag(a_k²) Φ_k` (fit_drivers.rs:8682) retains
///    full rank above `SAE_MANIFOLD_SPECTRAL_RANK_CUTOFF` (1e-9, term.rs:178).
///    The seed does NOT trip the cutoff directly; it displaces the state off
///    the inner optimum, and the ENTRY's inner walk (its refine re-entries —
///    #4611's own "transient Grams") crosses the cutoff and fires the
///    reduction. The contraction is WALK-MEDIATED. The screen-reliability
///    direction is pinned too: a handed Gram below the cutoff always fires.
/// 2. the DOSE-RESPONSE: a CLIFF, not a gradient. In row-prefix order over the
///    guard-accepted set, every strict prefix keeps both atoms full-width and
///    prices ~10.297; only the full dose — row 7's seed, the fixture's
///    worst-reconstruction row (pre-seed SSE 1.63e-5, ~4x any other) whose
///    coordinate displacement is ~0.78 (645x any other accepted row's ≤1.2e-3)
///    — contracts atom B and prices 10.608.
/// 3. the VALUE damage at the production-shaped budget is a SLOW WALK, not a
///    lost basin — falsified by the budget arm: the single-seed dose prices
///    10.297 at inner budget 60 but RETURNS to 5.79586 at budget 240 (within
///    2.3e-4 of the un-seeded optimum, no contraction). The warm start's
///    guard-accepted seeds make the inner walk slow; they do not, by
///    themselves, move the optimum. The PERMANENT damage is the contraction —
///    and it fires only on the outlier-magnitude seed.
///
/// Design: the encoder is held FIXED (computed once on the converged state, as
/// production does at construction.rs:4908–4909) and the dose is a row mask
/// over the guard-accepted set — a controlled intervention on the trigger. The
/// full-dose arm replicates the production warm start bitwise (asserted), and
/// the k = 0 arm is the un-seeded entry. Two budget-falsification arms re-price
/// the single-seed dose and the full dose at 4x the inner budget, separating
/// the slow walk (recoverable) from the contraction (permanent).
#[test]
fn warm_start_dose_response_2822() {
    let (base, target, rho) = converged_two_atom_rank_deficient_state();
    let n = base.n_obs();
    let p = target.ncols();
    let term_sizes = |term: &SaeManifoldTerm| -> Vec<usize> {
        term.atoms.iter().map(|a| a.basis_size()).collect()
    };
    let row_sse = |fitted: &Array2<f64>, row: usize| -> f64 {
        let mut acc = 0.0_f64;
        for col in 0..p {
            let r = target[[row, col]] - fitted[[row, col]];
            acc += r * r;
        }
        acc
    };

    // ---- (a) the guard-accepted row set, replicated with introspection. This
    // mirrors warm_start_latents_from_amortized_encoder's tentative-then-guard
    // order exactly (construction.rs:4906–4982): amplitudes and encodes on the
    // pre-seed state, pre-seed SSE, seed every converged row, refresh, then the
    // per-row SSE acceptance. ----
    let mut probe = base.clone();
    let amplitudes = probe
        .fitted_assignment_amplitudes()
        .expect("the fitted assignment amplitudes resolve");
    let encodes = probe
        .amortized_encode_target(target.view(), amplitudes.view())
        .expect("the amortized encoder prices the fixture target");
    let pre_fitted = probe
        .try_fitted_for_rho(&rho)
        .expect("the pre-seed curved reconstruction resolves");
    let pre_sse: Vec<f64> = (0..n).map(|row| row_sse(&pre_fitted, row)).collect();
    let all_converged: Vec<bool> = encodes.converged.clone();
    apply_encoder_seed_mask(&mut probe, &encodes, &all_converged);
    let post_fitted = probe
        .try_fitted_for_rho(&rho)
        .expect("the post-seed curved reconstruction resolves");
    let accepted: Vec<usize> = (0..n)
        .filter(|&row| all_converged[row] && row_sse(&post_fitted, row) <= pre_sse[row])
        .collect();
    assert!(
        !accepted.is_empty(),
        "the replicated guard must accept at least one seed row (converged rows: {:?})",
        all_converged
    );
    // Replication fidelity, part 1: the accepted count matches production's
    // return value.
    let mut production = base.clone();
    let warm_rows = production
        .warm_start_latents_from_amortized_encoder(target.view(), &rho)
        .expect("the production warm start runs on the fixture state");
    assert_eq!(
        warm_rows,
        accepted.len(),
        "the replicated guard diverged from production: accepted {:?} ({} \
         rows) vs production's {}",
        accepted,
        accepted.len(),
        warm_rows
    );
    // Replication fidelity, part 2: the accepted-only mask reproduces the
    // production warm start's coords bitwise (production seeds every converged
    // row then reverts the rejected ones to the snapshot — the same final
    // coords as seeding only the accepted set).
    let accepted_mask: Vec<bool> = {
        let mut m = vec![false; n];
        for &row in &accepted {
            m[row] = true;
        }
        m
    };
    let mut replicated = base.clone();
    apply_encoder_seed_mask(&mut replicated, &encodes, &accepted_mask);
    for atom_idx in 0..base.k_atoms() {
        let mine = replicated.assignment.coords[atom_idx].as_matrix();
        let theirs = production.assignment.coords[atom_idx].as_matrix();
        assert_eq!(mine.dim(), theirs.dim());
        for row in 0..n {
            for axis in 0..mine.ncols() {
                assert!(
                    mine[[row, axis]] == theirs[[row, axis]],
                    "the accepted-only mask diverged from the production warm \
                     start at atom {atom_idx} row {row} axis {axis}: {} vs {}",
                    mine[[row, axis]],
                    theirs[[row, axis]]
                );
            }
        }
    }

    // ---- (b) the dose ladder: seed the first k accepted rows (row order),
    // measure the decoder Gram's spectrum, then run the plain criterion entry.
    // ----
    let mut rows_report: Vec<String> = Vec::new();
    let mut chain_violations: Vec<String> = Vec::new();
    let mut ladder: Vec<(usize, Vec<usize>, f64, f64)> = Vec::new();
    let mut k0_value = f64::NAN;
    let mut kfull_value = f64::NAN;
    for k in 0..=accepted.len() {
        let mut dose = base.clone();
        let mask: Vec<bool> = if k == 0 {
            vec![false; n]
        } else {
            let mut m = vec![false; n];
            for &row in &accepted[..k] {
                m[row] = true;
            }
            m
        };
        if k > 0 {
            apply_encoder_seed_mask(&mut dose, &encodes, &mask);
        }
        let spectra = decoder_gram_spectrum(&dose);
        let retained: Vec<usize> = (0..base.k_atoms())
            .map(|atom_idx| {
                let m = dose.atoms[atom_idx].basis_size();
                screen_retained_rank(&spectra[atom_idx], m)
            })
            .collect();
        let ratios: Vec<f64> = spectra
            .iter()
            .map(|evals| {
                let lambda_min = evals.first().copied().unwrap_or(0.0);
                let lambda_max = evals.last().copied().unwrap_or(0.0);
                if lambda_max > 0.0 {
                    lambda_min / lambda_max
                } else {
                    f64::NAN
                }
            })
            .collect();
        let mut max_displacement = 0.0_f64;
        for atom_idx in 0..base.k_atoms() {
            let now = dose.assignment.coords[atom_idx].as_matrix();
            let orig = base.assignment.coords[atom_idx].as_matrix();
            for row in 0..n {
                if !mask[row] {
                    continue;
                }
                let mut d2 = 0.0_f64;
                for axis in 0..now.ncols() {
                    let d = now[[row, axis]] - orig[[row, axis]];
                    d2 += d * d;
                }
                max_displacement = max_displacement.max(d2.sqrt());
            }
        }
        let outcome = dose.penalized_quasi_laplace_criterion_with_cache(
            target.view(),
            &rho,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        );
        let value = match outcome {
            Ok(evaluated) => evaluated.0,
            Err(refusal) => {
                rows_report.push(format!(
                    "k={:>2} rows={:?} REFUSED: {}",
                    k,
                    &accepted[..k],
                    refusal
                ));
                continue;
            }
        };
        let sizes = term_sizes(&dose);
        // The corrected causal chain, per dose. The decomposition's attribution
        // — "the moved coords trip the rank screen" — is only HALF right, and
        // this loop is where that was measured: at the full dose the PRE-ENTRY
        // Gram (the state the entry is handed, seed applied) still retains
        // full rank, yet the entry contracts. The seed displaces the state off
        // the inner optimum; the inner solve's walk (and its refine re-entries,
        // #4611's "transient Grams") is what crosses the cutoff. Two
        // directions are pinned:
        // (i) the screen never MISSES a tripped Gram — if the handed state's
        //     retained rank is below m, the realised width must equal it;
        // (ii) a contraction with full pre-entry retained rank is
        //      walk-mediated — recorded, not a violation.
        for atom_idx in 0..base.k_atoms() {
            let m = base.atoms[atom_idx].basis_size();
            if retained[atom_idx] < m && sizes[atom_idx] != retained[atom_idx] {
                chain_violations.push(format!(
                    "k={k} atom {atom_idx}: the handed state's retained rank {} \
                     is below m={m} but the entry realised width {} — the screen \
                     missed a tripped gram",
                    retained[atom_idx], sizes[atom_idx]
                ));
            }
        }
        let walk_mediated = (0..base.k_atoms())
            .map(|atom_idx| sizes[atom_idx] < base.atoms[atom_idx].basis_size())
            .collect::<Vec<bool>>();
        if k == 0 {
            k0_value = value;
        }
        if k == accepted.len() {
            kfull_value = value;
            // The mechanistic pin this test exists for: at the production dose
            // the seed alone does NOT trip the cutoff — the handed Gram retains
            // full rank on BOTH atoms — so the contraction fires on a state the
            // entry's inner walk produced (a transient Gram, #4611's own
            // phenomenon), not on the seeded state itself.
            for atom_idx in 0..base.k_atoms() {
                let m = base.atoms[atom_idx].basis_size();
                assert_eq!(
                    retained[atom_idx], m,
                    "the full-dose seed was expected to leave atom {atom_idx}'s \
                     handed gram full-rank (the contraction is walk-mediated, \
                     measured 12-02); if the seed now trips the cutoff directly, \
                     the mechanism has changed — re-derive, do not just update \
                     this pin"
                );
            }
        }
        let post_spectra = decoder_gram_spectrum(&dose);
        let post_retained: Vec<usize> = (0..base.k_atoms())
            .map(|atom_idx| {
                let m = dose.atoms[atom_idx].basis_size();
                screen_retained_rank(&post_spectra[atom_idx], m)
            })
            .collect();
        ladder.push((k, sizes.clone(), value, max_displacement));
        rows_report.push(format!(
            "k={:>2} rows={:?} value={:.12} sizes={:?} retained={:?} \
             walk_mediated={:?} ratios=[{:e}, {:e}] post_retained={:?} \
             max|Δt|={:.3e}",
            k,
            &accepted[..k],
            value,
            sizes,
            retained,
            walk_mediated,
            ratios[0],
            ratios[1],
            post_retained,
            max_displacement
        ));
    }

    // Bookends: k = 0 is the un-seeded entry (the decomposition test's plain
    // arm — full width, no contraction), k = full is the production warm start
    // (the contracted arm).
    assert!(
        k0_value.is_finite(),
        "the k=0 dose must price a finite value (the plain entry)"
    );
    assert!(
        kfull_value.is_finite(),
        "the full dose must price a finite value (the production warm-start arm)"
    );
    assert!(
        kfull_value - k0_value > 2.0,
        "the full warm-start dose priced {} against the un-seeded {} — the \
         contraction damage must be material (the decomposition test's pin)",
        kfull_value,
        k0_value
    );
    assert!(
        chain_violations.is_empty(),
        "the spectrum→width chain broke: {:?}",
        chain_violations
    );
    // ---- The measured dose-response, pinned (12-02). ----
    // The guard's accepted set is exactly the encoder's converged rows — row 2
    // is the encoder's unconverged row, and every converged row's seed passed
    // the per-row SSE guard (margins of ~25 orders of magnitude, so this is
    // robust, not a knife-edge).
    assert_eq!(
        accepted,
        vec![0, 1, 3, 4, 5, 6, 7],
        "the guard accepts exactly the encoder's converged rows (row 2 is the \
         unconverged one)"
    );
    // The worst pre-seed reconstruction is row 7 — the guard's most eager
    // accept, and the row whose seed is the contraction trigger.
    let worst_row = pre_sse
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).expect("finite pre-seed per-row sse"))
        .expect("the pre-seed sse vector is non-empty")
        .0;
    assert_eq!(
        worst_row, 7,
        "row 7 is the fixture's worst-reconstruction row — the guard's most \
         eager accept is the trigger row"
    );
    // The contraction is a CLIFF: every strict prefix of the accepted set
    // keeps both atoms full-width; only the full dose (row 7's seed added)
    // contracts atom B.
    for (k, sizes, _value, _disp) in &ladder {
        if *k < accepted.len() {
            assert_eq!(
                sizes,
                &vec![3, 3],
                "dose k={k} (a strict prefix of the accepted set) must keep \
                 both atoms full-width — the contraction is a cliff at the \
                 full dose, not a gradient (measured 12-02)"
            );
        }
    }
    // The value damage is dominated by the BASIN, not the contraction: a
    // single accepted seed (row 0, |Δt| ≈ 5e-5, no contraction) already
    // degrades the criterion by more than 4; the contraction adds less than 1
    // on top of the displaced basin.
    let k1 = ladder
        .iter()
        .find(|(k, _, _, _)| *k == 1)
        .expect("the k=1 dose priced a finite value");
    assert!(
        k1.2 - k0_value > 4.0,
        "a single accepted seed with NO contraction must already strand the \
         budget-60 walk more than 4 above the optimum — the warm start's \
         value damage at this budget is the SLOW WALK (k=1 {} vs k=0 {})",
        k1.2,
        k0_value
    );
    assert!(
        kfull_value - k1.2 > 0.05 && kfull_value - k1.2 < 1.0,
        "the contraction's marginal damage on top of the displaced basin is \
         small (measured +0.31): kfull {} − k1 {} = {}",
        kfull_value,
        k1.2,
        kfull_value - k1.2
    );
    // The trigger row's seed magnitude is the outlier: row 7's displacement is
    // ~0.78, every other accepted row's is ≤ ~1.2e-3 — the cliff is a
    // magnitude effect, not a count effect.
    for (k, _sizes, _value, disp) in &ladder {
        if *k > 0 && *k < accepted.len() {
            assert!(
                *disp < 0.01,
                "dose k={k}'s max seed displacement {disp} must stay below \
                 0.01 — only the trigger row's seed is large"
            );
        }
    }
    let full_disp = ladder
        .iter()
        .find(|(k, _, _, _)| *k == accepted.len())
        .expect("the full dose priced a finite value")
        .3;
    assert!(
        full_disp > 0.1,
        "the full dose's max seed displacement {full_disp} is the trigger \
         row's ~0.78 move — the outlier the cliff is made of"
    );

    // ---- (c) budget falsification: is the budget-60 value damage a slow walk
    // (recoverable) or a lost basin (permanent)? Re-price the single-seed dose
    // and the full dose at 4x the inner budget. ----
    let mut dose240 = base.clone();
    let mut mask1 = vec![false; n];
    mask1[accepted[0]] = true;
    apply_encoder_seed_mask(&mut dose240, &encodes, &mask1);
    let v240 = dose240
        .penalized_quasi_laplace_criterion_with_cache(
            target.view(),
            &rho,
            None,
            240,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .expect("the single-seed dose prices at the extended budget")
        .0;
    let sizes240 = term_sizes(&dose240);
    // The single-seed value damage RECOVERS: the extended walk returns to the
    // un-seeded optimum's value (within 1e-3) with no contraction — the small
    // seeds slow the walk, they do not move its destination.
    assert!(
        (v240 - k0_value).abs() < 1.0e-3,
        "the single-seed dose at 4x budget must RECOVER the un-seeded optimum \
         (a slow walk, not a lost basin): budget-240 {} vs un-seeded {} (sizes \
         {:?})",
        v240,
        k0_value,
        sizes240
    );
    assert_eq!(
        sizes240,
        vec![3, 3],
        "the recovered single-seed walk must not contract — the contraction is \
         the full dose's outlier seed, not any small seed"
    );
    // The full dose at 4x budget: the walk's prefix through iteration 60 is
    // the same deterministic trajectory, so the transient crossing and the
    // contraction fire identically — the width loss is permanent. What the
    // extended budget measures is whether the CONTRACTED model's optimum is
    // materially worse than the un-seeded one.
    let mut dose_full_240 = base.clone();
    apply_encoder_seed_mask(&mut dose_full_240, &encodes, &accepted_mask);
    let vfull240 = dose_full_240
        .penalized_quasi_laplace_criterion_with_cache(
            target.view(),
            &rho,
            None,
            240,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .expect("the full dose prices at the extended budget")
        .0;
    let sizes_full_240 = term_sizes(&dose_full_240);
    assert_eq!(
        sizes_full_240,
        vec![3, 2],
        "the full dose's contraction must persist at 4x budget — the walk's \
         deterministic prefix already crossed the cutoff, and the width loss \
         is structural (got {:?}, value {})",
        sizes_full_240,
        vfull240
    );
    println!(
        "[#2822 dose-response] budget falsification: k=1 at inner budget 60 \
         → {:.12}, at 240 → {:.12} (sizes {:?}); k=0 un-seeded: {:.12}; k=7 \
         full dose at 240 → {:.12} (sizes {:?}, vs budget-60 {})",
        k1.2, v240, sizes240, k0_value, vfull240, sizes_full_240, kfull_value
    );
    println!(
        "[#2822 dose-response] accepted rows {:?} of {} converged; guard: \
         pre_sse {:?} post_sse {:?};\n{}",
        accepted,
        all_converged.iter().filter(|&&c| c).count(),
        pre_sse,
        (0..n)
            .map(|row| row_sse(&post_fitted, row))
            .collect::<Vec<_>>(),
        rows_report.join("\n")
    );
}

/// #4611/#2822 — the transient Gram, OBSERVED IN THE ENTRY'S INTERIOR. The
/// 12-02 dose-response test pinned the contraction as WALK-MEDIATED by
/// elimination: the handed (post-seed, pre-entry) Gram retains full rank at
/// every dose, yet the entry contracts — so the cutoff crossing had to happen
/// on a state the inner walk produced mid-solve, on a refine re-entry's
/// re-run of the reduction (#4611's own title lane). That reading stood on
/// two falsifications, not observation: the interior states were not
/// measured. This test arms the observe-only screen probe
/// (`tests_screen_probe_1117`, installed inside
/// `reduce_atoms_to_data_supported_rank`, fit_drivers.rs) and records, at
/// EVERY call the criterion makes — the initial entry's preparation (call 1)
/// plus each refine re-entry (call 2+) — each atom's pre-reduction spectrum
/// and the screen's decision. What it pins:
///
/// 1. NON-PERTURBATION: a probed full-dose evaluation is BIT-IDENTICAL to an
///    unprobed one (the probe records a copy of the eigenvalues and mutates
///    nothing).
/// 2. INTERIOR == EXTERIOR at the hand-off: call 1's atom-B spectrum is
///    bitwise the handed state's spectrum measured outside the entry
///    (`decoder_gram_spectrum`) — the two measurement sites agree.
/// 3. THE TRANSIENT, OBSERVED: the first firing is at a call ≥ 2 — a refine
///    re-entry, not the initial entry — on the full-width atom, with its own
///    operand below the cutoff; every earlier call read full rank; every
///    later call on that atom reads the reduced width and does not re-fire
///    (the "second reduce is a no-op" property, in vivo). If the first firing
///    ever moves to call 1, the seed now trips the screen directly and the
///    walk-mediated attribution is WRONG — re-derive, do not just update.
/// 4. THE CONTRAST ARM: the single-seed dose (row 0, the strict-prefix ladder
///    k=1 of the dose-response test) never fires at ANY interior call, and
///    atom B's worst interior ratio stays above the cutoff — the SLOW WALK
///    observed: the same screen, read along a walk that does not cross.
#[test]
fn warm_start_transient_observed_1117() {
    use crate::manifold::tests_screen_probe_1117::{ScreenObservation, arm, take};

    let (base, target, rho) = converged_two_atom_rank_deficient_state();
    let n = base.n_obs();
    let p = target.ncols();
    let term_sizes = |term: &SaeManifoldTerm| -> Vec<usize> {
        term.atoms.iter().map(|a| a.basis_size()).collect()
    };
    let row_sse = |fitted: &Array2<f64>, row: usize| -> f64 {
        let mut acc = 0.0_f64;
        for col in 0..p {
            let r = target[[row, col]] - fitted[[row, col]];
            acc += r * r;
        }
        acc
    };

    // ---- (a) the full production warm start: the contracting arm, probed. ----
    let mut full = base.clone();
    let warm_rows = full
        .warm_start_latents_from_amortized_encoder(target.view(), &rho)
        .expect("the production warm start runs on the fixture state");
    assert_eq!(
        warm_rows, 7,
        "the pinned guard-accepted count (the dose-response test's accepted \
         set [0,1,3,4,5,6,7] — row 2 is the encoder's unconverged row)"
    );
    // The handed state's spectrum, measured OUTSIDE the entry (the 12-02
    // measurement site), for the interior==exterior cross-check below.
    let handed = decoder_gram_spectrum(&full);
    arm();
    let g_full = full
        .penalized_quasi_laplace_criterion_with_cache(
            target.view(),
            &rho,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .expect("the full-dose criterion entry prices the warm-started state");
    let obs_full: Vec<ScreenObservation> = take();
    let value_full = g_full.0;
    assert_eq!(
        term_sizes(&full),
        vec![3, 2],
        "the full dose contracts atom B (the pinned receipt: value \
         10.607977673191, sizes [3,2])"
    );
    assert!(
        !obs_full.is_empty(),
        "the probe captured no screen reads — the criterion's interior is \
         not observable through reduce_atoms_to_data_supported_rank on this \
         fixture; re-derive the instrument, not the story"
    );

    // ---- (b) NON-PERTURBATION: the same arm, unprobed, is bit-identical. ----
    let mut check = base.clone();
    let warm_rows_check = check
        .warm_start_latents_from_amortized_encoder(target.view(), &rho)
        .expect("the unprobed warm start runs on the fixture state");
    assert_eq!(warm_rows_check, warm_rows);
    let g_check = check
        .penalized_quasi_laplace_criterion_with_cache(
            target.view(),
            &rho,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .expect("the unprobed full-dose criterion entry prices the state");
    assert_eq!(
        g_check.0.to_bits(),
        value_full.to_bits(),
        "the probe is observe-only: the probed value {} vs the unprobed {} — \
         if these differ the instrument perturbs the walk and every \
         observation below is suspect",
        value_full,
        g_check.0
    );

    // ---- (c) the single-seed arm (the dose ladder's k=1): the slow walk,
    // probed. The encoder pipeline and guard replication, exactly as the
    // dose-response test builds them. ----
    let encoder_state = base.clone();
    let amplitudes = encoder_state
        .fitted_assignment_amplitudes()
        .expect("the fitted assignment amplitudes resolve");
    let encodes = encoder_state
        .amortized_encode_target(target.view(), amplitudes.view())
        .expect("the amortized encoder prices the fixture target");
    let all_converged: Vec<bool> = encodes.converged.clone();
    let pre_fitted = encoder_state
        .try_fitted_for_rho(&rho)
        .expect("the pre-seed curved reconstruction resolves");
    let pre_sse: Vec<f64> = (0..n).map(|row| row_sse(&pre_fitted, row)).collect();
    let mut guard_probe = base.clone();
    apply_encoder_seed_mask(&mut guard_probe, &encodes, &all_converged);
    let post_fitted = guard_probe
        .try_fitted_for_rho(&rho)
        .expect("the post-seed curved reconstruction resolves");
    let accepted: Vec<usize> = (0..n)
        .filter(|&row| all_converged[row] && row_sse(&post_fitted, row) <= pre_sse[row])
        .collect();
    assert_eq!(
        accepted,
        vec![0, 1, 3, 4, 5, 6, 7],
        "the replicated guard accepts exactly the encoder's converged rows \
         (the dose-response test's pin, re-derived here)"
    );
    let mut single = base.clone();
    let mut mask1 = vec![false; n];
    mask1[accepted[0]] = true;
    apply_encoder_seed_mask(&mut single, &encodes, &mask1);
    arm();
    let g_single = single
        .penalized_quasi_laplace_criterion_with_cache(
            target.view(),
            &rho,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .expect("the single-seed criterion entry prices the state");
    let obs_single: Vec<ScreenObservation> = take();
    let value_single = g_single.0;
    assert_eq!(
        term_sizes(&single),
        vec![3, 3],
        "the single-seed walk does not contract (the dose-response ladder's \
         strict-prefix pin)"
    );

    // ---- (d) the full-dose arm's interior, analysed. ----
    let calls_full = obs_full.iter().map(|o| o.call_index).max().unwrap_or(0);
    assert!(
        calls_full >= 2,
        "the criterion made only {calls_full} screen call(s) — the evidence \
         lane is not re-running the reduction on this fixture, so there IS no \
         interior to observe; re-derive (the refine lane at \
         construction_undamped_inner.rs re-enters the joint fit per round)"
    );
    // Call 1 is the initial joint-fit entry's own preparation: it reads the
    // HANDED state, and its atom-B spectrum is bitwise the exterior
    // measurement — interior and exterior agree at the hand-off.
    for atom_idx in 0..base.k_atoms() {
        let first = obs_full
            .iter()
            .find(|o| o.call_index == 1 && o.atom_idx == atom_idx)
            .unwrap_or_else(|| {
                panic!("call 1 did not record atom {atom_idx} — the probe missed an atom the closure eigendecomposed")
            });
        assert_eq!(
            first.retained, first.basis_size,
            "call 1 (the initial entry's preparation) reads the HANDED state: \
             full rank on atom {atom_idx} (the 12-02 outside measurement, now \
             observed in the interior)"
        );
        assert!(!first.fired, "call 1 must not fire on atom {atom_idx}");
    }
    let first_b = obs_full
        .iter()
        .find(|o| o.call_index == 1 && o.atom_idx == 1)
        .expect("call 1 recorded atom B");
    assert_eq!(
        first_b.evals, handed[1],
        "call 1's interior atom-B spectrum must be BITWISE the handed state's \
         exterior measurement (decoder_gram_spectrum) — if it differs, \
         something moved the state between the hand-off and the initial \
         entry's preparation, and the interior/exterior bookkeeping is wrong"
    );
    // THE TRANSIENT, observed: the first firing.
    let firing = obs_full
        .iter()
        .find(|o| o.fired)
        .expect("the full-dose entry must fire the reduction on some interior call");
    assert!(
        firing.call_index >= 2,
        "the first firing is at call {} — call 1 read the handed FULL-RANK \
         state (asserted above), so a call-1 firing would mean the seed now \
         trips the screen directly and the walk-mediated attribution \
         (measured 12-02) is WRONG — re-derive, do not just update this pin",
        firing.call_index
    );
    assert_eq!(
        firing.atom_idx, 1,
        "atom B is the contraction site (the rank-deficient penalty \
         direction the reduction reparametrises onto)"
    );
    assert_eq!(
        firing.basis_size, 3,
        "the firing call read the FULL-width atom — the crossing happened \
         before any reduction had applied"
    );
    assert_eq!(
        firing.retained, 2,
        "the firing call's screen retained the 2-dimensional data-supported \
         subspace"
    );
    assert!(
        firing.ratio() <= SAE_MANIFOLD_SPECTRAL_RANK_CUTOFF,
        "the firing call's own operand is below the cutoff (ratio {:.3e}) — \
         the screen's decision matches its input; a firing read above the \
         cutoff would mean the recorded decision diverged from the screen's \
         actual predicate",
        firing.ratio()
    );
    for o in obs_full.iter().filter(|o| o.call_index < firing.call_index) {
        assert!(
            !o.fired,
            "call {} atom {} fired before the recorded first firing at call \
             {} — the probe's call bookkeeping is inconsistent",
            o.call_index, o.atom_idx, firing.call_index
        );
    }
    assert!(
        obs_full.iter().all(|o| !(o.fired && o.atom_idx == 0)),
        "atom A never fires — the contraction lands on atom B alone (the \
         planted rank-deficient penalty)"
    );
    for o in obs_full
        .iter()
        .filter(|o| o.atom_idx == 1 && o.call_index > firing.call_index)
    {
        assert_eq!(
            o.basis_size, 2,
            "post-firing call {} reads the REDUCED width — the width loss is \
             structural and visible to every later re-entry",
            o.call_index
        );
        assert!(
            !o.fired,
            "the second reduce is a no-op in vivo (call {}): the reduced \
             width-2 basis is itself full-rank",
            o.call_index
        );
    }

    // ---- (e) the single-seed arm's interior, analysed: the contrast. ----
    assert!(
        obs_single.iter().all(|o| !o.fired),
        "the single-seed walk never fires the screen at ANY interior call — \
         the SLOW WALK observed: the same screen, read along a walk that does \
         not cross (the 12-02 budget-240 recovery, now interior)"
    );
    let atom_b_single: Vec<&ScreenObservation> =
        obs_single.iter().filter(|o| o.atom_idx == 1).collect();
    assert!(
        !atom_b_single.is_empty(),
        "the single-seed arm recorded no atom-B reads — the probe missed the \
         interior entirely"
    );
    let min_ratio = atom_b_single
        .iter()
        .map(|o| o.ratio())
        .fold(f64::INFINITY, f64::min);
    assert!(
        min_ratio > SAE_MANIFOLD_SPECTRAL_RANK_CUTOFF,
        "atom B's worst interior ratio {:.3e} must stay above the cutoff at \
         every call of the single-seed walk — a crossing here would contract \
         the strict-prefix arm and contradict the dose-response ladder",
        min_ratio
    );
    // The contraction's marginal damage on top of the displaced basin (the
    // dose-response test's pin, re-measured on the probed arms: receipt +0.31).
    assert!(
        value_full - value_single > 0.05 && value_full - value_single < 1.0,
        "the contraction's marginal damage on top of the displaced basin must \
         stay in the pinned window: full {} − single {} = {}",
        value_full,
        value_single,
        value_full - value_single
    );

    // ---- the observed trajectories, for the record. ----
    let trajectory = |obs: &[ScreenObservation]| -> String {
        obs.iter()
            .filter(|o| o.atom_idx == 1)
            .map(|o| {
                format!(
                    "call {}: m={} r={} ratio={:.3e}{}",
                    o.call_index,
                    o.basis_size,
                    o.retained,
                    o.ratio(),
                    if o.fired { " FIRED" } else { "" }
                )
            })
            .collect::<Vec<_>>()
            .join("; ")
    };
    println!(
        "[#4611 transient] full dose: {} screen calls; first firing at call \
         {} (atom B, full width, ratio {:.3e} ≤ cutoff); atom-B trajectory: {}",
        calls_full,
        firing.call_index,
        firing.ratio(),
        trajectory(&obs_full)
    );
    println!(
        "[#4611 transient] single seed: {} screen calls, no firing, atom-B \
         worst ratio {:.3e}; trajectory: {}",
        obs_single.iter().map(|o| o.call_index).max().unwrap_or(0),
        min_ratio,
        trajectory(&obs_single)
    );
    println!(
        "[#4611 transient] values: full {:.12} (probed) == {:.12} (unprobed, \
         bit-identical); single {:.12}",
        value_full, g_check.0, value_single
    );
}

/// #4611 — the transient Gram's WITHIN-ROUND trajectory: the iterate-level
/// instrument, the 12-03 next-step. The round-granular probe
/// (`warm_start_transient_observed_1117`) bracketed the cutoff crossing
/// between refine-round ENTRIES (call 2 read 1.172e-9 above the cutoff; call 3
/// read 3.845e-10 below and FIRED) but could not see inside the round that
/// produced the crossing. This test arms the same probe's ITERATE stream —
/// one data-Gram read per Newton iterate of every round, the entry-sweep
/// state (iteration 0), and the post-loop exit state — and locates the
/// crossing at iterate resolution:
///
/// 1. ROUND/SCREEN ALIGNMENT: each joint-fit entry is one screen call, so the
///    iterate rounds and the screen calls index the same joint fits;
/// 2. THE SWEEP'S SHARE: round 1's iteration-0 read is the state AFTER the
///    entry block sweep and BEFORE the first Newton step — its ratio vs the
///    handed state's (call 1) splits round 1's full crash into the
///    deterministic sweep's part and the Newton walk's part;
/// 3. THE CROSSING: the first iterate read below the cutoff, and the iterate
///    immediately before it — the bracket the round-granular record could not
///    resolve;
/// 4. THE EXIT-vs-ENTRY READ: each round's exit read (after the loop, before
///    the incumbent restore / #1026 polish) vs the NEXT round's screen read
///    isolates the post-loop machinery's contribution to the trajectory;
/// 5. the single-seed contrast: the slow walk's iterate trajectory stays
///    above the cutoff at EVERY iterate, not just at every round entry.
#[test]
fn warm_start_transient_iterate_1117() {
    use crate::manifold::tests_screen_probe_1117::{
        EXIT_ITERATION, IterateObservation, arm, take, take_iterates,
    };

    let (base, target, rho) = converged_two_atom_rank_deficient_state();
    let n = base.n_obs();
    let p = target.ncols();
    let term_sizes = |term: &SaeManifoldTerm| -> Vec<usize> {
        term.atoms.iter().map(|a| a.basis_size()).collect()
    };
    let row_sse = |fitted: &Array2<f64>, row: usize| -> f64 {
        let mut acc = 0.0_f64;
        for col in 0..p {
            let r = target[[row, col]] - fitted[[row, col]];
            acc += r * r;
        }
        acc
    };

    // ---- (a) the full production warm start: the contracting arm, both
    // streams armed. ----
    let mut full = base.clone();
    let warm_rows = full
        .warm_start_latents_from_amortized_encoder(target.view(), &rho)
        .expect("the production warm start runs on the fixture state");
    assert_eq!(
        warm_rows, 7,
        "the pinned guard-accepted count (the dose-response test's accepted \
         set [0,1,3,4,5,6,7] — row 2 is the encoder's unconverged row)"
    );
    arm();
    let g_full = full
        .penalized_quasi_laplace_criterion_with_cache(
            target.view(),
            &rho,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .expect("the full-dose criterion entry prices the warm-started state");
    let screen_full = take();
    let iter_full: Vec<IterateObservation> = take_iterates();
    let value_full = g_full.0;
    assert_eq!(
        term_sizes(&full),
        vec![3, 2],
        "the full dose contracts atom B (the pinned receipt: value \
         10.607977673191, sizes [3,2])"
    );
    assert!(
        !screen_full.is_empty() && !iter_full.is_empty(),
        "the probe captured no reads — the criterion's interior is not \
         observable through the probe on this fixture; re-derive the \
         instrument, not the story"
    );

    // ---- (b) NON-PERTURBATION: the same arm, unprobed, is bit-identical. ----
    let mut check = base.clone();
    let warm_rows_check = check
        .warm_start_latents_from_amortized_encoder(target.view(), &rho)
        .expect("the unprobed warm start runs on the fixture state");
    assert_eq!(warm_rows_check, warm_rows);
    let g_check = check
        .penalized_quasi_laplace_criterion_with_cache(
            target.view(),
            &rho,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .expect("the unprobed full-dose criterion entry prices the state");
    assert_eq!(
        g_check.0.to_bits(),
        value_full.to_bits(),
        "the iterate-level probe is observe-only: the probed value {} vs the \
         unprobed {} — if these differ the per-iterate Gram reads perturb the \
         walk and every observation below is suspect",
        value_full,
        g_check.0
    );

    // ---- (c) round/screen alignment: every joint-fit entry on this fixture
    // runs `prepare_entry_stages`, so round k IS screen call k. ----
    let rounds_full = iter_full.iter().map(|o| o.round).max().unwrap_or(0);
    let calls_full = screen_full.iter().map(|o| o.call_index).max().unwrap_or(0);
    assert_eq!(
        rounds_full, calls_full,
        "the iterate rounds ({rounds_full}) and the screen calls \
         ({calls_full}) must index the same joint fits — a divergence means \
         an entry ran without prepare_entry_stages (the max_iter == 0 freeze) \
         and the round bookkeeping needs its own alignment"
    );

    // ---- (d) THE CROSSING AT ITERATE RESOLUTION. ----
    let atom_b: Vec<&IterateObservation> = iter_full.iter().filter(|o| o.atom_idx == 1).collect();
    let firing = screen_full
        .iter()
        .find(|o| o.fired)
        .expect("the full-dose entry fires the reduction (the 12-03 receipt)");
    // The first iterate read below the cutoff — the crossing itself.
    let crossing = atom_b
        .iter()
        .find(|o| o.ratio() <= SAE_MANIFOLD_SPECTRAL_RANK_CUTOFF)
        .expect(
            "the full-dose walk must cross the cutoff at an INTERIOR iterate \
             — the 12-03 round-granular record bracketed the crossing between \
             call 2 (above) and call 3 (below, fired); if no iterate read \
             crosses, the crossing lives in the post-loop machinery between \
             the exit read and the next round's screen read, and the \
             exit-vs-entry comparison below is the place to look",
        );
    // The iterate immediately before the crossing, within the same round.
    let before_crossing = atom_b
        .iter()
        .filter(|o| {
            o.round == crossing.round
                && o.iteration != EXIT_ITERATION
                && o.iteration < crossing.iteration.min(EXIT_ITERATION)
        })
        .max_by_key(|o| o.iteration)
        .expect(
            "the crossing read has a predecessor in the same round — the \
             walk enters the round above the cutoff (the round's own screen \
             read) and descends to the crossing",
        );
    // The crossing is produced by the round BEFORE the firing round (the
    // firing happens at the NEXT round's prepare, on the state this round's
    // walk produced).
    assert_eq!(
        crossing.round + 1,
        firing.call_index,
        "the first below-cutoff iterate read is in round {} but the screen \
         first fires at call {} — the crossing state is produced by the walk \
         of the round preceding the firing read; a crossing in any other \
         round means the trajectory dips below and recovers before the \
         screen sees it (re-derive, do not just update this pin)",
        crossing.round,
        firing.call_index
    );
    // The 12-04 measured pins: the crossing is round 2, Newton iterate 6.
    assert_eq!(
        crossing.round, 2,
        "the crossing lands in round 2 — the round bracketed by call 2 \
         (1.172e-9, above) and call 3 (3.845e-10, fired). If the crossing \
         moved to another round the walk's shape changed — re-derive, do not \
         just update this pin"
    );
    assert_eq!(
        crossing.iteration, 6,
        "the crossing lands at Newton iterate 6 (measured 12-04: iterate 5 \
         reads 1.031e-9 — 3 percent ABOVE the cutoff; iterate 6 reads \
         9.971e-10 — 0.3 percent below). The knife-edge margin at the \
         crossing is one ~3-percent-decay iterate. If this index moved, the \
         per-iterate decay rate changed — re-derive, do not just update this \
         pin"
    );
    assert!(
        before_crossing.ratio() > SAE_MANIFOLD_SPECTRAL_RANK_CUTOFF,
        "the crossing's predecessor (round {} iterate {}) reads {:.3e} — it \
         must still be ABOVE the cutoff, or the crossing finder is off by a \
         iterate",
        before_crossing.round,
        before_crossing.iteration,
        before_crossing.ratio()
    );
    // Within the crossing round, the walk does NOT oscillate back above the
    // cutoff after the first crossing — the 12-03 round-granular "crosses
    // once" claim, now at iterate resolution.
    for o in atom_b
        .iter()
        .filter(|o| o.round == crossing.round && o.iteration != EXIT_ITERATION)
    {
        assert!(
            o.iteration < crossing.iteration || o.ratio() <= SAE_MANIFOLD_SPECTRAL_RANK_CUTOFF,
            "round {} iterate {} reads {:.3e} AFTER the crossing at iterate {} \
             — the walk oscillated back above the cutoff, contradicting the \
             measured once-only crossing (re-derive, do not just update)",
            o.round,
            o.iteration,
            o.ratio(),
            crossing.iteration
        );
    }

    // ---- (d2) THE SWEEP'S SHARE: round 1's iteration-0 read is the state
    // AFTER the entry stages (guards + block sweep) and BEFORE the first
    // Newton step. Measured 12-04: bitwise the handed state's call-1 screen
    // read — the entry stages left atom B's data Gram untouched; the entire
    // crash is the Newton walk. ----
    let it0_round1 = atom_b
        .iter()
        .find(|o| o.round == 1 && o.iteration == 0)
        .expect("round 1 records an iteration-0 read (the post-sweep state)");
    let call1 = screen_full
        .iter()
        .find(|o| o.call_index == 1 && o.atom_idx == 1)
        .expect("call 1 recorded atom B (the handed state's read)");
    assert_eq!(
        it0_round1.evals, call1.evals,
        "round 1's iteration-0 read (post entry-sweep) must be BITWISE call \
         1's read (the handed state) — measured 12-04: the entry stages \
         (guards + block sweep) did not move atom B's data Gram, so the \
         400x round-1 crash is entirely the Newton walk. If this diverges, \
         the sweep (or a guard) now moves the Gram and the sweep/walk \
         split needs re-deriving"
    );

    // ---- (d3) ROUND 1'S SHAPE: the walk first HEALS the Gram (23x), then
    // decays it ~2500x in a smooth geometric tail. ----
    let round1_ratios: Vec<f64> = atom_b
        .iter()
        .filter(|o| o.round == 1 && o.iteration != EXIT_ITERATION)
        .map(|o| o.ratio())
        .collect();
    let round1_max = round1_ratios
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    let round1_exit = atom_b
        .iter()
        .find(|o| o.round == 1 && o.iteration == EXIT_ITERATION)
        .expect("round 1 records an exit read")
        .ratio();
    assert!(
        round1_max > 10.0 * it0_round1.ratio(),
        "round 1's walk first IMPROVES atom B's conditioning by more than an \
         order of magnitude (measured 12-04: 4.725e-7 handed → 1.103e-5 at \
         iterate 7, in-walk max {:.3e}) before the decay — the descent is \
         NOT monotone from the handed state; if the bump vanished the walk's \
         early phase changed",
        round1_max
    );
    assert!(
        round1_exit < 1e-3 * round1_max,
        "round 1's decay from the in-walk maximum to its exit read is more \
         than three orders of magnitude (measured: 1.103e-5 → 1.172e-9, a \
         2500x geometric tail over 52 iterates)"
    );

    // ---- (d4) THE FIRED STATE'S TRANSIENCE: the screen fired at round 3's
    // prepare on a 3.845e-10 read, but the reduced 2-wide basis the walk then
    // runs on re-conditions to ~1.2e-1 within one round. ----
    let round3_ratios: Vec<f64> = atom_b
        .iter()
        .filter(|o| o.round == 3 && o.iteration != EXIT_ITERATION)
        .map(|o| o.ratio())
        .collect();
    let round3_max = round3_ratios
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        round3_max > 1.0e-2,
        "round 3's walk (on the REDUCED 2-wide basis) reads a maximum ratio \
         {:.3e} — more than seven orders above the 3.845e-10 the screen \
         thresholded (measured max 1.220e-1 at iterate 7): the conditioning \
         the screen reacted to was a transient of the state; the WIDTH loss \
         is the permanent part",
        round3_max
    );

    // ---- (e) the exit-vs-entry comparison: the post-loop machinery's share. ----
    let mut exit_report: Vec<String> = Vec::new();
    for round in 1..rounds_full {
        let exit_read = atom_b
            .iter()
            .find(|o| o.round == round && o.iteration == EXIT_ITERATION)
            .expect("every round records one exit read");
        let next_entry = screen_full
            .iter()
            .find(|o| o.call_index == round + 1 && o.atom_idx == 1)
            .expect("every round's exit has a next round's entry read");
        // Measured 12-04: bitwise on EVERY round — the incumbent restore and
        // the #1026 decoder-LSQ polish are Gram-neutral on this trajectory;
        // the entire transient is the Newton loop itself.
        assert_eq!(
            exit_read.evals,
            next_entry.evals,
            "round {}'s exit read (after the loop, before the incumbent \
             restore / #1026 polish) must be BITWISE the next round's screen \
             entry read — measured 12-04 on all {} rounds. If this diverges \
             at some round, the post-loop machinery moved the Gram there and \
             the walk/post-loop attribution needs re-deriving",
            round,
            rounds_full - 1
        );
        exit_report.push(format!(
            "round {}: exit {:.3e} → next entry {:.3e} (bitwise)",
            round,
            exit_read.ratio(),
            next_entry.ratio()
        ));
    }

    // The full-dose entry count, round-counted (the 12-03 screen-call
    // receipt, now counted at the joint-fit entries themselves).
    assert_eq!(
        rounds_full, 64,
        "the full-dose criterion makes 64 joint-fit entries at inner budget \
         60 (the 12-03 receipt: 1 initial + 63 refine re-entries)"
    );

    // ---- (f) the single-seed arm: the slow walk, both streams armed. ----
    let encoder_state = base.clone();
    let amplitudes = encoder_state
        .fitted_assignment_amplitudes()
        .expect("the fitted assignment amplitudes resolve");
    let encodes = encoder_state
        .amortized_encode_target(target.view(), amplitudes.view())
        .expect("the amortized encoder prices the fixture target");
    let all_converged: Vec<bool> = encodes.converged.clone();
    let pre_fitted = encoder_state
        .try_fitted_for_rho(&rho)
        .expect("the pre-seed curved reconstruction resolves");
    let pre_sse: Vec<f64> = (0..n).map(|row| row_sse(&pre_fitted, row)).collect();
    let mut guard_probe = base.clone();
    apply_encoder_seed_mask(&mut guard_probe, &encodes, &all_converged);
    let post_fitted = guard_probe
        .try_fitted_for_rho(&rho)
        .expect("the post-seed curved reconstruction resolves");
    let accepted: Vec<usize> = (0..n)
        .filter(|&row| all_converged[row] && row_sse(&post_fitted, row) <= pre_sse[row])
        .collect();
    assert_eq!(
        accepted,
        vec![0, 1, 3, 4, 5, 6, 7],
        "the replicated guard accepts exactly the encoder's converged rows"
    );
    let mut single = base.clone();
    let mut mask1 = vec![false; n];
    mask1[accepted[0]] = true;
    apply_encoder_seed_mask(&mut single, &encodes, &mask1);
    arm();
    let g_single = single
        .penalized_quasi_laplace_criterion_with_cache(
            target.view(),
            &rho,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .expect("the single-seed criterion entry prices the state");
    let _screen_single = take();
    let iter_single: Vec<IterateObservation> = take_iterates();
    let value_single = g_single.0;
    assert_eq!(
        term_sizes(&single),
        vec![3, 3],
        "the single-seed walk does not contract (the dose-response ladder's \
         strict-prefix pin)"
    );
    let atom_b_single: Vec<&IterateObservation> =
        iter_single.iter().filter(|o| o.atom_idx == 1).collect();
    let single_rounds = iter_single.iter().map(|o| o.round).max().unwrap_or(0);
    assert_eq!(
        single_rounds, 4,
        "the single-seed criterion makes 4 joint-fit entries (the 12-03 \
         receipt: 4 screen calls — the barely-displaced state converges in ~3 \
         refine rounds)"
    );
    let min_ratio_single = atom_b_single
        .iter()
        .map(|o| o.ratio())
        .fold(f64::INFINITY, f64::min);
    assert!(
        min_ratio_single > SAE_MANIFOLD_SPECTRAL_RANK_CUTOFF,
        "atom B's worst INTERIOR-iterate ratio {:.3e} must stay above the \
         cutoff at every iterate of the single-seed walk — a crossing here \
         would contract the strict-prefix arm and contradict the \
         dose-response ladder",
        min_ratio_single
    );

    // ---- the measured within-round trajectories, for the record. ----
    let format_round = |round: usize| -> String {
        atom_b
            .iter()
            .filter(|o| o.round == round)
            .map(|o| {
                if o.iteration == EXIT_ITERATION {
                    format!("exit: {:.3e}", o.ratio())
                } else {
                    format!("it {}: {:.3e}", o.iteration, o.ratio())
                }
            })
            .collect::<Vec<_>>()
            .join("; ")
    };
    println!(
        "[#4611 iterate] full dose: {} rounds == {} screen calls; first \
         firing at call {} (atom B); first below-cutoff ITERATE read: round \
         {} iteration {} ratio {:.3e}; predecessor: round {} iteration {} \
         ratio {:.3e}",
        rounds_full,
        calls_full,
        firing.call_index,
        crossing.round,
        crossing.iteration,
        crossing.ratio(),
        before_crossing.round,
        before_crossing.iteration,
        before_crossing.ratio()
    );
    for round in 1..=(rounds_full.min(4)) {
        println!(
            "[#4611 iterate] round {} atom-B trajectory: {}",
            round,
            format_round(round)
        );
    }
    if rounds_full > 4 {
        let rest: Vec<String> = (5..=rounds_full)
            .map(|round| {
                let ratios: Vec<f64> = atom_b
                    .iter()
                    .filter(|o| o.round == round)
                    .map(|o| o.ratio())
                    .collect();
                let min = ratios.iter().cloned().fold(f64::INFINITY, f64::min);
                let max = ratios.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                format!("round {round}: min {min:.3e} max {max:.3e}")
            })
            .collect();
        println!("[#4611 iterate] late rounds (5+): {}", rest.join("; "));
    }
    println!(
        "[#4611 iterate] exit-vs-next-entry (post-loop machinery's share): {}",
        exit_report.join("; ")
    );
    println!(
        "[#4611 iterate] single seed: {} rounds, worst interior-iterate ratio \
         {:.3e}, no crossing",
        single_rounds, min_ratio_single
    );
    println!(
        "[#4611 iterate] values: full {:.12} (probed) == {:.12} (unprobed, \
         bit-identical); single {:.12}",
        value_full, g_check.0, value_single
    );
}

/// #4611 — the heal phase's COORDINATE record (the 12-04 next-step): the
/// iterate stream showed round 1's walk first HEAL atom B's Gram 23× (handed
/// 4.725e-7 → 1.103e-5 at iterate 7) before decaying it ~2500×, and the
/// 12-04 artifact attributed the heal to "the walk pulling coordinates back
/// toward data-supported geometry" — an INFERENCE, not a measurement. The
/// Newton step moves THREE state blocks (`logits`, latent `coords`, decoder
/// `β` — `apply_newton_step_impl_with_parallelism`, fit_drivers.rs:5601),
/// and the data Gram is sensitive to all of them (through the basis Φ(t) and
/// the weights a(logits)), so the Gram stream alone cannot tell coordinate
/// recovery from logits/decoder reconditioning. This test arms the probe's
/// third stream — per-iterate, per-row Euclidean distance of the latent
/// coords from the PRE-SEED reference — and answers, MEASURED 12-05:
///
/// 1. the heal phase is NOT row 7's coordinate recovery: the Gram's peak
///    conditioning (it 7) coincides with row 7 at its furthest point so far
///    (total 1.089 vs handed 0.882, atom B 1.063 vs 0.781); there is only a
///    brief partial dip (it 2–3, total 0.730). The walk AMPLIFIES the seed
///    (final 1.263 = 1.433× handed) — the 12-04 "coordinate recovery"
///    reading is falsified, and the remedy lane's displacement-cap framing
///    loses its recovery mechanism (see the basin-radius companion test for
///    the cap's direct falsification);
/// 2. the ENTRY STAGES are t-neutral, bitwise per atom — the 12-04 scope
///    note's hazard ("Gram-neutral could hide t-moves within Gram level
///    sets") does not materialise: it-0's per-atom row-7 distances are
///    bit-identical to the handed state's;
/// 3. the POST-LOOP machinery (incumbent restore + #1026 decoder-LSQ polish
///    + next entry stages) is t-neutral on every one of the 63 round
///    transitions — zero coordinate violations where the Gram was bitwise
///    neutral; the entire coordinate trajectory is the Newton walk's;
/// 4. the CROSSING (round 2, iterate 6) happens at FROZEN coordinates —
///    row 7's displacement moves <1e-2 across the whole crossing round
///    while the Gram decays through the cutoff: the crossing itself is a
///    weights/decoder event, not a coordinate event.
#[test]
fn warm_start_heal_displacement_1117() {
    use crate::manifold::tests_screen_probe_1117::{
        DisplacementObservation, EXIT_ITERATION, arm_with_displacement_reference, take,
        take_displacements, take_iterates,
    };

    let (base, target, rho) = converged_two_atom_rank_deficient_state();
    let n = base.n_obs();
    let k_atoms = base.k_atoms();
    let term_sizes = |term: &SaeManifoldTerm| -> Vec<usize> {
        term.atoms.iter().map(|atom| atom.basis_size()).collect()
    };
    // The pre-seed converged coords — the reference every displacement is
    // measured against: the state the heal phase would be recovering TOWARD.
    let reference: Vec<Array2<f64>> = base
        .assignment
        .coords
        .iter()
        .map(|coords| coords.as_matrix())
        .collect();
    // Row 7's total Euclidean displacement over every atom's latent coords.
    let row_displacement = |term: &SaeManifoldTerm, row: usize| -> f64 {
        let mut d2 = 0.0_f64;
        for atom in 0..k_atoms {
            let now = term.assignment.coords[atom].as_matrix();
            for axis in 0..reference[atom].ncols() {
                let delta = now[[row, axis]] - reference[atom][[row, axis]];
                d2 += delta * delta;
            }
        }
        d2.sqrt()
    };

    // ---- (a) the full production warm start, displacement stream armed. ----
    let mut full = base.clone();
    let warm_rows = full
        .warm_start_latents_from_amortized_encoder(target.view(), &rho)
        .expect("the production warm start runs on the fixture state");
    assert_eq!(
        warm_rows, 7,
        "the pinned guard-accepted count (accepted set [0,1,3,4,5,6,7])"
    );
    // The HANDED displacement, per atom and total, from the reference — read
    // BEFORE the entry (the criterion call below mutates `full`; the per-atom
    // handed values must not be re-read after it).
    let handed_atom_row7: Vec<f64> = (0..k_atoms)
        .map(|atom| {
            let now = full.assignment.coords[atom].as_matrix();
            let mut d2 = 0.0_f64;
            for axis in 0..reference[atom].ncols() {
                let delta = now[[7, axis]] - reference[atom][[7, axis]];
                d2 += delta * delta;
            }
            d2.sqrt()
        })
        .collect();
    let handed_row: Vec<f64> = (0..n).map(|row| row_displacement(&full, row)).collect();
    let handed_row7 = handed_row[7];
    let handed_max = handed_row.iter().cloned().fold(0.0, f64::max);
    assert!(
        handed_row7 > 0.5,
        "row 7's handed displacement {:.3e} must carry the 12-02 receipt's \
         outlier magnitude (~0.78)",
        handed_row7
    );
    assert!(
        (handed_row7 - handed_max).abs() < 1.0e-12,
        "row 7 must carry the MAX handed displacement ({:.3e} vs {:.3e})",
        handed_row7,
        handed_max
    );
    arm_with_displacement_reference(reference.clone());
    let g_full = full
        .penalized_quasi_laplace_criterion_with_cache(
            target.view(),
            &rho,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .expect("the full-dose criterion entry prices the warm-started state");
    let screen_full = take();
    // The firing receipt — the full dose fires the reduction (the 12-03
    // receipt, re-observed under the displacement-armed window).
    let firing = screen_full
        .iter()
        .find(|o| o.fired)
        .expect("the full-dose entry fires the reduction (the 12-03 receipt)");
    let iter_full = take_iterates();
    let disp_full: Vec<DisplacementObservation> = take_displacements();
    let value_full = g_full.0;
    assert_eq!(
        term_sizes(&full),
        vec![3, 2],
        "the full dose contracts atom B (the pinned receipt: value \
         10.607977673191, sizes [3,2])"
    );
    assert!(
        !disp_full.is_empty(),
        "the displacement stream captured no reads — the reference was not \
         registered or the hooks did not run; re-derive the instrument"
    );

    // ---- (b) NON-PERTURBATION: the same arm, unprobed, is bit-identical. ----
    let mut check = base.clone();
    let warm_rows_check = check
        .warm_start_latents_from_amortized_encoder(target.view(), &rho)
        .expect("the unprobed warm start runs on the fixture state");
    assert_eq!(warm_rows_check, warm_rows);
    let g_check = check
        .penalized_quasi_laplace_criterion_with_cache(
            target.view(),
            &rho,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .expect("the unprobed full-dose criterion entry prices the state");
    assert_eq!(
        g_check.0.to_bits(),
        value_full.to_bits(),
        "the displacement stream is observe-only: the probed value {} vs the \
         unprobed {} — if these differ the per-iterate coordinate reads \
         perturb the walk and every observation below is suspect",
        value_full,
        g_check.0
    );

    // ---- (c) stream shape: rounds, and the displacement stream's \
    // (round, iteration, atom) grid matches the Gram stream's. ----
    let rounds_full = iter_full.iter().map(|o| o.round).max().unwrap_or(0);
    assert_eq!(
        rounds_full, 64,
        "the full-dose criterion makes 64 joint-fit entries (the 12-04 \
         receipt — the displacement stream rides the same rounds)"
    );
    for atom in 0..k_atoms {
        let gram_reads = iter_full.iter().filter(|o| o.atom_idx == atom).count();
        let disp_reads = disp_full.iter().filter(|o| o.atom_idx == atom).count();
        assert_eq!(
            disp_reads,
            gram_reads * n,
            "atom {}: the displacement stream must record one row-read per \
             Gram read ({} Gram reads → {} displacement reads, got {})",
            atom,
            gram_reads,
            gram_reads * n,
            disp_reads
        );
    }

    // ---- (d) the entry stages' t-share: round 1's iteration-0 read vs the
    // HANDED (post-seed, PRE-entry) displacement — the coordinate analogue of
    // the 12-04 bitwise Gram-neutrality pin, closing its scope note ("the
    // sweep could move t within Gram level sets without detection"). The
    // handed values were captured BEFORE the criterion call mutated `full`.
    // ----
    let disp_at = |round: usize, iteration: usize, atom: usize, row: usize| -> Option<f64> {
        disp_full
            .iter()
            .find(|o| {
                o.round == round && o.iteration == iteration && o.atom_idx == atom && o.row == row
            })
            .map(|o| o.distance)
    };
    let mut entry_t_report: Vec<String> = Vec::new();
    for atom in 0..k_atoms {
        let it0 = disp_at(1, 0, atom, 7).expect("round 1 records an iteration-0 displacement read");
        entry_t_report.push(format!(
            "atom {atom}: handed {:.6e} → it-0 {:.6e} (Δ {:+.6e})",
            handed_atom_row7[atom],
            it0,
            it0 - handed_atom_row7[atom]
        ));
        // The bitwise pin: the entry stages (refresh, screen, guards, block
        // sweep) leave row 7's coords EXACTLY untouched — the 12-04 bitwise
        // Gram-neutrality was not hiding a coordinate move. Measured 12-05
        // (the totals also agree bitwise: handed {:.12e} vs it-0 {:.12e}).
        assert_eq!(
            it0.to_bits(),
            handed_atom_row7[atom].to_bits(),
            "atom {atom}: the entry stages moved row 7's coords (handed \
             {:.6e} → it-0 {:.6e}) — the 12-04 bitwise Gram-neutrality hid a \
             coordinate move; re-derive the entry-stages attribution",
            handed_atom_row7[atom],
            it0
        );
    }
    println!("[#4611 heal] entry stages: {}", entry_t_report.join("; "));

    // ---- (e) THE HEAL ATTRIBUTION: row 7's displacement at every iterate of
    // rounds 1–3, against the Gram trajectory at the same iterates — per atom
    // (the total conflates the entry sweep's inter-atom rotation with the
    // walk's own motion). ----
    let atom_b_gram_round = |round: usize| -> Vec<(usize, f64)> {
        iter_full
            .iter()
            .filter(|o| o.round == round && o.atom_idx == 1 && o.iteration != EXIT_ITERATION)
            .map(|o| (o.iteration, o.ratio()))
            .collect()
    };
    let row7_at = |round: usize, iteration: usize| -> Vec<f64> {
        (0..k_atoms)
            .map(|atom| disp_at(round, iteration, atom, 7).unwrap_or(f64::NAN))
            .collect()
    };
    let total = |per_atom: &[f64]| -> f64 { per_atom.iter().map(|d| d * d).sum::<f64>().sqrt() };
    let format_trajectory = |round: usize, gram: &[(usize, f64)], head: usize| -> String {
        gram.iter()
            .take(head)
            .filter_map(|(it, ratio)| {
                let per_atom = row7_at(round, *it);
                let per: Vec<String> = per_atom.iter().map(|d| format!("{d:.4e}")).collect();
                Some(format!(
                    "it {it}: gram {ratio:.3e} |Δt7| [{}, tot {:.4e}]",
                    per.join(", "),
                    total(&per_atom)
                ))
            })
            .collect::<Vec<_>>()
            .join("; ")
    };
    let round1_gram = atom_b_gram_round(1);
    println!(
        "[#4611 heal] round 1, it 0-11: {}",
        format_trajectory(1, &round1_gram, 12)
    );
    println!("[#4611 heal] round 1, last 6: {}", {
        let len = round1_gram.len();
        let tail: Vec<(usize, f64)> = round1_gram[len.saturating_sub(6)..].to_vec();
        format_trajectory(1, &tail, 6)
    });
    let round2_gram = atom_b_gram_round(2);
    println!(
        "[#4611 heal] round 2 (the crossing round), it 0-11: {}",
        format_trajectory(2, &round2_gram, 12)
    );
    let round3_gram = atom_b_gram_round(3);
    println!(
        "[#4611 heal] round 3 (post-fire, reduced width), it 0-7: {}",
        format_trajectory(3, &round3_gram, 8)
    );
    // ---- (e2) THE MEASURED PINS: the heal phase's coordinate story.
    // Measured 12-05 — the 12-04 reading ("the walk pulling coordinates
    // back toward data-supported geometry; fast coordinate recovery, slow
    // basin commitment") is FALSIFIED at coordinate resolution: ----
    // (i) the walk's displacement MINIMUM (it 2–3, total 0.730) is a PARTIAL
    // recovery only — below handed but nowhere near the reference;
    let round1_totals: Vec<f64> = round1_gram
        .iter()
        .map(|(it, _)| total(&row7_at(1, *it)))
        .collect();
    let round1_min = round1_totals.iter().cloned().fold(f64::INFINITY, f64::min);
    assert!(
        round1_min < 0.85 * handed_row7,
        "round 1's walk dips row 7's total displacement below the handed \
         value (measured min {round1_min:.4e} vs handed {handed_row7:.4e}) — \
         the partial recovery is real"
    );
    assert!(
        round1_min > 0.5 * handed_row7,
        "round 1's dip stays above HALF the handed displacement (measured \
         {round1_min:.4e}) — the walk never approaches the pre-seed \
         reference; the recovery is partial, not a basin return"
    );
    // (ii) THE FALSIFICATION PIN: the Gram's in-walk conditioning PEAK (the
    // 23x heal, it 7) coincides with row 7 FURTHER from the reference than
    // the handed state — the Gram heal is NOT row 7's coordinate recovery.
    let heal_peak = round1_gram
        .iter()
        .zip(round1_totals.iter())
        .max_by(|a, b| {
            a.0.1
                .partial_cmp(&b.0.1)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|((it, _ratio), total_at)| (*it, *total_at))
        .expect("round 1 has a peak-ratio iterate");
    assert!(
        heal_peak.1 > handed_row7,
        "THE falsification: the Gram heal's peak iterate ({}) reads row 7's \
         total displacement {:.4e} — ABOVE the handed {:.4e}. The 12-04 \
         attribution of the heal to coordinate recovery is wrong: the Gram \
         improves while row 7 moves AWAY from the pre-seed reference (the \
         heal lives in the weights/decoder blocks, or in other rows' basis \
         geometry)",
        heal_peak.0,
        heal_peak.1,
        handed_row7
    );
    // (iii) round 1's EXIT is already an AMPLIFICATION of the seed.
    let round1_exit_total = {
        let per_atom = row7_at(1, EXIT_ITERATION);
        total(&per_atom)
    };
    assert!(
        round1_exit_total > handed_row7,
        "round 1's exit displacement {:.4e} exceeds the handed {:.4e} — the \
         walk amplifies the seed within its first round",
        round1_exit_total,
        handed_row7
    );
    // (iv) the CROSSING round's coordinates are FROZEN: the Gram decays
    // through the cutoff (round 2, it 6) with row 7 essentially unmoved —
    // the crossing is a weights/decoder event, not a coordinate event.
    let round2_totals: Vec<f64> = round2_gram
        .iter()
        .map(|(it, _)| total(&row7_at(2, *it)))
        .collect();
    let round2_spread = round2_totals
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max)
        - round2_totals.iter().cloned().fold(f64::INFINITY, f64::min);
    assert!(
        round2_spread < 1.0e-2,
        "round 2 (the crossing round) moves row 7's total displacement by \
         only {:.3e} across all its iterates — the crossing at iterate 6 \
         happens at FROZEN coordinates",
        round2_spread
    );
    // (v) the post-fire walk's downward excursion, then the final
    // AMPLIFICATION: row 7 ends 43 percent further than the seed left it.
    let round3_totals: Vec<f64> = round3_gram
        .iter()
        .map(|(it, _)| total(&row7_at(3, *it)))
        .collect();
    let round3_min = round3_totals.iter().cloned().fold(f64::INFINITY, f64::min);
    let round2_exit_total = {
        let per_atom = row7_at(2, EXIT_ITERATION);
        total(&per_atom)
    };
    assert!(
        round3_min < 0.6 * round2_exit_total,
        "round 3's reduced-basis walk pulls row 7's displacement down to \
         {:.4e} (below 0.6 x round 2's exit {:.4e}) before re-parking it — \
         the width loss frees substantial coordinate motion",
        round3_min,
        round2_exit_total
    );
    let final_row7_pin = row_displacement(&full, 7);
    assert!(
        final_row7_pin > 1.4 * handed_row7,
        "row 7's FINAL displacement {:.4e} is more than 1.4x the handed \
         {:.4e} (measured 1.433x) — the walk COMMITS to and AMPLIFIES the \
         seed's displacement; it does not recover it",
        final_row7_pin,
        handed_row7
    );
    // The handed vs it-0 comparison at full precision (the bitwise
    // per-atom equality is asserted in (d); this print carries the totals).
    let it0_row7 = row7_at(1, 0);
    println!(
        "[#4611 heal] handed |Δt7| {:.12e} vs it-0 {:.12e} (Δ {:+.3e}); per-atom \
         handed [{:.12e}, {:.12e}] → it-0 [{:.12e}, {:.12e}]",
        handed_row7,
        total(&it0_row7),
        total(&it0_row7) - handed_row7,
        handed_atom_row7[0],
        handed_atom_row7[1],
        it0_row7[0],
        it0_row7[1]
    );

    // ---- (f) the post-loop machinery's t-share: every round's EXIT read vs
    // the NEXT round's iteration-0 read, per row — the coordinate analogue of
    // the 12-04 bitwise exit-vs-entry Gram pin. Measured below (the restore /
    // polish / next-entry-stages span may move t where it was Gram-neutral).
    // ----
    let mut exit_t_report: Vec<String> = Vec::new();
    let mut exit_t_violations: Vec<String> = Vec::new();
    for round in 1..rounds_full {
        for atom in 0..k_atoms {
            for row in 0..n {
                let exit_read = disp_at(round, EXIT_ITERATION, atom, row)
                    .expect("every round records an exit displacement read");
                let next_it0 = disp_at(round + 1, 0, atom, row)
                    .expect("every round's exit has a next round's it-0 read");
                if (exit_read - next_it0).abs() > 1.0e-12 * (1.0 + exit_read.abs()) {
                    exit_t_violations.push(format!(
                        "round {round} atom {atom} row {row}: exit {exit_read:.6e} \
                         → next it-0 {next_it0:.6e}"
                    ));
                }
            }
        }
        if round <= 3 {
            let exit_row7 = {
                let mut d2 = 0.0_f64;
                for atom in 0..k_atoms {
                    let d = disp_at(round, EXIT_ITERATION, atom, 7).unwrap_or(f64::NAN);
                    d2 += d * d;
                }
                d2.sqrt()
            };
            exit_t_report.push(format!("round {round} exit |Δt7| {exit_row7:.6e}"));
        }
    }
    println!(
        "[#4611 heal] post-loop (exit → next it-0): {} violations over {} \
         rounds; {}",
        exit_t_violations.len(),
        rounds_full - 1,
        exit_t_report.join("; ")
    );
    for violation in exit_t_violations.iter().take(8) {
        println!("[#4611 heal]   {violation}");
    }
    // The post-loop machinery is t-NEUTRAL on every round transition: the
    // incumbent restore, the #1026 decoder-LSQ polish, and the next round's
    // entry stages move no row's coordinates anywhere along the trajectory
    // (measured 12-05: 0 violations over 63 rounds x 2 atoms x 8 rows) —
    // the 12-04 bitwise Gram-neutrality was not hiding coordinate motion.
    assert!(
        exit_t_violations.is_empty(),
        "the post-loop machinery moved coordinates on {} round \
         transitions (first: {:?}) — the 12-04 Gram-neutrality was hiding \
         coordinate motion; re-derive the post-loop attribution",
        exit_t_violations.len(),
        exit_t_violations.first()
    );

    // ---- (g) where row 7 ENDS: the entry's final coords vs the reference,
    // per atom — the walk's COMMITMENT, against the handed displacement.
    // ----
    let final_atom_row7: Vec<f64> = (0..k_atoms)
        .map(|atom| {
            let now = full.assignment.coords[atom].as_matrix();
            let mut d2 = 0.0_f64;
            for axis in 0..reference[atom].ncols() {
                let delta = now[[7, axis]] - reference[atom][[7, axis]];
                d2 += delta * delta;
            }
            d2.sqrt()
        })
        .collect();
    let final_row7 = row_displacement(&full, 7);
    println!(
        "[#4611 heal] row 7 final |Δt| {:.6e} per-atom [{:.6e}, {:.6e}] (handed \
         {:.6e} [{:.6e}, {:.6e}]); first firing at screen call {}; values: \
         full {:.12} == unprobed {:.12} bit-identical",
        final_row7,
        final_atom_row7[0],
        final_atom_row7[1],
        handed_row7,
        handed_atom_row7[0],
        handed_atom_row7[1],
        firing.call_index,
        value_full,
        g_check.0
    );
}

/// #4611 — the DISPLACEMENT DOSE-RESPONSE, row 7 ALONE at λ·(encoder − base)
/// (the remedy lane's decisive measurement): the 12-02 dose ladder seeded
/// ROW PREFIXES of the guard-accepted set, so its cliff reads "only the full
/// dose (row 7 included) contracts" — row 7's displacement never ran ALONE,
/// and no intermediate displacement was ever priced. This test seeds row 7
/// alone at a geometric ladder of λ along the encoder's direction, holding
/// every other row at the converged state: the seed's direction and support
/// fixed, its magnitude the only variable. MEASURED 12-05 — the hazard is
/// NOT a displacement radius, and the seed-side displacement-cap remedy is
/// falsified as a simple cap:
///
/// - the contraction set is TWO DISJOINT WINDOWS: a narrow low window
///   (λ ∈ [1/32, 1/16], displacement 0.028–0.055) and a high window
///   (λ ≥ 5/8, displacement ≥ 0.55, including the production magnitude
///   λ=1 = the full-dose row-7 displacement);
/// - between them lies a BROAD RECOVERY ZONE (λ ∈ [1/8, 1/2], displacement
///   0.11–0.44) where the walk returns row 7 to the pre-seed optimum
///   exactly (final |Δt| ~1e-6) and prices the un-seeded optimum —
///   a displacement LARGER than the low window's contracting seeds
///   recovers fully;
/// - every firing is an EARLY transient (refine call 3–4, fired ratio
///   3.6–6.4e-10, the same knife-edge band as the full dose's call-3
///   firing), and every contracting arm grinds the full 64-call protocol
///   while every recovering arm terminates in 5–7 calls;
/// - the smallest seed (λ=1/64) is a THIRD outcome: no firing, full
///   coordinate recovery, but the protocol terminates at the 10.297
///   slow-walk plateau (12-02's budget falsification showed the walk
///   continues to the optimum given budget).
///
/// Remedy implication (corrected 12-06 by the companion mechanism test
/// `warm_start_low_window_mechanism_1117`): a cap at any threshold either
/// misses the low window or blocks harmless mid-range seeds — the simple
/// cap dies. The 12-05 draft of this note conjectured a deferral-style
/// screen would save the LOW window ("the walk there recovers"); the
/// mechanism test MEASURED the λ=1/16 arm's own trajectory and falsified
/// that too — the low window's pre-fire walk never returns row 7 below 2×
/// its seeded displacement, crosses the cutoff at frozen coordinates, and
/// parks row 7 at the full dose's own final coordinates (1.2633 vs
/// 1.262941) after amplifying its seed 22.9×. BOTH windows converge to the
/// SAME displaced-basin optimum — the remedy lane is ONE problem (a
/// penalty-aware acceptance guard at the seed, or settling whether the
/// rank-2 basin is the penalized optimum itself — the screen-suppressed
/// arm), not two.
#[test]
fn warm_start_displacement_basin_radius_1117() {
    let (base, target, rho) = converged_two_atom_rank_deficient_state();
    let k_atoms = base.k_atoms();
    let term_sizes = |term: &SaeManifoldTerm| -> Vec<usize> {
        term.atoms.iter().map(|atom| atom.basis_size()).collect()
    };
    let reference: Vec<Array2<f64>> = base
        .assignment
        .coords
        .iter()
        .map(|coords| coords.as_matrix())
        .collect();
    let row7_displacement = |term: &SaeManifoldTerm| -> f64 {
        let mut d2 = 0.0_f64;
        for atom in 0..k_atoms {
            let now = term.assignment.coords[atom].as_matrix();
            for axis in 0..reference[atom].ncols() {
                let delta = now[[7, axis]] - reference[atom][[7, axis]];
                d2 += delta * delta;
            }
        }
        d2.sqrt()
    };
    // The encoder, computed once on the converged state exactly as
    // production does (construction.rs:4908–4909) — the seed DIRECTION.
    let encoder_state = base.clone();
    let amplitudes = encoder_state
        .fitted_assignment_amplitudes()
        .expect("the fitted assignment amplitudes resolve");
    let encodes = encoder_state
        .amortized_encode_target(target.view(), amplitudes.view())
        .expect("the amortized encoder prices the fixture target");
    assert!(
        encodes.converged[7],
        "row 7's encoder seed converged (it is in the full dose's accepted \
         set — the direction this ladder scales)"
    );

    // Seed row 7 ALONE at base + λ·(encoder − base): the mask-is-the-dose
    // intervention style of apply_encoder_seed_mask, magnitude-scaled.
    let seed_row7_scaled = |term: &mut SaeManifoldTerm, lambda: f64| {
        for atom in 0..term.k_atoms() {
            let d = term.atoms[atom].latent_dim();
            if d == 0 {
                continue;
            }
            let mut coords = term.assignment.coords[atom].as_matrix();
            for axis in 0..d {
                let delta = encodes.coords[atom][[7, axis]] - reference[atom][[7, axis]];
                coords[[7, axis]] = reference[atom][[7, axis]] + lambda * delta;
            }
            let flat = Array1::from_iter(coords.iter().copied());
            term.assignment.coords[atom].set_flat(flat.view());
        }
        term.refresh_basis_from_current_coords()
            .expect("the basis caches refresh at the scaled coords");
    };

    let lambdas = [
        0.0_f64,
        1.0 / 64.0,
        1.0 / 32.0,
        1.0 / 16.0,
        1.0 / 8.0,
        1.0 / 4.0,
        3.0 / 8.0,
        1.0 / 2.0,
        5.0 / 8.0,
        3.0 / 4.0,
        1.0,
    ];
    // The SIGNED seeded deltas per atom, axis 0 (the direction the ladder
    // walks along, for the record — the magnitudes above are its parameter;
    // this fixture's atoms are 1-D so axis 0 is the whole coordinate).
    let signed_seed: Vec<f64> = (0..k_atoms)
        .map(|atom| encodes.coords[atom][[7, 0]] - reference[atom][[7, 0]])
        .collect();
    println!(
        "[#4611 basin] seed direction (row 7, per atom): [{:+.6e}, {:+.6e}]",
        signed_seed[0], signed_seed[1]
    );
    let mut arms: Vec<(
        f64,
        Vec<usize>,
        f64,
        f64,
        usize,
        Option<(usize, usize, f64)>,
    )> = Vec::new();
    let mut ladder_report: Vec<String> = Vec::new();
    for &lambda in &lambdas {
        let mut arm = base.clone();
        seed_row7_scaled(&mut arm, lambda);
        let seeded = row7_displacement(&arm);
        if lambda == 0.0 {
            assert_eq!(
                seeded, 0.0,
                "the λ=0 arm seeds nothing — it is the plain-entry control"
            );
        }
        // Arm the screen stream for this arm only: the firing receipt (WHICH
        // refine round the screen fired on, at what ratio) is part of the
        // ladder's readout. Observe-only (the 12-03/12-04 bit-identity
        // receipts); drained before the next arm re-arms.
        crate::manifold::tests_screen_probe_1117::arm();
        let outcome = arm.penalized_quasi_laplace_criterion_with_cache(
            target.view(),
            &rho,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        );
        let screen_arm = crate::manifold::tests_screen_probe_1117::take();
        let calls = screen_arm.iter().map(|o| o.call_index).max().unwrap_or(0);
        let firing = screen_arm
            .iter()
            .find(|o| o.fired)
            .map(|o| (o.call_index, o.atom_idx, o.ratio()));
        let value = match outcome {
            Ok(evaluated) => evaluated.0,
            Err(refusal) => {
                ladder_report.push(format!(
                    "λ={lambda:.4} seeded|Δt|={seeded:.6e} REFUSED: {refusal}"
                ));
                continue;
            }
        };
        let sizes = term_sizes(&arm);
        let final_disp = row7_displacement(&arm);
        arms.push((lambda, sizes.clone(), value, final_disp, calls, firing));
        ladder_report.push(format!(
            "λ={lambda:.4} seeded|Δt|={seeded:.6e} value={value:.12} \
             sizes={sizes:?} final|Δt|={final_disp:.6e} calls={calls} \
             fired={:?}",
            firing
        ));
    }
    println!(
        "[#4611 basin] row-7-alone ladder:\n  {}",
        ladder_report.join("\n  ")
    );

    // ---- the ladder's measured structure, pinned. The hazard is NOT a
    // monotone function of the seed displacement: along the row-7 direction,
    // the screen-firing set is TWO DISJOINT WINDOWS — a narrow low window
    // (λ ∈ [1/32, 1/16], displacement 0.028–0.055) and a high window
    // (λ ≥ 5/8, displacement ≥ 0.55) — with a BROAD RECOVERY ZONE between
    // them (λ ∈ [1/8, 1/2], displacement 0.11–0.44) where the walk returns
    // row 7 to the pre-seed optimum exactly (final |Δt| ~1e-6) and prices
    // the un-seeded optimum. Every firing is an EARLY transient (refine
    // call 3–4, fired ratio 3.6–6.4e-10 — the knife-edge band again), and
    // every contracting arm grinds the full 64-call protocol where every
    // recovering arm terminates in 5–7 calls.
    // ----
    // (1) The control: the plain entry from the converged state.
    let control = arms
        .first()
        .cloned()
        .expect("the λ=0 arm must price (the control)");
    let (control_lambda, control_sizes, control_value, control_final, control_calls, control_fired) =
        control;
    assert_eq!(control_lambda, 0.0);
    assert_eq!(
        control_sizes,
        vec![3, 3],
        "the λ=0 control is the plain entry — no contraction without a seed"
    );
    assert!(
        (control_value - 5.795637927011).abs() < 1.0e-9,
        "the λ=0 control prices the un-seeded optimum (measured 12-05: \
         5.795637927011, the 12-02 budget-240 receipt's 5.79586 target at \
         the production budget) — got {}",
        control_value
    );
    assert!(
        control_final < 1.0e-6,
        "the plain entry leaves row 7 at the converged coords (moved \
         {:.3e}) — the fixture's own convergence receipt",
        control_final
    );
    assert_eq!(
        control_calls, 4,
        "the plain entry's protocol terminates in 4 calls (measured 12-05) — \
         the fixture state is already the protocol's fixed point"
    );
    assert!(
        control_fired.is_none(),
        "the plain entry never fires the screen"
    );
    println!(
        "[#4611 basin] λ=0 control: value {:.12} (the plain entry's own \
         receipt), final |Δt7| {:.3e}",
        control_value, control_final
    );
    // (2) The recovering zone: no contraction, the optimum's value, and FULL
    // coordinate recovery — the walk from a MID-RANGE displacement returns
    // row 7 to the pre-seed state.
    for (lambda, sizes, value, final_disp, calls, fired) in arms.iter() {
        if (*lambda >= 1.0 / 8.0 && *lambda <= 1.0 / 2.0) || *lambda == 1.0 / 64.0 {
            assert_eq!(
                sizes,
                &vec![3, 3],
                "λ={lambda}: the mid-range seeds must NOT contract — the \
                 recovery zone (measured 12-05)"
            );
            assert!(
                fired.is_none(),
                "λ={lambda}: the recovering arms never fire the screen"
            );
            assert!(
                *final_disp < 1.0e-5,
                "λ={lambda}: the walk returns row 7 to the pre-seed coords \
                 (final |Δt| {final_disp:.3e}) — full coordinate recovery"
            );
            assert!(
                *calls <= 7,
                "λ={lambda}: the recovering arms terminate the protocol in \
                 few calls (measured 5–7), not the 64-call grind (got \
                 {calls})"
            );
            if *lambda >= 1.0 / 8.0 {
                assert!(
                    (value - control_value).abs() < 1.0e-3,
                    "λ={lambda}: the mid-range arms price the un-seeded \
                     optimum ({} vs the control {})",
                    value,
                    control_value
                );
            } else {
                // λ=1/64: the third outcome — the protocol TERMINATES at the
                // 10.297 plateau (12-02's slow walk) with row 7 already
                // recovered; the budget-240 falsification (12-02) showed the
                // walk continues to the optimum given budget.
                assert!(
                    *value > 9.0,
                    "λ={lambda}: the smallest seed terminates at the \
                     slow-walk plateau (measured 10.296830), not the \
                     optimum — got {value}"
                );
            }
        }
    }
    // (3) The two contraction windows, and the non-monotone pin — the
    // finding itself: there are seeds SMALLER and LARGER than a recovering
    // seed that both contract.
    let contracted = |lambda: f64| -> bool {
        arms.iter()
            .find(|(l, ..)| *l == lambda)
            .is_some_and(|(_, sizes, ..)| sizes.as_slice() == [3, 2])
    };
    for (lambda, sizes, value, final_disp, calls, fired) in arms.iter() {
        if *lambda == 1.0 / 32.0 || *lambda == 1.0 / 16.0 || *lambda >= 5.0 / 8.0 {
            assert_eq!(
                sizes,
                &vec![3, 2],
                "λ={lambda}: the two contraction windows (measured 12-05: \
                 [1/32, 1/16] and ≥5/8)"
            );
            let Some(fired_receipt) = fired else {
                panic!("λ={lambda}: a contracting arm must have a firing receipt");
            };
            let (fired_call, fired_ratio) = (fired_receipt.0, fired_receipt.2);
            assert!(
                fired_call <= 4,
                "λ={lambda}: the firing is an EARLY transient (refine call \
                 {fired_call}, ratio {fired_ratio:.3e} — the 12-03 full-dose \
                 receipt's call 3, the same knife-edge band)"
            );
            assert!(
                *final_disp > 1.0,
                "λ={lambda}: the contracted walk parks row 7 in the \
                 displaced basin (final |Δt| {final_disp:.3e})"
            );
            assert_eq!(
                *calls, 64,
                "λ={lambda}: the contracted arms grind the full 64-call \
                 protocol"
            );
            assert!(
                *value > control_value + 4.0,
                "λ={lambda}: the contraction is materially damaging ({} vs \
                 the control {})",
                value,
                control_value
            );
        }
    }
    assert!(
        contracted(1.0 / 16.0) && !contracted(1.0 / 4.0) && contracted(1.0),
        "THE non-monotonicity pin: λ=1/16 (displacement 0.055) contracts, \
         λ=1/4 (0.220) fully recovers, λ=1 (0.882) contracts — the hazard \
         is not a displacement radius; a seed-side cap at ANY threshold \
         either misses the low window or blocks harmless mid-range seeds"
    );
    // Every non-refused arm priced a finite value.
    assert!(
        arms.iter().all(|(_, _, value, _, _, _)| value.is_finite()),
        "every priced arm must be finite"
    );
}

/// #4611 — the LOW contraction window's MECHANISM (the 12-05 two-window
/// finding's open question): the basin ladder (the previous test) found the
/// contraction set is two disjoint windows — low λ ∈ [1/32, 1/16]
/// (displacement 0.028–0.055) and high λ ≥ 5/8 — with a broad recovery zone
/// between. The 12-05 reading split the remedy lane on an INFERENCE: "a
/// deferral-style screen would save the LOW window (the walk there recovers —
/// the settled Gram is the fixture's natural 2.7e-4)" was extrapolated from
/// the single-seed contrast arm, not measured on a low-window arm's own
/// trajectory. This test runs the λ=1/16 arm (seeded |Δt| 0.055, fires at
/// screen call 4) under the FULL three-stream instrument — screen reads,
/// per-iterate atom-B Gram ratios, per-iterate row-7 displacements — and
/// measures the pre-fire walk's actual direction and the crossing's location
/// at iterate resolution. MEASURED 12-06 — the deferral split is FALSIFIED:
/// the low window's walk does NOT recover. Its first iterate amplifies the
/// 0.055 seed 8.5× (|Δt7| 4.67e-1); the pre-fire walk's minimum interior
/// displacement (1.28e-1) never returns below 2× the seed; the Gram (handed
/// at the fixture's natural 2.528e-4) heals weakly (~57×, to 1.44e-2 at it
/// 8) then descends to 2.16e-8 within round 1; the cutoff crossing lands in
/// round 3 (it 9) at FROZEN coordinates (spread < 2e-4), the screen fires
/// at call 4 on round 3's exit read (4.215e-10), and the walk parks row 7
/// at 1.2633 — within 4e-4 of the FULL dose's own final coordinates
/// (1.262941, the heal test's receipt). Every contracting dose, from 1/32
/// to 1, converges to the SAME displaced-basin optimum; the low-dose walk
/// just amplifies its seed 22.9× to get there.
#[test]
fn warm_start_low_window_mechanism_1117() {
    use crate::manifold::tests_screen_probe_1117::{
        DisplacementObservation, EXIT_ITERATION, arm_with_displacement_reference, take,
        take_displacements, take_iterates,
    };

    let (base, target, rho) = converged_two_atom_rank_deficient_state();
    let k_atoms = base.k_atoms();
    let term_sizes = |term: &SaeManifoldTerm| -> Vec<usize> {
        term.atoms.iter().map(|atom| atom.basis_size()).collect()
    };
    let reference: Vec<Array2<f64>> = base
        .assignment
        .coords
        .iter()
        .map(|coords| coords.as_matrix())
        .collect();
    // The encoder direction, exactly as the basin ladder computes it.
    let encoder_state = base.clone();
    let amplitudes = encoder_state
        .fitted_assignment_amplitudes()
        .expect("the fitted assignment amplitudes resolve");
    let encodes = encoder_state
        .amortized_encode_target(target.view(), amplitudes.view())
        .expect("the amortized encoder prices the fixture target");
    assert!(encodes.converged[7]);

    // Seed row 7 alone at λ = 1/16 (the low window's upper edge — the
    // ladder's receipt: seeded |Δt| 0.055, fires at screen call 4, sizes
    // [3,2], value 10.529880715873).
    let lambda = 1.0_f64 / 16.0;
    let mut arm = base.clone();
    {
        for atom in 0..arm.k_atoms() {
            let d = arm.atoms[atom].latent_dim();
            if d == 0 {
                continue;
            }
            let mut coords = arm.assignment.coords[atom].as_matrix();
            for axis in 0..d {
                let delta = encodes.coords[atom][[7, axis]] - reference[atom][[7, axis]];
                coords[[7, axis]] = reference[atom][[7, axis]] + lambda * delta;
            }
            let flat = Array1::from_iter(coords.iter().copied());
            arm.assignment.coords[atom].set_flat(flat.view());
        }
        arm.refresh_basis_from_current_coords()
            .expect("the basis caches refresh at the scaled coords");
    }
    let seeded_disp = {
        let mut d2 = 0.0_f64;
        for atom in 0..k_atoms {
            let now = arm.assignment.coords[atom].as_matrix();
            for axis in 0..reference[atom].ncols() {
                let delta = now[[7, axis]] - reference[atom][[7, axis]];
                d2 += delta * delta;
            }
        }
        d2.sqrt()
    };
    assert!(
        (seeded_disp - 5.510298e-2).abs() < 1.0e-6,
        "the λ=1/16 arm's seeded displacement must match the ladder's receipt \
         ({seeded_disp:.6e})"
    );

    arm_with_displacement_reference(reference.clone());
    let outcome = arm.penalized_quasi_laplace_criterion_with_cache(
        target.view(),
        &rho,
        None,
        60,
        0.4,
        1.0e-8,
        1.0e-8,
    );
    let value = outcome
        .expect("the λ=1/16 arm prices (the ladder receipt)")
        .0;
    let screen = take();
    let iterates = take_iterates();
    let displacements: Vec<DisplacementObservation> = take_displacements();

    // ---- the ladder's own receipts, re-pinned under the three-stream window.
    assert_eq!(
        term_sizes(&arm),
        vec![3, 2],
        "the λ=1/16 arm contracts atom B (the ladder receipt)"
    );
    let calls = screen.iter().map(|o| o.call_index).max().unwrap_or(0);
    assert_eq!(calls, 64, "the contracted arm grinds the full protocol");
    let firing = screen
        .iter()
        .find(|o| o.fired)
        .expect("the λ=1/16 arm fires the screen (the ladder receipt)");
    assert_eq!(
        firing.atom_idx, 1,
        "the firing is atom B (the ladder receipt)"
    );
    assert!(
        firing.call_index <= 4,
        "the firing is an early transient (call {}, the ladder receipt)",
        firing.call_index
    );
    let rounds = iterates.iter().map(|o| o.round).max().unwrap_or(0);
    assert_eq!(rounds, 64, "64 joint-fit entries (the 12-04 receipt)");

    // ---- the trajectory printouts: rounds 1..=5 (the firing is at call ≤ 4,
    // so the pre-fire walk is rounds 1..firing_call, the post-fire walk
    // everything after), gram ratio + row-7 total displacement per iterate.
    let disp_at = |round: usize, iteration: usize, atom: usize, row: usize| -> Option<f64> {
        displacements
            .iter()
            .find(|o| {
                o.round == round && o.iteration == iteration && o.atom_idx == atom && o.row == row
            })
            .map(|o| o.distance)
    };
    let row7_total = |round: usize, iteration: usize| -> f64 {
        let mut d2 = 0.0_f64;
        for atom in 0..k_atoms {
            if let Some(d) = disp_at(round, iteration, atom, 7) {
                d2 += d * d;
            }
        }
        d2.sqrt()
    };
    let gram_at = |round: usize, iteration: usize| -> Option<f64> {
        iterates
            .iter()
            .find(|o| o.round == round && o.iteration == iteration && o.atom_idx == 1)
            .map(|o| o.ratio())
    };
    let round_iter_count = |round: usize| -> usize {
        iterates
            .iter()
            .filter(|o| o.round == round && o.iteration != EXIT_ITERATION && o.atom_idx == 1)
            .count()
    };
    let mut trajectory = String::new();
    for round in 1..=5usize.min(firing.call_index + 1) {
        let its = round_iter_count(round);
        let head: Vec<usize> = (0..its.min(12)).collect();
        let mut lines: Vec<String> = head
            .iter()
            .map(|&it| {
                format!(
                    "it {it}: gram {:.3e} |Δt7| {:.4e}",
                    gram_at(round, it).unwrap_or(f64::NAN),
                    row7_total(round, it)
                )
            })
            .collect();
        if its > 16 {
            for it in its.saturating_sub(4)..its {
                lines.push(format!(
                    "it {it}: gram {:.3e} |Δt7| {:.4e}",
                    gram_at(round, it).unwrap_or(f64::NAN),
                    row7_total(round, it)
                ));
            }
        }
        lines.push(format!(
            "exit: gram {:.3e} |Δt7| {:.4e}",
            gram_at(round, EXIT_ITERATION).unwrap_or(f64::NAN),
            row7_total(round, EXIT_ITERATION)
        ));
        trajectory.push_str(&format!(
            "  round {round} ({} iterates): {}\n",
            its,
            lines.join("; ")
        ));
    }
    println!(
        "[#4611 low-window] λ=1/16 seeded |Δt| {:.6e}, value {:.12}, fired at \
         call {} (ratio {:.3e}), sizes {:?}\n{}",
        seeded_disp,
        value,
        firing.call_index,
        firing.ratio(),
        term_sizes(&arm),
        trajectory
    );

    // ---- the measured mechanism, pinned (12-06). The basin test's 12-05
    // remedy note — "a deferral-style screen would save the LOW window (the
    // walk there recovers)" — was an inference from the single-seed arm, and
    // this trajectory FALSIFIES it:
    // ----
    // (i) NO recovery: no interior iterate of the pre-fire walk returns row 7
    // below TWICE its seeded displacement (measured min 1.283e-1 at round 1
    // it 2, vs seeded 5.510e-2 — the walk amplifies immediately: it 1 reads
    // 4.673e-1, 8.5x the seed in one iterate).
    let prefire_min = {
        let mut min = f64::INFINITY;
        for round in 1..firing.call_index {
            for it in 1..round_iter_count(round) {
                min = min.min(row7_total(round, it));
            }
        }
        min
    };
    assert!(
        prefire_min > 2.0 * seeded_disp,
        "THE low-window falsification: the pre-fire walk's minimum row-7 \
         displacement {prefire_min:.4e} stays above 2x the seeded \
         {seeded_disp:.4e} — the walk does NOT recover (the 12-05 deferral \
         reading dies)"
    );
    // (ii) the crossing happens at FROZEN coordinates, in the round whose
    // exit read is the fired read (call k fires on round k−1's exit state):
    let crossing_round = firing.call_index - 1;
    let crossing_spread = {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for it in 0..round_iter_count(crossing_round) {
            let d = row7_total(crossing_round, it);
            lo = lo.min(d);
            hi = hi.max(d);
        }
        hi - lo
    };
    assert!(
        crossing_spread < 1.0e-3,
        "the crossing round {crossing_round} moves row 7 by only \
         {crossing_spread:.3e} across all its iterates — the crossing is a \
         weights/decoder event at frozen coordinates (the full dose's own \
         12-05 receipt, reproduced at 1/16 the seed)"
    );
    let crossing_exit = gram_at(crossing_round, EXIT_ITERATION)
        .expect("the crossing round records an exit gram read");
    assert!(
        (crossing_exit - firing.ratio()).abs() < 1.0e-6 * firing.ratio(),
        "the fired read IS the crossing round's exit read ({crossing_exit:.3e} \
         vs {:.3e}) — the round/screen alignment holds on this arm",
        firing.ratio()
    );
    // (iii) the walk's shape: a WEAK heal (round 1's peak ratio ~57x its
    // handed value — the full dose healed 23x) then a deep descent whose
    // round-1 exit is already 1e-8:
    let handed_ratio = gram_at(1, 0).expect("round 1 records an it-0 gram read");
    let round1_peak = (0..round_iter_count(1))
        .filter_map(|it| gram_at(1, it))
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        round1_peak > 10.0 * handed_ratio,
        "round 1's weak heal: peak {round1_peak:.3e} vs handed {handed_ratio:.3e} \
         (measured 57x — the full dose's 23x heal at 1/16 the dose)"
    );
    let round1_exit = gram_at(1, EXIT_ITERATION).expect("round 1 exit gram read");
    assert!(
        round1_exit < 1.0e-7,
        "round 1's exit ratio {round1_exit:.3e} — the descent is one round \
         deep (measured 2.161e-8) before the crossing round even starts"
    );
    // (iv) THE same-basin pin: the final coordinates are the full-dose arm's
    // own final state (the heal test's 1.262941) — every contracting dose,
    // from 1/32 to 1, parks row 7 at the SAME displaced-basin optimum:
    assert!(
        (value - 10.529880715873).abs() < 1.0e-9,
        "the λ=1/16 arm's value must match the ladder receipt (got {value:.12})"
    );
    let final_disp_check = {
        let mut d2 = 0.0_f64;
        for atom in 0..k_atoms {
            let now = arm.assignment.coords[atom].as_matrix();
            for axis in 0..reference[atom].ncols() {
                let delta = now[[7, axis]] - reference[atom][[7, axis]];
                d2 += delta * delta;
            }
        }
        d2.sqrt()
    };
    assert!(
        (final_disp_check - 1.262941).abs() < 1.0e-2,
        "the low window's final row-7 displacement {final_disp_check:.6e} is \
         the full-dose arm's own final coordinates (1.262941, within 1e-2) — \
         BOTH windows converge to the SAME displaced-basin optimum; the \
         low-dose walk just amplifies its seed to get there"
    );
    assert!(
        final_disp_check > 20.0 * seeded_disp,
        "the low window's amplification factor {:.3}x (measured 22.9x) — the \
         walk COMMITS to and amplifies a seed 1/16 the production dose",
        final_disp_check / seeded_disp
    );

    // ---- NON-PERTURBATION: the unprobed re-run is bit-identical.
    let mut check = base.clone();
    for atom in 0..check.k_atoms() {
        let d = check.atoms[atom].latent_dim();
        if d == 0 {
            continue;
        }
        let mut coords = check.assignment.coords[atom].as_matrix();
        for axis in 0..d {
            let delta = encodes.coords[atom][[7, axis]] - reference[atom][[7, axis]];
            coords[[7, axis]] = reference[atom][[7, axis]] + lambda * delta;
        }
        let flat = Array1::from_iter(coords.iter().copied());
        check.assignment.coords[atom].set_flat(flat.view());
    }
    check.refresh_basis_from_current_coords().expect("refresh");
    let check_outcome = check
        .penalized_quasi_laplace_criterion_with_cache(
            target.view(),
            &rho,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .expect("the unprobed re-run prices the arm");
    assert_eq!(
        check_outcome.0.to_bits(),
        value.to_bits(),
        "the three-stream instrument is observe-only: probed {} vs unprobed {}",
        value,
        check_outcome.0
    );
    // The final coordinate state is the contracted walk's own receipt.
    let final_disp = {
        let mut d2 = 0.0_f64;
        for atom in 0..k_atoms {
            let now = arm.assignment.coords[atom].as_matrix();
            for axis in 0..reference[atom].ncols() {
                let delta = now[[7, axis]] - reference[atom][[7, axis]];
                d2 += delta * delta;
            }
        }
        d2.sqrt()
    };
    println!(
        "[#4611 low-window] final |Δt7| {:.6e} (seeded {:.6e} — the walk's \
         commit/amplification factor {:.3}x); values probed {} == unprobed {} \
         bit-identical",
        final_disp,
        seeded_disp,
        final_disp / seeded_disp,
        value,
        check_outcome.0
    );
}

/// #4611 — the SCREEN-SUPPRESSED ARM (the 12-06 next-step, the last open
/// attribution question): every instrumented walk so far (12-03 → 12-06) ran
/// WITH the screen active, so the rank-2 displaced basin all five contracting
/// doses converge to (final row-7 |Δt| ≈ 1.263 across a 32× range of seed
/// magnitudes) is the PROTOCOL's attractor — damped Newton + Armijo + refine
/// re-entries + the screen's irreversible contraction — not necessarily the
/// penalized objective's own optimum. This test re-runs the two windows'
/// representative arms (λ=1, the production dose; λ=1/16, the low window)
/// with the screen's MUTATION suppressed (`arm_screen_suppression`: the
/// grams are still accumulated, eigendecomposed, and recorded through the
/// observe-only probe — the cutoff crossing is still OBSERVED — but no basis
/// is ever reduced), at the production inner budget 60 AND the 4× budget 240
/// (the 12-02 slow-walk control). MEASURED 12-07 — the 12-06 branch point is
/// DECIDED, in the "descends through" direction, with a companion finding
/// the question did not anticipate:
///
/// - the unscreened walk's atom-B ratio descends through the cutoff and
///   KEEPS DESCENDING (terminal reads 2.4e-13 – 3.1e-12, 2–3 orders below
///   the fired read's ~1e-10; would-fires at nearly every subsequent call,
///   both atoms) — the third direction is data-DEAD at the walk's own
///   destination, NOT a recoverable width the screen destroyed;
/// - the screen is a RESCUER, not merely an accelerator: unscreened, the
///   walk TERMINATES EARLY (16–19 calls, not the 64-call grind — the
///   protocol certifies an exit at the rank-deficient full-width state) at
///   values 70.8–78.0, ~7× the screened arm's 10.53;
/// - the budget effect INVERTS the 12-02 slow-walk pattern: 4× budget makes
///   the unscreened value WORSE (70.8→77.8), fires the would-fire EARLIER
///   (call 4→2), and digs the terminal Gram DEEPER — the deeper round-1
///   descent crosses within round 1 and lands deeper in the rank-deficient
///   attractor; the unscreened outcome is budget-DEPENDENT;
/// - every unscreened arm parks row 7 at |Δt| ≈ 1.0004–1.0009 — a THIRD
///   terminal coordinate (neither the screened displaced basin's 1.262941
///   nor the recovery's ~0), tight across both seed windows and both
///   budgets;
/// - ATOM A dies too: every unscreened arm records an atom-A would-fire
///   (calls 2–6, knife-edge first ratios 4.6e-10–9.9e-10) — the
///   rank-deficiency is not atom-B-specific.
///
/// The control arm (screened, run FIRST, before any suppression exists on
/// this thread) re-pins the 12-05/12-06 receipts and its call-k reads
/// double as the prefix-identity baseline: the suppressed arm's walk is the
/// same deterministic trajectory up to the would-fire call's read (the
/// mutation happens AFTER the read), so the two arms' screen observations
/// must agree bitwise through that call — verified, and they diverge in
/// basis width right after it.
#[test]
fn warm_start_screen_suppressed_1117() {
    use crate::manifold::tests_screen_probe_1117::{
        DisplacementObservation, EXIT_ITERATION, arm_screen_suppression,
        arm_with_displacement_reference, screen_suppression_armed, take, take_displacements,
        take_iterates,
    };

    let (base, target, rho) = converged_two_atom_rank_deficient_state();
    let k_atoms = base.k_atoms();
    let term_sizes = |term: &SaeManifoldTerm| -> Vec<usize> {
        term.atoms.iter().map(|atom| atom.basis_size()).collect()
    };
    let reference: Vec<Array2<f64>> = base
        .assignment
        .coords
        .iter()
        .map(|coords| coords.as_matrix())
        .collect();
    // The encoder direction, exactly as the basin ladder computes it.
    let encoder_state = base.clone();
    let amplitudes = encoder_state
        .fitted_assignment_amplitudes()
        .expect("the fitted assignment amplitudes resolve");
    let encodes = encoder_state
        .amortized_encode_target(target.view(), amplitudes.view())
        .expect("the amortized encoder prices the fixture target");
    assert!(encodes.converged[7]);
    let row7_total_now = |term: &SaeManifoldTerm| -> f64 {
        let mut d2 = 0.0_f64;
        for atom in 0..k_atoms {
            let now = term.assignment.coords[atom].as_matrix();
            for axis in 0..reference[atom].ncols() {
                let delta = now[[7, axis]] - reference[atom][[7, axis]];
                d2 += delta * delta;
            }
        }
        d2.sqrt()
    };
    let seed_row7_scaled = |term: &mut SaeManifoldTerm, lambda: f64| {
        for atom in 0..term.k_atoms() {
            let d = term.atoms[atom].latent_dim();
            if d == 0 {
                continue;
            }
            let mut coords = term.assignment.coords[atom].as_matrix();
            for axis in 0..d {
                let delta = encodes.coords[atom][[7, axis]] - reference[atom][[7, axis]];
                coords[[7, axis]] = reference[atom][[7, axis]] + lambda * delta;
            }
            let flat = Array1::from_iter(coords.iter().copied());
            term.assignment.coords[atom].set_flat(flat.view());
        }
        term.refresh_basis_from_current_coords()
            .expect("the basis caches refresh at the scaled coords");
    };

    // ---- (0) the SCREENED CONTROL: the λ=1/16 arm with NO suppression
    // armed, run FIRST so no suppression has ever existed on this thread.
    // It re-pins the ladder/mechanism receipts (the baseline the suppressed
    // arms are read against) and proves that arming the recorder alone does
    // not suppress anything.
    let mut control = base.clone();
    seed_row7_scaled(&mut control, 1.0 / 16.0);
    crate::manifold::tests_screen_probe_1117::arm();
    let control_value = control
        .penalized_quasi_laplace_criterion_with_cache(
            target.view(),
            &rho,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .expect("the screened control prices (the ladder receipt)")
        .0;
    let control_screen = take();
    assert!(
        !screen_suppression_armed(),
        "arming the recorder must NOT suppress the screen — the switch is a \
         separate cell"
    );
    assert_eq!(
        term_sizes(&control),
        vec![3, 2],
        "the screened control contracts atom B (the ladder receipt)"
    );
    assert!(
        (control_value - 10.529880715873).abs() < 1.0e-9,
        "the screened control's value must match the ladder receipt (got \
         {control_value:.12})"
    );
    let control_firing = control_screen
        .iter()
        .find(|o| o.fired)
        .expect("the screened control fires (the ladder receipt)");
    assert_eq!(control_firing.atom_idx, 1);
    assert!(control_firing.call_index <= 4);
    let control_calls = control_screen
        .iter()
        .map(|o| o.call_index)
        .max()
        .unwrap_or(0);
    assert_eq!(
        control_calls, 64,
        "the screened control grinds the full protocol (the ladder receipt)"
    );
    println!(
        "[#4611 screen-suppressed] control (λ=1/16, screened): value {:.12}, \
         fired at call {} (ratio {:.3e}), sizes {:?}, {} calls",
        control_value,
        control_firing.call_index,
        control_firing.ratio(),
        term_sizes(&control),
        control_calls
    );

    // ---- (1) the SUPPRESSED ARMS: λ ∈ {1/16, 1} × inner budget {60, 240}.
    // Each arm: seed → arm the three-stream recorder → arm the suppression
    // guard → fit → drain the streams → drop the guard (cleared here, and on
    // unwind). The structural pins hold by construction of the switch; the
    // values are the measurement.
    let mut suppressed_report: Vec<String> = Vec::new();
    let mut summary: Vec<(
        f64,
        usize,
        f64,
        f64,
        usize,
        usize,
        f64,
        Option<usize>,
        usize,
    )> = Vec::new();
    let mut screens_by_arm: Vec<Vec<crate::manifold::tests_screen_probe_1117::ScreenObservation>> =
        Vec::new();
    for &(lambda, budget) in &[
        (1.0_f64 / 16.0, 60_usize),
        (1.0_f64, 60_usize),
        (1.0_f64 / 16.0, 240_usize),
        (1.0_f64, 240_usize),
    ] {
        let mut arm = base.clone();
        seed_row7_scaled(&mut arm, lambda);
        let seeded = row7_total_now(&arm);
        arm_with_displacement_reference(reference.clone());
        let _suppression = arm_screen_suppression();
        assert!(
            screen_suppression_armed(),
            "the guard arms the switch before the fit runs"
        );
        let outcome = arm.penalized_quasi_laplace_criterion_with_cache(
            target.view(),
            &rho,
            None,
            budget,
            0.4,
            1.0e-8,
            1.0e-8,
        );
        drop(_suppression);
        assert!(
            !screen_suppression_armed(),
            "dropping the guard clears the switch (also by unwind — a \
             panicking arm cannot leak suppression to a later test)"
        );
        let value = outcome
            .expect("the suppressed arm prices (no refusal on the full-width basis)")
            .0;
        let screen = take();
        let iterates = take_iterates();
        let displacements: Vec<DisplacementObservation> = take_displacements();
        let sizes = term_sizes(&arm);
        let final_disp = row7_total_now(&arm);
        let calls = screen.iter().map(|o| o.call_index).max().unwrap_or(0);
        // The would-fire receipt is ATOM B's (the ladder receipts' atom). The
        // FIRST fired observation in raw order can be ATOM A's (atom order
        // within a call) — on the deeper budget-240 walk atom A's Gram
        // crosses too (measured 12-07: it is part of the finding, not an
        // anomaly), so filter for atom B explicitly and record atom A's own
        // would-fire separately.
        let would_fire = screen
            .iter()
            .find(|o| o.fired && o.atom_idx == 1)
            .map(|o| (o.call_index, o.atom_idx, o.ratio()));
        let atom_a_would_fire = screen
            .iter()
            .find(|o| o.fired && o.atom_idx == 0)
            .map(|o| (o.call_index, o.ratio()));
        let would_fire_count = screen.iter().filter(|o| o.fired).count();
        let last_ratio = screen
            .iter()
            .filter(|o| o.atom_idx == 1)
            .map(|o| o.ratio())
            .last()
            .unwrap_or(f64::NAN);
        // The per-arm summary the section-(4) pins read: (λ, budget, value,
        // final |Δt7|, calls, atom-B would-fire call, last atom-B ratio,
        // atom-A would-fire call, would-fire reads total).
        summary.push((
            lambda,
            budget,
            value,
            final_disp,
            calls,
            would_fire
                .expect("atom B would-fires on every arm (the receipts)")
                .0,
            last_ratio,
            atom_a_would_fire.map(|(call, _ratio)| call),
            would_fire_count,
        ));

        // THE structural pin: the suppressed walk never narrows a basis.
        assert_eq!(
            sizes,
            vec![3, 3],
            "λ={lambda}, budget {budget}: the suppression held — every atom \
             keeps its full-width basis through the whole protocol"
        );
        // The crossing is still OBSERVED (only the mutation is suppressed).
        let (fire_call, _fire_atom, fire_ratio) = would_fire
            .expect("λ={lambda}: the screen still reads and atom B would fire (the reads are not suppressed)");

        // The exit-ratio trajectory of the unscreened walk: atom B's Gram
        // ratio at each round's ENTRY read (call k's read happens at round
        // k's prepare — the state round k−1 exited into — so call k's ratio
        // IS round k−1's exit conditioning; the 12-04 alignment receipt),
        // paired with round k's own EXIT row-7 displacement from the
        // displacement stream. The first eight rounds and the last three
        // calls.
        let exit_ratios: Vec<(usize, f64)> = screen
            .iter()
            .filter(|o| o.atom_idx == 1)
            .map(|o| (o.call_index, o.ratio()))
            .collect();
        let mut trajectory = String::new();
        let show = |idx: usize, trajectory: &mut String| {
            let (call, ratio) = exit_ratios[idx];
            let row7: f64 = (0..k_atoms)
                .filter_map(|atom| {
                    displacements.iter().find(|o| {
                        o.round == call
                            && o.iteration == EXIT_ITERATION
                            && o.atom_idx == atom
                            && o.row == 7
                    })
                })
                .map(|o| o.distance * o.distance)
                .sum::<f64>()
                .sqrt();
            trajectory.push_str(&format!(
                "  round {call:2}: entry ratio {ratio:.3e}, exit |Δt7| {row7:.4e}\n"
            ));
        };
        for idx in 0..exit_ratios.len().min(8) {
            show(idx, &mut trajectory);
        }
        if exit_ratios.len() > 14 {
            trajectory.push_str("  ...\n");
            for idx in (exit_ratios.len() - 3)..exit_ratios.len() {
                show(idx, &mut trajectory);
            }
        }
        println!(
            "[#4611 screen-suppressed] λ={lambda} budget {budget}: seeded \
             |Δt7| {seeded:.6e}, value {value:.12}, sizes {sizes:?}, final \
             |Δt7| {final_disp:.6e}, {calls} calls, atom-B would-fire at \
             call {fire_call} (ratio {fire_ratio:.3e}), atom-A would-fire \
             {atom_a_would_fire:?}, {would_fire_count} would-fire reads \
             total, last atom-B ratio {last_ratio:.3e}\n\
             {trajectory} rounds: {} (iterate stream)",
            iterates.iter().map(|o| o.round).max().unwrap_or(0)
        );
        suppressed_report.push(format!(
            "λ={lambda:.4} budget {budget}: value={value:.12} \
             final|Δt7|={final_disp:.6e} calls={calls} atom-B-would-fire=call \
             {fire_call}@{fire_ratio:.3e} atom-A-would-fire={atom_a_would_fire:?} \
             (x{would_fire_count}) last-ratio={last_ratio:.3e}"
        ));
        screens_by_arm.push(screen);
    }
    println!(
        "[#4611 screen-suppressed] ladder:\n  {}",
        suppressed_report.join("\n  ")
    );

    // ---- (2) the PREFIX-IDENTITY receipt: the suppressed λ=1/16 budget-60
    // arm's walk is the control's own deterministic trajectory up to the
    // would-fire call's read (the mutation happens AFTER the read), so the
    // two arms' screen observations must agree bitwise through that call —
    // and diverge in basis width right after it.
    let suppressed_low = screens_by_arm[0]
        .iter()
        .filter(|o| o.atom_idx == 1)
        .cloned()
        .collect::<Vec<_>>();
    let control_atom_b: Vec<_> = control_screen
        .iter()
        .filter(|o| o.atom_idx == 1)
        .cloned()
        .collect();
    let fire_low = suppressed_low
        .iter()
        .find(|o| o.fired)
        .expect("the suppressed λ=1/16 arm would-fires");
    let fire_call_low = fire_low.call_index;
    let fire_ratio_low = fire_low.ratio();
    for (suppressed, screened) in suppressed_low.iter().zip(control_atom_b.iter()) {
        if suppressed.call_index <= fire_call_low {
            assert_eq!(
                suppressed.call_index, screened.call_index,
                "the prefix calls align"
            );
            assert_eq!(
                suppressed.evals, screened.evals,
                "call {}: the prefix reads are BITWISE identical (the \
                 suppressed walk is the same trajectory through the \
                 would-fire read)",
                suppressed.call_index
            );
            assert_eq!(suppressed.basis_size, screened.basis_size);
            assert_eq!(suppressed.retained, screened.retained);
            assert_eq!(suppressed.fired, screened.fired);
        } else {
            // The control reduced at the would-fire call; the suppressed arm
            // did not — the divergence point itself.
            assert_eq!(
                screened.basis_size, 2,
                "call {}: the control runs the reduced basis",
                screened.call_index
            );
            assert_eq!(
                suppressed.basis_size, 3,
                "call {}: the suppressed arm keeps the full width",
                suppressed.call_index
            );
        }
    }
    println!(
        "[#4611 screen-suppressed] prefix identity: calls 1..={fire_call_low} \
         bitwise-identical to the screened control (the would-fire read \
         {:.3e} is the same state); the arms diverge in width at call {} — \
         the control at 2, the suppressed arm at 3",
        fire_ratio_low,
        fire_call_low + 1
    );

    // ---- (3) no suppression survived the test: the switch is off after the
    // last guard dropped.
    assert!(
        !screen_suppression_armed(),
        "the switch is off after every guard dropped — no leak to later tests"
    );

    // ---- (4) the measured attribution, pinned (12-07). The 12-06 artifact's
    // branch point is DECIDED — the "descends through the cutoff and stays
    // there" reading, in the strongest form the instrument can state it,
    // with a companion finding the 12-06 question did not anticipate.
    // ----
    let arm_at =
        |lambda: f64, budget: usize| -> (f64, f64, usize, usize, f64, Option<usize>, usize) {
            summary
                .iter()
                .find(|(l, b, ..)| (*l - lambda).abs() < 1.0e-12 && *b == budget)
                .map(
                    |(_, _, value, final_disp, calls, fire_call, last_ratio, atom_a, count)| {
                        (
                            *value,
                            *final_disp,
                            *calls,
                            *fire_call,
                            *last_ratio,
                            *atom_a,
                            *count,
                        )
                    },
                )
                .expect("the arm ran")
        };
    // (i) THE per-arm receipts (measured 12-07, deterministic — values pin
    // at the ladder test's 1e-9 discipline, coordinates at 1e-3):
    // (λ, budget) → (value, final |Δt7|, calls, atom-B would-fire call).
    let receipts: [((f64, usize), f64, f64, usize, usize); 4] = [
        ((1.0 / 16.0, 60), 70.844728538905, 1.000367, 17, 4),
        ((1.0, 60), 71.043883659086, 1.000913, 16, 3),
        ((1.0 / 16.0, 240), 77.757857294965, 1.000446, 19, 2),
        ((1.0, 240), 77.967810758085, 1.000809, 18, 2),
    ];
    for ((r_lambda, r_budget), r_value, r_final, r_calls, r_fire) in receipts {
        let (value, final_disp, calls, fire_call, last_ratio, atom_a_call, _) =
            arm_at(r_lambda, r_budget);
        assert!(
            (value - r_value).abs() < 1.0e-9,
            "λ={r_lambda} budget {r_budget}: the unscreened value {value:.12} vs \
             the receipt {r_value:.12}"
        );
        assert!(
            (final_disp - r_final).abs() < 1.0e-3,
            "λ={r_lambda} budget {r_budget}: the unscreened final row-7 \
             displacement {final_disp:.6e} vs the receipt {r_final:.6e}"
        );
        assert_eq!(
            calls, r_calls,
            "λ={r_lambda} budget {r_budget}: the unscreened walk TERMINATES \
             EARLY ({calls} calls, not the 64-call grind) — the protocol \
             certifies an exit at the rank-deficient full-width state"
        );
        assert_eq!(
            fire_call, r_fire,
            "λ={r_lambda} budget {r_budget}: atom B's would-fire call"
        );
        assert!(
            last_ratio < 1.0e-11,
            "λ={r_lambda} budget {r_budget}: the last atom-B ratio \
             {last_ratio:.3e} is 2-3 orders BELOW the fired read's ~1e-10 — \
             the direction is DEAD at the terminal state, not recovering"
        );
        assert!(
            last_ratio > 1.0e-14,
            "λ={r_lambda} budget {r_budget}: the last ratio is a real read"
        );
        assert!(
            value > control_value + 60.0,
            "λ={r_lambda} budget {r_budget}: THE screen is a RESCUER, not just \
             an accelerator — the unscreened value {value:.6} vs the screened \
             control's {control_value:.6} (~7x): without the reduction the \
             protocol terminates at a catastrophically worse attractor"
        );
        assert!(
            atom_a_call.is_some(),
            "λ={r_lambda} budget {r_budget}: ATOM A dies too — the unscreened \
             walk's rank-deficiency is not atom-B-specific"
        );
    }
    // (ii) THE budget inversion — the anti-12-02: the single-seed budget-60
    // damage in the 12-02 dose-response was a SLOW WALK (it recovered at 4x
    // budget); the unscreened walk's damage is the OPPOSITE — 4x budget
    // makes it WORSE, fires the would-fire EARLIER, and digs the terminal
    // Gram DEEPER (77.76/77.97 vs 70.84/71.04; would-fire call 4→2 and
    // 3→2; last ratio 3.1e-12→2.6e-13 and 3.0e-12→2.4e-13). The deeper
    // round-1 descent (240 Newton iterations) crosses the cutoff WITHIN
    // round 1 and lands the walk deeper in the rank-deficient attractor:
    // the unscreened outcome is budget-DEPENDENT, i.e. not a single clean
    // basin but a descent the budget steers.
    for lambda in [1.0_f64 / 16.0, 1.0_f64] {
        let (v60, _, calls60, fire60, last60, _, _) = arm_at(lambda, 60);
        let (v240, _, calls240, fire240, last240, _, _) = arm_at(lambda, 240);
        assert!(
            v240 > v60 + 5.0,
            "λ={lambda}: 4x budget WORSENS the unscreened value ({v240:.6} vs \
             {v60:.6}) — the 12-02 slow-walk recovery pattern is INVERTED"
        );
        assert!(
            fire240 < fire60,
            "λ={lambda}: 4x budget fires the would-fire EARLIER (call \
             {fire240} vs {fire60})"
        );
        assert!(
            last240 < last60,
            "λ={lambda}: 4x budget digs the terminal Gram DEEPER \
             ({last240:.3e} vs {last60:.3e})"
        );
        assert!(
            calls240 >= calls60,
            "λ={lambda}: the deeper walk runs at least as many rounds"
        );
    }
    // (iii) THE third terminal coordinate: every unscreened arm parks row 7
    // at |Δt| ∈ (0.99, 1.01) — within 1e-3 of each other across BOTH seed
    // windows (0.055 and 0.882), BOTH budgets — a terminal coordinate that
    // is NEITHER the screened displaced basin's 1.262941 NOR the recovery's
    // ~0. A THIRD outcome of the same seed slice.
    for (lambda, budget, _, final_disp, ..) in &summary {
        assert!(
            *final_disp > 0.99 && *final_disp < 1.01,
            "λ={lambda} budget {budget}: the unscreened terminal row-7 \
             coordinate {final_disp:.6e} — the third outcome (not the \
             displaced basin's 1.262941, not the recovery's ~0)"
        );
    }
    // (iv) the would-firing PERSISTS: from atom B's first would-fire to the
    // end, the screen stream records would-fires at (nearly) every call
    // (26/26, 35/36, 34/36 atom-reads — both atoms). The crossing is not a
    // one-call transient.
    for lambda in [1.0_f64 / 16.0, 1.0_f64] {
        for budget in [60_usize, 240_usize] {
            let (_, _, calls, fire_call, .., count) = arm_at(lambda, budget);
            assert!(
                count >= calls - fire_call,
                "λ={lambda} budget {budget}: {count} would-fire reads over \
                 {calls} calls (atom B's would-fire at call {fire_call}) — the \
                 would-firing persists to the end, not a transient"
            );
        }
    }
}

/// #4611 — the ONE-ROUND SEED PROBE (the remedy lane's remaining question,
/// the 12-06 (a) hard core): every scalar guard tried so far dies on the
/// non-monotone outcome map — a displacement CAP either misses the low
/// window or blocks the recovery zone (12-05), a DEFERRED screen loses both
/// windows (12-06: the low window's pre-fire walk never returns row 7 below
/// 2x its seed). The untried guard shape prices the BASIN a seed would
/// enter, and the 12-06/12-07 receipts nominate its observables: the
/// contracting walks' first Newton iterate AMPLIFIES the seed (8.5x at
/// λ=1/16) and their first refine round CRASHES the data-Gram conditioning
/// (round-1 exit 2.161e-8 at λ=1/16) — orders below the recovery zone's
/// settled ~1.2e-2 (the 12-03 in-vivo receipt). This test measures both
/// observables on a FRESH seeded state for ALL ELEVEN ladder arms by
/// running EXACTLY ONE round of the protocol — a direct
/// `run_joint_fit_arrow_schur_for_quasi_laplace` call, the criterion's own
/// initial-fit entry (same function, same budget 60, same fresh seeded
/// state, and the same pre-entry `collapse_events` clear the criterion
/// performs), so the probe's round 1 IS the full walk's round 1: pinned
/// against the 12-06 mechanism test's own receipts (handed 2.528e-4, it-1
/// |Δt7| 4.673e-1, round-1 exit 2.161e-8 at λ=1/16). MEASURED 12-08 — the
/// round-1 EXIT CONDITIONING classifies the eleven arms EXACTLY as the
/// full 64-call walks did, with ZERO misclassifications and a 12,500x gap:
/// every CONTRACTING arm's round-1 exit sits in the cutoff-adjacent band
/// (1.050e-9–2.161e-8 — at or just above the screen's own 1e-9 cutoff),
/// every non-contracting arm's stays in the healthy band (2.711e-4–1.436e-3,
/// ≥4 orders above). The row-7 coordinate corroborates (contracting arms
/// are already at their ≈1.0 frozen coordinate within one round, 0.954–
/// 1.002; non-contracting ≤0.079). And the first-iterate AMPLIFICATION is
/// measured to be USELESS as the guard's scalar: the slow-recover arm
/// amplifies 38.9x — MORE than every contracting arm — and the full dose's
/// 1.10x is LESS than every recovery-zone arm's 1.72–4.98x, exactly the
/// 12-06 (a) prediction that fate is not in the displacement magnitude.
/// The probe costs ~0.2s per arm (2.1s for the ladder) vs ~7.6s per full
/// walk, never fires the screen, and contracts nothing (sizes stay [3,3]):
/// an acceptance guard can price the basin a seed would enter for the cost
/// of ONE round — read the round's exit conditioning, reject at the healthy
/// band's floor (a threshold anywhere in the measured 4-order gap, e.g.
/// 1e-6), and the 64-call grind never starts. Scope: one fixture, one seed
/// direction, eleven magnitudes; the threshold's transfer beyond the
/// rank-deficient interval fixture class is untested.
#[test]
fn warm_start_one_round_seed_probe_1117() {
    use crate::manifold::tests_screen_probe_1117::{
        DisplacementObservation, EXIT_ITERATION, arm_with_displacement_reference, take,
        take_displacements, take_iterates,
    };
    use std::time::Instant;

    let (base, target, rho) = converged_two_atom_rank_deficient_state();
    let k_atoms = base.k_atoms();
    let term_sizes = |term: &SaeManifoldTerm| -> Vec<usize> {
        term.atoms.iter().map(|atom| atom.basis_size()).collect()
    };
    let reference: Vec<Array2<f64>> = base
        .assignment
        .coords
        .iter()
        .map(|coords| coords.as_matrix())
        .collect();
    let row7_displacement = |term: &SaeManifoldTerm| -> f64 {
        let mut d2 = 0.0_f64;
        for atom in 0..k_atoms {
            let now = term.assignment.coords[atom].as_matrix();
            for axis in 0..reference[atom].ncols() {
                let delta = now[[7, axis]] - reference[atom][[7, axis]];
                d2 += delta * delta;
            }
        }
        d2.sqrt()
    };
    // The encoder, computed once on the converged state exactly as the
    // ladder computes it — the seed DIRECTION.
    let encoder_state = base.clone();
    let amplitudes = encoder_state
        .fitted_assignment_amplitudes()
        .expect("the fitted assignment amplitudes resolve");
    let encodes = encoder_state
        .amortized_encode_target(target.view(), amplitudes.view())
        .expect("the amortized encoder prices the fixture target");
    assert!(
        encodes.converged[7],
        "row 7's encoder seed converged (the ladder's own receipt)"
    );
    let seed_row7_scaled = |term: &mut SaeManifoldTerm, lambda: f64| {
        for atom in 0..term.k_atoms() {
            let d = term.atoms[atom].latent_dim();
            if d == 0 {
                continue;
            }
            let mut coords = term.assignment.coords[atom].as_matrix();
            for axis in 0..d {
                let delta = encodes.coords[atom][[7, axis]] - reference[atom][[7, axis]];
                coords[[7, axis]] = reference[atom][[7, axis]] + lambda * delta;
            }
            let flat = Array1::from_iter(coords.iter().copied());
            term.assignment.coords[atom].set_flat(flat.view());
        }
        term.refresh_basis_from_current_coords()
            .expect("the basis caches refresh at the scaled coords");
    };

    // One PROBE round per ladder arm: the direct initial-fit entry on the
    // fresh seeded term, all three streams armed. The pre-entry state is
    // made the criterion's own (collapse_events cleared — see
    // construction_quasi_laplace.rs, the criterion clears them before its
    // initial fit) so the probe's round 1 is the walk's round 1 exactly.
    let lambdas = [
        0.0_f64,
        1.0 / 64.0,
        1.0 / 32.0,
        1.0 / 16.0,
        1.0 / 8.0,
        1.0 / 4.0,
        3.0 / 8.0,
        1.0 / 2.0,
        5.0 / 8.0,
        3.0 / 4.0,
        1.0,
    ];
    struct ProbeArm {
        lambda: f64,
        seeded: f64,
        priced: bool,
        handed: f64,
        peak: f64,
        exit_ratio: f64,
        exit_disp: f64,
        it1_disp: Option<f64>,
        iters: usize,
        fired_round1: bool,
        seconds: f64,
    }
    let mut arms: Vec<ProbeArm> = Vec::new();
    let mut report: Vec<String> = Vec::new();
    for &lambda in &lambdas {
        let mut probe = base.clone();
        seed_row7_scaled(&mut probe, lambda);
        let seeded = row7_displacement(&probe);
        probe.collapse_events.clear();
        let mut rho_probe = rho.clone();
        arm_with_displacement_reference(reference.clone());
        let start = Instant::now();
        let fit = probe.run_joint_fit_arrow_schur_for_quasi_laplace(
            target.view(),
            &mut rho_probe,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        );
        let seconds = start.elapsed().as_secs_f64();
        let priced = fit.is_ok();
        let screen = take();
        let iterates = take_iterates();
        let displacements: Vec<DisplacementObservation> = take_displacements();

        // Structural self-checks of the probe window: ONE round, ONE screen
        // call, and the streams' round-1 alignment (call 1's handed read ==
        // iteration 0's read — the 12-04 bitwise receipt).
        let rounds = iterates.iter().map(|o| o.round).max().unwrap_or(0);
        let calls = screen.iter().map(|o| o.call_index).max().unwrap_or(0);
        assert_eq!(rounds, 1, "the probe runs exactly one joint-fit round");
        assert_eq!(calls, 1, "the probe's screen reads exactly one call");
        let fired_round1 = screen.iter().any(|o| o.fired);
        let gram_at = |iteration: usize| -> Option<f64> {
            iterates
                .iter()
                .find(|o| o.round == 1 && o.iteration == iteration && o.atom_idx == 1)
                .map(|o| o.ratio())
        };
        let row7_total = |iteration: usize| -> Option<f64> {
            let mut d2 = 0.0_f64;
            for atom in 0..k_atoms {
                let hit = displacements.iter().find(|o| {
                    o.round == 1 && o.iteration == iteration && o.atom_idx == atom && o.row == 7
                });
                match hit {
                    Some(o) => d2 += o.distance * o.distance,
                    None => return None,
                }
            }
            Some(d2.sqrt())
        };
        let handed = gram_at(0).expect("round 1 records an it-0 gram read");
        let screen_handed = screen
            .iter()
            .find(|o| o.atom_idx == 1)
            .expect("the probe's screen call reads atom B")
            .ratio();
        assert!(
            (handed - screen_handed).abs() <= 1.0e-9 * handed.abs().max(screen_handed.abs()),
            "λ={lambda}: round/screen alignment — it-0 ratio {handed:.6e} vs call-1 \
             handed {screen_handed:.6e} (the 12-04 bitwise receipt)"
        );
        let iters = iterates
            .iter()
            .filter(|o| o.round == 1 && o.iteration != EXIT_ITERATION && o.atom_idx == 1)
            .count();
        let peak = (0..iters)
            .filter_map(|it| gram_at(it))
            .fold(f64::NEG_INFINITY, f64::max);
        let exit_ratio = gram_at(EXIT_ITERATION).expect("round 1 records an exit read");
        let exit_disp = row7_total(EXIT_ITERATION).expect("round 1 records exit displacements");
        let it1_disp = row7_total(1);
        // The entry stages are coordinate-neutral on this fixture (the
        // 12-05 receipt): it-0 IS the seeded displacement.
        let it0_disp = row7_total(0).expect("round 1 records it-0 displacements");
        assert!(
            (it0_disp - seeded).abs() <= 1.0e-9,
            "λ={lambda}: the it-0 displacement {it0_disp:.6e} is the seeded \
             {seeded:.6e} (the entry stages are t-neutral — 12-05)"
        );

        report.push(format!(
            "λ={lambda:.4} seeded={seeded:.6e} priced={priced} handed={handed:.3e} \
             peak={peak:.3e} exit={exit_ratio:.3e} it1={} exit|Δt7|={exit_disp:.4e} \
             iters={iters} fired={fired_round1} sizes={:?} {seconds:.2}s",
            it1_disp
                .map(|d| format!("{d:.4e}"))
                .unwrap_or_else(|| "n/a".into()),
            term_sizes(&probe),
        ));
        // The probe round is NON-DESTRUCTIVE: the screen's call-1 read is the
        // HANDED state (above the cutoff for every arm — the firing in the
        // full walks is at call 3–4), so nothing contracts in round 1. The
        // guard READS the conditioning trajectory; it does not act on it.
        assert_eq!(
            term_sizes(&probe),
            vec![3, 3],
            "λ={lambda}: the probe round contracts NOTHING — the guard reads, \
             it does not act"
        );
        arms.push(ProbeArm {
            lambda,
            seeded,
            priced,
            handed,
            peak,
            exit_ratio,
            exit_disp,
            it1_disp,
            iters,
            fired_round1,
            seconds,
        });
    }
    println!(
        "[#4611 seed-probe] one-round probe on the row-7 ladder:\n  {}",
        report.join("\n  ")
    );

    // ---- the separation readout, grouped by the 12-05 ladder's measured
    // outcome classes (control / slow-recover / recovery zone / the two
    // contraction windows): does EITHER one-round observable — the first
    // iterate's amplification (it-1 displacement vs the seed) or the round-1
    // exit conditioning — separate the contracting set from the recovering
    // set the way the full walks did?
    let class_of = |lambda: f64| -> &'static str {
        if lambda == 0.0 {
            "control"
        } else if lambda == 1.0 / 64.0 {
            "slow-recover"
        } else if lambda >= 1.0 / 8.0 && lambda <= 1.0 / 2.0 {
            "recovery-zone"
        } else {
            "contract"
        }
    };
    let mut by_class: std::collections::BTreeMap<&'static str, Vec<&ProbeArm>> =
        std::collections::BTreeMap::new();
    for arm in &arms {
        by_class.entry(class_of(arm.lambda)).or_default().push(arm);
    }
    let mut separation = String::new();
    for (class, group) in &by_class {
        let lines: Vec<String> = group
            .iter()
            .map(|a| {
                format!(
                    "λ={:.4} seeded={:.3e} it1={:.4e} (amp {:.2}x) peak={:.3e} \
                     exit={:.3e} exit|Δt7|={:.4e} iters={} fired={} {:.2}s",
                    a.lambda,
                    a.seeded,
                    a.it1_disp.unwrap_or(f64::NAN),
                    a.it1_disp.unwrap_or(f64::NAN) / a.seeded.max(f64::MIN_POSITIVE),
                    a.peak,
                    a.exit_ratio,
                    a.exit_disp,
                    a.iters,
                    a.fired_round1,
                    a.seconds,
                )
            })
            .collect();
        separation.push_str(&format!("  {class}:\n    {}\n", lines.join("\n    ")));
    }
    println!("[#4611 seed-probe] separation readout by outcome class:\n{separation}");
    let total_seconds: f64 = arms.iter().map(|a| a.seconds).sum();
    println!(
        "[#4611 seed-probe] 11 one-round probes cost {total_seconds:.2}s total \
         (the full-walk ladder costs ~84s; the mechanism test's single full \
         walk ~21s)"
    );

    // ---- THE CLASSIFIER, pinned. The 12-05 ladder measured each arm's
    // outcome over a FULL criterion walk (sizes, firings, final
    // coordinates); the probe reads ONE round. The pins below assert the
    // one-round readout separates the classes exactly as the walks did.
    let contracting: Vec<&ProbeArm> = arms
        .iter()
        .filter(|a| class_of(a.lambda) == "contract")
        .collect();
    let non_contracting: Vec<&ProbeArm> = arms
        .iter()
        .filter(|a| class_of(a.lambda) != "contract")
        .collect();
    assert_eq!(contracting.len(), 5, "the ladder's contraction set");
    assert_eq!(
        non_contracting.len(),
        6,
        "control + slow-recover + 4 recovery arms"
    );
    // (1) every CONTRACTING arm's round-1 exit is in the cutoff-adjacent
    //     band — at or just above the screen's own 1e-9 cutoff (measured
    //     1.050e-9, 1.633e-9, 1.907e-9, 4.017e-9, 2.161e-8).
    for a in &contracting {
        assert!(
            a.exit_ratio < 1.0e-7,
            "λ={:.4}: the contracting arm's round-1 exit {:.3e} is in the \
             cutoff-adjacent band (< 1e-7; the full walk fires at call 3–4)",
            a.lambda,
            a.exit_ratio
        );
    }
    // (2) every NON-contracting arm's round-1 exit stays in the healthy
    //     band (measured 2.711e-4 — the control, the fixture's natural
    //     conditioning — through 1.436e-3).
    for a in &non_contracting {
        assert!(
            a.exit_ratio > 1.0e-5,
            "λ={:.4}: the non-contracting arm's round-1 exit {:.3e} stays in \
             the healthy band (> 1e-5)",
            a.lambda,
            a.exit_ratio
        );
    }
    // (3) the GAP: the worst contracting exit is at least 1000x below the
    //     best non-contracting exit (measured 2.161e-8 / 2.711e-4 = 8.0e-5
    //     — a 12,500x separation; a guard threshold anywhere in the gap,
    //     e.g. 1e-6, has ~2 orders of margin on BOTH sides).
    let worst_contract_exit = contracting
        .iter()
        .map(|a| a.exit_ratio)
        .fold(f64::NEG_INFINITY, f64::max);
    let best_noncontract_exit = non_contracting
        .iter()
        .map(|a| a.exit_ratio)
        .fold(f64::INFINITY, f64::min);
    assert!(
        worst_contract_exit / best_noncontract_exit < 1.0e-3,
        "the separation gap: worst contracting exit {:.3e} vs best \
         non-contracting exit {:.3e} — ratio {:.3e} (measured 8.0e-5)",
        worst_contract_exit,
        best_noncontract_exit,
        worst_contract_exit / best_noncontract_exit
    );
    // (4) the COORDINATE counterpart: the contracting arms are already AT
    //     their ≈1.0 frozen coordinate within one round (measured
    //     0.954–1.002 — the 12-06 frozen-coordinate regime, reached by
    //     round-1's exit), while every non-contracting arm's row 7 is well
    //     on its way back (measured ≤ 0.079).
    for a in &contracting {
        assert!(
            a.exit_disp > 0.9,
            "λ={:.4}: the contracting arm's round-1 exit coordinate {:.4} is \
             already at the ≈1.0 frozen regime",
            a.lambda,
            a.exit_disp
        );
    }
    for a in &non_contracting {
        assert!(
            a.exit_disp < 0.09,
            "λ={:.4}: the non-contracting arm's round-1 exit coordinate {:.4} \
             is on the recovery path (≤ 0.079 measured)",
            a.lambda,
            a.exit_disp
        );
    }
    // (5) AMPLIFICATION is NOT a separator — the 12-06 (a) prediction,
    //     measured both ways: the slow-recover arm amplifies MORE than
    //     every contracting arm (38.9x vs ≤ 19.4x), and the full dose
    //     amplifies LESS than every recovery-zone arm (1.10x vs ≥ 1.72x).
    //     A displacement-magnitude guard, even one reading the POST-step
    //     iterate, cannot separate these classes.
    let amp_of = |a: &ProbeArm| -> f64 {
        a.it1_disp
            .map(|d| d / a.seeded.max(f64::MIN_POSITIVE))
            .unwrap_or(f64::NAN)
    };
    let slow = arms
        .iter()
        .find(|a| a.lambda == 1.0 / 64.0)
        .expect("the λ=1/64 probe arm");
    let slow_amp = amp_of(slow);
    let max_contract_amp = contracting
        .iter()
        .map(|a| amp_of(a))
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        slow_amp > max_contract_amp,
        "the slow-recover arm's first-iterate amplification {slow_amp:.2}x \
         EXCEEDS every contracting arm's (max {max_contract_amp:.2}x) — \
         amplification cannot be the guard's scalar"
    );
    let full_dose = arms
        .iter()
        .find(|a| a.lambda == 1.0)
        .expect("the λ=1 probe arm");
    let full_amp = amp_of(full_dose);
    let min_recovery_amp = arms
        .iter()
        .filter(|a| class_of(a.lambda) == "recovery-zone")
        .map(|a| amp_of(a))
        .fold(f64::INFINITY, f64::min);
    assert!(
        full_amp < min_recovery_amp,
        "the full dose's first-iterate amplification {full_amp:.2}x is BELOW \
         every recovery-zone arm's (min {min_recovery_amp:.2}x) — the scalar \
         inverts across the classes"
    );
    // (6) every seeded arm's round 1 runs the FULL inner budget (60
    //     iterates; the control's round is the fixed point, 1 iterate) —
    //     the guard's cost is exactly one budgeted round.
    for a in &arms {
        if a.lambda > 0.0 {
            assert_eq!(
                a.iters, 60,
                "λ={:.4}: the seeded arm's round 1 runs the full inner budget",
                a.lambda
            );
        } else {
            assert_eq!(
                a.iters, 1,
                "the control's round is the fixed point (1 iterate)"
            );
        }
    }

    // ---- PREFIX IDENTITY: the probe's round 1 IS the full walk's round 1.
    // The 12-06 mechanism test pinned the λ=1/16 walk's round-1 trajectory
    // (handed 2.528e-4, it-1 |Δt7| 4.673e-1 — 8.5x the seed, round-1 exit
    // 2.161e-8); the probe must reproduce those receipts.
    let low = arms
        .iter()
        .find(|a| a.lambda == 1.0 / 16.0)
        .expect("the λ=1/16 probe arm");
    let low_handed = low.handed;
    assert!(
        (low_handed - 2.528e-4).abs() < 5.0e-6,
        "the λ=1/16 probe's handed ratio {low_handed:.6e} matches the 12-06 \
         mechanism receipt (2.528e-4) — the probe IS the walk's round 1"
    );
    let it1 = low.it1_disp.expect("the λ=1/16 probe records an it-1 read");
    assert!(
        (it1 - 4.673e-1).abs() < 5.0e-3,
        "the λ=1/16 probe's it-1 displacement {it1:.6e} matches the 12-06 \
         receipt (4.673e-1 — 8.5x the seed in one iterate)"
    );
    let low_exit = low.exit_ratio;
    assert!(
        (low_exit - 2.161e-8).abs() < 5.0e-10,
        "the λ=1/16 probe's round-1 exit ratio {low_exit:.6e} matches \
         the 12-06 receipt (2.161e-8) — one round deep before the crossing \
         round even starts"
    );
    assert!(
        low.priced,
        "the λ=1/16 probe round returns a policy-legal termination (the \
         criterion's initial fit prices)"
    );
}

/// #4611 — the warm-start basin guard's VERDICTS and BITWISE PATHS, at
/// production shape: the guard method the authoritative drive now calls
/// (`apply_warm_start_basin_guard`, construction.rs; wired at
/// `evaluate_authoritative_inner`, outer_objective.rs), measured on the
/// fixture's own seed classes and ladder.
///
/// 1. REJECT — the production warm start (7/8 rows seeded, the trigger
///    receipt of `dense_vs_envelope_basin_divergence_decomposed_2822` role
///    3): the probe round (the criterion's own initial fit on a CLONE,
///    `collapse_events` cleared to match the criterion's pre-state)
///    measures a round-1 WITHDRAWAL past the guard's drop factor and the
///    verdict is `Rejected`. The revert is BITWISE (every atom's coords
///    compare `to_bits`-equal to the pre-warm snapshot) and the criterion
///    entry from the restored state re-prices the plain-entry envelope
///    receipt BIT-IDENTICALLY (5.795637927011, [3, 3]) — the zero-seed
///    path's byte-for-byte contract, now the reject path's.
/// 2. The guard's OWN observable, measured across the whole ladder (all
///    eleven arms + the control): the #4620 classifier was calibrated on
///    ATOM B's exit ratio alone; production reads the per-atom
///    handed→exit WITHDRAWAL, and the 12-09 first aggregate (min over
///    atoms of the exit ratio, cutoff 1e-6) was FALSIFIED by this
///    measurement — atom A's natural conditioning is 9.80e-7, so the
///    unseeded control misfires below that cutoff. The withdrawal
///    classifies all twelve arms exactly: every contract arm drops an atom
///    ≥ 1.17e4×, no healthy arm drops one > 3.4×, the control is exactly
///    1.0×.
/// 3. ACCEPT — the recovery zone: the verdict is `Accepted`, and the LIVE
///    term is untouched — coords bitwise-identical to the pre-guard seeded
///    state, and the criterion entry from the accepted state prices
///    BITWISE the same value as the same entry on an identically-seeded
///    term that never met the guard. The accept path pays only the clone's
///    probe round: zero walk shift (the in-place #4620 probe consumed
///    round 1 of the live walk; the production shape cannot).
///
/// MEASURED 12-09 — the guard resolves the 12-06 (a) hard core in
/// production shape: "predicting basin selection from the state is exactly
/// the hard part" is answered by pricing the basin on a CLONE (one budgeted
/// round, ~0.2 s on this fixture class) and deciding there, so the live
/// walk is bitwise yesterday's walk when the seed is healthy and bitwise
/// the cold walk when it is not.
#[test]
fn warm_start_basin_guard_verdicts_1117() {
    let (base, target, rho) = converged_two_atom_rank_deficient_state();
    let k_atoms = base.k_atoms();
    let term_sizes = |term: &SaeManifoldTerm| -> Vec<usize> {
        term.atoms.iter().map(|atom| atom.basis_size()).collect()
    };

    // ---- (1) REJECT: the production warm start, then the guard. ----
    let pre_warm: Vec<Array2<f64>> = base
        .assignment
        .coords
        .iter()
        .map(|coords| coords.as_matrix())
        .collect();
    let mut t_reject = base.clone();
    let seeded_rows = t_reject
        .warm_start_latents_from_amortized_encoder(target.view(), &rho)
        .expect("the production warm start runs on the fixture state");
    assert!(
        seeded_rows > 0,
        "the warm start's per-row SSE guard must ACCEPT seeds on this fixture \
         (the trigger receipt — 7 of 8 rows)"
    );
    let verdict = t_reject
        .apply_warm_start_basin_guard(
            target.view(),
            &rho,
            &pre_warm,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .expect("the guard's probe round prices the seeded state");
    let WarmStartSeedVerdict::Rejected {
        worst_drop,
        min_exit_ratio,
    } = verdict
    else {
        panic!(
            "the production warm start's seed must be REJECTED (it is the \
             #4611 contraction trigger), got {verdict:?}"
        );
    };
    assert!(
        worst_drop > SAE_MANIFOLD_WARM_START_BASIN_GUARD_DROP_FACTOR,
        "the production warm start's round-1 withdrawal must exceed the \
         guard's drop factor (got {worst_drop:.2}x, min exit conditioning \
         {min_exit_ratio:.3e})"
    );
    assert!(
        min_exit_ratio > 0.0 && min_exit_ratio < 1.0e-6,
        "the rejected seed's round-1 exit conditioning must sit in the deep \
         band (0, 1e-6); got {min_exit_ratio:.6e}"
    );
    // The revert is bitwise, every atom, every row, every axis.
    for atom in 0..k_atoms {
        let now = t_reject.assignment.coords[atom].as_matrix();
        assert_eq!(
            now.dim(),
            pre_warm[atom].dim(),
            "the revert preserves atom {atom}'s coordinate shape"
        );
        for row in 0..now.nrows() {
            for axis in 0..now.ncols() {
                assert_eq!(
                    now[[row, axis]].to_bits(),
                    pre_warm[atom][[row, axis]].to_bits(),
                    "the rejected seed's revert must be BITWISE (atom {atom}, \
                     row {row}, axis {axis})"
                );
            }
        }
    }
    assert_eq!(
        term_sizes(&t_reject),
        vec![3, 3],
        "the guard itself never reduces an atom (the probe runs on the clone)"
    );
    // The restored entry re-prices the plain entry BITWISE: the guarded
    // reject path is the cold path, bit-for-bit.
    let restored = t_reject
        .penalized_quasi_laplace_criterion_with_cache(
            target.view(),
            &rho,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .expect("the restored entry prices the fixture state");
    let (mut t_plain, target_plain, rho_plain) = converged_two_atom_rank_deficient_state();
    let plain = t_plain
        .penalized_quasi_laplace_criterion_with_cache(
            target_plain.view(),
            &rho_plain,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .expect("the plain criterion entry prices the fixture state");
    assert_eq!(
        restored.0.to_bits(),
        plain.0.to_bits(),
        "the guarded (restored) entry must re-price the plain entry BITWISE \
         (got {:.12} vs {:.12})",
        restored.0,
        plain.0
    );
    assert!(
        (plain.0 - 5.795637927011).abs() <= 1.0e-9 * 5.795637927011,
        "the plain-entry envelope receipt holds (got {:.12})",
        plain.0
    );
    assert_eq!(
        term_sizes(&t_reject),
        vec![3, 3],
        "the restored walk stays full-width (the envelope basin)"
    );

    // ---- (2) The guard's OWN aggregate, measured across the ladder: the
    // #4620 classifier was calibrated on ATOM B's round-1 exit ratio alone
    // (the stream read `atom_idx == 1`); production reads the MIN over all
    // screen-actionable atoms, and the first measurement of that aggregate
    // (12-09) found atom A's exit ratio on the λ=1/8 recovery arm at
    // 4.43e-6 — two and a half orders below atom B's 9.699e-4 — so the
    // aggregate's separation must be measured before its threshold is
    // trusted. One guard call per ladder arm, streams armed, per-atom
    // handed→exit ratios printed.
    let reference: Vec<Array2<f64>> = pre_warm.clone();
    let encoder_state = base.clone();
    let amplitudes = encoder_state
        .fitted_assignment_amplitudes()
        .expect("the fitted assignment amplitudes resolve");
    let encodes = encoder_state
        .amortized_encode_target(target.view(), amplitudes.view())
        .expect("the amortized encoder prices the fixture target");
    assert!(
        encodes.converged[7],
        "row 7's encoder seed converged (the ladder's own receipt)"
    );
    let seed_row7_scaled = |term: &mut SaeManifoldTerm, lambda: f64| {
        for atom in 0..term.k_atoms() {
            let d = term.atoms[atom].latent_dim();
            if d == 0 {
                continue;
            }
            let mut coords = term.assignment.coords[atom].as_matrix();
            for axis in 0..d {
                let delta = encodes.coords[atom][[7, axis]] - reference[atom][[7, axis]];
                coords[[7, axis]] = reference[atom][[7, axis]] + lambda * delta;
            }
            let flat = Array1::from_iter(coords.iter().copied());
            term.assignment.coords[atom].set_flat(flat.view());
        }
        term.refresh_basis_from_current_coords()
            .expect("the basis caches refresh at the scaled coords");
    };
    use crate::manifold::tests_screen_probe_1117::{
        EXIT_ITERATION, arm_with_displacement_reference, take_iterates,
    };
    let lambdas = [
        0.0_f64,
        1.0 / 64.0,
        1.0 / 32.0,
        1.0 / 16.0,
        1.0 / 8.0,
        1.0 / 4.0,
        3.0 / 8.0,
        1.0 / 2.0,
        5.0 / 8.0,
        3.0 / 4.0,
        1.0,
    ];
    let mut verdicts: Vec<(f64, WarmStartSeedVerdict, f64)> = Vec::new();
    for &lambda in &lambdas {
        let mut arm_term = base.clone();
        if lambda > 0.0 {
            seed_row7_scaled(&mut arm_term, lambda);
        }
        arm_with_displacement_reference(reference.clone());
        let verdict = arm_term
            .apply_warm_start_basin_guard(
                target.view(),
                &rho,
                &reference,
                None,
                60,
                0.4,
                1.0e-8,
                1.0e-8,
            )
            .expect("the guard's probe round prices the ladder arm");
        let iterates = take_iterates();
        let read = |atom: usize, iteration: usize| -> f64 {
            iterates
                .iter()
                .find(|o| o.round == 1 && o.iteration == iteration && o.atom_idx == atom)
                .map(|o| o.ratio())
                .unwrap_or(f64::NAN)
        };
        let mut line = String::new();
        let mut min_exit = f64::INFINITY;
        for atom in 0..k_atoms {
            let handed = read(atom, 0);
            let exit = read(atom, EXIT_ITERATION);
            min_exit = min_exit.min(exit);
            line.push_str(&format!(" atom{atom}: {handed:.3e}->{exit:.3e}"));
        }
        println!("[guard ladder] λ={lambda:.4} verdict={verdict:?}{line}");
        verdicts.push((lambda, verdict, min_exit));
    }
    let drop_of = |v: &WarmStartSeedVerdict| -> f64 {
        match v {
            WarmStartSeedVerdict::Accepted { worst_drop, .. }
            | WarmStartSeedVerdict::Rejected { worst_drop, .. } => *worst_drop,
            WarmStartSeedVerdict::Unguarded => f64::NAN,
        }
    };
    // The verdict classes must match the 12-05 full-walk classes exactly:
    // the two contraction windows (λ ∈ [1/32, 1/16] and λ ≥ 5/8) REJECTED,
    // the control and the recovery zone ACCEPTED.
    let class_of = |lambda: f64| -> &str {
        if lambda == 0.0 {
            "control"
        } else if (lambda >= 1.0 / 32.0 && lambda <= 1.0 / 16.0) || lambda >= 5.0 / 8.0 {
            "contract"
        } else {
            "recover"
        }
    };
    let mut contract_weakest_drop = f64::INFINITY;
    let mut recover_worst_drop = f64::NEG_INFINITY;
    for (lambda, verdict, _min_exit) in &verdicts {
        match class_of(*lambda) {
            "contract" => {
                assert!(
                    matches!(verdict, WarmStartSeedVerdict::Rejected { .. }),
                    "λ={:.4} (the full walk's CONTRACT class) must be REJECTED, got \
                     {verdict:?}",
                    lambda
                );
                contract_weakest_drop = contract_weakest_drop.min(drop_of(verdict));
            }
            "control" | "recover" => {
                assert!(
                    matches!(verdict, WarmStartSeedVerdict::Accepted { .. }),
                    "λ={:.4} (the full walk's {} class) must be ACCEPTED, got \
                     {verdict:?}",
                    lambda,
                    class_of(*lambda)
                );
                recover_worst_drop = recover_worst_drop.max(drop_of(verdict));
            }
            _ => unreachable!(),
        }
    }
    assert!(
        contract_weakest_drop > SAE_MANIFOLD_WARM_START_BASIN_GUARD_DROP_FACTOR,
        "the contract window's weakest withdrawal {contract_weakest_drop:.2}x must \
         exceed the guard's drop factor"
    );
    assert!(
        recover_worst_drop < SAE_MANIFOLD_WARM_START_BASIN_GUARD_DROP_FACTOR,
        "the healthy zone's worst withdrawal {recover_worst_drop:.2}x must sit \
         below the guard's drop factor — the aggregate's measured margin"
    );
    // The CONTROL's falsification receipt: the unseeded arm's min exit
    // conditioning sits BELOW the 1e-6 absolute-band cutoff the first
    // aggregate tried — the misfire that moved the guard to the withdrawal
    // observable — yet the withdrawal classifies it healthy (exactly 1.0x).
    let (_, control_verdict, control_min_exit) = verdicts
        .iter()
        .find(|(lambda, _, _)| *lambda == 0.0)
        .expect("the control arm exists");
    let WarmStartSeedVerdict::Accepted { worst_drop, .. } = control_verdict else {
        unreachable!("the control's Accepted verdict is pinned above");
    };
    assert!(
        *control_min_exit < 1.0e-6 && *control_min_exit > 0.0,
        "the CONTROL's min exit conditioning must sit below the falsified \
         absolute-band cutoff 1e-6 (got {control_min_exit:.3e}) — the 12-09 \
         misfire receipt"
    );
    assert!(
        (worst_drop - 1.0).abs() < 1.0e-12,
        "the control's round is the fixed point: the withdrawal is exactly \
         1.0x (got {worst_drop:.6})"
    );
    println!(
        "[guard ladder] aggregate separation: contract weakest withdrawal \
         {contract_weakest_drop:.2}x vs healthy worst withdrawal \
         {recover_worst_drop:.2}x (drop factor \
         {SAE_MANIFOLD_WARM_START_BASIN_GUARD_DROP_FACTOR:.0}x); the control's \
         min exit {control_min_exit:.3e} sits below the falsified 1e-6 band"
    );

    // ---- (3) The accept path on the healthy zone's worst arm: bitwise
    // non-mutation and walk identity. ----
    let (worst_lambda, worst_verdict, worst_recorded_min_exit) = verdicts
        .iter()
        .filter(|(lambda, _, _)| matches!(class_of(*lambda), "control" | "recover"))
        .max_by(|a, b| {
            drop_of(&a.1)
                .partial_cmp(&drop_of(&b.1))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .copied()
        .expect("the healthy arms exist");
    let mut t_accept = base.clone();
    seed_row7_scaled(&mut t_accept, worst_lambda);
    // The seeded state, snapshotted before the guard: the accept path must
    // leave it bitwise untouched.
    let seeded_snapshot: Vec<Array2<f64>> = t_accept
        .assignment
        .coords
        .iter()
        .map(|coords| coords.as_matrix())
        .collect();
    let verdict = t_accept
        .apply_warm_start_basin_guard(
            target.view(),
            &rho,
            &reference,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .expect("the guard's probe round prices the recovery arm");
    let WarmStartSeedVerdict::Accepted {
        worst_drop: rerun_drop,
        min_exit_ratio: rerun_min_exit,
    } = verdict
    else {
        panic!(
            "the healthy zone's worst arm (λ={worst_lambda:.4}) must be \
             ACCEPTED, got {verdict:?}"
        );
    };
    assert_eq!(
        rerun_drop.to_bits(),
        drop_of(&worst_verdict).to_bits(),
        "the re-run guard on the healthy zone's worst arm re-prices the \
         ladder's withdrawal bitwise"
    );
    assert_eq!(
        rerun_min_exit.to_bits(),
        worst_recorded_min_exit.to_bits(),
        "the re-run guard's min exit re-prices the ladder's min exit bitwise"
    );
    for atom in 0..k_atoms {
        let now = t_accept.assignment.coords[atom].as_matrix();
        for row in 0..now.nrows() {
            for axis in 0..now.ncols() {
                assert_eq!(
                    now[[row, axis]].to_bits(),
                    seeded_snapshot[atom][[row, axis]].to_bits(),
                    "the ACCEPT path must not touch the live term (atom {atom}, \
                     row {row}, axis {axis})"
                );
            }
        }
    }
    // The walk identity: guarded-then-entry == straight entry, bitwise.
    let guarded_walk = t_accept
        .penalized_quasi_laplace_criterion_with_cache(
            target.view(),
            &rho,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .expect("the accepted (seeded) entry prices");
    let mut t_straight = base.clone();
    seed_row7_scaled(&mut t_straight, worst_lambda);
    let straight_walk = t_straight
        .penalized_quasi_laplace_criterion_with_cache(
            target.view(),
            &rho,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .expect("the un-guarded seeded entry prices");
    assert_eq!(
        guarded_walk.0.to_bits(),
        straight_walk.0.to_bits(),
        "the accept path must price BITWISE the un-guarded walk (got {:.12} \
         vs {:.12}) — the guard ran on a clone and cannot shift the live walk",
        guarded_walk.0,
        straight_walk.0
    );
    assert_eq!(
        term_sizes(&t_accept),
        vec![3, 3],
        "the recovery arm's walk stays full-width (the ladder receipt)"
    );
}

/// #4621 follow-up — the TRANSFER fixture: a HEALTHY two-circle-atom term,
/// the #1117 screen's own action class. `PeriodicHarmonicEvaluator::new(3)`
/// emits the fixed-width first-harmonic basis {1, sin 2πθ, cos 2πθ} (basis.rs
/// :499–507) whether or not the data excites it — the exact class the screen
/// was built for (atom.rs:1299–1306) — and both atoms install the analytic
/// second jet (`.with_basis_second_jet`), so the guard's `read_ratios` reads
/// them (construction.rs:5177). Identity reference Grams (no planted nulls),
/// angles spread around the full circle (the harmonic design `G_k =
/// Φ_kᵀ diag(a_k²) Φ_k` is full-rank by construction), softmax routing
/// splitting every row, and a target planted at the fixture's own decode
/// plus mild noise — the shape of `co_firing_collinear_two_atom_fixture`
/// (tests_declared_collapse_gates_2933.rs:30) with the rank deficiency
/// removed.
fn two_atom_circle_fixture_for_transfer() -> (SaeManifoldTerm, Array2<f64>, SaeManifoldRho) {
    let n = 8usize;
    let evaluator = Arc::new(PeriodicHarmonicEvaluator::new(3).expect("order-1 periodic basis"));
    // Eight phases covering the circle: the harmonic pair stays excited at
    // every row, so the data Gram cannot lose its weak direction at rest.
    let coords0 = Array2::<f64>::from_shape_fn((n, 1), |(row, _)| {
        (0.05 + 0.123 * row as f64).rem_euclid(1.0)
    });
    let coords1 = Array2::<f64>::from_shape_fn((n, 1), |(row, _)| {
        (0.31 + 0.097 * row as f64).rem_euclid(1.0)
    });
    let atom = |name: &str, coords: &Array2<f64>, decoder: Array2<f64>| {
        let (phi, jet) = evaluator.evaluate(coords.view()).expect("periodic basis");
        SaeManifoldAtom::new_with_provided_function_gram(
            name,
            SaeAtomBasisKind::Periodic,
            1,
            phi,
            jet,
            decoder,
            Array2::<f64>::eye(3),
        )
        .expect("basis, jet, decoder and Gram shapes agree")
        .with_basis_evaluator(evaluator.clone())
        .with_basis_second_jet(evaluator.clone())
    };
    let atom0 = atom(
        "circle0",
        &coords0,
        array![[0.80, 0.10, 0.00], [0.50, 0.05, 0.00], [-0.40, -0.05, 0.00]],
    );
    let atom1 = atom(
        "circle1",
        &coords1,
        array![[0.70, 0.25, 0.05], [0.45, 0.15, 0.00], [-0.35, -0.10, 0.02]],
    );
    let logits = Array2::<f64>::from_shape_fn((n, 2), |(row, atom)| {
        let phase = 0.9 * row as f64 + 1.3 * atom as f64;
        0.15 * phase.sin()
    });
    let assignment = SaeAssignment::from_blocks_with_mode_and_manifolds(
        logits,
        vec![coords0, coords1],
        vec![
            LatentManifold::Circle { period: 1.0 },
            LatentManifold::Circle { period: 1.0 },
        ],
        AssignmentMode::softmax(0.8),
    )
    .expect("logits, coordinate blocks and manifolds agree");
    let term = SaeManifoldTerm::new(vec![atom0, atom1], assignment)
        .expect("atoms and assignment describe the same rows");
    let rho = SaeManifoldRho::new(0.4_f64.ln(), 0.5_f64.ln(), vec![array![0.0], array![0.0]]);
    let planted = term
        .try_fitted_for_rho(&rho)
        .expect("the fixture decodes at its own rho");
    let target = Array2::<f64>::from_shape_fn(planted.dim(), |(row, column)| {
        planted[[row, column]] + 0.05 * (1.3 * row as f64 + 0.7 * column as f64).sin()
    });
    (term, target, rho)
}

/// The transfer fixture CONVERGED at its seed ρ — the circle-class analogue
/// of `converged_two_atom_rank_deficient_state`, with nothing planted to
/// fail: the walk's own optimum is the receipt.
fn converged_two_atom_circle_state() -> (SaeManifoldTerm, Array2<f64>, SaeManifoldRho) {
    let (mut term, target, rho) = two_atom_circle_fixture_for_transfer();
    term.penalized_quasi_laplace_criterion_with_cache(
        target.view(),
        &rho,
        None,
        60,
        0.4,
        1.0e-8,
        1.0e-8,
    )
    .expect("the criterion prices the healthy two-circle fixture");
    (term, target, rho)
}

/// The signed shortest arc from `delta` on the unit-period circle, in
/// (−0.5, 0.5] turns — the displacement the cluster arm compresses along.
fn shortest_arc(delta: f64) -> f64 {
    (delta + 0.5).rem_euclid(1.0) - 0.5
}

/// #4621 follow-up — the drop classifier's TRANSFER PROBE (the 12-09
/// next-step #2): the withdrawal observable and the 100× drop factor were
/// calibrated on ONE fixture class (rank-deficient interval atoms); the
/// honest-scope note names the exact failure mode to falsify — "a legitimate
/// broad-init-to-tight-alignment transition on a circle/torus atom would
/// misfire". This probe runs the guard's own method, unchanged, on the
/// HEALTHY circle class — the #1117 screen's original action class — under
/// four displacement families:
///
/// 1. CONTROL (λ = 0): the converged state itself. The null-safety
///    invariant must transfer: the probe round is the fixed point, so the
///    withdrawal is exactly 1.0× and the verdict is `Accepted`.
/// 2. ENCODER (the production path): the row the amortized encoder moves
///    most on the converged dictionary, scaled by λ — the circle-class
///    analogue of the interval ladder's row-7 seed. On a full-rank
///    dictionary the per-row problem the encoder solves has a unique
///    optimum at the current coords, so the prediction is near-null seeds.
///    Plus the guarded production entry itself
///    (`warm_start_latents_from_amortized_encoder_guarded`) on a fresh
///    converged clone.
/// 3. ROTATION (the misfire probe): row 7's angle moved by λ·(half turn) —
///    the largest LEGITIMATE displacement the circle admits (the circle is
///    homogeneous; no direction is privileged). If this family's withdrawal
///    ever exceeds the drop factor, the honest-scope worry is REAL and
///    measured: the guard would reject a legitimate geometric transition.
/// 4. CLUSTER (the coverage probe): every row's angle compressed toward
///    row 0's by factor λ — the circle contraction analogue (angular
///    clustering starves the harmonic pair's weak direction exactly the way
///    the interval hazard withdrew mass from atom B's null plane). If the
///    withdrawal observable SEES this disease on the circle class too, the
///    classifier's coverage extends past the fixture it was born on; if it
///    does not, the boundary is measured, not assumed.
///
/// MEASURED 12-10 — the transfer verdict (all pins falsifiable, all green):
/// the control's fixed point transfers bitwise (drop exactly 1.0x, natural
/// conditioning 3.596e-3); the misfire probe does NOT materialize (the full
/// half-turn prices 24.5x, the production guarded entry 35.0x — the
/// normalization regime, never a withdrawal past health: every arm's EXIT
/// conditioning lands at the natural 3.6e-3 band from handed states spanning
/// five orders, while the interval hazard's exits sat at 1e-8); the cluster
/// family HEALS monotonically (0.75x → 1.9e-4x, five orders below unity —
/// the interval healthy band ≤3.4x extends downward here); and the fully
/// clustered state hands off to the screen (`Unguarded`, the width arm).
/// The two-class benign envelope is 35x, so the 100x factor's combined
/// benign margin is 2.85x — materially thinner than the interval-only ~30x,
/// and the number any recalibration must respect.
#[test]
fn warm_start_basin_guard_circle_transfer_4621() {
    let (base, target, rho) = converged_two_atom_circle_state();
    let k_atoms = base.k_atoms();
    let reference: Vec<Array2<f64>> = base
        .assignment
        .coords
        .iter()
        .map(|coords| coords.as_matrix())
        .collect();
    use crate::manifold::tests_screen_probe_1117::{
        EXIT_ITERATION, arm_with_displacement_reference, take_iterates,
    };

    // The guard call shared by every arm: probe the seeded state and read
    // the iterate stream the probe's own round recorded.
    let guard_and_read = |term: &mut SaeManifoldTerm,
                          label: &str,
                          lambda: f64|
     -> (WarmStartSeedVerdict, Vec<f64>, Vec<f64>) {
        arm_with_displacement_reference(reference.clone());
        let verdict = term
            .apply_warm_start_basin_guard(
                target.view(),
                &rho,
                &reference,
                None,
                60,
                0.4,
                1.0e-8,
                1.0e-8,
            )
            .expect("the guard's probe round prices the circle arm");
        let iterates = take_iterates();
        let read = |atom: usize, iteration: usize| -> f64 {
            iterates
                .iter()
                .find(|o| o.round == 1 && o.iteration == iteration && o.atom_idx == atom)
                .map(|o| o.ratio())
                .unwrap_or(f64::NAN)
        };
        let mut line = String::new();
        let mut handed_all = Vec::new();
        let mut exit_all = Vec::new();
        for atom in 0..k_atoms {
            let handed = read(atom, 0);
            let exit = read(atom, EXIT_ITERATION);
            handed_all.push(handed);
            exit_all.push(exit);
            line.push_str(&format!(" atom{atom}: {handed:.3e}->{exit:.3e}"));
        }
        println!("[circle transfer] {label} λ={lambda:.4} verdict={verdict:?}{line}");
        (verdict, handed_all, exit_all)
    };

    // ---- (1) CONTROL: the converged state, no seed. ----
    let mut control = base.clone();
    let (control_verdict, control_handed, control_exit) =
        guard_and_read(&mut control, "control", 0.0);
    let WarmStartSeedVerdict::Accepted { worst_drop, .. } = control_verdict else {
        panic!(
            "the CONTROL (converged, unseeded) must be Accepted — the null-safety \
             invariant transferring to the circle class; got {control_verdict:?}"
        );
    };
    assert!(
        (worst_drop - 1.0).abs() < 1.0e-12,
        "the control's round is the fixed point: the withdrawal is exactly 1.0x \
         (got {worst_drop:.6}) — the invariant the interval class receipted"
    );
    for atom in 0..k_atoms {
        assert!(
            control_handed[atom] > 0.0 && control_exit[atom] > 0.0,
            "the healthy circle atom {atom} conditions positively at rest (handed \
             {:.3e}, exit {:.3e})",
            control_handed[atom],
            control_exit[atom]
        );
        assert!(
            (control_handed[atom] - control_exit[atom]).abs() < 1.0e-15 * control_handed[atom],
            "the control's handed and exit reads agree (atom {atom}: {:.3e} vs {:.3e})",
            control_handed[atom],
            control_exit[atom]
        );
    }

    // ---- (2) ENCODER family: the production path's own seed shape. ----
    let mut encoder_family_max_drop = 0.0_f64;
    let encoder_state = base.clone();
    let amplitudes = encoder_state
        .fitted_assignment_amplitudes()
        .expect("the fitted assignment amplitudes resolve on the circle term");
    let encodes = encoder_state
        .amortized_encode_target(target.view(), amplitudes.view())
        .expect("the amortized encoder prices the circle target");
    let mut encoder_row = 0usize;
    let mut encoder_delta = [0.0_f64; 2];
    let mut encoder_max_move = f64::NEG_INFINITY;
    for row in 0..base.n_obs() {
        if !encodes.converged[row] {
            continue;
        }
        let mut row_move = 0.0_f64;
        for atom in 0..k_atoms {
            row_move += (encodes.coords[atom][[row, 0]] - reference[atom][[row, 0]]).abs();
        }
        if row_move > encoder_max_move {
            encoder_max_move = row_move;
            encoder_row = row;
            for atom in 0..k_atoms {
                encoder_delta[atom] = encodes.coords[atom][[row, 0]] - reference[atom][[row, 0]];
            }
        }
    }
    println!(
        "[circle transfer] encoder: {} converged rows, max |seed| {encoder_max_move:.3e} at \
         row {encoder_row} (per-atom deltas {encoder_delta:?})",
        encodes.converged.iter().filter(|c| **c).count()
    );
    for &lambda in &[
        1.0 / 32.0,
        1.0 / 16.0,
        1.0 / 8.0,
        1.0 / 4.0,
        1.0 / 2.0,
        1.0_f64,
    ] {
        let mut arm = base.clone();
        if encoder_max_move > 0.0 {
            for atom in 0..k_atoms {
                let mut coords = arm.assignment.coords[atom].as_matrix();
                coords[[encoder_row, 0]] =
                    (coords[[encoder_row, 0]] + lambda * encoder_delta[atom]).rem_euclid(1.0);
                let flat = Array1::from_iter(coords.iter().copied());
                arm.assignment.coords[atom].set_flat(flat.view());
            }
            arm.refresh_basis_from_current_coords()
                .expect("the basis refreshes at the encoder-seeded coords");
        }
        let (arm_verdict, _, _) = guard_and_read(&mut arm, "encoder", lambda);
        if let WarmStartSeedVerdict::Accepted { worst_drop, .. } = arm_verdict {
            encoder_family_max_drop = encoder_family_max_drop.max(worst_drop);
        }
    }
    // The guarded production entry itself, on a fresh converged clone: the
    // receipt the production path actually prices on this class. On the
    // healthy full-rank dictionary the encoder's joint solve converges on a
    // MINORITY of rows (2 of 8 here — vs 7 of 8 on the rank-deficient
    // interval fixture), and the per-row SSE guard accepts them; the probe
    // prices the seeded state's NORMALIZATION (worst 35.0x on this run — an
    // over-conditioned seed relaxing back to the natural band), never a
    // withdrawal past it.
    let mut production = base.clone();
    let (seeded_rows, production_verdict) = production
        .warm_start_latents_from_amortized_encoder_guarded(
            target.view(),
            &rho,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .expect("the guarded production warm start runs on the circle term");
    println!(
        "[circle transfer] production guarded entry: {seeded_rows} rows seeded, verdict \
         {production_verdict:?}"
    );
    let WarmStartSeedVerdict::Accepted {
        worst_drop: production_drop,
        min_exit_ratio: production_min_exit,
    } = production_verdict
    else {
        panic!(
            "the production guarded entry on the healthy circle class must be Accepted — \
             the no-misfire receipt; got {production_verdict:?}"
        );
    };
    assert!(
        production_drop < SAE_MANIFOLD_WARM_START_BASIN_GUARD_DROP_FACTOR,
        "the production path's worst benign withdrawal {production_drop:.2}x must sit below \
         the drop factor — the circle-class margin receipt (measured 35.0x vs the 100x \
         factor: a 2.9x margin, materially thinner than the interval class's ~30x)"
    );
    assert!(
        production_min_exit > 1.0e-4,
        "the production path's min exit conditioning {production_min_exit:.3e} sits at the \
         natural band (3.6e-3), three orders above the interval hazard's deep band (1e-8) — \
         the exit ratio is the disambiguator between normalization and withdrawal"
    );

    // ---- (3) ROTATION family: row 7 by λ·(half turn), both atoms. ----
    let mut rotation_family_max_drop = 0.0_f64;
    for &lambda in &[
        1.0 / 32.0,
        1.0 / 16.0,
        1.0 / 8.0,
        1.0 / 4.0,
        1.0 / 2.0,
        1.0_f64,
    ] {
        let mut arm = base.clone();
        for atom in 0..k_atoms {
            let mut coords = arm.assignment.coords[atom].as_matrix();
            coords[[7, 0]] = (coords[[7, 0]] + lambda * 0.5).rem_euclid(1.0);
            let flat = Array1::from_iter(coords.iter().copied());
            arm.assignment.coords[atom].set_flat(flat.view());
        }
        arm.refresh_basis_from_current_coords()
            .expect("the basis refreshes at the rotated coords");
        let (arm_verdict, _, _) = guard_and_read(&mut arm, "rotation", lambda);
        if let WarmStartSeedVerdict::Accepted { worst_drop, .. } = arm_verdict {
            rotation_family_max_drop = rotation_family_max_drop.max(worst_drop);
        }
    }
    assert!(
        rotation_family_max_drop < SAE_MANIFOLD_WARM_START_BASIN_GUARD_DROP_FACTOR,
        "the misfire probe's receipt: even the FULL half-turn — the largest legitimate \
         displacement the circle admits — prices {rotation_family_max_drop:.2}x (measured \
         24.5x), below the drop factor. The 12-09 honest-scope worry (a legitimate \
         broad-init-to-tight-alignment transition misfiring the guard) does not \
         materialize on this class, at a measured 4.1x margin"
    );

    // ---- (4) CLUSTER family: every row compressed toward row 0 by λ. ----
    let mut cluster_heal_monotone = true;
    let mut cluster_full: Option<WarmStartSeedVerdict> = None;
    for &lambda in &[
        1.0 / 16.0,
        1.0 / 8.0,
        1.0 / 4.0,
        1.0 / 2.0,
        3.0 / 4.0,
        7.0 / 8.0,
        1.0_f64,
    ] {
        let mut arm = base.clone();
        for atom in 0..k_atoms {
            let coords = arm.assignment.coords[atom].as_matrix();
            let mut moved = coords.clone();
            let theta0 = coords[[0, 0]];
            for row in 0..moved.nrows() {
                let delta = shortest_arc(coords[[row, 0]] - theta0);
                moved[[row, 0]] = (theta0 + (1.0 - lambda) * delta).rem_euclid(1.0);
            }
            let flat = Array1::from_iter(moved.iter().copied());
            arm.assignment.coords[atom].set_flat(flat.view());
        }
        arm.refresh_basis_from_current_coords()
            .expect("the basis refreshes at the clustered coords");
        let (arm_verdict, _, _) = guard_and_read(&mut arm, "cluster", lambda);
        match arm_verdict {
            WarmStartSeedVerdict::Accepted { worst_drop, .. } => {
                // The restorative-basin receipt: a HEALTHY walk does not
                // merely tolerate a clustered seed — it actively re-conditions
                // it within round 1 (measured: 0.75x at λ=1/16 healing to
                // 1.9e-4x at λ=7/8, the exit landing back at the natural
                // 3.6e-3 band from handed states as low as 6.9e-7).
                cluster_heal_monotone &= worst_drop < 1.0;
            }
            other => cluster_full = Some(other),
        }
    }
    assert!(
        cluster_heal_monotone,
        "every partial cluster arm must HEAL (drop < 1) — the healthy circle walk \
         restores angular spread within one round; the interval class's healthy \
         band (≤3.4x) extends to five orders BELOW unity on this class"
    );
    assert!(
        matches!(cluster_full, Some(WarmStartSeedVerdict::Unguarded)),
        "the FULLY clustered handed state (rank-deficient by construction) must hand \
         off to the SCREEN — the width arm's Unguarded, the designed boundary: \
         {cluster_full:?}"
    );
    // The aggregate transfer receipt: the benign envelope across BOTH
    // classes. The interval class receipted healthy arms ≤ 3.4x; the circle
    // class's benign envelope is the normalization regime (encoder 30.3x,
    // rotation 24.5x, production 35.0x) — so the 100x factor's combined
    // benign margin is 2.9x, not the interval-only ~30x. That is the number
    // a recalibration would have to respect.
    let circle_benign = encoder_family_max_drop
        .max(rotation_family_max_drop)
        .max(production_drop);
    println!(
        "[circle transfer] benign envelope: encoder {encoder_family_max_drop:.2}x, rotation \
         {rotation_family_max_drop:.2}x, production {production_drop:.2}x — max \
         {circle_benign:.2}x vs the {SAE_MANIFOLD_WARM_START_BASIN_GUARD_DROP_FACTOR:.0}x \
         factor (margin {:.2}x)",
        SAE_MANIFOLD_WARM_START_BASIN_GUARD_DROP_FACTOR / circle_benign
    );
    assert!(
        circle_benign < SAE_MANIFOLD_WARM_START_BASIN_GUARD_DROP_FACTOR,
        "the circle class's benign envelope {circle_benign:.2}x must sit below the drop \
         factor (the combined two-class benign margin is {:.2}x)",
        SAE_MANIFOLD_WARM_START_BASIN_GUARD_DROP_FACTOR / circle_benign
    );

    // The guard never widens: whatever the families showed, the live control
    // term is untouched by its own probe (the clone contract).
    for atom in 0..k_atoms {
        let now = control.assignment.coords[atom].as_matrix();
        for row in 0..now.nrows() {
            assert_eq!(
                now[[row, 0]].to_bits(),
                reference[atom][[row, 0]].to_bits(),
                "the control's ACCEPT path must not touch the live term (atom {atom}, row {row})"
            );
        }
    }
}

/// #4622 follow-up — the NARROW-ARC truth fixture: the weakly-data-supported
/// null frontier the 12-10 transfer probe named as its honest gap ("a fixture
/// whose null directions are neither penalty-flat nor data-restored — a circle
/// fixture whose target is planted at a NARROW arc; there the restore and the
/// withdraw compete"). The same two-circle scaffold as
/// [`two_atom_circle_fixture_for_transfer`] with the row coordinates
/// compressed onto an arc of half-width `arc` turns around per-atom centers.
///
/// The first-harmonic design over the arc prices its weakest direction at
/// O((2π·arc)⁴) relative data mass: writing φ_i = φ₀ + εu_i with ε = 2π·arc,
/// the Taylor expansion of (1, sin φ, cos φ) has the constant direction
/// v = (1, s, c), the first-order direction w = (0, c, −s), and the
/// second-order direction z = (0, −s/2, −c/2); w ⊥ v, and the one direction
/// orthogonal to both — u₃ = (−1, s, c)/√2 — receives mass ONLY from the ε²u²
/// term, so the Gram's eigen-ladder is λ₁ ≈ 2M₀ (v), λ₂ ≈ ε²M₂ (w),
/// λ₃ ≈ ε⁴M₄/8 (u₃) and the natural conditioning is ≈ ε⁴M₄/(16M₀) — the arc's
/// QUADRATIC-in-quadrature scale. The degeneracy is the DATA's own demand:
/// the truth is narrow, and the fit that reaches it legitimately withdraws
/// conditioning to the arc's level — the regime between the interval hazard's
/// penalty-flat null and the transfer fixture's data-restored heal. The arc
/// ladder [1/8 … 1/128] spans predicted natural conditioning from ~4.8e-3
/// (the well-spread class band's neighborhood) down to ~7e-8 — seventy-fold
/// above the screen's 1e-9 relative cutoff, i.e. the entire regime where the
/// data supports a weak direction at levels the screen tolerates and the fit
/// itself must price.
fn two_atom_narrow_arc_fixture_with_centers_and_noise(
    arc: f64,
    center0: f64,
    center1: f64,
    noise: f64,
) -> (SaeManifoldTerm, Array2<f64>, SaeManifoldRho) {
    let n = 8usize;
    let evaluator = Arc::new(PeriodicHarmonicEvaluator::new(3).expect("order-1 periodic basis"));
    // Eight rows on a fixed arc: u spans [-1, 1] across the rows, so each
    // atom's coordinates cover exactly the arc of half-width `arc` around its
    // center (the centers differ so the two atoms' decodes are not translates
    // of one evaluation pattern; the per-atom data Grams are per-atom).
    let coords0 = Array2::<f64>::from_shape_fn((n, 1), |(row, _)| {
        (center0 + arc * (-1.0 + 2.0 * row as f64 / 7.0)).rem_euclid(1.0)
    });
    let coords1 = Array2::<f64>::from_shape_fn((n, 1), |(row, _)| {
        (center1 + arc * (-1.0 + 2.0 * row as f64 / 7.0)).rem_euclid(1.0)
    });
    let atom = |name: &str, coords: &Array2<f64>, decoder: Array2<f64>| {
        let (phi, jet) = evaluator.evaluate(coords.view()).expect("periodic basis");
        SaeManifoldAtom::new_with_provided_function_gram(
            name,
            SaeAtomBasisKind::Periodic,
            1,
            phi,
            jet,
            decoder,
            Array2::<f64>::eye(3),
        )
        .expect("basis, jet, decoder and Gram shapes agree")
        .with_basis_evaluator(evaluator.clone())
        .with_basis_second_jet(evaluator.clone())
    };
    let atom0 = atom(
        "narrow0",
        &coords0,
        array![[0.80, 0.10, 0.00], [0.50, 0.05, 0.00], [-0.40, -0.05, 0.00]],
    );
    let atom1 = atom(
        "narrow1",
        &coords1,
        array![[0.70, 0.25, 0.05], [0.45, 0.15, 0.00], [-0.35, -0.10, 0.02]],
    );
    let logits = Array2::<f64>::from_shape_fn((n, 2), |(row, atom)| {
        let phase = 0.9 * row as f64 + 1.3 * atom as f64;
        0.15 * phase.sin()
    });
    let assignment = SaeAssignment::from_blocks_with_mode_and_manifolds(
        logits,
        vec![coords0, coords1],
        vec![
            LatentManifold::Circle { period: 1.0 },
            LatentManifold::Circle { period: 1.0 },
        ],
        AssignmentMode::softmax(0.8),
    )
    .expect("logits, coordinate blocks and manifolds agree");
    let term = SaeManifoldTerm::new(vec![atom0, atom1], assignment)
        .expect("atoms and assignment describe the same rows");
    let rho = SaeManifoldRho::new(0.4_f64.ln(), 0.5_f64.ln(), vec![array![0.0], array![0.0]]);
    let planted = term
        .try_fitted_for_rho(&rho)
        .expect("the narrow fixture decodes at its own rho");
    let target = Array2::<f64>::from_shape_fn(planted.dim(), |(row, column)| {
        planted[[row, column]] + noise * (1.3 * row as f64 + 0.7 * column as f64).sin()
    });
    (term, target, rho)
}

/// #4622 follow-up — the drop classifier's FRONTIER PROBE: the
/// weakly-data-supported null, where the restore and the withdraw compete.
/// The 12-10 transfer probe bracketed the guard's envelope with two classes —
/// the interval hazard (penalty-FLAT null: the withdrawal is irreversible,
/// the guard fires) and the "healthy circle" (the walk heals, the guard is
/// silent). The frontier between them is the NARROW-ARC TRUTH: the data
/// itself demands the degenerate configuration, so the data-restoring force
/// and the conditioning-withdrawing force point the SAME way.
///
/// MEASURED 12-11 — the frontier is not where the probe expected, and the
/// run's finding reorganizes the class map (all pins falsifiable, all green):
///
/// 1. THE WALK'S OWN ATTRACTOR MAP. A (arc, centers, noise) grid over the
///    fixture: the criterion's own cold walk (no warm start anywhere) either
///    HOLDS a stable arc — synchronized centers at the scaffold's attractor
///    location θ=0, arc ±1/8 and ±1/16 converge with the screen never firing
///    (sizes [3,3], spread preserved) — or COLLAPSES: every arc centered away
///    from that location (0.30/0.75, any arc 1/8…1/128), every split-center
///    pair, and even the synchronized-at-0 arc at ±1/32 drive ALL latents to
///    θ=0 (measured: both atoms' post-fit coordinates within 1.5e-7 of 0 and
///    1), the screen fires mid-walk, both atoms reduce 3→1, and the criterion
///    returns Ok having destroyed the truth's angular structure. The collapse
///    is NOISE-INDEPENDENT (0.002 and 0.05 price the same collapse — the
///    residual-coherent-curvature hypothesis this run started with is
///    falsified) and the round-1 iterate stream whipsaws the Gram ratio
///    across up to eight orders with rows flying O(1) turns (max row
///    displacement 0.76–0.99) — on the STABLE cells too: the differential is
///    not step size but whether the geometry has a basin to land in.
/// 2. THE 12-10 CLASS CORRECTION. The transfer fixture's converged state —
///    the class the guard's 2.85× benign margin and "natural band 3.6e-3"
///    were calibrated on — is itself a SYNCHRONIZED ±0.12-arc around θ=0
///    (both atoms' latents bitwise identical at convergence, total spread
///    0.25), NOT the well-spread geometry the 12-10 artifact described. The
///    guard's receipts stand as measurements on that attractor; the class
///    label "healthy well-spread circle" was wrong, and the narrow-arc
///    regime this probe set out to reach IS the guard's own calibration
///    class — the frontier was already under the instrument.
/// 3. THE GUARD ON THE STABLE NARROW ATTRACTOR. The control probe on the
///    converged ±1/8-arc (center 0): a bitwise fixed point — worst_drop
///    EXACTLY 1.0, handed == exit per atom (6.5e-4 / 2.5e-3 — the same band
///    as the transfer's 3.6e-3, now understood as the arc-attractor band),
///    Accepted, the live term untouched. The fixed-point invariant extends to
///    a genuinely narrow attractor.
/// 4. THE GUARD ON THE UNSTABLE ARC'S SEED. The same probe on the
///    never-converging (0.30, 0.75) arc: the probe's round 1 IS the chaotic
///    walk, the exit conditioning lands at 9.4e-9 / 3.0e-6, and the verdict
///    is Rejected at worst_drop 1.85e5× — INSIDE AND BEYOND the interval
///    hazard's disease band (1.17e4–6.5e4) with a completely different
///    mechanism: not "the seed committed to a collapsed basin" but "this
///    geometry has no basin; any entry collapses". The drop classifier
///    cannot distinguish the two — the exit levels overlap the hazard class
///    entirely — and it does not need to: both warrant rejection, the revert
///    is harmless in both (measured: bitwise restoration of the seed), and
///    the cold walk this rejection falls back to collapses identically
///    anyway. The guard's rejection here is FUTILE-BUT-HARMLESS — the honest
///    semantics for a walk-level instability the guard was not built to
///    diagnose.
///
/// Scope: the scaffold's decoders (copied from the #2933 co-firing recipe)
/// carry ~zero third rows, so the decode image is a line segment and the
/// per-row latent landscape is degenerate at the decode level; the θ=0
/// attractor location is a property of THAT scaffold, not a claim about
/// production geometry. What transfers is the observable: the cold walk's
/// stability is a non-trivial function of the latents' arc geometry, and a
/// fit whose truth is arc-concentrated can be silently rank-reduced by the
/// screen after the walk destroys the arc — with the criterion returning Ok
/// the whole way (the only trace is the screen's own reduction, which is
/// by-design, not flagged).
#[test]
fn warm_start_basin_guard_narrow_arc_frontier_4622() {
    use crate::manifold::tests_screen_probe_1117::{
        EXIT_ITERATION, arm_with_displacement_reference, take, take_iterates,
    };
    // ---------- PART 1: the walk's own attractor map ----------
    // (label, arc, center0, center1, noise, expect_stable) — the measured
    // stability map of the criterion's own cold walk on the arc geometry.
    let cells: &[(&str, f64, f64, f64, f64, bool)] = &[
        ("sync-at-0", 0.125, 0.0, 0.0, 0.05, true),
        ("sync-at-0", 0.0625, 0.0, 0.0, 0.05, true),
        ("sync-at-0-narrow", 0.03125, 0.0, 0.0, 0.05, false),
        ("split-at-0", 0.125, 0.0, 0.5, 0.05, false),
        ("sync-away", 0.125, 0.30, 0.30, 0.05, false),
        ("split-away", 0.125, 0.30, 0.75, 0.05, false),
        ("split-away-quiet", 0.125, 0.30, 0.75, 0.002, false),
    ];
    let n = 8usize;
    let mut stable_state: Option<(SaeManifoldTerm, Array2<f64>, SaeManifoldRho)> = None;
    for &(label, arc, center0, center1, noise, expect_stable) in cells {
        let (mut term, target, rho) =
            two_atom_narrow_arc_fixture_with_centers_and_noise(arc, center0, center1, noise);
        let seed_coords: Vec<Array2<f64>> = term
            .assignment
            .coords
            .iter()
            .map(|c| c.as_matrix())
            .collect();
        arm_with_displacement_reference(seed_coords.clone());
        term.penalized_quasi_laplace_criterion_with_cache(
            target.view(),
            &rho,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .expect("the criterion prices the arc cell");
        let obs = take();
        let iterates = take_iterates();
        let fired = obs.iter().filter(|o| o.fired).count();
        let sizes: Vec<usize> = term.atoms.iter().map(|a| a.basis_size()).collect();
        // The coordinate spread at exit: max pairwise arc distance per atom.
        let spreads: Vec<f64> = (0..term.k_atoms())
            .map(|atom| {
                let c = term.assignment.coords[atom].as_matrix();
                let mut max = 0.0_f64;
                for i in 0..c.nrows() {
                    for j in 0..c.nrows() {
                        max = max.max(shortest_arc(c[[i, 0]] - c[[j, 0]]).abs());
                    }
                }
                max
            })
            .collect();
        // Rows fly in round 1 on BOTH stable and unstable cells (measured max
        // row displacement 0.76-0.99 across the grid); the receipts that
        // classify the cell are the screen's firing and the exit spread.
        let ratio_lo = iterates
            .iter()
            .filter(|o| o.round == 1)
            .map(|o| o.ratio())
            .fold(f64::INFINITY, f64::min);
        let ratio_hi = iterates
            .iter()
            .filter(|o| o.round == 1)
            .map(|o| o.ratio())
            .fold(0.0, f64::max);
        let stable = sizes == vec![3usize; term.k_atoms()] && fired == 0;
        println!(
            "[narrow arc] {label} arc={arc:.5} centers=({center0:.2},{center1:.2}) \
             noise={noise:.3}: sizes={sizes:?} fired={fired}x spread=({:.3},{:.3}) \
             r1 ratio [{ratio_lo:.2e},{ratio_hi:.2e}] stable={stable}",
            spreads[0], spreads[1]
        );
        assert_eq!(
            stable, expect_stable,
            "the stability map at {label} arc={arc:.5} centers=({center0:.2},{center1:.2}) \
             noise={noise:.3}: measured sizes={sizes:?} fired={fired}x, expected \
             stable={expect_stable} — the walk's own attractor map"
        );
        if !stable {
            // The collapsed receipt: every REDUCED atom sits at the θ=0 point
            // (partial cells — one atom holds, its partner collapses — are
            // part of the map: sizes [3, 1]).
            let mut collapsed_any = false;
            for (atom, &spread_atom) in spreads.iter().enumerate() {
                if sizes[atom] < 3 {
                    collapsed_any = true;
                    assert!(
                        spread_atom < 1.0e-5,
                        "the collapsed cell's reduced atom {atom} must sit at the point \
                         (spread {spread_atom:.3e} < 1e-5) — the ALL-latents-at-zero \
                         collapse"
                    );
                }
            }
            assert!(
                collapsed_any,
                "the collapsed cell must reduce at least one atom — the rank \
                 reduction is the collapse's only production trace"
            );
            assert!(
                fired > 0,
                "the collapsed cell must have fired the screen — the rank reduction is \
                 the collapse's only production trace"
            );
        }
        if stable && label == "sync-at-0" && (arc - 0.125).abs() < 1.0e-12 {
            stable_state = Some((term, target, rho));
        }
    }
    // The noise-independence cell pair is inside the grid above; the receipt
    // is that the (0.30, 0.75) collapse at noise 0.002 matches 0.05 — the
    // falsification of the residual-curvature hypothesis this run began with.

    // ---------- PART 2: the guard on the stable narrow attractor ----------
    let Some((mut base, target, rho)) = stable_state else {
        panic!("the stable sync-at-0 ±1/8 cell must have converged — PART 2's fixture");
    };
    let k_atoms = base.k_atoms();
    let reference: Vec<Array2<f64>> = base
        .assignment
        .coords
        .iter()
        .map(|coords| coords.as_matrix())
        .collect();
    arm_with_displacement_reference(reference.clone());
    let control_verdict = base
        .apply_warm_start_basin_guard(
            target.view(),
            &rho,
            &reference,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .expect("the guard's probe round prices the stable narrow attractor");
    let iterates = take_iterates();
    let read = |atom: usize, iteration: usize| -> f64 {
        iterates
            .iter()
            .find(|o| o.round == 1 && o.iteration == iteration && o.atom_idx == atom)
            .map(|o| o.ratio())
            .unwrap_or(f64::NAN)
    };
    println!("[narrow arc] stable-attractor control verdict: {control_verdict:?}");
    let WarmStartSeedVerdict::Accepted { worst_drop, .. } = control_verdict else {
        panic!(
            "the CONTROL on the stable narrow attractor must be Accepted — the \
             fixed-point invariant on a genuinely narrow arc; got {control_verdict:?}"
        );
    };
    assert!(
        (worst_drop - 1.0).abs() < 1.0e-12,
        "the control's round is the fixed point: the withdrawal is exactly 1.0x \
         (got {worst_drop:.6}) — the invariant the interval and transfer classes \
         receipted, now on the narrow-arc attractor"
    );
    for atom in 0..k_atoms {
        let handed = read(atom, 0);
        let exit = read(atom, EXIT_ITERATION);
        assert!(
            handed > 0.0 && exit > 0.0,
            "the narrow-arc atom {atom} conditions positively at rest (handed \
             {handed:.3e}, exit {exit:.3e})"
        );
        assert!(
            (handed - exit).abs() < 1.0e-15 * handed,
            "the control's handed and exit reads agree (atom {atom}: {handed:.3e} vs \
             {exit:.3e})"
        );
        // The arc-attractor band: the transfer class's 3.6e-3 "natural" is the
        // same band, now understood as the ±0.12-arc attractor's own level.
        assert!(
            exit < 1.0e-2,
            "the narrow attractor's natural conditioning {exit:.3e} sits in the \
             arc-attractor band (measured 6.5e-4 / 2.5e-3; the transfer class's \
             3.6e-3 is the same band)"
        );
    }
    // The guard never widens: the control's Accept leaves the live term
    // byte-for-byte untouched (the clone contract).
    for atom in 0..k_atoms {
        let now = base.assignment.coords[atom].as_matrix();
        for row in 0..n {
            assert_eq!(
                now[[row, 0]].to_bits(),
                reference[atom][[row, 0]].to_bits(),
                "the control's ACCEPT path must not touch the live term (atom {atom}, \
                 row {row})"
            );
        }
    }

    // ---------- PART 3: the guard on the unstable arc's seed ----------
    let (mut unstable, unstable_target, unstable_rho) =
        two_atom_narrow_arc_fixture_with_centers_and_noise(0.125, 0.30, 0.75, 0.05);
    let unstable_reference: Vec<Array2<f64>> = unstable
        .assignment
        .coords
        .iter()
        .map(|coords| coords.as_matrix())
        .collect();
    arm_with_displacement_reference(unstable_reference.clone());
    let unstable_verdict = unstable
        .apply_warm_start_basin_guard(
            unstable_target.view(),
            &unstable_rho,
            &unstable_reference,
            None,
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        )
        .expect("the guard's probe round prices the unstable arc's seed");
    let unstable_iterates = take_iterates();
    println!("[narrow arc] unstable-seed guard verdict: {unstable_verdict:?}");
    let WarmStartSeedVerdict::Rejected {
        worst_drop,
        min_exit_ratio,
    } = unstable_verdict
    else {
        panic!(
            "the guard on the unstable arc's seed must REJECT — the probe's round 1 \
             is the collapsing walk (measured worst_drop 1.85e5x); got \
             {unstable_verdict:?}"
        );
    };
    assert!(
        worst_drop > SAE_MANIFOLD_WARM_START_BASIN_GUARD_DROP_FACTOR,
        "the unstable seed's withdrawal {worst_drop:.2}x must exceed the drop factor — \
         measured 1.85e5x, INSIDE AND BEYOND the interval hazard's disease band \
         (1.17e4-6.5e4) with a different mechanism: no basin exists, any entry \
         collapses"
    );
    assert!(
        min_exit_ratio < 1.0e-6,
        "the unstable seed's min exit conditioning {min_exit_ratio:.3e} lands in the \
         hazard class's exit band (measured 1.9e-8) — the drop classifier cannot \
         distinguish basin commitment from walk instability by the exit level alone"
    );
    for atom in 0..unstable.k_atoms() {
        let now = unstable.assignment.coords[atom].as_matrix();
        for row in 0..n {
            assert_eq!(
                now[[row, 0]].to_bits(),
                unstable_reference[atom][[row, 0]].to_bits(),
                "Reject restores the seed bitwise (atom {atom}, row {row}) — the \
                 revert contract; futile here (the cold walk collapses identically) \
                 but harmless"
            );
        }
    }
    let unstable_handed = (0..unstable.k_atoms())
        .map(|atom| {
            unstable_iterates
                .iter()
                .find(|o| o.round == 1 && o.iteration == 0 && o.atom_idx == atom)
                .map(|o| o.ratio())
                .unwrap_or(f64::NAN)
        })
        .collect::<Vec<f64>>();
    let unstable_exit = (0..unstable.k_atoms())
        .map(|atom| {
            unstable_iterates
                .iter()
                .find(|o| o.round == 1 && o.iteration == EXIT_ITERATION && o.atom_idx == atom)
                .map(|o| o.ratio())
                .unwrap_or(f64::NAN)
        })
        .collect::<Vec<f64>>();
    println!(
        "[narrow arc] unstable-seed handed {unstable_handed:?} -> worst drop \
         {worst_drop:.2}x, min exit {min_exit_ratio:.3e} (hazard band 1.17e4-6.5e4x)"
    );
    println!(
        "[narrow arc] unstable-seed per-atom exits {unstable_exit:?} — the \
         chaotic walk's exit conditioning per atom (the docstring's receipts)"
    );
}

/// #4611 — the ≈1.0000 terminal-coordinate identification, MEASURED 12-14:
/// the coordinate is the interval's CENTER, reached by a WHOLE-GRID collapse
/// of the plain descent — and the boundary pin is the REFERENCE, not the
/// terminal.
///
/// The 12-07 suppressed-arms probe measured a third terminal row-7
/// coordinate, |Δt| ≈ 1.0004–1.0009, and left its cause open; 12-08
/// sharpened it (the coordinate is the round-1 plain descent's landing
/// state, shared by both protocols' prefixes); 12-13 connected it to the
/// narrow-arc collapse (which parks latents at 0/1 — on that scaffold's
/// `Circle { period: 1.0 }`, where 0 and 1 are the SAME point) and
/// conjectured "the same scaffold mechanism at different doses". This probe
/// reads the ABSOLUTE coordinates against the interval's own bounds
/// ([LO, HI] = [−1, 1]) and decides it.
///
/// The mechanism law, traced in the production code first: the walk's
/// coordinate step retracts through the declared manifold
/// (`fit_drivers.rs::apply_coordinate_step_from_rows` →
/// `retract_flat_delta` → `LatentManifold::retract`), whose Interval arm is
/// `(t + ξ).clamp(lo, hi)` — a HARD clamp; `set_flat` projects every write
/// through the same clamp; `project_to_tangent` zeroes only the OUTWARD
/// component at a bound (inward motion off a bound is free). The amortized
/// encoder (`encode.rs`) solves the per-row problem on the free Euclidean
/// field — its optimum is NOT box-constrained. So a terminal coordinate at
/// a bound would mean an outward pull truncated by the clamp; an interior
/// terminal means the walk's own landing state.
///
/// MEASURED, this probe (all three arms deterministic, budget 60, the
/// suppressed arms with `arm_screen_suppression`):
///
/// 1. **The REFERENCE is the boundary pin.** The converged fixture pins
///    row 7's atom-B coordinate at `LO` to 6.4e-12 (−0.9999999999936, the
///    walk's own convergence tolerance approaching the active bound — 57405
///    ULP short of the clamp's exact −1.0) — the only row of either atom at
///    a bound (atom A's grid squeezed to |t| ≤ 0.063; atom B's rows 0–6
///    live in [−0.26, −0.17]). The ≈1.0000 displacement was bound-to-center
///    geometry all along: the reference's outlier row sat at the bound.
/// 2. **The encoder optima are interior** (atom A −0.374, atom B −0.219):
///    the free per-row optimum sits 0.781 INSIDE the box from the bound —
///    the 12-02 "row 7's encoder optimum sits 0.78 away" receipt, now
///    identified as the bound-to-interior gap. No seed is ever clamped.
/// 3. **The unscreened terminal is the CENTER, both atoms, ALL ROWS.** The
///    plain descent collapses the entire 8×2 latent grid to |t| ≤ 0.0075
///    (the ARD prior's ½αt² minimum) in round 1 (95–100% of row 7's trip),
///    the mixture amplitudes never die (½/½ at every row — the collapse is
///    NOT amplitude-mediated), the bounds never engage (the pull is
///    inward, off the reference's bound; the active-bound slot UNPINS),
///    the walk terminates early (16–17 calls, not 64) at the rank-deficient
///    full-width state, and the criterion prices it at 70.8–71.0 — 7× the
///    screened arm. Row 7's |Δt| closes to the last digit: atom B's
///    bound-to-center trip (0.99997) in QUADRATURE with atom A's small
///    drift (0.028/0.043) — sqrt(1 + drift²) = 1.000367/1.000913, the
///    12-07 receipts 1.0004–1.0009 exactly. Row 7 was the largest SYMPTOM
///    of the grid-wide collapse: its reference at the bound makes its trip
///    the interval's radius.
/// 4. **The screened walk's grid stays SPREAD.** With the screen's atom-B
///    reduction live (sizes [3, 2], the would-fire at call 3–4), the same
///    seeded walk lands a spread grid (row 7 at (−0.102, +0.256), interior,
///    atom-B displacement 1.256 — the displaced-basin class) at the ladder
///    receipt's value 10.529880715873, over the full 64-call protocol. The
///    reduction is the measured difference between spread and total
///    collapse — the screen-as-rescuer receipt (12-07) at the grid level.
///
/// The 12-13 conjecture is thereby REFINED, not merely confirmed: the
/// narrow-arc collapse (Circle, latents at 0 ≡ 1) and this collapse
/// (Interval, latents at 0) are the same MODE — the plain descent's
/// collapse-to-the-prior's-center — but on the Interval the terminal is
/// strictly interior (the clamp is not the mechanism), while on the Circle
/// the wrap identifies the center's neighborhood with the boundary print
/// 0/1. What the two scaffolds share is the ARD-center attractor of the
/// unsuppressed walk; what they differ in is whether a boundary exists to
/// pin the CONVERGED state — and here the converged state's own bound pin
/// is what the collapse destroys (the #4077 active-bound slot unpins
/// mid-walk).
#[test]
fn warm_start_terminal_coordinate_identification_1117() {
    use crate::manifold::tests_screen_probe_1117::{
        EXIT_ITERATION, arm_screen_suppression, arm_with_displacement_reference,
        screen_suppression_armed, take, take_displacements,
    };

    let (base, target, rho) = converged_two_atom_rank_deficient_state();
    let k_atoms = base.k_atoms();
    let n = base.n_obs();
    let reference: Vec<Array2<f64>> = base
        .assignment
        .coords
        .iter()
        .map(|coords| coords.as_matrix())
        .collect();
    let term_sizes = |term: &SaeManifoldTerm| -> Vec<usize> {
        term.atoms.iter().map(|atom| atom.basis_size()).collect()
    };
    let at_bound = |t: f64| (t - LO).abs() < 1.0e-12 || (t - HI).abs() < 1.0e-12;

    // (0a) the reference's ABSOLUTE coordinates, every row, both atoms: the
    // at-bound flag marks what the converged fit actually pinned — measured:
    // ONLY atom B's row 7 sits at a bound (the reference's own boundary pin,
    // the state the seeded walk then destroys).
    for atom in 0..k_atoms {
        let rows: Vec<String> = (0..n)
            .map(|row| {
                let t = reference[atom][[row, 0]];
                format!("{t:+.6}{}", if at_bound(t) { "*" } else { "" })
            })
            .collect();
        println!(
            "[terminal id] reference atom {atom} (width {}): [{}]  (* = bitwise at a bound)",
            base.atoms[atom].basis_size(),
            rows.join(", ")
        );
    }

    // (0b) the encoder's row-7 optimum, per atom: the free per-row solve's
    // coordinates, read against the box. This is the direction the seed
    // scales — if it points outside [LO, HI] the SEED itself is clamped.
    let encoder_state = base.clone();
    let amplitudes = encoder_state
        .fitted_assignment_amplitudes()
        .expect("the fitted assignment amplitudes resolve");
    let encodes = encoder_state
        .amortized_encode_target(target.view(), amplitudes.view())
        .expect("the amortized encoder prices the fixture target");
    assert!(encodes.converged[7]);
    for atom in 0..k_atoms {
        let enc = encodes.coords[atom][[7, 0]];
        let ref_t = reference[atom][[7, 0]];
        println!(
            "[terminal id] encoder row 7 atom {atom}: optimum {enc:+.9} (outside box: \
             {}), reference {ref_t:+.9}, signed gap {:+.9}",
            enc < LO || enc > HI,
            enc - ref_t
        );
    }

    // The seeding machinery, exactly as the suppressed-arms test computes it
    // (the seed write goes through `set_flat`, so the seed itself is clamped
    // into [LO, HI]).
    let seed_row7_scaled = |term: &mut SaeManifoldTerm, lambda: f64| {
        for atom in 0..term.k_atoms() {
            let d = term.atoms[atom].latent_dim();
            if d == 0 {
                continue;
            }
            let mut coords = term.assignment.coords[atom].as_matrix();
            for axis in 0..d {
                let delta = encodes.coords[atom][[7, axis]] - reference[atom][[7, axis]];
                coords[[7, axis]] = reference[atom][[7, axis]] + lambda * delta;
            }
            let flat = Array1::from_iter(coords.iter().copied());
            term.assignment.coords[atom].set_flat(flat.view());
        }
        term
            .refresh_basis_from_current_coords()
            .expect("the basis caches refresh at the scaled coords");
    };

    // One arm: seed → arm the recorder (with displacement reference) →
    // optionally arm the screen suppression → fit → drain. Returns the
    // terminal row-7 coordinates, per-atom displacement, call count, and
    // round-1 exit displacement per atom.
    let run_arm = |lambda: f64, budget: usize, suppress: bool| {
        let mut arm = base.clone();
        seed_row7_scaled(&mut arm, lambda);
        let seeded: Vec<f64> = (0..k_atoms)
            .map(|atom| arm.assignment.coords[atom].as_matrix()[[7, 0]])
            .collect();
        arm_with_displacement_reference(reference.clone());
        let _suppression = suppress.then(arm_screen_suppression);
        assert_eq!(
            screen_suppression_armed(),
            suppress,
            "the guard arms the switch iff requested"
        );
        let value = arm
            .penalized_quasi_laplace_criterion_with_cache(
                target.view(),
                &rho,
                None,
                budget,
                0.4,
                1.0e-8,
                1.0e-8,
            )
            .expect("the arm prices (the unscreened full-width basis never refuses)")
            .0;
        drop(_suppression);
        assert!(
            !screen_suppression_armed(),
            "dropping the guard clears the switch (also by unwind)"
        );
        let screen = take();
        let displacements = take_displacements();
        let calls = screen.iter().map(|o| o.call_index).max().unwrap_or(0);
        let terminal: Vec<f64> = (0..k_atoms)
            .map(|atom| arm.assignment.coords[atom].as_matrix()[[7, 0]])
            .collect();
        let per_atom_disp: Vec<f64> = (0..k_atoms)
            .map(|atom| (terminal[atom] - reference[atom][[7, 0]]).abs())
            .collect();
        let total_disp = per_atom_disp.iter().map(|d| d * d).sum::<f64>().sqrt();
        let round1_exit: Vec<f64> = (0..k_atoms)
            .map(|atom| {
                displacements
                    .iter()
                    .find(|o| {
                        o.round == 1
                            && o.iteration == EXIT_ITERATION
                            && o.atom_idx == atom
                            && o.row == 7
                    })
                    .map(|o| o.distance)
                    .unwrap_or(f64::NAN)
            })
            .collect();
        let mut max_other_drift = 0.0_f64;
        for atom in 0..k_atoms {
            let now = arm.assignment.coords[atom].as_matrix();
            for row in 0..n {
                if row == 7 {
                    continue;
                }
                let drift = (now[[row, 0]] - reference[atom][[row, 0]]).abs();
                max_other_drift = max_other_drift.max(drift);
            }
        }
        // The terminal mixture weights at row 7: if the walk kills atom B's
        // assignment mass there, the row-7 atom-B coordinate is orphaned by
        // the data and the ARD prior's Euclidean ½αt² energy owns it — its
        // minimum is the CENTER, the measured terminal.
        let terminal_amplitudes = arm
            .fitted_assignment_amplitudes()
            .expect("the terminal amplitudes resolve");
        println!(
            "[terminal id] λ={lambda:.4} budget {budget} {}: value {value:.6}, sizes \
             {:?}, seeded row 7 ({:+.6}, {:+.6}), terminal row 7 ({:+.9}, {:+.9}), \
             at-bound ({}, {}), per-atom |Δ| ({:.3e}, {:.3e}), total |Δt| {:.6e}, \
             round-1 exit ({:.3e}, {:.3e}), max other-row drift {max_other_drift:.2e}, \
             {calls} calls, terminal row-7 amplitudes ({:.6}, {:.6})",
            if suppress { "(unscreened)" } else { "(screened)  " },
            term_sizes(&arm),
            seeded[0],
            seeded[1],
            terminal[0],
            terminal[1],
            at_bound(terminal[0]),
            at_bound(terminal[1]),
            per_atom_disp[0],
            per_atom_disp[1],
            total_disp,
            round1_exit[0],
            round1_exit[1],
            terminal_amplitudes[[7, 0]],
            terminal_amplitudes[[7, 1]],
        );
        if lambda == 1.0 / 16.0 {
            for atom in 0..k_atoms {
                let rows: Vec<String> = (0..n)
                    .map(|row| {
                        let t = arm.assignment.coords[atom].as_matrix()[[row, 0]];
                        format!("{t:+.6}")
                    })
                    .collect();
                println!(
                    "[terminal id] terminal atom {atom} rows: [{}]",
                    rows.join(", ")
                );
            }
            let amp_rows: Vec<String> = (0..n)
                .map(|row| format!("({:.4}, {:.4})", terminal_amplitudes[[row, 0]], terminal_amplitudes[[row, 1]]))
                .collect();
            println!(
                "[terminal id] terminal amplitudes per row: [{}]",
                amp_rows.join(", ")
            );
        }
        let grid_spread = (0..k_atoms)
            .flat_map(|atom| (0..n).map(move |row| (atom, row)))
            .map(|(atom, row)| arm.assignment.coords[atom].as_matrix()[[row, 0]].abs())
            .fold(0.0_f64, f64::max);
        let amp_row7 = [terminal_amplitudes[[7, 0]], terminal_amplitudes[[7, 1]]];
        (
            terminal,
            per_atom_disp,
            calls,
            round1_exit,
            grid_spread,
            amp_row7,
        )
    };

    // (1) the SCREENED arm FIRST (no suppression has ever existed on this
    // thread): the displaced-basin class's terminal coordinate — the
    // ≈1.263 displacement, now in absolute terms.
    let (screened_terminal, screened_disp, screened_calls, screened_r1, screened_spread, screened_amp) =
        run_arm(1.0 / 16.0, 60, false);
    // (2) the UNSCREENED arms (the suppression guard, dropped per arm).
    let (low_terminal, low_disp, low_calls, low_r1, low_spread, low_amp) =
        run_arm(1.0 / 16.0, 60, true);
    let (full_terminal, full_disp, full_calls, full_r1, full_spread, full_amp) =
        run_arm(1.0, 60, true);

    // The identification verdict, printed from the same measurements the
    // pins below assert.
    let verdict = |label: &str, terminal: &[f64]| {
        let pins: Vec<&str> = terminal
            .iter()
            .map(|&t| {
                if (t - HI).abs() < 1.0e-12 {
                    "AT hi"
                } else if (t - LO).abs() < 1.0e-12 {
                    "AT lo"
                } else if (t - HI).abs() < 1.0e-6 || (t - LO).abs() < 1.0e-6 {
                    "near-bound"
                } else {
                    "interior"
                }
            })
            .collect();
        println!(
            "[terminal id] {label}: atom A {}, atom B {} — {}",
            pins[0],
            pins[1],
            if pins.iter().any(|p| p.starts_with("AT")) {
                "BOUNDARY PIN"
            } else if pins.iter().any(|p| *p == "near-bound") {
                "NEAR-BOUND"
            } else {
                "INTERIOR"
            }
        );
    };
    verdict("screened λ=1/16", &screened_terminal);
    verdict("unscreened λ=1/16", &low_terminal);
    verdict("unscreened λ=1", &full_terminal);

    // ---- the pins, from the run's receipts ----

    // (a) The REFERENCE is the boundary pin: row 7's atom-B coordinate sits
    // at LO to the convergence tolerance's approach (measured 6.4e-12
    // short — the walk converges TOWARD the active bound), the only
    // bound-pinned row of either atom.
    assert!(
        (reference[1][[7, 0]] - LO).abs() < 1.0e-10,
        "the converged reference pins row 7's atom-B coordinate at LO \
         (measured −0.9999999999936, 6.4e-12 short of the clamp's exact \
         −1.0) — the boundary pin is the REFERENCE, not the terminal"
    );
    for atom in 0..k_atoms {
        for row in 0..n {
            if atom == 1 && row == 7 {
                continue;
            }
            assert!(
                !at_bound(reference[atom][[row, 0]]),
                "reference atom {atom} row {row} is interior (only atom B's \
                 row 7 sits at a bound)"
            );
        }
    }

    // (b) The encoder's row-7 optima are interior; atom B's gap is the
    // 12-02 0.78 receipt — the bound-to-interior gap.
    for atom in 0..k_atoms {
        let enc = encodes.coords[atom][[7, 0]];
        assert!(
            enc > LO && enc < HI,
            "encoder row 7 atom {atom}: optimum {enc} is INSIDE the box"
        );
    }
    let enc_gap_b = encodes.coords[1][[7, 0]] - reference[1][[7, 0]];
    assert!(
        (0.70..0.90).contains(&enc_gap_b),
        "atom B's encoder gap {enc_gap_b:.6} is the 12-02 0.78 receipt — \
         the free per-row optimum sits INSIDE the box from the bound"
    );

    // (c) The SCREENED arm: the ladder receipt, the displaced-basin class,
    // and a SPREAD terminal grid.
    assert!(
        (60..=68).contains(&screened_calls),
        "the screened arm grinds the protocol (measured {screened_calls} calls)"
    );
    assert!(
        screened_disp[1] > 1.20 && screened_disp[1] < 1.30,
        "the screened arm's row-7 atom-B displacement {:.6} is the \
         displaced-basin class (measured 1.256)",
        screened_disp[1]
    );
    assert!(
        !at_bound(screened_terminal[0]) && !at_bound(screened_terminal[1]),
        "the screened terminal row 7 is interior (measured (−0.102, +0.256))"
    );
    assert!(
        screened_spread > 0.10,
        "the screened walk's terminal grid stays SPREAD (max |t| = \
         {screened_spread:.6}; measured 0.256) — the reduction blocks the \
         collapse"
    );
    assert!(
        (screened_r1[1] - low_r1[1]).abs() < 1.0e-12,
        "the screened and unscreened walks SHARE round 1 (the 12-07 \
         prefix-identity receipt, restated): row-7 atom-B round-1 exit \
         {:+.6e} on both",
        screened_r1[1]
    );
    for a in screened_amp {
        assert!(
            (0.49..0.51).contains(&a),
            "the screened arm's row-7 amplitudes stay at ½/½ (measured \
             {:.6})",
            a
        );
    }

    // (d) The UNSCREENED arms: the whole-grid collapse to the center.
    for (label, terminal, disp, calls, r1, spread, amp) in [
        (
            "λ=1/16",
            &low_terminal,
            &low_disp,
            low_calls,
            &low_r1,
            low_spread,
            &low_amp,
        ),
        (
            "λ=1",
            &full_terminal,
            &full_disp,
            full_calls,
            &full_r1,
            full_spread,
            &full_amp,
        ),
    ] {
        assert!(
            spread < 1.0e-2,
            "{label}: the unscreened walk's terminal grid collapses to the \
             center (max |t| = {spread:.6}; measured 0.0075) — the \
             whole-grid collapse, not a row-7 event"
        );
        assert!(
            terminal[0].abs() < 1.0e-2 && terminal[1].abs() < 1.0e-3,
            "{label}: row 7's terminal coordinates are the CENTER (measured \
             ({:.9}, {:.9})) — the 12-07 open question ANSWERED: interior, \
             not a boundary pin",
            terminal[0],
            terminal[1]
        );
        assert!(
            (terminal[0] - LO).abs() > 0.99
                && (terminal[0] - HI).abs() > 0.99
                && (terminal[1] - LO).abs() > 0.99
                && (terminal[1] - HI).abs() > 0.99,
            "{label}: the terminal row 7 is far from every bound — the \
             clamp is NOT the mechanism"
        );
        assert!(
            (disp[1] - 1.0).abs() < 5.0e-3,
            "{label}: row 7's atom-B displacement {:.6} is the \
             bound-to-center trip (measured 0.99997) — the ≈1.0000 \
             receipt identified as interval geometry",
            disp[1]
        );
        let total = (disp[0] * disp[0] + disp[1] * disp[1]).sqrt();
        assert!(
            (1.0002..1.0012).contains(&total),
            "{label}: the total |Δt| {total:.6} closes the 12-07 receipt — \
             atom B's trip in QUADRATURE with atom A's drift (measured \
             1.000367 / 1.000913 = sqrt(1 + drift²))",
        );
        assert!(
            disp[1] > disp[0] * 10.0,
            "{label}: atom B carries the displacement (measured {:.3e} vs \
             {:.3e})",
            disp[1],
            disp[0]
        );
        assert!(
            r1[1] > 0.95,
            "{label}: round 1 lands the center (measured exit displacement \
             {:.4e} of the {:.4e} trip)",
            r1[1],
            disp[1]
        );
        assert!(
            calls <= 20,
            "{label}: the walk terminates early at the degenerate state \
             (measured {calls} calls, not 64)"
        );
        for &a in amp {
            assert!(
                (0.49..0.51).contains(&a),
                "{label}: the row-7 amplitudes stay at ½/½ (measured \
                 {:.6}) — the collapse is NOT amplitude-mediated",
                a
            );
        }
    }
}

/// #4611 (12-15) — the collapse's CURVATURE DECOMPOSITION: which term's
/// degeneracy admits the ARD center. The 12-14 identification probe
/// (`warm_start_terminal_coordinate_identification_1117`) pinned the landing
/// state — the unscreened terminal is the interval's CENTER, reached by a
/// whole-grid collapse, interior, not amplitude-mediated — and left the
/// objective-level attribution one step short: "the probe measures the
/// landing, not the landscape's Hessian". This probe is that step.
///
/// The object measured is the coordinate block of the walk's own descent
/// scalar: `penalized_objective_total` (fit_drivers.rs: the Armijo lane
/// descends exactly this), finite-differenced over the 16 latent-coordinate
/// slots (2 atoms × 8 rows, one axis each) with the decoders, logits and
/// amplitudes FROZEN at the state — the block-frozen landscape the
/// coordinate sweep acts on. The decomposition is exact by construction,
/// not fitted: `loss_scaled` exposes the components, so the data-fit
/// channel and the ARD channel are differenced SEPARATELY, and the ARD
/// channel's analytic form is known (the Interval's axis is non-periodic,
/// so `V(t) = ½αt²` with `α = e^{log_ard}` — constant curvature `α`, zero
/// cross terms). The sparsity, smoothness, and gate channels are
/// coordinate-constant on this fixture (logits, decoders, decoders,
/// decoders), so `d(total)/dt = d(data)/dt + d(ard)/dt` exactly — a law
/// the probe verifies rather than trusts.
///
/// Stencil discipline: central differences at interior slots; at a slot
/// within one step of a bound the minus arm would be clamped away by
/// `set_flat`'s projection (`LatentManifold::Interval::project_point` is a
/// hard clamp), so those slots take one-sided second-order stencils
/// INWARD. The reference's row-7 atom-B slot (the boundary pin) is the one
/// place this fires; its one-sided gradient is the active-bound KKT read —
/// the force balance `g_data + α·t ≤ 0` that the clamp is holding.
///
/// Three states, one decomposition each: the REFERENCE (the converged
/// fixture, row 7's atom-B coordinate pinned at `LO`), the UNSCREENED
/// terminal (the collapsed grid, all |t| ≤ 0.0075), and the SCREENED
/// terminal (the spread grid the reduction's basin-selection lands).
///
/// The open question this probe answered (measured, this run): at the
/// collapsed terminal the per-row data pull does NOT vanish and the data
/// curvature does NOT degenerate — the 12-14 conjecture ("as the grid
/// merges, the per-row data-pull degenerates and the prior's center is
/// the only attractor that survives") is REFUTED at the curvature level
/// and replaced by the PRODUCT GAUGE:
///
/// 1. **The collapsed terminal's coordinate block is steep and
///    stationary.** Data-block eigenvalues [956 … 1.66e5] (the reference
///    sits at [2.7 … 425]) — the data curvature at the merged grid is at
///    its MAXIMUM, 1.9e4× the prior's α = 0.0498. The prior owns NOTHING
///    there. ‖g_total‖∞ = 8.9e-4 with curvature ~1e3: the walk's early
///    termination (17 calls) is NOT a coordinate-block event — the
///    degeneracy that stops the walk lives in the JOINT system's decoder
///    block (the merged grid makes the atom-B design rank-1, exactly the
///    12-07 Gram-ratio 1e-12 receipt).
/// 2. **The collapse is a gauge slide, not a prior victory.** The decode
///    is `Σ_k a_k B_k[0,:] + a_k B_k[1,:]·t + O(t²)`; the row-VARYING
///    part the data pins is the PRODUCT `B[1,:]·t`, invariant under
///    `(t, B[1,:]) → (t/λ, λB[1,:])`. Measured: the atom-B decoder's
///    linear row inflates 14.5× (‖B[1,:]‖ 56.06 → 812.05; atom A
///    3.98 → 62.40), the grid collapses ~35× (spread 0.26 → 0.0075),
///    and the data fit is preserved to 1.24e-10 — five orders BELOW the
///    converged reference's 1.195e-5. The ARD prior `½αt²` is the
///    slide's VALUE-level driver (it strictly decreases along the
///    orbit); the #2822 planted smoothness nulls are the decoder's
///    penalty-free inflation lanes; the quadratic term `B[2]·t²` and
///    the two-atom sharing are why the orbit is only approximate (the
///    invariant is the DECODE, not any single factor product — the
///    variation is redistributed across atoms and basis orders).
/// 3. **The screened terminal is the only prior-dominated state.** Its
///    per-row weak curvature λ⁻ ≈ 1.4e-3–3.3e-3 is 15–37× BELOW α — the
///    one place in the experiment where the ARD prior owns a direction
///    of the coordinate landscape, and it is stationary there (‖g_total‖
///    ≈ 1e-7 on atom B) — the #4622 weakly-data-supported null's home
///    turf, now with the curvature ratio that defines "weakly
///    supported": data curvature / prior curvature ≈ 0.03. The screen
///    does not PREVENT the slide — the screened terminal's decoder rows
///    are themselves partially inflated ([142.28, 222.30] vs the
///    reference's [3.98, 56.06]) — it halts it partway, where the
///    reduced basis's residual data curvature hands the weak direction
///    to the prior.
/// 4. **The reference's pin, quantified.** At the bound slot the data
///    pulls OUT with 6.35e-2, the prior pulls IN with α·|t| = 4.98e-2 —
///    a 1.28× contest, not a domination — and the KKT multiplier
///    (g_total = 1.37e-2) puts the unconstrained axis optimum 4.2e-5
///    BELOW `LO`: the clamp truncates a 4e-5 excursion. Every other
///    slot is stationary to ≤ 4.8e-6. (This also sharpens the 12-14
///    finding 8: the encoder's −0.219 optimum is a DIFFERENT basin of
///    the same non-convex per-row quartic — the local basin's optimum is
///    4e-5 outside the box, so the 0.78 "gap" was an inter-basin
///    distance.)
/// 5. **The analytic receipts.** The ARD channel's FD Hessian is exactly
///    α·I (deviation 4.9e-8, off-diagonal 2.2e-8); the landscape law
///    `d(total)/dt = d(data)/dt + d(ard)/dt` holds to 1.6e-11 (gradient)
///    and 4.0e-7 (Hessian); the frozen-decoder coordinate landscape is
///    per-row to 5.4e-12 (cross-row entries vanish) — the sparsity,
///    smoothness, and gate channels are coordinate-constant, exactly as
///    constructed.
#[test]
fn warm_start_collapse_curvature_decomposition_1117() {
    use crate::manifold::tests_screen_probe_1117::{
        arm_screen_suppression, arm_with_displacement_reference, take, take_displacements,
    };

    let (base, target, rho) = converged_two_atom_rank_deficient_state();
    let k_atoms = base.k_atoms();
    let n = base.n_obs();
    let alpha = rho.log_ard[0][0].exp();
    let eps = 1.0e-4_f64;
    let reference: Vec<Array2<f64>> = base
        .assignment
        .coords
        .iter()
        .map(|coords| coords.as_matrix())
        .collect();

    // The seeding machinery, exactly as the 12-14 identification probe
    // computes it: the encoder's row-7 optimum scaled onto the reference.
    let encoder_state = base.clone();
    let amplitudes = encoder_state
        .fitted_assignment_amplitudes()
        .expect("the fitted assignment amplitudes resolve");
    let encodes = encoder_state
        .amortized_encode_target(target.view(), amplitudes.view())
        .expect("the amortized encoder prices the fixture target");

    // One arm: seed row 7 at λ, run the walk (screened control or with the
    // screen suppressed), return the term at its terminal.
    let run_arm = |lambda: f64, suppress: bool| -> SaeManifoldTerm {
        let mut arm = base.clone();
        for atom in 0..k_atoms {
            let d = arm.atoms[atom].latent_dim();
            if d == 0 {
                continue;
            }
            let mut coords = arm.assignment.coords[atom].as_matrix();
            for axis in 0..d {
                let delta = encodes.coords[atom][[7, axis]] - reference[atom][[7, axis]];
                coords[[7, axis]] = reference[atom][[7, axis]] + lambda * delta;
            }
            let flat = Array1::from_iter(coords.iter().copied());
            arm.assignment.coords[atom].set_flat(flat.view());
        }
        arm.refresh_basis_from_current_coords()
            .expect("the basis caches refresh at the seeded coords");
        arm_with_displacement_reference(reference.clone());
        let suppression = suppress.then(arm_screen_suppression);
        let value = arm
            .penalized_quasi_laplace_criterion_with_cache(
                target.view(),
                &rho,
                None,
                60,
                0.4,
                1.0e-8,
                1.0e-8,
            )
            .expect("the arm prices (the unscreened full-width basis never refuses)")
            .0;
        drop(suppression);
        let screen = take();
        let displacements = take_displacements();
        let calls = screen.iter().map(|o| o.call_index).max().unwrap_or(0);
        let spread = (0..k_atoms)
            .flat_map(|atom| (0..n).map(move |row| (atom, row)))
            .map(|(atom, row)| arm.assignment.coords[atom].as_matrix()[[row, 0]].abs())
            .fold(0.0_f64, f64::max);
        println!(
            "[collapse fd] arm λ={lambda:.4} {}: criterion {value:.6}, {calls} screen calls, \
             terminal grid spread {spread:.6}, row 7 ({:+.6}, {:+.6}), {} displacement reads",
            if suppress { "(unscreened)" } else { "(screened)  " },
            arm.assignment.coords[0].as_matrix()[[7, 0]],
            arm.assignment.coords[1].as_matrix()[[7, 0]],
            displacements.len()
        );
        arm
    };

    // The screened control FIRST (no suppression has ever existed on this
    // thread), then the unscreened collapse — the 12-14 arm order.
    let screened = run_arm(1.0 / 16.0, false);
    let unscreened = run_arm(1.0 / 16.0, true);

    // ── The finite-difference decomposition of one state's coordinate
    // block ────────────────────────────────────────────────────────────
    let slots: Vec<(usize, usize)> = (0..k_atoms)
        .flat_map(|atom| (0..n).map(move |row| (atom, row)))
        .collect();
    let q = slots.len();
    let flat_index = |atom: usize, row: usize| atom * n + row;

    struct CollapseFd {
        f0: [f64; 3],
        g_data: Array1<f64>,
        g_total: Array1<f64>,
        decoder_row_norms: Vec<f64>,
        row_blocks: Vec<(f64, f64)>,
        worst_grad_law: f64,
        worst_hess_law: f64,
        worst_ard_diag: f64,
        worst_ard_off: f64,
        worst_cross_row: f64,
        mean_curv_b: f64,
        data_evals: Array1<f64>,
    }

    let decompose = |label: &str, state: &SaeManifoldTerm| -> CollapseFd {
        let original: Vec<Array2<f64>> = state
            .assignment
            .coords
            .iter()
            .map(|coords| coords.as_matrix())
            .collect();
        // The probe clone: `SaeManifoldTerm::clone` resets the transient
        // per-assembly gates, so reinstall the state's own frozen gates (the
        // tests_collapse_prevention.rs finite-difference discipline).
        let mut probe = state.clone();
        probe.decoder_repulsion_gate = state.decoder_repulsion_gate.clone();
        probe.barrier_coactivation_gate = state.barrier_coactivation_gate.clone();
        probe.amplitude_barrier_gate = state.amplitude_barrier_gate;
        probe.decoder_incoherence_gate = state.decoder_incoherence_gate.clone();

        // Evaluate (data_fit, ard, total) at the original coordinates plus
        // the listed per-slot deltas, restoring nothing (every read rewrites
        // the full coordinate matrices from `original`).
        let read_at = |probe: &mut SaeManifoldTerm,
                       perturb: &[(usize, usize, f64)]|
         -> [f64; 3] {
            let mut applied: Vec<Array2<f64>> = original.clone();
            for &(atom, row, delta) in perturb {
                applied[atom][[row, 0]] += delta;
            }
            for atom in 0..applied.len() {
                let flat = Array1::from_iter(applied[atom].iter().copied());
                probe.assignment.coords[atom].set_flat(flat.view());
            }
            probe
                .refresh_basis_from_current_coords()
                .expect("the FD basis refresh resolves");
            let loss = probe
                .loss_scaled(target.view(), &rho, 1.0)
                .expect("the loss prices the FD point");
            let total = probe
                .penalized_objective_total(target.view(), &rho, None, 1.0)
                .expect("the objective prices the FD point");
            [loss.data_fit, loss.ard, total]
        };

        // The stencil direction per slot: 0.0 = central; ±1.0 = one-sided
        // INWARD at a bound (`set_flat` clamps, so a central minus arm that
        // leaves the box would silently read a truncated stencil).
        let direction: Vec<f64> = slots
            .iter()
            .map(|&(atom, row)| {
                let t = original[atom][[row, 0]];
                if t - LO < 2.0 * eps {
                    1.0
                } else if HI - t < 2.0 * eps {
                    -1.0
                } else {
                    0.0
                }
            })
            .collect();

        let mut g_data = Array1::<f64>::zeros(q);
        let mut g_ard = Array1::<f64>::zeros(q);
        let mut g_total = Array1::<f64>::zeros(q);
        let mut h_data = Array2::<f64>::zeros((q, q));
        let mut h_ard = Array2::<f64>::zeros((q, q));
        let mut h_total = Array2::<f64>::zeros((q, q));

        let f0 = read_at(&mut probe, &[]);

        // Gradients and diagonals. At a one-sided slot `near` is f(t+s·ε)
        // and `far` is f(t+2s·ε); at a central slot they are f(t±ε).
        for (i, &(atom, row)) in slots.iter().enumerate() {
            let s = direction[i];
            let (near, far) = if s == 0.0 {
                (
                    read_at(&mut probe, &[(atom, row, eps)]),
                    read_at(&mut probe, &[(atom, row, -eps)]),
                )
            } else {
                (
                    read_at(&mut probe, &[(atom, row, s * eps)]),
                    read_at(&mut probe, &[(atom, row, 2.0 * s * eps)]),
                )
            };
            let comps = [
                (&mut g_data, &mut h_data),
                (&mut g_ard, &mut h_ard),
                (&mut g_total, &mut h_total),
            ];
            for (ci, (g, h)) in comps.into_iter().enumerate() {
                if s == 0.0 {
                    g[i] = (near[ci] - far[ci]) / (2.0 * eps);
                    h[[i, i]] = (near[ci] - 2.0 * f0[ci] + far[ci]) / (eps * eps);
                } else {
                    g[i] = (-3.0 * f0[ci] + 4.0 * near[ci] - far[ci]) / (2.0 * s * eps);
                    h[[i, i]] = (f0[ci] - 2.0 * near[ci] + far[ci]) / (eps * eps);
                }
            }
        }

        // Off-diagonals: the 4-point stencil at central-central pairs; a
        // forward difference in the one-sided slot(s) otherwise (f(0) is a
        // true zero offset there, not −ε).
        for i in 0..q {
            for j in (i + 1)..q {
                let (ai, ri) = slots[i];
                let (aj, rj) = slots[j];
                let (si, sj) = (direction[i], direction[j]);
                let i_off: [f64; 2] = if si == 0.0 { [eps, -eps] } else { [si * eps, 0.0] };
                let j_off: [f64; 2] = if sj == 0.0 { [eps, -eps] } else { [sj * eps, 0.0] };
                let hi = if si == 0.0 { 2.0 * eps } else { si * eps };
                let hj = if sj == 0.0 { 2.0 * eps } else { sj * eps };
                let f11 = read_at(&mut probe, &[(ai, ri, i_off[0]), (aj, rj, j_off[0])]);
                let f10 = read_at(&mut probe, &[(ai, ri, i_off[0]), (aj, rj, j_off[1])]);
                let f01 = read_at(&mut probe, &[(ai, ri, i_off[1]), (aj, rj, j_off[0])]);
                let f00 = read_at(&mut probe, &[(ai, ri, i_off[1]), (aj, rj, j_off[1])]);
                let blocks = [&mut h_data, &mut h_ard, &mut h_total];
                for (ci, h) in blocks.into_iter().enumerate() {
                    let v = (f11[ci] - f10[ci] - f01[ci] + f00[ci]) / (hi * hj);
                    h[[i, j]] = v;
                    h[[j, i]] = v;
                }
            }
        }

        // (a) the coordinate-landscape law: total − (data + ard) is
        // coordinate-constant, so its gradient and Hessian vanish at FD
        // precision.
        let mut worst_grad_law = 0.0_f64;
        let mut worst_hess_law = 0.0_f64;
        for i in 0..q {
            worst_grad_law = worst_grad_law.max((g_total[i] - g_data[i] - g_ard[i]).abs());
            for j in 0..q {
                worst_hess_law =
                    worst_hess_law.max((h_total[[i, j]] - h_data[[i, j]] - h_ard[[i, j]]).abs());
            }
        }

        // (b) the ARD block: exactly α on the diagonal, zero off it.
        let mut worst_ard_diag = 0.0_f64;
        let mut worst_ard_off = 0.0_f64;
        for i in 0..q {
            worst_ard_diag = worst_ard_diag.max((h_ard[[i, i]] - alpha).abs());
            for j in 0..q {
                if i != j {
                    worst_ard_off = worst_ard_off.max(h_ard[[i, j]].abs());
                }
            }
        }

        // (c) the data block's structure: cross-row entries (the per-row
        // independence of the frozen-decoder coordinate landscape) and the
        // per-row 2×2 spectra.
        let mut worst_cross_row = 0.0_f64;
        for i in 0..q {
            for j in 0..q {
                if slots[i].1 != slots[j].1 {
                    worst_cross_row = worst_cross_row.max(h_data[[i, j]].abs());
                }
            }
        }
        let row_blocks: Vec<(f64, f64)> = (0..n)
            .map(|row| {
                let a = h_data[[flat_index(0, row), flat_index(0, row)]];
                let b = h_data[[flat_index(1, row), flat_index(1, row)]];
                let c = h_data[[flat_index(0, row), flat_index(1, row)]];
                let half = 0.5 * (a + b);
                let disc = ((0.5 * (a - b)).powi(2) + c * c).sqrt();
                (half - disc, half + disc)
            })
            .collect();

        // The atom-B mean direction (the merge direction the collapse
        // travels along) and the full data-block spectrum.
        let ones_b: Array1<f64> = Array1::from_iter((0..q).map(|i| {
            if slots[i].0 == 1 {
                1.0 / (n as f64).sqrt()
            } else {
                0.0
            }
        }));
        let mean_curv_b = ones_b.dot(&h_data.dot(&ones_b));
        let mut h_data_sym = h_data.clone();
        for i in 0..q {
            for j in 0..i {
                let v = 0.5 * (h_data_sym[[i, j]] + h_data_sym[[j, i]]);
                h_data_sym[[i, j]] = v;
                h_data_sym[[j, i]] = v;
            }
        }
        let (data_evals, data_evecs) = h_data_sym
            .eigh(Side::Lower)
            .expect("the data Hessian eigendecomposes");
        // The most-negative eigenvector's atom-B row profile: the
        // degenerate direction's shape, read per slot.
        let worst_vec = data_evecs.column(0).to_owned();

        // ── prints ─────────────────────────────────────────────────────
        // The decoder rows coupled to the linear basis function (row 1 of
        // the patch basis `[1, t, t²]`) — the inflation lane of the
        // product gauge. On the screened terminal atom B's basis is the
        // REDUCED frame, so its row norm is not frame-comparable with the
        // unreduced states.
        let decoder_row_norms: Vec<f64> = (0..state.atoms.len())
            .map(|atom| {
                let decoder = state.atoms[atom].decoder_coefficients();
                decoder
                    .row(1)
                    .iter()
                    .map(|v| v * v)
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();
        println!(
            "[collapse fd] {label}: f0 (data, ard, total) = ({:.3e}, {:.3e}, {:.3e}); \
             α = {alpha:.9}; decoder linear-row norms {:?}",
            f0[0],
            f0[1],
            f0[2],
            decoder_row_norms
        );
        for i in 0..q {
            let (atom, row) = slots[i];
            println!(
                "[collapse fd] {label} slot (atom {atom}, row {row}): t {:+.6}{}, \
                 g_data {:+.6e}, g_ard {:+.6e}, g_total {:+.6e}, h_data {:+.6e}, \
                 h_ard {:+.6e}",
                original[atom][[row, 0]],
                if direction[i] != 0.0 { " (one-sided)" } else { "" },
                g_data[i],
                g_ard[i],
                g_total[i],
                h_data[[i, i]],
                h_ard[[i, i]]
            );
        }
        for row in 0..n {
            println!(
                "[collapse fd] {label} row-block {row}: data eigenvalues \
                 ({:+.6e}, {:+.6e})",
                row_blocks[row].0, row_blocks[row].1
            );
        }
        println!(
            "[collapse fd] {label}: landscape-law residuals (grad {worst_grad_law:.2e}, \
             hess {worst_hess_law:.2e}); ARD block (diag−α {worst_ard_diag:.2e}, off \
             {worst_ard_off:.2e}); cross-row max {worst_cross_row:.2e}; atom-B \
             mean-direction data curvature {mean_curv_b:+.6e}"
        );
        let evals_str: Vec<String> = data_evals.iter().map(|v| format!("{v:+.3e}")).collect();
        println!("[collapse fd] {label}: data spectrum (ascending): [{}]", evals_str.join(", "));
        let vec_str: Vec<String> = (0..q)
            .map(|i| format!("{:+.3}", worst_vec[i]))
            .collect();
        println!(
            "[collapse fd] {label}: most-negative eigenvector (atom-major, rows 0-7 per atom): \
             [{}]",
            vec_str.join(", ")
        );

        CollapseFd {
            f0,
            g_data,
            g_total,
            decoder_row_norms,
            row_blocks,
            worst_grad_law,
            worst_hess_law,
            worst_ard_diag,
            worst_ard_off,
            worst_cross_row,
            mean_curv_b,
            data_evals,
        }
    };

    let reference_fd = decompose("reference", &base);
    let unscreened_fd = decompose("unscreened terminal", &unscreened);
    let screened_fd = decompose("screened terminal", &screened);

    // The state-comparison summary: the decomposition's verdict table.
    for (label, fd) in [
        ("reference", &reference_fd),
        ("unscreened terminal", &unscreened_fd),
        ("screened terminal", &screened_fd),
    ] {
        let g_data_inf = fd.g_data.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
        let g_total_inf = fd.g_total.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
        let data_min = fd.data_evals[0];
        let data_max = fd.data_evals[q - 1];
        let min_block = fd
            .row_blocks
            .iter()
            .map(|block| block.0)
            .fold(f64::INFINITY, f64::min);
        let hess_law = fd.worst_hess_law;
        println!(
            "[collapse fd] SUMMARY {label}: ‖g_data‖∞ {g_data_inf:.4e}, ‖g_total‖∞ \
             {g_total_inf:.4e}, data λ_min {data_min:.4e}, data λ_max {data_max:.4e}, \
             min per-row block λ⁻ {min_block:.4e}, atom-B mean-direction curvature \
             {:+.4e}, hess-law residual {hess_law:.2e}",
            fd.mean_curv_b
        );
    }

    // ── pins (measured this session; the receipts are in the docstring) ─
    assert_eq!(q, 16, "the fixture's coordinate block is 2 atoms × 8 rows");

    // (0) the analytic receipts, at FD-noise level.
    for fd in [&reference_fd, &unscreened_fd, &screened_fd] {
        assert!(
            fd.worst_ard_diag < 1.0e-6,
            "the ARD channel's FD diagonal must be α (measured deviation {})",
            fd.worst_ard_diag
        );
        assert!(
            fd.worst_ard_off < 1.0e-6,
            "the ARD channel's FD off-diagonal must vanish (measured {})",
            fd.worst_ard_off
        );
        assert!(
            fd.worst_grad_law < 1.0e-9,
            "the coordinate-landscape law d(total)/dt = d(data)/dt + d(ard)/dt must hold \
             (measured deviation {})",
            fd.worst_grad_law
        );
        assert!(
            fd.worst_hess_law < 1.0e-5,
            "the Hessian form of the landscape law must hold (measured {})",
            fd.worst_hess_law
        );
        assert!(
            fd.worst_cross_row < 1.0e-8,
            "the frozen-decoder coordinate landscape is per-row: cross-row data curvature \
             must vanish (measured {})",
            fd.worst_cross_row
        );
    }

    // (1) the reference's pin: the force balance at the active bound.
    let pin_slot = flat_index(1, 7);
    assert!(
        (0.05..0.08).contains(&reference_fd.g_data[pin_slot]),
        "the pin's data pull points OUT of the box (measured {})",
        reference_fd.g_data[pin_slot]
    );
    assert!(
        (0.008..0.02).contains(&reference_fd.g_total[pin_slot]),
        "the pin's KKT multiplier g_total > 0 — the clamp truncates a real outward pull \
         (measured {})",
        reference_fd.g_total[pin_slot]
    );
    let interior_max = (0..q)
        .filter(|&i| i != pin_slot)
        .map(|i| reference_fd.g_total[i].abs())
        .fold(0.0_f64, f64::max);
    assert!(
        interior_max < 1.0e-4,
        "every interior slot of the reference is stationary (measured max {})",
        interior_max
    );
    let reference_weak = reference_fd
        .row_blocks
        .iter()
        .map(|block| block.0)
        .fold(f64::INFINITY, f64::min);
    assert!(
        reference_weak > 2.0,
        "the reference's row-block weak directions are data-dominated, ≫ α (measured {})",
        reference_weak
    );

    // (2) THE INVERSION: the collapsed terminal's coordinate block is steep
    //     and stationary — the prior owns nothing there.
    assert!(
        unscreened_fd.data_evals[0] > 100.0,
        "the collapsed terminal's data λ_min dwarfs α = {alpha} (measured {})",
        unscreened_fd.data_evals[0]
    );
    assert!(
        unscreened_fd.data_evals[0] > 50.0 * reference_fd.data_evals[0],
        "the collapse INFLATES the coordinate-block data curvature (measured {} vs the \
         reference's {})",
        unscreened_fd.data_evals[0],
        reference_fd.data_evals[0]
    );
    let terminal_grad = unscreened_fd
        .g_total
        .iter()
        .fold(0.0_f64, |m, &v| m.max(v.abs()));
    assert!(
        terminal_grad < 1.0e-2,
        "the collapsed terminal is coordinate-block stationary — the walk's early stop is \
         NOT a coordinate-block event (measured ‖g_total‖∞ {})",
        terminal_grad
    );

    // (3) the product gauge: the decoder's linear row inflates as the grid
    //     collapses, and the data fit is preserved.
    assert!(
        unscreened_fd.decoder_row_norms[1] > 10.0 * reference_fd.decoder_row_norms[1],
        "the atom-B decoder's linear row inflates with the collapse (measured {} vs the \
         reference's {})",
        unscreened_fd.decoder_row_norms[1],
        reference_fd.decoder_row_norms[1]
    );
    assert!(
        unscreened_fd.f0[0] < reference_fd.f0[0],
        "the gauge slide preserves the data fit exactly (measured {} vs the reference's {})",
        unscreened_fd.f0[0],
        reference_fd.f0[0]
    );
    assert!(
        unscreened_fd.f0[0] < 1.0e-5,
        "the collapsed terminal reconstructs the target to < 1e-5 (measured {})",
        unscreened_fd.f0[0]
    );
    assert!(
        unscreened_fd.mean_curv_b > 100.0 * reference_fd.mean_curv_b,
        "the atom-B mean (merge) direction's data curvature inflates with the collapse \
         (measured {} vs the reference's {})",
        unscreened_fd.mean_curv_b,
        reference_fd.mean_curv_b
    );

    // (4) the screened terminal: the only prior-dominated direction.
    let screened_weak = screened_fd
        .row_blocks
        .iter()
        .map(|block| block.0)
        .fold(f64::INFINITY, f64::min);
    assert!(
        (1.0e-4..alpha / 10.0).contains(&screened_weak),
        "the screened terminal's row-block weak direction is the experiment's only \
         prior-dominated direction: below α/10 and above zero (measured {} vs α = {alpha})",
        screened_weak
    );
    assert!(
        screened_fd.f0[0] > 0.05,
        "the screened (spread) state pays for its spread in data fit (measured {})",
        screened_fd.f0[0]
    );
    let screened_b_grad = (0..n)
        .map(|row| screened_fd.g_total[flat_index(1, row)].abs())
        .fold(0.0_f64, f64::max);
    assert!(
        screened_b_grad < 1.0e-5,
        "the screened terminal is stationary on its prior-dominated atom-B block \
         (measured {})",
        screened_b_grad
    );
}
