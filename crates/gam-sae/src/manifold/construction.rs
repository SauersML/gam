use super::*;
// #2598 — `construction_quasi_laplace.rs` interpolates the refusal markers into
// its ρ-local refusals instead of restating them, so the classifier and the
// producer cannot disagree about the phrase again.
use super::fit_drivers::GaugeOrbitDescent;
use super::outer_objective::ProbeRefusalKind;
use crate::identifiability::{
    FrameColumnLayout, OutputBlockRootAccumulator, ResidualGaugeCurvature,
    TriangularRootAccumulator,
};
use gam_linalg::faer_ndarray::FaerEigh;

/// #4611 — the walk-level verdict of
/// [`SaeManifoldTerm::apply_warm_start_basin_guard`]: the decision a
/// production drive's warm start now carries after its per-row SSE guard.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum WarmStartSeedVerdict {
    /// The probe round ran and no screen-actionable atom's data-Gram
    /// conditioning collapsed within it: the criterion proceeds from the
    /// seeded state exactly as it did before the guard existed (the probe
    /// ran on a clone; the live term is byte-for-byte untouched).
    Accepted {
        /// The worst (largest) per-atom handed→exit drop factor — healthy
        /// arms HEAL or move mildly (measured ≤ 3.4× on the fixture class;
        /// the unseeded control is exactly 1.0×).
        worst_drop: f64,
        /// The minimum round-1 exit `λ_min/λ_max` over the guarded atoms.
        min_exit_ratio: f64,
    },
    /// The probe round ran and at least one atom's data-Gram conditioning
    /// collapsed within it by more than the guard's drop factor — the
    /// data-mass WITHDRAWAL that commits the walk to the #1117 screen's
    /// contraction basin. The seed is REVERTED (every row, every atom,
    /// bitwise) and the criterion proceeds from the pre-warm state — the
    /// same path a warm start that certified zero usable rows has always
    /// taken.
    Rejected {
        /// The worst (largest) per-atom handed→exit drop factor.
        worst_drop: f64,
        /// The minimum round-1 exit `λ_min/λ_max` over the guarded atoms.
        min_exit_ratio: f64,
    },
    /// The guard did not run, and the seed stands with today's semantics:
    /// the evaluation routes to the streaming/matrix-free lane (the guard's
    /// receipts are direct-route), no atom is in the screen's action class,
    /// or the probe round itself refused — the criterion's own initial fit
    /// is the same call on the same pre-state, so its refusal is not silent
    /// and not the guard's to launder.
    Unguarded,
}

/// #2822 — a term's tier-0 fit frame: the shared column mean μ and the per-column scale σ.
///
/// A native fit runs on `(Z − μ)/σ` with decoders `B/σ`, installs this frame on the term it returns,
/// and every reconstruction lifts back as `σ ⊙ x̂ + μ`. This type owns all three maps, so the native
/// entry, the certify entry and the external certify route apply one frame instead of each carrying
/// its own copy. With neither a mean nor a scale, every map is the identity.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct SaeTier0Frame {
    pub(crate) mean: Option<Array1<f64>>,
    pub(crate) scale: Option<Array1<f64>>,
}

impl SaeTier0Frame {
    /// The raw target into the fit frame, in place: `z ← (z − μ)/σ`.
    pub(crate) fn map_target_into_fit_frame(&self, target: &mut Array2<f64>) {
        if let Some(mean) = self.mean.as_ref() {
            for mut row in target.rows_mut() {
                row -= mean;
            }
        }
        if let Some(scale) = self.scale.as_ref() {
            for mut row in target.rows_mut() {
                row /= scale;
            }
        }
    }

    /// A raw-units decoder into the fit frame, in place: `B[:, c] ← B[:, c] / σ_c`.
    pub(crate) fn map_decoder_into_fit_frame(&self, mut decoder: ndarray::ArrayViewMut2<'_, f64>) {
        if let Some(scale) = self.scale.as_ref() {
            for (col_idx, s) in scale.iter().enumerate() {
                for coeff in decoder.column_mut(col_idx).iter_mut() {
                    *coeff /= *s;
                }
            }
        }
    }

    /// A fit-frame reconstruction back to raw-target space, in place: `x̂ ← σ ⊙ x̂ + μ`.
    pub(crate) fn lift_reconstruction(&self, out: &mut Array2<f64>) {
        lift_tier0_reconstruction(out, self.mean.as_ref(), self.scale.as_ref());
    }
}

/// `x̂ ← σ ⊙ x̂ + μ` in place. The scale multiplies before the mean adds, because the fit frame is
/// `(Z − μ)/σ`. The one lift shared by [`SaeTier0Frame`] and a term's installed frame.
fn lift_tier0_reconstruction(
    out: &mut Array2<f64>,
    mean: Option<&Array1<f64>>,
    scale: Option<&Array1<f64>>,
) {
    if let Some(scale) = scale {
        for mut out_row in out.rows_mut() {
            for (out_col, s) in out_row.iter_mut().zip(scale.iter()) {
                *out_col *= *s;
            }
        }
    }
    if let Some(mean) = mean {
        for mut out_row in out.rows_mut() {
            for (out_col, m) in out_row.iter_mut().zip(mean.iter()) {
                *out_col += *m;
            }
        }
    }
}

// ── The rank charge is a named criterion convention (#2933 F30–F32) ──────────
//
// Each atom's birth/death evidence charge is `½·r_k·edf_k·ln max(N_eff,k, 1)`,
// where `r_k` is the chargeable reconstruction rank thresholded at the
// Marchenko–Pastur edge and `edf_k` is the ridge-trace basis EDF. It has the shape
// of the regular-model BIC term `(d/2)·ln n` with `d = r_k·edf_k` on the
// occupancy-corrected log scale `ln N_eff,k` (the #2a inert-row axiom in
// `penalized_quasi_laplace_criterion`). Singular learning theory replaces `d/2` by
// a learning coefficient, but nothing in this crate proves that `½·r_k·edf_k` is
// that coefficient for the joint decoder/coordinate/gate model, and the MP edge is
// not a calibrated boundary for the fitted, projected, gated reconstruction it
// thresholds. `rank_charge_stratum` states what the edge is and what the noise-only
// law of that spectrum looks like. Physical rank, chargeable rank, storage dimension, EDF,
// intrinsic dimension and RLCT stay distinct quantities.
//
// The production criterion has one charge currency: the chargeable-rank branch.
// It equals the hard MP reconstruction rank when at least one direction clears the edge;
// #2258 promotes an MP-rank-zero but numerically alive decoder to the minimum
// chargeable rank one. The charge is integer-branched, so its analytic derivative
// holds the branch fixed and is not a derivative across an edge crossing.

/// #9 streaming rank-charge inputs, accumulated in a SINGLE pass through
/// `SaeManifoldTerm::streaming_exact_arrow_log_det_with_lane_and_system`: the
/// per-atom decoder Grams `G_k = Φ_kᵀdiag(a_k²)Φ_k` and the effective sample sizes
/// `N_eff,k = Σ_row a_k²`.
/// Both are chunk-additive, so accumulating them over the streaming chunks equals
/// the dense `accumulate_decoder_gram` / `Σ a²` exactly — the streaming criterion
/// then prices atoms through the SAME `rank_dof_from_grams` MP hard count as the
/// dense path (the dense-vs-streaming parity guarantee).
#[derive(Default)]
pub struct StreamingRankInputs {
    pub(crate) grams: Vec<Array2<f64>>,
    pub(crate) n_eff: Vec<f64>,
}

/// Non-empty, canonical set of atom slots whose realised gated decoder signal
/// is numerically unobservable at a converged fixed-`rho` inner state.
///
/// This is a structural boundary of the fixed-`K` model, not a floating-point
/// value and not a numerical failure.  Keeping the slots sorted and unique
/// makes dense, streaming, and criterion-as-atoms evaluations report the same
/// event byte-for-byte and gives the variable-`K` orchestrator one unambiguous
/// transactional removal set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VanishedAtoms(Box<[usize]>);

impl VanishedAtoms {
    pub(crate) fn from_slots(slots: impl IntoIterator<Item = usize>) -> Option<Self> {
        let mut slots: Vec<usize> = slots.into_iter().collect();
        slots.sort_unstable();
        slots.dedup();
        (!slots.is_empty()).then(|| Self(slots.into_boxed_slice()))
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.0.iter().copied()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        false
    }

    pub(crate) fn as_btree_set(&self) -> std::collections::BTreeSet<usize> {
        self.iter().collect()
    }
}

/// Numerical proof returned by
/// [`SaeManifoldTerm::vanished_atoms_from_signal_upper_bound`].
///
/// `Certified` carries the complete per-atom gated-signal upper bounds, the
/// residual-reduction backward-error floor, and the signal boundary derived from
/// the full residual perturbation inequality. An atom is listed only when its
/// true reconstruction energy is bounded above by an amount that cannot change
/// the floating-point residual energy at this state. If the
/// standard `γ_k = kε/(1-kε)` bound cannot be formed (dimension arithmetic
/// overflow or `kε >= 1`), the result is explicitly `Unavailable`; callers must
/// not silently reinterpret that as either live or vanished.
#[derive(Clone, Debug)]
pub(crate) enum VanishedAtomsProof {
    Certified {
        atoms: Option<VanishedAtoms>,
        signal_upper_bounds: Box<[f64]>,
        residual_scale_upper: f64,
        residual_roundoff_floor: f64,
        signal_vanish_boundary: f64,
    },
    Unavailable {
        reason: String,
    },
}

impl VanishedAtomsProof {
    pub(crate) fn vanished_atoms(&self) -> Option<&VanishedAtoms> {
        match self {
            Self::Certified { atoms, .. } => atoms.as_ref(),
            Self::Unavailable { .. } => None,
        }
    }

    pub(crate) fn all_atoms_vanished(&self, atom_count: usize) -> bool {
        self.vanished_atoms()
            .is_some_and(|atoms| atoms.len() == atom_count)
    }

    pub(crate) fn max_signal_upper_bound(&self) -> Option<f64> {
        match self {
            Self::Certified {
                signal_upper_bounds,
                ..
            } => Some(signal_upper_bounds.iter().copied().fold(0.0_f64, f64::max)),
            Self::Unavailable { .. } => None,
        }
    }

    pub(crate) fn residual_roundoff_floor(&self) -> Option<f64> {
        match self {
            Self::Certified {
                residual_roundoff_floor,
                ..
            } => Some(*residual_roundoff_floor),
            Self::Unavailable { .. } => None,
        }
    }

    pub(crate) fn residual_scale_upper(&self) -> Option<f64> {
        match self {
            Self::Certified {
                residual_scale_upper,
                ..
            } => Some(*residual_scale_upper),
            Self::Unavailable { .. } => None,
        }
    }

    pub(crate) fn signal_vanish_boundary(&self) -> Option<f64> {
        match self {
            Self::Certified {
                signal_vanish_boundary,
                ..
            } => Some(*signal_vanish_boundary),
            Self::Unavailable { .. } => None,
        }
    }

    pub(crate) fn unavailable_reason(&self) -> Option<&str> {
        match self {
            Self::Certified { .. } => None,
            Self::Unavailable { reason } => Some(reason),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct VanishingResidualEnergy {
    sum_squares: f64,
    scalar_count: usize,
}

impl VanishingResidualEnergy {
    pub(crate) fn sum_squares(self) -> f64 {
        self.sum_squares
    }

    pub(crate) fn mean_square(self) -> f64 {
        self.sum_squares / self.scalar_count as f64
    }
}

impl std::fmt::Display for VanishedAtoms {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "vanished atoms {:?}", &self.0)
    }
}

/// Typed result boundary for the quasi-Laplace criterion.
///
/// `VanishedAtoms` deliberately does not travel through a formatted string:
/// the outer fixed-`K` optimizer treats it as an infeasible trial, while the
/// fit-stage owner can inspect the committed terminal state and restart on the
/// physically compacted `K-r` stratum.  Every other failure remains an ordinary
/// numerical/contract error.
#[derive(Debug)]
pub enum SaeCriterionError {
    VanishedAtoms(VanishedAtoms),
    Numerical(String),
    /// #2330 — the exact observed-information Hessian `A = ∇²_θθ L` is not
    /// positive definite at the converged inner mode, so the dense-route Laplace
    /// term `½log|A|` is undefined: the point is a saddle, not a maximum. The
    /// dense capability route refuses typed rather than ranking a non-maximum
    /// (the majorized surrogate `B` stays PD by construction; this is the exact
    /// observed information declining to certify a non-max). `block` names the
    /// factorized block that failed (`"joint"` or `"coordinate"`).
    IndefiniteObservedInformation {
        block: &'static str,
    },
    /// #2234 — atom `atom` carries a closure-certified circle orbit, whose evidence both routes
    /// integrate exactly: `log|A_s| − log det N − 2·log I + log 2π`. The arrow route prices it on
    /// its exact reduced-Schur orbit lane where the stiffened pencil is certified free of band and
    /// negative directions (step 1a). `refusal` names the arrow lane that could not price this
    /// state and why. It refuses by this name rather than through the indefinite-`A` verdict,
    /// which would claim the state has no Laplace normalizer while the dense route prices the
    /// same state finitely.
    OrbitCriterionUnavailableOnArrowRoute {
        atom: usize,
        refusal: ArrowOrbitRefusal,
    },
}

impl SaeCriterionError {
    pub fn vanished_atoms(&self) -> Option<&VanishedAtoms> {
        match self {
            Self::VanishedAtoms(atoms) => Some(atoms),
            Self::Numerical(_)
            | Self::IndefiniteObservedInformation { .. }
            | Self::OrbitCriterionUnavailableOnArrowRoute { .. } => None,
        }
    }

}

impl SaeCriterionError {
    /// #2515 — the ONE place a rendered arrow-Schur refusal becomes the typed
    /// indefinite verdict.
    ///
    /// The streaming/arrow evidence route reaches the same conclusion the dense
    /// route reaches — this state's exact observed information has resolved
    /// negative curvature, so `½log|A|` is not the Laplace normalizer of a mode —
    /// but it reaches it inside `gam-solve`, whose spine to here is
    /// `Result<_, String>`. Routing it through `Numerical` would make the SAME
    /// verdict INFEASIBLE (`+inf`, outer solver steers away) on one route and a
    /// hard `RemlOptimizationFailed` on the other, which is the route dependence
    /// this issue is about, one level up from the criterion itself.
    ///
    /// `block` is `"streaming evidence"`: the arrow route reaches the verdict
    /// through the per-row blocks and the reduced Schur of `A` rather than through
    /// a joint or coordinate eigendecomposition, so naming either of the dense
    /// route's two blocks here would be a false localization.
    pub(crate) fn from_arrow_refusal(message: String) -> Self {
        if gam_solve::arrow_schur::ArrowSchurError::rendered_is_indefinite_evidence(&message) {
            return Self::IndefiniteObservedInformation {
                block: "streaming evidence",
            };
        }
        Self::Numerical(message)
    }
}

impl From<String> for SaeCriterionError {
    fn from(message: String) -> Self {
        Self::Numerical(message)
    }
}

impl From<&str> for SaeCriterionError {
    fn from(message: &str) -> Self {
        Self::Numerical(message.to_string())
    }
}

impl std::fmt::Display for SaeCriterionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::VanishedAtoms(atoms) => atoms.fmt(f),
            Self::Numerical(message) => f.write_str(message),
            Self::IndefiniteObservedInformation { block } => write!(
                f,
                "exact observed-information Hessian is indefinite at the converged mode \
                 ({block} block): ½log|A| is undefined (the inner point is not a maximum)"
            ),
            Self::OrbitCriterionUnavailableOnArrowRoute { atom, refusal } => write!(
                f,
                "atom {atom} carries a closure-certified circle orbit, and the arrow route's {} \
                 cannot price its orbit-eliminated criterion (#2234): {refusal}",
                refusal.lane()
            ),
        }
    }
}

impl std::error::Error for SaeCriterionError {}

/// The two integer rank notions carried by the evidence code.
///
/// `mp_reconstruction_rank` counts how many reconstruction directions clear
/// the Marchenko–Pastur rank edge. It is not an information-theoretic detection
/// limit.
/// `production_chargeable_rank` answers a different degeneracy question: how
/// many directions may the Laplace value price? They differ only when no
/// direction clears the MP edge but the fitted decoder is still numerically
/// alive, in which case #2258 charges the minimum non-degenerate rank one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ReconstructionRankClassification {
    pub mp_reconstruction_rank: usize,
    pub production_chargeable_rank: usize,
    pub top_signal: f64,
}

/// Convert a reconstruction singular value to per-observation energy without
/// forming `singular_value²` first. Squaring first can overflow even when the
/// quotient is representable; normalizing by `√n_eff` before squaring preserves
/// that representable range. A genuinely unrepresentable energy is an error,
/// not an infinite direction that silently wins the MP comparison.
pub(super) fn normalized_reconstruction_energy(
    singular_value: f64,
    n_eff: f64,
) -> Result<f64, String> {
    if !singular_value.is_finite() || singular_value < 0.0 {
        return Err(format!(
            "reconstruction singular value must be finite and non-negative; got {singular_value}"
        ));
    }
    if !n_eff.is_finite() || n_eff <= 0.0 {
        return Err(format!(
            "reconstruction energy needs finite positive n_eff; got {n_eff}"
        ));
    }
    let normalized = singular_value / n_eff.sqrt();
    let energy = normalized * normalized;
    if !energy.is_finite() {
        return Err(format!(
            "per-observation reconstruction energy overflowed for singular value \
             {singular_value} and n_eff={n_eff}"
        ));
    }
    Ok(energy)
}

/// Evaluate a per-ATOM post-fit certificate over every atom, in atom order.
///
/// The three certificates this serves (coordinate fidelity, decoder
/// embeddedness, topology persistence) are pure reads of one atom each: they
/// take `&SaeManifoldTerm` and an atom index, write nothing, and perform no
/// cross-atom reduction. So the only thing the serial `(0..k).map(..)` they
/// replace was buying is a fixed evaluation ORDER, and an indexed collect keeps
/// that: slot `k` holds exactly what the serial sweep's `k`-th step produced,
/// computed by the identical arithmetic on one thread. The result is
/// bit-identical, not merely equal in distribution.
///
/// Worth doing because these are not cheap reads. The topology audit alone runs
/// a Vietoris–Rips filtration over `C(m, 3)` triangles at the
/// [`PERSISTENCE_H1_MAX_POINTS`](super::persistence::PERSISTENCE_H1_MAX_POINTS)
/// cover — measured at ~17 s for one full-support atom — so the serial sweep is
/// `K ×` that, on one core, which is precisely the "unparallelised, ~1.0 of 16
/// cores" #2757 records against this function.
///
/// The nesting guard is the crate's standing rule: a caller not at top level
/// (already inside a parallel region) stays serial so the outer region keeps
/// its cores. A single-atom model never fans out, since one work item cannot be
/// shared.
fn atom_certificates_in_parallel<T, F>(k_atoms: usize, certificate: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync + Send,
{
    if k_atoms <= 1 || !gam_runtime::parallel::at_top_level() {
        return (0..k_atoms).map(certificate).collect();
    }
    use rayon::prelude::*;
    gam_runtime::parallel::fan_out(|| (0..k_atoms).into_par_iter().map(certificate).collect())
}

/// Wilkinson's accumulation factor `γ_k = k·u/(1 − k·u)`, `u = ε/2`, as
/// [`gam_linalg::roundoff::accumulation_growth`] states it.
///
/// `None` means the first-order backward-error model is not informative for the
/// requested operation count; callers surface proof-unavailable rather than
/// widening a numerical-zero threshold.
fn floating_point_accumulation_gamma(rounded_operations: usize) -> Option<f64> {
    let growth = gam_linalg::roundoff::accumulation_growth(rounded_operations);
    growth.is_finite().then_some(growth)
}

/// Single source of truth for MP reconstruction rank versus production chargeability.
///
/// Callers supply the per-observation reconstruction-Gram eigenvalues `mu`, the
/// MP reconstruction-rank `edge`. Inputs are validated by
/// [`validate_rank_charge_problem`] before production reaches this helper;
/// `super::rank_charge_stratum::rank_charge_stratum` is the one producer that calls it.
pub(super) fn classify_reconstruction_rank(
    mu: &[f64],
    edge: f64,
) -> ReconstructionRankClassification {
    let mut mp_reconstruction_rank = 0usize;
    let mut top_signal = 0.0_f64;
    for &signal in mu {
        if signal > edge {
            mp_reconstruction_rank += 1;
        }
        top_signal = top_signal.max(signal);
    }
    let production_chargeable_rank = if mp_reconstruction_rank > 0 {
        mp_reconstruction_rank
    } else if top_signal > 0.0 {
        1
    } else {
        0
    };
    ReconstructionRankClassification {
        mp_reconstruction_rank,
        production_chargeable_rank,
        top_signal,
    }
}

/// Validate the shared reconstruction-rank problem before either the production
/// value path or the WBIC audit touches a factorization. Keeping this contract
/// in one place prevents the two mathematically identical paths from drifting,
/// and turns ndarray dimension mismatches into ordinary errors instead of dot-
/// product panics.
pub(super) fn validate_rank_charge_problem(
    gram: &Array2<f64>,
    decoder: &Array2<f64>,
    n_eff: f64,
    p_out: f64,
    r_floor: f64,
    lam_smooth: f64,
    smooth_penalty: Option<&Array2<f64>>,
) -> Result<(), String> {
    let m = gram.nrows();
    if gram.ncols() != m {
        return Err(format!(
            "rank-charge Gram must be square; got {:?}",
            gram.dim()
        ));
    }
    if decoder.nrows() != m {
        return Err(format!(
            "rank-charge decoder must have {m} rows; got {:?}",
            decoder.dim()
        ));
    }
    if !p_out.is_finite() || p_out < 0.0 || p_out != decoder.ncols() as f64 {
        return Err(format!(
            "rank-charge p_out must equal the decoder width {}; got {p_out}",
            decoder.ncols()
        ));
    }
    if !n_eff.is_finite() || n_eff < 0.0 {
        return Err(format!(
            "rank-charge n_eff must be finite and non-negative; got {n_eff}"
        ));
    }
    if !r_floor.is_finite() || r_floor < 0.0 {
        return Err(format!(
            "rank-charge dispersion must be finite and non-negative; got {r_floor}"
        ));
    }
    if !lam_smooth.is_finite() || lam_smooth < 0.0 {
        return Err(format!(
            "rank-charge smoothing weight must be finite and non-negative; got {lam_smooth}"
        ));
    }
    if gram.iter().any(|value| !value.is_finite()) {
        return Err("rank-charge Gram must be finite".to_string());
    }
    if decoder.iter().any(|value| !value.is_finite()) {
        return Err("rank-charge decoder must be finite".to_string());
    }

    let gram_scale = gram.iter().map(|value| value.abs()).fold(0.0_f64, f64::max);
    let gram_symmetry_tolerance =
        64.0 * m as f64 * f64::EPSILON * gram_scale.max(f64::MIN_POSITIVE);
    for row in 0..m {
        for col in 0..row {
            if (gram[[row, col]] - gram[[col, row]]).abs() > gram_symmetry_tolerance {
                return Err(format!(
                    "rank-charge Gram is materially asymmetric at ({row}, {col})"
                ));
            }
        }
    }

    if let Some(penalty) = smooth_penalty {
        if penalty.dim() != (m, m) {
            return Err(format!(
                "rank-charge smooth penalty shape {:?} does not match Gram shape ({m}, {m})",
                penalty.dim()
            ));
        }
        if penalty.iter().any(|value| !value.is_finite()) {
            return Err("rank-charge smooth penalty must be finite".to_string());
        }
        let penalty_scale = penalty
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        let penalty_symmetry_tolerance =
            64.0 * m as f64 * f64::EPSILON * penalty_scale.max(f64::MIN_POSITIVE);
        for row in 0..m {
            for col in 0..row {
                if (penalty[[row, col]] - penalty[[col, row]]).abs() > penalty_symmetry_tolerance {
                    return Err(format!(
                        "rank-charge smooth penalty is materially asymmetric at ({row}, {col})"
                    ));
                }
            }
        }
        let (penalty_eigenvalues, _) = penalty
            .eigh(super::Side::Lower)
            .map_err(|error| format!("rank-charge smooth-penalty eigendecomposition: {error}"))?;
        certified_psd_spectrum(penalty_eigenvalues.view(), "rank-charge smooth penalty")?;
    }
    Ok(())
}

/// Certify the eigenspectrum of a matrix promised to be a Gram matrix. Tiny
/// negative eigenvalues inside the symmetric eigensolver's backward-error
/// envelope are numerical zero; a material negative direction is invalid data,
/// not a direction the rank charge may silently discard.
pub(super) fn certified_psd_spectrum(
    eigenvalues: ArrayView1<'_, f64>,
    matrix_name: &str,
) -> Result<Vec<f64>, String> {
    if eigenvalues.iter().any(|value| !value.is_finite()) {
        return Err(format!("{matrix_name} eigenspectrum is non-finite"));
    }
    let scale = eigenvalues
        .iter()
        .map(|value| value.abs())
        .fold(0.0_f64, f64::max);
    let tolerance = 64.0 * eigenvalues.len() as f64 * f64::EPSILON * scale.max(f64::MIN_POSITIVE);
    let mut certified = Vec::with_capacity(eigenvalues.len());
    for (axis, &eigenvalue) in eigenvalues.iter().enumerate() {
        if eigenvalue < -tolerance {
            return Err(format!(
                "{matrix_name} is materially indefinite: eigenvalue {axis}={eigenvalue:.6e} is below -{tolerance:.6e}"
            ));
        }
        certified.push(eigenvalue.max(0.0));
    }
    Ok(certified)
}

/// Certify the ridge-trace effective dimension
/// `tr((G + lambda S)^-1 G)`.  For positive-semidefinite `G` and `S` and a
/// positive-definite penalized Gram matrix the exact value lies in `[0, m]`.
/// Only roundoff inside the standard dense-solve backward-error envelope may
/// be snapped to that interval; a larger excursion is a failed numerical
/// certificate, not an EDF that may be silently projected to a different
/// model.
pub(super) fn certified_basis_edf(
    raw_basis_edf: f64,
    basis_dim: usize,
    context: &str,
) -> Result<f64, String> {
    if !raw_basis_edf.is_finite() {
        return Err(format!("{context}: basis EDF is non-finite"));
    }
    let upper = basis_dim as f64;
    let tolerance = 64.0
        * upper.max(1.0)
        * f64::EPSILON
        * raw_basis_edf.abs().max(upper).max(f64::MIN_POSITIVE);
    if raw_basis_edf < -tolerance || raw_basis_edf > upper + tolerance {
        return Err(format!(
            "{context}: basis EDF {raw_basis_edf:.6e} is outside the certified [0, {upper}] interval (roundoff tolerance {tolerance:.6e})"
        ));
    }
    Ok(raw_basis_edf.clamp(0.0, upper))
}

#[cfg(test)]
mod basis_edf_certificate_tests {
    use super::certified_basis_edf;

    #[test]
    fn snaps_only_backward_error_scale_boundary_drift() {
        let drift = 64.0 * f64::EPSILON;
        assert_eq!(certified_basis_edf(-drift, 4, "test").unwrap(), 0.0);
        assert_eq!(certified_basis_edf(4.0 + drift, 4, "test").unwrap(), 4.0);
    }

    #[test]
    fn refuses_material_or_nonfinite_edf_excursions() {
        for raw in [-1.0e-8, 4.0 + 1.0e-8, f64::NAN, f64::INFINITY] {
            assert!(certified_basis_edf(raw, 4, "test").is_err());
        }
    }
}

pub(crate) fn realised_rank_charge_dof(
    gram: &Array2<f64>,
    decoder: &Array2<f64>,
    n_eff: f64,
    p_out: f64,
    r_floor: f64,
    lam_smooth: f64,
    smooth_penalty: Option<&Array2<f64>>,
) -> Result<f64, String> {
    realised_rank_charge_stratum(
        gram,
        decoder,
        n_eff,
        p_out,
        r_floor,
        lam_smooth,
        smooth_penalty,
    )
    .map(|stratum| stratum.production_dof())
}

/// The rank-charge branch one atom is priced on, with the DOF it charges
/// ([`super::rank_charge_stratum::RankChargeStratum::production_dof`]). The criterion
/// seams read the branch as well as the DOF, because the outer search needs to
/// know which smooth piece of the criterion a value came from (#3436).
fn realised_rank_charge_stratum(
    gram: &Array2<f64>,
    decoder: &Array2<f64>,
    n_eff: f64,
    p_out: f64,
    r_floor: f64,
    lam_smooth: f64,
    smooth_penalty: Option<&Array2<f64>>,
) -> Result<super::rank_charge_stratum::RankChargeStratum, String> {
    // One stratum producer for the value, its analytic derivative and the audit,
    // so all three classify the same branch of the same state (#2933 F32).
    let stratum = super::rank_charge_stratum::rank_charge_stratum(
        gram,
        decoder,
        n_eff,
        p_out,
        r_floor,
        lam_smooth,
        smooth_penalty,
    )?;
    let rank = stratum.production_chargeable_rank();
    // RECONSTRUCTION RANK vs DEGENERACY (#2258 real-activation class). MP rank zero
    // conflated two regimes with opposite correct handling:
    //   · EXACT zero reconstruction spectrum: the β-mode is degenerate, the
    //     β-Schur log-det → −∞ is the Laplace approximation BREAKING DOWN,
    //     and the RLCT argument above makes the categorical +∞ veto the only
    //     valid pricing. This is the regime the veto was built for (births on
    //     featureless residuals).
    //   · POSITIVE but below the MP reconstruction-rank edge: in a p ≈ n_eff
    //     regime the edge is ≈ 4R (measured on real GPT-2 activations:
    //     R=1.005, n_eff=84, p=64 ⇒ edge=3.53 vs top signal 0.32–0.84), so a
    //     genuine fitted decoder simply isn't separable from noise AT THIS
    //     SAMPLE SIZE. The Laplace value is perfectly valid there; vetoing
    //     turned every weak-signal PRIMARY fit into a hard refusal — the
    //     mechanism behind the 0/39 real-activation grid. Price such an atom
    //     at the MINIMUM non-degenerate rank (1): an alive decoder occupies
    //     at least a ray, the charge is strictly HIGHER than the rank-0 zero
    //     charge (so the birth-gate null-license stays closed — a
    //     featureless-residual birth must now pay ½·basis_edf·ln n it cannot
    //     earn), and the fit minted for the user carries its honest weak
    //     evidence instead of no model at all.
    if stratum.mp_reconstruction_rank() == 0 && rank == 1 {
        log::trace!(
            "realised_rank_charge_dof: below-reconstruction-rank-edge atom promoted to rank 1 — \
             top sv²/n_eff={:.6e} vs MP edge={:.6e} \
             (R={r_floor:.6e}, n_eff={n_eff:.3e}, p_out={p_out})",
            stratum.top_reconstruction_energy(),
            stratum.mp_reconstruction_rank_edge()
        );
    } else if rank == 0 && !stratum.reconstruction_energies().is_empty() {
        log::trace!(
            "realised_rank_charge_dof: exactly zero reconstruction spectrum \
             (categorical vanished-atom certificate belongs upstream) — \
             top sv²/n_eff={:.6e} (R={r_floor:.6e}, n_eff={n_eff:.3e}, p_out={p_out})",
            stratum.top_reconstruction_energy()
        );
    }
    Ok(stratum)
}

/// Rank-charge pricing of every atom at one state (#3436).
///
/// The criterion's rank charge `Σ_k ½·r_k·edf_k·log max(N_eff,k, 1)` is smooth in
/// the state while every `r_k` holds, and it jumps where the reconstruction energy
/// of a direction crosses its Marchenko–Pastur edge. `dof` holds the charged
/// `r_k·edf_k`. `chargeable_rank` holds the `r_k` it was priced on: this is the branch
/// assignment that says which smooth piece of the criterion the value came from.
pub(crate) struct RankChargePricing {
    pub(crate) dof: Vec<f64>,
    pub(crate) chargeable_rank: Vec<usize>,
}

/// The one production Laplace-complexity scalar:
///
/// `0.5 * log|H| + sum_k 0.5 * d_eff_k * log(max(N_eff_k, 1))`.
///
/// `log|H|` is the joint `(t, β)` log-determinant, coordinate block included.
/// On a Euclidean ARD axis the Gaussian coordinate prior contributes its
/// normalizer `−½·n·log α` to `loss.total()`, and the coordinate block of
/// `log|H|` carries the balancing `α` on every row of `H_tt`. Subtracting
/// `½log|H_tt|` removed that balance while keeping the normalizer, so the
/// criterion can fall with `α` where the EFS step (`α = n/(‖t‖² + tr H⁻¹)`)
/// solves the full Laplace equation — two different equations for one
/// coordinate. Measured on the #2668 collapse fixture: `V(α*) − V(e·α*) = 2 =
/// n/2` at `n = 4`, and the grid argmin pinned at its top endpoint.
///
/// Dense, streaming, and criterion-as-atoms assembly all call this function so
/// the three routes rank the same scalar. Decoder disappearance is
/// not re-adjudicated here from a scalar DOF: each production criterion first
/// runs the same-state gated-signal certificate, and only that certificate may
/// return [`SaeCriterionError::VanishedAtoms`]. A zero DOF that reaches this
/// arithmetic seam therefore contributes exactly zero charge.
pub(crate) fn rank_adjusted_quasi_laplace_complexity(
    log_det: f64,
    d_eff: &[f64],
    n_eff: &[f64],
) -> Result<f64, SaeCriterionError> {
    if d_eff.len() != n_eff.len() {
        return Err(SaeCriterionError::Numerical(format!(
            "rank_adjusted_quasi_laplace_complexity: d_eff length {} does not match N_eff length {}",
            d_eff.len(),
            n_eff.len()
        )));
    }
    if !log_det.is_finite() {
        return Err(SaeCriterionError::Numerical(format!(
            "rank_adjusted_quasi_laplace_complexity: non-finite joint logdet input {log_det}"
        )));
    }
    let mut rank_charge = 0.0_f64;
    for (atom, (&dof, &occupancy)) in d_eff.iter().zip(n_eff.iter()).enumerate() {
        if !(dof.is_finite() && dof >= 0.0) {
            return Err(SaeCriterionError::Numerical(format!(
                "rank_adjusted_quasi_laplace_complexity: atom {atom} has invalid non-negative realised DOF {dof}"
            )));
        }
        if !(occupancy.is_finite() && occupancy >= 0.0) {
            return Err(SaeCriterionError::Numerical(format!(
                "rank_adjusted_quasi_laplace_complexity: atom {atom} has invalid effective sample size {occupancy}"
            )));
        }
        rank_charge += 0.5 * dof * occupancy.max(1.0).ln();
    }
    let value = 0.5 * log_det + rank_charge;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(SaeCriterionError::Numerical(format!(
            "rank_adjusted_quasi_laplace_complexity: assembled non-finite value {value}"
        )))
    }
}

// [#780] Softmax-entropy Gershgorin majorizer leaf helpers live in a sibling
// cohesive module, inlined here so they share this module scope.
include!("softmax_entropy_majorizer.rs");

// [#780] The exact stationarity-Jacobian correction and exact-Hessian solve
// methods live in a sibling file, inlined here so they share this `impl
// SaeManifoldTerm` / module scope while keeping this file under the line-count
// gate.
include!("construction_exact_hessian.rs");

// [#2933 F36] The joint fitted-response divergence reads the exact stationarity
// eigensystem above, so it shares this module scope.
include!("construction_fitted_response.rs");

// [#2253] Exact hard-rank-charge direct and implicit-response derivatives.
include!("construction_rank_charge_derivative.rs");

// [#2234] The declared compact chart orbit, integrated exactly: the stiffened operator the dense
// exact-A block prices and the orbit-eliminated exact-A pseudo-inverse beside it.
include!("construction_orbit_elimination.rs");

// [#2234] The same orbit-eliminated evidence on the arrow route, off one elimination of the
// bordered operator, and the arrow-held seams the exact-A channels read their operands through.
include!("construction_orbit_arrow.rs");

// [#4077] The half-line Laplace mass of an interval coordinate pinned at an active bound, which
// every exact-A value and gradient route adds beside its log-determinant.
include!("construction_half_line_mass.rs");

// [#780] The outer-gradient error taxonomy (`OuterGradientError`), the
// `ForcedRowLayout` override alias, the `COTRAIN_*` co-training weight
// constants, and the `AmortizedEncoderConsistency` report were extracted
// verbatim into the sibling `construction_aux_types` module to keep this file
// under the per-file line-count gate. They re-enter this module's scope via the
// parent's glob re-export (`use super::*;` above).

/// The undamped (ridge-0) deflated criterion factorization at an acceptance
/// iterate, packaged with the factorisation-independent KKT residual norms read
/// off the SAME assembled system. Produced by
/// [`SaeManifoldTerm::factor_deflated_evidence_with_grad_norms`] at the
/// objective-stall diagnostic point; the discarded Newton step
/// `(delta_t, delta_beta)` is retained to price the affine Newton decrement
/// `½λ²/scale` that `SaeManifoldTerm::inner_decrement_certifies` accepts on.
pub(crate) struct DeflatedEvidenceFactor {
    pub(crate) delta_t: Array1<f64>,
    pub(crate) delta_beta: Array1<f64>,
    pub(crate) cache: ArrowFactorCache,
    pub(crate) grad_norm: f64,
    pub(crate) quotient_grad_norm: f64,
}

/// How a fitted term hands its residual-gauge curvature to the certificate.
///
/// Two arms, and the difference between them is whether a materialized
/// representation of `H` exists that is smaller than `param_dim²` (#2757). It is
/// a statement about the fit's own structure — its metric and its row count —
/// not a policy knob: see
/// [`SaeManifoldTerm::residual_gauge_curvature_source`].
pub(crate) enum ResidualGaugeCurvatureSource {
    /// Materialized, in the structure the metric gives it.
    Stored(ResidualGaugeCurvature),
    /// Not materialized at all. Carries the two objects the streaming operator
    /// needs that the term does not already hold: the frame column layout and
    /// the isometry pin's root rows.
    Streamed {
        layout: FrameColumnLayout,
        dense_rows: Array2<f64>,
        /// The row count `R` would have had. Carried rather than recomputed
        /// because it is what calibrates the certificate's rank tolerance, and a
        /// second derivation of it is a second chance to disagree.
        root_rows: usize,
    },
}

impl SaeManifoldTerm {
    #[must_use = "build error must be handled"]
    pub fn new(atoms: Vec<SaeManifoldAtom>, assignment: SaeAssignment) -> Result<Self, String> {
        if atoms.is_empty() {
            return Err("SaeManifoldTerm::new: at least one atom required".into());
        }
        let n = atoms[0].n_obs();
        let p = atoms[0].output_dim();
        if assignment.n_obs() != n || assignment.k_atoms() != atoms.len() {
            return Err(format!(
                "SaeManifoldTerm::new: assignment shape ({}, {}) does not match atoms ({n}, {})",
                assignment.n_obs(),
                assignment.k_atoms(),
                atoms.len()
            ));
        }
        for (k, atom) in atoms.iter().enumerate() {
            // Same door check as the support-sparse lane (#2572): this term's
            // kernels subscript `decoder[[basis, output]]` with `basis` bounded
            // by `basis_size()`, which is read off `basis_values` — a different
            // array. The three cross-atom checks below cover `n_obs`,
            // `output_dim` and `latent_dim`; the atom's own contract covers the
            // basis/decoder/Gram coupling, which is what an unbounded subscript
            // actually depends on.
            atom.validate_shape_contract()
                .map_err(|error| format!("SaeManifoldTerm::new: atom {k}: {error}"))?;
            if atom.n_obs() != n {
                return Err(format!(
                    "SaeManifoldTerm::new: atom {k} has n_obs={} but atom 0 has {n}",
                    atom.n_obs()
                ));
            }
            if atom.output_dim() != p {
                return Err(format!(
                    "SaeManifoldTerm::new: atom {k} output_dim={} but atom 0 has {p}",
                    atom.output_dim()
                ));
            }
            if atom.latent_dim() != assignment.coords[k].latent_dim() {
                return Err(format!(
                    "SaeManifoldTerm::new: atom {k} latent_dim={} but assignment coord has {}",
                    atom.latent_dim(),
                    assignment.coords[k].latent_dim()
                ));
            }
        }
        Ok(Self {
            atoms,
            assignment,
            // #2532 — sample the environment ONCE, here, and carry it. See the
            // field docs: the plan's route selects which operator the criterion
            // prices, so it must not move under a fit because the box got busy.
            host_available_bytes: sae_process_memory_capacity_bytes(),
            chart_atlases: Vec::new(),
            temperature_schedule: None,
            last_row_layout: None,
            row_metric: None,
            collapse_events: Vec::new(),
            row_loss_weights: None,
            crosscoder_pricing_spans: None,
            last_frames_active: false,
            last_pinned_bound_slots: Vec::new(),
            assembly_chunk_override: None,
            fixed_decoder_assembly: false,
            border_hbb_workspace: Array2::<f64>::zeros((0, 0)),
            arrow_assembly_workspace: SaeArrowAssemblyWorkspace::default(),
            certificate_dispersion: None,
            priced_rank_stratum: None,
            curvature_walk_report: None,
            dictionary_cocollapse_reseeds: 0,
            inner_globalization_hint: None,
            best_cocollapse_incumbent: None,
            best_fit_incumbent: None,
            structural_cocollapse_reseeds: 0,
            evidence_root_telemetry: EvidenceRootTelemetry::default(),
            decoder_repulsion_gate: None,
            barrier_coactivation_gate: None,
            amplitude_barrier_gate: None,
            decoder_incoherence_gate: None,
            // #1801 — default false: the dense/full-batch assembly refreshes the
            // collapse-prevention gates per assembly (bit-for-bit historical). The
            // streaming fit driver re-arms this to freeze them once globally.
            streaming_gates_frozen: false,
            hybrid_split_report: None,
            atom_inner_fits: None,
            oos_linear_images: None,
            separation_barrier_strength_override: None,
            gpu_policy: gam_gpu::GpuPolicy::Auto,
            // Rung-2 behavioral block: default None (ordinary single-block term,
            // bit-for-bit unchanged). Attached via `set_behavior_block`.
            behavior: None,
            // Crosscoder stacked-column layout: default None (no multi-block
            // layout installed; `layer_decoder` errors until `set_crosscoder_layout`
            // records one). Bit-for-bit historical path.
            crosscoder_layout: None,
            // #2023 C4 — Tier-0 shared mean: default None (no de-meaning; the
            // historical path is bit-for-bit). Installed via `set_tier0_mean`.
            tier0_mean: None,
            tier0_scale: None,
        })
    }

    /// Apply the FFI-facing [`SaeFitConfig`] as the source of truth for this fit.
    ///
    /// Installs the barrier strength override onto the term (read by
    /// `separation_barrier_strength`) and the backend policy. A `None` override selects the
    /// canonical data-derived strengths. The ordered Beta--Bernoulli concentration is a
    /// property of the [`AssignmentMode`] the term is built with, so it has no per-fit
    /// override. Call this after building the term and before fitting; distinct terms remain
    /// isolated by construction.
    pub fn set_fit_config(&mut self, config: SaeFitConfig) {
        self.separation_barrier_strength_override = config.separation_barrier_strength_override;
        self.gpu_policy = config.gpu_policy;
    }

    /// #1777 — the per-fit configuration currently in force on this term. Round-trips with
    /// [`Self::set_fit_config`].
    #[must_use]
    pub fn fit_config(&self) -> SaeFitConfig {
        SaeFitConfig {
            separation_barrier_strength_override: self.separation_barrier_strength_override,
            gpu_policy: self.gpu_policy,
        }
    }

    /// Install the fitted reconstruction dispersion used by
    /// `dictionary_incoherence_report_with_dispersion`. This is a pure diagnostic scalar and
    /// does not feed any loss, criterion, penalty, or optimizer state.
    pub fn set_certificate_dispersion(&mut self, dispersion: f64) -> Result<(), String> {
        if !dispersion.is_finite() || dispersion <= 0.0 {
            return Err(format!(
                "SaeManifoldTerm::set_certificate_dispersion: dispersion must be finite and positive, got {dispersion}"
            ));
        }
        self.certificate_dispersion = Some(dispersion);
        Ok(())
    }

    /// Harvest the per-atom inner-decoder-smooth byproducts (#1097) the
    /// residual-gauge certificate's post-PIRLS atom inference reports consume.
    ///
    /// This is the post-fit harness seam: it needs the reconstruction target `Z`
    /// (`target`) and the fitted dispersion `φ` (`dispersion`), both available
    /// only after the joint fit converges and the engine has discarded `Z` from
    /// the objective. For each atom `k` it captures the Gaussian-identity
    /// penalized smooth of the atom's leading decoder output channel `j`
    /// (largest column 2-norm of `B_k`) against its partial residual
    /// `e_{i} = z_i − fitted_i + a_{ik} g_k(t_i)` on channel `j`, holding all
    /// other atoms and the assignment fixed at the fitted optimum — exactly the
    /// fixed snapshot ([`crate::identifiability::AtomInnerFit`]) the Riesz
    /// debiasing reads.
    ///
    /// A pure read of the fitted state: it mutates only the diagnostic
    /// `atom_inner_fits` field, never a loss / criterion / penalty / optimizer
    /// state. Atoms with no active rows or a degenerate (rank-deficient,
    /// non-SPD) inner Hessian get a `None` slot — the genuine prerequisite (an
    /// SPD penalized inner Hessian on a non-empty active set) is absent there.
    pub fn set_atom_inner_fits(
        &mut self,
        target: ArrayView2<'_, f64>,
        dispersion: f64,
    ) -> Result<(), String> {
        if !dispersion.is_finite() || dispersion <= 0.0 {
            return Err(format!(
                "SaeManifoldTerm::set_atom_inner_fits: dispersion must be finite and positive, got {dispersion}"
            ));
        }
        let n = self.n_obs();
        let p = self.output_dim();
        let k_atoms = self.k_atoms();
        if target.dim() != (n, p) {
            return Err(format!(
                "SaeManifoldTerm::set_atom_inner_fits: target {:?} != ({n}, {p})",
                target.dim()
            ));
        }

        // #1026 — `atom_inner_fits` is a pure diagnostic; skip its dense (N×K×P)
        // tensor (~256 GiB at K=32768,P=32) past a cell ceiling — all-None slots,
        // never OOM. The fit is unaffected; only this audit field is absent.
        if n.saturating_mul(k_atoms).saturating_mul(p) > 64_000_000 {
            self.atom_inner_fits = Some((0..k_atoms).map(|_| None).collect());
            return Ok(());
        }

        // Settled per-row assignments and per-(row, atom) decoded outputs, so the
        // per-atom partial residual is `e_k = (z − fitted) + a_k decoded_k`.
        let mut assignments = Vec::with_capacity(n);
        for row in 0..n {
            assignments.push(self.assignment.try_assignments_row(row)?);
        }
        let mut decoded = Array3::<f64>::zeros((n, k_atoms, p));
        let mut dbuf = vec![0.0_f64; p];
        for row in 0..n {
            for atom_idx in 0..k_atoms {
                self.atoms[atom_idx].fill_decoded_row(row, &mut dbuf);
                for c in 0..p {
                    decoded[[row, atom_idx, c]] = dbuf[c];
                }
            }
        }
        let mut fitted = Array2::<f64>::zeros((n, p));
        for row in 0..n {
            for atom_idx in 0..k_atoms {
                let a = assignments[row][atom_idx];
                if a == 0.0 {
                    continue;
                }
                for c in 0..p {
                    fitted[[row, c]] += a * decoded[[row, atom_idx, c]];
                }
            }
        }

        let mut inner_fits: Vec<Option<crate::identifiability::AtomInnerFit>> =
            Vec::with_capacity(k_atoms);
        for atom_idx in 0..k_atoms {
            inner_fits.push(self.build_atom_inner_fit(
                atom_idx,
                target,
                &assignments,
                decoded.view(),
                fitted.view(),
                dispersion,
            )?);
        }
        self.atom_inner_fits = Some(inner_fits);
        Ok(())
    }

    /// Build one atom's fixed inner-smooth snapshot for the post-PIRLS atom
    /// inference reports, or `None` when the atom has no active rows or the
    /// penalized inner Hessian is not SPD. Returns `Err` only on a structural
    /// inconsistency (shape mismatch), never on a benign degenerate atom.
    pub(crate) fn build_atom_inner_fit(
        &self,
        atom_idx: usize,
        target: ArrayView2<'_, f64>,
        assignments: &[Array1<f64>],
        decoded: ArrayView3<'_, f64>,
        fitted: ArrayView2<'_, f64>,
        dispersion: f64,
    ) -> Result<Option<crate::identifiability::AtomInnerFit>, String> {
        let atom = &self.atoms[atom_idx];
        let n = atom.n_obs();
        let m = atom.basis_size();
        let p = atom.output_dim();
        if m == 0 || p == 0 {
            return Ok(None);
        }

        // Leading decoder output channel j = argmax_j ‖B_k[:, j]‖, the channel
        // that carries the atom's signal.
        let mut j_lead = 0usize;
        let mut best_norm = -1.0_f64;
        for col in 0..p {
            let mut norm = 0.0_f64;
            for r in 0..m {
                let v = atom.decoder_coefficients()[[r, col]];
                norm += v * v;
            }
            if norm > best_norm {
                best_norm = norm;
                j_lead = col;
            }
        }
        let beta = atom.decoder_coefficients().column(j_lead).to_owned();

        // Active rows: a_{ik} > 0.
        let active: Vec<usize> = (0..n)
            .filter(|&row| assignments[row][atom_idx] > 0.0)
            .collect();
        let n_active = active.len();
        // The penalized smooth needs at least as many active rows as it has
        // basis columns to give a non-degenerate data Gram; below that the inner
        // fit's SPD prerequisite is genuinely unmet.
        if n_active == 0 {
            return Ok(None);
        }

        let mut design = Array2::<f64>::zeros((n_active, m));
        let mut derivative_design = Array2::<f64>::zeros((n_active, m));
        let mut row_scores = Array2::<f64>::zeros((n_active, m));
        let mut weights = Array1::<f64>::zeros(n_active);
        for (slot, &row) in active.iter().enumerate() {
            let a_ik = assignments[row][atom_idx];
            let w_i = a_ik * a_ik;
            weights[slot] = w_i;
            for col in 0..m {
                design[[slot, col]] = atom.basis_values[[row, col]];
                // Leading latent axis (axis 0) is the atom's primary coordinate;
                // it is the one the average-derivative functional integrates.
                derivative_design[[slot, col]] = atom.basis_jacobian[[row, col, 0]];
            }
            // Partial residual on channel j, then the inner-smooth working
            // response z_i = e_i / a_ik so that w_i (z_i − Φᵀβ) = a_ik r_i.
            let e_i = target[[row, j_lead]] - fitted[[row, j_lead]]
                + a_ik * decoded[[row, atom_idx, j_lead]];
            let mu_hat = design.row(slot).dot(&beta);
            let z_i = e_i / a_ik;
            let res_i = z_i - mu_hat;
            // Gaussian-identity score s_i = −w_i res_i Φ_i / φ.
            let scale = -w_i * res_i / dispersion;
            for col in 0..m {
                row_scores[[slot, col]] = scale * design[[slot, col]];
            }
        }

        // Penalized inner Hessian H = ΦᵀWΦ + S̃_k.
        let mut xtwx = Array2::<f64>::zeros((m, m));
        for slot in 0..n_active {
            let w_i = weights[slot];
            for a in 0..m {
                let xa = design[[slot, a]];
                if xa == 0.0 {
                    continue;
                }
                for b in 0..m {
                    xtwx[[a, b]] += w_i * xa * design[[slot, b]];
                }
            }
        }
        let penalty = atom.smooth_penalty().clone();
        if penalty.dim() != (m, m) {
            return Err(format!(
                "build_atom_inner_fit: atom {atom_idx} smooth penalty {:?} != ({m}, {m})",
                penalty.dim()
            ));
        }
        let penalized_hessian = &xtwx + &penalty;

        // SPD prerequisite: the inner penalized Hessian must factor, else the
        // atom's inner-smooth fit is degenerate and no report is producible.
        if penalized_hessian.cholesky(Side::Lower).is_err() {
            return Ok(None);
        }

        // Peak (largest fitted |g_k| on channel j) and mode (largest assignment
        // mass) design rows, over the active set.
        let mut peak_slot = 0usize;
        let mut peak_val = -1.0_f64;
        let mut mode_slot = 0usize;
        let mut mode_mass = -1.0_f64;
        for (slot, &row) in active.iter().enumerate() {
            let g_val = design.row(slot).dot(&beta).abs();
            if g_val > peak_val {
                peak_val = g_val;
                peak_slot = slot;
            }
            let mass = assignments[row][atom_idx];
            if mass > mode_mass {
                mode_mass = mass;
                mode_slot = slot;
            }
        }
        let peak_design_row = design.row(peak_slot).to_owned();
        let mode_design_row = design.row(mode_slot).to_owned();

        Ok(Some(crate::identifiability::AtomInnerFit {
            design,
            derivative_design,
            beta,
            penalty,
            penalized_hessian,
            row_scores,
            weights,
            peak_design_row,
            mode_design_row,
        }))
    }

    /// Profile the Gaussian reconstruction dispersion at the current seed
    /// state. This is the scale used to make SAE penalty seeds dimensionless
    /// before the outer rho search starts.
    pub fn seed_reconstruction_dispersion(
        &self,
        target: ArrayView2<'_, f64>,
    ) -> Result<f64, String> {
        let fitted = self.try_fitted()?;
        if fitted.dim() != target.dim() {
            return Err(format!(
                "SaeManifoldTerm::seed_reconstruction_dispersion: fitted {:?} != target {:?}",
                fitted.dim(),
                target.dim()
            ));
        }
        let n_scalar = (target.nrows() * target.ncols()).max(1) as f64;
        let mut rss = 0.0_f64;
        for row in 0..target.nrows() {
            for col in 0..target.ncols() {
                let r = target[[row, col]] - fitted[[row, col]];
                rss += r * r;
            }
        }
        if !rss.is_finite() || rss < 0.0 {
            return Err(format!(
                "SaeManifoldTerm::seed_reconstruction_dispersion: non-finite seed RSS {rss}"
            ));
        }
        let residual_dispersion = rss / n_scalar;
        if residual_dispersion > 0.0 {
            return Ok(residual_dispersion);
        }
        // An exactly reconstructed seed has no residual scale. The null
        // reconstruction's dispersion, the target's energy per scalar, is the same
        // quantity with no atom fitted, so the penalty seeds stay dimensionless.
        let null_dispersion = target.iter().map(|value| value * value).sum::<f64>() / n_scalar;
        if null_dispersion > 0.0 {
            Ok(null_dispersion)
        } else {
            Err(
                "SaeManifoldTerm::seed_reconstruction_dispersion: an all-zero target has no \
                 dispersion scale"
                    .to_string(),
            )
        }
    }

    /// Install per-row design honesty weights (#991) — the `1/π` inclusion
    /// corrections of a designed corpus subsample (see the field docs on
    /// `row_loss_weights` for exactly where they enter the objective).
    ///
    /// Weights must be finite and nonnegative, with positive total mass and one
    /// value per term row. Exact zeros represent rows excluded by a designed
    /// estimation split; no numerical epsilon is substituted for zero. They
    /// are self-normalized to mean `1.0` over the positive-weight (live) rows
    /// here (only the *relative* design correction matters at the fitted
    /// sample size; the absolute `n/budget` scale would silently inflate the
    /// dispersion estimate against the sample-sized dof). The live rows are
    /// the fitted sample: `fitted_response_scalar_counts` counts exactly them,
    /// so the total mass is `Σw = n_live` and a 0/1 estimation mask is stored
    /// as exactly 0/1. Averaging over the excluded rows as well would scale
    /// every live row by `n / n_live`, inflating the likelihood dispersion and
    /// the data-versus-penalty balance by that factor. Weights that are
    /// identically equal after normalization (an exact full pass, or any
    /// uniform design) are stored as `None`, so the unweighted path stays
    /// bit-for-bit identical rather than "multiplied by 1.0".
    pub fn set_row_loss_weights(&mut self, weights: Vec<f64>) -> Result<(), String> {
        // The reciprocal of `with_crosscoder_blocks`'s refusal: block pricing
        // snapshots a full-N pristine copy and prices the Jacobian at the full
        // row count, so engaging a row subsample AFTER pricing is installed
        // would desync the two silently (#2231 stage-1 deferral, both ways).
        if self.crosscoder_pricing_spans.is_some() {
            return Err(
                "SaeManifoldTerm::set_row_loss_weights: crosscoder block pricing is installed; \
                 the #991 row-subsample and block pricing are mutually exclusive (stage 1)"
                    .to_string(),
            );
        }
        if weights.len() != self.n_obs() {
            return Err(format!(
                "SaeManifoldTerm::set_row_loss_weights: {} weights for {} rows",
                weights.len(),
                self.n_obs()
            ));
        }
        if weights.is_empty() {
            self.row_loss_weights = None;
            return Ok(());
        }
        if !weights.iter().all(|w| w.is_finite() && *w >= 0.0) || !weights.iter().any(|w| *w > 0.0)
        {
            return Err(
                "SaeManifoldTerm::set_row_loss_weights: weights must be finite, nonnegative, \
                 and contain positive total mass"
                    .to_string(),
            );
        }
        let first = weights[0];
        if weights.iter().all(|w| *w == first) {
            // Uniform design (full pass, or flat measure): the normalized
            // weight is exactly 1 everywhere — take the unweighted path.
            self.row_loss_weights = None;
            return Ok(());
        }
        // Normalize over the live rows only: a zero-weight row is outside the
        // fitted sample and must not dilute the mean.
        let live_rows = weights.iter().filter(|w| **w > 0.0).count();
        let mean = weights.iter().sum::<f64>() / live_rows as f64;
        self.row_loss_weights = Some(weights.into_iter().map(|w| w / mean).collect());
        Ok(())
    }

    /// The installed design honesty weights (mean 1 over the positive-weight
    /// rows), `None` on the exact unweighted path.
    pub fn row_loss_weights(&self) -> Option<&[f64]> {
        self.row_loss_weights.as_deref()
    }

    /// Drop any installed per-row reconstruction weights, returning the term to
    /// the exact unweighted (full-pass) path. Used by the #997 structure-search
    /// wiring to clear the internal estimation/evaluation mask off the adopted
    /// term before the payload reconstruction is read over all rows.
    pub fn clear_row_loss_weights(&mut self) {
        self.row_loss_weights = None;
    }

    /// Install the single per-row [`RowMetric`](gam_problem::RowMetric)
    /// that both the reconstruction likelihood and the isometry gauge read.
    /// Installing per-row output-Fisher factors here flips the provenance to
    /// `OutputFisher` *and* is the only way the gauge acquires a non-identity
    /// weight, so the two inner products cannot diverge. Passing a Euclidean
    /// metric (or never calling this) keeps the bit-identical isotropic path.
    ///
    /// The metric's row count and output dimension must match the term.
    pub fn set_row_metric(&mut self, metric: gam_problem::RowMetric) -> Result<(), String> {
        if metric.n_rows() != self.n_obs() {
            return Err(format!(
                "SaeManifoldTerm::set_row_metric: metric has {} rows but term has {}",
                metric.n_rows(),
                self.n_obs()
            ));
        }
        if metric.p_out() != self.output_dim() {
            return Err(format!(
                "SaeManifoldTerm::set_row_metric: metric output dim {} but term has {}",
                metric.p_out(),
                self.output_dim()
            ));
        }
        self.row_metric = Some(metric);
        Ok(())
    }

    /// #2023 C4 — install a Tier-0 shared mean μ (the manifold analogue of
    /// [`crate::tiered::Tier0Mean`]). Once set, `Self::try_fitted_with_rho` adds
    /// μ back to the assembled per-atom reconstruction, so the atoms only ever
    /// need to explain the DE-MEANED target `Z − μ`. Pass a length-`p` vector;
    /// mismatched length is rejected. Passing the column-mean of the fit target
    /// moves the global DC out of the K per-atom intercepts into ONE shared mean —
    /// structurally removing the
    /// co-collapse-to-mean incentive (a pure DC-constant decoder then reconstructs
    /// a constant that the de-meaned target no longer contains, so it earns zero
    /// EV and is priced at realised rank 0 by the rank charge — unrepresentable as
    /// a survivor by construction).
    pub fn set_tier0_mean(&mut self, mean: Array1<f64>) -> Result<(), String> {
        let p = self.output_dim();
        if mean.len() != p {
            return Err(format!(
                "SaeManifoldTerm::set_tier0_mean: mean length {} must equal output_dim {p}",
                mean.len()
            ));
        }
        if !mean.iter().all(|v| v.is_finite()) {
            return Err("SaeManifoldTerm::set_tier0_mean: mean must be finite".to_string());
        }
        self.tier0_mean = Some(mean);
        Ok(())
    }

    /// #2023 C4 — the installed Tier-0 shared mean, or `None` on the historical
    /// (no-de-meaning) path. Round-trips with [`Self::set_tier0_mean`].
    pub fn tier0_mean(&self) -> Option<&Array1<f64>> {
        self.tier0_mean.as_ref()
    }

    /// Tier-0 per-column scale σ (input standardization). The fit runs on
    /// `(Z − μ)/σ`; every reconstruction lifts back `x̂ = μ + σ ⊙ x̂_internal`.
    /// Standardization is a CONDITIONING fix at the model level: with no column
    /// equilibration anywhere in the fit path, raw activation targets carry
    /// measured column-norm spreads of ~1e4 (joint Hessian κ ≈ 1e8, #2015),
    /// which sets the linear contraction rate of the majorized inner solver —
    /// the direct driver of the "~1e3 iterations then refusal" wall. Each σ_c
    /// must be finite and positive.
    pub fn set_tier0_scale(&mut self, scale: Array1<f64>) -> Result<(), String> {
        let p = self.output_dim();
        if scale.len() != p {
            return Err(format!(
                "SaeManifoldTerm::set_tier0_scale: scale length {} must equal output_dim {p}",
                scale.len()
            ));
        }
        if !scale.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err(
                "SaeManifoldTerm::set_tier0_scale: scale must be finite and positive".to_string(),
            );
        }
        self.tier0_scale = Some(scale);
        Ok(())
    }

    /// The installed Tier-0 per-column scale, or `None` on the historical
    /// (unstandardized) path. Round-trips with [`Self::set_tier0_scale`].
    pub fn tier0_scale(&self) -> Option<&Array1<f64>> {
        self.tier0_scale.as_ref()
    }

    /// #2822 — take the installed tier-0 frame off the term. The term is left in its fit frame, so its
    /// reconstructions no longer lift. Round-trips with [`Self::install_tier0_frame`].
    pub(crate) fn detach_tier0_frame(&mut self) -> SaeTier0Frame {
        SaeTier0Frame {
            mean: self.tier0_mean.take(),
            scale: self.tier0_scale.take(),
        }
    }

    /// #2822 — install a tier-0 frame, validating each part as [`Self::set_tier0_mean`] and
    /// [`Self::set_tier0_scale`] do.
    pub(crate) fn install_tier0_frame(&mut self, frame: SaeTier0Frame) -> Result<(), String> {
        if let Some(mean) = frame.mean {
            self.set_tier0_mean(mean)?;
        }
        if let Some(scale) = frame.scale {
            self.set_tier0_scale(scale)?;
        }
        Ok(())
    }

    /// #2023 C4 — lift an assembled `Σ_k a_k g_k` reconstruction from the
    /// internal (standardized, de-meaned) frame back to raw-target space, in
    /// place: `x̂ ← μ + σ ⊙ x̂`. A strict no-op on the historical path
    /// (`tier0_mean == None`, `tier0_scale == None`), so every reconstruction
    /// entry point can call it unconditionally and stay bit-for-bit unchanged
    /// when Tier-0 is inactive. The scale multiplies BEFORE the mean adds —
    /// the fit frame is `(Z − μ)/σ`, so the inverse is `σ·x̂ + μ`.
    pub(crate) fn add_tier0_mean_inplace(&self, out: &mut Array2<f64>) {
        lift_tier0_reconstruction(out, self.tier0_mean.as_ref(), self.tier0_scale.as_ref());
    }

    /// Per-atom effective sample size `N_eff,k = Σ_i w_{ik}²` read through the
    /// shared [`SupportMeasure`] — the occupancy-aware Fisher information a gated
    /// atom k actually accumulates. This is the honest BIC/Laplace log-sample-size
    /// for the #2a rank charge (NOT the global row count `n_obs`): a row on which
    /// atom k's support is OFF contributes `w²=0`, so appending such rows leaves
    /// `N_eff,k` — and hence atom k's charge — unchanged (inert-row invariance).
    /// Matches the `ri.n_eff` the #9 streaming log-det pass accumulates.
    pub(crate) fn per_atom_effective_sample_size(&self) -> Vec<f64> {
        (0..self.k_atoms())
            .map(|k| {
                SupportMeasure::from_assignment(&self.assignment, k)
                    .map(|support| support.fisher_n())
                    .expect("term assignment shape must match atom count")
            })
            .collect()
    }

    /// Raw output-frame residual energy used by the decoder-disappearance
    /// certificate. The typed result exposes the identical positive reduction
    /// as either a sum (EV telemetry) or mean square (the certificate), avoiding
    /// a second `N×p` pass. Keeping it beside the certificate prevents row loss
    /// weights or a likelihood-whitening metric from being compared with an
    /// unweighted decoder Gram.
    pub(crate) fn residual_energy_for_vanishing(
        &self,
        residual: ArrayView2<'_, f64>,
    ) -> Result<VanishingResidualEnergy, String> {
        if residual.dim() != (self.n_obs(), self.output_dim()) {
            return Err(format!(
                "decoder-vanishing residual shape {:?} does not match ({}, {})",
                residual.dim(),
                self.n_obs(),
                self.output_dim(),
            ));
        }
        let scalar_count = self.n_obs().checked_mul(self.output_dim()).ok_or_else(|| {
            "decoder-vanishing residual scalar count overflowed usize".to_string()
        })?;
        if scalar_count == 0 {
            return Err("decoder-vanishing residual scalar count is zero".to_string());
        }
        let mut sum_squares = 0.0_f64;
        for &value in residual.iter() {
            if !value.is_finite() {
                return Err("decoder-vanishing residual must be finite".to_string());
            }
            sum_squares += value * value;
        }
        if !sum_squares.is_finite() {
            return Err("decoder-vanishing residual squared norm is not finite".to_string());
        }
        Ok(VanishingResidualEnergy {
            sum_squares,
            scalar_count,
        })
    }

    /// Certify decoder disappearance without consulting the joint inverse.
    ///
    /// The atom's mean per-scalar reconstruction energy is bounded by
    /// `S_k = tr(G_k) ||D_k||_F^2 / (N p)` because `G_k` is positive semidefinite.
    /// The trace and decoder norm are positive reductions, so their
    /// accumulated floating-point error is bounded with the standard
    /// `γ_s = sε/(1-sε)` model.
    ///
    /// Removing the atom can change mean residual energy by at most
    /// `2 sqrt(R S_k) + S_k`, including the residual–decoder cross term. The
    /// largest signal whose complete perturbation fits inside the independently
    /// derived `γ_{3Np+2}` residual backward-error envelope `δ_R` is
    /// `S_* = (δ_R / (sqrt(R + δ_R) + sqrt(R)))²`. An atom vanishes only when
    /// its inflated signal upper bound is at most `S_*`. This makes "vanished"
    /// mean numerically unobservable at this exact fitted state, rather than
    /// `signal <= c·noise` for an arbitrary constant `c`.
    ///
    /// If a sound `γ_s` cannot be formed, returns
    /// [`VanishedAtomsProof::Unavailable`] rather than silently declaring the
    /// atom live. This one-sided certificate belongs before ARD EDF: the null
    /// stratum makes the joint decoder mode degenerate, while disappearance
    /// itself depends only on the fitted function image and likelihood scale.
    pub(crate) fn vanished_atoms_from_signal_upper_bound(
        &self,
        grams: &[Array2<f64>],
        n_eff: &[f64],
        residual_mean_square: f64,
    ) -> Result<VanishedAtomsProof, String> {
        if grams.len() != self.k_atoms() || n_eff.len() != self.k_atoms() {
            return Err(format!(
                "vanished_atoms_from_signal_upper_bound: expected {} Gram/sample blocks; got {} and {}",
                self.k_atoms(),
                grams.len(),
                n_eff.len(),
            ));
        }
        if !(residual_mean_square.is_finite() && residual_mean_square >= 0.0) {
            return Err(format!(
                "vanished_atoms_from_signal_upper_bound: residual mean square must be finite and non-negative; got {residual_mean_square}"
            ));
        }

        let n = self.n_obs();
        let p = self.output_dim();
        let scalar_count = n.checked_mul(p);
        let Some(scalar_count) = scalar_count else {
            return Ok(VanishedAtomsProof::Unavailable {
                reason: "residual scalar count overflowed usize".to_string(),
            });
        };
        if scalar_count == 0 {
            return Ok(VanishedAtomsProof::Unavailable {
                reason: "residual scalar count is zero".to_string(),
            });
        }
        let residual_operations = scalar_count
            .checked_mul(3)
            .and_then(|count| count.checked_add(2));
        let Some(residual_operations) = residual_operations else {
            return Ok(VanishedAtomsProof::Unavailable {
                reason: "residual reduction operation count overflowed usize".to_string(),
            });
        };
        let Some(residual_gamma) = floating_point_accumulation_gamma(residual_operations) else {
            return Ok(VanishedAtomsProof::Unavailable {
                reason: format!(
                    "residual reduction has {residual_operations} rounded operations, so k*u >= 1"
                ),
            });
        };
        let residual_scale_upper = if residual_mean_square == 0.0 {
            0.0
        } else {
            residual_mean_square / (1.0 - residual_gamma)
        };
        let residual_roundoff_floor = residual_gamma * residual_scale_upper;
        if !residual_roundoff_floor.is_finite() {
            return Ok(VanishedAtomsProof::Unavailable {
                reason: "residual backward-error floor is not finite".to_string(),
            });
        }
        let signal_vanish_boundary = if residual_roundoff_floor == 0.0 {
            0.0
        } else {
            let relative_amplitude = residual_gamma / ((1.0 + residual_gamma).sqrt() + 1.0);
            residual_scale_upper * relative_amplitude * relative_amplitude
        };
        if !signal_vanish_boundary.is_finite() {
            return Ok(VanishedAtomsProof::Unavailable {
                reason: "derived decoder-signal vanish boundary is not finite".to_string(),
            });
        }

        let mut vanished = Vec::new();
        let mut signal_upper_bounds = Vec::with_capacity(self.k_atoms());
        for atom in 0..self.k_atoms() {
            let gram = &grams[atom];
            let decoder = self.atoms[atom].decoder_coefficients();
            let m = decoder.nrows();
            if gram.dim() != (m, m) {
                return Err(format!(
                    "vanished_atoms_from_signal_upper_bound: atom {atom} Gram {:?} does not match decoder basis width {m}",
                    gram.dim(),
                ));
            }
            if gram
                .iter()
                .chain(decoder.iter())
                .any(|value| !value.is_finite())
            {
                return Err(format!(
                    "vanished_atoms_from_signal_upper_bound: atom {atom} Gram and decoder must be finite"
                ));
            }
            let occupancy = n_eff[atom];
            if !(occupancy.is_finite() && occupancy >= 0.0) {
                return Err(format!(
                    "vanished_atoms_from_signal_upper_bound: atom {atom} effective sample size must be finite and non-negative; got {occupancy}"
                ));
            }
            if occupancy == 0.0 {
                vanished.push(atom);
                signal_upper_bounds.push(0.0);
                continue;
            }
            if decoder.iter().all(|value| *value == 0.0) {
                vanished.push(atom);
                signal_upper_bounds.push(0.0);
                continue;
            }

            let mut gram_trace = 0.0_f64;
            for axis in 0..m {
                let diagonal = gram[[axis, axis]];
                if diagonal < 0.0 {
                    return Err(format!(
                        "vanished_atoms_from_signal_upper_bound: atom {atom} Gram diagonal \
                         {axis} is negative ({diagonal})"
                    ));
                }
                gram_trace += diagonal;
            }
            let decoder_frobenius_squared = decoder.iter().map(|value| value * value).sum::<f64>();
            if gram_trace == 0.0 {
                return Ok(VanishedAtomsProof::Unavailable {
                    reason: format!(
                        "atom {atom} has positive occupancy and a nonzero decoder but its \
                         computed Gram trace is zero"
                    ),
                });
            }
            if decoder_frobenius_squared == 0.0 {
                return Ok(VanishedAtomsProof::Unavailable {
                    reason: format!(
                        "atom {atom} has nonzero decoder coefficients whose squared norm \
                         underflowed to zero"
                    ),
                });
            }
            let state_operations = n
                .checked_mul(m)
                .and_then(|count| count.checked_mul(4))
                .and_then(|count| {
                    n.checked_mul(3)
                        .and_then(|occupancy_ops| count.checked_add(occupancy_ops))
                })
                .and_then(|count| {
                    m.checked_mul(p)
                        .and_then(|mp| mp.checked_mul(2))
                        .and_then(|decoder_ops| count.checked_add(decoder_ops))
                })
                .and_then(|count| count.checked_add(m))
                .and_then(|count| count.checked_add(8));
            let Some(state_operations) = state_operations else {
                return Ok(VanishedAtomsProof::Unavailable {
                    reason: format!("atom {atom} signal-bound operation count overflowed usize"),
                });
            };
            let Some(state_gamma) = floating_point_accumulation_gamma(state_operations) else {
                return Ok(VanishedAtomsProof::Unavailable {
                    reason: format!(
                        "atom {atom} signal bound has {state_operations} rounded operations, so k*u >= 1"
                    ),
                });
            };
            let raw_signal_upper_bound =
                gram_trace * decoder_frobenius_squared / scalar_count as f64;
            if raw_signal_upper_bound == 0.0 {
                return Ok(VanishedAtomsProof::Unavailable {
                    reason: format!("atom {atom} gated-signal bound underflowed to zero"),
                });
            }
            let signal_upper_bound = raw_signal_upper_bound / (1.0 - state_gamma);
            if !signal_upper_bound.is_finite() {
                return Err(format!(
                    "vanished_atoms_from_signal_upper_bound: atom {atom} signal upper bound is not finite"
                ));
            }
            signal_upper_bounds.push(signal_upper_bound);
            if signal_upper_bound <= signal_vanish_boundary {
                vanished.push(atom);
            }
        }
        Ok(VanishedAtomsProof::Certified {
            atoms: VanishedAtoms::from_slots(vanished),
            signal_upper_bounds: signal_upper_bounds.into_boxed_slice(),
            residual_scale_upper,
            residual_roundoff_floor,
            signal_vanish_boundary,
        })
    }

    /// Shared rank-charge DOF core (#11): `d_eff_k = rank_eff_k · basis_edf_k` from the
    /// PRE-ACCUMULATED per-atom Grams `grams[k] = Φ_kᵀdiag(a_k²)Φ_k` and effective sample
    /// sizes `n_eff[k] = Σ_row a_k²`. Split out of the dense per-atom rank pricing so the
    /// dense path (grams from `self`) and the #9 streaming path (grams accumulated over
    /// `materialize_chunk` chunks) price the atom IDENTICALLY — only the Gram source
    /// differs. Reads only the persisted `decoder_coefficients`/`smooth_penalty`, never
    /// `basis_values` (absent under streaming).
    pub(crate) fn rank_dof_from_grams(
        &self,
        grams: &[Array2<f64>],
        n_eff: &[f64],
        rho: &SaeManifoldRho,
        dispersion_r: f64,
    ) -> Result<RankChargePricing, String> {
        self.assignment.validate_rho_domain(rho)?;
        let lam = rho.lambda_smooth_vec()?;
        // Fixed noise floor R = residual variance (dispersion), as measured. A
        // non-finite or negative dispersion is refused by
        // `validate_rank_charge_problem` rather than replaced by a floor.
        let r_floor = dispersion_r;
        let p_out = self.output_dim() as f64;
        let mut dof = Vec::with_capacity(self.k_atoms());
        let mut chargeable_rank = Vec::with_capacity(self.k_atoms());
        for k in 0..self.k_atoms() {
            // Each atom is priced through the shared `realised_rank_charge_dof` core
            // (the SAME fn the #2023 migration gate uses), so dense, #9 streaming, and
            // the tier PROMOTE/DEMOTE sites all adjudicate in one currency.
            let n_eff_k = *n_eff.get(k).ok_or_else(|| {
                format!("rank_dof_from_grams: missing effective sample size for atom {k}")
            })?;
            let lam_k = lam[k];
            let stratum = realised_rank_charge_stratum(
                &grams[k],
                self.atoms[k].decoder_coefficients(),
                n_eff_k,
                p_out,
                r_floor,
                lam_k,
                Some(self.atoms[k].smooth_penalty()),
            )
            .map_err(|e| format!("rank_dof_from_grams: atom {k}: {e}"))?;
            dof.push(stratum.production_dof());
            chargeable_rank.push(stratum.production_chargeable_rank());
        }
        Ok(RankChargePricing {
            dof,
            chargeable_rank,
        })
    }

    /// Rung-2 — attach the behavioral data block, declaring this an augmented
    /// two-block term. Validates that the block's augmented output width
    /// `p_x + p_y` equals the term's actual `output_dim()` (the caller must have
    /// built the atoms at the augmented width) and that its row count matches, so
    /// the descriptor cannot silently disagree with the decoders it describes.
    pub fn set_behavior_block(
        &mut self,
        block: crate::manifold::BehaviorBlock,
    ) -> Result<(), String> {
        if block.augmented_dim() != self.output_dim() {
            return Err(format!(
                "SaeManifoldTerm::set_behavior_block: block augmented width p_x+p_y = {} but the \
                 term's output_dim is {} (atoms must be built at the augmented width)",
                block.augmented_dim(),
                self.output_dim()
            ));
        }
        if block.target.nrows() != self.n_obs() {
            return Err(format!(
                "SaeManifoldTerm::set_behavior_block: behavior target has {} rows but term has {}",
                block.target.nrows(),
                self.n_obs()
            ));
        }
        self.behavior = Some(block);
        Ok(())
    }

    /// Rung-2 — the behavioral data block, if this is a two-block term.
    pub fn behavior_block(&self) -> Option<&crate::manifold::BehaviorBlock> {
        self.behavior.as_ref()
    }

    /// The installed per-row metric, if any. `None` ⇒ Euclidean / isotropic.
    /// Consumed by the gauge wiring (to build the matching `WeightField`) and by
    /// Object 4 (to read the [`MetricProvenance`](gam_problem::MetricProvenance)).
    pub fn row_metric(&self) -> Option<&gam_problem::RowMetric> {
        self.row_metric.as_ref()
    }

    /// The per-row inner product the additive diagnostics read through: the
    /// installed [`RowMetric`](gam_problem::RowMetric) when one
    /// was set (output-Fisher harvest present), otherwise a freshly-built
    /// Euclidean metric of the term's own `(n_obs, output_dim)` shape. Either way
    /// a metric always exists, so the diagnostics are never gated by a flag — the
    /// Euclidean fallback is the bit-identical isotropic path.
    pub(crate) fn diagnostic_metric(&self) -> Result<gam_problem::RowMetric, String> {
        match self.row_metric() {
            Some(metric) => Ok(metric.clone()),
            None => gam_problem::RowMetric::euclidean(self.n_obs(), self.output_dim()),
        }
    }

    /// Build the additive post-fit diagnostic report for this fitted term: the
    /// two-score per-atom [`AtomTwoLensReport`](crate::inference::atom_lens::AtomTwoLensReport)
    /// (presence / behavioral coupling / discrepancy) and the residual-gauge
    /// [`ResidualGaugeReport`](crate::identifiability::ResidualGaugeReport)
    /// certificate.
    ///
    /// Both reports are read through the same single metric
    /// (`Self::diagnostic_metric`): under a Euclidean / no-harvest provenance
    /// the lens coupling is `None` and the gauge is certified under Euclidean
    /// provenance — never an error, never gated by a flag (magic-by-default,
    /// mirroring the metric selection itself).
    ///
    /// `per_atom_ard_variances`, when supplied, is one ARD variance vector per
    /// atom (length = `latent_dim_k`), threaded into the certificate's
    /// equal-ARD-rotation detection. `None` (or a per-atom `None`) ⇒ no ARD prior
    /// on that atom. `isometry_pin_active` records whether an isometry gauge
    /// penalty was installed on the fit: `false` escalates the certificate to the
    /// `diffeomorphism-unpinned` verdict (the honest "no metric pin" statement),
    /// exactly as the certificate's own escalation flag specifies.
    ///
    /// Pure read: it never mutates the term, never touches a loss / criterion /
    /// penalty / optimizer state.
    pub fn fit_diagnostics_report(
        &self,
        per_atom_ard_variances: Option<&[Option<Array1<f64>>]>,
        isometry_pin_active: bool,
        reconstruction_dispersion: Option<f64>,
        fitted: ArrayView2<'_, f64>,
        assignments_override: Option<ArrayView2<'_, f64>>,
    ) -> Result<SaeManifoldFitDiagnostics, String> {
        if fitted.dim() != (self.n_obs(), self.output_dim()) {
            return Err(format!(
                "fit_diagnostics_report: fitted shape {:?} must be ({}, {})",
                fitted.dim(),
                self.n_obs(),
                self.output_dim()
            ));
        }
        if let Some(view) = assignments_override {
            let n = self.n_obs();
            let k = self.k_atoms();
            if view.dim() != (n, k) {
                return Err(format!(
                    "fit_diagnostics_report: assignments_override shape {:?} must be ({n}, {k})",
                    view.dim()
                ));
            }
        }
        let metric = self.diagnostic_metric()?;
        let atom_two_lens =
            crate::inference::atom_lens::atom_two_lens(self, &metric, assignments_override)?;

        let (certificate_model, curvature_source): (_, ResidualGaugeCurvatureSource) =
            self.to_residual_gauge_model(metric, per_atom_ard_variances, isometry_pin_active)?;
        // #998: within-atom gauge families are certified on their EXACT orbits
        // in the model's own (decoder, coordinate) parameter space — compensated
        // symmetries are data-nulls by construction there, no lowering-error
        // calibration involved. This now holds whether or not an isometry pin is
        // active:
        //   * pin INACTIVE ⇒ the orbit verdict is the data residual alone (no
        //     penalty operator);
        //   * pin ACTIVE ⇒ the orbit verdict adds the isometry pin's orbit-space
        //     curvature through an [`OrbitPenaltyOperator`] lowered from the
        //     atom's second jet `Φ''` (the pullback-metric change along the orbit
        //     differentiates `J = Φ'B` through `t`). A model-class symmetry that
        //     preserves the metric stays a certified freedom; a non-isometric
        //     orbit (a basis not closed under the action) is genuinely pinned.
        // The relative-curvature fraction `cost/stiffness²` is invariant to the
        // pin strength μ (both faces scale with μ), so the operator is built at a
        // canonical unit weight. An atom whose basis exposes no analytic second
        // jet supplies no operator and falls back to the data residual — never an
        // error. Magic-by-default either way: the choice is derived from the fit,
        // never a flag.
        let views = self.atom_parameter_views(isometry_pin_active)?;
        let ops: Vec<Option<crate::identifiability::OrbitPenaltyOperator>> = if isometry_pin_active
        {
            views
                .iter()
                .map(|view| {
                    view.as_ref().and_then(|v| {
                        crate::identifiability::isometry_orbit_penalty_operator(v, 1.0)
                    })
                })
                .collect()
        } else {
            (0..self.k_atoms()).map(|_| None).collect()
        };
        // ONE entry point for both branches (#2757). The pin used to route
        // through an exact-gauge entry that rebuilt the curvature root from
        // the model's retained per-row Jacobian blocks — an object a factor of
        // `p` denser than the data it holds. Both branches now stream the same
        // structured curvature, with the pin's rows carried alongside the
        // output-coordinate blocks.
        let residual_gauge = match curvature_source {
            ResidualGaugeCurvatureSource::Stored(curvature) => {
                crate::identifiability::residual_gauge_exact_from_curvature(
                    &certificate_model,
                    &views,
                    &ops,
                    curvature,
                )?
            }
            // #2757 — the coupling-metric branch reads `H` as an operator. The
            // operator borrows THIS term, so it is built here rather than being
            // carried out of `to_residual_gauge_model`: what it streams is the
            // fitted decoder's own Jacobians, through the identical
            // `fill_row_frame_jacobian` the materializing builder uses, so the
            // two routes cannot describe two curvatures.
            ResidualGaugeCurvatureSource::Streamed {
                ref layout,
                ref dense_rows,
                root_rows,
            } => {
                let operator =
                    super::streamed_frame_curvature::StreamedFrameCurvatureOperator::new(
                    self,
                    &certificate_model.metric,
                    layout,
                    dense_rows,
                    root_rows,
                )?;
                crate::identifiability::residual_gauge_exact_from_streamed(
                    &certificate_model,
                    &views,
                    &ops,
                    &operator,
                )?
            }
        };

        // #1097: per-atom Riesz-debiased functional point summaries, read
        // straight off the certificate model — which carries
        // each atom's `inner_fit` snapshot when the caller harvested it via
        // [`Self::set_atom_inner_fits`] before this report. Atoms without a
        // harvested inner fit degrade their inference fields to `None` inside
        // `atom_inference_reports`, so this is always populated (one entry per
        // atom) and never gated by a flag.
        let atom_inference = crate::identifiability::atom_inference_reports(&certificate_model);

        // The three remaining certificates are per-ATOM and mutually independent:
        // each reads only `&self` and its own atom index, writes only its own
        // slot, and performs no cross-atom reduction. They were three serial
        // `map`s, which is the "~1.0 of 16 cores" #2757's body records against
        // this function — and the topology audit alone measures ~17 s per atom
        // at a full-support cover, so the serial sweep is `K` × that.
        //
        // `atom_certificates_in_parallel` runs them over atoms with an indexed
        // collect, so the output vector is in atom order and every element is
        // computed by the identical serial arithmetic — bit-identical to the
        // sweep it replaces, not merely equal in distribution. The nesting guard
        // keeps a caller already inside a parallel region on the serial path so
        // the outer region keeps its cores.
        let k_atoms = self.k_atoms();

        // #2081 — per-atom coordinate-fidelity certificate (uniformity + arc-length
        // defect). Always populated (one entry per atom, `None` for non-`d = 1`
        // charts), never dispersion-gated: coordinate quality does not depend on the
        // reconstruction dispersion the incoherence report needs.
        let coordinate_fidelity = atom_certificates_in_parallel(k_atoms, |atom_idx| {
                atom_coordinate_fidelity(self, atom_idx)
            })
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?;

        // #2518 item 2 — per-atom decoded-image embeddedness certificate. Every
        // other per-atom certificate here is infinitesimal or reparameterization
        // shaped, so a decoder that wraps its ambient loop twice passes all of
        // them while every encode fiber has two points; this is the global read
        // that sees it. One entry per atom, `None` for atoms outside the `d = 1`
        // periodic family, and — like the fidelity report — a pure read that
        // feeds nothing back into the loss or criterion.
        let decoder_embeddedness = atom_certificates_in_parallel(k_atoms, |atom_idx| {
                atom_decoder_embeddedness(self, atom_idx)
            })
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?;

        // Reviewer-F3 persistent-homology topology audit (one entry per atom,
        // `None` for caller-supplied or under-sampled atoms). A pure read of the
        // fitted decoder image and shared soft support measure; never gated by a flag and
        // feeds nothing back into the loss/criterion.
        let topology_persistence = atom_certificates_in_parallel(k_atoms, |atom_idx| {
                atom_topology_persistence(self, atom_idx)
            });

        Ok(SaeManifoldFitDiagnostics {
            atom_two_lens,
            residual_gauge,
            incoherence_report: match reconstruction_dispersion.or(self.certificate_dispersion) {
                Some(dispersion) => Some(dictionary_incoherence_report_with_dispersion(
                    self, dispersion, fitted,
                )?),
                None => None,
            },
            atom_inference,
            coordinate_fidelity,
            decoder_embeddedness,
            topology_persistence,
        })
    }

    /// Build the trust-diagnostics producer for the Python `diagnostics` block.
    ///
    /// `assignments` is the exact matrix used by reconstruction. Each atom's
    /// support is read through [`SupportMeasure`] so the
    /// trust scores use the same occupancy/effective-N convention as coordinate
    /// fidelity, persistence, and rank charge.
    pub fn trust_diagnostics_report(
        &self,
        assignments: ArrayView2<'_, f64>,
    ) -> Result<SaeTrustDiagnostics, String> {
        let n = self.n_obs();
        let k_atoms = self.k_atoms();
        if assignments.dim() != (n, k_atoms) {
            return Err(format!(
                "trust_diagnostics_report: assignments shape {:?} must be ({n}, {k_atoms})",
                assignments.dim()
            ));
        }
        if !assignments.iter().all(|v| v.is_finite()) {
            return Err("trust_diagnostics_report: assignments must be finite".to_string());
        }
        let metric = self.diagnostic_metric()?;
        let mut atoms = Vec::with_capacity(k_atoms);
        let mut atom_trust = Vec::with_capacity(k_atoms);
        for (atom_idx, atom) in self.atoms.iter().enumerate() {
            let support = SupportMeasure::from_assignment_matrix(assignments, atom_idx)?;
            let active_token_count = support.positive_rows().len();
            let coverage = if n > 0 { support.ess() / n as f64 } else { 0.0 };
            let activation_frequency = if n > 0 {
                support.mass() / n as f64
            } else {
                0.0
            };
            let (sigma_min_tangent, sigma_max_tangent) =
                self.atom_tangent_spectrum_from_assignments(atom_idx, &support, &metric)?;
            let tangent_condition_score = if sigma_max_tangent > 0.0 {
                (sigma_min_tangent / sigma_max_tangent).clamp(0.0, 1.0)
            } else {
                0.0
            };
            // Curvature-certification power scales with the fourth power of
            // observed chart coverage: λ₂ ≈ r²·a⁴/45, hence N* ∝ a⁻⁴. A
            // well-conditioned tangent basis on a thinly covered atom is still
            // not globally trustworthy, so trust must decay quartically rather
            // than linearly (or not at all) with observed extent/coverage.
            let chart_coverage_weight = coverage.powi(4);
            let trust_score = tangent_condition_score * chart_coverage_weight;
            atom_trust.push(trust_score);
            atoms.push(SaeAtomTrustDiagnostics {
                trust_score,
                sigma_min_tangent,
                sigma_max_tangent,
                tangent_condition_score,
                coverage,
                activation_frequency,
                support_mass: support.mass(),
                effective_n: support.fisher_n(),
                support_ess: support.ess(),
                untyped: matches!(atom.basis_kind(), SaeAtomBasisKind::Precomputed(_)),
                active_token_count,
            });
        }
        Ok(SaeTrustDiagnostics { atom_trust, atoms })
    }

    pub(crate) fn atom_tangent_spectrum_from_assignments(
        &self,
        atom_idx: usize,
        support: &SupportMeasure,
        metric: &gam_problem::RowMetric,
    ) -> Result<(f64, f64), String> {
        let atom = &self.atoms[atom_idx];
        let d = atom.latent_dim();
        let p = self.output_dim();
        if d == 0 || p == 0 {
            return Ok((0.0, 0.0));
        }
        if support.len() != self.n_obs() || support.atom_idx() != atom_idx {
            return Err(format!(
                "atom_tangent_spectrum_from_assignments: support atom/rows ({}, {}) != ({atom_idx}, {})",
                support.atom_idx(),
                support.len(),
                self.n_obs()
            ));
        }
        let mut gram = Array2::<f64>::zeros((d, d));
        let mut active_mass_sum = 0.0_f64;
        let mut jac_row = vec![0.0_f64; p * d];
        for row in 0..self.n_obs() {
            let mass = support.weight(row);
            if !(mass > 0.0) {
                continue;
            }
            active_mass_sum += mass;
            for axis in 0..d {
                let start = axis;
                let mut tangent = vec![0.0_f64; p];
                atom.fill_decoded_derivative_row(row, axis, &mut tangent);
                for out in 0..p {
                    jac_row[out * d + start] = tangent[out];
                }
            }
            let row_pullback = metric.pullback(row, &jac_row, d);
            for axis_a in 0..d {
                for axis_b in 0..=axis_a {
                    gram[[axis_a, axis_b]] += mass * row_pullback[[axis_a, axis_b]];
                }
            }
            jac_row.fill(0.0);
        }
        if !(active_mass_sum > 0.0) {
            return Ok((0.0, 0.0));
        }
        let inv_mass = 1.0 / active_mass_sum;
        for axis_a in 0..d {
            for axis_b in 0..=axis_a {
                let value = gram[[axis_a, axis_b]] * inv_mass;
                gram[[axis_a, axis_b]] = value;
                gram[[axis_b, axis_a]] = value;
            }
        }
        let (evals, _) = gram.eigh(Side::Lower).map_err(|e| {
            format!(
                "trust_diagnostics_report: atom {atom_idx} tangent eigendecomposition failed: {e}"
            )
        })?;
        let mut sigma_min = f64::INFINITY;
        let mut sigma_max = 0.0_f64;
        for value in evals.iter().copied() {
            let clamped = value.max(0.0);
            let sigma = clamped.sqrt();
            sigma_min = sigma_min.min(sigma);
            sigma_max = sigma_max.max(sigma);
        }
        if sigma_min.is_finite() {
            Ok((sigma_min, sigma_max))
        } else {
            Ok((0.0, 0.0))
        }
    }

    /// Per-atom exact parameter-space views for the #998 certificate path:
    /// the basis values / first-derivative jet, decoder coefficients, latent
    /// coordinates, and assignment mass each atom was actually fitted with.
    /// Sphere atoms get `None` (their chart's group action is nonlinear, so
    /// the exact-orbit realisation does not apply and they stay on the frame
    /// path), as does any atom whose coordinate chart width disagrees with its
    /// latent dimension (a structurally inconsistent atom must not masquerade
    /// as exactly certified).
    ///
    /// `with_second_jet` requests `Φ''`, which only the pin-active orbit
    /// operator reads. An evaluator with no analytic Hessian supplies none; one
    /// whose Hessian evaluation FAILS is an error, not an absent jet — dropping
    /// it would silently certify the atom's orbits on the data residual alone,
    /// with the installed pin's curvature missing from the verdict.
    pub(crate) fn atom_parameter_views(
        &self,
        with_second_jet: bool,
    ) -> Result<Vec<Option<crate::identifiability::AtomParameterView>>, String> {
        let assignments = self.assignment.assignments();
        let n = self.n_obs();
        self.atoms
            .iter()
            .enumerate()
            .map(|(k, atom)| {
                if matches!(atom.basis_kind(), SaeAtomBasisKind::Sphere) {
                    return Ok(None);
                }
                let coords = self.assignment.coords[k].as_matrix().to_owned();
                if coords.nrows() != n || coords.ncols() != atom.latent_dim() {
                    return Ok(None);
                }
                let mut activations = Array1::<f64>::zeros(n);
                for row in 0..n {
                    activations[row] = assignments[[row, k]];
                }
                // Second jet Φ'' (#998): supplied when the atom's evaluator
                // exposes an analytic Hessian, so a pin-active fit can lower its
                // orbit-space isometry penalty operator (the metric-change of the
                // pullback gram differentiates Φ' through t). An evaluator with
                // no analytic Hessian leaves the orbit verdict on the data
                // residual; a failed evaluation propagates.
                let basis_second_jet = match atom.basis_evaluator.as_ref() {
                    Some(evaluator) if with_second_jet => evaluator
                        .second_jet_dyn(coords.view())
                        .transpose()
                        .map_err(|err| {
                            format!(
                                "atom_parameter_views: atom {k} ({}) second jet failed: {err}",
                                atom.name
                            )
                        })?,
                    _ => None,
                };
                Ok(Some(crate::identifiability::AtomParameterView {
                    basis_values: atom.basis_values.clone(),
                    basis_jacobian: atom.basis_jacobian.clone(),
                    decoder: atom.decoder_coefficients().clone(),
                    coords,
                    activations,
                    basis_second_jet,
                }))
            })
            .collect()
    }

    /// Lower this fitted term into the self-contained
    /// [`FittedSaeManifold`](crate::identifiability::FittedSaeManifold) the
    /// residual-gauge certificate consumes.
    ///
    /// The certificate's parameter space is the per-atom decoder **frame** — the
    /// `(output_dim, latent_dim)` image of the atom's latent axes in output space.
    /// We realise it as the active-mass-weighted mean decoder tangent
    /// `frame_k[:, a] = (Σ_n a_{nk} · ∂g_k/∂t_a(n)) / Σ_n a_{nk}` over the atom's
    /// active rows (the centroid decoder Jacobian columns the certificate docs
    /// name). The per-row pinning Jacobian block `J_n ∈ ℝ^{p × param_dim}` is the
    /// assignment-weighted per-row decoder tangent placed at each atom's frame
    /// slot: column `(k, i, a)` of `J_n` is `a_{nk} · ∂g_k/∂t_a(n)[i]` — exactly
    /// the directions the reconstruction data gives cost to, in the same metric
    /// the fit used (whitened by the certificate through `RowMetric`).
    ///
    /// The flattened frame layout matches the certificate's
    /// `vec(frame_0) ⊕ vec(frame_1) ⊕ …`, row-major within each frame
    /// (`frame_k[i, a]` at offset `atom_offset(k) + i·latent_dim_k + a`).
    pub(crate) fn to_residual_gauge_model(
        &self,
        metric: gam_problem::RowMetric,
        per_atom_ard_variances: Option<&[Option<Array1<f64>>]>,
        isometry_pin_active: bool,
    ) -> Result<
        (
            crate::identifiability::FittedSaeManifold,
            ResidualGaugeCurvatureSource,
        ),
        String,
    > {
        use crate::identifiability::{AtomTopology, FittedAtom, FittedSaeManifold};

        let n = self.n_obs();
        let p = self.output_dim();
        let k = self.k_atoms();
        let assignments = self.assignment.assignments();

        // Per-atom frame `(p, d)` = active-mass-weighted mean decoder tangent.
        // The flattened-frame column bookkeeping for the joint parameter vector
        // (`vec(frame_0) ⊕ …`, row-major within each frame) is the
        // [`FrameColumnLayout`] built below: one object owning the
        // `c = offset_k + i·d_k + a` arithmetic, rather than an offsets vector
        // and an axis vector every consumer re-multiplies for itself.
        let mut fitted_atoms: Vec<FittedAtom> = Vec::with_capacity(k);
        let mut atom_axis_dim: Vec<usize> = Vec::with_capacity(k);
        for (atom_idx, atom) in self.atoms.iter().enumerate() {
            let d = atom.latent_dim();
            let topology = match (atom.basis_kind(), d) {
                (SaeAtomBasisKind::Periodic, 1) | (SaeAtomBasisKind::Torus, 1) => {
                    AtomTopology::Circle
                }
                (SaeAtomBasisKind::Periodic, _) | (SaeAtomBasisKind::Torus, _) => {
                    AtomTopology::Torus { latent_dim: d }
                }
                (SaeAtomBasisKind::Sphere, _) => AtomTopology::Sphere,
                (SaeAtomBasisKind::ProjectivePlane, _) => AtomTopology::ProjectivePlane,
                (SaeAtomBasisKind::KleinBottle, _) => AtomTopology::KleinBottle,
                // `Cylinder` (`S¹ × ℝ`) has exactly one continuous gauge: the
                // rotation (shift) of the periodic axis. The unbounded line axis
                // carries no rotational gauge, and its translation is already
                // pinned by the design's constant column — so the identifiability
                // gauge is that of a single circle. Fixing it as `Torus` would
                // over-impose a second (nonexistent) circle shift; fixing it as
                // `EuclideanPatch { 2 }` would over-impose a frame rotation
                // mixing the periodic and linear axes. `Circle` fixes the one
                // real continuous gauge and leaves the linear axis ungauged.
                (SaeAtomBasisKind::Cylinder, _) => AtomTopology::Circle,
                // The double-cover chart has one continuous angular gauge;
                // the bounded width axis carries no rotational gauge.
                (SaeAtomBasisKind::Mobius, _) => AtomTopology::Circle,
                (
                    SaeAtomBasisKind::Linear
                    | SaeAtomBasisKind::Duchon
                    | SaeAtomBasisKind::EuclideanPatch
                    | SaeAtomBasisKind::Poincare
                    | SaeAtomBasisKind::FiniteSet
                    | SaeAtomBasisKind::Precomputed(_),
                    _,
                ) => AtomTopology::EuclideanPatch { latent_dim: d },
            };

            let mut frame = Array2::<f64>::zeros((p, d));
            let mut active_mass = 0.0_f64;
            let mut tangent = vec![0.0_f64; p];
            for row in 0..n {
                let a_nk = assignments[[row, atom_idx]];
                if !(a_nk > 0.0) {
                    continue;
                }
                active_mass += a_nk;
                for axis in 0..d {
                    atom.fill_decoded_derivative_row(row, axis, &mut tangent);
                    for i in 0..p {
                        frame[[i, axis]] += a_nk * tangent[i];
                    }
                }
            }
            if active_mass > 0.0 {
                let inv = 1.0 / active_mass;
                frame.mapv_inplace(|v| v * inv);
            }

            // #995 lowering-error scale: mass-weighted relative dispersion of
            // the per-row tangents around the mean frame just built,
            //   Σ_n a_n Σ_ax ‖t_ax(n) − frame[:,ax]‖² / Σ_n a_n Σ_ax ‖t_ax(n)‖².
            // 0 ⇒ the frame represents every active row exactly (flat
            // decoder); → 1 ⇒ the tangent field disperses so strongly (e.g. a
            // full circle, whose tangents average out) that the mean-frame
            // compression cannot distinguish gauge motion from curvature. The
            // certificate calibrates its per-generator verdict tolerance to
            // this scale so it never claims a pin it cannot resolve.
            let mut disp_num = 0.0_f64;
            let mut disp_den = 0.0_f64;
            for row in 0..n {
                let a_nk = assignments[[row, atom_idx]];
                if !(a_nk > 0.0) {
                    continue;
                }
                for axis in 0..d {
                    atom.fill_decoded_derivative_row(row, axis, &mut tangent);
                    for i in 0..p {
                        let dev = tangent[i] - frame[[i, axis]];
                        disp_num += a_nk * dev * dev;
                        disp_den += a_nk * tangent[i] * tangent[i];
                    }
                }
            }
            let lowering_error = if disp_den > 0.0 {
                (disp_num / disp_den).clamp(0.0, 1.0)
            } else {
                0.0
            };

            let ard_variances = per_atom_ard_variances
                .and_then(|all| all.get(atom_idx))
                .and_then(|opt| opt.clone())
                .filter(|v| v.len() == d);

            fitted_atoms.push(FittedAtom {
                name: atom.name.clone(),
                topology,
                frame,
                ard_variances,
                lowering_error,
                // #1019: post-fit chart canonicalization (arc length for
                // d = 1, isometry-flow for d = 2 torus, flat-reference
                // isometry-flow for d = 2 free/patch, round-sphere
                // conformal-boost flow for d = 2 sphere atoms) pins the chart;
                // the certificate downgrades this atom's chart freedom to the
                // finite isometry group with PinnedByCanonicalization
                // provenance.
                chart_canonicalized: atom.chart_canonicalized
                    && (d == 1
                        || (d == 2
                            && matches!(
                                atom.basis_kind(),
                                SaeAtomBasisKind::Torus
                                    | SaeAtomBasisKind::Linear
                                    | SaeAtomBasisKind::Duchon
                                    | SaeAtomBasisKind::EuclideanPatch
                                    | SaeAtomBasisKind::Sphere
                            ))),
                // #1097: the per-atom inner-decoder-smooth snapshot,
                // attached when the post-fit harness has run
                // [`Self::set_atom_inner_fits`] (it needs the reconstruction
                // target Z, dropped from the objective at fit end). `None` on a
                // bare certificate-only model, or for a degenerate atom whose
                // inner Hessian was not SPD.
                inner_fit: self
                    .atom_inner_fits
                    .as_ref()
                    .and_then(|fits| fits.get(atom_idx))
                    .and_then(|slot| slot.clone()),
            });
            atom_axis_dim.push(d);
        }
        let layout = FrameColumnLayout::new(p, &atom_axis_dim);
        let param_dim = layout.param_dim();

        // Isometry-penalty curvature root over the frame parameter space. When
        // the isometry gauge pin is active it gives curvature along every fitted
        // frame direction (it resists deviation of the decoder image from its
        // arc-length parameterization), so its row space is the span of the
        // per-atom frame columns: one root row per `(k, axis)` carrying that
        // atom's frame column at the atom's frame slot. Empty (`0 × param_dim`)
        // when the pin is inactive — exactly the certificate's escalation
        // condition to `diffeomorphism-unpinned`.
        let isometry_penalty_root = if isometry_pin_active && param_dim > 0 {
            let mut root_rows: Vec<Array1<f64>> = Vec::new();
            for (atom_idx, fitted) in fitted_atoms.iter().enumerate() {
                let base = layout.local_axis_base(atom_idx);
                for axis in 0..atom_axis_dim[atom_idx] {
                    let mut r = Array1::<f64>::zeros(param_dim);
                    let mut any = false;
                    let local = base + axis;
                    for i in 0..p {
                        let v = fitted.frame[[i, axis]];
                        if v != 0.0 {
                            any = true;
                        }
                        r[layout.column(i, local)] = v;
                    }
                    if any {
                        root_rows.push(r);
                    }
                }
            }
            let mut root = Array2::<f64>::zeros((root_rows.len(), param_dim));
            for (ri, r) in root_rows.iter().enumerate() {
                root.row_mut(ri).assign(r);
            }
            root
        } else {
            Array2::<f64>::zeros((0, param_dim))
        };

        // The curvature the certificate consumes: the data half streamed into
        // output-coordinate block roots, plus the isometry root's rows. Those
        // rows are the one part of `R` the output-coordinate grouping does NOT
        // diagonalize -- each carries an atom's frame column across every
        // output coordinate -- so they ride along as a rank-`Sum_k d_k`
        // symmetric update rather than being folded in (a Givens elimination
        // of such a row fills in every block). The reduction counts the sum's
        // eigenvalues above any shift exactly, by inertia, so nothing is
        // approximated by carrying them separately.
        let curvature_source =
            self.residual_gauge_curvature_source(&metric, &layout, isometry_penalty_root.clone())?;

        Ok((
            FittedSaeManifold {
                atoms: fitted_atoms,
                isometry_penalty_root,
                metric,
            },
            curvature_source,
        ))
    }

    /// Which way the certificate will reach this term's curvature — materialized
    /// in the structure the fit's metric gives it, or as an operator over a root
    /// that is re-streamed on demand (#2757).
    ///
    /// The fork is structural, not a threshold anyone chose:
    ///
    /// * a metric that does NOT couple output coordinates leaves `H` exactly
    ///   block diagonal, `p` blocks of `D × D`, so it is materialized in `p·D²`
    ///   scalars — a factor of `p` under the Gram — and every spectral decision is
    ///   exact and cheap;
    /// * a coupling metric with `root_rows ≤ param_dim` has a ROOT that is the
    ///   smaller object, and `spec(RᵀR) = spec(RRᵀ) ∪ {0}` makes it sufficient;
    /// * a coupling metric with more root rows than columns has neither. Its
    ///   smallest materialized form is a `param_dim`-square triangular factor —
    ///   `34 GiB` at the #2283 production shape, reached by folding `480 000` rows
    ///   at `1.0e15` flops, and then read by a `2.8e14`-flop spectrum. That is the
    ///   surviving half of #2757, and nothing about how the curvature is STORED
    ///   can fix it: `min(root_rows, param_dim)²` is what an exact full spectrum
    ///   costs from either side. So this branch stops asking for one. See
    ///   [`crate::identifiability::residual_gauge_exact_from_streamed`].
    pub(crate) fn residual_gauge_curvature_source(
        &self,
        metric: &gam_problem::RowMetric,
        layout: &FrameColumnLayout,
        dense_rows: Array2<f64>,
    ) -> Result<ResidualGaugeCurvatureSource, String> {
        let param_dim = layout.param_dim();
        let root_rows = self
            .n_obs()
            .saturating_mul(metric.metric_rank())
            .saturating_add(dense_rows.nrows());
        if metric.drives_gauge() && param_dim > 0 && root_rows > param_dim {
            return Ok(ResidualGaugeCurvatureSource::Streamed {
                layout: layout.clone(),
                dense_rows,
                root_rows,
            });
        }
        Ok(ResidualGaugeCurvatureSource::Stored(
            self.residual_gauge_streamed_data_curvature(metric, layout, dense_rows)?,
        ))
    }

    /// The data half of the residual-gauge curvature, `H_data = Σ_n J_nᵀ M_n J_n`,
    /// built in the structure the frame parameterization gives it (#2757).
    ///
    /// The per-row pinning Jacobian is **output-coordinate diagonal**: its
    /// column `(k, i, a)` lives at `layout.column(i, ·)` and sources output
    /// coordinate `i` only, so `J_n` carries `p·D` numbers, not `p · param_dim`.
    /// Everything here follows from writing that down instead of padding it
    /// into a dense `p × param_dim` block:
    ///
    /// * a metric that does not couple output coordinates (`M_n` diagonal — in
    ///   particular Euclidean, which is what `diagnostic_metric` installs
    ///   without an output-Fisher harvest) leaves `H_data` **exactly** block
    ///   diagonal, `p` blocks of `D × D`. Off-block entries are not small,
    ///   they are never written. Cost `n·p·D²`, memory `p·D²`.
    /// * a metric that does couple them contributes `rank` rank-one rows per
    ///   observation, each computable in `param_dim` flops rather than
    ///   `p · param_dim` (only one output coordinate reaches each column). The
    ///   root is returned whole when it has no more rows than columns, because
    ///   `spec(RᵀR) = spec(RRᵀ) ∪ {0}` makes the small side sufficient; the
    ///   dense Gram is assembled only when the root is the larger object.
    /// `dense_rows` carries the rows of the curvature root that are NOT
    /// output-coordinate diagonal — the isometry pin's, one per
    /// `(atom, frame axis)`, each spread across every output coordinate; empty
    /// when no pin is installed.
    ///
    /// They cannot be folded into the blocks: eliminating such a row against
    /// block `i` scatters that block's row into every other block, so the QR of
    /// `[⊕R_i ; L]` fills in completely and the sum's spectrum is genuinely
    /// global. It is nevertheless exact and cheap — see
    /// [`crate::identifiability::BlockPlusRowsSpectrum`] — so they ride along
    /// as a rank-`Σ_k d_k` symmetric update instead of forcing the whole
    /// certificate back onto a dense `param_dim × param_dim` operator.
    pub(crate) fn residual_gauge_streamed_data_curvature(
        &self,
        metric: &gam_problem::RowMetric,
        layout: &FrameColumnLayout,
        dense_rows: Array2<f64>,
    ) -> Result<ResidualGaugeCurvature, String> {
        let n = self.n_obs();
        let p = self.output_dim();
        if metric.p_out() != p {
            return Err(format!(
                "residual_gauge_streamed_data_curvature: metric output dim {} but term has {p}",
                metric.p_out()
            ));
        }
        if layout.output_dim() != p || layout.atom_count() != self.k_atoms() {
            return Err(format!(
                "residual_gauge_streamed_data_curvature: frame layout is ({}, {} atoms) but the \
                 term is ({p}, {} atoms)",
                layout.output_dim(),
                layout.atom_count(),
                self.k_atoms()
            ));
        }
        let rank = metric.metric_rank();
        let param_dim = layout.param_dim();
        let d_total = layout.block_dim();
        let root_rows = n * rank + dense_rows.nrows();
        if param_dim == 0 || n == 0 || rank == 0 {
            return OutputBlockRootAccumulator::new(layout.clone())
                .finish_with_rows(dense_rows, root_rows);
        }

        let assignments = self.assignment.assignments();
        let mut tangent = vec![0.0_f64; p];
        // `g[i, l]` is the whole content of `J_n`, in `p*D` numbers: the local
        // axis `l = (k, a)` column's sensitivity on output coordinate `i`.
        let mut g = Array2::<f64>::zeros((p, d_total));

        if !metric.drives_gauge() {
            let mut accumulator = OutputBlockRootAccumulator::new(layout.clone());
            for row in 0..n {
                if !self.fill_row_frame_jacobian(row, &assignments, layout, &mut tangent, &mut g) {
                    continue;
                }
                accumulator.push_row_jacobian(&g);
            }
            return accumulator.finish_with_rows(dense_rows, root_rows);
        }

        // Gauge-driving metric: `M_n = U_n U_nᵀ`, so the row contributes the
        // `rank` root rows `v_r[(k,i,a)] = U_n[i,r] · g[i,(k,a)]`. Each is a
        // `param_dim`-vector built in `param_dim` flops — the whitening reaches
        // exactly one output coordinate per column.
        //
        // The metric couples output coordinates here, so `H` genuinely has no
        // block structure: the per-row Jacobian is output-coordinate diagonal,
        // but `M_n` is not, and the product `J_nᵀ M_n J_n` is dense. What the
        // certificate reads off `H` is nevertheless read off a ROOT in both
        // regimes (#2757):
        //
        // * with no more rows than columns the root is the smaller object and is
        //   kept whole;
        // * with more, its rows are folded into the `param_dim`-square
        //   upper-triangular factor `T` with `TᵀT = RᵀR` by Givens rotations.
        //
        // This branch used to assemble the dense `param_dim × param_dim` GRAM
        // instead — the exact object this issue is named for, on the half of the
        // fork the block-structured curvature never reached — and then take its
        // symmetric eigendecomposition. The factor is strictly better on both
        // axes the certificate cares about: `eigh` allocates a second
        // `param_dim²` for eigenvectors the reduction discards where a
        // values-only SVD allocates none, and the rank decision stays on `σ`
        // rather than being squared into `λ = σ²` and then floored at the
        // eigensolver's own resolution `ε·param_dim·λ_max`.
        //
        // What it does not do is make this branch affordable at production
        // width: `min(rows, param_dim)²` is what an exact full spectrum costs
        // from either side, and no representation of a coupling metric's
        // curvature avoids it. See `TriangularRootAccumulator`.
        let fold = root_rows > param_dim;
        let mut root = if fold {
            Array2::<f64>::zeros((0, 0))
        } else {
            Array2::<f64>::zeros((root_rows, param_dim))
        };
        let pin_rows = dense_rows.nrows();
        let mut folded = fold.then(|| TriangularRootAccumulator::new(param_dim));
        let mut root_row = vec![0.0_f64; param_dim];
        for row in 0..n {
            if !self.fill_row_frame_jacobian(row, &assignments, layout, &mut tangent, &mut g) {
                // No assignment mass: every root row this observation would
                // contribute is exactly zero, and a zero row changes neither the
                // triangular factor nor the (already zero) stored root row.
                continue;
            }
            for r in 0..rank {
                let out_index = row * rank + r;
                for i in 0..p {
                    let w = metric.factor_entry(row, i, r);
                    for l in 0..d_total {
                        root_row[layout.column(i, l)] = w * g[[i, l]];
                    }
                }
                match folded.as_mut() {
                    // `push_root_row` consumes the buffer (it is left as the
                    // annihilated residual), and the next iteration overwrites
                    // every entry it wrote — but only the entries this row's
                    // Jacobian touches, so the buffer is re-zeroed rather than
                    // trusted.
                    Some(accumulator) => {
                        accumulator.push_root_row(&mut root_row)?;
                        root_row.fill(0.0);
                    }
                    None => {
                        for (c, v) in root_row.iter().enumerate() {
                            root[[out_index, c]] = *v;
                        }
                    }
                }
            }
        }
        // A gauge-driving metric already couples every output coordinate, so the
        // pin's rows are simply more rows of the same root -- no structure is
        // lost by appending them, and none was available to exploit.
        for j in 0..pin_rows {
            let pin_row = dense_rows.row(j);
            match folded.as_mut() {
                Some(accumulator) => {
                    for (c, v) in pin_row.iter().enumerate() {
                        root_row[c] = *v;
                    }
                    accumulator.push_root_row(&mut root_row)?;
                    root_row.fill(0.0);
                }
                None => root.row_mut(n * rank + j).assign(&pin_row),
            }
        }
        if let Some(accumulator) = folded {
            return Ok(accumulator.finish(root_rows));
        }
        Ok(ResidualGaugeCurvature::DualRoot { root, root_rows })
    }

    /// Fill `g[i, l] = a_{nk} · ∂g_k/∂t_a(row)[i]` (local axis `l = (k, a)`)
    /// for one observation, returning whether the row carries any assignment
    /// mass at all. `g` is zeroed here, so callers may reuse one buffer.
    pub(crate) fn fill_row_frame_jacobian(
        &self,
        row: usize,
        assignments: &Array2<f64>,
        layout: &FrameColumnLayout,
        tangent: &mut [f64],
        g: &mut Array2<f64>,
    ) -> bool {
        g.fill(0.0);
        let p = self.output_dim();
        let mut any = false;
        for (atom_idx, atom) in self.atoms.iter().enumerate() {
            let a_nk = assignments[[row, atom_idx]];
            if !(a_nk > 0.0) {
                continue;
            }
            any = true;
            let base = layout.local_axis_base(atom_idx);
            for axis in 0..atom.latent_dim() {
                atom.fill_decoded_derivative_row(row, axis, tangent);
                let l = base + axis;
                for i in 0..p {
                    g[[i, l]] += a_nk * tangent[i];
                }
            }
        }
        any
    }

    pub fn set_temperature_schedule(
        &mut self,
        sched: GumbelTemperatureSchedule,
    ) -> Result<(), String> {
        sched.validate()?;
        self.assignment
            .mode
            .set_temperature(sched.current_tau(sched.iter_count))?;
        self.temperature_schedule = Some(sched);
        Ok(())
    }

    pub(crate) fn advance_temperature_schedule(&mut self) -> Result<Option<f64>, String> {
        let Some(schedule) = self.temperature_schedule.as_mut() else {
            return Ok(None);
        };
        schedule.validate()?;
        let tau = schedule.step();
        self.assignment.mode.set_temperature(tau)?;
        Ok(Some(tau))
    }

    pub fn n_obs(&self) -> usize {
        self.assignment.n_obs()
    }

    pub fn k_atoms(&self) -> usize {
        self.atoms.len()
    }

    /// Auto-derived in-core vs streaming plan for SAE Arrow-Schur work.
    ///
    /// This is intentionally not user-configurable: the route follows the
    /// retained full-batch working-set estimate and the currently selected GPU
    /// memory budget when CUDA is usable, otherwise a conservative host budget.
    ///
    /// #2532 — the host figure comes from `Self::host_available_bytes`, the
    /// reading this term was built with, NOT from a fresh sample. The shape
    /// below is recomputed every call because it legitimately moves during a fit
    /// (atoms rank-reduce, frames activate and change `border_dim`); the
    /// environment is the input that must hold still, because since #2330
    /// Phase-2 this route decides which operator the criterion prices.
    pub fn streaming_plan(&self) -> Result<SaeStreamingPlan, String> {
        let n_obs = self.n_obs();
        let total_basis: usize = self.atoms.iter().map(|atom| atom.basis_size()).sum();
        let d_max = self
            .atoms
            .iter()
            .map(SaeManifoldAtom::latent_dim)
            .max()
            .unwrap_or(0);
        let border_dim = if self.any_frame_active() {
            self.factored_border_dim()
        } else {
            self.beta_dim()
        };
        sae_streaming_plan_for_shape_with_available(
            n_obs,
            total_basis,
            self.k_atoms(),
            d_max,
            self.assignment.row_block_dim_bound(),
            self.matrix_free_row_cross_width(),
            border_dim,
            self.gpu_policy,
            self.host_available_bytes,
        )
    }

    /// #4262 — the per-row cross-block width the Arrow-Schur assembly keeps
    /// resident for every row on the matrix-free route, the `row_cross_width`
    /// the streaming plan prices. It mirrors the assembly's own branches:
    /// fixed-decoder passes build no β tier; engaged frames hold the dense
    /// `H_tβ` slab at the factored border width; otherwise the Kronecker
    /// operator holds the `q_row × p` local Jacobian `kron_jac`.
    pub(crate) fn matrix_free_row_cross_width(&self) -> usize {
        if self.fixed_decoder_assembly {
            0
        } else if self.any_frame_active() {
            self.factored_border_dim()
        } else {
            self.output_dim()
        }
    }

    /// Construction-time validation: every Psi-tier analytic penalty in the
    /// registry must be dispatchable into the SAE arrow-Schur row layout.
    ///
    /// Two invariants are enforced upfront so the dispatch loop in
    /// `add_sae_analytic_penalty_contributions` is total (no runtime
    /// "unsupported penalty" fallthrough, no per-call K-gating):
    ///
    /// 1. Every Psi-tier penalty is either in [`sae_penalty_is_row_block_supported`],
    ///    or `NuclearNorm` (which is redirected to the per-atom decoder (β) block
    ///    rather than the coord "t" row block). Assignment sparsity penalties
    ///    (`OrderedBetaBernoulli`, `SoftmaxAssignmentSparsity`) are refused because the SAE
    ///    term already owns them through its built-in assignment path
    ///    (`loss.assignment_sparsity`). Penalty kinds with cross-row structure
    ///    (`TotalVariation`, `Monotonicity`, `BlockSparsity`,
    ///    `IvaeRidgeMeanGauge`, `Orthogonality`, `NestedPrefix`,
    ///    `SheafConsistency`) cannot be expressed in the SAE row-block layout
    ///    and are refused here.
    ///
    /// 2. If any Psi-tier row-block penalty is present, every atom shares
    ///    the same coord latent dim. The current registry model carries one
    ///    `latent_dim` per descriptor (the "t" latent block declares one
    ///    `d` value); per-atom dispatch with heterogeneous `d_k` would
    ///    require per-atom registry entries or per-kind in-place
    ///    reshaping. Mixed-d row-block fits are rejected with an actionable
    ///    error pointing at the configuration mismatch.
    ///
    /// The K=1 case trivially satisfies (2). Beta-tier and rho-tier
    /// penalties are not constrained here.
    pub(crate) fn validate_analytic_penalty_registry(
        &self,
        registry: &AnalyticPenaltyRegistry,
    ) -> Result<(), String> {
        let mut non_composing_row_block: Option<&str> = None;
        for penalty in &registry.penalties {
            if penalty.tier() != PenaltyTier::Psi {
                continue;
            }
            if matches!(
                penalty,
                AnalyticPenaltyKind::OrderedBetaBernoulli(_)
                    | AnalyticPenaltyKind::SoftmaxAssignmentSparsity(_)
            ) {
                return Err(format!(
                    "SAE-manifold term refuses analytic penalty {:?}: assignment sparsity \
                     is owned by the built-in SAE assignment path (loss.assignment_sparsity). \
                     Registering it would double-count the objective and gradient",
                    penalty.name()
                ));
            }
            // NuclearNorm is redirected to the per-atom decoder (β) block in
            // `add_sae_beta_penalty` (it penalizes each atom's decoder matrix
            // singular spectrum, i.e. its embedding rank), so it bypasses the
            // coord "t" row-block requirement below.
            if matches!(penalty, AnalyticPenaltyKind::NuclearNorm(_)) {
                continue;
            }
            if !sae_penalty_is_row_block_supported(penalty) {
                return Err(format!(
                    "SAE-manifold term refuses analytic penalty {:?}: this kind \
                     has cross-row structure and cannot be expressed in the \
                     arrow-Schur row layout. Use only row-block-supported \
                     coord penalties (ARD, BlockOrthogonality, \
                     Sparsity/TopK/ThresholdGate, RowPrecisionPrior, \
                     ParametricRowPrecisionPrior, ScadMcp, Isometry) on the \
                     coord latent block, or move the penalty to a non-SAE \
                     term",
                    penalty.name()
                ));
            }
            // A row-block penalty that composes over heterogeneous coord dims
            // (per-atom-additive, dim-adaptive: ScadMcp / Sparsity / native ARD /
            // Isometry) dispatches cleanly on a mixed dictionary, so it never
            // forces a uniform `atom_dim`. Only the fixed-`d` structural
            // penalties (BlockOrthogonality, TopK/ThresholdGate, row-precision) do.
            if !sae_row_block_penalty_composes_over_heterogeneous_coord_dims(penalty) {
                non_composing_row_block = Some(penalty.name());
            }
        }
        if let Some(offender) = non_composing_row_block {
            let mut dims = self.assignment.coords.iter().map(|c| c.latent_dim());
            if let Some(first) = dims.next() {
                if let Some(mismatch) = dims.find(|d| *d != first) {
                    return Err(format!(
                        "SAE-manifold term refuses row-block analytic penalty {offender:?}: \
                         atoms have heterogeneous coord latent dims (saw {first} \
                         and {mismatch}). This penalty carries a fixed per-axis \
                         structure bound to one shared `d` (BlockOrthogonality \
                         reshapes to `(n_eff × d)` and groups axes; TopK/ThresholdGate \
                         hold per-axis thresholds; the row-precision priors hold a \
                         `(n_eff × d × d)` stack), so per-atom dispatch with mixed \
                         `d_k` would silently truncate or expand axes. Configure all \
                         atoms with the same `atom_dim`, or drop this penalty. \
                         (Dim-adaptive row-block penalties — ScadMcp, Sparsity, \
                         native ARD, Isometry — compose on a mixed dictionary and \
                         are admitted.)"
                    ));
                }
            }
        }
        Ok(())
    }

    /// Up-front cross-check (issue #2098, SPEC-8; F6): a heterogeneous-`d_atom`
    /// dictionary is compatible with the *dim-adaptive* row-block "t"-block
    /// penalties (native ARD / SCAD-MCP coord sparsity / sparsity / isometry) but
    /// incompatible with the *fixed-`d` structural* ones (block-orthogonality,
    /// TopK/ThresholdGate, row-precision priors).
    ///
    /// The dim-adaptive penalties are per-atom-additive and read each atom's own
    /// `d_k` (`ScadMcp`/`Sparsity` iterate the flat block element-wise; native
    /// ARD sums per atom over `d_k` axes with a per-atom `log_ard[k]`; isometry
    /// is rebuilt per atom by `corrected_isometry_penalty`), so the arrow-Schur
    /// assembler dispatches them cleanly across mixed dims and the penalized quasi-Laplace
    /// evidence — itself a per-atom sum — stays exact with no padding or
    /// truncation (see
    /// `sae_row_block_penalty_composes_over_heterogeneous_coord_dims`). The
    /// structural penalties carry a fixed per-axis shape bound to one shared `d`
    /// (reshape to `(n_eff × d)`, per-axis thresholds, a `(n_eff × d × d)`
    /// precision stack) and cannot dispatch on mixed dims without silently
    /// truncating or padding axes.
    ///
    /// The engine self-protects here so a genuine incompatibility surfaces as a
    /// direct, actionable error at the FFI boundary rather than as a deep
    /// `RemlConvergenceError` mid penalized quasi-Laplace solve (the failure mode
    /// `Self::validate_analytic_penalty_registry` otherwise produces during
    /// `assemble_arrow_schur`).
    ///
    /// The coordinate ARD prior is on every atom (#2822) and composes over a mixed
    /// dictionary, so it never triggers the refusal; only a NON-composing REGISTRY
    /// penalty does.
    ///
    /// Homogeneous coord dims (including `K == 1`) always pass, as does a
    /// heterogeneous dictionary that carries only composing penalties.
    pub fn validate_heterogeneous_atom_compatibility(
        &self,
        registry: Option<&AnalyticPenaltyRegistry>,
    ) -> Result<(), String> {
        // Per-atom coord latent dims via the same accessor the registry
        // validator uses, so the two cannot disagree on "heterogeneous".
        let mut dims = self.assignment.coords.iter().map(|c| c.latent_dim());
        let Some(first) = dims.next() else {
            return Ok(());
        };
        let Some(mismatch) = dims.find(|d| *d != first) else {
            // Homogeneous coord dims: every row-block penalty dispatches cleanly.
            return Ok(());
        };
        // The coordinate ARD prior composes over heterogeneous
        // coord dims: `ard_value` sums per atom over `d_k` axes with a per-atom
        // `log_ard[k]` of length `d_k`, so a mixed dictionary is its native shape
        // and it never forces a uniform `atom_dim`. Only the fixed-`d` structural
        // REGISTRY penalties do — detect them via the composability predicate.
        let non_composing = registry.and_then(|reg| {
            reg.penalties.iter().find(|penalty| {
                penalty.tier() == PenaltyTier::Psi
                    && sae_penalty_is_row_block_supported(penalty)
                    && !sae_row_block_penalty_composes_over_heterogeneous_coord_dims(penalty)
            })
        });
        let Some(offender) = non_composing else {
            return Ok(());
        };
        Err(format!(
            "SAE-manifold fit refuses row-block analytic penalty {:?} on heterogeneous \
             atom coordinate dims (saw {first} and {mismatch}): this penalty carries a \
             fixed per-axis structure bound to one shared `d` (BlockOrthogonality reshapes \
             to `(n_eff × d)` and groups axes; TopK/ThresholdGate hold per-axis thresholds; the \
             row-precision priors hold a `(n_eff × d × d)` stack), so mixed per-atom \
             coordinate dims cannot be dispatched (they would silently truncate or pad axes). \
             Either configure a uniform atom_dim for all atoms, or drop this penalty. The \
             dim-adaptive row-block penalties — SCAD-MCP, sparsity, native ARD, isometry — \
             compose on a mixed dictionary and are admitted.",
            offender.name()
        ))
    }

    pub fn output_dim(&self) -> usize {
        self.atoms[0].output_dim()
    }

    /// gam#2144 — `true` when the installed row metric whitens the likelihood at
    /// ANY rank. Drives whitening of the log-det row jets so they differentiate
    /// the SAME whitened operator (`JᵀU UᵀJ`) the assembly builds. Independent of
    /// the ordered Beta--Bernoulli PSD majorization, which (#2144/#1038) is UNCONDITIONAL — the
    /// assembly, criterion log-det, ρ-trace, and θ-adjoint all carry the majorized
    /// ordered Beta--Bernoulli curvature on every path, whitened or not, so there is no rank-gated
    /// majorization predicate anymore. `false` for the identity metric or no
    /// metric.
    pub(crate) fn whiten_logdet_row_jets(&self) -> bool {
        self.row_metric
            .as_ref()
            .is_some_and(|m| m.whitens_likelihood())
    }

    pub fn beta_dim(&self) -> usize {
        let p = self.output_dim();
        self.atoms.iter().map(|a| a.basis_size() * p).sum()
    }

    pub(crate) fn take_border_hbb_workspace(&mut self, border_dim: usize) -> Array2<f64> {
        let mut workspace =
            std::mem::replace(&mut self.border_hbb_workspace, Array2::<f64>::zeros((0, 0)));
        if workspace.dim() != (border_dim, border_dim) {
            workspace = Array2::<f64>::zeros((border_dim, border_dim));
        } else {
            workspace.fill(0.0);
        }
        workspace
    }

    pub(crate) fn reclaim_border_hbb_workspace(&mut self, sys: &mut ArrowSchurSystem) {
        let workspace = std::mem::replace(&mut sys.hbb, Array2::<f64>::zeros((0, 0)));
        self.border_hbb_workspace = workspace;
    }

    pub(crate) fn take_arrow_assembly_buffers(&mut self) -> (Vec<ArrowRowBlock>, Array1<f64>) {
        (
            std::mem::take(&mut self.arrow_assembly_workspace.rows),
            std::mem::replace(
                &mut self.arrow_assembly_workspace.gb,
                Array1::<f64>::zeros(0),
            ),
        )
    }

    /// Install a completely refreshed device descriptor while retaining its
    /// allocation identity when the prior iterate returned one to the pool.
    pub(crate) fn install_device_sae_pcg_data(
        &mut self,
        sys: &mut ArrowSchurSystem,
        data: DeviceSaePcgData,
    ) {
        let recycled = self.arrow_assembly_workspace.device_sae_pcg.take();
        sys.set_device_sae_pcg_data_reusing(data, recycled);
    }

    /// Return allocation storage after every consumer of this iteration's
    /// numerical system has finished. No operator or factor cache is retained;
    /// the next assembly zeroes and recomputes all row/shared blocks.
    pub(crate) fn reclaim_arrow_assembly_workspace(&mut self, sys: &mut ArrowSchurSystem) {
        self.arrow_assembly_workspace.rows = std::mem::take(&mut sys.rows);
        self.arrow_assembly_workspace.gb = std::mem::replace(&mut sys.gb, Array1::<f64>::zeros(0));
        if let Some(device) = sys.device_sae_pcg.take() {
            self.arrow_assembly_workspace.device_sae_pcg = Some(device);
        }
        if !sys.hbb.is_empty() {
            self.reclaim_border_hbb_workspace(sys);
        }
    }

    /// Factored arrow-Schur border dimension `Σ_k M_k · r_k` (issue #972): the
    /// number of decoder coordinates the border actually carries once the
    /// low-rank Grassmann frames are profiled out. Atoms with no active frame
    /// contribute their full `M_k · p` (`r_k == p`), so on the all-full-`B` path
    /// this equals [`Self::beta_dim`]. The border Cholesky / criterion log-det
    /// scale with THIS count, not `beta_dim`.
    pub fn factored_border_dim(&self) -> usize {
        self.atoms.iter().map(|a| a.border_coeff_count()).sum()
    }

    /// Total profiled-out Grassmann manifold dimension `Σ_k r_k·(p − r_k)` across
    /// all active frames (issue #972). This is the count of decoder-frame degrees
    /// of freedom estimated OUTSIDE the border by closed-form polar steps, and it
    /// must enter the quasi-Laplace score dimension accounting (evidence honesty):
    /// the profiled frame is a MAP point on `∏_k Gr(r_k, p)`, contributing this
    /// many free dimensions to the model. `0` when every atom is on the full-`B`
    /// path. Counted (unscaled by `log λ`) in the effective decoder-parameter dof
    /// of `reconstruction_dispersion`; it does NOT enter the `log λ`-scaled
    /// smoothing Occam normalizer (the frame orientation is unpenalized by `λ`).
    pub fn grassmann_evidence_dimension(&self) -> usize {
        self.atoms
            .iter()
            .map(|a| a.frame_manifold_dimension())
            .sum()
    }

    /// True iff any atom has an active low-rank Grassmann frame (issue #972).
    pub fn frames_active(&self) -> bool {
        self.atoms.iter().any(|a| a.decoder_frame.is_some())
    }

    /// Alias of [`Self::frames_active`] (issue #972 / #977 T1): the predicate the
    /// assembly / step-lift branch on to decide whether the β-tier is built in
    /// the factored coordinate layout. Named to read as the question
    /// "is the factored path engaged?" at its call sites.
    pub fn any_frame_active(&self) -> bool {
        self.frames_active()
    }

    /// Per-atom column offsets of the *factored* border (issue #972 / #977 T1):
    /// the running prefix sum of `M_k · r_k`, one entry per atom (the same
    /// convention as [`Self::beta_offsets`]). This is the start of each atom's
    /// `C_k` block in the reduced border vector; on the all-full-`B` path it
    /// equals `beta_offsets`. Distinct from [`Self::factored_border_offsets`]
    /// only in name (both compute the identical prefix sum) — this method is the
    /// one the frame transform reads, mirroring `beta_offsets` at the call site.
    pub fn factored_beta_offsets(&self) -> Vec<usize> {
        self.factored_border_offsets()
    }

    /// Frame output matrix `U_k ∈ St(p, r_k)` for atom `k` (issue #972 / #977 T1).
    /// Returns the active frame `U_k` (`p × r_k`) when atom `k` is framed, else
    /// the identity `I_p` (the `r_k == p`, `U_k == I_p` full-`B` special case) so
    /// the projection / lift code is uniform across a mixed dictionary.
    pub fn frame_output_matrix(&self, atom_idx: usize) -> Array2<f64> {
        let atom = &self.atoms[atom_idx];
        match &atom.decoder_frame {
            Some(frame) => frame.frame().to_owned(),
            None => Array2::<f64>::eye(atom.output_dim()),
        }
    }

    /// Per-pair frame factor `W_{ij} = U_iᵀ U_j` (`r_i × r_j`) used as the output
    /// factor of the factored data β-Hessian block `G_{ij} ⊗ W_{ij}` (issue #972
    /// / #977 T1). When both atoms are framed this is the dense principal-angle
    /// cosine matrix between the two frames; for `i == j` with an orthonormal
    /// frame it is exactly `I_{r_i}`; for any un-framed atom the corresponding
    /// `U` is `I_p`, so a same-atom un-framed pair gives `I_p` (the clean full-`B`
    /// `G ⊗ I_p` collapse) and a framed/un-framed cross pair gives the rectangular
    /// `U_iᵀ` / `U_j` overlap.
    pub fn frame_cross_factor(&self, atom_i: usize, atom_j: usize) -> Array2<f64> {
        let ui = self.frame_output_matrix(atom_i);
        let uj = self.frame_output_matrix(atom_j);
        // `U_iᵀ U_j`: `(r_i × p) · (p × r_j)`. `fast_atb` forms `U_iᵀ U_j` directly.
        fast_atb(&ui, &uj)
    }

    /// Per-atom column offsets of the *factored* border (issue #972): the
    /// running prefix sum of `M_k · r_k`. The analogue of [`Self::beta_offsets`]
    /// for the reduced coordinate layout — atom `k`'s `C_k` occupies
    /// `[factored_border_offsets()[k] .. + M_k·r_k)`. On the full-`B` path this
    /// equals `beta_offsets`.
    pub fn factored_border_offsets(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.k_atoms());
        let mut cursor = 0usize;
        for atom in &self.atoms {
            out.push(cursor);
            cursor += atom.border_coeff_count();
        }
        out
    }

    /// Auto-derive and install low-rank Grassmann decoder frames across all
    /// atoms (issue #972) — magic-by-default, no flag. Each atom independently
    /// activates its frame iff the factorization materially shrinks its border
    /// (see [`SaeManifoldAtom::maybe_activate_decoder_frame`]). Returns the
    /// number of atoms that activated a frame. Idempotent: re-running re-derives
    /// each frame from the current decoder.
    ///
    /// The decision keys on the *frontier* regime the issue targets: at large
    /// ambient `p` the full border `Σ M_k · p` reaches `10^7`–`10^8` and the
    /// border Cholesky dies, while the decoder's effective column rank `r` stays
    /// `≪ p`. Small-`p` atoms (where `r` cannot beat the activation margin)
    /// keep the bit-for-bit full-`B` path, so the small-model evidence is
    /// unchanged (verified by `factored_evidence_matches_full_b_at_small_p`).
    pub fn auto_activate_decoder_frames(&mut self) -> Result<usize, String> {
        let mut activated = 0usize;
        for atom in &mut self.atoms {
            let expected_rank = atom.decoder_frame_activation_rank()?;
            match (
                expected_rank,
                atom.decoder_frame.as_ref().map(GrassmannFrame::rank),
            ) {
                (Some(expected), Some(current)) if expected == current => {
                    continue;
                }
                (None, Some(_)) => {
                    atom.deactivate_decoder_frame();
                    continue;
                }
                (None, None) => {
                    continue;
                }
                (Some(_), _) => {}
            }
            if atom.maybe_activate_decoder_frame()?.is_some() {
                activated += 1;
            }
        }
        Ok(activated)
    }

    /// The joint fit's entry stages, derived from the installed state: the data-supported
    /// basis reduction (#1117), then decoder-frame activation (#972). This is the one
    /// preparation point. `run_joint_fit_arrow_schur` runs it before its outer loop, and every
    /// entry that builds a criterion over a supplied state runs it first: the native stage
    /// objectives, `run_sae_manifold_certify`, and the crosscoder fit. The zero-iteration freeze
    /// skips it on the assumption that it already ran, so a route that bypassed it would price
    /// the full-width border instead of the prepared one. It first refuses an atom whose decoder
    /// is identically zero (#2822).
    pub(crate) fn prepare_entry_stages(&mut self) -> Result<(), String> {
        self.refuse_identically_zero_decoders()?;
        self.reduce_atoms_to_data_supported_rank()?;
        self.ensure_decoder_frames_active_for_current_decoder()
    }

    /// #2822 — an entry refuses an atom whose decoder is identically zero. Such a decoder has no
    /// column space: the atom's coordinates receive exactly zero gradient, and the decoder-frame
    /// stage has no data-supported frame to install. On small_n's zero-seeded fixture (lane probe
    /// g5m, job 1150258) the coordinate gradient was exactly 0 while the decoder gradient was 63.7,
    /// and frame activation collapsed the 72-wide border to 3. Only exact zero is refused: any
    /// nonzero coefficient spans a direction.
    fn refuse_identically_zero_decoders(&self) -> Result<(), String> {
        for (atom_idx, atom) in self.atoms.iter().enumerate() {
            let decoder = atom.decoder_coefficients();
            if !decoder.is_empty() && decoder.iter().all(|value| *value == 0.0) {
                return Err(format!(
                    "SaeManifoldTerm::prepare_entry_stages: atom {atom_idx} '{}' has an identically zero \
                     decoder. It has no column space, so its coordinates receive no gradient and there is \
                     no data-supported decoder frame to install; seed the decoder from the data \
                     (build_sae_minimal_seed, or refit_decoder_least_squares_at_current_state)",
                    atom.name
                ));
            }
        }
        Ok(())
    }

    /// Reconcile decoder-frame activation before a fit entry point. The
    /// user-facing `auto_activate_decoder_frames` contract returns only newly
    /// installed frames; this helper enforces the stronger invariant the large-p
    /// solver needs: every atom whose current decoder satisfies the activation
    /// predicate has an active frame after the pass.
    pub(crate) fn ensure_decoder_frames_active_for_current_decoder(
        &mut self,
    ) -> Result<(), String> {
        self.auto_activate_decoder_frames()?;
        for (atom_idx, atom) in self.atoms.iter().enumerate() {
            let expected_rank = atom.decoder_frame_activation_rank()?;
            if let Some(expected_rank) = expected_rank {
                match atom.decoder_frame.as_ref() {
                    Some(frame) if frame.rank() == expected_rank => {}
                    Some(frame) => {
                        return Err(format!(
                            "SaeManifoldTerm::ensure_decoder_frames_active_for_current_decoder: \
                             atom {atom_idx} frame rank {} must equal audited rank {expected_rank}",
                            frame.rank()
                        ));
                    }
                    None => {
                        return Err(format!(
                            "SaeManifoldTerm::ensure_decoder_frames_active_for_current_decoder: \
                             atom {atom_idx} has audited rank {expected_rank} but no active frame"
                        ));
                    }
                }
            } else if atom.decoder_frame.is_some() {
                return Err(format!(
                    "SaeManifoldTerm::ensure_decoder_frames_active_for_current_decoder: \
                     atom {atom_idx} kept a frame after the full-B predicate won"
                ));
            }
        }
        Ok(())
    }

    /// Closed-form streaming POLAR refresh of every ACTIVE decoder frame from the
    /// current data evidence (issue #972 / #977 T1) — the U-block of the
    /// alternating block-coordinate ascent that complements the border's
    /// C-block Newton step.
    ///
    /// For each framed atom `k` we accumulate the `p × r_k` cross-moment
    ///   `A_k = Σ_n a_{n,k} · e_{n,k} · ĉ_{n,k}ᵀ`,
    /// where `e_{n,k} = z_n − Σ_{k'≠k} a_{n,k'}·decoded_{k'}(n)` is the row's
    /// partial reconstruction residual (everything except atom `k`) and
    /// `ĉ_{n,k} = Φ_k(t_n)·C_k ∈ ℝ^{r_k}` is atom `k`'s in-span decoded
    /// coordinate. The polar factor `U_new = polar(A_k)` is the closed-form MAP
    /// frame on `Gr(r_k, p)` given the C-coordinates held fixed — the same
    /// `O(p r²)` thin SVD the issue prescribes, run OUTSIDE the border. The frame
    /// is then re-installed and the decoder re-projected onto it so the
    /// authoritative `B_k = C_k U_newᵀ` and the `(C_k, U_new)` pair stay
    /// consistent (a no-op in span for a truly rank-`r` atom). Un-framed atoms
    /// are skipped. Returns the number of frames refreshed.
    pub(crate) fn refresh_active_frames_from_data(
        &mut self,
        target: ArrayView2<'_, f64>,
    ) -> Result<usize, String> {
        let n = self.n_obs();
        let p = self.output_dim();
        let k_atoms = self.k_atoms();
        if n == 0 {
            return Ok(0);
        }
        // Per-row assignments and per-(row, atom) decoded outputs, computed once.
        // All three builds below are per-row independent (each row reads only
        // immutable `&self`/prior arrays and writes ONLY its own output row), so
        // the row-parallel paths are bit-identical to the serial sweeps
        // (disjoint-writes determinism — no cross-row float reduction).
        let parallel = n >= SAE_LOSS_PARALLEL_ROW_MIN && gam_runtime::parallel::at_top_level();
        // Gate map: order-preserving parallel collect == serial push.
        let assignments = self.assignments_all_parallel(n)?;
        // Full fitted reconstruction `Σ_k a_k decoded_k`, so the per-atom partial
        // residual is `e_k = (z − fitted) + a_k decoded_k` (add atom k back in).
        //
        // #2283 — each row decodes its gated atoms into one `p`-length scratch and
        // folds them in atom order, and the moment below decodes atom `k`'s row again
        // where it reads it. The `n × K × p` decoded table this used to fill first is
        // 49 GiB at the #2283 cell (96 000 rows, 32 charts, p = 2048), allocated on
        // every accepted inner iteration. `fill_decoded_row` is a pure function of
        // `(atom, row)` and the fold order is unchanged, so every product is the one
        // the table held.
        let mut fitted = Array2::<f64>::zeros((n, p));
        {
            let atoms = &self.atoms;
            let assignments_ref = &assignments;
            if parallel {
                use rayon::prelude::*;
                gam_runtime::parallel::fan_out(|| {
                    fitted
                        .axis_iter_mut(ndarray::Axis(0))
                        .into_par_iter()
                        .enumerate()
                        .for_each_init(
                            || vec![0.0_f64; p],
                            |dbuf, (row, mut frow)| {
                                // #1557 — pin any faer GEMM reachable via `fill_decoded_row`.
                                with_nested_parallel(|| {
                                    for atom_idx in 0..k_atoms {
                                        let a = assignments_ref[row][atom_idx];
                                        if a == 0.0 {
                                            continue;
                                        }
                                        atoms[atom_idx].fill_decoded_row(row, dbuf);
                                        for c in 0..p {
                                            frow[c] += a * dbuf[c];
                                        }
                                    }
                                });
                            },
                        );
                });
            } else {
                let mut dbuf = vec![0.0_f64; p];
                for row in 0..n {
                    for atom_idx in 0..k_atoms {
                        let a = assignments[row][atom_idx];
                        if a == 0.0 {
                            continue;
                        }
                        atoms[atom_idx].fill_decoded_row(row, &mut dbuf);
                        for c in 0..p {
                            fitted[[row, c]] += a * dbuf[c];
                        }
                    }
                }
            }
        }
        let mut refreshed = 0usize;
        for atom_idx in 0..k_atoms {
            // Only atoms with an active frame are refreshed.
            let Some(coords_c) = self.atoms[atom_idx].factored_coordinates()? else {
                continue;
            };
            let r = self.atoms[atom_idx].border_frame_rank();
            let m = self.atoms[atom_idx].basis_size();
            // Accumulate `A_k = Σ_n a_k · e_{n,k} · ĉ_{n,k}ᵀ` directly (p × r).
            let mut cross = GrassmannCrossMoment::new(p, r);
            // Build per-row p-target `a_k·e_k` and r-coord `a_k·ĉ` batched, then
            // accumulate as one outer-product sum. `accumulate` forms
            // `targetsᵀ·coords`, so scaling EITHER side by `a_k` once gives the
            // `a_k²` weight on the cross-moment that matches the C-block normal
            // equations (residual leg carries `a_k`, coordinate leg carries
            // `a_k`).
            // #2731 — the moment is accumulated per row CHUNK and never as an
            // `n × p` buffer: on the p = 2048 / 32-chart shape that buffer was
            // 105 MB per atom, copied once more inside the accumulator, then
            // multiplied by a GEMM that the joint fit's sequential-faer scope
            // pins to one core — 4 s per refresh, twice per sweep round. Each
            // chunk builds its rows, forms its own `targetsᵀ·coords` block, and
            // the blocks are summed; the chunks fan across the pool under the
            // same gate every other row pass uses.
            let atom = &self.atoms[atom_idx];
            let build_row = |row: usize, trow: &mut [f64], rrow: &mut [f64], dbuf: &mut [f64]| {
                let a = assignments[row][atom_idx];
                atom.fill_decoded_row(row, dbuf);
                // Partial residual e_{n,k} = z_n − (fitted − a_k decoded_k).
                for c in 0..p {
                    let e = target[[row, c]] - fitted[[row, c]] + a * dbuf[c];
                    trow[c] = a * e;
                }
                // In-span coordinate ĉ_{n,k} = Φ_k(t_n)·C_k ∈ ℝ^r.
                for j in 0..r {
                    let mut acc = 0.0_f64;
                    for basis_col in 0..m {
                        acc += atom.basis_values[[row, basis_col]] * coords_c[[basis_col, j]];
                    }
                    rrow[j] = a * acc;
                }
            };
            let chunk_block = |rows: std::ops::Range<usize>| -> Array2<f64> {
                let width = rows.len();
                let mut targets = Array2::<f64>::zeros((width, p));
                let mut rcoords = Array2::<f64>::zeros((width, r));
                let mut dbuf = vec![0.0_f64; p];
                // #1557 — pin any faer GEMM reachable via `fill_decoded_row`.
                with_nested_parallel(|| {
                    for (local, row) in rows.enumerate() {
                        let mut trow = targets.row_mut(local);
                        let trow = trow.as_slice_mut().expect("contiguous targets row");
                        let mut rrow = rcoords.row_mut(local);
                        let rrow = rrow.as_slice_mut().expect("contiguous rcoords row");
                        build_row(row, trow, rrow, dbuf.as_mut_slice());
                    }
                });
                gam_linalg::faer_ndarray::fast_atb(&targets, &rcoords)
            };
            let chunk_rows = SAE_LOSS_PARALLEL_ROW_MIN.max(1);
            let chunks: Vec<std::ops::Range<usize>> = (0..n)
                .step_by(chunk_rows)
                .map(|start| start..(start + chunk_rows).min(n))
                .collect();
            let block: Option<Array2<f64>> = if parallel {
                use rayon::prelude::*;
                gam_runtime::parallel::fan_out(|| {
                    chunks
                        .into_par_iter()
                        .map(chunk_block)
                        .reduce_with(|mut left, right| {
                            left += &right;
                            left
                        })
                })
            } else {
                chunks
                    .into_iter()
                    .map(chunk_block)
                    .reduce(|mut left, right| {
                    left += &right;
                    left
                })
            };
            if let Some(block) = block {
                cross.add_block(block.view())?;
            }
            // `polar(A_k)` is well-defined only when the moment is non-trivial;
            // a zero moment (e.g. a fully collapsed atom) leaves the frame as-is.
            if cross.moment().iter().all(|&v| v == 0.0) {
                continue;
            }
            self.atoms[atom_idx].refresh_frame_from_cross_moment(cross.moment())?;
            refreshed += 1;
        }
        Ok(refreshed)
    }

    pub fn beta_offsets(&self) -> Vec<usize> {
        let p = self.output_dim();
        let mut out = Vec::with_capacity(self.k_atoms());
        let mut cursor = 0usize;
        for atom in &self.atoms {
            out.push(cursor);
            cursor += atom.basis_size() * p;
        }
        out
    }

    /// Per-atom β column ranges for the block-Jacobi Schur preconditioner.
    ///
    /// Returns one `Range<usize>` per atom, covering that atom's decoder
    /// coefficients in the flat β vector:
    ///   `[beta_offsets[k] .. beta_offsets[k] + basis_size[k] * p_out]`.
    ///
    /// Pass to [`ArrowSchurSystem::set_block_offsets`] so that
    /// [`gam_solve::arrow_schur::JacobiPreconditioner`] builds one dense
    /// Schur sub-block per atom instead of scalar-diagonal inversion.
    pub fn beta_block_offsets(&self) -> Arc<[std::ops::Range<usize>]> {
        let p = self.output_dim();
        let mut ranges: Vec<std::ops::Range<usize>> = Vec::with_capacity(self.k_atoms());
        let mut cursor = 0usize;
        for atom in &self.atoms {
            let width = atom.basis_size() * p;
            ranges.push(cursor..cursor + width);
            cursor += width;
        }
        Arc::from(ranges.into_boxed_slice())
    }

    /// Irreducible resident bytes for exact full-support row curvature and the
    /// decoder data Gram. This is a lower bound used for admission before either
    /// allocation; saturating arithmetic turns dimension overflow into refusal.
    pub(crate) fn exact_dense_assignment_bytes(&self) -> usize {
        let n = self.n_obs();
        let q = self.assignment.row_block_dim();
        let m_total: usize = self.atoms.iter().map(|atom| atom.basis_size()).sum();
        n.saturating_mul(q)
            .saturating_mul(q)
            .saturating_mul(SAE_BYTES_PER_F64)
            .saturating_add(
                m_total
                    .saturating_mul(m_total)
                    .saturating_mul(SAE_BYTES_PER_F64),
            )
    }

    /// Enforce exact dense-assignment admission. Smooth assignment families are
    /// never converted into an active-set surrogate to fit memory.
    pub(crate) fn require_exact_dense_assignment_budget(
        &self,
        budget_bytes: usize,
    ) -> Result<(), String> {
        let family = match self.assignment.mode {
            AssignmentMode::TopK { .. } => return Ok(()),
            AssignmentMode::Softmax { .. } => "softmax",
            AssignmentMode::OrderedBetaBernoulli { .. } => "ordered_beta_bernoulli",
            AssignmentMode::ThresholdGate { .. } => "threshold_gate",
        };
        let required_bytes = self.exact_dense_assignment_bytes();
        if required_bytes <= budget_bytes {
            return Ok(());
        }
        Err(format!(
            "exact {family} assignment assembly requires at least {required_bytes} bytes for row curvature and decoder Gram, exceeding the in-core budget {budget_bytes} bytes at N={}, K={}. Use assignment='topk' with an explicit support size; smooth assignments are never silently truncated",
            self.n_obs(),
            self.k_atoms(),
        ))
    }

    pub fn flatten_beta(&self) -> Array1<f64> {
        let p = self.output_dim();
        let offsets = self.beta_offsets();
        let mut out = Array1::<f64>::zeros(self.beta_dim());
        for (atom_idx, atom) in self.atoms.iter().enumerate() {
            let m = atom.basis_size();
            let off = offsets[atom_idx];
            for basis_col in 0..m {
                for out_col in 0..p {
                    out[off + basis_col * p + out_col] =
                        atom.decoder_coefficients()[[basis_col, out_col]];
                }
            }
        }
        out
    }

    pub fn set_flat_beta(&mut self, beta: ArrayView1<'_, f64>) -> Result<(), String> {
        if beta.len() != self.beta_dim() {
            return Err(format!(
                "set_flat_beta: beta length {} != expected {}",
                beta.len(),
                self.beta_dim()
            ));
        }
        let p = self.output_dim();
        let offsets = self.beta_offsets();
        for (atom_idx, atom) in self.atoms.iter_mut().enumerate() {
            let m = atom.basis_size();
            let off = offsets[atom_idx];
            for basis_col in 0..m {
                for out_col in 0..p {
                    atom.decoder_coefficients_mut()[[basis_col, out_col]] =
                        beta[off + basis_col * p + out_col];
                }
            }
        }
        Ok(())
    }

    pub fn refit_decoder_least_squares_at_current_state(
        &mut self,
        target: ArrayView2<'_, f64>,
        rho: Option<&SaeManifoldRho>,
    ) -> Result<(), String> {
        let n = self.n_obs();
        let p = self.output_dim();
        if target.dim() != (n, p) {
            return Err(format!(
                "SaeManifoldTerm::refit_decoder_least_squares_at_current_state: target shape {:?} != ({n}, {p})",
                target.dim()
            ));
        }
        let k_atoms = self.k_atoms();
        let offsets = self.beta_offsets();
        let m_total = self.beta_dim() / p;
        let mut design = Array2::<f64>::zeros((n, m_total));
        for row in 0..n {
            let assignments = match rho {
                Some(_) => self.assignment.try_assignments_row(row)?,
                None => self.assignment.try_assignments_row(row)?,
            };
            for atom_idx in 0..k_atoms {
                let atom = &self.atoms[atom_idx];
                let weight = assignments[atom_idx];
                let m = atom.basis_size();
                let off = offsets[atom_idx] / p;
                for basis_col in 0..m {
                    design[[row, off + basis_col]] = weight * atom.basis_values[[row, basis_col]];
                }
            }
        }
        let beta = solve_design_least_squares(design.view(), target)?;
        if beta.dim() != (m_total, p) {
            return Err(format!(
                "SaeManifoldTerm::refit_decoder_least_squares_at_current_state: beta shape {:?} != ({m_total}, {p})",
                beta.dim()
            ));
        }
        for atom_idx in 0..k_atoms {
            let m = self.atoms[atom_idx].basis_size();
            let off = offsets[atom_idx] / p;
            for basis_col in 0..m {
                for out_col in 0..p {
                    self.atoms[atom_idx].decoder_coefficients_mut()[[basis_col, out_col]] =
                        beta[[off + basis_col, out_col]];
                }
            }
        }
        Ok(())
    }

    pub fn fitted(&self) -> Array2<f64> {
        self.try_fitted().expect(
            "fitted reconstruction requires finite assignments and no target-dependent rescue",
        )
    }

    /// The #1026 hybrid-collapse substitution map: `atom_idx → &AtomLinearImage`
    /// for every `d = 1` slot whose post-fit verdict selected its straight
    /// (`Θ → 0`) sub-model. Empty when no report has been computed
    /// (`hybrid_split_report == None`, e.g. mid-fit) or no slot collapsed. The
    /// SINGLE source of the collapse policy — every reconstruction path (the
    /// rho-keyed `try_fitted_with_rho` and the explicit-assignment
    /// [`Self::reconstruct_from_assignments`]) reads it so every reconstruction decodes collapsed slots
    /// identically (#1228, #1233).
    pub(crate) fn hybrid_linear_image_map(
        &self,
    ) -> std::collections::HashMap<usize, &crate::hybrid_split::AtomLinearImage> {
        // A fitted term carries its collapse policy on the post-fit
        // `hybrid_split_report`; an OOS term carries the same trained images on
        // `oos_linear_images` (#1228). At most one is `Some` in practice, but
        // prefer the report when both are present.
        if let Some(report) = self.hybrid_split_report.as_ref() {
            return report
                .verdicts
                .iter()
                .filter_map(|v| v.linear_image.as_ref().map(|img| (img.atom_idx, img)))
                .collect();
        }
        if let Some(images) = self.oos_linear_images.as_ref() {
            return images.iter().map(|img| (img.atom_idx, img)).collect();
        }
        std::collections::HashMap::new()
    }

    /// #1228 — attach the trained dictionary's hybrid-collapsed linear images to
    /// this (typically OOS) term so target-aware reconstruction decodes
    /// verdict-linear `d = 1` slots by the SAME straight sub-model the training
    /// reconstruction used, instead of the original curved decoder. Each image's
    /// `atom_idx` must be unique and index a real slot; an image whose channel
    /// count `p` disagrees with this term's output dim, or whose `atom_idx` is out
    /// of range, is rejected so a stale/mismatched payload cannot silently corrupt
    /// the reconstruction. Pass an empty vector (or never call this) for an
    /// all-curved OOS reconstruction.
    ///
    /// `pub` (not `pub(crate)`): this is part of the FFI surface — the gam-pyffi
    /// crate calls it from `latent_basis_and_sae_ffi.rs` to attach a trained
    /// dictionary's hybrid-linear images to an OOS reconstruction term (#1228).
    /// Downgrading it to `pub(crate)` breaks the gam-pyffi cdylib build with
    /// E0624 (the gam lib still compiles, so the lib build does not catch it).
    pub fn set_hybrid_linear_images(
        &mut self,
        images: Vec<crate::hybrid_split::AtomLinearImage>,
    ) -> Result<(), String> {
        let p = self.output_dim();
        let k_atoms = self.k_atoms();
        let mut seen = std::collections::HashSet::with_capacity(images.len());
        for img in &images {
            if !seen.insert(img.atom_idx) {
                return Err(format!(
                    "set_hybrid_linear_images: duplicate image for atom {}",
                    img.atom_idx
                ));
            }
            if img.atom_idx >= k_atoms {
                return Err(format!(
                    "set_hybrid_linear_images: atom_idx {} out of range (k_atoms={k_atoms})",
                    img.atom_idx
                ));
            }
            if img.b0.len() != p || img.b1.len() != p {
                return Err(format!(
                    "set_hybrid_linear_images: atom {} linear image has p=({}, {}) != output_dim {p}",
                    img.atom_idx,
                    img.b0.len(),
                    img.b1.len()
                ));
            }
            // #1777 — a collapse-rescued image's projection direction `v` must
            // have one entry per output channel so `coordinate_from_residual` can
            // project a held-out row's `p`-vector residual onto it.
            if let Some(v) = img.v.as_ref() {
                if v.len() != p {
                    return Err(format!(
                        "set_hybrid_linear_images: atom {} projection direction v has len {} != output_dim {p}",
                        img.atom_idx,
                        v.len()
                    ));
                }
            }
            if self.atoms[img.atom_idx].latent_dim() != 1 {
                return Err(format!(
                    "set_hybrid_linear_images: atom {} is not d=1; only d=1 slots collapse to a straight image",
                    img.atom_idx
                ));
            }
        }
        self.oos_linear_images = if images.is_empty() {
            None
        } else {
            Some(images)
        };
        Ok(())
    }

    /// Assemble the reconstruction `Σ_k a[i,k]·g_k(t_{ik})` from an EXPLICIT
    /// per-row assignment matrix, honouring the #1026 hybrid collapse when `collapse` is
    /// set: a verdict-linear `d = 1` slot decodes its straight sub-model image
    /// instead of its curved curve, exactly as the production `try_fitted` does.
    /// This shared assembler prevents callers from re-deriving the curved image
    /// by hand and silently bypassing the verdict.
    /// The atom coordinates (`t`) and decoded curves are the term's own fitted
    /// ones; only the assignment masses come from `assignments`. Because this
    /// entry point has no target, it explicitly refuses a collapse-rescued image;
    /// callers with a target must use
    /// `Self::reconstruct_with_atom_images_target_aware`.
    pub fn reconstruct_from_assignments(
        &self,
        assignments: ArrayView2<'_, f64>,
        collapse: bool,
    ) -> Result<Array2<f64>, String> {
        let n = self.n_obs();
        let p = self.output_dim();
        let k_atoms = self.k_atoms();
        if assignments.dim() != (n, k_atoms) {
            return Err(format!(
                "SaeManifoldTerm::reconstruct_from_assignments: assignments {:?} != ({n}, {k_atoms})",
                assignments.dim()
            ));
        }
        // #1026 — the collapse verdict must be REACHABLE from this public
        // explicit-assignment path even when no fit has run. When neither a fitted
        // `hybrid_split_report` nor attached `oos_linear_images` exists, adjudicate
        // fit-free from the CALLER'S assignments: any `d = 1` atom whose realized
        // decoded contribution `a_i·γ_k(t_i)` already lies in the straight lane
        // collapses to that line EV-neutrally (value preserved to the linearity
        // floor). These owned images are held here so the borrow the map takes
        // below outlives them; they are appended only when there is no fitted or
        // OOS collapse policy to defer to (a completed all-curved fit is respected).
        let fit_free_images: Vec<crate::hybrid_split::AtomLinearImage> = if collapse {
            self.collapse_fit_free_images(assignments)
        } else {
            Vec::new()
        };
        let linear_images = if collapse {
            let mut images = self.hybrid_linear_image_map();
            for image in &fit_free_images {
                images.entry(image.atom_idx).or_insert(image);
            }
            images
        } else {
            std::collections::HashMap::new()
        };
        if let Some(image) = linear_images
            .values()
            .find(|image| image.is_collapse_rescued())
        {
            return Err(format!(
                "SaeManifoldTerm::reconstruct_from_assignments: collapse-rescued atom {} requires reconstruct_with_atom_images_target_aware",
                image.atom_idx
            ));
        }
        let mut out = Array2::<f64>::zeros((n, p));
        // Per-row reconstruction: each row reads only immutable `&self`/`assignments`
        // state and writes ONLY its own `out` row (a per-row accumulation over atoms,
        // never a cross-row float reduction), so the row-parallel path is bit-identical
        // to the serial sweep (disjoint-writes determinism). Structural twin of the
        // reconstruction in `try_fitted_with_rho`; the only difference is that the
        // per-row mass here is read straight from the `assignments` view (no per-row
        // `?`), so the closure is infallible.
        let fill_out_row = |row: usize, out_row: &mut [f64], g_buf: &mut [f64]| {
            for atom_idx in 0..k_atoms {
                let a_k = assignments[[row, atom_idx]];
                if a_k == 0.0 {
                    continue;
                }
                if let Some(image) = linear_images.get(&atom_idx) {
                    let own_t = self.assignment.coords[atom_idx].as_matrix()[[row, 0]];
                    image.fill_row(own_t, g_buf);
                } else {
                    self.atoms[atom_idx].fill_decoded_row(row, g_buf);
                }
                for out_col in 0..p {
                    out_row[out_col] += a_k * g_buf[out_col];
                }
            }
        };
        let parallel = n >= SAE_LOSS_PARALLEL_ROW_MIN && gam_runtime::parallel::at_top_level();
        if parallel {
            use rayon::prelude::*;
            const CHUNK: usize = 32;
            // #1557 — pin any faer GEMM reached via `fill_decoded_row` / `image.fill_row`
            // to `Par::Seq` so nested faer does not re-fan the pool (bit-identical).
            gam_runtime::parallel::fan_out(|| {
                out.axis_chunks_iter_mut(ndarray::Axis(0), CHUNK)
                    .into_par_iter()
                    .enumerate()
                    .for_each(|(chunk, mut block)| {
                        with_nested_parallel(|| {
                            let start = chunk * CHUNK;
                            let mut g_buf = vec![0.0_f64; p];
                            for local in 0..block.nrows() {
                                let row = start + local;
                                let mut out_row = block.row_mut(local);
                                let out_row = out_row.as_slice_mut().expect("contiguous out row");
                                fill_out_row(row, out_row, &mut g_buf);
                            }
                        });
                    })
            });
        } else {
            let mut g_buf = vec![0.0_f64; p];
            for row in 0..n {
                let mut out_row = out.row_mut(row);
                let out_row = out_row.as_slice_mut().expect("contiguous out row");
                fill_out_row(row, out_row, &mut g_buf);
            }
        }
        // #2023 C4 — Tier-0 shared mean add-back (no-op when inactive).
        self.add_tier0_mean_inplace(&mut out);
        Ok(out)
    }

    /// #1026 — the FIT-FREE hybrid-collapse verdict for the explicit-assignment
    /// reconstruction path, reachable WITHOUT a completed fit. For each eligible
    /// `d = 1` atom, form its realized decoded contribution `a_i·γ_k(t_i)` under
    /// the caller-supplied `assignments` and ask whether that contribution already
    /// lies in the straight lane `span{1, (t − t̄)}` to numerical tolerance
    /// ([`crate::hybrid_split::fit_free_linear_image`]). An atom that does earns a
    /// straight image (`v = None`, decoded at its own coordinate) so the collapse
    /// verdict becomes load-bearing on the reconstruction; a genuinely curved atom
    /// (line residual above the linearity floor) is left curved.
    ///
    /// This is the honest no-target adjudication: the fitted evidence comparison
    /// needs a response to price curvature against, but a term with no target can
    /// still observe that its realized image IS a line and collapse to it. The
    /// substitution is value-preserving to `√FIT_FREE_LINEAR_RELATIVE_FLOOR`
    /// relative amplitude, so it can never degrade the reconstruction
    /// (collapse-safety), while making the linear verdict reachable — exactly the
    /// #1026 "fit-free public path that attaches the linear verdict" contract.
    ///
    /// Eligibility mirrors [`Self::compute_hybrid_split_report`]: `d = 1`, an
    /// installed basis evaluator, the full curvature dial (`homotopy_eta == 1.0`),
    /// and a live coordinate dim matching the atom's latent dim.
    fn fit_free_hybrid_linear_images(
        &self,
        assignments: ArrayView2<'_, f64>,
    ) -> Vec<crate::hybrid_split::AtomLinearImage> {
        let n = self.n_obs();
        let p = self.output_dim();
        let k_atoms = self.k_atoms();
        if assignments.dim() != (n, k_atoms) {
            return Vec::new();
        }
        let mut images = Vec::new();
        let mut decoded_buf = vec![0.0_f64; p];
        for atom_idx in 0..k_atoms {
            let atom = &self.atoms[atom_idx];
            let eligible = atom.latent_dim() == 1
                && atom.basis_evaluator.is_some()
                && atom.homotopy_eta == 1.0
                && self.assignment.coords[atom_idx].latent_dim() == atom.latent_dim();
            if !eligible {
                continue;
            }
            let coords = self.assignment.coords[atom_idx]
                .as_matrix()
                .column(0)
                .to_owned();
            let assign = assignments.column(atom_idx).to_owned();
            // The atom's realized contribution `a_i·γ_k(t_i)` at every row — the
            // straight-lane test's target (its own decoded image, mass-scaled).
            let mut realized = Array2::<f64>::zeros((n, p));
            for row in 0..n {
                let a = assign[row];
                if a == 0.0 {
                    continue;
                }
                self.atoms[atom_idx].fill_decoded_row(row, &mut decoded_buf);
                for col in 0..p {
                    realized[[row, col]] = a * decoded_buf[col];
                }
            }
            if let Some(image) = crate::hybrid_split::fit_free_linear_image(
                atom_idx,
                coords.view(),
                assign.view(),
                realized.view(),
                crate::hybrid_split::FIT_FREE_LINEAR_RELATIVE_FLOOR,
            ) {
                images.push(image);
            }
        }
        images
    }

    /// The owned fit-free straight images that a `collapse = true`
    /// [`Self::reconstruct_from_assignments`] would layer UNDER any fitted /
    /// attached collapse policy for `assignments`. Empty when a completed fit
    /// (`hybrid_split_report`) or an attached OOS policy (`oos_linear_images`)
    /// already owns the collapse decision — those are respected verbatim.
    fn collapse_fit_free_images(
        &self,
        assignments: ArrayView2<'_, f64>,
    ) -> Vec<crate::hybrid_split::AtomLinearImage> {
        if self.hybrid_split_report.is_none() && self.oos_linear_images.is_none() {
            self.fit_free_hybrid_linear_images(assignments)
        } else {
            Vec::new()
        }
    }

    /// Target-aware reconstruction together with each effective, unweighted
    /// atom image and coordinate block. OOS reporting uses this entry so a
    /// hybrid-linear verdict changes both the summed reconstruction and the
    /// per-atom attribution exposed to callers.
    pub(crate) fn reconstruct_with_atom_images_target_aware(
        &self,
        target: ArrayView2<'_, f64>,
        assignments: ArrayView2<'_, f64>,
    ) -> Result<(Array2<f64>, Vec<Array2<f64>>, Vec<Array2<f64>>), String> {
        let (fitted, images, coords) =
            self.reconstruct_from_assignments_target_aware_impl(target, assignments, true)?;
        Ok((
            fitted,
            images.expect("capture=true materializes atom images"),
            coords.expect("capture=true materializes effective coordinates"),
        ))
    }

    fn reconstruct_from_assignments_target_aware_impl(
        &self,
        target: ArrayView2<'_, f64>,
        assignments: ArrayView2<'_, f64>,
        capture_atoms: bool,
    ) -> Result<
        (
            Array2<f64>,
            Option<Vec<Array2<f64>>>,
            Option<Vec<Array2<f64>>>,
        ),
        String,
    > {
        let n = self.n_obs();
        let p = self.output_dim();
        let k_atoms = self.k_atoms();
        if target.dim() != (n, p) || assignments.dim() != (n, k_atoms) {
            return Err(format!(
                "SaeManifoldTerm::reconstruct_with_atom_images_target_aware: target={:?}, assignments={:?} disagree with ({n}, {p}) and ({n}, {k_atoms})",
                target.dim(),
                assignments.dim()
            ));
        }
        let linear_images = self.hybrid_linear_image_map();
        let full_curved = self.reconstruct_from_assignments(assignments, false)?;
        // One `n × p` image per atom is the requested output (the out-of-sample
        // report's per-atom images), so all `K` are admitted on the memory governor's
        // ledger before any is allocated. A batch the process cannot hold is refused
        // instead of exhausting memory (#2900).
        let image_charge = if capture_atoms {
            Some(
                gam_runtime::resource::MemoryGovernor::global()
                    .try_reserve_dense_f64_copies(
                        n,
                        p,
                        k_atoms,
                        "SaeManifoldTerm per-atom reconstruction images",
                    )
                    .map_err(|error| {
                        format!(
                            "SaeManifoldTerm::reconstruct_with_atom_images_target_aware: refusing \
                             {k_atoms} per-atom {n}x{p} images: {error}"
                        )
                    })?,
            )
        } else {
            None
        };
        let mut atom_images = capture_atoms.then(|| {
            (0..k_atoms)
                .map(|_| Array2::<f64>::zeros((n, p)))
                .collect::<Vec<_>>()
        });
        let mut effective_coords = capture_atoms.then(|| {
            self.assignment
                .coords
                .iter()
                .map(|coords| coords.as_matrix())
                .collect::<Vec<_>>()
        });

        if linear_images.is_empty() {
            if let Some(images) = atom_images.as_mut() {
                let mut decoded = vec![0.0_f64; p];
                for (atom_index, image) in images.iter_mut().enumerate() {
                    for row in 0..n {
                        self.atoms[atom_index].fill_decoded_row(row, &mut decoded);
                        for output in 0..p {
                            image[[row, output]] = decoded[output];
                        }
                    }
                }
            }
            drop(image_charge);
            return Ok((full_curved, atom_images, effective_coords));
        }

        let mut out = Array2::<f64>::zeros((n, p));
        let mut decoded = vec![0.0_f64; p];
        let mut image_row = vec![0.0_f64; p];
        let mut residual = vec![0.0_f64; p];
        for row in 0..n {
            for atom_idx in 0..k_atoms {
                let mass = assignments[[row, atom_idx]];
                if mass == 0.0 && !capture_atoms {
                    continue;
                }
                if let Some(image) = linear_images.get(&atom_idx) {
                    let coordinate = if image.is_collapse_rescued() {
                        self.atoms[atom_idx].fill_decoded_row(row, &mut decoded);
                        for output in 0..p {
                            residual[output] = target[[row, output]] - full_curved[[row, output]]
                                + mass * decoded[output];
                        }
                        image.coordinate_from_residual(&residual).ok_or_else(|| {
                            format!(
                                "SaeManifoldTerm::reconstruct_with_atom_images_target_aware: collapse-rescued atom {atom_idx} cannot project a {p}-channel residual"
                            )
                        })?
                    } else {
                        self.assignment.coords[atom_idx].as_matrix()[[row, 0]]
                    };
                    image.fill_row(coordinate, &mut image_row);
                    if let Some(coords) = effective_coords.as_mut() {
                        coords[atom_idx][[row, 0]] = coordinate;
                    }
                } else {
                    self.atoms[atom_idx].fill_decoded_row(row, &mut image_row);
                }
                if let Some(images) = atom_images.as_mut() {
                    for output in 0..p {
                        images[atom_idx][[row, output]] = image_row[output];
                    }
                }
                if mass == 0.0 {
                    continue;
                }
                for output in 0..p {
                    out[[row, output]] += mass * image_row[output];
                }
            }
        }
        self.add_tier0_mean_inplace(&mut out);
        drop(image_charge);
        Ok((out, atom_images, effective_coords))
    }

    /// #1777 — TARGET-AWARE hybrid-collapsed reconstruction: identical to
    /// [`Self::try_fitted`] except that a #1026 COLLAPSE-RESCUED `d = 1` slot
    /// (whose linear image carries a projection direction `v`) recomputes each
    /// row's coordinate from THIS `target` as
    /// `uᵢ = ⟨y_i − Σ_{j≠k} f_j(x_i), v⟩` — its own leave-this-atom-out residual
    /// projected onto `v`. This projection is the only collapse-rescue coordinate
    /// model; there is no train-row cache or own-coordinate substitute.
    ///
    /// This is the SAME math the train split used to fit the image, so train and
    /// held-out rows use one model. Ordinary (non-rescued) straight images and
    /// curved slots are decoded exactly as in [`Self::try_fitted`]; they ignore
    /// `target`.
    ///
    /// `rho` selects the assignment-mass resolution (`Some` uses the ρ-keyed
    /// gates, `None` the persisted gates), mirroring `Self::try_fitted_with_rho`.
    /// This is the reconstruction path an OOS predict should call once the trained
    /// hybrid-linear images are attached via [`Self::set_hybrid_linear_images`].
    pub fn try_fitted_target_aware(
        &self,
        target: ArrayView2<'_, f64>,
        rho: Option<&SaeManifoldRho>,
    ) -> Result<Array2<f64>, String> {
        let n = self.n_obs();
        let p = self.output_dim();
        let k_atoms = self.k_atoms();
        if target.dim() != (n, p) {
            return Err(format!(
                "SaeManifoldTerm::try_fitted_target_aware: target {:?} != ({n}, {p})",
                target.dim()
            ));
        }
        let linear_images = self.hybrid_linear_image_map();
        // The all-curved reconstruction `full = Σ_j a_j·γ_j`, the same quantity the
        // train split's `target_resid_for` subtracts. A rescued slot `k`'s
        // leave-this-atom-out residual is then `target − full + a_k·γ_k`.
        let full_curved = self.try_fitted_with_rho(rho, false)?;
        let mut out = Array2::<f64>::zeros((n, p));
        // #2731 — one independent row at a time: every row reads immutable
        // state and writes only its own output row, so the rows fan across the
        // pool under the same gate every other row pass uses. Measured serial
        // on the p = 2048 / 32-chart shape: this reconstruction is inside the
        // collapse verdict and the reconstruction EV, ~4 s per joint-fit
        // iteration each.
        let fill_row = |row: usize, out_row: &mut [f64]| -> Result<(), String> {
            let mut g_buf = vec![0.0_f64; p];
            let mut decoded_buf = vec![0.0_f64; p];
            let mut resid_buf = vec![0.0_f64; p];
            let a = self.assignment.try_assignments_row(row)?;
            for atom_idx in 0..k_atoms {
                let a_k = a[atom_idx];
                if let Some(image) = linear_images.get(&atom_idx) {
                    if image.is_collapse_rescued() {
                        self.atoms[atom_idx].fill_decoded_row(row, &mut decoded_buf);
                        for col in 0..p {
                            resid_buf[col] = target[[row, col]] - full_curved[[row, col]]
                                + a_k * decoded_buf[col];
                        }
                        let coord = image.coordinate_from_residual(&resid_buf).ok_or_else(|| {
                            format!(
                                "SaeManifoldTerm::try_fitted_target_aware: collapse-rescued atom {atom_idx} cannot project a {p}-channel residual"
                            )
                        })?;
                        image.fill_row(coord, &mut g_buf);
                    } else {
                        let own_t = self.assignment.coords[atom_idx].as_matrix()[[row, 0]];
                        image.fill_row(own_t, &mut g_buf);
                    }
                } else {
                    self.atoms[atom_idx].fill_decoded_row(row, &mut g_buf);
                }
                for out_col in 0..p {
                    out_row[out_col] += a_k * g_buf[out_col];
                }
            }
            Ok(())
        };
        let parallel = n >= SAE_LOSS_PARALLEL_ROW_MIN && gam_runtime::parallel::at_top_level();
        if parallel {
            use rayon::prelude::*;
            gam_runtime::parallel::fan_out(|| {
                out.axis_iter_mut(ndarray::Axis(0))
                    .into_par_iter()
                    .enumerate()
                    .try_for_each(|(row, mut out_row)| {
                        let out_row = out_row.as_slice_mut().expect("contiguous output row");
                        fill_row(row, out_row)
                    })
            })?;
        } else {
            for (row, mut out_row) in out.axis_iter_mut(ndarray::Axis(0)).enumerate() {
                let out_row = out_row.as_slice_mut().expect("contiguous output row");
                fill_row(row, out_row)?;
            }
        }
        self.add_tier0_mean_inplace(&mut out);
        Ok(out)
    }

    pub fn try_fitted(&self) -> Result<Array2<f64>, String> {
        // Production/user-facing reconstruction: honours the #1026 hybrid-split
        // verdict (verdict-linear `d = 1` slots decode their straight sub-model).
        self.try_fitted_with_rho(None, true)
    }

    pub fn try_fitted_for_rho(&self, rho: &SaeManifoldRho) -> Result<Array2<f64>, String> {
        // Fitting reconstruction: the pure CURVED image at a specific `rho` (the
        // joint fit and the #1026 adjudication both require the uncollapsed
        // curve). Exposed for callers that need the rho-specific curved image
        // rather than the collapse-adjudicated production `try_fitted`.
        self.try_fitted_with_rho(Some(rho), false)
    }

    pub(crate) fn try_fitted_with_rho(
        &self,
        rho: Option<&SaeManifoldRho>,
        collapse: bool,
    ) -> Result<Array2<f64>, String> {
        let n = self.n_obs();
        let p = self.output_dim();
        let k_atoms = self.k_atoms();
        let mut out = Array2::<f64>::zeros((n, p));
        // #1026 — the curved/linear hybrid-split verdict is LOAD-BEARING on the
        // production reconstruction, not just a side report. When
        // [`Self::compute_hybrid_split_report`] (run post-fit in
        // `canonicalize_charts_post_fit`) adjudicated a `d = 1` atom's evidence
        // in favour of its straight (Θ→0) sub-model, the model's output
        // reconstruction (`fitted()` / `try_fitted` → predict and the user-facing
        // output) decodes that slot with its fitted linear image instead of its
        // curved decoded curve. The linear images are coordinate-keyed and
        // rho-independent (exact weighted-LS lines realised inside the
        // adjudication — no re-fit, no #1051 outer continuation).
        //
        // The collapse engages only when the caller asks for it (`collapse`):
        // the production `try_fitted` path. The pure-curved
        // `try_fitted_for_rho` opts out — the joint fit's loss/assembly optimise
        // the curved decoder coefficients and must see the curved image, and the
        // #1026 adjudication itself compares the curved fit against its straight
        // sub-model — both require the uncollapsed curve. (During fitting the
        // report is `None` regardless; it is only computed post-fit.)
        let linear_images = if collapse {
            self.hybrid_linear_image_map()
        } else {
            std::collections::HashMap::new()
        };
        if let Some(image) = linear_images
            .values()
            .find(|image| image.is_collapse_rescued())
        {
            return Err(format!(
                "SaeManifoldTerm::try_fitted: collapse-rescued atom {} requires try_fitted_target_aware",
                image.atom_idx
            ));
        }
        // Reuse a single scratch buffer across all (row, atom) pairs instead of
        // allocating a fresh `Array1<f64>` of length p per call.
        //
        // Per-row reconstruction: each row reads only immutable `&self` state and
        // writes ONLY its own `out` row. Every output cell is written exactly once
        // (a per-row accumulation over atoms — never a cross-row float reduction),
        // so the row-parallel path is bit-identical to the serial sweep
        // (disjoint-writes determinism).
        let fill_out_row =
            |row: usize, out_row: &mut [f64], g_buf: &mut [f64]| -> Result<(), String> {
                let a = match rho {
                    Some(_) => self.assignment.try_assignments_row(row)?,
                    None => self.assignment.try_assignments_row(row)?,
                };
                for atom_idx in 0..k_atoms {
                    let a_k = a[atom_idx];
                    if let Some(image) = linear_images.get(&atom_idx) {
                        // Verdict-linear slot: substitute the straight sub-model
                        // image at this row's fitted on-atom coordinate. Rescued
                        // images were refused above because they require a target.
                        let own_t = self.assignment.coords[atom_idx].as_matrix()[[row, 0]];
                        image.fill_row(own_t, g_buf);
                    } else {
                        self.atoms[atom_idx].fill_decoded_row(row, g_buf);
                    }
                    for out_col in 0..p {
                        out_row[out_col] += a_k * g_buf[out_col];
                    }
                }
                Ok(())
            };
        let parallel = n >= SAE_LOSS_PARALLEL_ROW_MIN && gam_runtime::parallel::at_top_level();
        if parallel {
            use rayon::prelude::*;
            const CHUNK: usize = 32;
            // Disjoint row-block writes via `axis_chunks_iter_mut`; per-worker
            // `g_buf` scratch. #1557 — wrap the chunk body in `with_nested_parallel`
            // so any faer GEMM reached via `fill_decoded_row` / `image.fill_row`
            // pins to `Par::Seq` rather than re-fanning the pool (bit-identical).
            gam_runtime::parallel::fan_out(|| {
                out.axis_chunks_iter_mut(ndarray::Axis(0), CHUNK)
                    .into_par_iter()
                    .enumerate()
                    .try_for_each(|(chunk, mut block)| -> Result<(), String> {
                        with_nested_parallel(|| {
                            let start = chunk * CHUNK;
                            let mut g_buf = vec![0.0_f64; p];
                            for local in 0..block.nrows() {
                                let row = start + local;
                                let mut out_row = block.row_mut(local);
                                let out_row = out_row.as_slice_mut().expect("contiguous out row");
                                fill_out_row(row, out_row, &mut g_buf)?;
                            }
                            Ok(())
                        })
                    })
            })?;
        } else {
            let mut g_buf = vec![0.0_f64; p];
            for row in 0..n {
                let mut out_row = out.row_mut(row);
                let out_row = out_row.as_slice_mut().expect("contiguous out row");
                fill_out_row(row, out_row, &mut g_buf)?;
            }
        }
        // #2023 C4 — Tier-0 shared mean add-back (no-op when inactive).
        self.add_tier0_mean_inplace(&mut out);
        Ok(out)
    }

    /// Per-atom **leave-one-atom-out (LOAO) explained-variance contribution**
    /// (#1026): for each atom `k`, the drop in reconstruction explained variance
    /// `ΔEV_k = EV(full) − EV(full ⊖ atom_k)` when that atom's contribution
    /// `a[i,k]·g_k(coord[i,k])` is removed from the assembled reconstruction and
    /// nothing else is refit. Because every atom adds linearly into the same
    /// fitted reconstruction (`fitted[i] = Σ_k a[i,k]·g_k`), zeroing one atom is
    /// the exact "this atom withheld" counterfactual, and the EV it was earning
    /// is `EV(full) − EV(without k)`. This is the per-atom held-out EV
    /// attribution the #1026 roadmap pairs with each atom's fitted turning `Θ`:
    /// a `Θ ≈ 0` atom earning a large `ΔEV` is a linear-tail direction; a
    /// high-`Θ` atom earning a large `ΔEV` is a genuine curved family carrying
    /// reconstruction it would otherwise shatter into `N(ε) ≈ Θ/(2√(2ε))` linear
    /// directions. Pure read-only diagnostic — never mutates any atom.
    ///
    /// Returns one `Option<f64>` per atom in atom order; `None` for an atom
    /// whose ⊖-reconstruction EV is undefined (degenerate target variance), and
    /// `None` for the whole vector if the full-reconstruction EV is undefined.
    /// #1026: the load-bearing curved-vs-linear hybrid-split verdict for the
    /// fitted dictionary, or `None` until [`Self::canonicalize_charts_post_fit`]
    /// has run (or when no `d = 1` atom is eligible). Surfaced in the Python model
    /// output so the user sees which atoms genuinely earn their curvature.
    pub fn hybrid_split_report(&self) -> Option<&crate::hybrid_split::SaeHybridSplitReport> {
        self.hybrid_split_report.as_ref()
    }

    /// Build the #1026 curved-vs-linear hybrid-split report by adjudicating each
    /// eligible `d = 1` atom's fitted curved image against its straight (linear
    /// special-case) sub-model on the common rank-aware quasi-Laplace score scale.
    ///
    /// Both candidates are scored against the SAME data — the atom's
    /// leave-this-atom-out response residual `y_resp = target − (full − a_k·γ_k)`
    /// (#1202) — over its assigned rows: the curved candidate predicts its actual
    /// mass-scaled contribution `a_k·γ_k`, the linear candidate the best
    /// mass-weighted straight line fit to `y_resp` (the collapsed linear lane —
    /// closed form, NOT the broken euclidean outer fit path of #1051). Linear is
    /// the curved family's nested `Θ = 0` sub-model on common data, so the
    /// per-slot evidence argmin is a genuine match-or-beat comparison. Eligible
    /// atoms are `d = 1` atoms with an installed evaluator at the full curvature
    /// dial (`homotopy_eta == 1.0`) whose live coordinate dim still matches the
    /// atom's latent dim. Returns `None` when no reconstruction `target` is
    /// supplied (there is no data to adjudicate against).
    pub fn compute_hybrid_split_report(
        &self,
        rho: &SaeManifoldRho,
        target: Option<ArrayView2<'_, f64>>,
    ) -> Result<Option<crate::hybrid_split::SaeHybridSplitReport>, String> {
        let n = self.n_obs();
        let p = self.output_dim();
        // Per-atom held-out `ΔEV_k` (leave-one-atom-out explained-variance drop),
        // paired with each atom's fitted turning Θ onto the verdict so the report
        // carries the #1026 `(Θ, ΔEV)` frontier point as structured data. Absent
        // when no reconstruction target is supplied.
        let loao_ev: Vec<Option<f64>> = match target {
            Some(t) => self.per_atom_loao_explained_variance(t, rho)?,
            None => vec![None; self.k_atoms()],
        };
        let delta_ev_for =
            |atom_idx: usize| -> Option<f64> { loao_ev.get(atom_idx).copied().flatten() };
        // The common-evidence comparison (#1202) scores both candidates against
        // the response data the atom is responsible for. That requires a target;
        // with none supplied there is nothing to adjudicate against, so no report.
        let Some(target) = target else {
            return Ok(None);
        };
        if target.dim() != (n, p) {
            return Err(format!(
                "SaeManifoldTerm::compute_hybrid_split_report: target {:?} != ({n}, {p})",
                target.dim()
            ));
        }
        // Per-row assignment masses (once), so each atom's weighted straight-line
        // fit uses the same row weighting the joint reconstruction loss does.
        let mut weights: Vec<Array1<f64>> = Vec::with_capacity(n);
        for row in 0..n {
            weights.push(self.assignment.try_assignments_row(row)?);
        }
        // The full assembled reconstruction `Σ_k a[i,k]·γ_k`, computed once. Each
        // atom's leave-this-atom-out response residual is `y_resp = target −
        // (full − a_k·γ_k)`, the data both that atom's candidates fit (#1202).
        let full = self.try_fitted_for_rho(rho)?;
        let eligible: Vec<usize> = (0..self.k_atoms())
            .filter(|&atom_idx| {
                let atom = &self.atoms[atom_idx];
                atom.latent_dim() == 1
                    && atom.basis_evaluator.is_some()
                    && atom.homotopy_eta == 1.0
                    && self.assignment.coords[atom_idx].latent_dim() == atom.latent_dim()
            })
            .collect();
        // Per-atom fitted decoded image at every row (the curved candidate's
        // realized curve, which the linear candidate must approximate).
        let coords_for = |atom_idx: usize| -> Array1<f64> {
            self.assignment.coords[atom_idx]
                .as_matrix()
                .column(0)
                .to_owned()
        };
        let assign_for = |atom_idx: usize| -> Array1<f64> {
            Array1::from_iter((0..n).map(|row| weights[row][atom_idx]))
        };
        let decoded_for = |atom_idx: usize| -> Array2<f64> {
            let mut decoded = Array2::<f64>::zeros((n, p));
            let mut buf = vec![0.0_f64; p];
            for row in 0..n {
                self.atoms[atom_idx].fill_decoded_row(row, &mut buf);
                for col in 0..p {
                    decoded[[row, col]] = buf[col];
                }
            }
            decoded
        };
        // The atom's leave-this-atom-out response residual `y_resp = target −
        // (full − a_k·γ_k) = (target − full) + a_k·γ_k`. Both the curved and the
        // linear candidate are scored against this on common data (#1202).
        let target_resid_for = |atom_idx: usize| -> Array2<f64> {
            let mut resid = Array2::<f64>::zeros((n, p));
            let mut buf = vec![0.0_f64; p];
            for row in 0..n {
                let a_k = weights[row][atom_idx];
                self.atoms[atom_idx].fill_decoded_row(row, &mut buf);
                for col in 0..p {
                    resid[[row, col]] = target[[row, col]] - full[[row, col]] + a_k * buf[col];
                }
            }
            resid
        };
        let manifold_for = |atom_idx: usize| -> gam_terms::latent::LatentManifold {
            self.assignment.coords[atom_idx].manifold().clone()
        };
        // #1026 EV-preservation gate denominator: the full target's total
        // column-centered variance `SST_full` (the SAME `sst` the reconstruction
        // EV is measured against), so the gate vetoes any collapse that would drop
        // full-reconstruction EV by more than its tolerance.
        let total_centered_variance = {
            let mut tss = 0.0_f64;
            for col in 0..p {
                let mut mean = 0.0_f64;
                for row in 0..n {
                    mean += target[[row, col]];
                }
                mean /= n as f64;
                for row in 0..n {
                    let c = target[[row, col]] - mean;
                    tss += c * c;
                }
            }
            tss
        };
        // #16 DEMOTE rank-charge noise floor: the full-reconstruction residual
        // variance φ̂ = ‖target − full‖² / (n·p). This is tier2's sanctioned fallback
        // for the MP edge when the term's exact reconstruction_dispersion isn't in
        // scope at the hybrid-split site; the MP rank count is R-robust for real
        // (signal ≫ noise) circles, so the demote decision is currency-consistent.
        let dispersion_r = {
            let mut rss = 0.0_f64;
            for row in 0..n {
                for col in 0..p {
                    let r = target[[row, col]] - full[[row, col]];
                    rss += r * r;
                }
            }
            let denom = (n * p).max(1) as f64;
            rss / denom
        };
        crate::hybrid_split::build_hybrid_split_report(
            &self.atoms,
            eligible.into_iter(),
            coords_for,
            assign_for,
            decoded_for,
            target_resid_for,
            manifold_for,
            delta_ev_for,
            total_centered_variance,
            dispersion_r,
        )
    }

    pub fn per_atom_loao_explained_variance(
        &self,
        target: ArrayView2<'_, f64>,
        rho: &SaeManifoldRho,
    ) -> Result<Vec<Option<f64>>, String> {
        let n = self.n_obs();
        let p = self.output_dim();
        let k_atoms = self.k_atoms();
        if target.dim() != (n, p) {
            return Err(format!(
                "SaeManifoldTerm::per_atom_loao_explained_variance: target {:?} != ({n}, {p})",
                target.dim()
            ));
        }
        let full = self.try_fitted_for_rho(rho)?;
        let Some(ev_full) = reconstruction_explained_variance(target, full.view()) else {
            return Ok(vec![None; k_atoms]);
        };
        // Cache each row's assignment weights once, then subtract a single
        // atom's decoded contribution per LOAO pass instead of reassembling the
        // whole dictionary k times.
        let mut weights: Vec<Array1<f64>> = Vec::with_capacity(n);
        for row in 0..n {
            weights.push(self.assignment.try_assignments_row(row)?);
        }
        let mut g_buf = vec![0.0_f64; p];
        let mut out = Vec::with_capacity(k_atoms);
        for atom_idx in 0..k_atoms {
            let mut without = full.clone();
            for row in 0..n {
                let a_k = weights[row][atom_idx];
                if a_k == 0.0 {
                    continue;
                }
                self.atoms[atom_idx].fill_decoded_row(row, &mut g_buf);
                let mut without_row = without.row_mut(row);
                for out_col in 0..p {
                    without_row[out_col] -= a_k * g_buf[out_col];
                }
            }
            out.push(
                reconstruction_explained_variance(target, without.view())
                    .map(|ev_without| ev_full - ev_without),
            );
        }
        Ok(out)
    }

    /// #1026 ladder item 2/3 — the AMORTIZED ENCODER, wired from the fitted
    /// dictionary. Builds the offline certified `EncodeAtlas` over this term's
    /// frozen atoms and encodes a target corpus `targets` (`n × p`) through the
    /// per-chart distilled Jacobian predictor, with the Kantorovich certificate
    /// supplying chart-aware starts. Those starts are then refined together by
    /// the frozen dictionary's shared-residual objective. The returned
    /// `JointEncodeResult` carries one coordinate block per atom plus a
    /// numerical joint-stationarity mask; it does not mislabel a composition of
    /// per-atom certificates as a certificate for the multi-atom problem.
    ///
    /// The distilled map and per-atom atlas are initializer machinery only. A
    /// row whose cheap start is not certifiable tries the atlas's colder start;
    /// either way, the final coordinates come from the joint residual solve and
    /// its explicit first-order convergence verdict.
    ///
    /// Magic by default: the atlas's worst-case bounds are auto-derived from the
    /// fit — `amplitude_bound[k]` is the largest fitted assignment mass `a[i,k]`
    /// the encode can produce for atom `k` (the encode recovers `t` from
    /// `x ≈ z·γ_k(t)` at amplitude `z = a[i,k]`), and `target_norm_bound` is the
    /// largest target row norm — so no caller supplies a knob. Per-row amplitudes
    /// are the fitted assignment masses for the same target the dictionary was fit
    /// against; an external corpus reuses the per-row masses the assignment
    /// produces for it upstream (passed in `amplitudes`, one column per atom).
    pub fn amortized_encode_target(
        &self,
        targets: ArrayView2<'_, f64>,
        amplitudes: ArrayView2<'_, f64>,
    ) -> Result<crate::encode::JointEncodeResult, String> {
        let p = self.output_dim();
        let k_atoms = self.k_atoms();
        let n = targets.nrows();
        if targets.ncols() != p {
            return Err(format!(
                "SaeManifoldTerm::amortized_encode_target: targets have {} cols but output_dim is {p}",
                targets.ncols()
            ));
        }
        if amplitudes.dim() != (n, k_atoms) {
            return Err(format!(
                "SaeManifoldTerm::amortized_encode_target: amplitudes {:?} must be (n={n}, K={k_atoms})",
                amplitudes.dim()
            ));
        }

        // Magic-by-default offline bounds, auto-derived from the fit so no caller
        // supplies a knob. `target_norm_bound` is the largest target row L2 norm
        // (bounds `‖x‖` over the corpus); `amplitude_bound[k]` is the largest
        // fitted assignment mass for atom `k` (bounds `|z_k|`).
        let mut target_norm_bound = 0.0_f64;
        for row in 0..n {
            let norm = targets.row(row).dot(&targets.row(row)).sqrt();
            if norm.is_finite() && norm > target_norm_bound {
                target_norm_bound = norm;
            }
        }
        let mut amplitude_bound = vec![0.0_f64; k_atoms];
        for atom_idx in 0..k_atoms {
            let mut bound = 0.0_f64;
            for row in 0..n {
                let z = amplitudes[[row, atom_idx]].abs();
                if z.is_finite() && z > bound {
                    bound = z;
                }
            }
            // The sup itself, with no floor. The encode `L`
            // (`hessian_lipschitz_constant`) is nondecreasing in `|z|`, so the sup
            // bounds it for every row of this corpus. Any larger bound only inflates
            // each row's Kantorovich `h = β·η·L` and flags certifiable starts.
            // Posterior gates lie in `[0, 1]`, so a floor at 1 would replace every
            // atom's bound by 1. An atom with no active row gets the exact `L` of
            // its zero-amplitude objective (the data term's part vanishes), which
            // is the only amplitude this corpus encodes it at.
            amplitude_bound[atom_idx] = bound;
        }

        let atlas = crate::encode::EncodeAtlas::build(
            &self.atoms,
            &amplitude_bound,
            target_norm_bound,
            crate::encode::AtlasConfig::default(),
        )?;

        // F3 — certify against the TRUE encode objective whenever it departs from
        // the bare Euclidean, prior-free field the fast path assumes: either the
        // installed per-row metric WHITENS THE LIKELIHOOD (GLS reconstruction loss
        // `½ rᵀ M_n r`, `M_n = U_n U_nᵀ`), or a latent ARD / von-Mises coordinate
        // prior was fitted on `t` (`atom.ard_precisions`). In either case a bare
        // Euclidean encode certifies the root of a DIFFERENT problem, so route every
        // (row, atom) through the metric-and-prior-aware certified encode
        // (`certified_encode_row_with_objective`).
        //
        // Metric gate is `whitens_likelihood()`, NOT merely non-Euclidean: the
        // gauge-only `OutputFisher`/`OutputFisherDownstream` provenances leave the
        // data loss isotropic (whitening by them would be the #980 failure mode —
        // silently replacing the reconstruction loss with a Fisher pullback). Only
        // `WhitenedStructured` (estimated noise model) and `BehavioralFisher`
        // (GLS-in-nats, elected) actually price `½ rᵀ M_n r`. When active the
        // residual and SSE guard are whitened by the row factor `U_n`, and the
        // offline chart Lipschitz is scaled by the global bound
        // `max_n tr(M_n) ≥ max_n ‖M_n‖` (for PSD `M_n`, `‖M_n‖ = λ_max ≤ tr(M_n)`).
        //
        // The ARD precisions `α_a = exp(log_ard[k][a])` were stamped onto each atom
        // from the terminal rho at finalization (`canonicalize_charts_post_fit`), so
        // the encode adds the SAME coordinate prior gradient / Hessian / Lipschitz
        // the fit used. The distilled fast path is PRESERVED — the same
        // amortized-then-certified cascade as the Euclidean branch, but both tiers
        // certify under the objective (`*_with_objective`), so structured/prior fits
        // keep the one-mat-vec encode without a broad slow-path regression.
        // Euclidean-metric, prior-free fits (empty `log_ard`) skip this branch and
        // take the cascade below bit-for-bit unchanged.
        let metric = self.row_metric.as_ref().filter(|m| m.whitens_likelihood());
        let (metric_rank, metric_norm_bound) = match metric {
            Some(m) => {
                if m.p_out() != p || m.n_rows() != n {
                    return Err(format!(
                        "SaeManifoldTerm::amortized_encode_target: row_metric is ({} rows, \
                         p={}) but target is (n={n}, p={p})",
                        m.n_rows(),
                        m.p_out()
                    ));
                }
                let bound = m.row_traces().iter().copied().fold(0.0_f64, f64::max);
                (m.metric_rank(), bound)
            }
            None => (0usize, 1.0_f64),
        };
        let mut coords: Vec<Array2<f64>> = self
            .atoms
            .iter()
            .map(|a| Array2::<f64>::zeros((n, a.latent_dim())))
            .collect();
        let mut converged = vec![false; n];

        for row in 0..n {
            let u_row = metric.map(|m| {
                Array2::<f64>::from_shape_fn((p, metric_rank), |(i, k)| m.factor_entry(row, i, k))
            });
            let mut starts = Vec::with_capacity(k_atoms);
            for atom_idx in 0..k_atoms {
                let atom = &self.atoms[atom_idx];
                let prior_alpha = atom
                    .ard_precisions
                    .as_ref()
                    .filter(|pa| !pa.is_empty())
                    .and_then(|pa| pa.as_slice());
                let objective = crate::encode::EncodeObjective {
                    metric_factor: u_row.as_ref().map(|u| u.view()),
                    prior_alpha,
                    metric_norm_bound,
                };
                let amplitude = amplitudes[[row, atom_idx]];
                let (mut start, start_cert) = atlas.amortized_encode_row_with_objective(
                    atom,
                    atom_idx,
                    targets.row(row),
                    amplitude,
                    &objective,
                )?;
                if !start_cert.certified() {
                    let (cold, cold_cert) = atlas.certified_encode_row_with_objective(
                        atom,
                        atom_idx,
                        targets.row(row),
                        amplitude,
                        &objective,
                    )?;
                    // A valid per-atom certificate improves the initializer. If it
                    // is unavailable, retain the finite amortized chart start; the
                    // joint solver below, not this initializer, decides validity.
                    if cold_cert.certified() {
                        start = cold;
                    }
                }
                starts.push(start);
            }

            let (joint, row_converged) = crate::encode::joint_encode_refine_row(
                &self.atoms,
                &starts,
                targets.row(row),
                amplitudes.row(row),
                u_row.as_ref().map(|u| u.view()),
            )?;
            for atom_idx in 0..k_atoms {
                coords[atom_idx].row_mut(row).assign(&joint[atom_idx]);
            }
            converged[row] = row_converged;
        }
        Ok(crate::encode::JointEncodeResult::new(coords, converged))
    }

    /// #1026 — the fitted per-row assignment masses `a[i,k]` (the activation
    /// amplitudes `z_k` the amortized encode recovers `t` against), as an
    /// `n × K` matrix. These are the posterior assignment intensities `a_{ik}`
    /// that `Self::try_fitted_with_rho` multiplies into each atom's decoded row.
    pub fn fitted_assignment_amplitudes(&self) -> Result<Array2<f64>, String> {
        let n = self.n_obs();
        let k_atoms = self.k_atoms();
        let mut amplitudes = Array2::<f64>::zeros((n, k_atoms));
        for row in 0..n {
            let a = self.assignment.try_assignments_row(row)?;
            for atom_idx in 0..k_atoms {
                amplitudes[[row, atom_idx]] = a[atom_idx];
            }
        }
        Ok(amplitudes)
    }

    /// #1154 — amortized-encoder consistency of the CURRENT dictionary against
    /// its own fit-time target. This is the co-training signal of the joint
    /// amortized-encoder + penalized quasi-Laplace loop (Design A): the amortized (one-mat-vec)
    /// encode is built from the *current* fitted decoder, run on `targets`, and
    /// scored on two principled axes —
    ///
    /// * `recon_consistency` (the bilinear part of the co-training loss): the
    ///   mean per-element squared gap between the **amortized** reconstruction
    ///   `Σ_k z_k · Φ_k(t̂_k) B_k` (decode the amortized coords) and the
    ///   **exact** fitted reconstruction `Σ_k z_k · Φ_k(t_k^*) B_k` the inner
    ///   solve converged to. A dictionary whose encode map is well-approximated
    ///   to first order by the per-chart IFT predictor scores near zero; a
    ///   dictionary the amortized encoder *cannot* invert faithfully (sharp
    ///   curvature, poorly-charted regions) scores high. Minimising this jointly
    ///   with penalized quasi-Laplace steers the fit toward dictionaries that admit a fast,
    ///   faithful amortized encode — the architectural co-adaptation #1154 adds.
    /// * `unconverged_fraction`: the share of rowwise joint shared-residual
    ///   solves that did not meet the first-order stationarity tolerance.
    ///
    /// Shared-residual refinement keeps the reported reconstruction tied to the
    /// fitted multi-atom objective; the convergence fraction records rows that
    /// did not reach its first-order tolerance.
    pub fn amortized_encoder_consistency(
        &self,
        targets: ArrayView2<'_, f64>,
        rho: &SaeManifoldRho,
    ) -> Result<AmortizedEncoderConsistency, String> {
        let n = self.n_obs();
        let p = self.output_dim();
        let k_atoms = self.k_atoms();
        if targets.dim() != (n, p) {
            return Err(format!(
                "SaeManifoldTerm::amortized_encoder_consistency: targets {:?} must be (n={n}, p={p})",
                targets.dim()
            ));
        }
        let amplitudes = self.fitted_assignment_amplitudes()?;
        let encodes = self.amortized_encode_target(targets, amplitudes.view())?;
        // The EXACT fitted reconstruction the inner solve converged to (pure
        // curved image, rho-keyed) is the supervision target for the amortized
        // reconstruction. Both are n×p ambient, so the comparison is layout-free.
        let exact_recon = self.try_fitted_for_rho(rho)?;

        // Build the amortized reconstruction Σ_k z_k · Φ_k(t̂_k) B_k by decoding
        // each atom's amortized coords through that atom's own basis evaluator.
        let mut amortized_recon = Array2::<f64>::zeros((n, p));
        for atom_idx in 0..k_atoms {
            let atom = &self.atoms[atom_idx];
            let evaluator = atom.basis_evaluator.as_ref().ok_or_else(|| {
                format!("amortized_encoder_consistency: atom {atom_idx} has no basis evaluator")
            })?;
            let coord_block = &encodes.coords[atom_idx];
            // Decode the amortized coords: Φ_k(t̂) is (n × M_k); B_k is (M_k × p).
            let (phi, _jac) = evaluator.evaluate(coord_block.view())?;
            // Decode `Φ_k(t̂) · B_k` (n×M · M×p) through the faer GEMM; small
            // shapes fall back to `ndarray::dot` inside `fast_ab` (reduction
            // order may differ, acceptable per the crate convention).
            let decoded = fast_ab(&phi, atom.decoder_coefficients()); // (n × p)
            for row in 0..n {
                let z = amplitudes[[row, atom_idx]];
                if z == 0.0 {
                    continue;
                }
                for col in 0..p {
                    amortized_recon[[row, col]] += z * decoded[[row, col]];
                }
            }
        }

        let mut sse = 0.0_f64;
        for row in 0..n {
            for col in 0..p {
                let gap = amortized_recon[[row, col]] - exact_recon[[row, col]];
                sse += gap * gap;
            }
        }
        let denom = (n.max(1) * p.max(1)) as f64;
        let recon_consistency = sse / denom;
        let total_encodes = n.max(1) as f64;
        let unconverged_fraction = encodes.unconverged_count as f64 / total_encodes;

        Ok(AmortizedEncoderConsistency {
            recon_consistency,
            unconverged_fraction,
            n_unconverged: encodes.unconverged_count,
            n_encodes: n,
        })
    }

    /// #1154 item 2 — warm-start the inner latent coordinates from the amortized
    /// encoder (Design A). Builds per-chart starts from the current dictionary,
    /// refines all atoms against the shared row residual, and overwrites stored
    /// latent coordinates only on rows whose joint solve reaches first-order
    /// stationarity. Unconverged rows are left at their current coordinates, so the
    /// warm-start can only help. The subsequent inner Newton refines from this seed to
    /// the SAME stationary point (the warm-start changes only the basin entry,
    /// not the root), so the penalized quasi-Laplace λ-gradient stays exactly the implicit-function
    /// path and the criterion is unchanged at convergence — the amortized encoder
    /// only accelerates/co-adapts the inner solve, it never replaces the
    /// stationary point.
    ///
    /// Returns the number of rows actually warm-started — rows whose joint solve
    /// converged and cleared the per-row acceptance guard — for
    /// instrumentation / tests. A first-build dictionary with no usable charts, or
    /// an already-converged one whose seeds are all rejected, simply warm-starts
    /// nothing and returns 0 (the inner state is left byte-for-byte unchanged).
    pub fn warm_start_latents_from_amortized_encoder(
        &mut self,
        target: ArrayView2<'_, f64>,
        rho: &SaeManifoldRho,
    ) -> Result<usize, String> {
        let n = self.n_obs();
        let k_atoms = self.k_atoms();
        if n == 0 || k_atoms == 0 {
            return Ok(0);
        }
        let amplitudes = self.fitted_assignment_amplitudes()?;
        let encodes = self.amortized_encode_target(target, amplitudes.view())?;
        let p = self.output_dim();
        // Per-row reconstruction squared error BEFORE any seed is applied. The
        // amortized encoder is an approximate inverse: on a not-yet-converged
        // dictionary its converged rows accelerate the inner solve, but against an
        // ALREADY-converged (per-row optimal) dictionary a seed can only move a
        // coord off its optimum. Adopting such a seed would corrupt a good inner
        // state — precisely the regression the warm-start contract forbids ("changes
        // basin entry, not root"). So each converged seed is applied under a per-row
        // acceptance guard: a row keeps the encoder coord only if it does not worsen
        // that row's reconstruction. This makes the warm-start a monotone operation
        // on the reconstruction objective (post-warm per-row SSE ≤ pre-warm), so
        // recovery can never regress, while still adopting every seed that helps.
        let row_sse = |fitted: &Array2<f64>, row: usize| -> f64 {
            let mut acc = 0.0_f64;
            for col in 0..p {
                let r = target[[row, col]] - fitted[[row, col]];
                acc += r * r;
            }
            acc
        };
        let pre_fitted = self.try_fitted_for_rho(rho)?;
        let pre_sse: Vec<f64> = (0..n).map(|row| row_sse(&pre_fitted, row)).collect();

        // Snapshot the pre-warm coords so a rejected row can be reverted exactly.
        let orig_coords: Vec<Array2<f64>> = (0..k_atoms)
            .map(|atom_idx| self.assignment.coords[atom_idx].as_matrix())
            .collect();
        // Tentatively apply every converged joint solution, then accept/reject per row.
        let mut candidate_rows: Vec<bool> = vec![false; n];
        for atom_idx in 0..k_atoms {
            let d = self.atoms[atom_idx].latent_dim();
            if d == 0 {
                continue;
            }
            let coord_block = &encodes.coords[atom_idx];
            let mut coords = orig_coords[atom_idx].clone();
            if coords.dim() != (n, d) {
                return Err(format!(
                    "warm_start_latents_from_amortized_encoder: atom {atom_idx} coords {:?} != (n={n}, d={d})",
                    coords.dim()
                ));
            }
            for row in 0..n {
                if !encodes.converged[row] {
                    continue;
                }
                for axis in 0..d {
                    coords[[row, axis]] = coord_block[[row, axis]];
                }
                candidate_rows[row] = true;
            }
            // `as_matrix` lays coords out row-major (`[[row, axis]]`), exactly the
            // `values[row*d + axis]` order `set_flat` expects, so a plain
            // row-major iterator reconstructs the flat vector.
            let flat = Array1::from_iter(coords.iter().copied());
            self.assignment.coords[atom_idx].set_flat(flat.view());
        }
        // The basis caches must follow the freshly-seeded coords so the fit (and the
        // acceptance check just below) evaluates Φ at the warm-started t̂.
        self.refresh_basis_from_current_coords()?;

        // Reject the seed on any row that got worse, reverting ALL of that row's atom
        // coords to the snapshot. Reconstruction couples atoms within a row, so the
        // accept/reject decision is per row, not per (row, atom). The comparison is
        // exact: the reconstruction and the basis refresh are row-local, so a seed
        // that leaves a row's coords bitwise unchanged reproduces its SSE bitwise and
        // is kept, while any worsening is reverted to the snapshot (always safe).
        let post_fitted = self.try_fitted_for_rho(rho)?;
        let accepted: Vec<bool> = (0..n)
            .map(|row| candidate_rows[row] && row_sse(&post_fitted, row) <= pre_sse[row])
            .collect();
        let mut reverted_any = false;
        for atom_idx in 0..k_atoms {
            let d = self.atoms[atom_idx].latent_dim();
            if d == 0 {
                continue;
            }
            let mut coords = self.assignment.coords[atom_idx].as_matrix();
            let mut changed = false;
            for row in 0..n {
                if candidate_rows[row] && !accepted[row] {
                    for axis in 0..d {
                        coords[[row, axis]] = orig_coords[atom_idx][[row, axis]];
                    }
                    changed = true;
                }
            }
            if changed {
                let flat = Array1::from_iter(coords.iter().copied());
                self.assignment.coords[atom_idx].set_flat(flat.view());
                reverted_any = true;
            }
        }
        if reverted_any {
            self.refresh_basis_from_current_coords()?;
        }

        let warm_started = accepted.iter().filter(|&&a| a).count();
        Ok(warm_started)
    }

    /// #4611 — the walk-level acceptance guard on the amortized latent warm
    /// start: complete the warm-start contract ("changes basin entry, not
    /// root") at the level the measured hazard lives.
    ///
    /// The per-row acceptance guard inside
    /// [`Self::warm_start_latents_from_amortized_encoder`] is monotone in the
    /// row's reconstruction SSE, but the encoder re-seeds coords toward the
    /// UNPENALIZED per-row reconstruction optimum while the inner solve's
    /// optimum is the PENALIZED one; on a rank-deficient atom's penalty those
    /// differ materially, the SSE guard is penalty-blind, and the seeded walk
    /// then commits to the #1117 data-supported rank screen's contraction —
    /// the silent width loss that makes criterion values incommensurable
    /// across ρ states (#4611, #2822). The walk-level guard prices the BASIN
    /// the seed would enter before the refine loop pays for it:
    ///
    /// 1. Clone the freshly seeded term, clear the clone's `collapse_events`
    ///    (the criterion's own pre-initial-fit state, construction_quasi_
    ///    laplace.rs), and run EXACTLY ONE budgeted round — the criterion's
    ///    own initial fit (`run_joint_fit_arrow_schur_for_quasi_laplace`),
    ///    same function, same parameters, same seeded state, so the probe's
    ///    round 1 IS the walk's round 1 (the #4620 prefix-identity receipts).
    ///    The probe runs on a CLONE, so the live term is byte-for-byte
    ///    untouched whether the seed is accepted or not — the accept path is
    ///    today's walk bitwise, with no round shift (the in-place probe of
    ///    #4620 consumed round 1; this shape pays it on the clone instead).
    /// 2. Read the per-atom data-Gram conditioning `λ_min/λ_max` — the
    ///    screen's own operand (`accumulate_decoder_gram` → symmetrise →
    ///    `eigh`), over exactly the atoms the screen can act on (a second
    ///    jet; `reduce_atoms_to_data_supported_rank` never reduces the
    ///    others) — TWICE: the HANDED state (the clone pre-round, bitwise
    ///    the live term the criterion's initial fit is handed — the entry
    ///    stages are measured gram-neutral, #4619) and the EXIT state after
    ///    the round (the post-round read equals the iterate stream's EXIT
    ///    read: the post-loop machinery is measured bitwise gram-neutral on
    ///    every round, #4619).
    /// 3. Reject when any atom's conditioning COLLAPSES within the round by
    ///    more than
    ///    [`SAE_MANIFOLD_WARM_START_BASIN_GUARD_DROP_FACTOR`] — the
    ///    data-mass WITHDRAWAL, the causal signature of the basin
    ///    commitment (#4611's mechanism: at frozen coordinates the Gram's
    ///    motion is the assignment weights' withdrawal of mass from the
    ///    atom's weak direction). Revert every row's coords to the caller's
    ///    pre-warm snapshot and refresh the basis — landing byte-for-byte
    ///    at the pre-warm state, the same revert-and-refresh the zero-seed
    ///    path already performs. The criterion then runs cold; on the
    ///    fixture class that path is measured to stay full-width at the
    ///    envelope value.
    ///
    /// Measured on the rank-deficient interval fixture class, two ladders.
    /// #4620 (eleven arms, the criterion's own walk classes): atom B's
    /// round-1 exit ratio classifies every arm exactly — contract arms exit
    /// at `1.05e-9–2.16e-8`, healthy arms at `2.71e-4–1.44e-3`, 12,500×
    /// apart — and the first-iterate amplification is useless in both
    /// directions (38.9× recovering, 1.10× contracting). The 12-09
    /// guard-aggregate ladder then measured the per-atom handed→exit PAIR
    /// on every arm and FALSIFIED the absolute-band aggregate first tried
    /// (min over atoms of the exit ratio, cutoff 1e-6): atom A's NATURAL
    /// conditioning is 9.80e-7 — the unseeded CONTROL misfires below that
    /// cutoff, and the recovery zone's atom-A exits sit at
    /// `1.08e-6–4.43e-6`, only 1.1–4.4× above it. The withdrawal is the
    /// transferable signal: contract arms crash their atoms `33×–65,000×`
    /// within round 1 (weakest 1.17e4×), healthy arms heal or move mildly
    /// (worst 3.37×, control exactly 1.0×) — ~3,500× separation, zero
    /// misclassifications on all twelve arms (the ladder plus the
    /// production 7/8-row seed). The probe costs one budgeted round (~1/64
    /// of a full walk on the fixture class).
    ///
    /// Guard failure is monotone toward safety: a misfiring rejection costs
    /// one warm start's acceleration (the cold path is the pre-warm-start
    /// production behavior and still fits), never a value; a missed
    /// rejection is exactly today's behavior. The guard never widens a
    /// refusal: it only ever reverts a heuristic seeding, and the probe's
    /// own refusals surface through the criterion's initial fit unchanged.
    pub(crate) fn apply_warm_start_basin_guard(
        &mut self,
        target: ArrayView2<'_, f64>,
        rho: &SaeManifoldRho,
        pre_warm_coords: &[Array2<f64>],
        analytic_penalties: Option<&AnalyticPenaltyRegistry>,
        inner_max_iter: usize,
        learning_rate: f64,
        ridge_ext_coord: f64,
        ridge_beta: f64,
    ) -> Result<WarmStartSeedVerdict, String> {
        // The guard's receipts are direct-route: the probe is the dense
        // criterion's own initial fit, and the dense route is the lane whose
        // 64-call walk the instruments measured. On the streaming /
        // matrix-free lane the walk is chunked and the probe would be an
        // approximation, and a full-batch clone is the storage the streaming
        // route exists to avoid — so gate on the SAME admission the
        // criterion's value dispatch uses (construction_quasi_laplace.rs)
        // and leave streaming-route warm starts with today's semantics.
        let admission = self.streaming_plan()?.admitted_or_error(
            self.n_obs(),
            self.output_dim(),
            self.k_atoms(),
        )?;
        if !admission.direct_logdet_admitted() {
            log::debug!(
                "#4611 warm-start basin guard: streaming-route evaluation, seed stands \
                 unguarded (direct-route receipts only)"
            );
            return Ok(WarmStartSeedVerdict::Unguarded);
        }
        // The probe: one budgeted round on a clone, pre-state matched to the
        // criterion's own initial fit (same call, same params, same seeded
        // state, collapse_events cleared as the criterion clears them).
        let pre_probe_sizes: Vec<usize> = self.atoms.iter().map(|a| a.basis_size()).collect();
        let mut probe_term = self.clone();
        probe_term.collapse_events.clear();
        // The per-atom conditioning read: the screen's own operand, over the
        // screen's own action class. Used twice — HANDED (pre-round) and
        // EXIT (post-round) — so the decision scalar is the round's DROP,
        // not a fixture-relative absolute band.
        let read_ratios = |term: &SaeManifoldTerm| -> Result<Vec<Option<f64>>, String> {
            let mut grams = term.empty_decoder_gram_accumulator();
            term.accumulate_decoder_gram(&mut grams)?;
            let ratios = grams
                .iter()
                .enumerate()
                .map(|(atom_idx, gram)| {
                    let m = term.atoms[atom_idx].basis_size();
                    if m == 0 || gram.dim() != (m, m) {
                        return None;
                    }
                    // The screen never reduces an atom without an analytic
                    // second jet to compose the reduced jets from; those
                    // atoms keep the projector-free full-`B` path and are
                    // not this hazard class.
                    if term.atoms[atom_idx].basis_second_jet.is_none() {
                        return None;
                    }
                    let mut data_gram = gram.clone();
                    for i in 0..m {
                        for j in 0..i {
                            let sym = 0.5 * (data_gram[[i, j]] + data_gram[[j, i]]);
                            data_gram[[i, j]] = sym;
                            data_gram[[j, i]] = sym;
                        }
                    }
                    let Ok((evals, _evecs)) = data_gram.eigh(Side::Lower) else {
                        return None;
                    };
                    let mut sorted = evals.to_vec();
                    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    let lambda_max = sorted.last().copied().unwrap_or(f64::NAN);
                    let lambda_min = sorted.first().copied().unwrap_or(f64::NAN);
                    if !(lambda_max > 0.0) || !lambda_min.is_finite() {
                        // An all-zero data Gram (no assignment mass) is the
                        // fatal pre-fit audit's business, not a basis
                        // reduction's — and not this guard's. Skip it
                        // exactly as the screen's plan does.
                        return None;
                    }
                    Some(lambda_min / lambda_max)
                })
                .collect();
            Ok(ratios)
        };
        // The HANDED read: the state the criterion's initial fit is handed.
        let handed_ratios = read_ratios(&probe_term)?;
        let mut rho_probe = rho.clone();
        let probed = probe_term.run_joint_fit_arrow_schur_for_quasi_laplace(
            target,
            &mut rho_probe,
            analytic_penalties,
            inner_max_iter,
            learning_rate,
            ridge_ext_coord,
            ridge_beta,
        );
        if probed.is_err() {
            // The criterion's own initial fit is this same call on the same
            // pre-state: its refusal reaches the caller through the criterion
            // unchanged, and is never silent. The guard must not launder it.
            log::debug!(
                "#4611 warm-start basin guard: the probe round refused, seed stands \
                 unguarded ({:?})",
                probed.err()
            );
            return Ok(WarmStartSeedVerdict::Unguarded);
        }
        let post_probe_sizes: Vec<usize> =
            probe_term.atoms.iter().map(|a| a.basis_size()).collect();
        if post_probe_sizes != pre_probe_sizes {
            // The probe's own screen fired within round 1 — the handed state
            // was already rank-deficient before any walk dynamics, a hazard
            // class the round-1 withdrawal was not calibrated on (on the
            // fixture class the handed state is always above the cutoff).
            // Do not decide on an unmeasured class.
            log::debug!(
                "#4611 warm-start basin guard: the probe round reduced an atom \
                 (sizes {:?} -> {:?}), the handed state is already rank-deficient; \
                 seed stands unguarded",
                pre_probe_sizes,
                post_probe_sizes
            );
            return Ok(WarmStartSeedVerdict::Unguarded);
        }
        // The EXIT read: the state the round landed on.
        let exit_ratios = read_ratios(&probe_term)?;
        // The WITHDRAWAL: the worst per-atom handed→exit drop over the
        // screen-actionable atoms, plus the min exit ratio for telemetry.
        let mut worst_drop: Option<f64> = None;
        let mut min_exit_ratio: Option<f64> = None;
        for (handed, exit) in handed_ratios.iter().zip(exit_ratios.iter()) {
            let (Some(handed), Some(exit)) = (handed, exit) else {
                continue;
            };
            if !(*handed > 0.0) {
                // A non-positive handed conditioning is a pre-crashed state
                // — the seed's state landed at or past definiteness already,
                // which the probe's screen (and the width arm above) owns.
                continue;
            }
            // A non-positive exit against a positive handed read is a
            // collapse past definiteness — the strongest withdrawal there
            // is.
            let drop = if *exit > 0.0 {
                handed / exit
            } else {
                f64::INFINITY
            };
            worst_drop = Some(worst_drop.map_or(drop, |current| current.max(drop)));
            min_exit_ratio = Some(min_exit_ratio.map_or(*exit, |current| current.min(*exit)));
        }
        let Some(worst_drop) = worst_drop else {
            log::debug!(
                "#4611 warm-start basin guard: no atoms in the screen's action class, \
                 seed stands unguarded"
            );
            return Ok(WarmStartSeedVerdict::Unguarded);
        };
        let min_exit_ratio = min_exit_ratio.unwrap_or(f64::NAN);
        if worst_drop > SAE_MANIFOLD_WARM_START_BASIN_GUARD_DROP_FACTOR {
            // Reject the seed: revert EVERY row's coords to the pre-warm
            // snapshot (the walk-level analogue of the per-row revert above)
            // and refresh the basis caches, landing byte-for-byte at the
            // pre-warm state — the same revert-and-refresh shape the
            // zero-accepted-rows path performs.
            for atom_idx in 0..self.k_atoms() {
                let d = self.atoms[atom_idx].latent_dim();
                if d == 0 {
                    continue;
                }
                let mut coords = self.assignment.coords[atom_idx].as_matrix();
                for row in 0..coords.nrows() {
                    for axis in 0..d {
                        coords[[row, axis]] = pre_warm_coords[atom_idx][[row, axis]];
                    }
                }
                let flat = Array1::from_iter(coords.iter().copied());
                self.assignment.coords[atom_idx].set_flat(flat.view());
            }
            self.refresh_basis_from_current_coords()?;
            return Ok(WarmStartSeedVerdict::Rejected {
                worst_drop,
                min_exit_ratio,
            });
        }
        Ok(WarmStartSeedVerdict::Accepted {
            worst_drop,
            min_exit_ratio,
        })
    }

    /// [`Self::warm_start_latents_from_amortized_encoder`] with the #4611
    /// walk-level basin guard applied: snapshot the pre-warm coords, warm
    /// start, and — when at least one row was seeded — price the basin the
    /// seed would enter with one budgeted probe round
    /// ([`Self::apply_warm_start_basin_guard`]), reverting the whole seed on
    /// a contraction-committed trajectory. Production drives call this
    /// instead of the bare warm start; the bare entry stays available for
    /// the mechanism receipts that must show the un-guarded contraction.
    pub(crate) fn warm_start_latents_from_amortized_encoder_guarded(
        &mut self,
        target: ArrayView2<'_, f64>,
        rho: &SaeManifoldRho,
        analytic_penalties: Option<&AnalyticPenaltyRegistry>,
        inner_max_iter: usize,
        learning_rate: f64,
        ridge_ext_coord: f64,
        ridge_beta: f64,
    ) -> Result<(usize, WarmStartSeedVerdict), String> {
        let pre_warm_coords: Vec<Array2<f64>> = self
            .assignment
            .coords
            .iter()
            .map(|coords| coords.as_matrix())
            .collect();
        let seeded = self.warm_start_latents_from_amortized_encoder(target, rho)?;
        if seeded == 0 {
            return Ok((0, WarmStartSeedVerdict::Unguarded));
        }
        let verdict = self.apply_warm_start_basin_guard(
            target,
            rho,
            &pre_warm_coords,
            analytic_penalties,
            inner_max_iter,
            learning_rate,
            ridge_ext_coord,
            ridge_beta,
        )?;
        Ok((seeded, verdict))
    }

    pub fn loss(
        &self,
        target: ArrayView2<'_, f64>,
        rho: &SaeManifoldRho,
    ) -> Result<SaeManifoldLoss, String> {
        self.loss_scaled(target, rho, 1.0)
    }

    /// Penalized objective with a `penalty_scale` applied to the β-tier
    /// (decoder smoothness) penalty, mirroring
    /// [`Self::assemble_arrow_schur_scaled`]. The streaming line search sums
    /// per-chunk `loss_scaled(..., n_chunk / N)` so that the global smoothness
    /// penalty is counted exactly once across a pass while the per-row data,
    /// assignment-prior, and ARD terms sum naturally. `penalty_scale == 1.0`
    /// recovers the full-batch objective.
    pub fn loss_scaled(
        &self,
        target: ArrayView2<'_, f64>,
        rho: &SaeManifoldRho,
        penalty_scale: f64,
    ) -> Result<SaeManifoldLoss, String> {
        self.assignment.validate_rho_domain(rho)?;
        if !(penalty_scale.is_finite() && penalty_scale > 0.0) {
            return Err(format!(
                "SaeManifoldTerm::loss_scaled: penalty_scale must be finite and positive; got {penalty_scale}"
            ));
        }
        if target.dim() != (self.n_obs(), self.output_dim()) {
            return Err(format!(
                "SaeManifoldTerm::loss: Z must be ({}, {}); got {:?}",
                self.n_obs(),
                self.output_dim(),
                target.dim()
            ));
        }
        // The likelihood whitens through the RowMetric **only** when the metric
        // is a genuinely estimated noise model (`metric.whitens_likelihood()`,
        // i.e. `WhitenedStructured` — the #974 residual-covariance seam). For
        // Euclidean (default `None`) and for the OutputFisher *gauge* metric the
        // reconstruction data-fit stays the isotropic `0.5 * Σ r²`: a gauge /
        // output-Fisher inner product must NOT silently replace the
        // reconstruction loss with a Fisher pullback (#980). It only drives the
        // gauge (see `analytic_penalties::corrected_isometry_penalty`). The
        // producer of `WhitenedStructured` is
        // `inference::residual_factor::StructuredResidualModel::row_metric`; the
        // SAME metric whitens the assembled gradient/Hessian in
        // `assemble_arrow_schur` (the single #974 seam), so this value and that
        // gradient cannot desync. Without a whitening metric this path is
        // bit-for-bit the historical isotropic data-fit.
        let whitens = self
            .row_metric
            .as_ref()
            .is_some_and(|metric| metric.whitens_likelihood());
        // #991 design honesty weights: the reconstruction channel of row `i`
        // is weighted by `w_i` (mean-1 HT inclusion correction). The assembly
        // applies the same `w_i` via a `√w_i` scaling of the row residual /
        // Jacobian / β load at its single seam, so this value and that
        // gradient/Hessian carry the identical per-row factor. `None` ⇒ the
        // historical unweighted sum, bit-for-bit.
        let row_loss_w = self.row_loss_weights.as_deref();
        let n = self.n_obs();
        let p = self.output_dim();
        let k_atoms = self.k_atoms();
        // #Bug2: reconstruct over the SAME per-row active support the compact
        // Arrow-Schur assembly used, so this scalar objective value and the
        // assembled Newton gradient/Hessian are derivatives of ONE truncated
        // reconstruction. When a compact layout is engaged (softmax top-k /
        // large-K ordered Beta--Bernoulli), the assembly forms `fitted` from the row's active atoms
        // only; summing all K here would make `loss_scaled` a DIFFERENT objective
        // than the Newton step descends whenever dropped atoms carry mass. `None`
        // (dense layout) ⇒ the historical full-K sum, bit-for-bit. Guarded on the
        // row count so a stale/foreign layout is never mis-indexed.
        let recon_layout = self
            .last_row_layout
            .as_ref()
            .filter(|l| l.active_atoms.len() == n);
        // #1017: the data-fit is the dominant per-line-search-trial cost (it
        // re-runs every Armijo halving × every inner Newton iteration × every
        // outer ρ evaluation). The old path materialised the whole `n × p`
        // fitted matrix (`try_fitted_for_rho`) and then walked it AGAIN to form
        // the residual sum — two sequential `n·p` passes plus an `n·p`
        // allocation per trial. Fuse the reconstruction and the residual reduce
        // into ONE row-parallel pass that never materialises the fitted matrix:
        // each row decodes its atoms into per-worker scratch, differences
        // against the target, and contributes its scalar `0.5·w·‖r‖²` to a
        // deterministic length-only pairwise tree (bit-identical across thread
        // count AND nesting — see the fold below). Per-block scratch keeps the
        // only allocations one `g_buf`/`fitted_row`/`assign_buf` triple per base
        // block rather than per row, and each base block pins its faer GEMMs to
        // `Par::Seq` (the topology race owns the outer pool) to avoid nested
        // oversubscription.
        let parallel = n >= SAE_LOSS_PARALLEL_ROW_MIN && gam_runtime::parallel::at_top_level();
        let row_data_fit = |row: usize,
                            g_buf: &mut [f64],
                            fitted_row: &mut [f64],
                            assign_buf: &mut [f64]|
         -> Result<f64, String> {
            // #1557 — fill the per-atom assignment row into reused per-worker
            // scratch via the `_into` twin instead of heap-allocating a fresh
            // `Array1` per row per loss eval. Bit-identical to the allocating
            // `try_assignments_row` (same arithmetic, same order); this
            // loss reruns every Armijo halving × inner Newton iter × outer ρ
            // eval, so the per-row K-sized allocation was a hot-path churn.
            self.assignment.try_assignments_row_into(row, assign_buf)?;
            let a = &*assign_buf;
            for slot in fitted_row.iter_mut() {
                *slot = 0.0;
            }
            match recon_layout {
                // Compact active support: reconstruct only the row's active atoms,
                // exactly as the compact assembly forms `fitted`.
                Some(layout) => {
                    for &atom_idx in &layout.active_atoms[row] {
                        self.atoms[atom_idx].fill_decoded_row(row, g_buf);
                        let a_k = a[atom_idx];
                        for out_col in 0..p {
                            fitted_row[out_col] += a_k * g_buf[out_col];
                        }
                    }
                }
                None => {
                    for atom_idx in 0..k_atoms {
                        self.atoms[atom_idx].fill_decoded_row(row, g_buf);
                        let a_k = a[atom_idx];
                        for out_col in 0..p {
                            fitted_row[out_col] += a_k * g_buf[out_col];
                        }
                    }
                }
            }
            for out_col in 0..p {
                fitted_row[out_col] = target[[row, out_col]] - fitted_row[out_col];
            }
            let w_row = row_loss_w.map_or(1.0, |w| w[row]);
            let mut acc = 0.0_f64;
            match self.row_metric.as_ref() {
                Some(metric) if whitens => {
                    let resid = ArrayView1::from(&fitted_row[..p]);
                    for w in metric.whiten_residual_row(row, resid) {
                        acc += 0.5 * w_row * w * w;
                    }
                }
                _ => {
                    for &r in fitted_row[..p].iter() {
                        acc += 0.5 * w_row * r * r;
                    }
                }
            }
            Ok(acc)
        };
        // #2228 reduction doctrine: the parallel and sequential branches MUST be
        // bit-identical, so both reduce the per-row scalars through the SAME
        // length-only pairwise tree (`pairwise_sum` over base blocks of
        // `BASE_CHUNK`, combined by `left_split`). The parallel branch drives
        // that tree with `par_deterministic_try_block_fold` (each base block owns
        // its own scratch and folds its rows through `pairwise_sum`); the
        // sequential branch materialises the same per-row scalars and calls
        // `pairwise_sum` directly. Both are pure functions of the ordered row
        // values, so a nested K=1 fit (where `at_top_level()` holds and the
        // parallel branch is taken) matches the top-level serial sweep to
        // the last bit. A per-chunk running sum would associate differently from
        // the whole-slice fold and silently perturb the objective (#2228).
        let data_fit = if parallel {
            use gam_linalg::pairwise_reduce::{pairwise_sum, par_deterministic_try_block_fold};
            gam_runtime::parallel::fan_out(|| {
                par_deterministic_try_block_fold(
                    n,
                    |range: core::ops::Range<usize>| -> Result<f64, String> {
                        // #1557 — pin any faer GEMM reached from this base block to
                        // `Par::Seq` (no nested Rayon re-fan); the per-row reductions
                        // are tiny, so the result is bit-identical.
                        with_nested_parallel(|| {
                            let mut g_buf = vec![0.0_f64; p];
                            let mut fitted_row = vec![0.0_f64; p];
                            let mut assign_buf = vec![0.0_f64; k_atoms];
                            let mut block = Vec::with_capacity(range.len());
                            for row in range {
                                block.push(row_data_fit(
                                    row,
                                    &mut g_buf,
                                    &mut fitted_row,
                                    &mut assign_buf,
                                )?);
                            }
                            Ok(pairwise_sum(&block))
                        })
                    },
                    |a, b| Ok(a + b),
                )
            })?
            .unwrap_or(0.0)
        } else {
            use gam_linalg::pairwise_reduce::pairwise_sum;
            let mut g_buf = vec![0.0_f64; p];
            let mut fitted_row = vec![0.0_f64; p];
            let mut assign_buf = vec![0.0_f64; k_atoms];
            let mut vals = Vec::with_capacity(n);
            for row in 0..n {
                vals.push(row_data_fit(
                    row,
                    &mut g_buf,
                    &mut fitted_row,
                    &mut assign_buf,
                )?);
            }
            pairwise_sum(&vals)
        };
        // #2080 — the gate prior is an energy on `z`, and this objective is integrated over
        // the logit, so the prior carries its change-of-variables term. Only the ThresholdGate
        // and learnable-concentration ordered Beta--Bernoulli energies carry their partition
        // functions; softmax entropy and fixed-concentration ordered Beta--Bernoulli stay
        // unnormalized energies (#2933 F45).
        let assignment_sparsity = crate::assignment::assignment_prior_value_weighted(
            &self.assignment,
            rho,
            self.row_loss_weights.as_deref(),
        )? + crate::assignment::gate_logit_jacobian_value_weighted(
            &self.assignment,
            self.row_loss_weights.as_deref(),
        );
        let smoothness =
            penalty_scale * self.decoder_smoothness_value(&rho.lambda_smooth_vec()?)?;
        let ard = self.ard_value(rho)?;
        Ok(SaeManifoldLoss {
            data_fit,
            assignment_sparsity,
            smoothness,
            ard,
            criterion_gauge_deflated_directions: 0,
        })
    }

    /// #2231 — the derivative of [`Self::loss_scaled`]'s data fit along a target
    /// direction `D` at this fixed state: `Σ_i w_i·⟨U_iᵀ(t_i − f_i), U_iᵀ d_i⟩`, the
    /// reconstruction `f_i` read on the same active support and with the same row
    /// weights and whitening that price the value. A crosscoder block weight
    /// `log λ_ℓ` moves the scaled target along `D = ½·Z̃_ℓ` on the block's columns.
    pub(crate) fn data_fit_target_derivative(
        &self,
        target: ArrayView2<'_, f64>,
        direction: ArrayView2<'_, f64>,
    ) -> Result<f64, String> {
        let (n, p, k_atoms) = (self.n_obs(), self.output_dim(), self.k_atoms());
        if target.dim() != (n, p) || direction.dim() != (n, p) {
            return Err(format!(
                "SaeManifoldTerm::data_fit_target_derivative: target {:?} and direction {:?} \
                 must both be ({n}, {p})",
                target.dim(),
                direction.dim()
            ));
        }
        let whitens = self
            .row_metric
            .as_ref()
            .is_some_and(|metric| metric.whitens_likelihood());
        let row_loss_w = self.row_loss_weights.as_deref();
        let recon_layout = self
            .last_row_layout
            .as_ref()
            .filter(|l| l.active_atoms.len() == n);
        let mut g_buf = vec![0.0_f64; p];
        let mut residual = Array1::<f64>::zeros(p);
        let mut assign_buf = vec![0.0_f64; k_atoms];
        let mut vals = Vec::with_capacity(n);
        for row in 0..n {
            self.assignment
                .try_assignments_row_into(row, &mut assign_buf)?;
            residual.fill(0.0);
            let mut add_atom = |atom_idx: usize, residual: &mut Array1<f64>| {
                self.atoms[atom_idx].fill_decoded_row(row, &mut g_buf);
                let a_k = assign_buf[atom_idx];
                for out_col in 0..p {
                    residual[out_col] += a_k * g_buf[out_col];
                }
            };
            match recon_layout {
                Some(layout) => {
                    for &atom_idx in &layout.active_atoms[row] {
                        add_atom(atom_idx, &mut residual);
                    }
                }
                None => {
                    for atom_idx in 0..k_atoms {
                        add_atom(atom_idx, &mut residual);
                    }
                }
            }
            for out_col in 0..p {
                residual[out_col] = target[[row, out_col]] - residual[out_col];
            }
            let w_row = row_loss_w.map_or(1.0, |w| w[row]);
            let contraction = match self.row_metric.as_ref() {
                Some(metric) if whitens => metric
                    .whiten_residual_row(row, residual.view())
                    .iter()
                    .zip(metric.whiten_residual_row(row, direction.row(row)).iter())
                    .map(|(r, d)| r * d)
                    .sum::<f64>(),
                _ => residual.dot(&direction.row(row)),
            };
            vals.push(w_row * contraction);
        }
        Ok(gam_linalg::pairwise_reduce::pairwise_sum(&vals))
    }

    pub fn analytic_penalty_value_total(
        &self,
        registry: &AnalyticPenaltyRegistry,
        penalty_scale: f64,
    ) -> Result<f64, ArrowSchurError> {
        if !(penalty_scale.is_finite() && penalty_scale > 0.0) {
            return Err(ArrowSchurError::SchurFactorFailed {
                reason: format!(
                    "SaeManifoldTerm::analytic_penalty_value_total: penalty_scale must be finite \
                     and positive; got {penalty_scale}"
                ),
            });
        }
        let rho_global = Array1::<f64>::zeros(registry.total_rho_count());
        registry
            .validate_rho(rho_global.view())
            .map_err(|reason| ArrowSchurError::SchurFactorFailed { reason })?;
        let layout = registry.rho_layout();
        let beta = self.flatten_beta();
        let mut value = 0.0_f64;
        for (penalty, (rho_slice, tier, name)) in registry.penalties.iter().zip(layout.iter()) {
            let rho_local = rho_global.slice(s![rho_slice.clone()]);
            // Skip the registry `ARDPenalty` here for the same reason it is
            // skipped in `add_sae_analytic_penalty_contributions`: the coordinate
            // ARD energy is already counted by `loss.ard` (the von-Mises
            // `ard_value`), and the registry penalty's legacy Gaussian `½λt²` is
            // period-discontinuous. Including it would double-count the energy and
            // make this line-search objective jump across the branch cut while the
            // assembled gradient (von-Mises only, after the assembly fix) stays
            // continuous — i.e. a near-zero step would change the objective by a
            // finite amount and Armijo would wrongly reject it.
            if matches!(penalty, AnalyticPenaltyKind::Ard(_)) {
                continue;
            }
            match tier {
                PenaltyTier::Psi => {
                    if let AnalyticPenaltyKind::NuclearNorm(base) = penalty {
                        for (per_atom, start, end) in self.live_nuclear_norm_penalties(base) {
                            value += penalty_scale
                                * per_atom.value(beta.slice(s![start..end]), rho_local);
                        }
                    } else {
                        if !sae_penalty_is_row_block_supported(penalty) {
                            return Err(ArrowSchurError::SchurFactorFailed {
                                reason: format!(
                                    "validate_analytic_penalty_registry should have refused \
                                     non-row-block Psi-tier penalty {:?} (registry layout name \
                                     {name:?})",
                                    penalty.name()
                                ),
                            });
                        }
                        for atom_idx in 0..self.k_atoms() {
                            let coord = &self.assignment.coords[atom_idx];
                            if let AnalyticPenaltyKind::Isometry(iso) = penalty {
                                let corrected_kind =
                                    self.corrected_isometry_penalty(iso, atom_idx, coord)?;
                                value += corrected_kind.value(coord.as_flat().view(), rho_local);
                            } else if sae_coord_penalty_is_origin_anchored_magnitude(penalty) {
                                // Origin-anchored magnitude shrinkage (SCAD/MCP) is
                                // restricted to the Euclidean axes; periodic axes have
                                // no chart origin and would make this energy
                                // period-discontinuous (issue #795). This must mirror
                                // the gradient/curvature assembly in
                                // `add_sae_coord_penalty` exactly.
                                match sae_coord_penalty_euclidean_restriction(coord) {
                                    Some((_axes, compacted)) => {
                                        value += penalty.value(compacted.view(), rho_local);
                                    }
                                    None => {
                                        value += penalty.value(coord.as_flat().view(), rho_local);
                                    }
                                }
                            } else {
                                value += penalty.value(coord.as_flat().view(), rho_local);
                            }
                        }
                    }
                }
                PenaltyTier::Beta => {
                    if let AnalyticPenaltyKind::DecoderIncoherence(base) = penalty {
                        if let Some(per_fit) = self
                            .decoder_incoherence_penalty(base)
                            .map_err(|reason| ArrowSchurError::SchurFactorFailed { reason })?
                        {
                            value += penalty_scale * per_fit.value(beta.view(), rho_local);
                        }
                    } else if let AnalyticPenaltyKind::MechanismSparsity(base) = penalty {
                        for (per_atom, start, end) in self.live_mechanism_sparsity_penalties(base) {
                            if start < end {
                                value += penalty_scale * per_atom.value(beta.view(), rho_local);
                            }
                        }
                    } else {
                        value += penalty_scale * penalty.value(beta.view(), rho_local);
                    }
                }
                PenaltyTier::Rho => {}
            }
        }
        Ok(value)
    }

    /// Whether assembling `registry` will scatter an isometry Gauss-Newton
    /// cross-block (`H_tβ`) into the per-row dense `htbeta` slabs.
    ///
    /// `add_sae_isometry_metric_gn_blocks` writes the coupled cross-block (and
    /// flips on `activate_dense_htbeta_supplement`) only when (a) the registry
    /// carries an `Isometry` penalty and (b) the atom's chart
    /// `preserves_isometry_cross_block_coherence` (flat charts — `Euclidean`,
    /// `Circle`, and flat products — keep the full `μ AᵀA` coupling; curved /
    /// boundary charts drop it to stay PSD). On the non-frames matrix-free path
    /// the data-fit cross-block is carried by the Kronecker row operator and the
    /// per-row `htbeta` slab is allocated at zero width (#1406/#1407 anti-leak),
    /// so this dense isometry supplement has nowhere to land unless the slab is
    /// widened to the full `beta_dim`. This predicate decides exactly that. The
    /// effective isometry weight `μ` is NOT consulted here: a near-zero `μ`
    /// short-circuits the per-row write, but the slab must still exist so the
    /// solver's `htbeta_dense_supplement` read is well-shaped.
    pub(crate) fn registry_writes_dense_isometry_cross_block(
        &self,
        registry: &AnalyticPenaltyRegistry,
    ) -> bool {
        registry
            .penalties
            .iter()
            .any(|p| matches!(p, AnalyticPenaltyKind::Isometry(_)))
            && self
                .assignment
                .coords
                .iter()
                .any(|coord| coord.manifold().preserves_isometry_cross_block_coherence())
    }

    /// Extra penalized-objective energy that has no native `SaeManifoldLoss`
    /// component but is part of the objective the inner Newton solve descends,
    /// and therefore of the penalized deviance the SAE penalized quasi-Laplace criterion
    /// must rank.
    ///
    /// ENVELOPE CONTRACT: the criterion value `v = loss.total() + extra +
    /// ½log|H| … − occam` is differentiated at the inner KKT root by the
    /// envelope theorem, which cancels the fitted-state response ONLY when the
    /// value's data+prior base is the SAME function whose gradient the KKT gate
    /// certified. That gradient (assembled in `assemble_arrow_schur`) carries
    /// every registry analytic penalty (Isometry, SCAD/MCP, BlockOrthogonality,
    /// DecoderIncoherence, MechanismSparsity, NuclearNorm), the decoder
    /// repulsion conditioner, and the Jeffreys separation barrier. The former
    /// composition here (decoder-block + isometry only) omitted ScadMcp,
    /// BlockOrthogonality, repulsion, and the barrier — a documented "residual
    /// inconsistency" that is inert at K=1 but a live envelope violation
    /// exactly in the K≥2 near-collinear / co-collapse regime where those
    /// terms carry energy. The base is now exactly
    /// `penalized_objective_total − loss.total()`: the full registry value
    /// (ARD skipped inside, `loss.ard` already carries it) plus repulsion plus
    /// the amplitude barrier (#2343) plus the separation barrier. All of these have
    /// zero DIRECT ρ-derivative
    /// (their weights are not ρ coordinates), so the analytic outer-gradient
    /// channels are unchanged — this only restores value/gradient consistency.
    pub fn reml_extra_penalty_value_total(
        &self,
        registry: Option<&AnalyticPenaltyRegistry>,
    ) -> Result<f64, ArrowSchurError> {
        let registry_energy = match registry {
            Some(reg) => self.analytic_penalty_value_total(reg, 1.0)?,
            None => 0.0,
        };
        Ok(registry_energy
            + self.decoder_repulsion_value(1.0)
            + self.amplitude_barrier_value(1.0)
            + self.separation_barrier_value(1.0))
    }

    pub fn penalized_objective_total(
        &self,
        target: ArrayView2<'_, f64>,
        rho: &SaeManifoldRho,
        registry: Option<&AnalyticPenaltyRegistry>,
        penalty_scale: f64,
    ) -> Result<f64, String> {
        Ok(self
            .penalized_objective_banded(target, rho, registry, penalty_scale)?
            .value)
    }

    /// [`Self::penalized_objective_total`], bit for bit, with the first-order
    /// rounding band of its evaluation (#3243, [`BandedPenalizedObjective`]).
    ///
    /// The value is accumulated as before: the four loss components, then the
    /// registry, repulsion, amplitude-barrier and separation-barrier energies in
    /// turn. Its longest accumulation is the data fit over the `target.len()`
    /// residual cells, and the eight summands are added after it, so the band is
    /// `γ_(target.len()+7)·Σ|summandᵢ|`.
    pub(crate) fn penalized_objective_banded(
        &self,
        target: ArrayView2<'_, f64>,
        rho: &SaeManifoldRho,
        registry: Option<&AnalyticPenaltyRegistry>,
        penalty_scale: f64,
    ) -> Result<BandedPenalizedObjective, String> {
        let loss = self.loss_scaled(target, rho, penalty_scale)?;
        let mut total = loss.total();
        let mut summand_scale = loss.data_fit.abs()
            + loss.assignment_sparsity.abs()
            + loss.smoothness.abs()
            + loss.ard.abs();
        let mut add = |energy: f64| {
            total += energy;
            summand_scale += energy.abs();
        };
        if let Some(analytic_registry) = registry {
            add(self
                .analytic_penalty_value_total(analytic_registry, penalty_scale)
                .map_err(|err| format!("SaeManifoldTerm::penalized_objective_total: {err}"))?);
        }
        // #1026 — decoder-repulsion value, on the SAME frozen gate the assembly
        // used, so the line search sees the term the Newton step optimizes. 0
        // unless two atoms are near-collinear (the no-op case).
        add(self.decoder_repulsion_value(penalty_scale));
        // #1026/#1522/#2343 — interior-point collapse-prevention barriers, on the
        // SAME decoders (and SAME frozen gates) the assembly's gradient/curvature
        // used, so the line search sees exactly the term the inner Newton step
        // optimises (no value/grad desync).
        add(self.amplitude_barrier_value(penalty_scale));
        add(self.separation_barrier_value(penalty_scale));
        Ok(BandedPenalizedObjective {
            value: total,
            band: gam_linalg::roundoff::accumulation_band(target.len() + 7, summand_scale),
        })
    }

    pub(crate) fn decoder_smoothness_value(&self, lambda_smooth: &[f64]) -> Result<f64, String> {
        // Smoothness penalty value is `0.5·λ·Σ_oc B[:,oc]ᵀ S B[:,oc]`. Form the
        // `S·B` matrix product once per atom (O(M²·p)) and reduce against `B`
        // with a single O(M·p) Hadamard sum, instead of the previous
        // four-factor multiply-accumulate inside an `O(M²·p)` triple loop.
        // The quadratic form only sees the symmetric part of `S`, so reusing
        // the raw (un-symmetrised) `smooth_penalty` here is numerically
        // identical to the symmetrised assembly form.
        // Per-atom `S_k · B_k` products are independent across atoms, so they ride
        // the multi-GPU batched smoothness GEMM (uniform-shape groups tiled across
        // every device); `symmetrize = false` because the quadratic form only sees
        // the symmetric part of `S` regardless. Device-free and sub-threshold
        // groups use the exact CPU products; admitted device failures propagate.
        let sb_inputs: Vec<(ArrayView2<'_, f64>, ArrayView2<'_, f64>)> = self
            .atoms
            .iter()
            .map(|atom| {
                (
                    atom.smooth_penalty().view(),
                    atom.decoder_coefficients().view(),
                )
            })
            .collect();
        let sb_all = batched_smooth_sb(&sb_inputs, false, self.gpu_policy)?;
        let mut acc = 0.0;
        for (atom_idx, (atom, sb)) in self.atoms.iter().zip(sb_all.iter()).enumerate() {
            acc += 0.5 * lambda_smooth[atom_idx] * (atom.decoder_coefficients() * sb).sum();
        }
        Ok(acc)
    }

    /// Per-atom decoder-smoothness values (#1556): entry `k` is
    /// `0.5·λ_smooth[k]·<B_k, S_k B_k>` (sum = [`Self::decoder_smoothness_value`]).
    /// This is the explicit `∂loss.smoothness/∂log λ_smooth[k]` gradient entry.
    pub(crate) fn decoder_smoothness_value_per_atom(
        &self,
        lambda_smooth: &[f64],
    ) -> Result<Vec<f64>, String> {
        let sb_inputs: Vec<(ArrayView2<'_, f64>, ArrayView2<'_, f64>)> = self
            .atoms
            .iter()
            .map(|atom| {
                (
                    atom.smooth_penalty().view(),
                    atom.decoder_coefficients().view(),
                )
            })
            .collect();
        let sb_all = batched_smooth_sb(&sb_inputs, false, self.gpu_policy)?;
        let mut per_atom = vec![0.0_f64; self.atoms.len()];
        for (atom_idx, (atom, sb)) in self.atoms.iter().zip(sb_all.iter()).enumerate() {
            per_atom[atom_idx] =
                0.5 * lambda_smooth[atom_idx] * (atom.decoder_coefficients() * sb).sum();
        }
        Ok(per_atom)
    }

    pub(crate) fn ard_value(&self, rho: &SaeManifoldRho) -> Result<f64, String> {
        self.assignment.validate_rho_domain(rho)?;
        let ard_precisions = self.validated_ard_precisions(rho)?;
        let n = self.n_obs();
        // Design-honesty weights change the relative contribution of rows while
        // preserving the live sample mass: `set_row_loss_weights` normalizes them
        // to mean one over the positive-weight rows. The ARD energy therefore
        // uses the per-row weights, while its log-partition normalizer counts
        // the priced coordinate slots exactly.
        let row_w = self.row_loss_weights.as_deref();
        // A hard-TopK coordinate exists only on the rows that select its atom, where
        // `½·log|A|` integrates it (#2933 F27, see `Self::coordinate_prior_rows`).
        let prior_rows = self.coordinate_prior_rows()?;
        let mut acc = 0.0;
        for (atom_idx, coord) in self.assignment.coords.iter().enumerate() {
            if rho.log_ard[atom_idx].is_empty() {
                continue;
            }
            let atom_rows = prior_rows.as_ref().map(|rows| rows[atom_idx].as_slice());
            let slots = atom_rows.map_or(n, <[usize]>::len);
            let slot_count = slots as f64;
            // A reflection-only deck group leaves the prior family and partition
            // unchanged, so the quotient normalizer divides out its sheet count per
            // slot (#2933 F25; see `SaeAtomBasisKind::ard_quotient_log_sheets`).
            acc -= slot_count
                * self.atoms[atom_idx]
                    .basis_kind()
                    .ard_quotient_log_sheets(coord.latent_dim());
            // Per-axis prior period selects the smooth von-Mises energy on
            // wrapped (Circle) axes and the quadratic energy on every other axis.
            // A quotient atom's half-turned axis carries its deck-invariant half
            // period, so this normalizer is over the quotient (#2933 F25).
            let periods = self.ard_axis_periods(atom_idx);
            // Negative-log prior for precision alpha: the data-dependent energy plus
            // the per-row log partition of that energy over the coordinate's actual
            // support (line, circle, interval or embedded sphere), paired with the
            // Laplace constant `−½·log 2π` per integrated dimension that `½·log|A|`
            // leaves out (#2933 F24, F26). See `Self::ard_log_partition`.
            let supports = coord.effective_prior_supports();
            let partition = Self::ard_log_partition(
                &supports,
                &periods,
                rho.log_ard[atom_idx].view(),
                ard_precisions[atom_idx].view(),
            )?;
            let mut axis = 0;
            for (support, &log_partition) in supports.iter().zip(partition.per_factor.iter()) {
                let mut energy = 0.0;
                for factor_axis in axis..axis + support.ambient_axes() {
                    let alpha = ard_precisions[atom_idx][factor_axis];
                    let period = periods[factor_axis];
                    for slot in 0..slots {
                        let row = atom_rows.map_or(slot, |rows| rows[slot]);
                        let w_row = row_w.map_or(1.0, |w| w[row]);
                        let v = coord.row(row)[factor_axis];
                        energy += w_row * ArdAxisPrior::eval(alpha, v, period).value;
                    }
                }
                acc += energy + slot_count * log_partition;
                axis += support.ambient_axes();
            }
        }
        Ok(acc)
    }

    pub(crate) fn ext_coord_matrix(&self) -> Array2<f64> {
        let n = self.n_obs();
        let q = self.assignment.row_block_dim();
        let flat = self.assignment.flatten_ext_coords();
        let mut out = Array2::<f64>::zeros((n, q));
        for row in 0..n {
            for col in 0..q {
                out[[row, col]] = flat[row * q + col];
            }
        }
        out
    }

    /// Append one coordinate block in the scalar-factor representation required
    /// by [`LatentManifold::Product`]. A top-level `Euclidean` means `R^d`, but
    /// the same variant inside a product means one scalar axis, so an `R^d`
    /// coordinate must be expanded to `d` Euclidean children. Constrained
    /// manifolds already encode their ambient width and remain one child.
    fn append_coordinate_manifold_parts(
        parts: &mut Vec<LatentManifold>,
        manifold: &LatentManifold,
        latent_dim: usize,
    ) -> bool {
        assert_eq!(
            manifold.ambient_dim(latent_dim),
            latent_dim,
            "coordinate manifold ambient width must equal its latent dimension"
        );
        if manifold.is_euclidean() {
            for _ in 0..latent_dim {
                parts.push(LatentManifold::Euclidean);
            }
            false
        } else {
            parts.push(manifold.clone());
            true
        }
    }

    pub(crate) fn ext_coord_manifold(&self) -> LatentManifold {
        let mut parts = Vec::with_capacity(self.assignment.row_block_dim());
        for _ in 0..self.assignment.assignment_coord_dim() {
            parts.push(LatentManifold::Euclidean);
        }
        let mut any_constrained = false;
        for coord in &self.assignment.coords {
            any_constrained |= Self::append_coordinate_manifold_parts(
                &mut parts,
                coord.manifold(),
                coord.latent_dim(),
            );
        }
        if any_constrained {
            LatentManifold::Product(parts)
        } else {
            LatentManifold::Euclidean
        }
    }

    pub(crate) fn apply_sae_riemannian_geometry(&self, sys: &mut ArrowSchurSystem) {
        let manifold = self.ext_coord_manifold();
        if manifold.is_euclidean() {
            return;
        }
        let ext = self.ext_coord_matrix();
        let latent =
            LatentCoordValues::from_matrix_with_manifold(ext.view(), LatentIdMode::None, manifold);
        sys.apply_riemannian_latent_geometry(&latent);
    }

    /// Build the compact-layout ext-coord product manifold and point for one row.
    ///
    /// TopK has no free gate coordinates, so a compact row is exactly the
    /// product of its selected atoms' coordinate manifolds in support order.
    /// On that support this is identical to slicing the full product manifold.
    pub(crate) fn compact_row_ext_manifold_and_point(
        &self,
        row: usize,
        layout: &SaeRowLayout,
    ) -> (LatentManifold, Array1<f64>) {
        let active = &layout.active_atoms[row];
        let q_active = layout.row_q_active(row);
        let mut parts: Vec<LatentManifold> = Vec::with_capacity(q_active);
        let mut point = Array1::<f64>::zeros(q_active);
        // Coordinate blocks: each active atom's coordinate manifold + point, at
        // the compact coord start the layout assigned it.
        for (j, &k) in active.iter().enumerate() {
            let coord = &self.assignment.coords[k];
            let d = coord.latent_dim();
            let coord_start = layout.coord_starts[row][j];
            let manifold_k = coord.manifold();
            Self::append_coordinate_manifold_parts(&mut parts, manifold_k, d);
            let coord_point = coord.row(row);
            for axis in 0..d {
                point[coord_start + axis] = coord_point[axis];
            }
        }
        (LatentManifold::Product(parts), point)
    }

    /// Positive eigenspace of a symmetric penalty matrix: the eigenpairs above the
    /// REML positive-eigenspace threshold
    /// (`gam_solve::estimate::reml::reml_outer_engine::positive_eigenvalue_threshold`),
    /// the workspace's one rule for what a positive penalty mode is. Returns the
    /// retained eigenvalues and their eigenvectors as columns.
    fn symmetric_positive_eigenspace(
        s: &Array2<f64>,
        context: &str,
    ) -> Result<(Vec<f64>, Array2<f64>), String> {
        if s.nrows() != s.ncols() {
            return Err(format!(
                "SaeManifoldTerm::{context}: matrix must be square, got {}x{}",
                s.nrows(),
                s.ncols()
            ));
        }
        let m = s.ncols();
        if m == 0 {
            return Ok((Vec::new(), Array2::zeros((0, 0))));
        }
        // Symmetrize defensively through the shared ndarray helper, then count the
        // positive eigenspace with the threshold the REML pseudo-logdet reads for a
        // penalty, rather than a cutoff local to the SAE evidence.
        let mut sym = s.clone();
        gam_linalg::matrix::symmetrize_in_place(&mut sym);
        let (evals, evecs) = sym
            .eigh(Side::Lower)
            .map_err(|e| format!("SaeManifoldTerm::{context}: eigh failed: {e}"))?;
        let max_eig = evals.iter().fold(0.0_f64, |acc, &v| acc.max(v));
        if !(max_eig > 0.0) {
            return Ok((Vec::new(), Array2::zeros((m, 0))));
        }
        let threshold = gam_solve::estimate::reml::reml_outer_engine::positive_eigenvalue_threshold(
            &evals.to_vec(),
        );
        let retained: Vec<usize> = (0..m).filter(|&i| evals[i] > threshold).collect();
        let values = retained.iter().map(|&i| evals[i]).collect();
        let vectors = Array2::from_shape_fn((m, retained.len()), |(row, col)| {
            evecs[[row, retained[col]]]
        });
        Ok((values, vectors))
    }

    /// Numerical rank of a symmetric penalty matrix: the count of eigenvalues
    /// above the REML positive-eigenspace threshold (see
    /// [`Self::symmetric_positive_eigenspace`]).
    ///
    /// Used to count the penalised dimension of each atom's `smooth_penalty`
    /// `S_k` so the penalized quasi-Laplace criterion's `−½·p·rank(S)·log λ_smooth` Occam term
    /// uses the *effective* penalty rank rather than the ambient basis size
    /// (a thin-plate / B-spline penalty has a non-trivial null space).
    pub(crate) fn symmetric_rank(s: &Array2<f64>) -> Result<usize, String> {
        Ok(Self::symmetric_positive_eigenspace(s, "symmetric_rank")?
            .0
            .len())
    }

    /// Rank and log pseudo-determinant `log|S|_+ = Σ_{σ_i > threshold} ln σ_i` of a
    /// symmetric penalty, on the positive eigenspace [`Self::symmetric_rank`] counts.
    pub(crate) fn symmetric_rank_and_log_pseudodeterminant(
        s: &Array2<f64>,
    ) -> Result<(usize, f64), String> {
        let (values, _) =
            Self::symmetric_positive_eigenspace(s, "symmetric_rank_and_log_pseudodeterminant")?;
        Ok((values.len(), values.iter().map(|value| value.ln()).sum()))
    }

    /// `tr(S⁺ dS) = Σ_i u_iᵀ dS u_i / σ_i` over the positive eigenspace of `S`: the
    /// differential of `log|S|_+` along `dS` on a stratum where the rank is constant.
    pub(crate) fn symmetric_log_pseudodeterminant_differential(
        s: &Array2<f64>,
        ds: &Array2<f64>,
    ) -> Result<f64, String> {
        if ds.dim() != s.dim() {
            return Err(format!(
                "SaeManifoldTerm::symmetric_log_pseudodeterminant_differential: dS {:?} does not match S {:?}",
                ds.dim(),
                s.dim()
            ));
        }
        let (values, vectors) =
            Self::symmetric_positive_eigenspace(s, "symmetric_log_pseudodeterminant_differential")?;
        let mut acc = 0.0_f64;
        for (col, &value) in values.iter().enumerate() {
            let u = vectors.column(col);
            acc += u.dot(&ds.dot(&u)) / value;
        }
        Ok(acc)
    }
}

// [#780 line-count gate] The quasi-Laplace criterion (`penalized_quasi_laplace_criterion*`)
// and the evidence-pricing machinery around it live in the sibling
// `construction_quasi_laplace.rs` as a second `impl SaeManifoldTerm` block,
// inlined here so it keeps the SAME module scope and private-field access.
include!("construction_quasi_laplace.rs");

// [#780 line-count gate] Per-row jet / reconstruction-channel assembly for the
// streaming-exact arrow log-det lives in a sibling file as a second
// `impl SaeManifoldTerm` block, inlined here so it keeps the SAME module scope
// and private-field access. Keeps this tracked file under the 10k limit.
include!("construction_row_jet_logdet_channels.rs");

// [#780 line-count gate] The decoder-smoothness effective dof and κ-penalty traces
// taken off a reduced-Schur probe bundle live in a sibling file as another
// `impl SaeManifoldTerm` block, inlined here so it keeps the SAME module scope and
// private-field access.
include!("construction_smoothness_dof.rs");

// [#780 line-count gate] `term_from_geometry_plans_with_mode` (the geometry-plan
// term builder) was split into the sibling `construction_padded_blocks.rs`
// module (declared and re-exported from `mod.rs`), keeping this tracked file
// under the 10k limit. Callers still reach it bare through `use super::*`.

// [#780 line-count gate] `refresh_isometry_caches_from_atom` was split into the
// sibling `construction_cache_refresh.rs` module (declared and re-exported from
// `mod.rs`), keeping this tracked file under the 10k limit. Callers still reach
// it bare through `use super::*`.

// [#780 line-count gate] The `#[cfg(test)]` modules below the production code
// are mechanically split into a sibling `*_tests` file and inlined via
// `include!` inside a private test-only module (the sanctioned cohesive-module
// decomposition — see build.rs file_stem_is_exempt_test_module). Keeps this
// tracked file under the 10k limit without putting test imports/items in the
// production module namespace.
#[cfg(test)]
mod construction_tests {
    use super::*;

    include!("construction_tests.rs");
}
