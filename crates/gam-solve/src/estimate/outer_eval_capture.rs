//! Structured capture of outer-objective evidence for integration tests.
//!
//! Two channels serve tests that grade the outer criterion's derivatives. Both
//! are disabled by default and thread-local, so a parallel integration test can
//! neither consume nor overwrite another test's evidence, and an ordinary fit
//! pays one thread-local read per publication site.
//!
//! - The outer-seed probe (#2460, #2765). A test registers an observer with
//!   [`observe_next_outer_seed`]. At the first seed with enough ψ axes the
//!   generic outer runner lends it an [`OuterSeedProbe`], which evaluates the
//!   real objective at any θ from that seed's own inner start. Every evaluation
//!   returns analytic evidence only: the criterion value, its analytic gradient
//!   and Hessian, the scalar criterion components, and the selected coefficient mode with its
//!   analytic mode response. A test that compares that evidence with a finite
//!   difference forms the difference itself, so the production tree differences
//!   nothing (SPEC rule 2, #2901).
//! - The ρ-block audit (#2454), below.
//!
//! Tests consume typed arrays rather than scraping formatted production logs.

use crate::estimate::EstimationError;
use crate::model_types::ProjectedKktResidual;
use ndarray::{Array1, Array2};
use std::cell::RefCell;
use std::sync::{Arc, OnceLock};

/// Which derivative order one probe evaluation returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OuterSeedOrder {
    /// The criterion value alone.
    Value,
    /// The criterion value and its analytic θ-gradient.
    ValueAndGradient,
    /// The criterion value, its analytic θ-gradient and its analytic θ-Hessian.
    ValueGradientHessian,
}

/// The seed a probe is lent at, and the box every evaluation it makes has to
/// stay inside.
///
/// `seed` is the complete outer coordinate `θ = (ρ ‖ ψ)`, and `rho_dim` locates
/// the ψ block inside it.
///
/// The layout is published from inside the runner's search frame, so on a route
/// whose structural keys permute ρ (#1538/#1539) `seed`, `lower`, `upper` and the
/// θ a probe evaluates are in canonical order, not the caller's. That is inert
/// today: keys come only from standard REML (estimate/optimizer.rs:1349) and
/// exact block Gaussian REML (gaussian_reml.rs:778), and no observer is installed
/// on either. The first keyed consumer maps the layout through the same
/// permutation that `outer_result_to_native` uses (#2902).
#[derive(Clone, Debug)]
pub struct OuterSeedLayout {
    pub seed: Array1<f64>,
    pub lower: Array1<f64>,
    pub upper: Array1<f64>,
    pub rho_dim: usize,
    pub psi_dim: usize,
}

/// Analytic evidence from one probe evaluation at one θ.
#[derive(Clone, Debug)]
pub struct OuterSeedEvaluation {
    /// The criterion value.
    pub cost: f64,
    /// The analytic θ-gradient, present exactly when the evaluation asked for
    /// [`OuterSeedOrder::ValueAndGradient`] or
    /// [`OuterSeedOrder::ValueGradientHessian`].
    pub gradient: Option<Array1<f64>>,
    /// The analytic θ-Hessian, materialized dense, on a
    /// [`OuterSeedOrder::ValueGradientHessian`] evaluation. `None` otherwise, and
    /// where the objective declares no analytic Hessian.
    pub hessian: Option<Array2<f64>>,
    /// `(cost, [fixed_beta, logdet_h, logdet_s, kkt])` as the evaluator
    /// published them.
    ///
    /// `None` where the criterion is not assembled from REML atoms. The
    /// constant-curvature fair profile computes its value and derivative in
    /// closed form and publishes neither this nor a selected mode.
    pub criterion_components: Option<(f64, [f64; 4])>,
    /// The selected coefficient mode `β̂` and, on gradient evaluations, the
    /// analytic extended-coordinate response columns `v_i`, with
    /// `dβ̂/dψ_i = −v_i`.
    pub selected_mode: Option<(Array1<f64>, Option<Array2<f64>>)>,
}

/// Evaluation access to the real outer objective at one runner seed.
pub trait OuterSeedProbe {
    /// The seed this probe was lent at, and its box.
    fn layout(&self) -> &OuterSeedLayout;

    /// Evaluate the criterion at `theta` from the seed's own inner start.
    ///
    /// Every call resets the objective first, so two calls at one θ are the
    /// same evaluation, and a displaced θ is solved from the starting point the
    /// seed itself is solved from.
    fn evaluate(
        &mut self,
        theta: &Array1<f64>,
        order: OuterSeedOrder,
    ) -> Result<OuterSeedEvaluation, EstimationError>;
}

/// A test's inspection of the outer objective at one seed.
///
/// The runner logs an error it returns and proceeds with the seed cascade
/// unchanged: an observer must not decide the fit it observes.
///
/// `Send` because the fit it observes runs on a pool worker, not on the thread
/// that registered it (gam#4566): the fit entry points run through
/// `gam_runtime::parallel::install`, and the observer travels with the
/// computation ([`observe_next_outer_seed`]).
pub type OuterSeedObserver =
    Box<dyn FnOnce(&mut dyn OuterSeedProbe) -> Result<(), EstimationError> + Send>;

/// What the evaluator published during one probe evaluation.
#[derive(Default)]
pub(crate) struct OuterSeedCapture {
    criterion_components: Option<(f64, [f64; 4])>,
    selected_mode: Option<(Array1<f64>, Option<Array2<f64>>)>,
}

impl OuterSeedCapture {
    pub(crate) fn into_evaluation(
        self,
        cost: f64,
        gradient: Option<Array1<f64>>,
        hessian: Option<Array2<f64>>,
    ) -> OuterSeedEvaluation {
        OuterSeedEvaluation {
            cost,
            gradient,
            hessian,
            criterion_components: self.criterion_components,
            selected_mode: self.selected_mode,
        }
    }
}

thread_local! {
    static SEED_OBSERVER: RefCell<Option<(usize, OuterSeedObserver)>> = const { RefCell::new(None) };
    static SEED_CAPTURE: RefCell<Option<OuterSeedCapture>> = const { RefCell::new(None) };
}

/// Lend `observer` a probe at the next outer seed on this thread that has at
/// least `min_psi_dim` ψ axes. Replaces an observer that has not run yet.
///
/// "This thread" includes the pool worker a fit entry point hands the fit to:
/// the slot is carried across `gam_runtime::parallel::install` both ways, so an
/// observer the fit did not consume is still registered when the entry point
/// returns (gam#4566).
pub fn observe_next_outer_seed(min_psi_dim: usize, observer: OuterSeedObserver) {
    carry_capture_channels_across_install();
    SEED_OBSERVER.with(|slot| *slot.borrow_mut() = Some((min_psi_dim, observer)));
}

/// Whether this process has registered the test-armed capture channels with
/// `gam_runtime::parallel::carry_across_install`. A plain flag rather than a
/// `Once`, for the pool module's reason: a `Once` caught mid-call by a
/// `fork()` blocks the child forever.
static CAPTURE_CHANNELS_CARRIED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Register the channels a test arms on its own thread and reads after the fit
/// returns: the seed observer and the ρ-block audit.
///
/// The fit entry points run the fit on a pool worker
/// (`gam_runtime::parallel::install`, `244cc54227`), where a thread-local the
/// caller set is empty. Before this was registered, an armed observer was never
/// lent and an armed audit was never written, and the only symptom was a test
/// reading "the outer runner lent no seed probe" after a fit that had
/// certified (gam#4566). The per-evaluation captures (seed-probe capture,
/// certificate evidence) are opened and read inside one evaluation on one
/// thread, so they are not carried.
fn carry_capture_channels_across_install() {
    if CAPTURE_CHANNELS_CARRIED.swap(true, std::sync::atomic::Ordering::AcqRel) {
        return;
    }
    gam_runtime::parallel::carry_across_install(swap_seed_observer);
    gam_runtime::parallel::carry_across_install(swap_rho_outer_audit);
}

fn swap_seed_observer(
    value: Option<Box<dyn std::any::Any + Send>>,
) -> Option<Box<dyn std::any::Any + Send>> {
    let incoming = value.map(|value| {
        *value
            .downcast::<(usize, OuterSeedObserver)>()
            .expect("the seed-observer carrier only ever carries its own slot")
    });
    SEED_OBSERVER
        .with(|slot| slot.replace(incoming))
        .map(|held| Box::new(held) as Box<dyn std::any::Any + Send>)
}

/// Take this thread's observer when a seed with `psi_dim` ψ axes satisfies it.
pub(crate) fn take_outer_seed_observer(psi_dim: usize) -> Option<OuterSeedObserver> {
    SEED_OBSERVER.with(|slot| {
        let mut slot = slot.borrow_mut();
        if slot
            .as_ref()
            .is_some_and(|(min_psi_dim, _)| psi_dim >= *min_psi_dim)
        {
            slot.take().map(|(_, observer)| observer)
        } else {
            None
        }
    })
}

/// Open the publication window for one probe evaluation.
pub(crate) fn begin_outer_seed_capture() {
    SEED_CAPTURE.with(|capture| *capture.borrow_mut() = Some(OuterSeedCapture::default()));
}

/// Close the publication window and take what the evaluation published.
pub(crate) fn end_outer_seed_capture() -> OuterSeedCapture {
    SEED_CAPTURE.with(|capture| capture.borrow_mut().take().unwrap_or_default())
}

/// Whether a probe evaluation is in flight on this thread.
///
/// Emitters consult this before building the evidence they would hand to
/// [`record_outer_selected_mode`], so an ordinary fit pays a thread-local read
/// rather than a coefficient-vector clone on every outer evaluation.
pub fn outer_seed_capture_armed() -> bool {
    SEED_CAPTURE.with(|capture| capture.borrow().is_some())
}

/// Publish the selected scalar-criterion decomposition to an in-flight probe
/// evaluation.
///
/// Public so sibling workspace evaluators can report through the same typed
/// sink after their own nonconvex mode selection. No-op outside a probe
/// evaluation.
pub fn record_outer_criterion_components(cost: f64, components: [f64; 4]) {
    SEED_CAPTURE.with(|capture| {
        if let Some(state) = capture.borrow_mut().as_mut() {
            state.criterion_components = Some((cost, components));
        }
    });
}

/// Publish the selected coefficient mode and its analytic extended-coordinate
/// response columns to an in-flight probe evaluation.
///
/// Sibling workspace evaluators call this only after nonconvex candidate
/// selection, beside [`record_outer_criterion_components`]. Value-only
/// evaluations pass no response columns but still publish their selected
/// coefficients. No-op outside a probe evaluation.
pub fn record_outer_selected_mode(
    beta: Array1<f64>,
    ext_mode_response_cols: Option<Array2<f64>>,
) {
    SEED_CAPTURE.with(|capture| {
        if let Some(state) = capture.borrow_mut().as_mut() {
            state.selected_mode = Some((beta, ext_mode_response_cols));
        }
    });
}

// ═══════════════════════════════════════════════════════════════════════════
//  ρ-block outer audit (#2454)
// ═══════════════════════════════════════════════════════════════════════════
//
// The seed probe has carried typed analytic ψ evidence since #2460; the ρ
// block had none, so every large-λ smoothing-gradient investigation had to
// scrape `log::trace!` lines or bolt an environment-gated instrument onto the
// evaluator. This channel closes that asymmetry: it emits, per outer
// evaluation, the SAME four-way additive decomposition the criterion VALUE
// carries (`RemlCriterionComponents`) but for each ρ coordinate's analytic
// gradient — so a caller can finite-difference each criterion component and
// grade the gradient part that owns it, instead of grading only their sum.
//
// Thread-local and disabled by default, matching the seed probe: a parallel
// integration test can neither consume nor overwrite another test's audit.

/// One ρ coordinate's analytic gradient, split into the additive parts that
/// match the criterion-value components of `RemlCriterionComponents`.
///
/// `fixed_beta + logdet_h + logdet_s` is the envelope gradient entry as
/// assembled; `total` additionally carries any IFT/KKT correction folded in
/// afterwards, so `total − (fixed_beta + logdet_h + logdet_s)` is the `kkt`
/// part. `lambda` and `block_quadratic` are the two raw inputs the
/// `fixed_beta` part is built from (`½·λ_k·q_k`, scaled by the dispersion
/// channel), retained because a defect that is proportional to `λ_k` is only
/// diagnosable against the `λ_k` it was multiplied by.
#[derive(Clone, Copy, Debug)]
pub struct RhoGradientParts {
    pub index: usize,
    pub lambda: f64,
    pub block_quadratic: f64,
    /// `rank(S_k)` as the outer penalty coordinate represents it (rows of its
    /// root), and the ambient dimension it acts on.
    pub rank: usize,
    pub dim: usize,
    pub fixed_beta: f64,
    pub logdet_h: f64,
    /// `logdet_h` split at the drift: `½ tr(K · λ_k S_k)`, the half that does
    /// not read the coefficient mode response. Both `K` and `S_k` are PSD, so a
    /// NEGATIVE value here is a defect with no oracle required.
    pub frozen_logdet_h: f64,
    /// The other half, `½ tr(K · D_β H[v_k])`.
    pub mode_response_logdet_h: f64,
    pub logdet_s: f64,
    pub total: f64,
}

/// The two floating-point spellings of the penalty energy `β̂ᵀS(λ)β̂` that the
/// criterion and its ρ-gradient respectively read, plus the profiled-Gaussian
/// scalars that connect them to `fixed_beta`.
///
/// `stable` is the inner solve's stable-basis emission (what the criterion
/// VALUE uses); `block_sum` is `Σ_k λ_k q_k` rebuilt from the outer penalty
/// coordinates (what `½λ_k q_k` — the gradient's `fixed_beta` channel — is a
/// per-block projection of). They are the same mathematical quantity, so any
/// disagreement is a floating-point one; the ρ-derivative multiplies it by
/// `λ_k`, which is why it must be measured rather than assumed small.
///
/// Recorded on BOTH dispersion arms (#2644). The channel reconstruction
/// `dp_cgrad · (½λ_k q_k) / phi` is what the three scalars are for, and it is
/// kept true on both: the profiled-Gaussian arm supplies the smooth
/// deviance-floor chain factor and the profiled scale, while fixed dispersion
/// — where the channel is bare `½λ_k q_k` — supplies `dp_cgrad = phi = 1.0`.
/// `dp_raw`/`dp_floored` are the penalized deviance; on the fixed arm no
/// criterion term reads them and they are equal.
#[derive(Clone, Copy, Debug)]
pub struct PenaltyEnergyAudit {
    pub stable: f64,
    pub block_sum: f64,
    pub dp_raw: f64,
    pub dp_floored: f64,
    pub dp_cgrad: f64,
    pub phi: f64,
}

/// The same penalty energy spelled from the ORIGINAL-frame canonical penalty
/// roots and from the TRANSFORMED-frame (post-`Qs`) ones, both evaluated at the
/// coefficient vector the outer evaluator will actually use.
///
/// Recorded at the assembly site, where both root sets and the inner solve's
/// own `stable_penalty_term` are simultaneously in scope.
#[derive(Clone, Debug)]
pub struct PenaltyFrameAudit {
    pub stable_penalty_term: f64,
    pub original_frame_blocks: Vec<f64>,
    pub transformed_frame_blocks: Vec<f64>,
    /// `‖Qs − I‖_max`; zero exactly when the reparameterization is the identity.
    pub qs_deviation_from_identity: f64,
    /// Which coefficient frame the inner solve reports `beta` in.
    pub coordinate_frame: &'static str,
    /// `βᵀ S_transformed β` from the reparameterization's rebuilt (rank-truncated)
    /// penalty, at `β` as handed to the outer evaluator and at `Qsᵀβ`.
    pub s_transformed_quadratic: f64,
    pub s_transformed_quadratic_rotated: f64,
    /// `‖E_transformed β‖²` and `‖E_transformed Qsᵀβ‖²`.
    pub e_transformed_quadratic: f64,
    pub e_transformed_quadratic_rotated: f64,
    /// `p`, the reconstruction's row count (`structural_rank`), and the
    /// dimension of the λ-invariant DECLARED-NULL subspace the split excludes.
    pub p: usize,
    pub e_rows: usize,
    pub null_dim: usize,
    /// `‖U_⊥ᵀ β_t‖²` — how much of β̂ lives in the declared-null subspace.
    pub beta_null_energy: f64,
    /// Per-block `(Πβ_t)ᵀ S_k^t (Πβ_t)` with `Π = I − U_⊥U_⊥ᵀ`: the block
    /// quadratic restricted to the subspace the criterion actually penalizes.
    pub projected_frame_blocks: Vec<f64>,
    /// The rank the criterion's own `−½ log|S(λ)|₊` term ranges over, and its
    /// value. This is the OTHER half of the same-penalty question (#2454): the
    /// `fixed_beta` channel and `H` both carry the split-projected `S̃`, whose
    /// rank is `e_rows`, while `log|S|₊` is taken on `Σ_k λ_k S_k` and can
    /// therefore charge MORE directions than `½log|H|` will ever inflate. The
    /// asymptotic slope of the criterion in ρ is `½(rank(S̃) − penalty_rank)`,
    /// so any gap between these two integers is a linear-in-ρ ramp with no
    /// interior optimum.
    pub penalty_logdet_rank: usize,
    pub penalty_logdet_value: f64,
}

/// One outer evaluation's #784 block-local quadrature record: the
/// spliced value `Δ_b`, the block the splice selected, and the four gradient
/// channels PER ρ COORDINATE exactly as the assembly formed them (#2623).
///
/// Every field is in the corrector's own `Δ_b`-side convention, i.e. the sign the
/// producer emits, NOT the cost-side sign. `delta_b` is `+Δ_b` (the criterion
/// carries `−Δ_b`) and `explicit_a` is the raw quadrature gradient. Recording
/// the raw values is the whole point: the sign question this decides is which
/// side of `d(cost)/dρ = −d(Δ_b)/dρ` each channel already lives on, and a record
/// that pre-applied a sign would assume the answer.
///
/// `spliced` is the entry the assembly actually adds to the cost gradient, so
/// `spliced` vs `−(explicit_a + trace_bc + mode_d)` is the disagreement itself,
/// readable without re-deriving it.
#[derive(Clone, Debug)]
pub struct QuadratureMarginalAudit {
    /// `Δ_b` as the corrector reports it: added to the block marginal
    /// log-likelihood, SUBTRACTED from the criterion.
    pub delta_b: f64,
    /// The paired-rule error on `delta_b`: summed over the separately
    /// integrated pieces (one per axis when the block is split axis by axis,
    /// the whole block otherwise), each piece contributing its largest
    /// per-axis paired difference.
    pub quadrature_error: f64,
    /// Nodes evaluated, summed over those pieces.
    pub node_count: usize,
    /// Per-axis node counts of the latched rules: a Gauss–Hermite axis's order, or
    /// a composite Gauss–Kronrod axis's total node count.
    pub axis_orders: Vec<usize>,
    /// Per-axis quadrature errors: a Gauss–Hermite axis's paired difference with
    /// the rule one order lower, or a composite axis's Gauss–Kronrod error.
    pub axis_quadrature_errors: Vec<f64>,
    /// The activation evidence: `max|γ_r|` over curvature directions and the
    /// threshold `τ(n_eff)` it had to exceed.
    pub max_abs_skewness: f64,
    pub skewness_threshold: f64,
    /// Which `H` eigenvector indices form the integrated block, ascending.
    ///
    /// An FD stencil must compare this ACROSS its points. The block is selected
    /// by a threshold on a per-direction diagnostic, so a stencil that changes
    /// block membership is differencing two different functions and its
    /// quotient is not a derivative of either.
    pub block_cols: Vec<usize>,
    /// Per separately integrated piece, whether it was integrated on a feasible
    /// interval with at least one finite end
    /// (`BlockExcessTarget::axis_truncation`), so its ends, transported nodes
    /// and mass `ln Z` move with ρ.
    pub truncated_pieces: Vec<bool>,
    /// Per separately integrated piece, whether its latched rule is the composite
    /// Gauss–Kronrod partition (`LatchedPieceRule::Composite`) rather than a
    /// Gauss–Hermite rule.
    pub composite_pieces: Vec<bool>,
    /// Channel (a), `∂Δ_b/∂ρ_j` — the corrector's explicit penalty-score channel,
    /// raw.
    pub explicit_a: Vec<f64>,
    /// Channels (b)+(c) together, `tr(Ḣ_j · (Q_b + Q_c))`.
    pub trace_bc: Vec<f64>,
    /// Channel (d), `g_dᵀ · dβ̂/dρ_j`.
    pub mode_d: Vec<f64>,
    /// The gradient entry the assembly writes into the cost gradient.
    pub spliced: Vec<f64>,
}

/// One outer evaluation's ρ-block audit: the criterion value decomposition and
/// the per-coordinate analytic gradient decomposition that pairs with it.
#[derive(Clone, Debug, Default)]
pub struct RhoOuterAudit {
    /// `(cost, [fixed_beta, logdet_h, logdet_s, kkt])` for the criterion VALUE.
    pub criterion: Option<(f64, [f64; 4])>,
    /// Per-ρ-coordinate analytic gradient parts, in coordinate order.
    pub parts: Vec<RhoGradientParts>,
    /// The penalty-energy spellings behind the `fixed_beta` channel.
    pub penalty_energy: Option<PenaltyEnergyAudit>,
    /// The original-frame vs transformed-frame penalty roots at the assembly
    /// site.
    pub penalty_frame: Option<PenaltyFrameAudit>,
    /// Whether the #784 block-local quadrature ENGAGED on this
    /// evaluation (#2623).
    ///
    /// False means the splice DECLINED, so gradient channels (b), (c) and (d)
    /// were never formed. A finite-difference comparison of those channels is
    /// then vacuous rather than passing: it is the shape where a guard is
    /// satisfied by an absence. Any FD row that means to exercise them must
    /// ASSERT this true before comparing, or it silently degenerates into the
    /// well-behaved regime where the splice never runs.
    pub quadrature_marginal_engaged: bool,
    /// The engaged splice's value, block and per-coordinate channel split, or
    /// `None` when it declined (#2623).
    ///
    /// Present exactly when `quadrature_marginal_engaged` is true. Kept beside the
    /// flag rather than behind a separate accessor so a reader cannot assert
    /// engagement without having the channels in hand, nor read the channels
    /// without having checked engagement.
    pub quadrature_marginal: Option<QuadratureMarginalAudit>,
}

thread_local! {
    static RHO_AUDIT: RefCell<Option<RhoOuterAudit>> = const { RefCell::new(None) };
}

/// Arm the ρ-block audit on this thread, discarding any previous window.
///
/// Every subsequent outer evaluation on this thread overwrites the window, so
/// the caller reads the audit for the LAST evaluation it triggered — which is
/// the contract a probe wants when it evaluates at one θ at a time.
pub fn enable_rho_outer_audit() {
    carry_capture_channels_across_install();
    RHO_AUDIT.with(|audit| *audit.borrow_mut() = Some(RhoOuterAudit::default()));
}

fn swap_rho_outer_audit(
    value: Option<Box<dyn std::any::Any + Send>>,
) -> Option<Box<dyn std::any::Any + Send>> {
    let incoming = value.map(|value| {
        *value
            .downcast::<RhoOuterAudit>()
            .expect("the rho-audit carrier only ever carries its own window")
    });
    RHO_AUDIT
        .with(|audit| audit.replace(incoming))
        .map(|held| Box::new(held) as Box<dyn std::any::Any + Send>)
}

/// Disarm the ρ-block audit and take the last evaluation's window.
pub fn take_rho_outer_audit() -> Option<RhoOuterAudit> {
    RHO_AUDIT.with(|audit| audit.borrow_mut().take())
}

pub(crate) fn rho_outer_audit_enabled() -> bool {
    RHO_AUDIT.with(|audit| audit.borrow().is_some())
}

/// Start a fresh window for one outer evaluation (no-op when disarmed).
///
/// Clears the criterion and per-coordinate gradient slots, which the evaluator
/// refills on this evaluation. The penalty-frame slot is deliberately NOT
/// cleared: it is written at the assembly site, which runs BEFORE the evaluator
/// for the same evaluation, so clearing it here would discard the record the
/// caller asked for.
pub(crate) fn begin_rho_outer_audit_eval() {
    RHO_AUDIT.with(|audit| {
        if let Some(state) = audit.borrow_mut().as_mut() {
            state.criterion = None;
            state.parts = Vec::new();
            // Engagement is decided INSIDE the evaluation, so it is cleared
            // here and set again if the splice runs. Latching it across
            // evaluations would let one engaged eval vouch for a later
            // declined one (#2623).
            state.quadrature_marginal_engaged = false;
            state.quadrature_marginal = None;
        }
    });
}

/// Record that the #784 quadrature splice engaged on this
/// evaluation, together with the channels it formed (#2623). No-op when the
/// audit is disarmed.
pub(crate) fn record_quadrature_marginal(record: QuadratureMarginalAudit) {
    RHO_AUDIT.with(|audit| {
        if let Some(state) = audit.borrow_mut().as_mut() {
            state.quadrature_marginal_engaged = true;
            state.quadrature_marginal = Some(record);
        }
    });
}

/// The record written by the last engaged splice on this thread, if the audit is
/// armed and one has been written since the window began.
///
/// The correction is computed once per inner solution and cached on the eval
/// bundle, while the audit window is cleared at the START of every assemble call
/// sharing that bundle — and one ρ drives two or three of them (value,
/// value+gradient, value+gradient+Hessian). So the assemble that computes the
/// splice records it and the next one clears the record and then hits the cache,
/// which would report a genuinely engaged evaluation as declined. The cache
/// carries this record forward and re-publishes it, which is what this reader is
/// for (#2623).
pub(crate) fn last_quadrature_marginal_record() -> Option<QuadratureMarginalAudit> {
    RHO_AUDIT.with(|audit| {
        audit
            .borrow()
            .as_ref()
            .and_then(|state| state.quadrature_marginal.clone())
    })
}

pub(crate) fn record_rho_outer_criterion(cost: f64, components: [f64; 4]) {
    RHO_AUDIT.with(|audit| {
        if let Some(state) = audit.borrow_mut().as_mut() {
            state.criterion = Some((cost, components));
        }
    });
}

pub(crate) fn record_rho_penalty_frame(frame: PenaltyFrameAudit) {
    RHO_AUDIT.with(|audit| {
        if let Some(state) = audit.borrow_mut().as_mut() {
            state.penalty_frame = Some(frame);
        }
    });
}

pub(crate) fn record_rho_penalty_energy(energy: PenaltyEnergyAudit) {
    RHO_AUDIT.with(|audit| {
        if let Some(state) = audit.borrow_mut().as_mut() {
            state.penalty_energy = Some(energy);
        }
    });
}

pub(crate) fn record_rho_gradient_parts(parts: Vec<RhoGradientParts>) {
    RHO_AUDIT.with(|audit| {
        if let Some(state) = audit.borrow_mut().as_mut() {
            state.parts = parts;
        }
    });
}

/// The criterion's additive channels at one evaluation, beside its value
/// (#2954): the scalars `RemlCriterionComponents` splits the cost into, and the
/// inner mode's KKT-residual energy when the evaluation formed one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CertificateCriterion {
    pub cost: f64,
    pub fixed_beta: f64,
    pub logdet_h: f64,
    pub logdet_s: f64,
    pub kkt: f64,
    /// `½·rᵀH_β⁻¹r` of the inner mode's KKT residual `r` (with the moving-Hessian
    /// log-det response where the family's Hessian moves with `β`), as the
    /// evaluation formed it. `None` when it formed none.
    pub inner_residual_energy: Option<f64>,
}

/// What one evaluation publishes to an armed certificate capture (#2954).
#[derive(Clone, Debug, Default)]
pub struct CertificateEvidence {
    /// Each ρ coordinate's gradient parts. Empty when the route publishes none.
    pub parts: Vec<RhoGradientParts>,
    /// The criterion's channels. `None` when the route publishes none.
    pub criterion: Option<CertificateCriterion>,
    /// The inner factor `log|H_β|` was read from. `None` when the route publishes
    /// none, or its factorization forms no condition bound.
    pub inner_factor: Option<InnerFactorCondition>,
    /// The error `V` carries because its inner mode stops at a residual rather
    /// than at the exact mode. `None` when the evaluation could form no residual.
    pub inner_residual: Option<InnerResidualCharge>,
    /// The error `V` carries from the #784 block-local Gauss--Hermite
    /// correction spliced into it. `None` when no correction is spliced, which
    /// is an exact zero and not a missing term (#3004).
    pub quadrature: Option<QuadratureCharge>,
    /// The terms the outer Hessian lacks because the model does not publish them. The evaluation's
    /// pair callbacks fill it, on any thread and as late as the Hessian's materialization.
    pub missing_curvature: Arc<OnceLock<&'static str>>,
    /// Another optimum of the coefficients at this point that holds more mass than the priced one.
    pub likelier_optimum: Option<Arc<LikelierOptimum>>,
}

/// One optimum of the coefficients at given smoothing strengths.
#[derive(Clone, Debug, PartialEq)]
pub struct OptimumSummary {
    pub penalized_objective: f64,
    /// Its Laplace value.
    pub criterion: f64,
    /// The smallest and the largest value of each block's predictor.
    pub predictors: Vec<[f64; 2]>,
}

/// Two optima at one point, where the one with the lower penalized objective is priced and the
/// other has the lower Laplace value. A search that came along the likelier one finds every such
/// point worse than where it stands, and ends without a certificate.
#[derive(Clone, Debug, PartialEq)]
pub struct LikelierOptimum {
    pub blocks: Vec<String>,
    pub priced: OptimumSummary,
    pub likelier: OptimumSummary,
}

impl std::fmt::Display for LikelierOptimum {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let place = |optimum: &OptimumSummary| {
            let predictors: Vec<String> = self
                .blocks
                .iter()
                .zip(&optimum.predictors)
                .map(|(block, [low, high])| format!("{block} in [{low:.4}, {high:.4}]"))
                .collect();
            format!(
                "criterion {:.6}, penalized objective {:.6}, predictors {}",
                optimum.criterion,
                optimum.penalized_objective,
                predictors.join(", "),
            )
        };
        write!(
            f,
            "two solutions at the same smoothing strengths: the likelier one is at {}; the one \
             with the lower penalized objective is at {}, and has exp({:.2}) times the mass of the \
             likelier one by the Laplace approximation",
            place(&self.likelier),
            place(&self.priced),
            self.likelier.criterion - self.priced.criterion,
        )
    }
}

/// The #784 block-local quadrature's error in an evaluation's value (#3004).
///
/// `Δ_b` is integrated by a latched Gauss--Hermite rule per axis, and `error`
/// is the bound that rule's own paired difference with the next lower rule
/// certified at admission, summed over the separately integrated pieces because
/// their errors add in `Δ_b`. The criterion carries `−Δ_b`, so this is `V`'s
/// error in `V`'s own units and adds to `band_f` like any other term.
///
/// It is published on EVERY evaluation whose splice engages, not only on audited
/// ones: the certificate's band must exist wherever the correction does. Once
/// the order target is the certificate's own value resolution (#3004 L3), this
/// term is the same size as the rest of `band_f`, and a certificate that ignores
/// an error of its own size is not a certificate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuadratureCharge {
    /// The latched rules' certified paired-rule error on `Δ_b`.
    pub error: f64,
}

/// The inner-mode error an evaluation's value carries (#2954): `E_r = ½·rᵀH_β⁻¹r`
/// in `V`'s own units, for the residual `r` the inner solve stopped at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InnerResidualCharge {
    pub energy: f64,
    pub source: InnerResidualSource,
}

/// Where an evaluation's inner-mode residual came from (#2954).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InnerResidualSource {
    /// The iterative inner Newton's own final penalized gradient `∇_β L_pen(β̂)`.
    InnerGradient,
    /// The normal-equation residual `(XᵀWX + S_λ)β̂ − XᵀWz` at the `β̂` a direct
    /// solve returned.
    NormalEquations,
}

/// The inner Hessian factor behind an evaluation's `log|H_β|` (#2954): the
/// first-order forward error its own backward error carries into `log|H_β|`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InnerFactorCondition {
    pub logdet_forward_error: f64,
}

thread_local! {
    static CERTIFICATE_EVIDENCE: RefCell<Option<CertificateEvidence>> =
        const { RefCell::new(None) };
    static CERTIFICATE_BAND_RESIDUAL: RefCell<Option<(ProjectedKktResidual, InnerResidualSource)>> =
        const { RefCell::new(None) };
}

/// Arm the capture an outer stationarity verdict reads (#2954), discarding any
/// previous window.
///
/// The Newton-decrement verdict charges each gradient component on the
/// magnitudes of the channels it was summed from, and the criterion's own band
/// on the error its value carries, and only the evaluation itself has either.
/// This capture records those and nothing else: none of the ρ-block audit's
/// drift split, penalty frame or penalty energy, so arming it costs the
/// evaluation almost nothing, and a caller's armed audit is never touched.
pub fn begin_certificate_parts_capture() {
    CERTIFICATE_EVIDENCE.with(|slot| *slot.borrow_mut() = Some(CertificateEvidence::default()));
    CERTIFICATE_BAND_RESIDUAL.with(|slot| *slot.borrow_mut() = None);
}

/// Disarm the capture and take what the last evaluation published.
pub fn take_certificate_evidence() -> CertificateEvidence {
    CERTIFICATE_BAND_RESIDUAL.with(|slot| *slot.borrow_mut() = None);
    CERTIFICATE_EVIDENCE.with(|slot| slot.borrow_mut().take().unwrap_or_default())
}

/// What the armed capture holds right now, without disarming it: the evidence
/// the evaluation that just finished published, for a cache that must hand it
/// back when it answers the same evaluation later. `None` when disarmed.
pub fn peek_certificate_evidence() -> Option<CertificateEvidence> {
    CERTIFICATE_EVIDENCE.with(|slot| slot.borrow().clone())
}

/// Publish a stored evaluation's evidence to an armed capture, replacing what
/// the window holds (no-op when disarmed). A cache that answers an evaluation
/// without re-running it calls this, so the certificate reading the answer
/// stands on the evidence that evaluation published and not on an empty window.
pub fn republish_certificate_evidence(evidence: &CertificateEvidence) {
    CERTIFICATE_EVIDENCE.with(|slot| {
        if let Some(state) = slot.borrow_mut().as_mut() {
            *state = evidence.clone();
        }
    });
}

/// The record an evaluation names its outer Hessian's missing terms in: the armed capture's,
/// or one nobody reads.
pub fn missing_curvature_record() -> Arc<OnceLock<&'static str>> {
    CERTIFICATE_EVIDENCE.with(|slot| {
        slot.borrow().as_ref().map_or_else(Arc::default, |state| Arc::clone(&state.missing_curvature))
    })
}

/// Name an optimum that holds more mass than the one the evaluation priced (no-op when disarmed).
pub fn record_likelier_optimum(optimum: LikelierOptimum) {
    CERTIFICATE_EVIDENCE.with(|slot| {
        if let Some(state) = slot.borrow_mut().as_mut() {
            state.likelier_optimum = Some(Arc::new(optimum));
        }
    });
}

/// Whether an outer certificate is listening for the next evaluation's evidence (#2954).
///
/// Public so an outer objective outside this crate that memoizes its evaluations knows when an
/// answer needs its evidence beside it ([`peek_certificate_evidence`],
/// [`republish_certificate_evidence`]): a certificate that reads an empty window derives no
/// standard (gam#3331).
pub fn certificate_parts_capture_enabled() -> bool {
    CERTIFICATE_EVIDENCE.with(|slot| slot.borrow().is_some())
}

/// Publish one evaluation's parts to an armed capture (no-op when disarmed).
/// Public so an outer objective outside this crate publishes the same channels
/// the REML engine does (#2954).
pub fn record_certificate_parts(parts: &[RhoGradientParts]) {
    CERTIFICATE_EVIDENCE.with(|slot| {
        if let Some(state) = slot.borrow_mut().as_mut() {
            state.parts = parts.to_vec();
        }
    });
}

/// Fold the armed capture's per-penalty gradient parts onto the `coordinates`
/// an objective searches, once per evaluation taken in the penalties' own
/// coordinates (no-op when disarmed). `to_outer[i]` is the coordinate penalty
/// `i` is tied to, `None` for a fixed one. Tied parts add, as the gradient does.
pub fn fold_certificate_parts(to_outer: &[Option<usize>], coordinates: usize) {
    CERTIFICATE_EVIDENCE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(state) = slot.as_mut() else { return };
        let mut folded: Vec<RhoGradientParts> = Vec::with_capacity(coordinates);
        for part in &state.parts {
            let Some(index) = to_outer.get(part.index).copied().flatten() else {
                continue;
            };
            let Some(sum) = folded.iter_mut().find(|sum| sum.index == index) else {
                folded.push(RhoGradientParts { index, ..*part });
                continue;
            };
            sum.block_quadratic += part.block_quadratic;
            sum.rank += part.rank;
            sum.dim = sum.dim.max(part.dim);
            sum.fixed_beta += part.fixed_beta;
            sum.logdet_h += part.logdet_h;
            sum.frozen_logdet_h += part.frozen_logdet_h;
            sum.mode_response_logdet_h += part.mode_response_logdet_h;
            sum.logdet_s += part.logdet_s;
            sum.total += part.total;
        }
        state.parts = folded;
    });
}

/// Publish the inner factor an evaluation read `log|H_β|` from to an armed
/// capture (no-op when disarmed).
pub(crate) fn record_certificate_inner_factor(factor: InnerFactorCondition) {
    CERTIFICATE_EVIDENCE.with(|slot| {
        if let Some(state) = slot.borrow_mut().as_mut() {
            state.inner_factor = Some(factor);
        }
    });
}

/// Publish the #784 block-local quadrature's error to an armed capture (no-op
/// when disarmed) (#3004).
///
/// Called from the one seam every spliced evaluation passes through, fresh or
/// cached, so an engaged correction cannot reach the certificate with its error
/// missing. That is a structural guarantee and not a default: a route that
/// splices nothing publishes nothing, and `outer_objective_band` charges zero,
/// which is the exact error of an absent correction.
pub(crate) fn record_certificate_quadrature(charge: QuadratureCharge) {
    CERTIFICATE_EVIDENCE.with(|slot| {
        if let Some(state) = slot.borrow_mut().as_mut() {
            state.quadrature = Some(charge);
        }
    });
}

/// Publish the inner-mode error an evaluation's value carries to an armed
/// capture (no-op when disarmed). Public for the reason
/// [`record_certificate_parts`] is: without it an outer objective outside this
/// crate forms no objective band, and every comparison of its values falls back
/// to the criterion's statistical resolution (#3340).
pub fn record_certificate_inner_residual(charge: InnerResidualCharge) {
    CERTIFICATE_EVIDENCE.with(|slot| {
        if let Some(state) = slot.borrow_mut().as_mut() {
            state.inner_residual = Some(charge);
        }
    });
}

/// Hand the inner residual of an assembly that presents exact KKT to the
/// evaluation that prices it, for the certificate's band alone (#2954): the
/// value never reads it. No-op when disarmed.
pub(crate) fn stash_certificate_band_residual(
    residual: ProjectedKktResidual,
    source: InnerResidualSource,
) {
    if certificate_parts_capture_enabled() {
        CERTIFICATE_BAND_RESIDUAL.with(|slot| *slot.borrow_mut() = Some((residual, source)));
    }
}

/// Take the residual [`stash_certificate_band_residual`] handed over, if any.
pub(crate) fn take_certificate_band_residual() -> Option<(ProjectedKktResidual, InnerResidualSource)>
{
    CERTIFICATE_BAND_RESIDUAL.with(|slot| slot.borrow_mut().take())
}

/// Publish one evaluation's criterion channels to an armed capture (no-op when
/// disarmed).
pub(crate) fn record_certificate_criterion(criterion: CertificateCriterion) {
    CERTIFICATE_EVIDENCE.with(|slot| {
        if let Some(state) = slot.borrow_mut().as_mut() {
            state.criterion = Some(criterion);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Three penalties, the first and last tied to one coordinate and the
    /// second fixed: the search has one coordinate, and its evidence is the sum
    /// of the tied parts, as its gradient is.
    #[test]
    fn tied_penalties_publish_one_coordinates_evidence() {
        let part = |index, rank, fixed_beta| RhoGradientParts {
            index,
            lambda: 2.0,
            block_quadratic: 2.0 * fixed_beta,
            rank,
            dim: 9,
            fixed_beta,
            logdet_h: 0.25,
            frozen_logdet_h: 0.25,
            mode_response_logdet_h: 0.0,
            logdet_s: -0.5 * rank as f64,
            total: fixed_beta + 0.25 - 0.5 * rank as f64,
        };
        begin_certificate_parts_capture();
        record_certificate_parts(&[part(0, 3, 1.0), part(1, 8, 64.0), part(2, 5, 4.0)]);
        fold_certificate_parts(&[Some(0), None, Some(0)], 1);
        let evidence = take_certificate_evidence();
        let [sum] = evidence.parts.as_slice() else {
            panic!("one coordinate, got {:?}", evidence.parts);
        };
        assert_eq!((sum.index, sum.rank, sum.dim), (0, 8, 9));
        assert_eq!((sum.fixed_beta, sum.logdet_h, sum.logdet_s), (5.0, 0.5, -4.0));
        assert_eq!(sum.total, 1.5);
    }
}
