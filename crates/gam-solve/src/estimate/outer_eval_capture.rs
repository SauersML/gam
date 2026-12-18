//! What an outer evaluation records beside its value, for whoever armed a channel on its thread.
//!
//! - The certificate's evidence (#2954): the parts of value and gradient and the errors they carry.
//!   The outer search arms it around each evaluation it judges.
//! - The outer-seed probe (#2460, #2765): a test registers an observer with
//!   [`observe_next_outer_seed`]. At the first seed with enough ψ axes the outer runner lends it an
//!   [`OuterSeedProbe`], which evaluates the real objective at any θ from that seed's own inner
//!   start. It returns analytic evidence only: the test forms the differences itself (#2901).
//! - The ρ-block audit (#2454): the parts of value and gradient, for tests that compare each part
//!   of a gradient with a difference of its own part of the value.
//!
//! Every channel belongs to its thread and is off by default, so tests can't read each other's
//! evidence and an ordinary fit pays one thread-local read where something is published.

use crate::estimate::EstimationError;
use crate::estimate::reml::reml_outer_engine::RemlLamlResult;
use crate::model_types::ProjectedKktResidual;
use gam_problem::OuterEvalOrder;
use ndarray::{Array1, Array2};
use std::any::Any;
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::LocalKey;

type Slot<T> = LocalKey<RefCell<Option<T>>>;

/// Changes what an armed channel holds. `change` does not run where nobody listens.
fn if_armed<T: 'static>(slot: &'static Slot<T>, change: impl FnOnce(&mut T)) {
    slot.with_borrow_mut(|held| {
        if let Some(held) = held {
            change(held);
        }
    });
}

/// The seed a probe is lent at, and the box its evaluations have to stay inside.
///
/// `seed` is the whole outer coordinate `θ = (ρ ‖ ψ)`, and `rho_dim` says where ψ begins. `seed`,
/// `lower`, `upper` and the θ a probe evaluates are in the runner's order, which can permute ρ
/// (#1538, #1539). `native_seed` is the seed in the caller's order (#2902).
#[derive(Clone, Debug)]
pub struct OuterSeedLayout {
    pub seed: Array1<f64>,
    pub native_seed: Array1<f64>,
    pub lower: Array1<f64>,
    pub upper: Array1<f64>,
    pub rho_dim: usize,
    pub psi_dim: usize,
}

/// The analytic evidence of one probe evaluation.
#[derive(Clone, Debug)]
pub struct OuterSeedEvaluation {
    pub cost: f64,
    /// The θ-gradient, where the order asks for it.
    pub gradient: Option<Array1<f64>>,
    /// The dense θ-Hessian, where the order asks for it and the objective has an analytic one.
    pub hessian: Option<Array2<f64>>,
    /// `(cost, [fixed_beta, logdet_h, logdet_s, kkt])` as the evaluator published them. `None`,
    /// like the mode below, for a criterion in closed form such as the constant-curvature profile.
    pub criterion_components: Option<(f64, [f64; 4])>,
    /// The mode `β̂` and, with a gradient, the columns `v_i` with `dβ̂/dψ_i = −v_i`.
    pub selected_mode: Option<(Array1<f64>, Option<Array2<f64>>)>,
}

/// Evaluates the real outer objective at one seed of the runner.
pub trait OuterSeedProbe {
    /// The seed this probe was lent at, and its box.
    fn layout(&self) -> &OuterSeedLayout;

    /// The criterion at `theta` from the seed's own inner start. Every call resets the objective,
    /// so two calls at one θ are the same evaluation.
    fn evaluate(
        &mut self,
        theta: &Array1<f64>,
        order: OuterEvalOrder,
    ) -> Result<OuterSeedEvaluation, EstimationError>;
}

/// A test's look at the outer objective at one seed.
///
/// The runner logs an error it returns and goes on: an observer must not decide the fit it
/// observes. `Send`, because the fit runs on a pool worker and the observer goes with it
/// (gam#4566).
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
    static RHO_AUDIT: RefCell<Option<RhoOuterAudit>> = const { RefCell::new(None) };
    static CERTIFICATE_EVIDENCE: RefCell<Option<CertificateEvidence>> =
        const { RefCell::new(None) };
    /// The inner residual whose energy the evaluation in progress is about to charge.
    static CERTIFICATE_BAND_RESIDUAL: RefCell<Option<(ProjectedKktResidual, InnerResidualSource)>> =
        const { RefCell::new(None) };
}

/// Lend `observer` a probe at the next outer seed with at least `min_psi_dim` ψ axes, on this
/// thread or on the pool worker that a fit entry point hands the fit to. Replaces an observer that
/// has not run yet; one that the fit did not use is still registered afterwards (gam#4566).
pub fn observe_next_outer_seed(min_psi_dim: usize, observer: OuterSeedObserver) {
    carry_capture_channels_across_install();
    SEED_OBSERVER.set(Some((min_psi_dim, observer)));
}

/// The fit entry points run the fit on a pool worker (`gam_runtime::parallel::install`), where a
/// thread-local of the caller is empty. So the two channels that a test arms before a fit and reads
/// after it travel both ways (gam#4566). The others are opened and read within one evaluation.
fn carry_capture_channels_across_install() {
    // A plain flag: a `Once` that a `fork()` catches in its call blocks the child for ever.
    static CARRIED: AtomicBool = AtomicBool::new(false);
    if CARRIED.swap(true, Ordering::AcqRel) {
        return;
    }
    gam_runtime::parallel::carry_across_install(|value| swap(&SEED_OBSERVER, value));
    gam_runtime::parallel::carry_across_install(|value| swap(&RHO_AUDIT, value));
}

fn swap<T: Send + 'static>(
    slot: &'static Slot<T>,
    value: Option<Box<dyn Any + Send>>,
) -> Option<Box<dyn Any + Send>> {
    let incoming = value
        .map(|value| *value.downcast::<T>().expect("a carrier brings what it took from this slot"));
    slot.replace(incoming).map(|held| Box::new(held) as Box<dyn Any + Send>)
}

/// Take the registered observer if this seed has the ψ axes it asked for.
pub(crate) fn take_outer_seed_observer(psi_dim: usize) -> Option<OuterSeedObserver> {
    SEED_OBSERVER.with_borrow_mut(|slot| {
        slot.take_if(|(min_psi_dim, _)| psi_dim >= *min_psi_dim).map(|(_, observer)| observer)
    })
}

pub(crate) fn begin_outer_seed_capture() {
    SEED_CAPTURE.set(Some(OuterSeedCapture::default()));
}

pub(crate) fn end_outer_seed_capture() -> OuterSeedCapture {
    SEED_CAPTURE.take().unwrap_or_default()
}

/// Whether a probe evaluation is in flight on this thread. Ask before building what
/// [`record_outer_selected_mode`] takes: an ordinary fit then copies no coefficients.
pub fn outer_seed_capture_armed() -> bool {
    SEED_CAPTURE.with_borrow(Option::is_some)
}

/// Hand the parts of the criterion to a probe evaluation in flight. Public for the evaluators of
/// other crates, which report after they have chosen their mode.
pub fn record_outer_criterion_components(cost: f64, components: [f64; 4]) {
    if_armed(&SEED_CAPTURE, |capture| capture.criterion_components = Some((cost, components)));
}

/// Hand the selected mode, and with a gradient its response along the extended coordinates, to a
/// probe evaluation in flight.
pub fn record_outer_selected_mode(
    beta: Array1<f64>,
    ext_mode_response_cols: Option<Array2<f64>>,
) {
    if_armed(&SEED_CAPTURE, |capture| {
        capture.selected_mode = Some((beta, ext_mode_response_cols));
    });
}

/// The gradient along one ρ coordinate, in the parts of `RemlCriterionComponents`.
///
/// `fixed_beta + logdet_h + logdet_s` is the entry at the mode, and what `total` has beyond it is
/// the correction for the inner residual, the `kkt` part.
#[derive(Clone, Copy, Debug)]
pub struct RhoGradientParts {
    pub index: usize,
    pub lambda: f64,
    /// `q_k = β̂ᵀS_kβ̂`, of which `fixed_beta` is `½·λ_k·q_k` times the rate of the scale.
    pub block_quadratic: f64,
    /// `rank(S_k)`: the rows of the coordinate's root.
    pub rank: usize,
    /// `λ_k·tr(S_λ⁺S_k)`: how much of its rank this penalty holds against the others on the same
    /// directions, from none where they dominate to `rank` where it does. `None` where the
    /// criterion prices no `log|S_λ|₊`.
    pub penalty_share: Option<f64>,
    /// The dimension `S_k` acts on.
    pub dim: usize,
    pub fixed_beta: f64,
    pub logdet_h: f64,
    /// The share `½ tr(K · λ_k S_k)` of `logdet_h` at a fixed mode. Both factors are positive
    /// semidefinite, so a negative value is a defect. Formed only under the audit.
    pub frozen_logdet_h: f64,
    /// The other share, `½ tr(K · D_β H[v_k])`, of either sign.
    pub mode_response_logdet_h: f64,
    pub logdet_s: f64,
    pub total: f64,
}

/// The two ranks that have to be one (#2454). `log|S|₊` grows by half of its rank per unit of ρ and
/// `log|H|` by at most half of the rank of the penalty in it: a difference is a slope that no λ
/// cancels, and the criterion has no optimum.
#[derive(Clone, Copy, Debug)]
pub struct PenaltyFrameAudit {
    /// Of the penalty that `H` and the inner solve carry.
    pub penalized_rank: usize,
    /// Of `log|S(λ)|₊`.
    pub logdet_rank: usize,
    pub logdet_value: f64,
}

/// The integrals over skewed directions in an evaluation's criterion (#784, #2623).
#[derive(Clone, Debug)]
pub struct SkewnessAudit {
    /// What was added to Laplace's criterion.
    pub value: f64,
    /// The bound of the error of `value`.
    pub error: f64,
    /// How many directions are integrated.
    pub directions: usize,
    /// Positions evaluated over all of them.
    pub positions: usize,
}

/// What the last outer evaluation published to an armed audit.
#[derive(Clone, Debug, Default)]
pub struct RhoOuterAudit {
    /// `(cost, [fixed_beta, logdet_h, logdet_s, kkt])` of the value.
    pub criterion: Option<(f64, [f64; 4])>,
    /// The gradient's parts, one entry per ρ coordinate.
    pub parts: Vec<RhoGradientParts>,
    pub penalty_frame: Option<PenaltyFrameAudit>,
    /// `None` where the criterion has no such correction. A test of the correction's gradient must
    /// ask for it first, or it tests nothing.
    pub skewness: Option<SkewnessAudit>,
}

/// Arm the ρ-block audit on this thread. It holds the last evaluation that follows.
pub fn enable_rho_outer_audit() {
    carry_capture_channels_across_install();
    RHO_AUDIT.set(Some(RhoOuterAudit::default()));
}

/// Disarm the audit and take what it holds.
pub fn take_rho_outer_audit() -> Option<RhoOuterAudit> {
    RHO_AUDIT.take()
}

pub(crate) fn rho_outer_audit_enabled() -> bool {
    RHO_AUDIT.with_borrow(Option::is_some)
}

/// Changes what an armed audit holds. `change` does not run without one.
pub(crate) fn if_audited(change: impl FnOnce(&mut RhoOuterAudit)) {
    if_armed(&RHO_AUDIT, change);
}

/// Forget the evaluation before this one. The penalty frame stays: the assembly has already written
/// that of this evaluation.
pub(crate) fn begin_rho_outer_audit_eval() {
    if_audited(|audit| {
        audit.criterion = None;
        audit.parts = Vec::new();
        audit.skewness = None;
    });
}

/// Hands an evaluation's value and its parts to an armed audit and an armed certificate.
pub(crate) fn record_criterion(result: &RemlLamlResult) {
    let components = result.criterion_components;
    if_audited(|audit| audit.criterion = Some((result.cost, components.parts())));
    record_certificate_criterion(CertificateCriterion {
        cost: result.cost,
        fixed_beta: components.fixed_beta,
        logdet_h: components.logdet_h,
        logdet_s: components.logdet_s,
        kkt: components.kkt,
    });
}

/// An evaluation's value and its parts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CertificateCriterion {
    pub cost: f64,
    pub fixed_beta: f64,
    pub logdet_h: f64,
    pub logdet_s: f64,
    pub kkt: f64,
}

/// What one evaluation publishes to an armed certificate capture (#2954).
#[derive(Clone, Debug, Default)]
pub struct CertificateEvidence {
    /// Each ρ coordinate's gradient parts. Empty when the route publishes none.
    pub parts: Vec<RhoGradientParts>,
    /// `None` when the route publishes none.
    pub criterion: Option<CertificateCriterion>,
    /// `None` when the route publishes none, or its factorization has no error bound.
    pub inner_factor: Option<InnerFactorCondition>,
    /// `None` when the evaluation could form no residual.
    pub inner_residual: Option<InnerResidualCharge>,
    /// `None` without a skewness correction, which is an exact zero (#3004).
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

/// The error that the skewness correction adds to an evaluation's value (#3004): the bound of its
/// one-dimensional rules, summed over the directions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuadratureCharge {
    pub error: f64,
}

/// The error in an evaluation's value because its inner solve stopped at a residual `r` (#2954):
/// `½·rᵀH_β⁻¹r` in the units of `V`. Where the penalized deviance was read off the factorization
/// and not at a mode, its rounding is added.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InnerResidualCharge {
    pub energy: f64,
    pub source: InnerResidualSource,
}

/// Where an evaluation's inner residual came from (#2954).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InnerResidualSource {
    /// The iterative inner Newton's own final penalized gradient `∇_β L_pen(β̂)`.
    InnerGradient,
    /// The normal-equation residual `(XᵀWX + S_λ)β̂ − XᵀWz` at the `β̂` a direct
    /// solve returned.
    NormalEquations,
}

/// The first-order error that each factor carries into its log-determinant (#2954).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InnerFactorCondition {
    /// Of the inner Hessian's `log|H_β|`.
    pub logdet_forward_error: f64,
    /// Of the penalty's `log|S_λ|₊`.
    pub penalty_forward_error: f64,
}

/// Arm the capture that an outer stationarity verdict reads (#2954), and forget what it held.
///
/// The verdict weighs each gradient component against the parts it was summed from, and the value
/// against the error it carries. Only the evaluation has either.
pub fn begin_certificate_parts_capture() {
    CERTIFICATE_EVIDENCE.set(Some(CertificateEvidence::default()));
    CERTIFICATE_BAND_RESIDUAL.set(None);
}

/// Disarm the capture and take what the last evaluation published.
pub fn take_certificate_evidence() -> CertificateEvidence {
    CERTIFICATE_BAND_RESIDUAL.set(None);
    CERTIFICATE_EVIDENCE.take().unwrap_or_default()
}

/// What the armed capture holds now, for a cache that has to hand it back when it answers the same
/// evaluation later. `None` when disarmed.
pub fn peek_certificate_evidence() -> Option<CertificateEvidence> {
    CERTIFICATE_EVIDENCE.with_borrow(Clone::clone)
}

/// Publish a stored evaluation's evidence to an armed capture, in place of what it holds. A cache
/// that answers without evaluating calls this, so that the certificate does not judge the answer by
/// an empty window.
pub fn republish_certificate_evidence(evidence: &CertificateEvidence) {
    if_armed(&CERTIFICATE_EVIDENCE, |held| *held = evidence.clone());
}

/// What this thread's channels held before an evaluation with a capture of its own. They hold it
/// again when this is dropped, so also after a panic.
struct HeldChannels {
    seed: Option<OuterSeedCapture>,
    audit: Option<RhoOuterAudit>,
    evidence: Option<CertificateEvidence>,
    residual: Option<(ProjectedKktResidual, InnerResidualSource)>,
}

impl Drop for HeldChannels {
    fn drop(&mut self) {
        SEED_CAPTURE.set(self.seed.take());
        RHO_AUDIT.set(self.audit.take());
        CERTIFICATE_EVIDENCE.set(self.evidence.take());
        CERTIFICATE_BAND_RESIDUAL.set(self.residual.take());
    }
}

/// Run `evaluate` with a capture of its own, armed if `armed`, and return what it published. A
/// probe or an audit that waits on this thread hears nothing of it: they ask for the criterion, and
/// this is one of the evaluations it is made of. Those can run side by side, also where a thread
/// takes up a second one while it waits within the first. Ask whether a certificate listens before
/// they start: another thread does not know.
pub fn with_own_certificate_evidence<R>(
    armed: bool,
    evaluate: impl FnOnce() -> R,
) -> (R, Option<CertificateEvidence>) {
    let held = HeldChannels {
        seed: SEED_CAPTURE.take(),
        audit: RHO_AUDIT.take(),
        evidence: CERTIFICATE_EVIDENCE.replace(armed.then(CertificateEvidence::default)),
        residual: CERTIFICATE_BAND_RESIDUAL.take(),
    };
    let out = evaluate();
    let own = CERTIFICATE_EVIDENCE.take();
    drop(held);
    (out, own)
}

/// The record an evaluation names its outer Hessian's missing terms in: the armed capture's,
/// or one nobody reads.
pub fn missing_curvature_record() -> Arc<OnceLock<&'static str>> {
    CERTIFICATE_EVIDENCE.with_borrow(|held| {
        held.as_ref().map_or_else(Arc::default, |held| Arc::clone(&held.missing_curvature))
    })
}

/// Name an optimum that holds more mass than the one the evaluation priced.
pub fn record_likelier_optimum(optimum: LikelierOptimum) {
    if_armed(&CERTIFICATE_EVIDENCE, |held| held.likelier_optimum = Some(Arc::new(optimum)));
}

/// Whether a certificate waits for the next evaluation's evidence. An objective of another crate
/// that stores its evaluations asks this to know when an answer needs its evidence beside it: from
/// an empty window a certificate derives no standard (gam#3331).
pub fn certificate_parts_capture_enabled() -> bool {
    CERTIFICATE_EVIDENCE.with_borrow(Option::is_some)
}

/// Publish an evaluation's gradient parts to an armed capture. Public because objectives of other
/// crates publish theirs too.
pub fn record_certificate_parts(parts: &[RhoGradientParts]) {
    if_armed(&CERTIFICATE_EVIDENCE, |held| held.parts = parts.to_vec());
}

/// Fold the armed capture's parts onto the `coordinates` an objective searches, once per evaluation
/// taken in the penalties' own coordinates. `to_outer[i]` is the coordinate penalty `i` is tied to,
/// `None` for a fixed one. Tied parts add, as the gradient does.
pub fn fold_certificate_parts(to_outer: &[Option<usize>], coordinates: usize) {
    if_armed(&CERTIFICATE_EVIDENCE, |held| {
        let mut folded: Vec<RhoGradientParts> = Vec::with_capacity(coordinates);
        for part in &held.parts {
            let Some(index) = to_outer.get(part.index).copied().flatten() else {
                continue;
            };
            let Some(sum) = folded.iter_mut().find(|sum| sum.index == index) else {
                folded.push(RhoGradientParts { index, ..*part });
                continue;
            };
            sum.block_quadratic += part.block_quadratic;
            sum.rank += part.rank;
            sum.penalty_share = sum.penalty_share.zip(part.penalty_share).map(|(a, b)| a + b);
            sum.dim = sum.dim.max(part.dim);
            sum.fixed_beta += part.fixed_beta;
            sum.logdet_h += part.logdet_h;
            sum.frozen_logdet_h += part.frozen_logdet_h;
            sum.mode_response_logdet_h += part.mode_response_logdet_h;
            sum.logdet_s += part.logdet_s;
            sum.total += part.total;
        }
        held.parts = folded;
    });
}

pub(crate) fn record_certificate_inner_factor(factor: InnerFactorCondition) {
    if_armed(&CERTIFICATE_EVIDENCE, |held| held.inner_factor = Some(factor));
}

/// Called from the one place that every corrected evaluation passes, integrated or stored, so the
/// correction can't reach a certificate without its error (#3004).
pub(crate) fn record_certificate_quadrature(charge: QuadratureCharge) {
    if_armed(&CERTIFICATE_EVIDENCE, |held| held.quadrature = Some(charge));
}

/// Publish the error of an evaluation's inner mode. Public because without it an objective of
/// another crate has no band, and its values are compared at the criterion's statistical resolution
/// (#3340).
pub fn record_certificate_inner_residual(charge: InnerResidualCharge) {
    if_armed(&CERTIFICATE_EVIDENCE, |held| held.inner_residual = Some(charge));
}

/// Hand the inner residual of an assembly that claims an exact mode to the evaluation that prices
/// it, for the certificate's band alone: the value never reads it.
pub(crate) fn stash_certificate_band_residual(
    residual: ProjectedKktResidual,
    source: InnerResidualSource,
) {
    if certificate_parts_capture_enabled() {
        CERTIFICATE_BAND_RESIDUAL.set(Some((residual, source)));
    }
}

/// Take the residual [`stash_certificate_band_residual`] handed over, if any.
pub(crate) fn take_certificate_band_residual() -> Option<(ProjectedKktResidual, InnerResidualSource)>
{
    CERTIFICATE_BAND_RESIDUAL.take()
}

pub(crate) fn record_certificate_criterion(criterion: CertificateCriterion) {
    if_armed(&CERTIFICATE_EVIDENCE, |held| held.criterion = Some(criterion));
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
            penalty_share: Some(rank as f64),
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
        assert_eq!(sum.penalty_share, Some(8.0));
        assert_eq!((sum.fixed_beta, sum.logdet_h, sum.logdet_s), (5.0, 0.5, -4.0));
        assert_eq!(sum.total, 1.5);
    }

    /// An evaluation within another one, one that nobody listens to and one that panics leave every
    /// capture with what its own evaluation told it.
    #[test]
    fn an_own_capture_gives_back_what_the_thread_held() {
        let tell = |error| record_certificate_quadrature(QuadratureCharge { error });
        let told = |evidence: CertificateEvidence| evidence.quadrature.map(|charge| charge.error);
        begin_certificate_parts_capture();
        enable_rho_outer_audit();
        tell(1.0);
        let ((inner, unheard), outer) = with_own_certificate_evidence(true, || {
            assert!(take_rho_outer_audit().is_none(), "the audit is not asked about a part");
            tell(2.0);
            let ((), inner) = with_own_certificate_evidence(true, || tell(3.0));
            let ((), unheard) = with_own_certificate_evidence(false, || tell(4.0));
            (inner, unheard)
        });
        assert_eq!(inner.and_then(told), Some(3.0));
        assert!(unheard.is_none());
        assert_eq!(outer.and_then(told), Some(2.0));
        let ended = std::panic::catch_unwind(|| {
            with_own_certificate_evidence::<()>(true, || {
                tell(5.0);
                panic!("an evaluation that ends early");
            })
        });
        assert!(ended.is_err());
        assert_eq!(told(take_certificate_evidence()), Some(1.0));
        assert!(take_rho_outer_audit().is_some());
    }
}
