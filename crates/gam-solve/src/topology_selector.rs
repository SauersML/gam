//! Selection among fitted topology candidates by their REML / LAML evidence.
//!
//! The selector returns one winner and a deterministic ranking. Its inputs are one
//! scalar evidence summary per fitted candidate plus null-space normalizers. A
//! pseudo-BMA softmax over those scalars would average incomparable objects, so
//! they are only ranked. Averaging of predictions is done from held-out densities
//! in [`crate::topology_stack_gaussian`].

use crate::evidence::TopologyScoreScale;
use crate::priority_selection::{PriorityCandidate, rank_priority_candidates};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const TK_LOG_2PI: f64 = 1.8378770664093453_f64;

/// Stage at which a topology candidate became non-selectable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TopologyCandidateFailureStage {
    Assembly,
    Fit,
    Evidence,
}

impl TopologyCandidateFailureStage {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Assembly => "assembly",
            Self::Fit => "fit",
            Self::Evidence => "evidence",
        }
    }
}

/// Evidence family used to adjudicate a completed topology candidate fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TopologySelectionScoreKind {
    Reml,
    Laml,
    Tk,
}

impl TopologySelectionScoreKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Reml => "reml",
            Self::Laml => "laml",
            Self::Tk => "tk",
        }
    }

    /// The kind a request names, spelled as [`Self::as_str`] writes it.
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name {
            "reml" => Ok(Self::Reml),
            "laml" => Ok(Self::Laml),
            "tk" => Ok(Self::Tk),
            other => Err(format!("score must be one of: 'reml', 'laml', 'tk'; got {other:?}")),
        }
    }
}

/// Scale applied after the candidate's raw evidence cost is formed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TopologySelectionScoreScale {
    /// The candidate's evidence cost as computed, in nats.
    Raw,
    /// The same cost per observation row. The divisor is shared by every
    /// candidate in one race, so it rescales the whole set and preserves the
    /// order `Raw` gives; it is a reporting unit, not a different rule.
    PerObservation,
}

impl TopologySelectionScoreScale {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::PerObservation => "per_observation",
        }
    }

    /// The scale a request names, spelled as [`Self::as_str`] writes it. There is no
    /// per-effective-dimension scale (#4556): dividing each candidate's evidence by its OWN
    /// effective dimension lets a constant shared by the whole data set reverse the race.
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name {
            "raw" => Ok(Self::Raw),
            "per_observation" => Ok(Self::PerObservation),
            other => Err(format!(
                "score_scale must be one of: 'per_observation', 'raw'; got {other:?}"
            )),
        }
    }
}

/// Typed metadata extracted from one completed candidate fit.
///
/// Optional fields are score-specific: LAML requires `laml`, and TK/LAML
/// require `null_dim` (plus `null_space_logdet` when the
/// null dimension is non-zero). The lifecycle selector validates only the
/// requested headline score; unavailable secondary scores are omitted from the
/// disagreement diagnostic instead of changing candidate eligibility.
#[derive(Debug, Clone)]
pub struct TopologyCandidateEvidence {
    pub name: String,
    pub raw_reml: f64,
    pub laml: Option<f64>,
    pub null_dim: Option<f64>,
    pub null_space_logdet: Option<f64>,
    pub effective_dim: f64,
    pub basis_size: usize,
    pub n_obs: usize,
}

/// One failed candidate supplied to, or produced by, the lifecycle selector.
#[derive(Debug, Clone)]
pub struct TopologyCandidateFailure {
    pub name: String,
    pub stage: TopologyCandidateFailureStage,
    pub error_type: String,
    pub message: String,
    pub evidence_at_failure: Option<f64>,
}

/// Exactly one terminal outcome for a requested topology candidate.
#[derive(Debug, Clone)]
pub enum TopologyCandidateOutcome {
    Fitted(TopologyCandidateEvidence),
    Failed(TopologyCandidateFailure),
}

impl TopologyCandidateOutcome {
    fn name(&self) -> &str {
        match self {
            Self::Fitted(evidence) => &evidence.name,
            Self::Failed(failure) => &failure.name,
        }
    }
}

/// A selectable candidate after score construction and validation.
#[derive(Debug, Clone)]
pub struct TopologyCandidateRanked {
    pub name: String,
    pub score: f64,
    pub raw_reml: f64,
    pub effective_dim: f64,
    pub basis_size: usize,
    pub n_obs: usize,
}

/// Complete candidate lifecycle: survivors, failures, winner, and diagnostics.
#[derive(Debug, Clone)]
pub struct TopologyCandidateSelectionResult {
    pub ranked: Vec<TopologyCandidateRanked>,
    pub winner_index: Option<usize>,
    pub failed: Vec<TopologyCandidateFailure>,
    pub warnings: Vec<String>,
}

/// Result for one candidate executed by [`run_topology_race_parallel`].
#[derive(Debug, Clone)]
pub struct TopologyRaceParallelCandidate<FitResult> {
    /// Original position in the input candidate vector.
    pub candidate_index: usize,
    /// Diagnostic sizing metadata from `TopologyRaceThreadPlan::for_budget`
    /// (#2274 follow-up: no longer sizes a real per-candidate Rayon pool —
    /// each candidate runs on a plain OS thread and fans its own internal
    /// Rayon work into the shared global pool; see `run_one_topology_race_candidate`).
    pub per_fit_threads: usize,
    /// Wall-clock time spent running the candidate's fit body.
    pub wall_time: Duration,
    /// The fit closure's output. Use `FitResult = Result<T, E>` when individual
    /// candidate failures should be collected rather than short-circuiting.
    pub result: FitResult,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TopologyRaceThreadPlan {
    per_fit_threads: usize,
    concurrent_fits: usize,
}

impl TopologyRaceThreadPlan {
    /// `per_fit_threads` is reporting metadata on the returned race rows, not
    /// a real Rayon pool size (#2274 follow-up — see
    /// `run_one_topology_race_candidate`): each candidate now runs on a plain
    /// OS thread and its own internal Rayon work fans into the shared global
    /// pool, so there is no per-candidate pool left to size. `concurrent_fits`
    /// remains the real knob — it still bounds how many candidate threads run
    /// simultaneously per batch. The one-slot-per-concurrent-candidate
    /// reservation this function used to attribute to a "coordinator" Rayon
    /// pool is folded directly into the `remaining` budget below (a scoped OS
    /// thread costs no Rayon pool slot, but keeping the reservation preserves
    /// the original conservative `per_fit_threads` sizing — halving it further
    /// would only be justified by evidence the old, more cautious number was
    /// ever a bottleneck, which it wasn't: the bottleneck was the nesting).
    fn for_budget(candidate_count: usize, max_total_threads: usize) -> Self {
        let max_total_threads = max_total_threads.max(1);
        if candidate_count <= 1 {
            return Self {
                per_fit_threads: max_total_threads,
                concurrent_fits: candidate_count,
            };
        }

        let concurrent_fits = if max_total_threads >= 4 {
            candidate_count.min(max_total_threads / 2).max(1)
        } else {
            1
        };
        let remaining = max_total_threads.saturating_sub(concurrent_fits);
        let per_fit_threads = if remaining == 0 {
            1
        } else {
            (remaining / concurrent_fits).max(1)
        };
        Self {
            per_fit_threads,
            concurrent_fits,
        }
    }
}

/// Run independent topology-race candidates concurrently as tasks of the pool
/// the caller runs on.
///
/// Each candidate is a whole fit, so it runs as a root computation of its own
/// ([`gam_runtime::parallel::as_root`]): every row-fan gate inside it
/// (`SaeManifoldTerm::loss_scaled`, `CpuBatchedBlockSolver::factor_blocks`, the
/// reduced-Schur row loops) sees top level and fans out over the same pool, as
/// it would for a lone fit, and the pool's work stealing rebalances as
/// candidates finish at different times (#2274). Candidates run in batches of
/// `TopologyRaceThreadPlan::for_budget`'s `concurrent_fits`, bounded by the
/// pool's width; `per_fit_threads` is reporting metadata on the returned rows
/// and sizes no pool.
///
/// The return vector is in input order and keeps each closure output intact; use
/// `FitResult = Result<T, E>` to collect per-candidate failures with wall times.
pub fn run_topology_race_parallel<Candidate, FitResult, FitOne>(
    candidates: Vec<Candidate>,
    fit_one: FitOne,
) -> Result<Vec<TopologyRaceParallelCandidate<FitResult>>, String>
where
    Candidate: Send,
    FitResult: Send,
    FitOne: Fn(Candidate) -> FitResult + Sync,
{
    let max_total_threads = gam_runtime::parallel::install(rayon::current_num_threads);
    run_topology_race_parallel_with_budget(candidates, fit_one, max_total_threads)
}

fn run_topology_race_parallel_with_budget<Candidate, FitResult, FitOne>(
    candidates: Vec<Candidate>,
    fit_one: FitOne,
    max_total_threads: usize,
) -> Result<Vec<TopologyRaceParallelCandidate<FitResult>>, String>
where
    Candidate: Send,
    FitResult: Send,
    FitOne: Fn(Candidate) -> FitResult + Sync,
{
    let candidate_count = candidates.len();
    if candidate_count == 0 {
        return Ok(Vec::new());
    }

    let plan = TopologyRaceThreadPlan::for_budget(candidate_count, max_total_threads);
    let mut candidates: Vec<Option<Candidate>> = candidates.into_iter().map(Some).collect();
    let slots: Vec<Mutex<Option<TopologyRaceParallelCandidate<FitResult>>>> =
        (0..candidate_count).map(|_| Mutex::new(None)).collect();
    let pool_error: Mutex<Option<String>> = Mutex::new(None);

    let mut batch_start = 0usize;
    while batch_start < candidate_count {
        let batch_end = (batch_start + plan.concurrent_fits.max(1)).min(candidate_count);
        let batch: Vec<(usize, Candidate)> = (batch_start..batch_end)
            .map(|idx| {
                let candidate = candidates[idx]
                    .take()
                    .expect("topology race candidate must be present");
                (idx, candidate)
            })
            .collect();
        gam_runtime::parallel::install(|| {
            gam_runtime::parallel::fan_out(|| {
                rayon::scope(|scope| {
                    for (idx, candidate) in batch {
                        let slot = &slots[idx];
                        let pool_error = &pool_error;
                        let fit_one = &fit_one;
                        scope.spawn(move |_| {
                            run_one_topology_race_candidate(
                                idx,
                                candidate,
                                fit_one,
                                plan.per_fit_threads,
                                slot,
                                pool_error,
                            );
                        });
                    }
                });
            });
        });
        if let Some(err) = pool_error.lock().expect("pool_error mutex poisoned").take() {
            return Err(err);
        }
        batch_start = batch_end;
    }

    let mut out = Vec::with_capacity(candidate_count);
    for (idx, slot) in slots.into_iter().enumerate() {
        let row = slot
            .into_inner()
            .expect("topology race result mutex poisoned")
            .ok_or_else(|| format!("topology race candidate {idx} did not produce a result"))?;
        out.push(row);
    }
    Ok(out)
}

fn run_one_topology_race_candidate<Candidate, FitResult, FitOne>(
    candidate_index: usize,
    candidate: Candidate,
    fit_one: &FitOne,
    per_fit_threads: usize,
    slot: &Mutex<Option<TopologyRaceParallelCandidate<FitResult>>>,
    pool_error: &Mutex<Option<String>>,
) where
    Candidate: Send,
    FitResult: Send,
    FitOne: Fn(Candidate) -> FitResult + Sync,
{
    let started = Instant::now();
    // A panicking candidate becomes the race's error instead of unwinding
    // through the scope. `with_faer_sequential` pins faer's own solvers to
    // `Par::Seq` inside the candidate, so faer never waits on pool slots the
    // race's other candidates hold (#2074).
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        gam_runtime::parallel::as_root(|| {
            gam_linalg::faer_ndarray::with_faer_sequential(|| fit_one(candidate))
        })
    }));
    let wall_time = started.elapsed();
    match outcome {
        Ok(result) => {
            *slot.lock().expect("topology race result mutex poisoned") =
                Some(TopologyRaceParallelCandidate {
                    candidate_index,
                    per_fit_threads,
                    wall_time,
                    result,
                });
        }
        Err(payload) => {
            *pool_error.lock().expect("pool_error mutex poisoned") = Some(format!(
                "topology race candidate {candidate_index} panicked: {}",
                gam_runtime::panic_payload_message(payload)
            ));
        }
    }
}

pub fn tk_normalized_score(
    raw_reml: f64,
    null_dim: f64,
    null_space_logdet: Option<f64>,
    n_obs: usize,
    score_scale: TopologyScoreScale,
) -> Result<f64, String> {
    tk_normalized_score_with_resolution(
        raw_reml,
        None,
        null_dim,
        null_space_logdet,
        n_obs,
        score_scale,
    )
    .map(|(score, _)| score)
}

/// One fit's cross-model comparable REML/LAML criterion: its raw criterion plus
/// the rank-aware Tierney-Kadane normalizer over the penalty null space,
/// unscaled.
///
/// Every surface that publishes a `reml_score` beside the raw criterion reads it
/// here: the saved-model summary, `compare_models`, and the HTML report. A fit
/// with no null-space metadata has no comparable criterion, and `Ok(None)` says
/// so. Publishing its raw criterion under the comparable name would label a
/// number without the normalizer as one with it (#2627); the raw criterion stays
/// published as `raw_reml_score`.
pub fn comparable_reml_score(
    raw_reml_score: f64,
    null_dim: Option<f64>,
    null_space_logdet: Option<f64>,
) -> Result<Option<f64>, String> {
    let Some(null_dim) = null_dim else {
        return Ok(None);
    };
    tk_normalized_score(
        raw_reml_score,
        null_dim,
        null_space_logdet,
        1,
        TopologyScoreScale::PerObservation,
    )
    .map(Some)
}

/// [`tk_normalized_score`] carrying the score's own numerical RESOLUTION
/// through the same normalization (#2729).
///
/// `raw_reml_roundoff` is the forward-error bound the evidence producer
/// accumulated for `raw_reml`. It is a bound on an ABSOLUTE error, so the TK
/// normalizer's own rounding is added to it in absolute terms and the common
/// divisor scales it exactly as it scales the score — no tolerance is chosen
/// anywhere. `None` in propagates to `None` out: an unmeasured resolution must
/// not become a zero one.
pub(crate) fn tk_normalized_score_with_resolution(
    raw_reml: f64,
    raw_reml_roundoff: Option<f64>,
    null_dim: f64,
    null_space_logdet: Option<f64>,
    n_obs: usize,
    score_scale: TopologyScoreScale,
) -> Result<(f64, Option<f64>), String> {
    let normalizer = topology_tk_normalizer(Some(null_dim), null_space_logdet)?;
    let tk = raw_reml + normalizer;
    // The normalizer is itself a rounded sum of two products; the addition that
    // folds it into `raw_reml` rounds on the magnitude of the result.
    let tk_roundoff = raw_reml_roundoff.map(|bound| {
        bound + gam_linalg::roundoff::UNIT_ROUNDOFF * (3.0 * normalizer.abs() + tk.abs())
    });
    let scale = match score_scale {
        TopologyScoreScale::PerObservation => {
            if n_obs == 0 {
                return Err("topology selection requires n_obs > 0".to_string());
            }
            n_obs as f64
        }
    };
    let score = tk / scale;
    let resolution =
        tk_roundoff.map(|bound| bound / scale + gam_linalg::roundoff::UNIT_ROUNDOFF * score.abs());
    Ok((score, resolution))
}

fn topology_tk_normalizer(
    null_dim: Option<f64>,
    null_space_logdet: Option<f64>,
) -> Result<f64, String> {
    let null_dim = null_dim.ok_or_else(|| {
        "topology evidence requires null-dimension metadata for TK normalization".to_string()
    })?;
    // A null dimension is a count carried as f64 (`null_space_dim as f64` on every
    // producer), so it is exact: refuse a negative one and read zero as zero (#2469).
    if !null_dim.is_finite() || null_dim < 0.0 {
        return Err("topology evidence null dimension must be finite and non-negative".to_string());
    }
    if null_dim == 0.0 {
        return Ok(0.0);
    }
    let logdet = null_space_logdet.ok_or_else(|| {
        "topology evidence TK normalizer requires null-space Hessian logdet".to_string()
    })?;
    if !logdet.is_finite() {
        return Err("topology evidence null-space Hessian logdet must be finite".to_string());
    }
    Ok(-0.5 * null_dim.max(0.0) * TK_LOG_2PI + 0.5 * logdet)
}

fn topology_candidate_raw_score(
    evidence: &TopologyCandidateEvidence,
    score_kind: TopologySelectionScoreKind,
) -> Result<f64, String> {
    if !evidence.effective_dim.is_finite() {
        return Err(format!(
            "candidate {:?} has non-finite effective_dim {:?}",
            evidence.name, evidence.effective_dim
        ));
    }
    if evidence.n_obs == 0 {
        return Err(format!("candidate {:?} requires n_obs > 0", evidence.name));
    }
    if !evidence.raw_reml.is_finite() {
        return Err(format!(
            "candidate {:?} has non-finite REML evidence {:?}",
            evidence.name, evidence.raw_reml
        ));
    }
    match score_kind {
        TopologySelectionScoreKind::Reml => Ok(evidence.raw_reml),
        TopologySelectionScoreKind::Tk => Ok(evidence.raw_reml
            + topology_tk_normalizer(evidence.null_dim, evidence.null_space_logdet)?),
        TopologySelectionScoreKind::Laml => {
            let laml = evidence.laml.ok_or_else(|| {
                format!(
                    "candidate {:?} is missing LAML evidence metadata",
                    evidence.name
                )
            })?;
            if !laml.is_finite() {
                return Err(format!(
                    "candidate {:?} has non-finite LAML evidence {laml:?}",
                    evidence.name
                ));
            }
            Ok(laml + topology_tk_normalizer(evidence.null_dim, evidence.null_space_logdet)?)
        }
    }
}

fn scale_topology_candidate_score(
    score: f64,
    scale: TopologySelectionScoreScale,
    evidence: &TopologyCandidateEvidence,
) -> Result<f64, String> {
    if !score.is_finite() {
        return Err(format!(
            "candidate {:?} has non-finite selected evidence {score:?}",
            evidence.name
        ));
    }
    match scale {
        TopologySelectionScoreScale::Raw => Ok(score),
        TopologySelectionScoreScale::PerObservation => {
            if evidence.n_obs == 0 {
                Err(format!(
                    "candidate {:?} requires n_obs > 0 for per-observation scoring",
                    evidence.name
                ))
            } else {
                Ok(score / evidence.n_obs as f64)
            }
        }
    }
}

fn topology_candidate_score(
    evidence: &TopologyCandidateEvidence,
    score_kind: TopologySelectionScoreKind,
    score_scale: TopologySelectionScoreScale,
) -> Result<f64, String> {
    let raw = topology_candidate_raw_score(evidence, score_kind)?;
    scale_topology_candidate_score(raw, score_scale, evidence)
}

/// Resolve every declared candidate outcome through one evidence-validation,
/// failure-policy, deterministic-ranking, and winner-finalization entry.
///
/// Callers perform topology-specific assembly and invoke the model fitter, then
/// submit exactly one terminal outcome per declared name. A malformed lifecycle
/// (empty request or duplicate name) is rejected. Candidate-local evidence
/// errors become typed `Evidence` failures so one bad fit cannot erase the
/// other requested outcomes.
pub fn select_topology_candidate_lifecycle(
    outcomes: Vec<TopologyCandidateOutcome>,
    score_kind: TopologySelectionScoreKind,
    score_scale: TopologySelectionScoreScale,
) -> Result<TopologyCandidateSelectionResult, String> {
    if outcomes.is_empty() {
        return Err("topology selection requires at least one candidate outcome".to_string());
    }
    let mut names = std::collections::BTreeSet::new();
    for outcome in &outcomes {
        let name = outcome.name();
        if name.is_empty() {
            return Err("topology candidate names cannot be empty".to_string());
        }
        if !names.insert(name.to_string()) {
            return Err(format!("duplicate topology candidate {name:?}"));
        }
    }

    let mut evidence_survivors = Vec::new();
    let mut ranked = Vec::new();
    let mut failed = Vec::new();
    for (candidate_index, outcome) in outcomes.into_iter().enumerate() {
        match outcome {
            TopologyCandidateOutcome::Failed(failure) => failed.push(failure),
            TopologyCandidateOutcome::Fitted(evidence) => {
                match topology_candidate_score(&evidence, score_kind, score_scale) {
                    Ok(score) => {
                        ranked.push(PriorityCandidate::new(
                            TopologyCandidateRanked {
                                name: evidence.name.clone(),
                                score,
                                raw_reml: evidence.raw_reml,
                                effective_dim: evidence.effective_dim,
                                basis_size: evidence.basis_size,
                                n_obs: evidence.n_obs,
                            },
                            candidate_index,
                            score,
                            0,
                        ));
                        evidence_survivors.push(evidence);
                    }
                    Err(message) => failed.push(TopologyCandidateFailure {
                        name: evidence.name,
                        stage: TopologyCandidateFailureStage::Evidence,
                        error_type: "gam_solve::topology_selector::EvidenceValidationError"
                            .to_string(),
                        message,
                        evidence_at_failure: evidence
                            .raw_reml
                            .is_finite()
                            .then_some(evidence.raw_reml),
                    }),
                }
            }
        }
    }
    let ranked: Vec<TopologyCandidateRanked> = rank_priority_candidates(ranked)
        .into_iter()
        .map(|candidate| candidate.item)
        .collect();
    let warnings = topology_score_disagreement_warnings(&evidence_survivors, score_scale);
    Ok(TopologyCandidateSelectionResult {
        winner_index: (!ranked.is_empty()).then_some(0),
        ranked,
        failed,
        warnings,
    })
}

fn topology_score_disagreement_warnings(
    evidence: &[TopologyCandidateEvidence],
    score_scale: TopologySelectionScoreScale,
) -> Vec<String> {
    let mut orders = Vec::new();
    for kind in [
        TopologySelectionScoreKind::Reml,
        TopologySelectionScoreKind::Laml,
        TopologySelectionScoreKind::Tk,
    ] {
        let scored: Result<Vec<_>, _> = evidence
            .iter()
            .enumerate()
            .map(|(index, row)| {
                topology_candidate_score(row, kind, score_scale)
                    .map(|score| PriorityCandidate::new(row.name.clone(), index, score, 0))
            })
            .collect();
        let Ok(scored) = scored else {
            continue;
        };
        let order: Vec<String> = rank_priority_candidates(scored)
            .into_iter()
            .map(|row| row.item)
            .collect();
        orders.push((kind, order));
    }
    if orders.len() < 2 || orders.windows(2).all(|pair| pair[0].1 == pair[1].1) {
        return Vec::new();
    }
    let detail = orders
        .iter()
        .map(|(kind, order)| format!("{}: {}", kind.as_str(), order.join(", ")))
        .collect::<Vec<_>>()
        .join("; ");
    if score_scale == TopologySelectionScoreScale::Raw {
        vec![format!(
            "Topology score rankings differ across score kinds ({detail}). REML, LAML and the Tierney-Kadane normalized evidence disagree when candidate null-space dimensions differ."
        )]
    } else {
        vec![format!(
            "Scaled topology score rankings still differ across score kinds under score_scale={:?} ({detail}). The Tierney-Kadane Laplace normalizer handles the known cross-basis evidence scale issue.",
            score_scale.as_str()
        )]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::iter::{IntoParallelIterator, ParallelIterator};

    #[derive(Clone)]
    struct SyntheticRaceCandidate {
        seed: u64,
        len: usize,
    }

    fn synthetic_fit(candidate: SyntheticRaceCandidate) -> Vec<u64> {
        (0..candidate.len)
            .into_par_iter()
            .map(|i| {
                let x = candidate.seed ^ (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                x.rotate_left((i % 31) as u32)
                    .wrapping_mul(0xbf58_476d_1ce4_e5b9)
            })
            .collect()
    }

    #[test]
    fn topology_race_parallel_matches_sequential_synthetic_candidates() {
        let candidates = vec![
            SyntheticRaceCandidate { seed: 11, len: 64 },
            SyntheticRaceCandidate { seed: 29, len: 64 },
            SyntheticRaceCandidate { seed: 47, len: 64 },
        ];
        let sequential = candidates
            .iter()
            .cloned()
            .map(synthetic_fit)
            .collect::<Vec<_>>();

        let parallel =
            run_topology_race_parallel_with_budget(candidates, synthetic_fit, 8).unwrap();
        assert_eq!(parallel.len(), 3);
        assert_eq!(
            parallel
                .iter()
                .map(|row| row.candidate_index)
                .collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert!(parallel.iter().all(|row| row.per_fit_threads == 1));
        let wall_times = parallel.iter().map(|row| row.wall_time).collect::<Vec<_>>();
        assert_eq!(wall_times.len(), 3);
        assert_eq!(
            parallel
                .into_iter()
                .map(|row| row.result)
                .collect::<Vec<_>>(),
            sequential
        );
    }

    #[test]
    fn topology_race_thread_plan_bounds_nested_rayon_threads() {
        let plan = TopologyRaceThreadPlan::for_budget(3, 8);
        assert_eq!(plan.concurrent_fits, 3);
        assert!(
            plan.concurrent_fits + plan.concurrent_fits * plan.per_fit_threads <= 8,
            "plan must bound the one-slot-per-candidate reservation plus per-fit Rayon workers"
        );

        let small = TopologyRaceThreadPlan::for_budget(3, 2);
        assert_eq!(small.concurrent_fits, 1);
        assert!(small.concurrent_fits + small.per_fit_threads <= 2);
    }

    fn lifecycle_evidence(
        name: &str,
        raw_reml: f64,
        laml: Option<f64>,
        effective_dim: f64,
    ) -> TopologyCandidateOutcome {
        TopologyCandidateOutcome::Fitted(TopologyCandidateEvidence {
            name: name.to_string(),
            raw_reml,
            laml,
            null_dim: Some(0.0),
            null_space_logdet: None,
            effective_dim,
            basis_size: 4,
            n_obs: 20,
        })
    }

    #[test]
    fn typed_lifecycle_owns_score_scaling_and_deterministic_winner() {
        // Per-observation scaling divides every candidate by the SAME count, so
        // it reports the raw ranking in per-row units: the lower raw cost wins
        // and the scores are the raw costs over n_obs = 20.
        let result = select_topology_candidate_lifecycle(
            vec![
                lifecycle_evidence("larger_raw", 5.0, Some(5.0), 10.0),
                lifecycle_evidence("smaller_raw", 3.0, Some(3.0), 2.0),
            ],
            TopologySelectionScoreKind::Reml,
            TopologySelectionScoreScale::PerObservation,
        )
        .expect("typed lifecycle");
        assert_eq!(result.winner_index, Some(0));
        assert_eq!(result.ranked[0].name, "smaller_raw");
        // One division of the raw cost by the shared row count: the same operation on the
        // same operands, so the score is this quotient to the bit.
        assert_eq!(result.ranked[0].score, 3.0 / 20.0);
        assert_eq!(result.ranked[1].name, "larger_raw");
        assert_eq!(result.ranked[1].score, 5.0 / 20.0);
    }

    /// #4556: an evidence cost is a negative log density, fixed only up to an
    /// additive constant that belongs to the DATA (changing the unit the
    /// response is measured in contributes exactly such a constant). Every
    /// admissible scale must therefore leave the order of two candidates
    /// unchanged when the same constant is added to both. The retired
    /// per-effective-dimension scale failed exactly here: costs 1 and 3 at
    /// effective dimensions 1 and 2 ranked the first candidate first
    /// (1.0 vs 1.5), and adding 4 to both ranked the second first
    /// (5.0 vs 3.5) — a change of measurement unit reversing a race.
    #[test]
    fn a_common_unit_constant_cannot_reverse_the_ranking() {
        for scale in [
            TopologySelectionScoreScale::Raw,
            TopologySelectionScoreScale::PerObservation,
        ] {
            for shift in [0.0, 4.0, -7.5, 1.0e6] {
                let result = select_topology_candidate_lifecycle(
                    vec![
                        lifecycle_evidence("thin", 1.0 + shift, None, 1.0),
                        lifecycle_evidence("wide", 3.0 + shift, None, 2.0),
                    ],
                    TopologySelectionScoreKind::Reml,
                    scale,
                )
                .expect("typed lifecycle");
                assert_eq!(
                    result.ranked[0].name, "thin",
                    "scale {} reversed the ranking under the common shift {shift}",
                    scale.as_str()
                );
                assert_eq!(result.ranked[1].name, "wide");
            }
        }
    }

    #[test]
    fn typed_lifecycle_converts_bad_evidence_without_losing_other_failures() {
        let result = select_topology_candidate_lifecycle(
            vec![
                TopologyCandidateOutcome::Failed(TopologyCandidateFailure {
                    name: "assembly_bad".to_string(),
                    stage: TopologyCandidateFailureStage::Assembly,
                    error_type: "ValueError".to_string(),
                    message: "dimension mismatch".to_string(),
                    evidence_at_failure: None,
                }),
                lifecycle_evidence("evidence_bad", f64::NAN, None, 2.0),
                lifecycle_evidence("winner", 2.0, None, 2.0),
            ],
            TopologySelectionScoreKind::Reml,
            TopologySelectionScoreScale::Raw,
        )
        .expect("candidate-local evidence failure");
        assert_eq!(result.ranked.len(), 1);
        assert_eq!(result.ranked[0].name, "winner");
        assert_eq!(result.failed.len(), 2);
        assert_eq!(
            result.failed[0].stage,
            TopologyCandidateFailureStage::Assembly
        );
        assert_eq!(
            result.failed[1].stage,
            TopologyCandidateFailureStage::Evidence
        );
        assert!(result.failed[1].message.contains("non-finite REML"));
    }

    /// The disagreement diagnostic compares only the evidence families the
    /// selector can rank by (REML, LAML, Tierney-Kadane). A deviance-plus-
    /// `log n` surrogate is not one of them and must not appear in the report.
    #[test]
    fn typed_lifecycle_disagreement_compares_only_evidence_families() {
        let result = select_topology_candidate_lifecycle(
            vec![
                lifecycle_evidence("reml_winner", 1.0, Some(9.0), 1.0),
                lifecycle_evidence("laml_winner", 2.0, Some(3.0), 1.0),
            ],
            TopologySelectionScoreKind::Reml,
            TopologySelectionScoreScale::Raw,
        )
        .expect("typed lifecycle");
        assert_eq!(result.ranked[0].name, "reml_winner");
        assert_eq!(result.warnings.len(), 1, "{:?}", result.warnings);
        let warning = &result.warnings[0];
        assert!(warning.contains("reml: reml_winner, laml_winner"), "{warning}");
        assert!(warning.contains("laml: laml_winner, reml_winner"), "{warning}");
        assert!(warning.contains("tk: reml_winner, laml_winner"), "{warning}");
        assert!(!warning.to_ascii_lowercase().contains("bic"), "{warning}");
    }

    #[test]
    fn typed_lifecycle_rejects_duplicate_terminal_outcomes() {
        let error = select_topology_candidate_lifecycle(
            vec![
                lifecycle_evidence("circle", 1.0, None, 1.0),
                lifecycle_evidence("circle", 2.0, None, 1.0),
            ],
            TopologySelectionScoreKind::Reml,
            TopologySelectionScoreScale::Raw,
        )
        .expect_err("duplicate candidate must be structural error");
        assert!(error.contains("duplicate topology candidate"));
    }

    // --- #944 stage-4 topology collapse tests --------------------------------

    #[test]
    fn comparable_reml_score_without_null_space_metadata_is_absent_2627() {
        // #2627: without the penalty null space there is no Tierney-Kadane
        // normalizer, so the comparable criterion is absent, not the raw one.
        assert_eq!(comparable_reml_score(51.973668, None, None), Ok(None));
        // With metadata it is the raw criterion plus the normalizer (the CLI
        // before/after fixture: null_dim 1, null-space logdet log 200).
        let logdet = 200.0_f64.ln();
        let comparable = comparable_reml_score(51.973668, Some(1.0), Some(logdet))
            .expect("the normalizer evaluates with metadata")
            .expect("a fit with metadata has a comparable criterion");
        let expected = 51.973668 - 0.5 * (2.0 * std::f64::consts::PI).ln() + 0.5 * logdet;
        assert!(
            (comparable - expected).abs() < 1e-12,
            "comparable criterion {comparable} should be {expected}"
        );
    }
}

