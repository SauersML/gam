//! Selection among fitted topology candidates by their REML / LAML evidence.
//!
//! The selector returns one winner and a deterministic ranking. Its inputs are one
//! scalar evidence summary per fitted candidate plus null-space normalizers. A
//! pseudo-BMA softmax over those scalars would average incomparable objects, so
//! they are only ranked. Averaging of predictions is done from held-out densities
//! in [`crate::topology_stack_gaussian`].

use crate::evidence::TopologyScoreScale;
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

