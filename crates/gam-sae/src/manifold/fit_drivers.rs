use super::*;
// #2598 — the all-zero-gated-design and total-co-collapse refusals interpolate
// their classifier marker rather than restating it.
use super::outer_objective::ProbeRefusalKind;
use crate::chart_coordinate_solve::PeriodicCurveExtrema;
use opt::{BacktrackConfig, backtracking_line_search};

const SAE_MANIFOLD_LM_RATIO_LOW: f64 = 0.25;
const SAE_MANIFOLD_LM_RATIO_HIGH: f64 = 0.75;
const SAE_MANIFOLD_LM_RIDGE_FACTOR: f64 = 4.0;

impl InnerGlobalizationHint {
    pub(crate) fn cold(step_size: f64, ridge_ext_coord: f64, ridge_beta: f64) -> Self {
        Self {
            warm_step: step_size,
            lm_ridge_t: ridge_ext_coord,
            lm_ridge_b: ridge_beta,
        }
    }

    pub(crate) fn resume(
        carried: Option<Self>,
        step_size: f64,
        ridge_ext_coord: f64,
        ridge_beta: f64,
    ) -> Self {
        carried.map_or_else(
            || Self::cold(step_size, ridge_ext_coord, ridge_beta),
            |hint| Self {
                warm_step: hint.warm_step.max(step_size),
                lm_ridge_t: hint.lm_ridge_t.max(ridge_ext_coord),
                lm_ridge_b: hint.lm_ridge_b.max(ridge_beta),
            },
        )
    }

    pub(crate) fn record_accepted_step(
        &mut self,
        accepted_step: f64,
        warm_growth: f64,
        unit_step_ceiling: f64,
        gain_ratio: f64,
        ridge_ext_coord: f64,
        ridge_beta: f64,
    ) {
        let clean_acceptance = accepted_step >= self.warm_step;
        self.warm_step = if clean_acceptance {
            (self.warm_step * warm_growth).min(unit_step_ceiling)
        } else {
            (accepted_step * warm_growth).min(unit_step_ceiling)
        };
        if gain_ratio < SAE_MANIFOLD_LM_RATIO_LOW {
            self.lm_ridge_t *= SAE_MANIFOLD_LM_RIDGE_FACTOR;
            self.lm_ridge_b *= SAE_MANIFOLD_LM_RIDGE_FACTOR;
        } else if gain_ratio > SAE_MANIFOLD_LM_RATIO_HIGH {
            self.lm_ridge_t =
                (self.lm_ridge_t / SAE_MANIFOLD_LM_RIDGE_FACTOR).max(ridge_ext_coord);
            self.lm_ridge_b =
                (self.lm_ridge_b / SAE_MANIFOLD_LM_RIDGE_FACTOR).max(ridge_beta);
        }
    }

    pub(crate) fn reset(
        &mut self,
        step_size: f64,
        ridge_ext_coord: f64,
        ridge_beta: f64,
    ) {
        *self = Self::cold(step_size, ridge_ext_coord, ridge_beta);
    }
}

/// Why one bounded joint-fit chunk returned. A converged ordinary fit is
/// certified by [`Self::Stationary`] or [`Self::NoStrictDecrease`]; evidence is
/// certified only by [`Self::NoStrictDecrease`]. The ordinary fit's other exits
/// certify nothing (#2899).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum JointFitTermination {
    Frozen,
    /// The raw-chart or quotient gradient norm reached the KKT tolerance.
    Stationary {
        grad_norm: f64,
        quotient_grad_norm: f64,
        tol: f64,
    },
    /// The pre-step objective was not finite.
    NonFinitePreStep,
    /// The proximal correction errored and the pre-step state was restored.
    ProximalCorrectionFailed,
    NoStrictDecrease,
    IterationGrantExhausted,
}

impl JointFitTermination {
    /// Whether this exit certifies a converged fit: stationarity, or no strict
    /// decrease left. The match names every exit, so a new one must be decided here.
    pub(crate) fn certifies_convergence(self) -> bool {
        match self {
            Self::Stationary { .. } | Self::NoStrictDecrease => true,
            Self::Frozen
            | Self::NonFinitePreStep
            | Self::ProximalCorrectionFailed
            | Self::IterationGrantExhausted => false,
        }
    }
}

pub(crate) struct JointFitOutcome {
    pub(crate) loss: SaeManifoldLoss,
    pub(crate) termination: JointFitTermination,
    pub(crate) state_moved: bool,
    /// The FIRST site that moved state, for the evidence lane's refusal
    /// to name (see [`StateMoveSite`]).
    pub(crate) moved_at: Option<StateMoveSite>,
}

pub(crate) struct EvidenceJointFitOutcome {
    pub(crate) loss: SaeManifoldLoss,
    /// A whole evidence-only re-entry started at the current state and found no
    /// strict objective decrease, with no temperature/polish state transition.
    pub(crate) fixed_point: bool,
}

/// Which clause of the idempotent-re-entry certificate a pass failed.
///
/// `fixed_point` is a four-way conjunction, and the four clauses have four
/// different causes and four different remedies — a settled-but-annealing
/// schedule is not the same defect as a Newton walk that is still descending,
/// which is not the same as a pass that ran a full sweep and wrote back a state
/// differing in its last bits. A caller that exhausts its re-entry budget can
/// only report "did not reach an idempotent fixed point", which names none of
/// them; and `gam-sae` test binaries install no logger backend, so a `log::`
/// line would not surface it either. Carrying the clause makes the refusal
/// actionable at the point it is raised.
/// WHERE a pass moved model state.
///
/// `state_moved` is an OR over the whole call, but `termination` is assigned only
/// inside the Newton loop — four of the eight move sites are OUTSIDE it (one
/// before, three after). So "settled-root termination AND state_moved" is not a
/// contradiction and neither signal is lying: they quantify over different spans
/// of the pass, and without the site the pair cannot be read at all.
///
/// Two of the out-of-loop sites are RESTORES, which put the model back to a
/// banked state — they set `state_moved` while potentially leaving the state
/// bit-identical to entry, which `entry_state_recurred` already tests exactly.
/// Distinguishing a restore from the exit block sweep is therefore the whole
/// diagnosis: a restore means the certificate is refusing an idempotent pass,
/// the exit sweep means the state genuinely was not a fixed point of the map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StateMoveSite {
    /// The block sweep that runs BEFORE the Newton loop.
    EntryBlockSweep,
    /// The annealing schedule emitted a new temperature.
    TemperatureSchedule,
    /// The line search accepted a Newton step.
    AcceptedNewtonStep,
    /// The proximal-correction fallback accepted a step, inside the loop. This
    /// path runs when the ordinary Armijo line search could not find a
    /// sufficient directional decrease, and it commits only a decrease that
    /// clears the evidence lane's MATERIAL floor
    /// (`SAE_MANIFOLD_INNER_OBJECTIVE_STALL_REL_TOL * (1 + |objective|)`).
    ProximalCorrectionStep,
    /// Active frames were refreshed from data inside the loop.
    FrameRefresh,
    /// AFTER the loop: the banked inner incumbent was restored (#1026).
    InnerIncumbentRestore,
    /// AFTER the loop: the exit block sweep committed a material decrease.
    ExitBlockSweep,
    /// AFTER the loop: the exit objective warranty restored a banked state (#2228).
    ExitWarrantyRestore,
    /// The gauge-orbit block descent committed a decrease, inside the loop
    /// (#2762). Reached only after the Newton line search AND the proximal
    /// correction both failed to find one, so it is the same "a real objective
    /// improvement was still available" statement as `ProximalCorrectionStep`,
    /// in the block where the Newton model is structurally unable to look.
    GaugeOrbitDescent,
}

/// What one [`SaeManifoldTerm::descend_gauge_orbit`] call did (#2762). All
/// fields are measurements, not requests: `rounds == 0` with a large
/// `max_directional_derivative` is the honest report that the removed span
/// carries live slope no FINITE motion along it can cash in.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct GaugeOrbitDescent {
    /// Rounds that committed a decrease clearing the material floor.
    pub(crate) rounds: usize,
    /// Total penalized-objective decrease committed across those rounds.
    pub(crate) objective_decrease: f64,
    /// Dimension of the removed span at the last round examined.
    pub(crate) dimension: usize,
    /// `maxᵢ |gᵀvᵢ|` over the removed span at the last round examined — the
    /// precondition `quotient_residual_norm_sq`'s removal assumes.
    pub(crate) max_directional_derivative: f64,
    /// Objective evaluations spent. Each is one `penalized_objective_total`.
    pub(crate) evaluations: usize,
    /// The objective at entry, evaluated under the barrier/repulsion gates the
    /// descent itself froze (its first `assemble_arrow_schur`). The value the
    /// caller measured BEFORE calling is under whatever gate its last assembly
    /// left behind, and the two differ at the gate-shift scale (measured
    /// `1.9e-6` at an objective of `2.3e7`, `4.5e-7` on the exit-state fixture),
    /// so `objective_decrease` telescopes against THIS number, not the caller's.
    /// `None` when no round reached an evaluation.
    pub(crate) entry_objective: Option<f64>,
    /// The committed objective after the last accepted round, under the same
    /// gate as `entry_objective` for that round. `None` when nothing committed.
    pub(crate) exit_objective: Option<f64>,
}

impl GaugeOrbitDescent {
    pub(crate) fn moved(&self) -> bool {
        self.rounds > 0 && self.objective_decrease > 0.0
    }
}

/// What one [`SaeManifoldTerm::minimize_objective_along`] call measured (#2080).
/// `alpha == 0` means no trial met sufficient decrease. Read it beside
/// `finite_trials`: a trial whose step failed to apply, or whose objective was not
/// finite, says nothing about the objective.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ObjectiveLineMinimum {
    /// Step at the smallest objective measured; `0` when no trial met sufficient
    /// decrease.
    pub(crate) alpha: f64,
    /// Objective at `alpha` (the base value when `alpha == 0`).
    pub(crate) value: f64,
    /// Calls to `penalized_objective_total`, finite or not.
    pub(crate) objective_evaluations: usize,
    /// Trials whose step applied and whose objective was finite.
    pub(crate) finite_trials: usize,
    /// Trials whose step failed to apply or whose objective was unusable.
    pub(crate) failed_trials: usize,
    /// The first failed trial's reason, when there was one.
    pub(crate) first_failure: Option<String>,
}

impl ObjectiveLineMinimum {
    fn record_failure(&mut self, reason: String) {
        self.failed_trials += 1;
        if self.first_failure.is_none() {
            self.first_failure = Some(reason);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EvidenceFixedPointGap {
    /// No clause failed: the pass recurred its entry state exactly.
    None,
    /// The pass left through a route that is not a settled root (it exhausted
    /// its iteration budget, or took a descent step it accepted).
    NotASettledRoot,
    /// The pass reported that it moved model state, at the named site.
    StateMoved(StateMoveSite),
    /// The pass reported no move, yet the model state is not bit-identical to
    /// the entry snapshot — the re-entry wrote back a perturbed state.
    StateNotRecurred,
    /// The annealing schedule will emit a different temperature on the next
    /// re-entry, so the objective this pass settled on is not the objective the
    /// next one would see.
    TemperatureStillAnnealing,
}

/// Put one softmax-logit row in the reference-logit chart used by the joint
/// solver. Kept row-local so Newton's disjoint row update can canonicalize in
/// the same worker instead of making another serial `N × K` pass.
#[inline]
fn canonicalize_softmax_logit_row(logits: &mut [f64]) {
    match logits.len() {
        0 => {}
        1 => logits[0] = 0.0,
        k => {
            let reference = logits[k - 1];
            for logit in &mut logits[..k - 1] {
                *logit -= reference;
            }
            logits[k - 1] = 0.0;
        }
    }
}

/// Per-axis spread of a coordinate column used for the ARD moment-match (F3): the
/// population variance on a flat axis, and the circular variance `1 − R`
/// (`R = |mean e^{iθ}|`, `θ = 2π t / period`) on a periodic axis — the wrap-aware
/// second moment, so a seam-straddling circle coordinate is measured by its true
/// angular concentration rather than a spuriously large linear variance. `NaN`
/// for an empty column or an out-of-range axis (the caller then leaves the
/// precision untransformed).
fn axis_coordinate_spread(coords: ArrayView2<'_, f64>, axis: usize, period: Option<f64>) -> f64 {
    let n = coords.nrows();
    if n == 0 || axis >= coords.ncols() {
        return f64::NAN;
    }
    match period {
        Some(p) if p.is_finite() && p > 0.0 => {
            let w = std::f64::consts::TAU / p;
            let mut cs = 0.0;
            let mut sn = 0.0;
            for row in 0..n {
                let ang = coords[[row, axis]] * w;
                cs += ang.cos();
                sn += ang.sin();
            }
            let r = (cs * cs + sn * sn).sqrt() / n as f64;
            (1.0 - r).max(0.0)
        }
        _ => {
            let mut mean = 0.0;
            for row in 0..n {
                mean += coords[[row, axis]];
            }
            mean /= n as f64;
            let mut var = 0.0;
            for row in 0..n {
                let d = coords[[row, axis]] - mean;
                var += d * d;
            }
            var / n as f64
        }
    }
}

/// Per-fit-constant centered statistics of the reconstruction target, shared by
/// reconstruction telemetry and #2362 union-output-span evidence.
///
/// The target does not change across the outer loop of
/// [`SaeManifoldTerm::run_joint_fit_arrow_schur`], so its per-column means and
/// total centered sum-of-squares are invariants of the whole joint fit. The
/// guard formerly re-derived them from the full `n × p` target on every accepted
/// outer iteration. That `O(n·p)` column-major reduction dominated the
/// single-threaded inner-loop profile. Computing it once per joint fit and
/// handing it to each iteration's guard call removes the repeated work.
///
/// The values are BIT-IDENTICAL to the historical per-call computation:
/// [`Self::compute`] reuses the exact Welford per-column mean and the exact
/// single-accumulator column-major total, so every EV value a guard derives from
/// a cached instance equals the value the uncached path would have produced.
pub(crate) struct TargetCenteredColStats {
    /// Per-column Welford running mean, in column order (`col_means[col]`).
    col_means: Vec<f64>,
    /// `Σ_col Σ_row (target[row, col] − mean_col)²`, accumulated with a single
    /// running total in column-major order — the exact historical reduction.
    ss_tot: f64,
}

impl TargetCenteredColStats {
    /// Reduce the centered column statistics with the historical loop order, so
    /// every EV value derived from the result is bit-for-bit the
    /// value the former inline per-call reduction produced. Column means use
    /// Welford's running update so a huge-but-finite target column cannot overflow
    /// the total sum of squares.
    pub(crate) fn compute(target: ArrayView2<'_, f64>) -> Self {
        let n = target.nrows();
        let p = target.ncols();
        let mut col_means = vec![0.0_f64; p];
        let mut ss_tot = 0.0_f64;
        for col in 0..p {
            let mut mean = 0.0_f64;
            for (count, row) in (0..n).enumerate() {
                let x = target[[row, col]];
                mean += (x - mean) / (count as f64 + 1.0);
            }
            for row in 0..n {
                let dev = target[[row, col]] - mean;
                ss_tot += dev * dev;
            }
            col_means[col] = mean;
        }
        Self { col_means, ss_tot }
    }

    /// Centered total sum of squares `Σ_col Σ_row (y − mean_col)²` — the EV
    /// normalizer. Exposed for the basin-identity reconstruction distance in
    /// [`SaeManifoldOuterObjective`] (#2230/#2087).
    pub(crate) fn ss_tot(&self) -> f64 {
        self.ss_tot
    }
}

/// #2362 shared-output-subspace collapse evidence.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StructuralCoCollapseEvidence {
    pub(crate) decoder_span_rank: usize,
    pub(crate) target_reach: f64,
    pub(crate) random_subspace_null: f64,
}

/// One same-state dictionary-collapse verdict.
///
/// The hard decision is deliberately independent of training `R²`. A
/// signal-free fit statistic can diagnose estimator behavior after convergence,
/// but it cannot prove that decoder parameters disappeared during an inner
/// optimization. The two admissible hard arms are therefore:
///
/// * every atom's actual gated reconstruction signal is below the boundary
///   derived from the floating-point residual backward-error envelope; or
/// * #2362's distinct union-output-subspace collapse.
///
/// `explained_variance` remains telemetry and keep-best ordering only. The
/// reconstruction, assignments, gated Grams, decoders, and output frames are all
/// derived from the same `self + target + rho` state; callers cannot splice an
/// arbitrary fitted matrix onto live decoder frames.
#[derive(Clone, Debug)]
pub(crate) struct DictionaryCollapseVerdict {
    pub(crate) explained_variance: f64,
    pub(crate) decoder_vanishing: super::construction::VanishedAtomsProof,
    pub(crate) structural_collapse: Option<StructuralCoCollapseEvidence>,
}

impl DictionaryCollapseVerdict {
    pub(crate) fn all_decoders_vanished(&self, atom_count: usize) -> bool {
        self.decoder_vanishing.all_atoms_vanished(atom_count)
    }

    pub(crate) fn structurally_collapsed(&self) -> bool {
        self.structural_collapse.is_some()
    }

    pub(crate) fn degenerate(&self, atom_count: usize) -> bool {
        self.all_decoders_vanished(atom_count) || self.structurally_collapsed()
    }

    pub(crate) fn proof_unavailable_reason(&self) -> Option<&str> {
        self.decoder_vanishing.unavailable_reason()
    }

    pub(crate) fn collapse_event_floor(&self, atom_count: usize) -> Option<f64> {
        if self.all_decoders_vanished(atom_count) {
            self.decoder_vanishing.signal_vanish_boundary()
        } else {
            self.structural_collapse
                .map(|evidence| evidence.random_subspace_null)
        }
    }
}

/// Killing fields of `Isom(S²) = O(3)` at an ambient unit vector: `K_a(u) = e_a × u`.
///
/// Shared by `S²` and `RP²` because they share a group and a cover — the deck
/// `u ~ −u` commutes with every rotation, so the quotient inherits the
/// generators unchanged. Linear in the coordinate and defined everywhere, where
/// the superseded `(lat, lon)` cover velocities were nonlinear and could not be
/// evaluated at the cover's own poles (longitude has a nontrivial stabiliser
/// there).
pub(crate) fn ambient_sphere_killing_directions(u: [f64; 3]) -> [[f64; 3]; 3] {
    [
        [0.0, -u[2], u[1]],
        [u[2], 0.0, -u[0]],
        [-u[1], u[0], 0.0],
    ]
}

impl SaeManifoldTerm {
    /// Compute [`DictionaryCollapseVerdict`] from one internally consistent
    /// fitted state.
    pub(crate) fn dictionary_collapse_verdict(
        &self,
        target: ArrayView2<'_, f64>,
        rho: &SaeManifoldRho,
        target_col_stats: Option<&TargetCenteredColStats>,
    ) -> Result<DictionaryCollapseVerdict, String> {
        let fitted = self.try_fitted_target_aware(target, Some(rho))?;
        let (n, p) = target.dim();
        let residual = &fitted - &target;
        let residual_energy = self.residual_energy_for_vanishing(residual.view())?;
        let explained_variance = self.dictionary_reconstruction_ev_from_residual_sum_squares(
            residual_energy.sum_squares(),
            target,
            target_col_stats,
        )?;
        let mut grams = self.empty_decoder_gram_accumulator();
        self.accumulate_decoder_gram(&mut grams)?;
        let n_eff = self.per_atom_effective_sample_size();
        let decoder_vanishing = self.vanished_atoms_from_signal_upper_bound(
            &grams,
            &n_eff,
            residual_energy.mean_square(),
        )?;
        let k = self.k_atoms();

        // #2362 — structural co-collapse is distinct from numerical decoder
        // disappearance. With `Q` an orthonormal basis of the union decoder
        // output span (rank `R_dec`), the best amplitude-free reconstruction in
        // that span captures `reach = ||Q^T T_c||_F^2 / ss_tot`. A dictionary
        // whose atoms have piled into `R_dec < K` directions no more informative
        // than a random output subspace of that rank is structurally collapsed.
        //
        // #2756 — `R_dec` is a rank in the OUTPUT space, so its ceiling is
        // `min(K, p)`, not `K`. When `p < K` a healthy dictionary saturates at
        // `R_dec = p` and can never reach `K`, so the `R_dec >= K` exemption
        // never fires; and at `R_dec == p` the rank-matched random-subspace null
        // is `R_dec/p = 1`, which `reach = ||QᵀT_c||_F²/ss_tot ≤ 1` meets
        // IDENTICALLY — `Q` spans the whole output space, so there is no subspace
        // for the dictionary to be worse than. The comparison has zero
        // discriminating power there and fires on every state, which is how the
        // #2756 witness (`p = 1`, `K = 2`, decoders spanning all of R¹) was
        // certified "structurally collapsed" at `decoder_span_rank = 1,
        // target_reach = 1.0000, null = 1.0000` — the MAXIMUM span its output
        // dimension admits. Exempt the saturated case for the same reason
        // `R_dec >= K` is exempt: the evidence is unobtainable, not absent. The
        // discriminating regime `R_dec < min(K, p)` — where a rank-matched random
        // subspace really does leave energy outside the span — is untouched, and
        // `decoder_norm_guard_reseeds_all_atoms_on_total_co_collapse_k3`
        // (`p = 3`, `K = 3`, `R_dec = 1`) still refuses.
        let frames_sc = (0..k)
            .map(|atom| crate::manifold::certificate::certificate_output_frame(self, atom))
            .collect::<Result<Vec<_>, String>>()?;
        let r_dec_sc = union_output_frame_rank(&frames_sc, p);
        let structural_collapse = if r_dec_sc == 0 || r_dec_sc >= k || p == 0 || r_dec_sc >= p {
            None
        } else {
            let owned_stats;
            let stats = match target_col_stats {
                Some(stats) => stats,
                None => {
                    owned_stats = TargetCenteredColStats::compute(target);
                    &owned_stats
                }
            };
            if !(stats.ss_tot > 0.0) {
                None
            } else {
                let q = union_output_frame_basis(&frames_sc, p);
                let qc = q.ncols();
                let mut in_span = 0.0_f64;
                for row in 0..n {
                    for c in 0..qc {
                        let mut projection = 0.0_f64;
                        for output in 0..p {
                            projection += q[[output, c]]
                                * (target[[row, output]] - stats.col_means[output]);
                        }
                        in_span += projection * projection;
                    }
                }
                let target_reach = in_span / stats.ss_tot;
                let random_subspace_null = r_dec_sc as f64 / p as f64;
                (target_reach <= random_subspace_null).then_some(
                    StructuralCoCollapseEvidence {
                        decoder_span_rank: r_dec_sc,
                        target_reach,
                        random_subspace_null,
                    },
                )
            }
        };
        Ok(DictionaryCollapseVerdict {
            explained_variance,
            decoder_vanishing,
            structural_collapse,
        })
    }

    pub fn apply_newton_step(
        &mut self,
        delta_ext_coord: ArrayView1<'_, f64>,
        delta_beta: ArrayView1<'_, f64>,
        step_size: f64,
    ) -> Result<(), String> {
        self.apply_newton_step_impl(delta_ext_coord, delta_beta, step_size, true)
    }

    /// Capture the mutable state perturbed by an `apply_newton_step` +
    /// `loss` line-search trial, plus the row-layout state read by
    /// `apply_newton_step` when unpacking compact Newton steps. See
    /// [`SaeManifoldMutableState`].
    pub(crate) fn snapshot_mutable_state(&self) -> SaeManifoldMutableState {
        let atoms = self
            .atoms
            .iter()
            .map(|atom| {
                let (smooth_penalty_kappa_derivative, geometry_plan) = atom.curvature_state();
                SaeManifoldAtomSnapshot {
                    decoder_coefficients: atom.decoder_coefficients().clone(),
                    decoder_frame: atom.decoder_frame.clone(),
                    smooth_penalty: atom.smooth_penalty().clone(),
                    // Pointer-cheap handle clones; `basis_values`/`basis_jacobian`
                    // are rebuilt from these + coords on restore, avoiding the
                    // dominant `O(N·M·(1+d))` snapshot copy (see
                    // `SaeManifoldMutableState`).
                    basis_evaluator: atom.basis_evaluator.clone(),
                    basis_second_jet: atom.basis_second_jet.clone(),
                    homotopy_eta: atom.homotopy_eta,
                    chart_canonicalized: atom.chart_canonicalized,
                    reduced_column_map: atom.reduced_column_map.clone(),
                    smooth_penalty_kappa_derivative,
                    geometry_plan,
                    caller_managed_basis: atom.basis_evaluator.is_none().then(|| {
                        (
                            atom.basis_values.clone(),
                            atom.basis_jacobian.clone(),
                        )
                    }),
                }
            })
            .collect();
        SaeManifoldMutableState {
            atoms,
            logits: self.assignment.logits.clone(),
            coords: self.assignment.coords.clone(),
            last_row_layout: self.last_row_layout.clone(),
            last_pinned_bound_slots: self.last_pinned_bound_slots.clone(),
        }
    }

    /// Whether the term is exactly at a saved fitted-model state.
    ///
    /// Evaluator-backed snapshots omit basis caches because they are deterministic
    /// functions of the coordinates, evaluator, and homotopy dial. Caller-managed
    /// snapshots carry their authoritative caches. Comparing those fields plus the
    /// decoder/logits is therefore an exact model-state identity test.
    pub(crate) fn matches_mutable_state(&self, snapshot: &SaeManifoldMutableState) -> bool {
        let atoms_match = self.atoms.len() == snapshot.atoms.len()
            && self
                .atoms
                .iter()
                .zip(snapshot.atoms.iter())
                .all(|(atom, saved)| {
                    let evaluator_matches = match (&atom.basis_evaluator, &saved.basis_evaluator) {
                        (Some(current), Some(expected)) => Arc::ptr_eq(current, expected),
                        (None, None) => true,
                        _ => false,
                    };
                    let second_jet_matches = match (&atom.basis_second_jet, &saved.basis_second_jet)
                    {
                        (Some(current), Some(expected)) => Arc::ptr_eq(current, expected),
                        (None, None) => true,
                        _ => false,
                    };
                    let decoder_frame_matches = match (&atom.decoder_frame, &saved.decoder_frame) {
                        (Some(current), Some(expected)) => {
                            current.frame() == expected.frame()
                                && current.gauge_singular_values()
                                    == expected.gauge_singular_values()
                        }
                        (None, None) => true,
                        _ => false,
                    };
                    atom.decoder_coefficients() == &saved.decoder_coefficients
                        && atom.chart_canonicalized == saved.chart_canonicalized
                        && atom.reduced_column_map == saved.reduced_column_map
                        && match &saved.caller_managed_basis {
                            Some((basis, jet)) => {
                                atom.basis_evaluator.is_none()
                                    && atom.basis_values == *basis
                                    && atom.basis_jacobian == *jet
                            }
                            None => atom.basis_evaluator.is_some(),
                        }
                        && decoder_frame_matches
                        && atom.smooth_penalty() == &saved.smooth_penalty
                        && atom.curvature_state_matches(
                            saved.smooth_penalty_kappa_derivative.as_ref(),
                            saved.geometry_plan.as_ref(),
                        )
                        && atom.homotopy_eta.to_bits() == saved.homotopy_eta.to_bits()
                        && evaluator_matches
                        && second_jet_matches
                });
        let coords_match = self.assignment.coords.len() == snapshot.coords.len()
            && self
                .assignment
                .coords
                .iter()
                .zip(snapshot.coords.iter())
                .all(|(current, expected)| {
                    current.latent_id() == expected.latent_id()
                        && current.as_flat() == expected.as_flat()
                });
        let row_layout_matches = match (&self.last_row_layout, &snapshot.last_row_layout) {
            (Some(current), Some(expected)) => {
                current.active_atoms == expected.active_atoms
                    && current.coord_starts == expected.coord_starts
                    && current.coord_offsets_full == expected.coord_offsets_full
                    && current.coord_dims == expected.coord_dims
            }
            (None, None) => true,
            _ => false,
        };
        atoms_match
            && self.assignment.logits == snapshot.logits
            && coords_match
            && row_layout_matches
    }

    /// Restore the mutable state captured by [`Self::snapshot_mutable_state`].
    ///
    /// This is a total structural inverse. Cardinalities and row topology are
    /// validated first, then every atom is evaluated into detached prepared
    /// state at the snapshot evaluator's own width. Only after every fallible
    /// operation succeeds are atoms, logits, coordinates, and row layout
    /// replaced. A stale or incompatible snapshot therefore returns a typed
    /// invariant error without a broadcast, panic, fallback, or partial restore.
    pub(crate) fn restore_mutable_state(
        &mut self,
        snapshot: &SaeManifoldMutableState,
    ) -> Result<(), SaeMutableStateRestoreError> {
        let incompatible = |
            component: &'static str,
            expected: Vec<usize>,
            observed: Vec<usize>,
        | SaeMutableStateRestoreError::IncompatibleCardinality {
            component,
            expected,
            observed,
        };
        let k = self.atoms.len();
        if snapshot.atoms.len() != k {
            return Err(incompatible(
                "atom",
                vec![k],
                vec![snapshot.atoms.len()],
            ));
        }
        if self.assignment.coords.len() != k {
            return Err(incompatible(
                "live coordinate-block",
                vec![k],
                vec![self.assignment.coords.len()],
            ));
        }
        if snapshot.coords.len() != k {
            return Err(incompatible(
                "snapshot coordinate-block",
                vec![k],
                vec![snapshot.coords.len()],
            ));
        }
        if snapshot.logits.dim() != self.assignment.logits.dim() {
            return Err(incompatible(
                "logit shape",
                self.assignment.logits.shape().to_vec(),
                snapshot.logits.shape().to_vec(),
            ));
        }
        let n = snapshot.logits.nrows();
        for atom_idx in 0..k {
            let atom = &self.atoms[atom_idx];
            let coord = &snapshot.coords[atom_idx];
            if atom.n_obs() != n {
                return Err(incompatible(
                    "atom row",
                    vec![n],
                    vec![atom.n_obs()],
                ));
            }
            if coord.n_obs() != n || coord.latent_dim() != atom.latent_dim() {
                return Err(incompatible(
                    "coordinate shape",
                    vec![n, atom.latent_dim()],
                    vec![coord.n_obs(), coord.latent_dim()],
                ));
            }
        }

        if let Some(layout) = snapshot.last_row_layout.as_ref() {
            if layout.active_atoms.len() != n || layout.coord_starts.len() != n {
                return Err(incompatible(
                    "row-layout row",
                    vec![n, n],
                    vec![layout.active_atoms.len(), layout.coord_starts.len()],
                ));
            }
            if layout.coord_dims.len() != k || layout.coord_offsets_full.len() != k {
                return Err(incompatible(
                    "row-layout atom",
                    vec![k, k],
                    vec![layout.coord_dims.len(), layout.coord_offsets_full.len()],
                ));
            }
            let mut full_offset = 0usize;
            for atom_idx in 0..k {
                let expected_dim = snapshot.coords[atom_idx].latent_dim();
                if layout.coord_dims[atom_idx] != expected_dim
                    || layout.coord_offsets_full[atom_idx] != full_offset
                {
                    return Err(SaeMutableStateRestoreError::InvalidTopology {
                        component: "row layout".to_string(),
                        detail: format!(
                            "atom {atom_idx} has dim/offset ({}, {}), expected ({expected_dim}, {full_offset})",
                            layout.coord_dims[atom_idx],
                            layout.coord_offsets_full[atom_idx]
                        ),
                    });
                }
                full_offset += expected_dim;
            }
            for row in 0..n {
                let active = &layout.active_atoms[row];
                let starts = &layout.coord_starts[row];
                if starts.len() != active.len() {
                    return Err(incompatible(
                        "row-layout active block",
                        vec![active.len()],
                        vec![starts.len()],
                    ));
                }
                let mut compact_offset = 0usize;
                let mut previous = None;
                for (&atom_idx, &start) in active.iter().zip(starts.iter()) {
                    if atom_idx >= k || previous.is_some_and(|prior| prior >= atom_idx) {
                        return Err(SaeMutableStateRestoreError::InvalidTopology {
                            component: "row layout".to_string(),
                            detail: format!(
                                "row {row} active atoms are not strict sorted indices below {k}: {active:?}"
                            ),
                        });
                    }
                    if start != compact_offset {
                        return Err(SaeMutableStateRestoreError::InvalidTopology {
                            component: "row layout".to_string(),
                            detail: format!(
                                "row {row}, atom {atom_idx} starts at {start}, expected {compact_offset}"
                            ),
                        });
                    }
                    compact_offset += layout.coord_dims[atom_idx];
                    previous = Some(atom_idx);
                }
            }
        }

        let restored_logits = snapshot.logits.clone();
        let restored_coords = snapshot.coords.clone();
        let restored_row_layout = snapshot.last_row_layout.clone();
        let restored_pinned_bound_slots = snapshot.last_pinned_bound_slots.clone();
        let mut prepared = Vec::with_capacity(k);
        for atom_idx in 0..k {
            let coords = snapshot.coords[atom_idx].as_matrix();
            prepared.push(
                self.atoms[atom_idx]
                    .prepare_mutable_state_restore(&snapshot.atoms[atom_idx], coords.view())
                    .map_err(|detail| SaeMutableStateRestoreError::InvalidTopology {
                        component: format!("atom {atom_idx}"),
                        detail,
                    })?,
            );
        }

        // Commit is deliberately infallible. Every allocation, evaluator call,
        // shape check, and topology check completed above against detached state.
        for (atom_idx, restored) in prepared.into_iter().enumerate() {
            self.atoms[atom_idx].commit_prepared_mutable_state(restored);
        }
        self.assignment.logits = restored_logits;
        self.assignment.coords = restored_coords;
        self.last_row_layout = restored_row_layout;
        self.last_pinned_bound_slots = restored_pinned_bound_slots;
        Ok(())
    }

    pub(crate) fn refresh_basis_from_current_coords(&mut self) -> Result<(), String> {
        let parallel = self.n_obs() >= SAE_LOSS_PARALLEL_ROW_MIN
            && self.k_atoms() > 1
            && gam_runtime::parallel::at_top_level();
        self.refresh_basis_from_current_coords_with_parallelism(parallel)
    }

    /// Refresh every atom's basis cache from its matching coordinate block.
    ///
    /// Atoms are independent: atom `k` reads only coordinate block `k` and
    /// writes only basis cache `k`. Rayon indexed collection preserves atom
    /// order, and errors are inspected serially afterward so the lowest-indexed
    /// failure remains deterministic. The explicit policy argument lets the
    /// parallelism-invariance regression exercise both paths without changing
    /// the process-global Rayon pool.
    pub(crate) fn refresh_basis_from_current_coords_with_parallelism(
        &mut self,
        parallel: bool,
    ) -> Result<(), String> {
        if self.atoms.len() != self.assignment.coords.len() {
            return Err(format!(
                "SaeManifoldTerm::refresh_basis_from_current_coords: {} atoms but {} coordinate blocks",
                self.atoms.len(),
                self.assignment.coords.len()
            ));
        }
        if parallel {
            use rayon::prelude::*;
            let outcomes: Vec<Result<(), String>> = gam_runtime::parallel::fan_out(|| {
                self.atoms
                    .par_iter_mut()
                    .zip(self.assignment.coords.par_iter())
                    .map(|(atom, coord)| {
                        with_nested_parallel(|| {
                            let coords = coord.as_matrix();
                            atom.refresh_basis(coords.view())
                        })
                    })
                    .collect()
            });
            for outcome in outcomes {
                outcome?;
            }
        } else {
            for (atom, coord) in self.atoms.iter_mut().zip(&self.assignment.coords) {
                let coords = coord.as_matrix();
                atom.refresh_basis(coords.view())?;
            }
        }
        Ok(())
    }

    /// Retract every atom's coordinate block by its disjoint slice of a
    /// row-major Newton step, then optionally refresh that atom's basis cache.
    /// The indexed parallel path changes scheduling only: no atom reads or
    /// writes another atom's coordinates, evaluator, or cache, and no
    /// floating-point reduction crosses atom boundaries.
    fn apply_coordinate_step_from_rows<F>(
        &mut self,
        n: usize,
        q: usize,
        coord_offsets: &[usize],
        step_size: f64,
        delta_at: F,
        refresh_basis: bool,
        parallel: bool,
    ) -> Result<(), String>
    where
        F: Fn(usize, usize) -> f64 + Sync,
    {
        if self.atoms.len() != self.assignment.coords.len() {
            return Err(format!(
                "SaeManifoldTerm::apply_newton_step: {} atoms but {} coordinate blocks",
                self.atoms.len(),
                self.assignment.coords.len()
            ));
        }
        if coord_offsets.len() != self.atoms.len() {
            return Err(format!(
                "SaeManifoldTerm::apply_newton_step: {} coordinate offsets for {} atoms",
                coord_offsets.len(),
                self.atoms.len()
            ));
        }
        let update_atom = |atom_idx: usize,
                           atom: &mut SaeManifoldAtom,
                           coord: &mut LatentCoordValues,
                           nested_parallel: bool|
         -> Result<(), String> {
            let d = coord.latent_dim();
            let mut delta_coord = Array1::<f64>::zeros(n * d);
            for row in 0..n {
                let row_base = row * q + coord_offsets[atom_idx];
                for axis in 0..d {
                    delta_coord[row * d + axis] = step_size * delta_at(row, row_base + axis);
                }
            }
            coord.retract_flat_delta(delta_coord.view());
            if refresh_basis {
                let coords = coord.as_matrix();
                if nested_parallel {
                    with_nested_parallel(|| atom.refresh_basis(coords.view()))?;
                } else {
                    atom.refresh_basis(coords.view())?;
                }
            }
            Ok(())
        };

        if parallel {
            use rayon::prelude::*;
            let outcomes: Vec<Result<(), String>> = gam_runtime::parallel::fan_out(|| {
                self.atoms
                    .par_iter_mut()
                    .zip(self.assignment.coords.par_iter_mut())
                    .enumerate()
                    .map(|(atom_idx, (atom, coord))| update_atom(atom_idx, atom, coord, true))
                    .collect()
            });
            for outcome in outcomes {
                outcome?;
            }
        } else {
            for (atom_idx, (atom, coord)) in self
                .atoms
                .iter_mut()
                .zip(self.assignment.coords.iter_mut())
                .enumerate()
            {
                update_atom(atom_idx, atom, coord, false)?;
            }
        }
        Ok(())
    }

    /// Add one flat full-decoder Newton step directly into the per-atom decoder
    /// matrices. Atom coefficient blocks are disjoint and the flat indexing is
    /// identical to [`Self::flatten_beta`], so the indexed parallel path is
    /// byte-identical while avoiding the old flatten/add/copy-back allocation.
    fn apply_decoder_step_from_flat(
        &mut self,
        delta_beta: ArrayView1<'_, f64>,
        step_size: f64,
        parallel: bool,
    ) -> Result<(), String> {
        let expected = self.beta_dim();
        if delta_beta.len() != expected {
            return Err(format!(
                "SaeManifoldTerm::apply_newton_step: full decoder step length {} != expected {expected}",
                delta_beta.len()
            ));
        }
        let p = self.output_dim();
        let offsets = self.beta_offsets();
        let update_atom = |atom_idx: usize, atom: &mut SaeManifoldAtom| {
            let m = atom.basis_size();
            let offset = offsets[atom_idx];
            for basis_col in 0..m {
                for out_col in 0..p {
                    let flat_idx = offset + basis_col * p + out_col;
                    atom.decoder_coefficients_mut()[[basis_col, out_col]] +=
                        step_size * delta_beta[flat_idx];
                }
            }
        };
        if parallel {
            use rayon::prelude::*;
            gam_runtime::parallel::fan_out(|| {
                self.atoms
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(atom_idx, atom)| update_atom(atom_idx, atom))
            });
        } else {
            for (atom_idx, atom) in self.atoms.iter_mut().enumerate() {
                update_atom(atom_idx, atom);
            }
        }
        Ok(())
    }

    pub(crate) fn canonicalize_affine_gauge_after_accept(
        &mut self,
        rho: Option<&SaeManifoldRho>,
    ) -> Result<(), String> {
        for atom_idx in 0..self.k_atoms() {
            if !matches!(
                self.atoms[atom_idx].basis_kind(),
                SaeAtomBasisKind::Linear
                    | SaeAtomBasisKind::EuclideanPatch
                    | SaeAtomBasisKind::Duchon
                    | SaeAtomBasisKind::Poincare
            ) {
                continue;
            }
            self.canonicalize_atom_affine_gauge(atom_idx, rho)?;
        }
        Ok(())
    }

    pub(crate) fn canonicalize_atom_affine_gauge(
        &mut self,
        atom_idx: usize,
        rho: Option<&SaeManifoldRho>,
    ) -> Result<(), String> {
        let n = self.n_obs();
        let d = self.assignment.coords[atom_idx].latent_dim();
        if n == 0 || d == 0 {
            return Ok(());
        }
        let Some(evaluator) = self.atoms[atom_idx].basis_evaluator.as_ref() else {
            return Ok(());
        };
        let coords = self.assignment.coords[atom_idx].as_matrix();
        let weights = self.atom_affine_gauge_weights(atom_idx, rho)?;
        let weight_sum: f64 = weights.iter().sum();
        if !(weight_sum.is_finite() && weight_sum > 0.0) {
            return Ok(());
        }

        let mut shift = vec![0.0_f64; d];
        for row in 0..n {
            let w = weights[row];
            for axis in 0..d {
                shift[axis] += w * coords[[row, axis]];
            }
        }
        for value in &mut shift {
            *value /= weight_sum;
        }

        // #2822 — AN AXIS IS NORMALIZED ONLY WHERE ITS SPREAD IS RESOLVED, AND THE
        // BAR IS THE SPREAD'S OWN ROUNDING FLOOR, NOT A LITERAL.
        //
        // `scale[axis] = rms` divides the chart by that axis's weighted rms, and the
        // gauge composes onto the CURRENT evaluator after every accepted inner
        // iteration, so its stretches MULTIPLY across a fit. The bar this replaces was
        // the absolute literal `1e-12`, which is not a scale at all: it admitted every
        // axis whose spread was the rounding of the sum below, and each such axis
        // handed `solve_basis_transport` a `1/rms` stretch. Measured on
        // `planted_circle_multi_atom_threshold_gate_clears_startup_validation_1782`
        // (#2822): `transport_smooth_penalty_for_decoder` logged 18 541 transports
        // that grew `max|S|` by more than 1e3, EVERY one of them with
        // `s in [1e-12, 1e-8)` and NONE below `1e-12` — the literal was the whole
        // admission criterion — and they compounded `max|S|` from 3.138572e14 to
        // 3.593128e26. `rank_dof_from_grams` then met `S` eigenvalues `{0, 4.473e52}`
        // against `G` eigenvalues `3e-5` and refused, because forming `G + lambda*S`
        // in binary64 rounds the sum at `lambda*4.5e52*eps ~ 1.5e38` and loses the
        // direction `G` lives in.
        //
        // The bar is the resolution of the second moment itself. `var` accumulates `n`
        // products in binary64, so its absolute rounding error is at most
        // `n*eps*sum_i w_i*c_i^2 <= n*eps*W*M^2` with `M = max_i |c_i|` the axis's own
        // centered coordinate extent. `rms = sqrt(var/W)` therefore carries information
        // only above `sqrt(n*eps)*M`, and the first moment `shift` — one `n`-term sum
        // of the same magnitudes — only above `n*eps*M`. Below those floors the moment
        // IS its own rounding: `1/rms` is a rounding-driven stretch of the chart, so the
        // axis keeps unit scale. A chart axis that has genuinely collapsed is a
        // degeneracy the collapsed-chart refusal adjudicates (#2691); it is not
        // manufactured into a 1e12 congruence here.
        //
        // `scale` is a ratio, so its own bar is dimensionless: `rms` inherits the
        // relative error `n*eps` of `var`, and a scale nearer to 1 than that is the
        // same rounding seen from the other side.
        let mut scale = vec![1.0_f64; d];
        let mut changed = false;
        for axis in 0..d {
            let mut var = 0.0_f64;
            let mut extent = 0.0_f64;
            for row in 0..n {
                let centered = coords[[row, axis]] - shift[axis];
                var += weights[row] * centered * centered;
                extent = extent.max(centered.abs());
            }
            let moment_relative_resolution = (n as f64) * f64::EPSILON;
            let resolved_rms = moment_relative_resolution.sqrt() * extent;
            let resolved_shift = moment_relative_resolution * extent;
            let rms = (var / weight_sum).sqrt();
            if rms.is_finite() && rms > resolved_rms {
                scale[axis] = rms;
            }
            if shift[axis].abs() > resolved_shift
                || (scale[axis] - 1.0).abs() > moment_relative_resolution
            {
                changed = true;
            }
        }
        if !changed {
            return Ok(());
        }

        let Some(new_evaluator) = evaluator.affine_transformed_evaluator(
            &shift,
            &scale,
            self.atoms[atom_idx].basis_size(),
        )?
        else {
            return Ok(());
        };

        let mut new_coords = coords.clone();
        for row in 0..n {
            for axis in 0..d {
                new_coords[[row, axis]] = (coords[[row, axis]] - shift[axis]) / scale[axis];
            }
        }
        let (new_phi, new_jet) = if self.atoms[atom_idx].homotopy_eta == 1.0 {
            new_evaluator.evaluate(new_coords.view())?
        } else {
            let evaluated = new_evaluator
                .evaluate_phi_eta(new_coords.view(), self.atoms[atom_idx].homotopy_eta)?;
            (evaluated.phi, evaluated.jet)
        };
        let old_phi = self.atoms[atom_idx].basis_values.clone();
        if new_phi.dim() != old_phi.dim() {
            return Err(format!(
                "SaeManifoldTerm::canonicalize_atom_affine_gauge: transformed basis shape {:?} != {:?}",
                new_phi.dim(),
                old_phi.dim()
            ));
        }
        let transport = solve_basis_transport(new_phi.view(), old_phi.view())?;
        let old_decoder = self.atoms[atom_idx].decoder_coefficients().clone();
        let new_decoder = fast_ab(&transport, &old_decoder);
        let extremes = image_invariance_extremes(
            old_phi.view(),
            old_decoder.view(),
            new_phi.view(),
            new_decoder.view(),
        )?;
        // Negated so a non-finite disagreement refuses the gauge instead of
        // slipping through the comparison.
        if !(extremes.max_abs <= extremes.band) {
            return Ok(());
        }

        let flat = Array1::from_iter(new_coords.iter().copied());
        self.assignment.coords[atom_idx].set_flat(flat.view());
        let atom = &mut self.atoms[atom_idx];
        let base: Arc<dyn SaeBasisEvaluator> = new_evaluator.clone();
        atom.basis_evaluator = Some(base);
        atom.basis_second_jet = Some(new_evaluator);
        // S, ∂S/∂κ and the geometry plan all move by the transport's congruence, so
        // a trial κ after this gauge rebuilds S(κ) in the new chart (#2935, #2947).
        atom.install_chart_transport(new_phi, new_jet, new_decoder, transport.view())?;
        Ok(())
    }

    pub(crate) fn atom_affine_gauge_weights(
        &self,
        atom_idx: usize,
        rho: Option<&SaeManifoldRho>,
    ) -> Result<Array1<f64>, String> {
        let n = self.n_obs();
        let mut weights = Array1::<f64>::zeros(n);
        // #1557 — reuse a single K-sized scratch row across all N rows instead of
        // allocating a fresh `Array1` per row. The row is consumed immediately
        // (only `assignments[atom_idx]` is read), so reuse is alias-free.
        let mut scratch = vec![0.0_f64; self.k_atoms()];
        for row in 0..n {
            match rho {
                Some(_) => self
                    .assignment
                    .try_assignments_row_into(row, &mut scratch)?,
                None => {
                    let a = self.assignment.try_assignments_row(row)?;
                    scratch.copy_from_slice(a.as_slice().expect("contiguous assignment row"));
                }
            };
            let assignments = &scratch;
            let mut w = assignments[atom_idx].max(0.0);
            if let Some(row_weights) = self.row_loss_weights.as_ref() {
                w *= row_weights[row].max(0.0);
            }
            weights[row] = if w.is_finite() { w } else { 0.0 };
        }
        Ok(weights)
    }

    /// #1019 stage 1 — post-fit arc-length (unit-speed) chart canonicalization
    /// for every fitted `d = 1` atom with circle or interval topology.
    ///
    /// Image-frozen and gauge-legal: each eligible atom's latent chart is
    /// replaced by the canonical representative of its `Diff(M)` orbit — the
    /// unit-speed (arc-length) chart for `d = 1` circle/interval atoms, the
    /// minimum-isometry-defect flow chart for `d = 2` torus atoms (#1019
    /// stage 2) — and the decoder is recomposed by exact least squares so the
    /// decoded image is unchanged
    /// ([`crate::chart_canonicalization`]). Atoms whose basis
    /// cannot absorb the reparameterized image within the recomposition
    /// tolerance are left untouched (honest fallback, recorded by the flag
    /// staying `false`).
    ///
    /// The whole pass is additionally gated on the penalized objective: the
    /// canonical state is kept only when the same scalar the line search
    /// minimized does not increase beyond the image-invariance tolerance. The
    /// structural basis change transports `S_ref` by congruence, so the declared
    /// function seminorm is preserved; a genuine increase means that transport
    /// went numerically wrong and the fitted state is restored verbatim.
    ///
    /// Runs automatically from `into_fitted` after the joint fit converges,
    /// before the payload / residual-gauge certificate is assembled — never
    /// a flag (magic-by-default).
    pub fn canonicalize_charts_post_fit(
        &mut self,
        target: ArrayView2<'_, f64>,
        rho: &SaeManifoldRho,
        analytic_penalties: Option<&AnalyticPenaltyRegistry>,
    ) -> Result<(), String> {
        use crate::chart_canonicalization::{CHART_RECOMPOSITION_REL_TOL, CanonicalChartTopology};

        self.assignment.validate_rho_domain(rho)?;

        // #F3 — capture the PRE-canonicalization coordinate spread per atom/axis.
        // The ARD precisions are stamped AFTER the reparameterization below (see the
        // end of this fn), MOMENT-MATCHED into the canonical chart: a coordinate
        // prior `½ α t²` whose `α` was REML-calibrated to the FIT-chart coordinate
        // spread must preserve its mass against the realized spread, so
        // `α' = α · spread_pre / spread_post`. This is exact for any linear rescale
        // `t' = c·t` (`α/c²` — e.g. the affine `d = 1` arc-length map) and is the
        // natural second-moment-matched correction for the nonlinear `d = 2` flows;
        // non-canonicalized atoms have `spread_post == spread_pre`, so the ratio is
        // 1 and `α` is unchanged. Periodic axes use the circular variance.
        let ard_pre_spread: Vec<Vec<f64>> = (0..self.k_atoms())
            .map(|k| {
                let coords = self.assignment.coords[k].as_matrix();
                let periods = self.assignment.coords[k].effective_axis_periods();
                (0..coords.ncols())
                    .map(|axis| {
                        axis_coordinate_spread(
                            coords.view(),
                            axis,
                            periods.get(axis).copied().flatten(),
                        )
                    })
                    .collect()
            })
            .collect();

        /// Which canonical-representative construction applies to an atom:
        /// arc length for `d = 1` (#1019 stage 1), the minimum-isometry-defect
        /// flow for `d = 2` torus atoms (#1019 stage 2), and the same flow
        /// against the flat reference for `d = 2` free/patch atoms (#1019
        /// free-chart arm — a contractible Euclidean patch admits a global
        /// polynomial flow basis, no hairy-ball obstruction).
        enum ChartPlan {
            UnitSpeed(CanonicalChartTopology),
            TorusFlow { period: f64 },
            PatchFlow,
            SphereFlow,
        }
        let mut eligible: Vec<(usize, ChartPlan)> = Vec::new();
        for atom_idx in 0..self.k_atoms() {
            let atom = &self.atoms[atom_idx];
            if atom.basis_evaluator.is_none()
                || atom.homotopy_eta != 1.0
                || self.assignment.coords[atom_idx].latent_dim() != atom.latent_dim()
            {
                continue;
            }
            // Same fraction-of-period convention as the latent manifold
            // wiring (`SaeAtomBasisKind::latent_manifold`): the harmonic
            // evaluators read `t` as a fraction of one period.
            let plan = match (atom.basis_kind(), atom.latent_dim()) {
                (SaeAtomBasisKind::Periodic | SaeAtomBasisKind::Torus, 1) => {
                    ChartPlan::UnitSpeed(CanonicalChartTopology::Circle { period: 1.0 })
                }
                (
                    SaeAtomBasisKind::Linear
                    | SaeAtomBasisKind::Duchon
                    | SaeAtomBasisKind::EuclideanPatch,
                    1,
                ) => ChartPlan::UnitSpeed(CanonicalChartTopology::Interval),
                // #1019 stage 2: d = 2 torus atoms pin to the
                // minimum-isometry-defect flow representative.
                (SaeAtomBasisKind::Torus, 2) => ChartPlan::TorusFlow { period: 1.0 },
                // #1019 free-chart arm: d = 2 free/patch (Euclidean-patch)
                // atoms admit a global polynomial flow basis (contractible —
                // no hairy ball), so they pin to the flat uniform-speed
                // minimum-anisotropy-defect representative.
                (
                    SaeAtomBasisKind::Linear
                    | SaeAtomBasisKind::Duchon
                    | SaeAtomBasisKind::EuclideanPatch,
                    2,
                ) => ChartPlan::PatchFlow,
                // #1019 sphere arm: d = 2 sphere atoms pin to the
                // minimum-isometry-defect conformal-boost flow against the
                // round-sphere reference. The pin is scoped to data away from
                // the poles (the `1/cos lat` boost singularity — the residue of
                // the hairy-ball obstruction); an at-pole chart is honestly
                // refused by the reparameterization (Ok(false) → left as
                // fitted) rather than pinned with a near-singular flow.
                (SaeAtomBasisKind::Sphere, 2) => ChartPlan::SphereFlow,
                // d = 1 never matches Sphere; Precomputed bases carry no
                // evaluator semantics to re-express the image in.
                _ => continue,
            };
            eligible.push((atom_idx, plan));
        }

        // #1019 sphere arm: d = 2 sphere atoms are now first-class flow-pinned
        // above (ChartPlan::SphereFlow → the round-sphere conformal-boost flow),
        // so the isometry defect is the objective the pin descends rather than a
        // read-only side log. Data inside the pole-band guard (the `1/cos lat`
        // boost singularity — the scoped residue of the hairy-ball obstruction)
        // is honestly refused by the reparameterization and left as fitted.

        // #1227 — canonicalize charts FIRST, then compute every
        // chart-dependent diagnostic (Θ, LOAO ΔEV, hybrid split). The chart
        // canonicalization below is a (generally nonlinear) reparameterization
        // of each eligible atom's latent coordinate: a straight line `b0 + (t −
        // t̄) b1` fit in the OLD coordinate `t` is NOT a straight line in the
        // canonical coordinate `u`. The hybrid split stores exactly such an
        // `AtomLinearImage` and later evaluates it in the CURRENT coordinate, so
        // computing the split before canonicalization records the linear image
        // in a coordinate system that is about to be replaced. Run the
        // reparameterization here, then the diagnostics, so every stored
        // chart-dependent quantity is expressed in the canonical coordinate.
        if !eligible.is_empty() {
            let snapshot = self.snapshot_mutable_state();
            let pre_total = self.penalized_objective_total(target, rho, analytic_penalties, 1.0)?;

            let mut any_changed = false;
            for (atom_idx, plan) in &eligible {
                let outcome = match plan {
                    ChartPlan::UnitSpeed(topology) => {
                        self.canonicalize_atom_unit_speed_chart(*atom_idx, topology)
                    }
                    ChartPlan::TorusFlow { period } => {
                        self.canonicalize_atom_torus_flow_chart(*atom_idx, *period)
                    }
                    ChartPlan::PatchFlow => self.canonicalize_atom_patch_flow_chart(*atom_idx),
                    ChartPlan::SphereFlow => self.canonicalize_atom_sphere_flow_chart(*atom_idx),
                };
                match outcome {
                    Ok(changed) => any_changed |= changed,
                    Err(err) => {
                        self.restore_mutable_state(&snapshot)?;
                        return Err(err);
                    }
                }
            }
            if any_changed {
                // Keep the canonical state only when the optimized scalar is
                // preserved within the image-invariance tolerance (the data fit
                // moved by at most the certified recomposition residual; the
                // intrinsic penalty is reparameterization-invariant, transported
                // exactly).
                let canonical_total =
                    self.penalized_objective_total(target, rho, analytic_penalties, 1.0);
                let keep = match canonical_total {
                    Ok(total) => {
                        total.is_finite()
                            && total
                                <= pre_total + CHART_RECOMPOSITION_REL_TOL * (1.0 + pre_total.abs())
                    }
                    Err(_) => false,
                };
                if !keep {
                    self.restore_mutable_state(&snapshot)?;
                }
            }
        }

        // #1026 EV-vs-Θ measurement: log each d = 1 atom's fitted TURNING
        // `Θ = ∫κ ds` (integrated curvature of its decoded curve). A linear SAE
        // shatters a curved feature of turning Θ into `N(ε) ≈ Θ/(2√(2ε))` rank-1
        // atoms at relative error ε, so the curved win is concentrated on high-Θ
        // features and vanishes as Θ → 0. Pairing this with the atom's EV
        // contribution (held-out reconstruction) is the discriminating
        // hybrid-vs-shatter signal: a Θ ≈ 0 atom that still earns EV is a linear
        // direction wearing a curved basis; a high-Θ atom earning EV is a genuine
        // curved family. Pure read-only diagnostic, never mutates the atom.
        //
        // The held-out EV half of the pair is the per-atom leave-one-atom-out
        // (LOAO) explained-variance drop `ΔEV_k` (see
        // [`Self::per_atom_loao_explained_variance`]): the EV lost when atom `k`
        // is withheld from the assembled reconstruction. Logging `(Θ, ΔEV)`
        // together per d = 1 atom is the discriminating EV-vs-Θ signal — a
        // Θ ≈ 0 atom earning a large ΔEV is a linear-tail direction, a high-Θ
        // atom earning a large ΔEV is a genuine curved family.
        let loao_ev = self
            .per_atom_loao_explained_variance(target, rho)
            .unwrap_or_else(|err| {
                log::debug!("[#1026] per-atom LOAO EV unavailable: {err}");
                vec![None; self.k_atoms()]
            });
        for atom_idx in 0..self.k_atoms() {
            let atom = &self.atoms[atom_idx];
            if atom.latent_dim() != 1
                || atom.homotopy_eta != 1.0
                || self.assignment.coords[atom_idx].latent_dim() != atom.latent_dim()
            {
                continue;
            }
            let Some(evaluator) = atom.basis_evaluator.as_ref().cloned() else {
                continue;
            };
            let coords = self.assignment.coords[atom_idx].as_matrix();
            let row_coords = coords.column(0);
            let dev = loao_ev
                .get(atom_idx)
                .copied()
                .flatten()
                .map_or_else(|| "unavailable".to_string(), |d| format!("{d:.6e}"));
            match crate::chart_canonicalization::d1_atom_fitted_turning(
                evaluator.as_ref(),
                atom.decoder_coefficients().view(),
                row_coords,
            ) {
                Ok(Some(theta)) => log::debug!(
                    "[#1026] atom '{}' fitted turning Θ = {theta:.6e} rad, \
                     training LOAO ΔEV = {dev} \
                     (∫κ ds; 0 = linear-tail direction, 2π = full curved loop; \
                     Θ≈0 + large ΔEV = linear direction, high-Θ + large ΔEV = \
                     genuine curved family — the hybrid-vs-shatter signal)",
                    atom.name
                ),
                Ok(None) => log::debug!(
                    "[#1026] atom '{}' fitted turning unavailable, training LOAO ΔEV = {dev} \
                     (no analytic second jet or degenerate curve)",
                    atom.name
                ),
                Err(err) => {
                    log::debug!("[#1026] atom '{}' fitted turning errored: {err}", atom.name)
                }
            }
        }

        // #1026 — make the curved-vs-linear split LOAD-BEARING. The Θ log above
        // is the read-only diagnostic; here we adjudicate, per eligible d = 1
        // atom, the fitted curved image against its straight (linear
        // special-case) sub-model on the common rank-aware quasi-Laplace score
        // scale and record the verdict. This is closed-form per atom (the
        // collapsed linear lane — exact penalized LS through the fitted decoded
        // points), so it does NOT re-enter the broken euclidean outer fit path
        // (#1051): no continuation spine, no joint Hessian. The dictionary now
        // honestly reports which atoms earn their curvature and which collapse to
        // the linear tail.
        match self.compute_hybrid_split_report(rho, Some(target)) {
            Ok(report) => {
                if let Some(report) = &report {
                    log::debug!(
                        "[#1026] hybrid split: {} curved / {} linear atoms (Σ NLE = {:.6e})",
                        report.selection.curved_atom_count,
                        report.selection.linear_atom_count(),
                        report.selection.total_negative_log_evidence,
                    );
                }
                self.hybrid_split_report = report;
            }
            Err(err) => {
                log::debug!("[#1026] hybrid split report unavailable: {err}");
                self.hybrid_split_report = None;
            }
        }

        // #F3 — stamp the MOMENT-MATCHED ARD precisions from the TERMINAL rho, now
        // that the reparameterization above has settled the canonical chart the
        // encode uses (see the pre-spread capture at the top of this fn).
        // `α_a = exp(log_ard[k][a])` is the REML precision in the FIT chart;
        // `α'_a = α_a · spread_pre / spread_post` re-expresses it against the
        // canonical chart's realized coordinate spread. Uses the identical
        // exact exponential map as the fit's `ArdAxisPrior`; an atom with no
        // fitted coordinate prior (`rho.log_ard[k]` empty) is left `None`
        // (prior-free encode, unchanged). A degenerate/non-finite spread on either
        // side leaves that axis' `α` untransformed. A malformed rho is rejected
        // by the structural precision-table certificate before finalization.
        let ard_precisions = self.validated_ard_precisions(rho)?;
        for atom_idx in 0..self.k_atoms() {
            let log_ard = &rho.log_ard[atom_idx];
            self.atoms[atom_idx].ard_precisions = if log_ard.is_empty() {
                None
            } else {
                let coords = self.assignment.coords[atom_idx].as_matrix();
                let periods = self.assignment.coords[atom_idx].effective_axis_periods();
                let pre = &ard_pre_spread[atom_idx];
                let stamped: Array1<f64> = (0..log_ard.len())
                    .map(|axis| {
                        let alpha = ard_precisions[atom_idx][axis];
                        let sp_pre = pre.get(axis).copied().unwrap_or(f64::NAN);
                        let sp_post = axis_coordinate_spread(
                            coords.view(),
                            axis,
                            periods.get(axis).copied().flatten(),
                        );
                        if sp_pre.is_finite()
                            && sp_post.is_finite()
                            && sp_pre > 0.0
                            && sp_post > 0.0
                            && (alpha * sp_pre / sp_post).is_finite()
                        {
                            alpha * sp_pre / sp_post
                        } else {
                            alpha
                        }
                    })
                    .collect();
                Some(stamped)
            };
        }

        Ok(())
    }

    /// Apply the arc-length reparameterization to one eligible `d = 1` atom.
    /// Returns `Ok(true)` when the atom was canonicalized, `Ok(false)` on an
    /// honest skip (degenerate chart, basis not closed under the
    /// reparameterization, or per-row image drift above tolerance).
    pub(crate) fn canonicalize_atom_unit_speed_chart(
        &mut self,
        atom_idx: usize,
        topology: &crate::chart_canonicalization::CanonicalChartTopology,
    ) -> Result<bool, String> {
        let Some(chart) = self.prepare_atom_unit_speed_chart(atom_idx, topology)? else {
            return Ok(false);
        };
        self.commit_atom_unit_speed_chart(atom_idx, chart)?;
        Ok(true)
    }

    /// The read-only half of [`Self::canonicalize_atom_unit_speed_chart`]: the
    /// arc-length retraction of one atom and both image-invariance gates. It reads
    /// only that atom's decoder, basis and coordinates, so
    /// [`Self::retract_unit_speed_charts_in_loop`] prepares atoms concurrently.
    /// `Ok(None)` is an honest skip.
    fn prepare_atom_unit_speed_chart(
        &self,
        atom_idx: usize,
        topology: &crate::chart_canonicalization::CanonicalChartTopology,
    ) -> Result<Option<PreparedUnitSpeedChart>, String> {
        use crate::chart_canonicalization::unit_speed_retraction;
        let n = self.n_obs();
        if n == 0 {
            return Ok(None);
        }
        let Some(evaluator) = self.atoms[atom_idx].basis_evaluator.as_ref().cloned() else {
            return Ok(None);
        };
        let coords = self.assignment.coords[atom_idx].as_matrix();
        let row_coords = coords.column(0).to_owned();
        let Some(repar) = unit_speed_retraction(
            evaluator.as_ref(),
            self.atoms[atom_idx].decoder_coefficients().view(),
            row_coords.view(),
            topology,
        )?
        else {
            return Ok(None);
        };

        // Per-row basis/jet at the canonical coordinates.
        let mut new_coords = Array2::<f64>::zeros((n, 1));
        for row in 0..n {
            new_coords[[row, 0]] = repar.new_row_coords[row];
        }
        let (new_phi, new_jet) = if self.atoms[atom_idx].homotopy_eta == 1.0 {
            evaluator.evaluate(new_coords.view())?
        } else {
            let evaluated =
                evaluator.evaluate_phi_eta(new_coords.view(), self.atoms[atom_idx].homotopy_eta)?;
            (evaluated.phi, evaluated.jet)
        };
        if new_phi.dim() != self.atoms[atom_idx].basis_values.dim()
            || new_jet.dim() != self.atoms[atom_idx].basis_jacobian.dim()
        {
            return Err(format!(
                "SaeManifoldTerm::canonicalize_atom_unit_speed_chart: canonical basis {:?} / jet {:?} must match the fitted shapes {:?} / {:?}",
                new_phi.dim(),
                new_jet.dim(),
                self.atoms[atom_idx].basis_values.dim(),
                self.atoms[atom_idx].basis_jacobian.dim()
            ));
        }

        // Per-row image-invariance gate: the grid gate certified the curve at
        // the audit nodes; this certifies it at the coordinates the fit
        // actually sits on. Same honest-fallback contract.
        let extremes = image_invariance_extremes(
            self.atoms[atom_idx].basis_values.view(),
            self.atoms[atom_idx].decoder_coefficients().view(),
            new_phi.view(),
            repar.new_decoder.view(),
        )?;
        if !extremes.image_scale.is_finite() || !(extremes.max_abs <= extremes.band) {
            return Ok(None);
        }
        Ok(Some(PreparedUnitSpeedChart {
            new_coords,
            new_phi,
            new_jet,
            new_decoder: repar.new_decoder,
            decoder_transport: repar.decoder_transport,
        }))
    }

    /// The commit half of [`Self::canonicalize_atom_unit_speed_chart`]: canonical
    /// coordinates, basis, decoder, and the congruence-transported smoothness Gram
    /// (`B̃ᵀ S̃ B̃ = Bᵀ S B`, same as the affine gauge pass).
    fn commit_atom_unit_speed_chart(
        &mut self,
        atom_idx: usize,
        chart: PreparedUnitSpeedChart,
    ) -> Result<(), String> {
        let old_smooth_penalty = self.atoms[atom_idx].smooth_penalty().clone();
        let transported_kappa_derivative = self.atoms[atom_idx]
            .smooth_penalty_kappa_derivative()?
            .map(|derivative| {
                transport_smooth_penalty_for_decoder(chart.decoder_transport.view(), derivative.view())
            })
            .transpose()?;
        let flat = Array1::from_iter(chart.new_coords.iter().copied());
        self.assignment.coords[atom_idx].set_flat(flat.view());
        let atom = &mut self.atoms[atom_idx];
        let transported_penalty = transport_smooth_penalty_for_decoder(
            chart.decoder_transport.view(),
            old_smooth_penalty.view(),
        )?;
        atom.install_reparameterized_basis(
            chart.new_phi,
            chart.new_jet,
            chart.new_decoder,
            transported_penalty,
            transported_kappa_derivative,
        )?;
        atom.chart_canonicalized = true;
        Ok(())
    }
}

/// One atom's arc-length retraction, prepared against that atom's state and not
/// yet committed. See [`SaeManifoldTerm::canonicalize_atom_unit_speed_chart`].
struct PreparedUnitSpeedChart {
    /// Canonical per-row coordinates, `(n, 1)`.
    new_coords: Array2<f64>,
    /// The basis and its jet at `new_coords`.
    new_phi: Array2<f64>,
    new_jet: ndarray::Array3<f64>,
    /// The recomposed decoder `B̃ = T·B`.
    new_decoder: Array2<f64>,
    /// The basis transport `T`.
    decoder_transport: Array2<f64>,
}

/// What a canonicalization's per-row image-invariance gate reads over the two
/// images `Φ_old B_old` and `Φ_new B_new`, and the band it judges them by.
///
/// #2283 — folded one row at a time with `p`-length scratch rows per rayon worker,
/// never as the two `n × p` images. At the #2283 cell (96 000 rows, `p = 2048`) each
/// image is 1.47 GiB, and the in-loop unit-speed retraction held two per atom per batch
/// slot on every accepted inner iteration. Every field is a maximum, so the folding
/// order cannot change them; only the rounding of the individual products can differ
/// from a blocked matrix product.
struct ImageInvarianceExtremes {
    /// `maxᵢⱼ max(|Φ_old B_old|ᵢⱼ, |Φ_new B_new|ᵢⱼ)`: the scale the images are read at.
    image_scale: f64,
    /// `maxᵢⱼ |Φ_old B_old − Φ_new B_new|ᵢⱼ`: the disagreement itself.
    max_abs: f64,
    /// The largest disagreement a canonicalization that IS an exact
    /// reparameterization can leave. `Φ_old·B_old = Φ_new·(T·B_old)` exactly
    /// whenever the new chart spans the old one, so what separates the two
    /// images in binary64 is read off the operands rather than chosen:
    ///
    /// * each image entry is an inner product over the chart's basis columns,
    ///   within `γ_width·Σ_b|φ·b|` of the exact one (Higham, *ASNA* 2nd ed.,
    ///   §3.1). The fold carries the largest such `Σ_b|φ·b|` over entries,
    ///   summed across the two images, so the two inner products are charged
    ///   together at the widest of the two bases;
    /// * `B_new = T·B_old` carries the transport solve. That solve keeps
    ///   exactly the singular directions above `design_rank_cutoff`, a relative
    ///   resolution of `max(rows, width)·ε`, and a relative perturbation of the
    ///   transport is a relative perturbation of the image it produces, so it
    ///   enters at `max(rows, width)·ε·image_scale`.
    ///
    /// A gauge change that is NOT an exact reparameterization moves the image
    /// by a relative `O(1)`, which no rounding band covers. This is the single
    /// rule every image-invariance gate in this file reads; it replaces a fixed
    /// relative allowance, which is wrong in both directions as the basis width
    /// and the row count move.
    band: f64,
}

fn image_invariance_extremes(
    old_phi: ArrayView2<'_, f64>,
    old_decoder: ArrayView2<'_, f64>,
    new_phi: ArrayView2<'_, f64>,
    new_decoder: ArrayView2<'_, f64>,
) -> Result<ImageInvarianceExtremes, String> {
    use rayon::prelude::*;
    let (rows, old_width) = old_phi.dim();
    let (new_rows, new_width) = new_phi.dim();
    let p = old_decoder.ncols();
    if new_rows != rows
        || old_decoder.nrows() != old_width
        || new_decoder.nrows() != new_width
        || new_decoder.ncols() != p
    {
        return Err(format!(
            "image-invariance gate: old image {:?}·{:?} and new image {:?}·{:?} do not describe \
             the same rows and output width",
            old_phi.dim(),
            old_decoder.dim(),
            new_phi.dim(),
            new_decoder.dim()
        ));
    }
    let old_decoder = old_decoder.as_standard_layout();
    let old_decoder = old_decoder
        .as_slice()
        .expect("a standard-layout array is contiguous");
    let new_decoder = new_decoder.as_standard_layout();
    let new_decoder = new_decoder
        .as_slice()
        .expect("a standard-layout array is contiguous");
    // `(image_scale, max_abs, Σ_b|φ·b| over both images)` per row; the third
    // slot is the magnitude sum the two inner products accumulate, which bands
    // their rounding and cannot be recovered at the gate because the images are
    // never materialized.
    let (image_scale, max_abs, term_magnitude) = (0..rows)
        .into_par_iter()
        .map_init(
            || (vec![0.0_f64; p], vec![0.0_f64; p], vec![0.0_f64; p]),
            |(old_image, new_image, terms), row| {
                old_image.fill(0.0);
                new_image.fill(0.0);
                terms.fill(0.0);
                for basis in 0..old_width {
                    let phi = old_phi[[row, basis]];
                    for ((slot, term), &coefficient) in old_image
                        .iter_mut()
                        .zip(terms.iter_mut())
                        .zip(&old_decoder[basis * p..(basis + 1) * p])
                    {
                        *slot += phi * coefficient;
                        *term += (phi * coefficient).abs();
                    }
                }
                for basis in 0..new_width {
                    let phi = new_phi[[row, basis]];
                    for ((slot, term), &coefficient) in new_image
                        .iter_mut()
                        .zip(terms.iter_mut())
                        .zip(&new_decoder[basis * p..(basis + 1) * p])
                    {
                        *slot += phi * coefficient;
                        *term += (phi * coefficient).abs();
                    }
                }
                let mut fit_scale = 0.0_f64;
                let mut max_abs = 0.0_f64;
                let mut term_magnitude = 0.0_f64;
                for ((&a, &b), &term) in old_image.iter().zip(new_image.iter()).zip(terms.iter()) {
                    fit_scale = fit_scale.max(a.abs()).max(b.abs());
                    max_abs = max_abs.max((a - b).abs());
                    term_magnitude = term_magnitude.max(term);
                }
                (fit_scale, max_abs, term_magnitude)
            },
        )
        .reduce(
            || (0.0_f64, 0.0_f64, 0.0_f64),
            |(scale_a, drift_a, terms_a), (scale_b, drift_b, terms_b)| {
                (
                    scale_a.max(scale_b),
                    drift_a.max(drift_b),
                    terms_a.max(terms_b),
                )
            },
        );
    let width = old_width.max(new_width);
    let band = gam_linalg::roundoff::accumulation_band(width, term_magnitude)
        + rows.max(width) as f64 * f64::EPSILON * image_scale;
    Ok(ImageInvarianceExtremes {
        image_scale,
        max_abs,
        band,
    })
}

impl SaeManifoldTerm {
    /// #2022 — the `d = 1` arc-length canonical-chart topology for one atom, or
    /// `None` when the atom has no unit-speed chart (no evaluator, an active
    /// curvature homotopy, a coord/atom latent-dim mismatch, or `d ≠ 1`). Same
    /// selection as `canonicalize_charts_post_fit`'s `ChartPlan::UnitSpeed` arm.
    pub(crate) fn d1_unit_speed_topology(
        &self,
        atom_idx: usize,
    ) -> Option<crate::chart_canonicalization::CanonicalChartTopology> {
        use crate::chart_canonicalization::CanonicalChartTopology;
        let atom = &self.atoms[atom_idx];
        if atom.basis_evaluator.is_none()
            || atom.homotopy_eta != 1.0
            || self.assignment.coords[atom_idx].latent_dim() != atom.latent_dim()
        {
            return None;
        }
        match (atom.basis_kind(), atom.latent_dim()) {
            (SaeAtomBasisKind::Periodic | SaeAtomBasisKind::Torus, 1) => {
                Some(CanonicalChartTopology::Circle { period: 1.0 })
            }
            (
                SaeAtomBasisKind::Linear
                | SaeAtomBasisKind::Duchon
                | SaeAtomBasisKind::EuclideanPatch,
                1,
            ) => Some(CanonicalChartTopology::Interval),
            _ => None,
        }
    }

    /// #2022 — enforce unit-speed charts IN-LOOP: at a chart-refresh boundary,
    /// re-gauge every `d = 1` atom to its arc-length representative via the exact,
    /// image-frozen retraction
    /// ([`crate::chart_canonicalization::unit_speed_retraction`], applied through
    /// [`Self::canonicalize_atom_unit_speed_chart`]). Image-frozen ⇒ the data-fit
    /// and intrinsic-smoothness objective are untouched; the ARD coordinate prior
    /// re-evaluates at the canonical chart (the term that pins the residual gauge to
    /// `t → ±t + c`). MUST NOT be called inside a line search — it changes the ARD
    /// objective term, which would break Armijo bookkeeping. Runs post-acceptance at
    /// the same cadence as [`Self::enforce_active_mass_guard`] /
    /// [`Self::enforce_decoder_norm_guard`]. Returns the number of atoms re-gauged.
    ///
    /// #2731 — each atom's retraction reads only that atom's decoder, basis and
    /// coordinates, so the retractions are prepared on the rayon pool one batch of
    /// the pool width at a time and committed serially in atom order. The committed
    /// state is bit-identical to the one-atom-at-a-time loop, the first failing
    /// atom's error is the one returned, and at most one batch of prepared charts is
    /// held at once. Job 510613 read `hook_retract=1.29–1.30 s` of a 2.98–3.21 s
    /// inner iteration at `p = 2048, charts = 32`, at 1.6 cores.
    pub(crate) fn retract_unit_speed_charts_in_loop(&mut self) -> Result<usize, String> {
        use crate::chart_canonicalization::CanonicalChartTopology;
        use rayon::prelude::*;
        let eligible: Vec<(usize, CanonicalChartTopology)> = (0..self.atoms.len())
            .filter_map(|atom_idx| {
                self.d1_unit_speed_topology(atom_idx)
                    .map(|topology| (atom_idx, topology))
            })
            .collect();
        let pool_threads = rayon::current_num_threads().max(1);
        let mut retracted = 0usize;
        for batch in eligible.chunks(pool_threads) {
            let term: &Self = self;
            let charts: Vec<Result<Option<PreparedUnitSpeedChart>, String>> = batch
                .par_iter()
                .map(|(atom_idx, topology)| {
                    term.prepare_atom_unit_speed_chart(*atom_idx, topology)
                })
                .collect();
            for ((atom_idx, _), chart) in batch.iter().zip(charts) {
                if let Some(chart) = chart? {
                    self.commit_atom_unit_speed_chart(*atom_idx, chart)?;
                    retracted += 1;
                }
            }
        }
        Ok(retracted)
    }

    /// Apply the minimum-isometry-defect flow reparameterization (#1019
    /// stage 2) to one eligible `d = 2` torus atom. Returns `Ok(true)` when
    /// the atom was canonicalized, `Ok(false)` on an honest skip (degenerate
    /// or already-canonical chart, only folded/non-improving flow candidates,
    /// basis not closed under the reparameterization, or per-row image drift
    /// above tolerance).
    pub(crate) fn canonicalize_atom_torus_flow_chart(
        &mut self,
        atom_idx: usize,
        period: f64,
    ) -> Result<bool, String> {
        use crate::chart_canonicalization::torus_isometry_flow_reparameterization;
        let n = self.n_obs();
        if n == 0 {
            return Ok(false);
        }
        let Some(evaluator) = self.atoms[atom_idx].basis_evaluator.as_ref().cloned() else {
            return Ok(false);
        };
        let coords = self.assignment.coords[atom_idx].as_matrix();
        let Some(repar) = torus_isometry_flow_reparameterization(
            evaluator.as_ref(),
            self.atoms[atom_idx].decoder_coefficients().view(),
            coords.view(),
            period,
        )?
        else {
            return Ok(false);
        };

        // Per-row basis/jet at the canonical coordinates (eligibility pins
        // `homotopy_eta == 1.0`, so the plain evaluate IS the dialed path).
        let new_coords = repar.new_row_coords.clone();
        let (new_phi, new_jet) = evaluator.evaluate(new_coords.view())?;
        if new_phi.dim() != self.atoms[atom_idx].basis_values.dim()
            || new_jet.dim() != self.atoms[atom_idx].basis_jacobian.dim()
        {
            return Err(format!(
                "SaeManifoldTerm::canonicalize_atom_torus_flow_chart: canonical basis {:?} / jet {:?} must match the fitted shapes {:?} / {:?}",
                new_phi.dim(),
                new_jet.dim(),
                self.atoms[atom_idx].basis_values.dim(),
                self.atoms[atom_idx].basis_jacobian.dim()
            ));
        }

        // Per-row image-invariance gate: the audit grid certified the image
        // at the transport nodes; this certifies it at the coordinates the
        // fit actually sits on. Same honest-fallback contract as d = 1.
        let extremes = image_invariance_extremes(
            self.atoms[atom_idx].basis_values.view(),
            self.atoms[atom_idx].decoder_coefficients().view(),
            new_phi.view(),
            repar.new_decoder.view(),
        )?;
        if !extremes.image_scale.is_finite() || !(extremes.max_abs <= extremes.band) {
            return Ok(false);
        }

        // Commit: canonical coordinates, basis, decoder, and the congruence-
        // transported smoothness Gram (`B̃ᵀ S̃ B̃ = Bᵀ S B`, same as the affine
        // gauge pass and the d = 1 path).
        let old_smooth_penalty = self.atoms[atom_idx].smooth_penalty().clone();
        let transported_kappa_derivative = self.atoms[atom_idx]
            .smooth_penalty_kappa_derivative()?
            .map(|derivative| {
                transport_smooth_penalty_for_decoder(repar.decoder_transport.view(), derivative.view())
            })
            .transpose()?;
        let flat = Array1::from_iter(new_coords.iter().copied());
        self.assignment.coords[atom_idx].set_flat(flat.view());
        let atom = &mut self.atoms[atom_idx];
        let transported_penalty = transport_smooth_penalty_for_decoder(
            repar.decoder_transport.view(),
            old_smooth_penalty.view(),
        )?;
        atom.install_reparameterized_basis(
            new_phi,
            new_jet,
            repar.new_decoder,
            transported_penalty,
            transported_kappa_derivative,
        )?;
        atom.chart_canonicalized = true;
        Ok(true)
    }

    /// Apply the minimum-isometry-defect flow reparameterization against the
    /// flat reference (#1019 free-chart arm) to one eligible `d = 2` free/patch
    /// (Euclidean-patch) atom. Returns `Ok(true)` when the atom was
    /// canonicalized, `Ok(false)` on an honest skip (degenerate or
    /// already-canonical chart, only folded/non-improving flow candidates,
    /// basis not closed under the reparameterization, or per-row image drift
    /// above tolerance).
    pub(crate) fn canonicalize_atom_patch_flow_chart(
        &mut self,
        atom_idx: usize,
    ) -> Result<bool, String> {
        use crate::chart_canonicalization::patch_isometry_flow_reparameterization;
        let n = self.n_obs();
        if n == 0 {
            return Ok(false);
        }
        let Some(evaluator) = self.atoms[atom_idx].basis_evaluator.as_ref().cloned() else {
            return Ok(false);
        };
        let coords = self.assignment.coords[atom_idx].as_matrix();
        let Some(repar) = patch_isometry_flow_reparameterization(
            evaluator.as_ref(),
            self.atoms[atom_idx].decoder_coefficients().view(),
            coords.view(),
        )?
        else {
            return Ok(false);
        };

        // Per-row basis/jet at the canonical coordinates (eligibility pins
        // `homotopy_eta == 1.0`, so the plain evaluate IS the dialed path).
        let new_coords = repar.new_row_coords.clone();
        let (new_phi, new_jet) = evaluator.evaluate(new_coords.view())?;
        if new_phi.dim() != self.atoms[atom_idx].basis_values.dim()
            || new_jet.dim() != self.atoms[atom_idx].basis_jacobian.dim()
        {
            return Err(format!(
                "SaeManifoldTerm::canonicalize_atom_patch_flow_chart: canonical basis {:?} / jet {:?} must match the fitted shapes {:?} / {:?}",
                new_phi.dim(),
                new_jet.dim(),
                self.atoms[atom_idx].basis_values.dim(),
                self.atoms[atom_idx].basis_jacobian.dim()
            ));
        }

        // Per-row image-invariance gate: the audit grid certified the image at
        // the transport nodes; this certifies it at the coordinates the fit
        // actually sits on. Same honest-fallback contract as the torus path.
        let extremes = image_invariance_extremes(
            self.atoms[atom_idx].basis_values.view(),
            self.atoms[atom_idx].decoder_coefficients().view(),
            new_phi.view(),
            repar.new_decoder.view(),
        )?;
        if !extremes.image_scale.is_finite() || !(extremes.max_abs <= extremes.band) {
            return Ok(false);
        }

        // Commit: canonical coordinates, basis, decoder, and the congruence-
        // transported smoothness Gram (`B̃ᵀ S̃ B̃ = Bᵀ S B`, same as every other
        // canonicalization path).
        let old_smooth_penalty = self.atoms[atom_idx].smooth_penalty().clone();
        let transported_kappa_derivative = self.atoms[atom_idx]
            .smooth_penalty_kappa_derivative()?
            .map(|derivative| {
                transport_smooth_penalty_for_decoder(repar.decoder_transport.view(), derivative.view())
            })
            .transpose()?;
        let flat = Array1::from_iter(new_coords.iter().copied());
        self.assignment.coords[atom_idx].set_flat(flat.view());
        let atom = &mut self.atoms[atom_idx];
        let transported_penalty = transport_smooth_penalty_for_decoder(
            repar.decoder_transport.view(),
            old_smooth_penalty.view(),
        )?;
        atom.install_reparameterized_basis(
            new_phi,
            new_jet,
            repar.new_decoder,
            transported_penalty,
            transported_kappa_derivative,
        )?;
        atom.chart_canonicalized = true;
        Ok(true)
    }

    /// Apply the minimum-isometry-defect conformal-boost flow reparameterization
    /// against the round-sphere reference (#1019 sphere arm) to one eligible
    /// `d = 2` sphere (`S²`) atom. Returns `Ok(true)` when the atom was
    /// canonicalized, `Ok(false)` on an honest skip (degenerate or
    /// already-canonical chart, data inside the pole-band guard, only
    /// folded/non-improving flow candidates, basis not closed under the
    /// reparameterization, or per-row image drift above tolerance).
    pub(crate) fn canonicalize_atom_sphere_flow_chart(
        &mut self,
        atom_idx: usize,
    ) -> Result<bool, String> {
        use crate::chart_canonicalization::sphere_isometry_flow_reparameterization;
        let n = self.n_obs();
        if n == 0 {
            return Ok(false);
        }
        let Some(evaluator) = self.atoms[atom_idx].basis_evaluator.as_ref().cloned() else {
            return Ok(false);
        };
        let coords = self.assignment.coords[atom_idx].as_matrix();
        let Some(repar) = sphere_isometry_flow_reparameterization(
            evaluator.as_ref(),
            self.atoms[atom_idx].decoder_coefficients().view(),
            coords.view(),
        )?
        else {
            return Ok(false);
        };

        // Per-row basis/jet at the canonical coordinates (eligibility pins
        // `homotopy_eta == 1.0`, so the plain evaluate IS the dialed path).
        let new_coords = repar.new_row_coords.clone();
        let (new_phi, new_jet) = evaluator.evaluate(new_coords.view())?;
        if new_phi.dim() != self.atoms[atom_idx].basis_values.dim()
            || new_jet.dim() != self.atoms[atom_idx].basis_jacobian.dim()
        {
            return Err(format!(
                "SaeManifoldTerm::canonicalize_atom_sphere_flow_chart: canonical basis {:?} / jet {:?} must match the fitted shapes {:?} / {:?}",
                new_phi.dim(),
                new_jet.dim(),
                self.atoms[atom_idx].basis_values.dim(),
                self.atoms[atom_idx].basis_jacobian.dim()
            ));
        }

        // Per-row image-invariance gate: the audit grid certified the image at
        // the transport nodes; this certifies it at the coordinates the fit
        // actually sits on. Same honest-fallback contract as the torus path.
        let extremes = image_invariance_extremes(
            self.atoms[atom_idx].basis_values.view(),
            self.atoms[atom_idx].decoder_coefficients().view(),
            new_phi.view(),
            repar.new_decoder.view(),
        )?;
        if !extremes.image_scale.is_finite() || !(extremes.max_abs <= extremes.band) {
            return Ok(false);
        }

        // Commit: canonical coordinates, basis, decoder, and the congruence-
        // transported smoothness Gram (`B̃ᵀ S̃ B̃ = Bᵀ S B`, same as every other
        // canonicalization path).
        let old_smooth_penalty = self.atoms[atom_idx].smooth_penalty().clone();
        let transported_kappa_derivative = self.atoms[atom_idx]
            .smooth_penalty_kappa_derivative()?
            .map(|derivative| {
                transport_smooth_penalty_for_decoder(repar.decoder_transport.view(), derivative.view())
            })
            .transpose()?;
        let flat = Array1::from_iter(new_coords.iter().copied());
        self.assignment.coords[atom_idx].set_flat(flat.view());
        let atom = &mut self.atoms[atom_idx];
        let transported_penalty = transport_smooth_penalty_for_decoder(
            repar.decoder_transport.view(),
            old_smooth_penalty.view(),
        )?;
        atom.install_reparameterized_basis(
            new_phi,
            new_jet,
            repar.new_decoder,
            transported_penalty,
            transported_kappa_derivative,
        )?;
        atom.chart_canonicalized = true;
        Ok(true)
    }

    /// The iterate scale `1 + ‖(logits, coords, decoder)‖` used to make the
    /// inner KKT gradient and Newton-step tolerances relative. This is the
    /// SINGLE source of truth for that scale: `penalized_quasi_laplace_criterion`'s convergence
    /// gate and `run_joint_fit_arrow_schur`'s non-descent stationarity gate
    /// must agree on it, or a point one of them calls converged is mid-flight
    /// to the other (the objective↔gradient desync class).
    pub(crate) fn inner_iterate_scale(&self) -> f64 {
        let mut iterate_norm_sq = 0.0_f64;
        for &v in self.assignment.logits.iter() {
            iterate_norm_sq += v * v;
        }
        for coords in &self.assignment.coords {
            let matrix = coords.as_matrix();
            for &v in matrix.iter() {
                iterate_norm_sq += v * v;
            }
        }
        for atom in &self.atoms {
            for &v in atom.decoder_coefficients().iter() {
                iterate_norm_sq += v * v;
            }
        }
        1.0 + iterate_norm_sq.sqrt()
    }

    /// Intensive companion to [`Self::inner_iterate_scale`] for a
    /// componentwise, curvature-scaled KKT certificate.
    ///
    /// A decoder gradient component and its curvature are both sums over rows;
    /// their ratio is therefore a displacement in decoder-parameter space, not
    /// a gradient-space quantity. Comparing the largest such displacement with
    /// `1 + max |parameter|` keeps the two sides in the same units and removes
    /// row-count, atom-count, and basis-scale extensivity. Non-finite installed
    /// state is a typed refusal, never an infinite bound that certifies
    /// everything.
    pub(crate) fn inner_iterate_max(&self) -> Result<f64, SaeInnerKktScaleError> {
        let mut max_abs = 0.0_f64;
        for (component, &value) in self.assignment.logits.iter().enumerate() {
            if !value.is_finite() {
                return Err(SaeInnerKktScaleError::NonFiniteIterate {
                    family: "assignment-logit",
                    group: 0,
                    component,
                    value,
                });
            }
            max_abs = max_abs.max(value.abs());
        }
        for (atom, coords) in self.assignment.coords.iter().enumerate() {
            let matrix = coords.as_matrix();
            for (component, &value) in matrix.iter().enumerate() {
                if !value.is_finite() {
                    return Err(SaeInnerKktScaleError::NonFiniteIterate {
                        family: "coordinate",
                        group: atom,
                        component,
                        value,
                    });
                }
                max_abs = max_abs.max(value.abs());
            }
        }
        for (atom, manifold_atom) in self.atoms.iter().enumerate() {
            for (component, &value) in manifold_atom.decoder_coefficients().iter().enumerate() {
                if !value.is_finite() {
                    return Err(SaeInnerKktScaleError::NonFiniteIterate {
                        family: "decoder",
                        group: atom,
                        component,
                        value,
                    });
                }
                max_abs = max_abs.max(value.abs());
            }
        }
        let scale = 1.0 + max_abs;
        if !scale.is_finite() {
            return Err(SaeInnerKktScaleError::IterateScaleOverflow { max_abs });
        }
        Ok(scale)
    }

    /// Machine-null eigenspace of a finite symmetric PSD decoder operator.
    ///
    /// The admissible floor is the standard floating-point dot-product backward
    /// error `γ_d = d·ε/(1-d·ε)` times the operator norm. Candidates must pass
    /// both the Rayleigh test and the stronger residual test `‖Hv‖₂ ≤ γ_d‖H‖₂`;
    /// a merely small model direction is therefore never promoted to a gauge.
    fn machine_null_eigenvectors(
        mut operator: Array2<f64>,
        context: &str,
    ) -> Result<Vec<Array1<f64>>, String> {
        let dim = operator.nrows();
        if operator.ncols() != dim {
            return Err(format!(
                "{context}: decoder operator must be square, got {:?}",
                operator.dim()
            ));
        }
        if dim == 0 {
            return Ok(Vec::new());
        }
        for row in 0..dim {
            for col in 0..row {
                let sym = 0.5 * (operator[[row, col]] + operator[[col, row]]);
                operator[[row, col]] = sym;
                operator[[col, row]] = sym;
            }
        }
        if !operator.iter().all(|value| value.is_finite()) {
            return Err(format!("{context}: non-finite decoder operator entry"));
        }
        let (evals, evecs) = operator
            .eigh(Side::Lower)
            .map_err(|err| format!("{context}: eigh failed: {err}"))?;
        let operator_norm = evals
            .iter()
            .fold(0.0_f64, |scale, &value| scale.max(value.abs()));
        let d_eps = dim as f64 * f64::EPSILON;
        let gamma_d = if d_eps < 1.0 {
            d_eps / (1.0 - d_eps)
        } else {
            return Err(format!(
                "{context}: decoder operator dimension {dim} exceeds the f64 backward-error domain"
            ));
        };
        let null_floor = gamma_d * operator_norm;
        let mut out = Vec::new();
        for eig_idx in 0..dim {
            let eigenvalue = evals[eig_idx];
            if !(eigenvalue.is_finite() && eigenvalue.abs() <= null_floor) {
                continue;
            }
            let direction = evecs.column(eig_idx).to_owned();
            let applied = operator.dot(&direction);
            let rayleigh = direction.dot(&applied).abs();
            let residual_norm = applied
                .iter()
                .map(|value| value * value)
                .sum::<f64>()
                .sqrt();
            if rayleigh.is_finite()
                && residual_norm.is_finite()
                && rayleigh <= null_floor
                && residual_norm <= null_floor
            {
                out.push(direction);
            }
        }
        Ok(out)
    }

    /// Full-length decoder flat directions of the **joint** weighted dictionary
    /// operator (#1051/#2080).
    ///
    /// Let `D_k = diag(a_·k) Φ_k`. The production decoder Hessian is not the
    /// block-diagonal collection `D_kᵀD_k`: it contains every cross-atom block
    /// `D_jᵀD_k`. Consequently two individually full-rank atoms can still carry
    /// the exact redistribution gauge
    ///
    /// `D_j A_j = D_k A_k  ⇒  (δB_j, δB_k) = (A_j C, −A_k C)`.
    ///
    /// The former atom-local eigensolves could never emit that coupled vector,
    /// which left the K≥2 shared-subspace Newton walk crawling along a flat
    /// direction. This compiler diagonalizes the same joint weighted
    /// decoder-plus-smoothness operator used by the β tier. On the full-`B`
    /// isotropic path the output factor is `I_p`, so it diagonalizes the compact
    /// joint basis operator once and tensors its machine-null space across output
    /// channels. With active decoder frames it diagonalizes the exact factored
    /// operator `G_jk ⊗ (U_jᵀU_k) + blockdiag(λ_k S_k ⊗ I_rk)`; under likelihood
    /// whitening the per-row `U_jᵀM_nU_k` sandwich is accumulated exactly.
    ///
    /// Every returned vector lives in the CURRENT arrow border coordinate
    /// (full `B` or factored `C`) and has passed the machine-scale Rayleigh and
    /// null-residual certificates in [`Self::machine_null_eigenvectors`].
    pub(crate) fn joint_decoder_beta_null_directions(
        &self,
        penalized_gram_scale: &[f64],
    ) -> Result<Vec<Array1<f64>>, String> {
        let n = self.n_obs();
        let q = self.assignment.row_block_dim();
        let p = self.output_dim();
        let k_atoms = self.k_atoms();
        if penalized_gram_scale.len() != k_atoms {
            return Err(format!(
                "joint_decoder_beta_null_directions: {} smooth scales for {k_atoms} atoms",
                penalized_gram_scale.len()
            ));
        }
        let basis_sizes: Vec<usize> = self.atoms.iter().map(|atom| atom.basis_size()).collect();
        let mut basis_offsets = Vec::with_capacity(k_atoms);
        let mut basis_dim = 0usize;
        for &m in &basis_sizes {
            basis_offsets.push(basis_dim);
            basis_dim += m;
        }
        let border_dim = self.factored_border_dim();
        if p == 0 || basis_dim == 0 || border_dim == 0 {
            return Ok(Vec::new());
        }

        let assignments = self.assignment.assignments();
        let mut joint_basis = Array2::<f64>::zeros((basis_dim, basis_dim));
        let mut weighted_basis = vec![0.0_f64; basis_dim];
        for row in 0..n {
            for atom_idx in 0..k_atoms {
                let atom = &self.atoms[atom_idx];
                let off = basis_offsets[atom_idx];
                let weight = assignments[[row, atom_idx]];
                for basis_col in 0..basis_sizes[atom_idx] {
                    weighted_basis[off + basis_col] = weight * atom.basis_values[[row, basis_col]];
                }
            }
            for col in 0..basis_dim {
                let value = weighted_basis[col];
                if value == 0.0 {
                    continue;
                }
                for row_idx in 0..basis_dim {
                    joint_basis[[row_idx, col]] += weighted_basis[row_idx] * value;
                }
            }
        }
        let joint_data_basis = joint_basis.clone();
        for atom_idx in 0..k_atoms {
            let m = basis_sizes[atom_idx];
            let penalty = self.atoms[atom_idx].smooth_penalty();
            if penalty.dim() != (m, m) {
                return Err(format!(
                    "joint_decoder_beta_null_directions: atom {atom_idx} penalty shape {:?} != ({m}, {m})",
                    penalty.dim()
                ));
            }
            let off = basis_offsets[atom_idx];
            let scale = penalized_gram_scale[atom_idx];
            if !scale.is_finite() || scale < 0.0 {
                return Err(format!(
                    "joint_decoder_beta_null_directions: atom {atom_idx} smooth scale must be finite and nonnegative, got {scale}"
                ));
            }
            for row in 0..m {
                for col in 0..m {
                    joint_basis[[off + row, off + col]] += scale * penalty[[row, col]];
                }
            }
        }

        let coord_base = n * q;
        if !self.any_frame_active() {
            let null_basis = Self::machine_null_eigenvectors(
                joint_basis,
                "joint_decoder_beta_null_directions(full-B)",
            )?;
            let mut out = Vec::with_capacity(null_basis.len() * p);
            for basis_direction in null_basis {
                for out_col in 0..p {
                    let mut direction = Array1::<f64>::zeros(coord_base + border_dim);
                    for basis_col in 0..basis_dim {
                        direction[coord_base + basis_col * p + out_col] =
                            basis_direction[basis_col];
                    }
                    out.push(direction);
                }
            }
            return Ok(out);
        }

        let border_offsets = self.factored_border_offsets();
        let frame_ranks: Vec<usize> = self
            .atoms
            .iter()
            .map(SaeManifoldAtom::border_frame_rank)
            .collect();
        let mut joint_border = Array2::<f64>::zeros((border_dim, border_dim));
        let whitens_likelihood = self
            .row_metric
            .as_ref()
            .is_some_and(|metric| metric.whitens_likelihood());
        if whitens_likelihood {
            let metric = self
                .row_metric
                .as_ref()
                .expect("whitens_likelihood implies a row metric");
            let metric_rank = metric.metric_rank();
            let frames: Vec<Array2<f64>> = (0..k_atoms)
                .map(|atom_idx| self.frame_output_matrix(atom_idx))
                .collect();
            let mut whitened_jacobian = Array2::<f64>::zeros((metric_rank, border_dim));
            for row in 0..n {
                whitened_jacobian.fill(0.0);
                for atom_idx in 0..k_atoms {
                    let m = basis_sizes[atom_idx];
                    let rank = frame_ranks[atom_idx];
                    let border_off = border_offsets[atom_idx];
                    let weight = assignments[[row, atom_idx]];
                    for frame_col in 0..rank {
                        for metric_col in 0..metric_rank {
                            let mut projected = 0.0_f64;
                            for out_col in 0..p {
                                projected += frames[atom_idx][[out_col, frame_col]]
                                    * metric.factor_entry(row, out_col, metric_col);
                            }
                            if projected == 0.0 {
                                continue;
                            }
                            for basis_col in 0..m {
                                whitened_jacobian
                                    [[metric_col, border_off + basis_col * rank + frame_col]] =
                                    weight
                                        * self.atoms[atom_idx].basis_values[[row, basis_col]]
                                        * projected;
                            }
                        }
                    }
                }
                for col in 0..border_dim {
                    for row_idx in 0..border_dim {
                        let mut value = 0.0_f64;
                        for metric_col in 0..metric_rank {
                            value += whitened_jacobian[[metric_col, row_idx]]
                                * whitened_jacobian[[metric_col, col]];
                        }
                        joint_border[[row_idx, col]] += value;
                    }
                }
            }
        } else {
            for atom_j in 0..k_atoms {
                let mj = basis_sizes[atom_j];
                let rj = frame_ranks[atom_j];
                let basis_j = basis_offsets[atom_j];
                let border_j = border_offsets[atom_j];
                for atom_k in 0..k_atoms {
                    let mk = basis_sizes[atom_k];
                    let rk = frame_ranks[atom_k];
                    let basis_k = basis_offsets[atom_k];
                    let border_k = border_offsets[atom_k];
                    let frame_overlap = self.frame_cross_factor(atom_j, atom_k);
                    for col_j in 0..mj {
                        for col_k in 0..mk {
                            let gram = joint_data_basis[[basis_j + col_j, basis_k + col_k]];
                            for channel_j in 0..rj {
                                for channel_k in 0..rk {
                                    joint_border[[
                                        border_j + col_j * rj + channel_j,
                                        border_k + col_k * rk + channel_k,
                                    ]] += gram * frame_overlap[[channel_j, channel_k]];
                                }
                            }
                        }
                    }
                }
            }
        }
        for atom_idx in 0..k_atoms {
            let m = basis_sizes[atom_idx];
            let rank = frame_ranks[atom_idx];
            let off = border_offsets[atom_idx];
            let penalty = self.atoms[atom_idx].smooth_penalty();
            let scale = penalized_gram_scale[atom_idx];
            for basis_row in 0..m {
                for basis_col in 0..m {
                    let value = scale * penalty[[basis_row, basis_col]];
                    for channel in 0..rank {
                        joint_border[[
                            off + basis_row * rank + channel,
                            off + basis_col * rank + channel,
                        ]] += value;
                    }
                }
            }
        }
        let null_border = Self::machine_null_eigenvectors(
            joint_border,
            "joint_decoder_beta_null_directions(factored)",
        )?;
        Ok(null_border
            .into_iter()
            .map(|beta_direction| {
                let mut direction = Array1::<f64>::zeros(coord_base + border_dim);
                direction
                    .slice_mut(s![coord_base..])
                    .assign(&beta_direction);
                direction
            })
            .collect())
    }

    /// Deflation candidates for a rank-deficient decoder **column span** (the
    /// ambient output-channel deficiency #1051/#1273 — distinct from the
    /// basis-column deficiency [`Self::joint_decoder_beta_null_directions`] handles).
    ///
    /// [`Self::joint_decoder_beta_null_directions`] is channel-free on the
    /// unframed path: it replicates a
    /// single `M_k`-vector basis-null across all `p` output channels, so it can
    /// only see a basis column the data never excites (e.g. an unused `t²`
    /// monomial). It is structurally blind to a decoder whose `p` output
    /// channels are linearly dependent — a rank-deficient `B_k` (M_k × p) whose
    /// realised reconstruction `Φ_k B_k` lives on a proper subspace of `R^p`.
    /// Then an entire ambient channel direction `c ∈ R^p` orthogonal to the
    /// decoder's row space is unidentified, and the joint Hessian carries a
    /// genuine near-null direction OUTSIDE both the chart gauge orbit and the
    /// basis-null span. This is the rank-1-decoder-line geometry the
    /// circle/Euclidean demos hit (#1273): the outer gate saw a sub-floor pivot
    /// it had no candidate to deflate and rejected the trial ρ with
    /// `RemlConvergenceError`.
    ///
    /// We emit one full-length candidate per (atom, sub-floor ambient channel,
    /// basis row): the ambient channel direction `c` placed at that basis row's
    /// coefficient slot, lifted into the `(n·q + β)` coordinate. The shared
    /// Gram-Schmidt + Rayleigh-floor pass in the outer-gradient solver keeps
    /// only the candidates that are genuinely flat against the actual cached
    /// Hessian, so a full-rank decoder contributes nothing.
    pub(crate) fn decoder_channel_null_directions(&self) -> Result<Vec<Array1<f64>>, String> {
        let p = self.output_dim();
        let n = self.n_obs();
        let q = self.assignment.row_block_dim();
        let border_dim = self.factored_border_dim();
        let total_len = n * q + border_dim;
        if p == 0 || border_dim == 0 {
            return Ok(Vec::new());
        }
        let beta_offsets = self.factored_border_offsets();
        let mut out = Vec::new();
        for atom_idx in 0..self.k_atoms() {
            let atom = &self.atoms[atom_idx];
            // A framed atom's border contains only its realised `C_k`
            // coordinates. Ambient directions orthogonal to `U_k` are not
            // decoder-border coordinates at all; frame orientation is handled
            // by the separate Grassmann block update.
            if atom.decoder_frame.is_some() {
                continue;
            }
            let m = atom.basis_size();
            if m == 0 {
                continue;
            }
            // Right-singular vectors of `B_k` (M_k × p) span the ambient
            // channel space; those with a sub-floor singular value are the
            // unrealised output channels (the decoder's column-span deficiency).
            let (_u, sv, vt_opt) = match atom.decoder_coefficients().svd(false, true) {
                Ok(parts) => parts,
                Err(_) => continue,
            };
            let Some(vt) = vt_opt else {
                continue;
            };
            let max_sv = sv.iter().fold(0.0_f64, |acc, &v| acc.max(v));
            // Relative cutoff on the SINGULAR values (the channel curvature
            // scales like the square of the decoder singular value, so this is
            // the sqrt of the curvature-scale floor used elsewhere).
            let sv_floor = SAE_DECODER_BETA_NULL_RELATIVE_FLOOR.sqrt() * max_sv;
            let beta_base = n * q + beta_offsets[atom_idx];
            // `vt` is the thin right factor with `rank = min(m, p)` rows, each a
            // length-`p` ambient channel direction. A channel is realised iff it
            // has an above-floor singular value; a sub-floor (or zero) singular
            // value marks an unidentified output channel of the rank-deficient
            // decoder.
            for c_idx in 0..vt.nrows() {
                let realised = c_idx < sv.len() && max_sv > 0.0 && sv[c_idx] > sv_floor;
                if realised {
                    continue;
                }
                let channel = vt.row(c_idx);
                if channel.len() != p {
                    continue;
                }
                // `vt`'s rows are orthonormal, so only an exactly zero or non-finite
                // row is refused.
                let norm_sq = channel.iter().map(|v| v * v).sum::<f64>();
                if !(norm_sq.is_finite() && norm_sq > 0.0) {
                    continue;
                }
                // One candidate per basis row carrying this ambient channel.
                for col in 0..m {
                    let mut dir = Array1::<f64>::zeros(total_len);
                    for out_col in 0..p {
                        dir[beta_base + col * p + out_col] = channel[out_col];
                    }
                    out.push(dir);
                }
            }
        }
        Ok(out)
    }

    pub(crate) fn quotient_newton_step_norm_sq(
        &self,
        delta_ext_coord: ArrayView1<'_, f64>,
        delta_beta: ArrayView1<'_, f64>,
        raw_step_norm_sq: f64,
        penalized_gram_scale: &[f64],
    ) -> Result<f64, String> {
        let n = self.n_obs();
        let q = self.assignment.row_block_dim();
        let border_dim = self.factored_border_dim();
        if delta_ext_coord.len() != n * q || delta_beta.len() != border_dim {
            return Ok(raw_step_norm_sq);
        }
        let mut residual = Array1::<f64>::zeros(delta_ext_coord.len() + delta_beta.len());
        for i in 0..delta_ext_coord.len() {
            residual[i] = delta_ext_coord[i];
        }
        let beta_base = delta_ext_coord.len();
        for i in 0..delta_beta.len() {
            residual[beta_base + i] = delta_beta[i];
        }
        let quotient = self.quotient_residual_norm_sq(residual, penalized_gram_scale)?;
        Ok(if quotient.is_finite() {
            quotient.max(0.0).min(raw_step_norm_sq)
        } else {
            raw_step_norm_sq
        })
    }

    /// Norm² of a full-length `(n·q + β)` residual vector after projecting out
    /// the rank-deficient decoder null space (#1051/#1117). Shared by the
    /// convergence STEP gate ([`Self::quotient_newton_step_norm_sq`]) and the
    /// convergence GRADIENT gate ([`Self::quotient_gradient_norm_sq`]) so both
    /// measure progress on the SAME identified quotient — otherwise a
    /// rank-deficient circle whose only remaining motion is null crawl is
    /// recognised as converged by the step measure but rejected forever by the
    /// raw-gradient measure, burning the inner refine budget (the #1117 stall).
    ///
    /// ## WHY THE CHART ORBIT IS NOT IN THIS SPAN (gam#2720)
    ///
    /// It used to be, on the premise that "along either the penalised joint
    /// objective is flat, so a component there is gauge freedom, not
    /// un-converged motion". The premise is false, and the measurement that
    /// settles it is a per-objective-term central difference of the VALUE
    /// functions along every direction this span used to contain
    /// (`tests_gauge_posterior_flatness_2720`, on the planted-circle fixture at
    /// four atom kinds):
    ///
    /// | family | directions | worst \|d f\| / tolerance |
    /// |---|---|---|
    /// | `dense_step_gauge_vectors` (chart orbit) | 7 | **76 170** |
    /// | `joint_decoder_beta_null_directions` | 704 | 0.00003 |
    /// | `decoder_channel_null_directions` (raw) | — | 0.00003 (duchon only; the torus cell was unseedable before `72dda02` — 26 of 392 directions carry live slope, see `tests_channel_null_currency_2720`) |
    /// | `decoder_channel_null_quotient_directions` (screened) | — | flat by the closed-form screen, `λ·(S B c)[col] ≤ tol` |
    ///
    /// The two kinds of direction are not the same object:
    ///
    /// * the decoder nulls are machine-null eigenvectors of the **penalized**
    ///   Gram `DᵀD + λS`, so the data fit AND the smoothness prior are flat
    ///   along them by construction — measured at `3e-9` absolute, i.e. the
    ///   roundoff of the value function. They are genuine posterior nulls and
    ///   they belong in a convergence quotient.
    /// * the chart orbit is a symmetry of the **likelihood** only. The
    ///   compensating decoder solve makes the reconstruction change vanish to
    ///   `1e-16` relative — re-measured through the value function, at
    ///   `n_active = 42` against `M ∈ {2,3,32}`, so it is not the rank-trivial
    ///   regime where that solve is exact for any field whatever. But the ARD
    ///   prior on `t` and the smoothness prior on `β` are written on the chart
    ///   coordinates, and they move: the constant-shift field moves ARD alone,
    ///   the dilation field `δt = t` moves the smoothness prior by `−7.82` on an
    ///   objective of `165` because shrinking the chart while inflating the
    ///   decoder buys smoothness at no cost in fit.
    ///
    /// ### The modelling question #2720 asked, and its answer
    ///
    /// "Make the orbit a genuine posterior symmetry" would mean deleting the
    /// prior's dependence on the chart coordinates. It cannot be done, and
    /// should not be: the ARD coordinate prior IS the chart's identifiability
    /// device — the standard mean-zero random-effect convention, with the
    /// decoder's constant column absorbing the location — and the smoothness
    /// prior is what fixes the chart's scale. A prior made invariant under
    /// translation and dilation of `t` is improper along exactly those
    /// directions and cannot shrink an unused axis, which is the entire purpose
    /// of ARD. **There is no posterior gauge here and there should not be one.**
    ///
    /// ### Why removing it can only help, stated exactly
    ///
    /// The gradient quotient removes `Σᵢ (gᵀvᵢ)²` from `‖g‖²`, so the
    /// precondition `maxᵢ |gᵀvᵢ| ≤ τ` bounds what it can ever remove at
    /// `√m · τ` over `m` directions — the gate is then at worst `√m`-loose, and
    /// on the measured span that bound is `√704 · 3e-9 = 8e-8` against
    /// `τ = 7.5e-5`, i.e. nothing. Where the precondition FAILS the removal is
    /// unbounded, and it failed here by four orders of magnitude. So the chart
    /// orbit's presence in this span bought the gate nothing it did not already
    /// have and cost it everything at exactly the states where the gate was
    /// right.
    ///
    /// For the STEP gate the quotient is not bounded that way — a step along a
    /// genuinely flat direction is genuinely not progress, and removing it is
    /// the point — but that argument needs the direction to BE flat, which is
    /// what the table above refutes for the chart orbit and confirms for the
    /// decoder nulls.
    ///
    /// ### What the orbit gets instead
    ///
    /// A mover, not a blindfold: [`Self::descend_gauge_orbit`] minimizes the
    /// penalized objective over [`Self::likelihood_flat_block_basis`], which
    /// still contains the chart orbit. That is block-coordinate descent on the
    /// real objective, so the orbit component of the residual is reduced rather
    /// than hidden, and the raw gate can then see a genuinely stationary point.
    pub(crate) fn quotient_residual_norm_sq(
        &self,
        mut residual: Array1<f64>,
        penalized_gram_scale: &[f64],
    ) -> Result<f64, String> {
        for basis in self.posterior_null_quotient_basis(penalized_gram_scale)? {
            if basis.len() != residual.len() {
                continue;
            }
            let coeff = residual.dot(&basis);
            for i in 0..residual.len() {
                residual[i] -= coeff * basis[i];
            }
        }
        Ok(residual.iter().map(|v| v * v).sum::<f64>())
    }

    /// The channel-null family **screened for convergence-quotient admission**
    /// (#2720): same stream as [`Self::decoder_channel_null_directions`], but a
    /// direction enters the quotient only if the smoothness prior cannot see it
    /// at the tolerance the accept path itself uses.
    ///
    /// The raw stream is admitted on a DATA-FIT test alone — a right-singular
    /// channel of `B_k` with sub-floor singular value `σ_k` — while the
    /// flatness a convergence quotient certifies is a PENALIZED-objective
    /// claim. Along the emitted direction `δβ = e_col ⊗ c` the smoothness
    /// value `0.5·λ·tr(BᵀSB)` has the exact slope (`tests_channel_null_currency_2720`,
    /// verified against central differences to ~1e-9 on all 392 torus
    /// directions):
    ///
    /// ```text
    /// d/dε smoothness = λ_k · (S_k B_k c)[col] = λ_k · σ_k · (S_k u)[col]
    /// ```
    ///
    /// A sub-floor `σ` therefore converts into penalty currency through the
    /// roughness Gram: the slope vanishes only at `σ = 0` exactly, which the
    /// relative floor does not require. It is kind-dependent — the torus
    /// tensor-product roughness `(k² + l²)²` reaches `324` at default `H=3`
    /// while duchon's `‖S‖₂` stays near `8e-2` — so the landed flatness
    /// evidence, sampled only on duchon, certified the family in general from
    /// its flat member.
    ///
    /// The screen is computed WITHOUT dividing by `σ_k` (`(S B c)[col]`
    /// directly), so a denormal singular value cannot amplify roundoff into a
    /// verdict. A zero `λ_k` admits the whole atom's family, which is correct:
    /// with the smoothness prior off, those directions are flat for the
    /// penalized objective. Rejected directions are NOT lost to the solver —
    /// [`Self::likelihood_flat_block_basis`] still chains the RAW stream, so
    /// the descent block keeps every direction the quotient drops. That is the
    /// same division of labor the chart orbit received (`ec18eac`): a
    /// direction leaves the convergence measure only when the posterior cannot
    /// see it, and is descended otherwise.
    pub(crate) fn decoder_channel_null_quotient_directions(
        &self,
        penalized_gram_scale: &[f64],
    ) -> Result<Vec<Array1<f64>>, String> {
        let k_atoms = self.k_atoms();
        if penalized_gram_scale.len() != k_atoms {
            return Err(format!(
                "decoder_channel_null_quotient_directions: {} smooth scales for {k_atoms} atoms",
                penalized_gram_scale.len()
            ));
        }
        // The tolerance currency of every convergence quotient in this file:
        // relative tolerance x iterate scale, the single source of truth the
        // inner accept gate denominates itself in (`construction_quasi_laplace.rs:937`).
        let slope_bound = SAE_MANIFOLD_INNER_GRAD_REL_TOL * self.inner_iterate_scale();
        let p = self.output_dim();
        let n = self.n_obs();
        let q = self.assignment.row_block_dim();
        let border_dim = self.factored_border_dim();
        let total_len = n * q + border_dim;
        if p == 0 || border_dim == 0 {
            return Ok(Vec::new());
        }
        let beta_offsets = self.factored_border_offsets();
        let mut out = Vec::new();
        for atom_idx in 0..k_atoms {
            let atom = &self.atoms[atom_idx];
            // Framed atoms do not emit this family at all (see the raw stream).
            if atom.decoder_frame.is_some() {
                continue;
            }
            let m = atom.basis_size();
            if m == 0 {
                continue;
            }
            let lambda = penalized_gram_scale[atom_idx];
            if !lambda.is_finite() || lambda < 0.0 {
                return Err(format!(
                    "decoder_channel_null_quotient_directions: atom {atom_idx} smooth scale must \
                     be finite and nonnegative, got {lambda}"
                ));
            }
            let (_u, sv, vt_opt) = match atom.decoder_coefficients().svd(false, true) {
                Ok(parts) => parts,
                Err(_) => continue,
            };
            let Some(vt) = vt_opt else {
                continue;
            };
            let max_sv = sv.iter().fold(0.0_f64, |acc, &v| acc.max(v));
            let sv_floor = SAE_DECODER_BETA_NULL_RELATIVE_FLOOR.sqrt() * max_sv;
            let beta_base = n * q + beta_offsets[atom_idx];
            let s_gram = atom.smooth_penalty();
            if s_gram.dim() != (m, m) {
                return Err(format!(
                    "decoder_channel_null_quotient_directions: atom {atom_idx} penalty shape \
                     {:?} != ({m}, {m})",
                    s_gram.dim()
                ));
            }
            for c_idx in 0..vt.nrows() {
                let realised = c_idx < sv.len() && max_sv > 0.0 && sv[c_idx] > sv_floor;
                if realised {
                    continue;
                }
                let channel = vt.row(c_idx);
                if channel.len() != p {
                    continue;
                }
                // `vt`'s rows are orthonormal, so only an exactly zero or non-finite
                // row is refused.
                let norm_sq = channel.iter().map(|v| v * v).sum::<f64>();
                if !(norm_sq.is_finite() && norm_sq > 0.0) {
                    continue;
                }
                // `S (B c)` carries every column's slope at once:
                // slope[col] = lambda * (S B c)[col] — the closed form, without
                // dividing by the sub-floor sigma.
                let mut b_c = Array1::<f64>::zeros(m);
                for row in 0..m {
                    let mut acc = 0.0_f64;
                    for out_col in 0..p {
                        acc += atom.decoder_coefficients()[[row, out_col]] * channel[out_col];
                    }
                    b_c[row] = acc;
                }
                let mut s_b_c = Array1::<f64>::zeros(m);
                for row in 0..m {
                    let mut acc = 0.0_f64;
                    for col in 0..m {
                        acc += s_gram[[row, col]] * b_c[col];
                    }
                    s_b_c[row] = acc;
                }
                for col in 0..m {
                    let slope = (lambda * s_b_c[col]).abs();
                    if slope > slope_bound {
                        // The smoothness prior sees this direction above the
                        // accept path's own tolerance: it is live posterior
                        // descent, not gauge freedom. The descent block still
                        // receives it (raw stream).
                        continue;
                    }
                    let mut dir = Array1::<f64>::zeros(total_len);
                    for out_col in 0..p {
                        dir[beta_base + col * p + out_col] = channel[out_col];
                    }
                    out.push(dir);
                }
            }
        }
        Ok(out)
    }

    /// The ORTHONORMAL basis of the span every convergence quotient removes,
    /// and the SINGLE source of truth for it (#2762/#2720).
    ///
    /// Membership is decided by one question — **is the PENALIZED objective flat
    /// along this direction at the accept path's own tolerance?** The β-null
    /// family answers it structurally: machine-null directions of the penalized
    /// Gram `DᵀD + λS` (basis-column deficiency). The channel-null family
    /// answers it by SCREEN: the raw emission is flat for the data fit alone,
    /// and the smoothness prior sees it through `λ·(S B c)[col]` — kind-dependent,
    /// pinned by `tests_channel_null_currency_2720` — so
    /// [`Self::decoder_channel_null_quotient_directions`] admits only the
    /// directions whose closed-form slope is within tolerance.
    ///
    /// The chart reparametrisation orbit is deliberately NOT here; see
    /// [`Self::quotient_residual_norm_sq`] for the measurement and the modelling
    /// argument. It lives in [`Self::likelihood_flat_block_basis`], which is
    /// what the descent block minimizes over.
    ///
    /// Order is load-bearing (Gram--Schmidt is order-dependent) and is the
    /// historical one within these two families: the penalized joint decoder
    /// β-null, then the decoder column-span channel null (#1051/#1273).
    pub(crate) fn posterior_null_quotient_basis(
        &self,
        penalized_gram_scale: &[f64],
    ) -> Result<Vec<Array1<f64>>, String> {
        Ok(Self::orthonormalized(
            self.joint_decoder_beta_null_directions(penalized_gram_scale)?
                .into_iter()
                .chain(self.decoder_channel_null_quotient_directions(
                    penalized_gram_scale,
                )?),
        ))
    }

    /// The ORTHONORMAL basis of the span the penalized objective is flat along
    /// **as a function of the reconstruction** — the chart reparametrisation
    /// orbit followed by the posterior nulls (#2720).
    ///
    /// This is the block [`Self::descend_gauge_orbit`] minimizes over, and it is
    /// deliberately WIDER than [`Self::posterior_null_quotient_basis`]. The two
    /// spans answer two different questions and conflating them is what #2720
    /// was opened on:
    ///
    /// * *what may be REMOVED from a convergence measure* — only directions the
    ///   posterior cannot see, or the measure certifies non-stationary points;
    /// * *what should be DESCENDED as its own block* — every direction the
    ///   LIKELIHOOD cannot see, because those carry no data-fit curvature, so
    ///   the only curvature on them is the priors' (tiny next to the transverse
    ///   block) and every globalization in this solver is a step-SHORTENING
    ///   device. Descending a direction is never unsound: it only ever lowers
    ///   the same scalar every other mover lowers.
    ///
    /// Chart gauges come first so the Gram--Schmidt keeps the historical
    /// ordering of the decoder-null families relative to each other.
    pub(crate) fn likelihood_flat_block_basis(
        &self,
        penalized_gram_scale: &[f64],
    ) -> Result<Vec<Array1<f64>>, String> {
        Ok(Self::orthonormalized(
            self.dense_step_gauge_vectors()?
                .into_iter()
                .chain(self.joint_decoder_beta_null_directions(penalized_gram_scale)?)
                .chain(self.decoder_channel_null_directions()?),
        ))
    }

    /// Modified Gram--Schmidt over a candidate stream, dropping anything that
    /// collapses into the span already accumulated. Shared by the two span
    /// constructors above so that "the descent block contains the quotient
    /// span" is a property of one algorithm run on two inputs, not of two
    /// implementations that agree today.
    fn orthonormalized(candidates: impl Iterator<Item = Array1<f64>>) -> Vec<Array1<f64>> {
        let mut orthonormal: Vec<Array1<f64>> = Vec::new();
        for mut candidate in candidates {
            let candidate_norm = candidate.dot(&candidate).sqrt();
            for basis in &orthonormal {
                let coeff = candidate.dot(basis);
                for i in 0..candidate.len() {
                    candidate[i] -= coeff * basis[i];
                }
            }
            // A residual inside the roundoff of the projections that produced it
            // is in the span already accumulated. Each of the `orthonormal.len()`
            // passes and the final norm perturbs it by at most `γ_N·‖c‖`, with
            // `γ_N = Nε/(1 − Nε)` over the `N` entries (Higham, Accuracy and
            // Stability of Numerical Algorithms, Lemma 3.1). Normalizing a residual
            // below that bound would mint a direction made of rounding noise.
            let n_eps = candidate.len() as f64 * f64::EPSILON;
            let roundoff = if n_eps < 1.0 {
                (orthonormal.len() + 1) as f64 * (n_eps / (1.0 - n_eps)) * candidate_norm
            } else {
                f64::INFINITY
            };
            let norm = candidate.dot(&candidate).sqrt();
            if !(norm.is_finite() && norm > roundoff) {
                continue;
            }
            let inv_norm = norm.recip();
            for v in candidate.iter_mut() {
                *v *= inv_norm;
            }
            orthonormal.push(candidate);
        }
        orthonormal
    }

    /// #2080 — minimize the penalized objective along ONE normalized direction by
    /// a sequential line search, instead of evaluating a grid of steps and keeping
    /// the best (SPEC: grid search is never allowed).
    ///
    /// `slope = −φ′(0) ≥ 0` is the exact first-order decrease rate of
    /// `φ(α) = f(x + α·d̂)`, and `negative_curvature = max(−φ″(0), 0)` is the
    /// second-order one where the objective curves down along `d̂`. A refused
    /// exact-A saddle direction at a KKT point has `slope ≈ 0` and carries its
    /// decrease in that term (#2080). The local model is
    /// `m(α) = α·slope + ½·negative_curvature·α²`, and sufficient decrease is
    /// `c₁·m(α)`, the curvilinear Armijo condition. The steps live between two
    /// endpoints the state supplies, not chosen constants:
    ///
    /// * the far end is [`Self::inner_iterate_scale`]: one step may not move the
    ///   iterate further than the iterate's own magnitude, the same scale-free
    ///   trust radius the Newton step clips against;
    /// * the near end is the step at which `m(α)` reaches `material_floor`, below
    ///   which the model predicts less than the objective's resolution, so no
    ///   shorter step could be committed even if it were exact. With no negative
    ///   curvature it is `material_floor / slope`.
    ///
    /// 1. Armijo backtracking from the far end finds the LONGEST step with
    ///    sufficient decrease, judged against the rounding bands of `base` and of
    ///    each trial (#3243, [`BandedPenalizedObjective::armijo_accepts`]): the
    ///    trial must be resolvably below `base` and pass Armijo relaxed by the two
    ///    bands. A direction with tiny curvature and a live gradient
    ///    needs a long step (#2762), and this is the globalization that starts
    ///    long. Its trial count is the number of contractions between the two
    ///    endpoints.
    /// 2. That step may overshoot a valley. The quadratic through `φ(0)`, the
    ///    exact `φ′(0) = −slope` and `φ` at the incumbent step has its minimizer at
    ///    `α_q = slope·α²/(2·(φ(α) − φ(0) + slope·α))` whenever the objective sits
    ///    above its tangent there. `α_q` is tried inside `[near_alpha, α)` and kept
    ///    only when it improves the incumbent by more than `material_floor`, the
    ///    resolution below which no commit can change; the stage then repeats from
    ///    the new incumbent. Every kept trial lowers the objective by more than the
    ///    floor, so the stage ends. With `negative_curvature > 0` the model has no
    ///    minimizer and the longest Armijo step stands. This replaced a contraction
    ///    bracket refined by golden section on objective values, which was
    ///    derivative-free search (SPEC rule 19) and spent most of a gauge round's
    ///    evaluations.
    ///
    /// Every trial restores `snapshot` bit-for-bit, so on return the state is the
    /// snapshot's; the caller owns the commit law. A trial whose step fails to
    /// apply or whose objective is not finite carries no information about the
    /// objective, so it is counted and its first reason kept, never folded into a
    /// zero decrease.
    pub(crate) fn minimize_objective_along(
        &mut self,
        target: ArrayView2<'_, f64>,
        rho: &SaeManifoldRho,
        registry: Option<&AnalyticPenaltyRegistry>,
        direction: ArrayView1<'_, f64>,
        dense_len: usize,
        base: BandedPenalizedObjective,
        slope: f64,
        negative_curvature: f64,
        material_floor: f64,
        snapshot: &SaeManifoldMutableState,
    ) -> Result<ObjectiveLineMinimum, String> {
        self.minimize_objective_along_curve(
            target,
            rho,
            registry,
            &|term: &mut Self, alpha: f64| {
                term.apply_newton_step(
                    direction.slice(s![..dense_len]),
                    direction.slice(s![dense_len..]),
                    alpha,
                )
            },
            base,
            slope,
            negative_curvature,
            material_floor,
            snapshot,
        )
    }

    /// [`Self::minimize_objective_along`] on a curve `α ↦ x(α)` that `advance`
    /// moves the snapshot state to (#3434): `slope = −φ′(0)` and
    /// `negative_curvature = max(−φ″(0), 0)` are those of `φ(α) = f(x(α))`, which a
    /// retraction of a unit tangent carries to second order when its own
    /// second-order term is priced in `φ″(0)`. A straight line is the case
    /// `x(α) = x₀ + α·d̂`.
    pub(crate) fn minimize_objective_along_curve(
        &mut self,
        target: ArrayView2<'_, f64>,
        rho: &SaeManifoldRho,
        registry: Option<&AnalyticPenaltyRegistry>,
        advance: &dyn Fn(&mut Self, f64) -> Result<(), String>,
        base: BandedPenalizedObjective,
        slope: f64,
        negative_curvature: f64,
        material_floor: f64,
        snapshot: &SaeManifoldMutableState,
    ) -> Result<ObjectiveLineMinimum, String> {
        let base_objective = base.value;
        let mut line = ObjectiveLineMinimum {
            alpha: 0.0,
            value: base_objective,
            objective_evaluations: 0,
            finite_trials: 0,
            failed_trials: 0,
            first_failure: None,
        };
        let far_alpha = self.inner_iterate_scale();
        if !(negative_curvature.is_finite() && negative_curvature >= 0.0) {
            return Ok(line);
        }
        // The positive root of `m(α) = material_floor`, in the form that does not
        // cancel when `slope` dominates.
        let near_alpha = if negative_curvature == 0.0 {
            material_floor / slope
        } else {
            2.0 * material_floor
                / (slope + (slope * slope + 2.0 * negative_curvature * material_floor).sqrt())
        };
        if !(base_objective.is_finite()
            && slope.is_finite()
            && slope >= 0.0
            && (slope > 0.0 || negative_curvature > 0.0)
            && far_alpha.is_finite()
            && near_alpha.is_finite()
            && near_alpha > 0.0
            && near_alpha <= far_alpha)
        {
            return Ok(line);
        }
        let trial_at = |term: &mut Self,
                        alpha: f64,
                        line: &mut ObjectiveLineMinimum|
         -> Result<BandedPenalizedObjective, String> {
            let value = match advance(term, alpha) {
                Ok(()) => {
                    line.objective_evaluations += 1;
                    match term.penalized_objective_banded(target, rho, registry, 1.0) {
                        Ok(value) if value.value.is_finite() => Some(value),
                        Ok(value) => {
                            line.record_failure(format!(
                                "non-finite objective {} at α={alpha:.3e}",
                                value.value
                            ));
                            None
                        }
                        Err(err) => {
                            line.record_failure(format!("objective at α={alpha:.3e}: {err}"));
                            None
                        }
                    }
                }
                Err(err) => {
                    line.record_failure(format!("step at α={alpha:.3e}: {err}"));
                    None
                }
            };
            term.restore_mutable_state(snapshot).map_err(|err| {
                format!(
                    "SaeManifoldTerm::minimize_objective_along: restoring the pre-trial \
                     state after the trial at α={alpha:.6e} failed: {err}"
                )
            })?;
            Ok(match value {
                Some(value) => {
                    line.finite_trials += 1;
                    value
                }
                None => BandedPenalizedObjective::UNUSABLE,
            })
        };

        // (1) Longest sufficient-decrease step from the trust radius.
        let contraction = BacktrackConfig::default().contraction;
        let mut max_steps = 1usize;
        let mut shortest = far_alpha;
        while shortest * contraction >= near_alpha {
            shortest *= contraction;
            max_steps += 1;
        }
        // Each trial is judged against the rounding bands of the two evaluations
        // it compares (#3243, `BandedPenalizedObjective::armijo_accepts`). The
        // trial's band rides beside its value, since the search hands `accept`
        // the value alone.
        let trial_band = std::cell::Cell::new(0.0_f64);
        let accepted = backtracking_line_search::<_, String>(
            BacktrackConfig {
                initial_step: far_alpha,
                max_steps,
                ..BacktrackConfig::default()
            },
            |alpha| {
                trial_at(self, alpha, &mut line).map(|trial| {
                    trial_band.set(trial.band);
                    trial.value.is_finite().then_some((trial.value, ()))
                })
            },
            |alpha, value| {
                let sufficient = SAE_MANIFOLD_ARMIJO_C1 * alpha * slope
                    + SAE_MANIFOLD_ARMIJO_C1 * 0.5 * negative_curvature * alpha * alpha;
                base.armijo_accepts(
                    &BandedPenalizedObjective {
                        value,
                        band: trial_band.get(),
                    },
                    sufficient,
                )
            },
        )?;
        let Some(accepted) = accepted else {
            return Ok(line);
        };

        // (2) Interpolate the valley from the derivative in hand.
        let mut best_alpha = accepted.step;
        let mut best_value = accepted.value;
        if negative_curvature == 0.0 {
            loop {
                // `½κα²` of the quadratic through φ(0), φ′(0) and φ(best_alpha).
                let excess = best_value - base_objective + slope * best_alpha;
                if !(excess.is_finite() && excess > 0.0) {
                    break;
                }
                let alpha_q = slope * best_alpha * best_alpha / (2.0 * excess);
                if !(alpha_q.is_finite() && alpha_q >= near_alpha && alpha_q < best_alpha) {
                    break;
                }
                let value = trial_at(self, alpha_q, &mut line)?.value;
                if !(best_value - value > material_floor) {
                    break;
                }
                best_alpha = alpha_q;
                best_value = value;
            }
        }
        line.alpha = best_alpha;
        line.value = best_value;
        Ok(line)
    }

    /// #2762 — MINIMIZE the penalized objective over the span the LIKELIHOOD is
    /// flat along ([`Self::likelihood_flat_block_basis`]), instead of removing
    /// it from a convergence measure and hoping it was flat for the posterior
    /// too.
    ///
    /// # Why this block exists at all
    ///
    /// The chart-gauge orbit is an exact first-order symmetry of the
    /// RECONSTRUCTION (measured reconstruction-invariant to `~1e-16` relative
    /// over 1333 constructions) and NOT of the penalized objective: the ARD
    /// prior on `t` and the smoothness prior on `β` are written on the chart
    /// coordinates, so a reparametrisation moves them. That asymmetry is what
    /// makes this subspace pathological for every mover in the inner solve, and
    /// it is a curvature statement, not a bookkeeping one:
    ///
    /// * the data-fit Hessian contributes NOTHING along the orbit, so the only
    ///   curvature there is the priors' — tiny next to the transverse block;
    /// * a direction with tiny curvature and a live gradient needs a LONG step;
    /// * and every globalization in this solver is a step-SHORTENING device.
    ///   Armijo backtracks, the LM gain ratio grows the ridge, the terminal
    ///   polish's damping ladder suppresses exactly the near-null modes. None of
    ///   them can take a long step, so the orbit component of the residual is
    ///   the one part of `g` no mover reduces.
    ///
    /// Measured at the `zz2015_tiny_inner_crawl_terminates` refusal (#2762),
    /// `‖g‖ = 2.075e-1` of which `‖Π∥gauge g‖ = 2.016e-1` — 94% of the residual
    /// ENERGY inside a 4-dimensional span:
    ///
    /// | direction | best objective drop | at α |
    /// |---|---|---|
    /// | steepest descent `−g/‖g‖` | `1.879e-4` | `1e-3` |
    /// | the removed span | `1.090e-1` | `1.0` |
    ///
    /// against a material floor of `1.949e-4`. Steepest descent lands BELOW the
    /// floor — the stall detector was right — while the orbit buys 580x more at
    /// a 1000x longer step, because the 6% transverse component of `−g` is stiff
    /// enough to cap the ambient line search three decades early. The solve then
    /// refuses at `intensive_over_bound = 5.8e3` having declared an objective
    /// stall while holding 559 stall-resolutions of realizable decrease.
    ///
    /// # What this does, and why it changes no estimand
    ///
    /// It is plain block-coordinate descent on the objective's own parameter
    /// space: minimize `f` over the likelihood-flat block, let the Newton/MM
    /// movers have the transverse block where they are well-conditioned. Both
    /// blocks decrease the SAME scalar (`penalized_objective_total`, the exact
    /// function the inner Armijo line search descends and the KKT gradient
    /// differentiates), so the composition is monotone and a joint fixed point
    /// is stationary in both — which is full stationarity. Nothing about the
    /// model, the priors, or the likelihood changes; the gauge coordinate stops
    /// being arbitrary and starts being CHOSEN by the objective.
    ///
    /// The consequence for the gate is the point of the exercise, and #2720
    /// sharpened what that consequence is. This block is the ONLY thing that
    /// reduces the orbit component of `g`, because the orbit is no longer
    /// removed from any convergence measure: at a state this has converged on,
    /// `Π∥gauge g ≈ 0` is a MEASURED property of the iterate rather than an
    /// assumption a projection made on its behalf, and the raw gate reads it
    /// directly.
    ///
    /// # The line search, and why every bound in it is derived
    ///
    /// Each round minimizes `f` along the steepest direction `d̂ = −Π_V g/‖Π_V g‖`. The
    /// search is [`Self::minimize_objective_along`], a sequential line search
    /// between two ENDPOINTS THE STATE ITSELF SUPPLIES, not chosen constants:
    ///
    /// * the far end is [`Self::inner_iterate_scale`] — one step may not move
    ///   the iterate further than the iterate's own magnitude, the same
    ///   scale-free trust radius the Newton step already clips against and the
    ///   same one the KKT tolerance is measured in;
    /// * the near end is `material_floor / slope` with `slope = −gᵀd̂`, below
    ///   which the FIRST-ORDER model itself predicts less than the objective's own
    ///   resolution — so no shorter step could be committed even if it were exact.
    ///
    /// A round commits only a decrease clearing the material
    /// floor `SAE_MANIFOLD_INNER_OBJECTIVE_STALL_REL_TOL · (1 + |f|)` — the same
    /// floor the evidence lane's Armijo and proximal gates use — so a committed
    /// move is never the ε-harvest that makes an inner map non-idempotent, and
    /// rounds are strictly decreasing in `f` and therefore finite.
    ///
    /// Every rejected trial restores the snapshot bit-for-bit; a round that
    /// commits nothing leaves the state exactly as it found it.
    pub(crate) fn descend_gauge_orbit(
        &mut self,
        target: ArrayView2<'_, f64>,
        rho: &SaeManifoldRho,
        registry: Option<&AnalyticPenaltyRegistry>,
        penalized_gram_scale: &[f64],
        max_rounds: usize,
    ) -> Result<GaugeOrbitDescent, String> {
        // #2267 — name this phase to the process monitor for every exit of the call.
        let gauge_orbit_scope = gam_runtime::process_monitor::track_scope(format!(
            "sae gauge-orbit descent max_rounds={max_rounds}"
        ));
        let mut outcome = GaugeOrbitDescent::default();
        let n = self.n_obs();
        let q = self.assignment.row_block_dim();
        let dense_len = n.saturating_mul(q);
        let border_dim = self.factored_border_dim();
        if dense_len + border_dim == 0 {
            return Ok(outcome);
        }
        for _ in 0..max_rounds {
            let system = match self.assemble_arrow_schur(target, rho, registry) {
                Ok(system) => system,
                Err(_) => return Ok(outcome),
            };
            if system.rows.len() != n
                || system.row_offsets.len() != n + 1
                || system.gb.len() != border_dim
            {
                return Ok(outcome);
            }
            let mut gradient = Array1::<f64>::zeros(dense_len + border_dim);
            // #2228 trace: the logit slots lead every dense row block.
            let logit_dim = self.assignment.assignment_coord_dim();
            let mut logit_norm_sq = 0.0_f64;
            // The block basis lives in the dense product chart (`row * q + offset`).
            // A hard-TopK system holds only each row's active coordinate blocks at
            // variable-stride offsets, so every compact row is expanded into its
            // dense slot. Copying it at the compact offset projected the gradient
            // onto the wrong coordinates (#2228).
            let compact_layout = self.last_row_layout.clone();
            let mut full_row = vec![0.0_f64; q];
            for (row_index, row) in system.rows.iter().enumerate() {
                let base = system.row_offsets[row_index];
                let dim = system.row_dims[row_index];
                if row.gt.len() < dim {
                    return Ok(outcome);
                }
                match compact_layout.as_ref() {
                    Some(layout) => {
                        if dim != layout.row_q_active(row_index) {
                            return Ok(outcome);
                        }
                        let compact_row: Vec<f64> = row.gt.iter().take(dim).copied().collect();
                        layout.expand_row(row_index, &compact_row, &mut full_row);
                        for axis in 0..q {
                            gradient[row_index * q + axis] = full_row[axis];
                        }
                    }
                    None => {
                        if base + dim > dense_len {
                            return Ok(outcome);
                        }
                        for axis in 0..dim {
                            gradient[base + axis] = row.gt[axis];
                        }
                    }
                }
                if dim == q {
                    for axis in 0..logit_dim.min(dim) {
                        logit_norm_sq += row.gt[axis] * row.gt[axis];
                    }
                }
            }
            for (index, &value) in system.gb.iter().enumerate() {
                gradient[dense_len + index] = value;
            }
            if !gradient.iter().all(|value| value.is_finite()) {
                return Ok(outcome);
            }

            let basis = self.likelihood_flat_block_basis(penalized_gram_scale)?;
            outcome.dimension = basis.len();
            let basis: Vec<Array1<f64>> = basis
                .into_iter()
                .filter(|vector| vector.len() == gradient.len())
                .collect();
            // `Vᵀg` in the orthonormal basis; its norm is `‖Π_V g‖`.
            let gradient_coefficients =
                Array1::from_iter(basis.iter().map(|vector| gradient.dot(vector)));
            outcome.max_directional_derivative = gradient_coefficients
                .iter()
                .fold(0.0_f64, |max, coeff| max.max(coeff.abs()));
            let projected_norm = gradient_coefficients.dot(&gradient_coefficients).sqrt();
            // #2228 — the residual this block is handed, split the same way as the
            // `[SAE/inner]` trace. After an accepted Newton step this is the only
            // assembly before the post-step hooks, so it separates what the step
            // did to ‖g‖ from what the re-gauge hooks do.
            log::trace!(
                "SAE gauge-orbit descent: round {} entry ‖g_row‖={:.6e} ‖g_logit‖={:.6e} \
                 ‖g_β‖={:.6e} ‖Π_V g‖={projected_norm:.6e} (span dim {})",
                outcome.rounds + 1,
                gradient
                    .slice(s![..dense_len])
                    .dot(&gradient.slice(s![..dense_len]))
                    .sqrt(),
                logit_norm_sq.sqrt(),
                gradient
                    .slice(s![dense_len..])
                    .dot(&gradient.slice(s![dense_len..]))
                    .sqrt(),
                outcome.dimension,
            );
            if !(projected_norm.is_finite() && projected_norm > 0.0) {
                return Ok(outcome);
            }
            let arrow_row_offsets = system.row_offsets.clone();
            drop(system);
            let mut direction = Array1::<f64>::zeros(gradient.len());
            for (vector, &coeff) in basis.iter().zip(gradient_coefficients.iter()) {
                direction.scaled_add(-coeff, vector);
            }
            let direction_norm = direction.dot(&direction).sqrt();
            if !(direction_norm.is_finite() && direction_norm > 0.0) {
                return Ok(outcome);
            }
            direction.mapv_inplace(|value| value / direction_norm);
            // `−φ′(0)` along `d̂`, which is `‖Π_V g‖`.
            let slope = -gradient.dot(&direction);
            if !(slope.is_finite() && slope > 0.0) {
                return Ok(outcome);
            }
            // The line search and the commit step through the assembled arrow chart:
            // under hard TopK `apply_newton_step` accepts only the compact coordinate
            // layout, and a dense-length direction failed every trial. Restricting
            // drops inactive coordinate blocks, where the expanded gradient is zero,
            // so `−φ′(0)` along the restricted direction is still `slope`.
            let step_direction = self.dense_joint_vector_in_arrow_layout(
                direction.view(),
                &arrow_row_offsets,
                border_dim,
                "SaeManifoldTerm::descend_gauge_orbit",
            )?;
            let step_coord_len = arrow_row_offsets[n];

            let base = self.penalized_objective_banded(target, rho, registry, 1.0)?;
            let base_objective = base.value;
            if outcome.entry_objective.is_none() {
                outcome.entry_objective = Some(base_objective);
            }
            if !base_objective.is_finite() {
                return Ok(outcome);
            }
            let material_floor =
                SAE_MANIFOLD_INNER_OBJECTIVE_STALL_REL_TOL * (1.0 + base_objective.abs());
            let snapshot = self.snapshot_mutable_state();
            // One sequential line minimization along `d̂`, with the endpoints this
            // block has always used (see [`Self::minimize_objective_along`]). It
            // replaces a halving grid that evaluated every step between the two
            // endpoints and kept the best (#2080, SPEC: grid search is never allowed).
            let line = self.minimize_objective_along(
                target,
                rho,
                registry,
                step_direction.view(),
                step_coord_len,
                base,
                slope,
                0.0,
                material_floor,
                &snapshot,
            )?;
            outcome.evaluations += line.objective_evaluations;
            let best_alpha = line.alpha;
            let trial_decrease = base_objective - line.value;
            if !(best_alpha > 0.0 && trial_decrease > material_floor) {
                self.restore_mutable_state(&snapshot)
                    .map_err(|err| format!("SaeManifoldTerm::descend_gauge_orbit: {err}"))?;
                return Ok(outcome);
            }
            if let Err(err) = self.apply_newton_step(
                step_direction.slice(s![..step_coord_len]),
                step_direction.slice(s![step_coord_len..]),
                best_alpha,
            ) {
                self.restore_mutable_state(&snapshot).map_err(|restore_err| {
                    format!(
                        "SaeManifoldTerm::descend_gauge_orbit: committed step application failed \
                         ({err}); restoring the pre-round state also failed ({restore_err})"
                    )
                })?;
                return Err(format!(
                    "SaeManifoldTerm::descend_gauge_orbit: committed step application: {err}"
                ));
            }
            // The speculative trial value is evidence for choosing `best_alpha`,
            // not the value authority for the state we actually retain. A trial
            // is evaluated and then restored through the canonical mutable-state
            // seam; rebuilding evaluator-backed basis caches on that restore can
            // change the subsequently committed state's objective at floating-
            // point resolution. Summing `base_objective - best_value` therefore
            // need not telescope to entry minus exit, and—more importantly—could
            // call a move material even when the retained state did not clear the
            // material floor. Re-evaluate the committed state, apply the same
            // acceptance law to that authoritative value, and report exactly the
            // decrease that the retained transition made.
            let committed_objective =
                match self.penalized_objective_total(target, rho, registry, 1.0) {
                    Ok(value) => value,
                    Err(err) => {
                        self.restore_mutable_state(&snapshot).map_err(|restore_err| {
                            format!(
                                "SaeManifoldTerm::descend_gauge_orbit: committed objective \
                                 evaluation failed ({err}); restoring the pre-round state also \
                                 failed ({restore_err})"
                            )
                        })?;
                        return Err(format!(
                            "SaeManifoldTerm::descend_gauge_orbit: committed objective \
                             evaluation: {err}"
                        ));
                    }
                };
            let decrease = base_objective - committed_objective;
            if !(committed_objective.is_finite() && decrease > material_floor) {
                self.restore_mutable_state(&snapshot)
                    .map_err(|err| format!("SaeManifoldTerm::descend_gauge_orbit: {err}"))?;
                return Ok(outcome);
            }
            outcome.rounds += 1;
            outcome.objective_decrease += decrease;
            outcome.exit_objective = Some(committed_objective);
            log::trace!(
                "SAE gauge-orbit descent: round {} committed {decrease:.6e} at α={best_alpha:.6e} \
                 (objective {base_objective:.9e} → {committed_objective:.9e}, span dim {}, \
                 maxᵢ|gᵀvᵢ|={:.6e}, floor {material_floor:.6e})",
                outcome.rounds,
                outcome.dimension,
                outcome.max_directional_derivative,
            );
        }
        drop(gauge_orbit_scope);
        Ok(outcome)
    }

    /// Quotient KKT-gradient norm² for the inner convergence gate (#1117): the
    /// joint gradient `[g_t (per row); g_β]` with the chart-gauge orbit and the
    /// rank-deficient decoder β-null projected out, so a rank-deficient atom
    /// whose residual gradient lives ONLY in those flat directions is recognised
    /// as stationary on the identified quotient manifold.
    ///
    /// `grad_ext_coord` is the per-row `g_t` flattened into the dense `n·q`
    /// coordinate layout (row `i` axis `a` at `i·q + a`); `grad_beta` is `g_β`.
    /// Falls back to the raw norm when the layout does not match the dense gauge
    /// basis (e.g. a streaming/heterogeneous system), exactly as the step measure
    /// does, so non-dense paths are unaffected.
    pub(crate) fn quotient_gradient_norm_sq(
        &self,
        grad_ext_coord: ArrayView1<'_, f64>,
        grad_beta: ArrayView1<'_, f64>,
        raw_grad_norm_sq: f64,
        penalized_gram_scale: &[f64],
    ) -> Result<f64, String> {
        let n = self.n_obs();
        let q = self.assignment.row_block_dim();
        let border_dim = self.factored_border_dim();
        if grad_ext_coord.len() != n * q || grad_beta.len() != border_dim {
            return Ok(raw_grad_norm_sq);
        }
        let mut residual = Array1::<f64>::zeros(grad_ext_coord.len() + grad_beta.len());
        for i in 0..grad_ext_coord.len() {
            residual[i] = grad_ext_coord[i];
        }
        let beta_base = grad_ext_coord.len();
        for i in 0..grad_beta.len() {
            residual[beta_base + i] = grad_beta[i];
        }
        let quotient = self.quotient_residual_norm_sq(residual, penalized_gram_scale)?;
        Ok(if quotient.is_finite() {
            quotient.max(0.0).min(raw_grad_norm_sq)
        } else {
            raw_grad_norm_sq
        })
    }

    pub(crate) fn quotient_gradient_norm_from_system(
        &self,
        sys: &ArrowSchurSystem,
        raw_grad_norm_sq: f64,
        penalized_gram_scale: &[f64],
    ) -> f64 {
        let n = self.n_obs();
        let q = self.assignment.row_block_dim();
        let dense_len = n.saturating_mul(q);
        let mut grad_ext_coord = Array1::<f64>::zeros(dense_len);
        let mut dense_layout_ok = sys.rows.len() == n && sys.row_offsets.len() == n + 1;
        if dense_layout_ok {
            // Same dense product chart as the quotient basis: a hard-TopK row is
            // expanded into its dense slot, never copied at its compact offset
            // (#2228).
            let compact_layout = self.last_row_layout.as_ref();
            let mut full_row = vec![0.0_f64; q];
            for (row_idx, row) in sys.rows.iter().enumerate() {
                let base = sys.row_offsets[row_idx];
                let di = sys.row_dims[row_idx];
                if row.gt.len() < di {
                    dense_layout_ok = false;
                    break;
                }
                match compact_layout {
                    Some(layout) => {
                        if di != layout.row_q_active(row_idx) {
                            dense_layout_ok = false;
                            break;
                        }
                        let compact_row: Vec<f64> = row.gt.iter().take(di).copied().collect();
                        layout.expand_row(row_idx, &compact_row, &mut full_row);
                        for axis in 0..q {
                            grad_ext_coord[row_idx * q + axis] = full_row[axis];
                        }
                    }
                    None => {
                        if base + di > dense_len {
                            dense_layout_ok = false;
                            break;
                        }
                        for axis in 0..di {
                            grad_ext_coord[base + axis] = row.gt[axis];
                        }
                    }
                }
            }
        }
        let raw_grad_norm = raw_grad_norm_sq.sqrt();
        if dense_layout_ok {
            self.quotient_gradient_norm_sq(
                grad_ext_coord.view(),
                sys.gb.view(),
                raw_grad_norm_sq,
                penalized_gram_scale,
            )
            .map(|v| v.sqrt())
            .unwrap_or(raw_grad_norm)
        } else {
            raw_grad_norm
        }
    }

    /// #976 Layer-1 guard ledger for the most recent joint fit (empty when no
    /// atom ever breached the active-mass floor). A terminal event here is the
    /// canonical death-proposal feed for the structure search.
    pub fn collapse_events(&self) -> &[CollapseEvent] {
        &self.collapse_events
    }

    /// #1023 final same-state dictionary guard.
    ///
    /// Record terminal [`CollapseEvent`]s only when the shared structural
    /// verdict proves all gated decoder signals numerically vanished or #2362's
    /// union-output-subspace arm fires. Training EV is payload telemetry, never
    /// the decision. Reconstruction, assignments, Grams, and decoder frames are
    /// derived internally from the same `self + target + rho` state.
    pub(crate) fn record_fit_data_collapse_if_needed(
        &mut self,
        target: ArrayView2<'_, f64>,
        rho: &SaeManifoldRho,
        iteration: usize,
    ) -> Result<bool, String> {
        let (n, p) = target.dim();
        if n == 0 || p == 0 || self.k_atoms() == 0 {
            return Ok(false);
        }
        let atom_count = self.k_atoms();
        let verdict = self.dictionary_collapse_verdict(target, rho, None)?;
        if let Some(reason) = verdict.proof_unavailable_reason() {
            return Err(format!(
                "SaeManifoldTerm::record_fit_data_collapse_if_needed: \
                 decoder-vanishing proof unavailable: {reason}"
            ));
        }
        if !verdict.degenerate(atom_count) {
            return Ok(false);
        }

        let assignments = self.assignment.try_assignments()?;
        let event_floor = verdict.collapse_event_floor(atom_count).ok_or_else(|| {
            "collapse verdict was degenerate without a certified event boundary".to_string()
        })?;
        let mut collapsed_active_atom = false;
        for atom in 0..atom_count {
            let active_mass = assignments
                .column(atom)
                .iter()
                .copied()
                .fold(0.0_f64, f64::max);
            if active_mass == 0.0 {
                continue;
            }
            collapsed_active_atom = true;
            let already_terminal = self
                .collapse_events
                .iter()
                .any(|e| e.atom == atom && e.action == CollapseAction::Terminal);
            if already_terminal {
                continue;
            }
            self.collapse_events.push(CollapseEvent {
                iteration,
                atom,
                // Historical field name; final collapse events carry the
                // reconstruction EV as diagnostic payload.
                max_active_mass: verdict.explained_variance,
                // Vanishing arm: the signal boundary derived from the residual
                // roundoff envelope. Structural arm: rank-matched random-subspace reach.
                floor: event_floor,
                action: CollapseAction::Terminal,
            });
        }
        Ok(collapsed_active_atom)
    }

    /// The most recent curvature-homotopy entry walk outcome (#1007), or `None`
    /// when no walk has run on this term. Read off the fitted term so the
    /// arrival / bifurcation / collapse outcome is observable.
    pub(crate) fn curvature_walk_report(&self) -> Option<&CurvatureWalkReport> {
        self.curvature_walk_report.as_ref()
    }

    /// Per-row reconstruction residual `r_i = fitted_i − z_i` of the current
    /// `(gates, coords, decoder)` state against `target`, in the term's native
    /// `(n, p)` layout. The curvature-homotopy predictor (#1007) contracts this
    /// against `∂Φ/∂η` to form the data-fit half of `∂g_β/∂η`.
    pub(crate) fn reconstruction_residual(
        &self,
        target: ArrayView2<'_, f64>,
        rho: &SaeManifoldRho,
    ) -> Result<Array2<f64>, String> {
        let fitted = self.try_fitted_for_rho(rho)?;
        if fitted.dim() != target.dim() {
            return Err(format!(
                "SaeManifoldTerm::reconstruction_residual: fitted {:?} != target {:?}",
                fitted.dim(),
                target.dim()
            ));
        }
        Ok(&fitted - &target)
    }

    /// #976 Layer-1 guard 3: the per-atom active-mass floor, checked once per
    /// accepted outer iteration of the joint fit.
    ///
    /// The collapse statistic is each atom's MAXIMUM assignment mass over rows
    /// (the per-atom max mass, not mean, is the collapse statistic). A breach is
    /// answered with a gate-logit re-seed — once per atom per fit
    /// ([`SAE_ATOM_COLLAPSE_RESEED_BUDGET`]) — and recorded as a
    /// [`CollapseEvent`]; a breach after the budget is recorded once as
    /// terminal and otherwise left alone: at that point the collapse is the
    /// objective's (local) verdict at the current hyperparameters, and the
    /// keep-or-kill decision belongs to the evidence-gated structure search,
    /// not to an inner-loop heuristic. Observable events, never silent deaths,
    /// never fit errors.
    pub(crate) fn enforce_active_mass_guard(
        &mut self,
        iteration: usize,
        rho: Option<&SaeManifoldRho>,
    ) -> Result<(), String> {
        let n = self.n_obs();
        let k = self.k_atoms();
        if n == 0 || k == 0 {
            return Ok(());
        }
        let mut max_mass = vec![0.0_f64; k];
        // #1557 — reuse a single K-sized scratch row across all N rows; only
        // `a[atom]` is read per row (alias-free reuse).
        let mut a = vec![0.0_f64; k];
        for row in 0..n {
            match rho {
                Some(_) => self.assignment.try_assignments_row_into(row, &mut a),
                None => self
                    .assignment
                    .try_assignments_row(row)
                    .map(|row_a| a.copy_from_slice(row_a.as_slice().expect("contiguous row"))),
            }
            .map_err(|e| format!("SaeManifoldTerm::enforce_active_mass_guard: {e}"))?;
            for atom in 0..k {
                if a[atom] > max_mass[atom] {
                    max_mass[atom] = a[atom];
                }
            }
        }
        // The per-atom collapse statistic is each atom's MAXIMUM assignment mass
        // over rows; an atom whose strongest gate has fallen below the active-mass
        // floor has lost all material support and must be re-seeded. The floor is
        // the production trust threshold ([`SAE_TRUST_ACTIVE_MASS_FLOOR`]) — the
        // same bar the atom-lens uses to decide an atom carries usable signal.
        // (A blind `max_mass.is_finite()` test does NOT detect this: a gate-
        // collapsed atom still has a finite, merely tiny, max mass, so a finiteness
        // check waves the exact #976 mass-collapse mode straight through.)
        let active_mass_floor = crate::inference::atom_lens::SAE_TRUST_ACTIVE_MASS_FLOOR;
        for atom in 0..k {
            // Healthy atom: its strongest gate clears the floor. A non-finite max
            // mass fails `>= floor` and so is treated as a breach (correctly).
            if max_mass[atom] >= active_mass_floor {
                continue;
            }
            let reseeds_used = self
                .collapse_events
                .iter()
                .filter(|e| e.atom == atom && e.action == CollapseAction::Reseeded)
                .count();
            if reseeds_used < SAE_ATOM_COLLAPSE_RESEED_BUDGET {
                self.reseed_collapsed_atom_logits(atom);
                self.collapse_events.push(CollapseEvent {
                    iteration,
                    atom,
                    max_active_mass: max_mass[atom],
                    floor: active_mass_floor,
                    action: CollapseAction::Reseeded,
                });
            } else {
                let already_terminal = self
                    .collapse_events
                    .iter()
                    .any(|e| e.atom == atom && e.action == CollapseAction::Terminal);
                if !already_terminal {
                    self.collapse_events.push(CollapseEvent {
                        iteration,
                        atom,
                        max_active_mass: max_mass[atom],
                        floor: active_mass_floor,
                        action: CollapseAction::Terminal,
                    });
                }
            }
        }
        Ok(())
    }

    /// Re-seed one collapsed atom's gate logits to the mode-appropriate
    /// neutral that restores material support — the data-fit term can then
    /// hold the atom active iff it carries signal. Latent coordinates are
    /// deliberately left untouched: gate-driven collapse kills the support,
    /// not the (still data-adjacent) coordinates, and a coordinate re-seed
    /// would discard exactly the warm state that makes the second chance
    /// cheap.
    pub(crate) fn reseed_collapsed_atom_logits(&mut self, atom: usize) {
        let n = self.n_obs();
        match self.assignment.mode {
            AssignmentMode::Softmax { .. } => {
                // Tie the re-seeded atom with each row's current winner so it
                // re-enters the simplex at parity instead of inheriting a
                // saturated deficit.
                for row in 0..n {
                    let row_max = self
                        .assignment
                        .logits
                        .row(row)
                        .iter()
                        .copied()
                        .fold(f64::NEG_INFINITY, f64::max);
                    self.assignment.logits[[row, atom]] =
                        if row_max.is_finite() { row_max } else { 0.0 };
                }
                canonicalize_softmax_logits(&mut self.assignment.logits);
            }
            AssignmentMode::OrderedBetaBernoulli { .. } => {
                // σ(0/τ) = ½ — the sigmoid gate's neutral point.
                for row in 0..n {
                    self.assignment.logits[[row, atom]] = 0.0;
                }
            }
            AssignmentMode::ThresholdGate {
                temperature,
                threshold,
            } => {
                // One temperature unit above the smooth gate center:
                // just-active, inside the smooth transition band.
                for row in 0..n {
                    self.assignment.logits[[row, atom]] = threshold + temperature;
                }
            }
            AssignmentMode::TopK { .. } => {
                // The support is a deterministic top-k of the ROUTING logits, so
                // "re-seed to neutral" means routing parity: tie the atom with
                // each row's current winner so the next support refresh can admit
                // it wherever it carries signal (the analogue of the Softmax
                // parity re-seed, without any simplex canonicalization).
                for row in 0..n {
                    let row_max = self
                        .assignment
                        .logits
                        .row(row)
                        .iter()
                        .copied()
                        .fold(f64::NEG_INFINITY, f64::max);
                    self.assignment.logits[[row, atom]] =
                        if row_max.is_finite() { row_max } else { 0.0 };
                }
            }
        }
    }

    /// #2015 decoder-scaling-gauge fix (the inner-solve stability keystone).
    ///
    /// The joint `(t, β)` reconstruction is invariant under the per-atom amplitude
    /// gauge `a_k·B_k` (assignment mass × decoder): a DYING atom whose mass
    /// `a_{ik} → 0` can send its decoder `B_k → ∞` with the product `a_k·B_k` —
    /// hence the reconstruction and the whole penalized objective — UNCHANGED, so
    /// the Armijo line search happily accepts it (the objective is flat along the
    /// gauge). But the KKT stationarity gradient with respect to the assignment
    /// logit / coordinate is proportional to `Φᵀ B_k`, so an unbounded decoder
    /// makes `‖g‖` EXPLODE while the fit stays objective-good — measured in the
    /// #2015 probe as `‖g‖ = 2.887e8` at a decoder norm of `1.6e11` (objective
    /// flat at ~40, coordinates modest, no reseed), a spurious non-stationarity the
    /// inner solve then has to grind back down over many iterations (the real
    /// 600-row `qwen_real_activation_behavior_fit` stall). The coordinate-gauge
    /// quotient `‖Π⊥null g‖` does NOT capture this DECODER-amplitude gauge (a
    /// different flat direction), which is why raw ≈ quotient at the stall.
    ///
    /// This re-gauges any atom whose decoder norm has run past the dictionary's
    /// robust scale back ONTO that scale, moving the reciprocal factor into the
    /// softmax logits so the physical contribution `a_k·B_k` is preserved. In the
    /// dying-atom limit `a_{ik} ≪ 1` — exactly where the runaway lives — the
    /// softmax normalizer is unchanged by a shift in one column, so `z_{·k} +=
    /// ln s` reproduces `a_k → s·a_k` and the compensation is EXACT. The caller
    /// applies this inside the objective-guarded retraction hook, which reverts it
    /// if it perturbs the objective, so it is safe for any atom. Bounding the
    /// decoder norm bounds the gradient.
    ///
    /// Reuses the collapse guard's robust MEDIAN scale and its single ratio
    /// constant: an atom fires when its norm exceeds `median /
    /// SAE_ATOM_DECODER_NORM_COLLAPSE_RATIO` — the exact MIRROR of the collapse
    /// floor `SAE_ATOM_DECODER_NORM_COLLAPSE_RATIO · median` — and is re-gauged
    /// back to the median (the same robust scale the collapse arm reseeds onto). No
    /// new tuning knob. Softmax-only: other assignment modes have no free
    /// multiplicative amplitude to absorb the scale, so `z += ln s` would not
    /// reproduce `a → s·a` there. Skipped when decoder frames are active (a
    /// factored-frame decoder must not be rescaled out from under its frame — the
    /// same conservative choice `refit_decoder_least_squares` makes). K=1 is a
    /// strict no-op: mass ≡ 1 (data-fit-pins the scale) and there is no peer
    /// median.
    pub(crate) fn fix_decoder_scale_gauge(&mut self) -> Result<(), String> {
        let k = self.k_atoms();
        if k < 2 || self.frames_active() {
            return Ok(());
        }
        if !matches!(self.assignment.mode, AssignmentMode::Softmax { .. }) {
            return Ok(());
        }
        let norms: Vec<f64> = self
            .atoms
            .iter()
            .map(|atom| atom.contribution_frobenius_scale())
            .collect();
        let mut sorted = norms.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median = if k % 2 == 1 {
            sorted[k / 2]
        } else {
            0.5 * (sorted[k / 2 - 1] + sorted[k / 2])
        };
        if !(median > 0.0) {
            return Ok(());
        }
        let ceiling = median / SAE_ATOM_DECODER_NORM_COLLAPSE_RATIO;
        let n = self.n_obs();
        let mut any_regauged = false;
        for atom in 0..k {
            if !(norms[atom] > ceiling) {
                continue;
            }
            // Re-gauge the runaway decoder back to the robust median scale and put
            // the reciprocal into the logits so `a_k·B_k` is preserved.
            let s = norms[atom] / median;
            if !(s.is_finite() && s > 1.0) {
                continue;
            }
            self.atoms[atom]
                .decoder_coefficients_mut()
                .mapv_inplace(|v| v / s);
            let ln_s = s.ln();
            for row in 0..n {
                self.assignment.logits[[row, atom]] += ln_s;
            }
            any_regauged = true;
        }
        if any_regauged {
            canonicalize_softmax_logits(&mut self.assignment.logits);
        }
        Ok(())
    }

    /// #976 Layer-1 guard (decoder arm): the per-atom **decoder-norm** floor,
    /// checked once per accepted outer iteration of the joint K>1 fit.
    ///
    /// The gate-mass guard ([`Self::enforce_active_mass_guard`]) catches an atom
    /// whose *assignment* support vanished, but it is blind to the real-data K>1
    /// failure (#853/#976 class) where the assignment gates stay spread across
    /// rows yet every atom's *decoder* `B_k` collapses to ≈0. A zero decoder
    /// decodes nothing, so the dictionary explains nothing (EV≈0) and every
    /// per-row coordinate Hessian `H_tt` — whose curvature is carried by `Φ·B`
    /// — goes rank-deficient at once, surfacing as the `0 → K·n` evidence
    /// gauge-deflation jump that aborts `penalized_quasi_laplace_criterion`. The decoder-norm guard
    /// closes that blind spot.
    ///
    /// The collapse statistic is each atom's decoder Frobenius norm as a RATIO
    /// to the dictionary's MEDIAN decoder norm (scale-free: a uniformly small
    /// but well-conditioned decoder never trips it; only an atom that has fallen
    /// far behind its peers does). A breach is answered, within the SAME shared
    /// per-atom budget as the mass guard, by re-diversifying the atom's latent
    /// coordinates onto a distinct, currently-unexplained direction of the
    /// reconstruction residual and re-fitting all decoders by joint least
    /// squares so the reseeded atom claims real signal rather than re-collapsing
    /// — then recorded as a [`CollapseEvent`]. After the budget a breach is
    /// recorded once as terminal and left for the evidence-gated structure
    /// search, exactly like the mass arm.
    ///
    /// **K=1 is a strict no-op**: with a single atom there is no peer to fall
    /// behind, the median equals the atom's own norm, the ratio is exactly `1`,
    /// and the early return below fires before any state is touched. The K=1
    /// fit path is therefore byte-for-byte unchanged.
    pub(crate) fn enforce_decoder_norm_guard(
        &mut self,
        target: ArrayView2<'_, f64>,
        iteration: usize,
        rho: &SaeManifoldRho,
        target_col_stats: Option<&TargetCenteredColStats>,
    ) -> Result<(), String> {
        let n = self.n_obs();
        let k = self.k_atoms();
        // A single atom has no dictionary peer to be distinct from, so the
        // decoder-incoherence failure mode this guard catches cannot exist;
        // returning here keeps the K=1 path untouched.
        if n == 0 || k < 2 {
            return Ok(());
        }
        let norms: Vec<f64> = self
            .atoms
            .iter()
            .map(|atom| atom.contribution_frobenius_scale())
            .collect();
        // Median physical decoder norm: the robust dictionary scale.
        let mut sorted = norms.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median = if k % 2 == 1 {
            sorted[k / 2]
        } else {
            0.5 * (sorted[k / 2 - 1] + sorted[k / 2])
        };
        // No usable scale (every decoder is ≈0). At ENTRY (iteration 0) this is the
        // cold-start zero seed — the joint solve has not placed any signal yet, so
        // there is nothing to be "behind"; defer to the mass guard / inner solve
        // rather than reseed against an all-zero reference.
        //
        // #2027: at iteration > 0 a zero median is NOT cold — the joint solve has
        // run and still left every decoder vanished. Fall through: the relative
        // floor is zero, so `breached` remains empty, and the same-state absolute
        // arm below can certify disappearance from the gated signal itself.
        if !(median > 0.0) && iteration == 0 {
            return Ok(());
        }
        let floor = SAE_ATOM_DECODER_NORM_COLLAPSE_RATIO * median;
        let mut breached: Vec<usize> = Vec::new();
        for atom in 0..k {
            if norms[atom] < floor {
                breached.push(atom);
            }
        }
        if breached.is_empty() {
            // The median-relative test found no atom "behind" its peers, but the
            // whole dictionary can still have co-collapsed: every decoder can
            // disappear together, collapsing the median with them, or the #2362
            // union-output-span arm can prove that the atoms merged structurally.
            //
            // Never apply this absolute arm at iteration zero. That state is a
            // cold seed, not evidence that an optimization basin is stalled. Once
            // an accepted step exists, make the hard decision from the actual
            // gated decoder signal and the live union output span. Training EV is
            // retained only to order and report basin candidates.
            if iteration == 0 {
                return Ok(());
            }
            let verdict = self.dictionary_collapse_verdict(target, rho, target_col_stats)?;
            if let Some(reason) = verdict.proof_unavailable_reason() {
                return Err(format!(
                    "SaeManifoldTerm::enforce_decoder_norm_guard: \
                     decoder-vanishing proof unavailable: {reason}"
                ));
            }
            let ev = verdict.explained_variance;
            // A healthy dictionary's structural coherence is the question
            // [`Self::enforce_structural_coherence_guard`] asks of the same
            // accepted iterate right after this guard; the diagnostic-only scan
            // that repeated it here (gam#2731) is gone.
            if !verdict.degenerate(k) {
                return Ok(());
            }
            let collapse_event_floor = verdict.collapse_event_floor(k).ok_or_else(|| {
                "degenerate dictionary verdict omitted its certified boundary".to_string()
            })?;
            let max_signal_upper_bound = verdict
                .decoder_vanishing
                .max_signal_upper_bound()
                .ok_or_else(|| {
                    "certified decoder-vanishing verdict omitted signal bounds".to_string()
                })?;
            let residual_roundoff_floor = verdict
                .decoder_vanishing
                .residual_roundoff_floor()
                .ok_or_else(|| {
                    "certified decoder-vanishing verdict omitted its roundoff floor".to_string()
                })?;
            let residual_scale_upper = verdict
                .decoder_vanishing
                .residual_scale_upper()
                .ok_or_else(|| {
                    "certified decoder-vanishing verdict omitted its residual scale".to_string()
                })?;
            let signal_vanish_boundary = verdict
                .decoder_vanishing
                .signal_vanish_boundary()
                .ok_or_else(|| {
                    "certified decoder-vanishing verdict omitted its signal boundary".to_string()
                })?;
            let collapse_arm = if verdict.all_decoders_vanished(k) {
                "all gated decoder signals vanished at floating-point resolution"
            } else {
                "the decoder union output span collapsed structurally"
            };
            // #1026 keep-best multi-start: the current (pre-reseed) state is a
            // candidate basin. A blind reseed can replace it with a STRICTLY worse
            // basin (real OLMo K=4: the seed explains EV 0.127 but successive
            // reseeds fall to −1.01), so before perturbing, retain this state as
            // the incumbent whenever its EV beats the best seen this optimization.
            // On budget exhaustion we restore the incumbent rather than leaving the
            // last (often catastrophic) reseed — a multi-start must never return a
            // basin worse than one it already visited.
            // #2081 — the incumbent comparison prices reconstruction EV FIRST and,
            // at (near-)equal EV, breaks the tie on coordinate uniformity: EV
            // provably does not certify the coordinate, so a reseed that ties on EV
            // but reads a more uniform angle is the better basin.
            let candidate_uniformity = self.coordinate_uniformity_aggregate()?;
            let prefer = match self.best_cocollapse_incumbent.as_ref() {
                None => ev.is_finite(),
                Some((best_ev, best_uniformity, _)) => prefer_candidate_basin(
                    ev,
                    candidate_uniformity,
                    *best_ev,
                    *best_uniformity,
                    SAE_FINAL_EV_DEGRADATION_TOL,
                ),
            };
            if prefer {
                self.best_cocollapse_incumbent =
                    Some((ev, candidate_uniformity, self.snapshot_mutable_state()));
            }
            // Co-collapsed numerically or structurally. Reseed ALL atoms from the
            // residual — keeping no "anchor", because the same-state proof says
            // there is no distinct healthy atom worth anchoring. The two properties
            // an anchor was meant to provide are already supplied by the residual
            // seeding itself:
            // (1) the residual is computed from the current (degenerate) fit, so
            // with EV≈0 it is ≈ the target and therefore non-degenerate; and
            // (2) `reseed_atoms_from_residual` gives each atom slot its OWN chart
            // functions (its own worst rows, or its own harmonic combination), so
            // the set cannot re-symmetrise into one basin in a single step.
            // Reseeding all K onto K distinct chart functions is the
            // maximal-diversity multi-start — the strongest basin break available.
            //
            // Budget: a SINGLE maximal-diversity reseed still cannot always break a
            // K≥3 basin — one freshly-diversified start can re-symmetrise back into
            // a shared basin under the joint LSQ refit (#1117 K>1 robustness:
            // identical (K=3, seed) flipped EV≈0.40 ↔ 0.00 across runs). This arm
            // is therefore a bounded DICTIONARY multi-start, NOT the per-atom
            // mass-guard loop: each retry recomputes the residual from the
            // (still-degenerate) current fit and seeds onto the NEW distinct PCs, so
            // successive attempts explore genuinely different basins rather than
            // fighting the optimizer over one atom. It gets its OWN budget
            // (`SAE_DICTIONARY_COCOLLAPSE_RESEED_BUDGET`), distinct from the
            // per-atom `SAE_ATOM_COLLAPSE_RESEED_BUDGET` (which stays 1 for the
            // reasons in its doc). The branch is a no-op unless the same-state
            // proof above establishes numerical or structural disappearance.
            if self.dictionary_cocollapse_reseeds >= SAE_DICTIONARY_COCOLLAPSE_RESEED_BUDGET {
                // Multi-start budget spent. #1026: restore the BEST basin seen
                // across all reseeds (including the original seed) before giving up
                // — the current state is the last reseed, which the keep-best
                // ledger may show was strictly worse than an earlier attempt. This
                // converts the catastrophic-last-reseed outcome (EV −1.01) back to
                // the best basin found (EV 0.127), so the evidence-gated structure
                // search ranks the dictionary's real best, not its worst attempt.
                if let Some((best_ev, best_uniformity, best_state)) =
                    self.best_cocollapse_incumbent.take()
                {
                    // #2081 — restore the incumbent when it is the better basin under
                    // the same EV-then-uniformity ordering used to bank it: strictly
                    // higher EV, or (near-)equal EV with a more uniform coordinate.
                    let current_uniformity = self.coordinate_uniformity_aggregate()?;
                    if prefer_candidate_basin(
                        best_ev,
                        best_uniformity,
                        ev,
                        current_uniformity,
                        SAE_FINAL_EV_DEGRADATION_TOL,
                    ) {
                        self.restore_mutable_state(&best_state)?;
                        log::debug!(
                            "SaeManifoldTerm: dictionary co-collapse multi-start budget spent; \
                             restoring best basin (EV={best_ev:.4}) over last reseed (EV={ev:.4})"
                        );
                    }
                }
                // Multi-start budget spent: record a terminal event for each atom
                // once and leave the keep-or-kill verdict to the evidence-gated
                // structure search, exactly as the per-atom arm does on its budget.
                for atom in 0..k {
                    let already_terminal = self
                        .collapse_events
                        .iter()
                        .any(|e| e.atom == atom && e.action == CollapseAction::Terminal);
                    if !already_terminal {
                        self.collapse_events.push(CollapseEvent {
                            iteration,
                            atom,
                            max_active_mass: ev,
                            floor: collapse_event_floor,
                            action: CollapseAction::Terminal,
                        });
                    }
                }
                return Ok(());
            }
            self.dictionary_cocollapse_reseeds += 1;
            log::debug!(
                "SaeManifoldTerm: dictionary co-collapse ({collapse_arm}; EV telemetry={ev:.4}, \
                 max gated-signal upper bound={max_signal_upper_bound:.3e}, residual scale \
                 upper bound={residual_scale_upper:.3e}, residual roundoff floor=\
                 {residual_roundoff_floor:.3e}, derived signal boundary=\
                 {signal_vanish_boundary:.3e}) with no relative-norm breach; \
                 reseeding all {k} atoms from the residual (dictionary multi-start \
                 {}/{SAE_DICTIONARY_COCOLLAPSE_RESEED_BUDGET}: total co-collapse, no atom \
                 carries material signal to anchor)",
                self.dictionary_cocollapse_reseeds
            );
            let all: Vec<usize> = (0..k).collect();
            // Each multi-start RETRY reads FRESH chart functions: the next block of
            // worst-reconstructed rows, or the next generic combination of the
            // residual graph's harmonics. Without this rotation every retry re-reads
            // the same chart functions — the residual is ≈ the target on every
            // co-collapsed attempt — so the joint LSQ relaxes back into the SAME
            // degenerate basin and the budget-N multi-start is N IDENTICAL attempts
            // (the K=3 coin-flip). `dictionary_cocollapse_reseeds` was just
            // incremented to this attempt's 1-based count, so the 0-based retry is
            // `… − 1`.
            let retry = self.dictionary_cocollapse_reseeds.saturating_sub(1);
            self.reseed_atoms_from_residual(&all, target, rho, retry)?;
            for atom in 0..k {
                self.reseed_collapsed_atom_logits(atom);
                self.collapse_events.push(CollapseEvent {
                    iteration,
                    atom,
                    max_active_mass: ev,
                    floor: collapse_event_floor,
                    action: CollapseAction::Reseeded,
                });
            }
            // #2027 — a GREEDY DISJOINT-SUBSPACE (matching-pursuit) decoder refit
            // REPLACES the joint least-squares refit here. The joint refit's
            // minimum-norm solution re-spreads the leading residual direction across
            // atoms at the near-degenerate co-collapsed Gram, undoing the disjoint
            // coordinate reseed above; the deflation refit instead makes each atom
            // claim residual variance no other atom already took, so the dictionary
            // cannot re-collapse onto one shared direction in a single refit. The
            // freshly-fit decoders are consistent with the reseeded gates (the LSQ was
            // solved AT those gates), so the reconstruction EV strictly improves over
            // the degenerate incumbent — the keep-best multi-start below then banks or
            // restores it as usual.
            self.refit_decoder_sequential_deflation(target)?;
            // #2082 anchor-then-refit: with disjoint decoders now placed, pin each row
            // (softly) to the atom that best explains it, THEN re-fit the decoders AT
            // the anchored gates so decoders and gates stay consistent (anchoring after
            // a single refit desyncs them and degrades EV — the ordering is what makes
            // the anchor safe). Gives each atom a stable territory the outer Newton
            // descent starts from, without breaking the reseed-improves-EV contract.
            self.anchor_logits_to_residual_ownership(target)?;
            self.refit_decoder_sequential_deflation(target)?;
            // #2089 — enforce the #1026 keep-best contract on the STATE between
            // reseeds, not only at budget exhaustion. A reseed refit at the
            // near-singular co-collapsed Gram can return a huge-norm decoder
            // least-squares solution whose reconstruction EV plunges catastrophically
            // below the incumbent (observed −0.0004 → −2.33 → −625 across successive
            // reseeds on a tiny circle fit over featureless input). If that blown-up
            // state is allowed to PERSIST it becomes the base the NEXT multi-start
            // reseed computes its residual from, so `residual = target − (huge fit)`
            // grows geometrically and the "residual ≈ target" invariant every reseed
            // relies on (see the reseed rationale above) is violated — the bounded
            // multi-start degenerates into a runaway whose blown-up decoders also
            // corrupt the outer penalized quasi-Laplace score, and the host process is SIGKILLed
            // (OOM / watchdog, exit 137) before any model or error is returned.
            //
            // A reseed is therefore RETAINED only when it is the new best basin under
            // the SAME EV-then-uniformity ordering used to bank the incumbent
            // ([`prefer_candidate_basin`]); otherwise restore the incumbent so the
            // next distinct-subspace retry (a fresh `retry`) reads the clean
            // degenerate residual rather than a spiralling one. This never blocks a
            // genuine basin break — an improving reseed clears the guard and is kept,
            // exactly as the #2027 disjoint-signal fixtures require — and it is inert
            // on any fit that never co-collapses (this whole arm is gated on
            // `dictionary_degenerate`). The reseed budget is still consumed on every attempt,
            // so the multi-start terminates as designed; the numerics simply can no
            // longer spiral into a non-finite / catastrophic-negative EV.
            let revert_to_incumbent = if let Some((incumbent_ev, incumbent_uniformity, _)) =
                self.best_cocollapse_incumbent.as_ref()
            {
                let incumbent_ev = *incumbent_ev;
                let incumbent_uniformity = *incumbent_uniformity;
                let reseeded_ev =
                    self.dictionary_reconstruction_ev_maybe(target, rho, target_col_stats)?;
                let reseeded_uniformity = self.coordinate_uniformity_aggregate()?;
                !prefer_candidate_basin(
                    reseeded_ev,
                    reseeded_uniformity,
                    incumbent_ev,
                    incumbent_uniformity,
                    SAE_FINAL_EV_DEGRADATION_TOL,
                )
            } else {
                false
            };
            if revert_to_incumbent {
                // `take` releases the shared borrow of `best_cocollapse_incumbent` so
                // the mutable restore can run, then the incumbent is banked again for
                // the budget-exhaustion arm and any later reseed.
                let incumbent = self.best_cocollapse_incumbent.take();
                if let Some((_, _, ref state)) = incumbent {
                    self.restore_mutable_state(state)?;
                }
                self.best_cocollapse_incumbent = incumbent;
            }
            return Ok(());
        }
        // Decide which breached atoms still have reseed budget (recording a
        // Reseeded or Terminal collapse event for each), then reseed the budgeted
        // set from the residual in ONE pass. Reseeding each atom on its own would
        // collide simultaneously-collapsed atoms onto the same residual direction
        // and re-collapse them, so the batch seed (its own chart functions per
        // atom slot) is what actually breaks the basin.
        let mut to_reseed: Vec<usize> = Vec::new();
        for &atom in &breached {
            let reseeds_used = self
                .collapse_events
                .iter()
                .filter(|e| e.atom == atom && e.action == CollapseAction::Reseeded)
                .count();
            if reseeds_used < SAE_ATOM_COLLAPSE_RESEED_BUDGET {
                to_reseed.push(atom);
                self.collapse_events.push(CollapseEvent {
                    iteration,
                    atom,
                    max_active_mass: norms[atom] / median,
                    floor: SAE_ATOM_DECODER_NORM_COLLAPSE_RATIO,
                    action: CollapseAction::Reseeded,
                });
            } else {
                let already_terminal = self
                    .collapse_events
                    .iter()
                    .any(|e| e.atom == atom && e.action == CollapseAction::Terminal);
                if !already_terminal {
                    self.collapse_events.push(CollapseEvent {
                        iteration,
                        atom,
                        max_active_mass: norms[atom] / median,
                        floor: SAE_ATOM_DECODER_NORM_COLLAPSE_RATIO,
                        action: CollapseAction::Terminal,
                    });
                }
            }
        }
        if !to_reseed.is_empty() {
            // Per-atom breach arm: a single budgeted reseed from the residual — no
            // multi-start rotation (retry 0).
            self.reseed_atoms_from_residual(&to_reseed, target, rho, 0)?;
            for &atom in &to_reseed {
                self.reseed_collapsed_atom_logits(atom);
            }
            // One joint least-squares decoder refit at the re-diversified state
            // gives every atom — the reseeded ones especially — a fresh,
            // non-degenerate decoder that distributes the available signal across
            // the dictionary. Cheap (one n×ΣM_k design solve), run at most once
            // per outer iteration, only when an atom actually breached.
            self.refit_decoder_least_squares_at_current_state(target, Some(rho))?;
        }
        Ok(())
    }

    /// Fraction of the centered target variance the current dictionary explains
    /// (`EV = 1 − ‖fitted − target‖² / ‖target − mean‖²`). Collapse guards use
    /// this only as telemetry and basin ordering; hard disappearance is decided
    /// from gated signal and structural evidence. Column means use Welford's
    /// running update so a huge-but-finite target column cannot overflow the
    /// total-sum-of-squares.
    pub(crate) fn dictionary_reconstruction_ev(
        &self,
        target: ArrayView2<'_, f64>,
        rho: &SaeManifoldRho,
    ) -> Result<f64, String> {
        self.dictionary_reconstruction_ev_maybe(target, rho, None)
    }

    /// [`Self::dictionary_reconstruction_ev`] with an optional PRECOMPUTED target
    /// variance. `precomputed = Some(stats)` reuses the once-per-fit centered
    /// total-sum-of-squares instead of re-reducing the full `n × p` target
    /// (`None` reproduces the historical inline reduction bit-for-bit). Only the
    /// residual sum-of-squares — which depends on the CURRENT dictionary state —
    /// is recomputed per call; the target variance is a fit invariant.
    pub(crate) fn dictionary_reconstruction_ev_maybe(
        &self,
        target: ArrayView2<'_, f64>,
        rho: &SaeManifoldRho,
        precomputed: Option<&TargetCenteredColStats>,
    ) -> Result<f64, String> {
        let residual = self.reconstruction_residual(target, rho)?;
        let residual_energy = self.residual_energy_for_vanishing(residual.view())?;
        self.dictionary_reconstruction_ev_from_residual_sum_squares(
            residual_energy.sum_squares(),
            target,
            precomputed,
        )
    }

    /// EV reduction over an already-computed residual sum of squares. The
    /// same-state collapse verdict shares that positive reduction with its
    /// backward-error certificate, so the hot guard performs one reconstruction
    /// and one residual pass.
    fn dictionary_reconstruction_ev_from_residual_sum_squares(
        &self,
        ss_res: f64,
        target: ArrayView2<'_, f64>,
        precomputed: Option<&TargetCenteredColStats>,
    ) -> Result<f64, String> {
        if !(ss_res.is_finite() && ss_res >= 0.0) {
            return Err(format!(
                "dictionary reconstruction residual sum of squares must be finite and \
                 non-negative; got {ss_res}"
            ));
        }
        let owned;
        let ss_tot = match precomputed {
            Some(stats) => stats.ss_tot,
            None => {
                owned = TargetCenteredColStats::compute(target);
                owned.ss_tot
            }
        };
        if !(ss_tot > 0.0) {
            // A constant target has zero variance to explain; treat a zero
            // residual as fully explained and anything else as collapsed.
            return Ok(if ss_res > 0.0 { 0.0 } else { 1.0 });
        }
        Ok(1.0 - ss_res / ss_tot)
    }

    /// Reseed a set of collapsed atoms from the current reconstruction residual in
    /// one pass (#2023), through [`Self::reseed_charts_from_residual`]. Only the
    /// reseeded atoms' coordinates and basis caches move; decoders are left for the
    /// caller's refit.
    pub(crate) fn reseed_atoms_from_residual(
        &mut self,
        atoms: &[usize],
        target: ArrayView2<'_, f64>,
        rho: &SaeManifoldRho,
        retry: usize,
    ) -> Result<(), String> {
        if atoms.is_empty() {
            return Ok(());
        }
        let residual = self.reconstruction_residual(target, rho)?;
        self.reseed_charts_from_residual(atoms, residual.view(), retry)
    }

    /// Write reseed charts for `atoms` from `residual` in one pass (#2023).
    ///
    /// A set containing a circle, torus or sphere atom reads the graph-harmonic
    /// coordinates of the residual's kNN graph
    /// ([`topology_curved_seed_initial_coords`]); every other set, and any set whose
    /// graph is unavailable (fewer than four rows, or a degenerate graph), resamples
    /// from the worst-reconstructed data rows ([`sae_data_row_anchored_coords`]).
    /// Both constructions give atom slot `j` its own chart functions and move to
    /// fresh ones on each `retry`, so atoms that collapsed together are not re-planted
    /// on one direction. Neither reads a principal component of the residual: a
    /// co-collapsed dictionary leaves residual ≈ target, and its principal
    /// components are the same few leading directions on every retry.
    fn reseed_charts_from_residual(
        &mut self,
        atoms: &[usize],
        residual: ArrayView2<'_, f64>,
        retry: usize,
    ) -> Result<(), String> {
        let basis_kinds: Vec<SaeAtomBasisKind> = atoms
            .iter()
            .map(|&a| self.atoms[a].basis_kind().clone())
            .collect();
        let dims: Vec<usize> = atoms.iter().map(|&a| self.atoms[a].latent_dim()).collect();
        let n = self.n_obs();
        let (seeded, source) =
            match topology_curved_seed_initial_coords(residual, &basis_kinds, &dims, retry)? {
                Some(harmonic) => (harmonic, "kNN-graph harmonics"),
                None => (
                    sae_data_row_anchored_coords(residual, &basis_kinds, &dims, retry)?,
                    "worst-reconstructed rows",
                ),
            };
        // #2023 acceptance: every reseed names its source in the log, so a fit's
        // log shows directly that no principal component seeded a collapsed atom.
        log::debug!(
            "SaeManifoldTerm: reseeding {} collapsed atom(s) {atoms:?} from the residual's \
             {source} (retry {retry}); no principal component is read",
            atoms.len()
        );
        for (slot, &atom) in atoms.iter().enumerate() {
            let d = dims[slot];
            let mut flat = Array1::<f64>::zeros(n * d);
            for row in 0..n {
                for axis in 0..d {
                    flat[row * d + axis] = seeded[[slot, row, axis]];
                }
            }
            self.assignment.coords[atom].set_flat(flat.view());
            let coords = self.assignment.coords[atom].as_matrix();
            self.atoms[atom].refresh_basis(coords.view())?;
        }
        Ok(())
    }

    /// #2132 — is there residual structure ABOVE the measured noise floor for a
    /// co-collapse reseed to land on? The residual `target − current
    /// reconstruction` is what the WHOLE dictionary leaves uncovered; a collapsed
    /// (duplicate) atom should be reseeded onto it only when it carries real,
    /// distinct signal. If the residual is at the noise floor the collapsed atoms
    /// are genuinely REDUNDANT — nothing distinct is left to represent — so
    /// reseeding would only re-plant a duplicate onto noise (the reseed-duplication
    /// spiral). They are demoted (terminal) instead. This is the decidable,
    /// measured counterpart to the post-hoc disjoint-support detector that
    /// provably cannot separate duplication from benign tiling.
    ///
    /// The floor is MEASURED, not tuned. The residual output-Gram
    /// (`residualᵀ·residual`, `p×p`) eigenvalues are the per-direction residual
    /// energies; the leading direction carries signal iff it clears
    /// [`leading_direction_above_noise_floor`] — `lower-quartile · log2(#dirs)`, a
    /// robust-quantile Bonferroni floor whose noise estimate survives signal
    /// spanning up to ~3/4 of the (few) output directions.
    pub(crate) fn residual_has_uncovered_signal(
        &self,
        target: ArrayView2<'_, f64>,
        rho: &SaeManifoldRho,
    ) -> Result<bool, String> {
        let residual = self.reconstruction_residual(target, rho)?;
        self.residual_view_has_uncovered_signal(residual.view())
    }

    /// [`Self::residual_has_uncovered_signal`] on an EXPLICIT residual matrix.
    /// The whole-guard gate recomputes the residual from `rho`; the sequential
    /// co-collapse reseed instead peels the residual atom-by-atom and needs the
    /// SAME measured-noise-floor test on each intermediate remainder, so the
    /// floor logic lives here and both callers share it.
    fn residual_view_has_uncovered_signal(
        &self,
        residual: ArrayView2<'_, f64>,
    ) -> Result<bool, String> {
        if residual.nrows() == 0 || residual.ncols() == 0 {
            return Ok(false);
        }
        // `residualᵀ·residual` (p×p, PSD symmetric): its singular values ARE its
        // eigenvalues, i.e. the residual's per-direction energies (squared singular
        // values). p×p keeps the cost off `n` for the wide-output regime.
        let gram = fast_atb(&residual, &residual);
        let (_u, energies, _vt) = gram
            .svd(false, false)
            .map_err(|e| format!("residual_has_uncovered_signal: residual-Gram SVD failed: {e}"))?;
        let energies: Vec<f64> = energies
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .collect();
        // Each Gram entry sums `n` products, so formation moves every eigenvalue by at
        // most `γ_n·tr(G)` (Weyl, with `‖E‖₂ ≤ ‖E‖_F ≤ γ_n·‖R‖_F²`), and the SVD adds
        // `p·ε·σ_max ≤ γ_{2p}·tr(G)`. An energy within that band is rounding.
        let numerical_band =
            gam_linalg::roundoff::accumulation_growth(residual.nrows() + 2 * residual.ncols())
                * energies.iter().sum::<f64>();
        Ok(leading_direction_above_noise_floor(&energies, numerical_band))
    }

    /// #2132 — SEQUENTIAL-DEFLATION birth reseed for CURVED co-collapsed atoms.
    ///
    /// The co-collapse guard reseeds SEVERAL duplicate atoms in one call. Seeding
    /// them all from the SAME residual re-reads its one leading structure for
    /// every atom, so they re-collide immediately — distinct chart functions only
    /// help when the uncovered residual is high rank, but a co-collapsed dictionary
    /// typically leaves ONE low-rank structure uncovered. Peel instead: reseed atom
    /// 0's chart from the current residual
    /// ([`Self::reseed_charts_from_residual`]), fit its provisional gated decoder,
    /// SUBTRACT its fit, and seed atom 1 from what atom 0 left behind — the
    /// block-nursery sequential-composition principle, so each reborn atom charts
    /// a DISJOINT chunk of the uncovered residual. The measured noise-floor
    /// terminator ([`Self::residual_view_has_uncovered_signal`]) breaks the
    /// sequence the moment the peeled remainder hits the floor: the remaining
    /// duplicates carry nothing distinct, so reseeding them would only re-plant a
    /// duplicate onto noise. The provisional decoders exist only to deflate; the
    /// guard's subsequent [`Self::refit_decoder_sequential_deflation`] fits the
    /// final decoders on these freshly-separated charts. Returns the atoms
    /// actually reseeded (the prefix before the terminator fired).
    ///
    /// Seeds through the SHARED reseed entrypoint, so the curved reseed and the
    /// simultaneous reseed read the same chart functions; the disjointness
    /// MECHANISM (sequential deflation) is independent of the seed SOURCE (graph
    /// harmonics or data rows).
    pub(crate) fn reseed_curved_atoms_sequential_deflation(
        &mut self,
        atoms: &[usize],
        target: ArrayView2<'_, f64>,
        rho: &SaeManifoldRho,
    ) -> Result<Vec<usize>, String> {
        if atoms.is_empty() {
            return Ok(Vec::new());
        }
        let n = self.n_obs();
        let p = self.output_dim();
        if n == 0 || p == 0 {
            return Ok(Vec::new());
        }
        // Peel from the WHOLE-dictionary residual: the KEPT atoms' structure is
        // already subtracted, so each reborn atom charts a disjoint chunk of what
        // the dictionary as a whole leaves uncovered.
        let mut residual = self.reconstruction_residual(target, rho)?;
        let mut reseeded = Vec::new();
        for &atom in atoms {
            // Terminator: once the peeled remainder is at the measured noise floor
            // there is no distinct structure left for the remaining duplicates to
            // chart — stop rather than re-plant a duplicate onto noise.
            if !self.residual_view_has_uncovered_signal(residual.view())? {
                break;
            }
            // 1. Reseed THIS atom's chart from the current (peeled) residual —
            //    graph harmonics or data rows, never principal components — then
            //    refresh its basis at the new chart.
            self.reseed_charts_from_residual(&[atom], residual.view(), 0)?;
            // 2. Fit a provisional gated decoder (`diag(a_·atom)·Φ_atom`) on the
            //    fresh chart and deflate the residual by its fit, so the NEXT atom
            //    reads a disjoint remainder.
            let m = self.atoms[atom].basis_size();
            let mut design = Array2::<f64>::zeros((n, m));
            for row in 0..n {
                let assignments = self.assignment.try_assignments_row(row)?;
                let gate = assignments[atom];
                for col in 0..m {
                    design[[row, col]] = gate * self.atoms[atom].basis_values[[row, col]];
                }
            }
            let beta = solve_design_least_squares(design.view(), residual.view())?;
            if beta.dim() != (m, p) {
                return Err(format!(
                    "SaeManifoldTerm::reseed_curved_atoms_sequential_deflation: atom {atom} \
                     beta shape {:?} != ({m}, {p})",
                    beta.dim()
                ));
            }
            let fit = design.dot(&beta);
            residual = &residual - &fit;
            for col in 0..m {
                for out in 0..p {
                    self.atoms[atom].decoder_coefficients_mut()[[col, out]] = beta[[col, out]];
                }
            }
            reseeded.push(atom);
        }
        Ok(reseeded)
    }

    /// #2027 co-collapse fix, Part A — GREEDY DISJOINT-SUBSPACE decoder refit.
    ///
    /// The joint decoder least-squares
    /// ([`Self::refit_decoder_least_squares_at_current_state`]) fits ALL atoms
    /// against the SAME target in ONE normal-equations solve. At a co-collapsed
    /// state the freshly reseeded atoms sit on distinct residual charts, but the
    /// joint Gram is near-degenerate (the atoms' gated designs overlap heavily on
    /// the leading residual direction), and the minimum-norm joint solution spreads
    /// that SAME direction across several atoms — re-symmetrising the very basin the
    /// reseed just broke. This is the mechanism behind the K≥2 co-collapse: disjoint
    /// COORDINATE seeds are not enough while the DECODER refit is free to re-share
    /// one direction.
    ///
    /// This greedy matching-pursuit refit instead lets every atom claim a DISJOINT
    /// chunk of the residual. Repeatedly: single-atom-fit each not-yet-committed atom
    /// against the CURRENT residual, commit the one whose gated fit explains the most
    /// residual energy, subtract its contribution, and continue. Each atom therefore
    /// lands on residual variance no already-committed atom took, so the dictionary
    /// cannot collapse back onto one shared direction in a single refit — the
    /// block-nursery sequential-composition principle, applied in-loop. The per-atom
    /// design is the identical gated `diag(a_·k)·Φ_k` the joint audit and joint refit
    /// use, so on a healthy, well-separated dictionary the deflation reproduces the
    /// joint least-squares fit up to block-coordinate ordering. Deterministic: ties
    /// resolve to the lower atom index.
    pub(crate) fn refit_decoder_sequential_deflation(
        &mut self,
        target: ArrayView2<'_, f64>,
    ) -> Result<(), String> {
        let n = self.n_obs();
        let p = self.output_dim();
        if target.dim() != (n, p) {
            return Err(format!(
                "SaeManifoldTerm::refit_decoder_sequential_deflation: target shape {:?} != ({n}, {p})",
                target.dim()
            ));
        }
        let k = self.k_atoms();
        if k == 0 || n == 0 {
            return Ok(());
        }
        // Per-row gate weights, rho-keyed exactly as the joint refit reads them, so
        // the deflation design matches the joint audit's `diag(a_·k)·Φ_k` blocks.
        let mut gates = Array2::<f64>::zeros((n, k));
        for row in 0..n {
            let assignments = self.assignment.try_assignments_row(row)?;
            for atom in 0..k {
                gates[[row, atom]] = assignments[atom];
            }
        }
        // Gated single-atom design `D_k = diag(a_·k)·Φ_k` (n × M_k).
        let gated_design = |slf: &Self, atom: usize| -> Array2<f64> {
            let m = slf.atoms[atom].basis_size();
            let mut d = Array2::<f64>::zeros((n, m));
            for row in 0..n {
                let w = gates[[row, atom]];
                for col in 0..m {
                    d[[row, col]] = w * slf.atoms[atom].basis_values[[row, col]];
                }
            }
            d
        };
        let mut residual = target.to_owned();
        let mut remaining: Vec<usize> = (0..k).collect();
        while !remaining.is_empty() {
            // #2731 — the candidates are independent (each forms its own gated
            // design, least squares and fitted energy against the SAME residual),
            // so they fan across the pool under the row-pass gate; the greedy
            // choice is made after. Measured serial on the p = 2048 / 32-chart
            // shape: this loop is the structural-coherence guard's 4–10 s per
            // joint-fit iteration.
            let score_candidate = |atom: usize| -> Result<(usize, f64, Array2<f64>), String> {
                let d = gated_design(self, atom);
                if d.iter().all(|&v| v == 0.0) {
                    return Err(format!(
                        "refit_decoder_sequential_deflation: atom {atom} is {}; the seed ρ \
                         leaves the reduced problem rank-deficient (recoverable \
                         infeasible-ρ probe)",
                        ProbeRefusalKind::all_zero_gated_design_marker()
                    ));
                }
                let beta = solve_design_least_squares(d.view(), residual.view())?;
                let fit = d.dot(&beta);
                let energy: f64 = fit.iter().map(|v| v * v).sum();
                Ok((atom, energy, beta))
            };
            let parallel = n >= SAE_LOSS_PARALLEL_ROW_MIN && gam_runtime::parallel::at_top_level();
            let scored: Vec<(usize, f64, Array2<f64>)> = if parallel {
                use rayon::prelude::*;
                gam_runtime::parallel::fan_out(|| {
                    remaining
                        .par_iter()
                        .map(|&atom| score_candidate(atom))
                        .collect::<Result<Vec<_>, String>>()
                })?
            } else {
                remaining
                    .iter()
                    .map(|&atom| score_candidate(atom))
                    .collect::<Result<Vec<_>, String>>()?
            };
            let mut best_atom = remaining[0];
            let mut best_energy = f64::NEG_INFINITY;
            let mut best_beta: Option<Array2<f64>> = None;
            for (atom, energy, beta) in scored {
                if energy > best_energy {
                    best_energy = energy;
                    best_atom = atom;
                    best_beta = Some(beta);
                }
            }
            let beta = best_beta.expect("remaining is non-empty so a best atom was chosen");
            let m = self.atoms[best_atom].basis_size();
            if beta.dim() != (m, p) {
                return Err(format!(
                    "SaeManifoldTerm::refit_decoder_sequential_deflation: atom {best_atom} beta shape {:?} != ({m}, {p})",
                    beta.dim()
                ));
            }
            // Deflate the residual by this atom's committed gated contribution.
            let d = gated_design(self, best_atom);
            let fit = d.dot(&beta);
            residual = &residual - &fit;
            for col in 0..m {
                for out in 0..p {
                    self.atoms[best_atom].decoder_coefficients_mut()[[col, out]] = beta[[col, out]];
                }
            }
            remaining.retain(|&a| a != best_atom);
        }
        Ok(())
    }

    /// #2082 — soft ROW-OWNERSHIP ANCHOR (used ONLY in the co-collapse reseed arm,
    /// between two deflation refits: deflate → anchor → refit). For each row, find the
    /// atom whose current decoder best matches that row's target direction (the
    /// alignment `⟨target_row, Φ_k(t)·B_k⟩`) and NUDGE that atom's gate logit up by one
    /// temperature unit, the others down by one — a relative bias in the gate's own
    /// logit scale, NOT a hard partition. On its own this DESYNCS the gates from the
    /// decoders the prior deflation fit to the OLD gates (EV degrades — the reason it
    /// was pulled from the #2027 arm); the caller therefore RE-FITS the decoders at the
    /// anchored gates immediately after, restoring the reseed-improves-EV contract while
    /// giving each atom a stable territory the subsequent Newton descent starts from.
    /// K=1 has no ownership to contest, so this is a no-op there.
    pub(crate) fn anchor_logits_to_residual_ownership(
        &mut self,
        target: ArrayView2<'_, f64>,
    ) -> Result<(), String> {
        let n = self.n_obs();
        let p = self.output_dim();
        let k = self.k_atoms();
        if n == 0 || k < 2 {
            return Ok(());
        }
        let mut owner = vec![0usize; n];
        for row in 0..n {
            let mut best = 0usize;
            let mut best_align = f64::NEG_INFINITY;
            for atom in 0..k {
                let m = self.atoms[atom].basis_size();
                let phi = &self.atoms[atom].basis_values;
                let b = self.atoms[atom].decoder_coefficients();
                let mut align = 0.0_f64;
                for out in 0..p {
                    let mut recon = 0.0_f64;
                    for col in 0..m {
                        recon += phi[[row, col]] * b[[col, out]];
                    }
                    align += recon * target[[row, out]];
                }
                if align > best_align {
                    best_align = align;
                    best = atom;
                }
            }
            owner[row] = best;
        }
        // Every relaxed mode's temperature is validated finite and positive, and the
        // hard gate reports 1.
        let bias = self.assignment.mode.temperature();
        for row in 0..n {
            for atom in 0..k {
                let delta = if atom == owner[row] { bias } else { -bias };
                self.assignment.logits[[row, atom]] += delta;
            }
        }
        if matches!(self.assignment.mode, AssignmentMode::Softmax { .. }) {
            canonicalize_softmax_logits(&mut self.assignment.logits);
        }
        Ok(())
    }

    /// #2082 — STRUCTURAL coherence collapse detector. The median/EV co-collapse
    /// arms catch a dictionary whose decoders have VANISHED (`‖B_k‖ → 0`). They are
    /// blind to the "HIGH EV, NO STRUCTURE" mode the #2027 two-width test exposes:
    /// two atoms carry full decoder norm yet decode ~the SAME output subspace, so the
    /// reconstruction EV looks healthy while the dictionary really has one atom's worth
    /// of structure. Detect it from the max inter-atom output-frame coherence
    /// `μ̂_{jk} = σ_max(Q_jᵀ Q_k)` — the largest principal-angle COSINE between the
    /// atoms' orthonormal decoder output frames `Q_k` (`certificate_output_frame`) —
    /// fired against a DERIVED random-subspace null (no magic constant).
    ///
    /// Null bar: two INDEPENDENT Haar-random subspaces of dims `r_j, r_k` in `Rᵖ` have
    /// their largest canonical correlation concentrate at the Wachter / MANOVA bulk
    /// edge `μ_null = √(a(1−b)) + √(b(1−a))` with `a = r_j/p, b = r_k/p` (→ 0 as `p`
    /// grows: random atoms are incoherent). A pair is STRUCTURALLY collapsed when its
    /// coherence has moved from that null floor to (near) the degenerate ceiling
    /// `μ = 1` (identical subspaces): fire when `μ̂_{jk}` exceeds the MIDPOINT
    /// `½(μ_null + 1)` — halfway between "as incoherent as random" and "identical". The
    /// only inputs are the derived `μ_null` and the hard degeneracy ceiling 1, so there
    /// is no free threshold. Returns the worst offending pair `(j, k, μ̂)`, or `None`
    /// when every pair sits below its derived bar (`K < 2`, a rank-0 atom, or a genuine
    /// well-separated dictionary all return `None`).
    pub(crate) fn structural_coherence_collapse_detected(
        &self,
    ) -> Result<Option<(usize, usize, f64)>, String> {
        Ok(self
            .structural_coherence_collapsed_pairs()?
            .into_iter()
            .max_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(j, kk, coherence, _bar)| (j, kk, coherence)))
    }

    fn structural_coherence_collapsed_pairs(
        &self,
    ) -> Result<Vec<(usize, usize, f64, f64)>, String> {
        let k = self.k_atoms();
        let p = self.output_dim();
        if k < 2 || p == 0 {
            return Ok(Vec::new());
        }
        let frames = (0..k)
            .map(|atom| crate::manifold::certificate::certificate_output_frame(self, atom))
            .collect::<Result<Vec<_>, String>>()?;
        // OVERCOMPLETE GATE (#2132 #2b — the union-frame-rank gate). Let
        // `R = dim(⋃_k col Q_k)` be the effective output rank spanned by the atoms'
        // orthonormal decoder output frames. When `K > R`, pigeonhole FORCES
        // output-frame sharing: `K` curved atoms cannot each claim a private output
        // direction inside an `R < K`-dim space, so every co-firing pair MUST overlap
        // in output subspace even when encoding DISTINCT charts/phases — the PASS-1
        // frame-coherence prune is therefore UNINFORMATIVE overcomplete (it admits
        // everything) and false-fired the old frame-only detector (`ordered_beta_bernoulli_default_alpha`:
        // 8 curved atoms in a ~6-dim output, every frame-coherent pair EV≈0.99 with
        // contribution cosine at the independence null).
        //
        // The old code turned that off by returning NO collapsed pairs whenever
        // `K > R` — but that also DISABLED the PASS-2 contribution-cosine verdict, the
        // one measure that stays valid overcomplete and is exactly what separates a
        // true duplicate (same gated rows ⇒ collinear contributions) from benign
        // pigeonhole sharing (distinct phases ⇒ contribution cosine at the null). So a
        // genuine overcomplete duplicate — the regime where duplicates are MOST likely
        // — went undetected. The gate now only DROPS THE FRAME PRUNE (admitting every
        // pair as a candidate so PASS 2 can adjudicate it), never the verdict. `R` is
        // READ from the frames at hand (numeric rank of the stacked orthonormal
        // frames), never a config knob.
        let effective_output_rank = union_output_frame_rank(&frames, p);
        let overcomplete = k > effective_output_rank;
        // PASS 1 — output-SUBSPACE overlap CANDIDATES. A pair enters the guard only
        // when its decoder output frames overlap beyond the random-frame null
        // `½(μ_null+1)` — a cheap prune, NOT the verdict. Orthogonal-output atoms have
        // coherence≈0 and never become candidates (their contributions are also
        // uncorrelated), so nothing functionally-redundant is pruned here. Overcomplete
        // (`K > R`), frame overlap is pigeonhole-forced and thus useless as a prune, so
        // every pair is admitted and PASS 2 decides.
        let mut candidates: Vec<(usize, usize)> = Vec::new();
        for j in 0..k {
            for kk in (j + 1)..k {
                let rj = frames[j].ncols();
                let rk = frames[kk].ncols();
                if rj == 0 || rk == 0 {
                    continue;
                }
                if overcomplete {
                    candidates.push((j, kk));
                    continue;
                }
                let overlap = fast_atb(&frames[j], &frames[kk]);
                let (_u, s, _vt) = overlap.svd(false, false).map_err(|e| {
                    format!("structural_coherence_collapse_detected: SVD failed ({j},{kk}): {e}")
                })?;
                let coherence = s.iter().copied().fold(0.0_f64, f64::max);
                let a = rj as f64 / p as f64;
                let b = rk as f64 / p as f64;
                let mu_null = (a * (1.0 - b)).max(0.0).sqrt() + (b * (1.0 - a)).max(0.0).sqrt();
                let frame_bar = 0.5 * (mu_null.min(1.0) + 1.0);
                if coherence > frame_bar {
                    candidates.push((j, kk));
                }
            }
        }
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        // PASS 2 — FUNCTIONAL-REDUNDANCY verdict (#2132/#1893). A frame-coherent pair
        // is genuine high-EV co-collapse only when the two atoms are the SAME
        // FUNCTION — their gated per-row contributions `Y_k = diag(a_·k)·Φ_k·B_k`
        // (n×p) are collinear over the rows — NOT merely when they share an output
        // subspace. Two curved atoms sharing a decoder frame at DIFFERENT charts
        // (phases) reconstruct DIFFERENT rows, so `Y_j ≠ Y_k`: benign, healthy,
        // must not be reseeded (measured on `ordered_beta_bernoulli_default_alpha`: every frame-coherent
        // pair reconstructs EV≈0.99 with contribution cosine ≤0.27, right at the
        // independence null, while the frame coherence reads ≈1). Confirm each
        // candidate on the Frobenius cosine of its contributions against a bar
        // RE-DERIVED for THIS statistic (the frame-coherence bar `½(μ_null+1)` is the
        // WRONG null here). Matched null: same frames, INDEPENDENT phases ⇒ the two
        // contributions are independent random vectors whose shared structure spans
        // `D = M_k·r_k` dimensions (`M` chart basis functions × `r` frame rank), so
        // `E_null|cos| = √(2/(πD))`; the bar is its ½-envelope to full alignment,
        // `contribution_bar = ½(√(2/(πD)) + 1)`, with `D = min(M_j r_j, M_k r_k)` (the
        // smaller intrinsic dimension bounds the null correlation). No inherited
        // constant. A true duplicate (`Y_j ∝ Y_k`, cos→1) clears it and still fires;
        // the benign overcomplete pair (cos≈E_null) does not.
        // gam#2731 — the contribution cosine is a bilinear form in each atom's
        // two SMALL factors and never needs the n×p contributions themselves.
        // With the gated basis `W_k = diag(a_·k)·Φ_k` (n × M_k),
        //   ⟨Y_j, Y_k⟩_F = tr(B_jᵀ · W_jᵀW_k · B_k) = ⟨W_jᵀW_k, B_jB_kᵀ⟩_F,
        // so a pair costs `n·M_j·M_k + M_j·M_k·p` flops — the same products the
        // materialized `Y_j`, `Y_k` were built from, summed in the other
        // association — instead of two n×M×p decodes held in memory (one n×p
        // block per candidate atom, 3.4 GB at the p = 2048 / 32-chart tier,
        // re-read once per pair) plus an n·p dot per pair. That materialized
        // scan was the largest single cost of the joint fit's per-iteration
        // tail at that tier (measured 2.4–3.6 s of a 17 s iteration, and it
        // ran three times per accepted iterate).
        let gates = self.assignment.assignments();
        let n = gates.nrows();
        let mut in_candidate = vec![false; k];
        for &(j, kk) in &candidates {
            in_candidate[j] = true;
            in_candidate[kk] = true;
        }
        // `None` = no gated design for that atom (decoder-only detector call
        // before any gated design), the same contract as before.
        let gated_basis: Vec<Option<Array2<f64>>> = (0..k)
            .map(|atom| {
                if !in_candidate[atom] {
                    return None;
                }
                let phi = &self.atoms[atom].basis_values;
                if phi.nrows() != n || n == 0 {
                    return None;
                }
                let mut gated = phi.clone();
                for (row, mut basis_row) in gated.rows_mut().into_iter().enumerate() {
                    let g = gates[[row, atom]];
                    basis_row.mapv_inplace(|value| value * g);
                }
                Some(gated)
            })
            .collect();
        // ⟨Y_j, Y_k⟩_F from the two M_j × M_k Grams; `None` when either atom
        // has no gated design.
        let contribution_inner = |j: usize, kk: usize| -> Option<f64> {
            let (wj, wk) = (gated_basis[j].as_ref()?, gated_basis[kk].as_ref()?);
            let basis_gram = fast_atb(wj, wk);
            let decoder_gram = gam_linalg::faer_ndarray::fast_abt(
                self.atoms[j].decoder_coefficients(),
                self.atoms[kk].decoder_coefficients(),
            );
            Some(
                basis_gram
                    .iter()
                    .zip(decoder_gram.iter())
                    .map(|(basis, decoder)| basis * decoder)
                    .sum::<f64>(),
            )
        };
        // ‖Y_k‖²_F once per candidate atom (the Gram diagonal, clamped at zero
        // against roundoff on a vanished contribution).
        let contribution_norm_sq: Vec<Option<f64>> = (0..k)
            .map(|atom| contribution_inner(atom, atom).map(|value| value.max(0.0)))
            .collect();
        let score_pair = |(j, kk): (usize, usize)| -> Option<(usize, usize, f64, f64)> {
            let d_eff = (self.atoms[j].basis_size().max(1) * frames[j].ncols().max(1))
                .min(self.atoms[kk].basis_size().max(1) * frames[kk].ncols().max(1))
                as f64;
            let e_null = (2.0 / (std::f64::consts::PI * d_eff)).sqrt();
            let contribution_bar = 0.5 * (e_null.min(1.0) + 1.0);
            let contribution_cos = match (
                contribution_inner(j, kk),
                contribution_norm_sq[j],
                contribution_norm_sq[kk],
            ) {
                (Some(dot), Some(norm_j), Some(norm_k)) => {
                    let denom = (norm_j * norm_k).sqrt();
                    if denom > 0.0 {
                        (dot / denom).abs()
                    } else {
                        0.0
                    }
                }
                // Contribution unavailable (decoder-only detector call before any
                // gated design). For a `K ≤ R` candidate the frame-coherence prune
                // already established output-subspace overlap, so keep that verdict
                // (1.0); an OVERCOMPLETE candidate was admitted WITHOUT any frame
                // check, so with no contribution there is no evidence at all — do not
                // flag it (0.0).
                _ => {
                    if overcomplete {
                        0.0
                    } else {
                        1.0
                    }
                }
            };
            (contribution_cos > contribution_bar).then_some((j, kk, contribution_cos, contribution_bar))
        };
        let parallel = n >= SAE_LOSS_PARALLEL_ROW_MIN && gam_runtime::parallel::at_top_level();
        let collapsed: Vec<(usize, usize, f64, f64)> = if parallel {
            use rayon::prelude::*;
            gam_runtime::parallel::fan_out(|| {
                candidates.into_par_iter().filter_map(score_pair).collect()
            })
        } else {
            candidates.into_iter().filter_map(score_pair).collect()
        };
        Ok(collapsed)
    }

    /// High-EV structural co-collapse guard. Decoder-norm and EV guards catch atoms
    /// that vanish; this one catches atoms that keep norm and EV while occupying the
    /// same output frame. Those states must not be treated as healthy reconstruction
    /// incumbents, and a bounded residual-PC reseed gives the fit a separated basin to
    /// descend from instead of cycling through restore -> duplicate -> restore.
    pub(crate) fn enforce_structural_coherence_guard(
        &mut self,
        target: ArrayView2<'_, f64>,
        iteration: usize,
        rho: &SaeManifoldRho,
    ) -> Result<(), String> {
        if self.k_atoms() < 2 {
            return Ok(());
        }
        let mut pairs = self.structural_coherence_collapsed_pairs()?;
        if pairs.is_empty() {
            return Ok(());
        }
        pairs.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        let k = self.k_atoms();
        let decoder_norms: Vec<f64> = self
            .atoms
            .iter()
            .map(|atom| {
                atom.decoder_coefficients()
                    .iter()
                    .map(|value| value * value)
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();
        let mut selected = vec![false; k];
        let mut floor_by_atom = vec![0.0_f64; k];
        let mut coherence_by_atom = vec![0.0_f64; k];
        for &(j, kk, coherence, bar) in &pairs {
            let atom = if selected[j] && selected[kk] {
                continue;
            } else if selected[j] {
                kk
            } else if selected[kk] {
                j
            } else if decoder_norms[j] < decoder_norms[kk] {
                j
            } else if decoder_norms[kk] < decoder_norms[j] {
                kk
            } else {
                kk
            };
            selected[atom] = true;
            floor_by_atom[atom] = bar;
            coherence_by_atom[atom] = coherence;
        }
        // #2132 — reseed only onto UNCOVERED structure. The residual is what the
        // whole dictionary leaves unexplained; if it is at the measured noise floor
        // the collapsed atoms are genuinely REDUNDANT and reseeding would just
        // re-plant a duplicate onto noise (the reseed-duplication spiral). In that
        // case demote them (terminal) instead — killing the duplicate before it is
        // re-created rather than detecting it after (where duplication is
        // indistinguishable from benign tiling). Measured once per guard call.
        let residual_uncovered = self.residual_has_uncovered_signal(target, rho)?;
        let mut to_reseed = Vec::new();
        for atom in 0..k {
            if !selected[atom] {
                continue;
            }
            let reseeds_used = self
                .collapse_events
                .iter()
                .filter(|event| event.atom == atom && event.action == CollapseAction::Reseeded)
                .count();
            if residual_uncovered
                && reseeds_used < SAE_ATOM_COLLAPSE_RESEED_BUDGET
                && self.structural_cocollapse_reseeds < SAE_DICTIONARY_COCOLLAPSE_RESEED_BUDGET
            {
                to_reseed.push(atom);
                self.collapse_events.push(CollapseEvent {
                    iteration,
                    atom,
                    max_active_mass: coherence_by_atom[atom],
                    floor: floor_by_atom[atom],
                    action: CollapseAction::Reseeded,
                });
            } else {
                let already_terminal = self
                    .collapse_events
                    .iter()
                    .any(|event| event.atom == atom && event.action == CollapseAction::Terminal);
                if !already_terminal {
                    self.collapse_events.push(CollapseEvent {
                        iteration,
                        atom,
                        max_active_mass: coherence_by_atom[atom],
                        floor: floor_by_atom[atom],
                        action: CollapseAction::Terminal,
                    });
                }
            }
        }
        if to_reseed.is_empty() {
            return Ok(());
        }
        self.structural_cocollapse_reseeds += 1;
        log::debug!(
            "SaeManifoldTerm: structural coherence collapse — reseeding {} duplicate-output \
             atom(s) from the residual (structural multi-start \
             {}/{SAE_DICTIONARY_COCOLLAPSE_RESEED_BUDGET})",
            to_reseed.len(),
            self.structural_cocollapse_reseeds
        );
        let retry = self.structural_cocollapse_reseeds.saturating_sub(1);
        // #2132 — CURVED reborn atoms take DISJOINT chunks of the uncovered
        // residual by SEQUENTIAL deflation (peel between atoms): a co-collapsed
        // dictionary leaves one low-rank structure, so a simultaneous seed re-reads
        // it for every atom and they re-collide. FLAT atoms keep the simultaneous
        // data-row seed — their euclidean projection charts no manifold and needs
        // no residual deflation to stay disjoint.
        let (curved, flat): (Vec<usize>, Vec<usize>) =
            to_reseed.iter().copied().partition(|&atom| {
                !matches!(
                    self.atoms[atom].basis_kind(),
                    SaeAtomBasisKind::EuclideanPatch | SaeAtomBasisKind::Linear
                )
            });
        if !curved.is_empty() {
            self.reseed_curved_atoms_sequential_deflation(&curved, target, rho)?;
        }
        if !flat.is_empty() {
            self.reseed_atoms_from_residual(&flat, target, rho, retry)?;
        }
        for &atom in &to_reseed {
            self.reseed_collapsed_atom_logits(atom);
        }
        self.refit_decoder_sequential_deflation(target)?;
        self.anchor_logits_to_residual_ownership(target)?;
        self.refit_decoder_sequential_deflation(target)?;
        Ok(())
    }

    /// #2027 cold-start SEQUENTIAL CHART deflation — seed each atom's CHART *and*
    /// decoder onto DISJOINT structure so a K≥2 fit recovers every planted factor,
    /// not just the dominant one.
    ///
    /// [`Self::refit_decoder_sequential_deflation`] places disjoint DECODERS but
    /// leaves every atom's COORDINATES at the shared PCA seed. When two atoms' seed
    /// charts read the SAME dominant structure (empirically the whitened two-circle
    /// case: both atoms' PCA-pair seeds land on the higher-variance circle) they
    /// both fit that one factor and the weaker planted factor is never recovered —
    /// a HIGH EV with NO structure separation (both decoders on the same output
    /// channels). The decoder is only as expressive as the chart it rides.
    ///
    /// This re-seeds each atom's coordinates from the CURRENT residual's LEADING
    /// structure before fitting its decoder and deflating: atom 0 takes the dominant
    /// planted factor, atom 1 the dominant factor of what atom 0 left behind, and so
    /// on — the block-nursery sequential-composition principle applied to the charts
    /// themselves at cold-start entry. Each atom's chart is therefore aligned with a
    /// DISTINCT factor, so its deflation decoder lands on that factor's channels and
    /// the atoms separate. Uses only the production seeding primitive
    /// (`sae_pca_seed_initial_coords`, one atom at a time on the residual) and the
    /// same gated design as the joint refit.
    pub(crate) fn seed_cold_start_disjoint_charts(
        &mut self,
        target: ArrayView2<'_, f64>,
    ) -> Result<(), String> {
        self.seed_disjoint_charts(target)
    }

    /// #2080 reactive-domain chart placement.
    ///
    /// The chart/decoder separation is identical to
    /// [`Self::seed_cold_start_disjoint_charts`], but this is a move inside the
    /// objective whose rho upper face was already derived from each atom's
    /// native `smooth_penalty`. Preserve that operator instead of refreshing it
    /// from the placed decoder, so the later fixed-face decoder solve and joint
    /// corrector optimize exactly the advertised objective.
    pub(crate) fn place_reactive_entry_disjoint_charts(
        &mut self,
        target: ArrayView2<'_, f64>,
    ) -> Result<(), String> {
        self.seed_disjoint_charts(target)
    }

    fn seed_disjoint_charts(&mut self, target: ArrayView2<'_, f64>) -> Result<(), String> {
        let n = self.n_obs();
        let p = self.output_dim();
        let k = self.k_atoms();
        if n == 0 || k == 0 {
            return Ok(());
        }
        // #2080/#2023 — JOINT (independence) chart separation for entangled factors.
        // The per-atom PCA-residual seed below separates by VARIANCE, so an
        // entangled product-of-circles (equal-variance factors on overlapping
        // frames) has every atom read the SAME dominant mixed direction → shared
        // decoder subspace → μ̂ = 1.0 co-collapse (EV-invisible). Capture the signal
        // span ONCE and run the joint Jacobi ISA split to separate up to K circle
        // planes SIMULTANEOUSLY by kurtosis contrast (statistical independence),
        // not variance. Each certified plane already carries its per-row
        // `phases_turns` in the exact `[0, 1)` chart-seed format the Periodic PCA
        // seed emits (see `certify_plane`), so only the chart SOURCE changes; the
        // decoder LS and residual deflation below are unchanged. When the span
        // carries fewer than K κ-certified circle planes
        // (non-circle atom, or too little independent structure) the remaining
        // atoms fall back to the PCA peel, so peelable/disjoint fixtures are
        // untouched — the κ certificate itself is the gate, never a tuned knob.
        let joint_planes: Vec<super::isa_seed::IsaPlaneCandidate> =
            match super::isa_seed::capture_signal_span(target, k)? {
                Some(parts) => super::isa_seed::isa_extract_certified_planes(
                    target,
                    &parts,
                    k,
                    &super::isa_seed::IsaSeedConfig::default(),
                ),
                None => Vec::new(),
            };
        let mut next_isa_plane = joint_planes.into_iter();

        let mut residual = target.to_owned();
        for atom in 0..k {
            // 1. Seed THIS atom's chart. Prefer a jointly-separated ISA circle
            //    plane (independence contrast); otherwise re-seed from the current
            //    residual's leading structure (one-atom PCA seed on the residual
            //    left by prior atoms).
            let dim = self.atoms[atom].latent_dim();
            let is_periodic = matches!(self.atoms[atom].basis_kind(), SaeAtomBasisKind::Periodic);
            let isa_plane = if dim > 0 && is_periodic {
                next_isa_plane.next()
            } else {
                None
            };
            self.seed_atom_chart_coords(atom, n, residual.view(), isa_plane)?;
            // 2. Fit this atom's decoder to the residual on its fresh chart (gated
            //    design `diag(a_·k)·Φ_k`), then deflate the residual by its fit.
            let m = self.atoms[atom].basis_size();
            let mut d = Array2::<f64>::zeros((n, m));
            for row in 0..n {
                let assignments = self.assignment.try_assignments_row(row)?;
                let w = assignments[atom];
                for col in 0..m {
                    d[[row, col]] = w * self.atoms[atom].basis_values[[row, col]];
                }
            }
            let beta = solve_design_least_squares(d.view(), residual.view())?;
            if beta.dim() != (m, p) {
                return Err(format!(
                    "SaeManifoldTerm::seed_cold_start_disjoint_charts: atom {atom} beta shape {:?} != ({m}, {p})",
                    beta.dim()
                ));
            }
            let fit = d.dot(&beta);
            residual = &residual - &fit;
            for col in 0..m {
                for out in 0..p {
                    self.atoms[atom].decoder_coefficients_mut()[[col, out]] = beta[[col, out]];
                }
            }
        }
        Ok(())
    }

    /// Refit the already-separated reactive-entry decoders against the exact
    /// per-atom smoothness strengths on the advertised rho face.
    ///
    /// Chart placement deliberately uses an unpenalized residual peel because
    /// that is what identifies distinct factors. Carrying those coefficients
    /// directly into a heavy-smoothing waypoint, however, leaves a large
    /// `lambda_k S_k B_k` score that the bounded joint corrector must first
    /// unwind. This second peel keeps the placed charts fixed and solves
    ///
    /// `(D_k' W D_k + lambda_k sym(S_k)) B_k = D_k' W R_k`
    ///
    /// before deflating `R_k`, where `D_k = diag(a_k) Phi_k` and `W` is the
    /// objective's design-honesty row weight. The native `S_k` is the preserved
    /// reactive-objective operator; it is not refreshed from the new decoder.
    /// This is an entry placement, not an evidence certificate: the subsequent
    /// joint corrector still owns cross-atom, chart, routing, row-metric, and
    /// analytic-registry terms and must pass the unchanged strict KKT gate.
    pub(crate) fn refit_reactive_entry_decoders_at_smooth_face(
        &mut self,
        target: ArrayView2<'_, f64>,
        rho: &SaeManifoldRho,
    ) -> Result<(), String> {
        self.assignment.validate_rho_domain(rho)?;
        let n = self.n_obs();
        let p = self.output_dim();
        let k = self.k_atoms();
        if target.dim() != (n, p) {
            return Err(format!(
                "SaeManifoldTerm::refit_reactive_entry_decoders_at_smooth_face: target shape {:?} != ({n}, {p})",
                target.dim()
            ));
        }
        if rho.log_lambda_smooth.len() != k {
            return Err(format!(
                "SaeManifoldTerm::refit_reactive_entry_decoders_at_smooth_face: rho smoothness length {} != K {k}",
                rho.log_lambda_smooth.len()
            ));
        }
        if n == 0 || k == 0 {
            return Ok(());
        }

        let mut residual = target.to_owned();
        for atom in 0..k {
            let m = self.atoms[atom].basis_size();
            if self.atoms[atom].smooth_penalty().dim() != (m, m) {
                return Err(format!(
                    "SaeManifoldTerm::refit_reactive_entry_decoders_at_smooth_face: atom {atom} smooth penalty shape {:?} != ({m}, {m})",
                    self.atoms[atom].smooth_penalty().dim()
                ));
            }

            let mut weighted_design = Array2::<f64>::zeros((n, m));
            let mut weighted_residual = residual.clone();
            for row in 0..n {
                let assignments = self.assignment.try_assignments_row(row)?;
                let honesty_weight = self
                    .row_loss_weights
                    .as_ref()
                    .map_or(1.0, |weights| weights[row]);
                if !(honesty_weight.is_finite() && honesty_weight >= 0.0) {
                    return Err(format!(
                        "SaeManifoldTerm::refit_reactive_entry_decoders_at_smooth_face: row {row} has invalid design-honesty weight {honesty_weight}"
                    ));
                }
                let root_weight = honesty_weight.sqrt();
                let gate = assignments[atom];
                for basis_col in 0..m {
                    weighted_design[[row, basis_col]] =
                        root_weight * gate * self.atoms[atom].basis_values[[row, basis_col]];
                }
                for output in 0..p {
                    weighted_residual[[row, output]] *= root_weight;
                }
            }

            let mut normal = fast_atb(&weighted_design, &weighted_design);
            let lambda = rho.lambda_smooth_for(atom)?;
            for left in 0..m {
                for right in 0..m {
                    let smooth = 0.5
                        * (self.atoms[atom].smooth_penalty()[[left, right]]
                            + self.atoms[atom].smooth_penalty()[[right, left]]);
                    normal[[left, right]] += lambda * smooth;
                }
            }
            let rhs = fast_atb(&weighted_design, &weighted_residual);
            let factor = normal.cholesky(Side::Lower).map_err(|error| {
                format!(
                    "SaeManifoldTerm::refit_reactive_entry_decoders_at_smooth_face: atom {atom} penalized normal equation is not positive definite at lambda={lambda:.6e}: {error}"
                )
            })?;
            let beta = factor.solve_mat(&rhs);
            if beta.dim() != (m, p) || !beta.iter().all(|value| value.is_finite()) {
                return Err(format!(
                    "SaeManifoldTerm::refit_reactive_entry_decoders_at_smooth_face: atom {atom} solve produced invalid beta shape {:?}",
                    beta.dim()
                ));
            }

            // Deflate in the physical reconstruction geometry. The honesty
            // weights choose the coefficients but do not rescale the model's
            // emitted contribution.
            let mut design = weighted_design;
            for row in 0..n {
                let honesty_weight = self
                    .row_loss_weights
                    .as_ref()
                    .map_or(1.0, |weights| weights[row]);
                let root_weight = honesty_weight.sqrt();
                if root_weight > 0.0 {
                    for basis_col in 0..m {
                        design[[row, basis_col]] /= root_weight;
                    }
                } else {
                    let assignments = self.assignment.try_assignments_row(row)?;
                    for basis_col in 0..m {
                        design[[row, basis_col]] =
                            assignments[atom] * self.atoms[atom].basis_values[[row, basis_col]];
                    }
                }
            }
            let fit = design.dot(&beta);
            residual = &residual - &fit;
            self.atoms[atom].decoder_coefficients_mut().assign(&beta);
        }
        Ok(())
    }

    /// Seed atom `atom`'s chart coordinates from the current residual: write the
    /// certified ISA circle phase when a jointly-separated plane is supplied,
    /// otherwise the one-atom Periodic/Euclidean PCA seed on the residual, then
    /// refresh the atom's basis at the seeded coordinates.
    fn seed_atom_chart_coords(
        &mut self,
        atom: usize,
        n: usize,
        residual: ArrayView2<'_, f64>,
        isa_plane: Option<super::isa_seed::IsaPlaneCandidate>,
    ) -> Result<(), String> {
        let kind = self.atoms[atom].basis_kind().clone();
        let dim = self.atoms[atom].latent_dim();
        let mut flat = Array1::<f64>::zeros(n * dim);
        if let Some(plane) = isa_plane {
            // The certified per-row phase (turns, `[0, 1)`) IS the circle chart
            // seed on axis 0; higher axes stay zero, matching the Periodic PCA
            // seed which only writes axis 0.
            for row in 0..n {
                flat[row * dim] = plane.phases_turns[[row, 0]];
            }
        } else {
            let seeded = sae_pca_seed_initial_coords(
                residual,
                std::slice::from_ref(&kind),
                std::slice::from_ref(&dim),
            )?;
            for row in 0..n {
                for axis in 0..dim {
                    flat[row * dim + axis] = seeded[[0, row, axis]];
                }
            }
        }
        self.assignment.coords[atom].set_flat(flat.view());
        let coords = self.assignment.coords[atom].as_matrix();
        self.atoms[atom].refresh_basis(coords.view())?;
        Ok(())
    }

    pub(crate) fn apply_newton_step_impl(
        &mut self,
        delta_ext_coord: ArrayView1<'_, f64>,
        delta_beta: ArrayView1<'_, f64>,
        step_size: f64,
        refresh_basis: bool,
    ) -> Result<(), String> {
        self.apply_newton_step_impl_with_parallelism(
            delta_ext_coord,
            delta_beta,
            step_size,
            refresh_basis,
            None,
        )
    }

    /// Implementation shared by the production auto-policy and the
    /// parallelism-invariance regression. `forced_parallelism == None` selects
    /// the production policy; tests force the serial and indexed-parallel paths
    /// inside local Rayon pools without mutating global process state.
    pub(crate) fn apply_newton_step_impl_with_parallelism(
        &mut self,
        delta_ext_coord: ArrayView1<'_, f64>,
        delta_beta: ArrayView1<'_, f64>,
        step_size: f64,
        refresh_basis: bool,
        forced_parallelism: Option<bool>,
    ) -> Result<(), String> {
        if !(step_size.is_finite() && step_size > 0.0) {
            return Err(format!(
                "SaeManifoldTerm::apply_newton_step: step_size must be finite and positive; got {step_size}"
            ));
        }
        let n = self.n_obs();
        let q = self.assignment.row_block_dim();
        let k_atoms = self.k_atoms();
        let assignment_dim = self.assignment.assignment_coord_dim();
        let at_top_level = gam_runtime::parallel::at_top_level();
        let parallel_rows =
            forced_parallelism.unwrap_or(n >= SAE_LOSS_PARALLEL_ROW_MIN && at_top_level);
        let parallel_atoms = forced_parallelism
            .unwrap_or(n >= SAE_LOSS_PARALLEL_ROW_MIN && k_atoms > 1 && at_top_level);
        let softmax = matches!(self.assignment.mode, AssignmentMode::Softmax { .. });
        // #972 / #977 T1: when the most recent assembly built the factored
        // β-tier, `delta_beta` is a factored ΔC (length `factored_border_dim`)
        // that must be LIFTED through each active frame (`ΔB_k = ΔC_k U_kᵀ`)
        // before being applied to the p-wide decoder. Otherwise it is a plain
        // ΔB of length `beta_dim`. The expected length and the application path
        // both branch on `last_frames_active`.
        let expected_delta_len = if self.last_frames_active {
            self.factored_border_dim()
        } else {
            self.beta_dim()
        };
        if delta_beta.len() != expected_delta_len {
            return Err(format!(
                "SaeManifoldTerm::apply_newton_step: delta_beta length {} != expected {}",
                delta_beta.len(),
                expected_delta_len
            ));
        }

        // When last_row_layout is set (compact hard-TopK support), delta_ext_coord uses a
        // variable-stride layout where row i occupies
        // [compact_offset_i .. compact_offset_i + q_active_i].
        // We expand each row back to full-q before applying.
        if let Some(ref layout) = self.last_row_layout.clone() {
            let row_dims: Vec<usize> = (0..n).map(|row| layout.row_q_active(row)).collect();
            let mut compact_offsets = Vec::with_capacity(n + 1);
            compact_offsets.push(0usize);
            let mut compact_total = 0usize;
            for &row_dim in &row_dims {
                compact_total += row_dim;
                compact_offsets.push(compact_total);
            }
            let total_len = compact_offsets[n];
            if delta_ext_coord.len() != total_len {
                return Err(format!(
                    "SaeManifoldTerm::apply_newton_step: compact delta_ext_coord length {} != expected {}",
                    delta_ext_coord.len(),
                    total_len
                ));
            }
            // Expand compact rows independently into disjoint full-q slices.
            let mut full_delta = vec![0.0_f64; n * q];
            if parallel_rows && q > 0 {
                use rayon::prelude::*;
                gam_runtime::parallel::fan_out(|| {
                    full_delta
                        .par_chunks_mut(q)
                        .enumerate()
                        .for_each(|(row, full_row)| {
                            let compact_row: Vec<f64> = delta_ext_coord
                                .slice(ndarray::s![compact_offsets[row]..compact_offsets[row + 1]])
                                .iter()
                                .copied()
                                .collect();
                            layout.expand_row(row, &compact_row, full_row);
                        })
                });
            } else {
                for row in 0..n {
                    let compact_row: Vec<f64> = delta_ext_coord
                        .slice(ndarray::s![compact_offsets[row]..compact_offsets[row + 1]])
                        .iter()
                        .copied()
                        .collect();
                    layout.expand_row(row, &compact_row, &mut full_delta[row * q..(row + 1) * q]);
                }
            }
            // Apply logits from expanded buffer, then canonicalize each softmax
            // row in the same worker.
            if parallel_rows {
                use rayon::prelude::*;
                gam_runtime::parallel::fan_out(|| {
                    self.assignment
                        .logits
                        .axis_iter_mut(ndarray::Axis(0))
                        .into_par_iter()
                        .enumerate()
                        .for_each(|(row, mut logits)| {
                            let row_base = row * q;
                            for atom_idx in 0..assignment_dim {
                                logits[atom_idx] += step_size * full_delta[row_base + atom_idx];
                            }
                            if softmax {
                                canonicalize_softmax_logit_row(
                                    logits.as_slice_mut().expect("contiguous logit row"),
                                );
                            }
                        })
                });
            } else {
                for row in 0..n {
                    let row_base = row * q;
                    let mut logits = self.assignment.logits.row_mut(row);
                    for atom_idx in 0..assignment_dim {
                        logits[atom_idx] += step_size * full_delta[row_base + atom_idx];
                    }
                    if softmax {
                        canonicalize_softmax_logit_row(
                            logits.as_slice_mut().expect("contiguous logit row"),
                        );
                    }
                }
            }
            // Coordinate blocks and basis caches are independent across atoms.
            let coord_offsets = self.assignment.coord_offsets();
            self.apply_coordinate_step_from_rows(
                n,
                q,
                &coord_offsets,
                step_size,
                |_, flat_idx| full_delta[flat_idx],
                refresh_basis,
                parallel_atoms,
            )?;
        } else {
            // Dense layout: uniform q per row.
            if delta_ext_coord.len() != n * q {
                return Err(format!(
                    "SaeManifoldTerm::apply_newton_step: delta_ext_coord length {} != expected {}",
                    delta_ext_coord.len(),
                    n * q
                ));
            }
            let coord_offsets = self.assignment.coord_offsets();
            if parallel_rows {
                use rayon::prelude::*;
                gam_runtime::parallel::fan_out(|| {
                    self.assignment
                        .logits
                        .axis_iter_mut(ndarray::Axis(0))
                        .into_par_iter()
                        .enumerate()
                        .for_each(|(row, mut logits)| {
                            let row_base = row * q;
                            for atom_idx in 0..assignment_dim {
                                logits[atom_idx] += step_size * delta_ext_coord[row_base + atom_idx];
                            }
                            if softmax {
                                canonicalize_softmax_logit_row(
                                    logits.as_slice_mut().expect("contiguous logit row"),
                                );
                            }
                        })
                });
            } else {
                for row in 0..n {
                    let row_base = row * q;
                    let mut logits = self.assignment.logits.row_mut(row);
                    for atom_idx in 0..assignment_dim {
                        logits[atom_idx] += step_size * delta_ext_coord[row_base + atom_idx];
                    }
                    if softmax {
                        canonicalize_softmax_logit_row(
                            logits.as_slice_mut().expect("contiguous logit row"),
                        );
                    }
                }
            }
            self.apply_coordinate_step_from_rows(
                n,
                q,
                &coord_offsets,
                step_size,
                |_, flat_idx| delta_ext_coord[flat_idx],
                refresh_basis,
                parallel_atoms,
            )?;
        }

        if self.last_frames_active {
            // Factored ΔC → lift to a p-wide ΔB and add `step·ΔB`. For atom `k`,
            // basis row `m`, output channel `i`:
            //   ΔB_k[m,i] = Σ_j ΔC[off_C[k] + m·r_k + j] · U_k[i,j].
            // Un-framed atoms (`U_k = I_p`, `r_k = p`) lift by identity, so a
            // mixed dictionary is handled uniformly. The resulting p-wide step
            // is applied directly to each authoritative decoder block; active
            // frames are re-synced from those decoders by the polar refresh in
            // the joint-fit driver.
            let delta_b = FrameProjection::new(self).lift_border_vec(delta_beta);
            self.apply_decoder_step_from_flat(delta_b.view(), step_size, parallel_atoms)?;
        } else {
            self.apply_decoder_step_from_flat(delta_beta, step_size, parallel_atoms)?;
        }
        Ok(())
    }

    /// Per-row fixed-decoder step `δ = −(|H| + ridge·I)⁻¹ g` (#3090).
    ///
    /// `|H| = V diag(|λ|) Vᵀ` is the saddle-free absolute-value Hessian: for a
    /// PSD row Hessian it equals `H`, so the step is the ridged Newton step;
    /// for an indefinite one (the Riemannian correction and a zero-curvature
    /// ARD majorizer on a periodic axis can make it so) every eigendirection
    /// keeps a positive weight `1/(|λ|+ridge)`, so `−gᵀδ > 0` whenever
    /// `g ≠ 0`. The step is a descent direction by construction, which is
    /// what the line search needs, and there is no ridge escalation schedule.
    pub(crate) fn solve_fixed_decoder_row_step(
        h: ArrayView2<'_, f64>,
        g: ArrayView1<'_, f64>,
        ridge: f64,
    ) -> Result<Array1<f64>, String> {
        let d = h.nrows();
        if h.ncols() != d || g.len() != d {
            return Err(format!(
                "SaeManifoldTerm::solve_fixed_decoder_row_step: shape mismatch H={:?}, g={}",
                h.dim(),
                g.len()
            ));
        }
        if !(ridge.is_finite() && ridge > 0.0) {
            return Err(format!(
                "SaeManifoldTerm::solve_fixed_decoder_row_step: ridge must be finite and positive, got {ridge}"
            ));
        }
        if d == 0 {
            return Ok(Array1::<f64>::zeros(0));
        }
        if !h.iter().chain(g.iter()).all(|value| value.is_finite()) {
            return Err(
                "SaeManifoldTerm::solve_fixed_decoder_row_step: non-finite row Hessian or gradient"
                    .to_string(),
            );
        }
        let (evals, evecs) = h.to_owned().eigh(Side::Lower).map_err(|err| {
            format!("SaeManifoldTerm::solve_fixed_decoder_row_step: row Hessian eigh failed: {err}")
        })?;
        let projected = evecs.t().dot(&g);
        let scaled = Array1::from_iter(
            projected
                .iter()
                .zip(evals.iter())
                .map(|(&coeff, &lambda)| coeff / (lambda.abs() + ridge)),
        );
        Ok(-evecs.dot(&scaled))
    }

    pub(crate) fn fixed_decoder_step_from_rows(
        sys: &ArrowSchurSystem,
        ridge_ext_coord: f64,
    ) -> Result<Array1<f64>, String> {
        let total = sys.row_offsets[sys.rows.len()];
        let mut delta = Array1::<f64>::zeros(total);
        for (row_idx, row) in sys.rows.iter().enumerate() {
            let row_delta =
                Self::solve_fixed_decoder_row_step(row.htt.view(), row.gt.view(), ridge_ext_coord)?;
            let start = sys.row_offsets[row_idx];
            let end = sys.row_offsets[row_idx + 1];
            if row_delta.len() != end - start {
                return Err(format!(
                    "SaeManifoldTerm::fixed_decoder_step_from_rows: row {row_idx} delta len {} != row span {}",
                    row_delta.len(),
                    end - start
                ));
            }
            delta.slice_mut(s![start..end]).assign(&row_delta);
        }
        Ok(delta)
    }

    /// Row visitation order for the discovery/seeding pass, drawn from the
    /// per-row Fisher-mass enrichment measure (#980, role (c)).
    ///
    /// Builds [`RowSamplingMeasure::from_metric`](gam_solve::row_sampling_measure::RowSamplingMeasure::from_metric)
    /// from the term's installed [`RowMetric`] (Euclidean fallback when none is
    /// installed), draws a length-`n` systematic-resampling
    /// [`enrichment_order`](gam_solve::row_sampling_measure::RowSamplingMeasure::enrichment_order),
    /// and reduces it to a first-seen unique permutation. Behaviorally-live rows
    /// (high Fisher mass) appear earliest; any row the measure never named is
    /// appended in index order so **every** row is still visited exactly once.
    ///
    /// Under a Euclidean / no-harvest metric the measure is exactly uniform, the
    /// systematic-resampling draw is an even round-robin, and the first-seen
    /// reduction is the plain `0..n` index order — bit-for-bit today's behavior.
    ///
    /// Pure attention: the order is consumed only to decide *which row is looked
    /// at first*; each visited row runs the identical unmodified per-row
    /// objective, so this touches no loss / criterion / penalty.
    pub(crate) fn enrichment_visit_order(&self) -> Vec<usize> {
        let n = self.n_obs();
        // No installed metric ⇒ the measure is exactly uniform and the
        // systematic draw reduces to plain index order (documented below), so
        // skip building the Euclidean metric object entirely — this runs in
        // the seeding hot path, per seed-candidate evaluation.
        if self.row_metric.is_none() {
            return (0..n).collect();
        }
        let metric = match self.diagnostic_metric() {
            Ok(m) => m,
            // A metric build failure cannot occur for the term's own validated
            // shape, but degrade to the plain index sweep rather than propagate:
            // the order is attention-only and must never gate the seed.
            Err(_) => return (0..n).collect(),
        };
        let measure = gam_solve::row_sampling_measure::RowSamplingMeasure::from_metric(&metric);
        // Seed the deterministic systematic-resampling draw from the row count so
        // the ordering is reproducible across runs (no clock randomness).
        let drawn = measure.enrichment_order(n, n as u64);
        let mut order = Vec::with_capacity(n);
        let mut seen = vec![false; n];
        for row in drawn {
            if row < n && !seen[row] {
                seen[row] = true;
                order.push(row);
            }
        }
        // Append any row the enrichment draw never named so every row is seeded.
        for (row, &was_seen) in seen.iter().enumerate() {
            if !was_seen {
                order.push(row);
            }
        }
        order
    }

    /// Globally seed every atom's per-row latent coordinate by projecting each
    /// target row onto that atom's **frozen** decoder image manifold.
    ///
    /// For a fixed decoder the exact out-of-sample encoding of row `i` against
    /// atom `k` is the projection
    /// `t*_{ik} = argmin_t ‖x_i − Φ_k(t)·B_k‖²`. For a periodic curve this is a
    /// trigonometric polynomial: every stationary coordinate is enumerated by
    /// the shared companion-root solver and compared globally. This exact
    /// enumeration is available only for the rank-1 Fourier charts (periodic /
    /// torus with `latent_dim == 1`).
    ///
    /// Every other atom — coupled multivariate compact charts (sphere,
    /// cylinder, Möbius, multivariate periodic/torus) and the unbounded or
    /// basis-linear latents (Duchon, Euclidean patch, Poincaré, linear, finite
    /// set) — **retains its incoming coordinates**. It is fed here already
    /// carrying the natural-chart seed [`sae_pca_seed_initial_coords`] /
    /// `topology_curved_seed_initial_coords` placed on it, and we do not
    /// overwrite that with a dishonest fixed-lattice projection: a finite
    /// multistart support cannot certify it found every stationary component of
    /// a compact multivariate chart, and this crate does not yet expose the
    /// interval extensions or polynomial-system solver needed to make that
    /// completeness claim. Skipping refinement for those atoms is honest (no
    /// completeness is asserted) and non-fatal (the natural-chart seed survives
    /// into the joint solve), so a default fit whose topology race selects a
    /// sphere / Möbius / swiss-sheet atom completes instead of aborting.
    ///
    /// The decoder, assignment logits, smoothness penalties and rho are
    /// untouched; only exact rank-1 Fourier coordinates and their basis caches
    /// move.
    pub fn seed_coords_by_decoder_projection(
        &mut self,
        target: ArrayView2<'_, f64>,
    ) -> Result<(), String> {
        let n = self.n_obs();
        let p = self.output_dim();
        if target.dim() != (n, p) {
            return Err(format!(
                "SaeManifoldTerm::seed_coords_by_decoder_projection: target shape {:?} != ({n}, {p})",
                target.dim()
            ));
        }
        // Atoms whose complete stationary set the rank-1 Fourier companion
        // solver cannot enumerate (compact multivariate charts, and every
        // unbounded / basis-linear latent) are SKIPPED below, retaining the
        // natural-chart seed they arrived with. We deliberately do not perform a
        // fixed-lattice projection for them: a finite multistart cannot certify
        // completeness for a compact multivariate chart, so refining them here
        // would assert a guarantee this engine does not carry. Skipping is
        // honest and lets a default fit whose topology race selects a sphere /
        // Möbius / swiss-sheet atom complete rather than abort.
        // ENRICHMENT (#980, role (c)): the order in which this discovery/seeding
        // pass *visits* rows is drawn from the per-row Fisher-mass sampling
        // measure when an output-Fisher harvest is present, so behaviorally-live
        // rows get attention FIRST. This is attention-only: every visited row
        // runs the identical, unmodified per-row argmin projection objective
        // below — the measure reweights *which row is looked at first*, never the
        // loss. Under a Euclidean / no-harvest metric the measure is exactly
        // uniform, so the order degrades to the plain `0..n` index sweep and the
        // result is bit-for-bit today's behavior. Because each row's seed is
        // computed independently and written exactly once, the visitation order
        // cannot change any seed value — confirming the attention-only invariant.
        let visit_order = self.enrichment_visit_order();
        for atom_idx in 0..self.k_atoms() {
            let d = self.atoms[atom_idx].latent_dim();
            if matches!(
                self.atoms[atom_idx].basis_kind(),
                SaeAtomBasisKind::Periodic | SaeAtomBasisKind::Torus
            ) && d == 1
            {
                let mut seeded = self.assignment.coords[atom_idx].as_matrix();
                let mut decoder = self.atoms[atom_idx].full_width_decoder();
                let eta = self.atoms[atom_idx].homotopy_eta;
                if eta != 1.0 {
                    // The harmonic homotopy keeps `[1, sin θ, cos θ]` fixed and
                    // scales harmonics h >= 2.  Folding eta into the physical
                    // decoder preserves the standard Fourier basis required by
                    // the companion solver.
                    for basis in 3..decoder.nrows() {
                        for output in 0..decoder.ncols() {
                            decoder[[basis, output]] *= eta;
                        }
                    }
                }
                let gram = decoder.dot(&decoder.t());
                let extrema = PeriodicCurveExtrema::from_gram(gram.view()).map_err(|error| {
                    format!(
                        "SaeManifoldTerm::seed_coords_by_decoder_projection: atom {atom_idx}: {error}"
                    )
                })?;
                // #2731 — one independent 1-D minimization per row: fan the
                // rows across the pool under the same gate every other row pass
                // uses (never nested inside a worker). Measured serial on the
                // p = 2048 / 32-chart shape: 2.5 s per sweep round.
                let solve_row = |row: usize| -> Result<f64, String> {
                    let linear = decoder.dot(&target.row(row));
                    let coefficients = linear.as_slice().ok_or_else(|| {
                        "SaeManifoldTerm::seed_coords_by_decoder_projection: Fourier coefficients are not contiguous".to_string()
                    })?;
                    extrema
                        .minimize_squared_distance(coefficients)
                        .map(|solution| solution.coordinate)
                        .map_err(|error| {
                            format!(
                                "SaeManifoldTerm::seed_coords_by_decoder_projection: row {row}, atom {atom_idx}: {error}"
                            )
                        })
                };
                let parallel =
                    n >= SAE_LOSS_PARALLEL_ROW_MIN && gam_runtime::parallel::at_top_level();
                let solved: Vec<(usize, f64)> = if parallel {
                    use rayon::prelude::*;
                    gam_runtime::parallel::fan_out(|| {
                        visit_order
                            .par_iter()
                            .map(|&row| solve_row(row).map(|coordinate| (row, coordinate)))
                            .collect::<Result<Vec<_>, String>>()
                    })?
                } else {
                    visit_order
                        .iter()
                        .map(|&row| solve_row(row).map(|coordinate| (row, coordinate)))
                        .collect::<Result<Vec<_>, String>>()?
                };
                for (row, coordinate) in solved {
                    seeded[[row, 0]] = coordinate;
                }
                let flat = Array1::from_iter(seeded.iter().copied());
                self.assignment.coords[atom_idx].set_flat(flat.view());
                let coords = self.assignment.coords[atom_idx].as_matrix();
                self.atoms[atom_idx].refresh_basis(coords.view())?;
            }
        }
        Ok(())
    }

    /// Frozen-decoder encode: minimize the penalized objective over the row
    /// coordinates and routing logits with every decoder held fixed (#3277).
    ///
    /// It returns only from a certified stationary point. The certificate is
    /// the saddle-free Newton decrement `d = −gᵀΔ` reaching one of two
    /// rounding floors. The first is the objective's own resolution
    /// `γ_k·Σ|summands|`: a model decrease that small cannot be told apart
    /// from the rounding of the computed objective. The second is the rounding band of the contraction itself,
    /// where the sign of `d` is not resolved.
    ///
    /// Every accepted step is a STRICT Armijo decrease of a finite objective.
    /// A strictly decreasing sequence of floats is finite, so the walk ends
    /// without an iteration budget. It starts at the unit Newton step, the
    /// natural length of the saddle-free step (#2267). A line search that finds
    /// no strict decrease along a resolved descent direction is a typed error,
    /// never a result.
    pub fn run_fixed_decoder_arrow_schur(
        &mut self,
        target: ArrayView2<'_, f64>,
        rho: &mut SaeManifoldRho,
        analytic_penalties: Option<&AnalyticPenaltyRegistry>,
        ridge_ext_coord: f64,
    ) -> Result<SaeManifoldLoss, String> {
        *rho = rho.clone().for_assignment(&self.assignment);
        self.assignment.validate_rho_domain(rho)?;
        // An annealing schedule moves the objective between iterates, so no
        // iterate of the encode could be certified stationary for it.
        if self.temperature_schedule.is_some() {
            return Err(
                "SaeManifoldTerm::run_fixed_decoder_arrow_schur: the frozen-decoder encode \
                 minimizes one fixed objective; a temperature schedule is a training-time \
                 construct"
                    .to_string(),
            );
        }
        let warm_growth = 1.0 / BacktrackConfig::default().contraction;
        let mut warm_step = 1.0_f64;
        let beta_zero = Array1::<f64>::zeros(self.beta_dim());
        let mut iteration = 0_usize;
        loop {
            // #1407: assemble ONLY the per-row htt/gt block-diagonal — the frozen
            // decoder makes the entire β tier (G/gb/htbeta/hbb/β-penalties) dead
            // work. `fixed_decoder_step_from_rows` below reads only htt/gt.
            self.fixed_decoder_assembly = true;
            let sys_result = self.assemble_arrow_schur(target, rho, analytic_penalties);
            self.fixed_decoder_assembly = false;
            let sys = sys_result
                .map_err(|err| format!("SaeManifoldTerm::run_fixed_decoder_arrow_schur: {err}"))?;
            // The baseline is read after assembly, from the exact represented
            // state whose gradient and Hessian produced `sys`.
            let pre_step_loss = self.loss(target, rho)?;
            let pre_step =
                self.penalized_objective_banded(target, rho, analytic_penalties, 1.0)?;
            let pre_step_total = pre_step.value;
            if !pre_step_total.is_finite() {
                return Err(format!(
                    "SaeManifoldTerm::run_fixed_decoder_arrow_schur: non-finite objective \
                     {pre_step_total} at iteration {iteration}"
                ));
            }
            let delta_ext_coord = Self::fixed_decoder_step_from_rows(&sys, ridge_ext_coord)?;
            let decrease = sae_manifold_newton_directional_decrease(
                &sys,
                delta_ext_coord.view(),
                beta_zero.view(),
            );
            let directional_decrease = decrease.value;
            if !directional_decrease.is_finite() {
                return Err(format!(
                    "SaeManifoldTerm::run_fixed_decoder_arrow_schur: non-finite Newton \
                     decrement {directional_decrease} at iteration {iteration}"
                ));
            }
            // The computed penalized objective cannot resolve a change below its
            // own rounding band (`BandedPenalizedObjective`).
            let objective_resolution = pre_step.band;
            if directional_decrease <= decrease.rounding_band.max(objective_resolution) {
                return Ok(pre_step_loss);
            }

            // Each trial re-applies the Newton step from the pre-step
            // `snapshot` (reset-before-reapply on every trial after the
            // first). A trial whose step application or objective evaluation
            // errors is INVALID (`Ok(None)`): halve without consulting the
            // Armijo test. On acceptance the mutable state already holds the
            // accepted trial.
            let snapshot = self.snapshot_mutable_state();
            let mut first_trial = true;
            let accepted = backtracking_line_search::<_, String>(
                BacktrackConfig {
                    initial_step: warm_step,
                    max_steps: SAE_MANIFOLD_MAX_LINESEARCH_HALVINGS + 1,
                    ..BacktrackConfig::default()
                },
                |trial_step_size| {
                    if !std::mem::take(&mut first_trial) {
                        self.restore_mutable_state(&snapshot)?;
                    }
                    Ok(self
                        .apply_newton_step(
                            delta_ext_coord.view(),
                            beta_zero.view(),
                            trial_step_size,
                        )
                        .and_then(|()| {
                            self.penalized_objective_total(target, rho, analytic_penalties, 1.0)
                        })
                        .ok()
                        .map(|post_step_total| (post_step_total, ())))
                },
                |trial_step_size, post_step_total| {
                    let armijo_bound = pre_step_total
                        - SAE_MANIFOLD_ARMIJO_C1 * trial_step_size * directional_decrease;
                    // Strict: a trial whose objective rounds to the baseline is
                    // no progress, even when the Armijo bound rounds to it too.
                    post_step_total.is_finite()
                        && post_step_total < pre_step_total
                        && post_step_total <= armijo_bound
                },
            )?;
            let Some(step) = accepted else {
                self.restore_mutable_state(&snapshot)?;
                return Err(format!(
                    "SaeManifoldTerm::run_fixed_decoder_arrow_schur: no strict decrease along \
                     the Newton direction at iteration {iteration} (decrement \
                     {directional_decrease:.3e}, objective resolution \
                     {objective_resolution:.3e}, objective {pre_step_total:.17e}); the encode \
                     did not converge"
                ));
            };
            // Same ratchet as the joint driver (#2267): clean acceptances grow
            // the next first trial back toward the unit step.
            warm_step = (if step.step >= warm_step {
                warm_step * warm_growth
            } else {
                step.step * warm_growth
            })
            .min(1.0);
            iteration += 1;
        }
    }

    /// Rank-revealing adaptive basis depth for rank-deficient decoder designs
    /// (#1117 root-cause fix; supersedes the prior data-null projector deflation
    /// + post-fit range projection and the #1051 LM ridge for this case).
    ///
    /// On a near-degenerate input manifold (e.g. the OLMo L25 PCA-32 circle, or
    /// the `stage1-step0` checkpoint with post-PCA std ≈ 0.04) the fitted latent
    /// coordinate `t` plus the assignment weights fail to excite the full
    /// fixed-width periodic basis `[1, sin 2πt, cos 2πt, sin 4πt, cos 4πt]`: the
    /// bare data Gram `G_k = D_kᵀ D_k` is rank-deficient (`rank 3/5`, the
    /// `[SAE-AUDIT]` signal). WHICH `r_k`-d subspace the data DOES support is
    /// data-dependent — it is whatever combination of the fixed columns the data
    /// excites — so we discover it from the Gram rather than truncating a fixed
    /// set of columns.
    ///
    /// We symmetrise each `G_k`, eigendecompose it, and keep the eigenvectors
    /// ABOVE the relative spectral cutoff as the orthonormal data-supported
    /// column map `Q_k` (`M_k × r_k`, `r_k = rank(G_k)`). For any rank-deficient
    /// atom (`r_k < M_k`) we REPARAMETRIZE its basis onto `Q_k`
    /// ([`SaeManifoldAtom::reduce_basis_to_subspace`]): the design `Φ̃ = Φ Q_k`
    /// becomes full-rank by construction, the decoder is the rank-`r_k` oracle
    /// `B̃ = Q_kᵀ B`, the roughness Gram is `Q_kᵀ S Q_k`, and the evaluator is
    /// wrapped so the reduction survives every basis refresh. The inner solve no
    /// longer descends a flat valley and the outer penalized quasi-Laplace log-det is well-posed —
    /// no step-time deflation, ridge floor, or post-fit projection needed for
    /// the deficiency. The depth decision is made ONCE here, before the outer
    /// loop, so it is held fixed across the inner Newton walk.
    ///
    /// A full-rank atom (`base`/`step_2300`, `r_k == M_k`) is SKIPPED entirely —
    /// its basis, decoder, penalty, and evaluator are left byte-for-byte the
    /// historical full-`B` path, so the well-conditioned fit is unchanged.
    pub(crate) fn reduce_atoms_to_data_supported_rank(&mut self) -> Result<(), String> {
        let p = self.output_dim();
        if p == 0 || self.beta_dim() == 0 {
            return Ok(());
        }
        // #4611 — the observe-only screen probe (tests_screen_probe_1117):
        // every call on the arming test's thread is counted here so the
        // interior reads (the initial entry's preparation plus each refine
        // re-entry) can be attributed to a specific point of the criterion
        // evaluation. cfg(test): no cost or code on the release path.
        #[cfg(test)]
        crate::manifold::tests_screen_probe_1117::begin_call();
        let mut grams = self.empty_decoder_gram_accumulator();
        self.accumulate_decoder_gram(&mut grams)?;
        // Phase 1 (parallel, READ-ONLY): each atom's rank-revealing eigendecomp
        // depends ONLY on its own data Gram + its own (immutable) atom state, so
        // the per-atom column-map plan `Q_k` is computed independently and
        // collected in atom order. The eigendecomp is deterministic and the plan
        // per atom is a pure function of read-only inputs, so the parallel result
        // is bit-identical to the serial sweep (ordered collect). #1557 — pin the
        // faer eigendecomp GEMM to `Par::Seq` inside each atom worker.
        let plans: Vec<Option<Array2<f64>>> =
            {
                let atoms = &self.atoms;
                let compute_plan =
                    |atom_idx: usize| -> Option<Array2<f64>> {
                        let m = atoms[atom_idx].basis_size();
                        if m == 0 || grams[atom_idx].dim() != (m, m) {
                            return None;
                        }
                        // Symmetrise the bare data Gram `G_k` before the eigendecomposition.
                        let mut data_gram = grams[atom_idx].clone();
                        for i in 0..m {
                            for j in 0..i {
                                let sym = 0.5 * (data_gram[[i, j]] + data_gram[[j, i]]);
                                data_gram[[i, j]] = sym;
                                data_gram[[j, i]] = sym;
                            }
                        }
                        let (evals, evecs) = match data_gram.eigh(Side::Lower) {
                            Ok(pair) => pair,
                            Err(_) => return None,
                        };
                        let max_eig = evals.iter().fold(0.0_f64, |acc, &v| {
                            if v.is_finite() { acc.max(v) } else { acc }
                        });
                        if !(max_eig > 0.0) {
                            // An all-zero data Gram (no assignment mass) is handled by the
                            // fatal pre-fit audit, not by a basis reduction here.
                            return None;
                        }
                        let cutoff = SAE_MANIFOLD_SPECTRAL_RANK_CUTOFF * max_eig;
                        // Eigenvectors whose eigenvalue clears the relative cutoff span the
                        // data-supported subspace `Q_k` (the retained columns).
                        let kept: Vec<usize> = (0..evals.len())
                            .filter(|&idx| {
                                let lambda = evals[idx];
                                lambda.is_finite() && lambda > cutoff
                            })
                            .collect();
                        let r = kept.len();
                        // #4611 — the observe-only screen probe
                        // (tests_screen_probe_1117): record this atom's
                        // pre-reduction spectrum and the screen's decision.
                        // `fires` MUST mirror the two guards below — the
                        // `r == m || r == 0` degenerate bail and the
                        // second-jet requirement — update it if those guards
                        // change. cfg(test): observe-only, no mutation.
                        #[cfg(test)]
                        {
                            let fires =
                                r != m && r != 0 && atoms[atom_idx].basis_second_jet.is_some();
                            let spectrum: Vec<f64> = evals.iter().copied().collect();
                            crate::manifold::tests_screen_probe_1117::record_atom(
                                atom_idx, m, &spectrum, r, fires,
                            );
                        }
                        // Full rank (`r == m`) → the well-conditioned path; leave it
                        // byte-for-byte unchanged. `r == 0` is a degenerate all-null Gram
                        // that the fatal pre-fit audit already rejects; do not reduce to a
                        // zero-width basis here.
                        if r == m || r == 0 {
                            return None;
                        }
                        // Build the orthonormal column map `Q_k` (M × r) from the retained
                        // eigenvectors. The reduction needs an analytic second-jet evaluator
                        // to compose the reduced jets; atoms without one (caller-managed,
                        // e.g. an out-of-band design) keep the historical projector-free
                        // full-`B` path and rely on the LM ridge — the periodic/torus/
                        // sphere/Duchon production atoms all carry a second jet.
                        if atoms[atom_idx].basis_second_jet.is_none() {
                            return None;
                        }
                        let mut q = Array2::<f64>::zeros((m, r));
                        for (col, &eig_idx) in kept.iter().enumerate() {
                            for row in 0..m {
                                q[[row, col]] = evecs[[row, eig_idx]];
                            }
                        }
                        Some(q)
                    };
                let n_atoms = atoms.len();
                let parallel =
                    n_atoms >= SAE_LOSS_PARALLEL_ROW_MIN && gam_runtime::parallel::at_top_level();
                if parallel {
                    use rayon::prelude::*;
                    gam_runtime::parallel::fan_out(|| {
                        (0..n_atoms)
                            .into_par_iter()
                            .map(|atom_idx| with_nested_parallel(|| compute_plan(atom_idx)))
                            .collect()
                    })
                } else {
                    (0..n_atoms).map(compute_plan).collect()
                }
            };
        // Phase 2 (serial): apply the reparametrization to each atom in atom order.
        // Each mutation touches ONLY its own atom, but keep it serial so a failure
        // surfaces the deterministic (lowest-index) error.
        // #4611 — the screen-suppression arm (tests_screen_probe_1117, 12-07):
        // when armed on this thread, the plans are computed (and the
        // observe-only probe above has recorded their spectra and the guards'
        // firing decisions) but NONE is applied — every atom keeps its
        // full-width basis, so the attribution test can contrast the
        // unscreened walk's own convergence with the screened one's. The
        // switch is cfg(test)-gated, thread-local, and RAII-cleared by its
        // arming guard; release code never sees this path.
        #[cfg(test)]
        {
            if crate::manifold::tests_screen_probe_1117::screen_suppression_armed() {
                return Ok(());
            }
        }
        for (atom_idx, plan) in plans.into_iter().enumerate() {
            let Some(q) = plan else { continue };
            self.atoms[atom_idx]
                .reduce_basis_to_subspace(&q)
                .map_err(|err| {
                    format!(
                        "SaeManifoldTerm::reduce_atoms_to_data_supported_rank: atom {atom_idx}: {err}"
                    )
                })?;
        }
        Ok(())
    }

    pub fn run_joint_fit_arrow_schur(
        &mut self,
        target: ArrayView2<'_, f64>,
        rho: &mut SaeManifoldRho,
        analytic_penalties: Option<&AnalyticPenaltyRegistry>,
        max_iter: usize,
        step_size: f64,
        ridge_ext_coord: f64,
        ridge_beta: f64,
    ) -> Result<SaeManifoldLoss, String> {
        self.run_joint_fit_arrow_schur_with_termination_policy(
            target,
            rho,
            analytic_penalties,
            max_iter,
            step_size,
            ridge_ext_coord,
            ridge_beta,
            true,
        )
        .map(|outcome| outcome.loss)
    }

    /// The joint fit as a converged solve, for a caller that scores or returns the
    /// state it fitted. It runs the ordinary termination policy and returns the
    /// loss only from an exit that certifies convergence
    /// ([`JointFitTermination::certifies_convergence`]). It refuses every other
    /// exit: the uncertified ordinary exits, the zero-iteration freeze and an
    /// exhausted window. [`Self::run_joint_fit_arrow_schur`] reports the loss of
    /// whatever state the window ended at.
    pub(crate) fn run_joint_fit_arrow_schur_to_convergence(
        &mut self,
        target: ArrayView2<'_, f64>,
        rho: &mut SaeManifoldRho,
        analytic_penalties: Option<&AnalyticPenaltyRegistry>,
        max_iter: usize,
        step_size: f64,
        ridge_ext_coord: f64,
        ridge_beta: f64,
    ) -> Result<SaeManifoldLoss, String> {
        let outcome = self.run_joint_fit_arrow_schur_with_termination_policy(
            target,
            rho,
            analytic_penalties,
            max_iter,
            step_size,
            ridge_ext_coord,
            ridge_beta,
            true,
        )?;
        if outcome.termination.certifies_convergence() {
            return Ok(outcome.loss);
        }
        Err(format!(
            "SaeManifoldTerm::run_joint_fit_arrow_schur_to_convergence: the joint fit's \
             {max_iter}-iteration window ended at {:?}, which certifies no convergence, so its \
             state is not a converged fit",
            outcome.termination
        ))
    }

    /// Evidence-gradient inner polish. The ordinary fit accepts the documented
    /// coarse KKT band immediately; a Laplace value paired with an implicit
    /// derivative cannot do that, because the resulting warm-start map is flat
    /// inside the band while the analytic adjoint differentiates the exact root.
    /// Keep the same KKT tolerance as an admission certificate, but bypass its
    /// loop-top early exit: a state inside the coarse band is not an idempotent
    /// root, so it cannot define the state response used by an implicit
    /// evidence derivative. Evidence therefore retains only the actual
    /// no-descent / proximal-no-strict-decrease termination routes before the
    /// undamped cache is formed (#2253).
    pub(crate) fn run_joint_fit_arrow_schur_for_quasi_laplace(
        &mut self,
        target: ArrayView2<'_, f64>,
        rho: &mut SaeManifoldRho,
        analytic_penalties: Option<&AnalyticPenaltyRegistry>,
        max_iter: usize,
        step_size: f64,
        ridge_ext_coord: f64,
        ridge_beta: f64,
    ) -> Result<EvidenceJointFitOutcome, String> {
        // Entry preparation is part of the evidence map too: rank reduction,
        // frame activation, collapse guards, and cold-start placement all run
        // before the Newton loop's explicit `state_moved` tracking begins. Keep
        // an exact snapshot here so none of those model transitions can be
        // mistaken for an idempotent re-entry. The snapshot is differential
        // (large basis caches are deterministic and omitted), so this does not
        // copy the dominant N x M storage.
        let entry_state = self.snapshot_mutable_state();
        let entry_temperature = self.assignment.mode.temperature();
        let outcome = self.run_joint_fit_arrow_schur_with_termination_policy(
            target,
            rho,
            analytic_penalties,
            max_iter,
            step_size,
            ridge_ext_coord,
            ridge_beta,
            false,
        )?;
        if matches!(
            outcome.termination,
            JointFitTermination::Stationary { .. }
                | JointFitTermination::NonFinitePreStep
                | JointFitTermination::ProximalCorrectionFailed
        ) {
            return Err(
                "SaeManifoldTerm::run_joint_fit_arrow_schur_for_quasi_laplace: heuristic \
                 termination escaped the evidence policy"
                    .to_string(),
            );
        }
        let entry_state_recurred = self.matches_mutable_state(&entry_state)
            && self.assignment.mode.temperature().to_bits() == entry_temperature.to_bits();
        // `GumbelTemperatureSchedule::step` advances its counter even when the
        // emitted temperature equals the currently installed value (notably its
        // first `tau_start` step). Such a call has not reached an idempotent
        // evidence map if the NEXT re-entry will anneal to a different objective.
        // At the temperature floor `current_tau(iter_count)` stays bit-identical,
        // so a genuinely settled schedule remains certifiable.
        let temperature_stable_on_reentry =
            self.temperature_schedule.as_ref().is_none_or(|schedule| {
                schedule.current_tau(schedule.iter_count).to_bits()
                    == self.assignment.mode.temperature().to_bits()
            });
        // Evaluate the conjunction clause by clause so the first false one can be
        // named. The order is the causal one: a pass that never reached a settled
        // root explains a state move, which explains a non-recurrence.
        let settled_root = matches!(
            outcome.termination,
            JointFitTermination::Frozen | JointFitTermination::NoStrictDecrease
        );
        let gap = if !settled_root {
            EvidenceFixedPointGap::NotASettledRoot
        } else if outcome.state_moved {
            // Name the site: `termination` is a fact about the Newton loop while
            // `state_moved` is an OR over the whole call, so a settled-root
            // termination paired with a move is only readable once you know
            // WHICH of the four out-of-loop sites fired.
            EvidenceFixedPointGap::StateMoved(
                outcome
                    .moved_at
                    .unwrap_or(StateMoveSite::AcceptedNewtonStep),
            )
        } else if !entry_state_recurred {
            EvidenceFixedPointGap::StateNotRecurred
        } else if !temperature_stable_on_reentry {
            EvidenceFixedPointGap::TemperatureStillAnnealing
        } else {
            EvidenceFixedPointGap::None
        };
        Ok(EvidenceJointFitOutcome {
            loss: outcome.loss,
            fixed_point: gap == EvidenceFixedPointGap::None,
        })
    }

    /// #2228 — the positive part of the data term's residual curvature on every row
    /// block, added to the inner Newton STEP operator only.
    ///
    /// `assemble_arrow_schur` writes the Gauss–Newton row block `J Mₙ Jᵀ` plus PSD
    /// Loewner majorizers of the priors, and every evidence factor keeps exactly that
    /// operator. The exact row curvature of the data term also carries
    /// `R = w·⟨Mₙ r, ∂²fitted⟩`, which Gauss–Newton drops and which is not
    /// sign-definite. Where `R` is positive the step model understates the curvature
    /// and a unit step overshoots: on the logit of an atom with routing mass `a`,
    /// Gauss–Newton curvature is `O(a²)` while `R` is `O(a)`. Measured on the 2132
    /// anchor (pool job 531611, C=3 K=3 softmax): the row gradient norm rises
    /// 10^0.18× across α = 1 steps and falls 10^0.32× across α < 1 steps, a period-2
    /// cycle, while every re-gauge hook left the state untouched. `GN + R₊ ⪰ GN + R`
    /// makes the row block a majorizer of the row-local data term again, so the unit
    /// step no longer overshoots along it. The row–border residual cross term is not
    /// added, and an atom without analytic second jets contributes no coordinate
    /// second-derivative term.
    ///
    /// No curvature is added along a row's sub-floor null directions. They are taken
    /// from the Gauss–Newton block before the addition and returned per row for the
    /// step's null projection, so the step still freezes exactly the directions the
    /// evidence log-det deflates; recomputing them from the augmented block would let
    /// `R₊` lift a deflated radial null above the relative floor.
    fn add_step_row_residual_curvature(
        &self,
        sys: &mut ArrowSchurSystem,
        target: ArrayView2<'_, f64>,
    ) -> Result<Vec<Vec<Array1<f64>>>, String> {
        use rayon::prelude::*;
        let n = self.n_obs();
        let p = self.output_dim();
        let k_atoms = self.k_atoms();
        if sys.rows.len() != n || sys.row_dims.len() != n || target.dim() != (n, p) {
            return Ok(sys
                .rows
                .iter()
                .map(|row| row_sub_floor_null_directions(row.htt.view()))
                .collect());
        }
        let q_dense = self.assignment.row_block_dim();
        let assignment_dim = self.assignment.assignment_coord_dim();
        let coord_offsets = self.assignment.coord_offsets();
        let logits_fixed = self.assignment.logits_are_fixed();
        let inv_tau = 1.0 / self.assignment.mode.temperature();
        let softmax = matches!(self.assignment.mode, AssignmentMode::Softmax { .. });
        let second_jets = self.atom_second_jets()?;
        let layout = self.last_row_layout.as_ref();
        let whitens = self
            .row_metric
            .as_ref()
            .is_some_and(|metric| metric.whitens_likelihood());
        let row_weights = self.row_loss_weights.as_deref();
        let row_dims = sys.row_dims.clone();
        let row_curvature = |row: usize, q_row: usize| -> Result<Option<Array2<f64>>, String> {
            // Coordinate blocks of this row as `(atom, first slot)`.
            let blocks: Vec<(usize, usize)> = match layout {
                Some(layout) => {
                    if q_row != layout.row_q_active(row) {
                        return Ok(None);
                    }
                    layout.active_atoms[row]
                        .iter()
                        .copied()
                        .zip(layout.coord_starts[row].iter().copied())
                        .collect()
                }
                None => {
                    if q_row != q_dense {
                        return Ok(None);
                    }
                    (0..k_atoms).map(|atom| (atom, coord_offsets[atom])).collect()
                }
            };
            let mut assignments = vec![0.0_f64; k_atoms];
            self.assignment.try_assignments_row_into(row, &mut assignments)?;
            let mut decoded = vec![0.0_f64; k_atoms * p];
            let mut fitted = Array1::<f64>::zeros(p);
            for &(atom, _) in &blocks {
                self.atoms[atom].fill_decoded_row(row, &mut decoded[atom * p..(atom + 1) * p]);
                for out in 0..p {
                    fitted[out] += assignments[atom] * decoded[atom * p + out];
                }
            }
            let mut residual = Array1::<f64>::zeros(p);
            for out in 0..p {
                residual[out] = fitted[out] - target[[row, out]];
            }
            let probe: Vec<f64> = match self.row_metric.as_ref() {
                Some(metric) if whitens => metric.apply_metric_row(row, residual.view()),
                _ => residual.to_vec(),
            };
            if probe.len() != p {
                return Ok(None);
            }
            let weight = row_weights.map_or(1.0, |weights| weights[row]);
            let contract = |values: &[f64]| -> f64 {
                weight * values.iter().zip(probe.iter()).map(|(a, b)| a * b).sum::<f64>()
            };
            let mut curvature = Array2::<f64>::zeros((q_row, q_row));
            // Coordinate–coordinate, same atom: `a_k·⟨Mr, ∂²f_k/∂t_a∂t_b⟩`.
            let mut second = vec![0.0_f64; p];
            for &(atom, start) in &blocks {
                let a_k = assignments[atom];
                let d = self.assignment.coords[atom].latent_dim();
                let jet = &second_jets[atom];
                let decoder = self.atoms[atom].decoder_coefficients();
                for axis_a in 0..d {
                    for axis_b in 0..d {
                        second.fill(0.0);
                        for basis in 0..decoder.nrows() {
                            let jet_value = jet[[row, basis, axis_a, axis_b]];
                            if jet_value == 0.0 {
                                continue;
                            }
                            for out in 0..p {
                                second[out] += jet_value * decoder[[basis, out]];
                            }
                        }
                        curvature[[start + axis_a, start + axis_b]] += a_k * contract(&second);
                    }
                }
            }
            if layout.is_none() && assignment_dim > 0 {
                // `⟨Mr, f_k − fitted⟩` for softmax, `⟨Mr, f_k⟩` for independent gates.
                let channel: Vec<f64> = (0..k_atoms)
                    .map(|atom| {
                        let shifted: Vec<f64> = (0..p)
                            .map(|out| {
                                let base = if softmax { fitted[out] } else { 0.0 };
                                decoded[atom * p + out] - base
                            })
                            .collect();
                        contract(&shifted)
                    })
                    .collect();
                let mut derivative = vec![0.0_f64; p];
                for j in 0..assignment_dim {
                    if logits_fixed {
                        continue;
                    }
                    let a_j = assignments[j];
                    // Logit–logit: `Σ_k ∂²a_k/∂z_j∂z_l · ⟨Mr, f_k⟩`.
                    for l in 0..assignment_dim {
                        let a_l = assignments[l];
                        let value = if softmax {
                            let diagonal = if j == l { a_j * channel[j] } else { 0.0 };
                            (diagonal - a_j * a_l * (channel[j] + channel[l])) * inv_tau * inv_tau
                        } else if j == l {
                            a_j * (1.0 - a_j) * (1.0 - 2.0 * a_j) * channel[j] * inv_tau * inv_tau
                        } else {
                            0.0
                        };
                        curvature[[j, l]] += value;
                    }
                    // Logit–coordinate: `∂a_k/∂z_j · ⟨Mr, ∂f_k/∂t_a⟩`.
                    for &(atom, start) in &blocks {
                        let gate_derivative = if softmax {
                            let kronecker = if atom == j { 1.0 } else { 0.0 };
                            assignments[atom] * (kronecker - a_j) * inv_tau
                        } else if atom == j {
                            a_j * (1.0 - a_j) * inv_tau
                        } else {
                            0.0
                        };
                        if gate_derivative == 0.0 {
                            continue;
                        }
                        for axis in 0..self.assignment.coords[atom].latent_dim() {
                            self.atoms[atom].fill_decoded_derivative_row(row, axis, &mut derivative);
                            let value = gate_derivative * contract(&derivative);
                            curvature[[j, start + axis]] += value;
                            curvature[[start + axis, j]] += value;
                        }
                    }
                }
            }
            Ok(Some(curvature))
        };
        let add_positive_part = |curvature: Array2<f64>,
                                 nulls: &[Array1<f64>],
                                 htt: &mut Array2<f64>|
         -> Result<(), String> {
            let q_row = curvature.nrows();
            let mut symmetric = curvature;
            for i in 0..q_row {
                for j in 0..i {
                    let value = 0.5 * (symmetric[[i, j]] + symmetric[[j, i]]);
                    symmetric[[i, j]] = value;
                    symmetric[[j, i]] = value;
                }
            }
            if htt.dim() != (q_row, q_row) || !symmetric.iter().all(|value| value.is_finite()) {
                return Ok(());
            }
            let (evals, evecs) = symmetric.eigh(Side::Lower).map_err(|e| {
                format!(
                    "SaeManifoldTerm::add_step_row_residual_curvature: row block \
                     eigendecomposition failed: {e}"
                )
            })?;
            let mut positive = Array2::<f64>::zeros((q_row, q_row));
            for (index, &lambda) in evals.iter().enumerate() {
                if !(lambda > 0.0) {
                    continue;
                }
                for i in 0..q_row {
                    let left = lambda * evecs[[i, index]];
                    for j in 0..q_row {
                        positive[[i, j]] += left * evecs[[j, index]];
                    }
                }
            }
            // `(I − vvᵀ)R₊(I − vvᵀ)` over the orthonormal null directions.
            for null in nulls {
                if null.len() != q_row {
                    continue;
                }
                let applied = positive.dot(null);
                let along = null.dot(&applied);
                for i in 0..q_row {
                    for j in 0..q_row {
                        positive[[i, j]] +=
                            along * null[i] * null[j] - null[i] * applied[j] - applied[i] * null[j];
                    }
                }
            }
            for i in 0..q_row {
                for j in 0..q_row {
                    htt[[i, j]] += positive[[i, j]];
                }
            }
            Ok(())
        };
        if n >= SAE_LOSS_PARALLEL_ROW_MIN && gam_runtime::parallel::at_top_level() {
            gam_runtime::parallel::fan_out(|| {
                sys.rows
                    .par_iter_mut()
                    .enumerate()
                    .map(|(row, block)| -> Result<Vec<Array1<f64>>, String> {
                        with_nested_parallel(|| {
                            let nulls = row_sub_floor_null_directions(block.htt.view());
                            if let Some(curvature) = row_curvature(row, row_dims[row])? {
                                add_positive_part(curvature, &nulls, &mut block.htt)?;
                            }
                            Ok(nulls)
                        })
                    })
                    .collect()
            })
        } else {
            let mut step_row_nulls = Vec::with_capacity(n);
            for (row, block) in sys.rows.iter_mut().enumerate() {
                let nulls = row_sub_floor_null_directions(block.htt.view());
                if let Some(curvature) = row_curvature(row, row_dims[row])? {
                    add_positive_part(curvature, &nulls, &mut block.htt)?;
                }
                step_row_nulls.push(nulls);
            }
            Ok(step_row_nulls)
        }
    }

    pub(crate) fn run_joint_fit_arrow_schur_with_termination_policy(
        &mut self,
        target: ArrayView2<'_, f64>,
        rho: &mut SaeManifoldRho,
        analytic_penalties: Option<&AnalyticPenaltyRegistry>,
        max_iter: usize,
        step_size: f64,
        ridge_ext_coord: f64,
        ridge_beta: f64,
        allow_heuristic_termination: bool,
    ) -> Result<JointFitOutcome, String> {
        let joint_fit_entered = std::time::Instant::now();
        // #4611 — the iterate-level probe (tests_screen_probe_1117): one round
        // per joint-fit entry (this entry plus every refine re-entry), so the
        // per-iterate observations below can be attributed to a specific
        // round. cfg(test): the counter only moves on the arming thread.
        #[cfg(test)]
        crate::manifold::tests_screen_probe_1117::begin_joint_fit_round();
        let mut setup_marks: Vec<(&'static str, f64)> = Vec::new();
        *rho = rho.clone().for_assignment(&self.assignment);
        self.assignment.validate_rho_domain(rho)?;
        if !(step_size.is_finite() && step_size > 0.0) {
            return Err(format!(
                "SaeManifoldTerm::run_joint_fit_arrow_schur: step_size must be finite and positive; got {step_size}"
            ));
        }
        // The inner Newton fit fans the per-row assembly, factorization, and
        // reduced-Schur reduction across the global Rayon pool (`into_par_iter`
        // over the `n` rows). Every faer HIGH-LEVEL solver reached from inside
        // those workers — per-row Cholesky / self-adjoint eigendecomposition, the
        // border factorization — reads `faer::get_global_parallelism()` directly.
        // `with_nested_parallel` pins only gam's OWN `matmul` wrapper to
        // `Par::Seq`; it CANNOT reach those faer solvers (they take no parallelism
        // argument). Under faer's default `Par::rayon(0)` each per-row solver
        // therefore re-fans faer's `spindle` barrier pool INTO the already
        // saturated outer Rayon fan-out. Profiling the real behavior fit
        // (n=4000, p=256, K=8) on an H100 showed ~34% of all cycles spinning in
        // `spindle::Barrier::wait_and_clear_while` and a further ~16% in the
        // futex/spinlock slow path, both pure oversubscription overhead. Pinning
        // faer's process-global parallelism to `Par::Seq` for the duration of the
        // inner fit collapses that nested pool: the coarse per-row Rayon
        // parallelism is untouched (it is where the actual parallel speedup
        // lives), and faer's reductions are parallelism-invariant — `Par::Seq`
        // and `Par::rayon` are bit-for-bit identical (`tests_parallelism_invariance_1557`)
        // — so this removes only wasted synchronization, changing no fitted value.
        //
        // Held in a named binding and consumed by the explicit `drop(...)` at the
        // tail return (mirroring `finalize_cap_guard` in run_plan.rs), rather than
        // `let _guard`: the workspace ban-scanner forbids every underscore-leading
        // `let`, and a plain unused `let guard` trips `unused_variables` under
        // `warnings = "deny"`. The guard's Drop still restores the prior
        // parallelism on every early `?`/`return` path via RAII.
        let faer_sequential_inner_fit = gam_linalg::faer_ndarray::FaerSequentialScope::enter();
        self.refresh_basis_from_current_coords()
            .map_err(|err| format!("SaeManifoldTerm::run_joint_fit_arrow_schur: {err}"))?;
        setup_marks.push(("refresh_basis", joint_fit_entered.elapsed().as_secs_f64()));
        // #850 / gam#577 / gam#579 — `max_iter == 0` is a genuine FREEZE of the
        // warm-started inner `(t, β)` state, a verbatim reuse and NOT a
        // convergence request. The caller (`penalized_quasi_laplace_criterion_with_cache_refine_policy`
        // / `penalized_quasi_laplace_criterion_streaming_exact_with_lane`) runs this with `max_iter == 0`
        // precisely to hold β at the seed, then factors once at that frozen
        // iterate (`converge_inner_for_undamped_logdet`'s `inner_max_iter == 0`
        // branch). Everything below — the rank-reduction reparametrization, the
        // decoder-frame activation, the #1003/#976 active-mass / decoder-norm
        // re-seed guards, and especially the #1026 post-loop decoder-LSQ polish —
        // can MOVE β off the seed: the polish refits the decoder to the
        // unpenalised least-squares argmin and commits it whenever the warm-start
        // arrives off that argmin (i.e. for any genuine continuation seed). That
        // silently broke the warm-start reuse the continuation walk depends on
        // (the regression test `seed_inner_state_installs_and_reuses_matching_beta`
        // published a refined hint instead of the seed). So at a zero-iteration
        // freeze we run ONLY the β-neutral basis refresh above and return the loss
        // at the untouched warm-start state. The state is already structurally
        // prepared by the full solve that produced it: any rank reduction
        // (`SubspaceReducedEvaluator`) and decoder frames it needs are persistent
        // on the atoms, so re-running those entry stages here would at best be a
        // no-op and at worst reparametrize the frozen β — neither is wanted under
        // the freeze contract.
        if max_iter == 0 {
            return self.loss(target, rho).map(|loss| JointFitOutcome {
                loss,
                termination: JointFitTermination::Frozen,
                state_moved: false,
                moved_at: None,
            });
        }
        // #1117 root-cause fix — rank-revealing adaptive basis depth, applied
        // FIRST (before frame activation, the identifiability audit, and the
        // outer loop) so every downstream stage sees a full-rank design. A
        // fixed-width decoder basis (e.g. the periodic circle's
        // `[1, sin2πt, cos2πt, sin4πt, cos4πt]`) emits `M_k` columns whether or
        // not the fitted `t`/assignment excite them; on a near-degenerate
        // checkpoint (OLMo `stage1-step0` PCA-32: data Gram rank `3/5`) the
        // unexcited columns make the decoder design rank-deficient BY
        // CONSTRUCTION, flattening the outer penalized quasi-Laplace surface so BFGS stalls. We
        // discover the data-supported subspace `Q_k = range(G_k)` ONCE here from
        // the bare data Gram and, for any rank-deficient atom, REPARAMETRIZE its
        // basis onto that subspace (`Φ̃ = Φ Q_k`, `B̃ = Q_kᵀ B`, `S̃ = Q_kᵀ S Q_k`,
        // and a `SubspaceReducedEvaluator` so the reduction survives every
        // refresh). The reduced design is full-rank, so the identifiability audit
        // passes, the frame profiles the reduced block, the inner solve needs no
        // step-time deflation, and the outer penalized quasi-Laplace log-det is well-conditioned —
        // this SUPERSEDES the prior data-null projector deflation + post-fit
        // range projection for the rank-deficiency case. The depth decision is
        // made once here and held FIXED across the inner Newton walk. A full-rank
        // atom (`base`/`step_2300`, `r_k == M_k`) is left untouched, so its
        // design, decoder, and penalized quasi-Laplace criterion are byte-for-byte the historical
        // full-`B` path.
        //
        // #972 / #977 T1 — magic-by-default decoder-frame activation. Before the
        // outer loop, auto-derive and install the low-rank Grassmann frames
        // (each atom independently, only when the factorization materially
        // shrinks its border and leaves a positive Grassmann dimension). No
        // flag: small-`p` / full-rank atoms stay on the bit-for-bit full-`B`
        // path, so the small-model fits are unchanged; large-ambient-`p`,
        // low-decoder-rank atoms collapse their border `M_k·p → M_k·r_k` and the
        // joint solve runs in the factored coordinate space.
        //
        // Both stages run through `prepare_entry_stages`, the one preparation point that the
        // entries building a criterion over a supplied state also call, so a joint fit and
        // those entries price the same prepared state.
        self.prepare_entry_stages()
            .map_err(|err| format!("SaeManifoldTerm::run_joint_fit_arrow_schur: {err}"))?;
        setup_marks.push(("entry_stages", joint_fit_entered.elapsed().as_secs_f64()));
        // #976 Layer-1 guard ledger is per joint fit for ORDINARY fits: each
        // standalone inner solve gets a fresh re-seed budget and reports only
        // its own breaches. EVIDENCE lanes (`allow_heuristic_termination ==
        // false`) are different: `converge_inner_for_undamped_logdet` re-enters
        // this driver once per refine round (16–64 rounds per criterion
        // evaluation), and clearing here handed every round a fresh per-atom
        // reseed budget — so an atom sitting near its collapse threshold was
        // reseeded roughly once per round, each reseed an unguarded state jump
        // that spikes ‖g‖ at an objective-good iterate (the measured 2.887e8
        // gradient spike in `tests_inner_budget_trajectory_2015`), breaking
        // `refine_round_made_progress`'s monotone-decrease requirement and
        // collapsing the 64× progress budget back to base. The evidence ledger
        // is therefore PER CRITERION EVALUATION: cleared once at the
        // `penalized_quasi_laplace_criterion*` entry, persistent across refine re-entries, so the
        // per-atom budget (`SAE_ATOM_COLLAPSE_RESEED_BUDGET`) genuinely bounds
        // reseeds over the whole converge-to-KKT drive.
        if allow_heuristic_termination {
            self.collapse_events.clear();
        }
        // #1003 — run the active-mass guard at ENTRY (iteration 0), before the
        // pre-fit identifiability audit. A cold seed can hand the fit an atom
        // whose gates are vacuous on every row (the outer seed cascade sweeps
        // ρ states the seeding heuristics never saw); without this call the
        // audit below reports that atom as a fatal rank-0 weighted design and
        // the whole seed dies, even though the #976 guard exists precisely to
        // answer a support collapse with one observable re-seed. The guard's
        // shared per-fit budget applies unchanged: an atom re-seeded here that
        // collapses again mid-fit goes Terminal, which is the structure
        // search's signal, not the inner loop's. Genuinely degenerate bases
        // (zero rows regardless of gates) still fail the audit — correctly.
        self.enforce_active_mass_guard(0, Some(rho))?;
        // #976 decoder arm at entry: if a warm-started decoder arrives already
        // collapsed (e.g. a ρ-sweep state seeded from a prior degenerate fit),
        // reseed it before the audit. An all-zero cold seed has a zero median
        // decoder norm, so the guard returns early and the cold-start path is
        // untouched.
        self.enforce_decoder_norm_guard(target, 0, rho, None)?;
        setup_marks.push(("entry_guards", joint_fit_entered.elapsed().as_secs_f64()));
        // ── Pre-fit decoder identifiability audit ──────────────────────────
        //
        // Each decoder atom `k` contributes `η_i += a_ik · Φ_k(t_ik) · B_k`,
        // with `B_k ∈ ℝ^{M_k × p}`. The decoder Hessian for atom `k` is
        // `H_data = G_k ⊗ I_p` where `G_k = (diag(a_·k)·Φ_k)ᵀ (diag(a_·k)·Φ_k)`
        // (the diagonal `(atom_k, atom_k)` block of the sparse data Gram `G`
        // assembled in `assemble_arrow_schur`); the
        // `p` output channels share the identical `M_k × M_k` Gram, so decoder
        // identifiability is fully determined by the per-atom `(n, M_k)` design
        // `D_k = diag(a_·k)·Φ_k`. The `p`-fold output replication carries no
        // extra structural information and must NOT be materialised — doing so
        // (the former `(n·p, M_k·p)` channel-block route through the
        // cross-block flat audit) broadcast an `(n·p)`-row Jacobian into the
        // `n`-row placeholder design and panicked inside ndarray.
        //
        // We therefore run the rank check directly on each `D_k`. A
        // rank-deficient `D_k` means atom `k`'s decoder block Hessian is
        // singular (its Cholesky will fail or produce garbage steps), which is
        // surfaced as an immediate fatal error. Near-rank-deficient columns are
        // logged as INFO so callers can see which atoms are weakly identified.
        //
        // The check is performed chunk-aware through the per-atom Gram
        // accumulator: the full-batch path is the single-chunk special case.
        // `D_k`'s singular spectrum equals `√spec(G_k)` with
        // `G_k = D_kᵀ D_k`, so accumulating `G_k` over the whole design and
        // taking its eigenvalues reproduces the former pivoted-QR rank exactly
        // while never retaining an `(N × M_k)` design.
        {
            let mut grams = self.empty_decoder_gram_accumulator();
            self.accumulate_decoder_gram(&mut grams)?;
            self.finalize_decoder_identifiability_audit(&grams, self.n_obs())?;
        }
        setup_marks.push(("identifiability_audit", joint_fit_entered.elapsed().as_secs_f64()));
        // #2027 — COLD-START disjoint decoder placement. The joint Newton solve
        // below relies on its first step to place decoder mass from the seed, but an
        // all-≈0 cold decoder is a DEGENERATE stationary start: with every `B_k = 0`
        // the reconstruction is the zero map, the inner gradient can already sit under
        // the relative convergence tolerance, and the loop "converges" and BREAKS at
        // iteration 0 without ever placing a decoder — the fit returns the null
        // reconstruction (EV ≈ 0) and the in-loop co-collapse guard (which the loop
        // body reaches only AFTER an accepted step) never runs. This is the whitened
        // K≥2 co-collapse fingerprint: EV = −0.0, `cocollapse_reseeds = 0`. Give the
        // solve a NON-DEGENERATE start whenever the dictionary decoder has co-vanished
        // at entry: place an initial DISJOINT-subspace decoder by greedy deflation —
        // each atom claims a distinct chunk of the target (the same refit the
        // co-collapse reseed arm uses), so the atoms start on separate structure and
        // the Newton walk has a real coordinate gradient to descend. Gated strictly on
        // a co-vanished decoder (`max_k ‖B_k‖ == 0`, the cold seed): any warm-started
        // or already-placed decoder is left byte-for-byte untouched, so every existing
        // non-cold fit — and the `max_iter == 0` freeze handled above — is unchanged.
        let max_decoder_norm = self
            .atoms
            .iter()
            .map(|atom| atom.decoder_coefficients().iter().map(|v| v * v).sum::<f64>())
            .fold(0.0_f64, f64::max)
            .sqrt();
        if !(max_decoder_norm > 0.0) {
            // Sequential CHART deflation (not just decoder deflation): re-seed each
            // atom's coordinates from the residual left by prior atoms so the atoms
            // align with DISTINCT planted factors and separate, rather than both
            // fitting the dominant factor (high EV, no structure recovery).
            self.seed_cold_start_disjoint_charts(target)?;
        }
        setup_marks.push(("cold_start_charts", joint_fit_entered.elapsed().as_secs_f64()));
        // #2228 — the banks below, the entry sweep and the loop must price one
        // objective. The collapse-prevention gates are installed only at the
        // assembly chokepoint, and `SaeManifoldTerm::clone` resets them to `None`,
        // so a cloned term banked an objective without the barrier energies its
        // first assembly adds. Pool job 604252 (`g5.refine2681.604252.txt`) read the
        // exit warranty compare 5.233943e1 against a 2.556672e0 bank and restore it.
        // Install what that assembly would install, under its own streaming guard.
        if !self.streaming_gates_frozen {
            self.refresh_decoder_repulsion_gate();
            self.refresh_barrier_coactivation_gate();
            self.refresh_amplitude_barrier_gate();
            self.refresh_decoder_incoherence_gate(analytic_penalties);
        }
        // #1026/#2230 — keep the best state found inside this bounded inner
        // solve, keyed on the PENALIZED OBJECTIVE (`prefer_candidate_state`):
        // the same scalar the Armijo lane descends and the outer penalized quasi-Laplace score
        // consumes. The incumbent exists to undo damage from the NON-monotone
        // boundary hooks (collapse reseeds, gauge retraction/pin, frame
        // refresh) — the Armijo walk itself is objective-monotone, so under
        // this key the end-of-loop restore never vetoes legitimate descent.
        // The former EV key did: a walk that traded EV for penalty (the
        // objective's own preference at this ρ) was "restored" back to the
        // high-EV incumbent after EVERY probe, so the outer criterion was
        // priced at ≈ the same ρ-independent state each evaluation and the ρ
        // search flattened into the #2230/#2134 restore-churn grind. EV and
        // coordinate uniformity remain as the tie-break at near-equal
        // objective (#2081), and as telemetry. This is not a PCA shortcut:
        // the incumbent is the normal SAE dictionary state (coords, logits,
        // decoder blocks) produced by the existing seed/reseed + LSQ machinery.
        let mut best_reconstruction_ev = self
            .dictionary_reconstruction_ev(target, rho)
            .unwrap_or(f64::NEG_INFINITY);
        let mut best_reconstruction_obj = self
            .penalized_objective_total(target, rho, analytic_penalties, 1.0)
            .unwrap_or(f64::INFINITY);
        let initial_reconstruction_is_structurally_healthy = best_reconstruction_ev.is_finite()
            && best_reconstruction_obj.is_finite()
            && self.structural_coherence_collapse_detected()?.is_none();
        // #2081 — the incumbent carries its coordinate-uniformity score alongside
        // EV so the keep-best can break (near-)equal-objective ties on coordinate
        // fidelity.
        let mut best_reconstruction_uniformity = if initial_reconstruction_is_structurally_healthy {
            self.coordinate_uniformity_aggregate()?
        } else {
            None
        };
        let mut best_reconstruction_state = if initial_reconstruction_is_structurally_healthy {
            Some(self.snapshot_mutable_state())
        } else {
            best_reconstruction_ev = f64::NEG_INFINITY;
            best_reconstruction_obj = f64::INFINITY;
            None
        };
        // EXIT-BOUNDARY OBJECTIVE WARRANTY bank (#2228 divergence class). The
        // EV-keyed incumbent above is deliberately CONDITIONAL (structural-
        // coherence/EV-gated basin preference), which leaves a gap: on a
        // trajectory where the coherence gate fires from the start, NOTHING is
        // ever banked, the end-of-loop restore has nothing to restore, and a
        // non-monotone boundary mover (a collapse reseed thrown at the budget
        // edge, a gauge hook, a post-loop sweep whose exact block solves
        // themselves fail on the blown state) leaks an amplified iterate to
        // the caller. Chaotic ulp-level trajectory sensitivity made that leak
        // intermittent (fd_2015: the same binary/host/thread-count returned
        // ‖g‖ ≈ 2e-3 or ≈ 3.8e30 run to run before the deterministic-reduction
        // stack pinned the trajectory). This bank is UNCONDITIONAL and keyed
        // on the penalized objective alone — the one scalar the walk descends
        // — so the engine can always honor the contract "never return a state
        // materially worse than the best state it held". Basin preference
        // (EV/uniformity/coherence) is untouched: it still owns WHICH
        // near-equal-objective state is kept; the warranty only forbids
        // returning an objectively degraded one.
        let mut warranty_obj = self
            .penalized_objective_total(target, rho, analytic_penalties, 1.0)
            .unwrap_or(f64::INFINITY);
        let mut warranty_state = if warranty_obj.is_finite() {
            Some(self.snapshot_mutable_state())
        } else {
            None
        };
        // #976 hot-path: the decoder-norm co-collapse guard centers its EV and
        // output-energy signals on the TARGET, an invariant of the whole joint
        // fit. Reduce its per-column means and total centered sum-of-squares ONCE
        // here and hand them to every iteration's guard call, rather than
        // re-reducing the full n×p target on each accepted step (the O(n·p)
        // column pass that dominated the single-threaded inner-loop profile).
        // Bit-identical to the historical per-call reduction (see
        // `TargetCenteredColStats`).
        let target_col_stats = TargetCenteredColStats::compute(target);
        // #2015 line-search step-length warm start (the ‖g‖ crawl mitigation).
        // The Armijo backtracking only CONTRACTS from `initial_step`; carry the
        // previous accepted step forward so the search does not re-discover the
        // same tiny step from `step_size` each iterate. A CLEAN acceptance resets
        // to the full `step_size` (no overshoot evidence), so a hard early iterate
        // never throttles later easy iterates; only a BACKTRACKED acceptance warms
        // forward by one contraction step (`accepted / contraction`). Pure
        // globalization — KKT convergence and typed exhaustion (#2235/#2241)
        // unchanged.
        let warm_growth = 1.0 / BacktrackConfig::default().contraction;
        // #2267/#2762 — resume the WHOLE globalization state the previous
        // re-entry established. The Armijo step length and the two LM ridges
        // describe one optimizer trajectory; resuming only the step length
        // while restoring the ridges to their caller floors made every evidence
        // refinement window spend its first iterations rediscovering the same
        // trust region. The caller values remain hard floors, so a continuation
        // never resumes less damping or a shorter first trial than a cold solve.
        let mut globalization = InnerGlobalizationHint::resume(
            self.inner_globalization_hint,
            step_size,
            ridge_ext_coord,
            ridge_beta,
        );
        // #2015 Levenberg–Marquardt ridge, adapted across iterates. The primary
        // solve (`solve_with_lm_escalation_inner`) escalates the ridge only when
        // the factorization FAILS, so on a well-conditioned-but-nonlinear system
        // it returns the undamped Gauss–Newton step — whose 1-D minimum along the
        // step is a tiny fraction of the full step on a high-residual / ill-posed
        // shape (the GN Hessian mismodels curvature because the dropped
        // residual·∇²r term is large), so Armijo backtracks to ~0.05 every iterate
        // and the KKT residual crawls. Carry an LM ridge that GROWS when the step
        // overshoots (the line search had to backtrack — the observed gain-ratio
        // signal: backtracking depth = ⌈log₂ overshoot⌉) and SHRINKS back toward
        // Gauss–Newton on a clean full-step acceptance. Growing the ridge bends
        // the step from GN toward gradient descent (shorter, better-scaled) so the
        // full step is accepted and real progress resumes; shrinking recovers GN's
        // quadratic convergence as the fit enters its local quadratic basin. Uses
        // ONLY the existing ridge parameters and `SAE_MANIFOLD_LM_RIDGE_FACTOR`
        // (no new tuning knob), floored at the caller's ridges, and reset to them
        // on a proximal-correction fallback (which runs its own escalation).
        // Armijo still refereed the true objective, so descent — and the
        // #2235/#2241 certified-termination / typed-exhaustion contract — is
        // unchanged; only the trajectory to the same certified optimum is.
        let mut termination = JointFitTermination::IterationGrantExhausted;
        let mut state_moved = false;
        // FIRST site to move state — `termination` is set only inside the Newton
        // loop, so without this the out-of-loop sites are unattributable.
        let mut moved_at: Option<StateMoveSite> = None;
        // FIRST-PRINCIPLES ENGINE ORDER (#2228 stage 4, increment 1) — run the
        // deterministic alternating block sweeps BEFORE the joint Newton walk,
        // not only as a post-loop rescue. At fixed gates the problem is
        // structurally easy in blocks: the decoder given coordinates is an
        // EXACTLY solvable penalized linear LS, and the coordinates given the
        // decoder decouple per row with globally enumerable solutions (the
        // companion-matrix projector). Each sweep is objective-monotone by
        // construction (same strict-decrease gate as the historical post-loop
        // polish), deterministic given the seed, and does in O(1) exact block
        // solves what the majorized joint Newton does in O(10²–10³) linear-rate
        // iterations. The Newton walk below then starts inside the sweep fixed
        // point's basin and serves as the joint certifier (logits + cross-block
        // coupling + KKT gate) instead of as the bulk workhorse. The
        // max_iter == 0 freeze already returned above.
        //
        // BOTH LANES sweep at entry, with LANE-DEPENDENT commit floors (see
        // `sweep_blocks_to_objective_fixed_point`): the measured A/B pair
        // proved the entry sweep is BOTH the wide-p divergence kill (a blown
        // or cold entry state's decoder-LSQ decrease is O(objective); removing
        // the entry sweep restored the ‖g‖≈3e27 baseline blow-up bit-for-bit)
        // AND, at the fine floor, the #2253 idempotence breaker on evidence
        // re-entries (per-assembly gate-freeze drift lets each re-entry
        // harvest a fresh ε-decrease ⇒ refused as non-idempotent at 512). The
        // evidence lane therefore commits only MATERIAL decreases
        // (STALL_FRACTION of scale): the rescue passes, the harvest cannot.
        setup_marks.push(("pre_sweep", joint_fit_entered.elapsed().as_secs_f64()));
        if self.sweep_blocks_to_objective_fixed_point(
            target,
            rho,
            analytic_penalties,
            allow_heuristic_termination,
        )? {
            state_moved = true;
            moved_at.get_or_insert(StateMoveSite::EntryBlockSweep);
        }
        // #2731 — one phase clock per iteration. The joint fit is where a
        // criterion evaluation at frontier width spends its wall clock (p=2048,
        // 32 charts: 24 s per iteration, on 1.5 of 128 cores), and a shape that
        // is not attributed to a phase cannot be fixed.
        {
            let mut setup_report = String::new();
            let mut previous_mark = 0.0;
            for (name, at) in &setup_marks {
                setup_report.push_str(&format!(" {name}={:.2}s", at - previous_mark));
                previous_mark = *at;
            }
            // Whether this joint fit runs nested inside a parallel region: every
            // row-parallel pass in this crate fans out only at top level
            // (`gam_runtime::parallel::at_top_level()`), so a criterion evaluated
            // from nested pool work runs its passes serially — the `cpu=1.5/128`
            // shape of #2731.
            log::debug!(
                "[SAE/inner] setup before the first iteration: {:.2}s (max_iter={max_iter}) \
                 phases:{setup_report} entry_sweep={:.2}s nested={} \
                 rayon_threads={}",
                joint_fit_entered.elapsed().as_secs_f64(),
                joint_fit_entered.elapsed().as_secs_f64() - previous_mark,
                !gam_runtime::parallel::at_top_level(),
                rayon::current_num_threads(),
            );
        }
        let mut previous_iteration_end: Option<std::time::Instant> = None;
        for outer_iteration in 0..max_iter {
            let iteration_started = std::time::Instant::now();
            // #4611 — the iterate-level probe (tests_screen_probe_1117): read
            // the per-atom data Gram (the screen's own operand) at THIS
            // iterate — the state the previous iteration's accepted step (or
            // the entry sweep, for iteration 0) left, before the temperature
            // schedule steps and before this iteration's assembly prices it.
            // The armed gate is checked first so non-arming tests pay one
            // thread-local read per iterate. cfg(test), observe-only: the
            // accumulator and its eigendecomposition read `&self`.
            #[cfg(test)]
            if crate::manifold::tests_screen_probe_1117::iterate_recorder_armed() {
                let mut grams = self.empty_decoder_gram_accumulator();
                if self.accumulate_decoder_gram(&mut grams).is_ok() {
                    crate::manifold::tests_screen_probe_1117::record_iterate_grams(
                        outer_iteration,
                        &grams,
                    );
                }
                // #4611 — the displacement stream (12-05): the same iterate's
                // latent-COORDINATE read, per row, against the reference the
                // arming test registered — the heal-phase attribution
                // instrument. Gated on its own flag so `arm()`-only windows
                // pay nothing. cfg(test), observe-only: `as_matrix` copies.
                if crate::manifold::tests_screen_probe_1117::displacement_recorder_armed() {
                    let coords: Vec<Array2<f64>> = self
                        .assignment
                        .coords
                        .iter()
                        .map(|coords| coords.as_matrix())
                        .collect();
                    crate::manifold::tests_screen_probe_1117::record_iterate_displacements(
                        outer_iteration,
                        &coords,
                    );
                }
            }
            let previous_tail_seconds = previous_iteration_end
                .map_or(0.0, |end| end.elapsed().as_secs_f64());
            let temperature_before = self.assignment.mode.temperature();
            if self
                .advance_temperature_schedule()?
                .is_some_and(|temperature| temperature.to_bits() != temperature_before.to_bits())
            {
                state_moved = true;
                moved_at.get_or_insert(StateMoveSite::TemperatureSchedule);
            }
            // ρ (including the ARD precisions) is owned by the outer engine
            // (`SaeManifoldOuterObjective`) and held FIXED across this inner
            // (t, β) Newton solve. The inner loop solves the joint manifold +
            // decoder system at the engine's current ρ; the engine alone
            // moves ρ by minimising the penalised quasi-Laplace score
            // score (see `SaeManifoldTerm::penalized_quasi_laplace_criterion`; #1421: NOT a
            // true normalized-prior REML — the improper softmax/ThresholdGate
            // assignment priors have no finite normalizer). The former in-loop
            // `update_ard_reml` rule (α = n / ‖t‖²) dropped the logdet /
            // effective-dof term and collapsed α on near-degenerate axes; it
            // has been removed in favour of the criterion-driven update.
            let mut sys = self
                .assemble_arrow_schur(target, rho, analytic_penalties)
                .map_err(|err| format!("SaeManifoldTerm::run_joint_fit_arrow_schur: {err}"))?;
            // #2228 — the Newton step's row blocks carry the data term's dropped
            // residual curvature; see `add_step_row_residual_curvature`.
            let step_row_nulls = self
                .add_step_row_residual_curvature(&mut sys, target)
                .map_err(|err| format!("SaeManifoldTerm::run_joint_fit_arrow_schur: {err}"))?;
            let assemble_seconds = iteration_started.elapsed().as_secs_f64();
            let plan = self
                .streaming_plan()
                .map_err(|err| format!("SaeManifoldTerm::run_joint_fit_arrow_schur: {err}"))?
                .admitted_or_error(self.n_obs(), self.output_dim(), self.k_atoms())
                .map_err(|err| format!("SaeManifoldTerm::run_joint_fit_arrow_schur: {err}"))?;
            let mut solve_options = plan.solve_options().with_gpu_policy(self.gpu_policy);
            // #1017 allocation residency across ACCEPTED nonlinear iterates.
            // The retained handle owns device allocations only; `prepare_*`
            // overwrites every ridge-independent operand from this freshly
            // assembled `sys` (or rebuilds on shape drift). The LM ladder then
            // recomputes `ainv` for each ridge trial as before. No factor or
            // numerical block crosses the accepted-iterate boundary.
            let existing_resident_frame = self.arrow_assembly_workspace.resident_frame.take();
            let resident_frame = prepare_sae_resident_frame(
                &sys,
                &solve_options,
                existing_resident_frame,
            )
            .map_err(|error| {
                format!(
                    "SaeManifoldTerm::run_joint_fit_arrow_schur: resident GPU frame preparation failed: {error}"
                )
            })?;
            solve_options.sae_resident_frame = resident_frame;
            self.arrow_assembly_workspace.resident_frame = solve_options.sae_resident_frame.clone();
            // Inner Newton step with principled LM-style ridge escalation. The
            // PCA-seed starting state on a small batch (e.g. `predict` on a
            // strict subset of the training set) can produce a per-row
            // `H_tt + ridge_t·I` whose Cholesky has a negative pivot, or a
            // near-singular Schur complement, at the caller's nominal ridges.
            // Rather than abort, mirror the proximal-correction outer wrapper
            // and grow both ridges geometrically until the linear system
            // factors. This is the same LM-trust-region damping the convergent
            // proximal_correction path applies; we route it through the same
            // factor-failure error variants so legitimate, non-recoverable
            // errors (PCG divergence with no factor failure, adaptive-step
            // exhaustion, …) still surface immediately.
            let (mut delta_ext_coord, mut delta_beta, _diag) =
                solve_with_lm_escalation_inner(
                    &sys,
                    globalization.lm_ridge_t,
                    globalization.lm_ridge_b,
                    &solve_options,
                )
                .map_err(|err| format!("SaeManifoldTerm::run_joint_fit_arrow_schur: {err}"))?;
            let solve_done_seconds = iteration_started.elapsed().as_secs_f64();
            // #1095/#2228 (second root) — per-row STEP gauge fixing. On a chart
            // over-parametrized for its intrinsic data dimension (d=2 chart on an
            // intrinsically 1-D circle) every per-row `H_tt` carries a rank-1
            // radial null whose direction ROTATES per row (the null is the radial
            // unit vector `(cosθ_i, sinθ_i)`, distinct for every row — NOT a chart
            // axis, so no global/per-atom axis reduction can capture it). The
            // undamped acceptance factorizations in `penalized_quasi_laplace_criterion` already deflate
            // that null to UNIT stiffness (`log 1 = 0`, ρ-independent) so the
            // criterion log-det is finite — but the coordinate SOLVE here does not:
            // `solve_with_lm_escalation_inner` LM-ridge-damps the near-null block,
            // leaving a small-but-nonzero step along the radial null (the data is
            // radially FLAT, not absent, so `g_null ≠ 0` at finite noise). Those
            // sub-floor steps ACCUMULATE across the cumulative outer ρ-walk, walking
            // `t` off the unit circle → the decoder loses angular resolution
            // (reconstruction collapses) and the inner optimum — hence the REML
            // criterion — becomes warm-start dependent rather than a function of ρ.
            //
            // True gauge fixing is a projection: subtract each row's sub-floor null
            // direction from that row's coordinate step so there is ZERO motion along
            // a deflated direction, period, while the identifiable (angular)
            // complement keeps the exact LM/Newton step. `row_sub_floor_null_directions`
            // uses the IDENTICAL spectral floor + hysteresis the criterion deflation
            // uses, so the step freezes exactly what the log-det deflated. The directions
            // come from the Gauss–Newton row block, taken before the step's residual
            // curvature was added (`add_step_row_residual_curvature`). It returns
            // EMPTY for a genuinely full-rank row (a well-conditioned block, or a
            // merely-ill-conditioned NON-null K>1 block whose weak but data-supported
            // direction must stay with the LM damping, not be frozen) and for
            // radius-curved circle data (the radial eigenvalue lifts above the floor)
            // — so healthy fits are bit-for-bit unchanged and the fix is auto-undone
            // wherever the chart is not over-parametrized. Projecting the coordinate
            // block alone is sufficient: the null's cross-coupling to β flows through
            // `H_tβ = ∂²/∂t∂β`, built from the SAME decoded derivative that vanishes
            // in the radial direction, so it is second-order small; the dominant
            // drift is the direct `Δt` null component removed here, and any residual
            // β coupling is re-solved next iterate from the on-circle state.
            // Each row projects its own sub-floor null directions out of ONLY its
            // own `[off..off+di]` coordinate segment (disjoint segments keyed by
            // `row_offsets`), so the rows are independent. Fan out over the SAE row
            // count, handing each row-chunk its own contiguous output slice via
            // `split_at_mut` keyed on `row_offsets` (the same disjoint-segment idiom
            // `back_substitute_delta_t` uses). Disjoint writes ⇒ no reduction, no
            // run-to-run drift — bit-identical to the serial sweep.
            let n_rows = sys.rows.len();
            let parallel =
                n_rows >= SAE_LOSS_PARALLEL_ROW_MIN && gam_runtime::parallel::at_top_level();
            if parallel {
                use rayon::prelude::*;
                const CHUNK: usize = 64;
                let row_offsets = &sys.row_offsets;
                let dt_slice = delta_ext_coord
                    .as_slice_mut()
                    .expect("delta_ext_coord contiguous");
                let n_chunks = n_rows.div_ceil(CHUNK);
                let mut remaining = dt_slice;
                let mut segments: Vec<(usize, &mut [f64])> = Vec::with_capacity(n_chunks);
                let mut prev_end = 0usize;
                for chunk in 0..n_chunks {
                    let start = chunk * CHUNK;
                    let end = (start + CHUNK).min(n_rows);
                    let seg_len = row_offsets[end] - row_offsets[start];
                    assert!(
                        prev_end == row_offsets[start],
                        "sae gauge-fix: non-contiguous row segment at chunk start {start} \
                         (prev_end={prev_end}, row_offset={})",
                        row_offsets[start]
                    );
                    let (seg, rest) = remaining.split_at_mut(seg_len);
                    remaining = rest;
                    segments.push((start, seg));
                    prev_end = row_offsets[end];
                }
                gam_runtime::parallel::fan_out(|| {
                    segments.into_par_iter().for_each(|(start, seg)| {
                        let end = (start + CHUNK).min(n_rows);
                        let mut local = 0usize;
                        for row_idx in start..end {
                            let di = sys.row_dims[row_idx];
                            // #1557 — the null-direction eigendecomp (`sym.eigh`) issues a
                            // faer GEMM; pin it to `Par::Seq` inside this row worker so it
                            // does not re-fan the outer pool (bit-identical result).
                            for dir in &step_row_nulls[row_idx] {
                                if dir.len() != di {
                                    continue;
                                }
                                let mut dot = 0.0;
                                for a in 0..di {
                                    dot += dir[a] * seg[local + a];
                                }
                                for a in 0..di {
                                    seg[local + a] -= dot * dir[a];
                                }
                            }
                            local += di;
                        }
                    })
                });
            } else {
                for row_idx in 0..n_rows {
                    let off = sys.row_offsets[row_idx];
                    let di = sys.row_dims[row_idx];
                    for dir in &step_row_nulls[row_idx] {
                        if dir.len() != di {
                            continue;
                        }
                        let mut dot = 0.0;
                        for a in 0..di {
                            dot += dir[a] * delta_ext_coord[off + a];
                        }
                        for a in 0..di {
                            delta_ext_coord[off + a] -= dot * dir[a];
                        }
                    }
                }
            }
            // Rounding floor on the directional decrease. When the gradient is
            // nearly orthogonal to the Newton step (ill-conditioned
            // near-convergence), `directional_decrease` collapses into the
            // rounding of its own contraction, where its sign carries no
            // information and the Armijo bound
            // `pre_step_total − c1·step·directional_decrease` would "accept" on
            // rounding noise. The floor below is that contraction's accumulation
            // band `γ_terms·Σ|gᵢΔᵢ|` (`NewtonDirectionalDecrease::rounding_band`);
            // a decrease at or inside it is no resolved descent.
            let mut grad_norm_sq = 0.0;
            for (row_idx, row) in sys.rows.iter().enumerate() {
                let di = sys.row_dims[row_idx];
                for axis in 0..di {
                    grad_norm_sq += row.gt[axis] * row.gt[axis];
                }
            }
            // #2228 — the row (coordinate + logit) and decoder-border shares of ‖g‖
            // for the per-iteration trace. A residual the step does not contract
            // lives in one block, and the joint norm cannot say which. The joint
            // accumulator keeps its historical summation order.
            let row_grad_norm = grad_norm_sq.sqrt();
            // The logit slots lead every dense row block; a compact (TopK) row
            // carries none.
            let logit_dim = self.assignment.assignment_coord_dim();
            let dense_row_dim = self.assignment.row_block_dim();
            let mut logit_grad_norm_sq = 0.0;
            for (row_idx, row) in sys.rows.iter().enumerate() {
                if sys.row_dims[row_idx] == dense_row_dim {
                    for axis in 0..logit_dim {
                        logit_grad_norm_sq += row.gt[axis] * row.gt[axis];
                    }
                }
            }
            let logit_grad_norm = logit_grad_norm_sq.sqrt();
            let mut beta_grad_norm_sq = 0.0;
            for idx in 0..sys.k {
                grad_norm_sq += sys.gb[idx] * sys.gb[idx];
                beta_grad_norm_sq += sys.gb[idx] * sys.gb[idx];
            }
            let beta_grad_norm = beta_grad_norm_sq.sqrt();
            let grad_norm = grad_norm_sq.sqrt();
            let iterate_scale = self.inner_iterate_scale();
            let grad_tolerance = SAE_MANIFOLD_INNER_GRAD_REL_TOL * iterate_scale;
            let step_tolerance = SAE_MANIFOLD_INNER_STEP_REL_TOL * iterate_scale;
            let lambda_smooth = rho.lambda_smooth_vec()?;
            let quotient_grad_norm =
                self.quotient_gradient_norm_from_system(&sys, grad_norm_sq, &lambda_smooth);
            // Stop only on stationarity in the raw chart or on the identified
            // quotient. A tiny quotient Newton step is a globalization diagnostic,
            // not a KKT certificate: on K=1 near-isotropic clouds it can be tiny
            // along the chart gauge while the outer residual remains large.
            if allow_heuristic_termination
                && (grad_norm <= grad_tolerance || quotient_grad_norm <= grad_tolerance)
            {
                termination = JointFitTermination::Stationary {
                    grad_norm,
                    quotient_grad_norm,
                    tol: grad_tolerance,
                };
                self.reclaim_arrow_assembly_workspace(&mut sys);
                break;
            }
            let mut step_norm_sq = 0.0;
            for &v in delta_ext_coord.iter() {
                step_norm_sq += v * v;
            }
            for &v in delta_beta.iter() {
                step_norm_sq += v * v;
            }
            let mut quotient_step_norm = step_norm_sq.sqrt();
            if delta_ext_coord.len() == self.n_obs() * self.assignment.row_block_dim()
                && delta_beta.len() == self.factored_border_dim()
            {
                let quotient_step_norm_sq = self.quotient_newton_step_norm_sq(
                    delta_ext_coord.view(),
                    delta_beta.view(),
                    step_norm_sq,
                    &lambda_smooth,
                )?;
                quotient_step_norm = quotient_step_norm_sq.sqrt();
                // #2267 — the trust region the unit step needs.
                //
                // Lifting the step ceiling lets the line search reach `α = 1`, which
                // is what buys the superlinear tail — but a Newton step is only
                // credible over the region where its LOCAL MODEL is, and Armijo
                // alone does not bound that: a monotone objective decrease is
                // compatible with a single long step crossing into a different
                // basin (measured: a K=2 fixture whose decoders walk to
                // ‖B‖ ≈ 0.2 and trip the co-collapse guard). Step length and
                // model credibility are two different controls and the code had
                // only been using one of them, with `step_size` accidentally
                // standing in for both.
                //
                // The scale-free statement of "where the model is credible" is the
                // state's own magnitude: one iterate may not move the iterate
                // further than the iterate itself. That is `inner_iterate_scale`,
                // already the scale the KKT tolerance is measured against, so no
                // new constant enters. Near convergence the Newton step is far
                // inside this region and `α = 1` is untouched — exactly where it
                // matters — while a wild early step is clipped instead of taken.
                // Any caller-supplied radius still applies on top.
                let trust_radius = solve_options.trust_region.radius.min(iterate_scale);
                if quotient_step_norm > trust_radius
                    && trust_radius.is_finite()
                    && trust_radius > 0.0
                {
                    let scale = trust_radius / quotient_step_norm;
                    delta_ext_coord.mapv_inplace(|v| v * scale);
                    delta_beta.mapv_inplace(|v| v * scale);
                    step_norm_sq *= scale * scale;
                    quotient_step_norm = trust_radius;
                }
            }
            if quotient_step_norm <= step_tolerance {
                log::trace!(
                    "SAE inner quotient step {:.3e} <= tol {:.3e} with non-stationary gradient \
                     raw={:.3e}, quotient={:.3e}; continuing after quotient trust-region gate",
                    quotient_step_norm,
                    step_tolerance,
                    grad_norm,
                    quotient_grad_norm
                );
            }
            let decrease = sae_manifold_newton_directional_decrease(
                &sys,
                delta_ext_coord.view(),
                delta_beta.view(),
            );
            let directional_decrease = decrease.value;
            let directional_decrease_floor = decrease.rounding_band;
            // Capture the exact state whose assembled gradient/Hessian produced
            // `sys`, then evaluate the Armijo baseline from that same state.
            // Assembly installs compact active-set layout in `last_row_layout`;
            // computing the baseline after that mutation prevents comparing a
            // trial at one represented state against a bound from another.
            //
            // Each rejected trial restores from this snapshot in place; the
            // static atom metadata, smoothness penalties and basis-evaluator
            // `Arc`s are never re-cloned. This replaces the per-halving full
            // `self.clone()`, whose dominant cost was copying the
            // `O(N·M·d)` `basis_jacobian` and `O(N·M)` `basis_values` on every
            // backtrack.
            let snapshot = self.snapshot_mutable_state();
            let pre_step =
                self.penalized_objective_banded(target, rho, analytic_penalties, 1.0)?;
            let pre_step_total = pre_step.value;
            // #4077 — the rounding band of every trial objective this iteration
            // evaluates, by value bits, so an evidence lane's acceptance compares a
            // decrease with the resolution of the two values it subtracts.
            let trial_bands: std::cell::RefCell<Vec<(u64, f64)>> =
                std::cell::RefCell::new(Vec::new());
            let evaluate_trial = |term: &mut Self| -> Result<f64, String> {
                let banded = term.penalized_objective_banded(target, rho, analytic_penalties, 1.0)?;
                trial_bands.borrow_mut().push((banded.value.to_bits(), banded.band));
                Ok(banded.value)
            };
            let trial_band = |value: f64| {
                trial_bands
                    .borrow()
                    .iter()
                    .rev()
                    .find(|&&(bits, _)| bits == value.to_bits())
                    .map_or(f64::INFINITY, |&(_, band)| band)
            };
            if !pre_step_total.is_finite() {
                // Pre-step state is unperturbed here; restore is a no-op but
                // keeps the invariant explicit.
                self.restore_mutable_state(&snapshot)?;
                self.reclaim_arrow_assembly_workspace(&mut sys);
                if !allow_heuristic_termination {
                    return Err(
                        "SaeManifoldTerm::run_joint_fit_arrow_schur: evidence polish \
                         encountered a non-finite pre-step objective"
                            .to_string(),
                    );
                }
                termination = JointFitTermination::NonFinitePreStep;
                break;
            }
            // A non-descent Newton direction (gᵀΔ ≤ 0 or below the rounding
            // floor) is only a STOPPING criterion when the iterate is actually
            // stationary: the floor exists for benign ill-conditioned
            // near-convergence, where `gᵀΔ` collapses to rounding noise while
            // ‖g‖ is already tiny. In degenerate multi-atom geometry (gate
            // tug-of-war, rank-deficient duchon columns) the LM solve factors
            // with a near-zero pivot, the step is dominated by that near-null
            // direction, and `gᵀΔ/(‖g‖·‖Δ‖)` collapses while ‖g‖ is HUGE —
            // breaking there silently froze the iterate and let the
            // `penalized_quasi_laplace_criterion` refine loop re-measure the same point until its
            // budget died (the constant-‖g‖=1e12 signature). Gate the break on
            // genuine KKT stationarity — the SAME iterate-scaled tolerance
            // `penalized_quasi_laplace_criterion` uses — and otherwise fall through to the
            // proximal-correction ridge escalation below: heavier LM damping
            // bends the step toward steepest descent, which is always a
            // descent direction for a consistent gradient.
            let descent_direction_ok = directional_decrease.is_finite()
                && directional_decrease > 0.0
                && directional_decrease > directional_decrease_floor;
            // No Armijo bound is meaningful along a non-descent direction, so
            // the whole line search is gated on `descent_direction_ok` and a
            // non-descent delta routes straight to the proximal correction.
            // The ordinary-fit coarse KKT gate above already breaks on a small
            // gradient; evidence polish intentionally bypasses that gate, so
            // the non-descent route is also its numerical fixed-point route:
            // try the existing proximal correction once, then stop below when
            // even that correction cannot produce a strict objective decrease.
            // Each trial re-applies the Newton step from the pre-step
            // `snapshot` (reset-before-reapply after the first trial); a trial
            // whose step application or objective evaluation errors is INVALID
            // (`Ok(None)`), halving without consulting the Armijo test.
            let mut first_trial = true;
            let accepted_step = if descent_direction_ok {
                backtracking_line_search::<_, String>(
                    BacktrackConfig {
                        initial_step: globalization.warm_step,
                        max_steps: SAE_MANIFOLD_MAX_LINESEARCH_HALVINGS + 1,
                        ..BacktrackConfig::default()
                    },
                    |trial_step_size| {
                        if !std::mem::take(&mut first_trial) {
                            self.restore_mutable_state(&snapshot)?;
                        }
                        Ok(self
                            .apply_newton_step(
                                delta_ext_coord.view(),
                                delta_beta.view(),
                                trial_step_size,
                            )
                            .and_then(|()| evaluate_trial(self))
                            .ok()
                            .map(|post_step_total| (post_step_total, ())))
                    },
                    |trial_step_size, post_step_total| {
                        let armijo_bound = pre_step_total
                            - SAE_MANIFOLD_ARMIJO_C1 * trial_step_size * directional_decrease;
                        // #2253 idempotence — EVIDENCE lanes additionally require
                        // the decrease to be RESOLVED: larger than the rounding
                        // bands of the two objective values it subtracts. A
                        // sub-resolution "strict" decrease (the ε-harvest of
                        // per-assembly gate-freeze drift at a KKT-band iterate)
                        // is not measurable progress, and each such accept was a
                        // fresh state move that kept the inner map non-idempotent
                        // forever. #4077 — the floor used to be the stall
                        // detector's `1e-8·(1 + |f|)`, a constant that refused
                        // genuine, resolvable Newton decreases near the optimum
                        // (`5.8e-9` on an objective of `1.16`, band `4e-15`), so
                        // the inner solve stalled at a gradient five times its own
                        // tolerance. Discovery lanes (floor 0) are byte-identical
                        // to the historical gate.
                        let material_floor = if allow_heuristic_termination {
                            0.0
                        } else {
                            pre_step.band + trial_band(post_step_total)
                        };
                        post_step_total.is_finite()
                            && post_step_total <= armijo_bound
                            && pre_step_total - post_step_total > material_floor
                    },
                )?
            } else {
                None
            };
            let accepted = accepted_step.is_some();
            let trials_done_seconds = iteration_started.elapsed().as_secs_f64();
            let mut tail_marks: Vec<(&'static str, f64)> = Vec::new();
            // #2267 — per-iteration STEP ACCEPTANCE trace. A crawling inner solve
            // has exactly three distinguishable causes and they are told apart
            // here, not by inference: an accepted step far below the warm start
            // (`alpha ≪ warm`) is curvature overshoot the line search is
            // absorbing; a growing `lm_ridge` is the damping ladder bending the
            // step toward steepest descent; and a rejected step routes to the
            // proximal correction. Together with `‖g‖`/`‖Δ‖`/`gᵀΔ` this is the
            // whole per-iterate state of the globalization.
            // #2228 — where the step's length lives, split the same way as ‖g‖.
            let mut logit_step_norm_sq = 0.0;
            if delta_ext_coord.len() == sys.row_offsets[sys.rows.len()] {
                for (row_idx, &base) in sys.row_offsets[..sys.rows.len()].iter().enumerate() {
                    if sys.row_dims[row_idx] == dense_row_dim {
                        for axis in 0..logit_dim {
                            logit_step_norm_sq +=
                                delta_ext_coord[base + axis] * delta_ext_coord[base + axis];
                        }
                    }
                }
            }
            let logit_step_norm = logit_step_norm_sq.sqrt();
            let beta_step_norm = delta_beta.dot(&delta_beta).sqrt();
            log::debug!(
                "[SAE/inner] it={outer_iteration} ‖g‖={grad_norm:.6e} \
                 ‖Π⊥g‖={quotient_grad_norm:.6e} ‖g_row‖={row_grad_norm:.6e} \
                 ‖g_logit‖={logit_grad_norm:.6e} ‖g_β‖={beta_grad_norm:.6e} \
                 ‖Δ‖={:.6e} ‖Δ_logit‖={logit_step_norm:.6e} ‖Δβ‖={beta_step_norm:.6e} \
                 gᵀΔ={directional_decrease:.6e} \
                 alpha={} warm={:.4e} ridge_t={:.3e} ridge_b={:.3e} \
                 obj={pre_step_total:.9e} phases: assemble={assemble_seconds:.2}s \
                 solve={:.2}s trials={:.2}s previous_tail={previous_tail_seconds:.2}s",
                step_norm_sq.sqrt(),
                match accepted_step.as_ref() {
                    Some(step) => format!("{:.4e}", step.step),
                    None => "rejected".to_string(),
                },
                globalization.warm_step,
                globalization.lm_ridge_t,
                globalization.lm_ridge_b,
                solve_done_seconds - assemble_seconds,
                trials_done_seconds - solve_done_seconds,
            );
            previous_iteration_end = Some(std::time::Instant::now());
            if let Some(step) = accepted_step {
                state_moved = true;
                moved_at.get_or_insert(StateMoveSite::AcceptedNewtonStep);
                // #2267 — A NEWTON STEP'S NATURAL LENGTH IS ONE.
                //
                // `backtracking_line_search` only ever CONTRACTS from its initial
                // step, so whatever `warm_step` holds is a hard ceiling on the
                // accepted `α`. Capping it at the caller's `step_size` — a
                // "learning rate", 0.04–0.1 on every production path — therefore
                // caps the per-iteration KKT contraction at `1 − step_size ≥ 0.90`
                // no matter how good the direction is: the superlinear tail of a
                // Newton method is UNREACHABLE by construction, and the solve is
                // pinned to a first-order rate. That is the measured ~0.997 crawl
                // and the 10³-iteration criterion evaluations behind #2267/#2080;
                // a rate that close to 1 is not a hard problem, it is an
                // arithmetic consequence of the ceiling.
                //
                // `step_size` is the caller's CONSERVATIVE STARTING damping for a
                // cold, strongly nonlinear seed, and it stays exactly that: the
                // first trial of a fresh solve, and the reset after any rejection
                // below. What changes is that a run of clean acceptances now
                // RATCHETS the trial length geometrically toward the unit step,
                // which is what buys quadratic convergence once the iterate is in
                // its local basin. Nothing is loosened: every trial still has to
                // clear the same Armijo bound against the same objective, and a
                // trial that fails simply backtracks — a longer first trial can
                // only cost extra halvings, never accept a step the old ceiling
                // would have refused.
                //
                // This is the complement of the exact-curvature solve metric
                // installed above: getting the curvature right is what makes the
                // unit step SAFE to try, and lifting the ceiling is what lets the
                // solve actually take it.
                // True Levenberg–Marquardt gain-ratio ridge adaptation (a
                // trust-region on the RIDGE, not the step length). The gain ratio
                //   ρ = actual decrease / model-predicted decrease
                // measures how well the local quadratic model predicted the step:
                // ρ ≈ 1 ⇒ the model is trustworthy ⇒ RELAX toward Gauss–Newton;
                // ρ small ⇒ the GN step overshot the nonlinear objective ⇒ GROW the
                // ridge to bend toward gradient descent. A middle HOLD band lets
                // the ridge settle at the damping the problem needs instead of
                // oscillating — the fixed-floor version un-damped on every clean
                // step and re-overshot, so it only reduced the crawl. Predicted
                // decrease along the accepted step α·Δ is α·d − ½α²·ΔᵀHΔ, with
                // d = directional_decrease (= −gᵀΔ > 0) and ΔᵀHΔ the assembled
                // arrow curvature applied to the step actually taken. It is
                // measured, not recovered from the LM identity
                // ΔᵀHΔ = d − λ‖Δ‖²: that identity holds only for the raw solve
                // (H+λI)Δ = −g, and the Δ here has had its per-row sub-floor null
                // directions projected out and may have been clipped to the trust
                // radius (a clip by s turns ΔᵀHΔ into s²·ΔᵀHΔ, not s·d − λs²‖Δ‖²);
                // the solve also carries separate coordinate/decoder ridges plus
                // any proximal ridge its escalation added. Standard 0.25/0.75
                // trust-region thresholds; factor 4 the standard aggressive LM
                // step (Marquardt / Nocedal–Wright Alg. 4.1, inverted for the
                // ridge↔radius reciprocal). Floored at the caller's ridges.
                let alpha = step.step;
                let actual = pre_step_total - step.value;
                let (h_delta_t, h_delta_beta) = gam_solve::arrow_schur::arrow_operator_apply(
                    &sys,
                    0.0,
                    0.0,
                    delta_ext_coord.view(),
                    delta_beta.view(),
                );
                let step_curvature =
                    delta_ext_coord.dot(&h_delta_t) + delta_beta.dot(&h_delta_beta);
                let predicted = alpha * directional_decrease - 0.5 * alpha * alpha * step_curvature;
                let gain_ratio = if predicted > 0.0 {
                    actual / predicted
                } else {
                    1.0
                };
                globalization.record_accepted_step(
                    step.step,
                    warm_growth,
                    step_size.max(1.0),
                    gain_ratio,
                    ridge_ext_coord,
                    ridge_beta,
                );
                self.inner_globalization_hint = Some(globalization);
            }
            if !accepted {
                // The proximal LM correction below re-solves with its own ridge
                // escalation; the next line-search regime is unrelated to this
                // iterate's accepted length or ridge, so reset and carry the
                // complete globalization state atomically. A struggling fit
                // cannot resume a re-entry with any control from the regime its
                // own line search just refused (#2267/#2762).
                globalization.reset(step_size, ridge_ext_coord, ridge_beta);
                self.inner_globalization_hint = Some(globalization);
                self.restore_mutable_state(&snapshot)?;
                let correction = ArrowProximalCorrectionOptions {
                    initial_ridge: ridge_ext_coord
                        .max(ridge_beta)
                        .max(SAE_MANIFOLD_ROW_RIDGE_FLOOR),
                    armijo_c1: SAE_MANIFOLD_ARMIJO_C1,
                    ..ArrowProximalCorrectionOptions::default()
                };
                let accepted_step = match solve_arrow_newton_step_with_proximal_correction(
                    &sys,
                    ridge_ext_coord,
                    ridge_beta,
                    pre_step_total,
                    // `sys.k` is the actual border width — factored
                    // (`factored_border_dim`) when frames are active, else
                    // `beta_dim` — so the direct/PCG mode threshold keys on the
                    // dimension the solve actually runs at.
                    &solve_options,
                    &correction,
                    |trial_delta_t, trial_delta_beta| {
                        if self.restore_mutable_state(&snapshot).is_err() {
                            return f64::INFINITY;
                        }
                        self.apply_newton_step(trial_delta_t, trial_delta_beta, 1.0)
                            .and_then(|()| evaluate_trial(self))
                            .unwrap_or(f64::INFINITY)
                    },
                ) {
                    Ok(step) => step,
                    Err(err) => {
                        log::trace!(
                            "run_joint_fit_arrow_schur: proximal correction errored at \
                             iteration {outer_iteration} (gᵀΔ={directional_decrease:.3e}, \
                             floor={directional_decrease_floor:.3e}, \
                             ‖g‖={:.3e}): {err}",
                            grad_norm_sq.sqrt()
                        );
                        self.restore_mutable_state(&snapshot)?;
                        self.reclaim_arrow_assembly_workspace(&mut sys);
                        if !allow_heuristic_termination {
                            return Err(format!(
                                "SaeManifoldTerm::run_joint_fit_arrow_schur: evidence \
                                 proximal correction failed before a no-descent certificate: {err}"
                            ));
                        }
                        termination = JointFitTermination::ProximalCorrectionFailed;
                        break;
                    }
                };
                // Same #2253 evidence-lane resolution floor as the Armijo gate
                // above: an unresolved proximal decrease is the same ε-harvest,
                // and accepting it here would just move the non-idempotence from
                // the line search to the fallback.
                let proximal_material_floor = if allow_heuristic_termination {
                    0.0
                } else {
                    pre_step.band + trial_band(accepted_step.trial_objective_value)
                };
                if !(accepted_step.trial_objective_value.is_finite()
                    && pre_step_total - accepted_step.trial_objective_value
                        > proximal_material_floor)
                {
                    log::trace!(
                        "run_joint_fit_arrow_schur: proximal correction made no decrease at \
                         iteration {outer_iteration} (trial={:.9e}, pre={pre_step_total:.9e}, \
                         ‖g‖={:.3e})",
                        accepted_step.trial_objective_value,
                        grad_norm_sq.sqrt()
                    );
                    self.restore_mutable_state(&snapshot)?;
                    self.reclaim_arrow_assembly_workspace(&mut sys);
                    // #2762 — THE BLOCK THE NEWTON MODEL CANNOT LOOK IN.
                    //
                    // Both movers have now failed to find a decrease along a
                    // Newton direction. That is a statement about the Newton
                    // model, not about the objective: the chart-gauge orbit
                    // carries no data-fit curvature at all (it is an exact
                    // symmetry of the reconstruction), so the residual there
                    // needs a LONG step, and both movers above — Armijo
                    // backtracking and the proximal ridge escalation — can only
                    // SHORTEN one. The measurement that forced this is on
                    // `descend_gauge_orbit`: at the `zz2015` refusal the best
                    // ambient step bought `1.879e-4` against a `1.949e-4` floor
                    // (correctly a stall) while the removed span bought
                    // `1.090e-1` at a 1000x longer step.
                    //
                    // So before this loop concludes there is no strict decrease
                    // left, minimize the objective over exactly the span the
                    // convergence measure removes. It commits only a decrease
                    // clearing the same material floor as the two gates above,
                    // and a state it converges on satisfies the precondition the
                    // quotient measure's removal assumes.
                    let orbit = self.descend_gauge_orbit(
                        target,
                        rho,
                        analytic_penalties,
                        &rho.lambda_smooth_vec()?,
                        // RUN THE BLOCK TO ITS OWN STATIONARITY, not one step of
                        // it, and with no round bound at all. `descend_gauge_orbit`
                        // returns at the first round that cannot commit a
                        // material decrease; every committed round clears that
                        // floor on an objective bounded below, so the block
                        // terminates by itself. Bounding it by the outer loop's
                        // remaining grant made the point this loop stops on a
                        // function of `max_iter` (#3250): a fit object must be
                        // the same converged point whatever grant reached it.
                        // Measured on `zz2015` with a one-round schedule: each
                        // round cost a full Newton solve + line search +
                        // proximal correction to rediscover that the transverse
                        // block had nothing.
                        usize::MAX,
                    )?;
                    if orbit.moved() {
                        state_moved = true;
                        moved_at.get_or_insert(StateMoveSite::GaugeOrbitDescent);
                        log::trace!(
                            "run_joint_fit_arrow_schur: gauge-orbit descent recovered \
                             {:.6e} over {} round(s) at iteration {outer_iteration} \
                             (span dim {}, maxᵢ|gᵀvᵢ|={:.6e}, {} objective evaluations) \
                             where both Newton movers found none",
                            orbit.objective_decrease,
                            orbit.rounds,
                            orbit.dimension,
                            orbit.max_directional_derivative,
                            orbit.evaluations,
                        );
                        continue;
                    }
                    termination = JointFitTermination::NoStrictDecrease;
                    break;
                }
                state_moved = true;
                moved_at.get_or_insert(StateMoveSite::ProximalCorrectionStep);
            }
            // #2080/#2228 — the Newton solve deliberately quotients the
            // reconstruction gauge to keep its Schur complement conditioned.
            // Priors make that data-null orbit non-null for the FULL objective,
            // however, so quotienting the step without minimizing its partner
            // block deletes a real gradient component.  Compose both blocks at
            // every accepted iterate: one gauge round per Newton iterate, a
            // block-coordinate sweep. The round is part of the iterate, not a
            // separate charge against `max_iter`, so the trajectory — and the
            // point a stationarity exit certifies — does not depend on the
            // grant (#3250).
            let orbit = self.descend_gauge_orbit(
                target,
                rho,
                analytic_penalties,
                &rho.lambda_smooth_vec()?,
                1,
            )?;
            if orbit.moved() {
                state_moved = true;
                moved_at.get_or_insert(StateMoveSite::GaugeOrbitDescent);
                log::trace!(
                    "run_joint_fit_arrow_schur: paired gauge block recovered {:.6e} \
                     after accepted iteration {outer_iteration}",
                    orbit.objective_decrease,
                );
            }
            // Affine gauge canonicalization is a representation change, but the
            // decoder smoothness term is part of the optimized objective — a
            // class-(c) objective-guarded transaction (kept move discarded: a
            // pure representation change is not an evidence-map transition).
            self.run_objective_guarded_hook(target, rho, analytic_penalties, 0.0, |term| {
                term.canonicalize_affine_gauge_after_accept(Some(rho))
            })?;
            tail_marks.push(("commit+gauge_hook", iteration_started.elapsed().as_secs_f64()));
            // #976 Layer-1 guard 3: after an accepted step (Armijo or proximal
            // — the rejection paths `break` above), check every atom's support
            // and answer breaches with a bounded re-seed or a terminal
            // CollapseEvent. Runs post-acceptance so it never perturbs a
            // line-search trial, and any re-seed is simply the next
            // iteration's starting state.
            //
            // QUIESCENCE near stationarity — for the BASIN-SELECTION guards
            // only. The hook taxonomy has three kinds:
            //   (a) basin-selection escapes (active-mass reseed, structural-
            //       coherence reseed): escaping a degenerate basin is OPTIONAL;
            //       near a KKT root a reseed is never a rescue — it is a state
            //       jump that spikes ‖g‖ at an objective-good iterate (the
            //       measured 2.887e8 event), invalidates the #2253 idempotence
            //       certificate, and breaks the refine loop's monotone-‖g‖
            //       accounting. Basin choice at stationarity belongs to the
            //       outer / structure search, so these stand down inside the
            //       band.
            //   (b) divergence CONTAINMENT (the decoder-norm guard here, the
            //       #2015 scale re-gauge below): interruption is MANDATORY and
            //       must NEVER be quiesced — the amplitude-gauge runaway
            //       (a→0, B→∞ at fixed a·B) is gradient-invisible, i.e. it
            //       lives exactly INSIDE the KKT band, and the iterate-scaled
            //       yardstick is self-reinforcing under a norm blow-up (the
            //       band widens with ‖B‖). Containment keyed on norms, not on
            //       ‖g‖, is the only sound trigger there.
            //   (c) representation re-gauges (unit-speed, polar, affine
            //       canonicalization): objective-guarded transactions below,
            //       unaffected here.
            let kkt_quiescent = grad_norm_sq.is_finite()
                && grad_norm_sq.sqrt()
                    <= 10.0 * SAE_MANIFOLD_INNER_GRAD_REL_TOL * self.inner_iterate_scale();
            if !kkt_quiescent {
                self.enforce_active_mass_guard(outer_iteration, Some(rho))?;
            }
            tail_marks.push(("guard_mass", iteration_started.elapsed().as_secs_f64()));
            // #976 Layer-1 guard 3b (decoder arm): the gate-mass guard above is
            // blind to a dictionary whose gates stay spread but whose decoders
            // have all collapsed to ≈0 (the real-data K>1 failure that drives
            // EV→0 and the `0 → K·n` evidence-deflation abort). Catch a decoder
            // that has fallen far behind its peers and reseed it onto the
            // residual; a strict no-op for K=1. CONTAINMENT class (b): always
            // live, never quiesced.
            self.enforce_decoder_norm_guard(target, outer_iteration, rho, Some(&target_col_stats))?;
            tail_marks.push(("guard_decoder", iteration_started.elapsed().as_secs_f64()));
            if !kkt_quiescent {
                self.enforce_structural_coherence_guard(target, outer_iteration, rho)?;
            }
            tail_marks.push(("guard_coherence", iteration_started.elapsed().as_secs_f64()));
            // #2089 defense-in-depth: never grind a hopeless fit (and never let a
            // CPU watchdog SIGKILL the host while it does). Once the co-collapse
            // multi-start budget is spent, re-test the exact same typed, same-state
            // predicate that armed the reseeds. A live dictionary is never refused
            // merely because its training EV is poor; EV is telemetry here.
            if self.dictionary_cocollapse_reseeds
                >= crate::assignment::SAE_DICTIONARY_COCOLLAPSE_RESEED_BUDGET
            {
                let verdict = self.dictionary_collapse_verdict(target, rho, None)?;
                if let Some(reason) = verdict.proof_unavailable_reason() {
                    return Err(format!(
                        "SaeManifoldTerm::run_joint_fit_arrow_schur: \
                         decoder-vanishing proof unavailable after co-collapse reseeds: {reason}"
                    ));
                }
                let ev_now = verdict.explained_variance;
                let atom_count = self.k_atoms();
                if verdict.degenerate(atom_count) {
                    let decoder_norms: Vec<f64> = self
                        .atoms
                        .iter()
                        .map(|atom| {
                            atom.decoder_coefficients()
                                .iter()
                                .map(|value| value * value)
                                .sum::<f64>()
                                .sqrt()
                        })
                        .collect();
                    let arm = if verdict.all_decoders_vanished(atom_count) {
                        let max_signal = verdict
                            .decoder_vanishing
                            .max_signal_upper_bound()
                            .ok_or_else(|| {
                                "certified decoder-vanishing verdict omitted signal bounds"
                                    .to_string()
                            })?;
                        let roundoff_floor = verdict
                            .decoder_vanishing
                            .residual_roundoff_floor()
                            .ok_or_else(|| {
                                "certified decoder-vanishing verdict omitted its roundoff floor"
                                    .to_string()
                            })?;
                        let residual_scale = verdict
                            .decoder_vanishing
                            .residual_scale_upper()
                            .ok_or_else(|| {
                                "certified decoder-vanishing verdict omitted its residual scale"
                                    .to_string()
                            })?;
                        let signal_boundary = verdict
                            .decoder_vanishing
                            .signal_vanish_boundary()
                            .ok_or_else(|| {
                                "certified decoder-vanishing verdict omitted its signal boundary"
                                    .to_string()
                            })?;
                        format!(
                            "every atom's actual gated decoder signal vanished \
                             [max_signal_upper_bound={max_signal:.3e}, \
                             residual_scale_upper={residual_scale:.3e}, \
                             residual_roundoff_floor={roundoff_floor:.3e}, \
                             derived_signal_boundary={signal_boundary:.3e}]"
                        )
                    } else {
                        let evidence = verdict.structural_collapse.ok_or_else(|| {
                            "degenerate dictionary verdict omitted structural evidence"
                                .to_string()
                        })?;
                        format!(
                            "the decoder union output span collapsed structurally \
                             [decoder_span_rank={}, target_reach={:.4}, \
                             rank-matched random-subspace null={:.4}]",
                            evidence.decoder_span_rank,
                            evidence.target_reach,
                            evidence.random_subspace_null
                        )
                    };
                    return Err(format!(
                        "SaeManifoldTerm::run_joint_fit_arrow_schur: dictionary {} after {} \
                         reseed multi-starts: {arm}, so no residual \
                         structure could anchor K={} distinct charts for this input \
                         [EV telemetry={ev_now:.4}, decoder_norms={decoder_norms:.4?}]. \
                         Refusing to continue the degenerate \
                         fit. Try fewer atoms (a smaller K), a different atom_topology/assignment, \
                         more observations, or a different random_state.",
                        ProbeRefusalKind::total_co_collapse_marker(),
                        crate::assignment::SAE_DICTIONARY_COCOLLAPSE_RESEED_BUDGET,
                        atom_count,
                    ));
                }
            }
            // #2022 — enforce unit-speed (arc-length) charts IN-LOOP at this
            // accepted-outer-iteration boundary (post-acceptance, OUTSIDE the line
            // search, same cadence as the guards above). Image-frozen and paired
            // with an exact reference-Gram congruence ⇒ data fit and the declared
            // function seminorm are untouched; re-gauges t so the ARD coordinate
            // prior (which pins t→±t+c) is enforced throughout the fit, not merely
            // post-fit. SEAM: this boundary overlaps seed-audit STEP2's reseed/refit
            // hooks — reconcile ordering there (retraction after guards/reseed).
            // #2230 — the unit-speed retraction and the frame re-polar below are
            // NON-monotone boundary hooks applied OUTSIDE the line search. The
            // block-coordinate frame re-polar in particular can RAISE the penalized
            // objective (it trades reconstruction residual for decoder-smoothness
            // penalty). Left unguarded, that damage is banked by the #1026
            // keep-best and then clawed back by the incumbent restore at loop exit
            // — the accept/restore ALTERNATION that grinds for hours (the #2230
            // hang). Guard the pair the way the affine-gauge canonicalization above
            // is guarded: keep the re-gauged/re-polared state only when the SAME
            // penalized scalar the line search descends does NOT increase; else
            // revert. The canonical snapshot includes the frame U and its
            // singular-value gauge, so rejection restores the complete
            // profiled state and evidence recurrence can observe a kept polar
            // update (#2253).
            // One class-(c) transaction for the whole re-gauge triple: the
            // unit-speed retraction, the #2015 decoder-scale re-gauge (kept
            // only when it is the true flat-gauge move it is designed for),
            // and the #972/#977 frame re-polar (closed-form O(p r²) thin SVD
            // per active atom, C-coordinates held fixed — skipped on the
            // full-`B` path). A kept move is a real transition of the evidence
            // map; without the bit the wrapper could report
            // `fixed_point=true` after U moved invisibly (#2253).
            tail_marks.push(("verdict", iteration_started.elapsed().as_secs_f64()));
            let hook_marks = std::cell::RefCell::new(Vec::<(&'static str, f64)>::new());
            let unit_speed_atoms = std::cell::Cell::new(0usize);
            let regauge_kept =
                self.run_objective_guarded_hook(target, rho, analytic_penalties, 0.0, |term| {
                unit_speed_atoms.set(term.retract_unit_speed_charts_in_loop()?);
                hook_marks
                    .borrow_mut()
                    .push(("hook_retract", iteration_started.elapsed().as_secs_f64()));
                term.fix_decoder_scale_gauge()?;
                hook_marks
                    .borrow_mut()
                    .push(("hook_gauge", iteration_started.elapsed().as_secs_f64()));
                if term.frames_active() {
                    term.refresh_active_frames_from_data(target)
                        .map_err(|err| {
                            format!("SaeManifoldTerm::run_joint_fit_arrow_schur: {err}")
                        })?;
                    hook_marks
                        .borrow_mut()
                        .push(("hook_frames", iteration_started.elapsed().as_secs_f64()));
                }
                Ok(())
            })?;
            if regauge_kept {
                state_moved = true;
                moved_at.get_or_insert(StateMoveSite::FrameRefresh);
            }
            // #2228 — whether the re-gauge triple moved the state it leaves for the
            // next iterate, and how many unit-speed charts it retracted before the
            // objective guard ruled.
            log::trace!(
                "[SAE/inner] it={outer_iteration} re-gauge hook kept={regauge_kept} \
                 unit_speed_atoms={}",
                unit_speed_atoms.get(),
            );
            tail_marks.extend(hook_marks.into_inner());
            // Unconditional warranty-bank update (see the bank's declaration):
            // strictly-better penalized objective ⇒ this accepted boundary is
            // the new exit-warranty fallback, independent of any EV/coherence
            // basin preference below.
            tail_marks.push(("verdict+retract_hook", iteration_started.elapsed().as_secs_f64()));
            let boundary_obj = self
                .penalized_objective_total(target, rho, analytic_penalties, 1.0)
                .unwrap_or(f64::INFINITY);
            tail_marks.push(("boundary_objective", iteration_started.elapsed().as_secs_f64()));
            if boundary_obj.is_finite() && boundary_obj < warranty_obj {
                warranty_obj = boundary_obj;
                warranty_state = Some(self.snapshot_mutable_state());
            }
            let ev_result = self.dictionary_reconstruction_ev(target, rho);
            tail_marks.push(("ev_reconstruction", iteration_started.elapsed().as_secs_f64()));
            if let Ok(ev) = ev_result {
                // #2230 — keep the best state on the PENALIZED OBJECTIVE first
                // (the walk's own referee) and, at (near-)equal objective, on the
                // #2081 EV-then-uniformity certificate ([`prefer_candidate_state`]).
                let collapse = self.structural_coherence_collapse_detected()?;
                tail_marks.push(("ev_coherence", iteration_started.elapsed().as_secs_f64()));
                if collapse.is_none() {
                    let candidate_uniformity = self.coordinate_uniformity_aggregate()?;
                    tail_marks.push(("ev_uniformity", iteration_started.elapsed().as_secs_f64()));
                    let candidate_obj = boundary_obj;
                    if prefer_candidate_state(
                        candidate_obj,
                        ev,
                        candidate_uniformity,
                        best_reconstruction_obj,
                        best_reconstruction_ev,
                        best_reconstruction_uniformity,
                        SAE_MANIFOLD_INNER_OBJECTIVE_STALL_REL_TOL,
                        SAE_FINAL_EV_DEGRADATION_TOL,
                    ) {
                        best_reconstruction_ev = ev;
                        best_reconstruction_obj = candidate_obj;
                        best_reconstruction_uniformity = candidate_uniformity;
                        best_reconstruction_state = Some(self.snapshot_mutable_state());
                    }
                }
            }
            tail_marks.push(("ev+uniformity", iteration_started.elapsed().as_secs_f64()));
            let mut tail_report = String::new();
            let mut previous_mark = trials_done_seconds;
            for (name, at) in &tail_marks {
                tail_report.push_str(&format!(" {name}={:.2}s", at - previous_mark));
                previous_mark = *at;
            }
            log::debug!(
                "[SAE/inner-tail] it={outer_iteration}{tail_report} iteration_total={:.2}s",
                iteration_started.elapsed().as_secs_f64(),
            );
            self.reclaim_arrow_assembly_workspace(&mut sys);
        }
        // #4611 — the iterate-level probe (tests_screen_probe_1117): the
        // round's EXIT state — the iterate the walk finished on, read after
        // the Newton loop and BEFORE the incumbent restore and the #1026
        // decoder-LSQ polish, so the post-loop machinery's contribution to
        // the Gram trajectory is separable from the walk's (compare this read
        // with the NEXT round's screen read of the same joint state).
        // cfg(test), observe-only.
        #[cfg(test)]
        if crate::manifold::tests_screen_probe_1117::iterate_recorder_armed() {
            let mut grams = self.empty_decoder_gram_accumulator();
            if self.accumulate_decoder_gram(&mut grams).is_ok() {
                crate::manifold::tests_screen_probe_1117::record_exit_grams(&grams);
            }
            // The displacement stream's EXIT read — same placement, so the
            // post-loop machinery's coordinate share (the 12-04 scope note:
            // Gram-neutral could still hide t-moves within Gram level sets)
            // is measured, not inferred. cfg(test), observe-only.
            if crate::manifold::tests_screen_probe_1117::displacement_recorder_armed() {
                let coords: Vec<Array2<f64>> = self
                    .assignment
                    .coords
                    .iter()
                    .map(|coords| coords.as_matrix())
                    .collect();
                crate::manifold::tests_screen_probe_1117::record_exit_displacements(&coords);
            }
        }
        // #1117 — the rank-`r_k` oracle is already pinned: each rank-deficient
        // atom was reparametrized onto its data-supported subspace at fit entry
        // (`reduce_atoms_to_data_supported_rank`), so its decoder lives in the
        // reduced `r_k`-wide coordinate by construction and carries no data-null
        // component to project away. No post-loop projection is needed.
        let mut inner_incumbent_restored = false;
        if let Some(best_state) = best_reconstruction_state.as_ref()
            && best_reconstruction_obj.is_finite()
        {
            // #2230 ONE-referee restore: the incumbent is restored ONLY when the
            // final iterate's PENALIZED OBJECTIVE — the exact scalar the Armijo
            // lane descended and the outer evidence will consume — is materially
            // WORSE than the banked best. The Armijo walk is objective-monotone,
            // so this fires solely when a non-monotone boundary hook (collapse
            // reseed, gauge retraction/pin, frame refresh) damaged the state; a
            // walk that legitimately traded reconstruction EV for penalty is the
            // objective's own preference at this ρ and is KEPT, so the outer ρ
            // search sees a criterion that actually varies with ρ (the former
            // EV-keyed veto restored the same ρ-independent incumbent after
            // every probe and flattened the outer objective into the
            // #2230/#2134 restore-churn grind).
            // A final objective that is infinite, or fails to evaluate (priced
            // as +inf), is the worst degradation there is. It must restore:
            // finiteness is checked first because an infinite final objective
            // makes the tolerance infinite too, and `inf <= inf` would keep
            // the blown state.
            let final_obj = self
                .penalized_objective_total(target, rho, analytic_penalties, 1.0)
                .unwrap_or(f64::INFINITY);
            let obj_scale = SAE_MANIFOLD_INNER_OBJECTIVE_STALL_REL_TOL
                * (1.0 + final_obj.abs().max(best_reconstruction_obj.abs()));
            if !(final_obj.is_finite() && final_obj <= best_reconstruction_obj + obj_scale) {
                let final_ev = self
                    .dictionary_reconstruction_ev(target, rho)
                    .unwrap_or(f64::NAN);
                log::debug!(
                    "[#1026] restoring inner-fit incumbent: final penalized objective \
                     {final_obj:.6e} degraded past banked {best_reconstruction_obj:.6e} \
                     (EV {final_ev:.4} vs banked {best_reconstruction_ev:.4}) — \
                     non-monotone boundary-hook damage, not line-search descent"
                );
                self.restore_mutable_state(best_state)?;
                inner_incumbent_restored = true;
                state_moved = true;
                moved_at.get_or_insert(StateMoveSite::InnerIncumbentRestore);
                if self.frames_active() {
                    // #2230 — the post-restore frame re-polar is a class-(c)
                    // transaction like the in-loop triple; unguarded it
                    // perturbed the very incumbent just restored for being the
                    // best objective. Same tolerance band as the restore
                    // decision.
                    self.run_objective_guarded_hook(
                        target,
                        rho,
                        analytic_penalties,
                        obj_scale,
                        |term| {
                            term.refresh_active_frames_from_data(target).map_err(|err| {
                                format!("SaeManifoldTerm::run_joint_fit_arrow_schur: {err}")
                            })?;
                            Ok(())
                        },
                    )?;
                }
            }
        }
        // #1026 — final objective-gated alternating decoder-LSQ /
        // coordinate-reprojection polish on the converged (best) basin.
        //
        // The bounded joint Newton walk above can return an UNDER-converged decoder
        // on real long-tailed activations: a modest `max_iter` (the OLMo real-recon
        // budget is `n_iter = 32` at K = 8 on a 64-dim cross-layer cloud) truncates
        // the joint (t, β) solve before the decoder β reaches the penalized argmin
        // for the converged coordinates, and the line-search / proximal LM damping
        // shortens β steps further near a flat decoder-null direction. The result is
        // the "degenerate-basin under-recovery" #1026 documents on REAL data: the
        // dictionary reconstructs planted synthetic circles cleanly but leaves EV on
        // the table on the long-tailed real spectrum because the decoder never
        // settled, not because the chart is wrong.
        //
        // The cure reuses the SAME proven primitives the curvature-homotopy arrival
        // path already trusts (`SaeManifoldOuterObjective::run_curvature_homotopy_
        // entry_at_rho`, outer_objective.rs): a closed-form least-squares decoder
        // refit at the current coordinates/gates (the exact data-optimal decoder for
        // the fixed chart), then a per-row coordinate re-projection onto that
        // refreshed decoder (an objective-guarded block-coordinate sweep that globally projects each rank-1
        // Fourier coordinate through all companion roots), then one more decoder
        // refit at the re-projected coordinates. Coupled compact charts fail this
        // optional round transactionally instead of using a lattice.
        //
        // It is applied here (every joint fit) rather than only on the homotopy
        // arrival because the standard inner solve — the path the real-data fit
        // actually takes when the curvature walk bifurcates rather than "arrives" —
        // never reached this polish before.
        //
        // CRITICAL: the gate is the PENALIZED objective total — the exact same
        // scalar the inner Armijo line search and the outer penalized quasi-Laplace score engine
        // consume (`penalized_objective_total(target, rho, analytic_penalties, 1.0)`)
        // — NOT raw reconstruction EV. The decoder refit is an UNPENALIZED data-fit
        // least squares (and the coordinate re-projection is pure data-fit too), so a
        // round can lower the reconstruction residual while RAISING the decoder
        // smoothness penalty; gating on EV would then commit a state with a worse
        // penalized objective and corrupt the evidence comparison the outer loop runs
        // on the returned loss. Gating on the penalized total instead means a round
        // is committed ONLY when it strictly lowers the SAME objective the joint
        // Newton solve descends — so the returned penalized loss is guaranteed
        // non-increasing (it preserves the inner loop's monotonicity contract) and a
        // round that trades data-fit for penalty is correctly reverted. A truncated
        // Newton leaves the penalized objective ABOVE its decoder-β argmin, so the
        // penalized refit lowers it (the rescue); a converged decoder is already at
        // that argmin, so the first refit reproduces it, the objective does not move,
        // and the polish reverts to the bit-for-bit pre-polish state (the no-op).
        //
        // Skipped when decoder frames are active: `refit_decoder_least_squares_at_
        // current_state` writes the full-`B` decoder directly, which would desync the
        // factored frames the inner solve and `apply_newton_step` rely on; the
        // homotopy-arrival polish makes the same conservative choice.
        //
        // GATE on `max_iter > 0`: `max_iter == 0` is the documented verbatim
        // warm-start FREEZE (gam#577/#579, #850 — see
        // `converge_inner_for_undamped_logdet`), where the caller hands in a
        // seeded `(t, β)` and asks for a single factor at exactly that iterate
        // WITHOUT moving it. The polish is a decoder least-squares solve, so
        // running it on a freeze would silently overwrite the warm-started β
        // with the data-optimal refit — breaking the verbatim-reuse contract of
        // cached and typed reactive waypoint state. A freeze is by definition
        // not a convergence request, so there is no under-converged decoder to
        // rescue here.
        if max_iter > 0
            && self.sweep_blocks_to_objective_fixed_point(
                target,
                rho,
                analytic_penalties,
                allow_heuristic_termination,
            )?
        {
            state_moved = true;
            moved_at.get_or_insert(StateMoveSite::ExitBlockSweep);
        }
        // EXIT-BOUNDARY OBJECTIVE WARRANTY enforcement (#2228): the LAST gate
        // before the loss is priced. Whatever combination of non-monotone
        // movers ran above — a reseed thrown at the budget edge, a gauge hook,
        // an incumbent restore that had nothing banked, a rescue sweep whose
        // exact block solves failed transactionally on a blown state — the
        // returned state's penalized objective may not be materially worse
        // than the best state this call held at any accepted boundary (entry
        // included). A warranty restore is idempotence-safe: a settled
        // re-entry never improves on its own entry objective, so the bank
        // equals the entry state and the comparison is a no-op there.
        if let Some(bank) = warranty_state.as_ref() {
            // The bank's objective is finite by construction. A final objective
            // that is infinite or unevaluable (priced as +inf) is degraded past
            // it and restores; it must not widen the tolerance to +inf.
            let final_obj = self
                .penalized_objective_total(target, rho, analytic_penalties, 1.0)
                .unwrap_or(f64::INFINITY);
            let warranty_tol = SAE_MANIFOLD_INNER_OBJECTIVE_STALL_REL_TOL
                * (1.0 + final_obj.abs().max(warranty_obj.abs()));
            if !(final_obj.is_finite() && final_obj <= warranty_obj + warranty_tol) {
                log::debug!(
                    "[#2228] exit warranty: final penalized objective {final_obj:.6e} degraded \
                     past the best accepted boundary {warranty_obj:.6e}; restoring the banked \
                     state (non-monotone boundary-mover damage leaked to the exit)"
                );
                self.restore_mutable_state(bank)?;
                state_moved = true;
                moved_at.get_or_insert(StateMoveSite::ExitWarrantyRestore);
                // A warranty restore means the walk was NOT settled; any
                // cross-call incumbent streak is void.
                self.best_fit_incumbent = None;
            }
        }
        // Track an exact recurrence of the OBJECTIVE-keyed in-call restore.
        // This is convergence evidence only; it is never a cross-ρ state bank
        // and is never installed after the outer certificate. A final polish
        // that moved the state breaks the streak.
        let exact_objective_incumbent_restored = inner_incumbent_restored
            && best_reconstruction_state
                .as_ref()
                .is_some_and(|state| self.matches_mutable_state(state));
        if exact_objective_incumbent_restored {
            let consecutive_inner_restores = self
                .best_fit_incumbent
                .as_ref()
                .filter(|prior| self.matches_mutable_state(&prior.state))
                .map_or(1, |prior| {
                    prior.consecutive_inner_restores.saturating_add(1)
                });
            self.best_fit_incumbent = Some(SaeFitIncumbent {
                state: self.snapshot_mutable_state(),
                consecutive_inner_restores,
            });
        } else {
            self.best_fit_incumbent = None;
        }
        // ρ is owned by the outer engine and unchanged here; just return the
        // converged inner loss at the fixed ρ. Drop the faer-sequential guard
        // explicitly (the idiomatic "use" that satisfies `unused_variables`);
        // faer's process-global parallelism is restored to its prior policy for
        // any work the outer engine runs after this inner fit returns.
        let loss = self.loss(target, rho)?;
        drop(faer_sequential_inner_fit);
        Ok(JointFitOutcome {
            loss,
            termination,
            state_moved,
            moved_at,
        })
    }

    /// Class-(c) hook primitive — the OBJECTIVE-GUARDED TRANSACTION.
    ///
    /// Every representation re-gauge at an accepted-iterate boundary (affine
    /// canonicalization, unit-speed retraction, scale re-gauge, frame
    /// re-polar) must obey one contract: run the hook, and keep its result
    /// ONLY when the penalized objective — the single scalar the line search
    /// descends and the evidence ranks — does not increase past
    /// `allowed_increase`; otherwise restore the pre-hook state bit-for-bit.
    /// This was hand-rolled inline at three sites with drift between copies;
    /// it is now one primitive. Returns whether a KEPT hook actually moved the
    /// state (`false` when reverted or a no-op) so callers can maintain the
    /// #2253 idempotence bookkeeping.
    pub(crate) fn run_objective_guarded_hook<F>(
        &mut self,
        target: ArrayView2<'_, f64>,
        rho: &SaeManifoldRho,
        analytic_penalties: Option<&AnalyticPenaltyRegistry>,
        allowed_increase: f64,
        hook: F,
    ) -> Result<bool, String>
    where
        F: FnOnce(&mut Self) -> Result<(), String>,
    {
        let pre_obj = self.penalized_objective_total(target, rho, analytic_penalties, 1.0)?;
        let pre_state = self.snapshot_mutable_state();
        hook(self)?;
        let post_obj = self
            .penalized_objective_total(target, rho, analytic_penalties, 1.0)
            .unwrap_or(f64::INFINITY);
        if !(post_obj.is_finite() && post_obj <= pre_obj + allowed_increase) {
            self.restore_mutable_state(&pre_state)?;
            return Ok(false);
        }
        Ok(!self.matches_mutable_state(&pre_state))
    }

    /// Deterministic alternating block-sweep engine: decoder-LSQ →
    /// per-row coordinate reprojection (global companion-matrix solves) →
    /// decoder-LSQ, repeated to its penalized-objective fixed point.
    ///
    /// Each round is committed ONLY on a strict decrease of
    /// `penalized_objective_total` (the one scalar the whole inner stack
    /// prices), else the pre-round state is restored bit-for-bit and the loop
    /// stops — so the sweep map is monotone, deterministic given the seed, and
    /// can never worsen the state. FRAMES-AWARE: on a frames-active fit each
    /// decoder-LSQ is followed by the closed-form frame re-polar
    /// (`refresh_active_frames_from_data` — thin SVD + `B ← (BU)Uᵀ`
    /// re-projection, the same primitives frame activation itself uses), so
    /// the factored border stays consistent with the refreshed decoder; the
    /// whole round is one transaction, so a re-projection that loses the LSQ
    /// optimality reverts and the sweep degrades to a no-op, never worse.
    /// This closed the wide-p coverage hole: frames auto-activate at p ≥ 12,
    /// so the historical frames skip silently excluded the sweep engine from
    /// most REAL fits — including the wide-p K=4 fixture whose 640-iteration
    /// walk diverges to ‖g‖ ≈ 3e27 with no LSQ reset on the path. Callers
    /// must not invoke this under the `max_iter == 0` freeze contract (a
    /// decoder refit would overwrite the warm-started β).
    ///
    /// This is the stage-4 primary engine (#2228): at fixed gates the decoder
    /// block is an exactly solvable penalized linear LS and the coordinate
    /// block decouples per row with globally enumerable solutions, so sweeps
    /// do in O(1) exact block solves what the majorized joint Newton needs
    /// O(10²–10³) linear-rate iterations for. Returns whether any round was
    /// committed.
    /// `discovery_lane` — two lane-dependent behaviors, both consequences of
    /// the #2253 idempotence certificate (a re-entry at the converged state
    /// must recur EXACTLY on evidence lanes):
    ///
    /// 1. The logit-block ownership rounds run on discovery lanes only. The
    ///    #2082 anchor is a CONSTANT nudge, not a fixed-point iteration —
    ///    non-idempotent by design.
    /// 2. The commit floor is MATERIAL on evidence lanes
    ///    (`SAE_MANIFOLD_INNER_OBJECTIVE_STALL_FRACTION` = 1e-4 of scale)
    ///    versus fine on discovery lanes (`…_STALL_REL_TOL` = 1e-8). Measured
    ///    A/B pair behind this: a cold or blown entry state's decoder-LSQ
    ///    clears the material floor by orders of magnitude (the wide-p
    ///    ‖g‖≈3e27 divergence kill NEEDS the entry sweep — removing it
    ///    restored the baseline blow-up bit-for-bit), while the ε-level
    ///    objective drift injected per evidence re-entry by the entry hooks'
    ///    per-assembly gate freezes harvests only ~1e-8·scale decreases —
    ///    each a fresh state move that made the inner map non-idempotent
    ///    (tier-0 K=2 fixtures refused at 512 granted iterations). The
    ///    material floor admits the rescue and rejects the harvest.
    pub(crate) fn sweep_blocks_to_objective_fixed_point(
        &mut self,
        target: ArrayView2<'_, f64>,
        rho: &SaeManifoldRho,
        analytic_penalties: Option<&AnalyticPenaltyRegistry>,
        discovery_lane: bool,
    ) -> Result<bool, String> {
        let mut best_objective =
            self.penalized_objective_total(target, rho, analytic_penalties, 1.0)?;
        if !best_objective.is_finite() {
            return Ok(false);
        }
        let floor_rel = if discovery_lane {
            SAE_MANIFOLD_INNER_OBJECTIVE_STALL_REL_TOL
        } else {
            SAE_MANIFOLD_INNER_OBJECTIVE_STALL_FRACTION
        };
        let frames = self.frames_active();
        let mut moved = false;
        let mut sweep_round = 0usize;
        // The previous committed round's decrease (gam#4582). A block sweep that is
        // approaching a fixed point of a bounded objective contracts: each round
        // gains less than the one before. A round that gains AT LEAST as much as
        // its predecessor is not approaching one — the iterate is sliding along a
        // descent ray (measured on the #2512 K=1, M=11 fixture: the per-round gain
        // bottomed near 5.7e-5 by round 40, then grew to 7.2e-5 by round 500 while
        // the objective fell 0.24 over 5000 rounds and the loop never ended). The
        // round is kept, since it is a genuine decrease, and the joint Newton that
        // follows, which owns convergence and refusal, takes the state from there.
        let mut previous_gain = f64::INFINITY;
        loop {
            let snapshot = self.snapshot_mutable_state();
            // #2731 — one clock per round: on p = 2048 / 32 charts this loop is
            // 425 s of the 437 s before the first Newton iteration, and which
            // of its five passes owns that is not readable from the total.
            let round_started = std::time::Instant::now();
            let mut marks: Vec<(&'static str, f64)> = Vec::new();
            let run_frames = |term: &mut Self, marks: &mut Vec<(&'static str, f64)>, name| -> Result<(), String> {
                if frames {
                    term.refresh_active_frames_from_data(target)
                        .map_err(|err| format!("sweep frame re-polar: {err}"))?;
                }
                marks.push((name, round_started.elapsed().as_secs_f64()));
                Ok(())
            };
            let round = self
                .refit_decoder_least_squares_at_current_state(target, Some(rho))
                .and_then(|()| {
                    marks.push(("refit_lsq", round_started.elapsed().as_secs_f64()));
                    run_frames(self, &mut marks, "frames")
                })
                .and_then(|()| {
                    self.seed_coords_by_decoder_projection(target)?;
                    marks.push(("seed_coords", round_started.elapsed().as_secs_f64()));
                    Ok(())
                })
                .and_then(|()| {
                    self.refit_decoder_least_squares_at_current_state(target, Some(rho))?;
                    marks.push(("refit_lsq_2", round_started.elapsed().as_secs_f64()));
                    run_frames(self, &mut marks, "frames_2")
                })
                .and_then(|()| {
                    let value =
                        self.penalized_objective_total(target, rho, analytic_penalties, 1.0)?;
                    marks.push(("objective", round_started.elapsed().as_secs_f64()));
                    Ok(value)
                });
            sweep_round += 1;
            {
                let mut report = String::new();
                let mut previous = 0.0;
                for (name, at) in &marks {
                    report.push_str(&format!(" {name}={:.2}s", at - previous));
                    previous = *at;
                }
                log::debug!(
                    "[SAE/entry-sweep] round={sweep_round} value={} best={best_objective:.10e} \
                     total={:.2}s phases:{report}",
                    match &round {
                        Ok(value) => format!("{value:.10e}"),
                        Err(err) => format!("Err({err})"),
                    },
                    round_started.elapsed().as_secs_f64(),
                );
            }
            // Commit only on a STRICT decrease of the penalized objective,
            // scaled by the objective magnitude so the test is meaningful at
            // any loss scale. Anything else (already-converged decoder, a
            // round that traded data-fit for penalty, or a refit/projection
            // failure) restores the pre-round state and stops.
            let accept_floor = floor_rel * (1.0 + best_objective.abs());
            match round {
                Ok(value) if value.is_finite() && value < best_objective - accept_floor => {
                    let gain = best_objective - value;
                    best_objective = value;
                    moved = true;
                    if gain >= previous_gain {
                        break;
                    }
                    previous_gain = gain;
                }
                _ => {
                    self.restore_mutable_state(&snapshot)?;
                    break;
                }
            }
        }
        // LOGIT-BLOCK stage (the third block of the engine, #2082 primitive):
        // once the (t, B) rounds reach their fixed point, attempt a bounded
        // number of gate-ownership rounds — the soft row-ownership anchor
        // (no-op at K=1) followed by the decoder refit the anchor contract
        // requires, then a fresh (t, B) chain — each as its OWN
        // strict-decrease transaction, so a rejected gate move can never claw
        // back committed (t, B) progress. The routing update moves gates toward
        // the decoder that best explains each row, then the decoder and
        // coordinate blocks are refit. The shared-objective gate makes the
        // sweep monotone, and the bound (2) exists only because each committed
        // anchor changes the ownership pattern it would recompute — two dry
        // rounds prove the pattern is stable. Discovery lanes only (see the
        // `discovery_lane` doc): evidence re-entries must be idempotent.
        for _ in 0..(if discovery_lane { 2 } else { 0 }) {
            let snapshot = self.snapshot_mutable_state();
            let round = self
                .anchor_logits_to_residual_ownership(target)
                .and_then(|()| self.refit_decoder_least_squares_at_current_state(target, Some(rho)))
                .and_then(|()| {
                    if frames {
                        self.refresh_active_frames_from_data(target)
                            .map_err(|err| format!("sweep frame re-polar: {err}"))?;
                    }
                    Ok(())
                })
                .and_then(|()| self.seed_coords_by_decoder_projection(target))
                .and_then(|()| self.refit_decoder_least_squares_at_current_state(target, Some(rho)))
                .and_then(|()| {
                    self.penalized_objective_total(target, rho, analytic_penalties, 1.0)
                });
            let accept_floor = floor_rel * (1.0 + best_objective.abs());
            match round {
                Ok(value) if value.is_finite() && value < best_objective - accept_floor => {
                    best_objective = value;
                    moved = true;
                }
                _ => {
                    self.restore_mutable_state(&snapshot)?;
                    break;
                }
            }
        }
        Ok(moved)
    }

    /// Allocate one zero `(M_k × M_k)` Gram accumulator per atom for the
    /// chunk-aware decoder identifiability audit.
    pub(crate) fn empty_decoder_gram_accumulator(&self) -> Vec<Array2<f64>> {
        self.atoms
            .iter()
            .map(|atom| {
                let m = atom.basis_size();
                Array2::<f64>::zeros((m, m))
            })
            .collect()
    }

    /// Accumulate this term's (chunk's) contribution to the per-atom weighted
    /// design Gram `G_k += D_kᵀ D_k`, with `D_k = diag(a_·k)·Φ_k`.
    ///
    /// `grams[k]` must be `(M_k × M_k)`. Streaming callers invoke this once per
    /// chunk against the freshly materialized chunk term; the full-batch path
    /// invokes it once against `self`. The Gram is symmetric and channel-free
    /// (the `p`-fold output replication is carried by the `⊗ I_p` Kronecker
    /// structure, so it adds no rank information), so accumulating `Φ` weighted
    /// by the per-row assignment exactly reproduces the data-fit decoder block
    /// curvature `G_k` that `assemble_arrow_schur` installs.
    pub(crate) fn accumulate_decoder_gram(&self, grams: &mut [Array2<f64>]) -> Result<(), String> {
        let n = self.n_obs();
        let assignments = self.assignment.assignments();
        // Each atom's Gram `G_k = Φ_kᵀ diag(a_k²) Φ_k` is an independent
        // weighted cross-product over the N rows — the canonical `xt_diag_x`
        // shape, and independent across the per-atom axis. This feeds a
        // tolerance-based identifiability RANK decision (not a fitted quantity),
        // so the device path's accumulation order is admissible.
        //
        // Each atom is admitted individually under this term's `gpu_policy` on
        // the `XtDiagX { n, p: m_k }` op its Gram issues: a calibrated decline
        // (a narrow atom, or one below the device's Gram crossover) is a
        // routing verdict, so that atom takes the exact CPU rank-1
        // accumulation. The admitted atoms are spread across EVERY device via
        // `gpu::pool::scatter_batched`, each tile pinned to its own ordinal and
        // re-admitted under the same policy on the same op (so the verdict is
        // identical); a device failure after admission is returned to the
        // caller, never laundered as CPU work.
        let weights: Vec<Array1<f64>> = (0..self.atoms.len())
            .map(|atom_idx| {
                let col = assignments.column(atom_idx);
                col.mapv(|a| a * a)
            })
            .collect();

        // CPU per-atom contribution: the whole path when no GPU runtime is
        // present, and the route for every atom the policy does not admit.
        let cpu_one = |atom_idx: usize, gram: &mut Array2<f64>| {
            let atom = &self.atoms[atom_idx];
            let m = atom.basis_size();
            let assign_col = assignments.column(atom_idx);
            let mut weighted = vec![0.0_f64; m];
            for row in 0..n {
                let a_k = assign_col[row];
                if a_k == 0.0 {
                    continue;
                }
                for col in 0..m {
                    weighted[col] = a_k * atom.basis_values[[row, col]];
                }
                for i in 0..m {
                    let wi = weighted[i];
                    if wi == 0.0 {
                        continue;
                    }
                    for j in 0..m {
                        gram[[i, j]] += wi * weighted[j];
                    }
                }
            }
        };

        // Size gate BEFORE the device probe (startup-tax ordering fix): the
        // device path runs one `XtDiagX { n, p: m_k }` per atom, and every
        // reachable dispatch policy refuses that op below
        // `MIN_CALIBRATABLE_GEMM_FLOPS` — so when even the LARGEST per-atom
        // Gram is under the floor, every device attempt would decline and the
        // scatter would reproduce the CPU path exactly. Take the CPU path
        // directly without resolving `GpuRuntime` (whose first resolution
        // creates a CUDA primary context on every GPU). Shapes with at least
        // one admissible atom probe and scatter exactly as before.
        let max_atom_gram_flops: u128 = self
            .atoms
            .iter()
            .map(|atom| {
                let m = atom.basis_size() as u128;
                2u128 * (n as u128) * m * m
            })
            .max()
            .unwrap_or(0);
        let rt = if max_atom_gram_flops < crate::gpu::GpuDispatchPolicy::MIN_CALIBRATABLE_GEMM_FLOPS
        {
            None
        } else {
            crate::gpu::device_runtime::GpuRuntime::resolve(self.gpu_policy)
                .map_err(|error| format!("decoder-Gram CUDA admission failed: {error}"))?
        };
        let Some(rt) = rt else {
            for atom_idx in 0..self.atoms.len() {
                if self.atoms[atom_idx].basis_size() == 0 {
                    continue;
                }
                cpu_one(atom_idx, &mut grams[atom_idx]);
            }
            return Ok(());
        };
        let gpu_policy = self.gpu_policy;
        let mut items: Vec<usize> = Vec::with_capacity(self.atoms.len());
        for atom_idx in 0..self.atoms.len() {
            let m = self.atoms[atom_idx].basis_size();
            if m == 0 {
                continue;
            }
            let op = crate::gpu::linalg_dispatch::DispatchOp::XtDiagX { n, p: m };
            let atom_admitted =
                crate::gpu::linalg_dispatch::route_through_gpu_with_policy(op, gpu_policy)
                    .is_some();
            if atom_admitted {
                items.push(atom_idx);
            } else {
                cpu_one(atom_idx, &mut grams[atom_idx]);
            }
        }
        if items.is_empty() {
            return Ok(());
        }
        // Device tiles produce each owned atom's Gram into a side channel keyed
        // by atom index; splice them back into `grams` (with `+=` accumulation)
        // after the scatter.
        let admitted = items.len();
        let device_grams: std::sync::Mutex<Vec<(usize, Array2<f64>)>> =
            std::sync::Mutex::new(Vec::with_capacity(admitted));
        let atoms_ref = &self.atoms;
        let weights_ref = &weights;
        crate::gpu::pool::scatter_batched(rt, &mut items, |ordinal, slice| {
            for &atom_idx in slice.iter() {
                let phi = atoms_ref[atom_idx].basis_values.view();
                let w = weights_ref[atom_idx].view();
                let g = crate::gpu::linalg_dispatch::try_fast_xt_diag_x_on_ordinal_with_policy(
                    ordinal, phi, w, gpu_policy,
                )?;
                device_grams
                    .lock()
                    .expect("device_grams mutex poisoned")
                    .push((atom_idx, g));
            }
            Some(())
        })
        .ok_or_else(|| {
            format!("decoder-Gram device scatter failed after CUDA admission of {admitted} atoms")
        })?;
        let device_grams = device_grams
            .into_inner()
            .expect("device_grams mutex poisoned");
        if device_grams.len() != admitted {
            return Err(format!(
                "decoder-Gram device scatter returned {} Grams for {admitted} admitted atoms",
                device_grams.len()
            ));
        }
        for (atom_idx, g) in device_grams {
            grams[atom_idx] += &g;
        }
        Ok(())
    }

    /// Decide rank-deficiency of each accumulated decoder Gram and surface the
    /// same fatal / INFO contract as the former pivoted-QR audit.
    pub(crate) fn finalize_decoder_identifiability_audit(
        &self,
        grams: &[Array2<f64>],
        n_total: usize,
    ) -> Result<(), String> {
        // #1026/#1522 — in an OVER-COMPLETE dictionary (K chosen larger than the
        // number of real features, the explicit 32K-atom regime) surplus atoms
        // SHOULD die: a dead atom's assignment weights all vanish, so its weighted
        // design `D_k` is rank-0 and its decoder Gram `G_k = D_kᵀD_k` is the zero
        // matrix. A rank-0 block is just the EXTREME of rank-deficiency, and the
        // exact same Arrow-Schur ridge that regularises a partially-deficient
        // block (`solve_with_lm_escalation_inner` + the reduced-Schur PD floor)
        // parks a fully-deficient one: `H_block → ridge·I` with a zero data
        // gradient, so `β_k → 0` — a cleanly dead atom contributing nothing to the
        // reconstruction. Treating a single dead atom among many as a FATAL audit
        // failure (the old policy) is exactly what made the over-complete fit
        // unfittable: the seed died, the continuation spine re-failed identically,
        // and the outer loop livelocked. So rank-0 now takes the same ridge-park
        // INFO path as any other rank deficiency. The genuine pathology — a design
        // with NO identifiable signal anywhere — is still caught: if EVERY atom is
        // rank-0 the whole dictionary is unidentifiable and we fail loudly.
        let mut any_identifiable = false;
        let mut audited_atoms = 0usize;
        for (atom_idx, atom) in self.atoms.iter().enumerate() {
            let m = atom.basis_size();
            if m == 0 {
                continue;
            }
            audited_atoms += 1;
            let rank = gam_identifiability::audit::rank_of_gram(&grams[atom_idx], n_total)
                .map_err(|e| {
                    format!(
                        "SaeManifoldTerm: pre-fit decoder audit (atom '{}'): \
                         Gram eigendecomposition failed: {e}",
                        atom.name,
                    )
                })?;
            if rank > 0 {
                any_identifiable = true;
            }
            if rank < m {
                let dropped = m - rank;
                log::debug!(
                    "[SAE-AUDIT] decoder atom '{}' weighted design is rank-deficient \
                     (rank={rank}/{m}, {dropped} weakly-identified column(s), n={n_total}); the \
                     Arrow-Schur ridge will regularise the deficient directions{}",
                    atom.name,
                    if rank == 0 {
                        " (atom is fully unweighted — parked dead, β_k → 0)"
                    } else {
                        ""
                    },
                );
            }
        }
        if audited_atoms > 0 && !any_identifiable {
            return Err(format!(
                "SaeManifoldTerm: pre-fit identifiability audit: ALL {audited_atoms} decoder \
                 atoms have rank-0 weighted design (n={n_total}); the entire dictionary is \
                 unidentifiable — every atom's assignment weights vanish or every basis is \
                 degenerate, so the joint Arrow-Schur Newton system is singular with no \
                 ridge-recoverable signal"
            ));
        }
        Ok(())
    }

    /// Synthesize the monomial-patch basis evaluator for a streaming chunk when
    /// the atom was built from a precomputed design matrix and therefore carries
    /// no `basis_evaluator` (issue #1801).
    ///
    /// The flat monomial-patch families — [`SaeAtomBasisKind::EuclideanPatch`],
    /// [`SaeAtomBasisKind::Linear`], and [`SaeAtomBasisKind::Poincare`] — all
    /// share the deterministic [`crate::basis::EuclideanPatchEvaluator`] design:
    /// `Φ(t)` is the set of monomials of total degree ≤ `max_degree` in the
    /// atom's `latent_dim` coordinates (the Poincaré patch differs only in its
    /// intrinsic penalty, not in `Φ`). We recover `max_degree` by searching
    /// upward for the degree whose monomial count equals the atom's
    /// `basis_size()`; the count is strictly increasing in the degree, so the
    /// match is unique. Returns `None` when the basis kind has no well-defined
    /// monomial evaluator (e.g. `Duchon`, which needs its kernel centers) or when
    /// no degree reproduces the atom's width, so the caller keeps the original
    /// "no basis evaluator" error rather than guessing.
    fn synthesize_monomial_patch_evaluator(
        atom: &SaeManifoldAtom,
    ) -> Option<Arc<dyn SaeBasisEvaluator>> {
        match atom.basis_kind() {
            SaeAtomBasisKind::EuclideanPatch
            | SaeAtomBasisKind::Linear
            | SaeAtomBasisKind::Poincare => {}
            _ => return None,
        }
        let latent_dim = atom.latent_dim();
        let target = atom.basis_size();
        for degree in 0..=target {
            if gam_terms::basis::monomial_exponents(latent_dim, degree).len() == target {
                return crate::basis::EuclideanPatchEvaluator::new(latent_dim, degree)
                    .ok()
                    .map(|ev| Arc::new(ev) as Arc<dyn SaeBasisEvaluator>);
            }
        }
        None
    }

    /// Materialize a row-chunk `[start, end)` of this term as a standalone
    /// `SaeManifoldTerm`, recomputing `(basis_values, basis_jacobian)` on demand
    /// from the persisted decoder + atom geometry and the caller-supplied
    /// per-chunk `(logits, coords)`.
    ///
    /// The streaming joint fit NEVER persists the `(N × M)` basis or `(N × K)`
    /// logit buffers. Instead, for each chunk the caller re-seeds the chunk's
    /// latent state (the SAE PCA seed restricted to the chunk's `Z` rows for the
    /// coordinates, and the chunk's gating logits) and this constructor rebuilds
    /// a small `n_chunk`-row term whose atoms share the global decoder
    /// coefficients (`B_k`), smoothness penalties, and basis evaluators with
    /// `self`. Each atom's basis is re-evaluated at the chunk coordinates via
    /// its `basis_evaluator`, so the chunk term is exactly the restriction of
    /// the global model to those rows.
    ///
    /// Errors if any atom lacks a basis evaluator (a streaming fit must be able
    /// to re-evaluate `Φ(t)` at the per-chunk coordinates) or if the supplied
    /// shapes disagree with the term's atom layout.
    /// The resident term's frozen routing (#1033) restricted to the contiguous
    /// row range `[start, end)`, or `None` when routing is not frozen. Passed to
    /// [`Self::materialize_chunk`] so a chunk's gates read the same frozen logits
    /// as the dense path instead of thawing back to the free logits.
    pub(crate) fn chunk_frozen_logits(&self, start: usize, end: usize) -> Option<Array2<f64>> {
        self.assignment
            .frozen_logits
            .as_ref()
            .map(|f| f.slice(ndarray::s![start..end, ..]).to_owned())
    }

    pub fn materialize_chunk(
        &self,
        chunk_logits: Array2<f64>,
        chunk_coords: Vec<Array2<f64>>,
        chunk_frozen_logits: Option<Array2<f64>>,
    ) -> Result<SaeManifoldTerm, String> {
        let k_atoms = self.k_atoms();
        if chunk_logits.ncols() != k_atoms {
            return Err(format!(
                "SaeManifoldTerm::materialize_chunk: chunk_logits has {} cols but K={k_atoms}",
                chunk_logits.ncols()
            ));
        }
        if chunk_coords.len() != k_atoms {
            return Err(format!(
                "SaeManifoldTerm::materialize_chunk: chunk_coords has {} atoms but K={k_atoms}",
                chunk_coords.len()
            ));
        }
        let n_chunk = chunk_logits.nrows();
        let mut atoms = Vec::with_capacity(k_atoms);
        for (atom_idx, atom) in self.atoms.iter().enumerate() {
            let coords = &chunk_coords[atom_idx];
            if coords.nrows() != n_chunk || coords.ncols() != atom.latent_dim() {
                return Err(format!(
                    "SaeManifoldTerm::materialize_chunk: atom {atom_idx} coords shape {:?} != ({n_chunk}, {})",
                    coords.dim(),
                    atom.latent_dim()
                ));
            }
            // A streaming fit must re-evaluate Φ(t) at each chunk's coordinates.
            // Atoms carried from precomputed design matrices via
            // `SaeManifoldAtom::new` hold `basis_evaluator = None`; for the flat
            // monomial-patch families we synthesize the deterministic evaluator
            // from the atom geometry (issue #1801) instead of aborting the fit.
            let synthesized_evaluator = match atom.basis_evaluator.as_ref() {
                Some(_) => None,
                None => Self::synthesize_monomial_patch_evaluator(atom),
            };
            let evaluator = match atom
                .basis_evaluator
                .as_ref()
                .or(synthesized_evaluator.as_ref())
            {
                Some(evaluator) => evaluator,
                None => {
                    return Err(format!(
                        "SaeManifoldTerm::materialize_chunk: atom '{}' has no basis evaluator; a \
                         streaming fit must re-evaluate Φ(t) at each chunk's coordinates",
                        atom.name
                    ));
                }
            };
            let (phi, jet) = evaluator.evaluate(coords.view())?;
            let m = atom.basis_size();
            if phi.dim() != (n_chunk, m) {
                return Err(format!(
                    "SaeManifoldTerm::materialize_chunk: atom '{}' evaluator returned Φ {:?}, expected ({n_chunk}, {m})",
                    atom.name,
                    phi.dim()
                ));
            }
            if jet.dim() != (n_chunk, m, atom.latent_dim()) {
                return Err(format!(
                    "SaeManifoldTerm::materialize_chunk: atom '{}' evaluator returned jet {:?}, expected ({n_chunk}, {m}, {})",
                    atom.name,
                    jet.dim(),
                    atom.latent_dim()
                ));
            }
            // Every chunk uses the identical frozen reference-function Gram as
            // the full objective. Re-estimating a chunk-specific metric would
            // change both the quadratic and its Laplace normalizer.
            let mut chunk_atom = SaeManifoldAtom::new_with_provided_function_gram(
                atom.name.clone(),
                atom.basis_kind().clone(),
                atom.latent_dim(),
                phi,
                jet,
                atom.decoder_coefficients().clone(),
                atom.smooth_penalty().clone(),
            )?;
            // Carry the atom's own evaluator when it has one; otherwise seed the
            // chunk with the synthesized monomial-patch evaluator (#1801) so the
            // downstream streaming assembly re-evaluates Φ(t) exactly as the
            // non-precomputed path does.
            chunk_atom.basis_evaluator = atom
                .basis_evaluator
                .clone()
                .or_else(|| synthesized_evaluator.clone());
            chunk_atom.basis_second_jet = atom.basis_second_jet.clone();
            // #972 / #977 T1: carry the active Grassmann frame onto the chunk
            // atom so the streaming per-chunk assembly uses the SAME factored
            // border layout as the dense path. Without this the chunk would
            // default to the full-`B` path and the streaming REML log-det would
            // be taken over a different (larger) β block than the dense one,
            // breaking the streaming↔dense log-det agreement (#847). The
            // decoder is unchanged, so the frame stays consistent with `B_k`.
            chunk_atom.decoder_frame = atom.decoder_frame.clone();
            atoms.push(chunk_atom);
        }
        // Rebuild the assignment from the chunk's logits + coords, preserving
        // each atom's latent manifold and the global assignment mode.
        let coord_values: Vec<LatentCoordValues> = chunk_coords
            .iter()
            .zip(self.assignment.coords.iter())
            .map(|(c, src)| {
                LatentCoordValues::from_matrix_with_manifold(
                    c.view(),
                    LatentIdMode::None,
                    src.manifold().clone(),
                )
            })
            .collect();
        let mut assignment =
            SaeAssignment::with_mode(chunk_logits, coord_values, self.assignment.mode)?;
        // Carry the assignment-defining metadata that `with_mode` resets to
        // defaults, so the chunk computes the SAME model as the resident term.
        // Without this the streaming/chunked path silently diverges from the dense
        // path: frozen routing thaws back to the free logits (#1033), which changes
        // the forward gate map, hence the loss, gradient, and log-det. Frozen routing
        // is per-row (n×K): the caller slices it to the chunk's rows and passes it as
        // `chunk_frozen_logits`.
        if let Some(frozen) = chunk_frozen_logits {
            if frozen.dim() != (n_chunk, k_atoms) {
                return Err(format!(
                    "SaeManifoldTerm::materialize_chunk: chunk_frozen_logits shape {:?} != ({n_chunk}, {k_atoms})",
                    frozen.dim()
                ));
            }
            assignment.frozen_logits = Some(frozen);
        }
        let mut term = SaeManifoldTerm::new(atoms, assignment)?;
        // #2532 — the chunk plans against the SAME environment reading as the fit
        // it belongs to. `new` samples afresh, which would let a chunk choose a
        // different evidence operator than its parent purely because the box got
        // busy between materializations.
        term.host_available_bytes = self.host_available_bytes;
        // The temperature schedule is global outer state; the chunk term is
        // assembled at the schedule's current temperature, which the caller
        // already baked into `self.assignment.mode` before materializing.
        term.temperature_schedule = self.temperature_schedule.clone();
        // #1801 — when a streaming fit has frozen the collapse-prevention gates
        // GLOBALLY (from the full resident routing), carry them onto the chunk and
        // mark it so its assembly SKIPS the per-chunk gate refresh. This is the
        // gate analogue of the decoder-frame carry above: the gates' per-pair
        // strength `μ_jk` inverts near-singular small-minibatch design Grams, so a
        // per-chunk refresh would make the fit `chunk_size`-dependent.
        if self.streaming_gates_frozen {
            term.decoder_repulsion_gate = self.decoder_repulsion_gate.clone();
            term.barrier_coactivation_gate = self.barrier_coactivation_gate.clone();
            // #2343 — the amplitude barrier's frozen turn-on radius `ε²` is a global
            // dictionary property (a function of the SHARED decoders `B_k`, not the
            // chunk routing), so carrying it onto the chunk keeps its assembly from
            // needing a per-chunk refresh, exactly like the gates above.
            term.amplitude_barrier_gate = self.amplitude_barrier_gate;
            // #3515 — the decoder-incoherence weights `W_jk` are a full-resident
            // routing statistic; a chunk recomputing them from its own rows would
            // price a `chunk_size`-dependent penalty.
            term.decoder_incoherence_gate = self.decoder_incoherence_gate.clone();
            term.streaming_gates_frozen = true;
        }
        Ok(term)
    }

}

/// Effective output rank `R = dim(⋃_k col(Q_k))` — the dimension actually spanned by
/// the atoms' orthonormal decoder output frames `Q_k` (`certificate_output_frame`),
/// as the numeric rank of the HORIZONTALLY-STACKED frames at the shared frame-rank
/// cutoff [`crate::frames::SAE_FRAME_RANK_CUTOFF`]. Caps the structural-coherence
/// overcomplete gate: a dictionary with `K > R` atoms cannot give each atom a private
/// output direction, so output-frame sharing there is FORCED (benign over-completeness)
/// rather than evidence of a redundant atom. `p` is the output dimension (every frame
/// is `p × r_k`); an SVD failure degrades to `p` (the maximal meaningful rank) so a
/// numerical hiccup never spuriously DISABLES the guard.
/// #2132 — does the LEADING residual direction carry signal above the measured
/// noise floor? `energies` are the residual output-Gram eigenvalues (per-direction
/// residual energies, unordered). The robust noise level is their MEDIAN (real
/// uncovered directions are sparse spikes that do not move it); the leading
/// direction carries signal when its energy exceeds `median · log2(#dirs)` — the
/// Bonferroni expected-one-false-alarm bound over the `#dirs` directions (the
/// energy of the largest of `#dirs` noise directions in units of the median grows
/// only logarithmically), guarded below by the caller's rounding band of the energies.
/// This is the same measured-floor shape as the #2243 spectral bandwidth. The test
/// errs toward RESEED (a false "signal present" only wastes a budget-bounded
/// reseed; a false "noise" would wrongly demote a real atom), so the log2 factor is
/// deliberately conservative rather than an MP-exact edge.
fn leading_direction_above_noise_floor(energies: &[f64], numerical_band: f64) -> bool {
    if energies.is_empty() {
        return false;
    }
    let mut sorted: Vec<f64> = energies.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let Some(&peak) = sorted.last() else {
        return false;
    };
    if !(peak > 0.0) {
        return false;
    }
    let m = sorted.len();
    // Robust noise-scale estimate for the Bonferroni floor. The MEDIAN reads the
    // noise level only while FEWER than half the directions carry signal (its 50%
    // breakdown point); a co-collapsed dictionary leaves a residual whose real
    // structure can span up to HALF the — often very few — output directions. Two
    // unequal circles uncovered in p=4 channels give a residual Gram spectrum
    // ≈[7.7, 7.7, 48, 48]: the median (27.8) is pulled onto circle A's own energy
    // and `median·log2(4)=55.7` swallows the peak (48), so the gate reads genuine
    // two-circle signal as pure noise and NOTHING reseeds (#2132). Estimate the
    // noise subspace from the LOWER QUARTILE instead: it tolerates signal in up to
    // ~3/4 of the directions, yet — unlike the raw minimum — stays robust to a lone
    // spuriously-small (rank-deficient) eigenvalue. Under pure noise the quartile
    // still tracks the flat bulk, so the `·log2(#dirs)` Bonferroni multiple keeps a
    // spike-free spectrum below the floor exactly as before.
    let noise_scale = sorted[(((m - 1) as f64) * 0.25).round() as usize];
    let floor = numerical_band.max(noise_scale * (m as f64).max(2.0).log2());
    peak > floor
}

/// Numerical rank of the union of the per-atom decoder output frames inside the
/// `p`-dimensional output space. `pub(crate)` since #2756 so a witness can state
/// the saturation `R_dec == p` that makes the structural-collapse comparison
/// vacuous, instead of inferring it from the verdict it is testing.
pub(crate) fn union_output_frame_rank(frames: &[Array2<f64>], p: usize) -> usize {
    let total_cols: usize = frames.iter().map(|q| q.ncols()).sum();
    if p == 0 || total_cols == 0 {
        return 0;
    }
    let mut stacked = Array2::<f64>::zeros((p, total_cols));
    let mut col = 0usize;
    for q in frames {
        let m = q.ncols();
        if m == 0 {
            continue;
        }
        // Frames are `p × r_k`; guard a stray row-count mismatch rather than panic.
        if q.nrows() != p {
            return p;
        }
        for qc in 0..m {
            for row in 0..p {
                stacked[[row, col + qc]] = q[[row, qc]];
            }
        }
        col += m;
    }
    let sv = match stacked.svd(false, false) {
        Ok((_, sv, _)) => sv,
        Err(_) => return p,
    };
    let max_sv = sv.iter().copied().fold(0.0_f64, f64::max);
    if !(max_sv > 0.0) {
        return 0;
    }
    let tol = crate::frames::SAE_FRAME_RANK_CUTOFF * max_sv;
    sv.iter().filter(|&&v| v > tol).count().min(p)
}

/// #2362 Face B — orthonormal basis `Q` (`p x R_dec`) of the union decoder output
/// span: the column-space companion to [`union_output_frame_rank`]. Same stacked
/// decoder output frames and the same RELATIVE singular-value cutoff, but returns
/// the retained LEFT singular vectors so a caller can PROJECT the target onto the
/// realized output subspace (the amplitude-free reach ceiling), not merely count
/// its dimension. Returns a `p x 0` matrix when the dictionary has no usable output
/// frame (the caller then reads no structural collapse).
fn union_output_frame_basis(frames: &[Array2<f64>], p: usize) -> Array2<f64> {
    let total_cols: usize = frames.iter().map(|q| q.ncols()).sum();
    if p == 0 || total_cols == 0 {
        return Array2::<f64>::zeros((p, 0));
    }
    let mut stacked = Array2::<f64>::zeros((p, total_cols));
    let mut col = 0usize;
    for q in frames {
        let m = q.ncols();
        if m == 0 {
            continue;
        }
        if q.nrows() != p {
            return Array2::<f64>::zeros((p, 0));
        }
        for qc in 0..m {
            for row in 0..p {
                stacked[[row, col + qc]] = q[[row, qc]];
            }
        }
        col += m;
    }
    let (u_opt, sv, _) = match stacked.svd(true, false) {
        Ok(factors) => factors,
        Err(_) => return Array2::<f64>::zeros((p, 0)),
    };
    let Some(u) = u_opt else {
        return Array2::<f64>::zeros((p, 0));
    };
    let max_sv = sv.iter().copied().fold(0.0_f64, f64::max);
    if !(max_sv > 0.0) {
        return Array2::<f64>::zeros((p, 0));
    }
    let tol = crate::frames::SAE_FRAME_RANK_CUTOFF * max_sv;
    let rank = sv
        .iter()
        .filter(|&&v| v > tol)
        .count()
        .min(p)
        .min(u.ncols());
    let mut basis = Array2::<f64>::zeros((p, rank));
    for c in 0..rank {
        for row in 0..p {
            basis[[row, c]] = u[[row, c]];
        }
    }
    basis
}

#[cfg(test)]
mod projection_policy_tests {
    use super::*;
    use crate::basis::{AmbientSphereHarmonicEvaluator, SaeBasisEvaluator};
    use ndarray::array;
    use std::sync::Arc;

    /// Closed-form `−(A)⁻¹ g` for a symmetric 2×2 `A`, independent of any
    /// factorization the solver uses.
    fn neg_inverse_2x2_times(a: &Array2<f64>, g: &Array1<f64>) -> Array1<f64> {
        let det = a[[0, 0]] * a[[1, 1]] - a[[0, 1]] * a[[1, 0]];
        array![
            -(a[[1, 1]] * g[0] - a[[0, 1]] * g[1]) / det,
            -(-a[[1, 0]] * g[0] + a[[0, 0]] * g[1]) / det,
        ]
    }

    /// #3090 — the fixed-decoder row step is the saddle-free Newton step
    /// `−(|H| + ridge·I)⁻¹ g`, with no ridge escalation. On an indefinite row
    /// Hessian the old LM schedule inflated the ridge by decades until
    /// `H + ridge·I` factored (here to ridge 10, shrinking the step ~10×); the
    /// eigen solve keeps the curvature magnitudes and is a descent direction.
    /// On a PSD Hessian it is the ridged Newton step exactly. A non-positive or
    /// non-finite ridge is refused rather than floored.
    #[test]
    fn fixed_decoder_row_step_is_saddle_free_newton_without_escalation_3090() {
        let ridge = 1.0e-6;
        let g = array![0.7, -1.3];
        let (c, s) = (0.3_f64.cos(), 0.3_f64.sin());
        let rotation = array![[c, -s], [s, c]];
        let signed = rotation
            .dot(&Array2::from_diag(&array![3.0, -2.0]))
            .dot(&rotation.t());
        let absolute = rotation
            .dot(&Array2::from_diag(&array![3.0, 2.0]))
            .dot(&rotation.t());
        let delta =
            SaeManifoldTerm::solve_fixed_decoder_row_step(signed.view(), g.view(), ridge).unwrap();
        let expected = neg_inverse_2x2_times(&(&absolute + &(Array2::<f64>::eye(2) * ridge)), &g);
        for axis in 0..2 {
            assert!(
                (delta[axis] - expected[axis]).abs() <= 1.0e-12 * expected[axis].abs().max(1.0),
                "indefinite H: delta {delta} != saddle-free step {expected}"
            );
        }
        assert!(-g.dot(&delta) > 0.0, "saddle-free step must descend");

        let psd = array![[4.0, 1.0], [1.0, 3.0]];
        let delta =
            SaeManifoldTerm::solve_fixed_decoder_row_step(psd.view(), g.view(), ridge).unwrap();
        let expected = neg_inverse_2x2_times(&(&psd + &(Array2::<f64>::eye(2) * ridge)), &g);
        for axis in 0..2 {
            assert!(
                (delta[axis] - expected[axis]).abs() <= 1.0e-12 * expected[axis].abs().max(1.0),
                "PSD H: delta {delta} != ridged Newton step {expected}"
            );
        }

        for bad in [0.0, -1.0e-6, f64::NAN, f64::INFINITY] {
            assert!(
                SaeManifoldTerm::solve_fixed_decoder_row_step(psd.view(), g.view(), bad).is_err(),
                "ridge {bad} must be refused, not floored"
            );
        }
    }

    /// #2899 — only stationarity and no strict decrease certify a joint fit. A
    /// non-finite pre-step objective, a failed proximal correction, the freeze
    /// and an exhausted window certify nothing.
    #[test]
    fn only_stationarity_and_no_strict_decrease_certify_a_joint_fit_2899() {
        let cases = [
            (JointFitTermination::Frozen, false),
            (
                JointFitTermination::Stationary {
                    grad_norm: 1.0e-9,
                    quotient_grad_norm: 2.0e-9,
                    tol: 1.0e-8,
                },
                true,
            ),
            (JointFitTermination::NonFinitePreStep, false),
            (JointFitTermination::ProximalCorrectionFailed, false),
            (JointFitTermination::NoStrictDecrease, true),
            (JointFitTermination::IterationGrantExhausted, false),
        ];
        for (exit, certifies) in cases {
            // A new exit fails to compile here until it is listed in `cases`.
            let (JointFitTermination::Frozen
            | JointFitTermination::Stationary { .. }
            | JointFitTermination::NonFinitePreStep
            | JointFitTermination::ProximalCorrectionFailed
            | JointFitTermination::NoStrictDecrease
            | JointFitTermination::IterationGrantExhausted) = exit;
            assert_eq!(exit.certifies_convergence(), certifies, "{exit:?}");
        }
    }

    #[test]
    fn multivariate_compact_projection_skips_without_mutation() {
        // A compact multivariate chart (sphere) has no complete rank-1 Fourier
        // stationary enumeration, so the decoder-projection coordinate update must SKIP it
        // — leaving its incoming natural-chart coordinates untouched — and
        // return Ok, rather than aborting the whole fit. (A fixed-lattice
        // projection is still never performed: honesty is preserved by not
        // moving the atom, not by erroring.)
        let coordinates = array![[0.36, 0.48, 0.8]];
        let evaluator = Arc::new(AmbientSphereHarmonicEvaluator::new(2).unwrap());
        let (phi, jet) = evaluator.evaluate(coordinates.view()).unwrap();
        let atom = SaeManifoldAtom::new_with_provided_function_gram(
            "sphere",
            SaeAtomBasisKind::Sphere,
            3,
            phi,
            jet,
            Array2::<f64>::zeros((9, 3)),
            Array2::<f64>::eye(9),
        )
        .unwrap()
        .with_basis_evaluator(evaluator);
        let assignment = SaeAssignment::from_blocks_with_mode_and_manifolds(
            Array2::<f64>::zeros((1, 1)),
            vec![coordinates.clone()],
            vec![SaeAtomBasisKind::Sphere.latent_manifold(3)],
            AssignmentMode::softmax(1.0),
        )
        .unwrap();
        let mut term = SaeManifoldTerm::new(vec![atom], assignment).unwrap();

        let before = term.assignment.coords[0].as_matrix();
        term.seed_coords_by_decoder_projection(Array2::<f64>::zeros((1, 3)).view())
            .expect("compact multivariate chart is skipped, not an error");
        assert_eq!(term.assignment.coords[0].as_matrix(), before);
    }

    /// #2132 — the measured-noise-floor "uncovered signal" test that gates a
    /// co-collapse reseed against re-planting a duplicate onto noise: a flat
    /// (pure-noise) residual spectrum reads as NO uncovered signal (demote the
    /// redundant atom), while a spectrum with a dominant direction reads as signal
    /// (reseed onto it is legitimate).
    #[test]
    fn leading_direction_above_noise_floor_separates_signal_from_noise_2132() {
        // Pure noise: comparable per-direction energies, no spike ⇒ the leading
        // direction does NOT clear the lower-quartile·log2 floor.
        let noise: Vec<f64> = (0..20)
            .map(|i| 1.0 + 0.15 * ((i % 5) as f64 - 2.0))
            .collect();
        assert!(
            !leading_direction_above_noise_floor(&noise, 0.0),
            "a flat (pure-noise) residual spectrum must read as NO uncovered signal"
        );
        // One dominant uncovered direction rises far above the noise quantile ⇒ signal.
        let mut signal = noise.clone();
        signal[7] = 100.0;
        assert!(
            leading_direction_above_noise_floor(&signal, 0.0),
            "a residual spectrum with a dominant direction must read as uncovered signal"
        );
        // #2132 root-cause pin — signal spanning HALF the (few) directions must NOT
        // be swallowed. Two unequal circles uncovered in p=4 output channels give a
        // residual Gram spectrum ≈[7.7, 7.7, 48, 48]; a median noise estimate (27.8)
        // is pulled onto circle A's own energy and `median·log2(4)=55.7` buries the
        // peak (48), so a median floor reads real two-circle signal as pure noise
        // and reseeds NOTHING. The lower-quartile floor must read it as signal.
        assert!(
            leading_direction_above_noise_floor(&[7.68, 7.68, 48.0, 48.0], 0.0),
            "two circles filling all p=4 directions must read as uncovered signal, not noise"
        );
        // And the peeled remainder (circle A subtracted) — circle B alone, a rank-2
        // structure in p=4 with two near-zero directions — must still read as signal
        // so the sequential-deflation reseed lands the second atom.
        assert!(
            leading_direction_above_noise_floor(&[1.0e-9, 1.0e-9, 7.68, 7.68], 0.0),
            "the weaker uncovered circle must still clear the floor after the dominant peel"
        );
        // Degenerate inputs carry no signal to reseed onto.
        assert!(!leading_direction_above_noise_floor(&[], 0.0));
        assert!(!leading_direction_above_noise_floor(&[0.0, 0.0, 0.0], 0.0));
    }
}
