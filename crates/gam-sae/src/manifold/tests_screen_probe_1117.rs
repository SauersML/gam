#![cfg(test)]
//! #1117/#4611 — an OBSERVE-ONLY recorder for the data-supported basis
//! reduction, installed where the reduction itself reads its operand.
//!
//! `reduce_atoms_to_data_supported_rank` (fit_drivers.rs) is the screen
//! #4611's title is about: every criterion entry runs it through
//! `prepare_entry_stages`, and the evidence lane's refine re-entries re-run it
//! once per round — so during ONE `penalized_quasi_laplace_criterion_with_cache`
//! call the screen reads the data Gram `G_k = Φ_kᵀ diag(a_k²) Φ_k` at the
//! initial entry's preparation AND at every refine round's re-entry, on the
//! state the inner walk has produced so far. Those interior reads are exactly
//! the "transient Grams" #4611 names, and until this probe they were not
//! observable from outside the entry: the 12-02 dose-response measurement
//! could pin the HANDED state's spectrum (outside the entry) and the realised
//! width (after the entry), leaving the crossing itself inferred.
//!
//! The probe records, for every atom the screen eigendecomposes on the ARMING
//! test's thread: the call index (1 = the initial joint-fit entry's own
//! preparation; 2+ = refine re-entries and other re-entries), the atom's full
//! basis width at the moment of the call, the screen's kept-column count, the
//! symmetrised Gram's ascending eigenvalues, and whether the reparametrization
//! applied. It is observe-only by construction: recording allocates a copy of
//! the eigenvalues and mutates nothing on the production path, so a probed
//! criterion evaluation is bit-identical to an unprobed one (the consuming
//! tests assert this).
//!
//! Two further streams ride the same armed window (12-04/12-05): the ITERATE
//! stream (one per-atom Gram read per Newton iterate of every joint-fit
//! round, plus the post-loop exit read — `arm()` arms both) and the
//! DISPLACEMENT stream (`arm_with_displacement_reference`, 12-05: per-iterate
//! per-row latent-coordinate distances from a registered PRE-SEED reference —
//! the heal-phase attribution instrument separating coordinate motion from
//! logits/decoder reconditioning).
//!
//! A fourth, MUTATING stream (12-07): the SUPPRESSION switch
//! (`arm_screen_suppression`) — the one part of this module that changes what
//! the production code does, gated cfg(test) and thread-local like everything
//! else. It lets a test run the same walk with the screen's reparametrization
//! suppressed: the reads are still computed and recorded here, but no basis is
//! ever reduced. It exists for exactly one attribution question (#4611's
//! screen-suppressed arm): is the rank-2 basin the instrumented walks converge
//! to the penalized objective's own optimum, or the protocol-with-reduction's?
//!
//! Thread discipline: the recorder is THREAD-LOCAL, so it only captures calls
//! made on the arming test's own thread — concurrently running tests on other
//! threads never record. The screen's per-atom plan phase takes its parallel
//! branch only at `n_atoms >= SAE_LOSS_PARALLEL_ROW_MIN` (64, term.rs:21);
//! the two-atom fixtures run it serially on the calling thread, so every
//! observation of a fixture evaluation lands here, in atom order, on the
//! arming thread. The suppression switch follows the same discipline.
//!
//! Naming follows the ban-scanner exemption (see `mod.rs`): a bare `mod` with
//! a `tests_` name under `#[cfg(test)]`.

use std::cell::{Cell, RefCell};

use super::*;

/// Iteration index of the single post-loop EXIT observation: the state the
/// round's Newton walk finished on, read AFTER the loop and BEFORE the
/// incumbent restore and the #1026 decoder-LSQ polish, so the post-loop
/// machinery's contribution to the trajectory is separable from the walk's.
pub(crate) const EXIT_ITERATION: usize = usize::MAX;

/// One Newton-iterate read: the per-atom data Gram `G_k = Φ_kᵀ diag(a_k²) Φ_k`
/// (the screen's own operand, recomputed by the same accumulate → symmetrise →
/// `eigh` route) at a specific iterate of a specific round.
///
/// `iteration` is the Newton-loop index whose INPUT state the observation read
/// (0 = the post-entry-sweep state the first iteration assembles on), or
/// `EXIT_ITERATION` for the round's single exit read. The walk's OUTPUT state
/// of iteration `j` is read as iteration `j + 1`'s input (or the exit read).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct IterateObservation {
    /// 1-based joint-fit entry index within the armed window — the initial
    /// entry plus every refine re-entry. On paths that run
    /// `prepare_entry_stages` (every non-freeze entry) this aligns with the
    /// screen probe's `call_index`: round `k`'s prepare is screen call `k`.
    pub round: usize,
    /// The Newton-loop iteration (or `EXIT_ITERATION`).
    pub iteration: usize,
    pub atom_idx: usize,
    /// The atom's full basis width `M_k` at the moment of the read.
    pub basis_size: usize,
    /// The symmetrised data Gram's eigenvalues, ascending (`λ_min` first).
    pub evals: Vec<f64>,
}

impl IterateObservation {
    pub fn lambda_min(&self) -> f64 {
        self.evals.first().copied().unwrap_or(f64::NAN)
    }

    pub fn lambda_max(&self) -> f64 {
        self.evals.last().copied().unwrap_or(f64::NAN)
    }

    /// `λ_min / λ_max` — the conditioning the screen thresholds against
    /// `SAE_MANIFOLD_SPECTRAL_RANK_CUTOFF` (1e-9, term.rs:178).
    pub fn ratio(&self) -> f64 {
        let (lo, hi) = (self.lambda_min(), self.lambda_max());
        if hi > 0.0 { lo / hi } else { f64::NAN }
    }
}

/// One per-iterate latent-COORDINATE read: the Euclidean distance of one
/// row's latent coordinates `t` from a REGISTERED reference (the pre-seed
/// state's coords), at a specific iterate of a specific round.
///
/// The iterate Gram stream answers "what does the screen's operand do along
/// the walk"; this stream answers "what does the walk do to the COORDINATES
/// the seed displaced" — the heal-phase attribution question (#4611's 12-04
/// next-step). `iteration` follows `IterateObservation`'s convention: the
/// Newton-loop index whose INPUT state the observation read (0 = the
/// post-entry-sweep state), or `EXIT_ITERATION` for the round's exit read.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DisplacementObservation {
    /// 1-based joint-fit entry index within the armed window, aligned with
    /// `IterateObservation::round` and the screen probe's `call_index`.
    pub round: usize,
    /// The Newton-loop iteration (or `EXIT_ITERATION`).
    pub iteration: usize,
    pub atom_idx: usize,
    /// The data row whose latent coordinates were read.
    pub row: usize,
    /// `‖t_now[row, :] − t_ref[row, :]‖₂` in this atom's latent coordinates.
    pub distance: f64,
}

/// One screen read: the state of atom `atom_idx` at the moment
/// `reduce_atoms_to_data_supported_rank` call `call_index` eigendecomposed its
/// data Gram, and what the screen decided about it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ScreenObservation {
    /// 1-based index of the `reduce_atoms_to_data_supported_rank` call within
    /// the armed window. Call 1 is the initial joint-fit entry's own
    /// preparation (the HANDED state); call 2+ are refine re-entries and other
    /// criterion-internal re-entries (the WALK's states).
    pub call_index: usize,
    pub atom_idx: usize,
    /// The atom's full basis width `M_k` at the moment of the call.
    pub basis_size: usize,
    /// The screen's kept-column count `r_k` (eigenvalues above
    /// `SAE_MANIFOLD_SPECTRAL_RANK_CUTOFF · λ_max`).
    pub retained: usize,
    /// Whether the reparametrization applied on this call (the screen reduced
    /// this atom). Under the cfg(test) SUPPRESSION arm
    /// ([`arm_screen_suppression`]) this records the screen's DECISION — the
    /// guards' would-fire — while the reduction itself is suppressed; the
    /// atom's basis width is the test's direct authority on what applied.
    pub fired: bool,
    /// The symmetrised data Gram's eigenvalues, ascending (`λ_min` first).
    pub evals: Vec<f64>,
}

impl ScreenObservation {
    pub fn lambda_min(&self) -> f64 {
        self.evals.first().copied().unwrap_or(f64::NAN)
    }

    pub fn lambda_max(&self) -> f64 {
        self.evals.last().copied().unwrap_or(f64::NAN)
    }

    /// `λ_min / λ_max` — the conditioning the screen thresholds against
    /// `SAE_MANIFOLD_SPECTRAL_RANK_CUTOFF` (1e-9, term.rs:178).
    pub fn ratio(&self) -> f64 {
        let (lo, hi) = (self.lambda_min(), self.lambda_max());
        if hi > 0.0 { lo / hi } else { f64::NAN }
    }
}

#[derive(Default)]
struct ProbeState {
    armed: bool,
    call_index: usize,
    observations: Vec<ScreenObservation>,
    iterate_round: usize,
    iterate_observations: Vec<IterateObservation>,
    /// The pre-seed coords the displacement stream measures against (one
    /// `n × d` matrix per atom, `LatentCoordValues::as_matrix()` order);
    /// `None` when the window was armed without a reference (`arm()`).
    displacement_reference: Option<Vec<Array2<f64>>>,
    displacement_observations: Vec<DisplacementObservation>,
}

thread_local! {
    static PROBE: RefCell<ProbeState> = RefCell::new(ProbeState::default());
}

/// Arm the recorder on THIS thread and discard any prior window. Observations
/// from other threads are never captured (thread-local state). Arms BOTH
/// streams: the screen reads (per `reduce_atoms_to_data_supported_rank` call)
/// and the iterate reads (per Newton iterate of each joint-fit round).
pub(crate) fn arm() {
    PROBE.with(|probe| {
        *probe.borrow_mut() = ProbeState {
            armed: true,
            call_index: 0,
            observations: Vec::new(),
            iterate_round: 0,
            iterate_observations: Vec::new(),
            displacement_reference: None,
            displacement_observations: Vec::new(),
        };
    });
}

/// Arm the recorder WITH a coordinate reference: both streams above PLUS the
/// displacement stream, which records — at every armed iterate read and exit
/// read — each row's Euclidean latent-coordinate distance from `reference`
/// (the PRE-SEED state's coords, one `n × d` matrix per atom). This is the
/// 12-05 heal-phase instrument: it separates "the walk pulls the displaced
/// row's coordinates back" from "the Gram improves by other means" (logits,
/// decoder), which the Gram stream alone cannot distinguish.
pub(crate) fn arm_with_displacement_reference(reference: Vec<Array2<f64>>) {
    PROBE.with(|probe| {
        *probe.borrow_mut() = ProbeState {
            armed: true,
            call_index: 0,
            observations: Vec::new(),
            iterate_round: 0,
            iterate_observations: Vec::new(),
            displacement_reference: Some(reference),
            displacement_observations: Vec::new(),
        };
    });
}

/// Disarm and drain the window: every observation recorded on this thread
/// since the matching `arm()`, in call order. The iterate stream stays
/// available to `take_iterates()` afterwards.
pub(crate) fn take() -> Vec<ScreenObservation> {
    PROBE.with(|probe| {
        let mut state = probe.borrow_mut();
        state.armed = false;
        state.call_index = 0;
        std::mem::take(&mut state.observations)
    })
}

/// Drain the iterate stream recorded on this thread since the matching
/// `arm()`, in (round, iteration) order. Does not disarm — call before or
/// after `take()`.
pub(crate) fn take_iterates() -> Vec<IterateObservation> {
    PROBE.with(|probe| std::mem::take(&mut probe.borrow_mut().iterate_observations))
}

/// Drain the displacement stream recorded on this thread since the matching
/// `arm_with_displacement_reference`, in (round, iteration, atom, row) order.
/// Does not disarm. Empty when the window was armed without a reference.
pub(crate) fn take_displacements() -> Vec<DisplacementObservation> {
    PROBE.with(|probe| std::mem::take(&mut probe.borrow_mut().displacement_observations))
}

/// Whether the recorder is armed on this thread — the cheap gate the
/// production-side iterate hooks check BEFORE doing any Gram work, so
/// non-arming tests pay one thread-local read per Newton iterate.
pub(crate) fn iterate_recorder_armed() -> bool {
    PROBE.with(|probe| probe.borrow().armed)
}

/// Whether the displacement stream is armed on this thread (armed AND a
/// reference is registered) — the cheap gate the production-side hooks check
/// before copying the current coords, so `arm()`-only windows pay nothing.
pub(crate) fn displacement_recorder_armed() -> bool {
    PROBE.with(|probe| {
        let state = probe.borrow();
        state.armed && state.displacement_reference.is_some()
    })
}

/// Begin one joint-fit round (one entry of
/// `run_joint_fit_arrow_schur_with_termination_policy` — the initial entry
/// plus every refine re-entry) on the arming thread. Called from the driver
/// (cfg(test) only), at function entry, BEFORE `prepare_entry_stages` runs the
/// screen — so round `k` and screen call `k` bracket the same joint fit.
pub(crate) fn begin_joint_fit_round() {
    PROBE.with(|probe| {
        let mut state = probe.borrow_mut();
        if state.armed {
            state.iterate_round += 1;
        }
    });
}

/// Record every atom's data-Gram spectrum at one Newton iterate. Mirrors the
/// screen's own operand computation exactly (accumulated Gram → symmetrise →
/// `eigh(Side::Lower)` → ascending sort), so an iterate read and a screen read
/// of the SAME state are bitwise comparable. Atoms whose Gram fails to
/// eigendecompose record nothing.
pub(crate) fn record_iterate_grams(iteration: usize, grams: &[Array2<f64>]) {
    PROBE.with(|probe| {
        let mut state = probe.borrow_mut();
        if !state.armed {
            return;
        }
        let round = state.iterate_round;
        for (atom_idx, gram) in grams.iter().enumerate() {
            let m = gram.nrows();
            if m == 0 || gram.dim() != (m, m) {
                continue;
            }
            let mut sym = gram.clone();
            for i in 0..m {
                for j in 0..i {
                    let value = 0.5 * (sym[[i, j]] + sym[[j, i]]);
                    sym[[i, j]] = value;
                    sym[[j, i]] = value;
                }
            }
            let Ok((evals, _evecs)) = sym.eigh(Side::Lower) else {
                continue;
            };
            let mut sorted = evals.to_vec();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            state.iterate_observations.push(IterateObservation {
                round,
                iteration,
                atom_idx,
                basis_size: m,
                evals: sorted,
            });
        }
    });
}

/// Record the round's EXIT state: after the Newton loop, before the incumbent
/// restore and the #1026 polish.
pub(crate) fn record_exit_grams(grams: &[Array2<f64>]) {
    record_iterate_grams(EXIT_ITERATION, grams);
}

/// Record every atom's per-row latent-coordinate distance from the registered
/// reference at one Newton iterate (or the exit — same placement as the Gram
/// reads, so the two streams of the same (round, iteration) describe the SAME
/// state). `coords` is the current state's per-atom coordinate matrix
/// (`LatentCoordValues::as_matrix()`). Atoms whose coordinate shape drifted
/// from the reference record nothing (never on this fixture: the screen's
/// reduction reparametrizes the DECODER basis, not the latent coordinates).
pub(crate) fn record_iterate_displacements(iteration: usize, coords: &[Array2<f64>]) {
    PROBE.with(|probe| {
        let mut state = probe.borrow_mut();
        if !state.armed {
            return;
        }
        if state.displacement_reference.is_none() {
            return;
        }
        let round = state.iterate_round;
        let mut records: Vec<DisplacementObservation> = Vec::with_capacity(coords.len() * 8);
        for (atom_idx, now) in coords.iter().enumerate() {
            let reference_atom = state
                .displacement_reference
                .as_ref()
                .and_then(|reference| reference.get(atom_idx));
            let Some(reference_atom) = reference_atom else {
                continue;
            };
            if now.dim() != reference_atom.dim() {
                continue;
            }
            for row in 0..now.nrows() {
                let mut d2 = 0.0_f64;
                for axis in 0..now.ncols() {
                    let delta = now[[row, axis]] - reference_atom[[row, axis]];
                    d2 += delta * delta;
                }
                records.push(DisplacementObservation {
                    round,
                    iteration,
                    atom_idx,
                    row,
                    distance: d2.sqrt(),
                });
            }
        }
        state.displacement_observations.extend(records);
    });
}

/// Record the round's EXIT displacement read (after the loop, before the
/// incumbent restore and the #1026 polish) — the coordinate counterpart of
/// `record_exit_grams`.
pub(crate) fn record_exit_displacements(coords: &[Array2<f64>]) {
    record_iterate_displacements(EXIT_ITERATION, coords);
}

/// Begin a `reduce_atoms_to_data_supported_rank` call on the arming thread.
/// Called from inside the production function (cfg(test) only), AFTER the
/// `p == 0 || beta_dim == 0` early return, so a counted call is one that
/// actually accumulates grams.
pub(crate) fn begin_call() {
    PROBE.with(|probe| {
        let mut state = probe.borrow_mut();
        if state.armed {
            state.call_index += 1;
        }
    });
}

/// Record one atom's screen read for the CURRENT call on the arming thread.
/// Called from inside the plan closure (cfg(test) only), after the
/// eigendecomposition — the eigenvalues are exactly the operand the screen
/// thresholded. Atoms the closure bails on before the eigendecomposition
/// (zero width, gram-dimension mismatch, failed eigh) record nothing.
pub(crate) fn record_atom(
    atom_idx: usize,
    basis_size: usize,
    evals: &[f64],
    retained: usize,
    fired: bool,
) {
    PROBE.with(|probe| {
        let mut state = probe.borrow_mut();
        if !state.armed {
            return;
        }
        let mut sorted = evals.to_vec();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let call_index = state.call_index;
        state.observations.push(ScreenObservation {
            call_index,
            atom_idx,
            basis_size,
            retained,
            fired,
            evals: sorted,
        });
    });
}

// ---- #4611 — the SUPPRESSION switch (12-07), the one MUTATING stream ----
//
// The 12-03 → 12-06 instrumented walks all ran WITH the screen active, so
// the rank-2 displaced basin they converge to is the PROTOCOL's attractor
// (damped Newton + Armijo + refine re-entries + the screen's irreversible
// contraction), not necessarily the penalized objective's own optimum. This
// switch answers that: `reduce_atoms_to_data_supported_rank` still
// accumulates its grams, eigendecomposes, and records every read through the
// probe above (so the cutoff crossing is still OBSERVED, and the probe's
// `fired` flags become the guards' would-fire decisions), but it applies
// NONE of its phase-2 reparametrizations — every atom keeps its full-width
// basis and the walk's own convergence decides the basin question.
//
// The switch is a SEPARATE thread-local cell from the recorder, so arming
// and draining recorder windows cannot clear or set it by accident. The
// ONLY way it turns on is [`arm_screen_suppression`], whose returned guard
// clears it on drop — including drop-by-unwind, so a panicking test cannot
// leak a suppressed screen onto a later test reusing the pooled thread.

thread_local! {
    static SCREEN_SUPPRESSION: Cell<bool> = const { Cell::new(false) };
}

/// Arm the screen-suppression on THIS thread: subsequent
/// `reduce_atoms_to_data_supported_rank` calls on this thread (cfg(test)
/// only) compute and record their reads but apply no reduction. Returns a
/// guard that clears the switch when dropped — bind it for the window's
/// scope (`let _guard = arm_screen_suppression();`).
pub(crate) fn arm_screen_suppression() -> ScreenSuppressionGuard {
    SCREEN_SUPPRESSION.with(|cell| cell.set(true));
    ScreenSuppressionGuard { _private: () }
}

/// Whether the screen's reduction is suppressed on this thread — the cheap
/// gate `reduce_atoms_to_data_supported_rank` checks (cfg(test) only) before
/// applying its phase-2 reparametrizations. One thread-local read.
pub(crate) fn screen_suppression_armed() -> bool {
    SCREEN_SUPPRESSION.with(|cell| cell.get())
}

/// RAII clear for the screen-suppression switch. See
/// [`arm_screen_suppression`] — dropping the guard (normally or by unwind)
/// restores the screen's ordinary behavior on this thread.
#[derive(Debug)]
pub(crate) struct ScreenSuppressionGuard {
    _private: (),
}

impl Drop for ScreenSuppressionGuard {
    fn drop(&mut self) {
        SCREEN_SUPPRESSION.with(|cell| cell.set(false));
    }
}
