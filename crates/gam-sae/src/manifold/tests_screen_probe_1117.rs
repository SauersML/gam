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
//! test asserts this).
//!
//! Thread discipline: the recorder is THREAD-LOCAL, so it only captures calls
//! made on the arming test's own thread — concurrently running tests on other
//! threads never record. The screen's per-atom plan phase takes its parallel
//! branch only at `n_atoms >= SAE_LOSS_PARALLEL_ROW_MIN` (64, term.rs:21);
//! the two-atom fixtures run it serially on the calling thread, so every
//! observation of a fixture evaluation lands here, in atom order, on the
//! arming thread.
//!
//! Naming follows the ban-scanner exemption (see `mod.rs`): a bare `mod` with
//! a `tests_` name under `#[cfg(test)]`.

use std::cell::RefCell;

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
    /// this atom).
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
}

thread_local! {
    static PROBE: RefCell<ProbeState> = RefCell::new(ProbeState::default());
}

/// Arm the recorder on THIS thread and discard any prior window. Observations
/// from other threads are never captured (thread-local state).
pub(crate) fn arm() {
    PROBE.with(|probe| {
        *probe.borrow_mut() = ProbeState {
            armed: true,
            call_index: 0,
            observations: Vec::new(),
        };
    });
}

/// Disarm and drain the window: every observation recorded on this thread
/// since the matching `arm()`, in call order.
pub(crate) fn take() -> Vec<ScreenObservation> {
    PROBE.with(|probe| {
        let mut state = probe.borrow_mut();
        state.armed = false;
        state.call_index = 0;
        std::mem::take(&mut state.observations)
    })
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
