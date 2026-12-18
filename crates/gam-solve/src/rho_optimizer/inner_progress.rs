use super::*;

/// Inner-PIRLS progress channel between the outer loop and the inner solver.
///
/// Every inner solve runs to its residual-based forcing tolerance under the
/// full `pirls_max_iterations` budget (#3536): the outer loop never truncates
/// the inner Newton by an iteration count. The inner solver
/// (`execute_pirls_if_needed`) writes back `last_iters` / `last_converged`
/// after each solve so the outer certificate can refuse a stationarity claim
/// taken at a non-converged inner mode.
///
/// All atomics are owned by `RemlObjectiveState`; the bridges hold `Arc`
/// clones. `last_iters == 0` means "no inner solve has reported yet".
#[derive(Clone, Debug)]
pub(crate) struct InnerProgressFeedback {
    /// Count of accepted outer steps observed via the `OuterAcceptObserver`
    /// plugged into `opt`'s solver. Routes that see trial-and-rejection probing
    /// (ARC dense, matrix-free TR) count only accepted steps here; the
    /// custom-family joint path reads it to key its warm start (#2668).
    pub accepted_iter: Arc<AtomicUsize>,
    pub last_iters: Arc<AtomicUsize>,
    pub last_converged: Arc<AtomicBool>,
}
