use crate::host_memory_pool::{HostLease, HostMemoryPool, warn_host_pool_unusable};
pub use crate::cgroup_memory::CgroupMemory;
use crate::cgroup_memory::detect_cgroup_memory;

/// The byte target of one streamed chunk of rows (8 MiB), a `const` so that compile-time
/// consumers (device tile geometry) agree with [`ResourcePolicy::default_library`].
///
/// **The value is unmeasured.** No cache level, throughput or cost of being wrong stands
/// behind it; only the need for one copy does (#2704). Whoever retunes it overrides no
/// derived budget.
///
/// Size chunks with [`rows_for_target_bytes`]. `tests/test_source_rules.py` finds other
/// spellings of 8 MiB: import this constant, or derive from it under a name.
pub const LIBRARY_ROW_CHUNK_TARGET_BYTES: usize = 8 * 1024 * 1024;

/// Rows per streamed `rows × cols` `f64` chunk: near the row-chunk target, at least 512 so a
/// wide design still makes useful BLAS-3 progress per block, at most `n_rows`, and never zero
/// because consumers stride by it. CPU and GPU kernels share this one rule (#2469, #2704).
pub fn byte_balanced_row_chunk(cols: usize, n_rows: usize) -> usize {
    const MIN_CHUNK_ROWS: usize = 512;
    let bytes_per_row = cols.max(1) * std::mem::size_of::<f64>();
    (LIBRARY_ROW_CHUNK_TARGET_BYTES / bytes_per_row)
        .max(MIN_CHUNK_ROWS)
        .min(n_rows.max(1))
}

#[derive(Clone, Debug)]
pub struct ResourcePolicy {
    pub max_single_materialization_bytes: usize,
    pub max_operator_cache_bytes: usize,
    pub max_owned_data_cache_bytes: usize,
    pub row_chunk_target_bytes: usize,
    pub derivative_storage_mode: DerivativeStorageMode,
}

pub const OWNED_DATA_CACHE_MAX_ENTRIES: usize = 2;

/// Share of this process's memory **capacity** the governor hands out: 3/4.
///
/// The ledger sees only the large, planned allocations that go through
/// [`MemoryGovernor::try_reserve`]. Allocator slack, thread stacks, code and small temporaries
/// live in the remaining quarter. Why of capacity and not of free space: see `budget_of`.
const GOVERNOR_BUDGET_NUMERATOR: u128 = 3;
const GOVERNOR_BUDGET_DENOMINATOR: u128 = 4;

/// What the host and the control groups around this process say about memory.
///
/// Two questions have two answers. **Available** is the free space right now: it moves
/// with everything else on the machine. **Capacity** is what this process could ever
/// address: the host's total or a control group's limit, whichever is less. It does not
/// move, so a choice of route reads capacity, and only a guard immediately before an
/// allocation reads available (#2684).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryAvailability {
    host_available_bytes: u64,
    host_total_bytes: u64,
    cgroup: Option<CgroupMemory>,
}

impl MemoryAvailability {
    pub(crate) fn from_observation(
        host_available_bytes: u64,
        host_total_bytes: u64,
        cgroup: Option<CgroupMemory>,
    ) -> Self {
        Self {
            host_available_bytes,
            host_total_bytes,
            cgroup,
        }
    }

    pub fn capacity_bytes(&self) -> u64 {
        // A torn read can report more available than there is in total.
        let host = self.host_total_bytes.max(self.host_available_bytes);
        self.cgroup.map_or(host, |group| group.limit_bytes.min(host))
    }

    pub fn available_bytes(&self) -> u64 {
        self.cgroup.map_or(self.host_available_bytes, |group| {
            group.available_bytes.min(self.host_available_bytes)
        })
    }

    /// Whether no control group limits this process below the host's total. Then nothing
    /// outside gam bounds the sum of the gam processes, and they share one budget (see
    /// [`crate::host_memory_pool`]).
    pub fn capacity_is_host_bounded(&self) -> bool {
        let host = self.host_total_bytes.max(self.host_available_bytes);
        self.cgroup.is_none_or(|group| group.limit_bytes >= host)
    }
}

impl std::fmt::Display for MemoryAvailability {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "{} of {} bytes free on the host",
            self.host_available_bytes, self.host_total_bytes
        )?;
        self.cgroup.map_or(Ok(()), |group| {
            write!(
                formatter,
                ", {} of {} in its control group",
                group.available_bytes, group.limit_bytes
            )
        })
    }
}

/// Read the host's and the cgroup's memory **now**.
///
/// Every call refreshes `sysinfo` and re-reads the cgroup files, and the answer moves with the
/// whole machine. Use it only as a guard immediately before an allocation. Whatever picks a
/// route or sizes a plan reads [`process_memory_availability`]: a route taken from a moving
/// quantity makes the fitted answer depend on what else the machine was doing (SPEC-20).
pub fn resample_memory_availability() -> MemoryAvailability {
    let (available, total) = host_memory_now();
    MemoryAvailability::from_observation(available, total, detect_cgroup_memory())
}

/// The host's available and total bytes, read now.
pub(crate) fn host_memory_now() -> (u64, u64) {
    static SYSTEM: OnceLock<Mutex<sysinfo::System>> = OnceLock::new();
    let system = SYSTEM.get_or_init(|| Mutex::new(sysinfo::System::new()));
    let mut system = system.lock().expect("sysinfo system mutex poisoned");
    system.refresh_memory();
    (system.available_memory(), system.total_memory())
}

/// The process's memory availability: **one** observation, taken once and shared by every
/// planner.
///
/// It is the reading the [`MemoryGovernor`] sized its budget from, so a planner that admits a
/// plan and the governor that accounts for it agree on how much memory there is. It is constant,
/// so a route chosen from it is reproducible, and it costs no system call, so it can sit in an
/// inner loop.
pub fn process_memory_availability() -> &'static MemoryAvailability {
    &MemoryGovernor::global().ledger.availability
}

/// The process's budget: 3/4 of its capacity. It bounds both what this process may hold
/// at once and what a single allocation may ask for, so a route chosen from the budget can
/// be refused later only because of another live reservation.
///
/// Not of *available* memory: that would make a fit's verdict depend on what else runs on
/// the machine (#2684, #2702).
fn budget_of(availability: &MemoryAvailability) -> usize {
    let budget = u128::from(availability.capacity_bytes()) * GOVERNOR_BUDGET_NUMERATOR
        / GOVERNOR_BUDGET_DENOMINATOR;
    usize::try_from(budget).unwrap_or(usize::MAX)
}

/// Who held the ledger's reserved bytes when a [`MemoryReservationError::BudgetExceeded`]
/// was measured (#4565).
///
/// The ledger is process-wide, so without a name a caller refused because of a neighbour reads
/// like a caller whose own request is too large. The largest holder is named because its release
/// would change the verdict most.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DominantHolder {
    /// No reservation was live: the request alone does not fit the budget.
    Unheld,
    /// The largest live reservation.
    Held {
        /// The context it was taken under.
        context: Box<str>,
        /// Its share of the `reserved_bytes` the refusal reports.
        bytes: usize,
    },
}

impl std::fmt::Display for DominantHolder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unheld => f.write_str(
                "nothing else holds the ledger, so this request alone exceeds the budget",
            ),
            Self::Held { context, bytes } => write!(
                f,
                "the largest live reservation is '{context}' holding {bytes} bytes"
            ),
        }
    }
}

/// Refusal from [`MemoryGovernor::try_reserve`], with the ledger's evidence.
///
/// It is a routing signal, not an abort: the allocation does not fit the joint budget, and the
/// caller takes a chunked or matrix-free strategy.
#[derive(Debug, Clone, thiserror::Error, PartialEq, Eq)]
pub enum MemoryReservationError {
    #[error(
        "{context}: cannot reserve {requested_bytes} bytes; {reserved_bytes} of {budget_bytes} bytes already reserved process-wide ({dominant_holder}); detected availability: {availability}"
    )]
    BudgetExceeded {
        context: Box<str>,
        requested_bytes: usize,
        reserved_bytes: usize,
        budget_bytes: usize,
        dominant_holder: DominantHolder,
        availability: MemoryAvailability,
    },

    #[error(
        "{context}: dense allocation size overflow for {copies} copies of a {nrows}x{ncols} f64 matrix"
    )]
    SizeOverflow {
        context: Box<str>,
        nrows: usize,
        ncols: usize,
        copies: usize,
    },
}

#[derive(Debug)]
struct GovernorLedger {
    budget_bytes: usize,
    availability: MemoryAvailability,
    reserved_bytes: std::sync::atomic::AtomicUsize,
    /// Context and bytes of every live reservation, keyed by the id its [`MemoryReservation`]
    /// carries and removes on drop; `reserved_bytes` is their sum (#4565). Written once per
    /// reservation and once per drop, as often as `reserved_bytes` itself.
    holders: std::sync::Mutex<std::collections::BTreeMap<u64, (Box<str>, usize)>>,
    /// Source of the keys. An id is never reused, so a drop cannot remove a later
    /// reservation's entry.
    next_holder: std::sync::atomic::AtomicU64,
    /// The lease on the host-wide pool, present exactly when no cgroup bounds the sum of the gam
    /// processes. It never changes a verdict, only when an admitted reservation may proceed
    /// ([`crate::host_memory_pool`]).
    host: Option<HostLease>,
}

impl GovernorLedger {
    /// The largest live reservation, for a refusal to name.
    ///
    /// A poisoned map is read all the same: it has no invariant that a panicking holder could
    /// have left half broken.
    fn dominant_holder(&self) -> DominantHolder {
        let guard = self
            .holders
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.values().max_by_key(|(_, bytes)| *bytes).map_or(
            DominantHolder::Unheld,
            |(context, bytes)| DominantHolder::Held {
                context: context.clone(),
                bytes: *bytes,
            },
        )
    }

    /// Record `bytes` just taken under `context` and return the entry's id.
    fn register(&self, context: &str, bytes: usize) -> u64 {
        let id = self
            .next_holder
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.holders
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(id, (context.into(), bytes));
        id
    }

    fn deregister(&self, id: u64) {
        self.holders
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&id);
    }

    fn new(
        budget_bytes: usize,
        availability: MemoryAvailability,
        host: Option<HostLease>,
    ) -> Self {
        Self {
            budget_bytes,
            availability,
            reserved_bytes: std::sync::atomic::AtomicUsize::new(0),
            holders: std::sync::Mutex::new(std::collections::BTreeMap::new()),
            next_holder: std::sync::atomic::AtomicU64::new(0),
            host,
        }
    }
}

/// The pool a process with `availability` joins: `open(budget)` when its capacity is the
/// host's own total, none under a cgroup limit, which already bounds the job's processes.
fn host_pool_for(
    availability: &MemoryAvailability,
    open: impl FnOnce(u64) -> std::io::Result<HostMemoryPool>,
) -> Option<HostMemoryPool> {
    if !availability.capacity_is_host_bounded() {
        return None;
    }
    let budget = u64::try_from(budget_of(availability)).unwrap_or(u64::MAX);
    open(budget)
        .map_err(|error| warn_host_pool_unusable(&error))
        .ok()
}


/// Byte accounting for the large allocations of this process.
///
/// Every large planned allocation (dense design, covariance block, sampler design) reserves its
/// bytes on one shared ledger with [`try_reserve`](Self::try_reserve) and holds the returned
/// [`MemoryReservation`] while it lives. Allocations that are each acceptable therefore cannot
/// exceed memory together: the request that would pass the budget gets a
/// [`MemoryReservationError`] and takes a chunked or matrix-free route. The route follows from
/// predicted live bytes against the remaining budget, not from thresholds on rows or columns.
///
/// The budget is set once, from the capacity: see `budget_of`.
#[derive(Debug, Clone)]
pub struct MemoryGovernor {
    ledger: Arc<GovernorLedger>,
}

impl MemoryGovernor {
    /// The process-wide governor. Memory is observed once, on first use, and
    /// [`process_memory_availability`] hands out the same observation.
    ///
    /// When capacity is the host's own total ([`MemoryAvailability::capacity_is_host_bounded`]),
    /// the ledger is covered by the pool that all gam processes of the user share
    /// ([`crate::host_memory_pool`]). Under a cgroup limit it is process-local.
    pub fn global() -> &'static MemoryGovernor {
        static GLOBAL: OnceLock<MemoryGovernor> = OnceLock::new();
        GLOBAL.get_or_init(|| {
            let availability = resample_memory_availability();
            let pool = host_pool_for(&availability, HostMemoryPool::open_default);
            MemoryGovernor::for_process(availability, pool)
        })
    }

    /// The governor of a process with `availability`, covered by `pool` when one is given.
    pub(crate) fn for_process(
        availability: MemoryAvailability,
        pool: Option<HostMemoryPool>,
    ) -> Self {
        Self {
            ledger: Arc::new(GovernorLedger::new(
                budget_of(&availability),
                availability,
                pool.map(HostLease::new),
            )),
        }
    }

    /// A governor that admits `budget_bytes`, to exercise admission against a budget the host's
    /// memory does not set. It never joins the host-wide pool.
    pub fn with_budget_bytes(budget_bytes: usize) -> Self {
        Self {
            ledger: Arc::new(GovernorLedger::new(
                budget_bytes,
                resample_memory_availability(),
                None,
            )),
        }
    }

    pub(crate) fn reserved_bytes(&self) -> usize {
        self.ledger
            .reserved_bytes
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Budget less what *this process* has reserved now. Only the process's own footprint moves
    /// it, which is the one thing a caller can route around.
    pub fn remaining_bytes(&self) -> usize {
        self.ledger
            .budget_bytes
            .saturating_sub(self.reserved_bytes())
    }

    /// The most one allocation may ever ask for: the whole budget. A route is chosen from
    /// this figure, which does not move; whether the allocation fits right now is
    /// [`Self::try_reserve`]'s answer.
    pub fn single_materialization_cap_bytes(&self) -> usize {
        self.ledger.budget_bytes
    }

    /// Reserve `bytes` on the joint ledger.
    ///
    /// Hold the returned [`MemoryReservation`] while the allocation lives; dropping it releases the
    /// bytes. On a refusal the caller falls back to a chunked or matrix-free strategy.
    pub fn try_reserve(
        &self,
        bytes: usize,
        context: &str,
    ) -> Result<MemoryReservation, MemoryReservationError> {
        let own = self.admit(bytes, context)?;
        // The verdict is this process's alone (#2702); the host-wide pool only decides when the
        // reservation may proceed.
        if let Some(host) = &self.ledger.host {
            host.cover(own, &self.ledger.reserved_bytes, context);
        }
        Ok(self.reservation(bytes, context))
    }

    /// Reserve `bytes` for memory the caller can do without, such as a cache entry
    /// or an idle scratch buffer: `None` where [`Self::try_reserve`] would refuse,
    /// and also where it would wait for other processes.
    pub fn try_reserve_optional(&self, bytes: usize, context: &str) -> Option<MemoryReservation> {
        let own = self.admit(bytes, context).ok()?;
        let reservation = self.reservation(bytes, context);
        let covered = self
            .ledger
            .host
            .as_ref()
            .is_none_or(|host| host.try_cover(own, &self.ledger.reserved_bytes));
        covered.then_some(reservation)
    }

    /// Add `bytes` to the ledger if the budget admits them, and return the new total.
    fn admit(&self, bytes: usize, context: &str) -> Result<usize, MemoryReservationError> {
        use std::sync::atomic::Ordering;
        self.ledger
            .reserved_bytes
            .try_update(
                // SeqCst, not AcqRel: `HostLease::release_excess` relies on this
                // increment and the lease load in `cover` being ordered against
                // its lease store and re-read of the ledger (a Dekker pair).
                Ordering::SeqCst,
                Ordering::Relaxed,
                |current| {
                    current
                        .checked_add(bytes)
                        .filter(|&next| next <= self.ledger.budget_bytes)
                },
            )
            .map(|before| before + bytes)
            .map_err(|reserved_bytes| MemoryReservationError::BudgetExceeded {
                context: context.into(),
                requested_bytes: bytes,
                reserved_bytes,
                budget_bytes: self.ledger.budget_bytes,
                // Read after the refusal is decided.
                dominant_holder: self.ledger.dominant_holder(),
                availability: self.ledger.availability.clone(),
            })
    }

    /// The owner of `bytes` that [`Self::admit`] has added to the ledger.
    fn reservation(&self, bytes: usize, context: &str) -> MemoryReservation {
        MemoryReservation {
            holder: self.ledger.register(context, bytes),
            ledger: Arc::clone(&self.ledger),
            bytes,
        }
    }

    /// Reserve a dense `nrows × ncols` `f64` matrix. A size that overflows is refused as
    /// [`MemoryReservationError::SizeOverflow`].
    pub fn try_reserve_dense_f64(
        &self,
        nrows: usize,
        ncols: usize,
        context: &str,
    ) -> Result<MemoryReservation, MemoryReservationError> {
        self.try_reserve_dense_f64_copies(nrows, ncols, 1, context)
    }

    /// Reserve `copies` simultaneous dense matrices in one atomic charge.
    pub fn try_reserve_dense_f64_copies(
        &self,
        nrows: usize,
        ncols: usize,
        copies: usize,
        context: &str,
    ) -> Result<MemoryReservation, MemoryReservationError> {
        let bytes = dense_f64_bytes(nrows, ncols)
            .and_then(|one| one.checked_mul(copies))
            .ok_or_else(|| MemoryReservationError::SizeOverflow {
                context: context.into(),
                nrows,
                ncols,
                copies,
            })?;
        self.try_reserve(bytes, context)
    }
}

/// Bytes of a dense `nrows × ncols` `f64` matrix, `None` on overflow.
pub const fn dense_f64_bytes(nrows: usize, ncols: usize) -> Option<usize> {
    match nrows.checked_mul(ncols) {
        Some(cells) => cells.checked_mul(std::mem::size_of::<f64>()),
        None => None,
    }
}

/// Bytes reserved on a [`MemoryGovernor`] ledger, released on drop. Hold it exactly as long
/// as the allocation it accounts for.
#[derive(Debug)]
#[must_use = "dropping a memory reservation immediately releases its ledger charge"]
pub struct MemoryReservation {
    ledger: Arc<GovernorLedger>,
    bytes: usize,
    /// This reservation's entry in the ledger's `holders`, removed on drop (#4565).
    holder: u64,
}

impl MemoryReservation {
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Couple this reservation to the value it accounts for.
    pub fn bind<T>(self, value: T) -> Governed<T> {
        Governed {
            value,
            reservation: self,
        }
    }
}

/// A value together with its reservation, so that the allocation cannot outlive its charge.
/// It dereferences to the value.
#[derive(Debug)]
#[must_use = "the governed value owns a live process-wide memory reservation"]
pub struct Governed<T> {
    value: T,
    reservation: MemoryReservation,
}

impl<T> Governed<T> {
    pub fn reserved_bytes(&self) -> usize {
        self.reservation.bytes()
    }
}

impl<T> std::ops::Deref for Governed<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.value
    }
}

impl<T> std::ops::DerefMut for Governed<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.value
    }
}

impl<T> AsRef<T> for Governed<T> {
    fn as_ref(&self) -> &T {
        &self.value
    }
}

impl<T> AsMut<T> for Governed<T> {
    fn as_mut(&mut self) -> &mut T {
        &mut self.value
    }
}

impl Drop for MemoryReservation {
    fn drop(&mut self) {
        self.ledger
            .reserved_bytes
            .fetch_sub(self.bytes, std::sync::atomic::Ordering::AcqRel);
        // The bytes go first: a refusal that reads between the two steps can name a holder whose
        // bytes it no longer counts (#4565).
        self.ledger.deregister(self.holder);
        if let Some(host) = &self.ledger.host {
            host.release_excess(&self.ledger.reserved_bytes);
        }
    }
}

/// The memory one outer search of a parallel multistart runs on (SPEC 10).
///
/// A multistart starts a search only once the governor has granted the search's
/// predicted working set, the bytes it takes running alone. Inside the search,
/// every choice between a cached and a streamed path reads
/// [`Self::serial_available_bytes`], the available memory read once before
/// launch, and charges what it pins to this search's own counter, out of its
/// grant. So each search takes the path it takes running alone, whatever else
/// runs beside it, and its bytes are on the ledger once.
#[derive(Debug)]
pub struct SearchLaneBudget {
    serial_available_bytes: u64,
    pinned_bytes: std::sync::atomic::AtomicU64,
    grant: std::sync::Mutex<Option<MemoryReservation>>,
}

impl SearchLaneBudget {
    /// `grant` is `None` for the one search a budget cannot admit even alone: it
    /// runs anyway, as the serial search would.
    pub fn new(serial_available_bytes: u64, grant: Option<MemoryReservation>) -> Self {
        Self {
            serial_available_bytes,
            pinned_bytes: std::sync::atomic::AtomicU64::new(0),
            grant: std::sync::Mutex::new(grant),
        }
    }

    /// Available memory as the serial search reads it, fixed before launch.
    pub fn serial_available_bytes(&self) -> u64 {
        self.serial_available_bytes
    }

    /// Bytes this search's caches hold now, out of its grant.
    pub fn pinned_bytes(&self) -> &std::sync::atomic::AtomicU64 {
        &self.pinned_bytes
    }

    pub fn granted_bytes(&self) -> usize {
        self.grant
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map_or(0, MemoryReservation::bytes)
    }

    /// Return the grant to the ledger once the search is over. Caches that
    /// outlive it (a shared store's last entries) are bounded by that store.
    pub fn release_grant(&self) {
        drop(
            self.grant
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take(),
        );
    }
}

/// Marks code paths that are structurally operator-only, where any dense fallback would be a
/// bug.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProblemHints {
    pub marginal_slope_large_scale_active: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DerivativeStorageMode {
    /// Operator-backed only; no dense fallback.
    AnalyticOperatorRequired,
    /// Allow dense materialization if under the single-materialization budget.
    MaterializeIfSmall,
}

#[derive(Clone, Debug)]
pub struct MaterializationPolicy {
    pub max_single_dense_bytes: usize,
    pub allow_operator_materialization: bool,
    pub allow_diagnostic_materialization: bool,
}

#[derive(Debug, thiserror::Error)]
pub enum MatrixMaterializationError {
    #[error(
        "{context}: dense materialization of {nrows}x{ncols} requires {bytes} bytes (limit {limit_bytes})"
    )]
    TooLarge {
        context: &'static str,
        nrows: usize,
        ncols: usize,
        bytes: usize,
        limit_bytes: usize,
    },

    #[error("{context}: operator does not implement chunked row access")]
    MissingRowChunk { context: &'static str },

    #[error("{context}: row materialization failed: {reason}")]
    RowMaterializationFailed {
        context: &'static str,
        reason: String,
    },

    #[error("{context}: materialization forbidden by policy (mode={mode:?})")]
    Forbidden {
        context: &'static str,
        mode: DerivativeStorageMode,
    },

    /// The [`MemoryGovernor`] could not reserve the bytes, or their count overflowed. Callers
    /// take a chunked or matrix-free strategy.
    #[error(transparent)]
    Reservation(#[from] MemoryReservationError),
}

pub trait ResidentBytes {
    fn resident_bytes(&self) -> usize;
}

impl ResourcePolicy {
    /// The default for general use: `MaterializeIfSmall`, so small-data families without an
    /// implicit operator work as they are, while a matrix too large for memory gets a typed
    /// refusal that forces the operator path.
    ///
    /// The byte caps all equal the governor's budget and do not move with load. They are routing
    /// thresholds, not separate budgets: what bounds the categories together, and decides whether
    /// something fits right now, is the reservation on the shared governor (#2684).
    pub fn default_library() -> Self {
        Self::for_observed_memory(process_memory_availability())
    }

    /// The default policy of a process that observes `availability`.
    ///
    /// Every scalar comes from [`MemoryAvailability::capacity_bytes`], not
    /// [`MemoryAvailability::available_bytes`]: two observations of a machine that differ only in
    /// free memory give the same policy, so a route chosen from a cap is reproducible across
    /// processes and load (#2684). Public so that a test can hold capacity fixed and vary free
    /// memory.
    pub fn for_observed_memory(availability: &MemoryAvailability) -> Self {
        let single_cap = budget_of(availability);
        Self {
            max_single_materialization_bytes: single_cap,
            max_operator_cache_bytes: single_cap,
            max_owned_data_cache_bytes: single_cap,
            row_chunk_target_bytes: LIBRARY_ROW_CHUNK_TARGET_BYTES,
            derivative_storage_mode: DerivativeStorageMode::MaterializeIfSmall,
        }
    }

    /// Reject every dense fallback: for fits that run only on operator-backed bases (large-scale
    /// Duchon/TPS, exact GAMLSS marginal slope, CTN).
    pub fn analytic_operator_required() -> Self {
        let base = Self::default_library();
        Self {
            derivative_storage_mode: DerivativeStorageMode::AnalyticOperatorRequired,
            ..base
        }
    }

    /// The policy for a problem. Its shape alone never changes the mode: that would only move a
    /// cliff in rows and columns to one in bytes. Outside structurally operator-only paths, an
    /// operation decides from its predicted live bytes against the governor's remaining budget.
    ///
    /// `hints.marginal_slope_large_scale_active` forces strict mode.
    pub fn for_problem(hints: ProblemHints) -> Self {
        if hints.marginal_slope_large_scale_active {
            return Self::analytic_operator_required();
        }
        Self::default_library()
    }

    pub const fn material_policy(&self) -> MaterializationPolicy {
        MaterializationPolicy {
            max_single_dense_bytes: self.max_single_materialization_bytes,
            allow_operator_materialization: matches!(
                self.derivative_storage_mode,
                DerivativeStorageMode::MaterializeIfSmall
            ),
            allow_diagnostic_materialization: !matches!(
                self.derivative_storage_mode,
                DerivativeStorageMode::AnalyticOperatorRequired
            ),
        }
    }
}

/// Rows of `cols` `f64` values that fit `target_bytes`, at least one.
pub const fn rows_for_target_bytes(target_bytes: usize, cols: usize) -> usize {
    let raw_bytes_per_row = cols.saturating_mul(std::mem::size_of::<f64>());
    let bytes_per_row = if raw_bytes_per_row == 0 {
        1
    } else {
        raw_bytes_per_row
    };
    let rows = target_bytes / bytes_per_row;
    if rows == 0 { 1 } else { rows }
}

/// Rows per chunk of prediction-time covariance work.
///
/// A row can keep about four `parameter_dim × local_dim` `f64` workspaces live while gradients
/// and covariance solves are assembled.
pub fn prediction_chunk_rows(parameter_dim: usize, local_dim: usize, total_rows: usize) -> usize {
    const MIN_ROWS: usize = 16;
    const MAX_ROWS: usize = 4096;

    if total_rows == 0 {
        return 1;
    }
    let live_f64_values_per_row = parameter_dim
        .max(1)
        .saturating_mul(local_dim.max(1))
        .saturating_mul(4);
    rows_for_target_bytes(
        ResourcePolicy::default_library().row_chunk_target_bytes,
        live_f64_values_per_row,
    )
    .clamp(MIN_ROWS, MAX_ROWS)
    .min(total_rows)
}

use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::sync::{Arc, Mutex, OnceLock};

/// Byte-limited LRU cache with an optional entry cap.
///
/// It evicts the least recently used entries until the resident bytes ([`ResidentBytes`]) fit
/// `max_bytes`. One entry (an n×K distance matrix) can be gigabytes, so a cap on entries alone
/// would not bound memory; it is useful for payloads of known shape, such as PC data matrices
/// shared across model blocks.
pub struct ByteLruCache<K: Eq + Hash + Clone, V> {
    inner: Mutex<ByteLruInner<K, V>>,
    /// Entry cap, if any (`0` disables caching).
    max_entries: Option<usize>,
    max_bytes: usize,
    governor: MemoryGovernor,
}

struct ByteLruInner<K, V> {
    // The reservation lies beside the value, so eviction and clear release its charge too.
    map: HashMap<K, (V, usize, MemoryReservation)>,
    order: VecDeque<K>,
    resident_bytes: usize,
}

impl<K: Eq + Hash + Clone, V: Clone + ResidentBytes> ByteLruCache<K, V> {
    pub fn new(max_bytes: usize) -> Self {
        Self::build(max_bytes, None, MemoryGovernor::global().clone())
    }

    pub fn with_max_entries(max_bytes: usize, max_entries: usize) -> Self {
        Self::build(max_bytes, Some(max_entries), MemoryGovernor::global().clone())
    }

    fn build(max_bytes: usize, max_entries: Option<usize>, governor: MemoryGovernor) -> Self {
        Self {
            inner: Mutex::new(ByteLruInner {
                map: HashMap::new(),
                order: VecDeque::new(),
                resident_bytes: 0,
            }),
            max_entries,
            max_bytes,
            governor,
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, ByteLruInner<K, V>> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn get(&self, key: &K) -> Option<V> {
        let mut g = self.lock();
        let v = g.map.get(key)?.0.clone();
        // move to the back (most recently used)
        if let Some(pos) = g.order.iter().position(|k| k == key) {
            let k = g
                .order
                .remove(pos)
                .expect("position() returned an in-bounds index into this same deque");
            g.order.push_back(k);
        }
        Some(v)
    }

    pub fn insert(&self, key: K, value: V) {
        let charge = value.resident_bytes();
        let mut g = self.lock();

        // Remove an old entry first, so the resident bytes stay right and the order reflects
        // this insertion.
        if let Some((_old, old_charge, _reservation)) = g.map.remove(&key) {
            g.resident_bytes = g.resident_bytes.saturating_sub(old_charge);
            if let Some(pos) = g.order.iter().position(|k| k == &key) {
                g.order.remove(pos);
            }
        }

        if charge > self.max_bytes {
            return;
        }

        if let Some(max_entries) = self.max_entries {
            if max_entries == 0 {
                return;
            }
            while g.map.len() >= max_entries {
                if let Some(evict_key) = g.order.pop_front() {
                    if let Some((_v, c, _reservation)) = g.map.remove(&evict_key) {
                        g.resident_bytes = g.resident_bytes.saturating_sub(c);
                    }
                } else {
                    break;
                }
            }
        }

        while g.resident_bytes + charge > self.max_bytes {
            if let Some(evict_key) = g.order.pop_front() {
                if let Some((_v, c, _reservation)) = g.map.remove(&evict_key) {
                    g.resident_bytes = g.resident_bytes.saturating_sub(c);
                }
            } else {
                break;
            }
        }

        let Some(reservation) = self
            .governor
            .try_reserve_optional(charge, "ByteLruCache resident entry")
        else {
            return;
        };
        g.map.insert(key.clone(), (value, charge, reservation));
        g.order.push_back(key);
        g.resident_bytes = g.resident_bytes.saturating_add(charge);
    }

    pub fn resident_bytes(&self) -> usize {
        self.lock().resident_bytes
    }

    pub const fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn len(&self) -> usize {
        self.lock().map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&self) {
        let mut g = self.lock();
        g.map.clear();
        g.order.clear();
        g.resident_bytes = 0;
    }
}

impl<K: Eq + Hash + Clone, V: Clone + ResidentBytes> std::fmt::Debug for ByteLruCache<K, V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ByteLruCache")
            .field("resident_bytes", &self.resident_bytes())
            .field("max_bytes", &self.max_bytes)
            .field("max_entries", &self.max_entries)
            .finish()
    }
}

/// The dense footprint of the array. Every `Arc` on one allocation reports the full size, so a
/// value held twice is counted twice: the conservative side for a cache.
impl ResidentBytes for Arc<ndarray::Array2<f64>> {
    fn resident_bytes(&self) -> usize {
        std::mem::size_of::<f64>()
            .saturating_mul(self.nrows())
            .saturating_mul(self.ncols())
    }
}

/// Lazily initialized cache that is safe inside a rayon `par_iter`.
///
/// `std::sync::OnceLock::get_or_init` parks racing threads until the leader's closure returns.
/// If that closure starts a nested `into_par_iter`, the parked threads are missing as rayon
/// workers and the leader waits for chunks nobody can run: a deadlock.
///
/// Here the value is computed outside any lock. Racers may compute it twice; the first to
/// publish wins and the others drop theirs. Use it whenever the closure runs rayon work and the
/// cache may be entered from inside another `par_iter`.
pub struct RayonSafeOnce<T> {
    slot: std::sync::OnceLock<T>,
}

impl<T> RayonSafeOnce<T> {
    pub const fn new() -> Self {
        Self {
            slot: std::sync::OnceLock::new(),
        }
    }

    #[inline]
    pub fn get(&self) -> Option<&T> {
        self.slot.get()
    }

    /// The cached value, computed by `init` if absent. `init` runs without a lock, possibly on
    /// several workers at once.
    pub fn get_or_compute<F>(&self, init: F) -> &T
    where
        F: FnOnce() -> T,
    {
        if let Some(v) = self.slot.get() {
            return v;
        }
        let candidate = init();
        if self.slot.set(candidate).is_err() {
            log::trace!(
                "RayonSafeOnce: a concurrent initializer won the race; \
                 keeping its value and discarding this candidate"
            );
        }
        self.slot
            .get()
            .expect("RayonSafeOnce slot populated by set() above")
    }
}

impl<T> Default for RayonSafeOnce<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Clone> Clone for RayonSafeOnce<T> {
    fn clone(&self) -> Self {
        let cloned = Self::new();
        if let Some(value) = self.slot.get() {
            // The slot is empty, so the initializer always runs. `set(..).expect(..)` would
            // demand `T: Debug` for a panic that cannot happen.
            cloned.slot.get_or_init(|| value.clone());
        }
        cloned
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for RayonSafeOnce<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RayonSafeOnce")
            .field("slot", &self.slot.get())
            .finish()
    }
}

#[cfg(test)]
mod byte_lru_tests {
    use super::*;

    fn cache_test_governor(budget_bytes: usize) -> MemoryGovernor {
        let available_bytes = (budget_bytes as u128 * GOVERNOR_BUDGET_DENOMINATOR)
            .div_ceil(GOVERNOR_BUDGET_NUMERATOR);
        let available_bytes =
            u64::try_from(available_bytes).expect("test cache budget must fit in u64");
        MemoryGovernor::for_process(
            MemoryAvailability::from_observation(
                available_bytes,
                available_bytes,
                None,
            ),
            None,
        )
    }

    /// Fixed-charge value so byte-budget arithmetic in the tests is exact.
    #[derive(Clone, PartialEq, Debug)]
    struct Payload(u64);
    impl ResidentBytes for Payload {
        fn resident_bytes(&self) -> usize {
            8
        }
    }

    #[test]
    fn round_trips_and_evicts_by_bytes() {
        // 3 entries' worth of budget.
        let cache: ByteLruCache<u64, Payload> =
            ByteLruCache::build(24, None, cache_test_governor(24));
        for k in 0..3 {
            cache.insert(k, Payload(k));
        }
        assert_eq!(cache.len(), 3);
        assert_eq!(cache.resident_bytes(), 24);
        // Touch key 0 so it is most-recently-used, then overflow by one.
        assert_eq!(cache.get(&0), Some(Payload(0)));
        cache.insert(3, Payload(3));
        // Key 1 (now least-recently-used) is evicted; 0 survives the touch.
        assert_eq!(cache.len(), 3);
        assert_eq!(cache.get(&1), None);
        assert_eq!(cache.get(&0), Some(Payload(0)));
        assert_eq!(cache.get(&3), Some(Payload(3)));
    }

    #[test]
    fn zero_entry_budget_disables_caching() {
        let single: ByteLruCache<u64, Payload> = ByteLruCache::with_max_entries(1 << 20, 0);
        single.insert(7, Payload(7));
        assert_eq!(single.get(&7), None);
    }
}

#[cfg(test)]
mod resource_policy_tests {
    use super::*;

    /// At least one row, and no division by the width of a table without columns.
    #[test]
    fn a_chunk_holds_the_rows_that_fit_its_bytes_and_at_least_one() {
        for (bytes, cols, rows) in [(8, 1, 1), (80, 1, 10), (128, 4, 4), (0, 1, 1), (100, 0, 100)] {
            assert_eq!(rows_for_target_bytes(bytes, cols), rows, "{bytes} bytes, {cols} columns");
        }
    }

    #[test]
    fn prediction_chunks_share_the_byte_budget_and_end_with_the_data() {
        assert_eq!(prediction_chunk_rows(1024, 1, 100_000), 256);
        assert_eq!(prediction_chunk_rows(32, 2, 100_000), 4096);
        assert_eq!(prediction_chunk_rows(1, 1, 7), 7);
        assert_eq!(prediction_chunk_rows(1, 1, 0), 1);
    }

    #[test]
    fn only_the_large_marginal_slope_problem_forbids_dense_operators() {
        for large in [false, true] {
            let hints = ProblemHints { marginal_slope_large_scale_active: large };
            let policy = ResourcePolicy::for_problem(hints).material_policy();
            assert_eq!(policy.allow_operator_materialization, !large);
            assert_eq!(policy.allow_diagnostic_materialization, !large);
        }
    }

    #[test]
    fn without_a_cgroup_limit_the_host_bounds_the_ledger_2317() {
        let availability = MemoryAvailability::from_observation(2_430_926_848, 4_000_000_000, None);
        assert_eq!(availability.available_bytes(), 2_430_926_848);
        assert_eq!(availability.capacity_bytes(), 4_000_000_000);
        let governor = MemoryGovernor::for_process(availability, None);
        assert_eq!(governor.remaining_bytes(), 3_000_000_000);
        assert_eq!(governor.single_materialization_cap_bytes(), 3_000_000_000);
        let reservation = governor
            .try_reserve(3_000_000_000, "host budget")
            .unwrap();
        assert_eq!(governor.remaining_bytes(), 0);
        assert!(matches!(
            governor.try_reserve(1, "one byte beyond the host budget"),
            Err(MemoryReservationError::BudgetExceeded { .. })
        ));
        drop(reservation);
        assert_eq!(governor.remaining_bytes(), 3_000_000_000);
    }
}

/// What a process may reserve follows from the capacity of its job, never from what else
/// is charged to it at the moment (#2684, #2702).
#[cfg(test)]
mod governor_budget_is_capacity_determined_2702_tests {
    use super::*;

    /// A job of a few GB on a compute node with hundreds of GB free.
    const HOST_AVAILABLE_BYTES: u64 = 448_648_040_448;
    const HOST_TOTAL_BYTES: u64 = 527_799_400 * 1024;

    #[test]
    fn a_cgroup_at_its_limit_moves_neither_the_budget_nor_the_materialization_cap_2684_2702() {
        const LIMIT: u64 = 6 * 1024 * 1024 * 1024;
        const DESIGN_BYTES: usize = 300 * 12 * 8;
        let budget = LIMIT as usize / 4 * 3;
        // The incident reading had 53,248 bytes available in a 6 GiB job.
        // Also cover a fully charged job and an idle one: only availability
        // changes. These reserve ledger entries, never actual GiB allocations.
        for charged in [0, LIMIT - 53_248, LIMIT] {
            let availability = crate::test_support::simulated_cgroup_memory_environment(
                HOST_AVAILABLE_BYTES,
                HOST_TOTAL_BYTES,
                LIMIT,
                charged,
            );
            assert_eq!(availability.available_bytes(), LIMIT - charged);
            assert_eq!(availability.capacity_bytes(), LIMIT);
            let governor = MemoryGovernor::for_process(availability, None);
            assert_eq!(governor.remaining_bytes(), budget);
            assert_eq!(governor.single_materialization_cap_bytes(), budget);
            assert!(governor.single_materialization_cap_bytes() > DESIGN_BYTES);
            assert!(matches!(
                governor.try_reserve(8 << 30, "larger than the job"),
                Err(MemoryReservationError::BudgetExceeded { budget_bytes, .. })
                    if budget_bytes == budget
            ));
            let chunk = governor
                .try_reserve_dense_f64_copies(64, 1, 2, "coefficient-SE solve chunk")
                .expect("the incident's 1,024-byte chunk fits at every ambient load");
            assert_eq!(chunk.bytes(), 1_024);
            assert_eq!(governor.remaining_bytes(), budget - 1_024);
            assert_eq!(governor.single_materialization_cap_bytes(), budget);
            drop(chunk);
            assert_eq!(governor.remaining_bytes(), budget);
        }
        // A governor that always grants requests must fail this control.
        let tiny = crate::test_support::simulated_cgroup_memory_environment(
            HOST_AVAILABLE_BYTES,
            HOST_TOTAL_BYTES,
            1_024,
            0,
        );
        let governor = MemoryGovernor::for_process(tiny, None);
        assert_eq!(governor.single_materialization_cap_bytes(), 768);
        assert!(matches!(
            governor.try_reserve(DESIGN_BYTES, "300 by 12 design"),
            Err(MemoryReservationError::BudgetExceeded { .. })
        ));
    }
}

/// gam#4565: the ledger is process-wide, so a refusal must say whose bytes refused it.
#[cfg(test)]
mod dominant_holder_tests {
    use super::{DominantHolder, MemoryGovernor, MemoryReservationError};

    /// The holder a refusal names, and the text of the refusal.
    fn refuse(governor: &MemoryGovernor, bytes: usize, context: &str) -> (DominantHolder, String) {
        let refused = governor.try_reserve(bytes, context).expect_err(context);
        let text = refused.to_string();
        match refused {
            MemoryReservationError::BudgetExceeded { dominant_holder, .. } => (dominant_holder, text),
            other => panic!("{context}: expected a budget refusal, got {other:?}"),
        }
    }

    /// A caller whose own request is too large names nobody; one refused because of a
    /// neighbour names the neighbour, in the error and in its text.
    #[test]
    fn a_refusal_names_the_holder_that_caused_it_and_not_the_caller() {
        let governor = MemoryGovernor::with_budget_bytes(1_000);
        let (holder, _) = refuse(&governor, 1_001, "a request larger than the whole budget");
        assert_eq!(holder, DominantHolder::Unheld);
        let neighbour = governor.try_reserve(900, "the neighbour").expect("the neighbour fits");
        let (holder, text) = refuse(&governor, 200, "a tiny read");
        assert_eq!(holder, DominantHolder::Held { context: "the neighbour".into(), bytes: 900 });
        for part in ["a tiny read", "the neighbour", "holding 900 bytes"] {
            assert!(text.contains(part), "{part} is missing: {text}");
        }
        drop(neighbour);
        let admitted = governor.try_reserve(200, "a tiny read").expect("the bytes are free again");
        assert_eq!(admitted.bytes(), 200);
    }

    /// The holder named is the largest live one, not the first or the most recent.
    #[test]
    fn the_named_holder_is_the_largest_live_reservation() {
        let governor = MemoryGovernor::with_budget_bytes(1_000);
        let small = governor.try_reserve(100, "the small holder").expect("fits");
        let large = governor.try_reserve(700, "the large holder").expect("fits");
        let (holder, _) = refuse(&governor, 500, "the refused caller");
        assert_eq!(holder, DominantHolder::Held { context: "the large holder".into(), bytes: 700 });
        drop(large);
        let (holder, _) = refuse(&governor, 950, "the refused caller");
        assert_eq!(holder, DominantHolder::Held { context: "the small holder".into(), bytes: 100 });
        drop(small);
    }
}

/// The host-wide pool as the governor uses it: selection by capacity
/// provenance, leasing, and — across real processes — serialization and
/// reclamation of crashed holders.
#[cfg(test)]
mod host_pool_process_tests {
    use super::*;
    use std::path::Path;
    use std::process::{Child, Command, Stdio};

    /// The pool the child processes share: tiny, so no test touches real memory.
    const POOL_BUDGET: usize = 3_000_000;
    /// 60% of the pool: any two leases together exceed it.
    const SIXTY_PERCENT: usize = POOL_BUDGET / 10 * 6;

    /// An observation whose governor budget is exactly [`POOL_BUDGET`].
    fn host_availability() -> MemoryAvailability {
        let capacity = (POOL_BUDGET as u64) / 3 * 4;
        MemoryAvailability::from_observation(capacity, capacity, None)
    }

    fn governor_on(directory: &Path) -> MemoryGovernor {
        let availability = host_availability();
        let pool = host_pool_for(&availability, |budget| {
            assert_eq!(budget, POOL_BUDGET as u64);
            HostMemoryPool::open_in(directory, "pool", budget)
        });
        assert!(pool.is_some(), "a host-bounded observation joins the pool");
        MemoryGovernor::for_process(availability, pool)
    }

    fn pool_on(directory: &Path) -> HostMemoryPool {
        HostMemoryPool::open_in(directory, "pool", POOL_BUDGET as u64).expect("open pool")
    }

    #[test]
    fn a_binding_cgroup_ceiling_keeps_the_ledger_process_local() {
        const HOST_TOTAL: u64 = 64 << 30;
        let job = crate::test_support::simulated_cgroup_memory_environment(
            HOST_TOTAL,
            HOST_TOTAL,
            8 << 30,
            1 << 30,
        );
        assert!(!job.capacity_is_host_bounded());
        let opened = std::cell::Cell::new(false);
        assert!(
            host_pool_for(&job, |_| {
                opened.set(true);
                Err(std::io::Error::other("must not be opened"))
            })
            .is_none()
        );
        assert!(!opened.get(), "a cgroup-bounded process never touches the pool");
        // Its budget comes from the job, its verdicts from its own ledger.
        let governor = MemoryGovernor::for_process(job, None);
        assert_eq!(governor.remaining_bytes(), (8usize << 30) / 4 * 3);
        assert!(governor.ledger.host.is_none());
        // A limit at or above the host's total does not bind: the host does.
        let loose = crate::test_support::simulated_cgroup_memory_environment(
            HOST_TOTAL,
            HOST_TOTAL,
            HOST_TOTAL,
            0,
        );
        assert!(loose.capacity_is_host_bounded());
        assert!(host_availability().capacity_is_host_bounded());
    }

    #[test]
    fn reservations_inside_the_lease_touch_nothing_and_the_lease_returns_at_zero() {
        let directory = tempfile::tempdir().expect("tempdir");
        let governor = governor_on(directory.path());
        let pool = pool_on(directory.path());
        let quantum = POOL_BUDGET / 1024;
        let first = governor.try_reserve(10, "small entry").expect("fits");
        assert_eq!(pool.snapshot().expect("snapshot").held_bytes, quantum as u64);
        let second = governor.try_reserve(10, "another small entry").expect("fits");
        assert_eq!(
            pool.snapshot().expect("snapshot").held_bytes,
            quantum as u64,
            "a reservation inside the lease does not grow it"
        );
        let large = governor.try_reserve(SIXTY_PERCENT, "large").expect("fits");
        let covering = (SIXTY_PERCENT + 20).div_ceil(quantum) * quantum;
        assert_eq!(pool.snapshot().expect("snapshot").held_bytes, covering as u64);
        drop(large);
        assert_eq!(pool.snapshot().expect("snapshot").held_bytes, quantum as u64);
        drop(first);
        drop(second);
        let snapshot = pool.snapshot().expect("snapshot");
        assert_eq!(snapshot.held_bytes, 0);
        assert!(snapshot.holders.is_empty(), "a process holding nothing leaves no record");
        let optional = governor.try_reserve_optional(SIXTY_PERCENT, "a cache entry").expect("free");
        assert_eq!(
            pool.snapshot().expect("snapshot").held_bytes,
            SIXTY_PERCENT.div_ceil(quantum) as u64 * quantum as u64
        );
        drop(optional);
        assert_eq!(pool.snapshot().expect("snapshot").held_bytes, 0);
        // The budget of the process itself still refuses.
        assert!(matches!(
            governor.try_reserve(POOL_BUDGET + 1, "beyond the budget"),
            Err(MemoryReservationError::BudgetExceeded { .. })
        ));
    }

    // ── Child processes ──────────────────────────────────────────────────────

    /// A child runs in `pool/child-{id}/`, whose order file says what to do
    /// once it holds its lease. The environment is not used to configure it.
    const CHILD_ORDER_FILE: &str = "host-pool-child-order";

    #[derive(Clone, Copy)]
    enum ChildOrder {
        /// Hold until the parent creates `pool/gate`.
        UntilGate,
        /// Hold until killed.
        Forever,
        /// Hold briefly, then release.
        Briefly,
    }

    impl ChildOrder {
        const fn word(self) -> &'static str {
            match self {
                Self::UntilGate => "gate",
                Self::Forever => "forever",
                Self::Briefly => "brief",
            }
        }
    }

    fn append_event(directory: &Path, line: &str) {
        use std::io::Write;
        let mut events = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(directory.join("events"))
            .expect("events file");
        events.write_all(format!("{line}\n").as_bytes()).expect("event");
    }

    /// Not a test of its own: the body the child processes run. Outside a
    /// child's working directory (no order file) it is a no-op.
    #[test]
    fn host_pool_child_process() {
        let working = std::env::current_dir().expect("working directory");
        let Ok(order) = std::fs::read_to_string(working.join(CHILD_ORDER_FILE)) else {
            return;
        };
        let directory = working.parent().expect("a child runs inside the pool directory");
        let id = working
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(|name| name.strip_prefix("child-"))
            .expect("child directory name")
            .to_owned();
        let governor = governor_on(directory);
        // A request beyond the budget is refused at once, whatever the pool
        // holds: refusals never wait and never depend on neighbours.
        assert!(matches!(
            governor.try_reserve(POOL_BUDGET + 1, "beyond the budget"),
            Err(MemoryReservationError::BudgetExceeded { .. })
        ));
        let held = governor
            .try_reserve(SIXTY_PERCENT, "sixty percent of the pool")
            .expect("admissible alone, so granted (after waiting), never refused");
        append_event(directory, &format!("start {id}"));
        let snapshot = pool_on(directory).snapshot().expect("snapshot");
        assert!(
            snapshot.held_bytes <= POOL_BUDGET as u64,
            "the pool is never oversubscribed: {snapshot}"
        );
        match order.trim() {
            "forever" => loop {
                std::thread::park();
            },
            "gate" => wait_until("the parent opens the gate", || directory.join("gate").exists()),
            "brief" => std::thread::sleep(std::time::Duration::from_millis(20)),
            other => panic!("unknown child order {other:?}"),
        }
        append_event(directory, &format!("end {id}"));
        drop(held);
    }

    fn spawn_child(directory: &Path, id: usize, order: ChildOrder) -> Child {
        let working = directory.join(format!("child-{id}"));
        std::fs::create_dir_all(&working).expect("child directory");
        std::fs::write(working.join(CHILD_ORDER_FILE), order.word()).expect("child order");
        let test_name = concat!(module_path!(), "::host_pool_child_process");
        let test_name = test_name.split_once("::").map_or(test_name, |(_, rest)| rest);
        Command::new(std::env::current_exe().expect("test binary"))
            .args(["--exact", test_name, "--nocapture", "--test-threads=1"])
            .current_dir(&working)
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn child test process")
    }

    fn finish(child: Child, what: &str) {
        let output = child.wait_with_output().expect("wait for child");
        assert!(
            output.status.success(),
            "{what} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    /// Test-only deadline: a broken pool must fail the test, not hang it.
    fn wait_until(what: &str, mut condition: impl FnMut() -> bool) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
        while !condition() {
            assert!(std::time::Instant::now() < deadline, "timed out waiting until {what}");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    #[test]
    fn processes_each_reserving_sixty_percent_serialize_instead_of_oversubscribing() {
        let directory = tempfile::tempdir().expect("tempdir");
        let pool = pool_on(directory.path());
        let gate = directory.path().join("gate");
        let first = spawn_child(directory.path(), 0, ChildOrder::UntilGate);
        wait_until("the first child holds its lease", || {
            pool.snapshot().expect("snapshot").held_bytes >= SIXTY_PERCENT as u64
        });
        let waiters: Vec<Child> = (1..=2)
            .map(|id| spawn_child(directory.path(), id, ChildOrder::Briefly))
            .collect();
        // Both later children are admissible alone; with the first holding 60%
        // neither fits, so both must be WAITING in the pool (not refused, and
        // not granted into an oversubscribed pool).
        wait_until("both later children wait in the pool", || {
            let snapshot = pool.snapshot().expect("snapshot");
            assert!(snapshot.held_bytes <= POOL_BUDGET as u64, "oversubscribed: {snapshot}");
            snapshot
                .holders
                .iter()
                .filter(|holder| holder.pending_bytes >= SIXTY_PERCENT as u64)
                .count()
                == 2
        });
        std::fs::write(&gate, b"").expect("open the gate");
        finish(first, "the first child");
        for (index, waiter) in waiters.into_iter().enumerate() {
            finish(waiter, &format!("waiting child {}", index + 1));
        }
        let events = std::fs::read_to_string(directory.path().join("events")).expect("events");
        let lines: Vec<&str> = events.lines().collect();
        assert_eq!(lines.len(), 6, "every child held and released once: {lines:?}");
        assert_eq!(lines[0], "start 0");
        assert_eq!(lines[1], "end 0");
        for pair in lines.chunks(2) {
            let started = pair[0].strip_prefix("start ").expect("a start opens each hold");
            assert_eq!(
                pair[1],
                format!("end {started}"),
                "holds never overlap: {lines:?}"
            );
        }
        let snapshot = pool.snapshot().expect("snapshot");
        assert_eq!(snapshot.held_bytes, 0, "every lease came back: {snapshot}");
    }

    #[test]
    fn a_killed_holder_is_reclaimed_by_the_next_contender() {
        let directory = tempfile::tempdir().expect("tempdir");
        let pool = pool_on(directory.path());
        let mut crashed = spawn_child(directory.path(), 0, ChildOrder::Forever);
        wait_until("the doomed child holds its lease", || {
            pool.snapshot().expect("snapshot").held_bytes >= SIXTY_PERCENT as u64
        });
        let crashed_pid = crashed.id();
        crashed.kill().expect("kill the holder");
        crashed.wait().expect("reap the holder");
        // Nobody has contended yet: the dead record is still on the ledger.
        assert!(
            pool.snapshot()
                .expect("snapshot")
                .holders
                .iter()
                .any(|holder| holder.pid == crashed_pid)
        );
        let mut successor = spawn_child(directory.path(), 1, ChildOrder::Briefly);
        wait_until("the successor reclaims the dead lease and finishes", || {
            successor.try_wait().expect("poll successor").is_some()
        });
        finish(successor, "the successor");
        let snapshot = pool.snapshot().expect("snapshot");
        assert!(
            snapshot.holders.iter().all(|holder| holder.pid != crashed_pid),
            "the dead holder was reclaimed: {snapshot}"
        );
    }
}
