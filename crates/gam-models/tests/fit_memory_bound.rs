//! A GAM fit's heap peak is bounded by its dense design (pyGAM audit speed
//! F11): the stores that grow with `n` or with the number of outer evaluations
//! are budgeted against the design's resident bytes.
//!
//! Peaks are the counting allocator's live bytes above the pre-fit baseline,
//! on one rayon worker so the peak belongs to the fit's allocation sequence
//! and not to a thread interleaving. A warm-up fit of each family runs first,
//! so process-lifetime lazies (the GEMM thread-local workspace, the rayon
//! registry) sit in the baseline instead of in the first measured fit.

use gam_test_support::rng::TestRng;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula};

struct PeakCountingAllocator;

static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);

/// An allocation beyond this many live bytes fails and ends the process.
static LIMIT_BYTES: AtomicUsize = AtomicUsize::new(usize::MAX);

/// The counters belong to the process, so its tests run one after the other.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

fn within_limit(bytes: usize) -> bool {
    let live = LIVE_BYTES.load(Ordering::Relaxed);
    live.saturating_add(bytes) <= LIMIT_BYTES.load(Ordering::Relaxed)
}

fn note_allocated(bytes: usize) {
    let live = LIVE_BYTES.fetch_add(bytes, Ordering::Relaxed) + bytes;
    PEAK_BYTES.fetch_max(live, Ordering::Relaxed);
}

fn note_released(bytes: usize) {
    LIVE_BYTES.fetch_sub(bytes, Ordering::Relaxed);
}

// SAFETY: `PeakCountingAllocator` delegates every allocation operation to
// `System` with the original pointer/layout contract unchanged, or refuses it
// with a null pointer, which the contract allows. Its only side effect is
// updating atomic byte counters, which allocates nothing and cannot affect
// ownership.
unsafe impl GlobalAlloc for PeakCountingAllocator {
    // SAFETY: callers supply the `GlobalAlloc`-required valid layout;
    // forwarding it unchanged to `System` preserves that contract.
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if !within_limit(layout.size()) {
            return std::ptr::null_mut();
        }
        // SAFETY: `layout` is valid by this method's `GlobalAlloc` contract.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            note_allocated(layout.size());
        }
        ptr
    }

    // SAFETY: callers supply the `GlobalAlloc`-required valid layout;
    // forwarding it unchanged to `System` preserves that contract.
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if !within_limit(layout.size()) {
            return std::ptr::null_mut();
        }
        // SAFETY: `layout` is valid by this method's `GlobalAlloc` contract.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            note_allocated(layout.size());
        }
        ptr
    }

    // SAFETY: `ptr` and `layout` must denote a live `System` allocation by
    // this allocator's contract, and both are forwarded unchanged.
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller guarantees the matching live allocation contract.
        unsafe { System.dealloc(ptr, layout) };
        note_released(layout.size());
    }

    // SAFETY: `ptr` and `layout` must denote a live `System` allocation and
    // `new_size` is forwarded unchanged, exactly as required by `GlobalAlloc`.
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if !within_limit(new_size.saturating_sub(layout.size())) {
            return std::ptr::null_mut();
        }
        // SAFETY: the caller guarantees the matching live allocation contract.
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            note_released(layout.size());
            note_allocated(new_size);
        }
        new_ptr
    }
}

#[global_allocator]
static GLOBAL_ALLOCATOR: PeakCountingAllocator = PeakCountingAllocator;

fn peak_added_bytes<T>(work: impl FnOnce() -> T) -> (T, usize) {
    let baseline = LIVE_BYTES.load(Ordering::Relaxed);
    PEAK_BYTES.store(baseline, Ordering::Relaxed);
    let output = work();
    let peak = PEAK_BYTES.load(Ordering::Relaxed);
    (output, peak.saturating_sub(baseline))
}

fn next_poisson(rng: &mut TestRng, mean: f64) -> u64 {
    let threshold = (-mean).exp();
    let mut count = 0;
    let mut product = rng.unit();
    while product > threshold {
        count += 1;
        product *= rng.unit();
    }
    count
}

/// A one-covariate fixture. Each family draws its own covariate column: the
/// process-wide Duchon basis memo keys on the covariate values, so a shared
/// column would let the second family's fit reuse bases the first one built
/// and measure a warm fit against a cold one.
fn dataset(family: &str, n: usize) -> EncodedDataset {
    let headers = ["x", "y"].into_iter().map(str::to_string).collect();
    let family_seed = match family {
        "poisson" => 0xF11_0000_0000_0002,
        _ => 0xF11_0000_0000_0001,
    };
    let mut rng = TestRng::new(family_seed ^ n as u64);
    let rows = (0..n)
        .map(|_| {
            let x = rng.unit();
            let signal = (std::f64::consts::TAU * x).sin();
            let y = match family {
                "poisson" => next_poisson(&mut rng, (1.0 + signal).exp()) as f64,
                _ => signal + 0.5 * rng.normal(),
            };
            StringRecord::from(vec![x.to_string(), y.to_string()])
        })
        .collect();
    encode_recordswith_inferred_schema(headers, rows).expect("encode the memory-bound fixture")
}

/// The smooth every fixture fits, at an explicit size. A formula default grows its basis
/// from each fit's own evidence (#3331), so the two families realized different widths on
/// the same rows (147 and 291 columns at n = 50 000) and could not be compared as fits of
/// one design. An explicit size carries no adaptive provenance, so every fit of it has one
/// shape and one refit.
const FORMULA: &str = "y ~ s(x, k=40)";

/// Fits [`FORMULA`] and returns the fitted dense design's bytes.
fn fit(family: &str, data: &EncodedDataset) -> usize {
    let config = FitConfig {
        family: Some(family.to_string()),
        ..FitConfig::default()
    };
    let result = fit_from_formula(FORMULA, data, &config)
        .unwrap_or_else(|error| panic!("{family} fit failed: {error:?}"));
    let FitResult::Standard(fit) = result else {
        panic!("expected a standard {family} fit");
    };
    fit.design.design.nrows() * fit.design.design.ncols() * std::mem::size_of::<f64>()
}

struct Footprint {
    design_bytes: usize,
    peak_bytes: usize,
}

impl Footprint {
    fn designs(&self) -> f64 {
        self.peak_bytes as f64 / self.design_bytes as f64
    }
}

fn footprint(family: &str, n: usize) -> Footprint {
    let data = dataset(family, n);
    let (design_bytes, peak_bytes) = peak_added_bytes(|| fit(family, &data));
    Footprint {
        design_bytes,
        peak_bytes,
    }
}

/// The largest fixture: every post-fit report still reads all of its rows, so
/// each store in the fit scales with `n` here, and one P-IRLS fit of it stays
/// within a CI test's time. The n = 1e6 fits are the `n1e6_memory` bench plan.
const LARGE_N: usize = 50_000;

/// A tenth of [`LARGE_N`]: large enough to fit the same smooth, small enough
/// that the fit's fixed costs are a visible part of its peak.
const SMALL_N: usize = LARGE_N / 10;

/// The warm-up fit's size: the smallest fixture on which each family's fit
/// runs the same code paths as the measured ones.
const WARM_UP_N: usize = 2_000;

/// `rows` evenly spaced rows with a response of one where `event` says so.
fn events_table(rows: usize, event: impl Fn(usize) -> bool) -> EncodedDataset {
    let records = (0..rows)
        .map(|row| {
            let x = (row as f64 + 0.5) / rows as f64;
            let y = if event(row) { "1" } else { "0" };
            StringRecord::from(vec![x.to_string(), y.to_string()])
        })
        .collect();
    let headers = ["x", "y"].into_iter().map(str::to_string).collect();
    encode_recordswith_inferred_schema(headers, records).expect("encode the events")
}

/// With one or two events most rows weigh almost nothing. The search for the smooth's size
/// then met bounds that were rounding, never ended, and filled the memory. The limit makes
/// that end the process at once.
///
/// It counts on one worker and after a fit with many events: the matrix products keep a
/// buffer for every thread, twice as large as the machine's last cache.
#[test]
fn a_smooth_of_one_or_two_events_takes_little_memory() {
    let serial = ONE_AT_A_TIME.lock().expect("no other test failed");
    const ROOM: usize = 256 << 20;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("build a one-worker pool");
    pool.install(|| {
        for family in ["binomial", "poisson"] {
            let config = FitConfig { family: Some(family.to_string()), ..FitConfig::default() };
            let many = events_table(200, |row| row % 3 == 0);
            fit_from_formula("y ~ s(x)", &many, &config).expect("a fit with many events");
            let (again, usual) = peak_added_bytes(|| fit_from_formula("y ~ s(x)", &many, &config));
            again.expect("the same fit again");
            eprintln!("{family}, 200 rows, 67 events: {} KiB", usual >> 10);
            for (rows, events) in [(50, vec![25]), (50, vec![10, 30]), (200, vec![90, 140])] {
                let data = events_table(rows, |row| events.contains(&row));
                LIMIT_BYTES.store(LIVE_BYTES.load(Ordering::Relaxed) + ROOM, Ordering::Relaxed);
                let (fitted, peak) =
                    peak_added_bytes(|| fit_from_formula("y ~ s(x)", &data, &config));
                LIMIT_BYTES.store(usize::MAX, Ordering::Relaxed);
                eprintln!("{family}, {rows} rows, {} events: {} KiB", events.len(), peak >> 10);
                // A Poisson fit may refuse its own smoothing parameter here, and says so.
                if let Err(error) = fitted {
                    assert_eq!(family, "poisson", "{rows} rows, events at {events:?}: {error}");
                }
            }
        }
    });
    drop(serial);
}

#[test]
fn fit_heap_peak_is_bounded_by_the_dense_design() {
    let serial = ONE_AT_A_TIME.lock().expect("no other test failed");
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("build a one-worker pool");
    pool.install(|| {
        for family in ["gaussian", "poisson"] {
            fit(family, &dataset(family, WARM_UP_N));
        }
        let small_gaussian = footprint("gaussian", SMALL_N);
        let large_gaussian = footprint("gaussian", LARGE_N);
        let small_poisson = footprint("poisson", SMALL_N);
        let large_poisson = footprint("poisson", LARGE_N);
        for (family, small, large) in [
            ("gaussian", &small_gaussian, &large_gaussian),
            ("poisson", &small_poisson, &large_poisson),
        ] {
            eprintln!(
                "{family}: {:.2} designs at n = {SMALL_N}, {:.2} at n = {LARGE_N}",
                small.designs(),
                large.designs(),
            );
            // A peak that is the design times a constant plus fixed costs
            // cannot hold more designs at a larger n: a store that did would
            // grow faster than the design.
            assert!(
                large.designs() <= small.designs(),
                "{family} fit peak grew faster than its design: {:.2} designs at n = {SMALL_N}, \
                 {:.2} at n = {LARGE_N}",
                small.designs(),
                large.designs(),
            );
        }

        // The two families fit the same smooth to the same number of rows, so
        // their designs and post-fit reports have one shape, and the Poisson
        // fit's excess over the Gaussian one is its iterated P-IRLS state.
        // That may hold two design-sized stores: the P-IRLS result cache,
        // whose byte budget is the dense design (`pirls_cache_byte_budget`),
        // and the square-root solve's dense design, materialized once per
        // fit. Everything else it iterates on is a few n-vectors, each a
        // design's width smaller than the design.
        assert_eq!(
            large_poisson.design_bytes, large_gaussian.design_bytes,
            "the families must fit designs of one shape"
        );
        let iterated_state_stores = 2;
        let excess_bytes = large_poisson.peak_bytes.saturating_sub(large_gaussian.peak_bytes);
        eprintln!(
            "poisson over gaussian at n = {LARGE_N}: {:.2} designs",
            excess_bytes as f64 / large_poisson.design_bytes as f64
        );
        assert!(
            excess_bytes <= iterated_state_stores * large_poisson.design_bytes,
            "the Poisson fit held {excess_bytes} bytes beyond the Gaussian fit of a design \
             of the same {} bytes; its iterated P-IRLS state is bounded by \
             {iterated_state_stores} designs",
            large_poisson.design_bytes,
        );
    });
    drop(serial);
}
