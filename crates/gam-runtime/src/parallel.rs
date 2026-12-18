//! The process's worker pool, and the top-level test every parallel gate asks.
//!
//! # Why gam owns its pool
//!
//! Rayon's global pool is built once per address space and can never be rebuilt. A `fork()`ed
//! child inherits the registry but none of its threads, so its first parallel operation queues
//! work for workers that do not exist and waits forever. That meets every fork-based caller of
//! an imported `gamfit` (`multiprocessing`, joblib's fork backend, `os.fork()`) once the parent
//! has fitted anything.
//!
//! gam therefore never touches the global pool. [`install`] runs a computation on a pool keyed
//! by the process id and built on first use, so a forked child builds its own. The parent's pool
//! object is leaked in the child: dropping it would wait on threads that do not exist there.
//!
//! Every entry point (Python FFI, CLI, Rust fits) goes through [`install`], so every `par_iter`,
//! `rayon::join`, faer `Par::rayon` product and ndarray parallel zip lands on this pool.
//!
//! # Top level
//!
//! Many kernels fan out only when no parallel region encloses them, so that a row reduction
//! nested in a per-block `par_iter` stays serial instead of oversubscribing the pool.
//! `rayon::current_thread_index().is_none()` cannot decide that, because [`install`] runs the
//! whole computation on a pool worker. It marks that worker as a root, [`fan_out`] clears the
//! mark for the length of a parallel operation, and [`at_top_level`] reads it.
//!
//! A thread outside every pool is at top level; a worker of another rayon pool is nested.
//!
//! # Threads outside rayon
//!
//! `matrixmultiply`, which runs ndarray's dense products, has a thread tree of its own;
//! [`confine_matrixmultiply_to_the_pool`] keeps it empty.

use std::any::Any;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};

/// Stack of each worker of the process pool.
///
/// [`install`] runs whole fits on a worker, and the fit drivers keep large fixed-size structures
/// on the call stack: several `Tower4<9>` jets at once (9⁴ fourth-order entries, about 59 KiB
/// each) in the survival location-scale row kernel, and `Tower4<16>` frames of several megabytes
/// in the SAE outer-ρ loop. #2967 bounds those frames at their cause: every split-level
/// primitive calls its caller's closure only through an `#[inline(never)]` leaf owner, so each
/// large row program is live at most once per stack. A path that overflows 64 MiB is a frame
/// defect under that rule, and a wider stack would hide it.
pub const WORKER_STACK_SIZE: usize = 64 << 20;

/// The pool and the process that built it.
struct ProcessPool {
    pid: u32,
    pool: rayon::ThreadPool,
}

/// The current process's pool. Lock-free: a lock that a parent thread held at the moment of a
/// `fork()` would stay held forever in the child.
static POOL: AtomicPtr<ProcessPool> = AtomicPtr::new(std::ptr::null_mut());

thread_local! {
    /// Whether this thread runs a root computation, one that no enclosing parallel operation
    /// handed out.
    static ROOT: Cell<bool> = const { Cell::new(false) };
}

fn build_pool() -> rayon::ThreadPool {
    confine_matrixmultiply_to_the_pool();
    // The worker count is rayon's own default: `RAYON_NUM_THREADS` when set,
    // otherwise the available parallelism.
    rayon::ThreadPoolBuilder::new()
        .thread_name(|index| format!("gam-worker-{index}"))
        .stack_size(WORKER_STACK_SIZE)
        .build()
        // SAFETY: building fails only when the OS refuses to start threads;
        // no computation can run without them, and rayon's own global pool
        // panics the same way in that case.
        .unwrap_or_else(|err| panic!("gam: cannot start the worker pool: {err}"))
}

/// Whether this process has confined `matrixmultiply`. A plain flag, because a `Once` caught
/// mid-call by a `fork()` would block the child forever.
static MATRIXMULTIPLY_CONFINED: AtomicBool = AtomicBool::new(false);

/// Keep every `matrixmultiply` product on the thread that issues it.
///
/// Any crate in the dependency graph can turn on `matrixmultiply`'s `threading` feature for all
/// of them, and the workspace's test builds have it on. The first product large enough to split
/// then starts a private tree of up to three threads, sized from the physical cores or
/// `MATMUL_NUM_THREADS`. A forked child inherits the tree without its threads, and its first
/// split product waits forever for one of them. The threads also oversubscribe the pool, since a
/// product issued from a worker adds its own.
///
/// The tree is sized once, at the process's first product. With the variable at 1 before then it
/// has no threads. The results are the same bits either way: `matrixmultiply` splits a product
/// only over blocks of its output, never over the summed dimension.
///
/// `gam::init_parallelism` calls this at the start of every entry point, and the first build of
/// the pool calls it for Rust callers that never ran `init_parallelism`.
pub fn confine_matrixmultiply_to_the_pool() {
    if MATRIXMULTIPLY_CONFINED.swap(true, Ordering::AcqRel) {
        return;
    }
    // SAFETY: `set_var` is unsound only while another thread reads or writes the environment
    // through libc; Rust's own access is serialised by std's lock. This one write runs before gam
    // has started any thread: from `init_parallelism` at the start of the Python module and the
    // CLI, or just before the pool's workers are spawned.
    unsafe { std::env::set_var("MATMUL_NUM_THREADS", "1") };
}

/// The current process's pool, built on first use.
pub fn pool() -> &'static rayon::ThreadPool {
    let pid = std::process::id();
    loop {
        let current = POOL.load(Ordering::Acquire);
        // SAFETY: a non-null pointer in `POOL` came from `Box::into_raw` and is
        // never freed (a replaced pool is leaked on purpose), so it is valid
        // for the rest of the process.
        if let Some(entry) = unsafe { current.as_ref() }
            && entry.pid == pid
        {
            return &entry.pool;
        }
        let fresh = Box::into_raw(Box::new(ProcessPool {
            pid,
            pool: build_pool(),
        }));
        match POOL.compare_exchange(current, fresh, Ordering::AcqRel, Ordering::Acquire) {
            // A pool built before a `fork()` stays leaked: its threads are gone, and dropping
            // it would wait on state they owned.
            Ok(_) => {
                // SAFETY: `fresh` was just published and is never freed.
                return unsafe { &(*fresh).pool };
            }
            Err(_) => {
                // Another thread of this process published first.
                // SAFETY: `fresh` came from `Box::into_raw` above and was never shared.
                drop(unsafe { Box::from_raw(fresh) });
            }
        }
    }
}

pub fn num_threads() -> usize {
    pool().current_num_threads()
}

/// Restores a thread's root mark at the end of the scope that set it, also on unwinding.
struct RootMark {
    previous: bool,
}

impl RootMark {
    fn set(root: bool) -> Self {
        Self {
            previous: ROOT.replace(root),
        }
    }
}

impl Drop for RootMark {
    fn drop(&mut self) {
        ROOT.set(self.previous);
    }
}

/// Stores the argument in the current thread's slot of a carried thread-local and returns what
/// the slot held.
pub type CarriedLocalSwap = fn(Option<Box<dyn Any + Send>>) -> Option<Box<dyn Any + Send>>;

/// A thread-local that follows a computation across [`install`]'s hop.
struct CarriedLocal {
    swap: CarriedLocalSwap,
    next: AtomicPtr<CarriedLocal>,
}

/// Every carried thread-local, as an append-only list; lock-free for the reason [`POOL`] is.
/// Entries are never freed.
static CARRIED_LOCALS: AtomicPtr<CarriedLocal> = AtomicPtr::new(std::ptr::null_mut());

/// Make one thread-local follow every computation [`install`] moves onto the pool.
///
/// # Why
///
/// What a caller sets on its own thread is invisible to the worker that runs the computation: a
/// probe armed before a fit would never be lent, and an audit never written, in silence (#4566).
/// A registered channel is taken from the caller before the hop, swapped into the worker, and
/// handed back with what the computation left in it. The worker's own content is restored rather
/// than cleared, because a worker that waits inside one root computation can steal another's,
/// and the two nest on its stack.
///
/// It is a registration hook because the channels belong to crates above this one, in
/// `gam_solve::estimate::outer_eval_capture`.
///
/// Register each channel once per process.
pub fn carry_across_install(swap: CarriedLocalSwap) {
    let entry = Box::into_raw(Box::new(CarriedLocal {
        swap,
        next: AtomicPtr::new(std::ptr::null_mut()),
    }));
    loop {
        let head = CARRIED_LOCALS.load(Ordering::Acquire);
        // SAFETY: `entry` came from `Box::into_raw` above and is not published
        // until the exchange below succeeds.
        unsafe { (*entry).next.store(head, Ordering::Relaxed) };
        if CARRIED_LOCALS
            .compare_exchange(head, entry, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            return;
        }
    }
}

/// The registered channels, newest first.
fn carried_locals() -> impl Iterator<Item = &'static CarriedLocal> {
    let mut cursor = CARRIED_LOCALS.load(Ordering::Acquire);
    std::iter::from_fn(move || {
        // SAFETY: every published entry came from `Box::into_raw` and is never
        // freed, so it is valid for the rest of the process.
        let entry = unsafe { cursor.as_ref() }?;
        cursor = entry.next.load(Ordering::Acquire);
        Some(entry)
    })
}

/// A carried channel's content, paired with its channel.
type CarriedContent = Vec<(&'static CarriedLocal, Option<Box<dyn Any + Send>>)>;

/// Swap each channel's content into this thread and return what the thread held.
fn swap_carried(content: CarriedContent) -> CarriedContent {
    content
        .into_iter()
        .map(|(local, value)| (local, (local.swap)(value)))
        .collect()
}

/// Puts a worker's own channel content back if the computation unwinds.
struct WorkerCarried {
    previous: Option<CarriedContent>,
}

impl Drop for WorkerCarried {
    fn drop(&mut self) {
        if let Some(previous) = self.previous.take() {
            swap_carried(previous);
        }
    }
}

/// Run `op` on the process pool, as a root computation.
///
/// From a thread outside every rayon pool, `op` runs on a worker and the caller blocks until it
/// returns; a panic in `op` resumes on the caller. From a rayon worker, `op` runs inline.
///
/// # Invariant
///
/// For every channel registered with [`carry_across_install`]:
/// - `op` sees what the caller's thread held when `install` was called;
/// - the caller sees what `op` left when `install` returns;
/// - the worker holds afterwards what it held before, also when `op` unwinds, so nothing one
///   computation armed reaches the next.
///
/// Every other thread-local is the worker's own, as for any rayon job.
pub fn install<R: Send>(op: impl FnOnce() -> R + Send) -> R {
    if rayon::current_thread_index().is_some() {
        return op();
    }
    // Every channel travels, an empty one included: a worker waiting inside one
    // root computation can steal this one, and must not lend it the other's.
    let outgoing: CarriedContent = carried_locals()
        .map(|local| (local, (local.swap)(None)))
        .collect();
    let (out, returning) = pool().install(|| {
        let mut worker = WorkerCarried {
            previous: Some(swap_carried(outgoing)),
        };
        let root = RootMark::set(true);
        let out = op();
        drop(root);
        let previous = worker
            .previous
            .take()
            .expect("the worker's own channel content is held until the computation returns");
        let returning = swap_carried(previous);
        (out, returning)
    });
    swap_carried(returning);
    out
}

/// Whether no enclosing parallel operation handed out the current thread's computation, so that
/// a kernel here may fan out: a thread outside every rayon pool, or a pool worker in a root
/// computation ([`install`]) outside every [`fan_out`].
#[inline]
pub fn at_top_level() -> bool {
    rayon::current_thread_index().is_none() || ROOT.get()
}

/// Run `op`, a parallel operation issued from top level, with the current thread marked as
/// nested: the pieces of `op` it runs inline, and the work it steals while it waits, are nested.
#[inline]
pub fn fan_out<R>(op: impl FnOnce() -> R) -> R {
    with_top_level(false, op)
}

/// Run `op` on the current worker as a root when `top_level` (the spawner's [`at_top_level`],
/// read before it fanned out), nested otherwise.
///
/// For peer computations that should each parallelise as their caller would have: the seeds of a
/// multistart issued from a root run as roots, those of one issued from nested work run nested.
#[inline]
pub fn with_top_level<R>(top_level: bool, op: impl FnOnce() -> R) -> R {
    let mark = RootMark::set(top_level);
    let out = op();
    drop(mark);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    #[test]
    fn install_runs_on_the_process_pool() {
        let (index, name) = install(|| {
            (
                rayon::current_thread_index(),
                std::thread::current().name().map(str::to_string),
            )
        });
        assert!(index.is_some());
        assert!(name.is_some_and(|name| name.starts_with("gam-worker-")));
        assert_eq!(install(rayon::current_num_threads), num_threads());
    }

    #[test]
    fn install_marks_the_root_and_fan_out_marks_its_pieces_nested() {
        assert!(at_top_level(), "a thread outside every pool is at top level");
        let (root, pieces, after) = install(|| {
            let root = at_top_level();
            let pieces: Vec<bool> = fan_out(|| {
                (0..64)
                    .into_par_iter()
                    .map(|_| at_top_level())
                    .collect()
            });
            (root, pieces, at_top_level())
        });
        assert!(root);
        assert!(pieces.iter().all(|&top| !top), "fanned-out pieces are nested");
        assert!(after, "the root mark is restored after the fan-out");
    }

    #[test]
    fn a_worker_of_another_pool_is_nested() {
        let foreign = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("one-thread pool");
        let (outer, inner) = foreign.install(|| (at_top_level(), install(at_top_level)));
        assert!(!outer && !inner, "a worker of another pool stays nested");
    }

    thread_local! {
        static CARRIED_PROBE: std::cell::RefCell<Option<u64>> = const { std::cell::RefCell::new(None) };
        static UNCARRIED_PROBE: std::cell::RefCell<Option<u64>> = const { std::cell::RefCell::new(None) };
    }

    fn swap_carried_probe(value: Option<Box<dyn Any + Send>>) -> Option<Box<dyn Any + Send>> {
        let incoming = value.map(|value| {
            *value
                .downcast::<u64>()
                .expect("the probe carrier only ever carries its own u64")
        });
        CARRIED_PROBE
            .with(|slot| slot.replace(incoming))
            .map(|held| Box::new(held) as Box<dyn Any + Send>)
    }

    /// gam#4566: a channel set on the caller's thread reaches the worker the
    /// computation runs on, and what the computation writes comes back. The
    /// uncarried twin is the control: it shows the hop is real, so the carried
    /// one is not passing because the computation stayed on the caller.
    #[test]
    fn a_carried_thread_local_crosses_install_both_ways_4566() {
        carry_across_install(swap_carried_probe);
        CARRIED_PROBE.with(|slot| *slot.borrow_mut() = Some(7));
        UNCARRIED_PROBE.with(|slot| *slot.borrow_mut() = Some(7));
        let (carried_seen, uncarried_seen) = install(|| {
            let seen = (
                CARRIED_PROBE.with(|slot| *slot.borrow()),
                UNCARRIED_PROBE.with(|slot| *slot.borrow()),
            );
            CARRIED_PROBE.with(|slot| *slot.borrow_mut() = Some(11));
            seen
        });
        assert_eq!(uncarried_seen, None, "the computation must run off the caller's thread");
        assert_eq!(carried_seen, Some(7), "the carried channel reaches the worker");
        assert_eq!(
            CARRIED_PROBE.with(|slot| *slot.borrow()),
            Some(11),
            "what the computation wrote comes back to the caller"
        );
        let worker_after = install(|| CARRIED_PROBE.with(|slot| *slot.borrow()));
        assert_eq!(
            worker_after,
            Some(11),
            "the next computation is handed the caller's current content, not a worker leftover"
        );
    }

    #[test]
    fn a_panic_in_install_reaches_the_caller() {
        let caught = std::panic::catch_unwind(|| install(|| panic!("boom")));
        assert!(caught.is_err());
        assert!(install(at_top_level));
    }
}
