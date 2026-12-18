//! Low-overhead progress ticker for long parallel loops.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

pub(crate) const DEFAULT_LOOP_PROGRESS_INTERVAL_SECS: u64 = 25;

fn elapsed_nanos(elapsed: std::time::Duration) -> u64 {
    u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
}

pub struct LoopProgress {
    started: Instant,
    last_emit_nanos: AtomicU64,
    interval_nanos: u64,
    progress: AtomicUsize,
}

impl LoopProgress {
    pub fn new(interval_secs: u64) -> Self {
        Self {
            started: Instant::now(),
            last_emit_nanos: AtomicU64::new(0),
            interval_nanos: interval_secs.saturating_mul(1_000_000_000),
            progress: AtomicUsize::new(0),
        }
    }

    pub fn default_interval() -> Self {
        Self::new(DEFAULT_LOOP_PROGRESS_INTERVAL_SECS)
    }

    /// Advance the counter by `delta` and, if `interval` of wall time has passed since the last
    /// print, call `emit(progress, elapsed_secs)` on exactly one thread. The caller words the
    /// message, so units and totals stay local to the loop.
    ///
    /// Every call writes the one counter all workers share and reads the clock, so it belongs
    /// once per chunk of work: a tick per row cost a survival fit 13.4% of its task-clock at
    /// n = 3·10⁵ on 12 threads (#2984). Count items through [`Self::chunk`].
    pub fn tick(&self, delta: usize, emit: impl FnOnce(usize, f64)) {
        let progress = self
            .progress
            .fetch_add(delta, Ordering::Relaxed)
            .saturating_add(delta);
        let elapsed = elapsed_nanos(self.started.elapsed());
        let last = self.last_emit_nanos.load(Ordering::Relaxed);
        if elapsed < last.saturating_add(self.interval_nanos) {
            return;
        }
        if self
            .last_emit_nanos
            .compare_exchange(last, elapsed, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            emit(progress, elapsed as f64 / 1.0e9);
        }
    }

    /// One worker's count over one chunk of a loop. [`ChunkProgress::advance`] touches a local
    /// count only; dropping the chunk hands it to [`Self::tick`], also on an early `?`, so the
    /// shared total never loses items.
    pub fn chunk<F: FnOnce(usize, f64)>(&self, emit: F) -> ChunkProgress<'_, F> {
        ChunkProgress {
            loop_progress: self,
            items: 0,
            emit: Some(emit),
        }
    }
}

/// A chunk's local count; see [`LoopProgress::chunk`].
pub struct ChunkProgress<'a, F: FnOnce(usize, f64)> {
    loop_progress: &'a LoopProgress,
    items: usize,
    emit: Option<F>,
}

impl<F: FnOnce(usize, f64)> ChunkProgress<'_, F> {
    pub fn advance(&mut self, delta: usize) {
        self.items = self.items.saturating_add(delta);
    }
}

impl<F: FnOnce(usize, f64)> Drop for ChunkProgress<'_, F> {
    fn drop(&mut self) {
        if let Some(emit) = self.emit.take() {
            self.loop_progress.tick(self.items, emit);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chunk_publishes_its_items_once_when_it_is_dropped_2984() {
        let lp = LoopProgress::new(0);
        let emits = AtomicUsize::new(0);
        let seen = AtomicUsize::new(usize::MAX);
        {
            let mut chunk = lp.chunk(|progress, _| {
                emits.fetch_add(1, Ordering::Relaxed);
                seen.store(progress, Ordering::Relaxed);
            });
            for _ in 0..7 {
                chunk.advance(1);
            }
            assert_eq!(
                (emits.load(Ordering::Relaxed), lp.progress.load(Ordering::Relaxed)),
                (0, 0),
                "a chunk's items must stay local until the chunk is dropped"
            );
        }
        assert_eq!(
            (emits.load(Ordering::Relaxed), seen.load(Ordering::Relaxed)),
            (1, 7),
            "dropping the chunk must publish its 7 items in one emit"
        );
    }

    #[test]
    fn chunks_on_many_threads_and_early_exits_count_every_item_2984() {
        let lp = LoopProgress::new(3600);
        let emits = AtomicUsize::new(0);
        let (threads, chunks, items) = (12usize, 50usize, 100usize);
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    for _ in 0..chunks {
                        let mut chunk = lp.chunk(|_, _| {
                            emits.fetch_add(1, Ordering::Relaxed);
                        });
                        for _ in 0..items {
                            chunk.advance(1);
                        }
                    }
                });
            }
        });
        let early_exit = |fail_after: usize| -> Result<(), usize> {
            let mut chunk = lp.chunk(|_, _| {
                emits.fetch_add(1, Ordering::Relaxed);
            });
            for item in 0..items {
                if item == fail_after {
                    return Err(item);
                }
                chunk.advance(1);
            }
            Ok(())
        };
        assert_eq!(early_exit(3), Err(3), "the chunk must leave through its early exit");
        assert_eq!(
            lp.progress.load(Ordering::Relaxed),
            threads * chunks * items + 3,
            "every advanced item, the 3 before an early exit included, must reach the shared total"
        );
        assert_eq!(
            emits.load(Ordering::Relaxed),
            0,
            "no chunk may emit before the one-hour interval has passed"
        );
    }
}
