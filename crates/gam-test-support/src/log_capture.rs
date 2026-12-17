//! Keeps the log records a test asserts on.
//!
//! A process has one logger, so two tests that each install their own cannot
//! share a binary: the second one captures nothing. Here one logger serves
//! every capture that is active.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, Once, PoisonError};

use log::LevelFilter;

struct Capture {
    id: u64,
    level: LevelFilter,
    keep: fn(&str) -> bool,
    lines: Vec<String>,
}

static CAPTURES: Mutex<Vec<Capture>> = Mutex::new(Vec::new());
static NEXT_ID: AtomicU64 = AtomicU64::new(0);
static INSTALL: Once = Once::new();

fn captures() -> MutexGuard<'static, Vec<Capture>> {
    CAPTURES.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The facade formats a record only at or below the maximum level, so tests
/// that capture nothing pay for no formatting.
fn follow_active_levels(active: &[Capture]) {
    let level = active.iter().map(|capture| capture.level).max();
    log::set_max_level(level.unwrap_or(LevelFilter::Off));
}

struct CaptureLogger;

impl log::Log for CaptureLogger {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.level() <= log::max_level()
    }

    fn log(&self, record: &log::Record<'_>) {
        let message = record.args().to_string();
        for capture in captures().iter_mut() {
            if record.level() <= capture.level && (capture.keep)(&message) {
                capture.lines.push(message.clone());
            }
        }
    }

    fn flush(&self) {}
}

/// An active capture. It stops when it is dropped.
pub struct LogCapture {
    id: u64,
}

/// Keep every record at `level` or more severe whose message satisfies `keep`,
/// from any thread, until the returned capture is dropped.
///
/// Panics if the process already has another logger, because the capture would
/// then stay empty and a test could not tell that from a silent fit.
pub fn capture_logs(level: LevelFilter, keep: fn(&str) -> bool) -> LogCapture {
    INSTALL.call_once(|| {
        log::set_logger(&CaptureLogger).expect("this process has no other logger");
    });
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let mut active = captures();
    active.push(Capture {
        id,
        level,
        keep,
        lines: Vec::new(),
    });
    follow_active_levels(&active);
    LogCapture { id }
}

impl LogCapture {
    /// The messages kept so far, in the order they were logged.
    pub fn lines(&self) -> Vec<String> {
        captures()
            .iter()
            .filter(|capture| capture.id == self.id)
            .flat_map(|capture| capture.lines.iter().cloned())
            .collect()
    }
}

impl Drop for LogCapture {
    fn drop(&mut self) {
        let mut active = captures();
        active.retain(|capture| capture.id != self.id);
        follow_active_levels(&active);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_capture_keeps_its_own_records_until_it_is_dropped() {
        let warnings = capture_logs(LevelFilter::Warn, |line| line.starts_with("fit"));
        {
            let all = capture_logs(LevelFilter::Debug, |line| line.contains("step"));
            log::debug!("fit step 1");
            log::warn!("fit step 2");
            assert_eq!(all.lines(), ["fit step 1", "fit step 2"]);
        }
        log::debug!("fit step 3");
        log::warn!("other step 4");
        assert_eq!(warnings.lines(), ["fit step 2"]);
    }
}
