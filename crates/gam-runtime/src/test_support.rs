//! A stderr backend for the `log::debug!` diagnostics of the solvers.
//!
//! The `log` facade drops every record until some binary installs a backend, so without
//! [`install_diagnostic_logger`] a test sees none of the counters that production emits.
//!
//! It lives in this leaf crate so that depending on it does not pull the solver stack into an
//! unrelated test build; `gam-test-support` re-exports it. The module is always compiled: a
//! `cfg(test)` gate would hide it from downstream integration binaries.

use std::io::Write;
use std::sync::Once;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Records that could not be written to stderr. They are counted because `log::Log::log` must
/// not panic (its callers may hold locks) and must not lose a line in silence.
static WRITE_FAILURES: AtomicUsize = AtomicUsize::new(0);

/// Writes every record at or above `Debug` to stderr and flushes each one: the diagnostics worth
/// reading belong to runs that are killed, where a buffered line is a lost line.
struct StderrDiagnosticLogger;

impl log::Log for StderrDiagnosticLogger {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.level() <= log::Level::Debug
    }

    fn log(&self, record: &log::Record<'_>) {
        if !self.enabled(record.metadata()) {
            return;
        }
        let mut stderr = std::io::stderr().lock();
        let written = writeln!(stderr, "[{}] {}", record.level(), record.args());
        let flushed = stderr.flush();
        if written.is_err() || flushed.is_err() {
            WRITE_FAILURES.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn flush(&self) {
        if std::io::stderr().flush().is_err() {
            WRITE_FAILURES.fetch_add(1, Ordering::Relaxed);
        }
    }
}

static DIAGNOSTIC_LOGGER: StderrDiagnosticLogger = StderrDiagnosticLogger;
static INSTALL_ONCE: Once = Once::new();

/// Install the stderr backend for this process, once.
///
/// Any test may call it. `log::set_logger` works once per process; if another backend came
/// first, it receives the records and its level stays.
///
/// The level (`Debug`) is not configurable from the environment: the workspace bans behaviour
/// that depends on it.
pub fn install_diagnostic_logger() {
    INSTALL_ONCE.call_once(|| {
        if log::set_logger(&DIAGNOSTIC_LOGGER).is_ok() {
            log::set_max_level(log::LevelFilter::Debug);
        }
    });
}

/// How many records this backend failed to write. Above zero, a run read for its diagnostics is
/// a failed measurement.
pub fn diagnostic_write_failures() -> usize {
    WRITE_FAILURES.load(Ordering::Relaxed)
}

/// The memory of a process under a cgroup limit, without being in one.
///
/// * `cgroup_limit_bytes` is the job's hard limit, its CAPACITY, fixed at launch.
/// * `cgroup_current_bytes` is the part of it charged now, the load. Page cache fills whatever
///   is free, so on a cgroup that has done file I/O it sits near the limit.
///
/// A test holds the first fixed and sweeps the second to assert that a decision does not depend
/// on load (#2684). The host's figures are parameters too, because a host can have hundreds of
/// GB free while the job's cgroup has none.
pub fn simulated_cgroup_memory_environment(
    host_available_bytes: u64,
    host_total_bytes: u64,
    cgroup_limit_bytes: u64,
    cgroup_current_bytes: u64,
) -> crate::resource::MemoryAvailability {
    crate::resource::MemoryAvailability::from_observation(
        host_available_bytes,
        host_total_bytes,
        Some(crate::resource::CgroupMemory {
            limit_bytes: cgroup_limit_bytes,
            available_bytes: cgroup_limit_bytes.saturating_sub(cgroup_current_bytes),
        }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn install_is_idempotent_and_enables_info() {
        install_diagnostic_logger();
        install_diagnostic_logger();
        // The facade only forwards records at or below the max level; if the
        // install silently did nothing, production's `log::debug!` diagnostics
        // stay invisible and every caller of this module is misled.
        assert!(
            log::max_level() >= log::LevelFilter::Debug,
            "diagnostic logger must leave Debug records enabled, got {}",
            log::max_level()
        );
        assert!(log::log_enabled!(log::Level::Debug));
    }
}
