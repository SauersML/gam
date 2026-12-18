//! GPU acceleration, callable from CPU-only builds.
//!
//! Every public entry point exists without CUDA; the runtime then reports an
//! unavailable backend and numerical results do not change.

// First, so that its macros are in scope for the modules below.
#[macro_use]
pub mod gpu_error;
pub mod blas;
pub mod device;
pub mod device_runtime;
pub mod driver;
pub mod linalg_dispatch;
pub mod pool;

pub use device::GpuDeviceInfo;
pub use device_runtime::{GpuAbsence, GpuAvailability, GpuAvailabilityRef, GpuRuntime};
pub use gpu_error::GpuError;
pub use pool::{balanced_partition, scatter_batched};

use serde::{Deserialize, Serialize};
use std::fmt;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

/// User-facing GPU backend policy.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum GpuPolicy {
    /// Let the solver use GPU kernels only for supported, large-enough paths.
    #[default]
    Auto,
    /// Always use CPU kernels.
    Off,
    /// Require GPU kernels and error if the requested path is unsupported.
    Required,
}

impl GpuPolicy {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "off" => Some(Self::Off),
            "required" => Some(Self::Required),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Off => "off",
            Self::Required => "required",
        }
    }
}

impl fmt::Display for GpuPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A policy that fits set and kernels read.
struct SharedPolicy(AtomicU8);

impl SharedPolicy {
    fn get(&self) -> GpuPolicy {
        const OFF: u8 = GpuPolicy::Off as u8;
        const REQUIRED: u8 = GpuPolicy::Required as u8;
        match self.0.load(Ordering::Relaxed) {
            OFF => GpuPolicy::Off,
            REQUIRED => GpuPolicy::Required,
            _ => GpuPolicy::Auto,
        }
    }

    fn set(&self, policy: GpuPolicy) {
        self.0.store(policy as u8, Ordering::Relaxed);
    }
}

static POLICY: SharedPolicy = SharedPolicy(AtomicU8::new(GpuPolicy::Auto as u8));

/// The policy of the fit that was set up last, `Auto` before the first.
#[inline]
pub fn global_policy() -> GpuPolicy {
    POLICY.get()
}

/// Set the process-wide policy. Every fit does so before it selects a kernel, so a fit gets the
/// policy it was asked for whatever ran before it. Fits that overlap in time share one policy.
pub fn configure_global_policy(policy: GpuPolicy) {
    POLICY.set(policy);
}

/// Say once whether this build can use a card.
pub fn log_backend_inventory_once() {
    static LOGGED: OnceLock<()> = OnceLock::new();
    LOGGED.get_or_init(|| {
        let compiled_backends = if cfg!(target_os = "linux") {
            "cuda-dynamic"
        } else {
            "none"
        };
        log::trace!(
            "[GPU backend] policy={} compiled_backends={}",
            global_policy().as_str(),
            compiled_backends
        );
    });
}

#[cfg(test)]
mod policy_tests {
    use super::*;

    #[test]
    fn parses_canonical_user_gpu_policy_values() {
        assert_eq!(GpuPolicy::parse("auto"), Some(GpuPolicy::Auto));
        assert_eq!(GpuPolicy::parse("off"), Some(GpuPolicy::Off));
        assert_eq!(
            GpuPolicy::parse("required"),
            Some(GpuPolicy::Required)
        );
        assert_eq!(GpuPolicy::parse("force"), None);
        assert_eq!(GpuPolicy::parse("cpu"), None);
        assert_eq!(GpuPolicy::parse(""), None);
        assert_eq!(GpuPolicy::parse("wat"), None);
    }

    #[test]
    fn a_later_fit_gets_the_policy_it_asks_for() {
        let shared = SharedPolicy(AtomicU8::new(GpuPolicy::Auto as u8));
        assert_eq!(shared.get(), GpuPolicy::Auto);
        for policy in [GpuPolicy::Off, GpuPolicy::Required, GpuPolicy::Auto] {
            shared.set(policy);
            assert_eq!(shared.get(), policy);
        }
    }

    #[test]
    fn gpu_mode_required_fails_closed_when_device_absent() {
        use crate::device_runtime::{GpuAvailabilityRef, GpuRuntime};
        // Off always refuses, regardless of hardware.
        assert!(GpuRuntime::resolve(GpuPolicy::Off).unwrap().is_none());

        match GpuRuntime::availability() {
            Ok(GpuAvailabilityRef::Available(_)) => {
                // On a GPU host both Auto and Required must succeed.
                assert!(matches!(
                    GpuRuntime::resolve(GpuPolicy::Required),
                    Ok(Some(_))
                ));
                assert!(matches!(GpuRuntime::resolve(GpuPolicy::Auto), Ok(Some(_))));
            }
            Ok(GpuAvailabilityRef::Absent(_)) => {
                // Fail-closed: Required surfaces a structured error rather than
                // a silent CPU fallback. Auto alone maps typed absence to None.
                let required = GpuRuntime::resolve(GpuPolicy::Required);
                assert!(
                    matches!(required, Err(GpuError::RequiredDeviceUnavailable { .. })),
                    "GpuPolicy::Required must fail closed when the device is absent, got {required:?}"
                );
                assert!(matches!(GpuRuntime::resolve(GpuPolicy::Auto), Ok(None)));
            }
            Err(error) => panic!("GPU probe fault must fail this contract test: {error}"),
        }
    }
}
