//! Typed error for the `src/gpu/*` modules.
//!
//! Every fallible path inside the GPU layer (driver dlopen, CUDA driver
//! API calls, cuBLAS handle lifecycle, on-device
//! allocations and memcpys, throughput calibration) constructs one of the
//! variants below.  Module-internal `Result<_, String>` surfaces convert
//! via `From<GpuError> for String`, which preserves the exact bytes of
//! the prior `format!` / `to_string` payloads so logged messages are
//! byte-equivalent to the pre-refactor strings.
//!
//! Only the variants actually constructed by the GPU layer are kept.

/// Typed error for `src/gpu/*.rs` operations.
#[derive(Debug, Clone)]
pub enum GpuError {
    /// The CUDA driver shared library (`libcuda.so` / `nvcuda.dll` /
    /// `libcuda.dylib`) or cuBLAS could not be loaded from any of the searched candidates.
    DriverLibraryUnavailable { reason: String },
    /// A CUDA driver candidate exists or resolves through the platform loader,
    /// but `dlopen`/`LoadLibrary` rejected it (invalid ABI, corrupt object,
    /// missing transitive dependency, or loader-initializer failure). This is
    /// a broken installation, never ordinary hardware absence.
    DriverLibraryLoadFailed { reason: String },
    /// The CUDA driver is present, and a mandatory runtime dependency such as
    /// cuBLAS has a candidate on this host that does not load, or a stack the host carries does not preload. This is a
    /// fault of a present installation. A dependency with no candidate at all
    /// is the absence `GpuAbsence::RuntimeLibraryUnavailable` instead.
    RuntimeDependencyUnavailable { reason: String },
    /// A CUDA driver C API call returned a non-zero status code, or a `cudarc` safe wrapper (context bind, stream
    /// create, cuBLAS init, alloc, memcpy, gemm, synchronize) failed.
    DriverCallFailed { reason: String },
    /// `GpuPolicy::Required` was requested on a host with a genuine, typed CUDA
    /// absence (unsupported platform, no driver, or no device). Probe faults
    /// retain their original variant and never pass through this wrapper.
    RequiredDeviceUnavailable { reason: String },
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DriverLibraryUnavailable { reason }
            | Self::DriverLibraryLoadFailed { reason }
            | Self::RuntimeDependencyUnavailable { reason }
            | Self::DriverCallFailed { reason }
            | Self::RequiredDeviceUnavailable { reason } => f.write_str(reason),
        }
    }
}

impl std::error::Error for GpuError {}

impl From<GpuError> for String {
    fn from(err: GpuError) -> String {
        err.to_string()
    }
}

/// Build a `GpuError::DriverCallFailed { reason: format!(...) }` value.
///
/// Collapses the ubiquitous
/// `GpuError::DriverCallFailed { reason: format!("...: {err}") }`
/// struct literal into a single call. The macro forwards every argument
/// to `format!`, so callers retain full control over the message body,
/// including positional / named captures and interpolation of the
/// per-site `err` binding.
#[macro_export]
macro_rules! gpu_err {
    ($($arg:tt)*) => {
        $crate::gpu_error::GpuError::DriverCallFailed { reason: ::std::format!($($arg)*) }
    };
}
