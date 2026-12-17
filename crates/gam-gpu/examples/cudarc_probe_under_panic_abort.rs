//! Run the process-wide CUDA probe in a binary built with `panic = "abort"`.
//! Usage: cudarc_probe_under_panic_abort
//! Prints to standard output the panic strategy it was built with, then one outcome line: `absent: <reason>` or
//! `available: <device count>`. A probe fault returns the error, which exits 1. A probe that
//! reaches a cudarc loader panic aborts the process instead, because no `catch_unwind` runs under
//! this strategy.

use std::io::Write;

use gam_gpu::{GpuAvailabilityRef, GpuError, GpuRuntime};

fn main() -> Result<(), GpuError> {
    let print = |line: String| writeln!(std::io::stdout(), "{line}").expect("standard output is open");
    let strategy = if cfg!(panic = "abort") { "abort" } else { "unwind" };
    print(format!("panic={strategy}"));
    match GpuRuntime::availability()? {
        GpuAvailabilityRef::Absent(absence) => print(format!("absent: {absence}")),
        GpuAvailabilityRef::Available(runtime) => {
            print(format!("available: {}", runtime.devices.len()));
        }
    }
    Ok(())
}
