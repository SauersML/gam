//! The integration suite: one binary, so its tests link once.
//!
//! Add a test as a module of the folder it belongs to, not as a new file
//! directly under `tests/`, which Cargo would link as another binary. A test
//! gets its own binary only when it must own its process from the first
//! instruction, as `fork_safety` must.

mod arrow_gpu;
mod autodiff;
mod basis_smooth;
mod common;
mod glm;
mod identifiability;
mod inference;
mod manifolds;
mod measure_jet;
mod misc;
mod pathological;
mod perf_scale;
mod prediction;
mod pyffi;
mod regressions;
mod survival;
