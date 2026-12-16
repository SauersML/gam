//! The integration suite: one binary, so its tests link once.
//!
//! Add a test as a module of the folder it belongs to, not as a new file
//! directly under `tests/`, which Cargo would link as another binary. A test
//! gets its own binary only when it must own its process from the first
//! instruction, as `fork_safety` must.

// `#[cfg(test)]` tells clippy that helpers in these modules are test code.
#[cfg(test)]
mod arrow_gpu;
#[cfg(test)]
mod autodiff;
#[cfg(test)]
mod basis_smooth;
#[cfg(test)]
mod common;
#[cfg(test)]
mod glm;
#[cfg(test)]
mod identifiability;
#[cfg(test)]
mod inference;
#[cfg(test)]
mod manifolds;
#[cfg(test)]
mod measure_jet;
#[cfg(test)]
mod misc;
#[cfg(test)]
mod pathological;
#[cfg(test)]
mod perf_scale;
#[cfg(test)]
mod prediction;
#[cfg(test)]
mod pyffi;
#[cfg(test)]
mod regressions;
#[cfg(test)]
mod survival;
