//! The integration suite: one binary, so its tests link once.
//!
//! Add a test as a module of the folder it belongs to, not as a new file
//! directly under `tests/`, which Cargo would link as another binary. A test
//! gets its own binary only when it must own its process from the first
//! instruction, as `fork_safety` must.

// `#[cfg(test)]` tells clippy that helpers in these modules are test code.
#[cfg(test)]
mod common;
#[cfg(test)]
mod derivatives;
#[cfg(test)]
mod device;
#[cfg(test)]
mod families;
#[cfg(test)]
mod identifiability;
#[cfg(test)]
mod inference;
#[cfg(test)]
mod manifolds;
#[cfg(test)]
mod marginal_slope;
#[cfg(test)]
mod prediction;
#[cfg(test)]
mod search;
#[cfg(test)]
mod smooths;
#[cfg(test)]
mod survival;
