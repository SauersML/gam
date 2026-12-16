//! Grouped integration-test crate root for regression / bug-hunt tests (issue #1146).
//!
//! The formerly-top-level regression, repro, issue, and bug-hunt crates are
//! included here as modules so they link as ONE binary instead of one linker
//! invocation each. Add new regression-family tests as a module here.

// `#[cfg(test)]` tells clippy that helpers in these modules are test code.
#[cfg(test)]
mod factors;
#[cfg(test)]
mod families;
#[cfg(test)]
mod gpu;
#[cfg(test)]
mod manifolds;
#[cfg(test)]
mod misc;
#[cfg(test)]
mod optimization;
#[cfg(test)]
mod predict;
#[cfg(test)]
mod smooths;
#[cfg(test)]
mod survival;
