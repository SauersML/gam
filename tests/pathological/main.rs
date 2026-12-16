//! Grouped integration-test crate root for pathological tests (issue #1146).
//!
//! Former top-level crates included as modules so they link as ONE binary.

// `#[cfg(test)]` tells clippy that helpers in these modules are test code.
#[cfg(test)]
mod families;
#[cfg(test)]
mod misc;
#[cfg(test)]
mod optimization;
#[cfg(test)]
mod predict;
#[cfg(test)]
mod smooths;
