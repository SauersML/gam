//! Grouped integration-test crate root for survival tests (issue #1146).
//!
//! Former top-level crates included as modules so they link as ONE binary.

// `#[cfg(test)]` tells clippy that helpers in these modules are test code.
#[cfg(test)]
#[path = "../common/misc/fixtures.rs"]
mod fixtures;

#[cfg(test)]
mod misc;
#[cfg(test)]
mod survival;
