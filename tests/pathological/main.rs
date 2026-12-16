//! Grouped integration-test crate root for pathological tests (issue #1146).
//!
//! Former top-level crates included as modules so they link as ONE binary.

#![expect(
    clippy::unwrap_used,
    reason = "a failed unwrap in a helper fails its test"
)]

mod families;
mod misc;
mod optimization;
mod predict;
mod smooths;
