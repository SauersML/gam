//! Grouped integration-test crate root for survival tests (issue #1146).
//!
//! Former top-level crates included as modules so they link as ONE binary.

#![expect(
    clippy::unwrap_used,
    reason = "a failed unwrap in a helper fails its test"
)]

#[path = "../common/misc/fixtures.rs"]
mod fixtures;

mod misc;
mod survival;
