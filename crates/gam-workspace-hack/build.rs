// Cargo resolves [build-dependencies] only for a package with a build script.
use std::io::Write as _;

/// Without this line cargo compares the dates of all files in this crate, and
/// a checkout that dates them alike rebuilds every crate of the workspace.
fn main() -> std::io::Result<()> {
    writeln!(std::io::stdout(), "cargo:rerun-if-changed=build.rs")
}
