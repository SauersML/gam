pub use gam::test_support::rng::TestRng;

//! Common inline PRNG (`TestRng`) shared by survival-marginal-slope
//! tests.  Each test that needs the RNG includes this file directly via a
//! `#[path = "common/fixtures.rs"]` attribute; per-test helpers that only a
//! single binary uses (e.g. central-difference Jacobian, paired Box-Muller)
//! live inside that binary rather than here, so each integration test
//! compiles without per-binary `dead_code` noise under the workspace's
//! `warnings = "deny"` lint policy.

