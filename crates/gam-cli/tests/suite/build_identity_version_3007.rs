//! `gam --version` names the commit the program was built from and the version of the models it saves,
//! since every commit between two releases has the same package version (#3007, #3157).

use crate::support::Scratch;

#[test]
fn version_names_the_build_commit_and_the_model_payload_version() {
    let expected = format!(
        "gam {}\ncommit {}\nmodel payload version {}\n",
        env!("CARGO_PKG_VERSION"),
        gam_build_identity::describe(),
        gam::inference::model::MODEL_PAYLOAD_VERSION
    );
    assert_eq!(Scratch::new().gam(&["--version"]).stdout, expected);
    let commit = gam_build_identity::COMMIT.expect("the tests build inside a gam checkout");
    assert!(commit.len() == 40 && commit.bytes().all(|b| b.is_ascii_hexdigit()), "{commit}");
}
