//! A bad input ends the program with the exit code of its category and a message that names it.

use crate::support::{Scratch, fixture};
use gam::ErrorCategory::{Data, Formula};

#[test]
fn cli_fit_bad_inputs_exit_with_their_category_and_name_the_offending_input() {
    let scratch = Scratch::new();
    scratch.write("nonfinite.csv", "y,x\n1,0\n2,NaN\n");
    scratch.write("training.json", "{}\n");
    for (data, formula, category, parts) in [
        ("nonfinite.csv", "y ~ x", Data, &["nonfinite.csv", "column 'x'", "non-finite"][..]),
        ("nonfinite.csv", "y ~ s(", Formula, &["formula"]),
        ("nonfinite.csv", "y ~ absent_column", Formula, &["absent_column"]),
        ("training.json", "y ~ x", Data, &["training.json"]),
    ] {
        let error = scratch.refusal(&["fit", data, formula, "--out", "model.gam"], category);
        for part in parts {
            assert!(error.contains(part), "{formula} does not name {part:?}: {error}");
        }
    }
}

/// Each mistake is refused before the fit, with what to do about it.
#[test]
fn a_fit_refuses_common_mistakes_with_the_way_out() {
    let scratch = tempfile::tempdir().expect("scratch directory");
    let path = |name: &str| scratch.path().join(name).to_str().expect("UTF-8 path").to_string();
    let (good, semicolons, hole) = (path("good.csv"), path("semicolons.csv"), path("hole.csv"));
    std::fs::write(&good, "y,x\n1,1\n2,2\n3,4\n").expect("write fixture");
    std::fs::write(&semicolons, "y;x\n1;1\n2;2\n3;4\n").expect("write fixture");
    std::fs::write(&hole, "y,x\n1,1\n2,\n3,4\n").expect("write fixture");
    let (model, no_folder) = (path("model.gam"), path("missing/model.gam"));
    for (data, formula, out, expected) in [
        ("y ~ x", good.as_str(), &model, "the data file comes first"),
        (good.as_str(), "y ~ x", &no_folder, "does not exist"),
        (semicolons.as_str(), "y ~ x", &model, "tabs or semicolons"),
        (hole.as_str(), "y ~ x", &model, "no value at row 2, column 'x'"),
    ] {
        let output = gam(&["fit", data, formula, "--out", out]);
        let error = stderr(&output);
        assert!(!output.status.success(), "{data} {formula}: {error}");
        assert!(error.contains(expected), "{data} {formula}: {error}");
    }
}

/// A saved model the engine cannot read is a data refusal
/// (`FittedModelError::error_category`), the category `gamfit.load` raises for
/// the same file, on every command that loads one.
#[test]
fn every_post_fit_command_rejects_a_bad_model_with_a_named_error() {
    let scratch = Scratch::new();
    let model = "corrupt-model.gam";
    scratch.write(model, "not a saved GAM");
    scratch.write("data.csv", "y,x\n1,2\n");
    for args in [
        &["predict", model, "data.csv", "--out", "out.csv"][..],
        &["transformation-score", model, "data.csv", "--out", "out.csv"],
        &["latent-residual", model, "data.csv", "--out", "out.csv"],
        &["diagnose", model, "data.csv"],
        &["residuals", model, "data.csv", "--type", "response"],
        &["partial-effect", model, "--term", "s(x)"],
        &["summary", model],
        &["compare", model],
        &["sample", model, "data.csv", "--out", "out.csv"],
        &["generate", model, "data.csv", "--out", "out.csv"],
        &["report", model, "data.csv", "out.csv"],
    ] {
        let error = scratch.refusal(args, Data);
        assert!(error.contains("failed to parse model"), "{args:?}: {error}");
        assert!(error.contains(model), "{args:?}: {error}");
    }
}

#[test]
fn diagnose_rejects_removed_no_op_alo_flag() {
    let error = Scratch::new().refusal(&["diagnose", "model.gam", "data.csv", "--alo"], Formula);
    assert!(error.contains("unexpected argument '--alo'"), "{error}");
}

/// A smooth of a string column would treat the level codes as a number line. The formula is refused,
/// and the message names the column, its first non-numeric value and the terms that take a factor.
#[test]
fn a_smooth_of_a_string_column_is_a_formula_error_naming_the_column() {
    let scratch = Scratch::new();
    let mut csv = String::from("y,x,grp\n");
    for i in 0..60 {
        let level = ["north", "south", "east"][i % 3];
        csv.push_str(&format!("{},{},{level}\n", (i as f64 * 0.37).sin(), i as f64 / 60.0));
    }
    scratch.write("data.csv", &csv);
    for formula in ["y ~ s(grp)", "y ~ s(x) + s(grp)", "y ~ te(x, grp)", "y ~ linear(grp)"] {
        let error = scratch.refusal(&["fit", "data.csv", formula, "--out", "model.gam"], Formula);
        for part in ["'grp'", "'north' at row 1", "factor(grp)", "s(x, by=grp)"] {
            assert!(error.contains(part), "{formula} does not name {part:?}: {error}");
        }
    }
    scratch.gam(&["fit", "data.csv", "y ~ s(x, by=grp)", "--out", "model.gam"]);
}

/// `y ~ s(x) + g + factor(k)` in `model.gam`, on 90 rows with a string factor `g` (`L0` to `L2`) and a
/// factor `k` of numeric codes (0 to 2).
fn fit_factors(scratch: &Scratch) {
    let mut rows = String::from("y,x,g,k\n");
    for i in 0..90 {
        let x = f64::from(i) / 90.0;
        let (level, code) = (i % 3, (i / 3) % 3);
        let y = (6.0 * x).sin()
            + f64::from(level)
            + 0.5 * f64::from(code)
            + 0.05 * f64::from(i % 7);
        rows.push_str(&format!("{y},{x},L{level},{code}\n"));
    }
    scratch.write("training.csv", &rows);
    scratch.gam(&["fit", "training.csv", "y ~ s(x) + g + factor(k)", "--out", "model.gam"]);
}

#[test]
fn cli_predict_names_the_refused_cell_and_prints_its_remedy() {
    let scratch = Scratch::new();
    fit_factors(&scratch);
    for (row, problem, remedy) in [
        ("NaN,L1,1", "non-finite value at row 2, column 'x'", "help: Drop or impute"),
        (
            "0.5,LNEW,1",
            "unseen level 'LNEW' in categorical column 'g' at row 2",
            "help: Map the label",
        ),
        ("0.5,L1,7", "unseen level '7' in categorical column 'k' at row 2", "help: Map the label"),
    ] {
        scratch.write("new.csv", &format!("x,g,k\n0.5,L0,0\n{row}\n"));
        let error = scratch.refusal(&["predict", "model.gam", "new.csv", "--out", "out.csv"], Data);
        assert!(error.contains(problem) && error.contains(remedy), "{row}: {error}");
    }
}

/// Every command that reads data for a saved model uses `predict`'s loader, so a refused cell has the
/// data category and the `help:` line on each of them.
#[test]
fn post_fit_commands_keep_the_data_refusal_category_and_remedy() {
    let scratch = Scratch::new();
    fit_factors(&scratch);
    scratch.write("nan.csv", "y,x,g,k\n1.0,0.5,L0,0\n2.0,NaN,L1,1\n");
    for args in [
        &["residuals", "model.gam", "nan.csv", "--type", "response"][..],
        &["diagnose", "model.gam", "nan.csv"],
        &["sample", "model.gam", "nan.csv", "--out", "posterior.csv"],
        &["generate", "model.gam", "nan.csv", "--out", "generated.csv"],
        &["report", "model.gam", "nan.csv", "report.html"],
    ] {
        let error = scratch.refusal(args, Data);
        assert!(error.contains("non-finite value at row 2, column 'x'"), "{args:?}: {error}");
        assert!(error.contains("help: Drop or impute"), "{args:?}: {error}");
    }
}

#[test]
fn expectile_tau_is_held_to_the_expectile_family_and_the_open_unit_interval() {
    let scratch = Scratch::new();
    let data = fixture("bug_hunt_expectile_frailty_guard.csv");
    let with = |extra: &[&'static str]| {
        [&["fit", &data, "y ~ s(x)", "--out", "model.gam"][..], extra].concat()
    };
    // Any other family refuses the asymmetry: the inferred one, a named one, and location-scale.
    for extra in [
        &["--expectile-tau", "0.9"][..],
        &["--family", "gaussian", "--expectile-tau", "0.9"],
        &["--predict-noise", "s(x)", "--expectile-tau", "0.9"],
        &["--family", "gaussian", "--expectile-tau", "0.1,0.9"],
    ] {
        let error = scratch.refusal(&with(extra), Formula);
        assert!(error.contains("requires family = \"expectile\""), "{extra:?}: {error}");
    }
    for tau in ["0", "1", "1.5"] {
        let error = scratch.refused(&with(&["--family", "expectile", "--expectile-tau", tau]));
        assert!(error.contains("in (0, 1)"), "{tau}: {error}");
    }
    scratch.gam(&with(&["--family", "expectile", "--expectile-tau", "0.9"]));
}

/// `--family` takes the names `gamfit.fit(..., family=...)` takes, because both hand the string to the
/// library's one resolver (#4574).
#[test]
fn family_flag_accepts_the_library_family_names() {
    let scratch = Scratch::new();
    let data = fixture("bug_hunt_explicit_family_gamma.csv");
    let with = |family: &'static str| {
        ["fit", &data, "y ~ x", "--family", family, "--out", "model.gam"]
    };
    for family in ["gamma", "Gamma(log)"] {
        scratch.gam(&with(family));
    }
    for (family, reason) in [
        ("nb", "unknown family `nb`; use `negative-binomial`"),
        ("gamma-log", "unknown family `gamma-log`; use `gamma(log)`"),
        ("gama", "unknown family 'gama'"),
    ] {
        let error = scratch.refused(&with(family));
        assert!(error.contains(reason), "{error}");
    }
}
