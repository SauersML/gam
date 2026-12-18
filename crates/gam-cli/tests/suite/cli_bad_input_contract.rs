//! A bad input ends the program with the exit code of its category and a message that names it.

use crate::support::{SUBJECTS, Scratch, fixture};
use gam::ErrorCategory::{Data, Formula};
use serde_json::json;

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
    let scratch = Scratch::new();
    scratch.write("good.csv", "y,x\n1,1\n2,2\n3,4\n");
    scratch.write("semicolons.csv", "y;x\n1;1\n2;2\n3;4\n");
    scratch.write("hole.csv", "y,x\n1,1\n2,\n3,4\n");
    for (data, formula, out, expected) in [
        ("y ~ x", "good.csv", "model.gam", "the data file comes first"),
        ("good.csv", "y ~ x", "missing/model.gam", "does not exist"),
        ("semicolons.csv", "y ~ x", "model.gam", "tabs or semicolons"),
        ("hole.csv", "y ~ x", "model.gam", "no value at row 2, column 'x'"),
    ] {
        let error = scratch.refused(&["fit", data, formula, "--out", out]);
        assert!(error.contains(expected), "{data} {formula}: {error}");
    }
}

/// A request document has the formula and every setting, so neither may be given beside it.
#[test]
fn a_request_document_stands_alone() {
    let request = ["fit", "train.csv", "--request", "request.json", "--out", "model.gam"];
    for extra in [&["y ~ x"][..], &["--family", "auto"]] {
        let error = Scratch::new().refusal(&[&request[..], extra].concat(), Formula);
        assert!(error.contains("cannot be used with"), "{extra:?}: {error}");
    }
}

/// A setting is refused with the same words from the command line and from a request document. The
/// program once read some settings from the command line alone, so a document lost them.
#[test]
fn a_setting_is_refused_alike_from_flags_and_from_a_request() {
    let slopes = "x,z,y\n-1.4,-1.3,0\n-1.1,-0.8,0\n-0.9,-0.5,0\n-0.6,-0.3,0\n-0.3,0.0,1\n\
                  0.0,0.3,0\n0.2,0.5,1\n0.5,0.8,1\n0.8,1.3,1\n1.0,-0.5,0\n1.2,0.5,1\n1.4,0.8,1\n";
    let line = "x,y\n-1.0,0.2\n-0.5,0.4\n0.0,0.9\n0.5,1.1\n1.0,1.6\n1.5,2.0\n";
    let classes = "x,y\n-1.0,a\n0.0,b\n1.0,c\n-0.5,a\n0.5,b\n1.5,c\n";
    let survival = "Surv(entry, exit, event) ~ x";
    let of_score = "1 + s(z, bs=duchon, centers=6)";
    for (table, formula, flags, config, parts) in [
        (
            slopes,
            "y ~ x + z",
            &["--slope-formula", "1", "--z-column", "z"][..],
            json!({"slope_formula": "1", "z_column": "z"}),
            &["reserves z column 'z'", "main formula"][..],
        ),
        (
            slopes,
            "y ~ x",
            &["--slope-formula", of_score, "--z-column", "z"],
            json!({"slope_formula": of_score, "z_column": "z"}),
            &["reserves z column 'z'", "slope_formula"],
        ),
        (
            classes,
            "y ~ x",
            &["--family", "multinomial", "--firth"],
            json!({"family": "multinomial", "firth": true}),
            &["manual firth is not accepted for the multinomial family"],
        ),
        (
            line,
            "y ~ x",
            &["--baseline-target", "weibull"],
            json!({"baseline_target": "weibull"}),
            &["read only by the survival fit path"],
        ),
        (
            SUBJECTS,
            survival,
            &["--family", "gaussian"],
            json!({"family": "gaussian"}),
            &["conflicts with a Surv(...) response"],
        ),
    ] {
        let scratch = Scratch::new();
        scratch.write("train.csv", table);
        scratch.write_request(formula, config);
        let fit = ["fit", "train.csv", "--out", "model.gam"];
        let from_flags = scratch.refused(&[&fit[..], &[formula], flags].concat());
        let from_request = scratch.refused(&[&fit[..], &["--request", "request.json"]].concat());
        assert_eq!(from_flags, from_request, "{formula} {flags:?}");
        for part in parts {
            assert!(from_flags.contains(part), "{flags:?} does not name {part:?}: {from_flags}");
        }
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

/// The labeled rows of `--conformal` and the rows for a multinomial model have readers of their own.
/// They keep category and remedy as well. A table without rows, or without a column the model was
/// fitted on, is the data's fault everywhere; a column that only an option names is the call's.
#[test]
fn every_way_to_predict_keeps_the_data_refusal_category_and_remedy() {
    let scratch = Scratch::new();
    let mut draw = crate::support::normal_draws(7);
    let mut rows = String::from("y,x,kind\n");
    for i in 0..90 {
        let x = f64::from(i) / 90.0;
        let kind = ["a", "b", "c"][(3.0 * x + 0.8 * draw()).clamp(0.0, 2.0) as usize];
        rows.push_str(&format!("{},{x},{kind}\n", x + 0.1 * draw()));
    }
    scratch.write("training.csv", &rows);
    scratch.write("nan.csv", "y,x\n1.0,0.5\n2.0,NaN\n");
    scratch.write("new.csv", "x\n0.5\n");
    scratch.write("empty.csv", "y,x\n");
    scratch.write("lacking.csv", "z\n0.5\n");
    let fit = |formula: &str, family: &str, model: &str| {
        scratch.gam(&["fit", "training.csv", formula, "--family", family, "--out", model]);
    };
    fit("y ~ x", "gaussian", "line.gam");
    fit("kind ~ x", "multinomial", "kinds.gam");
    let out = ["--out", "out.csv"];
    for labeled in ["--training-data", "--calibration"] {
        let args = ["predict", "line.gam", "new.csv", "--conformal", labeled, "nan.csv"];
        let error = scratch.refusal(&[&args[..], &out].concat(), Data);
        assert!(error.contains("non-finite value at row 2, column 'x'"), "{labeled}: {error}");
        assert!(error.contains("help: Drop or impute"), "{labeled}: {error}");
    }
    for model in ["line.gam", "kinds.gam"] {
        let error = scratch.refusal(&[&["predict", model, "empty.csv"][..], &out].concat(), Data);
        assert!(error.contains("no rows"), "{model}: {error}");
        let error = scratch.refusal(&[&["predict", model, "lacking.csv"][..], &out].concat(), Data);
        assert!(error.contains("column 'x' not found"), "{model}: {error}");
    }
    let args = ["predict", "line.gam", "new.csv", "--offset-column", "exposure"];
    let error = scratch.refusal(&[&args[..], &out].concat(), Formula);
    assert!(error.contains("column 'exposure' not found"), "{error}");
}

/// The tables of `gam fit-events` have their own reader, with the same categories: a cell that
/// can't be read and a history that can't be are the data's fault, a wrong formula is the call's.
#[test]
fn an_event_table_that_cannot_be_used_is_a_data_refusal() {
    let scratch = Scratch::new();
    scratch.write("events.csv", "id,time,mark\na,1,visit\n");
    let tables = ["fit-events", "--subjects", "subjects.csv", "--events", "events.csv"];
    let fit = |formula: &'static str| [&tables[..], &["--formula", formula]].concat();
    scratch.write("subjects.csv", "id,entry,exit\na,0,4\nb,0,soon\n");
    let error = scratch.refusal(&fit("1"), Data);
    assert!(error.contains("subjects.csv: exit \"soon\" is not a number"), "{error}");
    scratch.write("subjects.csv", "id,entry,exit\na,0,0.5\nb,0,4\n");
    let error = scratch.refusal(&fit("1"), Data);
    assert!(error.contains("has an event at 1, after its exit 0.5"), "{error}");
    scratch.write("subjects.csv", "id,entry,exit\na,0,4\nb,0,4\n");
    scratch.refusal(&fit("s(time"), Formula);
    // One missing number once made a category of the column, with a level for each number.
    scratch.write("covariates.csv", "id,start,x\na,0,1.5\nb,0,NA\n");
    let error = scratch.refusal(&[&fit("1")[..], &["--covariates", "covariates.csv"]].concat(), Data);
    assert!(error.contains("covariate \"x\" is missing or not finite in row 2"), "{error}");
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
