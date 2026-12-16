//! `gam fit` refuses degenerate data with the library's own messages, the ones Python raises.

use crate::support::Scratch;

/// The refusal of `y ~ TERM` on `csv`.
fn refusal(csv: &str, term: &str, options: &[&str]) -> String {
    let scratch = Scratch::new();
    scratch.write("data.csv", csv);
    let formula = format!("y ~ {term}");
    scratch.refused(&[&["fit", "data.csv", &formula, "--out", "model.gam"][..], options].concat())
}

#[test]
fn cli_fit_reports_degenerate_inputs_at_the_shared_boundary() {
    for (csv, term, problem) in [
        ("y,x\n0,0\n1,NaN\n2,1\n", "x", "non-finite"),
        ("y,x\n0,0\n1,inf\n2,1\n", "x", "non-finite"),
        ("y,x\n0,0\n1,-inf\n2,1\n", "x", "non-finite"),
        ("y,x\n0,NA\n1,4\n2,NA\n", "x", "only one non-missing value"),
        ("y,g\n0,only\n1,only\n2,only\n", "g", "fewer than two levels"),
        ("y,x,x\n0,0,1\n1,1,0\n2,2,1\n", "x", "duplicate"),
    ] {
        let error = refusal(csv, term, &["--family", "gaussian"]);
        assert!(error.contains(&format!("column '{term}'")), "{error}");
        assert!(error.contains(problem), "{error}");
    }
    let error = refusal("y,x\n", "x", &["--family", "gaussian"]);
    assert!(error.contains("no rows"), "{error}");
}

#[test]
fn cli_fit_reports_family_support_weight_and_row_errors_at_the_shared_boundary() {
    // A Poisson response is any non-negative number: a fraction has its quasi-likelihood (#4572).
    let counts = "y,x,w\n1,0.1,1\n0,0.2,1\n-2.5,0.3,1\n3,0.4,1\n1,0.5,1\n";
    let negative_weight = "y,x,w\n1,0.1,1\n0,0.2,1\n2,0.3,-1\n3,0.4,1\n1,0.5,1\n";
    let zero_weights = "y,x,w\n1,0.1,0\n0,0.2,0\n2,0.3,0\n3,0.4,0\n1,0.5,0\n";
    let weighted = ["--family", "gaussian", "--weights-column", "w"];
    for (csv, options, parts) in [
        (
            counts,
            &["--family", "poisson-log"][..],
            &["column 'y'", "Poisson family", "first offending row 3 has value -2.5"][..],
        ),
        (
            negative_weight,
            &weighted,
            &["column 'w'", "must be non-negative; found -1 at row 3"],
        ),
        (zero_weights, &weighted, &["column 'w'", "no positive weight"]),
        ("y,x\n0.3,0.5\n", &["--family", "gaussian"], &["too few rows"]),
    ] {
        let error = refusal(csv, "x", options);
        for part in parts {
            assert!(error.contains(part), "no {part:?}: {error}");
        }
    }
}
