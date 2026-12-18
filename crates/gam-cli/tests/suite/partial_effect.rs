//! `gam partial-effect` writes the part of one term in the predictor, as JSON or as a table.

use crate::support::Scratch;

/// `sin(2πx)` and three groups with the effects 0, 1 and −0.5, in `model.gam`.
fn fit(scratch: &Scratch) {
    let rows: String = (0..240)
        .map(|i| {
            let x = (i as f64 + 0.5) / 240.0;
            let (group, effect) = [("a", 0.0), ("b", 1.0), ("c", -0.5)][i % 3];
            let noise = 0.4 * ((i as f64 * 0.754_877_666_2).fract() - 0.5);
            format!("{},{x},{group}\n", (std::f64::consts::TAU * x).sin() + effect + noise)
        })
        .collect();
    scratch.write("train.csv", &format!("y,x,g\n{rows}"));
    scratch.gam(&["fit", "train.csv", "y ~ s(x) + g", "--out", "model.gam"]);
}

#[test]
fn the_curve_of_a_smooth_lies_inside_its_two_bands() {
    let scratch = Scratch::new();
    fit(&scratch);
    let options = ["--n-points", "40", "--out", "curve.json"];
    scratch.gam(&[&["partial-effect", "model.gam", "--term", "s(x)"][..], &options].concat());
    let curve: serde_json::Value =
        serde_json::from_str(&scratch.read("curve.json")).expect("a JSON document");
    assert_eq!(curve["term"], "s(x)");
    assert_eq!(curve["axes"], serde_json::json!(["x"]));
    assert_eq!(curve["scale"], "linear_predictor");
    // The band for the whole curve is wider than the one for each point.
    let series = ["simultaneous_lower", "lower", "fit", "upper", "simultaneous_upper"].map(|name| {
        let values = curve[name].as_array().unwrap_or_else(|| panic!("no {name}: {curve}"));
        values.iter().map(|value| value.as_f64().expect("a number")).collect::<Vec<_>>()
    });
    assert_eq!(series[2].len(), 40);
    for point in 0..40 {
        let across = series.each_ref().map(|values| values[point]);
        assert!(across.is_sorted_by(|below, above| below < above), "point {point}: {across:?}");
    }
}

#[test]
fn a_factor_keeps_the_order_and_the_labels_of_the_grid() {
    let scratch = Scratch::new();
    fit(&scratch);
    scratch.write("levels.csv", "g\nc\na\nb\n");
    let options = ["--grid", "levels.csv", "--out", "groups.csv"];
    scratch.gam(&[&["partial-effect", "model.gam", "--term", "g"][..], &options].concat());
    let (header, rows) = scratch.table("groups.csv");
    let bands = ["lower", "upper", "simultaneous_lower", "simultaneous_upper"];
    assert_eq!(header, [&["g", "fit", "se"][..], &bands].concat());
    assert_eq!(rows.iter().map(|row| &row[0]).collect::<Vec<_>>(), ["c", "a", "b"]);
    let [c, a, b] = scratch.column("groups.csv", "fit")[..] else { panic!("three groups") };
    assert!((b - a - 1.0).abs() < 0.2, "{b} - {a}");
    assert!((c - a + 0.5).abs() < 0.2, "{c} - {a}");
}

#[test]
fn a_partial_effect_that_cannot_be_given_is_refused() {
    let scratch = Scratch::new();
    fit(&scratch);
    scratch.write("unknown.csv", "g\nd\n");
    scratch.write("other.csv", "x\n0.5\n");
    for (term, options, part) in [
        ("g", &["--grid", "unknown.csv"][..], "\"d\" is not a level"),
        ("g", &["--grid", "other.csv"], "must be exactly the term's axes"),
        ("s(x)", &["--out", "curve.txt"], ".csv or .json"),
        ("s(nope)", &[], "s(nope)"),
        ("s(x)", &["--n-points", "5", "--grid", "other.csv"], "cannot be used with"),
    ] {
        let error =
            scratch.refused(&[&["partial-effect", "model.gam", "--term", term][..], options].concat());
        assert!(error.contains(part), "{term} {options:?} does not name {part:?}: {error}");
    }
}
