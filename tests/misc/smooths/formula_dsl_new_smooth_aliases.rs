//! Parser-level tests for the smooth-family formula function names and options.

use gam::inference::formula_dsl::{ParsedTerm, parse_formula};

// The name of a smooth function is the `bs=` option of the parsed term.

fn smooth_options(
    parsed: &gam::inference::formula_dsl::ParsedFormula,
) -> &std::collections::BTreeMap<String, String> {
    for term in &parsed.terms {
        if let ParsedTerm::Smooth { options, .. } = term {
            return options;
        }
    }
    panic!("no smooth term in parsed formula");
}

#[test]
fn a_smooth_function_has_one_name() {
    for (canonical, vars, removed) in [
        ("cyclic", "t", &["periodic", "cc", "cp"][..]),
        ("sphere", "lat, lon", &["sos", "spherical", "s2"][..]),
        ("tps", "u, v", &["thinplate", "thin_plate"][..]),
    ] {
        let f = format!("y ~ {canonical}({vars}, k=10)");
        let parsed = parse_formula(&f).unwrap_or_else(|e| panic!("`{f}` parse failed: {e}"));
        assert_eq!(smooth_options(&parsed).get("bs").map(String::as_str), Some(canonical));
        for name in removed {
            let f = format!("y ~ {name}({vars}, k=10)");
            let err = match parse_formula(&f) {
                Ok(_) => panic!("removed spelling `{name}()` parsed"),
                Err(e) => e.to_string(),
            };
            assert!(
                err.contains(&format!("`{name}`")) && err.contains(&format!("use `{canonical}()`")),
                "`{f}` does not name `{canonical}()`: {err}"
            );
        }
    }
}

#[test]
fn sphere_methods_parse_and_removed_method_spellings_name_the_canonical_one() {
    for method in ["sobolev", "harmonic"] {
        let f = format!("y ~ sphere(lat, lon, k=10, method={method})");
        let parsed = parse_formula(&f).unwrap_or_else(|e| panic!("`{f}` parse failed: {e}"));
        let opts = smooth_options(&parsed);
        assert!(
            opts.get("method").is_some(),
            "method= dropped at parse for `{f}`"
        );
    }
    for (removed, canonical) in [
        ("wahba", "sobolev"),
        ("spherical_harmonic", "harmonic"),
    ] {
        let f = format!("y ~ sphere(lat, lon, k=10, method={removed})");
        let err = match parse_formula(&f) {
            Ok(_) => panic!("removed sphere method `{removed}` parsed"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains(&format!("`{removed}`")) && err.contains(&format!("use `{canonical}`")),
            "`{f}` error does not name the canonical `{canonical}`: {err}"
        );
    }
}

#[test]
fn an_option_keeps_its_list_value() {
    let f = "y ~ te(theta, h, period=[2*pi, None], k=5)";
    let parsed = parse_formula(f).unwrap_or_else(|e| panic!("`{f}` parse failed: {e}"));
    let options = smooth_options(&parsed);
    assert_eq!(options.get("period").map(String::as_str), Some("[2*pi, None]"));
}

#[test]
fn matern_nu_decimal_and_fraction_both_parse() {
    for nu in ["1/2", "0.5", "3/2", "1.5", "5/2", "2.5"] {
        let f = format!("y ~ matern(x, nu={nu})");
        parse_formula(&f).unwrap_or_else(|e| panic!("`{f}` parse failed: {e}"));
    }
}

#[test]
fn periodic_period_decimal_and_2pi_expressions_parse() {
    for spec in [
        "period=6.283185307179586",
        "period=2*pi",
        "period=1.0",
        "period=100",
    ] {
        let f = format!("y ~ s(t, periodic=true, {spec})");
        parse_formula(&f).unwrap_or_else(|e| panic!("`{f}` parse failed: {e}"));
    }
}

#[test]
fn difference_smooth_options_parse_by_and_sz() {
    let parsed = parse_formula("y ~ s(x, by=group, k=8) + s(group, x, bs='sz')")
        .expect("difference-smooth formula parses");
    let mut saw_by = false;
    let mut saw_sz = false;
    for term in &parsed.terms {
        if let ParsedTerm::Smooth { options, vars, .. } = term {
            if options.get("by").map(String::as_str) == Some("group") {
                saw_by = true;
            }
            if options.get("bs").map(String::as_str) == Some("sz") {
                assert_eq!(vars, &vec!["group".to_string(), "x".to_string()]);
                saw_sz = true;
            }
        }
    }
    assert!(saw_by, "by= option was not retained");
    assert!(saw_sz, "bs=sz option was not retained");
}
