use gam::inference::formula_dsl::parse_linkwiggle_formulaspec;

/// An option that could not be read once fell back to its default without a word (#377), and
/// an error about `timewiggle` spoke of `linkwiggle` (#373).
#[test]
fn a_wiggle_option_is_read_or_refused_under_the_name_of_its_term_377_373() {
    for term in ["linkwiggle", "timewiggle"] {
        let parse = |options: &[(&str, &str)]| {
            let raw: Vec<String> = options.iter().map(|(k, v)| format!("{k}={v}")).collect();
            let options = options.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            parse_linkwiggle_formulaspec(&options, &format!("{term}({})", raw.join(", ")))
        };
        for (name, value, reason) in [
            ("internal_knots", "-3", "internal_knots"),
            ("internal_knots", "abc", "not a non-negative integer"),
            ("internal_knots", "6.5", "not a non-negative integer"),
            ("degree", "-3", "not a non-negative integer"),
            ("degree", "abc", "degree"),
            ("degree", "6.5", "not a non-negative integer"),
            ("double_penalty", "ture", "not a boolean"),
            ("internal_knots", "0", &format!("{term}() requires internal_knots > 0")[..]),
            ("degree", "0", &format!("{term}() requires degree >= 1")[..]),
        ] {
            let error = parse(&[(name, value)]).expect_err("a value that cannot be used");
            assert!(error.contains(reason), "{term}({name}={value}): {error}");
        }
        let read = parse(&[("degree", "3"), ("internal_knots", "5"), ("double_penalty", "false")])
            .expect("values that can be used");
        assert_eq!((read.degree, read.num_internal_knots, read.double_penalty), (3, 5, false));
    }
}
