#![cfg(test)]

use super::{
    ParsedFormula, ParsedTerm, column_reference, formula_response_column, parse_formula,
    parse_formula_dsl, parse_function_call, parse_linkwiggle_formulaspec, parsed_term_column_names,
    parsed_terms_reference_column, unquote_column, validate_marginal_slope_z_alias_exclusion,
    validate_marginal_slope_z_column_exclusion,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};

#[test]
fn parsed_term_column_names_includes_by_smooth_grouping_variable() {
    // The model's input contract must include a smooth's `by=` column, not
    // just its positional variable. `s(x, by=g)` consumes both `x` and `g`
    // (`term_builder` reads `options["by"]`); dropping `g` from the
    // required/consumable set would either omit a genuine predictor at fit
    // (CLI projected load) or — worse — make predict silently project the
    // `g` column away (#840 regression). A bare main effect and an
    // interaction round out the variant coverage.
    let parsed =
        parse_formula("y ~ s(x, by=g) + z + a:b").expect("formula with a by= smooth parses");
    let mut cols = BTreeSet::<String>::new();
    parsed_term_column_names(&parsed.terms, &mut cols);
    for expected in ["x", "g", "z", "a", "b"] {
        assert!(
            cols.contains(expected),
            "parsed_term_column_names dropped '{expected}'; got {cols:?}"
        );
    }
    // The response is never a *term* column (it is handled separately).
    assert!(
        !cols.contains("y"),
        "response leaked into term columns: {cols:?}"
    );
}

#[test]
fn linkwiggle_parser_does_not_bake_in_cubic_only_restriction() {
    // Regression for #384: the cubic-only constraint belongs to the
    // score-warp / link-deviation `DeviationRuntime`, NOT to this shared
    // parser. `parse_linkwiggle_formulaspec` also feeds `timewiggle` and
    // the location-scale survival path, whose general monotone I-spline
    // value basis honors any `degree >= 2`. So the parser must accept
    // non-cubic degrees and carry them through verbatim; the cubic gate is
    // applied downstream only where the cubic-only runtime is built. A
    // prior fix wrongly forced `degree == 3` here, breaking timewiggle and
    // location-scale callers — this pins that the parser stays general.
    for deg in [2usize, 4, 5, 10] {
        let mut options = BTreeMap::new();
        options.insert("degree".to_string(), deg.to_string());
        options.insert("internal_knots".to_string(), "3".to_string());
        let raw = format!("timewiggle(degree={deg}, internal_knots=3)");
        let spec = parse_linkwiggle_formulaspec(&options, &raw)
            .expect("non-cubic wiggle degree must parse at the shared layer");
        assert_eq!(
            spec.degree, deg,
            "parser must carry the requested degree through verbatim"
        );
    }

    // The only universal lower bound the shared parser enforces is that a
    // polynomial degree is positive.
    let mut zero = BTreeMap::new();
    zero.insert("degree".to_string(), "0".to_string());
    zero.insert("internal_knots".to_string(), "3".to_string());
    let err = parse_linkwiggle_formulaspec(&zero, "linkwiggle(degree=0, internal_knots=3)")
        .expect_err("degree=0 must be rejected");
    assert!(
        err.contains("degree >= 1"),
        "error should state the positive-degree lower bound, got: {err}"
    );
}

#[test]
fn parses_nested_formula_terms() {
    let parsed =
        parse_formula_dsl("log(y) ~ x1 + s(log(x2 + 1), bs=\"tps\", k=10) + te(x3, x4)")
            .expect("parse");
    assert_eq!(parsed.response_expr, "log(y)");
    assert_eq!(parsed.rhs_terms.len(), 3);
    assert_eq!(parsed.rhs_terms[0], "x1");
    assert_eq!(parsed.rhs_terms[1], "s(log(x2 + 1), bs=\"tps\", k=10)");
    assert_eq!(parsed.rhs_terms[2], "te(x3, x4)");
}

/// Parse `y ~ {term}` and return the error text.
fn term_error(term: &str) -> String {
    match parse_formula(&format!("y ~ {term}")) {
        Ok(parsed) => panic!("`{term}` parsed but must be refused: {:?}", parsed.terms),
        Err(err) => err.to_string(),
    }
}

#[test]
fn removed_formula_spellings_error_and_name_the_canonical_one() {
    // One spelling per behavior (SPEC R25): each removed spelling is a
    // parse error that names the single supported spelling.
    let cases = [
        ("s(x, bs=tp)", "unknown smooth type `tp`; use `tps`"),
        ("s(x, bs='gp')", "unknown smooth type `gp`; use `matern`"),
        ("s(x, bs=cs)", "unknown smooth type `cs`; use `cr`"),
        ("s(x, bs=cc)", "unknown smooth type `cc`; use `cyclic`"),
        ("s(x, bs=cp)", "unknown smooth type `cp`; use `cyclic`"),
        ("s(x, bs=periodic)", "unknown smooth type `periodic`; use `cyclic`"),
        ("s(x, bs='cyclic-ps')", "unknown smooth type `cyclic-ps`; use `cyclic`"),
        ("s(x, bs=mkappa)", "unknown smooth type `mkappa`; use `curv`"),
        ("s(x, bs=web)", "unknown smooth type `web`; use `mjs`"),
        ("te(x, z, bs=c('cc','ps'))", "unknown smooth type `cc`; use `cyclic`"),
        ("te(x, z, bs=['tp','cr'])", "unknown smooth type `tp`; use `tps`"),
        ("s(x, type=ps)", "unknown option `type` in s(); use `bs`"),
        ("s(x, basis_dim=8)", "unknown option `basis_dim` in s(); use `k`"),
        ("s(x, basisdim=8)", "unknown option `basisdim` in s(); use `k`"),
        ("te(x, z, m=2)", "unknown option `m` in te(); use `penalty_order`"),
        ("sphere(lat, lon, kernel=sobolev)", "unknown option `kernel` in sphere(); use `method`"),
        ("sphere(lat, lon, method=wahba)", "unknown sphere method `wahba` in sphere(); use `sobolev`"),
        ("sphere(lat, lon, method='wahba-sobolev')", "unknown sphere method `wahba-sobolev` in sphere(); use `sobolev`"),
        ("s(x, boundary=clamped)", "unknown option `boundary` in s(); use `bc`"),
        ("s(x, period_start=0, period_end=1)", "unknown option `period_end` in s(); give the length of the period and where it starts, e.g. period=24, origin=0"),
        ("constrain(x, min=0)", "unknown term function `constrain`; use `linear()`"),
        ("constraint(x, min=0)", "unknown term function `constraint`; use `linear()`"),
        ("box(x, min=0, max=1)", "unknown term function `box`; use `linear()`"),
        ("nonnegative_coef(x)", "unknown term function `nonnegative_coef`; use `nonnegative()`"),
        ("nonpositive_coef(x)", "unknown term function `nonpositive_coef`; use `nonpositive()`"),
        ("re(g)", "unknown term function `re`; use `group()`"),
        ("tensor(x, z)", "unknown term function `tensor`; use `te()`"),
        ("interaction(x, z)", "unknown term function `interaction`; use `te()`"),
        ("periodic(x)", "unknown term function `periodic`; use `cyclic()`"),
        ("cc(x)", "unknown term function `cc`; use `cyclic()`"),
        ("measurejet(x, z)", "unknown term function `measurejet`; use `mjs()`"),
        ("web(x, z)", "unknown term function `web`; use `mjs()`"),
        ("curvature(x, z)", "unknown term function `curvature`; use `curv()`"),
        ("mkappa(x, z)", "unknown term function `mkappa`; use `curv()`"),
        ("linear(x, lower=0)", "unknown option `lower` in linear(); use `min`"),
        ("linear(x, upper=1)", "unknown option `upper` in linear(); use `max`"),
        ("bounded(x, min=0, max=1, pull=uniform)", "unknown option `pull` in bounded(); use `prior`"),
        ("bounded(x, min=0, max=1, prior=log-jacobian)", "unknown bounded() prior `log-jacobian`; use `uniform`"),
        ("bounded(x, min=0, max=1, prior=jacobian)", "unknown bounded() prior `jacobian`; use `uniform`"),
        ("bounded(x, min=0, max=1, prior=none)", "unknown bounded() prior `none`; use `uniform`"),
    ];
    for (term, expected) in cases {
        let err = term_error(term);
        assert!(err.contains(expected), "`{term}` error `{err}` must contain `{expected}`");
    }
}

/// `bounded(prior=uniform)` is flat on the coefficient over the box: the
/// same posterior as the unpenalised boxed `linear()` term, so it must be
/// that term and publish its truncated posterior mean (#3479), not a
/// separate latent-logit route whose mode differs from it.
#[test]
fn bounded_uniform_prior_is_the_unpenalised_boxed_linear_term() {
    let uniform = parse_formula("y ~ bounded(x, min=1, max=3, prior=uniform)")
        .expect("bounded(prior=uniform) parses");
    match uniform.terms.as_slice() {
        [ParsedTerm::Linear {
            name,
            explicit: true,
            double_penalty: false,
            coefficient_min: Some(min),
            coefficient_max: Some(max),
        }] => {
            assert_eq!(name, "x");
            assert_eq!((*min, *max), (1.0, 3.0));
        }
        other => panic!("bounded(prior=uniform) must lower to the boxed linear term: {other:?}"),
    }
    let err = term_error("bounded(x, min=1, max=3, prior=uniform, double_penalty=true)");
    assert!(
        err.contains("cannot also carry the double_penalty ridge"),
        "a flat box with a ridge must be refused, got `{err}`"
    );
}

#[test]
fn canonical_formula_spellings_parse() {
    for term in [
        "s(x, bs=tps, k=8)",
        "s(x, bs=matern)",
        "s(x, bs=cr, penalty_order=2)",
        "s(x, bs=cyclic)",
        "te(x, z, bs=c('cyclic','ps'))",
        "sphere(lat, lon, method=sobolev)",
        "sphere(lat, lon, method=harmonic)",
        "linear(x, min=0, max=1)",
        "nonnegative(x)",
        "nonpositive(x)",
        "group(g)",
        "te(x, z)",
        "cyclic(x)",
        "mjs(x, z)",
        "curv(x, z)",
        "bounded(x, min=0, max=1, prior=uniform)",
    ] {
        parse_formula(&format!("y ~ {term}"))
            .unwrap_or_else(|err| panic!("canonical `{term}` must parse: {err}"));
    }
}

#[test]
fn function_form_sets_its_basis_and_refuses_a_different_one() {
    for (term, basis) in [
        ("tps(x, z)", "tps"),
        ("cyclic(x)", "cyclic"),
        ("mjs(x, z)", "mjs"),
        ("curv(x, z)", "curv"),
        ("matern(x)", "matern"),
        ("duchon(x)", "duchon"),
    ] {
        let parsed = parse_formula(&format!("y ~ {term}")).expect("parse");
        match &parsed.terms[0] {
            ParsedTerm::Smooth { options, .. } => {
                assert_eq!(options.get("bs").map(String::as_str), Some(basis), "{term}");
                assert!(!options.contains_key("type"), "{term}");
            }
            other => panic!("expected a smooth for {term}, got {other:?}"),
        }
    }
    let err = term_error("cyclic(x, bs=ps)");
    assert!(
        err.contains("cyclic() is the `cyclic` smooth and cannot take bs=`ps`"),
        "{err}"
    );
}

#[test]
fn parses_cyclic_formula_function() {
    let parsed = parse_formula("y ~ cyclic(theta, period=6.283, origin=0)")
        .expect("parse cyclic formula");
    match &parsed.terms[0] {
        ParsedTerm::Smooth { vars, options, .. } => {
            assert_eq!(vars, &vec!["theta".to_string()]);
            assert_eq!(options.get("bs").map(String::as_str), Some("cyclic"));
            assert_eq!(options.get("origin").map(String::as_str), Some("0"));
        }
        other => panic!("expected cyclic smooth term, got {other:?}"),
    }
}

#[test]
fn sphere_aliases_all_dispatch_to_intrinsic_s2_basis() {
    // Regression for #383: `s2(lat, lon)` must build the same intrinsic
    // S² (sphere) basis as `sphere()`/`sos()`/`spherical()`. Previously the
    // `s2` arm returned a Smooth without `bs=sphere`, so it silently fell
    // back to a generic Euclidean 2-D smooth and diverged in the
    // spatial-kappa optimizer. All four must be byte-for-byte
    // equivalent in their dispatch (vars + `bs=sphere`).
    for alias in ["sphere", "sos", "spherical", "s2"] {
        let parsed = parse_formula(&format!("y ~ {alias}(lat, lon)"))
            .unwrap_or_else(|e| panic!("parse {alias}: {e}"));
        match &parsed.terms[0] {
            ParsedTerm::Smooth { vars, options, .. } => {
                assert_eq!(
                    vars,
                    &vec!["lat".to_string(), "lon".to_string()],
                    "{alias} should keep (lat, lon) as its variables"
                );
                assert_eq!(
                    options.get("bs").map(String::as_str),
                    Some("sphere"),
                    "{alias} must dispatch to the intrinsic sphere basis (bs=sphere)"
                );
            }
            other => panic!("expected sphere smooth term for {alias}, got {other:?}"),
        }
    }
}

#[test]
fn a_function_call_keeps_list_and_tuple_values_whole() {
    let call = parse_function_call(
        "te(day, hour, period=[none, 24], K=(20, 24), bs=\"tps\")",
    )
    .expect("one value per option")
    .expect("a call");
    assert_eq!(call.name, "te");
    assert_eq!(call.args, ["day", "hour"]);
    let option = |key: &str| call.options.get(key).map(String::as_str);
    assert_eq!(option("period"), Some("[none, 24]"));
    assert_eq!(option("k"), Some("(20, 24)"));
    assert_eq!(option("bs"), Some("tps"));
    assert_eq!(parse_function_call("a:b").expect("no repeated option"), None);
}

#[test]
fn parse_formula_dsl_reports_unbalanced_parentheses() {
    let err = parse_formula_dsl("y ~ s(x, k=10").expect_err("expected parse failure");
    assert!(err.contains("unbalanced parentheses"));
}

#[test]
fn parse_formula_rejects_unsupported_top_level_rhs_expressions() {
    // Binary `-`, unary `-` and bare parens are not supported as top-level
    // RHS expressions; they must surface through the bare-identifier
    // check in `parse_term` with the same diagnostic. A trailing `- 1` is
    // intercept removal, not term subtraction, and is covered by
    // `intercept_removal_spellings_all_lower_to_the_no_intercept_marker`.
    // The operators `:`, `*`, `/` and `^` are supported; see
    // `operators_expand_as_in_r`.
    for formula in ["y ~ x - z", "y ~ -x", "y ~ (x)", "y ~ x - 2"] {
        let err = parse_formula(formula).expect_err("expected formula parse failure");
        assert!(err.to_string().contains("unsupported top-level RHS term"));
    }
}

/// Regression for #2290: chained Wilkinson-Rogers nesting `a/b/c` must be
/// hierarchical — the deepest interaction crosses `c` with the FULL `a:b`,
/// giving `{a, a:b, a:b:c}` with NO spurious `a:c`. Before the fix,
/// `Rule::product`'s left-associative fold distributed `c` over every
/// accumulated left term (`{a, a:b}`), minting `a:c`. Each expansion is
/// pinned against R/mgcv `terms()` ground truth.
#[test]
fn parse_formula_chained_wr_nesting_is_hierarchical() {
    // R: terms(y ~ a/b/c) -> a  a:b  a:b:c
    assert_eq!(
        wr_term_labels("y ~ a/b/c"),
        vec!["a".to_string(), "a:b".to_string(), "a:b:c".to_string()],
        "a/b/c must nest hierarchically with no spurious a:c"
    );
    // R: terms(y ~ a*b/c) -> a  b  a:b  a:b:c
    assert_eq!(
        wr_term_labels("y ~ a*b/c"),
        vec![
            "a".to_string(),
            "b".to_string(),
            "a:b".to_string(),
            "a:b:c".to_string()
        ],
        "a*b/c nests c within the whole a*b group"
    );
    // R: terms(y ~ x/z) -> x  x:z  (single-level nesting unchanged)
    assert_eq!(
        wr_term_labels("y ~ x/z"),
        vec!["x".to_string(), "x:z".to_string()],
    );
    // R: terms(y ~ a/b/c/d) -> a  a:b  a:b:c  a:b:c:d
    assert_eq!(
        wr_term_labels("y ~ a/b/c/d"),
        vec![
            "a".to_string(),
            "a:b".to_string(),
            "a:b:c".to_string(),
            "a:b:c:d".to_string()
        ],
    );
}

/// `label` for a linear term, `a:b` for an interaction, as in R's
/// `attr(terms(...), "term.labels")`.
fn wr_term_labels(formula: &str) -> Vec<String> {
    parse_formula(formula)
        .unwrap_or_else(|e| panic!("parse {formula}: {e}"))
        .terms
        .iter()
        .map(|t| match t {
            ParsedTerm::Linear { name, .. } => name.clone(),
            ParsedTerm::Interaction { vars, .. } => vars.join(":"),
            other => format!("Other({other:?})"),
        })
        .collect()
}

#[test]
fn operators_expand_as_in_r() {
    for (formula, labels) in [
        ("y ~ x1 + x2 + x1:x2", "x1 x2 x1:x2"),
        ("y ~ x * z", "x z x:z"),
        ("y ~ x / z", "x x:z"),
        ("y ~ (x + z)^2", "x z x:z"),
        ("y ~ (a + b + c)^2", "a b c a:b a:c b:c"),
        ("y ~ (a + b + c)^3", "a b c a:b a:c b:c a:b:c"),
        ("y ~ (a + b):c", "a:c b:c"),
        ("y ~ b:a", "a:b"),
        ("y ~ a*b + a*c", "a b a:b c a:c"),
        ("y ~ a + a*b", "a b a:b"),
    ] {
        assert_eq!(wr_term_labels(formula).join(" "), labels, "{formula}");
    }
}

#[test]
fn a_formula_that_cannot_be_read_says_what_to_write() {
    for (formula, needle) in [
        ("y s(x)", "has no `~`"),
        ("~ s(x)", "names no response"),
        ("y ~ ", "write `y ~ 1`"),
        ("y ~ s(x) s(z)", "Join terms with `+`"),
        ("y ~ (1 | g)", "group(g), not (1 | g)"),
        ("y ~ h\u{f6}he", "backticks"),
        ("y ~ s(x, k=5, k=10)", "sets option `k` more than once"),
        ("y ~ s(log(x))", "`log(x)` is not a column name"),
        ("y ~ log(x)", "compute the column in the data"),
        ("y ~ s(x):z", "te(x, z)"),
        ("y ~ s(x)*z", "te(x, z)"),
        ("y ~ x:-z", "unary `+`/`-` is not supported"),
        ("y ~ a*-b", "unary `+`/`-` is not supported"),
        ("y ~ x/-z", "unary `+`/`-` is not supported"),
        ("y ~ x:+z", "unary `+`/`-` is not supported"),
        ("y ~ (x + z)^2^3", "chained `^` operators are not supported"),
        ("y ~ (x + z)^0", "must be a positive integer"),
        ("y ~ x^2", "`x^2` is only `x`"),
        ("y ~ x + x", "lists term `x` more than once"),
        ("y ~ x:z + z:x", "lists term `x:z` more than once"),
        ("y ~ s(g, bs=\"re\", by=x)", "s(x, g, bs=\"re\") for a random slope in x"),
        ("y ~ x + link(type=logit, knots=3)", "link() does not accept option `knots`"),
        ("y ~ x + survmodel(dist=weibull)", "survmodel() does not accept option `dist`"),
        ("resp.1 ~ s(resp.1)", "as its own predictor"),
        ("y ~ te(x)", "te() requires at least two variables, got 1"),
        ("y ~ sphere(lat)", "sphere() requires exactly two variables, got 1"),
    ] {
        let err = match parse_formula(formula) {
            Ok(parsed) => panic!("`{formula}` parsed: {:?}", parsed.terms),
            Err(err) => err.to_string(),
        };
        assert!(err.contains(needle), "`{formula}`: `{err}` lacks `{needle}`");
    }
}

#[test]
fn a_quoted_response_names_its_column_everywhere() {
    let formula = "`my y` ~ s(x)";
    let main = parse_formula(formula).expect("main formula");
    assert_eq!(main.response, "my y");
    assert_eq!(formula_response_column(formula).as_deref(), Some("my y"));
    let (_, noise) =
        super::parse_matching_auxiliary_formula("s(z)", &main.response, "noise_formula")
            .expect("noise formula");
    assert_eq!(noise.response, "my y");
    let survival = parse_formula("Surv(`t 1`, event) ~ x").expect("survival formula");
    let (_, slope) =
        super::parse_matching_auxiliary_formula("z", &survival.response, "slope_formula")
            .expect("slope formula");
    assert_eq!(slope.response, survival.response);
}

#[test]
fn a_survival_response_takes_columns_only() {
    let err = super::parse_surv_response("Surv(time, event, type=\"left\")").unwrap_err();
    assert!(err.to_string().contains("not the option `type`"), "{err}");
}

#[test]
fn a_column_reference_parses_back_to_its_name() {
    for name in ["x", "x.1", "my col", "a, b", "f (x)", "2020", "h\u{f6}he", "a:1:b"] {
        let reference = column_reference(name).expect("a referable name");
        assert_eq!(unquote_column(&reference), name);
        for term in [reference.clone(), format!("s({reference})")] {
            let parsed = parse_formula(&format!("y ~ {term}")).expect("parses");
            let mut columns = BTreeSet::new();
            parsed_term_column_names(&parsed.terms, &mut columns);
            assert_eq!(columns.into_iter().collect::<Vec<_>>(), [name]);
        }
    }
    assert_eq!(column_reference("x.1").unwrap(), "x.1");
    assert!(column_reference("").is_err());
    assert!(column_reference("a`b").is_err());
}

#[test]
fn parsed_terms_reference_column_sees_the_by_smooth_variable() {
    // Regression for #807: the by= grouping variable lives in
    // options["by"], not the smooth's positional vars. The reference
    // predicate must still recognise it, both so the CLI loads the column
    // and so the marginal-slope z-column exclusion check (which reuses this
    // predicate) cannot be fooled into aliasing a reserved z onto a by=.
    let parsed = parse_formula("y ~ s(x, by=g)").expect("parse by-smooth");
    assert!(
        parsed_terms_reference_column(&parsed.terms, "g"),
        "s(x, by=g) references column g via options[\"by\"]"
    );
    assert!(parsed_terms_reference_column(&parsed.terms, "x"));
    assert!(!parsed_terms_reference_column(&parsed.terms, "absent"));
}

#[test]
fn marginal_slope_z_column_validator_detects_linear_and_smooth_reuse() {
    let main = parse_formula("y ~ x + z").expect("parse main");
    let slope = parse_formula("y ~ s(z, bs=duchon, centers=6)").expect("parse slope");

    assert!(parsed_terms_reference_column(&main.terms, "z"));
    assert!(parsed_terms_reference_column(&slope.terms, "z"));

    let err = validate_marginal_slope_z_column_exclusion(
        &main,
        &parse_formula("y ~ 1").expect("parse clean slope"),
        "z",
        "bernoulli marginal-slope",
        "--slope-formula",
    )
    .expect_err("main formula should be rejected");
    assert!(err.contains("cannot also appear in the main formula"));

    let err = validate_marginal_slope_z_column_exclusion(
        &parse_formula("y ~ x").expect("parse clean main"),
        &slope,
        "z",
        "bernoulli marginal-slope",
        "--slope-formula",
    )
    .expect_err("slope formula should be rejected");
    assert!(err.contains("cannot also appear in --slope-formula"));
}

/// Column map helper for the alias tests: names -> positional indices.
fn frame(columns: &[&str]) -> HashMap<String, usize> {
    columns
        .iter()
        .enumerate()
        .map(|(i, c)| ((*c).to_string(), i))
        .collect()
}

/// The case the literal-name validator is structurally blind to.
///
/// Every pre-existing test above uses `z_column = "z"`, where the reserved
/// name and the canonical alias are the same string — so none of them can
/// distinguish a validator that resolves the alias from one that only
/// compares text. With `z_column != "z"` they come apart, and `y ~ x + z`
/// silently put the score into the marginal design (gam#2432).
#[test]
fn marginal_slope_alias_validator_rejects_bare_z_when_z_column_is_named_otherwise() {
    let cols = frame(&["y", "x", "pgs_ctn_z"]);
    let main = parse_formula("y ~ x + z").expect("parse main");

    // The literal-name validator accepts it: the term is named `z`, the
    // reserved column is `pgs_ctn_z`, and the two strings differ.
    validate_marginal_slope_z_column_exclusion(
        &main,
        &parse_formula("y ~ 1").expect("parse slope"),
        "pgs_ctn_z",
        "bernoulli marginal-slope",
        "slope_formula",
    )
    .expect("literal-name validator cannot see the alias");

    let err = validate_marginal_slope_z_alias_exclusion(
        &main,
        &cols,
        "pgs_ctn_z",
        "bernoulli marginal-slope",
    )
    .expect_err("bare `z` resolves to the reserved score column");
    assert!(err.contains("reserves z column 'pgs_ctn_z'"), "{err}");
    assert!(err.contains("cannot also appear in the main formula"), "{err}");
}

/// Negative controls: the alias guard must not reject anything else.
#[test]
fn marginal_slope_alias_validator_accepts_legitimate_formulas() {
    // A baseline that never mentions the score, under either spelling.
    validate_marginal_slope_z_alias_exclusion(
        &parse_formula("y ~ x + w").expect("parse clean main"),
        &frame(&["y", "x", "w", "pgs_ctn_z"]),
        "pgs_ctn_z",
        "bernoulli marginal-slope",
    )
    .expect("a baseline without the score is legitimate");

    // A frame carrying its OWN `z` column keeps it: `column_map_with_alias`
    // inserts with `or_insert`, so the alias is inert and `z` in the main
    // formula means that column, not the score.
    validate_marginal_slope_z_alias_exclusion(
        &parse_formula("y ~ x + z").expect("parse main with real z"),
        &frame(&["y", "x", "z", "pgs_ctn_z"]),
        "pgs_ctn_z",
        "bernoulli marginal-slope",
    )
    .expect("a real `z` column is not the alias");

    // z_column == "z": the literal-name validator already covers this
    // verbatim, so the alias guard must stay out of its way.
    validate_marginal_slope_z_alias_exclusion(
        &parse_formula("y ~ x + z").expect("parse main"),
        &frame(&["y", "x", "z"]),
        "z",
        "bernoulli marginal-slope",
    )
    .expect("alias guard defers to the literal-name validator when they coincide");
}

/// The alias guard is an addition, not a replacement: spelling the reserved
/// column out in full is still rejected, by the original validator.
#[test]
fn marginal_slope_literal_z_column_is_still_rejected() {
    let err = validate_marginal_slope_z_column_exclusion(
        &parse_formula("y ~ x + pgs_ctn_z").expect("parse main"),
        &parse_formula("y ~ 1").expect("parse slope"),
        "pgs_ctn_z",
        "bernoulli marginal-slope",
        "slope_formula",
    )
    .expect_err("the reserved column named in full must still be rejected");
    assert!(err.contains("reserves z column 'pgs_ctn_z'"), "{err}");
}

#[test]
fn slope_surface_declarations_are_additive() {
    let parsed = parse_formula("y ~ s(pc1) + slope(z2, s(pc2)) + slope(z3, x3)")
        .expect("parse additive slope surfaces");
    assert_eq!(parsed.terms.len(), 1);
    assert_eq!(parsed.slope_surfaces.len(), 2);
    assert_eq!(parsed.slope_surfaces[0].z_column, "z2");
    assert_eq!(parsed.slope_surfaces[0].terms.len(), 1);
    assert_eq!(parsed.slope_surfaces[1].z_column, "z3");
    assert_eq!(parsed.slope_surfaces[1].terms.len(), 1);
}

#[test]
fn marginal_slope_z_column_validator_reserves_all_surface_z_columns() {
    let main = parse_formula("y ~ x").expect("parse main");
    let slope = parse_formula("y ~ s(pc1) + slope(z2, s(z3)) + slope(z3, x)")
        .expect("parse slope surfaces");
    let err = validate_marginal_slope_z_column_exclusion(
        &main,
        &slope,
        "z1",
        "bernoulli marginal-slope",
        "--slope-formula",
    )
    .expect_err("surface formula should reject another reserved z coordinate");
    assert!(err.contains("reserves z column 'z3'"));
}

/// Extract the single `RandomEffect` term's unseen-level policy from a
/// one-term formula, panicking if the term is not a random-effect block.
fn random_effect_lenient_unseen(formula: &str) -> bool {
    let parsed = parse_formula(formula).expect("parse random-effect formula");
    let re = parsed.terms.iter().find_map(|t| match t {
        ParsedTerm::RandomEffect { lenient_unseen, .. } => Some(*lenient_unseen),
        _ => None,
    });
    re.unwrap_or_else(|| panic!("{formula} did not lower to a RandomEffect term"))
}

#[test]
fn factor_wrapper_is_strict_on_unseen_levels_while_group_re_are_lenient() {
    // Regression for #2137 (sibling of #2102): `factor(g)` names the
    // categorical level effect of a column seen in training, so an out-of-vocabulary
    // level at predict is a schema mismatch that must raise — NOT be shrunk to
    // the centering point. `group(g)`/`s(g, bs="re")` are genuine
    // random effects that tolerate a held-out group (→ population mean). The
    // parse arm once hardcoded `lenient_unseen: true` for all four wrappers,
    // so `factor(g)` silently averaged an unseen level. Pin the per-wrapper
    // policy at the parse layer, where the whole distinction now lives.
    assert!(
        !random_effect_lenient_unseen("y ~ factor(g)"),
        "factor(g) is strict (lenient_unseen=false) on unseen levels"
    );
    for lenient in ["y ~ group(g)", "y ~ s(g, bs=re)"] {
        assert!(
            random_effect_lenient_unseen(lenient),
            "{lenient} is a genuine random effect: lenient (lenient_unseen=true) on unseen levels"
        );
    }
}

#[test]
fn categorical_wrappers_reject_unknown_options() {
    // pyGAM audit F3: `factor()`/`group()` accept no options, so a
    // stray keyword must be a typed parse error instead of being dropped.
    for formula in [
        "y ~ factor(g, foo=1)",
        "y ~ factor(g, double_penalty=false)",
        "y ~ group(g, bogus=3)",
        "y ~ group(g, k=4)",
    ] {
        let err = match parse_formula(formula) {
            Ok(_) => panic!("{formula} must reject its unknown option"),
            Err(err) => err.to_string(),
        };
        assert!(
            err.contains("does not accept option"),
            "{formula}: unexpected error {err}"
        );
    }
}

#[test]
fn formula_response_column_names_only_a_plain_response() {
    // pyffi and the sklearn metadata read the response column from this
    // owner, so it must equal the CLI's `parse_formula(..).response` for a
    // plain column and refuse survival responses naming several columns.
    let formula = "y_obs ~ s(x) + z";
    let parsed = parse_formula(formula).expect("plain formula parses");
    assert_eq!(formula_response_column(formula), Some(parsed.response));
    for survival in [
        "Surv(entry, exit, event) ~ s(x)",
        "surv(exit, event) ~ s(x)",
        "SurvInterval(left, right, event) ~ s(x)",
    ] {
        assert_eq!(formula_response_column(survival), None, "{survival}");
    }
    assert_eq!(formula_response_column("s(x) + z"), None);
}

fn has_no_intercept_marker(parsed: &ParsedFormula) -> bool {
    parsed
        .terms
        .iter()
        .any(|t| matches!(t, ParsedTerm::NoIntercept))
}

#[test]
fn intercept_removal_spellings_all_lower_to_the_no_intercept_marker() {
    // R/patsy spellings of "no intercept": a leading `0 +`, a trailing or
    // standalone `- 1`, and `-1 +`. Each must drop the token from the term
    // list and append exactly one `NoIntercept` marker; the remaining terms
    // must be exactly what the formula without the token lowers to.
    for (formula, plain) in [
        ("y ~ 0 + x", "y ~ x"),
        ("y ~ x - 1", "y ~ x"),
        ("y ~ x + z - 1", "y ~ x + z"),
        ("y ~ -1 + x", "y ~ x"),
        ("y ~ x + 0", "y ~ x"),
        ("y ~ 0 + s(x) + z", "y ~ s(x) + z"),
        ("y ~ a*b - 1", "y ~ a*b"),
        ("y ~ s(x, k=5) - 1", "y ~ s(x, k=5)"),
    ] {
        let removed = parse_formula(formula).unwrap_or_else(|e| panic!("{formula}: {e}"));
        let kept = parse_formula(plain).unwrap_or_else(|e| panic!("{plain}: {e}"));
        assert!(has_no_intercept_marker(&removed), "{formula} lost its marker");
        assert!(!has_no_intercept_marker(&kept), "{plain} gained a marker");
        let markers = removed
            .terms
            .iter()
            .filter(|t| matches!(t, ParsedTerm::NoIntercept))
            .count();
        assert_eq!(markers, 1, "{formula} must carry exactly one marker");
        let without_marker: Vec<String> = removed
            .terms
            .iter()
            .filter(|t| !matches!(t, ParsedTerm::NoIntercept))
            .map(|t| format!("{t:?}"))
            .collect();
        let plain_terms: Vec<String> = kept.terms.iter().map(|t| format!("{t:?}")).collect();
        assert_eq!(without_marker, plain_terms, "{formula} vs {plain}");
    }
    // An explicit `1` is the default and adds no marker.
    let explicit = parse_formula("y ~ 1 + x").expect("explicit intercept parses");
    assert!(!has_no_intercept_marker(&explicit));
}

#[test]
fn intercept_removal_rejects_contradictions_and_degenerate_uses() {
    let cases: [(&str, &str); 4] = [
        ("y ~ 1 + x - 1", "both includes the intercept"),
        ("y ~ 0", "no other term"),
        ("y ~ x:0", "cannot take part in an interaction"),
        ("y ~ 0 + 1 + x", "both includes the intercept"),
    ];
    for (formula, needle) in cases {
        let err = parse_formula(formula)
            .expect_err(formula)
            .to_string();
        assert!(err.contains(needle), "{formula}: expected `{needle}` in `{err}`");
    }
}

#[test]
fn intercept_removal_is_rejected_in_auxiliary_formulas() {
    let parsed = parse_formula("y ~ 0 + x").expect("parses");
    let err = super::validate_auxiliary_formula_controls(&parsed, "--predict-noise")
        .expect_err("auxiliary formulas cannot drop the intercept");
    assert!(err.contains("only supported in the main formula"), "{err}");
    assert!(err.contains("--predict-noise"), "{err}");
}

#[test]
fn backtick_quoted_columns_name_non_identifier_columns_verbatim() {
    // Column names with spaces, dots, a leading digit or non-ASCII letters
    // are written between backticks; everything inside is the name.
    let parsed = parse_formula(
        "`log y` ~ s(`my col`) + `x.1` + te(`2nd`, `température`) \
         + s(`a b`, by=`grp id`) + linear(`z z`)",
    )
    .expect("backtick formula parses");
    assert_eq!(parsed.response, "log y");
    let mut cols = BTreeSet::<String>::new();
    parsed_term_column_names(&parsed.terms, &mut cols);
    for expected in ["my col", "x.1", "2nd", "température", "a b", "grp id", "z z"] {
        assert!(cols.contains(expected), "missing `{expected}` in {cols:?}");
    }
    assert!(
        cols.iter().all(|c| !c.contains('`')),
        "backticks leaked into column names: {cols:?}"
    );
    match &parsed.terms[0] {
        ParsedTerm::Smooth { label, vars, .. } => {
            assert_eq!(vars, &vec!["my col".to_string()]);
            assert!(label.contains("`my col`"), "label keeps source text: {label}");
        }
        other => panic!("expected smooth, got {other:?}"),
    }
    match &parsed.terms[1] {
        ParsedTerm::Linear { name, .. } => assert_eq!(name, "x.1"),
        other => panic!("expected linear, got {other:?}"),
    }
}

#[test]
fn backtick_columns_take_part_in_interactions_and_crossing() {
    let labels = wr_term_labels("y ~ `a a`:b + `c.1`*d");
    // Interaction vars are sorted; the backtick column sorts by its bare name.
    assert_eq!(
        labels,
        vec![
            "a a:b".to_string(),
            "c.1".to_string(),
            "d".to_string(),
            "c.1:d".to_string()
        ]
    );
}

#[test]
fn backtick_quoting_protects_operators_inside_the_name() {
    // `a:b` between backticks is ONE column, not an interaction; `x + 1`
    // is one column, not two terms.
    let parsed = parse_formula("y ~ `a:b` + `x + 1`").expect("parses");
    let names: Vec<String> = parsed
        .terms
        .iter()
        .map(|t| match t {
            ParsedTerm::Linear { name, .. } => name.clone(),
            other => format!("Other({other:?})"),
        })
        .collect();
    assert_eq!(names, vec!["a:b".to_string(), "x + 1".to_string()]);
}

#[test]
fn backtick_columns_work_in_survival_responses() {
    let parsed =
        parse_formula("Surv(`entry t`, `exit t`, `event flag`) ~ s(x)").expect("parses");
    let mut cols = BTreeSet::<String>::new();
    parsed_term_column_names(&parsed.terms, &mut cols);
    assert!(cols.contains("x"));
    let (entry, exit, event) = super::parse_surv_response(&parsed.response)
        .expect("Surv response parses")
        .expect("response is a Surv triple");
    assert_eq!(
        (entry.as_deref(), exit.as_str(), event.as_str()),
        (Some("entry t"), "exit t", "event flag")
    );
}

#[test]
fn empty_or_unterminated_backticks_are_rejected() {
    for formula in ["y ~ s(``)", "y ~ `x", "y ~ s(`x)"] {
        assert!(parse_formula(formula).is_err(), "{formula} must not parse");
    }
}

#[test]
fn capital_c_is_refused_with_a_pointer_to_factor() {
    // `factor(g)` is the only categorical level-effect spelling; `C(g)`
    // names nothing else, so it is an error that says what to write.
    let err = parse_formula("y ~ C(g) + x").expect_err("C() is not a term");
    let err = err.to_string();
    assert!(err.contains("`C()` is not a term function"), "{err}");
    assert!(err.contains("factor(g)"), "{err}");
    // Lowercase `c()` only appears inside option values (`k=c(5, 5)`).
    let err = parse_formula("y ~ c(g)").expect_err("c() is not a term");
    assert!(err.to_string().contains("unknown term function"), "{err}");
}
