//! The formula language: `response ~ term + term`.
//!
//! [`parse_formula`] turns the text into [`ParsedFormula`]. Every refusal is a
//! [`FormulaDslError`] whose text names the term and says what to write instead.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use pest::Parser;
use pest::error::InputLocation;
use pest::iterators::Pair;
use pest_derive::Parser;

use crate::removed_spellings;
use crate::smooth::BoundedCoefficientPriorSpec;
use crate::term_builder::{MARGINAL_SLOPE_Z_ALIAS, marginal_slope_z_alias_is_live};
use gam_problem::types::{
    InverseLink, LinkComponent, LinkFunction, StandardLink, WigglePenaltyConfig,
};

#[derive(Parser)]
#[grammar_inline = r#"
WHITESPACE = _{ " " | "\t" | NEWLINE }

top_function_call = { SOI ~ function_call ~ EOI }
top_expr = { SOI ~ expr ~ EOI }
formula = { SOI ~ expr ~ "~" ~ rhs ~ EOI }
rhs = { term ~ ("+" ~ term)* }
term = { automatic_rest | expr }
automatic_rest = @{ "." ~ !ASCII_DIGIT }

expr = { sum }
sum = { product ~ (add_op ~ product)* }
add_op = { "+" | "-" }
product = { interact ~ (mul_op ~ interact)* }
mul_op = { "*" | "/" }
interact = { power ~ (interact_op ~ power)* }
interact_op = { ":" }
power = { unary ~ (pow_op ~ unary)* }
pow_op = { "^" }
unary = { unary_op* ~ primary }
unary_op = _{ "+" | "-" }

primary = { function_call | list_lit | tuple_lit | ident | backtick_ident | number | string_lit | "(" ~ expr ~ ")" }
list_lit = @{ "[" ~ (list_lit | !"]" ~ ANY)* ~ "]" }
tuple_lit = @{ "(" ~ (!("," | ")") ~ ANY)+ ~ "," ~ (!")" ~ ANY)* ~ ")" }
function_call = { ident ~ "(" ~ arg_list? ~ ")" }
arg_list = { arg ~ ("," ~ arg)* }
arg = { named_arg | expr }
named_arg = { ident ~ "=" ~ expr }

ident = @{ ident_start ~ ident_continue* }
ident_start = _{ ASCII_ALPHA | "_" }
ident_continue = _{ ASCII_ALPHANUMERIC | "_" | "." }
backtick_ident = @{ "`" ~ (!"`" ~ ANY)+ ~ "`" }

number = @{
    "-"?
    ~ (ASCII_DIGIT+ ~ ("." ~ ASCII_DIGIT*)? | "." ~ ASCII_DIGIT+)
    ~ (("e" | "E") ~ ("+" | "-")? ~ ASCII_DIGIT+)?
}

string_lit = @{ "\"" ~ (!"\"" ~ ANY)* ~ "\"" | "'" ~ (!"'" ~ ANY)* ~ "'" }
"#]
struct FormulaParser;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FormulaDslParse {
    /// The response as written, backticks included.
    pub response_expr: String,
    pub rhs_terms: Vec<String>,
}

/// A formula the parser refuses, in the words the user reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FormulaDslError(String);

impl std::fmt::Display for FormulaDslError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for FormulaDslError {}

impl From<String> for FormulaDslError {
    fn from(reason: String) -> Self {
        Self(reason)
    }
}

impl From<FormulaDslError> for String {
    fn from(error: FormulaDslError) -> Self {
        error.0
    }
}

/// Quote state of a walk over raw formula text: `'...'` and `"..."` string
/// literals and `` `...` `` column names. Everything inside one is literal, so
/// `` `a+b` `` is one column, not a sum.
#[derive(Default)]
struct QuoteTracker(Option<char>);

impl QuoteTracker {
    /// Advance past `ch`. `true` when `ch` delimits a quoted span or lies in one.
    fn step(&mut self, ch: char) -> bool {
        match self.0 {
            Some(open) => {
                if ch == open {
                    self.0 = None;
                }
                true
            }
            None if matches!(ch, '\'' | '"' | '`') => {
                self.0 = Some(ch);
                true
            }
            None => false,
        }
    }
}

/// The characters of `text` outside every bracket and every quoted span, with
/// their byte offsets. An open or mismatched bracket or quote is an error.
fn top_level_chars(text: &str) -> Result<Vec<(usize, char)>, String> {
    let mut closers = Vec::<char>::new();
    let mut quotes = QuoteTracker::default();
    let mut out = Vec::new();
    let unbalanced =
        || format!("invalid formula syntax: unbalanced parentheses or quotes in `{text}`");
    for (index, ch) in text.char_indices() {
        if quotes.step(ch) {
            continue;
        }
        if let Some((_, closer)) =
            [('(', ')'), ('[', ']'), ('{', '}')].into_iter().find(|(open, _)| *open == ch)
        {
            closers.push(closer);
        } else if matches!(ch, ')' | ']' | '}') {
            if closers.pop() != Some(ch) {
                return Err(unbalanced());
            }
        } else if closers.is_empty() {
            out.push((index, ch));
        }
    }
    if quotes.0.is_some() || !closers.is_empty() {
        return Err(unbalanced());
    }
    Ok(out)
}

/// Byte offset of the `~` between a response and its terms.
fn tilde_position(text: &str) -> Result<Option<usize>, String> {
    Ok(top_level_chars(text)?
        .into_iter()
        .find(|(_, ch)| *ch == '~')
        .map(|(index, _)| index))
}

/// The grammar's report in the words of a formula, with the usual cause of a
/// stop at that character.
fn syntax_error(text: &str, error: pest::error::Error<Rule>) -> String {
    let (InputLocation::Pos(at) | InputLocation::Span((at, _))) = error.location;
    let hint = match text[at..].chars().next() {
        Some('|') => "Write a grouping factor as its own term: group(g), not (1 | g).",
        Some(ch) if ch.is_alphanumeric() || matches!(ch, '(' | '`') => {
            "Join terms with `+`, and put a column name with a space, a symbol or an \
             accented letter in backticks, as in s(`body mass`)."
        }
        _ => {
            "Write a formula as `response ~ term + term`, for example `y ~ s(x) + z`. \
             Put a column name with a space or symbol in backticks, as in s(`body mass`)."
        }
    };
    let error = error.renamed_rules(|rule| {
        let name = match rule {
            Rule::add_op => "`+` or `-`",
            Rule::mul_op => "`*` or `/`",
            Rule::interact_op => "`:`",
            Rule::pow_op => "`^`",
            Rule::EOI => "the end of the formula",
            Rule::ident | Rule::backtick_ident => "a column name",
            Rule::arg | Rule::arg_list => "an argument",
            Rule::number => "a number",
            Rule::string_lit => "a quoted text",
            Rule::list_lit => "a list [a, b]",
            Rule::tuple_lit => "a tuple (a, b)",
            Rule::named_arg => "an option name=value",
            _ => "a term",
        };
        name.to_string()
    });
    format!("invalid formula syntax: {error}\n{hint}")
}

pub(crate) fn parse_formula_dsl(formula: &str) -> Result<FormulaDslParse, String> {
    let Some(tilde) = tilde_position(formula)? else {
        return Err(format!(
            "invalid formula syntax: `{formula}` has no `~`. A formula needs `~` between the \
             response and the terms, for example `y ~ s(x) + z`."
        ));
    };
    let response = formula[..tilde].trim();
    if response.is_empty() {
        return Err(format!(
            "invalid formula syntax: `{formula}` names no response before `~`"
        ));
    }
    if formula[tilde + 1..].trim().is_empty() {
        return Err(format!(
            "invalid formula syntax: `{formula}` has no term after `~`; write `{response} ~ 1` \
             for a model with only an intercept"
        ));
    }
    if let Err(error) = FormulaParser::parse(Rule::formula, formula) {
        return Err(syntax_error(formula, error));
    }
    Ok(FormulaDslParse {
        response_expr: response.to_string(),
        rhs_terms: split_terms(&formula[tilde + 1..])?,
    })
}

/// Split the right-hand side on the `+` signs that separate terms. A `+` at the
/// start or after an operator (`x:+z`) is a sign of the term it stands in, which
/// the expander refuses by name.
fn split_terms(rhs: &str) -> Result<Vec<String>, String> {
    let mut terms = Vec::new();
    let mut start = 0;
    for (index, ch) in top_level_chars(rhs)? {
        let before = rhs[..index].trim_end();
        if ch == '+' && !before.is_empty() && !before.ends_with([':', '*', '/', '^', '+', '-']) {
            terms.push(rhs[start..index].trim().to_string());
            start = index + 1;
        }
    }
    terms.push(rhs[start..].trim().to_string());
    Ok(terms)
}

/// One model term of a Wilkinson-Rogers expansion: a single atom, or the atoms
/// of an interaction, sorted and without repeats.
type WrAtomList = Vec<String>;

fn interaction_of<'a>(atoms: impl Iterator<Item = &'a String>) -> WrAtomList {
    atoms
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// Expand the operators of one term into model terms, as R's `terms()` does:
///
/// * `a:b` is the interaction; `a*b` is `a + b + a:b`.
/// * `a/b` nests `b` in everything on its left: `a/b/c` is `a + a:b + a:b:c`
///   (never `a:c`), and `a*b/c` is `a + b + a:b + a:b:c`.
/// * `(a + b + ...)^n` is every interaction of at most `n` of its terms.
///
/// A function call is an atom and cannot take part in an interaction.
fn expand_wr_term(raw: &str) -> Result<Vec<WrAtomList>, String> {
    let mut parsed =
        FormulaParser::parse(Rule::top_expr, raw).map_err(|error| syntax_error(raw, error))?;
    let mut terms = match parsed.next().and_then(|top| top.into_inner().next()) {
        Some(expr) => expand_expr(expr, raw)?,
        None => Vec::new(),
    };
    let mut seen = BTreeSet::new();
    terms.retain(|term| seen.insert(term.clone()));
    Ok(terms)
}

fn expand_expr(pair: Pair<'_, Rule>, raw: &str) -> Result<Vec<WrAtomList>, String> {
    let text = pair.as_str().trim();
    if pair.as_rule() == Rule::unary && text.starts_with(['+', '-']) {
        return Err(format!(
            "unary `+`/`-` is not supported inside a formula term in `{raw}`"
        ));
    }
    if pair.as_rule() == Rule::primary {
        return match pair.into_inner().next() {
            Some(child) if child.as_rule() == Rule::expr => expand_expr(child, raw),
            _ => Ok(vec![vec![text.to_string()]]),
        };
    }
    let mut parts = pair.into_inner();
    let Some(first) = parts.next() else {
        return Ok(Vec::new());
    };
    let mut terms = expand_expr(first, raw)?;
    while let (Some(operator), Some(operand)) = (parts.next(), parts.next()) {
        match operator.as_str() {
            "+" => terms.extend(expand_expr(operand, raw)?),
            "-" => {
                return Err(format!(
                    "binary `-` is not supported inside a formula term in `{raw}`; leave out the \
                     term you do not want"
                ));
            }
            "^" => {
                if parts.next().is_some() {
                    return Err(format!(
                        "chained `^` operators are not supported in `{raw}`: use one positive \
                         integer exponent"
                    ));
                }
                let exponent = operand.as_str().trim();
                match exponent.parse::<usize>() {
                    Ok(2..) if terms.len() == 1 => {
                        return Err(format!(
                            "`^` crosses the terms of a group, as in `(a + b)^2`, so `{raw}` is only \
                             `{}`. Use s(x) for a curve, or add the squared column to the data and \
                             use its name.",
                            terms[0].join(":")
                        ));
                    }
                    Ok(order) if order > 0 => terms = wr_power(&terms, order),
                    _ => {
                        return Err(format!(
                            "the `^` exponent in `{raw}` must be a positive integer, got `{exponent}`"
                        ));
                    }
                }
            }
            operator => {
                let right = expand_expr(operand, raw)?;
                if let Some(call) = [&terms, &right]
                    .into_iter()
                    .flatten()
                    .flatten()
                    .find(|atom| !is_backtick_ident(atom) && atom.contains('('))
                {
                    return Err(format!(
                        "`{call}` cannot be combined with `{operator}` in `{raw}`. Use te(x, z) for a \
                         smooth interaction, s(x, by=g) for one smooth per level of g, and column \
                         names for a linear interaction."
                    ));
                }
                let left_atoms = || terms.iter().flatten();
                let crossed: Vec<WrAtomList> = if operator == "/" {
                    right
                        .iter()
                        .map(|term| interaction_of(left_atoms().chain(term)))
                        .collect()
                } else {
                    terms
                        .iter()
                        .flat_map(|left| {
                            right
                                .iter()
                                .map(move |term| interaction_of(left.iter().chain(term)))
                        })
                        .collect()
                };
                match operator {
                    ":" => terms = crossed,
                    "/" => terms.extend(crossed),
                    _ => {
                        terms.extend(right);
                        terms.extend(crossed);
                    }
                }
            }
        }
    }
    Ok(terms)
}

/// Every interaction of at most `order` of the `base` terms, smaller ones first.
fn wr_power(base: &[WrAtomList], order: usize) -> Vec<WrAtomList> {
    let mut out = Vec::new();
    // (index after the last term used, its atoms)
    let mut layer: Vec<(usize, WrAtomList)> = vec![(0, Vec::new())];
    for _ in 0..order.min(base.len()) {
        layer = layer
            .iter()
            .flat_map(|(next, atoms)| {
                (*next..base.len())
                    .map(move |i| (i + 1, interaction_of(atoms.iter().chain(&base[i]))))
            })
            .collect();
        out.extend(layer.iter().map(|(_, atoms)| atoms.clone()));
    }
    out
}

/// A backtick-quoted column reference: `` `my col` ``, `` `2020` ``, `` `höhe` ``.
/// Everything between the backticks is the column name verbatim.
fn is_backtick_ident(raw: &str) -> bool {
    raw.len() >= 3
        && raw.starts_with('`')
        && raw.ends_with('`')
        && !raw[1..raw.len() - 1].contains('`')
}

fn is_exact_ident(raw: &str) -> bool {
    raw.starts_with(|ch: char| ch.is_ascii_alphabetic() || ch == '_')
        && raw
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '.')
}

/// The column name a reference denotes: backticks are removed, anything else is
/// returned unchanged.
fn unquote_column(raw: &str) -> String {
    let trimmed = raw.trim();
    if is_backtick_ident(trimmed) {
        trimmed[1..trimmed.len() - 1].to_string()
    } else {
        trimmed.to_string()
    }
}

/// The reference a formula names the column `name` by: the bare name where it is
/// an identifier, the backtick-quoted name otherwise. The inverse of
/// `unquote_column`; a name no reference can denote (empty, or holding a
/// backtick) is an error.
pub fn column_reference(name: &str) -> Result<String, String> {
    if is_exact_ident(name) {
        return Ok(name.to_string());
    }
    let quoted = format!("`{name}`");
    if is_backtick_ident(&quoted) {
        Ok(quoted)
    } else {
        Err(format!("no formula can reference a column named {name:?}"))
    }
}

/// The name of the column `reference` denotes, which must be a bare or
/// backtick-quoted name.
fn column_name(reference: &str, raw: &str) -> Result<String, String> {
    if is_exact_ident(reference) || is_backtick_ident(reference) {
        Ok(unquote_column(reference))
    } else {
        Err(format!(
            "`{reference}` is not a column name in `{raw}`. A formula does not compute functions of \
             a column: add the computed column to the data and use its name."
        ))
    }
}

/// The operands of `a:b:...`; the text itself when it has no `:`.
fn product_operands(product: &str) -> Result<Vec<&str>, String> {
    let mut operands = Vec::new();
    let mut start = 0;
    for (index, ch) in top_level_chars(product)? {
        if ch == ':' {
            operands.push(product[start..index].trim());
            start = index + 1;
        }
    }
    operands.push(product[start..].trim());
    Ok(operands)
}

/// The columns of `a:b:...`, sorted; one column when there is no `:`.
fn product_columns(product: &str, raw: &str) -> Result<Vec<String>, String> {
    let mut columns = BTreeSet::new();
    for operand in product_operands(product)? {
        if !columns.insert(column_name(operand, raw)?) {
            return Err(format!(
                "interaction `{product}` references the same variable more than once: {raw}"
            ));
        }
    }
    Ok(columns.into_iter().collect())
}

/// `name(column, ..., option=value, ...)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FunctionCall {
    pub name: String,
    /// The positional arguments as written.
    pub args: Vec<String>,
    /// The named arguments: keys in lower case, values without their quotes.
    pub options: BTreeMap<String, String>,
}

/// `None` when `text` is not a single function call.
pub(crate) fn parse_function_call(text: &str) -> Result<Option<FunctionCall>, String> {
    let Some(call) = FormulaParser::parse(Rule::top_function_call, text)
        .ok()
        .and_then(|mut parsed| parsed.next())
        .and_then(|top| top.into_inner().next())
    else {
        return Ok(None);
    };
    let mut inner = call.into_inner();
    let mut call = FunctionCall {
        name: inner.next().map_or("", |name| name.as_str()).to_string(),
        args: Vec::new(),
        options: BTreeMap::new(),
    };
    // arg_list > arg > named_arg | expr
    for arg in inner.flat_map(Pair::into_inner).flat_map(Pair::into_inner) {
        if arg.as_rule() != Rule::named_arg {
            call.args.push(arg.as_str().trim().to_string());
            continue;
        }
        let mut sides = arg.into_inner().map(|side| side.as_str().trim());
        if let (Some(key), Some(value)) = (sides.next(), sides.next()) {
            let key = key.to_ascii_lowercase();
            let value = strip_quotes(value).to_string();
            if call.options.insert(key.clone(), value).is_some() {
                return Err(format!(
                    "{}() sets option `{key}` more than once: {text}",
                    call.name
                ));
            }
        }
    }
    Ok(Some(call))
}

#[derive(Clone, Debug)]
pub struct LinkWiggleFormulaSpec {
    pub degree: usize,
    pub num_internal_knots: usize,
    pub penalty_orders: Vec<usize>,
    pub double_penalty: bool,
}

pub fn default_linkwiggle_formulaspec() -> LinkWiggleFormulaSpec {
    let cfg = WigglePenaltyConfig::cubic_triple_operator_default();
    LinkWiggleFormulaSpec {
        degree: cfg.degree,
        num_internal_knots: cfg.num_internal_knots,
        penalty_orders: cfg.penalty_orders,
        double_penalty: cfg.double_penalty,
    }
}

#[derive(Clone, Debug)]
pub struct LinkFormulaSpec {
    pub link: String,
    pub mixture_rho: Option<String>,
    pub sas_init: Option<String>,
    pub beta_logistic_init: Option<String>,
}

#[derive(Clone, Debug)]
pub struct SurvivalFormulaSpec {
    pub spec: Option<String>,
    pub survival_distribution: Option<String>,
}

#[derive(Clone, Debug)]
pub struct ParsedFormula {
    pub response: String,
    pub terms: Vec<ParsedTerm>,
    pub slope_surfaces: Vec<SlopeSurfaceSpec>,
    pub linkwiggle: Option<LinkWiggleFormulaSpec>,
    pub timewiggle: Option<LinkWiggleFormulaSpec>,
    pub linkspec: Option<LinkFormulaSpec>,
    pub survivalspec: Option<SurvivalFormulaSpec>,
}

#[derive(Clone, Debug)]
pub struct SlopeSurfaceSpec {
    pub z_column: String,
    pub terms: Vec<ParsedTerm>,
}

pub fn marginal_slope_surfaces(
    slope_formula: &ParsedFormula,
    default_z_column: &str,
) -> Result<Vec<SlopeSurfaceSpec>, String> {
    let mut surfaces = Vec::new();
    if !slope_formula.terms.is_empty() {
        surfaces.push(SlopeSurfaceSpec {
            z_column: default_z_column.to_string(),
            terms: slope_formula.terms.clone(),
        });
    }
    surfaces.extend(slope_formula.slope_surfaces.clone());
    if surfaces.is_empty() {
        surfaces.push(SlopeSurfaceSpec {
            z_column: default_z_column.to_string(),
            terms: Vec::new(),
        });
    }
    let mut seen = BTreeSet::new();
    for surface in &surfaces {
        if !seen.insert(surface.z_column.clone()) {
            return Err(format!(
                "slope formula declares z column '{}' more than once; each z coordinate needs exactly one slope surface",
                surface.z_column
            ));
        }
    }
    Ok(surfaces)
}

#[derive(Clone, Debug)]
pub enum ParsedTerm {
    Linear {
        name: String,
        explicit: bool,
        double_penalty: bool,
        coefficient_min: Option<f64>,
        coefficient_max: Option<f64>,
    },
    BoundedLinear {
        name: String,
        min: f64,
        max: f64,
        prior: BoundedCoefficientPriorSpec,
        double_penalty: bool,
    },
    RandomEffect {
        name: String,
        /// Unseen-level policy, fixed at parse time by the wrapper the user
        /// wrote. `group(g)`/`s(g, bs="re")` are genuine **random
        /// effects**: a held-out group is shrunk to the population mean, so an
        /// unseen level at predict is tolerated (`true`). `factor(g)` names a
        /// categorical level effect: like a bare `+ g` categorical main
        /// effect, an unseen
        /// level is a schema mismatch that must raise rather than collapse onto
        /// the factor's centering point (`false`, #2137/#2102). Both wrappers
        /// share the penalized-categorical materialization; only this policy
        /// distinguishes them, so seen-level fits are identical.
        lenient_unseen: bool,
    },
    Smooth {
        label: String,
        vars: Vec<String>,
        kind: SmoothKind,
        options: BTreeMap<String, String>,
        /// The most centers a radial basis gets by default. The formula has no say in it:
        /// a fit sets it on the smooths of a secondary predictor (#501), and may still
        /// reduce the capped number.
        center_cap: Option<usize>,
    },
    /// Wilkinson-Rogers interaction term `a:b[:c...]`.
    ///
    /// `vars` is a sorted, deduplicated list of base column names. Each element
    /// names a column: a function call (smooth, factor) is refused by the
    /// parser. The design column is the elementwise product of the numeric columns.
    Interaction {
        vars: Vec<String>,
        double_penalty: bool,
    },
    /// Model-level marker for `0 + ...` / `... - 1`: the formula removes the
    /// global intercept. It consumes no column and builds no design block;
    /// `term_builder` turns it into [`crate::smooth::ModelLevel::NoIntercept`]
    /// unless a remaining term spans the constant, in which case the intercept
    /// stays (see `docs/formulas.md`, "Removing the intercept").
    NoIntercept,
}

/// Collect the names of every data column the parsed terms consume.
///
/// This is the canonical formula→columns walk shared by the fit-time and
/// predict-time required-column computations (the CLI and PyFFI surfaces both
/// route through it). It includes a smooth's positional `vars` *and* its `by=`
/// grouping/scaling column (`s(x, by=g)`), which `term_builder` reads from
/// `options["by"]` but which is not among the positional variables — omitting
/// it would drop a genuine predictor from the model's input contract.
pub fn parsed_term_column_names(terms: &[ParsedTerm], out: &mut BTreeSet<String>) {
    for term in terms {
        match term {
            ParsedTerm::Linear { name, .. }
            | ParsedTerm::BoundedLinear { name, .. }
            | ParsedTerm::RandomEffect { name, .. } => {
                out.insert(name.clone());
            }
            ParsedTerm::Smooth { vars, options, .. } => {
                out.extend(vars.iter().cloned());
                if let Some(by) = options.get("by") {
                    out.insert(by.clone());
                }
            }
            ParsedTerm::Interaction { vars, .. } => {
                out.extend(vars.iter().cloned());
            }
            ParsedTerm::NoIntercept => {}
        }
    }
}

/// What the terms ask of their columns: those in `factors` are written in `group()` or
/// `factor()`, and of those in `numbers` a term uses the value.
///
/// A `by=` and a product take a column as it is and ask for nothing. Nor does the group of a
/// curve or a line per level: the second column of `fs(x, g)` and `s(x, g, bs="re")`, and either
/// one of `sz(g, x)`, which is written in both orders.
pub fn parsed_term_column_roles(
    terms: &[ParsedTerm],
    factors: &mut BTreeSet<String>,
    numbers: &mut BTreeSet<String>,
) {
    for term in terms {
        match term {
            ParsedTerm::RandomEffect { name, .. } => {
                factors.insert(name.clone());
            }
            ParsedTerm::Linear { name, .. } | ParsedTerm::BoundedLinear { name, .. } => {
                numbers.insert(name.clone());
            }
            ParsedTerm::Smooth { vars, kind, options, .. } => {
                let basis = options.get("bs").map(|basis| basis.to_ascii_lowercase());
                let coordinates = match (kind, basis.as_deref()) {
                    (SmoothKind::S, Some("sz")) => 0,
                    (SmoothKind::S, Some("fs" | "re")) => 1,
                    _ => vars.len(),
                };
                numbers.extend(vars.iter().take(coordinates).cloned());
            }
            ParsedTerm::Interaction { .. } | ParsedTerm::NoIntercept => {}
        }
    }
}

fn parsed_terms_reference_column(terms: &[ParsedTerm], column_name: &str) -> bool {
    let mut columns = BTreeSet::new();
    parsed_term_column_names(terms, &mut columns);
    columns.contains(column_name)
}

/// Refuse a main formula that names the score by its alias `z`.
///
/// `z` resolves to `z_column` when the data has no column `z` of its own
/// (`marginal_slope_z_alias_is_live`). The score would then be in the marginal
/// design too, and with an intercept-only slope the model is degenerate for any
/// data (gam#2432).
pub fn validate_marginal_slope_z_alias_exclusion(
    main_formula: &ParsedFormula,
    col_map: &HashMap<String, usize>,
    z_column: &str,
    context: &str,
) -> Result<(), String> {
    // A `z_column` called `z` is covered by the literal-name exclusion.
    if z_column != MARGINAL_SLOPE_Z_ALIAS
        && marginal_slope_z_alias_is_live(col_map, z_column)
        && parsed_terms_reference_column(&main_formula.terms, MARGINAL_SLOPE_Z_ALIAS)
    {
        return Err(format!(
            "{context} reserves z column '{z_column}' as the auxiliary latent score, and the \
             bare name '{MARGINAL_SLOPE_Z_ALIAS}' in the main formula resolves to it; it \
             cannot also appear in the main formula. Give the baseline its own covariates \
             (the score's effect is carried by the slope formula)."
        ));
    }
    Ok(())
}

pub fn validate_marginal_slope_z_column_exclusion(
    main_formula: &ParsedFormula,
    slope_formula: &ParsedFormula,
    z_column: &str,
    context: &str,
    slope_label: &str,
) -> Result<(), String> {
    let surfaces = marginal_slope_surfaces(slope_formula, z_column)?;
    // The CLI/configured z column is reserved even when the slope formula
    // is intercept-only (`~ 1`) and therefore contributes no surface terms.
    // Explicit slope(...) declarations may reserve additional z coordinates.
    let mut reserved_z_columns = BTreeSet::<&str>::new();
    reserved_z_columns.insert(z_column);
    reserved_z_columns.extend(surfaces.iter().map(|surface| surface.z_column.as_str()));

    for reserved in &reserved_z_columns {
        let place = if parsed_terms_reference_column(&main_formula.terms, reserved) {
            "the main formula"
        } else if surfaces
            .iter()
            .any(|surface| parsed_terms_reference_column(&surface.terms, reserved))
        {
            slope_label
        } else {
            continue;
        };
        return Err(format!(
            "{context} reserves z column '{reserved}' as the auxiliary latent score; it cannot also appear in {place}"
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub enum SmoothKind {
    S,
    Te,
    /// Tensor smooth (`t2(...)`) using mgcv's separable penalty decomposition:
    /// the tensor coefficient space is split into marginal penalized/null-space
    /// tensor subspaces, with one smoothing parameter per non-null subspace.
    T2,
    /// Tensor *interaction* smooth (`ti(...)`): a tensor-product smooth whose
    /// marginal main effects are excluded, so the term captures only the pure
    /// interaction between its variables. Materializes through the same tensor
    /// path as [`SmoothKind::Te`] but with per-margin sum-to-zero
    /// identifiability (`TensorBSplineIdentifiability::MarginalSumToZero`).
    Ti,
}

#[derive(Clone, Copy, Debug)]
pub enum LinkMode {
    Strict,
    Flexible,
}

#[derive(Clone, Debug)]
pub struct LinkChoice {
    pub mode: LinkMode,
    pub link: LinkFunction,
    pub mixture_components: Option<Vec<LinkComponent>>,
}

// ---------------------------------------------------------------------------
// Link wiggle / link choice helpers
// ---------------------------------------------------------------------------

pub fn effectivelinkwiggle_formulaspec(
    formula_linkwiggle: Option<&LinkWiggleFormulaSpec>,
    link_choice: Option<&LinkChoice>,
) -> Option<LinkWiggleFormulaSpec> {
    formula_linkwiggle.cloned().or_else(|| {
        link_choice
            .filter(|choice| matches!(choice.mode, LinkMode::Flexible))
            .map(|_| default_linkwiggle_formulaspec())
    })
}

pub(crate) const fn linkname_supports_joint_wiggle(link: LinkFunction) -> bool {
    !matches!(link, LinkFunction::Sas | LinkFunction::BetaLogistic)
}

/// The base inverse links a monotone warp can be fitted over and rebuilt from at
/// predict time. The links with fitted state of their own (SAS, BetaLogistic,
/// Mixture, LatentCLogLog) are not among them.
pub const fn inverse_link_supports_joint_wiggle(link: &InverseLink) -> bool {
    matches!(
        link,
        InverseLink::Standard(StandardLink::Identity)
            | InverseLink::Standard(StandardLink::Log)
            | InverseLink::Standard(StandardLink::Logit)
            | InverseLink::Standard(StandardLink::Probit)
            | InverseLink::Standard(StandardLink::CLogLog)
            | InverseLink::Standard(StandardLink::LogLog)
            | InverseLink::Standard(StandardLink::Cauchit)
    )
}

pub fn require_inverse_link_supports_joint_wiggle(
    link: &InverseLink,
    context: &str,
) -> Result<(), String> {
    if inverse_link_supports_joint_wiggle(link) {
        Ok(())
    } else {
        Err(joint_wiggle_unsupported_link_message(context))
    }
}

/// The binomial base links a joint link-wiggle can be fitted over: every
/// probability link without fitted state of its own (#2155).
pub(crate) const fn binomial_inverse_link_supports_joint_wiggle(link: &InverseLink) -> bool {
    matches!(
        link,
        InverseLink::Standard(StandardLink::Logit)
            | InverseLink::Standard(StandardLink::Probit)
            | InverseLink::Standard(StandardLink::CLogLog)
            | InverseLink::Standard(StandardLink::LogLog)
            | InverseLink::Standard(StandardLink::Cauchit)
    )
}

pub fn require_binomial_inverse_link_supports_joint_wiggle(
    link: &InverseLink,
    context: &str,
) -> Result<(), String> {
    if binomial_inverse_link_supports_joint_wiggle(link) {
        Ok(())
    } else {
        Err(format!(
            "{context} does not support identity, log, latent-cloglog, SAS, BetaLogistic, or Mixture links; wiggle is only available for jointly fitted standard binomial probability links (logit/probit/cloglog/loglog/cauchit)"
        ))
    }
}

pub fn joint_wiggle_unsupported_link_message(context: &str) -> String {
    format!(
        "{context} does not support latent-cloglog, SAS, BetaLogistic, or Mixture links; wiggle is only available for jointly fitted standard links"
    )
}


// ---------------------------------------------------------------------------
// Option values
// ---------------------------------------------------------------------------

/// A function form (`tps()`, `cyclic()`, `matern()`, ...) fixes its smooth
/// type through `bs=`. A `bs=` the user wrote on it may only repeat that type;
/// any other value names a different smooth and is refused instead of being
/// silently replaced.
fn fix_function_basis(
    options: &mut BTreeMap<String, String>,
    name: &str,
    basis: &str,
    raw: &str,
) -> Result<(), String> {
    match options.insert("bs".to_string(), basis.to_string()) {
        Some(given) if !given.trim().eq_ignore_ascii_case(basis) => Err(format!(
            "{name}() is the `{basis}` smooth and cannot take bs=`{given}`; \
             write s(..., bs=\"{given}\") for that basis: {raw}"
        )),
        _ => Ok(()),
    }
}

/// Refuse an option `name` does not have. The smooths check theirs in the term
/// builder, which knows the basis; every other term checks here, so a typo is
/// never dropped unread.
fn validate_known_term_options(
    name: &str,
    options: &BTreeMap<String, String>,
    known: &[&str],
    raw: &str,
) -> Result<(), String> {
    let Some(key) = options.keys().find(|key| !known.contains(&key.as_str())) else {
        return Ok(());
    };
    if let Some(canonical) =
        removed_spellings::canonical_for(removed_spellings::TERM_OPTION_KEYS, key)
        && known.contains(&canonical)
    {
        return Err(format!(
            "unknown option `{key}` in {name}(); use `{canonical}`: {raw}"
        ));
    }
    let known = if known.is_empty() {
        "no options".to_string()
    } else {
        format!("[{}]", known.join(", "))
    };
    Err(format!(
        "{name}() does not accept option `{key}` (in `{raw}`); known options: {known}"
    ))
}

/// A whole-number option. An invalid value (`k=-1`, `degree=cubic`) is an error,
/// never "not specified".
pub(crate) fn option_usize(
    map: &BTreeMap<String, String>,
    key: &str,
) -> Result<Option<usize>, String> {
    map.get(key)
        .map(|raw| {
            raw.parse::<usize>().map_err(|err| {
                format!(
                    "option `{key}={raw}` is not a non-negative integer; \
                     use a whole number, 0 or more ({err})"
                )
            })
        })
        .transpose()
}

/// A finite number.
pub(crate) fn option_f64(map: &BTreeMap<String, String>, key: &str) -> Result<Option<f64>, String> {
    map.get(key)
        .map(|raw| match raw.parse::<f64>() {
            Ok(value) if value.is_finite() => Ok(value),
            _ => Err(format!(
                "option `{key}={raw}` is not a valid number; use a finite decimal"
            )),
        })
        .transpose()
}

pub(crate) fn option_bool(
    map: &BTreeMap<String, String>,
    key: &str,
) -> Result<Option<bool>, String> {
    map.get(key)
        .map(|raw| match raw.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "y" => Ok(true),
            "false" | "0" | "no" | "n" => Ok(false),
            _ => Err(format!(
                "option `{key}={raw}` is not a boolean; expected one of true/false/yes/no/1/0"
            )),
        })
        .transpose()
}

/// The entries of a list value, without their quotes, or `None` for a single value.
/// `[a, b]`, `c(a, b)` and `(a, b)` are the same list, and a list may hold lists. An
/// entry left out, as in `[a, , b]`, stays as an empty one for the option to refuse.
pub(crate) fn option_list(raw: &str) -> Option<Vec<&str>> {
    let raw = raw.trim();
    let body = raw
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .or_else(|| raw.strip_prefix('c').unwrap_or(raw).strip_prefix('(')?.strip_suffix(')'))?;
    if body.trim().is_empty() {
        return Some(Vec::new());
    }
    let mut depth = 0usize;
    let entries = body.split(|c: char| {
        if matches!(c, '[' | '(') {
            depth += 1;
        } else if matches!(c, ']' | ')') {
            depth = depth.saturating_sub(1);
        }
        c == ',' && depth == 0
    });
    Some(entries.map(|entry| strip_quotes(entry.trim())).collect())
}

/// [`option_list`], reading a single value as a list of one.
pub(crate) fn option_entries(raw: &str) -> Vec<&str> {
    option_list(raw).unwrap_or_else(|| vec![strip_quotes(raw.trim())])
}

pub(crate) fn strip_quotes(v: &str) -> &str {
    ['"', '\'']
        .into_iter()
        .find_map(|quote| v.strip_prefix(quote)?.strip_suffix(quote))
        .unwrap_or(v)
}

// ---------------------------------------------------------------------------
// Terms that configure the model
// ---------------------------------------------------------------------------

/// The options of `linkwiggle()` and `timewiggle()`.
///
/// Both feed the general monotone I-spline basis, which takes any degree; the
/// cubic-only score-warp and link-deviation bases check theirs where they are
/// built (`deviation_block_config_from_formula_linkwiggle`).
pub fn parse_linkwiggle_formulaspec(
    options: &BTreeMap<String, String>,
    raw: &str,
) -> Result<LinkWiggleFormulaSpec, String> {
    let name = raw.split('(').next().unwrap_or("linkwiggle");
    validate_known_term_options(
        name,
        options,
        &["degree", "double_penalty", "internal_knots", "penalty_order"],
        raw,
    )?;
    let defaults = default_linkwiggle_formulaspec();
    let degree = option_usize(options, "degree")?.unwrap_or(defaults.degree);
    if degree < 1 {
        return Err(format!("{name}() requires degree >= 1: {raw}"));
    }
    let num_internal_knots =
        option_usize(options, "internal_knots")?.unwrap_or(defaults.num_internal_knots);
    if num_internal_knots == 0 {
        return Err(format!("{name}() requires internal_knots > 0: {raw}"));
    }
    let mut penalty_orders = Vec::<usize>::new();
    for entry in options.get("penalty_order").map_or(Vec::new(), |raw| option_entries(raw)) {
        match entry.parse() {
            Ok(order @ 1..=3) => penalty_orders.push(order),
            _ => {
                return Err(format!(
                    "{name}() penalizes derivatives of order 1, 2 or 3, such as \
                     penalty_order=[1, 2], not '{entry}': {raw}"
                ));
            }
        }
    }
    if penalty_orders.is_empty() {
        // The default orders are for a cubic basis. A lower degree has no
        // derivative of the higher orders, so its default leaves them out; an
        // order the user wrote is kept, and refused where the penalty is built.
        penalty_orders.extend(defaults.penalty_orders.iter().filter(|order| **order <= degree));
    }
    penalty_orders.sort_unstable();
    penalty_orders.dedup();
    Ok(LinkWiggleFormulaSpec {
        degree,
        num_internal_knots,
        penalty_orders,
        double_penalty: option_bool(options, "double_penalty")?.unwrap_or(defaults.double_penalty),
    })
}

fn parse_link_formulaspec(
    options: &BTreeMap<String, String>,
    raw: &str,
) -> Result<LinkFormulaSpec, String> {
    validate_known_term_options(
        "link",
        options,
        &["beta_logistic_init", "rho", "sas_init", "type"],
        raw,
    )?;
    let text = |key: &str| options.get(key).map(|value| value.trim().to_string());
    Ok(LinkFormulaSpec {
        link: text("type")
            .filter(|link| !link.is_empty())
            .ok_or_else(|| format!("link() requires type=<link-name>: {raw}"))?,
        mixture_rho: text("rho"),
        sas_init: text("sas_init"),
        beta_logistic_init: text("beta_logistic_init"),
    })
}

fn parse_survival_formulaspec(
    options: &BTreeMap<String, String>,
    raw: &str,
) -> Result<SurvivalFormulaSpec, String> {
    validate_known_term_options("survmodel", options, &["distribution", "spec"], raw)?;
    if options.is_empty() {
        return Err(format!(
            "survmodel() requires at least one named option (e.g., spec=..., distribution=...): {raw}"
        ));
    }
    let text = |key: &str| options.get(key).map(|value| value.trim().to_string());
    Ok(SurvivalFormulaSpec {
        spec: text("spec"),
        survival_distribution: text("distribution"),
    })
}

/// `bounded(x, min=, max=, ...)`: a coefficient inside `(min, max)` with a prior.
fn parse_bounded(
    name: String,
    options: &BTreeMap<String, String>,
    raw: &str,
) -> Result<ParsedTerm, String> {
    validate_known_term_options(
        "bounded",
        options,
        &["double_penalty", "max", "min", "prior", "strength", "target"],
        raw,
    )?;
    let bound = |key: &str| {
        option_f64(options, key)?
            .ok_or_else(|| format!("bounded() is missing required '{key}' argument: {raw}"))
    };
    let (min, max) = (bound("min")?, bound("max")?);
    if min >= max {
        return Err(format!(
            "bounded() requires min < max, got min={min}, max={max}: {raw}"
        ));
    }
    // The prior already regularizes the coefficient, so unlike linear() there is
    // no ridge unless it is asked for.
    let double_penalty = option_bool(options, "double_penalty")?.unwrap_or(false);
    let prior = options.get("prior").map(|prior| prior.to_ascii_lowercase());
    let target = option_f64(options, "target")?;
    let strength = option_f64(options, "strength")?;
    let prior = match (prior.as_deref(), target, strength) {
        // No prior option: shrink toward the null with a REML-estimated strength.
        (None | Some("shrinkage"), None, None) => BoundedCoefficientPriorSpec::Shrinkage,
        (Some("center"), None, None) => BoundedCoefficientPriorSpec::Beta { a: 2.0, b: 2.0 },
        // Flat on the box is the unpenalized boxed linear coefficient, and gets
        // that route's truncated posterior mean (#2705, #3479).
        (Some("uniform"), None, None) if double_penalty => {
            return Err(format!(
                "bounded(prior=uniform) is flat on the box and cannot also carry the \
                 double_penalty ridge; use linear(x, min=..., max=...) for a shrunk boxed \
                 coefficient: {raw}"
            ));
        }
        (Some("uniform"), None, None) => {
            return Ok(ParsedTerm::Linear {
                name,
                explicit: true,
                double_penalty: false,
                coefficient_min: Some(min),
                coefficient_max: Some(max),
            });
        }
        (Some(other), None, None) => {
            return Err(
                match removed_spellings::canonical_for(removed_spellings::BOUNDED_PRIORS, other) {
                    Some(canonical) => {
                        format!("unknown bounded() prior `{other}`; use `{canonical}`: {raw}")
                    }
                    None => format!(
                        "bounded() prior must be one of shrinkage|uniform|center, got '{other}': {raw}"
                    ),
                },
            );
        }
        (Some(_), ..) => {
            return Err(format!(
                "bounded() cannot combine prior=... with target/strength: {raw}"
            ));
        }
        (None, Some(target), Some(strength)) => {
            if !(min < target && target < max) || strength <= 0.0 {
                return Err(format!(
                    "bounded() needs a target strictly inside ({min}, {max}) and a strength > 0: {raw}"
                ));
            }
            let z = (target - min) / (max - min);
            BoundedCoefficientPriorSpec::Beta {
                a: 1.0 + strength * z,
                b: 1.0 + strength * (1.0 - z),
            }
        }
        (None, ..) => {
            return Err(format!(
                "bounded() takes target and strength together: {raw}"
            ));
        }
    };
    Ok(ParsedTerm::BoundedLinear {
        name,
        min,
        max,
        prior,
        double_penalty,
    })
}

// ---------------------------------------------------------------------------
// Responses
// ---------------------------------------------------------------------------

/// The columns of a `function(...)` response; `None` for any other response.
fn response_call_columns(
    lhs: &str,
    function: &str,
) -> Result<Option<Vec<String>>, FormulaDslError> {
    match parse_function_call(lhs)? {
        Some(call) if call.name.eq_ignore_ascii_case(function) => {
            if let Some(option) = call.options.keys().next() {
                return Err(FormulaDslError(format!(
                    "{function}() takes columns only, not the option `{option}`: {lhs}"
                )));
            }
            Ok(Some(call.args.iter().map(|arg| unquote_column(arg)).collect()))
        }
        _ => Ok(None),
    }
}

/// `(entry, exit, event)` of a `Surv(...)` response. `Surv(time, event)` has no
/// entry column: every subject enters at time zero, as in R's `Surv`.
pub fn parse_surv_response(
    lhs: &str,
) -> Result<Option<(Option<String>, String, String)>, FormulaDslError> {
    let Some(columns) = response_call_columns(lhs, "Surv")? else {
        return Ok(None);
    };
    match columns.as_slice() {
        [time, event] => Ok(Some((None, time.clone(), event.clone()))),
        [entry, exit, event] => Ok(Some((Some(entry.clone()), exit.clone(), event.clone()))),
        _ => Err(FormulaDslError(format!(
            "Surv(...) expects either Surv(time, event) (right-censored) or \
             Surv(entry, exit, event) (left-truncated); got {} columns",
            columns.len()
        ))),
    }
}

/// `(L, R, event)` of a `SurvInterval(L, R, event)` response: the event time is
/// known only to lie in `(L, R]`. It has its own name because
/// `Surv(entry, exit, event)` already means delayed entry.
pub fn parse_surv_interval_response(
    lhs: &str,
) -> Result<Option<(String, String, String)>, FormulaDslError> {
    let Some(columns) = response_call_columns(lhs, "SurvInterval")? else {
        return Ok(None);
    };
    match columns.as_slice() {
        [left, right, event] => Ok(Some((left.clone(), right.clone(), event.clone()))),
        _ => Err(FormulaDslError(format!(
            "SurvInterval(...) expects SurvInterval(L, R, event) (interval-censored, the \
             observed bracket T ∈ (L, R]); got {} columns",
            columns.len()
        ))),
    }
}

/// The data column a formula's response names. `None` when the formula does not
/// parse, or when the response is a `Surv(...)` or `SurvInterval(...)` call
/// naming several columns.
pub fn formula_response_column(formula: &str) -> Option<String> {
    let response = parse_formula_dsl(formula).ok()?.response_expr;
    match (
        parse_surv_response(&response),
        parse_surv_interval_response(&response),
    ) {
        (Ok(None), Ok(None)) => Some(unquote_column(&response)),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Formulas
// ---------------------------------------------------------------------------

/// Source text of the automatic `.` term: "every data column the rest of the
/// fit does not already use". It is expanded against the data schema by
/// [`crate::inference::automatic_formula::expand_automatic_formula`].
pub const AUTOMATIC_REST_TERM: &str = ".";

/// `formula` for the response `response`, in place of its own if it has one.
pub fn formula_with_response(formula: &str, response: &str) -> Result<String, String> {
    let terms = tilde_position(formula)?.map_or(formula, |tilde| &formula[tilde + 1..]);
    formula_text(response, terms.trim())
}

/// `response ~ terms`, for a response given as [`ParsedFormula::response`]: a
/// column's plain name, quoted here where it needs to be, or a call such as
/// `Surv(...)`.
pub fn formula_text(response: &str, terms: &str) -> Result<String, String> {
    let response = match parse_function_call(response)? {
        Some(_) => response.to_string(),
        None => column_reference(response)?,
    };
    Ok(format!("{response} ~ {terms}"))
}

/// Parse the terms of a second linear predictor (`noise_formula`,
/// `slope_formula`) against the main formula's response.
pub fn parse_matching_auxiliary_formula(
    formula: &str,
    response: &str,
    flag_name: &str,
) -> Result<(String, ParsedFormula), FormulaDslError> {
    let rhs = formula.trim();
    if tilde_position(rhs)?.is_some() {
        return Err(FormulaDslError(format!(
            "{flag_name} expects only the terms after '~', not a full 'response ~ terms' formula; use {flag_name} 's(x)' instead of {flag_name} 'y ~ s(x)' (or pass '1' for an intercept-only noise model)"
        )));
    }
    let parsed_formula = parse_formula(&formula_text(response, rhs)?)?;
    Ok((rhs.to_string(), parsed_formula))
}

pub fn validate_auxiliary_formula_controls(
    parsed: &ParsedFormula,
    flag_name: &str,
) -> Result<(), String> {
    let no_intercept = parsed
        .terms
        .iter()
        .any(|term| matches!(term, ParsedTerm::NoIntercept));
    let misplaced = [
        (parsed.linkwiggle.is_some(), "linkwiggle(...)", "the main formula"),
        (no_intercept, "intercept removal (`0 +` / `- 1`)", "the main formula"),
        (parsed.timewiggle.is_some(), "timewiggle(...)", "the main survival formula"),
        (parsed.linkspec.is_some(), "link(...)", "the main formula"),
        (parsed.survivalspec.is_some(), "survmodel(...)", "the main survival formula"),
        (
            !parsed.slope_surfaces.is_empty() && flag_name != "--slope-formula",
            "slope(...)",
            "--slope-formula",
        ),
    ];
    match misplaced.iter().find(|(present, ..)| *present) {
        Some((_, term, place)) => Err(format!(
            "{term} is only supported in {place}, not {flag_name}"
        )),
        None => Ok(()),
    }
}

/// Whether a whole term is an intercept switch (R/patsy): `1` keeps the
/// intercept, `0` and `-1` remove it.
fn intercept_switch(term: &str) -> Option<bool> {
    let compact: String = term.chars().filter(|ch| !ch.is_whitespace()).collect();
    match compact.as_str() {
        "1" | "+1" => Some(true),
        "0" | "+0" | "-1" => Some(false),
        _ => None,
    }
}

/// The operand in front of a trailing binary `- 1` (`x - 1`, `a*b - 1`). Terms
/// are split on `+` only, so this is where `y ~ x - 1` loses its intercept.
fn strip_trailing_intercept_removal(term: &str) -> Option<&str> {
    let operand = term.trim_end().strip_suffix('1')?.trim_end().strip_suffix('-')?.trim_end();
    let complete = !operand.is_empty()
        && !operand.ends_with([':', '*', '/', '^', '+', '-', '(', '[', '{', ',', '=', '~']);
    complete.then_some(operand)
}

/// Set a part of the formula that may appear once.
fn set_once<T>(slot: &mut Option<T>, value: T, name: &str) -> Result<(), String> {
    match slot.replace(value) {
        None => Ok(()),
        Some(_) => Err(format!("formula can include at most one {name}(...) term")),
    }
}

pub fn parse_formula(formula: &str) -> Result<ParsedFormula, FormulaDslError> {
    let dsl = parse_formula_dsl(formula)?;
    let mut parsed = ParsedFormula {
        response: unquote_column(&dsl.response_expr),
        terms: Vec::new(),
        slope_surfaces: Vec::new(),
        linkwiggle: None,
        timewiggle: None,
        linkspec: None,
        survivalspec: None,
    };
    let mut keeps_intercept = false;
    let mut removes_intercept = false;
    // Each term, and whether an operator such as `a*b` wrote it among others.
    let mut terms = Vec::<(String, bool)>::new();
    for raw in &dsl.rhs_terms {
        let mut term = raw.as_str();
        while let Some(operand) = strip_trailing_intercept_removal(term) {
            removes_intercept = true;
            term = operand;
        }
        let has_operator = top_level_chars(term)?
            .iter()
            .any(|(_, ch)| matches!(ch, ':' | '*' | '/' | '^'));
        match intercept_switch(term) {
            Some(true) => keeps_intercept = true,
            Some(false) => removes_intercept = true,
            None if has_operator => {
                let expansion = expand_wr_term(term)?;
                let several = expansion.len() > 1;
                terms.extend(expansion.iter().map(|atoms| (atoms.join(":"), several)));
            }
            None => terms.push((term.to_string(), false)),
        }
    }
    if keeps_intercept && removes_intercept {
        return Err(FormulaDslError(format!(
            "formula `{formula}` both includes the intercept (`1`) and removes it \
             (`0` / `-1`); keep exactly one of them"
        )));
    }

    let mut seen = BTreeMap::new();
    for (term, expanded) in &terms {
        // `s(x)` and `s( x )` are one term; space inside quotes is text.
        let mut quotes = QuoteTracker::default();
        let key: String = term
            .chars()
            .filter(|ch| quotes.step(*ch) || !ch.is_whitespace())
            .collect();
        if let Some(first_expanded) = seen.insert(key, *expanded) {
            // `a*b + a*c` names `a` twice and means it once, as in R.
            if first_expanded || *expanded {
                continue;
            }
            return Err(FormulaDslError(format!(
                "formula `{formula}` lists term `{term}` more than once. \
                 Duplicate terms produce a rank-deficient design; \
                 keep one copy or differentiate them (e.g. distinct k=, bs= options)."
            )));
        }
        match parse_term(term)? {
            FormulaPart::Term(term) => parsed.terms.push(term),
            FormulaPart::Slope(surface) => parsed.slope_surfaces.push(surface),
            FormulaPart::LinkWiggle(spec) => set_once(&mut parsed.linkwiggle, spec, "linkwiggle")?,
            FormulaPart::TimeWiggle(spec) => set_once(&mut parsed.timewiggle, spec, "timewiggle")?,
            FormulaPart::Link(spec) => set_once(&mut parsed.linkspec, spec, "link")?,
            FormulaPart::Survival(spec) => set_once(&mut parsed.survivalspec, spec, "survmodel")?,
        }
    }
    if parsed_terms_reference_column(&parsed.terms, &parsed.response) {
        return Err(FormulaDslError(format!(
            "formula `{formula}` uses response column `{0}` as its own predictor. \
             Drop the term that mentions `{0}` from the right-hand side.",
            parsed.response
        )));
    }
    if removes_intercept {
        if parsed.terms.is_empty() {
            return Err(FormulaDslError(format!(
                "formula `{formula}` removes the intercept and has no other term, so \
                 the model would have no coefficients; drop `0` / `-1` for an \
                 intercept-only model"
            )));
        }
        parsed.terms.push(ParsedTerm::NoIntercept);
    }
    Ok(parsed)
}

/// What one term of the right-hand side is.
enum FormulaPart {
    Term(ParsedTerm),
    LinkWiggle(LinkWiggleFormulaSpec),
    TimeWiggle(LinkWiggleFormulaSpec),
    Link(LinkFormulaSpec),
    Survival(SurvivalFormulaSpec),
    Slope(SlopeSurfaceSpec),
}

/// A smooth's kind, the `bs=` its function form fixes, and its least and most
/// numbers of variables.
type SmoothForm = (SmoothKind, Option<&'static str>, usize, usize);

fn smooth_form(name: &str) -> Option<SmoothForm> {
    const ANY: usize = usize::MAX;
    Some(match name {
        "s" => (SmoothKind::S, None, 1, ANY),
        "te" => (SmoothKind::Te, None, 2, ANY),
        "t2" => (SmoothKind::T2, None, 2, ANY),
        "ti" => (SmoothKind::Ti, None, 2, ANY),
        "fs" => (SmoothKind::S, Some("fs"), 2, 2),
        "sz" => (SmoothKind::S, Some("sz"), 2, 2),
        "tps" => (SmoothKind::S, Some("tps"), 2, ANY),
        "sphere" => (SmoothKind::S, Some("sphere"), 2, 2),
        "cyclic" => (SmoothKind::S, Some("cyclic"), 1, ANY),
        "matern" => (SmoothKind::S, Some("matern"), 1, ANY),
        "duchon" => (SmoothKind::S, Some("duchon"), 1, ANY),
        "curv" => (SmoothKind::S, Some("curv"), 1, ANY),
        "pca" => (SmoothKind::S, Some("pca"), 1, ANY),
        _ => return None,
    })
}

fn parse_smooth(
    name: &str,
    (kind, basis, fewest, most): SmoothForm,
    call: FunctionCall,
    raw: &str,
) -> Result<ParsedTerm, String> {
    let FunctionCall { args, mut options, .. } = call;
    removed_spellings::reject_removed_smooth_spellings(name, &options)
        .map_err(|reason| format!("{reason}: {raw}"))?;
    if !(fewest..=most).contains(&args.len()) {
        let wanted = match (fewest, most) {
            (1, _) => "at least one variable",
            (_, 2) => "exactly two variables",
            _ => "at least two variables",
        };
        return Err(format!("{name}() requires {wanted}, got {}: {raw}", args.len()));
    }
    let vars = args
        .iter()
        .map(|arg| column_name(arg, raw))
        .collect::<Result<Vec<_>, _>>()?;
    if let Some(basis) = basis {
        fix_function_basis(&mut options, name, basis, raw)?;
    }
    if let Some(by) = options.get_mut("by") {
        *by = column_name(by, raw)?;
    }
    // One factor with `bs="re"` is a random intercept. `s(x, g, bs="re")` has a random slope as
    // well; which variable is the factor is known only with the data.
    if let ([group], Some("re")) = (
        vars.as_slice(),
        options.get("bs").map(|bs| bs.to_ascii_lowercase()).as_deref(),
    ) {
        if let Some(option) = options.keys().find(|key| *key != "bs") {
            return Err(format!(
                "s({group}, bs=\"re\") is a random intercept and does not accept option `{option}` \
                 (in `{raw}`); write s(x, {group}, bs=\"re\") for a random slope in x"
            ));
        }
        return Ok(ParsedTerm::RandomEffect {
            name: group.clone(),
            lenient_unseen: true,
        });
    }
    Ok(ParsedTerm::Smooth {
        label: raw.to_string(),
        vars,
        kind,
        options,
        center_cap: None,
    })
}

fn parse_term(raw: &str) -> Result<FormulaPart, String> {
    if raw == AUTOMATIC_REST_TERM {
        return Err(
            "the `.` term (every remaining column) must be expanded against the \
             data before parsing; fit entry points expand it automatically"
                .to_string(),
        );
    }
    let Some(call) = parse_function_call(raw)? else {
        if product_operands(raw)?.into_iter().any(|atom| intercept_switch(atom).is_some()) {
            return Err(format!(
                "intercept token in `{raw}` cannot take part in an interaction or nesting \
                 operator; write `0 +` or `- 1` as its own top-level term"
            ));
        }
        let mut columns = product_columns(raw, raw)
            .map_err(|reason| format!("unsupported top-level RHS term: {reason}"))?;
        return Ok(FormulaPart::Term(if columns.len() == 1 {
            ParsedTerm::Linear {
                name: columns.remove(0),
                explicit: false,
                double_penalty: true,
                coefficient_min: None,
                coefficient_max: None,
            }
        } else {
            ParsedTerm::Interaction {
                vars: columns,
                double_penalty: true,
            }
        }));
    };
    if call.name == "C" {
        return Err(format!(
            "`C()` is not a term function in '{raw}'; write factor({}) for a \
             categorical level effect",
            call.args.join(", ")
        ));
    }
    let name = call.name.to_ascii_lowercase();
    if let Some(canonical) = removed_spellings::canonical_for(removed_spellings::TERM_FUNCTIONS, &name)
    {
        return Err(format!(
            "unknown term function `{name}`; use `{canonical}()`: {raw}"
        ));
    }
    if let Some(form) = smooth_form(&name) {
        return parse_smooth(&name, form, call, raw).map(FormulaPart::Term);
    }
    let FunctionCall { args, options, .. } = call;
    let one_argument = || match args.as_slice() {
        [argument] => Ok(argument.as_str()),
        _ => Err(format!(
            "{name}() expects exactly one variable, got '{}': {raw}",
            args.join(",")
        )),
    };
    let one_column = || column_name(one_argument()?, raw);
    let allow = |known: &[&str]| validate_known_term_options(&name, &options, known, raw);
    let ridge = || Ok::<_, String>(option_bool(&options, "double_penalty")?.unwrap_or(true));
    if matches!(name.as_str(), "linkwiggle" | "timewiggle" | "link" | "survmodel")
        && !args.is_empty()
    {
        return Err(format!(
            "{name}() takes named options only; positional args are not supported: {raw}"
        ));
    }
    Ok(match name.as_str() {
        "linkwiggle" => FormulaPart::LinkWiggle(parse_linkwiggle_formulaspec(&options, raw)?),
        "timewiggle" => FormulaPart::TimeWiggle(parse_linkwiggle_formulaspec(&options, raw)?),
        "link" => FormulaPart::Link(parse_link_formulaspec(&options, raw)?),
        "survmodel" => FormulaPart::Survival(parse_survival_formulaspec(&options, raw)?),
        "slope" => {
            allow(&[])?;
            let (z_column, terms) = args
                .split_first()
                .filter(|(_, terms)| !terms.is_empty())
                .ok_or_else(|| {
                    format!(
                        "slope() expects a z column followed by one or more RHS terms; add one \
                         slope(z, ...) declaration per vector-z coordinate: {raw}"
                    )
                })?;
            let parsed = parse_formula(&format!("__slope__ ~ {}", terms.join(" + ")))?;
            if !parsed.slope_surfaces.is_empty() {
                return Err(format!(
                    "slope() declarations cannot be nested inside another slope(): {raw}"
                ));
            }
            validate_auxiliary_formula_controls(&parsed, "slope()")?;
            FormulaPart::Slope(SlopeSurfaceSpec {
                z_column: column_name(z_column, raw)?,
                terms: parsed.terms,
            })
        }
        "nonnegative" | "nonpositive" => {
            allow(&["double_penalty"])?;
            let nonnegative = name == "nonnegative";
            FormulaPart::Term(ParsedTerm::Linear {
                name: one_column()?,
                explicit: true,
                double_penalty: ridge()?,
                coefficient_min: nonnegative.then_some(0.0),
                coefficient_max: (!nonnegative).then_some(0.0),
            })
        }
        "bounded" => FormulaPart::Term(parse_bounded(one_column()?, &options, raw)?),
        // `factor(g)`, like a bare `+ g`, is strict on a level it has not seen;
        // `group(g)` is a random effect and gives it the population mean
        // (#2137, #2102). Neither has an option: REML sets the level variance.
        "group" | "factor" => {
            allow(&[])?;
            FormulaPart::Term(ParsedTerm::RandomEffect {
                name: one_column()?,
                lenient_unseen: name == "group",
            })
        }
        "linear" => {
            allow(&["double_penalty", "max", "min"])?;
            let min = option_f64(&options, "min")?;
            let max = option_f64(&options, "max")?;
            if let (Some(min), Some(max)) = (min, max)
                && min >= max
            {
                return Err(format!(
                    "linear() requires min < max, got min={min}, max={max} \
                     (put a coefficient of known value into the offset): {raw}"
                ));
            }
            let mut columns = product_columns(one_argument()?, raw)?;
            FormulaPart::Term(if columns.len() == 1 {
                ParsedTerm::Linear {
                    name: columns.remove(0),
                    explicit: true,
                    double_penalty: ridge()?,
                    coefficient_min: min,
                    coefficient_max: max,
                }
            } else if min.or(max).is_some() {
                return Err(format!(
                    "linear() coefficient bounds are not supported on an interaction: {raw}"
                ));
            } else {
                ParsedTerm::Interaction {
                    vars: columns,
                    double_penalty: ridge()?,
                }
            })
        }
        _ => {
            // As a column of the data, an offset would get a coefficient.
            let advice = if name == "offset" {
                "An offset is an option of the fit that names a column, not a term"
            } else {
                "A formula has no functions of a column such as log(x) or I(x^2): compute the \
                 column in the data and use its name, or use s(x)"
            };
            return Err(format!(
                "unknown term function `{name}` in '{raw}'. {advice}. \
                 Supported: s(), te(), t2(), ti(), fs(), sz(), tps(), \
                 cyclic(), matern(), duchon(), sphere(), curv(), pca(), linear(), \
                 nonnegative(), nonpositive(), bounded(), group(), factor(), slope(), \
                 linkwiggle(), timewiggle(), link(), survmodel()"
            ));
        }
    })
}

// ---------------------------------------------------------------------------
// Links
// ---------------------------------------------------------------------------

/// The arguments of `blended(...)` or its other name `mixture(...)`.
fn blended_components(link: &str) -> Option<&str> {
    ["blended(", "mixture("]
        .into_iter()
        .find_map(|open| link.strip_prefix(open)?.strip_suffix(')'))
}

/// The link named by `raw`: a link, `flexible(link)`, or `blended(...)`/`mixture(...)` of several.
pub fn parse_link_choice(raw: Option<&str>) -> Result<Option<LinkChoice>, FormulaDslError> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let text = raw.trim().to_ascii_lowercase();
    let wrapped = text
        .strip_prefix("flexible(")
        .and_then(|inner| inner.strip_suffix(')'));
    let refuse_wiggle = |links: &str| {
        Err(FormulaDslError(format!(
            "flexible(...) does not support {links} links; wiggle is only supported for jointly \
             fit standard links"
        )))
    };
    let name = wrapped.unwrap_or(&text);
    if let Some(components) = blended_components(name) {
        let components = parse_link_component_list(components)?;
        if wrapped.is_some() {
            return refuse_wiggle("blended(...)/mixture(...)");
        }
        return Ok(Some(LinkChoice {
            mode: LinkMode::Strict,
            link: LinkFunction::Logit,
            mixture_components: Some(components),
        }));
    }
    let link = parse_linkname(name)?;
    if wrapped.is_some() && !linkname_supports_joint_wiggle(link) {
        return refuse_wiggle("sas/beta-logistic");
    }
    Ok(Some(LinkChoice {
        mode: if wrapped.is_some() { LinkMode::Flexible } else { LinkMode::Strict },
        link,
        mixture_components: None,
    }))
}

/// Parse a link name through the canonical vocabulary in
/// [`LinkFunction::from_name`]; the error lists [`LinkFunction::ALL`].
pub fn parse_linkname(v: &str) -> Result<LinkFunction, FormulaDslError> {
    LinkFunction::from_name(v).ok_or_else(|| {
        let unknown = gam_problem::types::UnknownLinkName(v.trim().to_string());
        FormulaDslError(if LinkFunction::canonical_for_unknown(v).is_some() {
            unknown.to_string()
        } else {
            format!(
                "{unknown}, blended(...)/mixture(...) or flexible(...). \
                 The formula term `link(type=<type>)`, the parenthesized \
                 `family(<type>)` and Python's `link=` accept the same set."
            )
        })
    })
}

fn parse_link_component_list(text: &str) -> Result<Vec<LinkComponent>, String> {
    let mut out = Vec::new();
    for name in text.split(',').map(str::trim).filter(|name| !name.is_empty()) {
        let component = match name {
            "logit" => LinkComponent::Logit,
            "probit" => LinkComponent::Probit,
            "cloglog" => LinkComponent::CLogLog,
            "loglog" => LinkComponent::LogLog,
            "cauchit" => LinkComponent::Cauchit,
            other => {
                return Err(format!(
                    "unsupported blended-link component '{other}'; use probit|logit|cloglog|loglog|cauchit"
                ));
            }
        };
        if out.contains(&component) {
            return Err("blended(...) cannot contain duplicate components".to_string());
        }
        out.push(component);
    }
    if out.len() < 2 {
        return Err("blended(...) requires at least two components".to_string());
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
