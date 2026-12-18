//! Advice about a formula whose terms together mean something else than they say:
//! several one-variable radial smooths where one surface was meant, a variable in both a
//! smooth and a linear term, and smooths nested in one another.
//!
//! [`collect_smooth_structure_warnings`] is the one source for every front end (#2470).

use std::collections::BTreeMap;

use super::structure_analysis::{SmoothStructureAnalysis, analyze_smooth_ownership};
use super::term_design::parametric_products;
use super::{SmoothBasisSpec, SmoothTermSpec, TermCollectionSpec};

fn feature_name(headers: &[String], col: usize) -> String {
    headers.get(col).cloned().unwrap_or_else(|| format!("#{col}"))
}

/// The function and the variable of a radial smooth of one variable.
fn univariate_radial_smooth(basis: &SmoothBasisSpec) -> Option<(&'static str, usize)> {
    let (function, cols) = match basis {
        SmoothBasisSpec::ByVariable { inner, .. } => return univariate_radial_smooth(inner),
        SmoothBasisSpec::ThinPlate { feature_cols, .. } => ("tps", feature_cols),
        SmoothBasisSpec::Matern { feature_cols, .. } => ("matern", feature_cols),
        SmoothBasisSpec::Duchon { feature_cols, .. } => ("duchon", feature_cols),
        _ => return None,
    };
    match cols.as_slice() {
        [col] => Some((function, *col)),
        _ => None,
    }
}

/// Radial smooths of one variable each, where one of all the variables was probably meant.
/// The levels of a `by=` have a smooth each, of the same variable.
fn collect_spatial_smooth_usage_warnings(
    spec: &TermCollectionSpec,
    headers: &[String],
) -> Vec<String> {
    let mut grouped: BTreeMap<&'static str, Vec<String>> = BTreeMap::new();
    for term in &spec.smooth_terms {
        if let Some((function, col)) = univariate_radial_smooth(&term.basis) {
            let names = grouped.entry(function).or_default();
            let name = feature_name(headers, col);
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    grouped
        .into_iter()
        .filter(|(_, cols)| cols.len() > 1)
        .map(|(function, cols)| {
            let curves: Vec<String> =
                cols.iter().map(|col| format!("s({col}, bs={function})")).collect();
            format!(
                "`{}` is one curve for each variable, added up. For one surface over all of \
                 them, write `{function}({})`",
                curves.join(" + "),
                cols.join(", ")
            )
        })
        .collect()
}

/// What to know of a smooth when `others` have something of it too: `divided` says how the fit
/// divides it. With a shape the smooth keeps everything, and only the smooth has the shape.
fn shared_effect(smooth: &SmoothTermSpec, others: &str, divided: String) -> String {
    if smooth.shape.is_none() {
        return divided;
    }
    format!(
        "the shape of `{}` is held for this smooth alone, not for its sum with {others}. To hold \
         the whole effect to it, leave out {others}",
        smooth.name
    )
}

/// A function of a smooth's variables that a linear term has too, such as `x` beside
/// `s(x)`: the smooth leaves it to that term.
fn collect_linear_smooth_overlap_warnings(
    spec: &TermCollectionSpec,
    headers: &[String],
) -> Vec<String> {
    let mut warnings = Vec::new();
    for smooth in &spec.smooth_terms {
        let shared: Vec<String> = parametric_products(&spec.linear_terms, smooth)
            .iter()
            .map(|cols| {
                let names: Vec<_> = cols.iter().map(|&col| feature_name(headers, col)).collect();
                format!("`{}`", names.join(":"))
            })
            .collect();
        if !shared.is_empty() {
            let shared = shared.join(" and ");
            let divided = format!(
                "`{}` leaves {shared} to the linear terms, which have it too, so the smooth \
                 is only the rest of the effect of its variables",
                smooth.name
            );
            warnings.push(shared_effect(smooth, &format!("the linear {shared}"), divided));
        }
    }
    warnings
}

/// A smooth that reads all variables of another one and leaves to it what both can describe. The
/// design asks the same analysis.
fn collect_nested_smooth_warnings(spec: &TermCollectionSpec) -> Vec<String> {
    let SmoothStructureAnalysis { ownership_order, term_owners } =
        analyze_smooth_ownership(&spec.smooth_terms);
    let name = |index: usize| format!("`{}`", spec.smooth_terms[index].name);
    ownership_order
        .into_iter()
        .filter(|&index| !term_owners[index].is_empty())
        .map(|index| {
            let owners: Vec<String> = term_owners[index].iter().map(|&owner| name(owner)).collect();
            let owners = owners.join(" and ");
            let divided = format!(
                "{} has the variables of {owners} too. It leaves to {owners} what that can \
                 describe, so it is only the rest of the effect of its variables. For the whole \
                 effect in one term, leave out {owners}",
                name(index)
            );
            shared_effect(&spec.smooth_terms[index], &owners, divided)
        })
        .collect()
}

/// Every smooth-structure advisory for a resolved spec, in a stable order.
///
/// `headers` names the columns, and one past its end is called `#<index>`.
pub fn collect_smooth_structure_warnings(
    spec: &TermCollectionSpec,
    headers: &[String],
) -> Vec<String> {
    let mut warnings = collect_spatial_smooth_usage_warnings(spec, headers);
    warnings.extend(collect_linear_smooth_overlap_warnings(spec, headers));
    warnings.extend(collect_nested_smooth_warnings(spec));
    warnings
}
