//! Advice about a formula whose terms together mean something else than they say:
//! several one-variable radial smooths where one surface was meant, a variable in both a
//! smooth and a linear term, and smooths nested in one another.
//!
//! [`collect_smooth_structure_warnings`] is the one source for every front end (#2470),
//! which adds its own prefix and prints it.

use std::collections::BTreeMap;

use super::structure_analysis::{
    SmoothStructureAnalysis, analyze_smooth_ownership, smooth_term_feature_cols,
};
use super::{SmoothBasisSpec, TermCollectionSpec};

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

/// Two or more radial smooths of one variable each, where one of all the variables was
/// probably meant.
fn collect_spatial_smooth_usage_warnings(
    spec: &TermCollectionSpec,
    headers: &[String],
    label: &str,
) -> Vec<String> {
    let mut grouped: BTreeMap<&'static str, Vec<String>> = BTreeMap::new();
    for term in &spec.smooth_terms {
        if let Some((function, col)) = univariate_radial_smooth(&term.basis) {
            grouped.entry(function).or_default().push(feature_name(headers, col));
        }
    }
    grouped
        .into_iter()
        .filter(|(_, cols)| cols.len() > 1)
        .map(|(function, cols)| {
            let written = cols
                .iter()
                .map(|col| format!("s({col}, bs={function})"))
                .collect::<Vec<_>>()
                .join(" + ");
            let joined = cols.join(", ");
            format!(
                "{label}: detected {} separate 1D {function} spatial smooths over [{joined}]. These build unrelated additive 1D smooths, not one shared spatial manifold. TIP: if you intended one spatial surface, replace `{written}` with one multivariate term such as `{function}({joined})`.",
                cols.len(),
            )
        })
        .collect()
}

/// A feature carried by both a smooth and an explicit linear term, which makes
/// the fit residualize the smooth against that column.
fn collect_linear_smooth_overlap_warnings(
    spec: &TermCollectionSpec,
    headers: &[String],
    label: &str,
) -> Vec<String> {
    let linear_by_col = spec
        .linear_terms
        .iter()
        .map(|term| (term.feature_col, term.name.as_str()))
        .collect::<BTreeMap<_, _>>();
    let mut warnings = Vec::new();
    for smooth in &spec.smooth_terms {
        let overlaps = smooth_term_feature_cols(smooth)
            .into_iter()
            .filter_map(|col| {
                linear_by_col.get(&col).map(|linear_name| {
                    (feature_name(headers, col), (*linear_name).to_string())
                })
            })
            .collect::<Vec<_>>();
        if overlaps.is_empty() {
            continue;
        }
        let overlap_features = overlaps
            .iter()
            .map(|(feature, _)| feature.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let linear_terms = overlaps
            .iter()
            .map(|(_, linear_name)| format!("linear({linear_name})"))
            .collect::<Vec<_>>()
            .join(" + ");
        warnings.push(format!(
            "{label}: feature(s) [{overlap_features}] appear both in smooth term `{}` and explicit linear term(s) `{linear_terms}`. The fit now residualizes the smooth against the intercept and those overlapping linear columns, so the smooth contributes only the nonlinear remainder on those variables. This changes the term decomposition and interpretation.",
            smooth.name
        ));
    }
    warnings
}

/// Nested or duplicate smooths, where automatic hierarchical ownership gives the
/// shared realized subspace to the higher-priority term.
fn collect_hierarchical_smooth_overlap_warnings(
    spec: &TermCollectionSpec,
    headers: &[String],
    label: &str,
) -> Vec<String> {
    let join_feature_labels = |cols: &[usize]| {
        cols.iter()
            .map(|&col| feature_name(headers, col))
            .collect::<Vec<_>>()
            .join(", ")
    };

    // The ownership decision is READ from the analysis that the design build
    // also consumes, never re-derived here: an advisory that disagreed with the
    // assembly it describes would be worse than no advisory at all.
    let SmoothStructureAnalysis {
        ownership_order,
        term_feature_cols,
        term_owners,
        ..
    } = analyze_smooth_ownership(&spec.smooth_terms);

    let mut warnings = Vec::new();
    for &target_idx in &ownership_order {
        let owners = &term_owners[target_idx];
        if owners.is_empty() {
            continue;
        }
        let target = &spec.smooth_terms[target_idx];
        let target_features = join_feature_labels(&term_feature_cols[target_idx]);
        let owner_descriptions = owners
            .iter()
            .map(|&owner_idx| {
                format!(
                    "`{}` over [{}]",
                    spec.smooth_terms[owner_idx].name,
                    join_feature_labels(&term_feature_cols[owner_idx]),
                )
            })
            .collect::<Vec<_>>()
            .join(", ");

        warnings.push(format!(
            "{label}: smooth term `{}` over [{target_features}] overlaps nested or duplicate smooth term(s) {}. The fit uses automatic hierarchical ownership: those higher-priority smooth term(s) keep any shared realized subspace, and `{}` is residualized against that overlap before fitting.",
            target.name, owner_descriptions, target.name,
        ));
    }
    warnings
}

/// Every smooth-structure advisory for a resolved spec, in a stable order.
///
/// `headers` names the columns, and one past its end is called `#<index>`. `label`, the
/// stage the caller is at, starts every message.
pub fn collect_smooth_structure_warnings(
    spec: &TermCollectionSpec,
    headers: &[String],
    label: &str,
) -> Vec<String> {
    let mut warnings = collect_spatial_smooth_usage_warnings(spec, headers, label);
    warnings.extend(collect_linear_smooth_overlap_warnings(spec, headers, label));
    warnings.extend(collect_hierarchical_smooth_overlap_warnings(
        spec, headers, label,
    ));
    warnings
}
