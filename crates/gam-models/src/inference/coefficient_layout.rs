//! Which term of a saved model owns each fitted coefficient, and what a coefficient is called.
//!
//! The columns of a term are read from [`frozen_term_collection_layout`], the builder of the
//! fitted design, and never derived from the specification again: a model without an intercept
//! (`y ~ 0 + x + group(g)`, or an anchored B-spline that absorbs the constant) starts its first
//! term at column 0 (#3522). Where they are in the fit comes from the same placement as the term
//! tables of the summary: the covariates of a survival model follow its time basis.

use super::model::FittedModel;
use super::saved_summary::{
    scan_introspection, scan_smooth_label, summary_predictor_blocks, summary_training_ranges,
};
use crate::survival::predict::saved_fit_result;
use gam_data::DataSchema;
use gam_solve::estimate::{FittedBlock, UnifiedFitResult};
use gam_terms::smooth::{
    SmoothBasisSpec, TermCollectionLayout, TermCollectionSpec, frozen_term_collection_layout,
};
use std::ops::Range;

/// A contiguous run of fitted coefficients that one term owns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TermBlock {
    pub name: String,
    /// `intercept`, `linear`, `random_effect`, or the smooth's basis family.
    pub kind: &'static str,
    pub columns: Range<usize>,
    /// The formula with the term in a model with several, `None` in a model with one.
    pub predictor: Option<&'static str>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoefficientLayout {
    /// Sorted by first column.
    pub term_blocks: Vec<TermBlock>,
    /// One name for each coefficient: that of [`coefficient_names`].
    pub names: Vec<String>,
}

/// The coefficient layout of a saved model. A spline scan (#1046) has one smooth, whose
/// coefficients are its values at the knots.
pub fn coefficient_layout(model: &FittedModel) -> Result<CoefficientLayout, String> {
    if let Some(scan) = scan_introspection(model)? {
        let name = scan_smooth_label(&scan);
        return Ok(CoefficientLayout {
            names: numbered(&name, scan.n_knots),
            term_blocks: vec![TermBlock {
                name,
                kind: "smooth",
                columns: 0..scan.n_knots,
                predictor: None,
            }],
        });
    }
    layout_in_fit(model, saved_fit_result(model)?)
}

/// A name for each coefficient of `fit`, the fit of `model`: `Intercept`, `x` for a linear term,
/// `g[a]` for the level `a` of a group, `s(x)[0]` for a smooth, after `slope.` or `marginal.` in a
/// model with two formulas. A coefficient that no formula owns has the name of its part of the
/// model, as in `time[0]`, or `time2[0]` when it is the second of its kind (competing risks).
pub fn coefficient_names(model: &FittedModel, fit: &UnifiedFitResult) -> Vec<String> {
    layout_in_fit(model, fit)
        .map(|layout| layout.names)
        .unwrap_or_else(|reason| {
            log::debug!("coefficients are named by block: {reason}");
            block_names(fit)
        })
}

fn numbered(name: &str, count: usize) -> Vec<String> {
    (0..count).map(|index| format!("{name}[{index}]")).collect()
}

fn block_names(fit: &UnifiedFitResult) -> Vec<String> {
    let mut names = Vec::new();
    for (index, block) in fit.blocks.iter().enumerate() {
        let same = |blocks: &[FittedBlock]| {
            blocks.iter().filter(|other| other.role == block.role).count()
        };
        let role = block.role.name();
        names.extend(match same(&fit.blocks) {
            1 => numbered(role, block.beta.len()),
            _ => numbered(&format!("{role}{}", same(&fit.blocks[..=index])), block.beta.len()),
        });
    }
    if names.len() != fit.beta.len() {
        names = numbered("coefficient", fit.beta.len());
    }
    names
}

/// [`coefficient_names`] for the columns of `count` posterior draws of `model`.
pub fn draw_names(model: &FittedModel, count: usize) -> Result<Vec<String>, String> {
    let names = coefficient_names(model, saved_fit_result(model)?);
    if names.len() != count {
        return Err(format!("the draws have {count} coefficients and the fit has {}", names.len()));
    }
    Ok(names)
}

fn layout_in_fit(model: &FittedModel, fit: &UnifiedFitResult) -> Result<CoefficientLayout, String> {
    let ranges = summary_training_ranges(model)?;
    let schema = model.payload().data_schema.as_ref();
    let mut names = block_names(fit);
    let mut term_blocks = Vec::new();
    for predictor in summary_predictor_blocks(model, fit)? {
        let columns = frozen_term_collection_layout(predictor.spec, ranges)
            .map_err(|error| format!("{}: {error}", predictor.label()))?;
        let start = predictor.first_coefficient(columns.ncols())?;
        let end = start + columns.ncols();
        if end > names.len() {
            return Err(format!(
                "{}: the terms span the coefficients {start}..{end} of a fit with {}",
                predictor.label(),
                names.len()
            ));
        }
        for (mut block, labels) in labelled_terms(predictor.spec, &columns, schema) {
            block.columns = start + block.columns.start..start + block.columns.end;
            block.predictor = predictor.predictor;
            for (name, label) in names[block.columns.clone()].iter_mut().zip(labels) {
                *name = match predictor.predictor {
                    Some(predictor) => format!("{predictor}.{label}"),
                    None => label,
                };
            }
            term_blocks.push(block);
        }
    }
    term_blocks.sort_by_key(|block| block.columns.start);
    Ok(CoefficientLayout { term_blocks, names })
}

/// The terms of `spec` in the columns of `layout`, with the names of their coefficients.
fn labelled_terms(
    spec: &TermCollectionSpec,
    layout: &TermCollectionLayout,
    schema: Option<&DataSchema>,
) -> Vec<(TermBlock, Vec<String>)> {
    let mut terms = Vec::new();
    let mut push = |name: &str, kind, columns: &Range<usize>, labels| {
        if !columns.is_empty() {
            let block = TermBlock {
                name: name.to_string(),
                kind,
                columns: columns.clone(),
                predictor: None,
            };
            terms.push((block, labels));
        }
    };
    let intercept = "Intercept";
    push(intercept, "intercept", &layout.intercept_range, vec![intercept.to_string()]);
    for (name, columns) in &layout.linear_ranges {
        let labels = match columns.len() {
            1 => vec![name.clone()],
            count => numbered(name, count),
        };
        push(name, "linear", columns, labels);
    }
    for (term, (name, columns)) in spec.random_effect_terms.iter().zip(&layout.random_effect_ranges) {
        let levels = schema
            .and_then(|schema| schema.columns.get(term.feature_col))
            .map_or(&[][..], |column| column.levels.as_slice());
        let labels = term
            .frozen_levels
            .iter()
            .flatten()
            .map(|&bits| format!("{name}[{}]", level_name(levels, bits)))
            .collect();
        push(name, "random_effect", columns, labels);
    }
    for (term, (name, columns)) in spec.smooth_terms.iter().zip(&layout.smooth_ranges) {
        push(name, smooth_basis_kind(&term.basis), columns, numbered(name, columns.len()));
    }
    terms
}

/// The saved name of a level code, or the code itself when it names no level.
fn level_name(levels: &[String], bits: u64) -> String {
    let value = f64::from_bits(bits);
    // The cast truncates and saturates, so only a stored index comes back as itself.
    let index = value as usize;
    match levels.get(index) {
        Some(level) if index as f64 == value => level.clone(),
        _ => value.to_string(),
    }
}

fn smooth_basis_kind(basis: &SmoothBasisSpec) -> &'static str {
    use gam_terms::smooth::SmoothBasisSpec as S;
    match basis {
        S::BSpline1D { .. } => "smooth_bspline1d",
        S::TensorBSpline { .. } => "tensor",
        S::ThinPlate { .. } => "thin_plate",
        S::Sphere { .. } => "sphere",
        S::ConstantCurvature { .. } => "constant_curvature",
        S::Matern { .. } => "matern",
        S::Duchon { .. } => "duchon",
        S::Pca { .. } => "pca",
        S::FactorSmooth { .. } => "factor_smooth",
        S::BySmooth { .. } => "by_smooth",
        S::ByVariable { .. } => "by_variable",
        S::FactorSumToZero { .. } => "factor_sum_to_zero",
        S::MeasureJet { .. } => "measurejet",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_data::{ColumnKindTag, SchemaColumn};
    use gam_terms::smooth::{LinearTermSpec, ModelLevel, RandomEffectTermSpec};

    fn spec(level: ModelLevel) -> TermCollectionSpec {
        TermCollectionSpec {
            linear_terms: vec![LinearTermSpec {
                name: "x".to_string(),
                feature_col: 0,
                feature_cols: vec![0],
                categorical_levels: Vec::new(),
                double_penalty: false,
                coefficient_geometry: Default::default(),
                coefficient_min: None,
                coefficient_max: None,
                frozen_function_mass: None,
            }],
            smooth_terms: Vec::new(),
            random_effect_terms: vec![RandomEffectTermSpec {
                name: "g".to_string(),
                feature_col: 1,
                frozen_levels: Some(
                    (0..3).map(|code| gam_data::canonical_level_bits(code as f64)).collect(),
                ),
                lenient_unseen: true,
            }],
            level,
        }
    }

    fn terms(level: ModelLevel) -> Vec<(String, &'static str, Range<usize>, Vec<String>)> {
        let column = |name: &str, kind, levels: &[&str]| SchemaColumn {
            name: name.to_string(),
            kind,
            levels: levels.iter().map(|level| level.to_string()).collect(),
        };
        let schema = DataSchema {
            columns: vec![
                column("x", ColumnKindTag::Continuous, &[]),
                column("g", ColumnKindTag::Categorical, &["a", "b", "c"]),
            ],
        };
        let spec = spec(level);
        let layout =
            frozen_term_collection_layout(&spec, &[(0.0, 1.0), (0.0, 2.0)]).expect("layout");
        labelled_terms(&spec, &layout, Some(&schema))
            .into_iter()
            .map(|(block, labels)| (block.name, block.kind, block.columns, labels))
            .collect()
    }

    /// Without an intercept `x` owns column 0 and `g` the columns 1..4 (#3522).
    #[test]
    fn terms_start_at_the_first_column() {
        let labels = |names: &[&str]| names.iter().map(|name| name.to_string()).collect::<Vec<_>>();
        let term = |name: &str, kind, columns, names: &[&str]| {
            (name.to_string(), kind, columns, labels(names))
        };
        let levels = ["g[a]", "g[b]", "g[c]"];
        assert_eq!(
            terms(ModelLevel::NoIntercept),
            [term("x", "linear", 0..1, &["x"]), term("g", "random_effect", 1..4, &levels)]
        );
        assert_eq!(
            terms(ModelLevel::Intercept),
            [
                term("Intercept", "intercept", 0..1, &["Intercept"]),
                term("x", "linear", 1..2, &["x"]),
                term("g", "random_effect", 2..5, &levels),
            ]
        );
    }

    #[test]
    fn a_code_without_a_level_names_itself() {
        let levels = ["a".to_string(), "b".to_string()];
        for (value, name) in [(1.0, "b"), (2.0, "2"), (0.5, "0.5"), (-1.0, "-1"), (f64::NAN, "NaN")] {
            assert_eq!(level_name(&levels, f64::to_bits(value)), name);
        }
    }
}
