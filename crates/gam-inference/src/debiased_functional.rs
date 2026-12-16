//! The debiased (Neyman-orthogonal) estimate of a smooth functional of a fitted standard GAM, by
//! the functional's Riesz representer (#1055).

use crate::training_request::standard_training_request;
use gam_data::EncodedDataset;
use gam_models::fit_orchestration::resolve_offset_column;
use gam_models::inference::model::FittedModel;
use gam_models::survival::predict::{resolve_termspec_for_prediction, saved_fit_result};
use gam_problem::types::{InverseLink, ResponseFamily, StandardLink};
use gam_solve::inference::riesz::{RieszInput, SmoothFunctional, debias_with_dense_hessian};
use gam_terms::smooth::{
    TermCollectionSpec, build_term_collection_derivative_design, build_term_collection_design,
    build_term_collection_prediction_design, smooth_term_feature_cols,
};
use ndarray::{Array1, Array2, ArrayView1, Axis};

/// Which functional of the fitted mean `m` to estimate.
#[derive(Clone, Copy, Debug)]
pub enum DebiasedFunctionalTarget<'a> {
    /// `m(x0)` at the one row of `query`.
    Point { query: &'a EncodedDataset },
    /// `m(x0) − m(x1)` for the two rows of `query`.
    Contrast { query: &'a EncodedDataset },
    /// The mean of `m(x_i)` over the training rows.
    AverageValue { weights: Option<ArrayView1<'a, f64>> },
    /// The mean over the training rows of the derivative of the model's terms in `covariate`,
    /// or in the only covariate its smooths have.
    AverageDerivative { weights: Option<ArrayView1<'a, f64>>, covariate: Option<&'a str> },
}

impl<'a> DebiasedFunctionalTarget<'a> {
    /// The target called `name`, which has to use every input that is given.
    pub fn new(
        name: &str,
        query: Option<&'a EncodedDataset>,
        weights: Option<ArrayView1<'a, f64>>,
        covariate: Option<&'a str>,
    ) -> Result<Self, String> {
        let rows = |count: usize, names: &str| {
            query.filter(|query| query.values.nrows() == count).ok_or_else(|| {
                format!("debiased_functional: the target \"{name}\" is evaluated at {names}")
            })
        };
        let target = match name {
            "point" => Self::Point { query: rows(1, "one row, x0")? },
            "contrast" => Self::Contrast { query: rows(2, "two rows, x0 and x1")? },
            "average_value" => Self::AverageValue { weights },
            "average_derivative" => Self::AverageDerivative { weights, covariate },
            _ => {
                return Err(format!(
                    "debiased_functional: unknown target {name:?}; expected \"point\", \
                     \"contrast\", \"average_value\" or \"average_derivative\""
                ));
            }
        };
        let averages = matches!(target, Self::AverageValue { .. } | Self::AverageDerivative { .. });
        let unused = if averages && query.is_some() {
            "x0 or x1"
        } else if !averages && weights.is_some() {
            "weights"
        } else if name != "average_derivative" && covariate.is_some() {
            "deriv_var"
        } else {
            return Ok(target);
        };
        Err(format!("debiased_functional: the target \"{name}\" does not use {unused}"))
    }

    /// The name this target reports itself under.
    pub fn label(&self) -> &'static str {
        match self {
            Self::Point { .. } => "point",
            Self::Contrast { .. } => "contrast",
            Self::AverageValue { .. } => "average_value",
            Self::AverageDerivative { .. } => "average_derivative",
        }
    }
}

/// What a debiased estimate reports.
#[derive(Clone, Debug, PartialEq)]
pub struct DebiasedFunctionalReport {
    pub target: &'static str,
    pub theta_plugin: f64,
    pub theta_debiased: f64,
    pub se: f64,
    pub penalty_bias: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
    pub ci_level: f64,
}

/// The two-sided normal quantile the reported interval uses, at `ci_level`.
const NORMAL_QUANTILE_975: f64 = 1.959_963_984_540_054;
const CI_LEVEL: f64 = 0.95;

/// Debias a functional of the mean of `model` with the scores of its `training` rows. Only a
/// Gaussian model with the identity link has its row scores derived here.
pub fn debiased_functional(
    model: &FittedModel,
    training: &EncodedDataset,
    target: &DebiasedFunctionalTarget<'_>,
) -> Result<DebiasedFunctionalReport, String> {
    let family = model.likelihood();
    if !matches!(family.response, ResponseFamily::Gaussian)
        || !matches!(family.link, InverseLink::Standard(StandardLink::Identity))
    {
        return Err(format!(
            "debiased_functional: only supported for Gaussian/identity models; this model uses \
             family='{}'",
            family.pretty_name()
        ));
    }
    let request = standard_training_request(model, training, "debiased_functional")?;
    let design = build_term_collection_design(request.data.view(), &request.spec)
        .map_err(|error| format!("debiased_functional: training design: {error}"))?;
    let x = design.design.try_to_dense_arc("debiased_functional training design")?;
    let offset = design
        .compose_offset(request.offset.view(), "debiased_functional training design")
        .map_err(|error| error.to_string())?;

    let fit = saved_fit_result(model)?;
    let beta = fit.beta_flat();
    if beta.len() != x.ncols() {
        return Err(format!(
            "debiased_functional: the model has {} coefficients and its terms have {} columns",
            beta.len(),
            x.ncols()
        ));
    }
    let hessian = fit
        .saved_frame_penalized_hessian()
        .map_err(|error| format!("debiased_functional: penalized Hessian: {error}"))?
        .ok_or_else(|| {
            "debiased_functional: the model keeps no penalized Hessian; refit it with a smaller \
             basis"
                .to_string()
        })?;
    let gram = fit
        .saved_frame_weighted_gram()
        .map_err(|error| format!("debiased_functional: weighted Gram matrix: {error}"))?;
    let by_row = |values: ArrayView1<'_, f64>| &*x * &values.insert_axis(Axis(1));
    // A fit of parametric terms alone keeps no `XᵀWX` (#1622). `H = XᵀWX + S(λ)` has the prior
    // weights in `W` and the penalty unscaled.
    let gram = match gram {
        Some(gram) => gram.into_owned(),
        None => by_row(request.weights.view()).t().dot(&*x),
    };
    let penalty_beta = (&*hessian - &gram).dot(&beta);
    // The scores of `½ Σ w_i (y_i − η_i)²`, whose Hessian `XᵀWX` is, so with the prior weights
    // (#3542).
    let residual = x.dot(&beta) + &offset - &*request.y;
    let row_scores = by_row((&residual * &*request.weights).view());

    // The functional is `gradient·β` and what the model adds to it outside the coefficients.
    let (gradient, constant) = match *target {
        DebiasedFunctionalTarget::Point { query } => {
            let (rows, offset) = query_design(model, query)?;
            (rows.row(0).to_owned(), offset[0])
        }
        DebiasedFunctionalTarget::Contrast { query } => {
            let (rows, offset) = query_design(model, query)?;
            (&rows.row(0) - &rows.row(1), offset[0] - offset[1])
        }
        DebiasedFunctionalTarget::AverageValue { weights } => {
            let gradient = SmoothFunctional::AverageValue { value_design: x.view(), weights }
                .gradient()
                .map_err(|error| format!("debiased_functional: {error}"))?;
            (gradient, mean(&offset, weights))
        }
        DebiasedFunctionalTarget::AverageDerivative { weights, covariate } => {
            let column = match covariate {
                Some(name) => *training.column_map().get(name).ok_or_else(|| {
                    format!("debiased_functional: deriv_var {name:?} is not a column of the model")
                })?,
                None => only_smooth_column(&request.spec)?,
            };
            let derivative =
                build_term_collection_derivative_design(request.data.view(), &request.spec, column)
                    .map_err(|error| format!("debiased_functional: derivative design: {error}"))?;
            let derivative_design = derivative.design.view();
            let gradient = SmoothFunctional::AverageDerivative { derivative_design, weights }
                .gradient()
                .map_err(|error| format!("debiased_functional: {error}"))?;
            (gradient, mean(&derivative.affine_offset, weights))
        }
    };

    let report = debias_with_dense_hessian(
        &RieszInput {
            beta: beta.view(),
            functional_gradient: gradient.view(),
            row_scores: row_scores.view(),
            penalty_beta: penalty_beta.view(),
            leverage: None,
        },
        hessian.view(),
    )
    .map_err(|error| format!("debiased_functional: {error}"))?;
    let theta_debiased = report.theta_onestep + constant;
    let half_width = NORMAL_QUANTILE_975 * report.se;
    Ok(DebiasedFunctionalReport {
        target: target.label(),
        theta_plugin: report.theta_plugin + constant,
        theta_debiased,
        se: report.se,
        penalty_bias: report.penalty_bias,
        ci_lower: theta_debiased - half_width,
        ci_upper: theta_debiased + half_width,
        ci_level: CI_LEVEL,
    })
}

/// The design of `query`, and what its rows add to the mean outside the coefficients: the affine
/// part of the terms and the model's offset column.
fn query_design(
    model: &FittedModel,
    query: &EncodedDataset,
) -> Result<(Array2<f64>, Array1<f64>), String> {
    let columns = query.column_map();
    let spec = resolve_termspec_for_prediction(
        &model.resolved_termspec,
        model.training_headers.as_ref(),
        &columns,
        "resolved_termspec",
    )
    .map_err(|error| format!("debiased_functional: {error}"))?;
    let design = build_term_collection_prediction_design(query.values.view(), &spec)
        .map_err(|error| format!("debiased_functional: query design: {error}"))?;
    let offset = resolve_offset_column(query, &columns, model.offset_column.as_deref())
        .map_err(|error| format!("debiased_functional: {error}"))?;
    let offset = design
        .compose_offset(offset.view(), "debiased_functional query design")
        .map_err(|error| error.to_string())?;
    Ok((design.design.try_to_dense_by_chunks("debiased_functional query design")?, offset))
}

/// The one column that every smooth of `spec` is over.
fn only_smooth_column(spec: &TermCollectionSpec) -> Result<usize, String> {
    let mut columns: Vec<usize> =
        spec.smooth_terms.iter().flat_map(smooth_term_feature_cols).collect();
    columns.sort_unstable();
    columns.dedup();
    match columns.as_slice() {
        [column] => Ok(*column),
        [] => Err("debiased_functional: average_derivative requires at least one smooth term, or \
                   the covariate as deriv_var"
            .to_string()),
        _ => Err("debiased_functional: the smooths have more than one covariate; name one as \
                  deriv_var"
            .to_string()),
    }
}

/// The mean of `values`, by `weights` that the functional's gradient has checked.
fn mean(values: &Array1<f64>, weights: Option<ArrayView1<'_, f64>>) -> f64 {
    match weights {
        Some(weights) => values.dot(&weights) / weights.sum(),
        None => values.sum() / values.len() as f64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_data::{ColumnKindTag, DataSchema, SchemaColumn};
    use ndarray::array;

    fn rows(count: usize) -> EncodedDataset {
        EncodedDataset {
            headers: vec!["x".to_string()],
            values: Array2::zeros((count, 1)),
            schema: DataSchema {
                columns: vec![SchemaColumn {
                    name: "x".to_string(),
                    kind: ColumnKindTag::Continuous,
                    levels: Vec::new(),
                }],
            },
            column_kinds: vec![ColumnKindTag::Continuous],
        }
    }

    /// An input that a target leaves unread would answer another question than the caller asked.
    #[test]
    fn a_target_refuses_what_it_does_not_use() {
        let (one, two) = (rows(1), rows(2));
        let weights = array![1.0, 2.0];
        let weights = Some(weights.view());
        for (name, query, weights, covariate, named) in [
            ("point", None, None, None, "x0"),
            ("point", Some(&two), None, None, "x0"),
            ("contrast", Some(&one), None, None, "x1"),
            ("point", Some(&one), weights, None, "weights"),
            ("contrast", Some(&two), None, Some("x"), "deriv_var"),
            ("average_value", Some(&one), None, None, "x0"),
            ("average_value", None, None, Some("x"), "deriv_var"),
            ("linear", Some(&one), None, None, "unknown target"),
        ] {
            let error = DebiasedFunctionalTarget::new(name, query, weights, covariate)
                .expect_err("an unused input");
            assert!(error.contains(named), "{name}: {error}");
        }
        for (name, query, weights, covariate) in [
            ("point", Some(&one), None, None),
            ("contrast", Some(&two), None, None),
            ("average_value", None, weights, None),
            ("average_derivative", None, weights, Some("x")),
        ] {
            let target = DebiasedFunctionalTarget::new(name, query, weights, covariate)
                .expect("a complete target");
            assert_eq!(target.label(), name);
        }
    }

    #[test]
    fn a_model_without_smooths_has_no_covariate_of_its_own() {
        let spec = TermCollectionSpec {
            linear_terms: Vec::new(),
            random_effect_terms: Vec::new(),
            smooth_terms: Vec::new(),
            level: Default::default(),
        };
        let error = only_smooth_column(&spec).expect_err("no smooth");
        assert!(error.contains("requires at least one smooth"), "{error}");
    }

    #[test]
    fn the_mean_is_weighted() {
        let values = array![2.0, 10.0];
        assert_eq!(mean(&values, Some(array![1.0, 3.0].view())), 8.0);
        assert_eq!(mean(&values, None), 6.0);
    }
}
