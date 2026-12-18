//! Typed difference-smooth contrast and report orchestration.
//!
//! Front ends provide saved-model schema/term metadata and one design-builder
//! callback. This module owns grid construction, group/pair resolution, row
//! assembly, nuisance-column policy, contrast orientation, covariance-band
//! configuration, and final report rows.

use crate::effects::{self, BandOptions, PointwiseBandOptions, SimultaneousBandOptions};
use crate::interval_reference::IntervalReference;
use gam_data::{ColumnKindTag, DataSchema};
use gam_models::fit_orchestration::{FitFailure, WorkflowError};
use gam_solve::model_types::InferenceCovarianceMode;
use gam_terms::smooth::{TermCollectionSpec, frozen_term_collection_layout};
use ndarray::{Array2, ArrayView1, ArrayView2, s};
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub struct DifferenceSmoothRequest {
    pub view: String,
    pub group: Option<String>,
    pub pairs: Option<Vec<(String, String)>>,
    pub n: usize,
    pub level: Option<f64>,
    pub simultaneous: bool,
    pub n_sim: Option<usize>,
    pub seed: Option<u64>,
    pub marginalise_random: bool,
    pub group_means: bool,
    /// Where the other columns are held, as the model codes them. A column without a value is
    /// held at its first level, at zero, or in the middle of its training range.
    pub template: BTreeMap<String, f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct DifferenceSmoothRow {
    #[serde(flatten)]
    pub view_value: BTreeMap<String, f64>,
    pub group: String,
    pub level_1: String,
    pub level_2: String,
    pub diff: f64,
    pub se: f64,
    pub lower: f64,
    pub upper: f64,
    pub level: f64,
    pub simultaneous: bool,
    pub critical: f64,
    pub covariance_kind: String,
    pub covariance_corrected: bool,
}

/// The differences between groups, and why their rows have no band if they don't: `se`, `lower`,
/// `upper` and `critical` are `NaN` then.
#[derive(Clone, Debug, Serialize)]
pub struct DifferenceSmooth {
    pub rows: Vec<DifferenceSmoothRow>,
    pub band_missing: Option<String>,
}

pub struct DifferenceSmoothInputs<'a> {
    pub schema: &'a DataSchema,
    pub training_feature_ranges: &'a [(f64, f64)],
    pub termspec: &'a TermCollectionSpec,
    /// The coefficients of the curves that are compared.
    pub beta: ArrayView1<'a, f64>,
    /// The centre and the covariance of their posterior, which the bands are of. Without it no row
    /// has a band.
    pub posterior: Option<(ArrayView1<'a, f64>, ArrayView2<'a, f64>)>,
    pub covariance_source: InferenceCovarianceMode,
    /// Law of the standardized band pivot, from [`IntervalReference::of_fit`]:
    /// Student-t on `n − edf` when `covariance` carries an estimated
    /// dispersion, normal otherwise.
    pub reference: IntervalReference,
}

/// `build_design` makes the model's design from rows in the order and coding of `inputs.schema`.
pub fn difference_smooth_report(
    inputs: DifferenceSmoothInputs<'_>,
    request: DifferenceSmoothRequest,
    mut build_design: impl FnMut(Array2<f64>) -> Result<Array2<f64>, WorkflowError>,
) -> Result<Vec<DifferenceSmoothRow>, WorkflowError> {
    let level = request.level.unwrap_or(effects::DEFAULT_BAND_LEVEL);
    if !(0.0 < level && level < 1.0) {
        return Err("difference_smooth level must be in (0, 1)".into());
    }
    if request.n < 2 {
        return Err("difference_smooth n must be at least 2".into());
    }
    if inputs.schema.columns.len() != inputs.training_feature_ranges.len() {
        return Err(FitFailure::input(format!(
            "difference_smooth schema/range mismatch: {} columns but {} training ranges",
            inputs.schema.columns.len(),
            inputs.training_feature_ranges.len()
        )).into());
    }

    let names = || inputs.schema.columns.iter().map(|column| &column.name).collect::<Vec<_>>();
    let position = |name: &str| inputs.schema.columns.iter().position(|column| column.name == name);
    let view_idx = position(&request.view).ok_or_else(|| {
        format!("view column {:?} not found in model schema: {:?}", request.view, names())
    })?;
    let group = match request.group {
        Some(group) => group,
        None => inputs
            .schema
            .columns
            .iter()
            .find(|column| column.kind == ColumnKindTag::Categorical && column.name != request.view)
            .map(|column| column.name.clone())
            .ok_or_else(|| {
                "difference_smooth could not infer a categorical group column; pass group="
                    .to_string()
            })?,
    };
    let group_idx = position(&group)
        .ok_or_else(|| format!("group column {group:?} not found in model schema: {:?}", names()))?;
    let levels = &inputs.schema.columns[group_idx].levels;
    if levels.len() < 2 {
        return Err(format!(
            "group column {group:?} must have at least two saved levels"
        ).into());
    }
    let code = |level: &String| {
        levels.iter().position(|saved| saved == level).ok_or_else(|| {
            format!("difference_smooth level {level:?} is not saved for group {group:?}")
        })
    };
    let pairs: Vec<(usize, usize)> = match &request.pairs {
        Some(pairs) => pairs
            .iter()
            .map(|(left, right)| Ok((code(left)?, code(right)?)))
            .collect::<Result<_, String>>()?,
        None => (0..levels.len())
            .flat_map(|left| (left + 1..levels.len()).map(move |right| (left, right)))
            .collect(),
    };
    if pairs.is_empty() {
        return Err("difference_smooth requires at least one level pair".into());
    }
    if let Some((level, _)) = pairs.iter().find(|(left, right)| left == right) {
        return Err(format!(
            "difference_smooth pair levels must differ; got {:?} twice",
            levels[*level]
        ).into());
    }

    let (lo, hi) = inputs.training_feature_ranges[view_idx];
    if !(lo.is_finite() && hi.is_finite() && lo < hi) {
        return Err(FitFailure::input(format!(
            "difference_smooth view range for {:?} must be finite and increasing; got ({lo:?}, {hi:?})",
            request.view
        )).into());
    }
    let step = (hi - lo) / (request.n - 1) as f64;
    let grid: Vec<f64> = (0..request.n)
        .map(|index| lo + step * index as f64)
        .collect();
    let template =
        complete_template(&request.template, inputs.schema, inputs.training_feature_ranges)?;
    let rows = |level: usize| {
        Array2::from_shape_fn((grid.len(), template.len()), |(row, column)| {
            if column == view_idx {
                grid[row]
            } else if column == group_idx {
                level as f64
            } else {
                template[column]
            }
        })
    };
    // Which columns each random effect owns is read from the engine's layout
    // of the fitted spec, never re-derived: a model without a global intercept
    // column (`0 + …`, an anchored B-spline) starts every block one column
    // earlier than `1 + linear_terms.len()` (#3522).
    let layout = frozen_term_collection_layout(inputs.termspec, inputs.training_feature_ranges)
        .map_err(|error| {
            FitFailure::from(error).context("difference_smooth coefficient layout")
        })?;
    // The slopes of `x:g` are part of the curves that are compared, and not an effect to average
    // over.
    let main_effects: Vec<&str> = inputs
        .termspec
        .random_effect_terms
        .iter()
        .filter(|term| term.main_effect_of().is_some())
        .map(|term| term.name.as_str())
        .collect();
    let random_ranges: Vec<(usize, usize)> = layout
        .random_effect_ranges
        .iter()
        .filter(|(name, _)| main_effects.contains(&name.as_str()))
        .map(|(_, range)| (range.start, range.end))
        .collect();
    let group_ranges: Vec<(usize, usize)> = layout
        .random_effect_ranges
        .iter()
        .filter(|(name, _)| name == &group)
        .map(|(_, range)| (range.start, range.end))
        .collect();
    let band_options = if request.simultaneous {
        BandOptions::Simultaneous(SimultaneousBandOptions {
            level,
            simulations: match request.n_sim {
                Some(simulations) => simulations,
                None => effects::simultaneous_band_simulations(level)?,
            },
            seed: request.seed.unwrap_or(effects::DEFAULT_SIMULATION_SEED),
        })
    } else {
        BandOptions::Pointwise(PointwiseBandOptions { level })
    };
    let source = inputs.covariance_source;
    let covariance_kind = source.as_str().to_string();
    let covariance_corrected = source == InferenceCovarianceMode::SmoothingCorrected;
    let mut output = Vec::with_capacity(pairs.len() * grid.len());

    for (level_1, level_2) in pairs {
        let left = build_design(rows(level_1))?;
        let right = build_design(rows(level_2))?;
        if left.raw_dim() != right.raw_dim() {
            return Err(FitFailure::invariant(format!(
                "difference_smooth candidate designs disagree in shape: {:?} vs {:?}",
                left.raw_dim(),
                right.raw_dim()
            )).into());
        }
        if left.ncols() != layout.ncols() {
            return Err(FitFailure::invariant(format!(
                "difference_smooth candidate design has {} columns but the model layout spans {}",
                left.ncols(),
                layout.ncols()
            )).into());
        }
        // Pair orientation is level_1 - level_2, matching the row labels.
        let mut contrast = &left - &right;
        if request.marginalise_random {
            let ranges = if request.group_means {
                subtract_ranges(&random_ranges, &group_ranges)
            } else {
                random_ranges.clone()
            };
            zero_ranges(&mut contrast, &ranges)?;
        }
        if !request.group_means {
            zero_ranges(&mut contrast, &group_ranges)?;
        }
        let difference = contrast.dot(&inputs.beta);
        let report = match inputs.posterior {
            Some((center, covariance)) => effects::effect_report(
                center,
                covariance,
                contrast.view(),
                band_options,
                inputs.reference,
            )?,
            None => effects::EffectReport::missing(grid.len()),
        };
        for (index, &x) in grid.iter().enumerate() {
            output.push(DifferenceSmoothRow {
                view_value: BTreeMap::from([(request.view.clone(), x)]),
                group: group.clone(),
                level_1: levels[level_1].clone(),
                level_2: levels[level_2].clone(),
                diff: difference[index],
                se: report.se[index],
                lower: report.lower[index],
                upper: report.upper[index],
                level,
                simultaneous: request.simultaneous,
                critical: report.critical,
                covariance_kind: covariance_kind.clone(),
                covariance_corrected,
            });
        }
    }
    Ok(output)
}

/// One value per column of `schema`: that of `template`, or its first level, zero, or the middle
/// of its training range.
fn complete_template(
    template: &BTreeMap<String, f64>,
    schema: &DataSchema,
    ranges: &[(f64, f64)],
) -> Result<Vec<f64>, FitFailure> {
    schema
        .columns
        .iter()
        .zip(ranges)
        .map(|(column, &(lo, hi))| match (template.get(&column.name), column.kind) {
            (Some(&value), _) => Ok(value),
            (None, ColumnKindTag::Categorical) if column.levels.is_empty() => {
                let reason = format!("categorical column {:?} has no saved levels", column.name);
                Err(FitFailure::input(reason))
            }
            (None, ColumnKindTag::Categorical | ColumnKindTag::Binary) => Ok(0.0),
            (None, ColumnKindTag::Continuous) if lo.is_finite() && hi.is_finite() => {
                Ok(0.5 * (lo + hi))
            }
            (None, ColumnKindTag::Continuous) => {
                let reason = format!("training range for {:?} must be finite", column.name);
                Err(FitFailure::input(reason))
            }
        })
        .collect()
}

fn subtract_ranges(ranges: &[(usize, usize)], excluded: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut output = Vec::new();
    for &(start, end) in ranges {
        let mut segments = vec![(start, end)];
        for &(excluded_start, excluded_end) in excluded {
            let mut next = Vec::new();
            for (segment_start, segment_end) in segments {
                if excluded_end <= segment_start || excluded_start >= segment_end {
                    next.push((segment_start, segment_end));
                } else {
                    if segment_start < excluded_start {
                        next.push((segment_start, excluded_start));
                    }
                    if excluded_end < segment_end {
                        next.push((excluded_end, segment_end));
                    }
                }
            }
            segments = next;
        }
        output.extend(segments.into_iter().filter(|(start, end)| start < end));
    }
    output
}

fn zero_ranges(design: &mut Array2<f64>, ranges: &[(usize, usize)]) -> Result<(), FitFailure> {
    for &(start, end) in ranges {
        if start > end || end > design.ncols() {
            return Err(FitFailure::invariant(format!(
                "difference_smooth design range {start}..{end} exceeds {} columns",
                design.ncols()
            )));
        }
        if start < end {
            design.slice_mut(s![.., start..end]).fill(0.0);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_data::SchemaColumn;
    use gam_terms::smooth::{LinearTermSpec, ModelLevel, RandomEffectTermSpec};
    use ndarray::Array1;

    fn categorical(name: &str, levels: &[&str]) -> SchemaColumn {
        SchemaColumn {
            name: name.to_string(),
            kind: ColumnKindTag::Categorical,
            levels: levels.iter().map(|level| level.to_string()).collect(),
        }
    }

    fn random_effect(name: &str, feature_col: usize, levels: usize) -> RandomEffectTermSpec {
        RandomEffectTermSpec::of_factor(name, feature_col, true).with_levels(&(0..levels).map(|code| code as f64).collect::<Vec<_>>())
    }

    /// The engine's own prediction builder, so the columns are the real layout's.
    fn engine_design(
        spec: &TermCollectionSpec,
    ) -> impl FnMut(Array2<f64>) -> Result<Array2<f64>, WorkflowError> {
        move |rows| {
            gam_terms::smooth::build_term_collection_prediction_design(rows.view(), spec)
                .map(|design| design.design.to_dense())
                .map_err(|error| FitFailure::from(error).into())
        }
    }

    fn request(
        pairs: (&str, &str),
        marginalise_random: bool,
        group_means: bool,
    ) -> DifferenceSmoothRequest {
        DifferenceSmoothRequest {
            view: "x".to_string(),
            group: Some("g".to_string()),
            pairs: Some(vec![(pairs.0.to_string(), pairs.1.to_string())]),
            n: 2,
            level: Some(0.95),
            simultaneous: false,
            n_sim: None,
            seed: None,
            marginalise_random,
            group_means,
            template: BTreeMap::new(),
        }
    }

    fn report(
        schema: &DataSchema,
        ranges: &[(f64, f64)],
        spec: &TermCollectionSpec,
        beta: &Array1<f64>,
        request: DifferenceSmoothRequest,
    ) -> Vec<DifferenceSmoothRow> {
        report_about(schema, ranges, spec, beta, beta, request)
    }

    /// The report of a posterior centred on `center`.
    fn report_about(
        schema: &DataSchema,
        ranges: &[(f64, f64)],
        spec: &TermCollectionSpec,
        beta: &Array1<f64>,
        center: &Array1<f64>,
        request: DifferenceSmoothRequest,
    ) -> Vec<DifferenceSmoothRow> {
        let covariance = Array2::<f64>::eye(beta.len()) * 0.1;
        difference_smooth_report(
            DifferenceSmoothInputs {
                schema,
                training_feature_ranges: ranges,
                termspec: spec,
                beta: beta.view(),
                posterior: Some((center.view(), covariance.view())),
                covariance_source: InferenceCovarianceMode::Conditional,
                reference: IntervalReference::Normal,
            },
            request,
            engine_design(spec),
        )
        .expect("difference report")
    }

    #[test]
    fn pair_orientation_and_report_are_owned_by_core() {
        let schema = DataSchema {
            columns: vec![
                SchemaColumn {
                    name: "x".to_string(),
                    kind: ColumnKindTag::Continuous,
                    levels: Vec::new(),
                },
                categorical("g", &["A", "B"]),
            ],
        };
        // Layout: [intercept | g_A g_B].
        let termspec = TermCollectionSpec {
            linear_terms: Vec::new(),
            smooth_terms: Vec::new(),
            random_effect_terms: vec![random_effect("g", 1, 2)],
            level: ModelLevel::Intercept,
        };
        let beta = Array1::from_vec(vec![0.0, 0.0, 1.5]);
        let ranges = [(0.0, 1.0), (0.0, 1.0)];
        let asked = || request(("B", "A"), false, true);
        let rows = report(&schema, &ranges, &termspec, &beta, asked());
        assert_eq!(rows.len(), 2);
        assert!(rows.iter().all(|row| (row.diff - 1.5).abs() < 1.0e-12));

        // The bands lie around the centre of the posterior, and the curves stay the fitted ones.
        let center = Array1::from_vec(vec![0.0, 0.25, 2.0]);
        let beside = report_about(&schema, &ranges, &termspec, &beta, &center, asked());
        for (row, about_beta) in beside.iter().zip(&rows) {
            assert_eq!((row.diff, row.se), (about_beta.diff, about_beta.se));
            assert!((0.5 * (row.lower + row.upper) - 1.75).abs() < 1.0e-12);
        }
    }

    /// #3522: without a global intercept column the linear term owns column 0
    /// and each random effect starts one column earlier than
    /// `1 + linear_terms.len()`. The nuisance columns zeroed out of the
    /// contrast must be the engine's, so the no-intercept model reports exactly
    /// what the same model reparameterised with an intercept reports.
    #[test]
    fn random_effect_columns_follow_the_engine_layout_without_an_intercept() {
        let schema = DataSchema {
            columns: vec![
                SchemaColumn {
                    name: "x".to_string(),
                    kind: ColumnKindTag::Continuous,
                    levels: Vec::new(),
                },
                categorical("g", &["A", "B"]),
                categorical("h", &["u", "v"]),
            ],
        };
        let ranges = [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)];
        let spec = |level| TermCollectionSpec {
            linear_terms: vec![LinearTermSpec {
                name: "x".to_string(),
                feature_cols: vec![0],
                double_penalty: false,
                coefficient_geometry: Default::default(),
                coefficient_min: None,
                coefficient_max: None,
                frozen_function_mass: None,
            }],
            smooth_terms: Vec::new(),
            random_effect_terms: vec![random_effect("g", 1, 2), random_effect("h", 2, 2)],
            level,
        };
        // No intercept: [x | g_A g_B | h_u h_v]; with one: [1 | x | g_A g_B | h_u h_v].
        let without = spec(ModelLevel::NoIntercept);
        let with = spec(ModelLevel::Intercept);
        let beta_without = Array1::from_vec(vec![0.7, 0.3, -0.4, 0.2, 0.9]);
        let beta_with = Array1::from_vec(vec![1.3, 0.7, 0.3, -0.4, 0.2, 0.9]);
        for (marginalise_random, group_means, expected) in
            [(false, false, 0.0), (true, true, -0.7), (false, true, -0.7)]
        {
            let request = || request(("B", "A"), marginalise_random, group_means);
            let rows_without = report(&schema, &ranges, &without, &beta_without, request());
            let rows_with = report(&schema, &ranges, &with, &beta_with, request());
            assert_eq!(rows_without.len(), rows_with.len());
            for (a, b) in rows_without.iter().zip(&rows_with) {
                assert!(
                    (a.diff - expected).abs() < 1.0e-12,
                    "marginalise={marginalise_random} group_means={group_means}: diff {} != {expected}",
                    a.diff
                );
                assert!(
                    (a.diff - b.diff).abs() < 1.0e-12,
                    "{} vs {}",
                    a.diff,
                    b.diff
                );
                assert!((a.se - b.se).abs() < 1.0e-12, "{} vs {}", a.se, b.se);
            }
        }
    }

    #[test]
    fn a_template_fills_only_the_columns_without_a_value() {
        let numeric = |name: &str, kind| SchemaColumn {
            name: name.to_string(),
            kind,
            levels: Vec::new(),
        };
        let schema = DataSchema {
            columns: vec![
                numeric("x", ColumnKindTag::Continuous),
                numeric("treated", ColumnKindTag::Binary),
                categorical("g", &["A", "B"]),
            ],
        };
        let ranges = [(2.0, 6.0), (0.0, 1.0), (0.0, 1.0)];
        let given = BTreeMap::from([("treated".to_string(), 1.0), ("g".to_string(), 1.0)]);
        let complete = |template: &BTreeMap<String, f64>| {
            complete_template(template, &schema, &ranges).expect("template")
        };
        assert_eq!(complete(&given), [4.0, 1.0, 1.0]);
        assert_eq!(complete(&BTreeMap::new()), [4.0, 0.0, 0.0]);
    }
}
