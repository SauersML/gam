//! What a saved model reports about itself: the summary payload and the report
//! card, with one owner for every front door (#2899 F3).
//!
//! `gamfit`'s `Model.summary()` serializes [`saved_model_summary`] and its
//! `Model.report()` renders [`saved_model_report_input`]. `gam report` starts
//! from the same report input and adds only what the data it is given can show.
//! Before this module the summary payload was assembled inside the Python
//! binding, and each front door built its own report card. The two named the
//! model class and the family differently, and the Python report left out the
//! criterion certificate, the smoothing forensics, the anisotropic scales, the
//! measure-jet spectrum and the residual-cascade route.

use crate::inference::model::{
    FittedFamily, FittedModel, FittedModelError, GroupMetadata, PredictModelClass,
    SavedDeploymentExtension,
};
use crate::survival::predict::fit_result_from_saved_model_for_prediction;
use crate::report::{
    AnisotropicScalesRow, AsymptoteRailRow, BasisCheckRow, CoefficientRow, CriterionCertificateRow,
    CriterionStationarityRow, EdfBlockRow, MeasureJetSpectrumRow, ReportInput,
    SmoothingForensicsRow,
};
use gam_solve::estimate::{
    EstimationError, ParametricPValueUnavailable, SmoothPValueUnavailable, UnifiedFitResult,
};
use gam_terms::smooth::TermCollectionSpec;
use ndarray::Array2;
use serde::Serialize;

/// The model-class label a saved model publishes in its prediction, sampling
/// and summary payloads and on its report card.
pub fn prediction_model_class_label(model: &FittedModel) -> String {
    let payload = model.payload();
    match &payload.family_state {
        FittedFamily::Survival {
            survival_likelihood,
            ..
        } => match survival_likelihood
            .as_deref()
            .or(payload.survival_likelihood.as_deref())
        {
            _ if payload
                .survival_cause_count
                .is_some_and(|cause_count| cause_count > 1) =>
            {
                "competing risks survival".to_string()
            }
            Some("marginal-slope") => "survival marginal-slope".to_string(),
            Some("location-scale") => "survival location-scale".to_string(),
            None
            | Some("latent")
            | Some("latent-binary")
            | Some("transformation")
            | Some("weibull")
            | Some("royston-parmar")
            | Some(_) => model.predict_model_class().name().to_string(),
        },
        FittedFamily::LatentSurvival { .. } => "latent survival".to_string(),
        FittedFamily::LatentBinary { .. } => "latent binary".to_string(),
        FittedFamily::Standard { .. }
        | FittedFamily::LocationScale { .. }
        | FittedFamily::MarginalSlope { .. }
        | FittedFamily::TransformationNormal { .. } => {
            model.predict_model_class().name().to_string()
        }
    }
}

/// Synthesize a small representative data matrix from saved per-axis training
/// ranges, used only to rebuild the design *structure* (per-term coefficient
/// ranges, nullspace dimensions, penalty counts) for the summary smooth-term
/// table. The basis layout these fields describe is fixed by the frozen
/// `resolved_termspec`, not by the data values, so axis-spanning midpoints
/// reproduce the training-time block layout deterministically while remaining
/// inside the training bounding box (no extrapolation artefacts).
///
/// Columns named in `factor_levels` are categorical factors (main effects,
/// factor-aware interactions, `by=` factors, or factor-smooth groups): their
/// values must be bit-identical to a frozen level or the design rebuild fails
/// (#1370/#2787). Those columns are filled by cycling through the exact frozen
/// level bit patterns instead of axis midpoints, so every categorical design
/// block is represented. The row count grows to cover the widest factor so no
/// level is dropped.
fn representative_data_from_ranges(
    ranges: &[(f64, f64)],
    factor_levels: &std::collections::BTreeMap<usize, Vec<u64>>,
) -> Array2<f64> {
    const REP_ROWS_MIN: usize = 16;
    // Enough rows that the widest factor has every level represented.
    let max_levels = factor_levels.values().map(|lv| lv.len()).max().unwrap_or(0);
    let rep_rows = REP_ROWS_MIN.max(max_levels).max(1);
    let n_cols = ranges.len();
    let mut data = Array2::<f64>::zeros((rep_rows, n_cols));
    for (col, &(lo, hi)) in ranges.iter().enumerate() {
        if let Some(lv) = factor_levels.get(&col) {
            // Categorical column: cycle through the frozen level bit patterns so
            // every level appears and each value is a valid, bit-exact level.
            if !lv.is_empty() {
                for row in 0..rep_rows {
                    data[[row, col]] = f64::from_bits(lv[row % lv.len()]);
                }
                continue;
            }
        }
        let (lo, hi) = if lo.is_finite() && hi.is_finite() && hi >= lo {
            (lo, hi)
        } else {
            (0.0, 1.0)
        };
        for row in 0..rep_rows {
            let frac = if rep_rows > 1 {
                row as f64 / (rep_rows - 1) as f64
            } else {
                0.5
            };
            data[[row, col]] = lo + frac * (hi - lo);
        }
    }
    data
}

/// Build the mgcv-style per-smooth significance table for the FFI summary.
///
/// This is marshalling, not a second summary: the table comes from
/// `gam_solve::estimate::smooth_term_summary_rows`, the one walk of the
/// fit's penalty layout that the in-process CLI summary also uses (#2470).
/// Random-effect blocks get the variance-component score test the fit recorded
/// (`FitArtifacts::random_effect_tests`, scored against its exact boundary null
/// law, not a Wald χ²), and penalized smooth terms get the variance-component
/// score test read off the fit's exact curvature, or the typed reason it cannot
/// be computed.
///
/// The "Mirrors `main.rs::build_model_summary`'s smooth-term loop" this
/// sentence used to open with was accurate and was the problem: a comment
/// asserting parity between two implementations is the marker for a wiring that
/// should have had one.
///
/// `Ok(rows)` is the table (empty exactly when the model has no smooth or
/// random-effect terms). `Err(reason)` is every other way the table can be
/// absent — a model saved without `resolved_termspec` or training feature
/// ranges, a frozen spec that fails validation, or a frozen-basis design
/// replay that fails — and the caller publishes that reason as
/// `smooth_terms_unavailable` next to the empty table. `summary()` still
/// succeeds; what it no longer does is report an absence without its reason.
/// The replay failure in particular used to be swallowed to an empty vector,
/// which is how a categorical main effect erased every co-fitted `s(x)` row
/// (#2787): the table looked exactly like "no smooth terms".
///
/// The parametric rows come from the same replayed designs, through
/// `gam_solve::estimate::parametric_term_summary_rows`, which the CLI summary
/// also calls. They need each design's intercept and linear-term column ranges
/// but not the per-penalty record, so a smoothing-parameter layout mismatch
/// voids only the smooth table.
fn summary_term_tables(
    model: &FittedModel,
    fit: &gam_solve::estimate::UnifiedFitResult,
) -> SummaryTermTables {
    let replayed = summary_training_ranges(model).and_then(|ranges| {
        summary_predictor_blocks(model, fit)?
            .into_iter()
            .map(|predictor| replay_predictor(predictor, ranges))
            .collect::<Result<Vec<_>, String>>()
    });
    match replayed {
        Ok(predictors) => SummaryTermTables {
            parametric: Ok(predictors
                .iter()
                .flat_map(|predictor| parametric_rows(predictor, fit))
                .collect()),
            smooth: predictors
                .iter()
                .map(|predictor| predictor_block_smooth_terms(predictor, fit))
                .collect::<Result<Vec<_>, String>>()
                .map(|tables| tables.into_iter().flatten().collect()),
        },
        Err(reason) => SummaryTermTables {
            parametric: Err(reason.clone()),
            smooth: Err(reason),
        },
    }
}

/// The two term tables of a summary, each with the reason it is absent.
struct SummaryTermTables {
    parametric: Result<Vec<SummaryParametricTermRow>, String>,
    smooth: Result<Vec<SummarySmoothTermRow>, String>,
}

/// The saved training feature ranges every predictor's replay reads.
fn summary_training_ranges(model: &FittedModel) -> Result<&[(f64, f64)], String> {
    let payload = model.payload();
    let Some(ranges) = payload.training_feature_ranges.as_ref() else {
        return Err("model was saved without training feature ranges; refit to recover the \
                    per-smooth table"
            .to_string());
    };
    let Some(headers) = payload.training_headers.as_ref() else {
        return Err("model was saved without training headers; refit to recover the \
                    per-smooth table"
            .to_string());
    };
    if ranges.len() != headers.len() {
        return Err(format!(
            "saved training feature ranges ({}) and headers ({}) disagree on the column count",
            ranges.len(),
            headers.len()
        ));
    }
    Ok(ranges.as_slice())
}

/// One predictor the per-smooth table presents: its frozen spec, and where its
/// block sits in the fit's flat coefficient and penalty layouts.
struct SummaryPredictorBlock<'a> {
    /// The predictor's name on each of its rows, `None` for a single-predictor
    /// fit, whose rows need no qualifier.
    predictor: Option<&'static str>,
    spec: &'a TermCollectionSpec,
    /// The payload field `spec` was read from, for the absence reasons.
    spec_field: &'static str,
    offset: gam_solve::estimate::SummaryBlockOffset,
    /// How the replayed design sits inside the fit block that carries it.
    placement: SummaryBlockPlacement<'a>,
}

/// How a presented predictor's replayed design maps onto the fit block that
/// carries it, and so which coefficient and λ counts the replay must reproduce.
#[derive(Clone, Copy)]
enum SummaryBlockPlacement<'a> {
    /// The design is the fit's leading Mean or Location block, read from global
    /// index 0; `saved_lambdas_index_rebuilt_layout` owns the λ-count check.
    Leading,
    /// The design is this whole fit block.
    Whole(&'a gam_solve::estimate::FittedBlock),
    /// The design is the covariate tail of a Royston-Parmar block laid out as
    /// `[time basis | time wiggle | covariates]` (Weibull and transformation
    /// survival, #3568): its columns start `time_columns` into the block, and
    /// its λ are the block's last ones, after the time penalties.
    CovariateTail {
        block: &'a gam_solve::estimate::FittedBlock,
        time_columns: usize,
    },
}

impl SummaryPredictorBlock<'_> {
    /// How an absence reason names this predictor.
    fn label(&self) -> String {
        match self.predictor {
            Some(predictor) => format!("{predictor} predictor (`{}`)", self.spec_field),
            None => format!("`{}`", self.spec_field),
        }
    }
}

/// The predictors a saved fit's per-smooth table walks, in the fit's block
/// order.
///
/// A Bernoulli marginal-slope fit has two formulas, and each owns one block of
/// the fit: the marginal surface (the Location block, built from
/// `resolved_termspec`) and the slope surface (the Scale block, built from
/// `resolved_slopespec`). Each is replayed from its own spec and read against
/// its own λ slice and coefficient offset (#2997). Replaying the marginal spec
/// alone against every block's λ is what refused the table for every such
/// model as a stale save. Blocks with no formula of their own (a score-warp or
/// link-deviation flex block) own λ and coefficients but no summary rows; they
/// still advance the offsets of the blocks after them.
///
/// Every other fit presents its one covariate predictor from
/// `resolved_termspec`, placed at the fit block that carries it (#3568): the
/// first Mean block, else the first Location block, else the Threshold block
/// of a threshold/log-σ fit (in a location-scale survival fit the
/// time-transform block leads it). Its offsets count every block before it, and
/// its λ count is checked against that block alone. A Royston-Parmar survival
/// fit (Weibull, transformation) has one Mean block holding the time basis and
/// the covariates together, so the covariate columns start after the time
/// prologue inside it. Reading every fit's spec at global index 0 put the time
/// block's coefficients under the covariates' names. A multi-block fit with no
/// such block (a competing-risks fit, whose covariates live inside every
/// cause's time block) has no one block the spec builds, and is refused with
/// its block roles rather than read at 0.
fn summary_predictor_blocks<'a>(
    model: &'a FittedModel,
    fit: &'a gam_solve::estimate::UnifiedFitResult,
) -> Result<Vec<SummaryPredictorBlock<'a>>, String> {
    use gam_solve::estimate::{BlockRole, SummaryBlockOffset};
    let payload = model.payload();
    let frozen = |spec: Option<&'a TermCollectionSpec>, field: &'static str| {
        let spec = spec.ok_or_else(|| {
            format!("model was saved without `{field}`; refit to recover the per-smooth table")
        })?;
        spec.validate_frozen(field)
            .map_err(|err| format!("saved `{field}` failed validation: {err}"))?;
        Ok::<_, String>(spec)
    };
    if !matches!(payload.family_state, FittedFamily::MarginalSlope { .. }) {
        let spec = frozen(payload.resolved_termspec.as_ref(), "resolved_termspec")?;
        let presented = [BlockRole::Mean, BlockRole::Location, BlockRole::Threshold]
            .into_iter()
            .find_map(|role| fit.blocks.iter().position(|block| block.role == role));
        let (offset, placement) = match presented {
            None if fit.blocks.len() <= 1 => {
                (SummaryBlockOffset::default(), SummaryBlockPlacement::Leading)
            }
            None => {
                let roles: Vec<&str> = fit.blocks.iter().map(|block| block.role.name()).collect();
                return Err(format!(
                    "no block of the saved fit carries the `resolved_termspec` predictor (block \
                     roles: {roles:?}), so its coefficient and smoothing-parameter offsets are \
                     unknown"
                ));
            }
            Some(index) => {
                let block = &fit.blocks[index];
                let royston_parmar = matches!(payload.family_state, FittedFamily::Survival { .. })
                    && block.role == BlockRole::Mean
                    && fit.block_by_role(BlockRole::Time).is_none();
                let placement = if royston_parmar {
                    SummaryBlockPlacement::CovariateTail {
                        block,
                        time_columns: royston_parmar_time_columns(model)?,
                    }
                } else if index == 0 && block.role != BlockRole::Threshold {
                    SummaryBlockPlacement::Leading
                } else {
                    SummaryBlockPlacement::Whole(block)
                };
                let offset = SummaryBlockOffset {
                    coefficients: fit.blocks[..index].iter().map(|b| b.beta.len()).sum(),
                    penalties: fit.blocks[..index].iter().map(|b| b.lambdas.len()).sum(),
                };
                if !matches!(placement, SummaryBlockPlacement::Leading) {
                    validate_block_totals(fit)?;
                }
                (offset, placement)
            }
        };
        return Ok(vec![SummaryPredictorBlock {
            predictor: None,
            spec,
            spec_field: "resolved_termspec",
            offset,
            placement,
        }]);
    }
    let mut predictors = Vec::new();
    let mut offset = SummaryBlockOffset::default();
    for block in &fit.blocks {
        let formula = match block.role {
            BlockRole::Location => Some(("marginal", payload.resolved_termspec.as_ref(), "resolved_termspec")),
            BlockRole::Scale => Some(("slope", payload.resolved_slopespec.as_ref(), "resolved_slopespec")),
            _ => None,
        };
        if let Some((predictor, spec, spec_field)) = formula {
            predictors.push(SummaryPredictorBlock {
                predictor: Some(predictor),
                spec: frozen(spec, spec_field)
                    .map_err(|reason| format!("{predictor} predictor: {reason}"))?,
                spec_field,
                offset,
                placement: SummaryBlockPlacement::Whole(block),
            });
        }
        offset.coefficients += block.beta.len();
        offset.penalties += block.lambdas.len();
    }
    validate_block_totals(fit)?;
    for (predictor, role) in [("marginal", BlockRole::Location), ("slope", BlockRole::Scale)] {
        if !predictors.iter().any(|block| block.predictor == Some(predictor)) {
            return Err(format!(
                "{predictor} predictor: the saved marginal-slope fit has no {} block",
                role.name()
            ));
        }
    }
    Ok(predictors)
}

/// Refuse a fit whose per-block coefficient and λ counts do not add up to its
/// flat layout, since no block's global offset is then known.
fn validate_block_totals(fit: &UnifiedFitResult) -> Result<(), String> {
    let coefficients: usize = fit.blocks.iter().map(|block| block.beta.len()).sum();
    let penalties: usize = fit.blocks.iter().map(|block| block.lambdas.len()).sum();
    if coefficients != fit.beta.len() || penalties != fit.lambdas.len() {
        return Err(format!(
            "the saved fit's blocks hold {coefficients} coefficients and {penalties} smoothing \
             parameters but its flat layout has {} and {}, so no block's offset is known",
            fit.beta.len(),
            fit.lambdas.len()
        ));
    }
    Ok(())
}

/// The width of the time prologue of a Royston-Parmar survival block: the
/// saved time basis evaluated at the saved anchor (the row the fit and the
/// saved-model sampler centre the time design with, so it has the fit's time
/// width), followed by the baseline time-wiggle coefficients.
fn royston_parmar_time_columns(model: &FittedModel) -> Result<usize, String> {
    let payload = model.payload();
    let basis = crate::inference::model::load_survival_time_basis_config_from_model(model)?;
    let anchor = payload.survival_time_anchor.ok_or_else(|| {
        "survival model was saved without `survival_time_anchor`, so the time prologue of its \
         [time | covariates] block has no known width; refit to recover the term tables"
            .to_string()
    })?;
    let time = crate::survival::evaluate_survival_time_basis_row(anchor, &basis)?.len();
    Ok(time
        + payload
            .beta_baseline_timewiggle
            .as_ref()
            .map_or(0, Vec::len))
}

/// One predictor's frozen basis replayed at representative inputs: the design
/// whose column layout both of its term tables read.
struct ReplayedPredictor<'a> {
    predictor: SummaryPredictorBlock<'a>,
    design: gam_terms::smooth::TermCollectionDesign,
}

fn replay_predictor<'a>(
    mut predictor: SummaryPredictorBlock<'a>,
    ranges: &'a [(f64, f64)],
) -> Result<ReplayedPredictor<'a>, String> {
    // Every categorical column — including a fixed main effect represented by
    // a frozen random-effect block — must carry a valid saved level or the
    // design rebuild fails. That failure was swallowed to an EMPTY table for
    // the whole model, erasing co-fitted `s(x)` rows too (#1370/#2787).
    // Synthesize representative data from the term collection's authoritative
    // factor vocabulary so every categorical carrier replays coherently.
    let factor_levels = predictor.spec.frozen_factor_levels_by_col();
    let data = representative_data_from_ranges(ranges, &factor_levels);
    let design = gam_terms::smooth::build_term_collection_design(data.view(), predictor.spec)
        .map_err(|err| format!("{}: frozen-basis design replay failed: {err}", predictor.label()))?;
    // Both term tables index the fit's coefficients through the design's
    // columns, so a replay whose width does not fill its place in the block is
    // refused for both, not only for the smooth table.
    let columns = design.design.ncols();
    match predictor.placement {
        SummaryBlockPlacement::Leading => {}
        SummaryBlockPlacement::Whole(block) => {
            if columns != block.beta.len() {
                return Err(format!(
                    "{}: the rebuilt design has {columns} coefficients but the fit's {} block \
                     has {}",
                    predictor.label(),
                    block.role.name(),
                    block.beta.len()
                ));
            }
        }
        SummaryBlockPlacement::CovariateTail {
            block,
            time_columns,
        } => {
            if time_columns + columns != block.beta.len() {
                return Err(format!(
                    "{}: the fit's {} block has {} coefficients, not the {time_columns} of its \
                     time prologue plus the {columns} of the rebuilt covariate design",
                    predictor.label(),
                    block.role.name(),
                    block.beta.len()
                ));
            }
            predictor.offset.coefficients += time_columns;
        }
    }
    Ok(ReplayedPredictor { predictor, design })
}

/// Refuse a replayed design whose penalty blocks do not line up with the fit's
/// flat λ layout, and place them in it: every reader indexes the fit's λ by the
/// replay's block-local penalty positions shifted by the returned offset, so a
/// rebuild with another block count would misread them. The coefficient columns
/// were already checked and placed by [`replay_predictor`].
fn replayed_penalty_offset(
    replayed: &ReplayedPredictor<'_>,
    fit: &UnifiedFitResult,
    context: &str,
) -> Result<gam_solve::estimate::SummaryBlockOffset, String> {
    let predictor = &replayed.predictor;
    let design = &replayed.design;
    let mut offset = predictor.offset;
    match predictor.placement {
        SummaryBlockPlacement::Leading => {
            crate::inference::model::saved_lambdas_index_rebuilt_layout(
                predictor.spec,
                design.penalties.len(),
                fit,
                context,
            )?
        }
        SummaryBlockPlacement::Whole(block) => {
            if design.penalties.len() != block.lambdas.len() {
                return Err(format!(
                    "{}: the rebuilt design has {} penalty blocks but the fit's {} block has \
                     {} smoothing parameters",
                    predictor.label(),
                    design.penalties.len(),
                    block.role.name(),
                    block.lambdas.len()
                ));
            }
        }
        SummaryBlockPlacement::CovariateTail { block, .. } => {
            // The block's λ are the time penalties followed by the covariate
            // blocks the fit admitted (`covariate_penalty_blocks`, in design
            // order), so the design's penalties are the block's last λ exactly
            // when the fit admitted every one of them.
            let admitted = crate::survival::covariate_penalty_blocks(
                &design.penalties,
                &design.nullspace_dims,
                design.design.ncols(),
                0,
            )
            .len();
            if admitted != design.penalties.len() || admitted > block.lambdas.len() {
                return Err(format!(
                    "{}: the fit's {} block has {} smoothing parameters and the rebuilt \
                     covariate design has {} penalty blocks, of which the survival fit admits \
                     {admitted}, so the covariate λ are not the block's trailing ones",
                    predictor.label(),
                    block.role.name(),
                    block.lambdas.len(),
                    design.penalties.len()
                ));
            }
            offset.penalties += block.lambdas.len() - admitted;
        }
    }
    Ok(offset)
}

/// One predictor of a saved fit with its frozen basis replayed: the penalty
/// blocks (`design.penalties`, parallel to `design.penaltyinfo`) and the
/// coefficient columns they cover, placed in the fit's flat layouts by
/// `offset`. Block-local column `j` is global coefficient
/// `offset.coefficients + j`; penalty block `i` owns `fit.lambdas[offset.penalties + i]`.
pub struct SavedPredictorDesign {
    /// The predictor's name in a multi-predictor fit, `None` for a
    /// single-predictor fit.
    pub predictor: Option<&'static str>,
    pub design: gam_terms::smooth::TermCollectionDesign,
    pub offset: gam_solve::estimate::SummaryBlockOffset,
}

/// Replay every predictor of a saved fit from its frozen spec, checked against
/// the fit's coefficient and penalty layout, so readers of the fitted penalty
/// structure (`S_b`, its rank, its prior mean, its λ) share the one replay the
/// summary tables use.
pub fn saved_predictor_designs(
    model: &FittedModel,
    fit: &UnifiedFitResult,
    context: &str,
) -> Result<Vec<SavedPredictorDesign>, String> {
    let ranges = summary_training_ranges(model)?;
    summary_predictor_blocks(model, fit)?
        .into_iter()
        .map(|predictor| {
            let replayed = replay_predictor(predictor, ranges)?;
            let offset = replayed_penalty_offset(&replayed, fit, context)?;
            Ok(SavedPredictorDesign {
                predictor: replayed.predictor.predictor,
                design: replayed.design,
                offset,
            })
        })
        .collect()
}

fn parametric_rows(
    replayed: &ReplayedPredictor<'_>,
    fit: &UnifiedFitResult,
) -> Vec<SummaryParametricTermRow> {
    let predictor = &replayed.predictor;
    gam_solve::estimate::parametric_term_summary_rows(
        &replayed.design,
        predictor.spec,
        fit,
        predictor.offset,
    )
    .into_iter()
    .map(|row| SummaryParametricTermRow {
        name: row.name,
        predictor: predictor.predictor,
        estimate: row.estimate,
        std_error: row.std_error,
        statistic: row.statistic,
        p_value: row.pvalue,
        test: row.test.label(),
        p_value_unavailable: row.pvalue_unavailable,
    })
    .collect()
}

/// The per-smooth rows of one predictor, read off its replayed design.
fn predictor_block_smooth_terms(
    replayed: &ReplayedPredictor<'_>,
    fit: &UnifiedFitResult,
) -> Result<Vec<SummarySmoothTermRow>, String> {
    let predictor = &replayed.predictor;
    let design = &replayed.design;
    // The walk below reads the fit's per-penalty record by the rebuilt layout's
    // global index, so a rebuild with another block count would misread it.
    let offset = replayed_penalty_offset(replayed, fit, "per-smooth summary")?;

    // The walk over the fit's flat penalty layout — the `LinearTermRidge`
    // prologue, the random-effect blocks that own no entry, the block-local →
    // global coefficient shift, the per-term influence trace, and the smooth
    // test with its reference distribution — is ONE accounting, shared with the
    // in-process CLI summary (#2470). Both surfaces spelled it out, so #1219,
    // #1277, #1360, #1368 and #1372 each had to be landed twice. Every fitted
    // quantity the test reads comes from `fit`; the frozen-basis replay supplies
    // only the term structure.
    let rows = gam_solve::estimate::smooth_term_summary_rows(design, fit, offset);
    Ok(rows
        .into_iter()
        .map(|row| SummarySmoothTermRow {
            name: row.name,
            predictor: predictor.predictor,
            edf: row.edf,
            ref_df: row.ref_df,
            chi_sq: row.chi_sq,
            p_value: row.pvalue,
            lambdas: row.lambdas,
            edf_rank_bound: row.edf_rank_bound,
            p_value_unavailable: row.pvalue_unavailable,
        })
        .collect())
}

/// Read the fitted κ̂ off every `curv(...)` constant-curvature smooth in the
/// resolved (fitted) spec (#944). κ̂ is the outer optimiser's argmin of the
/// profiled criterion over κ; it lives in the basis spec the fit wrote back, so
/// surfacing it is a pure read — no refit, no original data needed. The verdict
/// here is the point-estimate sign tag only; the level-α geometry decision
/// (and the κ = 0 flatness p-value) is the profile-CI from
/// `curvature_inference_json`, which re-profiles `V_p(κ)` against the data.
fn summary_curvature_estimands(model: &FittedModel) -> Vec<SummaryCurvatureRow> {
    use gam_terms::smooth::SmoothBasisSpec;
    let payload = model.payload();
    let Some(spec) = payload.resolved_termspec.as_ref() else {
        return Vec::new();
    };
    let mut out = Vec::<SummaryCurvatureRow>::new();
    for (term_idx, term) in spec.smooth_terms.iter().enumerate() {
        let SmoothBasisSpec::ConstantCurvature { spec: cc, .. } = &term.basis else {
            continue;
        };
        if !cc.kappa.is_finite() {
            continue;
        }
        // Sign-of-κ̂ point tag, read off the exact sign. κ carries units of
        // inverse squared length, so any fixed band around zero would move
        // with the latent scale; the "flat vs curved" call belongs to the
        // κ = 0 LR test, not to this label.
        let geometry = if cc.kappa > 0.0 {
            "spherical"
        } else if cc.kappa < 0.0 {
            "hyperbolic"
        } else {
            "flat"
        };
        out.push(SummaryCurvatureRow {
            name: term.name.clone(),
            term_idx,
            kappa_hat: cc.kappa,
            geometry,
        });
    }
    out
}

/// Canonical fitted quantities reconstructed from a spline-scan model's saved
/// `SplineScanFit` (#1046).
///
/// A scan-routed model (the single-1-D-smooth, Gaussian-identity shape that
/// `spline_scan_fast_path` diverts to the exact O(n) state-space smoother)
/// carries **no dense `fit_result`** — by design the smoother keeps only the
/// per-knot posterior, never a dense design/Gram. So the FFI summary surface
/// reconstructs exactly what the smoother retained: the selected smoothing
/// parameter, the effective d.o.f. (tr S), the diffuse REML score, the ordinary
/// Gaussian log-likelihood, the profiled scale, and the recovered deviance.
/// This mirrors the numbers the CLI fit log already prints from the same state.
///
/// The dense per-coefficient β / covariance is deliberately NOT materialized:
/// the smoother's natural parameters are the per-knot function values, of which
/// there are ~`n` (the scan exists precisely to avoid an O(n) design and an
/// O(n²) covariance). The summary therefore reports the model the way
/// `summary.gam` does — a parametric block (empty here; the smoother absorbs the
/// polynomial null space into the smooth) plus a smooth-terms table keyed on EDF
/// — rather than dumping ~`n` basis coefficients.
pub struct ScanIntrospection {
    pub feature_column: String,
    /// Original row count before tied abscissae were pooled into knots.
    pub training_sample_size: usize,
    /// Effective degrees of freedom (tr S), strictly between the polynomial
    /// null-space dimension `order` and `n`.
    pub edf: f64,
    /// Selected smoothing parameter `λ` (always positive).
    pub lambda: f64,
    /// Diffuse REML expressed as a COST (lower is better): the negative
    /// restricted log marginal likelihood, on the same sign convention as the
    /// dense `reml_score`. It is exact up to the λ-free additive constant the
    /// concentrated criterion drops, which is what makes it an exact criterion
    /// for the smoother's own λ selection. That constant depends on (n, order,
    /// knots), so it does NOT cancel when comparing different fits — treat this
    /// as a within-fit quantity and prefer held-out predictive metrics for
    /// cross-model comparison.
    pub reml_cost: f64,
    /// Fully normalized weighted Gaussian log-likelihood at the fitted mean and
    /// profiled scale, on the conditional-AIC ranking scale.
    pub log_likelihood: f64,
    /// Gaussian deviance — the weighted residual sum of squares.
    pub deviance: f64,
    /// REML-profiled Gaussian scale: the innovations quadratic (data residual
    /// energy plus roughness energy at the posterior mode) over `n − order`,
    /// the `order` diffuse null-space directions the restricted likelihood
    /// integrates out.
    pub sigma2: f64,
    /// Number of pooled knots (the smoother's natural coefficient count).
    pub n_knots: usize,
}

/// Reconstruct the canonical fitted quantities for a spline-scan model, or
/// `Ok(None)` for a dense model that should follow the standard `fit_result`
/// path (#1046).
pub fn scan_introspection(
    model: &FittedModel,
) -> Result<Option<ScanIntrospection>, FittedModelError> {
    let Some((feature_column, fit)) = model.saved_spline_scan()? else {
        return Ok(None);
    };
    Ok(Some(ScanIntrospection {
        feature_column: feature_column.to_string(),
        training_sample_size: fit.training_sample_size(),
        edf: fit.edf(),
        lambda: fit.lambda(),
        reml_cost: -fit.restricted_loglik,
        log_likelihood: fit.log_likelihood,
        deviance: fit.deviance(),
        sigma2: fit.sigma2,
        n_knots: fit.knots.len(),
    }))
}

/// Display label for the single smooth a scan model carries, e.g. `s(x)`.
pub fn scan_smooth_label(scan: &ScanIntrospection) -> String {
    format!("s({})", scan.feature_column)
}

/// A scan fit keeps no response vector, so its intercept-only deviance is gone.
const SCAN_RECORDS_NO_NULL_DEVIANCE: &str =
    "the O(n) spline-scan route records no intercept-only deviance";

/// Build the canonical FFI summary payload for a scan-routed model (#1046):
/// scalar fitted quantities plus a one-row smooth table keyed on EDF. The
/// parametric coefficient block is empty (the smoother absorbs the polynomial
/// null space) and no dense covariance is emitted — keeping `summary()` O(1) in
/// `n` regardless of how many knots the smoother spans.
fn scan_summary_payload(
    model: &FittedModel,
    scan: &ScanIntrospection,
) -> Result<SummaryPayload, EstimationError> {
    let smooth_terms = vec![SummarySmoothTermRow {
        name: scan_smooth_label(scan),
        predictor: None,
        edf: scan.edf,
        ref_df: scan.edf,
        // The rank-truncated Wald smooth test needs the joint coefficient
        // covariance, which the O(n) smoother does not retain; report EDF only,
        // as `summary.gam` does for terms whose Wald test is unavailable.
        chi_sq: None,
        p_value: None,
        lambdas: vec![scan.lambda],
        edf_rank_bound: None,
        p_value_unavailable: None,
    }];
    Ok(SummaryPayload {
        formula: model.payload().formula.clone(),
        family_name: model.display_family_name(),
        link: model.likelihood().link.name().to_string(),
        model_class: prediction_model_class_label(model),
        group_metadata: model.payload().group_metadata.clone(),
        deployment_extensions: model.payload().deployment_extensions.clone(),
        // Read from the payload rather than hardcoded empty (#2774). The O(n)
        // scan route returns before the fit-time adequacy seam, so today this
        // is empty — but "empty because the fit recorded none" and "empty
        // because this constructor forgot" are different states, and only the
        // first one keeps saying the truth if the scan route ever records a
        // row.
        basis_checks: summary_basis_checks(model),
        deviance: scan.deviance,
        null_deviance: None,
        deviance_explained: None,
        deviance_explained_unavailable: Some(SCAN_RECORDS_NO_NULL_DEVIANCE),
        adjusted_r_squared: None,
        scale: Some(scan.sigma2),
        log_likelihood: Some(scan.log_likelihood),
        n_obs: Some(scan.training_sample_size),
        // The O(n) scan route carries its row count but not the identity of the
        // rows, so it establishes no provenance rather than a partial one.
        response_fingerprint: None,
        // The scan does not compute the penalized-Hessian null-space logdet the TK
        // normalizer needs, so it has no comparable criterion: the raw cost is
        // published as `raw_reml_score` only. `evidence()` ranks on conditional
        // AIC and stays well-defined.
        reml_score: None,
        raw_reml_score: Some(scan.reml_cost),
        reml_score_unavailable: Some(
            gam_solve::estimate::NO_COMPARABLE_CRITERION_WITHOUT_NULL_SPACE,
        ),
        null_space_logdet: None,
        null_dim: None,
        edf_total: Some(scan.edf),
        edf_rank_bound: Vec::new(),
        information_criteria: scan_information_criteria(scan)?,
        lambdas: vec![scan.lambda],
        coefficients: Vec::new(),
        parametric_statistic: None,
        parametric_terms: Vec::new(),
        parametric_terms_unavailable: None,
        smooth_terms,
        smooth_terms_unavailable: None,
        covariance_kind: None,
        covariance_n: None,
        covariance_flat: None,
        coefficient_se_source: None,
        // Scan-routed (O(n) 1D spline) models carry no `curv(...)` curvature
        // smooths, so there are no curvature estimands to report.
        curvature_estimands: Vec::new(),
        // The O(n) smoother solves no inner P-IRLS and no outer stationarity
        // equation, so there is no termination to certify. Reporting a
        // fabricated "certified" block here would be the exact confusion
        // #2411 exists to remove.
        convergence: None,
        notes: summary_notes(model),
    })
}

/// Project the fit's sealed convergence evidence onto the summary surface
/// (#2411).
///
/// Strictly a read: every value comes from the `FitConvergenceEvidence` the
/// fitted result already owns — the same object the mint gate consulted and
/// the same one `Deserialize` revalidates on load. Recomputing any of it here
/// would create a second source of truth that could drift from the verdict
/// that allowed the fit to exist.
fn summary_convergence(fit: &gam_solve::estimate::UnifiedFitResult) -> SummaryConvergence {
    use gam_solve::rho_optimizer::OuterStationarityCertificate;

    let evidence = fit.convergence_evidence();
    let certificate = evidence.outer_certificate();
    let outer = certificate.map(|certificate| SummaryOuterCertificate {
        // The residual means a different thing in each arm, so the kind
        // travels with the numbers rather than being inferred from them.
        kind: match &certificate.stationarity {
            OuterStationarityCertificate::AnalyticGradient { .. } => "analytic_gradient",
            OuterStationarityCertificate::FixedPoint { .. } => "fixed_point",
            OuterStationarityCertificate::AsymptoteRail { .. } => "asymptote_rail",
        }
        .to_string(),
        gradient_norm: certificate.stationarity.raw_norm(),
        projected_gradient_norm: certificate.stationarity.projected_norm(),
        stationarity_bound: certificate.stationarity.bound(),
        hessian_psd: certificate.hessian_psd(),
        lambdas_railed: certificate.lambdas_railed.clone(),
    });
    SummaryConvergence {
        // No outer coordinate was optimized in the `Fixed` arm, so there is no
        // outer equation that could fail: the converged inner mode is the
        // complete proof, and the fit's existence already attests to it.
        certified: certificate.is_none_or(|certificate| certificate.certifies()),
        inner_status: evidence.inner_status().label().to_string(),
        outer_iterations: evidence.outer_iterations(),
        inner_iterations: fit.inner_cycles,
        outer_cost_evals: fit.outer_cost_evals,
        inner_pirls_solves: fit.inner_pirls_solves,
        outer,
        estimator: SummaryEstimator::of(fit),
    }
}

/// The #2774 basis-adequacy rows a fitted model carries, mapped onto the FFI
/// summary shape. A pure read of persisted fit-time evidence — no refit, no
/// recomputation, and no fabrication when the fit recorded none.
fn summary_basis_checks(model: &FittedModel) -> Vec<SummaryBasisCheckRow> {
    model
        .payload()
        .basis_adequacy
        .iter()
        .map(|row| SummaryBasisCheckRow {
            name: row.name.clone(),
            term_idx: row.term_idx,
            basis_dim: row.basis_dim,
            nullspace_dim: row.nullspace_dim,
            edf: row.edf,
            enrichment_dim: row.enrichment_dim,
            enrichment_rank: row.enrichment_rank,
            statistic: row.statistic,
            p_value: row.p_value,
            provenance: row.provenance.label(),
        })
        .collect()
}

/// Why an O(n) spline-scan model reports no corrected AIC.
pub const NO_CORRECTED_AIC_ON_SPLINE_SCAN: &str =
    "the O(n) spline-scan smoother retains no coefficient-space weighted Gram or \
     smoothing-parameter covariance correction, so the Wood-Pya-Safken corrected AIC \
     is not formed; refit the smooth with double_penalty=true to compare it";

/// Why a fit at the exact zero-dispersion boundary reports no AIC at all.
pub const NO_AIC_AT_EXACT_FIT: &str =
    "the fit interpolates the response exactly (zero dispersion), so it has no \
     normalized log-likelihood and no AIC";

/// Why a fit that retained no inference record reports no AIC: both criteria
/// charge the conditional EDF `tr(F)`, which only that record carries.
pub const NO_AIC_WITHOUT_A_RETAINED_EDF: &str =
    "the fit retained no inference record, so it has no conditional EDF for the AIC \
     to charge";

/// The information criteria a model summary publishes (#946, slop G2).
///
/// Both AICs are formed by the single owner
/// [`gam_solve::inference::information_criteria`]; this is only their summary
/// shape. `aic_corrected` is the criterion `compare_models` ranks on.
#[derive(Clone, Debug, Serialize)]
pub struct SummaryInformationCriteria {
    /// `−2ℓ + 2·(edf_total + scale_dof)`: AIC conditional on `λ̂`.
    pub aic_conditional: Option<f64>,
    /// Wood–Pya–Säfken EDF `τ = tr(F) + tr(X'WX·C)/s`, which adds the
    /// complexity the REML/LAML smoothing-parameter uncertainty spends.
    pub edf_corrected: Option<f64>,
    /// `−2ℓ + 2·(edf_corrected + scale_dof)`: the smoothing-corrected AIC.
    pub aic_corrected: Option<f64>,
    /// Estimated dispersion parameters counted in both AICs.
    pub scale_dof: Option<f64>,
    /// Why `aic_corrected` is `null`. Present iff it is.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aic_corrected_unavailable: Option<&'static str>,
}

impl SummaryInformationCriteria {
    fn unavailable(reason: &'static str) -> Self {
        Self {
            aic_conditional: None,
            edf_corrected: None,
            aic_corrected: None,
            scale_dof: None,
            aic_corrected_unavailable: Some(reason),
        }
    }

    /// `missing_correction` names why the correction was never attempted; a
    /// dense fit passes `None` and the typed reason the EDF carries is used.
    fn from_criteria(
        criteria: gam_solve::inference::information_criteria::InformationCriteria,
        missing_correction: Option<&'static str>,
    ) -> Result<Self, EstimationError> {
        let aic_corrected_unavailable = match criteria.aic_corrected {
            Some(_) => None,
            None => Some(
                missing_correction
                    .or(criteria.edf.unavailable_reason.map(|reason| reason.describe()))
                    .ok_or_else(|| {
                        EstimationError::FitResultInvariantViolated(
                            "corrected AIC is absent without a recorded reason".to_string(),
                        )
                    })?,
            ),
        };
        Ok(Self {
            aic_conditional: Some(criteria.aic_conditional),
            edf_corrected: criteria.edf.corrected,
            aic_corrected: criteria.aic_corrected,
            scale_dof: Some(criteria.scale_dof),
            aic_corrected_unavailable,
        })
    }
}

/// Why a fit with no single response family (a location-scale or other
/// multi-block fit) reports no AIC.
pub const NO_AIC_WITHOUT_A_SCALAR_FAMILY: &str =
    "the fit models its response through several linear predictors and has no single \
     response family or scalar dispersion, which both AICs and their scale degrees of \
     freedom are defined from";

fn summary_information_criteria(
    fit: &UnifiedFitResult,
) -> Result<SummaryInformationCriteria, EstimationError> {
    if fit.likelihood_family.is_none() {
        return Ok(SummaryInformationCriteria::unavailable(
            NO_AIC_WITHOUT_A_SCALAR_FAMILY,
        ));
    }
    let Some(log_likelihood) = fit.reported_log_likelihood() else {
        return Ok(SummaryInformationCriteria::unavailable(NO_AIC_AT_EXACT_FIT));
    };
    if fit.edf_total().is_none() {
        return Ok(SummaryInformationCriteria::unavailable(NO_AIC_WITHOUT_A_RETAINED_EDF));
    }
    let criteria =
        gam_solve::inference::information_criteria::information_criteria(fit, log_likelihood)?;
    SummaryInformationCriteria::from_criteria(criteria, None)
}

/// The scan fits a Gaussian identity smooth with a profiled σ̂², so it spends
/// one scale degree of freedom beside its EDF; it retains nothing the
/// corrected EDF is formed from.
fn scan_information_criteria(
    scan: &ScanIntrospection,
) -> Result<SummaryInformationCriteria, EstimationError> {
    use gam_solve::inference::information_criteria::{
        CorrectedEdf, information_criteria_from_parts,
    };
    let edf = CorrectedEdf {
        conditional: scan.edf,
        corrected: None,
        unavailable_reason: None,
    };
    let criteria = information_criteria_from_parts(scan.log_likelihood, edf, 1.0)?;
    SummaryInformationCriteria::from_criteria(criteria, Some(NO_CORRECTED_AIC_ON_SPLINE_SCAN))
}

/// The summary payload of a saved model: its scalar fitted quantities, the
/// coefficient table and covariance, the per-smooth significance table, the
/// curvature and basis-adequacy rows the fit recorded, and the fit's own
/// convergence certificate. A spline-scan model reports what the O(n) smoother
/// retained.
///
/// The error keeps the category of the step that refused: a saved payload this
/// binary cannot read is a [`FittedModelError`] (a data refusal), a dispersion
/// or criterion the engine cannot form is the engine's own [`EstimationError`],
/// and a fit whose recorded evidence contradicts itself is a fit-result
/// invariant. Front ends classify the failure from that category (gam#4471).
pub fn saved_model_summary(model: &FittedModel) -> Result<SummaryPayload, EstimationError> {
    if let Some(scan) = scan_introspection(model)? {
        return scan_summary_payload(model, &scan);
    }
    let fit = fit_result_from_saved_model_for_prediction(model)
        .map_err(|reason| FittedModelError::MissingField { reason })?;
    let tables = summary_term_tables(model, &fit);
    let (parametric_terms, parametric_terms_unavailable) = match tables.parametric {
        Ok(rows) => (rows, None),
        Err(reason) => (Vec::new(), Some(reason)),
    };
    let (smooth_terms, smooth_terms_unavailable) = match tables.smooth {
        Ok(rows) => (rows, None),
        Err(reason) => (Vec::new(), Some(reason)),
    };
    let scale_is_estimated = fit.likelihood_scale.wald_scale_is_estimated();
    let log_likelihood = fit.reported_log_likelihood();
    let fit_to_null = deviance_explained(&fit, model);
    // Definition-consistent coefficient uncertainty (#2296): the SE column,
    // the exported covariance matrix, and their labels all come from ONE
    // covariance definition. Independently selected `corrected.or(conditional)`
    // fields could pair corrected SEs with a conditional matrix (or vice
    // versa) on fits that persist only one half of a definition.
    let display_uncertainty = fit.display_coefficient_uncertainty();
    let standard_errors = display_uncertainty
        .as_ref()
        .map(|view| &view.standard_errors);
    let covariance = display_uncertainty.as_ref().and_then(|view| {
        view.covariance
            .map(|cov| (view.definition.as_str().to_string(), cov))
    });
    let coefficients = fit
        .beta
        .iter()
        .enumerate()
        .map(|(index, estimate)| SummaryCoefficientRow {
            index,
            estimate: *estimate,
            std_error: standard_errors.and_then(|values| values.get(index).copied()),
        })
        .collect();
    // A fit with no criterion normalizes to no criterion: the Tierney-Kadane
    // term is a correction TO a score, not a score, so applying it to a stand-in
    // would manufacture exactly the comparable number this fit cannot have.
    let raw_reml_score = fit.reml_score();
    let reml_score = fit.comparable_reml_score().map_err(|err| {
        EstimationError::FitResultInvariantViolated(format!(
            "failed to compute comparable REML score: {err}"
        ))
    })?;
    // A custom family, and a family whose scale contract has no scalar
    // response dispersion (Royston-Parmar), report no scale; every other
    // family resolves one or the summary refuses.
    let scale = fit.scalar_dispersion_phi()?;
    let information_criteria = summary_information_criteria(&fit)?;
    Ok(SummaryPayload {
        formula: model.payload().formula.clone(),
        family_name: model.display_family_name(),
        link: model.likelihood().link.name().to_string(),
        model_class: prediction_model_class_label(model),
        group_metadata: model.payload().group_metadata.clone(),
        deployment_extensions: model.payload().deployment_extensions.clone(),
        deviance: fit.deviance,
        null_deviance: fit.artifacts.null_deviance,
        deviance_explained: fit_to_null.as_ref().ok().map(|fit| fit.deviance_explained),
        adjusted_r_squared: fit_to_null.as_ref().ok().and_then(|fit| fit.adjusted_r_squared),
        deviance_explained_unavailable: fit_to_null.err(),
        scale,
        // Declined at the same boundary and for the same reason as the
        // criterion: with `φ̂ = 0` there is no normalized density, and the
        // stored `0.0` is the `UserProvided` tag saying so. Emitting it as a
        // number lets `compare_models` rank an exact fit on `−2·0 + 2·edf`.
        log_likelihood,
        n_obs: Some(fit.training_sample_size()),
        response_fingerprint: fit.training_response_fingerprint(),
        reml_score,
        raw_reml_score,
        reml_score_unavailable: match (raw_reml_score, reml_score) {
            (None, _) => Some(gam_solve::estimate::NO_CRITERION_AT_EXACT_FIT),
            (Some(_), None) => Some(gam_solve::estimate::NO_COMPARABLE_CRITERION_WITHOUT_NULL_SPACE),
            (Some(_), Some(_)) => None,
        },
        null_space_logdet: fit.artifacts.null_space_logdet,
        null_dim: fit.artifacts.null_space_dim.map(|dim| dim as f64),
        edf_total: fit.edf_total(),
        edf_rank_bound: fit.edf_rank_bound().to_vec(),
        information_criteria,
        lambdas: fit.lambdas.to_vec(),
        coefficients,
        parametric_statistic: Some(if scale_is_estimated { "t" } else { "z" }),
        parametric_terms,
        parametric_terms_unavailable,
        smooth_terms,
        smooth_terms_unavailable,
        curvature_estimands: summary_curvature_estimands(model),
        basis_checks: summary_basis_checks(model),
        covariance_kind: covariance.as_ref().map(|(kind, _)| kind.clone()),
        covariance_n: covariance.as_ref().map(|(_, cov)| cov.nrows()),
        covariance_flat: covariance.map(|(_, cov)| cov.iter().copied().collect()),
        coefficient_se_source: display_uncertainty.map(|view| view.definition.as_str().to_string()),
        convergence: Some(summary_convergence(&fit)),
        notes: summary_notes(model),
    })
}

/// How much of the intercept-only deviance the fit explains.
struct FitToNull {
    deviance_explained: f64,
    adjusted_r_squared: Option<f64>,
}

/// `1 − D/D₀`, the proportion of the intercept-only deviance `D₀` the fit
/// removes, and for a Gaussian response the adjusted `R²`
/// `1 − (D/(n − edf)) / (D₀/(n − 1))`.
///
/// Neither is clamped: a penalized fit can sit above the intercept-only
/// deviance, and a negative proportion is the true statement that it does.
fn deviance_explained(fit: &UnifiedFitResult, model: &FittedModel) -> Result<FitToNull, &'static str> {
    let null_deviance = fit.artifacts.null_deviance.ok_or(
        "the fit recorded no intercept-only deviance: it has no single intercept, carries an \
         offset, or was saved before the null deviance was recorded",
    )?;
    if !(null_deviance > 0.0) {
        return Err("the intercept-only deviance is zero: the response is constant");
    }
    let adjusted_r_squared = (model.likelihood().response == gam_problem::ResponseFamily::Gaussian)
        .then(|| {
            let n = fit.training_sample_size() as f64;
            fit.wald_residual_degrees_of_freedom()
                .filter(|_| n > 1.0)
                .map(|residual_df| 1.0 - (fit.deviance / residual_df) / (null_deviance / (n - 1.0)))
        })
        .flatten();
    Ok(FitToNull {
        deviance_explained: 1.0 - fit.deviance / null_deviance,
        adjusted_r_squared,
    })
}

/// One row of the parametric-coefficient table: an intercept or linear-term
/// coefficient with its test statistic, referred to the distribution
/// `SummaryPayload::parametric_statistic` names. The statistic is the Wald
/// ratio for an unpenalized coefficient and the signed root of the
/// variance-component score statistic for a ridged linear term (#3573); both
/// carry that one law under the null.
#[derive(Serialize)]
pub struct SummaryParametricTermRow {
    pub name: String,
    /// The predictor the coefficient belongs to on a multi-formula fit, as on
    /// [`SummarySmoothTermRow::predictor`]; absent on a single-predictor fit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub predictor: Option<&'static str>,
    pub estimate: f64,
    pub std_error: Option<f64>,
    pub statistic: Option<f64>,
    pub p_value: Option<f64>,
    /// `"wald"` or `"variance_component_score"`; see
    /// [`gam_solve::estimate::ParametricTest`].
    pub test: &'static str,
    /// Why `p_value` is absent for a ridged linear term, serialized as its
    /// label; see [`gam_solve::estimate::ParametricPValueUnavailable`].
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_parametric_pvalue_unavailable"
    )]
    pub p_value_unavailable: Option<ParametricPValueUnavailable>,
}

fn serialize_parametric_pvalue_unavailable<S: serde::Serializer>(
    reason: &Option<ParametricPValueUnavailable>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match reason {
        Some(reason) => serializer.serialize_str(reason.label()),
        None => serializer.serialize_none(),
    }
}

/// The comparison candidate a saved model's summary defines, or the summary's
/// own reason it has no corrected AIC to rank on.
fn comparison_candidate(
    name: String,
    summary: SummaryPayload,
) -> Result<gam_solve::evidence::ComparisonCandidate, String> {
    let criteria = summary.information_criteria;
    let (Some(aic_corrected), Some(edf_corrected), Some(aic_conditional)) = (
        criteria.aic_corrected,
        criteria.edf_corrected,
        criteria.aic_conditional,
    ) else {
        let reason = criteria
            .aic_corrected_unavailable
            .unwrap_or("its summary publishes no corrected AIC");
        return Err(format!(
            "compare_models: model '{name}' cannot be ranked on aic_corrected: {reason}"
        ));
    };
    let edf_conditional = summary
        .edf_total
        .ok_or_else(|| format!("compare_models: model '{name}' publishes no edf_total"))?;
    let n_obs = summary
        .n_obs
        .ok_or_else(|| format!("compare_models: model '{name}' publishes no n_obs"))?;
    Ok(gam_solve::evidence::ComparisonCandidate {
        name,
        family: summary.family_name,
        n_obs,
        response_fingerprint: summary.response_fingerprint,
        null_deviance: summary.null_deviance,
        aic_corrected,
        aic_conditional,
        edf_corrected,
        edf_conditional,
        reml_score: summary.reml_score,
    })
}

/// Rank saved models on their smoothing-corrected AIC. The one comparison
/// every front door (`gam compare`, `gamfit.compare_models`) serializes.
pub fn compare_saved_models(
    models: &[(String, &FittedModel)],
) -> Result<gam_solve::evidence::ModelComparison, String> {
    let candidates = models
        .iter()
        .map(|(name, model)| {
            let summary = saved_model_summary(model).map_err(|err| err.to_string())?;
            comparison_candidate(name.clone(), summary)
        })
        .collect::<Result<Vec<_>, String>>()?;
    gam_solve::evidence::compare_models(candidates)
}

/// Akaike evidence ratio of model `a` over model `b` on the corrected AIC,
/// `exp(½·(AIC_c(b) − AIC_c(a)))`: the pairwise form of
/// [`compare_saved_models`].
///
/// The exponential is rounded by IEEE arithmetic: a ratio above `f64::MAX`
/// (log gap past ~709.78) is `+inf` and one below the smallest subnormal is
/// `0`, which are the correctly rounded values of the true ratio. The
/// `compare_models` table instead reports such a ratio as absent because its
/// JSON transport cannot carry `inf`.
pub fn saved_models_evidence_ratio(a: &FittedModel, b: &FittedModel) -> Result<f64, String> {
    let a = saved_model_summary(a).map_err(|err| err.to_string())?;
    let b = saved_model_summary(b).map_err(|err| err.to_string())?;
    let a = comparison_candidate("a".to_string(), a)?;
    let b = comparison_candidate("b".to_string(), b)?;
    Ok(gam_solve::evidence::log_evidence_ratio(&a, &b)?.exp())
}

#[derive(Serialize)]
pub struct SummaryCoefficientRow {
    pub index: usize,
    pub estimate: f64,
    pub std_error: Option<f64>,
}

/// Per-smooth significance row for the FFI summary — the canonical mgcv
/// `summary.gam` smooth-term table (`edf`, reference d.f., test statistic, and
/// p-value). Random-effect blocks carry the score test of their variance
/// component `σ²_b = 0` scored against its exact finite-sample null law (the
/// boundary null is not a Wald χ²; see
/// `gam_terms::inference::random_effect_test`), with `ref_df` its effective
/// d.f.; penalized smooth terms carry the
/// variance-component score test's `chi_sq` / `p_value`. The shape mirrors the
/// CLI's `SmoothTermSummary`.
///
/// This `p_value` is the score test at the fitted smoothing parameters. The summary table is
/// built from a saved model without the training rows, so it cannot run the
/// per-term constrained refits the second-order test needs. The
/// **second-order-accurate, Bartlett-corrected likelihood-ratio** p-value is
/// computed on demand by `smooth_term_lr_inference_json` (Python
/// `Model.smooth_significance(data)`), which auto-applies the exact Lawley
/// factor whenever the family carries closed-form cumulant jets (#939/#1063).
#[derive(Serialize)]
pub struct SummarySmoothTermRow {
    pub name: String,
    /// The predictor the smooth belongs to on a multi-formula fit: `"marginal"`
    /// or `"slope"` for a Bernoulli marginal-slope model, whose two formulas can
    /// name the same smooth (#2997). Absent on a single-predictor fit.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub predictor: Option<&'static str>,
    pub edf: f64,
    pub ref_df: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chi_sq: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p_value: Option<f64>,
    /// The fitted smoothing parameters of the penalty blocks this term owns.
    pub lambdas: Vec<f64>,
    /// Why this term's `edf` is published unclamped: a penalty block it spends
    /// is not rank-bound certified (#2901).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub edf_rank_bound: Option<String>,
    /// Why `p_value` is absent when the term has no valid reference law
    /// (`"shape_constrained"`, `"unpenalized_direction"`, ...), or why a
    /// random-effect block's variance-component test could not be scored
    /// (`"random_effect_*"`), serialized as its label; see
    /// [`gam_solve::estimate::SmoothPValueUnavailable`].
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "serialize_smooth_pvalue_unavailable"
    )]
    pub p_value_unavailable: Option<SmoothPValueUnavailable>,
}

fn serialize_smooth_pvalue_unavailable<S: serde::Serializer>(
    reason: &Option<SmoothPValueUnavailable>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match reason {
        Some(reason) => serializer.serialize_str(reason.label()),
        None => serializer.serialize_none(),
    }
}

/// The fitted curvature estimate for one `curv(...)` constant-curvature smooth
/// (#944). κ̂ is read directly off the resolved (fitted) basis spec — the
/// outer optimiser's argmin of the profiled criterion over κ — so it is an
/// estimate the fit ALREADY produced and is surfaced with zero refit. The
/// profile-CI and the interior κ = 0 flatness LR test require re-profiling
/// `V_p(κ)` against the original data and are produced on demand by the
/// `curvature_inference_json` entry (which the data-carrying caller invokes).
#[derive(Serialize)]
pub struct SummaryCurvatureRow {
    /// `curv(...)` term name.
    pub name: String,
    /// Smooth-term index of the constant-curvature term.
    pub term_idx: usize,
    /// Fitted signed sectional curvature κ̂.
    pub kappa_hat: f64,
    /// Sign-of-κ̂ geometry tag: `"spherical"` (κ̂>0), `"flat"` (κ̂=0), or
    /// `"hyperbolic"` (κ̂<0). A point estimate only — the level-α verdict comes
    /// from the profile-CI endpoints via `curvature_inference_json`.
    pub geometry: &'static str,
}


/// One smooth term's #2774 basis-adequacy row for the FFI summary.
///
/// Measured AT FIT TIME and persisted with the model, because the residual
/// lack-of-fit score needs the converged IRLS row state (weights, working
/// response, linear predictor) and a saved model carries none of it. A caller
/// holding the training rows can recompute the whole table — including on a
/// model saved before this existed — via `basis_adequacy_json` (Python
/// `Model.basis_check(data)`), which refits at the frozen spec first.
///
/// `p_value` is present exactly when `provenance == "radial_enrichment"`; every
/// other provenance value NAMES the evidence that was missing, so "adequate"
/// and "not measured" are never confusable.
#[derive(Serialize)]
pub struct SummaryBasisCheckRow {
    pub name: String,
    pub term_idx: usize,
    /// Realized coefficient width `k'` of the term.
    pub basis_dim: usize,
    /// Dimension of the term's JOINT penalty null space — the directions no
    /// penalty on it touches — so `basis_dim − nullspace_dim` is the penalizable
    /// capacity. `0` for every double-penalized smooth, the radial family
    /// included: a Duchon term carries an RKHS curvature Gram AND a
    /// complementary trend ridge on its polynomial block, so nothing in it is
    /// completely unshrunk. That block is only WEAKLY penalized, though, so it
    /// carries most of the term's EDF and makes an EDF-vs-`basis_dim` reading
    /// look saturated on a fit whose problem is its basis's SPAN (#2774).
    pub nullspace_dim: usize,
    /// The term's effective degrees of freedom, carried BESIDE `basis_dim` and
    /// `nullspace_dim` because the three only mean anything together. The
    /// penalized occupancy is `edf − nullspace_dim` out of a capacity of
    /// `basis_dim − nullspace_dim`; the natural summary-table reading of `edf`
    /// against `basis_dim` counts the always-full null space as evidence of
    /// saturation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub edf: Option<f64>,
    /// Width of the higher-resolution alternative the residuals were tested
    /// against.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enrichment_dim: Option<usize>,
    /// Estimable alternative directions after the fitted design was projected
    /// out — the test's reference d.f., and a direct measure of how much NEW
    /// resolution the alternative carried.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enrichment_rank: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub statistic: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p_value: Option<f64>,
    pub provenance: &'static str,
}

#[derive(Serialize)]
pub struct SummaryPayload {
    pub formula: String,
    pub family_name: String,
    /// The link function's name, e.g. `"identity"`, `"logit"`.
    pub link: String,
    pub model_class: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group_metadata: Option<GroupMetadata>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub deployment_extensions: Vec<SavedDeploymentExtension>,
    pub deviance: f64,
    /// Deviance of the intercept-only model on the training data, recorded at
    /// fit time. `None` for a fit with no single intercept, with an offset, or
    /// saved before it was recorded.
    pub null_deviance: Option<f64>,
    /// `1 − deviance/null_deviance`, unclamped.
    pub deviance_explained: Option<f64>,
    /// `1 − (D/(n − edf)) / (D₀/(n − 1))` for a Gaussian response; `None` for
    /// every other family.
    pub adjusted_r_squared: Option<f64>,
    /// Why `deviance_explained` is `None`. Present iff it is.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deviance_explained_unavailable: Option<&'static str>,
    /// Estimated scale (dispersion) `φ̂` of the response distribution, the
    /// same value the log-likelihood and every standard error are evaluated
    /// at. Families with a known scale report it (`1` for Poisson, binomial);
    /// a Gaussian REML fit reports the residual-d.f. estimator
    /// `φ̂ = Σ wᵢ(yᵢ − μ̂ᵢ)² / (n − edf)`, with `n` the positive-weight rows and
    /// `edf = p − Σ_k tr(λ_k H⁻¹ S_k)` (the `edf_total` field); a spline-scan fit reports the smoother's
    /// REML-profiled `σ̂²`. `None` exactly when the scale contract has no scalar
    /// response dispersion: a custom-family fit, or Royston-Parmar survival.
    pub scale: Option<f64>,
    /// Reported log-likelihood at the converged mode. Carried so
    /// `compare_models` can form the Occam-penalised conditional AIC it ranks on
    /// (issue #1362). `None` means the fit has no normalized likelihood at the
    /// exact zero-dispersion boundary; it never means "not recorded".
    #[serde(skip_serializing_if = "Option::is_none")]
    pub log_likelihood: Option<f64>,
    /// Number of original rows the fit was trained on. Carried so `compare_models`
    /// can REFUSE to rank fits made on different-sized (hence different) data:
    /// `−2·loglik` / REML evidence grow with `n`, so a score gap between two fits
    /// with different `n` is not a Bayes factor (#1384 sibling — the same
    /// fail-loud contract as the family guard). Model summaries source it only
    /// from their required persisted training-sample-size authority; `None` is
    /// reserved for non-model summary kinds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_obs: Option<usize>,
    /// Value identity of the rows the fit was trained on — the response and the
    /// prior weights, by value
    /// (`gam_solve::model_types::training_response_fingerprint`, #4556 P3).
    ///
    /// `compare_models` refuses two candidates whose fingerprints disagree: an
    /// AIC gap is an evidence ratio only between two fits of ONE experiment, and
    /// equal `n_obs` is necessary for that and does not establish it. `None`
    /// means this summary's fit established none — a model saved before the
    /// field existed, a route whose response is not a `(response, weights)`
    /// pair, or a summary kind with no fit — and a comparison then falls back to
    /// the necessary conditions it can test, which it says in its refusal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_fingerprint: Option<u64>,
    /// Cross-model comparable criterion: `raw_reml_score` plus the rank-aware
    /// Tierney-Kadane normalizer over the penalty null space.
    ///
    /// `null` in two cases, each named by `reml_score_unavailable`, and no
    /// surface substitutes a number for it:
    /// - the fit has **no** criterion at all (`raw_reml_score` is `null` too),
    ///   which is a different statement from "not recorded": an
    ///   exactly-interpolating Gaussian fit has `φ̂ = 0`, so its restricted
    ///   likelihood is unbounded and every score derived from it is undefined
    ///   (#2595);
    /// - the fit has a raw criterion but no penalty null-space metadata, so the
    ///   normalizer cannot be formed and no score comparable across fits exists
    ///   (#2627).
    pub reml_score: Option<f64>,
    /// The outer optimizer's own criterion value, un-normalized. `null` exactly
    /// when the fit has no criterion at all.
    pub raw_reml_score: Option<f64>,
    /// Why `reml_score` is `null`. Present iff `reml_score` is `null`, so a
    /// reader never sees an absence without its reason.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reml_score_unavailable: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub null_space_logdet: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub null_dim: Option<f64>,
    pub edf_total: Option<f64>,
    /// Each penalty block's rank-bound status beside the EDF fields (#2901). An
    /// `Uncertified` or `NotAssessed` block's trace and EDF are published unclamped,
    /// and so is `edf_total` when any block is not certified. Empty when the fit
    /// recorded none.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub edf_rank_bound: Vec<gam_solve::estimate::EdfRankBound>,
    /// Conditional and smoothing-corrected AIC, flattened into the summary.
    #[serde(flatten)]
    pub information_criteria: SummaryInformationCriteria,
    pub lambdas: Vec<f64>,
    pub coefficients: Vec<SummaryCoefficientRow>,
    /// The reference of `parametric_terms`: `"t"` (Student-t on the residual
    /// degrees of freedom) when the scale is estimated, `"z"` when it is known.
    pub parametric_statistic: Option<&'static str>,
    /// Intercept and linear-term coefficients with their tests: the Wald ratio
    /// for an unpenalized coefficient, the recorded variance-component score
    /// test for a ridged linear term (gam#3573).
    pub parametric_terms: Vec<SummaryParametricTermRow>,
    /// Why `parametric_terms` could not be built; the same causes as
    /// `smooth_terms_unavailable` short of the smoothing-parameter layout.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parametric_terms_unavailable: Option<String>,
    /// Per-smooth significance table (mgcv-style). Empty when the model has no
    /// smooth/random-effect terms — and ONLY then without a reason: every other
    /// absence names itself in `smooth_terms_unavailable`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub smooth_terms: Vec<SummarySmoothTermRow>,
    /// Why `smooth_terms` could not be built: the model was saved without
    /// `resolved_termspec` / training feature ranges, the frozen spec failed
    /// validation, or the frozen-basis design replay failed. Present iff the
    /// table was omitted for one of those reasons, so an absence is never
    /// reported without its reason — the same contract as
    /// `reml_score_unavailable`. A replay failure used to be swallowed into an
    /// empty table indistinguishable from "no smooth terms", which is how a
    /// categorical main effect erased every co-fitted `s(x)` row (#2787).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub smooth_terms_unavailable: Option<String>,
    /// Fitted curvature estimates for any `curv(...)` constant-curvature smooths
    /// (#944). Empty when the model has no constant-curvature term. κ̂ is the
    /// estimate the fit already produced; the CI and flatness p-value are
    /// produced on demand by `curvature_inference_json`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub curvature_estimands: Vec<SummaryCurvatureRow>,
    /// Per-smooth basis-adequacy evidence (#2774): does the fit's residual still
    /// carry structure in each smooth's covariates that its realized basis
    /// cannot represent? Empty for a model saved before the check existed, or
    /// fitted through a route that retains no IRLS row state. The convergence
    /// certificate below covers the OPTIMIZER only — it makes no statement about
    /// the adequacy of the basis it converged on, and this table is where that
    /// separate question is answered.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub basis_checks: Vec<SummaryBasisCheckRow>,
    pub covariance_kind: Option<String>,
    pub covariance_n: Option<usize>,
    pub covariance_flat: Option<Vec<f64>>,
    /// Exact covariance definition behind the coefficient `std_error` column
    /// (#2296): `"conditional"` or `"smoothing-corrected"`, recorded from the
    /// definition-consistent pair the summary actually consumed. `None` when
    /// the fit carries no coefficient standard errors.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coefficient_se_source: Option<String>,
    /// The convergence certificate the fit itself carries (#2411). `None` only
    /// for routes that solve no optimizer whose termination could be certified
    /// (the O(n) spline scan).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub convergence: Option<SummaryConvergence>,
    /// The notes the fit recorded, advisories (`inference_notes`: the model
    /// differs from the literal request) first, then informational notes
    /// (`informational_notes`: defaults chosen on the user's behalf), then
    /// what is known about the intervals of a flexible link. Empty when there
    /// is nothing to say.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

/// The measured coverage of a flexible link's intervals, from the table under
/// `flexible(base)` in `docs/families-and-links.md`.
const FLEXIBLE_LINK_INTERVALS: &str = "The link of this fit is learned from the data, and its \
     intervals are less certain than stated in the tails. In simulations where the true link was \
     not the base link, 95% intervals covered the truth 71% to 88% of the time for a true linear \
     predictor beyond 1.5 in size, and 84% to 95% in between.";

/// Every note the fit recorded, advisories first, then what is known about its intervals.
fn summary_notes(model: &FittedModel) -> Vec<String> {
    let payload = model.payload();
    let learns_its_link =
        model.predict_model_class() == PredictModelClass::Standard && model.has_link_wiggle();
    payload
        .inference_notes
        .iter()
        .chain(&payload.informational_notes)
        .cloned()
        .chain(learns_its_link.then(|| FLEXIBLE_LINK_INTERVALS.to_string()))
        .collect()
}

/// How the optimization that produced this fit terminated.
///
/// Every field is read from the sealed `FitConvergenceEvidence` the fitted
/// result owns; nothing here is recomputed. That matters: the evidence object
/// is the same one the mint gate consulted and the same one `Deserialize`
/// revalidates on load, so this block cannot drift into disagreeing with the
/// verdict that allowed the fit to exist.
#[derive(Serialize)]
pub struct SummaryConvergence {
    /// The verdict the mint gate used. A returned fit always carries a
    /// certified evidence object, so this is `true` on any model that exists —
    /// it is reported so consumers can assert on it rather than infer it.
    pub certified: bool,
    /// Terminal status of the certified inner P-IRLS solve.
    pub inner_status: String,
    /// Outer iterations covered by the proof.
    pub outer_iterations: usize,
    /// Inner iterations of the final certified inner solve at the reported
    /// smoothing parameters (P-IRLS iterations, or blockwise cycles for a
    /// custom family).
    pub inner_iterations: usize,
    /// Outer criterion evaluations the whole fit executed: seeding, screening,
    /// every multistart candidate and the certified solve. `outer_iterations`
    /// counts only the iterations of the solve the certificate covers, so it
    /// understates the outer work of a fit that screened or restarted (#3951).
    /// Zero on routes that do not run the external smoothing-parameter
    /// optimizer.
    pub outer_cost_evals: usize,
    /// Full-data inner P-IRLS solves the whole fit performed (criterion
    /// evaluations that missed the inner-mode cache). This is the fit's cost in
    /// units of one penalized solve; zero on routes that do not run the
    /// external smoothing-parameter optimizer.
    pub inner_pirls_solves: usize,
    /// `None` when no smoothing coordinate was optimized: there is no outer
    /// stationarity equation to solve, which is a different statement from a
    /// projected gradient that happened to be zero.
    pub outer: Option<SummaryOuterCertificate>,
    /// Which objective the coefficients are the mode of, and why.
    pub estimator: SummaryEstimator,
}

/// The objective a fit optimized, named once in Rust so every surface — the
/// Python summary, the model repr and `gam summary` — prints the same words.
///
/// A fit whose estimator changed from the one requested (the separation rescue,
/// the custom-family arming lifecycle) carries the typed evidence that forced
/// the change; the reason is rendered from that evidence, never inferred from
/// the coefficients.
#[derive(Serialize)]
pub struct SummaryEstimator {
    /// `"penalized likelihood"` or `"penalized likelihood with Jeffreys prior"`.
    pub name: String,
    /// Why the Jeffreys prior is in the objective; `None` when it is not.
    pub reason: Option<String>,
    /// `name`, followed by the reason in parentheses when there is one.
    pub text: String,
}

impl SummaryEstimator {
    const PENALIZED_LIKELIHOOD: &'static str = "penalized likelihood";
    const WITH_JEFFREYS_PRIOR: &'static str = "penalized likelihood with Jeffreys prior";

    fn of(fit: &gam_solve::estimate::UnifiedFitResult) -> Self {
        let artifacts = &fit.artifacts;
        let reason = match &artifacts.jeffreys_arming_evidence {
            Some(evidence) => Some(evidence.reason()),
            None if artifacts.firth_bias_reduction => Some("requested by the caller".to_string()),
            None => None,
        };
        let name = if reason.is_some() {
            Self::WITH_JEFFREYS_PRIOR
        } else {
            Self::PENALIZED_LIKELIHOOD
        };
        let text = match &reason {
            Some(reason) => format!("{name} ({reason})"),
            None => name.to_string(),
        };
        Self {
            name: name.to_string(),
            reason,
            text,
        }
    }
}

/// The outer (smoothing-parameter) stationarity certificate.
///
/// `projected_gradient_norm` and `stationarity_bound` are in the same gauge, so
/// a consumer can check `projected_gradient_norm <= stationarity_bound`
/// directly, or impose a tolerance of their own without parsing a log.
#[derive(Serialize)]
pub struct SummaryOuterCertificate {
    /// Which stationarity equation was certified: `"analytic_gradient"`,
    /// `"fixed_point"`, or `"asymptote_rail"`. The residual means different
    /// things across the three, so the kind travels with the numbers.
    pub kind: String,
    /// Unprojected residual norm (gradient norm, fixed-point residual, or the
    /// interior projected gradient for an asymptote rail).
    pub gradient_norm: f64,
    /// Residual after projecting onto the feasible directions at the optimum.
    pub projected_gradient_norm: f64,
    /// Bound the projected residual had to clear.
    pub stationarity_bound: f64,
    /// Whether the final outer Hessian was positive semidefinite. `None` when
    /// the solver tracked no final Hessian.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hessian_psd: Option<bool>,
    /// Smoothing coordinates pinned at a box bound at the optimum.
    pub lambdas_railed: Vec<usize>,
}


/// The report card of a saved model: every quantity the model itself records,
/// and no data-dependent diagnostic. `model_path` is the label the card prints
/// for the model. `gam report` adds the diagnostics of the data it is given.
pub fn saved_model_report_input(
    model: &FittedModel,
    model_path: String,
) -> Result<ReportInput, String> {
    if let Some((feature_column, scan)) = model
        .saved_spline_scan()
        .map_err(|err| err.to_string())?
    {
        return Ok(spline_scan_report_input(
            model,
            model_path,
            feature_column,
            &scan,
        ));
    }
    if let Some((feature_columns, fit)) = model
        .saved_residual_cascade()
        .map_err(|err| err.to_string())?
    {
        return Ok(residual_cascade_report_input(
            model,
            model_path,
            feature_columns,
            &fit,
        ));
    }
    let fit = fit_result_from_saved_model_for_prediction(model)?;
    // Total EDF: shown on the summary card and used as the residual degrees
    // of freedom in the dispersion estimates behind the report residuals.
    let edf_total = fit.edf_total();
    // Definition-consistent SE column (#2296): corrected-preferred, but never
    // an unlabeled mix of covariance definitions.
    let display_uncertainty = fit.display_coefficient_uncertainty();
    let standard_errors = display_uncertainty
        .as_ref()
        .map(|view| &view.standard_errors);
    let coefficients = fit
        .beta
        .iter()
        .copied()
        .enumerate()
        .map(|(index, estimate)| CoefficientRow {
            index,
            estimate,
            std_error: standard_errors.and_then(|values| values.get(index).copied()),
        })
        .collect();
    let edf_blocks: Vec<EdfBlockRow> = match model.unified() {
        Some(unified) => unified
            .blocks
            .iter()
            .enumerate()
            .map(|(index, block)| EdfBlockRow {
                index,
                edf: block.edf,
                role: Some(block.role.name().to_string()),
            })
            .collect(),
        None => fit
            .edf_by_block()
            .iter()
            .copied()
            .enumerate()
            .map(|(index, edf)| EdfBlockRow {
                index,
                edf,
                role: None,
            })
            .collect(),
    };
    let mut notes = Vec::new();
    if let Some(unified) = model.unified() {
        if unified.blocks.len() > 1 {
            let role_labels: Vec<&str> =
                unified.blocks.iter().map(|block| block.role.name()).collect();
            notes.push(format!("Block roles: {}", role_labels.join(", ")));
        }
        notes.push(format!(
            "Outer iterations: {} (status: {})",
            unified.outer_iterations,
            unified.convergence_evidence().inner_status().label()
        ));
        notes.push(format!(
            "Log-likelihood: {:.4}, penalized objective: {}",
            unified.log_likelihood,
            crate::report::criterion_display(unified.penalized_objective())
        ));
    }
    let criterion_certificate = fit.artifacts.criterion_certificate.as_ref().map(|cert| {
        use gam_solve::model_types::OuterStationarityCertificate;
        let stationarity = match &cert.stationarity {
            OuterStationarityCertificate::AnalyticGradient {
                grad_norm,
                projected_grad_norm,
                bound,
                rung,
            } => CriterionStationarityRow::AnalyticGradient {
                grad_norm: *grad_norm,
                projected_grad_norm: *projected_grad_norm,
                bound: *bound,
                rung: (rung.label.clone(), rung.derived_standard),
            },
            OuterStationarityCertificate::FixedPoint {
                residual_inf_norm,
                projected_residual_inf_norm,
                bound,
                rung,
                covered_coordinates,
            } => CriterionStationarityRow::FixedPoint {
                residual_inf_norm: *residual_inf_norm,
                projected_residual_inf_norm: *projected_residual_inf_norm,
                bound: *bound,
                rung: (rung.label.clone(), rung.derived_standard),
                covered_coordinates: *covered_coordinates,
            },
            OuterStationarityCertificate::AsymptoteRail {
                interior_projected_grad_norm,
                bound,
                rung,
                rails,
            } => CriterionStationarityRow::AsymptoteRail {
                interior_projected_grad_norm: *interior_projected_grad_norm,
                bound: *bound,
                rung: (rung.label.clone(), rung.derived_standard),
                rails: rails
                    .iter()
                    .map(|rail| AsymptoteRailRow {
                        index: rail.index,
                        upper: rail.side
                            == gam_solve::rho_optimizer::asymptote_certificate::AsymptoteSide::Upper,
                        tail_constant: rail.tail_constant,
                        value_gap: rail.value_gap,
                        estimand_travel_bound: rail.estimand_travel_bound,
                    })
                    .collect(),
            },
        };
        CriterionCertificateRow {
            stationarity,
            hessian_psd: cert.hessian_psd(),
            lambdas_railed: cert.lambdas_railed.clone(),
            railed_facts: cert
                .railed_facts
                .iter()
                .map(|fact| (fact.index, fact.theta, fact.lower, fact.upper, fact.margin))
                .collect(),
            stationary: cert.is_stationary(),
            clean: cert.is_clean(),
        }
    });
    let smoothing_forensics = smoothing_forensics_rows(&fit, &edf_blocks);
    let termspec = model.payload().resolved_termspec.as_ref();
    Ok(ReportInput {
        model_path,
        family_name: model.display_family_name(),
        model_class: prediction_model_class_label(model),
        formula: model.payload().formula.clone(),
        n_obs: Some(fit.training_sample_size()),
        deviance: fit.deviance,
        reml_score: fit
            .comparable_reml_score()
            .map_err(|err| format!("failed to compute comparable REML score: {err}"))?,
        raw_reml_score: fit.reml_score(),
        iterations: fit.outer_iterations,
        convergence_status: fit
            .convergence_evidence()
            .inner_status()
            .label()
            .to_string(),
        outer_gradient_norm: fit.outer_gradient_norm,
        criterion_certificate,
        smoothing_forensics,
        edf_total,
        r_squared: None,
        coefficients,
        edf_blocks,
        continuous_order: Vec::new(),
        anisotropic_scales: anisotropic_scales_rows(termspec),
        measure_jet_spectra: measure_jet_spectrum_rows_from_spec(termspec),
        diagnostics: None,
        smooth_plots: Vec::new(),
        alo: None,
        basis_checks: report_basis_checks(model),
        notes,
    })
}

/// Map a fitted model's persisted #2774 basis-adequacy rows onto the renderer's
/// plain row type. A pure read: the report shows what the FIT measured, and
/// shows nothing when it measured nothing.
fn report_basis_checks(model: &FittedModel) -> Vec<BasisCheckRow> {
    model
        .payload()
        .basis_adequacy
        .iter()
        .map(|row| BasisCheckRow {
            name: row.name.clone(),
            basis_dim: row.basis_dim,
            nullspace_dim: row.nullspace_dim,
            edf: row.edf,
            enrichment_rank: row.enrichment_rank,
            statistic: row.statistic,
            p_value: row.p_value,
            provenance: row.provenance.label().to_string(),
        })
        .collect()
}

fn smoothing_forensics_rows(
    fit: &UnifiedFitResult,
    edf_blocks: &[EdfBlockRow],
) -> Vec<SmoothingForensicsRow> {
    let sigma2 = (fit.standard_deviation * fit.standard_deviation).max(0.0);
    let assembly_edfs = fit.edf_by_block();
    fit.blocks
        .iter()
        .enumerate()
        .map(|(block_idx, block)| {
            let lambda_path = block.lambdas.iter().copied().collect::<Vec<_>>();
            let edf_criterion = edf_blocks
                .iter()
                .find(|row| row.index == block_idx)
                .map(|row| row.edf)
                .or(Some(block.edf));
            let edf_assembly = assembly_edfs.get(block_idx).copied().or(Some(block.edf));
            let role = block.role.name();
            SmoothingForensicsRow {
                term: format!("block {block_idx} ({role})"),
                lambda_path,
                sigma2_path: vec![sigma2],
                edf_criterion,
                edf_assembly,
                double_penalty_range: None,
                double_penalty_null_space: fit.artifacts.null_space_dim.and_then(|dim| {
                    if dim > 0 && block_idx == 0 {
                        Some(dim as f64)
                    } else {
                        None
                    }
                }),
            }
        })
        .collect()
}

/// The report card of a spline-scan model (#1046), from the scalar quantities
/// the saved `SplineScanFit` retains and the single smooth's EDF block. The
/// smoother keeps the per-knot posterior, not a dense design or Gram, so there
/// is no coefficient table.
fn spline_scan_report_input(
    model: &FittedModel,
    model_path: String,
    feature_column: &str,
    scan: &gam_solve::spline_scan::SplineScanFit,
) -> ReportInput {
    ReportInput {
        model_path,
        family_name: model.display_family_name(),
        model_class: prediction_model_class_label(model),
        formula: model.payload().formula.clone(),
        n_obs: Some(scan.training_sample_size()),
        deviance: scan.deviance(),
        // The scan has no penalty null-space metadata, so it has no comparable
        // criterion; its raw criterion is shown as raw (#2627).
        reml_score: None,
        raw_reml_score: Some(-scan.restricted_loglik),
        iterations: 0,
        convergence_status: "exact (state-space spline scan)".to_string(),
        outer_gradient_norm: None,
        criterion_certificate: None,
        smoothing_forensics: Vec::new(),
        edf_total: Some(scan.edf()),
        r_squared: None,
        coefficients: Vec::new(),
        edf_blocks: vec![EdfBlockRow {
            index: 0,
            edf: scan.edf(),
            role: Some("smooth".to_string()),
        }],
        continuous_order: Vec::new(),
        anisotropic_scales: Vec::new(),
        measure_jet_spectra: Vec::new(),
        diagnostics: None,
        smooth_plots: Vec::new(),
        alo: None,
        basis_checks: report_basis_checks(model),
        notes: vec![format!(
            "Exact O(n) state-space spline scan for s({feature_column}): \
             λ={:.4e}, EDF={:.3}, knots={}. The smoother retains the per-knot \
             posterior, not a dense design/Gram, so no coefficient table is shown.",
            scan.lambda(),
            scan.edf(),
            scan.knots.len(),
        )],
    }
}

/// The report card of a residual-cascade model (#1032), from the scalar
/// quantities the saved multilevel Wendland posterior retains. The cascade keeps
/// no dense design or Gram, so there is no coefficient table.
fn residual_cascade_report_input(
    model: &FittedModel,
    model_path: String,
    feature_columns: &[String],
    fit: &gam_solve::residual_cascade::ResidualCascadeFit,
) -> ReportInput {
    use gam_solve::residual_cascade::LogdetMethod;
    let lambda = fit.lambda();
    let mut notes = vec![format!(
        "Exact O(n log n) multiresolution residual cascade for s({features}): \
         λ={lambda:.4e}, σ²={sigma2:.4e}, levels={levels}, centers={centers}, \
         coeffs={coeffs}. CG backward error={cg_resid:.2e} over {cg_iters} \
         iterations. The cascade retains the multilevel Wendland posterior, not \
         a dense design/Gram, so no coefficient table is shown.",
        features = feature_columns.join(", "),
        sigma2 = fit.sigma2,
        levels = fit.num_levels(),
        centers = fit.num_centers(),
        coeffs = fit.num_coeffs(),
        cg_resid = fit.certificate.solve_rel_residual,
        cg_iters = fit.certificate.solve_iters,
    )];
    // Which machinery selected λ is a property of the fit a reader cannot infer
    // from the numbers above: past the dense sizing cap the profiled residual and
    // its λ derivatives come from a Golub–Meurant quadrature whose own convergence
    // admitted it, or — when none did — from a solve at every λ. Those are
    // different criteria and the report says which one this fit was selected on.
    notes.push(
        match fit.certificate.logdet_method {
            LogdetMethod::DenseExact => {
                "The log-determinant came from exact dense linear algebra — a dense \
                 Cholesky at the fitted lambda, or the lambda-independent Schur \
                 eigendecomposition the certified selection is built from: exact, \
                 with no stochastic estimate anywhere in the criterion."
            }
            LogdetMethod::SparseExact => {
                "The log-determinant came from an exact sparse direct Cholesky of the \
                 normal equations at the fitted lambda: exact, with no stochastic \
                 estimate anywhere in the criterion."
            }
            LogdetMethod::Slq => {
                "The log-determinant came from a diagonal control variate plus \
                 stochastic Lanczos quadrature on fixed deterministic probes; the \
                 coefficient solve's backward error above is the accompanying \
                 solve certificate."
            }
        }
        .to_string(),
    );
    if let Some(refinement) = fit.refinement.as_ref() {
        notes.push(format!(
            "Refinement stopped where one more level stopped earning its own Occam \
             factor: the complete candidate level buys {:.2e} of penalized objective \
             against a break-even of {:.2e}, for {:+.2e} of restricted log-likelihood.",
            refinement.gain, refinement.tolerance, refinement.evidence,
        ));
    }
    ReportInput {
        model_path,
        family_name: model.display_family_name(),
        model_class: prediction_model_class_label(model),
        formula: model.payload().formula.clone(),
        n_obs: Some(fit.training_sample_size()),
        // Gaussian-identity deviance ≡ the penalized residual quadratic
        // `y'Wy − ĉ'X'Wy` the fit profiles σ² from.
        deviance: fit.rss_pen,
        // The cascade has no penalty null-space metadata, so it has no comparable
        // criterion; its raw criterion is shown as raw (#2627).
        reml_score: None,
        raw_reml_score: Some(-fit.restricted_loglik),
        iterations: 0,
        convergence_status: "exact (multiresolution residual cascade)".to_string(),
        outer_gradient_norm: None,
        criterion_certificate: None,
        smoothing_forensics: Vec::new(),
        edf_total: None,
        r_squared: None,
        coefficients: Vec::new(),
        edf_blocks: Vec::new(),
        continuous_order: Vec::new(),
        anisotropic_scales: Vec::new(),
        measure_jet_spectra: Vec::new(),
        diagnostics: None,
        smooth_plots: Vec::new(),
        alo: None,
        basis_checks: report_basis_checks(model),
        notes,
    }
}

/// Anisotropic spatial-geometry report rows from an optional resolved spec.
fn anisotropic_scales_rows(spec: Option<&TermCollectionSpec>) -> Vec<AnisotropicScalesRow> {
    use gam_terms::smooth::{get_spatial_aniso_log_scales, get_spatial_length_scale};
    let Some(spec) = spec else {
        return Vec::new();
    };
    let mut rows = Vec::new();
    for (term_idx, term) in spec.smooth_terms.iter().enumerate() {
        let Some(eta) = get_spatial_aniso_log_scales(spec, term_idx) else {
            continue;
        };
        if eta.is_empty() {
            continue;
        }
        let ls = get_spatial_length_scale(spec, term_idx);
        let axes = eta
            .iter()
            .enumerate()
            .map(|(a, &eta_a)| {
                let (length_a, kappa_a) = if let Some(ls) = ls {
                    (Some(ls * (-eta_a).exp()), Some((1.0 / ls) * eta_a.exp()))
                } else {
                    (None, None)
                };
                (a, eta_a, length_a, kappa_a)
            })
            .collect();
        rows.push(AnisotropicScalesRow {
            term_name: term.name.clone(),
            global_length_scale: ls,
            axes,
        });
    }
    rows
}

/// Measure-jet spectrum report rows from a saved (frozen) spec alone: the
/// realized band and the spec's order, with no per-scale λ̂. Those need the
/// rebuilt design's penalty layout, which only a report given data has.
fn measure_jet_spectrum_rows_from_spec(
    spec: Option<&TermCollectionSpec>,
) -> Vec<MeasureJetSpectrumRow> {
    use gam_terms::smooth::SmoothBasisSpec;
    let Some(spec) = spec else {
        return Vec::new();
    };
    let mut rows = Vec::new();
    for term in &spec.smooth_terms {
        let SmoothBasisSpec::MeasureJet { spec: mj, .. } = &term.basis else {
            continue;
        };
        let Some(frozen) = mj.frozen_quadrature.as_ref() else {
            continue;
        };
        let (Some(&eps_min), Some(&eps_max)) = (frozen.eps_band.first(), frozen.eps_band.last())
        else {
            continue;
        };
        rows.push(MeasureJetSpectrumRow {
            term_name: term.name.clone(),
            eps_min,
            eps_max,
            n_scales: frozen.eps_band.len(),
            length_scale: mj.length_scale,
            spec_order_s: mj.order_s,
            per_scale: Vec::new(),
            implied_order: None,
        });
    }
    rows
}
