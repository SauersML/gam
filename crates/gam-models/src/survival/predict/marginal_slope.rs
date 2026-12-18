//! Marginal-slope survival.
//!
//! `S(t) = Φ(−η(t))`, where the index is anchored on the law of the latent scores `z`: at a row's
//! marginal index `q` and the slopes `b` on its scores,
//!
//! ```text
//! q₀ = T(t)·β_time + o(t) + x·β_marginal + offset,   q = q₀ + w(q₀),
//! η  = a(q, b) + s·bᵀz   with   E_z[Φ(−a − s·bᵀz)] = Φ(−q),
//! η' = η_q·q' + η_b·b',   f = −dS/dt = φ(η)·η',
//! ```
//!
//! with a baseline time wiggle `w` and the frailty scale `s`. A score warp or a link deviation bends
//! `η` in `z` and enters the anchor with its own coefficients.
//!
//! `η` depends on the coefficients through `(q, b)` alone when there is one score and no wiggle, warp
//! or deviation. Both are affine in the coefficients, so under a normal posterior they are bivariate
//! normal at each cell, and the surfaces are two-dimensional integrals ([`NormalCell`]). Every other
//! posterior integrates over the nodes of its
//! [`CoefficientLaw`](crate::coefficient_law::CoefficientLaw), the anchor solved at each. Where that
//! law is a Gaussian inside constraints, a cell whose survival is in its tail is integrated along its
//! own index at every node ([`IndexLine`]).

use std::ops::Range;

use ndarray::{ArrayView1, Axis};

use super::channels::*;
use super::surface::*;
use super::*;
use crate::coefficient_law::{CoefficientLaw, CutGaussian, CutLine};
use crate::inference::predict_io::{
    AnchoredRowKernel, BernoulliMarginalSlopePredictor, FittedLatentScoreMap, FlexibleRows,
    LatentConditioningSpan, PredictInput,
};
use crate::survival::construction::{SlopeTimeMarginRows, replay_slope_follow_up_designs};
use crate::survival::lognormal_kernel::FrailtySpec;
use crate::survival::marginal_slope::{
    JointAnchorRowWorkspace, JointLatentLawRuntime, SurvivalJointLatentLaw,
    joint_anchored_index_and_rate,
};
use gam_math::probability::normal_pdf;
use gam_math::special::gauss_legendre;
use gam_solve::quadrature::{
    BivariateNormalSupport, GhqValue, QuadratureContext, normal_expectation_2d_projected_result,
};

/// What anchors the index.
enum Anchor {
    OneScore(Box<OneScore>),
    /// The joint law of several scores (gam#2929): one column of `scores` each, on the law's axes.
    Joint {
        scores: Array2<f64>,
        probit_scale: f64,
        law: Box<JointLatentLawRuntime>,
    },
}

/// One score as given, and the law it is read on.
struct OneScore {
    predictor: BernoulliMarginalSlopePredictor,
    score: Array1<f64>,
    /// The covariates a local latent law mixes over (gam#2926).
    conditioning: Option<Array2<f64>>,
    /// The coefficients of a score warp and of a link deviation.
    flexible: [Option<Range<usize>>; 2],
}

impl OneScore {
    fn is_flexible(&self) -> bool {
        self.flexible.iter().any(Option::is_some)
    }

    /// What the predictor reads of `rows` of the table to place their scores, `design` being
    /// their marginal designs.
    fn input(&self, rows: &[usize], design: Array2<f64>) -> PredictInput {
        PredictInput {
            design: design.into(),
            offset: Array1::zeros(rows.len()),
            design_noise: None,
            offset_noise: None,
            auxiliary_scalar: Some(self.score.select(Axis(0), rows)),
            auxiliary_matrix: self
                .conditioning
                .as_ref()
                .map(|matrix| matrix.select(Axis(0), rows)),
        }
    }
}

/// Everything that depends only on time, at a set of times.
struct Times {
    transform: TimeRows,
    slope_margin: Option<SlopeTimeMarginRows>,
}

impl Times {
    fn count(&self) -> usize {
        self.transform.level_offset.len()
    }
}

struct Chunk {
    rows: Range<usize>,
    marginal: ChannelRows,
    slopes: Vec<ChannelRows>,
    exit: Times,
    rule: IndexRule,
}

/// How the cells of a chunk turn primaries into an index.
enum IndexRule {
    /// Each row's own function of `(q, b)`.
    Kernels(Vec<AnchoredRowKernel>),
    /// A score warp or a link deviation, which reads the scores of the reported cells, unless they
    /// are the rows' own exits, and of those exits.
    Flexible(Option<FlexibleRows>, FlexibleRows),
    Joint,
}

/// The primaries of every cell at a block of coefficient nodes, node × cell.
struct Primaries {
    layout: CellLayout,
    q: Array2<f64>,
    q_rate: Array2<f64>,
    slopes: Vec<ChannelTable>,
    /// `(η, η')`, unless each row has its own function of the primaries.
    index: Option<(Array2<f64>, Array2<f64>)>,
}

/// The primaries at the reported times, unless they are the rows' own exits, and at those exits.
type NodeTables = (Option<Primaries>, Primaries);

impl Primaries {
    /// `(q, b, q', b')` of the chunk's data row `row` at its cell `cell`.
    fn at(&self, [node, row, cell]: [usize; 3]) -> [f64; 4] {
        let (b, b_rate) = self.slopes[0].at(node, row, cell);
        [self.q[[node, cell]], b, self.q_rate[[node, cell]], b_rate]
    }
}

/// A saved marginal-slope survival model on one prediction frame.
pub(super) struct MarginalSlopeModel {
    fit: UnifiedFitResult,
    transform: TimeDesign,
    time_block: Range<usize>,
    time_wiggle: Option<Wiggle>,
    marginal: Channel,
    /// One per score, on the axis the fit read the score on, its baseline in the offset.
    slopes: Vec<Channel>,
    anchor: Anchor,
    exit: Vec<f64>,
    reported: ReportedTimes<Times>,
}

impl MarginalSlopeModel {
    pub(super) fn new(req: &SurvivalPredictRequest<'_>) -> Result<Self, SurvivalPredictError> {
        let model = req.model;
        let missing = |what: &str| SurvivalPredictError::MissingFitMetadata {
            reason: format!("saved survival marginal-slope model is missing its {what}"),
        };
        let fit = fit_result_from_saved_model_for_prediction(model)?;
        let runtime = model.saved_prediction_runtime()?;
        let mut end = 0usize;
        let mut blocks = fit.blocks.iter().map(|block| {
            let start = end;
            end += block.beta.len();
            start..end
        });
        let mut block = |name: &str| blocks.next().ok_or_else(|| missing(name));
        let (time, marginal, slope) =
            (block("time block")?, block("marginal block")?, block("slope block")?);
        let mut flexible = [None, None];
        for (slot, saved, name) in [
            (0, &runtime.score_warp, "score-warp block"),
            (1, &runtime.link_deviation, "link-deviation block"),
        ] {
            if saved.is_some() {
                flexible[slot] = Some(block(name)?);
            }
        }

        let transform = TimeDesign::of_model(model, SurvivalLikelihoodMode::MarginalSlope, None)?;
        let time_wiggle = model.saved_baseline_time_wiggle()?.map(|wiggle| Wiggle {
            block: time.end.saturating_sub(wiggle.beta.len())..time.end,
            knots: Array1::from(wiggle.knots),
            degree: wiggle.degree,
        });
        let time_block = time.start..time_wiggle.as_ref().map_or(time.end, |w| w.block.start);
        if time_block.len() != transform.width {
            return Err(SurvivalPredictError::IncompatibleSchema {
                reason: format!(
                    "saved marginal-slope time transform has {} coefficients but its design has \
                     {} columns",
                    time_block.len(),
                    transform.width
                ),
            });
        }
        let covariates = Channel::new(
            req,
            &model.resolved_termspec,
            "marginal index",
            req.primary_offset,
            None,
            marginal.start,
        )?;
        covariates.require_end("marginal index", &marginal)?;

        // A slope is on the score's fitted axis, `sd` times the slope on the score as given, and so
        // is its offset (gam#3477, gam#4331).
        let normalization = model
            .latent_z_normalization
            .ok_or_else(|| missing("score normalization"))?;
        let joint = model.survival_marginal_slope_joint_latent_law.as_ref();
        let scales = joint.map_or_else(|| vec![normalization.sd], |law| law.score_scale.clone());
        if model.resolved_slopespecs.len() != scales.len() {
            return Err(missing("slope terms of every score"));
        }
        let baseline = model.baseline_slope.ok_or_else(|| missing("slope baseline"))?;
        let mut slopes = Vec::<Channel>::with_capacity(scales.len());
        for (terms, scale) in model.resolved_slopespecs.iter().zip(scales) {
            let mut channel = Channel::new(
                req,
                &Some(terms.clone()),
                "slope",
                req.noise_offset,
                model.slope_time_basis.clone(),
                slopes.last().map_or(slope.start, |channel| channel.block.end),
            )?;
            channel.offset.mapv_inplace(|offset| scale * offset + baseline);
            slopes.push(channel);
        }
        let last = slopes.last().ok_or_else(|| missing("slope terms"))?;
        last.require_end("slope", &slope)?;

        let anchor = match joint {
            Some(_)
                if flexible.iter().any(Option::is_some)
                    || model.slope_time_basis.is_some()
                    || model.score_transform.is_some()
                    || model.latent_z_conditional_calibration.is_some() =>
            {
                return Err(SurvivalPredictError::UnsupportedConfiguration {
                    reason: "a joint latent law of several scores takes slopes that are constant \
                             along follow-up, no score warp or link deviation, and no map of a \
                             score beside its own"
                        .to_string(),
                });
            }
            Some(law) => {
                let conditional = law.conditional.is_some();
                let span = (conditional || law.calibrates_any_score())
                    .then(|| covariates.design.to_dense());
                Anchor::Joint {
                    scores: joint_scores(req, law, span.as_ref())?,
                    probit_scale: crate::marginal_slope_shared::probit_frailty_scale(
                        model
                            .family_state
                            .frailty()
                            .map_or(Ok(None), FrailtySpec::fixed_gaussian_shift_sd)?,
                    ),
                    law: Box::new(law.runtime(
                        span.as_ref().filter(|_| conditional).map(|span| span.view()),
                        req.data.nrows(),
                    )?),
                }
            }
            None => {
                // The blocks a Bernoulli marginal-slope fit has, without this one's time block and
                // absorbed influence block, whose coefficients no prediction reads.
                let mut scored = fit.clone();
                scored.blocks.remove(0);
                scored
                    .blocks
                    .truncate(2 + flexible.iter().flatten().count());
                Anchor::OneScore(Box::new(OneScore {
                    predictor: BernoulliMarginalSlopePredictor::from_unified(
                        &scored,
                        model.z_column().ok_or_else(|| missing("score column"))?.clone(),
                        normalization,
                        model
                            .latent_measure
                            .clone()
                            .ok_or_else(|| missing("latent measure"))?,
                        0.0,
                        baseline,
                        model
                            .resolved_inverse_link()?
                            .unwrap_or(InverseLink::Standard(StandardLink::Probit)),
                        model.family_state.frailty().cloned().unwrap_or(FrailtySpec::None),
                        runtime.score_warp,
                        runtime.link_deviation,
                        model.latent_z_conditional_calibration.clone(),
                        // The fit conditioned the score on the marginal covariates (gam#2768).
                        LatentConditioningSpan::PrimaryDesignTail {
                            ncols: covariates.design.ncols(),
                        },
                        // Only a Bernoulli model has a residual repair block (gam#2923).
                        None,
                    )?,
                    score: crate::inference::ctn::latent_scores(model, req.data, req.col_map)?,
                    conditioning:
                        crate::inference::predict_input::build_marginal_slope_local_auxiliary_matrix(
                            model,
                            req.data,
                            req.col_map,
                        )
                        .map_err(|error| error.to_string())?,
                    flexible,
                }))
            }
        };
        let mut family = Self {
            fit,
            transform,
            time_block,
            time_wiggle,
            marginal: covariates,
            slopes,
            anchor,
            exit: window_times(req)?.1,
            reported: ReportedTimes::OwnExit(Vec::new()),
        };
        family.reported =
            ReportedTimes::new(req.time_grid, &family.exit, |times| family.times(times))?;
        Ok(family)
    }

    /// The rows of the fit's likelihood, over one window each.
    pub(super) fn fitted_rows(
        &self,
        entry: &Array1<f64>,
        exit: &Array1<f64>,
    ) -> Result<MarginalSlopeRows, SurvivalPredictError> {
        let Anchor::OneScore(one) = &self.anchor else {
            return Err(SurvivalPredictError::UnsupportedConfiguration {
                reason: "the likelihood rows of a marginal-slope model anchored on the joint \
                         latent law of several scores are not rebuilt from a saved model (gam#2929)"
                    .to_string(),
            });
        };
        let mut time = self.transform.window(entry, exit)?;
        if let Some(wiggle) = &self.time_wiggle {
            let zeros =
                DesignMatrix::from(Array2::<f64>::zeros((exit.len(), wiggle.block.len())));
            time.append(zeros.clone(), zeros.clone(), zeros)?;
        }
        let slope = &self.slopes[0];
        let (slope_design, slope_follow_up) = match &slope.margin {
            None => (slope.design.clone(), None),
            Some(margin) => {
                let replay = replay_slope_follow_up_designs(entry, exit, margin, &slope.design)?;
                (replay.exit, Some((replay.entry, replay.derivative_exit)))
            }
        };
        Ok(MarginalSlopeRows {
            time,
            marginal: self.marginal.design.clone(),
            marginal_offset: self.marginal.offset.clone(),
            slope: slope_design,
            slope_follow_up,
            slope_offset: slope.offset.clone(),
            score: one.score.clone(),
            local_law_conditioning: one.conditioning.clone(),
        })
    }

    fn times(&self, times: &[f64]) -> Result<Times, SurvivalPredictError> {
        Ok(Times {
            transform: self.transform.rows(times)?,
            slope_margin: self.slopes[0].margin_rows(times)?,
        })
    }

    fn chunk(&self, rows: Range<usize>) -> Result<Chunk, SurvivalPredictError> {
        let exit = self.times(&self.exit[rows.clone()])?;
        let marginal = self.marginal.rows(rows.clone())?;
        let slopes = self
            .slopes
            .iter()
            .map(|slope| slope.rows(rows.clone()))
            .collect::<Result<Vec<_>, _>>()?;
        let rule = match &self.anchor {
            Anchor::Joint { .. } => IndexRule::Joint,
            Anchor::OneScore(one) if one.is_flexible() => {
                let scored = |layout: CellLayout| {
                    let within: Vec<usize> = layout.iter().map(|(_, row, _)| row).collect();
                    let design = marginal.design.select(Axis(0), &within);
                    let table: Vec<usize> = within.iter().map(|row| rows.start + row).collect();
                    one.predictor
                        .flexible_rows(&one.input(&table, design))
                        .map_err(|error| error.to_string())
                };
                IndexRule::Flexible(
                    self.grid(rows.len()).map(|(_, layout)| scored(layout)).transpose()?,
                    scored(CellLayout::OwnRow { rows: rows.len() })?,
                )
            }
            Anchor::OneScore(one) => {
                let table: Vec<usize> = rows.clone().collect();
                let input = one.input(&table, marginal.design.clone());
                IndexRule::Kernels(
                    one.predictor
                        .anchored_row_kernels(&input)
                        .map_err(|error| error.to_string())?,
                )
            }
        };
        Ok(Chunk {
            rows,
            marginal,
            slopes,
            exit,
            rule,
        })
    }

    /// The reported times and the layout of `rows` data rows at them, unless each row is reported at
    /// its own exit.
    fn grid(&self, rows: usize) -> Option<(&Times, CellLayout)> {
        match &self.reported {
            ReportedTimes::Grid { rows: times, .. } => {
                let layout = CellLayout::Grid {
                    rows,
                    times: times.count(),
                };
                Some((times, layout))
            }
            ReportedTimes::OwnExit(_) => None,
        }
    }

    fn tables(&self, chunk: &Chunk, nodes: ArrayView2<'_, f64>) -> Result<NodeTables, String> {
        let rows = chunk.rows.len();
        let (at_times, at_exit) = match &chunk.rule {
            IndexRule::Flexible(at_times, at_exit) => (at_times.as_ref(), Some(at_exit)),
            _ => (None, None),
        };
        let grid = self
            .grid(rows)
            .map(|(times, layout)| self.primaries(chunk, times, layout, nodes, at_times))
            .transpose()?;
        let layout = CellLayout::OwnRow { rows };
        Ok((grid, self.primaries(chunk, &chunk.exit, layout, nodes, at_exit)?))
    }

    fn primaries(
        &self,
        chunk: &Chunk,
        times: &Times,
        layout: CellLayout,
        nodes: ArrayView2<'_, f64>,
        flexible: Option<&FlexibleRows>,
    ) -> Result<Primaries, String> {
        let base = nodes.slice(s![.., self.time_block.clone()]);
        let level = base.dot(&times.transform.level.t()) + &times.transform.level_offset;
        let rate = base.dot(&times.transform.rate.t()) + &times.transform.rate_offset;
        let marginal = self.marginal.table(nodes, &chunk.marginal, None, layout)?;
        let mut q = Array2::zeros((nodes.nrows(), layout.cells()));
        let mut q_rate = q.clone();
        for (node, coefficients) in nodes.outer_iter().enumerate() {
            for (cell, row, time) in layout.iter() {
                q[[node, cell]] = level[[node, time]] + marginal.at(node, row, cell).0;
                q_rate[[node, cell]] = rate[[node, time]];
            }
            if let Some(wiggle) = &self.time_wiggle {
                let (value, slope) = wiggle.value_and_slope(q.row(node), coefficients)?;
                q.row_mut(node).zip_mut_with(&value, |q, w| *q += w);
                q_rate.row_mut(node).zip_mut_with(&slope, |rate, w| *rate *= 1.0 + w);
            }
        }
        let slopes = self
            .slopes
            .iter()
            .zip(&chunk.slopes)
            .map(|(slope, rows)| slope.table(nodes, rows, times.slope_margin.as_ref(), layout))
            .collect::<Result<Vec<_>, String>>()?;
        let mut index = Array2::zeros(q.dim());
        let mut index_rate = index.clone();
        let index = match (&self.anchor, flexible) {
            (Anchor::OneScore(one), Some(rows)) => {
                for (node, coefficients) in nodes.outer_iter().enumerate() {
                    let (b, b_rate): (Vec<f64>, Vec<f64>) =
                        layout.iter().map(|(cell, row, _)| slopes[0].at(node, row, cell)).unzip();
                    let blocks = one.flexible.each_ref().map(|block| {
                        block
                            .as_ref()
                            .map(|block| coefficients.slice(s![block.clone()]).to_owned())
                    });
                    let (value, value_rate) = one
                        .predictor
                        .flexible_index_and_rate(
                            rows,
                            [&q.row(node).to_owned(), &Array1::from(b)],
                            [&q_rate.row(node).to_owned(), &Array1::from(b_rate)],
                            blocks.each_ref().map(Option::as_ref),
                        )
                        .map_err(|error| error.to_string())?;
                    index.row_mut(node).assign(&value);
                    index_rate.row_mut(node).assign(&value_rate);
                }
                Some((index, index_rate))
            }
            (Anchor::OneScore(_), None) => None,
            (Anchor::Joint { scores, probit_scale, law }, _) => {
                let mut workspace = JointAnchorRowWorkspace::new(law);
                for node in 0..nodes.nrows() {
                    for (cell, row, _) in layout.iter() {
                        let table_row = chunk.rows.start + row;
                        let b: Vec<f64> =
                            slopes.iter().map(|slope| slope.at(node, row, cell).0).collect();
                        (index[[node, cell]], index_rate[[node, cell]]) =
                            joint_anchored_index_and_rate(
                                table_row,
                                q[[node, cell]],
                                q_rate[[node, cell]],
                                &b,
                                &scores.row(table_row).to_vec(),
                                *probit_scale,
                                law,
                                &mut workspace,
                            )?;
                    }
                }
                Some((index, index_rate))
            }
        };
        Ok(Primaries {
            layout,
            q,
            q_rate,
            slopes,
            index,
        })
    }

    /// `(η, η')` of the chunk's data row `row` at its cell `cell`.
    fn index(
        &self,
        chunk: &Chunk,
        table: &Primaries,
        [node, row, cell]: [usize; 3],
    ) -> Result<(f64, f64), String> {
        match (&table.index, &chunk.rule) {
            (Some((index, rate)), _) => Ok((index[[node, cell]], rate[[node, cell]])),
            (None, IndexRule::Kernels(kernels)) => {
                let (b, b_rate) = table.slopes[0].at(node, row, cell);
                let (index, by_q, by_b) = kernels[row]
                    .eta_and_partials(table.q[[node, cell]], b)
                    .map_err(|error| error.to_string())?;
                Ok((index, by_q * table.q_rate[[node, cell]] + by_b * b_rate))
            }
            (None, _) => Err("a marginal-slope chunk has no rule for its index".to_string()),
        }
    }

    /// The posterior moments of every cell when `(q, b)` and their rates are jointly normal.
    fn normal_moments(
        &self,
        law: &CoefficientLaw,
        plugin: &SurvivalPredictResult,
        band_level: Option<f64>,
    ) -> Result<SurvivalPosteriorMoments, SurvivalPredictError> {
        let node = law.mean().view().insert_axis(Axis(0));
        integrate_cells(
            plugin,
            &self.reported,
            band_level,
            |rows| {
                let chunk = self.chunk(rows)?;
                let (grid, exit) = self.tables(&chunk, node)?;
                Ok((chunk, grid, exit, QuadratureContext::new()))
            },
            |(chunk, grid, exit, quadrature), row, time, band_level| {
                let IndexRule::Kernels(kernels) = &chunk.rule else {
                    return Err("a normal cell needs an index of two primaries".to_string().into());
                };
                let (table, times, time, cell) = match (time, grid, self.grid(chunk.rows.len())) {
                    (Some(time), Some(table), Some((times, layout))) => {
                        (table, times, time, layout.cell(row, time))
                    }
                    _ => (exit, &chunk.exit, row, row),
                };
                NormalCell {
                    kernel: &kernels[row],
                    q: [table.q[[0, cell]], table.q_rate[[0, cell]]],
                    b: table.slopes[0].at(0, row, cell),
                    rows: self.primary_rows(chunk, times, row, time),
                }
                .posterior(quadrature, law.covariance(), band_level)
            },
        )
    }

    /// The lines of the cells of `chunk` whose survival is in its tail, where the index is a function
    /// of two primaries and `law` a Gaussian inside constraints.
    fn index_lines<'l>(
        &self,
        law: &'l CoefficientLaw,
        chunk: &Chunk,
    ) -> Result<IndexLines<'l>, SurvivalPredictError> {
        let columns = self.reported.columns();
        let mut out = IndexLines {
            gaussian: None,
            of_cell: (0..chunk.rows.len() * columns).map(|_| None).collect(),
            columns,
        };
        let (IndexRule::Kernels(kernels), None, Some(gaussian)) =
            (&chunk.rule, &self.time_wiggle, law.cut_gaussian())
        else {
            return Ok(out);
        };
        let tables = |node: &Array1<f64>| self.tables(chunk, node.view().insert_axis(Axis(0)));
        let (at_mean, at_center) = (tables(law.mean())?, tables(gaussian.center)?);
        let times = self.reported.rows(&chunk.exit);
        for (row, kernel) in kernels.iter().enumerate() {
            let cells = self.reported.cells(chunk.rows.start + row);
            for (column, time) in cells.iter().enumerate() {
                let Some(time) = time else { continue };
                let primaries = |(grid, exit): &NodeTables| {
                    let table = grid.as_ref().unwrap_or(exit);
                    table.at([0, row, table.layout.cell(row, time.column())])
                };
                let [q, b, ..] = primaries(&at_mean);
                let (index, by_q, by_b) =
                    kernel.eta_and_partials(q, b).map_err(|error| error.to_string())?;
                let gradients = self.primary_rows(chunk, times, row, time.of(row));
                let contrast = &gradients.row(0) * by_q + &gradients.row(1) * by_b;
                let variance = contrast.dot(&law.covariance().dot(&contrast));
                if !survival_in_tail(index, variance.max(0.0).sqrt()) {
                    continue;
                }
                let [center_q, center_b, ..] = primaries(&at_center);
                let line = IndexLine::new(
                    gaussian,
                    contrast.view(),
                    &gradients,
                    index + by_q * (center_q - q) + by_b * (center_b - b),
                    [by_q, by_b],
                    [center_q, center_b],
                );
                if line.is_some() {
                    out.gaussian = Some(gaussian);
                }
                out.of_cell[row * columns + column] = line;
            }
        }
        Ok(out)
    }

    /// The gradients of `(q, b, q', b')` in the coefficients, without a time wiggle.
    fn primary_rows(&self, chunk: &Chunk, times: &Times, row: usize, time: usize) -> Array2<f64> {
        let mut rows = Array2::zeros((4, self.fit.beta.len()));
        let mut put = |primary: usize, block: &Range<usize>, values: ArrayView1<'_, f64>| {
            rows.slice_mut(s![primary, block.clone()]).assign(&values);
        };
        put(0, &self.time_block, times.transform.level.row(time));
        put(0, &self.marginal.block, chunk.marginal.design.row(row));
        put(2, &self.time_block, times.transform.rate.row(time));
        let slope = &self.slopes[0];
        let [value, rate] =
            slope.gradients(&chunk.slopes[0], row, times.slope_margin.as_ref(), time);
        put(1, &slope.block, value.view());
        put(3, &slope.block, rate.view());
        rows
    }
}

impl SurvivalFamily for MarginalSlopeModel {
    fn plugin(&self) -> Result<SurvivalPredictResult, SurvivalPredictError> {
        let columns = self.reported.columns();
        let node = self.fit.beta.view().insert_axis(Axis(0));
        let chunks = map_row_chunks(self.exit.len(), ROW_CHUNK.div_ceil(columns), |rows| {
            let chunk = self.chunk(rows)?;
            let (grid, exit) = self.tables(&chunk, node)?;
            let table = grid.as_ref().unwrap_or(&exit);
            let mut out = CauseSurfaces::origin(chunk.rows.len(), columns);
            for row in 0..chunk.rows.len() {
                let cells = self.reported.cells(chunk.rows.start + row);
                for (column, time) in cells.iter().enumerate() {
                    let Some(time) = time else { continue };
                    let cell = table.layout.cell(row, time.column());
                    let (index, rate) = self.index(&chunk, table, [0, row, cell])?;
                    let (cumulative_hazard, hazard) =
                        probit_survival_hazard_components(index, rate)?;
                    out.cumulative_hazard[[row, column]] = cumulative_hazard;
                    out.survival[[row, column]] = (-cumulative_hazard).exp();
                    out.hazard[[row, column]] = hazard;
                }
                out.linear_predictor[row] = self.index(&chunk, &exit, [0, row, row])?.0;
            }
            Ok(out)
        })?;
        let mut surfaces = CauseSurfaces::origin(self.exit.len(), columns);
        for (start, part) in chunks {
            surfaces.assign_rows(start, &part);
        }
        Ok(surfaces.into_result(
            self.reported.times(&self.exit),
            SurvivalLikelihoodMode::MarginalSlope,
        ))
    }

    fn moments(
        &self,
        mode: InferenceCovarianceMode,
        plugin: &SurvivalPredictResult,
        band_level: Option<f64>,
    ) -> Result<SurvivalPosteriorMoments, SurvivalPredictError> {
        let law = coefficient_law(&self.fit, mode)?;
        let two_primaries = self.time_wiggle.is_none()
            && matches!(&self.anchor, Anchor::OneScore(one) if !one.is_flexible());
        if two_primaries && law.is_normal() {
            return self.normal_moments(&law, plugin, band_level);
        }
        integrate_family_along(
            &law,
            plugin,
            band_level,
            true,
            |rows| {
                let chunk = self.chunk(rows)?;
                let lines = self.index_lines(&law, &chunk)?;
                Ok((chunk, lines))
            },
            |(chunk, lines), nodes| Ok((self.tables(chunk, nodes)?, lines.slack(nodes))),
            |(chunk, lines), (tables, slack): &(NodeTables, Array2<f64>), node, row, values, laws| {
                let (grid, exit) = tables;
                let table = grid.as_ref().unwrap_or(exit);
                let cells = self.reported.cells(chunk.rows.start + row);
                for (column, time) in cells.iter().enumerate() {
                    let (survival, density) = match time {
                        None => (1.0, 0.0),
                        Some(time) => {
                            let cell = table.layout.cell(row, time.column());
                            // An index without an anchor leaves the integral undefined, which the
                            // certificate then reports.
                            self.index(chunk, table, [node, row, cell]).map_or(
                                (f64::NAN, f64::NAN),
                                |(index, rate)| (probit_survival(index), normal_pdf(index) * rate),
                            )
                        }
                    };
                    let places = [2 * column, 2 * column + 1];
                    values[places[0]] = survival;
                    values[places[1]] = density;
                    if let (Some(time), Some(line), IndexRule::Kernels(kernels)) =
                        (time, lines.of(row, column), &chunk.rule)
                        && places.iter().any(|&place| laws.wants(place))
                        && let Some(moments) = line.moments(
                            |q, b| kernels[row].eta_and_partials(q, b).ok(),
                            table.at([node, row, table.layout.cell(row, time.column())]),
                            slack.row(node),
                        )
                    {
                        for (place, moment) in places.into_iter().zip(moments) {
                            laws.give(place, moment);
                        }
                    }
                }
                values[2 * cells.len()] = self
                    .index(chunk, exit, [node, row, row])
                    .map_or(f64::NAN, |(index, _)| index);
            },
        )
    }
}

/// Whether `Φ(−η)` is in its tail under a normal `η`: between one deviation below its mean and one above
/// it changes by more than twice its distance from zero or one. Rare coefficients can then carry most
/// of its spread.
fn survival_in_tail(mean: f64, deviation: f64) -> bool {
    let distance = |index: f64| probit_survival(if mean < 0.0 { -index } else { index });
    let change = distance(mean + deviation) - distance(mean - deviation);
    change.abs() > 2.0 * distance(mean)
}

/// How far the logarithm of an integrand falls below its highest value on a stretch before the rest
/// of the stretch is left out: `e⁻²⁵` is 1e-11.
const LINE_REACH: f64 = 25.0;

/// Gauss-Legendre points per deviation of the narrowest integrand of a line, `φ(t)·S²`. Over the reach
/// of a line they integrate a normal density to 1e-5 of itself.
const POINTS_PER_DEVIATION: f64 = 1.35;

/// Points on a line past which the survival is a step along it, and the nodes are left to find it.
const MAXIMUM_LINE_POINTS: f64 = 256.0;

/// The lines of one cell on which its index changes and the coefficients independent of it stay.
///
/// The index is not linear in the coefficients, so the lines follow what it is to first order at the
/// posterior mean, `η_q·q + η_b·b`. The survival and the event density are taken where the line leads
/// and not to first order, so every node may stand for the whole line it lies on. The coefficients
/// that carry a tail are rare among the nodes, and every line reaches them where the constraints allow
/// it.
struct IndexLine {
    /// `(η_q, η_b)` at the posterior mean.
    partials: [f64; 2],
    /// `(q, b)` at the centre of the Gaussian.
    center: [f64; 2],
    /// Where `φ(t)·S²` is highest, in deviations of the contrast. In its tail `S`, or its distance
    /// from one, falls like `exp(−η²/2)`, so the peak lies towards the tail by up to `|η|/√2`, and
    /// those of `φ(t)` and `φ(t)·S` between zero and it.
    peak: f64,
    /// What one unit of the contrast adds to `(q, b, q', b')`.
    steps: [f64; 4],
    /// Points on `[−1, 1]` and their weights.
    rule: (Vec<f64>, Vec<f64>),
    cut: CutLine,
}

impl IndexLine {
    fn new(
        gaussian: CutGaussian<'_>,
        contrast: ArrayView1<'_, f64>,
        gradients: &Array2<f64>,
        index_at_center: f64,
        partials: [f64; 2],
        center: [f64; 2],
    ) -> Option<Self> {
        let cut = CutLine::new(gaussian, contrast)?;
        let bend = 1.0 + 2.0 * cut.deviation * cut.deviation;
        let peak = -2.0 * index_at_center * cut.deviation / bend;
        let length = peak.abs() + 2.0 * (2.0 * LINE_REACH).sqrt();
        let points = (POINTS_PER_DEVIATION * length * bend.sqrt()).ceil();
        (points <= MAXIMUM_LINE_POINTS).then(|| Self {
            partials,
            center,
            peak,
            steps: std::array::from_fn(|primary| cut.slope(gradients.row(primary))),
            rule: gauss_legendre(points as usize),
            cut,
        })
    }

    /// The moments of the survival and of the event density along the line through a node with these
    /// `(q, b, q', b')` and this slack in each constraint, where `index` is `(η, η_q, η_b)` at a
    /// `(q, b)`. `None` where the constraints leave the line no length, so that the node is all of it.
    fn moments(
        &self,
        index: impl Fn(f64, f64) -> Option<(f64, f64, f64)>,
        node: [f64; 4],
        slack: ArrayView1<'_, f64>,
    ) -> Option<[PosteriorMoment; 2]> {
        // In deviations of the contrast from its mean under the Gaussian.
        let deviation = self.cut.deviation;
        let place: f64 =
            (0..2).map(|primary| self.partials[primary] * (node[primary] - self.center[primary])).sum();
        let (low, high) = self.cut.stretch(place, slack);
        let (low, high) = (low / deviation, high / deviation);
        if !(low < high) {
            return None;
        }
        let nearest = 0.0_f64.clamp(low, high);
        // Every integrand is log-concave and bends at least as much as `φ`.
        let around = |peak: f64| {
            let reach = ((peak.clamp(low, high) - peak).powi(2) + 2.0 * LINE_REACH).sqrt();
            (peak - reach, peak + reach)
        };
        let (center, peak) = (around(0.0), around(self.peak));
        let (low, high) = (low.max(center.0.min(peak.0)), high.min(center.1.max(peak.1)));
        let (middle, half) = (0.5 * (low + high), 0.5 * (high - low));
        let mut out = [PosteriorMoment::EMPTY; 2];
        for (point, weight) in self.rule.0.iter().zip(&self.rule.1) {
            let to = middle + half * point;
            let moved = to * deviation - place;
            let [q, b, q_rate, b_rate]: [f64; 4] =
                std::array::from_fn(|primary| node[primary] + moved * self.steps[primary]);
            // An index without an anchor leaves the integral undefined, which the certificate then
            // reports.
            let Some((eta, by_q, by_b)) = index(q, b) else {
                return Some([PosteriorMoment::point(f64::NAN); 2]);
            };
            let share = weight * (0.5 * (nearest * nearest - to * to)).exp();
            let density = normal_pdf(eta) * (by_q * q_rate + by_b * b_rate);
            for (moment, value) in out.iter_mut().zip([probit_survival(eta), density]) {
                moment.merge(share, PosteriorMoment::point(value));
            }
        }
        Some(out.map(PosteriorMoment::normalized))
    }
}

/// The cells of a chunk that are integrated along their own index.
struct IndexLines<'l> {
    /// The law's Gaussian and constraints, where there is a line for them to end.
    gaussian: Option<CutGaussian<'l>>,
    /// Data row × reported time.
    of_cell: Vec<Option<IndexLine>>,
    columns: usize,
}

impl IndexLines<'_> {
    fn of(&self, row: usize, column: usize) -> Option<&IndexLine> {
        self.of_cell[row * self.columns + column].as_ref()
    }

    /// Each constraint's slack at a block of coefficient nodes, node × constraint.
    fn slack(&self, nodes: ArrayView2<'_, f64>) -> Array2<f64> {
        match self.gaussian {
            Some(gaussian) => nodes.dot(&gaussian.constraints.a.t()) - &gaussian.constraints.b,
            None => Array2::zeros((nodes.nrows(), 0)),
        }
    }
}

/// Each score of a joint law as the fit read it: through its conditional calibration, whose span is
/// the marginal design (gam#2949), and then the law's unit map (gam#4331).
fn joint_scores(
    req: &SurvivalPredictRequest<'_>,
    law: &SurvivalJointLatentLaw,
    span: Option<&Array2<f64>>,
) -> Result<Array2<f64>, SurvivalPredictError> {
    let names = &req.model.z_columns;
    if names.len() != law.score_dim {
        return Err(SurvivalPredictError::IncompatibleSchema {
            reason: format!(
                "saved survival marginal-slope model names {} score columns for a joint law of {}",
                names.len(),
                law.score_dim
            ),
        });
    }
    let mut scores = Array2::zeros((req.data.nrows(), names.len()));
    for (column, name) in names.iter().enumerate() {
        let raw = req.data.column(resolve_role_col(req.col_map, name, "z")?);
        let fitted = match law.score_calibration(column) {
            None => raw.to_owned(),
            Some(calibration) => {
                FittedLatentScoreMap::conditional_only(calibration)
                    .calibrate(raw, span.map(|span| span.view()))?
            }
        };
        scores
            .column_mut(column)
            .assign(&fitted.mapv(|score| law.standardized_score(column, score)));
    }
    Ok(scores)
}

/// The posterior moments of one cell: of the survival `S = Φ(−η)` and the index `η`, and the mean of
/// the event density `f = φ(η)·η'`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct CellMoments {
    pub(super) survival: PosteriorMoment,
    pub(super) density: f64,
    pub(super) eta: PosteriorMoment,
}

impl GhqValue for CellMoments {
    fn zero() -> Self {
        Self {
            survival: PosteriorMoment::EMPTY,
            density: 0.0,
            eta: PosteriorMoment::EMPTY,
        }
    }

    fn addweighted(&mut self, weight: f64, value: Self) {
        self.survival.merge(weight, value.survival);
        self.density += weight * value.density;
        self.eta.merge(weight, value.eta);
    }

    fn scale(self, factor: f64) -> Self {
        Self {
            survival: self.survival.scaled(factor),
            density: self.density * factor,
            eta: self.eta.scaled(factor),
        }
    }
}

/// One node of a cell's integral: its index, the partials `(η_q, η_b)` and `E[(q', b') | q, b]`.
///
/// `η' = η_q·q' + η_b·b'` is linear in the rates, so its mean given `(q, b)` takes theirs, and
///
/// ```text
/// E[φ(η)·η'] = E[φ(η)·E(η' | q, b)] = −d/dt E[Φ(−η(t))]:
/// ```
///
/// the published hazard `E f / E S` is the derivative of the published `−log E S`. The density keeps
/// its sign. A positive part would be the derivative of no reported curve, and a cell whose
/// integrated density is negative is refused where the moments are published (gam#3026).
pub(super) fn cell_node_moments(
    eta: f64,
    partials: [f64; 2],
    rates_given_primaries: [f64; 2],
) -> CellMoments {
    let rate = partials[0] * rates_given_primaries[0] + partials[1] * rates_given_primaries[1];
    CellMoments {
        survival: PosteriorMoment::point(probit_survival(eta)),
        density: normal_pdf(eta) * rate,
        eta: PosteriorMoment::point(eta),
    }
}

/// A cell whose `(q, b, q', b')` is jointly normal: its values at the posterior mean and the
/// gradients that carry the coefficient covariance onto it.
struct NormalCell<'a> {
    kernel: &'a AnchoredRowKernel,
    /// `(q, q')`.
    q: [f64; 2],
    /// `(b, b')`.
    b: (f64, f64),
    /// Of `(q, b, q', b')`.
    rows: Array2<f64>,
}

impl NormalCell<'_> {
    /// The primaries are integrated over their normal law, the anchor solved at every node. Given
    /// them the rates have mean `r̂ + Σ_ry·Σ_yy⁻¹·(y − ŷ)`, taken on the support the rule integrates:
    /// the major axis alone when `Σ_yy` is singular to working precision.
    ///
    /// A band is the central interval of `η` under the same law, carried through the decreasing
    /// `S = Φ(−η)` (gam#3560).
    fn posterior(
        &self,
        quadrature: &QuadratureContext,
        covariance: &Array2<f64>,
        band_level: Option<f64>,
    ) -> Result<CellPosterior, SurvivalPredictError> {
        let sigma = self.rows.dot(covariance).dot(&self.rows.t());
        if let Some(entry) = sigma.iter().find(|entry| !entry.is_finite()) {
            return Err(SurvivalPredictError::PosteriorCovariance {
                reason: format!("a marginal-slope cell has a primary covariance of {entry}"),
            });
        }
        let primaries = [0, 1].map(|a| [0, 1].map(|b| sigma[[a, b]]));
        let cross = [2, 3].map(|a| [0, 1].map(|b| sigma[[a, b]]));
        let regression = match BivariateNormalSupport::of(primaries) {
            BivariateNormalSupport::Plane => {
                // `Σ_yy⁻¹` from the pivots `a` and `d − c²/a` the support test found positive.
                let (a, c) = (primaries[0][0], primaries[1][0]);
                let below = c / a.sqrt();
                let pivot = primaries[1][1] - below * below;
                let inverse = [
                    [1.0 / a + c * c / (a * a * pivot), -c / (a * pivot)],
                    [-c / (a * pivot), 1.0 / pivot],
                ];
                cross.map(|row| {
                    [0, 1].map(|b| row[0] * inverse[0][b] + row[1] * inverse[1][b])
                })
            }
            BivariateNormalSupport::Axis { axis, variance } => cross.map(|row| {
                let along = (row[0] * axis[0] + row[1] * axis[1]) / variance;
                [along * axis[0], along * axis[1]]
            }),
            BivariateNormalSupport::Point => [[0.0; 2]; 2],
        };
        let (centre, rates) = ([self.q[0], self.b.0], [self.q[1], self.b.1]);
        let moments = normal_expectation_2d_projected_result(
            quadrature,
            centre,
            primaries,
            |q, b| -> Result<CellMoments, SurvivalPredictError> {
                let (eta, by_q, by_b) =
                    self.kernel.eta_and_partials(q, b).map_err(|error| error.to_string())?;
                let moved = [q - centre[0], b - centre[1]];
                let given = [0, 1].map(|rate| {
                    rates[rate]
                        + regression[rate][0] * moved[0]
                        + regression[rate][1] * moved[1]
                });
                Ok(cell_node_moments(eta, [by_q, by_b], given))
            },
        )?;
        let mean = moments.survival.mean();
        let band = band_level.map_or(Ok((mean, mean)), |level| {
            probit_survival_band(quadrature, centre, primaries, level, |q, b| {
                self.kernel.eta(q, b).map_err(|error| error.to_string())
            })
        })?;
        Ok(CellPosterior {
            survival: moments.survival,
            density: moments.density,
            eta: moments.eta,
            band,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_solve::pirls::LinearInequalityConstraints;
    use ndarray::array;

    /// A score far from the data turns the uncertainty of the slope into a survival close to one whose
    /// spread is that of rare slopes, here up to a bound. Averaged over the nodes, the moments along
    /// the lines are those of the direct double sum over `q` and `b`.
    #[test]
    fn lines_through_the_nodes_carry_the_tail_of_a_survival_at_a_far_score() {
        let (score, bound) = (3.7, -0.25);
        let center = array![-1.26, -0.97];
        let covariance = array![[0.0172, -0.004], [-0.004, 0.0636]];
        let constraints = LinearInequalityConstraints { a: array![[0.0, -1.0]], b: array![-bound] };
        let index = |q: f64, b: f64| {
            let c = (1.0 + b * b).sqrt();
            (c * q + b * score, c, b * q / c + score)
        };
        let gradients = array![[1.0, 0.0], [0.0, 1.0], [0.01, 0.0], [0.0, 0.002]];
        let primaries = |q: f64, b: f64| [q, b, 0.02 + 0.01 * q, 0.002 * b];

        let (eta, by_q, by_b) = index(center[0], center[1]);
        let contrast = array![by_q, by_b];
        assert!(survival_in_tail(eta, contrast.dot(&covariance.dot(&contrast)).sqrt()));
        let gaussian =
            CutGaussian { center: &center, covariance: &covariance, constraints: &constraints };
        let line = IndexLine::new(
            gaussian,
            contrast.view(),
            &gradients,
            eta,
            [by_q, by_b],
            [center[0], center[1]],
        )
        .expect("an index with a spread");

        let slope_sd = covariance[[1, 1]].sqrt();
        let q_by_slope = covariance[[0, 1]] / covariance[[1, 1]];
        let q_sd = (covariance[[0, 0]] - q_by_slope * covariance[[0, 1]]).sqrt();
        let highest = (bound - center[1]) / slope_sd;
        let average = |slopes: u32, of: &dyn Fn(f64, f64) -> [PosteriorMoment; 2]| {
            let mut out = [PosteriorMoment::EMPTY; 2];
            for i in 0..slopes {
                let x = -8.0 + (highest + 8.0) * (f64::from(i) + 0.5) / f64::from(slopes);
                let b = center[1] + slope_sd * x;
                for j in 0..100 {
                    let y = -8.0 + 16.0 * (f64::from(j) + 0.5) / 100.0;
                    let q = center[0] + q_by_slope * slope_sd * x + q_sd * y;
                    let mass = (-0.5 * (x * x + y * y)).exp();
                    for (moment, part) in out.iter_mut().zip(of(q, b)) {
                        moment.merge(mass, part);
                    }
                }
            }
            out.map(PosteriorMoment::normalized)
        };
        let direct = average(2_000, &|q, b| {
            let (eta, by_q, by_b) = index(q, b);
            let [.., q_rate, b_rate] = primaries(q, b);
            [probit_survival(eta), normal_pdf(eta) * (by_q * q_rate + by_b * b_rate)]
                .map(PosteriorMoment::point)
        });
        let along = average(100, &|q, b| {
            line.moments(|q, b| Some(index(q, b)), primaries(q, b), array![bound - b].view())
                .expect("a line with a length")
        });
        for (along, direct) in along.iter().zip(&direct) {
            let (deviation, exact) = (along.variance().sqrt(), direct.variance().sqrt());
            assert!(
                (along.mean() - direct.mean()).abs() <= 1e-3 * exact
                    && (deviation - exact).abs() <= 1e-3 * exact,
                "along the lines {:e} and {deviation:e}, directly {:e} and {exact:e}",
                along.mean(),
                direct.mean()
            );
        }
    }

    /// Far out the survival and its square lie many deviations from the centre of the coefficients:
    /// for an index `N(m, s²)` the first is highest at `m·s/(1 + s²)`, the second at
    /// `2·m·s/(1 + 2s²)`. The means of `S` and `φ(η)` have closed forms.
    #[test]
    fn a_line_reaches_the_peaks_of_a_survival_far_from_one_half() {
        let constraints = LinearInequalityConstraints { a: array![[1.0, 0.0]], b: array![-1e3] };
        let gradients = array![[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]];
        for (mean, deviation) in [(10.0_f64, 0.7_f64), (14.0, 1.0), (25.0, 1.5), (-6.0, 0.7)] {
            let half = 0.5 * deviation * deviation;
            let (center, covariance) = (array![mean, 0.0], array![[half, 0.0], [0.0, half]]);
            let gaussian =
                CutGaussian { center: &center, covariance: &covariance, constraints: &constraints };
            let contrast = array![1.0, 1.0];
            let line = IndexLine::new(
                gaussian,
                contrast.view(),
                &gradients,
                mean,
                [1.0, 1.0],
                [mean, 0.0],
            )
            .expect("an index with a spread");
            let q = mean + 0.8 * deviation;
            let [survival, density] = line
                .moments(
                    |q, b| Some((q + b, 1.0, 1.0)),
                    [q, 0.3 * deviation, 1.0, 0.0],
                    array![q + 1e3].view(),
                )
                .expect("a line with a length");

            let spread = (1.0 + deviation * deviation).sqrt();
            let (exact, exact_density) =
                (probit_survival(mean / spread), normal_pdf(mean / spread) / spread);
            // The distance from the nearer of zero and one, so that its square keeps its digits.
            let side = if mean < 0.0 { -1.0 } else { 1.0 };
            let step = 1e-3;
            let [first, second] = [1, 2].map(|power| {
                (-40_000..=40_000)
                    .map(|i| {
                        let t = f64::from(i) * step;
                        let tail = probit_survival(side * (mean + deviation * t));
                        normal_pdf(t) * tail.powi(power) * step
                    })
                    .sum::<f64>()
            });
            let sd = (second - first * first).sqrt();
            for (name, found, wanted) in [
                ("the mean", survival.mean(), exact),
                ("the deviation", survival.variance().sqrt(), sd),
                ("the density", density.mean(), exact_density),
            ] {
                assert!(
                    (found / wanted - 1.0).abs() <= 1e-4,
                    "index {mean} ± {deviation}, {name}: {found:e} for {wanted:e}"
                );
            }
        }
    }
}
