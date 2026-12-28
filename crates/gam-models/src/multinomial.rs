//! The multinomial-logit (softmax) GAM from a formula: fit, saved model and prediction.
//!
//! Class `K − 1` of `K` is the reference, `η_{K−1} ≡ 0`. Each other class has a coefficient
//! column of its own over one shared design, stacked as `β = [β_0; …; β_{K−2}]`.
//! [`fit_penalized_multinomial_formula`] builds the design and the penalties of the terms and
//! fits [`crate::multinomial_reml::MultinomialFamily`], which selects one `λ` per class and term
//! by REML/LAML; `init_lambda` is only where that search starts.

use crate::custom_family::{
    BlockwiseFitOptions, ParameterBlockSpec, PenaltyMatrix,
    fit_custom_family_with_rho_prior,
};
use crate::fit_orchestration::drivers::freeze_term_collection_from_design;
use crate::fit_orchestration::{
    FitConfig, build_termspec_with_geometry_and_overrides,
};
use crate::inference::model::{random_effect_group_columns, unseen_numeric_factor_levels};
use crate::model_types::EstimationError;
use crate::multinomial_predictive::{
    MultinomialPredictiveModel, MultinomialPredictiveMoments, predictive_standard_deviation,
};
use crate::multinomial_reml::{MultinomialFamily, centered_class_metric, row_forms, stacked};
use crate::vector_response::MultinomialLogitLikelihood;
use gam_data::{
    DataError, DataSchema, EncodedDataset, UnseenCategoryPolicy,
    project_encoded_to_schema,
};
use gam_problem::penalty_matrix::kronecker_product;
use gam_problem::saved_model::{SavedModelError, read_saved_model_bytes, saved_model_text};
use gam_problem::ResponseColumnKind;
use gam_solve::estimate::PValueUnavailable;
use gam_solve::pirls::dense_block_xtwx;
pub use gam_solve::model_types::InferenceCovarianceMode;
use gam_terms::inference::formula_dsl::{parse_formula, parsed_term_column_names};
use gam_terms::inference::smooth_score_test::SmoothTestResult;
use gam_terms::smooth::{
    PenaltyBlockInfo, TermCollectionDesign, TermCollectionSpec, build_term_collection_design,
};
use gam_terms::term_builder::resolve_role_col;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::sync::Arc;

/// Formula-adapter penalty calibration for multinomial softmax REML.
///
/// The term builder's normalized penalties are calibrated on single-response
/// Gaussian-style score curvature. A reference-coded softmax class block sees
/// per-row active-class Fisher diagonal `p_a(1-p_a)` plus negative cross-class
/// coupling. At the neutral simplex (`p_k = 1/K`) the active diagonal is
/// `(K-1)/K²`, so the binary-logit calibration is `2·(K-1)/K² = 1/2` and the
/// three-class calibration is `4/9` rather than the historical hard-coded
/// `1/2`. Making the scale a function of `K` keeps the physical smoothness
/// prior tied to the likelihood curvature instead of over-penalizing every
/// class as the simplex gains categories.
fn multinomial_formula_penalty_scale(n_classes: usize) -> f64 {
    let k = n_classes.max(2) as f64;
    2.0 * (k - 1.0) / (k * k)
}

/// A fitted multinomial model: what its predictions, tests and summary read, without a refit.
///
/// Coefficients, covariances and penalties over all classes are stacked class after class,
/// `θ[a·P + i] = β[i, a]`, and every matrix is stored row by row.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MultinomialSavedModel {
    /// The fitted formula, with an automatic `.` term written out.
    pub formula: String,
    /// Where the fitted model differs from the literal request.
    pub inference_notes: Vec<String>,
    /// The levels of the response. The last is the reference, `η = 0`; the others have the
    /// coefficient columns, in this order, and predictions have a column for each level, in this
    /// order.
    pub class_levels: Vec<String>,
    /// The place of the reference in `class_levels`: the last.
    pub reference_class_index: usize,
    /// The terms with their fitted bases, from which a prediction builds its design
    /// ([`gam_terms::smooth::build_term_collection_design`]).
    pub resolved_termspec: TermCollectionSpec,
    /// `β`, `(P, K − 1)`.
    pub coefficients_flat: Vec<f64>,
    /// `P`, the columns of the design.
    pub p_per_class: usize,
    /// `K − 1`.
    pub n_active_classes: usize,
    /// The training table's columns, in dataset-column order. The term spec refers
    /// to a column by its index here and to a factor level by its code here, and a
    /// new table numbers both in its own way.
    pub training_schema: DataSchema,
    /// What kind of table the training data came in, `"unknown"` where the caller has no such
    /// thing.
    pub training_table_kind: String,
    /// The selected smoothing parameters, those of the first class, then those of the second. Every
    /// class has one for each penalty ([`Self::lambda_labels`]), since classes and smooths differ
    /// in roughness (#561).
    pub lambdas: Vec<f64>,
    /// How many of [`Self::lambdas`] belong to each active class.
    pub lambdas_per_block: Vec<usize>,
    /// Newton iterations of the fit.
    pub iterations: usize,
    /// Penalized negative log-likelihood at the returned `β̂`.
    pub penalized_neg_log_likelihood: f64,
    /// Unpenalized deviance `−2 log L(β̂)`.
    pub deviance: f64,
    /// The trace of the influence matrix over each active class' coefficients. The classes share
    /// none, so the sum is the model's.
    pub edf_per_class: Vec<f64>,
    /// `rank(S_k) − λ_k·tr(H⁻¹S_k)`, within `[0, rank(S_k)]`, for each of [`Self::lambdas`]: which
    /// part of a smooth has shrunk to nothing. Penalties of one smooth share its coefficients, so
    /// these don't sum to the model's.
    pub edf_per_penalty: Vec<f64>,
    /// The covariance `H⁻¹` of the stacked coefficients at the selected smoothing.
    pub coefficient_covariance_flat: Vec<f64>,
    /// What the estimated smoothing parameters add to it, `C = J·Var(ρ̂)·Jᵀ` to first order
    /// (#2346). `C` is stored and not the sum: it is often so small that a difference of two
    /// covariances would have no digit of it. `None` where no smoothing parameter has a finite
    /// variance.
    pub smoothing_correction_flat: Option<Vec<f64>>,
    /// `F = H⁻¹XᵀWX`. The trace of a term's block is its effective degrees of freedom (#1101).
    pub coefficient_influence_flat: Vec<f64>,
    /// The smooth terms, whose columns are the same in every class.
    pub smooth_term_spans: Vec<MultinomialSmoothTermSpan>,
    /// The training design, `(n, P)`. A prediction is the posterior mean of a probability, and mode
    /// and covariance don't give it: near separation the skewness of the posterior matters as much
    /// as its curvature. So the posterior is evaluated away from the mode, and that needs the rows
    /// ([`crate::multinomial_predictive`], #2612).
    pub training_design_flat: Vec<f64>,
    /// `n`.
    pub training_rows: usize,
    /// The class of every training row, as its place in [`Self::class_levels`].
    pub training_class_index: Vec<u32>,
    /// The weight of every training row.
    pub training_weights: Vec<f64>,
    /// How many observations the Jeffreys prior counts for on each training row, by which the
    /// posterior mean carries it ([`crate::multinomial_predictive`]). Zero where the fit has no
    /// such prior.
    pub prior_row_weights: Vec<f64>,
    /// The penalty of the stacked coefficients at the selected smoothing. To recover it from the
    /// covariance would take the inverse of a matrix that can be nearly singular.
    pub joint_penalty_flat: Vec<f64>,
    /// One label for each penalty of a class, `s(x)` for the wiggliness of a smooth and `s(x) [null
    /// space]` for the shrinkage of what that leaves free, so a smooth can have several (#1544).
    pub lambda_labels: Vec<String>,
}

/// A smooth term as its tests need it ([`MultinomialSavedModel::smooth_significance`]).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultinomialSmoothTermSpan {
    /// The term as the formula writes it.
    pub label: String,
    /// Its first column in the design.
    pub col_start: usize,
    /// The column after its last.
    pub col_end: usize,
    /// The penalties on exactly these columns, `w × w`, as the basis built them and without their
    /// fitted `λ`: the directions of the variance component that the score test asks for.
    pub structural_penalties: Vec<Vec<f64>>,
}

impl MultinomialSmoothTermSpan {
    fn width(&self) -> usize {
        self.col_end - self.col_start
    }

    /// [`Self::structural_penalties`] as `w × w` matrices.
    fn structural_penalty_matrices(&self) -> Result<Vec<Array2<f64>>, EstimationError> {
        let width = self.width();
        self.structural_penalties
            .iter()
            .map(|flat| {
                Array2::from_shape_vec((width, width), flat.clone()).map_err(|error| {
                    EstimationError::InvalidInput(format!(
                        "multinomial smooth term {:?} structural penalty is not {width}x{width}: \
                         {error}",
                        self.label
                    ))
                })
            })
            .collect()
    }
}

/// The label of one penalty in [`MultinomialSavedModel::lambda_labels`]: its term and what it
/// penalizes there. `pen_idx` stands in where the term is not recorded.
fn penalty_component_label(info: Option<&PenaltyBlockInfo>, pen_idx: usize) -> String {
    use gam_terms::basis::PenaltySource;
    let term = info
        .and_then(|i| i.termname.clone())
        .unwrap_or_else(|| format!("s{pen_idx}"));
    let role = match info.map(|i| &i.penalty.source) {
        // The primary wiggliness penalty is the term's "main" λ; show the bare
        // term name so the common single-penalty case reads cleanly.
        Some(PenaltySource::Primary) | None => None,
        Some(PenaltySource::DoublePenaltyNullspace) => Some("null space".to_string()),
        Some(PenaltySource::OperatorMass) => Some("mass".to_string()),
        Some(PenaltySource::OperatorTension) => Some("tension".to_string()),
        Some(PenaltySource::OperatorStiffness) => Some("stiffness".to_string()),
        Some(PenaltySource::OperatorThirdOrder) => Some("third order".to_string()),
        Some(PenaltySource::OperatorRelevance { axis }) => Some(format!("axis {axis}")),
        Some(PenaltySource::TensorMarginal { dim, range_margins }) => {
            Some(if range_margins.is_empty() {
                format!("margin {dim}")
            } else {
                format!("margin {dim} x range {range_margins:?}")
            })
        }
        Some(PenaltySource::TensorSeparable { penalized_margins }) => {
            Some(format!("separable {penalized_margins:?}"))
        }
        Some(PenaltySource::TensorGlobalRidge) => Some("ridge".to_string()),
        Some(PenaltySource::Other(s)) => Some(s.clone()),
    };
    match role {
        Some(role) => format!("{term} [{role}]"),
        None => term,
    }
}

impl MultinomialSavedModel {
    /// Every size and index of a saved model, which may come from a damaged file.
    pub fn validate(&self) -> Result<(), EstimationError> {
        let (p, m, n) = (self.p_per_class, self.n_active_classes, self.training_rows);
        if p == 0 || m == 0 || self.reference_class_index != m {
            crate::bail_invalid_estim!(
                "a saved multinomial model has {p} coefficients for each of {m} classes and class {} as \
                 the reference; both must be positive and the reference the last class",
                self.reference_class_index,
            );
        }
        let size = |rows: usize, columns: usize| {
            rows.checked_mul(columns).ok_or_else(|| {
                EstimationError::InvalidInput(format!(
                    "a saved multinomial model cannot hold {rows} x {columns} values"
                ))
            })
        };
        let (d, penalties) = (size(p, m)?, self.lambda_labels.len());
        let square = size(d, d)?;
        for (what, found, expected) in [
            ("class levels", self.class_levels.len(), m + 1),
            ("blocks of smoothing parameters", self.lambdas_per_block.len(), m),
            ("smoothing parameters", self.lambdas.len(), size(m, penalties)?),
            ("degrees of freedom of a class", self.edf_per_class.len(), m),
            ("degrees of freedom of a penalty", self.edf_per_penalty.len(), self.lambdas.len()),
            ("training labels", self.training_class_index.len(), n),
        ] {
            if found != expected {
                crate::bail_invalid_estim!(
                    "a saved multinomial model has {found} {what}, expected {expected}"
                );
            }
        }
        let numbers: [(&str, &[f64], usize); 8] = [
            ("coefficients", &self.coefficients_flat, d),
            ("covariance values", &self.coefficient_covariance_flat, square),
            ("influence values", &self.coefficient_influence_flat, square),
            ("joint-penalty values", &self.joint_penalty_flat, square),
            ("training design values", &self.training_design_flat, size(n, p)?),
            ("training weights", &self.training_weights, n),
            ("prior weights", &self.prior_row_weights, n),
            // Its absence is stated by the type.
            (
                "smoothing-correction values",
                self.smoothing_correction_flat.as_deref().unwrap_or_default(),
                self.smoothing_correction_flat.as_ref().map_or(0, |_| square),
            ),
        ];
        for (what, values, expected) in numbers {
            if values.len() != expected {
                crate::bail_invalid_estim!(
                    "a saved multinomial model has {} {what}, expected {expected}",
                    values.len()
                );
            }
            if let Some(index) = values.iter().position(|value| !value.is_finite()) {
                crate::bail_invalid_estim!(
                    "number {index} of a saved multinomial model's {what} is {}",
                    values[index]
                );
            }
        }
        if self.lambdas_per_block.iter().any(|&count| count != penalties) {
            crate::bail_invalid_estim!(
                "a saved multinomial model names {penalties} penalties of a class, but its blocks \
                 have {:?}",
                self.lambdas_per_block,
            );
        }
        let mut names = self.lambda_labels.iter().chain([&self.training_table_kind]);
        if names.any(|name| name.trim().is_empty()) {
            crate::bail_invalid_estim!(
                "a saved multinomial model has a penalty or a kind of table without a name"
            );
        }
        if let Some(label) = self.training_class_index.iter().find(|&&label| label as usize > m) {
            crate::bail_invalid_estim!(
                "a saved multinomial model has the training label {label}, but {} classes",
                m + 1
            );
        }
        for span in &self.smooth_term_spans {
            if span.col_start >= span.col_end || span.col_end > self.p_per_class {
                crate::bail_invalid_estim!(
                    "multinomial smooth term {:?} spans columns {}..{} outside the {}-wide \
                     class block",
                    span.label,
                    span.col_start,
                    span.col_end,
                    self.p_per_class,
                );
            }
            let cells = span.width() * span.width();
            if span.structural_penalties.is_empty()
                || span.structural_penalties.iter().any(|penalty| {
                    penalty.len() != cells || penalty.iter().any(|value| !value.is_finite())
                })
            {
                crate::bail_invalid_estim!(
                    "multinomial smooth term {:?} must carry at least one finite {w}x{w} \
                     structural penalty",
                    span.label,
                    w = span.width(),
                );
            }
        }
        Ok(())
    }

    /// [`Self::training_design_flat`] as a matrix.
    pub fn training_design(&self) -> Result<Array2<f64>, EstimationError> {
        Array2::from_shape_vec(
            (self.training_rows, self.p_per_class),
            self.training_design_flat.clone(),
        )
        .map_err(|error| {
            EstimationError::InvalidInput(format!(
                "multinomial saved training design is inconsistent with n x P: {error}"
            ))
        })
    }

    /// A saved matrix over the stacked coefficients `θ[a·P + i] = β[i, a]`.
    fn joint_matrix(&self, name: &str, flat: &[f64]) -> Result<Array2<f64>, EstimationError> {
        let d = self.p_per_class * self.n_active_classes;
        Array2::from_shape_vec((d, d), flat.to_vec()).map_err(|error| {
            EstimationError::InvalidInput(format!(
                "the multinomial's saved {name} is not {d}x{d}: {error}"
            ))
        })
    }

    /// [`Self::joint_penalty_flat`] as a matrix.
    pub fn joint_penalty(&self) -> Result<Array2<f64>, EstimationError> {
        self.joint_matrix("joint penalty", &self.joint_penalty_flat)
    }

    /// [`Self::coefficients_flat`] as a matrix, a column for each active class.
    pub fn coefficients_active(&self) -> Result<Array2<f64>, EstimationError> {
        Array2::from_shape_vec(
            (self.p_per_class, self.n_active_classes),
            self.coefficients_flat.clone(),
        )
        .map_err(|error| {
            EstimationError::InvalidInput(format!(
                "multinomial saved coefficient payload is inconsistent with P x (K-1): {error}"
            ))
        })
    }

    /// [`Self::coefficient_covariance_flat`] as a matrix.
    pub fn coefficient_covariance(&self) -> Result<Array2<f64>, EstimationError> {
        self.joint_matrix("covariance", &self.coefficient_covariance_flat)
    }

    /// [`Self::smoothing_correction_flat`] as a matrix.
    pub fn smoothing_correction(&self) -> Result<Option<Array2<f64>>, EstimationError> {
        let flat = self.smoothing_correction_flat.as_ref();
        flat.map(|flat| self.joint_matrix("smoothing correction", flat)).transpose()
    }

    /// [`Self::coefficient_influence_flat`] as a matrix.
    pub fn coefficient_influence(&self) -> Result<Array2<f64>, EstimationError> {
        self.joint_matrix("influence", &self.coefficient_influence_flat)
    }

    /// The posterior mean of every class probability at new rows and its standard error under
    /// `mode`.
    ///
    /// `Conditional` is the posterior deviation at the selected smoothing
    /// ([`crate::multinomial_predictive`]). `SmoothingCorrected` adds what the estimated smoothing
    /// parameters contribute, by the law of total variance:
    ///
    /// ```text
    /// Var(p_c) = E_ρ[Var(p_c | ρ)] + Var_ρ(E[p_c | ρ]) ≈ Var(p_c | ρ̂) + gᵀ C g,   g = ∂p_c/∂θ,
    /// ```
    ///
    /// with `C` the [`Self::smoothing_correction`]. The mean moves with `ρ` through the mode, and
    /// `g` is taken there: the posterior mean differs from it by `O(1/n)`, which is beyond the
    /// order of the term. A model without a correction is refused in this mode.
    ///
    /// A row whose spread can't be computed says why and leaves the others theirs (#1082).
    pub fn predict_probabilities_with_se_in_mode(
        &self,
        x_new: ArrayView2<'_, f64>,
        mode: InferenceCovarianceMode,
    ) -> Result<(Array2<f64>, Vec<Result<Array1<f64>, MultinomialSpreadDecline>>), EstimationError>
    {
        let spread = self.predictive_spread_in_mode(x_new, mode)?;
        Ok((spread.mean, spread.standard_error))
    }

    /// [`Self::predict_probabilities_with_se_in_mode`] with the mass that the means miss.
    fn predictive_spread_in_mode(
        &self,
        x_new: ArrayView2<'_, f64>,
        mode: InferenceCovarianceMode,
    ) -> Result<PredictiveSpread, EstimationError> {
        let moments = self.predictive_moments(x_new, true)?;
        let conditional = predictive_standard_deviation(&moments)?;
        let standard_error = match mode {
            InferenceCovarianceMode::Conditional => conditional,
            InferenceCovarianceMode::SmoothingCorrected => {
                let correction = self.smoothing_correction()?.ok_or_else(|| {
                    EstimationError::InvalidInput(
                        "multinomial predict: the smoothing-corrected covariance was requested \
                         but this fit retained no ρ-uncertainty correction (no outer ρ curvature, \
                         or every ρ coordinate is railed and has no finite variance); ask for \
                         the conditional definition by name rather than receiving it unannounced"
                            .to_string(),
                    )
                })?;
                let smoothing_variance =
                    self.smoothing_variance_of_class_probability(x_new, correction.view())?;
                conditional
                    .into_iter()
                    .enumerate()
                    .map(|(row, spread)| {
                        spread.map(|mut deviation| {
                            for (class, value) in deviation.iter_mut().enumerate() {
                                *value = (*value * *value + smoothing_variance[[row, class]]).sqrt();
                            }
                            deviation
                        })
                    })
                    .collect()
            }
        };
        Ok(PredictiveSpread {
            mean: moments.class_mean,
            standard_error,
            mass_defect: moments.mass_defect,
        })
    }

    /// `gᵀ C g` for every row and class. The Jacobian is `g_c = u_c ⊗ x` with `u_c[a] = p_c(δ_ca −
    /// p_a)`, so a row costs one matrix `xᵀ C_ab x` over the active classes and a quadratic form in
    /// it for each class.
    fn smoothing_variance_of_class_probability(
        &self,
        x_new: ArrayView2<'_, f64>,
        correction: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, EstimationError> {
        let (m, k) = (self.n_active_classes, self.class_levels.len());
        if x_new.ncols() != self.p_per_class {
            crate::bail_invalid_estim!(
                "multinomial predict: design has {} columns, expected {}",
                x_new.ncols(),
                self.p_per_class,
            );
        }
        let forms = row_forms(x_new, correction, m);
        let logits = x_new.dot(&self.coefficients_active()?);
        let probabilities = MultinomialLogitLikelihood::with_classes(k)?.probabilities(logits.view());
        let variance = Array2::from_shape_fn((x_new.nrows(), k), |(row, class)| {
            let own = probabilities.row(row);
            let jacobian =
                Array1::from_shape_fn(m, |a| own[class] * (f64::from(class == a) - own[a]));
            jacobian.dot(&forms.index_axis(ndarray::Axis(0), row).dot(&jacobian))
        });
        if let Some(((row, class), _)) = variance.indexed_iter().find(|(_, value)| !value.is_finite()) {
            crate::bail_invalid_estim!(
                "the smoothing correction of class {class} is not finite at prediction row {row}"
            );
        }
        // `C = J V_ρ Jᵀ` is positive semidefinite, so what is below zero is the rounding of a
        // direction the correction doesn't reach.
        Ok(variance.mapv(|value| value.max(0.0)))
    }

    /// The coefficients, class after class.
    pub(crate) fn stacked_mode(&self) -> Result<Array1<f64>, EstimationError> {
        Ok(stacked(&self.coefficients_active()?))
    }

    /// The posterior moments of the class probabilities at new rows
    /// ([`crate::multinomial_predictive`]).
    fn predictive_moments(
        &self,
        x_new: ArrayView2<'_, f64>,
        want_second_moments: bool,
    ) -> Result<MultinomialPredictiveMoments, EstimationError> {
        let row_weights = self.training_weights.iter().zip(&self.prior_row_weights);
        MultinomialPredictiveModel {
            training_design: self.training_design()?.view(),
            row_weights: row_weights.map(|(own, prior)| own + prior).collect::<Array1<_>>().view(),
            joint_penalty: self.joint_penalty()?.view(),
            mode: self.stacked_mode()?.view(),
        }
        .predictive_moments(x_new, want_second_moments)
    }

    /// The score test of every smooth term (#1101, #3569): one row for each active class, whether
    /// the term moves that class' log-odds against the reference, and with three classes or more
    /// one for all of them together, whether it moves any probability. Everything else is nuisance.
    ///
    /// It is Lin's test ([`gam_terms::inference::smooth_score_test`]) on the stacked score. It
    /// never reads the `λ` of the term it tests, so a term smoothed to nothing gives an ordinary
    /// p-value. The dispersion is known, so the reference law is the exact weighted sum of `χ²₁`.
    ///
    /// The score is formed at the mode `θ̂` from `XᵀWz = Gθ̂ + ∇ℓ(θ̂)`, `G = XᵀWX`. `Hθ̂` would be
    /// the same only without the Jeffreys prior, whose mode is not stationary for `ℓ − ½θᵀS_λθ`
    /// (#2612).
    ///
    /// The joint row's variance component is `(I − 11ᵀ/K) ⊗ S_l`, as in the fitted penalty. Its
    /// inverse is the covariance of the contrasts of `K` independent class effects with the
    /// reference, so the test doesn't depend on which class that is.
    pub fn smooth_significance(
        &self,
    ) -> Result<Vec<MultinomialSmoothSignificance>, EstimationError> {
        use gam_terms::inference::smooth_score_test::{
            EffectPrior, ScoreTestScale, SmoothScoreTestInput, smooth_score_test,
        };

        if self.smooth_term_spans.is_empty() {
            return Ok(Vec::new());
        }
        let p = self.p_per_class;
        let m = self.n_active_classes;
        let k = self.class_levels.len();
        let d = p * m;
        let design = self.training_design()?;
        let penalty = self.joint_penalty()?;
        let theta = self.stacked_mode()?;
        let observed = one_hot(&self.training_class_index, k);
        let logits = design.dot(&self.coefficients_active()?);
        let (_, residual, curvature) = MultinomialLogitLikelihood::with_classes(k)?
            .with_row_weights(Array1::from(self.training_weights.clone()))?
            .value_gradient_hessian(logits.view(), observed.view())?;
        let information = dense_block_xtwx(design.view(), curvature.view(), None)?;
        let gradient = stacked(&design.t().dot(&residual));
        let hessian = &information + &penalty;
        let working_moment = information.dot(&theta) + &gradient;
        let influence = self.coefficient_influence()?;
        let edf_over = |indices: &mut dyn Iterator<Item = usize>| {
            indices.map(|i| influence[[i, i]]).sum::<f64>()
        };
        let test = |hessian: &Array2<f64>,
                    information: &Array2<f64>,
                    working_moment: ArrayView1<'_, f64>,
                    coeff_range: std::ops::Range<usize>,
                    structural_penalties: &[Array2<f64>]| {
            smooth_score_test(SmoothScoreTestInput {
                working_moment,
                penalized_hessian: hessian,
                weighted_gram: information,
                score_gram: information,
                coeff_range,
                prior: EffectPrior::Penalties(structural_penalties),
                // The saved model does not record which spans are random effects,
                // so a term one of them spans is refused, not misjudged.
                random_effects: &[],
                kept_prior: None,
                prior_uncertainty: None,
                scale: ScoreTestScale::Known { covariance_scale: 1.0 },
            })
            .map_err(PValueUnavailable::from)
        };

        let mut out = Vec::new();
        for span in &self.smooth_term_spans {
            let structural = span.structural_penalty_matrices()?;
            let width = span.width();
            for a in 0..m {
                let range = a * p + span.col_start..a * p + span.col_end;
                out.push(MultinomialSmoothSignificance {
                    contrast: MultinomialSmoothContrast::Class(self.class_levels[a].clone()),
                    term_label: span.label.clone(),
                    edf: edf_over(&mut range.clone()),
                    test: test(
                        &hessian,
                        &information,
                        working_moment.view(),
                        range,
                        &structural,
                    ),
                });
            }
            if m < 2 {
                continue;
            }
            // Gather the term's copies in every class into one trailing block,
            // class-major, so the joint test sees one contiguous range.
            let term_columns: Vec<usize> = (0..m)
                .flat_map(|a| (a * p + span.col_start)..(a * p + span.col_end))
                .collect();
            let order: Vec<usize> = (0..d)
                .filter(|i| !(span.col_start..span.col_end).contains(&(i % p)))
                .chain(term_columns.iter().copied())
                .collect();
            let permute_vector =
                |v: &Array1<f64>| order.iter().map(|&i| v[i]).collect::<Array1<f64>>();
            let permute_matrix = |matrix: &Array2<f64>| {
                Array2::from_shape_fn((d, d), |(r, c)| matrix[[order[r], order[c]]])
            };
            let class_contrast = centered_class_metric(m, k);
            let joint_structural: Vec<Array2<f64>> = structural
                .iter()
                .map(|local| kronecker_product(&class_contrast, local))
                .collect();
            let joint_moment = permute_vector(&working_moment);
            out.push(MultinomialSmoothSignificance {
                contrast: MultinomialSmoothContrast::Joint,
                term_label: span.label.clone(),
                edf: edf_over(&mut term_columns.iter().copied()),
                test: test(
                    &permute_matrix(&hessian),
                    &permute_matrix(&information),
                    joint_moment.view(),
                    d - m * width..d,
                    &joint_structural,
                ),
            });
        }
        Ok(out)
    }

    /// The human-readable multinomial summary: convergence, classes, the per-class slope norm with
    /// its REML λ and edf, and the table of the smooths' tests.
    pub fn summary_text(&self) -> Result<String, EstimationError> {
        self.validate()?;
        let p = self.p_per_class;
        let m = self.n_active_classes;
        let mut lines = vec![
            format!("MultinomialModel formula: {}", self.formula),
            format!(
                "  classes: {:?}  (reference = {:?})",
                self.class_levels, self.class_levels[self.reference_class_index]
            ),
            format!("  active classes (K-1): {m}"),
            format!("  coefficients per class (P): {p}"),
            format!("  total coefficients: {}", p * m),
            format!("  iterations: {}", self.iterations),
            format!("  deviance: {}", format_g(self.deviance, 6)),
            format!(
                "  penalized -log L: {}",
                format_g(self.penalized_neg_log_likelihood, 6)
            ),
        ];
        // Coefficients are row-major `(P, K-1)`, so column `a` is every `m`-th
        // entry starting at `a`.
        let mut lambda_offset = 0;
        for a in 0..m {
            let norm = self
                .coefficients_flat
                .iter()
                .skip(a)
                .step_by(m)
                .map(|coefficient| coefficient * coefficient)
                .sum::<f64>()
                .sqrt();
            let mut bits = vec![format!("‖β_a‖₂ = {}", format_g(norm, 4))];
            let n_lambda = self.lambdas_per_block[a];
            if n_lambda > 0 {
                let lambdas = self
                    .lambda_labels
                    .iter()
                    .zip(&self.lambdas[lambda_offset..lambda_offset + n_lambda])
                    .map(|(label, value)| format!("{label}: {}", format_g(*value, 4)))
                    .collect::<Vec<_>>();
                lambda_offset += n_lambda;
                bits.push(format!("λ = [{}]", lambdas.join(", ")));
            }
            bits.push(format!("edf = {}", format_g(self.edf_per_class[a], 4)));
            lines.push(format!(
                "    class {:?} vs ref: {}",
                self.class_levels[a],
                bits.join(", ")
            ));
        }
        let significance = self.smooth_significance()?;
        if !significance.is_empty() {
            lines.push("  smooth terms (variance-component score test):".to_string());
            lines.push(
                "    class                 term            edf   ref.df     score   p-value"
                    .to_string(),
            );
            for row in significance {
                let class: String = match &row.contrast {
                    MultinomialSmoothContrast::Class(label) => label.chars().take(20).collect(),
                    MultinomialSmoothContrast::Joint => "(all classes)".to_string(),
                };
                let term: String = row.term_label.chars().take(14).collect();
                let edf = format_g(row.edf, 3);
                match &row.test {
                    Ok(test) => lines.push(format!(
                        "    {class:<20} {term:<14} {edf:>6} {:>7} {:>9} {:>9}",
                        format_g(test.ref_df, 3),
                        format_g(test.statistic, 4),
                        format_g(test.p_value, 3),
                    )),
                    Err(reason) => lines.push(format!(
                        "    {class:<20} {term:<14} {edf:>6} {:>7} {:>9} {:>9}  ({})",
                        "-",
                        "-",
                        "-",
                        reason.label(),
                    )),
                }
            }
            for term in &self.resolved_termspec.smooth_terms {
                if let Some(placement) = term.basis.knot_placement() {
                    lines.push(format!("    {}: {}", term.name, placement.description()));
                }
            }
        }
        Ok(lines.join("\n"))
    }
}

/// `value` as Python's `format(value, f".{significant}g")` writes it.
fn format_g(value: f64, significant: usize) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    let scientific = format!("{value:.prec$e}", prec = significant - 1);
    let Some((mantissa, exponent)) = scientific.split_once('e') else {
        return scientific;
    };
    let Ok(exponent) = exponent.parse::<i32>() else {
        return scientific;
    };
    let strip = |text: &str| {
        if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            text.to_string()
        }
    };
    if exponent < -4 || exponent >= significant as i32 {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", strip(mantissa), exponent.unsigned_abs())
    } else {
        let precision = (significant as i32 - 1 - exponent) as usize;
        strip(&format!("{value:.precision$}"))
    }
}

/// The kind of a saved multinomial model.
pub const SAVED_MULTINOMIAL_KIND: &str = "multinomial";
/// The version of its saved form. Every change of [`MultinomialSavedModel`] raises it.
const SAVED_MULTINOMIAL_VERSION: u64 = 8;

impl MultinomialSavedModel {
    /// The columns a prediction reads.
    pub fn prediction_required_columns(&self) -> Result<BTreeSet<String>, String> {
        let parsed = parse_formula(&self.formula).map_err(|error| error.to_string())?;
        let mut columns = BTreeSet::new();
        parsed_term_column_names(&parsed.terms, &mut columns);
        Ok(columns)
    }

    /// The saved document of this model.
    pub fn to_saved_bytes(&self) -> Result<Vec<u8>, SavedModelError> {
        self.validate().map_err(inconsistent)?;
        saved_model_text(SAVED_MULTINOMIAL_KIND, SAVED_MULTINOMIAL_VERSION, self)
            .map(String::into_bytes)
    }

    /// The model in a saved document.
    pub fn from_saved_bytes(bytes: &[u8]) -> Result<Self, SavedModelError> {
        let model: Self =
            read_saved_model_bytes(bytes, SAVED_MULTINOMIAL_KIND, SAVED_MULTINOMIAL_VERSION)?;
        model.validate().map_err(inconsistent)?;
        Ok(model)
    }
}

fn inconsistent(error: EstimationError) -> SavedModelError {
    SavedModelError::Inconsistent {
        reason: error.to_string().into(),
    }
}

#[cfg(test)]
mod format_g_tests {
    use super::*;

    #[test]
    fn format_g_matches_python_general_format() {
        assert_eq!(format_g(1234.5678, 4), "1235");
        assert_eq!(format_g(9.9996, 4), "10");
        assert_eq!(format_g(0.5, 4), "0.5");
        assert_eq!(format_g(100.0, 3), "100");
        assert_eq!(format_g(1000.0, 3), "1e+03");
        assert_eq!(format_g(123456789.0, 6), "1.23457e+08");
        assert_eq!(format_g(0.0001, 4), "0.0001");
        assert_eq!(format_g(0.00001, 4), "1e-05");
        assert_eq!(format_g(0.0, 6), "0");
        assert_eq!(format_g(f64::NAN, 4), "nan");
    }
}

/// Which class effects a [`MultinomialSmoothSignificance`] row tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MultinomialSmoothContrast {
    /// Its effect on the log-odds of this class against the reference.
    Class(String),
    /// Its effect on every class at once, whichever is the reference.
    Joint,
}

/// One row of [`MultinomialSavedModel::smooth_significance`].
#[derive(Debug, Clone)]
pub struct MultinomialSmoothSignificance {
    pub contrast: MultinomialSmoothContrast,
    pub term_label: String,
    /// The trace of the influence matrix over the tested coefficients, for display.
    pub edf: f64,
    /// The score test, or why this row has none.
    pub test: Result<SmoothTestResult, PValueUnavailable>,
}

/// The class of every row: its level in the order of the schema, which is a function of the set of
/// levels and not of the order of the rows (#1319).
fn response_classes(
    data: &EncodedDataset,
    y_col: usize,
    response_name: &str,
    classes: usize,
) -> Result<Vec<u32>, EstimationError> {
    let class = |(row, code): (usize, &f64)| {
        let level = code.round();
        if level >= 0.0 && level < classes as f64 {
            return Ok(level as u32);
        }
        Err(EstimationError::InvalidInput(format!(
            "multinomial response '{response_name}' row {row} is {code}, which is none of its \
             {classes} classes"
        )))
    };
    data.values.column(y_col).iter().enumerate().map(class).collect()
}

/// The responses `Y` of [`MultinomialFamily`]: row `i` is one in the column of its class.
fn one_hot(classes: &[u32], k: usize) -> Array2<f64> {
    Array2::from_shape_fn((classes.len(), k), |(row, class)| {
        f64::from(classes[row] as usize == class)
    })
}

/// The terms of `formula` and their design on `data`, with the column, name and kind of the
/// response. What the softmax has no place for is refused here, for every frontend.
fn build_formula_design_for_multinomial(
    formula: &str,
    data: &EncodedDataset,
    config: &FitConfig,
) -> Result<
    (
        TermCollectionSpec,
        TermCollectionDesign,
        usize,
        String,
        ResponseColumnKind,
    ),
    EstimationError,
> {
    let parsed = parse_formula(formula).map_err(|err| {
        EstimationError::InvalidInput(format!(
            "multinomial fit: failed to parse formula {formula:?}: {err}"
        ))
    })?;
    crate::fit_orchestration::reject_survival_only_terms_for_nonsurvival(&parsed)
        .and_then(|()| {
            crate::fit_orchestration::reject_survival_only_config_for_nonsurvival(config)
        })
        .and_then(|()| {
            crate::fit_orchestration::reject_unrealized_precision_priors(
                config,
                "the multinomial family",
            )
        })
        .map_err(|err| EstimationError::InvalidInput(err.to_string()))?;
    // The softmax link is fixed and has no deviation to fit, so every link
    // spelling and a `linkwiggle(...)` are refused here, for every frontend,
    // rather than parsed and never read (gam#3298).
    crate::fit_orchestration::refuse_link_spellings(
        parsed.linkspec.as_ref(),
        config,
        "the multinomial family (its softmax link is fixed)",
    )
    .map_err(|err| EstimationError::InvalidInput(String::from(err)))?;
    if parsed.linkwiggle.is_some() {
        crate::bail_invalid_estim!(
            "linkwiggle(...) is not supported for the multinomial family: its softmax link is \
             fixed and has no deviation to fit"
        );
    }
    crate::fit_orchestration::check_smooths(&parsed, config)
        .map_err(|err| EstimationError::InvalidInput(String::from(err)))?;
    let col_map = data.column_map();
    let y_col = resolve_role_col(&col_map, &parsed.response, "response")
        .map_err(|err| EstimationError::InvalidInput(format!("multinomial fit: {err}")))?;
    let y_kind = crate::fit_orchestration::response_column_kind(data, y_col);
    let mut inference_notes = crate::fit_orchestration::FitNotes::default();
    let spec = build_termspec_with_geometry_and_overrides(
        &parsed.terms,
        data,
        &col_map,
        &mut inference_notes,
        &config.smooths,
        None,
    )
    .map_err(|err| {
        EstimationError::InvalidInput(format!("multinomial fit: build termspec: {err}"))
    })?;
    TermCollectionSpec::refuse_constrained_terms("a multinomial fit", [&spec])
        .map_err(EstimationError::InvalidInput)?;
    let design = build_term_collection_design(data.values.view(), &spec).map_err(|err| {
        EstimationError::InvalidInput(format!("multinomial fit: build design: {err}"))
    })?;
    if design.affine_offset.iter().any(|value| *value != 0.0) {
        crate::bail_invalid_estim!(
            "multinomial fit does not support non-zero smooth anchors: the reference-coded \
             softmax requires an explicit affine offset for every non-reference class"
        );
    }
    Ok((spec, design, y_col, parsed.response, y_kind))
}

fn scale_multinomial_formula_penalty(penalty: PenaltyMatrix, scale: f64) -> PenaltyMatrix {
    match penalty {
        PenaltyMatrix::Dense(matrix) => PenaltyMatrix::Dense(matrix.mapv(|v| v * scale)),
        PenaltyMatrix::Diagonal(diagonal) => {
            PenaltyMatrix::Diagonal(diagonal.mapv(|value| value * scale))
        }
        PenaltyMatrix::KroneckerFactored { left, right } => PenaltyMatrix::KroneckerFactored {
            left: left.mapv(|v| v * scale),
            right,
        },
        PenaltyMatrix::Blockwise {
            local,
            factor,
            col_range,
            total_dim,
        } => PenaltyMatrix::Blockwise {
            local: local.mapv(|v| v * scale),
            factor: factor.map(|factor| Arc::new(&*factor * scale.sqrt())),
            col_range,
            total_dim,
        },
        PenaltyMatrix::Labeled { label, inner } => PenaltyMatrix::Labeled {
            label,
            inner: Box::new(scale_multinomial_formula_penalty(*inner, scale)),
        },
        PenaltyMatrix::Fixed { log_lambda, inner } => PenaltyMatrix::Fixed {
            log_lambda,
            inner: Box::new(scale_multinomial_formula_penalty(*inner, scale)),
        },
    }
}

/// What [`fit_penalized_multinomial_formula`] fits. Every frontend builds it, so the defaults are
/// in [`Self::new`] alone. Of `config` the weights are used; what the softmax cannot use, such as
/// an offset or a noise formula, is refused.
#[derive(Clone, Copy)]
pub struct MultinomialFitRequest<'a> {
    pub data: &'a EncodedDataset,
    pub formula: &'a str,
    pub config: &'a FitConfig,
    /// Where the search for every smoothing parameter starts, as a multiple of the strength at which
    /// its penalty weighs as much as the rows do.
    pub init_lambda: f64,
    /// The most steps of that search. It ends on its own (#2817), and [`Self::new`] sets no limit;
    /// one set by the caller ends it without a fit.
    pub max_iter: usize,
    /// How closely the inner solve and the search meet their conditions, positive and finite. Each
    /// stops at the resolution of its own condition.
    pub tol: f64,
}

impl<'a> MultinomialFitRequest<'a> {
    /// The defaults of every frontend.
    pub fn new(data: &'a EncodedDataset, formula: &'a str, config: &'a FitConfig) -> Self {
        Self {
            data,
            formula,
            config,
            init_lambda: 1.0,
            max_iter: crate::custom_family::DEFAULT_CUSTOM_FAMILY_OUTER_MAX_ITER,
            tol: 1.0e-7,
        }
    }
}

/// A setting that the softmax cannot use is refused: to drop it would answer another question than
/// the one asked.
fn reject_unsupported_multinomial_config(config: &FitConfig) -> Result<(), EstimationError> {
    if config.offset_column.is_some() || config.noise_offset_column.is_some() {
        crate::bail_invalid_estim!(
            "multinomial fit does not support offset columns: a single offset column has no \
             canonical per-logit placement in the reference-coded softmax (offsets are per-class \
             linear-predictor quantities); remove the offset or fit per-class models"
        );
    }
    if config.noise_formula.is_some() {
        crate::bail_invalid_estim!(
            "noise_formula is not supported for the multinomial family: the softmax likelihood \
             has no dispersion predictor"
        );
    }
    if config.slope_formula.is_some() || config.z_column.is_some() {
        crate::bail_invalid_estim!(
            "slope_formula/z_column is not supported for the multinomial family"
        );
    }
    if config.expectile_tau.is_some() {
        crate::bail_invalid_estim!("expectile_tau requires the expectile family");
    }
    if config.negative_binomial_theta.is_some() {
        crate::bail_invalid_estim!(
            "negative_binomial_theta requires the negative-binomial family"
        );
    }
    if config.firth {
        crate::bail_invalid_estim!(
            "firth is not an option of the multinomial family: the Jeffreys prior is part of every \
             fit, on the coefficients that no smoothing reaches"
        );
    }
    if !matches!(
        config.frailty,
        crate::survival::lognormal_kernel::FrailtySpec::None
    ) {
        crate::bail_invalid_estim!("frailty is not supported for the multinomial family");
    }
    Ok(())
}

/// The weights of the rows, one each without a weight column. [`MultinomialFamily::new`] checks
/// them.
fn resolve_multinomial_row_weights(
    data: &EncodedDataset,
    config: &FitConfig,
) -> Result<Array1<f64>, EstimationError> {
    let Some(name) = config.weight_column.as_deref() else {
        return Ok(Array1::ones(data.values.nrows()));
    };
    let column = data.column_map().get(name).copied().ok_or_else(|| {
        EstimationError::InvalidInput(format!(
            "multinomial fit: weight column '{name}' not found in the dataset"
        ))
    })?;
    Ok(data.values.column(column).to_owned())
}

/// What [`fit_penalized_multinomial_formula`] builds before it solves. Diagnostics reach the same
/// objective at fixed smoothing parameters through it (#2349).
pub(crate) struct PenalizedMultinomialFormulaParts {
    pub(crate) family: MultinomialFamily,
    pub(crate) blocks: Vec<ParameterBlockSpec>,
    pub(crate) options: BlockwiseFitOptions,
    pub(crate) spec: TermCollectionSpec,
    pub(crate) design: TermCollectionDesign,
    pub(crate) class_levels: Vec<String>,
    /// See [`standardize_parametric_columns`].
    pub(crate) parametric_standardization: Vec<(usize, f64, f64)>,
    /// The design before that, in the units of the saved coefficients and of a prediction (#2612).
    pub(crate) raw_training_design: Array2<f64>,
    /// The class of every row, in `0..K`.
    pub(crate) training_class_index: Vec<u32>,
}

/// Centres and scales the unpenalized linear columns of `x` in place, and returns the column, centre
/// and scale of each.
///
/// A covariate in raw units, such as a body mass of 4,000 g, multiplies the condition number of the
/// Newton matrix by the square of its size, and the solve crawls (#715). No penalty reaches these
/// columns, so the change moves neither the criterion nor the predictor, and the coefficients are
/// taken back afterwards. A penalized column keeps its unit.
fn standardize_parametric_columns(
    design: &TermCollectionDesign,
    x: &mut Array2<f64>,
) -> Vec<(usize, f64, f64)> {
    let rows = x.nrows();
    let mut standardized = Vec::new();
    for col in design.linear_ranges.iter().flat_map(|(_, range)| range.clone()) {
        if design.penalties.iter().any(|penalty| penalty.col_range.contains(&col)) {
            continue;
        }
        let mut column = x.column_mut(col);
        let mean = column.sum() / rows as f64;
        let square = column.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>();
        let scale = (square / rows as f64).sqrt();
        // A spread inside the rounding of the mean is that of a constant: there is nothing to gain,
        // and the way back would divide by rounding.
        let largest = column.iter().fold(0.0_f64, |largest, v| largest.max(v.abs()));
        let rounding = gam_linalg::roundoff::accumulation_growth(rows + 1) * largest;
        if !(scale.is_finite() && scale > rounding) {
            continue;
        }
        // The intercept takes what a centre holds. Without one only the scale can move.
        let center = if design.intercept_range.is_empty() { 0.0 } else { mean };
        column.mapv_inplace(|v| (v - center) / scale);
        standardized.push((col, center, scale));
    }
    standardized
}

pub(crate) fn penalized_multinomial_formula_parts(
    request: &MultinomialFitRequest<'_>,
) -> Result<PenalizedMultinomialFormulaParts, EstimationError> {
    let MultinomialFitRequest {
        data,
        formula,
        config,
        init_lambda,
        max_iter,
        tol,
    } = *request;
    if !(init_lambda.is_finite() && init_lambda > 0.0) {
        crate::bail_invalid_estim!(
            "multinomial fit: init_lambda must be finite and > 0 (got {init_lambda})"
        );
    }
    if !(tol.is_finite() && tol > 0.0) {
        crate::bail_invalid_estim!("multinomial fit: tol must be finite and > 0 (got {tol})");
    }
    reject_unsupported_multinomial_config(config)?;
    let (raw_spec, design, y_col, response_name, y_kind) =
        build_formula_design_for_multinomial(formula, data, config)?;
    // The knots, factor levels and centres of a basis come from the training rows. Without them a
    // prediction would rebuild another basis from its own rows.
    let spec = freeze_term_collection_from_design(&raw_spec, &design)?;
    let class_levels = match y_kind {
        ResponseColumnKind::Categorical { levels } => levels,
        ResponseColumnKind::Binary => vec!["0".to_string(), "1".to_string()],
        ResponseColumnKind::Numeric => {
            crate::bail_invalid_estim!(
                "multinomial fit: response '{response_name}' is numeric, not categorical; \
                 use family='gaussian'/'binomial'/... or convert the column to a categorical type"
            );
        }
    };
    let k = class_levels.len();
    if k < 2 {
        crate::bail_invalid_estim!(
            "multinomial response '{response_name}' must have at least 2 categorical levels (got {k})"
        );
    }
    // A formula's front door reads a response of numbers as classes. A measurement then has a
    // class for every row, and nothing to learn about any of them.
    if k == data.values.nrows() {
        crate::bail_invalid_estim!(
            "multinomial fit: every row has a value of '{response_name}' of its own, so it is a \
             measurement and not a class; use family='gaussian' or another family for numbers"
        );
    }
    let training_class_index = response_classes(data, y_col, &response_name, k)?;
    let raw_training_design = design
        .design
        .try_to_dense_by_chunks("multinomial fit design")
        .map_err(EstimationError::InvalidInput)?;
    let mut x = raw_training_design.clone();
    let parametric_standardization = standardize_parametric_columns(&design, &mut x);
    let penalty_scale = multinomial_formula_penalty_scale(k);
    let penalties = design
        .penalties_as_penalty_matrix()
        .into_iter()
        .map(|penalty| scale_multinomial_formula_penalty(penalty, penalty_scale))
        .collect();
    let family = MultinomialFamily::new(
        one_hot(&training_class_index, k),
        resolve_multinomial_row_weights(data, config)?,
        k,
        Arc::new(x),
        Arc::new(penalties),
    )
    .map_err(EstimationError::InvalidInput)?
    .starting_in_balance(init_lambda);
    let blocks = family.build_block_specs();

    // ── Convergence controls (#715, #1082, #4053) ─────────────────────────────
    // The inner joint-Newton gets the framework's production cycle budget
    // (`DEFAULT_CUSTOM_FAMILY_INNER_MAX_CYCLES`): near the simplex boundary the
    // softmax Fisher weight `W = diag(p) − ppᵀ` collapses, the LM-damped solve
    // converges only geometrically, and capping it at the caller's `max_iter`
    // (=50) left every outer evaluation unconverged (#715). `max_iter` is the
    // OUTER search depth.
    //
    // The caller's `tol` is the convergence target of BOTH levels, exactly as on
    // the bounded custom-family route. Neither level is clamped by a constant:
    // each certificate already stops at its own problem's resolution, which is
    // what a constant tuned on one fixture was standing in for.
    //  - Inner: the KKT target is `max(tol·(1 + max(‖∇L‖∞, ‖Sβ‖∞)), band)`,
    //    `band` the residual's own rounding band (#2812, #2976), with the
    //    returned-mode settling certificate (#2977) at the stall. A
    //    near-separable fit whose residual sits in its rounding band certifies
    //    there; one whose residual sits above it is not stationary, and no
    //    looser constant makes it so.
    //  - Outer: the per-coordinate stationarity bands `tol·(1 + s_j)` with
    //    their arithmetic floor, and the Newton-decrement certificate against
    //    the criterion's statistical resolution `τ_stat = 1/(2n)` (#2954) — the
    //    certificate that ends a search on a flat REML ridge, where a
    //    relative-cost plateau would only have declared it ended.
    let outer_max_iter = max_iter.max(1);
    let inner_tol = tol;
    let outer_tol = tol;

    let options = BlockwiseFitOptions {
        inner_max_cycles: crate::custom_family::DEFAULT_CUSTOM_FAMILY_INNER_MAX_CYCLES,
        inner_tol,
        outer_max_iter,
        outer_tol,
        // The design/penalty spectrum determines the smoothing domain. A
        // sample-count floor changes the statistical fit and is not a prior.
        rho_lower_bound: None,
        // #1101: compute the joint Laplace posterior covariance `H⁻¹` (and the
        // influence matrix `F = H⁻¹ X'WX`) at the converged mode so the saved
        // model can surface delta-method per-class probability standard errors
        // and Wald smooth-term p-values. The driver factorizes the penalized
        // Hessian during the inner solve regardless; this only asks it to keep
        // and invert the factor instead of discarding it.
        compute_covariance: true,
        ..BlockwiseFitOptions::default()
    };
    Ok(PenalizedMultinomialFormulaParts {
        family,
        blocks,
        options,
        spec,
        design,
        class_levels,
        parametric_standardization,
        raw_training_design,
        training_class_index,
    })
}

/// `S_λ = Σ_s λ_s M_s` at the selected smoothing parameters. A model without a penalty selects none
/// and has the zero matrix.
///
/// The specs are in the basis of the fit, whose linear columns are standardized. No penalty reaches
/// those, so the matrix belongs to the raw design as well.
fn selected_joint_penalty(
    joint_specs: &[gam_problem::JointPenaltySpec],
    joint_log_lambdas: Option<&Array1<f64>>,
    dimension: usize,
) -> Result<Array2<f64>, EstimationError> {
    let selected = joint_log_lambdas.map_or(0, |values| values.len());
    if selected != joint_specs.len() {
        crate::bail_invalid_estim!(
            "multinomial REML selected {selected} smoothing parameters for {} penalties",
            joint_specs.len(),
        );
    }
    let mut total = Array2::<f64>::zeros((dimension, dimension));
    for (spec, log_lambda) in joint_specs.iter().zip(joint_log_lambdas.into_iter().flatten()) {
        total.scaled_add(log_lambda.exp(), &spec.matrix);
    }
    Ok(total)
}

/// Fits the formula and returns the model that predicts, saves and summarises.
///
/// There is one objective for all data: the likelihood, the smoothing, and the Jeffreys prior on the
/// coefficients that no smoothing reaches
/// ([`crate::custom_family::CustomFamily::jeffreys_span_basis`]). Where a covariate separates the classes the likelihood
/// alone has no maximum along such a coefficient, whatever the smoothing parameters are, and the
/// prior gives it one (#715, #2612). Elsewhere the prior weighs half an observation of each class.
pub fn fit_penalized_multinomial_formula(
    request: &MultinomialFitRequest<'_>,
) -> Result<MultinomialSavedModel, EstimationError> {
    let invalid = |error: crate::fit_orchestration::WorkflowError| {
        EstimationError::InvalidInput(error.to_string())
    };
    let rows = crate::fit_orchestration::drop_zero_weight_rows(request.data, request.config)
        .map_err(invalid)?;
    let automatic = crate::fit_orchestration::expand_automatic_fit_formula(
        request.formula,
        &rows,
        request.config,
    )
    .map_err(invalid)?;
    let request = &MultinomialFitRequest {
        data: &rows,
        formula: &automatic.formula,
        ..*request
    };
    let PenalizedMultinomialFormulaParts {
        family,
        blocks,
        options,
        spec,
        design,
        class_levels,
        parametric_standardization,
        raw_training_design,
        training_class_index,
    } = penalized_multinomial_formula_parts(request)?;
    let MultinomialFitRequest {
        data,
        formula,
        config,
        ..
    } = *request;
    let m = family.active_classes();
    let n_penalty_components = family.penalties.len();
    let joint_specs = family.class_penalty_specs().map_err(EstimationError::InvalidInput)?;
    let fit = fit_custom_family_with_rho_prior(
        &family,
        &blocks,
        &options,
        gam_problem::RhoPrior::Flat,
    )
    .map_err(EstimationError::CustomFamily)?;
    let prior_row_weights = family
        .jeffreys_row_weights(&blocks, &fit.block_states)
        .map_err(EstimationError::InvalidInput)?;

    // ── Repack coefficients (P, K-1) from per-block β vectors ─────────────
    if fit.blocks.len() != m {
        crate::bail_invalid_estim!(
            "multinomial REML: expected {m} fitted blocks (K-1), got {}",
            fit.blocks.len()
        );
    }
    let p_per_class = fit.blocks[0].beta.len();
    let mut standardized = Array2::<f64>::zeros((p_per_class, m));
    for (a, block) in fit.blocks.iter().enumerate() {
        if block.beta.len() != p_per_class {
            crate::bail_invalid_estim!(
                "multinomial REML: block {a} has {} coefs, expected {p_per_class}",
                block.beta.len()
            );
        }
        standardized.column_mut(a).assign(&block.beta);
    }
    // The fit ran on parametric columns `(x − center)/scale`, and the prediction reads the columns
    // `x`. So a slope is divided by its scale and the intercept takes what the centres held: with
    // `A` below, `β_raw = A·β` in each class and `Cov_raw = (I ⊗ A)·Cov·(I ⊗ A)ᵀ`. `A` is the
    // identity in every penalized column.
    let mut to_raw = Array2::<f64>::eye(p_per_class);
    for &(col, center, scale) in &parametric_standardization {
        to_raw[[col, col]] = 1.0 / scale;
        if let Some(intercept) = design.intercept_range.clone().next() {
            to_raw[[intercept, col]] = -center / scale;
        }
    }
    let coefficients_active = to_raw.dot(&standardized);
    let expected_joint = p_per_class * m;
    let selected_log_lambdas = fit.artifacts.joint_log_lambdas.as_ref();
    let joint_penalty =
        selected_joint_penalty(&joint_specs, selected_log_lambdas, expected_joint)?;
    // The influence matrix is `F = I − H⁻¹S_λ` with the covariance of the fit for `H⁻¹`, and its
    // trace over a class's coefficients is the class's degrees of freedom. The smoothing couples the
    // classes (#1587): the specs stand term after term, each with one per class or, for two
    // classes, one for both.
    let covariance = fit
        .covariance_conditional
        .as_ref()
        .filter(|c| c.dim() == (expected_joint, expected_joint))
        .ok_or_else(|| {
            EstimationError::InvalidInput(format!(
                "multinomial REML converged without the required {expected_joint}x{expected_joint} \
                 joint posterior covariance"
            ))
        })?;
    let selected: Vec<f64> =
        selected_log_lambdas.into_iter().flatten().map(|value| value.exp()).collect();
    let shrinkage: Vec<Array2<f64>> =
        joint_specs.iter().map(|spec| covariance.dot(&spec.matrix)).collect();
    let mut influence = Array2::<f64>::eye(expected_joint);
    for (&lambda, shrunk) in selected.iter().zip(&shrinkage) {
        influence.scaled_add(-lambda, shrunk);
    }
    let mut lambdas = Vec::with_capacity(m * n_penalty_components);
    let mut edf_per_penalty = Vec::with_capacity(m * n_penalty_components);
    let mut edf_per_class = Vec::with_capacity(m);
    let range = |edf: f64| edf.clamp(0.0, p_per_class as f64);
    for a in 0..m {
        let mut of_class = 0.0;
        for t in 0..n_penalty_components {
            let per_term = joint_specs.len() / n_penalty_components;
            let mut of_term = 0.0;
            for s in t * per_term..(t + 1) * per_term {
                let own = (a * p_per_class..(a + 1) * p_per_class).map(|i| shrinkage[s][[i, i]]);
                of_term += selected[s] * own.sum::<f64>();
            }
            of_class += of_term;
            // The rank comes from the nullity the spec measured, so it is that of
            // the penalty's log-determinant. One spec for both classes has the
            // term's rank in each.
            let first = &joint_specs[t * per_term];
            let copies = if per_term > 1 { 1 } else { m };
            let rank = (expected_joint - first.nullspace_dim) as f64 / copies as f64;
            edf_per_penalty.push(range(rank - of_term));
            lambdas.push(selected[t * per_term + if per_term > 1 { a } else { 0 }]);
        }
        edf_per_class.push(range(p_per_class as f64 - of_class));
    }
    let coefficients_flat: Vec<f64> = coefficients_active.iter().copied().collect();

    // The covariance and the smoothing correction beside it are published in raw units, so that they
    // add up and belong to the raw coefficients. The influence matrix stays in the basis of the fit,
    // since its penalized columns are the same in both.
    let joint_to_raw = kronecker_product(&Array2::eye(m), &to_raw);
    let to_raw_units = |matrix: &Array2<f64>| -> Vec<f64> {
        joint_to_raw.dot(matrix).dot(&joint_to_raw.t()).iter().copied().collect()
    };
    let coefficient_covariance_flat = to_raw_units(covariance);
    // `C = J·Var(ρ̂)·Jᵀ` for the estimated smoothing parameters (#2346). Where the fit has none the
    // intervals say that they are conditional.
    let smoothing_correction_flat = fit.inference.as_ref().and_then(|info| {
        info.smoothing_correction
            .as_ref()
            .filter(|c| c.nrows() == expected_joint && c.ncols() == expected_joint)
            .map(|c| to_raw_units(c))
    });
    // Per-(smooth term) coefficient span within a single class block, deduped by
    // col_range: the #561 double-penalty migration emits two penalty blocks per
    // term sharing one col_range, and both are the term's structural penalties,
    // one variance component each in the score test.
    let mut smooth_term_spans: Vec<MultinomialSmoothTermSpan> = Vec::new();
    for (pen_idx, bp) in design.penalties.iter().enumerate() {
        let col_start = bp.col_range.start;
        let col_end = bp.col_range.end;
        if col_start >= col_end || col_end > p_per_class {
            continue;
        }
        let width = col_end - col_start;
        if bp.local.dim() != (width, width) {
            crate::bail_invalid_estim!(
                "multinomial penalty {pen_idx} on columns {col_start}..{col_end} is not a \
                 {width}x{width} block"
            );
        }
        let structural: Vec<f64> = bp.local.iter().copied().collect();
        if let Some(span) = smooth_term_spans
            .iter_mut()
            .find(|s| s.col_start == col_start && s.col_end == col_end)
        {
            span.structural_penalties.push(structural);
            continue;
        }
        let label = design
            .penaltyinfo
            .get(pen_idx)
            .and_then(|info| info.termname.clone())
            .unwrap_or_else(|| format!("s{pen_idx}"));
        smooth_term_spans.push(MultinomialSmoothTermSpan {
            label,
            col_start,
            col_end,
            structural_penalties: vec![structural],
        });
    }

    // One label per penalty and not per term: the two penalties of a term have a strength each
    // (#1544).
    let lambda_labels: Vec<String> = design
        .penalties
        .iter()
        .enumerate()
        .map(|(pen_idx, _)| penalty_component_label(design.penaltyinfo.get(pen_idx), pen_idx))
        .collect();

    let model = MultinomialSavedModel {
        formula: formula.to_string(),
        inference_notes: automatic.notes,
        reference_class_index: class_levels.len() - 1,
        class_levels,
        resolved_termspec: spec,
        coefficients_flat,
        p_per_class,
        n_active_classes: m,
        training_schema: data.schema.clone(),
        training_table_kind: config.training_table_kind.clone(),
        lambdas,
        lambdas_per_block: vec![n_penalty_components; m],
        iterations: fit.inner_cycles,
        penalized_neg_log_likelihood: -fit.log_likelihood + 0.5 * fit.stable_penalty_term,
        deviance: -2.0 * fit.log_likelihood,
        edf_per_class,
        edf_per_penalty,
        coefficient_covariance_flat,
        smoothing_correction_flat,
        coefficient_influence_flat: influence.iter().copied().collect(),
        smooth_term_spans,
        training_rows: raw_training_design.nrows(),
        training_design_flat: raw_training_design.iter().copied().collect(),
        training_class_index,
        training_weights: family.weights.to_vec(),
        prior_row_weights: prior_row_weights.to_vec(),
        joint_penalty_flat: joint_penalty.iter().copied().collect(),
        lambda_labels,
    };
    model.validate()?;
    Ok(model)
}

/// Visits the predict-time design of `data` in blocks of rows, so a long table holds one block of
/// it at a time. Every multinomial predict path reads its rows here.
///
/// Columns are matched **by name** and factor levels **by label**, so the predict frame need not
/// reproduce the training column order, carry the response column, or hold every training level. A
/// level the fit has not seen is refused, except in a `group()` term, where it has no deviation.
fn for_each_predict_design_block(
    model: &MultinomialSavedModel,
    data: &EncodedDataset,
    mut visit: impl FnMut(std::ops::Range<usize>, ArrayView2<'_, f64>) -> Result<(), EstimationError>,
) -> Result<(), EstimationError> {
    // Only the columns a term reads are taken and encoded: the response and any
    // other column of the new table may be absent or hold anything (issue #803).
    let schema = &model.training_schema;
    let available = data.column_map();
    let mut read = Vec::<usize>::new();
    let realigned = model.resolved_termspec.remap_feature_columns(
        |index| -> Result<usize, EstimationError> {
            let column = schema.columns.get(index).ok_or_else(|| {
                EstimationError::InvalidInput(format!(
                    "multinomial predict: saved training column index {index} is out of bounds \
                     for {} training columns",
                    schema.columns.len()
                ))
            })?;
            let source = resolve_role_col(&available, &column.name, "feature")
                .map_err(|err| EstimationError::InvalidInput(err.to_string()))?;
            Ok(read.iter().position(|&seen| seen == source).unwrap_or_else(|| {
                read.push(source);
                read.len() - 1
            }))
        },
    )?;
    let selected = EncodedDataset {
        headers: read.iter().map(|&column| data.headers[column].clone()).collect(),
        values: data.values.select(ndarray::Axis(1), &read),
        schema: DataSchema {
            columns: read.iter().map(|&column| data.schema.columns[column].clone()).collect(),
        },
        column_kinds: read.iter().map(|&column| data.column_kinds[column]).collect(),
    };
    let specs = [&model.resolved_termspec];
    let training_headers: Vec<String> =
        schema.columns.iter().map(|column| column.name.clone()).collect();
    let policy = UnseenCategoryPolicy::encode_unknown_for_columns(random_effect_group_columns(
        &specs,
        &training_headers,
    ));
    let refuse =
        |err: DataError| EstimationError::InvalidInput(format!("multinomial predict: {err}"));
    let frame = project_encoded_to_schema(selected, schema, &policy).map_err(refuse)?;
    if let Some(unseen) = unseen_numeric_factor_levels(
        &specs,
        &training_headers,
        schema,
        &frame.headers,
        frame.values.view(),
    )
    .into_iter()
    .next()
    {
        return Err(refuse(unseen));
    }
    let rows = frame.values.nrows();
    let block_rows = gam_runtime::resource::prediction_chunk_rows(
        model.p_per_class * model.n_active_classes,
        model.n_active_classes,
        rows,
    );
    for start in (0..rows).step_by(block_rows) {
        let block = start..(start + block_rows).min(rows);
        let values = frame.values.slice(ndarray::s![block.clone(), ..]);
        let design = build_term_collection_design(values, &realigned).map_err(|err| {
            EstimationError::InvalidInput(format!(
                "multinomial predict: rebuild design from saved termspec: {err}"
            ))
        })?;
        if design.affine_offset.iter().any(|value| *value != 0.0) {
            crate::bail_invalid_estim!(
                "multinomial predict does not support non-zero smooth anchors: the saved \
                 reference-coded softmax has no per-class affine offset channel"
            );
        }
        let x_dense = design
            .design
            .try_to_dense_by_chunks("multinomial predict design")
            .map_err(EstimationError::InvalidInput)?;
        if x_dense.ncols() != model.p_per_class {
            crate::bail_invalid_estim!(
                "multinomial predict: predict design has {} cols, saved model expects {}",
                x_dense.ncols(),
                model.p_per_class
            );
        }
        visit(block, x_dense.view())?;
    }
    Ok(())
}

/// The posterior mean of every class probability for the rows of `data`, `(N, K)`. It needs the
/// columns that the terms read, by name and in any order, and no response. The mean is not the
/// softmax averaged over the Laplace normal ([`crate::multinomial_predictive`], #2612).
pub fn predict_multinomial_formula(
    model: &MultinomialSavedModel,
    data: &EncodedDataset,
) -> Result<Array2<f64>, EstimationError> {
    model.validate()?;
    let mut mean = Array2::<f64>::zeros((data.values.nrows(), model.class_levels.len()));
    for_each_predict_design_block(model, data, |block, design| {
        // The mean alone skips the `K(K+1)/2` augmented solves per row of the second moments.
        let moments = model.predictive_moments(design, false)?;
        mean.slice_mut(ndarray::s![block, ..]).assign(&moments.class_mean);
        Ok(())
    })?;
    Ok(mean)
}

/// Draw `n_draws` posterior-predictive class assignments for every row of `data` (#1101): each from
/// `Categorical(E[softmax(η) | data])`, so coefficient uncertainty is integrated before the
/// categorical noise is added. Returns an `(n_draws, N)` matrix of indices into
/// `model.class_levels`, deterministic in `seed`.
pub fn posterior_predict_multinomial_formula(
    model: &MultinomialSavedModel,
    data: &EncodedDataset,
    n_draws: usize,
    seed: u64,
) -> Result<Array2<u32>, EstimationError> {
    if n_draws == 0 {
        crate::bail_invalid_estim!("multinomial replicates: n_draws must be >= 1");
    }
    use rand::{RngExt, SeedableRng};
    let probabilities = predict_multinomial_formula(model, data)?;
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut draws = Array2::<u32>::zeros((n_draws, probabilities.nrows()));
    for mut draw in draws.rows_mut() {
        for (chosen, row) in draw.iter_mut().zip(probabilities.rows()) {
            // The first class whose cumulative probability passes the draw; the reference class
            // takes what rounding leaves over.
            let uniform: f64 = rng.random();
            let mut cumulative = 0.0;
            let passed = row.iter().position(|&probability| {
                cumulative += probability;
                uniform < cumulative
            });
            *chosen = passed.unwrap_or(row.len() - 1) as u32;
        }
    }
    Ok(draws)
}

/// Why a row has no standard errors (#1082): at `class` the variance `E[p²] − E[p]²` is negative by
/// more than its own rounding, so the two moments disagree by more than the spread, and a zero
/// would be false. Other rows keep theirs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultinomialSpreadDecline {
    pub class: usize,
    pub variance: f64,
    pub envelope: f64,
}

impl std::fmt::Display for MultinomialSpreadDecline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "class {} has negative probability variance {:e} beyond the row's backward-error \
             envelope {:e}",
            self.class, self.variance, self.envelope
        )
    }
}

/// Why a row has no interval (#1082). Its mean and the other rows stand.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MultinomialIntervalDecline {
    /// The means of the row miss one by more than `α`, so nothing can be said about `1 − α` of its
    /// posterior.
    MassDefectExceedsAlpha { mass_defect: f64, alpha: f64 },
    /// It has no standard errors.
    SpreadDeclined(MultinomialSpreadDecline),
}

impl std::fmt::Display for MultinomialIntervalDecline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MassDefectExceedsAlpha { mass_defect, alpha } => write!(
                f,
                "its missing predictive mass {mass_defect:e} exceeds α = {alpha:e}, so no \
                 (1 − α) interval can be certified"
            ),
            Self::SpreadDeclined(spread) => write!(f, "{spread}"),
        }
    }
}

/// Means and standard errors of a block of rows.
struct PredictiveSpread {
    mean: Array2<f64>,
    standard_error: Vec<Result<Array1<f64>, MultinomialSpreadDecline>>,
    mass_defect: Array1<f64>,
}

#[derive(Debug, Clone)]
pub struct MultinomialPredictionIntervals {
    pub mean: Array2<f64>,
    pub standard_error: Array2<f64>,
    pub mean_lower: Array2<f64>,
    pub mean_upper: Array2<f64>,
    pub level: f64,
    /// What the spread covers ([`MultinomialSavedModel::predict_probabilities_with_se_in_mode`]).
    pub covariance_source: InferenceCovarianceMode,
    /// By how much the means of each row missed one before they were scaled, which measures their
    /// error ([`crate::multinomial_predictive::MultinomialPredictiveMoments::mass_defect`]).
    pub mass_defect: Array1<f64>,
    /// The reason at every row without an interval. Its standard errors and limits are NaN.
    pub declined: Vec<Option<MultinomialIntervalDecline>>,
}

/// Central posterior intervals about the posterior mean of every class probability. They cover the
/// uncertainty of the smoothing parameters where the fit has it.
///
/// The limits are `expit(logit(m) ± z·sd/(m(1 − m)))`, as in every mean band of a nonlinear link. A
/// symmetric band `m ± z·sd` cut at zero and one would be wrong where a probability is near its
/// end: the posterior is skewed there, and what the cut takes away is missing from the level.
pub fn predict_multinomial_formula_with_intervals(
    model: &MultinomialSavedModel,
    data: &EncodedDataset,
    level: f64,
) -> Result<MultinomialPredictionIntervals, EstimationError> {
    let source = if model.smoothing_correction_flat.is_some() {
        InferenceCovarianceMode::SmoothingCorrected
    } else {
        InferenceCovarianceMode::Conditional
    };
    predict_multinomial_formula_with_intervals_in_mode(model, data, level, source)
}

/// [`predict_multinomial_formula_with_intervals`] with a named covariance.
pub fn predict_multinomial_formula_with_intervals_in_mode(
    model: &MultinomialSavedModel,
    data: &EncodedDataset,
    level: f64,
    covariance_source: InferenceCovarianceMode,
) -> Result<MultinomialPredictionIntervals, EstimationError> {
    if !(level.is_finite() && level > 0.0 && level < 1.0) {
        crate::bail_invalid_estim!(
            "multinomial prediction interval level must be finite and in (0, 1), got {level}"
        );
    }
    model.validate()?;
    let z = gam_math::probability::standard_normal_quantile(0.5 + 0.5 * level)
        .map_err(EstimationError::InvalidInput)?;
    let alpha = 1.0 - level;
    let rows = data.values.nrows();
    let unpublished = Array2::<f64>::from_elem((rows, model.class_levels.len()), f64::NAN);
    let mut out = MultinomialPredictionIntervals {
        mean: unpublished.clone(),
        standard_error: unpublished.clone(),
        mean_lower: unpublished.clone(),
        mean_upper: unpublished,
        level,
        covariance_source,
        mass_defect: Array1::zeros(rows),
        declined: Vec::with_capacity(rows),
    };
    for_each_predict_design_block(model, data, |block, design| {
        let spread = model.predictive_spread_in_mode(design, covariance_source)?;
        out.mean.slice_mut(ndarray::s![block.clone(), ..]).assign(&spread.mean);
        out.mass_defect.slice_mut(ndarray::s![block.clone()]).assign(&spread.mass_defect);
        for (row, deviations) in block.zip(&spread.standard_error) {
            let mass_defect = out.mass_defect[row];
            out.declined.push(match deviations {
                Err(decline) => Some(MultinomialIntervalDecline::SpreadDeclined(*decline)),
                Ok(_) if mass_defect > alpha => {
                    Some(MultinomialIntervalDecline::MassDefectExceedsAlpha { mass_defect, alpha })
                }
                Ok(deviations) => {
                    for (class, &deviation) in deviations.iter().enumerate() {
                        let (lower, upper) =
                            log_odds_interval(out.mean[[row, class]], deviation, z);
                        out.standard_error[[row, class]] = deviation;
                        out.mean_lower[[row, class]] = lower;
                        out.mean_upper[[row, class]] = upper;
                    }
                    None
                }
            });
        }
        Ok(())
    })?;
    Ok(out)
}

/// `expit(logit(m) ± z·sd/(m(1 − m)))`, where `m(1 − m)` is the slope of `expit` at the mean `m`. A
/// mean that is zero or one has no log-odds, and gets the band `m ± z·sd` within `[0, 1]`.
fn log_odds_interval(mean: f64, standard_error: f64, z: f64) -> (f64, f64) {
    if !(mean.is_finite() && standard_error.is_finite()) || standard_error <= 0.0 {
        return (mean, mean);
    }
    let jacobian = mean * (1.0 - mean);
    if !(mean > 0.0 && mean < 1.0) || jacobian <= f64::MIN_POSITIVE {
        return (
            (mean - z * standard_error).clamp(0.0, 1.0),
            (mean + z * standard_error).clamp(0.0, 1.0),
        );
    }
    let center = (mean / (1.0 - mean)).ln();
    let half_width = z * standard_error / jacobian;
    let expit = |value: f64| -> f64 {
        if value >= 0.0 {
            1.0 / (1.0 + (-value).exp())
        } else {
            let e = value.exp();
            e / (1.0 + e)
        }
    };
    (expit(center - half_width), expit(center + half_width))
}

#[cfg(test)]
mod formula_fit_tests {
    use super::*;

    #[test]
    fn formula_penalty_scale_tracks_softmax_fisher_curvature() {
        assert!(
            (multinomial_formula_penalty_scale(2) - 0.5).abs() < 1.0e-12,
            "binary-logit neutral-simplex curvature scale should remain at 1/2"
        );
        assert!(
            (multinomial_formula_penalty_scale(3) - 4.0 / 9.0).abs() < 1.0e-12,
            "three-class softmax penalties should be calibrated to 2*(K-1)/K^2"
        );
        assert!(
            multinomial_formula_penalty_scale(5) < multinomial_formula_penalty_scale(3),
            "active-class Fisher curvature decreases as the simplex gains classes"
        );
    }

}

#[cfg(test)]
mod formula_outer_derivatives_3201_tests;
