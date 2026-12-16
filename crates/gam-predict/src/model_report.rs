//! The report of a saved model: the card of what the model records, and the diagnostics a table of
//! observed rows adds. `gam report` and gamfit's `Model.report` render the same one.

use crate::alo::{
    SavedAloObservations, SavedModelAloDiagnostics, compute_saved_model_alo, saved_alo_input,
};
use crate::table::{PredictOptions, predict_table};
use gam_data::EncodedDataset;
use gam_linalg::roundoff::accumulation_growth;
use gam_math::probability::{inverse_gaussian_cdf, standard_normal_quantile};
use gam_models::fit_orchestration::is_binary_response;
use gam_models::inference::model::{
    FittedModel, PredictModelClass, saved_lambdas_index_rebuilt_layout,
};
use gam_models::inference::saved_summary::saved_model_report_input;
use gam_models::survival::predict::{resolve_termspec_for_prediction, saved_fit_result};
use gam_models::report::{
    AloData, AloRow, CalibrationData, ContinuousOrderRow, DiagnosticsInput, MeasureJetSpectrumRow,
    ReportInput, ResidualDiagnostics, SmoothPlotData,
};
use gam_solve::estimate::{
    ContinuousSmoothnessOrderStatus, SummaryBlockOffset, smooth_term_summary_rows,
};
use gam_solve::model_types::UnifiedFitResult;
use gam_problem::ResponseFamily;
use gam_terms::basis::{BasisMetadata, PenaltySource};
use gam_terms::smooth::{
    SmoothBasisSpec, TermCollectionDesign, TermCollectionSpec, build_term_collection_design,
    term_collection_has_nonzero_anchor,
};
use ndarray::{Array1, ArrayView1, s};
use rand::{RngExt, SeedableRng, rngs::StdRng};
use statrs::distribution::{
    Beta, ContinuousCDF, Discrete, DiscreteCDF, Gamma, NegativeBinomial, Poisson, StudentsT,
};

/// The report card of `model`, named `label` on the page, with the diagnostics of the rows of
/// `table`. What a model has no diagnostic for is left out, with the reason among the notes.
pub fn saved_model_report(
    model: &FittedModel,
    label: String,
    table: Option<&EncodedDataset>,
) -> Result<ReportInput, String> {
    let mut report = saved_model_report_input(model, label)?;
    let Some(table) = table else {
        let note = "No data provided: diagnostics and smooth plots are omitted.";
        report.notes.push(note.to_string());
        return Ok(report);
    };
    let observed = match SavedAloObservations::read(model, table) {
        Ok(observed) => observed,
        Err(error) => {
            report.notes.push(format!("Diagnostics unavailable: {error}"));
            return Ok(report);
        }
    };
    let alo = saved_alo_input(model, table)
        .and_then(|input| {
            compute_saved_model_alo(model, &input, &observed).map_err(|error| error.to_string())
        })
        .and_then(alo_rows);
    match alo {
        Ok(alo) => report.alo = Some(alo),
        Err(error) => report.notes.push(format!("ALO diagnostics unavailable: {error}")),
    }
    let class = model.predict_model_class();
    match class {
        PredictModelClass::BernoulliMarginalSlope => {
            add_residuals(&mut report, model, table, &observed, &ResponseFamily::Binomial)?;
        }
        PredictModelClass::Standard | PredictModelClass::BinomialLocationScale => {
            let family = model.likelihood();
            let rows = add_residuals(&mut report, model, table, &observed, &family.response)?;
            if let Some(rows) = rows
                && family.is_gaussian_identity()
            {
                report.r_squared = weighted_r_squared(&rows)?;
            }
            if model.resolved_termspec.is_some() {
                add_smooths(&mut report, model, table)?;
            }
        }
        PredictModelClass::GaussianLocationScale
        | PredictModelClass::DispersionLocationScale
        | PredictModelClass::TransformationNormal
        | PredictModelClass::Survival => {}
    }
    Ok(report)
}

fn alo_rows(alo: SavedModelAloDiagnostics) -> Result<AloData, String> {
    let diagnostics = alo.diagnostics;
    let rows = (0..diagnostics.leverage.len())
        .map(|index| {
            let row = AloRow {
                index,
                leverage: diagnostics.leverage[index],
                eta_tilde: diagnostics.eta_tilde[index].to_vec(),
                standard_errors: diagnostics.predictive_variance[index].mapv(f64::sqrt).to_vec(),
                cook_distance: diagnostics.cook_distance[index],
            };
            let mut values = row.eta_tilde.iter().chain(&row.standard_errors);
            if [row.leverage, row.cook_distance].iter().all(|value| value.is_finite())
                && values.all(|value| value.is_finite())
            {
                Ok(row)
            } else {
                Err(format!("row {index} has a nonfinite diagnostic"))
            }
        })
        .collect::<Result<_, String>>()?;
    Ok(AloData {
        coordinate_names: alo.coordinate_names,
        rows,
    })
}

/// Adds the residuals of the observed rows about the model's published mean, and the calibration of
/// a binary response. Returns the rows, or `None` for a model that publishes no single mean.
fn add_residuals(
    report: &mut ReportInput,
    model: &FittedModel,
    table: &EncodedDataset,
    observed: &SavedAloObservations,
    response: &ResponseFamily,
) -> Result<Option<ObservedRows>, String> {
    let prediction = predict_table(model, table, &PredictOptions::default())?;
    let Some(mean) = prediction.column(model.prediction_point_column()) else {
        let note = "Residual diagnostics omitted: the model publishes no single mean.";
        report.notes.push(note.to_string());
        return Ok(None);
    };
    let leverage: Option<Vec<f64>> =
        report.alo.as_ref().map(|alo| alo.rows.iter().map(|row| row.leverage).collect());
    let rows = observed_rows(
        &observed.response.to_vec(),
        mean,
        &observed.prior_weights.to_vec(),
        leverage.as_deref(),
    )?;
    let residuals = match family_residuals(response, &rows, report.edf_total) {
        Ok((values, label)) => {
            let mut sorted = values.clone();
            sorted.sort_by(f64::total_cmp);
            let n = sorted.len() as f64;
            let theoretical_quantiles = (0..sorted.len())
                .map(|i| standard_normal_quantile((i as f64 + 0.5) / n))
                .collect::<Result<_, _>>()?;
            Some(ResidualDiagnostics {
                values,
                sorted,
                theoretical_quantiles,
                label: label.to_string(),
            })
        }
        Err(reason) => {
            report.notes.push(format!("Residual diagnostics omitted: {reason}"));
            None
        }
    };
    let calibration = is_binary_response(ArrayView1::from(&rows.y[..]))
        .then(|| calibration_deciles(&rows.y, &rows.mu));
    report.diagnostics = Some(DiagnosticsInput {
        residuals,
        y_observed: rows.y.clone(),
        y_predicted: rows.mu.clone(),
        calibration,
    });
    Ok(Some(rows))
}

/// The data rows the fit observed, aligned.
struct ObservedRows {
    /// Row index in the supplied table, for messages.
    index: Vec<usize>,
    y: Vec<f64>,
    mu: Vec<f64>,
    /// Prior weights, all positive.
    weights: Vec<f64>,
    /// ALO hat values, when ALO ran.
    leverage: Option<Vec<f64>>,
}

/// Keep the rows with a positive prior weight. A zero prior weight makes a row
/// exactly an absent row (#584): it adds nothing to the weighted likelihood,
/// its residual has no finite variance to standardize by, and counting it
/// would inflate the residual degrees of freedom `n − edf`.
fn observed_rows(
    y: &[f64],
    mu: &[f64],
    weights: &[f64],
    leverage: Option<&[f64]>,
) -> Result<ObservedRows, String> {
    let n = y.len();
    if mu.len() != n || weights.len() != n || leverage.is_some_and(|l| l.len() != n) {
        return Err(format!(
            "report diagnostics rows disagree: {n} responses, {} fitted values, {} prior \
             weights, {:?} leverages",
            mu.len(),
            weights.len(),
            leverage.map(<[f64]>::len)
        ));
    }
    for (i, &weight) in weights.iter().enumerate() {
        if !(weight.is_finite() && weight >= 0.0) {
            return Err(format!(
                "report diagnostics: observation {i} has invalid prior weight {weight}"
            ));
        }
        if weight > 0.0 && !(y[i].is_finite() && mu[i].is_finite()) {
            return Err(format!(
                "report diagnostics: observed row {i} has a nonfinite response or mean"
            ));
        }
    }
    let index: Vec<usize> = (0..n).filter(|&i| weights[i] > 0.0).collect();
    if index.is_empty() {
        return Err(format!(
            "report diagnostics: all {n} rows have prior weight zero, so none was observed"
        ));
    }
    let of_rows = |values: &[f64]| -> Vec<f64> { index.iter().map(|&i| values[i]).collect() };
    Ok(ObservedRows {
        y: of_rows(y),
        mu: of_rows(mu),
        weights: of_rows(weights),
        leverage: leverage.map(of_rows),
        index,
    })
}

/// Deterministic seed for the randomization component of Dunn–Smyth
/// quantile residuals: reports must be identical run to run.
const RESIDUAL_SEED: u64 = 0x0D5E_ED11;

/// Residuals on the N(0,1) scale (Dunn & Smyth 1996) and the name of their
/// definition, or the reason `response` has none.
///
/// Continuous families map the response through its own fitted CDF and then
/// Φ⁻¹; discrete families draw u ~ U(F(y−1), F(y)) so u is exactly U(0,1)
/// under a correct model. Gaussian uses the internally-studentized residual
/// with the usual √(1 − h_ii) leverage approximation
/// when hat values are available. Dispersions that the saved model does not
/// carry (Gaussian σ², Gamma φ, inverse-Gaussian φ, Tweedie φ) use the
/// weighted Pearson estimate `Σ w (y−μ)²/V(μ) / (n − edf)`, and row `i` of
/// those families has dispersion `φ/w_i` — the fit's own weighted likelihood.
/// The count families, Beta and Student-t keep their per-row law: a positive
/// prior weight there is a frequency weight on that row.
///
/// Estimated parameters and smoothing make this a diagnostic approximation,
/// not an exact finite-sample normality guarantee.
fn family_residuals(
    response: &ResponseFamily,
    rows: &ObservedRows,
    edf_total: Option<f64>,
) -> Result<(Vec<f64>, &'static str), String> {
    let (y, mu, w) = (&rows.y[..], &rows.mu[..], &rows.weights[..]);
    let n = y.len();
    // The Pearson estimate of a dispersion the saved model does not carry. A fit
    // that retained no total EDF has no known n − edf, and a fit with none left
    // has no residual scale to estimate: either way those residuals are omitted
    // rather than divided by a dof the fit does not have (#3978).
    let pearson = |deviation: &dyn Fn(usize) -> f64| -> Result<f64, String> {
        let edf = edf_total.ok_or(
            "the fit retained no total EDF, so the residual degrees of freedom n − edf are unknown",
        )?;
        let dof = n as f64 - edf;
        if !(edf >= 0.0 && dof > 0.0) {
            return Err(format!(
                "no residual degrees of freedom to estimate a scale (n = {n}, edf = {edf})"
            ));
        }
        let phi = (0..n).map(|i| w[i] * deviation(i).powi(2)).sum::<f64>() / dof;
        if !(phi.is_finite() && phi > 0.0) {
            return Err(format!("the {} dispersion estimate is {phi}", response.name()));
        }
        Ok(phi)
    };
    // Predictive CDF value → normal scale. Only the exact endpoints have no
    // finite quantile, so u is held inside the representable open interval:
    // the smallest positive double and the largest double below one.
    let to_normal = |u: f64| {
        if !(0.0..=1.0).contains(&u) {
            return Err(format!("residual CDF is not a finite probability: {u}"));
        }
        standard_normal_quantile(u.clamp(f64::MIN_POSITIVE, 1.0_f64.next_down()))
    };
    let quantile = |cdf: &dyn Fn(usize) -> Result<f64, String>| {
        let values = (0..n).map(|i| to_normal(cdf(i)?)).collect::<Result<Vec<_>, String>>();
        values.map(|values| (values, "Quantile Residual"))
    };
    // `law` is `(F(y−), P(y))` of a discrete response.
    let randomized = |law: &dyn Fn(usize) -> Result<(f64, f64), String>| {
        let mut rng = StdRng::seed_from_u64(RESIDUAL_SEED);
        let values = (0..n).map(|i| {
            let (below, mass) = law(i)?;
            to_normal(below + rng.random::<f64>() * mass)
        });
        let values = values.collect::<Result<Vec<_>, String>>();
        values.map(|values| (values, "Randomized Quantile Residual"))
    };
    let at_mean = |i: usize, error: String| format!("{} at μ={}: {error}", response.name(), mu[i]);

    match response {
        ResponseFamily::Gaussian => {
            let sigma = pearson(&|i| y[i] - mu[i])?.sqrt();
            // The leverage approximation is σ²(1 − h_ii)/w_i, with the weighted hat
            // value h_ii = w_i x_iᵀH⁻¹x_i that ALO reports: without the
            // √w_i factor a correct weighted fit's residuals are a scale
            // mixture, and without the leverage factor they
            // under-disperse at high-leverage rows. A row with leverage one is
            // fitted exactly and has no variance to standardize.
            let values = (0..n).map(|i| {
                let h = rows.leverage.as_ref().map_or(0.0, |l| l[i]);
                if !(0.0..1.0).contains(&h) {
                    return Err(format!(
                        "observation {} has leverage {h}: a residual has a variance only for a hat \
                         value in [0, 1)",
                        rows.index[i]
                    ));
                }
                Ok(w[i].sqrt() * (y[i] - mu[i]) / (sigma * (1.0 - h).sqrt()))
            });
            Ok((values.collect::<Result<_, _>>()?, "Standardized Residual"))
        }
        ResponseFamily::Binomial => randomized(&|i| {
            if y[i] != 0.0 && y[i] != 1.0 {
                return Err(
                    "Bernoulli residual diagnostics require individual 0/1 responses; a \
                     trial-proportion residual law is not implemented"
                        .to_string(),
                );
            }
            let p = mu[i];
            if !(0.0..=1.0).contains(&p) {
                return Err(format!("Bernoulli probability {p} lies outside [0, 1]"));
            }
            Ok(if y[i] == 0.0 { (0.0, 1.0 - p) } else { (1.0 - p, p) })
        }),
        ResponseFamily::Poisson => randomized(&|i| {
            let k = count_response(y[i])?;
            // A zero mean is the point mass at 0: F(−1) = 0, P(0) = 1, and
            // every positive count has F(k−1) = 1 and P(k) = 0.
            if mu[i] == 0.0 {
                return Ok(if k == 0 { (0.0, 1.0) } else { (1.0, 0.0) });
            }
            let law = Poisson::new(mu[i]).map_err(|e| at_mean(i, e.to_string()))?;
            Ok((k.checked_sub(1).map_or(0.0, |k| law.cdf(k)), law.pmf(k)))
        }),
        ResponseFamily::NegativeBinomial { theta, .. } => randomized(&|i| {
            let k = count_response(y[i])?;
            // Failures-before-r-th-success parameterization: r = θ and
            // p = θ/(θ+μ) give mean μ and variance μ + μ²/θ.
            let law = NegativeBinomial::new(*theta, theta / (theta + mu[i]))
                .map_err(|e| at_mean(i, e.to_string()))?;
            Ok((k.checked_sub(1).map_or(0.0, |k| law.cdf(k)), law.pmf(k)))
        }),
        // σ and ν are the fitted LAML estimates, so the residual is the exact
        // quantile residual Φ⁻¹(F_t((y−μ)/σ; ν)).
        ResponseFamily::StudentT { sigma, nu } => quantile(&|i| {
            let law = StudentsT::new(mu[i], *sigma, *nu);
            Ok(law.map_err(|e| at_mean(i, e.to_string()))?.cdf(y[i]))
        }),
        ResponseFamily::Gamma => {
            let phi = pearson(&|i| (y[i] - mu[i]) / mu[i])?;
            quantile(&|i| {
                require_positive(response, y[i])?;
                // Row dispersion φ/w_i is shape w_i/φ; shape/rate with
                // mean μ: rate = shape/μ.
                let shape = w[i] / phi;
                let law = Gamma::new(shape, shape / mu[i]);
                Ok(law.map_err(|e| at_mean(i, e.to_string()))?.cdf(y[i]))
            })
        }
        ResponseFamily::InverseGaussian => {
            let phi = pearson(&|i| (y[i] - mu[i]) / mu[i].powf(1.5))?;
            quantile(&|i| {
                require_positive(response, y[i])?;
                // IG(μ, λ = w_i/φ): Var = φμ³/w_i.
                Ok(inverse_gaussian_cdf(y[i], mu[i], w[i] / phi))
            })
        }
        ResponseFamily::Beta { phi } => quantile(&|i| {
            if !(y[i] > 0.0 && y[i] < 1.0) {
                return Err(format!("Beta response must lie in (0,1), got {}", y[i]));
            }
            // As a shape parameter reaches zero the Beta law becomes the
            // point mass at that end, so a response strictly inside
            // (0,1) has F(y) = 1 when α = μφ is zero and F(y) = 0 when
            // β = (1−μ)φ is zero. That includes shapes that underflow.
            let (alpha, beta) = (mu[i] * phi, (1.0 - mu[i]) * phi);
            if alpha == 0.0 {
                return Ok(1.0);
            }
            if beta == 0.0 {
                return Ok(0.0);
            }
            Ok(Beta::new(alpha, beta).map_err(|e| at_mean(i, e.to_string()))?.cdf(y[i]))
        }),
        // No practical closed-form Tweedie CDF, so use deviance residuals
        // r = sign(y−μ)·√(w·d(y,μ)/φ̂) — asymptotically N(0,1) under the
        // fitted model.
        ResponseFamily::Tweedie { p } => {
            let p = *p;
            if !(p > 1.0 && p < 2.0) {
                return Err(format!(
                    "Tweedie deviance residuals are implemented for power p ∈ (1,2), got {p}"
                ));
            }
            let phi = pearson(&|i| (y[i] - mu[i]) / mu[i].powf(0.5 * p))?;
            let values = (0..n).map(|i| {
                let deviance = tweedie_unit_deviance(y[i], mu[i], p);
                if !(y[i] >= 0.0 && deviance.is_finite()) {
                    return Err(format!(
                        "Tweedie response {} at mean {} has deviance {deviance}",
                        y[i], mu[i]
                    ));
                }
                Ok((y[i] - mu[i]).signum() * (w[i] * deviance.max(0.0) / phi).sqrt())
            });
            Ok((values.collect::<Result<_, _>>()?, "Deviance Residual"))
        }
        ResponseFamily::RoystonParmar => Err(
            "no standard-normal residual definition is implemented for the Royston–Parmar family"
                .to_string(),
        ),
    }
}

fn require_positive(response: &ResponseFamily, y: f64) -> Result<(), String> {
    if y > 0.0 {
        return Ok(());
    }
    Err(format!("{} response must be positive, got {y}", response.name()))
}

fn count_response(y: f64) -> Result<u64, String> {
    if !(y.is_finite() && y >= 0.0 && y == y.round()) {
        return Err(format!("a count response must be a nonnegative integer, got {y}"));
    }
    Ok(y as u64)
}

/// Tweedie unit deviance for 1 < p < 2 (the compound Poisson–Gamma range):
/// d(y,μ) = 2·[ y^{2−p}/((1−p)(2−p)) − y·μ^{1−p}/(1−p) + μ^{2−p}/(2−p) ],
/// with the y = 0 limit d = 2·μ^{2−p}/(2−p). Zero at y = μ.
fn tweedie_unit_deviance(y: f64, mu: f64, p: f64) -> f64 {
    if y == 0.0 {
        return 2.0 * mu.powf(2.0 - p) / (2.0 - p);
    }
    2.0 * (y.powf(2.0 - p) / ((1.0 - p) * (2.0 - p)) - y * mu.powf(1.0 - p) / (1.0 - p)
        + mu.powf(2.0 - p) / (2.0 - p))
}

/// R² on the weighted least-squares criterion a Gaussian fit minimised,
/// `1 − Σw(y−μ)² / Σw(y−ȳ_w)²`; `None` for a response that does not vary.
fn weighted_r_squared(rows: &ObservedRows) -> Result<Option<f64>, String> {
    let (y, mu, w) = (&rows.y, &rows.mu, &rows.weights);
    let sum = |term: &dyn Fn(usize) -> f64| -> f64 { (0..y.len()).map(|i| w[i] * term(i)).sum() };
    let y_mean = sum(&|i| y[i]) / sum(&|_| 1.0);
    let total = sum(&|i| (y[i] - y_mean).powi(2));
    let residual = sum(&|i| (y[i] - mu[i]).powi(2));
    // A mean over `n` rows is resolved to `γ_{n+1}·max|y|`, so a total sum of
    // squares inside `γ_{n+1}²·Σw·y²` is the rounding residue of a constant
    // response, which has no variance to explain.
    let band = accumulation_growth(y.len() + 1).powi(2) * sum(&|i| y[i] * y[i]);
    if [total, residual, band].iter().all(|value| value.is_finite()) {
        if total <= band {
            return Ok(None);
        }
        let value = 1.0 - residual / total;
        if value.is_finite() {
            return Ok(Some(value));
        }
    }
    Err("weighted R-squared arithmetic is not finite".to_string())
}

/// Equal-count calibration bins for a binary response: observations are
/// sorted by predicted probability and split into (up to) ten groups of
/// near-equal size — true deciles. Equal-width probability bins read as
/// "deciles" but put 90% of a skewed score distribution into one bin, so a
/// point can summarise 9 observations or 900.
fn calibration_deciles(y: &[f64], p: &[f64]) -> CalibrationData {
    let mut order: Vec<usize> = (0..y.len()).collect();
    order.sort_by(|&a, &b| p[a].total_cmp(&p[b]));
    let bins = 10.min(order.len());
    let mean_of = |values: &[f64]| -> Vec<f64> {
        (0..bins)
            .map(|bin| {
                let rows = &order[bin * order.len() / bins..(bin + 1) * order.len() / bins];
                rows.iter().map(|&row| values[row]).sum::<f64>() / rows.len() as f64
            })
            .collect()
    };
    CalibrationData {
        mean_predicted: mean_of(p),
        observed_rate: mean_of(y),
    }
}

/// Adds what the smooth terms show on the design of the table's rows: their continuous orders,
/// measure-jet spectra and partial effects.
fn add_smooths(
    report: &mut ReportInput,
    model: &FittedModel,
    table: &EncodedDataset,
) -> Result<(), String> {
    let fit = saved_fit_result(model)?;
    let spec = resolve_termspec_for_prediction(
        &model.resolved_termspec,
        model.training_headers.as_ref(),
        &table.column_map(),
        "resolved_termspec",
    )?;
    let design = build_term_collection_design(table.values.view(), &spec)
        .map_err(|error| format!("failed to build the design of the report's rows: {error}"))?;
    for term in smooth_term_summary_rows(&design, fit, SummaryBlockOffset::default()) {
        let Some(order) = term.continuous_order.as_ref() else {
            continue;
        };
        let status = match order.status {
            ContinuousSmoothnessOrderStatus::Ok => "Ok",
            ContinuousSmoothnessOrderStatus::NonMaternRegime => "Non-Matern",
            ContinuousSmoothnessOrderStatus::FirstOrderLimit => "1st-Order Limit",
            ContinuousSmoothnessOrderStatus::IntrinsicLimit => "Intrinsic Limit",
            ContinuousSmoothnessOrderStatus::UndefinedZeroLambda => "Undef",
        };
        let finite = |value: Option<f64>| value.filter(|value| value.is_finite());
        report.continuous_order.push(ContinuousOrderRow {
            name: term.name.clone(),
            lambda0: order.lambda0,
            lambda1: order.lambda1,
            lambda2: order.lambda2,
            r_ratio: finite(order.r_ratio),
            nu: finite(order.nu),
            kappa2: finite(order.kappa2),
            status: status.to_string(),
        });
    }
    let spectra = measure_jet_spectra(&spec, &design, fit)?;
    // The card carries the realized measure-jet band from the frozen spec. A
    // design rebuilt from the data also has the penalty layout the per-scale
    // λ̂_ℓ come from, and those rows replace the spec-only ones.
    if !spectra.is_empty() {
        report.measure_jet_spectra = spectra;
    }
    let anchored = term_collection_has_nonzero_anchor(&spec);
    for (name, range) in design.column_layout().smooth_ranges {
        let term = spec.smooth_terms.iter().find(|term| term.name == name);
        let Some(column) = term.and_then(|term| single_axis(&term.basis)) else {
            continue;
        };
        let mut coefficients = Array1::<f64>::zeros(design.design.ncols());
        coefficients.slice_mut(s![range.clone()]).assign(&fit.beta.slice(s![range]));
        let mut effect = design.design.dot(&coefficients);
        if anchored {
            // The fixed parts of the anchored smooths are one sum in the design. The design of this
            // smooth without the others has its own.
            let mut alone = spec.clone();
            alone.smooth_terms.retain(|term| term.name == name);
            effect += &build_term_collection_design(table.values.view(), &alone)
                .map_err(|error| format!("failed to build the smooth {name}: {error}"))?
                .affine_offset;
        }
        let mut points: Vec<(f64, f64)> =
            table.values.column(column).iter().copied().zip(effect).collect();
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (x, y) = points.into_iter().unzip();
        report.smooth_plots.push(SmoothPlotData { name, x, y });
    }
    Ok(())
}

/// The column of the one continuous axis a smooth is drawn over, or `None` for a surface.
fn single_axis(basis: &SmoothBasisSpec) -> Option<usize> {
    let columns = match basis {
        SmoothBasisSpec::ByVariable { inner, .. }
        | SmoothBasisSpec::FactorSumToZero { inner, .. } => return single_axis(inner),
        SmoothBasisSpec::BySmooth { smooth, .. } => return single_axis(smooth),
        SmoothBasisSpec::BSpline1D { feature_col, .. } => return Some(*feature_col),
        SmoothBasisSpec::FactorSmooth { spec } => &spec.continuous_cols,
        SmoothBasisSpec::ThinPlate { feature_cols, .. }
        | SmoothBasisSpec::Sphere { feature_cols, .. }
        | SmoothBasisSpec::ConstantCurvature { feature_cols, .. }
        | SmoothBasisSpec::Matern { feature_cols, .. }
        | SmoothBasisSpec::MeasureJet { feature_cols, .. }
        | SmoothBasisSpec::Duchon { feature_cols, .. }
        | SmoothBasisSpec::Pca { feature_cols, .. }
        | SmoothBasisSpec::TensorBSpline { feature_cols, .. } => feature_cols,
    };
    match columns[..] {
        [column] => Some(column),
        _ => None,
    }
}

/// Measure-jet scale spectrum: the realized band per term, plus
/// the per-scale fitted λ̂_ℓ and implied order when the term
/// carries one non-ridge λ per band scale (per-scale-candidate
/// mode); a single fused jet-energy penalty reports only the
/// band and the spec's order. The implied-order diagnostic uses
/// λ_raw = λ̃ / ||S_raw,ℓ||_F, before the arbitrary Mellin
/// ε_ℓ^(-2s0)·log_step gauge is folded into the fit-time forms.
fn measure_jet_spectra(
    spec: &TermCollectionSpec,
    design: &TermCollectionDesign,
    fit: &UnifiedFitResult,
) -> Result<Vec<MeasureJetSpectrumRow>, String> {
    let mut spectra = Vec::new();
    let mut next_penalty = design.leading_penalty_blocks_before_smooth();
    for term in &design.smooth.terms {
        let penalties = next_penalty..next_penalty + term.active_penalties.len();
        next_penalty = penalties.end;
        let BasisMetadata::MeasureJet {
            eps_band,
            length_scale,
            order_s,
            raw_penalty_normalization_scales,
            ..
        } = &term.metadata
        else {
            continue;
        };
        let (Some(&eps_min), Some(&eps_max)) = (eps_band.first(), eps_band.last()) else {
            continue;
        };
        // λ̃ is read by the rebuilt layout's global index, so a rebuild
        // with another block count must refuse rather than misread it.
        saved_lambdas_index_rebuilt_layout(
            spec,
            design.penalties.len(),
            fit,
            "report measure-jet spectrum",
        )
        .map_err(|error| error.to_string())?;
        let mut scale_lambdas = vec![None; eps_band.len()];
        for index in penalties {
            let (Some(info), Some(&lambda)) = (design.penaltyinfo.get(index), fit.lambdas.get(index))
            else {
                break;
            };
            let PenaltySource::Other(label) = &info.penalty.source else {
                continue;
            };
            let level = label
                .strip_prefix("measure_jet_scale_")
                .and_then(|level| level.parse::<usize>().ok());
            if let Some(level) = level
                && let Some(&norm) = raw_penalty_normalization_scales.get(level)
                && norm.is_finite()
                && norm > 0.0
                && let Some(slot) = scale_lambdas.get_mut(level)
            {
                *slot = Some(lambda / norm);
            }
        }
        // One scale has no slope to regress.
        let per_scale: Vec<(f64, f64)> = match scale_lambdas.into_iter().collect::<Option<Vec<_>>>()
        {
            Some(lambdas) if lambdas.len() >= 2 => eps_band.iter().copied().zip(lambdas).collect(),
            _ => Vec::new(),
        };
        spectra.push(MeasureJetSpectrumRow {
            term_name: term.name.clone(),
            eps_min,
            eps_max,
            n_scales: eps_band.len(),
            // MeasureJet is the family that stores its range
            // STANDARDIZED, so this row reports a standardized
            // length beside a standardized `eps_band` — the
            // section is internally consistent but the rendered
            // label does not say so (see #2636 discussion).
            length_scale: length_scale.standardized_value(),
            spec_order_s: *order_s,
            implied_order: measure_jet_implied_order(&per_scale),
            per_scale,
        });
    }
    Ok(spectra)
}

/// Implied continuous order from a measure-jet raw-form per-scale λ spectrum:
/// ŝ = −½ · (least-squares slope of ln λ̂_ℓ on ln ε_ℓ). `None` unless at
/// least two scales carry finite positive (ε_ℓ, λ̂_ℓ) and the band has
/// nonzero log-spread.
fn measure_jet_implied_order(per_scale: &[(f64, f64)]) -> Option<f64> {
    let points: Vec<(f64, f64)> = per_scale
        .iter()
        .map(|&(eps, lambda)| (eps.ln(), lambda.ln()))
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .collect();
    let n = points.len() as f64;
    let x_mean = points.iter().map(|p| p.0).sum::<f64>() / n;
    let y_mean = points.iter().map(|p| p.1).sum::<f64>() / n;
    let spread = points.iter().map(|p| (p.0 - x_mean).powi(2)).sum::<f64>();
    let cross = points.iter().map(|p| (p.0 - x_mean) * (p.1 - y_mean)).sum::<f64>();
    let order = -0.5 * (cross / spread);
    (spread > 0.0 && order.is_finite()).then_some(order)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_data::encode_recordswith_inferred_schema;
    use gam_math::probability::normal_cdf;
    use gam_models::fit_orchestration::FitConfig;
    use gam_models::inference::model_payload_builders::fit_formula_to_payload;

    fn rows(y: &[f64], mu: &[f64], weights: &[f64]) -> ObservedRows {
        observed_rows(y, mu, weights, None).expect("valid observed rows")
    }

    /// A smooth's curve is its own share of the linear predictor: beside an intercept and a linear
    /// term, and as one of two smooths in a model whose anchor holds the first at 1 and leaves no
    /// intercept.
    #[test]
    fn a_smooths_curve_is_its_share_of_the_linear_predictor() {
        crate::test_support::init_parallelism();
        let at = |row: usize| (row as f64 / 79.0, (1.9 * row as f64).sin());
        let records = (0..80)
            .map(|row| {
                let (x, z) = at(row);
                let y = 2.0 + 0.7 * z + (5.0 * x).sin() + 0.1 * (2.7 * row as f64).cos();
                csv::StringRecord::from(vec![y.to_string(), x.to_string(), z.to_string()])
            })
            .collect();
        let headers = ["y", "x", "z"].map(str::to_string).to_vec();
        let table = encode_recordswith_inferred_schema(headers, records).expect("table");
        let config = FitConfig {
            family: Some("gaussian".to_string()),
            ..FitConfig::default()
        };
        let curves_and_model = |formula: &str| {
            let payload = fit_formula_to_payload(formula.to_string(), &table, &config);
            let model = FittedModel::from_payload(payload.expect("fit"));
            let report = saved_model_report(&model, "fit".to_string(), Some(&table));
            let point = predict_table(&model, &table, &PredictOptions::default()).expect("point");
            let eta = point.column("linear_predictor_plugin").expect("linear predictor").to_vec();
            (report.expect("report").smooth_plots, eta, model)
        };
        let same = |found: f64, expected: f64| {
            assert!((found - expected).abs() <= 1.0e-10, "{found} against {expected}");
        };

        let (curves, eta, model) = curves_and_model("y ~ z + s(x, k=8)");
        assert_eq!(curves.len(), 1);
        let beta = &saved_fit_result(&model).expect("fit").beta;
        for (row, (eta, effect)) in eta.iter().zip(&curves[0].y).enumerate() {
            same(*effect, eta - beta[0] - beta[1] * at(row).1);
        }

        let (curves, eta, _) =
            curves_and_model("y ~ s(x, bc_left=anchored, anchor_left=1.0) + s(z)");
        let [of_x, of_z] = &curves[..] else {
            panic!("two curves, not {}", curves.len());
        };
        assert!((of_x.y[0] - 1.0).abs() < 1e-4, "the anchor holds: {}", of_x.y[0]);
        let mut by_z: Vec<usize> = (0..80).collect();
        by_z.sort_by(|&a, &b| at(a).1.total_cmp(&at(b).1));
        for (place, row) in by_z.into_iter().enumerate() {
            same(of_x.y[row] + of_z.y[place], eta[row]);
        }
    }

    #[test]
    fn precision_residuals_match_independent_closed_forms() {
        let gaussian = observed_rows(
            &[1.0, 3.0, 5.0, f64::NAN],
            &[0.0, 2.0, 4.0, f64::NAN],
            &[1.0, 4.0, 9.0, 0.0],
            Some(&[0.1, 0.2, 0.3, f64::NAN]),
        )
        .expect("zero row is absent");
        assert_eq!(gaussian.index, vec![0, 1, 2]);
        let (residual, _) = family_residuals(&ResponseFamily::Gaussian, &gaussian, Some(1.0))
            .expect("Gaussian");
        for (actual, (scale, leverage)) in residual.iter().zip([(1.0, 0.1), (2.0, 0.2), (3.0, 0.3)])
        {
            let expected = scale / (7.0_f64 * (1.0 - leverage)).sqrt();
            assert!((actual - expected).abs() < 2e-15);
        }
        let positive = rows(&[2.0, 0.5], &[1.0, 1.0], &[1.0, 4.0]);
        let (gamma, _) =
            family_residuals(&ResponseFamily::Gamma, &positive, Some(0.0)).expect("Gamma");
        // Here the Pearson phi is 1, so the Gamma shapes are 1 and 4; their
        // CDFs at rate*y = 2 have elementary, independent expressions.
        let gamma_cdf = [
            1.0 - (-2.0_f64).exp(),
            1.0 - (-2.0_f64).exp() * (1.0 + 2.0 + 2.0 + 8.0 / 6.0),
        ];
        for (actual, expected) in gamma.iter().zip(gamma_cdf) {
            assert!((normal_cdf(*actual) - expected).abs() < 2e-12);
        }
        let (inverse_gaussian, _) =
            family_residuals(&ResponseFamily::InverseGaussian, &positive, Some(0.0))
                .expect("inverse Gaussian");
        let (tweedie, _) =
            family_residuals(&ResponseFamily::Tweedie { p: 1.5 }, &positive, Some(0.0))
                .expect("Tweedie");
        for (i, (&y, &weight)) in positive.y.iter().zip(&positive.weights).enumerate() {
            let root = (weight / y).sqrt();
            let cdf =
                normal_cdf(root * (y - 1.0)) + (2.0 * weight).exp() * normal_cdf(-root * (y + 1.0));
            assert!((normal_cdf(inverse_gaussian[i]) - cdf).abs() < 2e-12);
            // At mu = 1 and p = 3/2 the unit deviance is 4(sqrt(y) - 1)^2.
            let expected = 2.0 * weight.sqrt() * (y.sqrt() - 1.0);
            assert!((tweedie[i] - expected).abs() < 2e-14);
        }
    }

    const ESTIMATED_DISPERSION: [ResponseFamily; 4] = [
        ResponseFamily::Gaussian,
        ResponseFamily::Gamma,
        ResponseFamily::InverseGaussian,
        ResponseFamily::Tweedie { p: 1.5 },
    ];

    #[test]
    fn precision_residuals_are_invariant_to_common_weight_scale() {
        for family in &ESTIMATED_DISPERSION {
            let residuals = |weights: [f64; 2]| {
                family_residuals(family, &rows(&[2.0, 0.5], &[1.0, 1.0], &weights), Some(0.0))
                    .expect("residuals")
                    .0
            };
            for (a, b) in residuals([1.0, 4.0]).iter().zip(residuals([9.0, 36.0])) {
                assert!((a - b).abs() < 3e-12);
            }
        }
    }

    #[test]
    fn unknown_edf_omits_only_residuals_that_need_estimated_dispersion() {
        let data = rows(&[2.0, 0.5], &[1.0, 1.0], &[1.0, 4.0]);
        for family in &ESTIMATED_DISPERSION {
            for edf in [
                None,
                Some(-1.0),
                Some(f64::NAN),
                Some(f64::INFINITY),
                Some(f64::NEG_INFINITY),
                Some(2.0),
            ] {
                assert!(family_residuals(family, &data, edf).is_err());
            }
        }
        for (family, y, mu, weights) in [
            (ResponseFamily::Binomial, [0.0, 1.0], [0.2, 0.8], [0.5, 4.0]),
            (ResponseFamily::Poisson, [1.0, 3.0], [1.2, 2.8], [2.0, 4.0]),
        ] {
            let absent = family_residuals(&family, &rows(&y, &mu, &weights), None)
                .expect("known per-row law needs no EDF");
            let weighted = family_residuals(&family, &rows(&y, &mu, &[2.0, 1.0]), Some(0.0))
                .expect("frequency weights preserve per-row law");
            assert_eq!(absent, weighted);
        }
    }

    #[test]
    fn weighted_r_squared_matches_the_weighted_objective() {
        let data = rows(&[1.0, 3.0, 5.0], &[2.0, 2.0, 4.0], &[1.0, 2.0, 1.0]);
        assert_eq!(weighted_r_squared(&data).expect("finite moments"), Some(0.5));
        assert_eq!(
            weighted_r_squared(&rows(&[3.0, 3.0], &[2.0, 4.0], &[1.0, 2.0]))
                .expect("constant response"),
            None
        );
        for overflowing in [
            rows(&[f64::MAX, 1.0], &[0.0, 0.0], &[2.0, 1.0]),
            rows(&[1e-150, 2e-150], &[1e150, 1e150], &[1.0, 1.0]),
        ] {
            assert!(weighted_r_squared(&overflowing).is_err());
        }
    }

    #[test]
    fn invalid_rows_and_unsupported_binomial_laws_refuse() {
        for weight in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(observed_rows(&[1.0], &[1.0], &[weight], None).is_err());
        }
        assert!(observed_rows(&[1.0], &[], &[1.0], None).is_err());
        assert!(observed_rows(&[1.0], &[1.0], &[0.0], None).is_err());
        assert!(observed_rows(&[f64::NAN], &[1.0], &[1.0], None).is_err());
        for leverage in [-0.1, f64::NAN, 1.0] {
            let data =
                observed_rows(&[2.0, 0.5], &[1.0, 1.0], &[1.0, 4.0], Some(&[leverage, 0.0]))
                    .expect("aligned rows");
            assert!(family_residuals(&ResponseFamily::Gaussian, &data, Some(0.0)).is_err());
        }
        for (y, mu) in [([0.25, 1.0], [0.2, 0.8]), ([0.0, 1.0], [-0.1, 0.8])] {
            let data = rows(&y, &mu, &[4.0, 4.0]);
            assert!(family_residuals(&ResponseFamily::Binomial, &data, None).is_err());
        }
    }
}
