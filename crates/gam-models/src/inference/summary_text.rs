//! The text form of a saved model's summary: the one renderer behind
//! `gam summary MODEL`, Python's `print(model.summary())` and `str(model)`.
//!
//! It reads only the [`SummaryPayload`] that `Model.summary()`
//! serializes, so the printed report and the dictionary cannot disagree, and
//! every surface prints the same bytes for the same model. Numbers use
//! [`crate::report::format_significant`], the `%g` form the other report
//! surfaces share. An absent quantity prints the reason the payload carries for
//! it; nothing prints a stand-in number.

use crate::inference::saved_summary::{SummaryConvergence, SummaryPayload};
use crate::report::{criterion_row, format_significant};
use gam_solve::estimate::ParametricTest;
use std::fmt::Write as _;

/// The legend for the significance stars beside each p-value.
const SIGNIF_CODES: &str = "Signif. codes: 0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1";

/// Decimal places of a p-value printed in fixed notation. A p-value too small
/// for them to resolve prints in scientific notation instead, with no floor:
/// every tail is computed directly (never as `1 - CDF`), so it keeps its
/// relative accuracy far below `1e-16`.
const P_VALUE_DECIMALS: i32 = 4;

/// Render a saved model's summary as the multi-line text report.
pub fn render_summary_text(summary: &SummaryPayload) -> String {
    // Only a residual cascade is fitted without the certificate of an iterative solver.
    let (estimator, convergence) = match &summary.convergence {
        Some(convergence) => (convergence.estimator.text.clone(), convergence_text(convergence)),
        None => (
            "multiresolution residual cascade".to_string(),
            "exact solve at the global maximum of the restricted likelihood".to_string(),
        ),
    };
    let mut out = String::new();
    let mut line = |label: &str, value: String| {
        writeln!(out, "{label}: {value}").expect("writing to a String cannot fail");
    };
    line("Family", summary.family_name.clone());
    line("Link function", summary.link.clone());
    line("Formula", summary.formula.clone());
    line("Model class", summary.model_class.clone());
    line("Estimator", estimator);
    line("n", summary.n_obs.to_string());

    let mut tables = String::new();
    parametric_table(summary, &mut tables);
    smooth_table(summary, &mut tables);
    if !tables.is_empty() {
        out.push('\n');
        out.push_str(&tables);
        out.push_str("---\n");
        out.push_str(SIGNIF_CODES);
        out.push('\n');
    }

    out.push('\n');
    let mut line = |label: &str, value: String| {
        writeln!(out, "{label}: {value}").expect("writing to a String cannot fail");
    };
    line("Deviance", format_significant(summary.deviance));
    if let Some(null_deviance) = summary.null_deviance {
        line("Null deviance", format_significant(null_deviance));
    }
    line(
        "Deviance explained",
        match (summary.deviance_explained, summary.deviance_explained_unavailable) {
            (Some(explained), _) => format!("{}%", format_significant(100.0 * explained)),
            (None, reason) => unavailable(reason),
        },
    );
    if let Some(adjusted) = summary.adjusted_r_squared {
        line("Adjusted R-squared", format_significant(adjusted));
    }
    line(
        "Scale estimate",
        summary.scale.map_or_else(
            || "none (the family's scale contract has no scalar dispersion)".to_string(),
            format_significant,
        ),
    );
    let score = criterion_row(summary.reml_score, summary.raw_reml_score, format_significant);
    line(
        "REML score",
        match summary.reml_score_unavailable {
            Some(reason) if summary.raw_reml_score.is_some() => format!("{score} ({reason})"),
            _ => score,
        },
    );
    line(
        "Log-likelihood",
        summary
            .log_likelihood
            .map_or_else(|| unavailable(summary.log_likelihood_unavailable), format_significant),
    );
    // The conditional AIC is absent only when the fit has no normalized
    // likelihood, and the corrected one then carries that same reason.
    let criteria = &summary.information_criteria;
    line(
        "Conditional AIC",
        criteria.aic_conditional.map_or_else(
            || unavailable(criteria.aic_corrected_unavailable),
            format_significant,
        ),
    );
    line(
        "Corrected AIC",
        criteria.aic_corrected.map_or_else(
            || unavailable(criteria.aic_corrected_unavailable),
            format_significant,
        ),
    );
    if let Some(edf) = summary.edf_total {
        line("Effective dof", format_significant(edf));
    }
    if let Some(source) = summary.coefficient_se_source.as_deref() {
        line("Coefficient covariance", source.to_string());
    }
    line("Convergence", convergence);
    if !summary.notes.is_empty() {
        out.push_str("\n  Notes:");
        for note in &summary.notes {
            write!(out, "\n    - {note}").expect("writing to a String cannot fail");
        }
    }
    out
}

/// The words for a quantity the payload declined, with the reason it gives.
fn unavailable(reason: Option<&str>) -> String {
    match reason {
        Some(reason) => format!("unavailable ({reason})"),
        None => "unavailable".to_string(),
    }
}

fn parametric_table(summary: &SummaryPayload, out: &mut String) {
    if let Some(reason) = summary.parametric_terms_unavailable.as_deref() {
        writeln!(out, "Parametric coefficients: unavailable ({reason})\n")
            .expect("writing to a String cannot fail");
        return;
    }
    if summary.parametric_terms.is_empty() {
        return;
    }
    let statistic = summary.parametric_statistic.unwrap_or("statistic");
    let header = [
        String::new(),
        "Estimate".to_string(),
        "Std. Error".to_string(),
        format!("{statistic} value"),
        format!("Pr(>|{statistic}|)"),
        String::new(),
    ];
    let rows = summary
        .parametric_terms
        .iter()
        .map(|row| {
            [
                row_label(row.predictor, &row.name),
                format_significant(row.estimate),
                optional_number(row.std_error),
                optional_number(row.statistic),
                format_p_value(row.p_value),
                significance_stars(row.p_value).to_string(),
            ]
        })
        .collect::<Vec<_>>();
    out.push_str("Parametric coefficients:\n");
    write_table(out, &header, &rows);
    // A ridged linear term's statistic is the score test at β = 0, not the
    // ratio of the two columns beside it (#3573).
    for row in &summary.parametric_terms {
        if let Some(reason) = row.p_value_unavailable {
            writeln!(out, "  {}: {}", row_label(row.predictor, &row.name), reason.explanation())
                .expect("writing to a String cannot fail");
        } else if row.test == ParametricTest::VarianceComponentScore.label() {
            writeln!(
                out,
                "  {}: ridged term; {statistic} value and p-value are the variance-component \
                 score test at coefficient 0, not Estimate / Std. Error",
                row_label(row.predictor, &row.name)
            )
            .expect("writing to a String cannot fail");
        }
    }
    out.push('\n');
}

fn smooth_table(summary: &SummaryPayload, out: &mut String) {
    if let Some(reason) = summary.smooth_terms_unavailable.as_deref() {
        writeln!(out, "Smooth terms: unavailable ({reason})\n").expect("writing to a String cannot fail");
        return;
    }
    if summary.smooth_terms.is_empty() {
        return;
    }
    let header = [
        String::new(),
        "edf".to_string(),
        "Ref.df".to_string(),
        // Each row is a variance-component score test, whose statistic is
        // referred to its own weighted chi-square law rather than a chi-square or F.
        "Score".to_string(),
        "p-value".to_string(),
        String::new(),
        "lambda".to_string(),
    ];
    let rows = summary
        .smooth_terms
        .iter()
        .map(|row| {
            [
                row_label(row.predictor, &row.name),
                format_significant(row.edf),
                format_significant(row.ref_df),
                optional_number(row.chi_sq),
                format_p_value(row.p_value),
                significance_stars(row.p_value).to_string(),
                if row.lambdas.is_empty() {
                    "NA".to_string()
                } else {
                    row.lambdas
                        .iter()
                        .map(|lambda| format_significant(*lambda))
                        .collect::<Vec<_>>()
                        .join(", ")
                },
            ]
        })
        .collect::<Vec<_>>();
    out.push_str("Approximate significance of smooth terms:\n");
    write_table(out, &header, &rows);
    for row in &summary.smooth_terms {
        if let Some(reason) = row.p_value_unavailable {
            writeln!(out, "  {}: {}", row_label(row.predictor, &row.name), reason.explanation())
                .expect("writing to a String cannot fail");
        }
    }
    for row in &summary.smooth_terms {
        if let Some(placement) = row.knot_placement {
            writeln!(out, "  {}: {}", row_label(row.predictor, &row.name), placement.description())
                .expect("writing to a String cannot fail");
        }
    }
    // #2901: a term spending an uncertified penalty block publishes its EDF
    // unclamped, and says so here rather than in a number that looks clamped.
    for row in &summary.smooth_terms {
        if let Some(label) = row.edf_rank_bound.as_deref() {
            writeln!(
                out,
                "  {}: {label}; its effective degrees of freedom are published unclamped",
                row_label(row.predictor, &row.name)
            )
            .expect("writing to a String cannot fail");
        }
    }
    out.push('\n');
}

/// A term's row label, qualified by its predictor on a multi-formula fit (the
/// Bernoulli marginal-slope marginal and slope formulas can name the same term).
pub(super) fn row_label(predictor: Option<&str>, name: &str) -> String {
    match predictor {
        Some(predictor) => format!("[{predictor}] {name}"),
        None => name.to_string(),
    }
}

/// Write an aligned table: the first column and the stars column left-aligned,
/// every other column right-aligned, trailing blanks trimmed.
fn write_table<const N: usize>(out: &mut String, header: &[String; N], rows: &[[String; N]]) {
    let mut widths = [0usize; N];
    for cells in std::iter::once(header).chain(rows) {
        for (width, cell) in widths.iter_mut().zip(cells) {
            *width = (*width).max(cell.chars().count());
        }
    }
    for cells in std::iter::once(header).chain(rows) {
        let mut line = String::new();
        for (column, (cell, width)) in cells.iter().zip(widths).enumerate() {
            if column > 0 {
                line.push_str("  ");
            }
            let pad = " ".repeat(width - cell.chars().count());
            let left_aligned = column == 0 || header[column].is_empty();
            if left_aligned {
                line.push_str(cell);
                line.push_str(&pad);
            } else {
                line.push_str(&pad);
                line.push_str(cell);
            }
        }
        out.push_str(line.trim_end());
        out.push('\n');
    }
}

fn optional_number(value: Option<f64>) -> String {
    value.map_or_else(|| "NA".to_string(), format_significant)
}

fn format_p_value(p: Option<f64>) -> String {
    match p {
        Some(p) if p.is_finite() && p < 10f64.powi(-P_VALUE_DECIMALS) => format!("{p:.2e}"),
        Some(p) if p.is_finite() => format!("{p:.prec$}", prec = P_VALUE_DECIMALS as usize),
        _ => "NA".to_string(),
    }
}

fn significance_stars(p: Option<f64>) -> &'static str {
    match p {
        Some(v) if v.is_finite() && v < 0.001 => "***",
        Some(v) if v.is_finite() && v < 0.01 => "**",
        Some(v) if v.is_finite() && v < 0.05 => "*",
        Some(v) if v.is_finite() && v < 0.1 => ".",
        _ => "",
    }
}

fn convergence_text(convergence: &SummaryConvergence) -> String {
    let verdict = if convergence.certified {
        "certified"
    } else {
        "NOT certified"
    };
    let mut text = format!(
        "{verdict}; inner P-IRLS: {} after {} iterations; {} outer iterations; \
         whole fit: {} criterion evaluations, {} inner solves",
        convergence.inner_status,
        convergence.inner_iterations,
        convergence.outer_iterations,
        convergence.outer_cost_evals,
        convergence.inner_pirls_solves,
    );
    match &convergence.outer {
        None => text.push_str("; no smoothing parameter was optimized"),
        Some(outer) => {
            write!(
                text,
                "; {} stationarity: projected gradient {} <= bound {}",
                outer.kind,
                format_significant(outer.projected_gradient_norm),
                format_significant(outer.stationarity_bound),
            )
            .expect("writing to a String cannot fail");
            text.push_str(match outer.hessian_psd {
                Some(true) => "; Hessian positive semidefinite",
                Some(false) => "; Hessian NOT positive semidefinite",
                None => "; curvature not confirmed",
            });
            if !outer.lambdas_railed.is_empty() {
                let railed = outer
                    .lambdas_railed
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                write!(text, "; smoothing parameters at a bound: [{railed}]")
                    .expect("writing to a String cannot fail");
            }
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::saved_summary::{
        SummaryEstimator, SummaryInformationCriteria, SummaryOuterCertificate,
        SummaryParametricTermRow, SummarySmoothTermRow,
    };
    use gam_solve::estimate::PValueUnavailable;

    fn smooth_row(name: &str, edf: f64, label: Option<&str>) -> SummarySmoothTermRow {
        SummarySmoothTermRow {
            name: name.to_string(),
            predictor: None,
            edf,
            ref_df: 9.0,
            chi_sq: Some(41.2),
            p_value: Some(3.1e-7),
            lambdas: vec![0.0125],
            knot_placement: None,
            edf_rank_bound: label.map(str::to_string),
            p_value_unavailable: None,
        }
    }

    /// A Gaussian `y ~ x1 + s(x2)` fit on 100 rows, every quantity fixed.
    fn fixed_small_model() -> SummaryPayload {
        SummaryPayload {
            formula: "y ~ x1 + s(x2)".to_string(),
            family_name: "Gaussian Identity".to_string(),
            link: "identity".to_string(),
            model_class: "standard".to_string(),
            group_metadata: None,
            deployment_extensions: Vec::new(),
            deviance: 23.5,
            null_deviance: Some(94.0),
            deviance_explained: Some(0.75),
            adjusted_r_squared: Some(0.7384),
            deviance_explained_unavailable: None,
            scale: Some(0.2525),
            log_likelihood: Some(-70.125),
            log_likelihood_unavailable: None,
            response_fingerprint: None,
            n_obs: 100,
            reml_score: Some(81.75),
            raw_reml_score: Some(80.5),
            reml_score_unavailable: None,
            null_dim: None,
            edf_total: Some(6.875),
            information_criteria: SummaryInformationCriteria {
                aic_conditional: Some(155.5),
                edf_corrected: Some(7.75),
                aic_corrected: Some(157.25),
                scale_dof: Some(1.0),
                aic_corrected_unavailable: None,
            },
            lambdas: vec![0.0125],
            coefficients: Vec::new(),
            parametric_statistic: Some("t"),
            parametric_terms: vec![
                SummaryParametricTermRow {
                    name: "Intercept".to_string(),
                    predictor: None,
                    estimate: 1.5,
                    std_error: Some(0.05),
                    statistic: Some(30.0),
                    p_value: Some(1e-50),
                    test: "wald",
                    p_value_unavailable: None,
                },
                SummaryParametricTermRow {
                    name: "x1".to_string(),
                    predictor: None,
                    estimate: -0.25,
                    std_error: Some(0.125),
                    statistic: Some(-2.0),
                    p_value: Some(0.0484),
                    test: "wald",
                    p_value_unavailable: None,
                },
            ],
            parametric_terms_unavailable: None,
            smooth_terms: vec![smooth_row("s(x2)", 4.875, None)],
            smooth_terms_unavailable: None,
            curvature_estimands: Vec::new(),
            basis_checks: Vec::new(),
            covariance_kind: None,
            covariance: None,
            coefficient_se_source: Some("smoothing-corrected".to_string()),
            convergence: Some(SummaryConvergence {
                certified: true,
                inner_status: "Converged".to_string(),
                outer_iterations: 7,
                inner_iterations: 5,
                outer_cost_evals: 23,
                inner_pirls_solves: 19,
                outer: Some(SummaryOuterCertificate {
                    kind: "analytic_gradient".to_string(),
                    gradient_norm: 2e-9,
                    projected_gradient_norm: 1.5e-9,
                    stationarity_bound: 1e-6,
                    hessian_psd: Some(true),
                    lambdas_railed: Vec::new(),
                }),
                estimator: SummaryEstimator {
                    name: "penalized likelihood".to_string(),
                    reason: None,
                    text: "penalized likelihood".to_string(),
                },
            }),
            notes: Vec::new(),
        }
    }

    #[test]
    fn a_fixed_small_model_renders_the_golden_text() {
        let golden = "\
Family: Gaussian Identity
Link function: identity
Formula: y ~ x1 + s(x2)
Model class: standard
Estimator: penalized likelihood
n: 100

Parametric coefficients:
           Estimate  Std. Error  t value  Pr(>|t|)
Intercept       1.5        0.05       30  1.00e-50  ***
x1            -0.25       0.125       -2    0.0484  *

Approximate significance of smooth terms:
         edf  Ref.df  Score  p-value       lambda
s(x2)  4.875       9   41.2  3.10e-7  ***  0.0125

---
Signif. codes: 0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1

Deviance: 23.5
Null deviance: 94
Deviance explained: 75%
Adjusted R-squared: 0.7384
Scale estimate: 0.2525
REML score: 81.75
Log-likelihood: -70.125
Conditional AIC: 155.5
Corrected AIC: 157.25
Effective dof: 6.875
Coefficient covariance: smoothing-corrected
Convergence: certified; inner P-IRLS: Converged after 5 iterations; 7 outer iterations; whole fit: 23 criterion evaluations, 19 inner solves; analytic_gradient stationarity: projected gradient 1.5e-09 <= bound 1e-06; Hessian positive semidefinite
";
        assert_eq!(render_summary_text(&fixed_small_model()), golden);
    }

    #[test]
    fn a_far_tail_pvalue_prints_its_computed_value_with_no_floor() {
        // The survival tails are accurate far below 1e-16, so the report prints
        // the computed value; a floor would turn 1e-300 and 1e-17 into one line.
        assert_eq!(format_p_value(Some(1.234e-300)), "1.23e-300");
        assert_eq!(format_p_value(Some(3.0e-17)), "3.00e-17");
        assert_eq!(format_p_value(Some(5.0e-5)), "5.00e-5");
        assert_eq!(format_p_value(Some(0.012345)), "0.0123");
        assert_eq!(format_p_value(Some(f64::NAN)), "NA");
    }

    /// #2901: a smooth term whose EDF spends an uncertified penalty block names the
    /// label beside the table, and a certified term adds no line.
    #[test]
    fn the_summary_names_an_uncertified_terms_edf_label_2901() {
        let mut summary = fixed_small_model();
        summary.smooth_terms = vec![
            smooth_row("s(x1)", 3.2, None),
            smooth_row("s(x2)", 5.0003, Some("rank bound not certified")),
        ];
        let text = render_summary_text(&summary);
        assert!(
            text.contains(
                "s(x2): rank bound not certified; its effective degrees of freedom are published \
                 unclamped"
            ),
            "{text}"
        );
        assert!(!text.contains("s(x1): rank bound"), "{text}");
    }

    /// On a two-formula fit every row names its predictor, so the marginal and
    /// slope formulas' same-named terms stay two distinguishable rows (#2997).
    #[test]
    fn a_multi_predictor_fit_labels_every_row_with_its_predictor_2997() {
        let mut summary = fixed_small_model();
        for row in &mut summary.parametric_terms {
            row.predictor = Some("marginal");
        }
        summary.parametric_terms.push(SummaryParametricTermRow {
            name: "Intercept".to_string(),
            predictor: Some("slope"),
            estimate: 0.6,
            std_error: Some(0.1),
            statistic: Some(6.0),
            p_value: Some(1e-8),
            test: "wald",
            p_value_unavailable: None,
        });
        let mut marginal = smooth_row("s(x)", 3.2, None);
        marginal.predictor = Some("marginal");
        let mut slope = smooth_row("s(x)", 2.1, Some("rank bound not certified"));
        slope.predictor = Some("slope");
        summary.smooth_terms = vec![marginal, slope];
        let text = render_summary_text(&summary);
        for label in [
            "\n[marginal] Intercept ",
            "\n[marginal] x1 ",
            "\n[slope] Intercept ",
            "\n[marginal] s(x) ",
            "\n[slope] s(x) ",
            "\n  [slope] s(x): rank bound not certified",
        ] {
            assert!(text.contains(label), "{label:?} missing from\n{text}");
        }
    }

    /// The printed summary names why a shape-constrained smooth has no p-value
    /// beside the table, so a blank p-value column is never read as "not
    /// significant".
    #[test]
    fn the_summary_names_a_withheld_shape_pvalue() {
        let mut summary = fixed_small_model();
        let mut constrained = smooth_row("s(x2)", 2.5, None);
        constrained.chi_sq = None;
        constrained.p_value = None;
        constrained.p_value_unavailable = Some(PValueUnavailable::ShapeConstrained);
        summary.smooth_terms = vec![smooth_row("s(x1)", 3.2, None), constrained];
        let text = render_summary_text(&summary);
        assert!(
            text.contains("s(x2): shape-constrained: the null f = 0 is the apex"),
            "{text}"
        );
        assert!(!text.contains("s(x1): shape-constrained"), "{text}");
    }

    /// #4666: a smooth says where its knots are, in the words of the formula, and one without a
    /// placement adds no line.
    #[test]
    fn the_summary_names_the_knot_placement_4666() {
        use gam_terms::basis::RealizedKnotPlacement;
        let mut summary = fixed_small_model();
        let mut placed = smooth_row("s(x1, k=12)", 3.2, None);
        placed.knot_placement = Some(RealizedKnotPlacement::Quantile);
        summary.smooth_terms = vec![placed, smooth_row("s(x2)", 2.1, None)];
        let text = render_summary_text(&summary);
        assert!(text.contains("\n  s(x1, k=12): knot_placement=quantile\n"), "{text}");
        assert_eq!(text.matches("knot_placement").count(), 1, "{text}");
        let rows = serde_json::to_value(&summary.smooth_terms).expect("rows");
        assert_eq!(rows[0]["knot_placement"], "quantile");
        assert!(rows[1].get("knot_placement").is_none(), "{rows}");
    }

    /// Every absent quantity prints the reason the payload gives, never a number.
    #[test]
    fn an_absent_quantity_prints_its_reason() {
        let mut summary = fixed_small_model();
        summary.deviance_explained = None;
        summary.adjusted_r_squared = None;
        summary.deviance_explained_unavailable = Some("no intercept-only deviance");
        summary.information_criteria.aic_corrected = None;
        summary.information_criteria.aic_corrected_unavailable = Some("no smoothing-parameter covariance");
        summary.smooth_terms = Vec::new();
        summary.smooth_terms_unavailable = Some("no frozen term spec".to_string());
        let text = render_summary_text(&summary);
        assert!(text.contains("Deviance explained: unavailable (no intercept-only deviance)\n"), "{text}");
        assert!(!text.contains("Adjusted R-squared"), "{text}");
        assert!(text.contains("Corrected AIC: unavailable (no smoothing-parameter covariance)\n"), "{text}");
        assert!(text.contains("Smooth terms: unavailable (no frozen term spec)\n"), "{text}");
    }

    /// A family whose scale contract has no scalar dispersion (Royston-Parmar,
    /// #3297) says so on the scale line instead of dropping it.
    #[test]
    fn a_fit_with_no_scalar_dispersion_says_so_3297() {
        let mut summary = fixed_small_model();
        summary.scale = None;
        let text = render_summary_text(&summary);
        assert!(
            text.contains("Scale estimate: none (the family's scale contract has no scalar dispersion)\n"),
            "{text}"
        );
    }
}
