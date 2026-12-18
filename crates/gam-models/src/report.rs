//! Human-readable HTML and text reports of a fit.

pub mod sparkline;

use std::fs;
use std::path::{Path, PathBuf};

// Data structs: plain data only, no gam library types.
// `gam_predict::model_report` computes every value.

pub struct ReportInput {
    pub model_path: String,
    pub family_name: String,
    pub model_class: String,
    pub formula: String,
    pub n_obs: Option<usize>,
    pub deviance: f64,
    /// The fit's cross-model comparable REML/LAML criterion, the number the
    /// saved-model summary publishes as `reml_score`
    /// (`UnifiedFitResult::comparable_reml_score`), or `None` when the fit has
    /// none (`UnifiedFitResult::no_comparable_criterion`). The report prints the
    /// absence rather than a stand-in number (#2595).
    pub reml_score: Option<f64>,
    /// The fit's raw REML/LAML criterion, `None` exactly when the fit has no
    /// criterion at all: an exact fit has neither, while a fit whose criterion
    /// compares with no other model's still has the raw one (#2627).
    pub raw_reml_score: Option<f64>,
    pub iterations: usize,
    /// Status label of the certified solve (the inner status label, or the
    /// exact closed-form route's name). Saved report producers require a
    /// minted fit, whose sealed convergence evidence admits only a converged
    /// inner solve. Plain text keeps the renderer free of solver types.
    pub convergence_status: String,
    /// Final outer-objective gradient norm at the recorded solution, when the
    /// outer loop measured it (`None` for cache-hit / gradient-free exits).
    pub outer_gradient_norm: Option<f64>,
    /// First-order optimality certificate (#934), when the fit recorded one.
    /// Plain data so this crate stays free of gam library types; the caller maps
    /// the fit's `OuterCriterionCertificate` into this row.
    pub criterion_certificate: Option<CriterionCertificateRow>,
    /// None when the canonical fit retained no total effective degrees of freedom.
    pub edf_total: Option<f64>,
    pub r_squared: Option<f64>,
    pub coefficients: Vec<CoefficientRow>,
    pub edf_blocks: Vec<EdfBlockRow>,
    pub continuous_order: Vec<ContinuousOrderRow>,
    pub anisotropic_scales: Vec<AnisotropicScalesRow>,
    pub diagnostics: Option<DiagnosticsInput>,
    pub smooth_plots: Vec<SmoothPlotData>,
    pub alo: Option<AloData>,
    /// Per-smooth basis-adequacy evidence (#2774). Plain renderer data, as with
    /// every other row type here: the caller maps the model's own report into
    /// it rather than the renderer reaching into gam types.
    pub basis_checks: Vec<BasisCheckRow>,
    pub notes: Vec<String>,
}

/// One smooth term's basis-adequacy row (#2774).
///
/// `p_value` is `Some` exactly when a test ran; `provenance` names the reason
/// otherwise. The renderer prints the reason rather than a blank cell, because
/// "adequate" and "not measured" are different states and a report that showed
/// them the same way would be worse than one that showed neither.
pub struct BasisCheckRow {
    pub name: String,
    /// Realized coefficient width `k'`.
    pub basis_dim: usize,
    /// Dimension of the JOINT penalty null space — `0` for a double-penalized
    /// smooth, which is the whole radial family.
    pub nullspace_dim: usize,
    pub edf: Option<f64>,
    pub enrichment_rank: Option<usize>,
    pub statistic: Option<f64>,
    pub p_value: Option<f64>,
    pub provenance: String,
}

pub struct EdfBlockRow {
    pub role: String,
    pub edf: f64,
    /// The fitted smoothing parameters of the block's penalties.
    pub lambdas: Vec<f64>,
}

/// First-order optimality evidence carried into a rendered report.
pub enum CriterionStationarityRow {
    AnalyticGradient {
        grad_norm: f64,
        projected_grad_norm: f64,
        bound: f64,
        /// Which standard produced `bound`, as `(label, derived_standard)`
        /// (#2530). Beside the bound, because the bound alone spans nine orders
        /// across the outer subsystem and names nothing on its own.
        rung: (String, bool),
    },
    /// Stationary-at-asymptote (#2348): the interior (non-railed) coordinates
    /// are gradient-stationary, and every railed coordinate is certified on a
    /// confirmed exponential tail instead of a vanishing gradient.
    /// `interior_projected_grad_norm` is compared against `bound`; `rails`
    /// lists the coordinates certified by tail instead.
    AsymptoteRail {
        interior_projected_grad_norm: f64,
        bound: f64,
        /// Which standard produced `bound`, as `(label, derived_standard)`
        /// (#2530). Beside the bound, because the bound alone spans nine orders
        /// across the outer subsystem and names nothing on its own.
        rung: (String, bool),
        rails: Vec<AsymptoteRailRow>,
    },
}

/// One outer coordinate certified stationary-at-asymptote rather than by a
/// vanishing gradient (plain-data mirror of
/// `gam_solve::model_types::RailCoordinate`, kept independent so this crate
/// stays decoupled from the solver's internal types).
pub struct AsymptoteRailRow {
    pub index: usize,
    /// `true` when railing toward `λ → ∞`, `false` toward `λ → 0`.
    pub upper: bool,
    pub tail_constant: f64,
    pub value_gap: f64,
    pub estimand_travel_bound: f64,
}

impl CriterionStationarityRow {
    fn rendered_metrics(&self, stationary: bool) -> String {
        let relation = if stationary { "\u{2264}" } else { ">" };
        match self {
            Self::AnalyticGradient {
                grad_norm,
                projected_grad_norm,
                bound,
                rung,
            } => format!(
                "|g|={grad_norm:.3e}, |Pg|={projected_grad_norm:.3e} {relation} bound={bound:.3e} (rung={}, derived_standard={})",
                rung.0,
                rung.1
            ),
            Self::AsymptoteRail {
                interior_projected_grad_norm,
                bound,
                rung,
                rails,
            } => {
                let rail_list = rails
                    .iter()
                    .map(|r| {
                        let side = if r.upper {
                            "\u{03bb}\u{2192}\u{221e}"
                        } else {
                            "\u{03bb}\u{2192}0"
                        };
                        format!("#{} ({side}, tail={:.3e})", r.index, r.tail_constant)
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(
                    "stationary-at-asymptote: interior |Pg|={interior_projected_grad_norm:.3e} {relation} bound={bound:.3e}, rails=[{rail_list}] (rung={}, derived_standard={})",
                    rung.0,
                    rung.1
                )
            }
        }
    }
}

/// Optimality certificate row (#934, post-FD-purge): the fit's analytic KKT
/// self-audit at the returned optimum, plus curvature-definiteness and λ-rail
/// facts. `stationary` / `clean` are precomputed verdicts so the renderer never
/// re-derives policy.
pub struct CriterionCertificateRow {
    pub stationarity: CriterionStationarityRow,
    pub hessian_psd: Option<bool>,
    pub lambdas_railed: Vec<usize>,
    /// Per railed coordinate, the interval and margin it was judged against
    /// (#2530): `(index, theta, lower, upper, margin)`. Empty when
    /// nothing is railed. Rendered beside the indices so
    /// the warning a user reads is checkable — an index alone cannot say which
    /// box it met, and since #2462 the margin is per-coordinate.
    pub railed_facts: Vec<(usize, f64, f64, f64, f64)>,
    pub stationary: bool,
    pub clean: bool,
}

pub struct CoefficientRow {
    pub index: usize,
    pub estimate: f64,
    pub std_error: Option<f64>,
}

pub struct ContinuousOrderRow {
    pub name: String,
    pub lambda0: f64,
    pub lambda1: f64,
    pub lambda2: f64,
    pub r_ratio: Option<f64>,
    pub nu: Option<f64>,
    pub kappa2: Option<f64>,
    pub status: String,
}

pub struct AnisotropicScalesRow {
    pub term_name: String,
    pub global_length_scale: Option<f64>,
    /// Per-axis: (axis_index, eta, per_axis_length_scale, per_axis_kappa)
    pub axes: Vec<(usize, f64, Option<f64>, Option<f64>)>,
}

pub struct DiagnosticsInput {
    /// Family-appropriate residuals on the N(0,1) scale, or `None` when the
    /// family has no implemented residual distribution — the residual plots
    /// are then omitted instead of rendered against a false normal reference.
    pub residuals: Option<ResidualDiagnostics>,
    pub y_observed: Vec<f64>,
    pub y_predicted: Vec<f64>,
    pub calibration: Option<CalibrationData>,
}

/// Residuals whose null distribution is standard normal under a correct
/// model (randomized-quantile / deviance, per family). `values` is aligned with
/// `DiagnosticsInput::y_observed`; `sorted` and `theoretical_quantiles` are
/// the Q-Q pairing at the same plotting positions.
pub struct ResidualDiagnostics {
    pub values: Vec<f64>,
    pub sorted: Vec<f64>,
    pub theoretical_quantiles: Vec<f64>,
    /// Axis label naming the residual definition, e.g.
    /// "Randomized Quantile Residual".
    pub label: String,
}

/// Equal-count calibration bins (true deciles when n ≥ 10): observations are
/// sorted by predicted probability and split into groups of equal size, so
/// every point summarises the same number of observations.
pub struct CalibrationData {
    pub mean_predicted: Vec<f64>,
    pub observed_rate: Vec<f64>,
}

pub struct AloData {
    /// Affine fitted-likelihood coordinates, aligned with every row vector.
    pub coordinate_names: Vec<String>,
    pub rows: Vec<AloRow>,
}

pub struct AloRow {
    pub index: usize,
    pub leverage: f64,
    pub eta_tilde: Vec<f64>,
    pub standard_errors: Vec<f64>,
    pub cook_distance: f64,
}

pub struct SmoothPlotData {
    pub name: String,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
}

/// Write the report HTML to the output path, returning the path written.
pub fn write_report(
    input: &ReportInput,
    out: Option<&Path>,
    model_path: &Path,
) -> Result<PathBuf, String> {
    let out = out.map(PathBuf::from).unwrap_or_else(|| {
        let stem = model_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model");
        PathBuf::from(format!("{stem}.report.html"))
    });
    let html = render_html(input)?;
    fs::write(&out, html)
        .map_err(|e| format!("failed to write report '{}': {e}", out.display()))?;
    Ok(out)
}

/// The report as one HTML page.
pub fn render_html(input: &ReportInput) -> Result<String, String> {
    let mut sections = vec![
        summary_section(input),
        coefficient_section(&input.coefficients),
        edf_section(&input.edf_blocks),
    ];
    if !input.continuous_order.is_empty() {
        sections.push(continuous_order_section(&input.continuous_order));
    }
    if !input.anisotropic_scales.is_empty() {
        sections.push(anisotropy_section(&input.anisotropic_scales));
    }
    if !input.basis_checks.is_empty() {
        sections.push(basis_check_section(&input.basis_checks));
    }
    let mut plots = Vec::new();
    if let Some(diagnostics) = &input.diagnostics {
        let new = diagnostic_plots(diagnostics)?;
        sections.push(Section {
            id: "sec-diagnostics",
            nav: "Diagnostics",
            heading: "Diagnostics",
            body: plot_grid(&new),
        });
        plots.extend(new);
    }
    if !input.smooth_plots.is_empty() {
        let new = input.smooth_plots.iter().map(smooth_plot).collect::<Result<Vec<_>, _>>()?;
        sections.push(Section {
            id: "sec-smooth",
            nav: "Smooth Terms",
            heading: "Smooth Terms",
            body: plot_grid(&new),
        });
        plots.extend(new);
    }
    if let Some(alo) = &input.alo {
        sections.push(alo_section(alo)?);
    }

    let notes = if input.notes.is_empty() {
        String::new()
    } else {
        let lines: Vec<String> = input.notes.iter().map(|note| esc(note)).collect();
        format!("<div class=\"alert\">{}</div>", lines.join("<br/>"))
    };
    let nav: String = sections
        .iter()
        .map(|section| format!("<a href=\"#{}\">{}</a>", section.id, section.nav))
        .collect();
    let body = lines(sections.iter().map(|Section { id, heading, body, .. }| {
        format!("<section class=\"card\" id=\"{id}\">\n<h2>{heading}</h2>\n{body}\n</section>\n")
    }));
    Ok(format!(
        r##"<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>GAM Report</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
{style}</style></head>
<body>
<div class="header">
  <h1>GAM Report</h1>
  <p class="subtitle">{model_path}</p>
  <nav class="nav">{nav}</nav>
</div>
<div class="container">
{notes}

{body}
<div class="footer">
  Generated by <strong>gam</strong>
</div>
</div>
<script>
{scripts}
</script>
</body></html>"##,
        style = include_str!("report/style.css"),
        model_path = esc(&input.model_path),
        scripts = lines(plots.into_iter().map(|plot| plot.script)),
    ))
}

/// One part of the page: its anchor, its name in the navigation, its heading, its HTML.
struct Section {
    id: &'static str,
    nav: &'static str,
    heading: &'static str,
    body: String,
}

fn lines(items: impl IntoIterator<Item = String>) -> String {
    items.into_iter().collect::<Vec<_>>().join("\n")
}

/// A table row of cells `(class, HTML)`; an empty class writes none.
fn row<const N: usize>(cells: [(&str, String); N]) -> String {
    let cells: String = cells
        .iter()
        .map(|(class, html)| match *class {
            "" => format!("<td>{html}</td>"),
            class => format!("<td class=\"{class}\">{html}</td>"),
        })
        .collect();
    format!("<tr>{cells}</tr>")
}

fn table(columns: &[&str], rows: impl IntoIterator<Item = String>) -> String {
    let head: String = columns.iter().map(|column| format!("<th>{column}</th>")).collect();
    format!(
        "<div class=\"table-wrap\"><table>\n<thead><tr>{head}</tr></thead>\n\
         <tbody>\n{}\n</tbody>\n</table></div>",
        lines(rows)
    )
}

fn or_dash(value: Option<f64>, write: impl Fn(f64) -> String) -> String {
    value.map_or_else(|| "\u{2014}".to_string(), write)
}

fn summary_section(input: &ReportInput) -> Section {
    let mut pairs: Vec<(&str, String)> = vec![
        ("Family", esc(&input.family_name)),
        ("Model Class", esc(&input.model_class)),
    ];
    if let Some(n) = input.n_obs {
        pairs.push(("Observations", n.to_string()));
    }
    pairs.push(("Deviance", format_significant(input.deviance)));
    pairs.push((
        "REML / LAML",
        criterion_row(input.reml_score, input.raw_reml_score, format_significant),
    ));
    if let Some(r2) = input.r_squared {
        pairs.push(("R-squared", format!("{r2:.6}")));
    }
    pairs.push((
        "EDF (total)",
        input
            .edf_total
            .map_or_else(|| "not retained by this fit".to_string(), format_significant),
    ));
    pairs.push(("Outer Iterations", input.iterations.to_string()));
    pairs.push((
        "Convergence",
        format!("<span class=\"conv-ok\">{}</span>", esc(&input.convergence_status)),
    ));
    if let Some(g) = input.outer_gradient_norm {
        pairs.push(("Outer Gradient Norm", format!("{g:.3e}")));
    }
    if let Some(certificate) = &input.criterion_certificate {
        pairs.push(("Optimality Certificate", certificate.html()));
    }
    let items = lines(pairs.iter().map(|(label, value)| {
        format!(
            "<div class=\"stat-item\"><span class=\"stat-label\">{label}</span>\
             <span class=\"stat-value\">{value}</span></div>"
        )
    }));
    Section {
        id: "sec-summary",
        nav: "Summary",
        heading: "Model Summary",
        body: format!(
            "<code class=\"formula\">{}</code>\n<div class=\"stat-grid\">\n{items}\n</div>",
            esc(&input.formula)
        ),
    }
}

impl CriterionCertificateRow {
    /// The verdict, with every fact that spoils a clean one.
    fn html(&self) -> String {
        if self.clean {
            return format!(
                "<span class=\"conv-ok\">stationary</span> ({})",
                self.stationarity.rendered_metrics(true)
            );
        }
        let mut flags = Vec::new();
        if !self.stationary {
            flags.push(format!("non-stationary ({})", self.stationarity.rendered_metrics(false)));
        }
        if self.hessian_psd == Some(false) {
            flags.push("outer Hessian not positive semidefinite".to_string());
        }
        if !self.lambdas_railed.is_empty() {
            let mut flag = format!("\u{03BB} railed at bound: {:?}", self.lambdas_railed);
            if !self.railed_facts.is_empty() {
                let facts: Vec<String> = self
                    .railed_facts
                    .iter()
                    .map(|(index, theta, lower, upper, margin)| {
                        format!(
                            "#{index} \u{3B8}={theta:.4e} box=[{lower:.4e}, {upper:.4e}] \
                             margin={margin:.2e}"
                        )
                    })
                    .collect();
                flag += &format!(" ({})", facts.join("; "));
            }
            flags.push(flag);
        }
        format!("<span class=\"conv-warn\">\u{26A0} {}</span>", esc(&flags.join("; ")))
    }
}

fn coefficient_section(coefficients: &[CoefficientRow]) -> Section {
    let n = coefficients.len();
    let table = table(
        &["#", "Estimate", "Std. Error", "z"],
        coefficients.iter().map(|c| {
            let z = c.std_error.filter(|&se| se != 0.0).map(|se| c.estimate / se);
            row([
                ("mono", c.index.to_string()),
                ("num", format!("{:.6e}", c.estimate)),
                ("num", or_dash(c.std_error, |v| format!("{v:.6e}"))),
                ("num", or_dash(z, |v| format!("{v:.3}"))),
            ])
        }),
    );
    Section {
        id: "sec-coef",
        nav: "Coefficients",
        heading: "Coefficients",
        body: if n > 20 {
            format!(
                "<details><summary class=\"toggle\">{n} coefficients (click to expand)</summary>\n\
                 {table}\n</details>"
            )
        } else {
            format!("<p class=\"muted\">{n} parameters</p>\n{table}")
        },
    }
}

fn edf_section(blocks: &[EdfBlockRow]) -> Section {
    Section {
        id: "sec-edf",
        nav: "EDF",
        heading: "EDF by Coefficient Block",
        body: table(
            &["Block", "Role", "EDF", "Smoothing parameters"],
            blocks.iter().enumerate().map(|(index, block)| {
                let lambdas: Vec<_> =
                    block.lambdas.iter().copied().map(format_significant).collect();
                row([
                    ("mono", index.to_string()),
                    ("", esc(&block.role)),
                    ("num", format!("{:.4}", block.edf)),
                    ("mono", lambdas.join(", ")),
                ])
            }),
        ),
    }
}

fn continuous_order_section(orders: &[ContinuousOrderRow]) -> Section {
    let number = |v: f64| format!("{v:.4e}");
    Section {
        id: "sec-cont-order",
        nav: "Smoothness Order",
        heading: "Continuous Smoothness Order",
        body: table(
            &[
                "Term",
                "&lambda;<sub>0</sub>",
                "&lambda;<sub>1</sub>",
                "&lambda;<sub>2</sub>",
                "R",
                "&nu;",
                "&kappa;&sup2;",
                "Status",
            ],
            orders.iter().map(|c| {
                row([
                    ("", esc(&c.name)),
                    ("num", number(c.lambda0)),
                    ("num", number(c.lambda1)),
                    ("num", number(c.lambda2)),
                    ("num", or_dash(c.r_ratio, number)),
                    ("num", or_dash(c.nu, number)),
                    ("num", or_dash(c.kappa2, number)),
                    ("status", esc(&c.status)),
                ])
            }),
        ),
    }
}

fn anisotropy_section(terms: &[AnisotropicScalesRow]) -> Section {
    let mut rows = Vec::new();
    for term in terms {
        let name = esc(&term.term_name);
        let scale = term.global_length_scale.map_or_else(
            || "pure Duchon shape-only anisotropy".to_string(),
            |length_scale| format!("global \u{2113}={length_scale:.4}"),
        );
        rows.push(format!(
            "<tr><td colspan=\"5\" style=\"font-weight:600\">{name} ({scale})</td></tr>"
        ));
        for &(axis, eta, length, kappa) in &term.axes {
            rows.push(format!(
                "<tr><td style=\"padding-left:2em\">axis {axis}</td><td class=\"num\">{eta:+.4}</td>\
                 <td class=\"num\">{}</td><td class=\"num\">{}</td><td></td></tr>",
                or_dash(length, |v| format!("{v:.4}")),
                or_dash(kappa, |v| format!("{v:.4}")),
            ));
        }
    }
    let table = table(&["Term / Axis", "&eta;", "\u{2113}", "&kappa;", ""], rows);
    Section {
        id: "sec-aniso-scales",
        nav: "Anisotropy",
        heading: "Anisotropic Spatial Geometry",
        body: format!(
            "<p class=\"muted\">Pure Duchon terms are scale-free, so only the centered axis \
             contrasts (&eta;) are reported; \u{2113} and &kappa; are shown only for terms with a \
             global length scale.</p>\n{table}"
        ),
    }
}

/// The question the optimality certificate does not answer: whether the basis the
/// optimizer converged on can represent what it was asked to model (#2774). The
/// p-value stands without a verdict, because the fit carries no test level and a
/// cutoff drawn here would be one the reader never chose.
fn basis_check_section(checks: &[BasisCheckRow]) -> Section {
    let table = table(
        &[
            "Term",
            "k&prime;",
            "null",
            "EDF",
            "alt. d.f.",
            "statistic",
            "p-value",
            "provenance",
        ],
        checks.iter().map(|check| {
            let rank = check.enrichment_rank;
            row([
                ("mono", esc(&check.name)),
                ("num", check.basis_dim.to_string()),
                ("num", check.nullspace_dim.to_string()),
                ("num", or_dash(check.edf, |v| format!("{v:.4}"))),
                ("num", rank.map_or_else(|| "\u{2014}".to_string(), |rank| rank.to_string())),
                ("num", or_dash(check.statistic, |v| format!("{v:.4}"))),
                ("num", or_dash(check.p_value, |v| format!("{v:.3e}"))),
                ("mono", esc(&check.provenance)),
            ])
        }),
    );
    Section {
        id: "sec-basis-adequacy",
        nav: "Basis Adequacy",
        heading: "Basis Adequacy",
        body: format!(
            "<p class=\"muted\">Do the fit&rsquo;s residuals still carry structure in each \
             smooth&rsquo;s own covariates that its realized basis cannot represent? A small \
             p-value means the basis is too small &mdash; not that the smoothing parameter is \
             too large; the statistic is constructed to be blind to shrinkage. The convergence \
             certificate above covers the optimizer only and makes no claim about this \
             (gam#2774).</p>\n\
             <p class=\"muted\">Read EDF against <em>k&prime; &minus; null</em>, not against \
             <em>k&prime;</em>: a radial smooth&rsquo;s weakly-penalized polynomial block carries \
             most of its effective dimension and makes an EDF reading look saturated on a fit \
             whose problem is its basis&rsquo;s span.</p>\n{table}"
        ),
    }
}

fn alo_section(alo: &AloData) -> Result<Section, String> {
    const SHOWN: usize = 100;
    let names = &alo.coordinate_names;
    if names.is_empty() {
        return Err("ALO report data requires at least one coordinate name".to_string());
    }
    for row in &alo.rows {
        if row.eta_tilde.len() != names.len() || row.standard_errors.len() != names.len() {
            return Err(format!(
                "ALO report row {} has coordinate lengths eta={}, se={}; expected {}",
                row.index,
                row.eta_tilde.len(),
                row.standard_errors.len(),
                names.len()
            ));
        }
    }
    let named = |values: &[f64]| {
        let values: Vec<String> = names
            .iter()
            .zip(values)
            .map(|(name, value)| format!("{}={value:.6e}", esc(name)))
            .collect();
        values.join("<br>")
    };
    let table = table(
        &["Row", "Leverage", "Deleted-row coordinates", "ALO SE", "Cook distance"],
        alo.rows.iter().take(SHOWN).map(|r| {
            row([
                ("mono", r.index.to_string()),
                ("num", format!("{:.6e}", r.leverage)),
                ("num", named(&r.eta_tilde)),
                ("num", named(&r.standard_errors)),
                ("num", format!("{:.6e}", r.cook_distance)),
            ])
        }),
    );
    let total = alo.rows.len();
    Ok(Section {
        id: "sec-alo",
        nav: "ALO",
        heading: "ALO Diagnostics",
        body: if total > SHOWN {
            format!("<p class=\"muted\">Showing first {SHOWN} of {total} rows</p>\n{table}")
        } else {
            table
        },
    })
}

/// A chart: the element that shows it and the call that draws it.
struct Plot {
    id: String,
    script: String,
}

/// Plotly's words for a cloud of points and for a line to compare them with.
const POINTS: &str = "mode:'markers',type:'scattergl',marker:{color:'#6366f1',size:4,opacity:0.6}";
const REFERENCE: &str =
    "mode:'lines',showlegend:false,line:{color:'#cbd5e1',width:1,dash:'dash'}";

impl Plot {
    /// `layout` is laid over the layout all charts share; it and the `traces` are in
    /// Plotly's notation, the title and the names of the axes are plain text.
    fn new(id: &str, [title, x, y]: [&str; 3], traces: &[String], layout: &str) -> Self {
        let script = format!(
            "Plotly.newPlot('{id}',[{traces}],Object.assign({{margin:{{t:44,b:48,l:56,r:24}},\
             font:{{family:'Inter,system-ui,sans-serif'}},\
             title:{{text:'{title}',font:{{size:14,color:'#1e293b'}}}},\
             xaxis:{{title:'{x}',gridcolor:'#f0f0f0',zeroline:false}},\
             yaxis:{{title:'{y}',gridcolor:'#f0f0f0',zeroline:false}},\
             plot_bgcolor:'#fafafa',paper_bgcolor:'white',hoverlabel:{{font:{{size:12}}}}}},\
             {{{layout}}}),{{responsive:true,displaylogo:false,\
             modeBarButtonsToRemove:['lasso2d','select2d']}});",
            traces = traces.join(","),
            title = js_escape(title),
            x = js_escape(x),
            y = js_escape(y),
        );
        Self { id: id.to_string(), script }
    }
}

fn plot_grid(plots: &[Plot]) -> String {
    let elements =
        lines(plots.iter().map(|plot| format!("<div id=\"{}\" class=\"plot\"></div>", plot.id)));
    format!("<div class=\"plot-grid\">\n{elements}\n</div>")
}

fn json(values: &[f64]) -> Result<String, String> {
    serde_json::to_string(values).map_err(|e| e.to_string())
}

fn trace(x: &[f64], y: &[f64], style: &str) -> Result<String, String> {
    Ok(format!("{{x:{},y:{},{style}}}", json(x)?, json(y)?))
}

fn range<'a>(values: impl Iterator<Item = &'a f64>) -> [f64; 2] {
    values.fold([f64::INFINITY, f64::NEG_INFINITY], |[low, high], &value| {
        [low.min(value), high.max(value)]
    })
}

/// The residuals are on the N(0, 1) scale by their family's own definition. So the
/// standard normal is the reference for every family, and a trend in the
/// scale-location chart is misfit of the scale, not the variance function.
fn diagnostic_plots(diagnostics: &DiagnosticsInput) -> Result<Vec<Plot>, String> {
    let (observed, fitted) = (&diagnostics.y_observed, &diagnostics.y_predicted);
    let mut plots = Vec::new();
    if let Some(residuals) = &diagnostics.residuals {
        let label = residuals.label.as_str();
        let normal = &residuals.theoretical_quantiles;
        plots.push(Plot::new(
            "qq_plot",
            ["Normal Q-Q", "Theoretical Quantile", &format!("Sample Quantile ({label})")],
            &[trace(normal, &residuals.sorted, POINTS)?, trace(normal, normal, REFERENCE)?],
            "",
        ));
        let [low, high] = range(fitted.iter());
        plots.push(Plot::new(
            "resid_fitted",
            ["Residuals vs Fitted", "Fitted Value", label],
            &[trace(fitted, &residuals.values, POINTS)?],
            &format!(
                "shapes:[{{type:'line',x0:{low},x1:{high},y0:0,y1:0,\
                 line:{{color:'#cbd5e1',width:1,dash:'dash'}}}}]"
            ),
        ));
        plots.push(Plot::new(
            "resid_hist",
            ["Residual Distribution", label, "Frequency"],
            &[format!(
                "{{x:{},type:'histogram',\
                 marker:{{color:'#6366f1',line:{{color:'#4f46e5',width:0.5}}}},opacity:0.85}}",
                json(&residuals.values)?
            )],
            "",
        ));
        let sqrt_abs: Vec<f64> = residuals.values.iter().map(|r| r.abs().sqrt()).collect();
        plots.push(Plot::new(
            "scale_loc",
            ["Scale-Location", "Fitted Value", &format!("&radic;|{label}|")],
            &[trace(fitted, &sqrt_abs, POINTS)?],
            "",
        ));
    }
    let both = range(observed.iter().chain(fitted));
    plots.push(Plot::new(
        "obs_pred",
        ["Observed vs Predicted", "Predicted", "Observed"],
        &[trace(fitted, observed, POINTS)?, trace(&both, &both, REFERENCE)?],
        "",
    ));
    if let Some(calibration) = &diagnostics.calibration {
        plots.push(Plot::new(
            "cal_plot",
            ["Calibration (Deciles)", "Mean Predicted", "Observed Rate"],
            &[
                trace(
                    &calibration.mean_predicted,
                    &calibration.observed_rate,
                    "mode:'markers+lines',type:'scatter',\
                     marker:{color:'#6366f1',size:7},line:{color:'#6366f1',width:2}",
                )?,
                trace(&[0.0, 1.0], &[0.0, 1.0], REFERENCE)?,
            ],
            "xaxis:{title:'Mean Predicted',range:[-0.02,1.02],gridcolor:'#f0f0f0'},\
             yaxis:{title:'Observed Rate',range:[-0.02,1.02],gridcolor:'#f0f0f0'}",
        ));
    }
    Ok(plots)
}

fn smooth_plot(smooth: &SmoothPlotData) -> Result<Plot, String> {
    let name = smooth.name.as_str();
    Ok(Plot::new(
        &format!("smooth_{}", to_html_id(name)),
        [&format!("s({name})"), name, "Partial Effect"],
        &[trace(
            &smooth.x,
            &smooth.y,
            "mode:'lines',type:'scatter',line:{color:'#6366f1',width:2.5}",
        )?],
        "",
    ))
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

fn js_escape(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('\'', "\\'")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

fn to_html_id(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// `value` to six significant digits in C's `%g` form: fixed notation for
/// decimal exponents in `[-4, 6)`, scientific otherwise, trailing zeros trimmed.
/// The number format of every printed model summary.
pub fn format_significant(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    if value == f64::INFINITY {
        return "inf".to_string();
    }
    if value == f64::NEG_INFINITY {
        return "-inf".to_string();
    }
    if value == 0.0 {
        return "0".to_string();
    }

    // %g chooses notation AFTER rounding to the requested significant
    // digits. In particular, 999999.6 rounds into the scientific range and
    // 9.999996e-5 rounds into the fixed range.
    let raw = format!("{:.5e}", value);
    let exponent: i32 = raw
        .split_once('e')
        .expect("Rust scientific formatting includes an exponent")
        .1
        .parse()
        .expect("Rust scientific formatting emits an integer exponent");
    let mut out = if !(-4..6).contains(&exponent) {
        normalize_exponent(&raw)
    } else {
        let places = (6 - exponent - 1).max(0) as usize;
        trim_float(format!("{:.*}", places, value))
    };
    if out == "-0" {
        out = "0".to_string();
    }
    out
}

fn normalize_exponent(raw: &str) -> String {
    let Some((mantissa, exponent)) = raw.split_once('e') else {
        return raw.to_string();
    };
    let mantissa = trim_float(mantissa.to_string());
    let (sign, digits) = if let Some(rest) = exponent.strip_prefix('-') {
        ('-', rest)
    } else if let Some(rest) = exponent.strip_prefix('+') {
        ('+', rest)
    } else {
        ('+', exponent)
    };
    let digits = digits.trim_start_matches('0');
    let digits = if digits.is_empty() { "0" } else { digits };
    let padded = if digits.len() == 1 {
        format!("0{digits}")
    } else {
        digits.to_string()
    };
    format!("{mantissa}e{sign}{padded}")
}

fn trim_float(mut value: String) -> String {
    if value.contains('.') {
        while value.ends_with('0') {
            value.pop();
        }
        if value.ends_with('.') {
            value.pop();
        }
    }
    value
}

/// The words for a fit with no REML/LAML criterion at all: an exactly
/// interpolating Gaussian fit, whose profiled restricted likelihood is unbounded.
const NO_CRITERION_WORDS: &str = "none (exact fit: criterion unbounded)";

/// Render a possibly-absent criterion for human output.
///
/// This module owns every word a reporting surface says about an absent
/// criterion — CLI fit lines, the HTML report, the survival runners — so the
/// same state reads the same everywhere instead of each surface picking its own
/// placeholder for "there is no criterion".
pub fn criterion_display(value: Option<f64>) -> String {
    value.map_or_else(|| NO_CRITERION_WORDS.to_string(), |value| format!("{value:.6e}"))
}

/// Render the comparable REML/LAML criterion beside the raw one it is built from.
///
/// A comparable criterion is shown as a number. A fit whose criterion compares
/// with no other model's says so and shows the raw value, while an exact fit has
/// no criterion at all (#2627). `fmt` is the surface's number format.
pub fn criterion_row(comparable: Option<f64>, raw: Option<f64>, fmt: impl Fn(f64) -> String) -> String {
    match (comparable, raw) {
        (Some(comparable), _) => fmt(comparable),
        (None, Some(raw)) => format!("none comparable; raw criterion {}", fmt(raw)),
        (None, None) => NO_CRITERION_WORDS.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── criterion words (#2627) ─────────────────────────────────────────────

    #[test]
    fn criterion_row_names_each_absence_by_its_cause_2627() {
        let sci = |v: f64| format!("{v:.6e}");
        assert_eq!(criterion_row(Some(53.703889), Some(51.97367), sci), "5.370389e1");
        assert_eq!(
            criterion_row(None, Some(-17.3), sci),
            "none comparable; raw criterion -1.730000e1"
        );
        assert_eq!(criterion_row(None, None, sci), criterion_display(None));
        assert_eq!(criterion_display(None), "none (exact fit: criterion unbounded)");
        assert_eq!(criterion_display(Some(-71.25605)), "-7.125605e1");
    }

    #[test]
    fn the_html_report_says_the_criterion_row_words_2627() {
        let mut input = minimal_input("y ~ s(x)");
        input.reml_score = None;
        input.raw_reml_score = Some(-17.3);
        let html = render_html(&input).expect("render a report without a comparable criterion");
        assert!(
            html.contains(&criterion_row(None, Some(-17.3), format_significant)),
            "the report must render the one owner's words for a fit without null-space metadata"
        );
        input.raw_reml_score = None;
        let html = render_html(&input).expect("render a report for an exact fit");
        assert!(html.contains(&criterion_display(None)));
    }

    // ── esc ──────────────────────────────────────────────────────────────────

    #[test]
    fn esc_passthrough_safe_text() {
        assert_eq!(esc("hello world"), "hello world");
    }

    #[test]
    fn esc_empty_string() {
        assert_eq!(esc(""), "");
    }

    #[test]
    fn esc_ampersand() {
        assert_eq!(esc("a&b"), "a&amp;b");
    }

    #[test]
    fn esc_angle_brackets() {
        assert_eq!(esc("<script>"), "&lt;script&gt;");
    }

    #[test]
    fn esc_double_quote() {
        assert_eq!(esc("\"x\""), "&quot;x&quot;");
    }

    #[test]
    fn esc_single_quote() {
        assert_eq!(esc("it's"), "it&#39;s");
    }

    #[test]
    fn esc_all_entities() {
        assert_eq!(esc("a&b<c>d\"e'f"), "a&amp;b&lt;c&gt;d&quot;e&#39;f");
    }

    // ── js_escape ─────────────────────────────────────────────────────────────

    #[test]
    fn js_escape_passthrough_safe_text() {
        assert_eq!(js_escape("hello"), "hello");
    }

    #[test]
    fn js_escape_backslash() {
        assert_eq!(js_escape("a\\b"), "a\\\\b");
    }

    #[test]
    fn js_escape_single_quote() {
        assert_eq!(js_escape("it's"), "it\\'s");
    }

    #[test]
    fn js_escape_double_quote() {
        assert_eq!(js_escape("say \"hi\""), "say \\\"hi\\\"");
    }

    #[test]
    fn js_escape_newline() {
        assert_eq!(js_escape("line\nnext"), "line\\nnext");
    }

    // ── to_html_id ───────────────────────────────────────────────────────────

    #[test]
    fn to_html_id_passthrough_alphanumeric() {
        assert_eq!(to_html_id("hello123"), "hello123");
    }

    #[test]
    fn to_html_id_hyphen_and_underscore_preserved() {
        assert_eq!(to_html_id("x-var_1"), "x-var_1");
    }

    #[test]
    fn to_html_id_dot_becomes_underscore() {
        assert_eq!(to_html_id("x.1"), "x_1");
    }

    #[test]
    fn to_html_id_parens_become_underscore() {
        assert_eq!(to_html_id("s(x)"), "s_x_");
    }

    #[test]
    fn to_html_id_empty_string() {
        assert_eq!(to_html_id(""), "");
    }

    // ── format_significant (every number the report prints) ─────────────────

    #[test]
    fn format_significant_is_six_significant_digits_in_fixed_range() {
        assert_eq!(format_significant(1.5), "1.5");
        assert_eq!(format_significant(-3.14), "-3.14");
        assert_eq!(format_significant(9999.0), "9999");
        assert_eq!(format_significant(10000.0), "10000");
        assert_eq!(format_significant(0.011), "0.011");
        assert_eq!(format_significant(0.01), "0.01");
        assert_eq!(format_significant(1234.56789), "1234.57");
    }

    #[test]
    fn format_significant_switches_to_scientific_by_decimal_exponent() {
        assert_eq!(format_significant(123456.7), "123457");
        assert_eq!(format_significant(1234567.0), "1.23457e+06");
        assert_eq!(format_significant(2.5e-4), "0.00025");
        assert_eq!(format_significant(1.25e-5), "1.25e-05");
    }

    #[test]
    fn format_significant_names_zero_and_non_finite_values() {
        assert_eq!(format_significant(0.0), "0");
        assert_eq!(format_significant(-0.0), "0");
        assert_eq!(format_significant(f64::NAN), "nan");
        assert_eq!(format_significant(f64::INFINITY), "inf");
        assert_eq!(format_significant(f64::NEG_INFINITY), "-inf");
    }

    // ── render_html smoke test ────────────────────────────────────────────────

    fn minimal_input(formula: &str) -> ReportInput {
        ReportInput {
            model_path: "model.gam".to_string(),
            family_name: "Gaussian".to_string(),
            model_class: "GAM".to_string(),
            formula: formula.to_string(),
            n_obs: Some(100),
            deviance: 42.5,
            reml_score: Some(-17.3),
            raw_reml_score: Some(-17.3),
            iterations: 5,
            convergence_status: "Converged".to_string(),
            outer_gradient_norm: None,
            criterion_certificate: None,
            edf_total: Some(3.2),
            r_squared: Some(0.85),
            coefficients: vec![CoefficientRow {
                index: 0,
                estimate: 1.23,
                std_error: Some(0.05),
            }],
            edf_blocks: vec![EdfBlockRow {
                role: "mean".to_string(),
                edf: 3.2,
                lambdas: vec![0.1, 20.0],
            }],
            continuous_order: vec![],
            anisotropic_scales: vec![],
            diagnostics: None,
            smooth_plots: vec![],
            alo: None,
            basis_checks: vec![],
            notes: vec![],
        }
    }

    #[test]
    fn render_html_produces_doctype() {
        let html = render_html(&minimal_input("y ~ s(x)")).unwrap();
        assert!(
            html.starts_with("<!doctype html>"),
            "expected HTML doctype at start"
        );
    }

    #[test]
    fn render_html_contains_formula() {
        let html = render_html(&minimal_input("y ~ s(x)")).unwrap();
        assert!(
            html.contains("y ~ s(x)"),
            "formula not found in rendered HTML"
        );
    }

    /// #2530 acceptance: a railed warning states the interval and margin each
    /// coordinate was judged against, not just its index.
    ///
    /// `railed=[3]` alone is not checkable — since #2462 the margin is
    /// width-capped PER COORDINATE, so two coordinates in one fit can be judged
    /// against different bands and the index cannot say which one this was.
    #[test]
    fn render_html_states_the_box_each_railed_coordinate_was_judged_against() {
        let mut input = minimal_input("y ~ s(x)");
        input.criterion_certificate = Some(CriterionCertificateRow {
            stationarity: CriterionStationarityRow::AnalyticGradient {
                grad_norm: 2.0e-9,
                projected_grad_norm: 1.0e-9,
                bound: 1.0e-8,
                rung: ("solver-band".to_string(), false),
            },
            hessian_psd: Some(true),
            lambdas_railed: vec![3],
            railed_facts: vec![(3, 29.994, -30.0, 30.0, 0.5)],
            stationary: true,
            clean: false,
        });
        let html = render_html(&input).unwrap();
        assert!(
            html.contains("railed at bound"),
            "the rail warning must still be raised: {html}"
        );
        for needle in ["#3", "2.9994e1", "-3.0000e1", "3.0000e1", "5.00e-1"] {
            assert!(
                html.contains(needle),
                "the railed warning must state {needle} so the verdict is checkable"
            );
        }
    }

    #[test]
    fn render_html_names_analytic_gradient_certificate_as_gradient() {
        let mut input = minimal_input("y ~ s(x)");
        input.criterion_certificate = Some(CriterionCertificateRow {
            stationarity: CriterionStationarityRow::AnalyticGradient {
                grad_norm: 2.0e-9,
                projected_grad_norm: 1.0e-9,
                bound: 1.0e-8,
                rung: ("solver-band".to_string(), false),
            },
            hessian_psd: Some(true),
            lambdas_railed: Vec::new(),
            railed_facts: Vec::new(),
            stationary: true,
            clean: true,
        });
        let html = render_html(&input).unwrap();
        assert!(html.contains("|g|=2.000e-9"));
    }

    #[test]
    fn render_html_escapes_formula_special_chars() {
        let html = render_html(&minimal_input("y ~ <bad>")).unwrap();
        assert!(
            html.contains("&lt;bad&gt;"),
            "HTML special chars in formula must be escaped"
        );
        assert!(
            !html.contains("<bad>"),
            "raw unescaped <bad> must not appear"
        );
    }

    #[test]
    fn render_html_notes_are_escaped() {
        let mut input = minimal_input("y ~ s(x)");
        input.notes = vec!["<script>alert('xss')</script>".to_string()];
        let html = render_html(&input).unwrap();
        assert!(
            !html.contains("<script>alert"),
            "raw <script> tag must not appear in output"
        );
        assert!(
            html.contains("&lt;script&gt;"),
            "script tag must be HTML-escaped"
        );
    }

    #[test]
    fn render_html_preserves_multicoordinate_alo_rows() {
        let mut input = minimal_input("y ~ x");
        input.alo = Some(AloData {
            coordinate_names: vec!["mean".to_string(), "<log-scale>".to_string()],
            rows: vec![AloRow {
                index: 4,
                leverage: 0.25,
                eta_tilde: vec![1.5, -0.75],
                standard_errors: vec![0.1, 0.2],
                cook_distance: 0.03125,
            }],
        });
        let html = render_html(&input).expect("render multicoordinate ALO");
        assert!(html.contains("Deleted-row coordinates"));
        assert!(html.contains("mean=1.500000e0"));
        assert!(html.contains("&lt;log-scale&gt;=-7.500000e-1"));
        assert!(html.contains("Cook distance"));
        assert!(!html.contains("<log-scale>"));
    }

    #[test]
    fn render_html_rejects_misaligned_alo_coordinate_vectors() {
        let mut input = minimal_input("y ~ x");
        input.alo = Some(AloData {
            coordinate_names: vec!["mean".to_string(), "log-scale".to_string()],
            rows: vec![AloRow {
                index: 0,
                leverage: 0.1,
                eta_tilde: vec![1.0],
                standard_errors: vec![0.2, 0.3],
                cook_distance: 0.01,
            }],
        });
        let error = render_html(&input).expect_err("misaligned ALO rows must be rejected");
        assert!(error.contains("coordinate lengths"));
    }

    #[test]
    fn a_block_shows_its_role_and_every_smoothing_parameter() {
        let html = render_html(&minimal_input("y ~ s(x)")).unwrap();
        assert!(html.contains("<td>mean</td><td class=\"num\">3.2000</td>"), "{html}");
        assert!(html.contains("<td class=\"mono\">0.1, 20</td>"), "{html}");
    }

    #[test]
    fn significant_notation_uses_the_rounded_decimal_exponent() {
        for (value, expected) in [
            (999999.4, "999999"), (999999.6, "1e+06"),
            (-999999.6, "-1e+06"), (0.00009999994, "9.99999e-05"),
            (0.00009999996, "0.0001"), (-0.00009999996, "-0.0001"),
            (f64::from_bits(1), "4.94066e-324"),
            (f64::MIN_POSITIVE, "2.22507e-308"),
            (f64::MAX, "1.79769e+308"),
        ] {
            assert_eq!(format_significant(value), expected, "value={value}");
        }
    }

    #[test]
    fn basis_evidence_has_no_report_invented_significance_level() {
        let mut input = minimal_input("y ~ s(x)");
        input.basis_checks = vec![BasisCheckRow {
            name: "s(x)".to_string(), basis_dim: 10, nullspace_dim: 1,
            edf: Some(4.0), enrichment_rank: Some(3), statistic: Some(12.0),
            p_value: Some(1e-5), provenance: "test ran".to_string(),
        }];
        let html = render_html(&input).unwrap();
        assert!(html.contains("1.000e-5"));
        assert!(!html.contains("<strong>1.000e-5</strong>"));
    }

    #[test]
    fn report_distinguishes_absent_zero_and_positive_edf() {
        let label = "<span class=\"stat-label\">EDF (total)</span><span class=\"stat-value\">";
        let mut input = minimal_input("y ~ s(x)");
        for (edf, text) in [
            (Some(3.2), "3.2"),
            (Some(0.0), "0"),
            (None, "not retained by this fit"),
        ] {
            input.edf_total = edf;
            assert!(
                render_html(&input)
                    .expect("HTML")
                    .contains(&format!("{label}{text}</span>"))
            );
        }
    }

    #[test]
    fn report_renders_the_certified_solve_status_as_escaped_text() {
        let mut input = minimal_input("y ~ s(x)");
        input.convergence_status = "exact <scan>".to_string();
        let html = render_html(&input).expect("report");
        assert!(html.contains("<span class=\"conv-ok\">exact &lt;scan&gt;</span>"));
        assert!(html.contains("<span class=\"stat-label\">Outer Iterations</span><span class=\"stat-value\">5</span>"));
    }

}
