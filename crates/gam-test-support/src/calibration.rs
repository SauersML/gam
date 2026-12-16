//! Verdicts for simulated calibration checks, and the registry of the uncertainty
//! surfaces they audit (issue #1891).
//!
//! A coverage check draws a truth from the model's own prior, simulates, fits, and
//! counts how often the reported interval contains the truth. Under correct
//! calibration the hit count is `Binomial(R, c)`, so the verdict asks whether the
//! nominal level lies in the Wilson score interval of the observed proportion at a
//! fixed false-positive rate. Both tails fail: over-coverage is as much a
//! miscalibration as under-coverage (#3534).

use gam_math::probability::chi_square_quantile;
use ndarray::{ArrayView1, ArrayView2};

/// Two-sided false-positive rate of the coverage verdict at each nominal level.
pub const COVERAGE_FALSE_POSITIVE_RATE: f64 = 0.01;

/// Replications per coverage gate.
///
/// Sized so the Wilson half-width at the tightest audited level (`c = 0.95`) is
/// a few percent — narrow enough to resolve the historical failures (0.157 and
/// 0.731 observed vs 0.95 nominal in #1870/#1871) with wide margin, while a
/// merely-1-point miscalibration is not over-resolved into a spurious gate.
pub const COVERAGE_REPLICATIONS: usize = 2000;

/// The three nominal levels every interval surface is audited at, matching the
/// issue's 80/90/95 sweep. Test-size surfaces audit the complementary
/// `α ∈ {0.2, 0.1, 0.05}` by registering the rejection indicator as the "miss".
pub const COVERAGE_NOMINAL_LEVELS: [f64; 3] = [0.80, 0.90, 0.95];

/// `Φ⁻¹(p)` for `p` inside `(0, 1)`.
pub fn standard_normal_quantile(p: f64) -> f64 {
    gam_math::probability::standard_normal_quantile(p).expect("quantile argument in (0, 1)")
}

/// Whether an interval surface's empirical coverage is statistically consistent
/// with, above, or below its nominal level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoverageClass {
    /// Nominal level lies inside the (1 − α) Wilson CI — calibrated.
    Calibrated,
    /// Nominal level lies ABOVE the whole CI: the surface under-covers
    /// (intervals too narrow, or a test that rejects too often). Fails the gate.
    AntiConservative,
    /// Nominal level lies BELOW the whole CI: the surface over-covers
    /// (intervals too wide, or an undersized test that has lost power). Fails
    /// the gate.
    Conservative,
}

/// Verdict of the empirical-coverage audit for one nominal level.
#[derive(Clone, Debug)]
pub struct CoverageVerdict {
    /// Nominal coverage level `c` the intervals were built at.
    pub nominal: f64,
    /// Replications run.
    pub replications: usize,
    /// Intervals that contained the truth.
    pub hits: usize,
    /// Empirical coverage `hits / replications`.
    pub empirical: f64,
    /// Lower endpoint of the (1 − α) Wilson score CI for the true coverage.
    pub ci_lo: f64,
    /// Upper endpoint of the (1 − α) Wilson score CI for the true coverage.
    pub ci_hi: f64,
    /// Classification of `nominal` against the CI.
    pub class: CoverageClass,
    /// `true` exactly when the surface is [`CoverageClass::Calibrated`]. Both
    /// anti-conservative and conservative surfaces fail.
    pub passed: bool,
}

impl CoverageVerdict {
    /// Signed slack of the nominal level outside the CI: positive when
    /// conservative (nominal below `ci_lo`), negative when anti-conservative
    /// (nominal above `ci_hi`), zero when calibrated. Its sign names the
    /// direction of a failure and its magnitude the margin by which the nominal
    /// level misses the CI.
    pub fn slack(&self) -> f64 {
        match self.class {
            CoverageClass::Conservative => self.ci_lo - self.nominal,
            CoverageClass::AntiConservative => self.ci_hi - self.nominal,
            CoverageClass::Calibrated => 0.0,
        }
    }

    /// One-line account of the verdict for a gate's failure message: the
    /// empirical rate, the Wilson CI, and which side of it the nominal level
    /// falls on (by how much). For a size curve audited as non-rejection
    /// coverage, "under-covers" reads as an oversized test and "over-covers" as
    /// an undersized one.
    pub fn describe(&self) -> String {
        let placement = match self.class {
            CoverageClass::Calibrated => "inside the CI (calibrated)".to_string(),
            CoverageClass::AntiConservative => format!(
                "ABOVE the CI by {:.4} (anti-conservative: under-covers)",
                -self.slack()
            ),
            CoverageClass::Conservative => format!(
                "BELOW the CI by {:.4} (conservative: over-covers)",
                self.slack()
            ),
        };
        format!(
            "empirical={:.4} (hits {}/{}), Wilson CI=[{:.4},{:.4}], nominal {} {placement}",
            self.empirical, self.hits, self.replications, self.ci_lo, self.ci_hi, self.nominal
        )
    }
}

/// Classify an observed hit count against its nominal level using the Wilson
/// score interval at [`COVERAGE_FALSE_POSITIVE_RATE`].
///
/// The Wilson interval is the standard confidence interval for a binomial
/// proportion (better small-sample behaviour than the Wald interval and never
/// escaping `[0, 1]`), so the tolerance is derived from the binomial law of the
/// replicate count — not a hand-picked coverage band.
pub fn audit_coverage(hits: usize, replications: usize, nominal: f64) -> CoverageVerdict {
    assert!(
        replications > 0,
        "coverage audit needs at least one replication"
    );
    assert!(
        nominal > 0.0 && nominal < 1.0,
        "nominal coverage must lie in (0, 1)"
    );
    assert!(hits <= replications, "hit count exceeds replication count");
    let n = replications as f64;
    let p_hat = hits as f64 / n;
    // Two-sided z at the fixed FPR: Φ⁻¹(1 − α/2).
    let z = standard_normal_quantile(1.0 - COVERAGE_FALSE_POSITIVE_RATE / 2.0);
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = (p_hat + z2 / (2.0 * n)) / denom;
    let half = z * (p_hat * (1.0 - p_hat) / n + z2 / (4.0 * n * n)).sqrt() / denom;
    let ci_lo = (center - half).max(0.0);
    let ci_hi = (center + half).min(1.0);
    let class = if nominal > ci_hi {
        CoverageClass::AntiConservative
    } else if nominal < ci_lo {
        CoverageClass::Conservative
    } else {
        CoverageClass::Calibrated
    };
    CoverageVerdict {
        nominal,
        replications,
        hits,
        empirical: p_hat,
        ci_lo,
        ci_hi,
        class,
        passed: class == CoverageClass::Calibrated,
    }
}

/// Sample mean of independent replicate statistics and the Monte-Carlo
/// standard error of that mean, `sd(v)/√R` with the unbiased `R − 1` variance.
///
/// The replicate is the sampling unit: quantities pooled *within* a replicate
/// (e.g. interval checks along one fitted curve) share that replicate's fit and
/// are correlated, so only the between-replicate spread measures the noise of
/// the pooled mean.
pub fn replicate_mean_and_standard_error(values: &[f64]) -> (f64, f64) {
    assert!(
        values.len() >= 2,
        "a Monte-Carlo standard error needs at least two replicates"
    );
    let r = values.len() as f64;
    let mean = values.iter().sum::<f64>() / r;
    let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (r - 1.0);
    (mean, (var / r).sqrt())
}

/// Two-sided replicate-level verdict on a pooled coverage rate (#4486).
#[derive(Clone, Debug)]
pub struct ReplicateCoverageVerdict {
    /// Nominal coverage `c` the intervals were built at.
    pub nominal: f64,
    /// Independent replicates pooled.
    pub replicates: usize,
    /// `mean_r(c_r)`: the across-the-function coverage estimate.
    pub mean: f64,
    /// `sd_r(c_r)/√R`: Monte-Carlo standard error of `mean`.
    pub se_mc: f64,
    /// `Φ⁻¹(1 − α/2)` at [`COVERAGE_FALSE_POSITIVE_RATE`].
    pub z_crit: f64,
    /// Half-width multiplier a z-interval would need to reach `mean` coverage,
    /// `Φ⁻¹((1 + mean)/2)`; compare with `Φ⁻¹((1 + nominal)/2)` to read the
    /// size and direction of any SE mis-scaling. `+∞` when every check covered.
    pub z_eff: f64,
    /// `|mean − nominal| ≤ z_crit·se_mc`.
    pub passed: bool,
}

/// Audit per-replicate coverage fractions `c_r` against `nominal`, two-sided.
///
/// Under correct calibration `mean_r(c_r)` estimates the nominal level with
/// standard error `sd(c_r)/√R` (CLT over independent replicates), so the
/// acceptance region is `|mean − nominal| ≤ Φ⁻¹(1 − α/2)·se_MC` at the shared
/// [`COVERAGE_FALSE_POSITIVE_RATE`]. Over-coverage fails exactly like
/// under-coverage: an inflated SE is a calibration defect, not a safe margin.
pub fn audit_replicate_coverage(per_replicate: &[f64], nominal: f64) -> ReplicateCoverageVerdict {
    assert!(
        nominal > 0.0 && nominal < 1.0,
        "nominal coverage must lie in (0, 1)"
    );
    assert!(
        per_replicate.iter().all(|c| (0.0..=1.0).contains(c)),
        "per-replicate coverage fractions must lie in [0, 1]"
    );
    let (mean, se_mc) = replicate_mean_and_standard_error(per_replicate);
    let z_crit = standard_normal_quantile(1.0 - COVERAGE_FALSE_POSITIVE_RATE / 2.0);
    let z_eff = if mean >= 1.0 {
        f64::INFINITY
    } else {
        standard_normal_quantile((1.0 + mean) / 2.0)
    };
    ReplicateCoverageVerdict {
        nominal,
        replicates: per_replicate.len(),
        mean,
        se_mc,
        z_crit,
        z_eff,
        passed: (mean - nominal).abs() <= z_crit * se_mc,
    }
}

/// Small deterministic RNG for the calibration harness.
///
/// A PCG-family 64-bit linear-congruential engine with Box–Muller normals. The
/// multiplier/increment are the reference generator's definition; the harness
/// owns only the seed, so gates are reproducible across machines.
pub struct CalibrationRng {
    state: u64,
    spare_normal: Option<f64>,
}

impl CalibrationRng {
    pub const fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare_normal: None,
        }
    }

    /// A uniform draw on the open interval `(0, 1)`.
    pub fn uniform_open01(&mut self) -> f64 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = self.state >> 11;
        (bits as f64 + 0.5) / ((1_u64 << 53) as f64)
    }

    /// A standard-normal draw via the Box–Muller transform.
    pub fn standard_normal(&mut self) -> f64 {
        if let Some(value) = self.spare_normal.take() {
            return value;
        }
        let radius = (-2.0 * self.uniform_open01().ln()).sqrt();
        let angle = std::f64::consts::TAU * self.uniform_open01();
        let first = radius * angle.cos();
        self.spare_normal = Some(radius * angle.sin());
        first
    }
}

// ---------------------------------------------------------------------------
// UQ-surface registry + completeness contract (issue #1891).
//
// The verdicts above are the audit; the registry is the *contract*: every uncertainty-bearing
// surface the library exposes is enumerated here, tagged with the audit mode
// that gates it and the gate test that exercises it. A public result-payload
// field carrying an SE, an interval bound, a p-value, or a certificate that maps
// to NO registered target fails the completeness lint
// ([`assert_registry_covers_fields`]) — the mechanism that stops the next
// recycled-SE (#1875) from shipping unaudited.
//
// The registry TYPES live here (generic, dependency-light). The concrete
// registry rows and the exhaustive payload field-walk live in the calibration
// test suite (`tests/quality/calibration/`), which is the only layer that can
// name the upper-crate payload structs (`PredictUncertaintyResult`, the ALO /
// conformal / model-comparison results).
// ---------------------------------------------------------------------------

/// The statistical kind of an uncertainty surface. Selects the audit mode and
/// documents the object under test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceKind {
    /// Wald / delta-method interval for a scalar or coefficient estimate.
    WaldDeltaInterval,
    /// Bayesian credible band for a mean / smooth function. `smoothing_corrected`
    /// distinguishes the conditional `Vp` band (`false`) from the smoothing-
    /// corrected `Vc` band (`true`) — the two surfaces the #1871 INLA comparison
    /// separates.
    CredibleBand { smoothing_corrected: bool },
    /// Approximate-leave-one-out / LOO predictive standard error (#1869).
    AloStandardError,
    /// Split / full conformal predictive interval.
    ConformalInterval,
    /// Predictive (observation) interval for a named response family.
    PredictiveInterval,
    /// Frequentist test p-value; audited as a type-I size curve under a
    /// simulated null (#1872 post-selection LR, #1873 Bartlett/Lawley).
    TestPValue,
    /// Posterior draws, audited by the rank of the true value among them.
    PosteriorSample,
}

/// Which audit primitive gates a target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuditMode {
    /// Empirical coverage vs nominal at [`COVERAGE_NOMINAL_LEVELS`]
    /// ([`audit_coverage`]); both tails gate.
    CoverageSweep,
    /// Type-I size curve at `α ∈ {0.01, 0.05, 0.10}` under a simulated null; an
    /// empirical size away from `α` beyond MC error (either side) gates.
    TestSizeCurve,
    /// The true value's rank among its posterior draws, uniform when parameters come from
    /// the prior and responses from the model.
    RankUniformity,
}

/// One registered uncertainty surface: a row of the #1891 completeness contract.
#[derive(Clone, Debug)]
pub struct CalibrationTarget {
    /// Stable identifier, referenced by the completeness lint's field map.
    pub name: &'static str,
    /// Statistical kind of the surface.
    pub kind: SurfaceKind,
    /// Audit primitive that gates this target.
    pub mode: AuditMode,
    /// Cluster issues whose regression this target's gate would catch.
    pub guards: &'static [u32],
    /// The gate test (`binary::module` or file stem) exercising it end to end.
    pub audited_by: &'static str,
}

/// How a public result-payload field relates to the UQ registry, assigned by
/// the completeness lint's exhaustive field walk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FieldDisposition {
    /// A point estimate or non-uncertainty metadata field — no coverage claim,
    /// so no registered target is required.
    NotUncertainty,
    /// An uncertainty-bearing field (SE / interval bound / p-value / certificate)
    /// whose calibration is audited by the registered target of this name.
    AuditedBy(&'static str),
}

/// One classified payload field produced by the exhaustive field-walk.
#[derive(Clone, Debug)]
pub struct FieldAudit {
    /// The payload field's Rust identifier.
    pub field: &'static str,
    /// Its relationship to the registry.
    pub disposition: FieldDisposition,
}

impl FieldAudit {
    /// A point-estimate / metadata field carrying no coverage claim.
    pub const fn point(field: &'static str) -> Self {
        Self {
            field,
            disposition: FieldDisposition::NotUncertainty,
        }
    }

    /// An uncertainty field audited by the registered target `target`.
    pub const fn audited(field: &'static str, target: &'static str) -> Self {
        Self {
            field,
            disposition: FieldDisposition::AuditedBy(target),
        }
    }
}

/// The completeness contract (#1891): every payload field classified
/// `AuditedBy(t)` must name a registered target.
///
/// Panics (fails the lint) if any field points at an unregistered target — that
/// is the "an uncertainty surface not in the registry fails" invariant. The
/// complementary EXHAUSTIVENESS half — that no uncertainty field was omitted
/// from `fields` — is enforced at the call site by an exhaustive struct
/// destructure with no `..` rest pattern, so adding a payload field forces a
/// classification here rather than silently shipping unaudited.
pub fn assert_registry_covers_fields(fields: &[FieldAudit], registry: &[CalibrationTarget]) {
    let registered: std::collections::BTreeSet<&str> = registry.iter().map(|t| t.name).collect();
    let mut orphans = Vec::new();
    for f in fields {
        if let FieldDisposition::AuditedBy(target) = f.disposition {
            if !registered.contains(target) {
                orphans.push(format!(
                    "payload field `{}` claims uncertainty audited by `{target}`, which is \
                     NOT in the UQ-surface registry — register a CalibrationTarget for it",
                    f.field
                ));
            }
        }
    }
    assert!(
        orphans.is_empty(),
        "UQ completeness lint failed — unregistered uncertainty surfaces:\n{}",
        orphans.join("\n")
    );
}

/// Assert that registered names are unique, that every target names a gate, and that its
/// audit mode fits its kind: a size curve for a p-value, a coverage sweep otherwise.
pub fn assert_registry_well_formed(registry: &[CalibrationTarget]) {
    let mut problems = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for t in registry {
        if !seen.insert(t.name) {
            problems.push(format!("duplicate registry name `{}`", t.name));
        }
        if t.audited_by.is_empty() {
            problems.push(format!(
                "target `{}` names no gate (`audited_by` empty)",
                t.name
            ));
        }
        let mode_ok = match t.kind {
            SurfaceKind::TestPValue => t.mode == AuditMode::TestSizeCurve,
            _ => t.mode == AuditMode::CoverageSweep,
        };
        if !mode_ok {
            problems.push(format!(
                "target `{}` kind {:?} routed to the wrong audit mode {:?}",
                t.name, t.kind, t.mode
            ));
        }
    }
    assert!(
        problems.is_empty(),
        "UQ registry is malformed:\n{}",
        problems.join("\n")
    );
}

/// Across-the-function coverage audit of a fitted smooth against its known truth
/// (Nychka 1988; Wahba 1983).
///
/// At `P` probes with design rows `x_i` and Bayesian coefficient covariance `Σ`,
/// the prediction SE is `s_i = √(x_iᵀ Σ x_i)` and the statistic is
/// `Q = (1/P) Σ_i e_i² / s_i²` for the function errors `e_i = f̂(x_i) − f(x_i)`.
/// Under the Bayesian model behind the intervals `e ~ N(0, X Σ Xᵀ)`, so with `R`
/// the probe correlation matrix `E[Q] = tr(R)/P = 1` and
/// `Var[Q] = 2·tr(R²)/P²`. The gate is the upper `1 − α` quantile of the
/// moment-matched scaled `χ²` (Satterthwaite): `Q ≈ g·χ²_h` with `g = Var[Q]/2`,
/// `h = 2/Var[Q]`. Over-smoothing adds bias to `e` while shrinking `s`, and a
/// fit collapsed to the mean has `Q ≫ 1`, so both exceed the bound.
#[derive(Clone, Debug)]
pub struct AcrossFunctionCoverage {
    /// The realized statistic `Q`.
    pub q: f64,
    /// `Var[Q]` under the model (`E[Q] = 1`).
    pub variance: f64,
    /// Satterthwaite degrees of freedom `h = 2/Var[Q]`.
    pub dof: f64,
    /// The upper `1 − α` quantile of `(Var[Q]/2)·χ²_h`.
    pub bound: f64,
    /// Upper-tail size of the gate.
    pub alpha: f64,
}

impl AcrossFunctionCoverage {
    /// Whether the realized `Q` lies at or below its `1 − α` bound.
    pub fn passes(&self) -> bool {
        self.q <= self.bound
    }
}

/// Compute [`AcrossFunctionCoverage`] from the function errors at the probes,
/// the dense probe design (`P × p`) and the coefficient covariance (`p × p`).
/// Every probe must carry a strictly positive prediction variance.
pub fn audit_across_function_coverage(
    error: ArrayView1<'_, f64>,
    probe_design: ArrayView2<'_, f64>,
    beta_covariance: ArrayView2<'_, f64>,
    alpha: f64,
) -> AcrossFunctionCoverage {
    let probes = probe_design.nrows();
    assert_eq!(error.len(), probes, "one error per probe row");
    assert_eq!(
        probe_design.ncols(),
        beta_covariance.nrows(),
        "probe design columns must match the coefficient covariance"
    );
    assert!(alpha > 0.0 && alpha < 1.0, "alpha must be in (0, 1)");
    let prediction_cov = probe_design.dot(&beta_covariance).dot(&probe_design.t());
    let se: Vec<f64> = (0..probes)
        .map(|i| {
            let v = prediction_cov[[i, i]];
            assert!(
                v.is_finite() && v > 0.0,
                "probe {i} prediction variance must be finite and positive, got {v}"
            );
            v.sqrt()
        })
        .collect();
    let p = probes as f64;
    let q = (0..probes).map(|i| (error[i] / se[i]).powi(2)).sum::<f64>() / p;
    let mut trace_r2 = 0.0;
    for i in 0..probes {
        for j in 0..probes {
            trace_r2 += (prediction_cov[[i, j]] / (se[i] * se[j])).powi(2);
        }
    }
    let variance = 2.0 * trace_r2 / (p * p);
    let dof = 2.0 / variance;
    let bound = 0.5 * variance * chi_square_quantile(1.0 - alpha, dof);
    AcrossFunctionCoverage {
        q,
        variance,
        dof,
        bound,
        alpha,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AuditMode, CalibrationRng, CalibrationTarget, FieldAudit, FieldDisposition, SurfaceKind,
        assert_registry_covers_fields, assert_registry_well_formed,
    };

    #[test]
    fn wilson_verdict_classifies_nominal_against_the_ci() {
        use super::{CoverageClass, audit_coverage};
        // Calibrated: 950/1000 hits at nominal 0.95 — nominal sits inside the CI.
        let v = audit_coverage(950, 1000, 0.95);
        assert_eq!(v.class, CoverageClass::Calibrated);
        assert!(v.passed && v.ci_lo < 0.95 && 0.95 < v.ci_hi);
        // Anti-conservative: 731/1000 (the #1871 signature) vs nominal 0.95 —
        // nominal far above the CI, gate must fail.
        let under = audit_coverage(731, 1000, 0.95);
        assert_eq!(under.class, CoverageClass::AntiConservative);
        assert!(!under.passed && 0.95 > under.ci_hi && under.slack() < 0.0);
        // Conservative: 995/1000 at nominal 0.90 — over-covers, positive slack,
        // and fails the gate just like under-coverage.
        let over = audit_coverage(995, 1000, 0.90);
        assert_eq!(over.class, CoverageClass::Conservative);
        assert!(!over.passed && 0.90 < over.ci_lo && over.slack() > 0.0);
    }

    #[test]
    fn rng_normals_are_reproducible_and_reasonable() {
        // Determinism guard: same seed reproduces the same stream.
        let mut a = CalibrationRng::new(0x51EED);
        let mut b = CalibrationRng::new(0x51EED);
        for _ in 0..64 {
            assert_eq!(a.standard_normal().to_bits(), b.standard_normal().to_bits());
        }
        // Sanity on the moments so a broken normal generator can't silently
        // calibrate everything to pass.
        let mut rng = CalibrationRng::new(7);
        let n = 20_000;
        let mean = (0..n).map(|_| rng.standard_normal()).sum::<f64>() / n as f64;
        assert!(mean.abs() < 0.05, "standard-normal mean drifted: {mean}");
    }

    fn tiny_registry() -> Vec<CalibrationTarget> {
        vec![
            CalibrationTarget {
                name: "mean_credible_band",
                kind: SurfaceKind::CredibleBand {
                    smoothing_corrected: false,
                },
                mode: AuditMode::CoverageSweep,
                guards: &[1870, 1871],
                audited_by: "sbc_gaussian_smooth_band_coverage",
            },
            CalibrationTarget {
                name: "posterior_draws",
                kind: SurfaceKind::PosteriorSample,
                mode: AuditMode::CoverageSweep,
                guards: &[1810],
                audited_by: "posterior_draws_band_coverage",
            },
        ]
    }

    #[test]
    fn completeness_lint_accepts_fully_mapped_payload_and_rejects_an_orphan() {
        let registry = tiny_registry();
        // A payload whose only uncertainty field maps to a registered target,
        // plus a point estimate that needs no target — must pass.
        let ok = [
            FieldAudit::point("mean"),
            FieldAudit::audited("mean_lower", "mean_credible_band"),
        ];
        assert_registry_covers_fields(&ok, &registry);

        // Introduce a field auditing an UNREGISTERED surface — the exact
        // "recycled SE ships unaudited" failure the lint exists to block.
        let orphaned = [FieldAudit::audited(
            "observation_lower",
            "predictive_interval_gaussian",
        )];
        let caught = std::panic::catch_unwind(|| {
            assert_registry_covers_fields(&orphaned, &tiny_registry());
        });
        assert!(
            caught.is_err(),
            "completeness lint must reject a payload field pointing at an unregistered target"
        );
    }

    #[test]
    fn well_formed_check_flags_wrong_audit_mode() {
        assert_registry_well_formed(&tiny_registry());
        // A frequentist test p-value routed to a coverage sweep instead of the
        // type-I size curve is a mis-audit (it would never check the size under
        // the null the #1872/#1873 defects corrupt) — must be flagged.
        let mis = vec![CalibrationTarget {
            name: "lr_pvalue",
            kind: SurfaceKind::TestPValue,
            mode: AuditMode::CoverageSweep,
            guards: &[1872],
            audited_by: "somewhere",
        }];
        let caught = std::panic::catch_unwind(|| assert_registry_well_formed(&mis));
        assert!(
            caught.is_err(),
            "test p-value on a coverage sweep must be flagged"
        );
    }

    #[test]
    fn field_disposition_constructors_tag_correctly() {
        assert_eq!(
            FieldAudit::point("eta").disposition,
            FieldDisposition::NotUncertainty
        );
        assert_eq!(
            FieldAudit::audited("eta_lower", "band").disposition,
            FieldDisposition::AuditedBy("band")
        );
    }

    #[test]
    fn across_function_coverage_bounds_independent_probes_by_chi_square() {
        use super::audit_across_function_coverage;
        use ndarray::{Array1, Array2};
        use statrs::distribution::ContinuousCDF;
        // Identity design and covariance: R = I, so Q = mean(e²), Var[Q] = 2/P
        // and the bound is χ²_P(1 − α)/P exactly.
        let probes = 40usize;
        let design = Array2::<f64>::eye(probes);
        let cov = Array2::<f64>::eye(probes);
        let zero = audit_across_function_coverage(
            Array1::zeros(probes).view(),
            design.view(),
            cov.view(),
            0.01,
        );
        assert!((zero.dof - probes as f64).abs() < 1e-12);
        let chi2 = statrs::distribution::ChiSquared::new(probes as f64).unwrap();
        let exact = chi2.inverse_cdf(0.99) / probes as f64;
        assert!((zero.bound - exact).abs() < 1e-12 * exact);
        assert!(zero.passes());
        // A mean collapse: every error three SEs out gives Q = 9 ≫ bound.
        let collapsed = audit_across_function_coverage(
            Array1::from_elem(probes, 3.0).view(),
            design.view(),
            cov.view(),
            0.01,
        );
        assert_eq!(collapsed.q, 9.0);
        assert!(!collapsed.passes());
    }
}
