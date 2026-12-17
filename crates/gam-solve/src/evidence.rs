//! The ranked comparison of fitted models.
//!
//! Evidence here is the **negative** log evidence, so lower wins.

use crate::rho_optimizer::criterion_statistical_resolution;
use serde::Serialize;

/// Criterion `compare_models` ranks on. It is the one ranking estimand; the
/// REML/LAML `score_table` is a diagnostic beside it.
pub const COMPARISON_CRITERION: &str = "aic_corrected";

/// One fitted model in a model comparison, read from its fitted summary.
///
/// Every field is required: a model that cannot publish its corrected AIC is
/// refused before it becomes a candidate, with the summary's own reason.
///
/// # What the comparability checks establish (#4556 P3)
///
/// An AIC gap is an evidence ratio only between two fits of one experiment: the
/// same response, the same weights, the same base measure. `check_comparable`
/// establishes that from [`ComparisonCandidate::response_fingerprint`], the
/// value identity of the response and the prior weights, taken where the fit
/// read those rows and carried on the fit result, the saved payload and the
/// summary. Two candidates whose fingerprints disagree are refused: they read
/// different data.
///
/// A candidate that carries no fingerprint — a model saved before the fit
/// recorded one, or a route whose response is not a `(response, weights)` pair
/// — establishes no provenance, and the pair is then held to the NECESSARY
/// conditions the published summaries do carry: the family label, the training
/// row count, and the intercept-only deviance, which is a function of the
/// response, the weights and the family and of nothing the model chooses. Those
/// refuse a mismatch and do not establish a match, and the refusal text says
/// which of the two standards it applied.
#[derive(Clone, Debug)]
pub struct ComparisonCandidate {
    pub name: String,
    /// Response-family label. Candidates of different families are refused:
    /// their log-likelihoods live on different base measures (#1384).
    pub family: String,
    /// Training observations. Candidates fit on different `n` are refused:
    /// `−2ℓ` grows with `n`, so their AIC gap is not an evidence ratio.
    pub n_obs: usize,
    /// Value identity of the rows this fit was trained on — the response and
    /// the prior weights, by value
    /// ([`crate::model_types::training_response_fingerprint`], #4556 P3).
    ///
    /// This is the field that ESTABLISHES one experiment rather than failing to
    /// contradict it: two candidates whose fingerprints disagree read different
    /// data, whatever their row counts, families and null deviances say, and are
    /// refused. `None` is an absence of established provenance — a model saved
    /// before the fit recorded one, or a route whose response is not a
    /// `(response, weights)` pair — and the pair is then tested on the
    /// necessary conditions below, which is what the refusal says.
    pub response_fingerprint: Option<u64>,
    /// Deviance of the intercept-only model on the training data, when the fit
    /// publishes one.
    ///
    /// It is a function of the response, the prior weights and the family, and
    /// of nothing the candidate model chooses — no design, no smoothing, no
    /// basis. Two fits of one family on one response therefore compute it from
    /// the same inputs by the same code and agree; two that disagree were not
    /// fit to the same response, whatever their `n`. `None` for a fit with no
    /// single intercept, with an offset, or saved before the value was
    /// recorded, and that case is tested on `n` and the family alone.
    pub null_deviance: Option<f64>,
    /// Wood–Pya–Säfken smoothing-corrected AIC `−2ℓ + 2·(τ + p_scale)`, the
    /// ranking criterion.
    pub aic_corrected: f64,
    /// AIC conditional on `λ̂`, `−2ℓ + 2·(tr(F) + p_scale)`, reported beside
    /// the ranking for reference only.
    pub aic_conditional: f64,
    /// Corrected EDF `τ = tr(F) + tr(X'WX·C)/s`.
    pub edf_corrected: f64,
    /// Conditional EDF `tr(F)`.
    pub edf_conditional: f64,
    /// Number of coefficients, the size that orders tied models. The effective degrees of
    /// freedom cannot: they move with the smoothing parameters, as the tied AICs do.
    pub coefficients: usize,
    /// Comparable (Tierney-Kadane normalized) REML/LAML criterion, or `None`
    /// for a fit without one. Diagnostic only; never ranks.
    pub reml_score: Option<f64>,
}

/// Result of [`compare_models`], serialized verbatim by every frontend.
#[derive(Clone, Debug, Serialize)]
pub struct ModelComparison {
    /// Always [`COMPARISON_CRITERION`].
    pub criterion: &'static str,
    /// Rows ordered by ascending `aic_corrected`, tied rows by their number of coefficients;
    /// the first row is the winner.
    pub ranking: Vec<RankedRow>,
    pub winner: String,
    /// A gap in `aic_corrected` up to this size is a tie: it can come from where the two
    /// smoothing searches stopped.
    pub aic_resolution: f64,
    pub evidence_summary: String,
    /// REML/LAML criterion per model, in ranking order. See [`ScoreRow`] for
    /// when its gaps are meaningful.
    pub score_table: Vec<ScoreRow>,
}

#[derive(Clone, Debug, Serialize)]
pub struct RankedRow {
    pub name: String,
    pub aic_corrected: f64,
    /// `aic_corrected − min aic_corrected`, `>= 0` by construction. The winner's is at most
    /// [`ModelComparison::aic_resolution`], so no row beats it by more than a tie (#1465).
    pub delta_aic: f64,
    /// Akaike evidence ratio of the lowest AIC over this row, `exp(½·delta_aic)`
    /// (Burnham & Anderson; #2124). A relative likelihood, not a Bayes factor:
    /// it integrates over no prior. `None` when it exceeds `f64` range; the
    /// gap itself is `delta_aic`.
    pub evidence_ratio: Option<f64>,
    pub aic_conditional: f64,
    pub edf_corrected: f64,
    pub edf_conditional: f64,
}

/// One row of the diagnostic REML/LAML score table.
///
/// A REML/LAML gap between two fits is a log restricted-evidence ratio only
/// when the fits share the family, the data, and the unpenalized fixed-effect
/// space (identical parametric terms and penalty null spaces): REML integrates
/// the penalized coefficients but conditions on that space, so fits with
/// different fixed effects have restricted likelihoods on different
/// error contrasts. Nested smooths added to a common parametric part qualify;
/// a parametric term added or removed does not. The table is reported for that
/// case and never decides the winner.
#[derive(Clone, Debug, Serialize)]
pub struct ScoreRow {
    pub name: String,
    pub reml_score: Option<f64>,
    /// `reml_score − min reml_score` over the candidates that have one.
    pub delta_reml: Option<f64>,
    /// `exp(delta_reml)`: the restricted-evidence ratio of the best-scoring fit
    /// over this one, at plug-in `λ̂`, under the shared fixed-effect condition
    /// above. `None` without a `delta_reml` or when the ratio exceeds `f64`
    /// range.
    pub reml_criterion_ratio_best_over_model: Option<f64>,
    pub effective_dof: f64,
}

/// Refuse candidates that no information criterion can compare: different
/// response families or different observation counts.
fn check_comparable(candidates: &[ComparisonCandidate]) -> Result<(), String> {
    let Some(first) = candidates.first() else {
        return Err("compare_models requires at least one fit".to_string());
    };
    for cand in candidates {
        // Provenance first: it is the only check that ESTABLISHES one
        // experiment, so a disagreement here is decided before the necessary
        // conditions, which cannot add to it (#4556 P3).
        if let (Some(first_print), Some(cand_print)) =
            (first.response_fingerprint, cand.response_fingerprint)
            && first_print != cand_print
        {
            return Err(format!(
                "compare_models: cannot compare fits trained on different data \
                 (response fingerprints {first_print:#018x} vs {cand_print:#018x}); an AIC gap \
                 is an evidence ratio only between two fits of one experiment. Compare models \
                 fit to the same response, with the same weights, on the same rows."
            ));
        }
        if cand.family != first.family {
            return Err(format!(
                "compare_models: cannot compare fits of different response families \
                 ('{}' vs '{}'); their log-likelihoods are on incomparable base measures. \
                 Compare models fit to the same response under the same family.",
                first.family, cand.family
            ));
        }
        if cand.n_obs != first.n_obs {
            return Err(format!(
                "compare_models: cannot compare fits made on a different number of \
                 observations (n={} vs n={}); AIC scales with the sample size, so their \
                 difference is not an evidence ratio. Compare models fit to the same \
                 response, with the same weights, on the same rows.",
                first.n_obs, cand.n_obs
            ));
        }
        // The intercept-only deviance is a function of the response, the weights
        // and the family alone, so two fits of one experiment compute it from
        // the same inputs by the same code. It is a sum of `n` non-negative
        // per-row contributions, so its own forward error is
        // `γ_n·null_deviance`; a difference wider than the two values' bands
        // together is not rounding, it is different data (#4556 P3).
        if let (Some(first_null), Some(cand_null)) = (first.null_deviance, cand.null_deviance) {
            let band = gam_linalg::roundoff::accumulation_growth(first.n_obs)
                * (first_null.abs() + cand_null.abs());
            if !((first_null - cand_null).abs() <= band) {
                return Err(format!(
                    "compare_models: cannot compare fits whose intercept-only deviances differ \
                     ({first_null} vs {cand_null}, beyond the {band} their own summation can \
                     explain); that deviance reads the response, the weights and the family and \
                     nothing the model chooses, so these fits were not made on the same data. \
                     Compare models fit to the same response, with the same weights, on the \
                     same rows."
                ));
            }
        }
        for (label, value) in [
            ("aic_corrected", cand.aic_corrected),
            ("aic_conditional", cand.aic_conditional),
            ("edf_corrected", cand.edf_corrected),
            ("edf_conditional", cand.edf_conditional),
        ] {
            if !value.is_finite() {
                return Err(format!(
                    "compare_models: candidate '{}' has non-finite {label} {value}",
                    cand.name
                ));
            }
        }
        if let Some(score) = cand.reml_score
            && !score.is_finite()
        {
            return Err(format!(
                "compare_models: candidate '{}' has non-finite REML/LAML score {score}",
                cand.name
            ));
        }
    }
    Ok(())
}

/// `exp(log_ratio)` when it is a finite `f64`. A ratio past `f64::MAX` is
/// reported as absent rather than `inf`, which JSON cannot carry; the finite
/// log-scale gap beside it remains the exact comparison.
fn representable_exp(log_ratio: f64) -> Option<f64> {
    Some(log_ratio.exp()).filter(|ratio| ratio.is_finite())
}

/// The largest gap between two corrected AICs that says nothing about the models.
///
/// A smoothing search ends once at most `1/(2n)` of its criterion is left to gain
/// ([`criterion_statistical_resolution`]). An AIC counts log-likelihood twice, so each of the two
/// is known to `1/n`, and their gap to `2/n`.
fn aic_resolution(n_obs: usize) -> f64 {
    criterion_statistical_resolution(n_obs).map_or(0.0, |resolution| 2.0 * (resolution + resolution))
}

/// Rank fitted models on their smoothing-corrected AIC: lower wins. Models within
/// [`aic_resolution`] of the best one left are tied, and the one with the fewest coefficients goes
/// first; equal ones keep the order they came in.
///
/// A smooth that the data switch off leaves two models with the same fit. Their AICs then differ
/// only by where each search stopped, and without the tie that chose between them.
///
/// The corrected AIC (Wood, Pya & Säfken 2016) prices the effective degrees
/// of freedom a smooth spends *including* those spent by estimating its
/// smoothing parameter. The conditional AIC `−2ℓ + 2·tr(F)` treats `λ̂` as
/// known and so under-penalises a null smooth whose `λ̂` is finite, and the
/// REML/LAML score collapses its Occam term for the same smooth (#1362).
pub fn compare_models(
    mut candidates: Vec<ComparisonCandidate>,
) -> Result<ModelComparison, String> {
    check_comparable(&candidates)?;
    candidates.sort_by(|lhs, rhs| lhs.aic_corrected.total_cmp(&rhs.aic_corrected));
    let best_aic = candidates[0].aic_corrected;
    let aic_resolution = aic_resolution(candidates[0].n_obs);
    let mut rest = candidates.as_mut_slice();
    while let Some(best) = rest.first().map(|row| row.aic_corrected) {
        let tied = rest.partition_point(|row| row.aic_corrected - best <= aic_resolution);
        let (tie, after) = rest.split_at_mut(tied);
        tie.sort_by_key(|row| row.coefficients);
        rest = after;
    }

    let winner = candidates[0].name.clone();
    // Referenced to the genuine minimum REML score so its factors are `>= 1`,
    // not to whichever row the AIC ordering puts first.
    let best_reml = candidates
        .iter()
        .filter_map(|c| c.reml_score)
        .reduce(f64::min);
    let ranking = candidates
        .iter()
        .map(|row| {
            let delta_aic = row.aic_corrected - best_aic;
            RankedRow {
                name: row.name.clone(),
                aic_corrected: row.aic_corrected,
                delta_aic,
                evidence_ratio: representable_exp(0.5 * delta_aic),
                aic_conditional: row.aic_conditional,
                edf_corrected: row.edf_corrected,
                edf_conditional: row.edf_conditional,
            }
        })
        .collect();
    let score_table = candidates
        .iter()
        .map(|row| {
            let delta_reml = best_reml
                .zip(row.reml_score)
                .map(|(best, score)| score - best);
            ScoreRow {
                name: row.name.clone(),
                reml_score: row.reml_score,
                delta_reml,
                reml_criterion_ratio_best_over_model: delta_reml.and_then(representable_exp),
                effective_dof: row.edf_conditional,
            }
        })
        .collect();
    let evidence_summary = match candidates.get(1) {
        Some(runner_up)
            if (runner_up.aic_corrected - candidates[0].aic_corrected).abs() <= aic_resolution =>
        {
            let reason = if candidates[0].coefficients < runner_up.coefficients {
                format!("{winner} goes first because it has fewer coefficients")
            } else {
                "they also have the same number of coefficients".to_string()
            };
            format!(
                "{winner} and {} are tied, their aic_corrected differs by no more than {}; {reason}",
                runner_up.name,
                format_three_significant(aic_resolution)
            )
        }
        // The AIC gap is on the −2·log scale; `format_exp_ratio` exponentiates
        // its argument, so pass the halved gap (#2124).
        Some(runner_up) => format!(
            "{winner} wins by evidence ratio {} over {} (aic_corrected)",
            format_exp_ratio(0.5 * (runner_up.aic_corrected - best_aic)),
            runner_up.name
        ),
        None => format!("{winner} (single fit; no comparison)"),
    };
    Ok(ModelComparison {
        criterion: COMPARISON_CRITERION,
        ranking,
        winner,
        aic_resolution,
        evidence_summary,
        score_table,
    })
}

pub(crate) fn format_exp_ratio(log_ratio: f64) -> String {
    if !log_ratio.is_finite() {
        return "inf".to_string();
    }
    if log_ratio.abs() >= std::f64::consts::LN_10 * 3.0 {
        return format!("1e{:+.1}", log_ratio / std::f64::consts::LN_10);
    }
    format_three_significant(log_ratio.exp())
}

pub(crate) fn format_three_significant(value: f64) -> String {
    if value == 0.0 {
        return "0".to_string();
    }
    if !value.is_finite() {
        return format!("{value}");
    }
    let exponent = value.abs().log10().floor() as i32;
    if exponent >= 3 {
        return format!("{value:.2e}");
    }
    let decimals = (2 - exponent).max(0) as usize;
    let scale = 10f64.powi(decimals as i32);
    let rounded = (value * scale).abs().round() / scale * value.signum();
    format!("{rounded:.decimals$}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_models_delta_and_evidence_ratio_never_contradict_winner_gh1465() {
        // Regression for #1465: the ranking `delta_aic` / `evidence_ratio` must be
        // measured on the SAME scale that orders the table (`aic_corrected`), so
        // every row's delta is >= 0 and its
        // evidence ratio >= 1 — the table must never claim a non-winner beats the
        // declared winner. The scenario is exactly the case the comparison
        // exists to handle: AIC and raw REML DISAGREE. `m1` is the AIC winner
        // but does NOT carry the minimum raw REML (`m2` does) — the noise
        // extra-term case from the issue.
        //
        // `aic_corrected` is set to 2*edf, so the AIC order is m1 < m2 < m3
        // while the REML order has m2 lowest.
        let cand = |name: &str, score: f64, edf: f64| ComparisonCandidate {
            name: name.to_string(),
            family: "gaussian".to_string(),
            n_obs: 100,
            // One experiment: every candidate reads the same response.
            response_fingerprint: Some(0x5eed_0000_0000_0001),
            null_deviance: Some(412.5),
            aic_corrected: 2.0 * edf,
            aic_conditional: 2.0 * edf,
            edf_corrected: edf,
            edf_conditional: edf,
            coefficients: 10,
            reml_score: Some(score),
        };
        // raw REML : m2 (41.605) < m1 (53.748) < m3 (120.011)
        // AIC=2*edf: m1 (100)    < m2 (102)    < m3 (130)
        let candidates = vec![
            cand("m1", 53.748, 50.0),
            cand("m2", 41.605, 51.0),
            cand("m3", 120.011, 65.0),
        ];
        let cmp = compare_models(candidates).expect("comparison");

        assert_eq!(cmp.winner, "m1", "AIC winner");
        // No ranking row may contradict the declared winner.
        for row in &cmp.ranking {
            assert!(
                row.delta_aic >= 0.0,
                "ranking delta for {} must be >= 0, got {}",
                row.name,
                row.delta_aic
            );
            assert!(
                row.evidence_ratio.is_some_and(|ratio| ratio >= 1.0 - 1e-12),
                "ranking evidence_ratio for {} must be >= 1, got {:?}",
                row.name,
                row.evidence_ratio
            );
        }
        let winner_row = cmp.ranking.iter().find(|r| r.name == "m1").unwrap();
        assert!(winner_row.delta_aic.abs() < 1e-12, "winner delta == 0");
        assert!(
            winner_row.evidence_ratio == Some(1.0),
            "winner evidence_ratio == 1"
        );

        // The raw-REML score table is referenced to the genuine minimum raw REML
        // (m2), so its best-over-model Bayes factors are also coherent (>= 1).
        for row in &cmp.score_table {
            assert!(
                row.delta_reml.is_some_and(|delta| delta >= 0.0),
                "score-table delta_reml for {} must be >= 0, got {:?}",
                row.name,
                row.delta_reml
            );
            assert!(
                row.reml_criterion_ratio_best_over_model
                    .is_some_and(|factor| factor >= 1.0 - 1e-12),
                "score-table reml_criterion_ratio_best_over_model for {} must be >= 1, got {:?}",
                row.name,
                row.reml_criterion_ratio_best_over_model
            );
        }
        // m2 carries the minimum raw REML, so its raw delta is exactly 0.
        let m2 = cmp.score_table.iter().find(|r| r.name == "m2").unwrap();
        assert!(
            m2.delta_reml.is_some_and(|delta| delta.abs() < 1e-12),
            "the minimum-raw-REML row has delta_reml 0"
        );
    }

    // ── compare_models ranks on the smoothing-corrected AIC (#1362, slop G2) ──
    //
    // These tests pin the ranking contract on `compare_models` with controlled
    // inputs. They need no fitted GAM or Python wheel.

    fn cand(name: &str, reml: f64, aic_conditional: f64, aic_corrected: f64) -> ComparisonCandidate {
        ComparisonCandidate {
            name: name.to_string(),
            family: "Gaussian Identity".to_string(),
            n_obs: 200,
            // One experiment: every candidate reads the same response.
            response_fingerprint: Some(0x5eed_0000_0000_0002),
            null_deviance: Some(318.25),
            aic_corrected,
            aic_conditional,
            edf_corrected: 6.0,
            edf_conditional: 5.0,
            coefficients: 10,
            reml_score: Some(reml),
        }
    }

    /// A smooth of pure noise that the search switches off: both models are the same fit, and
    /// their AICs differ by where the searches stopped, on either side. At 200 rows that is a gap
    /// of up to 0.01.
    #[test]
    fn models_the_searches_cannot_separate_are_ranked_by_size() {
        let sized = |name: &str, aic_corrected: f64, coefficients: usize| ComparisonCandidate {
            coefficients,
            ..cand(name, 100.0, aic_corrected, aic_corrected)
        };
        let order = |candidates: &[ComparisonCandidate]| {
            let comparison = compare_models(candidates.to_vec()).expect("one experiment compares");
            assert_eq!(comparison.aic_resolution, 0.01);
            assert_eq!(comparison.winner, comparison.ranking[0].name);
            assert!(comparison.ranking.iter().all(|row| row.delta_aic >= 0.0));
            assert!(comparison.ranking[0].delta_aic <= comparison.aic_resolution);
            let names: Vec<String> =
                comparison.ranking.iter().map(|row| row.name.clone()).collect();
            (names.join(" "), comparison.evidence_summary)
        };
        for gap in [-0.0095, -0.0007, 0.0, 0.0095] {
            let pair = [sized("noise", 300.0 + gap, 19), sized("truth", 300.0, 10)];
            let (names, summary) = order(&pair);
            assert_eq!(names, "truth noise", "gap {gap}");
            assert_eq!(
                summary,
                "truth and noise are tied, their aic_corrected differs by no more than 0.0100; \
                 truth goes first because it has fewer coefficients"
            );
        }
        // Beyond the resolution the AIC decides, whatever the sizes.
        let (names, summary) = order(&[sized("small", 300.0, 10), sized("large", 299.985, 19)]);
        assert_eq!(names, "large small");
        assert!(summary.starts_with("large wins by evidence ratio 1.01 over small"), "{summary}");
        // A tie reaches as far as the resolution from its lowest AIC, not from row to row.
        let chain = [sized("a", 300.0, 30), sized("b", 300.008, 20), sized("c", 300.016, 10)];
        assert_eq!(order(&chain).0, "b a c");
        // Models of one size keep the order of their AICs, and equal ones the order given.
        let (names, summary) = order(&[sized("first", 300.0, 10), sized("second", 300.0, 10)]);
        assert_eq!(names, "first second");
        assert!(summary.ends_with("the same number of coefficients"), "{summary}");
    }

    /// #4556 P3. The fingerprint is what ESTABLISHES one experiment, so it
    /// refuses a pair the necessary conditions cannot: same family, same `n`,
    /// same intercept-only deviance, different data. A candidate carrying none
    /// establishes nothing and is held to those conditions instead, which is
    /// the only case where they still decide.
    #[test]
    fn compare_models_refuses_candidates_whose_response_fingerprints_disagree_4556() {
        let first = cand("first", 180.5, 100.0, 101.0);
        let mut second = cand("second", 177.4, 99.0, 103.0);
        // Everything a summary can publish about the data agrees.
        second.null_deviance = first.null_deviance;
        assert_eq!(first.n_obs, second.n_obs);
        assert_eq!(first.family, second.family);
        compare_models(vec![first.clone(), second.clone()])
            .expect("one experiment compares under matching fingerprints");

        let mut other_data = second.clone();
        other_data.response_fingerprint = Some(0x5eed_0000_0000_00ff);
        let refusal = compare_models(vec![first.clone(), other_data.clone()])
            .expect_err("two experiments must not be ranked against each other");
        assert!(
            refusal.contains("trained on different data"),
            "the refusal must name what it established: {refusal}"
        );

        // No fingerprint, no provenance: the pair falls back to the necessary
        // conditions, which this pair passes.
        other_data.response_fingerprint = None;
        compare_models(vec![first, other_data])
            .expect("a candidate with no fingerprint is held to the necessary conditions");
    }

    /// #4556 P3. Two fits of one family with the same `n` can still be two
    /// experiments. The intercept-only deviance reads the response, the weights
    /// and the family and nothing the model chooses, so a difference in it is a
    /// difference in the data and the comparison refuses rather than reporting
    /// an evidence ratio between datasets. A difference inside the band that
    /// deviance's own summation can explain is not one, and must still compare;
    /// a candidate that publishes none is tested on `n` and the family alone,
    /// which is what this check can establish and all it claims.
    #[test]
    fn compare_models_refuses_candidates_whose_null_deviance_disagrees_4556() {
        let mut first = cand("first", 180.5, 100.0, 101.0);
        let mut second = cand("second", 177.4, 99.0, 103.0);
        // The necessary-condition path: neither fit established its provenance,
        // which is the only case where the null deviance still decides.
        first.response_fingerprint = None;
        second.response_fingerprint = None;
        // Positive control: the pair compares while the two agree.
        compare_models(vec![first.clone(), second.clone()]).expect("one experiment compares");

        let null = first.null_deviance.expect("the fixture publishes one");
        let band = gam_linalg::roundoff::accumulation_growth(first.n_obs) * 2.0 * null;
        second.null_deviance = Some(null + 0.5 * band);
        compare_models(vec![first.clone(), second.clone()])
            .expect("a rounding-level difference is what one experiment can produce");

        second.null_deviance = Some(null * 1.05);
        let refusal = compare_models(vec![first.clone(), second.clone()])
            .expect_err("two experiments must not be ranked against each other");
        assert!(
            refusal.contains("intercept-only deviances differ"),
            "the refusal must name what it observed: {refusal}"
        );

        first.null_deviance = None;
        compare_models(vec![first, second])
            .expect("a fit publishing no null deviance is tested on n and the family alone");
    }

    #[test]
    fn compare_models_ranks_on_corrected_not_conditional_aic() {
        // The noise-augmented `big` has the lower REML score AND the lower
        // conditional AIC — the two criteria that treat λ̂ as known. Its
        // corrected AIC, which prices the EDF its smoothing-parameter
        // uncertainty spends, is higher, so the winner must be `small`.
        let small = cand("small", 180.5, 100.0, 101.0);
        let big = cand("big", 177.4, 99.0, 103.0);
        let cmp = compare_models(vec![big, small]).expect("compare");
        assert_eq!(cmp.criterion, "aic_corrected");
        assert_eq!(cmp.winner, "small");
        assert_eq!(cmp.ranking[0].name, "small");
        assert!((cmp.ranking[1].delta_aic - 2.0).abs() < 1e-12);
        assert!((cmp.ranking[1].aic_conditional - 99.0).abs() < 1e-12);
        // The REML table keeps its own ordering on its own labelled scale.
        let big_row = cmp.score_table.iter().find(|r| r.name == "big").unwrap();
        assert_eq!(big_row.delta_reml, Some(0.0));
    }

    #[test]
    fn ranking_evidence_ratio_is_akaike_evidence_ratio_not_its_square() {
        // #2124: for an AIC gap Δ the winner-over-loser evidence ratio is
        // `exp(½Δ)`, not `exp(Δ)`. The REML table stays `exp(Δreml)`.
        let delta_aic = 27.68_f64;
        let winner = cand("winner", 100.0, 0.0, 0.0);
        let loser = cand("loser", 110.0, delta_aic, delta_aic);
        let cmp = compare_models(vec![winner, loser]).expect("compare");
        assert_eq!(cmp.winner, "winner");
        let loser_row = cmp.ranking.iter().find(|r| r.name == "loser").unwrap();
        assert!((loser_row.delta_aic - delta_aic).abs() < 1e-9);
        let expected = (0.5 * delta_aic).exp();
        assert!(loser_row
            .evidence_ratio
            .is_some_and(|ratio| (ratio / expected - 1.0).abs() < 1e-9));
        let loser_score_row = cmp.score_table.iter().find(|r| r.name == "loser").unwrap();
        assert!(
            loser_score_row
                .reml_criterion_ratio_best_over_model
                .is_some_and(|factor| (factor / 10.0_f64.exp() - 1.0).abs() < 1e-9)
        );
        assert!(cmp.evidence_summary.contains("winner wins by evidence ratio 1e+6.0 over loser"));
    }

    #[test]
    fn a_ratio_past_the_float_range_is_absent_and_its_gap_stays() {
        let cmp = compare_models(vec![cand("a", 100.0, 0.0, 0.0), cand("b", 100.0, 0.0, 1500.0)])
            .expect("compare");
        assert_eq!(cmp.ranking[1].evidence_ratio, None);
        assert_eq!(cmp.ranking[1].delta_aic, 1500.0);
    }

    #[test]
    fn compare_models_rejects_pure_noise_smooth_despite_lower_evidence() {
        // Seed-3000 numbers from the #1362 reproduction. The noise-augmented
        // `big` has the lower raw REML score but spends ~7.5 extra EDF without
        // improving the likelihood; on the Gaussian scale-counted AICs
        // (`−2ℓ + 2(edf + 1)`) the small model wins.
        let small = cand("small", 180.526, 79.669, 81.2);
        let big = cand("big", 177.404, 94.742, 97.9);
        assert!(big.reml_score < small.reml_score);
        let cmp = compare_models(vec![small, big]).expect("compare");
        assert_eq!(cmp.winner, "small");
        let big_row = cmp.score_table.iter().find(|r| r.name == "big").unwrap();
        assert!(big_row
            .reml_score
            .is_some_and(|score| (score - 177.404).abs() < 1e-9));
    }

    #[test]
    fn compare_models_keeps_power_for_a_relevant_smooth() {
        // Seed-3000 relevant-z numbers: a genuinely relevant smooth lowers the
        // REML score and the AICs, so the bigger model must still win.
        let small = cand("small", 1025.067, 753.47, 755.0);
        let big = cand("big", 199.509, 96.83, 99.9);
        let cmp = compare_models(vec![small, big]).expect("compare");
        assert_eq!(cmp.winner, "big");
    }

    #[test]
    fn compare_models_rejects_mismatched_observation_counts() {
        let mut other_n = cand("big_n", 100.0, 50.0, 51.0);
        other_n.n_obs = 500;
        let err = compare_models(vec![cand("a", 100.0, 50.0, 51.0), other_n])
            .expect_err("cross-n comparison must be rejected");
        assert!(err.contains("number of observations") && err.contains("500"));
    }

    #[test]
    fn compare_models_rejects_mismatched_family() {
        let mut other_family = cand("pois", 100.0, 50.0, 51.0);
        other_family.family = "Poisson Log".to_string();
        let err = compare_models(vec![cand("a", 100.0, 50.0, 51.0), other_family])
            .expect_err("cross-family comparison must be rejected");
        assert!(err.contains("different response families"));
    }

    #[test]
    fn compare_models_refuses_non_finite_criterion() {
        let err = compare_models(vec![cand("a", 100.0, 50.0, f64::NAN)])
            .expect_err("a NaN corrected AIC cannot rank");
        assert!(err.contains("non-finite aic_corrected"));
    }

    #[test]
    fn a_candidate_without_a_comparable_criterion_ranks_and_reports_none_2627() {
        // #2627: a fit without null-space metadata has no comparable REML/LAML
        // criterion. It still ranks on the corrected AIC, and its score-table
        // row reports the absence. The other rows keep their factors,
        // referenced among themselves.
        let mut no_reml = cand("no_reml", 0.0, 86.0, 88.0);
        no_reml.reml_score = None;
        let standard = cand("standard", 120.0, 84.0, 86.0);
        let other = cand("other", 125.0, 86.0, 88.0);
        let cmp = compare_models(vec![no_reml, standard, other]).expect("compare");
        assert_eq!(cmp.winner, "standard");
        let no_reml_row = cmp.score_table.iter().find(|r| r.name == "no_reml").unwrap();
        assert_eq!(no_reml_row.reml_score, None);
        assert_eq!(no_reml_row.delta_reml, None);
        assert_eq!(no_reml_row.reml_criterion_ratio_best_over_model, None);
        let other_row = cmp.score_table.iter().find(|r| r.name == "other").unwrap();
        assert!(other_row
            .delta_reml
            .is_some_and(|delta| (delta - 5.0).abs() < 1e-12));
    }
}
