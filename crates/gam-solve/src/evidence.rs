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
    /// Value identity of the rows this fit was trained on, response and prior weights
    /// ([`crate::model_types::training_response_fingerprint`]). `None` for a model saved before the
    /// fit recorded one, and for a route whose response is not a `(response, weights)` pair.
    pub response_fingerprint: Option<u64>,
    /// Deviance of the intercept-only model on the training data. It reads the response, the prior
    /// weights and the family, and nothing that the candidate chooses. `None` for a fit with no
    /// single intercept, with an offset, or saved before the value was recorded.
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
        // A sum of `n` terms of one sign is off by at most `γ_n` of itself. A difference beyond the
        // bands of both sums is not rounding, it is different data.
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
    criterion_statistical_resolution(n_obs as f64)
        .map_or(0.0, |resolution| 2.0 * (resolution + resolution))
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

    /// A fit of one experiment's 200 rows.
    fn cand(name: &str, reml: f64, aic_conditional: f64, aic_corrected: f64) -> ComparisonCandidate {
        ComparisonCandidate {
            name: name.to_string(),
            family: "Gaussian Identity".to_string(),
            n_obs: 200,
            response_fingerprint: Some(0x5eed),
            null_deviance: Some(318.25),
            aic_corrected,
            aic_conditional,
            edf_corrected: 6.0,
            edf_conditional: 5.0,
            coefficients: 10,
            reml_score: Some(reml),
        }
    }

    /// The corrected AIC decides alone: the two scores that take the smoothing strengths as known
    /// prefer `noise` (#1362). Every gap is measured from the best row of its own column, so none
    /// beats the winner (#1465). A gap `Δ` between AICs is the evidence ratio `exp(Δ/2)` (#2124),
    /// which is absent beyond the range of a float, and a fit without a criterion says so (#2627).
    #[test]
    fn the_corrected_aic_orders_the_table_and_every_gap_is_from_the_best_row() {
        let without_score =
            ComparisonCandidate { reml_score: None, ..cand("plain", 0.0, 104.0, 104.0) };
        let found = compare_models(vec![
            without_score,
            cand("noise", 177.4, 99.0, 103.0),
            cand("far", 187.4, 1600.0, 1601.0),
            cand("small", 180.4, 100.0, 101.0),
        ])
        .expect("one experiment");
        assert_eq!((found.criterion, found.winner.as_str()), ("aic_corrected", "small"));
        assert_eq!(
            found.evidence_summary,
            "small wins by evidence ratio 2.72 over noise (aic_corrected)"
        );
        // The gap of the AICs, the logarithm of its ratio, and the gap of the criteria.
        let expected = [
            ("small", 0.0, Some(0.0), Some(3.0)),
            ("noise", 2.0, Some(1.0), Some(0.0)),
            ("plain", 3.0, Some(1.5), None),
            ("far", 1500.0, None, Some(10.0)),
        ];
        let rows = found.ranking.iter().zip(&found.score_table);
        for ((row, score), (name, gap, log_ratio, reml_gap)) in rows.zip(expected) {
            assert_eq!((row.name.as_str(), score.name.as_str()), (name, name));
            assert_eq!(row.delta_aic, gap);
            for (found, expected) in [
                (row.evidence_ratio, log_ratio.map(f64::exp)),
                (score.delta_reml, reml_gap),
                (score.reml_criterion_ratio_best_over_model, reml_gap.map(f64::exp)),
            ] {
                assert_eq!(found.is_some(), expected.is_some(), "{name}");
                let (found, expected) = (found.unwrap_or(0.0), expected.unwrap_or(0.0));
                assert!((found - expected).abs() <= 1e-11 * expected.max(1.0), "{name}: {found}");
            }
        }
        assert_eq!(format_exp_ratio(13.84), "1e+6.0");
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

    /// #4556: the fingerprints decide where both fits carry one. The family, the number of rows and
    /// the deviance of the intercept alone, up to its rounding, have to agree in any case.
    #[test]
    fn fits_of_two_experiments_are_refused_4556() {
        let cases: [(fn(&mut ComparisonCandidate), Option<&str>); 9] = [
            (|_| (), None),
            (|other| other.response_fingerprint = Some(0xff), Some("trained on different data")),
            (|other| other.response_fingerprint = None, None),
            (|other| other.null_deviance = Some(318.25 * (1.0 + 1e-14)), None),
            (|other| other.null_deviance = Some(334.0), Some("intercept-only deviances differ")),
            (|other| other.null_deviance = None, None),
            (|other| other.n_obs = 500, Some("observations (n=200 vs n=500)")),
            (|other| other.family = "Poisson Log".to_string(), Some("different response families")),
            (|other| other.aic_corrected = f64::NAN, Some("non-finite aic_corrected")),
        ];
        for (change, refusal) in cases {
            let mut other = cand("other", 177.4, 99.0, 103.0);
            change(&mut other);
            let found = compare_models(vec![cand("first", 180.5, 100.0, 101.0), other]).err();
            assert_eq!(found.is_some(), refusal.is_some(), "{found:?}, not {refusal:?}");
            let found = found.unwrap_or_default();
            assert!(found.contains(refusal.unwrap_or_default()), "{found}, not {refusal:?}");
        }
    }
}
