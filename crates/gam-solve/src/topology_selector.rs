//! The REML / LAML criterion by which models with different penalty null spaces compare.

use crate::evidence::TopologyScoreScale;

const TK_LOG_2PI: f64 = 1.8378770664093453_f64;

/// Stage at which a topology candidate became non-selectable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TopologyCandidateFailureStage {
    Assembly,
    Fit,
    Evidence,
}

impl TopologyCandidateFailureStage {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Assembly => "assembly",
            Self::Fit => "fit",
            Self::Evidence => "evidence",
        }
    }
}

}

pub fn tk_normalized_score(
    raw_reml: f64,
    null_dim: f64,
    null_space_logdet: Option<f64>,
    n_obs: usize,
    score_scale: TopologyScoreScale,
) -> Result<f64, String> {
    tk_normalized_score_with_resolution(
        raw_reml,
        None,
        null_dim,
        null_space_logdet,
        n_obs,
        score_scale,
    )
    .map(|(score, _)| score)
}

/// One fit's cross-model comparable REML/LAML criterion: its raw criterion plus
/// the rank-aware Tierney-Kadane normalizer over the penalty null space,
/// unscaled.
///
/// Every surface that publishes a `reml_score` beside the raw criterion reads it
/// here: the saved-model summary, `compare_models`, and the HTML report. A fit
/// with no null-space metadata has no comparable criterion, and `Ok(None)` says
/// so. Publishing its raw criterion under the comparable name would label a
/// number without the normalizer as one with it (#2627); the raw criterion stays
/// published as `raw_reml_score`.
pub fn comparable_reml_score(
    raw_reml_score: f64,
    null_dim: Option<f64>,
    null_space_logdet: Option<f64>,
) -> Result<Option<f64>, String> {
    let Some(null_dim) = null_dim else {
        return Ok(None);
    };
    tk_normalized_score(
        raw_reml_score,
        null_dim,
        null_space_logdet,
        1,
        TopologyScoreScale::PerObservation,
    )
    .map(Some)
}

/// [`tk_normalized_score`] carrying the score's own numerical RESOLUTION
/// through the same normalization (#2729).
///
/// `raw_reml_roundoff` is the forward-error bound the evidence producer
/// accumulated for `raw_reml`. It is a bound on an ABSOLUTE error, so the TK
/// normalizer's own rounding is added to it in absolute terms and the common
/// divisor scales it exactly as it scales the score — no tolerance is chosen
/// anywhere. `None` in propagates to `None` out: an unmeasured resolution must
/// not become a zero one.
pub(crate) fn tk_normalized_score_with_resolution(
    raw_reml: f64,
    raw_reml_roundoff: Option<f64>,
    null_dim: f64,
    null_space_logdet: Option<f64>,
    n_obs: usize,
    score_scale: TopologyScoreScale,
) -> Result<(f64, Option<f64>), String> {
    let normalizer = topology_tk_normalizer(Some(null_dim), null_space_logdet)?;
    let tk = raw_reml + normalizer;
    // The normalizer is itself a rounded sum of two products; the addition that
    // folds it into `raw_reml` rounds on the magnitude of the result.
    let tk_roundoff = raw_reml_roundoff.map(|bound| {
        bound + gam_linalg::roundoff::UNIT_ROUNDOFF * (3.0 * normalizer.abs() + tk.abs())
    });
    let scale = match score_scale {
        TopologyScoreScale::PerObservation => {
            if n_obs == 0 {
                return Err("topology selection requires n_obs > 0".to_string());
            }
            n_obs as f64
        }
    };
    let score = tk / scale;
    let resolution =
        tk_roundoff.map(|bound| bound / scale + gam_linalg::roundoff::UNIT_ROUNDOFF * score.abs());
    Ok((score, resolution))
}

fn topology_tk_normalizer(
    null_dim: Option<f64>,
    null_space_logdet: Option<f64>,
) -> Result<f64, String> {
    let null_dim = null_dim.ok_or_else(|| {
        "topology evidence requires null-dimension metadata for TK normalization".to_string()
    })?;
    // A null dimension is a count carried as f64 (`null_space_dim as f64` on every
    // producer), so it is exact: refuse a negative one and read zero as zero (#2469).
    if !null_dim.is_finite() || null_dim < 0.0 {
        return Err("topology evidence null dimension must be finite and non-negative".to_string());
    }
    if null_dim == 0.0 {
        return Ok(0.0);
    }
    let logdet = null_space_logdet.ok_or_else(|| {
        "topology evidence TK normalizer requires null-space Hessian logdet".to_string()
    })?;
    if !logdet.is_finite() {
        return Err("topology evidence null-space Hessian logdet must be finite".to_string());
    }
    Ok(-0.5 * null_dim.max(0.0) * TK_LOG_2PI + 0.5 * logdet)
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comparable_reml_score_without_null_space_metadata_is_absent_2627() {
        // #2627: without the penalty null space there is no Tierney-Kadane
        // normalizer, so the comparable criterion is absent, not the raw one.
        assert_eq!(comparable_reml_score(51.973668, None, None), Ok(None));
        // With metadata it is the raw criterion plus the normalizer (the CLI
        // before/after fixture: null_dim 1, null-space logdet log 200).
        let logdet = 200.0_f64.ln();
        let comparable = comparable_reml_score(51.973668, Some(1.0), Some(logdet))
            .expect("the normalizer evaluates with metadata")
            .expect("a fit with metadata has a comparable criterion");
        let expected = 51.973668 - 0.5 * (2.0 * std::f64::consts::PI).ln() + 0.5 * logdet;
        assert!(
            (comparable - expected).abs() < 1e-12,
            "comparable criterion {comparable} should be {expected}"
        );
    }
}
