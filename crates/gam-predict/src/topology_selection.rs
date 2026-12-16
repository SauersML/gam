//! Select a topology by fitting every candidate and ranking their evidence (#2899 P10).
//!
//! Each candidate fills the formula's `s(..., bs=auto)` term. When the fit has a
//! latent block, that block is refitted on each candidate manifold as well.
//!
//! The candidate loop, the per-candidate formula and request, the fits, the evidence each
//! fitted model publishes and the ranking all happen here.

use gam_data::EncodedDataset;
use gam_models::fit_orchestration::{FitConfig, WorkflowError, fit_required_columns};
use gam_models::inference::model::FittedModel;
use gam_models::inference::model_payload_builders::fit_formula_to_payload;
use gam_models::inference::saved_summary::saved_model_summary;
use gam_solve::{
    TopologyCandidateEvidence, TopologyCandidateFailure, TopologyCandidateFailureStage,
    TopologyCandidateOutcome, TopologyCandidateSelectionResult, TopologySelectionScoreKind,
    TopologySelectionScoreScale, select_topology_candidate_lifecycle,
};
use gam_terms::topology::{AutoSmooth, Topology, TopologyCandidate};

/// What a selection fits.
pub struct TopologySelectionRequest<'a> {
    /// The formula; its `s(..., bs=auto)` term, if any, is each candidate's to fill. A
    /// response column name alone stands for `response ~ s(<columns>, bs=auto)` over
    /// every column that the fit does not already use.
    pub formula: &'a str,
    /// The candidates by name. `None` is every named topology that takes the number of
    /// columns of the `bs=auto` term.
    pub candidates: Option<Vec<(String, TopologyCandidate)>>,
    /// The latent block each candidate retopologizes: its `manifold` becomes the
    /// candidate's name. `None` means the document's only latent, if it has one.
    pub latent: Option<&'a str>,
    pub score_kind: TopologySelectionScoreKind,
    pub score_scale: TopologySelectionScoreScale,
    /// The scalar fit request document every candidate is fitted with.
    pub config_json: Option<&'a str>,
}

/// A completed topology selection.
pub struct TopologySelection {
    pub result: TopologyCandidateSelectionResult,
    /// The fitted model of every candidate that ranks, by name.
    pub fits: Vec<(String, FittedModel)>,
    /// The typed error of every candidate whose fit failed, by name, so a front door can
    /// surface the resume evidence it carries.
    pub fit_errors: Vec<(String, WorkflowError)>,
}

/// `response ~ s(<columns>, bs=auto)` over the columns of `dataset` that neither the
/// response nor `config` (weights, offset, ...) reads.
pub(crate) fn auto_topology_formula(
    dataset: &EncodedDataset,
    response: &str,
    config: &FitConfig,
) -> Result<String, String> {
    let response = response.trim();
    if !dataset.headers.iter().any(|name| name == response) {
        return Err(format!("response column {response:?} not found in data"));
    }
    let parsed = gam_terms::inference::formula_dsl::parse_formula(&format!("{response} ~ 1"))
        .map_err(|error| error.to_string())?;
    let used = fit_required_columns(&parsed, &config.clone().resolve()?)
        .map_err(|error| error.to_string())?;
    let features: Vec<&str> = dataset
        .headers
        .iter()
        .filter(|name| !used.contains(*name))
        .map(String::as_str)
        .collect();
    if features.is_empty() {
        return Err("topology selection needs at least one column to smooth".to_string());
    }
    Ok(format!("{response} ~ s({}, bs=auto)", features.join(", ")))
}

fn failure(
    name: &str,
    stage: TopologyCandidateFailureStage,
    message: String,
    evidence_at_failure: Option<f64>,
) -> TopologyCandidateOutcome {
    TopologyCandidateOutcome::Failed(TopologyCandidateFailure {
        name: name.to_string(),
        stage,
        message,
        evidence_at_failure,
    })
}

/// The evidence a candidate's fitted model publishes, read under the one field each is
/// published as; the error carries the criterion when the model published one.
fn candidate_evidence(
    name: &str,
    model: &FittedModel,
    n_obs: usize,
) -> Result<TopologyCandidateEvidence, (String, Option<f64>)> {
    let summary = saved_model_summary(model).map_err(|error| (error.to_string(), None))?;
    let raw_reml = summary.raw_reml_score.ok_or_else(|| {
        (
            format!(
                "the candidate publishes no criterion: {}",
                summary.reml_score_unavailable.unwrap_or("no reason recorded")
            ),
            None,
        )
    })?;
    let effective_dim = summary
        .edf_total
        .ok_or_else(|| ("the candidate summary publishes no edf_total".to_string(), Some(raw_reml)))?;
    Ok(TopologyCandidateEvidence {
        name: name.to_string(),
        raw_reml,
        laml: None,
        null_dim: summary.null_dim,
        null_space_logdet: summary.null_space_logdet,
        effective_dim,
        basis_size: summary.coefficients.len(),
        n_obs,
    })
}

/// The request document with `latent`'s manifold set to `manifold`.
fn retopologized_document(
    document: &serde_json::Map<String, serde_json::Value>,
    latent: &str,
    manifold: &str,
) -> Result<String, String> {
    let mut document = document.clone();
    let entry = document
        .get_mut("latent_coordinates")
        .and_then(|latents| latents.get_mut(latent))
        .and_then(serde_json::Value::as_object_mut)
        .ok_or_else(|| format!("topology selection latent {latent:?} not found"))?;
    entry.insert("manifold".to_string(), serde_json::Value::String(manifold.to_string()));
    serde_json::to_string(&document).map_err(|err| err.to_string())
}

/// Fit every candidate and rank their evidence.
///
/// One complete converged fit per candidate: no screening pass and no survivor
/// truncation can change the winner. A candidate that cannot be assembled, whose fit
/// fails, or whose evidence is unusable is a failed outcome beside the others. Candidate
/// order is kept end to end; the lifecycle breaks exact ties by it.
pub fn select_topology(
    dataset: &EncodedDataset,
    request: TopologySelectionRequest<'_>,
) -> Result<TopologySelection, String> {
    let document: serde_json::Map<String, serde_json::Value> = match request.config_json {
        Some(raw) if !raw.trim().is_empty() => {
            serde_json::from_str(raw).map_err(|err| format!("invalid fit config object: {err}"))?
        }
        _ => serde_json::Map::new(),
    };
    let formula = if request.formula.contains('~') {
        request.formula.to_string()
    } else {
        let config = gam_config::parse_fit_config_json(request.config_json)?;
        auto_topology_formula(dataset, request.formula, &config)?
    };
    let latents = document.get("latent_coordinates").and_then(serde_json::Value::as_object);
    let latent = match (request.latent, latents) {
        (None, Some(latents)) if latents.len() > 1 => {
            return Err("topology selection has several latents; name the one to race".to_string());
        }
        (None, Some(latents)) => latents.keys().next().map(String::as_str),
        (latent, _) => latent,
    };
    let n_obs = dataset.values.nrows();
    if let Some(latent) = latent {
        let rows = document
            .get("latent_coordinates")
            .and_then(|latents| latents.get(latent))
            .and_then(|entry| entry.get("n"))
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| format!("topology selection latent {latent:?} not found"))?;
        if rows as usize != n_obs {
            return Err(format!(
                "topology selection latent {latent:?} has n={rows}, but data has {n_obs} rows"
            ));
        }
    }
    let auto = AutoSmooth::find(&formula)?;
    if auto.is_none() && latent.is_none() {
        return Err("a topology race needs an s(..., bs=auto) term in the formula".to_string());
    }
    let candidates = request.candidates.unwrap_or_else(|| {
        Topology::ALL
            .into_iter()
            .filter(|topology| auto.as_ref().is_none_or(|term| topology.takes(term.columns())))
            .map(|topology| (topology.name().to_string(), TopologyCandidate::Named(topology)))
            .collect()
    });
    let mut names = std::collections::BTreeSet::new();
    for (name, _) in &candidates {
        if !names.insert(name.as_str()) {
            return Err(format!("two topology candidates have the name {name:?}"));
        }
    }
    let minimum = if latent.is_some() { 1 } else { 2 };
    if candidates.len() < minimum {
        return Err(format!(
            "a topology race needs at least {minimum} candidate(s), and it has {}",
            candidates.len()
        ));
    }
    let mut outcomes = Vec::with_capacity(candidates.len());
    let mut fits = Vec::with_capacity(candidates.len());
    let mut fit_errors = Vec::new();
    for (name, candidate) in candidates {
        let filled = match &auto {
            Some(term) => term.fill(&candidate),
            None => Ok(formula.clone()),
        };
        let prepared = filled.and_then(|formula| {
            let config_json = match latent {
                Some(latent) => Some(retopologized_document(&document, latent, &name)?),
                None => request.config_json.map(str::to_string),
            };
            let config = gam_config::parse_fit_config_json(config_json.as_deref())?;
            Ok((formula, config))
        });
        let (formula, config) = match prepared {
            Ok(prepared) => prepared,
            Err(message) => {
                outcomes.push(failure(
                    &name,
                    TopologyCandidateFailureStage::Assembly,
                    message,
                    None,
                ));
                continue;
            }
        };
        match fit_formula_to_payload(formula, dataset, &config) {
            Ok(payload) => {
                let model = FittedModel::from_payload(payload);
                match candidate_evidence(&name, &model, n_obs) {
                    Ok(evidence) => {
                        outcomes.push(TopologyCandidateOutcome::Fitted(evidence));
                        fits.push((name, model));
                    }
                    Err((message, evidence_at_failure)) => outcomes.push(failure(
                        &name,
                        TopologyCandidateFailureStage::Evidence,
                        message,
                        evidence_at_failure,
                    )),
                }
            }
            Err(error) => {
                outcomes.push(failure(
                    &name,
                    TopologyCandidateFailureStage::Fit,
                    error.to_string(),
                    None,
                ));
                fit_errors.push((name, error));
            }
        }
    }
    let result = select_topology_candidate_lifecycle(
        outcomes,
        request.score_kind,
        request.score_scale,
    )?;
    Ok(TopologySelection {
        result,
        fits,
        fit_errors,
    })
}
