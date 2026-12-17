//! Select a topology by fitting every candidate and ranking their evidence (#2899 P10).
//!
//! Each candidate fills the formula's `s(..., bs=auto)` term.
//!
//! Candidates rank on the comparable score that each fitted model's summary publishes.

use gam_data::EncodedDataset;
use gam_models::fit_orchestration::{FitConfig, WorkflowError, fit_required_columns};
use gam_models::inference::model::FittedModel;
use gam_models::inference::model_payload_builders::fit_formula_to_payload;
use gam_models::inference::saved_summary::saved_model_summary;
use gam_terms::inference::formula_dsl::{column_reference, formula_text, parse_formula};
use gam_terms::topology::{AutoSmooth, Topology, TopologyCandidate};

/// A fitted candidate and its evidence in nats; the lowest score wins.
pub struct RankedTopology {
    pub name: String,
    /// The model's criterion, normalized over its penalty null space.
    pub score: f64,
    pub model: FittedModel,
}

/// Where a candidate dropped out of the ranking.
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

/// A candidate that could not be ranked, and why.
pub struct FailedTopology {
    pub name: String,
    pub stage: TopologyCandidateFailureStage,
    pub message: String,
    /// The typed error of a failed fit, with the resume evidence it carries.
    pub error: Option<WorkflowError>,
}

/// A completed topology selection, best first.
pub struct TopologySelection {
    pub ranked: Vec<RankedTopology>,
    pub failures: Vec<FailedTopology>,
}

/// `response ~ s(<columns>, bs=auto)` over the columns of `dataset` that neither the
/// response nor `config` (weights, offset, ...) reads, by the rule the automatic `.` term
/// follows ([`fit_required_columns`]).
pub(crate) fn auto_topology_formula(
    dataset: &EncodedDataset,
    response: &str,
    config: &FitConfig,
) -> Result<String, String> {
    let response = response.trim();
    if !dataset.headers.iter().any(|name| name == response) {
        return Err(format!("response column {response:?} not found in data"));
    }
    let parsed =
        parse_formula(&formula_text(response, "1")?).map_err(|error| error.to_string())?;
    let used = fit_required_columns(&parsed, &config.clone().resolve()?)
        .map_err(|error| error.to_string())?;
    let features = dataset
        .headers
        .iter()
        .filter(|name| !used.contains(*name))
        .map(|name| column_reference(name))
        .collect::<Result<Vec<_>, _>>()?;
    if features.is_empty() {
        return Err("topology selection needs at least one column to smooth".to_string());
    }
    formula_text(response, &format!("s({}, bs=auto)", features.join(", ")))
}

/// The candidates share the formula's constraints, so their scores rank them even where the
/// summary publishes none for the comparison with other models.
pub(crate) fn comparable_score(model: &FittedModel) -> Result<f64, String> {
    if let Some(fit) = model.unified()
        && let Some(score) = fit.normalized_reml_score()?
    {
        return Ok(score);
    }
    let summary = saved_model_summary(model).map_err(|error| error.to_string())?;
    summary.reml_score.ok_or_else(|| {
        let reason = summary.reml_score_unavailable.unwrap_or("no reason recorded");
        format!("the fit has no score to compare: {reason}")
    })
}

/// Fit every candidate and rank their evidence.
///
/// `formula` has the `s(..., bs=auto)` term that each candidate fills. A response column name
/// alone stands for `response ~ s(<columns>, bs=auto)` over every column that the fit does not
/// already use. Without `candidates`, every named topology that takes the term's number of columns
/// is one. `config_json` is the fit request document of every candidate.
///
/// One complete converged fit per candidate: no screening pass and no survivor
/// truncation can change the winner. A candidate that cannot be assembled, whose fit
/// fails, or whose model has no comparable score is a failure beside the others. Exact ties
/// keep the order of the candidates.
pub fn select_topology(
    dataset: &EncodedDataset,
    formula: &str,
    candidates: Option<Vec<(String, TopologyCandidate)>>,
    config_json: Option<&str>,
) -> Result<TopologySelection, String> {
    let config = gam_models::fit_request::parse_fit_config_json(config_json)?;
    let formula = if formula.contains('~') {
        formula.to_string()
    } else {
        auto_topology_formula(dataset, formula, &config)?
    };
    let auto = AutoSmooth::find(&formula)?
        .ok_or_else(|| "a topology race needs an s(..., bs=auto) term in the formula".to_string())?;
    let candidates = candidates.unwrap_or_else(|| {
        Topology::ALL
            .into_iter()
            .filter(|topology| topology.takes(auto.columns()))
            .map(|topology| (topology.name().to_string(), TopologyCandidate::Named(topology)))
            .collect()
    });
    let mut names = std::collections::BTreeSet::new();
    for (name, _) in &candidates {
        if !names.insert(name.as_str()) {
            return Err(format!("two topology candidates have the name {name:?}"));
        }
    }
    if candidates.len() < 2 {
        return Err(format!(
            "a topology race needs at least two candidates, and it has {}",
            candidates.len()
        ));
    }
    let mut ranked = Vec::with_capacity(candidates.len());
    let mut failures = Vec::new();
    for (name, candidate) in candidates {
        let mut fail = |name, stage, message, error| {
            failures.push(FailedTopology { name, stage, message, error });
        };
        let formula = match auto.fill(&candidate) {
            Ok(formula) => formula,
            Err(message) => {
                fail(name, TopologyCandidateFailureStage::Assembly, message, None);
                continue;
            }
        };
        let model = match fit_formula_to_payload(formula, dataset, &config) {
            Ok(payload) => FittedModel::from_payload(payload),
            Err(error) => {
                fail(name, TopologyCandidateFailureStage::Fit, error.to_string(), Some(error));
                continue;
            }
        };
        match comparable_score(&model) {
            Ok(score) => ranked.push(RankedTopology { name, score, model }),
            Err(message) => fail(name, TopologyCandidateFailureStage::Evidence, message, None),
        }
    }
    ranked.sort_by(|first, second| first.score.total_cmp(&second.score));
    Ok(TopologySelection { ranked, failures })
}
