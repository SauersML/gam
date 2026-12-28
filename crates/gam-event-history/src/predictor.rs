//! The event-history predictor: everything a prediction reads, and the saved
//! artifact that carries it (gam#2966).
//!
//! A fit holds the training cohort: its node expansion, its designs over those
//! nodes, its subjects' histories. A prediction reads none of that. It reads
//! the frozen schema (the mark vocabulary and kinds, the covariate encoders and
//! levels, the bases), the coefficients and their posterior, and the reference
//! law the baselines are normalised against. [`EventHistoryPredictor`] owns
//! exactly that, whether it was made from a fit or loaded from a file, so a
//! reloaded model forecasts bit for bit what the fitting session did.
//!
//! The document is the shared saved-model envelope
//! ([`gam_problem::saved_model`]) of kind `event-history`, so a payload of
//! another kind or version is refused there, typed, and never migrated. The
//! reference population's designs are not in it, because they are derived:
//! [`ReferenceTables::new`] rebuilds them from the profiles, the grid times and
//! the frozen specifications. Loading checks that rebuild against the block
//! widths the document records, so a payload whose schema and law disagree is
//! refused rather than forecast from.
//!
//! A training subject is not in the artifact either: a history brings its own
//! covariate rows.

use super::chain::GaussHermite;
use super::cohort::{EventHistoryCohort, EventHistoryError, MarkKind, MeasuredUnit};
use super::family::{
    EventHistoryFit, ReferenceLawShape, ReferenceTables, RiskSetCentring, atom_rates_of,
    reference_law, reference_normalisers,
};
use super::posterior::{CoefficientPosterior, PosteriorStates};
use gam_problem::saved_model::{
    SavedModelError, read_saved_model_bytes, read_saved_model_file, saved_model_text,
    write_saved_model,
};
use gam_terms::smooth::TermCollectionSpec;
use ndarray::Array1;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Kind of the saved event-history model in the shared saved-model envelope.
pub const EVENT_HISTORY_MODEL_KIND: &str = "event-history";

/// Version of the saved event-history model. Version 3 holds the coefficient
/// posterior and the measured marks' units, and reads the loadings, the rates and the
/// noise scales from the coefficients.
pub(crate) const EVENT_HISTORY_MODEL_VERSION: u64 = 3;

/// The frozen schema, the law, the reference evolution and the posterior, as
/// one document.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct PredictorDocument {
    mark_names: Vec<String>,
    pub(crate) mark_kinds: Vec<MarkKind>,
    /// The unit of every measured mark, in mark order.
    pub(crate) units: Vec<MeasuredUnit>,
    covariate_names: Vec<String>,
    covariate_levels: Vec<Vec<String>>,
    pub(crate) frozen_specs: Vec<TermCollectionSpec>,
    /// The column of a node row that holds time; the covariates precede it.
    pub(crate) time_column: usize,
    /// Flat coefficients: the mark blocks in mark order, then the latent block, then
    /// the log noise scales of the measured marks.
    coefficients: Vec<f64>,
    /// The width of each block, in that order.
    block_widths: Vec<usize>,
    atoms: usize,
    rate_band: (f64, f64),
    held_rates: Vec<Option<f64>>,
    pub(crate) time_scale: f64,
    pub(crate) quadrature_order: usize,
    pub(crate) mesh_refinement: usize,
    gauss_hermite_order: usize,
    quadrature_tolerance: f64,
    /// The reference evolution at the coefficients, carrying the reference
    /// population's grid and profiles.
    centring: Option<RiskSetCentring>,
    pub(crate) posterior: CoefficientPosterior,
}

/// An event-history model as a prediction reads it: nothing of the training
/// participants is in it (gam#2966).
pub struct EventHistoryPredictor {
    pub(crate) document: PredictorDocument,
    pub(crate) gh: GaussHermite,
    reference: Option<ReferenceTables>,
    /// Where each coefficient block starts, the total width last.
    pub(crate) block_offsets: Vec<usize>,
    /// The state at the fitted coefficients.
    pub(crate) fitted: ParameterState,
    pub(crate) states: PosteriorStates,
}

/// One global parameter state a prediction conditions on, and the reference
/// evolution its coefficients imply. The fitted state and a posterior draw are
/// the same kind of object, so no prediction can pair a drawn coefficient with
/// the fitted reference law.
#[derive(Clone, Debug)]
pub(crate) struct ParameterState {
    /// Per mark, that block's coefficients.
    pub mark_betas: Vec<Array1<f64>>,
    /// Loadings, index `d * atoms + k`.
    pub loadings: Vec<f64>,
    /// Each atom's dimensionless rate.
    pub rates: Vec<f64>,
    /// Every measured mark with its log noise scale.
    pub log_noise: Vec<(usize, f64)>,
    /// The reference evolution at these coefficients, or `None` where the
    /// baselines are centred on the stationary prior.
    pub centring: Option<RiskSetCentring>,
}

impl ParameterState {
    /// `log M_d(t)` for one stratum at time `t`, by the linear interpolation in
    /// the log of the normaliser that the fit uses. Empty where the baselines
    /// are centred on the stationary prior, which is what tells the filter to
    /// centre there.
    pub(crate) fn risk_set_normaliser_at(&self, stratum: usize, t: f64) -> Result<Vec<f64>, EventHistoryError> {
        let Some(snapshot) = &self.centring else {
            if stratum != 0 {
                return Err(EventHistoryError::InvalidInput {
                    reason: "a model without reference strata requires stratum zero".to_string(),
                });
            }
            return Ok(Vec::new());
        };
        if stratum >= snapshot.profiles.nrows() {
            return Err(EventHistoryError::InvalidInput {
                reason: format!("reference stratum {stratum} is outside 0..{}", snapshot.profiles.nrows()),
            });
        }
        let marks = self.mark_betas.len();
        let (lower, weight) = snapshot.grid.locate(t)?;
        let row = (stratum * snapshot.grid.len() + lower) * marks;
        let low = &snapshot.log_normaliser[row..row + marks];
        let high = &snapshot.log_normaliser[row + marks..row + 2 * marks];
        Ok(low.iter().zip(high).map(|(low, high)| low + weight * (high - low)).collect())
    }
}

/// A refusal that names a state the document does not hold, or holds
/// inconsistently.
fn inconsistent(reason: impl Into<String>) -> SavedModelError {
    SavedModelError::Inconsistent {
        reason: Box::new(EventHistoryError::InvalidInput {
            reason: reason.into(),
        }),
    }
}

impl EventHistoryPredictor {
    /// The predictor of a fit. The cohort lends its encoder: the mark
    /// vocabulary, and the covariate names with their level codes.
    pub fn of(
        fit: &EventHistoryFit,
        cohort: &EventHistoryCohort,
    ) -> Result<Self, EventHistoryError> {
        if cohort.mark_kinds != fit.mark_kinds {
            return Err(EventHistoryError::InvalidInput {
                reason: "the cohort's mark kinds differ from the fit's".to_string(),
            });
        }
        // The covariance `predict()` reads everywhere else: with the
        // uncertainty of the smoothing parameters where the fit resolved it.
        let covariance = fit
            .fit
            .beta_covariance_corrected()
            .or_else(|| fit.fit.beta_covariance())
            .ok_or_else(|| EventHistoryError::Fit {
                reason: "the fit publishes no posterior covariance of its coefficients to average a forecast over".to_string(),
            })?;
        let widths: Vec<usize> = fit.fit.block_states[..fit.marks()].iter().map(|state| state.beta.len()).collect();
        let posterior = CoefficientPosterior::of(covariance, &widths, |j| {
            fit.family.rate_skew(&fit.fit.block_states, j).map_err(|reason| EventHistoryError::Fit { reason })
        })?;
        Self::derive(PredictorDocument {
            mark_names: cohort.mark_names.clone(),
            mark_kinds: fit.mark_kinds.clone(),
            units: fit.nodes.units.clone(),
            covariate_names: cohort.covariate_names.clone(),
            covariate_levels: cohort.covariate_levels.clone(),
            frozen_specs: fit.frozen_specs.clone(),
            time_column: fit.nodes.time_column,
            coefficients: fit.fit.block_states.iter().flat_map(|state| state.beta.iter().copied()).collect(),
            block_widths: fit.fit.block_states.iter().map(|state| state.beta.len()).collect(),
            atoms: fit.rank(),
            rate_band: fit.family.rate_band(),
            held_rates: fit.family.held_rates().to_vec(),
            time_scale: fit.time_scale,
            quadrature_order: fit.quadrature_order,
            mesh_refinement: fit.mesh_refinement,
            gauss_hermite_order: fit.family.gauss_hermite().order,
            quadrature_tolerance: fit.family.quadrature_tolerance(),
            centring: fit.centring.clone(),
            posterior,
        })
        .map_err(|error| EventHistoryError::Fit { reason: error.to_string() })
    }

    /// Build the runtime state a document implies, refusing a document that
    /// does not hold a model.
    fn derive(document: PredictorDocument) -> Result<Self, SavedModelError> {
        let marks = document.mark_kinds.len();
        if marks == 0
            || document.mark_names.len() != marks
            || document.frozen_specs.len() != marks
        {
            return Err(inconsistent(format!(
                "a saved event-history model names {marks} mark kinds, {} mark names and {} frozen specifications",
                document.mark_names.len(),
                document.frozen_specs.len()
            )));
        }
        if document.covariate_names.len() != document.covariate_levels.len() {
            return Err(inconsistent(format!(
                "a saved event-history model names {} covariates and {} level lists",
                document.covariate_names.len(),
                document.covariate_levels.len()
            )));
        }
        let measured = (0..marks).filter(|&d| document.mark_kinds[d] == MarkKind::Measured);
        if !document.units.iter().map(|unit| unit.mark).eq(measured) {
            return Err(inconsistent("a saved event-history model holds one unit per measured mark, in mark order"));
        }
        // After the marks' blocks: with atoms their loadings, then the rates that are
        // coefficients; with measured marks their noise scales.
        let latent = marks * document.atoms + document.held_rates.iter().filter(|held| held.is_none()).count();
        let after: Vec<usize> = [latent, document.units.len()].into_iter().filter(|&width| width > 0).collect();
        let blocks = marks + after.len();
        if document.block_widths.len() != blocks
            || document.held_rates.len() != document.atoms
            || document.block_widths[marks..] != after
        {
            return Err(inconsistent(format!(
                "a saved event-history model of {marks} marks and {} atoms needs {blocks} coefficient blocks, those after the marks' {after:?} wide, and holds blocks of {:?} with {} rate holds",
                document.atoms,
                document.block_widths,
                document.held_rates.len()
            )));
        }
        let mut block_offsets = vec![0usize];
        for width in &document.block_widths {
            block_offsets.push(block_offsets[block_offsets.len() - 1] + width);
        }
        let width = block_offsets[blocks];
        if document.coefficients.len() != width || !document.posterior.fits(&document.block_widths[..marks], width) {
            return Err(inconsistent(format!(
                "a saved event-history model's blocks are {width} coefficients wide, and it holds {} with a posterior of {}",
                document.coefficients.len(),
                document.posterior.steps.nrows()
            )));
        }
        let refused = |error: EventHistoryError| inconsistent(error.to_string());
        let gh = GaussHermite::new(document.gauss_hermite_order).map_err(refused)?;
        let reference = match document.centring.as_ref() {
            Some(centring) => {
                let tables = ReferenceTables::new(
                    centring.grid.clone(),
                    centring.profiles.clone(),
                    document.mark_kinds.clone(),
                    &document.frozen_specs,
                )
                .map_err(refused)?;
                // The designs are rebuilt, so their widths are the check that
                // the saved schema and the saved law came from one model.
                for (d, design) in tables.designs.iter().enumerate() {
                    if design.ncols() != document.block_widths[d] {
                        return Err(inconsistent(format!(
                            "mark {d}'s frozen specification rebuilds a reference design of {} columns, and the saved law holds {} coefficients for it",
                            design.ncols(),
                            document.block_widths[d]
                        )));
                    }
                }
                Some(tables)
            }
            None => None,
        };
        let mut fitted = uncentred_state(&document, &block_offsets, &document.coefficients);
        fitted.centring = document.centring.clone();
        Ok(Self { document, gh, reference, block_offsets, fitted, states: PosteriorStates::default() })
    }

    /// The parameter state at a coefficient vector, with the reference
    /// evolution those coefficients give the reference population.
    pub(crate) fn state_at(&self, coefficients: &[f64]) -> Result<ParameterState, EventHistoryError> {
        let mut state = uncentred_state(&self.document, &self.block_offsets, coefficients);
        if let Some(tables) = &self.reference {
            let shape = ReferenceLawShape {
                block_offsets: &self.block_offsets,
                marks: self.mark_kinds().len(),
                atoms: self.rank(),
                time_scale: self.document.time_scale,
                gh: &self.gh,
            };
            let values = reference_normalisers(tables, &shape, coefficients, &state.loadings, &state.rates)?;
            state.centring = Some(reference_law(tables, coefficients, values));
        }
        Ok(state)
    }

    /// The fitted coefficients, block after block.
    pub(crate) fn coefficients(&self) -> &[f64] {
        &self.document.coefficients
    }

    /// The accuracy the fit certifies its integrals to, in posterior standard
    /// deviations.
    pub(crate) fn quadrature_tolerance(&self) -> f64 {
        self.document.quadrature_tolerance
    }

    /// The mark vocabulary, in the order the model's marks are indexed.
    pub fn mark_names(&self) -> &[String] {
        &self.document.mark_names
    }

    /// The mark kinds, in the same order.
    pub fn mark_kinds(&self) -> &[MarkKind] {
        &self.document.mark_kinds
    }

    /// The covariate columns a history's rows must be laid out in.
    pub fn covariate_names(&self) -> &[String] {
        &self.document.covariate_names
    }

    /// The level codes of each covariate; empty for a numeric one.
    pub fn covariate_levels(&self) -> &[Vec<String>] {
        &self.document.covariate_levels
    }

    /// The rank of the latent covariance the model carries.
    pub fn rank(&self) -> usize {
        self.fitted.rates.len()
    }

    /// Save the model to `path`, atomically.
    pub fn save(&self, path: &Path) -> Result<(), SavedModelError> {
        write_saved_model(path, self.saved_text()?.as_bytes())
    }

    /// Load a saved model, refusing another kind or version, or a document
    /// that does not hold a model.
    pub fn load(path: &Path) -> Result<Self, SavedModelError> {
        Self::from_saved_bytes(read_saved_model_file(path)?.as_bytes())
    }

    /// The saved document's text.
    pub fn saved_text(&self) -> Result<String, SavedModelError> {
        saved_model_text(
            EVENT_HISTORY_MODEL_KIND,
            EVENT_HISTORY_MODEL_VERSION,
            &self.document,
        )
    }

    /// The model in a saved document's bytes, refusing another kind or
    /// version, or a document that does not hold a model.
    pub fn from_saved_bytes(bytes: &[u8]) -> Result<Self, SavedModelError> {
        Self::derive(read_saved_model_bytes(
            bytes,
            EVENT_HISTORY_MODEL_KIND,
            EVENT_HISTORY_MODEL_VERSION,
        )?)
    }
}

/// The parameter state at a coefficient vector, before its reference evolution.
fn uncentred_state(document: &PredictorDocument, block_offsets: &[usize], coefficients: &[f64]) -> ParameterState {
    let marks = document.mark_kinds.len();
    let latent = &coefficients[block_offsets[marks]..];
    let loadings = latent[..marks * document.atoms].to_vec();
    ParameterState {
        mark_betas: (0..marks)
            .map(|d| Array1::from(coefficients[block_offsets[d]..block_offsets[d + 1]].to_vec()))
            .collect(),
        rates: atom_rates_of(document.rate_band, &document.held_rates, loadings.len(), latent),
        loadings,
        log_noise: document
            .units
            .iter()
            .zip(&coefficients[coefficients.len() - document.units.len()..])
            .map(|(unit, log_noise)| (unit.mark, *log_noise))
            .collect(),
        centring: None,
    }
}
