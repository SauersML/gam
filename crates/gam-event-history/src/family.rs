//! The event-history custom family: every subject's marginal likelihood
//! assembled into the coefficient space of the per-mark smooth blocks and the
//! latent block, with every derivative the outer LAML evaluator asks for
//! produced by the same generic code under a directional dual scalar, and
//! the fit driver that refines the Gauss-Hermite order and the time mesh
//! until the fitted coefficients are stationary under refinement.

use super::chain::{GaussHermite, product_grid_size};
use super::cohort::{
    CohortNodes, EventHistoryCohort, EventHistoryError, MarkKind, SubjectHistory,
    design_rows, expand_nodes,
};
use super::covariance::{
    DirectionEvidence, DirectionProfile, NewAtom, RidgeProfile, SubjectResiduals, best_new_atom,
    empirical_bayes_ridge,
};
use super::marginal::{
    Coefficients, Evaluation, SubjectInputs, expected_intensities, forward_filter, pairwise_sum,
    subject_marginal,
};
use super::preserve::{ReferenceGrid, ReferenceStrata, stratum_normalisers};
use super::scalar::{Jet, OneSeed, Rows, TANGENT_WIDTH, TwoSeed, add_real, recip};
use gam_custom_family::fit_custom_family;
use gam_problem::custom_family::{
    BlockwiseFitOptions, CustomFamily, ExactNewtonJointGradientEvaluation, FamilyEvaluation,
    Information,
};
use gam_problem::{BlockWorkingSet, ParameterBlockSpec, ParameterBlockState, PenaltyMatrix};
use gam_linalg::matrix::{DenseDesignMatrix, DesignMatrix, SymmetricMatrix};
use gam_math::jet_scalar::JetField;
use gam_problem::CoefficientCoordinate;
use gam_solve::model_types::UnifiedFitResult;
use gam_terms::FitNotes;
use gam_terms::smooth::{
    TermCollectionDesign, TermCollectionSpec, build_term_collection_design,
    freeze_term_collection_from_design,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, s};
use rayon::prelude::*;
use std::sync::{Arc, Mutex};

#[path = "jeffreys.rs"]
mod jeffreys;
#[path = "objective.rs"]
mod objective;
use objective::unit_tangents;

/// A scalar that can be seeded with up to two directions and read back.
pub(crate) trait Directional: Jet + Send + Sync {
    fn seeded(value: f64, u: f64, v: f64) -> Self;
    fn eps(&self) -> f64;
    fn eps_del(&self) -> f64;
}

impl Directional for f64 {
    fn seeded(value: f64, u: f64, v: f64) -> Self {
        assert!(u == 0.0 && v == 0.0, "a plain value carries no direction");
        value
    }
    fn eps(&self) -> f64 {
        0.0
    }
    fn eps_del(&self) -> f64 {
        0.0
    }
}

impl Directional for OneSeed {
    fn seeded(value: f64, u: f64, v: f64) -> Self {
        assert!(v == 0.0, "a one-seed dual carries one direction");
        Rows::seed(value, [u])
    }
    fn eps(&self) -> f64 {
        self.rows[0]
    }
    fn eps_del(&self) -> f64 {
        0.0
    }
}

impl Directional for TwoSeed {
    fn seeded(value: f64, u: f64, v: f64) -> Self {
        Rows::seed(Rows::seed(value, [u]), [v])
    }
    fn eps(&self) -> f64 {
        self.base.rows[0]
    }
    fn eps_del(&self) -> f64 {
        self.rows[0].rows[0]
    }
}

/// A full joint evaluation in coefficient space. `hessian` is the negative
/// log-likelihood Hessian, the convention the custom-family engine expects.
#[derive(Clone, Debug)]
pub(crate) struct JointEvaluation {
    pub log_likelihood: f64,
    pub gradient: Array1<f64>,
    pub hessian: Array2<f64>,
}

/// The event-history family over a node-expanded cohort.
#[derive(Clone)]
pub struct EventHistoryFamily {
    nodes: Arc<CohortNodes>,
    /// Dense per-mark designs on the nodes, `n_obs × p_d`.
    designs: Vec<Arc<Array2<f64>>>,
    atoms: usize,
    /// Per atom, the dimensionless rate `ν = rate · T̄` the atom is held at,
    /// or `None` when the rate is a coefficient of the latent block. A rate on
    /// a plateau of what the residuals resolve is held: there the likelihood
    /// is flat in the rate to double precision, so a coordinate for it would
    /// be unidentified, and the rate is data — the plateau's own value.
    held_rates: Vec<Option<f64>>,
    /// The band `[ν_min, ν_max]` of dimensionless rates the node mesh
    /// resolves. A free rate coefficient `u` is a chart of this band,
    /// `ν(u) = ν_min + (ν_max − ν_min) · u² / (1 + u²)`: the static wall
    /// `ν_min` is the fold `u = 0`, where a fit the data push against it
    /// reaches a stationary point of positive curvature instead of a plateau
    /// with a vanishing gradient, and the fast wall is the asymptote.
    rate_band: (f64, f64),
    gh: Arc<GaussHermite>,
    /// The relative accuracy the quadrature is certified to
    /// ([`EventHistorySpec::quadrature_tolerance`]). The smoother refuses a
    /// marginal whose unresolved points could hold more than this fraction
    /// of its mass, so the derivative pass inherits the forward pass's
    /// certificate instead of silently dropping mass.
    quadrature_tolerance: f64,
    time_scale: f64,
    /// The reference population's grid and designs, when the baselines are
    /// the risk sets' marginal rates.
    reference: Option<Arc<ReferenceTables>>,
    /// The directions Jeffreys' prior acts on, where there are any ([`Self::with_prior`]).
    prior_span: Option<Arc<Array2<f64>>>,
    /// The last joint evaluation, keyed on the exact state it was made at.
    cache: Arc<Mutex<Option<(Vec<f64>, Arc<JointEvaluation>)>>>,
    /// The reference step the latest evaluation refused, typed. Evaluations
    /// hand their errors to the custom-family engine as text, which cannot
    /// carry [`EventHistoryError::ReferenceStep`] back to the fit driver, so
    /// the driver takes the refusal from here when an evaluation fails. Every
    /// evaluation clears it on entry, so no refusal outlives the evaluation
    /// that raised it.
    reference_refusal: Arc<Mutex<Option<EventHistoryError>>>,
}

/// A reference-law snapshot evaluated at one coefficient state. The grid,
/// profile order, risk masks, coefficients, and numerical evolution travel
/// together when the snapshot is saved or used for prediction.
///
/// It describes the reference population only, never a training participant, so
/// a saved predictor can carry it. The placement of the training nodes on the
/// grid belongs to `ReferenceTables`.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct RiskSetCentring {
    pub grid: ReferenceGrid,
    pub profiles: Array2<f64>,
    pub coefficients: Vec<f64>,
    pub log_normaliser: Vec<f64>,
    pub log_risk_mass: Vec<f64>,
    pub masks: usize,
    pub mask_of_mark: Vec<usize>,
}

impl RiskSetCentring {
    /// The largest difference of the log normalisers and log risk masses
    /// between this reference calculation and a refined one at identical
    /// parameters and profiles, in nats. The fit log reports it for the
    /// grid it returns; the grid is certified in the coefficients' units
    /// ([`reference_tail`]), and nothing gates on this.
    fn discrepancy(&self, refined: &Self, marks: usize) -> Result<f64, EventHistoryError> {
        if self.coefficients != refined.coefficients || self.profiles != refined.profiles
            || self.mask_of_mark != refined.mask_of_mark || self.masks != refined.masks {
            return Err(EventHistoryError::InvalidInput { reason:
                "reference refinement requires identical coefficients, profiles, and risk masks".to_string() });
        }
        let mut gap = 0.0_f64;
        for (a, b, width) in [
            (&self.log_normaliser, &refined.log_normaliser, marks),
            (&self.log_risk_mass, &refined.log_risk_mass, self.masks),
        ] {
            if a.len() != self.profiles.nrows() * self.grid.len() * width
                || b.len() != refined.profiles.nrows() * refined.grid.len() * width
                || a.iter().chain(b).any(|x| !x.is_finite()) {
                return Err(EventHistoryError::NumericalFailure { reason:
                    "reference refinement has invalid or non-finite risk moments".to_string() });
            }
            for s in 0..self.profiles.nrows() {
                for (n, &time) in refined.grid.times.iter().enumerate() {
                    let (low, weight) = self.grid.locate(time)?;
                    for d in 0..width {
                        let left = a[(s * self.grid.len() + low) * width + d];
                        let right = a[(s * self.grid.len() + low + 1) * width + d];
                        gap = gap.max((left + weight * (right - left)
                            - b[(s * refined.grid.len() + n) * width + d]).abs());
                    }
                }
            }
        }
        Ok(gap)
    }
}

impl ReferenceTables {
    /// Carry a normaliser held on the reference grid onto a node set, by the
    /// linear interpolation each node recorded when the tables were built.
    fn carry_to_nodes<S: JetField>(
        &self,
        held: &[S],
        marks: usize,
        total_nodes: usize,
    ) -> Result<Vec<S>, EventHistoryError> {
        self.check_carry(held.len(), marks, total_nodes)?;
        Ok(self.carry_rows(held, marks, 0..total_nodes))
    }

    /// Whether a held normaliser of `held` entries is conformable with these
    /// tables and a node set of `total_nodes` nodes.
    pub(crate) fn check_carry(&self, held: usize, marks: usize, total_nodes: usize) -> Result<(), EventHistoryError> {
        let nodes = self.grid.len();
        let expected = self.strata * nodes * marks;
        if held != expected {
            return Err(EventHistoryError::InvalidInput {
                reason: format!(
                    "a held normaliser of {held} entries for {} strata × {nodes} reference nodes × {marks} marks",
                    self.strata
                ),
            });
        }
        if self.node_stratum.len() != total_nodes {
            return Err(EventHistoryError::InvalidInput {
                reason: format!(
                    "the reference tables place {} nodes, the family has {total_nodes}",
                    self.node_stratum.len()
                ),
            });
        }
        Ok(())
    }

    /// [`Self::carry_to_nodes`] for the node rows `rows` alone, on tables
    /// [`Self::check_carry`] accepted: a subject reads its own rows where it
    /// is evaluated instead of every subject's being formed up front.
    pub(crate) fn carry_rows<S: JetField>(&self, held: &[S], marks: usize, rows: std::ops::Range<usize>) -> Vec<S> {
        let nodes = self.grid.len();
        let mut out = Vec::with_capacity(rows.len() * marks);
        for row in rows {
            let base = self.node_stratum[row] * nodes;
            let lower = (base + self.node_lower[row]) * marks;
            let upper = (base + self.node_lower[row] + 1) * marks;
            let weight = self.node_weight[row];
            for d in 0..marks {
                let low = &held[lower + d];
                out.push(low.add(&held[upper + d].sub(low).scale(weight)));
            }
        }
        out
    }

    /// The transpose of [`Self::carry_rows`] over the node rows from `first`:
    /// a sum over nodes weighted by `values`, added to `held` as the weights the
    /// same sum has on the reference grid.
    pub(crate) fn gather_rows<S: JetField>(&self, values: &[S], marks: usize, first: usize, held: &mut [S]) {
        for (n, values) in values.chunks_exact(marks).enumerate() {
            let row = first + n;
            let lower = (self.node_stratum[row] * self.grid.len() + self.node_lower[row]) * marks;
            for (d, value) in values.iter().enumerate() {
                let above = value.scale(self.node_weight[row]);
                held[lower + d] = held[lower + d].add(&value.sub(&above));
                held[lower + marks + d] = held[lower + marks + d].add(&above);
            }
        }
    }
}

/// The reference population's own grid, its per-stratum design rows, and
/// where every cohort node sits on that grid.
pub(crate) struct ReferenceTables {
    pub grid: ReferenceGrid,
    /// Covariate profiles retained independently of the training histories.
    pub(crate) profiles: Array2<f64>,
    /// The mark kinds, which decide each mark's risk set.
    pub(crate) kinds: Vec<MarkKind>,
    /// Per mark, the design of the reference rows, `strata · nodes × p_d`.
    pub(crate) designs: Vec<Arc<Array2<f64>>>,
    /// Per mark, the affine offset of those rows.
    pub(crate) offsets: Vec<Array1<f64>>,
    pub(crate) strata: usize,
    /// Per cohort node: its subject's stratum, the reference node below it and
    /// the weight of the one above. These are the only training-shaped fields
    /// here, they are read by [`Self::carry_rows`] alone, and a table without a
    /// cohort ([`Self::new`]) leaves them empty: a saved predictor has no
    /// training nodes to place, and [`Self::check_carry`] refuses such a table
    /// at fit time.
    node_stratum: Vec<usize>,
    node_lower: Vec<usize>,
    node_weight: Vec<f64>,
}

impl ReferenceTables {
    /// The tables of a reference population from its grid, its profiles, the
    /// mark kinds and the frozen term specifications: everything a saved
    /// predictor carries, so it evaluates the law the fit evaluated.
    pub(crate) fn new(
        grid: ReferenceGrid,
        profiles: Array2<f64>,
        kinds: Vec<MarkKind>,
        frozen_specs: &[TermCollectionSpec],
    ) -> Result<Self, EventHistoryError> {
        let strata = profiles.nrows();
        let covariates = profiles.ncols();
        let mut node_data = Array2::<f64>::zeros((strata * grid.len(), covariates + 1));
        for s in 0..strata {
            for (n, &time) in grid.times.iter().enumerate() {
                let row = s * grid.len() + n;
                for c in 0..covariates {
                    node_data[[row, c]] = profiles[[s, c]];
                }
                node_data[[row, covariates]] = time;
            }
        }
        let mut designs = Vec::with_capacity(frozen_specs.len());
        let mut offsets = Vec::with_capacity(frozen_specs.len());
        for (d, spec) in frozen_specs.iter().enumerate() {
            let design = build_term_collection_design(node_data.view(), spec).map_err(|error| {
                EventHistoryError::Fit {
                    reason: format!("reference design for mark {d}: {error}"),
                }
            })?;
            let dense = design
                .design
                .try_to_dense_arc("event-history reference design")
                .map_err(|error| EventHistoryError::Fit {
                    reason: error.to_string(),
                })?;
            designs.push(dense);
            offsets.push(design.affine_offset.clone());
        }
        Ok(Self {
            grid,
            profiles,
            kinds,
            designs,
            offsets,
            strata,
            node_stratum: Vec::new(),
            node_lower: Vec::new(),
            node_weight: Vec::new(),
        })
    }
}

impl EventHistoryFamily {
    pub fn new(
        nodes: Arc<CohortNodes>,
        designs: Vec<Arc<Array2<f64>>>,
        atoms: usize,
        gauss_hermite_order: usize,
        time_scale: f64,
        held_rates: Vec<Option<f64>>,
        quadrature_tolerance: f64,
    ) -> Result<Self, EventHistoryError> {
        if held_rates.len() != atoms
            || held_rates
                .iter()
                .flatten()
                .any(|r| !(r.is_finite() && *r >= 0.0))
        {
            return Err(EventHistoryError::InvalidInput {
                reason: format!(
                    "event-history family needs one nonnegative finite or free rate per atom: got {:?} for {atoms} atoms",
                    held_rates
                ),
            });
        }
        if designs.len() != nodes.marks {
            return Err(EventHistoryError::InvalidInput {
                reason: format!(
                    "event-history family needs one design per mark: got {} designs for {} marks",
                    designs.len(),
                    nodes.marks
                ),
            });
        }
        for (d, design) in designs.iter().enumerate() {
            if design.nrows() != nodes.total_nodes {
                return Err(EventHistoryError::InvalidInput {
                    reason: format!(
                        "design for mark {d} has {} rows but the cohort has {} nodes",
                        design.nrows(),
                        nodes.total_nodes
                    ),
                });
            }
        }
        if !(time_scale.is_finite() && time_scale > 0.0) {
            return Err(EventHistoryError::InvalidInput {
                reason: "time scale must be finite and positive".to_string(),
            });
        }
        if !(quadrature_tolerance.is_finite() && quadrature_tolerance > 0.0) {
            return Err(EventHistoryError::InvalidInput {
                reason: "quadrature tolerance must be finite and positive".to_string(),
            });
        }
        product_grid_size(gauss_hermite_order, atoms)?;
        let rate_band = rate_band(&nodes, time_scale)?;
        Ok(Self {
            nodes,
            designs,
            atoms,
            held_rates,
            rate_band,
            gh: Arc::new(GaussHermite::new(gauss_hermite_order)?),
            quadrature_tolerance,
            time_scale,
            reference: None,
            prior_span: None,
            cache: Arc::new(Mutex::new(None)),
            reference_refusal: Arc::new(Mutex::new(None)),
        })
    }

    /// Attach the reference law. Its normaliser is evaluated and
    /// differentiated at every coefficient state, never held as an offset.
    pub(crate) fn with_reference(mut self, reference: Option<Arc<ReferenceTables>>) -> Self {
        self.reference = reference;
        self.cache = Arc::new(Mutex::new(None));
        self.reference_refusal = Arc::new(Mutex::new(None));
        self
    }

    /// Start of an evaluation: a refusal an earlier evaluation left is gone.
    fn clear_reference_refusal(&self) {
        if let Ok(mut refusal) = self.reference_refusal.lock() {
            *refusal = None;
        }
    }

    /// The reference refusal of the evaluation that just failed, taken.
    fn take_reference_refusal(&self) -> Option<EventHistoryError> {
        self.reference_refusal.lock().ok().and_then(|mut refusal| refusal.take())
    }

    /// Per atom, the offset within the latent block of its rate coefficient,
    /// or `None` for a held rate. The loadings come first, then the free
    /// rates in atom order.
    fn free_rate_slots(&self) -> Vec<Option<usize>> {
        let mut next = self.marks() * self.atoms;
        self.held_rates
            .iter()
            .map(|held| {
                held.is_none().then(|| {
                    let slot = next;
                    next += 1;
                    slot
                })
            })
            .collect()
    }

    /// Every atom's dimensionless rate `ν` at a latent block state: the
    /// chart of the coefficient for a free rate, the held value otherwise.
    pub(crate) fn atom_rates<S: JetField>(&self, latent: &[S]) -> Vec<S> {
        atom_rates_of(self.rate_band, &self.held_rates, self.marks() * self.atoms, latent)
    }

    /// Whether each atom's rate is a coefficient of the latent block, as a
    /// saved predictor records it.
    pub(crate) fn held_rates(&self) -> &[Option<f64>] {
        &self.held_rates
    }

    /// The band of dimensionless rates the cohort's breakpoints resolve, `(ν_min, ν_max)`.
    pub fn rate_band(&self) -> (f64, f64) {
        self.rate_band
    }

    /// The decrease of a criterion this cohort cannot tell from none, by the count of rows the
    /// joint fit's own smoothing search is certified with.
    pub(crate) fn criterion_resolution(&self) -> f64 {
        gam_solve::rho_optimizer::criterion_statistical_resolution(self.nodes.total_nodes as f64)
            .expect("a cohort has nodes")
    }

    /// Whether each atom's rate is held on a plateau of the residuals' resolution.
    pub fn rate_held(&self) -> Vec<bool> {
        self.held_rates.iter().map(Option::is_some).collect()
    }

    pub fn marks(&self) -> usize {
        self.nodes.marks
    }

    pub fn atoms(&self) -> usize {
        self.atoms
    }

    pub fn time_scale(&self) -> f64 {
        self.time_scale
    }

    pub fn gauss_hermite_order(&self) -> usize {
        self.gh.order
    }

    pub fn nodes(&self) -> &Arc<CohortNodes> {
        &self.nodes
    }

    pub(crate) fn gauss_hermite(&self) -> &Arc<GaussHermite> {
        &self.gh
    }

    /// The relative accuracy this family's quadrature is certified to, which
    /// the smoother reads every marginal's unresolved mass against
    /// (`super::marginal`). A prediction that runs the smoother outside an
    /// evaluation reads it here, so one fit has one such accuracy.
    pub(crate) fn quadrature_tolerance(&self) -> f64 {
        self.quadrature_tolerance
    }

    /// Width of the latent block: the loadings, then the log-rates of the
    /// atoms whose rates are coefficients.
    pub(crate) fn latent_width(&self) -> usize {
        self.marks() * self.atoms + self.held_rates.iter().filter(|h| h.is_none()).count()
    }

    /// Whether the fit carries a latent block (no atoms means a plain
    /// Poisson-process GAM with the same node expansion).
    pub(crate) fn has_latent_block(&self) -> bool {
        self.atoms > 0
    }

    /// The measured marks, in mark order: those with a noise scale.
    pub(crate) fn measured_marks(&self) -> impl Iterator<Item = usize> {
        self.nodes.units.iter().map(|unit| unit.mark)
    }

    /// Every measured mark with its log noise scale `ln σ_d`, in the units of
    /// `CohortNodes::units`. They end the coefficient vector, so `coefficients` may
    /// be any tail of it that holds them.
    fn log_noise<S: Clone>(&self, coefficients: &[S]) -> Vec<(usize, S)> {
        let noise = &coefficients[coefficients.len() - self.nodes.units.len()..];
        self.measured_marks().zip(noise.iter().cloned()).collect()
    }

    /// The width of every block: one per mark, then the latent block of a model with
    /// atoms, then the noise block of one with measured marks.
    fn block_widths(&self) -> Vec<usize> {
        let mut widths: Vec<usize> = self.designs.iter().map(|d| d.ncols()).collect();
        widths.extend(self.has_latent_block().then(|| self.latent_width()));
        widths.extend(Some(self.nodes.units.len()).filter(|&width| width > 0));
        widths
    }

    fn block_offsets(&self) -> Vec<usize> {
        let mut offsets = Vec::with_capacity(self.marks() + 2);
        let mut acc = 0;
        for w in self.block_widths() {
            offsets.push(acc);
            acc += w;
        }
        offsets.push(acc);
        offsets
    }

    /// Total coefficient count.
    pub fn total_width(&self) -> usize {
        self.block_widths().iter().sum()
    }

    fn validate_states(&self, states: &[ParameterBlockState]) -> Result<(), String> {
        let marks = self.marks();
        let widths = self.block_widths();
        if states.len() != widths.len() {
            return Err(format!(
                "event-history family of {marks} marks and {} atoms expects {} blocks, got {}",
                self.atoms,
                widths.len(),
                states.len()
            ));
        }
        for (d, state) in states.iter().take(marks).enumerate() {
            if state.eta.len() != self.nodes.total_nodes {
                return Err(format!(
                    "mark {d} predictor has length {}, expected {} nodes",
                    state.eta.len(),
                    self.nodes.total_nodes
                ));
            }
            if state.beta.len() != self.designs[d].ncols() {
                return Err(format!(
                    "mark {d} has {} coefficients, expected {}",
                    state.beta.len(),
                    self.designs[d].ncols()
                ));
            }
        }
        for (state, width) in states.iter().zip(&widths).skip(marks) {
            if state.beta.len() != *width {
                return Err(format!(
                    "a block after the marks' has {} coefficients, expected {width}",
                    state.beta.len()
                ));
            }
        }
        Ok(())
    }

    /// The exact state a joint evaluation is keyed on: every coefficient and
    /// every node predictor, bit for bit. A hash alone would turn a collision
    /// into a silently wrong likelihood.
    fn state_key(states: &[ParameterBlockState]) -> Vec<f64> {
        let mut key = Vec::new();
        for state in states {
            key.extend(state.beta.iter().copied());
            key.extend(state.eta.iter().copied());
        }
        key
    }

    /// Value and Hessian of the log-likelihood in coefficient space, with a free rate also
    /// its gradient ([`Self::louis_joint`]), generic in the scalar so a seeded scalar yields
    /// directional derivatives.
    fn evaluate_generic<S: Directional>(
        &self,
        states: &[ParameterBlockState],
        u: Option<&Array1<f64>>,
        v: Option<&Array1<f64>>,
    ) -> Result<(S, Vec<S>, Option<Vec<S>>), String> {
        self.validate_states(states)?;
        for direction in [u, v].into_iter().flatten() {
            if direction.len() != self.total_width() || direction.iter().any(|x| !x.is_finite()) {
                return Err("invalid event-history derivative direction".to_string());
            }
        }
        let along = |direction: Option<&Array1<f64>>, q: usize| direction.map_or(0.0, |x| x[q]);
        let beta: Vec<S> = states
            .iter()
            .flat_map(|state| state.beta.iter())
            .enumerate()
            .map(|(q, value)| S::seeded(*value, along(u, q), along(v, q)))
            .collect();
        Ok(self.louis_joint(states, &beta)?)
    }

    /// Exact gradient of the computed log-likelihood in coefficient space.
    ///
    /// The forward filter is replayed on forward-mode duals seeded with the
    /// design rows, `TANGENT_WIDTH` coefficients to a sweep, so every tangent
    /// slot is the derivative of the very arithmetic that produced the value.
    /// The Fisher-identity gradient of the exact marginal differs from this by
    /// the quadrature error, and a trust-region Newton with a value-based
    /// acceptance test cannot converge on a gradient that is not the derivative
    /// of the value it tests.
    fn exact_gradient(&self, states: &[ParameterBlockState]) -> Result<Vec<f64>, String> {
        self.clear_reference_refusal();
        let values: Vec<f64> = states.iter().flat_map(|s| s.beta.iter().copied()).collect();
        // Independent sweeps, run together so one sweep's serial reference
        // evolution overlaps the others' work.
        let starts: Vec<usize> = (0..values.len()).step_by(TANGENT_WIDTH).collect();
        let sweeps: Vec<Rows<f64, TANGENT_WIDTH>> = starts
            .par_iter()
            .map(|&start| {
                let beta: Vec<_> =
                    values.iter().enumerate().map(|(q, value)| Rows::seed(*value, unit_tangents(start, q))).collect();
                self.path_value(states, &beta)
            })
            .collect::<Result<_, EventHistoryError>>()?;
        Ok(sweeps.iter().flat_map(|sweep| sweep.rows).take(values.len()).collect())
    }

    /// The log-likelihood and its derivative along one direction of the
    /// joint coefficient vector, by one forward filter on a one-slot tangent
    /// seeded with the direction.
    pub(crate) fn directional_log_likelihood(
        &self,
        states: &[ParameterBlockState],
        direction: &Array1<f64>,
    ) -> Result<(f64, f64), EventHistoryError> {
        self.validate_states(states)
            .map_err(|reason| EventHistoryError::InvalidInput { reason })?;
        let values: Vec<f64> = states.iter().flat_map(|s| s.beta.iter().copied()).collect();
        if direction.len() != values.len() || direction.iter().any(|x| !x.is_finite()) {
            return Err(EventHistoryError::InvalidInput {
                reason: "invalid event-history derivative direction".to_string(),
            });
        }
        let beta: Vec<OneSeed> = values.iter().zip(direction)
            .map(|(value, along)| Rows::seed(*value, [*along])).collect();
        let result = self.path_value(states, &beta)?;
        Ok((result.base, result.rows[0]))
    }

    /// The martingale residuals of every subject at `states`: per node and
    /// mark the compensated score `s = y − w E[λ | past]` and its curvature
    /// `c = w E[λ | past]`, both under the FILTERED density, which is what
    /// makes them the increments of a martingale — uncorrelated under the
    /// null, with `Σ_n c_n` as the exact predictable variation the
    /// covariance score subtracts. A reading's score is that of its own predictive
    /// density `p(y | past)` in the predictor `η`, and its curvature the information
    /// there: `(y − E[η | past])/S` and `1/S` for the predictive variance `S`. Both
    /// are read as `E[(y − η)/σ² | y, past]` and `1/σ² − Var(η | y, past)/σ⁴`, on the
    /// grid the reading placed. For marks read together `S` is a matrix, and the scores
    /// covary by `S⁻¹`.
    ///
    /// The scores of what was known at entry come first ([`SubjectResiduals::known`]). A reading
    /// made at entry beside such an event is of the follow-up, and gets a place of its own.
    pub(crate) fn residuals(
        &self,
        states: &[ParameterBlockState],
    ) -> Result<Vec<SubjectResiduals>, String> {
        self.validate_states(states)?;
        let marks = self.marks();
        let atoms = self.atoms;
        let latent: Vec<f64> = states[marks..].iter().flat_map(|state| state.beta.iter().copied()).collect();
        let loadings = &latent[..marks * atoms];
        let rates = self.atom_rates(&latent);
        let log_noise = self.log_noise(&latent);
        let centring = if let Some(reference) = self.reference.as_ref() {
            let values = self.refresh_normaliser(states)?;
            Some(reference.carry_to_nodes(
                &values.log_normaliser, self.marks(), self.nodes.total_nodes)
                .map_err(|error| error.to_string())?)
        } else { None };
        let held = centring.as_deref();
        let gh = &self.gh;
        let time_scale = self.time_scale;
        let all_marks = vec![true; marks];
        self.nodes
            .subjects
            .par_iter()
            .map(|subject| {
                let n = subject.len();
                let known = subject.known_nodes();
                let first = subject.first_row;
                let mut eta0 = Vec::with_capacity(n * marks);
                for node in 0..n {
                    for d in 0..marks {
                        eta0.push(states[d].eta[first + node]);
                    }
                }
                let normaliser: Option<Vec<f64>> =
                    held.map(|values| values[first * marks..(first + n) * marks].to_vec());
                let inputs = SubjectInputs {
                    nodes: subject,
                    eta0: &eta0,
                    loadings,
                    rates: &rates,
                    time_scale,
                    gh,
                    continuation_gap: 0.0,
                    log_normaliser: normaliser.as_deref(),
                    log_noise: &log_noise,
                };
                let mut scores = Vec::with_capacity(n * marks);
                let mut curvatures = Vec::with_capacity(n * marks);
                let mut fourth_cumulants = Vec::with_capacity(n * marks);
                let mut pairs = Vec::new();
                let mut times = Vec::with_capacity(n);
                let mut node = 0;
                forward_filter(&inputs, &all_marks, !log_noise.is_empty(), &mut |filtered| {
                    let intensities = expected_intensities(
                        &filtered.grid,
                        &filtered.log_predicted,
                        &eta0[node * marks..(node + 1) * marks],
                        loadings,
                        normaliser.as_ref().map(|m| &m[node * marks..(node + 1) * marks]),
                        marks,
                        atoms,
                    );
                    times.push(subject.times[node]);
                    for d in 0..marks {
                        let c = subject.exposures[[node, d]] * intensities[d];
                        scores.push(subject.counts[[node, d]] - c);
                        curvatures.push(c);
                        fourth_cumulants.push(c);
                    }
                    let (own, together) = filtered.reading_scores();
                    if node < known && !own.is_empty() {
                        times.push(subject.times[node]);
                        for terms in [&mut scores, &mut curvatures, &mut fourth_cumulants] {
                            terms.resize(times.len() * marks, 0.0);
                        }
                    }
                    let at = times.len() - 1;
                    for (mark, score, information) in own {
                        scores[at * marks + mark] = score;
                        curvatures[at * marks + mark] = information;
                    }
                    pairs.extend(together.into_iter().map(|(a, b, covariance)| (at, a, b, covariance)));
                    node += 1;
                })
                .map_err(|e| e.to_string())?;
                Ok(SubjectResiduals {
                    times,
                    known,
                    scores,
                    curvatures,
                    fourth_cumulants,
                    pairs,
                })
            })
            .collect()
    }

    /// Full `f64` joint evaluation, cached on the state: the value, its exact
    /// gradient, and the Hessian of [`Self::louis_joint`].
    ///
    /// The Hessian is Louis' identity evaluated by the same quadrature as the
    /// value, and the computed slope's own change for the free rates; it agrees
    /// with the second derivative of the computed value to the quadrature error
    /// the fit's certificate bounds. The gradient is the
    /// exact derivative of the computed value. A Newton iteration with an
    /// exact gradient and a Hessian accurate to a small relative error
    /// converges at that relative rate, and the outer LAML's log-determinant
    /// term sees the same Hessian its directional derivatives are taken of.
    pub(crate) fn joint_evaluation(
        &self,
        states: &[ParameterBlockState],
    ) -> Result<Arc<JointEvaluation>, String> {
        self.clear_reference_refusal();
        let key = Self::state_key(states);
        if let Ok(guard) = self.cache.lock()
            && let Some((k, value)) = guard.as_ref()
            && *k == key
        {
            return Ok(Arc::clone(value));
        }
        let (loglik, hessian, swept) = self.evaluate_generic::<f64>(states, None, None)?;
        let gradient = match swept {
            Some(gradient) => gradient,
            None => self.exact_gradient(states)?,
        };
        let total = self.total_width();
        let mut negative_hessian = Array2::<f64>::zeros((total, total));
        for i in 0..total {
            for j in 0..total {
                negative_hessian[[i, j]] = -hessian[i * total + j];
            }
        }
        let evaluation = Arc::new(JointEvaluation {
            log_likelihood: loglik,
            gradient: Array1::from(gradient),
            hessian: negative_hessian,
        });
        if let Ok(mut guard) = self.cache.lock() {
            *guard = Some((key, Arc::clone(&evaluation)));
        }
        Ok(evaluation)
    }

    /// Log-likelihood only (forward filter, no derivatives).
    pub fn log_likelihood(&self, states: &[ParameterBlockState]) -> Result<f64, String> {
        self.clear_reference_refusal();
        self.validate_states(states)?;
        let beta: Vec<f64> = states.iter().flat_map(|s| s.beta.iter().copied()).collect();
        Ok(self.path_value(states, &beta)?)
    }

    /// `D_β H[u]` for the negative log-likelihood Hessian `H`.
    pub(crate) fn directional_hessian(
        &self,
        states: &[ParameterBlockState],
        u: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        self.clear_reference_refusal();
        let total = self.total_width();
        let (_, hessian, _) = self.evaluate_generic::<OneSeed>(states, Some(u), None)?;
        let mut out = Array2::<f64>::zeros((total, total));
        for i in 0..total {
            for j in 0..total {
                out[[i, j]] = -hessian[i * total + j].eps();
            }
        }
        Ok(out)
    }

    /// `D²_β H[u, v]` for the negative log-likelihood Hessian `H`.
    pub(crate) fn second_directional_hessian(
        &self,
        states: &[ParameterBlockState],
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Array2<f64>, String> {
        self.clear_reference_refusal();
        let total = self.total_width();
        let (_, hessian, _) = self.evaluate_generic::<TwoSeed>(states, Some(u), Some(v))?;
        let mut out = Array2::<f64>::zeros((total, total));
        for i in 0..total {
            for j in 0..total {
                out[[i, j]] = -hessian[i * total + j].eps_del();
            }
        }
        Ok(out)
    }
}

/// The band `(ν_min, ν_max)` of dimensionless rates the cohort's own
/// breakpoints resolve: [`CohortNodes::rate_band`] in units of `T̄`, the
/// same at every mesh refinement, so a refinement never moves the chart
/// under the coefficient that lives in it.
fn rate_band(nodes: &CohortNodes, time_scale: f64) -> Result<(f64, f64), EventHistoryError> {
    nodes
        .rate_band
        .map(|(lower, upper)| (lower * time_scale, upper * time_scale))
        .ok_or_else(|| EventHistoryError::InvalidInput {
            reason:
                "the cohort admits no band of latent rates: no subject has two distinct breakpoints"
                    .to_string(),
        })
}

/// Every atom's dimensionless rate `ν` at a latent block, from the chart's
/// band, the held values and the width the loadings occupy — everything a
/// saved predictor carries, and nothing of the training cohort (gam#2966).
///
/// The loadings come first in the latent block, then the free rates in atom
/// order, so the coefficient of the `i`-th free rate sits at
/// `loading_width + i`. A held rate has no coefficient and is its own value.
pub(crate) fn atom_rates_of<S: JetField>(
    band: (f64, f64),
    held: &[Option<f64>],
    loading_width: usize,
    latent: &[S],
) -> Vec<S> {
    let mut free = latent[loading_width..].iter();
    held.iter()
        .map(|held| match held {
            Some(value) => latent[0].constant_like(*value),
            None => rate_from_chart(band, free.next().expect("a rate that is not held has a coefficient")),
        })
        .collect()
}

/// The reference-law snapshot a population's normalisers at `beta` make: the
/// population's own grid and profiles beside the evolution those coefficients
/// gave it.
///
/// One assembly, two callers. [`EventHistoryFamily::refresh_normaliser`] produces the
/// normalisers through the family, which relays a `ReferenceStep` refusal back
/// typed for the custom-family engine; a prediction produces them through
/// `reference_normalisers` and has no engine to relay through
/// (`super::predictor`). Only the production differs, so only the production
/// is written twice.
pub(crate) fn reference_law(
    tables: &ReferenceTables,
    beta: &[f64],
    values: crate::preserve::Normalisers<f64>,
) -> RiskSetCentring {
    let (_, mask_of_mark) = crate::preserve::killing_masks(&tables.kinds);
    RiskSetCentring {
        grid: tables.grid.clone(),
        profiles: tables.profiles.clone(),
        coefficients: beta.to_vec(),
        log_normaliser: values.log_normaliser,
        log_risk_mass: values.log_risk_mass,
        masks: values.masks,
        mask_of_mark,
    }
}

/// What evaluating a reference population's normalisers needs beside its
/// tables and a coefficient state: the block layout the coefficients are laid
/// out in, the latent dimensions, the time scale and the quadrature rule.
pub(crate) struct ReferenceLawShape<'a> {
    pub block_offsets: &'a [usize],
    pub marks: usize,
    pub atoms: usize,
    pub time_scale: f64,
    pub gh: &'a GaussHermite,
}

/// The reference population's log normalisers and log risk masses at one
/// coefficient state, per stratum and grid node.
///
/// This reads the population's tables and the coefficients and nothing else,
/// which is what lets a saved predictor evaluate the same law the fit
/// evaluated: [`EventHistoryFamily::reference_values`] is this function plus
/// the family's typed-refusal relay (gam#2966).
pub(crate) fn reference_normalisers<S: Jet>(
    tables: &ReferenceTables,
    shape: &ReferenceLawShape<'_>,
    beta: &[S],
    loadings: &[S],
    rates: &[S],
) -> Result<crate::preserve::Normalisers<S>, EventHistoryError> {
    let marks = shape.marks;
    let nodes = tables.grid.len();
    let mut normalisers = Vec::new();
    let mut risk_mass = Vec::new();
    let mut masks = 0;
    for st in 0..tables.strata {
        let mut eta0 = Vec::with_capacity(nodes * marks);
        for n in 0..nodes {
            for d in 0..marks {
                let row = st * nodes + n;
                let mut value = beta[0].constant_like(tables.offsets[d][row]);
                for (j, x) in tables.designs[d].row(row).iter().enumerate() {
                    value = value.add(&beta[shape.block_offsets[d] + j].scale(*x));
                }
                eta0.push(value);
            }
        }
        let out = stratum_normalisers(
            &tables.grid,
            &eta0,
            loadings,
            rates,
            shape.time_scale,
            shape.gh,
            &tables.kinds,
            shape.atoms,
        )?;
        masks = out.masks;
        normalisers.extend(out.log_normaliser);
        risk_mass.extend(out.log_risk_mass);
    }
    Ok(crate::preserve::Normalisers {
        log_normaliser: normalisers,
        log_risk_mass: risk_mass,
        masks,
    })
}

/// The chart of the rate band: `ν(u) = ν_min + (ν_max − ν_min) · u² / (1 + u²)`.
pub(crate) fn rate_from_chart<S: JetField>(band: (f64, f64), u: &S) -> S {
    let (lower, upper) = band;
    let square = u.mul(u);
    let fraction = square.mul(&recip(&add_real(&square, 1.0)));
    add_real(&fraction.scale(upper - lower), lower)
}

/// The inverse chart: the coordinate `u ≥ 0` at which [`rate_from_chart`]
/// returns `ν`, with `ν` clamped into the band.
pub(crate) fn rate_chart(band: (f64, f64), rate: f64) -> f64 {
    let (lower, upper) = band;
    let fraction = ((rate - lower) / (upper - lower)).clamp(0.0, 1.0 - f64::EPSILON);
    (fraction / (1.0 - fraction)).sqrt()
}

impl CustomFamily for EventHistoryFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let joint = self.joint_evaluation(block_states)?;
        let offsets = self.block_offsets();
        let mut blockworking_sets = Vec::with_capacity(offsets.len() - 1);
        for b in 0..offsets.len() - 1 {
            let range = offsets[b]..offsets[b + 1];
            let gradient = joint.gradient.slice(s![range.clone()]).to_owned();
            let hessian = joint.hessian.slice(s![range.clone(), range]).to_owned();
            blockworking_sets.push(BlockWorkingSet::ExactNewton {
                gradient,
                hessian: SymmetricMatrix::Dense(hessian),
            });
        }
        Ok(FamilyEvaluation {
            log_likelihood: joint.log_likelihood,
            blockworking_sets,
        })
    }

    fn log_likelihood_only(&self, block_states: &[ParameterBlockState]) -> Result<f64, String> {
        self.log_likelihood(block_states)
    }

    fn classical_deviance(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<f64>, String> {
        self.validate_states(block_states)?;
        Ok(None)
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    fn inner_coefficient_objective_is_globally_convex(&self) -> bool {
        false
    }

    fn output_channel_assignment(&self, specs: &[ParameterBlockSpec]) -> Option<Vec<usize>> {
        Some((0..specs.len()).collect())
    }

    fn block_coefficient_coordinate(
        &self,
        block_states: &[ParameterBlockState],
        block_index: usize,
        block_spec: &ParameterBlockSpec,
    ) -> CoefficientCoordinate {
        // The family owns the chain rule from node predictors to coefficients
        // through its stored designs, so no block may be reparameterised.
        if block_index >= block_states.len() || block_spec.name.is_empty() {
            return CoefficientCoordinate::Structural;
        }
        CoefficientCoordinate::Structural
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(self.joint_evaluation(block_states)?.hessian.clone()))
    }

    fn exact_newton_joint_gradient_evaluation(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<ExactNewtonJointGradientEvaluation>, String> {
        self.check_blocks(block_states, specs.len())?;
        let joint = self.joint_evaluation(block_states)?;
        Ok(Some(ExactNewtonJointGradientEvaluation {
            log_likelihood: joint.log_likelihood,
            gradient: joint.gradient.clone(),
        }))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(self.directional_hessian(block_states, d_beta_flat)?))
    }

    fn exact_newton_joint_hessiansecond_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_u_flat: &Array1<f64>,
        d_betav_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(self.second_directional_hessian(
            block_states,
            d_beta_u_flat,
            d_betav_flat,
        )?))
    }

    fn joint_jeffreys_term_required(&self) -> bool {
        self.prior_span.is_some()
    }

    fn jeffreys_span_basis(&self) -> Result<Option<Array2<f64>>, String> {
        Ok(self.prior_span.as_deref().cloned())
    }

    fn joint_jeffreys_information_matches_observed_hessian(&self) -> bool {
        false
    }

    fn joint_jeffreys_information(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Arc<dyn Information> {
        Arc::new(jeffreys::MarkInformation {
            family: self.clone(),
            states: block_states.to_vec(),
            blocks: specs.len(),
        })
    }

    fn jeffreys_information_order(&self) -> usize {
        4
    }
}

/// Fit specification for an event-history model.
#[derive(Clone)]
pub(crate) struct EventHistorySpec {
    /// One covariate/time term collection per mark, or a single one shared by
    /// every mark. Feature columns index the node data matrix: the covariate
    /// table's columns followed by the node time.
    pub covariates: Vec<TermCollectionSpec>,
    /// Gauss-Legendre order per mesh cell.
    pub quadrature_order: usize,
    /// Starting Gauss-Hermite order per latent axis.
    pub gauss_hermite_order: usize,
    /// The certificate's tolerance: the largest shift any fitted coefficient
    /// is estimated to make under a refinement of the Gauss-Hermite order,
    /// the time mesh or the reference grid, in units of its posterior
    /// standard deviation. This is a local first-order stationarity check,
    /// not a bound on every forecast or on the posterior approximation. The
    /// default is 0.05.
    pub quadrature_tolerance: f64,
    /// The reference population every mark's baseline is the marginal rate
    /// of. `None` centres the latent term on the stationary prior, so
    /// `exp(η⁰)` is the intensity averaged over everybody the cohort started
    /// with; `Some` centres it on the risk set at every age, so `exp(η⁰)` is
    /// the incidence among those still at risk (see `super::preserve`).
    pub reference: Option<ReferenceStrata>,
    pub options: BlockwiseFitOptions,
    /// What the covariate formulas' term builder recorded about the model it
    /// built — where that differs from the literal request, or a default it
    /// chose — carried onto the fit for the caller to surface.
    pub inference_notes: FitNotes,
}

impl EventHistorySpec {
    pub fn new(covariates: Vec<TermCollectionSpec>) -> Self {
        Self {
            covariates,
            quadrature_order: super::cohort::quadrature_order_for_degree(3),
            gauss_hermite_order: 9,
            quadrature_tolerance: 5e-2,
            reference: None,
            options: BlockwiseFitOptions::default(),
            inference_notes: FitNotes::default(),
        }
    }
}

/// One stationarity check of the fitted coefficients under a refinement.
///
/// The shift is the exact first-order move of the penalised mode: at the
/// fitted coefficients the current setting is stationary, so the refined
/// setting's mode sits at `β + V (g' − g)` with `g'` and `g` the two
/// settings' exact gradients at the same `β` and `V` the fit's own posterior
/// covariance — the inverse of the penalised Hessian, which is the operator
/// that turns a gradient discrepancy into a coefficient one. Measuring it
/// this way costs one gradient per candidate instead of a second fit, and it
/// is reported in the units the shift has to be judged in: posterior
/// standard deviations.
#[derive(Clone, Debug)]
pub struct RefinementCheck {
    /// The refined setting that was checked (a Gauss-Hermite order or a mesh
    /// refinement level).
    pub candidate: usize,
    /// The largest coefficient shift under the refinement, in posterior
    /// standard deviations.
    pub coefficient_shift: f64,
    /// The log-likelihood at the fitted coefficients under the refinement.
    pub log_likelihood: f64,
}

/// Certificate that the fitted coefficients are stationary under a
/// refinement of the latent quadrature and of the time mesh.
#[derive(Clone, Debug)]
pub struct QuadratureCertificate {
    pub gauss_hermite_order: usize,
    pub mesh_refinement: usize,
    pub log_likelihood: f64,
    /// The check against the next Gauss-Hermite order (`2·order − 1`).
    pub gauss_hermite: RefinementCheck,
    /// The check against the mesh with every cell halved.
    pub mesh: RefinementCheck,
}

/// A fitted event-history model.
pub struct EventHistoryFit {
    pub nodes: Arc<CohortNodes>,
    pub family: EventHistoryFamily,
    pub fit: UnifiedFitResult,
    pub mark_kinds: Vec<MarkKind>,
    /// Frozen per-mark term collections for prediction.
    pub frozen_specs: Vec<TermCollectionSpec>,
    pub designs: Vec<TermCollectionDesign>,
    /// `C(0) = E[A Aᵀ | data]`: the posterior mean of the covariance across
    /// marks of the latent log-intensity deviations at one time, the latent
    /// object the model identifies. Each atom contributes its mode
    /// `â_k â_kᵀ` plus the posterior spread of its loadings, so an atom whose
    /// evidence lives in that spread still carries variance here.
    pub covariance: Array2<f64>,
    /// `E[a_k a_kᵀ | data]` per atom, in the order of `loadings`' columns;
    /// their sum is `covariance`, and each decays with its own rate.
    pub atom_covariances: Vec<Array2<f64>>,
    /// Eigenvalues of `covariance`, descending.
    pub eigenvalues: Array1<f64>,
    /// The posterior standard deviation of each eigenvalue, from the fit's
    /// own posterior covariance of the loadings through the first-order
    /// eigenvalue perturbation: what says whether a direction is resolved.
    pub eigenvalue_sd: Array1<f64>,
    /// Unit eigenvectors of `covariance`, as columns matching `eigenvalues`.
    pub eigenvectors: Array2<f64>,
    /// The participation ratio `(tr C)² / tr(C²)`: the continuous count of
    /// directions `covariance` uses.
    pub effective_rank: f64,
    /// Factor coordinates `a[d, k]` of the covariance at the posterior mode,
    /// in the canonical gauge: atoms ordered by rate (slowest first) and each
    /// column signed so that its largest entry is positive. With distinct
    /// rates the temporal covariance identifies each atom up to that gauge;
    /// at equal rates only the covariance is identified.
    pub loadings: Array2<f64>,
    /// `ln(rate_k · time_scale)`.
    pub log_rates: Vec<f64>,
    /// Rates in the data's time unit.
    pub rates: Vec<f64>,
    /// Whether each atom's rate sits at a limit of the mesh's resolution — a
    /// static frailty at the slow end, the mesh's own spacing at the fast
    /// end — where the likelihood is flat in it, so it was held there rather
    /// than fitted.
    pub rate_held: Vec<bool>,
    /// `ln λ_k`: the precision of each atom's empirical-Bayes loading prior,
    /// chosen by the evidence when the atom entered.
    pub atom_log_lambdas: Vec<f64>,
    pub time_scale: f64,
    /// Gauss-Legendre order per mesh cell used for the training nodes.
    pub quadrature_order: usize,
    /// Mesh refinement level of the training nodes.
    pub mesh_refinement: usize,
    pub quadrature: QuadratureCertificate,
    /// Every rank step the evidence judged, in order.
    pub rank_path: Vec<RankStep>,
    /// Per reference grid the selection ran on, in order, the first-order
    /// move of any fitted coefficient the next grid makes at the fitted
    /// coefficients, in posterior standard deviations ([`RefinementCheck`]).
    pub reference_refinements: Vec<f64>,
    /// Authoritative centring at the final coefficient state.
    pub centring: Option<RiskSetCentring>,
    /// The returned reference grid's certificate, in posterior standard
    /// deviations: its fixed-coefficient refinement steps to the first finer
    /// grid whose steps contract, plus that grid's geometric-tail estimate
    /// (`select_reference_grid`), within `quadrature_tolerance`; absent for
    /// prior centring.
    pub reference_certificate: Option<f64>,
    /// The term builder's notes on the covariate formulas: `advisories` where
    /// the fitted basis differs from the literal request (for example a
    /// smooth given fewer knots than it asked for because its covariate has
    /// fewer distinct values), `informational` for defaults chosen on the
    /// user's behalf. With one formula per mark each note names its mark.
    pub inference_notes: FitNotes,
}

impl EventHistoryFit {
    /// The rank of the latent covariance the fit carries: the rank the
    /// evidence supports, unless [`Self::unresolved_growth`] reports that the
    /// path stopped on a decision it could not resolve.
    pub fn rank(&self) -> usize {
        self.log_rates.len()
    }

    /// The growth the rank path could not resolve, when it stopped for that
    /// reason rather than on the evidence.
    pub fn unresolved_growth(&self) -> Option<&UnresolvedGrowth> {
        self.rank_path.last().and_then(RankStep::unresolved)
    }

    /// The decrease of the outer LAML criterion each accepted atom brought.
    pub fn atom_evidence(&self) -> Vec<f64> {
        self.rank_path.iter().filter(|step| step.accepted()).map(|step| step.evidence_gain).collect()
    }

    /// `C(Δ) = Σ_k E[a_k a_kᵀ] e^{−r_k |Δ|}`: the latent covariance across a
    /// lag of `lag` time units.
    pub fn temporal_covariance(&self, lag: f64) -> Array2<f64> {
        super::covariance::temporal_covariance(
            self.marks(),
            &self.atom_covariances,
            &self.rates,
            lag,
        )
    }

    pub fn marks(&self) -> usize {
        self.nodes.marks
    }

    /// `ln σ` of every measured mark, in the units of `CohortNodes::units`; `None`
    /// without one.
    pub(crate) fn log_noise(&self) -> Option<&Array1<f64>> {
        self.fit.block_states.last().map(|state| &state.beta).filter(|_| !self.nodes.units.is_empty())
    }

    /// Every measured mark with the standard deviation of a reading about its
    /// predictor and the latent state, in the mark's own unit.
    pub fn measurement_noise(&self) -> Vec<(usize, f64)> {
        let log_noise = self.log_noise().into_iter().flatten();
        self.nodes.units.iter().zip(log_noise).map(|(unit, log)| (unit.mark, unit.scale * log.exp())).collect()
    }

    /// Fitted coefficients of the mark-`d` block: the coefficients of the
    /// population log-intensity surface `η⁰`. `exp(η⁰)` is the intensity
    /// averaged over the latent state, since the latent term enters as
    /// `−½|a_d|² + a_d · z`, whose Gaussian mixing the shift cancels exactly.
    /// For a measured mark `η⁰` is the mean reading, as `(value − centre)/scale`
    /// of its `MeasuredUnit`.
    pub fn mark_coefficients(&self, d: usize) -> &Array1<f64> {
        &self.fit.block_states[d].beta
    }
}

fn identity_pattern_design(n_obs: usize, width: usize) -> Result<Array2<f64>, EventHistoryError> {
    if n_obs < width {
        return Err(EventHistoryError::InvalidInput {
            reason: format!(
                "the cohort has {n_obs} nodes but the latent block needs at least {width}"
            ),
        });
    }
    let mut design = Array2::<f64>::zeros((n_obs, width));
    for i in 0..width {
        design[[i, i]] = 1.0;
    }
    Ok(design)
}

/// The latent block: loadings then log-rates. Each atom's loadings carry an
/// isotropic Gaussian prior `a_k ~ N(0, λ_k⁻¹ I)` — the penalty toward no
/// latent effect — whose precision the evidence chose when the atom entered
/// (see [`super::covariance::empirical_bayes_ridge`]); it is held fixed in
/// the fit, so the latent block adds no outer smoothing coordinate. The
/// log-rate is an unpenalised structural coordinate: with the loadings off
/// zero it is identified by the likelihood, and a prior on it would have no
/// "no effect" to point at.
///
/// Every atom starts where the evidence put it: the atoms already carried
/// keep the values the fit one rank down reached, and the new one begins at
/// the posterior mode of its loading under its prior, along the direction
/// and at the rate the covariance score named. Nothing here is a symmetric
/// start a deterministic Newton could leave symmetric.
pub(crate) fn latent_block_spec(
    n_obs: usize,
    marks: usize,
    atoms: usize,
    start: &RankStart,
    band: (f64, f64),
) -> Result<ParameterBlockSpec, EventHistoryError> {
    if atoms == 0 {
        return Err(EventHistoryError::InvalidInput {
            reason: "a latent block needs at least one atom".to_string(),
        });
    }
    let carried = match start.atom {
        Some(_) => atoms - 1,
        None => atoms,
    };
    if start.loadings.len() != marks * carried
        || start.log_rates.len() != carried
        || start.log_lambdas.len() != carried
        || start.rate_held.len() != carried
    {
        return Err(EventHistoryError::InvalidInput {
            reason: format!(
                "a rank start for {atoms} atoms carries {} loadings, {} rates, {} ridges and {} rate flags for {carried} atoms",
                start.loadings.len(),
                start.log_rates.len(),
                start.log_lambdas.len(),
                start.rate_held.len()
            ),
        });
    }
    let held = start.held_rates();
    let free_rates = held.iter().filter(|h| h.is_none()).count();
    let width = marks * atoms + free_rates;
    let design = identity_pattern_design(n_obs, width)?;
    let mut initial_beta = Array1::<f64>::zeros(width);
    let mut log_lambdas = Vec::with_capacity(atoms);
    let mut log_rates = Vec::with_capacity(atoms);
    for d in 0..marks {
        for k in 0..carried {
            initial_beta[d * atoms + k] = start.loadings[d * carried + k];
        }
    }
    for k in 0..carried {
        log_rates.push(start.log_rates[k]);
        log_lambdas.push(start.log_lambdas[k]);
    }
    if let Some(atom) = start.atom.as_ref() {
        if !atom.ridge.accepted || !atom.ridge.log_lambda.is_finite() {
            return Err(EventHistoryError::InvalidInput {
                reason: "a rank start can only grow by an atom the evidence accepted".to_string(),
            });
        }
        for d in 0..marks {
            initial_beta[d * atoms + carried] = atom.loading[d];
        }
        log_rates.push(atom.log_rate);
        log_lambdas.push(atom.ridge.log_lambda);
    }
    let mut slot = marks * atoms;
    for (k, held) in held.iter().enumerate() {
        if held.is_none() {
            initial_beta[slot] = rate_chart(band, log_rates[k].exp());
            slot += 1;
        }
    }
    let mut penalties = Vec::with_capacity(atoms);
    let mut nullspace_dims = Vec::with_capacity(atoms);
    for (k, &log_lambda) in log_lambdas.iter().enumerate() {
        let mut s = Array2::<f64>::zeros((width, width));
        for d in 0..marks {
            s[[d * atoms + k, d * atoms + k]] = 1.0;
        }
        penalties.push(PenaltyMatrix::Dense(s).with_fixed_log_lambda(log_lambda));
        nullspace_dims.push(width - marks);
    }
    Ok(ParameterBlockSpec {
        name: "latent".to_string(),
        design: DesignMatrix::Dense(DenseDesignMatrix::from(Arc::new(design))),
        offset: Array1::zeros(n_obs),
        penalties,
        nullspace_dims,
        initial_log_lambdas: Array1::from(log_lambdas),
        initial_beta: Some(initial_beta),
        gauge_priority: 100,
        jacobian_callback: None,
        ..ParameterBlockSpec::defaults()
    })
}

/// The log noise scales of the measured marks. `None` starts every one at its mark's
/// own standard deviation, one in the model's units.
fn noise_block_spec(n_obs: usize, measured: usize, start: Option<&Array1<f64>>) -> Result<ParameterBlockSpec, EventHistoryError> {
    Ok(ParameterBlockSpec {
        name: "noise".to_string(),
        design: DesignMatrix::Dense(DenseDesignMatrix::from(Arc::new(identity_pattern_design(n_obs, measured)?))),
        offset: Array1::zeros(n_obs),
        penalties: Vec::new(),
        nullspace_dims: Vec::new(),
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: Some(start.cloned().unwrap_or_else(|| Array1::zeros(measured))),
        gauge_priority: 100,
        jacobian_callback: None,
        ..ParameterBlockSpec::defaults()
    })
}

/// The block of one mark's covariate/time smooths.
pub(crate) fn mark_block_spec(name: &str, design: &TermCollectionDesign) -> ParameterBlockSpec {
    ParameterBlockSpec {
        name: name.to_string(),
        design: design.design.clone(),
        offset: design.affine_offset.clone(),
        penalties: design.penalties_as_penalty_matrix(),
        nullspace_dims: design.nullspace_dims.clone(),
        initial_log_lambdas: Array1::zeros(design.penalties.len()),
        initial_beta: None,
        gauge_priority: 150,
        jacobian_callback: None,
        ..ParameterBlockSpec::defaults()
    }
}

/// Fit an event-history model from formula right-hand sides such as
/// `x + s(time)`: one formula that every mark uses (with its own
/// coefficients), or one formula per mark in the cohort's mark order, so that
/// a mark's log-intensity carries only the terms that belong to it — a disease
/// its own score, not every score of every other disease. `reference` is the
/// population whose incidence the baselines follow; `None` keeps the
/// stationary prior's centring.
pub fn fit_event_history_formulas<F: AsRef<str>>(
    cohort: &mut EventHistoryCohort,
    formulas: &[F],
    options: BlockwiseFitOptions,
    reference: Option<ReferenceStrata>,
) -> Result<EventHistoryFit, EventHistoryError> {
    cohort.validate()?;
    let marks = cohort.marks();
    if formulas.len() != 1 && formulas.len() != marks {
        return Err(EventHistoryError::InvalidInput {
            reason: format!(
                "expected one formula or one per mark ({marks}), got {}",
                formulas.len()
            ),
        });
    }
    let mut spec = EventHistorySpec::new(Vec::new());
    spec.options = options;
    let rows = design_rows(cohort, spec.quadrature_order)?;
    let (covariates, notes) = covariate_specs_from_formulas(cohort, formulas, rows.view())?;
    spec.covariates = covariates;
    spec.inference_notes = notes;
    spec.reference = reference;
    fit_event_history(cohort, &spec)
}

/// Resolve one formula shared by every mark, or one per mark, against the
/// design rows, with the term builder's notes on each. With one formula per
/// mark an error or a note names the mark its formula belongs to.
pub(crate) fn covariate_specs_from_formulas<F: AsRef<str>>(
    cohort: &EventHistoryCohort,
    formulas: &[F],
    rows: ArrayView2<'_, f64>,
) -> Result<(Vec<TermCollectionSpec>, FitNotes), EventHistoryError> {
    let mut covariates = Vec::with_capacity(formulas.len());
    let mut notes = FitNotes::default();
    for (d, formula) in formulas.iter().enumerate() {
        let mut formula_notes = FitNotes::default();
        let terms = super::formula::covariate_spec_from_formula(
            formula.as_ref(),
            rows,
            cohort,
            &mut formula_notes,
        )
        .map_err(|error| {
            if formulas.len() == 1 {
                error
            } else {
                EventHistoryError::InvalidInput {
                    reason: format!("mark {:?}: {error}", cohort.mark_names[d]),
                }
            }
        })?;
        covariates.push(terms);
        let label = |note: String| {
            if formulas.len() == 1 {
                note
            } else {
                format!("mark {:?}: {note}", cohort.mark_names[d])
            }
        };
        notes
            .advisories
            .extend(formula_notes.advisories.into_iter().map(label));
        notes
            .informational
            .extend(formula_notes.informational.into_iter().map(label));
    }
    Ok((covariates, notes))
}

/// The family and its block specs at one (order, mesh refinement) setting.
struct Built {
    nodes: Arc<CohortNodes>,
    family: EventHistoryFamily,
    designs: Vec<TermCollectionDesign>,
    dense: Vec<Arc<Array2<f64>>>,
    specs: Vec<ParameterBlockSpec>,
}

impl Built {
    /// Block states at the given per-block coefficients (the node predictors
    /// recomputed from this setting's designs).
    fn states(&self, betas: &[Array1<f64>]) -> Vec<ParameterBlockState> {
        let marks = self.family.marks();
        let mut states = Vec::with_capacity(betas.len());
        for (b, beta) in betas.iter().enumerate() {
            let eta = if b < marks {
                self.dense[b].dot(beta) + &self.designs[b].affine_offset
            } else {
                Array1::zeros(self.nodes.total_nodes)
            };
            states.push(ParameterBlockState {
                beta: beta.clone(),
                eta,
            });
        }
        states
    }
}

/// Bytes the family's evaluation may hold at once, one subject per thread.
///
/// Every path holds a node or two and one forward kernel: a few densities on the
/// grid, one row's bases and inner points, and `2K + 1` numbers per target point.
/// The gradient's sweeps keep nothing else, in `1 + TANGENT_WIDTH` channels, and
/// neither does the change of the slope along a fitted rate, in `8 (1 + TANGENT_WIDTH)`
/// (that direction and two outer ones), nor the reference law, whose second
/// derivatives take `4 (1 + TANGENT_WIDTH)²` (the block jet under two outer
/// directions). Louis' sweep has at most four channels, and keeps every node's
/// densities and four functions on the grid per coefficient.
fn transient_footprint_bytes(order: usize, size: EvaluationSize) -> Result<f64, EventHistoryError> {
    let s = product_grid_size(order, size.axes)? as f64;
    let marks = size.marks as f64;
    let step = s * (2.0 * (order as f64 + 1.0) + 2.0 * size.axes as f64 + 1.0 + 2.0 * (6.0 + marks));
    let chain = s * (4.0 * size.width as f64 + size.nodes as f64 * (4.0 + marks));
    let sweep = 1.0 + TANGENT_WIDTH as f64;
    let block = match size {
        EvaluationSize { reference: true, .. } => 4.0 * sweep * sweep,
        EvaluationSize { fitted_rate: true, .. } => 8.0 * sweep,
        _ => sweep,
    };
    Ok(8.0 * (block * step).max(4.0 * (step + chain)) * rayon::current_num_threads() as f64)
}

fn preflight(order: usize, size: EvaluationSize) -> Result<(), EventHistoryError> {
    let bytes = transient_footprint_bytes(order, size)?;
    let budget = gam_runtime::resource::MemoryGovernor::global().single_materialization_cap_bytes() as f64;
    if bytes > budget {
        return Err(EventHistoryError::InvalidInput {
            reason: format!(
                "an event-history evaluation at Gauss-Hermite order {order} over {} atoms ({} grid points) with {} nodes per subject needs about {:.1} GiB across {} threads, above this machine's {:.1} GiB materialisation budget; offer fewer atoms or a shorter follow-up per subject",
                size.axes,
                product_grid_size(order, size.axes)?,
                size.nodes,
                bytes / f64::from(1u32 << 30),
                rayon::current_num_threads(),
                budget / f64::from(1u32 << 30)
            ),
        });
    }
    Ok(())
}

/// What a rank-`K+1` fit starts from: the converged rank-`K` latent block
/// and the atom the covariance score proposed.
pub(crate) struct RankStart {
    /// The incumbent fit's coefficients of every mark block, in mark order,
    /// so a candidate starts its population surfaces where the fit one rank
    /// down left them rather than from zero; empty when nothing is carried.
    pub mark_betas: Vec<Array1<f64>>,
    /// Its log noise scales; `None` without measured marks or without an incumbent.
    pub log_noise: Option<Array1<f64>>,
    /// The rank-`K` loadings, `marks × K` row-major.
    pub loadings: Vec<f64>,
    /// `ln(rate · T̄)` of every atom the fit already has.
    pub log_rates: Vec<f64>,
    /// `ln λ_k` of each of those atoms' loading priors.
    pub log_lambdas: Vec<f64>,
    /// Whether each of those atoms' rates is held at a limit of the mesh's
    /// resolution rather than fitted.
    pub rate_held: Vec<bool>,
    /// The atom the covariance score proposed, when this start grows the
    /// rank. `None` re-starts the same rank from its own converged values,
    /// which is what certifying an accepted fit needs.
    pub(crate) atom: Option<NewAtom>,
}

impl RankStart {
    /// The start a converged fit gives: its own atoms, and `atom` beside them.
    pub(crate) fn of(fit: &EventHistoryFit, atom: Option<NewAtom>) -> Self {
        Self {
            mark_betas: fit.fit.block_states[..fit.marks()].iter().map(|s| s.beta.clone()).collect(),
            log_noise: fit.log_noise().cloned(),
            loadings: fit.loadings.iter().copied().collect(),
            log_rates: fit.log_rates.clone(),
            log_lambdas: fit.atom_log_lambdas.clone(),
            rate_held: fit.rate_held.clone(),
            atom,
        }
    }

    /// Per atom of the block this start describes, the dimensionless rate
    /// `ν` it is held at, or `None` when the rate is fitted.
    fn held_rates(&self) -> Vec<Option<f64>> {
        let mut held: Vec<Option<f64>> = self
            .rate_held
            .iter()
            .zip(self.log_rates.iter())
            .map(|(&held, &rate)| held.then_some(rate.exp()))
            .collect();
        if let Some(atom) = self.atom.as_ref() {
            held.push(atom.rate_held().then_some(atom.log_rate.exp()));
        }
        held
    }
}

/// A converged fit a certification ladder may read as its first rung instead
/// of solving the same objective again: the accepted candidate, which the rank
/// path fitted at the incumbent's setting (#2627). It carries what defines the
/// objective it solved, so the ladder admits it only where its own first rung
/// defines that objective.
pub(crate) struct Admitted {
    /// The (Gauss-Hermite order, mesh refinement) it was solved at.
    setting: (usize, usize),
    /// The rate each atom is held at, or `None` for a fitted rate.
    held_rates: Vec<Option<f64>>,
    /// The fixed log precisions of the atoms' loading priors, in the fit's
    /// own block order (the latent block's penalties are last).
    fixed_log_lambdas: Vec<f64>,
    /// The number of reference-grid nodes, `None` under the stationary prior.
    reference_nodes: Option<usize>,
    fit: UnifiedFitResult,
}

impl Admitted {
    /// The accepted candidate with what defines its objective.
    pub(crate) fn of(candidate: EventHistoryFit) -> Self {
        let atoms = candidate.rank();
        let n_lambda = candidate.fit.log_lambdas.len();
        Self {
            setting: (
                candidate.quadrature.gauss_hermite_order,
                candidate.quadrature.mesh_refinement,
            ),
            held_rates: candidate.family.held_rates.clone(),
            fixed_log_lambdas: candidate
                .fit
                .log_lambdas
                .iter()
                .skip(n_lambda.saturating_sub(atoms))
                .copied()
                .collect(),
            reference_nodes: candidate.family.reference.as_ref().map(|r| r.grid.len()),
            fit: candidate.fit,
        }
    }

    /// Whether `built`, a ladder's rung at `setting`, defines the objective
    /// this fit solved: the same order and mesh, the same held rates, the same
    /// fixed loading priors and the same reference grid; everything else (the
    /// frozen bases, the penalties, the options) is the one specification both
    /// were built from. A published fit lists its atoms in the canonical gauge,
    /// so a certification ladder started from it may order them differently.
    /// Where the held rates and priors still agree slot by slot, the reordered
    /// atoms are interchangeable in the objective, so a converged fit of one is
    /// a converged fit of the other.
    fn defines(&self, built: &Built, setting: (usize, usize)) -> bool {
        let marks = built.family.marks();
        let fixed: Option<&Array1<f64>> = built
            .specs
            .get(marks)
            .map(|latent| &latent.initial_log_lambdas);
        self.setting == setting
            && self.held_rates == built.family.held_rates
            && fixed.is_some_and(|fixed| fixed.iter().eq(self.fixed_log_lambdas.iter()))
            && self.reference_nodes == built.family.reference.as_ref().map(|r| r.grid.len())
    }
}

/// One step of the rank path: what the covariance score proposed and what
/// the evidence made of it.
#[derive(Clone, Debug)]
pub struct RankStep {
    /// Rank before the step.
    pub rank: usize,
    /// Top eigenvalue of the differentiated loading curvature at the
    /// proposed rate, after its quadrature-resolution check.
    pub score_eigenvalue: f64,
    /// `μ² / (4J)` of the top direction: its second-order evidence gain in
    /// nats, the matched-filter statistic the rate maximises. Where the likelihood then
    /// took a slower or a static factor, it is still the statistic's maximum.
    pub standardised_gain: f64,
    /// Proposed rate in the data's time unit; zero denotes a static factor.
    pub proposed_rate: f64,
    /// The proposal wanted a rate faster than the cohort's breakpoints
    /// resolve and was held at the fastest they do: the residuals carry
    /// structure the design cannot time.
    pub at_resolution_limit: bool,
    /// The rate sits at a limit of the mesh's resolution (a static frailty
    /// at the slow end, the mesh's own spacing at the fast end), where the
    /// likelihood is flat in it, so it is held there rather than fitted.
    pub rate_held: bool,
    /// `ln λ̂`: the precision of the loading prior the evidence chose;
    /// infinite when no finite prior raises the marginal likelihood.
    pub ridge_log_lambda: f64,
    /// Fitted Laplace-criterion gain, or zero when no candidate was fitted.
    /// This is not an exact marginal evidence calculation.
    pub evidence_gain: f64,
    /// The realised increase of the marginal log-likelihood at the mode from
    /// the rank before to the fitted candidate; zero if no fit was attempted.
    pub log_likelihood_gain: f64,
    pub outcome: RankOutcome,
}

/// What became of a proposed atom.
#[derive(Clone, Debug)]
pub enum RankOutcome {
    /// The fitted candidate lowered the outer criterion: the atom entered.
    Accepted,
    /// The evidence keeps the loading at zero, or the fitted candidate did not
    /// lower the outer criterion.
    Refused,
    /// An integral the decision reads is unresolved at the ladder's top
    /// certifiable rung, or the evidence rises for ever as the loadings' prior
    /// widens. The returned model is the certified incumbent, and its
    /// rank is not one the evidence selected over the next.
    Unresolved(UnresolvedGrowth),
}

impl RankStep {
    fn new(rank: usize, atom: &NewAtom, time_scale: f64, outcome: RankOutcome) -> Self {
        Self {
            rank,
            score_eigenvalue: atom.eigenvalue,
            standardised_gain: atom.standardised_gain,
            proposed_rate: atom.log_rate.exp() / time_scale,
            at_resolution_limit: atom.at_upper_limit,
            rate_held: atom.rate_held(),
            ridge_log_lambda: atom.ridge.log_lambda,
            evidence_gain: 0.0,
            log_likelihood_gain: 0.0,
            outcome,
        }
    }

    pub fn accepted(&self) -> bool {
        matches!(self.outcome, RankOutcome::Accepted)
    }

    pub fn unresolved(&self) -> Option<&UnresolvedGrowth> {
        match &self.outcome {
            RankOutcome::Unresolved(growth) => Some(growth),
            RankOutcome::Accepted | RankOutcome::Refused => None,
        }
    }
}

/// An integral a rank decision reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecisionIntegral {
    /// The added factor's loading curvature at zero loading.
    AddedFactorCurvature,
    /// The likelihood profile along a proposed loading direction.
    DirectionalProfile,
}

impl DecisionIntegral {
    pub fn name(self) -> &'static str {
        match self {
            Self::AddedFactorCurvature => "added_factor_curvature",
            Self::DirectionalProfile => "directional_profile",
        }
    }
}

/// A rank decision the incumbent's setting could not resolve at the ladder's
/// top certifiable rung, or that has no best prior to resolve.
#[derive(Clone, Debug)]
pub struct UnresolvedGrowth {
    /// The Gauss-Hermite order the incumbent is certified at.
    pub gauss_hermite_order: usize,
    /// The integral that is unresolved there.
    pub integral: DecisionIntegral,
    /// Why it is unresolved.
    pub reason: String,
}

/// The number of intervals of the reference grid at `refinement`: the
/// quadrature order's cells, halved `refinement` times.
fn reference_intervals(quadrature_order: usize, refinement: usize) -> Result<usize, EventHistoryError> {
    u32::try_from(refinement)
        .ok()
        .and_then(|shift| 1usize.checked_shl(shift))
        .and_then(|cells| quadrature_order.max(2).checked_mul(cells))
        .ok_or_else(|| EventHistoryError::NumericalFailure {
            reason: format!("the reference grid at refinement {refinement} has more intervals than a machine word counts"),
        })
}

/// The fit's posterior covariance over all `total` coefficients and each
/// coefficient's posterior standard deviation: the operator a refinement's
/// gradient discrepancy is turned into a coefficient move with, and the units
/// that move is read in ([`RefinementCheck`]). The certificate needs the whole
/// matrix, not only its diagonal: a gradient discrepancy in one coefficient
/// moves every coefficient it is correlated with.
fn posterior_scale(
    fit: &UnifiedFitResult,
    total: usize,
) -> Result<(Array2<f64>, Vec<f64>), EventHistoryError> {
    let covariance = fit
        .beta_covariance()
        .filter(|c| c.nrows() == total && c.ncols() == total)
        .ok_or_else(|| EventHistoryError::Fit {
            reason: format!(
                "the fit carries no {total}×{total} posterior covariance, which the refinement certificate measures its shift in"
            ),
        })?
        .clone();
    let sd: Vec<f64> = (0..total)
        .map(|q| covariance[[q, q]].max(0.0).sqrt())
        .collect();
    if let Some(q) = sd.iter().position(|s| !(s.is_finite() && *s > 0.0)) {
        return Err(EventHistoryError::Fit {
            reason: format!(
                "coefficient {q} has no finite positive scale to measure a refinement's shift in ({}); it is unidentified at the fitted mode",
                sd[q]
            ),
        });
    }
    Ok((covariance, sd))
}

/// A refinement's coefficient move ([`RefinementCheck`]): the largest
/// `|(V (g′ − g))_q| / sd_q`, in posterior standard deviations, with the
/// rounding band of computing it from the two gradients.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shift {
    pub value: f64,
    /// `γ_{p+3} · max_q Σ_r |V_qr| |g′_r − g_r| / sd_q`, first order in the
    /// unit roundoff: the subtraction, the `p`-term sum, the square root in
    /// `sd_q` and the quotient. The gradients' and the covariance's own
    /// rounding are not charged; no running bound is carried for either.
    pub band: f64,
}

/// The move a refined setting's exact gradient `refined` makes the fitted
/// mode take when it replaces the fitted setting's `current` at the same
/// coefficients ([`Shift`]). A move that is not finite is a typed failure,
/// never a shift a maximum silently skips.
pub(crate) fn refinement_shift(
    covariance: &Array2<f64>,
    sd: &[f64],
    current: &[f64],
    refined: &[f64],
) -> Result<Shift, EventHistoryError> {
    let p = current.len();
    if refined.len() != p || sd.len() != p || covariance.nrows() != p || covariance.ncols() != p {
        return Err(EventHistoryError::Fit {
            reason: format!(
                "certificate: the refined setting has {} coefficients, the fit {p} with {} posterior scales and a {}×{} covariance",
                refined.len(),
                sd.len(),
                covariance.nrows(),
                covariance.ncols()
            ),
        });
    }
    let discrepancy: Vec<f64> = refined
        .iter()
        .zip(current.iter())
        .map(|(refined, current)| refined - current)
        .collect();
    let growth = gam_math::roundoff::accumulation_growth(p + 3);
    let (mut value, mut band) = (0.0_f64, 0.0_f64);
    for (q, scale) in sd.iter().enumerate() {
        let (mut move_q, mut magnitude) = (0.0_f64, 0.0_f64);
        for (r, delta) in discrepancy.iter().enumerate() {
            move_q += covariance[[q, r]] * delta;
            magnitude += (covariance[[q, r]] * delta).abs();
        }
        let (shift_q, band_q) = (move_q.abs() / scale, growth * magnitude / scale);
        if !(shift_q.is_finite() && band_q.is_finite()) {
            return Err(EventHistoryError::NumericalFailure {
                reason: format!(
                    "certificate: coefficient {q} moves by {shift_q} posterior sd (rounding band {band_q}) under the refinement; the refined gradient is not finite"
                ),
            });
        }
        value = value.max(shift_q);
        band = band.max(band_q);
    }
    Ok(Shift { value, band })
}

/// A reference grid's certificate, an estimate from its first two refinement
/// steps at the fitted coefficients: `first`, this grid to the next, and
/// `second`, the next grid to the one after. A move is a norm of `V (g′ − g)`,
/// so the move to the limit grid is at most the sum of the steps, and were
/// every step to contract by `q` that sum would be the geometric tail
/// `d₁ + d₂/(1 − q)`, `q = d₂/d₁`. Each step is read at the edge of its
/// rounding band against the certificate: `d₁ + b₁`, `d₂ + b₂` and
/// `q = (d₂ + b₂)/(d₁ − b₁)`. The ratio is read from these two steps only, so
/// the tail is an estimate, not a bound on the move: later steps can contract
/// more slowly than the first two.
/// - `None` when the steps do not contract (`q ≥ 1`): the grid has no tail of
///   its own, and `select_reference_grid` charges it its step to the next
///   grid and reads that grid's tail.
/// - Two exact zeros are a grid the objective does not read, as at rank
///   zero: certified at zero.
/// - A first step within its rounding band leaves the ratio unresolved: a
///   typed refusal, not a certificate.
pub(crate) fn reference_tail(first: Shift, second: Shift) -> Result<Option<f64>, EventHistoryError> {
    if first.value == 0.0 && second.value == 0.0 {
        return Ok(Some(0.0));
    }
    let resolved = first.value - first.band;
    if !(resolved > 0.0) {
        return Err(EventHistoryError::NumericalFailure {
            reason: format!(
                "the reference grid's refinement moves the coefficients by {:.3e} posterior sd, within its rounding band {:.3e}, and the next refinement by {:.3e}: the steps' ratio is unresolved, so the grid has no certificate",
                first.value, first.band, second.value
            ),
        });
    }
    let ratio = (second.value + second.band) / resolved;
    if !(ratio < 1.0) {
        return Ok(None);
    }
    Ok(Some(first.value + first.band + (second.value + second.band) / (1.0 - ratio)))
}

/// The coarsest reference grid from `refinement` up whose certificate is
/// within `tolerance`, with that certificate and every step read on the way.
/// A move is a norm, so a grid moves to the limit by at most its steps to a
/// finer grid plus that grid's move: a grid is certified by its steps, each at
/// its band's edge, to the finest grid read, plus that grid's tail estimate
/// ([`reference_tail`]). A grid whose own steps do not contract is therefore
/// charged its step, not refitted. `step(level)` is the fixed-coefficient move
/// from grid `level` to grid `level + 1`, asked once per level, in order from
/// `refinement`: a finer tail is read only after every coarser one certified
/// no grid, so the selection reads no step past the one after the grid whose
/// tail certifies. Nothing here refits. The steps are errors the fitted
/// coefficients see, so the setting they pick is where selection is worth
/// repeating.
pub(crate) fn select_reference_grid(
    refinement: usize,
    tolerance: f64,
    mut step: impl FnMut(usize) -> Result<Shift, EventHistoryError>,
) -> Result<(usize, f64, Vec<Shift>), EventHistoryError> {
    let mut steps = vec![step(refinement)?, step(refinement + 1)?];
    let mut level = refinement;
    loop {
        let (first, second) = (steps[level - refinement], steps[level - refinement + 1]);
        if let Some(tail) = reference_tail(first, second)? {
            let (mut charged, mut certified) = (tail, None);
            for grid in (refinement..=level).rev() {
                if grid < level {
                    let own = steps[grid - refinement];
                    charged += own.value + own.band;
                }
                if !(charged <= tolerance) {
                    break;
                }
                certified = Some((grid, charged));
            }
            if let Some((grid, certificate)) = certified {
                return Ok((grid, certificate, steps));
            }
        }
        level += 1;
        steps.push(step(level + 1)?);
    }
}

/// The reference population's grid, its per-stratum designs, and where every
/// cohort node sits on that grid.
///
/// Uniform endpoints span the reference window. Every stratum shares these
/// times, with its own covariate profile and contiguous design rows. `widths`
/// are the marks' design widths, the columns each mark's reference design
/// materialises. The tables are admitted against the materialisation budget
/// before anything is built, and the grid only while its times still resolve
/// distinct steps.
fn reference_tables(
    cohort: &EventHistoryCohort,
    strata: &ReferenceStrata,
    frozen_specs: &[TermCollectionSpec],
    widths: &[usize],
    quadrature_order: usize,
    refinement: usize,
    nodes: &CohortNodes,
) -> Result<ReferenceTables, EventHistoryError> {
    strata.validate(cohort.subjects.len(), cohort.covariates.nrows())?;
    let entry = cohort
        .subjects
        .iter()
        .map(SubjectHistory::opens)
        .fold(f64::INFINITY, f64::min);
    let exit = cohort
        .subjects
        .iter()
        .map(|s| s.exit)
        .fold(f64::NEG_INFINITY, f64::max);
    if !(entry.is_finite() && exit.is_finite() && exit > entry) {
        return Err(EventHistoryError::InvalidInput {
            reason: format!(
                "the cohort spans no window to run a reference population over: ({entry}, {exit})"
            ),
        });
    }
    let intervals = reference_intervals(quadrature_order, refinement)?;
    // Each grid row holds its covariate profile and time, then every mark's
    // design row; the times and gaps are two more columns of the one stratum.
    let rows = strata.strata().checked_mul(intervals + 1);
    let columns = widths.iter().try_fold(cohort.covariates.ncols() + 3, |sum, width| sum.checked_add(*width));
    let bytes = rows.zip(columns).and_then(|(rows, columns)| rows.checked_mul(columns)?.checked_mul(size_of::<f64>()));
    let budget = gam_runtime::resource::MemoryGovernor::global().single_materialization_cap_bytes();
    if bytes.is_none_or(|bytes| bytes > budget) {
        return Err(EventHistoryError::NumericalFailure {
            reason: format!(
                "the reference grid at refinement {refinement} ({intervals} intervals over {} strata) needs {} bytes of tables, above this machine's {budget}-byte materialisation budget",
                strata.strata(),
                bytes.map_or_else(|| "more than a machine word of".to_string(), |bytes| bytes.to_string())
            ),
        });
    }
    let times: Vec<f64> = (0..=intervals).map(|n|
        if n == intervals { exit } else { entry + (exit - entry) * n as f64 / intervals as f64 }).collect();
    let grid = ReferenceGrid { gaps: times.windows(2).map(|w| w[1] - w[0]).collect(), times };
    if let Some(n) = grid.gaps.iter().position(|gap| !(*gap > 0.0)) {
        return Err(EventHistoryError::NumericalFailure {
            reason: format!(
                "the reference grid at refinement {refinement} ({intervals} intervals over ({entry}, {exit})) no longer resolves its steps: interval {n} is {}",
                grid.gaps[n]
            ),
        });
    }
    let profiles = cohort.covariates.select(ndarray::Axis(0), &strata.rows);
    let mut tables = ReferenceTables::new(grid, profiles, cohort.mark_kinds.clone(), frozen_specs)?;
    // Every cohort node's place on the reference grid: its subject's stratum,
    // the reference node below it and the weight of the one above.
    for (subject, &stratum) in nodes.subjects.iter().zip(&strata.subject) {
        let rows = s![subject.first_row..subject.first_row + subject.len(), nodes.time_column];
        for &time in nodes.node_data.slice(rows) {
            let (lower, weight) = tables.grid.locate(time)?;
            tables.node_stratum.push(stratum);
            tables.node_lower.push(lower);
            tables.node_weight.push(weight);
        }
    }
    Ok(tables)
}

/// What the memory of one family evaluation depends on beside its order.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EvaluationSize {
    /// The latent axes integrated over.
    pub axes: usize,
    /// The nodes of the longest subject.
    pub nodes: usize,
    pub marks: usize,
    /// The coefficients of every block together.
    pub width: usize,
    /// Whether a rate is among them.
    pub fitted_rate: bool,
    /// Whether a reference population centres the factors.
    pub reference: bool,
}

impl EvaluationSize {
    fn of(family: &EventHistoryFamily) -> Self {
        Self {
            axes: family.atoms,
            nodes: family.nodes.max_subject_nodes(),
            marks: family.marks(),
            width: family.total_width(),
            fitted_rate: family.held_rates.iter().any(Option::is_none),
            reference: family.reference.is_some(),
        }
    }

    /// The evaluation a rank decision over `family` reads: one more atom, with
    /// a loading per mark and a rate.
    pub(crate) fn grown(family: &EventHistoryFamily) -> Self {
        let size = Self::of(family);
        Self { axes: size.axes + 1, width: size.width + size.marks + 1, fitted_rate: true, ..size }
    }
}

/// Whether a fit at Gauss-Hermite `order` can be certified: its certificate
/// reads the next rung, `2·order − 1`, whose rule must exist and whose
/// evaluation must fit the memory budget ([`preflight`]).
pub(crate) fn certifiable(order: usize, size: EvaluationSize) -> bool {
    let next_order = 2 * order - 1;
    GaussHermite::new(next_order).is_ok() && preflight(next_order, size).is_ok()
}

/// The Gauss-Hermite order a decision the grid cannot resolve is raised to,
/// `2·order − 1`, when that rung is itself [`certifiable`]; `None` at the
/// ladder's top certifiable rung.
fn next_certifiable_order(order: usize, size: EvaluationSize) -> Option<usize> {
    let next_order = 2 * order - 1;
    certifiable(next_order, size).then_some(next_order)
}

/// The certified fit at ONE rank: the Gauss-Hermite order and the time mesh
/// are refined until no fitted coefficient moves by more than the
/// certificate's tolerance. `start` warm-starts every block from a fit one
/// rank down, with the new atom's loadings at the covariance score's
/// proposal. An unpinned ladder starts at mesh refinement `from_refinement`:
/// a model whose rank was decided at a mesh is never refitted on a coarser
/// one, where the integrals the decision needed resolved are not. Where the
/// first rung defines the objective `admitted` solved ([`Admitted::defines`]),
/// that rung reads it instead of solving the same objective again.
pub(crate) fn fit_at_rank(
    cohort: &EventHistoryCohort,
    spec: &EventHistorySpec,
    atoms: usize,
    start: Option<&RankStart>,
    pinned: Option<(usize, usize)>,
    admitted: Option<Admitted>,
    from_refinement: usize,
    reference_refinement: usize,
) -> Result<EventHistoryFit, EventHistoryError> {
    let marks = cohort.marks();
    if spec.covariates.len() != 1 && spec.covariates.len() != marks {
        return Err(EventHistoryError::InvalidInput {
            reason: format!(
                "expected one covariate term collection or one per mark ({marks}), got {}",
                spec.covariates.len()
            ),
        });
    }
    if !(spec.quadrature_tolerance.is_finite() && spec.quadrature_tolerance > 0.0) {
        return Err(EventHistoryError::InvalidInput {
            reason: "quadrature tolerance must be finite and positive".to_string(),
        });
    }
    let time_scale = cohort.time_scale();
    let mut options = spec.options.clone();
    options.compute_covariance = true;

    // The bases are built on the outcome-free design rows and frozen; every
    // mesh evaluates the frozen bases, so a refinement never changes what a
    // coefficient means.
    let rows = design_rows(cohort, spec.quadrature_order)?;
    let mut frozen_specs = Vec::with_capacity(marks);
    for d in 0..marks {
        let term_spec = if spec.covariates.len() == 1 {
            &spec.covariates[0]
        } else {
            &spec.covariates[d]
        };
        let design = build_term_collection_design(rows.view(), term_spec).map_err(|error| {
            EventHistoryError::Fit {
                reason: format!("design for mark {d}: {error}"),
            }
        })?;
        let frozen = freeze_term_collection_from_design(term_spec, &design).map_err(|error| {
            EventHistoryError::Fit {
                reason: format!("freezing mark {d} term collection: {error}"),
            }
        })?;
        frozen_specs.push(frozen);
    }
    let build = |order: usize, refinement: usize| -> Result<Built, EventHistoryError> {
        let nodes = Arc::new(expand_nodes(cohort, spec.quadrature_order, refinement)?);
        let mut designs = Vec::with_capacity(marks);
        let mut dense = Vec::with_capacity(marks);
        let mut specs = Vec::with_capacity(marks + 1);
        for d in 0..marks {
            let design = build_term_collection_design(nodes.node_data.view(), &frozen_specs[d])
                .map_err(|error| EventHistoryError::Fit {
                    reason: format!("design for mark {d} on the mesh: {error}"),
                })?;
            let dense_design = design
                .design
                .try_to_dense_arc("event-history mark design")
                .map_err(|error| EventHistoryError::Fit {
                    reason: error.to_string(),
                })?;
            let mut spec = mark_block_spec(&cohort.mark_names[d], &design);
            // The bases are frozen, so the incumbent's coefficients mean the
            // same thing here: start from them.
            if let Some(beta) = start.and_then(|s| s.mark_betas.get(d))
                && beta.len() == design.design.ncols()
            {
                spec.initial_beta = Some(beta.clone());
            }
            specs.push(spec);
            designs.push(design);
            dense.push(dense_design);
        }
        let reference = match &spec.reference {
            Some(strata) => Some(Arc::new(reference_tables(
                cohort,
                strata,
                &frozen_specs,
                &dense.iter().map(|design| design.ncols()).collect::<Vec<_>>(),
                spec.quadrature_order,
                reference_refinement,
                &nodes,
            )?)),
            None => None,
        };
        if atoms > 0 {
            let start = start.ok_or_else(|| EventHistoryError::InvalidInput {
                reason: "a latent block needs the start the evidence chose for it".to_string(),
            })?;
            specs.push(latent_block_spec(
                nodes.total_nodes,
                marks,
                atoms,
                start,
                rate_band(&nodes, time_scale)?,
            )?);
        }
        if !nodes.units.is_empty() {
            let start = start.and_then(|start| start.log_noise.as_ref());
            specs.push(noise_block_spec(nodes.total_nodes, nodes.units.len(), start)?);
        }
        let family = EventHistoryFamily::new(
            Arc::clone(&nodes),
            dense.clone(),
            atoms,
            order,
            time_scale,
            start.map_or_else(Vec::new, RankStart::held_rates),
            spec.quadrature_tolerance,
        )?;
        family.check_followed(&specs)?;
        let family = family.with_reference(reference).with_prior(&specs)
            .map_err(|reason| EventHistoryError::NumericalFailure { reason })?;
        preflight(order, EvaluationSize::of(&family))?;
        Ok(Built {
            nodes,
            family,
            designs,
            dense,
            specs,
        })
    };
    let warm = |built: &mut Built, fit: &UnifiedFitResult| {
        let mut cursor = 0usize;
        for (block, state) in built.specs.iter_mut().zip(fit.block_states.iter()) {
            block.initial_beta = Some(state.beta.clone());
            let count = block.initial_log_lambdas.len();
            if cursor + count <= fit.log_lambdas.len() {
                block.initial_log_lambdas =
                    fit.log_lambdas.slice(s![cursor..cursor + count]).to_owned();
            }
            cursor += count;
        }
    };
    // The largest shift of any fitted coefficient under a refinement, in
    // posterior standard deviations, without refitting: at the fitted
    // coefficients the current setting is stationary, so the refined
    // setting's penalised mode moves by `V (g' − g)` to first order, with
    // the two settings' exact gradients taken at the same coefficients and
    // `V` the posterior covariance the fit publishes (the inverse penalised
    // Hessian). One gradient per candidate, and no second optimisation whose
    // own convergence would have to be certified before the certificate
    // could be read.
    let check = |candidate: &Built,
                 fit: &UnifiedFitResult,
                 current_gradient: &[f64],
                 covariance: &Array2<f64>,
                 sd: &[f64]|
     -> Result<RefinementCheck, EventHistoryError> {
        let betas: Vec<Array1<f64>> = fit.block_states.iter().map(|s| s.beta.clone()).collect();
        let states = candidate.states(&betas);
        let refined_gradient = candidate
            .family
            .exact_gradient(&states)
            .map_err(|reason| typed_failure(&candidate.family, reason))?;
        let shift = refinement_shift(covariance, sd, current_gradient, &refined_gradient)?.value;
        let log_likelihood = candidate
            .family
            .log_likelihood(&states)
            .map_err(|reason| typed_failure(&candidate.family, reason))?;
        Ok(RefinementCheck {
            candidate: 0,
            coefficient_shift: shift,
            log_likelihood,
        })
    };

    let mesh_ceiling = cohort.mesh_refinement_ceiling();
    // A candidate the rank path is judging is fitted at the SETTING the
    // incumbent was certified at, not at its own: the two criteria are
    // compared, so they must be the same functional. Only the fit that is
    // returned runs the refinement ladder.
    let (mut order, mut refinement) = match pinned {
        Some((order, refinement)) => (order, refinement),
        None => (spec.gauss_hermite_order.max(3), from_refinement),
    };
    let mut built = build(order, refinement)?;
    let mut admitted = admitted.filter(|admitted| admitted.defines(&built, (order, refinement)));
    loop {
        let solved = match admitted.take() {
            Some(admitted) => Ok(admitted.fit),
            None => fit_custom_family(&built.family, &built.specs, &options),
        };
        let fit = match solved {
            Ok(fit) => fit,
            Err(error) => {
                // The engine carries the family's errors as text, so a
                // reference step the reference grid cannot take is read back
                // typed from the family, for `fit_event_history` to answer by
                // refining that grid.
                return Err(typed_failure(
                    &built.family,
                    format!(
                        "event-history LAML fit at Gauss-Hermite order {order}, mesh refinement {refinement}: {error}"
                    ),
                ));
            }
        };
        let (covariance, sd) = posterior_scale(&fit, built.family.total_width())?;
        let value = fit.log_likelihood;
        let current_gradient = built
            .family
            .exact_gradient(&fit.block_states)
            .map_err(|reason| typed_failure(&built.family, reason))?;
        let unchecked = |candidate| RefinementCheck { candidate, coefficient_shift: 0.0, log_likelihood: value };
        // Without a latent block there is no latent integral to certify.
        let next_order = 2 * order - 1;
        let gauss_hermite = if atoms == 0 || pinned.is_some() {
            unchecked(order)
        } else {
            let order_candidate = build(next_order, refinement)?;
            let mut gauss_hermite =
                check(&order_candidate, &fit, &current_gradient, &covariance, &sd)?;
            gauss_hermite.candidate = next_order;
            if gauss_hermite.coefficient_shift > spec.quadrature_tolerance {
                log::debug!(
                    "[event-history] Gauss-Hermite order {order} moves the coefficients by {:.3} posterior sd at order {next_order}; refitting",
                    gauss_hermite.coefficient_shift
                );
                order = next_order;
                built = order_candidate;
                warm(&mut built, &fit);
                continue;
            }
            gauss_hermite
        };
        let quadrature = |gauss_hermite, mesh| QuadratureCertificate {
            gauss_hermite_order: order,
            mesh_refinement: refinement,
            log_likelihood: value,
            gauss_hermite,
            mesh,
        };
        if pinned.is_some() {
            let quadrature = quadrature(gauss_hermite, unchecked(refinement));
            return assemble(cohort, spec, frozen_specs, built, fit, &covariance, quadrature);
        }
        let mesh_candidate = build(order, refinement + 1)?;
        let mut mesh = check(&mesh_candidate, &fit, &current_gradient, &covariance, &sd)?;
        mesh.candidate = refinement + 1;
        if mesh.coefficient_shift > spec.quadrature_tolerance {
            if refinement >= mesh_ceiling {
                return Err(EventHistoryError::NumericalFailure {
                    reason: format!(
                        "mesh refinement {refinement} still moves the fitted coefficients by {:.3} posterior sd at the next level, where every cell is already narrower than the shortest interval this cohort's own breakpoints distinguish; the fit is not resolved by refining time further",
                        mesh.coefficient_shift
                    ),
                });
            }
            log::debug!(
                "[event-history] mesh refinement {refinement} moves the coefficients by {:.3} posterior sd at refinement {}; refitting",
                mesh.coefficient_shift,
                refinement + 1
            );
            refinement += 1;
            built = mesh_candidate;
            warm(&mut built, &fit);
            continue;
        }
        let quadrature = quadrature(gauss_hermite, mesh);
        return assemble(cohort, spec, frozen_specs, built, fit, &covariance, quadrature);
    }
}

/// The latent objects a fit reports, read from the latent block's mode and
/// posterior covariance: the posterior-mean covariance and its eigenmodes
/// with their uncertainty, and the loadings in the canonical gauge.
struct LatentReport {
    covariance: Array2<f64>,
    atom_covariances: Vec<Array2<f64>>,
    eigenvalues: Array1<f64>,
    eigenvalue_sd: Array1<f64>,
    eigenvectors: Array2<f64>,
    effective_rank: f64,
    loadings: Array2<f64>,
    log_rates: Vec<f64>,
    rate_held: Vec<bool>,
    atom_log_lambdas: Vec<f64>,
}

fn latent_report(
    family: &EventHistoryFamily,
    latent: &Array1<f64>,
    posterior: &Array2<f64>,
    atom_log_lambdas: &[f64],
) -> Result<LatentReport, EventHistoryError> {
    let marks = family.marks();
    let atoms = family.atoms();
    let latent_offset = family.block_offsets()[marks];
    let mut loadings = Array2::<f64>::zeros((marks, atoms));
    for d in 0..marks {
        for k in 0..atoms {
            loadings[[d, k]] = latent[d * atoms + k];
        }
    }
    let log_rates: Vec<f64> = family.atom_rates(&latent.to_vec()).iter().map(|nu| nu.ln()).collect();
    let rate_held = family.rate_held();
    // E[a_k a_kᵀ | data] = â_k â_kᵀ + Cov(a_k): the mode plus the posterior
    // spread of the loadings, which is what the posterior mean of a quadratic
    // form carries. The rates' uncertainty does not enter `C(0)`.
    let atom_covariances: Vec<Array2<f64>> = (0..atoms)
        .map(|k| {
            let mut share = Array2::<f64>::zeros((marks, marks));
            for d in 0..marks {
                for e in 0..marks {
                    let qd = latent_offset + d * atoms + k;
                    let qe = latent_offset + e * atoms + k;
                    share[[d, e]] = loadings[[d, k]] * loadings[[e, k]] + posterior[[qd, qe]];
                }
            }
            0.5 * (&share + &share.t())
        })
        .collect();
    let mut covariance = Array2::<f64>::zeros((marks, marks));
    for share in &atom_covariances {
        covariance += share;
    }
    // A sum of `(S + Sᵀ)/2` shares, entrywise: mirrored.
    let (eigenvalues, eigenvectors) = super::covariance::eigenmodes(
        &covariance,
        gam_linalg::roundoff::SymmetricAssembly::Mirrored,
    )?;
    // First-order eigenvalue perturbation: `∂(v_jᵀ A Aᵀ v_j) / ∂a_{dk} =
    // 2 (v_j)_d (v_jᵀ a_k)`, propagated through the posterior covariance of
    // the loadings.
    let width = marks * atoms;
    let mut eigenvalue_sd = Array1::<f64>::zeros(marks);
    for j in 0..marks {
        let vj = eigenvectors.column(j);
        let mut gradient = vec![0.0; width];
        for k in 0..atoms {
            let projection: f64 = (0..marks).map(|d| vj[d] * loadings[[d, k]]).sum();
            for d in 0..marks {
                gradient[d * atoms + k] = 2.0 * vj[d] * projection;
            }
        }
        let mut variance = 0.0;
        for p in 0..width {
            for q in 0..width {
                variance +=
                    gradient[p] * posterior[[latent_offset + p, latent_offset + q]] * gradient[q];
            }
        }
        eigenvalue_sd[j] = variance.max(0.0).sqrt();
    }
    let effective_rank = super::covariance::effective_rank(&covariance);
    // Canonical gauge: atoms ordered by rate, slowest first, and every column
    // signed so its largest entry is positive. The likelihood is invariant
    // under both, so the report picks one representative of each orbit.
    let mut order: Vec<usize> = (0..atoms).collect();
    order.sort_by(|&a, &b| log_rates[a].total_cmp(&log_rates[b]));
    let mut gauged = Array2::<f64>::zeros((marks, atoms));
    let mut gauged_rates = Vec::with_capacity(atoms);
    let mut gauged_held = Vec::with_capacity(atoms);
    let mut gauged_lambdas = Vec::with_capacity(atoms);
    let mut gauged_shares = Vec::with_capacity(atoms);
    for (slot, &k) in order.iter().enumerate() {
        let column = loadings.column(k);
        let largest = column
            .iter()
            .copied()
            .fold(0.0_f64, |acc, a| if a.abs() > acc.abs() { a } else { acc });
        let sign = if largest < 0.0 { -1.0 } else { 1.0 };
        for d in 0..marks {
            gauged[[d, slot]] = sign * column[d];
        }
        gauged_rates.push(log_rates[k]);
        gauged_held.push(rate_held[k]);
        gauged_lambdas.push(atom_log_lambdas[k]);
        gauged_shares.push(atom_covariances[k].clone());
    }
    Ok(LatentReport {
        covariance,
        atom_covariances: gauged_shares,
        eigenvalues,
        eigenvalue_sd,
        eigenvectors,
        effective_rank,
        loadings: gauged,
        log_rates: gauged_rates,
        rate_held: gauged_held,
        atom_log_lambdas: gauged_lambdas,
    })
}

fn assemble(
    cohort: &EventHistoryCohort,
    spec: &EventHistorySpec,
    frozen_specs: Vec<TermCollectionSpec>,
    built: Built,
    fit: UnifiedFitResult,
    covariance: &Array2<f64>,
    quadrature: QuadratureCertificate,
) -> Result<EventHistoryFit, EventHistoryError> {
    let atoms = built.family.atoms();
    let time_scale = built.family.time_scale();
    let marks = cohort.marks();
    let empty = Array1::<f64>::zeros(0);
    let latent: &Array1<f64> = if atoms > 0 {
        &fit.block_states[marks].beta
    } else {
        &empty
    };
    // The fit's log strengths are laid out physically, one per penalty in
    // block order, the latent block's fixed priors last.
    let n_lambda = fit.log_lambdas.len();
    let atom_log_lambdas: Vec<f64> = fit
        .log_lambdas
        .iter()
        .skip(n_lambda.saturating_sub(atoms))
        .copied()
        .collect();
    let report = latent_report(&built.family, latent, covariance, &atom_log_lambdas)?;
    let rates: Vec<f64> = report
        .log_rates
        .iter()
        .map(|r| r.exp() / time_scale)
        .collect();
    let Built {
        nodes,
        family,
        designs,
        ..
    } = built;
    let centring = if family.reference.is_some() {
        Some(family.refresh_normaliser(&fit.block_states)?)
    } else { None };
    Ok(EventHistoryFit {
        nodes,
        family,
        fit,
        mark_kinds: cohort.mark_kinds.clone(),
        frozen_specs,
        designs,
        covariance: report.covariance,
        atom_covariances: report.atom_covariances,
        eigenvalues: report.eigenvalues,
        eigenvalue_sd: report.eigenvalue_sd,
        eigenvectors: report.eigenvectors,
        effective_rank: report.effective_rank,
        loadings: report.loadings,
        log_rates: report.log_rates,
        rates,
        rate_held: report.rate_held,
        atom_log_lambdas: report.atom_log_lambdas,
        time_scale,
        quadrature_order: spec.quadrature_order,
        mesh_refinement: quadrature.mesh_refinement,
        quadrature,
        rank_path: Vec::new(),
        reference_refinements: Vec::new(),
        centring,
        reference_certificate: None,
        inference_notes: spec.inference_notes.clone(),
    })
}

/// The model one atom up at `fit`'s coefficients: a zero new loading, every
/// rate fixed, on the given nodes with the marks' designs, block states and
/// reference tables there.
fn added_atom_probe(
    fit: &EventHistoryFit,
    log_rate: f64,
    nodes: Arc<CohortNodes>,
    designs: Vec<Arc<Array2<f64>>>,
    mut states: Vec<ParameterBlockState>,
    reference: Option<Arc<ReferenceTables>>,
) -> Result<(EventHistoryFamily, Vec<ParameterBlockState>), EventHistoryError> {
    let marks = fit.marks();
    let atoms = fit.rank() + 1;
    let order = fit.family.gh.order;
    let rates = fit.log_rates.iter().chain([&log_rate]).map(|rate| Some(rate.exp())).collect();
    let mut loadings = Array1::zeros(marks * atoms);
    for d in 0..marks {
        for k in 0..fit.rank() {
            loadings[d * atoms + k] = fit.loadings[[d, k]];
        }
    }
    for beta in std::iter::once(loadings).chain(fit.log_noise().cloned()) {
        states.push(ParameterBlockState { beta, eta: Array1::zeros(nodes.total_nodes) });
    }
    let probe = EventHistoryFamily::new(
        nodes, designs, atoms, order, fit.time_scale, rates, fit.family.quadrature_tolerance,
    )?
    .with_reference(reference);
    preflight(order, EvaluationSize::of(&probe))?;
    Ok((probe, states))
}

/// [`added_atom_probe`] on the time mesh at `refinement`: the frozen bases and
/// the reference tables on that mesh's nodes, so an integral the rank decision
/// reads can be read one mesh rung up at the same coefficients.
fn added_atom_probe_on_mesh(
    fit: &EventHistoryFit,
    cohort: &EventHistoryCohort,
    spec: &EventHistorySpec,
    refinement: usize,
    log_rate: f64,
    reference_refinement: usize,
) -> Result<(EventHistoryFamily, Vec<ParameterBlockState>), EventHistoryError> {
    let nodes = Arc::new(expand_nodes(cohort, spec.quadrature_order, refinement)?);
    let mut dense = Vec::with_capacity(fit.marks());
    let mut states = Vec::with_capacity(fit.marks() + 1);
    for (d, frozen) in fit.frozen_specs.iter().enumerate() {
        let failed = |error: String| EventHistoryError::Fit {
            reason: format!("design for mark {d} on mesh refinement {refinement}: {error}"),
        };
        let design = build_term_collection_design(nodes.node_data.view(), frozen)
            .map_err(|error| failed(error.to_string()))?;
        let matrix = design
            .design
            .try_to_dense_arc("event-history mark design")
            .map_err(|error| failed(error.to_string()))?;
        let beta = fit.mark_coefficients(d).clone();
        let eta = matrix.dot(&beta) + &design.affine_offset;
        states.push(ParameterBlockState { beta, eta });
        dense.push(matrix);
    }
    let widths: Vec<usize> = dense.iter().map(|design| design.ncols()).collect();
    let reference = spec.reference.as_ref().map(|strata| reference_tables(
        cohort, strata, &fit.frozen_specs, &widths, spec.quadrature_order, reference_refinement, &nodes,
    )).transpose()?.map(Arc::new);
    added_atom_probe(fit, log_rate, nodes, dense, states, reference)
}

/// The log-likelihood's curvature over the added atom's loadings, one per mark.
fn loading_curvature(probe: &EventHistoryFamily, states: &[ParameterBlockState]) -> Result<Array2<f64>, EventHistoryError> {
    let marks = probe.marks();
    let beta: Vec<f64> = states.iter().flat_map(|s| s.beta.iter().copied()).collect();
    let (_, hessian, _) = probe.louis_joint(states, &beta)?;
    if hessian.iter().any(|x| !x.is_finite()) {
        return Err(EventHistoryError::NumericalFailure {
            reason: format!(
                "added-factor curvature is not finite at Gauss-Hermite order {} over {} nodes",
                probe.gh.order, probe.nodes.total_nodes
            ),
        });
    }
    let slot = |d: usize| probe.block_offsets()[marks] + d * probe.atoms + probe.atoms - 1;
    Ok(Array2::from_shape_fn((marks, marks), |(d, e)| hessian[slot(d) * probe.total_width() + slot(e)]))
}

/// How far a rung's worth of added-factor curvature error moves the loadings
/// a proposal publishes, in posterior standard deviations: the unit
/// `EventHistorySpec::quadrature_tolerance` is denominated in.
///
/// The proposal starts the new atom at `a = s·v₀`, with `v₀` the top
/// eigenvector of the curvature and `s` the empirical-Bayes mode along it.
/// Under the selected prior precision, each direction `v_j`'s sampled profile
/// gives the posterior spread `σ_j` of the loading along `v_j` about its mode
/// ([`DirectionProfile::mode_spread`]).
/// - The next rung rotates `v₀` to `v₀′` (sign-aligned), moving the start by
///   `s·(v₀′ − v₀)`. Its component along `v_j` is `s·|⟨v_j, v₀′ − v₀⟩| / σ_j`
///   posterior sd.
/// - The next rung moves the top eigenvalue by `Δμ`, which adds `½Δμ·t²` to the
///   log integrand along `v₀`. That integrand's curvature at its mode is
///   `−1/σ₀²`, so to first order the mode moves by `Δμ·s·σ₀²`: `|Δμ|·s·σ₀`
///   posterior sd.
///
/// The shift is the largest of these. A refused proposal publishes no loading
/// (`s = 0`) and moves nothing. A spread that is not finite and positive cannot
/// price anything, so the shift is then unbounded.
fn proposal_start_shift(
    coarse: (&Array1<f64>, &Array2<f64>),
    refined: (&Array1<f64>, &Array2<f64>),
    mode_scale: f64,
    spreads: &[f64],
) -> f64 {
    let (coarse_values, coarse_vectors) = coarse;
    let (refined_values, refined_vectors) = refined;
    if spreads.len() != coarse_vectors.ncols() || spreads.iter().any(|s| !(s.is_finite() && *s > 0.0)) {
        return f64::INFINITY;
    }
    let top = coarse_vectors.column(0);
    let mut rotated = refined_vectors.column(0).to_owned();
    if top.dot(&rotated) < 0.0 {
        rotated.mapv_inplace(|x| -x);
    }
    let delta = &rotated - &top;
    let mut shift = (refined_values[0] - coarse_values[0]).abs() * mode_scale * spreads[0];
    for (j, spread) in spreads.iter().enumerate() {
        shift = shift.max(mode_scale * coarse_vectors.column(j).dot(&delta).abs() / spread);
    }
    shift
}

/// What the incumbent's setting makes of a proposed atom.
pub(crate) enum Proposal {
    /// The atom with its direction, prior and start loading.
    Resolved(NewAtom),
    /// An integral the proposal reads is not resolved at this setting, for
    /// the stated reason; the rung is the ladder that resolves it.
    Unresolved(DecisionIntegral, Rung, String),
    /// The evidence for the atom rises for ever as its prior widens, for the stated reason. No
    /// rung changes that.
    Unbounded(String),
}

/// An atom at one rate with the profiles of its loadings.
struct ProfiledAtom {
    /// Its eigenvalue and direction are those of the added-factor curvature.
    atom: NewAtom,
    probe: ProfileSampler,
    values: Array1<f64>,
    vectors: Array2<f64>,
    profiles: Vec<DirectionProfile>,
    refined: RidgeProfile,
    /// The limit the evidence rises to for ever as the prior widens, where it does.
    limit: Option<f64>,
}

impl ProfiledAtom {
    /// The most evidence a prior of the loadings buys this atom, in nats.
    fn evidence(&self) -> f64 {
        self.limit.unwrap_or(self.refined.gain)
    }

    /// Whether the evidence takes this atom over `other`. One that it accepts goes before one that
    /// it refuses.
    fn outdoes(&self, other: &Self) -> bool {
        (self.refined.accepted, self.evidence()) > (other.refined.accepted, other.evidence())
    }
}

/// The eigenvalues and eigenvectors of the [`loading_curvature`].
fn curvature_modes(
    family: &EventHistoryFamily,
    states: &[ParameterBlockState],
) -> Result<(Array1<f64>, Array2<f64>), EventHistoryError> {
    // The Louis sweep writes each mirrored pair from one number.
    let mirrored = gam_linalg::roundoff::SymmetricAssembly::Mirrored;
    super::covariance::eigenmodes(&loading_curvature(family, states)?, mirrored)
}

/// The prior of the loadings that the product of `profiles` selects, and its evidence.
fn profile_evidence(profiles: &[DirectionProfile], resolution: f64) -> Result<RidgeProfile, EventHistoryError> {
    let sampled: Vec<_> = profiles.iter().cloned().map(DirectionEvidence::Sampled).collect();
    empirical_bayes_ridge(&sampled, resolution)
}

/// Sample `atom`'s loadings along the eigenvectors of the added-factor curvature, and find the
/// prior that its likelihood there selects. A sample that this setting can't integrate leaves the
/// proposal unresolved.
fn profile_atom(fit: &EventHistoryFit, mut atom: NewAtom) -> Result<Result<ProfiledAtom, Proposal>, EventHistoryError> {
    let marks = fit.marks();
    let rank = fit.rank();
    let order = fit.family.gh.order;
    let probe = ProfileSampler::new(fit, atom.log_rate, order)?;
    let (values, vectors) = curvature_modes(&probe.family, &probe.states)?;
    log::debug!(
        "[event-history] rank {rank} → {}: added-factor curvature {values:.4e} at Gauss-Hermite order {order}",
        rank + 1
    );
    atom.eigenvalue = values[0];
    atom.direction = vectors.column(0).to_vec();
    // The product of directional profiles proposes the prior, and each profile
    // must resolve its tail under the prior that product selects: every
    // direction is sampled until its tail is resolved under its own Laplace
    // scale, and one whose tail at the selected `λ̂` is shallower than
    // `resolved_profile_depth` is sampled further under `λ̂`. The residual
    // statistic supplies a proposal rate only, so every direction is sampled,
    // even when the residual proxy refused it. Final acceptance uses the jointly
    // fitted criterion.
    let mut profiles = Vec::with_capacity(marks);
    for d in 0..marks {
        let scale = (atom.ridge.mode_scale.powi(2) + 1.0 / (1.0 + values[d].abs())).sqrt();
        let mut profile = DirectionProfile::at_origin();
        if let Err(error) = probe.extend(&mut profile, vectors.column(d), scale / 4.0, 1.0 / (scale * scale)) {
            return unresolved_sample(error).map(Err);
        }
        profiles.push(profile);
    }
    let resolution = fit.family.criterion_resolution();
    // Which directions' likelihood was level, to what the cohort can tell, from one resolved tail
    // to the next.
    let mut level = vec![false; marks];
    let (refined, limit) = loop {
        let refined = profile_evidence(&profiles, resolution)?;
        let lambda = refined.log_lambda.exp();
        let unresolved: Vec<usize> = (0..marks)
            .filter(|&d| lambda.is_finite() && profiles[d].tail_depth(lambda) < resolved_profile_depth())
            .collect();
        if unresolved.is_empty() {
            break (refined, None);
        }
        // Given what is known at entry, the likelihood can rise with the loadings to a finite
        // limit: each person's rate is then read off their own history. Once every direction is
        // level, a wider prior only moves mass off the smaller loadings, so where the evidence is
        // still under the limit it rises towards it for ever, and no finite prior is best.
        let limit: f64 = profiles.iter().map(DirectionProfile::end).sum();
        if level.iter().all(|&level| level) && refined.gain < limit {
            break (refined, Some(limit));
        }
        for d in unresolved {
            let before = profiles[d].end();
            if let Err(error) = probe.extend(&mut profiles[d], vectors.column(d), 0.0, lambda) {
                return unresolved_sample(error).map(Err);
            }
            level[d] = (profiles[d].end() - before).abs() <= resolution;
        }
    };
    Ok(Ok(ProfiledAtom { atom, probe, values, vectors, profiles, refined, limit }))
}

/// The atom with the most evidence among `proposed`, slower ones and a static one.
///
/// Given a known history, the information of the statistic behind a proposal holds the square of
/// what each person's own scores pull. A factor that lasts makes those far larger than chance
/// does, so the statistic passes over it for a faster one: the rate it proposes can be too fast,
/// not too slow. The rate is therefore halved for as long as that raises the evidence.
///
/// The evidence has one peak along that path, which can end in a static factor. Where it does, each
/// halving gains about half of what the one before did, for ever. A static factor is cheap to
/// profile, so it is read first: the path also ends once the static factor's evidence is not
/// under the line through the last two rates, for two halvings running. One can mislead while the
/// rate is still so fast that the evidence has levelled off.
///
/// Where the evidence refuses the proposed atom and a static one, no other is looked for. An atom
/// that can't be profiled at this setting ends the path: the proposed one was, so it stands.
fn slower_atom(
    fit: &EventHistoryFit,
    proposal: &NewAtom,
    proposed: ProfiledAtom,
) -> Result<ProfiledAtom, EventHistoryError> {
    let rank = fit.rank();
    let profile = |log_rate: f64| -> Result<Option<ProfiledAtom>, EventHistoryError> {
        let atom = NewAtom {
            log_rate,
            at_lower_limit: log_rate == f64::NEG_INFINITY,
            at_upper_limit: false,
            ..proposal.clone()
        };
        let profiled = match profile_atom(fit, atom) {
            Ok(Ok(profiled)) => Some(profiled),
            Ok(Err(_)) | Err(EventHistoryError::NumericalFailure { .. }) => None,
            Err(error) => return Err(error),
        };
        log::debug!(
            "[event-history] rank {rank} → {}: evidence {:?} nats at log-rate {log_rate:.3}",
            rank + 1,
            profiled.as_ref().map(ProfiledAtom::evidence)
        );
        Ok(profiled)
    };
    let lasting = profile(f64::NEG_INFINITY)?;
    let slowest = fit.family.rate_band().0.ln();
    let mut best = proposed;
    if !best.refined.accepted && !lasting.as_ref().is_some_and(|lasting| lasting.refined.accepted) {
        return Ok(best);
    }
    let mut over_the_line = false;
    loop {
        let halved = best.atom.log_rate - std::f64::consts::LN_2;
        if !(halved > slowest) {
            break;
        }
        let Some(slower) = profile(halved)? else { break };
        if !slower.outdoes(&best) {
            break;
        }
        // The line through two rates, one half the other, rises from the slower to a rate of zero
        // by as much as it rose from the faster to the slower.
        let rise = slower.evidence() - best.evidence();
        let over = lasting.as_ref().is_some_and(|lasting| lasting.evidence() - slower.evidence() >= rise);
        best = slower;
        if over && over_the_line {
            break;
        }
        over_the_line = over;
    }
    Ok(match lasting {
        Some(lasting) if !best.outdoes(&lasting) => lasting,
        _ => best,
    })
}

/// The atom `best_new_atom` proposes, completed at the incumbent's setting: its
/// direction from the added-factor curvature, its prior from the directional
/// profiles, and its start loading.
///
/// Where something is known of anybody at entry, a slower atom with more evidence takes its place
/// ([`slower_atom`]).
///
/// The start seeds the joint fit, whose own certificate resolves its
/// coefficients, so what this has to resolve is whether the evidence takes the
/// atom. It is unresolved when no Gauss-Hermite rung remains to check that, or
/// when the next rung's log-likelihood at the loading the decision turns on would
/// change it. Two orders can also agree on the verdict while the likelihood of one
/// of them means nothing, so where the atom is accepted neither the next order nor
/// a mesh rung of curvature error ([`proposal_start_shift`]) may move the start by
/// more than `tolerance` posterior sd: on a mesh too coarse for the atom's rate
/// the joint fit has no interior mode to find (#2627).
pub(crate) fn propose_atom(
    fit: &EventHistoryFit,
    cohort: &EventHistoryCohort,
    spec: &EventHistorySpec,
    proposal: NewAtom,
    tolerance: f64,
    reference_refinement: usize,
) -> Result<Proposal, EventHistoryError> {
    let rank = fit.rank();
    let order = fit.family.gh.order;
    if !certifiable(order, EvaluationSize::grown(&fit.family)) {
        return Ok(Proposal::Unresolved(
            DecisionIntegral::DirectionalProfile,
            Rung::GaussHermite,
            format!("no Gauss-Hermite rung above order {order} checks the added factor's likelihood"),
        ));
    }
    let known = fit.nodes.subjects.iter().any(|subject| subject.known.is_some());
    let slower = (known && !proposal.at_lower_limit).then(|| proposal.clone());
    let mut chosen = match profile_atom(fit, proposal)? {
        Ok(profiled) => profiled,
        Err(unresolved) => return Ok(unresolved),
    };
    if let Some(proposal) = slower {
        chosen = slower_atom(fit, &proposal, chosen)?;
    }
    let ProfiledAtom { mut atom, probe, values, vectors, profiles, refined, limit } = chosen;
    let resolution = fit.family.criterion_resolution();
    if let Some(limit) = limit {
        let next_order = 2 * order - 1;
        let next_probe = ProfileSampler::new(fit, atom.log_rate, next_order)?;
        let mut next_limit = 0.0;
        for (d, profile) in profiles.iter().enumerate() {
            match next_probe.gain(vectors.column(d), profile.points[profile.points.len() - 1]) {
                Ok((value, _)) => next_limit += value,
                Err(error) => return unresolved_sample(error),
            }
        }
        if (next_limit - limit).abs() > resolution {
            return Ok(Proposal::Unresolved(
                DecisionIntegral::DirectionalProfile,
                Rung::GaussHermite,
                format!(
                    "Gauss-Hermite order {next_order} moves the likelihood's limit in the added factor's loadings by {:.3e} nats",
                    next_limit - limit
                ),
            ));
        }
        return Ok(Proposal::Unbounded(format!(
            "the likelihood rises with the added factor's loadings to a limit {limit:.3} nats above the current rank, so no finite prior of them is best: the people followed don't bound how much they differ, as where everybody with an event after entry had one in their known history"
        )));
    }
    let lambda = refined.log_lambda.exp();
    // A profile is a likelihood integral, and far from zero loading it reads
    // posteriors the curvature at zero never saw. The next rung is read at the
    // one loading the decision turns on: the mode under the selected prior where
    // the evidence takes the atom, and the likelihood's own maximiser along the
    // top direction where it does not. An atom whose likelihood only falls away
    // from zero has no such loading.
    let turning = if refined.accepted { refined.mode_scale } else { profiles[0].peak() };
    let spreads: Vec<f64> = if refined.accepted {
        profiles.iter().map(|profile| profile.mode_spread(lambda)).collect()
    } else {
        Vec::new()
    };
    if turning > 0.0 {
        let next_order = 2 * order - 1;
        let next_probe = ProfileSampler::new(fit, atom.log_rate, next_order)?;
        let read = |probe: &ProfileSampler| probe.gain(vectors.column(0), turning);
        let ((value, slope), (next_value, next_slope)) =
            match read(&probe).and_then(|here| Ok((here, read(&next_probe)?))) {
                Ok(gains) => gains,
                Err(error) => return unresolved_sample(error),
            };
        let mut corrected = profiles.clone();
        corrected[0] = profiles[0].corrected(turning, next_value - value, next_slope - slope);
        let next = profile_evidence(&corrected, resolution)?;
        log::debug!(
            "[event-history] rank {rank} → {}: {} samples along the directions; Gauss-Hermite order {next_order} moves the log-likelihood by {:.3e} nats at loading {turning:.4}, the evidence from {:.3} to {:.3} nats and the start from {:.4} to {:.4}",
            rank + 1,
            profiles.iter().map(|profile| profile.points.len() - 1).sum::<usize>(),
            next_value - value,
            refined.gain,
            next.gain,
            refined.mode_scale,
            next.mode_scale
        );
        if refined.accepted != next.accepted {
            return Ok(Proposal::Unresolved(
                DecisionIntegral::DirectionalProfile,
                Rung::GaussHermite,
                format!(
                    "the added factor's likelihood at Gauss-Hermite orders {order} and {next_order} decides the atom differently: evidence {:.3e} against {:.3e} nats, accepted {} against {}",
                    refined.gain, next.gain, refined.accepted, next.accepted
                ),
            ));
        }
        // To first order a slope error `Δg′` moves the mode by `Δg′·σ²`. A
        // profile without a finite spread along some direction is not resolved
        // at this order whatever the slope.
        let order_shift = match spreads.first() {
            None => 0.0,
            Some(_) if spreads.iter().any(|spread| !(*spread > 0.0 && spread.is_finite())) => f64::INFINITY,
            Some(spread) => (next_slope - slope).abs() * spread,
        };
        if !(order_shift <= tolerance) {
            return Ok(Proposal::Unresolved(
                DecisionIntegral::DirectionalProfile,
                Rung::GaussHermite,
                format!(
                    "Gauss-Hermite order {next_order} moves the proposed start by {order_shift:.3e} posterior sd and the log-likelihood there by {:.3e} nats, above the tolerance {tolerance} sd",
                    next_value - value
                ),
            ));
        }
    }
    if refined.accepted && lambda.is_finite() {
        // The node quadrature of the latent path is part of the same integral,
        // so the curvature is also read one mesh rung up, at the same
        // coefficients and order, and priced the same way (#2627). Where no
        // mesh rung remains the decision cannot be checked at this setting.
        let refinement = fit.quadrature.mesh_refinement;
        let next_refinement = refinement + 1;
        if next_refinement > cohort.mesh_refinement_ceiling() {
            return Ok(Proposal::Unresolved(
                DecisionIntegral::AddedFactorCurvature,
                Rung::Mesh,
                format!("no mesh rung above refinement {refinement} checks the added-factor curvature"),
            ));
        }
        let (mesh_probe, states) = added_atom_probe_on_mesh(
            fit,
            cohort,
            spec,
            next_refinement,
            atom.log_rate,
            reference_refinement,
        )?;
        let (mesh_values, mesh_vectors) = curvature_modes(&mesh_probe, &states)?;
        let mesh_shift = proposal_start_shift(
            (&values, &vectors),
            (&mesh_values, &mesh_vectors),
            refined.mode_scale,
            &spreads,
        );
        log::debug!(
            "[event-history] rank {rank} → {}: a mesh rung of curvature error (refinement {refinement} → {next_refinement}) moves the proposed start by {mesh_shift:.3e} posterior sd",
            rank + 1
        );
        if !(mesh_shift <= tolerance) {
            return Ok(Proposal::Unresolved(
                DecisionIntegral::AddedFactorCurvature,
                Rung::Mesh,
                format!(
                    "the added-factor curvature between mesh refinements {refinement} and {next_refinement} moves the proposed start by {mesh_shift:.3e} posterior sd, above the tolerance {tolerance}"
                ),
            ));
        }
    }
    log::debug!(
        "[event-history] rank {rank} → {}: sampled profile proposal: prior log-precision {:.3} → {:.3}, evidence {:.3} → {:.3} nats, mode scale {:.4} → {:.4}",
        rank + 1,
        atom.ridge.log_lambda,
        refined.log_lambda,
        atom.ridge.gain,
        refined.gain,
        atom.ridge.mode_scale,
        refined.mode_scale
    );
    atom.loading = atom
        .direction
        .iter()
        .map(|x| refined.mode_scale * x)
        .collect();
    atom.ridge = refined;
    Ok(Proposal::Resolved(atom))
}

/// A profile sample the filter cannot integrate at this order is read at the next one. Any other
/// failure is no matter of the order.
fn unresolved_sample(error: EventHistoryError) -> Result<Proposal, EventHistoryError> {
    match error {
        EventHistoryError::NumericalFailure { reason } => {
            Ok(Proposal::Unresolved(DecisionIntegral::DirectionalProfile, Rung::GaussHermite, reason))
        }
        error => Err(error),
    }
}

/// How far under its penalised peak a sampled profile's tail must reach before
/// the evidence search that consumes it can see nothing more:
/// `empirical_bayes_ridge` resolves the log evidence to `√ε`, so a tail more
/// than `½ ln(1/ε)` nats under the peak moves nothing it can resolve.
fn resolved_profile_depth() -> f64 {
    -0.5 * f64::EPSILON.ln()
}

/// The model one factor up at one Gauss-Hermite order, whose log-likelihood is
/// sampled along directions of the new factor's loadings with every other
/// coefficient at the incumbent's.
struct ProfileSampler {
    family: EventHistoryFamily,
    /// The coefficients with the new loadings at zero.
    states: Vec<ParameterBlockState>,
    /// The log-likelihood there: the incumbent's, at this order.
    base: f64,
}

impl ProfileSampler {
    fn new(fit: &EventHistoryFit, log_rate: f64, order: usize) -> Result<Self, EventHistoryError> {
        let gh = Arc::new(GaussHermite::new(order)?);
        let (mut family, states) = added_atom_probe(
            fit,
            log_rate,
            Arc::clone(&fit.nodes),
            fit.family.designs.clone(),
            fit.fit.block_states[..fit.marks()].to_vec(),
            fit.family.reference.clone(),
        )?;
        family.gh = Arc::clone(&gh);
        let mut incumbent = fit.family.clone();
        incumbent.gh = gh;
        let base = incumbent
            .log_likelihood(&fit.fit.block_states)
            .map_err(|reason| typed_failure(&incumbent, reason))?;
        Ok(Self { family, states, base })
    }

    /// The log-likelihood at loadings `t·direction`, less that at zero, and its
    /// derivative in `t`.
    fn gain(&self, direction: ArrayView1<'_, f64>, t: f64) -> Result<(f64, f64), EventHistoryError> {
        let (marks, atoms) = (self.family.marks(), self.family.atoms());
        let latent_offset = self.family.block_offsets()[marks];
        let mut tangent = Array1::<f64>::zeros(self.family.total_width());
        let mut states = self.states.clone();
        for d in 0..marks {
            let loading = d * atoms + atoms - 1;
            tangent[latent_offset + loading] = direction[d];
            states[marks].beta[loading] = t * direction[d];
        }
        let (value, slope) = self.family.directional_log_likelihood(&states, &tangent)?;
        if !(value.is_finite() && slope.is_finite()) {
            return Err(EventHistoryError::NumericalFailure {
                reason: format!(
                    "the log-likelihood along the proposed direction is not finite at t = {t:.3e}, Gauss-Hermite order {}: value {value}, slope {slope}",
                    self.family.gh.order
                ),
            });
        }
        Ok((value - self.base, slope))
    }

    /// Sample `profile` along `direction` from where it ends (from zero by
    /// `first_step`), until under the prior precision `prior` its tail is
    /// [`resolved_profile_depth`] under its peak.
    ///
    /// Between samples the profile is a Hermite cubic, off by `g⁗h⁴/384` across a
    /// step `h`. After a step `p` the last cubic misses the next sample, `h` further
    /// on, by `m = g⁗(h + p)²h²/24`, so across `2h` the error is `m (h/(h + p))²`. The
    /// step doubles, up to four times the first, where that error times the integrand's
    /// fall from its peak moves the log evidence by less than a shift of the fit's
    /// tolerance in posterior sd does, and halves where the last one was too long.
    ///
    /// Every sample must be evaluated successfully; a failed tail is an
    /// unresolved proposal, never an invented continuation.
    fn extend(
        &self,
        profile: &mut DirectionProfile,
        direction: ArrayView1<'_, f64>,
        first_step: f64,
        prior: f64,
    ) -> Result<(), EventHistoryError> {
        let mut step = match profile.points[..] {
            [.., before, last] => last - before,
            _ => first_step,
        };
        let shortest = profile.points.get(1).copied().unwrap_or(first_step);
        let mut longest = 4.0 * shortest;
        let negligible = 0.5 * self.family.quadrature_tolerance().powi(2);
        loop {
            let samples = profile.points.len();
            let last = profile.points[samples - 1];
            let t = last + step;
            let (value, slope) = self.gain(direction, t)?;
            let missed = (samples > 1).then(|| {
                let share = step / (t - profile.points[samples - 2]);
                (value - profile.continued(t)).abs() * share * share
            });
            profile.points.push(t);
            profile.values.push(value);
            profile.slopes.push(slope);
            // The evidence search integrates `exp(g(t) − ½·prior·t²)`, so the
            // tail is resolved once that integrand is falling and has dropped
            // far enough under its peak — whether or not the likelihood itself
            // has turned down: a likelihood rising toward a finite limit still
            // has a negligible penalised tail.
            let depth = profile.tail_depth(prior);
            if slope < prior * t && depth > resolved_profile_depth() {
                return Ok(());
            }
            if samples % 32 == 0 {
                longest *= 2.0;
            }
            let doubled = missed.map_or(f64::INFINITY, |missed| missed * (-depth).exp());
            if doubled <= negligible {
                step = (2.0 * step).min(longest);
            } else if doubled > 16.0 * negligible {
                step = (0.5 * step).max(shortest);
            }
        }
    }
}

/// Grow candidate ranks under one reference law and numerical setting.
/// Filtered residuals propose rates; differentiated likelihood curvature and
/// sampled profiles propose loadings and their prior. Jointly fitted ranks
/// are compared by the same outer Laplace criterion. The candidate search
/// and the Laplace approximation do not establish globally optimal evidence.
fn fit_event_history_on_grid(
    cohort: &mut EventHistoryCohort,
    spec: &EventHistorySpec,
    reference_refinement: usize,
) -> Result<EventHistoryFit, EventHistoryError> {
    cohort.validate()?;
    let marks = cohort.marks();
    if let Some(strata) = &spec.reference {
        strata.validate(cohort.subjects.len(), cohort.covariates.nrows())?;
    }
    let time_scale = cohort.time_scale();
    // Every rank's incumbent is certified before it proposes anything: the
    // ladder refines its Gauss-Hermite order and time mesh until no fitted
    // coefficient moves. The proposals, the sampled profiles and the grown
    // candidate all run at that certified setting, so the two criteria the
    // rank decision compares are one functional at a resolved setting. That
    // setting must also resolve every integral the decision reads — the
    // proposal's added-factor curvature and its profiles —
    // so while any is unresolved the incumbent is refitted one ladder rung up
    // and the proposal is formed again there. Where no certifiable rung
    // remains, the path stops at the certified incumbent and records the
    // growth as unresolved ([`RankOutcome::Unresolved`]).
    let mut rank_spec = spec.clone();
    let mut fit = certified_rank(cohort, &rank_spec, 0, None, None, 0, reference_refinement)?;
    // Where nobody had an event or a reading while followed, the likelihood rises along every
    // loading towards its limit, with all of the rate on people nobody saw. The wider the
    // loadings' prior, the higher its evidence: no finite prior is best, and there is no factor
    // to find.
    let observed = |subject: &SubjectHistory| {
        !subject.readings.is_empty() || subject.events.iter().any(|event| event.time > subject.entry)
    };
    if !cohort.subjects.iter().any(observed) {
        return Ok(fit);
    }
    let mut rank_path: Vec<RankStep> = Vec::new();
    loop {
        let rank = fit.rank();
        let pin = Some((fit.quadrature.gauss_hermite_order, fit.quadrature.mesh_refinement));
        let residuals = fit
            .family
            .residuals(&fit.fit.block_states)
            .map_err(|reason| EventHistoryError::Fit { reason })?;
        let resolution = fit.family.criterion_resolution();
        let Some(proposal) =
            best_new_atom(&residuals, marks, time_scale, fit.family.rate_band(), resolution)?
        else {
            break;
        };
        let proposed = proposal.clone();
        let atom = match propose_atom(
            &fit,
            cohort,
            spec,
            proposal,
            spec.quadrature_tolerance,
            reference_refinement,
        )? {
            Proposal::Resolved(atom) => atom,
            Proposal::Unbounded(reason) => {
                let outcome = RankOutcome::Unresolved(UnresolvedGrowth {
                    gauss_hermite_order: fit.quadrature.gauss_hermite_order,
                    integral: DecisionIntegral::DirectionalProfile,
                    reason,
                });
                rank_path.push(RankStep::new(rank, &proposed, time_scale, outcome));
                break;
            }
            Proposal::Unresolved(integral, rung, reason) => {
                match raise_incumbent(cohort, &mut rank_spec, &fit, rung, &reason, reference_refinement)? {
                    Some(raised) => {
                        fit = raised;
                        continue;
                    }
                    None => {
                        let growth = UnresolvedGrowth {
                            gauss_hermite_order: fit.quadrature.gauss_hermite_order,
                            integral,
                            reason,
                        };
                        let outcome = RankOutcome::Unresolved(growth);
                        rank_path.push(RankStep::new(rank, &proposed, time_scale, outcome));
                        break;
                    }
                }
            }
        };
        let limit = if atom.at_lower_limit {
            " (held: a static frailty)"
        } else if atom.at_upper_limit {
            " (held: the fastest rate the breakpoints resolve)"
        } else {
            ""
        };
        if !atom.ridge.accepted {
            log::debug!(
                "[event-history] rank {rank} → {}: score eigenvalue {:.4e} at log-rate {:.3}{}, standardised gain {:.3} nats; the evidence keeps the loading at zero (prior log-precision {:.3}, evidence {:.3} nats): refused",
                rank + 1,
                atom.eigenvalue,
                atom.log_rate,
                limit,
                atom.standardised_gain,
                atom.ridge.log_lambda,
                atom.ridge.gain
            );
            rank_path.push(RankStep::new(rank, &atom, time_scale, RankOutcome::Refused));
            break;
        }
        let start = RankStart::of(&fit, Some(atom.clone()));
        let candidate_started = std::time::Instant::now();
        let grown = fit_at_rank(
            cohort,
            &rank_spec,
            rank + 1,
            Some(&start),
            pin,
            None,
            fit.quadrature.mesh_refinement,
            reference_refinement,
        );
        match grown {
            Ok(candidate) => {
                log::debug!(
                    "{}",
                    rung_cost(
                        "rank candidate",
                        rank + 1,
                        &candidate,
                        candidate_started.elapsed()
                    )
                );
                let criterion = |fit: &EventHistoryFit| -> Result<f64, EventHistoryError> {
                    fit.fit.reml_score().filter(|value| value.is_finite())
                        .ok_or_else(|| EventHistoryError::Fit {
                            reason: "rank comparison requires a finite joint LAML criterion".to_string(),
                        })
                };
                let mut step = RankStep::new(rank, &atom, time_scale, RankOutcome::Accepted);
                step.log_likelihood_gain = candidate.fit.log_likelihood - fit.fit.log_likelihood;
                // Directional profile products propose a prior; they do not
                // establish the evidence of the jointly fitted candidate.
                step.evidence_gain = criterion(&fit)? - criterion(&candidate)?;
                if step.evidence_gain <= 0.0 {
                    step.outcome = RankOutcome::Refused;
                    rank_path.push(step);
                    break;
                }
                log::debug!(
                    "[event-history] rank {rank} → {}: score eigenvalue {:.4e} at log-rate {:.3}{}, standardised gain {:.3} nats, prior log-precision {:.3}, evidence {:.3} nats, mode scale {:.4}: accepted; log-likelihood {:.3} → {:.3}, fitted log-rate {:.3}",
                    rank + 1,
                    atom.eigenvalue,
                    atom.log_rate,
                    limit,
                    atom.standardised_gain,
                    atom.ridge.log_lambda,
                    atom.ridge.gain,
                    atom.ridge.mode_scale,
                    fit.fit.log_likelihood,
                    candidate.fit.log_likelihood,
                    candidate.log_rates.last().copied().unwrap_or(f64::NAN)
                );
                rank_path.push(step);
                let start = RankStart::of(&candidate, None);
                // The accepted model is certified from the mesh its rank was
                // decided at, never below it. The candidate is a converged fit
                // of the model the ladder certifies, at the setting it starts
                // from, so the ladder admits it as its first rung instead of
                // solving the same objective again.
                fit = certified_rank(
                    cohort,
                    &rank_spec,
                    rank + 1,
                    Some(&start),
                    Some(Admitted::of(candidate)),
                    fit.quadrature.mesh_refinement,
                    reference_refinement,
                )?;
            }
            // A reference step the reference grid cannot take is answered by
            // refining that grid for the whole selection, not by stopping the
            // path at this rank.
            Err(refusal @ EventHistoryError::ReferenceStep { .. }) => return Err(refusal),
            Err(error) => {
                // The evidence takes the atom and its model reached no certified
                // optimum. That is no evidence against the atom, so the fit
                // without it isn't returned in its place.
                return Err(EventHistoryError::Fit { reason: format!(
                    "rank search unresolved at candidate rank {}: {error}", rank + 1) });
            }
        }
    }
    fit.rank_path = rank_path;
    Ok(fit)
}

/// What a family evaluation that failed as text surfaces as: the reference
/// refusal that evaluation left on the family, taken, or else the text as a fit
/// failure. Every evaluation clears the refusal on entry, so a refusal an
/// earlier evaluation raised never types a later, unrelated failure.
fn typed_failure(family: &EventHistoryFamily, reason: String) -> EventHistoryError {
    family.take_reference_refusal().unwrap_or(EventHistoryError::Fit { reason })
}

/// The model at `atoms` from `start`, certified by [`fit_at_rank`]'s refinement
/// ladder from mesh refinement `from_refinement` up, with the certified setting
/// and the ladder's wall time logged. `admitted` is as [`fit_at_rank`] reads
/// it.
pub(crate) fn certified_rank(
    cohort: &EventHistoryCohort,
    spec: &EventHistorySpec,
    atoms: usize,
    start: Option<&RankStart>,
    admitted: Option<Admitted>,
    from_refinement: usize,
    reference_refinement: usize,
) -> Result<EventHistoryFit, EventHistoryError> {
    let started = std::time::Instant::now();
    let fit = fit_at_rank(cohort, spec, atoms, start, None, admitted, from_refinement, reference_refinement)?;
    log::debug!("{}", rung_cost("rank", atoms, &fit, started.elapsed()));
    Ok(fit)
}

/// One ladder rung's cost for the log: its wall time as outer iterations times
/// seconds each, and the size of what one evaluation walks (nodes, longest
/// subject, Gauss-Hermite order, mesh).
fn rung_cost(
    what: &str,
    rank: usize,
    fit: &EventHistoryFit,
    elapsed: std::time::Duration,
) -> String {
    let wall = elapsed.as_secs_f64();
    let outer = fit.fit.outer_iterations;
    let per_outer = if outer == 0 {
        f64::NAN
    } else {
        wall / outer as f64
    };
    format!(
        "[event-history] {what} {rank}: certified at Gauss-Hermite order {}, mesh refinement {} \
         ({wall:.2} s over {outer} outer iterations = {per_outer:.3} s each, {} inner cycles, \
         |g| {}, {} nodes, longest subject {} nodes)",
        fit.quadrature.gauss_hermite_order,
        fit.quadrature.mesh_refinement,
        fit.fit.inner_cycles,
        fit.fit
            .outer_gradient_norm
            .map_or_else(|| "none".to_string(), |norm| format!("{norm:.3e}")),
        fit.nodes.total_nodes,
        fit.nodes.max_subject_nodes(),
    )
}

/// The ladder a rank decision the incumbent's setting cannot resolve climbs.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Rung {
    /// The Gauss-Hermite order, `2·order − 1`.
    GaussHermite,
    /// The time mesh, one refinement.
    Mesh,
}

/// The incumbent refitted one ladder rung up, the Gauss-Hermite order
/// (`2·order − 1`) or the time mesh (one refinement), warm-started from its
/// own converged values, because an integral the rank decision reads is
/// unresolved at its certified setting. `None` at that ladder's top rung, the
/// top certifiable order ([`next_certifiable_order`]) or the mesh ceiling
/// ([`EventHistoryCohort::mesh_refinement_ceiling`]): the incumbent stays the
/// certified model and the decision is recorded as unresolved.
fn raise_incumbent(
    cohort: &EventHistoryCohort,
    rank_spec: &mut EventHistorySpec,
    fit: &EventHistoryFit,
    rung: Rung,
    reason: &str,
    reference_refinement: usize,
) -> Result<Option<EventHistoryFit>, EventHistoryError> {
    let rank = fit.rank();
    let order = fit.quadrature.gauss_hermite_order;
    let refinement = fit.quadrature.mesh_refinement;
    let from_refinement = match rung {
        Rung::GaussHermite => {
            // The decision this rung resolves reads the incumbent's axes plus the
            // proposed factor's, so the rung must be certifiable over both.
            let Some(next_order) = next_certifiable_order(
                order,
                EvaluationSize::grown(&fit.family),
            ) else {
                log::debug!(
                    "[event-history] rank {rank} → {}: the decision is unresolved at Gauss-Hermite order {order} ({reason}), the ladder's top certifiable rung: the path stops at the certified rank-{rank} model with growth unresolved",
                    rank + 1
                );
                return Ok(None);
            };
            log::debug!(
                "[event-history] rank {rank} → {}: the decision is unresolved at Gauss-Hermite order {order} ({reason}); refitting the incumbent at order {next_order}",
                rank + 1
            );
            rank_spec.gauss_hermite_order = next_order;
            refinement
        }
        Rung::Mesh => {
            let next = refinement + 1;
            if next > cohort.mesh_refinement_ceiling() {
                log::debug!(
                    "[event-history] rank {rank} → {}: the decision is unresolved at mesh refinement {refinement} ({reason}), the mesh's top rung: the path stops at the certified rank-{rank} model with growth unresolved",
                    rank + 1
                );
                return Ok(None);
            }
            log::debug!(
                "[event-history] rank {rank} → {}: the decision is unresolved at mesh refinement {refinement} ({reason}); refitting the incumbent at refinement {next}",
                rank + 1
            );
            next
        }
    };
    let start = RankStart::of(fit, None);
    certified_rank(cohort, rank_spec, rank, Some(&start), None, from_refinement, reference_refinement).map(Some)
}

/// Fit and select structure under one reference-normalised objective, then
/// check the reference grid the way the refinement ladder checks the latent
/// order and the time mesh ([`RefinementCheck`]): at the fitted coefficients,
/// by the first-order move each finer grid makes the penalised mode take, in
/// posterior standard deviations, against the same tolerance. The grid is
/// certified by those moves, closed by a geometric-tail estimate
/// ([`reference_tail`]). The
/// latent order the reference law is integrated at is the fit's own, which the
/// ladder has already certified: its Gauss-Hermite rung evaluates the
/// normaliser at the raised order too.
///
/// A grid that fails is not refitted rung by rung. The same fixed-coefficient
/// steps continue until a finer grid's tail estimate certifies, the fitted
/// grid charged its steps to that grid (`select_reference_grid`); only
/// when that charge exceeds the tolerance does selection repeat, once, under
/// the coarsest grid it certifies; a rank selected under one reference grid is never read
/// as evidence under another. Each repeat refines the grid strictly, so the
/// loop ends where the grid's own admission ([`reference_tables`]) or the
/// evaluation's ([`preflight`]) refuses it, or where a step is no longer
/// resolved above its rounding.
pub(crate) fn fit_event_history(
    cohort: &mut EventHistoryCohort, spec: &EventHistorySpec,
) -> Result<EventHistoryFit, EventHistoryError> {
    let mut shifts = Vec::new();
    let mut refinement = 2;
    loop {
        let mut fit = match fit_event_history_on_grid(cohort, spec, refinement) {
            Ok(fit) => fit,
            // The reference midpoint map does not contract at this grid's step
            // length, and a finer grid shortens the step.
            Err(refusal @ EventHistoryError::ReferenceStep { .. }) => {
                log::debug!("[event-history] reference refinement {refinement}: {refusal}; refining the reference grid");
                refinement += 1;
                continue;
            }
            Err(error) => return Err(error),
        };
        let Some(strata) = spec.reference.as_ref() else { return Ok(fit); };
        let started = std::time::Instant::now();
        let total = fit.family.total_width();
        let (covariance, sd) = posterior_scale(&fit.fit, total)?;
        let widths: Vec<usize> = fit.designs.iter().map(|design| design.design.ncols()).collect();
        let states = &fit.fit.block_states;
        let mut previous = fit.family.exact_gradient(states)
            .map_err(|reason| typed_failure(&fit.family, reason))?;
        let mut next_grid = None;
        let (chosen, certificate, steps) = select_reference_grid(refinement, spec.quadrature_tolerance, |level| {
            let finer = level + 1;
            let nodes = reference_intervals(spec.quadrature_order, finer)? + 1;
            preflight(fit.family.gh.order, EvaluationSize { nodes, ..EvaluationSize::of(&fit.family) })?;
            let tables = reference_tables(cohort, strata, &fit.frozen_specs, &widths,
                spec.quadrature_order, finer, &fit.nodes)?;
            let family = fit.family.clone().with_reference(Some(Arc::new(tables)));
            let gradient = family.exact_gradient(states).map_err(|reason| typed_failure(&family, reason))?;
            let step = refinement_shift(&covariance, &sd, &previous, &gradient)?;
            previous = gradient;
            if level == refinement {
                next_grid = Some(family);
            }
            Ok(step)
        })?;
        shifts.push(steps[0].value);
        // The grid's own error in nats, beside the estimate that governs it.
        let coarse = fit.centring.as_ref().ok_or_else(|| EventHistoryError::Fit {
            reason: "reference fit is missing its centring values".to_string(),
        })?;
        let next = next_grid.ok_or_else(|| EventHistoryError::Fit {
            reason: "the reference certificate read no finer grid".to_string(),
        })?;
        let nats = coarse.discrepancy(&next.refresh_normaliser(states)?, fit.marks())?;
        log::debug!(
            "[event-history] reference refinement {refinement} (rank {}, Gauss-Hermite order {}, mesh {}): fixed-coefficient steps {:?} posterior sd (bands {:?}); grid {chosen}'s certificate {certificate:.3e} is within {}; the next grid moves the log normalisers by {nats:.3e} nats; {:.3} s",
            fit.rank(),
            fit.quadrature.gauss_hermite_order,
            fit.quadrature.mesh_refinement,
            steps.iter().map(|step| step.value).collect::<Vec<_>>(),
            steps.iter().map(|step| step.band).collect::<Vec<_>>(),
            spec.quadrature_tolerance,
            started.elapsed().as_secs_f64()
        );
        if chosen == refinement {
            fit.reference_certificate = Some(certificate);
            fit.reference_refinements = shifts;
            return Ok(fit);
        }
        refinement = chosen;
    }
}
