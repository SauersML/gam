//! Which outer coordinates are railed on their box faces, and the facts a
//! certificate or a refusal records about each (#2465, #2530, #2954): moved out
//! of `run.rs` whole.

use super::newton_polish::rail_face_kind;
use super::run::OuterConfig;
use super::{coordinate_rail_margin, native_coordinate};
use crate::model_types::RailedCoordinateFact;
use ndarray::Array1;

/// Is outer coordinate `k` pinned within [`coordinate_rail_margin`] of either of its own box
/// bounds?
///
/// The one test behind both the λ-block report and the θ-wide certificate face below, which differ
/// only in the coordinates they scan.
///
/// It is the exact-bound test on the relaxed endpoints of [`rail_relaxed_bounds`], whose margin is
/// capped by the box's width: a flat [`CERTIFICATE_RAIL_MARGIN`] would cover a box narrower than
/// twice that from end to end and call every point of it railed (#2462). A point outside the box
/// counts as railed, which `|θ_k − bound|` would call interior.
pub(crate) fn outer_coordinate_is_railed(
    theta: &Array1<f64>,
    k: usize,
    config: &OuterConfig,
) -> bool {
    RailTest::evaluate(theta, k, config).is_railed()
}

/// One coordinate's rail test: the verdict with the interval and the margin it was decided against.
/// The margin is capped by the width of each coordinate's box, so the verdict alone doesn't say
/// which band the coordinate met (#2465, #2462).
#[derive(Debug, Clone, Copy)]
pub(crate) struct RailTest {
    /// Index into the θ vector.
    pub(crate) index: usize,
    /// The coordinate's value at the judged point.
    pub(crate) theta: f64,
    /// The interval it was tested against. `None` means the configured box does
    /// not cover this coordinate at all — which is itself the reason the verdict
    /// is `false`, a distinction the bare bool erased.
    pub(crate) box_bounds: Option<(f64, f64)>,
    /// The width-capped margin in force for THIS coordinate, from
    /// [`coordinate_rail_margin`]. Zero when the box does not cover it.
    pub(crate) margin: f64,
    /// The coordinate `index` names in the caller's native order, which is what a
    /// refusal prints: a test taken inside a canonical run is rendered through
    /// [`native_coordinate`] (#2817).
    pub(crate) native_index: usize,
}

impl RailTest {
    pub(crate) fn evaluate(theta: &Array1<f64>, k: usize, config: &OuterConfig) -> Self {
        let box_bounds = match config.model_domain_bounds.as_ref() {
            Some((lo, hi)) if k < lo.len() && k < hi.len() => Some((lo[k], hi[k])),
            Some(_) => None,
            None => Some((gam_problem::LOG_STRENGTH_MIN, gam_problem::LOG_STRENGTH_MAX)),
        };
        Self {
            // Indexed, not `get`-ed: every caller scans an index range derived
            // from `theta.len()`, so an out-of-range k is a caller bug and the
            // predicate this replaced panicked on it. Softening that to a silent
            // `false` would turn a bug into a coordinate quietly reported
            // un-railed.
            theta: theta[k],
            index: k,
            native_index: native_coordinate(config.native_coordinate_order.as_deref(), k),
            margin: box_bounds.map_or(0.0, |(lo, hi)| coordinate_rail_margin(lo, hi)),
            box_bounds,
        }
    }

    /// Pinned at or past either relaxed endpoint. This is the ONLY definition of
    /// railed in this file; both the λ-block report and the θ-wide certificate
    /// face route through it, and the relaxed-endpoint form (rather than
    /// `|θ_k − bound|`) is what keeps an infeasible coordinate railed (#2462).
    pub(crate) fn is_railed(self) -> bool {
        match self.box_bounds {
            Some((lo, hi)) => self.theta <= lo + self.margin || self.theta >= hi - self.margin,
            None => false,
        }
    }
}

impl std::fmt::Display for RailTest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.box_bounds {
            Some((lo, hi)) => write!(
                f,
                "#{} theta={:.6e} box=[{:.6e}, {:.6e}] margin={:.3e} railed_at=(<={:.6e} or >={:.6e})",
                self.native_index,
                self.theta,
                lo,
                hi,
                self.margin,
                lo + self.margin,
                hi - self.margin,
            ),
            None => write!(
                f,
                "#{} theta={:.6e} box=NOT-COVERED-BY-CONFIGURED-BOUNDS",
                self.native_index, self.theta,
            ),
        }
    }
}

/// The certificate-facing facts for `indices`: the interval and margin each
/// railed coordinate was judged against (#2530).
///
/// Built from [`RailTest`], which is the single definition of railed, so the
/// certificate reports what the predicate actually decided rather than a second
/// derivation of it. A coordinate the configured box does not cover contributes
/// nothing: it was not judged against an interval, so there is no interval to
/// report.
pub(crate) fn railed_coordinate_facts(
    theta: &Array1<f64>,
    indices: &[usize],
    config: &OuterConfig,
) -> Vec<RailedCoordinateFact> {
    indices
        .iter()
        .filter_map(|&k| {
            let test = RailTest::evaluate(theta, k, config);
            test.box_bounds.map(|(lower, upper)| RailedCoordinateFact {
                index: test.index,
                theta: test.theta,
                lower,
                upper,
                margin: test.margin,
                face: rail_face_kind(config, k, test.theta >= upper - test.margin),
            })
        })
        .collect()
}

/// Render the rail tests for `indices`, so a refusal naming railed coordinates
/// also states the interval and margin each was judged against (#2465).
pub(crate) fn rail_test_summary(
    theta: &Array1<f64>,
    indices: &[usize],
    config: &OuterConfig,
) -> String {
    indices
        .iter()
        .map(|&k| RailTest::evaluate(theta, k, config).to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

/// Smoothing coordinates (leading ρ block) railed against the outer box.
///
/// This is the **report**. `OuterCriterionCertificate::lambdas_railed` indexes
/// *smoothing parameters*, and every consumer reads it that way — gam_models::report's
/// "λ railed" warning, the pyffi certificate surface, `is_clean`. It is
/// deliberately NOT the set the certificate reasons with; see
/// [`certificate_railed_coordinates`].
pub(crate) fn certificate_railed_lambdas(
    rho: &Array1<f64>,
    rho_dim: usize,
    config: &OuterConfig,
) -> Vec<usize> {
    (0..rho_dim.min(rho.len()))
        .filter(|&k| outer_coordinate_is_railed(rho, k, config))
        .collect()
}

/// Every outer coordinate railed against its own box bound: the ρ block and the coordinates behind
/// it in the same θ vector, spatial log-κ and auxiliary ones.
///
/// Every decision in [`certify_outer_optimality`] uses this set and not the λ-only report. What
/// holds at a box-constrained optimum is a statement about coordinates, not about what they
/// parameterize:
///
/// - The second-order condition has to hold only on the feasible tangent subspace, so
///   `certificate_hessian_is_psd_off_railed` deletes the railed rows and columns. A κ pinned at the
///   edge of its window would otherwise decide `hessian_psd = false` for the whole fit (#2299).
/// - The asymptote mint (#2348), the tail snap, `interior_curvature_floor_clearance`, the saddle
///   escape (#2155) and the wrong-rail pull-back (#2392) need the coordinate as well.
/// - `project_gradient_vector` projects every coordinate, so a λ-only set would report `railed=[]`
///   beside a `|Pg|` that a railed κ has made small.
///
/// Nothing is relaxed: a coordinate near a bound whose gradient points into the box keeps that
/// component in `|Pg|` ([`project_gradient_vector`] zeros only the outward half).
pub(crate) fn certificate_railed_coordinates(
    theta: &Array1<f64>,
    config: &OuterConfig,
) -> Vec<usize> {
    (0..theta.len())
        .filter(|&k| outer_coordinate_is_railed(theta, k, config))
        .collect()
}
