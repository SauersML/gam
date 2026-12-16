//! The Laplace posterior of a fit under linear inequality constraints.
//!
//! A fit under `Aβ ≥ b` has the Gaussian posterior `N(c, Σ)` it would have without them,
//! `c = β̂ − Σ·g` with `g` the gradient of the penalized negative log likelihood at the
//! constrained mode `β̂`. The multipliers of the constraints make `g`, so `c` lies outside
//! the feasible region wherever a constraint holds the mode back. What the fit reports is
//! the law of the nearest feasible point to a draw of that Gaussian, in the metric `Σ⁻¹`
//! ([`projected_face`] has the reasons and the geometry). The mode is the nearest feasible
//! point to `c`.
//!
//! No constraint is classified as active. A constraint matters through the share of draws
//! it moves, which varies smoothly with its distance from the mode, and is left out only
//! where it moves no moment by more than [`MOMENT_RELATIVE_TOLERANCE`].
//!
//! In the coordinates of [`projected_face`] a draw of the Gaussian is `c + Dw + r`, `w`
//! standard normal and `r` an independent part no constraint moves. The law moves it to
//! `c + Lx + r`. So
//!
//! ```text
//! E[β]   = c + L·E[x]
//! Cov[β] = Σ − DDᵀ + MMᵀ,   MMᵀ = L·Cov[x]·Lᵀ.
//! ```

use crate::estimate::ParametricColumnConditioning;
use gam_linalg::faer_ndarray::{FaerCholesky, FaerEigh};
use gam_linalg::triangular::{
    CholeskyGuard, cholesky_factor_in_place, forward_substitution_lower_matrix,
};
use gam_problem::LinearInequalityConstraints;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, concatenate, s};
use serde::{Deserialize, Serialize};

mod boundary_mode;
pub use boundary_mode::{BoundaryModeApproximation, BoundaryModeCertificate, BoundaryModeRefusal};
mod node_rule;
pub use node_rule::NormalLattice;
mod projected_face;
use node_rule::{NodeRule, certified_moments};
use projected_face::{HeldRows, MetricBasis, ProjectedFace};
mod projection;
pub use projection::ConstrainedProjectionLaw;
mod projection_mixture;
pub use projection_mixture::NormalMixture;
mod cone_laplace;
mod normal_lift;
pub use cone_laplace::{
    ConeLaplace, ConeLaplaceFirstOrder, ConeLaplaceMotion, ConeLaplacePairMotion, ConeLaplaceRefusal,
    ConeRowMotion,
};
/// Relative accuracy demanded of the moments, in standard deviations of the Gaussian before
/// the move. A relative error `ε` in what the constraints take out of a variance moves a
/// reported standard error by at most `ε/2`, so no reported interval changes in its third
/// significant digit. The nodes converge at about `1/N`, so every further digit costs ten
/// times as many.
pub(crate) const MOMENT_RELATIVE_TOLERANCE: f64 = 1e-3;

/// What the constraints do to the draws of the Gaussian (see the module doc).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConstrainedPosteriorCorrection {
    /// `L`, one column per coordinate of a node.
    pub lift: Array2<f64>,
    /// `L·E[x]`, what the moves add to the mean.
    pub shift: Array1<f64>,
    /// `M`.
    pub moved: Array2<f64>,
    /// The constraints near the law.
    pub rows: Vec<usize>,
    /// `F` where the Gaussian is wider than its metric. The coordinates of a node are then
    /// the standard normals `w`, and after them the moved point that started at `Fw`.
    pub spread: Option<Array2<f64>>,
    /// Nodes per replicate at which the moments reached their accuracy.
    pub nodes_per_replicate: usize,
}

impl ConstrainedPosteriorCorrection {
    /// `B`, the lift of a moved point.
    fn metric_lift(&self) -> ArrayView2<'_, f64> {
        let q = self.spread.as_ref().map_or(self.lift.ncols(), |spread| spread.nrows());
        self.lift.slice(s![.., self.lift.ncols() - q..])
    }

    /// `D`.
    pub fn drawn(&self) -> Array2<f64> {
        match &self.spread {
            None => self.lift.clone(),
            Some(spread) => {
                &self.lift.slice(s![.., ..spread.ncols()]) + &self.metric_lift().dot(spread)
            }
        }
    }

    /// Turn `Σ·rhs` in `product` into `Cov[β]·rhs`.
    pub fn correct_product(&self, rhs: &Array2<f64>, product: &mut Array2<f64>) {
        let drawn = self.drawn();
        *product -= &drawn.dot(&drawn.t().dot(rhs));
        *product += &self.moved.dot(&self.moved.t().dot(rhs));
    }
}

/// Live properness evidence carried by a declined cone-posterior moment route.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum ConePropernessEvidence {
    Certificate(crate::cone_reduction::ConeProperness),
    CertificationFailed { reason: String },
}

impl ConePropernessEvidence {
    pub fn is_proper(&self) -> Option<bool> {
        match self {
            Self::Certificate(certificate) => certificate.is_proper(),
            Self::CertificationFailed { .. } => None,
        }
    }

    pub fn summary(&self) -> String {
        match self {
            Self::Certificate(certificate) => certificate.summary(),
            Self::CertificationFailed { reason } => format!(
                "cone-truncated posterior properness could not be certified: {reason}"
            ),
        }
    }

    fn validate(&self, ambient_dimension: usize, constraint_count: usize) -> Result<(), String> {
        match self {
            Self::CertificationFailed { reason } => {
                if reason.trim().is_empty() {
                    return Err(
                        "cone properness certification failure has an empty reason".to_string(),
                    );
                }
            }
            Self::Certificate(certificate) => {
                if certificate.reduced.dim() != (constraint_count, constraint_count) {
                    return Err(format!(
                        "cone properness reduced precision has shape {:?}, expected ({constraint_count}, {constraint_count})",
                        certificate.reduced.dim(),
                    ));
                }
                if certificate.reduced.iter().any(|value| !value.is_finite())
                    || !certificate.minimum_rounding.is_finite()
                    || certificate
                        .copositive_minimum
                        .is_some_and(|value| !value.is_finite())
                {
                    return Err(
                        "cone properness certificate contains a non-finite value".to_string(),
                    );
                }
                let total = |inertia: crate::cone_reduction::Inertia| {
                    inertia.positive + inertia.zero + inertia.negative
                };
                if total(certificate.reduced_inertia) != constraint_count
                    || total(certificate.lineality_inertia)
                        != ambient_dimension.saturating_sub(constraint_count)
                {
                    return Err(format!(
                        "cone properness inertia dimensions disagree with ambient p={ambient_dimension} and face q={constraint_count}"
                    ));
                }
                if certificate
                    .copositive_minimizer
                    .as_ref()
                    .is_some_and(|point| {
                        point.len() != constraint_count || point.iter().any(|value| !value.is_finite())
                    })
                {
                    return Err(format!(
                        "cone properness simplex minimizer must be a finite point of length {constraint_count}"
                    ));
                }
                // A proved-improper certificate is storable (#979): it proves the QUADRATIC
                // approximation improper on the cone, which says nothing against the true
                // posterior or against the converged mode the decline keeps.
            }
        }
        Ok(())
    }
}

/// Why a converged constrained fit has no reportable posterior moments.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConePosteriorMomentDecline {
    pub ambient_precision_failure: String,
    pub properness: ConePropernessEvidence,
    /// Constraint rows the converged mode binds (#979).
    pub active_rows: Vec<usize>,
    /// Why no boundary-mode approximation replaced this decline, with the measured
    /// certificate (such as its overturn tail mass) when it got that far. `None` when no
    /// approximation was attempted.
    pub boundary_approximation_refusal: Option<boundary_mode::BoundaryModeRefusal>,
}

impl ConePosteriorMomentDecline {
    /// The decline for a converged constrained mode whose ambient precision admits
    /// no covariance: the exact cone properness certificate at `precision`, and the
    /// constraint rows `mode` binds.
    ///
    /// An unreachable proper posterior and a proved-improper quadratic approximation
    /// both keep the mode under this decline (#979). The certificate says which one
    /// it is, and every covariance consumer refuses by [`Self::summary`].
    pub fn at_converged_mode(
        precision: ndarray::ArrayView2<'_, f64>,
        constraints: &LinearInequalityConstraints,
        mode: &Array1<f64>,
        ambient_precision_failure: String,
    ) -> Result<Self, String> {
        let active_rows = crate::active_set::active_face(mode, constraints)
            .ok_or_else(|| {
                format!(
                    "posterior-moment decline: the converged mode has {} coordinates against {} \
                     constraint columns",
                    mode.len(),
                    constraints.a.ncols()
                )
            })?
            .active_idx;
        let properness = match crate::cone_reduction::cone_properness_certificate(
            precision,
            constraints.a.view(),
        ) {
            Ok(certificate) => ConePropernessEvidence::Certificate(certificate),
            Err(reason) => ConePropernessEvidence::CertificationFailed { reason },
        };
        Ok(Self {
            ambient_precision_failure,
            properness,
            active_rows,
            boundary_approximation_refusal: None,
        })
    }

    pub fn summary(&self) -> String {
        let refusal = self
            .boundary_approximation_refusal
            .as_ref()
            .map_or_else(String::new, |refusal| {
                format!("; no boundary-mode approximation: {refusal}")
            });
        format!(
            "ambient covariance route declined ({}); {}; the converged mode binds constraint \
             row(s) {:?}{refusal}",
            self.ambient_precision_failure,
            self.properness.summary(),
            self.active_rows,
        )
    }
}

fn validate_decline(
    decline: &ConePosteriorMomentDecline,
    dimension: usize,
    constraint_count: usize,
) -> Result<(), String> {
    if decline.ambient_precision_failure.trim().is_empty() {
        return Err(
            "constrained posterior moment decline has an empty ambient-precision reason"
                .to_string(),
        );
    }
    let mut unique_active = decline.active_rows.clone();
    unique_active.sort_unstable();
    unique_active.dedup();
    if unique_active.len() != decline.active_rows.len()
        || unique_active.iter().any(|&row| row >= constraint_count)
    {
        return Err(format!(
            "constrained posterior moment decline names active rows {:?} that are not \
             unique valid indices for {constraint_count} inequalities",
            decline.active_rows
        ));
    }
    if let Some(certificate) = decline
        .boundary_approximation_refusal
        .as_ref()
        .and_then(|refusal| refusal.certificate.as_ref())
        && !(0.0..=1.0).contains(&certificate.overturn_tail_mass)
    {
        return Err(format!(
            "constrained posterior moment decline records a boundary-mode refusal whose overturn \
             tail mass {:e} is not a probability",
            certificate.overturn_tail_mass
        ));
    }
    decline.properness.validate(dimension, constraint_count)
}

/// The Gaussian of a constrained fit and what its constraints do to it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConstrainedLaw {
    center: Array1<f64>,
    /// `ΣAᵀ` of the metric `Σ⁻¹`.
    normals: Array2<f64>,
    /// `None` where no constraint is near.
    correction: Option<ConstrainedPosteriorCorrection>,
}

/// Whether a constrained fit has reportable moments, and why not where it has none.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum ConstrainedPosteriorMomentStatus {
    Available(ConstrainedLaw),
    Declined(ConePosteriorMomentDecline),
    /// The quadratic model is improper on the cone, and the certified boundary-mode law
    /// supplies the moments instead (#979). `decline` keeps the evidence.
    BoundaryApproximation {
        decline: ConePosteriorMomentDecline,
        approximation: BoundaryModeApproximation,
    },
}

/// The posterior of a fit under inequality constraints.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConstrainedPosteriorGeometry {
    /// `Aβ ≥ b` in the coefficient frame of everything else here.
    pub constraints: LinearInequalityConstraints,
    /// The constrained optimum. It never stands in for a declined posterior mean.
    pub mode: Array1<f64>,
    pub moment_status: ConstrainedPosteriorMomentStatus,
    /// The log likelihood at [`Self::mode`], kept when the fit publishes the mean of this
    /// posterior as its coefficients (gam#2921). The fit's own `log_likelihood` is the one
    /// at the published coefficients.
    pub mode_log_likelihood: Option<f64>,
    /// One coefficient unit of the solve, in the units of `mode`.
    coefficient_unit: f64,
}

impl ConstrainedPosteriorGeometry {
    fn with_status(
        constraints: LinearInequalityConstraints,
        mode: Array1<f64>,
        moment_status: ConstrainedPosteriorMomentStatus,
    ) -> Self {
        Self { constraints, mode, moment_status, mode_log_likelihood: None, coefficient_unit: 1.0 }
    }

    /// The posterior with the Gaussian `N(center, Σ)`, `normals` being `ΣAᵀ`.
    pub fn new(
        constraints: LinearInequalityConstraints,
        mode: Array1<f64>,
        center: Array1<f64>,
        normals: Array2<f64>,
    ) -> Result<Self, String> {
        let correction =
            constrained_correction(normals.view(), None, &center, &mode, &constraints)?;
        let law = ConstrainedLaw { center, normals, correction };
        Ok(Self::with_status(constraints, mode, ConstrainedPosteriorMomentStatus::Available(law)))
    }

    pub fn with_decline(
        constraints: LinearInequalityConstraints,
        mode: Array1<f64>,
        decline: ConePosteriorMomentDecline,
    ) -> Self {
        Self::with_status(constraints, mode, ConstrainedPosteriorMomentStatus::Declined(decline))
    }

    /// The certified boundary-mode law (#979).
    pub fn with_boundary_approximation(
        constraints: LinearInequalityConstraints,
        mode: Array1<f64>,
        decline: ConePosteriorMomentDecline,
        approximation: BoundaryModeApproximation,
    ) -> Self {
        let status =
            ConstrainedPosteriorMomentStatus::BoundaryApproximation { decline, approximation };
        Self::with_status(constraints, mode, status)
    }

    /// One coefficient unit of the solve this posterior comes from. The solver's
    /// tolerances are absolute in it.
    pub fn coefficient_unit(&self) -> f64 {
        self.coefficient_unit
    }

    /// The violation of a unit-norm constraint row the solver accepts as feasible.
    pub fn feasibility_tolerance(&self) -> f64 {
        crate::active_set::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL * self.coefficient_unit
    }

    /// Why this fit reports no posterior moments, if it reports none. A certified
    /// boundary-mode law is a reportable posterior.
    pub fn decline(&self) -> Option<&ConePosteriorMomentDecline> {
        match &self.moment_status {
            ConstrainedPosteriorMomentStatus::Declined(decline) => Some(decline),
            ConstrainedPosteriorMomentStatus::Available(_)
            | ConstrainedPosteriorMomentStatus::BoundaryApproximation { .. } => None,
        }
    }

    fn law(&self) -> Result<&ConstrainedLaw, String> {
        match &self.moment_status {
            ConstrainedPosteriorMomentStatus::Available(law) => Ok(law),
            ConstrainedPosteriorMomentStatus::Declined(decline) => Err(format!(
                "the moments of the constrained posterior were declined: {}",
                decline.summary(),
            )),
            ConstrainedPosteriorMomentStatus::BoundaryApproximation { approximation, .. } => {
                Err(format!(
                    "the constrained posterior has no Gaussian: its moments come from the {}",
                    approximation.summary(),
                ))
            }
        }
    }

    /// `c`, the centre of the Gaussian.
    pub fn unconstrained_center(&self) -> Result<&Array1<f64>, String> {
        Ok(&self.law()?.center)
    }

    pub fn correction(&self) -> Result<Option<&ConstrainedPosteriorCorrection>, String> {
        Ok(self.law()?.correction.as_ref())
    }

    /// The same posterior in units `scale` times smaller. `locate` maps a coefficient
    /// vector, by `scale` and by a shift that no constraint row reads.
    pub(crate) fn rescale(&mut self, scale: f64, locate: impl Fn(&mut Array1<f64>)) {
        self.coefficient_unit *= scale;
        self.constraints.b *= scale;
        locate(&mut self.mode);
        if let ConstrainedPosteriorMomentStatus::Available(law) = &mut self.moment_status {
            law.normals *= scale * scale;
            locate(&mut law.center);
            if let Some(correction) = &mut law.correction {
                correction.lift *= scale;
                correction.shift *= scale;
                correction.moved *= scale;
            }
        }
    }

    /// The same posterior for the coefficients of the original columns, from the one
    /// for the conditioned columns a standard fit solves in.
    pub(crate) fn rebase(&mut self, conditioning: &ParametricColumnConditioning) {
        self.constraints.a = conditioning.right_multiply_by_m_inv(&self.constraints.a);
        self.mode = conditioning.backtransform_beta(&self.mode);
        if let ConstrainedPosteriorMomentStatus::Available(law) = &mut self.moment_status {
            law.normals = conditioning.left_multiply_by_m(&law.normals);
            law.center = conditioning.backtransform_beta(&law.center);
            if let Some(correction) = &mut law.correction {
                correction.lift = conditioning.left_multiply_by_m(&correction.lift);
                correction.moved = conditioning.left_multiply_by_m(&correction.moved);
                let shift = correction.shift.view().insert_axis(Axis(1)).to_owned();
                correction.shift = conditioning.left_multiply_by_m(&shift).remove_axis(Axis(1));
            }
        }
    }

    /// The constraints near the law in the coordinates of `correction`, its moments.
    fn face(&self, correction: &ConstrainedPosteriorCorrection) -> Result<ProjectedFace, String> {
        Ok(ProjectedFace::new(
            &self.constraints,
            &correction.rows,
            self.unconstrained_center()?,
            correction.metric_lift(),
            correction.spread.clone(),
        ))
    }

    /// The bounds `s·β_j ≥ b` that hold one coefficient alone, as `(j, s, b/|a|)`.
    fn coefficient_bounds(&self) -> Vec<(usize, f64, f64)> {
        let alone = |(row, &bound): (ArrayView1<'_, f64>, &f64)| {
            let mut entries = row.iter().enumerate().filter(|(_, value)| **value != 0.0);
            match (entries.next(), entries.next()) {
                (Some((index, value)), None) => {
                    Some((index, value.signum(), bound / value.abs()))
                }
                _ => None,
            }
        };
        self.constraints.a.outer_iter().zip(&self.constraints.b).filter_map(alone).collect()
    }

    /// Move each row of `draws`, a draw of this law's Gaussian, to its nearest feasible
    /// point. `precision` is `Σ⁻¹` of the metric up to a factor.
    ///
    /// The constraints that carry the moments move almost every draw. One that is still
    /// outside has met a constraint that is too far away for the moments, or that the
    /// coordinates resolve too coarsely. The quadratic program over all constraints moves
    /// that draw.
    pub fn project_draws(
        &self,
        precision: &Array2<f64>,
        draws: &mut Array2<f64>,
    ) -> Result<(), String> {
        let drawn = draws.clone();
        if let Some(correction) = self.correction()? {
            self.move_along_face(correction, precision, draws)?;
        }
        // In the units of the solve, whose tolerance the program answers to.
        let unit = self.coefficient_unit;
        let mut constraints = self.constraints.canonicalized()?;
        let slack = draws.dot(&constraints.a.t()) - &constraints.b;
        constraints.b /= unit;
        for (index, slack) in slack.outer_iter().enumerate() {
            if slack.iter().all(|&value| value >= -self.feasibility_tolerance()) {
                continue;
            }
            let start = &drawn.row(index) / unit;
            let (moved, _) = crate::active_set::solve_quadratic_with_linear_constraints(
                precision,
                &precision.dot(&start),
                &start,
                &constraints,
                None,
            )
            .map_err(|error| format!("draw {index} of a constrained posterior: {error}"))?;
            draws.row_mut(index).assign(&(moved * unit));
        }
        // Rounding leaves a draw that lies on a bound on either side of it, and what is
        // non-negative under the constraints, as a hazard is, would come out below zero.
        for (column, sign, bound) in self.coefficient_bounds() {
            draws.column_mut(column).mapv_inplace(|value| sign * (sign * value).max(bound));
        }
        Ok(())
    }

    /// Move each row of `draws` to the nearest point that satisfies the constraints near the
    /// law.
    fn move_along_face(
        &self,
        correction: &ConstrainedPosteriorCorrection,
        precision: &Array2<f64>,
        draws: &mut Array2<f64>,
    ) -> Result<(), String> {
        let face = self.face(correction)?;
        let lift = correction.metric_lift();
        // `Σ⁻¹B` reads the coordinates of a draw, and `BᵀΣ⁻¹B = I` gives its factor.
        let mut reading = precision.dot(&lift);
        let factor = (&reading * &lift).sum() / lift.ncols() as f64;
        reading /= factor;
        let mut moves = (&*draws - self.unconstrained_center()?).dot(&reading);
        let mut held = HeldRows::default();
        for mut row in moves.rows_mut() {
            let mut point = row.to_vec();
            face.nearest(&mut point, &mut held)?;
            row.zip_mut_with(&Array1::from(point), |step, moved| *step = moved - *step);
        }
        *draws += &moves.dot(&lift.t());
        Ok(())
    }

    pub fn posterior_mean(&self) -> Result<Array1<f64>, String> {
        if let ConstrainedPosteriorMomentStatus::BoundaryApproximation { approximation, .. } =
            &self.moment_status
        {
            return Ok(approximation.mean.clone());
        }
        let law = self.law()?;
        let Some(correction) = &law.correction else {
            return Ok(law.center.clone());
        };
        let mut mean = &law.center + &correction.shift;
        // The mean of feasible points is feasible up to rounding.
        for (index, sign, bound) in self.coefficient_bounds() {
            mean[index] = sign * (sign * mean[index]).max(bound);
        }
        Ok(mean)
    }

    /// This posterior with the uncertainty of the smoothing parameters added to the covariance
    /// of its Gaussian, `normals` being `(Σ + C)·Aᵀ` with `C = J·V_ρ·Jᵀ`. `self` is the
    /// conditional law, the one without `C`. A draw keeps the metric that moves it.
    pub fn under(&self, normals: ArrayView2<'_, f64>) -> Result<Self, String> {
        let law = self.law()?;
        let correction = constrained_correction(
            law.normals.view(),
            Some(normals),
            &law.center,
            &self.mode,
            &self.constraints,
        )?;
        let law = ConstrainedLaw { correction, ..law.clone() };
        Ok(Self {
            moment_status: ConstrainedPosteriorMomentStatus::Available(law),
            ..self.clone()
        })
    }

    /// [`Self::under`] for covariances held as matrices, and the covariance `Σ + C` it is under.
    pub fn smoothing_corrected(
        &self,
        conditional: &Array2<f64>,
        correction: &Array2<f64>,
    ) -> Result<(Array2<f64>, Self), String> {
        let mut ambient = conditional + correction;
        gam_linalg::matrix::symmetrize_in_place(&mut ambient);
        let law = self.under(ambient.dot(&self.constraints.a.t()).view())?;
        Ok((ambient, law))
    }

    /// `D` and `Σ − DDᵀ`, `ambient` being the covariance `Σ` of this law's Gaussian: the part of
    /// a draw that the constraints move, and the covariance of the rest.
    ///
    /// The second is formed as a Gram. The variance of a coefficient the constraints pin is
    /// then a sum of small squares, where a difference would leave the rounding of `Σ`, of
    /// either sign (#2705). With `Σ = GGᵀ` the columns of `U = G⁻¹D` are orthonormal, so it is
    /// the Gram of `G(I − UUᵀ) = G − DUᵀ`.
    pub fn split(&self, ambient: &Array2<f64>) -> Result<(Array2<f64>, Array2<f64>), String> {
        let Some(correction) = self.correction()? else {
            return Ok((Array2::zeros((ambient.nrows(), 0)), ambient.clone()));
        };
        let factor = ambient
            .cholesky(faer::Side::Lower)
            .map_err(|error| format!("the covariance of a constrained posterior: {error:?}"))?
            .lower_triangular();
        let drawn = correction.drawn();
        let root = &factor - &drawn.dot(&forward_substitution_lower_matrix(&factor, &drawn).t());
        let mut rest = root.dot(&root.t());
        gam_linalg::matrix::symmetrize_in_place(&mut rest);
        Ok((drawn, rest))
    }

    /// The covariance of this posterior, `ambient` being that of its Gaussian.
    pub fn covariance(&self, ambient: &Array2<f64>) -> Result<Array2<f64>, String> {
        let (_, mut covariance) = self.split(ambient)?;
        if let Some(correction) = self.correction()? {
            covariance += &correction.moved.dot(&correction.moved.t());
            gam_linalg::matrix::symmetrize_in_place(&mut covariance);
        }
        Ok(covariance)
    }

    pub fn validate_for_dimension(&self, dimension: usize) -> Result<(), String> {
        let count = self.constraints.a.nrows();
        if self.constraints.a.ncols() != dimension
            || self.constraints.b.len() != count
            || self.mode.len() != dimension
        {
            return Err(format!(
                "constrained posterior of {dimension} coefficients has {:?} constraints with {} \
                 bounds and a mode of length {}",
                self.constraints.a.dim(),
                self.constraints.b.len(),
                self.mode.len()
            ));
        }
        let finite = |values: &mut dyn Iterator<Item = &f64>| values.all(|value| value.is_finite());
        if !finite(&mut self.mode.iter().chain(&self.constraints.a).chain(&self.constraints.b)) {
            return Err("constrained posterior geometry contains a non-finite value".to_string());
        }
        match &self.moment_status {
            ConstrainedPosteriorMomentStatus::Available(law) => {
                if law.center.len() != dimension
                    || law.normals.dim() != (dimension, count)
                    || !finite(&mut law.center.iter().chain(&law.normals))
                {
                    return Err(format!(
                        "constrained posterior of {dimension} coefficients under {count} \
                         constraints needs a finite centre and covariances, got lengths {} and {:?}",
                        law.center.len(),
                        law.normals.dim()
                    ));
                }
                law.correction.as_ref().map_or(Ok(()), |correction| {
                    let k = correction.lift.ncols();
                    let q = correction.spread.as_ref().map_or(k, |spread| spread.nrows());
                    let shaped = correction.lift.nrows() == dimension
                        && correction.moved.dim() == (dimension, k)
                        && correction.shift.len() == dimension
                        && correction.rows.iter().all(|&row| row < count)
                        && correction
                            .spread
                            .as_ref()
                            .is_none_or(|spread| spread.dim() == (q, q) && k == 2 * q);
                    let mut values = correction
                        .lift
                        .iter()
                        .chain(&correction.moved)
                        .chain(&correction.shift)
                        .chain(correction.spread.iter().flatten());
                    if shaped && finite(&mut values) {
                        Ok(())
                    } else {
                        Err(format!(
                            "the correction of a constrained posterior is not finite or its shapes \
                             disagree: lifts {:?} and {:?}, shift {}",
                            correction.lift.dim(),
                            correction.moved.dim(),
                            correction.shift.len()
                        ))
                    }
                })
            }
            ConstrainedPosteriorMomentStatus::Declined(decline) => {
                validate_decline(decline, dimension, count)
            }
            ConstrainedPosteriorMomentStatus::BoundaryApproximation { decline, approximation } => {
                validate_decline(decline, dimension, count)?;
                approximation.validate(dimension, count)?;
                if approximation.active_rows != decline.active_rows {
                    return Err(format!(
                        "boundary-mode approximation binds rows {:?} but its decline records {:?}",
                        approximation.active_rows, decline.active_rows
                    ));
                }
                Ok(())
            }
        }
    }
}

/// The moments of the draws of a Gaussian about `center` once they are moved to their nearest
/// feasible point, `None` where no constraint is near. `metric` is `ΣAᵀ` of the metric, and
/// `own` that of the Gaussian where it is a wider one.
fn constrained_correction(
    metric: ArrayView2<'_, f64>,
    own: Option<ArrayView2<'_, f64>>,
    center: &Array1<f64>,
    mode: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
) -> Result<Option<ConstrainedPosteriorCorrection>, String> {
    let expected = (mode.len(), constraints.a.nrows());
    if metric.dim() != expected || own.is_some_and(|own| own.dim() != expected) {
        return Err(format!(
            "constrained posterior: {:?} covariances with the constraint rows, expected {expected:?}",
            metric.dim()
        ));
    }
    let mut rows = rows_near(own.unwrap_or(metric), mode, constraints)?;
    for (row, _, column) in &mut rows {
        column.assign(&metric.column(*row));
    }
    // A draw does not move along a normal the metric gives no spread.
    rows.retain(|(row, _, column)| constraints.a.row(*row).dot(column) > 0.0);
    within_reach(rows, |near, others| {
        if near.is_empty() {
            return Ok(None);
        }
        let indices: Vec<usize> = near.iter().map(|(row, _, _)| *row).collect();
        let MetricBasis { lift: along, combination } = MetricBasis::new(near, constraints);
        // `Σ⁻¹B`, which reads the coordinates of a draw, and its covariances with the draw.
        let reading = constraints.a.select(Axis(0), &indices).t().dot(&combination);
        let (lift, spread, regression) = match own {
            None => (along.clone(), None, None),
            Some(own) => {
                let regression = own.select(Axis(1), &indices).dot(&combination);
                let mut covariance = reading.t().dot(&regression);
                gam_linalg::matrix::symmetrize_in_place(&mut covariance);
                let factor = cholesky_factor_in_place(covariance.view(), CholeskyGuard::FiniteStrict)
                    .ok_or("the smoothing-corrected covariance of the constraints is not definite")?;
                let drawn = forward_substitution_lower_matrix(&factor, &regression.t());
                let lift = concatenate![Axis(1), &drawn.t() - &along.dot(&factor), along];
                (lift, Some(factor), Some((own, regression)))
            }
        };
        let q = along.ncols();
        let face = ProjectedFace::new(constraints, &indices, center, along.view(), spread.clone());
        let width = face.widening()?;
        let mut moments = certified_moments(&NodeRule::new(face))?;
        if spread.is_some() {
            // The moments of the draw itself are the Gaussian's.
            moments.mean.slice_mut(s![..q]).fill(0.0);
            moments.covariance.slice_mut(s![..q, ..q]).assign(&Array2::eye(q));
        }
        let (variances, directions) = moments
            .covariance
            .eigh(faer::Side::Lower)
            .map_err(|error| format!("the moments of a constrained posterior: {error:?}"))?;
        // They are known to their accuracy only, so a small variance can come out negative.
        let deviations = variances.mapv(|variance| variance.max(0.0).sqrt());
        let correction = ConstrainedPosteriorCorrection {
            shift: lift.dot(&moments.mean),
            moved: lift.dot(&directions) * &deviations,
            lift,
            rows: indices,
            spread,
            nodes_per_replicate: moments.nodes_per_replicate,
        };
        let mean = center + &correction.shift;
        standardize_slack(others, &mean, constraints, |row, variance| {
            let Some((own, regression)) = &regression else {
                return variance.sqrt();
            };
            // The part of a normal along the moves is moved with them, and the rest keeps the
            // spread of the Gaussian.
            let normal = constraints.a.row(row);
            let part = along.t().dot(&normal);
            let rest = &normal - &reading.dot(&part);
            let spread = &own.column(row) - &regression.dot(&part);
            width * part.dot(&part).sqrt() + rest.dot(&spread).max(0.0).sqrt()
        })?;
        Ok(Some(correction))
    })
}

/// `(row index, standardized slack, Σ a_row)`.
type RowNearFace = (usize, f64, Array1<f64>);

/// The largest probability of an event that moves no moment by more than
/// [`MOMENT_RELATIVE_TOLERANCE`].
///
/// Where `P(|X| > t) ≤ 2 exp(−t²/2)`, an event of probability `δ` holds at most
/// `∫ min(δ, P(X² > s)) ds = δ·(2 + 2 ln(2/δ))` of `E X²`, and less of `E|X|`. The two
/// steps approach the root from below.
fn negligible_probability() -> f64 {
    let step =
        |probability: f64| MOMENT_RELATIVE_TOLERANCE / (2.0 + 2.0 * (2.0 / probability).ln());
    step(step(MOMENT_RELATIVE_TOLERANCE.powi(2)))
}

/// How many of `rows`, the nearest first, a law reaches: it violates any of the others
/// with no more than the [`negligible_probability`].
fn reached(rows: &[RowNearFace]) -> usize {
    let negligible = negligible_probability();
    let mut violated = 0.0;
    rows.iter()
        .rposition(|(_, slack, _)| {
            violated += (-0.5 * slack.max(0.0).powi(2)).exp();
            violated > negligible
        })
        .map_or(0, |last| last + 1)
}

/// The correction by the rows its own law reaches.
///
/// Moving a Gaussian to the nearest point of a convex set lengthens no distance, so a row's
/// value keeps the tail `exp(−t²/2)` around its mean, `t` in standard deviations of the
/// Gaussian. The mean of the law depends on the rows, and many of them together move it by
/// several of these, so the rows left out are judged again from the mean the others give.
///
/// `rows` start in the order of their distance from a feasible point. `correct` takes the
/// moments under the first of them and measures the others from the mean it finds.
fn within_reach(
    mut rows: Vec<RowNearFace>,
    correct: impl Fn(
        &[RowNearFace],
        &mut [RowNearFace],
    ) -> Result<Option<ConstrainedPosteriorCorrection>, String>,
) -> Result<Option<ConstrainedPosteriorCorrection>, String> {
    let mut near = reached(&rows);
    loop {
        let (taken, others) = rows.split_at_mut(near);
        let correction = correct(taken, others)?;
        let more = if correction.is_some() { reached(others) } else { 0 };
        if more == 0 {
            return Ok(correction);
        }
        near += more;
    }
}

/// Measure `rows` from `location` in units of `deviation`, which is given the row and its
/// variance `aᵀΣa`, and sort them.
fn standardize_slack(
    rows: &mut [RowNearFace],
    location: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
    deviation: impl Fn(usize, f64) -> f64,
) -> Result<(), String> {
    for (index, slack, sigma_row) in rows.iter_mut() {
        let row = constraints.a.row(*index);
        let distance = row.dot(location) - constraints.b[*index];
        *slack = distance / deviation(*index, row.dot(sigma_row));
        if !slack.is_finite() {
            return Err(format!("constraint row {index} produced a non-finite standardized slack"));
        }
    }
    rows.sort_by(|left, right| left.1.total_cmp(&right.1).then_with(|| left.0.cmp(&right.0)));
    Ok(())
}

/// The constraint rows with posterior spread, in the order of their distance from
/// `location`. `normals` is `ΣAᵀ`.
fn rows_near(
    normals: ArrayView2<'_, f64>,
    location: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
) -> Result<Vec<RowNearFace>, String> {
    let mut rows: Vec<RowNearFace> = constraints
        .a
        .outer_iter()
        .zip(normals.columns())
        .enumerate()
        .filter(|(_, (row, column))| row.dot(column) > 0.0)
        .map(|(index, (_, column))| (index, 0.0, column.to_owned()))
        .collect();
    standardize_slack(&mut rows, location, constraints, |_, variance| variance.sqrt())?;
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_math::probability::normal_cdf;
    use ndarray::array;

    /// A row close to the mean of the law enters although it is far from the mode: forty
    /// independent bounds move the mean of their sum by three standard deviations.
    #[test]
    fn a_row_the_law_moves_towards_is_taken_up() {
        const BOUNDS: usize = 40;
        let sum = Array2::from_elem((1, BOUNDS), -1.0);
        let rows = concatenate![Axis(0), Array2::<f64>::eye(BOUNDS), sum];
        let mut bounds = Array1::<f64>::zeros(BOUNDS + 1);
        // The sum of the moved coordinates has mean `40/√(2π) = 16.0`.
        bounds[BOUNDS] = -36.0;
        let constraints = LinearInequalityConstraints::new(rows, bounds).expect("rows");
        let center = Array1::<f64>::zeros(BOUNDS);
        let near = rows_near(constraints.a.t(), &center, &constraints).expect("the rows");
        assert_eq!(reached(&near), BOUNDS, "5.7 deviations from the mode");
        let law = ConstrainedPosteriorGeometry::new(
            constraints.clone(),
            center.clone(),
            center,
            constraints.a.t().to_owned(),
        )
        .expect("a law");
        let correction = law.correction().expect("moments").expect("near bounds");
        assert_eq!(correction.rows.len(), BOUNDS + 1);
    }

    /// Rising in both directions of a 2x2 table: four rows meet in one corner of the three
    /// contrasts they read, and none follows from the others. The isotonic regression of
    /// independent normals has means that change sign when the table is turned over, and the
    /// certified ones agree with those of draws.
    #[test]
    fn every_row_through_a_corner_counts() {
        let constraints = LinearInequalityConstraints::new(
            array![
                [-1.0, 1.0, 0.0, 0.0],
                [-1.0, 0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0, 1.0],
                [0.0, 0.0, -1.0, 1.0]
            ],
            Array1::zeros(4),
        )
        .expect("four rows");
        let zero = Array1::<f64>::zeros(4);
        let law = ConstrainedPosteriorGeometry::new(
            constraints.clone(),
            zero.clone(),
            zero,
            constraints.a.t().to_owned(),
        )
        .expect("a law");
        let correction = law.correction().expect("moments").expect("near rows");
        assert_eq!((correction.rows.len(), correction.lift.ncols()), (4, 3));
        let mean = law.posterior_mean().expect("a mean");
        assert!((mean[0] + mean[3]).abs() < 3e-3, "the ends mirror each other: {mean}");
        assert!(mean[1].abs() < 3e-3 && mean[2].abs() < 3e-3, "the middle stays: {mean}");
        let mut draws = Array2::<f64>::zeros((1 << 14, 4));
        let mut state = 5u64;
        draws.mapv_inplace(|_| {
            state = gam_linalg::utils::splitmix64_hash(state);
            let uniform = ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
            gam_math::probability::standard_normal_quantile(uniform).expect("a normal quantile")
        });
        law.project_draws(&Array2::eye(4), &mut draws).expect("projected draws");
        let least = draws.dot(&constraints.a.t()).fold(f64::INFINITY, |a, &b| a.min(b));
        assert!(least > -1e-8, "a draw violates a row by {least:e}");
        let drawn = draws.mean_axis(Axis(0)).expect("draws");
        for (mean, drawn) in mean.iter().zip(&drawn) {
            assert!((mean - drawn).abs() < 0.03, "{mean} against {drawn}");
        }
    }

    /// `E[Φ(aᵀβ)]` for `β₀ ≥ 0`. Given the draw `z` of `β₀`, `aᵀβ` is normal, so the
    /// reference is one integral over `z`.
    #[test]
    fn projected_lattice_nodes_integrate_a_functional_of_the_whole_vector() {
        let covariance = array![[0.40, 0.24], [0.24, 0.36]];
        let center = array![-0.10, 0.05];
        let slope = covariance[[1, 0]] / covariance[[0, 0]];
        let residual: f64 = covariance[[1, 1]] - slope * covariance[[0, 1]];
        let constraints =
            LinearInequalityConstraints::new(array![[1.0, 0.0]], array![0.0]).expect("one bound");
        let law = ConstrainedPosteriorGeometry::new(
            constraints.clone(),
            array![0.0, 0.05 + 0.10 * slope],
            center.clone(),
            covariance.dot(&constraints.a.t()),
        )
        .expect("a law");
        let contrast = array![0.70, 0.30];
        let spread = contrast[1] * residual.sqrt();
        let nodes = 4000;
        let step = 16.0 / f64::from(nodes);
        let expected: f64 = (0..=nodes)
            .map(|index| {
                let z = -8.0 + step * f64::from(index);
                let first = f64::max(center[0] + covariance[[0, 0]].sqrt() * z, 0.0);
                let second = center[1] + slope * (first - center[0]);
                let location = contrast[0] * first + contrast[1] * second;
                step * gam_math::probability::normal_pdf(z)
                    * normal_cdf(location / (1.0 + spread * spread).sqrt())
            })
            .sum();
        let precision = covariance
            .cholesky(faer::Side::Lower)
            .expect("a positive definite covariance")
            .solve_mat(&Array2::eye(2));
        let (drawn, rest) = law.split(&covariance).expect("both parts");
        assert_eq!(drawn.ncols(), 1);
        let rest = array![[rest[[0, 0]].sqrt()], [rest[[1, 1]].sqrt()]];
        let factor = concatenate![Axis(1), drawn, rest];
        let lattice = NormalLattice::new(2, 8);
        let mean = (0..lattice.replicates())
            .map(|replicate| {
                let mut draws = lattice.nodes(replicate, 0..1 << 12).dot(&factor.t()) + &center;
                law.project_draws(&precision, &mut draws).expect("projected nodes");
                assert!(draws.column(0).iter().all(|&value| value >= 0.0), "a node off the bound");
                draws.dot(&contrast).mapv(normal_cdf).mean().expect("nodes")
            })
            .sum::<f64>()
            / lattice.replicates() as f64;
        assert!((mean - expected).abs() < 1e-3, "{mean} against {expected}");
    }

    /// The centre lies twelve standard deviations outside the bound, so every draw moves to it,
    /// and the other coefficient keeps the variance it has given this one.
    #[test]
    fn a_pinned_coefficient_has_no_negative_variance_2705() {
        let covariance = array![[4.0e-2, 6.0e-3], [6.0e-3, 9.0e-2]];
        let constraints =
            LinearInequalityConstraints::new(array![[1.0, 0.0]], array![0.0]).expect("one bound");
        let law = ConstrainedPosteriorGeometry::new(
            constraints.clone(),
            array![0.0, 0.5 + 12.0 * 0.2 * 0.15],
            array![-12.0 * 0.2, 0.5],
            covariance.dot(&constraints.a.t()),
        )
        .expect("a law");
        let published = law.covariance(&covariance).expect("a covariance");
        assert!((0.0..1e-12).contains(&published[[0, 0]]), "{published}");
        let left = covariance[[1, 1]] - covariance[[0, 1]].powi(2) / covariance[[0, 0]];
        assert!((published[[1, 1]] - left).abs() < 1e-12, "{published} against {left}");
    }
}
