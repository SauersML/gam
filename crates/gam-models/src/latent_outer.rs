//! Latent coordinates of a Gaussian response, by REML.
//!
//! Each row of `y` is read as a smooth function of an unobserved point: `y ≈ Φ(t)·B` with `Φ` the
//! Duchon basis on the given centers. The rows of `t` minimize the REML score of that fit, with the
//! smoothing parameter and the coefficients at their optimum for every `t`.

use gam_geometry::{
    GeometryResult, ManifoldSpec, RiemannianManifold, RiemannianObjective, RiemannianTrustRegion,
    SPECTRAL_SEED_NEIGHBORS, ValueBand, laplacian_eigenmap_coords,
};
use gam_problem::EstimationError;
use gam_solve::gaussian_reml::{
    GaussianRemlMultiResult, gaussian_reml_multi_closed_form_backward_from_fit,
    gaussian_reml_multi_closed_form_with_cache,
};
use gam_terms::basis::FixedDuchonBasis;
use gam_terms::basis::input_loc_derivatives::contract_input_loc_gradient;
use gam_terms::latent::{
    AuxPriorFamily, LatentAuxStrengthState, ValidatedDimSelectionPrecisions, aux_prior_targets,
    latent_aux_prior_stats,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

/// Where every row of the latent lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LatentSpace {
    Euclidean,
    /// One circle per axis, in radians.
    Torus,
    /// The unit sphere of the coordinate space.
    Sphere,
}

impl LatentSpace {
    pub fn from_name(name: &str, dim: usize) -> Result<Self, EstimationError> {
        let invalid = |message: String| Err(EstimationError::InvalidInput(message));
        match name {
            "euclidean" => Ok(Self::Euclidean),
            "torus" => Ok(Self::Torus),
            "circle" if dim == 1 => Ok(Self::Torus),
            "circle" => invalid(format!(
                "a circle has one coordinate, the centers have {dim}; use \"torus\" for one circle \
                 per coordinate"
            )),
            "sphere" if dim >= 2 => Ok(Self::Sphere),
            "sphere" => invalid("a sphere needs centers with at least two coordinates".to_string()),
            other => invalid(format!(
                "unknown latent manifold {other:?}; expected euclidean, circle, torus or sphere"
            )),
        }
    }

    fn manifold(self, rows: usize, dim: usize) -> GeometryResult<Box<dyn RiemannianManifold>> {
        let manifold = match self {
            Self::Euclidean => ManifoldSpec::Euclidean { dim: rows * dim },
            Self::Torus => ManifoldSpec::Torus { dim: rows * dim },
            Self::Sphere => ManifoldSpec::Product { parts: vec![
                ManifoldSpec::Sphere {
                    intrinsic_dim: dim - 1,
                };
                rows
            ] },
        };
        manifold.build()
    }
}

/// A Gaussian prior that pulls `t` towards its regression on observed covariates.
pub struct AuxPrior {
    pub u: Array2<f64>,
    pub family: AuxPriorFamily,
    /// The prior precision; its REML value at every `t` when absent.
    pub strength: Option<f64>,
}

pub struct LatentGaussianReml {
    y: Array2<f64>,
    centers: Array2<f64>,
    basis: FixedDuchonBasis,
    penalty: Array2<f64>,
    space: LatentSpace,
    pub weights: Option<Array1<f64>>,
    pub aux: Option<AuxPrior>,
    /// The precision of a zero-mean Gaussian prior on each coordinate of `t`.
    pub dim_selection: Option<ValidatedDimSelectionPrecisions>,
}

/// The fit at one latent, its `reml_score` with the priors on `t` in it.
struct FitAt {
    fit: GaussianRemlMultiResult,
    aux_strength: Option<LatentAuxStrengthState>,
    gradient: Array2<f64>,
}

/// The first-order certificate of a latent solve: `scaled = gradient_norm / max(reference, 1)`
/// against `tolerance`. `reference` is the gradient norm at the start of the solve, or the one that
/// a resumed solve carries, so that a solve split across calls is judged by one test (#954).
#[derive(Clone, Copy, Debug)]
pub struct LatentStationarity {
    pub gradient_norm: f64,
    pub reference: f64,
    pub scaled: f64,
    pub tolerance: f64,
    pub iterations: usize,
}

pub struct LatentOptimum {
    pub fit: GaussianRemlMultiResult,
    pub aux_strength: Option<LatentAuxStrengthState>,
    pub t: Array2<f64>,
    pub stationarity: LatentStationarity,
}

#[derive(Debug)]
pub enum LatentOptimizeError {
    Estimation(EstimationError),
    /// The solve ended away from a stationary point, so there is no fit. Starting again from
    /// `checkpoint` with `stationarity.reference` goes on with the same solve.
    NotStationary {
        stationarity: LatentStationarity,
        reml_score: f64,
        checkpoint: Array2<f64>,
    },
}

impl From<EstimationError> for LatentOptimizeError {
    fn from(error: EstimationError) -> Self {
        Self::Estimation(error)
    }
}

impl LatentGaussianReml {
    /// `centers` and `m` fix the decoder's Duchon basis and its penalty.
    pub fn new(
        y: Array2<f64>,
        centers: Array2<f64>,
        m: usize,
        space: LatentSpace,
    ) -> Result<Self, EstimationError> {
        let period = (space == LatentSpace::Torus).then_some(std::f64::consts::TAU);
        let periods = vec![period; centers.ncols()];
        let basis = FixedDuchonBasis::new(centers.view(), m, &periods, None, None)?;
        Ok(Self {
            y,
            penalty: basis.penalty()?,
            basis,
            centers,
            space,
            weights: None,
            aux: None,
            dim_selection: None,
        })
    }

    fn fit_at(&self, t: ArrayView2<'_, f64>) -> Result<FitAt, EstimationError> {
        let design = self.basis.design(t)?;
        let weights = self.weights.as_ref().map(|weights| weights.view());
        let mut fit = gaussian_reml_multi_closed_form_with_cache(
            design.view(),
            self.y.view(),
            self.penalty.view(),
            weights,
            None,
            None,
        )?;
        let backward = gaussian_reml_multi_closed_form_backward_from_fit(
            design.view(),
            self.y.view(),
            self.penalty.view(),
            weights,
            &fit,
            0.0,
            None,
            None,
            1.0,
            0.0,
        )?;
        let flat = contract_input_loc_gradient(backward.grad_x.view(), &self.basis.partials(t, 1)?)?;
        let mut gradient = flat
            .into_shape_with_order(t.dim())
            .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
        let mut aux_strength = None;
        if let Some(aux) = &self.aux {
            let prior = latent_aux_prior_stats(t, aux.u.view(), aux.family, aux.strength)
                .map_err(EstimationError::InvalidInput)?;
            // The targets are a linear projection of `t`, so the gradient projects the residual.
            let residual = &t - &prior.targets;
            let projected = aux_prior_targets(residual.view(), aux.u.view(), aux.family)
                .map_err(EstimationError::InvalidInput)?;
            gradient.scaled_add(prior.strength.mu, &(residual - projected));
            fit.reml_score += prior.score;
            aux_strength = Some(prior.strength);
        }
        if let Some(precisions) = &self.dim_selection {
            fit.reml_score += precisions
                .prior_score(t)
                .map_err(EstimationError::InvalidInput)?;
            gradient += &(&t * precisions.physical());
        }
        if !(fit.reml_score.is_finite() && gradient.iter().all(|slope| slope.is_finite())) {
            return Err(EstimationError::InvalidInput(
                "the latent REML score or its gradient is not finite".to_string(),
            ));
        }
        Ok(FitAt {
            fit,
            aux_strength,
            gradient,
        })
    }

    /// Coordinates read off the leading Laplacian eigenmaps of the responses, which follow a curve
    /// or a surface up to the smooth reparametrization that the decoder is free in.
    fn spectral_start(&self) -> Result<Array2<f64>, EstimationError> {
        let (rows, dim) = (self.y.nrows(), self.centers.ncols());
        let eigenmaps = |modes: usize| {
            laplacian_eigenmap_coords(self.y.view(), modes, SPECTRAL_SEED_NEIGHBORS).map_err(
                |reason| {
                    EstimationError::InvalidInput(format!(
                        "the responses give the latent no start: {reason}. Pass a start `t`"
                    ))
                },
            )
        };
        match self.space {
            LatentSpace::Sphere => Err(EstimationError::InvalidInput(
                "a latent on the sphere needs a start `t`".to_string(),
            )),
            LatentSpace::Euclidean => {
                let mut t = eigenmaps(dim)?;
                for (mut coordinate, centers) in t.columns_mut().into_iter().zip(self.centers.columns())
                {
                    let low = centers.iter().copied().fold(f64::INFINITY, f64::min);
                    let high = centers.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    coordinate.mapv_inplace(|unit| low + unit * (high - low));
                }
                Ok(t)
            }
            // The two leading modes of a circle are its cosine and sine, up to a rotation.
            LatentSpace::Torus => {
                let mut modes = eigenmaps(2 * dim)?;
                for mut mode in modes.axis_iter_mut(Axis(1)) {
                    let center = mode.sum() / rows as f64;
                    mode -= center;
                }
                Ok(Array2::from_shape_fn((rows, dim), |(row, axis)| {
                    modes[[row, 2 * axis + 1]].atan2(modes[[row, 2 * axis]])
                }))
            }
        }
    }

    /// Minimizes the score from `t`, or from a start read off the responses.
    pub fn optimize(
        &self,
        t: Option<Array2<f64>>,
        trust_region: &RiemannianTrustRegion,
        stationarity_reference: Option<f64>,
    ) -> Result<LatentOptimum, LatentOptimizeError> {
        let shape = (self.y.nrows(), self.centers.ncols());
        let start = match t {
            Some(t) if t.dim() != shape => {
                return Err(EstimationError::InvalidInput(format!(
                    "t has shape {:?}, but y has {} rows and the centers {} coordinates",
                    t.dim(),
                    shape.0,
                    shape.1
                ))
                .into());
            }
            // Rows at one point have one decoder row between them: the score is flat in all of
            // them, and the solve would certify the start.
            Some(t) if t.rows().into_iter().all(|row| row == t.row(0)) => {
                return Err(EstimationError::InvalidInput(
                    "every row of t is the same point; a start has to spread the rows".to_string(),
                )
                .into());
            }
            Some(t) => t,
            None => self.spectral_start()?,
        };
        let start = start.as_standard_layout();
        // A start without a fit is an error; a trial point without one is only a rejected step.
        self.fit_at(start.view())?;
        let geometry = |error: gam_geometry::GeometryError| {
            EstimationError::InvalidInput(error.to_string())
        };
        let manifold = self.space.manifold(shape.0, shape.1).map_err(geometry)?;
        let mut objective = Objective {
            problem: self,
            roundoff: 0.0,
        };
        let termination = RiemannianTrustRegion {
            stationarity_reference,
            ..trust_region.clone()
        }
        .minimize_reporting_termination(
            manifold.as_ref(),
            &mut objective,
            ArrayView1::from(start.as_slice().expect("the start is in row order")),
        )
        .map_err(geometry)?;
        let stationarity = LatentStationarity {
            gradient_norm: termination.residual * termination.stationarity_reference.max(1.0),
            reference: termination.stationarity_reference,
            scaled: termination.residual,
            tolerance: termination.tolerance,
            iterations: termination.iterations,
        };
        let t = objective.rows(termination.point.view()).to_owned();
        let FitAt {
            fit, aux_strength, ..
        } = self.fit_at(t.view())?;
        if !(stationarity.scaled <= stationarity.tolerance) {
            return Err(LatentOptimizeError::NotStationary {
                stationarity,
                reml_score: fit.reml_score,
                checkpoint: t,
            });
        }
        Ok(LatentOptimum {
            fit,
            aux_strength,
            t,
            stationarity,
        })
    }
}

struct Objective<'a> {
    problem: &'a LatentGaussianReml,
    /// The error bound of the last value.
    roundoff: f64,
}

impl Objective<'_> {
    fn rows<'p>(&self, point: ArrayView1<'p, f64>) -> ArrayView2<'p, f64> {
        point
            .into_shape_with_order((self.problem.y.nrows(), self.problem.centers.ncols()))
            .expect("the manifold has one coordinate per latent coordinate")
    }
}

impl RiemannianObjective for Objective<'_> {
    fn value_gradient(
        &mut self,
        point: ArrayView1<'_, f64>,
    ) -> GeometryResult<(f64, Array1<f64>)> {
        Ok(match self.problem.fit_at(self.rows(point)) {
            Ok(at) => {
                self.roundoff = at.fit.reml_score_roundoff.unwrap_or(f64::INFINITY);
                (at.fit.reml_score, Array1::from_iter(at.gradient.iter().copied()))
            }
            Err(_) => {
                self.roundoff = f64::INFINITY;
                (f64::INFINITY, Array1::zeros(point.len()))
            }
        })
    }

    /// The deviances of a close fit cancel, so the score carries far more than its own rounding.
    fn value_band(&self) -> ValueBand {
        ValueBand {
            absolute: self.roundoff,
            ..ValueBand::representation()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::{PI, TAU};

    /// Rows whose leading two columns trace the unit circle, with their angles.
    fn circle(rows: usize) -> (Array1<f64>, LatentGaussianReml) {
        let angle = Array1::from_shape_fn(rows, |i| -PI + (i as f64 + 0.5) / rows as f64 * TAU);
        let y = Array2::from_shape_fn((rows, 5), |(row, column)| match column {
            0 => angle[row].cos(),
            1 => angle[row].sin(),
            _ => 0.01 * ((row as f64 + 1.3) * (column as f64 + 0.7)).sin(),
        });
        let centers = Array2::from_shape_fn((12, 1), |(i, _)| -PI + i as f64 / 12.0 * TAU);
        let problem = LatentGaussianReml::new(y, centers, 2, LatentSpace::Torus)
            .expect("the circle problem");
        (angle, problem)
    }

    fn trust_region(max_iter: usize) -> RiemannianTrustRegion {
        RiemannianTrustRegion {
            max_iter,
            grad_tol: 1e-8,
            ..RiemannianTrustRegion::default()
        }
    }

    /// #876: the start read off the responses spreads the rows around the circle, and the solve
    /// recovers the angle up to the circle's rotation and reflection.
    #[test]
    fn the_circle_is_recovered() {
        let (angle, problem) = circle(40);
        let optimum = problem
            .optimize(None, &trust_region(200), None)
            .expect("a certified latent");
        assert!(optimum.stationarity.scaled <= optimum.stationarity.tolerance);
        let resultant = |sign: f64| {
            let offsets = &optimum.t.column(0) * sign - &angle;
            offsets.mapv(f64::cos).sum().hypot(offsets.mapv(f64::sin).sum()) / 40.0
        };
        assert!(resultant(1.0).max(resultant(-1.0)) > 0.95);
        let residual = &problem.y - &optimum.fit.fitted;
        assert!(residual.iter().map(|gap| gap * gap).sum::<f64>() < 0.1 * 40.0);
    }

    /// #954: resuming from the checkpoint of a solve that was cut short certifies on the scale of
    /// the first leg.
    #[test]
    fn a_solve_cut_short_resumes_on_its_own_scale() {
        let (_, problem) = circle(40);
        let Err(LatentOptimizeError::NotStationary {
            stationarity,
            checkpoint,
            ..
        }) = problem.optimize(None, &trust_region(1), None)
        else {
            panic!("one iteration does not certify the circle");
        };
        assert!(stationarity.scaled > stationarity.tolerance);
        assert_eq!(stationarity.iterations, 1);
        let resumed = problem
            .optimize(
                Some(checkpoint),
                &trust_region(200),
                Some(stationarity.reference),
            )
            .expect("the resumed solve certifies");
        assert_eq!(
            resumed.stationarity.reference.to_bits(),
            stationarity.reference.to_bits()
        );
    }

    #[test]
    fn a_given_start_is_used_as_it_is_or_refused() {
        let (_, problem) = circle(40);
        let start = Array2::from_shape_fn((40, 1), |(i, _)| -3.0 + 6.0 * i as f64 / 40.0);
        let Err(LatentOptimizeError::NotStationary { checkpoint, .. }) =
            problem.optimize(Some(start.clone()), &trust_region(0), None)
        else {
            panic!("this start is not stationary");
        };
        assert_eq!(checkpoint, start);
        for refused in [Array2::zeros((40, 1)), Array2::zeros((39, 1))] {
            assert!(matches!(
                problem.optimize(Some(refused), &trust_region(9), None),
                Err(LatentOptimizeError::Estimation(_))
            ));
        }
    }

    /// #2833: with every prior on `t`, the gradient is the derivative of the reported score.
    #[test]
    fn the_gradient_is_the_derivative_of_the_score() {
        for (rows, dim, count, outputs, space) in [
            (12, 1, 5, 1, LatentSpace::Euclidean),
            (20, 1, 8, 2, LatentSpace::Torus),
            (24, 2, 9, 1, LatentSpace::Euclidean),
            (24, 2, 9, 2, LatentSpace::Torus),
        ] {
            let t = Array2::from_shape_fn((rows, dim), |(i, a)| {
                0.5 + 0.38 * (((i * dim + a + 1) as f64) * 1.731).sin()
            });
            let centers = Array2::from_shape_fn((count, dim), |(i, a)| {
                0.5 + 0.44 * (((i * dim + a + 1) as f64) * 2.317).sin()
            });
            let y = Array2::from_shape_fn((rows, outputs), |(i, a)| {
                (3.0 * t[[i, 0]]).sin() + 0.3 * ((i + 1) as f64 * (a + 2) as f64 * 2.13).sin()
            });
            let log_precision = Array1::from_shape_fn(dim, |a| 0.3 - a as f64);
            for with_priors in [false, true] {
                let problem = LatentGaussianReml {
                    weights: Some(Array1::from_shape_fn(rows, |i| 1.0 + 0.4 * (i as f64).cos())),
                    aux: with_priors.then(|| AuxPrior {
                        u: Array2::from_shape_fn((rows, 2), |(i, a)| {
                            ((i * 2 + a) as f64 * 0.77).cos()
                        }),
                        family: AuxPriorFamily::Ridge,
                        strength: None,
                    }),
                    dim_selection: with_priors.then(|| {
                        ValidatedDimSelectionPrecisions::new(log_precision.view(), dim)
                            .expect("finite precisions")
                    }),
                    ..LatentGaussianReml::new(y.clone(), centers.clone(), 2, space)
                        .expect("the problem")
                };
                let gradient = problem.fit_at(t.view()).expect("the fit").gradient;
                let h = 1e-5;
                let difference = Array2::from_shape_fn(t.dim(), |at| {
                    let score = |step: f64| {
                        let mut moved = t.clone();
                        moved[at] += step;
                        problem.fit_at(moved.view()).expect("the fit").fit.reml_score
                    };
                    (score(h) - score(-h)) / (2.0 * h)
                });
                let norm = |values: &Array2<f64>| values.iter().map(|v| v * v).sum::<f64>().sqrt();
                let error = norm(&(&gradient - &difference));
                assert!(
                    error <= 1e-4 * (1.0 + norm(&difference)),
                    "{rows} rows, {dim} coordinates, {space:?}, priors {with_priors}: {error}"
                );
            }
        }
    }
}
