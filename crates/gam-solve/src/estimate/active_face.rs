//! Degrees of freedom of a mode that inequality constraints hold on a face.
//!
//! While its active rows stay active, such a mode answers the right-hand side of the
//! normal equations through `Z(ZᵀHZ)⁻¹Zᵀ`, where `Z` spans the directions those rows
//! leave free, and not through `H⁻¹`. Its influence matrix and its effective degrees
//! of freedom are those of the fit on the face. The unconstrained trace also counts
//! the directions the constraints took away, so `σ̂² = RSS/(n − edf)` read from it is
//! biased upward (Meyer and Woodroofe 2000).

use super::optimizer::InferenceHessianFactor;
use super::*;
use gam_linalg::faer_ndarray::FaerSvd;
use gam_linalg::matrix::SymmetricMatrix;
use gam_linalg::roundoff::{accumulation_growth, resolved_singular_count};
use ndarray::ArrayView2;

pub(crate) struct ActiveFace {
    /// `Z`: orthonormal columns in the transformed basis.
    free: Array2<f64>,
    /// `ZᵀHZ`.
    hessian: SymmetricMatrix,
    /// `None` where the active rows leave no direction free.
    factor: Option<InferenceHessianFactor>,
}

/// A root of `ZᵀSZ` for a penalty `S = rootᵀ·root`, where `free` holds the rows of `Z` that belong to
/// the penalty's coefficients: one row for each singular direction of `root·Z` above the rounding of
/// that product. A penalty the active rows hold at zero has none.
pub fn penalty_root_on_face(
    root: ArrayView2<'_, f64>,
    free: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, EstimationError> {
    let restricted = root.dot(&free);
    let (rows, cols) = restricted.dim();
    if restricted.is_empty() {
        return Ok(Array2::zeros((0, cols)));
    }
    let norm = |matrix: ArrayView2<'_, f64>| matrix.iter().map(|v| v * v).sum::<f64>().sqrt();
    let formation = accumulation_growth(root.ncols()) * norm(root) * norm(free);
    let (_, singular, directions) = restricted
        .svd(false, true)
        .map_err(EstimationError::LinearSystemSolveFailed)?;
    let rank = resolved_singular_count(&singular, rows, cols, formation);
    let directions = directions.expect("the SVD was asked for its right factor");
    Ok(Array2::from_shape_fn((rank, cols), |(i, j)| singular[i] * directions[[i, j]]))
}

impl ActiveFace {
    /// The face that leaves the orthonormal columns of `free` free, for the penalized Hessian
    /// `hessian` with a penalty of rank `penalty_rank`, all in the transformed basis.
    pub(crate) fn along(
        free: Array2<f64>,
        hessian: &SymmetricMatrix,
        penalty_rank: usize,
        observations: usize,
    ) -> Result<Self, EstimationError> {
        let mut hessian = free.t().dot(&hessian.dot_matrix(&free));
        gam_linalg::matrix::symmetrize_in_place(&mut hessian);
        let hessian = SymmetricMatrix::Dense(hessian);
        let factor = if free.ncols() == 0 {
            None
        } else {
            Some(InferenceHessianFactor::new(&hessian, observations, penalty_rank)?)
        };
        Ok(Self {
            free,
            hessian,
            factor,
        })
    }

    /// `Z(ZᵀHZ)⁻¹Zᵀ·B`.
    pub(crate) fn solve(
        &self,
        rhs: &Array2<f64>,
        label: &str,
    ) -> Result<Array2<f64>, EstimationError> {
        let Some(factor) = &self.factor else {
            return Ok(Array2::zeros((self.free.nrows(), rhs.ncols())));
        };
        let solution = factor.certified_solve(&self.hessian, &self.free.t().dot(rhs), label)?;
        Ok(self.free.dot(&solution))
    }

    /// The EDF bundle of the fit on the face, for the penalties `H` carries and
    /// their stacked root `joint_root`.
    pub(crate) fn edf_bundle(
        &self,
        penalties: &[CanonicalPenalty],
        joint_root: &Array2<f64>,
        lambdas: &Array1<f64>,
        data_curvature_is_nonnegative: bool,
    ) -> Result<EdfBundle, EstimationError> {
        let roots = penalties
            .iter()
            .map(|penalty| {
                let free = self.free.slice(s![penalty.col_range.clone(), ..]);
                penalty_root_on_face(penalty.root.view(), free)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let ranks: Vec<usize> = roots.iter().map(Array2::nrows).collect();
        let structural = EdfRankBound::Certified(EdfRankCertificate::Structural);
        let (Some(factor), SymmetricMatrix::Dense(hessian)) = (&self.factor, &self.hessian) else {
            let zeros = vec![0.0; penalties.len()];
            let bounds = vec![structural; penalties.len()];
            return penalized_edf_bundle_within_bands(&zeros, &zeros, &bounds, &ranks, 0, 0.0);
        };
        let (traces, bands) = factor.penalty_block_traces(
            &self.hessian,
            roots.iter().map(|root| root.t().to_owned()),
            lambdas,
        )?;
        let bounds = roots
            .iter()
            .zip(lambdas)
            .map(|(root, &lambda)| {
                if data_curvature_is_nonnegative {
                    return Ok(structural.clone());
                }
                numerical_rank_bound(
                    hessian.view(),
                    (root.t().dot(root) * lambda).view(),
                    0,
                    gam_runtime::resource::MemoryGovernor::global(),
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let directions = self.free.ncols();
        let joint_rank = penalty_root_on_face(joint_root.view(), self.free.view())?.nrows();
        let (coefficients, nullity) =
            factor.edf_dimensions(directions, directions.saturating_sub(joint_rank) as f64);
        penalized_edf_bundle_within_bands(&traces, &bands, &bounds, &ranks, coefficients, nullity)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constrained_posterior::ConstrainedPosteriorGeometry;
    use gam_problem::{InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};
    use gam_terms::smooth::BlockwisePenalty;
    use ndarray::array;

    /// The fit of `y` on the columns of `x`, the second under a ridge and the third
    /// under `sign·β₂ ≥ 0`.
    fn bounded_fit(
        x: &Array2<f64>,
        y: &Array1<f64>,
        family: LikelihoodSpec,
        sign: f64,
    ) -> UnifiedFitResult {
        let bound = gam_problem::LinearInequalityConstraints::new(
            array![[0.0, 0.0, sign]],
            array![0.0],
        )
        .expect("one bound on one coefficient");
        fit_columns(x, y, family, Some(bound))
    }

    /// The fit of `y` on the columns of `x`, the second under a ridge.
    fn fit_columns(
        x: &Array2<f64>,
        y: &Array1<f64>,
        family: LikelihoodSpec,
        linear_constraints: Option<gam_problem::LinearInequalityConstraints>,
    ) -> UnifiedFitResult {
        let options = FitOptions {
            max_iter: 200,
            tol: 1e-10,
            nullspace_dims: vec![0],
            linear_constraints,
            ..FitOptions::default()
        };
        fit_gamwith_heuristic_log_lambdas(
            x.clone(),
            y.view(),
            Array1::ones(y.len()).view(),
            Array1::zeros(y.len()).view(),
            &[BlockwisePenalty::new(1..2, array![[1.0]])],
            None,
            family,
            &options,
        )
        .expect("a fit of a few columns")
    }

    /// The mode of a bounded fit. Its published coefficients are the posterior mean, which lies
    /// inside every bound.
    fn mode(fit: &UnifiedFitResult) -> &Array1<f64> {
        &posterior(fit).mode
    }

    fn posterior(fit: &UnifiedFitResult) -> &ConstrainedPosteriorGeometry {
        let geometry = fit.geometry.as_ref().expect("a fit with inference has a geometry");
        geometry.constrained_posterior.as_ref().expect("a bounded fit has its posterior")
    }

    /// The fit of a line to 40 rows around one with this `slope`, whose error is 0.05. The slope
    /// has a ridge and may not be negative, and its covariate is `unit` times larger.
    fn slope_fit(slope: f64, unit: f64) -> Result<UnifiedFitResult, String> {
        let n = 40;
        let covariate = |i: usize| (3.0 * i as f64).sin();
        let x = Array2::from_shape_fn((n, 2), |(i, j)| {
            if j == 0 { 1.0 } else { unit * covariate(i) }
        });
        let y = Array1::from_shape_fn(n, |i| {
            1.0 + slope * covariate(i) + 0.3 * (1.7 * (i * i) as f64).sin()
        });
        let bound =
            gam_problem::LinearInequalityConstraints::new(array![[0.0, 1.0]], array![0.0])
                .expect("one bound on one coefficient");
        let options = FitOptions {
            max_iter: 200,
            tol: 1e-10,
            nullspace_dims: vec![0],
            linear_constraints: Some(bound),
            ..FitOptions::default()
        };
        fit_gamwith_heuristic_log_lambdas(
            x,
            y.view(),
            Array1::ones(n).view(),
            Array1::zeros(n).view(),
            &[BlockwisePenalty::new(1..2, array![[1.0]])],
            None,
            LikelihoodSpec::new(
                ResponseFamily::Gaussian,
                InverseLink::Standard(StandardLink::Identity),
            ),
            &options,
        )
        .map_err(|error| error.to_string())
    }

    /// A covariate in base pairs has coefficients of about 1e-9. Three standard errors above its
    /// bound such a coefficient is free, and one that the data put five below it is on it, as in
    /// any other unit.
    #[test]
    fn the_units_of_a_covariate_do_not_decide_whether_its_bound_holds() {
        for (slope, free) in [(0.25, true), (-0.15, false)] {
            let fit = |unit: f64| slope_fit(slope, unit).expect("a bounded fit");
            let (plain, large) = (fit(1.0), fit(1e8));
            for (fit, unit) in [(&plain, 1.0), (&large, 1e8)] {
                let bounds = posterior(fit).binding().1.len();
                assert_eq!(bounds, usize::from(!free), "slope {slope} in units of {unit:e}");
            }
            let edf = |fit: &UnifiedFitResult| fit.edf_total().expect("the fit publishes its EDF");
            assert_eq!(edf(&plain) > 1.5, free, "slope {slope}: EDF {}", edf(&plain));
            assert!(
                (edf(&large) - edf(&plain)).abs() < 1e-4,
                "slope {slope}: EDF {} in large units, {} in plain ones",
                edf(&large),
                edf(&plain)
            );
            let criterion = |fit: &UnifiedFitResult| fit.reml_score().expect("the criterion");
            assert!(
                (criterion(&large) - criterion(&plain)).abs() < 1e-6,
                "slope {slope}: criterion {} in large units, {} in plain ones",
                criterion(&large),
                criterion(&plain)
            );
            let error = |fit: &UnifiedFitResult| {
                fit.beta_standard_errors_corrected().expect("corrected standard errors")[1]
            };
            for (what, plain, large) in [
                ("coefficient", plain.beta_flat()[1], large.beta_flat()[1]),
                ("corrected standard error", error(&plain), error(&large)),
            ] {
                assert!(
                    (large * 1e8 / plain - 1.0).abs() < 1e-4,
                    "slope {slope}: {what} {large} in large units, {plain} in plain ones"
                );
            }
        }
    }

    /// Near its bound a slope's ridge has a criterion that is nearly level towards an infinite
    /// strength. The units of the covariate do not decide where the search for the strength ends,
    /// from two errors of the slope below the bound to three above it.
    #[test]
    fn the_units_of_a_covariate_do_not_decide_the_ridge_of_a_slope_near_its_bound() {
        let fit = |slope: f64, unit: f64| {
            let fit = slope_fit(slope, unit)?;
            let edf = fit.edf_total().expect("the fit publishes its EDF");
            Ok::<_, String>((edf, unit * fit.beta_flat()[1]))
        };
        let mut apart = Vec::new();
        for slope in (-2..=10).map(|step| 0.02 * step as f64) {
            let plain = fit(slope, 1.0).expect("a bounded fit");
            for unit in [1e-8, 1e4, 1e6, 1e8] {
                let other = fit(slope, unit);
                let same = other.as_ref().is_ok_and(|other| {
                    (other.0 - plain.0).abs() < 1e-3 && (other.1 / plain.1 - 1.0).abs() < 1e-3
                });
                if !same {
                    apart.push(format!("slope {slope:.2}: {plain:?} and {other:?} at {unit:e}"));
                }
            }
        }
        assert!(apart.is_empty(), "EDF and coefficient by unit:\n{}", apart.join("\n"));
    }

    /// A slope that may not rise under counts that do is zero, and what is left of the model
    /// has an intercept, so it fits the total of the counts. The curvature at the fit without
    /// the bound, thousands of standard deviations away, would miss it.
    #[test]
    fn a_bound_far_from_the_free_fit_keeps_the_total_of_the_counts() {
        let n = 400;
        let x = Array2::from_shape_fn((n, 3), |(i, j)| match j {
            0 => 1.0,
            1 => (3.0 * i as f64).sin(),
            _ => 2.0 * i as f64 / (n - 1) as f64 - 1.0,
        });
        let y = Array1::from_shape_fn(n, |i| {
            (1.5 + 0.3 * x[[i, 1]] + 1.5 * x[[i, 2]]).exp().round()
        });
        let family =
            LikelihoodSpec::new(ResponseFamily::Poisson, InverseLink::Standard(StandardLink::Log));
        let fit = bounded_fit(&x, &y, family, -1.0);
        let mode = mode(&fit);
        assert_eq!(mode[2], 0.0, "the slope sits on its bound");
        assert!(fit.beta_flat()[2] < 0.0, "its posterior mean lies inside");
        let total = x.dot(mode).mapv(f64::exp).sum();
        assert!((total / y.sum() - 1.0).abs() < 1e-6, "{total} against {}", y.sum());
    }

    /// A slope that may not rise leaves the rise of a Gamma response in the residuals, and the
    /// intervals of the fit have to allow for them. Its shape is that of the fit without the column.
    #[test]
    fn a_binding_bound_leaves_its_misfit_in_the_gamma_shape() {
        let n = 400;
        let x = Array2::from_shape_fn((n, 3), |(i, j)| match j {
            0 => 1.0,
            1 => (3.0 * i as f64).sin(),
            _ => 2.0 * i as f64 / (n - 1) as f64 - 1.0,
        });
        let y = Array1::from_shape_fn(n, |i| {
            let noise = 0.2 * (1.7 * (i * i) as f64).sin();
            (1.5 + 0.3 * x[[i, 1]] + 1.5 * x[[i, 2]] + noise).exp()
        });
        let family =
            LikelihoodSpec::new(ResponseFamily::Gamma, InverseLink::Standard(StandardLink::Log));
        let slack = bounded_fit(&x, &y, family.clone(), 1.0);
        let binding = bounded_fit(&x, &y, family.clone(), -1.0);
        let without = fit_columns(&x.slice(s![.., 0..2]).to_owned(), &y, family, None);
        assert!(slack.beta_flat()[2] > 1.0, "the bound is far from the fit");
        assert_eq!(mode(&binding)[2], 0.0, "the slope sits on its bound");
        let [slack, binding, without] = [&slack, &binding, &without].map(|fit| {
            let gam_problem::LikelihoodScaleMetadata::EstimatedGammaShape { shape } =
                fit.likelihood_scale
            else {
                panic!("an estimated shape, not {:?}", fit.likelihood_scale);
            };
            shape
        });
        assert!((25.0..100.0).contains(&slack), "the noise has shape 50, not {slack}");
        assert!(
            (binding / without - 1.0).abs() < 1e-2,
            "shape {binding} on the bound, {without} without the column"
        );
    }

    /// The strength of a ridge is averaged over, also beside a bound on another coefficient that the
    /// draws meet. A bound that no draw reaches changes no standard error.
    #[test]
    fn only_a_bound_within_reach_changes_the_correction() {
        use crate::model_types::SmoothingCorrectionMethod;
        let n = 40;
        let x = Array2::from_shape_fn((n, 3), |(i, j)| match j {
            0 => 1.0,
            1 => (5.0 * i as f64).cos(),
            _ => (3.0 * i as f64).sin(),
        });
        let family = LikelihoodSpec::new(
            ResponseFamily::Gaussian,
            InverseLink::Standard(StandardLink::Identity),
        );
        for (slope, met) in [(1.5, false), (0.1, true), (-0.6, true)] {
            let y = Array1::from_shape_fn(n, |i| {
                1.0 + 0.1 * x[[i, 1]] + slope * x[[i, 2]] + 0.3 * (1.7 * (i * i) as f64).sin()
            });
            let bounded = bounded_fit(&x, &y, family.clone(), 1.0);
            let averaged =
                SmoothingCorrectionMethod::AveragedOverStrengths { rho_dimension: 1, first_order: 0 };
            assert_eq!(bounded.smoothing_correction_method(), Some(averaged), "slope {slope}");
            if !met {
                let free = fit_columns(&x, &y, family.clone(), None);
                let errors = [&bounded, &free]
                    .map(|fit| fit.beta_standard_errors_corrected().expect("corrected errors"));
                let gap = &errors[0] / &errors[1] - 1.0;
                assert!(gap.iter().all(|gap| gap.abs() < 1e-3), "{errors:?}");
            }
        }
    }

    /// `β₂ ≥ 0` binds, so the degrees of freedom are those of the ridge fit on the other
    /// two columns, and so is `σ̂²`: what the bound keeps the fit from is in its residuals.
    #[test]
    fn a_binding_bound_spends_no_degree_of_freedom() {
        let n = 40;
        let x = Array2::from_shape_fn((n, 3), |(i, j)| match j {
            0 => 1.0,
            1 => 2.0 * i as f64 / (n - 1) as f64 - 1.0,
            _ => (3.0 * i as f64).sin(),
        });
        let y = Array1::from_shape_fn(n, |i| {
            1.0 + 1.5 * x[[i, 1]] - 0.6 * x[[i, 2]] + 0.3 * (1.7 * (i * i) as f64).sin()
        });
        let family = LikelihoodSpec::new(
            ResponseFamily::Gaussian,
            InverseLink::Standard(StandardLink::Identity),
        );
        let fit = bounded_fit(&x, &y, family, 1.0);

        let free = x.slice(s![.., 0..2]);
        let gram = free.t().dot(&free);
        let (a, b, d) = (gram[[0, 0]], gram[[0, 1]], gram[[1, 1]] + fit.lambdas[0]);
        let inverse = array![[d, -b], [-b, a]] / (a * d - b * b);
        let expected_edf = inverse.dot(&gram).diag().sum();
        let residual = &y - &free.dot(&inverse.dot(&free.t().dot(&y)));
        let expected_variance = residual.dot(&residual) / (n as f64 - expected_edf);

        let close = |got: f64, want: f64, what: &str| {
            assert!((got - want).abs() <= 1e-8 * want.abs(), "{what}: {got} against {want}");
        };
        let edf = fit.edf_total().expect("the fit publishes its EDF");
        close(edf, expected_edf, "total EDF");
        close(fit.standard_deviation.powi(2), expected_variance, "residual variance");
        let influence = fit.coefficient_influence().expect("the fit publishes F");
        close(influence.diag().sum(), expected_edf, "trace of F");
        assert!(influence[[2, 2]].abs() <= 1e-12, "the bound coefficient moves with nothing");
    }
}
