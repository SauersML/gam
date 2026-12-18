#![cfg(test)]
//! gam#2921: a Gaussian location-scale fit of 48 rows starts and certifies with the default link
//! wiggle and without it, and the model it returns reproduces its own log-likelihood.
//!
//! Mean and log-σ have the same terms, a four-center Duchon smooth and a linear one. The first
//! request fixes the kernel scale, the second has the scale-free kernel of the issue.
//!
//! A fit with the wiggle ends with a reported negative curvature that the criterion does not
//! confirm at its resolution (gam#2612, gam#2939). With the fixed scale that direction is flat: it
//! can lower the criterion by 5.7e-7. With the scale-free kernel the point is a shallow saddle, a
//! half step down either way gaining 5.6e-4 of a resolution of 1.4e-3. Either verdict certifies.

use super::LinkWiggleFormulaSpec;
use super::fit_model;
use super::request::{FitRequest, FitResult, GaussianLocationScaleFitRequest};
use crate::custom_family::BlockwiseFitOptions;
use crate::gamlss::LocationScaleTermSpec;
use gam_problem::WigglePenaltyConfig;
use gam_solve::model_types::CurvatureAdmissibility;
use gam_terms::basis::{
    CenterStrategy, DuchonBasisSpec, DuchonNullspaceOrder, DuchonOperatorPenaltySpec,
    MaternLengthScale, OneDimensionalBoundary, SpatialIdentifiability,
};
use gam_terms::smooth::{
    LinearCoefficientGeometry, LinearTermSpec, ShapeConstraint, SmoothBasisSpec, SmoothTermSpec,
    SpatialLengthScaleOptimizationOptions, TermCollectionSpec,
};
use ndarray::{Array1, Array2};

const ROWS: usize = 48;

fn terms(
    length_scale: Option<MaternLengthScale>,
    power: f64,
    linear_columns: Vec<usize>,
    operator_penalties: DuchonOperatorPenaltySpec,
) -> TermCollectionSpec {
    TermCollectionSpec {
        linear_terms: vec![LinearTermSpec {
            name: "sex".to_string(),
            feature_cols: linear_columns,
            double_penalty: true,
            coefficient_geometry: LinearCoefficientGeometry::Unconstrained,
            coefficient_min: None,
            coefficient_max: None,
            frozen_function_mass: None,
        }],
        random_effect_terms: Vec::new(),
        smooth_terms: vec![SmoothTermSpec {
            name: "score".to_string(),
            basis: SmoothBasisSpec::Duchon {
                feature_cols: vec![0],
                spec: DuchonBasisSpec {
                    center_strategy: CenterStrategy::FarthestPoint { num_centers: 4 },
                    periodic: None,
                    length_scale,
                    power,
                    nullspace_order: DuchonNullspaceOrder::Linear,
                    identifiability: SpatialIdentifiability::default(),
                    aniso_log_scales: None,
                    operator_penalties,
                    boundary: OneDimensionalBoundary::Open,
                    radial_reparam: None,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
            frozen_parametric_residualization: None,
        }],
        level: Default::default(),
    }
}

/// Fits `spec` for mean and log-σ with these iteration caps, without and with the default wiggle.
fn check_request(spec: TermCollectionSpec, inner_max_cycles: usize, outer_max_iter: usize) {
    let data = Array2::from_shape_fn((ROWS, 2), |(i, column)| match column {
        0 => (i as f64 - 24.0) / 12.0,
        _ => (i % 2) as f64,
    });
    let y = Array1::from_shape_fn(ROWS, |i| {
        2.0 + 0.7 * data[[i, 0]] + 0.3 * data[[i, 1]] + 0.2 * (i as f64 * 1.7).sin()
    });
    let default = WigglePenaltyConfig::cubic_triple_operator_default();
    let default = LinkWiggleFormulaSpec {
        degree: default.degree,
        num_internal_knots: default.num_internal_knots,
        penalty_orders: default.penalty_orders,
        double_penalty: default.double_penalty,
    };
    for wiggle in [None, Some(default)] {
        let with_wiggle = wiggle.is_some();
        let label = if with_wiggle { "with the wiggle" } else { "without a wiggle" };
        let request = GaussianLocationScaleFitRequest {
            data: data.view(),
            spec: LocationScaleTermSpec {
                y: y.clone(),
                weights: Array1::ones(ROWS),
                meanspec: spec.clone(),
                noisespec: spec.clone(),
                mean_offset: Array1::zeros(ROWS),
                noise_offset: Array1::zeros(ROWS),
            },
            wiggle,
            options: BlockwiseFitOptions {
                inner_max_cycles,
                inner_tol: 1e-7,
                outer_max_iter,
                outer_tol: 1e-3,
                compute_covariance: true,
                ..BlockwiseFitOptions::default()
            },
            kappa_options: SpatialLengthScaleOptimizationOptions {
                max_outer_iter: outer_max_iter,
                rel_tol: 1e-3,
                ..SpatialLengthScaleOptimizationOptions::default()
            },
        };
        let result = match fit_model(FitRequest::GaussianLocationScale(request)) {
            Ok(FitResult::GaussianLocationScale(result)) => result,
            Ok(_) => panic!("{label}: not a Gaussian location-scale fit"),
            Err(error) => panic!("{label}: {error}"),
        };
        let fit = &result.fit.fit;
        let evidence = fit.convergence_evidence();
        assert!(evidence.inner_status().is_converged(), "{label}: the inner mode");
        let certificate = evidence.outer_certificate().expect("a searched fit has a certificate");
        assert!(certificate.certifies(), "{label}: {}", certificate.summary());
        let verdict = certificate.curvature_verdict();
        assert!(
            matches!(
                verdict,
                CurvatureAdmissibility::Admissible | CurvatureAdmissibility::CriterionContradicted
            ),
            "{label}: {verdict}"
        );

        // The mean's shift by the wiggle, as the fit keeps it and rebuilt at the fitted mean.
        let mean = &fit.block_states[0].eta;
        let shifts = match &result.wiggle {
            None => vec![Array1::zeros(ROWS)],
            Some(wiggle) => {
                let basis = crate::wiggle::monotone_wiggle_basis_from_knots(
                    mean.view(),
                    &Array1::from(wiggle.knots.clone()),
                    wiggle.degree,
                )
                .expect("the wiggle basis at the fitted mean");
                let rebuilt = basis.dot(&Array1::from(wiggle.beta.clone()));
                vec![fit.block_states[2].eta.clone(), rebuilt]
            }
        };
        assert_eq!(result.wiggle.is_some(), with_wiggle, "{label}");
        let sigma = fit.block_states[1]
            .eta
            .mapv(|eta| result.response_scale * result.sigma_floor + eta.exp());
        for shift in &shifts {
            let rows = Array1::from_shape_fn(ROWS, |i| {
                let z = (y[i] - (mean[i] + shift[i])) / sigma[i];
                -0.5 * std::f64::consts::TAU.ln() - sigma[i].ln() - 0.5 * z * z
            });
            // The rounding of the sum and of the raw-scale shift `n·ln s`.
            let mass = rows.mapv(f64::abs).sum() + ROWS as f64 * result.response_scale.ln().abs();
            let gap = (fit.log_likelihood - rows.sum()).abs();
            assert!(gap <= 256.0 * f64::EPSILON * mass, "{label}: log-likelihood off by {gap:e}");
        }

        // The wiggle's coefficients are non-negative, so the fit publishes the mean of a truncated
        // posterior and keeps the log-likelihood of the mode beside it.
        if result.wiggle.is_some() {
            let at_mode = fit
                .geometry
                .as_ref()
                .and_then(|geometry| geometry.constrained_posterior.as_ref())
                .and_then(|posterior| posterior.mode_log_likelihood)
                .expect("a truncated posterior keeps its mode's log-likelihood");
            assert_eq!(fit.log_likelihood_at_mode().to_bits(), at_mode.to_bits());
        }
    }
}

#[test]
fn gaussian_location_scale_link_wiggle_fits_with_a_fixed_kernel_scale_2921() {
    let no_operator_penalty = DuchonOperatorPenaltySpec::all_disabled();
    let spec = terms(Some(MaternLengthScale::fixed(1.0)), 1.0, Vec::new(), no_operator_penalty);
    check_request(spec, 200, 50);
}

#[test]
fn gaussian_location_scale_link_wiggle_fits_with_a_scale_free_kernel_2921() {
    check_request(terms(None, 0.0, vec![1], DuchonOperatorPenaltySpec::default()), 50, 100);
}
