//! The search over the length scale builds a Duchon term again from its frozen spec, and it
//! refuses a step that changes the number of penalties. The rebuilt term kept the ridge on
//! the trend and the whole design had dropped it, so no such model could be fitted (#2433).

use gam::basis::{
    ActivePenalty, CenterStrategy, DuchonBasisSpec, DuchonNullspaceOrder,
    DuchonOperatorPenaltySpec, MaternLengthScale, OneDimensionalBoundary, OperatorPenaltySpec,
    PenaltySource, SpatialIdentifiability,
};
use gam::estimate::FitOptions;
use gam::smooth::{
    ShapeConstraint, SmoothBasisSpec, SmoothTermSpec, SpatialLengthScaleOptimizationOptions,
    TermCollectionSpec, build_term_collection_design, freeze_term_collection_from_design,
};
use gam::types::{InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};
use gam::{FitRequest, FitResult, StandardFitRequest};
use gam_terms::basis::BasisWorkspace;
use gam_terms::smooth::build_single_local_smooth_term;
use ndarray::{Array1, Array2};
use std::sync::Arc;

fn spec_1d(length_scale: f64) -> TermCollectionSpec {
    TermCollectionSpec {
        linear_terms: vec![],
        random_effect_terms: vec![],
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "duchon_1d".to_string(),
            basis: SmoothBasisSpec::Duchon {
                feature_cols: vec![0],
                spec: DuchonBasisSpec {
                    radial_reparam: None,
                    center_strategy: CenterStrategy::FarthestPoint { num_centers: 12 },
                    periodic: None,
                    length_scale: Some(MaternLengthScale::auto_resolved(length_scale)),
                    power: 1.0,
                    nullspace_order: DuchonNullspaceOrder::Linear,
                    identifiability: SpatialIdentifiability::default(),
                    aniso_log_scales: None,
                    operator_penalties: DuchonOperatorPenaltySpec {
                        mass: OperatorPenaltySpec::Active {
                            initial_log_lambda: 0.0,
                            prior: None,
                        },
                        tension: OperatorPenaltySpec::Active {
                            initial_log_lambda: 0.0,
                            prior: None,
                        },
                        stiffness: OperatorPenaltySpec::Active {
                            initial_log_lambda: 0.0,
                            prior: None,
                        },
                    },
                    boundary: OneDimensionalBoundary::Open,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
        }],
        level: Default::default(),
    }
}

#[test]
fn a_rebuilt_duchon_term_has_the_penalties_of_the_design_2433() {
    // The two routes disagreed through a cut-off that grows with the number of rows.
    let data = Array2::from_shape_fn((1000, 1), |(i, _)| 6.0 * i as f64 / 999.0 - 3.0);
    let spec = spec_1d(1.0);
    let design = build_term_collection_design(data.view(), &spec).expect("the design");
    let frozen = freeze_term_collection_from_design(&spec, &design).expect("the frozen spec");
    let sources = |penalties: &[ActivePenalty]| -> Vec<PenaltySource> {
        penalties.iter().map(|penalty| penalty.info.source.clone()).collect()
    };
    let penalties = &design.smooth.terms[0].active_penalties;
    for scale in [None, Some(0.01), Some(0.1), Some(0.5), Some(4.0), Some(25.0), Some(100.0)] {
        let mut term = frozen.smooth_terms[0].clone();
        if let (Some(scale), SmoothBasisSpec::Duchon { spec, .. }) = (scale, &mut term.basis) {
            spec.length_scale = Some(MaternLengthScale::auto_resolved(scale));
        }
        let rebuilt =
            build_single_local_smooth_term(data.view(), &term, &mut BasisWorkspace::default())
                .expect("the rebuilt term");
        assert_eq!(sources(&rebuilt.active_penalties), sources(penalties), "at {scale:?}");
    }

    // The ridge penalizes the one direction that the bending energy leaves free.
    let find = |wanted: fn(&PenaltySource) -> bool| {
        penalties.iter().find(|p| wanted(&p.info.source)).expect("the penalty")
    };
    let bending = find(|source| matches!(source, PenaltySource::Primary));
    let ridge = find(|source| matches!(source, PenaltySource::DoublePenaltyNullspace));
    assert_eq!(ridge.info.effective_rank, 1);
    let size = |m: &Array2<f64>| m.mapv(|v| v * v).sum().sqrt();
    let shared = size(&ridge.matrix.dot(&bending.matrix));
    let limit = 1e-8 * size(&ridge.matrix) * size(&bending.matrix);
    assert!(shared < limit, "the ridge penalizes bending: {shared:e} against {limit:e}");
}

/// A search that starts at a length scale of a 6000th of the data. It once compared its first
/// point with a fit at another scale, and no such model could be fitted (#2726).
#[test]
fn a_search_from_a_tiny_length_scale_ends_in_a_fit_2726() {
    let n = 600;
    let x = Array2::from_shape_fn((n, 1), |(i, _)| 6.0 * i as f64 / (n as f64 - 1.0) - 3.0);
    let fit = gam::fit_model(FitRequest::Standard(StandardFitRequest {
        data: x.view(),
        y: Arc::new(x.column(0).mapv(f64::sin)),
        weights: Arc::new(Array1::ones(n)),
        offset: Arc::new(Array1::zeros(n)),
        spec: spec_1d(1e-3),
        family: LikelihoodSpec::new(
            ResponseFamily::Gaussian,
            InverseLink::Standard(StandardLink::Identity),
        ),
        options: FitOptions { compute_inference: false, max_iter: 30, ..Default::default() },
        kappa_options: SpatialLengthScaleOptimizationOptions::default(),
        wiggle: None,
        penalty_block_gamma_priors: Vec::new(),
    }));
    match fit {
        Ok(FitResult::Standard(_)) => {}
        Ok(_) => panic!("a fit of another kind"),
        Err(error) => panic!("the fit is refused: {error}"),
    }
}
