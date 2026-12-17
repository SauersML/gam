//! The search over the length scale builds a Duchon term again from its frozen spec, and it
//! refuses a step that changes the number of penalties. The rebuilt term kept the ridge on
//! the trend and the whole design had dropped it, so no such model could be fitted (#2433).

use crate::regressions::misc::regression_2726_joint_psi_seed_shares_theta0::spec_1d;
use gam::basis::{ActivePenalty, MaternLengthScale, PenaltySource};
use gam::smooth::{
    SmoothBasisSpec, build_term_collection_design, freeze_term_collection_from_design,
};
use gam_terms::basis::BasisWorkspace;
use gam_terms::smooth::build_single_local_smooth_term;
use ndarray::Array2;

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
