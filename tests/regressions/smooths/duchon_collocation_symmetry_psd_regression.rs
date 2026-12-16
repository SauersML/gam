use gam::terms::basis::{
    CenterStrategy, DuchonBasisSpec, DuchonNullspaceOrder, DuchonOperatorPenaltySpec,
    MaternLengthScale, OneDimensionalBoundary, OperatorPenaltySpec, PenaltySource,
    SpatialIdentifiability, build_duchon_basis,
};
use ndarray::array;

#[test]
fn bug_duchon_collocation_gram_symmetry_or_psd_violation() {
    let centers = array![
        [-1.0, -0.8],
        [-0.5, 0.2],
        [0.0, 0.0],
        [0.4, -0.2],
        [0.8, 0.7],
        [1.1, -0.4],
        [-1.2, 0.9]
    ];
    let on = || OperatorPenaltySpec::Active {
        initial_log_lambda: 0.0,
        prior: None,
    };
    let spec = DuchonBasisSpec {
        radial_reparam: None,
        center_strategy: CenterStrategy::UserProvided(centers.clone()),
        periodic: None,
        length_scale: Some(MaternLengthScale::fixed(1.0)),
        power: 1.0,
        nullspace_order: DuchonNullspaceOrder::Linear,
        identifiability: SpatialIdentifiability::None,
        aniso_log_scales: None,
        operator_penalties: DuchonOperatorPenaltySpec {
            mass: on(),
            tension: on(),
            stiffness: on(),
        },
        boundary: OneDimensionalBoundary::default(),
    };
    let built = build_duchon_basis(centers.view(), &spec).expect("duchon basis");
    for wanted in [
        PenaltySource::OperatorMass,
        PenaltySource::OperatorTension,
        PenaltySource::OperatorStiffness,
    ] {
        assert!(
            built.active_penalties.iter().any(|penalty| penalty.info.source == wanted),
            "{wanted:?} is missing"
        );
    }
    for penalty in &built.active_penalties {
        let (s, source) = (&penalty.matrix, &penalty.info.source);
        assert!(s.is_square(), "{source:?}: {:?}", s.dim());
        let asymmetry = (s - &s.t()).iter().fold(0.0_f64, |most, v| most.max(v.abs()));
        assert!(asymmetry <= 1e-10, "{source:?}: max |S-S^T|={asymmetry:e}");
        let least = s.diag().iter().copied().fold(f64::INFINITY, f64::min);
        assert!(least >= -1e-10, "{source:?}: min diag={least:e}");
    }
}
