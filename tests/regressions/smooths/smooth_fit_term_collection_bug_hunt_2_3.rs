use gam::smooth::{
    LinearCoefficientGeometry, LinearTermSpec, TermCollectionSpec,
    build_term_collection_designs_and_freeze_joint, build_term_collection_designs_joint,
};
use ndarray::Array2;

#[test]
fn joint_design_build_freeze_keeps_spec_order_stable() {
    let data = Array2::<f64>::zeros((8, 1));
    let s1 = TermCollectionSpec {
        linear_terms: vec![LinearTermSpec {
            name: "a".into(),
            feature_cols: vec![0],
            double_penalty: false,
            coefficient_geometry: LinearCoefficientGeometry::Unconstrained,
            coefficient_min: None,
            coefficient_max: None,
            frozen_function_mass: None,
        }],
        random_effect_terms: vec![],
        smooth_terms: vec![],
        level: Default::default(),
    };
    let s2 = TermCollectionSpec {
        linear_terms: vec![LinearTermSpec {
            name: "b".into(),
            feature_cols: vec![0],
            double_penalty: false,
            coefficient_geometry: LinearCoefficientGeometry::Unconstrained,
            coefficient_min: None,
            coefficient_max: None,
            frozen_function_mass: None,
        }],
        random_effect_terms: vec![],
        smooth_terms: vec![],
        level: Default::default(),
    };

    let designs = build_term_collection_designs_joint(data.view(), &[s1.clone(), s2.clone()])
        .expect("Joint design materialization should preserve the caller ordering of input specs.");
    let (_frozen_designs, frozen_specs) =
        build_term_collection_designs_and_freeze_joint(data.view(), &[s1, s2]).expect(
            "Joint freeze should preserve index alignment between designs and resolved specs.",
        );

    assert_eq!(
        designs[0].linear_ranges[0].0, "a",
        "First design should correspond to first input spec."
    );
    assert_eq!(
        frozen_specs[1].linear_terms[0].name, "b",
        "Second frozen spec should correspond to second input spec."
    );
}
