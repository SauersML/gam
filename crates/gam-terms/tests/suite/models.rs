//! Models written as specs, for tests that need a design and no formula.

use gam_terms::basis::{BSplineBasisSpec, BSplineIdentifiability, BSplineKnotSpec};
use gam_terms::smooth::{
    LinearCoefficientGeometry, LinearTermSpec, ShapeConstraint, SmoothBasisSpec, SmoothTermSpec,
    TermCollectionDesign, TermCollectionSpec, build_term_collection_design,
};
use ndarray::ArrayView2;

/// An intercept, products of columns as linear terms, and smooths.
pub(crate) fn model(
    products: &[&[usize]],
    smooths: impl IntoIterator<Item = SmoothTermSpec>,
) -> TermCollectionSpec {
    let linear = |columns: &&[usize]| LinearTermSpec {
        name: format!("product of {columns:?}"),
        feature_cols: columns.to_vec(),
        double_penalty: false,
        coefficient_geometry: LinearCoefficientGeometry::Unconstrained,
        coefficient_min: None,
        coefficient_max: None,
        frozen_function_mass: None,
    };
    TermCollectionSpec {
        linear_terms: products.iter().map(linear).collect(),
        random_effect_terms: Vec::new(),
        smooth_terms: smooths.into_iter().collect(),
        level: Default::default(),
    }
}

pub(crate) fn smooth(name: &str, basis: SmoothBasisSpec) -> SmoothTermSpec {
    SmoothTermSpec {
        name: name.to_string(),
        basis,
        shape: ShapeConstraint::None.into(),
        frozen_parametric_residualization: None,
    }
}

/// Centered cubic splines on even knots, with the second derivative as roughness.
pub(crate) fn cubic(data_range: (f64, f64), num_internal_knots: usize) -> BSplineBasisSpec {
    BSplineBasisSpec {
        degree: 3,
        penalty_order: 2,
        knotspec: BSplineKnotSpec::Generate { data_range, num_internal_knots },
        double_penalty: false,
        identifiability: BSplineIdentifiability::WeightedSumToZero { weights: None },
        boundary_conditions: Default::default(),
    }
}

/// A spline of the first column.
pub(crate) fn curve(name: &str, spec: BSplineBasisSpec) -> SmoothTermSpec {
    smooth(name, SmoothBasisSpec::BSpline1D { feature_col: 0, spec })
}

/// `max |a − b|`, or `NaN` if there is one.
pub(crate) fn largest_gap(a: ArrayView2<'_, f64>, b: ArrayView2<'_, f64>) -> f64 {
    assert_eq!(a.dim(), b.dim());
    let gaps = a.iter().zip(&b).map(|(a, b)| (a - b).abs());
    gaps.fold(0.0_f64, |largest, gap| if gap > largest || gap.is_nan() { gap } else { largest })
}

pub(crate) fn design(data: ArrayView2<'_, f64>, spec: &TermCollectionSpec) -> TermCollectionDesign {
    build_term_collection_design(data, spec).expect("a design")
}
