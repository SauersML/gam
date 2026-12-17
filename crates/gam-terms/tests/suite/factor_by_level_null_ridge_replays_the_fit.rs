//! A factor-level `by=` smooth's double-penalty ridge must be the same at fit
//! and in the frozen rebuild of the saved model.
//!
//! The level wrapper leaves centering to the collection, which gives the smooth
//! another chart. The ridge has to be built in that chart, from the same rule at
//! fit and at replay: it charges the mean slope of the curve, for P-splines and
//! for cubic regression splines.

use gam_terms::basis::{
    BSplineBasisSpec, BSplineIdentifiability, BSplineKnotSpec, OneDimensionalBoundary,
    PenaltySource,
};
use gam_terms::smooth::{
    BySmoothKind, ByVariableSpec, ShapeConstraint, SmoothBasisSpec, SmoothTermSpec,
    TermCollectionSpec, build_term_collection_design, freeze_term_collection_from_design,
};
use ndarray::{Array2, array};

const N: usize = 300;
const LEVELS: [f64; 3] = [0.0, 1.0, 2.0];

fn data() -> Array2<f64> {
    let mut state = 0x1561_0000_0000_0007_u64;
    let mut out = Array2::<f64>::zeros((N, 2));
    for row in 0..N {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        out[(row, 0)] = (state >> 11) as f64 / (1u64 << 53) as f64;
        out[(row, 1)] = LEVELS[row % LEVELS.len()];
    }
    out
}

fn level_term(level: f64, knotspec: &BSplineKnotSpec) -> SmoothTermSpec {
    SmoothTermSpec {
        name: format!("s(x):g{level}"),
        basis: SmoothBasisSpec::ByVariable {
            inner: Box::new(SmoothBasisSpec::BSpline1D {
                feature_col: 0,
                spec: BSplineBasisSpec {
                    degree: 3,
                    penalty_order: 2,
                    knotspec: knotspec.clone(),
                    double_penalty: true,
                    identifiability: BSplineIdentifiability::WeightedSumToZero { weights: None },
                    boundary: OneDimensionalBoundary::Open,
                    boundary_conditions: Default::default(),
                },
            }),
            by_col: 1,
            kind: BySmoothKind::Level {
                level_bits: level.to_bits(),
            },
            by: ByVariableSpec::Level {
                value_bits: level.to_bits(),
                label: format!("g{level}"),
            },
        },
        shape: ShapeConstraint::None.into(),
        joint_null_rotation: None,
        frozen_parametric_residualization: None,
    }
}

/// Each term's null ridge, Frobenius-normalized (the builds normalize every
/// block, so this only removes rounding in the recorded scale).
fn null_ridges(design: &gam_terms::smooth::TermCollectionDesign) -> Vec<Array2<f64>> {
    design
        .smooth
        .terms
        .iter()
        .map(|term| {
            let ridges: Vec<_> = term
                .active_penalties
                .iter()
                .filter(|penalty| {
                    matches!(penalty.info.source, PenaltySource::DoublePenaltyNullspace)
                })
                .collect();
            assert_eq!(ridges.len(), 1, "term '{}' carries one null ridge", term.name);
            let matrix = &ridges[0].matrix;
            let norm = matrix.iter().map(|value| value * value).sum::<f64>().sqrt();
            matrix / norm
        })
        .collect()
}

#[test]
fn factor_by_level_null_ridge_is_the_same_at_fit_and_in_the_frozen_rebuild() {
    let data = data();
    // Both ends of the curve, for each level.
    let ends = Array2::from_shape_fn((2 * LEVELS.len(), 2), |(row, column)| match column {
        0 => (row % 2) as f64,
        _ => LEVELS[row / 2],
    });
    for (label, knotspec) in [
        (
            "P-spline",
            BSplineKnotSpec::Generate {
                data_range: (0.0, 1.0),
                num_internal_knots: 8,
            },
        ),
        (
            "cubic regression",
            BSplineKnotSpec::NaturalCubicRegression {
                knots: array![0.0, 0.1, 0.15, 0.3, 0.5, 0.55, 0.8, 1.0],
            },
        ),
    ] {
        let spec = TermCollectionSpec {
            linear_terms: Vec::new(),
            random_effect_terms: Vec::new(),
            smooth_terms: LEVELS
                .iter()
                .map(|&level| level_term(level, &knotspec))
                .collect(),
            level: Default::default(),
        };
        let fitted = build_term_collection_design(data.view(), &spec).expect("fit design builds");
        let frozen = freeze_term_collection_from_design(&spec, &fitted).expect("freeze");
        let replayed =
            build_term_collection_design(data.view(), &frozen).expect("frozen design rebuilds");
        let at_ends =
            build_term_collection_design(ends.view(), &frozen).expect("design at the ends");

        let fitted_ridges = null_ridges(&fitted);
        let replayed_ridges = null_ridges(&replayed);
        assert_eq!(fitted_ridges.len(), LEVELS.len());
        for (index, (fit, replay)) in fitted_ridges.iter().zip(&replayed_ridges).enumerate() {
            assert_eq!(fit.dim(), replay.dim(), "{label}, level {index}: ridge shapes differ");
            let rows = at_ends.smooth.term_designs[index].to_dense();
            let rise = &rows.row(2 * index + 1) - &rows.row(2 * index);
            let mean_slope = Array2::from_shape_fn(fit.dim(), |(i, j)| rise[i] * rise[j])
                / rise.dot(&rise);
            for (other, matrix) in [("its frozen rebuild", replay), ("the mean slope", &mean_slope)]
            {
                let gap = (fit - matrix)
                    .iter()
                    .fold(0.0_f64, |acc, value| acc.max(value.abs()));
                assert!(
                    gap <= 1e-9,
                    "{label}, level {index}: the fitted null ridge and {other} differ by {gap:e}"
                );
            }
        }
    }
}
