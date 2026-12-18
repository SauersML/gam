//! A smoothing parameter means the same for every B-spline only if each penalty has norm 1
//! (#1364, #1365, #1401), and the same in every unit only if neither the basis nor the
//! penalty changes with the unit of the covariate.

use crate::common::grid;
use gam::terms::basis::{
    BSplineBasisSpec, BSplineIdentifiability, BSplineKnotPlacement, BSplineKnotSpec,
    PenaltySource, build_bspline_basis_1d,
};
use ndarray::{Array1, Array2};

#[test]
fn bspline_penalties_have_norm_one_and_do_not_depend_on_the_unit() {
    let build = |unit: f64, penalty_order: usize, cyclic: bool| -> [Array2<f64>; 2] {
        // Uneven points from -3 to 3.
        let x: Array1<f64> =
            grid(200).iter().map(|t| unit * (6.0 * (0.4 * t + 0.6 * t * t) - 3.0)).collect();
        let (knotspec, identifiability) = if cyclic {
            let circle = BSplineKnotSpec::PeriodicUniform {
                data_range: (-3.0 * unit, 3.0 * unit),
                num_basis: 24,
                adaptive: false,
            };
            (circle, BSplineIdentifiability::None)
        } else {
            let open = BSplineKnotSpec::Automatic {
                num_internal_knots: 20,
                placement: BSplineKnotPlacement::Uniform,
                adaptive: false,
            };
            (open, BSplineIdentifiability::WeightedSumToZero { weights: None })
        };
        let spec = BSplineBasisSpec {
            degree: 3,
            penalty_order,
            knotspec,
            double_penalty: false,
            identifiability,
            boundary_conditions: Default::default(),
        };
        let built = build_bspline_basis_1d(x.view(), &spec).expect("a basis");
        assert_eq!(built.active_penalties.len(), 1, "a single penalty");
        let penalty = &built.active_penalties[0];
        assert!(matches!(penalty.info.source, PenaltySource::Primary));
        [built.design.to_dense(), penalty.matrix.clone()]
    };
    for (order, cyclic) in [(1, false), (2, false), (3, false), (2, true)] {
        let base = build(1.0, order, cyclic);
        let norm = base[1].iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-10, "order {order}, cyclic {cyclic}: norm {norm}");
        for unit in [10.0, 100.0, 1000.0] {
            for (one, other) in base.iter().zip(&build(unit, order, cyclic)) {
                let gap = (one - other).iter().fold(0.0_f64, |most, v| most.max(v.abs()));
                assert!(gap < 1e-9, "order {order}, cyclic {cyclic}, unit {unit}: {gap}");
            }
        }
    }
}
