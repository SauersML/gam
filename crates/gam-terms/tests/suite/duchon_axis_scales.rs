//! A Duchon smooth of two covariates: the derivatives of its design in the logarithms of the scales
//! of the axes, a design that is too large to store, and one that is built from a kept basis.

use Derivative::{First, Mixed, Second};
use gam_linalg::matrix::{DenseDesignMatrix, DesignMatrix};
use gam_runtime::resource::ResourcePolicy;
use gam_terms::basis::{
    BasisMetadata, BasisWorkspace, CenterStrategy, DuchonBasisSpec, DuchonNullspaceOrder,
    DuchonOperatorPenaltySpec, FixedRowSpaceProjector, ImplicitDesignPsiDerivative,
    MaternLengthScale, OneDimensionalBoundary, SpatialIdentifiability, build_duchon_basis,
    build_duchon_basis_log_kappa_aniso_derivativeswith_collocationwithworkspace,
    build_duchon_basiswithworkspace,
};
use ndarray::{Array1, Array2, Axis};

fn spec(center_strategy: CenterStrategy, power: f64, contrast: f64) -> DuchonBasisSpec {
    DuchonBasisSpec {
        center_strategy,
        periodic: None,
        length_scale: None,
        power,
        nullspace_order: DuchonNullspaceOrder::Linear,
        identifiability: SpatialIdentifiability::default(),
        aniso_log_scales: Some(vec![contrast, -contrast]),
        operator_penalties: DuchonOperatorPenaltySpec::default(),
        boundary: OneDimensionalBoundary::Open,
        radial_reparam: None,
    }
}

#[derive(Clone, Copy, Debug)]
enum Derivative {
    First(usize),
    Second(usize),
    Mixed,
}

/// A derivative as a matrix, after a check that the operator multiplies as this matrix does.
fn matrix(operator: &ImplicitDesignPsiDerivative, derivative: Derivative) -> Array2<f64> {
    let matrix = match derivative {
        First(axis) => operator.materialize_first(axis),
        Second(axis) => operator.materialize_second_diag(axis),
        Mixed => operator.materialize_second_cross(0, 1),
    }
    .expect("a derivative");
    let right = Array1::from_shape_fn(matrix.ncols(), |j| (j as f64 + 0.3).sin());
    let left = Array1::from_shape_fn(matrix.nrows(), |i| (i as f64 + 0.7).cos());
    let (u, v) = (&right.view(), &left.view());
    let (forward, back) = match derivative {
        First(axis) => (operator.forward_mul(axis, u), operator.transpose_mul(axis, v)),
        Second(axis) => (
            operator.forward_mul_second_diag(axis, u),
            operator.transpose_mul_second_diag(axis, v),
        ),
        Mixed => (
            operator.forward_mul_second_cross(0, 1, u),
            operator.transpose_mul_second_cross(0, 1, v),
        ),
    };
    for (product, direct) in [(forward, matrix.dot(&right)), (back, matrix.t().dot(&left))] {
        let gaps = product.expect("a product") - direct;
        assert!(gaps.iter().all(|gap| gap.abs() < 1e-10), "{derivative:?}: {gaps:.1e}");
    }
    matrix
}

fn relative_gap(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    let size = |matrix: &Array2<f64>| matrix.iter().map(|value| value * value).sum::<f64>().sqrt();
    size(&(a - b)) / size(b)
}

/// The basis is held as it was fitted, and only the scales move.
#[test]
fn the_derivatives_in_the_scales_are_those_of_the_design_2735() {
    let data = Array2::from_shape_fn((80, 2), |(i, axis)| {
        if axis == 0 { i as f64 / 79.0 } else { (i as f64 * 0.618_033_988_749_894_9).fract() }
    });
    let mut line = data.clone();
    line.column_mut(1).fill(1.0);
    let projector = FixedRowSpaceProjector::from_constraint_block(line.view());
    let projector = projector.expect("a projector");
    for (length_scale, contrast) in [(1.0, 0.25), (1e-6, 0.25), (1.0, 0.0)] {
        let case = format!("length scale {length_scale}, contrast {contrast}");
        let mut spec = spec(CenterStrategy::FarthestPoint { num_centers: 8 }, 1.0, contrast);
        spec.length_scale = Some(MaternLengthScale::fixed(length_scale));
        let basis = build_duchon_basis(data.view(), &spec).expect("a basis");
        let BasisMetadata::Duchon {
            centers,
            identifiability_transform,
            radial_reparam,
            aniso_log_scales,
            operator_collocation_points,
            ..
        } = &basis.metadata
        else {
            panic!("{case}: not a Duchon basis");
        };
        // Scales that are given are used as they are, also when they are 0.
        assert_eq!(*aniso_log_scales, spec.aniso_log_scales, "{case}");
        spec.center_strategy = CenterStrategy::UserProvided(centers.clone());
        spec.radial_reparam = radial_reparam.clone();
        spec.identifiability = match identifiability_transform.clone() {
            Some(transform) => SpatialIdentifiability::FrozenTransform { transform },
            None => SpatialIdentifiability::None,
        };
        let design = |steps: [f64; 2]| {
            let mean = (steps[0] + steps[1]) / 2.0;
            let mut moved = spec.clone();
            moved.length_scale = Some(MaternLengthScale::fixed(length_scale * (-mean).exp()));
            moved.aniso_log_scales =
                Some(vec![contrast + steps[0] - mean, steps[1] - mean - contrast]);
            build_duchon_basis(data.view(), &moved).expect("a basis").design.to_dense()
        };
        let one = |axis: usize, h: f64| design(if axis == 0 { [h, 0.0] } else { [0.0, h] });

        let operator = build_duchon_basis_log_kappa_aniso_derivativeswith_collocationwithworkspace(
            data.view(),
            &spec,
            centers.view(),
            identifiability_transform.as_ref(),
            operator_collocation_points.as_ref().map(|points| points.view()),
            &mut BasisWorkspace::default(),
        );
        let operator = operator.expect("derivatives").implicit_operator.expect("an operator");
        let projected = operator.clone().with_fixed_row_space_projection(projector.clone());
        let projected = projected.expect("a projected operator");
        for derivative in [First(0), First(1), Second(0), Second(1), Mixed] {
            let quotient = |h: f64| match derivative {
                First(axis) => (one(axis, h) - one(axis, -h)) / (2.0 * h),
                Second(axis) => {
                    (one(axis, h) + one(axis, -h) - 2.0 * design([0.0; 2])) / (h * h)
                }
                Mixed => {
                    let same = design([h, h]) + design([-h, -h]);
                    (same - design([h, -h]) - design([-h, h])) / (4.0 * h * h)
                }
            };
            let numerical = (4.0 * quotient(1e-3) - quotient(2e-3)) / 3.0;
            let mut exact = matrix(&operator, derivative);
            let gap = relative_gap(&exact, &numerical);
            assert!(gap < 1e-4, "{case}, {derivative:?}: {gap:e} from the difference quotient");
            projector.project_matrix_in_place(&mut exact).expect("a projection");
            let gap = relative_gap(&matrix(&projected, derivative), &exact);
            assert!(gap < 1e-10, "{case}, {derivative:?}: {gap:e} from the projected matrix");
        }
        for axis in 0..2 {
            let first = matrix(&projected, First(axis));
            let mut row = Array1::zeros(first.ncols());
            projected.row_vector_first_into(axis, 3, row.view_mut()).expect("a row");
            let gaps = row - first.row(3);
            assert!(gaps.iter().all(|gap| gap.abs() < 1e-10), "{case}, axis {axis}: {gaps:.1e}");
        }
    }
}

/// The radial columns are turned so that they are orthonormal over the data. A design that is not
/// stored once skipped this when the scales differ, so the fit depended on the memory at hand.
#[test]
fn a_design_that_is_not_stored_has_orthonormal_radial_columns_1818() {
    let data = Array2::from_shape_fn((48, 2), |(i, axis)| {
        let t = i as f64 / 47.0;
        if axis == 0 { 2.0 * t - 1.0 } else { (3.0 * t).sin() + 0.2 * t }
    });
    let centers = data.select(Axis(0), &[0, 5, 10, 15, 21, 27, 33, 39, 43, 47]);
    let mut spec = spec(CenterStrategy::UserProvided(centers), 0.5, 0.7);
    // A constraint would turn the columns once more.
    spec.identifiability = SpatialIdentifiability::None;
    spec.operator_penalties = DuchonOperatorPenaltySpec::all_disabled();
    let mut policy = ResourcePolicy::default_library();
    policy.max_single_materialization_bytes = 1;
    let mut workspace = BasisWorkspace::with_policy(policy);
    let basis = build_duchon_basiswithworkspace(data.view(), &spec, &mut workspace);
    let basis = basis.expect("a basis");
    let BasisMetadata::Duchon { radial_reparam: Some(radial), .. } = &basis.metadata else {
        panic!("the radial columns are not turned");
    };
    assert!(radial.ncols() > 0);
    for column in 0..radial.ncols() {
        let mut unit = Array1::<f64>::zeros(basis.design.ncols());
        unit[column] = 1.0;
        let products = basis.design.transpose_vector_multiply(&basis.design.dot(&unit));
        for row in 0..radial.ncols() {
            let gap = products[row] - unit[row];
            assert!(gap.abs() <= 1e-8, "({row}, {column}) is off by {gap:e}");
        }
    }
    let lazy = matches!(basis.design, DesignMatrix::Dense(DenseDesignMatrix::Lazy(_)));
    assert!(lazy, "the design was stored");
}

/// A fit turns the radial columns of a design that it has built, and a prediction turns them while
/// it builds one. The two designs must be the same.
#[test]
fn a_kept_basis_gives_the_design_of_the_fit_1718() {
    let data = Array2::from_shape_fn((400, 2), |(i, axis)| {
        let step = [0.754_877_666_246_692_7, 0.569_840_290_998_053_2][axis];
        ((i + 1) as f64 * step).fract()
    });
    let mut spec = spec(CenterStrategy::FarthestPoint { num_centers: 40 }, 0.5, 0.0);
    spec.aniso_log_scales = None;
    spec.identifiability = SpatialIdentifiability::None;
    spec.operator_penalties = DuchonOperatorPenaltySpec::all_disabled();
    let fitted = build_duchon_basis(data.view(), &spec).expect("a basis");
    let BasisMetadata::Duchon { radial_reparam: Some(radial), .. } = &fitted.metadata else {
        panic!("the radial columns are not turned");
    };
    spec.radial_reparam = Some(radial.clone());
    let kept = build_duchon_basis(data.view(), &spec).expect("the kept basis");
    let gaps = fitted.design.to_dense() - kept.design.to_dense();
    let worst = gaps.iter().fold(0.0, |worst: f64, gap| worst.max(gap.abs()));
    assert!(worst <= 1e-9 && gaps.iter().all(|gap| gap.is_finite()), "off by {worst:e}");
}
