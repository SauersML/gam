//! The columns and the penalties of a Duchon spline: its bending energy, a ridge on the
//! linear part, and the squares of its values and slopes at a sample of the rows.

use crate::common::spectrum;
use faer::Side;
use gam::basis::{
    BasisBuildResult, BasisMetadata, CenterStrategy, DuchonBasisSpec, DuchonNullspaceOrder,
    DuchonOperatorPenaltySpec, MaternLengthScale, OneDimensionalBoundary, PenaltySource,
    SpatialIdentifiability, build_duchon_basis,
};
use gam::faer_ndarray::FaerCholesky;
use ndarray::{Array1, Array2, s};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Uniform};

/// `n` rows in `[-1, 1]^d`.
pub(crate) fn synthetic_data(n: usize, d: usize, seed: u64) -> Array2<f64> {
    let mut rng = StdRng::seed_from_u64(seed);
    let side = Uniform::new(-1.0_f64, 1.0).expect("a range");
    Array2::from_shape_simple_fn((n, d), || side.sample(&mut rng))
}

/// The cubic spline of `d` covariates, before the intercept is taken out.
fn cubic(centers: usize, d: usize) -> DuchonBasisSpec {
    DuchonBasisSpec {
        radial_reparam: None,
        center_strategy: CenterStrategy::FarthestPoint { num_centers: centers },
        periodic: None,
        length_scale: None,
        power: (d as f64 - 1.0) / 2.0,
        nullspace_order: DuchonNullspaceOrder::Linear,
        identifiability: SpatialIdentifiability::None,
        aniso_log_scales: None,
        operator_penalties: DuchonOperatorPenaltySpec::default(),
        boundary: OneDimensionalBoundary::default(),
    }
}

fn build(data: &Array2<f64>, spec: &DuchonBasisSpec) -> BasisBuildResult {
    build_duchon_basis(data.view(), spec).expect("a Duchon basis")
}

/// The kernel gives up as many columns as the polynomials take, so there is one column for
/// each center, and one less without the intercept.
#[test]
fn a_duchon_design_has_one_column_for_each_center() {
    let (d, k) = (3, 20);
    let data = synthetic_data(200, d, 46);
    for (nullspace_order, monomials) in [
        (DuchonNullspaceOrder::Zero, 1),
        (DuchonNullspaceOrder::Linear, 4),
        (DuchonNullspaceOrder::Degree(2), 10),
    ] {
        let spec = DuchonBasisSpec { nullspace_order, ..cubic(k, d) };
        let built = build(&data, &spec);
        let design = built.design.to_dense();
        assert_eq!(design.ncols(), k, "{nullspace_order:?}");
        for penalty in &built.active_penalties {
            assert_eq!(penalty.matrix.dim(), (k, k), "{:?}", penalty.info.source);
        }
        // The last columns are the monomials about the mean of the centers.
        let BasisMetadata::Duchon { centers, .. } = &built.metadata else {
            panic!("the metadata are {:?}", built.metadata);
        };
        let polynomials = design.slice(s![.., k - monomials..]);
        assert!(polynomials.column(0).iter().all(|v| (v - 1.0).abs() < 1e-12));
        for (j, column) in polynomials.columns().into_iter().skip(1).take(d).enumerate() {
            let mean = centers.column(j).sum() / k as f64;
            let gap = column.iter().zip(data.column(j)).map(|(a, x)| (a - (x - mean)).abs());
            assert!(gap.fold(0.0, f64::max) < 1e-12, "{nullspace_order:?}: covariate {j}");
        }
        // The kernel does not hold them a second time.
        let length = design.map_axis(ndarray::Axis(0), |column| column.dot(&column).sqrt());
        let unit = &design / &length;
        let (least, greatest) = spectrum(&unit.t().dot(&unit));
        assert!(least > 1e-12 * greatest, "{nullspace_order:?}: {least} of {greatest}");

        let identifiability = SpatialIdentifiability::OrthogonalToParametric;
        let centered = build(&data, &DuchonBasisSpec { identifiability, ..spec });
        assert_eq!(centered.design.ncols(), k - 1, "{nullspace_order:?} without the intercept");
    }
}

/// Every penalty is on at first, and the fit turns off what it does not need. With one scale
/// for each axis the slope has one penalty for each axis.
#[test]
fn a_duchon_spline_starts_with_every_penalty() {
    use PenaltySource::{
        DoublePenaltyNullspace, OperatorMass, OperatorRelevance, OperatorTension, Primary,
    };
    let sources = |d: usize, aniso_log_scales: Option<Vec<f64>>| -> Vec<PenaltySource> {
        let spec = DuchonBasisSpec { aniso_log_scales, ..cubic(20, d) };
        let built = build(&synthetic_data(400, d, 7), &spec);
        built.active_penalties.iter().map(|penalty| penalty.info.source.clone()).collect()
    };
    let shared = [Primary, DoublePenaltyNullspace, OperatorMass];
    for (found, slopes) in [
        (sources(1, None), vec![OperatorTension]),
        (sources(2, None), vec![OperatorTension]),
        (
            sources(2, Some(vec![0.0; 2])),
            vec![OperatorRelevance { axis: 0 }, OperatorRelevance { axis: 1 }],
        ),
    ] {
        assert_eq!(found.len(), shared.len() + slopes.len(), "{found:?}");
        assert!(shared.iter().chain(&slopes).all(|source| found.contains(source)), "{found:?}");
    }
}

/// Beside the norm of a kernel with a length scale, penalties on the values and the slopes made the
/// fit slower and no better (#1718).
#[test]
fn penalties_on_values_and_slopes_need_a_kernel_without_a_length_scale_1718() {
    let data = synthetic_data(60, 2, 3);
    let length_scale = Some(MaternLengthScale::fixed(1.0));
    let spec = DuchonBasisSpec { length_scale, power: 1.0, ..cubic(12, 2) };
    let error = build_duchon_basis(data.view(), &spec).err().expect("a refusal");
    assert!(error.to_string().contains("all_disabled()"), "{error}");

    let operator_penalties = DuchonOperatorPenaltySpec::all_disabled();
    let built = build(&data, &DuchonBasisSpec { operator_penalties, ..spec });
    let sources: Vec<_> = built.active_penalties.iter().map(|p| p.info.source.clone()).collect();
    assert_eq!(sources, [PenaltySource::Primary, PenaltySource::DoublePenaltyNullspace]);
}

/// `c' S c` is the penalty of the function with the coefficients `c`. The bending energy is
/// zero for a line, which the ridge then has to hold. The sample of rows must see a wave as
/// short as the centers can follow.
#[test]
fn duchon_penalties_are_zero_only_where_they_should_be() {
    let k = 24;
    let data = synthetic_data(400, 2, 11);
    let built = build(&data, &cubic(k, 2));
    let design = built.design.to_dense();
    let mut gram = design.t().dot(&design);
    let ridge = 1e-10 * gram.diag().fold(1.0, |most: f64, v| most.max(*v));
    gram.diag_mut().mapv_inplace(|v| v + ridge);
    let gram = gram.cholesky(Side::Lower).expect("a positive definite matrix");
    let coefficients = |truth: &dyn Fn(f64, f64) -> f64, error: f64| {
        let target: Array1<f64> = data.rows().into_iter().map(|x| truth(x[0], x[1])).collect();
        let found = gram.solvevec(&design.t().dot(&target));
        let missed = design.dot(&found) - &target;
        assert!(missed.dot(&missed) < error * error * target.dot(&target), "not in the basis");
        found
    };
    // Six distances between centers to a wave.
    let length = 6.0 * (4.0 / k as f64).sqrt();
    let constant = coefficients(&|_, _| 0.7, 1e-6);
    let line = coefficients(&|x, z| 0.4 + x + 2.0 * z, 1e-6);
    let wave = coefficients(&|x, _| (std::f64::consts::TAU * x / length).sin(), 0.032);
    for (source, seen) in [
        (PenaltySource::Primary, [false, false, true]),
        (PenaltySource::DoublePenaltyNullspace, [false, true, true]),
        (PenaltySource::OperatorTension, [false, true, true]),
        (PenaltySource::OperatorMass, [false, true, true]),
    ] {
        let penalty = built.active_penalties.iter().find(|penalty| penalty.info.source == source);
        let matrix = &penalty.unwrap_or_else(|| panic!("no {source:?} penalty")).matrix;
        let trace = matrix.diag().sum();
        assert!(trace > 1e-6, "{source:?} is empty");
        for ((name, c), seen) in
            [("constant", &constant), ("line", &line), ("wave", &wave)].into_iter().zip(seen)
        {
            let energy = c.dot(&matrix.dot(c)) / trace;
            eprintln!("{source:?} of the {name}: {energy:.2e} of its trace");
            let right = if seen { energy > 1e-3 } else { energy < 1e-6 };
            assert!(right, "{source:?} of the {name} is {energy:.2e} of its trace");
        }
    }
}

/// With 2 (2 + 1) = 6 powers in ten dimensions the kernel is infinite at its center.
#[test]
fn a_duchon_kernel_without_a_value_at_its_center_is_refused() {
    let data = synthetic_data(200, 10, 5);
    for nullspace_order in [DuchonNullspaceOrder::Zero, DuchonNullspaceOrder::Linear] {
        let spec = DuchonBasisSpec { power: 1.0, nullspace_order, ..cubic(36, 10) };
        let error = build_duchon_basis(data.view(), &spec).err().expect("no value at the center");
        assert!(error.to_string().contains("pointwise kernel values"), "{error}");
    }
}

/// A raw penalty put the smoothing parameter on the scale of the basis (#1366).
#[test]
fn the_penalty_of_a_cyclic_duchon_spline_has_norm_one() {
    let x = Array2::from_shape_vec((5, 1), vec![0.0, 0.2, 0.5, 0.8, 1.0]).expect("rows");
    let centers = Array2::from_shape_fn((6, 1), |(i, _)| i as f64 / 6.0);
    let spec = DuchonBasisSpec {
        center_strategy: CenterStrategy::UserProvided(centers),
        length_scale: Some(MaternLengthScale::auto_resolved(0.25)),
        operator_penalties: DuchonOperatorPenaltySpec::all_disabled(),
        power: 2.0,
        nullspace_order: DuchonNullspaceOrder::Zero,
        boundary: OneDimensionalBoundary::Cyclic { start: 0.0, end: 1.0 },
        ..cubic(6, 1)
    };
    let built = build(&x, &spec);
    assert_eq!(built.active_penalties.len(), 1);
    let penalty = &built.active_penalties[0];
    assert_eq!(penalty.info.source, PenaltySource::Primary);
    let norm = penalty.matrix.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!((norm - 1.0).abs() < 1e-9, "the norm is {norm}");
}
