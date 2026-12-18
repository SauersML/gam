#![cfg(test)]
//! The thin-plate side-condition frame `Z = null(P(C)ᵀ)` must be the same
//! orthonormal basis whether a caller hands in raw or mean-centered centers.
//! The dense builder factors knot-mean-centered knots and freezes its radial
//! reparam `V` in that frame; the ψ / log-κ derivatives and the lazy design
//! rebuild `Z` from the RAW frozen centers and apply that `V`. With the RRQR pivots depending on the coordinate
//! location, an offset domain rotated `Z` under the frozen `V`.
use crate::basis::{
    BasisMetadata, BasisWorkspace, CenterStrategy, PenaltySource, SpatialIdentifiability,
    ThinPlateBasisSpec, build_thin_plate_basiswithworkspace, build_thin_plate_penalty_matrices,
    mean_centered_centers, thin_plate_side_conditions,
};
use faer::Side;
use gam_linalg::faer_ndarray::FaerEigh;
use ndarray::Array2;

/// Deterministic scattered 2-D cloud on `offset + scale·[0, 1)²`.
fn scattered_cloud(n: usize, offset: f64, scale: f64) -> Array2<f64> {
    let mut values = Vec::with_capacity(2 * n);
    for i in 0..n {
        let u = ((i as f64) * 0.618_033_988_749_894_9).fract();
        let v = ((i as f64) * 0.754_877_666_246_692_7 + 0.5).fract();
        values.push(offset + scale * u);
        values.push(offset + scale * v);
    }
    Array2::from_shape_vec((n, 2), values).expect("shape")
}

fn max_abs_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    assert_eq!(a.dim(), b.dim(), "shape mismatch");
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

#[test]
fn thin_plate_constraint_frame_is_translation_invariant() {
    for &(offset, scale) in &[(0.0, 1.0), (0.0, 10.0), (100.0, 1.0), (-37.5, 4.0)] {
        let centers = scattered_cloud(20, offset, scale);
        let centered = mean_centered_centers(centers.view());
        let mut ws_raw = BasisWorkspace::default();
        let mut ws_centered = BasisWorkspace::default();
        let (_, z_raw) = thin_plate_side_conditions(centers.view(), &mut ws_raw.cache)
            .expect("raw-center frame");
        let (_, z_centered) =
            thin_plate_side_conditions(centered.view(), &mut ws_centered.cache)
                .expect("centered-center frame");
        let diff = max_abs_diff(&z_raw, &z_centered);
        assert!(
            diff <= 1e-9,
            "offset={offset} scale={scale}: raw and centered centers must give the same Z, \
             max |ΔZ| = {diff:e}"
        );
    }
}

/// A stored penalty times its scale is the penalty itself. For the ridge that is the metric it was
/// built from, on the directions the bending leaves free.
#[test]
fn a_thin_plate_penalty_times_its_scale_is_the_penalty() {
    let (data, length_scale) = (scattered_cloud(60, 0.0, 10.0), 10.0);
    let spec = ThinPlateBasisSpec {
        center_strategy: CenterStrategy::FarthestPoint { num_centers: 14 },
        periodic: None,
        length_scale,
        identifiability: SpatialIdentifiability::OrthogonalToParametric,
        double_penalty: true,
        radial_reparam: None,
    };
    let mut workspace = BasisWorkspace::default();
    let built = build_thin_plate_basiswithworkspace(data.view(), &spec, &mut workspace)
        .expect("thin-plate build");
    let BasisMetadata::ThinPlate {
        centers,
        identifiability_transform: Some(chart),
        radial_reparam: Some(radial),
        ..
    } = &built.metadata
    else {
        panic!("a thin-plate build records its charts");
    };
    let (order, side_conditions) =
        thin_plate_side_conditions(centers.view(), &mut workspace.cache).expect("side conditions");
    let kernel = side_conditions.dot(radial);
    let (bending, ridge) =
        build_thin_plate_penalty_matrices(centers.view(), length_scale, order, &kernel, true)
            .expect("raw penalties");
    let restricted = |raw: &Array2<f64>| chart.t().dot(raw).dot(chart);
    let stored = |source: PenaltySource| {
        let penalty = built
            .active_penalties
            .iter()
            .find(|penalty| penalty.info.source == source)
            .expect("both penalties are active");
        &penalty.matrix * penalty.info.normalization_scale
    };
    let peak = |matrix: &Array2<f64>| matrix.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));

    let bending = restricted(&bending);
    let gap = max_abs_diff(&stored(PenaltySource::Primary), &bending);
    assert!(gap <= 1e-9 * peak(&bending), "bending differs by {gap:e}");

    let metric = restricted(&ridge.expect("a double penalty has a ridge"));
    let (values, directions) = stored(PenaltySource::DoublePenaltyNullspace)
        .eigh(Side::Lower)
        .expect("symmetric ridge");
    let top = values.iter().fold(0.0_f64, |acc, v| acc.max(*v));
    let mut free = 0;
    for (value, direction) in values.iter().zip(directions.columns()) {
        if *value > 1e-9 * top {
            free += 1;
            let wanted = direction.dot(&metric.dot(&direction));
            assert!((value - wanted).abs() <= 1e-9 * top, "ridge {value:e}, metric {wanted:e}");
        }
    }
    assert_eq!(free, 2, "the two slopes are free, the constant belongs to the intercept");
}
