//! The ridge of the second penalty must hold the functions the bending energy leaves free,
//! and nothing else. It was once built before the intercept was taken out, and then also
//! held a part of the kernel (#1476).

use crate::common::{dataset, spectrum, term_spec};
use gam::basis::PenaltySource;
use gam::smooth::build_term_collection_design;
use ndarray::Array2;

#[test]
fn thin_plate_double_penalty_ridge_lives_in_constrained_null_space() {
    let at = |i: usize| i as f64 / 15.0;
    let x: Vec<f64> = (0..256).map(|i| at(i / 16)).collect();
    let z: Vec<f64> = (0..256).map(|i| at(i % 16)).collect();
    let data = dataset(&[("x", &x), ("z", &z), ("y", &x)]);
    let spec = term_spec("y ~ s(x, z, bs=\"tps\", k=20, double_penalty=TRUE)", &data);
    let design = build_term_collection_design(data.values.view(), &spec.expect("a smooth"));
    let design = design.expect("a design");
    let penalties = &design.smooth.terms[0].active_penalties;
    assert_eq!(penalties.len(), 2);
    let [bending, ridge] = [PenaltySource::Primary, PenaltySource::DoublePenaltyNullspace]
        .map(|source| penalties.iter().find(|penalty| penalty.info.source == source))
        .map(|penalty| &penalty.expect("the bending energy and the ridge").matrix);
    let norm = |matrix: &Array2<f64>| matrix.iter().map(|v| v * v).sum::<f64>().sqrt();
    let overlap = norm(&ridge.dot(bending)) / (norm(ridge) * norm(bending));
    assert!(overlap < 1e-8, "the ridge holds {overlap:.2e} of the kernel");
    // Together they hold every function: the slopes along x and z are in the ridge.
    let (least, _) = spectrum(&(bending / norm(bending) + ridge / norm(ridge)));
    assert!(least > 1e-10, "a function without a penalty: {least:.2e}");
}
