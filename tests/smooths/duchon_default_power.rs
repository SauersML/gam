//! A `duchon(...)` smooth with a length scale and no power takes the power (d − 1)/2, which
//! is not an integer in even dimensions, and the kernel with a length scale needs one. It
//! became 0, and from four dimensions on the kernel was infinite at the origin (#750).

use crate::common::{config, dataset, fit_standard, term_spec};
use gam::basis::{DuchonNullspaceOrder, MaternLengthScale};
use gam::data::EncodedDataset;
use gam::init_parallelism;
use gam::smooth::SmoothBasisSpec;
use gam::test_support::rng::TestRng;

/// Normal noise in `y` and `x1` to `xd`, and the formula of the smooth.
fn case(rows: usize, d: usize, centers: usize) -> (EncodedDataset, String) {
    let mut rng = TestRng::new(750);
    let names: Vec<String> =
        (0..=d).map(|j| if j == 0 { "y".to_string() } else { format!("x{j}") }).collect();
    let values: Vec<Vec<f64>> =
        names.iter().map(|_| (0..rows).map(|_| rng.normal()).collect()).collect();
    let columns: Vec<(&str, &[f64])> =
        names.iter().map(String::as_str).zip(values.iter().map(Vec::as_slice)).collect();
    let smooth = names[1..].join(", ");
    (dataset(&columns), format!("y ~ duchon({smooth}, centers={centers}, length_scale=1.0)"))
}

/// The kernel is finite at the origin for 2(p + s) > d; its first derivative, which the
/// penalties use, needs one more.
#[test]
fn hybrid_duchon_cubic_default_resolves_to_admissible_integer_power() {
    for d in 1..=8 {
        let (data, formula) = case(96, d, 12);
        let spec = term_spec(&formula, &data).unwrap_or_else(|error| panic!("{d}: {error}"));
        let SmoothBasisSpec::Duchon { spec, .. } = &spec.smooth_terms[0].basis else {
            panic!("{d}: {:?}", spec.smooth_terms[0].basis);
        };
        assert_eq!(spec.length_scale, Some(MaternLengthScale::fixed(1.0)), "{d}");
        let power = spec.power;
        assert!(power >= 0.0 && power.fract() == 0.0, "{d}: power {power}");
        let order = match spec.nullspace_order {
            DuchonNullspaceOrder::Zero => 1,
            DuchonNullspaceOrder::Linear => 2,
            DuchonNullspaceOrder::Degree(degree) => degree + 1,
        };
        assert!(2 * (order + power as usize) > d + 1, "{d}: order {order}, power {power}");
        assert!(d % 2 == 0 || power as usize == (d - 1) / 2, "{d}: power {power}");
    }
}

#[test]
fn hybrid_duchon_4d_default_builds_and_fits_via_formula() {
    init_parallelism();
    let (data, formula) = case(240, 4, 10);
    let fit = fit_standard(&formula, &data, &config("gaussian"));
    assert!(fit.fit.beta.iter().all(|value| value.is_finite()));
}
