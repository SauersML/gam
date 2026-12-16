//! The Matérn kernel and its derivatives by the rows share one distance,
//! `r² = Σ exp(2 ψ_a) (t_a − c_a)²` with `ψ = η − mean η`.

use gam::terms::basis::{
    CenterStrategy, MaternBasisSpec, MaternIdentifiability, MaternLengthScale, MaternNu,
    build_matern_basis_literal_aniso, matern_input_location_hessian_nd,
    matern_input_location_jet_nd,
};
use ndarray::{Array2, Array3, Array4, ArrayView2, Axis, array, s};

/// Smooth enough for a slope at a center.
const SMOOTH: [MaternNu; 3] =
    [MaternNu::ThreeHalves, MaternNu::FiveHalves, MaternNu::SevenHalves];

struct Kernel<'a> {
    centers: &'a Array2<f64>,
    length_scale: f64,
    nu: MaternNu,
    /// η
    log_scales: Option<&'a [f64]>,
}

/// With a length scale of 1.
fn unit<'a>(
    centers: &'a Array2<f64>,
    nu: MaternNu,
    log_scales: Option<&'a [f64]>,
) -> Kernel<'a> {
    Kernel { centers, length_scale: 1.0, nu, log_scales }
}

impl Kernel<'_> {
    fn values(&self, points: &Array2<f64>) -> Array2<f64> {
        let spec = MaternBasisSpec {
            periodic: None,
            center_strategy: CenterStrategy::UserProvided(self.centers.clone()),
            length_scale: MaternLengthScale::fixed(self.length_scale),
            nu: self.nu,
            include_intercept: false,
            double_penalty: false,
            identifiability: MaternIdentifiability::None,
            aniso_log_scales: self.log_scales.map(<[f64]>::to_vec),
        };
        let built = build_matern_basis_literal_aniso(points.view(), &spec);
        built.expect("the kernel").design.to_dense()
    }

    fn slopes(&self, points: &Array2<f64>) -> Array3<f64> {
        let (centers, scale) = (self.centers.view(), self.length_scale);
        matern_input_location_jet_nd(points.view(), centers, scale, self.nu, self.log_scales)
            .expect("the first derivatives")
    }

    fn curvatures(&self, points: &Array2<f64>) -> Array4<f64> {
        let (centers, scale) = (self.centers.view(), self.length_scale);
        matern_input_location_hessian_nd(points.view(), centers, scale, self.nu, self.log_scales)
            .expect("the second derivatives")
    }
}

fn gap(a: ArrayView2<'_, f64>, b: ArrayView2<'_, f64>) -> f64 {
    assert_eq!(a.dim(), b.dim());
    a.iter().zip(b).fold(0.0_f64, |most, (a, b)| most.max((a - b).abs() / (1.0 + b.abs())))
}

/// The derivatives once used the plain distance (#437). They also have to leave out a center
/// that the kernel leaves out, as it does with the second of two equal ones (#755).
#[test]
fn matern_derivatives_by_the_rows_match_differences() {
    let square = array![
        [0.27, 0.61],
        [0.83, 0.14],
        [0.55, 0.49],
        [-0.31, 0.72],
        [0.12, -0.44],
        [-0.66, -0.18]
    ];
    let cases: [(&Array2<f64>, Array2<f64>, f64, &[f64], usize); 4] = [
        (&square, array![[0.0, 0.0], [1.0, 0.2], [0.3, 1.1]], 0.8, &[0.9, -0.3], 3),
        (
            &array![[0.2, 0.5, -0.1], [0.7, -0.3, 0.4], [-0.4, 0.1, 0.6], [0.9, 0.8, -0.5]],
            array![[0.0, 0.0, 0.0], [0.6, 0.4, -0.2], [-0.3, 0.5, 0.7]],
            1.1,
            &[0.7, -0.2, 0.15],
            3,
        ),
        (&square, array![[0.0, 0.0], [2.0, 0.1], [4.0, -0.1], [1.0, 0.6]], 1.3, &[0.0; 2], 4),
        (
            &square,
            array![[0.0, 0.0], [1.0, 0.2], [0.3, 1.1], [-0.5, 0.4], [1.0, 0.2]],
            0.8,
            &[0.4, -0.4],
            4,
        ),
    ];
    let step = 1e-5;
    for (points, centers, length_scale, log_scales, width) in &cases {
        for nu in SMOOTH {
            let kernel = Kernel {
                centers,
                length_scale: *length_scale,
                nu,
                log_scales: Some(log_scales),
            };
            let (slopes, curvatures) = (kernel.slopes(points), kernel.curvatures(points));
            let covariates = points.ncols();
            assert_eq!(slopes.dim(), (points.nrows(), *width, covariates), "{nu:?}");
            for axis in 0..covariates {
                let moved = |by: f64| {
                    let mut points = (*points).clone();
                    points.column_mut(axis).mapv_inplace(|v| v + by);
                    points
                };
                let (up, down) = (moved(step), moved(-step));
                let numeric = (kernel.values(&up) - kernel.values(&down)) / (2.0 * step);
                let error = gap(slopes.index_axis(Axis(2), axis), numeric.view());
                assert!(error < 1e-6, "{nu:?}, {centers}: slope {axis} is off by {error:.1e}");
                let numeric = (kernel.slopes(&up) - kernel.slopes(&down)) / (2.0 * step);
                for other in 0..covariates {
                    let exact = curvatures.slice(s![.., .., other, axis]);
                    let error = gap(exact, numeric.index_axis(Axis(2), other));
                    let axes = (other, axis);
                    assert!(error < 1e-6, "{nu:?}: curvature {axes:?} is off by {error:.1e}");
                }
            }
        }
    }
}

/// Scales of zero once meant "take the scales from the centers", so the kernel jumped there
/// (#1042). These centers are eighty times wider along one covariate.
#[test]
fn equal_scales_give_the_plain_distance() {
    let centers = array![[0.0, 0.0], [12.0, 0.18], [27.0, 0.05], [40.0, 0.42], [6.0, 0.31]];
    let points =
        array![[3.0, 0.10], [19.0, 0.27], [33.0, 0.04], [8.0, 0.45], [25.0, 0.20], [38.0, 0.38]];
    for nu in [SMOOTH[0], SMOOTH[1], SMOOTH[2], MaternNu::NineHalves] {
        let plain = unit(&centers, nu, None).values(&points);
        let mut last = f64::INFINITY;
        for size in [1e-3, 1e-6, 1e-9, 0.0] {
            let scaled = unit(&centers, nu, Some(&[size, -size])).values(&points);
            let error = gap(scaled.view(), plain.view());
            assert!(error < last, "{nu:?}: {error:.1e} at {size}, but {last:.1e} before");
            last = error;
        }
        assert!(last < 1e-12, "{nu:?}: scales of zero change the kernel by {last:.1e}");
    }
    let formula = Array2::from_shape_fn((6, 5), |(i, k)| {
        let away = &points.row(i) - &centers.row(k);
        let r = (3.0 * away.dot(&away)).sqrt();
        (1.0 + r) * (-r).exp()
    });
    let plain = unit(&centers, MaternNu::ThreeHalves, None);
    assert!(gap(plain.values(&points).view(), formula.view()) < 1e-12);
    let zero = unit(&centers, MaternNu::ThreeHalves, Some(&[0.0; 2])).slopes(&points);
    let plain = plain.slopes(&points);
    assert!((&plain - &zero).iter().all(|v| v.abs() < 1e-12), "{plain} is not {zero}");
}

/// With `η = (ln 8, 0)` the squared scales are 8 and 1/8, so `r = 2 √2` one unit along the
/// first covariate. The kernel is `(1 + √3 r) exp(−√3 r)`, with the slope `−3 r exp(−√3 r)`.
#[test]
fn a_matern_slope_has_its_closed_form() {
    let log_scales = [8.0_f64.ln(), 0.0];
    let center = array![[0.0, 0.0]];
    let slopes =
        unit(&center, MaternNu::ThreeHalves, Some(&log_scales)).slopes(&array![[1.0, 0.0]]);
    let expected = -24.0 * (-2.0 * 6.0_f64.sqrt()).exp();
    assert!((slopes[[0, 0, 0]] - expected).abs() < 1e-12, "{slopes} is not {expected}");
    assert!(slopes[[0, 0, 1]].abs() < 1e-14, "{slopes}");
}

#[test]
fn matern_derivatives_at_a_center_are_those_of_a_peak() {
    let center = array![[0.5, 0.5]];
    for nu in SMOOTH {
        let kernel = unit(&center, nu, Some(&[0.7, -0.7]));
        let slopes = kernel.slopes(&center);
        assert!(slopes.iter().all(|v| v.abs() < 1e-14), "{nu:?}: {slopes}");
        let curvatures = kernel.curvatures(&center);
        let at = |a: usize, b: usize| curvatures[[0, 0, a, b]];
        let peak = at(0, 0) < 0.0 && at(1, 1) < 0.0 && at(0, 0).is_finite();
        assert!(peak && at(0, 1).abs() + at(1, 0).abs() < 1e-14, "{nu:?}: {curvatures}");
        // exp(2 · 0.7) along the first covariate and exp(−2 · 0.7) along the second.
        assert!((at(0, 0) / at(1, 1) - 2.8_f64.exp()).abs() < 1e-9, "{nu:?}: {curvatures}");
    }
}
