use super::*;
use gam_problem::custom_family::jeffreys_rotated_axis_rows;
use ndarray::{Axis, array};

/// The information `Σ_k c_k·e^{w_k s + x_kᵀβ}·x_k x_kᵀ`: the Hessian in `β` of a scalar, with a
/// parameter `s` of its own. A direction moves both, and each derivative multiplies row `k` by
/// `x_kᵀu + w_k·ds`.
struct Rows {
    x: Array2<f64>,
    c: Array1<f64>,
    w: Array1<f64>,
}

#[derive(Clone)]
struct Point {
    beta: Array1<f64>,
    s: f64,
}

impl Point {
    fn along(&self, step: f64, direction: &Point) -> Point {
        Point {
            beta: &self.beta + &(&direction.beta * step),
            s: self.s + step * direction.s,
        }
    }
}

impl Rows {
    fn derivative(&self, at: &Point, directions: &[&Point]) -> Array2<f64> {
        let mut weight = (&self.w * at.s + self.x.dot(&at.beta)).mapv(f64::exp) * &self.c;
        for direction in directions {
            weight *= &(&self.w * direction.s + self.x.dot(&direction.beta));
        }
        let weighted = &self.x * &weight.insert_axis(Axis(1));
        self.x.t().dot(&weighted)
    }

    fn axis(&self, a: usize) -> Point {
        let beta = Array1::from_shape_fn(self.x.ncols(), |i| if i == a { 1.0 } else { 0.0 });
        Point { beta, s: 0.0 }
    }

    /// `{D^{n+1} I[directions…, e_a]}`.
    fn axes(&self, at: &Point, directions: &[&Point]) -> Vec<Array2<f64>> {
        (0..self.x.ncols())
            .map(|a| {
                let axis = self.axis(a);
                let mut all = directions.to_vec();
                all.push(&axis);
                self.derivative(at, &all)
            })
            .collect()
    }

    /// `{⟨W, D^{n+2} I[directions…, e_a, e_b]⟩}`.
    fn contracted(&self, at: &Point, directions: &[&Point], weight: &Array2<f64>) -> Array2<f64> {
        let p = self.x.ncols();
        Array2::from_shape_fn((p, p), |(a, b)| {
            let (first, second) = (self.axis(a), self.axis(b));
            let mut all = directions.to_vec();
            all.extend([&first, &second]);
            (weight * &self.derivative(at, &all)).sum()
        })
    }
}

/// Every object the engine forms at one point.
struct Snapshot<'a> {
    rows: &'a Rows,
    at: Point,
    plan: JointJeffreysPlan,
    term: JointJeffreysTerm,
    base: JeffreysHphiDriftBase,
}

impl<'a> Snapshot<'a> {
    fn new(rows: &'a Rows, at: &Point, span: &Array2<f64>) -> Self {
        let plan = JointJeffreysPlan::prepare(rows.derivative(at, &[]).view(), span.view())
            .expect("resolved information");
        let axes =
            jeffreys_rotated_axis_rows(&rows.axes(at, &[]), plan.ambient_eigenbasis().view())
                .expect("rotated axes");
        Self {
            rows,
            at: at.clone(),
            term: plan.term_from_rotated_rows(&axes).expect("term"),
            base: JeffreysHphiDriftBase::new(&plan, axes).expect("drift base"),
            plan,
        }
    }

    fn rotated(&self, directions: &[&Point]) -> JeffreysRotatedAxes {
        self.base.rotate_axes(&self.rows.axes(&self.at, directions)).expect("rotated axes")
    }

    fn information(&self, directions: &[&Point]) -> JeffreysRotated {
        self.base.rotate(&self.rows.derivative(&self.at, directions)).expect("rotated derivative")
    }

    fn frame(&self, direction: &Point) -> JeffreysDirectionFrame {
        self.base.direction_frame(self.information(&[direction]), self.rotated(&[direction]))
    }

    fn completion(&self) -> Array2<f64> {
        let point = |u: &Array1<f64>| Point { beta: u.clone(), s: 0.0 };
        self.plan
            .observed_hessian_completion(|u, v| {
                Ok(Some(self.rows.derivative(&self.at, &[&point(u), &point(v)])))
            })
            .expect("completion")
            .expect("second derivatives")
    }

    fn explicit_score(&self, u: &Point) -> Array1<f64> {
        self.base
            .explicit_score(&self.information(&[u]), &self.rotated(&[u]))
            .expect("explicit score")
    }

    fn curvature_drift(&self, u: &Point) -> Array2<f64> {
        self.base
            .curvature_drift(&self.information(&[u]), &self.rotated(&[u]))
            .expect("curvature drift")
    }

    fn completion_drift(&self, u: &Point) -> Array2<f64> {
        self.base
            .completion_drift(
                &self.information(&[u]),
                &|weight| Ok(self.rows.contracted(&self.at, &[], weight)),
                &|weight| Ok(self.rows.contracted(&self.at, &[u], weight)),
            )
            .expect("completion drift")
    }

    fn completion_second_drift(&self, u: &Point, v: &Point) -> Array2<f64> {
        self.base
            .completion_second_drift(
                [&self.information(&[u]), &self.information(&[v]), &self.information(&[u, v])],
                &|weight| Ok(self.rows.contracted(&self.at, &[], weight)),
                &|weight| Ok(self.rows.contracted(&self.at, &[u], weight)),
                &|weight| Ok(self.rows.contracted(&self.at, &[v], weight)),
                &|weight| Ok(self.rows.contracted(&self.at, &[u, v], weight)),
            )
            .expect("second completion drift")
    }
}

/// The fourth-order central difference of `f` along `direction`.
fn difference(
    at: &Point,
    direction: &Point,
    f: impl Fn(&Point) -> Array2<f64>,
) -> Array2<f64> {
    let h = 2e-3;
    let value = |step: f64| f(&at.along(step * h, direction));
    ((value(1.0) - value(-1.0)) * 8.0 - (value(2.0) - value(-2.0))) / (12.0 * h)
}

fn assert_close(what: &str, analytic: &Array2<f64>, reference: &Array2<f64>, tolerance: f64) {
    let largest = |matrix: &Array2<f64>| matrix.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let (error, scale) = (largest(&(analytic - reference)), largest(reference));
    assert!(
        error <= tolerance * scale,
        "{what}: off by {error:e} against {scale:e}\n{analytic}\n{reference}"
    );
}

fn column(values: Array1<f64>) -> Array2<f64> {
    values.insert_axis(Axis(1))
}

fn check_every_derivative(name: &str, rows: &Rows, span: &Array2<f64>) {
    let at = Point { beta: array![0.0, 0.0, 0.0], s: 0.0 };
    let u = Point { beta: array![0.4, -0.3, 0.5], s: 0.3 };
    let v = Point { beta: array![-0.2, 0.6, 0.35], s: -0.45 };
    let here = Snapshot::new(rows, &at, span);
    let snapshot = |point: &Point| Snapshot::new(rows, point, span);
    assert!(here.plan.is_active(), "{name}: the prior acts");

    let value = |point: &Point| Array2::from_elem((1, 1), snapshot(point).term.value);
    for (a, &slope) in here.term.gradient.iter().enumerate() {
        let reference = difference(&at, &rows.axis(a), value);
        assert_close(
            &format!("{name}: score {a}"),
            &Array2::from_elem((1, 1), slope),
            &reference,
            1e-6,
        );
    }
    let along_u = here.base.explicit_value(&here.information(&[&u]));
    assert_close(
        &format!("{name}: explicit derivative"),
        &Array2::from_elem((1, 1), along_u),
        &difference(&at, &u, value),
        1e-6,
    );

    // −∇²Φ, column by column.
    let mut hessian = Array2::zeros((3, 3));
    for b in 0..3 {
        let moved = difference(&at, &rows.axis(b), |point| column(snapshot(point).term.gradient));
        hessian.column_mut(b).assign(&(&moved.column(0) * -1.0));
    }
    let completion = here.completion();
    assert_close(
        &format!("{name}: curvature"),
        &(&here.term.curvature + &completion),
        &hessian,
        1e-6,
    );
    let pairwise = here
        .plan
        .pairwise_completion(|a, b| {
            let (a, b) = (Point { beta: a.clone(), s: 0.0 }, Point { beta: b.clone(), s: 0.0 });
            Ok(Some(rows.derivative(&at, &[&a, &b])))
        })
        .unwrap()
        .unwrap();
    assert_close(&format!("{name}: pairwise completion"), &completion, &pairwise, 1e-10);
    let contracted = rows.contracted(&at, &[], &here.plan.contracted_trace_weight()) * -0.5;
    assert_close(&format!("{name}: contracted completion"), &completion, &contracted, 1e-10);

    assert_close(
        &format!("{name}: explicit score"),
        &column(here.explicit_score(&u)),
        &difference(&at, &u, |point| column(snapshot(point).term.gradient)),
        1e-6,
    );
    assert_close(
        &format!("{name}: curvature drift"),
        &here.curvature_drift(&u),
        &difference(&at, &u, |point| snapshot(point).term.curvature),
        1e-6,
    );
    let completion_drift = here.completion_drift(&u);
    assert_close(
        &format!("{name}: completion drift"),
        &completion_drift,
        &difference(&at, &u, |point| snapshot(point).completion()),
        1e-6,
    );
    let coefficient = Point { beta: v.beta.clone(), s: 0.0 };
    let action = here
        .base
        .completion_drift_action(
            &here.information(&[&u]),
            &here.rotated(&[&coefficient]),
            &here.base.against_kernel(&here.rotated(&[&u, &coefficient])),
        )
        .unwrap();
    assert_close(
        &format!("{name}: completion drift action"),
        &column(action),
        &column(completion_drift.dot(&v.beta)),
        1e-9,
    );

    check_sums_of_axes(name, &here, &u, &v.beta);
    check_traces(name, &here, &[&u, &v]);
    let (frame_u, frame_v) = (here.frame(&u), here.frame(&v));
    let mixed = here.information(&[&u, &v]);
    let mixed_axes = here.rotated(&[&u, &v]);
    let pair = here.base.explicit_score_pair(&frame_u, &frame_v, &mixed, &mixed_axes).unwrap();
    assert_close(
        &format!("{name}: second explicit score"),
        &column(pair),
        &difference(&at, &v, |point| column(snapshot(point).explicit_score(&u))),
        1e-6,
    );
    assert_close(
        &format!("{name}: second curvature drift"),
        &here.base.curvature_second_drift(&frame_u, &frame_v, &mixed, &mixed_axes).unwrap(),
        &difference(&at, &v, |point| snapshot(point).curvature_drift(&u)),
        1e-6,
    );
    assert_close(
        &format!("{name}: second completion drift"),
        &here.completion_second_drift(&u, &v),
        &difference(&at, &v, |point| snapshot(point).completion_drift(&u)),
        1e-6,
    );
    let mixed_value =
        here.base.explicit_value_pair(frame_u.information(), frame_v.information(), &mixed);
    let reference = difference(&at, &v, |point| {
        let moved = snapshot(point);
        Array2::from_elem((1, 1), moved.base.explicit_value(&moved.information(&[&u])))
    });
    assert_close(
        &format!("{name}: mixed explicit derivative"),
        &Array2::from_elem((1, 1), mixed_value),
        &reference,
        1e-6,
    );
}

/// A derivative along a coefficient vector is the sum of those along the axes.
fn check_sums_of_axes(name: &str, here: &Snapshot<'_>, u: &Point, v: &Array1<f64>) {
    let along = Point { beta: v.clone(), s: 0.0 };
    let close = |what: &str, sum: JeffreysRotated, formed: JeffreysRotated| {
        assert_close(&format!("{name}: {what} as a sum"), &sum.0, &formed.0, 1e-12);
    };
    close("the derivative", here.base.information(v), here.information(&[&along]));
    close("the second derivative", here.rotated(&[u]).along(v), here.information(&[u, &along]));
}

/// The contracted traces against those of the formed drifts.
fn check_traces(name: &str, here: &Snapshot<'_>, points: &[&Point]) {
    let factor = array![[0.7, -0.2], [0.1, 0.9], [-0.4, 0.3]];
    let trace = here.base.curvature_trace(&factor);
    let of = |drift: Array2<f64>| factor.t().dot(&drift.dot(&factor)).diag().sum();
    let family = |axes: JeffreysRotatedAxes| (&axes.rows * trace.axis_weights()).sum();
    let points: Vec<Point> =
        points.iter().map(|point| Point { beta: point.beta.clone(), s: 0.0 }).collect();
    let frames: Vec<_> = points.iter().map(|point| Arc::new(here.frame(point))).collect();
    let directions = Array2::from_shape_fn((3, points.len()), |(a, u)| points[u].beta[a]);
    let curvature = trace.curvature(&directions, &frames).unwrap();
    for (u, point) in points.iter().enumerate() {
        let traced = trace.slope().dot(&point.beta) + family(here.rotated(&[point]));
        let formed = of(here.curvature_drift(point));
        assert!((traced - formed).abs() <= 1e-9 * formed.abs(), "{name}: {traced} {formed}");
        for (v, other) in points.iter().enumerate() {
            let axes = here.rotated(&[point, other]);
            let mixed = here.information(&[point, other]);
            let formed =
                here.base.curvature_second_drift(&frames[u], &frames[v], &mixed, &axes).unwrap();
            let (traced, formed) = (curvature[[u, v]] + family(axes), of(formed));
            assert!((traced - formed).abs() <= 1e-9 * formed.abs(), "{name}: {traced} {formed}");
        }
    }
}

/// Every derivative against differences of the one below it: on the logarithm, on the way to
/// silence, beside silent directions, at the resolution, at a threefold eigenvalue, and on a span
/// narrower than the coefficients.
#[test]
fn every_derivative_is_that_of_the_value() {
    let whole = Array2::eye(3);
    let narrow = array![[1.0, 2.0], [2.0, 1.0], [2.0, -2.0]] / 3.0;
    let x = array![
        [1.0, 0.2, 0.1],
        [-0.4, 1.1, 0.3],
        [0.7, -0.8, -0.2],
        [0.3, 0.9, 0.4],
        [0.2, -0.1, 1.0],
        [-0.3, 0.4, 0.9],
    ];
    let w = array![0.5, -0.3, 0.8, 0.1, -0.6, 0.4];
    for (name, c, span) in [
        ("sparse", array![0.1, 0.2, 0.1, 0.15, 0.05, 0.08], &whole),
        ("sparse, narrow", array![0.1, 0.2, 0.1, 0.15, 0.05, 0.08], &narrow),
        ("fading", array![5.0, 8.0, 6.0, 9.0, 4.0, 3.0], &whole),
        ("fading, narrow", array![5.0, 8.0, 6.0, 9.0, 4.0, 3.0], &narrow),
        ("half silent", array![400.0, 300.0, 500.0, 200.0, 0.5, 0.2], &whole),
        // Those rows silence both directions of the narrow span. These leave one of them open.
        ("half silent, narrow", array![5.0, 300.0, 2.0, 3.0, 0.5, 0.2], &narrow),
    ] {
        check_every_derivative(name, &Rows { x: x.clone(), c, w: w.clone() }, span);
    }
    // The third direction carries a few ten-thousandths of an observation.
    let mut barely = x.clone();
    barely.slice_mut(ndarray::s![..4, 2]).fill(0.0);
    let rows = Rows { x: barely, c: array![1.0, 1.0, 1.0, 1.0, 1e-4, 2e-4], w: w.clone() };
    check_every_derivative("barely resolved", &rows, &whole);
    let tetrahedron =
        array![[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]];
    let rows = Rows {
        x: tetrahedron,
        c: Array1::from_elem(4, 0.3),
        w: array![0.5, -0.3, 0.8, 0.1],
    };
    check_every_derivative("threefold", &rows, &whole);
}

/// The slope of a density from the few open directions is that from every coefficient, in any units
/// of them.
#[test]
fn the_slope_of_a_density_reads_the_open_directions() {
    let x = array![[1.0, 2e5, 1e-7], [-0.4, 1e6, 3e-7], [0.7, -8e5, -2e-7], [0.3, 9e5, 4e-7]];
    let rows = Rows { x, c: array![0.3, 900.0, 0.2, 0.7], w: Array1::zeros(4) };
    let at = Point { beta: array![0.2, 3e-7, 1e6], s: 0.0 };
    let span = Array2::from_diag(&array![1.0, 1e-6, 1e6]);
    let plan = JointJeffreysPlan::prepare(rows.derivative(&at, &[]).view(), span.view()).unwrap();
    let (_, weight) = plan.density().expect("a density");
    let slope = plan
        .observed_hessian_slope(|u| {
            Ok(Some(rows.derivative(&at, &[&Point { beta: u.clone(), s: 0.0 }])))
        })
        .unwrap()
        .expect("a slope");
    for (slope, axis) in slope.iter().zip(rows.axes(&at, &[])) {
        let products = &weight * &axis;
        let magnitude = products.mapv(f64::abs).sum();
        assert!((slope - products.sum()).abs() < 1e-9 * magnitude, "{slope}, {products}");
    }
}

/// Data that identify every direction leave nothing of the prior.
#[test]
fn the_term_is_silent_where_the_data_suffice() {
    let information = array![[400.0, 30.0], [30.0, 250.0]];
    let plan = JointJeffreysPlan::prepare(information.view(), Array2::eye(2).view()).unwrap();
    assert!(!plan.is_active());
    assert!(plan.value().abs() < f64::EPSILON);
    assert!(!plan.is_under_identified() && !plan.reduced_information_is_singular());
    let scarce = array![[400.0, 0.0], [0.0, 0.5]];
    let plan = JointJeffreysPlan::prepare(scarce.view(), Array2::eye(2).view()).unwrap();
    assert!(plan.is_active() && plan.is_under_identified());
    assert!(!plan.reduced_information_is_singular());
}

/// A posterior has the prior of the fit where the data say something, and none of it where they
/// say nothing about a direction.
#[test]
fn a_density_ends_where_a_direction_has_no_information() {
    let information = array![[0.5, 0.2], [0.2, 40.0]];
    let plan = JointJeffreysPlan::prepare(information.view(), Array2::eye(2).view()).unwrap();
    let (value, weight) = plan.density().expect("a density");
    assert!((value - plan.value()).abs() < 1e-6);
    let apart = weight - plan.contracted_trace_weight();
    assert!(apart.iter().all(|gap| gap.abs() < 1e-6), "{apart}");
    let silent = array![[1e-30, 0.0], [0.0, 40.0]];
    let plan = JointJeffreysPlan::prepare(silent.view(), Array2::eye(2).view()).unwrap();
    assert!(plan.value().is_finite() && plan.density().is_none());
}

/// #3345: on one direction the score moves with the information as `½·a·d'(λ)`.
#[test]
fn the_score_band_is_the_information_band_through_the_slope() {
    let plan =
        JointJeffreysPlan::prepare(array![[0.5, 0.2], [0.2, 40.0]].view(), array![[1.0], [0.0]].view())
            .unwrap();
    let band = plan.information_rounding_band;
    assert!(band > 0.0 && band < 1e3 * f64::EPSILON);
    let term = plan.term_from_rotated_rows(&array![[0.3], [-0.7]]).unwrap();
    let curvature = (spectral::slope(0.5 + 1e-4) - spectral::slope(0.5 - 1e-4)) / 2e-4;
    for (k, a) in [0.3, -0.7].into_iter().enumerate() {
        let expected = 0.5 * band * (curvature * a).abs();
        assert!((term.score_rounding_band[k] / expected - 1.0).abs() < 1e-6);
    }
    let scaled = term.clone().scaled(-2.0);
    assert_eq!(scaled.score_rounding_band, &term.score_rounding_band * 2.0);
}

/// #2668: the family's entrywise band enters as the Frobenius norm of its reduction.
#[test]
fn the_assembly_band_enters_the_information_and_value_bands() {
    let h = array![[0.5, 0.2], [0.2, 0.9]];
    let z = array![[0.6], [-0.8]];
    let band = array![[1.0e-12, 2.0e-12], [2.0e-12, 3.0e-12]];
    let bare = JointJeffreysPlan::prepare(h.view(), z.view()).unwrap();
    let banded =
        JointJeffreysPlan::prepare_with_assembly_band(h.view(), z.view(), Some(band.view()))
            .unwrap();
    let reduced = 0.36 * 1.0e-12 + 2.0 * 0.48 * 2.0e-12 + 0.64 * 3.0e-12;
    let growth = banded.information_rounding_band - bare.information_rounding_band;
    assert!((growth / reduced - 1.0).abs() < 1e-12);
    let slope = bare.differences.slopes()[0];
    let value_growth = banded.value_roundoff_bound() - bare.value_roundoff_bound();
    assert!((value_growth / (0.5 * reduced * slope) - 1.0).abs() < 1e-12);
    let unbounded = array![[1.0, f64::NAN], [0.0, 1.0]];
    assert!(
        JointJeffreysPlan::prepare_with_assembly_band(h.view(), z.view(), Some(unbounded.view()))
            .is_err()
    );
}

/// #979: a span on which nothing is resolved from zero is refused, measured against its own
/// formation band, and every resolved one is priced however small its scale.
#[test]
fn an_unresolved_information_is_refused() {
    let half = std::f64::consts::FRAC_1_SQRT_2;
    let cancelling = array![[1.0e8, -1.0e8], [-1.0e8, 1.0e8]];
    for (h, z) in [
        (array![[0.0, 0.0], [0.0, 1.0e6]], array![[1.0], [0.0]]),
        (cancelling.clone(), array![[half], [half]]),
    ] {
        let reason = JointJeffreysPlan::prepare(h.view(), z.view()).err().expect("refused");
        assert!(reason.contains("no eigenvalue resolved from zero"), "{reason}");
        let diagnosed = JointJeffreysPlan::diagnose(h.view(), z.view()).unwrap();
        assert!(diagnosed.reduced_information_is_singular() && diagnosed.is_under_identified());
    }
    let mut informative = cancelling;
    informative[[0, 0]] += 2.0e-3;
    JointJeffreysPlan::prepare(informative.view(), array![[half], [half]].view()).unwrap();
    let tiny = array![[5.0e-179, 0.0], [0.0, 2.4e-179]];
    assert!(JointJeffreysPlan::prepare(tiny.view(), Array2::eye(2).view()).unwrap().is_active());
    // The band reads only the entries the span reaches.
    let beside = array![[1.0e-9, 0.0], [0.0, 1.0e8]];
    let plan = JointJeffreysPlan::prepare(beside.view(), array![[1.0], [0.0]].view()).unwrap();
    assert_eq!(plan.information_extrema(), (1.0e-9, 1.0e-9));
}

/// The span is what no penalty reaches: everything, a kernel, or nothing.
#[test]
fn the_span_is_the_kernel_of_the_penalty() {
    let deficient = Array2::from_diag(&array![0.0, 0.0, 5.0]);
    for (penalty, dimension) in [
        (Array2::zeros((3, 3)), 3),
        (deficient, 2),
        (Array2::eye(4) * 2.0, 0),
        (Array2::zeros((0, 0)), 0),
    ] {
        let span = jeffreys_subspace_from_penalty(penalty.view()).unwrap();
        assert_eq!(span.dim(), (penalty.nrows(), dimension));
        let gram = span.t().dot(&span) - Array2::<f64>::eye(dimension);
        assert!(gram.iter().all(|value| value.abs() < 1e-12));
    }
}

/// A family without second information derivatives has no completion, and says so.
#[test]
fn a_missing_second_derivative_is_no_completion() {
    let plan =
        JointJeffreysPlan::prepare(Array2::eye(2).view(), Array2::eye(2).view()).unwrap();
    assert!(plan.observed_hessian_completion(|_, _| Ok(None)).unwrap().is_none());
    assert!(plan.observed_hessian_slope(|_| Ok(None)).unwrap().is_none());
    assert!(plan.pairwise_completion(|_, _| Ok(None)).unwrap().is_none());
    assert!(plan.term_from_rotated_rows(&Array2::zeros((2, 3))).is_err());
}
