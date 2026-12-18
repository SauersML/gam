//! The covariance of several latent scores and the rigid survival row value,
//! each against its definition written out here.

use gam::families::bms::{
    ConditionalScoreCovariance, MarginalSlopeCovariance, MarginalSlopeCovarianceShape,
    ScoreCovarianceField, marginal_slope_covariance_from_scores,
};
use gam::families::survival::marginal_slope::{
    RigidVectorValueWorkspace, survival_marginal_slope_vector_neglog,
};
use gam::probability::normal_cdf;
use gam::test_support::rng::TestRng;
use ndarray::{Array1, Array2, Axis, array, concatenate};

const GUARD: f64 = 1e-6;

#[derive(Clone, Debug)]
struct Row {
    q: [f64; 2],
    qd1: f64,
    slopes: Vec<f64>,
    z: Vec<f64>,
    weight: f64,
    entry_weight: f64,
    event: f64,
    probit_scale: f64,
}

impl Row {
    fn random(rng: &mut TestRng, k: usize) -> Self {
        let mut between = |low: f64, high: f64| low + (high - low) * rng.unit();
        let entry = between(-1.2, 1.2);
        Self {
            q: [entry, entry + between(0.05, 1.5)],
            qd1: between(0.1, 2.5),
            slopes: (0..k).map(|_| between(-0.6, 0.6)).collect(),
            z: (0..k).map(|_| between(-1.5, 1.5)).collect(),
            weight: between(0.3, 2.0),
            entry_weight: between(0.3, 2.0),
            event: between(0.0, 2.0).floor(),
            probit_scale: between(0.5, 1.4),
        }
    }

    fn value_at(&self, field: &ScoreCovarianceField, index: usize) -> Result<f64, String> {
        survival_marginal_slope_vector_neglog(
            index,
            self.q[0],
            self.q[1],
            self.qd1,
            &self.slopes,
            &self.z,
            &RigidVectorValueWorkspace::new(field),
            self.weight,
            self.entry_weight,
            self.event,
            GUARD,
            self.probit_scale,
        )
    }

    fn value(&self, covariance: &MarginalSlopeCovariance) -> Result<f64, String> {
        self.value_at(&covariance.clone().into(), 0)
    }

    /// With `r = s·g` and `c = √(1 + rᵀΣr)` the row has the probit index
    /// `η(q) = q·c + rᵀz`, survives to `q` with probability `Φ(−η)`, and has the
    /// event density `φ(η₁)·q'₁·c`.
    fn by_definition(&self, sigma: &Array2<f64>) -> f64 {
        let r = Array1::from_iter(self.slopes.iter().map(|g| self.probit_scale * g));
        let c = (1.0 + r.dot(&sigma.dot(&r))).sqrt();
        let shift: f64 = r.iter().zip(&self.z).map(|(r, z)| r * z).sum();
        let [entry, exit] = self.q.map(|q| q * c + shift);
        let survival = normal_cdf(-exit).ln();
        let density = -0.5 * (exit * exit + std::f64::consts::TAU.ln()) + (self.qd1 * c).ln();
        self.entry_weight * normal_cdf(-entry).ln()
            - self.weight * ((1.0 - self.event) * survival + self.event * density)
    }
}

/// One covariance of each representation.
fn covariances(rng: &mut TestRng, k: usize) -> [MarginalSlopeCovariance; 3] {
    let factor = Array2::from_shape_simple_fn((k, k), || 1.8 * rng.unit() - 0.9);
    let full = factor.dot(&factor.t()) + Array2::<f64>::eye(k) * 0.1;
    let diagonal = Array1::from_shape_simple_fn(k, || 0.05 + 1.95 * rng.unit());
    let rank = 1 + k / 2;
    [
        MarginalSlopeCovariance::full(full),
        MarginalSlopeCovariance::diagonal(diagonal),
        MarginalSlopeCovariance::low_rank(factor.slice(ndarray::s![.., ..rank]).to_owned()),
    ]
    .map(|covariance| covariance.expect("valid covariance"))
}

/// Also a derivative just above the guard and a very large one, because no
/// barrier may leak above the guard, and a rescaled score: `z/κ`, `κg` and
/// `Σ/κ²` are the same model (#2764).
#[test]
fn row_value_matches_its_definition() {
    for k in 1..=6 {
        for seed in 0..40 {
            let mut rng = TestRng::new(1000 * k as u64 + seed);
            for covariance in covariances(&mut rng, k) {
                let sigma = covariance.to_dense();
                let row = Row::random(&mut rng, k);
                let kappa = 10.0;
                let rescaled = Row {
                    slopes: row.slopes.iter().map(|g| g * kappa).collect(),
                    z: row.z.iter().map(|z| z / kappa).collect(),
                    ..row.clone()
                };
                let rescaled_covariance =
                    MarginalSlopeCovariance::full(&sigma / (kappa * kappa)).expect("rescaled");
                let mut cases = vec![(rescaled, &rescaled_covariance, row.by_definition(&sigma))];
                for qd1 in [row.qd1, 1.01 * GUARD, 1e6] {
                    let row = Row { qd1, ..row.clone() };
                    let expected = row.by_definition(&sigma);
                    cases.push((row, &covariance, expected));
                }
                for (row, covariance, expected) in cases {
                    let actual = row.value(covariance).expect("row value");
                    // Several scores go through an eigenvalue square root of `Σ`.
                    let bound = if k == 1 { 1e-14 } else { 1e-13 * k as f64 };
                    assert!(
                        (actual - expected).abs() <= bound * (1.0 + expected.abs()),
                        "k={k} seed={seed} {:?}: {actual:e} against {expected:e} at {row:?}",
                        covariance.shape()
                    );
                }
                let unweighted = Row { weight: 0.0, entry_weight: 0.0, ..row };
                let zero = unweighted.value(&covariance).expect("row value");
                assert_eq!(zero, 0.0, "a row of zero weight");
            }
        }
    }
}

#[test]
fn row_value_refuses_bad_input() {
    let covariance = MarginalSlopeCovariance::full(array![[1.0, 0.2], [0.2, 0.8]]).expect("Σ");
    let good = Row {
        q: [0.1, 0.4],
        qd1: 0.9,
        slopes: vec![0.3, -0.2],
        z: vec![0.5, -0.4],
        weight: 1.0,
        entry_weight: 1.0,
        event: 1.0,
        probit_scale: 0.9,
    };
    assert!(good.value(&covariance).expect("good row").is_finite());

    let error = Row { qd1: 0.1 * GUARD, ..good.clone() }
        .value(&covariance)
        .expect_err("a derivative below the guard");
    assert!(error.contains("monotonicity violated"), "{error}");

    for (slopes, z) in [(2, 1), (3, 2), (3, 3)] {
        let row = Row { slopes: vec![0.3; slopes], z: vec![0.5; z], ..good.clone() };
        row.value(&covariance).expect_err("a dimension that differs from the covariance");
    }

    let (nan, infinite) = (f64::NAN, f64::INFINITY);
    for row in [
        Row { q: [nan, 0.4], ..good.clone() },
        Row { q: [0.1, infinite], ..good.clone() },
        Row { qd1: nan, ..good.clone() },
        Row { slopes: vec![nan, -0.2], ..good.clone() },
        Row { z: vec![infinite, -0.4], ..good.clone() },
        Row { weight: nan, entry_weight: nan, ..good.clone() },
        Row { probit_scale: infinite, ..good.clone() },
    ] {
        let value = row.value(&covariance);
        assert!(!value.as_ref().is_ok_and(|v| v.is_finite()), "{row:?} gave {value:?}");
    }
}

/// The scores and weights of one case, and whether its covariance is diagonal.
fn covariance_cases() -> Vec<(&'static str, Array2<f64>, Array1<f64>, bool)> {
    let mut rng = TestRng::new(0xC0FF_EE00);
    let mut normal = |n: usize, k: usize| Array2::from_shape_simple_fn((n, k), || rng.normal());
    let mut cases = Vec::new();
    let mut case = |label, scores: Array2<f64>, diagonal| {
        let weights = Array1::ones(scores.nrows());
        cases.push((label, scores, weights, diagonal));
    };
    case("independent draws", normal(2_000, 4), false);
    case("fewer rows than scores", normal(3, 4), false);
    case("as many rows as scores", normal(4, 4), false);
    // Near and exact dependencies keep their coupling: the representation is
    // geometry, not a significance test or an approximate rank.
    for (label, mix, noise) in [
        ("a near multiple", [1.5, 0.0], 1e-3),
        ("a near duplicate", [1.0, 0.0], 1e-3),
        ("a near sum", [0.5, 0.5], 1e-3),
        ("an exact multiple", [1.7, 0.0], 0.0),
    ] {
        let mut scores = normal(500, 3);
        let sum = &scores.column(0) * mix[0] + &scores.column(1) * mix[1];
        let last = &sum + &(&scores.column(2) * noise);
        scores.column_mut(2).assign(&last);
        case(label, scores, false);
    }
    // Disjoint supports have no raw cross-products, but `Cov = −E[x]E[y]` (#2823).
    case(
        "disjoint supports with a mean",
        array![[1.0, 0.0], [1.1, 0.0], [0.0, 2.0], [0.0, 1.8]],
        false,
    );
    case(
        "disjoint supports without a mean",
        array![[1.0, 0.0], [-1.0, 0.0], [0.0, 2.0], [0.0, -2.0]],
        true,
    );
    // Both moments of a sign-balanced quartet cancel exactly.
    let draws = normal(500, 2);
    let quartets = Array2::from_shape_fn((2_000, 2), |(row, column)| {
        let sign = [[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]][row % 4][column];
        sign * draws[[row / 4, column]]
    });
    case("sign-balanced quartets", quartets, true);
    case("one score", normal(100, 1), true);
    case("one constant score", Array2::from_elem((100, 1), 3.1), true);
    case("one zero score", Array2::zeros((100, 1)), true);

    let (real, garbage) = (normal(200, 3), normal(1_000, 3) * 1e9);
    let ramp = Array1::from_shape_fn(200, |i| 1.0 + (i % 7) as f64);
    cases.push((
        "huge rows of zero weight",
        concatenate![Axis(0), garbage, real],
        concatenate![Axis(0), Array1::zeros(1_000), ramp],
        false,
    ));
    cases
}

#[test]
fn score_covariance_matches_its_definition() {
    for (label, scores, weights, diagonal) in covariance_cases() {
        let covariance = marginal_slope_covariance_from_scores(scores.view(), &weights)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        let shape = if diagonal {
            MarginalSlopeCovarianceShape::Diagonal
        } else {
            MarginalSlopeCovarianceShape::Full
        };
        assert_eq!(covariance.shape(), shape, "{label}");

        let total = weights.sum();
        let average = |values: Array1<f64>| values.dot(&weights) / total;
        let actual = covariance.to_dense();
        let k = scores.ncols();
        assert_eq!(actual.dim(), (k, k), "{label}");
        let used = weights.iter().filter(|weight| **weight > 0.0).count() as f64;
        for ((a, b), &actual) in actual.indexed_iter() {
            let (x, y) = (scores.column(a), scores.column(b));
            let (x_mean, y_mean) = (average(x.to_owned()), average(y.to_owned()));
            let expected = average((&x - x_mean) * (&y - y_mean));
            let size = (average(&x * &x) * average(&y * &y)).sqrt();
            assert!(
                (actual - expected).abs() <= 4.0 * used * f64::EPSILON * size,
                "{label}, entry ({a}, {b}): {actual:e} against {expected:e}"
            );
        }
    }
}

#[test]
fn score_covariance_refuses_bad_input() {
    let scores = array![[0.3, -1.0], [1.2, 0.4], [-0.7, 0.9]];
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut scores = scores.clone();
        scores[[1, 1]] = bad;
        marginal_slope_covariance_from_scores(scores.view(), &Array1::ones(3))
            .expect_err("a score that is not finite");
    }
    for weights in [array![0.0, 0.0, 0.0], array![1.0, -0.5, 1.0], array![1.0, 1.0]] {
        marginal_slope_covariance_from_scores(scores.view(), &weights)
            .expect_err("zero, negative or missing weights");
    }
}

/// When the correlation of the scores moves with a covariate, each row must be
/// evaluated at its own covariance (#2766). A pooled field is the same at every
/// row, bit for bit.
#[test]
fn row_value_reads_the_covariance_of_its_own_row() {
    let n = 4_000;
    let mut rng = TestRng::new(0x2766_0C33);
    let x = Array1::from_shape_simple_fn(n, || rng.normal());
    let mut z = Array2::from_shape_simple_fn((n, 2), || rng.normal());
    for (x, mut z) in x.iter().zip(z.rows_mut()) {
        let correlation = 0.8 * x / (1.0 + x * x).sqrt();
        z[1] = correlation * z[0] + (1.0 - correlation * correlation).sqrt() * z[1];
    }
    let span = Array2::from_shape_fn((n, 3), |(row, power)| x[row].powi(power as i32 + 1));
    let weights = Array1::ones(n);
    let pooled = marginal_slope_covariance_from_scores(z.view(), &weights).expect("pooled Σ");
    let model = ConditionalScoreCovariance::fit(z.view(), weights.view(), span.view())
        .expect("conditional fit")
        .expect("a moving correlation must be found");
    let own = model.row_covariances(span.view()).expect("row covariances");
    let conditional = ScoreCovarianceField::conditional(pooled.clone(), model, span.view())
        .expect("conditional field");
    let pooled_field = ScoreCovarianceField::pooled(pooled.clone());

    let first = own[0].to_dense();
    for index in [7, 101, n / 2, n - 1] {
        let row = Row { slopes: vec![1.2, 1.0], z: z.row(index).to_vec(), ..Row::random(&mut rng, 2) };
        let actual = row.value_at(&conditional, index).expect("row value");
        let expected = row.by_definition(&own[index].to_dense());
        assert!(
            (actual - expected).abs() <= 1e-13 * (1.0 + expected.abs()),
            "row {index}: {actual:e} against {expected:e}"
        );
        assert!((actual - row.by_definition(&first)).abs() > 1e-9, "row {index}");
        let at_own_row = row.value_at(&pooled_field, index).expect("row value");
        let at_first_row = row.value_at(&pooled_field, 0).expect("row value");
        assert_eq!(at_own_row.to_bits(), at_first_row.to_bits());
    }
}
