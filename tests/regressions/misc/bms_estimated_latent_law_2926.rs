//! The marginal-slope model of a binary outcome is `P(Y = 1 | x, z) = Φ(α(x) + b z)`, with
//! `α` such that the mean over the law of the score `z` is `Φ(q(x))`. By default that is the
//! law the data show. A normal law is a choice of the user, or of the fit when the data are
//! close enough to it (#2926).

use crate::common::{dataset, marginal_slope};
use faer::Side;
use gam::data::EncodedDataset;
use gam::faer_ndarray::FaerEigh;
use gam::families::bms::{
    CLOSED_FORM_CERTIFICATE_ALPHA, ClosedFormAnchorResidual, LatentLawConsumed, LatentMeasureKind,
};
use gam::solver::fit_orchestration::DeclaredLatentLaw;
use gam::test_support::rng::TestRng;
use gam::{FitConfig, fit_from_formula};
use gam_math::probability::normal_cdf;
use ndarray::Array2;

/// Root of an increasing function by bisection on `[-40, 40]`.
fn increasing_root(f: impl Fn(f64) -> f64, target: f64) -> f64 {
    let (mut low, mut high) = (-40.0_f64, 40.0_f64);
    for _ in 0..200 {
        let mid = 0.5 * (low + high);
        if f(mid) < target {
            low = mid;
        } else {
            high = mid;
        }
    }
    0.5 * (low + high)
}

/// Normal parts, each with a weight, a mean and a standard deviation. A single point is a
/// part of width zero.
pub(crate) struct Law(pub(crate) Vec<[f64; 3]>);

impl Law {
    pub(crate) fn normal() -> Self {
        Self(vec![[1.0, 0.0, 1.0]])
    }

    /// Mean 0, variance 1 and a skewness of about 1.5.
    fn skewed() -> Self {
        let mean = 0.83 * -0.9 + 0.17 * 2.8;
        let square: f64 = 0.83 * (0.25 + 0.81) + 0.17 * (0.25 + 7.84);
        let sd = (square - mean * mean).sqrt();
        Self(vec![[0.83, (-0.9 - mean) / sd, 0.5 / sd], [0.17, (2.8 - mean) / sd, 0.5 / sd]])
    }

    /// The `m` points and weights of Gauss and Hermite: the eigenvalues of the recurrence of
    /// the polynomials, and the squares of the first entries of the eigenvectors.
    fn gauss_hermite(m: usize) -> Self {
        let recurrence = Array2::from_shape_fn((m, m), |(i, j)| {
            if i.abs_diff(j) == 1 { (i.max(j) as f64).sqrt() } else { 0.0 }
        });
        let (points, vectors) = recurrence.eigh(Side::Lower).expect("eigenvalues");
        let weights = vectors.row(0).mapv(|v| v * v);
        let total = weights.sum();
        Self(points.iter().zip(&weights).map(|(&at, &w)| [w / total, at, 0.0]).collect())
    }

    fn of_points(points: &[f64], weights: &[f64]) -> Self {
        Self(points.iter().zip(weights).map(|(&at, &weight)| [weight, at, 0.0]).collect())
    }

    fn declared(&self) -> Option<DeclaredLatentLaw> {
        let [weights, nodes] = [0, 1].map(|j| self.0.iter().map(|part| part[j]).collect());
        Some(DeclaredLatentLaw { nodes, weights })
    }

    fn mean(&self, f: impl Fn(f64, f64) -> f64) -> f64 {
        self.0.iter().map(|&[weight, mean, sd]| weight * f(mean, sd)).sum()
    }

    /// The mean of `Φ(α + b z)`.
    fn probability(&self, alpha: f64, b: f64) -> f64 {
        self.mean(|mean, sd| normal_cdf((alpha + b * mean) / (1.0 + (b * sd).powi(2)).sqrt()))
    }

    pub(crate) fn anchor(&self, q: f64, b: f64) -> f64 {
        increasing_root(|alpha| self.probability(alpha, b), normal_cdf(q))
    }
}

/// The anchor for a normal law.
fn closed_form(q: f64, b: f64) -> f64 {
    q * (1.0 + b * b).sqrt()
}

const CONTEXTS: [f64; 7] = [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5];
const ROWS: usize = 20_000;
const SLOPE: f64 = 1.2;

/// A line in `x`: its value at 0 and its slope.
type Line = [f64; 2];
const RISK: Line = [-0.3, 0.5];

fn at(line: Line, x: f64) -> f64 {
    line[0] + line[1] * x
}

fn largest(gap: impl Fn(f64) -> f64) -> f64 {
    CONTEXTS.iter().map(|&x| gap(x).abs()).fold(0.0, f64::max)
}

/// Normal values, moved and scaled to a mean of 0 and a variance of 1.
fn normals(rng: &mut TestRng, n: usize) -> Vec<f64> {
    let raw: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
    let mean = raw.iter().sum::<f64>() / n as f64;
    let sd = (raw.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
    raw.iter().map(|v| (v - mean) / sd).collect()
}

/// Outcomes of the model with this law of the score.
fn outcomes(
    law: &Law,
    x: &[f64],
    risk: Line,
    b: f64,
    rng: &mut TestRng,
    score: impl Fn(usize, &mut TestRng) -> f64,
) -> EncodedDataset {
    let [mut y, mut z] = [(); 2].map(|()| Vec::with_capacity(x.len()));
    for (i, &x) in x.iter().enumerate() {
        z.push(score(i, rng));
        let probability = normal_cdf(law.anchor(at(risk, x), b) + b * z[i]);
        y.push(f64::from(rng.unit() < probability));
    }
    dataset(&[("y", &y), ("z", &z), ("x", x)])
}

pub(crate) fn settings(
    latent_measure: Option<&str>,
    declared: Option<DeclaredLatentLaw>,
) -> FitConfig {
    FitConfig {
        latent_measure: latent_measure.map(str::to_string),
        declared_latent_law: declared,
        ..marginal_slope::settings("1")
    }
}

struct Fitted {
    /// The name of the law that the fit used.
    law: &'static str,
    /// The points of that law, or none for the normal one.
    points: Option<Law>,
    risk: Line,
    b: f64,
    coefficients: Vec<f64>,
    log_likelihood: f64,
    /// The skewness over the limit of the test for a normal score, if the score passed.
    skewness: Option<f64>,
    certificate: Option<ClosedFormAnchorResidual>,
}

fn fit(data: &EncodedDataset, x: &[f64], settings: &FitConfig) -> Fitted {
    let fit = marginal_slope::fit("y ~ x", data, settings);
    // Exactly linear, so two rows tell the line.
    let index = fit.marginal_design.design.dot(&fit.fit.blocks[0].beta) + fit.baseline_marginal;
    let away = |&i: &usize, &j: &usize| (x[i] - x[0]).abs().total_cmp(&(x[j] - x[0]).abs());
    let far = (0..x.len()).max_by(away).expect("rows");
    let rise = (index[far] - index[0]) / (x[far] - x[0]);
    let (skewness, certificate) = match &fit.latent_law_consumed {
        LatentLawConsumed::EstimatedGaussianAdequate { adequacy, residual, .. } => {
            (Some(adequacy.skew.abs() / adequacy.skew_tol), residual.clone())
        }
        LatentLawConsumed::EstimatedGlobalByResidual { adequacy, residual, .. } => {
            (Some(adequacy.skew.abs() / adequacy.skew_tol), Some(residual.clone()))
        }
        _ => (None, None),
    };
    Fitted {
        law: fit.latent_law_consumed.label(),
        points: match &fit.latent_measure {
            LatentMeasureKind::GlobalEmpirical { grid } => {
                Some(Law::of_points(&grid.nodes, &grid.weights))
            }
            LatentMeasureKind::StandardNormal => None,
            other => panic!("the law of the score is the same everywhere, not {other:?}"),
        },
        risk: [index[0] - rise * x[0], rise],
        b: fit.baseline_slope + fit.slope_design.design.dot(&fit.fit.blocks[1].beta)[0],
        coefficients: fit.fit.beta.to_vec(),
        log_likelihood: fit.fit.log_likelihood,
        skewness,
        certificate,
    }
}

impl Fitted {
    /// The largest errors of the fitted risk, and of the mean of the predictions under the
    /// true law of the score.
    fn errors(&self, law: &Law, risk: Line) -> [f64; 2] {
        let truth = |x: f64| normal_cdf(at(risk, x));
        let predicted = |x: f64| {
            let q = at(self.risk, x);
            let alpha = match &self.points {
                Some(points) => points.anchor(q, self.b),
                None => closed_form(q, self.b),
            };
            law.probability(alpha, self.b)
        };
        [
            largest(|x| normal_cdf(at(self.risk, x)) - truth(x)),
            largest(|x| predicted(x) - truth(x)),
        ]
    }

    /// The error of the closed form at the fitted coefficients, in standard errors of a mean
    /// over `n` scores.
    fn closed_form_error(&self, law: &Law, n: usize) -> f64 {
        let normal = Law::gauss_hermite(64);
        largest(|x| {
            let q = at(self.risk, x);
            let alpha = closed_form(q, self.b);
            let mean = law.probability(alpha, self.b);
            let square = law.mean(|mean, sd| {
                normal.mean(|z, _| normal_cdf(alpha + self.b * (mean + sd * z)).powi(2))
            });
            (mean - normal_cdf(q)) / ((square - mean * mean) / n as f64).sqrt()
        })
    }

    /// Whether the fit kept the closed form for a score that passed the test, which it does
    /// if the remaining error could be noise. The name of the law says the same.
    fn keeps_closed_form(&self) -> bool {
        let certificate = self.certificate.as_ref().expect("the certificate of the closed form");
        let noise = certificate.null_p_value.is_some_and(|p| p >= CLOSED_FORM_CERTIFICATE_ALPHA);
        assert_eq!(certificate.closed_form_chosen, noise, "{certificate:?}");
        let names = ["estimated-global-by-residual", "estimated-gaussian-adequate"];
        assert_eq!(self.law, names[usize::from(noise)], "{certificate:?}");
        noise
    }

    /// The largest difference of a coefficient.
    fn gap(&self, other: &Self) -> f64 {
        let pairs = self.coefficients.iter().zip(&other.coefficients);
        let coefficients = pairs.map(|(a, b)| (a - b).abs() / (1.0 + a.abs())).fold(0.0, f64::max);
        let lines = [0, 1].map(|j| (self.risk[j] - other.risk[j]).abs());
        coefficients.max(lines[0]).max(lines[1]).max((self.b - other.b).abs())
    }
}

/// A declared normal law is refused here, as it would give wrong probabilities (#2968). The
/// points of Gauss and Hermite are the same law, but nothing refuses them.
#[test]
fn default_law_is_calibrated_on_a_skewed_score_and_the_gaussian_form_is_not_2926() {
    let law = Law::skewed();
    let mut rng = TestRng::new(0x2926_5EED_0000_0001);
    let x = normals(&mut rng, ROWS);
    let data = outcomes(&law, &x, RISK, SLOPE, &mut rng, |_, rng| {
        let [_, mean, sd] = law.0[usize::from(rng.unit() >= 0.83)];
        mean + sd * rng.normal()
    });
    let refused = fit_from_formula("y ~ x", &data, &settings(Some("gaussian"), None)).err();
    let refused = refused.expect("a refusal of the normal law").to_string();
    assert!(refused.contains("excess anchoring loss is beyond its sampling noise"), "{refused}");
    assert!(refused.contains("Refused"), "{refused}");

    let default = fit(&data, &x, &settings(None, None));
    let normal = fit(&data, &x, &settings(None, Law::gauss_hermite(64).declared()));
    assert_eq!([default.law, normal.law], ["estimated-global", "declared-finite-law"]);
    let errors = default.errors(&law, RISK);
    assert!(errors[0].max(errors[1]) < 0.02, "the errors of the default are {errors:?}");
    assert!((default.b - SLOPE).abs() < 0.12, "the slope is {}", default.b);
    // What the closed form gets wrong at the true coefficients.
    let bias = largest(|x| {
        let q = at(RISK, x);
        law.probability(closed_form(q, SLOPE), SLOPE) - normal_cdf(q)
    });
    let error = normal.errors(&law, RISK)[0];
    assert!(error > 0.5 * bias && error > 3.0 * errors[0], "{error}, {bias}, {errors:?}");
}

/// A score that is normal over all rows and has a mean that moves with `x`. A fit that takes it
/// for normal in every row finds a slope of the risk of 0.107 in place of 0.5 (#2768).
#[test]
fn a_moving_mean_of_the_score_stays_out_of_the_risk_2768() {
    let (n, risk, b, shift) = (6_000, [-0.2, 0.5], 0.6, 0.6_f64);
    let mut rng = TestRng::new(2768);
    let [x, rest] = [(); 2].map(|()| normals(&mut rng, n));
    let sd = (1.0 - shift * shift).sqrt();
    let moving: Vec<f64> = x.iter().zip(&rest).map(|(x, rest)| shift * x + sd * rest).collect();
    let hit = |(x, rest): (&f64, &f64)| {
        f64::from(rng.unit() < normal_cdf(closed_form(at(risk, *x), b) + b * rest))
    };
    let y: Vec<f64> = x.iter().zip(&rest).map(hit).collect();
    let [moving, rest] = [&moving, &rest].map(|z| dataset(&[("y", &y), ("z", z), ("x", &x)]));
    let declared = "conditional-location-scale";
    let fits = [(&moving, None), (&moving, Some(declared)), (&rest, None)].map(|(data, law)| {
        let fit = fit(data, &x, &settings(law, None));
        assert!((fit.risk[1] - risk[1]).abs() < 0.07, "{}: the risk is {:?}", fit.law, fit.risk);
        assert!((fit.b - b).abs() < 0.12, "{}: the slope is {}", fit.law, fit.b);
        fit
    });
    assert_eq!([fits[0].law, fits[1].law], ["estimated-location-scale-gaussian", declared]);
    let gap = (fits[0].risk[1] - fits[2].risk[1]).abs();
    assert!(gap < 0.06, "the moving mean changes the risk by {gap}");
    // This score is normal in every row, and its fit has compared the closed form.
    let kept = fits[2].keeps_closed_form();
    assert!(fits[2].skewness.is_some_and(|skewness| skewness <= 1.0), "closed form {kept}");

    let refused = fit_from_formula("y ~ x", &moving, &settings(Some("gaussian"), None)).err();
    let refused = refused.expect("a refusal of the normal law").to_string();
    for part in ["the Gaussian latent law was declared", "conditional mean or variance"] {
        assert!(refused.contains(part), "{refused}");
    }
}

/// At this slope 64 points are within 1.5e-4 of the closed form, and 128 within 4e-8.
#[test]
fn declared_gauss_hermite_law_agrees_with_the_closed_form_on_a_gaussian_score_2926() {
    let (n, risk, b) = (12_000, [-0.4, 0.6], 2.0);
    let mut rng = TestRng::new(0x2926_5EED_0000_0002);
    let x = normals(&mut rng, n);
    let z = normals(&mut rng, n);
    let data = outcomes(&Law::normal(), &x, risk, b, &mut rng, |i, _| z[i]);
    let exact = fit(&data, &x, &settings(Some("gaussian"), None));
    assert_eq!(exact.law, "declared-gaussian");
    let [coarse, fine] =
        [64, 128].map(|m| fit(&data, &x, &settings(None, Law::gauss_hermite(m).declared())));
    assert!(exact.gap(&coarse) < 1e-3, "64 points are off by {}", exact.gap(&coarse));
    let likelihood = (exact.log_likelihood - fine.log_likelihood).abs();
    assert!(exact.gap(&fine) < 1e-5 && likelihood < 1e-4, "{}, {likelihood}", exact.gap(&fine));
    let estimated = fit(&data, &x, &settings(Some("global-empirical"), None));
    assert_eq!(estimated.law, "requested-global-empirical");
    assert!(exact.gap(&estimated) < 0.05, "the data are off by {}", exact.gap(&estimated));

    let default = fit(&data, &x, &settings(None, None));
    assert!(!default.keeps_closed_form() || exact.gap(&default) < 1e-9);
    let error = default.closed_form_error(&Law::normal(), n);
    assert!(error <= 3.0, "the closed form is off by {error} standard errors");
    let errors = default.errors(&Law::normal(), risk);
    assert!(errors[0].max(errors[1]) < 0.02, "the errors of the default are {errors:?}");
}

/// The skewness of this score is 0.9 of the limit of the test for a normal one: 5 % over its
/// eight parts, times the standard error for normal data. The scores are quantiles in random
/// order, since a sample has too many far values by chance. The error of the closed form
/// grows with the cube of the slope.
#[test]
fn a_law_just_inside_the_screen_records_its_anchor_choice_2926() {
    let n = ROWS as f64;
    let quantile = gam::probability::standard_normal_quantile(1.0 - 0.05 / 16.0);
    let limit = quantile.expect("a quantile") * (6.0 * (n - 2.0) / ((n + 1.0) * (n + 3.0))).sqrt();
    let product = 0.15 * 0.85;
    let skewness = |shift: f64| {
        product * 0.7 * shift.powi(3) / (1.0 + product * shift * shift).powf(1.5)
    };
    let shift = increasing_root(skewness, 0.9 * limit);
    for b in [0.1, SLOPE] {
        let mut rng = TestRng::new(0x2926_5EED_0000_0003);
        let x = normals(&mut rng, ROWS);
        let mut order: Vec<usize> = (0..ROWS).collect();
        for k in (1..ROWS).rev() {
            order.swap(k, (rng.next_u64() % (k as u64 + 1)) as usize);
        }
        let share = |r: f64| 0.85 * normal_cdf(r) + 0.15 * normal_cdf(r - shift);
        let raw: Vec<f64> =
            order.iter().map(|&k| increasing_root(share, (k as f64 + 0.5) / n)).collect();
        let mean = raw.iter().sum::<f64>() / n;
        let sd = (raw.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
        let law = Law(vec![[0.85, -mean / sd, 1.0 / sd], [0.15, (shift - mean) / sd, 1.0 / sd]]);
        let data = outcomes(&law, &x, RISK, b, &mut rng, |i, _| (raw[i] - mean) / sd);

        let fitted = fit(&data, &x, &settings(None, None));
        let skewness = fitted.skewness.expect("a score that passes as normal");
        assert!(skewness > 0.8, "a skewness of {skewness} is not close to the limit");
        let kept = fitted.keeps_closed_form();
        let errors = fitted.errors(&law, RISK);
        assert!(errors[0].max(errors[1]) < 0.02, "b = {b}, closed form {kept}: {errors:?}");
        if b == 0.1 {
            let error = fitted.closed_form_error(&law, ROWS);
            assert!(error <= 3.0, "the closed form is off by {error} standard errors");
        }
    }
}
