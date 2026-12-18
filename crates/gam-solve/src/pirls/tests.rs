//! The inner solve: rows, deviances and curvatures against closed forms and high-precision
//! references, fits against the conditions a minimum meets, and what a solve may certify.

use super::reweight::{active_face_newton_direction, unconstrained_newton_direction};
use super::*;
use faer::sparse::Triplet;
use gam_math::probability::standard_normal_quantile;
use gam_math::special::trigamma;
use gam_problem::{
    LikelihoodScaleMetadata, LinkComponent, LogSmoothingParamsView, MixtureLinkSpec,
    PRIMAL_FEASIBILITY_TOL, BetaLogisticState,
};
use gam_terms::construction::CanonicalPenalty;
use ndarray::array;

fn standard(link: StandardLink) -> InverseLink {
    InverseLink::Standard(link)
}

fn canonical(response: ResponseFamily, link: &InverseLink) -> GlmLikelihoodSpec {
    GlmLikelihoodSpec::canonical(LikelihoodSpec::new(response, link.clone()))
}

fn scaled(
    response: ResponseFamily,
    link: StandardLink,
    scale: LikelihoodScaleMetadata,
) -> GlmLikelihoodSpec {
    GlmLikelihoodSpec { spec: LikelihoodSpec::new(response, standard(link)), scale }
}

fn negative_binomial(theta: f64) -> ResponseFamily {
    ResponseFamily::NegativeBinomial { theta, theta_fixed: true }
}

#[track_caller]
fn assert_close(got: f64, want: f64, relative: f64, what: impl std::fmt::Display) {
    assert!(
        (got - want).abs() <= relative * got.abs().max(want.abs()),
        "{what}: {got:.17e} against {want:.17e}"
    );
}

// ── Rows ─────────────────────────────────────────────────────────────────────

fn working_row(
    likelihood: &GlmLikelihoodSpec,
    y: f64,
    eta: f64,
    weight: f64,
) -> Result<WorkingRow, EstimationError> {
    let rule = WorkingRowRule::new(likelihood)?;
    rule.rows(array![y].view(), &array![eta], array![weight].view()).map(|rows| rows[0])
}

/// `W = w μ′²/(φ V(μ))` and `z = η + (y − μ)/μ′`, and the derivatives a row carries are the slopes
/// of its weight.
#[test]
fn a_row_follows_from_its_variance_and_its_link() {
    use StandardLink::{
        CLogLog, Cauchit, Identity, Inverse, InverseSquared, Log, LogLog, Logit, Probit, Sqrt,
    };
    let phi = 2.5;
    let dispersion = LikelihoodScaleMetadata::FixedDispersion { phi };
    let shape = LikelihoodScaleMetadata::FixedGammaShape { shape: 1.0 / phi };
    type Case = (
        ResponseFamily,
        StandardLink,
        Option<LikelihoodScaleMetadata>,
        fn(f64) -> f64,
        f64,
        f64,
    );
    let bernoulli: fn(f64) -> f64 = |mu| mu * (1.0 - mu);
    let cases: [Case; 14] = [
        (ResponseFamily::Gaussian, Identity, Some(dispersion), |_| 1.0, -0.4, 0.7),
        (ResponseFamily::Gaussian, Log, Some(dispersion), |_| 1.0, 3.0, 0.7),
        (ResponseFamily::Poisson, Log, None, |mu| mu, 4.0, 0.8),
        (ResponseFamily::Poisson, Sqrt, None, |mu| mu, 4.0, 1.7),
        (ResponseFamily::Gamma, Log, Some(shape), |mu| mu * mu, 1.7, -0.2),
        (ResponseFamily::Gamma, Inverse, Some(shape), |mu| mu * mu, 1.7, 0.6),
        (
            ResponseFamily::InverseGaussian,
            InverseSquared,
            Some(dispersion),
            |mu| mu * mu * mu,
            0.9,
            0.8,
        ),
        (
            ResponseFamily::Tweedie { p: 1.45 },
            Log,
            Some(dispersion),
            |mu: f64| mu.powf(1.45),
            2.2,
            0.3,
        ),
        (negative_binomial(1.8), Log, None, |mu| mu + mu * mu / 1.8, 4.0, 0.6),
        (ResponseFamily::Binomial, Logit, None, bernoulli, 0.3, -0.8),
        (ResponseFamily::Binomial, Probit, None, bernoulli, 0.3, 0.4),
        (ResponseFamily::Binomial, CLogLog, None, bernoulli, 0.3, -0.5),
        (ResponseFamily::Binomial, LogLog, None, bernoulli, 0.3, 0.5),
        (ResponseFamily::Binomial, Cauchit, None, bernoulli, 0.3, 0.9),
    ];
    let weight = 1.3;
    for (response, link, scale, variance, y, eta) in cases {
        let label = format!("{response:?} {link:?}");
        let mut likelihood = canonical(response, &standard(link));
        let phi = if scale.is_some() { phi } else { 1.0 };
        if let Some(scale) = scale {
            likelihood.scale = scale;
        }
        let at = |eta: f64| {
            working_row(&likelihood, y, eta, weight)
                .unwrap_or_else(|error| panic!("{label}: {error}"))
        };
        let slope = |of: fn(&WorkingRow) -> f64| {
            let h = 1e-4;
            (of(&at(eta + h)) - of(&at(eta - h))) / (2.0 * h)
        };
        let row = at(eta);
        let near = |got: f64, want: f64, size: f64, what: &str| {
            assert!((got - want).abs() <= 1e-6 * size, "{label}: {what} is {got:e}, not {want:e}");
        };
        let (mu, d1) =
            crate::mixture_link::inverse_link_mu_d1_for_inverse_link(&standard(link), eta)
                .expect("a mean");
        near(row.mu, mu, mu.abs(), "μ");
        near(row.weight, weight * d1 * d1 / (phi * variance(row.mu)), row.weight, "W");
        near(row.z, eta + (y - row.mu) / d1, 1.0, "z");
        let weight_size = row.weight + row.c.abs() + row.d.abs();
        near(row.c, slope(|row| row.weight), weight_size, "dW/dη");
        near(row.d, slope(|row| row.c), weight_size, "d²W/dη²");
    }
}

/// No floor and no projection: the mean is `exp(η)` to the last bit at both ends of the log link's
/// domain, a tiny prior weight is the weight of its row, and a row of weight zero says nothing.
#[test]
fn log_link_rows_are_exact_at_the_ends_of_their_domain() {
    let poisson = canonical(ResponseFamily::Poisson, &standard(StandardLink::Log));
    for (y, eta, weight) in
        [(1.0, -700.0_f64, 1.0), (1.0, 0.0, 1e-300), (1.0, 700.0, 1.0), (0.0, -2.0, 0.0)]
    {
        let row = working_row(&poisson, y, eta, weight).expect("a row of the log link");
        assert_eq!(row.mu, eta.exp());
        assert_eq!([row.weight, row.c, row.d], [weight * row.mu; 3]);
        assert!(row.z.is_finite() && (weight > 0.0 || row.z == eta), "z = {}", row.z);
    }
}

/// A row whose geometry is no double is refused, never clipped. The refusal names the first such
/// row, and the working vectors keep what they held.
#[test]
fn rows_that_leave_the_doubles_are_refused_as_a_whole() {
    let refused = |rule: LogLinkRule, eta: f64, weight: f64| {
        matches!(
            rule.row(0, eta, 1.0, weight),
            Err(EstimationError::PirlsRowGeometryUnrepresentable { row: 0, .. })
        )
    };
    assert!(refused(LogLinkRule::Poisson, 700.0, 1e10));
    assert!(refused(LogLinkRule::Gamma { shape: 1e308 }, 0.0, 2.0));
    assert!(refused(LogLinkRule::Tweedie { p: 1.000_001, phi: 1e308 }, -700.0, 1.0));
    assert!(refused(LogLinkRule::NegativeBinomial { theta: 3.0 }, 700.0, 1e308));

    let ones = Array1::<f64>::ones(3);
    let held = [17.0, 19.0, 23.0].map(|value| Array1::from_elem(3, value));
    let mut vectors = held.clone();
    let [mu, weights, z] = &mut vectors;
    let refusal = WorkingRowRule::LogLink(LogLinkRule::Poisson)
        .fill(ones.view(), &array![0.0, 701.0, -701.0], ones.view(), mu, weights, z, None)
        .expect_err("two rows lie outside the link's domain");
    assert!(
        matches!(refusal, EstimationError::InverseLinkDomainViolation { eta: 701.0, .. }),
        "{refusal:?}"
    );
    assert_eq!(vectors, held);
}

/// Where `μ` has rounded to its boundary a Bernoulli row still carries its score
/// `W(z − η) = (y − μ) μ′/(μ(1 − μ))`. Once the mean's slope has left the doubles too, a response
/// on that boundary makes a row of weight zero (#3195), and any other is refused.
#[test]
fn a_saturated_bernoulli_row_keeps_its_score_or_is_refused() {
    use StandardLink::{CLogLog, Logit, Probit};
    let tail = |eta: f64| (-eta).exp() / (1.0 + (-eta).exp());
    let normal = |x: f64| (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
    for (link, eta, y, score) in [
        (Logit, -700.0, 1.0, Some(1.0)),
        (Logit, -40.0, 1.0, Some(1.0)),
        (Logit, 40.0, 0.0, Some(-1.0)),
        (Logit, 700.0, 0.0, Some(-1.0)),
        (Logit, 50.0, 1.0, Some(tail(50.0))),
        (Logit, 700.0, 1.0, Some(tail(700.0))),
        (CLogLog, 5.0, 1.0, Some((5.0 - 5.0_f64.exp()).exp())),
        (Probit, 10.0, 1.0, Some(normal(10.0))),
        (Logit, -745.5, 0.0, Some(0.0)),
        (Logit, 900.0, 1.0, Some(0.0)),
        (CLogLog, 30.0, 1.0, Some(0.0)),
        (Probit, 40.0, 1.0, Some(0.0)),
        (Logit, -746.0, 1.0, None),
        (Logit, 746.0, 0.0, None),
        (CLogLog, 30.0, 0.0, None),
        (Probit, 40.0, 0.0, None),
    ] {
        let likelihood = canonical(ResponseFamily::Binomial, &standard(link));
        let label = format!("{link:?} at eta={eta}, y={y}");
        match (working_row(&likelihood, y, eta, 1.0), score) {
            (Ok(row), Some(0.0)) => {
                assert_eq!((row.weight, row.z, row.mu), (0.0, eta, y), "{label}");
            }
            (Ok(row), Some(score)) => {
                assert!(row.weight > 0.0, "{label}: weight {}", row.weight);
                assert_close(row.weight * (row.z - eta), score, 1e-10, label);
            }
            (Err(EstimationError::PirlsRowGeometryUnrepresentable { .. }), None) => {}
            (row, _) => panic!("{label}: {row:?}"),
        }
    }
}

/// Where `μ′²` underflows before its quotient by the variance does, the weight's own derivatives
/// stay its slopes.
#[test]
fn the_fisher_weight_keeps_its_slopes_through_saturation() {
    for (link, eta, h) in [
        (StandardLink::Logit, 40.0, 1e-4),
        (StandardLink::CLogLog, 5.0, 3e-5),
        (StandardLink::CLogLog, 6.3, 3e-5),
        (StandardLink::Probit, 12.0, 1e-4),
        (StandardLink::Probit, 25.0, 1e-4),
    ] {
        let likelihood = canonical(ResponseFamily::Binomial, &standard(link));
        let at = |eta: f64| working_row(&likelihood, 1.0, eta, 1.0).expect("a representable row");
        let (below, row, above) = (at(eta - h), at(eta), at(eta + h));
        assert!(row.weight > 0.0 && row.c != 0.0 && row.d != 0.0, "{link:?} at {eta}: {row:?}");
        let label = format!("{link:?} at eta={eta}");
        assert_close(row.c, (above.weight - below.weight) / (2.0 * h), 5e-3, &label);
        assert_close(row.d, (above.c - below.c) / (2.0 * h), 5e-3, &label);
    }
}

/// `W`, `z`, `dW/dη` and `d²W/dη²` of a Beta row at `φ = 4`, `y = 1/3`, against its closed form in
/// 60-digit arithmetic. The unshifted polygammas cancel in the tails: they missed by `7e-4` at
/// `η = 15` and by a factor `1e10` at `η = 30` (#4527). Past `η ≈ 36.7` the mean rounds to one, and
/// only the exact complement of the logit still makes the row the mirror image of `(−η, 1 − y)`.
#[test]
fn beta_logit_rows_match_references_in_both_tails() {
    let phi = 4.0;
    for (eta, [weight, z, c, d]) in [
        (
            -30.0,
            [0.99999999999981285, -28.99999999999948, -1.871524593762105e-13, -1.8715245937561751e-13],
        ),
        (
            -15.0,
            [0.99999938819852749, -13.999998298961095, -6.1179830402406552e-7, -6.1179196706819654e-7],
        ),
        (
            -8.0,
            [0.99933287479558206, -6.9981415182408401, -6.6333553141763312e-4, -6.5577689451943296e-4],
        ),
        (
            0.3,
            [1.2765364075355014, -0.52855793718461334, -0.087181825644534897, -0.26828185644214066],
        ),
        (
            8.0,
            [0.99933287479558206, 6.996281324888551, 6.6333553141763312e-4, -6.5577689451943296e-4],
        ),
        (
            15.0,
            [0.99999938819852749, 13.999996602678447, 6.1179830402406552e-7, -6.1179196706819654e-7],
        ),
        (
            30.0,
            [0.99999999999981285, 28.999999999998961, 1.871524593762105e-13, -1.8715245937561751e-13],
        ),
    ] {
        let row = exact_beta_logit_row(0, eta, 1.0 / 3.0, 1.0, phi).expect("a Beta row");
        for (what, got, want) in
            [("W", row.weight, weight), ("z", row.z, z), ("c", row.c, c), ("d", row.d, d)]
        {
            assert_close(got, want, 1e-12, format!("{what} at eta={eta}"));
        }
    }
    let far = 2.0_f64.powi(-40);
    for eta in [20.0, 40.0, 60.0] {
        let upper = exact_beta_logit_row(0, eta, 1.0 - far, 1.0, phi).expect("the upper tail");
        let lower = exact_beta_logit_row(0, -eta, far, 1.0, phi).expect("the lower tail");
        for (what, got, want) in [
            ("W", upper.weight, lower.weight),
            ("z", upper.z, -lower.z),
            ("c", upper.c, -lower.c),
            ("d", upper.d, lower.d),
        ] {
            assert_close(got, want, 1e-13, format!("{what} at eta=±{eta}"));
        }
    }
    let row = exact_beta_logit_row(0, 40.0, 1.0 - far, 1.0, phi).expect("a rounded mean");
    assert_close(row.c, 8.4967085105831768e-18, 1e-12, "c at eta=40");
    assert_close(row.d, -8.4967085105831755e-18, 1e-12, "d at eta=40");
}

/// The Beta precision reads the same exact pair `(μ, 1 − μ)`. From the rounded mean it refused
/// every row past `η ≈ 36.7`. The reference is the moment estimator in 60-digit arithmetic.
#[test]
fn the_beta_precision_accepts_rows_past_the_rounded_mean() {
    let weights = Array1::ones(4);
    let eta = array![-2.0, 0.5, 38.0, 45.0];
    let y = array![0.25, 0.625, 1.0 - 2f64.powi(-53), 1.0 - 2f64.powi(-50)];
    for (y, eta) in [(y.clone(), eta.clone()), (y.mapv(|v: f64| 1.0 - v), eta.mapv(|v: f64| -v))] {
        let phi = estimate_beta_phi_from_eta(y.view(), &eta, weights.view()).expect("a precision");
        assert_close(phi, 23.544459333498157, 1e-13, format!("phi at {eta}"));
    }
}

// ── Deviance ─────────────────────────────────────────────────────────────────

fn deviance_row(
    likelihood: &GlmLikelihoodSpec,
    y: f64,
    eta: f64,
    weight: f64,
) -> Result<DevianceEtaRow, EstimationError> {
    deviance_eta_row_with_log_measure_scale(0, y, eta, likelihood, weight, 0.0)
}

/// Every family's score is the slope of its half-deviance, also at the Tweedie powers next to the
/// Poisson and the Gamma and a hundred units from the response.
#[test]
fn the_score_of_a_row_is_the_slope_of_its_half_deviance() {
    let next_to_poisson = f64::from_bits(1.0_f64.to_bits() + 1);
    let next_to_gamma = f64::from_bits(2.0_f64.to_bits() - 1);
    for (response, link, y, eta) in [
        (ResponseFamily::Gaussian, StandardLink::Identity, -0.4, 0.7),
        (ResponseFamily::Poisson, StandardLink::Log, 3.0, 0.4),
        (ResponseFamily::Gamma, StandardLink::Log, 1.7, -0.2),
        (ResponseFamily::Tweedie { p: 1.45 }, StandardLink::Log, 2.2, 0.3),
        (ResponseFamily::Tweedie { p: next_to_poisson }, StandardLink::Log, 1.0, -100.0),
        (ResponseFamily::Tweedie { p: next_to_poisson }, StandardLink::Log, 1.0, 100.0),
        (ResponseFamily::Tweedie { p: next_to_gamma }, StandardLink::Log, 1.0, -100.0),
        (ResponseFamily::Tweedie { p: next_to_gamma }, StandardLink::Log, 1.0, 100.0),
        (negative_binomial(1.8), StandardLink::Log, 4.0, 0.6),
        (ResponseFamily::Binomial, StandardLink::Logit, 0.3, -0.8),
        (ResponseFamily::Beta { phi: 3.5 }, StandardLink::Logit, 0.35, -0.3),
    ] {
        let label = format!("{response:?} at eta={eta}");
        let likelihood = canonical(response, &standard(link));
        let at = |eta: f64| deviance_row(&likelihood, y, eta, 1.3).expect("an ordinary row");
        let h = 1e-5;
        let slope = (at(eta + h).half_deviance - at(eta - h).half_deviance) / (2.0 * h);
        let score = at(eta).eta_score;
        assert!(
            (score - slope).abs() <= 2e-7 + 2e-6 * score.abs(),
            "{label}: score {score:e}, slope {slope:e}"
        );
    }
}

/// A half-deviance and a score are formed without the quotients and squares that leave the doubles
/// on the way to a finite result. `None` asks only for a finite value.
#[test]
fn extreme_rows_have_a_finite_half_deviance_and_score() {
    use StandardLink::{Identity, Log, Logit};
    let max = f64::MAX;
    for (response, link, y, eta, weight, half_deviance, score) in [
        (ResponseFamily::Poisson, Log, 1.0, -1e308, 1.0, Some(1e308), Some(-1.0)),
        (ResponseFamily::Poisson, Log, 1e10, -700.0, 1.0, None, None),
        (ResponseFamily::Poisson, Log, 0.0, -1000.0, 1.0, Some(0.0), None),
        (ResponseFamily::Poisson, Log, f64::NAN, f64::INFINITY, 0.0, Some(0.0), Some(0.0)),
        (negative_binomial(1.0), Log, 2.0, -1e308, 0.5, Some(1e308), Some(-1.0)),
        (negative_binomial(3.0), Log, 2.0, 1e308, 0.25, None, Some(0.75)),
        (ResponseFamily::Binomial, Logit, 0.5, -1e308, 1.0, Some(5e307), Some(-0.5)),
        (ResponseFamily::Gaussian, Identity, 1e200, 0.0, 1e-300, Some(5e99), Some(-1e-100)),
        (ResponseFamily::Gaussian, Identity, max, -max, 1e-320, None, None),
        (ResponseFamily::Gamma, Log, max, -700.0, 1e-320, None, None),
        (ResponseFamily::Tweedie { p: 1.5 }, Log, max, -700.0, 1e-300, None, None),
    ] {
        let label = format!("{response:?} at y={y:e}, eta={eta:e}");
        let likelihood = canonical(response, &standard(link));
        let row = deviance_row(&likelihood, y, eta, weight)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        for (got, want) in [(row.half_deviance, half_deviance), (row.eta_score, score)] {
            assert!(got.is_finite(), "{label}: {row:?}");
            if let Some(want) = want {
                assert_close(got, want, 3e-14, &label);
            }
        }
    }
    // A dispersion is folded in before the row leaves the logarithm: `e^{−1000}` over `5e-324`.
    let poisson = canonical(ResponseFamily::Poisson, &standard(StandardLink::Log));
    let log_scale = -f64::from_bits(1).ln();
    let row = deviance_eta_row_with_log_measure_scale(0, 0.0, -1000.0, &poisson, 1.0, log_scale)
        .expect("a scaled row");
    for value in [row.half_deviance, row.eta_score] {
        assert!(value.is_finite() && value > 0.0, "{row:?}");
    }
}

/// At `μ = y` the entropy less the cross-entropy rounds to about `−5e-17`, and a row at its own
/// optimum was refused. A success at `μ = 1` is weightless, although the complement that its
/// deviance does not read has underflowed.
#[test]
fn a_row_at_its_own_mean_has_no_deviance() {
    let cauchit = (std::f64::consts::PI * 0.3).tan();
    for (link, y, eta) in [
        (StandardLink::Probit, 0.3_f64, standard_normal_quantile(0.3).unwrap()),
        (StandardLink::CLogLog, 0.3, (-(-0.3_f64).ln_1p()).ln()),
        (StandardLink::LogLog, 0.3, -(-0.3_f64.ln()).ln()),
        (StandardLink::Cauchit, 0.8, cauchit),
    ] {
        let likelihood = canonical(ResponseFamily::Binomial, &standard(link));
        for step in [0.0, 1e-12, -1e-12, 1e-9, -1e-9] {
            let row = deviance_row(&likelihood, y, eta + step, 1.0).expect("a row near its mean");
            assert!((0.0..=1e-16).contains(&row.half_deviance), "{link:?}, step {step}: {row:?}");
        }
    }
    let likelihood = canonical(ResponseFamily::Binomial, &even_mixture());
    let row = deviance_row(&likelihood, 1.0, 39.0, 1.0).expect("a certain success");
    assert_eq!((row.half_deviance, row.eta_score), (0.0, 0.0));
    assert!(deviance_row(&likelihood, 0.0, 39.0, 1.0).is_err());
}

/// Half probit, half complementary log-log.
fn even_mixture() -> InverseLink {
    let spec = MixtureLinkSpec {
        components: vec![LinkComponent::Probit, LinkComponent::CLogLog],
        initial_rho: array![0.0],
    };
    InverseLink::Mixture(crate::mixture_link::state_fromspec(&spec).expect("a mixture of links"))
}

/// The deviance never carries the dispersion: `2Σ w d(y, μ)`, as every other program reports it
/// (#2126).
#[test]
fn the_deviance_does_not_carry_the_dispersion() {
    let (y, mu) = (array![2.0_f64, 5.0, 1.5], array![1.0_f64, 4.0, 2.0]);
    let weights = array![1.5, 0.75, 1.0];
    let ratio = &y / &mu;
    let gap = &y - &mu;
    let gaussian = LikelihoodScaleMetadata::FixedDispersion { phi: 4.0 };
    let gamma = LikelihoodScaleMetadata::FixedGammaShape { shape: 4.0 };
    for (response, link, scale, eta, unit) in [
        (ResponseFamily::Gaussian, StandardLink::Identity, gaussian, mu.clone(), &gap * &gap),
        (
            ResponseFamily::Gamma,
            StandardLink::Log,
            gamma,
            mu.mapv(f64::ln),
            (&ratio - 1.0 - ratio.mapv(f64::ln)) * 2.0,
        ),
    ] {
        let likelihood = scaled(response, link, scale);
        let link = &likelihood.spec.link;
        let deviance = calculate_deviance_from_eta(y.view(), &eta, &likelihood, weights.view())
            .expect("a deviance");
        assert_close(deviance, weights.dot(&unit), 1e-12, format!("{link:?}"));
    }
}

/// A sum whose partial sums overflow is still the sum.
#[test]
fn a_signed_sum_does_not_overflow_on_the_way() {
    let sum = stable_finite_signed_sum(&[f64::MAX, f64::MAX, -f64::MAX], "a sum").expect("finite");
    assert_eq!(sum, f64::MAX);
}

/// The null deviance is the least deviance a constant reaches. For the Beta family that constant is
/// not the mean response. Zero counts alone have a null deviance of zero, on the boundary.
#[test]
fn the_null_deviance_is_the_least_of_all_constants() {
    let poisson = canonical(ResponseFamily::Poisson, &standard(StandardLink::Log));
    let zeros = array![0.0, 0.0, f64::NAN];
    let null =
        |weights: Array1<f64>| calculate_null_deviance(zeros.view(), &poisson, weights.view());
    assert_eq!(null(array![1.0, 2.0, 0.0]).expect("a boundary null deviance"), 0.0);
    assert!(null(array![1.0, -1.0, 0.0]).is_err());

    let beta = canonical(ResponseFamily::Beta { phi: 7.0 }, &standard(StandardLink::Logit));
    let (y, weights) = (array![0.01_f64, 0.2, 0.85], array![1.0_f64, 3.0, 0.5]);
    let least = calculate_null_deviance(y.view(), &beta, weights.view()).expect("a null deviance");
    let at = |eta: f64| {
        let eta = Array1::from_elem(3, eta);
        calculate_deviance_from_eta(y.view(), &eta, &beta, weights.view())
            .expect("a deviance of a constant")
    };
    let mean = y.dot(&weights) / weights.sum();
    assert!(least < at((mean / (1.0 - mean)).ln()));
    let around = (-40..=40).map(|step| at(0.1 * f64::from(step))).fold(f64::INFINITY, f64::min);
    assert!(least <= around && around <= 1.01 * least, "{least} against {around}");
}

/// The Beta half-deviance is formed from differences of the shapes. It agrees with the difference
/// of two log-likelihoods where that is exact. At `φ = 1e6` each of those is about `6e5`, and only
/// the shape form still has the curvature of the row.
#[test]
fn the_beta_deviance_keeps_its_curvature_at_a_large_precision() {
    let logit = |p: f64| (p / (1.0 - p)).ln();
    let saturated =
        |y: f64, phi: f64| beta_eta_for_logit_target(logit(y), phi).expect("an optimum");
    let half = |y: f64, eta: f64, at: f64, phi: f64| {
        beta_half_unit_deviance_from_shape_differences(y, eta, at, phi).expect("large shapes")
    };
    for (y, phi, offset) in [(0.2_f64, 40.0_f64, 0.3_f64), (0.5, 120.0, -0.2), (0.9, 400.0, 0.05)] {
        let top = saturated(y, phi);
        let value =
            |eta: f64| beta_fitted_loglikelihood_unit_from_eta(y, eta, phi).expect("a likelihood");
        let direct = value(top) - value(top + offset);
        let got = half(y, top + offset, top, phi);
        assert!((got - direct).abs() <= 1e-11 * direct.max(1e-3), "{got:e} against {direct:e}");
    }
    let (y, phi) = (0.3_f64, 1e6_f64);
    let top = saturated(y, phi);
    let eta = top + 2e-3;
    assert_eq!(half(y, top, top, phi), 0.0);
    let mirrored = half(1.0 - y, -eta, saturated(1.0 - y, phi), phi);
    assert_close(half(y, eta, top, phi), mirrored, 1e-11, "the mirror image");

    // `d²/dη² = s(1 − 2μ)[ψ(a) − ψ(b) − logit y] + s²[ψ′(a) + ψ′(b)]` with `s = φμ(1 − μ)`.
    let mu = 1.0 / (1.0 + (-eta).exp());
    let (a, b, s) = (mu * phi, (1.0 - mu) * phi, phi * mu * (1.0 - mu));
    let curvature = s * (1.0 - 2.0 * mu) * (digamma(a) - digamma(b) - logit(y))
        + s * s * (trigamma(a) + trigamma(b));
    let h = 1e-6;
    let [below, here, above] = [eta - h, eta, eta + h].map(|eta| half(y, eta, top, phi));
    assert_close((above - 2.0 * here + below) / (h * h), curvature, 1e-6, "the curvature");
}

// ── Observed information ─────────────────────────────────────────────────────

/// The negative binomial's observed weight keeps its digits towards the Poisson limit, where
/// `1 − θ/(θ + μ)` has none, and the Gamma's where its variance `μ²` overflows. The derivatives are
/// those of `W = −∂²ℓ/∂η²` as the log-likelihood gives it.
#[test]
fn an_observed_weight_keeps_its_digits_where_its_parts_have_none() {
    use num_dual::{Dual3_64, DualNum, third_derivative};
    let weight = 1.3_f64;
    let check = |label: String, got: [f64; 4], (w, c, d, e): (f64, f64, f64, f64)| {
        for (order, (got, want)) in got.into_iter().zip([w, c, d, e]).enumerate() {
            assert!(got != 0.0, "{label}, order {order}");
            assert_close(got, want, 1e-12, format!("{label}, order {order}"));
        }
    };
    for (theta, y, eta) in [
        (1e7_f64, 0.0_f64, -27.6_f64),
        (1e7, 17.0, 2.0),
        (1e12, 3.0, -27.6),
        (1e12, 0.0, 0.0),
        (1e12, 17.0, 2.0),
    ] {
        // ℓ = yη − (y + θ) log(e^η + θ)
        let written = |x: Dual3_64| {
            let mu = x.exp();
            (mu * theta) / ((mu + theta) * (mu + theta)) * (weight * (y + theta))
        };
        check(
            format!("negative binomial, theta={theta:e}, y={y}, eta={eta}"),
            LogLinkRule::NegativeBinomial { theta }.observed_information(y, eta, weight),
            third_derivative(written, eta),
        );
    }
    // ℓ = −ν(y e^{−η} + η)
    let (y, eta, shape) = (1.25_f64, 400.0_f64, 2.5_f64);
    check(
        "Gamma".to_string(),
        LogLinkRule::Gamma { shape }.observed_information(y, eta, weight),
        third_derivative(|x: Dual3_64| (-x).exp() * (weight * shape * y), eta),
    );
}

/// Far in either tail the observed Beta weight vanishes like `μ(1 − μ)`, while the two terms whose
/// difference it is stay of order one. The unshifted form keeps three digits at `|η| = 30`. The
/// references are `−∂ᵏℓ/∂ηᵏ` for `k = 2, 3, 4` in 60-digit arithmetic.
#[test]
fn the_observed_beta_weight_keeps_its_order_in_the_tails() {
    for (eta, reference) in [
        (-30.0, [-7.4441703904022336e-13, -7.4441703903938675e-13, -7.4441703903771354e-13]),
        (30.0, [-4.4088187034463916e-13, 4.4088187034391617e-13, -4.4088187034247019e-13]),
    ] {
        let got = beta_logit_observed_information(0.6, eta, 4.0);
        for (order, want) in reference.into_iter().enumerate() {
            assert_close(got[order], want, 1e-12, format!("order {order} at eta={eta}"));
        }
    }
}

/// Every family that isn't canonical is priced with its observed information, and that is the slope
/// of its score wherever the row has one. The integrals of the criterion reach `|η|` near 1700,
/// where `μ` and `1 − μ` have long left the doubles. A large residual turns the curvature of a
/// mixture of links negative, which is an ordinary row (#1598).
#[test]
fn a_row_has_the_curvature_of_its_score() {
    let log = standard(StandardLink::Log);
    let logit = standard(StandardLink::Logit);
    let beta_logistic =
        InverseLink::BetaLogistic(BetaLogisticState::at(0.35, 0.6));
    let mixture = InverseLink::Mixture(
        crate::mixture_link::state_fromspec(&MixtureLinkSpec {
            components: vec![LinkComponent::Logit, LinkComponent::Probit],
            initial_rho: array![0.0],
        })
        .expect("a mixture of links"),
    );
    let weight = 1.3;
    for (response, link, y, eta) in [
        (ResponseFamily::Tweedie { p: 1.2 }, &log, 0.0, -870.0),
        (ResponseFamily::Tweedie { p: 1.2 }, &log, 3.0, -986.5),
        (ResponseFamily::Tweedie { p: 1.5 }, &log, 0.0, -1361.5),
        (negative_binomial(2.5), &log, 4.0, 1700.0),
        (negative_binomial(2.5), &log, 4.0, -735.0),
        (ResponseFamily::Gamma, &log, 2.0, 720.0),
        (ResponseFamily::InverseGaussian, &log, 2.0, 340.0),
        (ResponseFamily::Beta { phi: 4.0 }, &logit, 0.6, 0.3),
        (ResponseFamily::Binomial, &beta_logistic, 1.0, 300.0),
        (ResponseFamily::Binomial, &beta_logistic, 0.0, 764.0),
        (ResponseFamily::Binomial, &beta_logistic, 0.25, -900.0),
        (ResponseFamily::Binomial, &mixture, 1.0, -2.0),
        (ResponseFamily::Binomial, &mixture, 0.0, 2.0),
    ] {
        let label = format!("{response:?} {link:?} y={y} eta={eta}");
        let likelihood = canonical(response, link);
        assert!(supports_observed_hessian_curvature_for_likelihood(&likelihood), "{label}");
        let (curvature, _, _) = compute_observed_hessian_curvature_arrays(
            &likelihood,
            &array![eta],
            array![y].view(),
            array![weight].view(),
        )
        .unwrap_or_else(|error| panic!("{label}: {error}"));
        let score = |at: f64| {
            deviance_row(&likelihood, y, at, weight)
                .unwrap_or_else(|error| panic!("{label}: {error}"))
                .eta_score
        };
        // Five points: the error is `h⁴/30` of the score's fifth derivative, and the score's
        // rounding over `h`.
        let h = 0.001;
        let slope = (8.0 * (score(eta + h) - score(eta - h))
            - (score(eta + 2.0 * h) - score(eta - 2.0 * h)))
            / (12.0 * h);
        let size = curvature[0].abs() + score(eta).abs();
        assert!(size > 0.0, "{label}: the row is flat to the last bit");
        assert!(
            (curvature[0] - slope).abs() <= 1e-7 * size,
            "{label}: curvature {:e}, slope of the score {slope:e}",
            curvature[0]
        );
        if matches!(link, InverseLink::Mixture(_)) && eta.abs() == 2.0 {
            assert!(curvature[0] < 0.0, "{label}: curvature {:e}", curvature[0]);
        }
    }
}

// ── Reported log-likelihood ──────────────────────────────────────────────────

/// The reported log-likelihood is each family's log-density with every constant, so that families
/// and scales compare: the counts' `ln y!` (#1581), the negative binomial's own mass (#1582), the
/// Gaussian's variance (#1583), and `ln C(w, wy)`, which vanishes for a 0/1 response at any weight.
/// Prior weights are precisions, and a row of weight zero adds nothing.
#[test]
fn the_reported_log_likelihood_is_the_log_density() {
    use StandardLink::{Identity, Log, Logit};
    let (theta, phi, shape) = (1.8_f64, 0.4_f64, 2.5_f64);
    let variance = LikelihoodScaleMetadata::FixedDispersion { phi };
    let gamma_shape = LikelihoodScaleMetadata::FixedGammaShape { shape };
    let poisson = |y: f64, mu: f64, w: f64| w * (y * mu.ln() - mu - ln_gamma(y + 1.0));
    let binomial = |y: f64, mu: f64, w: f64| {
        ln_gamma(w + 1.0) - ln_gamma(w * y + 1.0) - ln_gamma(w * (1.0 - y) + 1.0)
            + w * (y * mu.ln() + (1.0 - y) * (1.0 - mu).ln())
    };
    let negbin = |y: f64, mu: f64, w: f64| {
        w * (ln_gamma(y + theta) - ln_gamma(theta) - ln_gamma(y + 1.0)
            + theta * (theta / (theta + mu)).ln()
            + y * (mu / (theta + mu)).ln())
    };
    let gaussian = |y: f64, mu: f64, w: f64| {
        -0.5 * ((2.0 * std::f64::consts::PI * phi / w).ln() + w * (y - mu).powi(2) / phi)
    };
    let gamma = |y: f64, mu: f64, w: f64| {
        let a = w * shape;
        a * (a / mu).ln() + (a - 1.0) * y.ln() - a * y / mu - ln_gamma(a)
    };
    let cases: [(GlmLikelihoodSpec, &dyn Fn(f64, f64, f64) -> f64, [[f64; 3]; 5]); 5] = [
        (
            canonical(ResponseFamily::Poisson, &standard(Log)),
            &poisson,
            [[0.0, 0.5, 1.0], [1.0, 1.2, 1.0], [2.0, 2.5, 0.5], [7.0, 6.0, 1.0], [3.0, 2.0, 0.0]],
        ),
        (
            canonical(ResponseFamily::Binomial, &standard(Logit)),
            &binomial,
            [
                [0.0, 0.3, 0.5],
                [1.0, 0.8, 2.25],
                [0.25, 0.3, 4.0],
                [0.4, 0.35, 2.5],
                [0.5, 0.4, 0.0],
            ],
        ),
        (
            canonical(negative_binomial(theta), &standard(Log)),
            &negbin,
            [[0.0, 0.8, 1.0], [1.0, 1.5, 1.0], [3.0, 3.1, 2.0], [9.0, 8.0, 1.0], [2.0, 2.2, 0.0]],
        ),
        (
            scaled(ResponseFamily::Gaussian, Identity, variance),
            &gaussian,
            [[1.0, 1.3, 2.0], [2.0, 1.7, 0.5], [3.0, 3.2, 1.0], [0.5, 0.7, 1.0], [5.5, 5.0, 0.0]],
        ),
        (
            scaled(ResponseFamily::Gamma, Log, gamma_shape),
            &gamma,
            [[1.8, 2.0, 1.0], [0.7, 1.0, 2.0], [3.2, 2.5, 0.5], [0.1, 0.3, 1.0], [2.0, 1.5, 0.0]],
        ),
    ];
    for (likelihood, density, rows) in cases {
        let column = |k: usize| Array1::from_iter(rows.iter().map(|row| row[k]));
        let (y, mu, weights) = (column(0), column(1), column(2));
        let eta = match likelihood.spec.link {
            InverseLink::Standard(Identity) => mu.clone(),
            InverseLink::Standard(Log) => mu.mapv(f64::ln),
            _ => mu.mapv(|mu| (mu / (1.0 - mu)).ln()),
        };
        let label = format!("{:?}", likelihood.spec.response);
        let reported =
            evaluate_full_log_likelihood_from_eta(y.view(), eta.view(), &likelihood, weights.view())
                .unwrap_or_else(|error| panic!("{label}: {error}"));
        for (row, &got) in reported.pointwise().iter().enumerate() {
            let [y, mu, w] = rows[row];
            let want = if w == 0.0 { 0.0 } else { density(y, mu, w) };
            assert!((got - want).abs() < 1e-10, "{label}, row {row}: {got} against {want}");
        }
        assert_close(reported.total(), reported.pointwise().sum(), 1e-12, &label);
        // The criterion's kernel leaves out what depends on the response alone.
        if matches!(likelihood.spec.response, ResponseFamily::Poisson) {
            let kernel = calculate_loglikelihood_omitting_constants_from_eta(
                y.view(), &eta, &likelihood, weights.view(),
            )
            .expect("a Poisson kernel");
            let constants = weights.dot(&y.mapv(|y| ln_gamma(y + 1.0)));
            assert!((kernel - reported.total() - constants).abs() < 1e-10);
        }
    }
}

/// A row as far out as a double reaches keeps the log-likelihood and the score that it has there. A
/// window of ±700 on `η` once cut the posterior off (`None`: the value holds constants of `y`).
///
/// The bar is the rounding of a logarithm. Each number is the exponential of its logarithm `l`, and
/// an error of `l` is a relative error of the number. `l` is rounded when it is taken and when it
/// is added to, by at most `ε|l|/2` each time, so by `ε|l|`. The largest number here is 1e308, whose
/// `l` is 709.2: `2.2e-16 · 709.2 = 1.6e-13`, and 1.7e-13 with the 1e-14 for everything else.
#[test]
fn a_row_far_out_keeps_its_log_likelihood() {
    use StandardLink::{CLogLog, Log, Logit, Probit};
    let gamma = LikelihoodScaleMetadata::FixedGammaShape { shape: 1.0 };
    let gamma = scaled(ResponseFamily::Gamma, Log, gamma);
    let beta = canonical(ResponseFamily::Beta { phi: 8.0 }, &standard(Logit));
    let poisson = canonical(ResponseFamily::Poisson, &standard(Log));
    let binary = |link| canonical(ResponseFamily::Binomial, &standard(link));
    let at = |likelihood: &GlmLikelihoodSpec, y: f64, eta: f64| {
        let (y, eta, weights) = (array![y], array![eta], array![1.0]);
        let mut score = array![0.0];
        eta_log_likelihood_value_and_score_into(
            y.view(), &eta, likelihood, weights.view(), &mut score,
        )
        .map(|value| (value, score[0]))
    };
    for (likelihood, y, eta, value, score) in [
        (&poisson, 0.0, -1000.0, Some(0.0), 0.0),
        (&binary(Probit), 1.0, -30.0, Some(-454.321_243_956_343_2), 30.033_259_667_433_677),
        (&binary(CLogLog), 1.0, -1000.0, Some(-1000.0), 1.0),
        (&gamma, 1.0, 1e308, Some(-1e308), -1.0),
        (&canonical(negative_binomial(1.0), &standard(Log)), 2.0, 1e308, Some(-1e308), -1.0),
        (&beta, 0.2, -1000.0, None, 1.0),
    ] {
        let label = format!("{} at {eta:e}", likelihood.spec.pretty_name());
        let found = at(likelihood, y, eta).unwrap_or_else(|error| panic!("{label}: {error}"));
        assert!(found.0.is_finite(), "{label}: {found:?}");
        for (found, value) in [(found.0, value.unwrap_or(found.0)), (found.1, score)] {
            let rounding = 1e-14 + f64::EPSILON * value.abs().max(1.0).ln();
            assert_close(found, value, rounding, &label);
        }
    }
    assert!(at(&poisson, 3.0, 710.0).is_err(), "a mean past every double");
}

/// A Gaussian whose variance has not been set has no density, not one of variance one.
#[test]
fn a_gaussian_without_a_variance_has_no_log_likelihood() {
    let (y, eta, weights) = (array![1.0, 2.0, 3.0], array![1.1, 2.1, 2.9], Array1::ones(3));
    let gaussian = canonical(ResponseFamily::Gaussian, &standard(StandardLink::Identity));
    let (y, weights) = (y.view(), weights.view());
    let mut score = array![7.0, 8.0, 9.0];
    let refusals = [
        evaluate_full_log_likelihood_from_eta(y, eta.view(), &gaussian, weights)
            .map(|reported| reported.total()),
        calculate_loglikelihood_omitting_constants_from_eta(y, &eta, &gaussian, weights),
        eta_log_likelihood_value_and_score_into(y, &eta, &gaussian, weights, &mut score),
    ];
    for refusal in refusals {
        let message = refusal.expect_err("no variance").to_string();
        assert!(message.contains("explicit positive dispersion"), "{message}");
    }
    assert_eq!(score, array![7.0, 8.0, 9.0]);
}

/// The Tweedie density is the compound Poisson-gamma series itself (#2105): a saddlepoint in its
/// place pulled the estimated power from 1.5 to about 1.33. It agrees with a plain sum over far
/// more terms than it takes, it integrates to one, and its mean is `μ`.
#[test]
fn the_tweedie_density_is_the_whole_series_2105() {
    let exact = |y: f64, mu: f64, w: f64, p: f64, phi: f64| {
        tweedie_exact_series_loglik_from_eta(0, y, mu.ln(), w, p, phi.ln()).expect("a density")
    };
    for (mu, w, phi, p) in [
        (2.0_f64, 1.0_f64, 0.6_f64, 1.5_f64),
        (0.5, 1.0, 0.6, 1.5),
        (50.0, 1.0, 0.3, 1.5),
        (2.0, 1.0, 2.0, 1.7),
        (1.0, 1.0, 0.1, 1.3),
        (200.0, 1.0, 0.5, 1.6),
        (2.0, 0.5, 0.6, 1.5),
    ] {
        let rate = mu.powf(2.0 - p) * w / (phi * (2.0 - p));
        let (shape, scale) = ((2.0 - p) / (p - 1.0), phi / w * (p - 1.0) * mu.powf(p - 1.0));
        for y in [0.0_f64, 0.3, 2.0, 8.0, mu] {
            let terms = (1..(4.0 * rate) as usize + 1000).map(|k| {
                let k = k as f64;
                k * rate.ln() - rate - ln_gamma(k + 1.0) + (k * shape - 1.0) * y.ln() - y / scale
                    - k * shape * scale.ln()
                    - ln_gamma(k * shape)
            });
            let want = if y == 0.0 { -rate } else { terms.map(f64::exp).sum::<f64>().ln() };
            let got = exact(y, mu, w, p, phi);
            let label = format!("mu={mu} phi={phi} p={p} y={y}");
            assert!((got - want).abs() < 1e-9, "{label}: {got} against {want}");
        }
    }
    let (mu, phi, p, h) = (2.0, 0.6, 1.5, 0.01);
    let (mut mass, mut mean) = (exact(0.0, mu, 1.0, p, phi).exp(), 0.0);
    for cell in 0..6000 {
        let y = h * (f64::from(cell) + 0.5);
        let share = h * exact(y, mu, 1.0, p, phi).exp();
        mass += share;
        mean += share * y;
    }
    assert!((mass - 1.0).abs() < 1e-4 && (mean - mu).abs() < 1e-4, "mass {mass}, mean {mean}");
}

// ── Steps under constraints ──────────────────────────────────────────────────

/// A constrained Newton step ends on the row in its way, releases the one a warm start named, and
/// descends where the Hessian is indefinite.
#[test]
fn a_constrained_step_ends_on_the_rows_in_its_way() {
    let cases = [
        (
            array![[1.0]],
            array![-1.0],
            (array![[1.0], [-1.0]], array![0.0, -0.1]),
            Some(vec![0]),
            array![0.1],
        ),
        (
            array![[2.0, 0.0], [0.0, -1.0]],
            array![1.0, 1.0],
            (array![[0.0, 1.0]], array![-3.0]),
            None,
            array![-0.5, -3.0],
        ),
    ];
    for (hessian, gradient, (a, b), mut warm, want) in cases {
        let constraints = LinearInequalityConstraints::new(a, b).expect("finite rows");
        let mut step = Array1::zeros(want.len());
        solve_newton_directionwith_linear_constraints(
            &hessian,
            &gradient,
            &Array1::zeros(want.len()),
            &constraints,
            &mut step,
            warm.as_mut(),
        )
        .expect("a constrained step");
        assert!((&step - &want).iter().all(|gap| gap.abs() < 1e-7), "{step} against {want}");
        assert!(warm.is_none_or(|rows| rows == [1]), "the row the step ends on");
    }
}

/// A bound binds where the whole multiplier `g + Hd` of the step's own model is positive. The bare
/// gradient holds the first bound here, and the other coordinate's step releases it (#979). A
/// coefficient that rounding left above its bound is moved onto it.
#[test]
fn a_bounded_step_reads_the_whole_multiplier_979() {
    for (hessian, gradient, beta, bounds, warm, want, active) in [
        (
            array![[2.0, 3.0], [3.0, 5.0]],
            array![2.0, 1.0],
            array![0.0, 0.0],
            array![f64::NEG_INFINITY, 0.0],
            vec![1],
            array![-7.0, 4.0],
            vec![],
        ),
        (
            array![[2.0, 0.0], [0.0, 2.0]],
            array![1.0, 0.0],
            array![1e-6, 5.0],
            array![0.0, f64::NEG_INFINITY],
            vec![],
            array![-1e-6, 0.0],
            vec![0],
        ),
    ] {
        let mut step = Array1::zeros(2);
        let mut rows: Vec<usize> = warm;
        solve_newton_directionwith_lower_bounds(
            &hessian, &gradient, &beta, &bounds, &mut step, Some(&mut rows),
        )
        .expect("a bounded step");
        assert!((&step - &want).iter().all(|gap| gap.abs() < 1e-12), "{step} against {want}");
        assert_eq!(rows, active);
    }
}

/// A positive gradient at a bound is a multiplier and no slope, and "at a bound" has one meaning,
/// the active set's (#3180). A coordinate `5e-7` above its bound is interior, and what is left of
/// its gradient is what the solve still owes.
#[test]
fn a_gradient_counts_unless_its_bound_holds_it_3180() {
    for (slack, held) in [
        (0.0, true),
        (0.5 * PRIMAL_FEASIBILITY_TOL, true),
        (-0.5 * PRIMAL_FEASIBILITY_TOL, true),
        (1.5 * PRIMAL_FEASIBILITY_TOL, false),
        (5e-7, false),
        (0.3, false),
    ] {
        let bounds = array![0.0, f64::NEG_INFINITY];
        let at = array![slack, 2.0];
        let norm = |gradient: Array1<f64>| projected_gradient_norm(&gradient, &at, Some(&bounds));
        let want = if held { 1e-4 } else { (0.25_f64 + 1e-8).sqrt() };
        assert_close(norm(array![0.5, 1e-4]), want, 1e-15, format!("slack {slack:e}"));
        assert_eq!(norm(array![-0.5, 0.0]), 0.5, "a step into the interior, slack {slack:e}");
        let rows = LinearInequalityConstraints { a: array![[1.0, 0.0]], b: array![0.0] };
        let face = crate::active_set::active_face(&at, &rows).expect("one row of width two");
        assert_eq!(face.active_idx.contains(&0), held, "slack {slack:e}");
    }
}

/// The Newton direction of a face keeps to it and leaves no slope along it. Of the rows a point
/// touches only those with a positive multiplier make the face.
#[test]
fn a_direction_on_the_active_face_leaves_no_slope_along_it() {
    let curvature = array![[2.0_f64, 0.3, 0.0], [0.3, 3.0, 0.1], [0.0, 0.1, 4.0]];
    let gradient = array![0.7_f64, -1.1, 0.4];
    let row = Array2::from_elem((1, 3), 3.0_f64.sqrt().recip());
    let step = active_face_newton_direction(&curvature, &gradient, &row).expect("a face of two");
    assert!(row.row(0).dot(&step).abs() <= 1e-12, "{step} leaves the face");
    let left = &gradient + &curvature.dot(&step);
    for along in [array![1.0_f64, -1.0, 0.0], array![1.0, 1.0, -2.0]] {
        assert!(along.dot(&left).abs() <= 1e-12, "slope {left} along {along}");
    }
    let free = unconstrained_newton_direction(&curvature, &gradient).expect("a positive curvature");
    assert!(row.row(0).dot(&free).abs() > 1e-3);
    // Three independent rows leave no direction; rows of another width are no face of this point.
    let point = active_face_newton_direction(&curvature, &gradient, &Array2::eye(3));
    assert_eq!(point.expect("a point"), Array1::<f64>::zeros(3));
    assert!(active_face_newton_direction(&curvature, &gradient, &array![[1.0, 0.0]]).is_none());

    let rows = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let bounds = LinearInequalityConstraints::new(rows, array![0.0, 0.0]).expect("two bounds");
    let binding = |at: Array1<f64>| {
        active_set::binding_constraint_rows(&at, &array![1.0, -1.0, 0.0], &bounds)
    };
    assert_eq!(binding(array![0.0, 0.0, 0.3]), Some(array![[1.0, 0.0, 0.0]]));
    assert!(binding(array![0.0, 0.0]).is_none());
}

// ── Starts and fits ──────────────────────────────────────────────────────────

/// A cold start has the constant mean of the response, and no other coefficient. Without an
/// intercept (`y ~ 0 + year`) column zero is a covariate near 2020: its coefficient comes closest
/// to that constant, instead of starting every row at a predictor in the thousands.
#[test]
fn a_cold_start_is_the_constant_mean() {
    let x = array![[1.0_f64, 5.0, 0.0], [1.0, 6.0, 1.0], [1.0, 7.0, 0.0], [1.0, 8.0, 1.0]];
    let x = DesignMatrix::from(x);
    let (y, ones) = (array![0.0, 1.0, 1.0, 1.0], Array1::ones(4));
    let prevalence: f64 = 3.5 / 5.0;
    for (link, want) in [
        (StandardLink::Logit, (prevalence / (1.0 - prevalence)).ln()),
        (StandardLink::Probit, standard_normal_quantile(prevalence).expect("a probability")),
    ] {
        let spec = LikelihoodSpec::new(ResponseFamily::Binomial, standard(link));
        let beta = start_coefficients(&x, &spec, y.view(), ones.view());
        assert_close(beta[0], want, 1e-12, format!("{link:?}"));
        assert_eq!((beta[1], beta[2]), (0.0, 0.0));
    }

    let years = array![[2019.0_f64, 1.0], [2020.0, 0.0], [2021.0, 0.0], [2022.0, 1.0]];
    let (y, w) = (array![3.0_f64, 5.0, 4.0, 8.0], array![1.0_f64, 2.0, 0.5, 4.0]);
    let design = DesignMatrix::from(years.clone());
    let spec = LikelihoodSpec::new(ResponseFamily::Poisson, standard(StandardLink::Log));
    let beta = start_coefficients(&design, &spec, y.view(), w.view());
    let log_mean = (y.dot(&w) / w.sum()).ln();
    for eta in years.dot(&beta) {
        assert!((eta / log_mean - 1.0).abs() < 1e-3, "start {eta}, log mean {log_mean}");
    }
    assert_eq!(beta[1], 0.0);

    // The working weight there needs no solve and follows the response's units: `w ȳ³/(4φ)` for the
    // inverse Gaussian, whatever the other columns hold.
    let (y, phi) = (array![0.6_f64, 1.4, 0.9, 2.2], 0.7);
    let config = config(
        canonical(ResponseFamily::InverseGaussian, &standard(StandardLink::InverseSquared))
            .with_scale_held(phi),
        100,
    );
    let offset = Array1::zeros(4);
    let weights = start_working_weights(&x, y.view(), w.view(), offset.view(), &config)
        .expect("weights at a positive mean");
    let mean = y.dot(&w) / w.sum();
    for (&got, &w) in weights.iter().zip(&w) {
        assert_close(got, w * mean.powi(3) / (4.0 * phi), 1e-12, "a starting weight");
    }
}

fn config(likelihood: GlmLikelihoodSpec, max_iterations: usize) -> PirlsConfig {
    PirlsConfig {
        likelihood,
        max_iterations,
        convergence_tolerance: 1e-8,
        firth_bias_reduction: false,
    }
}

/// The penalty `‖root β‖²` of a root whose rows are orthonormal or zero.
fn penalty(root: Array2<f64>) -> CanonicalPenalty {
    let p = root.ncols();
    let rank = root.rows().into_iter().filter(|row| row.iter().any(|&value| value != 0.0)).count();
    CanonicalPenalty {
        local: root.t().dot(&root).into_shared(),
        root: root.into_shared(),
        col_range: 0..p,
        total_dim: p,
        nullity: p - rank,
        positive_eigenvalues: vec![1.0; rank],
    }
}

/// The root that penalizes the coefficients `columns` of `p`, each by itself.
fn ridge(p: usize, columns: std::ops::Range<usize>) -> CanonicalPenalty {
    let first = columns.start;
    penalty(Array2::from_shape_fn((columns.len(), p), |(row, column)| {
        f64::from(u8::from(column == first + row))
    }))
}

fn fit(
    x: &DesignMatrix,
    y: &Array1<f64>,
    config: &PirlsConfig,
    penalties: &[CanonicalPenalty],
    rho: &Array1<f64>,
    start: Option<(&Coefficients, &Array2<f64>)>,
) -> Result<(PirlsResult, WorkingModelPirlsResult), EstimationError> {
    let (ones, zeros) = (Array1::ones(y.len()), Array1::zeros(y.len()));
    fit_model_for_fixed_rho(
        LogSmoothingParamsView::new(rho.view()).expect("finite log strengths"),
        PirlsProblem {
            x: x.clone(),
            offset: zeros.view(),
            y: y.view(),
            priorweights: ones.view(),
            gaussian_fixed_cache: None,
            glm_first_step_gram: start.map(|(_, gram)| gram),
        },
        PenaltyConfig {
            canonical_penalties: penalties,
            reparam_invariant: None,
            p: x.ncols(),
            linear_constraints_original: None,
        },
        config,
        start.map(|(beta, _)| beta),
    )
}

/// A fit in sparse storage ends where `Xᵀ[(μ − y)μ′/(φV)] + Sβ` vanishes, and hands on the Hessian
/// `XᵀWX + S` of that point. In the first problem the observed weights `μ(2μ − y)` are negative at
/// the start, so the first factorization fails and the damping has to rise. In the second two
/// penalties lie `e^24` apart, for which the solve goes through a root that once had no sparse form
/// (#2401).
#[test]
fn a_sparse_fit_ends_at_a_stationary_point() {
    let one_per_group = |groups: usize, size: usize, intercept: bool| {
        let shift = usize::from(intercept);
        let entries: Vec<_> = (0..groups * size)
            .flat_map(|row| {
                let constant = intercept.then(|| Triplet::new(row, 0, 1.0));
                constant.into_iter().chain([Triplet::new(row, shift + row / size, 1.0)])
            })
            .collect();
        SparseColMat::<usize, f64>::try_new_from_triplets(groups * size, groups + shift, &entries)
            .expect("a design of indicators")
    };
    let stepped = Array1::from_shape_fn(200, |row| {
        let mean = if row / 5 == 39 { 10.0 } else { 1.0 };
        mean * (1.0 + 0.1 * ((row % 5 % 3) as f64 - 1.0))
    });
    let one_in_three = Array1::from_shape_fn(192, |row| f64::from(u8::from(row % 3 == 2)));
    type Row = fn(f64, f64) -> (f64, f64);
    let log_gaussian: Row = |y, mu| ((mu - y) * mu, mu * (2.0 * mu - y));
    let logistic: Row = |y, mu| (mu - y, mu * (1.0 - mu));
    for (likelihood, x, y, penalties, rho, row) in [
        (
            canonical(ResponseFamily::Gaussian, &standard(StandardLink::Log)),
            one_per_group(40, 5, true),
            stepped,
            vec![ridge(41, 1..41)],
            array![0.0],
            log_gaussian,
        ),
        (
            canonical(ResponseFamily::Binomial, &standard(StandardLink::Logit)),
            one_per_group(64, 3, false),
            one_in_three,
            vec![ridge(64, 0..1), ridge(64, 1..64)],
            array![-12.0, 12.0],
            logistic,
        ),
    ] {
        let label = format!("{:?}", likelihood.spec.response);
        let x = DesignMatrix::from(x);
        let (result, _) = fit(&x, &y, &config(likelihood, 100), &penalties, &rho, None)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        assert_eq!(result.status, PirlsStatus::Converged, "{label}");
        assert_eq!(result.coordinate_frame, PirlsCoordinateFrame::Original, "{label}");
        let hessian = &result.penalized_hessian_transformed;
        assert!(hessian.as_sparse().is_some(), "{label}: a dense solve");

        let x = x.to_dense();
        let mut s = Array2::<f64>::zeros((x.ncols(), x.ncols()));
        for (penalty, log_strength) in penalties.iter().zip(&rho) {
            s.scaled_add(log_strength.exp(), &penalty.local);
        }
        let beta = result.beta_transformed.as_ref();
        // The noise variance is held where the solve began, and divides the whole data term.
        let phi = result.likelihood.estimated_scale().expect("a resolved scale").unwrap_or(1.0);
        let slopes = Array1::from_shape_fn(y.len(), |i| row(y[i], result.finalmu[i]).0 / phi);
        let weights = Array1::from_shape_fn(y.len(), |i| row(y[i], result.finalmu[i]).1 / phi);
        let pull = s.dot(beta);
        let gradient = x.t().dot(&slopes) + &pull;
        let size = x.t().dot(&slopes.mapv(f64::abs));
        let (left, size) = (gradient.dot(&gradient).sqrt(), size.dot(&size).sqrt());
        assert!(left <= 1e-6 * size, "{label}: a gradient of {left:e} on terms of {size:e}");

        let probe = Array1::from_shape_fn(x.ncols(), |j| (1.0 + j as f64).sin());
        let want = x.t().dot(&(&weights * &x.dot(&probe))) + s.dot(&probe);
        let got = hessian.dot(&probe);
        let gap = (&got - &want).iter().fold(0.0_f64, |gap, value| gap.max(value.abs()));
        let size = want.iter().fold(0.0_f64, |size, value| size.max(value.abs()));
        assert!(gap <= 1e-6 * size, "{label}: the Hessian is off by {gap:e} of {size:e}");
    }
}

/// An intercept alone has the mean response under every link, so the Gamma shape is the root of
/// `ln ν − ψ(ν) = ln ȳ − mean(ln y)` under every link. Reading `μ = e^η` at the inverse link's `η`
/// reported a dispersion of 1.5 on data drawn at 1/3.
#[test]
fn a_gamma_fit_estimates_its_shape_on_its_own_link() {
    let y = array![0.8_f64, 1.1, 1.7, 2.0, 2.6, 3.1];
    let x = DesignMatrix::from(Array2::<f64>::ones((6, 1)));
    let mean = y.sum() / 6.0;
    let statistic = mean.ln() - y.mapv(f64::ln).sum() / 6.0;
    for link in [StandardLink::Log, StandardLink::Inverse] {
        let config = config(canonical(ResponseFamily::Gamma, &standard(link)), 100);
        let none = [penalty(array![[0.0]])];
        let (result, _) = fit(&x, &y, &config, &none, &array![0.0], None).expect("an intercept");
        assert_close(result.finalmu[0], mean, 1e-8, format!("the mean under {link:?}"));
        let shape = result.likelihood.gamma_shape().expect("a fitted shape");
        let got = shape.ln() - digamma(shape);
        assert_close(got, statistic, 1e-8, format!("the shape {shape} under {link:?}"));
    }
}

/// A group of zero counts under the identity link: its mean falls towards zero, the edge of the
/// link's domain, where `1/μ` lets the Newton decrement collapse while the gradient does not. That
/// is an error with a name and not a converged fit.
#[test]
fn a_maximum_on_the_edge_of_the_link_is_an_error() {
    let n = 40;
    let second = |row: usize| row >= n / 2;
    let x = Array2::from_shape_fn((n, 2), |(row, column)| {
        f64::from(u8::from(column == 0 || second(row)))
    });
    let y = Array1::from_shape_fn(n, |row| {
        if second(row) { [3.0, 5.0, 6.0, 4.0, 7.0][row % 5] } else { 0.0 }
    });
    let config = config(canonical(ResponseFamily::Poisson, &standard(StandardLink::Identity)), 200);
    let none = [penalty(array![[0.0, 0.0]])];
    let error = fit(&DesignMatrix::from(x), &y, &config, &none, &array![0.0], None)
        .map(|(result, _)| result.status)
        .expect_err("no interior maximum");
    assert!(
        matches!(error, EstimationError::LinkFeasibilityBoundaryOptimum { link: "identity", .. }),
        "{error:?}"
    );
    assert!(error.is_trial_point_infeasible());
}

/// The Gram handed over for the first step may be `H − S`, which a stiff `S` leaves with no digits.
/// The solve must not read it then: a wrong one changes the path of an ordinary problem and no bit
/// of a stiff one.
#[test]
fn a_stiff_penalty_does_not_read_the_first_step_gram() {
    let n = 40;
    let x = Array2::from_shape_fn((n, 3), |(i, j)| match j {
        0 => 1.0,
        _ => (0.7 * (i * j) as f64 + j as f64).sin(),
    });
    let x = DesignMatrix::from(x);
    let y = Array1::from_shape_fn(n, |i| f64::from(u8::from((i * 31 + 7) % 17 < 8)));
    let logit = standard(StandardLink::Logit);
    let config = config(canonical(ResponseFamily::Binomial, &logit), 100);
    // The Gram belongs to a given start, and only a solve that begins there reads it.
    let ones = Array1::ones(n);
    let start = start_coefficients(&x, &config.likelihood.spec, y.view(), ones.view());
    let start = Coefficients::new(start);
    let penalties = [ridge(3, 1..2), ridge(3, 2..3)];
    let end = |log_strength: f64, gram: f64| {
        let (rho, gram) = (array![0.0, log_strength], Array2::<f64>::eye(3) * gram);
        let (result, summary) =
            fit(&x, &y, &config, &penalties, &rho, Some((&start, &gram))).expect("a logistic fit");
        (summary.last_deviance_change, result.beta_transformed.as_ref().clone())
    };
    assert_ne!(end(0.0, 20.0), end(0.0, 50.0));
    assert_eq!(end(25.0, 20.0), end(25.0, 50.0));
}

// ── What a solve certifies ───────────────────────────────────────────────────

/// An objective at a point: its value and the size of the terms it is summed from, its slope and
/// curvature, and the size of the terms whose difference the slope is.
struct Point {
    value: f64,
    magnitude: f64,
    slope: Array1<f64>,
    curvature: Array2<f64>,
    scale: f64,
}

impl Point {
    fn state(self, curvature: HessianCurvatureKind, rise: f64) -> WorkingState {
        WorkingState {
            eta: LinearPredictor::new(Array1::zeros(1)),
            gradient: self.slope,
            hessian: gam_linalg::matrix::SymmetricMatrix::Dense(self.curvature),
            log_likelihood: -self.value,
            deviance: 2.0 * self.value + rise,
            deviance_magnitude: 2.0 * self.magnitude,
            penalty_term: 0.0,
            firth: FirthDiagnostics::Inactive,
            hessian_curvature: curvature,
            gradient_natural_scale: self.scale,
        }
    }
}

/// `value` with the slope `slope` and the curvature one everywhere: near no minimum, unless the
/// slope is too small for a step to show.
fn incline(value: f64, slope: f64) -> Point {
    Point {
        value,
        magnitude: value.abs(),
        slope: array![slope],
        curvature: array![[1.0]],
        scale: 0.0,
    }
}

/// A working model that is nothing but an objective.
struct Objective<F> {
    at: F,
    kind: HessianCurvatureKind,
    /// What the deviance of a trial point is raised by.
    rise: f64,
    /// The squared Newton decrement of a model that knows it better than from its Hessian.
    decrement_sq: Option<f64>,
    /// The curvature of a Jeffreys term, which the Hessian holds and the objective doesn't have.
    jeffreys: Option<Array2<f64>>,
    decrements_asked: usize,
    kinds_asked: Vec<HessianCurvatureKind>,
}

impl<F: Fn(&Array1<f64>) -> Point> Objective<F> {
    fn new(at: F) -> Self {
        Self {
            at,
            kind: HessianCurvatureKind::Fisher,
            rise: 0.0,
            decrement_sq: None,
            jeffreys: None,
            decrements_asked: 0,
            kinds_asked: Vec::new(),
        }
    }

    fn state(
        &self,
        beta: &Coefficients,
        curvature: HessianCurvatureKind,
        rise: f64,
    ) -> WorkingState {
        let mut state = (self.at)(beta.as_ref()).state(curvature, rise);
        if let Some(hessian) = self.jeffreys.clone() {
            let eta_score = Array1::zeros(1);
            state.firth = FirthDiagnostics::Active { jeffreys_logdet: 0.0, eta_score, hessian };
        }
        state
    }

    fn solve(
        &mut self,
        start: Array1<f64>,
        max_iterations: usize,
        max_step_halving: usize,
        bound: Option<f64>,
    ) -> WorkingModelPirlsResult {
        let options = WorkingModelPirlsOptions {
            max_iterations,
            convergence_tolerance: 1e-10,
            max_step_halving,
            coefficient_lower_bounds: None,
            linear_constraints: bound
                .map(|bound| LinearInequalityConstraints { a: array![[1.0]], b: array![bound] }),
        };
        let start = Coefficients::new(start);
        runworking_model_pirls(self, start, &options).expect("a last state")
    }
}

impl<F: Fn(&Array1<f64>) -> Point> WorkingModel for Objective<F> {
    fn update(
        &mut self,
        beta: &Coefficients,
        curvature: HessianCurvatureKind,
    ) -> Result<WorkingState, EstimationError> {
        self.kinds_asked.push(curvature);
        Ok(self.state(beta, curvature, 0.0))
    }

    fn evaluate_candidate(
        &mut self,
        beta: &Coefficients,
        curvature: HessianCurvatureKind,
    ) -> Result<CandidateEvaluation, EstimationError> {
        self.kinds_asked.push(curvature);
        Ok(CandidateEvaluation::Full(self.state(beta, curvature, self.rise)))
    }

    fn supports_observed_information_curvature(&self) -> bool {
        self.kind == HessianCurvatureKind::Observed
    }

    fn exact_unconstrained_decrement_sq(
        &mut self,
        beta: &Coefficients,
        state: &WorkingState,
    ) -> Result<Option<f64>, EstimationError> {
        assert_eq!(beta.as_ref().len(), state.gradient.len());
        self.decrements_asked += 1;
        Ok(self.decrement_sq)
    }
}

/// The gradient test has no units: it reads `‖g‖` against the size of the terms `g` is the
/// difference of, at any scale. An absolute test refused the first row at 320,000 observations. A
/// bound of `τ√(np)` passed the third, nine steps short of its mode in small units.
#[test]
fn the_gradient_test_has_no_units() {
    let verdict = |norm: f64, scale: f64, tolerance: f64| {
        let state = Point { scale, ..incline(1.0, 0.0) }.state(HessianCurvatureKind::Fisher, 0.0);
        state.certifies_kkt(norm, tolerance)
    };
    for (norm, scale, tolerance, want) in [
        (1.465e-5, 1e3, 1e-6, true),
        (5e-8, 1.0, 1e-8, false),
        (4.72e-12, 1e-5, 1e-10, false),
        (4.72e-16, 1e-5, 1e-10, true),
    ] {
        for unit in [1e-6, 1.0, 1e6] {
            let got = verdict(unit * norm, unit * scale, tolerance);
            assert_eq!(got, want, "{norm:e} on {scale:e}");
        }
    }
    assert!(verdict(0.0, 0.0, 1e-6));
    assert!(!verdict(2e-6, 0.0, 1e-6));
}

/// A mode is also certified where the Newton decrement `gᵀH⁻¹g` is below what the objective's
/// rounding can show, however large the gradient (#2316). The survival criterion reads the same
/// verdict as the solve that gave it (#2705): on the bounds that bind, where the decrement of the
/// whole space is all multiplier. A saddle has no decrement, although `gᵀH⁻¹g` is zero on it.
#[test]
fn a_decrement_below_the_rounding_of_the_objective_certifies_a_mode() {
    let stiff = 1.6e8;
    let bound = LinearInequalityConstraints { a: array![[1.0, 0.0]], b: array![0.0] };
    for (slope, curvature, bounded, decrement_sq, certified) in [
        (array![1.448_052e-3], array![[1e8]], false, Some(2.096_854_6e-14), true),
        (array![5e-5], array![[stiff]], false, Some(1.5625e-17), true),
        (array![5e-5], array![[1.0]], false, Some(2.5e-9), false),
        (array![10.0, 5e-5], array![[1.0, 0.0], [0.0, stiff]], false, Some(100.0), false),
        (array![10.0, 5e-5], array![[1.0, 0.0], [0.0, stiff]], true, Some(1.5625e-17), true),
        (array![1.0, 1.0], array![[1.0, 0.0], [0.0, -1.0]], false, None, false),
    ] {
        let label = format!("slope {slope}, curvature {curvature}, bounded {bounded}");
        let at = Array1::from_shape_fn(slope.len(), |j| j as f64);
        let state = Point { slope, curvature, ..incline(214.0, 0.0) }
            .state(HessianCurvatureKind::Observed, 0.0);
        let evidence =
            exact_newton_decrement_evidence(&state, &at, bounded.then_some(&bound), 1.0);
        assert_eq!(evidence.certifies(), certified, "{label}: {evidence:?}");
        match (evidence.decrement_sq, decrement_sq) {
            (Some(got), Some(want)) => assert_close(got, want, 1e-6, label),
            (got, want) => assert_eq!(got, want, "{label}"),
        }
    }
    let saddle = array![[1.0, 0.0], [0.0, -1.0]];
    assert!(unconstrained_newton_direction(&saddle, &array![1.0, 1.0]).is_none());
    let held = active_face_newton_direction(&saddle, &array![1.0, 1.0], &array![[0.0, 1.0]])
        .expect("held at its second coordinate, the saddle is a valley");
    assert!((held[0] + 1.0).abs() < 1e-14 && held[1].abs() < 1e-14, "{held}");
}

/// However the loop ends, its last state is judged once by the exact decrement (#2316): at the cap
/// of iterations, after a rejected trial, and with the model's own decrement where it has one.
/// Nothing else makes a slope a minimum: twenty steps down a straight line that each gain less than
/// the tolerance used to pass as a stall at one (#2902).
#[test]
fn a_solve_that_runs_out_is_judged_by_its_last_state() {
    for rise in [-1.25e-9, 1.0] {
        let mut model = Objective::new(|_| incline(0.5, 5e-5));
        (model.rise, model.decrement_sq) = (rise, Some(0.0));
        assert_eq!(model.solve(array![0.0], 1, 1, None).status, PirlsStatus::Converged);
        assert_eq!(model.decrements_asked, 1);
    }
    // `g² = 1e-10` is inside twice the rounding band of an objective of `5e5`.
    let mut model = Objective::new(|_| incline(5e5, 1e-5));
    model.rise = 1.0;
    assert_eq!(model.solve(array![0.0], 1, 1, None).status, PirlsStatus::Converged);

    let slope = -5e-5;
    let mut line = Objective::new(|beta: &Array1<f64>| Point {
        scale: 1.0,
        ..incline(0.5 + slope * beta[0], slope)
    });
    let end = line.solve(array![0.0], 25, 4, Some(-100.0));
    assert!(
        !end.status.is_converged(),
        "a line has no minimum, got {:?} after {} steps",
        end.status,
        end.iterations
    );

    // A gradient five times its tolerance, and a decrement of 2.5e-19 above a rounding of 2.2e-19:
    // near a minimum is not at one.
    let mut near = Objective::new(|_| Point { scale: 1.0, ..incline(5e-4, 5e-10) });
    near.rise = 1.0;
    let end = near.solve(array![0.0], 5, 4, None);
    assert_eq!(end.status, PirlsStatus::LmStepSearchExhausted, "{} steps", end.iterations);
}

/// The last undamped step is judged by the slope it leaves where two values are too coarse. Here
/// the value at its end is 1e-12 too high, far beyond its band. A slope of zero says that the step
/// went to the minimum. A slope uphill, back toward the start, says that it went past.
#[test]
fn a_last_step_is_judged_by_its_slope_where_the_values_are_noise() {
    for (left, status) in
        [(0.0, PirlsStatus::Converged), (-9e-8, PirlsStatus::LmStepSearchExhausted)]
    {
        let mut model = Objective::new(|beta: &Array1<f64>| {
            let arrived = beta[0].abs() < 1e-8;
            let (value, slope) = if arrived { (1.0 + 1e-12, left) } else { (1.0, 1e-7) };
            Point { scale: 1.0, ..incline(value, slope) }
        });
        model.rise = 1.0;
        let end = model.solve(array![1e-7], 5, 4, None);
        assert_eq!(end.status, status, "a slope of {left:e} is left");
    }
}

/// The curvature of the Jeffreys term, kept beside the Hessian, is taken off once, and then one
/// Newton step ends at the minimum of a quadratic. Taken off twice, a step went past it by a third
/// of the way (#2273).
#[test]
fn the_curvature_of_the_jeffreys_term_is_taken_off_once() {
    let mut model = Objective::new(|beta: &Array1<f64>| Point {
        scale: 1.0,
        curvature: array![[1.25]],
        ..incline(1.0 + 0.5 * beta[0] * beta[0], beta[0])
    });
    model.jeffreys = Some(array![[0.25]]);
    let end = model.solve(array![1.0], 20, 4, None);
    assert_eq!((end.status, end.iterations), (PirlsStatus::Converged, 1));
}

/// At a bound that holds the point the slope is a multiplier, and the solve is done.
#[test]
fn a_solve_converges_where_a_constraint_holds_it() {
    let mut model = Objective::new(|beta: &Array1<f64>| incline(beta[0], 1.0));
    let end = model.solve(array![0.0], 3, 3, Some(0.0));
    assert_eq!(end.status, PirlsStatus::Converged);
    assert!(end.lastgradient_norm <= 1e-12, "{}", end.lastgradient_norm);
    let kkt = end.constraint_kkt.expect("a constrained solve reports its conditions");
    let defect = kkt.primal_feasibility.max(kkt.dual_feasibility);
    let defect = defect.max(kkt.complementarity).max(kkt.stationarity);
    assert!(defect <= 1e-12, "{kkt:?}");
}

/// The Newton system is the model's own curvature at every iterate, also where that is indefinite
/// (#3962), and the curvature handed on is exact at the minimum. A saddle where symmetry leaves no
/// slope is left along its negative curvature (#3318).
#[test]
fn every_start_reaches_a_minimum_on_the_models_own_curvature() {
    // `β⁴/4 − β²/2 − β + 3`: concave on `|β| < 1/√3`. Its one stationary point is the plastic
    // number.
    let quartic = |beta: &Array1<f64>| {
        let b = beta[0];
        Point {
            value: b.powi(4) / 4.0 - b * b / 2.0 - b + 3.0,
            magnitude: b.powi(4) / 4.0 + b * b / 2.0 + b.abs() + 3.0,
            slope: array![b.powi(3) - b - 1.0],
            curvature: array![[3.0 * b * b - 1.0]],
            scale: b.abs().powi(3) + b.abs() + 1.0,
        }
    };
    // `1 + a²/2 − b²/2 + b⁴/4`: a saddle at the origin and minima at `b = ±1`. No Newton step
    // leaves the line `b = 0`.
    let saddle = |beta: &Array1<f64>| {
        let (a, b) = (beta[0], beta[1]);
        let value = 1.0 + 0.5 * a * a - 0.5 * b * b + 0.25 * b.powi(4);
        Point {
            value,
            magnitude: value,
            slope: array![a, b.powi(3) - b],
            curvature: array![[1.0, 0.0], [0.0, 3.0 * b * b - 1.0]],
            scale: 1.0,
        }
    };
    let plastic = 1.324_717_957_244_746;
    let cases: [(&dyn Fn(&Array1<f64>) -> Point, Array1<f64>, Array1<f64>); 5] = [
        (&quartic, array![0.0], array![plastic]),
        (&quartic, array![-0.5], array![plastic]),
        (&quartic, array![3.0], array![plastic]),
        (&saddle, array![1.0, 0.0], array![0.0, 1.0]),
        (&saddle, array![0.5, -1.5], array![0.0, -1.0]),
    ];
    for (objective, start, minimum) in cases {
        let mut model = Objective::new(objective);
        model.kind = HessianCurvatureKind::Observed;
        let end = model.solve(start.clone(), 200, 60, None);
        let label = format!("from {start}");
        assert_eq!(end.status, PirlsStatus::Converged, "{label}");
        let at = end.beta.as_ref();
        let gap = at - &minimum;
        assert!(gap.iter().all(|gap| gap.abs() < 1e-7), "{label}: {at} is no minimum");
        assert!(
            model.kinds_asked.iter().all(|kind| *kind == HessianCurvatureKind::Observed),
            "{label}: {:?}",
            model.kinds_asked
        );
        assert!(
            matches!(end.exported_laplace_curvature, ExportedLaplaceCurvature::ObservedExact),
            "{label}: {:?}",
            end.exported_laplace_curvature
        );
    }
}

/// One logistic row eight units below its mean curves so little that the Newton step overshoots by
/// `1500`. A rejected trial shows how far to go, and the damping jumps there: four trials, where
/// doubling the factor alone takes twelve.
#[test]
fn a_rejected_step_shows_the_damping_it_needs() {
    let mut model = Objective::new(|beta: &Array1<f64>| {
        let b = beta[0];
        let mean = 1.0 / (1.0 + (-b).exp());
        let value = (-b.abs()).exp().ln_1p() + b.max(0.0) - 0.5 * b;
        Point {
            value,
            magnitude: value.abs(),
            slope: array![mean - 0.5],
            curvature: array![[mean * (1.0 - mean)]],
            scale: 1.0,
        }
    });
    let end = model.solve(array![-8.0], 1, 30, None);
    assert!((2..=5).contains(&end.last_step_halving), "{} trials", end.last_step_halving);
}
