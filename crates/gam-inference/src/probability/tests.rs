//! The band of one predicted row, from the mean and the variance of its law.

use super::*;

const LOW: f64 = 0.025;
const HIGH: f64 = 0.975;

type Band = Option<(f64, f64)>;

fn gamma(mu: f64, variance: f64) -> Band {
    gamma_moment_matched_interval(mu, variance, LOW, HIGH)
}

fn inverse_gaussian(mu: f64, variance: f64) -> Band {
    inverse_gaussian_moment_matched_interval(mu, variance, LOW, HIGH)
}

fn beta(mu: f64, complement: f64, variance: f64) -> Band {
    beta_moment_matched_interval(mu, complement, variance, LOW, HIGH)
}

fn count(mu: f64, variance: f64) -> Band {
    poisson_moment_matched_interval(mu, variance, LOW, HIGH)
}

/// A negative binomial count of dispersion `theta`.
fn negative_binomial(mu: f64, theta: f64) -> Band {
    count(mu, mu + mu * mu / theta)
}

fn tweedie(mu: f64, phi: f64, power: f64) -> Band {
    tweedie_moment_matched_interval(mu, phi, power, phi * mu.powf(power), LOW, HIGH)
}

/// The share of successes in `trials`, whose probability has the mean `mu` and `variance`.
fn share(mu: f64, complement: f64, trials: f64, variance: f64) -> Band {
    binomial_proportion_interval(mu, complement, trials, variance, LOW, HIGH)
}

/// The edges are quantiles of the law with that mean and that variance. They come from sums and
/// series in 45 digits, and from scipy for the inverse Gaussian and for shares.
#[test]
fn a_band_leaves_its_share_in_each_tail() {
    let edges = (0.028_144_973_477_898_2, 0.482_496_514_917_337_1);
    let mirrored = (1.0 - edges.1, 1.0 - edges.0);
    let cases = [
        ("gamma, shape 4", gamma(4.0, 4.0), (1.089_865_373_626_324_9, 8.767_273_069_742_327)),
        (
            "gamma, shape 1/2",
            gamma(5.0, 50.0),
            (0.004_910_345_585_876_28, 25.119_430_936_574_445),
        ),
        (
            "gamma, shape 1/20 (#1018)",
            gamma(0.05, 0.05),
            (5.315_661_889_914_281e-33, 0.567_173_761_753_858_8),
        ),
        (
            "gamma, shape 10⁷ (#4068)",
            gamma(1.0e7, 1.0e7),
            (9_993_802.996_884_267, 10_006_198.897_421_6),
        ),
        (
            "inverse Gaussian, λ = 1",
            inverse_gaussian(1.0, 1.0),
            (0.149_804_321_724_041_93, 3.771_837_954_732_6),
        ),
        ("beta", beta(0.2, 0.8, 0.16 / 11.0), edges),
        ("beta near one", beta(0.8, 0.2, 0.16 / 11.0), mirrored),
        ("beta, a mean that rounds to one (#3140)", beta(1.0, 1.0e-20, 1.0e-21), (1.0, 1.0)),
        ("Poisson, mean 1/2", count(0.5, 0.5), (0.0, 2.0)),
        ("Poisson, mean 20", count(20.0, 20.0), (12.0, 29.0)),
        ("Poisson, mean 10⁷ (#4068)", count(1.0e7, 1.0e7), (9_993_803.0, 10_006_198.0)),
        ("negative binomial, θ = 3/2", negative_binomial(1.6, 1.5), (0.0, 6.0)),
        ("negative binomial, θ = 5", negative_binomial(20.0, 5.0), (5.0, 43.0)),
        ("negative binomial, θ = 10⁶", negative_binomial(1.0e6, 1.0e6), (997_230.0, 1_002_773.0)),
        ("negative binomial, θ = 10¹²", negative_binomial(100.0, 1.0e12), (81.0, 120.0)),
        ("tweedie, 1.3 jumps", tweedie(0.4, 1.0, 1.5), (0.0, 1.753_310_499_980_187_8)),
        (
            "tweedie, 19 jumps",
            tweedie(30.0, 0.5, 1.6),
            (12.052_107_330_511_681, 53.800_248_650_357_77),
        ),
        (
            "tweedie, 1246 jumps",
            tweedie(9.0, 0.01, 1.9),
            (7.485_589_741_375_657, 10.644_381_242_909_13),
        ),
        ("a known share", share(0.13, 0.87, 7.0, 0.0), (0.0, 3.0 / 7.0)),
        ("a known share of many", share(0.01, 0.99, 1.0e5, 0.0), (0.009_39, 0.010_62)),
        ("a share", share(0.2, 0.8, 40.0, 0.001), (3.0 / 40.0, 14.0 / 40.0)),
        ("a share with two likely ends", share(0.5, 0.5, 30.0, 0.2), (0.0, 1.0)),
        ("a share known to 10⁻⁶", share(0.3, 0.7, 200.0, 1.0e-12), (0.24, 0.365)),
        ("a share of many", share(0.3, 0.7, 5000.0, 1.0e-4), (0.2768, 0.3236)),
        ("a share of one", share(0.5, 0.5, 1.0, 0.2), (0.0, 1.0)),
        ("a likely share of one", share(0.99, 0.01, 1.0, 0.001), (1.0, 1.0)),
    ];
    for (law, band, want) in cases {
        let found = band.expect(law);
        for (edge, want) in [(found.0, want.0), (found.1, want.1)] {
            assert!((edge - want).abs() <= 1.0e-12 * want, "{law}: {edge} for {want}");
        }
    }
    // The share of a billion trials is the probability itself, up to 10⁻⁵ of noise that enters
    // the edges squared.
    let found = share(0.2, 0.8, 1.0e9, 0.16 / 11.0).expect("a billion trials");
    assert!((found.0 - edges.0).abs() < 1.0e-6 && (found.1 - edges.1).abs() < 1.0e-6, "{found:?}");
}

/// An atom at an edge lies inside, so the band holds more than its level: a Tweedie band from zero
/// holds everything below its upper edge.
#[test]
fn what_a_band_holds_counts_its_atoms_3534() {
    for mu in [0.4_f64, 3.0, 7.5, 40.0] {
        for excess in [0.0, 0.5 * mu] {
            let (lower, upper) = count(mu, mu + excess).expect("a band of counts");
            let found = poisson_moment_matched_content(mu, mu + excess, lower, upper);
            let found = found.expect("what the band holds");
            // The probabilities by their ratios, for the dispersion `θ = 1/spread`.
            let spread = excess / (mu * mu);
            let none = if spread == 0.0 { mu } else { (mu * spread).ln_1p() / spread };
            let (mut probability, mut held, mut k) = ((-none).exp(), 0.0, 0.0);
            while k <= upper {
                held += if k >= lower { probability } else { 0.0 };
                probability *= (1.0 + k * spread) * mu / ((k + 1.0) * (1.0 + mu * spread));
                k += 1.0;
            }
            assert!((found - held).abs() < 1.0e-12, "mean {mu}, excess {excess}: {found}, {held}");
            assert!(found > HIGH - LOW, "mean {mu}, excess {excess}: {found}");
        }
    }
    for (mu, want) in [(0.3, HIGH), (6.0, HIGH - LOW)] {
        let variance = f64::powf(mu, 1.5);
        let (lower, upper) = tweedie(mu, 1.0, 1.5).expect("a band");
        let found = tweedie_moment_matched_content(mu, 1.0, 1.5, variance, lower, upper);
        let found = found.expect("what the band holds");
        assert!((found - want).abs() < 1.0e-12, "mean {mu}: {found} for {want}");
    }
    assert_eq!(poisson_moment_matched_content(0.0, 0.0, 0.0, 0.0), Some(1.0));
    assert_eq!(tweedie_moment_matched_content(0.0, 1.0, 1.5, 0.0, 0.0, 0.0), Some(1.0));
}

/// A mean of zero without a variance is what a mean too small for a double leaves.
#[test]
fn a_law_without_a_variance_is_its_mean_3140() {
    for (law, band, at) in [
        ("gamma", gamma(0.0, 0.0), 0.0),
        ("inverse Gaussian", inverse_gaussian(0.0, 0.0), 0.0),
        ("Poisson", count(0.0, 0.0), 0.0),
        ("tweedie", tweedie(0.0, 1.0, 1.5), 0.0),
        ("beta at zero", beta(0.0, 1.0, 0.0), 0.0),
        ("beta", beta(0.3, 0.7, 0.0), 0.3),
        ("beta at one", beta(1.0, 0.0, 0.0), 1.0),
        ("a share of zero", share(0.0, 1.0, 10.0, 0.0), 0.0),
        ("a share of one", share(1.0, 0.0, 10.0, 0.0), 1.0),
    ] {
        assert_eq!(band, Some((at, at)), "{law}");
    }
}

#[test]
fn moments_of_no_law_have_no_band() {
    const NAN: f64 = f64::NAN;
    const INF: f64 = f64::INFINITY;
    let above_zero = [(0.0, 1.0), (-1.0, 1.0), (1.0, 0.0), (1.0, -1.0), (NAN, 1.0), (1.0, INF)];
    for (mu, variance) in above_zero {
        for (law, band) in [
            ("gamma", gamma(mu, variance)),
            ("inverse Gaussian", inverse_gaussian(mu, variance)),
            ("Poisson", count(mu, variance)),
            (
                "tweedie",
                tweedie_moment_matched_interval(mu, 1.0, 1.5, variance, LOW, HIGH),
            ),
        ] {
            assert_eq!(band, None, "{law} with mean {mu} and variance {variance}");
        }
    }
    assert_eq!(tweedie(2.0, 0.0, 1.5), None, "a tweedie without a dispersion");
    assert_eq!(tweedie(2.0, 1.0, 2.0), None, "a tweedie of power two");
    assert_eq!(count(2.0, 1.0), None, "counts closer together than a Poisson's");
    // Neighbouring doubles are more than one apart here, so none is the smallest count.
    for mu in [2.0e16, 1.0e17] {
        assert_eq!(count(mu, mu), None, "a count of {mu}");
    }
    for (mu, complement, variance) in [
        (0.0, 1.0, 0.01),
        (1.0, 0.0, 0.01),
        (-0.1, 1.1, 0.01),
        (0.3, 0.7, -0.01),
        (NAN, 0.5, 0.01),
        // Only a law on the two ends varies as much.
        (0.5, 0.5, 0.25),
    ] {
        let law = format!("mean {mu}, complement {complement}, variance {variance}");
        assert_eq!(beta(mu, complement, variance), None, "beta, {law}");
        if mu != 0.0 && complement != 0.0 {
            assert_eq!(share(mu, complement, 10.0, variance), None, "a share, {law}");
        }
    }
    for trials in [0.0, 2.5, -3.0, NAN, INF, 2.0 * EXACT_INTEGER_LIMIT] {
        assert_eq!(share(0.4, 0.6, trials, 0.0), None, "a share of {trials}");
    }
}
