//! The evidence for a new atom: the marginal likelihood of its loading and the prior it picks.

use super::*;
use crate::covariance::{
    DirectionEvidence, DirectionProfile, GainPoint, RidgeProfile, SubjectResiduals, best_new_atom, covariance_score,
    effective_rank, empirical_bayes_ridge, quartic_direction_moments, ridge_profile, score_rounding,
};

const GAMMA_QUARTER: f64 = 3.625_609_908_221_908_3;
const GAMMA_THREE_QUARTERS: f64 = 1.225_416_702_465_177_6;
/// The standardised score `μ / √J` at which the marginal likelihood's slope in `λ` changes sign
/// at `λ = μ`: a property of the quartic integral, not a chosen level.
const THRESHOLD: f64 = GAMMA_QUARTER / (2.0 * GAMMA_THREE_QUARTERS);

fn quartic(eigenvalue: f64, information: f64) -> DirectionEvidence {
    DirectionEvidence::Quartic { eigenvalue, information }
}

/// The profile `½μt² − ¼Jt⁴` and its slope at `per_mode` points per mode, up to `reach` modes.
fn sampled(mu: f64, information: f64, per_mode: f64, reach: f64) -> DirectionEvidence {
    let mode = (mu / information).sqrt();
    let mut points = vec![0.0];
    while points[points.len() - 1] < reach * mode {
        points.push(points[points.len() - 1] + mode / per_mode);
    }
    DirectionEvidence::Sampled(DirectionProfile {
        values: points.iter().map(|t| 0.5 * mu * t * t - 0.25 * information * t.powi(4)).collect(),
        slopes: points.iter().map(|t| mu * t - information * t.powi(3)).collect(),
        points,
    })
}

/// The empirical-Bayes prior, which is either a stationary point `opt` certifies on the exact
/// profile, with a positive gain, or the refusal `λ = ∞` with none. A resolution of zero holds the
/// search to the rounding of the profile's value.
fn prior(directions: &[DirectionEvidence]) -> RidgeProfile {
    let ridge = empirical_bayes_ridge(directions, 0.0)
        .unwrap_or_else(|error| panic!("{directions:?} has no prior: {error}"));
    if ridge.log_lambda.is_infinite() {
        assert!(ridge.log_lambda > 0.0 && ridge.gain == 0.0 && !ridge.accepted, "{directions:?}: {ridge:?}");
        return ridge;
    }
    let (sample, _) = ridge_profile(directions, ridge.log_lambda, 0.0);
    let hessian = sample.hessian.as_ref().expect("the profile has an exact curvature");
    let bands = sample.decrement_bands.as_ref().expect("the profile carries its rounding bands");
    let verdict = opt::newton_decrement_verdict(hessian, &sample.gradient, None, bands);
    assert!(verdict.is_certified(), "{directions:?}: {ridge:?} is not certified stationary: {verdict:?}");
    assert!(ridge.gain > 0.0 && ridge.gain == -sample.value, "{directions:?}: a finite prior buys evidence, got {ridge:?}");
    ridge
}

/// A negligible quartic reduces the marginal to the Gaussian one, and at the boundary `λ = μ`
/// the integral is the pure quartic one, `∫ exp(−t⁴/4) dt = Γ(1/4) / √2`, with
/// `E[t²] = 2 Γ(3/4) / Γ(1/4)`.
#[test]
fn the_quartic_marginal_is_exact() {
    let gaussian = quartic_direction_moments(-3.0, 1e-9, 1.0);
    assert_near("a Gaussian's integral", gaussian.log_integral, 0.5 * (0.5 * PI).ln(), 1e-8);
    assert_near("its second moment", gaussian.second, 0.25, 1e-8);
    assert_near("its fourth moment", gaussian.fourth, 3.0 / 16.0, 1e-8);
    let pure = quartic_direction_moments(2.0, 1.0, 2.0);
    assert_near("the quartic integral", pure.log_integral, (GAMMA_QUARTER / SQRT_2).ln(), 1e-8);
    assert_near("its second moment", pure.second, 2.0 * GAMMA_THREE_QUARTERS / GAMMA_QUARTER, 1e-8);
}

/// The prior leaves the mode off zero exactly where the standardised score of the direction
/// exceeds [`THRESHOLD`]. A strong direction lands near the Laplace-scale prior `λ = J / μ`,
/// other directions charge their Occam factor, and an exact profile sampled from the quartic
/// gives the closed form's prior.
#[test]
fn the_empirical_bayes_prior_decides_by_the_mode() {
    let information: f64 = 100.0;
    let at_threshold = THRESHOLD * information.sqrt();
    assert!(!prior(&[quartic(0.9 * at_threshold, information)]).accepted, "a score below the threshold");
    let above = prior(&[quartic(1.1 * at_threshold, information)]);
    assert!(above.accepted && above.log_lambda.exp() < 1.1 * at_threshold && above.mode_scale > 0.0, "{above:?}");
    let strong = prior(&[quartic(400.0, information)]);
    assert!(strong.accepted && strong.gain > 300.0, "{strong:?}");
    assert_near("a strong direction's prior", strong.log_lambda, (information / 400.0).ln(), 0.2);
    let refused = prior(&[quartic(-5.0, information), quartic(-40.0, information)]);
    assert!(refused.log_lambda.is_infinite(), "no positive direction: {refused:?}");
    let beside = |eigenvalue: f64, negatives: usize| {
        let mut directions = vec![quartic(eigenvalue, information)];
        directions.extend((0..negatives).map(|_| quartic(-300.0, information)));
        prior(&directions).accepted
    };
    assert!(beside(400.0, 3), "a strong direction beside three negative ones");
    assert!(!beside(1.1 * at_threshold, 2), "a marginal direction beside two negative ones");
    let profile = prior(&[sampled(400.0, information, 8.0, 1.25)]);
    assert!(profile.accepted);
    assert_near("the profile's prior", profile.log_lambda, strong.log_lambda, 1e-3);
    assert_near("the profile's gain", profile.gain, strong.gain, 1e-2 * strong.gain);
    assert_near("the profile's mode", profile.mode_scale, strong.mode_scale, 1e-3);
}

/// Every prior is certified or refused ([`prior`]). A positive first direction beside negative
/// ones whose Occam factors outweigh it has its infimum at `λ → ∞`: a hand-rolled secant stopped
/// at a finite `ρ` there and reported that prior with a negative gain. A profile whose value
/// carries more rounding than a seed-relative tolerance must still certify: the second set's
/// minimum −0.904 sits among channels of magnitude 7.5.
#[test]
fn the_empirical_bayes_prior_is_a_certified_minimum_or_a_refusal() {
    let outweighed = prior(&[
        quartic(0.087_776_022_525_470_23, 0.071_663_948_857_696_47),
        quartic(-42.451_280_621_543_155, 24.034_589_866_078_31),
        quartic(-27.985_945_809_076_46, 0.280_927_402_614_955),
        quartic(-309.233_908_949_846_35, 1_158.957_268_798_450_5),
    ]);
    assert!(outweighed.log_lambda.is_infinite(), "{outweighed:?}");
    let resolved = prior(&[
        quartic(43.258, 73.916),
        quartic(-404.07, 8.53),
        quartic(-37.0, 1.56),
        quartic(-0.1265, 1.18e-4),
        quartic(-2.64, 0.163),
    ]);
    assert!(resolved.accepted && resolved.log_lambda.is_finite(), "{resolved:?}");
    let mut rng = Rng(7);
    let refused = (0..3000)
        .filter(|_| {
            let rank = 1 + (rng.uniform() * 5.0) as usize;
            let directions: Vec<DirectionEvidence> = (0..rank)
                .map(|i| {
                    let information = 10f64.powf(rng.uniform() * 8.0 - 4.0);
                    let strength = if i == 0 { rng.uniform() * 6.0 } else { rng.uniform() * 12.0 - 10.0 };
                    quartic(strength * information.sqrt() * 10f64.powf(rng.uniform() * 2.0), information)
                })
                .collect();
            prior(&directions).log_lambda.is_infinite()
        })
        .count();
    assert!((1..3000).contains(&refused), "{refused} of 3000 refused");
}

/// A sampled profile's evidence tends to the current rank's `c = 0` as the prior pins the
/// loading to zero, however coarse its sampling. Its likelihood integral is a trapezoidal rule
/// of fixed spacing `h`; once the prior's width `λ^{−1/2}` falls below `h` that rule collapses
/// onto the node at zero, and the prior's normaliser must be formed by the same rule or the
/// ratio reads `c ≈ −½ ln(λh²/2π)`, falling without bound: the search then ran to `ρ → ∞`, and a
/// fit with such a proposal failed instead of refusing the atom. The derivatives are the exact
/// ones of that value, tail included.
#[test]
fn a_sampled_profile_normalises_its_prior_by_its_own_rule() {
    let information: f64 = 100.0;
    let at_threshold = THRESHOLD * information.sqrt();
    for (mu, per_mode, reach) in
        [(400.0, 1.0, 2.0), (400.0, 0.25, 2.0), (1.1 * at_threshold, 1.0, 3.0), (0.9 * at_threshold, 0.5, 3.0), (2.0, 1.0, 6.0)]
    {
        let directions = [sampled(mu, information, per_mode, reach), quartic(-30.0, 5.0)];
        let (pinned, _) = ridge_profile(&directions[..1], 80.0, 0.0);
        let band = pinned.decrement_bands.as_ref().expect("bands").objective;
        assert_near(format_args!("μ {mu}: c at ρ = 80"), pinned.value, 0.0, band);
        for rho in [-4.0, 0.0, 3.0, 8.0, 14.0] {
            let at = |rho: f64| {
                let (sample, _) = ridge_profile(&directions, rho, 0.0);
                (sample.value, sample.gradient[0], sample.hessian.as_ref().expect("curvature")[[0, 0]])
            };
            let step = 1e-5;
            let (low, (_, slope, curvature), high) = (at(rho - step), at(rho), at(rho + step));
            let differences = ((high.0 - low.0) / (2.0 * step), (high.1 - low.1) / (2.0 * step));
            assert!(apart(differences.0, slope) < 1e-5, "μ {mu} ρ {rho}: slope {slope} against {}", differences.0);
            assert!(apart(differences.1, curvature) < 1e-5, "μ {mu} ρ {rho}: curvature {curvature} against {}", differences.1);
        }
        prior(&directions[..1]);
        prior(&directions);
    }
}

/// Eigenvalues 3 and 1 give `(3 + 1)² / (3² + 1²)`, in whatever units.
#[test]
fn effective_rank_is_invariant_to_extreme_covariance_units() {
    let covariance = array![[2.0, 1.0], [1.0, 2.0]];
    for scale in [1.0e-200, 1.0, 1.0e200] {
        assert_near(format_args!("scale {scale:e}"), effective_rank(&(&covariance * scale)), 1.6, 1e-14);
    }
    assert_eq!(effective_rank(&Array2::zeros((2, 2))), 0.0);
}

/// The residuals of `people` over five time units, whose three marks share a risk that swings at a
/// phase of each person's own.
fn swinging_risks(seed: u64, people: usize, nodes: usize) -> Vec<SubjectResiduals> {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let expected = 4.5 / nodes as f64;
    (0..people)
        .map(|_| {
            let phase = 2.0 * PI * rng.uniform();
            let times: Vec<f64> = (0..nodes).map(|n| 5.0 * (n as f64 + rng.uniform()) / nodes as f64).collect();
            let scores = times
                .iter()
                .flat_map(|t| [1.2, 0.8, 0.3].map(|loading| 0.8 * expected * (loading * (3.0 * t + phase).sin()).exp()))
                .map(|chance| f64::from(rng.uniform() < chance) - expected)
                .collect();
            let curvatures = vec![expected; 3 * nodes];
            SubjectResiduals { times, scores, fourth_cumulants: curvatures.clone(), curvatures, pairs: Vec::new() }
        })
        .collect()
}

/// The search for the next atom's rate certifies its maximum on each of these cohorts. Close to it the
/// score changes by less than its rounding, and a line search that asks for a decrease refused the
/// maximiser itself (gam#4636). From where the score is zero it goes on, although the slope of the
/// gain vanishes there too.
#[test]
fn rounding_does_not_stop_the_search_for_a_new_atoms_rate_4636() {
    let mut failed = Vec::new();
    for (people, nodes) in [(20, 30), (100, 50)] {
        let resolution = 0.5 / (people * nodes) as f64;
        for seed in 1..=60 {
            let cohort = swinging_risks(seed, people, nodes);
            let atom = match best_new_atom(&cohort, 3, 5.0, (1e-8, 100.0), resolution) {
                Ok(atom) => atom.expect("a band of rates"),
                Err(error) => {
                    failed.push(format!("{people} people, seed {seed}: {error}"));
                    continue;
                }
            };
            let centre = if atom.at_lower_limit { 1e-8_f64.ln() } else { atom.log_rate };
            for step in [-0.1, -0.01, 0.01, 0.1] {
                let near = GainPoint::at(&cohort, 3, centre + step, 5.0).expect("the gain near its maximum").gain();
                if near > atom.standardised_gain + resolution {
                    failed.push(format!("{people} people, seed {seed}: {near} at {step} from {}", atom.standardised_gain));
                }
            }
        }
    }
    assert!(failed.is_empty(), "{} of 120: {failed:#?}", failed.len());
}

/// Time run backwards leaves the score and its derivatives alone, and what it changes in their last
/// digits is within the rounding charged to them. That charge stays far below the score itself.
#[test]
fn the_rounding_of_the_covariance_score_is_bounded_4636() {
    for people in [1, 7, 60] {
        let cohort = swinging_risks(3, people, 40);
        let backwards = |x: &[f64]| x.chunks_exact(3).rev().flatten().copied().collect::<Vec<f64>>();
        let reversed: Vec<SubjectResiduals> = cohort
            .iter()
            .rev()
            .map(|subject| SubjectResiduals {
                times: subject.times.iter().rev().map(|t| 5.0 - t).collect(),
                scores: backwards(&subject.scores),
                curvatures: backwards(&subject.curvatures),
                fourth_cumulants: backwards(&subject.fourth_cumulants),
                pairs: Vec::new(),
            })
            .collect();
        for rho in [-2.0, 0.5, 3.0] {
            let (one, other) = (covariance_score(&cohort, 3, rho, 5.0), covariance_score(&reversed, 3, rho, 5.0));
            let (rounding, _) = score_rounding(&cohort, 3, rho.exp() / 5.0);
            for ((one, other), rounding) in one.iter().zip(&other).zip(rounding) {
                let moved = (one - other).mapv(|x| x * x).sum().sqrt();
                let size = one.mapv(|x| x * x).sum().sqrt();
                assert!(moved > 0.0 && moved <= 2.0 * rounding, "{people} people at {rho}: {moved:e} against {rounding:e}");
                assert!(rounding < 1e-9 * size, "{people} people at {rho}: {rounding:e} of {size:e}");
            }
        }
    }
}

/// Two marks read together whose scores nearly cancel along `(3, 4)`, where all that is left over
/// lies: `S = [[16 + δ, −12], [−12, 9 + δ]]` leaves `κ = δ` of terms of size ten, and the rounding of
/// `J` is relative to those. The score and its derivatives stay within the rounding charged to them, which
/// grows as `1/δ` and no faster (gam#4636).
#[test]
fn the_rounding_of_a_cancelling_information_is_charged_4636() {
    let times = [0.0, 0.4, 1.1, 1.5, 2.6];
    let left = [0.5, 0.75, -0.25, 1.0, 0.5];
    for exponent in 2..=40 {
        // Both variances hold it exactly.
        let delta = (16.0 + 1.3 * 0.5_f64.powi(exponent)) - 16.0;
        let cohort = [SubjectResiduals {
            times: times.to_vec(),
            scores: left.iter().flat_map(|s| [3.0 * s, 4.0 * s]).collect(),
            curvatures: [16.0 + delta, 9.0 + delta].repeat(5),
            fourth_cumulants: vec![0.0; 10],
            pairs: (0..5).map(|node| (node, 0, 1, -12.0)).collect(),
        }];
        for rho in [-1.0_f64, 0.0, 1.0] {
            // `Σ_{n,m} x_n x_m e^{−r|Δ|}` and its two derivatives in `ln r`.
            let sums = |x: &[f64; 5], rate: f64| {
                let mut sums = [0.0; 3];
                for (t, x_n) in times.iter().zip(x) {
                    for (u, x_m) in times.iter().zip(x) {
                        let far = rate * (t - u).abs();
                        let kernel = x_n * x_m * (-far).exp();
                        sums = [sums[0] + kernel, sums[1] - far * kernel, sums[2] + (far * far - far) * kernel];
                    }
                }
                sums
            };
            let [own, own1, own2] = sums(&left, rho.exp()).map(|sum| 25.0 * sum);
            let top = own - 5.0 * delta;
            let [j, j1, j2] = sums(&[1.0; 5], 2.0 * rho.exp());
            let score = top / (delta * j.sqrt());
            let slope = own1 / top - 0.5 * j1 / j;
            let bend = own2 / top - (own1 / top).powi(2) - 0.5 * (j2 / j - (j1 / j).powi(2));
            let exact = [score, score * slope, score * (slope * slope + bend)];
            let point = GainPoint::at(&cohort, 2, rho, 1.0).expect("the score at a rate");
            for ((found, exact), band) in point.score.iter().zip(exact).zip(point.bands) {
                let moved = (found - exact).abs();
                assert!(moved <= band, "2^-{exponent} at {rho}: {moved:e} against {band:e} of {exact:e}");
                assert!(band <= 1e-12 / delta * score, "2^-{exponent} at {rho}: {band:e} of {score:e}");
            }
        }
    }
}

/// Counting everybody thirty times multiplies the gain and moves no rate: the search is as sharp in
/// a large cohort as in a small one.
#[test]
fn a_repeated_cohort_keeps_the_rate_of_its_new_atom_4636() {
    for seed in [1, 3, 9, 11] {
        let rate = |copies: usize| {
            let cohort: Vec<SubjectResiduals> = (0..copies).flat_map(|_| swinging_risks(seed, 40, 30)).collect();
            let atom = best_new_atom(&cohort, 3, 5.0, (1e-8, 100.0), 1e-4).expect("a rate").expect("a band of rates");
            (atom.log_rate, atom.standardised_gain / copies as f64)
        };
        let ((once, gain), (repeated, repeated_gain)) = (rate(1), rate(30));
        assert_near(format_args!("seed {seed}: the rate"), repeated, once, 1e-6);
        assert_near(format_args!("seed {seed}: the gain"), repeated_gain, gain, 1e-9);
    }
}

/// The slope and the curvature that search reads are those of its score, for marks whose variances
/// differ from node to node, whose fourth cumulants are their own and which are read together.
#[test]
fn the_standardised_score_has_exact_derivatives_in_the_rate_4636() {
    let mut rng = Rng(11);
    let mut cohort = swinging_risks(5, 40, 30);
    for subject in &mut cohort {
        for (variance, cumulant) in subject.curvatures.iter_mut().zip(&mut subject.fourth_cumulants) {
            *variance *= 0.2 + 3.0 * rng.uniform().powi(2);
            *cumulant *= 0.5 + rng.uniform();
        }
        subject.pairs = (0..30).step_by(7).map(|node| (node, 0, 2, 0.1 * (rng.uniform() - 0.5))).collect();
    }
    let at = |rho: f64| GainPoint::at(&cohort, 3, rho, 5.0).expect("the score at a rate").score;
    let step = 1e-4;
    for rho in [-3.0, -0.5, 0.4, 1.3, 2.8, 3.5] {
        let (below, here, above) = (at(rho - step), at(rho), at(rho + step));
        for order in [1, 2] {
            let difference = (above[order - 1] - below[order - 1]) / (2.0 * step);
            assert_near(format_args!("derivative {order} at {rho}"), here[order], difference, 1e-6 * (1.0 + difference.abs()));
        }
    }
}
