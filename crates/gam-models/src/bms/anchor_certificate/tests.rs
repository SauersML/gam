//! When the closed form is kept and when a declared Gaussian law is refused: on a Gaussian score at
//! the stated rates, on another beyond doubt, and always where an exact tail says so.

use super::super::estimated_latent_law::build_empirical_law_on_own_axis;
use super::super::test_support::count_band;
use super::*;
use crate::probability::{TailProbability, WeightedChiSquareTerm, signed_weighted_chi_square_sf};
use gam_test_support::rng::TestRng;

fn law_of(z: &Array1<f64>) -> EmpiricalZGrid {
    let weights = Array1::ones(z.len());
    build_empirical_law_on_own_axis(
        z.view(),
        weights.view(),
        DEFAULT_EMPIRICAL_LATENT_GRID_SIZE,
        "a test",
    )
    .expect("a law")
}

/// The pass of a fit over `rows` people of weight one with one anchor each: its target, the scale
/// of its error, and its probability at a score.
fn pass<P: Fn(f64) -> f64>(
    law: &EmpiricalZGrid,
    rows: usize,
    anchor: impl Fn(usize) -> (f64, f64, P) + Sync,
) -> (Vec<(f64, f64, f64, f64)>, AnchorNoiseGram) {
    let mean = |values: &[f64]| law.weights.iter().zip(values).map(|(w, v)| w * v).sum::<f64>();
    closed_form_certificate_pass(
        rows,
        &vec![1.0; rows],
        &law.weights,
        rows as f64,
        || Ok(()),
        |_, row| {
            let (target, scale, probability) = anchor(row);
            let values: Vec<f64> = law.nodes.iter().map(|&u| probability(u)).collect();
            let center = mean(&values);
            let squares: Vec<f64> = values.iter().map(|v| (v - center) * (v - center)).collect();
            Ok([(center - target, mean(&squares).sqrt(), scale, values)])
        },
    )
    .expect("a pass")
}

/// The certificate of a Bernoulli fit of slope one whose scores are normal draws through `plant`.
/// The marginal index `q` of a person is independent of the score, and the anchor is the closed
/// form's `Φ(√2·q + u)` for the risk `Φ(q)`.
fn certificate(
    rows: usize,
    seed: u64,
    plant: fn(f64) -> f64,
) -> (ClosedFormAnchorResidual, AnchorNoiseGram) {
    let mut rng = TestRng::new(seed);
    let law = law_of(&Array1::from_shape_simple_fn(rows, || plant(rng.normal())));
    let mut rng = TestRng::new(seed ^ 0xC0FF_EE00);
    let index: Vec<f64> = (0..rows).map(|_| 0.6 * rng.normal()).collect();
    let (anchors, noise) = pass(&law, rows, |row| {
        let (q, risk) = (index[row], normal_cdf(index[row]));
        (risk, risk * (1.0 - risk), move |u: f64| normal_cdf(q * 2.0_f64.sqrt() + u))
    });
    let certificate =
        ClosedFormAnchorResidual::from_rows(&anchors, &noise, law.nodes.len(), rows as f64)
            .expect("a certificate");
    (certificate, noise)
}

/// On a Gaussian score the estimated law is preferred no more often than the design says, and a
/// declared Gaussian law is refused no more often than its test's size (#2968), which is reached
/// only at the least favourable loss and not at none.
#[test]
fn a_gaussian_score_gives_up_the_closed_form_at_most_at_the_design_rate_2926() {
    const TRIALS: u32 = 200;
    let (mut given_up, mut refused) = (0, 0);
    for trial in 0..TRIALS {
        let (certificate, noise) = certificate(2_000, 0x2926_CE57_0000 + u64::from(trial), |x| x);
        given_up += u32::from(!certificate.closed_form_chosen);
        let declared = noise.declared_gaussian_loss_test(certificate.residual_energy);
        refused += u32::from(declared.expect("a decision").refused);
    }
    for (what, count, rate) in [
        ("closed forms given up", given_up, CLOSED_FORM_CERTIFICATE_ALPHA),
        ("declarations refused", refused, AUTO_Z_CONDITIONAL_RAO_ALPHA),
    ] {
        let most = *count_band(TRIALS, rate).end();
        assert!(count <= most, "{count} {what} of {TRIALS}, more than {most}");
    }
}

/// An upper tail stretched above one deviation has a variance of 1.18, and an anchor is biased by
/// about `−½ α φ(α)` times the excess. Over 100 000 people that is an energy of 20, where the noise
/// has 0.31 and its 95 % quantile is 1.2: a miss has a probability below 1e-93. The least
/// favourable loss-free law of a declaration has its upper 1e-3 quantile near 5 (#2968).
#[test]
fn a_stretched_tail_gives_up_the_closed_form_and_refuses_the_declaration_2926() {
    let (certificate, noise) = certificate(100_000, 0x2926_CE57_1000, |x| x.max(1.5 * x - 0.5));
    let improbable = certificate.null_p_value < CLOSED_FORM_CERTIFICATE_ALPHA;
    assert!(improbable && !certificate.closed_form_chosen, "{}", certificate.summary());
    let declared = noise.declared_gaussian_loss_test(certificate.residual_energy);
    let declared = declared.expect("a decision");
    assert!(declared.refused, "{}", declared.summary());
    // What the rows say of the noise is what its modes say.
    let gap = declared.noise_energy / certificate.noise_energy - 1.0;
    assert!(gap.abs() < 1e-10, "{gap:e}");
}

/// The null law is read on the 65 nodes of the estimated law and not on the sample. The nodes keep
/// the sample's mean and variance, so for anchors linear in the score it is the sample's.
#[test]
fn the_nodes_keep_the_null_law_of_linear_anchors_2926() {
    const ROWS: usize = 500;
    let mut rng = TestRng::new(0x2926_CE57_3000);
    let z = Array1::from_shape_simple_fn(ROWS, || rng.normal());
    let mut sorted = z.to_vec();
    sorted.sort_by(f64::total_cmp);
    let even = vec![1.0 / ROWS as f64; ROWS];
    let sample = EmpiricalZGrid::new(sorted, even, "a test").expect("a law");
    let moments = |law: &EmpiricalZGrid| {
        let linear = |row: usize| (0.0, 1.0, move |u: f64| (1.0 + 0.01 * row as f64) * u);
        let modes = pass(law, ROWS, linear).1.null_weights().expect("modes");
        let squares: f64 = modes.iter().map(|mode| mode * mode).sum();
        [modes.iter().sum::<f64>(), squares.sqrt()]
    };
    let rounding = 16.0 * ROWS as f64 * f64::EPSILON;
    for (nodes, sample) in moments(&law_of(&z)).into_iter().zip(moments(&sample)) {
        assert!((nodes / sample - 1.0).abs() <= rounding, "{nodes} vs {sample}");
    }
}

/// The certificate decides on `P(χ²_1 > t)` only where a bound does.
#[test]
fn the_certificate_is_undecided_where_no_bound_decides_2926() {
    let mode = [WeightedChiSquareTerm { weight: 1.0, degrees_of_freedom: 1.0 }];
    let exact = |t: f64| signed_weighted_chi_square_sf(&mode, t);
    assert!(exact(2000.0).relative_error >= 1.0, "a tail below the smallest number is resolved");
    let straddling = TailProbability::with_relative_error(CLOSED_FORM_CERTIFICATE_ALPHA, 0.1);
    let unresolved = TailProbability::with_relative_error(0.0, 1.0);
    for (what, tail, t, decision) in [
        ("a tail of 0.157", exact(2.0), 2.0, Some(true)),
        ("a tail of 0.0143", exact(6.0), 6.0, Some(false)),
        ("an unresolved tail that Cantelli puts at 5e-7", exact(2000.0), 2000.0, Some(false)),
        ("an unresolved tail that Cantelli puts at a half", unresolved, 1.0 + 2.0_f64.sqrt(), None),
        ("bounds on both sides of the rate", straddling, 3.8, None),
        ("no number", TailProbability::invalid(), 2000.0, None),
    ] {
        assert_eq!(closed_form_kept_by_null_tail(tail, t, 1.0, 2.0), decision, "{what}");
    }
}

/// How many of 20 000 statistics `Σ_k λ_k (z_k + μ_k)² + outside` are refused. The tail falls in
/// the statistic, so they are decided from the largest to the first one kept, and the 64 below it
/// are kept too.
fn refusals(modes: &[f64], shifts: &[f64], outside: f64, seed: u64) -> u32 {
    let mut rng = TestRng::new(seed);
    let statistic = |_| {
        let square = |(mode, shift): (&f64, &f64)| mode * (rng.normal() + shift).powi(2);
        modes.iter().zip(shifts).map(square).sum::<f64>() + outside
    };
    let mut statistics: Vec<f64> = (0..DECLARATIONS).map(statistic).collect();
    statistics.sort_by(|a, b| b.total_cmp(a));
    let refused =
        |&t: &f64| declared_gaussian_loss_test(modes, t).expect("a decision").refused;
    let count = statistics.iter().take_while(|&t| refused(t)).count();
    assert!(!statistics[count..].iter().take(64).any(refused));
    count as u32
}

const DECLARATIONS: u32 = 20_000;

/// The declaration's test has its size where the null hypothesis is hardest: with the whole
/// permitted bias `N = Σ λ_k` on the largest mode, `μ_1 = √(N/λ_1)`. Elsewhere on the boundary,
/// with the bias outside the noise or on every mode in proportion, it refuses no more. By Imhof's
/// inversion the rates there are 5e-5 and 7e-4 where one mode dominates, and 1e-5 and the full 1e-3
/// for eight equal ones.
#[test]
fn a_declaration_is_refused_at_the_size_of_its_test_where_that_is_hardest_2968() {
    let band = count_band(DECLARATIONS, AUTO_Z_CONDITIONAL_RAO_ALPHA);
    for (modes, seed) in
        [(vec![1.0, 0.25, 0.05], 0x2968_5125_0000), (vec![0.1; 8], 0x2968_5125_0100)]
    {
        let energy: f64 = modes.iter().sum();
        let nowhere = vec![0.0; modes.len()];
        let mut on_the_largest = nowhere.clone();
        on_the_largest[0] = (energy / modes[0]).sqrt();
        for (shifts, outside, least, seed) in [
            (on_the_largest, 0.0, *band.start(), seed),
            (nowhere, energy, 0, seed + 1),
            (vec![1.0; modes.len()], 0.0, 0, seed + 2),
        ] {
            let count = refusals(&modes, &shifts, outside, seed);
            assert!(
                (least..=*band.end()).contains(&count),
                "{modes:?} shifted by {shifts:?} and {outside}: {count} refusals, {band:?}"
            );
        }
    }
}

/// With one mode the hardest law is `λ(z + 1)²`, whose tail is `Φ̄(s − 1) + Φ(−s − 1)` at
/// `s = √(t/λ)`; the values are mpmath's at 40 digits. The bounds hold it and are tight: every term
/// of the series is good to 1e-10. Far out no term is resolved and Cantelli's inequality refuses.
/// Without any mode there is nothing to refuse, and a statistic that is no number is an error.
#[test]
fn the_bounds_of_a_declaration_hold_the_exact_tail_of_one_mode_2968() {
    const MODE: f64 = 0.7;
    for (ratio, tail) in [
        (0.5, 0.659_099_217_332_225_4),
        (4.0, 0.160_005_151_963_087_15),
        (16.0, 1.350_184_683_201_973_7e-3),
        (40.0, 5.060_027_020_046_375e-8),
    ] {
        let test = declared_gaussian_loss_test(&[MODE], MODE * ratio).expect("a decision");
        let (lower, upper) = (test.p_value_lower, test.p_value_upper);
        assert!(
            lower <= tail * (1.0 + f64::EPSILON)
                && upper >= tail * (1.0 - f64::EPSILON)
                && upper - lower <= 1e-9 * tail,
            "{ratio}: {tail:e} in {lower:e}..{upper:e}"
        );
        assert_eq!(test.refused, tail < AUTO_Z_CONDITIONAL_RAO_ALPHA, "{ratio}");
    }
    let far = declared_gaussian_loss_test(&[MODE], 2000.0).expect("a decision");
    assert!(far.refused && far.p_value_upper < AUTO_Z_CONDITIONAL_RAO_ALPHA, "{}", far.summary());
    let nothing = declared_gaussian_loss_test(&[], 5.0).expect("a decision");
    assert!(!nothing.refused && nothing.p_value_lower == 1.0, "{}", nothing.summary());
    assert!(declared_gaussian_loss_test(&[MODE], f64::NAN).is_err());
}
