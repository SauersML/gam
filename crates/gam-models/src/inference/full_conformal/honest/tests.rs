//! The honest set against brute-force refits, and its coverage in seeded draws.

use super::*;
use crate::inference::full_conformal::conformal_rank_threshold;
use crate::inference::full_conformal::test_support::{
    contains, keeps_last_row, penalized_fit, with_row, with_value,
};
use gam_solve::estimate::rho_domain;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, StudentT, Uniform};
use rayon::prelude::*;
use std::f64::consts::PI;

const P: usize = 7;

fn cosine_row(t: f64) -> Array1<f64> {
    Array1::from_shape_fn(P, |j| (j as f64 * PI * t).cos())
}

/// The curvature penalty of the cosine basis, which leaves the constant and the first harmonic
/// free.
fn curvature_penalty() -> Array2<f64> {
    let entry = |j: usize| if j >= 2 { (j as f64).powi(4) } else { 0.0 };
    Array2::from_diag(&Array1::from_shape_fn(P, entry))
}

#[derive(Clone, Copy, Debug)]
enum Scenario {
    /// A step the cosine basis cannot represent, Gaussian noise.
    MisspecifiedMean,
    /// A smooth mean with Student-t noise of 2.5 degrees of freedom.
    HeavyTails,
    /// A smooth mean with noise sd rising five-fold across the design.
    Heteroscedastic,
}

/// Labeled rows and one exchangeable test row, with the uniform of its smoothed p-value, which is
/// drawn after the rows.
struct Table {
    x: Array2<f64>,
    y: Array1<f64>,
    x_star: Array1<f64>,
    y_star: f64,
    u: f64,
}

impl Scenario {
    const ALL: [Self; 3] = [Self::MisspecifiedMean, Self::HeavyTails, Self::Heteroscedastic];

    fn draw(self, rng: &mut StdRng) -> (f64, f64) {
        let t = Uniform::new(0.0, 1.0).unwrap().sample(rng);
        let smooth = (2.0 * PI * t).sin();
        let normal = Normal::new(0.0, 1.0).unwrap();
        let y = match self {
            Self::MisspecifiedMean => (if t < 0.4 { -1.0 } else { 1.5 }) + 0.4 * normal.sample(rng),
            Self::HeavyTails => smooth + 0.4 * StudentT::new(2.5).unwrap().sample(rng),
            Self::Heteroscedastic => smooth + (0.1 + 0.5 * t) * normal.sample(rng),
        };
        (t, y)
    }

    fn sample(self, n: usize, seed: u64) -> Table {
        let mut rng = StdRng::seed_from_u64(seed);
        let (mut x, mut y) = (Array2::zeros((n, P)), Array1::zeros(n));
        for i in 0..n {
            let (t, response) = self.draw(&mut rng);
            x.row_mut(i).assign(&cosine_row(t));
            y[i] = response;
        }
        let (t, y_star) = self.draw(&mut rng);
        let u = Uniform::new(0.0, 1.0).unwrap().sample(&mut rng);
        Table { x, y, x_star: cosine_row(t), y_star, u }
    }
}

impl Table {
    /// The honest row at `α` of a fit that selected `count` strengths, stored as `penalty`.
    fn honest(
        &self,
        penalty: &Array2<f64>,
        count: usize,
        alpha: f64,
        u: f64,
    ) -> Result<HonestFullConformal, String> {
        let (x, y, x_star) = (&self.x, &self.y, &self.x_star);
        let weights = Array1::ones(y.len());
        honest_full_conformal_with_uniform(x, y, &weights, penalty, count, x_star, alpha, u)
    }

    /// The Layer-1 set at a fixed penalty.
    fn frozen(&self, penalty: &Array2<f64>, alpha: f64) -> FullConformalSet {
        let (x, y, x_star) = (&self.x, &self.y, &self.x_star);
        let weights = Array1::ones(y.len());
        ExactGaussianFullConformal::new_with_uniform(x, y, &weights, penalty, x_star, 0.5)
            .and_then(|engine| engine.prediction_set(alpha))
            .unwrap()
    }
}

/// The Gaussian REML criterion of rows on the cosine basis, `σ²` profiled out and constants
/// dropped, from a dense Cholesky factor of its own at each `ρ = log λ`:
///
/// ```text
///   V(ρ) = (n − 2)·log D(ρ) + log|XᵀX + λS| − (P − 2)·ρ,   D = min ‖y − Xβ‖² + λβᵀSβ
/// ```
///
/// Production never evaluates the selected strength at one response. This does, by a scan, which a
/// test may.
struct Reml {
    x: Array2<f64>,
    s: Array2<f64>,
    gram: Array2<f64>,
    domain: (f64, f64),
}

impl Reml {
    fn new(x: Array2<f64>, s: &Array2<f64>) -> Self {
        let gram = x.t().dot(&x);
        let interval = rho_domain::penalty_range_gammas_from_gram(&gram, s)
            .as_deref()
            .and_then(rho_domain::resolvability_interval);
        Self { x, s: s.clone(), gram, domain: rho_domain::coordinate_domain(interval, None) }
    }

    /// The global minimizer `ρ̂` over the closed domain: a scan, then a golden section.
    fn selected_rho(&self, y: &Array1<f64>) -> f64 {
        let xty = self.x.t().dot(y);
        let criterion = |rho: f64| {
            let penalty = &self.s * rho.exp();
            let Ok(factor) = (&self.gram + &penalty).cholesky(Side::Lower) else {
                return f64::INFINITY;
            };
            let beta = factor.solvevec(&xty);
            let residual = y - &self.x.dot(&beta);
            let rss = residual.dot(&residual) + beta.dot(&penalty.dot(&beta));
            let log_det = 2.0 * factor.diag().iter().map(|pivot| pivot.ln()).sum::<f64>();
            (y.len() - 2) as f64 * rss.ln() + log_det - (P - 2) as f64 * rho
        };
        let (lo, hi) = self.domain;
        let step = (hi - lo) / 240.0;
        let (best, _) = (0..=240)
            .map(|k| lo + step * f64::from(k))
            .map(|rho| (rho, criterion(rho)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        let (mut a, mut b) = ((best - step).max(lo), (best + step).min(hi));
        for _ in 0..40 {
            let width = 0.5 * (5.0_f64.sqrt() - 1.0) * (b - a);
            if criterion(b - width) < criterion(a + width) {
                b = a + width;
            } else {
                a = b - width;
            }
        }
        0.5 * (a + b)
    }

    /// Whether the last row is kept by the refit at the strength all rows select.
    fn keeps_last_row(&self, y: &Array1<f64>, alpha: f64) -> bool {
        let beta = penalized_fit(&self.x, y, &(&self.s * self.selected_rho(y).exp()));
        keeps_last_row(&self.x, y, &beta, alpha, 0.5)
    }
}

/// The honest set equals the brute-force one on a grid of 1601 responses that covers every finite
/// end, and far out in both tails; only points within a grid spacing of an end may differ. The
/// brute force has power: it refutes the set of the frozen strength.
#[test]
fn honest_set_matches_brute_force_reml_refits() {
    let penalty = curvature_penalty();
    let cases: Vec<(Scenario, usize, u64, f64)> = Scenario::ALL
        .into_iter()
        .flat_map(|scenario| {
            [(12, 11, 0.2), (20, 23, 0.1), (30, 37, 0.1), (40, 41, 0.2)]
                .map(|(n, seed, alpha)| (scenario, n, seed, alpha))
        })
        .collect();
    let counts: Vec<(usize, usize)> = cases
        .into_par_iter()
        .map(|(scenario, n, seed, alpha)| {
            let table = scenario.sample(n, seed);
            let honest = table.honest(&penalty, 1, alpha, 0.5).unwrap();
            assert_eq!(honest.certificate, ConformalCertificate::HonestRefit);
            let frozen = table.frozen(&penalty, alpha);
            let finite_ends = |set: &FullConformalSet| -> Vec<f64> {
                let ends = set.intervals.iter().flat_map(|piece| [piece.lo, piece.hi]);
                ends.filter(|end| end.is_finite()).collect()
            };
            let (ends, frozen_ends) = (finite_ends(&honest.set), finite_ends(&frozen));
            let center = honest.plug_in_mean;
            let reach = ends.iter().chain(&frozen_ends).map(|end| (end - center).abs());
            let half_width = 1.5 * reach.fold(1.0, f64::max);
            let spacing = 2.0 * half_width / 1600.0;
            let grid = (0..=1600).map(|k| center - half_width + spacing * f64::from(k));
            let tails = [1.0e2, 1.0e4, 1.0e6]
                .into_iter()
                .flat_map(|scale| [center - scale * half_width, center + scale * half_width]);
            let reml = Reml::new(with_row(&table.x, &table.x_star), &penalty);
            let mut frozen_mismatches = 0;
            for z in grid.chain(tails) {
                if ends.iter().any(|end| (z - end).abs() <= spacing) {
                    continue;
                }
                let kept = reml.keeps_last_row(&with_value(&table.y, z), alpha);
                assert_eq!(contains(&honest.set, z), kept, "{scenario:?} n={n} α={alpha} z={z}");
                frozen_mismatches += usize::from(contains(&frozen, z) != kept);
            }
            (ends.len(), frozen_mismatches)
        })
        .collect();
    assert!(counts.iter().any(|&(ends, _)| ends > 0), "no case exercised a finite end");
    assert!(counts.iter().any(|&(_, frozen)| frozen > 0), "the frozen set is never refuted");
}

/// The stored strength is irrelevant: `ρ` is measured relative to `Sλ`, and rescaling `Sλ` moves
/// the domain with it. Exactly so in real arithmetic; in `f64` a breakpoint is located only as
/// finely as the criterion separates strengths near its minimizer, `√(band/curvature)` in `ρ`, and
/// a rescaled domain bisects `ρ` at different points, so the retained cell around a breakpoint may
/// differ by that resolution, always on the side of keeping.
#[test]
fn honest_set_does_not_depend_on_the_stored_strength() {
    let table = Scenario::Heteroscedastic.sample(25, 5);
    let set_at = |scale: f64| {
        let row = table.honest(&(curvature_penalty() * scale), 1, 0.1, 0.5).unwrap();
        assert_eq!(row.certificate, ConformalCertificate::HonestRefit);
        row.set.intervals
    };
    let base = set_at(1.0);
    for scale in [1.0e-3, 7.5, 1.0e4] {
        let other = set_at(scale);
        assert_eq!(other.len(), base.len(), "scale {scale}");
        for (a, b) in other.iter().zip(&base) {
            for (u, v) in [(a.lo, b.lo), (a.hi, b.hi)] {
                let close = u == v || (u - v).abs() <= 1.0e-4 * (1.0 + v.abs());
                assert!(close, "scale {scale}: endpoint {u} vs {v}");
            }
        }
    }
}

/// Every refusal is typed, and the set it returns is the Layer-1 set.
#[test]
fn unsupported_penalty_structures_are_refused_loudly() {
    let table = Scenario::HeavyTails.sample(20, 9);
    let penalty = curvature_penalty();
    for (count, expected) in [
        (2, ConformalCertificate::Refused(ConformalRefusal::MultiPenalty)),
        (0, ConformalCertificate::ExactFrozen),
    ] {
        let row = table.honest(&penalty, count, 0.1, 0.5).unwrap();
        assert_eq!(row.certificate, expected, "penalty count {count}");
        assert_eq!(row.set.intervals, table.frozen(&penalty, 0.1).intervals, "count {count}");
    }
}

/// The strength is searched in the resolvability domain of the augmented Gram against the penalty
/// (#2902). Orthogonal columns give the one generalized eigenvalue by hand: four rows of `±1` and
/// the test row's 1 over a penalty of 2, `γ = 5/2`, so the domain is `ln γ ± ½ ln ε`.
#[test]
fn the_domain_is_the_resolvability_interval_of_the_augmented_gram_2902() {
    let x = Array2::from_shape_fn((4, 2), |(i, j)| if i * j % 2 == 1 { -1.0 } else { 1.0 });
    let y = Array1::from(vec![1.0, 2.0, 3.0, 5.0]);
    let penalty = Array2::from_diag(&Array1::from(vec![0.0, 2.0]));
    let x_star = Array1::from(vec![0.0, 1.0]);
    let (lo, hi) = Basis::build(&x, &y, &penalty, &x_star).unwrap().unwrap().domain;
    let half_width = -0.5 * f64::EPSILON.ln();
    let center = 2.5_f64.ln();
    assert!((lo - (center - half_width)).abs() <= 1.0e-12, "{lo}");
    assert!((hi - (center + half_width)).abs() <= 1.0e-12, "{hi}");
}

/// The residual sum the criterion takes the logarithm of is formed from residuals (#2280). The
/// response is the unpenalized `cos πt` and a residual of norm 1e-8 off the design, whose square is
/// below one ulp of `yᵀy ≈ 23`: `yᵀy − cᵀβ̂` cannot represent it. The test row sits where the
/// cosine vanishes, so at `z = 0` it adds nothing.
#[test]
fn a_residual_below_the_rounding_of_yty_survives_2280() {
    let n = 45;
    let at = |i: usize| i as f64 / (n as f64 - 1.0);
    let x = Array2::from_shape_fn((n, P), |(i, j)| (j as f64 * PI * at(i)).cos());
    let wobble = Array1::from_shape_fn(n, |i| {
        (2.0 * PI * at(i)).sin() + 0.05 * (13.0 * i as f64 + 0.7).sin()
    });
    let off_design = &wobble - &x.dot(&penalized_fit(&x, &wobble, &Array2::zeros((P, P))));
    let planted = 1.0e-8_f64;
    let y = &x.column(1) + &(&off_design * (planted / off_design.dot(&off_design).sqrt()));
    let basis = Basis::build(&x, &y, &curvature_penalty(), &cosine_row(0.5)).unwrap().unwrap();
    let rss: f64 = basis.projection_residuals.iter().map(|row| row.value(0.0).powi(2)).sum();
    assert!((rss / planted.powi(2) - 1.0).abs() <= 1.0e-3, "{rss:e}");
}

// ── Coverage ─────────────────────────────────────────────────────────────

const REPLICATES: u64 = 2000;
const ALPHAS: [f64; 2] = [0.1, 0.05];

/// The scenarios and sizes of the study. The guarantee holds at every size, so a larger one asks
/// the same question for more time.
const CELLS: usize = 4;

/// The probability that the whole study reports a failure when the honest map covers at exactly
/// `1 − α`. It is spent once over all tallies, not once per tally (#3338).
const FALSE_ALARM_BUDGET: f64 = 0.01;

/// The exchangeability identity of a fixed penalty's map at `(α, u)`.
///
/// Hold out each of the `n + 1` augmented rows in turn and invert on the other `n` with the same
/// `u`. At its own held-out response every fold's augmented data is the same `n + 1` rows, and the
/// fixed-penalty fit is symmetric in them, so every fold scores the same residuals. A fold is
/// covered exactly when its row's strict-dominator count `r` satisfies `r + u > α(n + 1)`, and with
/// distinct scores `r` takes each value in `0..=n` once. So the number of covered folds is
/// `#{r ∈ 0..=n : r + u > α(n + 1)}` exactly: the finite-sample statement that `1 − α` coverage
/// averages, checked with no sampling noise. Returns that count, or what contradicts it.
fn exchangeability_identity(table: &Table, alpha: f64) -> Result<usize, String> {
    let n = table.y.len();
    let rows = with_row(&table.x, &table.x_star);
    let responses = with_value(&table.y, table.y_star);
    let mut covered = 0;
    for fold in 0..=n {
        let keep: Vec<usize> = (0..=n).filter(|&i| i != fold).collect();
        let held_out = Table {
            x: rows.select(ndarray::Axis(0), &keep),
            y: responses.select(ndarray::Axis(0), &keep),
            x_star: rows.row(fold).to_owned(),
            y_star: responses[fold],
            u: table.u,
        };
        let row = held_out.honest(&curvature_penalty(), 0, alpha, table.u)?;
        if row.certificate != ConformalCertificate::ExactFrozen {
            return Err(format!("fold {fold}: certified {}", row.certificate.label()));
        }
        covered += usize::from(contains(&row.set, held_out.y_star));
    }
    let threshold = conformal_rank_threshold(alpha, n + 1);
    let count = (0..=n).filter(|&r| r as f64 + table.u > threshold).count();
    if covered != count {
        return Err(format!("{covered} of {} folds are covered, not {count}", n + 1));
    }
    Ok(count)
}

/// The honest map of a fit that selected its strength on the labeled rows: whether it covers the
/// test row, and how many refits it ran. One factorization has to do.
fn honest_replicate(table: &Table, alpha: f64) -> Result<(bool, usize), String> {
    let penalty = curvature_penalty();
    let trained = &penalty * Reml::new(table.x.clone(), &penalty).selected_rho(&table.y).exp();
    let row = table.honest(&trained, 1, alpha, table.u)?;
    if row.certificate != ConformalCertificate::HonestRefit || row.cost.factorizations != 1 {
        return Err(format!("{} at a cost of {:?}", row.certificate.label(), row.cost));
    }
    Ok((contains(&row.set, table.y_star), row.cost.extra_refits))
}

/// One cell of the study, over the same replicates at both `α`: the identity on each, the honest
/// map's coverage at least `1 − α` less the Monte Carlo band, and a median of at most two refits.
/// The seeds follow from the cell's place among the scenarios and the sizes `[20, 50, 200]`.
fn coverage_cell(scenario: Scenario, scenario_index: u64, n: usize, size_index: u64) {
    let base = 1_000_003 * (1 + scenario_index) + 10_007 * (1 + size_index);
    let outcomes: Vec<[Result<(bool, usize), String>; 2]> = (base..base + REPLICATES)
        .into_par_iter()
        .map(|seed| {
            let table = scenario.sample(n, seed);
            ALPHAS.map(|alpha| {
                exchangeability_identity(&table, alpha)
                    .and_then(|_| honest_replicate(&table, alpha))
                    .map_err(|error| format!("{scenario:?} n={n} seed={seed} α={alpha}: {error}"))
            })
        })
        .collect();
    // All of them, not the first: how many rows are refused is part of the answer (#3394).
    let errors: Vec<_> = outcomes.iter().flatten().filter_map(|row| row.as_ref().err()).collect();
    assert!(errors.is_empty(), "{} replicates fail: {errors:#?}", errors.len());

    let tallies = (CELLS * ALPHAS.len()) as f64;
    let level = 1.0 - FALSE_ALARM_BUDGET / tallies;
    let z = gam_math::probability::standard_normal_quantile(level).unwrap();
    let mut refits = Vec::new();
    for (index, alpha) in ALPHAS.into_iter().enumerate() {
        let rows = outcomes.iter().map(|outcome| outcome[index].as_ref().unwrap());
        refits.extend(rows.clone().map(|row| row.1));
        let coverage = rows.filter(|row| row.0).count() as f64 / REPLICATES as f64;
        let band = z * (coverage * (1.0 - coverage) / REPLICATES as f64).sqrt();
        assert!(
            coverage >= 1.0 - alpha - band,
            "{scenario:?} n={n} α={alpha}: coverage {coverage:.4}, band {band:.4}"
        );
    }
    refits.sort_unstable();
    let median = refits[refits.len() / 2];
    assert!(median <= 2, "{scenario:?} n={n}: a median of {median} refits per row");
}

#[test]
fn full_conformal_coverage_misspecified_mean_n20() {
    coverage_cell(Scenario::MisspecifiedMean, 0, 20, 0);
}

#[test]
fn full_conformal_coverage_misspecified_mean_n50() {
    coverage_cell(Scenario::MisspecifiedMean, 0, 50, 1);
}

#[test]
fn full_conformal_coverage_heavy_tails_n50() {
    coverage_cell(Scenario::HeavyTails, 1, 50, 1);
}

#[test]
fn full_conformal_coverage_heteroscedastic_n50() {
    coverage_cell(Scenario::Heteroscedastic, 2, 50, 1);
}

/// The identity holds, and its count moves with `α`: at `n = 20` the two differ for every `u`, so
/// the equality is the statement about ranks and not a constant both sides share (#3338).
#[test]
fn the_exchangeability_identity_holds_and_moves_with_alpha_3338() {
    let table = Scenario::Heteroscedastic.sample(20, 7);
    let counts = ALPHAS.map(|alpha| exchangeability_identity(&table, alpha).unwrap());
    assert!(0 < counts[0] && counts[0] < counts[1] && counts[1] <= 21, "{counts:?}");
}

/// A comparison that is strictly of one sign at one end of the cell and strictly of the other at
/// the other end crosses inside it, and the crossing is returned (#3338). The line `s − ¼` over
/// `[−1, 1]` is exact in binary from end to end, so the root is exact too.
#[test]
fn a_certified_sign_change_is_returned_at_the_crossing_3338() {
    let line = Affine::exact(-0.25, 1.0);
    assert_eq!(certified_sign_change(&line, 0.1, 0.0, -1.0, 1.0), Some(0.25));
    assert_eq!(line.value(0.25), 0.0);
}

/// Where the enclosure's width reaches across an end, no change of sign is established and the rule
/// declines rather than guessing (#3338). `value(1) = 0.75`, which a radius of 0.8 covers, and so
/// does a rounding growth of 0.7. A line of one sign does not cross at all.
#[test]
fn an_uncertified_crossing_returns_no_split_3338() {
    let line = Affine::exact(-0.25, 1.0);
    assert!(certified_sign_change(&line, 0.8, 0.0, -1.0, 1.0).is_none());
    assert!(certified_sign_change(&line, 0.0, 0.7, -1.0, 1.0).is_none());
    assert!(certified_sign_change(&Affine::exact(2.0, 1.0), 0.1, 0.0, -1.0, 1.0).is_none());
}
