use super::*;
use ndarray::array;
use rand::{RngExt, SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Gamma as GammaDist, Poisson as PoissonDist};

const ALPHA: f64 = 0.1;

const BERNOULLI: ConformalGlmFamily = ConformalGlmFamily::BernoulliLogit;
const POISSON: ConformalGlmFamily = ConformalGlmFamily::PoissonLog;
const NEGATIVE_BINOMIAL: ConformalGlmFamily =
    ConformalGlmFamily::NegativeBinomialLog { theta: 3.0 };
const GAMMA: ConformalGlmFamily = ConformalGlmFamily::GammaLog;
const FAMILIES: [ConformalGlmFamily; 4] = [BERNOULLI, POISSON, NEGATIVE_BINOMIAL, GAMMA];

/// The row `[1, x, x², …]` with `p` entries.
fn row(x: f64, p: usize) -> Array1<f64> {
    Array1::from_shape_fn(p, |j| x.powi(j as i32))
}

fn rows(xs: &[f64], p: usize) -> Array2<f64> {
    Array2::from_shape_fn((xs.len(), p), |(i, j)| xs[i].powi(j as i32))
}

fn set_at(
    sub: &GlmFullConformalSubstrate,
    x: &Array1<f64>,
    offset: f64,
    alpha: f64,
    u: f64,
) -> GlmFullConformalSet {
    sub.prediction_set_with_uniform(x, offset, alpha, u).unwrap()
}

fn contains(set: &GlmFullConformalSet, z: f64) -> bool {
    set.intervals.iter().any(|piece| piece.contains(z))
}

/// Whether the candidate `z` is a member by one solve and a count of the ranks at its
/// coefficients, apart from the set's pruning and error bounds.
fn is_member(
    sub: &GlmFullConformalSubstrate,
    x: &Array1<f64>,
    offset: f64,
    z: f64,
    alpha: f64,
    u: f64,
) -> bool {
    let test = TestRow { x, offset };
    let node = sub.solve(&test, Augmentation::Response(z), &sub.warm_start).unwrap();
    assert!(node.certifies(node.error));
    let score = |eta: f64, y: f64| sub.family.score_weight(eta, y).0.abs();
    let at_test = score(x.dot(&node.beta) + offset, z);
    let labeled = fast_av(&sub.x, &node.beta) + &sub.offset;
    let (mut greater, mut tied) = (0, 0);
    for (&eta, &y) in labeled.iter().zip(&sub.y) {
        let at_row = score(eta, y);
        greater += usize::from(at_row > at_test);
        tied += usize::from(at_row == at_test);
    }
    greater as f64 + u * (1 + tied) as f64 > conformal_rank_threshold(alpha, sub.n() + 1)
}

/// The minimiser over the labeled rows alone (the tilt at `s = 0`).
fn refit_labeled_rows(sub: &GlmFullConformalSubstrate) -> Array1<f64> {
    let test = TestRow { x: &Array1::zeros(sub.p()), offset: 0.0 };
    let node = sub.solve(&test, Augmentation::Tilt(0.0), &sub.warm_start).unwrap();
    assert!(node.certifies(node.error), "the labeled-row refit did not certify");
    node.beta
}

/// The substrate with its rows in another order.
fn permuted(
    sub: &GlmFullConformalSubstrate,
    order: &[usize],
    warm_start: Array1<f64>,
) -> GlmFullConformalSubstrate {
    GlmFullConformalSubstrate::new(
        sub.family,
        sub.x.select(Axis(0), order),
        sub.y.select(Axis(0), order),
        sub.offset.select(Axis(0), order),
        sub.s_lambda.clone(),
        sub.penalty_count,
        warm_start,
    )
    .unwrap()
}

// ---- Random rows at a fixed penalty. ----

/// `n` rows on `[1, x, x²]` with offsets, and responses drawn from the family.
struct Data {
    x: Array2<f64>,
    y: Array1<f64>,
    offset: Array1<f64>,
}

/// A uniform draw on `[−width/2, width/2)`.
fn centred(rng: &mut StdRng, width: f64) -> f64 {
    rng.random::<f64>() * width - width / 2.0
}

fn eta_true(x: f64) -> f64 {
    0.3 + 0.8 * x - 0.4 * x * x
}

fn draw(family: ConformalGlmFamily, eta: f64, rng: &mut StdRng) -> f64 {
    let mu = family.mean(eta);
    match family {
        ConformalGlmFamily::BernoulliLogit => f64::from(rng.random::<f64>() < mu),
        ConformalGlmFamily::PoissonLog => PoissonDist::new(mu).unwrap().sample(rng),
        ConformalGlmFamily::NegativeBinomialLog { theta } => {
            let lambda = GammaDist::new(theta, mu / theta).unwrap().sample(rng);
            if lambda > 0.0 {
                PoissonDist::new(lambda).unwrap().sample(rng)
            } else {
                0.0
            }
        }
        ConformalGlmFamily::GammaLog => GammaDist::new(2.0, mu / 2.0).unwrap().sample(rng),
    }
}

fn data(family: ConformalGlmFamily, n: usize, rng: &mut StdRng) -> Data {
    let xs: Vec<f64> = (0..n).map(|_| centred(rng, 2.0)).collect();
    let offset: Array1<f64> = (0..n).map(|_| centred(rng, 0.4)).collect();
    let y = xs.iter().zip(&offset).map(|(&x, &o)| draw(family, eta_true(x) + o, rng)).collect();
    Data { x: rows(&xs, 3), y, offset }
}

/// The rows of `d` with a ridge on the non-intercept columns that does not look at them, so the
/// augmented points are exactly exchangeable. `selected` is the number of strengths the fit chose.
fn substrate(family: ConformalGlmFamily, d: &Data, selected: usize) -> GlmFullConformalSubstrate {
    GlmFullConformalSubstrate::new(
        family,
        d.x.clone(),
        d.y.clone(),
        d.offset.clone(),
        Array2::from_diag(&array![0.0, 0.5, 0.5]),
        Some(selected),
        Array1::zeros(3),
    )
    .unwrap()
}

// ---- Fixed rows whose strengths were selected. ----

const TWELVE: [f64; 12] = [-1.4, -1.1, -0.8, -0.5, -0.2, 0.1, 0.4, 0.7, 1.0, 1.3, 1.6, 1.9];
const SIX: [f64; 6] = [-1.2, -0.83, -0.19, 0.36, 0.77, 1.41];

/// Responses to [`TWELVE`] on a rising trend.
fn responses(family: ConformalGlmFamily) -> Array1<f64> {
    match family {
        ConformalGlmFamily::PoissonLog => array![1., 0., 2., 1., 1., 2., 3., 2., 4., 3., 5., 6.],
        _ => array![0., 0., 1., 0., 0., 1., 0., 1., 0., 1., 1., 1.],
    }
}

/// A fit on the powers of `xs` that selected one strength for each penalty component.
fn selected(
    family: ConformalGlmFamily,
    xs: &[f64],
    y: Array1<f64>,
    components: &[Array2<f64>],
    warm_start: Array1<f64>,
) -> GlmFullConformalSubstrate {
    let p = warm_start.len();
    let total = components.iter().fold(Array2::<f64>::zeros((p, p)), |total, part| total + part);
    let offset = Array1::zeros(xs.len());
    let count = Some(components.len());
    GlmFullConformalSubstrate::new(family, rows(xs, p), y, offset, total, count, warm_start)
        .unwrap()
        .with_components(components.to_vec())
        .unwrap()
}

fn slope_penalty(scale: f64) -> [Array2<f64>; 1] {
    [array![[0., 0.], [0., scale]]]
}

/// A line through [`TWELVE`] with a penalty on its slope.
fn one_strength(
    family: ConformalGlmFamily,
    scale: f64,
    warm_start: Array1<f64>,
) -> GlmFullConformalSubstrate {
    selected(family, &TWELVE, responses(family), &slope_penalty(scale), warm_start)
}

/// A first difference and a ridge on the same two columns, so `log|λ₁S₁ + λ₂S₂|₊` does not split
/// into one term per strength and `tr(S_ρ⁺S_k)` depends on both.
fn two_components() -> [Array2<f64>; 2] {
    [
        array![[0., 0., 0.], [0., 1., -1.], [0., -1., 1.]],
        array![[0., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
    ]
}

fn two_strengths(xs: &[f64], y: Array1<f64>) -> GlmFullConformalSubstrate {
    selected(BERNOULLI, xs, y, &two_components(), Array1::zeros(3))
}

// ---- Derivatives against differences. ----

/// The Richardson combination `(4·D(h) − D(2h))/3` of a central difference `D`, which cancels its
/// `h²` truncation, and its bar: four times its change from the combination an octave coarser,
/// plus the roundoff the evaluations carry into it (gam#2765).
fn richardson(difference: impl Fn(f64) -> f64, h: f64, roundoff: f64) -> (f64, f64) {
    let [fine, middle, wide] = [h, 2.0 * h, 4.0 * h].map(difference);
    let reference = (4.0 * fine - middle) / 3.0;
    let coarse = (4.0 * middle - wide) / 3.0;
    (reference, 4.0 * (reference - coarse).abs() + roundoff)
}

/// `f′(x)` with its bar. `evaluation_error` bounds the absolute error of one evaluation of `f`; the
/// caller states it, because the size of `f(x)` says nothing about the error of a solve.
fn first_difference(f: impl Fn(f64) -> f64, x: f64, h: f64, evaluation_error: f64) -> (f64, f64) {
    richardson(|w| (f(x + w) - f(x - w)) / (2.0 * w), h, 1.5 * evaluation_error / h)
}

/// `f″(x)` with its bar, as [`first_difference`].
fn second_difference(f: impl Fn(f64) -> f64, x: f64, h: f64, evaluation_error: f64) -> (f64, f64) {
    let centre = f(x);
    let roundoff = (17.0 / 3.0) * evaluation_error / (h * h);
    richardson(|w| (f(x + w) - 2.0 * centre + f(x - w)) / (w * w), h, roundoff)
}

/// Compares derivatives with differences over a grid. Each lies within the difference's bar, and
/// each difference stands clear of its bar somewhere on the grid, or the comparison would decide
/// nothing. That is not asked of every point: a derivative can be zero there.
struct Comparison {
    clear: Vec<f64>,
}

impl Comparison {
    fn of(derivatives: usize) -> Self {
        Self { clear: vec![0.0; derivatives] }
    }

    fn check(&mut self, derivative: usize, analytic: f64, (fd, bar): (f64, f64), at: &str) {
        assert!(
            (analytic - fd).abs() <= bar,
            "{at}, derivative {derivative}: {analytic}, difference {fd}, bar {bar:e}"
        );
        self.clear[derivative] = self.clear[derivative].max(fd.abs() / bar);
    }

    fn finish(self) {
        assert!(self.clear.iter().all(|&ratio| ratio > 1.0), "unresolved: {:?}", self.clear);
    }
}

#[test]
fn score_and_weight_are_the_derivatives_of_the_nll() {
    for family in FAMILIES {
        let y = if family == GAMMA { 1.7 } else { 1.0 };
        for eta in [-2.0, -0.3, 0.0, 0.8, 2.5] {
            let h = 1e-5;
            let slope = |f: &dyn Fn(f64) -> f64| (f(eta + h) - f(eta - h)) / (2.0 * h);
            let (u, w) = family.score_weight(eta, y);
            assert!((u + slope(&|e| family.nll(e, y))).abs() < 1e-6, "{family:?} score at {eta}");
            let score_slope = slope(&|e| family.score_weight(e, y).0);
            assert!((w + score_slope).abs() < 1e-6, "{family:?} weight at {eta}");
            let log_weight_slope = slope(&|e| family.score_weight(e, y).1.ln());
            assert!(log_weight_slope.abs() <= 1.0 + 1e-6, "{family:?} curvature at {eta}");
            let z = family.response_of_score(eta, u);
            assert!((z - y).abs() < 1e-9, "{family:?} response of the score at {eta}");
        }
    }
}

/// `w` is the second η-difference of the negative log-likelihood, and `w′` and `w″` are differences
/// of `w` and `w′`. The curvature of both links is free of `y`, so one response is enough.
#[test]
fn weight_jet_is_the_curvature_of_the_nll_and_its_derivatives() {
    for family in [BERNOULLI, POISSON] {
        let y = 1.0;
        let mut comparison = Comparison::of(3);
        for eta in [-1.7, -0.6, 0.0, 0.4, 1.3_f64] {
            // The steps where roundoff meets truncation, for the two orders of difference. One
            // evaluation of a closed form errs by the unit roundoff of the size it reaches.
            let reach = 1.0 + eta.abs();
            let h_first = f64::EPSILON.cbrt() * reach;
            let h_second = f64::EPSILON.powf(0.25) * reach;
            let jet = |e: f64| family.weight_jet(e).unwrap();
            let (w, w1, w2) = jet(eta);
            let nll_error = f64::EPSILON * (family.nll(eta, y).abs() + reach);
            let weight_error = f64::EPSILON * (w.abs() + reach);
            let at = format!("{family:?} at {eta}");
            let from_nll = second_difference(|e| family.nll(e, y), eta, h_second, nll_error);
            comparison.check(0, w, from_nll, &at);
            comparison.check(1, w1, first_difference(|e| jet(e).0, eta, h_first, weight_error), &at);
            comparison.check(2, w2, first_difference(|e| jet(e).1, eta, h_first, weight_error), &at);
        }
        comparison.finish();
    }
    for family in [NEGATIVE_BINOMIAL, GAMMA] {
        assert!(family.weight_jet(0.3).is_none(), "{family:?} re-selects nothing");
    }
}

/// The gradient and Hessian of the re-selection criterion against differences of its value and
/// gradient: one strength for both families, and two strengths, whose cross terms only this reads
/// (gam#4103).
#[test]
fn criterion_derivatives_match_independent_differences() {
    let one: Vec<Array1<f64>> = [-3., -0.5, 1., 3.].map(|rho| array![rho]).to_vec();
    let two = vec![array![-2., 1.], array![0.5, -1.5], array![2., 2.]];
    let line = |family| one_strength(family, 1.0, Array1::zeros(2));
    for (sub, levels, strengths) in [
        (line(BERNOULLI), vec![0., 1.], one.clone()),
        (line(POISSON), vec![0., 2., 5.], one),
        (two_strengths(&TWELVE, responses(BERNOULLI)), vec![0., 1.], two),
    ] {
        let reselection = sub.reselection.as_ref().unwrap();
        let p = sub.p();
        let test = TestRow { x: &row(0.35, p), offset: 0.1 };
        let count = reselection.units.len();
        let mut comparison = Comparison::of(count * (1 + count));
        for &z in &levels {
            let jet = |rho: &Array1<f64>| {
                sub.laml_jet(reselection, &test, z, rho, &Array1::zeros(p)).unwrap()
            };
            for rho in &strengths {
                let here = jet(rho);
                assert_eq!(here.hessian, here.hessian.t());
                // One evaluation is a certified solve, so its error is the certificate's relative
                // tolerance on the criterion's scale, and the step is that tolerance's cube root,
                // where this roundoff meets the truncation of a central difference.
                let evaluation_error = GLM_CONVERGENCE_RTOL * here.value.abs().max(1.);
                let at = format!("{:?} z={z} rho={rho}", sub.family);
                for k in 0..count {
                    let h = GLM_CONVERGENCE_RTOL.cbrt() * (1. + rho[k].abs());
                    let slope = |read: &dyn Fn(LamlJet) -> f64| {
                        let along = |value: f64| {
                            let mut moved = rho.clone();
                            moved[k] = value;
                            read(jet(&moved))
                        };
                        first_difference(along, rho[k], h, evaluation_error)
                    };
                    comparison.check(k, here.gradient[k], slope(&|jet| jet.value), &at);
                    for l in 0..count {
                        let entry = count * (1 + k) + l;
                        let reference = slope(&|jet| jet.gradient[l]);
                        comparison.check(entry, here.hessian[[k, l]], reference, &at);
                    }
                }
            }
        }
        comparison.finish();
    }
}

#[test]
fn discrete_sets_match_brute_force_enumeration() {
    let mut rng = StdRng::seed_from_u64(20260919);
    for family in [BERNOULLI, POISSON, NEGATIVE_BINOMIAL] {
        for _ in 0..8 {
            let sub = substrate(family, &data(family, 60, &mut rng), 0);
            let x = row(centred(&mut rng, 2.0), 3);
            let set = set_at(&sub, &x, 0.1, ALPHA, 0.5);
            let top = if family == BERNOULLI { 1 } else { 80 };
            for z in (0..=top).map(f64::from) {
                let member = is_member(&sub, &x, 0.1, z, ALPHA, 0.5);
                assert_eq!(contains(&set, z), member, "{family:?} at {z}: {:?}", set.intervals);
            }
            let bounded = set.intervals.iter().all(|run| run.hi.is_finite());
            assert!(bounded, "{family:?}: the count tail must bound the set");
        }
    }
}

/// A near-Poisson fit estimates a huge θ. The score bound θ alone would put the tail near a
/// million counts.
#[test]
fn near_poisson_negative_binomial_tail_is_on_the_data_scale() {
    let mut rng = StdRng::seed_from_u64(31);
    let d = data(POISSON, 60, &mut rng);
    let sub = substrate(ConformalGlmFamily::NegativeBinomialLog { theta: 1e6 }, &d, 0);
    let x = row(0.3, 3);
    let k_max = (conformal_rank_threshold(ALPHA, sub.n() + 1) - 0.5).floor() as usize;
    let tail = sub.count_score_tail(&TestRow { x: &x, offset: 0.0 }, k_max).unwrap();
    let set = set_at(&sub, &x, 0.0, ALPHA, 0.5);
    let end = set.intervals.last().unwrap().hi;
    assert!(tail <= d.y.sum() && end <= d.y.sum(), "tail score {tail}, end {end}");
    for z in (0..=end as usize + 5).map(|z| z as f64) {
        assert_eq!(contains(&set, z), is_member(&sub, &x, 0.0, z, ALPHA, 0.5), "z={z}");
    }
}

/// Means near `e¹¹` put the set tens of thousands of counts wide, and the tail thousands beyond it;
/// one solve per count would take minutes. The edges are exact boundaries.
#[test]
fn large_mean_poisson_set_costs_its_boundaries_not_its_width() {
    let mut rng = StdRng::seed_from_u64(4411);
    let n = 60;
    let xs: Vec<f64> = (0..n).map(|_| centred(&mut rng, 2.0)).collect();
    let count = |&x: &f64| PoissonDist::new((11.0 + 0.3 * x).exp()).unwrap().sample(&mut rng);
    let y = xs.iter().map(count).collect();
    let d = Data { x: rows(&xs, 3), y, offset: Array1::zeros(n) };
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let sub = substrate(POISSON, &d, 0);
        let set = set_at(&sub, &row(0.2, 3), 0.0, ALPHA, 0.5);
        sender.send((sub, set)).unwrap();
    });
    let (sub, set) = receiver
        .recv_timeout(std::time::Duration::from_secs(60))
        .expect("the large-mean Poisson set must not enumerate its counts");
    let (lo, hi) = (set.intervals[0].lo, set.intervals.last().unwrap().hi);
    assert!(lo > 0.0 && hi.is_finite(), "set {:?}", set.intervals);
    for z in [lo - 3.0, lo - 1.0, lo, lo + 1.0, hi - 1.0, hi, hi + 1.0, hi + 3.0] {
        let member = is_member(&sub, &row(0.2, 3), 0.0, z, ALPHA, 0.5);
        assert_eq!(contains(&set, z), member, "z={z}");
    }
}

/// Bernoulli and Poisson have no nuisance parameter beside the strengths, so one strength is
/// re-selected, and several are when the payload carries their components. The Gamma dispersion and
/// the negative-binomial θ are themselves estimated on the responses.
#[test]
fn certificate_distinguishes_conservative_frozen_from_refused() {
    use ConformalCertificate::{ConservativeFrozen, HonestRefit, Refused};
    let refused = Refused(ConformalRefusal::GlmFrozenPenalty);
    let several = Refused(ConformalRefusal::MultiPenalty);
    let reselects = [ConservativeFrozen, HonestRefit, several, HonestRefit];
    let frozen = [ConservativeFrozen, refused, refused, refused];
    for (family, expected) in [(BERNOULLI, reselects), (POISSON, reselects), (GAMMA, frozen)] {
        let counts = [(0, 0), (1, 0), (3, 0), (3, 3)];
        let certificates = counts.map(|(chosen, carried)| family.certificate(Some(chosen), carried));
        assert_eq!(certificates, expected, "{family:?}");
    }
    assert_eq!(NEGATIVE_BINOMIAL.certificate(Some(0), 0), refused);
    let unknown = Refused(ConformalRefusal::UnknownPenaltyStructure);
    assert_eq!(POISSON.certificate(None, 0), unknown);
    assert_eq!((refused.code(), refused.label()), (-7, "refused:glm_frozen_penalty"));
    let conservative = (ConservativeFrozen.code(), ConservativeFrozen.label());
    assert_eq!(conservative, (2, "conservative_frozen"));
}

/// `1 − 0.9` is `0.0999…98` in binary, so the raw product is below 6 and would admit the
/// sixth-smallest rank as well.
#[test]
fn rank_threshold_at_a_decimal_level_is_the_intended_integer() {
    let level = 0.9;
    assert!((1.0 - level) * 60.0 < 6.0);
    assert_eq!(conformal_rank_threshold(1.0 - level, 60), 6.0);
    assert_eq!(conformal_rank_threshold(1.0 - 0.95, 100), 5.0);
    assert_eq!(conformal_rank_threshold(0.1, 51), 0.1 * 51.0);
}

/// Every exact member is in the set, and every end of the set is an exact boundary to solver
/// accuracy. `n = 50` leaves `α(n + 1)` fractional, `n = 59` at `α = 1 − 0.9` puts it on 6.
#[test]
fn gamma_set_is_a_tight_superset_of_the_exact_set() {
    let mut rng = StdRng::seed_from_u64(7011);
    for (n, alpha) in [(50, ALPHA), (50, ALPHA), (59, 1.0 - 0.9), (59, 1.0 - 0.9)] {
        let sub = substrate(GAMMA, &data(GAMMA, n, &mut rng), 0);
        let x = row(centred(&mut rng, 2.0), 3);
        let set = set_at(&sub, &x, 0.0, alpha, 0.5);
        let end = set.intervals.last().unwrap().hi;
        assert!(end.is_finite(), "{:?}", set.intervals);
        for k in 1..400 {
            let z = end * 1.5 * k as f64 / 400.0;
            let missing = is_member(&sub, &x, 0.0, z, alpha, 0.5) && !contains(&set, z);
            assert!(!missing, "exact member {z} missing from {:?}", set.intervals);
        }
        for piece in &set.intervals {
            for (edge, inside) in [(piece.lo, 1.0 + 1e-6), (piece.hi, 1.0 - 1e-6)] {
                let member = edge <= 0.0 || is_member(&sub, &x, 0.0, edge * inside, alpha, 0.5);
                assert!(member, "{edge} is not an exact boundary");
            }
        }
    }
}

#[test]
fn labeled_refit_reproduces_the_penalized_fit() {
    let mut rng = StdRng::seed_from_u64(99);
    for family in FAMILIES {
        let sub = substrate(family, &data(family, 80, &mut rng), 0);
        let nowhere = TestRow { x: &Array1::zeros(3), offset: 0.0 };
        let state = sub.state(&refit_labeled_rows(&sub), &nowhere, Augmentation::Tilt(0.0));
        assert!(vec_norm(&state.grad) < 1e-8 * state.natural_scale, "{family:?}");
    }
}

#[test]
fn penalty_recovery_zeros_unpenalized_columns_and_is_psd() {
    let gram = array![[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.0]];
    let normal = &gram + &array![[1e-15, 0.0, 0.0], [0.0, 2.0, 0.5], [0.0, 0.5, 1.0]];
    let s = penalty_from_normal_and_gram(&normal, &gram, &[1..3], 2.0).unwrap();
    assert_eq!(s, s.t(), "the recovered shape must be symmetric in storage");
    assert!(s.row(0).iter().chain(s.column(0)).all(|&v| v == 0.0));
    assert!((s[[1, 1]] - 4.0).abs() < 1e-12 && (s[[1, 2]] - 1.0).abs() < 1e-12);
    let mut indefinite = gram.clone();
    indefinite[[1, 1]] -= 1e-13;
    let s = penalty_from_normal_and_gram(&indefinite, &gram, &[1..3], 1.0).unwrap();
    assert!(s.eigh(Side::Lower).unwrap().0.iter().all(|&v| v >= -1e-15));
}

/// The count `0` sits exactly on the low end of the score walk, where rounding in `z(s)` once
/// pushed its image just above `0` and dropped it from a member run. These replayed draws had `0`
/// in by its own solve.
#[test]
fn count_zero_on_the_walk_edge_is_not_rounded_out() {
    let family = NEGATIVE_BINOMIAL;
    let (n, u) = (99, 0.5);
    let tau = conformal_rank_threshold(ALPHA, n + 1);
    let twin = vec![false; n];
    let mut rng = StdRng::seed_from_u64(4242 + 2);
    for replicate in 0..=802 {
        let d = data(family, n, &mut rng);
        let x = centred(&mut rng, 2.0);
        let offset = centred(&mut rng, 0.4);
        let response = draw(family, eta_true(x) + offset, &mut rng);
        if ![169, 249, 630, 637, 645, 717, 722, 802].contains(&replicate) {
            continue;
        }
        let sub = substrate(family, &d, 0);
        let x = row(x, 3);
        let member = |z: f64| sub.count_member(&TestRow { x: &x, offset }, z, u, &twin, tau);
        assert!(member(0.0), "replicate {replicate}");
        let set = set_at(&sub, &x, offset, ALPHA, u);
        let start = set.intervals.first().map(|run| run.lo);
        assert_eq!(start, Some(0.0), "replicate {replicate}: {:?}", set.intervals);
        assert_eq!(contains(&set, response), member(response), "replicate {replicate}: {response}");
    }
}

/// gam#4103: a walk over the counts may stop at a test score only if no larger level comes back
/// below it, which re-selection does not promise. At a fixed strength `du_*/dz > 0`, but in the
/// strength
///
/// ```text
///   β̇ = −H⁻¹S_ρβ̂,   du_*/dρ = −μ_*·(x_*ᵀβ̇) = μ_*·x_*ᵀH⁻¹S_ρβ̂
/// ```
///
/// has no determined sign, because `x_*` and `S_ρβ̂` are unrelated vectors. So the strengths of a
/// count are selected on capped responses, which stop moving, and the stop is not read at an end of
/// the selection domain. A fixture that shows one sign only is too narrow and should widen.
#[test]
fn the_test_score_is_not_monotone_in_the_smoothing_strength_4103() {
    let mut rng = StdRng::seed_from_u64(4103);
    let sub = substrate(POISSON, &data(POISSON, 40, &mut rng), 1);
    let reselection = sub.reselection.as_ref().unwrap();
    let (mut rises, mut falls) = (0, 0);
    for x in [-0.9, -0.3, 0.3, 0.9] {
        let x = row(x, 3);
        let test = TestRow { x: &x, offset: 0.0 };
        let scores = [-4.0, -2.0, 0.0, 2.0, 4.0].map(|rho| {
            let refit = sub.at_strengths(reselection, &array![rho], Array1::zeros(3)).unwrap();
            refit.solve(&test, Augmentation::Response(2.0), &refit.warm_start).unwrap().score_star
        });
        for pair in scores.windows(2) {
            // A step within the convergence tolerance of the two solves shows no direction.
            let floor = GLM_CONVERGENCE_RTOL * (1.0 + pair[0].abs().max(pair[1].abs()));
            rises += usize::from(pair[1] - pair[0] > floor);
            falls += usize::from(pair[1] - pair[0] < -floor);
        }
    }
    assert!(rises > 0 && falls > 0, "{rises} rises and {falls} falls of the test score");
}

#[test]
fn uncancelled_poisson_stationarity_preserves_3451() {
    use std::f64::consts::PI;
    let n = 16;
    let x = Array2::from_shape_fn((n, 2), |(i, j)| (PI * (i * j) as f64 / 15.0).cos());
    let y = Array1::from_shape_fn(n, |i| (1.0 + (2.0 * PI * i as f64 / 15.0).sin()).exp().round());
    let total = y.sum();
    let (offset, penalty) = (Array1::zeros(n), Array2::zeros((2, 2)));
    let warm_start = Array1::zeros(2);
    let sub =
        GlmFullConformalSubstrate::new(POISSON, x, y, offset, penalty, Some(0), warm_start).unwrap();
    let beta = refit_labeled_rows(&sub);
    let x_star = array![1.0, (PI * 0.37).cos()];
    let test = TestRow { x: &x_star, offset: 0.0 };
    let at_mean = Augmentation::Response(x_star.dot(&beta).exp());
    let state = sub.state(&beta, &test, at_mean);
    assert!(state.natural_scale >= total);
    assert!(sub.kkt_converged(&state));
    let cold = sub.solve(&test, at_mean, &Array1::zeros(2)).unwrap();
    assert!(cold.certifies(cold.error));
    assert!(vec_norm(&(&cold.beta - &beta)) <= 1e-9 * (1.0 + vec_norm(&beta)));
    let nonstationary =
        State { natural_scale: f64::INFINITY, grad: array![1.0, 1.0], ..state };
    assert!(!sub.kkt_converged(&nonstationary));
}

/// Identical zero rows tie the scores of every candidate exactly. At the candidate 0 every score is
/// `1/2`, so its p-value is `U` and it is a member when `U > α`. A row of a request takes the `U` of
/// its position, on every call.
#[test]
fn a_tied_candidate_is_decided_by_the_uniform_of_its_row() {
    let (zeros, warm_start) = (Array1::zeros(4), array![0.0]);
    let (x, y, offset) = (Array2::zeros((4, 1)), zeros.clone(), zeros);
    let penalty = array![[1.0]];
    let sub =
        GlmFullConformalSubstrate::new(BERNOULLI, x, y, offset, penalty, Some(0), warm_start)
            .unwrap();
    let x = array![0.0];
    for u in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.1, 1.0] {
        assert!(sub.prediction_set_with_uniform(&x, 0.0, 0.2, u).is_err());
    }
    for u in [0.0, 0.1, 0.2, 0.3, 1.0 - f64::EPSILON] {
        assert_eq!(contains(&set_at(&sub, &x, 0.0, 0.2, u), 0.0), u > 0.2, "U={u}");
    }
    let members: Vec<bool> = (0..8)
        .map(|position| {
            let [first, second] = [(); 2].map(|()| sub.prediction_set(&x, 0.0, 0.2, position));
            let (first, second) = (first.unwrap(), second.unwrap());
            assert_eq!(first.intervals, second.intervals, "position {position}");
            let member = contains(&first, 0.0);
            assert_eq!(member, conformal_tie_uniform(position) > 0.2, "position {position}");
            member
        })
        .collect();
    // Positions 0 and 2 draw 0.883 and 0.026: both verdicts occur.
    assert!(members.contains(&true) && members.contains(&false));
}

#[test]
fn supplied_uniform_preserves_row_permutation() {
    let sub = GlmFullConformalSubstrate::new(
        BERNOULLI,
        rows(&[-1.0, -0.4, 0.2, 0.8, 1.2, -0.8], 2),
        array![0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
        array![0.1, -0.2, 0.3, 0.0, -0.1, 0.2],
        array![[0.5, 0.0], [0.0, 0.7]],
        Some(0),
        Array1::zeros(2),
    )
    .unwrap();
    let reordered = permuted(&sub, &[3, 0, 5, 1, 4, 2], Array1::zeros(2));
    let x = row(0.35, 2);
    for u in [0.0, 0.17, 0.5, 0.93] {
        for alpha in [0.1, 0.3, 0.7] {
            let [ours, theirs] = [&sub, &reordered].map(|sub| set_at(sub, &x, 0.15, alpha, u));
            assert_eq!(ours.intervals, theirs.intervals, "U={u}, alpha={alpha}");
        }
    }
}

/// Each of five exchangeable rows is held out in turn, at a grid of `U`. The augmented fit is always
/// the same, and its fitted probability exceeds 1/2, so the two zero labels score above the three
/// ones: the ranks are `2U/5` for zeros and `(2 + 3U)/5` for ones.
#[test]
fn finite_exchangeability_and_uniform_grid_give_nominal_coverage() {
    let labels = [0.0, 0.0, 1.0, 1.0, 1.0];
    let mut covered = 0;
    for (held_out, &z) in labels.iter().enumerate() {
        let others = (0..5).filter(|&i| i != held_out).map(|i| labels[i]).collect();
        let (x, offset, penalty) = (Array2::ones((4, 1)), Array1::zeros(4), array![[0.5]]);
        let zero = array![0.0];
        let sub =
            GlmFullConformalSubstrate::new(BERNOULLI, x, others, offset, penalty, Some(0), zero)
                .unwrap();
        for k in 0..20 {
            let u = (k as f64 + 0.5) / 20.0;
            let rank = if z == 0.0 { 2.0 * u } else { 2.0 + 3.0 * u };
            let member = contains(&set_at(&sub, &array![1.0], 0.0, 0.3, u), z);
            assert_eq!(member, rank > 1.5, "held out {held_out}, U={u}");
            covered += usize::from(member);
        }
    }
    assert_eq!(covered, 70);
}

/// Rows are solved in parallel, each at many trial strengths.
#[test]
fn a_trial_strength_shares_the_labeled_design() {
    let sub = one_strength(BERNOULLI, 1.0, Array1::zeros(2));
    let reselection = sub.reselection.as_ref().unwrap();
    let trial = sub.at_strengths(reselection, &array![0.5], Array1::zeros(2)).unwrap();
    assert_eq!(trial.x.as_ptr(), sub.x.as_ptr());
}

#[test]
fn penalty_units_and_training_warm_start_do_not_change_selection() {
    let baseline = one_strength(BERNOULLI, 1., Array1::zeros(2));
    let x = row(0.35, 2);
    let test = TestRow { x: &x, offset: 0.1 };
    for scale in [1e-200, 1., 1e200] {
        let sub = one_strength(BERNOULLI, scale, array![30., -25.]);
        assert_eq!(sub.certificate, ConformalCertificate::HonestRefit);
        let [ours, theirs] = [&sub, &baseline].map(|sub| sub.reselection.as_ref().unwrap());
        assert_eq!(ours.units, theirs.units);
        for z in [0., 1.] {
            let chosen = sub.select_strengths(ours, &test, z).unwrap();
            assert_eq!(chosen, baseline.select_strengths(theirs, &test, z).unwrap());
        }
        let [ours, theirs] = [&sub, &baseline].map(|sub| set_at(sub, &x, 0.1, 0.3, 0.6));
        assert_eq!(ours.intervals, theirs.intervals);
    }
}

#[test]
fn selected_membership_matches_direct_refit_and_row_permutations() {
    let sub = one_strength(BERNOULLI, 1., Array1::zeros(2));
    let order = [7, 2, 11, 0, 9, 1, 10, 3, 8, 4, 6, 5];
    let reordered = permuted(&sub, &order, array![20., -30.]);
    let reselection = sub.reselection.as_ref().unwrap();
    let x = row(0.35, 2);
    let test = TestRow { x: &x, offset: 0.1 };
    for u in [0.1, 0.6, 0.9] {
        let set = set_at(&sub, &x, 0.1, 0.3, u);
        assert_eq!(set.intervals, set_at(&reordered, &x, 0.1, 0.3, u).intervals);
        for z in [0., 1.] {
            let (rho, _) = sub.select_strengths(reselection, &test, z).unwrap();
            let refit = sub.at_strengths(reselection, &rho, Array1::zeros(2)).unwrap();
            assert_eq!(contains(&set, z), is_member(&refit, &x, 0.1, z, 0.3, u), "U={u} z={z}");
        }
    }
}

#[test]
fn an_invalid_strength_or_start_is_not_a_frozen_answer() {
    let sub = one_strength(BERNOULLI, 1., Array1::zeros(2));
    let reselection = sub.reselection.as_ref().unwrap();
    for rho in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e6] {
        assert!(sub.at_strengths(reselection, &array![rho], Array1::zeros(2)).is_err());
    }
    let unpenalized = one_strength(BERNOULLI, 0., Array1::zeros(2));
    assert_eq!(unpenalized.certificate, ConformalCertificate::ConservativeFrozen);
    assert!(unpenalized.reselection.is_none());
    let (x, y, offset) = (rows(&TWELVE, 2), sub.y.clone(), sub.offset.clone());
    let penalty = sub.s_lambda.clone();
    let start = array![f64::NAN, 0.];
    let refusal = GlmFullConformalSubstrate::new(BERNOULLI, x, y, offset, penalty, Some(1), start);
    assert!(refusal.is_err());
}

/// [`SIX`] and its responses without one row.
fn without(held: usize, y: &Array1<f64>) -> (Vec<f64>, Array1<f64>) {
    let others: Vec<usize> = (0..6).filter(|&i| i != held).collect();
    (others.iter().map(|&i| SIX[i]).collect(), y.select(Axis(0), &others))
}

/// Each of six exchangeable rows is held out in turn and predicted from the other five. Every split
/// augments to the same multiset, so the fit is the same and the held-out row's p-value is
/// `(g + U(1 + t))/6` with `g` the rows scoring above it. At `α = 1/2` a row is kept exactly when
/// `g ≥ 3`: 12 of the 24 pairs of row and `U`, which is `1 − α`, and which a map frozen at the
/// training fit does not give (gam#4103). The largest count is decided by the shared-strength walk,
/// the others alone.
#[test]
fn honest_sets_cover_at_their_rank() {
    fn kept(
        y: &Array1<f64>,
        fit: impl Fn(usize, &[f64], Array1<f64>) -> GlmFullConformalSubstrate,
    ) -> usize {
        let mut kept = 0;
        for held in 0..6 {
            let (xs, others) = without(held, y);
            let sub = fit(held, &xs, others);
            assert_eq!(sub.certificate, ConformalCertificate::HonestRefit);
            let x = row(SIX[held], sub.p());
            for u in [0.125, 0.375, 0.625, 0.875] {
                kept += usize::from(contains(&set_at(&sub, &x, 0., 0.5, u), y[held]));
            }
        }
        kept
    }
    let labels = array![0., 0., 1., 0., 1., 1.];
    let counts = array![1., 0., 2., 1., 4., 7.];
    let slope = slope_penalty(1.0);
    let far = |held: usize| array![held as f64, -10.];
    let line = |held, xs: &[f64], y| selected(BERNOULLI, xs, y, &slope, far(held));
    assert_eq!(kept(&labels, line), 12);
    let counted = |_: usize, xs: &[f64], y| selected(POISSON, xs, y, &slope, Array1::zeros(2));
    assert_eq!(kept(&counts, counted), 12);
    assert_eq!(kept(&labels, |_, xs, y| two_strengths(xs, y)), 12);
}

/// Which row is the test row changes neither the selected strength nor the coefficients.
#[test]
fn augmented_row_roles_preserve_the_selected_fitting_map() {
    let y = array![0., 0., 1., 0., 1., 1.];
    let choices = [0, 1, 2, 3, 4, 5].map(|held| {
        let (xs, others) = without(held, &y);
        let start = array![held as f64, -10.];
        let sub = selected(BERNOULLI, &xs, others, &slope_penalty(1.0), start);
        let test = TestRow { x: &row(SIX[held], 2), offset: 0. };
        sub.select_strengths(sub.reselection.as_ref().unwrap(), &test, y[held]).unwrap()
    });
    let same = |a: &Array1<f64>, b: &Array1<f64>| (a - b).iter().all(|gap| gap.abs() < 1e-8);
    for (rho, beta) in &choices {
        assert!(same(rho, &choices[0].0) && same(beta, &choices[0].1), "{choices:?}");
    }
}

/// Scaling by the largest entry leaves the tiny one, and the division by the norm 2 rounds it to
/// zero, which would erase a penalized direction.
#[test]
fn unit_normalization_refuses_subnormal_rank_loss() {
    let tiny = f64::from_bits(1);
    assert_eq!(tiny / 2.0, 0.0);
    let penalty = Array2::from_diag(&array![1., 1., 1., 1., tiny]);
    let (y, zeros) = (array![0., 1., 0., 1., 0.], Array1::zeros(5));
    let (offset, start) = (zeros.clone(), zeros);
    let error =
        GlmFullConformalSubstrate::new(BERNOULLI, Array2::eye(5), y, offset, penalty, Some(1), start)
            .err()
            .expect("unit normalization must preserve each nonzero entry");
    assert!(error.contains("unit penalty normalization"), "{error}");
}

/// The steps partition the counts, a count and its step's first one are less than a Poisson
/// standard deviation apart, and the counts up to `m` have about `3√m` steps.
#[test]
fn strength_steps_partition_the_counts_within_their_own_spread() {
    let (mut first, mut steps) = (0.0, 0);
    while first <= 50_000.0 {
        let (_, last) = strength_step(first);
        assert!(last >= first && last - first < first.sqrt().max(1.0), "{first}..={last}");
        for y in [first, last] {
            assert_eq!(strength_step(y), (first, last));
        }
        assert!(first >= 4.0 || first == last, "{first}..={last}");
        first = last + 1.0;
        steps += 1;
    }
    assert!(steps <= 3 * 224, "{steps} steps");
}

/// Levels below the step of the largest labeled count select strengths of their own; from it on they
/// all select one, which is what lets the walk end.
#[test]
fn poisson_strengths_stop_moving_at_the_largest_labeled_count() {
    let sub = one_strength(POISSON, 1., Array1::zeros(2));
    let reselection = sub.reselection.as_ref().unwrap();
    let test = TestRow { x: &row(0.35, 2), offset: 0.1 };
    let rho = |z: f64| sub.select_strengths(reselection, &test, z).unwrap().0[0];
    assert_ne!(rho(0.), rho(3.));
    let shared = rho(6.);
    assert_ne!(rho(3.), shared);
    for z in [7., 40., 1e6] {
        assert_eq!(rho(z), shared, "z={z}");
    }
    // Five rounds to four.
    assert_eq!([0., 5., 6., 7.].map(|z| sub.selection_cap(z)), [4., 4., 6., 6.]);
    assert_eq!(rho(4.), rho(5.));
    let mut lone = sub.clone();
    lone.y.fill(0.);
    lone.y[4] = 3.;
    // Capped at the second largest response, no count would be left.
    assert_eq!([0., 2., 9.].map(|z| lone.selection_cap(z)), [3., 2., 3.]);
}

/// The honest Poisson set is finite and is the set of levels that are members of their own selected
/// refit, each decided here by a direct solve far past the set's end (gam#4103: this returned the
/// whole support).
#[test]
fn poisson_honest_set_is_its_levels_own_verdicts_and_ends_4103() {
    let sub = one_strength(POISSON, 1., Array1::zeros(2));
    let reselection = sub.reselection.as_ref().unwrap();
    let alpha = 0.3;
    let tau = conformal_rank_threshold(alpha, sub.n() + 1);
    for (x, offset) in [(0.35, 0.1), (1.7, 0.), (-1.3, 1.)] {
        let star = row(x, 2);
        let test = TestRow { x: &star, offset };
        let twin = sub.twin_rows(&test);
        for u in [0.1, 0.6, 0.95] {
            let set = set_at(&sub, &star, offset, alpha, u);
            assert_eq!(set.certificate, ConformalCertificate::HonestRefit);
            for z in (0..=60).map(f64::from) {
                let refit = sub.reselected(reselection, &test, z).unwrap();
                let member = refit.count_member(&test, z, u, &twin, tau);
                assert_eq!(contains(&set, z), member, "x={x} U={u} z={z}: {:?}", set.intervals);
            }
            let end = set.intervals.last().map_or(0., |run| run.hi);
            assert!(end < 60., "x={x} U={u}: the set runs to {end}");
        }
    }
}

/// Counts in the hundreds, whose steps are up to 24 counts wide: the walk over each step decides
/// every count as that count's own solve does.
#[test]
fn a_step_of_counts_is_decided_as_each_of_its_counts() {
    let mut sub = one_strength(POISSON, 1., Array1::zeros(2));
    sub.y.mapv_inplace(|y| (60. * y + 7. * y * y).round());
    let reselection = sub.reselection.as_ref().unwrap();
    let (alpha, u) = (0.3, 0.6);
    let tau = conformal_rank_threshold(alpha, sub.n() + 1);
    let x = row(0.35, 2);
    let test = TestRow { x: &x, offset: 0. };
    let twin = sub.twin_rows(&test);
    let set = set_at(&sub, &x, 0., alpha, u);
    let end = set.intervals.last().map_or(0., |run| run.hi);
    assert!(end > 20. && end < 600., "{:?}", set.intervals);
    let (mut first, mut members) = (0., 0);
    while first <= 620. {
        let (_, last) = strength_step(first);
        let refit = sub.reselected(reselection, &test, first).unwrap();
        for z in (first as usize..=last as usize).map(|z| z as f64) {
            let member = refit.count_member(&test, z, u, &twin, tau);
            members += usize::from(member);
            assert_eq!(contains(&set, z), member, "z={z}: {:?}", set.intervals);
        }
        first = last + 1.;
    }
    assert!(members > 20, "{:?}", set.intervals);
}

/// Several strengths are re-selected only with their components: a payload without them (v39) keeps
/// the refusal and the frozen map, and components that do not match the selected count are an error
/// rather than either answer. The Gamma dispersion is itself selected, so components do not make its
/// rows honest (gam#4103).
#[test]
fn components_widen_the_certificate_only_when_they_match_the_count_4103() {
    let honest = two_strengths(&TWELVE, responses(BERNOULLI));
    assert_eq!(honest.certificate, ConformalCertificate::HonestRefit);
    assert_eq!(honest.reselection.as_ref().unwrap().units.len(), 2);
    let with = |family, y: Array1<f64>, components: &[Array2<f64>]| {
        let (offset, penalty) = (Array1::zeros(12), honest.s_lambda.clone());
        let (x, start) = (rows(&TWELVE, 3), Array1::zeros(3));
        GlmFullConformalSubstrate::new(family, x, y, offset, penalty, Some(2), start)
            .unwrap()
            .with_components(components.to_vec())
    };
    let all = two_components();
    assert!(with(BERNOULLI, honest.y.clone(), &all[..1]).is_err(), "one block for two strengths");
    let without = with(BERNOULLI, honest.y.clone(), &[]).unwrap();
    let gamma = with(GAMMA, honest.y.mapv(|v| v + 0.5), &all).unwrap();
    for (sub, reason) in [
        (without, ConformalRefusal::MultiPenalty),
        (gamma, ConformalRefusal::GlmFrozenPenalty),
    ] {
        assert_eq!(sub.certificate, ConformalCertificate::Refused(reason));
        assert!(sub.reselection.is_none());
    }
}
