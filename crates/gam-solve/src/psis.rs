//! Pareto-smoothed importance-sampling utilities.
//!
//! The implementation is intentionally self-contained: it estimates the
//! generalized-Pareto tail shape `k` from the largest positive weights and
//! replaces only that empirical tail by monotone GPD expected quantiles.  The
//! returned `k_hat` has the usual GPD tail interpretation: values near zero
//! indicate light tails, `k > 0.5` indicates that the fitted tail has infinite
//! variance, and larger values mark increasingly unstable upper tails. Consumers
//! decide whether that tail is a draw-wise PSIS reliability diagnostic or another
//! influence diagnostic based on what the supplied weights represent.
//!
//! The shape is recovered with the Zhang–Stephens (2009) empirical-Bayes
//! profile estimator — the same GPD tail fit used by `loo`/ArviZ for draw-wise
//! PSIS diagnostics.
//! Crucially it is consistent across the entire `k ∈ (−∞, ∞)` range, including
//! the dangerous `k ≥ 0.5` regime where the GPD variance is infinite and the
//! older method-of-moments form `k = ½(1 − μ²/Var)` is structurally capped
//! below `0.5` and so cannot fire a heavy-tail gate.

pub use gam_problem::rho_posterior::WeightTailShape;

#[derive(Debug, Clone)]
pub struct PsisResult {
    pub smoothed: Vec<f64>,
    /// The fitted GPD shape of the upper tail, or [`WeightTailShape::Flat`]
    /// when every tail weight equals the threshold weight.
    pub shape: WeightTailShape,
    pub tail_start: usize,
    pub tail_count: usize,
}

pub const MIN_TAIL_COUNT: usize = 5;
const MAX_TAIL_FRACTION: f64 = 0.2;

/// Pseudo-observations of the weak `N(0.5, ·)`-style shrinkage prior that the
/// Zhang–Stephens estimator places on the REPORTED shape (Zhang & Stephens
/// 2009; the same `10` that `loo`/ArviZ use). The reported shape is the
/// convex combination `(n·k_raw + P·SHAPE_PRIOR_MEAN) / (n + P)` of the profile
/// fit and the prior mean, so it is materially prior-driven whenever the tail
/// sample `n` is not large compared with `P`.
pub(crate) const SHAPE_PRIOR_PSEUDO_OBSERVATIONS: f64 = 10.0;
/// Prior mean the reported shape is shrunk toward.
pub(crate) const SHAPE_PRIOR_MEAN: f64 = 0.5;

/// How many of the `n` sorted weights form the tail the GPD is fitted to.
///
/// This is the single source of truth for the rule — `pareto_smooth_weights`
/// calls it, and any consumer that needs to know how much tail sample a given
/// draw count buys (and hence how finely `k_hat` can be resolved) must ask
/// here rather than re-deriving `⌈√n⌉`.
///
/// Returns `0` for inputs too small to leave any non-tail observation.
pub fn tail_count(n: usize) -> usize {
    if n < 2 {
        return 0;
    }
    ((n as f64).sqrt().ceil() as usize)
        .max(MIN_TAIL_COUNT)
        .min(((MAX_TAIL_FRACTION * n as f64).ceil() as usize).max(MIN_TAIL_COUNT))
        .min(n - 1)
}

/// Standard error of the REPORTED shape at tail sample `tail_n` and shape `k`:
/// `√n(1+k)/(n+P)`, with `P` = `SHAPE_PRIOR_PSEUDO_OBSERVATIONS`.
///
/// The generalized-Pareto shape estimate has asymptotic standard error
/// `(1+k)/√n` at tail sample `n`, and the reported shape is the convex
/// combination `(n·k_raw + P·SHAPE_PRIOR_MEAN)/(n + P)`, which scales it by
/// `n/(n + P)`. This is the resolution of every verdict read off `k_hat`: a
/// grade whose `k_hat` sits within a few of these of a cutoff does not say which
/// side of the cutoff the true shape is on. Pair it with [`tail_count`] to size
/// a draw count `M` for a wanted resolution (#2946 T2).
pub fn shape_standard_error(tail_n: usize, k: f64) -> f64 {
    let n = tail_n as f64;
    n.sqrt() * (1.0 + k) / (n + SHAPE_PRIOR_PSEUDO_OBSERVATIONS)
}

/// Fewest draws `S` at which a PSIS estimate whose weights have tail shape `k`
/// is reliable: `⌈10^{1/(1−k)}⌉`, the inverse of the sample-size-dependent
/// threshold `k < 1 − 1/log₁₀ S` of Vehtari, Simpson, Gelman, Yao & Gabry
/// (2024, "Pareto smoothed importance sampling", JMLR 25). It is `10` at
/// `k ≤ 0`, `100` at `k = 0.5` and `2155` at `k = 0.7`, the shape beyond which
/// that paper holds no draw count makes the estimate reliable; for `k ≥ 1` (or
/// a non-finite `k`) it is `None`.
pub fn reliable_sample_size(k: f64) -> Option<usize> {
    if !(k < 1.0) {
        return None;
    }
    let exponent = 1.0 / (1.0 - k.max(0.0));
    Some(10f64.powf(exponent).ceil() as usize)
}

/// Pareto-smooth a non-negative weight vector and report the fitted GPD tail
/// shape.  Non-tail observations are left bit-identical; only the largest tail
/// observations are replaced by sorted GPD expected quantiles and then clipped
/// to be non-decreasing in the original sorted order.
///
/// When the largest weight equals the threshold (the largest non-tail weight),
/// every tail excess is exactly zero: the weights have no upper tail, there is
/// no shape to fit, and smoothing would return the same weights. That case is
/// reported as [`WeightTailShape::Flat`] with the weights unchanged (#3202). The
/// comparison is exact, because the tail is sorted and each of its weights lies
/// between the threshold and the largest weight.
pub fn pareto_smooth_weights(weights: &[f64]) -> Option<PsisResult> {
    if weights.len() < MIN_TAIL_COUNT * 2 || weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return None;
    }
    let mut indexed: Vec<(usize, f64)> = weights.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| a.1.total_cmp(&b.1));
    let n = indexed.len();
    let tail_count = tail_count(n);
    if tail_count == 0 {
        return None;
    }
    let tail_start = n - tail_count;
    let threshold = indexed[tail_start - 1].1;
    if indexed[n - 1].1 == threshold {
        return Some(PsisResult {
            smoothed: weights.to_vec(),
            shape: WeightTailShape::Flat,
            tail_start,
            tail_count,
        });
    }
    let excesses: Vec<f64> = indexed[tail_start..]
        .iter()
        .map(|(_, w)| (w - threshold).max(0.0))
        .collect();
    let (k_hat, sigma_hat) = fit_gpd_moments(&excesses)?;
    let mut smoothed = weights.to_vec();
    let mut previous = threshold;
    for (rank, (original_idx, _)) in indexed[tail_start..].iter().enumerate() {
        let p = (rank as f64 + 0.5) / tail_count as f64;
        let q = threshold + gpd_quantile(p, k_hat, sigma_hat).max(0.0);
        let monotone = q.max(previous);
        smoothed[*original_idx] = monotone;
        previous = monotone;
    }
    Some(PsisResult {
        smoothed,
        shape: WeightTailShape::Pareto(k_hat),
        tail_start,
        tail_count,
    })
}

/// Fit a generalized-Pareto distribution `1 − (1 + k·x/σ)^(−1/k)` to positive
/// excesses with the Zhang–Stephens (2009) empirical-Bayes profile estimator.
///
/// The GPD is reparameterised by the single scalar `b = −k/σ`.  For a fixed
/// `b` the shape has the closed-form profile MLE
/// `k(b) = mean_i log(1 − b·xᵢ)`, and the profile log-likelihood (up to an
/// additive constant) is `ℓ(b) = n·(log(−b/k(b)) − k(b) − 1)`.  Zhang &
/// Stephens place a diffuse grid of candidate `b` values around `1/x_max`
/// (the boundary of the admissible region) plus a quartile-scaled spread, then
/// average `b` under the softmax of `ℓ` — an empirical-Bayes posterior mean
/// rather than a single maximiser, which is markedly more stable in small
/// samples.  The shape is read back off the posterior-mean `b` and shrunk
/// toward `0.5` by a weak `N(0.5, …)`-style prior worth `PRIOR_K`
/// pseudo-observations (negligible once `n ≫ PRIOR_K`).
///
/// Unlike the method-of-moments identity `k = ½(1 − μ²/Var)` — which is bounded
/// above by `0.5` for every real sample and so can never report the heavy tails
/// (`k > 0.7`) the diagnostic exists to flag — this estimator is consistent for
/// `k` up to and beyond `1`, recovering the true shape to a couple percent from
/// a large exact sample.
///
/// Returns `(k_hat, sigma_hat)`, or `None` when there are too few positive
/// excesses or the data are degenerate (all equal / non-finite).
pub fn fit_gpd_moments(excesses: &[f64]) -> Option<(f64, f64)> {
    let mut x: Vec<f64> = excesses
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    if x.len() < MIN_TAIL_COUNT {
        return None;
    }
    x.sort_by(f64::total_cmp);
    let n = x.len();
    let nf = n as f64;

    // Admissible region is `b < 1/x_max`; the smallest order statistic sets the
    // quartile scale (Zhang & Stephens use the lower-quartile observation).
    let x_max = x[n - 1];
    let q_idx = ((nf / 4.0 + 0.5).floor() as usize)
        .saturating_sub(1)
        .min(n - 1);
    let x_star = x[q_idx];
    if !(x_max.is_finite() && x_max > 0.0 && x_star.is_finite() && x_star > 0.0) {
        return None;
    }

    // Weakly-informative prior: `PRIOR_BS` controls grid spread, `PRIOR_K`
    // pseudo-observations shrink the final shape toward 0.5 (Zhang–Stephens / loo).
    const PRIOR_BS: f64 = 3.0;
    const PRIOR_K: f64 = SHAPE_PRIOR_PSEUDO_OBSERVATIONS;
    let m_est = 30 + (nf.sqrt() as usize);

    // Profile log-likelihood `ℓ(b)` on the candidate grid (the `n·` factor and
    // additive constants are retained so the softmax weights match loo/ArviZ).
    let mut b_grid = Vec::with_capacity(m_est);
    let mut len_scale = Vec::with_capacity(m_est);
    let mut max_ls = f64::NEG_INFINITY;
    for j in 1..=m_est {
        let b =
            (1.0 - (m_est as f64 / (j as f64 - 0.5)).sqrt()) / (PRIOR_BS * x_star) + 1.0 / x_max;
        let k = profile_shape(b, &x);
        let arg = k.map(|k| -(b / k));
        let ls = if let (Some(k), Some(arg)) = (k, arg) {
            if arg.is_finite() && arg > 0.0 {
                nf * (arg.ln() - k - 1.0)
            } else {
                f64::NEG_INFINITY
            }
        } else {
            f64::NEG_INFINITY
        };
        if ls > max_ls {
            max_ls = ls;
        }
        b_grid.push(b);
        len_scale.push(ls);
    }
    if !max_ls.is_finite() {
        return None;
    }

    // Posterior mean of `b` under the (numerically stable) softmax of `ℓ`.
    let mut weight_sum = 0.0;
    let mut b_post = 0.0;
    for (&b, &ls) in b_grid.iter().zip(len_scale.iter()) {
        let w = if ls.is_finite() {
            (ls - max_ls).exp()
        } else {
            0.0
        };
        weight_sum += w;
        b_post += w * b;
    }
    if !(weight_sum.is_finite() && weight_sum > 0.0) {
        return None;
    }
    b_post /= weight_sum;
    if !b_post.is_finite() || b_post == 0.0 {
        return None;
    }

    let k_raw = profile_shape(b_post, &x)?;
    // The GPD scale is fixed by the fitted `b_post` and the *profile* shape that
    // generated it: `σ = −k(b_post)/b_post`. This is positive by construction for
    // a genuine tail, because the admissible profile shape `k_raw = mean log(1 −
    // b·xᵢ)` always carries the opposite sign of `b_post` (every `1 − b·xᵢ ∈ (0,
    // 1)` for `b_post > 0`, so `k_raw < 0`; symmetrically `k_raw > 0` for
    // `b_post < 0`). Computing σ here, before the shape is shrunk, mirrors
    // loo/ArviZ and keeps the sign relationship intact: a light tail (`k_raw < 0`)
    // yields `σ > 0` rather than being rejected.
    let sigma = -k_raw / b_post;
    // Shrink only the *reported* shape toward 0.5 by `PRIOR_K` pseudo-observations.
    // This affects the diagnostic value alone, never the scale's validity, so the
    // weak toward-0.5 prior can no longer flip `k`'s sign relative to `b_post` and
    // spuriously reject a perfectly valid light-tail fit.
    let k = (nf * k_raw + PRIOR_K * SHAPE_PRIOR_MEAN) / (nf + PRIOR_K);
    if !(k.is_finite() && sigma.is_finite() && sigma > 0.0) {
        return None;
    }
    Some((k, sigma))
}

/// Closed-form profile shape `k(b) = mean_i log(1 − b·xᵢ)` for fixed `b`.
///
/// A candidate is admissible only when every `1 - b*x_i` is finite and strictly
/// positive. Boundary or out-of-domain candidates are rejected before any log is
/// evaluated, so they cannot leak NaN/Inf through the profile likelihood.
#[inline]
fn profile_shape(b: f64, x: &[f64]) -> Option<f64> {
    if !b.is_finite() || x.is_empty() {
        return None;
    }
    let mut acc = 0.0_f64;
    for &xi in x {
        let arg = 1.0 - b * xi;
        if !(arg.is_finite() && arg > 0.0) {
            return None;
        }
        acc += arg.ln();
    }
    Some(acc / x.len() as f64)
}

#[inline]
fn gpd_quantile(p: f64, k: f64, sigma: f64) -> f64 {
    // Callers pass `p = (rank + ½) / tail_count`, strictly inside (0, 1), so the
    // survival is strictly inside (0, 1) and needs no floor before its log.
    let survival = 1.0 - p;
    // `σ (S^{-k} − 1) / k = −σ ln S · (eˣ − 1) / x` with `x = −k ln S`: `expm1`
    // carries `eˣ − 1` without cancellation at every `k`, and `x = 0` (including a
    // `k` whose product with `ln S` underflows) is the exponential limit `−σ ln S`.
    let log_survival = survival.ln();
    let x = -k * log_survival;
    let exprel = if x == 0.0 { 1.0 } else { x.exp_m1() / x };
    -sigma * log_survival * exprel
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpd_sample(u: f64, k: f64, sigma: f64) -> f64 {
        if k.abs() < 1e-12 {
            -sigma * (1.0 - u).ln()
        } else {
            sigma * ((1.0 - u).powf(-k) - 1.0) / k
        }
    }

    #[test]
    fn psis_k_hat_recovers_known_generalized_pareto_tail() {
        let k_true = 0.35_f64;
        let sigma = 1.7_f64;
        let mut xs = Vec::new();
        for i in 1..=10_000 {
            let u = (i as f64 - 0.5) / 10_000.0;
            xs.push(gpd_sample(u, k_true, sigma));
        }
        let (k_hat, sigma_hat) = fit_gpd_moments(&xs).expect("GPD fit should succeed");
        assert!(
            (k_hat - k_true).abs() < 0.03,
            "k_hat={k_hat}, k_true={k_true}"
        );
        assert!(
            (sigma_hat - sigma).abs() < 0.08,
            "sigma_hat={sigma_hat}, sigma={sigma}"
        );
    }

    /// The shape is drawn towards 0.5 at the end. The scale once came from the shape after that,
    /// which is positive here, and was negative. Such a tail, which ends, had no fit (#1655).
    #[test]
    fn a_tail_that_ends_is_fitted_1655() {
        let tail: Vec<f64> =
            (0..20).map(|i| gpd_sample((f64::from(i) + 0.5) / 20.0, -0.2, 0.5)).collect();
        let (shape, scale) = fit_gpd_moments(&tail).expect("a fit");
        assert!(shape.is_finite() && shape < 0.5, "the shape {shape}");
        assert!(scale.is_finite() && scale > 0.0, "the scale {scale}");
        // Of 400 weights 20 are the tail.
        let mut weights = vec![1.0; 380];
        weights.extend(tail.iter().map(|excess| 1.0 + excess));
        let found = pareto_smooth_weights(&weights).expect("a fit").shape;
        assert!(matches!(found, WeightTailShape::Pareto(shape) if shape < 0.5), "{found:?}");
    }

    #[test]
    fn pareto_smoothing_preserves_nontail_and_reports_heavy_tail() {
        // A flat block of baseline weights plus a genuine GPD(k=0.7) tail. The
        // tail is heavy enough to sit in the infinite-variance regime, so a
        // consistent estimator must report `k_hat > 0.5` for it.
        let mut w = vec![1.0; 200];
        for i in 1..=120 {
            let u = (i as f64 - 0.5) / 120.0;
            w.push(1.0 + gpd_sample(u, 0.7, 0.5));
        }
        let out = pareto_smooth_weights(&w).expect("PSIS should fit a positive tail");
        assert_eq!(out.smoothed[0], 1.0);
        let WeightTailShape::Pareto(k_hat) = out.shape else {
            panic!("a genuine GPD tail must be fitted, got {:?}", out.shape);
        };
        assert!(
            k_hat > 0.5,
            "genuine GPD(k=0.7) tail should be flagged as heavy (infinite variance); got k_hat={k_hat}"
        );
    }

    /// #3202: an exact proposal makes every weight the same number. Its tail
    /// excesses are all zero, which is no tail rather than too few to fit, so
    /// the weights come back unchanged with the typed flat shape. A plateau at
    /// the top over weights that vary below it is flat in the same sense: the
    /// tail is what the shape describes.
    #[test]
    fn flat_tail_is_reported_as_flat_with_the_weights_unchanged_3202() {
        for n in [10usize, 64, 1000] {
            let w = vec![0.75; n];
            let out = pareto_smooth_weights(&w).expect("constant weights have a flat tail");
            assert_eq!(out.shape, WeightTailShape::Flat, "n = {n}");
            assert_eq!(out.smoothed, w, "n = {n}");
            assert_eq!(out.tail_count, tail_count(n));
        }
        let mut plateau: Vec<f64> = (0..64).map(|i| 0.01 * (i + 1) as f64).collect();
        let tail = tail_count(64);
        for v in &mut plateau[64 - tail - 1..] {
            *v = 1.0;
        }
        let out = pareto_smooth_weights(&plateau).expect("a flat top is a flat tail");
        assert_eq!(out.shape, WeightTailShape::Flat);
        assert_eq!(out.smoothed, plateau);
    }

    /// Regression for #585 from the *shape-recovery* angle: the moment estimator
    /// `k = ½(1 − μ²/Var)` is structurally `≤ 0.5`, so heavy tails collapsed
    /// onto an indistinguishable ~0.5. The Zhang–Stephens estimator must instead
    /// recover the true shape across the dangerous range — and the fitted shapes
    /// must stay *strictly ordered*, since a diagnostic that cannot separate
    /// `k=0.7` from `k=1.0` is useless.
    #[test]
    fn psis_k_hat_tracks_and_orders_heavy_tails() {
        let recover = |k_true: f64| -> f64 {
            let xs: Vec<f64> = (1..=100_000)
                .map(|i| gpd_sample((i as f64 - 0.5) / 100_000.0, k_true, 1.0))
                .collect();
            fit_gpd_moments(&xs).expect("GPD fit should succeed").0
        };
        let mut last = f64::NEG_INFINITY;
        for &k_true in &[0.5_f64, 0.7, 0.85, 1.0, 1.2] {
            let k_hat = recover(k_true);
            assert!(
                (k_hat - k_true).abs() < 0.05,
                "k_true={k_true}: fitted k_hat={k_hat} not within 0.05"
            );
            assert!(
                k_hat > last,
                "k_hat must increase with the true shape: {k_hat} !> {last}"
            );
            last = k_hat;
        }
    }

    /// The estimator must degrade gracefully: too few positive excesses and
    /// fully degenerate (all-equal) inputs return `None` rather than NaN/`0.5`.
    #[test]
    fn psis_gpd_fit_handles_degenerate_inputs() {
        assert!(
            fit_gpd_moments(&[1.0, 2.0, 3.0]).is_none(),
            "fewer than MIN_TAIL_COUNT"
        );
        assert!(
            fit_gpd_moments(&[0.0, -1.0, f64::NAN, 0.0]).is_none(),
            "no positive finite excesses"
        );
        // All-equal positive excesses are degenerate (x_max == x_star). The fit
        // must not panic or emit NaN, and — most importantly — must never report
        // a spuriously *heavy* tail; a near-constant block is the lightest tail
        // there is, so any returned shape must sit well below the 0.5 gate.
        if let Some((k_hat, sigma_hat)) = fit_gpd_moments(&[2.0; 50]) {
            assert!(k_hat.is_finite() && sigma_hat.is_finite() && sigma_hat > 0.0);
            assert!(
                k_hat < 0.5,
                "degenerate equal excesses must not be flagged heavy; got k_hat={k_hat}"
            );
        }
    }

    #[test]
    fn psis_profile_shape_rejects_inadmissible_candidates() {
        let x = [0.25, 1.0, 2.0];
        assert!(
            profile_shape(0.49, &x).is_some(),
            "b below 1/x_max is admissible for all excesses"
        );
        assert!(
            profile_shape(0.5, &x).is_none(),
            "b at 1/x_max puts the largest excess on the log boundary"
        );
        assert!(
            profile_shape(0.75, &x).is_none(),
            "b above 1/x_max makes at least one log argument negative"
        );
    }

    /// The publicly exposed tail rule IS the rule the smoother applies — a
    /// consumer sizing its draw budget from [`tail_count`] must get the same
    /// tail sample the fit actually used, or every resolution it derives from
    /// it is about a different estimator than the one that ran.
    #[test]
    fn psis_public_tail_count_matches_the_fitted_tail() {
        for n in [10usize, 25, 64, 100, 512, 1000, 4096] {
            let w: Vec<f64> = (0..n).map(|i| 1.0 + (i as f64) / (n as f64)).collect();
            let res = pareto_smooth_weights(&w).expect("smoothing a bounded positive weight vector");
            assert_eq!(
                res.tail_count,
                tail_count(n),
                "public tail_count({n}) must equal the tail the fit used"
            );
        }
    }

    /// #2946 T2: the resolution the rho-posterior module documents for its
    /// adequacy grade is this function's value at the `0.7` cutoff: `≈ 0.27` at
    /// the default `M = 64` (tail `8`) and `≈ 0.25` at `M = 512` (tail `23`).
    /// The error is the asymptotic `(1+k)/√n` scaled by the shrinkage
    /// `n/(n + P)`, so it vanishes as the tail grows.
    #[test]
    fn shape_standard_error_matches_the_documented_resolution_2946() {
        let at_64 = shape_standard_error(tail_count(64), 0.7);
        let at_512 = shape_standard_error(tail_count(512), 0.7);
        assert_eq!((tail_count(64), tail_count(512)), (8, 23));
        assert!((at_64 - 0.27).abs() < 0.005, "M = 64: {at_64}");
        assert!((at_512 - 0.25).abs() < 0.005, "M = 512: {at_512}");
        for n in [8usize, 23, 100, 10_000] {
            let unshrunk = (1.0 + 0.7) / (n as f64).sqrt();
            let shrink = n as f64 / (n as f64 + SHAPE_PRIOR_PSEUDO_OBSERVATIONS);
            let se = shape_standard_error(n, 0.7);
            // The two routes round at most nine times in all, each by at most
            // eps/2 relative.
            assert!((se - unshrunk * shrink).abs() <= 4.5 * f64::EPSILON * se, "n = {n}: {se}");
        }
        assert!(shape_standard_error(1_000_000, 0.7) < 0.002);
    }

    /// The reliable draw count inverts `k < 1 − 1/log₁₀ S`: at the returned `S`
    /// the paper's threshold reaches `k`, and one draw fewer leaves it below.
    #[test]
    fn reliable_sample_size_inverts_the_sample_size_threshold() {
        assert_eq!(reliable_sample_size(-0.3), Some(10));
        assert_eq!(reliable_sample_size(0.0), Some(10));
        assert_eq!(reliable_sample_size(0.5), Some(100));
        assert_eq!(reliable_sample_size(0.7), Some(2155));
        assert_eq!(reliable_sample_size(1.0), None);
        assert_eq!(reliable_sample_size(f64::NAN), None);
        let threshold = |s: usize| 1.0 - 1.0 / (s as f64).log10();
        for k in [0.1, 0.3, 0.55, 0.62, 0.69] {
            let s = reliable_sample_size(k).expect("k < 1");
            assert!(threshold(s) >= k && threshold(s - 1) < k, "k = {k}: S = {s}");
        }
    }
}
