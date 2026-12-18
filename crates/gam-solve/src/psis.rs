//! How heavy the upper tail of a vector of importance weights is.
//!
//! A generalized Pareto distribution is fitted to the largest weights, by the profile estimator of
//! Zhang and Stephens (2009) that `loo` and ArviZ use. Its shape `k` is near zero for a light
//! tail, and above 0.5 the fitted tail has no finite variance. The estimator is consistent for
//! every `k`. The method of moments, `k = ½(1 − μ²/Var)`, stays below 0.5 for every sample and
//! can't say that a tail is heavy (#585).

/// The shape of the upper tail of a vector of weights (#3202).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WeightTailShape {
    /// The fitted generalized Pareto shape `k̂`.
    Pareto(f64),
    /// Every weight in the tail equals the largest one below it, bit for bit. That is no tail,
    /// not one of the shape `−∞`.
    Flat,
}

/// The upper tail of a vector of weights.
#[derive(Debug, Clone, Copy)]
pub struct WeightTail {
    pub shape: WeightTailShape,
    /// How many of the weights form it.
    pub count: usize,
}

/// The fewest values a generalized Pareto distribution is fitted to.
const MIN_TAIL_COUNT: usize = 5;

/// The upper tail of `weights`: the `⌈√n⌉` largest, at least [`MIN_TAIL_COUNT`]. `None` where
/// there are fewer than twice that many weights, where one is negative or not finite, and where
/// the tail has too few values above the rest for a fit.
pub fn weight_tail(weights: &[f64]) -> Option<WeightTail> {
    let n = weights.len();
    if n < MIN_TAIL_COUNT * 2 || weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return None;
    }
    let mut sorted = weights.to_vec();
    sorted.sort_by(f64::total_cmp);
    let count = ((n as f64).sqrt().ceil() as usize).max(MIN_TAIL_COUNT);
    let (rest, tail) = sorted.split_at(n - count);
    let threshold = rest[rest.len() - 1];
    if tail[count - 1] == threshold {
        return Some(WeightTail { shape: WeightTailShape::Flat, count });
    }
    let excesses: Vec<f64> = tail.iter().map(|w| w - threshold).collect();
    let (shape, _) = fit_generalized_pareto(&excesses)?;
    Some(WeightTail { shape: WeightTailShape::Pareto(shape), count })
}

/// The shape `k` and the scale `σ` of the generalized Pareto distribution
/// `1 − (1 + k·x/σ)^(−1/k)` of positive `excesses`, by the estimator of Zhang and Stephens (2009).
///
/// With `b = −k/σ` the shape has the closed form `k(b) = mean_i log(1 − b·xᵢ)` for a fixed `b`, and
/// the profile log-likelihood is `n·(log(−b/k(b)) − k(b) − 1)`. `b` is its average over a diffuse
/// grid about `1/x_max`, the end of the admissible range, weighted by the likelihood. In small
/// samples that is much more stable than the maximum. The shape at that `b` is then drawn towards
/// 0.5 by a prior worth ten observations.
///
/// `None` for fewer than [`MIN_TAIL_COUNT`] positive finite values, or where no `b` of the grid has
/// a finite likelihood.
fn fit_generalized_pareto(excesses: &[f64]) -> Option<(f64, f64)> {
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

    // The spread of the grid, and the observations the prior on the shape is worth.
    const PRIOR_BS: f64 = 3.0;
    const PRIOR_K: f64 = 10.0;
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
    // `k(b)` and `b` have opposite signs, so this is positive, also for a tail that ends. It comes
    // before the shape is drawn towards 0.5, which can change the sign of the shape (#1655).
    let sigma = -k_raw / b_post;
    let k = (nf * k_raw + PRIOR_K * 0.5) / (nf + PRIOR_K);
    if !(k.is_finite() && sigma.is_finite() && sigma > 0.0) {
        return None;
    }
    Some((k, sigma))
}

/// `k(b) = mean_i log(1 − b·xᵢ)`. `None` where one of the logarithms has no positive finite
/// argument.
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

#[cfg(test)]
mod tests {
    use super::*;

    /// `count` values at the quantiles of a generalized Pareto distribution.
    fn pareto(shape: f64, scale: f64, count: usize) -> Vec<f64> {
        let at = |i: usize| (i as f64 + 0.5) / count as f64;
        (0..count).map(|i| scale * ((1.0 - at(i)).powf(-shape) - 1.0) / shape).collect()
    }

    /// Also from 0.5 on, where the method of moments gave about 0.5 for every tail (#585).
    #[test]
    fn a_tail_has_the_shape_it_was_drawn_with_585() {
        let (shape, scale) = fit_generalized_pareto(&pareto(0.35, 1.7, 10_000)).expect("a fit");
        assert!((shape - 0.35).abs() < 0.03, "the shape {shape}");
        assert!((scale - 1.7).abs() < 0.08, "the scale {scale}");
        for truth in [0.5, 0.7, 0.85, 1.0, 1.2] {
            let (shape, _) = fit_generalized_pareto(&pareto(truth, 1.0, 100_000)).expect("a fit");
            assert!((shape - truth).abs() < 0.05, "the shape {shape} of {truth}");
        }
    }

    /// The shape is drawn towards 0.5 at the end. The scale once came from the shape after that,
    /// which is positive here, and was negative. Such a tail, which ends, had no fit (#1655).
    #[test]
    fn a_tail_that_ends_is_fitted_1655() {
        let tail = pareto(-0.2, 0.5, 20);
        let (shape, scale) = fit_generalized_pareto(&tail).expect("a fit");
        assert!(shape.is_finite() && shape < 0.5, "the shape {shape}");
        assert!(scale.is_finite() && scale > 0.0, "the scale {scale}");
    }

    /// Of 400 weights 20 are the tail, of 320 weights 18.
    #[test]
    fn the_largest_weights_are_the_tail() {
        for (shape, drawn, count) in [(-0.2, 20, 20), (0.7, 120, 18)] {
            let mut weights = vec![1.0; if drawn == 20 { 380 } else { 200 }];
            weights.extend(pareto(shape, 0.5, drawn).iter().map(|excess| 1.0 + excess));
            let tail = weight_tail(&weights).expect("a fit");
            assert_eq!(tail.count, count);
            let WeightTailShape::Pareto(found) = tail.shape else {
                panic!("the shape {shape} has a tail");
            };
            assert_eq!(found > 0.5, shape > 0.5, "the shape {found} of {shape}");
        }
    }

    /// An exact proposal makes every weight the same number, and a plateau above weights that vary
    /// is as flat: the shape is that of the tail (#3202).
    #[test]
    fn weights_that_are_equal_have_a_flat_tail_3202() {
        let mut plateau: Vec<f64> = (0..64).map(|i| 0.01 * (i + 1) as f64).collect();
        plateau[64 - 8 - 1..].fill(1.0);
        for (weights, count) in
            [(vec![0.75; 10], 5), (vec![0.75; 64], 8), (vec![0.75; 1000], 32), (plateau, 8)]
        {
            let tail = weight_tail(&weights).expect("a flat tail");
            assert_eq!((tail.shape, tail.count), (WeightTailShape::Flat, count));
        }
    }

    /// Too few values above zero have no fit, and equal ones, with the lightest tail there is,
    /// have none that is heavy.
    #[test]
    fn a_tail_without_a_spread_is_not_heavy() {
        assert!(fit_generalized_pareto(&[1.0, 2.0, 3.0]).is_none());
        assert!(fit_generalized_pareto(&[0.0, -1.0, f64::NAN, 0.0]).is_none());
        if let Some((shape, scale)) = fit_generalized_pareto(&[2.0; 50]) {
            assert!(shape < 0.5 && scale.is_finite() && scale > 0.0, "{shape}, {scale}");
        }
    }
}
