//! How well Markov chains have mixed: split R-hat, and the effective sample size of
//! a coordinate's mean (Gelman et al., Bayesian Data Analysis, 3rd ed., §11.4–11.5).

use gam_linalg::roundoff::accumulation_growth;
use ndarray::{Array1, Array2, ArrayView3, s};

/// The largest split R-hat and the smallest effective sample size over the
/// coordinates of `chains` (chain, draw, coordinate).
pub(crate) fn worst_rhat_and_ess(chains: ArrayView3<'_, f64>) -> (f64, f64) {
    split_rhat_and_ess(chains)
        .into_iter()
        .reduce(|(rhat, ess), (r, e)| (rhat.max(r), ess.min(e)))
        .unwrap_or((1.0, f64::INFINITY))
}

/// Split R-hat and effective sample size of each coordinate of `chains`.
///
/// Both read every chain as two halves, so a drift within one chain counts as
/// disagreement. The autocorrelations are summed in pairs up to the first pair that
/// is not positive, each pair held at or below the one before it (Geyer 1992), so
/// only the lags the chains are correlated over are computed. The autocorrelation
/// time is at least one: the size never exceeds the number of draws.
///
/// Fewer than four draws leave a half without a variance, and both are NaN. Draws
/// that are not finite have not mixed.
pub(crate) fn split_rhat_and_ess(chains: ArrayView3<'_, f64>) -> Vec<(f64, f64)> {
    let (count, draws, coordinates) = chains.dim();
    let (halves, n) = (2 * count, draws / 2);
    if count == 0 || n < 2 {
        return vec![(f64::NAN, f64::NAN); coordinates];
    }
    let total = (halves * n) as f64;
    let freedom = (halves * (n - 1)) as f64;
    let mut deviations = Array2::<f64>::zeros((halves, n));
    let mut means = Array1::<f64>::zeros(halves);
    (0..coordinates)
        .map(|coordinate| {
            let mut magnitude = 0.0_f64;
            for (half, mut row) in deviations.outer_iter_mut().enumerate() {
                let start = half % 2 * n;
                row.assign(&chains.slice(s![half / 2, start..start + n, coordinate]));
                magnitude = row.iter().fold(magnitude, |most, x| most.max(x.abs()));
                means[half] = row.sum() / n as f64;
                row -= means[half];
            }
            let covariance = |lag: usize| {
                let products = deviations
                    .outer_iter()
                    .map(|row| row.slice(s![lag..]).dot(&row.slice(s![..n - lag])));
                products.sum::<f64>() / freedom
            };
            let within = covariance(0);
            let center = means.sum() / halves as f64;
            let between = means.iter().map(|mean| (mean - center).powi(2)).sum::<f64>()
                / (halves - 1) as f64;
            let variance = within * (n - 1) as f64 / n as f64 + between;
            if !variance.is_finite() {
                return (f64::INFINITY, 1.0);
            }
            // A spread inside the rounding of the mean it is taken from is arithmetic.
            // Halves that are constant to that precision are one point when their means
            // agree, and have not mixed when they do not.
            let rhat = if within.sqrt() > accumulation_growth(n + 1) * magnitude {
                (variance / within).sqrt()
            } else if between.sqrt() > accumulation_growth(n + halves + 1) * magnitude {
                f64::INFINITY
            } else {
                return (1.0, total);
            };
            let correlation = |lag: usize| 1.0 - (within - covariance(lag)) / variance;
            let (mut pairs, mut least) = (0.0, f64::INFINITY);
            for lag in (0..n - 1).step_by(2) {
                let pair = correlation(lag) + correlation(lag + 1);
                if pair <= 0.0 {
                    break;
                }
                least = pair.min(least);
                pairs += least;
            }
            (rhat, total / (2.0 * pairs - 1.0).max(1.0))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::truncated_gaussian::standard_normal;
    use ndarray::Array3;
    use rand::{SeedableRng, rngs::StdRng};

    /// An autoregression with coefficient `ρ` has autocorrelation time
    /// `(1 + ρ)/(1 − ρ)`. The estimate's own spread here is about 2%.
    #[test]
    fn the_size_of_an_autoregression_is_its_closed_form() {
        let mut rng = StdRng::seed_from_u64(11);
        for rho in [0.0_f64, 0.5, 0.8] {
            let mut chains = Array3::<f64>::zeros((2, 200_000, 1));
            for mut chain in chains.outer_iter_mut() {
                let mut state = standard_normal(&mut rng);
                for value in chain.iter_mut() {
                    state = rho * state + (1.0 - rho * rho).sqrt() * standard_normal(&mut rng);
                    *value = state;
                }
            }
            let (rhat, ess) = worst_rhat_and_ess(chains.view());
            let want = 400_000.0 * (1.0 - rho) / (1.0 + rho);
            assert!((ess / want - 1.0).abs() < 0.1, "ρ = {rho}: {ess} against {want}");
            assert!((rhat - 1.0).abs() < 1.0e-3, "ρ = {rho}: R-hat {rhat}");
        }
    }

    /// Two halves `0, 1, 2, 3`: within `5/3`, between zero, so R-hat is `√(3/4)`. The
    /// first pair of autocorrelations is `1 + 0` and the second is negative.
    #[test]
    fn a_short_chain_matches_the_hand_calculation() {
        let chain = Array3::from_shape_fn((1, 8, 1), |(_, draw, _)| (draw % 4) as f64);
        let (rhat, ess) = worst_rhat_and_ess(chain.view());
        assert!((rhat - 0.75_f64.sqrt()).abs() < 1.0e-14, "{rhat}");
        assert!((ess - 8.0).abs() < 1.0e-13, "{ess}");
    }

    /// Split R-hat is a ratio of spreads, so rescaling a coordinate must not move
    /// it. A power-of-two scale keeps every sum, quotient, square and root exact,
    /// so the verdict at `2⁻²⁰` must equal the unit-scale one bit for bit.
    #[test]
    fn split_rhat_is_invariant_to_the_coordinate_scale() {
        let draws = [
            [0.10, -0.20, 0.05, 0.15, -0.10, 0.20, -0.05, 0.00],
            [3.10, 2.80, 3.05, 3.15, 2.90, 3.20, 2.95, 3.00],
        ];
        let unit = Array3::from_shape_fn((2, 8, 1), |(c, t, _)| draws[c][t]);
        let scaled = unit.mapv(|v| v * 2.0_f64.powi(-20));
        let (rhat, _) = worst_rhat_and_ess(unit.view());
        assert!(rhat > 1.0, "the fixture's chains must disagree, got R-hat {rhat}");
        assert_eq!(worst_rhat_and_ess(scaled.view()).0.to_bits(), rhat.to_bits());
    }

    /// Constants that agree are one point. Constants that disagree are chains that
    /// never moved, and are not worth their number of draws.
    #[test]
    fn constant_chains_are_read_by_their_means() {
        let agree = Array3::from_elem((2, 8, 1), 0.1);
        assert_eq!(worst_rhat_and_ess(agree.view()), (1.0, 16.0));
        let stuck = Array3::from_shape_fn((2, 8, 1), |(c, _, _)| 0.1 + c as f64);
        let (rhat, ess) = worst_rhat_and_ess(stuck.view());
        assert_eq!(rhat, f64::INFINITY);
        assert!(ess < 4.0, "{ess}");
    }

    #[test]
    fn draws_that_cannot_be_diagnosed_do_not_read_as_mixed() {
        let short = Array3::<f64>::zeros((2, 3, 1));
        let (rhat, ess) = worst_rhat_and_ess(short.view());
        assert!(rhat.is_nan() && ess.is_nan());
        let mut broken = Array3::from_shape_fn((2, 8, 1), |(_, t, _)| t as f64);
        broken[[1, 5, 0]] = f64::NAN;
        assert_eq!(worst_rhat_and_ess(broken.view()), (f64::INFINITY, 1.0));
    }
}
