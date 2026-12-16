//! Where the learned link of `flexible(base)` falls.
//!
//! The fitted link of the index `u` is `L(u) + B(u)w`. The warp `B(u)w` only rises, but the fit
//! moves its straight part into the coefficients of `L`, and what is left there can slope down. So
//! the link falls wherever the warp is flatter than `L` is steep. Solving for the index and the
//! warp together removes the cause, and this file with it.

use super::*;
use crate::wiggle::monotone_wiggle_basis_with_derivative_order;

/// What the user of a fit with a falling link is told, within its rows and beyond them.
///
/// With several covariates `L` is not a function of `u` alone. Its slope is then the
/// least-squares one over the rows, and the link falls on average. The slope along a single
/// covariate says less: it divides by that covariate's share of the index, which is noise where
/// the covariate has no effect.
pub(super) fn falling_link_notes(
    fit: &StandardFitResult,
    weights: ArrayView1<'_, f64>,
) -> Vec<String> {
    let (Some(knots), Some(degree), Some(shift)) = (
        &fit.wiggle_knots,
        fit.wiggle_degree,
        &fit.wiggle_saved_index_shift,
    ) else {
        return Vec::new();
    };
    let [mean, warp] = fit.fit.block_states.as_slice() else {
        return vec![unchecked("the fit does not have a mean block and a warp block")];
    };
    let index = &mean.eta + &fit.design.design.dot(&Array1::from(shift.clone()));
    let low = index.iter().copied().fold(f64::INFINITY, f64::min);
    let high = index.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if low >= high {
        return Vec::new();
    }
    let centred = &index - weights.dot(&index) / weights.sum();
    let weighted = &centred * &weights;
    let slope = weighted.dot(&mean.eta) / weighted.dot(&centred);

    let falling = match falling_ranges(knots, degree, &warp.beta, slope) {
        Ok(falling) => falling,
        Err(error) => return vec![unchecked(&error)],
    };
    let between = |from: f64, to: f64| -> Vec<(f64, f64)> {
        let clipped = falling.iter().map(|range| (range.0.max(from), range.1.min(to)));
        clipped.filter(|range| range.0 < range.1).collect()
    };
    let within = between(low, high);
    let beyond = [between(f64::NEG_INFINITY, low), between(high, f64::INFINITY)].concat();
    let mut notes = Vec::new();
    if !within.is_empty() {
        let inside = |u: &&f64| within.iter().any(|range| range.0 <= **u && **u <= range.1);
        notes.push(format!(
            "learned link: the fitted link falls where the index is {}, and {} of the {} rows \
             lie there. The index is the linear predictor the link is applied to. A link should \
             only rise, but in that range this fit gives rows with a higher index a lower \
             probability on average.",
            in_words(&within),
            index.iter().filter(inside).count(),
            index.len(),
        ));
    }
    if !beyond.is_empty() {
        notes.push(format!(
            "learned link: beyond the rows of this fit, whose index goes from {low:.3} to \
             {high:.3}, the fitted link falls where the index is {}. Predictions for new rows \
             out there go the wrong way as their index grows.",
            in_words(&beyond),
        ));
    }
    notes
}

/// This check only informs, so it never ends a fit.
fn unchecked(reason: &str) -> String {
    format!("learned link: it could not be checked whether the fitted link falls ({reason}).")
}

fn in_words(ranges: &[(f64, f64)]) -> String {
    let words = ranges.iter().map(|&(from, to)| {
        if from == f64::NEG_INFINITY {
            format!("below {to:.3}")
        } else if to == f64::INFINITY {
            format!("above {from:.3}")
        } else {
            format!("between {from:.3} and {to:.3}")
        }
    });
    words.collect::<Vec<_>>().join(" or ")
}

/// Every range of `u` where `outer_slope + B'(u)w` is negative, in rising order.
///
/// Between two knots the slope is a polynomial, and past the last knots it is `outer_slope`.
fn falling_ranges(
    knots: &Array1<f64>,
    degree: usize,
    warp: &Array1<f64>,
    outer_slope: f64,
) -> Result<Vec<(f64, f64)>, String> {
    let mut breaks = vec![f64::NEG_INFINITY];
    breaks.extend(knots);
    breaks.push(f64::INFINITY);
    breaks.dedup();
    let spans = &breaks[1..breaks.len() - 1];
    let middles: Array1<f64> = spans.windows(2).map(|ends| 0.5 * (ends[0] + ends[1])).collect();
    // The Taylor coefficients of the warp's slope around every middle.
    let mut taylor = Vec::with_capacity(degree);
    let mut factorial = 1.0;
    for order in 1..=degree {
        factorial *= (order - 1).max(1) as f64;
        let basis =
            monotone_wiggle_basis_with_derivative_order(middles.view(), knots, degree, order)?;
        taylor.push(basis.dot(warp) / factorial);
    }

    let mut pieces = Vec::new();
    for (span, ends) in breaks.windows(2).enumerate() {
        if ends[0].is_infinite() || ends[1].is_infinite() {
            pieces.push((ends[0], ends[1], outer_slope));
            continue;
        }
        let middle = middles[span - 1];
        let mut slope: Vec<f64> = taylor.iter().map(|order| order[span - 1]).collect();
        slope[0] += outer_slope;
        let roots = sign_changes(&slope, ends[0] - middle, ends[1] - middle);
        let mut cuts = vec![ends[0]];
        cuts.extend(roots.iter().map(|root| middle + root));
        cuts.push(ends[1]);
        pieces.extend(cuts.windows(2).map(|cut| {
            let inner = 0.5 * (cut[0] + cut[1]) - middle;
            (cut[0], cut[1], polynomial(&slope, inner))
        }));
    }
    let mut ranges: Vec<(f64, f64)> = Vec::new();
    for (from, to, _) in pieces.into_iter().filter(|piece| piece.2 < 0.0) {
        match ranges.last_mut() {
            Some(last) if last.1 == from => last.1 = to,
            _ => ranges.push((from, to)),
        }
    }
    Ok(ranges)
}

fn polynomial(coefficients: &[f64], x: f64) -> f64 {
    coefficients.iter().rev().fold(0.0, |sum, &c| sum * x + c)
}

/// Every point between `low` and `high` where a polynomial changes its sign.
///
/// It is monotone between two neighbouring sign changes of its derivative, so it has at most one
/// of its own there. Halving finds that one down to two adjacent numbers.
fn sign_changes(coefficients: &[f64], low: f64, high: f64) -> Vec<f64> {
    if coefficients.len() < 2 {
        return Vec::new();
    }
    let numbered = coefficients.iter().enumerate().skip(1);
    let derivative: Vec<f64> = numbered.map(|(power, c)| power as f64 * c).collect();
    let mut ends = vec![low];
    ends.extend(sign_changes(&derivative, low, high));
    ends.push(high);
    let negative = |x: f64| polynomial(coefficients, x) < 0.0;
    let changes = ends.windows(2).filter(|pair| negative(pair[0]) != negative(pair[1]));
    changes
        .map(|pair| {
            let (mut from, mut to) = (pair[0], pair[1]);
            let before = negative(from);
            loop {
                let middle = 0.5 * (from + to);
                if middle <= from || middle >= to {
                    return to;
                }
                if negative(middle) == before {
                    from = middle;
                } else {
                    to = middle;
                }
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probability::normal_cdf;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    #[test]
    fn sign_changes_of_a_polynomial_are_exact() {
        // (x + 1)(x - 0.5)(x - 2), and a parabola that touches zero without crossing it.
        let roots = sign_changes(&[1.0, -1.5, -1.5, 1.0], -3.0, 3.0);
        assert_eq!(roots.len(), 3, "{roots:?}");
        for (root, truth) in roots.iter().zip([-1.0, 0.5, 2.0]) {
            assert!((root - truth).abs() < 1e-14, "{root} for {truth}");
        }
        assert!(sign_changes(&[1.0, -2.0, 1.0], -3.0, 3.0).is_empty());
    }

    /// The ranges against the sign of the slope itself, on points far denser than the knots.
    #[test]
    fn the_link_falls_exactly_where_its_slope_is_negative() {
        for (degree, warp, outer_slope, expected) in [
            (3, [0.9, 0.0, 0.0, 0.0, 0.0, 0.7, 0.4], -0.2, 3),
            (4, [0.0, 0.8, 0.0, 0.0, 0.0, 0.9, 0.0], -0.1, 3),
            (3, [0.4, 0.2, 0.0, 0.0, 0.3, 0.0, 0.1], 0.6, 0),
        ] {
            let knots = gam_terms::basis::monotone_warp_knots(-2.0, 2.0, degree, 7 - degree)
                .expect("knots");
            let warp = Array1::from(warp.to_vec());
            let ranges = falling_ranges(&knots, degree, &warp, outer_slope).expect("ranges");
            assert_eq!(ranges.len(), expected, "{ranges:?}");
            let points = Array1::linspace(-9.0, 9.0, 20_011);
            let basis =
                monotone_wiggle_basis_with_derivative_order(points.view(), &knots, degree, 1)
                    .expect("slopes");
            for (&u, slope) in points.iter().zip(basis.dot(&warp) + outer_slope) {
                let falls = ranges.iter().any(|range| range.0 < u && u < range.1);
                assert_eq!(falls, slope < 0.0, "at {u}: slope {slope}, {ranges:?}");
            }
        }
    }

    /// 500 rows whose true link is steeper in the middle than the probit it is fitted with.
    fn sample(seed: u64) -> Dataset {
        let mut rng = StdRng::seed_from_u64(seed);
        let records = (0..500)
            .map(|_| {
                let x = -1.5 + 3.0 * rng.random::<f64>();
                let index = 0.2 + x;
                let eta = index + 0.8 * (1.5 * index).tanh();
                let y = usize::from(rng.random::<f64>() < normal_cdf(eta));
                vec![y.to_string(), x.to_string()].into()
            })
            .collect();
        let headers = ["y", "x"].map(String::from).to_vec();
        gam_data::encode_recordswith_inferred_schema(headers, records).expect("encode sample")
    }

    /// With one covariate the link is a function of the index alone, so its fall can be read off
    /// neighbouring rows. These fits fall beyond their rows at most, so each is read a second time
    /// with a straight part that falls by one more for every unit of the index.
    #[test]
    fn a_fit_says_where_its_link_falls() {
        let config = FitConfig {
            family: Some("binomial".to_string()),
            ..FitConfig::default()
        };
        for seed in 0..4 {
            let formula = "y ~ x + link(type=flexible(probit))";
            let outcome = fit_from_formula_with_notes(formula, &sample(seed), &config).expect("fit");
            let FitResult::Standard(mut fit) = outcome.result else {
                panic!("a binomial fit with one predictor is a standard fit");
            };
            let mut told = outcome.inference_notes.advisories;
            told.retain(|note| note.starts_with("learned link:"));
            for tilt in [0.0, 1.0] {
                // What leaves the coefficients goes into the shift, so the index stays.
                let mean = &mut fit.fit.block_states[0];
                let shift = Array1::from(fit.wiggle_saved_index_shift.clone().expect("index shift"));
                let index = &mean.eta + &fit.design.design.dot(&shift);
                let whole = &mean.beta + &shift;
                mean.eta.scaled_add(-tilt, &index);
                mean.beta.scaled_add(-tilt, &whole);
                fit.wiggle_saved_index_shift = Some((shift + whole * tilt).to_vec());

                let basis = monotone_wiggle_basis_with_derivative_order(
                    index.view(),
                    fit.wiggle_knots.as_ref().expect("knots"),
                    fit.wiggle_degree.expect("degree"),
                    0,
                )
                .expect("warp");
                let link = &fit.fit.block_states[0].eta + &basis.dot(&fit.fit.block_states[1].beta);
                let mut order: Vec<usize> = (0..index.len()).collect();
                order.sort_by(|&a, &b| index[a].total_cmp(&index[b]));
                let falls = order.windows(2).any(|pair| link[pair[1]] < link[pair[0]] - 1e-9);

                let notes = falling_link_notes(&fit, Array1::ones(index.len()).view());
                let said = |part: &str| notes.iter().any(|note| note.contains(part));
                assert!(said("rows lie there") || !falls, "seed {seed}: falls unsaid, {notes:?}");
                if tilt == 0.0 {
                    assert_eq!(notes, told, "seed {seed}: the fit's own notes");
                } else {
                    assert!(falls && said("beyond the rows"), "seed {seed}: {notes:?}");
                }
            }
        }
    }
}
