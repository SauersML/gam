//! One row of a model for the logarithm `η(t)` of a cumulative hazard, with the loss
//!
//! ```text
//! w·[exp(η₁) − exp(η₀) − δ·(η₁ + ln s)],
//! ```
//!
//! where `η₁` is `η` at the end of the row, `η₀` at a late entry, `s = η′` at the end, and `δ`
//! is one where the row ends in the event. The loss is a sum of one function of each of the
//! three, so no derivative mixes two of them.

use crate::gamlss::channel_rows::RowLoss;

/// The places of `η₁`, `η₀` and `s` among the primaries of a row.
pub(crate) const EXIT: usize = 0;
pub(crate) const ENTRY: usize = 1;
pub(crate) const SLOPE: usize = 2;

/// The four numbers that every derivative of the row is made of. A part that the row does not have
/// is zero, and so is a row without weight.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct HazardRow {
    /// `w·exp(η₁)`.
    pub(crate) exit: f64,
    /// `w·exp(η₀)`.
    pub(crate) entry: f64,
    /// `w·δ`.
    pub(crate) event: f64,
    /// `1/s` in a row with an event, and zero where `ln s` is held constant.
    pub(crate) per_slope: f64,
}

impl HazardRow {
    /// The first derivative of `−w·δ·ln s`.
    pub(crate) fn slope_score(&self) -> f64 {
        -self.event * self.per_slope
    }
}

impl RowLoss<3> for HazardRow {
    fn gradient(&self) -> Result<[f64; 3], String> {
        Ok([self.exit - self.event, -self.entry, self.slope_score()])
    }

    /// `exp` is its own derivative, and the derivative after the `k`th of `ln s` is `−k/s` times it.
    fn curvature(&self, along: &[&[f64; 3]]) -> Result<[[f64; 3]; 3], String> {
        let slope = (1..along.len() + 2)
            .fold(self.slope_score(), |derivative, k| -(k as f64) * self.per_slope * derivative);
        let mut curvature = [[0.0; 3]; 3];
        for (a, derivative) in [self.exit, -self.entry, slope].into_iter().enumerate() {
            curvature[a][a] = along.iter().fold(derivative, |product, step| product * step[a]);
        }
        Ok(curvature)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gamlss::channel_rows::dot;

    /// The fourth derivative `6w/s⁴` of `−w·ln s` is a number in both rows, and `s⁻⁴` alone is not.
    #[test]
    fn a_light_row_with_a_small_slope_keeps_its_fourth_derivative_932() {
        let ones = [1.0; 3];
        for (event, slope, fourth) in
            [(1.0e-200, 1.0e-100, 6.0e200), (1.0e200, 1.0e100, 6.0e-200)]
        {
            let row = HazardRow { event, per_slope: 1.0 / slope, ..HazardRow::default() };
            let computed = row.curvature(&[&ones, &ones]).expect("a curvature")[SLOPE][SLOPE];
            assert!((computed / fourth - 1.0).abs() <= 2e-12, "{computed:e}, not {fourth:e}");
        }
    }

    /// Every order is the slope of the one below it, from the loss to the fifth derivative, in rows
    /// with and without a late entry and an event.
    #[test]
    fn every_derivative_is_the_slope_of_the_one_below_932() {
        const STEP: f64 = 1e-4;
        const WEIGHT: f64 = 1.4;
        let primaries = [[0.4, -0.3, 1.3], [1.9, 1.4, 0.55], [-1.7, -2.3, 0.95], [1.2, 0.1, 2.6]];
        let (u, v, w) = ([0.7, -0.5, 0.6], [-0.2, 0.8, -0.4], [0.3, 0.9, 0.5]);
        let below: [&[&[f64; 3]]; 3] = [&[], &[&u], &[&u, &v]];
        let above: [&[&[f64; 3]]; 3] = [&[&w], &[&u, &w], &[&u, &v, &w]];
        let kinds = [(false, false), (false, true), (true, false), (true, true)];
        for (point, (late, event)) in
            primaries.into_iter().flat_map(|point| kinds.map(|kind| (point, kind)))
        {
            let (before, ends) = (f64::from(late), f64::from(event));
            let at = |t: f64| {
                let [exit, entry, slope]: [f64; 3] = std::array::from_fn(|a| point[a] + t * w[a]);
                let row = HazardRow {
                    exit: WEIGHT * exit.exp(),
                    entry: WEIGHT * before * entry.exp(),
                    event: WEIGHT * ends,
                    per_slope: ends / slope,
                };
                (WEIGHT * (exit.exp() - before * entry.exp() - ends * (exit + slope.ln())), row)
            };
            let orders = |t: f64| {
                let (loss, row) = at(t);
                let mut numbers = vec![loss];
                numbers.extend(row.gradient().expect("a gradient"));
                for along in below {
                    let curvature = row.curvature(along).expect("a curvature");
                    numbers.extend(curvature.into_iter().flatten());
                }
                numbers
            };
            let row = at(0.0).1;
            let mut slopes = vec![dot(&row.gradient().expect("a gradient"), &w)];
            slopes.extend(
                row.curvature(&[]).expect("a curvature").iter().map(|line| dot(line, &w)),
            );
            for along in above {
                let curvature = row.curvature(along).expect("a curvature");
                slopes.extend(curvature.into_iter().flatten());
            }
            let differences = orders(STEP).into_iter().zip(orders(-STEP));
            for (place, ((after, before), slope)) in differences.zip(slopes).enumerate() {
                let difference = (after - before) / (2.0 * STEP);
                assert!(
                    (difference - slope).abs() <= 1e-5 * (1.0 + slope.abs()),
                    "number {place} at {point:?}, late {late}, event {event}: \
                     {slope}, not {difference}"
                );
            }
        }
    }
}
