//! The transformation-normal model: `h(Y | x) ~ N(0, 1)` for a fitted monotone `h`.
//!
//! The input builder tabulates what a row's prediction needs, all functions of the covariates alone:
//! the plug-in mean `E[h⁻¹(Z | x; β̂)]` in the offset, its posterior-mean correction in
//! `auxiliary_scalar` (gam#1612), and in `auxiliary_matrix` the quantiles of a fresh response on a
//! ladder of levels. Under the posterior of the coefficients `h(t)` has the mean `ĥ(t)` and the
//! variance `s²(t)`. To the order of the Laplace approximation the quantile of a fresh response at
//! the latent level `z` is then `h⁻¹(z·√(1 + s²) | x)`.

use crate::input::{TRANSFORMATION_NORMAL_BAND_Z_MAX, TRANSFORMATION_NORMAL_BAND_Z_NODES};
use crate::observation::ObservationBand;
use crate::{IntervalReference, PredictInput};
use gam_problem::EstimationError;
use ndarray::Array1;

/// Interpolate one row of the tabulated response-quantile ladder at an arbitrary
/// latent value `z`. The row holds `m` node values `Q[j]`, the posterior-predictive
/// quantiles on the fixed even grid from `transformation_normal_band_z_nodes`, followed by
/// their exact latent slopes `Q'[j]`, which the input builder reads off the same
/// interpolant it inverts. The slope of a function we hold is its derivative,
/// never a difference of its samples (SPEC rule 2). `None` for a row without quantiles,
/// which the builder stores as NaN.
///
/// Two things this must not do, both of which it used to (gam#2600):
///
/// * **Clamp past the ends.** A requested level with `|Φ⁻¹(p)| > z_max` used to
///   return the outermost tabulated quantile, so every band beyond 99.994 % was
///   the same interval. Past `±z_max` the band continues at the end node's exact
///   slope, a first-order continuation, which is strictly better than a
///   constant.
/// * **Interpolate a curved quantile function with a chord.** `Q` is `h⁻¹`
///   sampled every `2·z_max/(m−1) = 0.25` in the latent, and `h⁻¹` is as curved
///   as the response is skewed — for a lognormal response `d²y/dz² = y`, so a
///   chord carries `O(Δz²·y/8) ≈ 8e-3·y`. The cubic Hermite through the same
///   nodes with their exact slopes is fourth order (`O(Δz⁴·y/384) ≈ 1e-5·y`). A
///   cell whose end slopes could make that cubic overshoot (either slope above
///   three secants, the Fritsch–Carlson bound) falls back to its chord, so the
///   band stays ordered; the secant decides only that and is never a derivative.
fn ladder_quantile(ladder_row: ndarray::ArrayView1<'_, f64>, z: f64) -> Option<f64> {
    let m = TRANSFORMATION_NORMAL_BAND_Z_NODES;
    assert_eq!(
        ladder_row.len(),
        2 * m,
        "quantile ladder row must hold node values then slopes on the fixed even z grid"
    );
    if ladder_row[0].is_nan() {
        return None;
    }
    let values = ladder_row.slice(ndarray::s![..m]);
    let slopes = ladder_row.slice(ndarray::s![m..]);
    let z_max = TRANSFORMATION_NORMAL_BAND_Z_MAX;
    let step = 2.0 * z_max / ((m - 1) as f64);
    let t = (z + z_max) / step;
    if t <= 0.0 {
        return Some(values[0] + (z + z_max) * slopes[0]);
    }
    if t >= (m - 1) as f64 {
        return Some(values[m - 1] + (z - z_max) * slopes[m - 1]);
    }
    let j = t.floor() as usize;
    let frac = t - j as f64;
    let (q0, q1) = (values[j], values[j + 1]);
    let (m0, m1) = (slopes[j], slopes[j + 1]);
    let secant = (q1 - q0) / step;
    if !(secant > 0.0 && m0 <= 3.0 * secant && m1 <= 3.0 * secant) {
        return Some(q0 + frac * (q1 - q0));
    }
    let (t2, t3) = (frac * frac, frac * frac * frac);
    Some((2.0 * t3 - 3.0 * t2 + 1.0) * q0
        + (t3 - 2.0 * t2 + frac) * step * m0
        + (-2.0 * t3 + 3.0 * t2) * q1
        + (t3 - t2) * step * m1)
}

#[derive(Clone, Debug)]
pub struct TransformationNormalPrediction {
    /// `E[Y | x]` at the fitted coefficients.
    pub mean_plugin: Array1<f64>,
    /// `E[Y | x]` under their posterior.
    pub mean: Array1<f64>,
    pub observation: Option<ObservationBand>,
}

/// Predicts the rows of `input`, with the band of a fresh response at coverage `level`.
///
/// The model has no credible band: the posterior of `E[Y | x]` needs `∂h⁻¹/∂β`, which the saved
/// ladder does not hold.
pub fn predict_transformation_normal(
    input: &PredictInput,
    level: Option<f64>,
) -> Result<TransformationNormalPrediction, EstimationError> {
    let missing = |what: &str| {
        EstimationError::InvalidInput(format!(
            "a transformation-normal prediction input needs its {what}, one per row"
        ))
    };
    let rows = input.offset.len();
    let correction = input
        .auxiliary_scalar
        .as_ref()
        .filter(|correction| correction.len() == rows)
        .ok_or_else(|| missing("posterior-mean correction"))?;
    let observation = level
        .map(|level| {
            let ladder = input
                .auxiliary_matrix
                .as_ref()
                .filter(|ladder| ladder.dim() == (rows, 2 * TRANSFORMATION_NORMAL_BAND_Z_NODES))
                .ok_or_else(|| missing("ladder of response quantiles"))?;
            // `h(Y)` is standard normal, not Student-t.
            let z = IntervalReference::Normal.central_multiplier(level)?;
            let quantiles = |z: f64| {
                ladder
                    .outer_iter()
                    .enumerate()
                    .map(|(row, ladder)| {
                        ladder_quantile(ladder, z).ok_or_else(|| {
                            EstimationError::InvalidInput(format!(
                                "the transformation-normal band at level {level} is undefined at \
                                 row {row}: the coefficients are so uncertain there that the limits \
                                 do not increase with the level"
                            ))
                        })
                    })
                    .collect::<Result<Array1<f64>, _>>()
            };
            Ok::<_, EstimationError>(ObservationBand {
                lower: quantiles(-z)?,
                upper: quantiles(z)?,
                content: Some(Array1::from_elem(rows, level)),
            })
        })
        .transpose()?;
    Ok(TransformationNormalPrediction {
        mean_plugin: input.offset.clone(),
        mean: &input.offset + correction,
        observation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array1;

    /// The ladder a lognormal response actually produces: `h(y) = ln y`, so
    /// `h⁻¹(z) = exp(z)` — smooth, strongly curved, and known in closed form, so
    /// every deviation below is interpolation error and nothing else. The row
    /// holds the node values followed by their exact slopes, which for `exp`
    /// are the values themselves.
    fn exp_ladder() -> Array1<f64> {
        let m = TRANSFORMATION_NORMAL_BAND_Z_NODES;
        let z_max = TRANSFORMATION_NORMAL_BAND_Z_MAX;
        Array1::from_shape_fn(2 * m, |slot| {
            (-z_max + 2.0 * z_max * ((slot % m) as f64) / ((m - 1) as f64)).exp()
        })
    }

    #[test]
    fn band_ladder_does_not_clamp_past_its_own_ends_2600() {
        // A requested level past `z_max` used to return the outermost tabulated
        // quantile, so every band beyond 99.994 % was the same interval.
        let ladder = exp_ladder();
        let m = TRANSFORMATION_NORMAL_BAND_Z_NODES;
        let z_max = TRANSFORMATION_NORMAL_BAND_Z_MAX;
        let end = ladder[m - 1];
        let mut previous = end;
        for &z in &[4.5_f64, 5.0, 6.0] {
            let value = ladder_quantile(ladder.view(), z).expect("a finite ladder resolves every level");
            assert!(
                value > previous,
                "the ladder saturated past its end: q({z}) = {value} <= {previous}"
            );
            previous = value;
        }
        let start = ladder[0];
        let mut previous = start;
        for &z in &[-4.5_f64, -5.0, -6.0] {
            let value = ladder_quantile(ladder.view(), z).expect("a finite ladder resolves every level");
            assert!(
                value < previous,
                "the ladder saturated past its start: q({z}) = {value} >= {previous}"
            );
            previous = value;
        }
        // The continuation is the ladder's own exact end slope.
        let slope = ladder[2 * m - 1];
        let far = ladder_quantile(ladder.view(), z_max + 1.5)
            .expect("a finite ladder continues past its end");
        assert!(
            (far - (end + 1.5 * slope)).abs() < 1e-9,
            "the exterior continuation is not affine at the end slope: {far} vs {}",
            end + 1.5 * slope
        );
    }

    #[test]
    fn band_ladder_interpolation_is_shape_preserving_and_beats_the_chord_2600() {
        let ladder = exp_ladder();
        let m = TRANSFORMATION_NORMAL_BAND_Z_NODES;
        let z_max = TRANSFORMATION_NORMAL_BAND_Z_MAX;
        let step = 2.0 * z_max / ((m - 1) as f64);
        let (mut shaped, mut chord) = (0.0_f64, 0.0_f64);
        let mut previous = f64::NEG_INFINITY;
        for k in 0..=4000 {
            let z = -z_max + 2.0 * z_max * (k as f64) / 4000.0;
            let truth = z.exp();
            let value = ladder_quantile(ladder.view(), z).expect("a finite ladder resolves every level");
            // Monotonicity: the interpolated quantile function IS the band, so
            // an overshoot here is a lower limit above its own upper limit.
            assert!(
                value > previous,
                "the interpolated ladder is not monotone at z={z}: {value} <= {previous}"
            );
            previous = value;
            shaped = shaped.max((value - truth).abs() / truth);
            let t = (z + z_max) / step;
            let j = (t.floor() as usize).min(m - 2);
            let frac = t - (j as f64);
            let linear = ladder[j] + frac * (ladder[j + 1] - ladder[j]);
            chord = chord.max((linear - truth).abs() / truth);
        }
        eprintln!(
            "#2600 ladder: max relative band error  shape-preserving={shaped:.3e}  chord={chord:.3e}"
        );
        assert!(
            shaped * 10.0 < chord,
            "the shape-preserving ladder is not decisively tighter than the chord it replaces: \
             {shaped:.6e} vs {chord:.6e}"
        );
        assert!(
            shaped < 1.0e-3,
            "the reported band carries {shaped:.6e} relative interpolation error"
        );
    }

    #[test]
    fn a_ladder_without_quantiles_has_no_band() {
        let undefined = Array1::from_elem(2 * TRANSFORMATION_NORMAL_BAND_Z_NODES, f64::NAN);
        for z in [-5.0, 0.0, 5.0] {
            assert!(ladder_quantile(undefined.view(), z).is_none());
        }
    }

    #[test]
    fn band_ladder_reproduces_its_own_nodes_exactly_2600() {
        let ladder = exp_ladder();
        let m = TRANSFORMATION_NORMAL_BAND_Z_NODES;
        let z_max = TRANSFORMATION_NORMAL_BAND_Z_MAX;
        for j in 0..m {
            let z = -z_max + 2.0 * z_max * (j as f64) / ((m - 1) as f64);
            let value = ladder_quantile(ladder.view(), z).expect("a finite ladder resolves every level");
            assert!(
                (value - ladder[j]).abs() <= 1e-12 * ladder[j].abs().max(1.0),
                "node {j} is not reproduced: {value} vs {}",
                ladder[j]
            );
        }
    }
}
