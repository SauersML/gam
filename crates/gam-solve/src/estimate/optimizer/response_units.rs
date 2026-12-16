//! The units a Gaussian identity λ search reads its response in.

use super::*;

/// `y ↦ (y − center)/scale`, applied for the λ search only.
///
/// An unpenalized intercept absorbs `center` and every coefficient absorbs
/// `scale`, so `λ̂`, the EDF and the shape of the fit do not depend on either.
/// The search's arithmetic does: a large mean puts a `mean²` term into its
/// sufficient statistics (#1000), and a response far from `O(1)` puts its
/// criterion under absolute floors (#1127). The accept fit solves for the
/// response as given and [`Self::criterion`] carries the criterion back, so every
/// reported quantity is in the caller's units.
///
/// Every route whose criterion is compared with another's must read the
/// response in these units (#2671).
#[derive(Clone, Copy)]
pub(crate) struct ResponseUnits {
    center: f64,
    scale: f64,
    intercept: usize,
}

impl ResponseUnits {
    /// `None` when the search reads the response as given: another likelihood,
    /// no unpenalized intercept, linear constraints that could pin it, or a
    /// response that is centred and `O(1)` already.
    pub(crate) fn of(
        cfg: &RemlConfig,
        conditioning: &ParametricColumnConditioning,
        constrained: bool,
        y: ArrayView1<'_, f64>,
        w: ArrayView1<'_, f64>,
        offset: ArrayView1<'_, f64>,
    ) -> Option<Self> {
        let intercept = conditioning.intercept_idx?;
        if constrained || !cfg.likelihood.spec.is_gaussian_identity() {
            return None;
        }
        let weighted_mean = |value: &dyn Fn(f64) -> f64| {
            let mut weight = 0.0_f64;
            let mut total = CompensatedSum::default();
            for ((&yi, &wi), &oi) in y.iter().zip(w.iter()).zip(offset.iter()) {
                if wi > 0.0 {
                    weight += wi;
                    total.add(wi * value(yi - oi));
                }
            }
            total.value() / weight
        };
        let mean = weighted_mean(&|value| value);
        let center = if mean.is_finite() { mean } else { 0.0 };
        // An offset is not refitted, so it cannot take up a change of scale. A
        // spread within a decade of one is clear of every absolute floor.
        let scale = if offset.iter().any(|&o| o != 0.0) {
            1.0
        } else {
            let rms = weighted_mean(&|value| (value - center) * (value - center)).sqrt();
            if rms.is_finite() && rms > 0.0 && !(0.1..=10.0).contains(&rms) {
                rms
            } else {
                1.0
            }
        };
        (center != 0.0 || scale != 1.0).then_some(Self {
            center,
            scale,
            intercept,
        })
    }

    pub(crate) fn condition(&self, y: ArrayView1<'_, f64>) -> Array1<f64> {
        y.mapv(|value| (value - self.center) / self.scale)
    }

    /// The profiled criterion of the response as given, from its value `V` on
    /// [`Self::condition`]'s. `V` reads the response only through `½ν·ln D_p` with
    /// `ν = n − M_p`, and `D_p` carries `scale²`.
    pub(super) fn criterion(&self, conditioned: f64, residual_dof: f64) -> f64 {
        conditioned + residual_dof * self.scale.ln()
    }

    /// The sufficient statistics of the response as given, from those of
    /// [`Self::condition`]'s, with no row read.
    ///
    /// With `u` the conditioned response less the offset, `y − offset = s·u + c·1`,
    /// and `XᵀW1` is the intercept's column of `XᵀWX`:
    ///
    /// ```text
    ///   XᵀW(y − offset) = s·XᵀWu + c·XᵀW1,
    ///   ‖y − offset‖²_W = s²·‖u‖²_W + 2sc·1ᵀWu + c²·1ᵀW1.
    /// ```
    pub(super) fn restore(
        &self,
        conditioned: &pirls::GaussianFixedCache,
    ) -> pirls::GaussianFixedCache {
        let &Self {
            center,
            scale,
            intercept,
        } = self;
        let mut xtwy_orig = &conditioned.xtwy_orig * scale;
        xtwy_orig.scaled_add(center, &conditioned.xtwx_orig.column(intercept));
        pirls::GaussianFixedCache {
            xtwx_orig: conditioned.xtwx_orig.clone(),
            xtwy_orig,
            centered_weighted_y_sq: scale * scale * conditioned.centered_weighted_y_sq
                + center
                    * (2.0 * scale * conditioned.xtwy_orig[intercept]
                        + center * conditioned.xtwx_orig[[intercept, intercept]]),
            row_prediction_is_stale: conditioned.row_prediction_is_stale,
            xtwx_sparse_orig: conditioned.xtwx_sparse_orig.clone(),
            frozen_rows: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The statistics mapped back from a centred and scaled response equal the
    /// ones accumulated from the original response, with and without an offset.
    #[test]
    fn mapped_statistics_equal_the_original_responses() {
        let n = 40;
        let x = Array2::from_shape_fn((n, 3), |(i, j)| {
            let t = (i as f64 + 0.5) / n as f64;
            [1.0, t - 0.5, (7.0 * t).sin()][j]
        });
        let w = Array1::from_shape_fn(n, |i| 0.25 + (i % 5) as f64);
        let y = Array1::from_shape_fn(n, |i| 1987.0 + 30.0 * ((i * i) as f64 * 0.37).cos());
        let statistics = |response: &Array1<f64>, offset: &Array1<f64>| {
            let u = response - offset;
            let wu = &w * &u;
            pirls::GaussianFixedCache {
                xtwx_orig: x.t().dot(&(&x * &w.view().insert_axis(Axis(1)))),
                xtwy_orig: x.t().dot(&wu),
                centered_weighted_y_sq: u.dot(&wu),
                row_prediction_is_stale: false,
                xtwx_sparse_orig: None,
                frozen_rows: None,
            }
        };
        let no_offset = Array1::<f64>::zeros(n);
        let offset = Array1::from_shape_fn(n, |i| 0.1 * i as f64);
        for (offset, center, scale) in [(&no_offset, 1990.0, 21.0), (&offset, 1985.0, 1.0)] {
            let units = ResponseUnits {
                center,
                scale,
                intercept: 0,
            };
            let mapped = units.restore(&statistics(&units.condition(y.view()), offset));
            let direct = statistics(&y, offset);
            let close = |a: f64, b: f64, magnitude: f64| {
                assert!((a - b).abs() <= 1e-13 * magnitude, "{a} vs {b}");
            };
            close(
                mapped.centered_weighted_y_sq,
                direct.centered_weighted_y_sq,
                direct.centered_weighted_y_sq,
            );
            let magnitude = direct.xtwy_orig.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            for (&a, &b) in mapped.xtwy_orig.iter().zip(&direct.xtwy_orig) {
                close(a, b, magnitude);
            }
        }
    }

    /// The published criterion is a density of the response as given, so `y ↦ a·y`
    /// moves it by `(n − M_p)·ln a`, on either side of the spread at which the
    /// search starts to rescale.
    #[test]
    fn the_published_criterion_is_in_the_units_of_the_response() {
        let n = 60;
        let x = Array2::from_shape_fn((n, 5), |(i, j)| {
            let t = (i as f64 + 0.5) / n as f64;
            (j as f64 * std::f64::consts::PI * t).cos()
        });
        let y = Array1::from_shape_fn(n, |i| {
            let t = (i as f64 + 0.5) / n as f64;
            (5.0 * t).sin() + 0.4 * ((i * i) as f64 * 0.7).cos()
        });
        let options = ExternalOptimOptions {
            family: LikelihoodSpec::gaussian_identity(),
            latent_cloglog: None,
            mixture_link: None,
            optimize_mixture: false,
            sas_link: None,
            optimize_sas: false,
            compute_inference: false,
            skip_rho_posterior_inference: true,
            max_iter: 100,
            tol: 1e-10,
            nullspace_dims: vec![0],
            linear_constraints: None,
            firth_bias_reduction: None,
            rho_prior: Default::default(),
            persistent_warm_start_store: None,
        };
        let criterion = |scale: f64| {
            optimize_external_designwith_heuristic_log_lambdas(
                (&y * scale).view(),
                Array1::ones(n).view(),
                x.clone(),
                Array1::zeros(n).view(),
                vec![BlockwisePenalty::new(
                    1..5,
                    Array2::from_diag(&Array1::from_shape_fn(4, |j| ((j + 1) as f64).powi(4))),
                )],
                None,
                &options,
            )
            .expect("a certified fit")
            .reml_score
            .expect("a fit with residual variance has a criterion")
        };
        let at_one = criterion(1.0);
        for scale in [1e-4, 3.0, 1e3] {
            let expected = at_one + (n - 1) as f64 * f64::ln(scale);
            let got = criterion(scale);
            assert!(
                (got - expected).abs() <= 1e-7 * expected.abs().max(1.0),
                "scale {scale}: {got} vs {expected}"
            );
        }
    }
}
