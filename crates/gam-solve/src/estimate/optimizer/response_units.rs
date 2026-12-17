//! The units a Gaussian identity fit is solved in.

use super::*;

/// `y ↦ (y − center)/scale`, with the offset and the bounds of `Aβ ≥ b` over `scale`.
///
/// An intercept absorbs `center` and every coefficient absorbs `scale`, so `λ̂`, the
/// EDF and the shape of the fit do not depend on either. The arithmetic does: a large
/// mean puts a `mean²` term into the sufficient statistics (#1000), and a response far
/// from `O(1)` puts its criterion (#1127) and the violation of its constraints under
/// absolute tolerances. The fit runs in these units from its start to its inference,
/// and [`Self::restore`] carries the finished one back.
///
/// Every route whose criterion is compared with another's must read the
/// response in these units (#2671).
#[derive(Clone, Copy)]
pub(crate) struct ResponseUnits {
    center: f64,
    scale: f64,
    /// The intercept that takes up `center`; without one `center` is zero.
    intercept: Option<usize>,
}

impl ResponseUnits {
    /// `None` when the fit reads the response as given: another likelihood, or a
    /// response that is centred and `O(1)` already. `constraints` is in the
    /// conditioned columns.
    pub(crate) fn of(
        cfg: &RemlConfig,
        conditioning: &ParametricColumnConditioning,
        constraints: Option<&pirls::LinearInequalityConstraints>,
        y: ArrayView1<'_, f64>,
        w: ArrayView1<'_, f64>,
        offset: ArrayView1<'_, f64>,
    ) -> Option<Self> {
        if !cfg.likelihood.spec.is_gaussian_identity() {
            return None;
        }
        // A shift of the intercept has to leave every constraint as it is.
        let intercept = conditioning.intercept_idx.filter(|&column| {
            constraints.is_none_or(|rows| rows.a.column(column).iter().all(|&entry| entry == 0.0))
        });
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
        let center = if intercept.is_some() && mean.is_finite() { mean } else { 0.0 };
        // The solver holds a constraint to its tolerance in these units, which a
        // coefficient as large as the mean that is left has to resolve.
        let resolved = f64::EPSILON / pirls::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL;
        let spread = weighted_mean(&|value| (value - mean) * (value - mean))
            .sqrt()
            .max((mean - center).abs() * resolved);
        // A spread within a decade of one is clear of every absolute tolerance.
        let rescaled = spread.is_finite() && spread > 0.0 && !(0.1..=10.0).contains(&spread);
        let scale = if rescaled { spread } else { 1.0 };
        (center != 0.0 || scale != 1.0).then_some(Self {
            center,
            scale,
            intercept,
        })
    }

    /// The response and the offset in these units, and the bounds with them.
    pub(crate) fn condition(
        &self,
        y: ArrayView1<'_, f64>,
        offset: ArrayView1<'_, f64>,
        constraints: Option<&mut pirls::LinearInequalityConstraints>,
    ) -> (Array1<f64>, Array1<f64>) {
        if let Some(rows) = constraints {
            rows.b /= self.scale;
        }
        (
            y.mapv(|value| (value - self.center) / self.scale),
            &offset / self.scale,
        )
    }

    /// What a value in these units is short of the given response over `scale`.
    pub(super) fn shift(&self) -> f64 {
        self.center / self.scale
    }

    /// The finished fit of the response as given, from the one in these units, where its
    /// linear predictor is `eta`. `rows` is the number of rows of positive weight.
    ///
    /// Precisions, degrees of freedom and `λ̂` have no response units. The inner
    /// solve's gradients and KKT residuals stay in the units their tolerances hold in.
    pub(super) fn restore(
        &self,
        fit: &mut ExternalOptimResult,
        eta: ArrayView1<'_, f64>,
        rows: usize,
    ) -> Result<(), EstimationError> {
        let &Self {
            center,
            scale,
            intercept,
        } = self;
        let variance = scale * scale;
        let respond = |value: f64| center + scale * value;
        let locate = |beta: &mut Array1<f64>| {
            *beta *= scale;
            if let Some(intercept) = intercept {
                beta[intercept] += center;
            }
        };
        locate(&mut fit.beta);
        fit.max_abs_eta = inf_norm(eta.iter().map(|&eta| respond(eta)));
        fit.standard_deviation *= scale;
        fit.deviance *= variance;
        fit.stable_penalty_term *= variance;
        let covariances = [&mut fit.covariance_conditional, &mut fit.covariance_corrected];
        for covariance in covariances.into_iter().flatten() {
            *covariance *= variance;
        }
        if let Some(geometry) = fit.geometry.as_mut() {
            if let Some(posterior) = geometry.constrained_posterior.as_mut() {
                posterior.rescale(scale, locate);
            }
            if let Some(working) = geometry.working.as_mut() {
                working.response.mapv_inplace(respond);
            }
        }
        if let Some(inference) = fit.inference.as_mut() {
            // The square of the published deviation, to the last bit: every reader of the
            // dispersion holds the two against each other.
            inference.dispersion =
                Dispersion::estimated(fit.standard_deviation * fit.standard_deviation)
                    .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
            let covariances = [
                &mut inference.smoothing_correction,
                &mut inference.smoothing_correction_first_order,
                &mut inference.beta_covariance_frequentist,
            ];
            for covariance in covariances.into_iter().flatten() {
                *covariance *= variance;
            }
            if let Some(standard_errors) = inference.factorized_standard_errors.as_mut() {
                *standard_errors *= scale;
            }
            if let Some(correction) = inference.smoothing_correction_factorized.as_mut() {
                correction.factor *= scale;
                correction.standard_errors *= scale;
            }
            if let Some(residual) = inference.working_residual.as_mut() {
                residual.weighted_norm *= variance;
            }
        }
        if let Some(pirls) = fit.artifacts.pirls.as_mut() {
            *pirls.beta_transformed *= scale;
            if let Some(intercept) = intercept {
                pirls
                    .beta_transformed
                    .scaled_add(center, &pirls.reparam_result.qs.row(intercept));
            }
            for row_values in [
                &mut pirls.final_eta,
                &mut pirls.finalmu,
                &mut pirls.solvemu,
                &mut pirls.solveworking_response,
            ] {
                row_values.mapv_inplace(respond);
            }
            pirls.final_offset *= scale;
            pirls.deviance *= variance;
            pirls.stable_penalty_term *= variance;
            pirls.max_abs_eta = inf_norm(pirls.final_eta.iter().copied());
            // Both are densities of the response, or neither exists (#2595). The profiled
            // criterion reads the response only through `½ν·ln D_p`, `ν = n − M_p`.
            if let Some(score) = fit.reml_score.as_mut() {
                let unpenalized = fit.beta.len() - pirls.reparam_result.e_transformed.nrows();
                *score += (rows - unpenalized) as f64 * scale.ln();
                fit.log_likelihood -= rows as f64 * scale.ln();
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn response(n: usize) -> Array1<f64> {
        Array1::from_shape_fn(n, |i| {
            let t = (i as f64 + 0.5) / n as f64;
            (5.0 * t).sin() + 0.4 * ((i * i) as f64 * 0.7).cos()
        })
    }

    /// `y` on an intercept and four penalized cosines, the second of them held above
    /// `bound`.
    fn fitted(y: &Array1<f64>, bound: Option<f64>) -> ExternalOptimResult {
        let n = y.len();
        let x = Array2::from_shape_fn((n, 5), |(i, j)| {
            let t = (i as f64 + 0.5) / n as f64;
            (j as f64 * std::f64::consts::PI * t).cos()
        });
        let options = ExternalOptimOptions {
            family: LikelihoodSpec::gaussian_identity(),
            latent_cloglog: None,
            mixture_link: None,
            optimize_mixture: false,
            sas_link: None,
            optimize_sas: false,
            compute_inference: true,
            max_iter: 100,
            tol: 1e-10,
            nullspace_dims: vec![0],
            linear_constraints: bound.map(|bound| pirls::LinearInequalityConstraints {
                a: ndarray::array![[0.0, 0.0, 1.0, 0.0, 0.0]],
                b: ndarray::array![bound],
            }),
            firth_bias_reduction: None,
            rho_prior: Default::default(),
            persistent_warm_start_store: None,
        };
        optimize_external_designwith_heuristic_log_lambdas(
            y.view(),
            Array1::ones(n).view(),
            x,
            Array1::zeros(n).view(),
            vec![BlockwisePenalty::new(
                1..5,
                Array2::from_diag(&Array1::from_shape_fn(4, |j| ((j + 1) as f64).powi(4))),
            )],
            None,
            &options,
        )
        .expect("a certified fit")
    }

    /// The published criterion is a density of the response as given, so `y ↦ a·y`
    /// moves it by `(n − M_p)·ln a`, on either side of the spread at which the fit
    /// starts to rescale.
    #[test]
    fn the_published_criterion_is_in_the_units_of_the_response() {
        let n = 60;
        let criterion = |scale: f64| {
            fitted(&(response(n) * scale), None)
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

    /// A fit of `a·y + m` is the fit of `y` in other units, with and without a binding
    /// constraint, also where `a` is far from the size of the solver's tolerances.
    #[test]
    fn a_fit_does_not_depend_on_the_units_of_the_response() {
        let n = 60;
        let free = fitted(&response(n), None);
        let bound = free.beta[2] + 0.2;
        let held = fitted(&response(n), Some(bound));
        let mode = |fit: &ExternalOptimResult| {
            let posterior = fit.geometry.as_ref()?.constrained_posterior.as_ref()?;
            Some(posterior.mode.clone())
        };
        let at_bound = mode(&held).expect("a constrained fit keeps its mode");
        assert!((at_bound[2] - bound).abs() <= 1e-8, "the bound binds: {at_bound}");
        for (scale, mean) in [(1e-9, 0.0), (1e-9, 1e-3), (1e3, 0.0), (1e9, 0.0), (1e9, 1e14)] {
            let y = response(n).mapv(|value| scale * value + mean);
            for (reference, bound) in [(&free, None), (&held, Some(scale * bound))] {
                let fit = fitted(&y, bound);
                let close = |got: f64, want: f64, what: &str| {
                    assert!(
                        (got - want).abs() <= 1e-6 * want.abs().max(1.0),
                        "{what} at {scale:e}·y + {mean:e}, bound {bound:?}: {got} against {want}"
                    );
                };
                let compare = |got: &Array1<f64>, want: &Array1<f64>, what: &str| {
                    for (column, (&got, &want)) in got.iter().zip(want).enumerate() {
                        let location = if column == 0 { mean } else { 0.0 };
                        close((got - location) / scale, want, what);
                    }
                };
                compare(&fit.beta, &reference.beta, "coefficient");
                if let (Some(got), Some(want)) = (mode(&fit), mode(reference)) {
                    compare(&got, &want, "mode");
                }
                let covariances = [
                    (&fit.covariance_conditional, &reference.covariance_conditional),
                    (&fit.covariance_corrected, &reference.covariance_corrected),
                ];
                for (got, want) in covariances {
                    let (got, want) = (got.as_ref().expect("dense"), want.as_ref().expect("dense"));
                    for (&got, &want) in got.iter().zip(want) {
                        close(got / (scale * scale), want, "covariance");
                    }
                }
                assert_eq!(
                    fit.inference.as_ref().map(|inference| inference.dispersion.phi()),
                    Some(fit.standard_deviation * fit.standard_deviation),
                    "dispersion at {scale:e}·y + {mean:e}, bound {bound:?}"
                );
                let edf = |fit: &ExternalOptimResult| fit.inference.as_ref().map(|i| i.edf_total);
                close(edf(&fit).expect("an EDF"), edf(reference).expect("an EDF"), "EDF");
                close(fit.deviance / (scale * scale), reference.deviance, "deviance");
                let criterion = |fit: &ExternalOptimResult| fit.reml_score.expect("a criterion");
                close(
                    criterion(&fit) - (n - 1) as f64 * scale.ln(),
                    criterion(reference),
                    "criterion",
                );
                close(
                    fit.log_likelihood + n as f64 * scale.ln(),
                    reference.log_likelihood,
                    "log-likelihood",
                );
                let eta = |fit: &ExternalOptimResult| {
                    fit.artifacts.pirls.as_ref().expect("the inner solve").final_eta[7]
                };
                close((eta(&fit) - mean) / scale, eta(reference), "predictor");
            }
        }
    }
}
