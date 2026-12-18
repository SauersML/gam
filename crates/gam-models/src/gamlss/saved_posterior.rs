//! The posterior of a saved location-scale fit at its smoothing parameters.

use super::dispersion_family::DispersionGlmLocationScaleFamily;
use super::*;
use crate::inference::model::{
    FittedEstimator, FittedModel, PredictModelClass, gaussian_location_scale_saved_response_scale,
    gaussian_location_scale_saved_sigma_floor,
};
use crate::saved_prior::SavedPrior;
use crate::survival::predict::resolve_termspec_for_prediction;
use gam_runtime::resource::ResourcePolicy;
use std::collections::HashMap;

/// The rows a saved model was fitted to.
pub struct SavedRows<'a> {
    pub data: ArrayView2<'a, f64>,
    pub col_map: &'a HashMap<String, usize>,
    pub training_headers: Option<&'a Vec<String>>,
    pub response: Array1<f64>,
    pub prior_weights: Array1<f64>,
    pub offset: Array1<f64>,
    pub offset_noise: Array1<f64>,
}

enum Family {
    Gaussian(GaussianLocationScaleFamily),
    WarpedGaussian(GaussianLocationScaleWiggleFamily),
    Binomial(BinomialLocationScaleFamily),
    WarpedBinomial(BinomialLocationScaleWiggleFamily),
    Dispersion(DispersionGlmLocationScaleFamily),
}

/// The log likelihood and the prior of a fit in its saved coefficients: those of the location, of
/// the log scale (or log precision) and of the link wiggle, in this order.
pub struct LocationScalePosterior {
    family: Family,
    designs: [SharedDesign; 2],
    offsets: [Array1<f64>; 2],
    prior: SavedPrior,
}

impl LocationScalePosterior {
    pub fn of_saved(model: &FittedModel, rows: SavedRows<'_>) -> Result<Self, String> {
        let fit = model
            .unified()
            .ok_or("a location-scale posterior needs the saved fit")?;
        if *model.estimator() != FittedEstimator::Likelihood {
            return Err("an expectile fit has no likelihood of its own".to_string());
        }
        let class = model.predict_model_class();
        let warp = model.saved_link_wiggle().map_err(|error| error.to_string())?;

        let policy = ResourcePolicy::default_library();
        let design = |spec: &Option<TermCollectionSpec>,
                      label: &'static str,
                      offset: &Array1<f64>| {
            let spec =
                resolve_termspec_for_prediction(spec, rows.training_headers, rows.col_map, label)
                    .map_err(|error| error.to_string())?;
            let design = build_term_collection_design(rows.data, &spec)
                .map_err(|error| format!("{label}: {error}"))?;
            let offset = design
                .compose_offset(offset.view(), label)
                .map_err(|error| error.to_string())?;
            let columns = design.design.try_to_dense_arc_with_policy(label, &policy)?;
            Ok::<_, String>((columns, offset))
        };
        let (location, location_offset) =
            design(&model.resolved_termspec, "resolved_termspec", &rows.offset)?;
        let (log_scale, log_scale_offset) =
            design(&model.resolved_termspec_noise, "resolved_termspec_noise", &rows.offset_noise)?;

        let width = location.ncols()
            + log_scale.ncols()
            + warp.as_ref().map_or(0, |warp| warp.beta.len());
        if fit.beta.len() != width {
            return Err(format!(
                "the saved fit has {} coefficients, its rebuilt designs {width}",
                fit.beta.len()
            ));
        }
        let knots = warp.map(|warp| (Array1::from_vec(warp.knots), warp.degree));

        let (y, weights) = (rows.response, rows.prior_weights);
        let family = if class == PredictModelClass::DispersionLocationScale {
            let response = model.likelihood().response;
            let kind = DispersionFamilyKind::of_response(&response)
                .ok_or_else(|| format!("{response:?} has no dispersion to model"))?;
            Family::Dispersion(DispersionGlmLocationScaleFamily {
                kind,
                y,
                weights,
                jeffreys_armed: false,
            })
        } else if class == PredictModelClass::GaussianLocationScale {
            let scale = gaussian_location_scale_saved_response_scale(model.payload())
                .map_err(|error| error.to_string())?;
            let floor = gaussian_location_scale_saved_sigma_floor(model.payload())
                .map_err(|error| error.to_string())?;
            let sigma_floor = scale * floor;
            match knots {
                None => Family::Gaussian(GaussianLocationScaleFamily {
                    y,
                    weights,
                    mu_design: None,
                    log_sigma_design: None,
                    sigma_floor,
                    policy,
                    cached_row_scalars: std::sync::RwLock::new(None),
                }),
                Some((wiggle_knots, wiggle_degree)) => {
                    Family::WarpedGaussian(GaussianLocationScaleWiggleFamily {
                        y,
                        weights,
                        mu_design: None,
                        log_sigma_design: None,
                        sigma_floor,
                        wiggle_knots,
                        wiggle_degree,
                        policy,
                        jeffreys_armed: false,
                    })
                }
            }
        } else if class == PredictModelClass::BinomialLocationScale {
            let link_kind = model
                .resolved_inverse_link()
                .map_err(|error| error.to_string())?
                .ok_or("the saved location-scale model has no inverse link")?;
            match knots {
                None => Family::Binomial(BinomialLocationScaleFamily {
                    y,
                    weights,
                    link_kind,
                    threshold_design: None,
                    log_sigma_design: None,
                    policy,
                    jeffreys_armed: false,
                }),
                Some((wiggle_knots, wiggle_degree)) => {
                    Family::WarpedBinomial(BinomialLocationScaleWiggleFamily {
                        y,
                        weights,
                        link_kind,
                        threshold_design: None,
                        log_sigma_design: None,
                        wiggle_knots,
                        wiggle_degree,
                        policy,
                        jeffreys_armed: false,
                    })
                }
            }
        } else {
            return Err(format!("{class:?} is no location-scale fit"));
        };
        let posterior = Self {
            family,
            designs: [location, log_scale].map(SharedDesign::new),
            offsets: [location_offset, log_scale_offset],
            prior: SavedPrior::of_fit(fit)?,
        };
        // A sampler only learns that a point has no density. Why the fitted one has none is said
        // here.
        posterior
            .log_likelihood(&fit.beta)
            .map_err(|error| format!("the likelihood at the fitted coefficients: {error}"))?;
        Ok(posterior)
    }

    /// The log density at `beta` up to a constant, with its gradient. `None` where there is none.
    pub fn log_density(&self, beta: &Array1<f64>, gradient: &mut Array1<f64>) -> Option<f64> {
        let likelihood = self.log_likelihood(beta).ok()?;
        self.prior.log_posterior(beta, likelihood, gradient)
    }

    fn log_likelihood(&self, beta: &Array1<f64>) -> Result<(f64, Array1<f64>), String> {
        let [location, log_scale] = &self.designs;
        let (first, rest) = beta.view().split_at(Axis(0), location.matrix().ncols());
        let (second, warp) = rest.split_at(Axis(0), log_scale.matrix().ncols());
        let state = |x: &SharedDesign, beta: ArrayView1<'_, f64>, offset: &Array1<f64>| {
            ParameterBlockState {
                beta: beta.to_owned(),
                eta: x.times(beta) + offset,
            }
        };
        let mut states = vec![
            state(location, first, &self.offsets[0]),
            state(log_scale, second, &self.offsets[1]),
        ];
        let bend = |basis: Array2<f64>| ParameterBlockState {
            beta: warp.to_owned(),
            eta: basis.dot(&warp),
        };
        match &self.family {
            Family::Gaussian(family) => self.of_rows::<2, _>(family, &states),
            Family::Binomial(family) => self.of_rows::<2, _>(family, &states),
            Family::Dispersion(family) => {
                let (value, [mean, precision]) = family.log_likelihood_and_scores(&states)?;
                let scores = [location.transpose_times(&mean), log_scale.transpose_times(&precision)];
                Ok((value, ndarray::concatenate![Axis(0), scores[0], scores[1]]))
            }
            Family::WarpedGaussian(family) => {
                states.push(bend(family.wiggle_design(states[0].eta.view())?));
                self.of_rows::<6, _>(family, &states)
            }
            Family::WarpedBinomial(family) => {
                let index = ndarray::Zip::from(&states[0].eta)
                    .and(&states[1].eta)
                    .map_collect(|&threshold, &log_scale| {
                        binomial_location_scale_q0(threshold, exp_sigma_from_eta_scalar(log_scale))
                    });
                states.push(bend(family.wiggle_design(index.view())?));
                self.of_rows::<6, _>(family, &states)
            }
        }
    }

    fn of_rows<const K: usize, F: ChannelRowFamily<K>>(
        &self,
        family: &F,
        states: &[ParameterBlockState],
    ) -> Result<(f64, Array1<f64>), String> {
        let loss = family.likelihood_rows(states, 0)?.derivatives(&self.designs)?.gradient()?;
        Ok((family.log_likelihood_only(states)?, -loss))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit_orchestration::{FitConfig, fit_formula_to_payload};
    use crate::saved_prior::assert_posterior_of_fit;

    /// Rows that weigh differently and carry offsets, for each family and with a link wiggle.
    #[test]
    fn saved_location_scale_posterior_has_the_slope_and_curvature_of_the_fit() {
        let gaussian = ("gaussian", None, 500.0);
        let binomial = ("binomial", Some("probit"), 1.0);
        let other = |family| (family, None, 1.0);
        for ((family, link, unit), formula) in [
            (gaussian, "y ~ s(x)"),
            (binomial, "y ~ s(x)"),
            (gaussian, "y ~ s(x) + linkwiggle(internal_knots=4)"),
            (binomial, "y ~ s(x) + linkwiggle(internal_knots=4)"),
            (other("gamma"), "y ~ s(x)"),
            (other("negative-binomial"), "y ~ s(x)"),
            (other("beta"), "y ~ s(x)"),
            (other("tweedie(1.5)"), "y ~ s(x)"),
        ] {
            let rows = (0..400).map(|i| {
                let x = -2.0 + i as f64 / 100.0;
                let noise = standard_normal_quantile((0.5 + 0.618_033_988_75 * i as f64).fract())
                    .expect("a probability inside (0, 1)");
                let [mean_offset, noise_offset] = [0.2 * f64::from(i % 3), 0.1 * f64::from(i % 2)];
                let latent = (1.5 * x).sin() + mean_offset;
                let deviation = (0.3 * x - 0.7 + noise_offset).exp() * noise;
                let y = match family {
                    "gaussian" => unit * (latent + deviation),
                    "gamma" => (latent + deviation).exp(),
                    "negative-binomial" => (1.0 + latent + deviation).exp().floor(),
                    "beta" => (1.0 + (latent + deviation).exp()).recip(),
                    "tweedie(1.5)" => ((latent + deviation).exp() - 0.5).max(0.0),
                    _ => f64::from(u8::from(latent * (-0.3 * x - noise_offset).exp() < noise)),
                };
                let weight = f64::from(1 + i % 2);
                [y, x, weight, unit * mean_offset, noise_offset]
                    .map(|value| format!("{value:.17e}"))
                    .to_vec()
                    .into()
            });
            let headers = ["y", "x", "w", "o", "on"].map(str::to_string).to_vec();
            let data = gam_data::encode_recordswith_inferred_schema(headers, rows.collect())
                .expect("encoded rows");
            let config = FitConfig {
                family: Some(family.to_string()),
                link: link.map(str::to_string),
                noise_formula: Some("x".to_string()),
                weight_column: Some("w".to_string()),
                offset_column: Some("o".to_string()),
                noise_offset_column: Some("on".to_string()),
                ..FitConfig::default()
            };
            let payload = fit_formula_to_payload(formula.to_string(), &data, &config)
                .expect("a location-scale fit");
            let model = FittedModel::from_payload(payload);
            let columns = data.column_map();
            let column = |name: &str| data.values.column(columns[name]).to_owned();
            let posterior = LocationScalePosterior::of_saved(
                &model,
                SavedRows {
                    data: data.values.view(),
                    col_map: &columns,
                    training_headers: model.training_headers.as_ref(),
                    response: column("y"),
                    prior_weights: column("w"),
                    offset: column("o"),
                    offset_noise: column("on"),
                },
            )
            .expect("its posterior");

            let fit = model.unified().expect("a saved fit");
            assert_posterior_of_fit(&format!("{family}, {formula}"), fit, |beta, gradient| {
                posterior.log_density(beta, gradient)
            });
        }
    }
}
