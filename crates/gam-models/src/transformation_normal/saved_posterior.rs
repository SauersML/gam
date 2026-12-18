//! The posterior of a saved transformation-normal fit at its smoothing parameters.

use super::*;
use crate::gamlss::SavedRows;
use crate::inference::model::FittedModel;
use crate::saved_prior::SavedPrior;
use ndarray::Axis;

/// The log posterior in the saved coefficients, the matrix `A` row by row.
pub struct TransformationNormalPosterior {
    covariates: Arc<Array2<f64>>,
    value: Array2<f64>,
    slope: Array2<f64>,
    /// What `h` and `h'` have at `A = 0`.
    offset: Array1<f64>,
    offset_slope: Array1<f64>,
    weights: Array1<f64>,
    prior: SavedPrior,
}

impl TransformationNormalPosterior {
    /// A transformation has one predictor, so it has no use for `rows.offset_noise`.
    pub fn of_saved(model: &FittedModel, rows: SavedRows<'_>) -> Result<Self, String> {
        let fit = model
            .unified()
            .ok_or("a transformation-normal posterior needs the saved fit")?;
        let chart = model
            .payload()
            .transformation_chart
            .as_ref()
            .ok_or("the saved transformation-normal model has no response chart")?;
        let (covariates, mut offset) =
            rows.design(&model.resolved_termspec, "resolved_termspec", &rows.offset)?;
        let (value, slope) = chart.bases_at(rows.response.view())?;
        let width = value.ncols() * covariates.ncols();
        if fit.beta.len() != width {
            return Err(format!(
                "the saved fit has {} coefficients, its rebuilt designs {width}",
                fit.beta.len()
            ));
        }
        let mut offset_slope = Array1::zeros(offset.len());
        for (i, &y) in rows.response.iter().enumerate() {
            let [floor, floor_slope] = chart.floor(y);
            offset[i] += floor;
            offset_slope[i] = floor_slope;
        }
        let posterior = Self {
            covariates,
            value,
            slope,
            offset,
            offset_slope,
            weights: rows.prior_weights,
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
        let coefficients = beta
            .view()
            .into_shape_with_order((self.value.ncols(), self.covariates.ncols()))
            .map_err(|error| format!("the coefficients of a transformation: {error}"))?;
        let fields = fast_abt(self.covariates.as_ref(), &coefficients);
        let along = |basis: &Array2<f64>| (basis * &fields).sum_axis(Axis(1));
        let row = RowQuantities::new(
            beta,
            along(&self.value) + &self.offset,
            along(&self.slope) + &self.offset_slope,
            &self.weights,
        )?;
        let [barrier, ..] = &*row.barrier;
        let h = &self.weights * &*row.h;
        let response = &self.value * &h.insert_axis(Axis(1))
            + &self.slope * &barrier.view().insert_axis(Axis(1));
        let loss = fast_atb(&response, self.covariates.as_ref());
        Ok((row.log_likelihood, loss.iter().map(|slope| -slope).collect()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit_orchestration::{FitConfig, fit_formula_to_payload};
    use crate::saved_prior::assert_posterior_of_fit;

    /// Skewed rows that weigh differently and carry offsets, without a covariate and with a smooth.
    #[test]
    fn saved_transformation_posterior_has_the_slope_and_curvature_of_the_fit() {
        for formula in ["y ~ 1", "y ~ s(x, k=5)"] {
            let rows = (0..200).map(|i| {
                let at = f64::from(i);
                let x = -1.0 + at / 100.0;
                let noise = standard_normal_quantile((0.5 + 0.618_033_988_75 * at).fract())
                    .expect("a probability inside (0, 1)");
                let offset = 0.2 * f64::from(i % 3);
                let y = (0.5 * x + 0.6 * (noise - offset)).exp();
                [y, x, f64::from(1 + i % 2), offset]
                    .map(|value| format!("{value:.17e}"))
                    .to_vec()
                    .into()
            });
            let data = gam_data::encode_recordswith_inferred_schema(
                ["y", "x", "w", "o"].map(str::to_string).to_vec(),
                rows.collect(),
            )
            .expect("encoded rows");
            let config = FitConfig {
                family: Some("transformation-normal".to_string()),
                weight_column: Some("w".to_string()),
                offset_column: Some("o".to_string()),
                ..FitConfig::default()
            };
            let payload = fit_formula_to_payload(formula.to_string(), &data, &config)
                .expect("a transformation-normal fit");
            let model = FittedModel::from_payload(payload);
            let columns = data.column_map();
            let column = |name: &str| data.values.column(columns[name]).to_owned();
            let posterior = TransformationNormalPosterior::of_saved(
                &model,
                SavedRows {
                    data: data.values.view(),
                    col_map: &columns,
                    training_headers: model.training_headers.as_ref(),
                    response: column("y"),
                    prior_weights: column("w"),
                    offset: column("o"),
                    offset_noise: Array1::zeros(data.values.nrows()),
                },
            )
            .expect("its posterior");
            let fit = model.unified().expect("a saved fit");
            assert_posterior_of_fit(formula, fit, |beta, gradient| {
                posterior.log_density(beta, gradient)
            });
        }
    }
}
