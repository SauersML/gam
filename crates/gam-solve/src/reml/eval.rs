use super::*;


impl<'a> RemlState<'a> {
    /// The outer Hessian over `ρ` at `rho`, dense. An evaluation whose gradient the envelope check
    /// suppressed has none, and is an error here.
    pub(crate) fn compute_lamlhessian(&self, rho: &Array1<f64>) -> Result<Array2<f64>, EstimationError> {
        let bundle = self.obtain_outer_eval_bundle(rho)?;
        let mode = super::reml_outer_engine::EvalMode::ValueGradientHessian;
        let result = self.evaluate_unified(rho, &bundle, mode)?;
        result
            .hessian
            .ok_or_else(|| {
                EstimationError::RemlOptimizationFailed(format!(
                    "the evaluation returned no outer rho-Hessian: {:?}",
                    result.hessian_absence
                ))
            })
    }
}
