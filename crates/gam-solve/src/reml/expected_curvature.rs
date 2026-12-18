//! What the criterion of a fit with a learned link prices.
//!
//! With `W` the observed weight of a row and `w = μ'²/(μ(1 − μ))` the expected one, it is
//!
//! ```text
//!   V = −ℓ + ½β̂ᵀSβ̂ + ½log|XᵀwX + S| − ½log|CᵀXᵀwXC| − ½log|S|₊,     SC = 0,  CᵀC = I
//! ```
//!
//! instead of the Laplace value on `W`, which has no lower limit in the shape of the link, twice over.
//!
//! - `W = −ℓ''μ'² − ℓ'μ''` holds the bending of the link. A shape can bend it until the two terms cancel
//!   at the mode, and `½log|XᵀWX + S|` falls without a gain in likelihood. `w` has no such term.
//! - The unpenalized coefficients have a flat prior in the units of `η`. A shape that lets `η` grow by a
//!   factor `c` at the same probabilities makes `V` fall by `log c` for each of them. The determinant
//!   over `C` takes that away ([`FreeCurvature`]).
//!
//! What is left can't fall below the penalized fit: for `w ≥ 0` the part of `XᵀwX + S` that is not
//! explained by `C` is at least `S`, so the three determinants add up to something positive.
//!
//! The mode itself is that of `−ℓ + ½βᵀSβ`, so it moves by the inverse of `XᵀWX + S`, on the observed
//! weight. [`BendMotion`] has what the difference of the two matrices adds at second order.

use super::hyper::TauGeometry;
use super::reml_outer_engine::{
    DenseSpectralOperator, FreeCurvature, HessianFactorization as _, ModeResponseRhsCorrectionFn,
    SinglePredictorGlmDerivatives,
};
use super::*;
use gam_linalg::matrix::{DesignMatrix, FiniteSignedWeightsView, LinearOperator as _};
use gam_terms::construction::PenaltyFrame;

/// The rows' curvature at one mode, prior weights included.
pub(crate) struct ExpectedCurvature {
    /// `w`, `∂w/∂η` and `∂²w/∂η²`.
    pub(crate) weight: Array1<f64>,
    pub(crate) slope: Array1<f64>,
    pub(crate) curvature: Array1<f64>,
    /// `W − w` and `∂(W − w)/∂η`.
    bend: Array1<f64>,
    bend_slope: Array1<f64>,
    /// `XᵀWX + S`, which the mode moves by.
    inner: std::sync::OnceLock<Arc<DenseSpectralOperator>>,
}

/// How the bend `C = Xᵀdiag(W − w)X` moves with the coordinates beside the strengths.
pub(super) enum BendMotion {
    /// There are none.
    Strengths,
    /// The shape of the link: `∂(W − w)/∂θ` of each parameter.
    Shape(Vec<Array1<f64>>),
    /// The design.
    Design(Arc<TauGeometry>),
}

impl ExpectedCurvature {
    /// The derivatives of `XᵀwX` along the mode, with the bend's share in the second mode response.
    pub(super) fn derivatives(
        self: &Arc<Self>,
        x: &DesignMatrix,
        motion: BendMotion,
    ) -> SinglePredictorGlmDerivatives {
        let (rows, design) = (Arc::clone(self), x.clone());
        let mode_response_rhs: ModeResponseRhsCorrectionFn = Arc::new(move |ext_i, ext_j, v_i, v_j| {
            rows.mode_response_rhs(&design, &motion, [(ext_i, v_i), (ext_j, v_j)])
        });
        SinglePredictorGlmDerivatives {
            c_array: self.slope.clone(),
            d_array: Some(self.curvature.clone()),
            x_transformed: x.clone(),
            mode_response_rhs: Some(mode_response_rhs),
        }
    }

    /// `Ċⱼvᵢ + ∂ᵢC·vⱼ`, where `Ċⱼ` follows the mode, `β̇ⱼ = −vⱼ`.
    fn mode_response_rhs(
        &self,
        x: &DesignMatrix,
        motion: &BendMotion,
        [(ext_i, v_i), (ext_j, v_j)]: [(Option<usize>, &Array1<f64>); 2],
    ) -> Result<Array1<f64>, String> {
        let (eta_i, eta_j) = (x.matrixvectormultiply(v_i), x.matrixvectormultiply(v_j));
        let mut under_x = -(&self.bend_slope * &eta_i * &eta_j);
        let mut moved_rows = Array1::<f64>::zeros(v_i.len());
        for (ext, v, eta) in [(ext_j, v_i, &eta_i), (ext_i, v_j, &eta_j)] {
            let Some(ext) = ext else { continue };
            match motion {
                BendMotion::Strengths => {
                    return Err(format!(
                        "coordinate {ext} of a learned link's fit came without its motion"
                    ));
                }
                BendMotion::Shape(partials) => {
                    let partial = partials
                        .get(ext)
                        .ok_or_else(|| format!("the link has no shape parameter {ext}"))?;
                    under_x += &(partial * eta);
                }
                BendMotion::Design(geometry) => {
                    under_x += &(&self.bend_slope * &geometry.directions[ext].eta_tau * eta);
                    under_x += &(&self.bend * &geometry.forward(ext, v)?);
                    moved_rows += &geometry.transpose(ext, &(&self.bend * eta))?;
                }
            }
        }
        Ok(moved_rows + x.transpose_vector_multiply(&under_x))
    }
}

impl<'a> RemlState<'a> {
    /// Whether the link has shape parameters, searched here or held.
    pub(crate) fn link_has_shape(&self) -> bool {
        self.runtime_sas_link_state.is_some()
            || self.runtime_mixture_link_state.as_ref().is_some_and(|mix| !mix.rho.is_empty())
    }

    /// The curvature the criterion prices at this mode, `None` for a link without a shape.
    pub(super) fn expected_curvature_at_mode(
        &self,
        pirls_result: &PirlsResult,
    ) -> Result<Option<Arc<ExpectedCurvature>>, EstimationError> {
        if !self.link_has_shape() {
            return Ok(None);
        }
        let link = self.runtime_inverse_link();
        let eta = &pirls_result.final_eta;
        let rows = crate::pirls::par_certified_rows(eta.len(), |row| {
            let prior = self.weights[row];
            if prior == 0.0 {
                return Ok([0.0; 3]);
            }
            let (w, slope, curvature, _, _) =
                crate::mixture_link::fisher_weight_jet5_for_inverse_link(&link, eta[row])?;
            let jet = [w, slope, curvature].map(|value| prior * value);
            let quantities =
                ["expected weight", "d(expected weight)/deta", "d2(expected weight)/deta2"];
            match quantities.into_iter().zip(jet).find(|(_, value)| !value.is_finite()) {
                Some((quantity, value)) => Err(EstimationError::pirls_row_geometry_unrepresentable(
                    row, quantity, eta[row], value,
                )),
                None => Ok(jet),
            }
        })?;
        let column = |k: usize| rows.iter().map(|jet| jet[k]).collect::<Array1<f64>>();
        let [weight, slope, curvature] = [0, 1, 2].map(column);
        let (observed, observed_slope, _) = self.hessian_surface_arrays(pirls_result)?;
        Ok(Some(Arc::new(ExpectedCurvature {
            bend: observed - &weight,
            bend_slope: observed_slope - &slope,
            weight,
            slope,
            curvature,
            inner: std::sync::OnceLock::new(),
        })))
    }

    /// `XᵀwX + Σ λₖSₖ` in the original basis.
    pub(super) fn expected_hessian(
        &self,
        expected: &ExpectedCurvature,
        penalties: &[CanonicalPenalty],
        lambdas: &[f64],
    ) -> Result<Array2<f64>, EstimationError> {
        let mut hessian = FiniteSignedWeightsView::try_from_array(&expected.weight)
            .and_then(|weight| self.x().xt_diag_x_signed_op(weight))
            .map_err(EstimationError::InvalidInput)?;
        for (penalty, &lambda) in penalties.iter().zip(lambdas) {
            penalty.accumulate_weighted(&mut hessian, lambda);
        }
        Ok(hessian)
    }

    /// `XᵀWX + S` at `bundle`'s point, decomposed once.
    pub(super) fn learned_link_inner_operator(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        expected: &ExpectedCurvature,
        penalty_rank: usize,
    ) -> Result<Arc<DenseSpectralOperator>, EstimationError> {
        if let Some(operator) = expected.inner.get() {
            return Ok(Arc::clone(operator));
        }
        let pirls_result = bundle.pirls_result.as_ref();
        let hessian = self.bundle_matrix_in_original_basis(pirls_result, bundle.h_total.as_ref());
        let (operator, _) = self.identified_operator(
            rho,
            bundle,
            &hessian,
            pirls_result.finalweights.view(),
            penalty_rank,
        )?;
        Ok(Arc::clone(expected.inner.get_or_init(|| Arc::new(operator))))
    }

    /// The determinant of the coefficients no penalty reaches, `None` where the penalties reach all.
    /// `hessian_rank` counts the directions of `XᵀwX + S` that the criterion prices, so that a
    /// coefficient no row sees is in neither determinant.
    pub(super) fn free_curvature(
        &self,
        pirls_result: &PirlsResult,
        expected: &ExpectedCurvature,
        hessian_rank: usize,
        penalty_rank: usize,
    ) -> Result<Option<Arc<FreeCurvature>>, EstimationError> {
        let split = pirls_result.reparam_result.null_split();
        let Some(basis) = split.basis(PenaltyFrame::Original) else {
            return Ok(None);
        };
        let mut rows = Array2::<f64>::zeros((self.x().nrows(), basis.ncols()));
        for (mut image, direction) in rows.columns_mut().into_iter().zip(basis.columns()) {
            image.assign(&self.x().matrixvectormultiply(&direction.to_owned()));
        }
        let curvature = DenseSpectralOperator::from_symmetric_with_structural_rank(
            &super::assembly::xt_diag_x_dense(&rows, &expected.weight),
            hessian_rank.saturating_sub(penalty_rank).min(basis.ncols()),
        )
        .map_err(|error| {
            EstimationError::InvalidInput(format!("the unpenalized coefficients' curvature: {error}"))
        })?;
        Ok(Some(Arc::new(FreeCurvature::new(basis, &curvature))))
    }

    /// Make `XᵀwX + S` the curvature `assembly` prices, and `XᵀWX + S` the one its mode moves by.
    pub(super) fn price_expected_curvature(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        expected: &Arc<ExpectedCurvature>,
        penalty_rank: usize,
        assembly: &mut super::assembly::InnerAssembly<'_>,
    ) -> Result<(), EstimationError> {
        let inner = self.learned_link_inner_operator(rho, bundle, expected, penalty_rank)?;
        let hessian_rank = assembly.hessian_op.active_rank();
        assembly.free_curvature = self.free_curvature(
            bundle.pirls_result.as_ref(),
            expected,
            hessian_rank,
            penalty_rank,
        )?;
        assembly.mode_response_op = Some(inner);
        assembly.deriv_provider =
            Some(Box::new(expected.derivatives(self.x(), BendMotion::Strengths)));
        Ok(())
    }
}
