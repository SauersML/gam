//! Derivatives of a family's joint log-likelihood terms along the hyperparameters `ψ` that move its
//! design, and the workspace that computes them.
//!
//! All of them are taken at fixed β. `total` is the number of joint coefficients. An information
//! matrix `H` comes dense or as a [`HyperOperator`].

use crate::{DriftDerivResult, HyperOperator};
use ndarray::{Array1, Array2};
use std::sync::Arc;

/// Along one ψ coordinate: the derivative of the objective, of its β-gradient (length `total`) and
/// of its β-Hessian, which is the operator where there is one and the dense matrix otherwise.
#[derive(Clone)]
pub struct ExactNewtonJointPsiTerms {
    pub objective_psi: f64,
    pub score_psi: Array1<f64>,
    pub hessian_psi: Array2<f64>,
    pub hessian_psi_operator: Option<Arc<dyn HyperOperator>>,
}

impl std::fmt::Debug for ExactNewtonJointPsiTerms {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExactNewtonJointPsiTerms")
            .field("objective_psi", &self.objective_psi)
            .field("score_psi", &self.score_psi)
            .field("hessian_psi", &self.hessian_psi)
            .field(
                "hessian_psi_operator",
                &self.hessian_psi_operator.as_ref().map(|_| "<operator>"),
            )
            .finish()
    }
}

impl ExactNewtonJointPsiTerms {
    pub fn zeros(total: usize) -> Self {
        Self {
            objective_psi: 0.0,
            score_psi: Array1::zeros(total),
            hessian_psi: Array2::zeros((total, total)),
            hessian_psi_operator: None,
        }
    }
}

#[derive(Clone)]
pub struct ExactNewtonJointPsiSecondOrderTerms {
    pub objective_psi_psi: f64,
    pub score_psi_psi: Array1<f64>,
    pub hessian_psi_psi: Array2<f64>,
    pub hessian_psi_psi_operator: Option<Arc<dyn HyperOperator>>,
}

/// The second-order ψ terms summed along one outer direction, for a matrix-free product with the
/// profiled outer Hessian (#740).
///
/// With the direction's ψ-weights `α` and the combined ψ-direction `ψ(α) = Σ_j α_j ψ_j`,
///
/// ```text
///   objective[i] = Σ_j α_j V_{ψ_i ψ_j}
///   score[i]     = Σ_j α_j g_{ψ_i ψ_j}          (a p-vector per output row i)
///   hessian[i]   = Σ_j α_j D²_β H_L[ψ_i, ψ_j]
///                = D²_β H_L[ψ_i, ψ(α)]            (bilinearity)
/// ```
///
/// One pass over the rows per pair would cost `K²·n`. Every output row shares the second leg
/// `ψ(α)`, so a family can produce all of them in one pass, with the first legs `ψ_i` as a batch of
/// columns.
///
/// The ψ coordinates are in the order of [`ExactNewtonJointPsiWorkspace::second_order_terms`].
/// `hessian[i]` includes the block-local penalty motion `S_{ψ_i ψ_j}` that the family folds in, as
/// the per-pair `hessian_psi_psi` does.
pub struct ExactNewtonJointPsiSecondOrderContracted {
    /// One scalar per ψ coordinate.
    pub objective: Array1<f64>,
    /// `psi_dim × total`.
    pub score: Array2<f64>,
    /// One matrix per ψ coordinate.
    pub hessian: Vec<DriftDerivResult>,
}

/// Contracts, for every ψ axis, the tensor `{∂_ψ Hdot[e_a]}_a` of
/// [`ExactNewtonJointPsiWorkspace::hessian_directional_derivatives_all_beta_axes`] in one pass over
/// the rows, without forming it.
pub trait ExactNewtonJointPsiAxisContractions {
    /// For ψ axis `i`, `(kernel_contractions, mixed_contractions)` with
    /// `kernel_contractions[[a, b]] = ⟨∂_ψᵢ Hdot[e_a], K_b⟩` and
    /// `mixed_contractions[a] = ⟨∂_ψᵢ Hdot[e_a], mixed_weights[i]⟩`.
    ///
    /// `kernels` gives the symmetric `K_b`; only a pass that runs calls it. Every weight must be
    /// symmetric. `None` means the pass does not cover this point's axes, and the caller forms the
    /// tensors.
    fn hessian_all_beta_axes_contractions(
        &self,
        kernels: &dyn Fn() -> Vec<Array2<f64>>,
        mixed_weights: &[Array2<f64>],
    ) -> Result<Option<Vec<(Array2<f64>, Array1<f64>)>>, String>;
}

/// The ψ derivatives of one family at one point. `None` from a method means the workspace has no
/// such form and the caller takes its more general path.
pub trait ExactNewtonJointPsiWorkspace: Send + Sync {
    fn first_order_terms(
        &self,
        psi_index: usize,
    ) -> Result<Option<ExactNewtonJointPsiTerms>, String> {
        // A workspace that computes all axes in one pass answers for a single index out of that
        // batch.
        let Some(all) = self.first_order_terms_all()? else {
            return Ok(None);
        };
        let materialized = all.len();
        match all.into_iter().nth(psi_index) {
            Some(terms) => Ok(Some(terms)),
            None => Err(format!(
                "ExactNewtonJointPsiWorkspace: psi index {psi_index} is out of range for the \
                 {materialized} axes this workspace materialized"
            )),
        }
    }

    fn first_order_terms_all(&self) -> Result<Option<Vec<ExactNewtonJointPsiTerms>>, String> {
        Ok(None)
    }

    fn second_order_terms(
        &self,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<ExactNewtonJointPsiSecondOrderTerms>, String>;

    /// The second-order ψ terms summed along `α`, the ψ part (length `psi_dim`) of one outer
    /// direction; see [`ExactNewtonJointPsiSecondOrderContracted`] (#740).
    ///
    /// Overriding it only saves passes over the rows: the result must equal the sum of the
    /// [`Self::second_order_terms`]. `None` keeps the per-pair passes.
    fn second_order_terms_contracted(
        &self,
        _: &[f64],
    ) -> Result<Option<ExactNewtonJointPsiSecondOrderContracted>, String> {
        Ok(None)
    }

    fn hessian_directional_derivative(
        &self,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<DriftDerivResult>, String>;

    /// The ψ-Hessian's derivative along each joint coefficient axis, in coefficient order. A
    /// workspace that streams rows can override this with a single pass.
    fn hessian_directional_derivatives_all_beta_axes(
        &self,
        psi_index: usize,
        total: usize,
    ) -> Result<Option<Vec<DriftDerivResult>>, String> {
        per_axis_psi_hessian_directional_derivatives(self, psi_index, total)
    }

    /// This workspace's one-pass contraction of every ψ axis's coefficient-axis tensor, if it has
    /// one.
    fn all_beta_axes_contractions(&self) -> Option<&dyn ExactNewtonJointPsiAxisContractions> {
        None
    }

    /// `{D_beta_axis D_beta_direction D_psi H}`, under this workspace's row measure.
    fn hessian_second_directional_derivative_all_beta_axes(
        &self,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        Err(format!("exact third information derivatives are unavailable for psi axis {psi_index} and coefficient direction of length {}", d_beta_flat.len()))
    }

    /// `{D_beta_axis D_psi_i D_psi_j H}`, under this workspace's row measure.
    fn second_order_hessian_directional_derivative_all_beta_axes(
        &self,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        Err(format!("exact third information derivatives are unavailable for psi pair ({psi_i}, {psi_j})"))
    }
    /// The ψ axes on which [`Self::contracted_trace_hessian_psi`] and its directional and pair
    /// forms work (#2930).
    fn contracted_trace_hessian_psi_axes(&self) -> Result<Vec<usize>, String> {
        Ok(Vec::new())
    }
    /// `{⟨W, D_psi D_beta_a D_beta_b H⟩}` for every pair of coefficient axes, under this
    /// workspace's row measure: the explicit ψ derivative of the contracted trace Hessian, which
    /// the ψ drift of a priced Jeffreys completion reads. Only for the axes of
    /// [`Self::contracted_trace_hessian_psi_axes`].
    fn contracted_trace_hessian_psi(
        &self,
        psi_index: usize,
        weight: &Array2<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        Err(format!(
            "a one-pass contracted trace Hessian derivative is unavailable for psi axis {psi_index} with a {:?} weight",
            weight.dim()
        ))
    }
    /// `{⟨W, D_psi D_beta_v D_beta_a D_beta_b H⟩}`: the derivative of
    /// [`Self::contracted_trace_hessian_psi`] along the coefficient direction `v`, on the same
    /// axes.
    fn contracted_trace_hessian_psi_directional(
        &self,
        psi_index: usize,
        weight: &Array2<f64>,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        Err(format!(
            "a one-pass directional contracted trace Hessian derivative is unavailable for psi axis {psi_index} with a {:?} weight and a direction of length {}",
            weight.dim(),
            d_beta_flat.len()
        ))
    }
    /// `{⟨W, D_psi_i D_psi_j D_beta_a D_beta_b H⟩}`: the derivative of
    /// [`Self::contracted_trace_hessian_psi`] along a second ψ axis; both must be among its axes.
    fn contracted_trace_hessian_psi_pair(
        &self,
        psi_i: usize,
        psi_j: usize,
        weight: &Array2<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        Err(format!(
            "a one-pass contracted trace Hessian pair derivative is unavailable for psi pair ({psi_i}, {psi_j}) with a {:?} weight",
            weight.dim()
        ))
    }
}

/// The coefficient-axis tensor from one directional derivative per axis; `None` as soon as one axis
/// has none.
pub fn per_axis_psi_hessian_directional_derivatives(
    workspace: &(impl ExactNewtonJointPsiWorkspace + ?Sized),
    psi_index: usize,
    total: usize,
) -> Result<Option<Vec<DriftDerivResult>>, String> {
    let mut axes = Vec::with_capacity(total);
    let mut direction = Array1::<f64>::zeros(total);
    for axis in 0..total {
        direction[axis] = 1.0;
        let Some(derivative) = workspace.hessian_directional_derivative(psi_index, &direction)?
        else {
            return Ok(None);
        };
        axes.push(derivative);
        direction[axis] = 0.0;
    }
    Ok(Some(axes))
}
