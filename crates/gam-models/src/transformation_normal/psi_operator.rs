use super::*;
use gam_runtime::resource::RayonSafeOnce;
use gam_terms::basis::BasisError;
use std::ops::Range;

/// The derivatives of the CTN value design in the covariate hyperparameters.
/// Only the covariate factor of `response_i ⊗ ψ(x_i)` moves, so each one is the
/// same tensor design over `∂ψ` or `∂²ψ`.
pub(crate) struct TensorKroneckerPsiOperator {
    response_rows: Arc<Array2<f64>>,
    p_cov: usize,
    covariate_derivs: Vec<CustomFamilyBlockPsiDerivative>,
    first: Vec<RayonSafeOnce<Arc<Array2<f64>>>>,
}

/// Whether two covariate ψ-derivatives act on the same implicit second-design
/// operator, so that `∂²X/∂ψ_d∂ψ_e` is nonzero and has to come from it.
///
/// That is the case for two axes of one anisotropic group, and for an
/// isotropic block's own second derivative: such a block has no group id, so it
/// is recognized by the two global axis indices being equal (gam#1607). Two
/// distinct ungrouped blocks have different indices and no cross derivative.
fn same_implicit_operator(
    deriv_d: &CustomFamilyBlockPsiDerivative,
    deriv_e: &CustomFamilyBlockPsiDerivative,
    axis_d: usize,
    axis_e: usize,
) -> bool {
    deriv_d.implicit_group_id == deriv_e.implicit_group_id
        && (deriv_d.implicit_group_id.is_some() || axis_d == axis_e)
}

impl TensorKroneckerPsiOperator {
    fn new(
        family: &TransformationNormalFamily,
        covariate_derivs: &[CustomFamilyBlockPsiDerivative],
    ) -> Self {
        Self {
            response_rows: Arc::clone(&family.basis.value),
            p_cov: family.p_cov(),
            covariate_derivs: covariate_derivs.to_vec(),
            first: covariate_derivs
                .iter()
                .map(|_| RayonSafeOnce::new())
                .collect(),
        }
    }

    pub(crate) fn of(derivative: &CustomFamilyBlockPsiDerivative) -> Result<&Self, String> {
        derivative
            .implicit_operator
            .as_ref()
            .ok_or_else(|| "CTN psi derivative carries no operator".to_string())
            .and_then(Self::downcast)
    }

    pub(crate) fn downcast(
        operator: &Arc<dyn CustomFamilyPsiDerivativeOperator>,
    ) -> Result<&Self, String> {
        operator
            .as_any()
            .downcast_ref::<Self>()
            .ok_or_else(|| "CTN psi derivative is not a tensor operator".to_string())
    }

    fn covariate_deriv(&self, axis: usize) -> Result<&CustomFamilyBlockPsiDerivative, BasisError> {
        self.covariate_derivs.get(axis).ok_or_else(|| {
            BasisError::InvalidInput(format!(
                "tensor psi axis {axis} out of bounds for {} axes",
                self.covariate_derivs.len()
            ))
        })
    }

    fn is_covariate_shaped(&self, rows: &Array2<f64>) -> bool {
        rows.dim() == (self.response_rows.nrows(), self.p_cov)
    }

    fn first_axes_fit_budget(&self) -> bool {
        let policy = ResourcePolicy::default_library();
        let bytes = self
            .response_rows
            .nrows()
            .saturating_mul(self.p_cov)
            .saturating_mul(std::mem::size_of::<f64>());
        bytes <= policy.max_single_materialization_bytes
            && bytes.saturating_mul(self.covariate_derivs.len()) <= policy.max_operator_cache_bytes
    }

    /// `∂ψ(x_i)/∂ψ_axis` at every row, kept when all axes together fit the
    /// operator cache budget.
    pub(crate) fn covariate_first(&self, axis: usize) -> Result<Arc<Array2<f64>>, BasisError> {
        let deriv = self.covariate_deriv(axis)?;
        if let Some(rows) = self.first[axis].get() {
            return Ok(Arc::clone(rows));
        }
        let keep = self.first_axes_fit_budget();
        let rows = if self.is_covariate_shaped(&deriv.x_psi) {
            deriv.x_psi.clone()
        } else {
            let operator = deriv.implicit_operator.as_ref().ok_or_else(|| {
                BasisError::InvalidInput(format!("missing covariate psi operator for axis {axis}"))
            })?;
            match operator.as_materializable() {
                Some(dense) if keep => dense.materialize_first(deriv.implicit_axis)?,
                _ => operator
                    .row_chunk_first(deriv.implicit_axis, 0..self.response_rows.nrows())?,
            }
        };
        let rows = Arc::new(rows);
        Ok(if keep {
            Arc::clone(self.first[axis].get_or_compute(|| rows))
        } else {
            rows
        })
    }

    /// `∂²ψ(x_i)/∂ψ_d∂ψ_e` at every row, or `None` when it is identically zero.
    pub(crate) fn covariate_second(
        &self,
        axis_d: usize,
        axis_e: usize,
    ) -> Result<Option<Array2<f64>>, BasisError> {
        let deriv_d = self.covariate_deriv(axis_d)?;
        let deriv_e = self.covariate_deriv(axis_e)?;
        if let Some(operator) = deriv_d.implicit_operator.as_ref()
            && same_implicit_operator(deriv_d, deriv_e, axis_d, axis_e)
        {
            let (d, e) = (deriv_d.implicit_axis, deriv_e.implicit_axis);
            let rows = 0..self.response_rows.nrows();
            return if d == e {
                operator.row_chunk_second_diag(d, rows)
            } else {
                operator.row_chunk_second_cross(d, e, rows)
            }
            .map(Some);
        }
        Ok(deriv_d
            .x_psi_psi
            .as_ref()
            .and_then(|partners| partners.get(axis_e))
            .filter(|rows| self.is_covariate_shaped(rows))
            .cloned())
    }

    fn second_or_zero(&self, axis_d: usize, axis_e: usize) -> Result<Arc<Array2<f64>>, BasisError> {
        let rows = self.covariate_second(axis_d, axis_e)?;
        Ok(Arc::new(rows.unwrap_or_else(|| {
            Array2::zeros((self.response_rows.nrows(), self.p_cov))
        })))
    }

    fn lift(&self, covariate: &Arc<Array2<f64>>) -> Result<RowwiseKroneckerOperator, BasisError> {
        tensor_design(&self.response_rows, covariate).map_err(BasisError::InvalidInput)
    }

    fn lift_rows(&self, covariate: &Array2<f64>, rows: Range<usize>) -> Array2<f64> {
        dense_rowwise_kronecker(
            self.response_rows.slice(s![rows.clone(), ..]),
            covariate.slice(s![rows, ..]),
        )
    }
}

impl CustomFamilyPsiDerivativeOperator for TensorKroneckerPsiOperator {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn n_data(&self) -> usize {
        self.response_rows.nrows()
    }

    fn p_out(&self) -> usize {
        self.response_rows.ncols() * self.p_cov
    }

    fn transpose_mul(
        &self,
        axis: usize,
        v: &ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, BasisError> {
        let lifted = self.lift(&self.covariate_first(axis)?)?;
        Ok(lifted.apply_transpose(&v.to_owned()))
    }

    fn forward_mul(&self, axis: usize, u: &ArrayView1<'_, f64>) -> Result<Array1<f64>, BasisError> {
        let lifted = self.lift(&self.covariate_first(axis)?)?;
        Ok(lifted.apply(&u.to_owned()))
    }

    fn transpose_mul_second_diag(
        &self,
        axis: usize,
        v: &ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, BasisError> {
        self.transpose_mul_second_cross(axis, axis, v)
    }

    fn transpose_mul_second_cross(
        &self,
        axis_d: usize,
        axis_e: usize,
        v: &ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, BasisError> {
        let lifted = self.lift(&self.second_or_zero(axis_d, axis_e)?)?;
        Ok(lifted.apply_transpose(&v.to_owned()))
    }

    fn forward_mul_second_diag(
        &self,
        axis: usize,
        u: &ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, BasisError> {
        self.forward_mul_second_cross(axis, axis, u)
    }

    fn forward_mul_second_cross(
        &self,
        axis_d: usize,
        axis_e: usize,
        u: &ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, BasisError> {
        let lifted = self.lift(&self.second_or_zero(axis_d, axis_e)?)?;
        Ok(lifted.apply(&u.to_owned()))
    }

    fn row_chunk_first(&self, axis: usize, rows: Range<usize>) -> Result<Array2<f64>, BasisError> {
        Ok(self.lift_rows(self.covariate_first(axis)?.as_ref(), rows))
    }

    fn row_chunk_second_diag(
        &self,
        axis: usize,
        rows: Range<usize>,
    ) -> Result<Array2<f64>, BasisError> {
        self.row_chunk_second_cross(axis, axis, rows)
    }

    fn row_chunk_second_cross(
        &self,
        axis_d: usize,
        axis_e: usize,
        rows: Range<usize>,
    ) -> Result<Array2<f64>, BasisError> {
        Ok(self.lift_rows(self.second_or_zero(axis_d, axis_e)?.as_ref(), rows))
    }

    fn as_materializable(&self) -> Option<&dyn MaterializablePsiDerivativeOperator> {
        Some(self)
    }
}

impl MaterializablePsiDerivativeOperator for TensorKroneckerPsiOperator {
    fn materialize_first(&self, axis: usize) -> Result<Array2<f64>, BasisError> {
        self.row_chunk_first(axis, 0..self.n_data())
    }
}

/// Lift the covariate-side ψ derivatives to the tensor block.
///
/// Two kinds of penalty move with ψ, and each rate goes to its penalty's own
/// index:
///
/// * the covariate roughness `G_y ⊗ S_x(ψ)`, through `dS_x`;
/// * the response roughness `S_y ⊗ G_x(ψ)` with `G_x = Ψᵀ W Ψ`, through the
///   product rule on `Ψ`. Its second derivative has the cross term
///   `(∂_aΨ)ᵀ W ∂_jΨ` even for a pair of axes with no `∂²Ψ`.
///
/// The double-penalty ridge does not move.
pub fn build_tensor_psi_derivatives(
    family: &TransformationNormalFamily,
    covariate_psi_derivs: &[CustomFamilyBlockPsiDerivative],
) -> Result<Vec<CustomFamilyBlockPsiDerivative>, String> {
    let n_axes = covariate_psi_derivs.len();
    let g_resp = weighted_function_gram(
        family.basis.value.view(),
        family.weights.view(),
        family.p_resp(),
        "response",
    )?;
    let operator = Arc::new(TensorKroneckerPsiOperator::new(family, covariate_psi_derivs));
    let on_covariate = |index: usize, rate: Array2<f64>| {
        let left = g_resp.clone();
        (index, PenaltyMatrix::KroneckerFactored { left, right: rate })
    };
    let response_penalties = family
        .tensor_penalty_layout
        .response_indices()
        .map(|index| match &family.tensor_penalties[index] {
            PenaltyMatrix::KroneckerFactored { left, .. } => Ok((index, left)),
            _ => Err(format!("CTN tensor penalty {index} is not Kronecker-factored")),
        })
        .collect::<Result<Vec<_>, String>>()?;
    let on_response = |rate: &Array2<f64>| {
        response_penalties
            .iter()
            .map(|&(index, left)| {
                let (left, right) = (left.clone(), rate.clone());
                (index, PenaltyMatrix::KroneckerFactored { left, right })
            })
            .collect::<Vec<_>>()
    };
    let gram_rate = |left: &Array2<f64>, right: &Array2<f64>| {
        let product = fast_atb(left, &weight_rows(right, &family.weights));
        &product + &product.t()
    };

    let mut derivs = covariate_psi_derivs
        .iter()
        .enumerate()
        .map(|(axis, source)| {
            let mut deriv = CustomFamilyBlockPsiDerivative::new(
                None,
                Array2::zeros((0, 0)),
                Array2::zeros((0, 0)),
                None,
                None,
                None,
                None,
            );
            deriv.s_psi_penalty_components =
                match (&source.s_psi_penalty_components, &source.s_psi_components) {
                    (Some(rates), _) => Some(
                        rates
                            .iter()
                            .map(|(index, rate)| on_covariate(*index, rate.to_dense()))
                            .collect::<Vec<_>>(),
                    ),
                    (None, Some(rates)) => Some(
                        rates
                            .iter()
                            .map(|(index, rate)| on_covariate(*index, rate.matrix.clone()))
                            .collect(),
                    ),
                    (None, None) => None,
                };
            deriv.s_psi_psi_penalty_components = match (
                &source.s_psi_psi_penalty_components,
                &source.s_psi_psi_components,
            ) {
                (Some(partners), _) => Some(
                    partners
                        .iter()
                        .map(|rates| {
                            rates
                                .iter()
                                .map(|(index, rate)| on_covariate(*index, rate.to_dense()))
                                .collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>(),
                ),
                (None, Some(partners)) => Some(
                    partners
                        .iter()
                        .map(|rates| {
                            rates
                                .iter()
                                .map(|(index, rate)| on_covariate(*index, rate.matrix.clone()))
                                .collect()
                        })
                        .collect(),
                ),
                (None, None) => None,
            };
            let shared: Arc<dyn CustomFamilyPsiDerivativeOperator> = operator.clone();
            deriv.implicit_operator = Some(shared);
            deriv.implicit_axis = axis;
            deriv.implicit_group_id = Some(0);
            deriv
        })
        .collect::<Vec<_>>();
    if response_penalties.is_empty() {
        return Ok(derivs);
    }

    let base = family.covariate_rows.as_ref();
    for a in 0..n_axes {
        let moved_a = operator.covariate_first(a).map_err(|e| e.to_string())?;
        derivs[a]
            .s_psi_penalty_components
            .get_or_insert_with(Vec::new)
            .extend(on_response(&gram_rate(&moved_a, base)));
        for j in a..n_axes {
            let moved_j = operator.covariate_first(j).map_err(|e| e.to_string())?;
            let mut rate = gram_rate(&moved_a, &moved_j);
            if let Some(mixed) = operator.covariate_second(a, j).map_err(|e| e.to_string())? {
                rate += &gram_rate(&mixed, base);
            }
            let partners = if a == j { vec![(a, a)] } else { vec![(a, j), (j, a)] };
            for (row, partner) in partners {
                let rates = derivs[row]
                    .s_psi_psi_penalty_components
                    .get_or_insert_with(Vec::new);
                if rates.len() < n_axes {
                    rates.resize_with(n_axes, Vec::new);
                }
                rates[partner].extend(on_response(&rate));
            }
        }
    }
    Ok(derivs)
}

#[cfg(test)]
mod same_implicit_operator_gate_tests {
    //! gam#1607 (transformation-normal sibling): the ψψ second-design-derivative
    //! gate on the matrix-free implicit-operator path. The historical predicate
    //! `implicit_group_id.is_some() && ==` silently dropped an ISOTROPIC single-
    //! length-scale block's ψψ DIAGONAL (`group_id == None`) to zero — halving
    //! the ψψ outer-Hessian / LAML curvature and the Firth/Jeffreys `∂²_ψΦ` term.
    //! The isotropic operator's own second-diagonal *math* is FD-verified by the
    //! custom-family gate (`families_bms_joint_hessian_hvp_correction_tests`,
    //! gam#1607); these cases pin the routing decision that feeds it.
    use super::*;

    fn deriv(group: Option<usize>, implicit_axis: usize) -> CustomFamilyBlockPsiDerivative {
        let mut d = CustomFamilyBlockPsiDerivative::new(
            None,
            Array2::<f64>::zeros((0, 0)),
            Array2::<f64>::zeros((0, 0)),
            None,
            None,
            None,
            None,
        );
        d.implicit_group_id = group;
        d.implicit_axis = implicit_axis;
        d
    }

    #[test]
    fn isotropic_diagonal_is_the_same_operator() {
        // Group None + same global covariate-deriv index ⇒ the isotropic ψψ
        // self-second-derivative, which is genuinely nonzero and must route
        // through the operator (not fall through to the absent dense fallback).
        let iso = deriv(None, 0);
        assert!(
            same_implicit_operator(&iso, &iso, 0, 0),
            "isotropic ψψ diagonal must be treated as the same operator (gam#1607)"
        );
    }

    #[test]
    fn distinct_ungrouped_blocks_are_not_the_same_operator() {
        // Two SEPARATE isotropic blocks: both ungrouped, and even if their
        // within-operator implicit_axis collides, their GLOBAL indices differ,
        // so no spurious cross term may be synthesised.
        let a = deriv(None, 0);
        let b = deriv(None, 0);
        assert!(!same_implicit_operator(&a, &b, 0, 1));
    }

    #[test]
    fn anisotropic_group_diag_and_cross_share_the_operator() {
        // Unchanged from before the fix: aniso axes in one group share a
        // multi-length-scale operator (both Diag and Cross legs nonzero).
        let g0 = deriv(Some(0), 0);
        let g1 = deriv(Some(0), 1);
        assert!(same_implicit_operator(&g0, &g0, 0, 0), "aniso diagonal");
        assert!(same_implicit_operator(&g0, &g1, 0, 1), "aniso cross");
    }

    #[test]
    fn different_groups_are_distinct_operators() {
        let g0 = deriv(Some(0), 0);
        let g1 = deriv(Some(1), 0);
        assert!(!same_implicit_operator(&g0, &g1, 0, 2));
    }
}
