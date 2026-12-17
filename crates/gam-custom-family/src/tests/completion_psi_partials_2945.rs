//! gam#2930, gam#2945: the Jeffreys completion's second ψ partial and its mixed ψ-β partial in
//! the outer Hessian.
//!
//! The family owns one ψ, which rescales its rows. With every partial supplied, the outer Hessian
//! is the derivative of the outer gradient. A family that supplies zero for one of the two
//! partials must fail the same comparison, or the comparison could not see that partial missing.
use super::*;

/// The completion partial a [`ScaledRows`] family supplies as zero.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Withheld {
    PsiPair,
    PsiBeta,
}

/// `−ℓ = Σ_r s_r·(e^{η_r} + η_r²) − y_r η_r` with `s_r = e^{c_r ψ}`. From the third on, every
/// η-derivative of a row is `s_r·e^{η_r}`, and every ψ-derivative multiplies by `c_r`.
#[derive(Clone)]
struct ScaledRows {
    psi: f64,
    withheld: Option<Withheld>,
}

impl ScaledRows {
    fn response() -> Array1<f64> {
        array![2.0, 0.5, 1.0]
    }

    /// `∂_ψ^order s`.
    fn scale(&self, order: i32) -> Array1<f64> {
        array![0.7, -0.4, 0.3].mapv(|rate: f64| rate.powi(order) * (rate * self.psi).exp())
    }

    fn gram(weights: &Array1<f64>) -> Array2<f64> {
        let design = MovingCompletionFamily::design();
        design.t().dot(&(&design * &weights.view().insert_axis(ndarray::Axis(1))))
    }

    /// The row weights of `∂_ψ^order` of the curvature's derivative along the directions `along`.
    fn moved(&self, order: i32, eta: &Array1<f64>, along: &[&Array1<f64>]) -> Array1<f64> {
        let design = MovingCompletionFamily::design();
        along.iter().fold(self.scale(order) * eta.mapv(f64::exp), |weights, direction| {
            weights * design.dot(*direction)
        })
    }

    /// The matrix of [`Self::moved`] with one more direction, for every coefficient axis.
    fn moved_axes(
        &self,
        order: i32,
        eta: &Array1<f64>,
        along: &[&Array1<f64>],
    ) -> Vec<Array2<f64>> {
        let weights = self.moved(order, eta, along);
        let design = MovingCompletionFamily::design();
        design.columns().into_iter().map(|axis| Self::gram(&(&weights * &axis))).collect()
    }

    /// The matrix of [`Self::moved`] with two more directions, contracted with `weight`, for
    /// every pair of coefficient axes.
    fn moved_trace(
        &self,
        order: i32,
        eta: &Array1<f64>,
        weight: &Array2<f64>,
        along: &[&Array1<f64>],
    ) -> Array2<f64> {
        let design = MovingCompletionFamily::design();
        let contracted: Array1<f64> =
            design.rows().into_iter().map(|row| row.dot(&weight.dot(&row))).collect();
        Self::gram(&(self.moved(order, eta, along) * contracted))
    }

    /// `∂_ψ^order` of `−ℓ` for `order ≥ 1`, with its score and its curvature.
    fn psi_terms(&self, order: i32, eta: &Array1<f64>) -> (f64, Array1<f64>, Array2<f64>) {
        let (scale, exp) = (self.scale(order), eta.mapv(f64::exp));
        (
            scale.dot(&(&exp + &(eta * eta))),
            MovingCompletionFamily::design().t().dot(&(&scale * &(&exp + &(eta * 2.0)))),
            Self::gram(&(&scale * &(&exp + 2.0))),
        )
    }
}

impl CustomFamily for ScaledRows {
    /// The block is penalized, and the prior is what the test reads.
    fn jeffreys_span_basis(&self) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(Array2::eye(2)))
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let eta = &block_states[0].eta;
        let (scale, exp) = (self.scale(0), eta.mapv(f64::exp));
        let score = Self::response() - &scale * &(&exp + &(eta * 2.0));
        let working_weights = &scale * &(&exp + 2.0);
        Ok(FamilyEvaluation {
            log_likelihood: Self::response().dot(eta) - scale.dot(&(&exp + &(eta * eta))),
            blockworking_sets: vec![BlockWorkingSet::Diagonal {
                working_response: eta + &(score / &working_weights),
                working_weights,
            }],
        })
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    fn diagonalworking_weights_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        d_eta: &Array1<f64>,
    ) -> Result<Option<Array1<f64>>, String> {
        Ok(Some(self.moved(0, &block_states[block_idx].eta, &[]) * d_eta))
    }

    fn exact_newton_joint_hessiansecond_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        u: &Array1<f64>,
        v: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        Ok(Some(Self::gram(&self.moved(0, &block_states[0].eta, &[u, v]))))
    }

    fn joint_jeffreys_term_required(&self) -> bool {
        true
    }

    fn joint_jeffreys_information_contracted_trace_hessian_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: &Array2<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_specs_consistent(specs, "scaled-rows contracted trace");
        Ok(Some(self.moved_trace(0, &block_states[0].eta, weight, &[])))
    }

    fn jeffreys_third_information_derivative(
        &self,
    ) -> Option<&dyn JeffreysThirdInformationDerivative> {
        Some(self)
    }

    fn jeffreys_completion_outer_derivatives(
        &self,
    ) -> Option<&dyn JeffreysCompletionOuterDerivatives> {
        Some(self)
    }

    fn exact_newton_joint_psi_workspace(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
    ) -> Result<Option<Arc<dyn ExactNewtonJointPsiWorkspace>>, String> {
        assert_specs_consistent(specs, "scaled-rows psi workspace");
        assert_psi_axis_in_layout(hyper_layout, 0, "scaled-rows psi workspace");
        Ok(Some(Arc::new(ScaledRowsPsi {
            family: self.clone(),
            eta: block_states[0].eta.clone(),
        })))
    }

    fn exact_newton_joint_psi_workspace_for_first_order_terms(&self) -> bool {
        true
    }
}

impl JeffreysThirdInformationDerivative for ScaledRows {
    fn third_directional_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        assert_specs_consistent(specs, "scaled-rows third derivative");
        Ok(Some(self.moved_axes(0, &block_states[0].eta, &[d_beta_u_flat, d_beta_v_flat])))
    }
}

impl JeffreysCompletionOuterDerivatives for ScaledRows {
    fn contracted_trace_hessian_directional(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: &Array2<f64>,
        d_beta_u_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_specs_consistent(specs, "scaled-rows directional contracted trace");
        Ok(Some(self.moved_trace(0, &block_states[0].eta, weight, &[d_beta_u_flat])))
    }

    fn contracted_trace_hessian_second_directional(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: &Array2<f64>,
        d_beta_u_flat: &Array1<f64>,
        d_beta_w_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_specs_consistent(specs, "scaled-rows second contracted trace");
        let along = [d_beta_u_flat, d_beta_w_flat];
        Ok(Some(self.moved_trace(0, &block_states[0].eta, weight, &along)))
    }
}

struct ScaledRowsPsi {
    family: ScaledRows,
    eta: Array1<f64>,
}

impl ScaledRowsPsi {
    /// The trace contraction, or zero where the family withholds `partial`.
    fn trace_unless(
        &self,
        partial: Withheld,
        order: i32,
        weight: &Array2<f64>,
        along: &[&Array1<f64>],
    ) -> Array2<f64> {
        if self.family.withheld == Some(partial) {
            return Array2::zeros(weight.dim());
        }
        self.family.moved_trace(order, &self.eta, weight, along)
    }
}

impl ExactNewtonJointPsiWorkspace for ScaledRowsPsi {
    fn first_order_terms(
        &self,
        psi_index: usize,
    ) -> Result<Option<ExactNewtonJointPsiTerms>, String> {
        assert_eq!(psi_index, 0);
        let (objective_psi, score_psi, hessian_psi) = self.family.psi_terms(1, &self.eta);
        Ok(Some(ExactNewtonJointPsiTerms {
            objective_psi,
            score_psi,
            hessian_psi,
            hessian_psi_operator: None,
        }))
    }

    fn second_order_terms(
        &self,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<ExactNewtonJointPsiSecondOrderTerms>, String> {
        assert_eq!((psi_i, psi_j), (0, 0));
        let (objective_psi_psi, score_psi_psi, hessian_psi_psi) =
            self.family.psi_terms(2, &self.eta);
        Ok(Some(ExactNewtonJointPsiSecondOrderTerms {
            objective_psi_psi,
            score_psi_psi,
            hessian_psi_psi,
            hessian_psi_psi_operator: None,
        }))
    }

    fn hessian_directional_derivative(
        &self,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<DriftDerivResult>, String> {
        assert_eq!(psi_index, 0);
        let weights = self.family.moved(1, &self.eta, &[d_beta_flat]);
        Ok(Some(DriftDerivResult::Dense(ScaledRows::gram(&weights))))
    }

    fn hessian_second_directional_derivative_all_beta_axes(
        &self,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        assert_eq!(psi_index, 0);
        Ok(Some(self.family.moved_axes(1, &self.eta, &[d_beta_flat])))
    }

    fn second_order_hessian_directional_derivative_all_beta_axes(
        &self,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        assert_eq!((psi_i, psi_j), (0, 0));
        Ok(Some(self.family.moved_axes(2, &self.eta, &[])))
    }

    fn contracted_trace_hessian_psi_axes(&self) -> Result<Vec<usize>, String> {
        Ok(vec![0])
    }

    fn contracted_trace_hessian_psi(
        &self,
        psi_index: usize,
        weight: &Array2<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_eq!(psi_index, 0);
        Ok(Some(self.family.moved_trace(1, &self.eta, weight, &[])))
    }

    fn contracted_trace_hessian_psi_directional(
        &self,
        psi_index: usize,
        weight: &Array2<f64>,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_eq!(psi_index, 0);
        Ok(Some(self.trace_unless(Withheld::PsiBeta, 1, weight, &[d_beta_flat])))
    }

    fn contracted_trace_hessian_psi_pair(
        &self,
        psi_i: usize,
        psi_j: usize,
        weight: &Array2<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_eq!((psi_i, psi_j), (0, 0));
        Ok(Some(self.trace_unless(Withheld::PsiPair, 2, weight, &[])))
    }
}

#[test]
fn the_outer_hessian_needs_both_psi_partials_of_the_completion_2945() {
    let mut spec = default_diagonal_exact_hook_spec();
    spec.initial_beta = Some(Array1::zeros(2));
    let specs = [spec];
    let options = BlockwiseFitOptions {
        inner_tol: 1e-11,
        ..BlockwiseFitOptions::default()
    };
    // `θ = (ρ, ψ)`.
    let theta = array![0.3, 0.2];
    let evaluate = |theta: &Array1<f64>, withheld: Option<Withheld>, mode: EvalMode| {
        let layout = CustomFamilyHyperLayout::new(vec![Vec::new()], vec![0], array![theta[1]])
            .expect("one explicit family axis");
        let at = evaluate_custom_family_joint_hyper(
            &ScaledRows { psi: theta[1], withheld },
            &specs,
            &options,
            &array![theta[0]],
            &layout,
            None,
            mode,
        )
        .expect("scaled-rows outer evaluation");
        assert!(at.inner_converged, "the inner mode must converge at {theta}");
        at
    };

    // Central differences of the gradient at h, 2h and 4h. The reference is their Richardson
    // extrapolation. Its bar is four times its disagreement with the extrapolation one octave
    // coarser, plus 1e-9 of the reference for a coincidentally small disagreement.
    let central = |column: usize, width: f64| {
        let gradient = |shift: f64| {
            let mut moved = theta.clone();
            moved[column] += shift;
            evaluate(&moved, None, EvalMode::ValueAndGradient).gradient
        };
        (gradient(width) - gradient(-width)) / (2.0 * width)
    };
    let mut reference = Array2::<f64>::zeros((2, 2));
    let mut bar = Array2::<f64>::zeros((2, 2));
    for column in 0..2 {
        let [fine, middle, wide] = [1e-4, 2e-4, 4e-4].map(|width| central(column, width));
        let best = (&fine * 4.0 - &middle) / 3.0;
        let coarse = (&middle * 4.0 - &wide) / 3.0;
        let error = (&best - &coarse).mapv(f64::abs) * 4.0 + best.mapv(f64::abs) * 1e-9;
        reference.column_mut(column).assign(&best);
        bar.column_mut(column).assign(&error);
    }

    // The outer Hessian's distance from the reference in bars.
    let distance = |withheld: Option<Withheld>| {
        let hessian = evaluate(&theta, withheld, EvalMode::ValueGradientHessian)
            .outer_hessian
            .materialize_dense()
            .expect("the outer Hessian materializes")
            .expect("the criterion publishes an outer Hessian");
        let distance = (&hessian - &reference).mapv(f64::abs) / &bar;
        eprintln!("[2945] withheld={withheld:?} hessian={hessian} distance in bars={distance}");
        distance
    };
    eprintln!("[2945] reference={reference} bar={bar}");
    let complete = distance(None);
    assert!(
        complete.iter().all(|distance| *distance <= 1.0),
        "the complete outer Hessian is not the derivative of the gradient: {complete}"
    );
    for withheld in [Withheld::PsiPair, Withheld::PsiBeta] {
        let distance = distance(Some(withheld));
        assert!(
            distance[[1, 1]] > 1.0,
            "the comparison does not see {withheld:?} missing: {distance}"
        );
    }
}
