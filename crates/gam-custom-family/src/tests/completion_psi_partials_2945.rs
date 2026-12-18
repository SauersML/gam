//! The outer Hessian of a family with a Jeffreys term and one ψ that rescales its rows is the
//! derivative of the outer gradient. Along ψ it reads two partials of the completion, the second one
//! in ψ and the mixed one in ψ and β (#2930, #2945).
use super::*;

/// `−ℓ = Σ_r s_r·(e^{η_r} + η_r²) − y_r η_r` with `s_r = e^{c_r ψ}`. From the third on, every
/// η-derivative of a row is `s_r·e^{η_r}`, and every ψ-derivative multiplies by `c_r`.
#[derive(Clone)]
struct ScaledRows {
    psi: f64,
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

    /// Axis by axis, where a family with rows contracts them.
    fn traced_axis_derivatives(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        basis: ndarray::ArrayView2<'_, f64>,
        weights: &Array2<f64>,
        directions: &Array2<f64>,
    ) -> Result<Option<(Array1<f64>, Array2<f64>)>, String> {
        assert_specs_consistent(specs, "scaled-rows traced derivatives");
        let met = |along: &[&Array1<f64>]| {
            let axes = self.moved_axes(0, &block_states[0].eta, along);
            let rows = jeffreys_rotated_axis_rows(&axes, basis).expect("the axes in the basis");
            (weights * &rows).sum()
        };
        let units = [array![1.0, 0.0], array![0.0, 1.0]];
        let columns: Vec<Array1<f64>> =
            directions.columns().into_iter().map(|column| column.to_owned()).collect();
        let count = columns.len();
        Ok(Some((
            units.iter().map(|unit| met(&[unit])).collect(),
            Array2::from_shape_fn((count, count), |(k, l)| met(&[&columns[k], &columns[l]])),
        )))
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
        Ok(Some(self.family.moved_trace(1, &self.eta, weight, &[d_beta_flat])))
    }

    fn contracted_trace_hessian_psi_pair(
        &self,
        psi_i: usize,
        psi_j: usize,
        weight: &Array2<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_eq!((psi_i, psi_j), (0, 0));
        Ok(Some(self.family.moved_trace(2, &self.eta, weight, &[])))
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
    let evaluate = |theta: &Array1<f64>, mode: EvalMode| {
        let layout = CustomFamilyHyperLayout::new(vec![Vec::new()], vec![0], array![theta[1]])
            .expect("one explicit family axis");
        let at = evaluate_custom_family_joint_hyper(
            &ScaledRows { psi: theta[1] },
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
            evaluate(&moved, EvalMode::ValueAndGradient).gradient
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

    let hessian = evaluate(&theta, EvalMode::ValueGradientHessian)
        .outer_hessian
        .expect("the criterion publishes an outer Hessian");
    let distance = (&hessian - &reference).mapv(f64::abs) / &bar;
    assert!(
        distance.iter().all(|distance| *distance <= 1.0),
        "the outer Hessian {hessian} is {distance} bars from the gradient's derivative {reference}"
    );
}

/// What the outer Hessian reads from the prior for a pair of responses is the trace of the drift it
/// doesn't form.
#[test]
fn the_traces_of_the_prior_are_those_of_its_drifts() {
    let specs = [default_diagonal_exact_hook_spec()];
    let beta = array![0.3, -0.2];
    let eta = MovingCompletionFamily::design().dot(&beta);
    let states = [ParameterBlockState { beta, eta }];
    let prior = OuterJeffreys::at(&ScaledRows { psi: 0.2 }, &states, &specs)
        .expect("the prior evaluates")
        .expect("three rows leave the prior something to do");
    let factor = array![[0.8, -0.3], [0.2, 1.1]];
    let (v, w) = (array![0.6, -0.9], array![0.4, 0.7]);
    let triples = [
        (v.clone(), v.clone(), array![0.2, 0.5]),
        (v.clone(), w.clone(), array![-0.7, 0.3]),
        (w.clone(), w.clone(), array![0.0, 0.0]),
    ];
    let traces = prior
        .calculus
        .second_traces(&factor, &triples)
        .expect("the traces evaluate")
        .expect("the family contracts its derivatives");
    for ((v, w, second), found) in triples.iter().zip(traces) {
        let along = prior.calculus.first(std::slice::from_ref(second), false).expect("a drift");
        let both = prior.calculus.second(&[(v.clone(), w.clone())], false).expect("a drift");
        let expected = (&factor * &(&along[0] + &both[0]).dot(&factor)).sum();
        assert!(expected.abs() > 1e-6, "a trace of {expected} shows nothing");
        assert!(
            (found - expected).abs() <= 1e-10 * (1.0 + expected.abs()),
            "the trace is {found} and the drift's is {expected}"
        );
    }
}
