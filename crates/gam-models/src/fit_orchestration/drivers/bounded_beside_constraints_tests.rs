#[cfg(test)]
mod bounded_beside_constraints_tests {
    use super::*;
    use crate::custom_family::{CustomFamilyHyperLayout, evaluate_custom_family_joint_hyper};
    use gam_problem::EvalMode;
    use ndarray::array;

    /// The criterion of a bounded Gaussian fit whose first coefficient is held at zero by a
    /// constraint, along the log strength of a ridge and along `ln φ`: its slopes and curvatures
    /// are the differences of its values and slopes. The free first coefficient would be negative.
    #[test]
    fn the_criterion_beside_an_active_constraint_has_the_slope_of_its_values() {
        let rows = 24;
        let column = |rate: f64| {
            Array1::from_shape_fn(rows, |row| (rate * (row as f64 + 0.5)).sin())
        };
        let (held, bounded, ridge) = (column(0.7), column(1.9), column(3.1));
        let noise = column(5.3) * column(2.3) * 0.4;
        let y = &held * -0.15 + &bounded * 0.6 + &ridge * 0.5 + &noise;
        let mut x = Array2::<f64>::zeros((rows, 3));
        for (mut target, source) in x.columns_mut().into_iter().zip([&held, &bounded, &ridge]) {
            target.assign(source);
        }
        let prior = BoundedCoefficientPriorSpec::Beta { a: 2.0, b: 3.0 };
        let mut family = BoundedLinearFamily::new(
            gam_problem::GlmLikelihoodSpec::canonical(LikelihoodSpec::gaussian_identity()),
            y,
            Array1::ones(rows),
            x,
            Array1::zeros(rows),
            vec![BoundedLinearTermMeta::new(1, -1.0, 2.0, prior)],
            None,
        );
        family.jeffreys_armed = false;
        let specs = [ParameterBlockSpec {
            name: "eta".to_string(),
            design: family.free_design.clone(),
            offset: Array1::zeros(rows),
            penalties: vec![BlockwisePenalty::new(2..3, array![[1.0]]).to_penalty_matrix(3)],
            nullspace_dims: vec![0],
            initial_log_lambdas: array![0.0],
            initial_beta: Some(Array1::zeros(3)),
            jacobian_callback: Some(Arc::new(family.clone())),
            linear_constraints: Some(gam_solve::pirls::LinearInequalityConstraints {
                a: array![[1.0, 0.0, 0.0]],
                b: array![0.0],
            }),
            ..ParameterBlockSpec::defaults()
        }];
        let options = BlockwiseFitOptions { inner_tol: 1e-10, ..BlockwiseFitOptions::default() };
        let evaluate = |at: [f64; 2], mode: EvalMode| {
            let [log_strength, log_dispersion] = at;
            let family = gam_problem::custom_family::OuterParameters::at(
                &family,
                ndarray::aview1(&[log_dispersion]),
            )
            .expect("the family at a dispersion");
            let layout =
                CustomFamilyHyperLayout::new(vec![Vec::new()], vec![0], array![log_dispersion])
                    .expect("one coordinate of the family");
            let result = evaluate_custom_family_joint_hyper(
                &family,
                &specs,
                &options,
                &array![log_strength],
                &layout,
                None,
                mode,
            )
            .expect("the criterion");
            assert!(result.inner_converged, "no mode at {at:?}");
            result
        };

        let centre = [0.3, -2.0];
        let here = evaluate(centre, EvalMode::ValueGradientHessian);
        let mode = here.warm_start.block_beta_view(0).expect("the mode").to_owned();
        assert!(mode[0].abs() < 1e-9, "the constraint does not hold the mode {mode}");
        let curvature = here.outer_hessian.as_ref().expect("the outer Hessian");
        for axis in 0..2 {
            // Two central differences, with their error of second order taken out.
            let difference = |h: f64| {
                let moved = |step: f64| {
                    let mut at = centre;
                    at[axis] += step;
                    evaluate(at, EvalMode::ValueAndGradient)
                };
                let (plus, minus) = (moved(h), moved(-h));
                let mut parts = vec![plus.objective - minus.objective];
                parts.extend(&plus.gradient - &minus.gradient);
                parts.into_iter().map(|part| part / (2.0 * h)).collect::<Vec<f64>>()
            };
            let (wide, narrow) = (difference(2e-2), difference(1e-2));
            let mut analytic = vec![here.gradient[axis]];
            analytic.extend(curvature.column(axis));
            for (part, value) in analytic.iter().enumerate() {
                let expected = (4.0 * narrow[part] - wide[part]) / 3.0;
                assert!(
                    (value - expected).abs() < 1e-6 * (1.0 + expected.abs()),
                    "axis {axis}, part {part}: {value}, by difference {expected}"
                );
            }
        }
    }
}
