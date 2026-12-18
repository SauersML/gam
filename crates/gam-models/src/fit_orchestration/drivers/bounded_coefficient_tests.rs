/// Models with a `bounded()` coefficient `β = min + (max − min)·σ(θ)`, which is fitted in `θ`.
#[cfg(test)]
mod bounded_coefficient_tests {
    use super::term_fixtures::{linear, matern, model, smooth};
    use super::*;
    use gam_problem::custom_family::OuterParameters;
    use ndarray::array;

    const HUMP: BoundedCoefficientPriorSpec = BoundedCoefficientPriorSpec::Beta { a: 2.0, b: 2.0 };

    fn between(min: f64, max: f64, prior: BoundedCoefficientPriorSpec) -> LinearCoefficientGeometry {
        LinearCoefficientGeometry::Bounded { min, max, prior }
    }

    /// The slope of the first column.
    fn slope(coefficient_geometry: LinearCoefficientGeometry) -> LinearTermSpec {
        LinearTermSpec { coefficient_geometry, ..linear("x", 0) }
    }

    fn gaussian_fit(
        spec: &TermCollectionSpec,
        data: &Array2<f64>,
        y: &Array1<f64>,
        weights: &Array1<f64>,
        compute_inference: bool,
    ) -> UnifiedFitResult {
        fit_term_collection_forspec(
            data.view(),
            y.view(),
            weights.view(),
            Array1::zeros(y.len()).view(),
            spec,
            LikelihoodSpec::gaussian_identity(),
            &FitOptions { compute_inference, ..FitOptions::default() },
        )
        .expect("a bounded Gaussian fit")
        .fit
    }

    fn noise(row: usize) -> f64 {
        (37.0 * row as f64).sin()
    }

    /// 120 rows of `x` and `z` in (−1, 1), and `2x + signal·sin(4z)` with noise of a standard
    /// deviation of 0.14.
    fn line_and_wave(signal: f64) -> (Array2<f64>, Array1<f64>) {
        let n = 120;
        let step = 0.5 * (5.0_f64.sqrt() - 1.0);
        let data = Array2::from_shape_fn((n, 2), |(i, j)| {
            let along = (i as f64 + 0.5) / n as f64;
            2.0 * if j == 0 { (i as f64 * step).fract() } else { along } - 1.0
        });
        let y = Array1::from_shape_fn(n, |i| {
            2.0 * data[[i, 0]] + signal * (4.0 * data[[i, 1]]).sin() + 0.2 * noise(i)
        });
        (data, y)
    }

    fn line_and_wave_model(geometry: LinearCoefficientGeometry) -> TermCollectionSpec {
        model(vec![slope(geometry)], vec![smooth("z", matern(&[1], 12, 1.0))])
    }

    /// The slope is 2 and its bound is 1, so the same model without the bound has another
    /// criterion altogether. The fit has to report the criterion of the model it ships: the one
    /// the shipped spec gives when it is fitted again at the length scale that was found.
    #[test]
    fn a_bounded_fit_with_a_searched_length_scale_ships_its_own_criterion() {
        let (data, y) = line_and_wave(1.0);
        let weights = Array1::ones(y.len());
        let search = |geometry: LinearCoefficientGeometry| {
            fit_term_collectionwith_spatial_length_scale_optimization(
                data.view(),
                y.clone(),
                weights.clone(),
                Array1::zeros(y.len()),
                &line_and_wave_model(geometry),
                LikelihoodSpec::gaussian_identity(),
                &FitOptions { compute_inference: false, ..FitOptions::default() },
                &SpatialLengthScaleOptimizationOptions::default(),
            )
            .expect("fit with a searched length scale")
        };
        let shipped = search(between(0.0, 1.0, HUMP));
        assert!(shipped.kappa_timing.is_some(), "the length scale was not searched");
        let again = fit_score(&gaussian_fit(&shipped.resolvedspec, &data, &y, &weights, false));
        let bound_costs = again - fit_score(&search(LinearCoefficientGeometry::Unconstrained).fit);
        assert!(bound_costs > 1.0, "the bound does not bind: it costs {bound_costs:e}");
        let shipped = fit_score(&shipped.fit);
        assert!(
            (shipped - again).abs() < 1e-3 * bound_costs,
            "the fit reports {shipped}, its own model gives {again}; the bound costs {bound_costs}"
        );
    }

    /// The response and the slope's bounds in two units. The dispersion follows the square of the
    /// unit and the effective degrees of freedom stay. The criterion changes by `(n − 1) ln(unit)`:
    /// `n` from the rows, less one for the intercept, which has no penalty and so no prior that
    /// moves with it.
    ///
    /// Without a signal in `z` the smooth is switched off, whatever the bounds. At the middle of
    /// the wide ones the mean square of the residual is some `4·10⁸` times that of the noise. A
    /// range of the strengths measured there ends where the smooth still has most of its freedom.
    #[test]
    fn a_bounded_gaussian_fit_does_not_depend_on_units_or_on_the_width_of_its_bounds() {
        let edf = |fit: &UnifiedFitResult| fit.edf_total().expect("degrees of freedom");
        for prior in [BoundedCoefficientPriorSpec::Shrinkage, HUMP] {
            let fit = |signal: f64, top: f64, unit: f64| {
                let (data, y) = line_and_wave(signal);
                let spec = line_and_wave_model(between(0.0, top * unit, prior.clone()));
                gaussian_fit(&spec, &data, &(&y * unit), &Array1::ones(y.len()), true)
            };
            let unit = 1.0e6_f64;
            let (plain, scaled) = (fit(1.0, 3.0, 1.0), fit(1.0, 3.0, unit));
            let sigma = plain.standard_deviation;
            assert!((sigma - 0.14).abs() < 0.02, "the noise has 0.14, found {sigma}");
            let ratio = scaled.standard_deviation / sigma / unit;
            assert!((ratio - 1.0).abs() < 1e-4, "the dispersion does not follow the unit: {ratio}");
            assert!((edf(&plain) - edf(&scaled)).abs() < 1e-3, "{} {}", edf(&plain), edf(&scaled));
            let change = fit_score(&scaled) - fit_score(&plain) - 119.0 * unit.ln();
            assert!(change.abs() < 1e-3, "the criterion is off by {change}");
            for top in [4.0, 1.0e4] {
                // The intercept and the slope are what is left.
                let edf = edf(&fit(0.0, top, 1.0));
                assert!(edf < 2.1, "bounds of (0, {top}) leave {edf} degrees of freedom");
            }
        }
    }

    /// Asking for inference adds the covariance, `φ̂·H⁻¹` on the scale of the coefficients (#854,
    /// #1514). The effective degrees of freedom and the scale they set belong to the fit.
    #[test]
    fn inference_adds_the_covariance_to_a_bounded_fit_and_nothing_else_changes() {
        let n = 72;
        let data = Array2::from_shape_fn((n, 2), |(i, j)| {
            let t = i as f64 / (n - 1) as f64;
            if j == 0 { 2.0 * t - 1.0 } else { (4.0 * std::f64::consts::PI * t).sin() }
        });
        let y = Array1::from_shape_fn(n, |i| {
            0.2 + 0.35 * data[[i, 0]] - 0.15 * data[[i, 1]] + 0.1 * noise(i)
        });
        let spec = model(vec![slope(between(-0.5, 0.5, HUMP)), linear("z", 1)], vec![]);
        let [with, without] = [true, false]
            .map(|inference| gaussian_fit(&spec, &data, &y, &Array1::ones(n), inference));
        let edf = with.edf_total().expect("degrees of freedom");
        assert!((edf - 3.0).abs() < 1e-9, "three unpenalized columns: {edf}");
        assert_eq!(without.edf_total(), Some(edf));
        assert_eq!(without.standard_deviation, with.standard_deviation);
        assert!(without.beta_covariance().is_none());

        let covariance = with.beta_covariance().expect("a covariance");
        let precision = &with.geometry.as_ref().expect("the fit's geometry").penalized_hessian;
        let scale = with.coefficient_covariance_scale().expect("a dispersion");
        assert!((0.002..0.02).contains(&scale), "the noise has a variance of 0.005, found {scale}");
        let gap = precision.dot(covariance) / scale - Array2::<f64>::eye(3);
        assert!(gap.iter().all(|gap| gap.abs() < 1e-6), "covariance over φ̂H⁻¹, less one: {gap}");
    }

    /// A row of weight zero says nothing, so a bounded fit with such rows has the criterion, the
    /// scale and the covariance of the fit without them. Both columns repeat a pattern of ±1 that
    /// the 40 extra rows continue, which leaves the means and spreads the fit solves in as they
    /// are. Counted as observations, these rows would take the variance down by about 40 %.
    #[test]
    fn rows_of_weight_zero_change_nothing_in_a_bounded_fit() {
        let ridge = LinearTermSpec { double_penalty: true, ..linear("z", 1) };
        let spec = model(vec![slope(between(0.0, 1.0, HUMP)), ridge], vec![]);
        let n = 60;
        let fit = |extra: usize, inference: bool| {
            let data = Array2::from_shape_fn((n + extra, 2), |(i, j)| {
                let up = if j == 0 { i % 2 == 0 } else { i % 4 < 2 };
                if up { 1.0 } else { -1.0 }
            });
            let y = Array1::from_shape_fn(n + extra, |i| {
                let weighted = 0.3 + 0.6 * data[[i, 0]] - 0.4 * data[[i, 1]] + 0.2 * noise(i);
                if i < n { weighted } else { 50.0 + i as f64 }
            });
            let weights = Array1::from_shape_fn(n + extra, |i| if i < n { 2.0 } else { 0.0 });
            gaussian_fit(&spec, &data, &y, &weights, inference)
        };
        for inference in [true, false] {
            let [alone, padded] = [0, 40].map(|extra| {
                let fit = fit(extra, inference);
                let mut numbers = vec![fit_score(&fit), fit.standard_deviation];
                numbers.extend(fit.beta_covariance().iter().flat_map(|matrix| matrix.diag()));
                numbers
            });
            assert_eq!(alone.len(), if inference { 5 } else { 2 });
            for (a, b) in alone.iter().zip(&padded) {
                assert!((a - b).abs() < 1e-4 * a.abs(), "without {alone:?}, with them {padded:?}");
            }
        }
    }

    /// `log p = a·ln σ(θ) + b·ln(1 − σ(θ))` with its first five derivatives, in the middle and
    /// where `σ` rounds to zero or one. The shrinkage prior is a penalty of the fit, so it adds
    /// no term here.
    #[test]
    fn a_beta_prior_keeps_its_digits_where_the_coefficient_reaches_a_bound() {
        let prior = BoundedCoefficientPriorSpec::Beta { a: 2.0, b: 3.0 };
        let tail = 5.0 * (-40.0_f64).exp();
        for (theta, exact) in [
            (-40.0, [-80.0, 2.0, -tail, -tail, -tail, -tail]),
            (0.0, [-5.0 * std::f64::consts::LN_2, -0.5, -1.25, 0.0, 0.625, 0.0]),
            (40.0, [-120.0, -3.0, -tail, tail, -tail, tail]),
        ] {
            let found = bounded_log_prior(theta, &prior).expect("the prior");
            for (order, (found, exact)) in found.iter().zip(&exact).enumerate() {
                let near = (found - exact).abs() <= 1e-12 * exact.abs() + f64::MIN_POSITIVE;
                assert!(near, "θ = {theta}, derivative {order}: {found:e}, not {exact:e}");
            }
        }
        let shrinkage = bounded_log_prior(0.7, &BoundedCoefficientPriorSpec::Shrinkage);
        assert_eq!(shrinkage, Ok([0.0; 6]));
    }

    /// One bounded and one free coefficient on four rows.
    fn two_slopes(
        likelihood: LikelihoodSpec,
        y: Array1<f64>,
        weights: Array1<f64>,
        prior: BoundedCoefficientPriorSpec,
    ) -> BoundedLinearFamily {
        let design = array![[0.2, -1.0], [0.8, 0.5], [1.1, 1.2], [1.7, -0.3]];
        let offset = Array1::zeros(y.len());
        let mut bounded = BoundedLinearTermMeta::new(0, -1.0, 2.0, prior);
        bounded.latent_center = 0.3;
        let likelihood = gam_problem::GlmLikelihoodSpec::canonical(likelihood);
        BoundedLinearFamily::new(likelihood, y, weights, design, offset, vec![bounded], None)
    }

    fn state(latent: &Array1<f64>) -> Vec<ParameterBlockState> {
        vec![ParameterBlockState { beta: latent.clone(), eta: Array1::zeros(4) }]
    }

    fn along(
        family: &BoundedLinearFamily,
        latent: &Array1<f64>,
        directions: &[&Array1<f64>],
    ) -> Vec<f64> {
        let state = state(latent);
        let hessian = match directions {
            [] => family.exact_newton_joint_hessian(&state),
            [u] => family.exact_newton_joint_hessian_directional_derivative(&state, u),
            [u, v] => family.exact_newton_joint_hessiansecond_directional_derivative(&state, u, v),
            _ => panic!("the family has two directions at most"),
        };
        hessian.expect("a derivative").expect("the family has it").iter().copied().collect()
    }

    /// The negative log-likelihood, its gradient and its Hessian.
    fn value_and_derivatives(
        family: &BoundedLinearFamily,
        latent: &Array1<f64>,
    ) -> (f64, Vec<f64>, Vec<f64>) {
        let evaluation = family.evaluate(&state(latent)).expect("an evaluation");
        let BlockWorkingSet::ExactNewton { gradient, hessian } = &evaluation.blockworking_sets[0]
        else {
            panic!("the bounded family is an exact Newton block");
        };
        let slopes = gradient.iter().map(|slope| -slope).collect();
        (-evaluation.log_likelihood, slopes, hessian.to_dense().iter().copied().collect())
    }

    /// Value, gradient, Hessian, and the Hessian along one, two and three directions: each has to
    /// be the derivative of the one before. In the Gaussian only the map of the bounded
    /// coefficient bends; the other likelihoods add the derivatives of their own curvature. The
    /// second one was an exact-looking zero, the default of a family that doesn't say otherwise
    /// (#2903).
    #[test]
    fn each_derivative_of_a_bounded_model_is_that_of_the_one_before() {
        let yes_no = array![0.0, 1.0, 1.0, 0.0];
        let logit = InverseLink::Standard(StandardLink::Logit);
        let beta = |a: f64, b: f64| BoundedCoefficientPriorSpec::Beta { a, b };
        let latent = array![0.4, -0.2];
        let (u, v) = (array![0.3, -0.4], array![-0.25, 0.5]);
        let axes = [array![1.0, 0.0], array![0.0, 1.0]];
        for (likelihood, y, prior) in [
            (LikelihoodSpec::gaussian_identity(), array![0.4, 1.0, 1.7, 2.2], beta(1.0, 1.0)),
            (LikelihoodSpec::poisson_log(), array![0.0, 1.0, 3.0, 2.0], beta(2.0, 3.0)),
            (LikelihoodSpec::new(ResponseFamily::Binomial, logit), yes_no.clone(), beta(1.5, 2.5)),
            (LikelihoodSpec::binomial_probit(), yes_no, beta(1.0, 1.0)),
        ] {
            let name = format!("{likelihood:?}");
            let family = two_slopes(likelihood, y, Array1::ones(4), prior);
            let rung = |order: usize, latent: &Array1<f64>| match order {
                0 => vec![value_and_derivatives(&family, latent).0],
                1 => value_and_derivatives(&family, latent).1,
                2 => value_and_derivatives(&family, latent).2,
                3 => along(&family, latent, &[&u]),
                _ => along(&family, latent, &[&u, &v]),
            };
            let (_, gradient, hessian) = value_and_derivatives(&family, &latent);
            assert_eq!(along(&family, &latent, &[]), hessian, "{name}");
            assert!(family.exact_newton_joint_hessian_beta_dependent());
            assert!(family.jeffreys_third_information_derivative().is_some());
            let third = family.point(&latent).expect("the rows").hessian_along_axes(&u, &v);
            let mut claims = vec![(3, &v, along(&family, &latent, &[&u, &v]))];
            for (i, axis) in axes.iter().enumerate() {
                claims.push((0, axis, vec![gradient[i]]));
                claims.push((1, axis, hessian[2 * i..2 * i + 2].to_vec()));
                claims.push((2, axis, along(&family, &latent, &[axis])));
                claims.push((4, axis, third[i].iter().copied().collect()));
            }
            for (order, direction, claim) in claims {
                let h = 1e-3;
                let [far, near, back, farther] = [2.0, 1.0, -1.0, -2.0]
                    .map(|t: f64| rung(order, &(&latent + &(direction * (t * h)))));
                assert_eq!(claim.len(), far.len());
                for (i, claim) in claim.iter().enumerate() {
                    let quotient =
                        (8.0 * (near[i] - back[i]) - far[i] + farther[i]) / (12.0 * h);
                    assert!(
                        (claim - quotient).abs() <= 1e-8 * (1.0 + quotient.abs()),
                        "{name}, order {order} along {direction}, entry {i}: {claim} against {quotient}"
                    );
                }
            }
            let largest = third.iter().flatten().fold(0.0_f64, |top, value| top.max(value.abs()));
            assert!(largest > 1e-3, "{name}: a third derivative of {largest:e} tests nothing");
        }
    }

    /// The rows scale with `1/φ` and add `(n/2) ln φ`, where a row without weight doesn't count.
    /// The prior stays. So the derivatives in `ln φ` are those of the model at neighbouring
    /// dispersions.
    #[test]
    fn the_derivatives_in_the_log_dispersion_match_neighbouring_dispersions() {
        let family = two_slopes(
            LikelihoodSpec::gaussian_identity(),
            array![0.4, 1.0, 1.7, 2.2],
            array![1.0, 2.0, 0.0, 1.0],
            BoundedCoefficientPriorSpec::Beta { a: 2.0, b: 3.0 },
        );
        let latent = array![0.4, -0.2];
        let direction = array![0.3, -0.4];
        let axes = [array![1.0, 0.0], array![0.0, 1.0]];
        let at = |log_phi: f64| {
            OuterParameters::at(&family, ndarray::aview1(&[log_phi])).expect("a dispersion")
        };
        // Value, gradient, Hessian, its first derivatives, and its second ones along `direction`.
        let parts = |log_phi: f64| {
            let family = at(log_phi);
            let (value, gradient, hessian) = value_and_derivatives(&family, &latent);
            let first = axes.iter().flat_map(|axis| along(&family, &latent, &[axis]));
            let second = axes.iter().flat_map(|axis| along(&family, &latent, &[&direction, axis]));
            let whole = [value].into_iter().chain(gradient).chain(hessian).chain(first).chain(second);
            whole.collect::<Vec<f64>>()
        };

        let (centre, h) = (-0.7, 1e-4);
        let block = ParameterBlockSpec {
            name: "eta".to_string(),
            design: family.free_design.clone(),
            offset: Array1::zeros(4),
            penalties: vec![],
            nullspace_dims: vec![],
            initial_log_lambdas: Array1::zeros(0),
            initial_beta: None,
            gauge_priority: 100,
            jacobian_callback: None,
            stacked_design: None,
            stacked_offset: None,
            linear_constraints: None,
        };
        let layout = crate::custom_family::CustomFamilyHyperLayout::new(
            vec![Vec::new()],
            vec![0],
            array![centre],
        )
        .expect("one axis of the family");
        let motion = at(centre)
            .exact_newton_joint_psi_workspace(&state(&latent), &[block], &layout)
            .expect("a workspace")
            .expect("the dispersion moves the rows");

        let first = motion.first_order_terms(0).expect("terms").expect("first-order terms");
        let mut slopes = vec![first.objective_psi];
        slopes.extend(first.score_psi.iter().chain(first.hessian_psi.iter()));
        for axis in &axes {
            let drift = motion.hessian_directional_derivative(0, axis).expect("a drift");
            slopes.extend(drift.expect("a drift").into_dense().iter());
        }
        let drifts = motion
            .hessian_second_directional_derivative_all_beta_axes(0, &direction)
            .expect("second drifts")
            .expect("second drifts");
        slopes.extend(drifts.iter().flatten());

        let second = motion.second_order_terms(0, 0).expect("terms").expect("second-order terms");
        let mut bends = vec![second.objective_psi_psi];
        bends.extend(second.score_psi_psi.iter().chain(second.hessian_psi_psi.iter()));
        let drifts = motion
            .second_order_hessian_directional_derivative_all_beta_axes(0, 0)
            .expect("drifts")
            .expect("drifts");
        bends.extend(drifts.iter().flatten());

        let [minus, middle, plus] = [centre - h, centre, centre + h].map(parts);
        assert_eq!((slopes.len(), bends.len()), (middle.len(), middle.len() - 8));
        for (i, slope) in slopes.iter().enumerate() {
            let quotient = (plus[i] - minus[i]) / (2.0 * h);
            let near = (slope - quotient).abs() < 1e-6 * (1.0 + quotient.abs());
            assert!(near, "the slope of part {i} is {quotient}, not {slope}");
        }
        for (i, bend) in bends.iter().enumerate() {
            let quotient = (plus[i] - 2.0 * middle[i] + minus[i]) / (h * h);
            let near = (bend - quotient).abs() < 1e-5 * (1.0 + quotient.abs());
            assert!(near, "the bend of part {i} is {quotient}, not {bend}");
        }
    }

    /// `z` separates the yes/no rows, which arms the Jeffreys prior. A limit on its coefficient that
    /// is far out of reach says nothing, so with it and without it the fit has the same curvature,
    /// that of the prior included.
    #[test]
    fn a_limit_out_of_reach_changes_nothing_in_a_separated_bounded_fit() {
        let n = 40;
        let data = Array2::from_shape_fn((n, 2), |(i, j)| {
            if j == 0 { noise(i) } else { 2.0 * (i as f64 + 0.5) / n as f64 - 1.0 }
        });
        let y = Array1::from_shape_fn(n, |i| if 2 * i < n { 0.0 } else { 1.0 });
        let [free, limited] = [None, Some(-1.0e4)].map(|coefficient_min| {
            let z = LinearTermSpec { coefficient_min, ..linear("z", 1) };
            let fit = fit_term_collection_forspec(
                data.view(),
                y.view(),
                Array1::ones(n).view(),
                Array1::zeros(n).view(),
                &model(vec![slope(between(-1.0, 1.0, HUMP)), z], vec![]),
                LikelihoodSpec::binomial_probit(),
                &FitOptions { compute_inference: true, ..FitOptions::default() },
            )
            .expect("a separated bounded fit")
            .fit;
            assert!(fit.artifacts.jeffreys_arming_evidence.is_some(), "the prior was not armed");
            let covariance = fit.beta_covariance().expect("a covariance");
            let mut numbers = covariance.diag().to_vec();
            numbers.push(fit.edf_total().expect("degrees of freedom"));
            numbers
        });
        for (a, b) in free.iter().zip(&limited) {
            assert!((a - b).abs() < 1e-4 * a.abs(), "without {free:?}, with it {limited:?}");
        }
    }
}
