// #2953: the n-block exact-joint design cache keeps a realizer's trial refusal
// typed. The README's CTN fit once died at an ARC trial, ψ = 21.09, whose Matérn
// rebuild dropped its odd-order blocks. The realizer refused the trial, but
// `ExactJointDesignCache::ensure_theta` turned the error into a string and the
// n-block closures raised it again as InvalidInput, which aborted the fit instead
// of the trial. Those blocks now exist at every length scale, so this test moves
// the centers onto one point instead, where they are zero at any ψ.
#[cfg(test)]
mod n_block_realization_refusal_2953_tests {
    use super::*;
    use super::design_assembly_constraint_tests::two_block_exact_joint_hyper_setup;
    use gam_terms::basis::{MaternBasisSpec, MaternNu};

    /// Two blocks of one anisotropic ν = 5/2 Matérn each, which carry per-axis log-κ
    /// coordinates, and the search box of those.
    fn two_blocks() -> (Array2<f64>, [TermCollectionSpec; 2], ExactJointHyperSetup) {
        let n = 20usize;
        let mut data = Array2::<f64>::zeros((n, 2));
        for i in 0..n {
            data[[i, 0]] = i as f64 / (n as f64 - 1.0);
            data[[i, 1]] = (0.19 * i as f64).sin();
        }
        let spec = |name: &str| TermCollectionSpec {
            level: Default::default(),
            linear_terms: vec![],
            random_effect_terms: vec![],
            smooth_terms: vec![SmoothTermSpec {
                frozen_parametric_residualization: None,
                name: name.to_string(),
                basis: SmoothBasisSpec::Matern {
                    feature_cols: vec![0, 1],
                    spec: MaternBasisSpec {
                        periodic: None,
                        center_strategy: CenterStrategy::FarthestPoint { num_centers: 5 },
                        length_scale: gam_terms::basis::MaternLengthScale::auto_resolved(0.7),
                        nu: MaternNu::FiveHalves,
                        include_intercept: false,
                        identifiability: MaternIdentifiability::CenterSumToZero,
                        aniso_log_scales: Some(vec![0.0, 0.0]),
                    },
                    input_scale: None,
                },
                shape: ShapeConstraint::None.into(),
            }],
        };
        let specs = [spec("mean"), spec("noise")];
        let joint_setup = two_block_exact_joint_hyper_setup(data.view(), &specs[0], &specs[1]);
        (data, specs, joint_setup)
    }

    /// A walk whose starts agreed solves only its own mode at a new point (gam#3173). The point
    /// it ends on is such a one, so the fit has to be built from a mode solved again there. The
    /// evaluator here follows at every new point and checks where the walk was reset since it
    /// evaluated the point; a mode handed back to it stays what it was.
    #[test]
    fn a_mode_the_walk_only_followed_is_checked_at_the_certified_point_3173() {
        use std::sync::atomic::Ordering;
        let (data, specs, joint_setup) = two_blocks();
        let theta0 = joint_setup.theta0();
        let target = &theta0 + &((joint_setup.upper() - &theta0) * 0.1);
        let terms = specs.each_ref().map(spatial_length_scale_term_indices);
        let signals = crate::exact_mode_branch::OuterWalkSignals::default();
        let seen = std::cell::RefCell::new(Vec::<(Array1<f64>, usize)>::new());
        let solved = optimize_spatial_length_scale_exact_joint_typed(
            data.view(),
            &specs,
            &terms,
            &SpatialLengthScaleOptimizationOptions {
                rel_tol: 1e-6,
                ..SpatialLengthScaleOptimizationOptions::default()
            },
            &joint_setup,
            true,
            true,
            Some(signals.clone()),
            gam_problem::custom_family::OuterDerivativePolicy {
                capability: gam_problem::ExactOuterDerivativeOrder::Second,
            },
            |_, _, _, provenance| match provenance {
                SpatialFitProvenance::Certified { mode, .. } => Ok(mode),
                SpatialFitProvenance::NoOuterOptimization => panic!("the length scales are searched"),
            },
            |theta, _, _, eval_mode, owned: Option<bool>| {
                let resets = signals.walk_resets.load(Ordering::Relaxed);
                let mut seen = seen.borrow_mut();
                let followed = owned.unwrap_or_else(|| {
                    !seen.iter().any(|(at, before)| at == theta && *before < resets)
                });
                seen.push((theta.clone(), resets));
                signals.mode_was_followed.store(followed, Ordering::Relaxed);
                let step = theta - &target;
                Ok(ExactJointEvaluation {
                    objective: 0.5 * step.dot(&step),
                    hessian: match eval_mode {
                        gam_problem::EvalMode::ValueGradientHessian => {
                            gam_problem::HessianValue::Dense(Array2::eye(theta.len()))
                        }
                        gam_problem::EvalMode::ValueOnly
                        | gam_problem::EvalMode::ValueAndGradient => {
                            gam_problem::HessianValue::Unavailable
                        }
                    },
                    gradient: step,
                    mode: followed,
                })
            },
            |_: &Array1<f64>| Ok(gam_solve::rho_optimizer::SeedOutcome::NoSlot),
        )
        .unwrap_or_else(|error| panic!("the quadratic has a minimum: {error:?}"));
        assert!(!solved.fit, "the fit is built from a mode the walk only followed");
    }

    #[test]
    fn a_trial_the_realizer_refuses_stays_a_refusal_through_the_n_block_cache_2953() {
        let (data, [meanspec, noisespec], joint_setup) = two_blocks();
        let block = |spec: &TermCollectionSpec| {
            let design = build_term_collection_design(data.view(), spec).expect("block design");
            let frozen = freeze_term_collection_from_design(spec, &design).expect("frozen block");
            let terms = spatial_length_scale_term_indices(&frozen);
            (frozen, design, terms)
        };
        let mut cache = ExactJointDesignCache::new(
            data.view(),
            vec![block(&meanspec), block(&noisespec)],
            joint_setup.rho_dim(),
            joint_setup.log_kappa_dims_per_term(),
        )
        .expect("n-block cache");
        let theta0 = joint_setup.theta0();
        let moved = |by: f64| {
            let mut theta = theta0.clone();
            for axis in 0..joint_setup.log_kappa_dims_per_term()[0] {
                theta[joint_setup.rho_dim() + axis] += by;
            }
            theta
        };
        // The first rebuild leaves the realizer its own copy of the term, with the centers in it.
        cache.ensure_theta(&moved(0.25)).expect("another length scale realizes");

        // The first derivatives of a radial kernel are zero at its center. With every
        // center of the mean term on one point the rebuild has no tension block, the
        // cached one has no matrix at the trial, and the realizer refuses it.
        let kept = cache.realizers[0].spatial_realization_geometry[0].as_mut();
        let Some(SmoothBasisSpec::Matern { spec: kept, .. }) = kept.map(|term| &mut term.basis)
        else {
            panic!("the realizer keeps a copy of the Matérn term");
        };
        let CenterStrategy::UserProvided(centers) = &mut kept.center_strategy else {
            panic!("the copy has its centers");
        };
        let point = centers.row(0).to_owned();
        for mut center in centers.rows_mut() {
            center.assign(&point);
        }
        let trial = moved(0.5);
        let error = cache.ensure_theta(&trial).expect_err("the trial must not realize");
        assert!(
            matches!(
                &error,
                EstimationError::TrialPointRefused { reason } if reason.contains("was dropped as")
            ),
            "the realizer's dropped-block refusal must reach the n-block caller typed, got {error:?}"
        );
    }
}
