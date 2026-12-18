#[test]
fn rigid_psi_all_beta_axes_matches_directional_and_finite_difference_979() {
    // Unequal block widths and nonuniform weights exercise all coefficient
    // permutations, including repeated indices and both moving designs.
    for empirical in [false, true] {
        let n = 97;
        let mut family = make_block_psi_test_family(n);
        if empirical {
            family.latent_measure = empirical_rigid_fd_fixture().0.latent_measure;
            family.gaussian_frailty_sd = Some(0.82);
        }
        let widths = [2, 3];
        let designs: Vec<_> = widths
            .iter()
            .enumerate()
            .map(|(block, &width)| {
                Array2::from_shape_fn((n, width), |(i, j)| {
                    0.2 + (0.13 * (i + 3 * j + 5 * block) as f64).sin() * 0.4
                })
            })
            .collect();
        family.marginal_design = DesignMatrix::Dense(designs[0].clone().into());
        family.slope_design = DesignMatrix::Dense(designs[1].clone().into());
        let states: Vec<_> = designs
            .iter()
            .map(|x| {
                let beta = Array1::from_shape_fn(x.ncols(), |j| 0.12 + j as f64 * 0.03);
                ParameterBlockState {
                    eta: x.dot(&beta),
                    beta,
                }
            })
            .collect();
        let blocks: Vec<_> = widths
            .iter()
            .enumerate()
            .map(|(block, &width)| {
                vec![crate::custom_family::CustomFamilyBlockPsiDerivative::new(
                    None,
                    Array2::from_shape_fn((n, width), |(i, j)| {
                        (0.17 * (2 * i + j + 7 * block) as f64).cos() * 0.3
                    }),
                    Array2::zeros((width, width)),
                    None,
                    None,
                    None,
                    None,
                )]
            })
            .collect();
        let cache = family.build_exact_eval_cache(&states).unwrap();
        for psi in 0..2 {
            let batch = family
                .rigid_psi_hessian_all_beta_axes(&states, &blocks, psi, &cache)
                .unwrap()
                .unwrap();
            for axis in 0..5 {
                let mut direction = Array1::zeros(5);
                direction[axis] = 1.0;
                let old = family
                    .joint_psi_hessian_derivative(
                        &states, &blocks, psi, &direction, &cache,
                    )
                    .unwrap()
                    .unwrap()
                    .to_dense(&cache.slices);
                let rel = rel_diff(&batch[axis], &old);
                assert!(
                    rel < 2e-12,
                    "empirical={empirical} psi={psi} axis={axis} directional error={rel}"
                );
                let h = 2e-5;
                let evaluate = |step: f64| {
                    let mut perturbed = states.clone();
                    let block = usize::from(axis >= widths[0]);
                    let local = axis - if block == 0 { 0 } else { widths[0] };
                    perturbed[block].beta[local] += step;
                    perturbed[block].eta = designs[block].dot(&perturbed[block].beta);
                    let perturbed_cache = family.build_exact_eval_cache(&perturbed).unwrap();
                    let terms = family
                        .exact_newton_joint_psi_terms_from_cache(
                            &perturbed,
                            &blocks,
                            psi,
                            &perturbed_cache,
                        )
                        .unwrap()
                        .unwrap();
                    match terms.hessian_psi_operator {
                        Some(op) => op.to_dense(),
                        None => terms.hessian_psi,
                    }
                };
                let fd = (evaluate(h) - evaluate(-h)) / (2.0 * h);
                let rel = rel_diff(&batch[axis], &fd);
                assert!(
                    rel < 2e-7,
                    "empirical={empirical} psi={psi} axis={axis} FD error={rel}"
                );
            }
        }
    }
}

#[test]
fn rigid_psi_all_beta_axes_match_the_directional_operator_when_wide_979() {
    let n = 1500;
    let width = 12;
    let mut family = make_block_psi_test_family(n);
    let x = Array2::from_shape_fn((n, width), |(i, j)| {
        (0.11 * (i + 7 * j) as f64).sin() * 0.3 + 0.1
    });
    family.marginal_design = DesignMatrix::Dense(x.clone().into());
    family.slope_design = DesignMatrix::Dense(x.clone().into());
    let beta = Array1::from_elem(width, 0.02);
    let states = vec![
        ParameterBlockState {
            eta: x.dot(&beta),
            beta
        };
        2
    ];
    let blocks = vec![
        vec![crate::custom_family::CustomFamilyBlockPsiDerivative::new(
            None,
            &x * 0.4,
            Array2::zeros((width, width)),
            None,
            None,
            None,
            None,
        )],
        Vec::new(),
    ];
    let cache = family.build_exact_eval_cache(&states).unwrap();
    let batch = family
        .rigid_psi_hessian_all_beta_axes(&states, &blocks, 0, &cache)
        .unwrap()
        .unwrap();
    for axis in 0..2 * width {
        let mut direction = Array1::zeros(2 * width);
        direction[axis] = 1.0;
        let old = family
            .joint_psi_hessian_derivative(&states, &blocks, 0, &direction, &cache)
            .unwrap()
            .unwrap()
            .to_dense(&cache.slices);
        assert!(rel_diff(&batch[axis], &old) < 2e-12);
    }
}

fn bms_test_design_hyper_layout(
    derivative_blocks: Vec<Vec<crate::custom_family::CustomFamilyBlockPsiDerivative>>,
    values: Array1<f64>,
) -> crate::custom_family::CustomFamilyHyperLayout {
    crate::custom_family::CustomFamilyHyperLayout::new(derivative_blocks, Vec::new(), values)
        .expect("BMS test hyper layout must satisfy the typed axis contract")
}

/// The outer gradient in `log λ` is the derivative of the criterion's own value, for a rigid fit
/// with a global-empirical score law. One smoothing parameter is heavy and the others are light:
/// an error in proportion to a single `λ` doesn't show where all of them move together. A search
/// asks for the gradient with or without the Hessian, so both are checked, with and without the
/// Jeffreys term.
#[test]
fn rigid_outer_gradient_is_the_derivative_of_the_criterion_in_log_lambda() {
    use crate::fit_orchestration::{FitConfig, FitRequest, materialize};
    use gam_custom_family::evaluate_custom_family_joint_hyper;
    use gam_linalg::utils::splitmix64;
    use gam_problem::EvalMode;
    use gam_terms::smooth::build_term_collection_design;

    const COVARIATES: usize = 6;
    fn unit(state: &mut u64) -> f64 {
        (splitmix64(state) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn gauss(state: &mut u64) -> f64 {
        let radius = (-2.0 * unit(state).max(f64::MIN_POSITIVE).ln()).sqrt();
        radius * (std::f64::consts::TAU * unit(state)).cos()
    }
    let n = 200usize;
    let mut state = 0u64;
    let centres: Vec<[f64; COVARIATES]> =
        (0..5).map(|_| std::array::from_fn(|_| 0.9 * gauss(&mut state))).collect();
    let records = (0..n)
        .map(|_| {
            let centre = &centres[(5.0 * unit(&mut state)) as usize];
            let x: [f64; COVARIATES] = std::array::from_fn(|j| centre[j] + 0.45 * gauss(&mut state));
            let z = gauss(&mut state);
            let group = f64::from(unit(&mut state) < 0.45);
            let index = -0.52 + 0.2 * (group - 0.45) + 0.3 * x[0];
            let slope = 0.55 * (0.25 * x[1]).exp();
            let event = gauss(&mut state) < index * (1.0 + slope * slope).sqrt() + slope * z;
            let mut record = vec![u8::from(event).to_string(), z.to_string(), group.to_string()];
            record.extend(x.iter().map(f64::to_string));
            csv::StringRecord::from(record)
        })
        .collect();
    let names: Vec<String> = (1..=COVARIATES).map(|j| format!("x{j}")).collect();
    let mut headers: Vec<String> = ["y", "z", "group"].map(str::to_string).to_vec();
    headers.extend(names.iter().cloned());
    let data = gam_data::encode_recordswith_inferred_schema(headers, records).expect("table");
    let smooth = |centers: usize| format!("s({}, bs=duchon, centers={centers})", names.join(", "));
    let config = FitConfig {
        family: Some("bernoulli-marginal-slope".to_string()),
        z_column: Some("z".to_string()),
        slope_formula: Some(format!("1 + {}", smooth(8))),
        latent_measure: Some("global-empirical".to_string()),
        ..FitConfig::default()
    };
    let model = materialize(&format!("y ~ group + {}", smooth(9)), &data, &config).expect("request");
    let FitRequest::BernoulliMarginalSlope(request) = model.request else {
        panic!("another family");
    };
    let specs = [("marginal", &request.spec.marginalspec), ("slope", &request.spec.slopespec)]
        .map(|(name, terms)| {
            let design = build_term_collection_design(request.data, terms).expect("design");
            let mut spec = dummy_blockspec(design.design.ncols(), n);
            spec.name = name.to_string();
            spec.penalties = design.penalties_as_penalty_matrix();
            spec.initial_log_lambdas = Array1::zeros(spec.penalties.len());
            spec.nullspace_dims = design.nullspace_dims.clone();
            spec.design = design.design.clone();
            spec
        })
        .to_vec();
    let family_with = |jeffreys_armed: bool| BernoulliMarginalSlopeFamily {
        jeffreys_armed,
        y: Arc::new(request.spec.y.clone()),
        weights: Arc::new(request.spec.weights.clone()),
        z: Arc::new(request.spec.z.clone()),
        marginal_design: specs[0].design.clone(),
        slope_design: specs[1].design.clone(),
        latent_measure: empirical_rigid_fd_fixture().0.latent_measure,
        ..default_test_family()
    };
    let layout = bms_test_design_hyper_layout(vec![Vec::new(), Vec::new()], Array1::zeros(0));
    // The value's difference is its derivative only as far as the inner solution is exact.
    let options = BlockwiseFitOptions {
        inner_tol: 1e-12,
        outer_tol: 1e-10,
        ..BlockwiseFitOptions::default()
    };
    let evaluate = |family: &BernoulliMarginalSlopeFamily, rho: &Array1<f64>, mode: EvalMode| {
        let result =
            evaluate_custom_family_joint_hyper(family, &specs, &options, rho, &layout, None, mode)
                .expect("outer evaluation");
        assert!(result.inner_converged, "the inner solution at {rho}");
        (result.objective, result.gradient)
    };

    let light = ndarray::array![3.85, 1.0, -5.22, -1.8, -4.08];
    assert_eq!(specs.iter().map(|spec| spec.penalties.len()).sum::<usize>(), light.len());
    let step = 0.02;
    let mut misses = Vec::new();
    for (jeffreys, heavy) in [true, false].into_iter().flat_map(|j| [1, 3].map(|k| (j, k))) {
        let family = family_with(jeffreys);
        let mut rho = light.clone();
        rho[heavy] = 11.0;
        let gradients = [EvalMode::ValueAndGradient, EvalMode::ValueGradientHessian]
            .map(|mode| evaluate(&family, &rho, mode).1);
        for k in 0..rho.len() {
            let value = |steps: f64| {
                let mut moved = rho.clone();
                moved[k] += steps * step;
                evaluate(&family, &moved, EvalMode::ValueOnly).0
            };
            // Central differences of fourth order.
            let difference =
                (8.0 * (value(1.0) - value(-1.0)) - (value(2.0) - value(-2.0))) / (12.0 * step);
            for (gradient, mode) in gradients.iter().zip(["gradient", "gradient and Hessian"]) {
                let miss = (gradient[k] - difference).abs();
                if !(miss <= 1e-6 * (1.0 + difference.abs())) {
                    misses.push(format!(
                        "{mode}, Jeffreys {jeffreys}, coordinate {k} at {rho}: {:.9e} against \
                         {difference:.9e}",
                        gradient[k]
                    ));
                }
            }
        }
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// #740 (option B): the INDEPENDENT ground-truth gate — the analytic outer
/// Hessian over θ=(ρ,ψ) must equal a CENTERED FINITE DIFFERENCE of the outer
/// gradient, across pure-ψ AND mixed-ρψ directions, on a real BMS spatial
/// length-scale fit.
///
/// The machine-precision operator==dense and contracted==per-pair gates certify
/// "#740 reproduces the trusted per-pair path", but that is first-order /
/// self-referential: only Hessian == centered-FD-of-gradient over ψ is
/// independent ground truth that the ψψ second-order block is actually correct
/// (gradient==FD-of-value, which other tests cover, cannot catch a ψψ Hessian
/// error). For a change flagged highest-REML-bias-risk this is the close-out.
///
/// ψ = −log(length_scale): perturbing ψ rebuilds the matern design + ψ
/// derivative blocks at the shifted length-scale (centers frozen once, so the FD
/// is well-defined — same pattern as basis_matern_log_kappa_*_derivative_fd).
/// The outer (ρ,ψ) gradient/Hessian come from evaluate_custom_family_joint_hyper.
#[test]
fn profiled_theta_hvp_outer_hessian_matches_fd_of_gradient_psi_and_mixed() {
    use crate::custom_family::PenaltyMatrix;
    use crate::spatial_psi_bridge::build_block_spatial_psi_derivatives;
    use gam_custom_family::evaluate_custom_family_joint_hyper;
    use gam_problem::EvalMode;
    use gam_terms::basis::{CenterStrategy, MaternBasisSpec, MaternNu};
    use gam_terms::smooth::{
        ShapeConstraint, SmoothBasisSpec, SmoothTermSpec, build_term_collection_design,
        freeze_term_collection_from_design,
    };

    // Larger, well-identified, NON-separable fixture so the coupled
    // marginal-slope inner Newton converges (a hard-threshold y on small n +
    // an intercept-only marginal triggers the #979 phantom-multiplier grind).
    let n = 160usize;
    // 2D spatial covariate for the matern slope smooth + a marginal covariate.
    let mut data = Array2::<f64>::zeros((n, 3));
    for i in 0..n {
        let x0 = (i as f64 / (n as f64 - 1.0)) * 2.0 - 1.0;
        let x1 = (0.41 * i as f64).sin() * 0.6 + 0.25 * x0;
        let xm = (0.23 * i as f64).cos() * 0.8; // marginal covariate (col 2)
        data[[i, 0]] = x0;
        data[[i, 1]] = x1;
        data[[i, 2]] = xm;
    }
    // Bernoulli draw from a SMOOTH probability (logit) with a deterministic
    // pseudo-uniform, so the data is genuinely non-separable (no hard threshold)
    // and both blocks are identified.
    let y: Array1<f64> = Array1::from_iter((0..n).map(|i| {
        let lin = 0.5 + 0.7 * data[[i, 2]] - 0.4 * data[[i, 0]] + 0.3 * data[[i, 1]];
        let p = 1.0 / (1.0 + (-lin).exp());
        let u = ((i * 2654435761usize) % 1000) as f64 / 1000.0;
        if u < p { 1.0 } else { 0.0 }
    }));
    let z: Array1<f64> =
        Array1::from_iter((0..n).map(|i| -1.0 + 2.0 * ((i % 9) as f64 + 0.5) / 9.0));
    let weights = Array1::from_elem(n, 1.0);
    // Marginal covariate column (intercept + this) for a well-identified,
    // less-coupled marginal block.
    let marginal_cov: Array1<f64> = data.column(2).to_owned();

    // Base matern slope spec. Freeze the centers ONCE at the base
    // length-scale so the FD perturbations only move `length_scale`, not the
    // basis centers (centers held fixed ⇒ the ψ FD is well-defined). Fewer
    // centers ⇒ fewer penalty components ⇒ less marginal/slope coupling.
    let base_length_scale = 1.1_f64;
    let make_spec = |length_scale: f64| TermCollectionSpec {
        level: Default::default(),
        linear_terms: Vec::new(),
        random_effect_terms: Vec::new(),
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "spatial_slope".to_string(),
            basis: SmoothBasisSpec::Matern {
                feature_cols: vec![0, 1],
                spec: MaternBasisSpec {
                    periodic: None,
                    center_strategy: CenterStrategy::EqualMass { num_centers: 4 },
                    length_scale: gam_terms::basis::MaternLengthScale::auto_resolved(length_scale),
                    nu: MaternNu::ThreeHalves,
                    include_intercept: false,
                    identifiability: Default::default(),
                    aniso_log_scales: None,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
        }],
    };
    let base_spec = make_spec(base_length_scale);
    let base_design =
        build_term_collection_design(data.view(), &base_spec).expect("base spatial design");
    let frozen_spec = freeze_term_collection_from_design(&base_spec, &base_design)
        .expect("freeze spatial spec (locks centers)");
    // A matern block produces SEVERAL penalty components (main smoothness +
    // nullspace/aux blocks), not one — so θ carries `n_rho` ρ coordinates on the
    // slope block plus the ψ length-scale axes. Discover the real count from
    // the design rather than assuming 1 (it's structural: same at every
    // length-scale).
    let n_rho = base_design.penalties_as_penalty_matrix().len();
    assert!(n_rho >= 1, "matern block must carry at least one penalty");

    // Build (family, specs, derivative_blocks, objective, gradient, Hessian) for a given ψ
    // offset (in −log(length_scale)) and ρ offset. ψ-offset δ ⇒ length_scale =
    // base * exp(−δ); the frozen centers are reused, so only the kernel
    // length-scale moves. Returns the full θ=(ρ,ψ) outer gradient + dense
    // Hessian from the profiled joint-hyper evaluator.
    let y_arc = Arc::new(y);
    let z_arc = Arc::new(z);
    let w_arc = Arc::new(weights);
    let outer_at = |psi_offset: f64, rho_offset: f64, mode: EvalMode| {
        // Rebuild the frozen spec at the perturbed length-scale by mutating only
        // the matern `length_scale` field (centers stay frozen).
        let mut spec = frozen_spec.clone();
        if let SmoothBasisSpec::Matern { spec: ms, .. } = &mut spec.smooth_terms[0].basis {
            ms.length_scale
                .set_resolved(base_length_scale * (-psi_offset).exp());
        }
        // Moving the length scale moves the term's design, and a frozen parametric
        // residualization chart's row-space correction with it; the canonical setter
        // (`set_spatial_length_scale`) marks it stale so the rebuild re-derives it on
        // this design. Replaying the base ψ's correction here would difference
        // `X(ψ)·T − C·R(ψ₀)` instead of the design the analytic derivatives describe.
        if psi_offset != 0.0
            && let Some(chart) = spec.smooth_terms[0].frozen_parametric_residualization.as_mut()
        {
            chart.correction_is_stale = true;
        }
        let design = build_term_collection_design(data.view(), &spec).expect("perturbed design");
        // ψ derivative blocks for the slope spatial block at this length-scale.
        let slope_psi = build_block_spatial_psi_derivatives(data.view(), &spec, &design)
            .expect("spatial psi derivatives")
            .expect("spatial psi derivative rows");
        let hyper_layout =
            bms_test_design_hyper_layout(vec![Vec::new(), slope_psi], array![psi_offset]);

        // Well-identified marginal block: [intercept | covariate] (p=2), so the
        // marginal is not degenerate and is less coupled to the slope block.
        // The matern slope block carries the spatial design + its penalties.
        let p_log = design.design.ncols();
        let marginal_mat =
            Array2::from_shape_fn((n, 2), |(r, c)| if c == 0 { 1.0 } else { marginal_cov[r] });
        let marginal_design =
            DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(marginal_mat));
        let slope_design = design.design.clone();

        let family = BernoulliMarginalSlopeFamily {
            jeffreys_armed: true,
            y: Arc::clone(&y_arc),
            weights: Arc::clone(&w_arc),
            z: Arc::clone(&z_arc),
            marginal_design: marginal_design.clone(),
            slope_design: slope_design.clone(),
            ..default_test_family()
        };

        // Block specs: marginal (intercept, no penalty), slope (matern design
        // + its `n_rho` penalty components).
        let slope_penalties: Vec<PenaltyMatrix> = design.penalties_as_penalty_matrix();
        assert_eq!(
            slope_penalties.len(),
            n_rho,
            "matern penalty count must be structural (same as the base design)"
        );
        let mut marginal_spec = dummy_blockspec(2, n);
        marginal_spec.design = marginal_design;
        let mut slope_spec = dummy_blockspec(p_log, n);
        slope_spec.design = slope_design;
        // initial_log_lambdas MUST match penalty count (validate_blockspec_consistency).
        slope_spec.initial_log_lambdas = Array1::zeros(slope_penalties.len());
        slope_spec.nullspace_dims = design.nullspace_dims.clone();
        slope_spec.penalties = slope_penalties;
        let specs = vec![marginal_spec, slope_spec];

        // θ = [ρ_0..ρ_{n_rho-1}, ψ_0..]. The ρ block is shifted UNIFORMLY by
        // rho_offset (so the ρ-FD direction below is the all-ones ρ block); ψ_dim
        // comes from the spatial derivative blocks (evaluated at ψ=0 of the
        // perturbed center).
        let rho = Array1::from_elem(n_rho, 0.1_f64 + rho_offset);

        // The outer ψ-gradient this gate asserts is the ENVELOPE gradient
        // `a + ½tr(H⁻¹Ḣ) − ½tr(S⁺Ṡ)`, which equals the centered FD of the
        // RE-SOLVED outer value ONLY when the inner solve sits at the penalized
        // KKT point (residual r → 0): the β-response `−coord.gᵀ(H⁻¹r)` that both
        // the analytic correction and the FD would otherwise carry is amplified
        // by `‖H⁻¹‖` and, for this near-singular matern H (log|H|≈13), a default
        // `inner_tol = 1e-6` (⇒ r ≈ 5e-6) inflates it to O(1.5) — swamping the
        // true ψ-gradient and breaking the FD comparison even though the
        // analytic envelope gradient is exact. Drive the inner solve to a tight
        // KKT residual so the envelope identity holds and the FD-of-value is a
        // valid ground truth for the ψ outer gradient.
        // Drive the inner solve to a TIGHT penalized-KKT residual so the
        // envelope identity `dV/dψ = a + ½tr(H⁻¹Ḣ) − ½tr(S⁺Ṡ)` holds and the
        // centered FD of the re-solved outer value is a valid ground truth for
        // the ψ outer gradient. NOTE: `evaluate_custom_family_joint_hyper` runs
        // the inner solve at `max(outer_tol, 1e-10)` (the
        // DIRECT_JOINT_HYPER_INNER_TOL_FLOOR in
        // `derivative_quality_options`), so requesting a tiny
        // `inner_tol` alone is silently clamped UP to the *default* `outer_tol`
        // (1e-5) — five orders of magnitude looser than intended, at which the
        // near-singular matern H (log|H|≈13) amplifies the β-response KKT term
        // by ‖H⁻¹‖ and swamps the true ψ-gradient (the +0.12-vs-FD-(-1.39)
        // disagreement). Pin `outer_tol` to the floor too so the effective
        // inner target is 1e-10 (r≈5e-10 ⇒ the amplified term is ~1e-5, far
        // below the 2e-3 gate tolerance) and the envelope gradient is exact.
        let opts = BlockwiseFitOptions {
            inner_tol: 1e-12,
            outer_tol: 1e-10,
            ..BlockwiseFitOptions::default()
        };
        let res = evaluate_custom_family_joint_hyper(
            &family,
            &specs,
            &opts,
            &rho,
            &hyper_layout,
            None,
            mode,
        )
        .expect("joint hyper eval");
        assert!(
            res.inner_converged,
            "inner solve must converge for valid outer derivatives"
        );
        (res.objective, res.gradient, res.outer_hessian)
    };

    // Base point: analytic gradient + Hessian over θ=(ρ,ψ).
    let (_, grad0, hess0) = outer_at(0.0, 0.0, EvalMode::ValueGradientHessian);
    let theta_dim = grad0.len();
    let psi_dim = theta_dim - n_rho;
    assert!(
        psi_dim >= 1,
        "fixture must expose at least one spatial ψ axis"
    );
    // #740 forces a matrix-free OPERATOR route when the contracted ψψ hook is present. That
    // hook prices the explicit Jeffreys ψψ term from the observed `hessian_psi`, and this
    // fixture arms BMS's Jeffreys term on the expected information, so the exact per-pair
    // route runs and returns the dense outer Hessian (gam#2922). The finite-difference gate
    // below checks that representation.
    assert!(
        matches!(&hess0, gam_problem::HessianValue::Dense(_)),
        "an armed expected-information Jeffreys term keeps the per-pair ψψ route, got {hess0:?}"
    );
    let hess0_dense = hess0
        .materialize_dense()
        .expect("materialize outer Hessian")
        .expect("outer Hessian over (ρ,ψ) present");

    let eps = 1e-4_f64;

    // The single spatial length-scale knob maps to one ψ offset; restrict to one
    // ψ axis so the ψ FD perturbation is unambiguous.
    assert_eq!(
        psi_dim, 1,
        "FD ψ arm assumes one spatial ψ axis (one length-scale)"
    );

    let (cost_plus, _, _) = outer_at(eps, 0.0, EvalMode::ValueOnly);
    let (cost_minus, _, _) = outer_at(-eps, 0.0, EvalMode::ValueOnly);
    let fd_psi_gradient = (cost_plus - cost_minus) / (2.0 * eps);
    let analytic_psi_gradient = grad0[n_rho];
    let psi_gradient_scale = 1.0 + analytic_psi_gradient.abs().max(fd_psi_gradient.abs());
    let psi_gradient_rel = (analytic_psi_gradient - fd_psi_gradient).abs() / psi_gradient_scale;
    assert!(
        psi_gradient_rel < 2e-6,
        "outer ψ gradient disagrees with centered FD of the outer value: analytic={}, fd={}, \
         rel={psi_gradient_rel:.3e}",
        analytic_psi_gradient,
        fd_psi_gradient
    );

    // Centered FD of the outer GRADIENT along a θ direction `dir` of length
    // theta_dim = n_rho + 1. The ρ block (dir[0..n_rho]) is shifted UNIFORMLY by
    // its common value (the directions below set it all-ones or all-zeros), and
    // the ψ component (dir[n_rho]) shifts the length-scale (−log scale). Rebuild
    // design+blocks at ±eps·dir, take (g(+)-g(-))/2eps. Compare to H·dir.
    let fd_along = |dir: &Array1<f64>| -> Array1<f64> {
        let rho_step = dir[0]; // ρ block is uniform in the directions used below
        let psi_step = dir[n_rho];
        let (_, gp, _) = outer_at(eps * psi_step, eps * rho_step, EvalMode::ValueAndGradient);
        let (_, gm, _) = outer_at(-eps * psi_step, -eps * rho_step, EvalMode::ValueAndGradient);
        (&gp - &gm).mapv(|v| v / (2.0 * eps))
    };

    let all_match = std::cell::Cell::new(true);
    let assert_matches_fd = |analytic: &Array1<f64>, fd: &Array1<f64>, label: &str, route: &str| {
        for k in 0..theta_dim {
            let scale = 1.0 + analytic[k].abs().max(fd[k].abs());
            let rel = (analytic[k] - fd[k]).abs() / scale;
            eprintln!("[{label} {route}] component={k} analytic={:.12e} fd={:.12e} relative_error={rel:.3e}", analytic[k], fd[k]);
            all_match.set(all_match.get() && rel < 2e-6);
        }
    };
    let check = |dir: Array1<f64>, label: &str| {
        let fd = fd_along(&dir);
        let dense_hvp = hess0_dense.dot(&dir);
        assert_matches_fd(&dense_hvp, &fd, label, "dense-materialized");
    };

    // Pure-ψ: ρ block all-zero, ψ = 1.
    let mut pure_psi = Array1::<f64>::zeros(theta_dim);
    pure_psi[n_rho] = 1.0;
    check(pure_psi, "pure-ψ");
    let mut pure_rho = Array1::<f64>::ones(theta_dim);
    pure_rho[n_rho] = 0.0;
    check(pure_rho, "pure-ρ");
    // Mixed-ρψ: ρ block all-ones + ψ = 1 — perturbs ρ and ψ together; exposes a
    // ρψ/ψψ block-split error that pure-ρ and pure-ψ would both miss.
    let mut mixed = Array1::<f64>::ones(theta_dim);
    mixed[n_rho] = 1.0;
    check(mixed, "mixed-ρψ");
    assert!(all_match.get(), "outer Hessian must match the gradient derivative in every direction and representation; component errors printed above");
}

/// The batched first and second directional derivatives of the rigid Hessian
/// (#979) against one row-by-row scatter per coefficient axis.
#[test]
fn bernoulli_rigid_batched_all_axes_derivatives_match_the_per_axis_scatter() {
    use crate::row_kernel::{
        RowSet, row_kernel_directional_derivative, row_kernel_directional_derivative_all_axes,
        row_kernel_second_directional_derivative,
        row_kernel_second_directional_derivative_all_axes,
    };

    // Several columns in both blocks and predictors that differ between rows.
    let n = 40usize;
    let marginal_design = Array2::from_shape_fn((n, 3), |(i, j)| {
        1.0 + 0.37 * (((i * 7 + j * 11) % 9) as f64 - 4.0)
    });
    let slope_design = Array2::from_shape_fn((n, 2), |(i, j)| {
        0.5 + 0.21 * (((i * 5 + j * 3) % 7) as f64 - 3.0)
    });
    let p = 5;
    let states = vec![
        ParameterBlockState {
            beta: array![0.1, 0.2, 0.3],
            eta: Array1::from_shape_fn(n, |i| -0.8 + 0.05 * i as f64),
        },
        ParameterBlockState {
            beta: array![-0.05, -0.1],
            eta: Array1::from_shape_fn(n, |i| 0.4 - 0.02 * i as f64),
        },
    ];
    let delta: Vec<f64> = (0..p).map(|a| 0.3 - 0.13 * a as f64).collect();
    for frailty in [None, Some(0.7_f64)] {
        let family = BernoulliMarginalSlopeFamily {
            gaussian_frailty_sd: frailty,
            marginal_design: dense_design(marginal_design.clone()),
            slope_design: dense_design(slope_design.clone()),
            ..make_rigid_test_family(n)
        };
        let kernel = super::row_kernel::BernoulliRigidRowKernel::new(family, states.clone());
        let first = row_kernel_directional_derivative_all_axes(&kernel, &RowSet::All)
            .expect("batched first derivatives");
        let second =
            row_kernel_second_directional_derivative_all_axes(&kernel, &RowSet::All, &delta)
                .expect("batched second derivatives");
        assert_eq!((first.len(), second.len()), (p, p));
        for a in 0..p {
            let mut axis = vec![0.0_f64; p];
            axis[a] = 1.0;
            let first_scatter = row_kernel_directional_derivative(&kernel, &RowSet::All, &axis)
                .expect("first derivative along one axis");
            let second_scatter =
                row_kernel_second_directional_derivative(&kernel, &RowSet::All, &delta, &axis)
                    .expect("second derivative along one axis");
            for (order, batched, scatter) in [
                ("first", &first[a], &first_scatter),
                ("second", &second[a], &second_scatter),
            ] {
                let gap = rel_diff(batched, scatter);
                assert!(gap < 1e-10, "frailty {frailty:?}, {order}, axis {a}: gap {gap:e}");
                assert!(
                    batched
                        .indexed_iter()
                        .all(|((i, j), value)| (value - batched[[j, i]]).abs() < 1e-12),
                    "frailty {frailty:?}, {order}, axis {a} should be symmetric: {batched}"
                );
            }
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// #1028 / #905 — Murphy–Topel generated-regressor correction assembly.
// These pin the engine-agnostic assembly that turns the ONE outstanding
// engine quantity (the per-row slope-score sensitivity to the calibrated score
// s_i = ∂score_β,i/∂ζ_i) into the full correction (Vb·G)·V₁·(Vb·G)ᵀ. The only
// missing piece for end-to-end is threading s_i out of the shared joint engine
// (the #932 z-jet channel); everything here is exact and complete.

use gam_linalg::utils::splitmix64;
/// Deterministic splitmix64 → standard-normal sampler for the Monte-Carlo
/// oracle below (self-contained so the test carries no RNG dev-dependency and
/// is bit-reproducible across machines).
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        splitmix64(&mut self.state)
    }

    /// Uniform in (0, 1).
    fn next_unit(&mut self) -> f64 {
        // 53-bit mantissa, shifted off exact 0.
        ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / 9_007_199_254_740_992.0)
    }

    /// Standard normal via Box–Muller (one draw per call).
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_unit();
        let u2 = self.next_unit();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// Shifts component `k` of `θ₁ = (mean_coeffs, variance stage)` by `delta`, in
/// the order of [`LatentZConditionalCalibration::zeta_theta1_jacobian_row`]: the
/// variance stage is `log_var_coeffs` when the Breusch-Pagan stage fired and
/// the log of the estimated constant `homoskedastic_var` when it did not
/// (gam#3030, gam#4019).
fn shift_theta1_component(cal: &mut LatentZConditionalCalibration, k: usize, delta: f64) {
    let dm = cal.mean_coeffs.len();
    if k < dm {
        cal.mean_coeffs[k] += delta;
    } else if cal.log_var_coeffs.is_empty() {
        assert_eq!(k, dm, "constant variance stage has one component");
        cal.homoskedastic_var *= delta.exp();
    } else {
        cal.log_var_coeffs[k - dm] += delta;
    }
}

/// #1028 acceptance — Murphy–Topel generated-regressor SE correction oracle.
///
/// Murphy–Topel (1985) propagates the FIRST-STAGE PARAMETER uncertainty
/// `Var(θ̂₁) = V₁` into the second-stage slope covariance,
/// `V_β = Vb + (Vb·G) V₁ (Vb·G)ᵀ`, with the cross term
/// `G = Σ_i (∂score_β,i/∂ζ_i)(∂ζ_i/∂θ₁)`. It models the variance β̂ inherits
/// because the calibrated regressor `ζ̂(θ̂₁)` is built from an ESTIMATED
/// `θ̂₁ ~ N(θ₁, V₁)`. A full "resample the whole dataset" sampling experiment
/// does NOT isolate this: there, β̂'s variance is dominated by the
/// errors-in-variables discrepancy `ζ̂ − ζ*` (the slope is fit on `ζ̂` while the
/// outcome tracks the true `ζ*`), a larger, different effect that no first-order
/// θ̂₁-propagation formula targets. This oracle isolates exactly the MT channel:
/// hold ONE fixed dataset and ONE fitted calibration, then parametric-bootstrap
/// the first stage `θ̂₁* ~ N(θ̂₁, V₁)`, rebuild `ζ̂(θ̂₁*)`, and refit the slope.
/// The empirical variance of β̂ over the θ̂₁* draws is, to first order, the
/// Murphy–Topel term, and we assert the implemented `(Vb·G) V₁ (Vb·G)ᵀ` matches
/// it — plus a finite-difference oracle pinning the per-component sensitivity
/// `∂β̂/∂θ₁ = Vb·G` against a refit of β̂.
#[test]
fn murphy_topel_correction_matches_two_stage_sampling_variance() {
    // Murphy–Topel (1985) propagates the FIRST-STAGE PARAMETER uncertainty
    // Var(θ̂₁) into the second-stage slope covariance:
    //   V_β = Vb + (Vb·G) V₁ (Vb·G)ᵀ,  G = Σ_i (∂score_β,i/∂ζ_i)(∂ζ_i/∂θ₁).
    // It is NOT an errors-in-variables correction: the inflation it models is the
    // variance β̂ inherits because the calibrated regressor ζ̂(θ̂₁) is built from an
    // ESTIMATED θ̂₁ ~ N(θ₁, V₁), holding the second-stage outcome's own noise
    // fixed. The earlier "two-stage sampling" fixture redrew the WHOLE dataset
    // each replicate, so its empirical Var(β̂) was dominated by the
    // errors-in-variables discrepancy ζ̂−ζ* (the fit uses ζ̂ while y is generated
    // from ζ*) — a different, larger effect that no first-order θ̂₁-propagation
    // formula targets, which is why that assertion was structurally unattainable.
    //
    // This oracle isolates exactly the MT effect: ONE fixed dataset and ONE fitted
    // calibration, then a parametric bootstrap of the first stage θ̂₁* ~ N(θ̂₁, V₁).
    // For each draw we rebuild ζ̂(θ̂₁*) and refit the slope; the empirical variance
    // of β̂ over the θ̂₁* draws is, to first order, exactly the Murphy–Topel term.
    // We assert the implemented `(Vb·G) V₁ (Vb·G)ᵀ` matches that bootstrap
    // variance, AND (FD oracle) that the analytic ∂β̂/∂θ₁ = Vb·G the term is built
    // from matches a finite difference of the refit β̂ in θ̂₁.
    let n = 400usize;
    let gamma = 0.9_f64; // true conditional-mean slope E[z|C] = γ·C
    let beta_true = 1.2_f64; // stage-2 slope
    let sigma = 0.4_f64; // stage-2 residual sd
    let z_noise_sd = 0.8_f64; // idiosyncratic part of z

    let c = Array1::from_iter((0..n).map(|i| (i as f64) / (n as f64 - 1.0) * 2.0 - 1.0));
    let a_block = c.clone().insert_axis(ndarray::Axis(1));

    let mut rng = SplitMix64::new(0x1028_BEEF_C0DE_2026);
    // --- ONE fixed dataset ---
    let u = Array1::from_iter((0..n).map(|_| rng.next_normal()));
    let z = Array1::from_iter((0..n).map(|i| gamma * c[i] + z_noise_sd * u[i]));
    let y = Array1::from_iter((0..n).map(|i| beta_true * u[i] + sigma * rng.next_normal()));
    let weights = Array1::ones(n);

    // --- STAGE 1: the production conditional-location gate, fit ONCE ---
    let cal = fit_conditional_latent_calibration_if_needed(&z, &weights, a_block.view())
        .expect("stage-1 gate must not error")
        .expect("stage-1 conditional gate must fire on the conditional shift");
    let zeta = cal
        .apply(z.view(), a_block.view())
        .expect("stage-1 calibration applies");

    // --- STAGE 2: slope on the calibrated regressor, fit ONCE ---
    let refit_beta = |cal_ref: &LatentZConditionalCalibration| -> f64 {
        let zh = cal_ref.apply(z.view(), a_block.view()).expect("apply");
        let szz: f64 = zh.iter().map(|&zz| zz * zz).sum();
        let szy: f64 = zh.iter().zip(y.iter()).map(|(&zz, &yy)| zz * yy).sum();
        szy / szz
    };
    let beta_hat = refit_beta(&cal);
    let s_zz: f64 = zeta.iter().map(|&zz| zz * zz).sum();
    let vb_scalar = sigma * sigma / s_zz; // naive Vb = σ²/Σζ̂²

    // --- the implemented Murphy–Topel term (the quantity under test) ---
    let dim_theta1 = cal.theta1_dim();
    let mut g = Array1::<f64>::zeros(dim_theta1);
    for i in 0..n {
        let dscore_dzeta = (y[i] - 2.0 * beta_hat * zeta[i]) / (sigma * sigma);
        let jz = cal.zeta_theta1_jacobian_row(z[i], a_block.row(i));
        for k in 0..dim_theta1 {
            g[k] += dscore_dzeta * jz[k];
        }
    }
    let v1 = cal.theta1_covariance();
    let vbg = g.mapv(|gk| vb_scalar * gk); // Vb·G (row), == ∂β̂/∂θ₁ up to sign
    let mt_correction: f64 = vbg.dot(&v1.dot(&vbg)); // (Vb·G) V₁ (Vb·G)ᵀ
    assert!(
        mt_correction >= -1e-14,
        "Murphy–Topel correction must be PSD (≥0); got {mt_correction:.3e}"
    );

    // --- SIGNED FD ORACLE (#1131): ∂β̂/∂θ₁ (refit) vs the analytic Vb·G ---
    // The MT term `(Vb·G)V₁(Vb·G)ᵀ` is invariant to the overall sign of Vb·G (it
    // is a quadratic form), but the SIGNED sensitivity Vb·G must equal the true
    // ∂β̂/∂θ₁ in BOTH sign and magnitude, or any signed downstream consumer (a
    // first-order bias/coverage adjustment, a cross-covariance) gets the wrong
    // sign. We assert the SIGNED equality fd == +vbg[k] (NOT |fd|==|analytic|).
    // With the log-likelihood-score convention here (dscore_dzeta =
    // ∂(log L)/∂β∂ζ = (y−2β̂ζ̂)/σ²) and vb=σ²/Σζ̂², the IFT on ∂(log L)/∂β=0 gives
    // ∂β̂/∂θ₁ = +H_β⁻¹·G = +Vb·G.
    let h = 1e-5_f64;
    for k in 0..dim_theta1 {
        let mut cal_p = cal.clone();
        shift_theta1_component(&mut cal_p, k, h);
        let mut cal_m = cal.clone();
        shift_theta1_component(&mut cal_m, k, -h);
        let fd = (refit_beta(&cal_p) - refit_beta(&cal_m)) / (2.0 * h);
        let analytic = vbg[k];
        // SIGNED tolerance check: fd and analytic must agree including sign.
        assert!(
            (fd - analytic).abs() <= 1e-4 + 1e-3 * fd.abs(),
            "MT sensitivity ∂β̂/∂θ₁[{k}] disagrees with finite difference in sign \
             or magnitude: analytic(Vb·G)={analytic:.6e} fd={fd:.6e}"
        );
        // Lock the SIGN explicitly: when the sensitivity is non-negligible, the
        // analytic Vb·G and the FD refit slope must share the same sign — this is
        // the assertion that would have caught the #1131 flip (it was masked when
        // the test reconstructed G with the LL-score sign manually; we now also
        // cross-check the PRODUCTION assembly below).
        if fd.abs() > 1e-6 {
            assert!(
                analytic.signum() == fd.signum(),
                "MT sensitivity ∂β̂/∂θ₁[{k}] has the WRONG SIGN: \
                 analytic(Vb·G)={analytic:.6e} fd={fd:.6e}"
            );
        }
    }

    // --- SIGNED FD ORACLE vs the PRODUCTION assembly (#1131) ---
    // The block above reconstructs G from the scalar Gaussian score by hand. Here
    // we assert the SIGNED sensitivity ∂β̂/∂θ₁ = Vb·G as assembled by the
    // production rigid-standard-normal path (the mixed-z row jet → score_zeta
    // sensitivity → generated-regressor chain) carries the same sign as the FD
    // refit slope. The production `s_i` is the LOG-LIKELIHOOD-score mixed partial
    // (#1131 negates the NLL jet at the source), so its Vb·G must be +∂β̂/∂θ₁.
    {
        // Production-shaped 1-D Gaussian second stage: the slope acts on the
        // single calibrated regressor ζ̂ with σ² residual variance, so the
        // reduced-frame score sensitivity is the scalar s_i = ∂²(log L_i)/∂β∂ζ_i =
        // ∂/∂ζ[(y_i−βζ̂_i)ζ̂_i/σ²] at β̂ = (y_i−2β̂ζ̂_i)/σ², contracted through the
        // unit design (p_β = 1, the slope's own regressor). This is the SAME
        // log-likelihood-score convention the rigid-standard-normal kernel emits.
        let s_prod = Array2::from_shape_fn((n, 1), |(i, _)| {
            (y[i] - 2.0 * beta_hat * zeta[i]) / (sigma * sigma)
        });
        let vb_mat = ndarray::array![[vb_scalar]];
        let mut j_zeta = Array2::<f64>::zeros((n, dim_theta1));
        for i in 0..n {
            let j_row = cal.zeta_theta1_jacobian_row(z[i], a_block.row(i));
            assert_eq!(j_row.len(), dim_theta1);
            for k in 0..dim_theta1 {
                j_zeta[[i, k]] = j_row[k];
            }
        }
        let vbg_prod = cal
            .beta_theta1_sensitivity(s_prod.view(), j_zeta.view(), vb_mat.view())
            .expect("production signed sensitivity assembles");
        assert_eq!(vbg_prod.dim(), (1, dim_theta1));
        for k in 0..dim_theta1 {
            let mut cal_p = cal.clone();
            shift_theta1_component(&mut cal_p, k, h);
            let mut cal_m = cal.clone();
            shift_theta1_component(&mut cal_m, k, -h);
            let fd = (refit_beta(&cal_p) - refit_beta(&cal_m)) / (2.0 * h);
            let analytic = vbg_prod[[0, k]];
            assert!(
                (fd - analytic).abs() <= 1e-4 + 1e-3 * fd.abs(),
                "production MT signed sensitivity ∂β̂/∂θ₁[{k}] disagrees with FD: \
                 analytic(Vb·G)={analytic:.6e} fd={fd:.6e}"
            );
            if fd.abs() > 1e-6 {
                assert!(
                    analytic.signum() == fd.signum(),
                    "production MT signed sensitivity ∂β̂/∂θ₁[{k}] WRONG SIGN: \
                     analytic(Vb·G)={analytic:.6e} fd={fd:.6e}"
                );
            }
        }
    }

    // --- BOOTSTRAP ORACLE: parametric first-stage resampling θ̂₁* ~ N(θ̂₁, s²V₁) ---
    // The Murphy–Topel term is the FIRST-ORDER (delta-method) propagation of the
    // first-stage covariance into β̂: `(Vb·G) V₁ (Vb·G)ᵀ`. The refit slope β̂(θ₁) is
    // a NONLINEAR function of θ₁ (β̂ = Σζ̂y/Σζ̂² is a ratio, and ζ̂ = (z−m)/√v is
    // nonlinear in the variance coefficients), so the variance of β̂ under a
    // full-magnitude Gaussian perturbation of θ̂₁ carries a second-order curvature
    // term ON TOP of the first-order MT term — at this V₁ the curvature nearly
    // doubles it (ratio_mt_boot≈0.54). That excess is a real higher-order effect,
    // not an MT defect (the FD oracle above already certifies ∂β̂/∂θ₁ = Vb·G
    // exactly), and no first-order formula can or should reproduce it.
    //
    // To test the channel the MT term ACTUALLY computes, shrink the perturbation
    // by a scale `s`: with θ̂₁* = θ̂₁ + s·L·N(0,I), Var(β̂*) = s²·(Vb·G)V₁(Vb·G)ᵀ +
    // O(s⁴) curvature. Comparing boot_var against the correspondingly-scaled
    // first-order prediction `s²·mt_correction` isolates the first-order term: the
    // O(s⁴) curvature is suppressed to a few percent at s=0.25 (s²≈0.0625 times
    // the ≈0.85 curvature/first-order ratio ⇒ ≲6% residual), while MC noise stays
    // controlled at 20000 draws. This asserts the MT formula against the exact
    // first-order propagation variance it targets — strictly the right oracle.
    let pert_scale = 0.25_f64;
    let mt_first_order_scaled = pert_scale * pert_scale * mt_correction;
    // Lower Cholesky V₁ = L Lᵀ (small dim_theta1; V₁ is the PSD stacked sandwich).
    let chol = {
        let p = dim_theta1;
        let mut l = Array2::<f64>::zeros((p, p));
        for i in 0..p {
            for j in 0..=i {
                let mut sum = v1[[i, j]];
                for k in 0..j {
                    sum -= l[[i, k]] * l[[j, k]];
                }
                if i == j {
                    l[[i, j]] = sum.max(0.0).sqrt();
                } else {
                    let ljj = l[[j, j]];
                    l[[i, j]] = if ljj > 0.0 { sum / ljj } else { 0.0 };
                }
            }
        }
        l
    };
    let boot = 20000usize;
    let mut boot_mean = 0.0_f64;
    let mut boot_m2 = 0.0_f64;
    for b in 0..boot {
        // θ̂₁* = θ̂₁ + s·L·standard-normal (shrunk perturbation, see above).
        let stdn: Vec<f64> = (0..dim_theta1).map(|_| rng.next_normal()).collect();
        let mut cal_star = cal.clone();
        for r in 0..dim_theta1 {
            let mut delta = 0.0_f64;
            for col in 0..=r {
                delta += chol[[r, col]] * stdn[col];
            }
            delta *= pert_scale;
            shift_theta1_component(&mut cal_star, r, delta);
        }
        let beta_star = refit_beta(&cal_star);
        let nb = (b + 1) as f64;
        let d = beta_star - boot_mean;
        boot_mean += d / nb;
        boot_m2 += d * (beta_star - boot_mean);
    }
    let boot_var = boot_m2 / (boot as f64 - 1.0);

    println!(
        "[MT-oracle] mt_correction={mt_correction:.6e} boot_var={boot_var:.6e} \
         mt_first_order_scaled={mt_first_order_scaled:.6e} naive_vb={vb_scalar:.6e} \
         pert_scale={pert_scale:.3} inflation={:.4} ratio_scaled={:.4} beta_hat={beta_hat:.5}",
        (vb_scalar + mt_correction).sqrt() / vb_scalar.sqrt(),
        mt_first_order_scaled / boot_var,
    );

    // (1) The correction is materially non-zero (the gate fires; θ̂₁ carries real
    //     uncertainty into ζ̂), so the corrected slope SE strictly exceeds naive.
    assert!(
        mt_correction > 0.05 * vb_scalar,
        "Murphy–Topel correction must materially inflate the naive Vb: \
         correction={mt_correction:.6e} naive_vb={vb_scalar:.6e}"
    );

    // (2) The implemented MT term matches the FIRST-ORDER first-stage-propagation
    //     variance of the refit slope — the core acceptance criterion. Measured by
    //     the shrunk-perturbation bootstrap (s=0.25), whose variance is
    //     s²·(Vb·G)V₁(Vb·G)ᵀ to leading order, compared against the matching
    //     s²·mt_correction. The band absorbs the 20000-draw Monte-Carlo error
    //     (≈1% on a variance) plus the residual O(s²)≈few-% curvature that the
    //     shrink suppresses but does not fully eliminate; a structurally wrong G or
    //     V₁ would mismatch by a factor, not a few percent.
    let rel_err = (mt_first_order_scaled - boot_var).abs() / boot_var;
    assert!(
        rel_err < 0.10,
        "Murphy–Topel correction must match the first-order first-stage bootstrap \
         variance of β̂: mt_first_order_scaled={mt_first_order_scaled:.6e} \
         boot_var={boot_var:.6e} (pert_scale={pert_scale:.3}, rel_err={rel_err:.4})"
    );
}

// ── gam#979 Jeffreys wide-p contracted-trace-Hessian FD verification ──

/// Rigid two-column-per-block fixture for the contracted-trace-Hessian FD
/// check: `p_marginal = p_slope = 2` (intercept + slope column each) so
/// the O(p_block²) row contraction exercises off-diagonal (a≠b) terms, not
/// just the degenerate p=1 case covered elsewhere in this file.
fn make_jeffreys_contracted_trace_test_family(n: usize) -> BernoulliMarginalSlopeFamily {
    let y: Array1<f64> =
        Array1::from_iter((0..n).map(|i| if (i * 23 + 5) % 6 >= 3 { 1.0 } else { 0.0 }));
    let weights: Array1<f64> =
        Array1::from_iter((0..n).map(|i| 0.6 + ((i * 17 + 3) % 5) as f64 * 0.08));
    let z: Array1<f64> = Array1::from_iter(
        (0..n).map(|i| -1.6 + 3.2 * (((i * 19 + 7) % n) as f64 + 0.5) / (n as f64)),
    );
    let marginal_design = Array2::from_shape_fn((n, 2), |(i, j)| {
        if j == 0 {
            1.0
        } else {
            -0.5 + 1.0 * (((i * 31 + 11) % n) as f64) / (n as f64)
        }
    });
    let slope_design = Array2::from_shape_fn((n, 2), |(i, j)| {
        if j == 0 {
            1.0
        } else {
            -0.4 + 0.8 * (((i * 37 + 13) % n) as f64) / (n as f64)
        }
    });
    test_family_with_dense_designs(y, weights, z, marginal_design, slope_design)
}

/// `tr(W · I_J(β_flat))` for the rigid marginal-slope Jeffreys information (the expected
/// information since gam#2922), where `β_flat = [β_marginal (2), β_slope (2)]`. Used as the
/// scalar probe function for the central-second-difference oracle below.
fn jeffreys_trace_test_trace_of_hessian_at(
    family: &BernoulliMarginalSlopeFamily,
    specs: &[ParameterBlockSpec],
    weight: &Array2<f64>,
    beta_flat: &Array1<f64>,
) -> f64 {
    let beta_m = beta_flat.slice(ndarray::s![0..2]).to_owned();
    let beta_g = beta_flat.slice(ndarray::s![2..4]).to_owned();
    let eta_m = family.marginal_design.to_dense().to_owned().dot(&beta_m);
    let eta_g = family.slope_design.to_dense().to_owned().dot(&beta_g);
    let states = vec![
        ParameterBlockState {
            beta: beta_m,
            eta: eta_m,
        },
        ParameterBlockState {
            beta: beta_g,
            eta: eta_g,
        },
    ];
    let information = family
        .joint_jeffreys_information_with_specs(&states, specs)
        .expect("joint_jeffreys_information_with_specs")
        .expect("joint_jeffreys_information_with_specs some");
    // tr(W I) = Σ_ij W_ij I_ij for symmetric W, I (I_ji = I_ij).
    (weight * &information).sum()
}

#[test]
fn bernoulli_jeffreys_contracted_trace_hessian_matches_fd_of_trace() {
    let n = 80usize;
    let family = make_jeffreys_contracted_trace_test_family(n);
    let specs = vec![dummy_blockspec(2, n), dummy_blockspec(2, n)];
    let beta0 = array![0.25, -0.18, 0.12, 0.22];
    let beta_m0 = beta0.slice(ndarray::s![0..2]).to_owned();
    let beta_g0 = beta0.slice(ndarray::s![2..4]).to_owned();
    let eta_m0 = family.marginal_design.to_dense().to_owned().dot(&beta_m0);
    let eta_g0 = family.slope_design.to_dense().to_owned().dot(&beta_g0);
    let states0 = vec![
        ParameterBlockState {
            beta: beta_m0,
            eta: eta_m0,
        },
        ParameterBlockState {
            beta: beta_g0,
            eta: eta_g0,
        },
    ];

    // Fixed asymmetric-then-symmetrized 4x4 trace weight `W` (deterministic
    // pseudo-noise pattern, no RNG dependency).
    let mut w_raw = Array2::<f64>::zeros((4, 4));
    for i in 0..4 {
        for j in 0..4 {
            w_raw[[i, j]] = ((i * 7 + j * 13 + 3) % 11) as f64 * 0.1 - 0.5;
        }
    }
    let w_raw_t = w_raw.t().to_owned();
    let w = (&w_raw + &w_raw_t).mapv(|v| v * 0.5);

    let analytic = family
        .joint_jeffreys_information_contracted_trace_hessian_with_specs(&states0, &specs, &w)
        .expect("contracted trace hessian call")
        .expect("rigid path must supply the contracted completion");
    assert_eq!(analytic.dim(), (4, 4));

    let directions = [
        array![1.0, 0.0, 0.0, 0.0],
        array![0.0, 1.0, 0.0, 0.0],
        array![0.0, 0.0, 1.0, 0.0],
        array![0.0, 0.0, 0.0, 1.0],
        array![0.6, -0.4, 0.3, 0.5],
        array![-0.2, 0.7, -0.6, 0.1],
    ];
    let eps = 1e-3;
    for (idx, dir) in directions.iter().enumerate() {
        let step: Array1<f64> = dir.mapv(|v| v * eps);
        let beta_plus: Array1<f64> = &beta0 + &step;
        let beta_minus: Array1<f64> = &beta0 - &step;
        let plus = jeffreys_trace_test_trace_of_hessian_at(&family, &specs, &w, &beta_plus);
        let minus = jeffreys_trace_test_trace_of_hessian_at(&family, &specs, &w, &beta_minus);
        let center = jeffreys_trace_test_trace_of_hessian_at(&family, &specs, &w, &beta0);
        let fd_second = (plus - 2.0 * center + minus) / (eps * eps);
        let analytic_quad = dir.dot(&analytic.dot(dir));
        let rel = (fd_second - analytic_quad).abs() / fd_second.abs().max(1.0);
        assert!(
            rel < 1e-5,
            "direction {idx}: contracted trace-Hessian FD mismatch: \
             analytic={analytic_quad:.10e} fd={fd_second:.10e} rel={rel:.3e}"
        );
    }
}
