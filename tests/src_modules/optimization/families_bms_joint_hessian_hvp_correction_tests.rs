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
        latent_measure: skewed_empirical_measure(),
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

/// gam#740: the outer Hessian over `θ = (ρ, ψ)`, with `ψ = −log(length scale)`, is the difference of
/// the outer gradient, and the gradient's `ψ` entry that of the re-solved value, on a spatial fit.
/// Along `ρ`, along `ψ` and along both at once: only the difference of the gradient sees an error of
/// the `ψψ` block. The centers stay frozen, so a step in `ψ` moves the kernel and nothing else.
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

        // The outer ψ gradient is the envelope gradient `a + ½tr(H⁻¹Ḣ) − ½tr(S⁺Ṡ)`, the
        // derivative of the re-solved value only at a penalized KKT point: a residual `r` leaves
        // `−gᵀH⁻¹r` in the difference, and this near-singular `H` (log|H| ≈ 13) makes O(1) of the
        // default tolerance's `r ≈ 5e-6`. The inner solve runs at `max(outer_tol, 1e-10)`, so both
        // are tight.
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
    // This fixture arms BMS's Jeffreys term on the expected information, so the ψψ block is
    // priced pair by pair (gam#2922).
    let hess0_dense = hess0.expect("outer Hessian over (ρ,ψ) present");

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

/// gam#1131: the sensitivity `∂β̂/∂θ₁ = Vb·G` of a second-stage slope to the first stage it regresses
/// on, sign included, against refits of the slope at displaced first stages. The covariance
/// correction is a quadratic form in it and would not notice a flipped sign.
#[test]
fn a_slopes_sensitivity_to_its_first_stage_is_that_of_a_refit_1131() {
    let n = 400;
    let covariate = Array1::linspace(-1.0, 1.0, n);
    let wave = |rate: f64| {
        Array1::from_shape_fn(n, |i| std::f64::consts::SQRT_2 * (rate * i as f64 + 0.4).sin())
    };
    let own = wave(2.3);
    let z = &covariate * 0.9 + &own * 0.8;
    let y = &own * 1.2 + &wave(1.1) * 0.4;
    let conditioning = covariate.insert_axis(ndarray::Axis(1));
    let first_stage =
        fit_conditional_latent_calibration_if_needed(&z, &Array1::ones(n), conditioning.view())
            .expect("first stage")
            .expect("the score moves with the covariate");
    let calibrated = |stage: &LatentZConditionalCalibration| {
        stage.apply(z.view(), conditioning.view()).expect("calibrated score")
    };
    let refit = |stage: &LatentZConditionalCalibration| {
        let zeta = calibrated(stage);
        zeta.dot(&y) / zeta.dot(&zeta)
    };

    // At unit residual variance a row's log likelihood has `∂²/∂β∂ζ = y − 2βζ`, and the slope has
    // the covariance `1/Σζ²`.
    let (zeta, slope) = (calibrated(&first_stage), refit(&first_stage));
    let score_by_zeta = (&y - &(&zeta * (2.0 * slope))).insert_axis(ndarray::Axis(1));
    let width = first_stage.theta1_dim();
    let mut zeta_by_stage = Array2::<f64>::zeros((n, width));
    for (i, mut row) in zeta_by_stage.rows_mut().into_iter().enumerate() {
        row.assign(&Array1::from(first_stage.zeta_theta1_jacobian_row(z[i], conditioning.row(i))));
    }
    let covariance = array![[1.0 / zeta.dot(&zeta)]];
    let sensitivity = first_stage
        .beta_theta1_sensitivity(score_by_zeta.view(), zeta_by_stage.view(), covariance.view())
        .expect("sensitivity");
    assert_eq!(sensitivity.dim(), (1, width));

    let step = 1e-5;
    let mut largest = 0.0_f64;
    for k in 0..width {
        let displaced = |by: f64| {
            let mut stage = first_stage.clone();
            shift_theta1_component(&mut stage, k, by);
            refit(&stage)
        };
        let difference = (displaced(step) - displaced(-step)) / (2.0 * step);
        let analytic = sensitivity[[0, k]];
        assert!(
            (analytic - difference).abs() <= 1e-7 * (1.0 + difference.abs()),
            "component {k}: {analytic:.9e} against {difference:.9e} from refits"
        );
        largest = largest.max(difference.abs());
    }
    assert!(largest > 0.1, "the slope has to depend on its first stage: {largest:e}");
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
