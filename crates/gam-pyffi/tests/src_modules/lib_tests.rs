use super::*;
// Payload-construction names the lib no longer imports: the fit-dispatch and
// payload assembly moved to `gam::inference::model_payload_builders` (#2470),
// so only these tests still reach them.
use gam::inference::model::{FittedModelPayload, MODEL_PAYLOAD_VERSION, ModelKind};
use ndarray::array;

#[test]
fn pyffi_sources_use_canonical_gam_module_paths() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut source_paths = std::fs::read_dir(manifest.join("src"))
        .expect("read gam-pyffi src directory")
        .map(|entry| entry.expect("read gam-pyffi src entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "rs"))
        .collect::<Vec<_>>();
    source_paths.push(manifest.join("tests/src_modules/lib_tests.rs"));

    let stale_paths = [
        concat!("gam::", "gaussian_reml::"),
        concat!("gam::", "basis::"),
        concat!("gam::", "smooth::"),
        concat!("gam::", "predict::"),
        concat!("gam::", "estimate::"),
        concat!("gam::", "pirls::"),
        concat!("gam::", "probability::"),
        concat!("gam::", "hmc::"),
        concat!("gam::", "gamlss::"),
        concat!("gam::", "transformation_normal::"),
        concat!("gam::", "faer_ndarray::"),
        concat!("gam::", "generative::"),
        concat!("gam::", "sample::"),
        concat!("gam::", "construction::"),
        concat!("gam::", "FitConfig"),
        concat!("gam::", "FitRequest"),
        concat!("gam::", "FitResult"),
        concat!("gam::", "WorkflowError"),
        concat!("gam::", "fit_model"),
        concat!("gam::", "materialize"),
        concat!("gam::", "resolve_offset_column"),
        concat!("gam::", "spline_scan_fast_path"),
        concat!("gam::", "DispersionLocationScaleFitResult"),
        concat!("gam::", "SurvivalLocationScaleFitResult"),
        concat!("gam::", "SurvivalTransformationFitResult"),
        concat!("use gam::", "{"),
    ];

    let mut hits = Vec::new();
    for path in source_paths {
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
        for stale in stale_paths {
            if text.contains(stale) {
                hits.push(format!("{} contains {stale}", path.display()));
            }
        }
    }

    assert!(
        hits.is_empty(),
        "PyFFI sources must use canonical gam module paths:\n{}",
        hits.join("\n")
    );
}

#[test]
fn symmetric_curvature_solve_preserves_exact_negative_modes() {
    let matrix = array![[2.0, 0.0, 0.0], [0.0, -4.0, 0.0], [0.0, 0.0, -1.0e-15]];
    let rhs = array![8.0, -8.0, 1.0];
    let solved = gam::linalg::utils::certified_symmetric_solve(
        &matrix,
        gam::linalg::roundoff::SymmetricAssembly::Mirrored,
        &rhs,
        "indefinite symmetric curvature solve",
    )
    .expect("indefinite symmetric curvature solve")
    .into_solution();

    assert!((solved[0] - 4.0).abs() <= 1.0e-12);
    assert!((solved[1] - 2.0).abs() <= 1.0e-12);
    assert!((solved[2] + 1.0e15).abs() <= 0.25);
}

/// Builds a deterministic formula-table dataset for the shared-tangent
/// Gaussian REML path with two unpenalized parametric columns plus one
/// smooth, fitted via the formula `r ~ x + z + s(w)` over `D = 2` outputs.
///
/// The design comes from the RHS `x + z + s(w)` (intercept + the two parametric
/// columns + the `s(w)` smooth basis); the multi-output tangent response is the
/// separate `y` matrix below, exactly as the Python response-geometry wrapper
/// drives it (`f"{target} ~ {rhs}"` with the tangent matrix supplied out-of-band).
/// `r` is a placeholder LHS the materializer needs to parse the formula — the
/// impl discards the materialized response and uses `y`.
fn shared_tangent_formula_dataset() -> (EncodedDataset, Array2<f64>) {
    let n = 80usize;
    let headers = vec![
        "r".to_string(),
        "x".to_string(),
        "z".to_string(),
        "w".to_string(),
    ];
    let mut rows = Vec::<csv::StringRecord>::with_capacity(n);
    let mut y = Array2::<f64>::zeros((n, 2));
    for row in 0..n {
        let t = (row as f64 - 39.5) / 20.0;
        let x = (0.7 * t).sin() + 0.05 * t;
        let z = (1.1 * t).cos() - 0.1 * t * t;
        let w = t;
        // Two distinct tangent signals: each a parametric trend plus a
        // genuinely wiggly component that the smooth must absorb.
        let y0 = 0.4 * x - 0.3 * z + 0.6 * (1.8 * w).sin() + 0.02 * t;
        let y1 = -0.2 * x + 0.5 * z + 0.4 * (2.3 * w).cos() - 0.03 * t;
        // `r` is a non-constant placeholder LHS the materializer needs to parse
        // the formula; the impl discards the materialized response and uses `y`.
        // (It must vary — a constant Gaussian response is rejected up front.)
        rows.push(csv::StringRecord::from(vec![
            format!("{y0}"),
            format!("{x}"),
            format!("{z}"),
            format!("{w}"),
        ]));
        y[[row, 0]] = y0;
        y[[row, 1]] = y1;
    }
    let dataset = gam::data::encode_recordswith_inferred_schema(headers, rows)
        .expect("encode shared-tangent formula dataset");
    (dataset, y)
}

/// The joint tangent REML on `formula`'s design, through its owner
/// `gam_predict::response_geometry::fit_shared_tangent_formula`.
fn shared_tangent_fit(
    dataset: gam::data::EncodedDataset,
    formula: String,
    y: ndarray::ArrayView2<'_, f64>,
) -> Result<gam_predict::response_geometry::SharedTangentFormulaFit, String> {
    gam_predict::response_geometry::fit_shared_tangent_formula(
        &dataset,
        &formula,
        &y.to_owned(),
        &FitConfig::default(),
        None,
    )
    .map_err(|error| error.to_string())
}

/// Regression for issue #381 adversarial review (flaw #2), carried into the
/// shared-smoothing model (issue #967): the residual-variance denominator must
/// count the FULL effective df — unpenalized columns (the intercept) included
/// — matching the canonical Gaussian scale. With
/// one pooled isotropic σ² over the `D·n` stacked rows, that denominator is
/// `D·n - edf_total`, `edf_total = (K·D - penalized_rank) + penalized_edf`. The
/// pre-fix denominator used only the penalized `edf_by_block`, overstating
/// residual df and biasing σ² low.
#[test]
fn shared_tangent_sigma2_pools_and_counts_unpenalized_columns() {
    let (dataset, y) = shared_tangent_formula_dataset();
    let fit = shared_tangent_fit(
        dataset,
        "r ~ x + z + s(w)".to_string(),
        y.view(),
    )
    .expect("shared-tangent REML must fit ~ x + z + s(w)");

    let d = y.ncols();
    let n = y.nrows() as f64;
    // Isotropic tangent noise: exactly one pooled scale, NOT a per-coordinate
    // σ² (a per-output scale would itself break frame equivariance).
    assert_eq!(fit.report.sigma2.len(), 1);
    let m = fit.report.edf.len();
    assert_eq!(fit.report.lambdas.len(), m);
    assert!(m >= 2, "an s() smooth expands to >= 2 penalty blocks");
    assert!(fit.report.lambdas.iter().all(|v| v.is_finite()));
    assert!(fit.report.edf.iter().all(|v| v.is_finite() && *v >= 0.0));

    // `~ x + z + s(w)` has exactly ONE unpenalized column PER OUTPUT, the
    // intercept. Under the default double penalty each parametric slope owns
    // its own `LinearTermRidge` block (so `x` and `z` are penalized, each with
    // its own λ), and `s(w)` carries its primary block plus a
    // `DoublePenaltyNullspace` block over its polynomial null space. So the
    // pooled effective df is
    //   edf_total = 1·D (unpenalized) + Σ_block edf  (shared across all D).
    const UNPENALIZED_PER_OUTPUT: f64 = 1.0;
    let penalized_edf: f64 = fit.report.edf.iter().sum();
    let edf_total = UNPENALIZED_PER_OUTPUT * d as f64 + penalized_edf;
    let mut ss = 0.0;
    for output in 0..d {
        for row in 0..y.nrows() {
            let resid = y[[row, output]] - fit.fitted[[row, output]];
            ss += resid * resid;
        }
    }
    let expected = ss / (d as f64 * n - edf_total);
    assert!(
        (fit.report.sigma2[0] - expected).abs() <= 1.0e-9 * expected.max(1.0),
        "pooled sigma2 = {} but residual scale with full pooled effective df is {expected} \
             (edf_total = {edf_total}, penalized_edf = {penalized_edf})",
        fit.report.sigma2[0]
    );
    // The buggy denominator omitted the unpenalized columns; pinning the strict
    // gap guards against a regression back to it.
    let buggy = ss / (d as f64 * n - penalized_edf);
    assert!(
        fit.report.sigma2[0] > buggy * (1.0 + 1.0e-9),
        "pooled sigma2 = {} must exceed the unpenalized-omitting estimate {buggy}",
        fit.report.sigma2[0]
    );
}

/// Regression for issue #381 (flaws #1/#3) carried into the shared-smoothing
/// model: λ/edf are now reported as a SHARED per-smooth vector of length `M`
/// (one smoothing parameter per formula smooth, common to every tangent
/// coordinate) — not an `(D, M)` per-coordinate grid. The fix still
/// length-checks the canonical-compacted `lambdas`/`edf_by_block` against the
/// surviving-block count so a dropped rank-0 block can never silently misalign.
#[test]
fn shared_tangent_lambda_edf_are_shared_per_smooth() {
    let (dataset, y) = shared_tangent_formula_dataset();
    let fit = shared_tangent_fit(
        dataset,
        "r ~ x + z + s(w)".to_string(),
        y.view(),
    )
    .expect("shared-tangent REML must fit ~ x + z + s(w)");

    let m = fit.report.lambdas.len();
    assert_eq!(fit.report.edf.len(), m, "lambdas and edf are both per-smooth");
    assert!(m >= 2, "an s() smooth expands to >= 2 penalty blocks");
    assert!(
        fit.report.lambdas.iter().all(|v| v.is_finite()),
        "no cell may be NaN-padded by an off-the-end stride"
    );
    assert!(fit.report.edf.iter().all(|v| v.is_finite() && *v >= 0.0));
    assert!(
        fit.report.lambdas.iter().any(|v| *v > 0.0),
        "at least one smooth must carry an active (nonzero) smoothing parameter"
    );
}

/// Frame-equivariance regression (issue #967): with one smoothing parameter
/// shared across the tangent outputs, the multi-output fit is EXACTLY
/// equivariant under an orthogonal mix of the outputs. Fitting `Y·Rᵀ` (an
/// orthogonal rotation of the response frame) yields coefficients `B·Rᵀ`, so
/// every prediction `X·B` rotates with the frame: `predict(fit(Y·Rᵀ)) =
/// predict(fit(Y))·Rᵀ`. Per-output independent λ (the pre-fix scheme) broke
/// this — a rotation that mixed a high-curvature output with a low-curvature
/// one was smoothed differently after the mix, so the fit depended on the
/// arbitrary ambient frame. This pins the property at the solver layer, from a
/// different angle than the Python end-to-end spherical test.
#[test]
fn shared_tangent_fit_is_output_rotation_equivariant() {
    let (dataset, y) = shared_tangent_formula_dataset(); // D = 2 outputs
    // A genuine 2×2 rotation (orthogonal, det = 1) that mixes the two outputs.
    let theta = 0.6_f64;
    let (c, s) = (theta.cos(), theta.sin());
    let rot = array![[c, -s], [s, c]];
    let y_rot = y.dot(&rot.t());

    let base = shared_tangent_fit(
        dataset.clone(),
        "r ~ x + z + s(w)".to_string(),
        y.view(),
    )
    .expect("base shared-tangent fit");
    let rotated = shared_tangent_fit(
        dataset,
        "r ~ x + z + s(w)".to_string(),
        y_rot.view(),
    )
    .expect("rotated shared-tangent fit");

    // Equivariance of the coefficients: B(Y·Rᵀ) == B(Y)·Rᵀ to the float floor.
    let expected = base.coefficients.dot(&rot.t());
    let max_err = rotated
        .coefficients
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_err < 1.0e-7,
        "coefficients are not output-rotation equivariant: \
             max|B(Y·Rᵀ) - B(Y)·Rᵀ| = {max_err:.3e}"
    );

    // The shared λ is itself frame-invariant: the REML objective depends on the
    // data only through rotation-invariant quantities (the stacked residual SS
    // tr(YᵀMY) is invariant; the log-determinant terms are data-independent).
    let lam_err = base
        .report
        .lambdas
        .iter()
        .zip(rotated.report.lambdas.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        lam_err < 1.0e-6,
        "shared smoothing parameters are not frame-invariant: max|Δλ| = {lam_err:.3e}"
    );

    // The pooled isotropic σ² is frame-invariant as well.
    assert!(
        (base.report.sigma2[0] - rotated.report.sigma2[0]).abs() <= 1.0e-9 * base.report.sigma2[0].max(1.0),
        "pooled sigma2 is not frame-invariant: {} vs {}",
        base.report.sigma2[0],
        rotated.report.sigma2[0]
    );
}

/// Regression for issue #2103: a response-geometry (manifold) fit with a purely
/// PARAMETRIC RHS (`y ~ 1`, `y ~ x`) must be fittable. Before the fix the
/// shared-tangent Gaussian REML path errored with "requires at least one
/// smoothing penalty" whenever the formula carried no smooth, so the
/// intercept-only Fréchet-mean model — and any parametric tangent regression —
/// was unreachable. The fix routes a penalty-free RHS to a direct (non-REML)
/// least-squares solve on the shared tangent design at the base point.
///
/// This exercises the end-to-end response-geometry contract on an SPD problem:
/// build genuine 2×2 SPD responses, take the base point to be their intrinsic
/// Fréchet (Karcher) mean, log-map to the shared tangent, fit `r ~ 1`, and assert
/// (a) the fit SUCCEEDS (it raised before the fix) and (b) the intercept-only
/// prediction, mapped back by the exponential map, equals the intrinsic Fréchet
/// mean the product log map chose as its base point. The math: an
/// isotropic-tangent LSQ intercept at the Karcher mean solves
/// `mean_i log_base(Y_i) = 0`, and `exp_base(0) = base`, so the constant
/// prediction is exactly the Fréchet mean.
#[test]
fn response_geometry_parametric_only_rhs_fits_frechet_mean() {
    use gam::geometry::response_geometry::{dispatch_exp_map, dispatch_log_map};

    // A handful of genuine 2×2 SPD matrices, flattened row-major to 4 ambient
    // columns (the layout SpdManifold uses).
    let spd = "spd(n=2)";
    let mats = [
        [1.5_f64, 0.2, 0.2, 0.9],
        [2.0, -0.3, -0.3, 1.2],
        [0.8, 0.1, 0.1, 1.7],
        [1.1, 0.05, 0.05, 0.6],
        [1.9, 0.4, 0.4, 2.3],
    ];
    let n = mats.len();
    let mut values = Array2::<f64>::zeros((n, 4));
    for (i, m) in mats.iter().enumerate() {
        for (j, &v) in m.iter().enumerate() {
            values[[i, j]] = v;
        }
    }

    // Shared tangent responses through the product log map: with no explicit base
    // it picks the intrinsic Fréchet (Karcher) mean and maps every row to that
    // tangent space, which is what the Python response-geometry wrapper feeds the
    // shared-tangent fit.
    let (tangent, base, resolved) =
        dispatch_log_map(values.view(), spd, None, None).expect("SPD log map");
    assert!(resolved.starts_with("spd"), "resolved response geometry {resolved}");

    // Intercept-only RHS. `r` is a non-constant placeholder LHS the materializer
    // needs to parse the formula; the impl discards it and uses the `tangent`
    // matrix (a constant Gaussian LHS would be rejected up front, hence the
    // varying placeholder).
    let headers = vec!["r".to_string()];
    let rows: Vec<csv::StringRecord> = (0..n)
        .map(|i| csv::StringRecord::from(vec![format!("{}", i as f64 + 1.0)]))
        .collect();
    let dataset = gam::data::encode_recordswith_inferred_schema(headers, rows)
        .expect("encode parametric shared-tangent formula dataset");

    // Before #2103 this returned Err("... requires at least one smoothing
    // penalty ..."); it must now succeed via the direct non-REML LSQ path.
    let fit = shared_tangent_fit(
        dataset,
        "r ~ 1".to_string(),
        tangent.view(),
    )
    .expect("parametric-only (intercept) shared-tangent fit must succeed (#2103)");

    // Intercept-only design: one basis column (the constant), D = 4 tangent
    // outputs. No smoothing penalty ⇒ empty λ/edf vectors.
    assert_eq!(fit.coefficients.dim(), (1, 4));
    assert_eq!(fit.report.lambdas.len(), 0);
    assert_eq!(fit.report.edf.len(), 0);
    assert!(fit.report.sigma2.iter().all(|v| v.is_finite()));

    // The intercept tangent prediction, mapped back through the exponential map,
    // must equal the intrinsic Fréchet mean of the responses.
    let intercept = fit.coefficients.row(0).to_owned();
    let predicted = dispatch_exp_map(intercept.view().insert_axis(Axis(0)), spd, base.view())
        .expect("exp map of the intercept prediction");
    let mean_err = predicted
        .row(0)
        .iter()
        .zip(base.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        mean_err < 1.0e-8,
        "intercept-only response-geometry prediction must equal the intrinsic \
         Fréchet mean of the responses; max|pred - Karcher mean| = {mean_err:.3e}"
    );

    // The fitted tangent intercept is itself ~0 at the Karcher mean (the direct
    // LSQ intercept is the tangent mean, and Σ_i log_base(Y_i) = 0 there).
    let intercept_norm = intercept.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    assert!(
        intercept_norm < 1.0e-8,
        "the tangent intercept at the Karcher mean must be ~0; max|β| = {intercept_norm:.3e}"
    );
}

#[test]
fn load_model_rejects_payload_version_mismatch() {
    let model = FittedModel::from_payload(FittedModelPayload::new(
        "y ~ x".to_string(),
        ModelKind::Standard,
        FittedFamily::Standard {
            likelihood: LikelihoodSpec::new(
                ResponseFamily::Gaussian,
                InverseLink::Standard(StandardLink::Identity),
            ),
            link: Some(StandardLink::Identity),
            latent_cloglog_state: None,
            mixture_state: None,
            sas_state: None,
        },
        "gaussian".to_string(),
    ));
    let mismatched_bytes = serde_json::to_vec(&serde_json::json!({
        "kind": "gam",
        "version": MODEL_PAYLOAD_VERSION + 1,
        "model": model,
    }))
    .expect("mismatched model should serialize");

    let err = match load_model_impl(&mismatched_bytes) {
        Ok(_) => panic!("load_model_impl should reject mismatched payload versions"),
        Err(e) => e,
    };
    assert!(
        matches!(err, gam::inference::model::FittedModelError::SchemaMismatch { .. })
            && err.to_string().contains("refit"),
        "unexpected error: {err:?}"
    );
}

#[test]
fn gaussian_log_loss_value_matches_closed_form() {
    // log-loss = mean of 0.5·log(2π σ²) + 0.5·((y-μ)/σ)²
    // With y = μ everywhere, the squared-residual term vanishes and the
    // loss is exactly 0.5·log(2π σ²).
    let y = vec![1.0, 2.0, 3.0, 4.0];
    let mu = vec![1.0, 2.0, 3.0, 4.0];
    let sigma_scalar = vec![1.5];
    let got = gaussian_log_loss_value(&y, &mu, &sigma_scalar).expect("log-loss");
    let expected = 0.5 * (std::f64::consts::TAU * 1.5 * 1.5).ln();
    assert!(
        (got - expected).abs() < 1.0e-12,
        "log-loss with y=μ should equal 0.5·log(2π σ²) = {expected}, got {got}"
    );

    // Per-row σ matches the scalar broadcast when all entries agree.
    let sigma_vec = vec![1.5; y.len()];
    let got_vec = gaussian_log_loss_value(&y, &mu, &sigma_vec).expect("vec sigma");
    assert!((got_vec - got).abs() < 1.0e-12);
}

#[test]
fn gaussian_log_loss_value_rejects_invalid_sigma_length() {
    let y = vec![0.0, 1.0, 2.0];
    let mu = vec![0.0, 1.0, 2.0];
    let bad_sigma = vec![1.0, 2.0]; // length 2 with n=3
    assert!(gaussian_log_loss_value(&y, &mu, &bad_sigma).is_err());
}

/// Regression for #2033: a model fitted with prior weights must retain its
/// weight column through the prediction/replicate projection. The #2025 fix
/// made `generative_replicates_impl` resolve per-row weights, but the column was
/// projected away by `project_frame_to_model_columns` (its consumable set kept
/// only offset + response, not the weight), so `Model.sample_replicates` raised
/// "weights column 'w' not found in data" for EVERY weighted model — even when
/// the caller's frame carried the column. The consumable set must include the
/// model's weight column, and projection must keep it while still dropping
/// unrelated bookkeeping columns.
#[test]
fn weighted_model_projection_retains_weight_column_2033() {
    let mut payload = FittedModelPayload::new(
        "y ~ x".to_string(),
        ModelKind::Standard,
        FittedFamily::Standard {
            likelihood: LikelihoodSpec::new(
                ResponseFamily::Gaussian,
                InverseLink::Standard(StandardLink::Identity),
            ),
            link: Some(StandardLink::Identity),
            latent_cloglog_state: None,
            mixture_state: None,
            sas_state: None,
        },
        "gaussian".to_string(),
    );
    payload.weight_column = Some("w".to_string());
    let model = FittedModel::from_payload(payload);

    // The consumable-column contract must include the weight column so it
    // survives projection when the model was fitted with weights.
    let consumable = prediction_consumable_columns(&model)
        .expect("consumable columns should resolve for a well-formed model");
    assert!(
        consumable.contains("w"),
        "weight column 'w' must be in the consumable set, got {consumable:?}"
    );

    // Projecting a frame that carries the weight column (plus an unrelated `id`
    // column) must keep `w` and drop only `id`.
    let headers = vec![
        "y".to_string(),
        "x".to_string(),
        "w".to_string(),
        "id".to_string(),
    ];
    let rows = vec![
        vec![
            "1.0".to_string(),
            "0.5".to_string(),
            "2.0".to_string(),
            "a".to_string(),
        ],
        vec![
            "2.0".to_string(),
            "1.5".to_string(),
            "3.0".to_string(),
            "b".to_string(),
        ],
    ];
    let (kept_headers, kept_rows) =
        project_frame_to_model_columns(&model, &headers, &rows).expect("projection should succeed");
    assert!(
        kept_headers.contains(&"w".to_string()),
        "projection must retain the weight column, kept {kept_headers:?}"
    );
    assert!(
        !kept_headers.contains(&"id".to_string()),
        "projection must drop the unrelated id column, kept {kept_headers:?}"
    );
    for row in &kept_rows {
        assert_eq!(
            row.len(),
            kept_headers.len(),
            "each projected row width must match the retained header count"
        );
    }
}
