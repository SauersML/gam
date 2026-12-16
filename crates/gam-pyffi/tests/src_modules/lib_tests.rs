use super::*;
// Payload-construction names the lib no longer imports: the fit-dispatch and
// payload assembly moved to `gam::inference::model_payload_builders` (#2470),
// so only these tests still reach them.
use gam::inference::model::{FittedModelPayload, MODEL_PAYLOAD_VERSION, ModelKind};
use ndarray::array;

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
