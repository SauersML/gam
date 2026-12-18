use super::super::estimated_latent_law::{LocalLawResolution, local_empirical_mixture_for_point};
use super::*;
use ndarray::array;

/// A saved local law leaves out the mixture of every training row, which follows from the row's
/// covariates (#2929). Until it is mixed again no training row has a law, and then it is the law of
/// the fit. Covariates that are not the centres' are refused, and the other laws have nothing to
/// mix.
#[test]
fn a_saved_local_law_mixed_again_is_the_law_of_the_fit_2929() {
    const RESOLUTION: LocalLawResolution = LocalLawResolution { bandwidth: 0.75, floor: 0.05 };
    let around = |shift: f64| {
        let nodes = vec![shift - 1.0, shift, shift + 1.0];
        EmpiricalZGrid::new(nodes, vec![0.25, 0.5, 0.25], "a test").expect("a law")
    };
    let centers = vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![0.0, 1.0]];
    // On a centre, twice between two, and so far from all that the pooled law has weight.
    let covariates = array![[0.0, 0.0], [0.9, 0.1], [-0.7, 1.2], [2.4, -1.8]];
    let mixture = |row: ArrayView1<'_, f64>| {
        local_empirical_mixture_for_point(&row.to_vec(), &centers, 2, RESOLUTION)
            .expect("a mixture")
    };
    let fitted = LatentMeasureKind::LocalEmpirical {
        feature_cols: vec![2, 5],
        input_scales: vec![1.0, 1.0],
        centers: centers.clone(),
        grids: [-0.4, 0.0, 0.6, 0.1].map(around).to_vec(),
        top_k: 2,
        bandwidth: RESOLUTION.bandwidth,
        floor: RESOLUTION.floor,
        train_row_mixtures: Arc::new(covariates.rows().into_iter().map(mixture).collect()),
    };
    fitted.validate("a test").expect("a valid law");
    let weights = |row: usize| {
        let law = fitted.empirical_grid_for_training_row(row).expect("a mixture");
        law.expect("a law for each row").weights.clone()
    };
    assert_ne!(weights(0), weights(3));

    let json = serde_json::to_string(&fitted).expect("a saved law");
    let saved: LatentMeasureKind = serde_json::from_str(&json).expect("a loaded law");
    assert!(saved.empirical_grid_for_training_row(0).is_err());
    assert_eq!(saved.with_rebuilt_training_mixtures(covariates.view()), Ok(fitted));
    let refusal = saved
        .with_rebuilt_training_mixtures(Array2::zeros((4, 3)).view())
        .expect_err("three covariates for centres of two");
    assert!(refusal.contains("3 columns wide") && refusal.contains("2-dimensional"), "{refusal}");
    for law in [
        LatentMeasureKind::GlobalEmpirical { grid: around(0.0) },
        LatentMeasureKind::StandardNormal,
    ] {
        assert_eq!(law.with_rebuilt_training_mixtures(covariates.view()), Ok(law.clone()));
    }
}

#[test]
fn the_nodes_of_a_law_rise() {
    let refusal = EmpiricalZGrid::new(vec![0.0, -1.0], vec![0.5, 0.5], "a test");
    assert!(refusal.expect_err("a refusal").contains("nodes must be sorted ascending"));
}
