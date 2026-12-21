use super::*;
use gam_test_support::rng::TestRng;

const LEVELS: [f64; 3] = [0.1, 0.5, 0.9];

/// `c_τ` standardizes each residual by the posterior mean of σ, which needs
/// the Scale block of the joint covariance. The fitted `c_τ` is exactly the
/// covariance-integrated value, and the same fit with its covariance
/// removed is refused with a typed error — never standardized by the
/// plug-in σ as if the log-σ posterior variance were zero (#3056).
#[test]
fn joint_expectile_c_tau_requires_the_scale_block_posterior() {
    let n = 200;
    let mut rng = TestRng::new(3056);
    let rows = (0..n).map(|i| {
        let x = i as f64 / (n as f64 - 1.0);
        [x, (3.0 * x).sin() + (0.3 + 0.6 * x) * rng.normal()]
    });
    let data = Dataset::from_rows(["x", "y"], rows);
    let config = FitConfig {
        family: Some("expectile".to_string()),
        expectile_tau: Some(LEVELS.to_vec()),
        ..FitConfig::default()
    };
    let FitResult::ExpectileLocationScale(mut result) =
        fit_from_formula("y ~ s(x)", &data, &config).expect("joint expectile fit")
    else {
        panic!("two levels must give the joint expectile fit");
    };
    let y = data.values.column(1);
    let ones = Array1::<f64>::ones(n);
    let zeros = Array1::<f64>::zeros(n);
    let c_tau = |location_scale: &GaussianLocationScaleFitResult| {
        joint_expectile_standardized_expectiles(
            location_scale,
            y,
            ones.view(),
            zeros.view(),
            zeros.view(),
            &LEVELS,
        )
    };

    assert!(
        result.location_scale.fit.fit.beta_covariance().is_some(),
        "a joint expectile fit carries its joint posterior covariance"
    );
    let integrated = c_tau(&result.location_scale).expect("c_τ with covariance");
    assert_eq!(integrated, result.standardized_expectiles);

    result.location_scale.fit.fit.covariance_conditional = None;
    match c_tau(&result.location_scale) {
        Err(error) => {
            let message = error.to_string();
            assert!(
                message.contains("joint posterior covariance"),
                "refusal must name the missing covariance: {message}"
            );
        }
        Ok(plug_in) => panic!(
            "c_τ without the scale-block covariance must be refused, got the plug-in \
             {plug_in:?} (integrated {integrated:?})"
        ),
    }
}
