use gam::inference::probability::signed_probit_logcdf_and_mills_ratio;

#[test]
fn bug_signed_probit_mills_ratio_is_positive_and_saturates_for_large_abs_eta() {
    for &eta in &[-10.0, -2.3, -0.1, 0.0, 0.1, 1.7, 8.0] {
        let (_logcdf, lambda) = signed_probit_logcdf_and_mills_ratio(eta);
        assert!(
            lambda.is_finite() && lambda > 0.0,
            "Mills ratio phi(eta)/Phi(eta) must be strictly positive and finite for finite eta; got lambda={lambda:.17e} at eta={eta}"
        );
    }
    let (logcdf_pos, lambda_pos) = signed_probit_logcdf_and_mills_ratio(40.0);
    assert!(
        logcdf_pos > -1e-12 && lambda_pos < 1e-12,
        "At very large positive eta, log Phi(eta) should saturate near 0 and phi/Phi near 0; got logcdf={logcdf_pos:.17e}, lambda={lambda_pos:.17e}"
    );
    let (logcdf_neg, lambda_neg) = signed_probit_logcdf_and_mills_ratio(-40.0);
    assert!(
        logcdf_neg.is_finite() && lambda_neg.is_finite() && lambda_neg > 0.0,
        "At very large negative eta, saturated path must remain finite and keep positive mills ratio; got logcdf={logcdf_neg:.17e}, lambda={lambda_neg:.17e}"
    );
}
