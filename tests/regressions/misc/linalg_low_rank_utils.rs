use gam::inference::probability::signed_log_sum_exp;

#[test]
fn signed_log_sum_exp_matches_two_term_logsumexp_wide_range() {
    let pairs = [
        (-1000.0, -999.0),
        (-100.0, -99.0),
        (-10.0, -7.5),
        (-2.0, -3.0),
        (0.0, 0.0),
        (5.0, 1.0),
        (40.0, 39.0),
        (700.0, 699.0),
    ];

    for (a, b) in pairs {
        let (actual, sign) = signed_log_sum_exp(&[a, b], &[1.0, 1.0]);
        let m = a.max(b);
        let expected = m + ((a - m).exp() + (b - m).exp()).ln();
        assert!(
            sign == 1.0 && (actual - expected).abs() <= 1e-12,
            "Two-term log-sum-exp should agree with stable reference to at least 1e-12"
        );
    }
}

