use gam::inference::probability::binomial_coefficient_f64;

/// Products of rounded ratios gave C(54, 24) one too small.
#[test]
fn every_binomial_coefficient_up_to_2_to_the_53_is_exact() {
    for n in 0..=80 {
        let mut exact = 1_u128;
        for k in 0..=n {
            if exact <= 1 << 53 {
                assert_eq!(binomial_coefficient_f64(n, k), exact as f64, "C({n}, {k})");
            }
            exact = exact * (n - k) as u128 / (k + 1) as u128;
        }
    }
}
