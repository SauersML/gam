//! A bound that binds beside a free term must not end the fit (#989). The gradient of a
//! least-squares fit grows with the rows and with the response, and so does what is left of
//! it at the optimum: 5.8e-5 on 400 rows, 0.22 on 1,500 rows of a response a thousand times
//! larger. An absolute bar on the KKT residual of 5e-6 refused both.

use csv::StringRecord;
use gam::data::encode_recordswith_inferred_schema;
use gam::{FitConfig, FitResult, fit_from_formula, init_parallelism};

#[test]
fn a_bound_beside_a_free_term_fits_at_every_size_of_the_response() {
    init_parallelism();
    let golden = (5.0_f64.sqrt() - 1.0) / 2.0;
    for (rows, size) in [(400, 1.0), (1500, 1000.0)] {
        // Scattered, not on a grid. The least-squares slope of `sin(2πx)` is negative.
        let records = (1..=rows)
            .map(|k| {
                let x = (k as f64 * golden).fract();
                let x2 = (k as f64 * 2.0_f64.sqrt()).fract();
                let y = size * ((2.0 * std::f64::consts::PI * x).sin() + 0.5 * x2);
                StringRecord::from([x, x2, y].map(|value| format!("{value:.17e}")).to_vec())
            })
            .collect();
        let headers = ["x", "x2", "y"].map(str::to_string).to_vec();
        let data =
            encode_recordswith_inferred_schema(headers, records).expect("encode the fixture");
        let result = fit_from_formula("y ~ nonnegative(x) + x2", &data, &FitConfig::default())
            .expect("the bound binds and the fit certifies");
        let FitResult::Standard(result) = result else {
            panic!("a standard formula gave another kind of fit");
        };
        let fit = result.fit;
        let geometry = fit.geometry.as_ref().expect("a coefficient geometry");
        let posterior = geometry.constrained_posterior.as_ref().expect("a constrained posterior");
        let mode = posterior.mode[1];
        assert!(mode.abs() <= 1e-8 * size, "{rows} rows: the mode is {mode}, not 0");
        // The mean of what the bound leaves of the posterior lies inside it.
        assert!(
            fit.beta[1] > 0.0 && fit.beta[1] < 0.05 * size,
            "{rows} rows: the reported slope is {}",
            fit.beta[1]
        );
        assert!(
            (fit.beta[2] - 0.5 * size).abs() < 0.05 * size,
            "{rows} rows: the free slope is {}, not about {}",
            fit.beta[2],
            0.5 * size
        );
    }
}
