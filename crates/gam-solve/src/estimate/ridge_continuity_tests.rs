//! The penalized Hessian that the criterion reads is `XᵀWX + S_λ` and nothing more.

use super::criterion_fixture::CriterionFixture;
use super::*;
use ndarray::array;

/// Where a factorization failed, a ridge was once added, and the criterion jumped by
/// `½ln 1e8 = 9.2` between neighbouring strengths (#2519). Then `1e-8` was added everywhere
/// (#2901).
/// Powers of a covariate up to the fifteenth, with a second intercept among them, make the
/// factorization fail at some strengths and not at others, for a direct and for an iterated solve.
#[test]
fn the_penalized_hessian_carries_no_ridge_2519() {
    const RIDGE: f64 = 1e-8;
    let n = 200;
    let at = |row: usize| row as f64 / (n as f64 - 1.0);
    let wave = Array1::from_shape_fn(n, |row| {
        let wiggle = if row % 2 == 0 { 0.05 } else { -0.05 };
        (std::f64::consts::TAU * at(row)).sin() + 0.5 * at(row) + wiggle
    });
    let counts = wave.mapv(|wave| (3.0 + 2.0 * wave).round().max(0.0));
    let mut would_show = 0;
    for powers in [6, 8, 9, 10, 11, 12, 14, 16] {
        let x = Array2::from_shape_fn((n, 1 + powers), |(row, column)| {
            at(row).powi(column.saturating_sub(1) as i32)
        });
        let bend = gam_linalg_test_support::coefficient_difference_penalty(powers, 2);
        let bend = BlockwisePenalty::new(1..1 + powers, bend);
        for (response, link, y) in [
            (ResponseFamily::Gaussian, StandardLink::Identity, &wave),
            (ResponseFamily::Poisson, StandardLink::Log, &counts),
        ] {
            let name = format!("{response:?} on {powers} powers");
            let likelihood = LikelihoodSpec::new(response, InverseLink::Standard(link));
            let penalties = vec![(bend.clone(), 2)];
            let mut fit = CriterionFixture::new(x.clone(), y.clone(), penalties, likelihood);
            fit.config = RemlConfig::external(fit.config.likelihood, 1e-7, false);
            let state = fit.state();
            for rho in [-12.0, -9.0, -6.0, -3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0, 6.0, 9.0, 12.0] {
                // A fit may be refused here. One that is made has to be the one asked for.
                let Ok(bundle) = state.obtain_eval_bundle(&array![rho]) else { continue };
                let solved = &bundle.pirls_result;
                let x = solved.x_transformed.to_dense();
                let weighted = &x * &solved.finalweights.view().insert_axis(Axis(1));
                let wanted = x.t().dot(&weighted) + &solved.reparam_result.s_transformed;
                let found = solved.penalized_hessian_transformed.to_dense();
                let largest = |of: &Array2<f64>| of.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                let rounding = (n * x.ncols()) as f64 * f64::EPSILON * largest(&wanted);
                let gap = largest(&(&found - &wanted));
                assert!(gap <= rounding, "{name} at {rho}: {gap:e} beside {rounding:e}");
                would_show += usize::from(rounding < RIDGE);
            }
        }
    }
    assert!(would_show > 0, "no fit was so exact that a ridge would have shown");
}
