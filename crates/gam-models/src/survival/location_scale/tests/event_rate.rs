#![cfg(test)]
//! The bound of the event rate as rows over the coefficients.

use super::*;

/// A block that stacks three channels of [`CHANNELS`], whose offset has the rate `rate`.
fn stacked(name: &str, [first, second, third]: [usize; 3], rate: [f64; 4]) -> ParameterBlockSpec {
    let channel = |k: usize| columns(&CHANNELS.map(|row| row[k]));
    let design = ndarray::concatenate![Axis(0), channel(first), channel(second), channel(third)];
    let mut offset = Array1::zeros(12);
    offset.slice_mut(s![8..]).assign(&Array1::from_iter(rate));
    ParameterBlockSpec {
        stacked_design: Some(DesignMatrix::from(design)),
        stacked_offset: Some(offset),
        ..spec_from_dense(name, channel(first))
    }
}

/// `A·β − b` is how far a row's event rate lies above the guard, at any coefficients. A row
/// without weight has no bound. Where the scale varies in time, or the link has a warp beside a
/// time transform, the rate is no linear function of the coefficients and has no rows.
#[test]
fn the_rows_of_the_event_rate_are_the_rate_above_its_guard() {
    let varying = varying_family(probit(), [1.0, 0.0, 1.0, 1.0]);
    let still = Family {
        derivative_guard: 1e-3,
        w: array![1.0, 0.8, 0.0, 1.1],
        x_log_sigma_entry: None,
        x_log_sigma_deriv: None,
        ..varying.clone()
    };
    let exit = array![2.0_f64, 1.0, 4.0, 0.5];
    let with_log_time = Family {
        location_log_time: Some(LocationLogTimeOffset {
            value_exit: exit.mapv(|t| -t.ln()),
            value_entry: exit.mapv(|t| -(0.5 * t).ln()),
            deriv_exit: exit.mapv(|t| -t.recip()),
        }),
        ..still.clone()
    };
    let specs = [
        stacked("time", [0, 1, 2], [0.3, -0.2, 0.1, 0.4]),
        stacked("location", [3, 4, 5], [0.0; 4]),
        spec_from_dense("log-scale", still.x_log_sigma.to_dense()),
    ];
    let knots = array![-3.0, -3.0, -3.0, 0.0, 3.0, 3.0, 3.0];
    for family in [varying, with_link_wiggle(still.clone(), &knots, 2)] {
        assert!(family.event_rate_bounds(&specs).expect("an answer").is_none());
    }
    for family in [still, with_log_time] {
        let bound = family.event_rate_bounds(&specs).expect("an answer").expect("rows");
        assert_eq!(bound.a.dim(), (3, 3));
        for beta in [array![0.6, 0.2, -0.3], array![0.1, 1.5, 0.7]] {
            let mut states = states_at(&family, &beta);
            states[0].eta += specs[0].solver_offset();
            let geometry = family.build_dynamic_geometry(&states).expect("the indices");
            let above = bound.a.dot(&beta) - &bound.b;
            for (row, above) in [0, 1, 3].into_iter().zip(above) {
                let rate = family.row_predictor_state_at(&geometry, row).g;
                let exact = rate - family.derivative_guard;
                assert!((above - exact).abs() <= 1e-14, "row {row}: {above} for {exact}");
            }
        }
    }
}
