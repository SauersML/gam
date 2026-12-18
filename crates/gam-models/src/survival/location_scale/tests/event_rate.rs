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

/// The shape of a baseline moves the offset of the time transform's rate, and with it the bound: the
/// derivatives of the rows are their slopes. The offsets are quadratic in the shape, so the
/// differences are exact.
#[test]
fn the_rows_of_the_event_rate_follow_the_shape_of_the_baseline_3413() {
    let still = Family {
        w: array![1.0, 0.8, 0.0, 1.1],
        x_log_sigma_entry: None,
        x_log_sigma_deriv: None,
        ..varying_family(probit(), [1.0, 0.0, 1.0, 1.0])
    };
    let wave = |i: usize, j: usize, phase: f64| 0.3 * (phase + 1.7 * i as f64 + 0.9 * j as f64).sin();
    let bend = Array3::from_shape_fn((4, 2, 2), |(i, j, k)| wave(i, j + k, 0.8));
    // The rate's offset and its slopes at the shape `theta`.
    let rate = |theta: [f64; 2]| {
        let slopes = Array2::from_shape_fn((4, 2), |(i, j)| {
            wave(i, j, 0.1) + (0..2).map(|k| bend[[i, j, k]] * theta[k]).sum::<f64>()
        });
        let offset: [f64; 4] = std::array::from_fn(|i| {
            (0..2).map(|j| 0.5 * theta[j] * (wave(i, j, 0.1) + slopes[[i, j]])).sum()
        });
        (offset, slopes)
    };
    let at = |theta: [f64; 2]| {
        let (offset, deriv) = rate(theta);
        let still_ends = Array2::zeros((4, 2));
        let tangents = SurvivalBaselineThetaTangents {
            entry: still_ends.clone(),
            exit: still_ends,
            deriv,
            second: [Array3::zeros((4, 2, 2)), Array3::zeros((4, 2, 2)), bend.clone()],
        };
        let family = Family { baseline_theta_tangents: Some(Arc::new(tangents)), ..still.clone() };
        let specs = [
            stacked("time", [0, 1, 2], offset),
            stacked("location", [3, 4, 5], [0.0; 4]),
            spec_from_dense("log-scale", still.x_log_sigma.to_dense()),
        ];
        (family, specs)
    };
    let layout = CustomFamilyHyperLayout::of_the_family(3, Array1::zeros(2)).expect("a layout");
    let rows = |bounds: Result<Option<LinearInequalityConstraints>, String>| {
        let bounds = bounds.expect("an answer").expect("rows");
        assert_eq!(bounds.b.len(), 3, "a row without weight has none");
        bounds
    };
    let theta = [0.4, -0.7];
    let (family, specs) = at(theta);
    let close = |exact: &LinearInequalityConstraints, above: Array1<f64>, below: Array1<f64>| {
        let slope = (above - below) / 2.0;
        let worst = (&exact.b - &slope).iter().fold(0.0_f64, |worst, gap| worst.max(gap.abs()));
        assert!(worst <= 1e-14 && slope.iter().any(|slope| slope.abs() > 1e-3), "{worst:e}");
        assert!(exact.a.iter().all(|&entry| entry == 0.0), "no design moves");
    };
    for j in 0..2 {
        let moved = |step: f64| {
            let mut theta = theta;
            theta[j] += step;
            at(theta)
        };
        let [above, below] = [1.0, -1.0].map(moved);
        let bound = |(family, specs): &(Family, [ParameterBlockSpec; 3])| {
            rows(family.event_rate_bounds(specs)).b
        };
        close(&rows(family.event_rate_bounds_along(&specs, &layout, j)), bound(&above), bound(&below));
        for i in 0..2 {
            let along = |(family, specs): &(Family, [ParameterBlockSpec; 3])| {
                rows(family.event_rate_bounds_along(specs, &layout, i)).b
            };
            let both = rows(family.event_rate_bounds_along_both(&specs, &layout, [i, j]));
            close(&both, along(&above), along(&below));
        }
    }
}
