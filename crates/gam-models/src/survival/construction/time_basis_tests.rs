//! The time axis of a survival model: its anchor and knots, the monotone baseline on it, and the
//! margin along which a coefficient changes during follow-up.

use super::*;
use crate::probability::normal_logcdf;
use faer::Side;
use gam_linalg::faer_ndarray::FaerEigh;

/// The cubic I-spline baseline of a fit with these times, and its settings with the knots filled in.
fn ispline(
    entry: &Array1<f64>,
    exit: &Array1<f64>,
    interior_knots: usize,
) -> (SurvivalTimeBuildOutput, SurvivalTimeBasisConfig) {
    let settings = SurvivalTimeBasisConfig::ISpline {
        degree: 3,
        knots: Array1::zeros(0),
        keep_cols: Vec::new(),
    };
    let build = build_survival_time_basis(entry, exit, settings, Some(interior_knots))
        .expect("a time basis");
    let settings = resolved_survival_time_basis_config_from_build(
        &build.basisname,
        build.degree,
        build.knots.as_ref(),
        build.keep_cols.as_ref(),
    )
    .expect("the settings of the fit");
    (build, settings)
}

/// Centred at the earliest entry, all exits lie on one side as soon as somebody enters late, and
/// the smoothing search runs to a flat curve (#751, #1790). One such person is enough, and the rule
/// is the same for all likelihoods (#2631).
#[test]
fn the_anchor_is_the_median_exit_once_somebody_enters_late() {
    let exit = array![20.0, 12.0, 18.0, 30.0];
    for likelihood in [
        SurvivalLikelihoodMode::Transformation,
        SurvivalLikelihoodMode::Weibull,
        SurvivalLikelihoodMode::LocationScale,
        SurvivalLikelihoodMode::MarginalSlope,
        SurvivalLikelihoodMode::Latent,
        SurvivalLikelihoodMode::LatentBinary,
    ] {
        let from_the_origin = if likelihood == SurvivalLikelihoodMode::MarginalSlope {
            19.0
        } else {
            SURVIVAL_TIME_FLOOR
        };
        for (entry, expected) in [
            (array![9.0, 1.0, 4.0, 6.0], 19.0),
            (array![0.0, 9.0, 0.0, 6.0], 19.0),
            (Array1::zeros(4), from_the_origin),
        ] {
            let anchor = resolve_survival_time_anchor_for_mode(likelihood, &entry, &exit)
                .expect("an anchor");
            assert!((anchor / expected - 1.0).abs() < 1e-12, "{likelihood:?}, {entry}: {anchor}");
        }
    }
}

/// The knots lie at quantiles of the distinct times, and no more of them than the times can inform.
/// Between two distinct times there is no time to put one at (#3179).
#[test]
fn the_knots_are_quantiles_of_the_distinct_times() {
    let tied = (1..=40).flat_map(|i| [0.5 + 0.37 * f64::from(i).powf(1.3); 3]).collect();
    let two = (0..12).map(|i| f64::from(1 + i % 2)).collect();
    let few = array![2.0, 3.0, 5.0, 8.0, 13.0, 21.0];
    // The B-splines under a cubic I-spline have degree four.
    let degree = 4;
    for (exit, requested, expected) in [(tied, 8, 7), (two, 4, 0), (few, 1, 1)] {
        let exit: Array1<f64> = exit;
        let (build, _) = ispline(&Array1::zeros(exit.len()), &exit, requested);
        let knots = build.knots.expect("the knots of the fit");
        assert_eq!(knots.len(), expected + 2 * (degree + 1));
        let times = exit.mapv(f64::ln);
        let shared = generate_full_knot_vector_quantile(times.view(), expected, degree)
            .expect("quantiles of the times");
        assert_eq!(knots, shared.to_vec());
        assert!(knots[degree..=degree + 1 + expected].windows(2).all(|pair| pair[0] < pair[1]));
    }
}

/// The columns without data are taken out of the finished penalty. Taken out before, the rest was
/// indefinite, and the search had no end (#979).
#[test]
fn the_penalty_of_the_kept_columns_is_a_part_of_the_whole() {
    let entry = Array1::ones(6);
    let exit = array![2.0, 3.0, 5.0, 8.0, 13.0, 21.0];
    let (whole, settings) = ispline(&entry, &exit, 1);
    let SurvivalTimeBasisConfig::ISpline { degree, knots, keep_cols: all } = settings else {
        panic!("an I-spline has the settings of one");
    };
    assert!(all.len() > 3);
    let kept: Vec<usize> = (0..all.len()).filter(|&column| column != 1).collect();
    let settings = SurvivalTimeBasisConfig::ISpline {
        degree,
        knots,
        keep_cols: kept.iter().map(|&column| all[column]).collect(),
    };
    let part = build_survival_time_basis(&entry, &exit, settings, None).expect("fewer columns");
    let ([part], [whole]) = (part.penalties.as_slice(), whole.penalties.as_slice()) else {
        panic!("one penalty on the curvature");
    };
    let expected = Array2::from_shape_fn((kept.len(), kept.len()), |(i, j)| whole[[kept[i], kept[j]]]);
    assert_eq!(part, &expected);
    let (values, _) = part.eigh(Side::Lower).expect("eigenvalues");
    let largest = values.iter().fold(0.0_f64, |largest, value| largest.max(value.abs()));
    assert!(values.iter().all(|value| *value >= -1e-13 * largest), "{values}");
}

/// Beyond the exits of the fit the baseline goes on as a line in ln t with the value and the slope
/// it has there. It once stayed flat and still reported a slope, so a curve and its hazard belonged
/// to two models (#2705).
#[test]
fn the_time_derivative_is_that_of_the_baseline_also_beyond_the_data() {
    let exit = Array1::linspace(4.0, 44.0, 24);
    let (_, settings) = ispline(&Array1::zeros(24), &exit, 3);
    let at = |times: Array1<f64>| {
        let zeros = Array1::zeros(times.len());
        let build = build_survival_time_basis(&zeros, &times, settings.clone(), None)
            .expect("the baseline at other times");
        (build.x_exit_time.to_dense(), build.x_derivative_time.to_dense())
    };
    let step = 1e-5_f64;
    for time in [1.0, 3.0, 12.0, 30.0, 43.0, 60.0, 400.0, 2850.0] {
        let (value, slope) = at(array![time - step, time, time + step]);
        assert!(slope.row(1).sum() > 0.0, "flat at {time}");
        for column in 0..value.ncols() {
            let difference = (value[[2, column]] - value[[0, column]]) / (2.0 * step);
            let reported = slope[[1, column]];
            let size = reported.abs().max(difference.abs()).max(1e-6);
            assert!(
                (reported - difference).abs() <= 1e-4 * size,
                "{time}, column {column}: {reported:e} against {difference:e}"
            );
        }
    }
    let (last, beyond) = (44.0_f64, 44.05_f64);
    let (value, slope) = at(array![last, beyond]);
    for column in 0..value.ncols() {
        let along_log = slope[[0, column]] * last;
        assert!((slope[[1, column]] * beyond - along_log).abs() <= 1e-12 * (1.0 + along_log));
        let line = value[[0, column]] + along_log * (beyond / last).ln();
        assert!((value[[1, column]] - line).abs() <= 1e-12 * (1.0 + line.abs()));
    }
}

/// The line below the first exit is not read at the time that stands for the origin, 1e-9: a row
/// from the origin and an anchor there are zero (#2705).
#[test]
fn the_origin_is_the_left_end_of_the_baseline() {
    let exit = Array1::linspace(5.0, 55.0, 16);
    let (build, settings) = ispline(&Array1::zeros(16), &exit, 3);
    assert!(build.x_entry_time.to_dense().iter().all(|value| *value == 0.0));
    let rows = build.x_exit_time.to_dense();
    assert!(rows.iter().all(|value| (-1e-12..=1.0 + 1e-12).contains(value)));
    let anchor = |age: f64| evaluate_survival_time_basis_row(age, &settings).expect("an anchor");
    assert!(anchor(0.0).iter().all(|value| *value == 0.0));
    assert!(anchor(30.0).iter().any(|value| *value > 1e-9));
}

/// A person who enters at ε is almost one who enters at the origin: the index falls by the same step
/// for each factor of ε, and log Φ(−η) goes to zero. A row from the origin has the index of the left
/// end instead, so the likelihood leaves its entry out (#2336).
#[test]
fn a_late_entry_near_the_origin_costs_nothing() {
    let exit = array![0.05, 0.2, 0.6, 1.1, 1.8, 2.5, 3.3, 4.0, 4.8, 5.5];
    let index = |entry: f64| {
        let (build, _) = ispline(&Array1::from_elem(exit.len(), entry), &exit, 4);
        0.2 * build.x_entry_time.to_dense().row(0).sum()
    };
    let [late, earlier, earliest] = [1e-2, 1e-4, 1e-6].map(&index);
    assert!(late > earlier, "{late}, {earlier}");
    assert!((late - 2.0 * earlier + earliest).abs() <= 1e-10 * (1.0 + late - earlier));
    let [earlier, earliest] = [earlier, earliest].map(|index| normal_logcdf(-index));
    assert!(earlier < earliest && earliest < 0.0, "{earlier}, {earliest}");
    assert!(index(0.0) > late);
}

/// An exit before the entry became an interval of length 1e-9 at the entry, which no later check
/// could see.
#[test]
fn an_exit_before_the_entry_is_refused() {
    let refusal = normalize_survival_time_pair(5.0, 3.0, 6).expect_err("time runs forward");
    assert!(refusal.contains("exit time 3 precedes entry time 5 at row 7"), "{refusal}");
    let floor = SURVIVAL_TIME_FLOOR;
    for (pair, expected) in [((1.0, 2.5), (1.0, 2.5)), ((0.0, 0.0), (floor, floor + floor))] {
        let found = normalize_survival_time_pair(pair.0, pair.1, 0).expect("an interval");
        assert_eq!(found, expected);
    }
}

/// The bend of a baseline is zero at its anchor, so a constant is no part of it, and a penalty of
/// order m leaves m − 1 directions free (#2306).
#[test]
fn a_timewiggle_has_each_penalty_that_was_asked_for() {
    let settings = LinkWiggleFormulaSpec {
        degree: 3,
        num_internal_knots: 4,
        penalty_orders: vec![1, 2, 3],
        double_penalty: false,
    };
    let build = build_survival_timewiggle_from_baseline(
        &array![0.1, 0.3, 0.5, 0.8],
        &array![0.4, 0.7, 1.0, 1.4],
        &array![0.9, 1.1, 1.2, 1.3],
        &settings,
    )
    .expect("a bend of the baseline");
    assert_eq!(build.penalties.len(), 3);
    assert_eq!(build.nullspace_dims, vec![0, 1, 2]);
}

/// Entries shortly before their exits, over a follow-up of fourteen years.
fn follow_up() -> (Array1<f64>, Array1<f64>) {
    let exit = Array1::from_iter((1..=40).map(|i| 0.25 + 0.35 * f64::from(i)));
    (exit.mapv(|time| (time - 0.2).max(1e-3)), exit)
}

/// The knots of a margin, its rows at entry and exit with the time derivative at exit, and its
/// penalties.
fn parts(
    margin: Result<SurvivalCovariateTermBlockTemplate, String>,
) -> (SurvivalCovariateTimeBasis, [Array2<f64>; 3], Vec<Array2<f64>>) {
    let SurvivalCovariateTermBlockTemplate::TimeVarying {
        time_basis,
        time_basis_entry,
        time_basis_exit,
        time_basis_derivative_exit,
        time_penalties,
        ..
    } = margin.expect("a margin")
    else {
        panic!("a margin varies with time");
    };
    (time_basis, [time_basis_entry, time_basis_exit, time_basis_derivative_exit], time_penalties)
}

/// A saved model has the knots of the margin and nothing else of it. What is rebuilt from them is
/// what was fitted, to the last bit (#2765).
#[test]
fn a_margin_is_rebuilt_from_its_knots() {
    let (entry, exit) = follow_up();
    let covariate = Array2::from_shape_fn((exit.len(), 2), |(row, column)| {
        if column == 0 { 1.0 } else { 0.05 * row as f64 - 1.0 }
    });
    for (functions, degree) in [(4, 2), (5, 3), (8, 3)] {
        let fitted =
            build_time_varying_survival_covariate_template(&entry, &exit, functions, degree, "slope");
        let (basis, rows, penalties) = parts(fitted);
        let (_, rebuilt, rebuilt_penalties) =
            parts(replay_time_varying_survival_covariate_template(&entry, &exit, &basis, "slope"));
        assert_eq!(rebuilt, rows);
        assert_eq!(rebuilt_penalties, penalties);

        let design = DesignMatrix::from(covariate.clone());
        let designs = replay_slope_follow_up_designs(&entry, &exit, &basis, &design)
            .expect("the designs of the slope");
        let designs = [designs.entry, designs.exit, designs.derivative_exit];
        for (design, rows) in designs.iter().zip(&rows) {
            let design = design.to_dense();
            assert_eq!(design.dim(), (exit.len(), 2 * functions));
            for ((row, column), found) in design.indexed_iter() {
                let expected =
                    covariate[[row, column / functions]] * rows[[row, column % functions]];
                assert!((found - expected).abs() <= 1e-15 * (1.0 + expected.abs()));
            }
        }
    }
}

/// Inside the knots, at both ends and beyond them. A row from the origin has no entry, so its rows
/// are zero and not 0·1/0.
#[test]
fn the_time_derivative_of_a_margin_is_that_of_its_rows() {
    let (first, last) = (0.5_f64, 8.0_f64);
    let knots = [vec![first.ln(); 4], vec![0.0, 1.1], vec![last.ln(); 4]].concat();
    let basis = SurvivalCovariateTimeBasis { degree: 3, knots };
    let rows = |times: &Array1<f64>| {
        slope_time_margin_rows(&basis, times.view(), TimeMarginAbscissa::Entry).expect("rows")
    };
    let times = array![0.0, 0.1, first, 0.9, 1.0, 3.0, last, 40.0];
    let step = 1e-5_f64;
    let at = rows(&times);
    let [above, below] = [1.0 + step, 1.0 - step].map(|factor| rows(&(&times * factor)).value);
    assert!(at.value.row(0).iter().chain(at.derivative.row(0)).all(|value| *value == 0.0));
    for (row, &time) in times.iter().enumerate().skip(1) {
        let difference = (&above.row(row) - &below.row(row)) / (2.0 * step * time);
        assert!(at.derivative.row(row).iter().any(|value| value.abs() > 1e-3));
        for (reported, difference) in at.derivative.row(row).iter().zip(&difference) {
            assert!(
                (reported - difference).abs() < 1e-3 * (1.0 + reported.abs()),
                "{time}: {reported} against {difference}"
            );
        }
    }
}

/// Only an effect that stays the same during follow-up costs nothing. The curvature alone also left
/// a drift in ln t free, and no smoothing could bring an effect back to a constant (#2765).
#[test]
fn the_penalties_of_a_margin_leave_only_the_constant_free() {
    let (entry, exit) = follow_up();
    for (functions, degree) in [(4, 2), (5, 3), (8, 3)] {
        let margin =
            build_time_varying_survival_covariate_template(&entry, &exit, functions, degree, "slope");
        let (_, _, penalties) = parts(margin);
        let total = penalties.iter().fold(Array2::<f64>::zeros((functions, functions)), |sum, s| sum + s);
        let (values, _) = total.eigh(Side::Lower).expect("eigenvalues");
        let largest = values.iter().fold(0.0_f64, |largest, value| largest.max(*value));
        // The rule by which a fit counts the free directions.
        let floor = largest * functions as f64 * f64::EPSILON;
        assert!(largest > 0.0);
        assert_eq!(values.iter().filter(|value| **value <= floor).count(), 1, "{values}");
        let constant = Array1::<f64>::ones(functions);
        assert!(constant.dot(&total.dot(&constant)) <= floor * functions as f64);
    }
}
