use super::*;
use ndarray::{Array1, Array2, Array3, array};

/// #2937: a fit that stops on a `SurvivalError` raises the class of the
/// refusal's category.
#[test]
fn survival_error_failure_categories_2937() {
    use gam_problem::FailureCategory;
    let cases = [
        (SurvivalError::DimensionMismatch, FailureCategory::Input),
        (SurvivalError::NonFiniteInput, FailureCategory::Input),
        (SurvivalError::InvalidTimeGrid, FailureCategory::Input),
        (
            SurvivalError::InvalidInput {
                reason: "negative weight".to_string(),
            },
            FailureCategory::Input,
        ),
        (
            SurvivalError::EventCodeInvalid {
                reason: "multi-cause label 3".to_string(),
            },
            FailureCategory::Input,
        ),
        (SurvivalError::NonMonotoneCumulativeHazard, FailureCategory::Numerical),
        (
            SurvivalError::NumericalFailure {
                reason: "hazard overflow".to_string(),
            },
            FailureCategory::Numerical,
        ),
    ];
    for (error, expected) in cases {
        assert_eq!(error.failure_category(), expected, "{error}");
    }
}

#[test]
fn saved_cause_specific_alo_matches_independent_closed_form() {
    let eta_exit = 0.4_f64;
    let eta_entry = -0.3_f64;
    let derivative_exit = 1.7_f64;
    let weight = 2.2_f64;
    let geometry = cause_specific_survival_alo_row_geometry(CauseSpecificSurvivalAloRowInput {
        eta_exit,
        eta_entry,
        derivative_exit,
        prior_weight: weight,
        entry_active: true,
        event: true,
    })
    .expect("valid cause-specific row");
    let expected_score = [
        weight * (eta_exit.exp() - 1.0),
        -weight * eta_entry.exp(),
        -weight / derivative_exit,
    ];
    let expected_hessian = [
        [weight * eta_exit.exp(), 0.0, 0.0],
        [0.0, -weight * eta_entry.exp(), 0.0],
        [0.0, 0.0, weight / derivative_exit.powi(2)],
    ];
    for row in 0..3 {
        assert!((geometry.nll_score[row] - expected_score[row]).abs() <= 2.0e-14);
        for column in 0..3 {
            assert!(
                (geometry.observed_hessian[row][column] - expected_hessian[row][column]).abs()
                    <= 2.0e-14
            );
        }
    }
    let score_meat = geometry.nll_score[0] * geometry.nll_score[0];
    assert!(
        (geometry.observed_hessian[0][0] - score_meat).abs() > 1.0e-2,
        "survival observed W and empirical score meat C must remain separate"
    );
}

#[test]
fn saved_cause_specific_alo_does_not_read_the_predictor_of_an_absent_part_932() {
    let row = |absent: f64| {
        cause_specific_survival_alo_row_geometry(CauseSpecificSurvivalAloRowInput {
            eta_exit: 0.4,
            eta_entry: absent,
            derivative_exit: absent,
            prior_weight: 2.2,
            entry_active: false,
            event: false,
        })
        .expect("a censored row from the origin")
    };
    let expected = row(1.0);
    assert_eq!(expected.nll_score[1..], [0.0; 2]);
    for absent in [0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(row(absent), expected);
    }
}

fn by_cause(hazards: &Array3<f64>) -> Vec<Array2<f64>> {
    hazards.outer_iter().map(|cause| cause.to_owned()).collect()
}

#[test]
fn competing_risks_cif_constant_hazard_matches_closed_form() {
    let times = array![0.0, 2.0, 5.0, 10.0];
    let disease_rates = [0.12, 0.06];
    let death_rates = [0.05, 0.02];
    let cumulative = Array3::from_shape_fn((2, 2, times.len()), |(endpoint, row, time_idx)| {
        let rate = if endpoint == 0 {
            disease_rates[row]
        } else {
            death_rates[row]
        };
        rate * times[time_idx]
    });

    let result =
        assemble_competing_risks_cif_from_endpoints(times.view(), &by_cause(&cumulative)).expect("assemble CIF");

    for row in 0..2 {
        let total_rate = disease_rates[row] + death_rates[row];
        for time_idx in 0..times.len() {
            let failure = 1.0 - (-total_rate * times[time_idx]).exp();
            let expected_disease = disease_rates[row] / total_rate * failure;
            let expected_death = death_rates[row] / total_rate * failure;
            assert!((result.cif[0][[row, time_idx]] - expected_disease).abs() < 1e-12);
            assert!((result.cif[1][[row, time_idx]] - expected_death).abs() < 1e-12);
            assert!(
                (result.cif[0][[row, time_idx]]
                    + result.cif[1][[row, time_idx]]
                    + result.overall_survival[[row, time_idx]]
                    - 1.0)
                    .abs()
                    < 1e-12
            );
        }
    }
}

#[test]
fn competing_risks_cif_rejects_nonmonotone_hazards() {
    let times = array![0.0, 1.0, 2.0];
    let cumulative = Array3::from_shape_vec((1, 1, 3), vec![0.0, 0.2, 0.1]).expect("shape");
    let err = assemble_competing_risks_cif_from_endpoints(times.view(), &by_cause(&cumulative))
        .expect_err("nonmonotone cumulative hazard should be rejected");
    assert!(matches!(err, SurvivalError::NonMonotoneCumulativeHazard));
}

/// #3529: whether a row's decrease is refused depends only on that row's
/// own values. Row 0 carries `H ~ 1e3`, row 1 a genuine relative
/// decrease of `1e-5` at `H ~ 1e-3`. The old batch-wide tolerance
/// `1e-10 * max|H| = 1e-7` let row 1's `1e-8` decrease through as a zero
/// increment.
#[test]
fn competing_risks_cif_refuses_a_small_row_decrease_beside_a_large_row_3529() {
    let times = array![1.0, 2.0, 3.0];
    let row1_peak = 1.0e-3_f64;
    let row1_after = row1_peak * (1.0 - 1.0e-5);
    let cumulative = vec![array![[500.0, 900.0, 1000.0], [0.5e-3, row1_peak, row1_after]]];
    let err = assemble_competing_risks_cif_from_endpoints(times.view(), &cumulative)
        .expect_err("a 1e-5 relative decrease is not rounding");
    assert!(matches!(err, SurvivalError::NonMonotoneCumulativeHazard));

    // Removing row 1's decrease leaves row 0 unchanged and assembles.
    let mut monotone = cumulative.clone();
    monotone[0][[1, 2]] = row1_peak;
    assemble_competing_risks_cif_from_endpoints(times.view(), &monotone)
        .expect("nondecreasing rows assemble");
}

#[test]
fn competing_risks_cif_plateaus_and_three_causes_conserve_probability() {
    let times = array![0.0, 1.0, 3.0, 7.0, 12.0];
    let cumulative = Array3::from_shape_vec(
        (3, 2, 5),
        vec![
            // cause 1
            0.0, 0.2, 0.2, 0.5, 1.1, 0.0, 0.0, 0.4, 0.4, 0.9, // cause 2
            0.0, 0.1, 0.3, 0.3, 0.7, 0.0, 0.2, 0.2, 0.8, 0.8, // cause 3
            0.0, 0.0, 0.2, 0.6, 0.6, 0.0, 0.1, 0.5, 0.5, 1.5,
        ],
    )
    .expect("shape");

    let result =
        assemble_competing_risks_cif_from_endpoints(times.view(), &by_cause(&cumulative)).expect("assemble CIF");

    for row in 0..2 {
        for time_idx in 0..times.len() {
            let total_cif = result.cif[0][[row, time_idx]]
                + result.cif[1][[row, time_idx]]
                + result.cif[2][[row, time_idx]];
            assert!(
                (total_cif + result.overall_survival[[row, time_idx]] - 1.0).abs() < 1e-12,
                "probability mass mismatch at row={row}, time_idx={time_idx}"
            );
            assert!((0.0..=1.0).contains(&result.overall_survival[[row, time_idx]]));
            for cause in 0..3 {
                assert!((0.0..=1.0).contains(&result.cif[cause][[row, time_idx]]));
                if time_idx > 0 {
                    assert!(
                        result.cif[cause][[row, time_idx]] + 1e-12
                            >= result.cif[cause][[row, time_idx - 1]],
                        "CIF decreased for cause={cause}, row={row}, time_idx={time_idx}"
                    );
                }
            }
        }
    }

    // Cause 1 is flat between t=1 and t=3 for row 0, but other causes
    // fail in that interval; its CIF must remain exactly flat.
    assert_eq!(result.cif[0][[0, 1]], result.cif[0][[0, 2]]);
    // All causes are flat between t=3 and t=7 for row 1 except cause 2;
    // causes 1 and 3 must not move.
    assert_eq!(result.cif[0][[1, 2]], result.cif[0][[1, 3]]);
    assert_eq!(result.cif[2][[1, 2]], result.cif[2][[1, 3]]);
}

#[test]
fn competing_risks_cif_rejects_bad_time_grids_and_nonfinite_hazards() {
    let cumulative = Array3::zeros((2, 1, 2));

    for times in [array![0.0, 0.0], array![1.0, 0.5], array![-1.0, 1.0]] {
        let err = assemble_competing_risks_cif_from_endpoints(times.view(), &by_cause(&cumulative))
            .expect_err("bad time grid should be rejected");
        assert!(matches!(err, SurvivalError::InvalidTimeGrid));
    }

    let times = array![0.0, 1.0];
    let nonfinite = Array3::from_shape_vec((1, 1, 2), vec![0.0, f64::NAN]).expect("shape");
    let err = assemble_competing_risks_cif_from_endpoints(times.view(), &by_cause(&nonfinite))
        .expect_err("nonfinite hazard should be rejected");
    assert!(matches!(err, SurvivalError::NonFiniteInput));
}

#[test]
fn competing_risks_cif_extreme_hazards_remain_bounded() {
    let times = array![0.0, 1.0, 2.0];
    let cumulative =
        Array3::from_shape_vec((2, 1, 3), vec![0.0, 500.0, 1000.0, 0.0, 250.0, 1000.0])
            .expect("shape");

    let result =
        assemble_competing_risks_cif_from_endpoints(times.view(), &by_cause(&cumulative)).expect("assemble CIF");

    for value in result
        .cif
        .iter()
        .flat_map(|m| m.iter())
        .chain(result.overall_survival.iter())
    {
        assert!(value.is_finite());
        assert!((0.0..=1.0).contains(value));
    }
    assert!((result.cif[0][[0, 2]] + result.cif[1][[0, 2]] - 1.0).abs() < 1e-12);
    assert_eq!(result.overall_survival[[0, 2]], 0.0);
}

/// Few survive, but not nobody.
#[test]
fn overall_survival_keeps_its_digits_at_a_large_hazard() {
    let cumulative = [array![[1.0, 20.0]], array![[2.0, 30.0]]];
    let times = array![1.0, 2.0];
    let result = assemble_competing_risks_cif_from_endpoints(times.view(), &cumulative)
        .expect("assemble CIF");
    for (found, exact) in result.overall_survival.iter().zip([(-3.0_f64).exp(), (-50.0_f64).exp()]) {
        assert!((found / exact - 1.0).abs() < 1e-14, "{found}, exactly {exact}");
    }
}

/// Rows whose columns are all time columns.
fn survival_inputs<'a>(
    age_entry: &'a Array1<f64>,
    age_exit: &'a Array1<f64>,
    event_target: &'a Array1<u8>,
    sampleweight: &'a Array1<f64>,
    time_entry: &Array2<f64>,
    time_exit: &Array2<f64>,
    time_derivative: &Array2<f64>,
) -> SurvivalTimeCovarInputs<'a> {
    SurvivalTimeCovarInputs {
        age_entry: age_entry.view(),
        age_exit: age_exit.view(),
        event_target: event_target.view(),
        sampleweight: sampleweight.view(),
        time_entry: time_entry.clone(),
        time_exit: time_exit.clone(),
        time_derivative: time_derivative.clone(),
        covariates: Arc::new(Array2::zeros((age_entry.len(), 0))),
    }
}

/// Three events, one of them from the origin, and a censored row, on a Weibull baseline with
/// an intercept: `[1, ln t]`.
fn delayed_entry_model(penalties: PenaltyBlocks) -> WorkingModelSurvival {
    let age_entry = array![0.5_f64, 0.0, 0.3, 0.9];
    let age_exit = array![1.4_f64, 1.0, 2.0, 1.1];
    let line = |ages: &Array1<f64>| {
        Array2::from_shape_fn((ages.len(), 2), |(i, j)| [1.0, ages[i].max(1e-8).ln()][j])
    };
    let derivative = Array2::from_shape_fn((4, 2), |(i, j)| [0.0, 1.0 / age_exit[i]][j]);
    WorkingModelSurvival::from_time_and_covariates(
        survival_inputs(
            &age_entry,
            &age_exit,
            &array![1u8, 1, 0, 1],
            &array![1.0_f64, 2.5, 0.7, 1.3],
            &line(&age_entry),
            &line(&age_exit),
            &derivative,
        ),
        SurvivalBaselineOffsets {
            eta_entry: array![0.2_f64, 0.0, 0.1, 0.05].view(),
            eta_exit: array![0.4_f64, 0.5, 0.7, 0.3].view(),
            derivative_exit: array![0.3_f64, 0.8, 0.5, 0.6].view(),
        },
        penalties,
    )
    .expect("model build")
}

/// The penalty on second differences of an almost straight curve, against its exact value in
/// whole numbers.
#[test]
fn a_strong_penalty_on_an_almost_straight_curve_keeps_its_digits() {
    let differences = Array2::from_shape_fn((6, 8), |(i, j)| match j.wrapping_sub(i) {
        0 | 2 => 1.0,
        1 => -2.0,
        _ => 0.0,
    });
    let (strength, unit) = (1e8, 2.0_f64.powi(-52));
    let third = (1_i128 << 50) / 3;
    let bumps: [i128; 8] = [3, -5, 2, 7, -1, 4, -6, 5];
    let whole: Vec<i128> = (0..).zip(bumps).map(|(j, bump)| j * third + (bump << 20)).collect();
    let bends: Vec<i128> = whole.windows(3).map(|at| at[0] - 2 * at[1] + at[2]).collect();
    let penalties = PenaltyBlocks::new(vec![PenaltyBlock {
        matrix: differences.t().dot(&differences),
        lambda: strength,
        range: 0..8,
        nullspace_dim: 2,
    }]);
    let beta: Array1<f64> = whole.iter().map(|&value| value as f64 * unit).collect();

    let energy = 0.5 * strength * unit * unit * bends.iter().map(|bend| bend * bend).sum::<i128>() as f64;
    let found = penalties.deviance(&beta);
    assert!((found / energy - 1.0).abs() < 1e-6, "energy {found:e}, exactly {energy:e}");
    for (j, found) in penalties.gradient(&beta).into_iter().enumerate() {
        let exact: i128 = (0..6).map(|i| differences[[i, j]] as i128 * bends[i]).sum();
        let exact = strength * unit * exact as f64;
        assert!((found / exact - 1.0).abs() < 1e-12, "slope {j}: {found:e}, exactly {exact:e}");
    }
}

/// An event at a time where the structural hazard derivative is exactly zero
/// has a likelihood of `−∞`: the row's derivative predictor is `0` with no
/// rounding accumulated, so its band is `0` and the band clamp reports a value
/// of `0`. `update_state` must refuse it as a typed constraint violation
/// instead of forming `ln 0` and `0/0`. A censored row with the same zero
/// derivative stays feasible, because its likelihood never takes the
/// derivative's logarithm.
#[test]
fn event_at_zero_structural_derivative_is_a_typed_refusal_not_nan() {
    let age_entry = array![0.0_f64];
    let age_exit = array![1.0_f64];
    let sampleweight = array![1.0_f64];
    let x_entry = array![[1.0_f64, 0.0]];
    let x_exit = array![[1.0_f64, 0.0]];
    let x_derivative = array![[0.0_f64, 0.0]];
    let beta = array![-0.2_f64, 0.4];
    let level = array![0.0_f64];
    let build = |event_target: &Array1<u8>| {
        WorkingModelSurvival::from_time_and_covariates(
            survival_inputs(
                &age_entry,
                &age_exit,
                event_target,
                &sampleweight,
                &x_entry,
                &x_exit,
                &x_derivative,
            ),
            SurvivalBaselineOffsets {
                eta_entry: level.view(),
                eta_exit: level.view(),
                derivative_exit: level.view(),
            },
            PenaltyBlocks::new(Vec::new()),
        )
        .expect("model build")
    };
    let event_model = build(&array![1u8]);
    match event_model.update_state(&beta) {
        Err(EstimationError::ParameterConstraintViolation(message)) => assert!(
            message.contains("row 0"),
            "the refusal must name the event row: {message}"
        ),
        other => panic!(
            "an event at a zero structural derivative must be a typed refusal, got {:?}",
            other.map(|state| state.deviance)
        ),
    }
    let censored_model = build(&array![0u8]);
    let state = censored_model
        .update_state(&beta)
        .expect("a censored row at a zero structural derivative is feasible");
    assert!(state.deviance.is_finite(), "deviance {}", state.deviance);
}

/// A structural model on the time block `[log(t/(1+t)), log(1+t)]`, whose
/// columns sum to `log t`, with an intercept in column 2 and a covariate in
/// column 3. The derivative offset `0.1/t` leaves the block a slope of `0.9`
/// in `log t`. The last row has weight zero, and its derivative offset is
/// off that curve. `eta_offset_shift` moves every predictor offset.
fn log_time_block_model(
    age_entry: Array1<f64>,
    event_target: Array1<u8>,
    structural: bool,
    eta_offset_shift: f64,
) -> WorkingModelSurvival {
    let age_exit = array![1.4_f64, 1.0, 2.0, 1.1, 40.0];
    let sampleweight = array![1.0_f64, 2.5, 0.7, 1.3, 0.0];
    let covariate = array![0.4_f64, -1.1, 0.8, 0.2, 3.0];
    let mut x_entry = Array2::<f64>::zeros((5, 4));
    let mut x_exit = Array2::<f64>::zeros((5, 4));
    let mut x_derivative = Array2::<f64>::zeros((5, 4));
    for i in 0..5 {
        let entry = age_entry[i].max(1e-8);
        let exit = age_exit[i];
        x_entry.row_mut(i).assign(&array![
            (entry / (1.0 + entry)).ln(),
            entry.ln_1p(),
            1.0,
            covariate[i]
        ]);
        x_exit.row_mut(i).assign(&array![
            (exit / (1.0 + exit)).ln(),
            exit.ln_1p(),
            1.0,
            covariate[i]
        ]);
        x_derivative[[i, 0]] = 1.0 / (exit * (1.0 + exit));
        x_derivative[[i, 1]] = 1.0 / (1.0 + exit);
    }
    let o_entry = array![0.2_f64, 0.0, 0.1, 0.05, 0.3] + eta_offset_shift;
    let o_exit = array![0.4_f64, 0.5, 0.7, 0.3, 0.9] + eta_offset_shift;
    let mut o_deriv = age_exit.mapv(|t| 0.1 / t);
    o_deriv[4] = 0.5;
    let mut model = WorkingModelSurvival::from_time_and_covariates(
        survival_inputs(
            &age_entry,
            &age_exit,
            &event_target,
            &sampleweight,
            &x_entry,
            &x_exit,
            &x_derivative,
        ),
        SurvivalBaselineOffsets {
            eta_entry: o_entry.view(),
            eta_exit: o_exit.view(),
            derivative_exit: o_deriv.view(),
        },
        PenaltyBlocks::new(Vec::new()),
    )
    .expect("model build");
    if structural {
        model
            .set_structural_monotonicity(2)
            .expect("structural monotonicity");
    }
    model
}

/// The exponential-baseline start gives the log cumulative hazard a unit
/// slope in `log t`, and its level is the one where the model's own gradient
/// is zero in the intercept. The zero-weight row, an event with a long
/// exposure and its own derivative offset, moves neither. A common predictor
/// offset that would overflow or underflow `exp` moves only the level
/// (#4589).
#[test]
fn exponential_baseline_start_is_a_unit_log_time_slope_at_its_stationary_level_4589() {
    for eta_offset_shift in [0.0, -744.0, 800.0] {
        let model = log_time_block_model(
            array![0.5, 0.0, 0.3, 0.9, 0.2],
            array![1u8, 1u8, 0u8, 1u8, 1u8],
            true,
            eta_offset_shift,
        );
        assert!(model.has_delayed_entry());
        let start = model.exponential_baseline_start(2).expect("start");
        assert!((start[0] - 0.9).abs() < 1e-9, "a[0]={:.12e}", start[0]);
        assert!((start[1] - 0.9).abs() < 1e-9, "a[1]={:.12e}", start[1]);
        assert_eq!(start[3], 0.0);
        let state = model.update_state(&start).expect("state");
        assert!(
            state.gradient[2].abs() < 1e-9,
            "intercept gradient at the start, offset shift {eta_offset_shift}: {:.3e}",
            state.gradient[2]
        );
    }
}

/// `exp` of the rise over each delayed-entry row overflows here.
#[test]
fn a_steep_baseline_has_a_stationary_level_4593() {
    let model = log_time_block_model(
        array![0.5, 0.0, 0.3, 0.9, 0.2],
        array![1u8, 1u8, 0u8, 1u8, 1u8],
        true,
        0.0,
    );
    let mut steep = array![4000.0, 4000.0, 0.0, 0.0];
    steep[2] = model.stationary_level(&steep).expect("level");
    let state = model.update_state(&steep).expect("state");
    assert!(state.gradient[2].abs() < 1e-9, "intercept gradient {:.3e}", state.gradient[2]);
}

#[test]
fn exponential_baseline_start_needs_a_structural_block_an_intercept_and_an_event_4589() {
    let entry = array![0.5, 0.0, 0.3, 0.9, 0.2];
    let events = array![1u8, 1u8, 0u8, 1u8, 1u8];
    let structural = log_time_block_model(entry.clone(), events.clone(), true, 0.0);
    // Column 1 is in the time block and column 4 does not exist.
    assert!(structural.exponential_baseline_start(1).is_none());
    assert!(structural.exponential_baseline_start(4).is_none());
    assert!(
        log_time_block_model(entry.clone(), events, false, 0.0)
            .exponential_baseline_start(2)
            .is_none()
    );
    // The only event left is on the zero-weight row.
    assert!(
        log_time_block_model(entry, array![0u8, 0u8, 0u8, 0u8, 1u8], true, 0.0)
            .exponential_baseline_start(2)
            .is_none()
    );
}

/// A delayed entry on a zero-weight row is not in the likelihood (#4589).
#[test]
fn delayed_entry_counts_weighted_rows_only_4589() {
    let events = array![1u8, 1u8, 0u8, 1u8, 1u8];
    assert!(
        !log_time_block_model(array![0.0, 0.0, 0.0, 0.0, 0.2], events.clone(), true, 0.0)
            .has_delayed_entry()
    );
    assert!(
        log_time_block_model(array![0.0, 0.0, 0.3, 0.0, 0.0], events, true, 0.0)
            .has_delayed_entry()
    );
}

/// The delayed-entry objective's β-gradient and β-Hessian are the
/// derivatives of the deviance `update_state` reports — checked by central
/// differences on a fixture with a genuine entry interval, since the
/// left-truncation Hessian is the one term the right-censored tests never
/// exercise (#2814).
#[test]
fn delayed_entry_gradient_and_hessian_match_finite_differences_2814() {
    let model = delayed_entry_model(PenaltyBlocks::new(Vec::new()));
    let beta = array![-0.7_f64, 0.6];
    let state = model.update_state(&beta).expect("state");
    let objective = |b: &Array1<f64>| 0.5 * model.update_state(b).expect("state").deviance;
    let gradient = |b: &Array1<f64>| model.update_state(b).expect("state").gradient;
    let h = 1e-5;
    for j in 0..beta.len() {
        let mut plus = beta.clone();
        let mut minus = beta.clone();
        plus[j] += h;
        minus[j] -= h;
        let fd = (objective(&plus) - objective(&minus)) / (2.0 * h);
        assert!(
            (state.gradient[j] - fd).abs() <= 1e-6 * (1.0 + fd.abs()),
            "∂(½ deviance)/∂β[{j}]: analytic={:.9e} fd={:.9e}",
            state.gradient[j],
            fd
        );
        let fd_row = (gradient(&plus) - gradient(&minus)) / (2.0 * h);
        let hessian = state.hessian.as_dense().expect("dense hessian");
        for k in 0..beta.len() {
            assert!(
                (hessian[[k, j]] - fd_row[k]).abs() <= 1e-5 * (1.0 + fd_row[k].abs()),
                "∂²(½ deviance)/∂β[{k}]∂β[{j}]: analytic={:.9e} fd={:.9e}",
                hessian[[k, j]],
                fd_row[k]
            );
        }
    }
}

/// `D²_β H[u, v]` is the derivative of the first-order Hessian drift along
/// `v`: central differences of the analytic `D_β H[u]` on the delayed-entry
/// fixture, which carries entry, exit and event rows (#2912).
#[test]
fn survival_hessian_second_derivative_matches_central_difference_of_first_2912() {
    let model = delayed_entry_model(PenaltyBlocks::new(Vec::new()));
    let beta = array![-0.7_f64, 0.6];
    let u = array![0.3_f64, -0.2];
    let v = array![-0.15_f64, 0.25];
    let analytic = model
        .hessian_drift(&beta, &u, Some(&v))
        .expect("second-order drift");
    let h = 1e-5;
    let plus = model
        .hessian_drift(&(&beta + &(&v * h)), &u, None)
        .expect("first-order drift at beta + h v");
    let minus = model
        .hessian_drift(&(&beta - &(&v * h)), &u, None)
        .expect("first-order drift at beta - h v");
    let fd = (plus - minus) / (2.0 * h);
    assert!(
        analytic.iter().any(|value| value.abs() > 1e-3),
        "the fixture must exercise a non-zero second-order drift: {analytic:?}"
    );
    for r in 0..beta.len() {
        for c in 0..beta.len() {
            assert!(
                (analytic[[r, c]] - fd[[r, c]]).abs() <= 1e-6 * (1.0 + fd[[r, c]].abs()),
                "D²H[u, v][{r},{c}]: analytic={:.9e} fd={:.9e}",
                analytic[[r, c]],
                fd[[r, c]]
            );
        }
    }
}

/// The ρ-gradient of the survival criterion is the derivative of its value, and the ρ-Hessian
/// that of the gradient (#2912): central differences with the mode solved again on each side.
/// The penalties overlap (#2331), and the first has axes across the coefficients, so the frame
/// the criterion is evaluated in is a rotation.
#[test]
fn survival_laml_rho_derivatives_match_central_differences_2912() {
    let penalty = |matrix: Array2<f64>, range: std::ops::Range<usize>| PenaltyBlock {
        matrix,
        lambda: 1.0,
        range,
        nullspace_dim: 0,
    };
    let model = delayed_entry_model(PenaltyBlocks::new(vec![
        penalty(array![[1.0, 0.6], [0.6, 1.5]], 0..2),
        penalty(array![[1.0]], 1..2),
    ]));
    let options = gam_solve::pirls::WorkingModelPirlsOptions {
        max_iterations: 400,
        convergence_tolerance: crate::survival::SURVIVAL_LAML_STATIONARITY_RELATIVE_TOL,
        max_step_halving: 40,
        coefficient_lower_bounds: None,
        linear_constraints: None,
    };
    let laml = |rho: &Array1<f64>, mode: gam_problem::EvalMode| {
        let mut candidate = model.clone();
        candidate
            .set_penalty_lambdas(&[rho[0].exp(), rho[1].exp()])
            .expect("penalty lambdas");
        let summary = gam_solve::pirls::runworking_model_pirls(
            &mut candidate,
            gam_problem::Coefficients::new(array![-0.7_f64, 0.6]),
            &options,
        )
        .expect("inner solve");
        assert!(
            summary.status.is_converged(),
            "inner solve at rho={rho:?} ended {:?}",
            summary.status
        );
        let beta = summary.beta.as_ref().to_owned();
        let state = candidate.update_state(&beta).expect("state");
        candidate
            .unified_lamlobjective_and_rhogradient(&beta, &state, rho, mode)
            .expect("survival LAML")
    };
    let rho = array![0.3_f64, -0.4];
    let (_, gradient, hessian, _) = laml(&rho, gam_problem::EvalMode::ValueGradientHessian);
    let hessian = hessian.expect("the rho-Hessian was requested");
    assert!(
        hessian.iter().any(|value| value.abs() > 1e-3),
        "the fixture must exercise a non-zero rho-Hessian: {hessian:?}"
    );
    let h = 1e-4;
    for j in 0..rho.len() {
        let mut plus = rho.clone();
        let mut minus = rho.clone();
        plus[j] += h;
        minus[j] -= h;
        let [(above, gradient_plus, ..), (below, gradient_minus, ..)] =
            [plus, minus].map(|rho| laml(&rho, gam_problem::EvalMode::ValueAndGradient));
        let slope = (above - below) / (2.0 * h);
        assert!((gradient[j] - slope).abs() <= 1e-6, "{} and not {slope}", gradient[j]);
        let fd = (gradient_plus - gradient_minus) / (2.0 * h);
        for k in 0..rho.len() {
            assert!(
                (hessian[[k, j]] - fd[k]).abs() <= 1e-4 * (1.0 + fd[k].abs()),
                "∂²LAML/∂ρ[{k}]∂ρ[{j}]: analytic={:.9e} fd={:.9e}",
                hessian[[k, j]],
                fd[k]
            );
        }
    }
}

#[test]
fn offset_channel_residuals_match_central_fd_of_nll() {
    // Three observations: two events (non-origin entry and origin entry)
    // and one censored row. This exercises every nonzero channel at least
    // once: r_exit from all rows, r_entry only from the first (has entry
    // interval), r_derivative only from events.
    let age_entry = array![0.5_f64, 0.0, 0.3];
    let age_exit = array![1.4_f64, 1.0, 2.0];
    let event_target = array![1u8, 1u8, 0u8];
    let sampleweight = array![1.0_f64, 2.5, 0.7];
    let x_entry = array![
        [1.0, age_entry[0].ln()],
        [1.0, age_entry[1].max(1e-8).ln()],
        [1.0, age_entry[2].ln()]
    ];
    let x_exit = array![
        [1.0, age_exit[0].ln()],
        [1.0, age_exit[1].ln()],
        [1.0, age_exit[2].ln()]
    ];
    let x_derivative = array![
        [0.0, 1.0 / age_exit[0]],
        [0.0, 1.0 / age_exit[1]],
        [0.0, 1.0 / age_exit[2]]
    ];
    // Baseline offsets chosen so η_entry, η_exit, s are all comfortably
    // away from overflow / monotonicity-violation boundaries.
    let o_entry = array![0.2_f64, 0.0, 0.1];
    let o_exit = array![0.4_f64, 0.5, 0.7];
    let o_deriv = array![0.3_f64, 0.8, 0.5];
    let penalties = PenaltyBlocks::new(Vec::new());
    let beta = array![-0.7_f64, 0.6];

    let build = |o_e: &Array1<f64>, o_x: &Array1<f64>, o_d: &Array1<f64>| {
        WorkingModelSurvival::from_time_and_covariates(
            survival_inputs(
                &age_entry,
                &age_exit,
                &event_target,
                &sampleweight,
                &x_entry,
                &x_exit,
                &x_derivative,
            ),
            SurvivalBaselineOffsets {
                eta_entry: o_e.view(),
                eta_exit: o_x.view(),
                derivative_exit: o_d.view(),
            },
            penalties.clone(),
        )
        .expect("model build")
    };

    let base = build(&o_entry, &o_exit, &o_deriv);
    let resid = base
        .offset_channel_residuals(&beta)
        .expect("offset residuals");
    assert_eq!(resid.exit.len(), 3);
    assert_eq!(resid.entry.len(), 3);
    assert_eq!(resid.derivative.len(), 3);

    // NLL equals half the deviance returned by update_state; that is the
    // exact unpenalized loss whose offset partials r_{X,E,D} encode.
    let nll = |m: &WorkingModelSurvival| 0.5 * m.update_state(&beta).expect("state").deviance;
    let h = 1e-6;

    // Row 1 (origin entry, event=1) has no entry interval, so r_entry[1]
    // must be exactly 0. Row 2 (censored) has r_deriv[2] exactly 0. Check
    // those identities before FD comparison on the nonzero elements.
    assert_eq!(resid.entry[1], 0.0);
    assert_eq!(resid.derivative[2], 0.0);

    for i in 0..3 {
        // exit channel: perturb o_exit[i] alone.
        {
            let mut op = o_exit.clone();
            let mut om = o_exit.clone();
            op[i] += h;
            om[i] -= h;
            let fd = (nll(&build(&o_entry, &op, &o_deriv))
                - nll(&build(&o_entry, &om, &o_deriv)))
                / (2.0 * h);
            assert!(
                (resid.exit[i] - fd).abs() < 1e-6,
                "∂NLL/∂o_X[{i}]: analytic={:.6e} fd={:.6e}",
                resid.exit[i],
                fd
            );
        }
        // entry channel: only row 0 has an entry interval; for rows with
        // entry_at_origin the offset contributes nothing to NLL and FD
        // must also be exactly 0 to numerical precision.
        {
            let mut op = o_entry.clone();
            let mut om = o_entry.clone();
            op[i] += h;
            om[i] -= h;
            let fd = (nll(&build(&op, &o_exit, &o_deriv))
                - nll(&build(&om, &o_exit, &o_deriv)))
                / (2.0 * h);
            assert!(
                (resid.entry[i] - fd).abs() < 1e-6,
                "∂NLL/∂o_E[{i}]: analytic={:.6e} fd={:.6e}",
                resid.entry[i],
                fd
            );
        }
        // derivative channel: only event rows contribute.
        {
            let mut op = o_deriv.clone();
            let mut om = o_deriv.clone();
            op[i] += h;
            om[i] -= h;
            let fd = (nll(&build(&o_entry, &o_exit, &op))
                - nll(&build(&o_entry, &o_exit, &om)))
                / (2.0 * h);
            assert!(
                (resid.derivative[i] - fd).abs() < 1e-6,
                "∂NLL/∂o_D[{i}]: analytic={:.6e} fd={:.6e}",
                resid.derivative[i],
                fd
            );
        }
    }
}

/// #3201: the survival baseline search's exact profile θ-Hessian against
/// central differences of its envelope θ-gradient, each re-solved at its
/// own inner optimum `β̂(θ)`, on a Gompertz baseline with delayed entry,
/// censoring and weights. The bar is read off the differences: the gap
/// between the `h` and `2h` differences (their truncation is a third of
/// it) plus the gradient's accumulation rounding amplified by `1/(2h)`.
#[test]
fn baseline_profile_theta_hessian_matches_central_differences_of_its_gradient_3201() {
    use crate::survival::{
        SurvivalBaselineTarget, baseline_chain_rule_gradient, baseline_offset_theta_jets,
        evaluate_survival_baseline, survival_baseline_config_from_theta,
    };
    use gam_linalg::faer_ndarray::FaerCholesky;
    let n = 48usize;
    let age_entry =
        Array1::from_shape_fn(n, |i| if i % 3 == 0 { 0.0 } else { 0.1 + 0.013 * i as f64 });
    let age_exit =
        Array1::from_shape_fn(n, |i| 0.9 + 0.06 * i as f64 + 0.35 * ((i * 7) % 5) as f64);
    let event_target = Array1::from_shape_fn(n, |i| u8::from(i % 4 != 1));
    let sampleweight = Array1::from_shape_fn(n, |i| 0.5 + 0.25 * (i % 5) as f64);
    let x_exit = Array2::from_shape_fn((n, 2), |(i, j)| {
        if j == 0 { 1.0 } else { ((i * 13) % 11) as f64 / 11.0 - 0.5 }
    });
    let x_entry = x_exit.clone();
    let x_derivative = Array2::<f64>::zeros((n, 2));
    // The inner optimum at θ, to rounding, with the model it lives on.
    let solve = |theta: &Array1<f64>| {
        let cfg = survival_baseline_config_from_theta(SurvivalBaselineTarget::Gompertz, theta)
            .expect("gompertz chart");
        let offsets = |age: f64| evaluate_survival_baseline(age, &cfg).expect("baseline");
        let o_entry = age_entry.mapv(|age| if age > 0.0 { offsets(age).0 } else { 0.0 });
        let o_exit = age_exit.mapv(|age| offsets(age).0);
        let o_deriv = age_exit.mapv(|age| offsets(age).1);
        let model = WorkingModelSurvival::from_time_and_covariates(
            survival_inputs(
                &age_entry,
                &age_exit,
                &event_target,
                &sampleweight,
                &x_entry,
                &x_exit,
                &x_derivative,
            ),
            SurvivalBaselineOffsets {
                eta_entry: o_entry.view(),
                eta_exit: o_exit.view(),
                derivative_exit: o_deriv.view(),
            },
            PenaltyBlocks::new(Vec::new()),
        )
        .expect("model build");
        let mut beta = Array1::<f64>::zeros(2);
        for _ in 0..100 {
            let state = model.update_state(&beta).expect("state");
            let step = state
                .hessian
                .to_dense()
                .cholesky(faer::Side::Lower)
                .expect("convex inner problem")
                .solvevec(&state.gradient);
            beta -= &step;
            if step.iter().all(|v| v.abs() <= f64::EPSILON * (1.0 + beta[0].abs())) {
                break;
            }
        }
        (model, beta, cfg)
    };
    let gradient = |theta: &Array1<f64>| -> (Array1<f64>, Array1<f64>) {
        let (model, beta, cfg) = solve(theta);
        let residuals = model.offset_channel_residuals(&beta).expect("residuals");
        let g = baseline_chain_rule_gradient(
            age_entry.view(),
            age_exit.view(),
            age_exit.view(),
            &cfg,
            &residuals,
        )
        .expect("gradient")
        .expect("gompertz has θ");
        // The gradient's operand magnitudes, per coordinate.
        let mut magnitude = Array1::<f64>::zeros(theta.len());
        for i in 0..n {
            let (exit, _) = baseline_offset_theta_jets(age_exit[i], &cfg).expect("jets");
            for k in 0..theta.len() {
                magnitude[k] += (residuals.exit[i] * exit[k].0).abs()
                    + (residuals.derivative[i] * exit[k].1).abs();
                if residuals.entry[i] != 0.0 {
                    let (entry, _) =
                        baseline_offset_theta_jets(age_entry[i], &cfg).expect("jets");
                    magnitude[k] += (residuals.entry[i] * entry[k].0).abs();
                }
            }
        }
        (g, magnitude)
    };
    let theta = ndarray::array![0.3_f64.ln(), 0.4];
    let (model, beta, cfg) = solve(&theta);
    let hessian = model
        .baseline_profile_theta_hessian(&beta, None, |age| baseline_offset_theta_jets(age, &cfg))
        .expect("profile Hessian");
    let step = 1e-4;
    let difference = |k: usize, h: f64| {
        let mut up = theta.clone();
        up[k] += h;
        let mut down = theta.clone();
        down[k] -= h;
        let ((g_up, m_up), (g_down, m_down)) = (gradient(&up), gradient(&down));
        ((&g_up - &g_down) / (2.0 * h), (&m_up + &m_down) / (2.0 * h))
    };
    let growth = gam_linalg::roundoff::accumulation_growth(n + beta.len());
    for k in 0..theta.len() {
        let (near, magnitude) = difference(k, step);
        let (far, _) = difference(k, 2.0 * step);
        for l in 0..theta.len() {
            let band = (far[l] - near[l]).abs() + growth * magnitude[l];
            eprintln!(
                "[3201-SURV-HESS] ({l},{k}) analytic={:.12e} difference={:.12e} band={band:.3e}",
                hessian[[l, k]],
                near[l]
            );
            assert!(
                (hessian[[l, k]] - near[l]).abs() <= band,
                "profile θ-Hessian entry ({l},{k}): analytic {} vs central difference {} \
                 (at 2h: {}), band {band:e}",
                hessian[[l, k]],
                near[l],
                far[l]
            );
        }
    }
}

#[test]
fn derivative_offset_must_clear_nonstructural_monotonicity_threshold() {
    let age_entry = array![1.0_f64];
    let age_exit = array![2.0_f64];
    let event_target = array![1u8];
    let sampleweight = array![1.0];
    let x_entry = array![[1.0, 0.0]];
    let x_exit = array![[1.0, 0.0]];
    let x_derivative = array![[0.0, 0.0]];
    let penalties = PenaltyBlocks::new(Vec::new());
    let eta_entry_offset = array![0.0];
    let eta_exit_offset = array![0.0];
    let derivative_offset_below_guard = array![-2.0];
    let derivative_offset_above_guard = array![2.0];
    let offsets_below_guard = SurvivalBaselineOffsets {
        eta_entry: eta_entry_offset.view(),
        eta_exit: eta_exit_offset.view(),
        derivative_exit: derivative_offset_below_guard.view(),
    };
    let offsets_above_guard = SurvivalBaselineOffsets {
        eta_entry: eta_entry_offset.view(),
        eta_exit: eta_exit_offset.view(),
        derivative_exit: derivative_offset_above_guard.view(),
    };

    let model_below_guard = WorkingModelSurvival::from_time_and_covariates(
        survival_inputs(
            &age_entry,
            &age_exit,
            &event_target,
            &sampleweight,
            &x_entry,
            &x_exit,
            &x_derivative,
        ),
        offsets_below_guard,
        penalties.clone(),
    )
    .expect("construct model with derivative offset below guard");
    let err = model_below_guard
        .update_state(&array![0.0, 0.0])
        .expect_err("derivative offset below guard should be rejected");
    let err_text = err.to_string();
    assert!(
        err_text.contains("monotonicity violated at row 0: d_eta/dt=-2.000e0"),
        "expected derivative guard rejection to report the offset-driven derivative: {err_text}"
    );

    let model_above_guard = WorkingModelSurvival::from_time_and_covariates(
        survival_inputs(
            &age_entry,
            &age_exit,
            &event_target,
            &sampleweight,
            &x_entry,
            &x_exit,
            &x_derivative,
        ),
        offsets_above_guard,
        penalties,
    )
    .expect("construct model with derivative offset above guard");
    let state = model_above_guard
        .update_state(&array![0.0, 0.0])
        .expect("derivative offset above guard should remain feasible");
    assert!(state.deviance.is_finite());
}

#[test]
fn structural_monotonicity_rejects_negative_derivative_offsets() {
    let age_entry = array![1.0_f64];
    let age_exit = array![2.0_f64];
    let event_target = array![1u8];
    let sampleweight = array![1.0];
    let x_entry = array![[0.0]];
    let x_exit = array![[0.2]];
    let x_derivative = array![[1.0]];
    let eta_entry = array![0.0];
    let eta_exit = array![0.0];
    let derivative_exit = array![-1e-3];
    let offsets = SurvivalBaselineOffsets {
        eta_entry: eta_entry.view(),
        eta_exit: eta_exit.view(),
        derivative_exit: derivative_exit.view(),
    };

    let mut model = WorkingModelSurvival::from_time_and_covariates(
        survival_inputs(
            &age_entry,
            &age_exit,
            &event_target,
            &sampleweight,
            &x_entry,
            &x_exit,
            &x_derivative,
        ),
        offsets,
        PenaltyBlocks::new(Vec::new()),
    )
    .expect("construct structural survival model");
    let err = model
        .set_structural_monotonicity(1)
        .expect_err("negative derivative offsets must be rejected");
    assert!(
        err.to_string()
            .contains("structural monotonicity requires nonnegative derivative offsets"),
        "unexpected error: {err}"
    );
}

/// The predictor rounding bands are `γ_{p+1}·magnitude`, the Higham bound of a
/// length-`p` dot product plus its offset. They used to multiply `γ_{p+1}` by `u`
/// a second time, so every band was `~u²·magnitude` and each monotonicity and
/// increment guard compared against zero.
#[test]
fn predictor_bands_are_the_accumulation_growth_of_the_predictor_magnitude() {
    // p = 2 columns, row magnitudes exact in binary:
    //   exit  |3·10| + |−4·5| + |7|  = 57
    //   entry |1·10| + |2·5|  + |−2| = 22
    //   deriv |1·10| + |0·5|  + |50| = 60
    let age_entry = array![1.0_f64];
    let age_exit = array![2.0_f64];
    let event_target = array![1u8];
    let sampleweight = array![1.0];
    let x_entry = array![[1.0, 2.0]];
    let x_exit = array![[3.0, -4.0]];
    let x_derivative = array![[1.0, 0.0]];
    let eta_entry = array![-2.0];
    let eta_exit = array![7.0];
    let derivative_exit = array![50.0];
    let offsets = SurvivalBaselineOffsets {
        eta_entry: eta_entry.view(),
        eta_exit: eta_exit.view(),
        derivative_exit: derivative_exit.view(),
    };
    let mut model = WorkingModelSurvival::from_time_and_covariates(
        survival_inputs(
            &age_entry,
            &age_exit,
            &event_target,
            &sampleweight,
            &x_entry,
            &x_exit,
            &x_derivative,
        ),
        offsets,
        PenaltyBlocks::new(Vec::new()),
    )
    .expect("construct structural survival model");
    model
        .set_structural_monotonicity(1)
        .expect("nonnegative derivative design and offsets");
    let beta = array![10.0, 5.0];
    let growth = gam_linalg::roundoff::accumulation_growth(3);
    let PredictorBands {
        exit,
        entry,
        derivative,
    } = model.predictor_bands(&beta);
    for (label, band, magnitude) in [
        ("exit", exit[0], 57.0),
        ("entry", entry[0], 22.0),
        ("derivative", derivative[0], 60.0),
    ] {
        assert!(
            band >= growth * magnitude && band <= 2.0 * growth * magnitude,
            "{label} band {band:.3e} must be γ_3·magnitude = {:.3e}",
            growth * magnitude
        );
    }
    // A structural derivative negative by half the DERIVED band `γ_3·60` is
    // rounding, so the guard resolves it as a flat baseline. The probe value comes
    // from the formula, never from the band under test: a band that is too small
    // would shrink the probe with it and pass.
    let derived_band = growth * 60.0;
    assert_eq!(
        model.stabilized_structural_derivative(-0.5 * derived_band, derivative[0]),
        Some((derivative[0], 0.0)),
        "a derivative inside its band must resolve flat"
    );
    assert_eq!(
        model.stabilized_structural_derivative(-2.0 * derived_band, derivative[0]),
        None,
        "a derivative beyond its band must still be refused"
    );
}

/// The sampler's posterior evaluation is the fit's: the value and gradient
/// `update_state` reports, with and without a block of covariates, with
/// delayed entry, case weights, offsets and penalties all in force.
#[test]
fn log_posterior_and_gradient_is_the_working_state_objective() {
    let n = 23;
    let age_entry = Array1::from_shape_fn(n, |i| if i % 3 == 0 { 0.0 } else { 0.2 + 0.01 * i as f64 });
    let age_exit = Array1::from_shape_fn(n, |i| 0.8 + 0.11 * i as f64);
    let event_target = Array1::from_shape_fn(n, |i| u8::from(i % 2 == 0));
    let sampleweight = Array1::from_shape_fn(n, |i| if i == 4 { 0.0 } else { 0.5 + 0.1 * i as f64 });
    let time = |t: f64| [(1.0 + t).ln(), t * t / 10.0];
    let time_entry = Array2::from_shape_fn((n, 2), |(i, j)| time(age_entry[i])[j]);
    let time_exit = Array2::from_shape_fn((n, 2), |(i, j)| time(age_exit[i])[j]);
    let time_derivative = Array2::from_shape_fn((n, 2), |(i, j)| {
        [1.0 / (1.0 + age_exit[i]), age_exit[i] / 5.0][j]
    });
    let covariates = Array2::from_shape_fn((n, 11), |(i, j)| ((i * (j + 2)) as f64).sin());
    let offset_entry = Array1::from_shape_fn(n, |i| -0.3 + 0.02 * i as f64);
    let offset_exit = Array1::from_shape_fn(n, |i| -0.1 + 0.02 * i as f64);
    let offset_derivative = Array1::from_elem(n, 0.05);
    let penalties = || {
        PenaltyBlocks::new(vec![
            PenaltyBlock {
                matrix: array![[2.0, -1.0], [-1.0, 1.0]],
                lambda: 0.7,
                range: 0..2,
                nullspace_dim: 0,
            },
            PenaltyBlock {
                matrix: Array2::eye(11),
                lambda: 1.3,
                range: 2..13,
                nullspace_dim: 0,
            },
        ])
    };
    let offsets = || SurvivalBaselineOffsets {
        eta_entry: offset_entry.view(),
        eta_exit: offset_exit.view(),
        derivative_exit: offset_derivative.view(),
    };
    let stack = |time: &Array2<f64>, covariates: &Array2<f64>| {
        ndarray::concatenate(Axis(1), &[time.view(), covariates.view()]).expect("stack")
    };
    let x_entry = stack(&time_entry, &covariates);
    let x_exit = stack(&time_exit, &covariates);
    let x_derivative = stack(&time_derivative, &Array2::zeros((n, 11)));
    let one_block = WorkingModelSurvival::from_time_and_covariates(
        survival_inputs(
            &age_entry,
            &age_exit,
            &event_target,
            &sampleweight,
            &x_entry,
            &x_exit,
            &x_derivative,
        ),
        offsets(),
        penalties(),
    )
    .expect("time columns alone");
    let two_blocks = WorkingModelSurvival::from_time_and_covariates(
        SurvivalTimeCovarInputs {
            age_entry: age_entry.view(),
            age_exit: age_exit.view(),
            event_target: event_target.view(),
            sampleweight: sampleweight.view(),
            time_entry,
            time_exit,
            time_derivative,
            covariates: Arc::new(covariates),
        },
        offsets(),
        penalties(),
    )
    .expect("time columns and covariates");
    let beta = Array1::from_shape_fn(13, |j| if j < 2 { 0.4 + j as f64 } else { 0.1 * (j as f64).cos() });
    for model in [&one_block, &two_blocks] {
        let state = model.update_state(&beta).expect("working state");
        let mut workspace = model.posterior_workspace();
        let mut gradient = Array1::<f64>::zeros(13);
        // A second evaluation in the same buffers must not see the first.
        for _ in 0..2 {
            let value = model
                .log_posterior_and_gradient(&beta, &mut workspace, &mut gradient)
                .expect("log posterior");
            let expected = state.log_likelihood - 0.5 * state.penalty_term;
            assert!((value - expected).abs() <= 1e-12 * expected.abs().max(1.0));
            for (actual, negated) in gradient.iter().zip(&state.gradient) {
                assert!((actual + negated).abs() <= 1e-11 * negated.abs().max(1.0));
            }
        }
        let mut decreasing = beta.clone();
        decreasing[1] = -5.0;
        assert!(
            model
                .log_posterior_and_gradient(&decreasing, &mut workspace, &mut gradient)
                .is_err(),
            "a decreasing cumulative hazard has no posterior density"
        );
    }
}

/// gam#3451: at an interior optimum of an unpenalised survival fit the score
/// cancels to rounding, so a scale built from that score reads the certificate
/// as about 1 on a fully converged fit. The scale is the norm of the operands
/// the score is a difference of; the event operand's intercept entry alone is
/// the weighted event count, so the scale can never fall below it.
#[test]
fn unpenalised_survival_optimum_certifies_on_the_score_operands_3451() {
    let age_entry = Array1::<f64>::zeros(10);
    let age_exit = array![0.3_f64, 0.5, 0.7, 0.9, 1.1, 1.3, 1.6, 1.9, 2.2, 2.5];
    let event_target = array![1u8, 1, 0, 1, 0, 1, 1, 0, 1, 1];
    let sampleweight = Array1::<f64>::ones(10);
    let rows = age_exit.len();
    let mut x_exit = Array2::<f64>::zeros((rows, 2));
    let mut x_derivative = Array2::<f64>::zeros((rows, 2));
    for i in 0..rows {
        x_exit[[i, 0]] = 1.0;
        x_exit[[i, 1]] = age_exit[i].ln();
        x_derivative[[i, 1]] = 1.0 / age_exit[i];
    }
    // No delayed entry: the entry rows are left at zero.
    let x_entry = Array2::<f64>::zeros((rows, 2));
    let level = Array1::<f64>::zeros(rows);
    let model = WorkingModelSurvival::from_time_and_covariates(
        survival_inputs(
            &age_entry,
            &age_exit,
            &event_target,
            &sampleweight,
            &x_entry,
            &x_exit,
            &x_derivative,
        ),
        SurvivalBaselineOffsets {
            eta_entry: level.view(),
            eta_exit: level.view(),
            derivative_exit: level.view(),
        },
        PenaltyBlocks::new(Vec::new()),
    )
    .expect("model build");

    // Damped Newton on the (unpenalised) Weibull likelihood to its optimum.
    let mut beta = array![0.0_f64, 1.0];
    for _ in 0..100 {
        let state = model.update_state(&beta).expect("state");
        let h = state.hessian.to_dense();
        let g = &state.gradient;
        let det = h[[0, 0]] * h[[1, 1]] - h[[0, 1]] * h[[1, 0]];
        let step = array![
            (h[[1, 1]] * g[0] - h[[0, 1]] * g[1]) / det,
            (h[[0, 0]] * g[1] - h[[1, 0]] * g[0]) / det,
        ];
        let mut t = 1.0_f64;
        loop {
            let trial = &beta - &(t * &step);
            match model.update_state(&trial) {
                Ok(next) if next.deviance <= state.deviance => {
                    beta = trial;
                    break;
                }
                _ if t < f64::EPSILON => break,
                _ => t *= 0.5,
            }
        }
    }

    let state = model.update_state(&beta).expect("state at the optimum");
    let g_norm = state.gradient.dot(&state.gradient).sqrt();
    let weighted_events: f64 = event_target
        .iter()
        .zip(sampleweight.iter())
        .map(|(&d, &w)| f64::from(d) * w)
        .sum();
    assert!(
        state.gradient_natural_scale >= weighted_events,
        "the stationarity scale {:.3e} fell below the weighted event count {weighted_events}: \
         it is built from the cancelled score, not from its operands",
        state.gradient_natural_scale
    );
    assert!(
        state.certifies_kkt(g_norm, 1e-12),
        "a converged unpenalised survival fit must certify: |g|={g_norm:.3e}, \
         scale={:.3e}",
        state.gradient_natural_scale
    );
}
