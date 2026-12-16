use super::*;
use ndarray::array;

#[test]
fn eigen_cache_refuses_the_design_with_a_negated_column() {
    // Negating column j of X maps XᵀWX to D·XᵀWX·D bit-exactly (D = diag
    // with -1 at j): every off-diagonal entry of row and column j flips its
    // sign bit, an even count. The fit reads coefficients through the
    // cache's basis, so a cache built for X must be refused for X·D; the
    // identity guarding that must separate the two Grams.
    let x = array![
        [1.0, 0.3, -0.2],
        [1.0, 1.1, 0.5],
        [1.0, -0.7, 1.3],
        [1.0, 2.0, -0.4],
        [1.0, 0.4, 0.9],
        [1.0, -1.5, -1.1],
    ];
    let y = array![[0.2], [1.4], [-0.3], [2.2], [0.9], [-1.0]];
    let penalty = array![[0.0, 0.0, 0.0], [0.0, 1.0, 0.3], [0.0, 0.3, 1.0]];
    let cache = build_gaussian_reml_eigen_cache_with_nullspace_dim(
        x.view(),
        penalty.view(),
        None,
        None,
    )
    .expect("the design is full rank");
    gaussian_reml_multi_closed_form_with_cache(
        x.view(),
        y.view(),
        penalty.view(),
        None,
        None,
        Some(&cache),
    )
    .expect("the cache's own design is accepted");

    let mut negated = x.clone();
    negated.column_mut(1).mapv_inplace(|value| -value);
    let xtwx = negated.t().dot(&negated);
    let mut conjugate = x.t().dot(&x);
    conjugate.row_mut(1).mapv_inplace(|value| -value);
    conjugate.column_mut(1).mapv_inplace(|value| -value);
    assert_eq!(
        xtwx.mapv(f64::to_bits),
        conjugate.mapv(f64::to_bits),
        "the negated design's Gram is the sign conjugate"
    );
    assert_ne!(
        array2_bits_fingerprint(&xtwx),
        array2_bits_fingerprint(&x.t().dot(&x))
    );
    let error = gaussian_reml_multi_closed_form_with_cache(
        negated.view(),
        y.view(),
        penalty.view(),
        None,
        None,
        Some(&cache),
    )
    .expect_err("a cache built for X must not serve X·D");
    assert!(error.to_string().contains("X'WX mismatch"), "{error}");
}

#[test]
fn block_profile_large_penalties_preserve_the_data_nullspace_fit() {
    let n = 24;
    let design = Array2::from_shape_fn((n, 4), |(row, column)| {
        let t = -1.0 + 2.0 * row as f64 / (n - 1) as f64;
        t.powi(column as i32)
    });
    let y = Array1::from_shape_fn(n, |row| {
        let t = design[[row, 1]];
        0.7 - 0.4 * t + 0.3 * t * t + 0.05 * (9.0 * t).sin()
    });
    let weights = Array1::ones(n);
    let penalty = array![[1.0, -1.0], [-1.0, 1.0]];
    let domain = GaussianRemlBlocksDomain::from_blockwise_penalties(
        4,
        &[
            BlockwisePenalty::new(0..2, penalty.clone()),
            BlockwisePenalty::new(2..4, penalty),
        ],
    )
    .unwrap();
    let (penalty_basis, penalty_spectrum) = domain.penalty_eigenbasis().unwrap();
    let rotated = design.dot(&penalty_basis);
    let profile = GaussianRemlBlocksProfile {
        domain,
        design: design.clone(),
        weights: weights.clone(),
        y: y.clone(),
        xtwx: rotated.t().dot(&rotated),
        xtwy: rotated.t().dot(&y),
        nu: (n - 2) as f64,
        observation_measure: gaussian_reml_observation_measure(weights.view(), 1),
        penalty_basis,
        penalty_spectrum,
    };
    let limiting_design = Array2::from_shape_fn((n, 2), |(row, column)| {
        design[[row, 2 * column]] + design[[row, 2 * column + 1]]
    });
    let limiting_beta = limiting_design
        .t()
        .dot(&limiting_design)
        .cholesky(Side::Lower)
        .unwrap()
        .solvevec(&limiting_design.t().dot(&y));
    let expected = limiting_design.dot(&limiting_beta);
    let high = profile.evaluate(array![30.0, 30.0].view()).unwrap();
    assert!(
        (&high.fitted - &expected)
            .iter()
            .all(|value| value.abs() < 1e-10)
    );
    assert!(high.gradient.iter().all(|value| value.abs() < 1e-10));
    assert!(high.edf.iter().all(|value| (*value - 1.0).abs() < 1e-10));
    let rho = array![0.2, -0.4];
    let center = profile.evaluate(rho.view()).unwrap();
    for axis in 0..2 {
        let mut below = rho.clone();
        let mut above = rho.clone();
        below[axis] -= 1e-4;
        above[axis] += 1e-4;
        let below = profile.evaluate(below.view()).unwrap();
        let above = profile.evaluate(above.view()).unwrap();
        assert!((center.gradient[axis] - (above.cost - below.cost) / 2e-4).abs() < 1e-7);
        for other in 0..2 {
            assert!(
                (center.hessian[[other, axis]]
                    - (above.gradient[other] - below.gradient[other]) / 2e-4)
                    .abs()
                    < 1e-7
            );
        }
    }
}

/// #2694 / #2703 — a ZERO-WIDTH enclosure must SIGN an order-one `V′`.
///
/// `enumerate_and_select_rho_with_controls` anchors its mean-value tightening
/// on `enclose(x, x)` and states, at the `lower_point` / `upper_point`
/// bindings, that such a point enclosure "has no cell-width looseness at all,
/// only the roundoff budget". Both witnesses measured that false: at ZERO
/// cell width the enclosure of a `V′` whose exact value was `-4.0` came back
/// `[-4.0, +18.0]`.
///
/// Cause. `dp = max(ywy − Σc², 0) + Σc²·u` (see `dispersion_residual_parts`).
/// On a design that reproduces its response exactly the subtraction cancels;
/// the enclosure used to BRACKET `r0` over the digits that cancellation
/// destroyed, so its lower bound clamped to `0`, `dp_lo` collapsed onto
/// `Σc²·u` — the ratio NUMERATOR's own scale — and `num_hi / dp_lo` read
/// `1.0` regardless of the data, putting `V′`'s upper bound at
/// `g1 + half_nu`. `r0` is ρ-INDEPENDENT, so that width survived every
/// bisection and was present at zero width: a formula defect, not a
/// tightening one, which is why no amount of subdivision removed it and why
/// the repair is to carry `r0` as the point the evaluator already uses.
///
/// Two fixtures, bounding the regime from BOTH sides:
///
/// * CONTROL — a perfect fit whose cancellation is EXACT (small integer
///   design, response exactly in the column span). `r0` is then `[0, 0]`:
///   zero WIDTH, `dp_hi` collapses together with `dp_lo`, and the enclosure
///   stays sharp. This side is measured green on #2703 and must keep passing;
///   if it ever fails, the gate is broken rather than the code.
/// * WITNESS — the #2694 harvest regime rebuilt without gam-sae: a CONSTANT
///   response, lying in the span of the basis AND in the null space of the
///   penalty, on an irrational (periodic-harmonic) basis so the cancellation
///   is INEXACT. This is the side the defect fired on; it is green since the
///   `r0`-as-a-point repair in `reml_deriv_enclosure_profile`.
///
/// What the sharpness clause asserts carries no invented constant: an
/// enclosure whose WIDTH exceeds the magnitude of the value it encloses
/// cannot sign that value, and `dv.lo > 0 || dv.hi < 0` is precisely what the
/// branch-and-bound prunes on. `ORDER_ONE_DERIVATIVE` selects WHICH ρ the
/// property is asserted at — near a genuine stationary point straddling zero
/// is the correct answer — it is not a looseness allowance.
///
/// NOT asserted: `r0_hi > 0` numerically. `r0_lo` / `r0_hi` are locals of
/// `reml_deriv_enclosure_profile`, and recomputing them here would make the
/// gate a copy of the rule it guards. The regime is pinned instead by the
/// perfect fit itself — reported through the evaluator's own
/// `dispersion_residual_parts` — together with the exact-cancellation CONTROL
/// carried as the other side of the cliff. A fixture that drifts to a
/// non-interpolating design trips the regime clause rather than going green.
#[test]
fn point_enclosure_must_sign_an_order_one_derivative_2694_2703() {
    // The smallest `|V′|` at which the gate demands a SIGN. It selects which
    // ρ the sharpness property is asserted at — near a genuine stationary
    // point an enclosure straddling zero is the correct answer — and it is
    // not a looseness allowance: the property itself compares the enclosure's
    // width against `|V′|` and carries no constant. Sits well above the
    // roundoff floor and well below every `|V′|` either fixture produces
    // (CONTROL ≈ 0.5, WITNESS ≈ 1.0).
    const ORDER_ONE_DERIVATIVE: f64 = 0.25;

    fn point_check(
        tag: &str,
        prepared: &GaussianRemlPrepared,
        rho: f64,
        failures: &mut Vec<String>,
    ) -> bool {
        let exact = prepared.evaluate(rho);
        let (dv, _) = reml_deriv_enclosure(
            &prepared.cache,
            prepared.unpenalized_residual.view(),
            prepared.projected_rhs_squared.view(),
            prepared.n_effective,
            prepared.n_outputs,
            rho,
            rho,
        );
        // Soundness first: a bound that does not contain the value it bounds
        // is a different defect and would make the sharpness reading
        // meaningless.
        if !(dv.lo <= exact.grad && exact.grad <= dv.hi) {
            failures.push(format!(
                "{tag} rho={rho}: SOUNDNESS — the zero-width enclosure \
                 [{:.9e}, {:.9e}] does not contain the evaluator's own \
                 V'={:.9e}",
                dv.lo, dv.hi, exact.grad
            ));
            return false;
        }
        if exact.grad.abs() < ORDER_ONE_DERIVATIVE {
            return false;
        }
        if dv.hi - dv.lo > exact.grad.abs() {
            failures.push(format!(
                "{tag} rho={rho}: SHARPNESS — V'={:.9e} but the ZERO-WIDTH \
                 enclosure is [{:.9e}, {:.9e}], width {:.9e}. A width larger \
                 than the value it encloses cannot sign that value, so no \
                 cell containing this point can ever satisfy the \
                 branch-and-bound's `dv.lo > 0 || dv.hi < 0` prune test, at \
                 any subdivision depth.",
                exact.grad,
                dv.lo,
                dv.hi,
                dv.hi - dv.lo
            ));
        }
        true
    }

    let mut failures: Vec<String> = Vec::new();

    // ---- CONTROL: a perfect fit whose cancellation is EXACT -------------
    // `y` is exactly `x · [1, 2]` in integers, so `ywy` and `Σc²` agree to
    // the bit, `r0 = [0, 0]` has zero WIDTH, and the enclosure is tight.
    // This is the neighbouring regime in which the defect provably cannot
    // appear, and it is what makes a green on the witness meaningful.
    let control_x = array![[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0]];
    let control_y = array![[1.0], [3.0], [5.0], [7.0], [9.0]];
    let control_penalty = array![[0.0, 0.0], [0.0, 1.0]];
    let control = prepare_gaussian_reml(
        control_x.view(),
        control_y.view(),
        control_penalty.view(),
        None,
        None,
        None,
    )
    .expect("the control design is finite and full rank");
    let mut control_asserted = 0usize;
    let (control_lower, _) = control.cache.resolvability_rho_domain();
    for rho in [control_lower, -10.0, 0.0, 10.0] {
        if point_check("CONTROL", &control, rho, &mut failures) {
            control_asserted += 1;
        }
    }
    if control_asserted == 0 {
        failures.push(
            "CONTROL: no rho carried an order-one V', so the sharpness \
             property was never asserted on the passing side — the gate's \
             instrument did not engage"
                .to_string(),
        );
    }

    // ---- WITNESS: the #2694 harvest regime ------------------------------
    // A constant response on a periodic-harmonic basis. The constant is the
    // basis's own first column (so the fit is exact) AND spans the penalty's
    // null space (so no penalized direction carries any mass). The basis
    // values are irrational, so `Σc²` reaches `ywy` through a different
    // rounding path than the direct `ywy` sum and the cancellation is
    // INEXACT — which is the part a small integer design cannot produce.
    let n = 12usize;
    let witness_x = Array2::<f64>::from_shape_fn((n, 3), |(row, col)| {
        let t = 2.0 * std::f64::consts::PI * (row as f64) / (n as f64);
        match col {
            0 => 1.0,
            1 => t.sin(),
            _ => t.cos(),
        }
    });
    let witness_y = Array2::<f64>::from_elem((n, 1), 0.7);
    let witness_penalty = array![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let witness = prepare_gaussian_reml(
        witness_x.view(),
        witness_y.view(),
        witness_penalty.view(),
        None,
        None,
        None,
    )
    .expect("the witness design is finite and full rank");

    // Regime clause. The necessary condition is the PERFECT FIT: the
    // rho-dependent part of the deviance must be vanishing relative to
    // `ywy`, which is what drives `ywy − Σc²` into cancellation. Reported
    // through the evaluator's own decomposition rather than recomputed.
    let DispersionResidualParts {
        unpenalized_residual,
        penalized_residual,
        ..
    } = dispersion_residual_parts(
        &witness.cache,
        witness.unpenalized_residual.view(),
        witness.projected_rhs_squared.view(),
        0,
        witness.cache.resolvability_rho_domain().0,
    );
    let ywy = witness.ywy[0];
    if !(penalized_residual >= 0.0 && penalized_residual < 1.0e-25 * ywy) {
        failures.push(format!(
            "WITNESS regime: the rho-dependent deviance at the domain floor is \
             {penalized_residual:.9e} against ywy={ywy:.9e}; this design does \
             not interpolate its response, so `ywy − Σc²` never cancels and \
             the fixture has drifted OUT of the regime under test — a pass \
             below would mean nothing"
        ));
    }
    let mut witness_asserted = 0usize;
    for rho in [witness.cache.resolvability_rho_domain().0, -25.0, -20.0] {
        if point_check("WITNESS", &witness, rho, &mut failures) {
            witness_asserted += 1;
        }
    }
    if witness_asserted == 0 {
        failures.push(
            "WITNESS: no rho carried an order-one V', so the sharpness \
             property was never asserted on the failing side — the gate's \
             instrument did not engage"
                .to_string(),
        );
    }

    // Engagement report. A green here is only meaningful if the sharpness
    // property was actually asserted, so the counts are printed rather than
    // left to be inferred from the absence of a panic.
    println!(
        "[2694-gate] CONTROL asserted at {control_asserted} rho, WITNESS \
         asserted at {witness_asserted} rho, failed clauses {}, witness \
         ywy={ywy:.9e} unpenalized_residual={unpenalized_residual:.9e} \
         penalized_residual={penalized_residual:.9e}",
        failures.len()
    );

    assert!(
        failures.is_empty(),
        "#2703/#2694 REGRESSION — the profiled-REML derivative enclosure has \
         lost its sharpness on an exactly-interpolating design.\n\
         This gate was red when it landed and went green with the repair in \
         `reml_deriv_enclosure_profile`: `r0` is ρ-INDEPENDENT, so it enters \
         the enclosure as the single value the evaluator uses, not as a \
         bracket over the digits its cancellation destroyed. Bracketing it \
         put `dp_lo` on the ratio numerator's own scale, pinned \
         `num_hi/dp_lo` at `1.0` whatever the data, and gave a ZERO-WIDTH \
         enclosure of width `half_nu`. If you are seeing this, check that \
         change first.\n\
         witness ywy={ywy:.9e} unpenalized_residual={unpenalized_residual:.9e} \
         penalized_residual={penalized_residual:.9e}\n{}",
        failures.join("\n")
    );
}

/// #2703 — the ρ enumerator must RESOLVE an objective that is flat toward the
/// small-λ box endpoint, and must still REFUSE structure it genuinely cannot
/// resolve at its own resolution.
///
/// The six `gam-sae inference::` failures this issue was filed on all carried
/// ONE byte-identical refusal — "stationary structure remained non-monotone on
/// `[-30, -29.999999999972715]` … deepest bisection 41" — and `60/2^41` is
/// exactly that interval's width, so the search descended a SINGLE branch to
/// the resolution floor at the lower rail: at every level the right half was
/// pruned and the left half could not be.
///
/// The cause was not a missing corner case in the enumerator. It was an
/// enclosure that could not tighten. `r0 = ywy − Σc²` was BRACKETED over the
/// digits its cancellation destroys; `r0` is ρ-INDEPENDENT, so that width
/// survived every bisection — it was present at ZERO cell width — `dp_lo`
/// collapsed onto the ratio numerator's own scale, `num_hi/dp_lo` read `1.0`
/// whatever the data, and `V′`'s enclosure came out `half_nu` wide. An
/// enclosure wider than the value it encloses can never satisfy
/// `dv.lo > 0 || dv.hi < 0`, at any depth, so nothing could prune and the
/// walk to the floor was structurally forced. The repair carries `r0` as the
/// point the evaluator itself uses (see the comment at `r0` in
/// `reml_deriv_enclosure_profile`).
///
/// The gate beside this one pins the enclosure's sharpness directly. This one
/// pins the CONSEQUENCE, at the enumerator, because that is where #2703 was
/// observed and where a future regression would surface:
///
/// * WITNESS — an interpolating design in the same regime as the six fixtures:
///   a constant response lying in the span of the basis AND in the null space
///   of the penalty, on an irrational (periodic-harmonic) basis so the
///   cancellation is INEXACT rather than bit-exact. The full production
///   branch-and-bound must return a SELECTION on it rather than the
///   unresolvable-structure refusal. A regime clause asserts the design still
///   interpolates, so a fixture that drifts out of the regime fails loudly
///   instead of going silently green. Measured: it selects the domain ceiling,
///   a RAIL answer — reached rather than refused, which is the whole verdict
///   #2703 was denied. The clause does not assert WHICH rail: the search
///   certifies no interior stationary point, not a direction.
/// * POSITIVE CONTROL — the refusal must survive. A guard that can no longer
///   fire is the defect one level up, and the enclosure repair is only safe
///   because it changes the enclosure's TIGHTNESS and not when the enumerator
///   returns `Ok`. An objective whose stationary points are spaced BELOW the
///   search's own bracket resolution genuinely cannot be enumerated at that
///   resolution, and must still be refused with that verdict.
/// * NEGATIVE CONTROL — the same synthetic family with the oscillation removed
///   is smooth and unimodal, and must be ACCEPTED at its analytic root. Without
///   it, a harness that refused everything would read as a passing positive
///   control.
///
/// Nothing here is a wall-clock budget or an invented tolerance: the positive
/// control's frequency is derived from `RHO_BRACKET_RESOLUTION` — the search's
/// own certified resolution — its amplitude from that frequency, and the
/// negative control's admissible offset from the search's own bracket-width
/// acceptance rule.
/// The interval the synthetic profiles below are defined on. These
/// fixtures are closures in ρ with no penalty spectrum behind them, so
/// there is no derived domain to read; the interval is the fixture's own.
const SYNTHETIC_PROFILE_DOMAIN: (f64, f64) = (-30.0, 30.0);

/// The production controls on a fixture's own derived domain.
fn production_controls(cache: &GaussianRemlEigenCache) -> ProfileSearchControls {
    let (lower, upper) = cache.resolvability_rho_domain();
    ProfileSearchControls::for_domain(lower, upper)
}

#[test]
fn rho_enumeration_resolves_the_small_lambda_rail_and_still_refuses_unresolvable_structure_2703()
 {
    let mut failures: Vec<String> = Vec::new();

    // ---- WITNESS: the #2703 interpolating regime, at the ENUMERATOR ------
    let n = 12usize;
    let witness_x = Array2::<f64>::from_shape_fn((n, 3), |(row, col)| {
        let t = 2.0 * std::f64::consts::PI * (row as f64) / (n as f64);
        match col {
            0 => 1.0,
            1 => t.sin(),
            _ => t.cos(),
        }
    });
    let witness_y = Array2::<f64>::from_elem((n, 1), 0.7);
    let witness_penalty = array![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let witness = prepare_gaussian_reml(
        witness_x.view(),
        witness_y.view(),
        witness_penalty.view(),
        None,
        None,
        None,
    )
    .expect("the witness design is finite and full rank");

    // Regime clause, reported through the evaluator's own decomposition: the
    // ρ-dependent part of the deviance must be vanishing against `ywy`, which
    // is what drives `ywy − Σc²` into cancellation in the first place.
    let DispersionResidualParts {
        unpenalized_residual,
        penalized_residual,
        ..
    } = dispersion_residual_parts(
        &witness.cache,
        witness.unpenalized_residual.view(),
        witness.projected_rhs_squared.view(),
        0,
        witness.cache.resolvability_rho_domain().0,
    );
    let ywy = witness.ywy[0];
    if !(penalized_residual >= 0.0 && penalized_residual < 1.0e-25 * ywy) {
        failures.push(format!(
            "WITNESS regime: the rho-dependent deviance at the domain floor is \
             {penalized_residual:.9e} against ywy={ywy:.9e}; this design does not \
             interpolate its response, so `ywy − Σc²` never cancels and the \
             fixture has drifted OUT of the regime under test — a pass below \
             would mean nothing"
        ));
    }

    let witness_eval = |rho: f64| witness.evaluate(rho);
    let witness_enclose = |a: f64, b: f64| {
        reml_deriv_enclosure(
            &witness.cache,
            witness.unpenalized_residual.view(),
            witness.projected_rhs_squared.view(),
            witness.n_effective,
            witness.n_outputs,
            a,
            b,
        )
    };
    let mut witness_rho = f64::NAN;
    match enumerate_and_select_rho_with_controls(
        &witness_eval,
        &witness_enclose,
        None,
        production_controls(&witness.cache),
        None,
    ) {
        Ok(selection) => {
            witness_rho = selection.rho;
            let at_selected = witness_eval(selection.rho).cost;
            let (witness_lower, witness_upper) = witness.cache.resolvability_rho_domain();
            let at_lower = witness_eval(witness_lower).cost;
            let at_upper = witness_eval(witness_upper).cost;
            if !(selection.rho.is_finite()
                && selection.rho >= witness_lower
                && selection.rho <= witness_upper)
            {
                failures.push(format!(
                    "WITNESS: the selected rho={} is not inside the search window \
                     [{witness_lower}, {witness_upper}]",
                    selection.rho
                ));
            }
            if !(at_selected <= at_lower && at_selected <= at_upper) {
                failures.push(format!(
                    "WITNESS: the selection is not the best candidate the search \
                     saw — cost {at_selected:.9e} at rho={} against {at_lower:.9e} \
                     at the lower rail and {at_upper:.9e} at the upper rail",
                    selection.rho
                ));
            }
        }
        Err(error) => failures.push(format!(
            "WITNESS: the production branch-and-bound REFUSED an interpolating \
             design — this is the #2703 symptom itself: {error}"
        )),
    }

    // ---- the synthetic family shared by both controls -------------------
    // `V(ρ) = ½(ρ − CENTRE)² + amplitude·sin(wavenumber·ρ)` with SOUND
    // (superset) enclosures of `V′` and `V″` over any cell: `V′` is bounded by
    // its linear part over `[a, b]` widened by the oscillation's own swing
    // `|amplitude·wavenumber|`, and `V″` by `1 ± |amplitude·wavenumber²|`.
    // Passing the enumerator an objective directly is what lets the controls
    // state the STRUCTURE under test rather than hunt for a design that
    // happens to have it.
    const CENTRE: f64 = 0.5;
    let objective = |amplitude: f64, wavenumber: f64| {
        move |rho: f64| {
            let phase = wavenumber * rho;
            ObjectiveEval {
                cost: 0.5 * (rho - CENTRE) * (rho - CENTRE) + amplitude * phase.sin(),
                grad: (rho - CENTRE) + amplitude * wavenumber * phase.cos(),
                hess: 1.0 - amplitude * wavenumber * wavenumber * phase.sin(),
                edf: 0.0,
                // The synthetic objective is closed-form and exactly
                // representable, so its cost carries no accumulated
                // forward error to declare (#2729).
                cost_roundoff: 0.0,
                hess_roundoff: 0.0,
            }
        }
    };
    let enclosure = |amplitude: f64, wavenumber: f64| {
        move |a: f64, b: f64| {
            let grad_swing = (amplitude * wavenumber).abs();
            let hess_swing = (amplitude * wavenumber * wavenumber).abs();
            (
                Interval {
                    lo: (a - CENTRE) - grad_swing,
                    hi: (b - CENTRE) + grad_swing,
                },
                Interval {
                    lo: 1.0 - hess_swing,
                    hi: 1.0 + hess_swing,
                },
            )
        }
    };

    // ---- POSITIVE CONTROL: the refusal must still fire -------------------
    // One oscillation per QUARTER of the search's own bracket resolution, so
    // consecutive stationary points are closer together than the finest
    // bracket the search is permitted to certify — "unresolvable" stated in
    // the search's own units. The amplitude then follows from
    // `amplitude·wavenumber = 1`: an order-one swing in `V′`, so the cells
    // near `CENTRE` genuinely cannot be signed.
    let unresolvable_wavenumber = std::f64::consts::TAU / (0.25 * RHO_BRACKET_RESOLUTION);
    let unresolvable_amplitude = 1.0 / unresolvable_wavenumber;
    let mut positive_control_verdict = String::new();
    match enumerate_and_select_rho_with_controls(
        objective(unresolvable_amplitude, unresolvable_wavenumber),
        enclosure(unresolvable_amplitude, unresolvable_wavenumber),
        None,
        ProfileSearchControls::for_domain(
            SYNTHETIC_PROFILE_DOMAIN.0,
            SYNTHETIC_PROFILE_DOMAIN.1,
        ),
        None,
    ) {
        Ok(selection) => failures.push(format!(
            "POSITIVE CONTROL: the enumerator MINTED rho={} on an objective whose \
             stationary points are spaced below its own bracket resolution \
             ({RHO_BRACKET_RESOLUTION:e}). The unresolvable-structure refusal can \
             no longer fire, which is a worse defect than the one #2703 reported",
            selection.rho
        )),
        Err(error) => {
            positive_control_verdict = error.to_string();
            if !positive_control_verdict.contains("remained non-monotone") {
                failures.push(format!(
                    "POSITIVE CONTROL: refused, but not with the \
                     unresolvable-structure verdict: {positive_control_verdict}"
                ));
            }
        }
    }

    // ---- NEGATIVE CONTROL: the same harness must be able to accept -------
    let mut negative_control_rho = f64::NAN;
    match enumerate_and_select_rho_with_controls(
        objective(0.0, unresolvable_wavenumber),
        enclosure(0.0, unresolvable_wavenumber),
        None,
        ProfileSearchControls::for_domain(
            SYNTHETIC_PROFILE_DOMAIN.0,
            SYNTHETIC_PROFILE_DOMAIN.1,
        ),
        None,
    ) {
        Ok(selection) => {
            negative_control_rho = selection.rho;
            // The search's OWN acceptance rule: it stops when the bracket is
            // narrower than `resolution · (1 + max|endpoint|)` and returns a
            // point of that bracket, which also contains the analytic root.
            // The bracket's endpoints exceed the two points it contains by at
            // most its own width, hence the `+ RHO_BRACKET_RESOLUTION`.
            let scale = 1.0 + selection.rho.abs().max(CENTRE.abs()) + RHO_BRACKET_RESOLUTION;
            let admissible = RHO_BRACKET_RESOLUTION * scale;
            if (selection.rho - CENTRE).abs() > admissible {
                failures.push(format!(
                    "NEGATIVE CONTROL: selected rho={} against the analytic root \
                     {CENTRE}, off by {:e} which exceeds the search's own bracket \
                     acceptance {admissible:e}",
                    selection.rho,
                    (selection.rho - CENTRE).abs()
                ));
            }
        }
        Err(error) => failures.push(format!(
            "NEGATIVE CONTROL: the enumerator refused a smooth unimodal objective \
             with an interior root at {CENTRE}, so the positive control's refusal \
             above is attributable to the harness rather than to the structure: \
             {error}"
        )),
    }

    // Engagement report: a green is only readable if each arm actually reached
    // its verdict, so the verdicts are printed rather than inferred from the
    // absence of a panic.
    println!(
        "[2703-gate] WITNESS selected rho={witness_rho:.9e} \
         (ywy={ywy:.9e} unpenalized_residual={unpenalized_residual:.9e} \
         penalized_residual={penalized_residual:.9e}), \
         POSITIVE CONTROL refusal={:?}, NEGATIVE CONTROL rho={negative_control_rho:.9e}, \
         failed clauses {}",
        positive_control_verdict
            .split(':')
            .next_back()
            .unwrap_or("")
            .trim(),
        failures.len()
    );

    assert!(
        failures.is_empty(),
        "#2703 REGRESSION — the 1-D REML rho enumerator no longer resolves a \
         small-lambda-flat objective, or no longer refuses one it cannot \
         resolve.\n\
         The six `gam-sae inference::` failures this gate stands for were ONE \
         cause: `r0` entered the derivative enclosure as a BRACKET over the \
         digits its cancellation destroys, the width was rho-INDEPENDENT and so \
         survived every bisection, and no cell could ever be pruned. If the \
         WITNESS clause is red, check `reml_deriv_enclosure_profile`'s `r0` \
         first. If a CONTROL clause is red, the guard's ability to fire has \
         moved, which is the more serious direction.\n{}",
        failures.join("\n")
    );
}

#[test]
fn edf_does_not_double_count_penalty_nullspace() {
    let x = array![[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0],];
    let y = array![[0.0], [1.0], [1.8], [3.2], [4.1]];
    let penalty = array![[0.0, 0.0], [0.0, 1.0]];
    let result =
        gaussian_reml_multi_closed_form(x.view(), y.view(), penalty.view(), None, Some(0.0))
            .expect("small full-rank Gaussian REML fit");

    assert!(result.edf >= result.cache.nullity as f64);
    assert!(result.edf <= x.ncols() as f64 + 1.0e-10);
}

/// The variance beside one ridged column is the noise's, however far from zero the coefficient.
/// A search held above the ridge's optimum reports the ridge's energy as variance too.
#[test]
fn a_steep_ridged_column_leaves_the_variance_alone() {
    let n = 200;
    let x = Array2::from_shape_fn((n, 1), |(row, _)| (row as f64 + 0.5) / n as f64 - 0.5);
    let mut wrong = Vec::new();
    for slope in [0.0, 1e3, 1e5, 1e6] {
        let y = Array2::from_shape_fn((n, 2), |(row, column)| {
            let noise = 0.14 * ((row * row + column) as f64 * 3.88).sin();
            slope * x[[row, 0]] + noise
        });
        let ridge = Array2::<f64>::eye(1);
        let apart =
            gaussian_reml_multi_closed_form(x.view(), y.view(), ridge.view(), None, None);
        let shared = gaussian_reml_multi_shared_dispersion_closed_form(
            x.view(),
            y.view(),
            ridge.view(),
            None,
            None,
        );
        for (name, fit) in [("one variance each", apart), ("one variance", shared)] {
            let fit = fit.expect("a fit");
            println!("{name}, slope {slope:e}: variance {}", fit.sigma2);
            if fit.sigma2.iter().any(|&variance: &f64| (variance - 0.0098).abs() > 0.002) {
                wrong.push((name, slope, fit.sigma2));
            }
        }
    }
    assert!(wrong.is_empty(), "the noise has a variance of 0.0098: {wrong:?}");
}

/// A ridge on a column far from zero has its optimum below the edge that its degrees of freedom
/// give. A search held above it counts the ridge's energy as residual variance, and flattens
/// the smooth beside it.
#[test]
fn a_steep_ridged_column_leaves_the_smooth_beside_it_alone() {
    let (n, waves) = (200, 12);
    let at = |row: usize| (row as f64 + 0.5) / n as f64;
    let line = Array2::from_shape_fn((n, 1), |(row, _)| at(row * 73 % n) - 0.5);
    let smooth = Array2::from_shape_fn((n, waves), |(row, wave)| {
        (std::f64::consts::PI * (wave + 1) as f64 * at(row)).cos()
    });
    let truth = Array1::from_shape_fn(n, |row| smooth[[row, 2]] + 0.5 * smooth[[row, 4]]);
    let roughness = Array2::from_diag(&Array1::from_shape_fn(waves, |wave| {
        ((wave + 1) as f64).powi(4)
    }));
    let designs = [line, smooth];
    let penalties = [Array2::<f64>::eye(1), roughness];

    let joint = ndarray::concatenate(Axis(1), &[designs[0].view(), designs[1].view()])
        .expect("one row count");
    let mut embedded = [(); 2].map(|()| Array2::<f64>::zeros((waves + 1, waves + 1)));
    embedded[0][[0, 0]] = 1.0;
    embedded[1].slice_mut(s![1.., 1..]).assign(&penalties[1]);

    let mut errors = Vec::new();
    for slope in [0.0, 1e3, 1e5, 1e6] {
        let y = Array1::from_shape_fn(n, |row| {
            let noise = 0.14 * ((row * row) as f64 * 3.88).sin();
            slope * designs[0][[row, 0]] + truth[row] + noise
        });
        let blocks = gaussian_reml_fit_blocks_exact(&designs, &penalties, y.view(), None, None)
            .expect("the block solver");
        let shared = crate::gaussian_reml_multi_penalty::GaussianRemlMultiPenaltyProblem::new(
            joint.view(),
            y.view().insert_axis(Axis(1)),
            &embedded,
            0,
        )
        .and_then(|problem| problem.fit(None))
        .expect("the multi-penalty solver");
        for (name, coefficients) in
            [("blocks", &blocks.coefficients), ("multi-penalty", &shared.coefficients)]
        {
            let fitted: Array1<f64> = designs[1].dot(&coefficients.slice(s![1.., 0]));
            let missed: f64 = fitted.iter().zip(&truth).map(|(a, b)| (a - b) * (a - b)).sum();
            let error = (missed / n as f64).sqrt();
            println!("{name}, slope {slope:e}: error of the smooth {error:.4}");
            errors.push((name, slope, error));
        }
    }
    let wrong: Vec<_> = errors.iter().filter(|(.., error)| !(*error < 0.05)).collect();
    assert!(wrong.is_empty(), "the smooth is flattened: {wrong:?}");
}

/// #2830: assembling `X'X + exp(rho) S` in the user's coordinates loses
/// positive definiteness around rho=30 even when X is full rank and S is
/// PSD. A start on that wall must stay numerically feasible and converge.
///
/// The criterion has an interior minimum and, at λ → ∞ in both blocks, a
/// flat top, the penalty-null-space fit, whose slope and curvature decay
/// like `e^{-ρ}`. Certified at the criterion's statistical resolution, the
/// search from the wall stopped on that top. Against the profile's own
/// rounding bands the top is not a certified stationary point, so the
/// Newton trust region descends from it and both starts reach the one
/// interior minimum.
#[test]
fn block_reml_large_strength_start_is_coordinate_stable_2830() {
    let mut first = Array2::<f64>::zeros((12, 2));
    let mut second = Array2::<f64>::zeros((12, 2));
    let mut y = Array1::<f64>::zeros(12);
    for row in 0..12 {
        let t = row as f64 / 11.0;
        first[[row, 0]] = 1.0;
        first[[row, 1]] = t;
        second[[row, 0]] = (3.0 * t).sin();
        second[[row, 1]] = (3.0 * t).cos();
        y[row] = 0.4 + 1.2 * t + 0.03 * (7.0 * t).sin();
    }
    // A rotated rank-one penalty makes the null/range split non-coordinate
    // aligned, which is the geometry that exposed the natural-frame wall.
    let penalty = array![[1.0, -1.0], [-1.0, 1.0]];
    let designs = vec![first, second];
    let penalties = vec![penalty.clone(), penalty];

    let ordinary =
        gaussian_reml_fit_blocks_exact(&designs, &penalties, y.view(), None, Some(&[0.0, 0.0]))
            .expect("ordinary block-REML start");
    let boundary = gaussian_reml_fit_blocks_exact(
        &designs,
        &penalties,
        y.view(),
        None,
        Some(&[30.0, 30.0]),
    )
    .expect("large-strength block-REML start must remain numerically feasible");

    // The profile both fits minimise, evaluated directly: at the flat top
    // `ρ = (30, 30)` and at each certified optimum, with the rounding band
    // each value carries.
    let n = y.len();
    let mut design = Array2::<f64>::zeros((n, 4));
    design.slice_mut(s![.., 0..2]).assign(&designs[0]);
    design.slice_mut(s![.., 2..4]).assign(&designs[1]);
    let weights = Array1::<f64>::ones(n);
    let domain = GaussianRemlBlocksDomain::from_blockwise_penalties(
        4,
        &[
            BlockwisePenalty::new(0..2, penalties[0].clone()),
            BlockwisePenalty::new(2..4, penalties[1].clone()),
        ],
    )
    .expect("block penalty domain");
    let (penalty_basis, penalty_spectrum) =
        domain.penalty_eigenbasis().expect("penalty eigenbasis");
    let rotated = design.dot(&penalty_basis);
    let profile = GaussianRemlBlocksProfile {
        domain,
        design: design.clone(),
        weights: weights.clone(),
        y: y.clone(),
        xtwx: rotated.t().dot(&rotated),
        xtwy: rotated.t().dot(&y),
        // Each rank-one penalty leaves one null direction.
        nu: (n - 2) as f64,
        observation_measure: gaussian_reml_observation_measure(weights.view(), 1),
        penalty_basis,
        penalty_spectrum,
    };
    let top = profile.evaluate(array![30.0, 30.0].view()).expect("flat top");
    let at_ordinary = profile
        .evaluate(ordinary.log_lambdas.view())
        .expect("ordinary optimum");
    let at_boundary = profile
        .evaluate(boundary.log_lambdas.view())
        .expect("boundary optimum");

    // Both starts certify the one interior minimum: their criteria agree
    // within the sum of their bands, the resolution at which two evaluated
    // values can differ at all (#3018), and it lies resolvably below the
    // flat top the large start begins on.
    assert!(
        (ordinary.reml_score - boundary.reml_score).abs()
            <= at_ordinary.bands.objective + at_boundary.bands.objective,
        "both starts must certify the same minimum: ordinary rho {:?} criterion {:e}, \
         boundary rho {:?} criterion {:e}",
        ordinary.log_lambdas,
        ordinary.reml_score,
        boundary.log_lambdas,
        boundary.reml_score,
    );
    assert!(
        top.cost - ordinary.reml_score > top.bands.objective + at_ordinary.bands.objective,
        "the interior minimum must lie resolvably below the flat top: top {:e}, \
         minimum {:e}",
        top.cost,
        ordinary.reml_score,
    );

    // That the top itself evaluates to the penalty-null-space fit is
    // `block_profile_large_penalties_preserve_the_data_nullspace_fit`'s pin.
}

/// #2496: this one-mode problem has an analytic interior optimum at λ=1.
///
/// With `X=(1,0,0)'`, `y=(1,1,0)'`, and `S=(1)`, the fitted coefficient is
/// `1/(1+λ)` and the profiled scale is
/// `dp = ||y-Xβ||² + λβ'Sβ = 2 - 1/(1+λ)`. Differentiating the full REML
/// objective gives its unique finite stationary minimum at λ=1. A profile
/// that substitutes plain RSS for `dp` does not satisfy this identity.
#[test]
fn profiled_gaussian_reml_penalized_scale_selects_analytic_lambda_one_2496() {
    let x = array![[1.0], [0.0], [0.0]];
    let y = array![1.0, 1.0, 0.0];
    let penalty = array![[1.0]];
    let fit = gaussian_reml_closed_form_with_nullspace_dim(
        x.view(),
        y.view(),
        penalty.view(),
        Some(0),
        None,
        None,
    )
    .expect("analytic one-mode Gaussian REML profile");

    eprintln!(
        "[#2496] analytic profile: lambda={:.12e} rho={:.12e} sigma2={:.12e}",
        fit.lambda, fit.rho, fit.sigma2,
    );
    assert!(
        fit.rho.abs() <= 1.0e-9,
        "analytic optimum is rho=log(lambda)=0, got {}",
        fit.rho,
    );
    assert!((fit.lambda - 1.0).abs() <= 1.0e-9);
    assert!((fit.coefficients[0] - 0.5).abs() <= 1.0e-9);
    assert!((fit.sigma2 - 0.5).abs() <= 1.0e-9);
}

/// gam#2585: a SATURATED design (`p = n`, zero residual degrees of freedom)
/// must not lose its profiled residual to cancellation.
///
/// With `X = I_n` the unpenalized fit interpolates, so `r0 = ywy − Σ c²` is
/// exactly `0` and the whole profiled residual is `dp(ρ) = Σ c²·u(ρ)`. At the
/// ρ window's small-λ end that is tiny but strictly positive — here
/// `u ≈ 9.4e−17`, small enough that `v = 1 − u` rounds to exactly `1.0`.
/// Computing `dp` as the DIFFERENCE `ywy − Σ c²·v` therefore returns `0` (or
/// a negative rounding artefact) and destroys the quantity outright: the
/// domain check refuses the fit, and the interval enclosure collapses to the
/// entire line, which the branch-and-bound can neither prune nor certify
/// monotone and must therefore split.
///
/// The summed decomposition `dp = r0 + Σ c²·u` has no cancellation in its
/// ρ-dependent part, so both survive. Pinned here on both halves: the fit
/// completes, and the leftmost cell's enclosure is finite AND contains the
/// endpoint jets the evaluator actually produces — a tight enclosure that
/// excluded them would be worse than a wide one.
#[test]
fn saturated_design_keeps_a_finite_small_lambda_enclosure_2585() {
    let n = 8usize;
    let mut x = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        x[[i, i]] = 1.0;
    }
    let y = Array2::from_shape_vec((n, 1), vec![0.7, -1.3, 2.1, 0.4, -0.9, 1.6, -0.2, 1.1])
        .expect("saturated response");
    // Small penalty eigenvalues put the small-λ end of the window deep
    // enough that `1 − u` is not representable: `u ≈ e^(−30)·1e−3`.
    let mut penalty = Array2::<f64>::zeros((n, n));
    for i in 0..n - 1 {
        penalty[[i, i]] = 1.0e-3;
    }

    let prepared = prepare_gaussian_reml(x.view(), y.view(), penalty.view(), None, None, None)
        .expect("saturated design must still prepare");

    let a = prepared.cache.resolvability_rho_domain().0;
    let b = a + 1.0e-3;
    let (dv, dvv) = reml_deriv_enclosure(
        &prepared.cache,
        prepared.unpenalized_residual.view(),
        prepared.projected_rhs_squared.view(),
        prepared.n_effective,
        prepared.n_outputs,
        a,
        b,
    );
    assert!(
        dv.lo.is_finite() && dv.hi.is_finite(),
        "saturated small-lambda cell produced an unbounded V' enclosure [{}, {}]",
        dv.lo,
        dv.hi
    );
    assert!(
        dvv.lo.is_finite() && dvv.hi.is_finite(),
        "saturated small-lambda cell produced an unbounded V'' enclosure [{}, {}]",
        dvv.lo,
        dvv.hi
    );
    for rho in [a, b] {
        let jet = prepared.evaluate(rho);
        assert!(
            interval_contains(dv, jet.grad),
            "V' enclosure [{}, {}] missed the endpoint gradient {} at rho={rho}",
            dv.lo,
            dv.hi,
            jet.grad
        );
        assert!(
            interval_contains(dvv, jet.hess),
            "V'' enclosure [{}, {}] missed the endpoint curvature {} at rho={rho}",
            dvv.lo,
            dvv.hi,
            jet.hess
        );
    }

    // The profiled objective itself must stay defined at the window edge.
    // Through the cancelling difference this is exactly `0` — `v` rounds to
    // `1.0`, `Σ c²·v` reaches `ywy`, and `log(dp)` is `-inf`; through the
    // summed decomposition it is small but finite, so the cost, gradient and
    // curvature are all real numbers.
    let edge = prepared.evaluate(prepared.cache.resolvability_rho_domain().0);
    assert!(
        edge.cost.is_finite() && edge.grad.is_finite() && edge.hess.is_finite(),
        "saturated small-lambda jet is not finite: cost={} grad={} hess={}",
        edge.cost,
        edge.grad,
        edge.hess
    );
    let sigma2 = prepared.sigma2(prepared.cache.resolvability_rho_domain().0);
    assert!(
        sigma2.iter().all(|v| v.is_finite() && *v > 0.0),
        "saturated profiled dispersion collapsed to {sigma2:?}"
    );

    // Deliberately NOT asserted: that the certified search returns a ρ̂ here.
    // `p = n` forces `penalty_rank = p − nullity = n − nullity = ν`, and with
    // that equality `V′(ρ) → ½(ν − rank) = 0` as ρ → −∞ identically. On this
    // 8×8 fixture `V′(−30)` is 4e−16 — the profile is stationary at the
    // window edge to machine precision, so no enclosure can certify a sign
    // and a typed refusal is the honest verdict. That is a statement about
    // the estimand, not about this file's arithmetic, and it is the reason
    // the assertions above are about the ENCLOSURE and the JET rather than
    // about a returned λ̂.
}

/// Profiling must be invariant to both gauges of the same penalized
/// function: scaling `S -> αS` translates `rho -> rho-log(α)`, while the
/// coefficient-chart change `X -> X/c`, `S -> S/c²`, `β -> cβ` leaves rho
/// unchanged. In both cases the fitted function and REML evidence are the
/// same. This is a regression on the canonical certified solver, not a
/// second implementation of its objective or λ search.
#[test]
fn profiled_gaussian_reml_is_penalty_scale_and_coefficient_chart_invariant_2496() {
    let x = array![[1.0], [0.0], [0.0]];
    let y = array![1.0, 1.0, 0.0];
    let penalty = array![[1.0]];
    let baseline = gaussian_reml_closed_form_with_nullspace_dim(
        x.view(),
        y.view(),
        penalty.view(),
        Some(0),
        None,
        None,
    )
    .expect("baseline analytic Gaussian REML profile");

    for alpha in [1.0e-3_f64, 37.0, 1.0e4] {
        let scaled_penalty = penalty.mapv(|value| alpha * value);
        let scaled = gaussian_reml_closed_form_with_nullspace_dim(
            x.view(),
            y.view(),
            scaled_penalty.view(),
            Some(0),
            None,
            Some(baseline.rho - alpha.ln()),
        )
        .expect("penalty-scaled Gaussian REML profile");
        let score_tolerance = 1.0e-9 * (1.0 + baseline.reml_score.abs());
        assert!(
            (scaled.reml_score - baseline.reml_score).abs() <= score_tolerance,
            "S -> alpha S changed profiled evidence at alpha={alpha}: baseline={}, scaled={}",
            baseline.reml_score,
            scaled.reml_score,
        );
        assert!(
            (scaled.rho - (baseline.rho - alpha.ln())).abs() <= 1.0e-9,
            "S -> alpha S must shift rho by -log(alpha) at alpha={alpha}: baseline={}, scaled={}",
            baseline.rho,
            scaled.rho,
        );
        assert!(
            (alpha * scaled.lambda - baseline.lambda).abs() <= 1.0e-9,
            "physical lambda*S changed at alpha={alpha}",
        );
        for row in 0..x.nrows() {
            assert!((scaled.fitted[row] - baseline.fitted[row]).abs() <= 1.0e-9);
        }
    }

    let coefficient_scale = 7.0_f64;
    let reparameterized_x = x.mapv(|value| value / coefficient_scale);
    let reparameterized_penalty = penalty.mapv(|value| value / coefficient_scale.powi(2));
    let reparameterized = gaussian_reml_closed_form_with_nullspace_dim(
        reparameterized_x.view(),
        y.view(),
        reparameterized_penalty.view(),
        Some(0),
        None,
        Some(baseline.rho),
    )
    .expect("coefficient-reparameterized Gaussian REML profile");
    let score_tolerance = 1.0e-9 * (1.0 + baseline.reml_score.abs());
    assert!((reparameterized.reml_score - baseline.reml_score).abs() <= score_tolerance);
    assert!((reparameterized.rho - baseline.rho).abs() <= 1.0e-9);
    assert!(
        (reparameterized.coefficients[0] - coefficient_scale * baseline.coefficients[0]).abs()
            <= 1.0e-9
    );
    for row in 0..x.nrows() {
        assert!((reparameterized.fitted[row] - baseline.fitted[row]).abs() <= 1.0e-9);
    }
    eprintln!(
        "[#2496] gauges: base_rho={:.12e}, chart_rho={:.12e}, score={:.12e}",
        baseline.rho, reparameterized.rho, baseline.reml_score,
    );
}

#[test]
fn shared_dispersion_pools_projection_exact_and_missed_outputs() {
    let n = 12usize;
    let mut x = Array2::<f64>::zeros((n, 2));
    let mut y = Array2::<f64>::zeros((n, 2));
    for row in 0..n {
        let t = row as f64 - 5.5;
        x[[row, 0]] = 1.0;
        x[[row, 1]] = t;
        // The first ambient output is exactly the chart coordinate: this is
        // the tautological zero-residual channel a PCA chart creates.
        y[[row, 0]] = t;
        // The second output is deliberately outside the linear chart.
        y[[row, 1]] = if row % 2 == 0 { -2.0 } else { 3.0 };
    }
    let penalty = Array2::<f64>::zeros((2, 2));
    let fit = gaussian_reml_multi_shared_dispersion_closed_form(
        x.view(),
        y.view(),
        penalty.view(),
        None,
        None,
    )
    .expect("shared-dispersion vector REML fit");

    assert_eq!(fit.sigma2[0].to_bits(), fit.sigma2[1].to_bits());
    let mut pooled_rss = 0.0_f64;
    for row in 0..n {
        for output in 0..2 {
            let residual = y[[row, output]] - fit.fitted[[row, output]];
            pooled_rss += residual * residual;
        }
    }
    let shared_nu = (2 * (n - fit.cache.nullity)) as f64;
    let expected_sigma2 = pooled_rss / shared_nu;
    assert!(expected_sigma2 > 0.0);
    assert!(
        (fit.sigma2[0] - expected_sigma2).abs()
            <= f64::EPSILON.sqrt() * expected_sigma2.max(1.0),
        "shared sigma2 {} must equal pooled vector deviance / shared dof {}",
        fit.sigma2[0],
        expected_sigma2
    );
}

#[test]
fn shared_dispersion_penalty_envelope_gradient_matches_refitted_direction() {
    let n = 24usize;
    let mut x = Array2::<f64>::zeros((n, 3));
    let mut y = Array2::<f64>::zeros((n, 2));
    for row in 0..n {
        let t = -1.0 + 2.0 * row as f64 / (n - 1) as f64;
        x[[row, 0]] = 1.0;
        x[[row, 1]] = t;
        x[[row, 2]] = t * t;
        y[[row, 0]] = 0.3 + 1.2 * t - 0.8 * t * t + 0.04 * (7.0 * t).sin();
        y[[row, 1]] = -0.2 + 0.5 * t + 0.4 * t * t + 0.03 * (5.0 * t).cos();
    }
    let penalty = array![[0.0, 0.0, 0.0], [0.0, 0.7, 0.1], [0.0, 0.1, 1.4]];
    let direction = array![[0.0, 0.0, 0.0], [0.0, 0.3, -0.08], [0.0, -0.08, 0.6]];
    let fit = gaussian_reml_multi_shared_dispersion_closed_form(
        x.view(),
        y.view(),
        penalty.view(),
        None,
        None,
    )
    .unwrap();
    let gradient = gaussian_reml_multi_shared_dispersion_penalty_gradient_from_fit(
        x.view(),
        y.view(),
        penalty.view(),
        None,
        &fit,
    )
    .unwrap();
    let analytic = gradient
        .iter()
        .zip(direction.iter())
        .map(|(gradient, direction)| gradient * direction)
        .sum::<f64>();

    let step = f64::EPSILON.cbrt();
    let plus_penalty = &penalty + &(direction.mapv(|value| step * value));
    let minus_penalty = &penalty - &(direction.mapv(|value| step * value));
    let plus = gaussian_reml_multi_shared_dispersion_closed_form(
        x.view(),
        y.view(),
        plus_penalty.view(),
        None,
        Some(fit.rho),
    )
    .unwrap();
    let minus = gaussian_reml_multi_shared_dispersion_closed_form(
        x.view(),
        y.view(),
        minus_penalty.view(),
        None,
        Some(fit.rho),
    )
    .unwrap();
    let numerical = (plus.reml_score - minus.reml_score) / (2.0 * step);
    let scale = analytic.abs().max(numerical.abs()).max(1.0);
    assert!(
        (analytic - numerical).abs() <= 2.0e-5 * scale,
        "shared-dispersion penalty envelope derivative mismatch: analytic={analytic}, refitted={numerical}"
    );
}

/// A block's eigen cache and projected response from an algebraic Gram `G = L·Lᵀ`
/// and right-hand side `XᵀWy = L·head`, the form a design's Householder factor
/// hands [`block_orthogonal_eval`]. Returns them with `‖head‖²` per output, the
/// response energy inside the block's column space.
fn block_orthogonal_parts_from_gram(
    gram: &Array2<f64>,
    rhs: &Array2<f64>,
    penalty: &Array2<f64>,
) -> (GaussianRemlEigenCache, Array2<f64>, Array1<f64>) {
    let lower = gaussian_reml_cholesky_lower(gram.clone()).unwrap();
    let head = solve_lower_triangular_matrix(&lower, rhs).unwrap();
    let cache = gaussian_reml_eigen_cache_from_lower(
        lower,
        penalty.view(),
        None,
        array2_bits_fingerprint(gram),
    )
    .unwrap();
    let projected = dense_atb(cache.eigenvectors.view(), head.view());
    let energy = head.mapv(|value| value * value).sum_axis(Axis(0));
    (cache, projected, energy)
}

#[test]
fn block_orthogonal_profile_jet_derivatives_match_its_value() {
    let grams = [
        array![[3.0, 0.4], [0.4, 2.0]],
        array![[2.5, -0.2], [-0.2, 1.8]],
    ];
    let rhs = [
        array![[1.2, -0.3], [0.6, 0.9]],
        array![[0.5, 0.8], [-0.4, 0.7]],
    ];
    let penalties = [
        array![[1.0, 0.2], [0.2, 0.8]],
        array![[0.9, -0.1], [-0.1, 1.1]],
    ];
    let mut unpenalized_residual = array![8.0, 9.0];
    let mut caches = Vec::new();
    let mut projected_rhs = Vec::new();
    for block in 0..2 {
        let (cache, projected, energy) =
            block_orthogonal_parts_from_gram(&grams[block], &rhs[block], &penalties[block]);
        unpenalized_residual -= &energy;
        caches.push(cache);
        projected_rhs.push(projected);
    }
    let prepared = BlockOrthogonalPrepared {
        caches,
        projected_rhs,
        unpenalized_residual,
    };
    let (ranks, nu, d) = ([2_usize, 2_usize], 7.0, 2_usize);
    let jet = |rhos: &Array1<f64>| {
        block_orthogonal_profile_jet(&prepared, rhos.view(), &ranks, nu, d)
            .unwrap()
            .sample
    };
    let rhos = array![0.37, -0.21];
    let center = jet(&rhos);
    let hessian = center.hessian.clone().unwrap();
    let step = 1.0e-5;
    for coordinate in 0..2 {
        let mut plus = rhos.clone();
        let mut minus = rhos.clone();
        plus[coordinate] += step;
        minus[coordinate] -= step;
        let (upper, lower) = (jet(&plus), jet(&minus));
        let slope = (upper.value - lower.value) / (2.0 * step);
        assert!(
            (center.gradient[coordinate] - slope).abs()
                <= 1.0e-7 * center.gradient[coordinate].abs().max(1.0),
            "gradient[{coordinate}] {:.12e} != value slope {slope:.12e}",
            center.gradient[coordinate]
        );
        for other in 0..2 {
            let curvature =
                (upper.gradient[other] - lower.gradient[other]) / (2.0 * step);
            assert!(
                (hessian[[other, coordinate]] - curvature).abs()
                    <= 1.0e-6 * hessian[[other, coordinate]].abs().max(1.0),
                "hessian[{other},{coordinate}] {:.12e} != gradient slope {curvature:.12e}",
                hessian[[other, coordinate]]
            );
        }
    }
}

/// One randomised block-orthogonal problem: one to three blocks of three
/// to seven orthonormal columns at scales `10^{±2}`, second-difference or
/// ridge penalties, one or two outputs at a response scale `10^{±4}`, and
/// a start drawn from `[−15, 15]` per block.
fn random_block_orthogonal_case(
    seed: u64,
) -> (Vec<Array2<f64>>, Vec<Array2<f64>>, Array2<f64>, Vec<f64>) {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(17);
    let mut uniform = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let normal = |uniform: &mut dyn FnMut() -> f64| {
        let u = uniform().max(1e-300);
        let v = uniform();
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    };
    let blocks = 1 + (uniform() * 3.0) as usize;
    let sizes = (0..blocks)
        .map(|_| 3 + (uniform() * 5.0) as usize)
        .collect::<Vec<_>>();
    let total = sizes.iter().sum::<usize>();
    let n = total + 5 + (uniform() * 60.0) as usize;
    let d = 1 + (uniform() * 2.0) as usize;
    let scale = 10f64.powf(uniform() * 8.0 - 4.0);
    let mut q = Array2::<f64>::zeros((n, total));
    for j in 0..total {
        for i in 0..n {
            q[[i, j]] = normal(&mut uniform);
        }
        for _ in 0..2 {
            for k in 0..j {
                let dot = (0..n).map(|i| q[[i, j]] * q[[i, k]]).sum::<f64>();
                for i in 0..n {
                    q[[i, j]] -= dot * q[[i, k]];
                }
            }
        }
        let norm = (0..n).map(|i| q[[i, j]] * q[[i, j]]).sum::<f64>().sqrt();
        for i in 0..n {
            q[[i, j]] /= norm;
        }
    }
    let mut designs = Vec::new();
    let mut penalties = Vec::new();
    let mut offset = 0;
    for &p in &sizes {
        let column_scale = 10f64.powf(uniform() * 4.0 - 2.0);
        designs.push(
            q.slice(ndarray::s![.., offset..offset + p])
                .mapv(|v| v * column_scale),
        );
        penalties.push(if uniform() < 0.5 {
            let mut difference = Array2::<f64>::zeros((p - 2, p));
            for r in 0..p - 2 {
                difference[[r, r]] = 1.0;
                difference[[r, r + 1]] = -2.0;
                difference[[r, r + 2]] = 1.0;
            }
            difference.t().dot(&difference)
        } else {
            Array2::eye(p)
        });
        offset += p;
    }
    let mut y = Array2::<f64>::zeros((n, d));
    for o in 0..d {
        for (b, design) in designs.iter().enumerate() {
            let strength = 10f64.powf(uniform() * 4.0 - 2.0) * (b as f64 + 1.0);
            for j in 0..design.ncols() {
                let coef =
                    strength * normal(&mut uniform) * (j as f64 / design.ncols() as f64);
                for i in 0..n {
                    y[[i, o]] += coef * design[[i, j]];
                }
            }
        }
        for i in 0..n {
            y[[i, o]] = scale * (y[[i, o]] + 0.1 * normal(&mut uniform));
        }
    }
    let start = (0..blocks)
        .map(|_| uniform() * 30.0 - 15.0)
        .collect::<Vec<_>>();
    (designs, penalties, y, start)
}

/// Problems the hand-rolled block-orthogonal outer loop refused from both
/// the default start and a far one ("did not converge within N outer
/// passes": its clamped fixed-point steps stalled with the score residual
/// already at roundoff) are minimised by `opt`'s Newton trust region on
/// the exact profiled jet. Each fit is a stationary point the Newton
/// decrement certifies against the jet's own rounding bands, and both
/// starts reach the same score.
#[test]
fn block_orthogonal_fits_the_old_outer_loop_refused_are_certified_minima() {
    for seed in [0u64, 1, 2, 3, 8, 12, 23, 27] {
        let (designs, penalties, y, start) = random_block_orthogonal_case(seed);
        let n = y.nrows();
        let weight = Array1::<f64>::ones(n);
        let prepared =
            prepare_block_orthogonal(&designs, &penalties, weight.view(), y.view()).unwrap();
        let ranks = prepared
            .caches
            .iter()
            .map(|cache| cache.penalty_rank)
            .collect::<Vec<_>>();
        let nullity = prepared
            .caches
            .iter()
            .map(|cache| cache.nullity)
            .sum::<usize>();
        let nu = (n - nullity) as f64;
        let mut scores = Vec::new();
        for init in [None, Some(start.as_slice())] {
            let fit = gaussian_reml_blocks_orthogonal_shared_scale(
                &designs,
                &penalties,
                y.view(),
                None,
                init,
            )
            .unwrap_or_else(|error| panic!("seed {seed} from {init:?}: {error}"));
            let jet = block_orthogonal_profile_jet(
                &prepared,
                fit.log_lambdas.view(),
                &ranks,
                nu,
                y.ncols(),
            )
            .unwrap()
            .sample;
            let verdict = opt::newton_decrement_verdict(
                jet.hessian.as_ref().unwrap(),
                &jet.gradient,
                None,
                jet.decrement_bands.as_ref().unwrap(),
            );
            assert!(
                verdict.is_certified(),
                "seed {seed} from {init:?}: {:?} is not certified: {verdict:?}",
                fit.log_lambdas
            );
            scores.push(fit.reml_score);
        }
        assert!(
            (scores[0] - scores[1]).abs() <= 1e-9 * (1.0 + scores[0].abs()),
            "seed {seed}: the two starts reach scores {scores:?}"
        );
    }
}

#[test]
fn block_orthogonal_profile_hessian_matches_the_profiled_objective() {
    let grams = [
        array![[3.0, 0.4], [0.4, 2.0]],
        array![[2.5, -0.2], [-0.2, 1.8]],
    ];
    let rhs = [
        array![[1.2, -0.3], [0.6, 0.9]],
        array![[0.5, 0.8], [-0.4, 0.7]],
    ];
    let penalties = [
        array![[1.0, 0.2], [0.2, 0.8]],
        array![[0.9, -0.1], [-0.1, 1.1]],
    ];
    let ranks = [2_usize, 2_usize];
    let ywy = array![8.0, 9.0];
    let nu = 7.0;
    let rhos = array![0.37, -0.21];
    let parts = (0..2)
        .map(|block| {
            block_orthogonal_parts_from_gram(&grams[block], &rhs[block], &penalties[block])
        })
        .collect::<Vec<_>>();
    // The unpenalized residual these algebraic blocks leave of `ywy`.
    let mut unpenalized_residual = ywy.clone();
    for (_, _, energy) in &parts {
        unpenalized_residual -= energy;
    }
    // The reference objective forms `q` by its definition, `ywy − Σ rhsᵀβ`.
    let profile_value = |candidate_rhos: ArrayView1<'_, f64>| {
        let evals = (0..2)
            .map(|block| {
                block_orthogonal_eval(&parts[block].0, &parts[block].1, candidate_rhos[block])
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let mut q = ywy.clone();
        for (block, eval) in evals.iter().enumerate() {
            q -= &(&rhs[block] * &eval.beta).sum_axis(Axis(0));
        }
        let determinant_term = evals
            .iter()
            .enumerate()
            .map(|(block, eval)| eval.logdet - ranks[block] as f64 * candidate_rhos[block])
            .sum::<f64>();
        0.5 * 2.0 * determinant_term + 0.5 * nu * q.iter().map(|value| value.ln()).sum::<f64>()
    };
    let evals = (0..2)
        .map(|block| {
            block_orthogonal_eval(&parts[block].0, &parts[block].1, rhos[block]).unwrap()
        })
        .collect::<Vec<_>>();
    let scale =
        block_orthogonal_conditional_scale(&evals, unpenalized_residual.view(), nu).unwrap();
    let analytic =
        block_orthogonal_profile_hessian(&evals, scale.view(), nu)
            .unwrap();
    let step = 1.0e-4;
    let center = profile_value(rhos.view());
    let mut numerical = Array2::<f64>::zeros((2, 2));
    for coordinate in 0..2 {
        let mut plus = rhos.clone();
        let mut minus = rhos.clone();
        plus[coordinate] += step;
        minus[coordinate] -= step;
        numerical[[coordinate, coordinate]] = (profile_value(plus.view()) - 2.0 * center
            + profile_value(minus.view()))
            / (step * step);
    }
    let mut plus_plus = rhos.clone();
    let mut plus_minus = rhos.clone();
    let mut minus_plus = rhos.clone();
    let mut minus_minus = rhos.clone();
    plus_plus[0] += step;
    plus_plus[1] += step;
    plus_minus[0] += step;
    plus_minus[1] -= step;
    minus_plus[0] -= step;
    minus_plus[1] += step;
    minus_minus[0] -= step;
    minus_minus[1] -= step;
    let cross = (profile_value(plus_plus.view())
        - profile_value(plus_minus.view())
        - profile_value(minus_plus.view())
        + profile_value(minus_minus.view()))
        / (4.0 * step * step);
    numerical[[0, 1]] = cross;
    numerical[[1, 0]] = cross;
    for row in 0..2 {
        for col in 0..2 {
            assert!(
                (analytic[[row, col]] - numerical[[row, col]]).abs()
                    <= 2.0e-6 * analytic[[row, col]].abs().max(1.0),
                "profile Hessian ({row}, {col}) analytic {:.12e} != numerical {:.12e}",
                analytic[[row, col]],
                numerical[[row, col]]
            );
        }
    }
}

#[test]
fn block_orthogonal_shared_scale_fit_carries_a_score_certificate() {
    // Two mutually orthogonal ±1 blocks (Hadamard columns) with full-rank
    // penalties. A minted fit must satisfy the joint first-order REML
    // score certificate at its own returned iterate — re-derived here from
    // the same production primitives the solver certifies with, so a
    // regression that lets an iteration cap select the estimator fails.
    let c0 = [1.0_f64; 8];
    let c1 = [1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0];
    let c2 = [1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0];
    let c3 = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0];
    let mut d1 = Array2::<f64>::zeros((8, 2));
    let mut d2 = Array2::<f64>::zeros((8, 2));
    for i in 0..8 {
        d1[[i, 0]] = c0[i];
        d1[[i, 1]] = c1[i];
        d2[[i, 0]] = c2[i];
        d2[[i, 1]] = c3[i];
    }
    let penalties = vec![Array2::<f64>::eye(2), Array2::<f64>::eye(2)];
    let bumps = [0.03, -0.05, 0.02, 0.01, -0.02, 0.04, -0.01, -0.02];
    let mut y = Array2::<f64>::zeros((8, 1));
    for i in 0..8 {
        y[[i, 0]] = c0[i] + 0.5 * c1[i] + 0.25 * c2[i] + bumps[i];
    }

    let result = gaussian_reml_blocks_orthogonal_shared_scale(
        &[d1.clone(), d2.clone()],
        &penalties,
        y.view(),
        None,
        None,
    )
    .expect("well-posed orthogonal-block fit must certify and mint");

    let weight = Array1::<f64>::ones(8);
    // Full-rank penalties: zero total nullity, so nu = n.
    let nu = 8.0_f64;
    let canonical_penalties = penalties
        .iter()
        .map(|penalty| canonicalize_penalty(penalty.view()))
        .collect::<Vec<_>>();
    let prepared = prepare_block_orthogonal(
        &[d1.clone(), d2.clone()],
        &canonical_penalties,
        weight.view(),
        y.view(),
    )
    .expect("the orthogonal blocks factor");
    let jet = block_orthogonal_profile_jet(&prepared, result.log_lambdas.view(), &[2, 2], nu, 1)
        .expect("profiled jet at the minted rho");
    let verdict = opt::newton_decrement_verdict(
        jet.sample.hessian.as_ref().expect("exact Hessian"),
        &jet.sample.gradient,
        None,
        jet.sample.decrement_bands.as_ref().expect("rounding bands"),
    );
    assert!(
        verdict.is_certified(),
        "minted fit is not a certified stationary point of the profiled REML: {verdict:?}"
    );

    // The certificate is a property of the objective, not of the path: every
    // seed mints the same smoothing parameters and score.
    for seed in [[-12.0, 9.0], [7.5, -6.0], [15.0, 15.0]] {
        let reseeded = gaussian_reml_blocks_orthogonal_shared_scale(
            &[d1.clone(), d2.clone()],
            &penalties,
            y.view(),
            None,
            Some(&seed),
        )
        .expect("every seed reaches the certified optimum");
        for block in 0..2 {
            assert!(
                (reseeded.log_lambdas[block] - result.log_lambdas[block]).abs() <= 1e-6,
                "seed {seed:?} block {block}: rho {} vs {}",
                reseeded.log_lambdas[block],
                result.log_lambdas[block]
            );
        }
        assert!(
            (reseeded.reml_score - result.reml_score).abs()
                <= 1e-12 * (1.0 + result.reml_score.abs())
        );
    }
}

#[test]
fn block_orthogonal_solver_rejects_cross_block_signal() {
    let first = array![[1.0], [1.0], [1.0], [1.0], [1.0], [1.0]];
    let second = array![[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]];
    let penalties = vec![Array2::<f64>::eye(1), Array2::<f64>::eye(1)];
    let y = array![[0.2], [0.8], [1.7], [3.1], [3.9], [5.2]];
    let err = gaussian_reml_blocks_orthogonal_shared_scale(
        &[first, second],
        &penalties,
        y.view(),
        None,
        None,
    )
    .unwrap_err();
    assert!(
        matches!(&err, EstimationError::InvalidInput(_)),
        "nonorthogonal blocks must fail the decomposed-objective contract: {err}"
    );
    assert!(err.to_string().contains("weighted cross-product"));
}

/// #2280: the block-orthogonal profiled residual `q` resolves a residual its
/// defining subtraction `ywy − Σ_b rhs_bᵀ·(G_b + λ_bS_b)⁻¹·rhs_b` loses.
///
/// Probe job 1162960's worst shape: two W-orthogonal blocks `U_b·Σ·Vᵀ` over
/// disjoint DCT-IV columns, a planted component `ρ·e` outside both, and the
/// response on every singular direction (`y = U·1 + ρ·e`), so the unpenalized
/// coefficients grow like `1/σ_min`. At `λ = e⁻⁶⁰` the penalized part stays far
/// below the planted residual.
///
/// The reference is independent of both routes. One SVD `X = U·Σ·Vᵀ` of the
/// concatenated design diagonalizes the joint problem under `S = I` in both blocks
/// at one `λ`, so `q = ‖y − U·Uᵀy‖² + Σ_k (u_kᵀy)²·λ/(σ_k² + λ)`.
///
/// The band is the least-squares residual band of
/// `the_unpenalized_residual_survives_a_condition_number_of_1e12_2280`: a backward
/// error `γ` on the design and response moves `‖r‖²` by `2‖r‖·γ·(‖X‖_F·‖β‖ + ‖y‖)`
/// at first order, and by `γ·κ·‖r‖` inside the column space at second order. The
/// penalized part adds `u_max` times the rotation's `2γ·(1 + √p)·‖y‖²`. Both routes
/// carry the band, so their difference is allowed it twice.
#[test]
fn the_block_orthogonal_profiled_residual_survives_a_response_on_the_smallest_directions_2280()
{
    let n = 40usize;
    let p_block = 4usize;
    let p = 2 * p_block;
    let residual_norm = 1.0e-4;
    let planted = residual_norm * residual_norm;
    let rho = -60.0_f64;
    let lambda = rho.exp();
    let dct = |size: usize, row: usize, col: usize| {
        (2.0 / size as f64).sqrt()
            * (std::f64::consts::PI * (row as f64 + 0.5) * (col as f64 + 0.5) / size as f64)
                .cos()
    };
    let weight = Array1::<f64>::ones(n);
    let penalties = [Array2::<f64>::eye(p_block), Array2::<f64>::eye(p_block)];
    for exponent in [6.0_f64, 8.0] {
        let singular: Vec<f64> = (0..p_block)
            .map(|k| 10.0_f64.powf(-exponent * k as f64 / (p_block - 1) as f64))
            .collect();
        let block = |offset: usize| {
            Array2::from_shape_fn((n, p_block), |(row, col)| {
                (0..p_block)
                    .map(|k| dct(n, row, offset + k) * singular[k] * dct(p_block, col, k))
                    .sum::<f64>()
            })
        };
        let designs = [block(0), block(p_block)];
        let y = Array2::from_shape_fn((n, 1), |(row, _)| {
            (0..p).map(|k| dct(n, row, k)).sum::<f64>() + residual_norm * dct(n, row, p)
        });
        let y_norm = y.iter().map(|value| value * value).sum::<f64>().sqrt();

        let mut concatenated = Array2::<f64>::zeros((n, p));
        concatenated.slice_mut(s![.., 0..p_block]).assign(&designs[0]);
        concatenated.slice_mut(s![.., p_block..p]).assign(&designs[1]);
        let (u, sigma, _) = concatenated.svd(true, false).expect("design SVD");
        let u = u.expect("left singular vectors");
        let basis = u.slice(s![.., 0..p]).to_owned();
        let coordinates = basis.t().dot(&y);
        let svd_residual = (&y - &basis.dot(&coordinates))
            .iter()
            .map(|value| value * value)
            .sum::<f64>();
        let svd_penalized = (0..p)
            .map(|k| coordinates[[k, 0]].powi(2) * lambda / (sigma[k] * sigma[k] + lambda))
            .sum::<f64>();
        let reference = svd_residual + svd_penalized;

        // The defining subtraction, through a Cholesky factor of each explicit Gram.
        let ywy = y.iter().map(|value| value * value).sum::<f64>();
        let mut explained = 0.0_f64;
        for design in &designs {
            let gram = dense_xt_diag_x(design.view(), weight.view());
            let rhs = dense_xt_diag_y(design.view(), weight.view(), y.view());
            let ridge = Array2::<f64>::eye(p_block) * lambda;
            let hessian = canonicalize_penalty((&gram + &ridge).view());
            let lower =
                gaussian_reml_cholesky_lower(hessian).expect("the block Hessian factors");
            let forward = solve_lower_triangular_matrix(&lower, &rhs).unwrap();
            let beta = solve_upper_triangular_matrix(&lower.t().to_owned(), &forward).unwrap();
            explained += (&rhs * &beta).sum();
        }
        let subtraction = ywy - explained;

        let prepared = prepare_block_orthogonal(&designs, &penalties, weight.view(), y.view())
            .expect("the orthogonal blocks factor");
        let evals = (0..2)
            .map(|block| {
                block_orthogonal_eval(
                    &prepared.caches[block],
                    &prepared.projected_rhs[block],
                    rho,
                )
                .expect("block eval")
            })
            .collect::<Vec<_>>();
        let profiled =
            block_orthogonal_profiled_residual(&evals, prepared.unpenalized_residual.view())[0];

        let sigma_max = sigma.iter().copied().fold(0.0_f64, f64::max);
        let sigma_min = sigma.iter().copied().fold(f64::INFINITY, f64::min);
        let design_frobenius = sigma.iter().map(|value| value * value).sum::<f64>().sqrt();
        // `‖β‖` of the unpenalized least-squares coefficients, `‖Σ⁻¹·Uᵀy‖`.
        let beta_norm = (0..p)
            .map(|k| (coordinates[[k, 0]] / sigma[k]).powi(2))
            .sum::<f64>()
            .sqrt();
        let gamma = accumulation_growth(n * p);
        let residual_scale = svd_residual.sqrt();
        let along = gamma * (design_frobenius * beta_norm + y_norm);
        let first_order = 2.0 * along * residual_scale;
        let second_order = (gamma * (sigma_max / sigma_min) * residual_scale + along).powi(2);
        let largest_mode = lambda / (sigma_min * sigma_min);
        let u_max = largest_mode / (1.0 + largest_mode);
        let penalized_band =
            u_max * 2.0 * gamma * (1.0 + (p as f64).sqrt()) * y_norm * y_norm;
        let band = 2.0 * (first_order + second_order + penalized_band);
        println!(
            "[2280-block-residual] block_condition=1e{exponent} planted={planted:.9e} \
             svd={svd_residual:.9e} reference={reference:.9e} profiled={profiled:.9e} \
             subtraction={subtraction:.9e} band={band:.3e}"
        );

        assert!(
            band < planted,
            "the band {band:.3e} must resolve the planted residual {planted:.9e}, or a match \
             inside it proves nothing"
        );
        assert!(
            (svd_residual - planted).abs() <= band,
            "the SVD instrument must recover the planted residual {planted:.9e}: got \
             {svd_residual:.9e} (band {band:.3e})"
        );
        assert!(
            (subtraction - reference).abs() > planted,
            "REGIME: at block condition 1e{exponent} the subtraction {subtraction:.9e} must \
             miss the reference {reference:.9e} by more than the planted residual, or this \
             fixture does not reach the defect"
        );
        assert!(
            (profiled - reference).abs() <= band,
            "the profiled residual {profiled:.9e} must match the reference {reference:.9e} \
             within the band {band:.3e} at block condition 1e{exponent}"
        );
    }
}

#[test]
fn multi_output_duplicate_columns_match_scalar_fit() {
    let x = array![
        [1.0, -1.0],
        [1.0, -0.5],
        [1.0, 0.0],
        [1.0, 0.5],
        [1.0, 1.0],
        [1.0, 1.5],
    ];
    let y1 = array![0.5, 0.2, 0.0, 0.3, 1.1, 2.0];
    let y = Array2::from_shape_fn(
        (y1.len(), 2),
        |(i, j)| if j == 0 { y1[i] } else { 2.0 * y1[i] },
    );
    let penalty = array![[0.0, 0.0], [0.0, 1.0]];

    let scalar =
        gaussian_reml_closed_form(x.view(), y1.view(), penalty.view(), None, Some(0.0))
            .expect("scalar Gaussian REML fit");
    let multi =
        gaussian_reml_multi_closed_form(x.view(), y.view(), penalty.view(), None, Some(0.0))
            .expect("multi-output Gaussian REML fit");

    assert!((multi.rho - scalar.rho).abs() <= 1.0e-8);
    for i in 0..x.ncols() {
        assert!((multi.coefficients[[i, 0]] - scalar.coefficients[i]).abs() <= 1.0e-8);
        assert!((multi.coefficients[[i, 1]] - 2.0 * scalar.coefficients[i]).abs() <= 1.0e-8);
    }
}

#[derive(Clone, Copy, Debug)]
enum ForwardScalar {
    Lambda,
    RemlScore,
    Coefficient(usize, usize),
    Fitted(usize, usize),
    Edf,
}

fn finite_difference_design() -> Array2<f64> {
    Array2::from_shape_fn((20, 5), |(row, col)| {
        let t = (row as f64 - 9.5) / 10.0;
        match col {
            0 => 1.0,
            1 => t,
            2 => 0.5 * (3.0 * t * t - 1.0),
            3 => 0.5 * (5.0 * t * t * t - 3.0 * t),
            4 => (35.0 * t.powi(4) - 30.0 * t * t + 3.0) / 8.0,
            _ => unreachable!(),
        }
    })
}

fn finite_difference_response(outputs: usize) -> Array2<f64> {
    // The truth must NOT lie (essentially) in span(X). The 5-column design
    // is Legendre P_0..P_4, so a low-order polynomial + low-frequency sin
    // would be fit to near machine precision — driving σ² → 0, dp → 0,
    // and ∂score/∂y ≈ ν w r / dp → ∞. Central finite differences with
    // Richardson extrapolation cannot resolve such steep, highly-nonlinear
    // surfaces at 1e-6 relative because the truncation term scales with
    // f^(5)(y), which explodes in that regime. The high-frequency sin
    // below is well outside span(P_0..P_4) on t ∈ [-0.95, 0.95], leaving
    // a genuine residual (σ² ≈ 1e-3) and an interior REML optimum
    // (ρ ≈ -3) at which the analytic-vs-FD comparison is meaningful.
    Array2::from_shape_fn((20, outputs), |(row, output)| {
        let t = (row as f64 - 9.5) / 10.0;
        let phase = output as f64 + 1.0;
        0.2 + 0.25 * phase * t - 0.12 * t * t
            + (0.08 + 0.03 * phase) * (1.1 * t + 0.3 * phase).sin()
            + 0.05 * (7.0 * t + 0.5 * phase).sin()
    })
}

fn finite_difference_penalty() -> Array2<f64> {
    Array2::from_diag(&array![0.0, 0.8, 1.2, 1.7, 2.3])
}

fn finite_difference_weights() -> Array1<f64> {
    Array1::from_shape_fn(20, |row| {
        let t = (row as f64 - 9.5) / 10.0;
        1.0 + 0.025 * (1.1 * t).sin() + 0.01 * t
    })
}

/// Fallible forward-scalar probe. Returns `None` when the closed-form fit
/// rejects the inputs — the relevant case being a penalty perturbation that
/// pushes `S` out of the PSD cone (a single-entry central bump on a
/// null-direction entry drives one eigenvalue slightly negative). Such a
/// point has no well-defined REML objective, so the caller skips it rather
/// than panicking.
fn one_hot_objective_try(
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    target: ForwardScalar,
) -> Option<f64> {
    let fit = gaussian_reml_multi_closed_form_with_cache(
        x,
        y,
        penalty,
        Some(weights),
        Some(0.85),
        None,
    )
    .ok()?;
    Some(match target {
        ForwardScalar::Lambda => fit.lambda,
        ForwardScalar::RemlScore => fit.reml_score,
        ForwardScalar::Coefficient(row, col) => fit.coefficients[[row, col]],
        ForwardScalar::Fitted(row, col) => fit.fitted[[row, col]],
        ForwardScalar::Edf => fit.edf,
    })
}

fn one_hot_objective(
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    target: ForwardScalar,
) -> f64 {
    one_hot_objective_try(x, y, penalty, weights, target)
        .expect("finite-difference forward fit")
}

fn one_hot_backward(
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    target: ForwardScalar,
) -> GaussianRemlBackwardResult {
    let mut grad_coefficients = Array2::<f64>::zeros((x.ncols(), y.ncols()));
    let mut grad_fitted = Array2::<f64>::zeros(y.dim());
    let (grad_lambda, grad_score, grad_edf, coefficient_upstream, fitted_upstream) =
        match target {
            ForwardScalar::Lambda => (1.0, 0.0, 0.0, None, None),
            ForwardScalar::RemlScore => (0.0, 1.0, 0.0, None, None),
            ForwardScalar::Coefficient(row, col) => {
                grad_coefficients[[row, col]] = 1.0;
                (0.0, 0.0, 0.0, Some(grad_coefficients.view()), None)
            }
            ForwardScalar::Fitted(row, col) => {
                grad_fitted[[row, col]] = 1.0;
                (0.0, 0.0, 0.0, None, Some(grad_fitted.view()))
            }
            ForwardScalar::Edf => (0.0, 0.0, 1.0, None, None),
        };
    gaussian_reml_multi_closed_form_backward(
        x,
        y,
        penalty,
        Some(weights),
        Some(0.85),
        grad_lambda,
        coefficient_upstream,
        fitted_upstream,
        grad_score,
        grad_edf,
    )
    .expect("analytic backward VJP")
}

fn assert_fd_close(label: &str, analytic: f64, finite_difference: f64) {
    let rel_tol = 1.0e-6_f64;
    let abs_tol = 1.0e-6_f64;
    let tol = abs_tol.max(rel_tol * analytic.abs().max(finite_difference.abs()));
    let diff = (analytic - finite_difference).abs();
    assert!(
        diff <= tol,
        "{label}: analytic={analytic:.12e}, finite_difference={finite_difference:.12e}, diff={diff:.3e}, tol={tol:.3e}"
    );
}

fn adaptive_central_difference(mut eval: impl FnMut(f64) -> f64) -> f64 {
    let steps: [f64; 5] = [1.0e-3, 5.0e-4, 2.5e-4, 1.25e-4, 6.25e-5];
    let mut best = f64::NAN;
    let mut best_delta = f64::INFINITY;
    let mut previous: Option<f64> = None;
    for h in steps {
        let d1 = (eval(h) - eval(-h)) / (2.0 * h);
        let half_h = 0.5 * h;
        let d2 = (eval(half_h) - eval(-half_h)) / (2.0 * half_h);
        let estimate: f64 = d2 + (d2 - d1) / 3.0;
        if let Some(prev) = previous {
            let delta = (estimate - prev).abs();
            if delta < best_delta {
                best_delta = delta;
                best = estimate;
            }
        } else {
            best = estimate;
        }
        previous = Some(estimate);
    }
    best
}

fn assert_backward_matches_forward_finite_difference(outputs: usize) {
    let x = finite_difference_design();
    let y = finite_difference_response(outputs);
    let penalty = finite_difference_penalty();
    let weights = finite_difference_weights();
    let targets = [
        ForwardScalar::Lambda,
        ForwardScalar::RemlScore,
        ForwardScalar::Coefficient(3, outputs - 1),
        ForwardScalar::Fitted(12, outputs - 1),
        ForwardScalar::Edf,
    ];
    for target in targets {
        let backward =
            one_hot_backward(x.view(), y.view(), penalty.view(), weights.view(), target);

        for row in 0..x.nrows() {
            for col in 0..x.ncols() {
                let eval = |delta: f64| {
                    let mut candidate = x.clone();
                    candidate[[row, col]] += delta;
                    one_hot_objective(
                        candidate.view(),
                        y.view(),
                        penalty.view(),
                        weights.view(),
                        target,
                    )
                };
                let fd = adaptive_central_difference(eval);
                assert_fd_close(
                    &format!("target={target:?} x[{row},{col}]"),
                    backward.grad_x[[row, col]],
                    fd,
                );
            }
        }

        for row in 0..y.nrows() {
            for col in 0..y.ncols() {
                let eval = |delta: f64| {
                    let mut candidate = y.clone();
                    candidate[[row, col]] += delta;
                    one_hot_objective(
                        x.view(),
                        candidate.view(),
                        penalty.view(),
                        weights.view(),
                        target,
                    )
                };
                let fd = adaptive_central_difference(eval);
                assert_fd_close(
                    &format!("target={target:?} y[{row},{col}]"),
                    backward.grad_y[[row, col]],
                    fd,
                );
            }
        }

        for row in 0..weights.len() {
            let eval = |delta: f64| {
                let mut candidate = weights.clone();
                candidate[row] += delta;
                one_hot_objective(x.view(), y.view(), penalty.view(), candidate.view(), target)
            };
            let fd = adaptive_central_difference(eval);
            assert_fd_close(
                &format!("target={target:?} weights[{row}]"),
                backward.grad_weights[row],
                fd,
            );
        }

        // ∂L/∂S over the RANGE-SPACE penalty entries. The REML objective
        // carries −½d·log|S|₊ (the pseudo-determinant over the NONZERO
        // eigenvalues), so ∂L/∂S is only a finite, FD-verifiable derivative
        // where a central ±h bump keeps S inside the PSD cone WITHOUT
        // changing its rank. A single-entry bump touching the null
        // direction violates both: the −h side drives an eigenvalue
        // slightly negative (leaves the cone → fit Err) and the +h side
        // turns the zero eigenvalue into a tiny positive one that joins
        // log|S|₊ as a −log(ε) term (a rank-change discontinuity in L).
        // The null-direction component of the analytic S-gradient is a
        // gauge convention for the null space (the L-metric pseudoinverse
        // `penalty_pinv` = L⁻ᵀ T⁺ L⁻¹), validated by algebra/consumer, not
        // FD. So restrict to the strictly-positive diagonal block (both
        // indices in 1..p for the diag([0, 0.8, 1.2, 1.7, 2.3]) fixture,
        // where S_rr > 0 and ±h stays PSD at full rank). The forward
        // consumes only `S_canon = 0.5(S + Sᵀ)` and the backward returns
        // the symmetrized gradient, so a single-entry bump of S[r, c]
        // (asymmetric) compares directly against `grad_penalty[r, c]` =
        // 0.5(G[r, c] + G[c, r]). Defensively, any entry whose largest ±h
        // probe leaves the cone is skipped (cone membership is monotone in
        // |h| here, so probing the largest step suffices).
        let null_index = 0usize; // diag([0.0, ...]) ⇒ coordinate 0 is the null direction.
        let probe_h = 1.0e-3_f64; // matches the largest adaptive_central_difference step.
        for r in 0..penalty.nrows() {
            for c in 0..penalty.ncols() {
                if r == null_index || c == null_index {
                    continue;
                }
                let eval = |delta: f64| {
                    let mut candidate = penalty.clone();
                    candidate[[r, c]] += delta;
                    one_hot_objective(
                        x.view(),
                        y.view(),
                        candidate.view(),
                        weights.view(),
                        target,
                    )
                };
                let cone_safe = {
                    let mut s_plus = penalty.clone();
                    let mut s_minus = penalty.clone();
                    s_plus[[r, c]] += probe_h;
                    s_minus[[r, c]] -= probe_h;
                    one_hot_objective_try(
                        x.view(),
                        y.view(),
                        s_plus.view(),
                        weights.view(),
                        target,
                    )
                    .is_some()
                        && one_hot_objective_try(
                            x.view(),
                            y.view(),
                            s_minus.view(),
                            weights.view(),
                            target,
                        )
                        .is_some()
                };
                if !cone_safe {
                    continue;
                }
                let fd = adaptive_central_difference(eval);
                assert_fd_close(
                    &format!("target={target:?} penalty[{r},{c}]"),
                    backward.grad_penalty[[r, c]],
                    fd,
                );
            }
        }
    }
}

#[test]
fn scalar_backward_matches_forward_finite_difference_for_all_x_y_and_weight_entries() {
    assert_backward_matches_forward_finite_difference(1);
}

#[test]
fn multi_output_backward_matches_forward_finite_difference_for_all_x_y_and_weight_entries() {
    assert_backward_matches_forward_finite_difference(3);
}

// #3366: an identified model whose weighted Gram `XᵀWX` is singular — more
// coefficients than rows, or a column the data never see — is resolved
// exactly through the penalty pencil. These fixtures pin the reduced cache
// against a dense evaluation of the SAME REML objective on the full,
// positive-definite `H = XᵀWX + λS`.

fn wide_design_3366() -> (Array2<f64>, Array2<f64>, Array2<f64>, Array1<f64>) {
    let (n, p) = (9usize, 12usize);
    let x = Array2::from_shape_fn((n, p), |(i, j)| {
        let t = i as f64 / (n - 1) as f64;
        let knot = j as f64 / (p - 1) as f64;
        (-(t - knot).powi(2) / 0.045).exp() + 0.05 * ((i + 2 * j) as f64).sin()
    });
    let y = Array2::from_shape_fn((n, 1), |(i, _)| {
        let t = i as f64 / (n - 1) as f64;
        (2.3 * t).sin() + 0.4 * (11.0 * t + 0.7).sin()
    });
    let w = Array1::from_shape_fn(n, |i| 1.0 + 0.2 * (0.9 * i as f64).cos());
    (x, y, gam_linalg_test_support::coefficient_difference_penalty(p, 2), w)
}

fn zero_column_design_3366() -> (Array2<f64>, Array2<f64>, Array2<f64>, Array1<f64>) {
    let n = 24usize;
    let mut x = Array2::from_shape_fn((n, 7), |(i, j)| {
        let t = (i as f64 - 11.5) / 12.0;
        t.powi(j as i32) + 0.03 * ((3 * i + j) as f64).cos()
    });
    x.column_mut(3).fill(0.0);
    let y = Array2::from_shape_fn((n, 1), |(i, _)| {
        let t = (i as f64 - 11.5) / 12.0;
        0.3 + 0.8 * t - 0.5 * t * t + 0.15 * (9.0 * t).sin()
    });
    let w = Array1::from_shape_fn(n, |i| 1.0 + 0.1 * (0.5 * i as f64).sin());
    (x, y, gam_linalg_test_support::coefficient_difference_penalty(7, 2), w)
}

struct DenseRemlReference {
    score: f64,
    coefficients: Array1<f64>,
    inverse_hessian: Array2<f64>,
    edf: f64,
}

/// The REML objective the evaluator implements, formed directly on the
/// full `H = XᵀWX + λS` (positive definite for an identified model) and
/// the penalty pseudo-determinant `log|λS|₊`.
fn dense_reml_reference(
    x: ArrayView2<'_, f64>,
    y: ArrayView1<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    w: ArrayView1<'_, f64>,
    rho: f64,
) -> DenseRemlReference {
    let lambda = rho.exp();
    let xtwx = dense_xt_diag_x(x, w);
    let h = &xtwx + &(penalty.to_owned() * lambda);
    let (h_eig, h_vec) = h.eigh(Side::Lower).expect("dense H eigendecomposition");
    assert!(h_eig.iter().all(|&e| e > 0.0), "fixture H must be positive definite");
    let inverse_hessian =
        h_vec.dot(&Array2::from_diag(&h_eig.mapv(f64::recip))).dot(&h_vec.t());
    let xtwy = x.t().dot(&(&w * &y));
    let coefficients = inverse_hessian.dot(&xtwy);
    let residual = &y - &x.dot(&coefficients);
    let dp = (&w * &residual * &residual).sum()
        + lambda * coefficients.dot(&penalty.dot(&coefficients));
    let (s_eig, _) = penalty.to_owned().eigh(Side::Lower).expect("penalty eigh");
    let s_max = s_eig.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
    let positive: Vec<f64> = s_eig.iter().copied().filter(|&e| e > 1.0e-9 * s_max).collect();
    let logdet_s = positive.iter().map(|e| e.ln()).sum::<f64>() + positive.len() as f64 * rho;
    let n_pos = w.iter().filter(|&&v| v > 0.0).count();
    let nu = (n_pos - (x.ncols() - positive.len())) as f64;
    let logdet_h = h_eig.iter().map(|e| e.ln()).sum::<f64>();
    // The observation measure: a prior weight is a precision, so the
    // Gaussian density carries `−½ Σ log wᵢ` over the rows it counts.
    let log_weights = w.iter().filter(|&&v| v > 0.0).map(|v| v.ln()).sum::<f64>();
    let score = 0.5 * (logdet_h - logdet_s)
        + 0.5 * nu * (1.0 + (2.0 * std::f64::consts::PI * dp / nu).ln())
        - 0.5 * log_weights;
    let edf = (&inverse_hessian * &xtwx).sum();
    DenseRemlReference { score, coefficients, inverse_hessian, edf }
}

fn assert_rank_deficient_fit_matches_dense_reference(
    label: &str,
    x: ArrayView2<'_, f64>,
    y: ArrayView2<'_, f64>,
    penalty: ArrayView2<'_, f64>,
    w: ArrayView1<'_, f64>,
) {
    let fit = gaussian_reml_multi_closed_form(x, y, penalty, Some(w), None)
        .unwrap_or_else(|err| panic!("{label}: identified singular-Gram fit refused: {err}"));
    let p = x.ncols();
    let data_rank = fit.cache.coefficient_basis.ncols();
    assert!(data_rank < p, "{label}: fixture must have a singular Gram");
    assert_eq!(fit.cache.data_null_basis.dim(), (p, p - data_rank), "{label}");

    let dense = dense_reml_reference(x, y.column(0), penalty, w, fit.rho);
    let scale = 1.0 + dense.score.abs();
    assert!(
        (fit.reml_score - dense.score).abs() <= 1.0e-9 * scale,
        "{label}: score {:.15e} vs dense {:.15e}",
        fit.reml_score,
        dense.score
    );
    let beta_scale = dense.coefficients.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
    for j in 0..p {
        assert!(
            (fit.coefficients[[j, 0]] - dense.coefficients[j]).abs() <= 1.0e-8 * beta_scale,
            "{label}: beta[{j}] {:.12e} vs dense {:.12e}",
            fit.coefficients[[j, 0]],
            dense.coefficients[j]
        );
    }
    assert!(
        (fit.edf - dense.edf).abs() <= 1.0e-9 * (1.0 + dense.edf),
        "{label}: edf {} vs dense {}",
        fit.edf,
        dense.edf
    );
    let inverse = fit.cache.inverse_hessian(fit.lambda).expect("cache inverse Hessian");
    let inv_scale = dense.inverse_hessian.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
    for ((i, j), &value) in inverse.indexed_iter() {
        assert!(
            (value - dense.inverse_hessian[[i, j]]).abs() <= 1.0e-9 * inv_scale,
            "{label}: H^-1[{i},{j}] {value:.12e} vs dense {:.12e}",
            dense.inverse_hessian[[i, j]]
        );
    }
    // The selected ρ is the dense objective's stationary point, and the
    // reported ρ-gradient is the dense objective's slope there.
    let dense_slope = adaptive_central_difference(|delta| {
        dense_reml_reference(x, y.column(0), penalty, w, fit.rho + delta).score
    });
    assert_fd_close(&format!("{label}: reml_grad_rho"), fit.reml_grad_rho, dense_slope);
    assert!(dense_slope.abs() <= 1.0e-6, "{label}: dense slope {dense_slope:.3e} at rho-hat");
}

#[test]
fn more_coefficients_than_rows_matches_the_dense_pencil_reml_3366() {
    let (x, y, s, w) = wide_design_3366();
    assert_rank_deficient_fit_matches_dense_reference(
        "p>n",
        x.view(),
        y.view(),
        s.view(),
        w.view(),
    );
}

#[test]
fn a_column_the_data_never_see_matches_the_dense_pencil_reml_3366() {
    let (x, y, s, w) = zero_column_design_3366();
    assert_rank_deficient_fit_matches_dense_reference(
        "zero column",
        x.view(),
        y.view(),
        s.view(),
        w.view(),
    );
}

#[test]
fn a_penalty_blind_to_the_data_null_space_is_still_refused_3366() {
    // The zero column is identified only through the penalty; a penalty
    // that does not touch it leaves that coefficient unidentified.
    let (x, y, _, w) = zero_column_design_3366();
    let mut s = gam_linalg_test_support::coefficient_difference_penalty(7, 2);
    s.row_mut(3).fill(0.0);
    s.column_mut(3).fill(0.0);
    assert!(matches!(
        gaussian_reml_multi_closed_form(x.view(), y.view(), s.view(), Some(w.view()), None),
        Err(EstimationError::ModelIsUnidentified { .. })
    ));
}

#[test]
fn wide_design_backward_matches_forward_finite_difference_3366() {
    // Directional derivatives along dense perturbations of every entry of
    // X, y and the weights at once: `⟨∂f/∂X, V⟩` against the central
    // difference of `f(X + hV)`, so no entry of the VJP escapes the check.
    let (x, y, penalty, weights) = wide_design_3366();
    let x_direction =
        Array2::from_shape_fn(x.dim(), |(i, j)| ((3 * i + 7 * j) as f64 * 0.61).sin());
    let y_direction = Array2::from_shape_fn(y.dim(), |(i, _)| (1.3 * i as f64 + 0.2).cos());
    let w_direction = Array1::from_shape_fn(weights.len(), |i| 0.3 * (0.8 * i as f64).sin());
    let targets = [
        ForwardScalar::Lambda,
        ForwardScalar::RemlScore,
        ForwardScalar::Coefficient(5, 0),
        ForwardScalar::Fitted(4, 0),
        ForwardScalar::Edf,
    ];
    for target in targets {
        let backward =
            one_hot_backward(x.view(), y.view(), penalty.view(), weights.view(), target);
        let fd_x = adaptive_central_difference(|delta| {
            let candidate = &x + &(&x_direction * delta);
            one_hot_objective(candidate.view(), y.view(), penalty.view(), weights.view(), target)
        });
        assert_fd_close(
            &format!("p>n target={target:?} X direction"),
            (&backward.grad_x * &x_direction).sum(),
            fd_x,
        );
        let fd_y = adaptive_central_difference(|delta| {
            let candidate = &y + &(&y_direction * delta);
            one_hot_objective(x.view(), candidate.view(), penalty.view(), weights.view(), target)
        });
        assert_fd_close(
            &format!("p>n target={target:?} y direction"),
            (&backward.grad_y * &y_direction).sum(),
            fd_y,
        );
        let fd_w = adaptive_central_difference(|delta| {
            let candidate = &weights + &(&w_direction * delta);
            one_hot_objective(x.view(), y.view(), penalty.view(), candidate.view(), target)
        });
        assert_fd_close(
            &format!("p>n target={target:?} weight direction"),
            backward.grad_weights.dot(&w_direction),
            fd_w,
        );
    }
}

#[test]
fn backward_vjp_matches_finite_difference() {
    let x = array![
        [1.0, -1.0, 0.2],
        [1.0, -0.3, -0.1],
        [1.0, 0.2, 0.4],
        [1.0, 0.8, 0.1],
        [1.0, 1.4, 0.5],
        [1.0, 2.0, 0.9],
    ];
    let y = array![
        [0.1, -0.2],
        [0.2, 0.1],
        [0.7, 0.0],
        [1.1, 0.3],
        [1.8, 0.9],
        [2.4, 1.4],
    ];
    let weights = array![1.0, 0.9, 1.1, 1.2, 0.8, 1.3];
    let penalty = array![[0.0, 0.0, 0.0], [0.0, 1.0, 0.2], [0.0, 0.2, 1.7]];
    let upstream_coefficients = array![[0.2, -0.1], [0.05, 0.03], [-0.04, 0.07]];
    let upstream_fitted = array![
        [0.01, -0.02],
        [0.03, 0.01],
        [-0.01, 0.02],
        [0.04, -0.03],
        [0.02, 0.05],
        [-0.02, 0.01],
    ];
    let upstream_lambda = 0.17;
    let upstream_score = -0.11;

    let backward = gaussian_reml_multi_closed_form_backward(
        x.view(),
        y.view(),
        penalty.view(),
        Some(weights.view()),
        Some(0.8),
        upstream_lambda,
        Some(upstream_coefficients.view()),
        Some(upstream_fitted.view()),
        upstream_score,
        0.0,
    )
    .expect("backward VJP");

    let objective = |x_eval: &Array2<f64>, y_eval: &Array2<f64>, w_eval: &Array1<f64>| {
        let fit = gaussian_reml_multi_closed_form_with_cache(
            x_eval.view(),
            y_eval.view(),
            penalty.view(),
            Some(w_eval.view()),
            Some(0.8),
            None,
        )
        .expect("fit for objective");
        upstream_lambda * fit.lambda
            + upstream_score * fit.reml_score
            + (&fit.coefficients * &upstream_coefficients).sum()
            + (&fit.fitted * &upstream_fitted).sum()
    };
    let eps = 1.0e-6;
    assert!(objective(&x, &y, &weights).is_finite());

    let mut x_plus = x.clone();
    let mut x_minus = x.clone();
    x_plus[[3, 2]] += eps;
    x_minus[[3, 2]] -= eps;
    let fd_x =
        (objective(&x_plus, &y, &weights) - objective(&x_minus, &y, &weights)) / (2.0 * eps);
    assert!(
        (fd_x - backward.grad_x[[3, 2]]).abs() <= 2.0e-4,
        "grad_x mismatch: analytic={} fd={}",
        backward.grad_x[[3, 2]],
        fd_x
    );

    let mut y_plus = y.clone();
    let mut y_minus = y.clone();
    y_plus[[4, 1]] += eps;
    y_minus[[4, 1]] -= eps;
    let fd_y =
        (objective(&x, &y_plus, &weights) - objective(&x, &y_minus, &weights)) / (2.0 * eps);
    assert!(
        (fd_y - backward.grad_y[[4, 1]]).abs() <= 2.0e-4,
        "grad_y mismatch: analytic={} fd={}",
        backward.grad_y[[4, 1]],
        fd_y
    );

    let mut w_plus = weights.clone();
    let mut w_minus = weights.clone();
    w_plus[2] += eps;
    w_minus[2] -= eps;
    let fd_w = (objective(&x, &y, &w_plus) - objective(&x, &y, &w_minus)) / (2.0 * eps);
    assert!(
        (fd_w - backward.grad_weights[2]).abs() <= 2.0e-4,
        "grad_weight mismatch: analytic={} fd={}",
        backward.grad_weights[2],
        fd_w
    );

    // Combined-seed ∂L/∂S spot-check: perturb individual penalty entries with
    // x/y/w held at base, under mixed (λ, score, β, fitted) seeds. The penalty
    // [[0,0,0],[0,1,0.2],[0,0.2,1.7]] is nullity 1 (coordinate 0 is the null
    // direction); ∂L/∂S is FD-verifiable only on the strictly-positive
    // RANGE block (indices 1,2), where a central ±h bump keeps S PSD at full
    // rank. Null-touching entries (any index 0) are non-FD-verifiable — the
    // −½d·log|S|₊ pseudo-determinant term makes L either cone-leaving or
    // rank-change-discontinuous there (see the exhaustive S loop above). A
    // single-entry asymmetric bump of S[r, c] compares directly to
    // grad_penalty[[r, c]] = 0.5(G[r,c] + G[c,r]), exercising the backward
    // symmetrization.
    let objective_s = |s_eval: &Array2<f64>| {
        let fit = gaussian_reml_multi_closed_form_with_cache(
            x.view(),
            y.view(),
            s_eval.view(),
            Some(weights.view()),
            Some(0.8),
            None,
        )
        .expect("fit for penalty objective");
        upstream_lambda * fit.lambda
            + upstream_score * fit.reml_score
            + (&fit.coefficients * &upstream_coefficients).sum()
            + (&fit.fitted * &upstream_fitted).sum()
    };
    // (1,1) full-rank diagonal; (1,2) pure off-diagonal between two penalized
    // directions; (2,2) full-rank diagonal. All in the strictly-positive
    // range block, so ±h stays PSD at full rank.
    for (r, c) in [(1usize, 1usize), (1, 2), (2, 2)] {
        let mut s_plus = penalty.clone();
        let mut s_minus = penalty.clone();
        s_plus[[r, c]] += eps;
        s_minus[[r, c]] -= eps;
        let fd_s = (objective_s(&s_plus) - objective_s(&s_minus)) / (2.0 * eps);
        assert!(
            (fd_s - backward.grad_penalty[[r, c]]).abs() <= 2.0e-4,
            "grad_penalty[{r},{c}] mismatch: analytic={} fd={}",
            backward.grad_penalty[[r, c]],
            fd_s
        );
    }
}

#[test]
fn batched_eigen_cache_matches_per_fit_build() {
    // Three K=3 problems sharing the same penalty matrix. The batched
    // pipeline must produce caches that are bit-exact identical to what
    // the per-fit `gaussian_reml_eigen_cache_from_xtwx` builder produces,
    // regardless of whether the GPU batched Cholesky kicks in or the
    // helper falls through to per-fit Cholesky.
    let xtwx_a = array![[4.0, 1.0], [1.0, 3.0]];
    let xtwx_b = array![[2.5, -0.5], [-0.5, 1.7]];
    let xtwx_c = array![[7.2, 0.3], [0.3, 5.1]];
    let penalty = array![[0.0, 0.0], [0.0, 1.0]];

    let batched = build_gaussian_reml_eigen_cache_batched(
        vec![xtwx_a.clone(), xtwx_b.clone(), xtwx_c.clone()],
        penalty.view(),
        None,
    );
    assert_eq!(batched.len(), 3);

    for (xtwx, batched_cache) in [&xtwx_a, &xtwx_b, &xtwx_c].into_iter().zip(batched.iter()) {
        let single = gaussian_reml_eigen_cache_from_xtwx(xtwx.clone(), penalty.view(), None)
            .expect("per-fit cache");
        let batched_cache = batched_cache.as_ref().expect("batched cache");
        assert_eq!(batched_cache.penalty_rank, single.penalty_rank);
        assert_eq!(batched_cache.nullity, single.nullity);
        assert_eq!(batched_cache.xtwx_fingerprint, single.xtwx_fingerprint);
        assert_eq!(
            batched_cache.penalty_fingerprint,
            single.penalty_fingerprint
        );
        assert!((batched_cache.logdet_xtwx - single.logdet_xtwx).abs() <= 1.0e-12);
        assert!(
            (batched_cache.logdet_penalty_positive - single.logdet_penalty_positive).abs()
                <= 1.0e-12
        );
        for (a, b) in batched_cache
            .penalty_eigenvalues
            .iter()
            .zip(single.penalty_eigenvalues.iter())
        {
            assert!((a - b).abs() <= 1.0e-12);
        }
        for ((a, b), _) in batched_cache
            .coefficient_basis
            .iter()
            .zip(single.coefficient_basis.iter())
            .zip(0..)
        {
            assert!((a - b).abs() <= 1.0e-12);
        }
    }
}

#[test]
fn batched_eigen_cache_rejects_singular_gram_instead_of_ridging_it() {
    // #3090: a Gram whose Cholesky fails used to be retried at
    // `X'WX + δI` for a geometric δ schedule, and the cache of that
    // different model came back as `Ok`. Its `logdet_xtwx` is then the log
    // of the invented ridge, not of the data. The Gram-only batched path
    // has no design to rank-reveal, so it must refuse a singular Gram
    // rather than invent a ridge, and its well-posed siblings must be
    // unaffected. (The design-based builder resolves an identified
    // singular Gram exactly through the penalty pencil, #3366; with a
    // penalty that vanishes on null(X) the design is unidentified and it
    // refuses too.)
    let singular = array![[1.0, 1.0], [1.0, 1.0]];
    let regular = array![[4.0, 1.0], [1.0, 3.0]];
    let penalty = array![[0.0, 0.0], [0.0, 1.0]];
    let design = array![[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]];
    let blind_penalty = array![[1.0, 1.0], [1.0, 1.0]];
    assert!(matches!(
        build_gaussian_reml_eigen_cache_with_nullspace_dim(
            design.view(), blind_penalty.view(), None, None,
        ),
        Err(EstimationError::ModelIsUnidentified { .. })
    ));

    let batched = build_gaussian_reml_eigen_cache_batched(
        vec![singular.clone(), regular.clone()],
        penalty.view(),
        None,
    );
    assert_eq!(batched.len(), 2);
    match &batched[0] {
        Err(EstimationError::ModelIsUnidentified { .. }) => {}
        Err(other) => panic!("singular Gram gave the wrong error: {other}"),
        Ok(cache) => panic!(
            "singular Gram produced a cache with logdet_xtwx={:.6e}",
            cache.logdet_xtwx
        ),
    }
    let regular_cache = batched[1].as_ref().expect("regular Gram factors");
    assert!((regular_cache.logdet_xtwx - 11.0_f64.ln()).abs() <= 1.0e-12);
    assert!(matches!(
        gaussian_reml_eigen_cache_from_xtwx(singular, penalty.view(), None),
        Err(EstimationError::ModelIsUnidentified { .. })
    ));
}

/// Deterministic linear-congruential generator (Knuth/MMIX constants) so the
/// enumeration stress tests are fully reproducible — no time/thread seeding.
struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Self {
        Lcg(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }
}

/// Synthetic eigen-cache with identity bases (the enumerator only reads
/// `penalty_eigenvalues`, `penalty_rank`, `nullity` and the additive logdet
/// constants), so tests can drive `evaluate_reml_parts` /
/// `reml_deriv_enclosure` directly from a spectrum.
fn synthetic_cache(eigs: &[f64]) -> GaussianRemlEigenCache {
    let n = eigs.len();
    // The SAME range/null predicate the cache builder uses to define
    // `penalty_rank` and every consumer uses to read the spectrum (#2740);
    // a fixture that counted its own rank under `δ > 0.0` would hand the
    // objective a sum and an offset populated by two different rules.
    let tolerance = penalty_range_tolerance(ArrayView1::from(eigs));
    let rank = eigs.iter().filter(|&&delta| delta > tolerance).count();
    GaussianRemlEigenCache {
        penalty_eigenvalues: Array1::from(eigs.to_vec()),
        eigenvectors: Array2::eye(n),
        coefficient_basis: Array2::eye(n),
        data_null_basis: Array2::zeros((n, 0)),
        xtwx_fingerprint: 0,
        penalty_fingerprint: 0,
        logdet_xtwx: 0.0,
        logdet_penalty_positive: 0.0,
        penalty_rank: rank,
        nullity: n - rank,
    }
}

/// One-mode profiled REML has an analytic stationary point. With
/// `q = c²`, irreducible residual `r`, residual dof `n`, and `t = λδ`,
///
/// `dp(t) = r + q t/(1+t)` and `V'(rho)=0`
/// iff `t = r / ((n-1)q-r)`.
///
/// This pins the objective actually implemented here (dispersion profiled
/// at every rho), not the fixed-sigma surrogate proposed in #2312.
#[test]
fn profiled_one_mode_certificate_matches_analytic_root_and_ignores_seed_as_candidate() {
    let delta = 4.0;
    let q = 2.0;
    let irreducible_residual = 3.0;
    let n_effective = 10usize;
    let cache = synthetic_cache(&[delta]);
    let ywy = array![q + irreducible_residual];
    let unpenalized_residual = array![irreducible_residual];
    let projected = array![[q]];
    let eval = |rho: f64| {
        evaluate_reml_parts(
            &cache,
            ywy.view(),
            unpenalized_residual.view(),
            projected.view(),
            n_effective,
            1,
            rho,
        )
    };
    let enclose = |a: f64, b: f64| {
        reml_deriv_enclosure(
            &cache,
            unpenalized_residual.view(),
            projected.view(),
            n_effective,
            1,
            a,
            b,
        )
    };
    let expected_t =
        irreducible_residual / (((n_effective - 1) as f64) * q - irreducible_residual);
    let expected_rho = (expected_t / delta).ln();
    let mut roots = Vec::new();
    // Scoped so the visitor's mutable borrow of `roots` ends before the
    // assertions below read it.
    let selection = {
        let mut collect_root = |root: StationaryRoot, _: &ObjectiveEval| roots.push(root);
        enumerate_and_select_rho(
            &eval,
            &enclose,
            Some(-20.0),
            cache.resolvability_rho_domain(),
            Some(&mut collect_root),
        )
        .expect("profile certificate")
    };

    assert_eq!(roots.len(), 1, "unexpected stationary set");
    assert!(
        roots[0].bracket[0] <= expected_rho && expected_rho <= roots[0].bracket[1],
        "analytic root {expected_rho} outside certified bracket {:?}",
        roots[0].bracket
    );
    assert!(
        (selection.rho - expected_rho).abs()
            <= RHO_BRACKET_RESOLUTION * (1.0 + expected_rho.abs()),
        "selected rho {} differs from analytic profiled root {expected_rho}",
        selection.rho
    );
    assert_ne!(
        selection.rho.to_bits(),
        (-20.0_f64).to_bits(),
        "a nonstationary warm hint must never enter the objective argmin"
    );
}

#[test]
fn unresolved_stationary_structure_is_a_typed_refusal() {
    let eval = |rho: f64| ObjectiveEval {
        cost: rho * rho,
        grad: 2.0 * rho,
        hess: 2.0,
        edf: 0.0,
        // An analytic fixture: its cost is exact by construction.
        cost_roundoff: 0.0,
        hess_roundoff: 0.0,
    };
    // Deliberately uninformative but endpoint-valid enclosures force the
    // resolution-floor branch without an expensive production-depth tree.
    let enclose = |_: f64, _: f64| (Interval::entire(), Interval::entire());
    let error = enumerate_and_select_rho_with_controls(
        eval,
        enclose,
        None,
        ProfileSearchControls {
            lower: -1.0,
            upper: 1.0,
            resolution: 0.25,
            max_depth: 0,
        },
        None,
    )
    .expect_err("ambiguous stationary structure must refuse");
    assert!(matches!(error, EstimationError::RemlDidNotConverge { .. }));
}

#[test]
fn profiled_modal_evaluation_is_finite_beyond_exp_range() {
    let cache = synthetic_cache(&[4.0]);
    let ywy = array![5.0];
    let unpenalized_residual = array![3.0];
    let projected = array![[2.0]];
    for rho in [-1_000.0, 1_000.0] {
        let mode = modal_kernels(rho, 4.0);
        assert!(mode.log_one_plus_t.is_finite());
        assert!(mode.u.is_finite());
        assert!(mode.v.is_finite());
        assert!(mode.w.is_finite());
        assert!(mode.k.is_finite());
        let value = evaluate_reml_parts(
            &cache,
            ywy.view(),
            unpenalized_residual.view(),
            projected.view(),
            10,
            1,
            rho,
        );
        assert!(value.cost.is_finite(), "non-finite cost at rho={rho}");
        assert!(value.grad.is_finite(), "non-finite gradient at rho={rho}");
        assert!(value.hess.is_finite(), "non-finite Hessian at rho={rho}");
    }
}

/// The selected representative must have cost no larger than every isolated
/// stationary representative and both finite-window endpoints.
#[test]
fn selected_rho_beats_every_certified_profile_candidate() {
    let mut rng = Lcg::new(0x9911_7733_5522_0044);
    for _case in 0..40 {
        let n_eig = 2 + (rng.next_u64() % 4) as usize;
        let eigs: Vec<f64> = (0..n_eig).map(|_| rng.range(-5.0, 6.0).exp()).collect();
        let cache = synthetic_cache(&eigs);
        let c2: Vec<f64> = (0..n_eig)
            .map(|_| {
                let v = rng.range(0.0, 2.5);
                v * v
            })
            .collect();
        let sum_c2: f64 = c2.iter().sum();
        let prs = Array2::from_shape_vec((n_eig, 1), c2).unwrap();
        let residual = rng.range(0.05, 2.0);
        let unpenalized_residual = Array1::from(vec![residual]);
        let ywy = Array1::from(vec![sum_c2 + residual]);
        let n_eff = 80usize;
        let n_out = 1usize;

        let eval = |rho: f64| {
            evaluate_reml_parts(
                &cache,
                ywy.view(),
                unpenalized_residual.view(),
                prs.view(),
                n_eff,
                n_out,
                rho,
            )
        };
        let enclose = |a: f64, b: f64| {
            reml_deriv_enclosure(
                &cache,
                unpenalized_residual.view(),
                prs.view(),
                n_eff,
                n_out,
                a,
                b,
            )
        };
        let mut roots = Vec::new();
        let selection = {
            let mut collect_rho =
                |root: StationaryRoot, _: &ObjectiveEval| roots.push(root.rho);
            enumerate_and_select_rho(
                &eval,
                &enclose,
                None,
                cache.resolvability_rho_domain(),
                Some(&mut collect_rho),
            )
            .unwrap()
        };
        let selected = selection.rho;
        let selected_cost = eval(selected).cost;
        let tol = 1.0e-8 * (1.0 + selected_cost.abs());

        for &r in &roots {
            assert!(selected_cost <= eval(r).cost + tol);
        }
        assert!(selected_cost <= eval(gam_problem::LOG_STRENGTH_MIN).cost + tol);
        assert!(selected_cost <= eval(gam_problem::LOG_STRENGTH_MAX).cost + tol);
    }
}

#[test]
fn backward_from_fit_matches_backward_with_refit() {
    // The Task 3 state round-trip in pyffi calls `_from_fit`; that path
    // must be numerically identical to the refitting `_backward` entry
    // when fed the same forward result. This guards the optimization
    // against drift when either path is touched.
    let x = array![[1.0, -0.9], [1.0, -0.4], [1.0, 0.1], [1.0, 0.6], [1.0, 1.1],];
    let y = array![[0.2, -0.1], [0.4, 0.1], [0.7, 0.3], [1.0, 0.5], [1.5, 0.8]];
    let penalty = array![[0.0, 0.0], [0.0, 1.5]];
    let weights = array![1.05, 0.95, 1.01, 0.99, 1.03];

    let refit = gaussian_reml_multi_closed_form_backward(
        x.view(),
        y.view(),
        penalty.view(),
        Some(weights.view()),
        Some(0.85),
        0.2,
        None,
        None,
        -0.1,
        0.0,
    )
    .expect("refit backward");

    let fit = gaussian_reml_multi_closed_form_with_cache(
        x.view(),
        y.view(),
        penalty.view(),
        Some(weights.view()),
        Some(0.85),
        None,
    )
    .expect("forward fit");
    let from_fit = gaussian_reml_multi_closed_form_backward_from_fit(
        x.view(),
        y.view(),
        penalty.view(),
        Some(weights.view()),
        &fit,
        0.2,
        None,
        None,
        -0.1,
        0.0,
    )
    .expect("from_fit backward");

    for (a, b) in refit.grad_x.iter().zip(from_fit.grad_x.iter()) {
        assert!((a - b).abs() <= 1.0e-12);
    }
    for (a, b) in refit.grad_y.iter().zip(from_fit.grad_y.iter()) {
        assert!((a - b).abs() <= 1.0e-12);
    }
    for (a, b) in refit.grad_weights.iter().zip(from_fit.grad_weights.iter()) {
        assert!((a - b).abs() <= 1.0e-12);
    }
}

/// Flat outer curvature disables only the implicit smoothing-root channel.
/// The coefficient solve and the explicit score derivatives remain live;
/// a batch must differentiate the same function as a scalar call.
#[test]
fn backward_preserves_explicit_derivatives_when_rho_curvature_is_flat() {
    // Small, full-rank S with a moderately-conditioned X. The exact
    // numbers don't matter; what matters is that we then force the
    // ill-conditioned gate to fire.
    let x = array![
        [1.0, -1.0, 0.5],
        [1.0, -0.5, 0.2],
        [1.0, 0.0, -0.1],
        [1.0, 0.5, 0.3],
        [1.0, 1.0, 0.8],
        [1.0, 1.5, 1.1],
        [1.0, 2.0, 1.5],
        [1.0, 2.5, 2.0],
        [1.0, 3.0, 2.6],
        [1.0, 3.5, 3.1],
    ];
    let y = array![
        [0.1],
        [0.3],
        [0.4],
        [0.7],
        [1.0],
        [1.5],
        [2.0],
        [2.7],
        [3.3],
        [4.0]
    ];
    // Full-rank S to keep the forward well-posed.
    let penalty = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    let mut fit =
        gaussian_reml_multi_closed_form(x.view(), y.view(), penalty.view(), None, Some(0.0))
            .expect("forward fit must succeed for well-posed input");
    // Force the ill-conditioned gate to fire by zeroing the REML
    // Hessian w.r.t. rho — this is exactly what happens in production
    // when `λ` saturates to 1e10+ and `d²ℓ/dρ² → 0`.
    fit.reml_hess_rho = 0.0;

    let result = gaussian_reml_multi_closed_form_backward_from_fit(
        x.view(),
        y.view(),
        penalty.view(),
        None,
        &fit,
        // Nonzero upstreams to force the backward to actually try to
        // populate gradients (rather than short-circuit on zero seeds).
        1.0,
        None,
        None,
        1.0,
        1.0,
    )
    .expect("the coefficient Hessian remains positive definite");

    assert_eq!(result.grad_x.dim(), (x.nrows(), x.ncols()));
    assert_eq!(result.grad_y.dim(), (y.nrows(), y.ncols()));
    assert_eq!(result.grad_penalty.dim(), (x.ncols(), x.ncols()));
    assert_eq!(result.grad_weights.dim(), x.nrows());
    for v in result.grad_x.iter() {
        assert!(v.is_finite(), "grad_x must be finite, got {v}");
    }
    for v in result.grad_y.iter() {
        assert!(v.is_finite(), "grad_y must be finite, got {v}");
    }
    for v in result.grad_penalty.iter() {
        assert!(v.is_finite(), "grad_penalty must be finite, got {v}");
    }
    for v in result.grad_weights.iter() {
        assert!(v.is_finite(), "grad_weights must be finite, got {v}");
    }
    assert!(result.grad_y.iter().any(|value| value.abs() > 1e-6));
    let problem = GaussianRemlMultiBackwardProblem {
        x: x.view(),
        y: y.view(),
        weights: None,
        fit: &fit,
        grad_lambda: 1.0,
        grad_coefficients: None,
        grad_fitted: None,
        grad_reml_score: 1.0,
        grad_edf: 1.0,
    };
    let batch = gaussian_reml_multi_closed_form_backward_batch(&[problem], penalty.view());
    let batch = batch[0]
        .as_ref()
        .expect("batch derivative must remain available");
    for (single, batched) in result.grad_y.iter().zip(batch.grad_y.iter()) {
        assert!((single - batched).abs() < 1e-12);
    }
    for (single, batched) in result.grad_x.iter().zip(batch.grad_x.iter()) {
        assert!((single - batched).abs() < 1e-12);
    }
}
