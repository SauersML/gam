#![cfg(test)]
//! The rows of the likelihood: the logarithms they are made of for every link, and the rows with a
//! link wiggle, a time wiggle or both.

use super::*;

/// Every link a row can have: the ones with a closed form of their own, and those whose
/// logarithms are taken of their derivatives.
fn residual_links() -> Vec<InverseLink> {
    let blended = MixtureLinkSpec {
        components: vec![LinkComponent::Probit, LinkComponent::Logit, LinkComponent::Cauchit],
        initial_rho: array![0.4, -0.3],
    };
    let standard = [
        StandardLink::Identity,
        StandardLink::Probit,
        StandardLink::Logit,
        StandardLink::CLogLog,
        StandardLink::LogLog,
        StandardLink::Cauchit,
    ];
    let mut links: Vec<InverseLink> = standard.map(InverseLink::Standard).into();
    links.push(beta_logistic([0.05, 0.1]));
    links.push(InverseLink::Mixture(state_fromspec(&blended).expect("a mixture")));
    links
}

/// Each entry of `log S` and of `log f` is the slope of the one above it, through the fifth
/// derivative and for every link. The identity link's support ends at one, and next to that the
/// slope of a step this long is no measure.
#[test]
fn each_log_derivative_is_the_slope_of_the_one_above_it_932() {
    let h = 1.0e-3;
    for link in residual_links() {
        for log in [LinkLog::Survival, LinkLog::Density] {
            for eta in [-0.8, -0.2, 0.4, 0.8] {
                let jet = |step: f64| log.jet(&link, eta + step * h).expect("a log jet");
                let [here, plus, minus, plus2, minus2] = [0.0, 1.0, -1.0, 2.0, -2.0].map(jet);
                for k in 0..5 {
                    let slope =
                        (8.0 * (plus[k] - minus[k]) - (plus2[k] - minus2[k])) / (12.0 * h);
                    let band = 1.0e-7 * slope.abs().max(1.0);
                    assert!(
                        (here[k + 1] - slope).abs() <= band,
                        "{link:?} {log:?} derivative {} at {eta}: {:.12e} against {slope:.12e}",
                        k + 1,
                        here[k + 1]
                    );
                }
            }
        }
    }
}

/// A Hessian that is asked for in the scale `exp(−L)` is the plain one times that factor,
/// for an event, a survivor and a row from the origin alike: the determinant is taken back
/// to the plain scale by `p·L`.
#[test]
fn a_rescaled_hessian_is_the_plain_one_times_its_factor() {
    let entry_active = Arc::from([true, true, false]);
    let cloglog = InverseLink::Standard(StandardLink::CLogLog);
    let family = Family { entry_active, ..family(cloglog) };
    let dynamic = family
        .build_dynamic_geometry(&states_at(&family, &array![0.35, 0.3, -0.1]))
        .expect("the indices");
    let hessian = |log_scale: f64| {
        family
            .derivatives_at(&dynamic, log_scale)
            .and_then(|loss| loss.hessian())
            .expect("the joint Hessian")
    };
    let (plain, scaled) = (hessian(0.0), hessian(1.5));
    let factor = (-1.5_f64).exp();
    for (scaled, plain) in scaled.iter().zip(&plain) {
        let band = 1.0e-13 * plain.abs().max(1.0);
        assert!((scaled - factor * plain).abs() <= band, "{scaled:e} against {factor}·{plain:e}");
    }
}

/// Knots that hold every index of the test families in one interval, for wiggles of degree
/// five: every derivative that a row reads is there, and none of them is zero.
const WIGGLE_DEGREE: usize = 5;

fn wiggle_knots() -> Array1<f64> {
    [-2.5; WIGGLE_DEGREE + 1].into_iter().chain([3.2; WIGGLE_DEGREE + 1]).collect()
}

/// The wiggle's basis and its first three derivatives at one index, a matrix of one row each.
fn wiggle_basis_at(index: f64) -> [Array2<f64>; 4] {
    survival_wiggle_derivatives(array![index].view(), &wiggle_knots(), WIGGLE_DEGREE)
        .expect("a wiggle's basis")
}

fn only_rows(basis: &[Array2<f64>; 4]) -> [&[f64]; 4] {
    basis.each_ref().map(|derivative| derivative.as_slice().expect("one row"))
}

/// Give a family of one time coefficient a time wiggle, whose columns of the time design are
/// zero: the family evaluates the basis at the rows' own indices.
pub(super) fn with_time_wiggle(family: Family) -> Family {
    let width = wiggle_width(&wiggle_knots(), WIGGLE_DEGREE);
    let widened = |design: &Array2<f64>| {
        let mut wide = Array2::zeros((design.nrows(), 1 + width));
        wide.column_mut(0).assign(&design.column(0));
        Arc::new(wide)
    };
    Family {
        time_wiggle_ncols: width,
        time_wiggle_knots: Some(wiggle_knots()),
        time_wiggle_degree: Some(WIGGLE_DEGREE),
        x_time_entry: widened(&family.x_time_entry),
        x_time_exit: widened(&family.x_time_exit),
        x_time_deriv: widened(&family.x_time_deriv),
        ..family
    }
}

/// The rows of a family with a link wiggle, a time wiggle or both are derivatives of the
/// log-likelihood that the fit maximizes: their gradient is the slope of the value that the
/// line search reads, their Hessian the slope of that gradient, and the Hessian's first and
/// second derivative the slopes of the Hessian and of the first. The rows that are left out
/// one at a time add up to the same gradient and Hessian.
///
/// The Hessian of a fit with a time wiggle once was `Jᵀ·∇²·J` with the bent transform's
/// Jacobian `J` alone, without the curvature that the bend has itself (#932).
#[test]
fn the_wiggle_rows_are_derivatives_of_the_log_likelihood_932() {
    let width = wiggle_width(&wiggle_knots(), WIGGLE_DEGREE);
    let wiggle = Array1::from_shape_fn(width, |c| 0.06 - 0.01 * c as f64);
    let flat = |matrix: Array2<f64>| Array1::from_iter(matrix);
    let close = |what: String, rows: &Array1<f64>, expected: &Array1<f64>, band: f64| {
        assert_eq!(rows.len(), expected.len(), "{what}");
        for (at, (rows, expected)) in rows.iter().zip(expected).enumerate() {
            assert!(
                (rows - expected).abs() <= band * (1.0 + expected.abs()),
                "{what}[{at}]: rows {rows:+.12e}, expected {expected:+.12e}"
            );
        }
    };
    for link_function in [StandardLink::Probit, StandardLink::CLogLog, StandardLink::Logit] {
        for (time, link) in [(true, false), (false, true), (true, true)] {
            let mut family =
                varying_family(InverseLink::Standard(link_function), [1.0, 0.0, 1.0, 0.0]);
            if time {
                family = with_time_wiggle(family);
            }
            if link {
                family = with_link_wiggle(family, &wiggle_knots(), WIGGLE_DEGREE);
            }
            let bend = |present: bool| wiggle.iter().copied().filter(move |_| present);
            let mode: Array1<f64> =
                [1.0].into_iter().chain(bend(time)).chain([1.0, 1.0]).chain(bend(link)).collect();
            let offsets = family.joint_block_offsets();
            let loss_at =
                |beta: &Array1<f64>| family.derivatives(&states_at(&family, beta)).expect("the rows");
            let value = |beta: &Array1<f64>| {
                array![-family.log_likelihood_only(&states_at(&family, beta)).expect("log-likelihood")]
            };
            let loss_gradient = |beta: &Array1<f64>| loss_at(beta).gradient().expect("gradient");
            let hessian = |beta: &Array1<f64>| loss_at(beta).hessian().expect("joint Hessian");
            let slope = |of: &dyn Fn(&Array1<f64>) -> Array1<f64>, d: &Array1<f64>| {
                let central = |step: f64| {
                    let [up, down] = [step, -step].map(|step| of(&(&mode + &(d * step))));
                    (up - down) / (2.0 * step)
                };
                (central(5e-4) * 4.0 - central(1e-3)) / 3.0
            };
            let what = |of: &str| format!("{link_function:?}, time {time}, link {link}: {of}");

            let (gradient, at_mode) = (loss_gradient(&mode), hessian(&mode));
            assert_eq!(at_mode, at_mode.t(), "{}", what("the two triangles are one"));
            for c in 0..mode.len() {
                let mut unit = Array1::zeros(mode.len());
                unit[c] = 1.0;
                let entry = array![gradient[c]];
                close(what(&format!("gradient {c}")), &entry, &slope(&value, &unit), 1e-7);
                let column = at_mode.column(c).to_owned();
                close(what(&format!("Hessian column {c}")), &column, &slope(&loss_gradient, &unit), 1e-7);
            }

            let direction = |salt: usize| {
                Array1::from_shape_fn(mode.len(), |c| 0.2 * ((c * salt + 1) % 5) as f64 - 0.4)
            };
            let (u, v) = (direction(2), direction(3));
            let along_u = |beta: &Array1<f64>| {
                flat(loss_at(beta).hessian_along(&u).expect("D_u H"))
            };
            let pair = loss_at(&mode).hessian_along_both(&u, &v);
            close(what("D_u H"), &along_u(&mode), &slope(&|beta| flat(hessian(beta)), &u), 1e-6);
            close(what("D_v D_u H"), &flat(pair.expect("D_v D_u H")), &slope(&along_u, &v), 1e-6);

            let dynamic = family.build_dynamic_geometry(&states_at(&family, &mode)).expect("geometry");
            let ends = [
                (time, [&dynamic.h_base_entry, &dynamic.h_base_exit]),
                (link, [&dynamic.q_base_entry, &dynamic.q_base_exit]),
            ];
            let mut score = Array1::<f64>::zeros(mode.len());
            let mut observed = Array2::<f64>::zeros((mode.len(), mode.len()));
            for (i, p) in CHANNELS.iter().enumerate() {
                let bases = ends
                    .map(|(present, ends)| present.then(|| ends.map(|end| wiggle_basis_at(end[i]))));
                let [time_wiggle, link_wiggle] = bases.each_ref().map(|bases| {
                    bases.as_ref().map(|[entry, exit]| SurvivalLocationScaleAloWiggleInput {
                        beta: wiggle.as_slice().expect("contiguous coefficients"),
                        entry: only_rows(entry),
                        exit: only_rows(exit),
                    })
                });
                let row = survival_location_scale_alo_row_geometry(SurvivalLocationScaleAloRowInput {
                    inverse_link: &family.inverse_link,
                    prior_weight: family.w[i],
                    event: family.y[i],
                    derivative_guard: family.derivative_guard,
                    h_entry: p[0],
                    h_exit: p[1],
                    hdot_exit: p[2],
                    eta_threshold_exit: p[3],
                    eta_threshold_entry: p[4],
                    eta_threshold_derivative_exit: p[5],
                    eta_log_sigma_exit: p[6],
                    eta_log_sigma_entry: p[7],
                    eta_log_sigma_derivative_exit: p[8],
                    entry_active: true,
                    time_wiggle,
                    link_wiggle,
                })
                .expect("a row left out");
                // The row's coordinates are the nine primaries, three to a block, and then
                // the coefficients of the wiggles.
                let mut coordinates = Array2::<f64>::zeros((row.nll_score.len(), mode.len()));
                for (primary, &value) in p.iter().enumerate() {
                    coordinates[[primary, offsets[primary / 3]]] = value;
                }
                for (k, c) in (1..offsets[1]).chain(offsets[3]..mode.len()).enumerate() {
                    coordinates[[SLS_ROW_K + k, c]] = 1.0;
                }
                score += &coordinates.t().dot(&row.nll_score);
                observed += &coordinates.t().dot(&row.observed_hessian).dot(&coordinates);
            }
            close(what("score of the rows left out"), &score, &gradient, 1e-11);
            close(what("Hessian of the rows left out"), &flat(observed), &flat(at_mode), 1e-11);
        }
    }
}
