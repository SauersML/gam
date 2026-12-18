//! Survival location-scale derivative identities: the all-axes and per-axis directional
//! derivatives of the observed information against differences of lower orders and against
//! the dense axes contracted (#2668, #2677), and the closed-form ratio, log-survival and log-pdf
//! derivative stacks against independent finite-difference witnesses.
#![cfg(test)]

use super::*;

/// #2677: the all-axes third directional derivative of the observed
/// information is the β-derivative of its second directional derivative. For
/// every residual distribution with closed-form fifth stacks, a five-point
/// difference of `I''[u, v]` along each coefficient axis reproduces
/// `{I'''[u, v, e_a]}` built from the row program's fifth-order contraction,
/// and the family declares that channel available. LogLog and Cauchit read
/// their fourth-order stacks from the generic pdf-jet dispatch and their fifth
/// from the Bernoulli tail kernels (#2903).
#[test]
fn survival_ls_third_directional_all_axes_matches_difference_of_second_2677() {
    use crate::custom_family::CustomFamily;
    use crate::row_kernel::row_kernel_third_directional_derivative_all_axes;

    let beta = [0.3, -0.4, 0.2];
    let u = array![0.7, -0.5, 0.9];
    let v = array![-0.4, 1.1, 0.6];
    for distribution in [
        residual_distribution_inverse_link(ResidualDistribution::Gaussian),
        residual_distribution_inverse_link(ResidualDistribution::Gumbel),
        residual_distribution_inverse_link(ResidualDistribution::Logistic),
        InverseLink::Standard(StandardLink::LogLog),
        InverseLink::Standard(StandardLink::Cauchit),
    ] {
        let family = survival_exact_newton_test_familywith_inverse_link(distribution.clone());
        assert!(
            family.jeffreys_third_information_derivative().is_some(),
            "{distribution:?}: a closed-form link must declare the third information derivative"
        );
        let states = survival_exact_newton_test_states(&family, beta[0], beta[1], beta[2]);
        let dynamic = family
            .build_dynamic_geometry(&states)
            .expect("dynamic geometry");
        let kernel = family.survival_ls_row_kernel_rescaled(&dynamic, 0.0);
        let axes = row_kernel_third_directional_derivative_all_axes(
            &kernel,
            u.as_slice().expect("contiguous u"),
            v.as_slice().expect("contiguous v"),
        )
        .expect("third directional derivative");
        assert_eq!(axes.len(), beta.len(), "{distribution:?}: one matrix per axis");
        let second_at = |axis: usize, t: f64| {
            let mut moved = beta;
            moved[axis] += t;
            let moved_states =
                survival_exact_newton_test_states(&family, moved[0], moved[1], moved[2]);
            family
                .exact_newton_joint_hessian_second_directional_derivative_rescaled(
                    &moved_states,
                    &u,
                    &v,
                    0.0,
                )
                .expect("second directional derivative")
                .expect("second directional derivative present")
        };
        let h = 1.0e-3;
        let mut largest = 0.0_f64;
        for axis in 0..beta.len() {
            let difference = (-second_at(axis, 2.0 * h) + 8.0 * second_at(axis, h)
                - 8.0 * second_at(axis, -h)
                + second_at(axis, -2.0 * h))
                / (12.0 * h);
            for ((a, b), &want) in difference.indexed_iter() {
                let got = axes[axis][[a, b]];
                largest = largest.max(got.abs());
                assert!(
                    (got - want).abs() <= 1.0e-6 * (1.0 + want.abs().max(got.abs())),
                    "{distribution:?} axis {axis} I'''[{a}][{b}]: generated {got:+.15e}, \
                     difference {want:+.15e}"
                );
            }
        }
        assert!(
            largest > 1.0e-3,
            "{distribution:?}: the third information derivative is too small ({largest:.3e}) \
             for the agreement to say anything"
        );
    }
}

/// #932: independent finite-difference witness of the residual-distribution
/// **fourth** PDF derivative `f''''(z)` for every residual distribution.
///
/// `pdfthird_derivative` was directly FD-guarded
/// (`residual_pdfthird_derivative_matchessecond_derivativefd`) but
/// `pdffourth_derivative` — the highest-order, most error-dense scalar tower
/// feeding the survival-LS outer-Hessian `m4` term — was only covered
/// transitively through the row-kernel oracle, where a sign slip can cancel
/// against another term. This pins it directly: a Richardson O(h⁴) central
/// difference of `pdfthird_derivative` (independent of the closed-form fourth)
/// must match `pdffourth_derivative`, and a planted sign flip must be rejected.
#[test]
fn residual_pdffourth_derivative_matches_independent_fd_witness() {
    let dists = [
        ResidualDistribution::Gaussian,
        ResidualDistribution::Gumbel,
        ResidualDistribution::Logistic,
    ];
    let zs = [-1.3_f64, -0.5, 0.3, 1.1];
    // Richardson-extrapolated central difference of f'''(z): cancels the O(h²)
    // error of the plain central stencil, giving an O(h⁴) witness independent of
    // the analytic fourth-derivative code path.
    let central = |dist: &ResidualDistribution, z: f64, h: f64| {
        (dist.pdfthird_derivative(z + h) - dist.pdfthird_derivative(z - h)) / (2.0 * h)
    };
    for &dist in &dists {
        for &z in &zs {
            let h = 1e-3_f64;
            let coarse = central(&dist, z, h);
            let fine = central(&dist, z, h * 0.5);
            let fd = (4.0 * fine - coarse) / 3.0;
            let analytic = dist.pdffourth_derivative(z);
            assert!(
                (analytic - fd).abs() <= 1e-4 * analytic.abs().max(1.0) + 1e-7,
                "pdf'''' mismatch for {dist:?} at z={z}: analytic={analytic} fd={fd}"
            );
            // Planted-corruption tripwire: a sign flip must leave the witness band.
            if analytic.abs() > 1e-6 {
                let corrupted = -analytic;
                assert!(
                    (corrupted - fd).abs() > 1e-4 * analytic.abs().max(1.0) + 1e-7,
                    "witness failed to reject a planted pdf'''' sign flip for {dist:?} at z={z}"
                );
            }
        }
    }
}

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
        StandardLink::LogLog,
        StandardLink::Cauchit,
    ];
    let mut links: Vec<InverseLink> = standard.map(InverseLink::Standard).into();
    links.extend(survival_non_probit_test_links().into_iter().map(|(_, link)| link));
    links.push(InverseLink::Mixture(state_fromspec(&blended).expect("mixture state")));
    links
}

/// Each entry of `log S` and of `log f` is the slope of the one above it, through the fifth
/// derivative and for every link. The identity link's support ends at one.
#[test]
fn each_log_derivative_is_the_slope_of_the_one_above_it_932() {
    let h = 1.0e-3;
    for link in residual_links() {
        for log in [LinkLog::Survival, LinkLog::Density] {
            for eta in [-0.8, -0.2, 0.4, 0.9] {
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
    let mut family = survival_exact_newton_test_familywith_inverse_link(InverseLink::Standard(
        StandardLink::CLogLog,
    ));
    family.entry_active = Arc::from(vec![true, true, false]);
    let states = survival_exact_newton_test_states(&family, 0.35, 0.3, -0.1);
    let dynamic = family.build_dynamic_geometry(&states).expect("dynamic geometry");
    let hessian = |log_scale: f64| {
        family
            .survival_ls_coefficient_hessian(
                &dynamic,
                log_scale,
                SlsCoefficientHessianTarget::DenseFull,
            )
            .and_then(SlsCoefficientHessian::into_dense_full)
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

fn wiggle_width() -> usize {
    let at = array![0.0];
    monotone_wiggle_basis_with_derivative_order(at.view(), &wiggle_knots(), WIGGLE_DEGREE, 0)
        .expect("a wiggle's basis")
        .ncols()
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
fn with_time_wiggle(mut family: SurvivalLocationScaleFamily) -> SurvivalLocationScaleFamily {
    family.time_wiggle_ncols = wiggle_width();
    family.time_wiggle_knots = Some(wiggle_knots());
    family.time_wiggle_degree = Some(WIGGLE_DEGREE);
    let widened = |design: &Array2<f64>| {
        let mut wide = Array2::zeros((design.nrows(), 1 + wiggle_width()));
        wide.column_mut(0).assign(&design.column(0));
        Arc::new(wide)
    };
    family.x_time_entry = widened(&family.x_time_entry);
    family.x_time_exit = widened(&family.x_time_exit);
    family.x_time_deriv = widened(&family.x_time_deriv);
    family
}

/// The rows of a family with a link wiggle, a time wiggle or both are derivatives of the
/// log-likelihood that the fit maximizes: their gradient is that of the family's own
/// evaluation, their Hessian the slope of that gradient, and the Hessian's first and second
/// derivative the slopes of the Hessian and of the first. The rows that are left out one at a
/// time add up to the same gradient and Hessian.
///
/// The Hessian of a fit with a time wiggle once was `Jᵀ·∇²·J` with the bent transform's
/// Jacobian `J` alone, without the curvature that the bend has itself (#932).
#[test]
fn the_wiggle_rows_are_derivatives_of_the_log_likelihood_932() {
    let primaries: Vec<[f64; SLS_ROW_K]> = vec![
        [0.2, 0.9, 1.3, 0.6, 0.4, 0.25, 0.3, 0.1, -0.2],
        [-0.4, 0.5, 0.9, -0.8, -0.5, 0.4, -0.25, 0.35, 0.3],
        [1.4, 2.1, 0.8, -1.1, -0.9, 0.2, 0.45, 0.55, -0.35],
        [0.1, 0.6, 1.0, 0.3, 0.2, -0.3, -0.2, 0.15, 0.25],
    ];
    let (event, weight) = ([1.0, 0.0, 1.0, 0.0], [1.0, 0.8, 1.2, 1.1]);
    let n = primaries.len();
    let wiggle = Array1::from_shape_fn(wiggle_width(), |c| 0.06 - 0.01 * c as f64);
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
    for distribution in [
        ResidualDistribution::Gaussian,
        ResidualDistribution::Gumbel,
        ResidualDistribution::Logistic,
    ] {
        for (time, link) in [(true, false), (false, true), (true, true)] {
            let mut family = survival_ls_joint_oracle_family(
                &residual_distribution_inverse_link(distribution),
                &primaries,
                &event,
                &weight,
            );
            if time {
                family = with_time_wiggle(family);
            }
            if link {
                family.x_link_wiggle =
                    Some(DesignMatrix::from(Array2::<f64>::zeros((n, wiggle.len()))));
                family.wiggle_knots = Some(wiggle_knots());
                family.wiggle_degree = Some(WIGGLE_DEGREE);
            }
            let bend = |present: bool| wiggle.iter().copied().filter(move |_| present);
            let mode: Array1<f64> =
                [1.0].into_iter().chain(bend(time)).chain([1.0, 1.0]).chain(bend(link)).collect();
            let offsets = family.joint_block_offsets();
            let states_at = |beta: &Array1<f64>| {
                let mut states = survival_ls_joint_oracle_states(&primaries);
                if link {
                    states.push(ParameterBlockState { beta: array![0.0], eta: Array1::zeros(n) });
                }
                for (state, bounds) in states.iter_mut().zip(offsets.windows(2)) {
                    state.beta = beta.slice(s![bounds[0]..bounds[1]]).to_owned();
                    // The other coefficients of a block belong to its wiggle.
                    state.eta *= state.beta[0];
                }
                states
            };
            let geometry = |beta: &Array1<f64>| {
                family.build_dynamic_geometry(&states_at(beta)).expect("geometry")
            };
            let loss_gradient = |beta: &Array1<f64>| {
                let (_, blocks) = family
                    .evaluate_log_likelihood_and_block_gradients(&states_at(beta))
                    .expect("log-likelihood and its gradient");
                Array1::from_iter(blocks.iter().flatten().map(|entry| -entry))
            };
            let hessian = |beta: &Array1<f64>| {
                family.joint_hessian(&geometry(beta), 0.0).expect("joint Hessian")
            };
            let slope = |of: &dyn Fn(&Array1<f64>) -> Array1<f64>, d: &Array1<f64>| {
                let central = |step: f64| {
                    let [up, down] = [step, -step].map(|step| of(&(&mode + &(d * step))));
                    (up - down) / (2.0 * step)
                };
                (central(5e-4) * 4.0 - central(1e-3)) / 3.0
            };
            let what = |of: &str| format!("{distribution:?}, time {time}, link {link}: {of}");

            let (channels, rows) = family.wiggle_channels(&geometry(&mode), 0.0).expect("rows");
            let gradient = channels.gradient::<SLS_WIGGLE_K, _>(&rows).expect("gradient");
            close(what("gradient"), &gradient, &loss_gradient(&mode), 1e-11);

            let at_mode = hessian(&mode);
            assert_eq!(at_mode, at_mode.t(), "{}", what("the two triangles are one"));
            for c in 0..mode.len() {
                let mut unit = Array1::zeros(mode.len());
                unit[c] = 1.0;
                let (column, slope) = (at_mode.column(c).to_owned(), slope(&loss_gradient, &unit));
                close(what(&format!("Hessian column {c}")), &column, &slope, 1e-7);
            }

            let direction = |salt: usize| {
                Array1::from_shape_fn(mode.len(), |c| 0.2 * ((c * salt + 1) % 5) as f64 - 0.4)
            };
            let (u, v) = (direction(2), direction(3));
            let along_u = |beta: &Array1<f64>| {
                flat(family.joint_hessian_along(&geometry(beta), 0.0, &u).expect("D_u H"))
            };
            let pair = family.joint_hessian_along_pair(&geometry(&mode), 0.0, &u, &v);
            close(what("D_u H"), &along_u(&mode), &slope(&|beta| flat(hessian(beta)), &u), 1e-6);
            close(what("D_v D_u H"), &flat(pair.expect("D_v D_u H")), &slope(&along_u, &v), 1e-6);

            let dynamic = geometry(&mode);
            let ends = [
                (time, [&dynamic.h_base_entry, &dynamic.h_base_exit]),
                (link, [&dynamic.q_base_entry, &dynamic.q_base_exit]),
            ];
            let mut score = Array1::<f64>::zeros(mode.len());
            let mut observed = Array2::<f64>::zeros((mode.len(), mode.len()));
            for (i, p) in primaries.iter().enumerate() {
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
                    prior_weight: weight[i],
                    event: event[i],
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

/// The terms of a shape axis of the link are the partials of `−ℓ`, of its gradient, of its
/// Hessian and of the Hessian's derivative along `u` in that parameter, also with a row
/// that entered at the origin, which has no entry term for the link to change (#2904), and
/// with a time wiggle.
#[test]
fn link_shape_terms_are_the_partials_of_the_likelihood_in_the_shape_2904() {
    let sas = |theta: &[f64]| SasLinkSpec {
        initial_epsilon: theta[0],
        initial_log_delta: theta[1],
    };
    let sas_link =
        |theta: &[f64]| InverseLink::Sas(state_from_sasspec(sas(theta)).expect("SAS state"));
    let beta_logistic = |theta: &[f64]| {
        InverseLink::BetaLogistic(state_from_beta_logisticspec(sas(theta)).expect("beta state"))
    };
    let mixture = |theta: &[f64]| {
        let spec = MixtureLinkSpec {
            components: vec![LinkComponent::Probit, LinkComponent::Logit, LinkComponent::CLogLog],
            initial_rho: Array1::from(theta.to_vec()),
        };
        InverseLink::Mixture(state_fromspec(&spec).expect("mixture state"))
    };
    let links: [(&dyn Fn(&[f64]) -> InverseLink, [f64; 2]); 3] =
        [(&sas_link, [0.15, -0.25]), (&beta_logistic, [0.05, 0.1]), (&mixture, [0.4, -0.3])];
    for ((link, theta), time_wiggle) in
        links.into_iter().flat_map(|link| [false, true].map(|time_wiggle| (link, time_wiggle)))
    {
        let family_at = |theta: &[f64]| {
            let mut family = survival_exact_newton_test_familywith_inverse_link(link(theta));
            family.entry_active = Arc::from(vec![true, false, false]);
            if time_wiggle { with_time_wiggle(family) } else { family }
        };
        let family = family_at(&theta);
        let mut states = survival_exact_newton_test_states(&family, 0.35, 0.3, -0.1);
        let wiggle = Array1::from_shape_fn(family.time_wiggle_ncols, |c| 0.05 - 0.01 * c as f64);
        states[0].beta = [0.35].into_iter().chain(wiggle.iter().copied()).collect();
        let along_wiggle = wiggle.iter().map(|coefficient| 6.0 * coefficient);
        let direction: Array1<f64> =
            [0.4].into_iter().chain(along_wiggle).chain([-0.7, 0.25]).collect();
        // `−ℓ`, its gradient, its Hessian and the Hessian's derivative, in one vector.
        let everything = |theta: &[f64]| {
            let family = family_at(theta);
            let (log_likelihood, gradients) = family
                .evaluate_log_likelihood_and_block_gradients(&states)
                .expect("block gradients");
            let hessian = CustomFamily::exact_newton_joint_hessian(&family, &states)
                .expect("joint Hessian")
                .expect("an exact joint Hessian");
            let drift = family
                .exact_newton_joint_hessian_directional_derivative_rescaled(&states, &direction, 0.0)
                .expect("the Hessian's derivative")
                .expect("an exact derivative of the Hessian");
            let mut all = vec![-log_likelihood];
            all.extend(gradients.iter().flatten().map(|value| -value));
            all.extend(hessian.iter().chain(&drift));
            all
        };
        let h = 1.0e-4;
        for axis in 0..2 {
            let terms = family
                .link_param_joint_psi_terms(&states, axis)
                .expect("shape terms")
                .expect("a link with shape parameters");
            let drift = family
                .link_param_joint_psihessian_directional_derivative(&states, axis, &direction)
                .expect("the shape's mixed derivative")
                .expect("a link with shape parameters");
            let mut analytic = vec![terms.objective_psi];
            analytic.extend(terms.score_psi.iter().chain(&terms.hessian_psi).chain(&drift));
            let [plus, minus] = [h, -h].map(|step| {
                let mut moved = theta;
                moved[axis] += step;
                everything(&moved)
            });
            assert_eq!(analytic.len(), plus.len());
            for (slot, analytic) in analytic.into_iter().enumerate() {
                let slope = (plus[slot] - minus[slot]) / (2.0 * h);
                assert!(
                    (analytic - slope).abs() <= 1.0e-6 * slope.abs().max(1.0),
                    "{:?} axis {axis} slot {slot}: {analytic:.9e} against {slope:.9e}",
                    link(&theta)
                );
            }
        }
    }
}
