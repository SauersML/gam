//! All that a fit reads of this family beside its log-likelihood is a derivative of it: along the
//! coefficients, along the hyperparameters, or along both. Each is held here to differences of the
//! one an order lower, in every frame that a row can run in, so that all of them stand on the
//! log-likelihood alone.

use super::*;
use crate::custom_family::{CustomFamilyBlockPsiDerivative, CustomFamilyHyperLayout};
use crate::survival::construction::{
    SurvivalBaselineConfig, SurvivalBaselineTarget, build_survival_marginal_slope_baseline_geometry,
    survival_baseline_config_from_theta, survival_baseline_theta_from_config,
};
use crate::survival::marginal_slope::test_support::skewed_latent_law;
use crate::test_support::{
    assert_derivatives, assert_likelihood_derivatives, design_derivative, entries, moved, unit,
};

/// People who enter at time zero and later, with an event and without.
const ROWS: usize = 5;

/// The hyperparameters: a length scale of the covariates' design, one of the slope's, three
/// coordinates of the baseline hazard, and the log of the frailty's scale where it is learned.
const HYPERPARAMETERS: usize = 6;
const SLOPE_DESIGN: usize = 1;
const BASELINE: std::ops::Range<usize> = 2..5;
const LOG_FRAILTY: usize = 5;

/// What the likelihood of a row is made of.
#[derive(Clone, Copy)]
struct Frame {
    slope_along_follow_up: bool,
    declared_law: bool,
    time_wiggle: bool,
    score_warp: bool,
    link_deviation: bool,
}

/// One slope for all of follow-up, and a score with a Gaussian law.
const RIGID: Frame = Frame {
    slope_along_follow_up: false,
    declared_law: false,
    time_wiggle: false,
    score_warp: false,
    link_deviation: false,
};
const FOLLOW_UP: Frame = Frame { slope_along_follow_up: true, ..RIGID };
const DECLARED: Frame = Frame { declared_law: true, ..RIGID };
const WARPED: Frame = Frame { score_warp: true, ..RIGID };
const FLEXIBLE: Frame = Frame { link_deviation: true, ..WARPED };

const FRAMES: [(&str, Frame); 12] = [
    ("a constant slope", RIGID),
    ("a slope along follow-up", FOLLOW_UP),
    ("a declared law", DECLARED),
    ("a constant slope and a time wiggle", Frame { time_wiggle: true, ..RIGID }),
    ("a slope along follow-up and a time wiggle", Frame { time_wiggle: true, ..FOLLOW_UP }),
    ("a declared law and a time wiggle", Frame { time_wiggle: true, ..DECLARED }),
    ("a score warp", WARPED),
    ("a score warp and a time wiggle", Frame { time_wiggle: true, ..WARPED }),
    ("a score warp and a declared law", Frame { declared_law: true, ..WARPED }),
    ("a link deviation", Frame { link_deviation: true, ..RIGID }),
    ("a score warp and a link deviation", FLEXIBLE),
    ("a score warp, a link deviation and a time wiggle", Frame { time_wiggle: true, ..FLEXIBLE }),
];

/// A family at some hyperparameters, with the derivatives of its designs there.
struct Fit {
    family: SurvivalMarginalSlopeFamily,
    specs: Vec<ParameterBlockSpec>,
    layout: CustomFamilyHyperLayout,
}

/// Numbers of the size `size` that follow no pattern a design could share with another `seed`.
fn design(seed: usize, columns: usize, size: f64) -> Array2<f64> {
    let seed = seed as f64;
    Array2::from_shape_fn((ROWS, columns), |(row, column)| {
        size * (seed + (1.3 + 0.2 * seed) * row as f64 + 2.1 * column as f64).sin()
    })
}

/// The design of a block at its length scale `at`, which bends it, and the first and second
/// derivative there.
fn moving_design(block: usize, at: f64) -> [Array2<f64>; 3] {
    let [still, first, second] = [0, 1, 2].map(|order| design(3 * block + order, 2, 0.5));
    [&still + &(&first * at) + &(&second * (0.5 * at * at)), first + &(&second * at), second]
}

impl Frame {
    /// The fit whose hyperparameters are `by` away from where they stand.
    fn moved(self, by: &Array1<f64>) -> Fit {
        let (entry, exit) = (array![0.0, 0.4, 0.3, 0.9, 0.0], array![0.8, 1.6, 1.1, 2.4, 1.9]);
        let baseline = SurvivalBaselineConfig {
            target: SurvivalBaselineTarget::GompertzMakeham,
            scale: None,
            shape: Some(0.08),
            rate: Some(0.22),
            makeham: Some(0.04),
        };
        let theta = survival_baseline_theta_from_config(&baseline)
            .expect("coordinates of the baseline")
            .expect("a Gompertz-Makeham baseline has coordinates");
        let theta = theta + by.slice(s![BASELINE]);
        let baseline = survival_baseline_config_from_theta(baseline.target, &theta)
            .expect("a baseline at the moved coordinates");
        let chart = build_survival_marginal_slope_baseline_geometry(&entry, &exit, &baseline)
            .expect("offsets of the baseline")
            .expect("a Gompertz-Makeham baseline has offsets");

        let knots = Array1::from_shape_fn(10, |knot| if knot < 5 { -3.0 } else { 3.0 });
        let wiggle = self.time_wiggle.then_some((knots, 4));
        let time_wiggle_ncols = wiggle.as_ref().map_or(0, |(knots, degree)| {
            time_wiggle_basis_ncols(knots, *degree).expect("the width of a time wiggle")
        });
        let time_design = |ages: &Array1<f64>| {
            let mut design = Array2::zeros((ROWS, 1 + time_wiggle_ncols));
            design.column_mut(0).assign(ages);
            DesignMatrix::from(design)
        };

        let [marginal, marginal_first, marginal_second] = moving_design(1, by[0]);
        let [slope, slope_first, slope_second] = moving_design(2, by[SLOPE_DESIGN]);
        let slope_layout = if self.slope_along_follow_up {
            let [entry, exit, derivative_exit] = [(9, 0.5), (10, 0.5), (11, 0.15)]
                .map(|(seed, size)| Arc::new(design(seed, 2, size)));
            let channel = |margin: &Array2<f64>| {
                DesignMatrix::from(Array2::from_shape_fn((ROWS, 4), |(row, column)| {
                    slope[[row, column / 2]] * margin[[row, column % 2]]
                }))
            };
            let layout = SlopeLayout::from(channel(&exit))
                .with_follow_up(channel(&entry), channel(&derivative_exit))
                .expect("a slope along follow-up");
            let margin = SlopeTimeMargin { entry, exit, derivative_exit };
            layout.with_follow_up_time_margin(margin).expect("the margin of its channels")
        } else {
            SlopeLayout::from(DesignMatrix::from(slope))
        };

        // A deviation's rows have no derivative along a learned frailty scale.
        let score_warp = self.score_warp.then(test_deviation_runtime);
        let link_dev = self.link_deviation.then(test_link_deviation_runtime);
        let log_frailty = (score_warp.is_none() && link_dev.is_none())
            .then_some(0.6_f64.ln() + by[LOG_FRAILTY]);
        let family = SurvivalMarginalSlopeFamily {
            n: ROWS,
            event: Arc::new(array![1.0, 0.0, 1.0, 1.0, 0.0]),
            weights: Arc::new(array![1.0, 0.7, 1.3, 0.9, 1.1]),
            z: Arc::new(array![0.15, -0.8, 0.9, -0.3, 0.6].insert_axis(Axis(1))),
            score_covariance: unit_score_covariance(),
            gaussian_frailty_sd: log_frailty.map(f64::exp),
            derivative_guard: 1e-8,
            design_entry: time_design(&entry),
            design_exit: time_design(&exit),
            design_derivative_exit: time_design(&Array1::ones(ROWS)),
            offset_entry: Arc::new(chart.offset_entry.clone()),
            offset_exit: Arc::new(chart.offset_exit.clone()),
            derivative_offset_exit: Arc::new(chart.derivative_offset_exit.clone()),
            entry_at_origin: Arc::new(entry.mapv(|age| age == 0.0)),
            marginal_design: DesignMatrix::from(marginal),
            slope_layout,
            score_warp,
            link_dev,
            time_linear_constraints: None,
            time_wiggle_knots: wiggle.as_ref().map(|(knots, _)| knots.clone()),
            time_wiggle_degree: wiggle.as_ref().map(|&(_, degree)| degree),
            time_wiggle_ncols,
            intercept_warm_starts: None,
            jeffreys_armed: true,
            latent_law: self.declared_law.then(|| skewed_latent_law(ROWS)),
            family_hyper: SurvivalMarginalSlopeFamilyHyperState::new(
                Some(Arc::new(chart)),
                log_frailty,
            )
            .expect("hyperparameters of the family"),
        };
        Fit::new(
            family,
            design_derivative(0, marginal_first, vec![marginal_second]),
            design_derivative(0, slope_first, vec![slope_second]),
        )
    }

    fn still(self) -> Fit {
        self.moved(&Array1::zeros(HYPERPARAMETERS))
    }
}

impl Fit {
    fn new(
        family: SurvivalMarginalSlopeFamily,
        marginal: CustomFamilyBlockPsiDerivative,
        slope: CustomFamilyBlockPsiDerivative,
    ) -> Self {
        let deviations = [&family.score_warp, &family.link_dev];
        let designs = [
            family.design_exit.clone(),
            family.marginal_design.clone(),
            family.slope_layout.coefficient_design().clone(),
        ]
        .into_iter()
        .chain(deviations.into_iter().flatten().map(|deviation| {
            DesignMatrix::from(Array2::zeros((ROWS, deviation.basis_dim())))
        }));
        let specs = designs
            .enumerate()
            .map(|(block, design)| ParameterBlockSpec {
                name: format!("block {block}"),
                design,
                offset: Array1::zeros(ROWS),
                ..ParameterBlockSpec::defaults()
            })
            .collect();
        let mut values = vec![0.0; BASELINE.start];
        values.extend(&family.family_hyper.family_values);
        let blocks = vec![Vec::new(), vec![marginal], vec![slope]];
        let own = (0..family.family_hyper.len()).collect();
        let layout = CustomFamilyHyperLayout::new(blocks, own, values.into())
            .expect("the hyperparameters of the fit");
        Self { family, specs, layout }
    }

    /// Coefficients that move every primary of a row, and two directions through them.
    fn coefficients(&self) -> [Array1<f64>; 3] {
        let widths = self.specs.iter().map(|spec| spec.design.ncols()).enumerate();
        let beta: Array1<f64> = widths
            .flat_map(|(block, width)| (0..width).map(move |column| (block, column)))
            .map(|(block, column)| match (block, column) {
                (0, 0) => 0.1,
                (0, _) => [0.06, -0.02, 0.04][column % 3],
                (1, _) => [0.35, -0.18][column],
                (2, _) => [0.9, -0.6, 0.5, 0.8][column],
                _ => [0.02, -0.02][column % 2],
            })
            .collect();
        let direction = |frequency: f64| {
            Array1::from_shape_fn(beta.len(), |i| 0.5 * (frequency * (i + 1) as f64).sin())
        };
        let [u, v] = [direction(0.9), direction(1.7)];
        [beta, u, v]
    }

    fn states(&self, beta: &Array1<f64>) -> Vec<ParameterBlockState> {
        let mut start = 0;
        self.specs
            .iter()
            .map(|spec| {
                let end = start + spec.design.ncols();
                let beta = beta.slice(s![start..end]).to_owned();
                start = end;
                ParameterBlockState { eta: spec.design.to_dense().dot(&beta), beta }
            })
            .collect()
    }

    fn hyperparameters(&self, beta: &Array1<f64>) -> Arc<dyn ExactNewtonJointPsiWorkspace> {
        self.family
            .exact_newton_joint_psi_workspace(&self.states(beta), &self.specs, &self.layout)
            .expect("derivatives along the hyperparameters")
            .expect("the family has derivatives along the hyperparameters")
    }

    fn information(&self, beta: &Array1<f64>) -> Arc<dyn ExactNewtonJointHessianWorkspace> {
        self.family
            .exact_newton_joint_hessian_workspace(&self.states(beta), &self.specs)
            .expect("an information")
            .expect("the family has an information")
    }

    /// `{D_a D_v H}` of the information `H` along every coefficient `a`.
    fn second_sweep(&self, beta: &Array1<f64>, v: &Array1<f64>) -> Vec<Array2<f64>> {
        self.family
            .joint_jeffreys_information_second_directional_all_axes_with_specs(
                &self.states(beta),
                &self.specs,
                v,
            )
            .expect("second derivatives of the information")
            .expect("the family has second derivatives of its information")
    }

    /// `∇² tr(W H)`.
    fn curvature_of_trace(&self, beta: &Array1<f64>, weight: &Array2<f64>) -> Option<Array2<f64>> {
        self.family
            .joint_jeffreys_information_contracted_trace_hessian_with_specs(
                &self.states(beta),
                &self.specs,
                weight,
            )
            .expect("curvature of a trace of the information")
    }

    /// `D_v ∇² tr(W H)`.
    fn curvature_of_trace_along(
        &self,
        beta: &Array1<f64>,
        weight: &Array2<f64>,
        v: &Array1<f64>,
    ) -> Array2<f64> {
        self.family
            .jeffreys_third_information_derivative()
            .expect("the family has third derivatives of its information")
            .contracted_trace_hessian_directional(&self.states(beta), &self.specs, weight, v)
            .expect("derivative of the curvature of a trace")
            .expect("the rigid frame has the derivative of the curvature of a trace")
    }
}

/// The matrices of one derivative along every coefficient.
fn sweep(found: Result<Option<Vec<gam_problem::DriftDerivResult>>, String>) -> Array1<f64> {
    let found = found.expect("a derivative along every coefficient");
    entries(found.expect("every frame has it").into_iter().map(|matrix| matrix.into_dense()))
}

/// A symmetric matrix without a zero.
fn weight(width: usize) -> Array2<f64> {
    Array2::from_shape_fn((width, width), |(a, b)| {
        (0.37 * (a + b + 1) as f64).sin() + if a == b { 0.8 } else { 0.0 }
    })
}

/// `found` and `want` are the same sums, added in another order.
fn assert_same(case: &str, found: &Array1<f64>, want: &Array1<f64>) {
    let size = want.iter().fold(0.0_f64, |size, entry| size.max(entry.abs()));
    assert!(size > 1e-6 && found.len() == want.len(), "{case}: {size:.1e}, {}", found.len());
    for (entry, (found, want)) in found.iter().zip(want).enumerate() {
        assert!((found - want).abs() <= 1e-10 * size, "{case}, entry {entry}: {found:e}, {want:e}");
    }
}

#[test]
fn what_a_step_reads_is_a_derivative_of_the_likelihood_in_every_frame() {
    for (case, frame) in FRAMES {
        let fit = frame.still();
        let [beta, u, v] = fit.coefficients();
        let states_at = |beta: &Array1<f64>| fit.states(beta);
        assert_likelihood_derivatives(case, &fit.family, &fit.specs, states_at, &beta, [&u, &v]);
    }
}

#[test]
fn what_a_hyperparameter_moves_is_a_derivative_in_every_frame() {
    let orders = [
        ("objective", 1e-7),
        ("score", 1e-6),
        ("information", 1e-6),
        ("derivative of the information along a direction", 1e-6),
        ("derivative of the information along every coefficient", 1e-6),
        ("second derivative of the information", 1e-6),
    ];
    for (case, frame) in FRAMES {
        let fit = frame.still();
        let [beta, _, v] = fit.coefficients();
        let workspace = fit.hyperparameters(&beta);
        let exact = |axis: usize| {
            let terms = workspace.first_order_terms(axis).expect("terms").expect("terms");
            let along = workspace.hessian_directional_derivative(axis, &v).expect("derivative");
            let mut found = vec![
                Array1::from_elem(1, terms.objective_psi),
                terms.score_psi,
                entries([terms.hessian_psi]),
                entries([along.expect("every frame has it").into_dense()]),
                sweep(workspace.hessian_directional_derivatives_all_beta_axes(axis, beta.len())),
                Array1::zeros(0),
            ];
            if axis != LOG_FRAILTY {
                let second = workspace
                    .hessian_second_directional_derivative_all_beta_axes(axis, &v)
                    .expect("second derivative");
                found[5] = entries(second.expect("every frame has it"));
            }
            found
        };
        let before = |axis: usize, step: f64| {
            let fit = frame.moved(&moved(&Array1::zeros(HYPERPARAMETERS), axis, step));
            let states = fit.states(&beta);
            let information = fit.information(&beta);
            let score = fit
                .family
                .exact_newton_joint_gradient_evaluation(&states, &fit.specs)
                .expect("score")
                .expect("the family has a score");
            let value = fit.family.log_likelihood_only(&states).expect("log-likelihood");
            let second = (axis != LOG_FRAILTY).then(|| fit.second_sweep(&beta, &v));
            vec![
                Array1::from_elem(1, -value),
                -score.gradient,
                entries(information.hessian_dense().expect("information")),
                entries(information.directional_derivative(&v).expect("derivative")),
                entries(information.directional_derivative_all_axes().expect("sweep").unwrap()),
                entries(second.unwrap_or_default()),
            ]
        };
        assert_derivatives(case, &orders, fit.layout.len(), exact, before);
    }
}

#[test]
fn what_two_hyperparameters_move_is_a_derivative_in_every_frame() {
    let orders = [
        ("objective", 1e-6),
        ("score", 1e-6),
        ("information", 1e-6),
        ("derivative of the information along every coefficient", 1e-6),
    ];
    for (case, frame) in FRAMES {
        let fit = frame.still();
        let [beta, ..] = fit.coefficients();
        let workspace = fit.hyperparameters(&beta);
        // A learned frailty scale has no derivative together with another hyperparameter.
        let alone = |axis: usize| axis == LOG_FRAILTY;
        let partners = |axis: usize| {
            (0..fit.layout.len()).filter(move |&other| alone(axis) == alone(other))
        };
        let every_pair = fit.family.psi_curvature_served(BASELINE.start, false);
        assert_eq!(every_pair, fit.layout.len() == LOG_FRAILTY, "{case}: what a search is told");
        let exact = |axis: usize| {
            let mut found: [Vec<f64>; 4] = Default::default();
            for other in partners(axis) {
                let terms = workspace.second_order_terms(other, axis).expect("pair").expect("pair");
                found[0].push(terms.objective_psi_psi);
                found[1].extend(terms.score_psi_psi);
                found[2].extend(terms.hessian_psi_psi);
                if axis != LOG_FRAILTY {
                    let third = workspace
                        .second_order_hessian_directional_derivative_all_beta_axes(other, axis)
                        .expect("third derivative");
                    found[3].extend(entries(third.expect("every frame has it")));
                }
            }
            Vec::from(found.map(Array1::from))
        };
        let before = |axis: usize, step: f64| {
            let fit = frame.moved(&moved(&Array1::zeros(HYPERPARAMETERS), axis, step));
            let workspace = fit.hyperparameters(&beta);
            let all = workspace.first_order_terms_all().expect("terms of every axis");
            let mut found: [Vec<f64>; 4] = Default::default();
            for other in partners(axis) {
                let terms = match &all {
                    Some(all) => all[other].clone(),
                    None => workspace.first_order_terms(other).expect("terms").expect("terms"),
                };
                found[0].push(terms.objective_psi);
                found[1].extend(terms.score_psi);
                found[2].extend(terms.hessian_psi);
                if axis != LOG_FRAILTY {
                    let along =
                        workspace.hessian_directional_derivatives_all_beta_axes(other, beta.len());
                    found[3].extend(sweep(along));
                }
            }
            Vec::from(found.map(Array1::from))
        };
        assert_derivatives(case, &orders, fit.layout.len(), exact, before);
    }
}

/// With Firth's correction the outer criterion reads the curvature of `tr(W H)` and its
/// derivatives. Only the rigid frame with a Gaussian law has them.
#[test]
fn what_firths_correction_reads_is_a_derivative_of_the_information() {
    let fit = RIGID.still();
    let [beta, u, v] = fit.coefficients();
    let weight = weight(beta.len());
    let curvature = |fit: &Fit, beta: &Array1<f64>| {
        fit.curvature_of_trace(beta, &weight).expect("the rigid frame has the curvature of a trace")
    };

    let completion = fit.family.jeffreys_completion_outer_derivatives().expect("the rigid frame");
    let along_coefficients = |axis: usize| {
        let along = unit(beta.len(), axis);
        let second = completion.contracted_trace_hessian_second_directional(
            &fit.states(&beta),
            &fit.specs,
            &weight,
            &u,
            &along,
        );
        vec![
            entries([fit.curvature_of_trace_along(&beta, &weight, &along)]),
            entries(second.expect("second derivative of the curvature of a trace")),
        ]
    };
    let before = |axis: usize, step: f64| {
        let beta = moved(&beta, axis, step);
        let along = fit.curvature_of_trace_along(&beta, &weight, &u);
        vec![entries([curvature(&fit, &beta)]), entries([along])]
    };
    let orders = [("first derivative", 1e-6), ("second derivative", 1e-6)];
    assert_derivatives("along the coefficients", &orders, beta.len(), along_coefficients, before);

    let workspace = fit.hyperparameters(&beta);
    let served = workspace.contracted_trace_hessian_psi_axes().expect("axes with a curvature");
    assert_eq!(served, Vec::from_iter(0..LOG_FRAILTY));
    // There is no derivative along a design and the baseline together, and a fit is told so.
    let partners = |axis: usize| {
        (0..LOG_FRAILTY).filter(move |other| BASELINE.contains(&axis) == BASELINE.contains(other))
    };
    assert!(workspace.contracted_trace_hessian_psi_pair(0, 2, &weight).expect("pair").is_none());
    let mut without_frailty = fit.family.clone();
    let chart = without_frailty.family_hyper.baseline_geometry.clone();
    without_frailty.family_hyper = SurvivalMarginalSlopeFamilyHyperState::new(chart, None)
        .expect("hyperparameters of the family");
    assert!(without_frailty.psi_curvature_served(BASELINE.start, false));
    assert!(!without_frailty.psi_curvature_served(BASELINE.start, true));

    let along_hyperparameters = |axis: usize| {
        let first = workspace.contracted_trace_hessian_psi(axis, &weight);
        let along = workspace.contracted_trace_hessian_psi_directional(axis, &weight, &v);
        let pairs = partners(axis).map(|other| {
            workspace
                .contracted_trace_hessian_psi_pair(other, axis, &weight)
                .expect("derivative along two hyperparameters")
                .expect("two of one kind have it")
        });
        vec![
            entries(first.expect("derivative along a hyperparameter")),
            entries(along.expect("derivative along a hyperparameter and a direction")),
            entries(pairs),
        ]
    };
    let before = |axis: usize, step: f64| {
        let fit = RIGID.moved(&moved(&Array1::zeros(HYPERPARAMETERS), axis, step));
        let workspace = fit.hyperparameters(&beta);
        let first = partners(axis).map(|other| {
            workspace
                .contracted_trace_hessian_psi(other, &weight)
                .expect("derivative along a hyperparameter")
                .expect("every served axis has it")
        });
        vec![
            entries([curvature(&fit, &beta)]),
            entries([fit.curvature_of_trace_along(&beta, &weight, &v)]),
            entries(first),
        ]
    };
    let orders = [("first derivative", 1e-6), ("derivative along v", 1e-6), ("pairs", 1e-6)];
    let case = "along the hyperparameters";
    assert_derivatives(case, &orders, served.len(), along_hyperparameters, before);
}

/// What one pass over the rows gives for all coefficients or for one trace is the sum of what each
/// direction gives alone.
#[test]
fn one_pass_over_the_rows_gives_what_its_parts_give_in_every_frame() {
    for (case, frame) in FRAMES {
        let fit = frame.still();
        let [beta, u, v] = fit.coefficients();
        let (states, width) = (fit.states(&beta), beta.len());
        let information = fit.information(&beta);
        let first = |along: &Array1<f64>| -> Array2<f64> {
            information.directional_derivative(along).expect("first").expect("first")
        };
        let second = |a: &Array1<f64>, b: &Array1<f64>| -> Array2<f64> {
            information.second_directional_derivative(a, b).expect("second").expect("second")
        };
        let axes = || (0..width).map(|axis| unit(width, axis));

        let (family, specs) = (&fit.family, &fit.specs);
        let same = |what: &str, found: &Array1<f64>, want: &Array1<f64>| {
            assert_same(&format!("{case}: {what}"), found, want);
        };

        let along = family.exact_newton_joint_hessian_directional_derivative(&states, &u);
        let want = entries([first(&u)]);
        same("the family's first derivative", &entries(along.expect("first")), &want);
        let along = family.exact_newton_joint_hessiansecond_directional_derivative(&states, &u, &v);
        let want = entries([second(&u, &v)]);
        same("the family's second derivative", &entries(along.expect("second")), &want);

        let firsts = entries(axes().map(|axis| first(&axis)));
        let own = information.directional_derivative_all_axes().expect("sweep").expect("sweep");
        same("first derivatives", &entries(own), &firsts);
        let own = family
            .joint_jeffreys_information_directional_derivative_all_axes_with_specs(&states, specs)
            .expect("sweep")
            .expect("sweep");
        same("the family's first derivatives", &entries(own), &firsts);
        let seconds = entries(axes().map(|axis| second(&u, &axis)));
        same("second derivatives", &entries(fit.second_sweep(&beta, &u)), &seconds);
        let mut batch = Vec::new();
        let served = family.joint_jeffreys_information_second_directional_all_axes_each_with_specs(
            &states,
            specs,
            &[v.clone(), u.clone()],
            &mut |_, axes| {
                batch.push(entries(axes));
                Ok(())
            },
        );
        assert!(served.expect("a batch of directions"), "{case}: a batch of directions");
        same("second derivatives in a batch", &batch[1], &seconds);

        let weight = weight(width);
        if let Some(found) = fit.curvature_of_trace(&beta, &weight) {
            let want = Array2::from_shape_fn((width, width), |(a, b)| {
                (&weight * &second(&unit(width, a), &unit(width, b))).sum()
            });
            same("the curvature of a trace", &entries([found]), &entries([want]));
        }

        let columns = |seed: f64, count: usize| {
            Array2::from_shape_fn((width, count), |(i, j)| {
                (seed * (3 * i + 5 * j + 1) as f64).sin()
            })
        };
        let pairs: Vec<(usize, usize)> =
            (0..4).flat_map(|b| (0..=b).map(move |a| (a, b))).collect();
        let (factor, directions) = (columns(0.7, 3), columns(1.1, 4));
        let modes = columns(1.9, pairs.len());
        let traces = information
            .projected_second_correction_traces(&factor, &modes, &directions, &pairs)
            .expect("traces")
            .expect("traces");
        let want = pairs.iter().enumerate().map(|(pair, &(a, b))| {
            let [a, b] = [a, b].map(|column| directions.column(column).to_owned());
            let moved = first(&modes.column(pair).to_owned()) + second(&a, &b);
            factor.t().dot(&moved).dot(&factor).diag().sum()
        });
        same("the traces of a correction", &traces, &want.collect());

        let whole = information.hessian_dense().expect("information").expect("information");
        let score = information.joint_gradient_evaluation().expect("score").expect("score");
        let blocks = family.evaluate(&states).expect("blocks");
        let [found, want] =
            [blocks.log_likelihood, score.log_likelihood].map(|value| Array1::from_elem(1, value));
        same("the log-likelihood", &found, &want);
        let mut start = 0;
        for (block, set) in blocks.blockworking_sets.iter().enumerate() {
            let BlockWorkingSet::ExactNewton { gradient, hessian } = set else {
                panic!("{case}: block {block} has no information of its own");
            };
            let own = start..start + gradient.len();
            start = own.end;
            let want = score.gradient.slice(s![own.clone()]).to_owned();
            same(&format!("the score of block {block}"), gradient, &want);
            let want = whole.slice(s![own.clone(), own]).to_owned();
            let found = entries([hessian.to_dense()]);
            same(&format!("the information of block {block}"), &found, &entries([want]));
        }
        assert_eq!(start, width, "{case}: the blocks hold all coefficients");
    }
}

#[test]
fn a_derivative_that_does_not_exist_is_refused_by_name() {
    let fit = RIGID.still();
    let [beta, _, v] = fit.coefficients();
    let workspace = fit.hyperparameters(&beta);
    let refusals = [
        workspace.second_order_terms(LOG_FRAILTY, 0).err(),
        workspace.hessian_second_directional_derivative_all_beta_axes(LOG_FRAILTY, &v).err(),
        workspace
            .second_order_hessian_directional_derivative_all_beta_axes(LOG_FRAILTY, LOG_FRAILTY)
            .err(),
    ];
    for refusal in refusals {
        let refusal = refusal.expect("a learned frailty scale has no such derivative");
        assert!(refusal.contains("log frailty scale"), "{refusal}");
    }

    // Channels whose time margin nobody stored: nothing says how a length scale moves them.
    let mut family = FOLLOW_UP.still().family;
    let channels = family.slope_layout.follow_up().expect("channels along follow-up").clone();
    let exit = family.slope_layout.coefficient_design().clone();
    family.slope_layout = SlopeLayout::from(exit)
        .with_follow_up(channels.entry, channels.derivative_exit)
        .expect("a slope along follow-up");
    let still = |columns: usize| design_derivative(0, design(0, columns, 0.5), Vec::new());
    let fit = Fit::new(family, still(2), still(4));
    let refusal = fit
        .hyperparameters(&fit.coefficients()[0])
        .first_order_terms(SLOPE_DESIGN)
        .expect_err("a length scale of the slope has no derivative here");
    assert!(refusal.contains("follow-up-varying slope"), "{refusal}");
}
