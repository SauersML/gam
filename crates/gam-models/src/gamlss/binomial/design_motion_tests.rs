//! The design-motion terms of the binomial families against Richardson
//! differences of the quantity one order below, starting from the
//! log-likelihood, and the implicit-design route against the dense one.
use super::*;
use crate::custom_family::EmbeddedImplicitPsiDerivativeOperator;
use gam_problem::ExactNewtonJointPsiTerms;
use gam_terms::basis::{ImplicitDesignPsiDerivative, initializewiggle_knots_from_seed};

const N: usize = 12;
const PT: usize = 3;
const PLS: usize = 2;

fn design(columns: usize, phase: f64) -> Array2<f64> {
    Array2::from_shape_fn((N, columns), |(i, j)| {
        0.5 * (phase + 0.37 * i as f64 + 1.3 * j as f64).sin()
    })
}

/// `X(ψ)` of a block that several ψ move quadratically.
struct MovingBlock {
    base: Array2<f64>,
    first: Vec<Array2<f64>>,
    second: Vec<Vec<Array2<f64>>>,
}

impl MovingBlock {
    fn new(columns: usize, axes: usize, phase: f64) -> Self {
        Self {
            base: design(columns, phase),
            first: (0..axes)
                .map(|a| design(columns, phase + 2.1 + a as f64))
                .collect(),
            second: (0..axes)
                .map(|a| {
                    (0..axes)
                        .map(|b| design(columns, phase + 5.3 + (a + b) as f64))
                        .collect()
                })
                .collect(),
        }
    }

    fn first_at(&self, a: usize, psi: &[f64]) -> Array2<f64> {
        let mut moved = self.first[a].clone();
        for (second, &step) in self.second[a].iter().zip(psi) {
            moved.scaled_add(step, second);
        }
        moved
    }

    fn at(&self, psi: &[f64]) -> Array2<f64> {
        let mut moved = self.base.clone();
        for (a, &step) in psi.iter().enumerate() {
            moved.scaled_add(0.5 * step, &(&self.first[a] + &self.first_at(a, psi)));
        }
        moved
    }

    fn derivatives(&self, psi: &[f64]) -> Vec<CustomFamilyBlockPsiDerivative> {
        (0..self.first.len())
            .map(|a| axis(self.first_at(a, psi), self.second[a].clone()))
            .collect()
    }
}

fn axis(x_psi: Array2<f64>, x_psi_psi: Vec<Array2<f64>>) -> CustomFamilyBlockPsiDerivative {
    let p = x_psi.ncols();
    CustomFamilyBlockPsiDerivative {
        penalty_index: None,
        x_psi,
        s_psi: Array2::zeros((p, p)),
        s_psi_components: None,
        s_psi_penalty_components: None,
        s_psi_psi: Some(vec![Array2::zeros((p, p)); x_psi_psi.len()]),
        x_psi_psi: Some(x_psi_psi),
        s_psi_psi_components: None,
        s_psi_psi_penalty_components: None,
        implicit_operator: None,
        implicit_axis: 0,
        implicit_group_id: None,
    }
}

/// `(4·D(h/2) − D(h))/3` with `D` the central difference.
fn richardson(f: impl Fn(f64) -> Array2<f64>) -> Array2<f64> {
    let central = |h: f64| (f(h) - f(-h)) / (2.0 * h);
    let step = 2e-3;
    (central(0.5 * step) * 4.0 - central(step)) / 3.0
}

fn assert_close(got: &Array2<f64>, want: &Array2<f64>, tolerance: f64, label: &str) {
    assert_eq!(got.dim(), want.dim(), "{label}: shape");
    let scale = want.iter().fold(0.0_f64, |scale, v| scale.max(v.abs()));
    let worst = got
        .iter()
        .zip(want)
        .fold(0.0_f64, |worst, (g, w)| worst.max((g - w).abs()));
    assert!(scale > 1e-6, "{label}: the reference vanishes");
    assert!(
        worst <= tolerance * scale,
        "{label}: differs by {worst:.3e} on a scale of {scale:.3e}"
    );
}

fn scalar(value: f64) -> Array2<f64> {
    Array2::from_elem((1, 1), value)
}

fn column(vector: &Array1<f64>) -> Array2<f64> {
    vector.clone().insert_axis(Axis(1))
}

/// The hooks of one family as functions of the designs and all coefficients.
struct Hooks<'a> {
    loss: &'a dyn Fn(&Array2<f64>, &Array2<f64>, &Array1<f64>) -> f64,
    first: &'a dyn Fn(
        &[Vec<CustomFamilyBlockPsiDerivative>],
        usize,
        &Array2<f64>,
        &Array2<f64>,
        &Array1<f64>,
    ) -> ExactNewtonJointPsiTerms,
    second: &'a dyn Fn(
        &[Vec<CustomFamilyBlockPsiDerivative>],
        usize,
        usize,
        &Array2<f64>,
        &Array2<f64>,
        &Array1<f64>,
    ) -> ExactNewtonJointPsiSecondOrderTerms,
    drift: &'a dyn Fn(
        &[Vec<CustomFamilyBlockPsiDerivative>],
        usize,
        &Array1<f64>,
        &Array2<f64>,
        &Array2<f64>,
        &Array1<f64>,
    ) -> Array2<f64>,
    beta: Array1<f64>,
    blocks: usize,
}

/// Two ψ move the threshold design and one moves the log-sigma design.
fn check_against_differences(hooks: &Hooks<'_>) {
    let threshold = MovingBlock::new(PT, 2, 0.4);
    let log_sigma = MovingBlock::new(PLS, 1, 1.9);
    let designs = |psi: &[f64; 3]| (threshold.at(&psi[..2]), log_sigma.at(&psi[2..]));
    let blocks_at = |psi: &[f64; 3]| {
        let mut blocks = vec![
            threshold.derivatives(&psi[..2]),
            log_sigma.derivatives(&psi[2..]),
        ];
        blocks.resize_with(hooks.blocks, Vec::new);
        blocks
    };
    let first = |a: usize, psi: &[f64; 3], beta: &Array1<f64>| {
        let (x_t, x_ls) = designs(psi);
        (hooks.first)(&blocks_at(psi), a, &x_t, &x_ls, beta)
    };
    let along = |b: usize, h: f64| {
        let mut psi = [0.0; 3];
        psi[b] = h;
        psi
    };
    let origin = [0.0; 3];
    let (x_t, x_ls) = designs(&origin);
    let blocks = blocks_at(&origin);
    let beta = &hooks.beta;
    let direction = Array1::from_shape_fn(beta.len(), |j| 0.3 + 0.2 * (1.7 * j as f64).cos());
    for a in 0..3 {
        let terms = first(a, &origin, beta);
        assert_close(
            &scalar(terms.objective_psi),
            &richardson(|h| {
                let (x_t, x_ls) = designs(&along(a, h));
                scalar((hooks.loss)(&x_t, &x_ls, beta))
            }),
            1e-7,
            &format!("value along {a}"),
        );
        for j in 0..beta.len() {
            let moved = |h: f64| {
                let mut moved = beta.clone();
                moved[j] += h;
                first(a, &origin, &moved)
            };
            assert_close(
                &scalar(1.0 + terms.score_psi[j]),
                &richardson(|h| scalar(h + moved(h).objective_psi)),
                1e-7,
                &format!("score {j} along {a}"),
            );
            assert_close(
                &terms.hessian_psi.column(j).to_owned().insert_axis(Axis(1)),
                &richardson(|h| column(&moved(h).score_psi)),
                1e-7,
                &format!("Hessian column {j} along {a}"),
            );
        }
        assert_close(
            &(hooks.drift)(&blocks, a, &direction, &x_t, &x_ls, beta),
            &richardson(|h| first(a, &origin, &(beta + &(&direction * h))).hessian_psi),
            1e-6,
            &format!("Hessian drift along {a}"),
        );
        for b in 0..3 {
            let second = (hooks.second)(&blocks, a, b, &x_t, &x_ls, beta);
            assert_close(
                &scalar(second.objective_psi_psi),
                &richardson(|h| scalar(first(a, &along(b, h), beta).objective_psi)),
                1e-6,
                &format!("second value along {a}, {b}"),
            );
            assert_close(
                &column(&second.score_psi_psi),
                &richardson(|h| column(&first(a, &along(b, h), beta).score_psi)),
                1e-6,
                &format!("second score along {a}, {b}"),
            );
            assert_close(
                &second.hessian_psi_psi,
                &richardson(|h| first(a, &along(b, h), beta).hessian_psi),
                1e-6,
                &format!("second Hessian along {a}, {b}"),
            );
        }
    }
}

fn responses() -> (Array1<f64>, Array1<f64>) {
    (
        Array1::from_shape_fn(N, |i| if i % 3 == 0 { 0.0 } else { 1.0 }),
        Array1::from_shape_fn(N, |i| if i == 4 { 0.0 } else { 0.6 + 0.1 * i as f64 }),
    )
}

fn block(design: &Array2<f64>, beta: ArrayView1<'_, f64>) -> ParameterBlockState {
    ParameterBlockState {
        beta: beta.to_owned(),
        eta: design.dot(&beta),
    }
}

fn plain_family(link: StandardLink) -> BinomialLocationScaleFamily {
    let (y, weights) = responses();
    BinomialLocationScaleFamily {
        y,
        weights,
        link_kind: InverseLink::Standard(link),
        threshold_design: None,
        log_sigma_design: None,
        policy: gam_runtime::resource::ResourcePolicy::default_library(),
        jeffreys_armed: false,
    }
}

fn plain_states(
    x_t: &Array2<f64>,
    x_ls: &Array2<f64>,
    beta: &Array1<f64>,
) -> Vec<ParameterBlockState> {
    vec![
        block(x_t, beta.slice(s![..PT])),
        block(x_ls, beta.slice(s![PT..])),
    ]
}

fn plain_beta() -> Array1<f64> {
    Array1::from_vec(vec![0.7, -0.4, 0.9, 0.5, -0.3])
}

#[test]
fn location_scale_design_motion_matches_differences_932() {
    for link in [StandardLink::Probit, StandardLink::CLogLog] {
        let family = plain_family(link);
        check_against_differences(&Hooks {
            loss: &|x_t, x_ls, beta| {
                -family
                    .log_likelihood_only(&plain_states(x_t, x_ls, beta))
                    .expect("log-likelihood")
            },
            first: &|blocks, a, x_t, x_ls, beta| {
                family
                    .exact_newton_joint_psi_terms_from_designs(
                        &plain_states(x_t, x_ls, beta),
                        blocks,
                        a,
                        x_t,
                        x_ls,
                    )
                    .expect("first order")
                    .expect("the ψ moves a design")
            },
            second: &|blocks, a, b, x_t, x_ls, beta| {
                family
                    .exact_newton_joint_psisecond_order_terms_from_designs(
                        &plain_states(x_t, x_ls, beta),
                        blocks,
                        a,
                        b,
                        x_t,
                        x_ls,
                    )
                    .expect("second order")
                    .expect("both ψ move a design")
            },
            drift: &|blocks, a, u, x_t, x_ls, beta| {
                family
                    .exact_newton_joint_psihessian_directional_derivative_from_designs(
                        &plain_states(x_t, x_ls, beta),
                        blocks,
                        a,
                        u,
                        x_t,
                        x_ls,
                    )
                    .expect("drift")
                    .expect("the ψ moves a design")
            },
            beta: plain_beta(),
            blocks: 2,
        });
    }
}

#[test]
fn wiggle_design_motion_matches_differences_932() {
    let (y, weights) = responses();
    let seed = Array1::linspace(-1.5, 1.5, 40);
    let family = BinomialLocationScaleWiggleFamily {
        y,
        weights,
        link_kind: InverseLink::Standard(StandardLink::Probit),
        threshold_design: None,
        log_sigma_design: None,
        wiggle_knots: initializewiggle_knots_from_seed(seed.view(), 3, 3).expect("knots"),
        wiggle_degree: 3,
        policy: gam_runtime::resource::ResourcePolicy::default_library(),
        jeffreys_armed: false,
    };
    let width = family.wiggle_design(seed.view()).expect("basis").ncols();
    let states = |x_t: &Array2<f64>, x_ls: &Array2<f64>, beta: &Array1<f64>| {
        let mut states = plain_states(x_t, x_ls, &beta.slice(s![..PT + PLS]).to_owned());
        let q0 = Array1::from_shape_fn(N, |i| -states[0].eta[i] * (-states[1].eta[i]).exp());
        let basis = family.wiggle_design(q0.view()).expect("basis");
        states.push(block(&basis, beta.slice(s![PT + PLS..])));
        states
    };
    let beta = Array1::from_iter(
        plain_beta()
            .into_iter()
            .chain((0..width).map(|j| 0.12 + 0.05 * (1.1 * j as f64).sin())),
    );
    check_against_differences(&Hooks {
        loss: &|x_t, x_ls, beta| {
            -family
                .log_likelihood_only(&states(x_t, x_ls, beta))
                .expect("log-likelihood")
        },
        first: &|blocks, a, x_t, x_ls, beta| {
            family
                .exact_newton_joint_psi_terms_from_designs(
                    &states(x_t, x_ls, beta),
                    blocks,
                    a,
                    x_t,
                    x_ls,
                )
                .expect("first order")
                .expect("the ψ moves a design")
        },
        second: &|blocks, a, b, x_t, x_ls, beta| {
            family
                .exact_newton_joint_psisecond_order_terms_from_designs(
                    &states(x_t, x_ls, beta),
                    blocks,
                    a,
                    b,
                    x_t,
                    x_ls,
                )
                .expect("second order")
                .expect("both ψ move a design")
        },
        drift: &|blocks, a, u, x_t, x_ls, beta| {
            family
                .exact_newton_joint_psihessian_directional_derivative_from_designs(
                    &states(x_t, x_ls, beta),
                    blocks,
                    a,
                    u,
                    x_t,
                    x_ls,
                )
                .expect("drift")
                .expect("the ψ moves a design")
        },
        beta,
        blocks: 3,
    });
}

#[test]
fn mean_wiggle_design_motion_matches_differences_932() {
    let (y, weights) = responses();
    let moving = MovingBlock::new(PT, 1, 0.4);
    let eta = moving.base.dot(&ndarray::array![0.5, -0.4, 0.3]);
    let dynamic = BinomialMeanWiggleFamily {
        y,
        weights,
        link_kind: InverseLink::Standard(StandardLink::Probit),
        wiggle_knots: initializewiggle_knots_from_seed(eta.view(), 3, 3).expect("knots"),
        wiggle_degree: 3,
        policy: gam_runtime::resource::ResourcePolicy::default_library(),
        frozen_warp_design: None,
    };
    let basis = dynamic.wiggle_design(eta.view()).expect("basis");
    let frozen = BinomialMeanWiggleFamily {
        frozen_warp_design: Some(Arc::new(basis.clone())),
        ..dynamic.clone()
    };
    let beta = Array1::from_iter(
        [0.5, -0.4, 0.3]
            .into_iter()
            .chain((0..basis.ncols()).map(|j| 0.12 + 0.05 * (1.1 * j as f64).sin())),
    );
    let spec = |design: &Array2<f64>| ParameterBlockSpec {
        name: "block".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(design.clone())),
        offset: Array1::zeros(N),
        penalties: vec![],
        nullspace_dims: vec![],
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: None,
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    };
    let specs = [spec(&moving.base), spec(&basis)];
    let layout = crate::custom_family::CustomFamilyHyperLayout::new(
        vec![moving.derivatives(&[0.0]), Vec::new()],
        Vec::new(),
        Array1::zeros(1),
    )
    .expect("one ψ moves the mean design");
    for family in [&dynamic, &frozen] {
        let states = |x: &Array2<f64>, beta: &Array1<f64>| {
            let mean = block(x, beta.slice(s![..PT]));
            let live = family.wiggle_design(mean.eta.view()).expect("basis");
            let warp = family.frozen_warp_design.as_deref().unwrap_or(&live);
            let wiggle = block(warp, beta.slice(s![PT..]));
            vec![mean, wiggle]
        };
        let first = |beta: &Array1<f64>| {
            family
                .exact_newton_joint_psi_terms(&states(&moving.base, beta), &specs, &layout, 0)
                .expect("first order")
                .expect("the ψ moves the mean design")
        };
        let terms = first(&beta);
        assert_close(
            &scalar(terms.objective_psi),
            &richardson(|h| {
                let states = states(&moving.at(&[h]), &beta);
                scalar(-family.log_likelihood_only(&states).expect("log-likelihood"))
            }),
            1e-7,
            "value",
        );
        for j in 0..beta.len() {
            let moved = |h: f64| {
                let mut moved = beta.clone();
                moved[j] += h;
                first(&moved)
            };
            assert_close(
                &scalar(1.0 + terms.score_psi[j]),
                &richardson(|h| scalar(h + moved(h).objective_psi)),
                1e-7,
                &format!("score {j}"),
            );
            assert_close(
                &terms.hessian_psi.column(j).to_owned().insert_axis(Axis(1)),
                &richardson(|h| column(&moved(h).score_psi)),
                1e-7,
                &format!("Hessian column {j}"),
            );
        }
    }
}

#[test]
fn an_implicit_design_moves_like_its_dense_matrix_932() {
    let radial = |phase: f64| Array1::from_shape_fn(N * PT, |k| 0.4 * (phase + 0.61 * k as f64).cos());
    let base = Arc::new(ImplicitDesignPsiDerivative::new(
        radial(0.2),
        radial(1.1),
        radial(2.3),
        Array2::from_shape_fn((N * PT, 1), |(k, _)| 0.2 + 0.01 * k as f64),
        None,
        None,
        N,
        PT,
        0,
        1,
    ));
    let dense = axis(
        base.materialize_first(0).expect("first derivative"),
        vec![base.materialize_second_diag(0).expect("second derivative")],
    );
    let mut implicit = axis(Array2::zeros((0, 0)), vec![Array2::zeros((0, 0))]);
    implicit.implicit_operator = Some(Arc::new(
        EmbeddedImplicitPsiDerivativeOperator::new(base, 0..PT, PT).expect("operator"),
    ));
    let family = plain_family(StandardLink::Logit);
    let (x_t, x_ls) = (design(PT, 0.4), design(PLS, 1.9));
    let states = plain_states(&x_t, &x_ls, &plain_beta());
    let direction = Array1::from_shape_fn(PT + PLS, |j| 0.4 - 0.1 * j as f64);
    let [(first, second, drift), (first_dense, second_dense, drift_dense)] =
        [implicit, dense].map(|derivative| {
            let blocks = vec![vec![derivative], Vec::new()];
            (
                family
                    .exact_newton_joint_psi_terms_from_designs(&states, &blocks, 0, &x_t, &x_ls)
                    .expect("first order")
                    .expect("the ψ moves a design"),
                family
                    .exact_newton_joint_psisecond_order_terms_from_designs(
                        &states, &blocks, 0, 0, &x_t, &x_ls,
                    )
                    .expect("second order")
                    .expect("the ψ moves a design"),
                family
                    .exact_newton_joint_psihessian_directional_derivative_from_designs(
                        &states, &blocks, 0, &direction, &x_t, &x_ls,
                    )
                    .expect("drift")
                    .expect("the ψ moves a design"),
            )
        });
    let operator = first
        .hessian_psi_operator
        .expect("an implicit design keeps its Hessian motion as an operator");
    let tolerance = 1e-13;
    assert_close(
        &operator.to_dense(),
        &first_dense.hessian_psi,
        tolerance,
        "first Hessian",
    );
    assert_close(
        &column(&first.score_psi),
        &column(&first_dense.score_psi),
        tolerance,
        "first score",
    );
    assert_close(
        &column(&second.score_psi_psi),
        &column(&second_dense.score_psi_psi),
        tolerance,
        "second score",
    );
    assert_close(
        &second.hessian_psi_psi,
        &second_dense.hessian_psi_psi,
        tolerance,
        "second Hessian",
    );
    assert_close(&drift, &drift_dense, tolerance, "Hessian drift");
}
