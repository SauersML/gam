#![cfg(test)]
//! The design-motion terms of every family with likelihood rows against
//! Richardson differences of the quantity one order below, starting from the
//! log-likelihood; a row subsample against reweighted rows; an implicit design
//! against its dense matrix; and the outer Hessian they enter against
//! differences of its gradient.

use super::*;
use crate::custom_family::{CustomFamilyHyperLayout, EmbeddedImplicitPsiDerivativeOperator};
use gam_problem::EvalMode;
use crate::survival::location_scale::{
    ResidualDistribution, SurvivalLocationScaleFamily, residual_distribution_inverse_link,
};
use gam_terms::basis::{ImplicitDesignPsiDerivative, initializewiggle_knots_from_seed};

const N: usize = 12;
const PT: usize = 3;
const PLS: usize = 2;
/// Large enough that σ = b + exp(η) is far from exp(η).
const SIGMA_FLOOR: f64 = 0.2;

fn design(rows: usize, columns: usize, phase: f64) -> Array2<f64> {
    Array2::from_shape_fn((rows, columns), |(i, j)| {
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
        Self::stacked(1, columns, axes, phase)
    }

    /// A design of `copies` copies of the rows.
    fn stacked(copies: usize, columns: usize, axes: usize, phase: f64) -> Self {
        let design = |shift: f64| design(copies * N, columns, phase + shift);
        Self {
            base: design(0.0),
            first: (0..axes).map(|a| design(2.1 + a as f64)).collect(),
            second: (0..axes)
                .map(|a| (0..axes).map(|b| design(5.3 + (a + b) as f64)).collect())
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

/// A family as a function of its case weights and predictor designs, which ψ
/// move. `warp` is the wiggle's basis at the states of the predictor blocks, and
/// `third_direction` says that the family has the terms along every axis.
struct Case<'a, F> {
    build: &'a dyn Fn(Array1<f64>, &[Array2<f64>]) -> F,
    predictors: Vec<MovingBlock>,
    warp: Option<&'a dyn Fn(&F, &[ParameterBlockState]) -> Array2<f64>>,
    beta: Array1<f64>,
    third_direction: bool,
}

impl<F: CustomFamily> Case<'_, F> {
    fn designs(&self, psi: &[f64]) -> Vec<Array2<f64>> {
        self.by_block(psi)
            .map(|(block, psi)| block.at(psi))
            .collect()
    }

    /// The predictor blocks with their own ψ.
    fn by_block<'b>(&'b self, psi: &'b [f64]) -> impl Iterator<Item = (&'b MovingBlock, &'b [f64])> {
        self.predictors.iter().scan(psi, |rest, block| {
            let (own, others) = rest.split_at(block.first.len());
            *rest = others;
            Some((block, own))
        })
    }

    fn states(&self, family: &F, designs: &[Array2<f64>], beta: &Array1<f64>) -> Vec<ParameterBlockState> {
        let mut start = 0;
        let mut states: Vec<ParameterBlockState> = designs
            .iter()
            .map(|design| {
                let range = start..start + design.ncols();
                start = range.end;
                block(design, beta.slice(s![range]))
            })
            .collect();
        if let Some(warp) = self.warp {
            let basis = warp(family, &states);
            states.push(block(&basis, beta.slice(s![start..])));
        }
        states
    }

    fn workspace(
        &self,
        family: &F,
        psi: &[f64],
        beta: &Array1<f64>,
        options: &BlockwiseFitOptions,
    ) -> Arc<dyn ExactNewtonJointPsiWorkspace> {
        let designs = self.designs(psi);
        let states = self.states(family, &designs, beta);
        let mut specs: Vec<ParameterBlockSpec> = designs.iter().map(spec).collect();
        let mut derivatives: Vec<_> = self
            .by_block(psi)
            .map(|(block, psi)| block.derivatives(psi))
            .collect();
        if self.warp.is_some() {
            specs.push(spec(&Array2::zeros((N, states[designs.len()].beta.len()))));
            derivatives.push(Vec::new());
        }
        let layout = CustomFamilyHyperLayout::new(derivatives, Vec::new(), Array1::zeros(psi.len()))
            .expect("layout");
        family
            .exact_newton_joint_psi_workspace_with_options(&states, &specs, &layout, options)
            .expect("design-motion workspace")
            .expect("the family has design motion")
    }

    fn axes(&self) -> usize {
        self.predictors.iter().map(|block| block.first.len()).sum()
    }

    fn direction(&self) -> Array1<f64> {
        Array1::from_shape_fn(self.beta.len(), |j| 0.3 + 0.2 * (1.7 * j as f64).cos())
    }

    fn check(&self) {
        self.check_against_differences();
        self.check_subsample();
    }

    fn check_against_differences(&self) {
        let full = BlockwiseFitOptions::default();
        let family_at = |psi: &[f64]| (self.build)(case_weights(), &self.designs(psi));
        let workspace_at = |psi: &[f64], beta: &Array1<f64>| {
            self.workspace(&family_at(psi), psi, beta, &full)
        };
        let first = |a: usize, psi: &[f64], beta: &Array1<f64>| {
            workspace_at(psi, beta)
                .first_order_terms(a)
                .expect("first order")
                .expect("the ψ moves a design")
        };
        let along = |b: usize, h: f64| {
            let mut psi = vec![0.0; self.axes()];
            psi[b] = h;
            psi
        };
        let origin = vec![0.0; self.axes()];
        let beta = &self.beta;
        let workspace = workspace_at(&origin, beta);
        let direction = self.direction();
        let along_beta = |j: usize, h: f64| {
            let mut moved = beta.clone();
            moved[j] += h;
            workspace_at(&origin, &moved)
        };
        for a in 0..self.axes() {
            let terms = first(a, &origin, beta);
            assert_close(
                &scalar(terms.objective_psi),
                &richardson(|h| {
                    let (family, designs) = (family_at(&along(a, h)), self.designs(&along(a, h)));
                    let states = self.states(&family, &designs, beta);
                    scalar(-family.log_likelihood_only(&states).expect("log-likelihood"))
                }),
                1e-7,
                &format!("value along {a}"),
            );
            for j in 0..beta.len() {
                let moved = |h: f64| {
                    let terms = along_beta(j, h).first_order_terms(a).expect("first order");
                    terms.expect("the ψ moves a design")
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
                &drift(&*workspace, a, &direction),
                &richardson(|h| first(a, &origin, &(beta + &(&direction * h))).hessian_psi),
                1e-6,
                &format!("Hessian drift along {a}"),
            );
            for b in 0..self.axes() {
                let second = second_order(&*workspace, a, b);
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
                if !self.third_direction {
                    continue;
                }
                let every_axis = workspace
                    .second_order_hessian_directional_derivative_all_beta_axes(a, b)
                    .expect("second Hessian along every axis")
                    .expect("both ψ move a design");
                for (j, got) in every_axis.iter().enumerate() {
                    assert_close(
                        got,
                        &richardson(|h| second_order(&*along_beta(j, h), a, b).hessian_psi_psi),
                        1e-6,
                        &format!("second Hessian along {a}, {b} and coefficient {j}"),
                    );
                }
            }
            if self.third_direction {
                let every_axis = workspace
                    .hessian_second_directional_derivative_all_beta_axes(a, &direction)
                    .expect("Hessian drift along every axis")
                    .expect("the ψ moves a design");
                for (j, got) in every_axis.iter().enumerate() {
                    assert_close(
                        got,
                        &richardson(|h| drift(&*along_beta(j, h), a, &direction)),
                        1e-6,
                        &format!("Hessian drift along {a} and coefficient {j}"),
                    );
                }
            }
        }
    }

    /// The likelihood is linear in the case weights, so a sampled row counts as
    /// one whose case weight is multiplied by its sampling weight.
    fn check_subsample(&self) {
        let sampling = [(1_usize, 2.5), (3, 1.25), (6, 4.0), (7, 1.0), (10, 3.0)];
        let mut reweighted = Array1::<f64>::zeros(N);
        for (row, factor) in sampling {
            reweighted[row] = factor * case_weights()[row];
        }
        let sampled = BlockwiseFitOptions {
            outer_score_subsample: Some(Arc::new(
                crate::outer_subsample::OuterScoreSubsample::from_weighted_rows(
                    sampling
                        .map(|(index, weight)| crate::outer_subsample::WeightedOuterRow {
                            index,
                            weight,
                            stratum: 0,
                        })
                        .to_vec(),
                    N,
                    932,
                ),
            )),
            ..BlockwiseFitOptions::default()
        };
        let origin = vec![0.0; self.axes()];
        let [got, want] = [(case_weights(), sampled), (reweighted, BlockwiseFitOptions::default())]
            .map(|(weights, options)| {
                let family = (self.build)(weights, &self.designs(&origin));
                self.workspace(&family, &origin, &self.beta, &options)
            });
        let last = self.axes() - 1;
        let terms = |workspace: &dyn ExactNewtonJointPsiWorkspace| {
            let first = workspace
                .first_order_terms(0)
                .expect("first order")
                .expect("the ψ moves a design");
            [
                scalar(first.objective_psi),
                column(&first.score_psi),
                first.hessian_psi,
                second_order(workspace, 0, last).hessian_psi_psi,
                drift(workspace, last, &self.direction()),
            ]
        };
        for (term, (got, want)) in terms(&*got).iter().zip(&terms(&*want)).enumerate() {
            assert_close(got, want, 1e-12, &format!("sampled term {term}"));
        }
    }
}

fn second_order(
    workspace: &dyn ExactNewtonJointPsiWorkspace,
    a: usize,
    b: usize,
) -> ExactNewtonJointPsiSecondOrderTerms {
    workspace
        .second_order_terms(a, b)
        .expect("second order")
        .expect("both ψ move a design")
}

fn drift(workspace: &dyn ExactNewtonJointPsiWorkspace, a: usize, u: &Array1<f64>) -> Array2<f64> {
    match workspace.hessian_directional_derivative(a, u).expect("drift") {
        Some(gam_problem::DriftDerivResult::Dense(drift)) => drift,
        _ => panic!("the Hessian drift along ψ {a} is a matrix"),
    }
}

fn dense(design: Array2<f64>) -> DesignMatrix {
    DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(design))
}

/// The solver's spec has the first copy of a stacked design.
fn spec(design: &Array2<f64>) -> ParameterBlockSpec {
    ParameterBlockSpec {
        name: "block".to_string(),
        design: dense(design.slice(s![..N, ..]).to_owned()),
        offset: Array1::zeros(N),
        penalties: vec![],
        nullspace_dims: vec![],
        initial_log_lambdas: Array1::zeros(0),
        initial_beta: None,
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    }
}

fn block(design: &Array2<f64>, beta: ArrayView1<'_, f64>) -> ParameterBlockState {
    ParameterBlockState {
        beta: beta.to_owned(),
        eta: design.dot(&beta),
    }
}

fn case_weights() -> Array1<f64> {
    Array1::from_shape_fn(N, |i| if i == 4 { 0.0 } else { 0.6 + 0.1 * i as f64 })
}

fn binary_response() -> Array1<f64> {
    Array1::from_shape_fn(N, |i| if i % 3 == 0 { 0.0 } else { 1.0 })
}

fn real_response() -> Array1<f64> {
    Array1::from_shape_fn(N, |i| 0.9 * (0.8 * i as f64).cos())
}

/// Two ψ move the location design and one moves the log-σ design.
fn location_scale_predictors() -> Vec<MovingBlock> {
    vec![MovingBlock::new(PT, 2, 0.4), MovingBlock::new(PLS, 1, 1.9)]
}

/// The location part puts the warp's index where [`mean_beta`] does.
fn location_scale_beta() -> Array1<f64> {
    Array1::from_vec(vec![1.3, 0.9, -0.5, 0.5, -0.3])
}

fn with_warp(beta: Array1<f64>, width: usize) -> Array1<f64> {
    beta.into_iter()
        .chain((0..width).map(|j| 0.12 + 0.05 * (1.1 * j as f64).sin()))
        .collect()
}

fn wiggle_knots() -> Array1<f64> {
    let seed = Array1::linspace(-1.5, 1.5, 40);
    initializewiggle_knots_from_seed(seed.view(), 3, 3).expect("knots")
}

/// The number of functions in the basis over [`wiggle_knots`].
fn wiggle_width() -> usize {
    monotone_wiggle_basis_with_derivative_order(Array1::zeros(1).view(), &wiggle_knots(), 3, 0)
        .expect("basis")
        .ncols()
}

fn binomial(link: StandardLink, weights: Array1<f64>) -> BinomialLocationScaleFamily {
    BinomialLocationScaleFamily {
        y: binary_response(),
        weights,
        link_kind: InverseLink::Standard(link),
        threshold_design: None,
        log_sigma_design: None,
        policy: gam_runtime::resource::ResourcePolicy::default_library(),
        jeffreys_armed: false,
    }
}

#[test]
fn binomial_design_motion_matches_differences_932() {
    for link in [StandardLink::Probit, StandardLink::CLogLog] {
        Case {
            build: &|weights, _| binomial(link, weights),
            predictors: location_scale_predictors(),
            warp: None,
            beta: location_scale_beta(),
            third_direction: false,
        }
        .check();
    }
}

#[test]
fn gaussian_design_motion_matches_differences_932() {
    Case {
        build: &|weights, _| GaussianLocationScaleFamily {
            y: real_response(),
            weights,
            mu_design: None,
            log_sigma_design: None,
            sigma_floor: SIGMA_FLOOR,
            policy: gam_runtime::resource::ResourcePolicy::default_library(),
            cached_row_scalars: std::sync::RwLock::new(None),
        },
        predictors: location_scale_predictors(),
        warp: None,
        beta: location_scale_beta(),
        third_direction: false,
    }
    .check();
}

#[test]
fn binomial_wiggle_design_motion_matches_differences_932() {
    Case {
        build: &|weights, _| BinomialLocationScaleWiggleFamily {
            y: binary_response(),
            weights,
            link_kind: InverseLink::Standard(StandardLink::Probit),
            threshold_design: None,
            log_sigma_design: None,
            wiggle_knots: wiggle_knots(),
            wiggle_degree: 3,
            policy: gam_runtime::resource::ResourcePolicy::default_library(),
            jeffreys_armed: false,
        },
        predictors: location_scale_predictors(),
        warp: Some(&|family, states| {
            let q0 = Array1::from_shape_fn(N, |i| -states[0].eta[i] * (-states[1].eta[i]).exp());
            family.wiggle_design(q0.view()).expect("basis")
        }),
        beta: with_warp(location_scale_beta(), wiggle_width()),
        third_direction: false,
    }
    .check();
}

#[test]
fn gaussian_wiggle_design_motion_matches_differences_932() {
    Case {
        build: &|weights, _| GaussianLocationScaleWiggleFamily {
            y: real_response(),
            weights,
            mu_design: None,
            log_sigma_design: None,
            sigma_floor: SIGMA_FLOOR,
            wiggle_knots: wiggle_knots(),
            wiggle_degree: 3,
            policy: gam_runtime::resource::ResourcePolicy::default_library(),
            jeffreys_armed: false,
        },
        predictors: location_scale_predictors(),
        warp: Some(&|family, states| family.wiggle_design(states[0].eta.view()).expect("basis")),
        beta: with_warp(location_scale_beta(), wiggle_width()),
        third_direction: false,
    }
    .check();
}

fn mean_wiggle(link: StandardLink, weights: Array1<f64>) -> BinomialMeanWiggleFamily {
    BinomialMeanWiggleFamily {
        y: binary_response(),
        weights,
        link_kind: InverseLink::Standard(link),
        warp: CentredWarp::new(&wiggle_knots(), 3).expect("warp"),
        policy: gam_runtime::resource::ResourcePolicy::default_library(),
        straight: false,
    }
}

/// The rows' indices lie in every interval of [`wiggle_knots`], so each basis
/// function is in use, and none within a difference step of a knot.
fn mean_beta() -> Array1<f64> {
    Array1::from_vec(vec![1.3, 0.9, -0.5])
}

/// The warp basis at the index of [`mean_beta`] on `design`.
fn warp_basis(design: &Array2<f64>) -> Array2<f64> {
    mean_wiggle(StandardLink::Probit, case_weights())
        .wiggle_design(design.dot(&mean_beta()).view())
        .expect("basis")
}

#[test]
fn mean_wiggle_design_motion_matches_differences_932() {
    for link in [StandardLink::Probit, StandardLink::CLogLog] {
        Case {
            build: &|weights, _| mean_wiggle(link, weights),
            predictors: vec![MovingBlock::new(PT, 2, 0.4)],
            warp: Some(&|family, states| family.wiggle_design(states[0].eta.view()).expect("basis")),
            beta: with_warp(mean_beta(), wiggle_width() - 1),
            third_direction: false,
        }
        .check();
    }
}

/// The criterion of a fit whose length scales move the mean design, in two
/// smoothing parameters and two ψ (#3201). Its determinant leaves out the
/// bending of the warped index, which the response of the mode keeps (#2748).
/// The looser warp lies on the bound that keeps the link from falling.
#[test]
fn the_outer_derivatives_match_differences_3201() {
    let mean = MovingBlock::new(PT, 2, 0.4);
    let basis = warp_basis(&mean.base);
    let family = mean_wiggle(StandardLink::Probit, case_weights());
    let options = BlockwiseFitOptions {
        use_remlobjective: true,
        inner_tol: 1e-11,
        ..BlockwiseFitOptions::default()
    };
    let ridge = |name: &str, design: &Array2<f64>| ParameterBlockSpec {
        name: name.to_string(),
        penalties: vec![PenaltyMatrix::Dense(Array2::eye(design.ncols()))],
        nullspace_dims: vec![0],
        initial_log_lambdas: Array1::zeros(1),
        ..spec(design)
    };
    let evaluate = |theta: &Array1<f64>, mode: EvalMode| {
        let (rho, psi) = theta.view().split_at(Axis(0), 2);
        let layout = CustomFamilyHyperLayout::new(
            vec![mean.derivatives(&psi.to_vec()), Vec::new()],
            Vec::new(),
            psi.to_owned(),
        )
        .expect("layout");
        let specs = [ridge("eta", &mean.at(&psi.to_vec())), ridge("wiggle", &basis)];
        let point = evaluate_custom_family_joint_hyper(
            &family,
            &specs,
            &options,
            &rho.to_owned(),
            &layout,
            None,
            mode,
        )
        .expect("outer criterion");
        assert!(point.inner_converged, "the inner mode did not converge at {theta}");
        point
    };
    let bound = family.warp.never_falling();
    for (warp_strength, on_the_bound) in [(-1.2, false), (-5.0, true)] {
        let theta = Array1::from_vec(vec![-0.7, warp_strength, 0.0, 0.0]);
        let point = evaluate(&theta, EvalMode::ValueGradientHessian);
        let warp = point.warm_start.block_beta_view(1).expect("the warp's coefficients");
        let room = (bound.a.dot(&warp) - &bound.b).fold(f64::INFINITY, |least, &room| least.min(room));
        eprintln!("warp strength {warp_strength}: least room {room:.3e}");
        assert_eq!(room < 1e-6, on_the_bound, "least room {room:.3e} at {theta}");
        let hessian = point
            .outer_hessian
            .materialize_dense()
            .expect("outer Hessian")
            .expect("the criterion has an exact Hessian");
        let along = |k: usize, h: f64, mode: EvalMode| {
            let mut moved = theta.clone();
            moved[k] += h;
            evaluate(&moved, mode)
        };
        let mut slopes = Array2::<f64>::zeros((theta.len(), 1));
        let mut curvatures = Array2::<f64>::zeros(hessian.dim());
        for k in 0..theta.len() {
            let slope = richardson(|h| scalar(along(k, h, EvalMode::ValueOnly).objective));
            slopes[[k, 0]] = slope[[0, 0]];
            let curvature =
                richardson(|h| column(&along(k, h, EvalMode::ValueAndGradient).gradient));
            curvatures.column_mut(k).assign(&curvature.column(0));
        }
        eprintln!("outer Hessian\n{hessian:.8}\ndifferences of the gradient\n{curvatures:.8}");
        assert_close(&column(&point.gradient), &slopes, 1e-6, "outer gradient");
        assert_close(&hessian, &curvatures, 1e-6, "outer Hessian");
    }
}

/// Two ψ move the location design and one moves the log-σ design. Blocks that
/// vary with time stack their designs at exit and at entry and their rate.
fn check_survival(distribution: ResidualDistribution, varying: bool, warped: bool) {
    const TIME: usize = 2;
    let copies = if varying { 3 } else { 1 };
    let mut time = MovingBlock::stacked(3, TIME, 0, 0.7);
    // The time transform is steep enough for every event to have a rate.
    time.base.slice_mut(s![2 * N.., 0]).fill(6.0);
    let warp = |q0: ArrayView1<'_, f64>| {
        let seed = Array1::linspace(-1.5, 1.5, 40);
        let knots = initializewiggle_knots_from_seed(seed.view(), 4, 2).expect("knots");
        let basis = monotone_wiggle_basis_with_derivative_order(q0, &knots, 4, 0);
        (knots, basis.expect("basis"))
    };
    let (knots, at_zero) = warp(Array1::zeros(1).view());
    let width = at_zero.ncols();
    let base = Array1::from_iter([1.0, 0.4].into_iter().chain(location_scale_beta()));
    let at_exit = |_: &SurvivalLocationScaleFamily, states: &[ParameterBlockState]| {
        let q = Array1::from_shape_fn(N, |i| -states[1].eta[i] * (-states[2].eta[i]).exp());
        warp(q.view()).1
    };
    Case {
        build: &|weights, designs| {
            let copy = |block: usize, copy: usize| {
                designs[block].slice(s![copy * N..(copy + 1) * N, ..]).to_owned()
            };
            let moving = |block: usize, at: usize| varying.then(|| dense(copy(block, at)));
            SurvivalLocationScaleFamily {
                n: N,
                y: binary_response(),
                w: weights,
                inverse_link: residual_distribution_inverse_link(distribution),
                derivative_guard: 1e-8,
                x_time_entry: Arc::new(copy(0, 0)),
                x_time_exit: Arc::new(copy(0, 1)),
                x_time_deriv: Arc::new(copy(0, 2)),
                time_wiggle_knots: None,
                time_wiggle_degree: None,
                time_wiggle_ncols: 0,
                time_linear_constraints: None,
                x_threshold: dense(copy(1, 0)),
                x_threshold_entry: moving(1, 1),
                x_threshold_deriv: moving(1, 2),
                x_log_sigma: dense(copy(2, 0)),
                x_log_sigma_entry: moving(2, 1),
                x_log_sigma_deriv: moving(2, 2),
                x_link_wiggle: warped.then(|| dense(Array2::zeros((N, width)))),
                wiggle_knots: warped.then(|| knots.clone()),
                wiggle_degree: warped.then_some(4),
                location_log_time: None,
                entry_active: Arc::from(vec![true; N]),
                policy: gam_runtime::resource::ResourcePolicy::default_library(),
                jeffreys_armed: false,
                baseline_theta_tangents: None,
            }
        },
        predictors: vec![
            time,
            MovingBlock::stacked(copies, PT, 2, 0.4),
            MovingBlock::stacked(copies, PLS, 1, 1.9),
        ],
        warp: if warped { Some(&at_exit) } else { None },
        beta: if warped { with_warp(base, width) } else { base },
        // The wiggle's row schedule stops at the fourth derivative.
        third_direction: !warped,
    }
    .check();
}

#[test]
fn survival_design_motion_matches_differences_3020() {
    for distribution in [ResidualDistribution::Gaussian, ResidualDistribution::Logistic] {
        for varying in [false, true] {
            check_survival(distribution, varying, false);
        }
    }
}

#[test]
fn survival_wiggle_design_motion_matches_differences_3201() {
    for varying in [false, true] {
        check_survival(ResidualDistribution::Gaussian, varying, true);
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
    let family = binomial(StandardLink::Logit, case_weights());
    let designs = [design(N, PT, 0.4), design(N, PLS, 1.9)];
    let beta = location_scale_beta();
    let states = [
        block(&designs[0], beta.slice(s![..PT])),
        block(&designs[1], beta.slice(s![PT..])),
    ];
    let specs = [spec(&designs[0]), spec(&designs[1])];
    let direction = Array1::from_shape_fn(PT + PLS, |j| 0.4 - 0.1 * j as f64);
    let [(first, second, moved), (first_dense, second_dense, moved_dense)] =
        [implicit, dense].map(|derivative| {
            let layout = CustomFamilyHyperLayout::new(
                vec![vec![derivative], Vec::new()],
                Vec::new(),
                Array1::zeros(1),
            )
            .expect("layout");
            let workspace = family
                .exact_newton_joint_psi_workspace(&states, &specs, &layout)
                .expect("design-motion workspace")
                .expect("the family has design motion");
            (
                workspace
                    .first_order_terms(0)
                    .expect("first order")
                    .expect("the ψ moves a design"),
                second_order(&*workspace, 0, 0),
                drift(&*workspace, 0, &direction),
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
    assert_close(&moved, &moved_dense, tolerance, "Hessian drift");
}
