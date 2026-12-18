#![cfg(test)]
//! Every derivative that a family with likelihood rows serves, against a Richardson
//! difference of the one before it. The chain starts at the log-likelihood and runs
//! along the coefficients, along the ψ that move its designs and along the family's own
//! hyperparameters. The outer gradient
//! and Hessian close it. An implicit design moves like its dense matrix.

use super::dispersion_family::DispersionGlmLocationScaleFamily;
use super::test_support::assert_jeffreys_walks;
use super::*;
use crate::custom_family::{
    CustomFamilyHyperLayout, CustomFamilyJointHyperResult, EmbeddedPsiDerivatives,
};
use crate::survival::location_scale::{SurvivalBaselineThetaTangents, SurvivalLocationScaleFamily};
use crate::test_support::design_derivative;
use gam_problem::test_support::spec_from_dense;
use gam_problem::{
    BetaLogisticState, EvalMode, LinearInequalityConstraints, LinkComponent, MixtureLinkSpec,
    PenaltyMatrix,
};
use gam_solve::mixture_link::state_fromspec;
use gam_terms::basis::{
    ImplicitDesignPsiDerivative, PsiDerivative, initializewiggle_knots_from_seed,
};
use ndarray::Array3;

const N: usize = 12;
const PT: usize = 3;
const PLS: usize = 2;
/// Large enough that σ = b + exp(η) is far from exp(η).
const SIGMA_FLOOR: f64 = 0.2;
const LINKS: [StandardLink; 4] =
    [StandardLink::Probit, StandardLink::Logit, StandardLink::CLogLog, StandardLink::LogLog];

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
            .map(|a| design_derivative(a, self.first_at(a, psi), self.second[a].clone()))
            .collect()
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

/// What a family must have.
fn served<T>(answer: Result<Option<T>, String>) -> T {
    answer.expect("the derivative exists here").expect("the family has the derivative")
}

/// `H_a` as a matrix.
fn hessian(terms: &gam_problem::ExactNewtonJointPsiTerms) -> Array2<f64> {
    let operator = terms.hessian_psi_operator.as_ref();
    operator.map_or_else(|| terms.hessian_psi.clone(), |operator| operator.to_dense())
}

fn scalar(value: f64) -> Array2<f64> {
    Array2::from_elem((1, 1), value)
}

fn column(vector: &Array1<f64>) -> Array2<f64> {
    vector.clone().insert_axis(Axis(1))
}

/// The hyperparameters of a family itself, which come after the ψ of its designs.
struct OwnShapes<'a, F> {
    count: usize,
    /// The family with them at these values.
    at: &'a dyn Fn(F, &[f64]) -> F,
    /// What they add there to the predictors of the first block.
    offset: &'a dyn Fn(&[f64]) -> Array1<f64>,
}

/// A family as a function of its case weights and predictor designs, which ψ
/// move. `warp` is the wiggle's basis at the states of the predictor blocks, and
/// `third_direction` says that the family has the ψ terms along every coefficient.
struct Case<'a, F> {
    build: &'a dyn Fn(Array1<f64>, &[Array2<f64>]) -> F,
    predictors: Vec<MovingBlock>,
    own: Option<OwnShapes<'a, F>>,
    warp: Option<&'a dyn Fn(&F, &[ParameterBlockState]) -> Array2<f64>>,
    beta: Array1<f64>,
    third_direction: bool,
}

impl<F: CustomFamily + Clone + Send + Sync + 'static> Case<'_, F> {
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

    fn family(&self, psi: &[f64], designs: &[Array2<f64>]) -> F {
        let family = (self.build)(case_weights(), designs);
        match &self.own {
            Some(own) => (own.at)(family, &psi[self.design_axes()..]),
            None => family,
        }
    }

    fn states(
        &self,
        family: &F,
        psi: &[f64],
        designs: &[Array2<f64>],
        beta: &Array1<f64>,
    ) -> Vec<ParameterBlockState> {
        let mut start = 0;
        let mut states: Vec<ParameterBlockState> = designs
            .iter()
            .map(|design| {
                let range = start..start + design.ncols();
                start = range.end;
                block(design, beta.slice(s![range]))
            })
            .collect();
        if let Some(own) = &self.own {
            states[0].eta += &(own.offset)(&psi[self.design_axes()..]);
        }
        if let Some(warp) = self.warp {
            let basis = warp(family, &states);
            states.push(block(&basis, beta.slice(s![start..])));
        }
        states
    }

    fn specs(
        &self,
        designs: &[Array2<f64>],
        states: &[ParameterBlockState],
    ) -> Vec<ParameterBlockSpec> {
        let wiggle = states[designs.len()..].iter();
        let wiggle = wiggle.map(|state| spec(&Array2::zeros((N, state.beta.len()))));
        designs.iter().map(spec).chain(wiggle).collect()
    }

    fn workspace(
        &self,
        family: &F,
        psi: &[f64],
        beta: &Array1<f64>,
    ) -> Arc<dyn ExactNewtonJointPsiWorkspace> {
        let designs = self.designs(psi);
        let states = self.states(family, psi, &designs, beta);
        let specs = self.specs(&designs, &states);
        let mut derivatives: Vec<_> = self
            .by_block(psi)
            .map(|(block, psi)| block.derivatives(psi))
            .collect();
        if self.warp.is_some() {
            derivatives.push(Vec::new());
        }
        let own = (0..self.axes() - self.design_axes()).collect();
        let layout = CustomFamilyHyperLayout::new(derivatives, own, Array1::zeros(psi.len()))
            .expect("layout");
        family
            .exact_newton_joint_psi_workspace(&states, &specs, &layout)
            .expect("design-motion workspace")
            .expect("the family has design motion")
    }

    fn design_axes(&self) -> usize {
        self.predictors.iter().map(|block| block.first.len()).sum()
    }

    fn axes(&self) -> usize {
        self.design_axes() + self.own.as_ref().map_or(0, |own| own.count)
    }

    fn direction(&self) -> Array1<f64> {
        Array1::from_shape_fn(self.beta.len(), |j| 0.3 + 0.2 * (1.7 * j as f64).cos())
    }

    /// The score, the Hessian and its derivatives along one and two directions, the same of the
    /// Jeffreys information, and the workspace that serves them again.
    ///
    /// The Hessian is the observed one, with the residuals in its cross blocks (#2387). A warp's
    /// block has a spec of zeros, so a score that reads its basis from there and not at the index
    /// fails (#4630), and so does one without the slope of the warp (#2621).
    fn check_coefficients(&self) {
        let origin = vec![0.0; self.axes()];
        let designs = self.designs(&origin);
        let family = self.family(&origin, &designs);
        let at = |along: &Array1<f64>, h: f64| {
            self.states(&family, &origin, &designs, &(&self.beta + &(along * h)))
        };
        let width = self.beta.len();
        let axis = |j: usize| Array1::from_shape_fn(width, |k| if j == k { 1.0 } else { 0.0 });
        let u = self.direction();
        let v = u.mapv(|entry| 0.4 - entry * entry);
        let here = at(&u, 0.0);
        let specs = self.specs(&designs, &here);

        let value = |states: &[ParameterBlockState]| {
            family.log_likelihood_only(states).expect("log-likelihood")
        };
        let score = |states: &[ParameterBlockState]| {
            served(family.exact_newton_joint_gradient_evaluation(states, &specs))
        };
        let hessian = |states: &[ParameterBlockState]| {
            served(family.exact_newton_joint_hessian_with_specs(states, &specs))
        };
        let hessian_along = |states: &[ParameterBlockState]| {
            served(family.exact_newton_joint_hessian_directional_derivative_with_specs(
                states, &specs, &u,
            ))
        };
        let hessian_along_both = |states: &[ParameterBlockState]| {
            served(family.exact_newton_joint_hessian_second_directional_derivative_with_specs(
                states, &specs, &u, &v,
            ))
        };
        let information = |states: &[ParameterBlockState]| {
            served(family.joint_jeffreys_information(states, &specs).matrix(&[]).map(Some))
        };
        let information_along = |states: &[ParameterBlockState]| {
            served(family.joint_jeffreys_information(states, &specs).matrix(&[&u]).map(Some))
        };
        let information_along_both = |states: &[ParameterBlockState]| {
            let information = family.joint_jeffreys_information(states, &specs);
            served(information.matrix(&[&u, &v]).map(Some))
        };

        let slope = |f: &dyn Fn(&[ParameterBlockState]) -> Array2<f64>, along: &Array1<f64>| {
            richardson(|h| f(&at(along, h)))
        };
        let mut slopes = Array2::<f64>::zeros((width, 1));
        let mut curvatures = Array2::<f64>::zeros((width, width));
        for j in 0..width {
            slopes.row_mut(j).assign(&slope(&|states| scalar(value(states)), &axis(j)).row(0));
            let bend = slope(&|states| column(&score(states).gradient), &axis(j));
            curvatures.column_mut(j).assign(&-&bend.column(0));
        }
        let evaluation = score(&here);
        assert_close(
            &scalar(evaluation.log_likelihood),
            &scalar(value(&here)),
            1e-12,
            "log-likelihood beside the score",
        );
        assert!(family.exact_newton_joint_hessian_beta_dependent());
        for (got, want, tolerance, label) in [
            (column(&evaluation.gradient), slopes, 1e-7, "score"),
            (hessian(&here), curvatures, 1e-7, "Hessian"),
            (hessian_along(&here), slope(&hessian, &u), 1e-7, "Hessian along u"),
            (hessian_along_both(&here), slope(&hessian_along, &v), 1e-6, "Hessian along u and v"),
            (information_along(&here), slope(&information, &u), 1e-7, "information along u"),
            (
                information_along_both(&here),
                slope(&information_along, &v),
                1e-6,
                "information along u and v",
            ),
        ] {
            assert_close(&got, &want, tolerance, label);
        }
        if family.joint_jeffreys_information_matches_observed_hessian() {
            assert_close(&information(&here), &hessian(&here), 1e-13, "information");
        }
        if family.jeffreys_information_order() >= 3 {
            let information = family.joint_jeffreys_information(&here, &specs);
            for j in 0..width {
                let got = served(information.matrix(&[&u, &v, &axis(j)]).map(Some));
                assert_close(
                    &got,
                    &slope(&information_along_both, &axis(j)),
                    1e-6,
                    &format!("information along u, v and coefficient {j}"),
                );
                assert_eq!(got, got.t(), "the derivative along coefficient {j} is symmetric");
            }
        }
        assert_jeffreys_walks(&family, &here, &specs, &u);

        // A design that must never be formed gives what its matrix gives.
        let operators: Vec<ParameterBlockSpec> = specs
            .iter()
            .map(|spec| ParameterBlockSpec {
                design: gam_test_support::no_densify_design(spec.design.to_dense()),
                ..spec.clone()
            })
            .collect();
        for specs in [&specs, &operators] {
            let workspace = served(family.exact_newton_joint_hessian_workspace(&here, specs));
            assert_close(
                &served(workspace.hessian_dense()),
                &hessian(&here),
                1e-12,
                "Hessian of the workspace",
            );
            let along = served(workspace.directional_derivative_operator(&u));
            let along_both = served(workspace.second_directional_derivative_operator(&u, &v));
            for (operator, matrix) in
                [(along, hessian_along(&here)), (along_both, hessian_along_both(&here))]
            {
                assert_close(&operator.to_dense(), &matrix, 1e-12, "operator of the workspace");
                assert_close(
                    &column(&operator.mul_vec(&v)),
                    &column(&matrix.dot(&v)),
                    1e-12,
                    "operator of the workspace times v",
                );
            }
        }
    }

    fn check(&self) {
        self.check_coefficients();
        let family_at = |psi: &[f64]| self.family(psi, &self.designs(psi));
        let workspace_at =
            |psi: &[f64], beta: &Array1<f64>| self.workspace(&family_at(psi), psi, beta);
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
                    let psi = along(a, h);
                    let (family, designs) = (family_at(&psi), self.designs(&psi));
                    let states = self.states(&family, &psi, &designs, beta);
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
                    &hessian(&terms).column(j).to_owned().insert_axis(Axis(1)),
                    &richardson(|h| column(&moved(h).score_psi)),
                    1e-7,
                    &format!("Hessian column {j} along {a}"),
                );
            }
            assert_close(
                &drift(&*workspace, a, &direction),
                &richardson(|h| hessian(&first(a, &origin, &(beta + &(&direction * h))))),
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
                    &richardson(|h| hessian(&first(a, &along(b, h), beta))),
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

pub(super) fn dense(design: Array2<f64>) -> DesignMatrix {
    DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(design))
}

/// A spec's `design` has one row per observation, so of a stacked design it has the first copy, and
/// the whole one is what the solver forms η with.
fn spec(design: &Array2<f64>) -> ParameterBlockSpec {
    let stacked = design.nrows() > N;
    ParameterBlockSpec {
        stacked_design: stacked.then(|| dense(design.clone())),
        stacked_offset: stacked.then(|| Array1::zeros(design.nrows())),
        ..spec_from_dense("block", design.slice(s![..N, ..]).to_owned())
    }
}

pub(super) fn block(design: &Array2<f64>, beta: ArrayView1<'_, f64>) -> ParameterBlockState {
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
        jeffreys_armed: false,
    }
}

fn gaussian(weights: Array1<f64>) -> GaussianLocationScaleFamily {
    GaussianLocationScaleFamily {
        y: real_response(),
        weights,
        mu_design: None,
        log_sigma_design: None,
        sigma_floor: SIGMA_FLOOR,
        cached_row_scalars: std::sync::RwLock::new(None),
    }
}

/// Each link has its own closed form of the information, up to the third derivative (#2677).
#[test]
fn binomial_derivatives_match_differences_932() {
    for link in LINKS {
        Case {
            build: &|weights, _| binomial(link, weights),
            predictors: location_scale_predictors(),
            own: None,
            warp: None,
            beta: location_scale_beta(),
            third_direction: false,
        }
        .check();
    }
}

/// The states and specs of a location-scale fit at [`location_scale_beta`], on designs that no ψ
/// moves.
fn still_blocks() -> ([ParameterBlockState; 2], [ParameterBlockSpec; 2]) {
    let designs = [design(N, PT, 0.4), design(N, PLS, 1.9)];
    let beta = location_scale_beta();
    let states = [
        block(&designs[0], beta.slice(s![..PT])),
        block(&designs[1], beta.slice(s![PT..])),
    ];
    (states, designs.each_ref().map(spec))
}

/// The identifiability audit can hand the family specs with fewer columns than the designs it was
/// built with. The solve then has the coefficients of the specs, and all that it reads from the
/// family must be in them: the joint score and Hessian, and the working sets of the blocks once
/// they meet the designs of the specs (#3015).
#[test]
fn the_binomial_family_computes_on_the_specs_it_is_handed_3015() {
    let (states, specs) = still_blocks();
    let built_wide = BinomialLocationScaleFamily {
        threshold_design: Some(dense(design(N, PT + 1, 0.4))),
        log_sigma_design: Some(dense(design(N, PLS + 1, 1.9))),
        ..binomial(StandardLink::Probit, case_weights())
    };
    let built_without = binomial(StandardLink::Probit, case_weights());
    let [(score, hessian), (want_score, want_hessian)] =
        [&built_wide, &built_without].map(|family| {
            let score = served(family.exact_newton_joint_gradient_evaluation(&states, &specs));
            let hessian = served(family.exact_newton_joint_hessian_with_specs(&states, &specs));
            (column(&score.gradient), hessian)
        });
    assert_close(&score, &want_score, 1e-14, "score");
    assert_close(&hessian, &want_hessian, 1e-14, "Hessian");
    let sets = built_wide.evaluate(&states).expect("evaluation").blockworking_sets;
    for ((set, spec), range) in sets.iter().zip(&specs).zip([0..PT, PT..PT + PLS]) {
        let BlockWorkingSet::NaturalDiagonal { score: per_row, observed_curvature } = set else {
            panic!("the block has the exact score and curvature of its predictor");
        };
        let x = spec.design.to_dense();
        let weighted = &x * &observed_curvature.view().insert_axis(Axis(1));
        let want = score.slice(s![range.clone(), ..]).to_owned();
        assert_close(&column(&x.t().dot(per_row)), &want, 1e-12, "score of a block");
        let want = hessian.slice(s![range.clone(), range]).to_owned();
        assert_close(&x.t().dot(&weighted), &want, 1e-12, "Hessian of a block");
    }
}

/// The information of the Jeffreys term is the mean of the Hessian over the outcomes. The Hessian
/// at the observed ones grows with every confident miss, and the term would reward it (#1020). The
/// motion of that Hessian along a ψ is not the information's either, and as the family has none
/// for the information, the ψ derivatives of the term are refused (#2922).
#[test]
fn the_binomial_information_is_the_mean_hessian_1020() {
    let (states, specs) = still_blocks();
    for link in LINKS {
        let family = binomial(link, case_weights());
        assert!(!family.joint_jeffreys_information_matches_observed_hessian());
        let probability = Array1::from_shape_fn(N, |i| {
            let q = -states[0].eta[i] * (-states[1].eta[i]).exp();
            inverse_link_jet_for_inverse_link(&family.link_kind, q).expect("a probability").mu
        });
        let hessian = |outcome: f64, probability: Array1<f64>| {
            let family = BinomialLocationScaleFamily {
                y: Array1::from_elem(N, outcome),
                ..binomial(link, case_weights() * probability)
            };
            served(family.exact_newton_joint_hessian_with_specs(&states, &specs))
        };
        let mean = hessian(1.0, probability.clone()) + hessian(0.0, 1.0 - &probability);
        assert_close(
            &served(family.joint_jeffreys_information(&states, &specs).matrix(&[]).map(Some)),
            &mean,
            1e-10,
            &format!("information with {link:?}"),
        );
        let derivatives = vec![MovingBlock::new(PT, 1, 0.4).derivatives(&[0.0]), Vec::new()];
        let layout = CustomFamilyHyperLayout::new(derivatives, Vec::new(), Array1::zeros(1));
        assert!(matches!(
            family.jeffreys_information_motion(&states, &specs, &layout.expect("layout")),
            Err(CustomFamilyError::UnsupportedConfiguration { .. })
        ));
    }
}

/// A probit row 250 standard deviations out has a finite likelihood and finite derivatives.
#[test]
fn binomial_derivatives_stay_finite_in_the_far_tail() {
    let ones = Array2::from_elem((N, 1), 1.0);
    let states = [250.0, 0.0].map(|beta| block(&ones, Array1::from_elem(1, beta).view()));
    let specs = [spec(&ones), spec(&ones)];
    let family = binomial(StandardLink::Probit, case_weights());
    let u = Array1::from_vec(vec![0.1, -0.2]);
    for matrix in [
        scalar(family.log_likelihood_only(&states).expect("log-likelihood")),
        served(family.exact_newton_joint_hessian_with_specs(&states, &specs)),
        served(family.exact_newton_joint_hessian_directional_derivative_with_specs(
            &states, &specs, &u,
        )),
        served(family.exact_newton_joint_hessian_second_directional_derivative_with_specs(
            &states, &specs, &u, &u,
        )),
    ] {
        assert!(matrix.iter().all(|entry| entry.is_finite()), "{matrix}");
    }
}

/// These families have no design motion. Their observed Hessian couples the blocks, though the
/// expected information of three of them does not (#1119), and the Jeffreys term needs its
/// derivatives with the cross block (#1561).
#[test]
fn dispersion_derivatives_match_differences_1561() {
    let counts = [0.0, 1.0, 3.0, 6.0, 2.0, 0.0, 4.0, 1.0, 8.0, 5.0, 0.0, 2.0];
    let amounts = [0.0, 1.2, 3.4, 0.0, 2.7, 5.1, 0.9, 1.8, 4.4, 0.6, 0.0, 2.2];
    let ramp = |start: f64, step: f64| std::array::from_fn(|i| start + step * i as f64);
    for (kind, y) in [
        (DispersionFamilyKind::NegativeBinomial, counts),
        (DispersionFamilyKind::Gamma, ramp(0.5, 0.9)),
        (DispersionFamilyKind::Beta, ramp(0.08, 0.07)),
        (DispersionFamilyKind::Tweedie { p: 1.5 }, amounts),
    ] {
        Case {
            build: &|weights, _| DispersionGlmLocationScaleFamily {
                kind,
                y: Array1::from_iter(y),
                weights,
                jeffreys_armed: true,
            },
            predictors: vec![MovingBlock::new(PT, 0, 0.4), MovingBlock::new(PLS, 0, 1.9)],
            own: None,
            warp: None,
            beta: location_scale_beta(),
            third_direction: false,
        }
        .check_coefficients();
    }
}

#[test]
fn gaussian_derivatives_match_differences_932() {
    Case {
        build: &|weights, _| gaussian(weights),
        predictors: location_scale_predictors(),
        own: None,
        warp: None,
        beta: location_scale_beta(),
        third_direction: false,
    }
    .check();
}

#[test]
fn binomial_wiggle_derivatives_match_differences_932() {
    Case {
        build: &|weights, _| BinomialLocationScaleWiggleFamily {
            y: binary_response(),
            weights,
            link_kind: InverseLink::Standard(StandardLink::Probit),
            threshold_design: None,
            log_sigma_design: None,
            wiggle_knots: wiggle_knots(),
            wiggle_degree: 3,
            jeffreys_armed: false,
        },
        predictors: location_scale_predictors(),
        own: None,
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
fn gaussian_wiggle_derivatives_match_differences_932() {
    Case {
        build: &|weights, _| GaussianLocationScaleWiggleFamily {
            y: real_response(),
            weights,
            mu_design: None,
            log_sigma_design: None,
            sigma_floor: SIGMA_FLOOR,
            wiggle_knots: wiggle_knots(),
            wiggle_degree: 3,
            jeffreys_armed: false,
        },
        predictors: location_scale_predictors(),
        own: None,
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
fn mean_wiggle_derivatives_match_differences_932() {
    for link in [StandardLink::Probit, StandardLink::CLogLog] {
        Case {
            build: &|weights, _| mean_wiggle(link, weights),
            predictors: vec![MovingBlock::new(PT, 2, 0.4)],
            own: None,
            warp: Some(&|family, states| family.wiggle_design(states[0].eta.view()).expect("basis")),
            beta: with_warp(mean_beta(), wiggle_width() - 1),
            third_direction: false,
        }
        .check();
    }
}

/// The criterion in one smoothing parameter for each block and the ψ of the `predictors`, with a
/// ridge on every block. `warp` is the wiggle's basis and the bound on its coefficients.
fn criterion<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    predictors: &[MovingBlock],
    warp: Option<(&Array2<f64>, LinearInequalityConstraints)>,
) -> impl Fn(&Array1<f64>, EvalMode) -> CustomFamilyJointHyperResult {
    let options = BlockwiseFitOptions {
        inner_tol: 1e-11,
        ..BlockwiseFitOptions::default()
    };
    let ridge = |name: String, design: &Array2<f64>| ParameterBlockSpec {
        name,
        penalties: vec![PenaltyMatrix::Dense(Array2::eye(design.ncols()))],
        nullspace_dims: vec![0],
        initial_log_lambdas: Array1::zeros(1),
        ..spec(design)
    };
    move |theta: &Array1<f64>, mode: EvalMode| {
        let blocks = predictors.len() + usize::from(warp.is_some());
        let (rho, psi) = theta.view().split_at(Axis(0), blocks);
        let (mut specs, mut derivatives, mut start) = (Vec::new(), Vec::new(), 0);
        for (index, block) in predictors.iter().enumerate() {
            let own = psi.slice(s![start..start + block.first.len()]).to_vec();
            start += own.len();
            specs.push(ridge(format!("predictor {index}"), &block.at(&own)));
            derivatives.push(block.derivatives(&own));
        }
        if let Some((basis, bound)) = &warp {
            specs.push(ParameterBlockSpec {
                linear_constraints: Some(bound.clone()),
                ..ridge("wiggle".to_string(), basis)
            });
            derivatives.push(Vec::new());
        }
        let layout = CustomFamilyHyperLayout::new(derivatives, Vec::new(), psi.to_owned())
            .expect("layout");
        let rho = rho.to_owned();
        let point =
            evaluate_custom_family_joint_hyper(family, &specs, &options, &rho, &layout, None, mode)
                .expect("outer criterion");
        assert!(point.inner_converged, "the inner mode did not converge at {theta}");
        point
    }
}

/// The gradient and the Hessian of a [`criterion`] at `theta`.
fn check_criterion(
    evaluate: &dyn Fn(&Array1<f64>, EvalMode) -> CustomFamilyJointHyperResult,
    theta: &Array1<f64>,
) -> CustomFamilyJointHyperResult {
    let point = evaluate(theta, EvalMode::ValueGradientHessian);
    let hessian = point.outer_hessian.as_ref().expect("the criterion has an exact Hessian");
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
        let curvature = richardson(|h| column(&along(k, h, EvalMode::ValueAndGradient).gradient));
        curvatures.column_mut(k).assign(&curvature.column(0));
    }
    eprintln!("outer Hessian\n{hessian:.8}\ndifferences of the gradient\n{curvatures:.8}");
    assert_close(&column(&point.gradient), &slopes, 1e-6, "outer gradient");
    assert_close(hessian, &curvatures, 1e-6, "outer Hessian");
    point
}

/// Length scales move the mean design (#3201). The determinant leaves out the
/// bending of the warped index, which the response of the mode keeps (#2748).
/// The looser warp lies on the bound that keeps the link from falling.
#[test]
fn the_outer_derivatives_match_differences_3201() {
    let predictors = [MovingBlock::new(PT, 2, 0.4)];
    let basis = warp_basis(&predictors[0].base);
    let family = mean_wiggle(StandardLink::Probit, case_weights());
    let bound = family.warp.never_falling();
    let evaluate = criterion(&family, &predictors, Some((&basis, bound.clone())));
    for (warp_strength, on_the_bound) in [(5.0, false), (-1.2, true)] {
        let theta = Array1::from_vec(vec![-0.7, warp_strength, 0.0, 0.0]);
        let point = check_criterion(&evaluate, &theta);
        let warp = point.warm_start.block_beta_view(1).expect("the warp's coefficients");
        let rooms = bound.a.dot(&warp) - &bound.b;
        let room = rooms.fold(f64::INFINITY, |least, &room| least.min(room));
        assert_eq!(room < 1e-6, on_the_bound, "least room {room:.3e} at {theta}");
    }
}

#[test]
fn the_outer_derivatives_of_a_location_scale_fit_match_differences() {
    let theta = Array1::from_vec(vec![0.05, -0.15, 0.0, 0.0, 0.0]);
    let predictors = location_scale_predictors();
    let family = binomial(StandardLink::Probit, case_weights());
    check_criterion(&criterion(&family, &predictors, None), &theta);
    check_criterion(&criterion(&gaussian(case_weights()), &predictors, None), &theta);
}

/// Two ψ move the location design and one moves the log-σ design. The shape of a baseline moves
/// the offsets of the time block (#3413), and `link` has as many shape parameters as it says
/// (#2904). Blocks that vary with time stack their designs at exit and at entry and their rate. The
/// knots of a `warp` reach that far to both sides of zero. One row entered at the origin and has no
/// entry term, and one has the weight zero (#4278).
fn check_survival(
    (shapes, link): (usize, &dyn Fn(&[f64]) -> InverseLink),
    varying: bool,
    warp: Option<f64>,
) {
    const TIME: usize = 2;
    let copies = if varying { 3 } else { 1 };
    let mut time = MovingBlock::stacked(3, TIME, 0, 0.7);
    // The time transform is steep enough for every event to have a rate.
    time.base.slice_mut(s![2 * N.., 0]).fill(6.0);
    let warped = warp.is_some();
    let reach = warp.unwrap_or(1.5);
    let warp = |q0: ArrayView1<'_, f64>| {
        let seed = Array1::linspace(-reach, reach, 40);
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
    // The time block stacks entry, exit and rate, and so do its offsets.
    let baseline = MovingBlock::stacked(3, 1, 2, 3.3);
    let tangents = |psi: &[f64]| {
        let first = |copy: usize| {
            Array2::from_shape_fn((N, 2), |(i, k)| baseline.first_at(k, psi)[[copy * N + i, 0]])
        };
        let second = |copy: usize| {
            Array3::from_shape_fn((N, 2, 2), |(i, j, k)| baseline.second[j][k][[copy * N + i, 0]])
        };
        SurvivalBaselineThetaTangents {
            entry: first(0),
            exit: first(1),
            deriv: first(2),
            second: [0, 1, 2].map(second),
        }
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
                inverse_link: link(&vec![0.0; shapes]),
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
                entry_active: (0..N).map(|i| i != 7).collect(),
                jeffreys_armed: false,
                baseline_theta_tangents: None,
            }
        },
        predictors: vec![
            time,
            MovingBlock::stacked(copies, PT, 2, 0.4),
            MovingBlock::stacked(copies, PLS, 1, 1.9),
        ],
        own: Some(OwnShapes {
            count: shapes + 2,
            at: &|family: SurvivalLocationScaleFamily, psi: &[f64]| SurvivalLocationScaleFamily {
                inverse_link: link(&psi[..shapes]),
                baseline_theta_tangents: Some(Arc::new(tangents(&psi[shapes..]))),
                ..family
            },
            offset: &|psi| {
                (baseline.at(&psi[shapes..]) - &baseline.base).column(0).to_owned()
            },
        }),
        warp: if warped { Some(&at_exit) } else { None },
        beta: if warped { with_warp(base, width) } else { base },
        // The wiggle's row schedule stops at the fourth derivative.
        third_direction: !warped,
    }
    .check();
}

#[test]
fn survival_derivatives_match_differences_3020() {
    for link in [StandardLink::Probit, StandardLink::Logit] {
        for varying in [false, true] {
            check_survival((0, &|_| InverseLink::Standard(link)), varying, None);
        }
    }
    for link in [StandardLink::CLogLog, StandardLink::LogLog, StandardLink::Cauchit] {
        check_survival((0, &|_| InverseLink::Standard(link)), false, None);
    }
    let beta_logistic = |shape: &[f64]| {
        InverseLink::BetaLogistic(BetaLogisticState::at(0.05 + shape[0], 0.1 + shape[1]))
    };
    let mixture = |shape: &[f64]| {
        let spec = MixtureLinkSpec {
            components: vec![LinkComponent::Probit, LinkComponent::Logit, LinkComponent::CLogLog],
            initial_rho: Array1::from_vec(vec![0.4 + shape[0], -0.3 + shape[1]]),
        };
        InverseLink::Mixture(state_fromspec(&spec).expect("a mixture"))
    };
    check_survival((2, &beta_logistic), false, None);
    check_survival((2, &mixture), false, None);
}

/// The knots of a warp stay where the fit began, and the search takes the index beyond them.
/// The last case has eight of its rows there, where the warp's value and its slope once followed
/// two conventions (#2695).
#[test]
fn survival_wiggle_derivatives_match_differences_3201() {
    for (varying, reach) in [(false, 1.5), (true, 1.5), (false, 0.6)] {
        let probit = |_: &[f64]| InverseLink::Standard(StandardLink::Probit);
        check_survival((0, &probit), varying, Some(reach));
    }
}

#[test]
fn a_radial_design_moves_like_its_stored_matrices_932() {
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
    let stored = design_derivative(
        0,
        base.matrix(PsiDerivative::First(0)).expect("first derivative"),
        vec![base.matrix(PsiDerivative::Second(0, 0)).expect("second derivative")],
    );
    let radial = CustomFamilyBlockPsiDerivative {
        implicit_operator: Some(Arc::new(
            EmbeddedPsiDerivatives::new(base, 0..PT, PT).expect("operator"),
        )),
        ..stored.clone()
    };
    let family = binomial(StandardLink::Logit, case_weights());
    let (states, specs) = still_blocks();
    let direction = Array1::from_shape_fn(PT + PLS, |j| 0.4 - 0.1 * j as f64);
    let [(first, second, moved), (first_dense, second_dense, moved_dense)] =
        [radial, stored].map(|derivative| {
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
    let tolerance = 1e-13;
    assert_close(
        &hessian(&first),
        &hessian(&first_dense),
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
