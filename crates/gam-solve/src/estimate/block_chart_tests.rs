//! A block of nearly collinear columns is solved in the coordinates of its own penalty (#2668).
//!
//! One model is given twice: in a basis whose columns differ, and in the basis `β` with
//! `γ = R·β`, where `R` has a condition of up to 1e8, as the kernels of a long length scale have.
//! The fits, their criterion and its derivatives are the same function of the data.
#![cfg(test)]

use super::*;
use gam_linalg::decompose::{QrMode, qr};
use gam_linalg::matrix::{BlockDesignOperator, DenseDesignMatrix, DesignBlock};
use gam_problem::{InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};
use gam_terms::smooth::PenaltyStructureHint;
use ndarray::{Array1, Array2, concatenate};

const ROWS: usize = 80;
const FUNCTIONS: usize = 9;

struct Model {
    block: Array2<f64>,
    factors: Vec<Array2<f64>>,
}

impl Model {
    /// The basis of functions that differ.
    fn apart() -> Self {
        let wave = |x: f64, j: usize| (std::f64::consts::PI * (j + 1) as f64 * x).cos();
        let at = |rows: usize| {
            Array2::from_shape_fn((rows, FUNCTIONS), |(i, j)| {
                wave((i as f64 + 0.5) / rows as f64, j)
            })
        };
        let centers = qr(at(FUNCTIONS + 3).view(), QrMode::Economic).expect("finite values").q;
        let slopes = Array2::from_shape_fn((FUNCTIONS + 3, FUNCTIONS), |(i, j)| {
            (j + 1) as f64 * wave((i as f64 + 0.25) / (FUNCTIONS + 3) as f64, j)
        });
        Self {
            block: at(ROWS),
            factors: vec![centers.expect("the economic factor"), slopes],
        }
    }

    /// The same functions in nearly equal columns, of about this condition.
    fn collinear(condition: f64) -> Self {
        let nearly_equal = |i: usize, j: usize| {
            let share = i as f64 / (FUNCTIONS - 1) as f64;
            condition.powf(-share) * (1.0 + 0.3 * ((3 * i + 5 * j) as f64).sin())
        };
        let to_apart = Array2::from_shape_fn((FUNCTIONS, FUNCTIONS), |(i, j)| {
            if j < i { 0.0 } else { nearly_equal(i, j) }
        });
        let Self { block, factors } = Self::apart();
        Self {
            block: block.dot(&to_apart),
            factors: factors.iter().map(|factor| factor.dot(&to_apart)).collect(),
        }
    }

    fn design(&self) -> Array2<f64> {
        concatenate![Axis(1), Array2::ones((ROWS, 1)), self.block]
    }

    /// The design as a term collection holds it, one block a term.
    fn blocks(&self) -> DesignMatrix {
        let blocks = vec![
            DesignBlock::Intercept(ROWS),
            DesignBlock::Dense(DenseDesignMatrix::from(self.block.clone())),
        ];
        let design = BlockDesignOperator::new(blocks).expect("two blocks of one height");
        DesignMatrix::Dense(DenseDesignMatrix::from(Arc::new(design)))
    }

    fn penalties(&self) -> Vec<BlockwisePenalty> {
        let penalty = |factor: &Array2<f64>| BlockwisePenalty {
            structure_hint: Some(PenaltyStructureHint::EnergyFactor(factor.clone())),
            ..BlockwisePenalty::new(1..FUNCTIONS + 1, factor.t().dot(factor))
        };
        self.factors.iter().map(penalty).collect()
    }
}

fn response(family: &LikelihoodSpec) -> Array1<f64> {
    let truth = |i: usize| {
        let x = (i as f64 + 0.5) / ROWS as f64;
        (7.0 * x).sin() + 0.2 * (97.0 * i as f64).sin()
    };
    match family.response {
        ResponseFamily::Binomial => {
            Array1::from_shape_fn(ROWS, |i| f64::from(truth(i) + (i as f64).cos() > 0.0))
        }
        _ => Array1::from_shape_fn(ROWS, truth),
    }
}

fn options(family: LikelihoodSpec) -> ExternalOptimOptions {
    ExternalOptimOptions {
        family,
        fit: FitOptions {
            nullspace_dims: vec![0, 0],
            ..FitOptions::default()
        },
    }
}

fn families() -> [LikelihoodSpec; 2] {
    let standard = |response, link| {
        LikelihoodSpec::new(response, InverseLink::Standard(link))
    };
    [
        standard(ResponseFamily::Gaussian, StandardLink::Identity),
        standard(ResponseFamily::Binomial, StandardLink::Logit),
    ]
}

/// Without a chart the criterion of the collinear basis is off by .01 to 10 at these strengths.
#[test]
fn the_criterion_and_its_slope_do_not_depend_on_the_basis_of_a_block_2668() {
    let (apart, collinear) = (Model::apart(), Model::collinear(1e8));
    let (weights, offset) = (Array1::ones(ROWS), Array1::zeros(ROWS));
    for family in families() {
        let (y, opts) = (response(&family), options(family));
        for rho in [[-2.0, -6.0], [-9.0, -14.0], [-16.0, -20.0]] {
            let rho = Array1::from(rho.to_vec());
            let price = |x: DesignMatrix, model: &Model| {
                let penalties = model.penalties();
                let (y, w, offset) = (y.view(), weights.view(), offset.view());
                let value =
                    evaluate_externalcost(y, w, x.clone(), offset, &penalties, &opts, &rho)
                        .expect("a finite criterion");
                let slope = evaluate_externalgradient(y, w, x, offset, &penalties, &opts, &rho)
                    .expect("a finite slope");
                (value, slope)
            };
            let (value, slope) = price(DesignMatrix::from(apart.design()), &apart);
            for design in [DesignMatrix::from(collinear.design()), collinear.blocks()] {
                let (other, other_slope) = price(design, &collinear);
                assert!(
                    (value - other).abs() < 1e-5,
                    "the criterion at {rho} is {value} in one basis and {other} in the other"
                );
                let apart_by = (&slope - &other_slope).iter().fold(0.0_f64, |m, d| m.max(d.abs()));
                assert!(
                    apart_by < 1e-5,
                    "the slope at {rho} is {slope} in one basis and {other_slope} in the other"
                );
            }
        }
    }
}

/// What a fit publishes is in the coefficients it was given. A covariance written in those has
/// entries of the size of the condition squared that cancel in a prediction, so at 1e8 the matrix
/// itself holds no digit of the spread, however it was formed.
#[test]
fn a_fit_comes_back_in_the_basis_it_was_given_2668() {
    let (apart, collinear) = (Model::apart(), Model::collinear(1e5));
    let (weights, offset) = (Array1::ones(ROWS), Array1::zeros(ROWS));
    for family in families() {
        let (y, opts) = (response(&family), options(family));
        let fit = |model: &Model, x: DesignMatrix| {
            let fit = optimize_external_designwith_heuristic_log_lambdas(
                y.view(),
                weights.view(),
                x,
                offset.view(),
                model.penalties(),
                None,
                &opts,
            )
            .expect("both bases fit");
            let design = model.design();
            let covariance = fit.covariance_conditional.as_ref().expect("a dense covariance");
            let variance = (design.dot(covariance) * &design).sum_axis(Axis(1));
            let hessian = fit.geometry.as_ref().expect("a dense fit").penalized_hessian.as_array();
            let energy = fit.beta.dot(&hessian.dot(&fit.beta));
            (design.dot(&fit.beta), variance.mapv(f64::sqrt), energy)
        };
        let (mean, spread, energy) = fit(&apart, DesignMatrix::from(apart.design()));
        let (other, other_spread, other_energy) = fit(&collinear, collinear.blocks());
        for (name, one, two) in [("mean", &mean, &other), ("spread", &spread, &other_spread)] {
            let size = one.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let apart_by = (one - two).iter().fold(0.0_f64, |m, d| m.max(d.abs()));
            assert!(apart_by < 1e-4 * size, "the {name}s of the two bases differ by {apart_by}");
        }
        assert!(
            (energy - other_energy).abs() < 1e-3 * energy,
            "βᵀHβ is {energy} in one basis and {other_energy} in the other"
        );
    }
}
