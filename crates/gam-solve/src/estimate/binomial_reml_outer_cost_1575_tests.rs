//! A logistic fit of three P-splines: what its search costs, that its criterion is one function of
//! `ρ`, and that it knows its own rank.

use super::identified_hessian::{
    FittedHessianSpectrum, OuterCertificatePoint, certify_fitted_identified_rank,
};
use super::*;
use crate::model_types::IdentifiedRankConstancy;
use crate::rho_optimizer::OuterEvalOrder;
use gam_linalg::matrix::SymmetricMatrix;
use gam_terms::basis::{BasisOptions, Dense, KnotSource, create_basis};
use ndarray::array;
use std::sync::atomic::Ordering;

const SMOOTHS: usize = 3;
const BASIS: usize = 10;
const COLUMNS: usize = 1 + SMOOTHS * BASIS;

/// `n` coins whose log odds are a sine of the first covariate, a parabola of the second and a
/// cosine of the third.
struct Coins {
    x: Array2<f64>,
    y: Array1<f64>,
    ones: Array1<f64>,
    zeros: Array1<f64>,
    penalties: Vec<BlockwisePenalty>,
}

fn options() -> ExternalOptimOptions {
    let link = InverseLink::Standard(StandardLink::Logit);
    ExternalOptimOptions {
        family: LikelihoodSpec::new(ResponseFamily::Binomial, link),
        fit: FitOptions {
            max_iter: 300,
            tol: 1e-7,
            nullspace_dims: vec![2; SMOOTHS],
            ..FitOptions::default()
        },
    }
}

impl Coins {
    fn new(n: usize) -> Self {
        let mut state = 100 + n as u64;
        // SplitMix64.
        let mut uniform = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        };
        let covariates: Vec<Array1<f64>> =
            (0..SMOOTHS).map(|_| Array1::from_shape_fn(n, |_| uniform())).collect();
        let mut x = Array2::<f64>::ones((n, COLUMNS));
        let mut penalties = Vec::new();
        for (j, along) in covariates.iter().enumerate() {
            let knots =
                KnotSource::Generate { data_range: (0.0, 1.0), num_internal_knots: BASIS - 4 };
            let (basis, _) = create_basis::<Dense>(along.view(), knots, 3, BasisOptions::value())
                .expect("cubic B-splines");
            let columns = 1 + j * BASIS..1 + (j + 1) * BASIS;
            x.slice_mut(s![.., columns.clone()]).assign(&basis);
            penalties.push(BlockwisePenalty::new(
                columns,
                gam_linalg_test_support::coefficient_difference_penalty(BASIS, 2),
            ));
        }
        let y = Array1::from_shape_fn(n, |i| {
            let pi = std::f64::consts::PI;
            let eta = 1.5 * (2.0 * pi * covariates[0][i]).sin()
                + 6.0 * (covariates[1][i] - 0.5).powi(2)
                - 1.0
                + (3.0 * pi * covariates[2][i]).cos();
            f64::from(u8::from(uniform() < 1.0 / (1.0 + (-eta).exp())))
        });
        Self { x, y, ones: Array1::ones(n), zeros: Array1::zeros(n), penalties }
    }

    fn fit(&self) -> UnifiedFitResult {
        let options = options();
        fit_gamwith_heuristic_log_lambdas(
            self.x.clone(),
            self.y.view(),
            self.ones.view(),
            self.zeros.view(),
            &self.penalties,
            None,
            options.family,
            &options.fit,
        )
        .expect("a logistic fit")
    }

    /// The criterion as the search sees it.
    fn criterion<'a>(&'a self, config: &'a RemlConfig) -> RemlState<'a> {
        let fit = options().fit;
        let mut specs: Vec<PenaltySpec> =
            self.penalties.iter().map(PenaltySpec::from_blockwise_ref).collect();
        let (penalties, free) = gam_terms::construction::canonicalize_penalty_specs(
            &specs,
            &fit.nullspace_dims,
            COLUMNS,
            "three P-splines",
        )
        .expect("the penalties of three P-splines");
        let design: DesignMatrix = self.x.clone().into();
        let conditioning = ParametricColumnConditioning::for_fit(&design, &mut specs);
        let mut state = RemlState::newwith_offset(
            self.y.view(),
            conditioning.apply_to_design(&design),
            self.ones.view(),
            self.zeros.view(),
            penalties,
            COLUMNS,
            config,
            Some(free),
            None,
            None,
        )
        .expect("the criterion of a logistic fit");
        state.set_rho_prior(fit.rho_prior);
        state
    }
}

/// The search once took 150 evaluations of the criterion, ten times those of mgcv. Their number
/// may not grow with the rows either. Later it ended where every smooth is a straight line, with
/// edf 7 and a criterion of 605 instead of 18.5 and 503.7 (#2519).
#[test]
fn the_search_needs_few_evaluations_at_any_number_of_rows_1575() {
    let [small, large] = [1000, 2000].map(|n| Coins::new(n).fit());
    for fit in [&small, &large] {
        assert!(fit.convergence_evidence().outer_certificate().is_some());
        assert!(fit.outer_cost_evals <= 60, "{} evaluations", fit.outer_cost_evals);
    }
    let (few, more) = (small.outer_cost_evals, large.outer_cost_evals);
    assert!(more <= few + 15, "{few} evaluations at 1000 rows and {more} at 2000");
    // An evaluation at a `ρ` seen before costs no solve over the rows.
    assert!(small.inner_pirls_solves <= 90, "{} inner solves", small.inner_pirls_solves);
    let edf = small.edf_total().expect("the degrees of freedom");
    let reml = small.reml_score().expect("the criterion");
    assert!(edf > 15.0 && reml < 550.0, "edf {edf}, criterion {reml}");
}

/// A search could not leave its seed: a step of 1e-12 in `ρ` moved the criterion by 18.4, half the
/// logarithm of 1e16, and three steps of five were refused, all at points that a fresh inner solve
/// fits in five iterations. The gradient was right, and the start that an inner solve took over
/// from the one before was not (#2519, #2614).
#[test]
fn the_criterion_is_one_function_of_rho_whatever_was_solved_before_1575() {
    let coins = Coins::new(1000);
    let config = resolved_external_config(&options()).expect("the settings of a logistic fit").0;
    // The seed of the search that failed.
    let seed = array![-0.7060116450326054, -0.11090597501554852, 0.6994622375684085];
    for keeps_the_last_solution in [true, false] {
        let state = coins.criterion(&config);
        state.warm_start_enabled.store(keeps_the_last_solution, Ordering::Relaxed);
        let start = state
            .compute_outer_eval_with_order(&seed, OuterEvalOrder::ValueAndGradient)
            .expect("the seed");
        let steepness = start.gradient.dot(&start.gradient).sqrt();
        let change = |step: f64| {
            let at = &seed - &(&start.gradient * (step / steepness));
            let there = state.compute_outer_eval_with_order(&at, OuterEvalOrder::Value);
            there.expect("a point beside the seed").cost - start.cost
        };
        assert!(change(1e-1).is_finite());
        assert!(change(1e-2) <= -1e-4 * 1e-2 * steepness, "no decrease against the gradient");
        // An inner solve ends at a relative gradient of 1e-7, and its mode is a stationary point
        // of the criterion: what it leaves is far below this.
        let same = 1e-6 * (1.0 + start.cost.abs());
        for step in [1e-3, 1e-4, 1e-7, 1e-9, 1e-12, 0.0] {
            let off = change(step) + step * steepness;
            assert!(off.abs() <= same, "{off:e} beside the slope at a step of {step:e}");
        }
    }
}

/// The B-splines of a block sum to one in every row, and a constant has no second difference.
/// Neither data nor penalty can tell the intercept from the constant of a block: three directions
/// are free, and the fit names them. Its rank holds over the last step of the search. A step that
/// lets the strengths grow until their rounding covers the weakest kept direction makes the
/// certificate refuse, unless the search had no room for it.
#[test]
fn a_fit_knows_its_rank_and_the_step_over_which_it_holds_2901() {
    let coins = Coins::new(1000);
    let fit = coins.fit();
    let inference = fit.inference.as_ref().expect("a fit with inference");
    // A canonical link has the weights `μ(1 − μ) ≥ 0`, which bound every block's trace by its rank
    // without a decomposition.
    let structural = EdfRankBound::Certified(EdfRankCertificate::Structural);
    assert_eq!(inference.edf_rank_bound, vec![structural; SMOOTHS]);

    let subspace = inference.identified_subspace.as_ref().expect("the free directions");
    let hessian = inference.penalized_hessian.as_array();
    assert_eq!(subspace.rank, COLUMNS - SMOOTHS);
    assert_eq!(subspace.unidentified_basis.dim(), (COLUMNS, SMOOTHS));
    let IdentifiedRankConstancy::Certified { step_radius, smallest_identified, band, .. } =
        subspace.rank_constancy
    else {
        panic!("{:?}", subspace.rank_constancy)
    };
    assert!(step_radius.is_finite() && step_radius >= 0.0, "{step_radius}");
    assert!(smallest_identified > band, "{smallest_identified} against {band}");
    for free in subspace.unidentified_basis.columns() {
        // One band for the rank, another for the rounding of this product.
        let curvature = free.dot(&hessian.dot(&free));
        assert!(curvature.abs() <= 2.0 * band * free.dot(&free), "{curvature} against {band}");
    }

    let pirls = fit.artifacts.pirls.as_ref().expect("the inner solve");
    let SymmetricMatrix::Dense(hessian) = &pirls.stabilizedhessian_transformed else {
        panic!("31 coefficients have a dense Hessian")
    };
    let penalized = pirls.reparam_result.e_transformed.nrows();
    let spectrum = FittedHessianSpectrum::of(hessian, penalized).expect("its spectrum");
    let design = DesignMatrix::from(coins.x.clone());
    let rho = fit.lambdas.mapv(f64::ln);
    // The certificate over a step of this length in every `ρ`, with this room on both sides.
    let certify = |step: f64, room: f64| {
        let outer = OuterCertificatePoint {
            hessian_rho: &Array2::eye(SMOOTHS),
            gradient: &Array1::from_elem(SMOOTHS, step),
            railed: &[],
            rho: &rho,
            lower: &rho.mapv(|at| at - room),
            upper: &rho.mapv(|at| at + room),
        };
        certify_fitted_identified_rank(pirls, &spectrum, &fit.lambdas, &design, outer)
    };
    let (still, radius) = certify(0.0, f64::INFINITY).expect("a rank at the fit itself");
    assert_eq!(radius, 0.0);

    let mut penalty = Array2::<f64>::zeros(hessian.dim());
    let applied = pirls.reparam_result.applied_penalties().expect("the penalties of the solve");
    for (own, &lambda) in applied.iter().zip(&fit.lambdas) {
        own.accumulate_weighted(&mut penalty, lambda);
    }
    let (sizes, _) = penalty.eigh(Side::Lower).expect("the penalty's spectrum");
    let largest = sizes.iter().fold(0.0_f64, |largest, size| largest.max(size.abs()));
    // `e^step` times the largest penalty rounds by twice the weakest kept curvature.
    let rounding = COLUMNS as f64 * f64::EPSILON * largest;
    let step = (2.0 * still.smallest_identified / rounding).ln();
    assert!(step > 0.0, "{step}");
    match certify(step, f64::INFINITY) {
        Err(EstimationError::IdentifiedRankNotLocallyConstant { .. }) => {}
        other => panic!("{:?}", other.map(|(_, radius)| radius)),
    }
    let (confined, radius) = certify(step, 0.0).expect("a rank at the end of the search's room");
    assert_eq!((radius, confined.smallest_identified), (0.0, still.smallest_identified));
}
