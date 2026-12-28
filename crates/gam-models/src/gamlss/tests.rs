#![cfg(test)]
//! Location-scale fits from end to end, what they refuse, and their rows at the
//! ends of the number line. The derivatives are in `derivative_tests.rs`.

use super::derivative_tests::{block, dense};
use super::dispersion_family::{DispersionGlmLocationScaleFamily, dispersion_row_kernel};
use super::*;
use crate::custom_family::{PenaltyMatrix, fit_custom_family_fixed_log_lambdas};
use crate::fit_orchestration::{FitConfig, FitResult, fit_from_formula};
use faer::Side;
use gam_data::EncodedDataset;
use gam_linalg::faer_ndarray::FaerEigh;
use gam_problem::test_support::spec_from_dense;
use gam_terms::basis::{
    CenterStrategy, MaternBasisSpec, MaternIdentifiability, MaternNu,
    initializewiggle_knots_from_seed,
};
use gam_terms::smooth::{ShapeConstraint, SmoothBasisSpec, SmoothTermSpec};
use gam_test_support::reference::rmse;
use gam_test_support::rng::TestRng;
use ndarray::array;
use std::f64::consts::PI;

/// The floor of σ. A fit takes it from the grid its response was recorded on
/// (`gaussian_resolution_sigma_floor`); the rows are exact for any.
const TEST_SIGMA_FLOOR: f64 = 0.01;
const PROBIT: InverseLink = InverseLink::Standard(StandardLink::Probit);

/// The curvature of a zero of the Tweedie family in `η_d = −log φ` is the observed `c/φ` with
/// `c = μ^{2−p}/(2−p)`. The expected one of the whole density is `2c/φ` (#1107).
#[test]
fn a_tweedie_zero_has_its_observed_curvature_1107() {
    for (p, eta_mu, eta_d) in
        [(1.3, -2.0, -1.0), (1.5, -0.5, 0.5), (1.5, 1.0, -1.5), (1.7, 2.0, 2.0), (1.1, -3.0, 0.0)]
    {
        let kind = DispersionFamilyKind::Tweedie { p };
        let found = dispersion_row_kernel(kind, 0.0, eta_mu, eta_d, 1.0).disp_weight;
        let exact = ((2.0 - p) * eta_mu + eta_d).exp() / (2.0 - p);
        assert!((found / exact - 1.0).abs() <= 1e-10, "p = {p}: {found:e}, exactly {exact:e}");
    }
}

/// Far in the tails the log-likelihood is the linear predictor itself, or its exponential: neither
/// is lost with the probability it belongs to.
#[test]
fn a_binomial_location_scale_log_likelihood_survives_a_rounded_probability() {
    for (link, threshold, expected) in [
        (StandardLink::Logit, array![-1000.0, 1000.0], -2000.0),
        (StandardLink::CLogLog, array![-20.0, 1000.0], -20.0_f64.exp() - 1000.0),
    ] {
        let family = BinomialLocationScaleFamily {
            y: array![0.0, 1.0],
            weights: Array1::ones(2),
            link_kind: InverseLink::Standard(link),
            threshold_design: None,
            log_sigma_design: None,
            jeffreys_armed: false,
        };
        let states = [threshold, array![0.0, 0.0]]
            .map(|eta| ParameterBlockState { beta: array![0.0], eta });
        let found = family.log_likelihood_only(&states).expect("a tail log-likelihood");
        assert!(
            (found - expected).abs() <= 1e-14 * expected.abs(),
            "{link:?}: {found}, exactly {expected}"
        );
    }
}

/// A Gaussian family with unit weights on responses of zero.
fn gaussian_at_zero(rows: usize) -> GaussianLocationScaleFamily {
    GaussianLocationScaleFamily {
        y: Array1::zeros(rows),
        weights: Array1::ones(rows),
        mu_design: None,
        log_sigma_design: None,
        sigma_floor: TEST_SIGMA_FLOOR,
        cached_row_scalars: std::sync::RwLock::new(None),
    }
}

/// `σ = floor + e^η` runs from its floor to `1e152`, and the working sets stay exact. With
/// `κ = e^η/σ` a row on its mean has the location weight `1/σ²`, the scale weight `2κ²` and the
/// scale response `η − 1/(2κ)`. The step is that of the expected information: where `κ` is one the
/// log-likelihood falls on a straight line and has no curvature to divide by.
#[test]
fn gaussian_working_sets_are_exact_from_the_floor_to_the_far_tail() {
    let eta = array![350.0, 200.0, -20.0];
    let family = gaussian_at_zero(3);
    let states = |eta: &Array1<f64>| {
        [Array1::zeros(3), eta.clone()]
            .map(|eta| ParameterBlockState { beta: Array1::zeros(0), eta })
    };
    let eval = family.evaluate(&states(&eta)).expect("three representable rows");
    let working = |block: usize| match &eval.blockworking_sets[block] {
        BlockWorkingSet::Diagonal { working_response, working_weights } => {
            (working_response.clone(), working_weights.clone())
        }
        _ => panic!("block {block} has no diagonal working set"),
    };
    let (_, location) = working(GaussianLocationScaleFamily::BLOCK_MU);
    let (response, scale) = working(GaussianLocationScaleFamily::BLOCK_LOG_SIGMA);
    for (row, &eta) in eta.iter().enumerate() {
        let sigma = TEST_SIGMA_FLOOR + eta.exp();
        let kappa = eta.exp() / sigma;
        for (what, found, exact) in [
            ("location weight", location[row], sigma.recip() * sigma.recip()),
            ("scale weight", scale[row], 2.0 * kappa * kappa),
            ("scale response", response[row], eta - 0.5 / kappa),
        ] {
            assert!(
                (found / exact - 1.0).abs() <= 4.0 * f64::EPSILON,
                "{what} at {eta}: {found:e}, exactly {exact:e}"
            );
        }
    }

    let h = 1e-4;
    let [below, at, above] = [-h, 0.0, h].map(|step| {
        let moved = array![eta[0] + step, eta[1], eta[2]];
        family.log_likelihood_only(&states(&moved)).expect("a log-likelihood")
    });
    assert!(((above - below) / (2.0 * h) + 1.0).abs() < 1e-6, "the slope is minus one");
    assert!((above - 2.0 * at + below).abs() < 1e-5, "and there is no curvature");
}

/// Beside a constant scale the location is a Gaussian regression, so its strengths are the variance
/// of that one's noise over that of its curve. A change of units moves both, and an offset neither.
#[test]
fn a_location_beside_a_constant_scale_has_the_strengths_of_its_regression_4665() {
    let (n, p) = (60, 7);
    let mut rng = TestRng::new(4665);
    let x = Array2::from_shape_fn((n, p), |(i, j)| (PI * (i as f64 + 0.5) * j as f64 / n as f64).cos());
    let y = Array1::from_shape_fn(n, |i| (0.12 * i as f64).sin() + 0.3 * rng.normal());
    let penalty = Array2::from_diag(&Array1::from_shape_fn(p, |j| (j as f64).powi(4)));
    let regression = GaussianRemlMultiPenaltyProblem::new(
        x.view(),
        y.view().insert_axis(ndarray::Axis(1)),
        std::slice::from_ref(&penalty),
        1,
    )
    .and_then(|problem| problem.fit(None))
    .expect("an optimum")
    .evaluation;
    for unit in [1e-2_f64, 1.0, 1e2] {
        let offset = Array1::from_shape_fn(n, |i| unit * (i as f64 - 9.0));
        let family = GaussianLocationScaleFamily {
            y: &y * unit + &offset,
            sigma_floor: 1e-9 * unit,
            ..gaussian_at_zero(n)
        };
        let mut location = spec_from_dense("mu", x.clone());
        location.offset = offset;
        location.penalties = vec![PenaltyMatrix::Dense(penalty.clone())];
        location.initial_log_lambdas = array![0.0];
        let mut scale = spec_from_dense("log_sigma", Array2::ones((n, 1)));
        scale.initial_beta = Some(array![(0.7 * unit).ln()]);
        let found = builders::strengths_beside_the_scale(&family, &[location, scale])
            .expect("a representable start")
            .expect("an optimum");
        let exact = (regression.lambdas[0] / (regression.sigma2 * unit * unit)).ln();
        assert!((found[0] - exact).abs() < 1e-4, "unit {unit}: {}, exactly {exact}", found[0]);
    }
}

/// A prior weight of two counts a row twice, in the strengths that the search starts from too.
#[test]
fn a_weight_of_two_starts_the_location_where_two_equal_rows_do_4665() {
    let (n, p) = (24, 5);
    let mut rng = TestRng::new(4666);
    let x = Array2::from_shape_fn((n, p), |(i, j)| (PI * (i as f64 + 0.5) * j as f64 / n as f64).cos());
    let y = Array1::from_shape_fn(n, |i| (0.3 * i as f64).sin() + 0.4 * rng.normal());
    let strength = |copies: usize, weight: f64| {
        let rows: Vec<usize> = (0..n * copies).map(|row| row % n).collect();
        let family = GaussianLocationScaleFamily {
            y: y.select(ndarray::Axis(0), &rows),
            weights: Array1::from_elem(rows.len(), weight),
            ..gaussian_at_zero(rows.len())
        };
        let mut location = spec_from_dense("mu", x.select(ndarray::Axis(0), &rows));
        location.penalties =
            vec![PenaltyMatrix::Dense(Array2::from_diag(&Array1::from_shape_fn(p, |j| (j as f64).powi(4))))];
        location.initial_log_lambdas = array![0.0];
        let scale = spec_from_dense("log_sigma", Array2::ones((rows.len(), 1)));
        builders::strengths_beside_the_scale(&family, &[location, scale])
            .expect("a representable start")
            .expect("an optimum")[0]
    };
    let (weighted, repeated) = (strength(1, 2.0), strength(2, 1.0));
    assert!((weighted - repeated).abs() < 1e-4, "{weighted} against {repeated}");
}

#[test]
fn a_gaussian_scale_that_overflows_is_refused_by_its_row() {
    let one = Array2::ones((1, 1));
    let states = [0.0, 710.0].map(|beta| block(&one, array![beta].view()));
    let specs = ["mu", "log_sigma"].map(|name| spec_from_dense(name, one.clone()));
    let refusal = gaussian_at_zero(1)
        .exact_newton_joint_hessian_with_specs(&states, &specs)
        .expect_err("σ = e^710 has no value");
    assert!(refusal.contains("row 0") && refusal.contains("Gaussian scale link"), "{refusal}");
}

pub(crate) fn simple_matern_term_collection(
    feature_cols: &[usize],
    length_scale: f64,
) -> TermCollectionSpec {
    TermCollectionSpec {
        smooth_terms: vec![SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: "spatial".to_string(),
            basis: SmoothBasisSpec::Matern {
                feature_cols: feature_cols.to_vec(),
                spec: MaternBasisSpec {
                    periodic: None,
                    center_strategy: CenterStrategy::EqualMass { num_centers: 6 },
                    length_scale: gam_terms::basis::MaternLengthScale::auto_resolved(length_scale),
                    nu: MaternNu::ThreeHalves,
                    include_intercept: false,
                    identifiability: MaternIdentifiability::CenterSumToZero,
                    aniso_log_scales: None,
                },
                input_scale: None,
            },
            shape: ShapeConstraint::None.into(),
        }],
        ..empty_term_collection()
    }
}

pub(crate) fn empty_term_collection() -> TermCollectionSpec {
    TermCollectionSpec {
        linear_terms: Vec::new(),
        random_effect_terms: Vec::new(),
        smooth_terms: Vec::new(),
        level: Default::default(),
    }
}

/// A linear effect of the first covariate.
fn linear_term_collection() -> TermCollectionSpec {
    TermCollectionSpec {
        linear_terms: vec![gam_terms::smooth::LinearTermSpec {
            name: "t".to_string(),
            feature_cols: vec![0],
            double_penalty: true,
            coefficient_geometry: gam_terms::smooth::LinearCoefficientGeometry::Unconstrained,
            coefficient_min: None,
            coefficient_max: None,
            frozen_function_mass: None,
        }],
        ..empty_term_collection()
    }
}

/// `n` places along a curve in the plane: `t` over `[0, 1]`, and `wave(t)`.
fn curve(n: usize, wave: impl Fn(f64) -> f64) -> Array2<f64> {
    Array2::from_shape_fn((n, 2), |(i, j)| {
        let t = i as f64 / (n as f64 - 1.0);
        if j == 0 { t } else { wave(t) }
    })
}

/// A one where the row's number is a multiple of `a` or of `b`.
fn binary(n: usize, a: usize, b: usize) -> Array1<f64> {
    Array1::from_shape_fn(n, |i| if i % a == 0 || i % b == 0 { 1.0 } else { 0.0 })
}

/// The terms of a fit with unit weights and without offsets.
fn unweighted(
    y: Array1<f64>,
    meanspec: TermCollectionSpec,
    noisespec: TermCollectionSpec,
) -> LocationScaleTermSpec {
    let n = y.len();
    LocationScaleTermSpec {
        y,
        weights: Array1::ones(n),
        meanspec,
        noisespec,
        mean_offset: Array1::zeros(n),
        noise_offset: Array1::zeros(n),
    }
}

/// A location-scale fit refuses wrong input before any search, as the caller's mistake and with the
/// reason in words.
#[test]
fn a_location_scale_fit_refuses_wrong_input_by_name() {
    let n = 8usize;
    let data = curve(n, f64::cos);
    let matern = || simple_matern_term_collection(&[0, 1], 0.4);
    let labels = || binary(n, 2, 2);
    let (options, kappa_options) =
        (BlockwiseFitOptions::default(), SpatialLengthScaleOptimizationOptions::default());
    let check = |refusal: Option<(gam_problem::FailureCategory, String)>, reason: &str| {
        let (category, message) = refusal.unwrap_or_else(|| panic!("must be refused: {reason}"));
        assert_eq!(category, gam_problem::FailureCategory::Input, "{message}");
        assert!(message.contains(reason), "{message}");
    };

    let mut spec = unweighted(Array1::zeros(n), matern(), matern());
    spec.weights[2] = -0.5;
    let refusal = fit_gaussian_location_scale_terms(data.view(), spec, &options, &kappa_options)
        .err()
        .map(|err| (err.category(), err.to_string()));
    check(refusal, "weights must be finite and non-negative");

    let mut two = labels();
    two[3] = 2.0;
    for (link, rows, y, noisespec, reason) in [
        (StandardLink::Probit, n, two, matern(), "binomial response must be finite in [0,1]"),
        (StandardLink::Probit, n - 1, labels(), matern(), "data row count must match response"),
        (StandardLink::Logit, n, labels(), matern(), "cannot have smooth, group or factor terms"),
        (
            StandardLink::Logit,
            n,
            labels(),
            empty_term_collection(),
            "intercept-only log_sigma is not a binomial scale model",
        ),
    ] {
        let spec = unweighted(y, matern(), noisespec);
        let observed = data.slice(s![..rows, ..]);
        let link = InverseLink::Standard(link);
        let refusal =
            fit_binomial_location_scale_terms(observed, spec, link, &options, &kappa_options)
                .err()
                .map(|err| (err.category(), err.to_string()));
        check(refusal, reason);
    }
}

/// The intercept of log σ is the exact scale gauge of `q = −threshold/σ`: a design with it is
/// refused, not fitted to the collapse it brings (#3879). Without the constant the terms build.
#[test]
fn a_binomial_log_sigma_with_an_intercept_is_refused_3879() {
    let data = curve(12, |t| (2.0 * PI * t).sin());
    let likelihood = BinomialLocationScale { link_kind: PROBIT };
    let mean = simple_matern_term_collection(&[0, 1], 0.45);
    let spec = unweighted(binary(12, 3, 5), mean, linear_term_collection());
    let design = |terms: &TermCollectionSpec| {
        build_term_collection_design(data.view(), terms).expect("design")
    };
    let mean_design = design(&spec.meanspec);
    let blocks_on = |noise_design: &TermCollectionDesign| {
        let rho = Array1::zeros(mean_design.penalties.len() + noise_design.penalties.len());
        location_scale_blocks(&spec, &likelihood, &rho, [&mean_design, noise_design], None)
    };
    let with_intercept = design(&spec.noisespec);
    assert!(!with_intercept.intercept_range.is_empty());
    let refusal = blocks_on(&with_intercept).err().expect("the scale gauge must be refused");
    assert!(refusal.contains("exact scale gauge"), "{refusal}");

    let gauged = design(&binomial_log_sigma_gauge_spec(linear_term_collection()));
    assert!(gauged.intercept_range.is_empty());
    assert_eq!(gauged.design.ncols(), 1);
    let blocks = blocks_on(&gauged).expect("the terms without the constant build");
    // Without the declaration the solver reads the rank off the stored matrix, where a structural
    // zero can stand above the eigensolver's band (#2921).
    assert!(!mean_design.nullspace_dims.is_empty());
    assert_eq!(blocks[0].nullspace_dims, mean_design.nullspace_dims);
    assert_eq!(blocks[1].nullspace_dims, gauged.nullspace_dims);
}

fn spatial_options() -> BlockwiseFitOptions {
    BlockwiseFitOptions {
        inner_max_cycles: 48,
        inner_tol: 1e-4,
        outer_tol: 1e-4,
        ..BlockwiseFitOptions::default()
    }
}

/// The mean is curved and the noise grows along the curve, so that both smooths have an optimum
/// inside the range of their smoothing parameters.
#[test]
fn a_gaussian_fit_with_two_spatial_smooths_converges() {
    let data = curve(48, |t| (2.0 * PI * t).sin());
    let mut rng = TestRng::new(0x9E37);
    let y = data
        .outer_iter()
        .map(|x| 0.6 * (2.0 * PI * x[0]).sin() + 0.2 * x[1] + (x[0] - 0.9).exp() * rng.normal())
        .collect();
    let [mean, noise] = [0.35, 0.6].map(|scale| simple_matern_term_collection(&[0, 1], scale));
    let fit = fit_gaussian_location_scale_terms(
        data.view(),
        unweighted(y, mean, noise),
        &BlockwiseFitOptions { outer_max_iter: 60, ..spatial_options() },
        &SpatialLengthScaleOptimizationOptions::default(),
    )
    .expect("gaussian location-scale spatial fit");
    assert!(fit.fit.penalized_objective().is_some_and(f64::is_finite));
    assert_eq!(fit.fit.block_states.len(), 2);
}

#[test]
fn a_binomial_fit_with_a_spatial_threshold_and_a_known_scale_converges() {
    let data = curve(36, |t| (3.0 * PI * t).cos());
    let mean = simple_matern_term_collection(&[0, 1], 0.4);
    let mut spec = unweighted(binary(36, 5, 7), mean, empty_term_collection());
    spec.noise_offset = data.column(0).to_owned();
    let fit = fit_binomial_location_scale_terms(
        data.view(),
        spec,
        PROBIT,
        &spatial_options(),
        &SpatialLengthScaleOptimizationOptions::default(),
    )
    .expect("binomial location-scale spatial fit");
    assert!(fit.fit.penalized_objective().is_some_and(f64::is_finite));
    assert_eq!(fit.fit.block_states.len(), 2);
    // The intercept is the gauge constant the builder removes: σ = e^{offset}.
    assert_eq!(fit.fit.block_states[1].beta.len(), 0);
}

/// A smooth of the noise leaves the mean alone where the noise is constant. In #365 it took up the
/// residuals of the mean, which then fell flat: an error of about 1.5 against 0.03 of a plain fit.
#[test]
fn a_smooth_noise_keeps_the_mean_of_homoscedastic_data_365() {
    let mut rng = TestRng::new(0x365);
    let x: Vec<f64> = (0..300).map(|_| 6.0 * rng.unit() - 3.0).collect();
    let truth: Vec<f64> = x.iter().map(|x| 1.0 + 0.7 * x + x.sin()).collect();
    let rows = x.iter().zip(&truth).map(|(&x, mean)| [x, mean + (-0.5_f64).exp() * rng.normal()]);
    let data = EncodedDataset::from_rows(["x", "y"], rows);
    let config = FitConfig {
        family: Some("gaussian".to_string()),
        noise_formula: Some("1 + s(x, bs='tps')".to_string()),
        ..FitConfig::default()
    };
    let result = fit_from_formula("y ~ s(x, bs='tps')", &data, &config).expect("a fit");
    let FitResult::GaussianLocationScale(fit) = result else {
        panic!("a noise formula makes a Gaussian location-scale fit");
    };
    let mean = &fit.fit.fit.block_states[GaussianLocationScaleFamily::BLOCK_MU].eta;
    let error = rmse(&mean.to_vec(), &truth);
    assert!(error < 0.5, "the smooth noise cost the mean an error of {error:.4}");
}

/// The binary rows of #2647, whose threshold is a spatial smooth.
fn warped_table() -> (Array2<f64>, Array1<f64>, TermCollectionSpec) {
    let data = curve(30, |t| (2.5 * PI * t).sin());
    (data, binary(30, 4, 9), simple_matern_term_collection(&[0, 1], 0.45))
}

/// A link wiggle of degree 2 with a curvature penalty, over the indices of [`warped_table`].
fn warp() -> SelectedWiggleBasis {
    let seed = Array1::linspace(-1.5, 1.5, 30);
    let (block, knots) =
        BinomialLocationScaleWiggleFamily::buildwiggle_block_input(seed.view(), 2, 4, 2, false)
            .expect("wiggle block");
    let penalties = crate::wiggle::canonical_wiggle_function_penalties(&knots, 2, &[2], false)
        .expect("wiggle penalties");
    SelectedWiggleBasis { knots, degree: 2, block, penalty_metadata: penalties.metadata }
}

/// The criterion of a warped fit has a minimum (#2647). The linear element of the warp rescales the
/// index it is composed onto. Without a penalty on it the objective fell along that orbit without
/// end, and a solve returned wherever its cycles ran out. A guard makes such a solve stop, but not
/// at one point from two budgets.
#[test]
fn a_warped_fit_has_one_optimum_whatever_its_budget_2647() {
    let (data, y, threshold) = warped_table();
    let [short, long] = [48, 200].map(|inner_max_cycles| {
        let fit = fit_binomial_location_scale_terms_with_selected_wiggle(
            data.view(),
            unweighted(y.clone(), threshold.clone(), linear_term_collection()),
            PROBIT,
            warp(),
            &BlockwiseFitOptions { inner_max_cycles, ..spatial_options() },
            &SpatialLengthScaleOptimizationOptions::default(),
        )
        .unwrap_or_else(|error| panic!("{inner_max_cycles} cycles: {error}"));
        assert_eq!(fit.fit.block_states.len(), 3);
        fit.fit.penalized_objective().expect("a converged fit has an objective")
    });
    assert!(
        (short - long).abs() <= 1e-9 * (1.0 + short.abs()),
        "48 cycles end at {short:.12e}, 200 cycles at {long:.12e}"
    );
}

/// Only the penalty makes the joint system of a warped fit solvable, and it must do so in every
/// direction (#2647). At `β = 0` all indices are zero and the warp's basis is one row over and
/// over, so the Hessian of the likelihood has exact zeros in the warp's block. With the curvature
/// penalty alone the linear warp stayed one: the smallest eigenvalue was a ridge of `1e-10`. It is
/// now about a hundredth of the largest.
#[test]
fn the_penalty_leaves_no_direction_of_a_warped_fit_free_2647() {
    let (data, y, threshold) = warped_table();
    let n = y.len();
    let threshold =
        build_term_collection_design(data.view(), &threshold).expect("threshold design");
    let SelectedWiggleBasis { knots, degree, block: warp, .. } = warp();
    let family = BinomialLocationScaleWiggleFamily {
        y,
        weights: Array1::ones(n),
        link_kind: PROBIT,
        threshold_design: None,
        log_sigma_design: None,
        wiggle_knots: knots,
        wiggle_degree: degree,
        jeffreys_armed: false,
    };
    let designs = [threshold.design.clone(), dense(Array2::zeros((n, 0))), warp.design.clone()];
    let states = designs.each_ref().map(|design| ParameterBlockState {
        beta: Array1::zeros(design.ncols()),
        eta: Array1::zeros(n),
    });
    let specs = designs.map(|design| ParameterBlockSpec {
        name: "block".to_string(),
        design,
        offset: Array1::zeros(n),
        ..ParameterBlockSpec::defaults()
    });
    let mut hessian = family
        .exact_newton_joint_hessian_with_specs(&states, &specs)
        .expect("joint Hessian")
        .expect("the family has a joint Hessian");

    let start = threshold.design.ncols();
    let (values, vectors) = hessian.eigh(Side::Lower).expect("eigenvalues");
    let largest = values.iter().fold(0.0_f64, |most, value| most.max(value.abs()));
    let free = (0..values.len())
        .filter(|&k| values[k].abs() <= 1e-12 * largest)
        .filter(|&k| vectors.slice(s![start.., k]).mapv(|entry| entry * entry).sum() > 0.99)
        .count();
    assert!(free >= 2, "the likelihood alone fixes all but {free} directions of the warp");

    // λ = 1 on every penalty.
    let of_the_threshold = threshold.penalties_as_penalty_matrix().into_iter().map(|s| (0, s));
    let width = warp.design.ncols();
    let of_the_warp = warp.penalties.iter().map(|s| (start, s.to_penalty_matrix(width)));
    for (start, penalty) in of_the_threshold.chain(of_the_warp) {
        let penalty = penalty.to_dense();
        let block = start..start + penalty.nrows();
        hessian.slice_mut(s![block.clone(), block]).scaled_add(1.0, &penalty);
    }
    let sizes = hessian.eigh(Side::Lower).expect("eigenvalues").0.mapv(f64::abs);
    let smallest = sizes.iter().fold(f64::INFINITY, |least, &size| least.min(size));
    let largest = sizes.iter().fold(0.0_f64, |most, &size| most.max(size));
    assert!(smallest > 1e-4 * largest, "eigenvalues from {smallest:.6e} to {largest:.6e}");
}

/// A fit of the mean and the precision of counts, both of which vary, converges at fixed smoothing
/// parameters (#1606). The observed information of the precision is negative wherever a count lies
/// below what the precision allows for. Such rows had been given a tiny weight instead, and the
/// score divided by it sent the step to 1e10. The blocks step with the expected information.
#[test]
fn a_negative_binomial_fit_converges_on_heteroscedastic_counts_1606() {
    const ROWS: usize = 600;
    const COLUMNS: usize = 6;
    let along = |i: usize| (i as f64 + 0.5) / ROWS as f64;
    let across = |i: usize| (i as f64 * 0.6180339887) % 1.0;
    let log_mean = Array1::from_shape_fn(ROWS, |i| 1.4 + 1.1 * (2.2 * along(i)).sin());
    let log_precision = Array1::from_shape_fn(ROWS, |i| 3.4 * across(i) - 1.2);

    // Each count is the first whose distribution function passes a uniform draw.
    let mut rng = TestRng::new(0x1606);
    let y = Array1::from_shape_fn(ROWS, |i| {
        let (mean, precision) = (log_mean[i].exp(), log_precision[i].exp());
        let (mut count, mut rest) = (0.0, rng.unit());
        let mut mass = (precision / (precision + mean)).powf(precision);
        while rest > mass && mass > 0.0 {
            rest -= mass;
            mass *= (count + precision) / (count + 1.0) * mean / (mean + precision);
            count += 1.0;
        }
        count
    });

    // Cosines have no constant among them. The level of a block is its offset, so that the
    // identifiability audit finds no column twice.
    let smooth = |name: &str, place: &dyn Fn(usize) -> f64, level: f64| {
        let design = Array2::from_shape_fn((ROWS, COLUMNS), |(i, j)| {
            (2.0 / ROWS as f64).sqrt() * (PI * (j + 1) as f64 * place(i)).cos()
        });
        let penalty = Array2::from_diag(&array![0.0, 0.0, 1.0, 4.0, 9.0, 16.0]);
        ParameterBlockSpec {
            offset: Array1::from_elem(ROWS, level),
            penalties: vec![PenaltyMatrix::Dense(penalty)],
            nullspace_dims: vec![2],
            initial_log_lambdas: array![0.5_f64.ln()],
            ..spec_from_dense(name, design)
        }
    };
    let specs = [
        smooth("mean", &along, log_mean.sum() / ROWS as f64),
        smooth("log_precision", &across, log_precision.sum() / ROWS as f64),
    ];
    let family = DispersionGlmLocationScaleFamily {
        kind: DispersionFamilyKind::NegativeBinomial,
        y,
        weights: Array1::ones(ROWS),
        jeffreys_armed: true,
    };
    let options = BlockwiseFitOptions::default();
    let fit = fit_custom_family_fixed_log_lambdas(&family, &specs, &options)
        .expect("the inner solve converges");
    let fitted = &fit.block_states[DispersionGlmLocationScaleFamily::BLOCK_MEAN].eta;
    let error = rmse(&fitted.to_vec(), &log_mean.to_vec());
    assert!(error < 0.3, "the fitted log mean is off by {error:.3}");
}

/// A warped binomial family over 48 rows, with a state for each of its three blocks.
fn warped_rows() -> (BinomialLocationScaleWiggleFamily, [ParameterBlockState; 3]) {
    const ROWS: usize = 48;
    let threshold = Array2::from_shape_fn((ROWS, 3), |(i, j)| {
        (i as f64 * 0.17 + j as f64 * 0.29).sin() * 0.4
    });
    let log_sigma = Array2::from_shape_fn((ROWS, 2), |(i, j)| {
        (i as f64 * 0.23 + j as f64 * 0.41).cos() * 0.3
    });
    let threshold = block(&threshold, array![0.20, -0.10, 0.05].view());
    let log_sigma = block(&log_sigma, array![0.30, -0.15].view());
    let seed = Array1::linspace(-1.0, 1.0, ROWS);
    let family = BinomialLocationScaleWiggleFamily {
        y: binary(ROWS, 2, 2),
        weights: Array1::ones(ROWS),
        link_kind: PROBIT,
        threshold_design: None,
        log_sigma_design: None,
        wiggle_knots: initializewiggle_knots_from_seed(seed.view(), 2, 3).expect("wiggle knots"),
        wiggle_degree: 2,
        jeffreys_armed: false,
    };
    let index = Array1::from_shape_fn(ROWS, |i| {
        let sigma = exp_sigma_from_eta_scalar(log_sigma.eta[i]);
        binomial_location_scale_q0(threshold.eta[i], sigma)
    });
    let basis = family.wiggle_design(index.view()).expect("the warp's basis at the index");
    let beta = Array1::from_shape_fn(basis.ncols(), |j| 0.05 * ((j + 1) as f64).cos());
    let warp = block(&basis, beta.view());
    (family, [threshold, log_sigma, warp])
}

/// Release speed gate for the Hessian of a binomial location-scale wiggle row
/// (#932): one evaluation in Taylor coordinates, whose cost does not grow with
/// the basis width `pw`, must beat `pw` independent `Order2<3>` compositions.
///
/// The timed unit is one row, over cores, bases and link derivatives built once
/// for both arms. Each arm is outlined so that its fixture-invariant work cannot
/// be hoisted out of the batch, and the predictors are nudged per call so that no
/// two calls share an input.
///
/// Last timed 2026-12-18 on a Xeon 6975P-C, µs per pass over the fixture's rows: 0.24 against 5.4.
#[test]
fn release_measure_bls_wiggle_order2_rows_vs_per_column_tower_932() {
    use gam_math::jet_scalar::{JetField, JetScalar, Order2};
    use gam_math::paired_timing::{SpeedGate, batched, paired_interleaved};

    let (family, states) = warped_rows();
    let n = family.y.len();
    let eta_t = &states[BinomialLocationScaleWiggleFamily::BLOCK_T].eta;
    let eta_ls = &states[BinomialLocationScaleWiggleFamily::BLOCK_LOG_SIGMA].eta;
    let etaw = &states[BinomialLocationScaleWiggleFamily::BLOCK_WIGGLE].eta;
    let betaw = &states[BinomialLocationScaleWiggleFamily::BLOCK_WIGGLE].beta;

    let LikelihoodRows { rows, .. } = family.likelihood_rows(&states, 0).expect("wiggle rows");

    #[inline(never)]
    fn production_row(row: &BinomialLsWiggleRow, eta_t: f64, eta_ls: f64) -> f64 {
        let mut row = *row;
        row.eta_t = eta_t;
        row.eta_ls = eta_ls;
        let (_, h) = row.gradient_hessian();
        h[0][0] + h[0][1] + h[2][2] + h[0][2]
    }

    // The naive generic assembly: per (row, column) an independent Order2<3>
    // over (eta_t, eta_ls, betaw_j), composed exactly as the oracle above,
    // over the same core and bases built once.
    let core = binomial_location_scale_core(
        &family.y,
        &family.weights,
        eta_t,
        eta_ls,
        Some(etaw),
        &family.link_kind,
    )
    .expect("binomial location-scale core");
    let b0 = family
        .wiggle_basiswith_options(core.q0.view(), BasisOptions::value())
        .expect("wiggle value basis");
    let d0 = family
        .wiggle_basiswith_options(core.q0.view(), BasisOptions::first_derivative())
        .expect("wiggle first-derivative basis");
    let dd0 = family
        .wiggle_basiswith_options(core.q0.view(), BasisOptions::second_derivative())
        .expect("wiggle second-derivative basis");

    let loss: Vec<[f64; 2]> = (0..n)
        .map(|row| {
            let (m1, m2, _) = binomial_neglog_q_derivatives_dispatch(
                family.y[row],
                family.weights[row],
                core.q0[row] + etaw[row],
                core.mu[row],
                core.dmu_dq[row],
                core.d2mu_dq2[row],
                core.d3mu_dq3[row],
                &family.link_kind,
            );
            [m1, m2]
        })
        .collect();

    struct TowerBatch<'a> {
        b0: &'a Array2<f64>,
        d0: &'a Array2<f64>,
        dd0: &'a Array2<f64>,
        betaw: &'a Array1<f64>,
        loss: &'a [[f64; 2]],
    }

    #[inline(never)]
    fn tower_row(batch: &TowerBatch<'_>, row: usize, eta_t: f64, eta_ls: f64) -> f64 {
        let [m1, m2] = batch.loss[row];
        let eta_t_t = Order2::<3>::variable(eta_t, 0);
        let eta_ls_t = Order2::<3>::variable(eta_ls, 1);
        let q0_tower = (eta_t_t * -1.0) * (eta_ls_t * -1.0).exp();
        let pw = batch.b0.ncols();
        let mut folded = 0.0;
        for j in 0..pw {
            let mut q = q0_tower;
            for k in 0..pw {
                let coef = if k == j {
                    Order2::<3>::variable(batch.betaw[j], 2)
                } else {
                    Order2::<3>::constant(batch.betaw[k])
                };
                let basis_k =
                    q0_tower.compose_unary([batch.b0[[row, k]], batch.d0[[row, k]], batch.dd0[[row, k]], 0.0, 0.0]);
                q = q + coef * basis_k;
            }
            let nll = q.compose_unary([0.0, m1, m2, 0.0, 0.0]);
            folded += nll.h[0][0] + nll.h[0][2] + nll.h[2][2];
        }
        folded
    }

    let tower_batch = TowerBatch {
        b0: &b0,
        d0: &d0,
        dd0: &dd0,
        betaw,
        loss: &loss,
    };

    // Sanity: both arms produce finite folds on every row of the fixture.
    for row in 0..n {
        assert!(production_row(&rows[row], eta_t[row], eta_ls[row]).is_finite());
        assert!(tower_row(&tower_batch, row, eta_t[row], eta_ls[row]).is_finite());
    }

    // Speed contract, release profile only (`SpeedGate::open` documents why):
    // one arm call is one row; a batch walks the fixture's rows in turn, each at
    // its own nudged predictors.
    if cfg!(debug_assertions) {
        return;
    }
    let mut gate = SpeedGate::open("BLS-WIGGLE-ORDER2-932");
    let mut production_cursor = 0usize;
    let mut tower_cursor = 0usize;
    let timing = paired_interleaved(
        15,
        10,
        0x9320_B15B,
        batched(n, |nudge| {
            let row = production_cursor % n;
            production_cursor += 1;
            production_row(&rows[row], eta_t[row] + nudge, eta_ls[row] + nudge)
        }),
        batched(n, |nudge| {
            let row = tower_cursor % n;
            tower_cursor += 1;
            tower_row(&tower_batch, row, eta_t[row] + nudge, eta_ls[row] + nudge)
        }),
    );
    gate.faster("order2", &timing, "production", "per_column_tower");
    gate.finish();
}
