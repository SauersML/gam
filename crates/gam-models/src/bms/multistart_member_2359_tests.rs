//! gnomon#2359: the result of a member of a parallel multistart does not depend
//! on which searches ran beside it, and nothing at one β is built twice.

use super::expected_information::InformationSlot;
use super::family::*;
use super::row_kernel::{
    BernoulliMarginalSlopeExactNewtonJointHessianWorkspace, BernoulliRigidRowKernel,
};
use super::*;
use crate::custom_family::ExactNewtonJointHessianWorkspace;
use gam_linalg::matrix::{DenseDesignMatrix, DesignMatrix};
use gam_problem::custom_family::IndependentOuterSearch;
use gam_problem::{InverseLink, ParameterBlockState, StandardLink};
use ndarray::{Array1, Array2};
use std::sync::Arc;

/// The marginal and the slope design of 24 rows.
fn designs() -> [Array2<f64>; 2] {
    let marginal = |i: usize, j: usize| if j == 0 { 1.0 } else { ((i * (j + 2)) as f64 * 0.31).sin() };
    let slope = |i: usize, j: usize| if j == 0 { 1.0 } else { ((i + 3 * j) as f64 * 0.23).cos() };
    [
        Array2::from_shape_fn((24, 3), |(i, j)| marginal(i, j)),
        Array2::from_shape_fn((24, 2), |(i, j)| slope(i, j)),
    ]
}

/// A rigid probit family on those rows and a β-state for it.
fn rigid_fixture() -> (BernoulliMarginalSlopeFamily, Vec<ParameterBlockState>) {
    let [marginal_x, slope_x] = designs();
    let n = marginal_x.nrows();
    let family = BernoulliMarginalSlopeFamily {
        jeffreys_armed: true,
        residual: None,
        search: None,
        y: Arc::new(Array1::from_shape_fn(n, |i| {
            if (i * 7) % 5 < 2 { 1.0 } else { 0.0 }
        })),
        weights: Arc::new(Array1::from_shape_fn(n, |i| 0.6 + 0.02 * i as f64)),
        z: Arc::new(Array1::from_shape_fn(n, |i| 1.3 * (i as f64 * 0.57).sin())),
        latent_measure: LatentMeasureKind::StandardNormal,
        gaussian_frailty_sd: None,
        base_link: InverseLink::Standard(StandardLink::Probit),
        marginal_design: DesignMatrix::Dense(DenseDesignMatrix::from(marginal_x.clone())),
        slope_design: DesignMatrix::Dense(DenseDesignMatrix::from(slope_x.clone())),
        score_warp: None,
        link_dev: None,
        intercept_warm_starts: Some(
            new_intercept_warm_start_cache_on_law(&LatentMeasureKind::StandardNormal, n)
                .expect("an intercept cache on the standard-normal law"),
        ),
        outer_start_levels: None,
    };
    let marginal_beta = Array1::from_vec(vec![-0.2, 0.3, -0.15]);
    let slope_beta = Array1::from_vec(vec![0.4, -0.25]);
    let states = vec![
        ParameterBlockState {
            eta: marginal_x.dot(&marginal_beta),
            beta: marginal_beta,
        },
        ParameterBlockState {
            eta: slope_x.dot(&slope_beta),
            beta: slope_beta,
        },
    ];
    (family, states)
}

fn member(family: &BernoulliMarginalSlopeFamily) -> BernoulliMarginalSlopeFamily {
    family.outer_search_member(Arc::new(gam_runtime::resource::SearchLaneBudget::new(
        u64::MAX, None,
    )))
}

/// Two kernels of one member at one β read one set of third and fourth tensors. Without that a fit
/// is as right, but slower.
#[test]
fn a_members_rigid_tensors_are_built_once_at_a_point_2359() {
    let (family, states) = rigid_fixture();
    let family = member(&family);
    let [first, second] =
        [(); 2].map(|()| BernoulliRigidRowKernel::new(family.clone(), states.clone()));
    assert!(std::ptr::eq(first.third_rows(), second.third_rows()), "third tensors");
    assert!(std::ptr::eq(first.fourth_rows(), second.fourth_rows()), "fourth tensors");
}

/// A link deviation with its lowest knot at `lowest`.
fn link_runtime(lowest: f64) -> DeviationRuntime {
    let config = DeviationBlockConfig {
        num_internal_knots: 3,
        ..DeviationBlockConfig::default()
    };
    let seed = Array1::linspace(lowest, 1.8, 8);
    build_link_deviation_block_from_knots_design_seed_and_weights(&seed, &seed, &config)
        .expect("link deviation block")
        .runtime
}

/// The rigid family with a link deviation, and its designs. Its row intercepts are root solves
/// started from the family's own warm starts, so an exact cache carries the roots its builder's
/// history converged to.
fn flex_fixture() -> (BernoulliMarginalSlopeFamily, Array2<f64>, Array2<f64>, usize) {
    let (mut family, _) = rigid_fixture();
    let link = link_runtime(-1.8);
    let link_width = link.basis_dim();
    family.jeffreys_armed = false;
    family.link_dev = Some(link);
    let [marginal_x, slope_x] = designs();
    (family, marginal_x, slope_x, link_width)
}

/// The flex fixture's β-state moved `t` along one fixed direction.
fn flex_states(
    marginal_x: &Array2<f64>,
    slope_x: &Array2<f64>,
    link_width: usize,
    t: f64,
) -> Vec<ParameterBlockState> {
    let marginal_beta = Array1::from_vec(vec![-0.2 + 0.03 * t, 0.3 - 0.02 * t, -0.15 + 0.01 * t]);
    let slope_beta = Array1::from_vec(vec![0.4 + 0.02 * t, -0.25 + 0.015 * t]);
    let link_beta =
        Array1::from_shape_fn(link_width, |index| -0.001 * (1.0 + 0.1 * t) * (index as f64 + 1.0));
    vec![
        ParameterBlockState {
            eta: marginal_x.dot(&marginal_beta),
            beta: marginal_beta,
        },
        ParameterBlockState {
            eta: slope_x.dot(&slope_beta),
            beta: slope_beta,
        },
        ParameterBlockState {
            eta: Array1::zeros(marginal_x.nrows()),
            beta: link_beta,
        },
    ]
}

/// The solver's Hessian, the expected information of its prior and the ψ terms read one exact
/// cache at one β, and a deviation with other knots has its own.
#[test]
fn one_exact_cache_serves_everything_at_a_point() {
    let (family, marginal_x, slope_x, link_width) = flex_fixture();
    let family = member(&family);
    let states = flex_states(&marginal_x, &slope_x, link_width, 0.0);
    let workspace =
        BernoulliMarginalSlopeExactNewtonJointHessianWorkspace::new(family.clone(), states.clone())
            .expect("flex joint Hessian workspace");
    let direction = Array1::from_elem(5 + link_width, 0.1);
    let along = [InformationSlot::Coefficients(&direction)];
    family.expected_information(&states, &[], None).expect("information");
    family.expected_information(&states, &along, None).expect("its derivative");
    let at_the_point = family.exact_eval_cache(&states).expect("exact eval cache");
    assert!(Arc::ptr_eq(&at_the_point, &workspace.cache), "the point's cache was built again");

    let mut other = family.clone();
    other.link_dev = Some(link_runtime(-2.4));
    assert_eq!(other.link_dev.as_ref().map(DeviationRuntime::basis_dim), Some(link_width));
    let elsewhere = other.exact_eval_cache(&states).expect("exact eval cache on other knots");
    assert!(!Arc::ptr_eq(&elsewhere, &at_the_point), "other knots reused the cache");
}

/// What a search's value at β is built from, as bits: the log-likelihood,
/// gradient and joint Hessian of the exact cache its store serves at β.
fn evaluation_bits(family: &BernoulliMarginalSlopeFamily, states: &[ParameterBlockState]) -> Vec<u64> {
    let workspace = BernoulliMarginalSlopeExactNewtonJointHessianWorkspace::new(
        family.clone(),
        states.to_vec(),
    )
    .expect("flex joint Hessian workspace");
    let fused = workspace.fused_gradient_dense().expect("flex fused evaluation");
    let hessian = workspace
        .hessian_dense()
        .expect("flex dense joint Hessian")
        .expect("a flex workspace assembles its dense joint Hessian");
    std::iter::once(fused.gradient.log_likelihood)
        .chain(fused.gradient.gradient.iter().copied())
        .chain(hessian.iter().copied())
        .map(f64::to_bits)
        .collect()
}

/// gam-97's pin: six members walk their own β paths, which start at the β the
/// parent evaluated last and return to it, one member after another (one lane)
/// and all at once in lockstep (six lanes). Every evaluation is bit-identical
/// between the two. Were members to share the process-wide store, the lockstep
/// members would all read the parent's β0 cache, built from the parent's warm
/// starts, where one after another every member but the first rebuilds it from
/// its own.
#[test]
fn a_multistart_members_values_are_bit_identical_at_one_and_six_lanes_2359() {
    let (family, marginal_x, slope_x, link_width) = flex_fixture();
    let states = |t: f64| flex_states(&marginal_x, &slope_x, link_width, t);
    let paths: Vec<Vec<Vec<ParameterBlockState>>> = (0..6)
        .map(|k| {
            let step = 0.1 * (k as f64 + 1.0);
            vec![states(0.0), states(step), states(-step), states(0.0)]
        })
        .collect();
    // Before each schedule the parent leaves its β0 cache, built from its own
    // warm starts after another β, in the process-wide store.
    let parent_evaluates = || {
        evaluation_bits(&family, &states(0.7));
        evaluation_bits(&family, &states(0.0));
    };
    parent_evaluates();
    let one_lane: Vec<Vec<Vec<u64>>> = paths
        .iter()
        .map(|path| {
            let searching = member(&family);
            path.iter()
                .map(|point| evaluation_bits(&searching, point))
                .collect()
        })
        .collect();
    parent_evaluates();
    let lockstep = std::sync::Barrier::new(paths.len());
    let six_lanes: Vec<Vec<Vec<u64>>> = std::thread::scope(|scope| {
        let lanes: Vec<_> = paths
            .iter()
            .map(|path| {
                let searching = member(&family);
                let lockstep = &lockstep;
                scope.spawn(move || {
                    path.iter()
                        .map(|point| {
                            lockstep.wait();
                            evaluation_bits(&searching, point)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        lanes
            .into_iter()
            .map(|lane| lane.join().expect("a lane panicked"))
            .collect()
    });
    for (index, (alone, beside)) in one_lane.iter().zip(&six_lanes).enumerate() {
        assert_eq!(
            alone, beside,
            "member {index}'s evaluations differ between one lane and six"
        );
    }
}

/// A fit on its own reads the process-wide store, which outlives it. Its key is
/// the content its rows read: a family with the same values in fresh buffers
/// hits, and a family whose empirical law alone differs — same data, same β,
/// same η — misses, where a key on buffer addresses and the law's variant hit.
#[test]
fn the_process_wide_exact_cache_is_keyed_on_the_data_and_the_law_it_reads() {
    let on_law = |weights: [f64; 3]| {
        let (mut family, states) = rigid_fixture();
        let law = LatentMeasureKind::GlobalEmpirical {
            grid: EmpiricalZGrid::new(vec![-1.5, 0.0, 1.5], weights.to_vec(), "test law")
                .expect("valid grid"),
        };
        family.intercept_warm_starts = Some(
            new_intercept_warm_start_cache_on_law(&law, family.y.len())
                .expect("an intercept cache on the empirical law"),
        );
        family.latent_measure = law;
        (family, states)
    };
    let build = |(family, states): &(BernoulliMarginalSlopeFamily, Vec<ParameterBlockState>)| {
        family
            .exact_eval_cache(states)
            .expect("empirical exact eval cache")
    };
    let first = build(&on_law([0.25, 0.5, 0.25]));
    assert!(
        Arc::ptr_eq(&build(&on_law([0.25, 0.5, 0.25])), &first),
        "the same data, law and β in fresh buffers missed the exact cache"
    );
    assert!(
        !Arc::ptr_eq(&build(&on_law([0.3, 0.4, 0.3])), &first),
        "a different empirical law reused another law's exact cache"
    );
}
