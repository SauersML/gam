//! What the tests of more than one family share: how the derivatives of a likelihood are checked, a
//! moving design, and laws of a latent score, one Gaussian and one that nothing Gaussian describes.

use crate::custom_family::{
    CustomFamily, CustomFamilyBlockPsiDerivative, ParameterBlockSpec, ParameterBlockState,
    build_embedded_dense_psi_operator,
};
use crate::bms::LatentMeasureKind;
use crate::inference::model::SavedLatentZNormalization;
use crate::inference::predict_io::BernoulliMarginalSlopePredictor;
use crate::latent_anchor::AnchorGridOwned;
use gam_problem::types::{LikelihoodScaleMetadata, LikelihoodSpec, LogLikelihoodNormalization};
use gam_problem::{InverseLink, StandardLink};
use gam_solve::estimate::{FitArtifacts, FittedBlock, FittedLinkState, UnifiedFitResultParts};
use gam_solve::pirls::PirlsStatus;
use ndarray::{Array1, Array2};

/// The marginal-slope predictor of a standard normal score with the coefficient `q` in the marginal
/// index, `b` in the slope and nothing else. A test states what it changes.
pub(crate) fn rigid_predictor(q: f64, b: f64) -> BernoulliMarginalSlopePredictor {
    BernoulliMarginalSlopePredictor {
        beta_marginal: Array1::from_elem(1, q),
        beta_slope: Array1::from_elem(1, b),
        beta_score_warp: None,
        beta_link_dev: None,
        beta_residual: None,
        base_link: InverseLink::Standard(StandardLink::Probit),
        z_column: "z".to_string(),
        latent_z_normalization: SavedLatentZNormalization { mean: 0.0, sd: 1.0 },
        latent_z_conditional_calibration: None,
        latent_measure: LatentMeasureKind::StandardNormal,
        prepared_law: Default::default(),
        baseline_marginal: 0.0,
        baseline_slope: 0.0,
        score_warp_runtime: None,
        link_deviation_runtime: None,
        residual_repair: None,
        gaussian_frailty_sd: None,
    }
}

/// What a converged probit fit of 16 rows with these blocks is assembled from: every criterion and
/// both covariances are zero. A test states what it changes.
pub(crate) fn fit_parts(blocks: Vec<FittedBlock>) -> UnifiedFitResultParts {
    let p: usize = blocks.iter().map(|block| block.beta.len()).sum();
    // Assembly requires the top-level λ to be the blocks' λ in block order.
    let lambdas: Array1<f64> =
        blocks.iter().flat_map(|block| block.lambdas.iter().copied()).collect();
    UnifiedFitResultParts {
        blocks,
        training_sample_size: 16,
        training_response_fingerprint: None,
        log_lambdas: lambdas.mapv(f64::ln),
        lambdas,
        likelihood_family: Some(LikelihoodSpec::binomial_probit()),
        likelihood_scale: LikelihoodScaleMetadata::FixedDispersion { phi: 1.0 },
        log_likelihood_normalization: LogLikelihoodNormalization::Full,
        log_likelihood: 0.0,
        deviance: 0.0,
        reml_score: Some(0.0),
        stable_penalty_term: 0.0,
        penalized_objective: Some(0.0),
        outer_iterations: 0,
        outer_gradient_norm: None,
        standard_deviation: 1.0,
        covariance_conditional: Some(Array2::zeros((p, p))),
        covariance_corrected: Some(Array2::zeros((p, p))),
        inference: None,
        fitted_link: FittedLinkState::Standard(None),
        geometry: None,
        block_states: Vec::new(),
        pirls_status: PirlsStatus::Converged,
        max_abs_eta: 0.0,
        artifacts: FitArtifacts::default(),
        inner_cycles: 0,
    }
}

/// `at`, with its coordinate `axis` moved by `step`.
pub(crate) fn moved(at: &Array1<f64>, axis: usize, step: f64) -> Array1<f64> {
    let mut moved = at.clone();
    moved[axis] += step;
    moved
}

/// The unit vector along `axis` of `length` coordinates.
pub(crate) fn unit(length: usize, axis: usize) -> Array1<f64> {
    moved(&Array1::zeros(length), axis, 1.0)
}

/// The entries of `matrices`, one after another.
pub(crate) fn entries(matrices: impl IntoIterator<Item = Array2<f64>>) -> Array1<f64> {
    matrices.into_iter().flatten().collect()
}

/// `exact(axis)[k]` is the derivative of `before(axis, t)[k]` at `t = 0`, for each of `orders`,
/// which name the `k` and say how close: relative to an entry above one, absolute below.
///
/// The differences have four points, so that they err by the fourth power of the step. One with
/// twice the step says how far rounding lets either be trusted.
pub(crate) fn assert_derivatives(
    case: &str,
    orders: &[(&str, f64)],
    axes: usize,
    exact: impl Fn(usize) -> Vec<Array1<f64>>,
    before: impl Fn(usize, f64) -> Vec<Array1<f64>>,
) {
    const STEP: f64 = 1e-3;
    let mut largest = vec![0.0_f64; orders.len()];
    for axis in 0..axes {
        let exact = exact(axis);
        let values =
            [1.0, -1.0, 2.0, -2.0, 4.0, -4.0].map(|steps: f64| before(axis, steps * STEP));
        for (order, &(name, bar)) in orders.iter().enumerate() {
            let difference = |nearest: usize, step: f64| -> Array1<f64> {
                let [up, down, up2, down2]: [&Array1<f64>; 4] =
                    std::array::from_fn(|point| &values[nearest + point][order]);
                ((up - down) * 8.0 - (up2 - down2)) / (12.0 * step)
            };
            let (fine, coarse) = (difference(0, STEP), difference(2, 2.0 * STEP));
            assert_eq!(exact[order].len(), fine.len(), "{case}: the entries of the {name}");
            for (entry, &found) in exact[order].iter().enumerate() {
                let (want, rounding) = (fine[entry], (fine[entry] - coarse[entry]).abs());
                let size = found.abs().max(want.abs());
                let allowed = (bar * size + 1e-9 + rounding).min(bar * size.max(1.0));
                assert!(
                    (found - want).abs() <= allowed,
                    "{case}, axis {axis}: entry {entry} of the {name} is {found:.12e}, and the \
                     difference {want:.12e} with {rounding:.1e} of rounding"
                );
                largest[order] = largest[order].max(found.abs());
            }
        }
    }
    for (&(name, bar), largest) in orders.iter().zip(largest) {
        assert!(largest > 100.0 * bar, "{case}: the {name} vanishes: {largest:.1e}");
    }
}

/// From the log-likelihood that a step is judged by to the third derivative of the information,
/// everything `family` answers at `beta` is the derivative of what it answers one order before.
pub(crate) fn assert_likelihood_derivatives(
    case: &str,
    family: &impl CustomFamily,
    specs: &[ParameterBlockSpec],
    states_at: impl Fn(&Array1<f64>) -> Vec<ParameterBlockState>,
    beta: &Array1<f64>,
    [u, v]: [&Array1<f64>; 2],
) {
    let gradient = |states: &[ParameterBlockState]| {
        family
            .exact_newton_joint_gradient_evaluation(states, specs)
            .expect("gradient")
            .expect("the family has a joint gradient")
            .gradient
    };
    let states = states_at(beta);
    let workspace = family
        .exact_newton_joint_hessian_workspace(&states, specs)
        .expect("workspace")
        .expect("the family has a workspace");
    let third = family
        .jeffreys_third_information_derivative()
        .expect("the family has a third derivative of its information")
        .third_directional_all_axes(&states, specs, u, v)
        .expect("third derivative")
        .expect("the family has a third derivative of its information");
    let (slope, information) = (
        gradient(&states),
        workspace.hessian_dense().expect("information").expect("the family has an information"),
    );
    let orders = [
        ("gradient", 2e-9),
        ("information", 1e-6),
        ("first derivative of the information", 1e-6),
        ("second derivative of the information", 1e-6),
        ("third derivative of the information", 1e-6),
    ];
    let exact = |axis: usize| {
        let along = unit(beta.len(), axis);
        let first = workspace.directional_derivative(&along).expect("first derivative");
        let second = workspace.second_directional_derivative(u, &along).expect("second derivative");
        vec![
            Array1::from_elem(1, slope[axis]),
            -information.column(axis).to_owned(),
            entries(first),
            entries(second),
            entries([third[axis].clone()]),
        ]
    };
    let before = |axis: usize, step: f64| {
        let states = states_at(&moved(beta, axis, step));
        let information = family.exact_newton_joint_hessian(&states).expect("information");
        let first = family
            .exact_newton_joint_hessian_directional_derivative(&states, u)
            .expect("first derivative");
        let second = family
            .exact_newton_joint_hessiansecond_directional_derivative(&states, u, v)
            .expect("second derivative");
        vec![
            Array1::from_elem(1, family.log_likelihood_only(&states).expect("log-likelihood")),
            gradient(&states),
            entries(information),
            entries(first),
            entries(second),
        ]
    };
    assert_derivatives(case, &orders, beta.len(), exact, before);
}

/// A block whose design moves by the matrix `first` along its hyperparameter `axis`, and `first` by
/// `second[b]` along its hyperparameter `b`. A matrix left out is zero, and no penalty moves.
pub(crate) fn design_derivative(
    axis: usize,
    first: Array2<f64>,
    second: Vec<Array2<f64>>,
) -> CustomFamilyBlockPsiDerivative {
    let width = first.ncols();
    let own = second.get(axis).cloned().unwrap_or_else(|| Array2::zeros(first.dim()));
    let others = second.into_iter().enumerate().filter(|&(other, _)| other != axis).collect();
    let operator =
        build_embedded_dense_psi_operator(&first, &own, Some(&others), 0..width, width, axis)
            .expect("matrices of one shape");
    CustomFamilyBlockPsiDerivative {
        implicit_operator: Some(operator),
        implicit_axis: axis,
        implicit_group_id: Some(0),
        ..CustomFamilyBlockPsiDerivative::default()
    }
}

/// Gauss–Hermite nodes and weights for the standard normal law, `m` points:
/// the finite law on which the anchor IS the Gaussian closed form to
/// quadrature tolerance. Nodes ascend, weights sum to one.
///
/// The workspace's one rule, [`gam_math::quadrature::standard_normal_gauss_hermite_rule`],
/// split into its node and weight columns.
pub(crate) fn gauss_hermite_probabilists(m: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    gam_math::quadrature::standard_normal_gauss_hermite_rule(m)
        .map(|rule| rule.into_iter().unzip())
        .map_err(|error| error.to_string())
}

/// A deliberately skewed two-component law on 41 nodes.
pub(crate) fn skewed_grid() -> AnchorGridOwned {
    let nodes: Vec<f64> = (0..41).map(|k| -2.5 + 0.15 * k as f64).collect();
    let raw: Vec<f64> = nodes
        .iter()
        .map(|&u| {
            (-0.5 * ((u + 0.9) / 0.5).powi(2)).exp()
                + 0.35 * (-0.5 * ((u - 1.4) / 0.9).powi(2)).exp()
        })
        .collect();
    let total: f64 = raw.iter().sum();
    AnchorGridOwned::new(nodes, raw.into_iter().map(|w| w / total).collect())
}

/// Shared pinning check for the `RowKernel` dense overrides (gam#3035): each
/// dispatched override must agree with the generic per-row reduction.
pub(crate) mod dense_overrides {
    use crate::row_kernel::{
        RowKernel, build_row_kernel_cache, row_kernel_directional_derivative,
        row_kernel_directional_derivative_all_axes, row_kernel_directional_derivative_generic,
        row_kernel_hessian_dense, row_kernel_hessian_dense_generic,
        row_kernel_second_directional_derivative, row_kernel_second_directional_derivative_all_axes,
    };
    use ndarray::Array2;

    fn max_gap(fast: &Array2<f64>, reference: &Array2<f64>) -> f64 {
        assert_eq!(fast.dim(), reference.dim());
        fast.iter()
            .zip(reference.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max)
    }

    fn max_abs(matrix: &Array2<f64>) -> f64 {
        matrix.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()))
    }

    /// Worst relative gap of every dense override against its generic reduction.
    fn override_gaps<const K: usize>(
        kern: &(impl RowKernel<K> + Sync),
        d_beta: &[f64],
        d_beta_u: &[f64],
    ) -> [f64; 4] {
        let p = kern.n_coefficients();
        let cache = build_row_kernel_cache(kern).expect("row-kernel cache");
        let hessian = row_kernel_hessian_dense(kern, &cache).expect("dispatched dense Hessian");
        let hessian_generic = row_kernel_hessian_dense_generic(kern, &cache.hessians);
        let hessian_gap = max_gap(&hessian, &hessian_generic) / max_abs(&hessian_generic).max(f64::MIN_POSITIVE);

        let directional = row_kernel_directional_derivative(kern, d_beta).expect("dispatched Hdot");
        let directional_generic =
            row_kernel_directional_derivative_generic(kern, d_beta).expect("generic Hdot");
        let directional_gap =
            max_gap(&directional, &directional_generic) / max_abs(&directional_generic).max(f64::MIN_POSITIVE);

        let first = row_kernel_directional_derivative_all_axes(kern).expect("dispatched all-axes Hdot");
        let second =
            row_kernel_second_directional_derivative_all_axes(kern, d_beta_u).expect("dispatched all-axes H2dot");
        assert_eq!((first.len(), second.len()), (p, p));
        let mut first_gap = 0.0_f64;
        let mut second_gap = 0.0_f64;
        for axis in 0..p {
            let mut e_a = vec![0.0; p];
            e_a[axis] = 1.0;
            let first_generic =
                row_kernel_directional_derivative_generic(kern, &e_a).expect("generic per-axis Hdot");
            let second_generic = row_kernel_second_directional_derivative(kern, d_beta_u, &e_a)
                .expect("generic per-axis H2dot");
            first_gap = first_gap.max(max_gap(&first[axis], &first_generic) / max_abs(&first_generic).max(f64::MIN_POSITIVE));
            second_gap =
                second_gap.max(max_gap(&second[axis], &second_generic) / max_abs(&second_generic).max(f64::MIN_POSITIVE));
        }
        [hessian_gap, directional_gap, first_gap, second_gap]
    }

    /// Assert every dense override matches the generic reduction, relative to
    /// the largest entry, within `relative_band`.
    pub(crate) fn assert_dense_overrides_match_generic<const K: usize>(
        label: &str,
        kern: &(impl RowKernel<K> + Sync),
        d_beta: &[f64],
        d_beta_u: &[f64],
        relative_band: f64,
    ) {
        let gaps = override_gaps(kern, d_beta, d_beta_u);
        let names = ["dense Hessian", "directional derivative", "all-axes first", "all-axes second"];
        for (name, gap) in names.iter().zip(gaps) {
            assert!(
                gap <= relative_band,
                "{label}: the {name} override differs from the generic reduction by {gap:e} relative"
            );
        }
        eprintln!("{label}: relative gaps [{}]", gaps.map(|gap| format!("{gap:.2e}")).join(", "));
    }
}
