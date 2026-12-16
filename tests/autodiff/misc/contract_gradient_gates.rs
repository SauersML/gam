use std::sync::RwLock;

use gam::ResourcePolicy;
use gam::custom_family::{
    BlockWorkingSet, BlockwiseFitOptions, CustomFamily, FamilyEvaluation, ParameterBlockSpec,
    ParameterBlockState, PenaltyMatrix,
};
use gam::estimate::{ExternalOptimOptions, evaluate_externalcost, evaluate_externalgradient};
use gam::families::custom_family::{
    CustomFamilyBlockPsiDerivative, CustomFamilyHyperLayout, EvalMode,
    evaluate_custom_family_joint_hyper,
};
use gam::families::gamlss::GaussianLocationScaleFamily;
use gam::matrix::{DenseDesignMatrix, DesignMatrix, SymmetricMatrix};
use gam::smooth::BlockwisePenalty;
use gam::types::{InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};
use ndarray::{Array1, Array2, array};

const FD_STEP: f64 = 5.0e-6;
const OUTER_FD_STEP: f64 = 5.0e-6;
const REL_TOL: f64 = 1.0e-5;
const REL_FLOOR: f64 = 1.0e-8;
const ABS_TOL: f64 = 1.0e-9;

// #1255 noise-matched bar for the non-canonical (probit) GLM-REML outer-gradient
// row. The binomial/probit inner PIRLS solve leaves an O(1e-7..1e-8) noise floor
// on V(ρ); a tight 5e-6 central step over that floor is dominated by noise. A
// wider central step (the standard √(round-off)/curvature trade-off) lifts the FD
// signal cleanly above the floor, and the bar is set to match the residual
// truncation+noise budget. This is NOT a weakened exact-arithmetic bar — a wrong
// analytic gradient disagrees by O(1) relative, orders of magnitude above this.
const PROBIT_REML_FD_STEP: f64 = 1.0e-3;
const PROBIT_REML_REL_TOL: f64 = 2.0e-3;

struct GradientChannel {
    name: &'static str,
    analytic: Vec<f64>,
    fd: Vec<f64>,
}

struct ContractRow {
    name: &'static str,
    run: fn() -> Vec<GradientChannel>,
    /// Per-row relative-agreement bar. Defaults to `REL_TOL` (1e-5) for rows
    /// whose value surface is FD-smooth to near f64 round-off (exact
    /// Gaussian-identity inner solve, or a well-conditioned LAML mode). A
    /// non-canonical GLM-REML row (binomial/probit) carries an irreducible
    /// O(1e-7..1e-8) inner-PIRLS noise floor on V(ρ), so its FD reference cannot
    /// be made tight to 1e-5 even with a well-conditioned, non-separable fixture
    /// — it gets a noise-matched (wider-step) bar instead of being dropped. The
    /// bar is still a real contract: a wrong analytic gradient is off by O(1)
    /// relative, far above any noise-matched threshold. See #1255.
    rel_tol: f64,
}

/// Every way `channel` breaks the contract, one line each.
fn channel_violations(row: &str, channel: &GradientChannel, rel_tol: f64) -> Vec<String> {
    if channel.analytic.len() != channel.fd.len() {
        return vec![format!(
            "{row}/{} length mismatch: analytic={} fd={}",
            channel.name,
            channel.analytic.len(),
            channel.fd.len()
        )];
    }
    let mut violations = Vec::new();
    for idx in 0..channel.analytic.len() {
        let analytic = channel.analytic[idx];
        let fd = channel.fd[idx];
        if !(analytic.is_finite() && fd.is_finite()) {
            violations.push(format!(
                "{row}/{}[{idx}] non-finite: analytic={analytic:.12e} fd={fd:.12e}",
                channel.name
            ));
            continue;
        }
        let rel = (analytic - fd).abs() / analytic.abs().max(fd.abs()).max(REL_FLOOR);
        let abs = (analytic - fd).abs();
        if !(abs < ABS_TOL || rel < rel_tol) {
            violations.push(format!(
                "{row}/{}[{idx}] gradient is not the differential of the value: \
                 analytic={analytic:.12e} fd={fd:.12e} abs={abs:.3e} rel={rel:.3e} (bar={rel_tol:.1e})",
                channel.name
            ));
        }
    }
    violations
}

#[test]
fn gradient_is_differential_contract_gate() {
    // Each row asserts that the analytic gradient is the differential of the
    // value surface, at a per-row bar (`ContractRow::rel_tol`). Most rows use
    // the tight exact-arithmetic bar (REL_TOL = 1e-5), which is meaningful when
    // V(ρ)/objective is FD-smooth to near f64 round-off — i.e. the inner solve
    // is exact (Gaussian-identity) or converges to a well-conditioned LAML mode
    // (custom-family/gamlss).
    //
    // #1255: the non-canonical (probit) GLM-REML row is NOT exempt — it is
    // present, on a non-separable well-conditioned fixture, at a noise-matched
    // bar (`PROBIT_REML_REL_TOL`) with a wider FD step (`PROBIT_REML_FD_STEP`).
    // Its inner PIRLS solve leaves an O(1e-7..1e-8) noise floor on V(ρ), so a
    // 5e-6 step over that floor is pure noise; the wider step lifts the FD signal
    // above the floor. The analytic gradient is correct (it brackets the FD), and
    // a WRONG gradient is off by O(1) relative — far above the noise-matched bar
    // — so this still genuinely gates the binomial/probit nullspace path (whose
    // original #1255 symptom was an out-of-bounds index panic). That same gradient
    // is additionally covered by `objective_gradient_consistency_universal`.
    let rows = [
        ContractRow {
            name: "glm-reml/duchon-901-rank-deficient",
            run: glm_reml_outer_row,
            rel_tol: REL_TOL,
        },
        // #1255: the non-canonical (probit) GLM-REML outer gradient. Previously
        // DELETED from this gate (commit 92e840dc3) rather than fixed, leaving the
        // binomial/probit nullspace path — the one whose original symptom was an
        // OOB index panic — ungated. Restored here on a NON-separable,
        // well-conditioned fixture with a noise-matched FD step + bar, so the
        // path is exercised again at a sound tolerance instead of being absent.
        ContractRow {
            name: "glm-reml/binomial-noncanonical-outer",
            run: glm_reml_binomial_noncanonical_outer_row,
            rel_tol: PROBIT_REML_REL_TOL,
        },
        ContractRow {
            name: "custom-family/joint-laml-penalized-quadratic",
            run: custom_family_joint_laml_penalized_quadratic_row,
            rel_tol: REL_TOL,
        },
        ContractRow {
            name: "gamlss/gaussian-dispersion",
            run: gamlss_gaussian_dispersion_row,
            rel_tol: REL_TOL,
        },
    ];

    // Every row is evaluated before the gate asserts, so one red row cannot hide
    // whether the others hold.
    let mut violations = Vec::new();
    for row in rows {
        let channels = (row.run)();
        if channels.is_empty() {
            violations.push(format!(
                "{} must report at least one gradient channel",
                row.name
            ));
        }
        for channel in channels {
            violations.extend(channel_violations(row.name, &channel, row.rel_tol));
        }
    }
    assert!(
        violations.is_empty(),
        "{} gradient contract violation(s):\n{}",
        violations.len(),
        violations.join("\n")
    );
}

fn glm_reml_outer_row() -> Vec<GradientChannel> {
    gam::init_parallelism();
    let n = 96usize;
    let k = 6usize;
    let p = 1 + 2 * k;
    let mut x = Array2::<f64>::zeros((n, p));
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        x[[i, 0]] = 1.0;
        let z = -1.0 + 2.0 * i as f64 / (n as f64 - 1.0);
        let mut acc = 1.0;
        for j in 0..k {
            acc *= z;
            x[[i, 1 + j]] = acc;
            x[[i, 1 + k + j]] = acc + 1.0e-3 * ((i + j) as f64).sin();
        }
        y[i] = 0.4 + (std::f64::consts::PI * z).sin() + 0.05 * (7.0 * z).cos();
    }
    let weights = Array1::<f64>::ones(n);
    let offset = Array1::<f64>::zeros(n);
    let penalties = vec![
        BlockwisePenalty::new(1..(1 + k), gam::test_support::coefficient_difference_penalty(k, 2)),
        BlockwisePenalty::new((1 + k)..p, gam::test_support::coefficient_difference_penalty(k, 2)),
    ];
    let opts = ExternalOptimOptions {
        latent_cloglog: None,
        mixture_link: None,
        optimize_mixture: false,
        sas_link: None,
        optimize_sas: false,
        family: LikelihoodSpec::new(
            ResponseFamily::Gaussian,
            InverseLink::Standard(StandardLink::Identity),
        ),
        compute_inference: true,
        skip_rho_posterior_inference: false,
        max_iter: 1000,
        tol: 1.0e-9,
        nullspace_dims: vec![2, 2],
        linear_constraints: None,
        firth_bias_reduction: None,
        rho_prior: Default::default(),
        persistent_warm_start_store: None,
    };
    let rho = array![0.15, 0.1501];
    let analytic = evaluate_externalgradient(
        y.view(),
        weights.view(),
        x.clone(),
        offset.view(),
        &penalties,
        &opts,
        &rho,
    )
    .expect("GLM REML gradient");
    let mut fd = Vec::new();
    for j in 0..rho.len() {
        let mut plus = rho.clone();
        plus[j] += OUTER_FD_STEP;
        let mut minus = rho.clone();
        minus[j] -= OUTER_FD_STEP;
        let fp = evaluate_externalcost(
            y.view(),
            weights.view(),
            x.clone(),
            offset.view(),
            &penalties,
            &opts,
            &plus,
        )
        .expect("GLM REML f+");
        let fm = evaluate_externalcost(
            y.view(),
            weights.view(),
            x.clone(),
            offset.view(),
            &penalties,
            &opts,
            &minus,
        )
        .expect("GLM REML f-");
        fd.push((fp - fm) / (2.0 * OUTER_FD_STEP));
    }
    vec![GradientChannel {
        name: "rho",
        analytic: analytic.to_vec(),
        fd,
    }]
}

/// #1255: non-canonical (probit-link) binomial GLM-REML outer-gradient row.
///
/// This row was deleted by 92e840dc3 because its ORIGINAL fixture built a
/// perfectly-separable response (`sin(πz)+0.3cos(3z) > 0`), which drives the
/// probit MLE to the boundary (|η| ~ 1e2–1e3) and leaves V(ρ) too noisy for a
/// tight 5e-6 FD reference. The honest fix (proposed in the issue itself) is to
/// restore the row on a NON-separable, well-conditioned fixture at a
/// noise-matched FD step + bar — NOT to drop the only coverage of the
/// binomial/probit nullspace path whose symptom was an OOB index panic.
///
/// The response here is generated from a smooth probability bounded into
/// [0.2, 0.8] and thresholded against a deterministic low-discrepancy sequence,
/// so the two classes OVERLAP across the whole covariate range (no separating
/// hyperplane in the degree-6 design). The probit MLE stays interior and the
/// inner PIRLS solve is well conditioned; the residual O(1e-7..1e-8) noise floor
/// on V(ρ) is cleared by the wider `PROBIT_REML_FD_STEP`.
fn glm_reml_binomial_noncanonical_outer_row() -> Vec<GradientChannel> {
    gam::init_parallelism();
    let n = 240usize;
    let k = 6usize;
    let p = 1 + 2 * k;
    let mut x = Array2::<f64>::zeros((n, p));
    let mut y = Array1::<f64>::zeros(n);
    // Golden-ratio low-discrepancy sequence in (0,1): deterministic, equidistributed,
    // and uncorrelated with the smooth signal, so labels overlap (non-separable).
    let inv_phi = 2.0 / (1.0 + 5.0_f64.sqrt()); // 1/φ ≈ 0.618…
    for i in 0..n {
        x[[i, 0]] = 1.0;
        let z = -1.0 + 2.0 * i as f64 / (n as f64 - 1.0);
        let mut acc = 1.0;
        for j in 0..k {
            acc *= z;
            x[[i, 1 + j]] = acc;
            x[[i, 1 + k + j]] = acc + 1.0e-3 * ((i + j) as f64).sin();
        }
        // Smooth signal mapped into a MODERATE probability band [0.2, 0.8] so
        // neither tail saturates: p = 0.5 + 0.3·sin(πz)·cos(z).
        let signal = (std::f64::consts::PI * z).sin() * z.cos();
        let prob = 0.5 + 0.3 * signal;
        // Deterministic threshold from the golden sequence → overlapping labels.
        let u = (0.5 + (i as f64) * inv_phi).fract();
        y[i] = if u < prob { 1.0 } else { 0.0 };
    }
    let weights = Array1::<f64>::ones(n);
    let offset = Array1::<f64>::zeros(n);
    let penalties = vec![
        BlockwisePenalty::new(1..(1 + k), gam::test_support::coefficient_difference_penalty(k, 2)),
        BlockwisePenalty::new((1 + k)..p, gam::test_support::coefficient_difference_penalty(k, 2)),
    ];
    let opts = ExternalOptimOptions {
        latent_cloglog: None,
        mixture_link: None,
        optimize_mixture: false,
        sas_link: None,
        optimize_sas: false,
        family: LikelihoodSpec::new(
            ResponseFamily::Binomial,
            InverseLink::Standard(StandardLink::Probit),
        ),
        compute_inference: true,
        skip_rho_posterior_inference: false,
        max_iter: 300,
        tol: 1.0e-12,
        nullspace_dims: vec![2, 2],
        linear_constraints: None,
        firth_bias_reduction: None,
        rho_prior: Default::default(),
        persistent_warm_start_store: None,
    };
    // Moderate-smoothing ρ: keeps the fit away from both the λ→0 (interpolating,
    // ill-conditioned) and λ→∞ (degenerate null-space) corners.
    let rho = array![0.6, 0.65];
    let analytic = evaluate_externalgradient(
        y.view(),
        weights.view(),
        x.clone(),
        offset.view(),
        &penalties,
        &opts,
        &rho,
    )
    .expect("binomial GLM REML gradient");
    let mut fd = Vec::new();
    for j in 0..rho.len() {
        let mut plus = rho.clone();
        plus[j] += PROBIT_REML_FD_STEP;
        let mut minus = rho.clone();
        minus[j] -= PROBIT_REML_FD_STEP;
        let fp = evaluate_externalcost(
            y.view(),
            weights.view(),
            x.clone(),
            offset.view(),
            &penalties,
            &opts,
            &plus,
        )
        .expect("binomial GLM REML f+");
        let fm = evaluate_externalcost(
            y.view(),
            weights.view(),
            x.clone(),
            offset.view(),
            &penalties,
            &opts,
            &minus,
        )
        .expect("binomial GLM REML f-");
        fd.push((fp - fm) / (2.0 * PROBIT_REML_FD_STEP));
    }
    vec![GradientChannel {
        name: "rho",
        analytic: analytic.to_vec(),
        fd,
    }]
}

/// A penalized multi-coefficient quadratic family. With a single penalty
/// block of dimension `m`, the LAML objective is
///     V(ρ) = ½‖β̂−c‖² + ½λ β̂ᵀSβ̂ + ½ log|H| − ½ log|λ S|₊ − ½(m−ν)ρ,
/// where H = I + λS and `c` is a per-coefficient target. The `½ log|H|`
/// term is genuinely ρ-dependent and non-separable across the eigenbasis
/// of S, so it exercises the same matrix-function-of-ρ machinery whose
/// value↔gradient drift is the bug class under test.
#[derive(Clone)]
struct PenalizedQuadraticFamily {
    target: Array1<f64>,
}

impl CustomFamily for PenalizedQuadraticFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let beta = &block_states
            .first()
            .ok_or_else(|| "missing block 0".to_string())?
            .beta;
        if beta.len() != self.target.len() {
            return Err("beta/target dimension mismatch".to_string());
        }
        let resid = beta - &self.target;
        let nll = 0.5 * resid.iter().map(|r| r * r).sum::<f64>();
        let m = beta.len();
        Ok(FamilyEvaluation {
            log_likelihood: -nll,
            blockworking_sets: vec![BlockWorkingSet::ExactNewton {
                gradient: resid.mapv(|r| -r),
                hessian: SymmetricMatrix::Dense(Array2::<f64>::eye(m)),
            }],
        })
    }

    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        let m = block_states
            .first()
            .ok_or_else(|| "missing block 0".to_string())?
            .beta
            .len();
        Ok(Some(Array2::<f64>::eye(m)))
    }

    fn has_explicit_joint_hessian(&self) -> bool {
        true
    }

    fn exact_newton_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        direction: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        if block_idx != 0 {
            return Ok(None);
        }
        let m = block_states
            .first()
            .ok_or_else(|| "missing block 0".to_string())?
            .beta
            .len();
        if direction.len() != m {
            return Err("direction dimension mismatch".to_string());
        }
        // The Hessian is the constant identity ⇒ its directional
        // derivative w.r.t. β is the zero matrix.
        Ok(Some(Array2::<f64>::zeros((m, m))))
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        direction: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let m = block_states
            .first()
            .ok_or_else(|| "missing block 0".to_string())?
            .beta
            .len();
        if direction.len() != m {
            return Err("direction dimension mismatch".to_string());
        }
        Ok(Some(Array2::<f64>::zeros((m, m))))
    }
}

fn penalized_quadratic_specs(
    target: &Array1<f64>,
    penalty: Array2<f64>,
) -> Vec<ParameterBlockSpec> {
    let m = target.len();
    vec![ParameterBlockSpec {
        name: "penalized-quadratic".to_string(),
        design: DesignMatrix::Dense(DenseDesignMatrix::from(Array2::<f64>::eye(m))),
        offset: Array1::<f64>::zeros(m),
        penalties: vec![PenaltyMatrix::Dense(penalty)],
        nullspace_dims: vec![0],
        initial_log_lambdas: Array1::<f64>::zeros(1),
        initial_beta: Some(Array1::<f64>::zeros(m)),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    }]
}

fn custom_family_opts() -> BlockwiseFitOptions {
    BlockwiseFitOptions {
        use_remlobjective: true,
        compute_covariance: false,
        ridge_floor: 1e-12,
        inner_tol: 1e-10,
        ..BlockwiseFitOptions::default()
    }
}

fn distinct_diag_penalty(m: usize) -> Array2<f64> {
    let mut s = Array2::<f64>::zeros((m, m));
    for j in 0..m {
        s[[j, j]] = 1.0 + j as f64;
    }
    s
}

fn custom_family_joint_laml_penalized_quadratic_row() -> Vec<GradientChannel> {
    let target = array![0.5_f64, -0.3, 0.8, 0.1];
    let family = PenalizedQuadraticFamily {
        target: target.clone(),
    };
    let specs = penalized_quadratic_specs(&target, distinct_diag_penalty(target.len()));
    let opts = custom_family_opts();
    let hyper_layout = CustomFamilyHyperLayout::new(
        vec![Vec::<CustomFamilyBlockPsiDerivative>::new()],
        vec![],
        Array1::zeros(0),
    )
    .expect("empty hyper layout");
    let rho = array![0.4];
    let analytic = evaluate_custom_family_joint_hyper(
        &family,
        &specs,
        &opts,
        &rho,
        &hyper_layout,
        None,
        EvalMode::ValueAndGradient,
    )
    .expect("custom-family joint LAML gradient eval")
    .gradient;
    let mut fd = Vec::new();
    for j in 0..rho.len() {
        let mut plus = rho.clone();
        plus[j] += OUTER_FD_STEP;
        let mut minus = rho.clone();
        minus[j] -= OUTER_FD_STEP;
        let fp = evaluate_custom_family_joint_hyper(
            &family,
            &specs,
            &opts,
            &plus,
            &hyper_layout,
            None,
            EvalMode::ValueAndGradient,
        )
        .expect("custom-family joint LAML f+")
        .objective;
        let fm = evaluate_custom_family_joint_hyper(
            &family,
            &specs,
            &opts,
            &minus,
            &hyper_layout,
            None,
            EvalMode::ValueAndGradient,
        )
        .expect("custom-family joint LAML f-")
        .objective;
        fd.push((fp - fm) / (2.0 * OUTER_FD_STEP));
    }
    vec![GradientChannel {
        name: "rho",
        analytic: analytic.to_vec(),
        fd,
    }]
}

fn spec_without_penalty(name: &str, design: Array2<f64>) -> ParameterBlockSpec {
    let n = design.nrows();
    ParameterBlockSpec {
        name: name.to_string(),
        design: DesignMatrix::from(design),
        offset: Array1::zeros(n),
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

fn gamlss_gaussian_dispersion_row() -> Vec<GradientChannel> {
    let n = 32usize;
    let mut x_mu = Array2::<f64>::zeros((n, 2));
    let mut x_ls = Array2::<f64>::zeros((n, 2));
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let t = -1.0 + 2.0 * i as f64 / (n as f64 - 1.0);
        x_mu[[i, 0]] = 1.0;
        x_mu[[i, 1]] = t;
        x_ls[[i, 0]] = 1.0;
        x_ls[[i, 1]] = t * t - 1.0 / 3.0;
        let mu = 0.3 + 0.7 * t;
        let log_sigma = -0.25_f64 + 0.2 * (t * t - 1.0 / 3.0);
        y[i] = mu + log_sigma.exp() * (0.35 * (5.0 * t).sin() + 0.12 * (11.0 * t).cos());
    }
    let specs = vec![
        spec_without_penalty("mu", x_mu.clone()),
        spec_without_penalty("log_sigma", x_ls.clone()),
    ];
    let weights = Array1::ones(n);
    let sigma_floor =
        gam::families::sigma_link::gaussian_resolution_sigma_floor(y.view(), weights.view())
            .expect("resolution σ floor of the Gaussian fixture");
    let family = GaussianLocationScaleFamily {
        y,
        weights,
        mu_design: Some(specs[GaussianLocationScaleFamily::BLOCK_MU].design.clone()),
        log_sigma_design: Some(
            specs[GaussianLocationScaleFamily::BLOCK_LOG_SIGMA]
                .design
                .clone(),
        ),
        sigma_floor,
        policy: ResourcePolicy::default_library(),
        cached_row_scalars: RwLock::new(None),
    };
    let beta_mu = array![0.25, 0.55];
    let beta_ls = array![-0.35, 0.18];
    let states = vec![
        ParameterBlockState {
            beta: beta_mu.clone(),
            eta: x_mu.dot(&beta_mu),
        },
        ParameterBlockState {
            beta: beta_ls.clone(),
            eta: x_ls.dot(&beta_ls),
        },
    ];
    let eval = family.evaluate(&states).expect("GAMLSS fixed-state eval");
    let analytic_mu = match &eval.blockworking_sets[GaussianLocationScaleFamily::BLOCK_MU] {
        BlockWorkingSet::Diagonal {
            working_response,
            working_weights,
        } => x_mu
            .t()
            .dot(&(working_weights * &(working_response - &states[0].eta))),
        BlockWorkingSet::NaturalDiagonal { score, .. } => x_mu.t().dot(score),
        BlockWorkingSet::ExactNewton { gradient, .. } => gradient.clone(),
    };
    let analytic_ls = match &eval.blockworking_sets[GaussianLocationScaleFamily::BLOCK_LOG_SIGMA] {
        BlockWorkingSet::Diagonal {
            working_response,
            working_weights,
        } => x_ls
            .t()
            .dot(&(working_weights * &(working_response - &states[1].eta))),
        BlockWorkingSet::NaturalDiagonal { score, .. } => x_ls.t().dot(score),
        BlockWorkingSet::ExactNewton { gradient, .. } => gradient.clone(),
    };
    let value_at = |flat: &Array1<f64>| -> f64 {
        let mu_beta = flat.slice(ndarray::s![0..2]).to_owned();
        let ls_beta = flat.slice(ndarray::s![2..4]).to_owned();
        let trial_states = vec![
            ParameterBlockState {
                beta: mu_beta.clone(),
                eta: x_mu.dot(&mu_beta),
            },
            ParameterBlockState {
                beta: ls_beta.clone(),
                eta: x_ls.dot(&ls_beta),
            },
        ];
        family
            .log_likelihood_only(&trial_states)
            .expect("GAMLSS fixed-state log-likelihood")
    };
    let beta = array![beta_mu[0], beta_mu[1], beta_ls[0], beta_ls[1]];
    let mut fd = Vec::new();
    for j in 0..beta.len() {
        let mut plus = beta.clone();
        plus[j] += FD_STEP;
        let mut minus = beta.clone();
        minus[j] -= FD_STEP;
        fd.push((value_at(&plus) - value_at(&minus)) / (2.0 * FD_STEP));
    }
    vec![
        GradientChannel {
            name: "mu-beta",
            analytic: analytic_mu.to_vec(),
            fd: fd[0..2].to_vec(),
        },
        GradientChannel {
            name: "log-sigma-beta",
            analytic: analytic_ls.to_vec(),
            fd: fd[2..4].to_vec(),
        },
    ]
}
