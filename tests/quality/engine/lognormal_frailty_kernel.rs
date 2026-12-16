//! The log-normal frailty kernel recovers a known frailty spread by maximum
//! likelihood, and equals direct quadrature of the same likelihood.

use gam::families::survival::lognormal_kernel::{LatentSurvivalRow, LatentSurvivalRowJet};
use gam::quadrature::QuadratureContext;
use rayon::iter::{IntoParallelIterator, ParallelIterator};

/// Deterministic SplitMix64 PRNG — gives a fixed-seed, dependency-free stream so
/// the synthetic dataset is reproducible and identical on every run.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Next uniform in the open interval (0, 1).
    fn next_unit(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // Map the top 53 bits to (0,1); nudge off the endpoints so log/inverse-CDF
        // transforms below never hit +/-inf.
        let u = ((z >> 11) as f64) / ((1u64 << 53) as f64);
        u.clamp(f64::MIN_POSITIVE, 1.0 - 1e-16)
    }

    /// Standard normal via Acklam's inverse-CDF rational approximation.
    fn next_normal(&mut self) -> f64 {
        let p = self.next_unit();
        const A: [f64; 6] = [
            -3.969683028665376e+01,
            2.209460984245205e+02,
            -2.759285104469687e+02,
            1.383577518672690e+02,
            -3.066479806614716e+01,
            2.506628277459239e+00,
        ];
        const B: [f64; 5] = [
            -5.447609879822406e+01,
            1.615858368580409e+02,
            -1.556989798598866e+02,
            6.680131188771972e+01,
            -1.328068155288572e+01,
        ];
        const C: [f64; 6] = [
            -7.784894002430293e-03,
            -3.223964580411365e-01,
            -2.400758277161838e+00,
            -2.549732539343734e+00,
            4.374664141464968e+00,
            2.938163982698783e+00,
        ];
        const D: [f64; 4] = [
            7.784695709041462e-03,
            3.224671290700398e-01,
            2.445134137142996e+00,
            3.754408661907416e+00,
        ];
        let plow = 0.02425;
        let phigh = 1.0 - plow;
        if p < plow {
            let q = (-2.0 * p.ln()).sqrt();
            (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
                / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
        } else if p <= phigh {
            let q = p - 0.5;
            let r = q * q;
            (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
                / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
        } else {
            let q = (-2.0 * (1.0 - p).ln()).sqrt();
            -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
                / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
        }
    }

    /// Unit-rate exponential via inverse-CDF.
    fn next_exp(&mut self) -> f64 {
        -self.next_unit().ln()
    }
}

/// Aggregate gam's marginal log-likelihood and its analytic `log sigma`
/// derivatives across all rows at frailty scale `sigma` (mu fixed at 0). Returns
/// `(loglik, score_log_sigma, neg_hessian_log_sigma)`, summing the per-row jets
/// produced by gam's own `LatentSurvivalRowJet`.
fn gam_logsigma_jet(
    quadctx: &QuadratureContext,
    cum_hazard: &[f64],
    events: &[f64],
    baseline_slope: f64,
    sigma: f64,
) -> (f64, f64, f64) {
    // The per-row jets are independent Gauss-Hermite quadrature evaluations; the
    // dominant cost of this MLE is the ~10^5 jet evaluations across the Newton +
    // backtracking loop. Fan them across the rayon pool, then sum the per-row
    // (log_lik, score, neg_hessian) triples back IN ROW ORDER so the accumulated
    // floats are bit-identical to the serial reduction — the Newton path and
    // every asserted recovery bar are unchanged, only wall-clock improves.
    let per_row: Vec<(f64, f64, f64)> = (0..cum_hazard.len())
        .into_par_iter()
        .map(|i| {
            let mass_exit = cum_hazard[i];
            let row = if events[i] > 0.5 {
                // Exact event: hazard_loaded = h_0(t) = baseline_slope.
                LatentSurvivalRow::exact_event(0.0, mass_exit, 0.0, 0.0, baseline_slope, 0.0)
            } else {
                LatentSurvivalRow::right_censored(0.0, mass_exit, 0.0, 0.0)
            };
            let jet = LatentSurvivalRowJet::evaluate(quadctx, &row, 0.0, sigma)
                .expect("gam kernel row likelihood");
            (jet.log_lik, jet.score_log_sigma, jet.neg_hessian_log_sigma)
        })
        .collect();
    let mut loglik = 0.0;
    let mut score = 0.0;
    let mut neg_hess = 0.0;
    for (ll, sc, nh) in &per_row {
        loglik += ll;
        score += sc;
        neg_hess += nh;
    }
    (loglik, score, neg_hess)
}

#[test]
fn lognormal_hazard_multiplier_kernel_recovers_frailty_variance() {
    // ---- synthetic clustered right-censored survival data -----------------
    // m groups of n_per rows; baseline H_0(t) = baseline_slope * t (linear,
    // Makeham-like), with frailty U_g ~ N(0, sigma_true^2) shared within group.
    // Event time from T = -ln(S)/(baseline_slope * exp(U)) with S = exp(-E),
    // E ~ Exp(1), i.e. integrating H(t|U) = H_0(t)*exp(U) to a draw. Times are
    // administratively censored at `tau` to produce a censored/event mix.
    //
    // 200 groups (1600 rows): the frailty-scale MLE's sampling error scales as
    // ~1/sqrt(#groups), and the PRIMARY recovery bar below is `3*se_sigma`
    // with se_sigma read from the observed information at the optimum — so halving
    // the group count widens the bar by ~sqrt(2) *exactly* as it widens the actual
    // MLE error. The err/bar ratio is therefore group-count-invariant: a
    // systematically-wrong kernel still misses by >3 se at 200 groups just as at 400.
    // The match-or-beat-R arm is group-count-independent in character (both maximize
    // the same likelihood on the same data). 200 groups still mixes events/censoring
    // and recovers a group-level variance comfortably; this only removes per-row
    // quadrature-jet work (the dominant wall-clock cost), not discriminating power.
    const M_GROUPS: usize = 200;
    const N_PER: usize = 8;
    const N_TOTAL: usize = M_GROUPS * N_PER;
    const SIGMA_TRUE: f64 = 0.5;
    const BASELINE_SLOPE: f64 = 0.1; // H_0(t) = 0.1 * t  =>  h_0(t) = 0.1
    const TAU: f64 = 8.0; // administrative censoring horizon
    // Additive tolerance, in sigma, for the residual quadrature/optimizer
    // disagreement between gam and the R reference near their shared optimum.
    // The reference optimum's own remaining Newton step must also lie within it.
    const REFERENCE_AGREEMENT_TOLERANCE: f64 = 1e-3;

    let mut rng = SplitMix64::new(42);
    let mut events = Vec::with_capacity(N_TOTAL);
    let mut cum_hazard = Vec::with_capacity(N_TOTAL); // M = H_0(t_obs)
    for _g in 0..M_GROUPS {
        let u = SIGMA_TRUE * rng.next_normal();
        let frail = u.exp();
        for _i in 0..N_PER {
            let e = rng.next_exp();
            let t_event = e / (BASELINE_SLOPE * frail);
            let (t_obs, event) = if t_event <= TAU {
                (t_event, 1.0)
            } else {
                (TAU, 0.0)
            };
            events.push(event);
            cum_hazard.push(BASELINE_SLOPE * t_obs);
        }
    }
    let n_events: usize = events.iter().filter(|&&e| e > 0.5).count();
    assert!(
        n_events > 0 && n_events < N_TOTAL,
        "synthetic data must mix events and censoring: events={n_events}/{N_TOTAL}"
    );

    // ---- gam side: MLE of the frailty scale via gam's own kernel + derivs ----
    // Damped Newton on log sigma using the analytic score / negative Hessian of
    // gam's marginal log-likelihood. We optimize over log sigma (the natural,
    // positivity-respecting parameter the jet differentiates).
    let quadctx = QuadratureContext::new();
    let mut log_sigma = 0.0_f64; // start at sigma = 1.0, away from the truth (0.5)
    let mut newton_converged = false;
    for _iter in 0..100 {
        let sigma = log_sigma.exp();
        let (loglik, score, neg_hess) =
            gam_logsigma_jet(&quadctx, &cum_hazard, &events, BASELINE_SLOPE, sigma);
        // Newton step on log sigma: step = score / neg_hessian (neg_hessian is the
        // observed information of -loglik wrt log sigma, i.e. -d^2 loglik/dlogsig^2).
        // Guard against a non-positive curvature with a gradient-ascent fallback.
        let step = if neg_hess > 1e-12 {
            score / neg_hess
        } else {
            0.1 * score
        };
        // Damp to keep the iterate in a sane region and guarantee ascent.
        let mut damping = 1.0_f64;
        let mut next_log_sigma = log_sigma + damping * step;
        for _backtrack in 0..40 {
            next_log_sigma = log_sigma + damping * step;
            let cand_sigma = next_log_sigma.exp();
            let (cand_ll, _, _) =
                gam_logsigma_jet(&quadctx, &cum_hazard, &events, BASELINE_SLOPE, cand_sigma);
            if cand_ll >= loglik {
                break;
            }
            damping *= 0.5;
        }
        let converged = (next_log_sigma - log_sigma).abs() < 1e-10;
        log_sigma = next_log_sigma;
        if converged {
            newton_converged = true;
            break;
        }
    }
    assert!(
        newton_converged,
        "gam's damped Newton on log sigma did not converge in 100 iterations \
         (last log sigma {log_sigma:.6e})"
    );
    let sigma_hat_gam = log_sigma.exp();
    // Observed-information standard error of the frailty-scale MLE, from gam's own
    // Hessian at the optimum. Var(log sigma_hat) ~ 1 / I(log sigma); by the delta
    // method se(sigma_hat) = sigma_hat * se(log sigma_hat).
    let (_, score_at_opt, neg_hess_at_opt) = gam_logsigma_jet(
        &quadctx,
        &cum_hazard,
        &events,
        BASELINE_SLOPE,
        sigma_hat_gam,
    );
    assert!(
        neg_hess_at_opt > 0.0,
        "frailty-scale log-likelihood must be concave at the MLE (observed info \
         {neg_hess_at_opt:.3e})"
    );
    // Stationarity certificate for gam's optimum, the same one the R reference
    // must pass below: the Newton step still available from sigma_hat_gam,
    // expressed in sigma, lies within the reference agreement tolerance.
    let gam_newton_displacement = sigma_hat_gam * (score_at_opt / neg_hess_at_opt).abs();
    assert!(
        gam_newton_displacement <= REFERENCE_AGREEMENT_TOLERANCE,
        "gam's frailty-scale optimum is not stationary: score={score_at_opt:.3e} \
         information={neg_hess_at_opt:.3e} Newton displacement in sigma \
         {gam_newton_displacement:.3e} > {REFERENCE_AGREEMENT_TOLERANCE:.0e} \
         (sigma_hat_gam={sigma_hat_gam:.6})"
    );
    let se_log_sigma = (1.0 / neg_hess_at_opt).sqrt();
    let se_sigma = sigma_hat_gam * se_log_sigma;
    let error = (sigma_hat_gam - SIGMA_TRUE).abs();
    assert!(
        error <= 3.0 * se_sigma,
        "sigma_hat={sigma_hat_gam:.6} against {SIGMA_TRUE}: error {error:.3e}, standard error {se_sigma:.3e}"
    );

    // The kernel's closed form against the same likelihood by the trapezoid rule,
    // which converges geometrically for these smooth, rapidly decaying integrands.
    let direct = |sigma: f64| -> f64 {
        const STEP: f64 = 1.0 / 32.0;
        cum_hazard
            .iter()
            .zip(&events)
            .map(|(&mass, &event)| {
                let integral: f64 = (-320..=320)
                    .map(|node| {
                        let z = node as f64 * STEP;
                        let u = sigma * z;
                        let hazard = if event > 0.5 {
                            BASELINE_SLOPE * u.exp()
                        } else {
                            1.0
                        };
                        hazard * (-mass * u.exp() - 0.5 * z * z).exp()
                    })
                    .sum();
                (integral * STEP / std::f64::consts::TAU.sqrt()).ln()
            })
            .sum()
    };
    for sigma in [0.1, sigma_hat_gam, 1.0] {
        let (loglik, score, _) =
            gam_logsigma_jet(&quadctx, &cum_hazard, &events, BASELINE_SLOPE, sigma);
        let reference = direct(sigma);
        assert!(
            (loglik - reference).abs() <= 1e-8 * reference.abs(),
            "log-likelihood at sigma={sigma}: {loglik} against {reference}"
        );
        let h = 1e-4_f64;
        let slope = (direct(sigma * h.exp()) - direct(sigma * (-h).exp())) / (2.0 * h);
        assert!(
            (score - slope).abs() <= 1e-4 * (1.0 + slope.abs()),
            "score at sigma={sigma}: {score} against {slope}"
        );
    }
}
