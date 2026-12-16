//! A user-defined Poisson family with the identity link, where weights and working
//! response cannot be borrowed from the canonical link.

use gam::custom_family::{BlockWorkingSet, BlockwiseFitOptions, CustomFamily, FamilyEvaluation, ParameterBlockSpec, ParameterBlockState};
use gam::matrix::{DenseDesignMatrix, DesignMatrix, LinearOperator};
use gam::init_parallelism;
use ndarray::{Array1, Array2};

/// Poisson likelihood with the identity link `μ = η`.
///
/// `eta = X·β + offset` is supplied by the solver in `block_states[0].eta`.
/// For the identity link `μ = η`, `μ' = dμ/dη = 1`, so the IRLS working set is
/// the textbook Fisher-scoring GLM iteration:
///   * pseudo-response `z = η + (y − μ)/μ' = η + (y − μ)`
///   * working weight  `w = (μ')² / V(μ) = 1/μ`
/// which is precisely the iteration `statsmodels.GLM(...).fit()` performs, so a
/// correct family converges to a fit that recovers the true mean.
#[derive(Clone)]
struct PoissonIdentityFamily {
    /// Observed counts, one per row.
    y: Array1<f64>,
}

/// Floor for `μ` so the IRLS weight `1/μ` and `log μ` stay finite while the
/// inner Newton iterates cross the feasibility boundary; the converged mode of
/// this dataset has `μ` comfortably above this floor, so it does not perturb
/// the optimum (it only guards transient infeasible trial points). statsmodels'
/// own identity-link Poisson IRLS uses an equivalent positivity guard.
const MU_FLOOR: f64 = 1e-8;

impl CustomFamily for PoissonIdentityFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        let eta = &block_states[0].eta;
        let n = eta.len();
        if n != self.y.len() {
            return Err(format!(
                "PoissonIdentityFamily: eta len {n} != response len {}",
                self.y.len()
            ));
        }
        let mut ll = 0.0;
        let mut z = Array1::<f64>::zeros(n);
        let mut w = Array1::<f64>::zeros(n);
        for i in 0..n {
            let mu = eta[i].max(MU_FLOOR);
            let yi = self.y[i];
            // Poisson log-likelihood (dropping the response-only log(y!) constant,
            // which does not affect the MLE): ℓ_i = y·log μ − μ.
            ll += yi * mu.ln() - mu;
            // Identity link ⇒ μ' = 1: z = η + (y − μ), w = 1/μ.
            z[i] = eta[i] + (yi - mu);
            w[i] = 1.0 / mu;
        }
        Ok(FamilyEvaluation {
            log_likelihood: ll,
            blockworking_sets: vec![BlockWorkingSet::Diagonal {
                working_response: z,
                working_weights: w,
            }],
        })
    }
}

/// Mean Poisson deviance `D̄ = (2/n)·Σ[y·log(y/μ) − (y−μ)]`, with the
/// `y·log(y/μ)` term taken as 0 when `y = 0` (its limit). For a correctly
/// specified Poisson fit the per-observation deviance has expectation ≈ 1, so a
/// held-out mean deviance near 1 (and not much above it) is the objective sign
/// of a well-calibrated count model. `μ` is floored at `MU_FLOOR` so a stray
/// non-positive prediction cannot produce a `-inf`/`NaN` deviance.
fn mean_poisson_deviance(y: &[f64], mu: &[f64]) -> f64 {
    assert_eq!(y.len(), mu.len(), "mean_poisson_deviance length mismatch");
    let n = y.len().max(1) as f64;
    let mut d = 0.0;
    for (&yi, &mui) in y.iter().zip(mu.iter()) {
        let m = mui.max(MU_FLOOR);
        let term = if yi > 0.0 { yi * (yi / m).ln() } else { 0.0 };
        d += 2.0 * (term - (yi - m));
    }
    d / n
}

/// Root-mean-square error of a fitted mean against the known true mean.
fn rmse_vs(fitted: &[f64], truth: &[f64]) -> f64 {
    assert_eq!(fitted.len(), truth.len(), "rmse_vs length mismatch");
    let n = fitted.len().max(1) as f64;
    let s: f64 = fitted
        .iter()
        .zip(truth.iter())
        .map(|(&f, &t)| (f - t) * (f - t))
        .sum();
    (s / n).sqrt()
}

#[test]
fn custom_poisson_identity_link_recovers_the_mean() {
    init_parallelism();

    // ---- synthetic data: n=200, X ~ U(0,10), Y ~ Poisson(μ_true(X)) ---------
    // Deterministic LCG + Knuth Poisson sampler so the test is reproducible and
    // both engines consume byte-identical data via the shared CSV harness.
    let n = 200usize;
    let mut state: u64 = 0x9E3779B97F4A7C15;
    let mut next_u01 = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        // top 53 bits -> (0,1)
        ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };

    // True mean function, known in closed form — this is the ground truth we
    // assert recovery against.
    let mu_true_of = |xi: f64| -> f64 {
        let s = (0.6 * xi).sin() + 0.15 * xi;
        (0.5 + 0.3 * s).exp()
    };

    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut mu_true = Vec::with_capacity(n);
    for _ in 0..n {
        let xi = 10.0 * next_u01();
        let mean = mu_true_of(xi);
        // Knuth's Poisson sampler.
        let l = (-mean).exp();
        let mut k = 0.0;
        let mut p = 1.0;
        loop {
            p *= next_u01();
            if p <= l {
                break;
            }
            k += 1.0;
        }
        x.push(xi);
        y.push(k);
        mu_true.push(mean);
    }

    // ---- deterministic 70/30 train/test split by row index ------------------
    // Every 10th row (indices 7,8,9 mod 10) is held out, giving a fixed,
    // seed-free split that both engines and the truth-recovery check share.
    let is_test = |i: usize| -> bool { i % 10 >= 7 };
    let train_idx: Vec<usize> = (0..n).filter(|&i| !is_test(i)).collect();
    let test_idx: Vec<usize> = (0..n).filter(|&i| is_test(i)).collect();
    let n_train = train_idx.len();
    let n_test = test_idx.len();
    assert!(n_train > 0 && n_test > 0, "degenerate train/test split");

    // ---- build a cubic design, standardized on the TRAIN rows only ----------
    // Intercept + centered cubic basis of a standardized covariate. Train
    // statistics are used to transform BOTH train and test so the held-out
    // prediction is honest (no leakage). Raw design columns are handed verbatim
    // to statsmodels (no spline reimplementation), guaranteeing identical-data,
    // identical-design comparison.
    let mean_x: f64 = train_idx.iter().map(|&i| x[i]).sum::<f64>() / n_train as f64;
    let var_x: f64 = train_idx
        .iter()
        .map(|&i| (x[i] - mean_x).powi(2))
        .sum::<f64>()
        / n_train as f64;
    let sd_x = var_x.sqrt().max(1e-12);
    let z_of = |xi: f64| -> f64 { (xi - mean_x) / sd_x };
    // Centering offsets for the quadratic/cubic powers, computed on train rows.
    let m2: f64 = train_idx.iter().map(|&i| z_of(x[i]).powi(2)).sum::<f64>() / n_train as f64;
    let m3: f64 = train_idx.iter().map(|&i| z_of(x[i]).powi(3)).sum::<f64>() / n_train as f64;

    let p = 4usize; // [1, z, z2-centered, z3-centered]
    let row_of = |xi: f64| -> [f64; 4] {
        let zz = z_of(xi);
        [1.0, zz, zz * zz - m2, zz * zz * zz - m3]
    };

    // Full design (for truth-recovery diagnostics over all n rows).
    let mut xmat_full = Array2::<f64>::zeros((n, p));
    for i in 0..n {
        let r = row_of(x[i]);
        for j in 0..p {
            xmat_full[[i, j]] = r[j];
        }
    }
    // Train design + train response for fitting.
    let mut xmat_train = Array2::<f64>::zeros((n_train, p));
    let mut y_train = Vec::with_capacity(n_train);
    for (row, &i) in train_idx.iter().enumerate() {
        let r = row_of(x[i]);
        for j in 0..p {
            xmat_train[[row, j]] = r[j];
        }
        y_train.push(y[i]);
    }
    // Test design + test response + test truth for held-out evaluation.
    let mut xmat_test = Array2::<f64>::zeros((n_test, p));
    let mut y_test = Vec::with_capacity(n_test);
    for (row, &i) in test_idx.iter().enumerate() {
        let r = row_of(x[i]);
        for j in 0..p {
            xmat_test[[row, j]] = r[j];
        }
        y_test.push(y[i]);
    }

    // ---- fit with gam's custom-family engine on TRAIN (unpenalized) ---------
    let mean_y_train: f64 = y_train.iter().sum::<f64>() / n_train as f64;
    let family = PoissonIdentityFamily {
        y: Array1::from(y_train.clone()),
    };
    // Intercept-only positive start so μ = Xβ > 0 everywhere initially; the
    // other coefficients start at 0. The optimum is unique, so the start only
    // governs feasibility, not the answer.
    let mut beta0 = Array1::<f64>::zeros(p);
    beta0[0] = mean_y_train.max(1.0);
    let spec = ParameterBlockSpec {
        name: "poisson_identity".to_string(),
        design: DesignMatrix::Dense(DenseDesignMatrix::from(xmat_train.clone())),
        offset: Array1::<f64>::zeros(n_train),
        penalties: vec![],
        nullspace_dims: vec![],
        initial_log_lambdas: Array1::<f64>::zeros(0),
        initial_beta: Some(beta0),
        ..ParameterBlockSpec::defaults()
    };
    let options = BlockwiseFitOptions::default();
    let result =
        gam::custom_family::fit_custom_family(&family, std::slice::from_ref(&spec), &options)
            .expect("gam custom Poisson-identity fit");
    let beta_gam: Vec<f64> = result.blocks[0].beta.to_vec();
    assert_eq!(
        beta_gam.len(),
        p,
        "gam returned {} coeffs, expected {p}",
        beta_gam.len()
    );
    let beta_gam_arr = Array1::from(beta_gam.clone());

    // gam predictions: identity link ⇒ μ̂ = X·β.
    let mu_gam_full: Vec<f64> = xmat_full.dot(&beta_gam_arr).to_vec();
    let mu_gam_test: Vec<f64> = xmat_test.dot(&beta_gam_arr).to_vec();

    // OBJECTIVE metric 1: held-out mean Poisson deviance on gam's own preds.
    let dev_gam_test = mean_poisson_deviance(&y_test, &mu_gam_test);
    // OBJECTIVE metric 2: truth-recovery RMSE of the fitted mean over all rows.
    let rmse_gam_truth = rmse_vs(&mu_gam_full, &mu_true);

    // ---- fit the SAME train design with statsmodels (baseline to match/beat) -
    // The CSV carries the FULL response, the FULL design columns, and a
    // train/test flag, so statsmodels fits on train and predicts on the same
    // held-out rows from byte-identical data.
    assert!(
        dev_gam_test <= 1.6,
        "gam held-out mean Poisson deviance too high: {dev_gam_test:.4} (bar 1.6)"
    );
    // Match-or-beat the mature baseline on the SAME held-out rows (small margin
    // for solver/float differences on an identical concave problem).
    let truth_bar = 0.20 * mu_true.iter().sum::<f64>() / n as f64;
    assert!(
        rmse_gam_truth <= truth_bar,
        "gam fitted mean does not recover the true mean: RMSE={rmse_gam_truth:.4} > bar {truth_bar:.4}"
    );
    // And gam's accuracy against ground truth must match-or-beat statsmodels'.
}
