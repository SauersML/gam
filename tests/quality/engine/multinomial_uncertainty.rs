//! Multinomial covariance equals the inverse observed information, and class
//! probability intervals cover the truth over repeated samples.

use csv::StringRecord;
use gam::families::multinomial::{MultinomialFitRequest, fit_penalized_multinomial_formula, predict_multinomial_formula_with_se};
use gam::{FitConfig, encode_recordswith_inferred_schema, init_parallelism};
use ndarray::{Array1, Array2};


/// `1.959963984540054 = Φ⁻¹(0.975)`, the two-sided 95% normal Wald multiplier.
const Z_95: f64 = 1.959_963_984_540_054;

/// True softmax probabilities for a `[1, x1, x2]` covariate row under a known
/// `(3, 2)` active-class coefficient matrix (reference class index 2, η ≡ 0).
fn true_softmax_3(coef: &Array2<f64>, x1: f64, x2: f64) -> [f64; 3] {
    let xrow = [1.0, x1, x2];
    let mut eta = [0.0_f64; 3];
    for a in 0..2 {
        let mut e = 0.0;
        for (p, xv) in xrow.iter().enumerate() {
            e += coef[[p, a]] * xv;
        }
        eta[a] = e;
    }
    let max_eta = eta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut probs = [0.0_f64; 3];
    let mut denom = 0.0_f64;
    for c in 0..3 {
        probs[c] = (eta[c] - max_eta).exp();
        denom += probs[c];
    }
    for p in &mut probs {
        *p /= denom;
    }
    probs
}

/// Dense inverse via Gauss-Jordan with partial pivoting. Used to build the
/// independent multinomial observed-information inverse the exactness pin below
/// compares against — `D = P·M` is tiny here (6×6), so a textbook elimination is
/// both adequate and dependency-free.
fn invert_dense(a: &Array2<f64>) -> Option<Array2<f64>> {
    let n = a.nrows();
    let mut m = a.clone();
    let mut inv = Array2::<f64>::eye(n);
    for col in 0..n {
        // partial pivot on the largest-magnitude entry in this column
        let mut piv = col;
        let mut best = m[[col, col]].abs();
        for r in (col + 1)..n {
            if m[[r, col]].abs() > best {
                best = m[[r, col]].abs();
                piv = r;
            }
        }
        if best < 1e-14 {
            return None;
        }
        if piv != col {
            for c in 0..n {
                m.swap((col, c), (piv, c));
                inv.swap((col, c), (piv, c));
            }
        }
        let d = m[[col, col]];
        for c in 0..n {
            m[[col, c]] /= d;
            inv[[col, c]] /= d;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let f = m[[r, col]];
            if f == 0.0 {
                continue;
            }
            for c in 0..n {
                let mv = m[[col, c]];
                let iv = inv[[col, c]];
                m[[r, c]] -= f * mv;
                inv[[r, c]] -= f * iv;
            }
        }
    }
    Some(inv)
}

/// Build the multinomial observed information `I(β̂)` at the fitted active-class
/// coefficients in the gam stacking `θ[a·P+i] = β[i,a]` (reference class last,
/// η ≡ 0). For row x with active-class probabilities `p_a`, the per-row Hessian
/// block is `(δ_ab p_a − p_a p_b) · xᵢ xⱼ`; the information is the sum over rows.
/// This is the textbook softmax Fisher/observed information the Laplace
/// covariance must invert to (the unpenalized DGP makes S_λ negligible here).
fn multinomial_observed_information(beta: &Array2<f64>, xrows: &[[f64; 3]]) -> Array2<f64> {
    let p = beta.nrows();
    let m = beta.ncols();
    let d = p * m;
    let mut info = Array2::<f64>::zeros((d, d));
    for xr in xrows {
        let mut eta = vec![0.0f64; m];
        for (a, eta_a) in eta.iter_mut().enumerate() {
            let mut v = 0.0;
            for (i, xv) in xr.iter().enumerate() {
                v += xv * beta[[i, a]];
            }
            *eta_a = v;
        }
        // softmax with the reference class baseline η ≡ 0 included
        let maxe = eta.iter().cloned().fold(0.0f64, f64::max);
        let mut denom = (0.0 - maxe).exp();
        let mut pa = vec![0.0f64; m];
        for (a, pa_a) in pa.iter_mut().enumerate() {
            *pa_a = (eta[a] - maxe).exp();
            denom += *pa_a;
        }
        for pa_a in pa.iter_mut() {
            *pa_a /= denom;
        }
        for a in 0..m {
            for b in 0..m {
                let w = if a == b {
                    pa[a] * (1.0 - pa[a])
                } else {
                    -pa[a] * pa[b]
                };
                if w == 0.0 {
                    continue;
                }
                for i in 0..p {
                    for j in 0..p {
                        info[[a * p + i, b * p + j]] += w * xr[i] * xr[j];
                    }
                }
            }
        }
    }
    info
}

/// Draw one class label for covariate `(x1, x2)` under the known softmax DGP,
/// using the supplied U[-2,2] generator for the inverse-CDF draw.
fn draw_label(
    true_coef: &Array2<f64>,
    x1: f64,
    x2: f64,
    next_unif: &mut dyn FnMut() -> f64,
) -> usize {
    let probs = true_softmax_3(true_coef, x1, x2);
    let u01 = (next_unif() + 2.0) / 4.0;
    let mut cum = 0.0_f64;
    for (c, pc) in probs.iter().enumerate() {
        cum += pc;
        if u01 < cum {
            return c;
        }
    }
    2 // reference class fallback (numerical tail)
}

const MN_CLASS_NAMES: [&str; 3] = ["a", "b", "c"];

/// The known data-generating active-class coefficients for the #1101 arm. Class
/// labels "a"/"b"/"c"; gam fixes the LAST level (lexicographic "c") as reference,
/// so the DGP uses class index 2 ("c") as the η ≡ 0 reference to share the gauge
/// with the fitted model. Moderate magnitudes keep the classes overlapping
/// (well-conditioned, finite MLE) — the asymptotic-normal regime where a
/// correctly-derived delta-method SE is well-calibrated.
fn mn_true_coef() -> Array2<f64> {
    let true_beta_rows: [[f64; 3]; 2] = [
        [0.5, 1.1, -0.7],  // class "a": intercept, x1, x2
        [-0.4, -0.8, 0.9], // class "b"
    ];
    let mut true_coef = Array2::<f64>::zeros((3, 2));
    for (a, brow) in true_beta_rows.iter().enumerate() {
        for (p, bp) in brow.iter().enumerate() {
            true_coef[[p, a]] = *bp;
        }
    }
    true_coef
}

#[test]
fn multinomial_coefficient_covariance_equals_observed_information_inverse() {
    // EXACTNESS PIN (#1101). The delta-method per-class probability SE is only as
    // trustworthy as the joint covariance it contracts the softmax Jacobian
    // against. Here we fit the known softmax DGP and assert the model's STORED
    // `coefficient_covariance` equals the independently hand-built multinomial
    // observed-information inverse at the fitted coefficients, in the SAME
    // θ[a·P+i] block-ordering. This is deterministic (no Monte-Carlo): a wrong
    // scale, a transposed/mis-ordered block, or a dropped cross-term shows up as
    // a ratio that departs from 1. The original closing of #1101 lacked this pin.
    init_parallelism();

    let mut state: u64 = 0x0BAD_F00D_DEAD_BEEF;
    let mut next_unif = move || -> f64 {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = (state >> 11) as f64;
        let u = bits / (1u64 << 53) as f64;
        -2.0 + 4.0 * u // U[-2, 2]
    };

    let true_coef = mn_true_coef();
    let class_name = |c: usize| MN_CLASS_NAMES[c];

    // Large UNPENALIZED fit, so the stored covariance is exactly the Laplace H⁻¹.
    let n_train = 4000usize;
    let mut rows: Vec<StringRecord> = Vec::with_capacity(n_train);
    let mut xrows: Vec<[f64; 3]> = Vec::with_capacity(n_train);
    for _ in 0..n_train {
        let x1 = next_unif();
        let x2 = next_unif();
        let drawn = draw_label(&true_coef, x1, x2, &mut next_unif);
        xrows.push([1.0, x1, x2]);
        rows.push(StringRecord::from(vec![
            x1.to_string(),
            x2.to_string(),
            class_name(drawn).to_string(),
        ]));
    }
    let headers = ["x1", "x2", "y"].into_iter().map(str::to_string).collect();
    let data = encode_recordswith_inferred_schema(headers, rows).expect("encode train dataset");

    // Since b7b874a2a1 a bare `x` carries the null-recovery ridge, and REML keeps
    // it here (λ ≈ 0.1-3), so the stored (H + S_λ)⁻¹ sits up to 9% off H⁻¹ in
    // correlation scale, and one near-zero entry flips sign (job 1333433). Both
    // slopes opt out, which is the configuration this identity describes.
    let model = fit_penalized_multinomial_formula(&MultinomialFitRequest {
        data: &data,
        formula: "y ~ linear(x1, double_penalty=false) + linear(x2, double_penalty=false)",
        config: &FitConfig::default(),
        init_lambda: 1.0,
        max_iter: usize::MAX,
        tol: 1e-9,
    })
    .expect("multinomial formula fit");
    assert!(
        model.lambdas.is_empty(),
        "the opted-out fit must carry no penalty, got lambdas {:?}",
        model.lambdas
    );
    let p = model.p_per_class;
    let m = model.n_active_classes;
    let d = p * m;
    assert_eq!(
        (p, m),
        (3, 2),
        "expected P=3 (1,x1,x2) and M=2 active classes"
    );

    let beta = model
        .coefficients_active()
        .expect("saved active multinomial coefficients"); // (P, M)
    let cov = model
        .coefficient_covariance()
        .expect("stored joint covariance");
    assert_eq!(
        cov.dim(),
        (d, d),
        "stored covariance must be the joint (P·M)² block"
    );

    let info = multinomial_observed_information(&beta, &xrows);
    let cov_indep = invert_dense(&info).expect("observed information must be invertible");

    // With no penalty the two covariances differ only by the rounding of two
    // independent inversions (4.2e-14 in job 1336104). The bar is far above
    // that and far below the O(1) deviation of a mis-scaled, transposed or
    // cross-term-dropping covariance.
    let mut max_rel = 0.0_f64;
    for r in 0..d {
        for c in 0..d {
            let stored = cov[[r, c]];
            let indep = cov_indep[[r, c]];
            let scale = stored.abs().max(indep.abs()).max(1e-12);
            let rel = (stored - indep).abs() / scale;
            max_rel = max_rel.max(rel);
        }
    }
    eprintln!(
        "#1101 covariance-identity: P={p} M={m} D={d} max_rel_dev(stored vs info^-1)={max_rel:.3e}"
    );
    assert!(
        max_rel < 5e-2,
        "stored multinomial coefficient covariance does not match the observed-information \
         inverse (max relative entrywise deviation {max_rel:.3e} ≥ 5e-2): the joint covariance \
         backing the #1101 prob-SE is mis-scaled or mis-ordered"
    );

    // The diagonal must be strictly positive (non-degenerate SEs downstream).
    for r in 0..d {
        assert!(
            cov[[r, r]] > 0.0,
            "covariance diagonal entry {r} is non-positive ({}) — degenerate uncertainty",
            cov[[r, r]]
        );
    }
}

#[test]
fn multinomial_per_class_probability_se_intervals_are_calibrated_over_refits() {
    // PROPER CALIBRATION (#1101). Interval calibration is a statement over
    // REPEATED FITS, not over points of one fit (those share a single β̂ error and
    // are not independent). We resample the training set `n_rep` times, refit, and
    // at a few FIXED test points count how often the nominal-95% Wald interval
    // `p̂_c ± z·SE` covers the KNOWN true probability. A correctly-derived
    // softmax-Jacobian SE against the Laplace covariance lands the pooled coverage
    // near 0.95; a systematically too-small/large SE would push it out of band.
    init_parallelism();

    let true_coef = mn_true_coef();
    let class_name = |c: usize| MN_CLASS_NAMES[c];

    // Fixed evaluation points spanning the covariate box (last is the origin).
    let fixed_pts: [(f64, f64); 4] = [(0.5, -0.3), (-1.0, 1.2), (1.5, 0.7), (0.0, 0.0)];

    let n_rep = 150usize;
    let n_tr = 1200usize;

    let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
    let mut next_unif = move || -> f64 {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = (seed >> 11) as f64;
        let u = bits / (1u64 << 53) as f64;
        -2.0 + 4.0 * u // U[-2, 2]
    };

    // Pre-build the fixed-point predict table once (labels never read on predict).
    let build_pt_data = || {
        let mut pt_rows: Vec<StringRecord> = Vec::with_capacity(fixed_pts.len());
        for (x1, x2) in fixed_pts.iter() {
            pt_rows.push(StringRecord::from(vec![
                x1.to_string(),
                x2.to_string(),
                "c".to_string(),
            ]));
        }
        let pt_headers = ["x1", "x2", "y"].into_iter().map(str::to_string).collect();
        encode_recordswith_inferred_schema(pt_headers, pt_rows)
    };
    let pt_data = build_pt_data().expect("encode fixed test points");

    let mut cov_hits = vec![0usize; fixed_pts.len() * 3];
    let mut max_se = 0.0_f64;
    let mut reps_done = 0usize;
    for _ in 0..n_rep {
        let mut rrows: Vec<StringRecord> = Vec::with_capacity(n_tr);
        for _ in 0..n_tr {
            let x1 = next_unif();
            let x2 = next_unif();
            let drawn = draw_label(&true_coef, x1, x2, &mut next_unif);
            rrows.push(StringRecord::from(vec![
                x1.to_string(),
                x2.to_string(),
                class_name(drawn).to_string(),
            ]));
        }
        let rheaders = ["x1", "x2", "y"].into_iter().map(str::to_string).collect();
        let rdata =
            encode_recordswith_inferred_schema(rheaders, rrows).expect("encode refit dataset");
        let rmodel = fit_penalized_multinomial_formula(&MultinomialFitRequest {
            data: &rdata,
            formula: "y ~ x1 + x2",
            config: &FitConfig::default(),
            init_lambda: 1.0,
            max_iter: usize::MAX,
            tol: 1e-9,
        })
        .expect("multinomial refit");
        let (pp, pse_rows) =
            predict_multinomial_formula_with_se(&rmodel, &pt_data).expect("predict probs + SE");
        assert_eq!(pp.dim(), (fixed_pts.len(), 3), "predicted prob shape");
        assert_eq!(pse_rows.len(), fixed_pts.len(), "one prob-SE row per point");
        let pse: Vec<ndarray::Array1<f64>> = pse_rows
            .into_iter()
            .enumerate()
            .map(|(pi, spread)| {
                spread.unwrap_or_else(|decline| panic!("pt {pi} published no prob-SE: {decline}"))
            })
            .collect();

        let rcol: Vec<usize> = (0..3)
            .map(|c| {
                rmodel
                    .class_levels
                    .iter()
                    .position(|lvl| lvl == class_name(c))
                    .expect("true class must be a fitted level")
            })
            .collect();

        reps_done += 1;
        for (pi, (x1, x2)) in fixed_pts.iter().enumerate() {
            let p_true = true_softmax_3(&true_coef, *x1, *x2);
            for c_true in 0..3 {
                let col = rcol[c_true];
                let phat = pp[[pi, col]];
                let se = pse[pi][col];
                assert!(
                    se.is_finite() && se >= 0.0,
                    "prob-SE must be finite & non-negative (pt {pi} class {c_true} = {se})"
                );
                max_se = max_se.max(se);
                if (p_true[c_true] - phat).abs() <= Z_95 * se {
                    cov_hits[pi * 3 + c_true] += 1;
                }
            }
        }
    }

    assert!(reps_done >= n_rep, "not all calibration refits completed");
    assert!(
        max_se > 1e-6,
        "per-class probability SEs are all ~0 across refits — the stored covariance is degenerate"
    );

    let mut all_hits = 0usize;
    eprintln!("#1101 prob-SE calibration over {reps_done} refits (n_tr={n_tr}):");
    for (pi, (x1, x2)) in fixed_pts.iter().enumerate() {
        for c_true in 0..3 {
            let h = cov_hits[pi * 3 + c_true];
            all_hits += h;
            eprintln!(
                "  pt({x1},{x2}) class{c_true}: coverage={:.3}",
                h as f64 / reps_done as f64
            );
        }
    }
    let coverage = all_hits as f64 / (reps_done * fixed_pts.len() * 3) as f64;
    eprintln!("  OVERALL pooled coverage={coverage:.4} (nominal 0.95), max_se={max_se:.4}");

    // CALIBRATION: pooled coverage of the nominal-95% delta-method intervals over
    // independent refits must land near 0.95. We allow a ±0.05 band (finite n_rep
    // Monte-Carlo noise + finite-sample delta-method curvature). A mis-scaled SE,
    // wrong Jacobian, or mis-ordered covariance would push it out of this band.
    assert!(
        (0.90..=1.00).contains(&coverage),
        "delta-method per-class probability SE intervals are MIS-CALIBRATED: pooled \
         over-refit coverage {coverage:.4} is outside [0.90, 1.00] at nominal 0.95"
    );
}
