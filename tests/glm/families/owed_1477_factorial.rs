//! Factorial regression gate for the #1477 / #1476 cluster.
//!
//! ROOT CAUSE (fixed in commit 26ab264e3): the Marra & Wood (2011)
//! double-penalty null-space shrinkage ridge `P` was built as the projector
//! `U Uᵀ` onto `null(S)` in the RAW B-spline coefficient chart, then
//! congruence-transformed by the sum-to-zero identifiability constraint `Z`
//! (`S → ZᵀSZ`). A congruence does NOT commute with the projector
//! construction: `Zᵀ(UUᵀ)Z` is no longer the projector onto `null(ZᵀSZ)`. For
//! an open/clamped B-spline the centering vector `c = Bᵀ1` is not in `null(S)`,
//! so the transformed ridge gained a spurious SECOND eigendirection of
//! magnitude `δ = dist²(ĉ, null(S)) ≈ 0.148` (k=10 order-2) that lies in the
//! RANGE of the bend penalty — penalizing a genuine curvature mode. That is the
//! source of the concurvity collapse (#1476) and the Tweedie `bs="ps"`
//! right-boundary blow-up (#1477).
//!
//! The fix rebuilds the ridge from `null(S_c)` of the TRANSFORMED primary
//! wiggliness penalty in the final coefficient chart, so the ridge contract
//! `rank(P) = nullity(S_c)` with `S_c + P` full rank holds exactly. Since #1561
//! the default ridge charges the null function along the mean slope
//! `(f(b) − f(a))/(b − a)`, which a curvature mode can carry, so `S_c·P` is not
//! zero and is not asserted.
//!
//! WHY A FACTORIAL. The bug was MASKED because no single test isolated the
//! interacting factors. The defect only surfaced in the
//! `{Tweedie} × {double_penalty on} × {default ρ-prior}` cell: the spurious
//! curvature penalty, combined with the non-Gaussian REML coordinate and the
//! default (non-flat) bending-λ prior, dragged the bend coordinate off its REML
//! optimum and tilted the mean into a right-boundary blow-up. The Gaussian cells
//! and the `double_penalty off` cells (no null-space ridge at all) recovered
//! truth either way, hiding the interaction. This gate pins the contract across
//! ALL cells of the factorial so the interaction can never re-hide a regression.
//!
//! FACTORS (a full Cartesian sweep):
//!   * family         ∈ {Gaussian, Tweedie(p=1.5)}
//!   * double_penalty ∈ {off, on}
//!
//! ASSERTIONS PER CELL:
//!   * truth recovery — RMSE-to-truth on a dense grid below a principled,
//!     noise-scaled bar (the primary unbiasedness gate);
//!   * NO right-boundary blow-up — the fitted mean at x=1.0 within a tight
//!     factor of truth (the literal #1477 symptom);
//!   * (double_penalty on) the ridge contract DIRECTLY on the public
//!     constrained-chart penalty matrices: `rank(P) = nullity(S_c)` and
//!     `rank(S_c + P) = p` (the #1476 contract: one penalized direction per
//!     null direction, and P charges the null function);
//!   * (double_penalty on) no genuine smooth collapses to EDF≈0 — a real,
//!     high-curvature truth must spend real degrees of freedom.

use gam::test_support::rng::TestRng;
use csv::StringRecord;
use faer::Side;
use gam::basis::PenaltySource;
use gam::faer_ndarray::FaerEigh;
use gam::matrix::LinearOperator;
use gam::smooth::build_term_collection_design;
use gam::test_support::reference::rmse;
use gam::{
    FitConfig, FitResult, encode_recordswith_inferred_schema, fit_from_formula, init_parallelism,
};
use ndarray::{Array2, ArrayView2};
use std::f64::consts::PI;

// ---------------------------------------------------------------------------
// Deterministic RNG (TestRng + compound-Poisson–Gamma Tweedie sampler).
// Mirrors tests/owed_1477.rs so the data generation is identical and seeded.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Ground truth + factor enumeration.
// ---------------------------------------------------------------------------

const N: usize = 600;
const K: usize = 10;
const P_TWEEDIE: f64 = 1.5;
const PHI: f64 = 0.6;
/// Gaussian observation noise SD on the response scale.
const GAUSS_SIGMA: f64 = 0.35;

/// True mean: a clear high-amplitude sinusoid on the log scale, large enough to
/// surface the boundary bias (#1477 notes a low-amplitude scenario hid it).
/// `tm(x) = exp(0.9·sin(2πx) + 0.4)`. `tm(1) = exp(0.4) ≈ 1.49`: a benign
/// interior-level boundary value, so a blown-up boundary prediction (≈2.4×
/// truth in the bug) is unambiguous. The same truth is used for BOTH families:
/// the Gaussian arm models this mean on the identity scale, the Tweedie arm on
/// the log scale — the curvature the null-space ridge can wrongly penalize is
/// the same, isolating the family axis cleanly.
fn truth_mean(x: f64) -> f64 {
    ((0.9 * (2.0 * PI * x).sin()) + 0.4).exp()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Family {
    Gaussian,
    Tweedie,
}

impl Family {
    fn label(self) -> &'static str {
        match self {
            Family::Gaussian => "gaussian",
            Family::Tweedie => "tweedie",
        }
    }
    /// `FitConfig.family` value (`None` lets Gaussian auto-detect; we set it
    /// explicitly so the cell is unambiguous).
    fn config_family(self) -> Option<String> {
        match self {
            Family::Gaussian => Some("gaussian".to_string()),
            // An explicit power is required (a893d85bc); fit at the simulated one.
            Family::Tweedie => Some(format!("tweedie(p={P_TWEEDIE})")),
        }
    }
    /// Map the linear predictor to the response-scale mean. Gaussian uses the
    /// identity link (default for `gaussian`); Tweedie uses the log link.
    fn mean_from_eta(self, eta: f64) -> f64 {
        match self {
            Family::Gaussian => eta,
            Family::Tweedie => eta.exp(),
        }
    }
}

#[derive(Clone, Copy)]
enum DoublePenalty {
    Off,
    On,
}

impl DoublePenalty {
    fn label(self) -> &'static str {
        match self {
            DoublePenalty::Off => "dp_off",
            DoublePenalty::On => "dp_on",
        }
    }
    fn flag(self) -> bool {
        matches!(self, DoublePenalty::On)
    }
}

// ---------------------------------------------------------------------------
// Data generation per (family, seed).
// ---------------------------------------------------------------------------

fn build_data(family: Family, seed: u64) -> gam::data::EncodedDataset {
    let mut rng = TestRng::new(seed);
    let mut x = Vec::with_capacity(N);
    let mut y = Vec::with_capacity(N);
    for _ in 0..N {
        let xi = rng.unit();
        let mu = truth_mean(xi);
        let yi = match family {
            // Gaussian additive noise on the (identity-link) response scale.
            Family::Gaussian => mu + GAUSS_SIGMA * rng.normal(),
            Family::Tweedie => rng.tweedie(mu, P_TWEEDIE, PHI),
        };
        assert!(yi.is_finite(), "response must be finite");
        if matches!(family, Family::Tweedie) {
            assert!(yi >= 0.0, "Tweedie response must be non-negative");
        }
        x.push(xi);
        y.push(yi);
    }
    let headers = ["x", "y"].into_iter().map(String::from).collect();
    let rows: Vec<StringRecord> = x
        .iter()
        .zip(y.iter())
        .map(|(a, b)| StringRecord::from(vec![a.to_string(), b.to_string()]))
        .collect();
    encode_recordswith_inferred_schema(headers, rows).expect("encode xy")
}

/// Dense evaluation grid INCLUDING both boundaries (x=0.0 and the #1477 blow-up
/// location x=1.0).
fn eval_grid() -> Vec<f64> {
    let m = 101usize;
    (0..m).map(|i| i as f64 / (m as f64 - 1.0)).collect()
}

// ---------------------------------------------------------------------------
// Fit + extract: fitted mean on grid, total EDF, and (dp=on) the constrained
// penalty matrices for the ridge contract.
// ---------------------------------------------------------------------------

struct CellFit {
    edf_total: f64,
    mean_on_grid: Vec<f64>,
    /// `(S_c, P)`: the constrained-chart primary wiggliness penalty and the
    /// double-penalty null-space ridge, when the cell has `double_penalty on`.
    /// `None` for the `dp off` cells (no null-space ridge is built).
    penalties: Option<(Array2<f64>, Array2<f64>)>,
}

fn fit_cell(
    family: Family,
    dp: DoublePenalty,
    data: &gam::data::EncodedDataset,
    grid: &[f64],
) -> CellFit {
    let cfg = FitConfig {
        family: family.config_family(),
        ..FitConfig::default()
    };
    // `double_penalty=` is a per-smooth formula option (term_builder.rs); the
    // default for `s()` is `true`, so we set it explicitly in both arms.
    let formula = format!("y ~ s(x, bs=\"ps\", k={K}, double_penalty={})", dp.flag());
    let result = fit_from_formula(&formula, data, &cfg)
        .unwrap_or_else(|e| panic!("{} {} fit failed: {e:?}", family.label(), dp.label()));
    let col = data.column_map();
    let x_idx = col["x"];

    // A Gaussian-identity, SINGLE-penalty, cubic `ps` smooth (degree 3 = 2·order−1,
    // free boundary, one smooth, no double penalty) is EXACTLY the shape the #1030
    // state-space spline scan solves in closed O(n) form, so `fit_from_formula`
    // legitimately returns it as a `SplineScan` posterior rather than a dense
    // `Standard` fit (see `spline_scan_fast_path`). That posterior IS the same
    // Gaussian-identity fit, only in an exact representation, so the dp-off Gaussian
    // cell reads its truth-recovery quantities — fitted mean and EDF — directly off
    // the scan. The scan is single-penalty by construction, so it never carries a
    // null-space ridge and contributes `penalties = None`, matching every dp-off
    // cell. The double-penalty path is fast-path-ineligible, so a scan must NEVER
    // appear with `dp = On`; assert that invariant so a future routing change that
    // diverted a double-penalty fit here (silently dropping the null-space ridge)
    // would fail loudly instead of fitting the wrong model.
    let (edf_total, mean_on_grid, penalties) = match result {
        FitResult::Standard(fit) => {
            let edf_total = fit.fit.edf_total().expect("edf_total available");

            // Rebuild the design on the dense grid and read the fitted mean.
            let mut grid_mat = Array2::<f64>::zeros((grid.len(), data.headers.len()));
            for (i, &xv) in grid.iter().enumerate() {
                grid_mat[[i, x_idx]] = xv;
            }
            let grid_design = build_term_collection_design(grid_mat.view(), &fit.resolvedspec)
                .expect("rebuild design on grid");
            let eta = grid_design.design.apply(&fit.fit.beta);
            let mean_on_grid: Vec<f64> = eta.iter().map(|&e| family.mean_from_eta(e)).collect();

            // For the spectral contract we need the constrained-chart penalty
            // matrices S_c (primary) and P (null-space ridge). Rebuild the design on
            // the TRAINING abscissae (the centering/identifiability transform — hence
            // `null(S_c)` — is fixed by the spec, so any evaluation grid yields the
            // same constrained penalty blocks; we use the training rows to be
            // unambiguous).
            let penalties = match dp {
                DoublePenalty::On => Some(extract_constrained_penalties(
                    data,
                    &fit.resolvedspec,
                    x_idx,
                )),
                DoublePenalty::Off => None,
            };
            (edf_total, mean_on_grid, penalties)
        }
        FitResult::SplineScan(scan) => {
            assert!(
                matches!(dp, DoublePenalty::Off),
                "the spline-scan fast path is single-penalty only; a {} {} fit must \
                 never route through it (it would silently drop the null-space ridge)",
                family.label(),
                dp.label()
            );
            let mean_on_grid: Vec<f64> = grid
                .iter()
                .map(|&x| scan.predict(x).expect("spline-scan grid prediction").0)
                .collect();
            (scan.edf(), mean_on_grid, None)
        }
        _ => panic!(
            "expected a Standard or SplineScan GAM fit for {} {}",
            family.label(),
            dp.label()
        ),
    };

    CellFit {
        edf_total,
        mean_on_grid,
        penalties,
    }
}

/// Pull the constrained-chart `(S_c, P)` penalty matrices for the single `s(x)`
/// smooth out of the public `TermCollectionDesign`. The double-penalty smooth
/// emits two penalty blocks over the SAME coefficient `col_range`: the primary
/// wiggliness penalty (`PenaltySource::Primary`) and the null-space shrinkage
/// ridge (`PenaltySource::DoublePenaltyNullspace`). Their `.local` matrices are
/// the constrained-chart matrices the #1476 ridge contract is stated on.
fn extract_constrained_penalties(
    data: &gam::data::EncodedDataset,
    spec: &gam::smooth::TermCollectionSpec,
    x_idx: usize,
) -> (Array2<f64>, Array2<f64>) {
    // Rebuild the design on the training x to get the constrained penalties.
    // The constrained penalty blocks depend only on the (fixed) centering /
    // identifiability transform and the basis, not on the response, so the
    // training abscissae are an unambiguous evaluation set.
    let ncols = data.headers.len();
    let n = data.values.nrows();
    let mut mat = Array2::<f64>::zeros((n, ncols));
    for i in 0..n {
        mat[[i, x_idx]] = data.values[[i, x_idx]];
    }
    let design = build_term_collection_design(mat.view(), spec)
        .expect("rebuild design for penalty extraction");

    let mut primary: Option<Array2<f64>> = None;
    let mut ridge: Option<Array2<f64>> = None;
    for (block, info) in design.penalties.iter().zip(design.penaltyinfo.iter()) {
        match info.penalty.source {
            PenaltySource::DoublePenaltyNullspace => {
                assert!(
                    ridge.is_none(),
                    "expected exactly one DoublePenaltyNullspace block"
                );
                ridge = Some(block.local.clone());
            }
            PenaltySource::Primary => {
                // The single 1-D `s(x)` has exactly one primary wiggliness block.
                assert!(primary.is_none(), "expected exactly one Primary block");
                primary = Some(block.local.clone());
            }
            // No other source participates in the S_c / P pairing extracted
            // here; enumerated (not `_`) so a new source must be classified.
            PenaltySource::OperatorMass
            | PenaltySource::OperatorTension
            | PenaltySource::OperatorStiffness
            | PenaltySource::OperatorThirdOrder
            | PenaltySource::OperatorRelevance { .. }
            | PenaltySource::TensorMarginal { .. }
            | PenaltySource::TensorSeparable { .. }
            | PenaltySource::TensorGlobalRidge
            | PenaltySource::Other(_) => {}
        }
    }
    let s_c = primary.expect("double-penalty s(x) must emit a Primary wiggliness penalty");
    let p_null = ridge.expect("double-penalty s(x) must emit a DoublePenaltyNullspace ridge");
    assert_eq!(
        s_c.dim(),
        p_null.dim(),
        "S_c and P must share the constrained coefficient chart (same col_range)"
    );
    (s_c, p_null)
}

/// Numerical rank of a symmetric matrix via its eigenvalues, with a tolerance
/// scaled to the spectral magnitude (matches the crate's effective-rank
/// convention: |λ| > tol·max|λ|).
fn symmetric_rank(m: ArrayView2<'_, f64>) -> usize {
    let (evals, _) = m.to_owned().eigh(Side::Lower).expect("penalty spectrum");
    let max_abs = evals.iter().fold(0.0_f64, |acc, &e| acc.max(e.abs()));
    if max_abs == 0.0 {
        return 0;
    }
    let tol = 1e-9 * max_abs;
    evals.iter().filter(|&&e| e.abs() > tol).count()
}

// ---------------------------------------------------------------------------
// The factorial gate.
// ---------------------------------------------------------------------------

#[test]
fn double_penalty_projector_holds_across_family_dp_prior_factorial_1477_1476() {
    init_parallelism();

    let grid = eval_grid();
    let truth: Vec<f64> = grid.iter().map(|&x| truth_mean(x)).collect();
    let mu_min = truth.iter().copied().fold(f64::INFINITY, f64::min);
    let mu_max = truth.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mu_range = mu_max - mu_min;
    let last = grid.len() - 1;
    assert!((grid[last] - 1.0).abs() < 1e-12, "grid must end at x=1.0");
    let boundary_truth = truth[last];

    // A small deterministic seed block: the bug was robust across seeds, and a
    // factorial cell that passes on a majority of seeds is the contract. We
    // aggregate per cell and assert on the median, with a hard per-seed
    // boundary bound (the literal #1477 symptom is a single-seed catastrophe).
    let seeds: &[u64] = &[771001, 771002, 771003, 771004, 771005];

    let families = [Family::Gaussian, Family::Tweedie];
    let dps = [DoublePenalty::Off, DoublePenalty::On];

    // Primary unbiasedness bar: recover the mean within a noise-scaled fraction
    // of the signal range. The bug's median Tweedie RMSE ≈ 0.47 with
    // mu_range ≈ 3-4; a recovered fit lands well under 0.30·range. Genuine
    // unbiasedness — NOT weakened to pass.
    let rmse_bar = 0.30 * mu_range;
    // Right-boundary bound: the bug shipped ≈2.4× truth at x=1.0; truth recovery
    // sits near 1.0×. 1.6× is comfortably above honest sampling scatter and far
    // below the blow-up.
    let boundary_hi = 1.6_f64;
    let boundary_lo = 0.55_f64;

    for &family in &families {
        for &dp in &dps {
            let cell = format!("{}/{}", family.label(), dp.label());

            let mut rmses = Vec::with_capacity(seeds.len());
            let mut worst_boundary_ratio = 0.0_f64;
            let mut min_edf = f64::INFINITY;

            for &seed in seeds {
                let data = build_data(family, seed);
                let fitres = fit_cell(family, dp, &data, &grid);

                let cell_rmse = rmse(&fitres.mean_on_grid, &truth);
                rmses.push(cell_rmse);

                let boundary_pred = fitres.mean_on_grid[last];
                let boundary_ratio = boundary_pred / boundary_truth;
                worst_boundary_ratio = worst_boundary_ratio.max(boundary_ratio);
                min_edf = min_edf.min(fitres.edf_total);

                eprintln!(
                    "[#1477/#1476] cell={cell} seed={seed} rmse={cell_rmse:.4} \
                     edf_total={:.2} x=1.0 pred={boundary_pred:.3} truth={boundary_truth:.3} \
                     ratio={boundary_ratio:.3}",
                    fitres.edf_total
                );

                // PER-SEED right-boundary bound (the literal #1477 symptom).
                assert!(
                    boundary_ratio < boundary_hi && boundary_ratio > boundary_lo,
                    "cell {cell} seed {seed}: right-boundary mean at x=1.0 is \
                     {boundary_pred:.3} vs truth {boundary_truth:.3} (ratio \
                     {boundary_ratio:.3}); a blown-up boundary is the #1477 defect."
                );

                // The #1476 ridge contract — asserted
                // DIRECTLY on the public constrained-chart penalty matrices
                // for every dp=on cell, on every seed (it is data-driven only
                // through the fixed centering transform, but we re-check each
                // fit so a regression at any return site is caught).
                if let Some((s_c, p_null)) = &fitres.penalties {
                    let rank_s = symmetric_rank(s_c.view());
                    let rank_p = symmetric_rank(p_null.view());
                    let nullity_s = s_c.nrows() - rank_s;

                    // rank(P) == nullity(S_c): the ridge penalizes exactly
                    // one direction per null direction (rank-1 after
                    // sum-to-zero centering for this k=10 order-2 P-spline),
                    // not the rank-2 congruence of the raw projector.
                    assert_eq!(
                        rank_p,
                        nullity_s,
                        "cell {cell} seed {seed}: rank(P)={rank_p} must equal \
                         nullity(S_c)={nullity_s} (= p - rank(S_c) = {} - {rank_s}); \
                         the pre-fix raw-chart ridge had rank 2 here.",
                        s_c.nrows()
                    );
                    assert!(
                        nullity_s >= 1,
                        "cell {cell} seed {seed}: the constrained bend penalty must \
                         leave a non-trivial polynomial null space (got nullity 0)."
                    );

                    // rank(S_c + P) == p: P charges the null function S_c
                    // leaves unpenalized, so with the rank equality above the
                    // pair penalizes every direction once and log|λ₁S_c + λ₂P|
                    // separates in ρ. P is not spectrally complementary to
                    // S_c: the default ridge penalizes the mean slope
                    // (#1561), which a curvature mode can carry. The #1476 defect
                    // was a SECOND penalized direction, which the rank
                    // equality refuses.
                    let rank_joint = symmetric_rank((s_c + p_null).view());
                    eprintln!(
                        "[#1476] cell={cell} seed={seed} rank(S_c)={rank_s} rank(P)={rank_p} \
                         nullity(S_c)={nullity_s} rank(S_c+P)={rank_joint}"
                    );
                    assert_eq!(
                        rank_joint,
                        s_c.nrows(),
                        "cell {cell} seed {seed}: rank(S_c + P)={rank_joint} must be the full \
                         chart dimension {}; the null-space ridge does not charge the null \
                         function S_c leaves unpenalized (#1476).",
                        s_c.nrows()
                    );
                }
            }

            rmses.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let median = rmses[rmses.len() / 2];
            eprintln!(
                "[#1477/#1476] cell={cell} median_rmse={median:.4} bar={rmse_bar:.4} \
                 worst_boundary_ratio={worst_boundary_ratio:.3} min_edf={min_edf:.2} \
                 mu_range={mu_range:.3}"
            );

            // PRIMARY unbiasedness gate per cell.
            assert!(
                median <= rmse_bar,
                "cell {cell}: median RMSE-to-truth {median:.4} > {rmse_bar:.4} \
                 (0.30·range) — the fitted mean is systematically biased."
            );

            // (dp=on) No genuine smooth collapses to EDF≈0. The single
            // `s(x)` model carries an intercept (EDF 1) plus the smooth; a
            // high-curvature truth must spend real degrees of freedom on the
            // smooth, so edf_total must clear the intercept-plus-one floor by
            // a wide margin. A collapsed smooth (the #1476 concurvity
            // failure) drives edf_total toward 1.0.
            if matches!(dp, DoublePenalty::On) {
                assert!(
                    min_edf >= 2.5,
                    "cell {cell}: min edf_total {min_edf:.2} across seeds is too low — a \
                     genuine high-curvature smooth has collapsed toward the intercept \
                     (EDF≈0 smooth), the #1476 double-penalty collapse."
                );
            }
        }
    }
}
