//! The estimated latent law the marginal-slope default anchors on (gam#2926).
//!
//! The anchoring equation `E_p[Φ(α + b·z) | a] = π(a)` has a unique solution on
//! every finite law `p`, and the closed-form Gaussian lowering is its `N(0, 1)`
//! case. So the default fit does not make the score look Gaussian; it estimates
//! the law the score has, on the score's own axis, and anchors on that:
//!
//! * [`conditional_law_evidence`] tests whether that law moves on the
//!   marginal-index span — robust Rao score tests of the first three conditional
//!   moments, the span the conditional gate has always used;
//! * where it does not, one finite law ([`build_empirical_law_on_own_axis`]);
//! * where it does, local finite laws by context
//!   ([`local_law_parts`]). The contexts are the covariates
//!   the marginal formula reads, so a saved model replays the law from the
//!   prediction table exactly as `LatentMeasureKind::LocalEmpirical` always has:
//!   scale the columns, mix the `top_k` nearest centres and a share of the
//!   pooled law, combine their grids. Every training row's mixture comes from the
//!   same [`nearest_centres`] and [`mixture_from_neighbours`] that prediction's
//!   [`local_empirical_mixture_for_point`] composes, so the law a row is fitted
//!   under and the law it is predicted under are one object. The kernel width
//!   and the pooled share are chosen from the data
//!   ([`super::local_law_resolution`]).

use super::*;
use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator};

/// Rows per grid node a context is sized for: a context compresses about
/// `LOCAL_LAW_ROWS_PER_NODE · grid_size` training rows into its grid.
const LOCAL_LAW_ROWS_PER_NODE: usize = 6;
/// Fewest contexts that are local at all.
const LOCAL_LAW_MIN_CONTEXTS: usize = 2;
/// Most contexts; keeps the k-means passes and the per-row mixtures linear in
/// `n` with a small constant.
const LOCAL_LAW_MAX_CONTEXTS: usize = 64;
/// Lloyd passes stop at the first pass that moves no row, or here.
const LOCAL_LAW_MAX_LLOYD_PASSES: usize = 50;
/// A context with fewer rows than this carries no law and is dissolved into its
/// neighbours.
const LOCAL_LAW_MIN_ROWS_PER_CONTEXT: usize = 3;
/// A row's law mixes its four nearest contexts, the count the removed fit-time
/// builder used (bd1c5ac5c5); it bounds a row's law at `4·grid_size` context
/// nodes plus the pooled law whatever the covariate dimension.
const LOCAL_LAW_TOP_K: usize = 4;
/// Fixed k-means++ seed, so a fit is a deterministic function of its data.
const LOCAL_LAW_SEED: u64 = 0x2926_0CA1_1A77_0001;

/// The covariates a local law is estimated by context over.
pub(crate) struct LocalLawContext<'a> {
    /// `n × d`: the raw data columns the marginal formula reads, one row per
    /// training row, in `feature_cols` order.
    pub(crate) features: ArrayView2<'a, f64>,
    /// Their indices in the fit's data matrix. Prediction resolves them by
    /// training header, so they must be the fit's own column indices.
    pub(crate) feature_cols: Vec<usize>,
}

/// The data columns a marginal formula reads, sorted and deduplicated: the
/// covariates its marginal-index span is built from, and so the contexts a local
/// law is estimated over. `remap_feature_columns` visits every index-bearing
/// field of the spec; the map collects each column and checks it is a column of
/// the `data_columns`-wide table the context covariates are read from.
pub(crate) fn marginal_formula_context_columns(
    spec: &TermCollectionSpec,
    data_columns: usize,
) -> Result<Vec<usize>, String> {
    let mut columns = Vec::new();
    spec.remap_feature_columns(|column| {
        if column >= data_columns {
            return Err(format!(
                "estimated local latent law: the marginal formula reads data column {column}, \
                 beyond the {data_columns} columns supplied"
            ));
        }
        columns.push(column);
        Ok(column)
    })?;
    columns.sort_unstable();
    columns.dedup();
    Ok(columns)
}

/// Robust Rao score tests of whether the conditional law of `z` moves on the
/// marginal-index span `a(C)`: the conditional mean `z − z̄`, and on the
/// conditional-mean residual `û = z − m̂(C)` the conditional variance
/// `û² − σ̂²_û` and the third standardised moment `(û/σ̂_û)³ − μ̂₃`, each
/// against the weighted-centred span. The higher moments are tested on `û`,
/// not on `z − z̄`: a moving mean puts `(m(a) − m̄)²` into `(z − z̄)²`, which
/// masks or fakes a moving variance (gam#3335).
///
/// Centring the columns makes each test about structure beyond the global
/// level; a constant column collapses and is dropped by the pseudo-inverse rank.
pub(crate) fn conditional_law_evidence(
    z: &Array1<f64>,
    weights: &Array1<f64>,
    conditioning: Option<ArrayView2<'_, f64>>,
) -> Result<ConditionalLawEvidence, String> {
    let untestable = ConditionalLawEvidence {
        mean_p_value: None,
        variance_p_value: None,
        skewness_p_value: None,
        alpha: AUTO_Z_CONDITIONAL_RAO_ALPHA,
    };
    let Some(a_block) = conditioning else {
        return Ok(untestable);
    };
    let n = z.len();
    if weights.len() != n || a_block.nrows() != n {
        return Err(format!(
            "conditional latent-law test length mismatch: z={n}, weights={}, span rows={}",
            weights.len(),
            a_block.nrows()
        ));
    }
    if a_block.ncols() == 0 {
        return Ok(untestable);
    }
    if z.iter().any(|v| !v.is_finite()) || a_block.iter().any(|v| !v.is_finite()) {
        return Err(
            "conditional latent-law test requires a finite score and a finite marginal-index span"
                .to_string(),
        );
    }
    let total_weight = weights.iter().copied().sum::<f64>();
    if !(total_weight.is_finite() && total_weight > 0.0) {
        return Err(
            "conditional latent-law test requires positive finite total weight".to_string(),
        );
    }
    let mean = z
        .iter()
        .zip(weights.iter())
        .map(|(&zi, &wi)| wi * zi)
        .sum::<f64>()
        / total_weight;
    let var = z
        .iter()
        .zip(weights.iter())
        .map(|(&zi, &wi)| wi * (zi - mean) * (zi - mean))
        .sum::<f64>()
        / total_weight;
    if !(var.is_finite() && var > 0.0) {
        // A constant score has no conditional law to move; whatever consumes it
        // refuses it for what it is.
        return Ok(untestable);
    }
    let mut a_centered = a_block.to_owned();
    for j in 0..a_block.ncols() {
        let col_mean = a_block
            .column(j)
            .iter()
            .zip(weights.iter())
            .map(|(&v, &w)| w * v)
            .sum::<f64>()
            / total_weight;
        a_centered.column_mut(j).mapv_inplace(|v| v - col_mean);
    }
    let centred: Vec<f64> = z.iter().map(|&zi| zi - mean).collect();
    let mean_p_value =
        robust_conditional_score_pvalue(a_centered.view(), &centred, weights.view())?;
    let mean_stage = fit_conditional_mean_stage(z, weights, a_block)?;
    let residuals = &mean_stage.residuals;
    let residual_var = residuals
        .iter()
        .zip(weights.iter())
        .map(|(&e, &w)| w * e * e)
        .sum::<f64>()
        / total_weight;
    if !(residual_var.is_finite() && residual_var > 0.0) {
        // `z` lies exactly on the span: there is no residual law whose scale or
        // shape could move.
        return Ok(ConditionalLawEvidence {
            mean_p_value,
            ..untestable
        });
    }
    let sd = residual_var.sqrt();
    let squared: Vec<f64> = residuals.iter().map(|&e| e * e - residual_var).collect();
    let squared_slope: Vec<f64> = residuals.iter().map(|&e| 2.0 * e).collect();
    let third_moment = residuals
        .iter()
        .zip(weights.iter())
        .map(|(&e, &w)| w * (e / sd).powi(3))
        .sum::<f64>()
        / total_weight;
    let cubed: Vec<f64> = residuals
        .iter()
        .map(|&e| (e / sd).powi(3) - third_moment)
        .collect();
    let cubed_slope: Vec<f64> = residuals
        .iter()
        .map(|&e| 3.0 * (e / sd).powi(2) / sd)
        .collect();
    Ok(ConditionalLawEvidence {
        mean_p_value,
        variance_p_value: residual_moment_score_pvalue(
            a_centered.view(),
            weights.view(),
            &mean_stage,
            &squared,
            &squared_slope,
        )?,
        skewness_p_value: residual_moment_score_pvalue(
            a_centered.view(),
            weights.view(),
            &mean_stage,
            &cubed,
            &cubed_slope,
        )?,
        alpha: AUTO_Z_CONDITIONAL_RAO_ALPHA,
    })
}

/// Robust score test of a residual moment `g(û_i) − ḡ` against the centred span
/// `ã`, with the conditional-mean stage `β̂` ESTIMATED.
///
/// The score `S(β̂) = Σ_i w_i (g(û_i) − ḡ) ã_i` moves with the mean stage at
/// first order, `∂S/∂β = −G` with `G = Σ_i w_i g'(û_i) ã_i A_iᵀ`, and the ridge
/// solve gives `β̂ − β = M⁻¹ Σ_i w_i A_i û_i`. `G` is not small: a curved mean
/// (`E[û | a] ≠ 0`) makes it `O(n)` for the variance moment, and
/// `E[ã·aᵀ·û²] = Var(a)·σ²` makes it `O(n)` for the third moment on any mean.
/// The naive meat is then the variance of a score whose nuisance is known,
/// which this one's is not, so the contributions carry the propagated stage,
///
/// ```text
/// ψ_i = w_i (g(û_i) − ḡ) ã_i − G M⁺ (w_i û_i A_i),
/// ```
///
/// the cross-stage channel of the stacked first-stage bread
/// ([`stacked_first_stage_inverse_bread`]). The estimated `ḡ` and the weighted
/// centring of `ã` need no term: `Σ_i w_i ã_i = 0` and
/// `Σ_i w_i (g(û_i) − ḡ) = 0` exactly. `moment` holds `g(û_i) − ḡ` and
/// `moment_slope` holds `g'(û_i)`.
fn residual_moment_score_pvalue(
    a_centered: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    mean_stage: &ConditionalMeanStage,
    moment: &[f64],
    moment_slope: &[f64],
) -> Result<Option<f64>, String> {
    let n = a_centered.nrows();
    let p = mean_stage.basis.ncols();
    // `diag(w g') A` for `G = ãᵀ diag(w g') A` (r × p), and the mean-stage
    // influence rows `w_i û_i A_iᵀ` (n × p). A non-positive weight is a row the
    // ridge did not see.
    let mut weighted_slope_basis = mean_stage.basis.to_owned();
    let mut mean_influence = mean_stage.basis.to_owned();
    let mut contributions = a_centered.to_owned();
    for i in 0..n {
        let wi = weights[i].max(0.0);
        let slope_scale = wi * moment_slope[i];
        let influence_scale = wi * mean_stage.residuals[i];
        let moment_scale = wi * moment[i];
        weighted_slope_basis
            .row_mut(i)
            .iter_mut()
            .for_each(|value| *value *= slope_scale);
        mean_influence
            .row_mut(i)
            .iter_mut()
            .for_each(|value| *value *= influence_scale);
        contributions
            .row_mut(i)
            .iter_mut()
            .for_each(|value| *value *= moment_scale);
    }
    let g = a_centered.t().dot(&weighted_slope_basis);
    let m_pinv = preconditioned_normal_pseudoinverse(&mean_stage.normal, n)?;
    // Row `i` of `mean_influence · (G M⁺)ᵀ` is the propagated stage `G M⁺ (w_i û_i A_i)`.
    let propagation = g.dot(&m_pinv).reversed_axes();
    contributions -= &mean_influence.dot(&propagation);
    // `w_i·(g_i − ḡ)·ã_ij` takes three roundings, the length-`p` correction
    // `p + 2`, and the subtraction one.
    robust_score_contributions_pvalue(&contributions, p + 6)
}

/// Equal-mass compression of `(z, weights)` into an at-most-`grid_size`-node
/// law ON THE SCORE'S OWN AXIS.
///
/// The shared builder returns its nodes standardised, which is the right object
/// for a residual `ζ` that is unit-variance by construction and the wrong one
/// for a score whose law is the thing being anchored on: a shifted or rescaled
/// law would reach the kernel recentred. The standardised nodes are mapped back
/// through the sample's weighted mean and standard deviation, so the law keeps
/// the score's location and scale, and the compression's within-bin variance
/// loss is repaired rather than inherited.
pub(crate) fn build_empirical_law_on_own_axis(
    z: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    grid_size: usize,
    context: &str,
) -> Result<EmpiricalZGrid, String> {
    let build = empirical_measure_sensitivity::build_empirical_z_grid_with_alpha(
        z, weights, grid_size, context,
    )?;
    if build.standardization_sd.is_none() {
        return Err(format!(
            "{context}: the score is constant on these rows, so there is no law to anchor on"
        ));
    }
    let total_weight = weights.iter().copied().sum::<f64>();
    let mean = z
        .iter()
        .zip(weights.iter())
        .map(|(&zi, &wi)| wi * zi)
        .sum::<f64>()
        / total_weight;
    let sd = (z
        .iter()
        .zip(weights.iter())
        .map(|(&zi, &wi)| wi * (zi - mean) * (zi - mean))
        .sum::<f64>()
        / total_weight)
        .sqrt();
    let nodes = build.grid.nodes.iter().map(|&u| mean + sd * u).collect();
    EmpiricalZGrid::new(nodes, build.grid.weights, context)
}

/// The Gaussian closed form's anchoring residual at one survival anchor under a
/// finite law (gam#2926): `r = Σ_k w_k Φ(−(α_cf + b·u_k)) − Φ(−q)` at
/// `α_cf = q·√(1+b²)`, the standard deviation of `Φ(−(α_cf + b·U))` under the
/// law, `π(1−π)` with `π = Φ(−q)`, and the smaller-tail probabilities at the law's
/// nodes. The sums run on the smaller tail, so a survival probability near one keeps
/// its precision.
pub(crate) fn closed_form_survival_anchoring_residual(
    q: f64,
    observed_slope: f64,
    law: &EmpiricalZGrid,
) -> (f64, f64, f64, Vec<f64>) {
    let alpha = q * (1.0 + observed_slope * observed_slope).sqrt();
    let probabilities: Vec<f64> = law
        .nodes
        .iter()
        .map(|&u| survival_tail_probability(q, alpha + observed_slope * u))
        .collect();
    let (residual, law_sd, scale) =
        anchoring_residual_from_tail_probabilities(q, &law.weights, &probabilities);
    (residual, law_sd, scale, probabilities)
}

/// A survival anchor's probability at de-nested index `η` on the smaller tail of
/// the anchor at marginal index `q`: `Φ(−η)` when `q ≥ 0`, `Φ(η)` otherwise.
pub(crate) fn survival_tail_probability(q: f64, eta: f64) -> f64 {
    if q < 0.0 { normal_cdf(eta) } else { normal_cdf(-eta) }
}

/// `(r, sd, π(1−π))` of one survival anchor from a finite law's node weights and
/// per-node tail probabilities ([`survival_tail_probability`]):
/// `r = Σ_k w_k Φ(−η_k) − Φ(−q)`, the standard deviation of the node probabilities
/// under the law, and `Φ(q)Φ(−q)`. With `q < 0` the upper tail is summed, and
/// because the weights sum to one, `Σ_k w_k Φ(−η_k) − Φ(−q) = Φ(q) − Σ_k w_k Φ(η_k)`.
pub(crate) fn anchoring_residual_from_tail_probabilities(
    q: f64,
    weights: &[f64],
    probabilities: &[f64],
) -> (f64, f64, f64) {
    let upper = q < 0.0;
    let mean = weights
        .iter()
        .zip(probabilities.iter())
        .map(|(&weight, &probability)| weight * probability)
        .sum::<f64>();
    let variance = weights
        .iter()
        .zip(probabilities.iter())
        .map(|(&weight, &probability)| weight * (probability - mean) * (probability - mean))
        .sum::<f64>();
    let residual = if upper {
        normal_cdf(q) - mean
    } else {
        mean - normal_cdf(-q)
    };
    (residual, variance.sqrt(), normal_cdf(q) * normal_cdf(-q))
}

fn squared_distance(point: ArrayView1<'_, f64>, center: &[f64]) -> f64 {
    point
        .iter()
        .zip(center.iter())
        .map(|(&x, &c)| (x - c) * (x - c))
        .sum()
}

/// The centre nearest `point`, the first of equals, with its squared distance and
/// the next centre's. A partial sum of squares only grows, so a centre is dropped
/// once it is past the second best; `guess` is measured first to make that early.
fn nearest_center(point: &[f64], centers: &[Vec<f64>], guess: usize) -> (usize, f64, f64) {
    let distance = |center: &[f64], limit: f64| {
        let mut sum = 0.0;
        for (xs, cs) in point.chunks(4).zip(center.chunks(4)) {
            for (&x, &c) in xs.iter().zip(cs) {
                sum += (x - c) * (x - c);
            }
            if sum > limit {
                break;
            }
        }
        sum
    };
    let (mut best, mut best_d2) = (guess, distance(&centers[guess], f64::INFINITY));
    let mut next_d2 = f64::INFINITY;
    for (idx, center) in centers.iter().enumerate() {
        if idx == guess {
            continue;
        }
        let d2 = distance(center, next_d2);
        if d2 < best_d2 || (d2 == best_d2 && idx < best) {
            next_d2 = best_d2;
            (best, best_d2) = (idx, d2);
        } else if d2 < next_d2 {
            next_d2 = d2;
        }
    }
    (best, best_d2, next_d2)
}

/// Lloyd's passes from `centers`, until one moves no row; returns every active
/// row's context.
///
/// A row is measured again only when its context can have changed (Hamerly, 2010).
/// Its distance to its own centre has grown by at most that centre's path since,
/// and the distance to any other has shrunk by at most the sum of every pass's
/// longest step. While the first bound stays under the second by more than their
/// rounding, a scan would return the same context.
fn lloyd(
    points: &Array2<f64>,
    weights: &Array1<f64>,
    active: &[usize],
    centers: &mut [Vec<f64>],
) -> Vec<usize> {
    #[derive(Clone, Copy)]
    struct Nearest {
        context: usize,
        /// Distance to the own centre, less that centre's path up to the scan.
        own: f64,
        /// Distance to the next centre, plus the longest steps up to the scan.
        next: f64,
    }
    let growth = gam_linalg::roundoff::accumulation_growth(
        2 * (points.ncols() + LOCAL_LAW_MAX_LLOYD_PASSES) + 8,
    );
    let mut path = vec![0.0_f64; centers.len()];
    let mut longest = 0.0_f64;
    let mut nearest: Vec<Nearest> = Vec::new();
    for _ in 0..LOCAL_LAW_MAX_LLOYD_PASSES {
        let scan = |row: usize, guess: usize| {
            let point = points.row(row);
            let (context, own, next) =
                nearest_center(point.as_slice().expect("row-major points"), centers, guess);
            Nearest {
                context,
                own: own.sqrt() - path[context],
                next: next.sqrt() + longest,
            }
        };
        let pass: Vec<Nearest> = if nearest.is_empty() {
            active.par_iter().map(|&row| scan(row, 0)).collect()
        } else {
            active
                .par_iter()
                .zip(nearest.par_iter())
                .map(|(&row, last)| {
                    let walked = path[last.context];
                    let rounding =
                        growth * (last.own.abs() + last.next + 2.0 * (walked + longest));
                    if last.own + walked + rounding < last.next - longest {
                        *last
                    } else {
                        scan(row, last.context)
                    }
                })
                .collect()
        };
        let moved = nearest.is_empty()
            || pass.iter().zip(&nearest).any(|(new, old)| new.context != old.context);
        nearest = pass;
        let before = centers.to_vec();
        recompute_centers(points, weights, active, nearest.iter().map(|row| row.context), centers);
        if !moved {
            break;
        }
        let mut step = 0.0_f64;
        for ((path, old), new) in path.iter_mut().zip(&before).zip(centers.iter()) {
            let length = squared_distance(ArrayView1::from(old), new).sqrt();
            *path += length;
            step = step.max(length);
        }
        longest += step;
    }
    nearest.iter().map(|row| row.context).collect()
}

/// Weighted k-means++ seeding over the positive-weight rows, from a fixed seed.
fn seed_centers(
    points: &Array2<f64>,
    weights: &Array1<f64>,
    active: &[usize],
    contexts: usize,
) -> Vec<Vec<f64>> {
    let mut state = LOCAL_LAW_SEED;
    let mut unit = || (gam_linalg::utils::splitmix64(&mut state) >> 11) as f64 / (1u64 << 53) as f64;
    fn pick(mass: &[f64], target: f64) -> usize {
        let mut cumulative = 0.0;
        for (idx, &m) in mass.iter().enumerate() {
            cumulative += m;
            if cumulative > target {
                return idx;
            }
        }
        mass.len() - 1
    }
    let first_mass: Vec<f64> = active.iter().map(|&row| weights[row]).collect();
    let first_total = first_mass.iter().sum::<f64>();
    let first = pick(&first_mass, unit() * first_total);
    let mut centers = vec![points.row(active[first]).to_vec()];
    let mut nearest_d2: Vec<f64> = active
        .iter()
        .map(|&row| squared_distance(points.row(row), &centers[0]))
        .collect();
    while centers.len() < contexts {
        let mass: Vec<f64> = active
            .iter()
            .zip(nearest_d2.iter())
            .map(|(&row, &d2)| weights[row] * d2)
            .collect();
        let total = mass.iter().sum::<f64>();
        if !(total.is_finite() && total > 0.0) {
            // Every remaining row coincides with a centre: there are no more
            // distinct contexts to seed.
            break;
        }
        let chosen = pick(&mass, unit() * total);
        let center = points.row(active[chosen]).to_vec();
        nearest_d2
            .par_iter_mut()
            .zip(active.par_iter())
            .for_each(|(slot, &row)| *slot = slot.min(squared_distance(points.row(row), &center)));
        centers.push(center);
    }
    centers
}

/// Weighted centroid of each context, `contexts` naming each active row's; a
/// context with no mass keeps its previous centre.
fn recompute_centers(
    points: &Array2<f64>,
    weights: &Array1<f64>,
    active: &[usize],
    contexts: impl Iterator<Item = usize>,
    centers: &mut [Vec<f64>],
) {
    let dim = points.ncols();
    let mut sums = vec![vec![0.0; dim]; centers.len()];
    let mut mass = vec![0.0; centers.len()];
    for (&row, context) in active.iter().zip(contexts) {
        let w = weights[row];
        mass[context] += w;
        for (slot, &x) in sums[context].iter_mut().zip(points.row(row).iter()) {
            *slot += w * x;
        }
    }
    for (context, center) in centers.iter_mut().enumerate() {
        if mass[context] > 0.0 {
            for (slot, &sum) in center.iter_mut().zip(sums[context].iter()) {
                *slot = sum / mass[context];
            }
        }
    }
}

/// The kernel width and pooled share of a local law (gam#3610): a row's law is
/// `(Σ_c u_c(x)·F_c + floor·F_pooled)/(Σ_c u_c(x) + floor)` with
/// `u_c = K(d_c) − K(d_{top_k+1})` and `K(d) = exp(−d²/2·bandwidth²)` in the
/// scaled covariates. Both are chosen from the data by
/// [`super::local_law_resolution::select_local_law_resolution`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LocalLawResolution {
    pub(crate) bandwidth: f64,
    pub(crate) floor: f64,
}

impl LocalLawResolution {
    fn mixture(self) -> LocalLawMixture {
        LocalLawMixture::VanishingAtTruncation { floor: self.floor }
    }
}

/// A local law before any row's mixture (gam#2926): the kept context columns
/// and their scales, every row's scaled point, and the contexts' centres and
/// laws with the pooled law last. [`Self::into_kind`] mixes every training row
/// at a resolution; the moving-law certificate keeps only the rows a held-out
/// law scores ([`Self::held_out`]).
pub(crate) struct LocalLawParts {
    feature_cols: Vec<usize>,
    input_scales: Vec<f64>,
    points: Array2<f64>,
    centers: Vec<Vec<f64>>,
    grids: Vec<EmpiricalZGrid>,
    top_k: usize,
}

impl LocalLawParts {
    /// The number of contexts, after any too-small context was dissolved.
    pub(crate) fn contexts(&self) -> usize {
        self.centers.len()
    }

    /// Row `row`'s nearest centres, from the one function prediction uses.
    fn row_neighbours(&self, row: usize) -> Result<Vec<(usize, f64)>, String> {
        let point = self.points.row(row).to_vec();
        nearest_centres(&point, &self.centers, self.top_k)
    }

    /// The law, keeping only the nearest centres of `rows`, in that order: a
    /// held-out law of the moving-law certificate is read at its own fold's rows
    /// alone, so it stores `top_k + 1` `(centre, squared distance)` pairs per such
    /// row and nothing for the rest. The pairs do not depend on the resolution, so
    /// the resolution is chosen on them ([`HeldOutLocalLaw::grid`] reads a row's
    /// law at any).
    pub(crate) fn held_out(self, rows: &[usize]) -> Result<HeldOutLocalLaw, String> {
        let neighbours = rows
            .par_iter()
            .map(|&row| self.row_neighbours(row))
            .collect::<Result<Vec<_>, String>>()?;
        let mut offsets = Vec::with_capacity(rows.len() + 1);
        offsets.push(0);
        let mut entries = Vec::with_capacity(neighbours.iter().map(Vec::len).sum());
        for row in neighbours {
            entries.extend(row);
            offsets.push(entries.len());
        }
        Ok(HeldOutLocalLaw {
            grids: self.grids,
            top_k: self.top_k,
            offsets,
            neighbours: entries,
        })
    }

    /// The local latent measure at `resolution`, with the mixture of every row of
    /// the table the law was built over: the rows it was estimated from and the
    /// zero-weight rows alike, since a row's mixture reads only its covariates. A
    /// held-out law of the moving-law certificate keeps its fold's rows alone
    /// ([`Self::held_out`]); the full-data law is the one copy with all `n`.
    pub(crate) fn into_kind(
        self,
        resolution: LocalLawResolution,
    ) -> Result<LatentMeasureKind, String> {
        let pooled = self.centers.len();
        let train_row_mixtures = (0..self.points.nrows())
            .into_par_iter()
            .map(|row| {
                mixture_from_neighbours(
                    &self.row_neighbours(row)?,
                    pooled,
                    self.top_k,
                    resolution.bandwidth,
                    resolution.mixture(),
                )
            })
            .collect::<Result<Vec<_>, String>>()?;
        let kind = LatentMeasureKind::LocalEmpirical {
            feature_cols: self.feature_cols,
            input_scales: Some(self.input_scales),
            centers: self.centers,
            grids: self.grids,
            top_k: self.top_k,
            bandwidth: resolution.bandwidth,
            mixture: resolution.mixture(),
            train_row_mixtures: Arc::new(train_row_mixtures),
        };
        kind.validate("estimated local latent law")?;
        Ok(kind)
    }
}

/// A local law's context laws, the pooled law last, and the nearest centres of
/// the rows it is read at ([`LocalLawParts::held_out`]).
pub(crate) struct HeldOutLocalLaw {
    grids: Vec<EmpiricalZGrid>,
    top_k: usize,
    offsets: Vec<usize>,
    neighbours: Vec<(usize, f64)>,
}

impl HeldOutLocalLaw {
    /// The context laws, with the pooled law last.
    pub(crate) fn grids(&self) -> &[EmpiricalZGrid] {
        &self.grids
    }

    /// How many nearest contexts a row's law mixes.
    pub(crate) fn top_k(&self) -> usize {
        self.top_k
    }

    /// The number of rows the law was kept for.
    pub(crate) fn rows(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// The nearest `(centre, squared distance)` pairs of the `position`-th of the
    /// rows the law was kept for, nearest first: `top_k + 1` of them, or every
    /// centre when there are no more.
    pub(crate) fn neighbours(&self, position: usize) -> Result<&[(usize, f64)], String> {
        let next = position
            .checked_add(1)
            .and_then(|next| self.offsets.get(next));
        match (self.offsets.get(position), next) {
            (Some(&start), Some(&end)) => Ok(&self.neighbours[start..end]),
            _ => Err(format!(
                "held-out local latent law has no row at position {position} of {}",
                self.rows()
            )),
        }
    }

    /// The law of the `position`-th of the rows the law was kept for, at
    /// `resolution`.
    pub(crate) fn grid(
        &self,
        position: usize,
        resolution: LocalLawResolution,
    ) -> Result<EmpiricalZGrid, String> {
        let mixture = mixture_from_neighbours(
            self.neighbours(position)?,
            self.grids.len() - 1,
            self.top_k,
            resolution.bandwidth,
            resolution.mixture(),
        )?;
        combine_empirical_grids(&self.grids, &mixture)
    }
}

/// Estimate local finite laws of `z` by context over `context.features`; the
/// per-row mixtures follow from [`LocalLawParts::into_kind`] (every row) or
/// [`LocalLawParts::held_out`] (the rows a held-out law is read at).
///
/// The columns are scaled by their weighted standard deviation (no centring:
/// prediction divides by the persisted scale and nothing else), constant columns
/// are dropped, and the positive-weight rows are partitioned into weighted
/// k-means contexts. With `contexts = None` there are about
/// `LOCAL_LAW_ROWS_PER_NODE · grid_size` rows per context, the default's sizing;
/// `Some(k)` seeds exactly `k`, the configuration a held-out law of the moving-law
/// certificate reuses from its full-data law. Each context's grid is the
/// equal-mass law of its own rows on the score's own axis, and the pooled law of
/// every row follows the context grids. A row's law mixes its four nearest
/// centres, with Gaussian-kernel weights that vanish where a centre leaves the
/// four, and the pooled law; the kernel width and the pooled share are the
/// [`LocalLawResolution`] a caller chooses from the held-out laws.
pub(crate) fn local_law_parts(
    z: &Array1<f64>,
    weights: &Array1<f64>,
    context: &LocalLawContext<'_>,
    grid_size: usize,
    contexts: Option<usize>,
) -> Result<LocalLawParts, String> {
    let features = context.features;
    if z.len() != features.nrows() {
        return Err(format!(
            "estimated local latent law length mismatch: z={}, context rows={}",
            z.len(),
            features.nrows()
        ));
    }
    if features.ncols() != context.feature_cols.len() {
        return Err(format!(
            "estimated local latent law context has {} columns but names {} feature columns",
            features.ncols(),
            context.feature_cols.len()
        ));
    }
    let Contexts { kept, scales, points, active, centers, assignment } =
        partition_contexts(weights, features, grid_size, contexts)?;
    let mut grids = Vec::with_capacity(centers.len() + 1);
    for context_idx in 0..centers.len() {
        let rows: Vec<usize> = active
            .iter()
            .zip(&assignment)
            .filter(|&(_, &context)| context == context_idx)
            .map(|(&row, _)| row)
            .collect();
        let local_z = Array1::from_iter(rows.iter().map(|&row| z[row]));
        let local_w = Array1::from_iter(rows.iter().map(|&row| weights[row]));
        grids.push(build_empirical_law_on_own_axis(
            local_z.view(),
            local_w.view(),
            grid_size,
            &format!("estimated local latent law, context {context_idx}"),
        )?);
    }
    grids.push(build_empirical_law_on_own_axis(
        z.view(),
        weights.view(),
        grid_size,
        "estimated local latent law, pooled law",
    )?);

    let top_k = centers.len().min(LOCAL_LAW_TOP_K);
    Ok(LocalLawParts {
        feature_cols: kept.iter().map(|&j| context.feature_cols[j]).collect(),
        input_scales: scales,
        points,
        centers,
        grids,
        top_k,
    })
}

/// The positive-weight rows of a table partitioned by their covariates.
struct Contexts {
    /// The columns that vary, and the scale each is divided by.
    kept: Vec<usize>,
    scales: Vec<f64>,
    /// Every row's scaled point.
    points: Array2<f64>,
    /// The positive-weight rows, and the context of each.
    active: Vec<usize>,
    assignment: Vec<usize>,
    centers: Vec<Vec<f64>>,
}

/// Every row's context as a column of ones per context, a zero-weight row in none:
/// the columns a [`conditional_law_evidence`] test reads for structure the marginal
/// formula's own terms do not carry.
pub(crate) fn context_indicators(
    weights: &Array1<f64>,
    features: ArrayView2<'_, f64>,
    grid_size: usize,
) -> Result<Array2<f64>, String> {
    let contexts = partition_contexts(weights, features, grid_size, None)?;
    let mut columns = Array2::zeros((weights.len(), contexts.centers.len()));
    for (&row, &context) in contexts.active.iter().zip(&contexts.assignment) {
        columns[[row, context]] = 1.0;
    }
    Ok(columns)
}

/// The partition [`local_law_parts`] estimates its laws over.
fn partition_contexts(
    weights: &Array1<f64>,
    features: ArrayView2<'_, f64>,
    grid_size: usize,
    requested_contexts: Option<usize>,
) -> Result<Contexts, String> {
    let n = features.nrows();
    if weights.len() != n {
        return Err(format!(
            "estimated local latent law length mismatch: weights={}, context rows={n}",
            weights.len()
        ));
    }
    if features.iter().any(|v| !v.is_finite()) {
        return Err(
            "estimated local latent law requires finite context covariates".to_string(),
        );
    }
    if weights.iter().any(|w| !(w.is_finite() && *w >= 0.0)) {
        return Err(
            "estimated local latent law requires finite non-negative weights".to_string(),
        );
    }
    let active: Vec<usize> = (0..n).filter(|&row| weights[row] > 0.0).collect();
    let total_weight = active.iter().map(|&row| weights[row]).sum::<f64>();
    let weight_sq = active.iter().map(|&row| weights[row] * weights[row]).sum::<f64>();
    if !(total_weight.is_finite() && total_weight > 0.0 && weight_sq > 0.0) {
        return Err(
            "estimated local latent law requires positive finite total weight".to_string(),
        );
    }

    let mut kept = Vec::new();
    let mut scales = Vec::new();
    for j in 0..features.ncols() {
        let column = features.column(j);
        let mean = active.iter().map(|&row| weights[row] * column[row]).sum::<f64>() / total_weight;
        let var = active
            .iter()
            .map(|&row| weights[row] * (column[row] - mean) * (column[row] - mean))
            .sum::<f64>()
            / total_weight;
        let magnitude = active
            .iter()
            .fold(0.0_f64, |acc, &row| acc.max(column[row].abs()));
        let sd = var.sqrt();
        if sd.is_finite() && sd > gam_linalg::roundoff::accumulation_growth(n + 1) * magnitude {
            kept.push(j);
            scales.push(sd);
        }
    }
    if kept.is_empty() {
        return Err(
            "estimated local latent law: every covariate the marginal formula reads is constant \
             on the training rows, so there is no context to estimate a local law over"
                .to_string(),
        );
    }
    let dim = kept.len();
    let mut points = Array2::<f64>::zeros((n, dim));
    for (local, (&j, &scale)) in kept.iter().zip(scales.iter()).enumerate() {
        points
            .column_mut(local)
            .assign(&features.column(j).mapv(|value| value / scale));
    }

    let effective_n = total_weight * total_weight / weight_sq;
    let sized = (effective_n / (LOCAL_LAW_ROWS_PER_NODE * grid_size) as f64).floor() as usize;
    let contexts = requested_contexts
        .unwrap_or_else(|| sized.clamp(LOCAL_LAW_MIN_CONTEXTS, LOCAL_LAW_MAX_CONTEXTS))
        .min(active.len() / LOCAL_LAW_MIN_ROWS_PER_CONTEXT);
    if contexts < LOCAL_LAW_MIN_CONTEXTS {
        return Err(format!(
            "estimated local latent law: {} positive-weight rows cannot fill {LOCAL_LAW_MIN_CONTEXTS} \
             contexts of at least {LOCAL_LAW_MIN_ROWS_PER_CONTEXT} rows",
            active.len()
        ));
    }

    let mut centers = seed_centers(&points, weights, &active, contexts);
    let assignment = lloyd(&points, weights, &active, &mut centers);

    // Dissolve contexts too small to carry a law. A row of a surviving context
    // was already nearest its own centre, so reassignment only moves the rows of
    // dissolved contexts, and every survivor keeps at least its own rows.
    let mut counts = vec![0usize; centers.len()];
    for &context in &assignment {
        counts[context] += 1;
    }
    let survivors: Vec<Vec<f64>> = centers
        .iter()
        .zip(counts.iter())
        .filter(|(_, count)| **count >= LOCAL_LAW_MIN_ROWS_PER_CONTEXT)
        .map(|(center, _)| center.clone())
        .collect();
    if survivors.len() < LOCAL_LAW_MIN_CONTEXTS {
        return Err(format!(
            "estimated local latent law: the training rows fill only {} context(s) of at least \
             {LOCAL_LAW_MIN_ROWS_PER_CONTEXT} rows",
            survivors.len()
        ));
    }
    let mut centers = survivors;
    let assignment: Vec<usize> = active
        .par_iter()
        .map(|&row| {
            let point = points.row(row);
            nearest_center(point.as_slice().expect("row-major points"), &centers, 0).0
        })
        .collect();
    recompute_centers(&points, weights, &active, assignment.iter().copied(), &mut centers);
    Ok(Contexts { kept, scales, points, active, assignment, centers })
}

/// The kernel mixture over the `top_k` nearest context centres of one scaled
/// covariate point, as `(grid index, weight)` pairs. Shared by the fit, which
/// computes every training row's mixture with it, and by prediction, which
/// computes a new row's.
///
/// Under [`LocalLawMixture::NearestNormalized`] the weights are kernel values
/// relative to the nearest centre (so the nearest is exactly 1 and the mixture
/// never underflows as a whole), renormalised over the `top_k`. Under
/// [`LocalLawMixture::VanishingAtTruncation`] a kept centre's weight is its
/// kernel value `K(d) = exp(−d²/2h²)` less the `(top_k + 1)`-th centre's, which
/// is zero exactly where the centre enters or leaves the top `top_k`, and the
/// pooled law — the grid after the context grids — enters at the weight
/// `floor`, so the normaliser never vanishes and every weight is continuous in
/// the point.
pub(crate) fn local_empirical_mixture_for_point(
    point: &[f64],
    centers: &[Vec<f64>],
    top_k: usize,
    bandwidth: f64,
    mixture: LocalLawMixture,
) -> Result<Vec<(usize, f64)>, String> {
    let neighbours = nearest_centres(point, centers, top_k)?;
    mixture_from_neighbours(&neighbours, centers.len(), top_k, bandwidth, mixture)
}

/// The `top_k + 1` centres nearest `point` as `(centre, squared distance)`,
/// nearest first (every centre when there are no more): all a row's mixture
/// reads of its point, at any bandwidth and pooled share.
pub(crate) fn nearest_centres(
    point: &[f64],
    centers: &[Vec<f64>],
    top_k: usize,
) -> Result<Vec<(usize, f64)>, String> {
    if centers.is_empty() {
        return Err("local empirical latent law has no centers".to_string());
    }
    if top_k == 0 {
        return Err("local empirical latent law top_k must be positive".to_string());
    }
    let mut distances = Vec::<(usize, f64)>::with_capacity(centers.len());
    for (idx, center) in centers.iter().enumerate() {
        if center.len() != point.len() {
            return Err(format!(
                "local empirical latent law center {idx} dimension mismatch: center={}, point={}",
                center.len(),
                point.len()
            ));
        }
        let d2 = center
            .iter()
            .zip(point.iter())
            .map(|(&c, &x)| {
                let delta = x - c;
                delta * delta
            })
            .sum::<f64>();
        if !d2.is_finite() {
            return Err("local empirical latent law distance is non-finite".to_string());
        }
        distances.push((idx, d2));
    }
    distances.sort_by(|left, right| left.1.total_cmp(&right.1));
    distances.truncate(top_k.saturating_add(1));
    Ok(distances)
}

/// A row's mixture from its [`nearest_centres`]; `pooled` is the index of the
/// pooled law, the grid after the context grids.
pub(crate) fn mixture_from_neighbours(
    neighbours: &[(usize, f64)],
    pooled: usize,
    top_k: usize,
    bandwidth: f64,
    mixture: LocalLawMixture,
) -> Result<Vec<(usize, f64)>, String> {
    if neighbours.is_empty() {
        return Err("local empirical latent law has no centers".to_string());
    }
    if top_k == 0 {
        return Err("local empirical latent law top_k must be positive".to_string());
    }
    if !(bandwidth.is_finite() && bandwidth > 0.0) {
        return Err(format!(
            "local empirical latent law bandwidth must be finite and positive, got {bandwidth}"
        ));
    }
    let bw2 = bandwidth * bandwidth;
    let k = top_k.min(neighbours.len());
    let mut weights = Vec::with_capacity(k + 1);
    let mut total = 0.0;
    match mixture {
        LocalLawMixture::NearestNormalized => {
            let d2_nearest = neighbours[0].1;
            for &(idx, d2) in neighbours.iter().take(k) {
                let weight = (-0.5 * (d2 - d2_nearest) / bw2).exp();
                weights.push((idx, weight));
                total += weight;
            }
        }
        LocalLawMixture::VanishingAtTruncation { floor } => {
            if !(floor.is_finite() && floor > 0.0) {
                return Err(format!(
                    "local empirical latent law pooled floor must be finite and positive, got {floor}"
                ));
            }
            let kernel = |d2: f64| (-0.5 * d2 / bw2).exp();
            let truncation = neighbours.get(k).map_or(0.0, |&(_, d2)| kernel(d2));
            for &(idx, d2) in neighbours.iter().take(k) {
                let weight = kernel(d2) - truncation;
                if weight > 0.0 {
                    weights.push((idx, weight));
                    total += weight;
                }
            }
            weights.push((pooled, floor));
            total += floor;
        }
    }
    if !(total.is_finite() && total > 0.0) {
        return Err(
            "local empirical latent law mixture has non-positive total weight".to_string(),
        );
    }
    for (_, weight) in &mut weights {
        *weight /= total;
    }
    Ok(weights)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The anchor `α` with `Σ_k w_k Φ(α + b·u_k) = Φ(q)`, by bisection.
    fn anchor(grid: &EmpiricalZGrid, q: f64, slope: f64) -> f64 {
        let target = normal_cdf(q);
        let (mut low, mut high) = (-40.0_f64, 40.0_f64);
        for _ in 0..200 {
            let mid = 0.5 * (low + high);
            let value: f64 = grid.pairs().map(|(u, w)| w * normal_cdf(mid + slope * u)).sum();
            if value < target {
                low = mid;
            } else {
                high = mid;
            }
        }
        0.5 * (low + high)
    }

    /// Context centres, their grids followed by the pooled grid, and the mixture
    /// size.
    struct Layout {
        centers: Vec<Vec<f64>>,
        grids: Vec<EmpiricalZGrid>,
        top_k: usize,
    }

    /// `count` contexts with visibly different three-node laws, plus a pooled law.
    fn grids(count: usize) -> Vec<EmpiricalZGrid> {
        let mut out: Vec<EmpiricalZGrid> = (0..count)
            .map(|c| {
                let shift = 0.45 * c as f64;
                let tilt = 0.1 + 0.08 * c as f64;
                EmpiricalZGrid::new(
                    vec![-1.5 + shift, -0.2 + shift, 0.9 + 2.0 * shift],
                    vec![tilt, 0.6 - tilt, 0.4],
                    "context",
                )
                .expect("grid")
            })
            .collect();
        out.push(
            EmpiricalZGrid::new(vec![-1.0, 0.0, 1.0], vec![0.25, 0.5, 0.25], "pooled")
                .expect("grid"),
        );
        out
    }

    fn triangle() -> Layout {
        Layout {
            centers: vec![vec![0.0, 0.0], vec![1.0, 0.0], vec![0.0, 1.0]],
            grids: grids(3),
            top_k: 2,
        }
    }

    fn pentagon() -> Layout {
        Layout {
            centers: (0..5)
                .map(|j| {
                    let angle = std::f64::consts::FRAC_PI_2 + std::f64::consts::TAU * j as f64 / 5.0;
                    vec![angle.cos(), angle.sin()]
                })
                .collect(),
            grids: grids(5),
            top_k: 4,
        }
    }

    /// `(α, p̂)` of a row at `point` under `rule`.
    fn row_anchor(layout: &Layout, point: &[f64], rule: LocalLawMixture) -> (f64, f64) {
        let (q, slope, z) = (-0.3, 1.2, 0.4);
        let weights =
            local_empirical_mixture_for_point(point, &layout.centers, layout.top_k, 0.5, rule)
                .expect("mixture");
        let law = combine_empirical_grids(&layout.grids, &weights).expect("row law");
        let alpha = anchor(&law, q, slope);
        (alpha, normal_cdf(alpha + slope * z))
    }

    /// The largest symmetric difference quotients of `α` and `p̂` at step `h`
    /// over 201 points of the segment `origin + s·direction`, `|s| ≤ 0.02`, whose
    /// middle point is `origin` itself.
    fn path_quotients(
        layout: &Layout,
        origin: [f64; 2],
        direction: [f64; 2],
        h: f64,
        rule: LocalLawMixture,
    ) -> (f64, f64) {
        let norm = (direction[0] * direction[0] + direction[1] * direction[1]).sqrt();
        let at = |s: f64| {
            [
                origin[0] + s * direction[0] / norm,
                origin[1] + s * direction[1] / norm,
            ]
        };
        let mut worst = (0.0_f64, 0.0_f64);
        for step in 0..=200 {
            let s = -0.02 + 0.0002 * step as f64;
            let (alpha_left, p_left) = row_anchor(layout, &at(s - 0.5 * h), rule);
            let (alpha_right, p_right) = row_anchor(layout, &at(s + 0.5 * h), rule);
            worst.0 = worst.0.max((alpha_right - alpha_left).abs() / h);
            worst.1 = worst.1.max((p_right - p_left).abs() / h);
        }
        worst
    }

    /// gam#2926: a row's declared law is a continuous function of its covariates,
    /// everywhere.
    ///
    /// Three paths, each through a point where the nearest-centre ranking is
    /// degenerate: on `(0.2, 0.2 + s)` the second- and third-nearest of three
    /// centres swap at `s = 0`, which is where a centre enters or leaves a
    /// `top_k = 2` mixture; the circumcentre `(0.5, 0.5)` is equidistant from all
    /// three, so every truncated weight there is zero; and the centre of a
    /// regular pentagon is equidistant from all five, the same tie for
    /// `top_k = 4`. Under the floored vanishing rule the largest difference
    /// quotient of `α` and `p̂` on each path must not grow as the step shrinks
    /// tenfold. Under the legacy rule it grows like `1/h` at the swap, which is
    /// what shows the paths do cross one.
    #[test]
    fn local_law_is_continuous_across_swaps_and_ties_2926() {
        let floored = LocalLawMixture::VanishingAtTruncation {
            floor: 1.0e-3,
        };
        let cases = [
            ("rank 2/3 swap, top_k=2", triangle(), [0.2, 0.2], [0.0, 1.0]),
            ("three-way tie, top_k=2", triangle(), [0.5, 0.5], [1.0, 0.37]),
            ("five-way tie, top_k=4", pentagon(), [0.0, 0.0], [1.0, 0.0]),
        ];
        for (label, layout, origin, direction) in &cases {
            let (alpha_coarse, p_coarse) = path_quotients(layout, *origin, *direction, 1e-4, floored);
            let (alpha_fine, p_fine) = path_quotients(layout, *origin, *direction, 1e-5, floored);
            eprintln!(
                "[2926 continuity] {label}: max |Δα|/h h=1e-4 {alpha_coarse:.4} h=1e-5 \
                 {alpha_fine:.4} | max |Δp̂|/h h=1e-4 {p_coarse:.4} h=1e-5 {p_fine:.4}"
            );
            assert!(
                alpha_fine <= 1.1 * alpha_coarse + 1e-6 && p_fine <= 1.1 * p_coarse + 1e-6,
                "{label}: the floored rule's difference quotients must not grow as the step \
                 shrinks: |Δα|/h {alpha_coarse} -> {alpha_fine}, |Δp̂|/h {p_coarse} -> {p_fine}"
            );
        }
        let swap = triangle();
        let (legacy_coarse, _) = path_quotients(
            &swap,
            [0.2, 0.2],
            [0.0, 1.0],
            1e-4,
            LocalLawMixture::NearestNormalized,
        );
        let (legacy_fine, _) = path_quotients(
            &swap,
            [0.2, 0.2],
            [0.0, 1.0],
            1e-5,
            LocalLawMixture::NearestNormalized,
        );
        eprintln!(
            "[2926 continuity] legacy rule at the swap: max |Δα|/h h=1e-4 {legacy_coarse:.1} \
             h=1e-5 {legacy_fine:.1}"
        );
        assert!(
            legacy_fine > 5.0 * legacy_coarse,
            "control: the legacy rule must jump at the swap, or this path does not cross one; \
             |Δα|/h {legacy_coarse} -> {legacy_fine}"
        );
    }

    /// gam#2926: the equal-mass compression's nodes ascend exactly on a tie shared
    /// by several bins. A bin's rounded mean `Σ take·z / Σ take` can land either
    /// side of the tied value, and on the skewed survival fixture that put node 10
    /// one ulp below node 9, which the grid refuses.
    #[test]
    fn a_tie_shared_by_several_bins_gives_ascending_nodes_2926() {
        let tied = -0.709_314_748_167_235_8;
        let mut state = 0x2926_0071_E000_0001_u64;
        let rows = 4000;
        let z: Vec<f64> = (0..rows)
            .map(|row| match row {
                0..400 => -2.0 + 1e-3 * row as f64,
                400..3600 => tied,
                _ => 1.0 + 1e-3 * row as f64,
            })
            .collect();
        let weights: Vec<f64> = (0..rows)
            .map(|_| {
                0.25 + (gam_linalg::utils::splitmix64(&mut state) >> 11) as f64 / (1u64 << 53) as f64
            })
            .collect();
        let grid = build_empirical_law_on_own_axis(
            ArrayView1::from(z.as_slice()),
            ArrayView1::from(weights.as_slice()),
            65,
            "tie test",
        )
        .expect("a tied score has a law");
        for pair in grid.nodes.windows(2) {
            assert!(pair[0] <= pair[1], "nodes out of order: {} then {}", pair[0], pair[1]);
        }
    }

    /// Passes that skip rows end on the contexts and centres of passes that compare every
    /// row with every centre, to the last bit. Few distinct values and repeated starting
    /// centres put rows exactly as far from two centres; the first of them has the row.
    #[test]
    fn skipping_rows_changes_no_context_and_no_centre() {
        let rows = 3000;
        // Covariates, distinct values of each (none: continuous), and centres.
        for (dim, levels, contexts) in [
            (1, Some(9), 5),
            (2, Some(3), 6),
            (2, Some(5), 9),
            (6, Some(4), 24),
            (1, None, 12),
            (5, None, 40),
        ] {
            let mut state = 0x7135_u64;
            let mut unit =
                || (gam_linalg::utils::splitmix64(&mut state) >> 11) as f64 / (1u64 << 53) as f64;
            let points = Array2::from_shape_simple_fn((rows, dim), || match levels {
                Some(levels) => (unit() * f64::from(levels)).floor(),
                None => unit(),
            });
            let weights =
                Array1::from_shape_simple_fn(rows, || if unit() < 0.1 { 0.0 } else { 0.5 + unit() });
            let active: Vec<usize> = (0..rows).filter(|&row| weights[row] > 0.0).collect();
            let start: Vec<Vec<f64>> =
                active[..contexts].iter().map(|&row| points.row(row).to_vec()).collect();

            let mut every = start.clone();
            let mut expected = vec![usize::MAX; active.len()];
            let (mut ties, mut passes) = (0, 0);
            for _ in 0..LOCAL_LAW_MAX_LLOYD_PASSES {
                passes += 1;
                let next: Vec<usize> = active
                    .iter()
                    .map(|&row| {
                        let d2: Vec<f64> = every
                            .iter()
                            .map(|center| squared_distance(points.row(row), center))
                            .collect();
                        let least = d2.iter().copied().fold(f64::INFINITY, f64::min);
                        ties += usize::from(d2.iter().filter(|&&d2| d2 == least).count() > 1);
                        d2.iter().position(|&d2| d2 == least).expect("a nearest centre")
                    })
                    .collect();
                let moved = next != expected;
                expected = next;
                recompute_centers(
                    &points,
                    &weights,
                    &active,
                    expected.iter().copied(),
                    &mut every,
                );
                if !moved {
                    break;
                }
            }
            assert!(passes > 2, "fixture precondition: rows move in {dim} covariates");
            assert!(levels.is_none() || ties > 0, "fixture precondition: ties in {dim} covariates");

            let mut centers = start;
            let found = lloyd(&points, &weights, &active, &mut centers);
            assert_eq!(found, expected, "contexts, {dim} covariates, levels {levels:?}");
            let bits = |centers: &[Vec<f64>]| -> Vec<u64> {
                centers.iter().flatten().map(|x| x.to_bits()).collect()
            };
            assert_eq!(bits(&centers), bits(&every), "centres, {dim} covariates, levels {levels:?}");
        }
    }

    /// gam#2926: a row's combined law carries every node once, strictly
    /// ascending, with the weights of the grids that share it summed, and a
    /// centre whose kernel weight underflowed to zero contributes nothing.
    #[test]
    fn combined_grids_coalesce_shared_nodes_2926() {
        let grids = [
            EmpiricalZGrid::new(vec![-1.0, 0.0, 2.0], vec![0.25, 0.5, 0.25], "first").expect("grid"),
            EmpiricalZGrid::new(vec![-1.0, 1.0, 2.0], vec![0.5, 0.25, 0.25], "second").expect("grid"),
            EmpiricalZGrid::new(vec![5.0, 6.0], vec![0.5, 0.5], "underflowed").expect("grid"),
        ];
        let law = combine_empirical_grids(&grids, &[(1, 0.25), (0, 0.75), (2, 0.0)])
            .expect("combined law");
        assert_eq!(law.nodes, vec![-1.0, 0.0, 1.0, 2.0]);
        assert_eq!(law.weights, vec![0.3125, 0.375, 0.0625, 0.25]);
    }
}
