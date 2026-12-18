//! How the global-empirical latent measure moves with the calibrated score it is built from:
//! `D = ∂node/∂ζ`, for the Murphy–Topel correction of gam#2484.
//!
//! On the conditional location-scale branch `ζ = (z − m̂(C))/√v̂(C)` is compressed into an equal-mass
//! grid ([`build_empirical_z_grid_with_alpha`]), and the row kernel integrates against that grid. A
//! row's log-likelihood depends on its own `ζ_i` and, through the grid, on every other. So
//!
//! ```text
//!   G = ∂(score_β)/∂θ₁ = Σ_j (d score_β / d ζ_j) · (∂ζ_j/∂θ₁)
//! ```
//!
//! needs the TOTAL derivative. Its part across rows is `Σ_b u_b · D_{bj}`, with
//! `u_b = ∂(score_β)/∂node_b` from [`rigid_empirical_score_zeta_channels`] or, with a score warp or a
//! link deviation, [`super::BernoulliMarginalSlopeFamily::flex_score_zeta_channels`], and `D` from
//! [`EmpiricalZGridBuild::node_zeta_vjp`]. The correction then reads one sensitivity matrix
//! `S_eff = S + (U_Q·D)ᵀ`.
//!
//! # `D` in closed form
//!
//! The bins have equal **weight**, so their boundaries do not depend on the values of `ζ`: for a fixed
//! order of the rows the allocation `α` (how much of row `i`'s weight fell into bin `c`) and the grid's
//! weights are constant, and only the nodes move:
//!
//! ```text
//!   raw node   n_c = Σ_i α_{ci} ζ_i / W_c ,   W_c = Σ_i α_{ci}
//!   standardized  x_b = (n_b − μ)/sd ,  μ = Σ_c w_c n_c , sd² = Σ_c w_c (n_c − μ)²
//!
//!   ∂n_c/∂ζ_i = α_{ci}/W_c                        =: A_{ci}
//!   ∂x_b/∂n_c = (1/sd)·[(δ_{bc} − w_c) − x_b·w_c·x_c] =: (1/sd)·M_{bc}
//!   D = (1/sd)·M·A
//! ```
//!
//! (`∂μ/∂n_c = w_c` and, using `Σ_c w_c (n_c − μ) = 0`, `∂sd/∂n_c = w_c·x_c`.) Where the spread lies
//! inside its rounding band the grid is not standardized, and `M = I` without the factor `1/sd`.
//!
//! `M` is a PROJECTION with `M·1 = 0` and `M·x = 0`: shifting or rescaling all `ζ_i` moves no
//! standardized node, so only the SHAPE of a perturbation passes from row to row.
//!
//! The order of the rows is not differentiable, and it matters in one place, where a bin boundary cuts a
//! group of tied rows ([`EmpiricalGridTieStraddle`]). There the build records a refusal.
//!
//! `α`, `W` and `sd` belong to the fit and not to the measure: [`EmpiricalZGrid`] is saved, and two
//! grids with equal nodes and weights are equal whatever rows they came from. They stand beside it in
//! [`EmpiricalZGridBuild`].

use super::{
    EmpiricalZGrid, LatentMeasureKind,
};
use crate::latent_anchor::CalibrationUnit;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

/// A group of rows with one `ζ` whose mass a bin boundary cuts: the only way the compression stops being
/// differentiable in `ζ`.
///
/// Tied rows have no defined order. If all of them fall into one bin, `α` does not depend on it. If a
/// boundary cuts the group, moving one member up through the tie swaps the allocation, and the left and
/// right derivatives of `n_c` differ.
///
/// A yes or no that the sorted pairs `(ζ, w)` decide, without a tolerance on `ζ`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct EmpiricalGridTieStraddle {
    /// The tied `ζ` value.
    pub(crate) value: f64,
    /// How many positive-weight rows share it.
    pub(crate) rows: usize,
    /// Index of the first bin boundary strictly inside the group's mass span.
    pub(crate) boundary: usize,
}

/// The equal-mass grid and what is needed to differentiate it in `ζ`. Only the fit has it: APPLYING the
/// measure needs the grid alone, which is all that is saved.
#[derive(Clone, Debug)]
pub(crate) struct EmpiricalZGridBuild {
    /// The measure itself.
    pub(crate) grid: EmpiricalZGrid,
    /// The allocation `α` as `(emitted node index, ORIGINAL row index, mass)`.
    ///
    /// A bin of weight zero is not emitted, so there can be fewer nodes than requested. The builder
    /// drops rows of weight zero and sorts the others, so the original row has to be recorded here. A
    /// row heavier than a bin fills several of them: `nnz(α) ≤ n + m − 1`.
    pub(crate) alpha: Vec<(usize, usize, f64)>,
    /// `W_c = Σ_i α_{ci}`, the UNNORMALIZED mass of each node.
    pub(crate) bin_mass: Vec<f64>,
    /// The `sd` the nodes were divided by, or `None` where [`recenter_rescale_empirical_grid`] left them
    /// as they are. The grid does not show it: its nodes have standard deviation 1.
    pub(crate) standardization_sd: Option<f64>,
    /// The number of rows of `ζ`, the width of `D`. Rows of weight zero count; their columns are zero.
    pub(crate) n_rows: usize,
    /// `Some` when the grid is not differentiable in `ζ`. Only `D` is refused then, not the fit.
    pub(crate) tie_straddle: Option<EmpiricalGridTieStraddle>,
    /// The upper edge of each bin in FILL order: the `ζ` of the last row that went into it, which is also
    /// the lower edge of the next. [`Self::node_sampling_influence`] clamps to them.
    pub(crate) fill_breaks: Vec<f64>,
    /// The node of each bin in fill order. The nodes are sorted after the fill (gam#2926), so the two
    /// orders can differ on a tie.
    pub(crate) fill_to_node: Vec<usize>,
    /// The `ζ` and weight of every row, also those of weight zero: the empirical law whose sampling error
    /// the grid inherits.
    pub(crate) row_zeta: Vec<f64>,
    pub(crate) row_weight: Vec<f64>,
    /// `W = Σ_i w_i` over the positive-weight rows.
    pub(crate) total_weight: f64,
}

impl EmpiricalZGridBuild {
    /// `Dᵀ·V` for an `m × p` matrix `V`: row `i` is `Σ_b V_{b·}·D_{bi}`. With `V = U_Qᵀ` it is what the
    /// other rows add to the sensitivity matrix.
    ///
    /// [`Self::raw_node_adjoint`] costs `O(m·p)`, and `Aᵀ` is a scatter through `α` in `O(nnz(α)·p)`.
    ///
    /// An error when the build recorded a tie at a boundary: there is no derivative then.
    pub(crate) fn node_zeta_vjp(&self, v: ArrayView2<'_, f64>) -> Result<Array2<f64>, String> {
        if let Some(tie) = self.tie_straddle.as_ref() {
            return Err(format!(
                "the empirical latent measure is not differentiable in the calibrated score: {} \
                 rows are tied at ζ = {:.6} and equal-mass bin boundary {} cuts the tied group, so \
                 the allocation depends on an order the data does not define and the left and \
                 right derivatives of the grid nodes differ",
                tie.rows, tie.value, tie.boundary
            ));
        }
        let p = v.ncols();
        let mt_v = self.raw_node_adjoint(v)?;
        // Row i collects (α_{ci}/W_c)·(Mᵀ V)_{c·} from every bin it touched.
        let mut out = Array2::<f64>::zeros((self.n_rows, p));
        for &(node, row, mass) in &self.alpha {
            let w_bin = self.bin_mass[node];
            if !(w_bin.is_finite() && w_bin > 0.0) {
                return Err(format!(
                    "empirical grid node-sensitivity VJP: bin {node} has non-positive mass {w_bin}"
                ));
            }
            let scale = mass / w_bin;
            if scale == 0.0 {
                continue;
            }
            for j in 0..p {
                out[[row, j]] += scale * mt_v[[node, j]];
            }
        }
        Ok(out)
    }

    /// `(1/sd)·Mᵀ·V`: carries an adjoint `V` (`m × p`) of the STANDARDIZED nodes back to the RAW bin means
    /// `n_c`.
    ///
    /// With `M_{bc} = (δ_{bc} − w_c) − x_b·w_c·x_c`,
    /// `(Mᵀ V)_{c·} = V_{c·} − w_c·Σ_b V_{b·} − w_c·x_c·Σ_b x_b·V_{b·}`; the identity where the grid was
    /// not standardized.
    fn raw_node_adjoint(&self, v: ArrayView2<'_, f64>) -> Result<Array2<f64>, String> {
        let m = self.grid.nodes.len();
        if v.nrows() != m {
            return Err(format!(
                "empirical grid node-sensitivity VJP expects {m} node rows, got {}",
                v.nrows()
            ));
        }
        let p = v.ncols();
        let mut mt_v = v.to_owned();
        if let Some(sd) = self.standardization_sd {
            let mut sum_v = vec![0.0_f64; p];
            let mut sum_xv = vec![0.0_f64; p];
            for b in 0..m {
                let x_b = self.grid.nodes[b];
                for j in 0..p {
                    sum_v[j] += v[[b, j]];
                    sum_xv[j] += x_b * v[[b, j]];
                }
            }
            let inv_sd = 1.0 / sd;
            for c in 0..m {
                let w_c = self.grid.weights[c];
                let x_c = self.grid.nodes[c];
                for j in 0..p {
                    mt_v[[c, j]] = inv_sd * (v[[c, j]] - w_c * sum_v[j] - w_c * x_c * sum_xv[j]);
                }
            }
        }
        Ok(mt_v)
    }

    /// What the grid's OWN sampling error adds, row by row, to the quantity whose node adjoint is `V`
    /// (`m × p`), with every row's `ζ` held fixed (gam#3452).
    ///
    /// [`Self::node_zeta_vjp`] carries rows that MOVE because `θ₁` does. This is the other half: also at
    /// the true `θ₁` the grid is built from `n` draws of the latent law, so each raw node is an
    /// L-estimator, a trimmed mean of the empirical quantile function, whose error is a function of the
    /// same `ζ_i`. Bin `c` spans the mass `π_c = W_c/W` between the quantiles `Q_{c−1}` and `Q_c`, so
    ///
    /// ```text
    ///   n_c = (1/π_c)·∫_{slice c} F⁻¹(u) du
    ///   IF_{n_c}(t) = [clamp(t, Q_{c−1}, Q_c) − E_F clamp(ζ, Q_{c−1}, Q_c)] / π_c
    /// ```
    ///
    /// (an observation moves the mean of its own slice, and of another one only the quantiles that bound
    /// it). Row `i` contributes `(w_i/W)·IF(ζ_i)` through the adjoint `(1/sd)·Mᵀ·V`, centred under the
    /// empirical law, so that the rows sum to zero.
    ///
    /// `O(n·log(m) + n·p + m·p)`: with `r_c = (Mᵀ V)_{c·}/(sd·π_c)` and `t` in bin `k`,
    /// `Σ_c clamp_c(t)·r_c = Σ_{c<k} Q_c r_c + t·r_k + Σ_{c>k} Q_{c−1} r_c`. The edges that the first and
    /// the last bin lack only meet `t` itself. `clamp` is continuous, so a `t` equal to a break may be
    /// taken into either bin.
    pub(crate) fn node_sampling_influence(
        &self,
        v: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        let raw = self.raw_node_adjoint(v)?;
        let p = raw.ncols();
        let bins = self.fill_breaks.len();
        if self.fill_to_node.len() != bins || bins != self.grid.nodes.len() {
            return Err(format!(
                "empirical grid sampling influence: {bins} fill-order breaks, {} fill-order \
                 nodes, {} emitted nodes",
                self.fill_to_node.len(),
                self.grid.nodes.len()
            ));
        }
        if self.row_zeta.len() != self.n_rows || self.row_weight.len() != self.n_rows {
            return Err(format!(
                "empirical grid sampling influence: {} rows recorded, {} ζ values, {} weights",
                self.n_rows,
                self.row_zeta.len(),
                self.row_weight.len()
            ));
        }
        let total = self.total_weight;
        if !(total.is_finite() && total > 0.0) {
            return Err(format!(
                "empirical grid sampling influence: total weight {total} is not positive"
            ));
        }
        // r_c in fill order.
        let mut r = Array2::<f64>::zeros((bins, p));
        for (fill, &node) in self.fill_to_node.iter().enumerate() {
            let mass = self.bin_mass[node];
            if !(mass.is_finite() && mass > 0.0) {
                return Err(format!(
                    "empirical grid sampling influence: bin {node} has non-positive mass {mass}"
                ));
            }
            let inv_pi = total / mass;
            for j in 0..p {
                r[[fill, j]] = raw[[node, j]] * inv_pi;
            }
        }
        // prefix[k] = Σ_{c<k} Q_c r_c,  suffix[k] = Σ_{c>k} Q_{c−1} r_c.
        let mut prefix = Array2::<f64>::zeros((bins, p));
        for k in 1..bins {
            for j in 0..p {
                prefix[[k, j]] = prefix[[k - 1, j]] + self.fill_breaks[k - 1] * r[[k - 1, j]];
            }
        }
        let mut suffix = Array2::<f64>::zeros((bins, p));
        for k in (0..bins.saturating_sub(1)).rev() {
            for j in 0..p {
                suffix[[k, j]] = suffix[[k + 1, j]] + self.fill_breaks[k] * r[[k + 1, j]];
            }
        }
        // The last break is the sample's maximum and bounds no other bin.
        let interior = &self.fill_breaks[..bins - 1];
        let mut out = Array2::<f64>::zeros((self.n_rows, p));
        let mut mean = vec![0.0_f64; p];
        for i in 0..self.n_rows {
            let weight = self.row_weight[i];
            if weight == 0.0 {
                continue;
            }
            let t = self.row_zeta[i];
            let k = interior.partition_point(|&q| q < t);
            let share = weight / total;
            for j in 0..p {
                let h = prefix[[k, j]] + t * r[[k, j]] + suffix[[k, j]];
                out[[i, j]] = share * h;
                mean[j] += share * h;
            }
        }
        // Center under the empirical law: IF(t) − E_F̂ IF, scaled by w_i/W.
        for i in 0..self.n_rows {
            let share = self.row_weight[i] / total;
            if share == 0.0 {
                continue;
            }
            for j in 0..p {
                out[[i, j]] -= share * mean[j];
            }
        }
        if out.iter().any(|value| !value.is_finite()) {
            return Err("empirical grid sampling influence is non-finite".to_string());
        }
        Ok(out)
    }
}

/// Compresses `(z, weights)` into at most `grid_size` nodes of equal mass and records the allocation that
/// makes the result differentiable. The ONLY builder, so what a fit integrates against is what the
/// correction differentiates.
pub(crate) fn build_empirical_z_grid_with_alpha(
    z: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    grid_size: usize,
    context: &str,
) -> Result<EmpiricalZGridBuild, String> {
    if grid_size < 3 {
        return Err(format!(
            "empirical latent measure grid_size must be at least 3, got {grid_size}"
        ));
    }
    if z.len() != weights.len() {
        return Err(format!(
            "{context} length mismatch: z={}, weights={}",
            z.len(),
            weights.len()
        ));
    }
    // `(ζ, weight, ORIGINAL row)`, sorted by `ζ` alone.
    let mut pairs = Vec::<(f64, f64, usize)>::with_capacity(z.len());
    for (idx, (&zi, &wi)) in z.iter().zip(weights.iter()).enumerate() {
        if !zi.is_finite() {
            return Err(format!(
                "{context} z value at row {idx} is non-finite ({zi})"
            ));
        }
        if !(wi.is_finite() && wi >= 0.0) {
            return Err(format!(
                "{context} weight at row {idx} must be finite and non-negative, got {wi}"
            ));
        }
        if wi > 0.0 {
            pairs.push((zi, wi, idx));
        }
    }
    if pairs.len() < 2 {
        return Err(format!(
            "{context} requires at least two positive-weight rows"
        ));
    }
    pairs.sort_by(|left, right| {
        left.0
            .partial_cmp(&right.0)
            .expect("validated empirical latent z values are finite")
    });
    let total_weight = pairs.iter().map(|(_, weight, _)| *weight).sum::<f64>();
    if !(total_weight.is_finite() && total_weight > 0.0) {
        return Err(format!("{context} requires positive finite total weight"));
    }

    let m = grid_size.min(pairs.len());
    let mut nodes = Vec::with_capacity(m);
    let mut out_weights = Vec::with_capacity(m);
    let mut bin_mass = Vec::with_capacity(m);
    let mut alpha = Vec::<(usize, usize, f64)>::with_capacity(pairs.len() + m);
    let mut fill_breaks = Vec::<f64>::with_capacity(m);
    let bin_weight_target = total_weight / (m as f64);
    let mut cursor = 0usize;
    let mut remaining = pairs[0].1;
    for _ in 0..m {
        let mut need = bin_weight_target;
        let mut bin_weight = 0.0;
        let mut bin_sum = 0.0;
        // Held aside: the bin's node has no index before it is known to have weight.
        let mut bin_alpha = Vec::<(usize, f64)>::new();
        let mut last_zeta = f64::NAN;
        // `need` loses one rounded subtraction per pair it takes, and a pair's `remaining` one per bin it
        // feeds. A residual inside that band counts as filled, or the cursor would spin on round-off.
        let need_band = gam_linalg::roundoff::accumulation_growth(pairs.len() + 1) * bin_weight_target;
        while need > need_band && cursor < pairs.len() {
            let take = remaining.min(need);
            bin_sum += take * pairs[cursor].0;
            bin_weight += take;
            bin_alpha.push((pairs[cursor].2, take));
            last_zeta = pairs[cursor].0;
            need -= take;
            remaining -= take;
            if remaining <= gam_linalg::roundoff::accumulation_growth(m + 1) * pairs[cursor].1 {
                cursor += 1;
                if cursor < pairs.len() {
                    remaining = pairs[cursor].1;
                }
            }
        }
        if bin_weight > 0.0 {
            let node_index = nodes.len();
            nodes.push(bin_sum / bin_weight);
            out_weights.push(bin_weight / total_weight);
            bin_mass.push(bin_weight);
            fill_breaks.push(last_zeta);
            for (row, take) in bin_alpha {
                alpha.push((node_index, row, take));
            }
        }
    }
    // The bins fill in ascending order of the score, but two bins that share a tie can have rounded means
    // in the wrong order, which the grid refuses (gam#2926). The nodes are sorted once, with their
    // weights, masses and allocations.
    let mut order: Vec<usize> = (0..nodes.len()).collect();
    order.sort_by(|&left, &right| nodes[left].total_cmp(&nodes[right]));
    let mut position_of = vec![0usize; order.len()];
    for (position, &node) in order.iter().enumerate() {
        position_of[node] = position;
    }
    nodes = order.iter().map(|&node| nodes[node]).collect();
    out_weights = order.iter().map(|&node| out_weights[node]).collect();
    bin_mass = order.iter().map(|&node| bin_mass[node]).collect();
    for entry in &mut alpha {
        entry.0 = position_of[entry.0];
    }
    if nodes.len() < 2 {
        return Err(format!(
            "{context} compression produced fewer than two nodes"
        ));
    }
    let standardization = recenter_rescale_empirical_grid(&mut nodes, &out_weights);
    let total = out_weights.iter().sum::<f64>();
    if total.is_finite() && total > 0.0 {
        for weight in &mut out_weights {
            *weight /= total;
        }
    }
    let tie_straddle = detect_tie_straddle(&pairs, total_weight, m);
    Ok(EmpiricalZGridBuild {
        grid: EmpiricalZGrid::new(nodes, out_weights, context)?,
        alpha,
        bin_mass,
        standardization_sd: standardization.map(|(_, sd)| sd),
        n_rows: z.len(),
        tie_straddle,
        fill_breaks,
        fill_to_node: position_of,
        row_zeta: z.to_vec(),
        row_weight: weights.to_vec(),
        total_weight,
    })
}

/// Moves the nodes to weighted mean 0 and standard deviation 1 and returns the `(mean, sd)` it used.
/// `None`, and nothing moves, where the spread lies inside the rounding band `γ_{n+1}·max|node|` of the
/// weighted mean.
pub(crate) fn recenter_rescale_empirical_grid(
    nodes: &mut [f64],
    weights: &[f64],
) -> Option<(f64, f64)> {
    let total = weights.iter().sum::<f64>();
    if !(total.is_finite() && total > 0.0) {
        return None;
    }
    let mean = nodes
        .iter()
        .zip(weights.iter())
        .map(|(&node, &weight)| weight * node)
        .sum::<f64>()
        / total;
    let var = nodes
        .iter()
        .zip(weights.iter())
        .map(|(&node, &weight)| weight * (node - mean).powi(2))
        .sum::<f64>()
        / total;
    let sd = var.sqrt();
    let magnitude = nodes.iter().fold(0.0_f64, |acc, node| acc.max(node.abs()));
    if sd.is_finite()
        && sd > gam_linalg::roundoff::accumulation_growth(nodes.len() + 1) * magnitude
    {
        for node in nodes {
            *node = (*node - mean) / sd;
        }
        Some((mean, sd))
    } else {
        None
    }
}

/// The first group of tied `ζ` that a bin boundary cuts, if any.
///
/// The boundaries lie at `k·total/m` for `k = 1..m−1`. One that meets the edge of a row to within the
/// rounding band of the fill loop counts as outside, because that loop takes the bin for full there.
fn detect_tie_straddle(
    pairs: &[(f64, f64, usize)],
    total_weight: f64,
    m: usize,
) -> Option<EmpiricalGridTieStraddle> {
    let bin_weight_target = total_weight / (m as f64);
    let edge_tol = gam_linalg::roundoff::accumulation_growth(pairs.len() + 1) * bin_weight_target;
    let mut cumulative = 0.0_f64;
    let mut index = 0usize;
    while index < pairs.len() {
        let value = pairs[index].0;
        let start = cumulative;
        let mut end = cumulative;
        let mut run = 0usize;
        while index < pairs.len() && pairs[index].0 == value {
            end += pairs[index].1;
            run += 1;
            index += 1;
        }
        cumulative = end;
        if run < 2 {
            continue;
        }
        // Boundaries strictly inside (start, end).
        let first = ((start + edge_tol) / bin_weight_target).floor() as i64 + 1;
        let last = ((end - edge_tol) / bin_weight_target).ceil() as i64 - 1;
        for boundary in first.max(1)..=last.min(m as i64 - 1) {
            let position = (boundary as f64) * bin_weight_target;
            if position > start + edge_tol && position < end - edge_tol {
                return Some(EmpiricalGridTieStraddle {
                    value,
                    rows: run,
                    boundary: boundary as usize,
                });
            }
        }
    }
    None
}


/// The two ways the score of a fit depends on `ζ`:
///
/// ```text
///   d score_β / d ζ_j  =  s_j  +  Σ_b u_b · D_{bj}
///   S_eff              =  S    +  Dᵀ·U_Qᵀ
/// ```
pub(crate) struct ScoreZetaChannels {
    /// `S` (`n × p_β`): `∂score_β,i/∂ζ_i` with the grid held fixed. NOT that of the closed form
    /// ([`super::gradient_paths::rigid_standard_normal_score_zeta_sensitivity`]): the index of a rigid
    /// empirical row is `a(m, g) + s·g·ζ_i` around a solved intercept, not `q·√(1+(s·g)²) + s·g·ζ_i`.
    pub(crate) direct: Array2<f64>,
    /// `U_Qᵀ` (`m × p_β`): `∂score_β/∂node_b` summed over ALL rows. A standard normal law has none
    /// (`m = 0`), because it is no statistic of the sample.
    pub(crate) node: Array2<f64>,
}

/// Both channels of the rigid empirical-grid kernel in one pass, because they share each row's solve for
/// the intercept.
///
/// With the solved intercept `a`, the nodes `x_b` and their weights `π_b`, the probit frailty scale `s`
/// and `η_b = a + s·g·x_b`, the calibration is
///
/// ```text
///   F(a; m, g, x) = Σ_b π_b Φ(η_b) − μ(m) = 0
/// ```
///
/// so, with `Ψ_p = Σ_b π_b Φ^{(p)}(η_b)` and `Ξ_p = Σ_b π_b Φ^{(p)}(η_b)·(s x_b)`,
///
/// ```text
///   a_m   =  μ'(m)/Ψ_1              a_g = −Ξ_1/Ψ_1
///   a_x_b = −s·g·π_b Φ'(η_b)/Ψ_1
/// ```
///
/// (as it must be, `Σ_b a_x_b = −s·g`, and zero at `g = 0`). Differentiated once more, through `a` and
/// through the explicit `x_b`:
///
/// ```text
///   dΨ_1/dx_b = Ψ_2·a_x_b + s·g·π_b Φ''(η_b)
///   dΞ_1/dx_b = Ξ_2·a_x_b + s·g·π_b Φ''(η_b)·(s x_b) + s·π_b Φ'(η_b)
///   a_{m,x_b} = −a_m·(dΨ_1/dx_b)/Ψ_1
///   a_{g,x_b} = −[dΞ_1/dx_b + a_g·(dΨ_1/dx_b)]/Ψ_1
/// ```
///
/// The row's index is `e = a(m, g) + s·g·ζ_i`, so `e_m = a_m`, `e_g = a_g + s·ζ_i`, `e_{x_b} = a_{x_b}`,
/// `e_ζ = s·g`, `e_{m,ζ} = 0`, `e_{g,ζ} = s`, and the `e_{θ,x_b}` are the intercept's own. With
/// `ℓ = −w·log Φ(σ·e)` and `k = [ℓ, ℓ', ℓ'']`
/// ([`super::gradient_paths::signed_probit_neglog_unary_stack`], with the row weight and the NEGATION),
///
/// ```text
///   ∂²(log L)/∂θ∂u = −k₂·e_θ·e_u − σ·k₁·e_{θ,u}      u ∈ {ζ_i, x_b}
/// ```
///
/// is what this function evaluates and contracts through the rows of the designs. The sign is that of the
/// LOG-LIKELIHOOD, as in [`super::gradient_paths::rigid_standard_normal_mixed_z_sensitivity`] (#1131), so
/// that `Vb·G = +∂β̂/∂θ₁`.
///
/// It costs one solve and one pass over the nodes per row, then two products of `n × m` with `n × p`.
pub(crate) fn rigid_empirical_score_zeta_channels(
    base_link: &gam_problem::InverseLink,
    marginal_eta: &Array1<f64>,
    slope_eta: &Array1<f64>,
    zeta: &Array1<f64>,
    y: &Array1<f64>,
    weights: &Array1<f64>,
    probit_scale: f64,
    grid: &EmpiricalZGrid,
    marginal_design: ArrayView2<'_, f64>,
    slope_design: ArrayView2<'_, f64>,
    p_beta: usize,
) -> Result<ScoreZetaChannels, String> {
    let n = marginal_eta.len();
    let p_m = marginal_design.ncols();
    let r = slope_design.ncols();
    if slope_eta.len() != n
        || zeta.len() != n
        || y.len() != n
        || weights.len() != n
        || marginal_design.nrows() != n
        || slope_design.nrows() != n
    {
        return Err(format!(
            "empirical score_zeta channels row mismatch: marginal_eta={n}, slope_eta={}, zeta={}, \
             y={}, weights={}, marginal_design rows={}, slope_design rows={}",
            slope_eta.len(),
            zeta.len(),
            y.len(),
            weights.len(),
            marginal_design.nrows(),
            slope_design.nrows()
        ));
    }
    if p_m + r != p_beta {
        return Err(format!(
            "empirical score_zeta channels width mismatch: marginal({p_m}) + slope({r}) != \
             p_beta({p_beta})"
        ));
    }
    let m = grid.nodes.len();
    let s = probit_scale;

    let mut direct = Array2::<f64>::zeros((n, p_beta));
    // Two `n × m` blocks, so that the contraction into `U_Qᵀ` is two matrix products.
    let mut node_coeff_marginal = Array2::<f64>::zeros((n, m));
    let mut node_coeff_slope = Array2::<f64>::zeros((n, m));

    let mut phi1 = vec![0.0_f64; m];
    let mut phi2 = vec![0.0_f64; m];
    for i in 0..n {
        let marginal = super::family::bernoulli_marginal_link_map(base_link, marginal_eta[i])?;
        let g = slope_eta[i];
        let a = super::gradient_paths::empirical_intercept(
            marginal.q,
            g,
            s,
            &grid.nodes,
            &grid.weights,
        )?;
        let observed_slope = s * g;
        // The constraint in the unit `N = Φ(−|q|)`, as the flexible row program has it (gam#3639). All
        // that follows are ratios of `Ψ`, `Ξ`, `φ` and `μ′`, which the unit leaves unchanged, and it
        // keeps each density of order `|q|` where `φ` and `μ′` both underflow, past `|q| ≈ 37.5`.
        let unit = CalibrationUnit::new(marginal.q);

        // `Φ' = φ` and `Φ'' = −η·φ` over `N`, from the stack that the flexible row program uses.
        let (mut psi1, mut psi2, mut xi1, mut xi2) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for b in 0..m {
            let node = grid.nodes[b];
            let pi = grid.weights[b];
            let eta_b = a + observed_slope * node;
            let stack = unit.cdf_stack(eta_b);
            let d1 = pi * stack[1];
            let d2 = pi * stack[2];
            phi1[b] = d1;
            phi2[b] = d2;
            psi1 += d1;
            psi2 += d2;
            xi1 += d1 * (s * node);
            xi2 += d2 * (s * node);
        }
        if !(psi1.is_finite() && psi1 > 0.0) {
            return Err(format!(
                "empirical score_zeta channels: non-positive calibration Jacobian Ψ₁={psi1} at \
                 row {i}"
            ));
        }
        let a_m = unit.density(marginal.q) / psi1;
        let a_g = -xi1 / psi1;

        // `k` has the row weight and the negation, so `w·σ·L' = −σ·k₁` and `w·L'' = −k₂`.
        let sigma = 2.0 * y[i] - 1.0;
        let e = a + observed_slope * zeta[i];
        let k = super::gradient_paths::signed_probit_neglog_unary_stack(sigma * e, weights[i]);
        if !(k[1].is_finite() && k[2].is_finite()) {
            return Err(format!(
                "empirical score_zeta channels: non-finite signed-probit stack at row {i}"
            ));
        }
        let e_m = a_m;
        let e_g = a_g + s * zeta[i];

        // Direct channel: e_ζ = s·g, e_{m,ζ} = 0, e_{g,ζ} = s.
        let direct_m = -k[2] * e_m * observed_slope;
        let direct_g = -k[2] * e_g * observed_slope - sigma * k[1] * s;
        if direct_m != 0.0 {
            for (j, &x) in marginal_design.row(i).iter().enumerate() {
                direct[[i, j]] = direct_m * x;
            }
        }
        if direct_g != 0.0 {
            for (j, &x) in slope_design.row(i).iter().enumerate() {
                direct[[i, p_m + j]] = direct_g * x;
            }
        }

        // Node channel.
        for b in 0..m {
            let a_xb = -observed_slope * phi1[b] / psi1;
            let d_psi1 = psi2 * a_xb + observed_slope * phi2[b];
            let d_xi1 = xi2 * a_xb + observed_slope * phi2[b] * (s * grid.nodes[b]) + s * phi1[b];
            let a_m_xb = -a_m * d_psi1 / psi1;
            let a_g_xb = -(d_xi1 + a_g * d_psi1) / psi1;
            node_coeff_marginal[[i, b]] = -k[2] * e_m * a_xb - sigma * k[1] * a_m_xb;
            node_coeff_slope[[i, b]] = -k[2] * e_g * a_xb - sigma * k[1] * a_g_xb;
        }
    }

    // `U_Qᵀ[b, ·] = Σ_i coeff[i, b]·design.row(i)`.
    let node_marginal =
        gam_linalg::faer_ndarray::fast_atb(&node_coeff_marginal.view(), &marginal_design);
    let node_slope =
        gam_linalg::faer_ndarray::fast_atb(&node_coeff_slope.view(), &slope_design);
    let mut node = Array2::<f64>::zeros((m, p_beta));
    node.slice_mut(ndarray::s![.., ..p_m])
        .assign(&node_marginal);
    node.slice_mut(ndarray::s![.., p_m..])
        .assign(&node_slope);

    if !direct.iter().all(|v| v.is_finite()) || !node.iter().all(|v| v.is_finite()) {
        return Err("empirical score_zeta channels produced a non-finite sensitivity".to_string());
    }
    Ok(ScoreZetaChannels { direct, node })
}


/// How the correction of gam#2484 gets the sensitivity of the score to `ζ` under the fit's measure. A
/// value and no branch in the fit, so that each case can be tested without one.
pub(crate) enum EmpiricalGeneratedRegressorChannel<'a> {
    /// `StandardNormal`: the mixed derivative of the closed form, local in the row.
    ClosedForm,
    /// A global-empirical measure with a differentiable record: the empirical kernel's own derivative,
    /// and that of the other rows through this record.
    Empirical(&'a EmpiricalZGridBuild),
    /// None. The covariance is withheld, and the reason names the measure or the property of the data.
    Unavailable {
        latent_measure: String,
        unavailable_channel: String,
    },
}

/// Classify the measure the fit ended up with.
pub(crate) fn classify_empirical_generated_regressor_channel<'a>(
    latent_measure: &LatentMeasureKind,
    build: Option<&'a EmpiricalZGridBuild>,
) -> EmpiricalGeneratedRegressorChannel<'a> {
    match latent_measure {
        LatentMeasureKind::StandardNormal => EmpiricalGeneratedRegressorChannel::ClosedForm,
        LatentMeasureKind::LocalEmpirical { .. } => {
            EmpiricalGeneratedRegressorChannel::Unavailable {
                latent_measure: "local-empirical".to_string(),
                unavailable_channel:
                    "a per-row local-empirical measure carries no fit-time build record: it is \
                     only produced by deserializing a saved model, never by the latent-measure \
                     gate, so the equal-mass allocation behind its nodes is not known"
                        .to_string(),
            }
        }
        LatentMeasureKind::GlobalEmpirical { .. } => match build {
            None => EmpiricalGeneratedRegressorChannel::Unavailable {
                latent_measure: "global-empirical".to_string(),
                unavailable_channel:
                    "the global-empirical measure reached the covariance seam with no build \
                     record, so the equal-mass allocation it was compressed with is unknown"
                        .to_string(),
            },
            Some(build) => match build.tie_straddle.as_ref() {
                Some(tie) => EmpiricalGeneratedRegressorChannel::Unavailable {
                    latent_measure: "global-empirical".to_string(),
                    unavailable_channel: format!(
                        "the equal-mass compression is not differentiable in the calibrated \
                         score on this data: {} rows are tied at ζ = {:.6} and bin boundary {} \
                         cuts the tied group, so which member lands in which bin is an order the \
                         data does not define and the left and right derivatives of the grid \
                         nodes genuinely differ",
                        tie.rows, tie.value, tie.boundary
                    ),
                },
                None => EmpiricalGeneratedRegressorChannel::Empirical(build),
            },
        },
    }
}

#[cfg(test)]
mod tests;
