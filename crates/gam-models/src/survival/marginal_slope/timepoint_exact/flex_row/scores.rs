//! How a flexible row's gradient moves with the latent scores: with its own, and with the nodes of
//! the finite law that anchors it.
//!
//! The row reads its own score only at its observed indices, with the intercepts at rest. A node
//! `z_k` of the law moves `F(a, x)` by `F_k = ω_k·φ(η)·η_z`, and so the event's `D₁ = ∂F/∂a` by
//! `∂_aF_k`. To the intercept that is the calibration's target moved by `−F_k`, and the row's
//! derivative in the target is `ℓ_q/φ(q)`, without the event's `½q₁²`. Hence
//! ```text
//! ∂ℓ/∂z_k = c·F_k + e·∂_aF_k,    c = −(ℓ_q − [w·d·q₁])/φ(q),    e = w·d/D₁ ,
//! ```
//! and the row's gradient and Hessian already hold `c` and its gradient.

use super::*;

/// A function of the primaries to first order.
struct Linear {
    value: f64,
    gradient: Array1<f64>,
}

/// `η`, `χ = ∂η/∂a` and their derivatives in the score, at one score.
struct AtScore {
    eta: Linear,
    chi: Linear,
    eta_z: Linear,
    chi_z: Linear,
}

/// The coefficients of a gradient in `a`, in `b`, and in `B_j` and `B_j′` of either deviation.
type Chain = [f64; 6];

impl Timepoint {
    /// The index at the score `z`, in the primaries, with `root` the intercept's gradient.
    fn at_score(&self, index: &FlexIndex<'_>, root: &[f64], z: f64) -> Result<AtScore, String> {
        let (s, b) = (index.scale, self.b);
        let u = self.a + b * z;
        let [warp, link] = index.spans(self.a, z);
        let [warps, links] = index.bases(self.a, z)?;
        let [h, h1] = warp.derivatives(z);
        let [w, w1, w2, w3] = link.derivatives(u);
        let warps: Vec<_> = warps.iter().map(|span| span.derivatives::<2>(z)).collect();
        let links: Vec<_> = links.iter().map(|span| span.derivatives::<3>(u)).collect();
        // `link_order` is how often the function differentiates `w` before `B_j`.
        let linear = |value: f64, [by_a, by_b, h0, h1, w0, w1]: Chain, link_order: usize| {
            let mut gradient: Array1<f64> = root.iter().map(|a| by_a * a).collect();
            gradient[self.slope_axis] += by_b;
            let coefficients = warps.iter().map(|basis| h0 * basis[0] + h1 * basis[1]).chain(
                links.iter().map(|basis| w0 * basis[link_order] + w1 * basis[link_order + 1]),
            );
            for (slot, value) in gradient.iter_mut().skip(self.slope_axis + 1).zip(coefficients) {
                *slot += value;
            }
            Linear { value, gradient }
        };
        let (along_a, along_z) = (1.0 + w1, 1.0 + h1 + w1);
        let sb = s * b;
        Ok(AtScore {
            eta: linear(s * (u + b * h + w), [s * along_a, s * (z * along_a + h), sb, 0.0, s, 0.0], 0),
            chi: linear(s * along_a, [s * w2, s * z * w2, 0.0, 0.0, s, 0.0], 1),
            eta_z: linear(
                sb * along_z,
                [sb * w2, s * (along_z + b * z * w2), 0.0, sb, 0.0, sb],
                0,
            ),
            chi_z: linear(sb * w2, [sb * w3, s * (w2 + b * z * w3), 0.0, 0.0, 0.0, sb], 1),
        })
    }
}

/// A flexible row with the index its latent scores move.
pub(crate) struct FlexRowInScores<'a> {
    row: FlexRow,
    deviations: Deviations<'a, TERMS>,
    slope: f64,
}

impl FlexRowInScores<'_> {
    /// `∂∇ℓ/∂z` in the row's own score.
    pub(crate) fn own(&self) -> Result<Array1<f64>, String> {
        let FlexRow { entry, exit, stacks: [entry_stack, exit_stack, chi_stack, ..], .. } = &self.row;
        let index = self.deviations.at_slope(self.slope);
        let mut out = Array1::zeros(exit.primaries);
        let entry = entry.iter().map(|entry| (entry, entry_stack, None));
        for (timepoint, eta_stack, chi_stack) in entry.chain([(exit, exit_stack, Some(chi_stack))]) {
            let root = timepoint.along::<f64>(&[]).root;
            let at = timepoint.at_score(&index, &root, timepoint.observed.nodes[0].z)?;
            let mut add = |f: &Linear, by_z: &Linear, stack: &[f64; 6]| {
                out.scaled_add(stack[2] * by_z.value, &f.gradient);
                out.scaled_add(stack[1], &by_z.gradient);
            };
            add(&at.eta, &at.eta_z, eta_stack);
            if let Some(chi_stack) = chi_stack {
                add(&at.chi, &at.chi_z, chi_stack);
            }
        }
        Ok(out)
    }

    /// Visits `∂∇ℓ/∂z_k` for every node of a finite law, in the law's order: at the entry, then at
    /// the exit.
    pub(crate) fn law_nodes(&self, mut visit: impl FnMut(usize, &Array1<f64>)) -> Result<(), String> {
        let (row, index) = (&self.row, self.deviations.at_slope(self.slope));
        let (gradient, hessian) = (row.gradient(), row.hessian());
        for timepoint in row.entry.iter().chain([&row.exit]) {
            let (axis, q) = (timepoint.q_axis, timepoint.q);
            let TimepointJets { root, density, .. } = timepoint.along::<f64>(&[]);
            let square = if axis == row.q1_axis { row.event } else { 0.0 };
            let by_q = gradient[axis] - square * q;
            let c = -by_q / timepoint.target_density;
            let mut c_x = hessian.row(axis).to_owned();
            c_x[axis] += q * by_q - square;
            c_x /= -timepoint.target_density;
            let [_, e, bend, ..] = if density.is_some() { row.stacks[3] } else { [0.0; 6] };
            let e_x: Array1<f64> = match &density {
                Some(density) => density.gradient.iter().map(|slope| bend * slope).collect(),
                None => Array1::zeros(timepoint.primaries),
            };
            for (k, node) in timepoint.calibration.nodes.iter().enumerate() {
                let AtScore { eta, chi, eta_z, chi_z } =
                    timepoint.at_score(&index, &root, node.z)?;
                // `F_k = ω·φ(η)·η_z` and `∂_aF_k = ω·φ(η)·g`.
                let g = chi_z.value - eta.value * chi.value * eta_z.value;
                let mut out = &c_x * eta_z.value + &e_x * g;
                let turn = chi.value * eta_z.value + eta.value * g;
                out.scaled_add(-c * eta.value * eta_z.value - e * turn, &eta.gradient);
                out.scaled_add(-e * eta.value * eta_z.value, &chi.gradient);
                out.scaled_add(c - e * eta.value * chi.value, &eta_z.gradient);
                out.scaled_add(e, &chi_z.gradient);
                out *= node.density;
                visit(k, &out);
            }
        }
        Ok(())
    }
}

impl SurvivalMarginalSlopeFamily {
    /// [`Self::flex_row`] with the index its latent scores move.
    pub(crate) fn flex_row_in_scores<'a>(
        &'a self,
        row: usize,
        block_states: &'a [ParameterBlockState],
        primary: &FlexPrimarySlices,
        q: [f64; 3],
    ) -> Result<FlexRowInScores<'a>, String> {
        let point = self.flex_row_point(row, block_states, q)?;
        Ok(FlexRowInScores {
            row: self.flex_row_at(row, primary, &point)?,
            deviations: self.flex_deviations(point.beta_h, point.beta_w)?,
            slope: point.slope,
        })
    }
}
