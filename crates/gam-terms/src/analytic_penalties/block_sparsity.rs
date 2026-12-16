use super::*;

/// The group lasso over groups of latent axes: `w · Σ_g √|g| · √(‖T[:, g]‖² + ε²)`.
///
/// It switches whole groups of axes off together, where [`SparsityPenalty`] acts on single
/// values and [`ARDPenalty`] on single axes. The factor `√|g|` counts axes, not rows (Yuan
/// and Lin). `groups` holds every axis exactly once.
#[derive(Debug, Clone)]
pub struct BlockSparsityPenalty {
    pub target: PsiSlice,
    pub groups: Vec<Vec<usize>>,
    /// The strength, times `exp(rho[0])` when `learnable_weight` is set.
    pub weight: f64,
    pub n_eff: usize,
    pub smoothing_eps: f64,
    pub learnable_weight: bool,
}

impl BlockSparsityPenalty {
    #[must_use = "build error must be handled"]
    pub fn new(
        target: PsiSlice,
        groups: Vec<Vec<usize>>,
        weight: f64,
        n_eff: usize,
        smoothing_eps: f64,
        learnable_weight: bool,
    ) -> Result<Self, String> {
        let name = "BlockSparsityPenalty";
        let axes = block_axes(name, &target, n_eff, weight)?;
        require_positive(name, "smoothing_eps", smoothing_eps)?;
        require_axis_partition(name, &groups, axes)?;
        Ok(Self {
            target,
            groups,
            weight,
            n_eff,
            smoothing_eps,
            learnable_weight,
        })
    }

    /// `(√|g|, √(‖T[:, g]‖² + ε²))`.
    fn group_scale_and_norm(&self, t: &Array2<f64>, group: &[usize]) -> (f64, f64) {
        let square: f64 = group.iter().map(|&axis| t.column(axis).dot(&t.column(axis))).sum();
        (
            (group.len() as f64).sqrt(),
            (square + self.smoothing_eps * self.smoothing_eps).sqrt(),
        )
    }
}

impl AnalyticPenalty for BlockSparsityPenalty {
    fn value(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> f64 {
        let t = as_rows(target, self.n_eff);
        let sum: f64 = self
            .groups
            .iter()
            .map(|group| {
                let (scale, norm) = self.group_scale_and_norm(&t, group);
                scale * norm
            })
            .sum();
        strength(self.weight, self.learnable_weight, rho) * sum
    }

    fn grad_target(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> Array1<f64> {
        let mut out = as_rows(target, self.n_eff);
        let weight = strength(self.weight, self.learnable_weight, rho);
        for group in &self.groups {
            let (scale, norm) = self.group_scale_and_norm(&out, group);
            for &axis in group {
                out.column_mut(axis).mapv_inplace(|x| x * weight * scale / norm);
            }
        }
        flatten_matrix(&out)
    }

    fn hvp(
        &self,
        target: ArrayView1<'_, f64>,
        rho: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
    ) -> Array1<f64> {
        let (t, mut out) = (as_rows(target, self.n_eff), as_rows(v, self.n_eff));
        let weight = strength(self.weight, self.learnable_weight, rho);
        for group in &self.groups {
            let (scale, norm) = self.group_scale_and_norm(&t, group);
            let inner: f64 = group.iter().map(|&axis| t.column(axis).dot(&out.column(axis))).sum();
            for &axis in group {
                out.column_mut(axis).zip_mut_with(&t.column(axis), |v, &x| {
                    *v = weight * scale * (*v - x * inner / (norm * norm)) / norm;
                });
            }
        }
        flatten_matrix(&out)
    }

    impl_proportional_grad_rho!();
    impl_one_learnable_weight!();

    fn name(&self) -> &str {
        "block_sparsity"
    }
}
