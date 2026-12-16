use super::*;

/// `AᵀB + BᵀA`, the derivative of `AᵀA` along `B`.
fn gram_derivative(a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
    let cross = a.t().dot(b);
    &cross + &cross.t()
}

/// Makes groups of latent axes orthogonal to each other: with `T` the matrix of `n_eff`
/// rows,
///
/// ```text
///   P(T) = ½ · w · Σ_{g < h} ‖ T[:, group_g]ᵀ T[:, group_h] ‖²_F
/// ```
///
/// Nothing is asked of the axes inside one group. Typical use: one group is anchored to
/// known coordinates, and the others should hold what those do not. `groups` holds every
/// axis exactly once.
#[derive(Debug, Clone)]
pub struct BlockOrthogonalityPenalty {
    pub target: PsiSlice,
    pub groups: Vec<Vec<usize>>,
    /// The strength, times `exp(rho[0])` when `learnable_weight` is set.
    pub weight: f64,
    pub n_eff: usize,
    pub learnable_weight: bool,
}

impl BlockOrthogonalityPenalty {
    #[must_use = "build error must be handled"]
    pub fn new(
        target: PsiSlice,
        groups: Vec<Vec<usize>>,
        weight: f64,
        n_eff: usize,
        learnable_weight: bool,
    ) -> Result<Self, String> {
        let name = "BlockOrthogonalityPenalty";
        let axes = block_axes(name, &target, n_eff, weight)?;
        if groups.len() < 2 {
            return Err(format!("{name} needs at least two groups"));
        }
        require_axis_partition(name, &groups, axes)?;
        Ok(Self {
            target,
            groups,
            weight,
            n_eff,
            learnable_weight,
        })
    }

    /// `gram` with the entries inside each group set to zero.
    fn between_groups(&self, mut gram: Array2<f64>) -> Array2<f64> {
        for group in &self.groups {
            for &a in group {
                for &b in group {
                    gram[[a, b]] = 0.0;
                }
            }
        }
        gram
    }
}

impl AnalyticPenalty for BlockOrthogonalityPenalty {
    fn value(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> f64 {
        let t = as_rows(target, self.n_eff);
        let cross = self.between_groups(t.t().dot(&t));
        // Every pair of groups appears twice in the symmetric matrix.
        0.25 * strength(self.weight, self.learnable_weight, rho) * cross.mapv(|x| x * x).sum()
    }

    fn grad_target(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> Array1<f64> {
        let t = as_rows(target, self.n_eff);
        let grad = t.dot(&self.between_groups(t.t().dot(&t)));
        flatten_matrix(&(grad * strength(self.weight, self.learnable_weight, rho)))
    }

    fn hvp(
        &self,
        target: ArrayView1<'_, f64>,
        rho: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
    ) -> Array1<f64> {
        let (t, v) = (as_rows(target, self.n_eff), as_rows(v, self.n_eff));
        let out = v.dot(&self.between_groups(t.t().dot(&t)))
            + t.dot(&self.between_groups(gram_derivative(&t, &v)));
        flatten_matrix(&(out * strength(self.weight, self.learnable_weight, rho)))
    }

    impl_proportional_grad_rho!();
    impl_one_learnable_weight!();

    fn name(&self) -> &str {
        "block_orthogonality"
    }
}

/// Makes the latent axes orthonormal: `P(T) = ½ · (w / n_eff) · ‖TᵀT − I‖²_F`.
///
/// This fixes the rotation of the axes, which an [`ARDPenalty`] alone leaves free.
#[derive(Debug, Clone)]
pub struct OrthogonalityPenalty {
    pub target: PsiSlice,
    pub latent_dim: usize,
    /// The strength, times `exp(rho[0])` when `learnable_weight` is set.
    pub weight: f64,
    pub n_eff: usize,
    pub learnable_weight: bool,
}

impl OrthogonalityPenalty {
    #[must_use = "build error must be handled"]
    pub fn new(
        target: PsiSlice,
        latent_dim: usize,
        weight: f64,
        n_eff: usize,
        learnable_weight: bool,
    ) -> Result<Self, String> {
        let name = "OrthogonalityPenalty";
        let axes = block_axes(name, &target, n_eff, weight)?;
        if axes != latent_dim {
            return Err(format!("{name}: the target has {axes} axes, not {latent_dim}"));
        }
        if n_eff < latent_dim {
            return Err(format!(
                "{name}: {n_eff} rows cannot have {latent_dim} orthonormal axes"
            ));
        }
        Ok(Self {
            target,
            latent_dim,
            weight,
            n_eff,
            learnable_weight,
        })
    }

    fn scale(&self, rho: ArrayView1<'_, f64>) -> f64 {
        strength(self.weight, self.learnable_weight, rho) / self.n_eff as f64
    }
}

/// `TᵀT − I`.
fn gram_minus_identity(t: &Array2<f64>) -> Array2<f64> {
    t.t().dot(t) - Array2::<f64>::eye(t.ncols())
}

impl AnalyticPenalty for OrthogonalityPenalty {
    fn value(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> f64 {
        let t = as_rows(target, self.n_eff);
        0.5 * self.scale(rho) * gram_minus_identity(&t).mapv(|x| x * x).sum()
    }

    fn grad_target(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> Array1<f64> {
        let t = as_rows(target, self.n_eff);
        flatten_matrix(&(t.dot(&gram_minus_identity(&t)) * (2.0 * self.scale(rho))))
    }

    fn hvp(
        &self,
        target: ArrayView1<'_, f64>,
        rho: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
    ) -> Array1<f64> {
        let (t, v) = (as_rows(target, self.n_eff), as_rows(v, self.n_eff));
        let out = v.dot(&gram_minus_identity(&t)) + t.dot(&gram_derivative(&t, &v));
        flatten_matrix(&(out * (2.0 * self.scale(rho))))
    }

    impl_proportional_grad_rho!();
    impl_one_learnable_weight!();

    fn name(&self) -> &str {
        "orthogonality"
    }
}
