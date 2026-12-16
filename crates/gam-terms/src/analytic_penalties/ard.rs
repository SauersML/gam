use super::*;

/// Automatic relevance determination: a Gaussian prior of its own precision on every axis,
///
/// ```text
///   P(T) = Σ_j ½ α_j ‖T[:, j]‖² − ½ n_eff log α_j,    α_j = weight · exp(rho[j])
/// ```
///
/// The criterion sends the precision of an axis that the data do not need to its upper
/// face, which removes the axis. That counts dimensions only once something else fixes the
/// rotation of the axes, such as an [`OrthogonalityPenalty`] or an auxiliary prior.
#[derive(Debug, Clone)]
pub struct ARDPenalty {
    pub target: PsiSlice,
    pub latent_dim: usize,
    pub weight: f64,
    /// The number of observations in the normalizer: the rows of the target, unless a caller
    /// has aggregated them.
    pub n_eff: f64,
}

impl ARDPenalty {
    #[must_use]
    pub fn new(target: PsiSlice, latent_dim: usize) -> Self {
        assert!(latent_dim > 0, "ARDPenalty requires latent_dim > 0");
        let n_eff = (target.len() / latent_dim) as f64;
        Self {
            target,
            latent_dim,
            weight: 1.0,
            n_eff,
        }
    }

    fn precisions(&self, rho: ArrayView1<'_, f64>) -> Array1<f64> {
        rho.mapv(|value| validated_learnable_weight(self.weight, value))
    }

    /// `x` with every axis times its precision.
    fn weighted(&self, x: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> Array1<f64> {
        let precisions = self.precisions(rho);
        Array1::from_shape_fn(x.len(), |i| precisions[i % self.latent_dim] * x[i])
    }

    /// `α_j ‖T[:, j]‖²` for every axis.
    fn energies(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> Array1<f64> {
        let mut out = Array1::<f64>::zeros(self.latent_dim);
        for (i, x) in (self.weighted(target, rho) * target).iter().enumerate() {
            out[i % self.latent_dim] += x;
        }
        out
    }
}

impl AnalyticPenalty for ARDPenalty {
    fn validate_rho(&self, rho: ArrayView1<'_, f64>) -> Result<(), String> {
        if rho.len() != self.latent_dim {
            return Err(format!(
                "ARD has {} coordinates, one per latent axis; got {}",
                self.latent_dim,
                rho.len()
            ));
        }
        for &value in rho {
            resolve_learnable_weight(self.weight, value)?;
        }
        Ok(())
    }

    fn rho_coordinate_domains(&self) -> Result<Vec<(f64, f64)>, String> {
        let domain = learnable_weight_coordinate_domain(self.weight)?
            .ok_or_else(|| "ARD base weight must be positive".to_string())?;
        Ok(vec![domain; self.latent_dim])
    }

    fn value(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> f64 {
        0.5 * self.energies(target, rho).sum()
            - 0.5 * self.n_eff * self.precisions(rho).mapv(f64::ln).sum()
    }

    fn grad_target(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> Array1<f64> {
        self.weighted(target, rho)
    }

    fn hvp(
        &self,
        target: ArrayView1<'_, f64>,
        rho: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
    ) -> Array1<f64> {
        assert_eq!(target.len(), v.len(), "hvp dimension mismatch");
        self.weighted(v, rho)
    }

    fn grad_rho(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> Array1<f64> {
        self.energies(target, rho).mapv(|energy| 0.5 * (energy - self.n_eff))
    }

    fn rho_count(&self) -> usize {
        self.latent_dim
    }

    fn name(&self) -> &str {
        "ard"
    }
}
