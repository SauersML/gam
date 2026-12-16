use super::*;

/// The two concave alternatives to L¹: both shrink small values as strongly and leave large
/// ones alone. MCP (Zhang 2010) lets the pull fall linearly from the start; SCAD (Fan and Li
/// 2001) keeps it constant up to the strength first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PenaltyConcavity {
    Mcp,
    Scad,
}

/// Concave sparsity on single values: `P(T) = Σ_i p(r_i)` with `r = √(t² + ε²)` and, for
/// strength `λ`,
///
/// ```text
///   p_MCP(r) = λr − (r² − ε²)/(2γ),     r ≤ γλ
///            = γλ²/2 + ε²/(2γ),        r > γλ
/// ```
///
/// SCAD is `λr` up to `λ`, bends over `(λ, γλ]` and is constant beyond. Fan and Li use
/// `γ = 3.7`; `γ → ∞` is the smoothed L¹ of [`SparsityPenalty`]. The second derivative is
/// negative where the pull falls.
#[derive(Debug, Clone)]
pub struct ScadMcpPenalty {
    pub target: PsiSlice,
    /// The strength, times `exp(rho[0])` when `learnable_weight` is set.
    pub weight: f64,
    pub n_eff: usize,
    /// Above 1 for MCP and above 2 for SCAD.
    pub gamma: f64,
    pub smoothing_eps: f64,
    pub variant: PenaltyConcavity,
    pub learnable_weight: bool,
}

impl ScadMcpPenalty {
    #[must_use = "build error must be handled"]
    pub fn new(
        target: PsiSlice,
        weight: f64,
        n_eff: usize,
        gamma: f64,
        smoothing_eps: f64,
        variant: PenaltyConcavity,
        learnable_weight: bool,
    ) -> Result<Self, String> {
        let name = "ScadMcpPenalty";
        block_axes(name, &target, n_eff, weight)?;
        require_positive(name, "smoothing_eps", smoothing_eps)?;
        let least = match variant {
            PenaltyConcavity::Mcp => 1.0,
            PenaltyConcavity::Scad => 2.0,
        };
        if !(gamma.is_finite() && gamma > least) {
            return Err(format!("{name} {variant:?} needs a finite gamma > {least}, got {gamma}"));
        }
        Ok(Self {
            target,
            weight,
            n_eff,
            gamma,
            smoothing_eps,
            variant,
            learnable_weight,
        })
    }

    fn smooth_abs(&self, t: f64) -> f64 {
        (t * t + self.smoothing_eps * self.smoothing_eps).sqrt()
    }

    fn value_one(&self, t: f64, weight: f64) -> f64 {
        let r = self.smooth_abs(t);
        match self.variant {
            PenaltyConcavity::Mcp => {
                let cutoff = self.gamma * weight;
                if r <= cutoff {
                    weight * r
                        - (r * r - self.smoothing_eps * self.smoothing_eps) / (2.0 * self.gamma)
                } else {
                    0.5 * self.gamma * weight * weight
                        + self.smoothing_eps * self.smoothing_eps / (2.0 * self.gamma)
                }
            }
            PenaltyConcavity::Scad => {
                let cutoff1 = weight;
                let cutoff2 = self.gamma * weight;
                if r <= cutoff1 {
                    weight * r
                } else if r <= cutoff2 {
                    (-r * r + 2.0 * self.gamma * weight * r - weight * weight)
                        / (2.0 * (self.gamma - 1.0))
                } else {
                    0.5 * (self.gamma + 1.0) * weight * weight
                }
            }
        }
    }

    fn grad_one(&self, t: f64, weight: f64) -> f64 {
        let r = self.smooth_abs(t);
        match self.variant {
            PenaltyConcavity::Mcp => {
                if r <= self.gamma * weight {
                    weight * t / r - t / self.gamma
                } else {
                    0.0
                }
            }
            PenaltyConcavity::Scad => {
                let denom = self.gamma - 1.0;
                if r <= weight {
                    weight * t / r
                } else if r <= self.gamma * weight {
                    self.gamma * weight * t / (denom * r) - t / denom
                } else {
                    0.0
                }
            }
        }
    }

    fn hess_one(&self, t: f64, weight: f64) -> f64 {
        let r = self.smooth_abs(t);
        let eps2 = self.smoothing_eps * self.smoothing_eps;
        match self.variant {
            PenaltyConcavity::Mcp => {
                if r <= self.gamma * weight {
                    weight * eps2 / (r * r * r) - 1.0 / self.gamma
                } else {
                    0.0
                }
            }
            PenaltyConcavity::Scad => {
                let denom = self.gamma - 1.0;
                if r <= weight {
                    weight * eps2 / (r * r * r)
                } else if r <= self.gamma * weight {
                    self.gamma * weight * eps2 / (denom * r * r * r) - 1.0 / denom
                } else {
                    0.0
                }
            }
        }
    }

    fn grad_log_weight_one(&self, t: f64, weight: f64) -> f64 {
        let r = self.smooth_abs(t);
        let d_p_d_weight = match self.variant {
            PenaltyConcavity::Mcp => {
                if r <= self.gamma * weight {
                    r
                } else {
                    self.gamma * weight
                }
            }
            PenaltyConcavity::Scad => {
                if r <= weight {
                    r
                } else if r <= self.gamma * weight {
                    (self.gamma * r - weight) / (self.gamma - 1.0)
                } else {
                    (self.gamma + 1.0) * weight
                }
            }
        };
        weight * d_p_d_weight
    }
}

impl AnalyticPenalty for ScadMcpPenalty {
    fn value(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> f64 {
        let weight = strength(self.weight, self.learnable_weight, rho);
        target.iter().map(|&t| self.value_one(t, weight)).sum()
    }

    fn grad_target(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> Array1<f64> {
        let weight = strength(self.weight, self.learnable_weight, rho);
        target.mapv(|t| self.grad_one(t, weight))
    }

    fn hvp(
        &self,
        target: ArrayView1<'_, f64>,
        rho: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
    ) -> Array1<f64> {
        let weight = strength(self.weight, self.learnable_weight, rho);
        target.mapv(|t| self.hess_one(t, weight)) * v
    }

    fn grad_rho(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> Array1<f64> {
        if !self.learnable_weight {
            return Array1::zeros(0);
        }
        let weight = strength(self.weight, true, rho);
        let sum: f64 = target.iter().map(|&t| self.grad_log_weight_one(t, weight)).sum();
        Array1::from_elem(1, sum)
    }

    impl_one_learnable_weight!();

    fn name(&self) -> &str {
        "scad_mcp"
    }
}
