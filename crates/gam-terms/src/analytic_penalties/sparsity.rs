use super::*;
use gam_problem::{LOG_STRENGTH_MAX, LOG_STRENGTH_MIN, checked_exp_log_strength};

/// The shape of a [`SparsityPenalty`].
///
/// * `SmoothedL1 { eps }` is `Σ √(x² + ε²)`.
/// * `Hoyer` is `(‖x‖₁/‖x‖₂ − 1)/(√n − 1)`: 0 for one non-zero value, 1 for values of equal
///   size, whatever the scale of `x`. Its Hessian is dense and indefinite.
/// * `Log { delta }` is `Σ log(1 + x²/δ²)`, which is concave beyond `|x| = δ`.
#[derive(Debug, Clone, Copy)]
pub enum SparsityKind {
    SmoothedL1 { eps: f64 },
    Hoyer,
    Log { delta: f64 },
}

/// Favours few non-zero values.
///
/// The value is the negative log density of a prior only up to the normalizer
/// `Z(λ, ε) = ∫ exp(−λ·σ(x)) dx`. Without `log Z` the criterion has no interior optimum in
/// the strength or the smoothing: it would walk to a face and switch the penalty off (#4291).
/// So both are fixed unless the caller asks, and asking needs a normalizer:
///
/// * `SmoothedL1` has `Z = 2ε·K₁(λε)` ([`smoothed_laplace_log_partition`]), which the value and
///   `grad_rho` then carry.
/// * `Hoyer` is bounded, so the integral diverges.
/// * `Log` has `δ√π·Γ(λ − ½)/Γ(λ)` for `λ > ½`, which is not implemented.
#[derive(Debug, Clone)]
pub struct SparsityPenalty {
    pub kind: SparsityKind,
    pub weight: f64,
    /// `rho[0]` is then the logarithm of a factor on `weight`.
    learnable_weight: bool,
    /// The last coordinate is then `log ε`.
    learnable_smoothing: bool,
}

/// `(‖x‖₁, ‖x‖₂, √n − 1)`.
fn hoyer_norms(x: ArrayView1<'_, f64>) -> (f64, f64, f64) {
    assert!(x.len() > 1, "Hoyer sparsity needs more than one value");
    let l1 = x.iter().map(|value| value.abs()).sum();
    (l1, x.dot(&x).sqrt(), (x.len() as f64).sqrt() - 1.0)
}

/// The sign of `x`, with 0 for 0.
fn sign(x: f64) -> f64 {
    if x == 0.0 { 0.0 } else { x.signum() }
}

impl SparsityPenalty {
    fn of(kind: SparsityKind) -> Self {
        Self {
            kind,
            weight: 1.0,
            learnable_weight: false,
            learnable_smoothing: false,
        }
    }

    #[must_use = "build error must be handled"]
    pub fn smoothed_l1(eps: f64) -> Result<Self, String> {
        require_positive("smoothed L1 sparsity", "eps", eps)?;
        Ok(Self::of(SparsityKind::SmoothedL1 { eps }))
    }

    #[must_use = "build error must be handled"]
    pub fn log(delta: f64) -> Result<Self, String> {
        require_positive("log sparsity", "delta", delta)?;
        Ok(Self::of(SparsityKind::Log { delta }))
    }

    /// Needs a target of more than one value.
    #[must_use]
    pub fn hoyer() -> Self {
        Self::of(SparsityKind::Hoyer)
    }

    /// Refuse a learnable axis on a kernel whose prior has no mass this module
    /// can form, naming what is missing (#4291).
    fn require_normalizer(&self, axis: &str) -> Result<(), String> {
        match self.kind {
            SparsityKind::SmoothedL1 { .. } => Ok(()),
            SparsityKind::Hoyer => Err(format!(
                "Hoyer sparsity cannot own a learnable {axis}: its energy is bounded and \
                 scale-invariant, so ∫exp(−λ·H(x)) dx diverges for every λ and the prior has \
                 no normalizer. Without one the outer search has no interior optimum in λ and \
                 can only walk it to a face, silently switching the penalty off (#4291)"
            )),
            SparsityKind::Log { .. } => Err(format!(
                "log sparsity cannot own a learnable {axis}: its mass is the Student-t \
                 normalizer δ·√π·Γ(λ−½)/Γ(λ) (finite only for λ > ½), which this module does \
                 not form. Selecting λ or δ against the unnormalized energy is not REML — the \
                 optimum would be on a box face, not interior (#4291)"
            )),
        }
    }

    /// Make the log-strength an outer coordinate `λ = weight · exp(ρ₀)`, with
    /// the sparsifier's own mass priced alongside it (#4291).
    #[must_use = "invalid learnable-weight requests must be handled"]
    pub fn with_learnable_weight(mut self) -> Result<Self, String> {
        self.require_normalizer("strength")?;
        self.learnable_weight = true;
        Ok(self)
    }

    #[must_use = "invalid learnable-smoothing requests must be handled"]
    pub fn with_learnable_smoothing(mut self) -> Result<Self, String> {
        self.require_normalizer("smoothing")?;
        self.learnable_smoothing = true;
        Ok(self)
    }

    #[must_use]
    pub fn learns_smoothing(&self) -> bool {
        self.learnable_smoothing
    }

    /// Local ρ index of the smoothing log-scale, which follows the strength axis
    /// when that axis exists.
    fn smoothing_rho_index(&self) -> usize {
        usize::from(self.learnable_weight)
    }

    /// `(strength, eps or delta)` at `rho`.
    fn resolved(&self, rho: ArrayView1<'_, f64>) -> (f64, f64) {
        let smoothing = match self.kind {
            SparsityKind::SmoothedL1 { .. } if self.learnable_smoothing => {
                validated_exp_log_strength(rho[self.smoothing_rho_index()])
            }
            SparsityKind::SmoothedL1 { eps } => eps,
            SparsityKind::Log { delta } => delta,
            SparsityKind::Hoyer => 0.0,
        };
        (strength(self.weight, self.learnable_weight, rho), smoothing)
    }

    /// `n · ln Z(λ, ε)` and its `(∂/∂ln λ, ∂/∂ln ε)` derivatives for a target of
    /// `len` coordinates, or `None` when the penalty owns no ρ-axis.
    ///
    /// The prior factorizes over coordinates, so the mass of the whole target is
    /// the per-coordinate mass to the power `len`. It is priced exactly where a
    /// λ- or ε-derivative is taken and omitted where both are fixed — there it
    /// is an additive constant that would move every pinned criterion value
    /// without moving any fit.
    fn log_partition(&self, len: usize, rho: ArrayView1<'_, f64>) -> Option<(f64, f64, f64)> {
        if self.rho_count() == 0 {
            return None;
        }
        let (lam, smooth) = self.resolved(rho);
        let partition = smoothed_laplace_log_partition(lam, smooth)
            .expect("sparsity rho must be validated before partition evaluation");
        let rows = len as f64;
        Some((
            rows * partition.value,
            rows * partition.log_strength_derivative,
            rows * partition.log_smoothing_derivative,
        ))
    }

    /// The sparsifier ENERGY `λ·σ(x)` alone, without the prior's mass.
    ///
    /// [`AnalyticPenalty::value`] is this plus `n·ln Z(λ, ε)` wherever a ρ-axis
    /// exists, and [`AnalyticPenalty::grad_rho`] differentiates the two pieces
    /// separately — the mass's log-coordinate derivatives are NOT the mass
    /// itself, so reading the energy back out of the value by subtraction would
    /// be a cancelling subtraction of two large numbers (#4291).
    fn energy(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> f64 {
        let (lam, smooth) = self.resolved(rho);
        let shape = match self.kind {
            SparsityKind::SmoothedL1 { .. } => target.iter().map(|x| x.hypot(smooth)).sum(),
            SparsityKind::Log { .. } => {
                target.iter().map(|x| (x / smooth).powi(2).ln_1p()).sum()
            }
            SparsityKind::Hoyer => {
                let (l1, l2, span) = hoyer_norms(target);
                if l2 == 0.0 { 0.0 } else { (l1 / l2 - 1.0) / span }
            }
        };
        lam * shape
    }
}

impl AnalyticPenalty for SparsityPenalty {
    fn validate_rho(&self, rho: ArrayView1<'_, f64>) -> Result<(), String> {
        if rho.len() != self.rho_count() {
            return Err(format!(
                "sparsity rho length {} != declared {}",
                rho.len(),
                self.rho_count()
            ));
        }
        if self.learnable_weight {
            resolve_learnable_weight(self.weight, rho[0])?;
        }
        if self.learnable_smoothing {
            checked_exp_log_strength(rho[self.smoothing_rho_index()])
                .map_err(|error| error.to_string())?;
        }
        if self.rho_count() > 0 {
            // A ρ-axis exists, so the mass is priced; refuse here rather than
            // let `value` meet a strength/smoothing pair whose `K₁(λ·ε)` has no
            // digits (#4291).
            let (lam, smooth) = self.resolved(rho);
            smoothed_laplace_log_partition(lam, smooth)?;
        }
        Ok(())
    }

    fn rho_coordinate_domains(&self) -> Result<Vec<(f64, f64)>, String> {
        if self.rho_count() == 0 {
            return Ok(Vec::new());
        }
        let SparsityKind::SmoothedL1 { eps } = self.kind else {
            return Err(format!(
                "analytic penalty `{}` owns a ρ-axis on a kernel with no normalizer; \
                 this state is unreachable through its builders (#4291)",
                self.name()
            ));
        };
        // The mass is computable exactly where `ln λ + ln ε` is a legal log
        // strength, which couples the two axes. A per-axis interval can only
        // state that coupling when the other axis is FIXED: with ε fixed the
        // strength's band is `smoothed_laplace_strength_log_band(ε)` shifted by
        // `−ln|w|`; with ε itself a coordinate no interval in ρ₀ alone is tight,
        // so the axis keeps its ordinary log-strength band and `validate_rho`
        // makes the exact joint test at the point the search proposes.
        let mut domains = Vec::with_capacity(self.rho_count());
        if self.learnable_weight {
            let domain = if self.learnable_smoothing {
                learnable_weight_coordinate_domain(self.weight)?.ok_or_else(|| {
                    "sparsity has zero base weight".to_string()
                })?
            } else {
                let (lower, upper) = smoothed_laplace_strength_log_band(eps)?;
                let log_weight = self.weight.abs().ln();
                (lower - log_weight, upper - log_weight)
            };
            domains.push(domain);
        }
        if self.learnable_smoothing {
            domains.push((LOG_STRENGTH_MIN, LOG_STRENGTH_MAX));
        }
        Ok(domains)
    }

    fn value(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> f64 {
        let energy = self.energy(target, rho);
        match self.log_partition(target.len(), rho) {
            Some((log_partition, _, _)) => energy + log_partition,
            None => energy,
        }
    }

    fn grad_target(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> Array1<f64> {
        let (lam, smooth) = self.resolved(rho);
        match self.kind {
            SparsityKind::SmoothedL1 { .. } => target.mapv(|x| lam * x / x.hypot(smooth)),
            SparsityKind::Log { .. } => {
                target.mapv(|x| 2.0 * lam * x / (smooth * smooth + x * x))
            }
            SparsityKind::Hoyer => {
                let (l1, l2, span) = hoyer_norms(target);
                if l2 == 0.0 {
                    return Array1::zeros(target.len());
                }
                target.mapv(|x| lam / span * (sign(x) / l2 - l1 * x / l2.powi(3)))
            }
        }
    }

    fn hvp(
        &self,
        target: ArrayView1<'_, f64>,
        rho: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
    ) -> Array1<f64> {
        let (lam, smooth) = self.resolved(rho);
        let n_target = target.len();
        assert_eq!(v.len(), n_target, "hvp dimension mismatch");
        let square = smooth * smooth;
        match self.kind {
            SparsityKind::SmoothedL1 { .. } => {
                target.mapv(|x| lam * square / (x * x + square).powf(1.5)) * v
            }
            SparsityKind::Log { .. } => {
                target.mapv(|x| {
                    let denom = square + x * x;
                    2.0 * lam * (square - x * x) / (denom * denom)
                }) * v
            }
            SparsityKind::Hoyer => {
                // With A = lam / span and s the signs of x, the Hessian is
                //   A · [ −(s xᵀ + x sᵀ)/L2³ − L1·I/L2³ + 3·L1·x xᵀ/L2⁵ ].
                let (l1, l2, span) = hoyer_norms(target);
                if l2 == 0.0 {
                    return Array1::zeros(n_target);
                }
                let signs = target.mapv(sign);
                let (x_dot_v, s_dot_v) = (target.dot(&v), signs.dot(&v));
                let scale = lam / (span * l2.powi(3));
                Array1::from_shape_fn(n_target, |i| {
                    scale
                        * (3.0 * l1 * target[i] * x_dot_v / (l2 * l2)
                            - signs[i] * x_dot_v
                            - target[i] * s_dot_v
                            - l1 * v[i])
                })
            }
        }
    }

    fn grad_rho(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> Array1<f64> {
        let mut out = Array1::<f64>::zeros(self.rho_count());
        // Only the smoothed L¹ owns coordinates, and it owns its normalizer with them.
        let Some((_, by_strength, by_smoothing)) = self.log_partition(target.len(), rho) else {
            return out;
        };
        if self.learnable_weight {
            out[0] = self.energy(target, rho) + by_strength;
        }
        if self.learnable_smoothing {
            let (lam, smooth) = self.resolved(rho);
            let slope: f64 = target.iter().map(|x| smooth / x.hypot(smooth)).sum();
            out[self.smoothing_rho_index()] = lam * smooth * slope + by_smoothing;
        }
        out
    }

    fn rho_count(&self) -> usize {
        usize::from(self.learnable_weight) + usize::from(self.learnable_smoothing)
    }

    fn name(&self) -> &str {
        "sparsity"
    }
}
