use super::*;
use gam_math::special::{logistic, softplus};

/// The pairs of rows that [`TotalVariationPenalty`] compares.
#[derive(Debug, Clone)]
pub enum DifferenceOpKind {
    /// Consecutive rows: `(0, 1), (1, 2), ...`.
    ForwardDiff1D,
    /// The edges of a graph on the rows.
    GraphEdges(Vec<(usize, usize)>),
}

/// The first differences of a flat row-major target, one per edge and axis.
struct Differences {
    edges: Vec<(usize, usize)>,
    axes: usize,
}

impl Differences {
    fn consecutive(len: usize, rows: usize) -> Self {
        Self {
            edges: (1..rows).map(|b| (b - 1, b)).collect(),
            axes: len / rows,
        }
    }

    /// The flat indices of both ends of every difference.
    fn ends(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.edges
            .iter()
            .flat_map(move |&(a, b)| (0..self.axes).map(move |j| (a * self.axes + j, b * self.axes + j)))
    }

    /// `Σ φ(x_b − x_a)`.
    fn sum(&self, x: ArrayView1<'_, f64>, phi: impl Fn(f64) -> f64) -> f64 {
        self.ends().map(|(a, b)| phi(x[b] - x[a])).sum()
    }

    /// `Dᵀ g` with `g(a, b)` the entry of the difference between flat indices `a` and `b`.
    fn transpose(&self, len: usize, g: impl Fn(usize, usize) -> f64) -> Array1<f64> {
        let mut out = Array1::<f64>::zeros(len);
        for (a, b) in self.ends() {
            let entry = g(a, b);
            out[a] -= entry;
            out[b] += entry;
        }
        out
    }
}

/// Total variation of the rows: `w · Σ (√(Δ² + ε²) − ε)` over the edges and axes.
///
/// Each axis has its own term, so an axis can jump where the others do not.
#[derive(Debug, Clone)]
pub struct TotalVariationPenalty {
    /// The strength, times `exp(rho[0])` when `learnable_weight` is set.
    pub weight: f64,
    pub n_eff: usize,
    pub difference_op: DifferenceOpKind,
    pub smoothing_eps: f64,
    pub learnable_weight: bool,
}

impl TotalVariationPenalty {
    #[must_use = "build error must be handled"]
    pub fn new(
        weight: f64,
        n_eff: usize,
        difference_op: DifferenceOpKind,
        smoothing_eps: f64,
        learnable_weight: bool,
    ) -> Result<Self, String> {
        let name = "TotalVariationPenalty";
        require_positive(name, "weight", weight)?;
        require_positive(name, "n_eff", n_eff as f64)?;
        require_positive(name, "smoothing_eps", smoothing_eps)?;
        if let DifferenceOpKind::GraphEdges(edges) = &difference_op {
            if edges.is_empty() {
                return Err(format!("{name} needs at least one graph edge"));
            }
            if let Some((a, b)) = edges.iter().find(|&&(a, b)| a >= n_eff || b >= n_eff || a == b) {
                return Err(format!(
                    "{name}: graph edge ({a}, {b}) must join two different rows below n_eff = {n_eff}"
                ));
            }
        }
        Ok(Self {
            weight,
            n_eff,
            difference_op,
            smoothing_eps,
            learnable_weight,
        })
    }

    fn differences(&self, len: usize) -> Differences {
        match &self.difference_op {
            DifferenceOpKind::ForwardDiff1D => Differences::consecutive(len, self.n_eff),
            DifferenceOpKind::GraphEdges(edges) => Differences {
                edges: edges.clone(),
                axes: len / self.n_eff,
            },
        }
    }
}

impl AnalyticPenalty for TotalVariationPenalty {
    fn value(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> f64 {
        let eps = self.smoothing_eps;
        strength(self.weight, self.learnable_weight, rho)
            * self.differences(target.len()).sum(target, |x| x.hypot(eps) - eps)
    }

    fn grad_target(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> Array1<f64> {
        let weight = strength(self.weight, self.learnable_weight, rho);
        self.differences(target.len()).transpose(target.len(), |a, b| {
            let x = target[b] - target[a];
            weight * x / x.hypot(self.smoothing_eps)
        })
    }

    fn hvp(
        &self,
        target: ArrayView1<'_, f64>,
        rho: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
    ) -> Array1<f64> {
        let weight = strength(self.weight, self.learnable_weight, rho);
        let eps = self.smoothing_eps;
        self.differences(target.len()).transpose(target.len(), |a, b| {
            let r = (target[b] - target[a]).hypot(eps);
            weight * eps * eps / (r * r * r) * (v[b] - v[a])
        })
    }

    impl_proportional_grad_rho!();
    impl_one_learnable_weight!();

    fn name(&self) -> &str {
        "total_variation"
    }
}

/// Asks consecutive rows to rise (`direction = 1`) or fall (`direction = -1`): the smoothed
/// hinge `w · Σ ε · softplus(−direction · Δ / ε)` over consecutive rows and all axes, which
/// is about zero for a step in the right direction and linear for one against it.
#[derive(Debug, Clone)]
pub struct ShapeMonotonicityPenalty {
    /// The strength, times `exp(rho[0])` when `learnable_weight` is set.
    pub weight: f64,
    pub n_eff: usize,
    /// `1` for rows that rise, `-1` for rows that fall.
    pub direction: f64,
    pub smoothing_eps: f64,
    pub learnable_weight: bool,
}

impl ShapeMonotonicityPenalty {
    #[must_use = "build error must be handled"]
    pub fn new(
        weight: f64,
        n_eff: usize,
        direction: f64,
        smoothing_eps: f64,
        learnable_weight: bool,
    ) -> Result<Self, String> {
        let name = "ShapeMonotonicityPenalty";
        require_positive(name, "weight", weight)?;
        require_positive(name, "n_eff", n_eff as f64)?;
        require_positive(name, "smoothing_eps", smoothing_eps)?;
        if !(direction.is_finite() && direction != 0.0) {
            return Err(format!("{name} needs direction +1 or -1, got {direction}"));
        }
        Ok(Self {
            weight,
            n_eff,
            direction: direction.signum(),
            smoothing_eps,
            learnable_weight,
        })
    }

    /// The argument of the hinge for one difference.
    fn against(&self, difference: f64) -> f64 {
        -self.direction * difference / self.smoothing_eps
    }
}

impl AnalyticPenalty for ShapeMonotonicityPenalty {
    fn value(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> f64 {
        strength(self.weight, self.learnable_weight, rho)
            * self.smoothing_eps
            * Differences::consecutive(target.len(), self.n_eff)
                .sum(target, |x| softplus(self.against(x)))
    }

    fn grad_target(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> Array1<f64> {
        let weight = strength(self.weight, self.learnable_weight, rho);
        Differences::consecutive(target.len(), self.n_eff).transpose(target.len(), |a, b| {
            -weight * self.direction * logistic(self.against(target[b] - target[a]))
        })
    }

    fn hvp(
        &self,
        target: ArrayView1<'_, f64>,
        rho: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
    ) -> Array1<f64> {
        let weight = strength(self.weight, self.learnable_weight, rho);
        Differences::consecutive(target.len(), self.n_eff).transpose(target.len(), |a, b| {
            let z = self.against(target[b] - target[a]);
            weight * logistic(z) * logistic(-z) / self.smoothing_eps * (v[b] - v[a])
        })
    }

    impl_proportional_grad_rho!();
    impl_one_learnable_weight!();

    fn name(&self) -> &str {
        "monotonicity"
    }
}
