use super::*;
use ndarray::s;

/// One of the registered penalties.
macro_rules! define_analytic_penalty_kind {
    ($(register!($variant:ident, $ty:ty);)*) => {
        #[derive(Clone, Debug)]
        pub enum AnalyticPenaltyKind {
            $($variant(Arc<$ty>),)*
        }

        impl AnalyticPenaltyKind {
            pub fn rho_count(&self) -> usize {
                match self {
                    $(AnalyticPenaltyKind::$variant(p) => p.rho_count(),)*
                }
            }

            pub fn name(&self) -> &str {
                match self {
                    $(AnalyticPenaltyKind::$variant(p) => p.name(),)*
                }
            }

            pub fn validate_rho(&self, rho: ArrayView1<'_, f64>) -> Result<(), String> {
                match self {
                    $(AnalyticPenaltyKind::$variant(p) => <$ty as AnalyticPenalty>::validate_rho(p, rho),)*
                }
            }

            pub fn rho_coordinate_domains(&self) -> Result<Vec<(f64, f64)>, String> {
                match self {
                    $(AnalyticPenaltyKind::$variant(p) => <$ty as AnalyticPenalty>::rho_coordinate_domains(p),)*
                }
            }

            pub fn rho_coordinate_kinds(&self) -> Vec<RhoCoordinateKind> {
                match self {
                    $(AnalyticPenaltyKind::$variant(p) => <$ty as AnalyticPenalty>::rho_coordinate_kinds(p),)*
                }
            }

            pub fn kind_tag(&self) -> &'static str {
                match self {
                    $(AnalyticPenaltyKind::$variant(_) => <$ty as PenaltyManifest>::KIND_TAG,)*
                }
            }

            pub fn value(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> f64 {
                match self {
                    $(AnalyticPenaltyKind::$variant(p) => <$ty as AnalyticPenalty>::value(p, target, rho),)*
                }
            }

            pub fn grad_target(
                &self,
                target: ArrayView1<'_, f64>,
                rho: ArrayView1<'_, f64>,
            ) -> Array1<f64> {
                match self {
                    $(AnalyticPenaltyKind::$variant(p) => <$ty as AnalyticPenalty>::grad_target(p, target, rho),)*
                }
            }

            pub fn grad_rho(
                &self,
                target: ArrayView1<'_, f64>,
                rho: ArrayView1<'_, f64>,
            ) -> Array1<f64> {
                match self {
                    $(AnalyticPenaltyKind::$variant(p) => <$ty as AnalyticPenalty>::grad_rho(p, target, rho),)*
                }
            }

            pub fn hvp(
                &self,
                target: ArrayView1<'_, f64>,
                rho: ArrayView1<'_, f64>,
                v: ArrayView1<'_, f64>,
            ) -> Array1<f64> {
                match self {
                    $(AnalyticPenaltyKind::$variant(p) => <$ty as AnalyticPenalty>::hvp(p, target, rho, v),)*
                }
            }
        }
    };
}

// One variant per kind registered in `manifest.rs`.
crate::analytic_penalty_registry!(define_analytic_penalty_kind);

/// The penalties of one fit. Their coordinates follow each other in one `rho` vector, in the
/// order of `penalties`.
#[derive(Clone, Debug, Default)]
pub struct AnalyticPenaltyRegistry {
    pub penalties: Vec<AnalyticPenaltyKind>,
}

impl AnalyticPenaltyRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, p: AnalyticPenaltyKind) {
        self.penalties.push(p);
    }

    pub fn total_rho_count(&self) -> usize {
        self.penalties.iter().map(|p| p.rho_count()).sum()
    }

    /// `Σ_p P_p(target; rho)`.
    pub fn value(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> Result<f64, String> {
        self.validate_rho(rho)?;
        Ok(self
            .rho_layout()
            .into_iter()
            .map(|(range, penalty)| penalty.value(target, rho.slice(s![range])))
            .sum())
    }

    /// `Σ_p ∂P_p/∂target`.
    pub fn target_grad(
        &self,
        target: ArrayView1<'_, f64>,
        rho: ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, String> {
        self.validate_rho(rho)?;
        let mut out = Array1::<f64>::zeros(target.len());
        for (range, penalty) in self.rho_layout() {
            out += &penalty.grad_target(target, rho.slice(s![range]));
        }
        Ok(out)
    }

    /// [`Self::value`] with every coordinate at zero, which leaves the strengths as stated.
    pub fn stated_value(&self, target: ArrayView1<'_, f64>) -> Result<f64, String> {
        self.value(target, Array1::zeros(self.total_rho_count()).view())
    }

    /// The gradient of [`Self::stated_value`].
    pub fn stated_grad(&self, target: ArrayView1<'_, f64>) -> Result<Array1<f64>, String> {
        self.target_grad(target, Array1::zeros(self.total_rho_count()).view())
    }

    /// Every penalty with the range of its own coordinates in `rho`.
    pub fn rho_layout(&self) -> Vec<(std::ops::Range<usize>, &AnalyticPenaltyKind)> {
        let mut offset = 0;
        self.penalties
            .iter()
            .map(|penalty| {
                let start = offset;
                offset += penalty.rho_count();
                (start..offset, penalty)
            })
            .collect()
    }

    pub fn validate_rho(&self, rho: ArrayView1<'_, f64>) -> Result<(), String> {
        if rho.len() != self.total_rho_count() {
            return Err(format!(
                "analytic-penalty rho length {} != registry dimension {}",
                rho.len(),
                self.total_rho_count()
            ));
        }
        for (range, penalty) in self.rho_layout() {
            penalty
                .validate_rho(rho.slice(s![range]))
                .map_err(|error| format!("analytic penalty `{}`: {error}", penalty.name()))?;
        }
        Ok(())
    }

    pub fn rho_domain_bounds(&self) -> Result<(Array1<f64>, Array1<f64>), String> {
        let mut lower = Array1::<f64>::zeros(self.total_rho_count());
        let mut upper = Array1::<f64>::zeros(self.total_rho_count());
        let mut offset = 0usize;
        for penalty in &self.penalties {
            let domains = penalty.rho_coordinate_domains()?;
            if domains.len() != penalty.rho_count() {
                return Err(format!(
                    "analytic penalty `{}` returned {} rho domains for {} coordinates",
                    penalty.name(),
                    domains.len(),
                    penalty.rho_count()
                ));
            }
            for (local, &(lo, hi)) in domains.iter().enumerate() {
                // Every face is finite (#4266). An infinite face forces the
                // caller to invent a finite one, and an invented box is a
                // hand-supplied box: the penalty owns its coordinate's units
                // and is the only place the face can be derived.
                if !(lo.is_finite() && hi.is_finite()) || lo >= hi {
                    return Err(format!(
                        "analytic penalty `{}` has invalid rho domain[{local}] [{lo}, {hi}]",
                        penalty.name()
                    ));
                }
                lower[offset + local] = lo;
                upper[offset + local] = hi;
            }
            offset += domains.len();
        }
        Ok((lower, upper))
    }

    /// The unit of every registered ρ coordinate, concatenated in the order
    /// [`Self::rho_domain_bounds`] concatenates their faces (#4266). A caller
    /// that owns a search domain of its own applies it only where the unit
    /// says it means something.
    pub fn rho_coordinate_kinds(&self) -> Result<Vec<RhoCoordinateKind>, String> {
        let mut kinds = Vec::with_capacity(self.total_rho_count());
        for penalty in &self.penalties {
            let published = penalty.rho_coordinate_kinds();
            if published.len() != penalty.rho_count() {
                return Err(format!(
                    "analytic penalty `{}` returned {} rho coordinate kinds for {} coordinates",
                    penalty.name(),
                    published.len(),
                    penalty.rho_count()
                ));
            }
            kinds.extend(published);
        }
        Ok(kinds)
    }
}
