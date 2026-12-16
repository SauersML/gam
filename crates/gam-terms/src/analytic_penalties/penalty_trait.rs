use super::*;

pub(crate) use gam_problem::{LOG_STRENGTH_MAX, LOG_STRENGTH_MIN, checked_exp_log_strength};

/// The unit one analytic-penalty ρ coordinate is measured in (#4266).
///
/// A consumer that intersects a published face with a search domain of its own
/// needs this. The resolvability face
/// [`precision_box`](gam_problem::precision_box) is stated in e-folds, so it
/// says something about a coordinate that enters through `exp` and nothing at
/// all about a coordinate carrying the units of a data column; applying it to
/// the second is exactly the hand-supplied box #4266 is about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RhoCoordinateKind {
    /// An e-fold offset on a positive strength: the coordinate reaches the
    /// penalty only through `exp`, or through a base weight's logarithm.
    LogStrength,
    /// An ordinary additive real coordinate — a location, a regression offset,
    /// or the argument of a map that is not a logarithm. It carries the units
    /// of whatever it is added to, so its published face is the only face it
    /// has.
    Location,
}

/// The flat range of latent coordinates a penalty acts on, row-major: `n * d + a`.
#[derive(Debug, Clone)]
pub struct PsiSlice {
    pub range: std::ops::Range<usize>,
    /// The number of latent axes, when the caller knows it.
    pub latent_dim: Option<usize>,
}

impl PsiSlice {
    #[must_use]
    pub fn full(len: usize, latent_dim: Option<usize>) -> Self {
        Self {
            range: 0..len,
            latent_dim,
        }
    }

    pub fn len(&self) -> usize {
        self.range.len()
    }

    pub fn is_empty(&self) -> bool {
        self.range.is_empty()
    }
}

/// Refuse a parameter that is not a positive number.
pub(crate) fn require_positive(penalty: &str, what: &str, value: f64) -> Result<(), String> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(format!("{penalty} needs a finite {what} > 0, got {value}"))
    }
}

/// Check the weight and the target of a penalty on `rows` rows, and return the number of
/// axes.
pub(crate) fn block_axes(
    penalty: &str,
    target: &PsiSlice,
    rows: usize,
    weight: f64,
) -> Result<usize, String> {
    require_positive(penalty, "weight", weight)?;
    let len = target.len();
    if len == 0 || rows == 0 || !len.is_multiple_of(rows) {
        return Err(format!(
            "{penalty} needs whole rows; {len} coordinates do not make n_eff = {rows} of them"
        ));
    }
    let axes = len / rows;
    match target.latent_dim {
        Some(stated) if stated != axes => Err(format!(
            "{penalty}: {len} coordinates in {rows} rows have {axes} axes, not {stated}"
        )),
        _ => Ok(axes),
    }
}

/// Refuse groups that do not hold each of the `axes` latent axes exactly once.
pub(crate) fn require_axis_partition(
    penalty: &str,
    groups: &[Vec<usize>],
    axes: usize,
) -> Result<(), String> {
    let mut seen = vec![false; axes];
    for (index, group) in groups.iter().enumerate() {
        if group.is_empty() {
            return Err(format!("{penalty}: groups[{index}] must not be empty"));
        }
        for &axis in group {
            if axis >= axes {
                return Err(format!(
                    "{penalty}: groups[{index}] names axis {axis}, but there are {axes} axes"
                ));
            }
            if std::mem::replace(&mut seen[axis], true) {
                return Err(format!("{penalty}: axis {axis} is in more than one group"));
            }
        }
    }
    match seen.iter().position(|present| !present) {
        Some(axis) => Err(format!(
            "{penalty}: groups must partition the latent axes; missing axis {axis}"
        )),
        None => Ok(()),
    }
}

/// The flat row-major `x` as a matrix of `rows` rows.
pub(crate) fn as_rows(x: ArrayView1<'_, f64>, rows: usize) -> Array2<f64> {
    Array2::from_shape_vec((rows, x.len() / rows), x.to_vec())
        .expect("the target of a penalty holds whole rows")
}

/// The inverse of [`as_rows`].
pub(crate) fn flatten_matrix(m: &Array2<f64>) -> Array1<f64> {
    m.iter().copied().collect()
}

/// The strength of a penalty with one weight: `weight`, times `exp(rho[0])` when learned.
pub(crate) fn strength(weight: f64, learnable: bool, rho: ArrayView1<'_, f64>) -> f64 {
    if learnable {
        validated_learnable_weight(weight, rho[0])
    } else {
        weight
    }
}

/// Resolve the exact learnable strength `base_weight · exp(rho)` in log space.
///
/// The effective log-strength `ln|base_weight| + rho` must lie in the closed
/// [`LOG_STRENGTH_MIN`, `LOG_STRENGTH_MAX`] domain. Values outside that domain
/// are rejected instead of saturated: a plateau would make the evaluated
/// value constant while analytic `rho` derivatives remain nonzero. Computing
/// the product as `sign(base_weight) · exp(ln|base_weight| + rho)` also avoids
/// an overflowing intermediate `exp(rho)` when a very small base permits a
/// large legal coordinate.
pub fn resolve_learnable_weight(base_weight: f64, rho: f64) -> Result<f64, String> {
    if base_weight == 0.0 {
        return Err(
            "a multiplicatively learnable weight requires a nonzero base; zero would make its rho coordinate structurally dead"
                .to_string(),
        );
    }
    if !(base_weight.is_finite() && rho.is_finite()) {
        return Err(format!(
            "learnable weight requires finite base and coordinate; got base_weight={base_weight}, rho={rho}"
        ));
    }
    let log_base = base_weight.abs().ln();
    let (lower, upper) = (LOG_STRENGTH_MIN - log_base, LOG_STRENGTH_MAX - log_base);
    if !(lower..=upper).contains(&rho) {
        return Err(format!(
            "learnable coordinate must be in [{lower}, {upper}] so its effective log strength is in [{LOG_STRENGTH_MIN}, {LOG_STRENGTH_MAX}]; got {rho}"
        ));
    }
    // Map the two emitted faces back to their mathematical effective values
    // exactly. This is not saturation: values beyond either face were refused
    // above. It only removes one subtraction/addition roundoff at a legal face.
    let log_strength = if rho == lower {
        LOG_STRENGTH_MIN
    } else if rho == upper {
        LOG_STRENGTH_MAX
    } else {
        log_base + rho
    };
    Ok(checked_exp_log_strength(log_strength)
        .map_err(|error| error.to_string())?
        .copysign(base_weight))
}

/// The interval of `rho` that [`resolve_learnable_weight`] accepts.
pub fn learnable_weight_coordinate_domain(base_weight: f64) -> Result<Option<(f64, f64)>, String> {
    if base_weight == 0.0 {
        return Ok(None);
    }
    if !base_weight.is_finite() {
        return Err(format!(
            "learnable weight domain requires a finite base; got {base_weight}"
        ));
    }
    let log_base = base_weight.abs().ln();
    Ok(Some((
        LOG_STRENGTH_MIN - log_base,
        LOG_STRENGTH_MAX - log_base,
    )))
}

/// Exact strength for trait methods whose owning evaluation seam has already
/// called `AnalyticPenalty::validate_rho`. Keeping this preconditioned helper
/// private prevents an unchecked public plateau/error path.
pub(crate) fn validated_learnable_weight(base_weight: f64, rho: f64) -> f64 {
    resolve_learnable_weight(base_weight, rho)
        .expect("analytic-penalty rho must be validated before strength evaluation")
}

pub(crate) fn validated_exp_log_strength(log_strength: f64) -> f64 {
    checked_exp_log_strength(log_strength)
        .expect("analytic-penalty rho must be validated before precision evaluation")
}

/// A penalty on a flat slice of latent coordinates, with closed-form derivatives.
pub trait AnalyticPenalty: Send + Sync {
    /// Refuse a `rho` that [`Self::value`] and its derivatives cannot evaluate.
    fn validate_rho(&self, rho: ArrayView1<'_, f64>) -> Result<(), String>;

    /// The legal interval of each owned coordinate.
    ///
    /// Every face is finite (#4266). A penalty owns the units of its coordinates, so it is
    /// the only place a face can be derived: a consumer handed an infinite one would have to
    /// invent its own. A coordinate that its own arithmetic does not bound still has the
    /// face where the quantity it feeds stops being a representable strength.
    fn rho_coordinate_domains(&self) -> Result<Vec<(f64, f64)>, String>;

    /// The unit of each owned coordinate, in the order of [`Self::rho_coordinate_domains`].
    fn rho_coordinate_kinds(&self) -> Vec<RhoCoordinateKind> {
        vec![RhoCoordinateKind::LogStrength; self.rho_count()]
    }

    /// The penalty `P(target; rho)`, strength included.
    fn value(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> f64;

    /// `∂P/∂target`.
    fn grad_target(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> Array1<f64>;

    /// `(∂²P/∂target²) v`, exact: it is not positive semidefinite for a penalty that is not
    /// convex.
    fn hvp(
        &self,
        target: ArrayView1<'_, f64>,
        rho: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
    ) -> Array1<f64>;

    /// `∂P/∂rho`.
    fn grad_rho(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> Array1<f64>;

    /// The number of coordinates this penalty adds to the outer search.
    fn rho_count(&self) -> usize;

    fn name(&self) -> &str;
}

/// `grad_rho` of a penalty that is its strength times a function of the target.
macro_rules! impl_proportional_grad_rho {
    () => {
        fn grad_rho(&self, target: ArrayView1<'_, f64>, rho: ArrayView1<'_, f64>) -> Array1<f64> {
            if self.learnable_weight {
                Array1::from_elem(1, self.value(target, rho))
            } else {
                Array1::zeros(0)
            }
        }
    };
}

/// The coordinate of a penalty with one weight: `rho[0]` scales `self.weight` when
/// `self.learnable_weight` is set, and there is no coordinate otherwise.
macro_rules! impl_one_learnable_weight {
    () => {
        fn rho_count(&self) -> usize {
            usize::from(self.learnable_weight)
        }

        fn validate_rho(&self, rho: ArrayView1<'_, f64>) -> Result<(), String> {
            if rho.len() != self.rho_count() {
                return Err(format!(
                    "`{}` has {} coordinates, got {}",
                    self.name(),
                    self.rho_count(),
                    rho.len()
                ));
            }
            for &value in rho {
                resolve_learnable_weight(self.weight, value)
                    .map_err(|error| format!("`{}`: {error}", self.name()))?;
            }
            Ok(())
        }

        fn rho_coordinate_domains(&self) -> Result<Vec<(f64, f64)>, String> {
            if !self.learnable_weight {
                return Ok(Vec::new());
            }
            learnable_weight_coordinate_domain(self.weight)?
                .map(|domain| vec![domain])
                .ok_or_else(|| format!("`{}` cannot learn a zero weight", self.name()))
        }
    };
}
