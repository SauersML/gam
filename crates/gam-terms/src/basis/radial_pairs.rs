//! The kernel between the rows of the data and the centers, with what its derivatives in the
//! scales need.
//!
//! In the metric `r² = Σ_a s_a`, `s_a = w_a (x_a − c_a)²`, a pair has the jet `[φ, q, t]` with
//! `q = φ'/r` and `t = (φ'' − q)/r²`, and the components `s_a`. Where one scale moves all axes, the
//! only component is `r²`.
//!
//! A hybrid Duchon kernel of a low dimension is homogeneous only up to polynomials, so its
//! derivative in the scale at `r = 0` is no `q·s`. Such a kernel has other carriers there, see
//! [`RadialScalarKind::eval_per_axis_psi_carriers`] and
//! [`RadialScalarKind::eval_scalar_total_psi_carriers`].

use super::*;
use std::sync::OnceLock;

/// `[φ, q, t]` of a pair.
pub(crate) type RadialJet = [f64; 3];

/// In place of every `s_a` of a pair at one place, where the derivatives are not `q·s`.
/// A component is never negative.
pub(crate) const ALGEBRAIC_PER_AXIS_COMPONENT: f64 = -1.0;

/// Memory for the jets of a [`RadialSource`].
const SOURCE_JETS_BYTES: usize = 1 << 30;

#[derive(Debug, Clone)]
pub(crate) enum RadialPairs {
    /// All pairs, row by row.
    Stored { jets: Vec<RadialJet>, components: Vec<f64> },
    /// Formed at every use, because they don't fit in memory.
    Formed(RadialSource),
}

impl RadialPairs {
    /// The pairs of `data` and `centers`, stored if they fit in memory. `eta` are the logarithms
    /// of the scales of the axes, whose mean doesn't matter.
    pub(crate) fn new(
        data: ArrayView2<'_, f64>,
        centers: ArrayView2<'_, f64>,
        eta: Option<&[f64]>,
        kind: &RadialScalarKind,
        per_axis: bool,
    ) -> Result<Self, BasisError> {
        let (n, k, dim) = (data.nrows(), centers.nrows(), data.ncols());
        if centers.ncols() != dim || eta.is_some_and(|eta| eta.len() != dim) {
            crate::bail_dim_basis!(
                "the data has {dim} columns, the centers {} and the scales {}",
                centers.ncols(),
                eta.map_or(dim, <[f64]>::len)
            );
        }
        let axes = if per_axis { dim } else { 1 };
        let policy = gam_runtime::resource::ResourcePolicy::default_library();
        if !should_cache_implicit_radial_components(n, k, axes, &policy) {
            return Ok(Self::Formed(RadialSource {
                data: Arc::new(data.to_owned()),
                centers: Arc::new(centers.to_owned()),
                weights: eta.map_or_else(|| vec![1.0; dim], centered_aniso_metric_weights),
                per_axis,
                kind: kind.clone(),
                jets: Arc::default(),
            }));
        }
        let scales = eta.map(aniso_axis_scales);
        let radius = |i: usize, j: usize| match &scales {
            Some(scales) => aniso_distance_rows_with_scales(data, i, centers, j, scales),
            None => euclidean_distance_rows(data, i, centers, j),
        };
        let sweep = RadialSweep::new(kind, per_axis, n * k, || {
            radial_profile::par_radius_range(n, k, radius)
        });
        let mut jets = vec![[0.0; 3]; n * k];
        let mut components = vec![0.0; n * k * axes];
        jets.par_iter_mut().zip(components.par_chunks_mut(axes)).enumerate().try_for_each(
            |(pair, (jet, components))| -> Result<(), BasisError> {
                let (i, j) = (pair / k, pair % k);
                let r = radius(i, j);
                *jet = sweep.jet(r)?;
                match &scales {
                    None if !per_axis => components[0] = r * r,
                    _ => {
                        let squares = (0..dim).map(|a| {
                            let scale = scales.as_ref().map_or(1.0, |scales| scales[a]);
                            let step = scale * (data[[i, a]] - centers[[j, a]]);
                            step * step
                        });
                        write_components(squares, per_axis, components);
                    }
                }
                sweep.mark_components(r, components);
                Ok(())
            },
        )?;
        Ok(Self::Stored { jets, components })
    }

    /// The jets of all pairs where a [`RadialSource`] can keep them, for [`Self::fill_row`].
    pub(crate) fn kept_jets(&self) -> Option<&[RadialJet]> {
        match self {
            Self::Stored { .. } => None,
            Self::Formed(source) => source.kept_jets(),
        }
    }

    /// `entry(jet, components)` for row `i` and every center. `buffer` has room for the components
    /// of a pair.
    pub(crate) fn fill_row(
        &self,
        i: usize,
        kept_jets: Option<&[RadialJet]>,
        buffer: &mut [f64],
        row: &mut [f64],
        entry: impl Fn(RadialJet, &[f64]) -> f64,
    ) -> Result<(), BasisError> {
        let (k, axes) = (row.len(), buffer.len());
        match self {
            Self::Stored { jets, components } => {
                let components = components[i * k * axes..].chunks_exact(axes);
                for ((value, &jet), components) in row.iter_mut().zip(&jets[i * k..]).zip(components)
                {
                    *value = entry(jet, components);
                }
            }
            Self::Formed(source) => {
                for (j, value) in row.iter_mut().enumerate() {
                    let jet = match kept_jets {
                        Some(jets) => {
                            source.fill_components(i, j, buffer);
                            jets[i * k + j]
                        }
                        None => source.pair(i, j, buffer)?,
                    };
                    *value = entry(jet, buffer);
                }
            }
        }
        Ok(())
    }
}

/// The squares along the axes, or their sum. Returns the sum.
fn write_components(
    squares: impl Iterator<Item = f64>,
    per_axis: bool,
    components: &mut [f64],
) -> f64 {
    let mut total = 0.0;
    for (axis, square) in squares.enumerate() {
        total += square;
        if per_axis {
            components[axis] = square;
        }
    }
    if !per_axis {
        components[0] = total;
    }
    total
}

/// What the pairs are formed from.
#[derive(Debug, Clone)]
pub(crate) struct RadialSource {
    data: Arc<Array2<f64>>,
    centers: Arc<Array2<f64>>,
    /// `w_a`.
    weights: Vec<f64>,
    per_axis: bool,
    kind: RadialScalarKind,
    /// The jets of all pairs, once they were asked for. `None` in it if one of them has none;
    /// forming that pair then says why.
    jets: Arc<OnceLock<Option<Vec<RadialJet>>>>,
}

impl RadialSource {
    fn squares(&self, i: usize, j: usize) -> impl Iterator<Item = f64> + '_ {
        let (x, center) = (self.data.row(i), self.centers.row(j));
        self.weights.iter().enumerate().map(move |(axis, weight)| {
            let step = x[axis] - center[axis];
            weight * step * step
        })
    }

    /// Writes the components of a pair and returns its `r`.
    fn fill_components(&self, i: usize, j: usize, components: &mut [f64]) -> f64 {
        let r = write_components(self.squares(i, j), self.per_axis, components).sqrt();
        mark_components(&self.kind, self.per_axis, r, components);
        r
    }

    fn pair(&self, i: usize, j: usize, components: &mut [f64]) -> Result<RadialJet, BasisError> {
        let r = self.fill_components(i, j, components);
        if self.per_axis {
            let (phi, q, t, _) = self.kind.eval_per_axis_psi_carriers(r)?;
            Ok([phi, q, t])
        } else {
            let (phi, q, t, component) = self.kind.eval_scalar_total_psi_carriers(r)?;
            components[0] = component;
            Ok([phi, q, t])
        }
    }

    /// Formed by one thread. This is called inside parallel loops, and while their threads wait
    /// here for the first of them, none is left to work on a loop in it.
    fn kept_jets(&self) -> Option<&[RadialJet]> {
        let (n, k) = (self.data.nrows(), self.centers.nrows());
        let pairs = n.saturating_mul(k);
        let bytes = pairs.saturating_mul(std::mem::size_of::<RadialJet>());
        if pairs == 0 || bytes > SOURCE_JETS_BYTES {
            return None;
        }
        let kept = self.jets.get_or_init(|| {
            let radius = |i: usize, j: usize| self.squares(i, j).fold(0.0, |r2, s| r2 + s).sqrt();
            let sweep = RadialSweep::new(&self.kind, self.per_axis, pairs, || {
                radial_profile::radius_range(0..n, k, &radius)
            });
            let mut jets = Vec::with_capacity(pairs);
            for i in 0..n {
                for j in 0..k {
                    jets.push(sweep.jet(radius(i, j)).ok()?);
                }
            }
            Some(jets)
        });
        kept.as_deref()
    }
}

/// Where the components of a pair are not what the derivatives are made of, what stands there.
fn mark_components(kind: &RadialScalarKind, per_axis: bool, r: f64, components: &mut [f64]) {
    if kind.uses_algebraic_per_axis_collision_carrier() {
        if !per_axis {
            components[0] = 1.0;
        } else if r == 0.0 {
            components.fill(ALGEBRAIC_PER_AXIS_COMPONENT);
        }
    }
}

/// The jets of many pairs, those of a costly kernel by its [`radial_profile::RadialProfile`]
/// (#979: a hybrid Duchon kernel in 16 dimensions takes tens of microseconds per pair).
struct RadialSweep<'a> {
    kind: &'a RadialScalarKind,
    per_axis: bool,
    /// No `q·s` anywhere, so no profile of `q` either.
    direct: bool,
    profile: Option<radial_profile::RadialProfile>,
}

impl<'a> RadialSweep<'a> {
    fn new(
        kind: &'a RadialScalarKind,
        per_axis: bool,
        pairs: usize,
        range: impl FnOnce() -> (f64, f64),
    ) -> Self {
        let direct = !per_axis && kind.uses_algebraic_per_axis_collision_carrier();
        let profile = if direct {
            None
        } else {
            radial_profile::RadialProfile::for_sweep(kind, pairs, range)
        };
        Self { kind, per_axis, direct, profile }
    }

    fn mark_components(&self, r: f64, components: &mut [f64]) {
        mark_components(self.kind, self.per_axis, r, components);
    }

    fn jet(&self, r: f64) -> Result<RadialJet, BasisError> {
        let (phi, q, t) = if self.direct {
            let (phi, q, t, _) = self.kind.eval_scalar_total_psi_carriers(r)?;
            (phi, q, t)
        } else if self.per_axis && r == 0.0 {
            let (phi, q, t, _) = self.kind.eval_per_axis_psi_carriers(r)?;
            (phi, q, t)
        } else {
            match &self.profile {
                Some(profile) => profile.eval_or_exact(self.kind, r)?,
                None => self.kind.eval_design_triplet(r)?,
            }
        };
        Ok([phi, q, t])
    }
}
