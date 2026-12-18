//! The blocks' penalties by their roots: `½λ‖Rβ‖²` and `log|S_λ|₊` with its derivatives in the
//! log-strengths, each with the rounding its sums can carry (#2954).

use super::*;
use crate::face_model::PenaltyRows;
use gam_terms::construction::CanonicalPenalty;

/// One additive term `½·λ·‖R·β‖²` of the custom-family penalty (#2954), with
/// `S = RᵀR` the structural root [`gam_problem::structural_penalty_root`] forms.
///
/// A block-local penalty reads its block's coefficients (`block = Some(b)`); a
/// joint-bundle penalty reads every block's coefficients concatenated in block
/// order (`block = None`), the layout `flatten_state_betas` writes. `columns`
/// are the columns of that vector `root` acts on.
#[derive(Clone, Debug)]
pub(crate) struct PenaltyRootTerm {
    pub(crate) block: Option<usize>,
    pub(crate) columns: std::ops::Range<usize>,
    pub(crate) lambda: f64,
    pub(crate) root: Arc<Array2<f64>>,
}

/// The penalty `½Σ_k λ_k‖R_kβ‖²` at one coefficient vector, beside the bound on
/// its rounding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PenaltyValue {
    pub(crate) value: f64,
    /// Depth `m` of the accumulation that formed `value`, for the growth factor
    /// `γ_m` (see [`BlockPenaltyRoots::value`]).
    pub(crate) depth: usize,
    /// The magnitude that accumulation carries: `|fl(value) − value| ≤
    /// γ_depth·magnitude` for the roots as given.
    pub(crate) magnitude: f64,
}

/// The custom-family penalty as one function (#2954): every value, gradient and
/// curvature of `½Σ_k λ_k β_kᵀS_kβ_k`, with the joint bundle's full-width terms, is
/// formed from the same structural roots `S_k = R_kᵀR_k`.
///
/// A dense `½βᵀS_λβ` is unstable where `λ` is large: a stored null eigenvalue of
/// `O(u·‖S_k‖)` times `λ` reads as a penalty on directions the penalty leaves free.
#[derive(Clone, Debug, Default)]
pub struct BlockPenaltyRoots {
    terms: Vec<PenaltyRootTerm>,
    s_lambdas: Vec<Array2<f64>>,
    /// A direction held at a place. It has no strength to choose, so it is not one of `terms`.
    held: Option<gam_problem::HeldDirection>,
    /// The volume along one direction, which has no strength either.
    volume: Option<gam_problem::VolumeAlong>,
    /// Whether anything reads the concatenated coefficients: a joint-bundle term, `held` or `volume`.
    has_joint: bool,
}

impl BlockPenaltyRoots {
    /// Root every block penalty of `specs` at the strengths `block_log_lambdas`,
    /// and take the joint bundle's own validated roots. A penalty's rank is
    /// [`gam_problem::structural_penalty_root`]'s, capped by its declared nullity.
    pub fn new(
        specs: &[ParameterBlockSpec],
        block_log_lambdas: &[Array1<f64>],
        joint: Option<&gam_problem::JointPenaltyBundle>,
    ) -> Result<Self, CustomFamilyError> {
        use rayon::iter::{IntoParallelIterator, ParallelIterator};
        if block_log_lambdas.len() != specs.len() {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "penalty roots: {} log-smoothing blocks for {} parameter blocks",
                    block_log_lambdas.len(),
                    specs.len()
                ),
            });
        }
        let per_block = (0..specs.len())
            .into_par_iter()
            .map(|b| block_penalty_roots(b, &specs[b], &block_log_lambdas[b]))
            .collect::<Result<Vec<_>, CustomFamilyError>>()?;
        let total: usize = specs.iter().map(|spec| spec.design.ncols()).sum();
        let mut s_lambdas = Vec::with_capacity(specs.len());
        let mut terms = Vec::new();
        for (s_lambda, block_terms) in per_block {
            s_lambdas.push(s_lambda);
            terms.extend(block_terms);
        }
        if let Some(bundle) = joint {
            for (root, &lambda) in bundle.roots().iter().zip(bundle.lambdas().iter()) {
                terms.push(PenaltyRootTerm {
                    block: None,
                    columns: 0..total,
                    lambda,
                    root: Arc::new(root.clone()),
                });
            }
        }
        let held = joint.and_then(|bundle| bundle.held().cloned());
        let volume = joint.and_then(|bundle| bundle.volume().cloned());
        let has_joint =
            held.is_some() || volume.is_some() || terms.iter().any(|term| term.block.is_none());
        Ok(Self {
            terms,
            s_lambdas,
            held,
            volume,
            has_joint,
        })
    }

    /// Every term with a strength, the blocks' in block order and then the joint bundle's.
    pub(crate) fn terms(&self) -> &[PenaltyRootTerm] {
        &self.terms
    }

    /// Each block's curvature `S_λ = Σ_k λ_k R_kᵀR_k`: the Hessian of the block
    /// terms of [`Self::value`]. The joint bundle's terms act on the full width
    /// and are applied by the bundle itself.
    pub(crate) fn s_lambdas(&self) -> &[Array2<f64>] {
        &self.s_lambdas
    }

    /// `E` with `EᵀE` the Hessian of [`Self::value`] times `scale`, over the coefficients of all
    /// blocks at `ranges`: a row `√(scale·λ)·r` for each row `r` of each root, and one for `held`,
    /// the direction the bundle holds at the coefficients in question.
    pub(crate) fn stacked_root(
        &self,
        ranges: &[(usize, usize)],
        total: usize,
        scale: f64,
        held: Option<&gam_problem::HeldDirection>,
    ) -> Array2<f64> {
        let rows = self.terms.iter().map(|term| term.root.nrows()).sum::<usize>();
        let mut stacked = Array2::<f64>::zeros((rows + usize::from(held.is_some()), total));
        let mut row = 0;
        for term in &self.terms {
            let start = term.block.map_or(0, |block| ranges[block].0);
            let columns = start + term.columns.start..start + term.columns.end;
            let end = row + term.root.nrows();
            stacked
                .slice_mut(ndarray::s![row..end, columns])
                .assign(&(term.root.as_ref() * (scale * term.lambda).sqrt()));
            row = end;
        }
        if let Some(held) = held {
            stacked.row_mut(row).assign(&(&held.direction * (scale * held.strength).sqrt()));
        }
        stacked
    }

    /// The whole penalty as one least-squares term over the coefficients of all blocks at
    /// `ranges`, with `held` as in [`Self::stacked_root`].
    pub(crate) fn rows(
        &self,
        ranges: &[(usize, usize)],
        total: usize,
        held: Option<&gam_problem::HeldDirection>,
    ) -> PenaltyRows {
        let root = self.stacked_root(ranges, total, 1.0, held);
        let mut place = Array1::zeros(root.nrows());
        if let Some(held) = held {
            place[root.nrows() - 1] = held.place * held.strength.sqrt();
        }
        PenaltyRows { root, place }
    }

    /// Block `b`'s terms, in the order of its penalties.
    pub(crate) fn block_terms(&self, b: usize) -> impl Iterator<Item = &PenaltyRootTerm> {
        self.terms.iter().filter(move |term| term.block == Some(b))
    }

    /// `log|S_λ|₊` of the penalties on one block, or of the joint ones (`None`), on `width` columns,
    /// with the penalties and strengths it is made of.
    ///
    /// The rank is the roots' own. The assembled `S_λ` loses its weak modes in its rounding when
    /// the strengths lie far apart.
    fn pseudologdet(
        &self,
        block: Option<usize>,
        width: usize,
    ) -> Result<(PenaltyPseudologdet, Vec<CanonicalPenalty>, Vec<f64>), CustomFamilyError> {
        let (penalties, lambdas): (Vec<_>, Vec<_>) = self
            .terms
            .iter()
            .filter(|term| term.block == block)
            .map(|term| {
                let root = term.root.as_ref().clone();
                (CanonicalPenalty::from_root_on(root, term.columns.clone(), width), term.lambda)
            })
            .unzip();
        let logdet = PenaltyPseudologdet::from_penalty_roots(&penalties, &lambdas, width)
            .map_err(CustomFamilyError::trial_point)?;
        Ok((logdet, penalties, lambdas))
    }

    /// `log|S_λ|₊` of each block with the penalties it is made of, which the ψ derivatives of the
    /// criterion read.
    pub(crate) fn pseudologdets(
        &self,
    ) -> Result<Vec<(PenaltyPseudologdet, Vec<CanonicalPenalty>)>, CustomFamilyError> {
        use rayon::iter::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator};
        self.s_lambdas
            .par_iter()
            .enumerate()
            .map(|(b, s_lambda)| {
                let (logdet, penalties, _) = self.pseudologdet(Some(b), s_lambda.nrows())?;
                Ok((logdet, penalties))
            })
            .collect()
    }

    /// `log|S_λ|₊` over all blocks and the joint penalties, with its derivatives in the log
    /// strengths, in the order of [`Self::terms`].
    pub(crate) fn log_strength_derivatives(
        &self,
    ) -> Result<PenaltyLogdetDerivs, CustomFamilyError> {
        use rayon::iter::{IntoParallelIterator, ParallelIterator};
        let widths = self.s_lambdas.iter().map(Array2::nrows);
        let joint = (None, widths.clone().sum());
        let scopes: Vec<_> = widths
            .enumerate()
            .map(|(b, width)| (Some(b), width))
            .chain(std::iter::once(joint))
            .collect();
        let parts = scopes
            .into_par_iter()
            .map(|(block, width)| {
                let (logdet, penalties, lambdas) = self.pseudologdet(block, width)?;
                Ok(logdet.log_strength_derivatives(&penalties, &lambdas))
            })
            .collect::<Result<Vec<_>, CustomFamilyError>>()?;
        let count = self.terms.len();
        let (mut first, mut second) = (Array1::zeros(count), Array2::zeros((count, count)));
        let (mut value, mut value_error, mut start) = (0.0, 0.0, 0);
        for part in parts {
            let range = start..start + part.first.len();
            start = range.end;
            value += part.value;
            value_error += part.value_error;
            first.slice_mut(ndarray::s![range.clone()]).assign(&part.first);
            if let Some(block) = &part.second {
                second.slice_mut(ndarray::s![range.clone(), range]).assign(block);
            }
        }
        Ok(PenaltyLogdetDerivs { value, value_error, first, second: Some(second) })
    }

    /// The depth of the accumulation [`Self::value`] charges, which the roots'
    /// shapes alone fix: the deepest term's `q + r + 2`, plus one per term summed.
    fn accumulation_depth(&self) -> usize {
        let terms = self.terms.iter().map(|term| term.root.ncols() + term.root.nrows() + 2);
        // One row, with the place as one more summand.
        let held = self.held.iter().map(|held| held.direction.len() + 4);
        // The size, its logarithm and the power.
        let volume = self.volume.iter().map(|volume| volume.direction.len() + 4);
        terms.chain(held).chain(volume).max().unwrap_or(0)
            + self.terms.len()
            + usize::from(self.held.is_some())
            + usize::from(self.volume.is_some())
    }

    /// `½Σ_k λ_k‖R_kβ‖²` over every term, a held direction's `½τ(vᵀβ − c)²` and a volume's
    /// `−m·ln vᵀβ`, with the accumulation that bounds the rounding. It is infinite where a volume has
    /// no size.
    ///
    /// Error model (Higham, *ASNA* 2nd ed., §3.1 and 3.5), for the roots as given.
    /// Forming `y = R_kβ` by `q`-term dot products leaves `|ŷ_i − y_i| ≤ γ_q·m_i`
    /// with `m = |R_k||β|`, so `|ŷ_i² − y_i²| ≤ γ_q·m_i(2|ŷ_i| + γ_q·m_i)`.
    /// Squaring and summing the `r` rows, scaling by `λ_k` and halving add at most
    /// `γ_(r+2)` of `½λ_k‖ŷ‖²`. Since `γ_a + γ_b ≤ γ_(a+b)`, a term rounds by at most
    /// `γ_(q+r+2)·½λ_k(2|ŷ|ᵀm + γ_q‖m‖² + ‖ŷ‖²)`, and summing the `T` terms raises
    /// the depth by `T`. That is [`PenaltyValue`]'s `(depth, magnitude)`.
    ///
    /// On a null direction `ŷ ≈ 0` and the magnitude is `½λγ_q‖m‖²`, so the band
    /// is `O(λu²)`: the root form carries no first-order `λ`-amplified term, which
    /// the dense `½βᵀS_λβ` could not avoid.
    pub(crate) fn value(&self, states: &[ParameterBlockState]) -> PenaltyValue {
        // Only a joint-bundle term reads the concatenated coefficients.
        let joint: Array1<f64> = if self.has_joint {
            states.iter().flat_map(|state| state.beta.iter().copied()).collect()
        } else {
            Array1::zeros(0)
        };
        let mut value = 0.0_f64;
        let mut magnitude = 0.0_f64;
        let terms = self.terms.iter().map(|term| {
            let coefficients = term.block.map_or(&joint, |block| &states[block].beta);
            let coefficients = coefficients.slice(ndarray::s![term.columns.clone()]);
            root_term_value(term.root.view(), term.lambda, 0.0, coefficients)
        });
        let held = self.held.iter().map(|held| {
            let root = held.direction.view().insert_axis(ndarray::Axis(0));
            root_term_value(root, held.strength, held.place, joint.view())
        });
        for term_value in terms.chain(held) {
            value += term_value.value;
            magnitude += term_value.magnitude;
        }
        if let Some(volume) = &self.volume {
            let share = volume.value(joint.view());
            let summed: f64 =
                volume.direction.iter().zip(&joint).map(|(v, beta)| (v * beta).abs()).sum();
            value += share;
            // The logarithm carries the relative rounding of the size.
            magnitude += share.abs() + volume.power * summed / volume.size(joint.view());
        }
        PenaltyValue {
            value,
            depth: self.accumulation_depth(),
            magnitude,
        }
    }

    /// Each block's share of [`Self::value`], or `None` where a term acts on all blocks together.
    pub(crate) fn block_values(&self, states: &[ParameterBlockState]) -> Option<Vec<f64>> {
        let share = |(b, state): (usize, &ParameterBlockState)| {
            self.block_terms(b)
                .map(|term| {
                    let coefficients = state.beta.slice(ndarray::s![term.columns.clone()]);
                    root_term_value(term.root.view(), term.lambda, 0.0, coefficients).value
                })
                .sum()
        };
        (!self.has_joint).then(|| states.iter().enumerate().map(share).collect())
    }
}

/// Block `b`'s roots at `log_lambdas` and its curvature `S_λ = Σ_k λ_k R_kᵀR_k`
/// ([`BlockPenaltyRoots::new`] for one block).
fn block_penalty_roots(
    b: usize,
    spec: &ParameterBlockSpec,
    log_lambdas: &Array1<f64>,
) -> Result<(Array2<f64>, Vec<PenaltyRootTerm>), CustomFamilyError> {
    if log_lambdas.len() != spec.penalties.len() {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "block {b} log-smoothing parameter length {} does not match \
                 penalties {}",
                log_lambdas.len(),
                spec.penalties.len()
            ),
        });
    }
    let lambdas =
        exact_lambdas_from_log_strengths(log_lambdas, &format!("inner block {b} log strength"))?;
    let declared = spec.nullspace_dims.len() == spec.penalties.len();
    let p = spec.design.ncols();
    let mut s_lambda = Array2::<f64>::zeros((p, p));
    let mut terms = Vec::with_capacity(spec.penalties.len());
    for (k, penalty) in spec.penalties.iter().enumerate() {
        let nullity = declared.then(|| spec.nullspace_dims[k]);
        let (root, columns) =
            penalty_root(penalty, nullity, p).map_err(|error| CustomFamilyError::InvalidInput {
                context: "custom-family penalty root",
                reason: format!("block {b} ({}) penalty {k}: {error}", spec.name),
            })?;
        s_lambda
            .slice_mut(ndarray::s![columns.clone(), columns.clone()])
            .scaled_add(lambdas[k], &root.t().dot(&root));
        terms.push(PenaltyRootTerm {
            block: Some(b),
            columns,
            lambda: lambdas[k],
            root: Arc::new(root),
        });
    }
    Ok((s_lambda, terms))
}

/// The root `R` of a penalty, `RᵀR = S`, and the block columns it acts on. With a factor it has
/// the modes that the factor resolves. Otherwise it has those of the matrix, less the declared null
/// space, which a block-local penalty declares for its own local matrix. Precision labels and
/// fixed strengths wrap a penalty without changing it.
fn penalty_root(
    penalty: &PenaltyMatrix,
    declared_nullity: Option<usize>,
    width: usize,
) -> Result<(Array2<f64>, std::ops::Range<usize>), String> {
    let of_matrix = |matrix: &Array2<f64>| {
        gam_problem::structural_penalty_root(matrix, declared_nullity)
            .map_err(|error| error.to_string())
    };
    match penalty {
        PenaltyMatrix::Blockwise { factor: Some(factor), col_range, .. } => {
            let modes = gam_linalg::roundoff::factor_rank_partition(factor, 0.0)
                .map_err(|error| error.to_string())?;
            Ok((modes.root_rows(modes.rank), col_range.clone()))
        }
        PenaltyMatrix::Blockwise { factor: None, local, col_range, .. } => {
            Ok((of_matrix(local)?, col_range.clone()))
        }
        PenaltyMatrix::Labeled { inner, .. } | PenaltyMatrix::Fixed { inner, .. } => {
            penalty_root(inner, declared_nullity, width)
        }
        PenaltyMatrix::Dense(_)
        | PenaltyMatrix::Diagonal(_)
        | PenaltyMatrix::KroneckerFactored { .. } => {
            Ok((of_matrix(&penalty.to_dense())?, 0..width))
        }
    }
}

/// `½λ‖Rβ − c‖²` for one term, with its accumulation, by the error model at
/// [`BlockPenaltyRoots::value`].
fn root_term_value(
    root: ndarray::ArrayView2<'_, f64>,
    lambda: f64,
    place: f64,
    beta: ndarray::ArrayView1<'_, f64>,
) -> PenaltyValue {
    let (r, q) = (root.nrows(), root.ncols() + usize::from(place != 0.0));
    let y = root.dot(&beta) - place;
    // `m = |R||β| + |c|`: the magnitude each `q`-term row accumulates.
    let m = root.mapv(f64::abs).dot(&beta.mapv(f64::abs)) + place.abs();
    let squares = y.dot(&y);
    PenaltyValue {
        value: 0.5 * lambda * squares,
        depth: q + r + 2,
        magnitude: 0.5
            * lambda
            * (2.0 * y.mapv(f64::abs).dot(&m)
                + gam_linalg::roundoff::accumulation_growth(q) * m.dot(&m)
                + squares),
    }
}

/// Eigenpairs of a Laplace precision `M = H + S_λ (+ H_Φ)` that its generalized
/// log-determinant `log|M|₊` sums and its pseudo-inverse `M⁺` spans: the top
/// [`DenseSpectralOperator::identified_rank`] eigenpairs, the rule standard REML
/// prices `log|H|₊` on (#2901 V22), returned in index order.
///
/// An eigenvalue is resolved when it exceeds `M`'s rounding band `p·ε·‖M‖₂`. `M ⪰ S_λ` puts
/// `M`'s `k`-th largest eigenvalue at or above `S_λ`'s, so the kept rank never falls below
/// `penalty_rank`, the rank of `S_λ` on `M`'s geometry ([`penalty_rank_at_rounding_band`]).
///
/// Every dropped eigenvalue must lie inside that band. One below `−band` is resolved
/// curvature: the mode is a saddle, no Laplace approximation exists there, and the log
/// determinant of the positive part would be a different criterion (#3303).
pub(crate) fn laplace_precision_kept_eigenpairs(
    eigenvalues: &[f64],
    penalty_rank: usize,
) -> Result<Vec<usize>, String> {
    let rank = DenseSpectralOperator::identified_rank(eigenvalues, penalty_rank);
    let mut order: Vec<usize> = (0..eigenvalues.len()).collect();
    order.sort_by(|&a, &b| eigenvalues[b].total_cmp(&eigenvalues[a]));
    let rounding_band = gam_linalg::roundoff::symmetric_spectrum_rounding_band(eigenvalues);
    let material_negative: Vec<f64> = order[rank..]
        .iter()
        .map(|&index| eigenvalues[index])
        .filter(|&value| !(value >= -rounding_band))
        .collect();
    if !material_negative.is_empty() {
        return Err(format!(
            "Laplace precision M is indefinite: {} dropped eigenvalue(s) lie below its \
             rounding band -p*eps*||M||_2 = {:.6e} (lowest {:.6e}; kept rank {rank} of {}), so \
             the mode is a saddle of the penalized objective and no Laplace approximation \
             exists here; log|M+| over the positive part is a different criterion and is not \
             priced in its place (#3303)",
            material_negative.len(),
            -rounding_band,
            material_negative
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min),
            eigenvalues.len(),
        ));
    }
    let mut kept = order;
    kept.truncate(rank);
    kept.sort_unstable();
    Ok(kept)
}

/// Rank of a penalty `S_λ` at its own rounding band `p·ε·‖S_λ‖₂`: the
/// `penalty_rank` that [`laplace_precision_kept_eigenpairs`] floors the kept
/// rank of a precision `M ⪰ S_λ` at, taken on `M`'s geometry (#2901 V22).
pub(crate) fn penalty_rank_at_rounding_band(penalty: &Array2<f64>) -> Result<usize, String> {
    if penalty.nrows() == 0 {
        return Ok(0);
    }
    let mut sym = penalty.clone();
    symmetrize_in_place(&mut sym);
    let (spectrum, _) = FaerEigh::eigh(&sym, Side::Lower)
        .map_err(|e| format!("penalty rank eigendecomposition failed: {e}"))?;
    let eigenvalues = spectrum
        .as_slice()
        .ok_or_else(|| "penalty rank: the eigenvalue array is not contiguous".to_string())?;
    Ok(gam_linalg::roundoff::resolved_eigenvalue_count(
        eigenvalues,
        0.0,
    ))
}

#[cfg(test)]
mod block_penalty_roots_tests {
    use super::*;
    use ndarray::array;

    /// Double-double accumulation for the reference below: the second word keeps
    /// each partial result's rounding.
    #[derive(Clone, Copy)]
    struct DoubleDouble {
        hi: f64,
        lo: f64,
    }

    impl DoubleDouble {
        const ZERO: Self = Self { hi: 0.0, lo: 0.0 };

        fn two_sum(a: f64, b: f64) -> Self {
            let hi = a + b;
            let bb = hi - a;
            Self {
                hi,
                lo: (a - (hi - bb)) + (b - bb),
            }
        }

        fn add(self, other: Self) -> Self {
            let s = Self::two_sum(self.hi, other.hi);
            let lo = s.lo + self.lo + other.lo;
            Self::two_sum(s.hi, lo)
        }

        fn product(a: f64, b: f64) -> Self {
            let hi = a * b;
            Self {
                hi,
                lo: a.mul_add(b, -hi),
            }
        }

        fn mul(self, other: Self) -> Self {
            let p = Self::product(self.hi, other.hi);
            let lo = p.lo + self.hi * other.lo + self.lo * other.hi;
            Self::two_sum(p.hi, lo)
        }

        fn scale(self, factor: f64) -> Self {
            self.mul(Self {
                hi: factor,
                lo: 0.0,
            })
        }

        fn value(self) -> f64 {
            self.hi + self.lo
        }
    }

    fn dd_rows(root: &Array2<f64>, vector: &Array1<f64>) -> Vec<DoubleDouble> {
        root.rows()
            .into_iter()
            .map(|row| {
                row.iter()
                    .zip(vector.iter())
                    .fold(DoubleDouble::ZERO, |acc, (&r, &v)| {
                        acc.add(DoubleDouble::product(r, v))
                    })
            })
            .collect()
    }

    /// A first-difference penalty on reweighted coefficients: `A = D·W` with
    /// `W = diag(1/(j+3))` rounded to f64, stored as the formed `AᵀA`. Its null
    /// space is `W⁻¹·1` up to that rounding, and the stored matrix, like the
    /// 2923 time block's, is not exactly singular there.
    fn reweighted_difference_block(log_lambda: f64) -> (Vec<ParameterBlockSpec>, Vec<Array1<f64>>) {
        let p = 7;
        let mut a = Array2::<f64>::zeros((p - 1, p));
        for i in 0..p - 1 {
            a[[i, i]] = 1.0 / (i as f64 + 3.0);
            a[[i, i + 1]] = -1.0 / (i as f64 + 4.0);
        }
        let penalty = a.t().dot(&a);
        let spec = ParameterBlockSpec {
            penalties: vec![PenaltyMatrix::Dense(penalty)],
            nullspace_dims: vec![1],
            initial_log_lambdas: array![log_lambda],
            ..gam_problem::test_support::spec_from_dense("reweighted_difference", Array2::<f64>::eye(p))
        };
        (vec![spec], vec![array![log_lambda]])
    }

    /// The singular values of a factor fall to 1e-9, so the last two eigenvalues of its Gram matrix
    /// are rounding, and a builder that measures them finds a nullity of two. With the factor the
    /// log-determinant has every mode.
    #[test]
    fn a_penalty_with_its_factor_keeps_the_modes_that_its_matrix_loses() {
        let width = 8;
        let sizes = Array1::from_shape_fn(width, |i| 10.0_f64.powf(-9.0 * i as f64 / 7.0));
        let factor = Array2::from_shape_fn((width, width), |(i, j)| {
            sizes[i] * (f64::from(u8::from(i == j)) - 2.0 / width as f64)
        });
        let logdet = |own: Option<Arc<Array2<f64>>>| {
            let specs = [ParameterBlockSpec {
                penalties: vec![PenaltyMatrix::Blockwise {
                    local: factor.t().dot(&factor),
                    factor: own,
                    col_range: 1..width + 1,
                    total_dim: width + 1,
                }],
                nullspace_dims: vec![2],
                initial_log_lambdas: array![0.0],
                ..gam_problem::test_support::spec_from_dense("graded", Array2::eye(width + 1))
            }];
            let roots = BlockPenaltyRoots::new(&specs, &[array![0.0]], None).expect("roots");
            roots.pseudologdets().expect("block log-determinant")[0].0.value()
        };
        let exact = 2.0 * sizes.mapv(f64::ln).sum();
        let found = logdet(Some(Arc::new(factor.clone())));
        assert!((found - exact).abs() < 1e-5, "{found} with the factor, not {exact}");
        let found = logdet(None);
        assert!(found - exact > 70.0, "{found} without it: the matrix resolves all modes");
    }

    /// Two penalties with the disjoint ranges of 18 and 2 rotated directions, moving as `1 + 4ψ`
    /// and `1 + 2ψ`: at every strength the derivatives of `log|S_λ|₊` at `ψ = 0` are `4·18 + 2·2`
    /// and `−(4²·18 + 2²·2)`. The ratio of the strengths magnifies the rounding of the assembled
    /// `∂S_λ/∂ψ`, and its square root that of the roots.
    #[test]
    fn the_pseudologdet_of_a_block_keeps_every_penalized_mode() {
        let width = 20;
        let reflection = Array2::from_shape_fn((width, width), |(i, j)| {
            f64::from(u8::from(i == j)) - 2.0 / width as f64
        });
        let penalties = [0..18, 18..width].map(|rows| {
            let root = reflection.slice(ndarray::s![rows, ..]);
            root.t().dot(&root)
        });
        for (bend, shrink) in [(0.0, 0.0), (18.0, 1.0), (30.0, 1.0), (1.0, 18.0), (1.0, 30.0)] {
            let strengths = array![bend, shrink];
            let specs = [ParameterBlockSpec {
                penalties: penalties.iter().cloned().map(PenaltyMatrix::Dense).collect(),
                nullspace_dims: vec![2, 18],
                initial_log_lambdas: strengths.clone(),
                ..gam_problem::test_support::spec_from_dense("rotated", Array2::eye(width))
            }];
            let roots = BlockPenaltyRoots::new(&specs, &[strengths], None).expect("roots");
            let (logdet, _) = &roots.pseudologdets().expect("block log-determinant")[0];
            let moved = &penalties[0] * (4.0 * f64::exp(bend))
                + &penalties[1] * (2.0 * f64::exp(shrink));
            let moved = PenaltyMotion::new([(1.0, moved.into())], width).expect("one derivative");
            let along = logdet.reduced_motion(&moved);
            let ratio = f64::abs(bend - shrink).exp();
            let band = 1e-10 + 100.0 * f64::EPSILON * ratio;
            let root_band = 1e-9 + 1000.0 * f64::EPSILON * ratio.sqrt();
            let strengths = roots.log_strength_derivatives().expect("log-determinant");
            for (name, found, exact, band) in [
                ("value", logdet.value(), 18.0 * bend + 2.0 * shrink, root_band),
                ("slope along the first strength", strengths.first[0], 18.0, root_band),
                ("slope along the second strength", strengths.first[1], 2.0, root_band),
                ("first derivative", logdet.tau_gradient_component(&moved), 76.0, band),
                (
                    "second derivative",
                    logdet.tau_hessian_component(&along, &along, None),
                    -296.0,
                    8.0 * band,
                ),
            ] {
                assert!(
                    (found - exact).abs() < band,
                    "log λ = ({bend}, {shrink}): the {name} is {found}, not {exact}"
                );
            }
        }
    }

    /// A mode of 1e-14 of the largest is above the rounding of a small penalty, so its root keeps
    /// it and the objective charges it. The log-determinant counts it too, in its value and in its
    /// slope, and the ψ derivatives read the same one.
    #[test]
    fn the_log_determinant_counts_every_mode_the_roots_keep() {
        let modes = [1.0_f64, 0.5, 1e-14];
        let root = Array2::from_shape_fn((3, 3), |(i, j)| {
            modes[i].sqrt() * (f64::from(u8::from(i == j)) - 2.0 / 3.0)
        });
        let specs = [ParameterBlockSpec {
            penalties: vec![PenaltyMatrix::Dense(root.t().dot(&root))],
            nullspace_dims: vec![0],
            initial_log_lambdas: array![2.0],
            ..gam_problem::test_support::spec_from_dense("a weak mode", Array2::eye(3))
        }];
        let roots = BlockPenaltyRoots::new(&specs, &[array![2.0]], None).expect("roots");
        assert_eq!(roots.terms()[0].root.nrows(), 3);
        let whole = roots.log_strength_derivatives().expect("log-determinant");
        // The weak mode is 1e-7 in the root, so its share of the slope rounds by about ε/1e-7.
        assert!((whole.first[0] - 3.0).abs() < 1e-7, "{} of 3 modes", whole.first[0]);
        assert_eq!(whole.value, roots.pseudologdets().expect("blocks")[0].0.value());
    }

    /// `log|S_λ|₊` over two blocks, the first with two penalties on the same columns, and two joint
    /// penalties: its slopes and its curvature are the central differences of its value and of its
    /// slopes, each at the place of its own strength.
    #[test]
    fn the_log_determinants_slopes_are_those_of_its_value() {
        // `cos(kθ)` for k = 1..rank at distinct points: `rank` independent rows.
        let penalty = |rank: usize, width: usize, shift: f64| {
            let root = Array2::from_shape_fn((rank, width), |(i, j)| {
                ((i + 1) as f64 * (j as f64 + shift)).cos()
            });
            root.t().dot(&root)
        };
        let block = |width: usize, parts: &[(usize, f64)]| ParameterBlockSpec {
            penalties: parts
                .iter()
                .map(|&(rank, shift)| PenaltyMatrix::Dense(penalty(rank, width, shift)))
                .collect(),
            nullspace_dims: parts.iter().map(|&(rank, _)| width - rank).collect(),
            initial_log_lambdas: Array1::zeros(parts.len()),
            ..gam_problem::test_support::spec_from_dense("block", Array2::eye(width))
        };
        let specs = [block(4, &[(2, 0.3), (3, 0.5)]), block(3, &[(2, 0.3)])];
        let joint = Arc::new(
            [(3, 0.3), (5, 0.5)]
                .map(|(rank, shift)| gam_problem::JointPenaltySpec {
                    label: None,
                    matrix: penalty(rank, 7, shift),
                    initial_log_lambda: 0.0,
                    nullspace_dim: 7 - rank,
                    group: None,
                })
                .to_vec(),
        );
        let at_strengths = |rho: &Array1<f64>| {
            let blocks = [array![rho[0], rho[1]], array![rho[2]]];
            let bundle = gam_problem::JointPenaltyBundle::new(joint.clone(), vec![rho[3], rho[4]], 7)
                .expect("joint penalties");
            BlockPenaltyRoots::new(&specs, &blocks, Some(&bundle))
                .and_then(|roots| roots.log_strength_derivatives())
                .expect("log-determinant")
        };
        let step = 1e-4;
        for rho in [array![1.0, -2.0, 0.5, 0.7, -0.4], array![6.0, -6.0, 3.0, -5.0, 7.0]] {
            let here = at_strengths(&rho);
            let curvature = here.second.as_ref().expect("curvature");
            for k in 0..rho.len() {
                let mut moved = rho.clone();
                moved[k] += step;
                let above = at_strengths(&moved);
                moved[k] = rho[k] - step;
                let below = at_strengths(&moved);
                let slope = (above.value - below.value) / (2.0 * step);
                assert!(
                    (here.first[k] - slope).abs() < 1e-7,
                    "strength {k} at {rho}: slope {}, by differences {slope}",
                    here.first[k]
                );
                let slopes = (&above.first - &below.first) / (2.0 * step);
                for (l, &bend) in slopes.iter().enumerate() {
                    assert!(
                        (curvature[[k, l]] - bend).abs() < 1e-7,
                        "strengths {k}, {l} at {rho}: curvature {}, by differences {bend}",
                        curvature[[k, l]]
                    );
                }
            }
        }
    }

    /// One block at `beta`; the penalty reads nothing else of a state.
    fn at(beta: &Array1<f64>) -> [ParameterBlockState; 1] {
        [ParameterBlockState {
            beta: beta.clone(),
            eta: Array1::zeros(0),
        }]
    }

    /// The bound on a value's rounding.
    fn band(value: &PenaltyValue) -> f64 {
        gam_linalg::roundoff::accumulation_growth(value.depth) * value.magnitude
    }

    /// Coefficients along the stored penalty's near-null direction `W⁻¹·1`, plus
    /// a small range component: the `λ → ∞` geometry a smoothing parameter
    /// crawling to its limit face produces.
    fn near_null_beta() -> Array1<f64> {
        Array1::from_iter((0..7).map(|j| (j as f64 + 3.0) + 1.0e-3 * (j as f64 - 3.0)))
    }

    /// A direction held at a place adds `½τ(vᵀβ − c)²` to value and gradient, and no strength.
    #[test]
    fn a_held_direction_adds_its_quadratic_and_no_strength() {
        let (specs, log_lambdas) = reweighted_difference_block(2.0);
        let direction = Array1::from_iter((0..7).map(|j| if j % 2 == 0 { 0.5 } else { 0.0 }));
        let held = gam_problem::HeldDirection {
            direction: direction.clone(),
            strength: 40.0,
            place: 3.0,
        };
        let bundle = gam_problem::JointPenaltyBundle::new(Arc::new(Vec::new()), Vec::new(), 7)
            .and_then(|bundle| bundle.holding(held))
            .expect("a held direction");
        let free = BlockPenaltyRoots::new(&specs, &log_lambdas, None).expect("roots");
        let roots = BlockPenaltyRoots::new(&specs, &log_lambdas, Some(&bundle)).expect("roots");
        assert_eq!(roots.terms().len(), free.terms().len());
        let beta = near_null_beta();
        let delta = Array1::from_iter((0..7).map(|j| 0.01 * ((j * j) as f64 - 5.0)));
        let moved = &beta + &delta;
        let value = |beta: &Array1<f64>| {
            let value = roots.value(&at(beta));
            let expected =
                free.value(&at(beta)).value + 20.0 * (direction.dot(beta) - 3.0).powi(2);
            assert!((value.value - expected).abs() <= 2.0 * band(&value), "{value:?}, {expected}");
            value.value
        };
        let gradient = |beta: &Array1<f64>| {
            joint_penalty_gradient(&[(0, 7)], roots.s_lambdas(), beta, Some(&bundle))
        };
        let increment = value(&moved) - value(&beta);
        let mean_slope = 0.5 * (&gradient(&beta) + &gradient(&moved)).dot(&delta);
        assert!((increment - mean_slope).abs() <= 1e-12 * value(&beta));
    }

    /// A block's share is the value of its own terms, and a term of all blocks belongs to none.
    #[test]
    fn a_blocks_share_of_the_penalty_is_the_value_of_its_own_terms_3003() {
        let beta = near_null_beta();
        let alone = |log_lambda: f64| {
            let (specs, log_lambdas) = reweighted_difference_block(log_lambda);
            let roots = BlockPenaltyRoots::new(&specs, &log_lambdas, None).expect("roots");
            roots.value(&at(&beta)).value
        };
        let (mut specs, mut log_lambdas) = reweighted_difference_block(2.0);
        let (stiff_specs, stiff_log_lambdas) = reweighted_difference_block(30.0);
        specs.extend(stiff_specs);
        log_lambdas.extend(stiff_log_lambdas);
        let states = [at(&beta), at(&beta)].concat();
        let roots = BlockPenaltyRoots::new(&specs, &log_lambdas, None).expect("roots");
        assert_eq!(roots.block_values(&states), Some(vec![alone(2.0), alone(30.0)]));

        let held = gam_problem::HeldDirection {
            direction: Array1::ones(14),
            strength: 40.0,
            place: 3.0,
        };
        let bundle = gam_problem::JointPenaltyBundle::new(Arc::new(Vec::new()), Vec::new(), 14)
            .and_then(|bundle| bundle.holding(held))
            .expect("a held direction");
        let roots = BlockPenaltyRoots::new(&specs, &log_lambdas, Some(&bundle)).expect("roots");
        assert_eq!(roots.block_values(&states), None);
    }

    /// #2954: the value matches a double-double reference of `½λ‖Rβ‖²` on the
    /// evaluator's own roots within the band it states, up to `λ = e³⁰`.
    #[test]
    fn the_root_form_value_is_within_its_band_of_a_double_double_reference_2954() {
        let beta = near_null_beta();
        for log_lambda in [0.0, 15.0, 30.0] {
            let (specs, log_lambdas) = reweighted_difference_block(log_lambda);
            let roots = BlockPenaltyRoots::new(&specs, &log_lambdas, None).expect("roots");
            let evaluated = roots.value(&at(&beta));
            let term = &roots.terms[0];
            assert_eq!(term.root.nrows(), 6, "declared nullity 1 keeps rank 6");
            let reference = dd_rows(&term.root, &beta)
                .into_iter()
                .fold(DoubleDouble::ZERO, |acc, y| acc.add(y.mul(y)))
                .scale(0.5 * term.lambda)
                .value();
            let gap = (evaluated.value - reference).abs();
            assert!(
                gap <= band(&evaluated),
                "log λ={log_lambda}: root value {:e} against double-double {reference:e}: gap \
                 {gap:.3e} exceeds its band {:.3e}",
                evaluated.value,
                band(&evaluated)
            );
        }
    }

    /// #2954: value, gradient and curvature are one function. For a quadratic,
    /// `value(β + δ) − value(β) = gᵀδ + ½δᵀHδ` exactly, with `g = S_λβ` and `H =
    /// S_λ` from [`BlockPenaltyRoots::s_lambdas`]. At `λ = e³⁰` the two sides agree
    /// within the two values' bands plus the matrix products' own rounding,
    /// `γ_(r+p+1)·λ(|δ|ᵀ|R|ᵀ|R||β| + ½|δ|ᵀ|R|ᵀ|R||δ|)`.
    #[test]
    fn the_curvature_is_the_hessian_of_the_root_value_at_large_lambda_2954() {
        let (specs, log_lambdas) = reweighted_difference_block(30.0);
        let roots = BlockPenaltyRoots::new(&specs, &log_lambdas, None).expect("roots");
        let beta = near_null_beta();
        let delta = Array1::from_iter((0..7).map(|j| 1.0e-4 * ((j * j) as f64 - 5.0)));
        let (start, end) = (roots.value(&at(&beta)), roots.value(&at(&(&beta + &delta))));
        let s_lambda = &roots.s_lambdas()[0];
        let model = delta.dot(&s_lambda.dot(&beta)) + 0.5 * delta.dot(&s_lambda.dot(&delta));
        let term = &roots.terms[0];
        let abs_gram = term.root.mapv(f64::abs).t().dot(&term.root.mapv(f64::abs));
        let abs_delta = delta.mapv(f64::abs);
        let product_band =
            gam_linalg::roundoff::accumulation_growth(term.root.nrows() + term.root.ncols() + 1)
                * term.lambda
                * (abs_delta.dot(&abs_gram.dot(&beta.mapv(f64::abs)))
                    + 0.5 * abs_delta.dot(&abs_gram.dot(&abs_delta)));
        let increment = end.value - start.value;
        let gap = (increment - model).abs();
        let bound = band(&start) + band(&end) + product_band;
        assert!(
            gap <= bound,
            "increment {increment:e} against gᵀδ + ½δᵀHδ = {model:e}: gap {gap:.3e} exceeds \
             {bound:.3e}"
        );
    }
}
