//! One smoothing penalty `λ_k S_k` as its root `R_k`, with `S_k = R_kᵀ R_k`, for the criterion and
//! the solver.

use gam_linalg::dense;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut1};

/// `R Π` for a block-local root `R`, where `Π = I − N Nᵀ` removes the declared-null directions `N`
/// (orthonormal, `total_dim × m`).
///
/// The solver's [`PenaltyCoordinate`] and the term layer's `CanonicalPenalty` both project through
/// this, so the penalty, its ρ-derivatives and its `log|S|₊` see one projection (#2454).
///
/// `R Π = R − (R N_b) Nᵀ` with `N_b` the rows of `N` in `[start, end)`, so only the `rank × m`
/// matrix `R N_b` is formed. When it is exactly zero, `R Π = R`; that is the ordinary case for a
/// random-effect factor beside unpenalized fixed columns. When `N` is itself block-local (the
/// non-overlapping reparameterization, whose balanced penalty sum is block-diagonal), the result
/// stays in the block and its caller keeps the block-local fast paths.
///
/// An out-of-block entry up to `‖R Π‖_max · ε · total_dim` is the projection's rounding, not
/// support.
pub fn project_block_root_out_of_null_directions(
    root: ArrayView2<'_, f64>,
    start: usize,
    end: usize,
    total_dim: usize,
    null_basis: ArrayView2<'_, f64>,
) -> ProjectedBlockRoot {
    if null_basis.ncols() == 0 {
        return ProjectedBlockRoot::Unchanged;
    }
    let block_null = null_basis.slice(ndarray::s![start..end, ..]);
    let coefficients = root.dot(&block_null);
    if coefficients.iter().all(|value| *value == 0.0) {
        return ProjectedBlockRoot::Unchanged;
    }
    let block_correction = coefficients.dot(&block_null.t());
    let block = &root - &block_correction;
    let mut moved = max_abs(block_correction.iter());
    let mut root_scale = max_abs(block.iter());

    // `−(R N_b) Nᵀ` on the columns `[0, start) ++ [end, total_dim)`.
    let outside_null = ndarray::concatenate(
        ndarray::Axis(0),
        &[
            null_basis.slice(ndarray::s![..start, ..]),
            null_basis.slice(ndarray::s![end.., ..]),
        ],
    )
    .expect("null-basis row slices share their column count");
    let outside = -coefficients.dot(&outside_null.t());
    let outside_max = max_abs(outside.iter());
    moved = moved.max(outside_max);
    root_scale = root_scale.max(outside_max);

    let column_support_tolerance = root_scale * f64::EPSILON * (total_dim as f64);
    let spans_every_column = start == 0 && end == total_dim;
    if !spans_every_column && outside_max <= column_support_tolerance {
        return ProjectedBlockRoot::BlockLocal { block, moved };
    }
    let mut projected = Array2::<f64>::zeros((root.nrows(), total_dim));
    projected.slice_mut(ndarray::s![.., start..end]).assign(&block);
    projected
        .slice_mut(ndarray::s![.., ..start])
        .assign(&outside.slice(ndarray::s![.., ..start]));
    projected
        .slice_mut(ndarray::s![.., end..])
        .assign(&outside.slice(ndarray::s![.., start..]));
    ProjectedBlockRoot::FullWidth {
        root: projected,
        moved,
    }
}

fn max_abs<'a>(values: impl Iterator<Item = &'a f64>) -> f64 {
    values.fold(0.0_f64, |acc, value| acc.max(value.abs()))
}

/// The result of [`project_block_root_out_of_null_directions`].
#[derive(Clone, Debug)]
pub enum ProjectedBlockRoot {
    /// `R N = 0` exactly, so `R Π = R`.
    Unchanged,
    /// `R Π` stays inside `[start, end)`; `block` is that part, `rank × (end − start)`.
    BlockLocal { block: Array2<f64>, moved: f64 },
    /// `R Π` leaves the block, or the block spans every column; `root` is `rank × total_dim`.
    FullWidth { root: Array2<f64>, moved: f64 },
}

impl ProjectedBlockRoot {
    /// `‖R Π − R‖_max` over the full width.
    pub fn moved(&self) -> f64 {
        match self {
            Self::Unchanged => 0.0,
            Self::BlockLocal { moved, .. } | Self::FullWidth { moved, .. } => *moved,
        }
    }
}

/// The diagonal of `RᵀR` when every row of `R` (rank × width) has at most one nonzero; else `None`.
///
/// Such rows make every product `R_rj R_rk` with `j ≠ k` exactly zero, so the Gram is
/// `diag(Σ_r R_rj²)`. The ridge root of a random-effect factor has this form, and at thousands of
/// levels the dense `O(width³)` product would only add zeros.
pub fn penalty_root_gram_diagonal(root: ArrayView2<'_, f64>) -> Option<Array1<f64>> {
    let mut diagonal = Array1::<f64>::zeros(root.ncols());
    for row in root.outer_iter() {
        let mut support = None;
        for (col, &value) in row.iter().enumerate() {
            if value == 0.0 {
                continue;
            }
            if support.is_some() {
                return None;
            }
            support = Some((col, value));
        }
        if let Some((col, value)) = support {
            diagonal[col] += value * value;
        }
    }
    Some(diagonal)
}

/// `RᵀR`, in `O(rank · width)` when [`penalty_root_gram_diagonal`] applies and by a dense product
/// otherwise.
pub fn penalty_root_gram(root: ArrayView2<'_, f64>) -> Array2<f64> {
    match penalty_root_gram_diagonal(root) {
        Some(diagonal) => Array2::from_diag(&diagonal),
        None => root.t().dot(&root),
    }
}

/// The root `R_k` (rank × columns) of the penalty that one ρ-coordinate scales: `A_k = λ_k S_k`,
/// `S_k = R_kᵀ R_k`, `λ_k = exp(ρ_k)`.
///
/// `DenseRoot` spans all joint coefficients. `BlockRoot` acts on the columns `[start, end)` of
/// `total_dim`, so many blocks do not each carry a full-width root.
#[derive(Clone, Debug)]
pub enum PenaltyCoordinate {
    DenseRoot(Array2<f64>),
    BlockRoot {
        root: Array2<f64>,
        start: usize,
        end: usize,
        total_dim: usize,
    },
}

impl PenaltyCoordinate {
    pub fn from_dense_root(root: Array2<f64>) -> Self {
        Self::DenseRoot(root)
    }

    pub fn from_block_root(root: Array2<f64>, start: usize, end: usize, total_dim: usize) -> Self {
        assert_eq!(
            root.ncols(),
            end.saturating_sub(start),
            "block prior root column count must match block width"
        );
        assert!(
            end <= total_dim,
            "block prior root end exceeds total dimension: start={start}, end={end}, total_dim={total_dim}, root_dim={:?}",
            root.dim()
        );
        Self::BlockRoot {
            root,
            start,
            end,
            total_dim,
        }
    }

    pub fn rank(&self) -> usize {
        match self {
            Self::DenseRoot(root) | Self::BlockRoot { root, .. } => root.nrows(),
        }
    }

    pub fn dim(&self) -> usize {
        match self {
            Self::DenseRoot(root) => root.ncols(),
            Self::BlockRoot { total_dim, .. } => *total_dim,
        }
    }

    pub fn uses_operator_fast_path(&self) -> bool {
        matches!(self, Self::BlockRoot { .. })
    }

    /// The root in its own block and the block's column range.
    ///
    /// The number of rows is the penalty's rank. Do not find the rank again by an
    /// eigendecomposition of `RᵀR`: that can promote rounding in a structural zero.
    pub fn block_local_root(&self) -> Option<(&Array2<f64>, usize, usize)> {
        match self {
            Self::DenseRoot(root) => Some((root, 0, root.ncols())),
            Self::BlockRoot {
                root, start, end, ..
            } => Some((root, *start, *end)),
        }
    }

    /// The coordinate of `Π S_k Π`, with root `R_k Π` and `Π = I − N Nᵀ`, for the declared-null
    /// directions `N` (orthonormal, `p × m`). It is block-local when
    /// [`project_block_root_out_of_null_directions`] finds it so, and dense when a null direction
    /// straddles blocks.
    ///
    /// # Why the null split must be applied here (#2454)
    ///
    /// The penalty reparameterization splits the coefficients into a λ-invariant penalized subspace
    /// and its complement, and the criterion applies `S̃(λ) = E(λ)ᵀE(λ)` on the penalized subspace
    /// alone. A raw `S_k` of larger rank charges energy in directions that `S̃` leaves free. `β̂`
    /// has `O(1)` size there, and `∂/∂ρ_k` multiplies that energy by `λ_k`: an error `c·λ` in the
    /// outer gradient that is invisible at `‖ρ‖ ≤ 1` and flips its sign a dozen e-folds up.
    ///
    /// With the projection, `Σ_k λ_k (Π S_k Π) = Π (Σ_k λ_k S_k) Π = S̃(λ)`, and because `Π` does
    /// not depend on λ, `∂S̃/∂ρ_k = λ_k · Π S_k Π`. The value, the per-block scores, the
    /// `tr(H⁻¹ Ḣ_k)` drift and the outer Hessian then all describe the penalty that is optimized.
    pub fn project_out_null_directions(&self, null_basis: ArrayView2<'_, f64>) -> Self {
        if null_basis.ncols() == 0 {
            return self.clone();
        }
        assert_eq!(
            null_basis.nrows(),
            self.dim(),
            "PenaltyCoordinate::project_out_null_directions: null-basis row count {} does not \
             match coordinate dimension {}",
            null_basis.nrows(),
            self.dim()
        );
        let total_dim = self.dim();
        let (root, start, end) = match self.block_local_root() {
            Some(parts) => parts,
            None => return self.clone(),
        };
        match project_block_root_out_of_null_directions(
            root.view(),
            start,
            end,
            total_dim,
            null_basis,
        ) {
            ProjectedBlockRoot::Unchanged => self.clone(),
            ProjectedBlockRoot::BlockLocal { block, .. } => {
                Self::from_block_root(block, start, end, total_dim)
            }
            ProjectedBlockRoot::FullWidth {
                root: projected, ..
            } => Self::from_dense_root(projected),
        }
    }

    pub(crate) fn apply_root(&self, beta: &Array1<f64>) -> Array1<f64> {
        assert_eq!(beta.len(), self.dim());
        match self {
            Self::DenseRoot(root) => root.dot(beta),
            Self::BlockRoot {
                root, start, end, ..
            } => root.dot(&beta.slice(ndarray::s![*start..*end])),
        }
    }

    pub fn apply_penalty(&self, beta: &Array1<f64>, scale: f64) -> Array1<f64> {
        assert_eq!(beta.len(), self.dim());
        let mut out = Array1::<f64>::zeros(self.dim());
        self.apply_penalty_view_into(beta.view(), scale, out.view_mut());
        out
    }

    pub fn apply_penalty_view_into(
        &self,
        beta: ArrayView1<'_, f64>,
        scale: f64,
        mut out: ArrayViewMut1<'_, f64>,
    ) {
        assert_eq!(beta.len(), self.dim());
        assert_eq!(out.len(), self.dim());
        out.fill(0.0);
        self.scaled_add_penalty_view(beta, scale, out);
    }

    pub fn scaled_add_penalty_view(
        &self,
        beta: ArrayView1<'_, f64>,
        scale: f64,
        mut out: ArrayViewMut1<'_, f64>,
    ) {
        assert_eq!(beta.len(), self.dim());
        assert_eq!(out.len(), self.dim());
        if scale == 0.0 {
            return;
        }
        match self {
            Self::DenseRoot(root) => {
                let mut root_beta = Array1::<f64>::zeros(root.nrows());
                dense::matvec_into(root, beta, root_beta.view_mut());
                dense::transpose_matvec_scaled_add_into(
                    root,
                    root_beta.view(),
                    scale,
                    out.view_mut(),
                );
            }
            Self::BlockRoot {
                root,
                start,
                end,
                total_dim: _,
            } => {
                let beta_block = beta.slice(ndarray::s![*start..*end]);
                let mut root_beta = Array1::<f64>::zeros(root.nrows());
                dense::matvec_into(root, beta_block, root_beta.view_mut());
                let out_block = out.slice_mut(ndarray::s![*start..*end]);
                dense::transpose_matvec_scaled_add_into(root, root_beta.view(), scale, out_block);
            }
        }
    }

    pub fn quadratic(&self, beta: &Array1<f64>, scale: f64) -> f64 {
        let root_beta = self.apply_root(beta);
        scale * root_beta.dot(&root_beta)
    }

    pub fn scaled_dense_matrix(&self, scale: f64) -> Array2<f64> {
        match self {
            Self::DenseRoot(root) => {
                let mut out = penalty_root_gram(root.view());
                out *= scale;
                out
            }
            Self::BlockRoot {
                root,
                start,
                end,
                total_dim,
            } => {
                let mut out = Array2::<f64>::zeros((*total_dim, *total_dim));
                let mut block = penalty_root_gram(root.view());
                block *= scale;
                out.slice_mut(ndarray::s![*start..*end, *start..*end])
                    .assign(&block);
                out
            }
        }
    }

    /// `scale · S_k` on its own block, and the block's column range (`0..p` for a dense root).
    pub fn scaled_block_local(&self, scale: f64) -> (Array2<f64>, usize, usize) {
        match self {
            Self::DenseRoot(root) => {
                let mut out = penalty_root_gram(root.view());
                out *= scale;
                let p = out.nrows();
                (out, 0, p)
            }
            Self::BlockRoot {
                root, start, end, ..
            } => {
                let mut block = penalty_root_gram(root.view());
                block *= scale;
                (block, *start, *end)
            }
        }
    }

    /// Whether the root is stored on a block of columns.
    pub fn is_block_local(&self) -> bool {
        matches!(self, Self::BlockRoot { .. })
    }

    /// The scaled root `√scale · R_k` on its own block, and the block's column range, so that
    /// `scale · S_k = rootᵀ root` there. `None` when `scale` is negative or not finite.
    ///
    /// Prefer it to [`Self::scaled_block_local`] for traces against `H⁻¹` or `S_λ⁻¹`. A squared
    /// `S_k` carries the root's rounding linearly, and the inverse divides it by the smallest
    /// eigenvalue: an error `O(ε·κ)` on a trace that is at most `rank(S_k)`. A Gram formed from the
    /// root squares that residual instead (#2644).
    pub fn scaled_block_root(&self, scale: f64) -> Option<(Array2<f64>, usize, usize)> {
        if !(scale.is_finite() && scale >= 0.0) {
            return None;
        }
        let sqrt_scale = scale.sqrt();
        match self {
            Self::DenseRoot(root) => Some((root * sqrt_scale, 0, root.ncols())),
            Self::BlockRoot {
                root, start, end, ..
            } => Some((root * sqrt_scale, *start, *end)),
        }
    }

    /// `scale · S_k v`, formed through the root.
    pub fn scaled_matvec(&self, v: &Array1<f64>, scale: f64) -> Array1<f64> {
        match self {
            Self::DenseRoot(root) => {
                let root_v = root.dot(v);
                let mut out = root.t().dot(&root_v);
                out *= scale;
                out
            }
            Self::BlockRoot {
                root, start, end, ..
            } => {
                let mut out = Array1::zeros(v.len());
                let v_block = v.slice(ndarray::s![*start..*end]);
                let root_v = root.dot(&v_block);
                let mut block_result = root.t().dot(&root_v);
                block_result *= scale;
                out.slice_mut(ndarray::s![*start..*end])
                    .assign(&block_result);
                out
            }
        }
    }

    /// A signature of the penalty itself, whatever its place in the joint coefficient vector.
    ///
    /// It is a hash of the rank, the block width and three invariants of the spectrum of
    /// `S_k = R_kᵀ R_k`; the position `start` does not enter. Writing `s(z) + s(x)` for
    /// `s(x) + s(z)`, or `te(z, x)` for `te(x, z)`, permutes the coordinates but leaves each key as
    /// it is. The outer REML driver sorts on it, so the optimizer sees one coordinate order and a
    /// flat double-penalty valley resolves the same way for every term order (#1538, #1539).
    pub fn canonical_structural_key(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();

        // Round `ln|v|` to 6 decimals (about 1e-6 relative), so rounding in equivalent roots rarely
        // separates their keys.
        let quant = |v: f64| -> i64 {
            // Zero has no logarithm; every other value is quantised, however small.
            if !v.is_finite() || v == 0.0 {
                return 0;
            }
            let q = (v.abs().ln() * 1.0e6).round() as i64;
            if v < 0.0 { -q } else { q }
        };

        match self {
            Self::DenseRoot(root) | Self::BlockRoot { root, .. } => {
                0u8.hash(&mut hasher);
                root.nrows().hash(&mut hasher); // rank
                root.ncols().hash(&mut hasher); // block width
                // The power sums Σλ, Σλ² (= ‖S_k‖²_F) and Σλ³ of the eigenvalues of S_k are
                // unchanged by an orthonormal change of basis and need no eigendecomposition. A
                // diagonal S_k has its diagonal as spectrum.
                let (trace1, frob_sq, trace3) = match penalty_root_gram_diagonal(root.view()) {
                    Some(d) => (
                        d.sum(),
                        d.iter().map(|&x| x * x).sum::<f64>(),
                        d.iter().map(|&x| x * x * x).sum::<f64>(),
                    ),
                    None => {
                        let sk = root.t().dot(root);
                        let n = sk.nrows().min(sk.ncols());
                        let trace1 = (0..n).map(|i| sk[[i, i]]).sum::<f64>();
                        let frob_sq = sk.iter().map(|&x| x * x).sum::<f64>(); // = Σλ²
                        let sk3diag = sk.dot(&sk).dot(&sk);
                        let trace3 = (0..n).map(|i| sk3diag[[i, i]]).sum::<f64>();
                        (trace1, frob_sq, trace3)
                    }
                };
                let mut invariants = [quant(trace1), quant(frob_sq), quant(trace3)];
                invariants.sort_unstable();
                invariants.hash(&mut hasher);
            }
        }

        hasher.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, array};

    #[test]
    fn apply_penalty_scale_two_doubles_beta_for_identity_root() {
        let pc = PenaltyCoordinate::from_dense_root(Array2::eye(2));
        let beta = array![3.0_f64, 4.0];
        let out = pc.apply_penalty(&beta, 2.0);
        assert!((out[0] - 6.0).abs() < 1e-12);
        assert!((out[1] - 8.0).abs() < 1e-12);
    }

    // ─── #2454: null-split projection ───────────────────────────────────────

    /// `Π S Π` must be the penalty the criterion applies, and the quadratic at
    /// any β must equal the quadratic of the UNprojected penalty at `Πβ`.
    ///
    /// That identity is the whole reason the projection is legitimate: it lets
    /// the outer ρ-derivative multiply `q_k` by `λ_k` and still be the exact
    /// derivative of the criterion's own penalty energy.
    #[test]
    fn projection_equals_the_unprojected_quadratic_at_the_projected_beta() {
        // A rank-2 penalty on R^3 whose range deliberately overlaps the
        // direction that will be declared null.
        let root = array![[1.0_f64, 2.0, 0.5], [0.0, 1.0, -3.0]];
        let coord = PenaltyCoordinate::from_dense_root(root);
        // One orthonormal declared-null direction.
        let n = 1.0_f64 / 3.0_f64.sqrt();
        let null_basis = array![[n], [n], [n]];

        let projected = coord.project_out_null_directions(null_basis.view());
        let beta = array![0.7_f64, -1.3, 2.1];
        let coefficient = null_basis.column(0).dot(&beta);
        let beta_projected = &beta - &(&null_basis.column(0).to_owned() * coefficient);

        let via_projected_penalty = projected.quadratic(&beta, 1.0);
        let via_projected_beta = coord.quadratic(&beta_projected, 1.0);
        assert!(
            (via_projected_penalty - via_projected_beta).abs()
                <= 1e-12 * via_projected_beta.abs().max(1.0),
            "Pi S Pi at beta = {via_projected_penalty:.12e} must equal S at Pi beta = \
             {via_projected_beta:.12e}"
        );

        // And it must actually have removed something: the declared-null
        // direction now costs nothing.
        let null_direction = null_basis.column(0).to_owned();
        assert!(
            coord.quadratic(&null_direction, 1.0) > 1e-6,
            "fixture must have real support on the direction being projected out"
        );
        assert!(
            projected.quadratic(&null_direction, 1.0) <= 1e-24,
            "projected penalty must annihilate the declared-null direction, got {:.3e}",
            projected.quadratic(&null_direction, 1.0)
        );
    }

    /// A block-local null basis must leave a block-local coordinate block-local.
    ///
    /// The non-overlapping reparameterization path builds `q_null` with strictly
    /// block-local columns, so this is the common case; forcing a dense p-wide
    /// root there would cost every block-local trace fast path for nothing.
    #[test]
    fn block_local_null_basis_preserves_the_block_chart() {
        let coord = PenaltyCoordinate::from_block_root(array![[1.0_f64, 1.0], [0.0, 2.0]], 1, 3, 5);
        let n = 1.0_f64 / 2.0_f64.sqrt();
        // Supported only on columns 1..3 — the coordinate's own block.
        let null_basis = array![[0.0_f64], [n], [-n], [0.0], [0.0]];

        let projected = coord.project_out_null_directions(null_basis.view());
        assert!(
            matches!(
                projected,
                PenaltyCoordinate::BlockRoot {
                    start: 1,
                    end: 3,
                    ..
                }
            ),
            "a block-local null basis must not densify the coordinate"
        );
        assert_eq!(projected.dim(), 5);

        // A null basis that straddles blocks genuinely cannot stay block-local.
        let straddling = array![[n], [n], [0.0], [0.0], [0.0]];
        let densified = coord.project_out_null_directions(straddling.view());
        assert!(
            matches!(densified, PenaltyCoordinate::DenseRoot(_)),
            "a straddling null basis must produce a dense coordinate rather than \
             silently dropping the out-of-block support"
        );
        assert_eq!(densified.dim(), 5);
        // Same identity as above must still hold on the densified route.
        let beta = array![0.5_f64, -1.5, 2.25, 3.0, -0.75];
        let coefficient = straddling.column(0).dot(&beta);
        let beta_projected = &beta - &(&straddling.column(0).to_owned() * coefficient);
        assert!(
            (densified.quadratic(&beta, 1.0) - coord.quadratic(&beta_projected, 1.0)).abs()
                <= 1e-12
        );
    }

    /// The block-local projection primitive reproduces the dense
    /// `R_full − (R_full N) Nᵀ` in each of its three outcomes, without ever
    /// being handed the full-width root.
    #[test]
    fn projected_block_root_matches_the_dense_projection() {
        let root = array![[1.0_f64, 0.5, -0.25], [0.0, 2.0, 0.75]];
        let (start, end, total) = (2, 5, 7);
        let mut full = Array2::<f64>::zeros((2, total));
        full.slice_mut(ndarray::s![.., start..end]).assign(&root);
        let dense = |null_basis: &Array2<f64>| &full - &full.dot(null_basis).dot(&null_basis.t());
        let n = 1.0_f64 / 2.0_f64.sqrt();

        // Null directions only on columns outside the block: `R N = 0`.
        let outside = array![[n], [n], [0.0], [0.0], [0.0], [0.0], [0.0]];
        let unchanged = project_block_root_out_of_null_directions(
            root.view(),
            start,
            end,
            total,
            outside.view(),
        );
        assert!(matches!(unchanged, ProjectedBlockRoot::Unchanged));
        assert_eq!(dense(&outside), full);

        // Null direction inside the block: the projection stays block-local.
        let inside = array![[0.0_f64], [0.0], [n], [0.0], [-n], [0.0], [0.0]];
        let local = project_block_root_out_of_null_directions(
            root.view(),
            start,
            end,
            total,
            inside.view(),
        );
        let expected = dense(&inside);
        let ProjectedBlockRoot::BlockLocal { block, moved } = &local else {
            panic!("a block-supported null basis must stay block-local, got {local:?}");
        };
        let gap = (&expected.slice(ndarray::s![.., start..end]) - block)
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        assert!(gap <= 1e-15, "block-local projection gap {gap:e}");
        assert!(
            expected
                .slice(ndarray::s![.., ..start])
                .iter()
                .chain(expected.slice(ndarray::s![.., end..]).iter())
                .all(|value| *value == 0.0)
        );
        let dense_moved = (&expected - &full)
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        assert!((moved - dense_moved).abs() <= 1e-15);

        // Null direction straddling the block edge: full-width support.
        let straddling = array![[0.0_f64], [n], [n], [0.0], [0.0], [0.0], [0.0]];
        let wide = project_block_root_out_of_null_directions(
            root.view(),
            start,
            end,
            total,
            straddling.view(),
        );
        let expected = dense(&straddling);
        let ProjectedBlockRoot::FullWidth { root: projected, moved } = &wide else {
            panic!("a straddling null basis must widen the root, got {wide:?}");
        };
        let gap = (&expected - projected)
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        assert!(gap <= 1e-15, "full-width projection gap {gap:e}");
        let dense_moved = (&expected - &full)
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        assert!((moved - dense_moved).abs() <= 1e-15);
    }
}
