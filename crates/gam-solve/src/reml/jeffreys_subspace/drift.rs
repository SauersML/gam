//! Derivatives of the Jeffreys term's score and curvature at one coefficient point.
//!
//! Everything is written in the information's eigenbasis `U` on the prior's span. With `d = φ'`
//! read as a matrix function, `A_a = Uᵀ D I[e_a] U` and `K = d(Uᵀ I U)`,
//!
//! ```text
//! ∇Φ_a = ½⟨K, A_a⟩,   H_Φ[a, b] = −½⟨Dd[A_a], A_b⟩,   C[a, b] = −½⟨K, Uᵀ D²I[e_a, e_b] U⟩,
//! ```
//!
//! and `H_Φ + C = −∇²Φ`. The Fréchet derivatives of `d` are sums over its divided differences, so
//! the motion of the eigenvectors is in them, repeated eigenvalues included.
use super::spectral::DividedDifferences;
use super::{JointJeffreysPlan, conjugate};
use gam_linalg::faer_ndarray::{fast_ab, fast_atb, fast_atv};
use gam_linalg::matrix::symmetrize_in_place;
use gam_problem::custom_family::{
    jeffreys_rotated_axis_rows, jeffreys_symmetric_basis_contraction,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use std::sync::Arc;

/// `sym(Uᵀ M U)` for a derivative `M` of the information, the only form this module reads.
pub struct JeffreysRotated(pub(super) Array2<f64>);

/// `{Uᵀ M_a U}` for one matrix `M_a` per coefficient, row `a` holding `vec(sym(Uᵀ M_a U))`: the
/// information's derivatives along a direction and each coefficient axis, rotated once for
/// every pair of an outer Hessian that reads the direction (#979, #1082).
pub struct JeffreysRotatedAxes {
    pub(super) rows: Array2<f64>,
}

impl JeffreysRotatedAxes {
    /// `Σ_a v_a·Uᵀ M_a U`: the derivative along `v` from those along the axes.
    pub fn along(&self, v: &Array1<f64>) -> JeffreysRotated {
        summed_rows(&self.rows, v)
    }
}

/// What a second derivative reads of one direction `u`.
pub struct JeffreysDirectionFrame {
    /// `E = Uᵀ D I[u] U`.
    information: JeffreysRotated,
    /// `{Uᵀ D²I[u, e_a] U}`.
    axes: JeffreysRotatedAxes,
    /// `∂_u Dd[A_a] = D²d[E, A_a] + Dd[∂_u A_a]`.
    first: Array2<f64>,
}

impl JeffreysDirectionFrame {
    pub fn information(&self) -> &JeffreysRotated {
        &self.information
    }

    pub fn axes(&self) -> &JeffreysRotatedAxes {
        &self.axes
    }

    /// The frame of `Σ_j α_j·u_j` from those of the `u_j`, in which every part is linear.
    pub fn combination<'a>(parts: impl IntoIterator<Item = (f64, &'a Self)>) -> Option<Self> {
        let mut parts = parts.into_iter();
        let (weight, first) = parts.next()?;
        let mut sum = Self {
            information: JeffreysRotated(&first.information.0 * weight),
            axes: JeffreysRotatedAxes { rows: &first.axes.rows * weight },
            first: &first.first * weight,
        };
        for (weight, part) in parts {
            sum.information.0.scaled_add(weight, &part.information.0);
            sum.axes.rows.scaled_add(weight, &part.axes.rows);
            sum.first.scaled_add(weight, &part.first);
        }
        Some(sum)
    }
}

/// The spectrum of the information at one coefficient point and its rotated coefficient-axis
/// derivatives, which every derivative there shares.
pub struct JeffreysHphiDriftBase {
    p: usize,
    m: usize,
    basis: Array2<f64>,
    differences: Arc<DividedDifferences>,
    /// `vec(A_a)`, one row per coefficient.
    rows: Array2<f64>,
    /// `vec(Dd[A_a])`.
    weighted: Array2<f64>,
    /// Accounts for `rows`, `weighted` and the divided differences of three nodes.
    _reservation: gam_runtime::resource::MemoryReservation,
}

fn finite<D: ndarray::Dimension>(
    result: ndarray::Array<f64, D>,
    what: &str,
) -> Result<ndarray::Array<f64, D>, String> {
    if result.iter().all(|value| value.is_finite()) {
        Ok(result)
    } else {
        Err(format!("the Jeffreys term's {what} is not finite"))
    }
}

/// `Σ_a v_a·rows[a]`, each row an `m × m` matrix.
fn summed_rows(rows: &Array2<f64>, v: &Array1<f64>) -> JeffreysRotated {
    let m = rows.ncols().isqrt();
    let sum = fast_atv(rows, v);
    JeffreysRotated(sum.into_shape_with_order((m, m)).expect("each axis row holds one m x m block"))
}

fn vectorized(matrix: &Array2<f64>) -> Array1<f64> {
    matrix.iter().copied().collect()
}

impl JeffreysHphiDriftBase {
    /// From the plan of the information and `{vec(sym(Uᵀ D I[e_a] U))}`, with `U` =
    /// [`JointJeffreysPlan::ambient_eigenbasis`].
    pub fn new(plan: &JointJeffreysPlan, rows: Array2<f64>) -> Result<Self, String> {
        let (p, m) = plan.basis.dim();
        plan.expect_rotated_rows(&rows)?;
        let _reservation = gam_runtime::resource::MemoryGovernor::global()
            .try_reserve_dense_f64_copies(2 * p + m, m * m, 1, "Jeffreys curvature drift base")
            .map_err(|refusal| refusal.to_string())?;
        Ok(Self {
            p,
            m,
            basis: plan.basis.clone(),
            differences: Arc::clone(&plan.differences),
            weighted: plan.differences.first_order_rows(&rows),
            rows,
            _reservation,
        })
    }

    /// The eigenbasis `U` a family rotates its axis derivatives into.
    pub fn ambient_eigenbasis(&self) -> ArrayView2<'_, f64> {
        self.basis.view()
    }

    /// Rotate `{M_a}` into the eigenbasis.
    pub fn rotate_axes(&self, axes: &[Array2<f64>]) -> Result<JeffreysRotatedAxes, String> {
        self.rotated_axes_from_rows(jeffreys_rotated_axis_rows(axes, self.basis.view())?)
    }

    /// Rows a family has already rotated.
    pub fn rotated_axes_from_rows(&self, rows: Array2<f64>) -> Result<JeffreysRotatedAxes, String> {
        if rows.dim() != (self.p, self.m * self.m) {
            return Err(format!(
                "the rotated information derivatives have shape {:?}, expected ({}, {})",
                rows.dim(),
                self.p,
                self.m * self.m
            ));
        }
        Ok(JeffreysRotatedAxes { rows })
    }

    /// A derivative of the information that is given over the coefficients.
    pub fn rotate(&self, information: &Array2<f64>) -> Result<JeffreysRotated, String> {
        let p = self.p;
        if information.dim() != (p, p) {
            return Err(format!(
                "an information derivative has shape {:?}, expected {p} coefficients",
                information.dim()
            ));
        }
        let basis = self.basis.view();
        Ok(JeffreysRotated(jeffreys_symmetric_basis_contraction(information.view(), basis)))
    }

    /// `Uᵀ D I[u] U`, a sum of the axis derivatives at hand.
    pub fn information(&self, u: &Array1<f64>) -> JeffreysRotated {
        summed_rows(&self.rows, u)
    }

    /// `Dd[E]`.
    fn first_order(&self, e: &Array2<f64>) -> Array2<f64> {
        let pairs = self.differences.pairs();
        Array2::from_shape_fn((self.m, self.m), |(i, j)| pairs[i * self.m + j] * e[[i, j]])
    }

    /// `D²d[E, F]`.
    fn second_order(&self, e: &Array2<f64>, f: &Array2<f64>) -> Array2<f64> {
        let m = self.m;
        let triples = self.differences.triples();
        Array2::from_shape_fn((m, m), |(i, j)| {
            (0..m)
                .map(|k| {
                    triples[(i * m + k) * m + j]
                        * (e[[i, k]] * f[[k, j]] + f[[i, k]] * e[[k, j]])
                })
                .sum()
        })
    }

    /// `∂_u∂_v K` from `E = Uᵀ D I[u] U`, `F` along `v`, and `G = Uᵀ D²I[u, v] U`.
    fn second_kernel(&self, e: &Array2<f64>, f: &Array2<f64>, g: &Array2<f64>) -> Array2<f64> {
        self.second_order(e, f) + self.first_order(g)
    }

    /// `U·M·Uᵀ`.
    fn ambient(&self, reduced: &Array2<f64>) -> Array2<f64> {
        conjugate(self.basis.view(), reduced)
    }

    /// `K` in the eigenbasis.
    fn kernel(&self) -> Array2<f64> {
        Array2::from_diag(self.differences.slopes())
    }

    /// `D²d[E, A]` for every row `A`.
    fn second_order_rows(&self, rows: &Array2<f64>, e: &Array2<f64>) -> Array2<f64> {
        use rayon::iter::{IndexedParallelIterator, ParallelIterator};
        use rayon::slice::{ParallelSlice, ParallelSliceMut};
        let m = self.m;
        let squared = m * m;
        let mut out = Array2::zeros(rows.raw_dim());
        if squared == 0 {
            return out;
        }
        let triples = self.differences.triples();
        let rows = rows.as_standard_layout();
        let input = rows.as_slice().expect("standard-layout axis rows");
        let e = e.as_standard_layout();
        let e = e.as_slice().expect("standard-layout spectral direction");
        let output = out.as_slice_mut().expect("freshly allocated rows are contiguous");
        // For a fixed (i, k) the j sweep reads three contiguous rows and vectorizes (#979).
        let rows_per_task = (1usize << 15).div_ceil(squared.saturating_mul(m)).max(1);
        output
            .par_chunks_exact_mut(squared)
            .zip(input.par_chunks_exact(squared))
            .with_min_len(rows_per_task)
            .for_each(|(target, source)| {
                for i in 0..m {
                    let target_i = &mut target[i * m..(i + 1) * m];
                    for k in 0..m {
                        let (e_ik, source_ik) = (e[i * m + k], source[i * m + k]);
                        let start = (i * m + k) * m;
                        for (((value, &coefficient), &source_kj), &e_kj) in target_i
                            .iter_mut()
                            .zip(&triples[start..start + m])
                            .zip(&source[k * m..(k + 1) * m])
                            .zip(&e[k * m..(k + 1) * m])
                        {
                            *value += coefficient * (e_ik * source_kj + source_ik * e_kj);
                        }
                    }
                }
            });
        out
    }

    /// The terms of row `i` of `D³d[E, F, A]`, which is linear in `A`: with each
    /// `(at, x, y)` of `term(j, c, …)`, entry `j` gains `c·(E_x F_y + F_x E_y)·vec(A)[at]`.
    fn third_order_terms(
        &self,
        i: usize,
        mut term: impl FnMut(usize, f64, [(usize, [usize; 2], [usize; 2]); 3]),
    ) {
        let m = self.m;
        for j in 0..m {
            for k in 0..m {
                for l in 0..m {
                    let c = self.differences.quadruple([i, k, l, j]);
                    let parts = [
                        (l * m + j, [i, k], [k, l]),
                        (k * m + l, [i, k], [l, j]),
                        (i * m + k, [k, l], [l, j]),
                    ];
                    term(j, c, parts);
                }
            }
        }
    }

    /// `D³d[E, F, A]` for every row `A`, one output row at a time, so that the `m² × m²` map is
    /// never stored.
    fn third_order_rows(
        &self,
        rows: &Array2<f64>,
        e: &Array2<f64>,
        f: &Array2<f64>,
    ) -> Array2<f64> {
        let m = self.m;
        let mut out = Array2::zeros(rows.raw_dim());
        let mut map = Array2::<f64>::zeros((m, m * m));
        for i in 0..m {
            map.fill(0.0);
            self.third_order_terms(i, |j, c, parts| {
                for (at, x, y) in parts {
                    map[[j, at]] += c * (e[x] * f[y] + f[x] * e[y]);
                }
            });
            out.slice_mut(ndarray::s![.., i * m..(i + 1) * m])
                .assign(&rows.dot(&map.t()));
        }
        out
    }

    /// `U·Dd[A_b]·Uᵀ`, one per coefficient. For a symmetric `M`, `⟨sym(UᵀMU), Dd[A_b]⟩` is
    /// `⟨M, U·Dd[A_b]·Uᵀ⟩`, so a family that contracts its axis derivatives with these never
    /// forms them ([`Self::curvature_drift_from_contractions`]).
    pub fn ambient_axis_kernels(&self) -> Vec<Array2<f64>> {
        self.weighted
            .outer_iter()
            .map(|row| {
                let weighted = Array2::from_shape_vec((self.m, self.m), row.to_vec())
                    .expect("each axis row holds one m x m block");
                self.ambient(&weighted)
            })
            .collect()
    }

    /// `∂_u H_Φ` from `∂_u I` and `{∂_u D I[e_a]}`.
    pub fn curvature_drift(
        &self,
        information: &JeffreysRotated,
        axes: &JeffreysRotatedAxes,
    ) -> Result<Array2<f64>, String> {
        self.curvature_drift_from_contractions(information, &axes.rows.dot(&self.weighted.t()))
    }

    /// [`Self::curvature_drift`] from `contractions[[a, b]] = ⟨∂_u D I[e_a], U·Dd[A_b]·Uᵀ⟩`.
    pub fn curvature_drift_from_contractions(
        &self,
        information: &JeffreysRotated,
        contractions: &Array2<f64>,
    ) -> Result<Array2<f64>, String> {
        if contractions.dim() != (self.p, self.p) {
            return Err(format!(
                "the contracted information derivatives have shape {:?}, expected {} coefficients",
                contractions.dim(),
                self.p
            ));
        }
        let moved = self.second_order_rows(&self.rows, &information.0);
        let drift = (moved.dot(&self.rows.t()) + contractions + &contractions.t()) * -0.5;
        Self::closed(drift, "curvature drift")
    }

    /// The share of `∂_u∂_v H_Φ` that `u` has in every pair, from `∂_u I` and `{∂_u D I[e_a]}`.
    pub fn direction_frame(
        &self,
        information: JeffreysRotated,
        axes: JeffreysRotatedAxes,
    ) -> JeffreysDirectionFrame {
        let first = self.second_order_rows(&self.rows, &information.0)
            + self.differences.first_order_rows(&axes.rows);
        JeffreysDirectionFrame { information, axes, first }
    }

    /// `∂_u∂_v H_Φ` from the frames of `u` and `v`, `∂_u∂_v I` and `{∂_u∂_v D I[e_a]}`.
    pub fn curvature_second_drift(
        &self,
        u: &JeffreysDirectionFrame,
        v: &JeffreysDirectionFrame,
        information: &JeffreysRotated,
        axes: &JeffreysRotatedAxes,
    ) -> Result<Array2<f64>, String> {
        let moved = self.third_order_rows(&self.rows, &u.information.0, &v.information.0)
            + self.second_order_rows(&self.rows, &information.0)
            + self.second_order_rows(&v.axes.rows, &u.information.0)
            + self.second_order_rows(&u.axes.rows, &v.information.0)
            + self.differences.first_order_rows(&axes.rows);
        let drift = moved.dot(&self.rows.t())
            + u.first.dot(&v.axes.rows.t())
            + v.first.dot(&u.axes.rows.t())
            + self.weighted.dot(&axes.rows.t());
        Self::closed(drift * -0.5, "second curvature drift")
    }

    /// What the traces `tr(Fᵀ·∂H_Φ·F)` of an outer Hessian read, for every direction at once.
    pub fn curvature_trace(&self, factor: &Array2<f64>) -> JeffreysCurvatureTrace<'_> {
        let priced = |rows: &Array2<f64>| fast_ab(factor, &fast_atb(factor, rows));
        let traced = priced(&self.rows);
        let m = self.m;
        let mut meets_information = Array2::<f64>::zeros((m, m));
        for (own, other) in self.rows.outer_iter().zip(traced.outer_iter()) {
            let block = |row: ArrayView1<'_, f64>| {
                Array2::from_shape_vec((m, m), row.to_vec()).expect("an axis row is one m x m block")
            };
            meets_information += &self.second_order(&block(own), &block(other));
        }
        JeffreysCurvatureTrace {
            base: self,
            factor: factor.clone(),
            meets_axes: self.differences.first_order_rows(&traced) * -1.0,
            meets_information: vectorized(&meets_information),
            traced,
        }
    }

    fn closed(drift: Array2<f64>, what: &str) -> Result<Array2<f64>, String> {
        let mut drift = drift.as_standard_layout().to_owned();
        symmetrize_in_place(&mut drift);
        finite(drift, what)
    }

    /// `U·K·Uᵀ`.
    pub fn ambient_kernel(&self) -> Array2<f64> {
        self.ambient(&self.kernel())
    }

    /// `{⟨K, Uᵀ M_a U⟩}` for the matrices `M_a` in `axes`.
    pub fn against_kernel(&self, axes: &JeffreysRotatedAxes) -> Array1<f64> {
        axes.rows.dot(&vectorized(&self.kernel()))
    }

    /// `∂_u C·v` from `∂_u I`, `{D²I[v, e_a]}` and `{⟨K, ∂_u D²I[v, e_a]⟩}`.
    pub fn completion_drift_action(
        &self,
        information: &JeffreysRotated,
        axes_v: &JeffreysRotatedAxes,
        moved_against_kernel: &Array1<f64>,
    ) -> Result<Array1<f64>, String> {
        let moved = self.first_order(&information.0);
        let action = axes_v.rows.dot(&vectorized(&moved)) + moved_against_kernel;
        finite(action * -0.5, "completion drift")
    }

    /// `∂_u C` from `∂_u I`. `contracted(W)` is `{⟨W, D²I[e_a, e_b]⟩}` and `along_u` its motion.
    pub fn completion_drift(
        &self,
        information: &JeffreysRotated,
        contracted: &dyn Fn(&Array2<f64>) -> Result<Array2<f64>, String>,
        along_u: &dyn Fn(&Array2<f64>) -> Result<Array2<f64>, String>,
    ) -> Result<Array2<f64>, String> {
        let moved = self.first_order(&information.0);
        let drift = contracted(&self.ambient(&moved))? + along_u(&self.ambient_kernel())?;
        Self::closed(drift * -0.5, "completion drift")
    }

    /// `∂_u∂_v C` from `∂_u I`, `∂_v I` and `∂_u∂_v I`; the contractions are those of
    /// [`Self::completion_drift`] and their motion along `u`, `v` and both.
    pub fn completion_second_drift(
        &self,
        [e, f, g]: [&JeffreysRotated; 3],
        contracted: &dyn Fn(&Array2<f64>) -> Result<Array2<f64>, String>,
        along_u: &dyn Fn(&Array2<f64>) -> Result<Array2<f64>, String>,
        along_v: &dyn Fn(&Array2<f64>) -> Result<Array2<f64>, String>,
        along_both: &dyn Fn(&Array2<f64>) -> Result<Array2<f64>, String>,
    ) -> Result<Array2<f64>, String> {
        let drift = contracted(&self.ambient(&self.second_kernel(&e.0, &f.0, &g.0)))?
            + along_v(&self.ambient(&self.first_order(&e.0)))?
            + along_u(&self.ambient(&self.first_order(&f.0)))?
            + along_both(&self.ambient_kernel())?;
        Self::closed(drift * -0.5, "second completion drift")
    }

    /// `∂_u Φ` at fixed coefficients, from `∂_u I` (gam#1607).
    pub fn explicit_value(&self, information: &JeffreysRotated) -> f64 {
        0.5 * self.differences.slopes().dot(&information.0.diag())
    }

    /// `∂_u∂_v Φ` at fixed coefficients, from the information's derivatives along `u`, `v` and both.
    pub fn explicit_value_pair(
        &self,
        u: &JeffreysRotated,
        v: &JeffreysRotated,
        information: &JeffreysRotated,
    ) -> f64 {
        0.5 * (self.first_order(&u.0) * &v.0).sum() + self.explicit_value(information)
    }

    /// `∂_u ∇Φ` at fixed coefficients, from `∂_u I` and `{∂_u D I[e_a]}`.
    pub fn explicit_score(
        &self,
        information: &JeffreysRotated,
        axes: &JeffreysRotatedAxes,
    ) -> Result<Array1<f64>, String> {
        let score = self.weighted.dot(&vectorized(&information.0)) + self.against_kernel(axes);
        finite(score * 0.5, "explicit score")
    }

    /// `∂_u∂_v ∇Φ` at fixed coefficients, from the information's derivatives along `u`, `v` and
    /// both, and their coefficient-axis derivatives.
    pub fn explicit_score_pair(
        &self,
        u: &JeffreysDirectionFrame,
        v: &JeffreysDirectionFrame,
        information: &JeffreysRotated,
        axes: &JeffreysRotatedAxes,
    ) -> Result<Array1<f64>, String> {
        let (e, f) = (&u.information.0, &v.information.0);
        let kernel = self.second_kernel(e, f, &information.0);
        let score = self.rows.dot(&vectorized(&kernel))
            + v.axes.rows.dot(&vectorized(&self.first_order(e)))
            + u.axes.rows.dot(&vectorized(&self.first_order(f)))
            + self.against_kernel(axes);
        finite(score * 0.5, "second explicit score")
    }
}

/// `tr(Fᵀ·∂H_Φ·F)` for many directions at one point. The drifts of `H_Φ` are sums over pairs of
/// coefficients, and so is the trace, with `G = F·Fᵀ`: one side of each pair meets the other as
/// `Ā_a = Σ_b G_ab A_b`, which no direction enters. A trace is then linear or bilinear in what the
/// directions bring, and no drift is formed.
pub struct JeffreysCurvatureTrace<'a> {
    base: &'a JeffreysHphiDriftBase,
    factor: Array2<f64>,
    /// `vec(Ā_a)`.
    traced: Array2<f64>,
    /// `−vec(Dd[Ā_a])`.
    meets_axes: Array2<f64>,
    /// `vec(Σ_a D²d[A_a, Ā_a])`.
    meets_information: Array1<f64>,
}

impl JeffreysCurvatureTrace<'_> {
    /// `W_a` in row `a`: the shares `Σ_a ⟨Uᵀ D²I[u, e_a] U, W_a⟩` of the trace along `u` and
    /// `Σ_a ⟨Uᵀ D³I[u, v, e_a] U, W_a⟩` of that along `u` and `v` are the family's to contract.
    pub fn axis_weights(&self) -> &Array2<f64> {
        &self.meets_axes
    }

    /// The rest of `tr(Fᵀ·∂_u H_Φ·F)`, as its gradient in `u`.
    pub fn slope(&self) -> Array1<f64> {
        self.base.rows.dot(&self.meets_information) * -0.5
    }

    /// The rest of `tr(Fᵀ·∂_u∂_v H_Φ·F)` for every pair of the columns of `directions`, from their
    /// frames.
    pub fn curvature(
        &self,
        directions: &Array2<f64>,
        frames: &[Arc<JeffreysDirectionFrame>],
    ) -> Result<Array2<f64>, String> {
        let (base, m) = (self.base, self.base.m);
        let count = frames.len();
        if directions.dim() != (base.p, count) {
            return Err(format!(
                "{count} directions of {} coefficients have shape {:?}",
                base.p,
                directions.dim()
            ));
        }
        let mut sum = Array2::<f64>::zeros((count, count));
        for (u, frame) in frames.iter().enumerate() {
            // ∂_u∂_v I meets the slope's kernel, and is `{D²I[u, e_a]}` summed along `v`.
            let along = frame.axes.rows.dot(&self.meets_information);
            sum.row_mut(u).assign(&(directions.t().dot(&along) * 0.5));
            // Each direction's own motion meets the other's axes twice, `D²d[E_u, Ā_a]` in both
            // orders and `Dd` of the priced axes in either.
            let priced = fast_ab(&self.factor, &fast_atb(&self.factor, &frame.axes.rows));
            let whole = base.second_order_rows(&self.traced, &frame.information.0) * 2.0
                + base.differences.first_order_rows(&priced);
            for (v, other) in frames.iter().enumerate() {
                sum[[u, v]] += (&whole * &other.axes.rows).sum();
            }
        }
        let mut sum = &sum + &sum.t();
        // `D³d[E_u, E_v, A_a]` against `Ā_a`.
        for i in 0..m {
            let own = self.traced.slice(ndarray::s![.., i * m..(i + 1) * m]);
            let met = fast_atb(&own, &base.rows);
            base.third_order_terms(i, |j, c, parts| {
                for (at, x, y) in parts {
                    let weight = c * met[[j, at]];
                    for u in 0..count {
                        let e = &frames[u].information.0;
                        for v in 0..=u {
                            let f = &frames[v].information.0;
                            let term = weight * (e[x] * f[y] + f[x] * e[y]);
                            sum[[u, v]] += term;
                            if u != v {
                                sum[[v, u]] += term;
                            }
                        }
                    }
                }
            });
        }
        finite(sum * -0.5, "second curvature trace")
    }
}
