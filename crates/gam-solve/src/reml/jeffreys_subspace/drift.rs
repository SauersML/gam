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
use super::{JointJeffreysExplicitMixedTraceWeights, JointJeffreysPlan, conjugate};
use gam_linalg::matrix::symmetrize_in_place;
use gam_problem::custom_family::{
    jeffreys_rotated_axis_rows, jeffreys_symmetric_basis_contraction,
};
use ndarray::{Array1, Array2, ArrayView2};
use std::sync::Arc;

/// `{Uᵀ M_a U}` for one matrix `M_a` per coefficient, row `a` holding `vec(sym(Uᵀ M_a U))`: the
/// information's derivatives along a direction and each coefficient axis, rotated once for
/// every pair of an outer Hessian that reads the direction (#979, #1082).
pub struct JeffreysRotatedAxes {
    rows: Array2<f64>,
}

/// What a second derivative reads of one direction `u`.
pub struct JeffreysDirectionFrame {
    /// `E = Uᵀ D I[u] U`.
    information: Array2<f64>,
    /// `{Uᵀ D²I[u, e_a] U}`.
    axes: JeffreysRotatedAxes,
    /// `∂_u Dd[A_a] = D²d[E, A_a] + Dd[∂_u A_a]`.
    first: Array2<f64>,
}

impl JeffreysDirectionFrame {
    pub fn axes(&self) -> &JeffreysRotatedAxes {
        &self.axes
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

/// `sym(Uᵀ M U)`.
fn rotated(information: &Array2<f64>, basis: &Array2<f64>) -> Result<Array2<f64>, String> {
    let p = basis.nrows();
    if information.dim() != (p, p) {
        return Err(format!(
            "an information derivative has shape {:?}, expected {p} coefficients",
            information.dim()
        ));
    }
    Ok(jeffreys_symmetric_basis_contraction(information.view(), basis.view()))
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

    fn rotated(&self, information: &Array2<f64>) -> Result<Array2<f64>, String> {
        rotated(information, &self.basis)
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

    /// `D³d[E, F, A]` for every row `A`. The map is linear in `A`; it is assembled for one output
    /// row at a time, so the `m² × m²` map is never stored.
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
            for j in 0..m {
                for k in 0..m {
                    for l in 0..m {
                        let c = self.differences.quadruple([i, k, l, j]);
                        map[[j, l * m + j]] += c * (e[[i, k]] * f[[k, l]] + f[[i, k]] * e[[k, l]]);
                        map[[j, k * m + l]] += c * (e[[i, k]] * f[[l, j]] + f[[i, k]] * e[[l, j]]);
                        map[[j, i * m + k]] += c * (e[[k, l]] * f[[l, j]] + f[[k, l]] * e[[l, j]]);
                    }
                }
            }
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
        information: &Array2<f64>,
        axes: &JeffreysRotatedAxes,
    ) -> Result<Array2<f64>, String> {
        self.curvature_drift_from_contractions(information, &axes.rows.dot(&self.weighted.t()))
    }

    /// [`Self::curvature_drift`] from `contractions[[a, b]] = ⟨∂_u D I[e_a], U·Dd[A_b]·Uᵀ⟩`.
    pub fn curvature_drift_from_contractions(
        &self,
        information: &Array2<f64>,
        contractions: &Array2<f64>,
    ) -> Result<Array2<f64>, String> {
        if contractions.dim() != (self.p, self.p) {
            return Err(format!(
                "the contracted information derivatives have shape {:?}, expected {} coefficients",
                contractions.dim(),
                self.p
            ));
        }
        let moved = self.second_order_rows(&self.rows, &self.rotated(information)?);
        let drift = (moved.dot(&self.rows.t()) + contractions + &contractions.t()) * -0.5;
        Self::closed(drift, "curvature drift")
    }

    /// The share of `∂_u∂_v H_Φ` that `u` has in every pair, from `∂_u I` and `{∂_u D I[e_a]}`.
    pub fn direction_frame(
        &self,
        information: &Array2<f64>,
        axes: JeffreysRotatedAxes,
    ) -> Result<JeffreysDirectionFrame, String> {
        let information = self.rotated(information)?;
        let first = self.second_order_rows(&self.rows, &information)
            + self.differences.first_order_rows(&axes.rows);
        Ok(JeffreysDirectionFrame { information, axes, first })
    }

    /// `∂_u∂_v H_Φ` from the frames of `u` and `v`, `∂_u∂_v I` and `{∂_u∂_v D I[e_a]}`.
    pub fn curvature_second_drift(
        &self,
        u: &JeffreysDirectionFrame,
        v: &JeffreysDirectionFrame,
        information: &Array2<f64>,
        axes: &JeffreysRotatedAxes,
    ) -> Result<Array2<f64>, String> {
        let moved = self.third_order_rows(&self.rows, &u.information, &v.information)
            + self.second_order_rows(&self.rows, &self.rotated(information)?)
            + self.second_order_rows(&v.axes.rows, &u.information)
            + self.second_order_rows(&u.axes.rows, &v.information)
            + self.differences.first_order_rows(&axes.rows);
        let drift = moved.dot(&self.rows.t())
            + u.first.dot(&v.axes.rows.t())
            + v.first.dot(&u.axes.rows.t())
            + self.weighted.dot(&axes.rows.t());
        Self::closed(drift * -0.5, "second curvature drift")
    }

    fn closed(drift: Array2<f64>, what: &str) -> Result<Array2<f64>, String> {
        let mut drift = drift.as_standard_layout().to_owned();
        symmetrize_in_place(&mut drift);
        finite(drift, what)
    }

    /// `∂_u C·v` from `∂_u I`, `{D²I[v, e_a]}` and `{∂_u D²I[v, e_a]}`.
    pub fn completion_drift_action(
        &self,
        information: &Array2<f64>,
        axes_v: &JeffreysRotatedAxes,
        moved_axes_v: &JeffreysRotatedAxes,
    ) -> Result<Array1<f64>, String> {
        let moved = self.first_order(&self.rotated(information)?);
        let action = axes_v.rows.dot(&vectorized(&moved))
            + moved_axes_v.rows.dot(&vectorized(&self.kernel()));
        finite(action * -0.5, "completion drift")
    }

    /// `∂_u C` from `∂_u I`. `contracted(W)` is `{⟨W, D²I[e_a, e_b]⟩}` and `along_u` its motion.
    pub fn completion_drift(
        &self,
        information: &Array2<f64>,
        contracted: &dyn Fn(&Array2<f64>) -> Result<Array2<f64>, String>,
        along_u: &dyn Fn(&Array2<f64>) -> Result<Array2<f64>, String>,
    ) -> Result<Array2<f64>, String> {
        let moved = self.first_order(&self.rotated(information)?);
        let drift = contracted(&self.ambient(&moved))? + along_u(&self.ambient(&self.kernel()))?;
        Self::closed(drift * -0.5, "completion drift")
    }

    /// `∂_u∂_v C` from `∂_u I`, `∂_v I` and `∂_u∂_v I`; the contractions are those of
    /// [`Self::completion_drift`] and their motion along `u`, `v` and both.
    pub fn completion_second_drift(
        &self,
        [information_u, information_v, information_uv]: [&Array2<f64>; 3],
        contracted: &dyn Fn(&Array2<f64>) -> Result<Array2<f64>, String>,
        along_u: &dyn Fn(&Array2<f64>) -> Result<Array2<f64>, String>,
        along_v: &dyn Fn(&Array2<f64>) -> Result<Array2<f64>, String>,
        along_both: &dyn Fn(&Array2<f64>) -> Result<Array2<f64>, String>,
    ) -> Result<Array2<f64>, String> {
        let e = self.rotated(information_u)?;
        let f = self.rotated(information_v)?;
        let g = self.rotated(information_uv)?;
        let drift = contracted(&self.ambient(&self.second_kernel(&e, &f, &g)))?
            + along_v(&self.ambient(&self.first_order(&e)))?
            + along_u(&self.ambient(&self.first_order(&f)))?
            + along_both(&self.ambient(&self.kernel()))?;
        Self::closed(drift * -0.5, "second completion drift")
    }

    /// `∂_u ∇Φ` at fixed coefficients, from `∂_u I` and `{∂_u D I[e_a]}`. Without the axes it is
    /// the part `∂_u I` gives, for a caller that contracts the axes itself.
    pub fn explicit_score(
        &self,
        information: &Array2<f64>,
        axes: Option<&JeffreysRotatedAxes>,
    ) -> Result<Array1<f64>, String> {
        let mut score = self.weighted.dot(&vectorized(&self.rotated(information)?));
        if let Some(axes) = axes {
            score += &axes.rows.dot(&vectorized(&self.kernel()));
        }
        finite(score * 0.5, "explicit score")
    }

    /// `∂_u∂_v ∇Φ` at fixed coefficients, from the information's derivatives along `u`, `v` and
    /// both, and their coefficient-axis derivatives.
    pub fn explicit_score_pair(
        &self,
        u: &JeffreysDirectionFrame,
        v: &JeffreysDirectionFrame,
        information: &Array2<f64>,
        axes: &JeffreysRotatedAxes,
    ) -> Result<Array1<f64>, String> {
        let (e, f) = (&u.information, &v.information);
        let kernel = self.second_kernel(e, f, &self.rotated(information)?);
        let score = self.rows.dot(&vectorized(&kernel))
            + v.axes.rows.dot(&vectorized(&self.first_order(e)))
            + u.axes.rows.dot(&vectorized(&self.first_order(f)))
            + axes.rows.dot(&vectorized(&self.kernel()));
        finite(score * 0.5, "second explicit score")
    }
}

impl JointJeffreysPlan {
    /// `∂_s Φ` at fixed coefficients, from `∂_s I` (gam#1607).
    pub fn explicit_param_derivative(&self, information: &Array2<f64>) -> Result<f64, String> {
        let moved = rotated(information, &self.basis)?;
        Ok(0.5 * self.differences.slopes().dot(&moved.diag()))
    }

    /// The weights that contract `D I` and `D ∂_s I` along any direction to that direction's
    /// derivative of `∂_s Φ`: `∇_I Φ = ½·U·K·Uᵀ` and its motion with `∂_s I`.
    pub fn explicit_param_mixed_trace_weights(
        &self,
        information: &Array2<f64>,
    ) -> Result<JointJeffreysExplicitMixedTraceWeights, String> {
        let m = self.evals.len();
        let pairs = self.differences.pairs();
        let mut moved = rotated(information, &self.basis)?;
        for ((i, j), value) in moved.indexed_iter_mut() {
            *value *= 0.5 * pairs[i * m + j];
        }
        let kernel = Array2::from_diag(&(self.differences.slopes() * 0.5));
        Ok(JointJeffreysExplicitMixedTraceWeights {
            beta_information: finite(conjugate(self.basis.view(), &moved), "mixed weight")?,
            mixed_information: finite(conjugate(self.basis.view(), &kernel), "mixed weight")?,
        })
    }
}
