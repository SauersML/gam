//! Traces of the Jeffreys curvature's second drift against one fixed kernel.
//!
//! The outer Hessian reads `D²H_Φ[u, v]` only as `tr(G·D²H_Φ[u, v])` with the log-determinant
//! kernel `G`. With `A_a` the rotated axis derivatives, `B_a = Σ_b G_ab A_b` and `f` the capped
//! inverse, every term but one is a Frobenius product with an object that belongs to one
//! direction or to none. The one left is `Q[u, v] = Σ_a ⟨D³f[E_u, E_v, A_a], B_a⟩`. A four-node
//! divided difference does not depend on the order of its nodes, so the six orderings of `D³f`
//! are three closed four-cycles taken twice, and one sweep over the node pairs sums them for
//! every pair of directions at once: `O((p + K)·m⁴)` for `K` directions, where forming the
//! drifts costs `O(p·m⁴)` for each of the `K(K+1)/2` pairs.
use super::mixed::DirectionChannels;
use super::*;
use ndarray::{Array3, Axis, CowArray, Ix3};

/// [`JeffreysHphiDriftBase`] contracted with one kernel `G = F·Fᵀ`.
pub struct JeffreysDriftTraces<'a> {
    base: &'a JeffreysHphiDriftBase,
    factor: &'a Array2<f64>,
    /// `vec(B_a)`, one axis per row.
    kernel_rows: Array2<f64>,
    /// `vec(Ψ∘B_a)`, one axis per row.
    weighted_rows: Array2<f64>,
    /// `R` with `Σ_a ⟨D²f[E, A_a], B_a⟩ = ⟨E, R⟩`.
    response: Array2<f64>,
    /// `R` for `∂f/∂floor`, where the floor moves.
    floor_response: Option<Array2<f64>>,
    /// `Σ_a ⟨D(∂ᵏf/∂floorᵏ)[A_a], B_a⟩` for `k = 0, 1, 2`.
    constants: [f64; 3],
}

/// What the traces read from one coefficient direction `u`.
pub struct JeffreysTraceDirection {
    /// `E_u = Uᵀ H[u] U`.
    e: Array2<f64>,
    /// `vec(Uᵀ H²[u, e_a] U)`, one axis per row.
    rows: Array2<f64>,
    /// What another direction's `rows` meet in the mixed drift:
    /// `2(D²f[E_u, B] + δfloor·∂f[B]) + Df[G·rows]`.
    paired: Array2<f64>,
    channels: DirectionChannels,
    /// `tr(G·D H_Φ[u])` before the gate and its motion.
    raw: f64,
}

/// The Frobenius product of two matrices of one shape.
fn frobenius(left: &Array2<f64>, right: &Array2<f64>) -> f64 {
    ndarray::Zip::from(left)
        .and(right)
        .fold(0.0, |sum, &l, &r| sum + l * r)
}

/// Rows `vec(X_a)` as the three-way array `[a, i, j]`.
fn axis_matrices(rows: &Array2<f64>, m: usize) -> CowArray<'_, f64, Ix3> {
    rows.to_shape((rows.nrows(), m, m))
        .expect("each axis row holds one m x m block")
}

impl JeffreysHphiDriftBase {
    /// Contract this base with `G = F·Fᵀ` for a `p × r` factor `F`.
    pub fn drift_traces<'a>(
        &'a self,
        factor: &'a Array2<f64>,
    ) -> Result<JeffreysDriftTraces<'a>, String> {
        if factor.nrows() != self.p {
            return Err("Jeffreys drift trace factor dimension mismatch".into());
        }
        self.refuse_inverse_kernel_branch_boundary()?;
        let m = self.m;
        let kernel_rows = through_factor(factor, &self.a_rows);
        let weighted_rows = through_factor(factor, &self.aw_rows);
        let divided = self.divided_differences();
        let constants = std::array::from_fn(|order| {
            frobenius(&self.inverse_frechet_rows(&self.a_rows, &[], order), &kernel_rows)
        });
        let (a, b) = (axis_matrices(&self.a_rows, m), axis_matrices(&kernel_rows, m));
        let response = |order: usize| {
            let table = divided.triples(order);
            let mut sum = Array2::<f64>::zeros((m, m));
            for j in 0..m {
                let product = b.index_axis(Axis(1), j).t().dot(&a.index_axis(Axis(1), j));
                for ((i, k), value) in sum.indexed_iter_mut() {
                    *value += table[(i * m + k) * m + j] * product[[i, k]];
                }
            }
            &sum + &sum.t()
        };
        let floor_response = self.moving_relative_floor().then(|| response(1));
        let response = response(0);
        Ok(JeffreysDriftTraces {
            base: self,
            factor,
            kernel_rows,
            weighted_rows,
            response,
            floor_response,
            constants,
        })
    }
}

/// `F·Fᵀ·rows`.
fn through_factor(factor: &Array2<f64>, rows: &Array2<f64>) -> Array2<f64> {
    factor.dot(&factor.t().dot(rows)).as_standard_layout().into_owned()
}

impl JeffreysDriftTraces<'_> {
    /// `tr(G·D H_Φ[u])` before the gate and its motion, given `⟨rows, Ψ∘B⟩`.
    fn raw(&self, e: &Array2<f64>, axis_term: f64, channels: &DirectionChannels) -> f64 {
        -0.5 * (frobenius(e, &self.response) + channels.floor_motion * self.constants[1])
            - axis_term
    }

    fn first(&self, pert: &Array2<f64>, axis_term: f64) -> Result<f64, String> {
        let e = self.rotated(pert)?;
        let channels = self.base.direction_channels(&e);
        finite(
            self.base.gate_weight * self.raw(&e, axis_term, &channels)
                - 0.5 * channels.gate * self.constants[0],
        )
    }

    fn rotated(&self, pert: &Array2<f64>) -> Result<Array2<f64>, String> {
        if pert.dim() != (self.base.p, self.base.p) {
            return Err("Jeffreys drift trace information dimension mismatch".into());
        }
        Ok(symmetric_basis_contraction(pert.view(), self.base.ambient_eigenbasis.view()))
    }

    /// `tr(G·D H_Φ[w])` from the input of
    /// [`JeffreysHphiDriftBase::perturbation_derivative_from_rotated_axes`].
    pub fn first_from_rotated_axes(
        &self,
        pert: &Array2<f64>,
        axes: &JeffreysRotatedAxes,
    ) -> Result<f64, String> {
        self.first(pert, frobenius(&axes.rows, &self.weighted_rows))
    }

    /// `tr(G·D H_Φ[w])` from the input of
    /// [`JeffreysHphiDriftBase::perturbation_derivative_from_axis_contractions`].
    pub fn first_from_axis_contractions(
        &self,
        pert: &Array2<f64>,
        contractions: &Array2<f64>,
    ) -> Result<f64, String> {
        if contractions.dim() != (self.base.p, self.base.p) {
            return Err("Jeffreys drift trace contraction dimension mismatch".into());
        }
        self.first(pert, through_factor(self.factor, contractions).diag().sum())
    }

    /// Collect what the pairs read from `u`: `H[u]` and the rotated `{H²[u, e_a]}`.
    pub fn direction(
        &self,
        pert: &Array2<f64>,
        axes: JeffreysRotatedAxes,
    ) -> Result<JeffreysTraceDirection, String> {
        let base = self.base;
        let e = self.rotated(pert)?;
        let rows = axes.rows;
        let channels = base.direction_channels(&e);
        let mut paired = base.first_frechet_rows(&self.kernel_rows, &e, channels.floor_motion);
        paired *= 2.0;
        paired += &base.inverse_frechet_rows(&through_factor(self.factor, &rows), &[], 0);
        let raw = self.raw(&e, frobenius(&rows, &self.weighted_rows), &channels);
        Ok(JeffreysTraceDirection {
            e,
            rows,
            paired,
            channels,
            raw,
        })
    }

    /// `Q[u, v]` for every pair of `directions`.
    ///
    /// With `c` the four-node divided difference, `Q = 2·Σ c_{ikly}` over the cycles
    /// `E_u F A B`, `F E_u A B` and `E_u A F B` (`F = E_v`). For two fixed nodes `s`, `t` each
    /// cycle is a bilinear form in row `s` or `t` of the two directions.
    pub fn four_node_traces(&self, directions: &[JeffreysTraceDirection]) -> Array2<f64> {
        use rayon::iter::{IntoParallelIterator, ParallelIterator};
        let (base, count) = (self.base, directions.len());
        let m = base.m;
        let (a, b) = (axis_matrices(&base.a_rows, m), axis_matrices(&self.kernel_rows, m));
        // `rows_of[[s, u, x]] = E_u[s, x]`.
        let mut rows_of = Array3::<f64>::zeros((m, count, m));
        for (index, direction) in directions.iter().enumerate() {
            rows_of.index_axis_mut(Axis(1), index).assign(&direction.e);
        }
        let divided = base.divided_differences();
        let by_node: Vec<Array2<f64>> = (0..m)
            .into_par_iter()
            .map(|s| {
                let (a_s, b_s) = (a.index_axis(Axis(1), s), b.index_axis(Axis(1), s));
                let beside = b_s.t().dot(&a_s);
                let mut sum = Array2::<f64>::zeros((count, count));
                for t in 0..m {
                    let mut across = a.index_axis(Axis(1), t).t().dot(&b_s);
                    let mut adjacent = beside.clone();
                    for x in 0..m {
                        for y in x..m {
                            let c = divided.quadruple([s, x, t, y]);
                            across[[x, y]] *= c;
                            adjacent[[x, y]] *= c;
                            if x != y {
                                across[[y, x]] *= c;
                                adjacent[[y, x]] *= c;
                            }
                        }
                    }
                    let (e_s, e_t) = (rows_of.index_axis(Axis(0), s), rows_of.index_axis(Axis(0), t));
                    sum += &e_s.dot(&across).dot(&e_t.t());
                    let adjacent = e_t.dot(&adjacent).dot(&e_t.t());
                    sum += &adjacent;
                    sum += &adjacent.t();
                }
                sum
            })
            .collect();
        let mut total = Array2::<f64>::zeros((count, count));
        for sum in &by_node {
            total.scaled_add(2.0, sum);
        }
        total
    }

    /// `tr(G·D²H_Φ[u, v])` from the pair's entry of [`Self::four_node_traces`], `H²[u, v]` and
    /// the rotated `{H³[u, v, e_a]}`.
    pub fn mixed(
        &self,
        four_node: f64,
        u: &JeffreysTraceDirection,
        v: &JeffreysTraceDirection,
        pert_uv: &Array2<f64>,
        axes_uv: &JeffreysRotatedAxes,
    ) -> Result<f64, String> {
        let base = self.base;
        let e_uv = self.rotated(pert_uv)?;
        let (gate_uv, floor_uv) =
            base.mixed_channels((&u.e, &u.channels), (&v.e, &v.channels), &e_uv)?;
        let (floor_u, floor_v) = (u.channels.floor_motion, v.channels.floor_motion);
        let moving_floor = self.floor_response.as_ref().map_or(0.0, |response| {
            floor_v * frobenius(&u.e, response) + floor_u * frobenius(&v.e, response)
        });
        let curvature = four_node
            + frobenius(&e_uv, &self.response)
            + moving_floor
            + floor_u * floor_v * self.constants[2]
            + floor_uv * self.constants[1]
            + frobenius(&v.rows, &u.paired)
            + frobenius(&u.rows, &v.paired)
            + 2.0 * frobenius(&axes_uv.rows, &self.weighted_rows);
        finite(
            -0.5 * (base.gate_weight * curvature + gate_uv * self.constants[0])
                + u.channels.gate * v.raw
                + v.channels.gate * u.raw,
        )
    }
}

fn finite(trace: f64) -> Result<f64, String> {
    if trace.is_finite() {
        Ok(trace)
    } else {
        Err("Jeffreys drift trace is not finite".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The traces are those of the formed drifts, on spectra inside one piece of the capped
    /// inverse, across pieces, with a repeated eigenvalue, a moving relative floor and a
    /// negative eigenvalue, and on a Jeffreys span smaller than the coefficient space.
    #[test]
    fn drift_traces_match_the_formed_drifts() {
        let p = 4;
        let symmetric = |seed: usize| {
            let raw = Array2::from_shape_fn((p, p), |(i, j)| {
                (((3 * i + 5 * j + 7 * seed + 1) as f64) * 0.7).sin()
            });
            (&raw + &raw.t()) * 0.1
        };
        let axes = |seed: usize| (0..p).map(|a| symmetric(seed + a)).collect::<Vec<_>>();
        let factor = Array2::from_shape_fn((p, 3), |(i, j)| ((2 * i + 3 * j + 1) as f64).cos());
        let kernel = factor.dot(&factor.t());
        let trace = |drift: &Array2<f64>| (&kernel * drift).sum();
        let perturbations = [symmetric(20), symmetric(21), symmetric(22)];
        let direction_axes = [axes(30), axes(40), axes(50)];
        for spectrum in [
            [3.0, 7.0, 30.0, 50.0],
            [0.4, 2.0, 2.0, 5.0],
            [1e-4, 4e8, 5e8, 6e8],
            [-0.2, 0.4, 3.0, 20.0],
        ] {
            for span in [p, p - 1] {
                let h = Array2::from_diag(&Array1::from_vec(spectrum.to_vec()));
                // The smaller span leaves out the second direction: the extremes stay simple.
                let kept = |j: usize| if span < p && j > 0 { j + 1 } else { j };
                let z = Array2::from_shape_fn((p, span), |(i, j)| if i == kept(j) { 1.0 } else { 0.0 });
                let base = JeffreysHphiDriftBase::prepare_with_axes(h.view(), z.view(), axes(10))
                    .unwrap()
                    .expect("the spectrum arms the Jeffreys term");
                let traces = base.drift_traces(&factor).unwrap();
                let mut directions = Vec::new();
                for (pert, second) in perturbations.iter().zip(&direction_axes) {
                    let rotated = base.rotate_axes(second).unwrap();
                    let formed = trace(
                        &base.perturbation_derivative_from_rotated_axes(pert, &rotated).unwrap(),
                    );
                    let contractions = rotated.rows.dot(&base.aw_rows.t());
                    for traced in [
                        traces.first_from_rotated_axes(pert, &rotated).unwrap(),
                        traces.first_from_axis_contractions(pert, &contractions).unwrap(),
                    ] {
                        assert!(
                            (formed - traced).abs() <= 1e-11 * (1.0 + formed.abs()),
                            "first drift at {spectrum:?}, span {span}: {traced:e} against {formed:e}"
                        );
                    }
                    directions.push(traces.direction(pert, rotated).unwrap());
                }
                let four_node = traces.four_node_traces(&directions);
                for i in 0..3 {
                    for j in i..3 {
                        let (pert, third) = (symmetric(60 + i + 3 * j), axes(70 + i + 3 * j));
                        let formed = trace(
                            &base
                                .mixed_perturbation_derivative_batched_axes(
                                    &perturbations[i],
                                    &perturbations[j],
                                    &pert,
                                    &direction_axes[i],
                                    &direction_axes[j],
                                    &third,
                                )
                                .unwrap(),
                        );
                        let third = base.rotate_axes(&third).unwrap();
                        let traced = traces
                            .mixed(four_node[[i, j]], &directions[i], &directions[j], &pert, &third)
                            .unwrap();
                        assert!(
                            (formed - traced).abs() <= 1e-10 * (1.0 + formed.abs()),
                            "mixed drift ({i}, {j}) at {spectrum:?}, span {span}: {traced:e} \
                             against {formed:e}"
                        );
                    }
                }
            }
        }
    }
}
