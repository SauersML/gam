//! Information derivatives of the rigid rows beyond the second: the all-axes
//! third derivative of the joint Hessian, the trace-contracted derivatives a
//! Jeffreys completion reads, and both along a design hyperparameter.
//!
//! A row's primaries are linear in the coefficients, so each of these is one
//! symmetric derivative list of the row ([`RowDerivative`]), contracted in
//! primary space and pulled back through the row's Jacobian `J` (`P` primaries
//! by the joint width). A design hyperparameter `ψ` moves `J` itself, by `J_ψ`,
//! and the product rule adds the terms in which `J_ψ` stands in for one `J`.
//! `T⁽ᵏ⁾` is the row's list of order `k`.

use super::*;
use super::timewiggle_third::flat_beta;
use crate::custom_family::{CustomFamilyBlockPsiDerivative, PsiDesignMap};
use crate::row_kernel::RowSet;

/// The primary-space directions a row's likelihood derivatives are contracted
/// with: `pair` in the higher of two consecutive orders, `single` in the lower.
#[derive(Clone, Copy)]
pub(crate) struct RowDirections<const P: usize> {
    pub(crate) pair: Option<([f64; P], [f64; P])>,
    pub(crate) single: Option<[f64; P]>,
}

/// `x ⊗ M`: one coefficient vector and one symmetric coefficient matrix.
type MovedForm = (Array1<f64>, Array2<f64>);

/// `Lᵀ K R` for a kernel `K` in primary space.
fn congruence(left: &Array2<f64>, kernel: &Array2<f64>, right: &Array2<f64>) -> Array2<f64> {
    left.t().dot(&kernel.dot(right))
}

fn symmetrized(matrix: Array2<f64>) -> Array2<f64> {
    &matrix + &matrix.t()
}

/// An order-four list traced against `weight` on two of its axes. The list is
/// symmetric, so a weight and its transpose trace alike.
fn traced<const P: usize>(list: &impl RowDerivative<P>, weight: &Array2<f64>) -> Array2<f64> {
    let weight = std::array::from_fn(|a| std::array::from_fn(|b| weight[[a, b]]));
    primary_matrix(list.trace(&weight).matrix())
}

/// The nonzero rows of a design motion `J_ψ`, each with the form of its primary.
fn moved_forms<const P: usize>(
    motion: &Array2<f64>,
    form: impl Fn(&[f64; P]) -> Array2<f64>,
) -> Vec<MovedForm> {
    (0..P)
        .filter(|&primary| motion.row(primary).iter().any(|&x| x != 0.0))
        .map(|primary| (motion.row(primary).to_owned(), form(&unit_direction(primary))))
        .collect()
}

impl<const P: usize, G: SlopeRowGeometry<P>> SurvivalMarginalSlopeRowKernel<P, G> {
    fn check_request(
        &self,
        what: &str,
        weight: Option<&Array2<f64>>,
        row_weights: &[f64],
        directions: &[&[f64]],
    ) -> Result<(), String> {
        let (n, p) = (self.family.n, self.slices.total);
        let finite = |d: &&[f64]| d.len() == p && d.iter().all(|x| x.is_finite());
        if weight.is_none_or(|weight| weight.dim() == (p, p))
            && row_weights.len() == n
            && directions.iter().all(finite)
        {
            return Ok(());
        }
        Err(format!(
            "survival {what} requires a ({p}, {p}) trace weight, {n} row weights and finite \
             directions of length {p}"
        ))
    }

    pub(super) fn row_point(&self, row: usize) -> Result<([f64; P], RigidRowInputs<'_>), String> {
        let context = "survival marginal-slope row derivatives";
        let inputs = rigid_row_inputs(&self.family, &self.block_states, row, context)?;
        let primaries = rigid_row_kernel_primaries::<P, G>(&self.family, &self.block_states, row)?;
        Ok((primaries, inputs))
    }

    /// The likelihood derivatives of total order `order` of every walked row, in walk order.
    pub(super) fn row_derivatives(
        &self,
        rows: &RowSet,
        order: usize,
    ) -> Result<Vec<G::Derivative>, String> {
        (0..rows.walk_len(self.family.n))
            .into_par_iter()
            .map(|position| {
                let row = rows.row_at(position).0;
                self.family.row_derivative::<P, G>(row, &self.block_states, order)
            })
            .collect()
    }

    /// `weight·(T⁽ᵏ⁺²⁾[x, y] + T⁽ᵏ⁺¹⁾[z])` of row `row` for `k = order`, with
    /// `(x, y)` the pair of `directions` and `z` its single one.
    fn contracted_row_derivative(
        &self,
        row: usize,
        order: usize,
        weight: f64,
        directions: RowDirections<P>,
    ) -> Result<G::Derivative, String> {
        let (primaries, inputs) = self.row_point(row)?;
        let mut out = G::Derivative::zero(order);
        if let Some((x, y)) = directions.pair {
            let list = rigid_row_derivative::<P, G>(order + 2, &primaries, &inputs)?;
            out.add_scaled(weight, &list.contract(&x).contract(&y));
        }
        if let Some(z) = directions.single {
            let list = rigid_row_derivative::<P, G>(order + 1, &primaries, &inputs)?;
            out.add_scaled(weight, &list.contract(&z));
        }
        Ok(out)
    }

    /// `J`, the row's primaries by the joint coefficient width.
    fn row_jacobian(&self, row: usize) -> Array2<f64> {
        let mut jacobian = Array2::zeros((P, self.slices.total));
        for (primary, mut line) in jacobian.rows_mut().into_iter().enumerate() {
            let line = line.as_slice_mut().expect("a row of a fresh array is contiguous");
            self.jacobian_transpose_action(row, &unit_direction(primary), line);
        }
        jacobian
    }

    /// `J_ψ` of row `row`, for a design hyperparameter that moves `block`
    /// through the design rows of `map`.
    fn design_motion(
        &self,
        (block, map): &(usize, PsiDesignMap),
        row: usize,
    ) -> Result<Array2<f64>, String> {
        let range = if *block == 1 { &self.slices.marginal } else { &self.slices.slope };
        let design_row = map
            .row_vector(row)
            .map_err(|error| format!("survival design ψ row {row}: {error}"))?;
        let channels = psi_row_channels(&self.family, None, row, *block, design_row)?;
        let mut motion = Array2::zeros((P, self.slices.total));
        for (loading, design_row) in channels.channels() {
            for (primary, &load) in loading.iter().enumerate() {
                motion.slice_mut(s![primary, range.clone()]).scaled_add(load, design_row);
            }
        }
        Ok(motion)
    }

    /// `{H³[u, v, e_a]}` along every coefficient axis `a`.
    pub(crate) fn third_information_all_axes(
        &self,
        u: &[f64],
        v: &[f64],
    ) -> Result<Vec<Array2<f64>>, String> {
        let unit_measure = vec![1.0; self.family.n];
        self.check_request("third information derivative", None, &unit_measure, &[u, v])?;
        self.primary_third_information_all_axes(&unit_measure, |row| {
            let pair = (self.jacobian_action(row, u), self.jacobian_action(row, v));
            Ok(RowDirections { pair: Some(pair), single: None })
        })
    }

    /// `{D_β_a M}` along every coefficient axis `a`, where row `r` contributes
    /// `w_r·Jᵀ(T⁴[x_r, y_r] + T³[z_r])J` to `M`. `row_weights` is the outer row
    /// measure, zero on a row it leaves out.
    ///
    /// The directions are primary-space vectors rather than coefficient directions
    /// because a baseline-chart coordinate moves the location index's offsets and
    /// leaves the coefficient map `J` fixed (gam#2765).
    pub(crate) fn primary_third_information_all_axes(
        &self,
        row_weights: &[f64],
        directions: impl Fn(usize) -> Result<RowDirections<P>, String> + Sync,
    ) -> Result<Vec<Array2<f64>>, String> {
        self.check_request("third information derivative", None, row_weights, &[])?;
        let tensors = (0..self.family.n)
            .into_par_iter()
            .map(|row| match row_weights[row] {
                0.0 => Ok([[[0.0; P]; P]; P]),
                weight => self
                    .contracted_row_derivative(row, 3, weight, directions(row)?)
                    .map(|list| list.tensor()),
            })
            .collect::<Result<Vec<_>, String>>()?;
        self.all_axes_primary_tensor_pullback(&RowSet::All, &tensors)
    }

    /// `{D_β_a D_β ∂_ψ H[v]}` along every coefficient axis `a` for a design
    /// hyperparameter `ψ` (gam#2765): `∂_ψ` of the symmetric trilinear form
    /// `T⁴[Jv](J·, J·, J·)`. `None` where the family has no ψ block for the axis.
    pub(crate) fn design_psi_third_information_all_axes(
        &self,
        derivative_blocks: &[Vec<CustomFamilyBlockPsiDerivative>],
        psi_index: usize,
        v: &[f64],
        row_weights: &[f64],
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        let Some(axis) = self.family.design_psi_map(derivative_blocks, psi_index)? else {
            return Ok(None);
        };
        self.check_request("design ψ third information derivative", None, row_weights, &[v])?;
        let beta = flat_beta(&self.block_states)?;
        let v = ArrayView1::from(v);
        let mut axes = self.primary_third_information_all_axes(row_weights, |row| {
            let motion = self.design_motion(&axis, row)?;
            let along = self.row_jacobian(row).dot(&v);
            Ok(RowDirections {
                pair: Some((
                    primary_direction(motion.dot(&beta).view())?,
                    primary_direction(along.view())?,
                )),
                single: Some(primary_direction(motion.dot(&v).view())?),
            })
        })?;
        self.add_moved_forms(&mut axes, row_weights, |row| {
            let jacobian = self.row_jacobian(row);
            let along = primary_direction(jacobian.dot(&v).view())?;
            let fourth = self.family.row_derivative::<P, G>(row, &self.block_states, 4)?;
            let list = fourth.contract(&along);
            Ok(moved_forms(&self.design_motion(&axis, row)?, |unit| {
                congruence(&jacobian, &primary_matrix(list.contract(unit).matrix()), &jacobian)
            }))
        })?;
        Ok(Some(axes))
    }

    /// `{D_β_a ∂²_ψiψj H}` along every coefficient axis `a` for a pair of design
    /// hyperparameters (gam#2765): `∂²_ψiψj` of the symmetric trilinear form
    /// `T³(J·, J·, J·)`. `None` where the family has no ψ block for either axis.
    pub(crate) fn design_psi_pair_third_information_all_axes(
        &self,
        derivative_blocks: &[Vec<CustomFamilyBlockPsiDerivative>],
        psi_i: usize,
        psi_j: usize,
        row_weights: &[f64],
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        let Some((axis_i, axis_j, axis_ij)) =
            self.family.design_psi_pair_maps(derivative_blocks, psi_i, psi_j)?
        else {
            return Ok(None);
        };
        self.check_request("design ψ-pair third information derivative", None, row_weights, &[])?;
        let beta = flat_beta(&self.block_states)?;
        let mut axes = self.primary_third_information_all_axes(row_weights, |row| {
            let shift = |axis| -> Result<[f64; P], String> {
                primary_direction(self.design_motion(axis, row)?.dot(&beta).view())
            };
            Ok(RowDirections {
                pair: Some((shift(&axis_i)?, shift(&axis_j)?)),
                single: axis_ij.as_ref().map(shift).transpose()?,
            })
        })?;
        self.add_moved_forms(&mut axes, row_weights, |row| {
            let jacobian = self.row_jacobian(row);
            let (primaries, inputs) = self.row_point(row)?;
            let third = rigid_row_derivative::<P, G>(3, &primaries, &inputs)?;
            let fourth = rigid_row_derivative::<P, G>(4, &primaries, &inputs)?;
            let (motion_i, motion_j) =
                (self.design_motion(&axis_i, row)?, self.design_motion(&axis_j, row)?);
            let along_i = fourth.contract(&primary_direction(motion_i.dot(&beta).view())?);
            let along_j = fourth.contract(&primary_direction(motion_j.dot(&beta).view())?);
            let pulled = |list: &G::Derivative, unit: &[f64; P], left: &Array2<f64>| {
                congruence(left, &primary_matrix(list.contract(unit).matrix()), &jacobian)
            };
            let mut forms = moved_forms(&motion_i, |unit| {
                pulled(&along_j, unit, &jacobian) + symmetrized(pulled(&third, unit, &motion_j))
            });
            forms.extend(moved_forms(&motion_j, |unit| pulled(&along_i, unit, &jacobian)));
            if let Some(axis_ij) = &axis_ij {
                let motion_ij = self.design_motion(axis_ij, row)?;
                forms.extend(moved_forms(&motion_ij, |unit| pulled(&third, unit, &jacobian)));
            }
            Ok(forms)
        })?;
        Ok(Some(axes))
    }

    /// Adds `Σ_r w_r Σ (x ⊗ M)`, symmetrized over its three coefficient axes, to
    /// the all-axes matrices `axes`, for the pairs `forms` lists at each row.
    fn add_moved_forms(
        &self,
        axes: &mut [Array2<f64>],
        row_weights: &[f64],
        forms: impl Fn(usize) -> Result<Vec<MovedForm>, String> + Sync,
    ) -> Result<(), String> {
        // Rows whose forms share one matrix product, and the most row groups and
        // bytes of group totals alive at once.
        const TILE_ROWS: usize = 64;
        const MAX_GROUPS: usize = 64;
        const TOTAL_BYTES: usize = 256 << 20;
        let p = self.slices.total;
        let rows: Vec<usize> = (0..self.family.n).filter(|&row| row_weights[row] != 0.0).collect();
        let groups = (TOTAL_BYTES / (8 * p.pow(3)).max(1)).clamp(1, MAX_GROUPS);
        let parts = rows
            .par_chunks(rows.len().div_ceil(groups).max(1))
            .map(|group| -> Result<Array2<f64>, String> {
                let mut total = Array2::<f64>::zeros((p, p * p));
                for tile in group.chunks(TILE_ROWS) {
                    let (mut vectors, mut matrices) = (Vec::new(), Vec::new());
                    for &row in tile {
                        for (vector, matrix) in forms(row)? {
                            vectors.extend(vector.iter().map(|x| row_weights[row] * x));
                            matrices.extend(matrix.iter());
                        }
                    }
                    let count = vectors.len() / p;
                    let shaped = |width: usize, values: Vec<f64>| {
                        Array2::from_shape_vec((count, width), values)
                            .map_err(|error| format!("survival design ψ row forms: {error}"))
                    };
                    total += &shaped(p, vectors)?.t().dot(&shaped(p * p, matrices)?);
                }
                Ok(total)
            })
            .collect::<Result<Vec<_>, String>>()?;
        for total in parts {
            for (a, axis) in axes.iter_mut().enumerate() {
                for ((j, k), value) in axis.indexed_iter_mut() {
                    *value += total[[a, j * p + k]] + total[[j, a * p + k]] + total[[k, a * p + j]];
                }
            }
        }
        Ok(())
    }

    /// `∇²_β tr(W·H(β))` from every row's fourth derivatives at this kernel's
    /// coefficients. Linear in `W`, and `fourth` does not depend on it, so the
    /// trace weights taken at one snapshot share one list per row (gam#2979).
    pub(crate) fn contracted_trace_hessian(
        &self,
        weight: &Array2<f64>,
        fourth: &[G::Derivative],
    ) -> Result<Array2<f64>, String> {
        self.trace_pullback(weight, |row, projected| Ok(fourth[row].trace(projected).matrix()))
    }

    /// `Σ_r w_r·Jᵀ⟨JWJᵀ, T⁶[x_r, y_r] + T⁵[z_r]⟩J`: the trace-contracted Hessian
    /// derivative `⟨W, D H²[e_a, e_b]⟩` along whatever moves the primaries by the
    /// given directions and leaves `J` fixed: coefficient directions (gam#2894) or
    /// a baseline chart's offsets (gam#2930).
    pub(crate) fn contracted_trace_hessian_along(
        &self,
        weight: &Array2<f64>,
        row_weights: &[f64],
        directions: impl Fn(usize) -> Result<RowDirections<P>, String> + Sync,
    ) -> Result<Array2<f64>, String> {
        self.check_request("contracted trace Hessian derivative", None, row_weights, &[])?;
        self.trace_pullback(weight, |row, projected| match row_weights[row] {
            0.0 => Ok([[0.0; P]; P]),
            row_weight => self
                .contracted_row_derivative(row, 4, row_weight, directions(row)?)
                .map(|list| list.trace(projected).matrix()),
        })
    }

    /// `Σ_r Jᵀ K_r J` with `K_r = kernel(r, JWJᵀ)`.
    ///
    /// Rows run in fixed blocks, each three matrix products with the block's
    /// Jacobian rows, and the blocks sum in order, so the result does not depend
    /// on the pool width.
    fn trace_pullback(
        &self,
        weight: &Array2<f64>,
        kernel: impl Fn(usize, &[[f64; P]; P]) -> Result<[[f64; P]; P], String> + Sync,
    ) -> Result<Array2<f64>, String> {
        use crate::outer_subsample::{ARROW_ROW_CHUNK, arrow_row_chunk_count};
        let (n, p) = (self.family.n, self.slices.total);
        if weight.dim() != (p, p) {
            return Err(format!(
                "survival contracted trace Hessian: trace weight {:?}, expected ({p}, {p})",
                weight.dim()
            ));
        }
        let identity = Array2::<f64>::eye(p);
        let blocks = (0..arrow_row_chunk_count(n))
            .into_par_iter()
            .map(|block| -> Result<Array2<f64>, String> {
                let start = block * ARROW_ROW_CHUNK;
                let end = (start + ARROW_ROW_CHUNK).min(n);
                let jacobian = self
                    .jacobian_action_matrix_rows(identity.view(), start, end)
                    .into_shape_with_order(((end - start) * P, p))
                    .map_err(|error| format!("survival contracted trace Hessian: {error}"))?;
                let weighted = jacobian.dot(weight);
                let mut pulled = Array2::<f64>::zeros(jacobian.dim());
                for row in start..end {
                    let at = (row - start) * P;
                    let projected = std::array::from_fn(|a| {
                        std::array::from_fn(|b| weighted.row(at + a).dot(&jacobian.row(at + b)))
                    });
                    let kernel = kernel(row, &projected)?;
                    for a in 0..P {
                        for b in 0..P {
                            pulled.row_mut(at + a).scaled_add(kernel[a][b], &jacobian.row(at + b));
                        }
                    }
                }
                Ok(jacobian.t().dot(&pulled))
            })
            .collect::<Result<Vec<Array2<f64>>, String>>()?;
        Ok(blocks.into_iter().fold(Array2::zeros((p, p)), |total, block| total + block))
    }

    /// `⟨W, ∂_ψ H²[e_a, e_b]⟩` for a design hyperparameter `ψ`, or
    /// `⟨W, ∂_ψ H³[u, e_a, e_b]⟩` with a coefficient direction `u` (gam#2930):
    /// `∂_ψ` of `Jᵀ⟨JWJᵀ, T⟩J`, with `T = T⁴` or `T⁵[Ju]`. `None` where the family
    /// has no ψ block for the axis. Linear in the symmetric weight `W`.
    pub(crate) fn design_contracted_trace_hessian_psi(
        &self,
        derivative_blocks: &[Vec<CustomFamilyBlockPsiDerivative>],
        psi_index: usize,
        weight: &Array2<f64>,
        row_weights: &[f64],
        u: Option<&[f64]>,
    ) -> Result<Option<Array2<f64>>, String> {
        let Some(axis) = self.family.design_psi_map(derivative_blocks, psi_index)? else {
            return Ok(None);
        };
        let what = "design ψ contracted trace Hessian derivative";
        self.check_request(what, Some(weight), row_weights, u.as_slice())?;
        let beta = flat_beta(&self.block_states)?;
        let u = u.map(ArrayView1::from);
        self.row_sum(row_weights, |row| {
            let (primaries, inputs) = self.row_point(row)?;
            let list = |order| rigid_row_derivative::<P, G>(order, &primaries, &inputs);
            let (jacobian, motion) = (self.row_jacobian(row), self.design_motion(&axis, row)?);
            let shift = primary_direction(motion.dot(&beta).view())?;
            let fifth = list(5)?;
            let (still, moved) = match &u {
                None => (list(4)?, fifth.contract(&shift)),
                Some(u) => {
                    let along = primary_direction(jacobian.dot(u).view())?;
                    let mut moved = list(6)?.contract(&along).contract(&shift);
                    let along_moved = primary_direction(motion.dot(u).view())?;
                    moved.add_scaled(1.0, &fifth.contract(&along_moved));
                    (fifth.contract(&along), moved)
                }
            };
            let weighted = jacobian.dot(weight);
            let projected = weighted.dot(&jacobian.t());
            let kernel = traced(&moved, &projected) + traced(&still, &(2.0 * weighted.dot(&motion.t())));
            Ok(congruence(&jacobian, &kernel, &jacobian)
                + symmetrized(congruence(&motion, &traced(&still, &projected), &jacobian)))
        })
        .map(Some)
    }

    /// `⟨W, ∂²_ψψ' H²[e_a, e_b]⟩` for a pair of design hyperparameters (gam#2930):
    /// `∂²_ψψ'` of `Jᵀ⟨JWJᵀ, T⁴⟩J`. `None` where the family has no ψ block for
    /// either axis. Linear in the symmetric weight `W`.
    pub(crate) fn design_contracted_trace_hessian_psi_pair(
        &self,
        derivative_blocks: &[Vec<CustomFamilyBlockPsiDerivative>],
        psi_i: usize,
        psi_j: usize,
        weight: &Array2<f64>,
        row_weights: &[f64],
    ) -> Result<Option<Array2<f64>>, String> {
        let Some((axis_i, axis_j, axis_ij)) =
            self.family.design_psi_pair_maps(derivative_blocks, psi_i, psi_j)?
        else {
            return Ok(None);
        };
        let what = "design ψ-pair contracted trace Hessian derivative";
        self.check_request(what, Some(weight), row_weights, &[])?;
        let beta = flat_beta(&self.block_states)?;
        self.row_sum(row_weights, |row| {
            let (primaries, inputs) = self.row_point(row)?;
            let list = |order| rigid_row_derivative::<P, G>(order, &primaries, &inputs);
            let (fourth, fifth) = (list(4)?, list(5)?);
            let jacobian = self.row_jacobian(row);
            let (motion_i, motion_j) =
                (self.design_motion(&axis_i, row)?, self.design_motion(&axis_j, row)?);
            let motion_ij = match &axis_ij {
                Some(axis) => self.design_motion(axis, row)?,
                None => Array2::zeros(jacobian.dim()),
            };
            let shift = |motion: &Array2<f64>| primary_direction(motion.dot(&beta).view());
            let (shift_i, shift_j) = (shift(&motion_i)?, shift(&motion_j)?);
            let (fifth_i, fifth_j) = (fifth.contract(&shift_i), fifth.contract(&shift_j));
            let mut moved_twice = list(6)?.contract(&shift_i).contract(&shift_j);
            moved_twice.add_scaled(1.0, &fifth.contract(&shift(&motion_ij)?));

            // `JWJᵀ` and its motions, each up to the transpose a trace does not see.
            let weighted = jacobian.dot(weight);
            let projected = weighted.dot(&jacobian.t());
            let projected_i = 2.0 * weighted.dot(&motion_i.t());
            let projected_j = 2.0 * weighted.dot(&motion_j.t());
            let projected_ij =
                2.0 * (weighted.dot(&motion_ij.t()) + motion_i.dot(weight).dot(&motion_j.t()));

            let kernel = traced(&fourth, &projected);
            let kernel_i = traced(&fifth_i, &projected) + traced(&fourth, &projected_i);
            let kernel_j = traced(&fifth_j, &projected) + traced(&fourth, &projected_j);
            let kernel_ij = traced(&moved_twice, &projected)
                + traced(&fifth_i, &projected_j)
                + traced(&fifth_j, &projected_i)
                + traced(&fourth, &projected_ij);
            let one_sided = congruence(&motion_i, &kernel_j, &jacobian)
                + congruence(&motion_j, &kernel_i, &jacobian)
                + congruence(&motion_ij, &kernel, &jacobian)
                + congruence(&motion_i, &kernel, &motion_j);
            Ok(congruence(&jacobian, &kernel_ij, &jacobian) + symmetrized(one_sided))
        })
        .map(Some)
    }

    /// `Σ_r w_r·M_r` over the rows the measure keeps.
    fn row_sum(
        &self,
        row_weights: &[f64],
        matrix: impl Fn(usize) -> Result<Array2<f64>, String> + Sync,
    ) -> Result<Array2<f64>, String> {
        let p = self.slices.total;
        let rows: Vec<usize> = (0..self.family.n).filter(|&row| row_weights[row] != 0.0).collect();
        chunked_row_reduction(
            &rows,
            || Array2::<f64>::zeros((p, p)),
            |row, total| {
                total.scaled_add(row_weights[row], &matrix(row)?);
                Ok(())
            },
            |total, part| *total += &part,
        )
    }
}

impl SurvivalMarginalSlopeFamily {
    /// The block design hyperparameter `psi_index` moves and its
    /// design-derivative row map, or `None` where the family has no ψ block for
    /// the axis.
    pub(super) fn design_psi_map(
        &self,
        derivative_blocks: &[Vec<CustomFamilyBlockPsiDerivative>],
        psi_index: usize,
    ) -> Result<Option<(usize, PsiDesignMap)>, String> {
        let Some((block, local, p_psi, label)) = self.psi_block_info(derivative_blocks, psi_index)?
        else {
            return Ok(None);
        };
        let map = crate::custom_family::resolve_custom_family_x_psi_map(
            &derivative_blocks[block][local],
            self.n,
            p_psi,
            0..self.n,
            label,
            &gam_runtime::resource::ResourcePolicy::default_library(),
        )
        .map_err(|error| error.to_string())?;
        Ok(Some((block, map)))
    }

    /// [`Self::design_psi_map`] of two hyperparameters and, where both move one
    /// block, of their second design derivative.
    pub(super) fn design_psi_pair_maps(
        &self,
        derivative_blocks: &[Vec<CustomFamilyBlockPsiDerivative>],
        psi_i: usize,
        psi_j: usize,
    ) -> Result<
        Option<((usize, PsiDesignMap), (usize, PsiDesignMap), Option<(usize, PsiDesignMap)>)>,
        String,
    > {
        let (Some(axis_i), Some(axis_j)) =
            (self.design_psi_map(derivative_blocks, psi_i)?, self.design_psi_map(derivative_blocks, psi_j)?)
        else {
            return Ok(None);
        };
        let (Some((block_i, local_i, p_psi, label)), Some((block_j, local_j, ..))) = (
            self.psi_block_info(derivative_blocks, psi_i)?,
            self.psi_block_info(derivative_blocks, psi_j)?,
        ) else {
            return Ok(None);
        };
        if block_i != block_j {
            return Ok(Some((axis_i, axis_j, None)));
        }
        let map = crate::custom_family::resolve_custom_family_x_psi_psi_map(
            &derivative_blocks[block_i][local_i],
            &derivative_blocks[block_j][local_j],
            local_j,
            self.n,
            p_psi,
            0..self.n,
            label,
            &gam_runtime::resource::ResourcePolicy::default_library(),
        )
        .map_err(|error| error.to_string())?;
        Ok(Some((axis_i, axis_j, Some((block_i, map)))))
    }
}
