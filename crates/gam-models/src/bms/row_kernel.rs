use super::axis_rows::{along, fixed_designs};
use super::exact_eval_cache::*;
use super::family::*;
use super::gradient_paths::*;
use super::hessian_paths::*;
use super::joint_rows::fold_rows;
use super::psi_rows::row_indices;
use super::*;
use crate::fnv1a::Fnv1a;
use crate::row_kernel::RowSet;
use rayon::iter::IndexedParallelIterator;
use std::sync::{Mutex, OnceLock};

// ── Same-β rigid third/fourth-tensor cache ───────────────────────────
//
// The rigid coord_corrections (IFT Hessian-drift) path reads a per-row
// uncontracted third-derivative tensor over ALL n rows, and the outer-Hessian
// path reads the per-row fourth tensor likewise. A FRESH `BernoulliRigidRowKernel`
// is constructed on every outer eval (`exact_newton_joint_hessian_workspace*`),
// so at biobank scale (n≈3e5) the closed-form per-row jet would re-run over every
// row each eval — the dominant REML `coord_corrections` cost. The tensors are a
// pure function of the family/data identity and the coefficient state (block
// β + η), exactly like the same-β exact-cache (`SharedExactCacheStore`); mirror
// it with a FIFO-2 store so the immediate Value→ValueAndGradient pair at one β̂,
// and any line-search ρ that maps back to a seen β̂, share one table instead of
// rebuilding. Reuse is gated on exact byte-equality of a content fingerprint
// over the data, the frailty scale, the base link, the latent law's own nodes
// and weights, the deviation flags, and every block's β + η, so a hit returns an `Arc` to a table
// whose rows are bit-identical to a fresh build (or misses).
//
// The store holds per-row [`RowTensors`] tables, not built vectors
// (gam#3022): a kernel's lookup-or-insert runs under the store lock, so every
// kernel at one β holds the same table, and each row of it is built once by its
// first reader while concurrent readers of that row wait.
type RigidThirdRows = RowTensors<[[[f64; 2]; 2]; 2]>;
type RigidFourthRows = RowTensors<[[[[f64; 2]; 2]; 2]; 2]>;

pub(super) struct SharedRigidTensorStore {
    third: Vec<(u64, Arc<RigidThirdRows>)>,
    fourth: Vec<(u64, Arc<RigidFourthRows>)>,
}

impl SharedRigidTensorStore {
    const CAPACITY: usize = 2;

    pub(super) fn empty() -> Self {
        Self {
            third: Vec::with_capacity(Self::CAPACITY),
            fourth: Vec::with_capacity(Self::CAPACITY),
        }
    }

    /// The table stored under `fp`, or a fresh unbuilt `n_rows` table stored
    /// under it (evicting the oldest entry at capacity).
    fn table<T>(
        slots: &mut Vec<(u64, Arc<RowTensors<T>>)>,
        fp: u64,
        n_rows: usize,
    ) -> Arc<RowTensors<T>> {
        if let Some((_, table)) = slots.iter().find(|(key, _)| *key == fp) {
            return Arc::clone(table);
        }
        if slots.len() >= Self::CAPACITY {
            slots.remove(0);
        }
        let table = Arc::new(RowTensors::new(n_rows));
        slots.push((fp, Arc::clone(&table)));
        table
    }

    fn third_table(&mut self, fp: u64, n_rows: usize) -> Arc<RigidThirdRows> {
        Self::table(&mut self.third, fp, n_rows)
    }

    fn fourth_table(&mut self, fp: u64, n_rows: usize) -> Arc<RigidFourthRows> {
        Self::table(&mut self.fourth, fp, n_rows)
    }
}

fn shared_rigid_tensor_store() -> &'static Mutex<SharedRigidTensorStore> {
    static STORE: OnceLock<Mutex<SharedRigidTensorStore>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(SharedRigidTensorStore::empty()))
}

/// The rigid-tensor store `family` reuses from: its own search's in a parallel
/// multistart (gnomon#2359), else the process-wide one.
fn rigid_tensor_store(family: &BernoulliMarginalSlopeFamily) -> &Mutex<SharedRigidTensorStore> {
    match family.search.as_deref() {
        Some(member) => &member.rigid_tensors,
        None => shared_rigid_tensor_store(),
    }
}

// ── RowKernel<2> implementation (rigid path only) ────────────────────

pub(super) struct BernoulliRigidRowKernel {
    pub(super) family: BernoulliMarginalSlopeFamily,
    pub(super) block_states: Vec<ParameterBlockState>,
    pub(super) slices: BlockSlices,
    /// Per-row uncontracted third-derivative tensors, shared through
    /// [`rigid_tensor_store`] by every kernel at this β and built lazily one row
    /// at a time. Every ψ-axis directional derivative operator that consults
    /// this kernel reads it, so the empirical-grid closed-form third tensor
    /// (`empirical_rigid_third_full_closed_form`) runs at most once per row
    /// across the full ext-dim sweep, instead of once per (row, ψ-axis) pair;
    /// per-axis `row_third_contracted` is a 2×2 bilinear contraction of it.
    pub(super) third_rows: gam_runtime::resource::RayonSafeOnce<Arc<RigidThirdRows>>,
    /// Per-row uncontracted fourth-derivative tensors — the outer-Hessian
    /// analogue of `third_rows`. The second-directional-derivative operator's
    /// trace path touches every row × (u, v) pair; with this table the heavy
    /// 8-direction empirical jet (or closed-form 5-component build) runs at
    /// most once per row, leaving each pair with a cheap
    /// [`contract_fourth_full`] bilinear.
    pub(super) fourth_rows: gam_runtime::resource::RayonSafeOnce<Arc<RigidFourthRows>>,
}

impl BernoulliRigidRowKernel {
    pub(super) fn new(
        family: BernoulliMarginalSlopeFamily,
        block_states: Vec<ParameterBlockState>,
    ) -> Self {
        let slices = block_slices(&family);
        Self {
            family,
            block_states,
            slices,
            third_rows: gam_runtime::resource::RayonSafeOnce::new(),
            fourth_rows: gam_runtime::resource::RayonSafeOnce::new(),
        }
    }

    pub(super) fn row_third_full(&self, row: usize) -> Result<[[[f64; 2]; 2]; 2], String> {
        let marginal = self.family.marginal_link_map(self.block_states[0].eta[row])?;
        self.family.rigid_row_third_full(row, marginal, self.block_states[1].eta[row])
    }

    pub(super) fn row_fourth_full(&self, row: usize) -> Result<[[[[f64; 2]; 2]; 2]; 2], String> {
        let marginal = self.family.marginal_link_map(self.block_states[0].eta[row])?;
        self.family.rigid_row_fourth_full(row, marginal, self.block_states[1].eta[row])
    }

    /// Content fingerprint of every input the per-row rigid third/fourth jet
    /// reads: the data, frailty scale, base link and latent law
    /// (`BernoulliMarginalSlopeFamily::mix_data_and_law`), the score-warp /
    /// link-deviation presence flags, and every block's β + η. `rigid_row_third_full`/`rigid_row_fourth_full` are pure
    /// functions of exactly these (the per-row build reads `block_states[*].eta`,
    /// `self.z[row]`/`y[row]`/`weights[row]`, the frailty scale, and the latent
    /// grid), so equal fingerprints ⇒
    /// bit-identical tensors. The `domain` byte separates the third- and
    /// fourth-tensor key streams. Mirrors
    /// `BernoulliMarginalSlopeFamily::shared_exact_cache_fingerprint`.
    fn rigid_tensor_fingerprint(&self, domain: u8) -> u64 {
        let mut hash = Fnv1a::new();
        hash.mix_byte(domain);
        self.family.mix_data_and_law(&mut hash);
        hash.mix_byte(0xf2);
        hash.mix_byte(u8::from(self.family.score_warp.is_some()));
        hash.mix_byte(u8::from(self.family.link_dev.is_some()));
        hash.mix_byte(0xf3);
        for b in (self.block_states.len() as u64).to_le_bytes() {
            hash.mix_byte(b);
        }
        for state in &self.block_states {
            for b in (state.beta.len() as u64).to_le_bytes() {
                hash.mix_byte(b);
            }
            for &v in state.beta.iter() {
                hash.mix_f64(v);
            }
            for b in (state.eta.len() as u64).to_le_bytes() {
                hash.mix_byte(b);
            }
            for &v in state.eta.iter() {
                hash.mix_f64(v);
            }
        }
        hash.finish_nonzero()
    }

    /// This β's third-tensor table. Concurrent first callers each take the
    /// store lock and receive the same table, so no row is built twice.
    pub(super) fn third_rows(&self) -> &RigidThirdRows {
        self.third_rows.get_or_compute(|| {
            let fp = self.rigid_tensor_fingerprint(0xa3);
            rigid_tensor_store(&self.family)
                .lock()
                .expect("BMS rigid tensor store mutex poisoned on third read")
                .third_table(fp, self.family.y.len())
        })
    }

    /// This β's fourth-tensor table, as [`Self::third_rows`].
    pub(super) fn fourth_rows(&self) -> &RigidFourthRows {
        self.fourth_rows.get_or_compute(|| {
            let fp = self.rigid_tensor_fingerprint(0xa4);
            rigid_tensor_store(&self.family)
                .lock()
                .expect("BMS rigid tensor store mutex poisoned on fourth read")
                .fourth_table(fp, self.family.y.len())
        })
    }

    /// Row `row`'s third tensor, built on its first read.
    fn third_full(&self, row: usize) -> Result<&[[[f64; 2]; 2]; 2], String> {
        self.third_rows().row(row, || self.row_third_full(row))
    }

    /// Row `row`'s fourth tensor, built on its first read.
    fn fourth_full(&self, row: usize) -> Result<&[[[[f64; 2]; 2]; 2]; 2], String> {
        self.fourth_rows().row(row, || self.row_fourth_full(row))
    }

    /// Every row's third tensor, the unbuilt rows built in one parallel pass.
    pub(super) fn all_third_full(&self) -> Result<Vec<&[[[f64; 2]; 2]; 2]>, String> {
        self.third_rows().all_rows(|row| self.row_third_full(row))
    }

    /// Every row's fourth tensor, the unbuilt rows built in one parallel pass.
    pub(super) fn all_fourth_full(&self) -> Result<Vec<&[[[[f64; 2]; 2]; 2]; 2]>, String> {
        self.fourth_rows().all_rows(|row| self.row_fourth_full(row))
    }
}

impl gam_math::jet_tower::RowProgram<2> for BernoulliRigidRowKernel {
    fn n_rows(&self) -> usize {
        self.family.y.len()
    }

    fn primaries(&self, row: usize) -> Result<[f64; 2], String> {
        if row >= self.family.y.len() {
            return Err(format!("BernoulliRigidRowKernel: row {row} out of range"));
        }
        Ok([self.block_states[0].eta[row], self.block_states[1].eta[row]])
    }

    fn eval<S: gam_math::jet_scalar::JetScalar<2>>(
        &self,
        row: usize,
        p: &[S; 2],
    ) -> Result<S, String> {
        if row >= self.family.y.len() {
            return Err(format!("BernoulliRigidRowKernel: row {row} out of range"));
        }
        let marginal = self
            .family
            .marginal_link_map(self.block_states[0].eta[row])?;
        let slope = self.block_states[1].eta[row];
        match self.family.training_row_grid(row)? {
            None => rigid_standard_normal_row_nll_generic(
                p,
                marginal,
                self.family.z[row],
                self.family.y[row],
                self.family.weights[row],
                self.family.probit_frailty_scale(),
            ),
            Some(grid) => {
                let plan = self
                    .family
                    .compile_empirical_rigid_bms_row_program(row, marginal, slope, &grid)?;
                let vars = [
                    gam_math::jet_scalar::FixedRuntimeJet::from_inner(p[0]),
                    gam_math::jet_scalar::FixedRuntimeJet::from_inner(p[1]),
                ];
                plan.evaluate(&vars, 4, &())
                    .map(gam_math::jet_scalar::FixedRuntimeJet::into_inner)
            }
        }
    }
}

impl RowKernel<2> for BernoulliRigidRowKernel {
    fn n_coefficients(&self) -> usize {
        self.slices.total
    }

    /// Empirical-grid rows read value, score and curvature off the closed form
    /// every rigid evaluation shares (`empirical_rigid_primary_grad_hess_closed_form`,
    /// pinned by `empirical_rigid_jet_oracle_tests` and against the inherited
    /// program by `rigid_row_kernel_closed_form_tests`). The inherited program
    /// compiles the FLEX row program for the row on every call: a second Newton
    /// polish of the intercept root and one index program per grid node, only to
    /// read its order-two channels. That compile was half the CPU of a
    /// production-shape fit, paid once per row per joint-Newton cycle.
    fn row_kernel(&self, row: usize) -> Result<(f64, [f64; 2], [[f64; 2]; 2]), String> {
        if row >= self.family.y.len() {
            return Err(format!("BernoulliRigidRowKernel: row {row} out of range"));
        }
        match self.family.training_row_grid(row)? {
            None => gam_math::jet_tower::program_row_kernel(self, row),
            Some(grid) => {
                let marginal = self
                    .family
                    .marginal_link_map(self.block_states[0].eta[row])?;
                self.family.empirical_rigid_primary_grad_hess_closed_form(
                    row,
                    marginal,
                    self.block_states[1].eta[row],
                    &grid.nodes,
                    &grid.weights,
                )
            }
        }
    }

    fn jacobian_action(&self, row: usize, d_beta: &[f64]) -> [f64; 2] {
        let d_beta = ndarray::ArrayView1::from(d_beta);
        [
            self.family
                .marginal_design
                .dot_row_view(row, d_beta.slice(s![self.slices.marginal.clone()])),
            self.family
                .slope_design
                .dot_row_view(row, d_beta.slice(s![self.slices.slope.clone()])),
        ]
    }

    fn jacobian_transpose_action(&self, row: usize, v: &[f64; 2], out: &mut [f64]) {
        {
            let mut m = ndarray::ArrayViewMut1::from(&mut out[self.slices.marginal.clone()]);
            self.family
                .marginal_design
                .axpy_row_into(row, v[0], &mut m)
                .expect("marginal axpy dim mismatch");
        }
        {
            let mut g = ndarray::ArrayViewMut1::from(&mut out[self.slices.slope.clone()]);
            self.family
                .slope_design
                .axpy_row_into(row, v[1], &mut g)
                .expect("slope axpy dim mismatch");
        }
    }

    fn add_pullback_hessian(&self, row: usize, h: &[[f64; 2]; 2], target: &mut Array2<f64>) {
        self.family
            .marginal_design
            .syr_row_into_view(
                row,
                h[0][0],
                target.slice_mut(s![
                    self.slices.marginal.clone(),
                    self.slices.marginal.clone()
                ]),
            )
            .expect("marginal syr dim mismatch");
        if h[0][1] != 0.0 {
            self.family
                .marginal_design
                .row_outer_into_view(
                    row,
                    &self.family.slope_design,
                    h[0][1],
                    target.slice_mut(s![
                        self.slices.marginal.clone(),
                        self.slices.slope.clone()
                    ]),
                )
                .expect("marginal-slope outer dim mismatch");
            self.family
                .slope_design
                .row_outer_into_view(
                    row,
                    &self.family.marginal_design,
                    h[0][1],
                    target.slice_mut(s![
                        self.slices.slope.clone(),
                        self.slices.marginal.clone()
                    ]),
                )
                .expect("slope-marginal outer dim mismatch");
        }
        self.family
            .slope_design
            .syr_row_into_view(
                row,
                h[1][1],
                target.slice_mut(s![
                    self.slices.slope.clone(),
                    self.slices.slope.clone()
                ]),
            )
            .expect("slope syr dim mismatch");
    }

    fn add_diagonal_quadratic(&self, row: usize, h: &[[f64; 2]; 2], diag: &mut [f64]) {
        {
            let mut md = ndarray::ArrayViewMut1::from(&mut diag[self.slices.marginal.clone()]);
            self.family
                .marginal_design
                .squared_axpy_row_into(row, h[0][0], &mut md)
                .expect("marginal squared_axpy dim mismatch");
        }
        {
            let mut gd = ndarray::ArrayViewMut1::from(&mut diag[self.slices.slope.clone()]);
            self.family
                .slope_design
                .squared_axpy_row_into(row, h[1][1], &mut gd)
                .expect("slope squared_axpy dim mismatch");
        }
    }

    fn row_third_contracted(&self, row: usize, dir: &[f64; 2]) -> Result<[[f64; 2]; 2], String> {
        Ok(contract_third_full(self.third_full(row)?, dir[0], dir[1]))
    }

    /// Build the per-row tensors the eval about to run reads, in one parallel
    /// row pass each, before the outer ext-idx `par_iter` enters. Every
    /// ext-idx task then sweeps the rows in the same order; without this pass
    /// the cold rows would build one at a time behind whichever task reaches
    /// each first, the others waiting on it.
    fn warm_up_directional_caches(&self, eval_mode: EvalMode) -> Result<(), String> {
        // gam#979: prime only the tables the eval about to run will consume.
        //
        //   * `ValueOnly`            → neither table (the objective is read off
        //                              the converged inner mode; no directional
        //                              contraction is taken). Seed screening,
        //                              line-search cost probes, and typed reactive
        //                              `ContinuationPath` waypoints are all
        //                              value-only — at biobank scale each would
        //                              otherwise pay two full `O(n)` jet passes
        //                              (third + fourth) for tensors it never reads.
        //   * `ValueAndGradient`     → third-derivative table only. The REML/LAML
        //                              gradient's `coord_corrections` IFT-drift
        //                              trace is a *first* directional derivative
        //                              (`row_third_contracted`); the BFGS
        //                              first-order bridge never asks for the
        //                              outer Hessian, so the fourth table stays
        //                              cold for the whole fit.
        //   * `ValueGradientHessian` → both tables; the outer Hessian's second-
        //                              directional pass reads `row_fourth_contracted`.
        //
        // Under-priming is safe: every row is built on its first read.
        match eval_mode {
            EvalMode::ValueOnly => Ok(()),
            EvalMode::ValueAndGradient => self.all_third_full().map(drop),
            EvalMode::ValueGradientHessian => {
                self.all_third_full()?;
                self.all_fourth_full().map(drop)
            }
        }
    }

    fn row_fourth_contracted(
        &self,
        row: usize,
        dir_u: &[f64; 2],
        dir_v: &[f64; 2],
    ) -> Result<[[f64; 2]; 2], String> {
        Ok(contract_fourth_full(
            self.fourth_full(row)?,
            dir_u[0],
            dir_u[1],
            dir_v[0],
            dir_v[1],
        ))
    }

    /// BLAS-3 batched override of the generic per-row `J · F` build (see
    /// `RowKernel::jacobian_action_matrix` for the contract and the
    /// algebra).
    ///
    /// The bernoulli marginal-slope row Jacobian is a pure pair of
    /// design-row dot products against disjoint coefficient blocks:
    ///
    /// ```text
    ///   jacobian_action(r, β)[0] = marginal_design.row(r) · β[marg_range]
    ///   jacobian_action(r, β)[1] = slope_design.row(r) · β[logs_range]
    /// ```
    ///
    /// So the full `(n × 2·rank)` projection is two dense matrix-matrix
    /// products, one per axis. For dense designs we dispatch through
    /// ndarray's `.dot(matrix)` which hits BLAS-3 (`matrixmultiply`)
    /// directly. For other backings we fall back to the generic per-
    /// row path by returning `None`; the operator-backed regime where
    /// the row kernel was deliberately matrix-free at large scale
    /// still pays the per-row jet costs we have today.
    ///
    /// **Correctness contract.** Output matches the per-row reference
    /// `jf[r, k * rank + c] = jacobian_action(r, F[:, c])[k]` exactly
    /// (it's the same arithmetic in a different order — BLAS-3
    /// summation reduces in-row).
    fn jacobian_action_matrix(&self, factor: ArrayView2<'_, f64>) -> Option<Array2<f64>> {
        let p_total = self.slices.total;
        if factor.nrows() != p_total {
            return None;
        }
        let n_rows = self.family.y.len();
        let rank = factor.ncols();

        // Slice F into the two coefficient-block factors. Standard-
        // layout owned copies let downstream `dot` paths stride
        // contiguous columns.
        let f_marg = factor
            .slice(s![self.slices.marginal.clone(), ..])
            .as_standard_layout()
            .into_owned();
        let f_logs = factor
            .slice(s![self.slices.slope.clone(), ..])
            .as_standard_layout()
            .into_owned();

        // Compute J_block · F_block for both axes. Dense designs use BLAS-3;
        // operator-backed/sparse designs use the shared per-column dispatcher,
        // preserving the same arithmetic as the per-row reference.
        let jf_marg = crate::row_kernel::row_kernel_design_jf(
            &self.family.marginal_design,
            f_marg.view(),
            n_rows,
        );
        let jf_logs = crate::row_kernel::row_kernel_design_jf(
            &self.family.slope_design,
            f_logs.view(),
            n_rows,
        );

        Some(crate::row_kernel::row_kernel_pack_jf_axes::<2>(
            n_rows,
            rank,
            [(0, jf_marg), (1, jf_logs)],
        ))
    }

    fn jacobian_action_matrix_rows(
        &self,
        factor: ArrayView2<'_, f64>,
        start: usize,
        end: usize,
    ) -> Array2<f64> {
        let p_total = self.slices.total;
        if factor.nrows() != p_total {
            return crate::row_kernel::row_kernel_jacobian_action_matrix_generic_rows(
                self, factor, start, end,
            );
        }
        let b = end.saturating_sub(start);
        let rank = factor.ncols();
        let f_marg = factor
            .slice(s![self.slices.marginal.clone(), ..])
            .as_standard_layout()
            .into_owned();
        let f_logs = factor
            .slice(s![self.slices.slope.clone(), ..])
            .as_standard_layout()
            .into_owned();
        let jf_marg = crate::row_kernel::row_kernel_design_jf_rows(
            &self.family.marginal_design,
            f_marg.view(),
            start,
            end,
        );
        let jf_logs = crate::row_kernel::row_kernel_design_jf_rows(
            &self.family.slope_design,
            f_logs.view(),
            start,
            end,
        );

        crate::row_kernel::row_kernel_pack_jf_axes::<2>(b, rank, [(0, jf_marg), (1, jf_logs)])
    }

    fn directional_derivative_dense_override(
        &self,
        rows: &RowSet,
        d_beta: &[f64],
    ) -> Option<Result<Array2<f64>, String>> {
        self.dense_designs().then(|| {
            let thirds = self.all_third_full()?;
            let steps = self.primary_steps(d_beta);
            let matrices = thirds
                .par_iter()
                .zip(&steps)
                .map(|(third, step)| contract_third_full(third, step[0], step[1]))
                .collect::<Vec<_>>();
            self.pull_back(rows, &matrices)
        })
    }

    fn directional_derivative_all_axes_dense_override(
        &self,
        rows: &RowSet,
        p: usize,
    ) -> Option<Result<Vec<Array2<f64>>, String>> {
        if p != self.n_coefficients() {
            return Some(Err(format!(
                "BMS rigid Hessian derivatives: {p} axes, expected {}",
                self.n_coefficients(),
            )));
        }
        self.dense_designs().then(|| {
            let thirds = self.all_third_full()?;
            self.family.rigid_axis_derivatives(&self.weighted_rows(rows), [None; 3], |row, _| {
                Ok(fixed_designs(*thirds[row]))
            })
        })
    }

    fn hessian_dense_override(
        &self,
        rows: &RowSet,
        row_hessians: &[[[f64; 2]; 2]],
    ) -> Option<Result<Array2<f64>, String>> {
        if row_hessians.len() != self.family.y.len() {
            return Some(Err(format!(
                "BMS rigid joint Hessian: {} row Hessians, expected {}",
                row_hessians.len(),
                self.family.y.len()
            )));
        }
        self.dense_designs().then(|| self.pull_back(rows, row_hessians))
    }

    fn second_directional_derivative_all_axes_dense_override(
        &self,
        rows: &RowSet,
        d_beta_u: &[f64],
    ) -> Option<Result<Vec<Array2<f64>>, String>> {
        if d_beta_u.len() != self.slices.total {
            return Some(Err(format!(
                "BMS rigid Hessian second derivatives: direction of {} entries, expected {}",
                d_beta_u.len(),
                self.slices.total,
            )));
        }
        self.dense_designs().then(|| {
            let fourths = self.all_fourth_full()?;
            let steps = self.primary_steps(d_beta_u);
            self.family.rigid_axis_derivatives(&self.weighted_rows(rows), [None; 3], |row, _| {
                Ok(fixed_designs(along(steps[row], fourths[row])))
            })
        })
    }
}

/// Whole-design GPU dispatch for the rigid `Xᵀ diag(w) X` joint Hessian.
///
/// `Ok(None)` is reserved for structural or policy decisions made before CUDA
/// execution: either design is not materialized dense, no runtime exists, or
/// the workload is below the device floor. Once `route_through_gpu` admits the
/// operation, a missing result from the current optional `gam-gpu` API is a
/// contextual `Err`; it never selects the CPU algorithm.
#[inline]
fn rigid_joint_hessian_on_gpu(
    marginal_design: &gam_linalg::matrix::DesignMatrix,
    slope_design: &gam_linalg::matrix::DesignMatrix,
    row_hessians: &[[[f64; 2]; 2]],
) -> Result<Option<Array2<f64>>, String> {
    let Some(x_full) = marginal_design.as_dense_ref() else {
        return Ok(None);
    };
    let Some(g_full) = slope_design.as_dense_ref() else {
        return Ok(None);
    };
    let rows = x_full.nrows();
    let slope_rows = g_full.nrows();
    if rows != slope_rows || rows != row_hessians.len() {
        return Err(format!(
            "BMS rigid joint-Hessian dimensions disagree: marginal_rows={rows}, \
             slope_rows={slope_rows}, row_hessians={}",
            row_hessians.len()
        ));
    }

    #[cfg(not(target_os = "linux"))]
    {
        Ok(None)
    }
    #[cfg(target_os = "linux")]
    {
        let marginal_cols = x_full.ncols();
        let slope_cols = g_full.ncols();
        let operation = gam_gpu::linalg_dispatch::DispatchOp::JointHessian2x2 {
            n: rows,
            pa: marginal_cols,
            pb: slope_cols,
        };
        if gam_gpu::linalg_dispatch::route_through_gpu(operation).is_none() {
            return Ok(None);
        }

        let w_mm: Array1<f64> = row_hessians.iter().map(|h| h[0][0]).collect();
        let w_mg: Array1<f64> = row_hessians.iter().map(|h| h[0][1]).collect();
        let w_gg: Array1<f64> = row_hessians.iter().map(|h| h[1][1]).collect();
        require_selected_cuda_gram_result(
            "rigid joint Hessian",
            rows,
            marginal_cols,
            slope_cols,
            gam_gpu::linalg_dispatch::try_fast_joint_hessian_2x2(
                x_full.view(),
                g_full.view(),
                w_mm.view(),
                w_mg.view(),
                w_gg.view(),
            ),
        )
        .map(Some)
    }
}

impl BernoulliRigidRowKernel {
    /// Whether the dense passes apply. A sparse design keeps the row by row scatter,
    /// which reads its nonzeros alone.
    fn dense_designs(&self) -> bool {
        !self.family.marginal_design.is_sparse() && !self.family.slope_design.is_sparse()
    }

    fn weighted_rows(&self, rows: &RowSet) -> Vec<WeightedOuterRow> {
        (0..rows.walk_len(self.family.y.len()))
            .map(|position| {
                let (index, weight) = rows.row_at(position);
                WeightedOuterRow { index, weight, stratum: 0 }
            })
            .collect()
    }

    /// Every row's step in its primaries along the coefficients' direction `d_beta`.
    fn primary_steps(&self, d_beta: &[f64]) -> Vec<[f64; 2]> {
        let direction = ArrayView1::from(d_beta);
        let along = |design: &DesignMatrix, block: &std::ops::Range<usize>| {
            design.apply_view(direction.slice(s![block.clone()]))
        };
        let marginal = along(&self.family.marginal_design, &self.slices.marginal);
        let slope = along(&self.family.slope_design, &self.slices.slope);
        marginal.iter().zip(&slope).map(|(&q, &b)| [q, b]).collect()
    }

    /// `Σ_i w_i·J_iᵀ·M_i·J_i` over `rows`, for `matrices` indexed by data row. Every row
    /// at unit weight goes to the device in one dispatch when its policy admits it.
    fn pull_back(&self, rows: &RowSet, matrices: &[[[f64; 2]; 2]]) -> Result<Array2<f64>, String> {
        let family = &self.family;
        if let RowSet::All = rows
            && let Some(joint) =
                rigid_joint_hessian_on_gpu(&family.marginal_design, &family.slope_design, matrices)?
        {
            return Ok(joint);
        }
        let rows = self.weighted_rows(rows);
        let sum = fold_rows(
            rows.len(),
            1,
            || BernoulliBlockHessianAccumulator::new(&self.slices),
            |positions, sum| {
                let rows = &rows[positions];
                let weights = [(0, 0), (0, 1), (1, 1)].map(|(a, b)| {
                    rows.iter().map(|row| row.weight * matrices[row.index][a][b]).collect::<Array1<_>>()
                });
                sum.add_surface_grams(&family.surface_rows(&row_indices(rows))?, weights.each_ref());
                Ok(())
            },
            |left, right| left.add(&right),
        )?;
        Ok(sum.to_dense(&self.slices))
    }
}

pub(super) struct BernoulliMarginalSlopeExactNewtonJointHessianWorkspace {
    pub(super) family: BernoulliMarginalSlopeFamily,
    pub(super) block_states: Vec<ParameterBlockState>,
    pub(super) cache: Arc<BernoulliMarginalSlopeExactEvalCache>,
    pub(super) fused_gradient_dense:
        OnceLock<Result<Arc<ExactNewtonJointFusedDenseEvaluation>, String>>,
    /// Outer-only joint-Hessian directional-derivative options. The
    /// `outer_score_subsample` field is the row mask threaded through the
    /// directional-derivative helpers so the cached joint
    /// Hessian Hv-action paths can downscale to the stratified subsample at
    /// large scale. `None` reads every row.
    pub(super) options: BlockwiseFitOptions,
}

pub(super) struct ExactNewtonJointFusedDenseEvaluation {
    pub(super) gradient: ExactNewtonJointGradientEvaluation,
    pub(super) hessian: Array2<f64>,
}

pub(super) struct BernoulliMarginalSlopeExactNewtonJointPsiWorkspace {
    pub(super) family: BernoulliMarginalSlopeFamily,
    pub(super) block_states: Vec<ParameterBlockState>,
    pub(super) hyper_layout: crate::custom_family::CustomFamilyHyperLayout,
    pub(super) cache: Arc<BernoulliMarginalSlopeExactEvalCache>,
    /// Outer-only ψ-calculus options. The `outer_score_subsample` field is
    /// the row mask threaded through `sigma_exact_joint_psi_terms`
    /// and the second-order / Hessian-drift counterparts to make the cached
    /// ψ calculus subsample-aware.
    pub(super) options: BlockwiseFitOptions,
}

pub(super) fn bernoulli_margslope_line_search_ll_with_early_exit<F>(
    weighted_rows: &[WeightedOuterRow],
    threshold: f64,
    row_ll: F,
) -> Result<f64, String>
where
    F: Fn(usize) -> Result<f64, String> + Sync,
{
    if !threshold.is_finite() {
        return Err(format!(
            "bernoulli marginal-slope early-exit threshold must be finite, got {threshold}"
        ));
    }
    // Cross-path accumulation rounding band for the early-exit reject. The
    // running `-total_ll` here is summed chunk-by-chunk over a parallel
    // try_fold/try_reduce tree, whereas `threshold` (the current objective the
    // caller is trying to beat) is produced by a DIFFERENT accumulation order
    // — `log_likelihood_only_with_options` over the full row set. The two sums
    // are mathematically equal at the SAME β but, being computed in different
    // associativity orders over n≈3e5 rows, disagree by a handful of ULP. The
    // observed false reject was a 3e-11 gap at NLL≈1.5e5 — exactly 1 ULP at
    // that magnitude (ulp(1.5e5) = 2^(17-52) ≈ 2.9e-11). Each side accumulates
    // at most `n` weighted row terms with one product apiece, so whatever its
    // associativity order Wilkinson's bound holds it within `γ_{n+1}` of the
    // absolute sum of its terms, and the reject band is the two bands together:
    // `γ_{n+1}·(|threshold| + |partial LL|)`. This stays a valid reject
    // certificate: it only DEFERS borderline trials whose partial NLL exceeds the
    // threshold by less than cross-path round-off to the full exact LL return
    // value plus the caller's objective/ρ accept test; it never early-accepts a
    // trial whose true full-data NLL is genuinely worse than the threshold by more
    // than this round-off band.
    let accumulation_growth = gam_linalg::roundoff::accumulation_growth(weighted_rows.len() + 1);
    let mut total_ll = 0.0;
    for chunk in weighted_rows.chunks(BERNOULLI_MARGSLOPE_LINE_SEARCH_EARLY_EXIT_CHUNK_ROWS) {
        let chunk_ll: f64 = gam_linalg::pairwise_reduce::par_deterministic_try_block_fold(
            chunk.len(),
            |range| -> Result<f64, String> {
                let mut acc = 0.0;
                for wr in &chunk[range] {
                    acc += wr.weight * row_ll(wr.index)?;
                }
                Ok(acc)
            },
            |left, right| -> Result<_, String> { Ok(left + right) },
        )?
        .unwrap_or(0.0);
        total_ll += chunk_ll;
        // Every Bernoulli marginal-slope row contribution is <= 0 because it is
        // weight_i * log(CDF(.)) with nonnegative weights, so the running sum is
        // monotone-down and `-total_ll` only grows as rows are added. When the
        // line search passes the full-data row set (the only caller — line-search
        // accept/reject is an exact full-data decision, see
        // `log_likelihood_only_with_options`), `-total_ll` is therefore a genuine
        // lower bound on the final full-data negative log-likelihood and can prove
        // the trial rejected before the sweep finishes. NOTE: this lower-bound
        // guarantee holds only for the full-data measure; a Horvitz-Thompson
        // subsample sum (inverse-inclusion weights) is an *unbiased estimator* of
        // the full-data NLL, not a lower bound, so it must never drive a reject
        // against a full-data threshold.
        let early_exit_reject_tol = accumulation_growth * (threshold.abs() + total_ll.abs());
        if -total_ll > threshold + early_exit_reject_tol {
            return Err(format!(
                "bernoulli marginal-slope line-search rejected early: partial_nll={} threshold={} (reject band={})",
                -total_ll, threshold, early_exit_reject_tol
            ));
        }
    }
    Ok(total_ll)
}

#[cfg(test)]
mod early_exit_soundness_tests {
    use super::*;

    pub(crate) fn full_data_rows(n: usize) -> Vec<WeightedOuterRow> {
        (0..n)
            .map(|index| WeightedOuterRow {
                index,
                weight: 1.0,
                stratum: 0,
            })
            .collect()
    }

    /// On the full-data measure (weight 1, every row) the running `-total_ll`
    /// is a genuine monotone lower bound on the full-data NLL, so the early
    /// exit is a valid reject certificate: it rejects iff the full NLL exceeds
    /// the threshold and otherwise returns the exact LL.
    #[test]
    pub(crate) fn full_data_early_exit_is_a_valid_reject_certificate() {
        // Each row contributes log Φ = -1.0, i.e. NLL contribution 1.0; full
        // NLL over 100 rows is exactly 100.
        let rows = full_data_rows(100);
        let row_ll = |_: usize| -> Result<f64, String> { Ok(-1.0) };

        // Threshold below the full NLL → must reject.
        assert!(
            bernoulli_margslope_line_search_ll_with_early_exit(&rows, 50.0, row_ll).is_err(),
            "full-data NLL 100 > threshold 50 must reject"
        );

        // Threshold above the full NLL → must accept with the exact LL.
        let ll = bernoulli_margslope_line_search_ll_with_early_exit(&rows, 150.0, row_ll)
            .expect("full-data NLL 100 < threshold 150 must accept");
        assert!(
            (ll - (-100.0)).abs() < 1e-9,
            "accepted LL must be exact, got {ll}"
        );
    }

    /// Regression for the large-scale `IntegrationError`: a Horvitz-Thompson
    /// subsample sum is an *unbiased estimator* of the full-data NLL, not a
    /// lower bound on it, so feeding the kernel an HT-weighted subset against a
    /// full-data threshold can falsely reject a trial whose true full-data NLL
    /// is below the threshold. The BMS line search must therefore only ever pass
    /// the full-data row set.
    #[test]
    pub(crate) fn ht_subsample_against_full_data_threshold_can_falsely_reject() {
        // True per-row NLL: rows 0..10 contribute 10 each, rows 10..100
        // contribute 0. Full-data NLL = 100.
        let row_ll = |i: usize| -> Result<f64, String> { if i < 10 { Ok(-10.0) } else { Ok(0.0) } };
        let threshold = 500.0;

        // Full-data decision: NLL 100 < 500 → accept (the correct decision).
        let full_rows = full_data_rows(100);
        let full =
            bernoulli_margslope_line_search_ll_with_early_exit(&full_rows, threshold, row_ll)
                .expect("full-data NLL 100 < threshold 500 must accept");
        assert!((full - (-100.0)).abs() < 1e-9);

        // HT subsample that happens to draw the 10 high-NLL rows with
        // inverse-inclusion weight 10: weighted sum = 10·10·10 = 1000 > 500.
        // Fed against the full-data threshold the kernel rejects — a FALSE
        // reject. The product invariant is that this row set is never built
        // for a line-search probe; the assertion documents the hazard.
        let ht_rows: Vec<WeightedOuterRow> = (0..10)
            .map(|index| WeightedOuterRow {
                index,
                weight: 10.0,
                stratum: 1,
            })
            .collect();
        assert!(
            bernoulli_margslope_line_search_ll_with_early_exit(&ht_rows, threshold, row_ll)
                .is_err(),
            "HT-weighted sum 1000 spuriously exceeds the full-data threshold 500 — \
             demonstrates why an HT subsample must never certify a line-search reject"
        );
    }

    /// A numerically-flat trial whose full-data NLL exceeds the threshold by
    /// only cross-path accumulation round-off (≈1 ULP) must NOT be early-
    /// rejected: the early exit defers the borderline decision to the exact
    /// full LL return value and the caller's objective/ρ accept test. This is
    /// the biobank gauge-flat marginal/slope hang — the line search rejected
    /// every trial by ~3e-11 at NLL≈1.5e5 (1 ULP) so the trust radius collapsed
    /// and the inner solve spun to its cap. A trial that is genuinely worse by
    /// more than the round-off band must still reject.
    #[test]
    pub(crate) fn flat_trial_within_rounding_band_is_not_early_rejected() {
        // Threshold at the biobank magnitude where the false reject was seen.
        let threshold = 155_598.382_868_126_53_f64;
        let n = 1000usize;
        let rows = full_data_rows(n);

        // Per-row NLL chosen so the full-data NLL sits exactly 1 ULP ABOVE the
        // threshold — a flat trial separated from the threshold only by
        // accumulation round-off.
        let one_ulp_above = threshold + (threshold * f64::EPSILON);
        let per_row_ll = -(one_ulp_above / n as f64);
        let row_ll = move |_: usize| -> Result<f64, String> { Ok(per_row_ll) };
        let ll = bernoulli_margslope_line_search_ll_with_early_exit(&rows, threshold, row_ll)
            .expect(
                "a trial whose full NLL exceeds the threshold by ~1 ULP must not be \
                 early-rejected — the round-off band defers it to the exact LL return",
            );
        assert!(
            ll.is_finite() && (-ll) >= threshold - 1.0,
            "the returned LL must be the exact full-data sum, got {ll}"
        );

        // A trial whose NLL is clearly above the threshold (well beyond the
        // round-off band: +1.0 NLL units at this scale is ~3.4e10 ULP) must
        // still early-reject.
        let high_per_row_ll = -((threshold + 1.0) / n as f64);
        let high_row_ll = move |_: usize| -> Result<f64, String> { Ok(high_per_row_ll) };
        assert!(
            bernoulli_margslope_line_search_ll_with_early_exit(&rows, threshold, high_row_ll)
                .is_err(),
            "a trial worse than the threshold by far more than the round-off band \
             must still early-reject"
        );
    }
}

#[cfg(test)]
mod rigid_row_kernel_closed_form_tests {
    //! The rigid kernel's empirical-grid `row_kernel` and third/fourth tensors
    //! read the closed forms the family's own rigid paths use instead of
    //! compiling the FLEX row program for the row. Both are the same row NLL at
    //! the same calibration root, so every channel must match the inherited
    //! program's value, score, curvature and tensors to the 1e-9
    //! scaled error the closed form is pinned at against its exact oracle
    //! (`empirical_rigid_all_channels_match_independent_polynomial_932`).
    use super::*;
    use gam_linalg::matrix::{DenseDesignMatrix, DesignMatrix};
    use gam_problem::{InverseLink, ParameterBlockState, StandardLink};
    use ndarray::{Array1, Array2};

    /// A skewed, heavy-tailed 65-node latent law, the production grid size.
    fn skewed_grid() -> EmpiricalZGrid {
        let k = 65usize;
        let nodes: Vec<f64> = (0..k)
            .map(|i| {
                let t = -3.0 + 6.0 * i as f64 / (k - 1) as f64;
                t + 0.18 * (t * t - 1.0) + 0.02 * t * t * t
            })
            .collect();
        let raw: Vec<f64> = (0..k)
            .map(|i| {
                let t = -3.0 + 6.0 * i as f64 / (k - 1) as f64;
                (-0.5 * t * t).exp() * (1.0 + 0.3 * (1.7 * t).sin().abs())
            })
            .collect();
        let total: f64 = raw.iter().sum();
        let weights = raw.iter().map(|w| w / total).collect();
        EmpiricalZGrid::new(nodes, weights, "rigid row-kernel closed form").expect("valid grid")
    }

    fn fixture(frailty_sd: Option<f64>) -> (BernoulliMarginalSlopeFamily, Vec<ParameterBlockState>) {
        let n = 48usize;
        let marginal_x = Array2::from_shape_fn((n, 3), |(i, j)| {
            if j == 0 { 1.0 } else { ((i * (j + 2)) as f64 * 0.31).sin() }
        });
        let slope_x = Array2::from_shape_fn((n, 2), |(i, j)| {
            if j == 0 { 1.0 } else { ((i + 3 * j) as f64 * 0.23).cos() }
        });
        let policy = gam_runtime::resource::ResourcePolicy::default_library();
        let latent_measure = LatentMeasureKind::GlobalEmpirical { grid: skewed_grid() };
        let intercept_warm_starts = new_intercept_warm_start_cache_on_law(&latent_measure, n)
            .expect("an intercept cache on the empirical law");
        let family = BernoulliMarginalSlopeFamily {
            jeffreys_armed: true,
            residual: None,
            search: None,
            y: Arc::new(Array1::from_shape_fn(n, |i| if (i * 7) % 5 < 2 { 1.0 } else { 0.0 })),
            weights: Arc::new(Array1::from_shape_fn(n, |i| 0.6 + 0.02 * i as f64)),
            z: Arc::new(Array1::from_shape_fn(n, |i| 1.9 * (i as f64 * 0.57).sin())),
            latent_measure,
            gaussian_frailty_sd: frailty_sd,
            base_link: InverseLink::Standard(StandardLink::Probit),
            marginal_design: DesignMatrix::Dense(DenseDesignMatrix::from(marginal_x.clone())),
            slope_design: DesignMatrix::Dense(DenseDesignMatrix::from(slope_x.clone())),
            score_warp: None,
            link_dev: None,
            policy: policy.clone(),
            intercept_warm_starts: Some(intercept_warm_starts),
            outer_start_levels: None,
        };
        // Marginal η spans roughly ±1.6 and the slope ±0.9 across the rows.
        let marginal_beta = Array1::from_vec(vec![-0.4, 0.9, -0.7]);
        let slope_beta = Array1::from_vec(vec![0.35, -0.55]);
        let states = vec![
            ParameterBlockState { eta: marginal_x.dot(&marginal_beta), beta: marginal_beta },
            ParameterBlockState { eta: slope_x.dot(&slope_beta), beta: slope_beta },
        ];
        (family, states)
    }

    fn scaled_error(actual: f64, expected: f64) -> f64 {
        if !actual.is_finite() || !expected.is_finite() {
            return f64::INFINITY;
        }
        (actual - expected).abs() / actual.abs().max(expected.abs()).max(1.0)
    }

    #[test]
    fn empirical_row_kernel_matches_the_inherited_program_channels() {
        let mut worst = 0.0_f64;
        for frailty_sd in [None, Some(0.6)] {
            let (family, states) = fixture(frailty_sd);
            let n = family.y.len();
            let kern = BernoulliRigidRowKernel::new(family, states);
            for row in 0..n {
                let (value, gradient, hessian) = kern.row_kernel(row).expect("closed-form row");
                let (p_value, p_gradient, p_hessian) =
                    gam_math::jet_tower::program_row_kernel(&kern, row).expect("program row");
                let mut pairs = vec![(value, p_value)];
                for a in 0..2 {
                    pairs.push((gradient[a], p_gradient[a]));
                    for b in 0..2 {
                        pairs.push((hessian[a][b], p_hessian[a][b]));
                    }
                }
                let tower = gam_math::jet_tower::program_full_tower(&kern, row).expect("program tower");
                let third = kern.row_third_full(row).expect("closed-form third");
                let fourth = kern.row_fourth_full(row).expect("closed-form fourth");
                for a in 0..2 {
                    for b in 0..2 {
                        for c in 0..2 {
                            pairs.push((third[a][b][c], tower.t3[a][b][c]));
                            for d in 0..2 {
                                pairs.push((fourth[a][b][c][d], tower.t4[a][b][c][d]));
                            }
                        }
                    }
                }
                for (channel, (actual, expected)) in pairs.into_iter().enumerate() {
                    let error = scaled_error(actual, expected);
                    assert!(
                        error <= 1e-9,
                        "frailty={frailty_sd:?} row={row} channel={channel}: closed form {actual:.16e} \
                         vs program {expected:.16e} (scaled error {error:.3e})"
                    );
                    worst = worst.max(error);
                }
            }
        }
        eprintln!("RIGID-ROW-KERNEL-CLOSED-FORM worst_scaled_error={worst:.3e}");
    }

    /// gam#3035: the four BLAS-3 dense overrides agree with the generic per-row
    /// reductions on the full data and on a Horvitz–Thompson-weighted subsample.
    #[test]
    fn rigid_dense_overrides_match_generic_on_every_row_set_3035() {
        for frailty_sd in [None, Some(0.6)] {
            let (family, states) = fixture(frailty_sd);
            let kern = BernoulliRigidRowKernel::new(family, states);
            crate::test_support::row_set_overrides::assert_dense_overrides_match_generic(
                &format!("rigid BMS frailty={frailty_sd:?}"),
                &kern,
                &[0.4, -0.3, 0.8, -0.6, 0.5],
                &[-0.7, 0.2, 0.5, 0.9, -0.35],
                1e-13,
            );
        }
    }
}
