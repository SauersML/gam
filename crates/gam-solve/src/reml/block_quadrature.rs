//! The deterministic rules of the #784 block-local Laplace correction.
//!
//! A directional cubic diagnostic along the penalized Hessian's eigenpairs finds the
//! directions whose posterior is too skewed for its Laplace summary. The block they span is
//! integrated by a product Gauss–Hermite rule, or, axis by axis, by a short Gauss–Hermite rule
//! or an adaptive composite Gauss–Kronrod rule. Nothing here samples: value, gradient channels
//! and error certificate come from the same nodes.

use gam_linalg::faer_ndarray::fast_ab;
use gam_linalg::matrix::DesignMatrix;
use gam_problem::block_quadrature_refusal::{BlockQuadratureOrderRefusal, BlockQuadratureRefusal};
use crate::estimate::reml::block_quadrature_contract::{
    AxisBreakpoint, BlockExcessTarget, BlockQuadratureMarginal, BlockQuadratureMoments,
    BlockQuadratureOrderStep, CompositeAxisMarginal, CompositeNode, LaplaceMarginalCorrector,
};
use ndarray::{Array1, Array2, ArrayView2, s};

/// Directional cubic non-Gaussianity diagnostic for the Laplace approximation.
///
/// For each positive-curvature Hessian eigenpair `(lambda_r, v_r)`, this computes
///
///   gamma_r = T[v_r, v_r, v_r] / lambda_r^(3/2)
///            = Σ_i c_i (x_i^T v_r)^3 / lambda_r^(3/2),
///
/// and reports `max_r |gamma_r|`. This is invariant to arbitrary coordinate
/// relabeling and uses the full directional cubic contraction rather than only
/// diagonal tensor entries.
/// `max_abs` is the maximum over those eigen-directions, which is exactly what
/// each consumer needs: [`laplace_trustworthiness_from_skewness`] selects
/// directions from, and recomputes its own `max_abs_skewness` from, the
/// per-direction `directional` vector, and the #784 block-local REML correction
/// (`block_quadrature_correction`) uses `max_abs` only as a `> 0` guard. It
/// is not the supremum of `|γ(u)|` over the whole H-unit sphere, which can
/// exceed it; no consumer asks for that supremum (#4260).
///
/// The diagnostic runs along caller-supplied eigenpairs
/// `(eigenvalues[r], eigenvectors[:, r])`, in any order, so the #784
/// correction prices it on the criterion's own eigensystem. `γ[r]` is aligned
/// to pair `r`; a pair without resolved positive curvature carries `γ[r] = 0`.
fn laplace_directional_cubic_diagnostic_on_eigenpairs(
    evals: &Array1<f64>,
    evecs: &Array2<f64>,
    design: &DesignMatrix,
    c_weights: &Array1<f64>,
) -> Result<(f64, Array1<f64>), String> {
    let p = evals.len();
    if p == 0 {
        return Ok((0.0, Array1::zeros(0)));
    }
    if evecs.dim() != (p, p) {
        return Err(format!(
            "directional cubic diagnostic: {} eigenvalues against a {}x{} eigenvector matrix",
            p,
            evecs.nrows(),
            evecs.ncols()
        ));
    }
    let max_eval = evals.iter().fold(0.0_f64, |acc, &ev| acc.max(ev.abs()));
    // An eigenvalue inside the eigensolver band `p·ε·max|λ|` carries no curvature to
    // standardize by.
    let tol = p as f64 * f64::EPSILON * max_eval;
    let mut directional = Array1::<f64>::zeros(p);
    let mut max_abs = 0.0_f64;

    // Build the whitening transform L^{-1} where H = L L^T, so that
    // the standardized cubic along whitened direction u is:
    //   gamma(u) = T[L^{-T}u, L^{-T}u, L^{-T}u]  for ||u||=1
    // Eigenvector directions v_r satisfy u_r = lambda_r^{1/2} v_r (after
    // appropriate normalization), so gamma_r = T[v_r,v_r,v_r] / lambda_r^{3/2}.

    // Phase 1: evaluate gamma_r for all positive-curvature eigenvectors.
    //
    // Every direction here contracts the SAME design against a different
    // eigenvector, so the whole phase is one `X V` product. Issuing it as p
    // independent GEMVs re-streamed `X` from memory p times and made this the
    // single largest cost in a fit profile; batching it hands faer a GEMM that
    // reuses each row of `X` across all directions at once.
    let positive: Vec<usize> = (0..p).filter(|&r| evals[r] > tol).collect();
    if !positive.is_empty() {
        let mut directions = Array2::<f64>::zeros((p, positive.len()));
        for (slot, &r) in positive.iter().enumerate() {
            directions.column_mut(slot).assign(&evecs.column(r));
        }
        let cubics = directional_cubic_contractions(design, c_weights, &directions.view());
        for (slot, &r) in positive.iter().enumerate() {
            let gamma = cubics[slot] / evals[r].powf(1.5);
            directional[r] = if gamma.is_finite() { gamma } else { 0.0 };
            max_abs = max_abs.max(directional[r].abs());
        }
    }

    Ok((max_abs, directional))
}

/// Row-panel height for the batched contraction, chosen so one panel of
/// projections stays inside a few MiB regardless of how many directions are
/// batched: `rows × k ≲ 2^21` doubles (16 MiB).
const CUBIC_PANEL_DOUBLES: usize = 1 << 21;

/// Compute `T[v_r,v_r,v_r] = Σ_i c_i (x_iᵀ v_r)³` for EVERY column `v_r` of
/// `directions` (p × k) in one pass.
///
/// A single-direction contraction forms `X v`, so calling it once per
/// direction forms `X v_1, …, X v_k` — which is the GEMM `X V` spelled as k
/// separate GEMVs. The diagnostic's phase 1 did exactly that over every
/// positive-curvature eigenvector, so the whole O(n·p²) step ran at BLAS-2
/// intensity: each GEMV re-streams all of `X` from
/// memory to reuse a single vector. Forming the product once lets the rows of
/// `X` be reused across all k directions while they are in cache, which is the
/// entire difference between a memory-bound and a compute-bound kernel.
///
/// Rows are processed in panels so the intermediate never scales with `n·k`.
fn directional_cubic_contractions(
    design: &DesignMatrix,
    c_weights: &Array1<f64>,
    directions: &ArrayView2<f64>,
) -> Array1<f64> {
    let k = directions.ncols();
    let mut cubics = Array1::<f64>::zeros(k);
    if k == 0 {
        return cubics;
    }
    match design.as_sparse() {
        Some(x_sparse) => {
            // One structural pass over the CSC nonzeros scatters into all k
            // projection columns at once, instead of k passes that each walk
            // the same index arrays.
            let (symbolic, values) = x_sparse.as_ref().parts();
            let col_ptr = symbolic.col_ptr();
            let row_idx = symbolic.row_idx();
            let rows = x_sparse.nrows().min(c_weights.len());
            if rows == 0 {
                return cubics;
            }
            let panel = (CUBIC_PANEL_DOUBLES / k).clamp(1, rows);
            let mut start = 0;
            while start < rows {
                let stop = (start + panel).min(rows);
                let mut projections = Array2::<f64>::zeros((stop - start, k));
                for col in 0..x_sparse.ncols() {
                    let coeffs = directions.row(col);
                    for ptr in col_ptr[col]..col_ptr[col + 1] {
                        let row = row_idx[ptr];
                        if row < start || row >= stop {
                            continue;
                        }
                        let value = values[ptr];
                        let mut target = projections.row_mut(row - start);
                        for r in 0..k {
                            target[r] += value * coeffs[r];
                        }
                    }
                }
                for (offset, i) in (start..stop).enumerate() {
                    let weight = c_weights[i];
                    let row = projections.row(offset);
                    for r in 0..k {
                        cubics[r] += weight * row[r].powi(3);
                    }
                }
                start = stop;
            }
        }
        None => {
            let x_dense = design.to_dense_arc();
            let x_dense = x_dense.as_ref();
            let rows = x_dense.nrows().min(c_weights.len());
            if rows == 0 {
                return cubics;
            }
            let panel = (CUBIC_PANEL_DOUBLES / k).clamp(1, rows);
            let mut start = 0;
            while start < rows {
                let stop = (start + panel).min(rows);
                let projections = fast_ab(&x_dense.slice(s![start..stop, ..]), directions);
                for (offset, i) in (start..stop).enumerate() {
                    let weight = c_weights[i];
                    let row = projections.row(offset);
                    for r in 0..k {
                        cubics[r] += weight * row[r].powi(3);
                    }
                }
                start = stop;
            }
        }
    }
    for value in cubics.iter_mut() {
        if !value.is_finite() {
            *value = 0.0;
        }
    }
    cubics
}

/// The rules every fit integrates its #784 block correction with.
pub(super) struct BlockQuadrature;

impl LaplaceMarginalCorrector for BlockQuadrature {
    fn directional_cubic_diagnostic(
        &self,
        eigenvalues: &Array1<f64>,
        eigenvectors: &Array2<f64>,
        design: &DesignMatrix,
        c_weights: &Array1<f64>,
    ) -> Result<(f64, Array1<f64>), String> {
        laplace_directional_cubic_diagnostic_on_eigenpairs(
            eigenvalues,
            eigenvectors,
            design,
            c_weights,
        )
    }

    fn block_quadrature_marginal_correction(
        &self,
        target: &dyn BlockExcessTarget,
        axis_orders: &[usize],
    ) -> Result<BlockQuadratureMarginal, BlockQuadratureRefusal> {
        block_quadrature_marginal_correction(target, axis_orders)
    }

    /// The fine rule alone: the admission's paired errors are the certificate.
    fn block_quadrature_marginal_correction_at_certified_orders(
        &self,
        target: &dyn BlockExcessTarget,
        axis_orders: &[usize],
        certified_axis_errors: &[f64],
    ) -> Result<BlockQuadratureMarginal, BlockQuadratureRefusal> {
        block_quadrature_marginal_correction_in_chunks(
            target,
            axis_orders,
            usize::MAX,
            Some(certified_axis_errors),
        )
    }

    fn composite_axis_marginal_correction(
        &self,
        target: &dyn BlockExcessTarget,
        next_order_remainder: f64,
    ) -> Result<CompositeAxisMarginal, BlockQuadratureOrderRefusal> {
        composite_axis_marginal_correction(target, next_order_remainder)
    }

    fn composite_axis_marginal_correction_on_partition(
        &self,
        target: &dyn BlockExcessTarget,
        breakpoints: &[AxisBreakpoint],
    ) -> Result<CompositeAxisMarginal, BlockQuadratureOrderRefusal> {
        composite_axis_marginal_correction_on_partition(target, breakpoints)
    }

    fn publish_order_search_step(
        &self,
        step: &BlockQuadratureOrderStep,
    ) {
        log::debug!("[#784] block quadrature order search: {step}");
    }

    /// `block_quadrature_marginal_correction` refuses an order this rejects as
    /// [`BlockQuadratureRefusal::UnrepresentableOrder`], or as an integration refusal when the
    /// rule cannot be built, because it integrates with the same rule builder.
    fn is_representable_order(&self, order: usize) -> bool {
        gam_math::quadrature::standard_normal_gauss_hermite_order_is_representable(order)
    }
}

/// Streaming log-sum-exp of log terms pushed in order, accumulated against a
/// running maximum exactly as the block-quadrature loop below accumulates its
/// scalar weight (`sum_w *= exp(max_old − max_new)` on a new maximum, then
/// `sum_w += exp(lw − max)`). Its value is `−∞` when nothing was pushed.
///
/// The operation order is the contract, not an implementation detail: the
/// correction is the self-normalised `log Σ wᵢe^{−ΔFᵢ} − log Σ wᵢ`, and when
/// `ΔF ≡ 0` the two reductions run over bit-identical terms in the same
/// order, so they cancel exactly and a Gaussian block reports a correction of
/// exactly `0` with a paired-rule error of exactly `0`. Normalising with the
/// literal `1` the rule's weights sum to in exact arithmetic would instead
/// report the rule's own weight-normalisation roundoff (≈1e-16, and different
/// for the five-node and three-node rules) as a quadrature error.
struct StreamingLogSumExp {
    max_lw: f64,
    sum_w: f64,
}

impl StreamingLogSumExp {
    fn new() -> Self {
        Self {
            max_lw: f64::NEG_INFINITY,
            sum_w: 0.0,
        }
    }

    fn push(&mut self, lw: f64) {
        if lw > self.max_lw {
            self.sum_w *= (self.max_lw - lw).exp();
            self.max_lw = lw;
        }
        self.sum_w += (lw - self.max_lw).exp();
    }

    fn value(&self) -> f64 {
        self.max_lw + self.sum_w.ln()
    }
}

/// A standard-normal Gauss–Hermite rule with each weight replaced by its log.
fn log_weight_gh_rule(rule: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    rule.into_iter()
        .map(|(node, weight)| (node, weight.ln()))
        .collect()
}

/// A product Gauss–Hermite rule over per-axis `(node, ln weight)` tables, enumerated
/// lazily in the order of nested loops over the axes: axis 0 is the
/// most significant digit and the last axis turns fastest, and a node's log weight
/// is the left fold `((0 + ln w₀) + ln w₁) + …` in axis order. Every node and log
/// weight is therefore bitwise the one the recursive enumeration produces, while
/// only the chunk being evaluated is ever held (#784).
struct ProductRuleCursor<'r> {
    tables: Vec<&'r [(f64, f64)]>,
    digits: Vec<usize>,
}

impl<'r> ProductRuleCursor<'r> {
    fn new(tables: Vec<&'r [(f64, f64)]>) -> Self {
        let digits = vec![0; tables.len()];
        Self { tables, digits }
    }

    /// Write the next `log_weights.len()` nodes into the columns of `draws` as whitened
    /// block displacements `z_r/√λ_r`, and their log weights into `log_weights`.
    fn fill(
        &mut self,
        inv_sqrt_lambda: &Array1<f64>,
        draws: &mut Array2<f64>,
        log_weights: &mut [f64],
    ) {
        for (column, log_weight) in log_weights.iter_mut().enumerate() {
            let mut lw = 0.0_f64;
            for (r, table) in self.tables.iter().enumerate() {
                let (node, ln_weight) = table[self.digits[r]];
                draws[(r, column)] = node * inv_sqrt_lambda[r];
                lw += ln_weight;
            }
            *log_weight = lw;
            for r in (0..self.tables.len()).rev() {
                self.digits[r] += 1;
                if self.digits[r] < self.tables[r].len() {
                    break;
                }
                self.digits[r] = 0;
            }
        }
    }
}

/// Hand a product rule of `node_count` nodes to `visit` in chunks of at most `chunk`
/// nodes, in the rule's node order. Each chunk's draws and log weights are dropped
/// before the next chunk's are allocated.
fn visit_product_rule_in_chunks(
    tables: Vec<&[(f64, f64)]>,
    node_count: usize,
    chunk: usize,
    inv_sqrt_lambda: &Array1<f64>,
    mut visit: impl FnMut(&Array2<f64>, &[f64]) -> Result<(), BlockQuadratureRefusal>,
) -> Result<(), BlockQuadratureRefusal> {
    let m = tables.len();
    let mut cursor = ProductRuleCursor::new(tables);
    let mut evaluated = 0usize;
    while evaluated < node_count {
        let width = chunk.min(node_count - evaluated);
        let mut draws = Array2::<f64>::zeros((m, width));
        let mut log_weights = vec![0.0_f64; width];
        cursor.fill(inv_sqrt_lambda, &mut draws, &mut log_weights);
        visit(&draws, &log_weights)?;
        evaluated += width;
    }
    Ok(())
}

/// A target batch that did not return one result per node.
fn batch_length_refusal(returned: usize, nodes: usize) -> BlockQuadratureRefusal {
    BlockQuadratureRefusal::Integration(format!(
        "block_quadrature_marginal_correction: the target returned {returned} results for a \
         {nodes}-node batch"
    ))
}

/// Evaluate the block-local marginal correction `Δ_b` and its ρ-gradient by
/// deterministic product Gauss–Hermite quadrature against the local Laplace
/// Gaussian (issue #784).
///
/// # Math
///
/// Integrate `t ~ q = N(0, diag(1/λ_r))` (the local Laplace Gaussian in the
/// block subspace; standard-normal nodes `z_s` give `t_{s,r}=z_{s,r}/√λ_r`).
/// With the non-Gaussian remainder `ΔF` defined on [`BlockExcessTarget`],
///
///   exp(Δ_b) = E_q[ exp(−ΔF(t)) ],
///
/// computed via a numerically-stable weighted log-sum-exp. The ρ-gradient follows
/// from differentiating `Δ_b = log E_q[e^{−ΔF}]` (the `q`-Gaussian normalizer
/// `½Σ log(2π/λ_r)` cancels against `A_Lap`, leaving only the `ΔF` channel):
///
///   ∂Δ_b/∂ρ_k = E_p[ −∂ΔF/∂ρ_k ],   p ∝ q·e^{−ΔF},
///
/// i.e. the normalized quadrature average of `−∂ΔF/∂ρ_k`. Because value,
/// gradient, and all envelope moments come from the same nodes and target, they
/// are mutually consistent — the contract the outer REML needs.
///
/// Axis `r` uses order `axis_orders[r]`, generated by Golub–Welsch and exact for
/// standard-normal polynomials through degree `2·axis_orders[r] − 1`. For each
/// axis the scalar integral is repeated with that axis one order lower and every
/// other axis unchanged, which gives that axis's deterministic paired-rule
/// difference for the realized non-polynomial integrand. The admission selects
/// the orders so every axis's difference resolves `min(|Δ_b|, 1/n_eff²)`
/// ([`select_block_quadrature_orders`]).
///
/// A one-axis block whose likelihood ends inside the Gaussian's mass
/// ([`BlockExcessTarget::axis_truncation`]) integrates `q` truncated to the feasible
/// interval: `exp(Δ_b) = Z·E_{q|interval}[e^{−ΔF}]` with `Z` the interval's `q`-mass,
/// by every rule transported onto the interval
/// ([`gam_math::quadrature::TruncatedNormalTransport`]). This is the same integral
/// the untransported rule approximates by dropping infeasible nodes, but its
/// integrand has no jump at the ends, so the paired differences resolve at an order
/// the whole-line rule never reaches. The ends move with the fit, and their
/// derivative is carried into the moment channels at the rows that bound them.
///
/// The rule is streamed (#784): nodes are enumerated lazily and handed to the target
/// in chunks, and every accumulator runs node by node in the rule's order, so no
/// buffer grows with the node count. The chunk is the largest the process memory
/// governor admits, and the ledger holds exactly the working set the evaluation
/// allocates: the chunk times the target's declared per-node bytes plus each node's
/// draw column and log weight, the accumulators, and the rule tables. A governor that
/// does not admit a one-node chunk is a typed refusal. A rule with a weight that
/// underflows to zero has passed the largest representable order and is refused
/// rather than evaluated with nodes that carry no mass.
fn block_quadrature_marginal_correction<T: BlockExcessTarget + ?Sized>(
    target: &T,
    axis_orders: &[usize],
) -> Result<BlockQuadratureMarginal, BlockQuadratureRefusal> {
    block_quadrature_marginal_correction_in_chunks(target, axis_orders, usize::MAX, None)
}

/// [`block_quadrature_marginal_correction`] with at most `chunk_limit` nodes per
/// target batch. The accumulators run node by node in the rule's order whatever the
/// chunk, so the limit decides only how much of the rule is live at once. Production
/// passes `usize::MAX` and lets the memory governor decide.
///
/// `certified_axis_errors` is `None` to measure each axis's paired-rule error, or the
/// errors an admission already certified at these orders: the fine rule is then the
/// only rule built and integrated, and those errors are returned as its certificate.
fn block_quadrature_marginal_correction_in_chunks<T: BlockExcessTarget + ?Sized>(
    target: &T,
    axis_orders: &[usize],
    chunk_limit: usize,
    certified_axis_errors: Option<&[f64]>,
) -> Result<BlockQuadratureMarginal, BlockQuadratureRefusal> {
    use BlockQuadratureRefusal::Integration;
    let m = target.block_dim();
    let k = target.rho_dim();
    if axis_orders.len() != m {
        return Err(Integration(format!(
            "block_quadrature_marginal_correction: {} axis orders for a {m}-direction block",
            axis_orders.len()
        )));
    }
    if m == 0 {
        return Ok(BlockQuadratureMarginal {
            value: 0.0,
            rho_gradient: Array1::zeros(k),
            axis_orders: Vec::new(),
            axis_quadrature_errors: Vec::new(),
            quadrature_error: 0.0,
            node_count: 0,
            chunk_nodes: 0,
            reservation_bytes: 0,
            moments: None,
        });
    }
    if let Some(errors) = certified_axis_errors
        && errors.len() != m
    {
        return Err(Integration(format!(
            "block_quadrature_marginal_correction: {} certified axis errors for a {m}-direction \
             block",
            errors.len()
        )));
    }
    let lambdas = target.block_curvatures();
    if lambdas.len() != m {
        return Err(Integration(format!(
            "block_quadrature_marginal_correction: block_curvatures len {} != block_dim {m}",
            lambdas.len()
        )));
    }
    let inv_sqrt_lambda: Array1<f64> = lambdas.mapv(|l| {
        if l > 0.0 {
            1.0 / l.sqrt()
        } else {
            // A non-positive block curvature means the mode is not a strict
            // minimum in this direction; the Laplace Gaussian is undefined
            // there. Reject rather than fabricate a correction.
            f64::NAN
        }
    });
    if inv_sqrt_lambda.iter().any(|v| !v.is_finite()) {
        return Err(Integration(
            "block_quadrature_marginal_correction: non-positive block curvature (mode is not a \
             strict local minimum in an integrated direction)"
                .to_string(),
        ));
    }

    let mut log_rules: Vec<Vec<(f64, f64)>> = Vec::with_capacity(m);
    for (axis, &order) in axis_orders.iter().enumerate() {
        let rule = gam_math::quadrature::standard_normal_gauss_hermite_rule(order).map_err(|error| {
            Integration(format!(
                "standard-normal Gauss–Hermite rule of order {order}: {error}"
            ))
        })?;
        if rule.iter().any(|&(_, weight)| !(weight > 0.0)) {
            return Err(BlockQuadratureRefusal::UnrepresentableOrder { axis, order });
        }
        log_rules.push(log_weight_gh_rule(rule));
    }
    // Each axis's lower rules for its paired difference: one order lower, then two.
    // Certified orders need none.
    let mut lower_rules: Vec<Vec<(usize, Vec<(f64, f64)>)>> = Vec::with_capacity(m);
    for &order in axis_orders
        .iter()
        .filter(|_| certified_axis_errors.is_none())
    {
        let mut lower = Vec::new();
        for lower_order in (order.saturating_sub(2).max(1)..order).rev() {
            let rule = gam_math::quadrature::standard_normal_gauss_hermite_rule(lower_order)
                .map_err(|error| {
                    Integration(format!(
                        "standard-normal Gauss–Hermite rule of order {lower_order}: {error}"
                    ))
                })?;
            lower.push((lower_order, log_weight_gh_rule(rule)));
        }
        lower_rules.push(lower);
    }
    // A one-axis block whose likelihood is defined only on part of the axis is the
    // integral of the Laplace Gaussian truncated to that part. Every rule, fine and
    // lower, is transported onto the interval (`TruncatedNormalTransport`) with its
    // weights unchanged, and the interval's mass `ln Z` joins every estimate, so the
    // value, the paired differences and the moments are those of the truncated
    // integral. The fine rule's standard-normal nodes are kept for the ends'
    // derivatives below.
    let truncation = target.axis_truncation();
    let axis_transport = match truncation.as_deref() {
        Some(truncation) if truncation.lower().is_some() || truncation.upper().is_some() => {
            if m != 1 {
                return Err(Integration(format!(
                    "block_quadrature_marginal_correction: a feasible interval is defined for \
                     a one-axis block, not a {m}-direction block"
                )));
            }
            let sqrt_lambda = lambdas[0].sqrt();
            let transport = gam_math::quadrature::TruncatedNormalTransport::new(
                truncation
                    .lower()
                    .map_or(f64::NEG_INFINITY, |cut| sqrt_lambda * cut.t),
                truncation
                    .upper()
                    .map_or(f64::INFINITY, |cut| sqrt_lambda * cut.t),
            )
            .map_err(|error| {
                Integration(format!(
                    "block_quadrature_marginal_correction: the mode is not inside the block's \
                     feasible interval: {error}"
                ))
            })?;
            let transport_rule = |rule: &mut Vec<(f64, f64)>| {
                rule.iter_mut().try_for_each(|(node, _)| {
                    *node = transport.transport(*node).map_err(|error| {
                        Integration(format!(
                            "block_quadrature_marginal_correction: transporting a node onto \
                             the feasible interval: {error}"
                        ))
                    })?;
                    Ok::<(), BlockQuadratureRefusal>(())
                })
            };
            let standard_nodes: Vec<f64> = log_rules[0].iter().map(|&(node, _)| node).collect();
            transport_rule(&mut log_rules[0])?;
            for (_, rule) in lower_rules.iter_mut().flatten() {
                transport_rule(rule)?;
            }
            // `∂ψ_k/∂(lower, upper)` per fine node, in the rule's node order.
            let sensitivities: Vec<(f64, f64)> = standard_nodes
                .iter()
                .zip(log_rules[0].iter())
                .map(|(&u, &(psi, _))| transport.endpoint_sensitivities(u, psi))
                .collect();
            Some((truncation, transport, sensitivities))
        }
        _ => None,
    };
    let Some(node_count) = axis_orders
        .iter()
        .try_fold(1usize, |nodes, &order| nodes.checked_mul(order))
    else {
        return Err(BlockQuadratureRefusal::WorkingMemory {
            axis_orders: axis_orders.to_vec(),
            node_count: None,
            reason: "the product of the axis orders overflows usize".to_string(),
        });
    };
    let n_obs = target.base_neg_score().map_err(Integration)?.len();

    // The working set. Per node of a chunk: the target's declared bytes plus the
    // node's draw column (m) and log weight. For the whole evaluation: the
    // accumulators `E_p[t ⊗ ngs]` (n·m), `E_p[ngs]` (n), `E_p[t tᵀ]` (m²), `E_p[t]` and
    // the node `t` (m each), the explicit gradient and the target's per-node gradient
    // (k each), the fine and lower rule tables, the cursor's table slices and
    // digits, and on a truncated axis the fine nodes' end sensitivities.
    let f64_bytes = std::mem::size_of::<f64>();
    let working_memory_refusal = |reason: &str| BlockQuadratureRefusal::WorkingMemory {
        axis_orders: axis_orders.to_vec(),
        node_count: Some(node_count),
        reason: reason.to_string(),
    };
    let node_bytes = target
        .node_working_bytes()
        .and_then(|bytes| bytes.checked_add(m.checked_add(1)?.checked_mul(f64_bytes)?))
        .ok_or_else(|| working_memory_refusal("one node's working bytes overflow usize"))?;
    let rule_table_entries = log_rules.iter().map(Vec::len).sum::<usize>()
        + lower_rules
            .iter()
            .flatten()
            .map(|(_, rule)| rule.len())
            .sum::<usize>();
    let rule_table_count = m + lower_rules.iter().map(Vec::len).sum::<usize>();
    let fixed_bytes = n_obs
        .checked_mul(m + 1)
        .and_then(|cells| cells.checked_add(m.checked_mul(m)?.checked_add(2 * (m + k))?))
        .and_then(|cells| cells.checked_mul(f64_bytes))
        .and_then(|bytes| {
            bytes.checked_add(rule_table_entries.checked_mul(std::mem::size_of::<(f64, f64)>())?)
        })
        .and_then(|bytes| {
            bytes.checked_add(
                rule_table_count.checked_mul(std::mem::size_of::<(usize, Vec<(f64, f64)>)>())?,
            )
        })
        .and_then(|bytes| {
            bytes.checked_add(
                m.checked_mul(std::mem::size_of::<&[(f64, f64)]>() + std::mem::size_of::<usize>())?,
            )
        })
        .and_then(|bytes| {
            bytes.checked_add(axis_transport.as_ref().map_or(Some(0), |(_, _, sensitivities)| {
                sensitivities
                    .len()
                    .checked_mul(std::mem::size_of::<(f64, f64)>())
            })?)
        })
        .ok_or_else(|| working_memory_refusal("the accumulators' working bytes overflow usize"))?;
    let governor = gam_runtime::resource::MemoryGovernor::global();
    let mut chunk = chunk_limit.min(node_count);
    let working_memory = loop {
        let admitted = governor.remaining_bytes().saturating_sub(fixed_bytes) / node_bytes;
        chunk = chunk.min(admitted).max(1);
        let requested = node_bytes
            .checked_mul(chunk)
            .and_then(|bytes| bytes.checked_add(fixed_bytes))
            .ok_or_else(|| working_memory_refusal("the chunk's working bytes overflow usize"))?;
        match governor.try_reserve(requested, "#784 block Gauss–Hermite product rule chunk") {
            Ok(reservation) => break reservation,
            Err(error) if chunk == 1 => return Err(working_memory_refusal(&error.to_string())),
            // Another reservation landed between reading the remaining budget and
            // reserving; the next width is re-read against the new remainder and is
            // strictly narrower, so this ends at a one-node chunk.
            Err(_) => chunk -= 1,
        }
    };
    let reservation_bytes = working_memory.bytes();

    // Streaming, numerically-stable accumulation of the weighted log-sum-exp value,
    // the explicit gradient channel `E_p[−∂ΔF/∂ρ]`, AND the gradient-channel
    // moments `E_p[t]`, `E_p[t tᵀ]`, `E_p[ngs]`, `E_p[t ⊗ ngs]` needed by the
    // exact (b)–(d) channel assembly (gradient exactness contract above).
    // Weights are kept relative to a running maximum log-weight: whenever a
    // new maximum arrives, every accumulator is rescaled by
    // `exp(max_old − max_new) ≤ 1`, so each per-draw relative weight is ≤ 1
    // and the sums never overflow. Infeasible / divergent draws contribute
    // zero weight rather than poisoning the estimate.
    let mut max_lw = f64::NEG_INFINITY;
    let mut sum_w = 0.0_f64;
    let mut grad_acc = Array1::<f64>::zeros(k);
    let mut e_t_acc = Array1::<f64>::zeros(m);
    let mut e_tt_acc = Array2::<f64>::zeros((m, m));
    let mut e_ngs_acc = Array1::<f64>::zeros(n_obs);
    let mut e_t_ngs_acc = Array2::<f64>::zeros((n_obs, m));
    // Self-normalised value `log Σ wᵢe^{−ΔFᵢ} − log Σ wᵢ`: the normaliser is
    // the same streaming reduction over the same product log-weights, so the
    // rule's weight-normalisation roundoff cancels rather than being reported
    // as part of the correction (see `StreamingLogSumExp`).
    let mut fine_norm = StreamingLogSumExp::new();
    // On a truncated axis, `Σ_k w_k ∂ΔF/∂t(t_k)·∂ψ_k/∂(lower, upper)` on the same
    // running scale as `sum_w`: the part of each end's derivative that moves the nodes.
    let mut end_slope_acc = [0.0_f64; 2];
    let mut node_index = 0usize;
    let mut t = Array1::<f64>::zeros(m);
    visit_product_rule_in_chunks(
        log_rules.iter().map(Vec::as_slice).collect(),
        node_count,
        chunk,
        &inv_sqrt_lambda,
        |draws, log_weights| {
            for &log_weight in log_weights {
                fine_norm.push(log_weight);
            }
            let chunk_start = node_index;
            node_index += log_weights.len();
            // The per-node design matvec `s = X_t·(V_b·t_s)` is batched over the
            // chunk's columns (the #1082 hot path).
            let batched = target.excess_with_displaced_neg_score_batch(draws);
            if batched.len() != log_weights.len() {
                return Err(batch_length_refusal(batched.len(), log_weights.len()));
            }
            for (column, (excess, displaced_ngs)) in batched.into_iter().enumerate() {
                t.assign(&draws.column(column));
                if !excess.is_finite() {
                    continue;
                }
                let Some(ngs) = displaced_ngs else {
                    // A finite excess always carries a score; absence means infeasible.
                    continue;
                };
                let lw = log_weights[column] - excess;
                if lw > max_lw {
                    // exp(−∞ − lw) = 0 zeroes the (empty) accumulators on the first
                    // feasible draw, so no special-casing is needed.
                    let rescale = (max_lw - lw).exp();
                    sum_w *= rescale;
                    grad_acc *= rescale;
                    e_t_acc *= rescale;
                    e_tt_acc *= rescale;
                    e_ngs_acc *= rescale;
                    e_t_ngs_acc *= rescale;
                    end_slope_acc[0] *= rescale;
                    end_slope_acc[1] *= rescale;
                    max_lw = lw;
                }
                let w = (lw - max_lw).exp();
                sum_w += w;
                // Explicit channel: −∂ΔF/∂ρ.
                grad_acc.scaled_add(-w, &target.excess_rho_gradient(&t));
                // Moment channels (score already computed in the fused call above).
                if ngs.len() != n_obs {
                    return Err(Integration(format!(
                        "block_quadrature_marginal_correction: displaced_neg_score len {} != {n_obs}",
                        ngs.len()
                    )));
                }
                e_t_acc.scaled_add(w, &t);
                e_ngs_acc.scaled_add(w, &ngs);
                for r in 0..m {
                    let wt_r = w * t[r];
                    for q in 0..m {
                        e_tt_acc[(q, r)] += wt_r * t[q];
                    }
                    e_t_ngs_acc.column_mut(r).scaled_add(wt_r, &ngs);
                }
                if let Some((truncation, _, sensitivities)) = axis_transport.as_ref() {
                    let (d_lower, d_upper) = sensitivities[chunk_start + column];
                    let slope = w * truncation.excess_slope(t[0], &ngs);
                    end_slope_acc[0] += slope * d_lower;
                    end_slope_acc[1] += slope * d_upper;
                }
            }
            Ok(())
        },
    )?;
    if !max_lw.is_finite() {
        return Err(Integration(
            "block_quadrature_marginal_correction: all fine quadrature nodes were infeasible"
                .to_string(),
        ));
    }
    let log_mass = axis_transport
        .as_ref()
        .map_or(0.0, |(_, transport, _)| transport.log_mass());
    let value = (max_lw + sum_w.ln()) - fine_norm.value() + log_mass;
    // Self-normalized importance-weighted gradient E_p[−∂ΔF/∂ρ] and moments.
    let (rho_gradient, mut moments) = if sum_w > 0.0 {
        (
            grad_acc / sum_w,
            Some(BlockQuadratureMoments {
                e_t: e_t_acc / sum_w,
                e_tt: e_tt_acc / sum_w,
                e_neg_score: e_ngs_acc / sum_w,
                e_t_neg_score: e_t_ngs_acc / sum_w,
            }),
        )
    } else {
        (Array1::zeros(k), None)
    };
    // A truncated axis's ends move with the mode, the curvature and the block
    // direction, and the value moves with them: through `ln Z` and through every
    // transported node `t_k = ψ_k/√λ`,
    //
    //   D_e = ∂value/∂e = ∂ln Z/∂e − (1/√λ)·E_p[∂ΔF/∂t · ∂ψ/∂e],   e ∈ {lower, upper}.
    //
    // An end at row `i` with slope `x_i = ∂s_i/∂t` sits at `e = √λ·(c − η̂_i)/x_i`
    // for the boundary constant `c`, so
    //
    //   de = −(√λ/x_i)·dη̂_i + (e/2λ)·dλ − (e/x_i)·dx_i.
    //
    // The moment channels read `E_p[ngs_i]` as `∂cost/∂η̂_i`, `x_iᵀE_p[t·ngs_i]`
    // through `M = −½ xᵀE_p[t·ngs] + …` as `λ·∂cost/∂λ`, and `E_p[t·ngs_i]` against
    // `dx_i = X_i·dv` as `∂cost/∂v`, with `cost = −value`. Adding `D_e·√λ/x_i` to
    // the first and `D_e·e/x_i` to the second carries all three motions exactly.
    if let (Some((truncation, transport, _)), Some(moments)) =
        (axis_transport.as_ref(), moments.as_mut())
    {
        let sqrt_lambda = lambdas[0].sqrt();
        let (log_mass_lower, log_mass_upper) = transport.log_mass_endpoint_gradient();
        let ends = [
            (truncation.lower(), transport.lower(), log_mass_lower),
            (truncation.upper(), transport.upper(), log_mass_upper),
        ];
        for ((cut, end, log_mass_gradient), node_part) in ends.into_iter().zip(end_slope_acc) {
            let Some(cut) = cut else { continue };
            let end_derivative = log_mass_gradient - node_part / (sum_w * sqrt_lambda);
            if cut.row >= n_obs || !(cut.row_slope != 0.0) {
                return Err(Integration(format!(
                    "block_quadrature_marginal_correction: a feasible-interval end names row {} \
                     with slope {} in a {n_obs}-row block",
                    cut.row, cut.row_slope
                )));
            }
            moments.e_neg_score[cut.row] += end_derivative * sqrt_lambda / cut.row_slope;
            moments.e_t_neg_score[(cut.row, 0)] += end_derivative * end / cut.row_slope;
        }
    }
    // Paired-rule difference per axis: repeat only the scalar integral with that
    // axis one and two orders lower, every other axis unchanged, and keep the
    // larger difference. The odd-order and even-order Gauss–Hermite sequences
    // converge at different rates and can cross, so a difference with the next
    // lower rule alone can be small while each sequence is still far from the
    // integral (#2623: |Q5 − Q4| = 2.6e-3 against an order-five error of 2.1e-2),
    // while the same-parity rule two orders lower tracks each sequence. Each
    // difference is in the same log-marginal units as Δ_b and is deterministic
    // across rho. An axis at order one has no lower rule, so nothing certifies it.
    let mut axis_quadrature_errors =
        certified_axis_errors.map_or_else(|| Vec::with_capacity(m), <[f64]>::to_vec);
    for (axis, lower) in lower_rules.iter().enumerate() {
        let order = axis_orders[axis];
        if order < 2 {
            axis_quadrature_errors.push(f64::INFINITY);
            continue;
        }
        let mut paired_error = 0.0_f64;
        for (lower_order, lower_rule) in lower {
            let mut tables: Vec<&[(f64, f64)]> = log_rules.iter().map(Vec::as_slice).collect();
            tables[axis] = lower_rule.as_slice();
            // The coarse estimate is the same self-normalised reduction as the
            // fine one (infeasible nodes contribute zero weight to the numerator
            // and keep their weight in the normaliser, exactly as in the fine
            // loop).
            let mut coarse_numerator = StreamingLogSumExp::new();
            let mut coarse_norm = StreamingLogSumExp::new();
            visit_product_rule_in_chunks(
                tables,
                node_count / order * lower_order,
                chunk,
                &inv_sqrt_lambda,
                |draws, log_weights| {
                    let values = target.excess_batch(draws);
                    if values.len() != log_weights.len() {
                        return Err(batch_length_refusal(values.len(), log_weights.len()));
                    }
                    for (&excess, &log_weight) in values.iter().zip(log_weights) {
                        if excess.is_finite() {
                            coarse_numerator.push(log_weight - excess);
                        }
                        coarse_norm.push(log_weight);
                    }
                    Ok(())
                },
            )?;
            let coarse_log_numerator = coarse_numerator.value();
            if !coarse_log_numerator.is_finite() {
                return Err(Integration(format!(
                    "block_quadrature_marginal_correction: every node of the rule with axis \
                     {axis} at order {lower_order} was infeasible"
                )));
            }
            paired_error = paired_error
                .max((value - (coarse_log_numerator - coarse_norm.value() + log_mass)).abs());
        }
        axis_quadrature_errors.push(paired_error);
    }
    let quadrature_error = axis_quadrature_errors
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);

    if !value.is_finite() || rho_gradient.iter().any(|v| !v.is_finite()) {
        return Err(Integration(
            "block_quadrature_marginal_correction: produced a non-finite correction or gradient"
                .to_string(),
        ));
    }
    if let Some(mo) = moments.as_ref()
        && (mo.e_t.iter().any(|v| !v.is_finite())
            || mo.e_tt.iter().any(|v| !v.is_finite())
            || mo.e_neg_score.iter().any(|v| !v.is_finite())
            || mo.e_t_neg_score.iter().any(|v| !v.is_finite()))
    {
        return Err(Integration(
            "block_quadrature_marginal_correction: produced non-finite gradient-channel moments"
                .to_string(),
        ));
    }

    drop(working_memory);
    Ok(BlockQuadratureMarginal {
        value,
        rho_gradient,
        axis_orders: axis_orders.to_vec(),
        axis_quadrature_errors,
        quadrature_error,
        node_count,
        chunk_nodes: chunk,
        reservation_bytes,
        moments,
    })
}

// ───────────────── #784 one-axis composite Gauss–Kronrod rule ─────────────────

/// Gauss nodes of the composite rule's Gauss–Kronrod pair: QUADPACK's `qk15`, the
/// 7-node Gauss rule inside its 15-node Kronrod extension. On the #784 axes it was
/// measured against (binomial axes at n = 50 to 8000 and three quasi-separated walls)
/// the 10- and 15-node Gauss rules resolved every axis at node counts within 25% of
/// it either way, and the smallest pair bisects at the finest grain.
const COMPOSITE_GAUSS_NODES: usize = 7;

/// The composite rule's Gauss–Kronrod pair on `[-1, 1]` in log form: per Kronrod node
/// its abscissa, `ln w_K`, the log magnitude and sign of `w_K − w_G` (the Gauss
/// weight is zero at the Kronrod-only nodes), and `ln(w_K + w_G)`.
///
/// `defect` is the computed pair's own disagreement: both rules integrate every
/// polynomial through degree `2n − 1` exactly, so `Σ (w_K − w_G) xᵏ` vanishes in exact
/// arithmetic, and its largest computed value relative to `Σ (w_K + w_G) |xᵏ|` is the
/// relative move the stored weights make on a smooth integrand that no refinement
/// removes.
struct CompositeKronrodRule {
    nodes: Vec<f64>,
    ln_kronrod_weights: Vec<f64>,
    ln_abs_weight_differences: Vec<f64>,
    weight_difference_signs: Vec<f64>,
    ln_weight_sums: Vec<f64>,
    defect: f64,
}

impl CompositeKronrodRule {
    fn new() -> Result<Self, BlockQuadratureRefusal> {
        let rule = gam_math::quadrature::gauss_kronrod_legendre_rule(COMPOSITE_GAUSS_NODES)
            .map_err(|error| {
                BlockQuadratureRefusal::Integration(format!(
                    "the {COMPOSITE_GAUSS_NODES}-node Gauss–Kronrod–Legendre pair: {error}"
                ))
            })?;
        let differences: Vec<f64> = rule
            .kronrod_weights
            .iter()
            .zip(&rule.gauss_weights)
            .map(|(&kronrod, &gauss)| kronrod - gauss)
            .collect();
        let sums: Vec<f64> = rule
            .kronrod_weights
            .iter()
            .zip(&rule.gauss_weights)
            .map(|(&kronrod, &gauss)| kronrod + gauss)
            .collect();
        let defect = (0..2 * COMPOSITE_GAUSS_NODES)
            .map(|degree| {
                let power = |x: f64| x.powi(degree as i32);
                let moved: f64 = differences
                    .iter()
                    .zip(&rule.nodes)
                    .map(|(&d, &x)| d * power(x))
                    .sum();
                let mass: f64 = sums.iter().zip(&rule.nodes).map(|(&s, &x)| s * power(x).abs()).sum();
                moved.abs() / mass
            })
            .fold(0.0_f64, f64::max);
        Ok(Self {
            ln_kronrod_weights: rule.kronrod_weights.iter().map(|w| w.ln()).collect(),
            ln_abs_weight_differences: differences.iter().map(|d| d.abs().ln()).collect(),
            weight_difference_signs: differences.iter().map(|d| d.signum()).collect(),
            ln_weight_sums: sums.iter().map(|s| s.ln()).collect(),
            defect,
            nodes: rule.nodes,
        })
    }

    fn len(&self) -> usize {
        self.nodes.len()
    }
}

/// `(ln |e^x − 1|, sign(e^x − 1))`, each to full relative precision: `x = −∞` (an
/// infeasible node) is magnitude one with sign −1, and `x = 0` is magnitude zero.
fn ln_abs_expm1(x: f64) -> (f64, f64) {
    if x == f64::NEG_INFINITY {
        (0.0, -1.0)
    } else if x > 0.0 {
        // e^x − 1 = e^x (1 − e^{−x}).
        (x + (-(-x).exp_m1()).ln(), 1.0)
    } else if x < 0.0 {
        ((-x.exp_m1()).ln(), -1.0)
    } else {
        (f64::NEG_INFINITY, 0.0)
    }
}

/// One cell of a composite partition of the logistic coordinate `v ∈ (0, 1)`,
/// `z = ln v − ln(1 − v)`, with its Kronrod nodes. `ln_psi` is the log of the node's
/// mass `h·φ(z)·dz/dv` before the Kronrod weight, `ln_psi_error` a running-error
/// bound (Higham, *ASNA* 2nd ed., §3.3) on its computed value from the cell's exact
/// ends, and `x = −ΔF` (`−∞` at an infeasible node) is filled by an evaluation.
struct CompositeCell {
    lower: AxisBreakpoint,
    upper: AxisBreakpoint,
    z: Vec<f64>,
    ln_psi: Vec<f64>,
    ln_psi_error: Vec<f64>,
    x: Vec<f64>,
}

impl CompositeCell {
    /// The cell `[lower, upper]` and its Kronrod nodes. The half-width is taken in the
    /// coordinate that is precise across the cell (`v` below one half, `1 − v` above),
    /// and each node carries both `v` and `1 − v` from their own midpoints, so a tail
    /// cell of width far below one ulp of one half keeps its nodes distinct.
    fn new(
        lower: AxisBreakpoint,
        upper: AxisBreakpoint,
        rule: &CompositeKronrodRule,
    ) -> Result<Self, BlockQuadratureRefusal> {
        let half_width = if upper.v <= lower.one_minus_v {
            0.5 * (upper.v - lower.v)
        } else {
            0.5 * (lower.one_minus_v - upper.one_minus_v)
        };
        let center_v = 0.5 * (lower.v + upper.v);
        let center_w = 0.5 * (lower.one_minus_v + upper.one_minus_v);
        let ln_half_width = half_width.ln();
        let ln_sqrt_two_pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
        // Each rounded operation adds `u` times its result's magnitude to the bound, and
        // each operand carries its own: the half-width and centres round once from the
        // exact ends, `2π` once before its logarithm.
        let u = gam_linalg::roundoff::UNIT_ROUNDOFF;
        let ln_half_width_error = u + u * ln_half_width.abs();
        let ln_sqrt_two_pi_error = 0.5 * u + u * ln_sqrt_two_pi;
        let mut z = Vec::with_capacity(rule.len());
        let mut ln_psi = Vec::with_capacity(rule.len());
        let mut ln_psi_error = Vec::with_capacity(rule.len());
        for &node in &rule.nodes {
            let v = center_v + half_width * node;
            let w = center_w - half_width * node;
            if !(v > 0.0 && w > 0.0 && half_width > 0.0) {
                return Err(BlockQuadratureRefusal::Integration(format!(
                    "composite Gauss–Kronrod cell v ∈ [{:e}, {:e}] (1 − v ∈ [{:e}, {:e}]) placed \
                     a node at v = {v:e}, 1 − v = {w:e}, outside (0, 1)",
                    lower.v, upper.v, upper.one_minus_v, lower.one_minus_v
                )));
            }
            let (ln_v, ln_w) = (v.ln(), w.ln());
            let node_z = ln_v - ln_w;
            let half_square = 0.5 * node_z * node_z;
            let node_ln_psi = ln_half_width - half_square - ln_sqrt_two_pi - ln_v - ln_w;
            // `v = c + h·node`: the centre's rounding, the half-width's and the
            // product's, and the sum's; a logarithm turns relative error into absolute.
            let offset = (half_width * node).abs();
            let ln_v_error = u * (center_v + 2.0 * offset + v) / v + u * ln_v.abs();
            let ln_w_error = u * (center_w + 2.0 * offset + w) / w + u * ln_w.abs();
            let z_error = ln_v_error + ln_w_error + u * node_z.abs();
            let half_square_error = node_z.abs() * z_error + u * half_square;
            // The four differences of `ln ψ`, left to right, each round their result.
            let first = ln_half_width - half_square;
            let second = first - ln_sqrt_two_pi;
            let third = second - ln_v;
            let error = ln_half_width_error
                + half_square_error
                + ln_sqrt_two_pi_error
                + ln_v_error
                + ln_w_error
                + u * (first.abs() + second.abs() + third.abs() + node_ln_psi.abs());
            z.push(node_z);
            ln_psi.push(node_ln_psi);
            ln_psi_error.push(error);
        }
        Ok(Self {
            lower,
            upper,
            x: vec![f64::NAN; z.len()],
            z,
            ln_psi,
            ln_psi_error,
        })
    }

    /// The bisection point, or `None` when it rounds onto an end in the cell's
    /// precise coordinate.
    fn midpoint(&self) -> Option<AxisBreakpoint> {
        let mid = AxisBreakpoint {
            v: 0.5 * (self.lower.v + self.upper.v),
            one_minus_v: 0.5 * (self.lower.one_minus_v + self.upper.one_minus_v),
        };
        let interior = if self.upper.v <= self.lower.one_minus_v {
            self.lower.v < mid.v && mid.v < self.upper.v
        } else {
            self.upper.one_minus_v < mid.one_minus_v && mid.one_minus_v < self.lower.one_minus_v
        };
        interior.then_some(mid)
    }

    /// The cell's ends in the standard-normal coordinate.
    fn z_bounds(&self) -> (f64, f64) {
        let z = |b: AxisBreakpoint| b.v.ln() - b.one_minus_v.ln();
        (z(self.lower), z(self.upper))
    }
}

/// A composite rule's value and Gauss–Kronrod error from its cells' node values, with
/// the combined normalisers each cell's share is measured against.
struct CompositeSums {
    value: f64,
    cell_errors: Vec<f64>,
    error: f64,
    factors: Vec<f64>,
    a_hat: f64,
    n_hat: f64,
    s_hat: f64,
}

impl CompositeSums {
    /// Cell `c`'s rounding band in the units of its error share: its moves' bands
    /// through the same linearisation, with the target's excess band `excess_band_s`.
    fn share_band(&self, c: usize, share: &CompositeCellSums, excess_band_s: f64) -> f64 {
        let factor = self.factors[c];
        (share.band_s + excess_band_s) * factor / self.n_hat
            + (self.s_hat.abs() / self.n_hat) * (share.band_a * factor / self.a_hat)
    }
}

/// One cell's share of a composite rule's sums, each scaled by `e^{−scale}` with the
/// cell's own `scale = max(ln A_c, ln N_c)`: `A_c = Σ w_K ψ`, `N_c = Σ w_K ψ e^x`,
/// `S_c = Σ w_K ψ (e^x − 1)`, and the embedded Gauss rule's signed moves `δS_c`, `δA_c`.
/// A cell's share depends on its own nodes alone, so an adaptive pass that bisects
/// one cell re-forms only the two halves.
///
/// `band_s` and `band_a` bound how far the computed moves can sit from the exact moves
/// of the same node values' arithmetic, `x` taken as given: each term's formation, by
/// the running bounds on `ln ψ` and on `ln |e^x − 1|`, the rule pair's `defect` on the
/// terms, and the sum of the formed terms. The target's own rounding of `x` enters
/// `δS` through [`CompositeCellSums::excess_band_s`].
#[derive(Clone, Copy)]
struct CompositeCellSums {
    scale: f64,
    ln_a: f64,
    ln_n: f64,
    s: f64,
    delta_s: f64,
    delta_a: f64,
    band_s: f64,
    band_a: f64,
}

impl CompositeCellSums {
    /// The band `δS` carries from the target's rounding of `x`, on this cell's scale:
    /// an excess within `b` of its exact value moves `e^x − 1` by at most `e^x·b`.
    /// `excess_bands[i]` is the target's band at node `i`; an infeasible node is decided
    /// exactly and carries none.
    fn excess_band_s(
        &self,
        cell: &CompositeCell,
        rule: &CompositeKronrodRule,
        excess_bands: &[f64],
    ) -> f64 {
        (0..rule.len())
            .filter(|&i| cell.x[i] != f64::NEG_INFINITY)
            .map(|i| {
                let ln_term = rule.ln_abs_weight_differences[i] + cell.ln_psi[i] - self.scale + cell.x[i];
                // A node whose mass underflows moves nothing, whatever its band.
                let term = ln_term.exp();
                if term == 0.0 { 0.0 } else { term * excess_bands[i] }
            })
            .sum()
    }

    fn of(cell: &CompositeCell, rule: &CompositeKronrodRule) -> Self {
        let log_sum_exp = |term: &dyn Fn(usize) -> f64| -> f64 {
            let max = (0..rule.len()).map(term).fold(f64::NEG_INFINITY, f64::max);
            if max == f64::NEG_INFINITY {
                return max;
            }
            max + (0..rule.len()).map(|i| (term(i) - max).exp()).sum::<f64>().ln()
        };
        let ln_a = log_sum_exp(&|i| rule.ln_kronrod_weights[i] + cell.ln_psi[i]);
        let ln_n = log_sum_exp(&|i| rule.ln_kronrod_weights[i] + cell.ln_psi[i] + cell.x[i]);
        let scale = ln_a.max(ln_n);
        let u = gam_linalg::roundoff::UNIT_ROUNDOFF;
        let (mut s, mut delta_s, mut delta_a) = (0.0_f64, 0.0_f64, 0.0_f64);
        // Per move: the formation bound Σ|term|·ρ, the rule's pair mass Σ (w_K + w_G)·|f|,
        // and the formed terms' absolute sum.
        let (mut formation_s, mut pair_mass_s, mut absolute_s) = (0.0_f64, 0.0_f64, 0.0_f64);
        let (mut formation_a, mut pair_mass_a, mut absolute_a) = (0.0_f64, 0.0_f64, 0.0_f64);
        for i in 0..rule.len() {
            let (ln_excess_gap, gap_sign) = ln_abs_expm1(cell.x[i]);
            let ln_psi = cell.ln_psi[i] - scale;
            s += gap_sign * (rule.ln_kronrod_weights[i] + ln_psi + ln_excess_gap).exp();
            let ln_d = rule.ln_abs_weight_differences[i] + ln_psi;
            let d_sign = rule.weight_difference_signs[i];
            let term_s = (ln_d + ln_excess_gap).exp();
            let term_a = ln_d.exp();
            delta_s += d_sign * gap_sign * term_s;
            delta_a += d_sign * term_a;
            // `ln|w_K − w_G|` rounds its difference and its logarithm; the scale is one
            // float shared by every term and by the factor that later undoes it, so only
            // the differences that apply it round.
            let ln_d_error = u + u * rule.ln_abs_weight_differences[i].abs()
                + cell.ln_psi_error[i]
                + u * (ln_psi.abs() + ln_d.abs());
            // `ln|e^x − 1|`: `expm1` rounds once and the logarithm once more; for `x > 0`
            // the logarithm is of `1 − e^{−x}` and the sum `x + ln(1 − e^{−x})` rounds
            // too. `x = −∞` is the exact gap −1 and `x = 0` the exact zero.
            let ln_gap_error = if gap_sign == 0.0 || cell.x[i] == f64::NEG_INFINITY {
                0.0
            } else if cell.x[i] > 0.0 {
                u * (1.0 + (ln_excess_gap - cell.x[i]).abs() + ln_excess_gap.abs())
            } else {
                u * (1.0 + ln_excess_gap.abs())
            };
            // The exponential rounds its result once more.
            if gap_sign != 0.0 {
                let ln_term_s_error = ln_d_error + ln_gap_error + u * (ln_d + ln_excess_gap).abs();
                formation_s += term_s * (ln_term_s_error + u);
            }
            formation_a += term_a * (ln_d_error + u);
            absolute_s += term_s;
            absolute_a += term_a;
            let ln_pair = rule.ln_weight_sums[i] + ln_psi;
            pair_mass_s += gap_sign.abs() * (ln_pair + ln_excess_gap).exp();
            pair_mass_a += ln_pair.exp();
        }
        let accumulation = gam_linalg::roundoff::accumulation_growth(rule.len() - 1);
        Self {
            scale,
            ln_a,
            ln_n,
            s,
            delta_s,
            delta_a,
            band_s: formation_s + rule.defect * pair_mass_s + accumulation * absolute_s,
            band_a: formation_a + rule.defect * pair_mass_a + accumulation * absolute_a,
        }
    }
}

/// One cell's weighted moment sums, the weights `w = e^{lw − max_lw}` taken against
/// the cell's own running maximum `max_lw` of `lw = ln w_K + ln ψ + x`, so no weight
/// overflows and a cell's sums need not be recomputed when a sibling is bisected.
struct CompositeCellMoments {
    max_lw: f64,
    sum_w: f64,
    rho_gradient: Array1<f64>,
    e_t: f64,
    e_tt: f64,
    e_neg_score: Array1<f64>,
    e_t_neg_score: Array1<f64>,
}

impl CompositeCellMoments {
    fn new(k: usize, n_obs: usize) -> Self {
        Self {
            max_lw: f64::NEG_INFINITY,
            sum_w: 0.0,
            rho_gradient: Array1::zeros(k),
            e_t: 0.0,
            e_tt: 0.0,
            e_neg_score: Array1::zeros(n_obs),
            e_t_neg_score: Array1::zeros(n_obs),
        }
    }

    /// Add one node of log weight `lw` at `t`, with the excess's ρ-gradient and the
    /// displaced negative score there.
    fn add(&mut self, lw: f64, t: f64, rho_gradient: &Array1<f64>, neg_score: &Array1<f64>) {
        if lw > self.max_lw {
            self.absorb_scale((self.max_lw - lw).exp());
            self.max_lw = lw;
        }
        let w = (lw - self.max_lw).exp();
        self.sum_w += w;
        self.rho_gradient.scaled_add(-w, rho_gradient);
        self.e_t += w * t;
        self.e_tt += w * t * t;
        self.e_neg_score.scaled_add(w, neg_score);
        self.e_t_neg_score.scaled_add(w * t, neg_score);
    }

    fn absorb_scale(&mut self, factor: f64) {
        self.sum_w *= factor;
        self.rho_gradient *= factor;
        self.e_t *= factor;
        self.e_tt *= factor;
        self.e_neg_score *= factor;
        self.e_t_neg_score *= factor;
    }

    /// Add `factor` times `other`'s sums, `factor = e^{other.max_lw − self's max}`.
    fn absorb(&mut self, other: &Self, factor: f64) {
        self.sum_w += factor * other.sum_w;
        self.rho_gradient.scaled_add(factor, &other.rho_gradient);
        self.e_t += factor * other.e_t;
        self.e_tt += factor * other.e_tt;
        self.e_neg_score.scaled_add(factor, &other.e_neg_score);
        self.e_t_neg_score.scaled_add(factor, &other.e_t_neg_score);
    }
}

/// The self-normalised `Δ = ln N − ln A` of a composite rule, `A = Σ w_K ψ` and
/// `N = Σ w_K ψ e^x`, with each cell's share of its Gauss–Kronrod error.
///
/// `Δ` is formed as `ln(1 + S/A)` from `S = N − A = Σ w_K ψ (e^x − 1)`, so no node
/// cancels `ψ` against `ψ`: a Gaussian axis (`x ≡ 0`) has `S = 0` and `Δ = 0` exactly.
/// Linearising `Δ` in the two sums, a cell whose embedded Gauss rule moves them by
/// `δS` and `δA` moves `Δ` by `δS/N − (S/N)·δA/A`, and the cell's error share is that
/// bound. Every sum is rescaled from its cell's scale to the largest, so none overflows.
fn combine_composite_sums(
    shares: &[CompositeCellSums],
) -> Result<CompositeSums, BlockQuadratureRefusal> {
    let scale = shares
        .iter()
        .map(|share| share.scale)
        .fold(f64::NEG_INFINITY, f64::max);
    let (mut a_hat, mut n_hat, mut s_hat) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut factors = Vec::with_capacity(shares.len());
    for share in shares {
        let factor = (share.scale - scale).exp();
        a_hat += (share.ln_a - scale).exp();
        n_hat += (share.ln_n - scale).exp();
        s_hat += share.s * factor;
        factors.push(factor);
    }
    let (ln_a, ln_n) = (scale + a_hat.ln(), scale + n_hat.ln());
    if !ln_a.is_finite() || !ln_n.is_finite() {
        return Err(BlockQuadratureRefusal::Integration(format!(
            "composite Gauss–Kronrod rule: ln Σ w_K ψ = {ln_a}, ln Σ w_K ψ e^(−ΔF) = {ln_n} (every \
             node infeasible or a non-finite node mass)"
        )));
    }
    // 1 + S/A is exact to rounding while N/A ≥ 1/2 (Sterbenz); below that the direct
    // difference of the logs carries the relative precision the ratio loses.
    let value = if s_hat >= -0.5 * a_hat {
        (s_hat / a_hat).ln_1p()
    } else {
        ln_n - ln_a
    };
    let cell_errors: Vec<f64> = shares
        .iter()
        .zip(&factors)
        .map(|(share, &factor)| {
            let (delta_s, delta_a) = (share.delta_s.abs() * factor, share.delta_a.abs() * factor);
            delta_s / n_hat + (s_hat.abs() / n_hat) * (delta_a / a_hat)
        })
        .collect();
    let error = cell_errors.iter().sum::<f64>();
    if !value.is_finite() || !error.is_finite() {
        return Err(BlockQuadratureRefusal::Integration(format!(
            "composite Gauss–Kronrod rule produced value {value} with error {error}"
        )));
    }
    Ok(CompositeSums {
        value,
        cell_errors,
        error,
        factors,
        a_hat,
        n_hat,
        s_hat,
    })
}

/// Reserve one chunk of a composite rule's node evaluations beside `fixed_bytes`: the
/// widest chunk of at most `wanted` nodes the memory governor admits. `Err` carries
/// the governor's reason when not even one node is admitted.
fn reserve_composite_chunk(
    fixed_bytes: usize,
    node_bytes: usize,
    wanted: usize,
) -> Result<(gam_runtime::resource::MemoryReservation, usize), String> {
    let governor = gam_runtime::resource::MemoryGovernor::global();
    let mut chunk = wanted.max(1);
    loop {
        let admitted = governor.remaining_bytes().saturating_sub(fixed_bytes) / node_bytes;
        chunk = chunk.min(admitted).max(1);
        let requested = node_bytes
            .checked_mul(chunk)
            .and_then(|bytes| bytes.checked_add(fixed_bytes))
            .ok_or_else(|| "the chunk's working bytes overflow usize".to_string())?;
        match governor.try_reserve(requested, "#784 composite Gauss–Kronrod chunk") {
            Ok(reservation) => return Ok((reservation, chunk)),
            Err(error) if chunk == 1 => return Err(error.to_string()),
            // Another reservation landed between reading the budget and reserving; the
            // next width is re-read against the new remainder and is strictly narrower.
            Err(_) => chunk -= 1,
        }
    }
}

/// The Gauss–Hermite rule of a one-axis target that resolves `min(|Δ|, resolution)` with
/// fewer nodes than one cell of the composite rule, or `None` where no order does.
///
/// An order's error is its distance from the two orders below it, or the standard normal's
/// mass beyond its outermost nodes where that is more. A wall out there moves `Δ` by about
/// as much, and orders that all miss it agree. So the first order that can resolve is the
/// first to see far enough, and each order from two below it is integrated once.
pub(super) fn hermite_axis_marginal_correction(
    corrector: &dyn LaplaceMarginalCorrector,
    target: &dyn BlockExcessTarget,
    resolution: f64,
) -> Result<Option<BlockQuadratureMarginal>, BlockQuadratureRefusal> {
    let mut unseen = Vec::new();
    for order in 2..=2 * COMPOSITE_GAUSS_NODES {
        let rule = gam_math::quadrature::standard_normal_gauss_hermite_rule(order).map_err(|error| {
            BlockQuadratureRefusal::Integration(format!(
                "standard-normal Gauss–Hermite rule of order {order}: {error}"
            ))
        })?;
        let outermost = rule.iter().fold(0.0_f64, |most, (node, _)| most.max(node.abs()));
        unseen.push((order, 2.0 * gam_math::probability::normal_cdf(-outermost)));
    }
    let Some(first) = unseen.iter().position(|&(_, mass)| mass < resolution) else {
        return Ok(None);
    };
    let mut below: Vec<f64> = Vec::new();
    for &(order, mass) in &unseen[first.saturating_sub(2)..] {
        let mut marginal = corrector.block_quadrature_marginal_correction_at_certified_orders(
            target,
            &[order],
            &[f64::INFINITY],
        )?;
        let value = marginal.value;
        if let [.., second, next] = below[..] {
            let error = mass.max(f64::abs(value - next)).max(f64::abs(value - second));
            if error < value.abs().min(resolution) {
                marginal.axis_quadrature_errors = vec![error];
                marginal.quadrature_error = error;
                return Ok(Some(marginal));
            }
        }
        below.push(value);
    }
    Ok(None)
}

/// Integrate `Δ = ln E_z[e^{−ΔF(z/√λ)}]` on a one-axis target by an adaptive
/// composite Gauss–Kronrod rule over `v = 1/(1 + e^{−z})`, and the same gradient
/// channels as [`block_quadrature_marginal_correction`] (#784).
///
/// The partition starts as the whole axis and the cell with the largest error share
/// above its own rounding band is bisected until the error resolves
/// `min(|Δ|, next_order_remainder)`. Two stops are refused, typed: a cell whose
/// midpoint rounds onto an end, and an unresolved error no cell of which is above its
/// rounding band. Every node is evaluated once, with its excess, rounding band and
/// displaced score from one sweep of the rows, and its weight `w_K ψ e^{−ΔF}` streamed
/// into its cell's moments; a bisected cell's moments are replaced by its halves', so
/// the final partition's value, error and moments are exactly those of its nodes, at
/// `t = z/√λ`, the Gauss–Hermite moment contract.
fn composite_axis_marginal_correction<T: BlockExcessTarget + ?Sized>(
    target: &T,
    next_order_remainder: f64,
) -> Result<CompositeAxisMarginal, BlockQuadratureOrderRefusal> {
    composite_axis_rule(target, CompositePartition::Adapt { next_order_remainder })
}

/// The composite rule on the fixed partition `breakpoints` (interior, increasing, in
/// `v`): every cell is evaluated once and none is bisected, so the result is the
/// rule's exact value on those nodes and its gradient channels are that rule's
/// derivative. The Gauss–Kronrod error is measured on the same cells and reported,
/// never acted on. The refusal's `resolution_target` is `∞`: nothing is resolved.
fn composite_axis_marginal_correction_on_partition<T: BlockExcessTarget + ?Sized>(
    target: &T,
    breakpoints: &[AxisBreakpoint],
) -> Result<CompositeAxisMarginal, BlockQuadratureOrderRefusal> {
    composite_axis_rule(target, CompositePartition::Fixed { breakpoints })
}

/// How [`composite_axis_rule`] forms its partition.
#[derive(Clone, Copy)]
enum CompositePartition<'b> {
    /// Start from the whole axis and bisect until the error resolves
    /// `min(|Δ|, next_order_remainder)`, or is rounding below `next_order_remainder`.
    Adapt { next_order_remainder: f64 },
    /// Integrate on these interior breakpoints as given.
    Fixed { breakpoints: &'b [AxisBreakpoint] },
}

fn composite_axis_rule<T: BlockExcessTarget + ?Sized>(
    target: &T,
    partition: CompositePartition<'_>,
) -> Result<CompositeAxisMarginal, BlockQuadratureOrderRefusal> {
    let next_order_remainder = match partition {
        CompositePartition::Adapt { next_order_remainder } => next_order_remainder,
        CompositePartition::Fixed { .. } => f64::INFINITY,
    };
    use BlockQuadratureRefusal::Integration;
    let refuse = |cause: BlockQuadratureRefusal,
                  node_count: usize,
                  paired_error: f64,
                  resolution_target: f64| BlockQuadratureOrderRefusal {
        axis: 0,
        axis_orders: vec![node_count],
        paired_error,
        resolution_target,
        cause,
    };
    let early = |cause| refuse(cause, 0, f64::INFINITY, next_order_remainder);
    let m = target.block_dim();
    let k = target.rho_dim();
    if m != 1 {
        return Err(early(Integration(format!(
            "composite_axis_marginal_correction integrates one axis, not a {m}-direction block"
        ))));
    }
    let lambda = target.block_curvatures().first().copied().unwrap_or(f64::NAN);
    if !(lambda > 0.0) || !lambda.is_finite() {
        return Err(early(Integration(format!(
            "composite_axis_marginal_correction: block curvature {lambda} is not a positive \
             finite curvature (the mode is not a strict local minimum along the axis)"
        ))));
    }
    let inv_sqrt_lambda = lambda.sqrt().recip();
    let rule = CompositeKronrodRule::new().map_err(early)?;
    let n_obs = target.base_neg_score().map_err(|e| early(Integration(e)))?.len();
    let f64_bytes = std::mem::size_of::<f64>();
    // Per node of a chunk: the target's declared bytes plus its draw entry and index.
    let node_bytes = target
        .node_working_bytes()
        .and_then(|bytes| bytes.checked_add(2 * f64_bytes))
        .ok_or_else(|| {
            early(BlockQuadratureRefusal::WorkingMemory {
                axis_orders: Vec::new(),
                node_count: None,
                reason: "one node's working bytes overflow usize".to_string(),
            })
        })?;
    // Per cell: its ends, `z`, `ln ψ` and `x` at each Kronrod node, and its moment
    // accumulators.
    let cell_bytes = std::mem::size_of::<CompositeCell>()
        + 3 * rule.len() * f64_bytes
        + std::mem::size_of::<CompositeCellMoments>()
        + n_obs
            .checked_mul(2)
            .and_then(|rows| rows.checked_add(k))
            .and_then(|entries| entries.checked_mul(f64_bytes))
            .ok_or_else(|| {
                early(BlockQuadratureRefusal::WorkingMemory {
                    axis_orders: Vec::new(),
                    node_count: None,
                    reason: "one cell's moment accumulators overflow usize".to_string(),
                })
            })?;
    let table_bytes = |cells: usize| cells.saturating_mul(cell_bytes);
    let working_memory = |node_count: usize, reason: String| BlockQuadratureRefusal::WorkingMemory {
        axis_orders: vec![node_count],
        node_count: Some(node_count),
        reason,
    };
    // The widest chunk and its reservation over the rule's evaluations.
    let mut chunk_nodes = 0_usize;
    let mut reservation_bytes = 0_usize;

    // Evaluate every node of `cells` once, with its rounding band and displaced score:
    // fill `x = −ΔF`, and return each cell's share, its `δS` band from the target's
    // rounding of `x`, and its moments.
    let mut evaluate = |cells: &mut [CompositeCell],
                        fixed_bytes: usize|
     -> Result<Vec<(CompositeCellSums, f64, CompositeCellMoments)>, BlockQuadratureRefusal> {
        let nodes = cells.len() * rule.len();
        let (reservation, chunk) =
            reserve_composite_chunk(fixed_bytes, node_bytes, nodes)
                .map_err(|reason| working_memory(nodes, reason))?;
        chunk_nodes = chunk_nodes.max(chunk);
        reservation_bytes = reservation_bytes.max(reservation.bytes());
        let mut bands = vec![vec![0.0_f64; rule.len()]; cells.len()];
        let mut moments: Vec<CompositeCellMoments> =
            (0..cells.len()).map(|_| CompositeCellMoments::new(k, n_obs)).collect();
        let flat: Vec<(usize, usize)> = (0..cells.len())
            .flat_map(|c| (0..rule.len()).map(move |i| (c, i)))
            .collect();
        let mut t = Array1::<f64>::zeros(1);
        for block in flat.chunks(chunk) {
            let mut draws = Array2::<f64>::zeros((1, block.len()));
            for (column, &(c, i)) in block.iter().enumerate() {
                draws[(0, column)] = cells[c].z[i] * inv_sqrt_lambda;
            }
            let evaluated = target.excess_band_and_displaced_neg_score_batch(&draws);
            if evaluated.len() != block.len() {
                return Err(batch_length_refusal(evaluated.len(), block.len()));
            }
            for (column, (&(c, i), node)) in block.iter().zip(evaluated).enumerate() {
                let Some(ngs) = node.displaced_neg_score.filter(|_| node.excess.is_finite())
                else {
                    cells[c].x[i] = f64::NEG_INFINITY;
                    continue;
                };
                t[0] = draws[(0, column)];
                if !(node.rounding_band >= 0.0) {
                    return Err(Integration(format!(
                        "composite_axis_marginal_correction: the target's excess rounding band \
                         at t = {:e} is {}, not a non-negative bound",
                        t[0], node.rounding_band
                    )));
                }
                if ngs.len() != n_obs {
                    return Err(Integration(format!(
                        "composite_axis_marginal_correction: displaced_neg_score len {} != {n_obs}",
                        ngs.len()
                    )));
                }
                cells[c].x[i] = -node.excess;
                bands[c][i] = node.rounding_band;
                let lw = rule.ln_kronrod_weights[i] + cells[c].ln_psi[i] - node.excess;
                moments[c].add(lw, t[0], &target.excess_rho_gradient(&t), &ngs);
            }
        }
        drop(reservation);
        Ok(cells
            .iter()
            .zip(bands)
            .zip(moments)
            .map(|((cell, bands), moments)| {
                let share = CompositeCellSums::of(cell, &rule);
                let excess_band = share.excess_band_s(cell, &rule, &bands);
                (share, excess_band, moments)
            })
            .collect())
    };

    let whole_lower = AxisBreakpoint {
        v: 0.0,
        one_minus_v: 1.0,
    };
    let whole_upper = AxisBreakpoint {
        v: 1.0,
        one_minus_v: 0.0,
    };
    let interior: &[AxisBreakpoint] = match partition {
        CompositePartition::Adapt { .. } => &[],
        CompositePartition::Fixed { breakpoints } => breakpoints,
    };
    // `CompositeCell::new` refuses ends that do not increase in the coordinate it forms
    // the cell in. The other coordinate may repeat: below one ulp of one, `1 − v` is one.
    let ends: Vec<AxisBreakpoint> = std::iter::once(whole_lower)
        .chain(interior.iter().copied())
        .chain(std::iter::once(whole_upper))
        .collect();
    let mut cells = ends
        .windows(2)
        .map(|pair| CompositeCell::new(pair[0], pair[1], &rule))
        .collect::<Result<Vec<_>, _>>()
        .map_err(early)?;
    let mut shares = Vec::with_capacity(cells.len());
    let mut excess_bands = Vec::with_capacity(cells.len());
    let mut moments = Vec::with_capacity(cells.len());
    let initial_table = table_bytes(cells.len());
    for (share, band, cell_moments) in evaluate(&mut cells, initial_table).map_err(early)? {
        shares.push(share);
        excess_bands.push(band);
        moments.push(cell_moments);
    }
    let sums = loop {
        let node_count = cells.len() * rule.len();
        let sums = combine_composite_sums(&shares).map_err(|cause| {
            refuse(cause, node_count, f64::INFINITY, next_order_remainder)
        })?;
        let resolution_target = sums.value.abs().min(next_order_remainder);
        if matches!(partition, CompositePartition::Fixed { .. })
            || sums.error == 0.0
            || sums.error < resolution_target
        {
            break sums;
        }
        // Bisect the largest error share that is a measurement: above the band
        // its own arithmetic can leave. A share inside it is noise, and splitting
        // the cell splits the noise without reducing it.
        let worst = (0..cells.len())
            .filter(|&c| sums.cell_errors[c] > sums.share_band(c, &shares[c], excess_bands[c]))
            .max_by(|&a, &b| sums.cell_errors[a].total_cmp(&sums.cell_errors[b]));
        let Some(worst) = worst else {
            // No partition says more about this axis. What is left is rounding, and the value
            // stands if the caller resolves no less: a correction near zero has no error
            // below itself.
            if sums.error < next_order_remainder {
                break sums;
            }
            let rounding_floor = (0..cells.len())
                .map(|c| sums.share_band(c, &shares[c], excess_bands[c]))
                .sum();
            return Err(refuse(
                BlockQuadratureRefusal::CompositeRoundingFloor {
                    cells: cells.len(),
                    rounding_floor,
                },
                node_count,
                sums.error,
                resolution_target,
            ));
        };
        let Some(mid) = cells[worst].midpoint() else {
            let (lower_z, upper_z) = cells[worst].z_bounds();
            return Err(refuse(
                BlockQuadratureRefusal::IndivisibleCompositeCell {
                    lower_z,
                    upper_z,
                    cell_error: sums.cell_errors[worst],
                },
                node_count,
                sums.error,
                resolution_target,
            ));
        };
        let (lower, upper) = (cells[worst].lower, cells[worst].upper);
        let mut halves = vec![
            CompositeCell::new(lower, mid, &rule),
            CompositeCell::new(mid, upper, &rule),
        ]
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map_err(|cause| refuse(cause, node_count, sums.error, resolution_target))?;
        let evaluated = evaluate(&mut halves, table_bytes(cells.len() + 1))
            .map_err(|cause| refuse(cause, node_count, sums.error, resolution_target))?;
        let mut half_shares = Vec::with_capacity(2);
        let mut half_bands = Vec::with_capacity(2);
        let mut half_moments = Vec::with_capacity(2);
        for (share, band, cell_moments) in evaluated {
            half_shares.push(share);
            half_bands.push(band);
            half_moments.push(cell_moments);
        }
        shares.splice(worst..=worst, half_shares);
        excess_bands.splice(worst..=worst, half_bands);
        moments.splice(worst..=worst, half_moments);
        cells.splice(worst..=worst, halves);
    };
    let node_count = cells.len() * rule.len();
    let integration =
        |reason: String| refuse(Integration(reason), node_count, f64::INFINITY, next_order_remainder);

    // The value's weights `w_K ψ e^x` were streamed into each cell's moments against
    // the cell's running maximum, exactly as the Gauss–Hermite pass streams them;
    // the cells' sums are brought to the largest maximum and added.
    let max_lw = moments
        .iter()
        .filter(|cell| cell.sum_w > 0.0)
        .map(|cell| cell.max_lw)
        .fold(f64::NEG_INFINITY, f64::max);
    if max_lw == f64::NEG_INFINITY {
        return Err(integration(
            "composite_axis_marginal_correction: every node was infeasible".to_string(),
        ));
    }
    let mut total = CompositeCellMoments::new(k, n_obs);
    for cell in moments.iter().filter(|cell| cell.sum_w > 0.0) {
        total.absorb(cell, (cell.max_lw - max_lw).exp());
    }
    let sum_w = total.sum_w;
    let rho_gradient = total.rho_gradient / sum_w;
    let moments = BlockQuadratureMoments {
        e_t: Array1::from_elem(1, total.e_t / sum_w),
        e_tt: Array2::from_elem((1, 1), total.e_tt / sum_w),
        e_neg_score: total.e_neg_score / sum_w,
        e_t_neg_score: (total.e_t_neg_score / sum_w).insert_axis(ndarray::Axis(1)),
    };
    if rho_gradient.iter().any(|v| !v.is_finite())
        || !moments.e_t[0].is_finite()
        || !moments.e_tt[(0, 0)].is_finite()
        || moments.e_neg_score.iter().any(|v| !v.is_finite())
        || moments.e_t_neg_score.iter().any(|v| !v.is_finite())
    {
        return Err(integration(
            "composite_axis_marginal_correction: produced a non-finite gradient or gradient-channel \
             moment"
                .to_string(),
        ));
    }
    let breakpoints = cells.iter().skip(1).map(|cell| cell.lower).collect();
    let nodes = cells
        .iter()
        .flat_map(|cell| {
            (0..rule.len()).map(|i| CompositeNode {
                z: cell.z[i],
                ln_weight: rule.ln_kronrod_weights[i] + cell.ln_psi[i],
            })
        })
        .collect();
    log::debug!(
        "[#784] composite Gauss–Kronrod axis: Δ={:.6e}, error {:.4e} over {} cells ({node_count} \
         nodes)",
        sums.value,
        sums.error,
        cells.len()
    );
    Ok(CompositeAxisMarginal {
        marginal: BlockQuadratureMarginal {
            value: sums.value,
            rho_gradient,
            axis_orders: vec![node_count],
            axis_quadrature_errors: vec![sums.error],
            quadrature_error: sums.error,
            node_count,
            chunk_nodes,
            reservation_bytes,
            moments: Some(moments),
        },
        breakpoints,
        nodes,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        block_quadrature_marginal_correction as product_rule,
        composite_axis_marginal_correction as cells,
        composite_axis_marginal_correction_on_partition as cells_on, *,
    };
    use gam_linalg::matrix::SparseDesignMatrix;
    use gam_math::quadrature::standard_normal_gauss_hermite_order_is_representable as representable;
    use crate::estimate::reml::block_quadrature_contract::{
        BlockAxisCut, BlockAxisTruncation, select_block_quadrature_orders,
    };
    use ndarray::array;
    use std::sync::Mutex;

    /// A block whose excess is a sum over its axes, `ΔF(t) = Σ_k f(t_k)`, each term with a strength
    /// of its own: `∂ΔF/∂ρ_k = f(t_k)`. Row `i` scores `rows[i]·Σ_k t_k`. The excess is known as well as
    /// one formed by cancelling terms of size `cancelled`.
    struct Separable<F> {
        lambdas: Array1<f64>,
        cancelled: f64,
        rows: Vec<f64>,
        cut: Option<Cut>,
        f: F,
    }

    /// The interval a likelihood is defined on, whose ends belong to rows 0 and 1, and `f'`.
    #[derive(Clone, Copy)]
    struct Cut {
        lower: f64,
        upper: f64,
        slope: fn(f64) -> f64,
    }

    const ROW_SLOPES: [f64; 2] = [1.5, -0.8];

    fn block<F: Fn(f64) -> f64>(lambdas: &[f64], f: F) -> Separable<F> {
        let lambdas = Array1::from(lambdas.to_vec());
        Separable { lambdas, cancelled: 0.0, rows: Vec::new(), cut: None, f }
    }

    fn quartic(t: f64) -> f64 {
        0.05 * t.powi(4)
    }

    impl<F: Fn(f64) -> f64> BlockExcessTarget for Separable<F> {
        fn block_dim(&self) -> usize {
            self.lambdas.len()
        }
        fn rho_dim(&self) -> usize {
            self.lambdas.len()
        }
        fn block_curvatures(&self) -> &Array1<f64> {
            &self.lambdas
        }
        fn excess(&self, t: &Array1<f64>) -> f64 {
            let inside = |t: f64| self.cut.is_none_or(|cut| cut.lower < t && t < cut.upper);
            t.iter().map(|&t| if inside(t) { (self.f)(t) } else { f64::INFINITY }).sum()
        }
        fn excess_rounding_band(&self, t: &Array1<f64>) -> f64 {
            // A term takes at most five rounded operations, and the sum one for each other term.
            let terms: f64 = t.iter().map(|&t| (self.f)(t).abs()).sum();
            gam_linalg::roundoff::accumulation_band(t.len() + 4, self.cancelled + terms)
        }
        fn excess_rho_gradient(&self, t: &Array1<f64>) -> Array1<f64> {
            t.mapv(|t| (self.f)(t))
        }
        fn displaced_neg_score(&self, t: &Array1<f64>) -> Result<Array1<f64>, String> {
            Ok(self.rows.iter().map(|row| row * t.sum()).collect())
        }
        fn base_neg_score(&self) -> Result<Array1<f64>, String> {
            Ok(Array1::zeros(self.rows.len()))
        }
        fn node_working_bytes(&self) -> Option<usize> {
            let floats = self.rows.len() + self.lambdas.len();
            Some(size_of::<(f64, Option<Array1<f64>>)>() + floats * size_of::<f64>())
        }
        fn axis_truncation(&self) -> Option<Box<dyn BlockAxisTruncation + '_>> {
            self.cut.map(|cut| Box::new(cut) as Box<dyn BlockAxisTruncation>)
        }
    }

    impl BlockAxisTruncation for Cut {
        fn lower(&self) -> Option<BlockAxisCut> {
            let end = BlockAxisCut { t: self.lower, row: 0, row_slope: ROW_SLOPES[0] };
            self.lower.is_finite().then_some(end)
        }
        fn upper(&self) -> Option<BlockAxisCut> {
            let end = BlockAxisCut { t: self.upper, row: 1, row_slope: ROW_SLOPES[1] };
            self.upper.is_finite().then_some(end)
        }
        fn excess_slope(&self, t: f64, displaced_neg_score: &Array1<f64>) -> f64 {
            assert_eq!(displaced_neg_score.len(), 2);
            (self.slope)(t)
        }
    }

    const START: f64 = -0.6;

    /// The quartic between two ends, where it jumps.
    fn between_two_ends() -> Separable<fn(f64) -> f64> {
        let cut = Cut { lower: START, upper: 0.9, slope: |t| 0.2 * t.powi(3) };
        Separable { rows: vec![0.0; 2], cut: Some(cut), ..block(&[2.0], quartic as fn(f64) -> f64) }
    }

    /// `e^{−ΔF} = √(1 + t/c)` from its zero on, as the inverse Gaussian's canonical link has it.
    fn from_a_root() -> Separable<fn(f64) -> f64> {
        let cut = Cut { lower: START, upper: f64::INFINITY, slope: |t| -0.5 / (t - START) };
        let root: fn(f64) -> f64 = |t| -0.5 * (1.0 - t / START).ln();
        Separable { rows: vec![0.0; 2], cut: Some(cut), ..block(&[2.0], root) }
    }

    /// `ln ∫ N(t; 0, 1/λ) e^{−f(t)} dt` by Simpson's rule in `v` for `t = lower + v²`, which makes
    /// a root at the lower end smooth. Beyond twelve deviations there is nothing left in doubles.
    fn simpson(target: &Separable<fn(f64) -> f64>) -> f64 {
        let lambda = target.lambdas[0];
        let far = 12.0 / lambda.sqrt();
        let (lower, upper) = target.cut.map_or((-far, far), |cut| (cut.lower, cut.upper.min(far)));
        let intervals = 20_000;
        let h = (upper - lower).sqrt() / f64::from(intervals);
        let sum: f64 = (0..=intervals)
            .map(|j| {
                let weight = if j == 0 || j == intervals { 1.0 } else { f64::from(2 + 2 * (j % 2)) };
                let v = f64::from(j) * h;
                let t = lower + v * v;
                weight * 2.0 * v * (-0.5 * lambda * t * t - (target.f)(t)).exp()
            })
            .sum();
        (sum * h / 3.0 * (lambda / std::f64::consts::TAU).sqrt()).ln()
    }

    /// The diagnostic is `Σᵢ cᵢ (xᵢᵀv)³ / λ^{3/2}` along each eigenvector, from a dense design and a
    /// sparse one alike. A pair without curvature has none.
    #[test]
    fn the_diagnostic_is_the_scaled_third_derivative_along_each_eigenvector() {
        use faer::sparse::{SparseColMat, Triplet};
        let (n, p) = (37, 5);
        let x = Array2::from_shape_fn((n, p), |(i, j)| {
            (i as f64 * 0.37 + j as f64 * 1.13).sin() * (1.0 + j as f64 * 0.25)
        });
        let c = Array1::from_shape_fn(n, |i| 0.6 - 0.05 * i as f64 + (i % 3) as f64 * 0.4);
        let vectors = Array2::from_shape_fn((p, p), |(j, r)| {
            (j as f64 * 0.91 - r as f64 * 0.44).cos()
        });
        let values = array![0.5, 2.0, 0.0, 1.0, 4.0];
        let entries: Vec<_> =
            x.indexed_iter().map(|((i, j), &value)| Triplet::new(i, j, value)).collect();
        let sparse = SparseColMat::try_new_from_triplets(n, p, &entries).expect("a sparse twin");
        let sparse = DesignMatrix::Sparse(SparseDesignMatrix::new(sparse));
        for design in [DesignMatrix::from(x.clone()), sparse] {
            let (largest, found) = BlockQuadrature
                .directional_cubic_diagnostic(&values, &vectors, &design, &c)
                .expect("a diagnostic");
            let mut most = 0.0_f64;
            for (r, &value) in values.iter().enumerate() {
                let along = x.dot(&vectors.column(r));
                let cubic: f64 = along.iter().zip(&c).map(|(along, c)| c * along.powi(3)).sum();
                let expected = if value > 0.0 { cubic / value.powf(1.5) } else { 0.0 };
                assert!((found[r] - expected).abs() <= 1e-9 * expected.abs().max(1.0), "{r}");
                most = most.max(found[r].abs());
            }
            assert_eq!(largest, most);
        }
    }

    /// A Gaussian block needs no correction, and gets exactly none from either rule.
    #[test]
    fn a_gaussian_block_has_no_correction() {
        let gaussian = block(&[2.0], |_| 0.0);
        let product = product_rule(&gaussian, &[5]).expect("a product rule");
        let whole_axis = cells(&gaussian, 1e-9).expect("one cell");
        assert!(whole_axis.breakpoints.is_empty());
        for out in [&product, &whole_axis.marginal] {
            assert_eq!((out.value, out.quadrature_error, out.rho_gradient[0]), (0.0, 0.0, 0.0));
        }
    }

    /// An axis has the mass of its integral, also where the likelihood ends inside the Gaussian's
    /// mass. A rule over the whole line that drops the nodes outside resolves neither the jump nor
    /// the root at any order.
    #[test]
    fn an_axis_has_the_mass_of_its_integral() {
        let whole = block(&[2.0], quartic as fn(f64) -> f64);
        for (target, order, tolerance) in
            [(whole, 40, 1e-9), (between_two_ends(), 40, 1e-9), (from_a_root(), 60, 1e-11)]
        {
            let out = product_rule(&target, &[order]).expect("an integral");
            let truth = simpson(&target);
            assert!((out.value - truth).abs() <= tolerance, "{} against {truth}", out.value);
            assert!(out.quadrature_error <= 10.0 * tolerance, "error {}", out.quadrature_error);
        }
    }

    /// Moving an end moves the value by the integrand there. That derivative enters the moments of
    /// the row whose domain ends: divided by the row's slope, and times `t` in the moment with `t`.
    /// The root's integrand vanishes at its end, and so does the derivative.
    #[test]
    fn a_moving_end_enters_the_moments_of_its_row() {
        for (target, order, tolerance) in
            [(between_two_ends(), 100, 1e-11), (from_a_root(), 60, 2e-8)]
        {
            let out = product_rule(&target, &[order]).expect("an integral");
            let moments = out.moments.as_ref().expect("moments");
            let cut = target.cut.expect("a cut");
            for (row, t, sign) in [(0, cut.lower, -1.0), (1, cut.upper, 1.0)] {
                let density = if t.is_finite() {
                    let normal = (2.0 / std::f64::consts::TAU).sqrt();
                    normal * (-t * t - (target.f)(t) - out.value).exp()
                } else {
                    0.0
                };
                let moved = moments.e_neg_score[row] * ROW_SLOPES[row];
                assert!((moved - sign * density).abs() <= tolerance, "row {row}: {moved}");
                if t.is_finite() {
                    let with_t = moments.e_t_neg_score[(row, 0)] - t * moments.e_neg_score[row];
                    assert!(with_t.abs() <= 1e-15, "row {row}: {with_t:e}");
                }
            }
        }
    }

    fn bits(out: &BlockQuadratureMarginal) -> Vec<u64> {
        let moments = out.moments.as_ref().expect("moments");
        std::iter::once(&out.value)
            .chain(&out.rho_gradient)
            .chain(&moments.e_t)
            .chain(&moments.e_tt)
            .chain(&moments.e_neg_score)
            .chain(&moments.e_t_neg_score)
            .map(|value| value.to_bits())
            .collect()
    }

    /// The axes of a separable block add up. How many nodes are live at once changes no bit, and
    /// neither do orders that an admission has certified: they skip the paired rules and carry the
    /// admission's errors.
    #[test]
    fn a_product_rule_is_one_rule_however_it_is_streamed() {
        let (lambdas, orders) = ([2.0, 1.0, 0.5], [3, 4, 2]);
        let target = Separable { rows: vec![0.3, -0.7], ..block(&lambdas, quartic) };
        let whole = product_rule(&target, &orders).expect("the rule");
        assert_eq!(whole.node_count, 24);
        let mut sum = 0.0;
        for axis in 0..3 {
            let alone = product_rule(&block(&lambdas[axis..=axis], quartic), &orders[axis..=axis])
                .expect("one axis");
            sum += alone.value;
            assert!((whole.rho_gradient[axis] - alone.rho_gradient[0]).abs() < 1e-13);
        }
        assert!((whole.value - sum).abs() < 1e-13, "{} against {sum}", whole.value);

        for chunk in [1, 5, 24] {
            let part = block_quadrature_marginal_correction_in_chunks(&target, &orders, chunk, None)
                .expect("the rule in chunks");
            assert_eq!((part.chunk_nodes, bits(&part)), (chunk, bits(&whole)));
            assert_eq!(part.axis_quadrature_errors, whole.axis_quadrature_errors);
        }
        let certified = |errors: &[f64]| {
            BlockQuadrature
                .block_quadrature_marginal_correction_at_certified_orders(&target, &orders, errors)
        };
        let errors = [3.0e-9, 0.0, 7.5e-10];
        let latched = certified(&errors).expect("the rule at certified orders");
        assert_eq!(bits(&latched), bits(&whole));
        assert_eq!((latched.quadrature_error, latched.axis_quadrature_errors), (3e-9, errors.to_vec()));
        assert!(certified(&[1e-9]).is_err(), "one error for each axis");
    }

    // ── The order search ─────────────────────────────────────────────────────

    /// The standard rules, with a record of what the order search asks. With a script the rule
    /// integrates nothing: `|Δ|` is one, and the paired difference at order `4 + i` is the script's
    /// entry `i`, or its last.
    #[derive(Default)]
    struct Probe {
        script: Vec<f64>,
        orders: Mutex<Vec<Vec<usize>>>,
        next: Mutex<Vec<usize>>,
    }

    impl LaplaceMarginalCorrector for Probe {
        fn directional_cubic_diagnostic(
            &self,
            values: &Array1<f64>,
            vectors: &Array2<f64>,
            design: &DesignMatrix,
            c: &Array1<f64>,
        ) -> Result<(f64, Array1<f64>), String> {
            BlockQuadrature.directional_cubic_diagnostic(values, vectors, design, c)
        }
        fn block_quadrature_marginal_correction(
            &self,
            target: &dyn BlockExcessTarget,
            orders: &[usize],
        ) -> Result<BlockQuadratureMarginal, BlockQuadratureRefusal> {
            self.orders.lock().expect("the record").push(orders.to_vec());
            let Some(last) = self.script.last() else {
                return product_rule(target, orders);
            };
            let error = *self.script.get(orders[0] - 4).unwrap_or(last);
            Ok(BlockQuadratureMarginal {
                value: 1.0,
                rho_gradient: Array1::zeros(target.rho_dim()),
                axis_orders: orders.to_vec(),
                axis_quadrature_errors: vec![error],
                quadrature_error: error,
                node_count: orders[0],
                chunk_nodes: orders[0],
                reservation_bytes: 0,
                moments: None,
            })
        }
        fn composite_axis_marginal_correction(
            &self,
            target: &dyn BlockExcessTarget,
            remainder: f64,
        ) -> Result<CompositeAxisMarginal, BlockQuadratureOrderRefusal> {
            cells(target, remainder)
        }
        fn composite_axis_marginal_correction_on_partition(
            &self,
            target: &dyn BlockExcessTarget,
            breakpoints: &[AxisBreakpoint],
        ) -> Result<CompositeAxisMarginal, BlockQuadratureOrderRefusal> {
            cells_on(target, breakpoints)
        }
        fn publish_order_search_step(&self, step: &BlockQuadratureOrderStep) {
            BlockQuadrature.publish_order_search_step(step);
        }
        fn is_representable_order(&self, order: usize) -> bool {
            self.next.lock().expect("the record").push(order);
            representable(order)
        }
    }

    /// The search raises one axis by one order at a time and ends at the first orders that resolve
    /// every axis. A nearly Gaussian block resolves where the search begins.
    #[test]
    fn the_order_search_ends_at_the_first_orders_that_resolve() {
        for (lambdas, strength, remainder, raises) in [
            (&[1.0][..], 1e-6, 1e-4, false),
            (&[3.0][..], 0.05, 1e-6, true),
            (&[3.0, 1.5][..], 0.05, 1e-6, true),
        ] {
            let target = block(lambdas, |t: f64| strength * t.powi(4));
            let probe = Probe::default();
            let found = select_block_quadrature_orders(&probe, &target, remainder)
                .expect("a quartic block resolves");
            let orders = probe.orders.into_inner().expect("the record");
            assert_eq!(orders[0], vec![4; lambdas.len()]);
            assert_eq!(orders.last(), Some(&found.axis_orders));
            assert_eq!(orders.len() > 1, raises, "{orders:?}");
            for (step, at) in orders.iter().enumerate() {
                assert_eq!(at.iter().sum::<usize>(), 4 * lambdas.len() + step, "{orders:?}");
                let out = product_rule(&target, at).expect("the rule");
                let resolution = out.value.abs().min(remainder);
                let resolved = out.axis_quadrature_errors.iter().all(|&error| error < resolution);
                assert_eq!(resolved, step + 1 == orders.len(), "{at:?} of {orders:?}");
            }
        }
    }

    /// An axis is raised until it resolves or no larger order is representable, and its rate on
    /// the way decides nothing (#784). It may rise before it contracts, alternate, or hardly
    /// contract from order four to five: a stop that projected from that first ratio refused a
    /// measured fit at order five. Representability is asked of the next order only, since a scan
    /// for the largest one took most of a second in every process.
    #[test]
    fn an_axis_is_raised_until_it_resolves_or_no_order_is_left() {
        let target = block(&[2.0], quartic);
        let measured = 5.9602e-4;
        let alternating = (0..13_i32).map(|i| 1e-2 * 0.4_f64.powi(i / 2) * f64::from(1 + i % 2));
        for (script, remainder, resolves) in [
            (vec![1e-2, 1e-4, 1e-7], 1e-6, Some(6)),
            (
                vec![measured / 0.98887, measured, 0.1 * measured, 1e-2 * measured, 1e-3 * measured],
                1.4005e-6,
                Some(8),
            ),
            (vec![1e-2, 2e-2, 4e-2, 5e-3, 5e-4, 5e-5, 5e-7], 1e-6, Some(10)),
            (alternating.collect(), 1e-4, Some(16)),
            (vec![1e-2, 2e-2], 1e-6, None),
        ] {
            let probe = Probe { script, ..Probe::default() };
            let found = select_block_quadrature_orders(&probe, &target, remainder);
            let (last, asked) = match (found, resolves) {
                (Ok(found), Some(order)) => {
                    assert_eq!(found.axis_orders, [order]);
                    (order, order)
                }
                (Err(refusal), None) => {
                    let BlockQuadratureRefusal::UnresolvableAtRepresentableOrders {
                        order,
                        running_minimum,
                        max_representable_order,
                    } = refusal.cause
                    else {
                        panic!("{refusal}");
                    };
                    assert_eq!((running_minimum, max_representable_order), (1e-2, order));
                    product_rule(&target, &[order]).expect("the largest order integrates");
                    product_rule(&target, &[order + 1]).expect_err("a weight of the next is zero");
                    (order, order + 1)
                }
                (found, resolves) => panic!("{found:?}, not {resolves:?}"),
            };
            let orders = probe.orders.into_inner().expect("the record");
            assert!(orders.iter().flatten().copied().eq(4..=last), "{orders:?}");
            let next = probe.next.into_inner().expect("the record");
            assert!(next.iter().copied().eq(5..=asked), "{next:?}");
        }
    }

    /// A smooth axis takes a rule shorter than one cell. Orders four to six end within 3.4
    /// deviations and agree on zero where a wall at four moves the value by -3.4e-5, so an order
    /// counts only if it sees far enough.
    #[test]
    fn a_short_rule_serves_where_it_sees_far_enough() {
        let resolution = 1e-6;
        let smooth = block(&[1.0], |t: f64| 1e-3 * t.powi(4));
        let short = hermite_axis_marginal_correction(&BlockQuadrature, &smooth, resolution)
            .expect("a smooth axis integrates")
            .expect("a low order resolves it");
        let long = cells(&smooth, 1e-9).expect("cells resolve it").marginal;
        assert!(short.node_count < 15 && long.node_count > 15);
        assert!(short.quadrature_error < resolution);
        let gap = (short.value - long.value).abs();
        assert!(gap < short.quadrature_error + long.quadrature_error, "{gap:e} apart");

        let wall = block(&[1.0], |t: f64| (40.0 * (t - 4.0)).exp());
        for order in 4..=6 {
            let blind = product_rule(&wall, &[order]).expect("a wall").value;
            assert!(blind.abs() < 1e-12, "order {order}: {blind:e}");
        }
        let seen = hermite_axis_marginal_correction(&BlockQuadrature, &wall, resolution);
        assert!(seen.expect("a wall integrates").is_none());
    }

    // ── Cells ────────────────────────────────────────────────────────────────

    /// On a smooth axis cells and polynomials are one integral, with one gradient and one second
    /// moment. A cell may end at `v = 1.6e-27`, whose complement is one in doubles.
    #[test]
    fn cells_agree_with_polynomials_on_a_smooth_axis() {
        let (target, remainder) = (block(&[2.0], quartic), 1e-10);
        let truth = product_rule(&target, &[40]).expect("order 40");
        let adapted = cells(&target, remainder).expect("cells resolve it");
        let mut split = adapted.breakpoints.clone();
        split.insert(0, AxisBreakpoint { v: 1.6e-27, one_minus_v: 1.0 });
        let split = cells_on(&target, &split).expect("a cell in the tail").marginal;
        assert_eq!(split.node_count, adapted.marginal.node_count + 15);
        assert!(adapted.marginal.quadrature_error < remainder);
        for out in [&adapted.marginal, &split] {
            let error = out.quadrature_error + truth.quadrature_error;
            assert!((out.value - truth.value).abs() <= error, "{} ± {error:e}", out.value);
            assert!((out.rho_gradient[0] - truth.rho_gradient[0]).abs() < 1e-9);
            let second = |out: &BlockQuadratureMarginal| {
                out.moments.as_ref().expect("moments").e_tt[(0, 0)]
            };
            assert!((second(out) - second(&truth)).abs() < 1e-9);
        }
    }

    /// Along a separated direction the likelihood is flat on one side and a wall on the other,
    /// which no representable order resolves (#784). Cells do. The walls' values are an adaptive
    /// quadrature's at 1e-14, the step's is `ln Φ(0.1)`. Below the rounding of the nodes' masses
    /// every cell's error is noise, and the search says so instead of halving cells without end.
    #[test]
    fn cells_resolve_a_wall_down_to_rounding() {
        let remainder = 1.5e-9;
        for (steepness, truth) in
            [(30.0_f64, -0.538_894_114_721_946_4), (120.0, -0.529_194_471_745_027_8)]
        {
            let wall = block(&[1.0], |t: f64| (steepness * (t - 0.23)).exp());
            select_block_quadrature_orders(&BlockQuadrature, &wall, remainder)
                .expect_err("a polynomial resolves no wall");
            let out = cells(&wall, remainder).expect("cells do").marginal;
            assert!(out.quadrature_error < remainder, "error {:e}", out.quadrature_error);
            assert!((out.value - truth).abs() < remainder, "{} against {truth}", out.value);
        }

        let step = block(&[1.0], |t| if t > 0.1 { f64::INFINITY } else { 0.0 });
        let value = cells(&step, 1e-10).expect("cells resolve a step").marginal.value;
        assert!((value - 0.539_827_837_277_028_9_f64.ln()).abs() < 1e-10, "{value}");
        let refusal = cells(&step, f64::MIN_POSITIVE).expect_err("nothing resolves that");
        let floor = match refusal.cause {
            BlockQuadratureRefusal::CompositeRoundingFloor { cells: 2.., rounding_floor } => {
                rounding_floor
            }
            other => panic!("{other}"),
        };
        assert!(floor > refusal.resolution_target && floor.is_finite(), "floor {floor:e}");
        assert!(refusal.paired_error < 1e-12, "error {:e}", refusal.paired_error);

        // An excess below the rounding of the terms it cancels: its mean is zero, so the error is
        // above the value, and no partition lowers it. Both are far below what is asked for.
        for size in [1e-16, 1e-20, 1e-30] {
            let faint = Separable { cancelled: 1.0, ..block(&[1.0], |t: f64| size * (t * t - 1.0)) };
            let out = cells(&faint, 1e-9).unwrap_or_else(|refusal| panic!("{size:e}: {refusal}"));
            let (value, error) = (out.marginal.value, out.marginal.quadrature_error);
            assert!(value.abs() < error && error < size, "{size:e}: {value:e} ± {error:e}");
        }
    }

    /// The partition of an admission is latched, so the criterion is one rule and a smooth function
    /// of the smoothing parameters. Cells adapted at every evaluation gave it another rule each time
    /// (#3195). On the latched partition the rule is the adapted one to the last bit, and a moving
    /// wall moves the value by the rule's own gradient channel: `∂ΔF/∂z₀ = −b ΔF`. The wall on the
    /// other side needs the partition reversed, so the solver orients an axis before it latches.
    #[test]
    fn a_latched_partition_is_one_smooth_rule_3195() {
        let (b, remainder) = (30.0_f64, 1.5e-9);
        let wall = |b: f64, z0: f64| {
            block(&[1.7], move |t: f64| (b * (t * 1.7_f64.sqrt() - z0)).exp())
        };
        let adapted = cells(&wall(b, 0.23), remainder).expect("cells resolve a wall");
        let on = |target: &dyn BlockExcessTarget, partition: &[AxisBreakpoint]| {
            cells_on(target, partition).map(|out| out.marginal)
        };
        let latched = |z0: f64| on(&wall(b, z0), &adapted.breakpoints).expect("the latched rule");
        let same = latched(0.23);
        assert_eq!(bits(&same), bits(&adapted.marginal));
        assert_eq!(same.quadrature_error, adapted.marginal.quadrature_error);

        let h = 1e-5;
        let difference = (latched(0.23 + h).value - latched(0.23 - h).value) / (2.0 * h);
        let slope = -b * same.rho_gradient[0];
        assert!((difference - slope).abs() <= 1e-6 * slope.abs(), "{difference} against {slope}");

        let mut backwards = adapted.breakpoints.clone();
        backwards.reverse();
        assert!(on(&wall(b, 0.23), &backwards).is_err(), "breakpoints increase");
        let reversed: Vec<_> = backwards
            .iter()
            .map(|end| AxisBreakpoint { v: end.one_minus_v, one_minus_v: end.v })
            .collect();
        let mirrored = wall(-b, -0.23);
        let missed = on(&mirrored, &adapted.breakpoints).expect("an integral").quadrature_error;
        assert!(missed > remainder, "error {missed:e}");
        let value = on(&mirrored, &reversed).expect("the reversed rule").value;
        let gap = (value - same.value).abs();
        assert!(gap <= 64.0 * f64::EPSILON * same.value.abs(), "{gap:e} apart");
    }
}
