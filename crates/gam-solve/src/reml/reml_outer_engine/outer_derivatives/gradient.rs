//! The first-order data of the outer coordinates and the log-determinant rates of the gradient.

use super::assembly::first_then_parallel;
use super::*;
use crate::estimate::outer_eval_capture::{
    RhoGradientParts, certificate_parts_capture_enabled, record_certificate_parts,
    record_rho_gradient_parts, rho_outer_audit_enabled,
};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::OnceLock;

/// What the criterion's derivatives read of every outer coordinate `θ = (ρ, ψ)` at one inner mode,
/// each formed once. The `ρ` coordinates come first.
pub(crate) struct OuterFirstOrder<'a> {
    pub(crate) solution: &'a InnerSolution<'a>,
    pub(crate) lambdas: &'a [f64],
    /// `s·λ` ([`rho_curvature_lambda`]), the weight each penalty has in the criterion's operator.
    pub(crate) curvature_lambdas: &'a [f64],
    pub(crate) profiled: Option<&'a ProfiledGaussianScale>,
    /// `∂F/∂θ|_β`, and the multipliers' share where the mode's active rows move.
    pub(crate) cost_rates: Vec<f64>,
    /// `g = ∂∇F/∂θ|_β`.
    pub(crate) scores: Vec<Array1<f64>>,
    /// `v = −dβ̂/dθ`, which is `K g` unless the active rows move ([`FaceMotion`]).
    ///
    /// `K` inverts the inner stationarity system on the whole coefficient space (or its active
    /// face), even where the criterion prices `log|H|` on the penalty's range: an intercept lies
    /// outside that range and still moves with `θ`. A `ρ` on a bound of the search has its response
    /// like any other, because `β̂(ρ)` knows nothing of the search (#2615).
    pub(crate) mode_responses: Vec<Array1<f64>>,
    /// `D_βH[dβ̂/dθ]`, `None` where the curvature does not depend on `β`.
    pub(crate) corrections: Vec<Option<DriftDerivResult>>,
    drifts: Vec<OnceLock<DriftDerivResult>>,
    /// The mode's active rows, where a coordinate moves them.
    pub(crate) face: Option<FaceMotion<'a>>,
    pub(crate) face_pairs: OnceLock<Result<BTreeMap<(usize, usize), FacePair>, String>>,
}

/// `∂log|H|/∂θ` and `∂log|S|₊/∂θ` of one coordinate, zero for a determinant the criterion leaves
/// out. Where the two are formed as one difference, `curvature` is that difference.
#[derive(Clone, Copy)]
pub(crate) struct LogdetRates {
    pub(crate) curvature: f64,
    pub(crate) penalty: f64,
    /// What the moving mode adds to `curvature`, where it was summed by itself.
    mode_share: Option<f64>,
}

impl<'a> OuterFirstOrder<'a> {
    pub(crate) fn new(
        solution: &'a InnerSolution<'a>,
        lambdas: &'a [f64],
        curvature_lambdas: &'a [f64],
        profiled: Option<&'a ProfiledGaussianScale>,
    ) -> Result<Self, RemlLamlError> {
        let PenaltyEnergies { rho_rates: mut cost_rates, mut scores } =
            PenaltyEnergies::new(lambdas, &solution.penalty_coords, &solution.beta)?;
        let face = FaceMotion::new(solution)?;
        cost_rates.extend(solution.ext_coords.iter().enumerate().map(|(ext, coord)| {
            coord.a + face.as_ref().map_or(0.0, |face| face.cost_rate(ext))
        }));
        scores.extend(solution.ext_coords.iter().map(|coord| coord.g.clone()));
        let total = scores.len();
        let mut first = Self {
            solution,
            lambdas,
            curvature_lambdas,
            profiled,
            cost_rates,
            scores,
            mode_responses: Vec::new(),
            corrections: Vec::new(),
            drifts: (0..total).map(|_| OnceLock::new()).collect(),
            face,
            face_pairs: OnceLock::new(),
        };
        if total > 0 {
            let mode_kernel = solution.mode_response_operator();
            let mut right = Array2::<f64>::zeros((mode_kernel.dim(), total));
            for (idx, mut column) in right.columns_mut().into_iter().enumerate() {
                let mut score = first.operator_score(idx);
                if let (Some(face), Some(ext)) = (&first.face, idx.checked_sub(lambdas.len())) {
                    face.shift_score(ext, &mut score);
                }
                column.assign(&score);
            }
            let responses = mode_kernel.solve_multi(&right);
            first.mode_responses =
                responses.columns().into_iter().map(|column| column.to_owned()).collect();
            if let Some(face) = &first.face {
                let ext_responses = first.mode_responses[lambdas.len()..].iter_mut();
                for (ext, response) in ext_responses.enumerate() {
                    if let Some(normal) = face.normal(ext) {
                        *response -= normal;
                    }
                }
            }
            first.corrections = drift_corrections(solution, &first.mode_responses)?;
        }
        Ok(first)
    }

    /// `g` in the units of the criterion's operator.
    pub(crate) fn operator_score(&self, idx: usize) -> Array1<f64> {
        if idx < self.lambdas.len() {
            &self.scores[idx] * self.solution.rho_curvature_scale
        } else {
            self.scores[idx].clone()
        }
    }

    /// The scores whose image under `K` is the mode's motion along its face.
    pub(crate) fn face_scores(&self) -> Cow<'_, [Array1<f64>]> {
        let Some(face) = &self.face else { return Cow::Borrowed(&self.scores) };
        let mut scores = self.scores.clone();
        for (ext, score) in scores[self.lambdas.len()..].iter_mut().enumerate() {
            face.shift_score(ext, score);
        }
        Cow::Owned(scores)
    }

    /// Passes `D_β(∂ᵢM)[β̇ⱼ]` and `D_β(∂ⱼM)[β̇ᵢ]` to `visit`, each with how often it counts. They
    /// are one on the diagonal, and each costs the family a pass over the rows.
    pub(crate) fn visit_moving_drifts(
        &self,
        i: usize,
        j: usize,
        mut visit: impl FnMut(f64, &DriftDerivResult),
    ) -> Result<(), String> {
        let Some(drift_fn) = self.solution.fixed_drift_deriv.as_ref() else { return Ok(()) };
        let both = [(i, j), (j, i)];
        let orders = if i == j { &both[..1] } else { &both[..] };
        for &(moved, along) in orders {
            if let Some(ext) = moved.checked_sub(self.lambdas.len())
                && self.solution.ext_coords[ext].b_depends_on_beta
                && let Some(drift) = drift_fn(ext, &-&self.mode_responses[along])?
            {
                visit(2.0 / orders.len() as f64, &drift);
            }
        }
        Ok(())
    }

    /// `Ḣ = ∂H/∂θ|_β + D_βH[dβ̂/dθ]`. The first call forms it on the rayon pool, so a parallel loop
    /// may only read a drift that no other of its tasks can be forming.
    pub(crate) fn drift(&self, idx: usize) -> &DriftDerivResult {
        self.drifts[idx].get_or_init(|| {
            let correction = self.corrections[idx].as_ref();
            match idx.checked_sub(self.lambdas.len()) {
                None => penalty_total_drift_result(
                    &self.solution.penalty_coords[idx],
                    self.curvature_lambdas[idx],
                    correction,
                ),
                Some(ext) => hyper_coord_total_drift_result(
                    &self.solution.ext_coords[ext].drift,
                    correction,
                    self.solution.hessian_op.dim(),
                ),
            }
        })
    }

    /// What moves the curvature of the free coefficients along `θ`. For a strength that is the mode
    /// alone, because its penalty does not reach them.
    pub(crate) fn free_drift(&self, idx: usize) -> Option<&DriftDerivResult> {
        if idx < self.lambdas.len() {
            self.corrections[idx].as_ref()
        } else {
            Some(self.drift(idx))
        }
    }

    /// `∂/∂θ` of the determinant the criterion takes away from `log|H|` ([`FreeCurvature`]).
    fn free_logdet_rate(&self, idx: usize) -> f64 {
        let Some(free) = &self.solution.free_curvature else { return 0.0 };
        self.free_drift(idx).map_or(0.0, |drift| free.trace(drift))
    }

    /// The gradient's share from the penalized fit, everything beside the log-determinants.
    pub(crate) fn data_fit_rate(&self, idx: usize) -> f64 {
        let rate = self.cost_rates[idx];
        self.profiled.map_or(rate, |scale| scale.data_fit_rate(rate))
    }

    /// The mode responses of the `ψ` coordinates, one per column.
    pub(crate) fn ext_mode_response_columns(&self) -> Option<Array2<f64>> {
        let responses = &self.mode_responses[self.lambdas.len()..];
        let mut columns = Array2::<f64>::zeros((self.solution.hessian_op.dim(), responses.len()));
        for (mut column, response) in columns.columns_mut().into_iter().zip(responses) {
            column.assign(response);
        }
        (!responses.is_empty()).then_some(columns)
    }

    /// The log-determinants' share of the gradient, for every coordinate.
    pub(crate) fn logdet_rates(&self) -> Vec<LogdetRates> {
        let solution = self.solution;
        let (incl_logdet_h, incl_logdet_s) = solution.priced_determinants();
        let hop = &*solution.hessian_op;
        let k = self.lambdas.len();
        let total = self.scores.len();
        let penalty_rate = |idx: usize| match idx.checked_sub(k) {
            _ if !incl_logdet_s => 0.0,
            None => solution.penalty_logdet.first[idx],
            Some(ext) => solution.ext_coords[ext].ld_s,
        };
        if !incl_logdet_h {
            let rate = |idx| LogdetRates {
                curvature: 0.0,
                penalty: penalty_rate(idx),
                mode_share: Some(0.0),
            };
            return (0..total).map(rate).collect();
        }
        if let Some(kernel) = solution.penalty_subspace_trace.as_deref() {
            let drifts = (0..total).map(|idx| self.drift(idx));
            return penalty_subspace_trace_drifts_batched(kernel, drifts)
                .into_iter()
                .enumerate()
                .map(|(idx, curvature)| LogdetRates {
                    curvature: curvature - self.free_logdet_rate(idx),
                    penalty: penalty_rate(idx),
                    mode_share: None,
                })
                .collect();
        }
        let fused = match hop.as_exact_dense_spectral().filter(|_| incl_logdet_s) {
            Some(spectral) => self.fused_logdet_rates(spectral),
            None => vec![None; k],
        };
        let rate = |idx: usize| {
            if idx >= k {
                return LogdetRates {
                    curvature: self.drift(idx).trace_logdet(hop) - self.free_logdet_rate(idx),
                    penalty: penalty_rate(idx),
                    mode_share: None,
                };
            }
            let mode = self.corrections[idx].as_ref().map_or(0.0, |drift| drift.trace_logdet(hop))
                - self.free_logdet_rate(idx);
            let (frozen, penalty) = fused[idx].map_or_else(
                || {
                    let (coord, lambda) =
                        (&solution.penalty_coords[idx], self.curvature_lambdas[idx]);
                    (penalty_logdet_trace(hop, idx, coord, lambda), penalty_rate(idx))
                },
                |difference| (difference, 0.0),
            );
            LogdetRates { curvature: frozen + mode, penalty, mode_share: Some(mode) }
        };
        let mut rates = first_then_parallel(k, &rate);
        // A coordinate beyond the penalties is a pass over the rows, parallel inside.
        rates.extend((k..total).map(&rate));
        rates
    }

    /// `tr(G·λS) − ∂log|S_λ|₊/∂ρ` of every penalty, summed eigenpair by eigenpair (#2331).
    ///
    /// Where a penalty dominates `H`, both numbers are near its rank and their difference is of
    /// order `1/λ`, so subtracting the finished sums leaves rounding. The penalty's side is
    /// `λ·tr(S_λ⁺S)`: the integer `rank(S)` when no other penalty shares a coefficient with it, a
    /// fraction read through a whitening of the overlapping group otherwise. Either is `None` unless
    /// it reproduces the rate the criterion's own `log|S_λ|₊` has, since the gradient would
    /// otherwise belong to another determinant than the value.
    ///
    /// A masked null space of `H` needs no care (#2354): the shares of `∂log|S_λ|₊` are summed over
    /// the whole eigenbasis, and a masked pair only adds its own share.
    fn fused_logdet_rates(&self, spectral: &DenseSpectralOperator) -> Vec<Option<f64>> {
        let coords = &self.solution.penalty_coords;
        let p = spectral.dim();
        let supports: Vec<Vec<bool>> =
            coords.iter().map(|coord| penalty_column_support(coord, p)).collect();
        let mut rates = vec![None; coords.len()];
        let mut visited = vec![false; coords.len()];
        for idx in 0..coords.len() {
            if visited[idx] {
                continue;
            }
            let group = overlapping_group(&supports, idx);
            let whitening = (group.len() > 1)
                .then(|| overlapping_penalty_whitening(coords, self.curvature_lambdas, &group));
            for &member in &group {
                visited[member] = true;
                let criterion_rate = self.solution.penalty_logdet.first[member];
                let drift = penalty_root_drift(&coords[member], self.curvature_lambdas[member]);
                let (difference, own_rate) = match &whitening {
                    None => (
                        spectral.fused_logdet_gradient_minus_rank(member, &drift),
                        coords[member].rank() as f64,
                    ),
                    Some(Some((whitening, start))) => spectral
                        .fused_logdet_gradient_weighted_block(member, &drift, whitening, *start),
                    Some(None) => continue,
                };
                // The difference is off by `own_rate − criterion_rate`, and the finished sums
                // subtracted are off by their rounding only. So it counts where the two rates agree
                // to the rounding of their `p²` products, however ill-conditioned `S_λ` is.
                let band = gam_linalg::roundoff::accumulation_band(
                    p * p,
                    own_rate.abs() + criterion_rate.abs(),
                );
                if (own_rate - criterion_rate).abs() <= band {
                    rates[member] = Some(difference);
                }
            }
        }
        rates
    }

    /// Publish the `ρ` gradient term by term to an armed audit (#2454) or certificate (#2954).
    /// `gradient` already holds the corrections for the inner residual and `remainder`, the
    /// criterion's Firth part, which counts to the penalized fit as it does in the value.
    pub(crate) fn record_rho_parts(
        &self,
        logdet_rates: &[LogdetRates],
        gradient: &Array1<f64>,
        remainder: Option<&Array1<f64>>,
    ) {
        let audit = rho_outer_audit_enabled();
        if !audit && !certificate_parts_capture_enabled() {
            return;
        }
        let (incl_logdet_h, incl_logdet_s) = self.solution.priced_determinants();
        let split = audit && incl_logdet_h;
        let parts: Vec<RhoGradientParts> = self
            .solution
            .penalty_coords
            .iter()
            .enumerate()
            .map(|(index, coord)| {
                let half_trace = |drift: Option<&DriftDerivResult>| {
                    drift.map_or(0.0, |drift| 0.5 * criterion_logdet_trace(self.solution, drift))
                };
                let lambda = self.curvature_lambdas[index];
                let frozen = split.then(|| penalty_total_drift_result(coord, lambda, None));
                let rates = &logdet_rates[index];
                RhoGradientParts {
                    index,
                    lambda: self.lambdas[index],
                    block_quadratic: coord.quadratic(&self.solution.beta, 1.0),
                    rank: coord.rank(),
                    penalty_share: incl_logdet_s
                        .then(|| self.solution.penalty_logdet.first[index]),
                    dim: coord.dim(),
                    fixed_beta: self.data_fit_rate(index)
                        + remainder.map_or(0.0, |remainder| remainder[index]),
                    logdet_h: 0.5 * rates.curvature,
                    frozen_logdet_h: half_trace(frozen.as_ref()),
                    mode_response_logdet_h: rates.mode_share.map_or_else(
                        || half_trace(self.corrections[index].as_ref()),
                        |share| 0.5 * share,
                    ),
                    logdet_s: -0.5 * rates.penalty,
                    total: gradient[index],
                }
            })
            .collect();
        record_certificate_parts(&parts);
        record_rho_gradient_parts(parts);
    }
}

/// `D_βH[dβ̂/dθ]` of every coordinate.
fn drift_corrections(
    solution: &InnerSolution<'_>,
    mode_responses: &[Array1<f64>],
) -> Result<Vec<Option<DriftDerivResult>>, String> {
    let deriv = &*solution.deriv_provider;
    let total = mode_responses.len();
    if !deriv.has_corrections() {
        return Ok(vec![None; total]);
    }
    let (n, p) = (solution.n_observations, solution.hessian_op.dim());
    let corrections = if deriv.has_batched_hessian_derivative_corrections() {
        // One pass over the rows serves every direction and fills the pool by itself.
        deriv.hessian_derivative_corrections_result(mode_responses)?
    } else if n.saturating_mul(p).saturating_mul(total) <= 64_000_000 {
        mode_responses
            .par_iter()
            .map(|response| deriv.hessian_derivative_correction_result(response))
            .collect::<Result<Vec<_>, String>>()?
    } else {
        // Each correction is then a crossproduct that is parallel inside.
        mode_responses
            .iter()
            .map(|response| deriv.hessian_derivative_correction_result(response))
            .collect::<Result<Vec<_>, String>>()?
    };
    if corrections.len() != total {
        return Err(format!("{} drift corrections for {total} coordinates", corrections.len()));
    }
    Ok(corrections)
}

/// `d log|H|[A] = tr(G·A)` for the determinant the criterion prices, without the share of the free
/// coefficients where it takes theirs away.
pub(crate) fn criterion_logdet_trace(
    solution: &InnerSolution<'_>,
    drift: &DriftDerivResult,
) -> f64 {
    let whole = match (solution.penalty_subspace_trace.as_deref(), drift) {
        (Some(kernel), DriftDerivResult::Dense(matrix)) => kernel.trace_projected_logdet(matrix),
        (Some(kernel), DriftDerivResult::Operator(operator)) => {
            kernel.trace_operator(operator.as_ref())
        }
        (None, drift) => drift.trace_logdet(&*solution.hessian_op),
    };
    whole - solution.free_curvature.as_ref().map_or(0.0, |free| free.trace(drift))
}

/// `tr(G·λS)` from the penalty's root, `‖√λ R·G_block‖²`. Against the squared block it carries an
/// error of `O(ε·κ(H))` on a number the rank bounds (#2644).
///
/// A backend that factored the Hessian's own root reads the trace off the penalty's rows of its
/// orthonormal factor (#2959). A weight without a real root is priced from the squared block.
pub(crate) fn penalty_logdet_trace(
    hop: &dyn HessianFactorization,
    penalty: usize,
    coord: &PenaltyCoordinate,
    lambda: f64,
) -> f64 {
    if let Some(range) = hop.penalty_range(penalty, lambda) {
        range.trace()
    } else if let Some((root, start, end)) = coord.scaled_block_root(lambda) {
        hop.trace_logdet_block_root(root.view(), start, end)
    } else {
        let (block, start, end) = coord.scaled_block_local(1.0);
        hop.trace_logdet_block_local(&block, lambda, start, end)
    }
}

/// The coefficients a penalty acts on: the columns its root has a nonzero entry in, tested without a
/// tolerance. A column that is only rounding counts, which at worst sends the penalty through the
/// whitening of a group. Without a root the penalty may act anywhere.
fn penalty_column_support(coord: &PenaltyCoordinate, dim: usize) -> Vec<bool> {
    let Some((root, start, _)) = coord.block_local_root() else {
        return vec![true; dim];
    };
    let mut support = vec![false; dim];
    for row in root.rows() {
        for (column, entry) in support[start..].iter_mut().zip(row) {
            *column |= *entry != 0.0;
        }
    }
    support
}

/// The penalties joined to `idx` by overlapping supports, itself included (#2469).
fn overlapping_group(supports: &[Vec<bool>], idx: usize) -> Vec<usize> {
    let mut reached = supports[idx].clone();
    let mut members = vec![idx];
    while let Some(next) = (0..supports.len()).find(|l| {
        !members.contains(l) && supports[*l].iter().zip(&reached).any(|(here, there)| *here && *there)
    }) {
        members.push(next);
        for (there, here) in reached.iter_mut().zip(&supports[next]) {
            *there |= *here;
        }
    }
    members
}

/// `W` with `W·Wᵀ = S_λ⁺` over the coefficients the penalties in `members` cover, with
/// the first of those coefficients. `members` must hold every penalty that overlaps one
/// of its own.
///
/// It comes from the SVD of the stacked roots `√λ_l·R_l`, as the cost's `log|S_λ|₊`
/// does, so a direction of weight `s` is resolved while `√s` clears the root's rounding
/// band. An eigendecomposition of the assembled `S_λ` loses it once `s` is inside
/// `p·ε·‖S_λ‖`, and the gradient formed from that lost a whole unit of rank with it: on
/// a Poisson fit of 10⁴ rows, with two penalties on one smooth, it read `0.4922` where
/// the criterion's slope was `-0.0078`.
pub(crate) fn overlapping_penalty_whitening(
    coords: &[PenaltyCoordinate],
    lambdas: &[f64],
    members: &[usize],
) -> Option<(Array2<f64>, usize)> {
    let roots: Vec<(Array2<f64>, usize, usize)> = members
        .iter()
        .map(|&l| coords[l].scaled_block_root(lambdas[l]))
        .collect::<Option<_>>()?;
    let first = roots.iter().map(|root| root.1).min()?;
    let last = roots.iter().map(|root| root.2).max()?;
    let row_count: usize = roots.iter().map(|root| root.0.nrows()).sum();
    let mut stacked = Array2::<f64>::zeros((row_count, last - first));
    let mut row = 0;
    for (root, start, end) in &roots {
        stacked
            .slice_mut(ndarray::s![row..row + root.nrows(), start - first..end - first])
            .assign(root);
        row += root.nrows();
    }
    let (_, sigma, right) = stacked.svd(false, true).ok()?;
    let right = right?;
    let largest = sigma.iter().copied().fold(0.0_f64, f64::max);
    let band = row_count.max(last - first) as f64 * f64::EPSILON * largest;
    let kept: Vec<usize> = (0..sigma.len()).filter(|&i| sigma[i] > band).collect();
    let whitening = Array2::from_shape_fn((last - first, kept.len()), |(col, mode)| {
        right[[kept[mode], col]] / sigma[kept[mode]]
    });
    Some((whitening, first))
}
