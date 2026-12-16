//! The outer Hessian `∂²V/∂θᵢ∂θⱼ` over `θ = (ρ, ψ)`.
//!
//! Every pair is read from one formula,
//!
//! ```text
//!   ∂²V/∂θᵢ∂θⱼ = [∂²F|_β − gᵢᵀvⱼ] + ½[∂² log|H|] − ½[∂² log|S|₊]
//!   ∂² log|H|  = tr(G·Ḧᵢⱼ) + Γ(Ḣᵢ, Ḣⱼ)
//!   Ḧᵢⱼ        = ∂²H|_β + Dᵦ(∂ᵢH)[β̇ⱼ] + Dᵦ(∂ⱼH)[β̇ᵢ] + Dᵦ²H[β̇ᵢ, β̇ⱼ] + DᵦH[β̈ᵢⱼ]
//! ```
//!
//! with `vᵢ = K gᵢ = −β̇ᵢ` and `β̈ᵢⱼ = K(Ḣⱼvᵢ + (∂ᵢH)vⱼ − gᵢⱼ)`, where `K` inverts the inner
//! stationarity system and `G` is the derivative of the log-determinant the criterion prices, on
//! the penalty subspace when the solution carries one.

use super::*;
use crate::estimate::smooth_floor_dp;
use std::collections::{BTreeMap, BTreeSet};

struct OuterCoordinate<'a> {
    /// `∂F/∂θ|_β`.
    a: f64,
    v: &'a Array1<f64>,
    /// `∂H/∂θ|_β`.
    frozen_drift: Arc<dyn HyperOperator>,
    /// `DᵦH[β̇]`. It stays apart from the frozen drift: their sum gives it the rounding of a stiff
    /// penalty, which a soft mode divides by its curvature.
    correction: Option<&'a DriftDerivResult>,
    /// The frozen drift of a `ρ` coordinate.
    penalty: Option<BlockRootDrift<'a>>,
    ext: Option<usize>,
    b_depends_on_beta: bool,
}

impl OuterCoordinate<'_> {
    /// `Ḣ·v`.
    fn apply_drift(&self, v: &Array1<f64>) -> Array1<f64> {
        let mut image = self.frozen_drift.mul_vec(v);
        if let Some(correction) = self.correction {
            image += &correction.apply(v);
        }
        image
    }
}

/// The parts of one pair that need no second mode response.
struct OuterPair {
    a: f64,
    /// `gᵢⱼ`; `None` is zero.
    g: Option<Array1<f64>>,
    ld_s: f64,
    /// `tr(G·(∂²H|_β + Dᵦ(∂ᵢH)[β̇ⱼ] + Dᵦ(∂ⱼH)[β̇ᵢ]))`. Only the trace is kept: the `p × p` drifts
    /// of all pairs do not fit in memory together.
    drift_trace: f64,
}

impl OuterPair {
    fn new(pair: HyperCoordPair, trace: &impl Fn(&DriftDerivResult) -> f64) -> Self {
        let drift_trace = match pair.b_operator {
            Some(operator) => trace(&DriftDerivResult::Operator(operator)),
            None if pair.b_mat.is_empty() => 0.0,
            None => trace(&DriftDerivResult::Dense(pair.b_mat)),
        };
        Self {
            a: pair.a,
            g: Some(pair.g),
            ld_s: pair.ld_s,
            drift_trace,
        }
    }
}

/// Assemble the outer Hessian from the mode responses `vᵢ` and the drift corrections
/// `DᵦH[β̇ᵢ]` the gradient formed, both over `(ρ, ψ)`. `remainder` is a term of the criterion beside
/// `log|H|`: its second derivatives without the share of `β̈`, and its slope in `β`.
pub(crate) fn compute_outer_hessian(
    solution: &InnerSolution<'_>,
    lambdas: &[f64],
    mode_responses: &[&Array1<f64>],
    corrections: &[Option<DriftDerivResult>],
    remainder: Option<(&Array2<f64>, &Array1<f64>)>,
) -> Result<Array2<f64>, String> {
    let hop = &*solution.hessian_op;
    let subspace = solution.penalty_subspace_trace.as_deref();
    let k = lambdas.len();
    let ext_dim = solution.ext_coords.len();
    let total = k + ext_dim;
    if mode_responses.len() != total || corrections.len() != total {
        return Err(format!(
            "outer Hessian over {total} coordinates got {} mode responses and {} drift corrections",
            mode_responses.len(),
            corrections.len()
        ));
    }
    let (incl_logdet_h, incl_logdet_s) = match &solution.dispersion {
        DispersionHandling::ProfiledGaussian => (true, true),
        DispersionHandling::Fixed {
            include_logdet_h,
            include_logdet_s,
            ..
        } => (*include_logdet_h, *include_logdet_s),
    };
    let penalty_logdet = solution.penalty_logdet.second.as_ref().ok_or_else(|| {
        "Outer Hessian requested but penalty second derivatives not provided".to_string()
    })?;
    let profiled = match &solution.dispersion {
        DispersionHandling::ProfiledGaussian => {
            let deviance = -2.0 * solution.log_likelihood + solution.penalty_quadratic;
            let (floored, slope, curvature) = smooth_floor_dp(deviance, solution.dp_floor_scale);
            let dof =
                profiled_gaussian_residual_dof(solution.n_observations, solution.nullspace_dim)?;
            Some((floored / dof, dof, slope, curvature))
        }
        DispersionHandling::Fixed { .. } => None,
    };

    let curvature_lambdas: Vec<f64> = lambdas
        .iter()
        .map(|&lambda| rho_curvature_lambda(solution, lambda))
        .collect();
    let PenaltyEnergies {
        rho_rates,
        scores: penalty_scores,
    } = PenaltyEnergies::new(lambdas, &solution.penalty_coords, &solution.beta)?;

    let mut coords = Vec::with_capacity(total);
    for (idx, penalty) in solution.penalty_coords.iter().enumerate() {
        let scale = curvature_lambdas[idx];
        coords.push(OuterCoordinate {
            a: rho_rates[idx],
            v: mode_responses[idx],
            frozen_drift: penalty_coord_to_operator(penalty.clone(), scale),
            correction: corrections[idx].as_ref(),
            penalty: Some(penalty_root_drift(penalty, scale)),
            ext: None,
            b_depends_on_beta: false,
        });
    }
    for (ext, coord) in solution.ext_coords.iter().enumerate() {
        coords.push(OuterCoordinate {
            a: coord.a,
            v: mode_responses[k + ext],
            frozen_drift: hyper_coord_total_drift_result(&coord.drift, None, hop.dim())
                .into_operator(),
            correction: corrections[k + ext].as_ref(),
            penalty: None,
            ext: Some(ext),
            b_depends_on_beta: coord.b_depends_on_beta,
        });
    }

    let indices: Vec<(usize, usize)> = (0..total * (total + 1) / 2)
        .map(|index| upper_triangle_pair_from_index(index, total))
        .collect();
    // `G = F·Fᵀ` for a spectral log-determinant and for the penalty subspace alike, so every trace
    // is read through `F` and shares its products with the design.
    let subspace_factor = subspace
        .map(|kernel| (penalty_subspace_trace_factor(kernel), ProjectedFactorCache::default()));
    let spectral = hop.as_exact_dense_spectral().filter(|_| subspace.is_none());
    let factor = match (&subspace_factor, spectral) {
        (Some((factor, cache)), _) => Some((factor, cache)),
        (None, Some(ds)) => Some((ds.logdet_gradient_factor(), &ds.projected_factor_cache)),
        (None, None) => None,
    };
    let trace = |drift: &DriftDerivResult| match factor {
        _ if !incl_logdet_h => 0.0,
        Some((factor, cache)) => trace_drift_through_factor(drift, factor, cache),
        None => drift.trace_logdet(hop),
    };
    let rho_pair = |i: usize, j: usize| OuterPair {
        a: if i == j { rho_rates[i] } else { 0.0 },
        g: (i == j).then(|| &penalty_scores[i] * solution.rho_curvature_scale),
        ld_s: penalty_logdet[[i, j]],
        drift_trace: 0.0,
    };
    let pairs = outer_pairs(solution, &coords, &indices, rho_pair, &trace)?;

    let logdet_h = if incl_logdet_h {
        let cross = logdet_cross_traces(solution, &coords, &indices, spectral)?;
        let slope = remainder.map(|(_, slope)| slope);
        let second =
            second_response_traces(solution, &coords, &indices, &pairs, factor, slope, &trace)?;
        indices
            .iter()
            .zip(&pairs)
            .zip(cross.iter().zip(&second))
            .map(|((&(i, j), pair), (cross, second))| {
                let explicit = match coords[i].penalty.filter(|_| i == j) {
                    None => pair.drift_trace,
                    Some(root) => match (spectral, factor) {
                        (Some(ds), _) => ds.fused_logdet_hessian_diagonal_block(i, &root),
                        (None, Some((factor, _))) => {
                            coords[i].frozen_drift.trace_projected_factor(factor)
                        }
                        (None, None) => {
                            penalty_logdet_trace(hop, i, &solution.penalty_coords[i], root.scale)
                        }
                    },
                };
                cross + explicit + second
            })
            .collect()
    } else {
        vec![0.0; indices.len()]
    };

    let mut hessian = Array2::<f64>::zeros((total, total));
    for ((&(i, j), pair), logdet_h) in indices.iter().zip(&pairs).zip(logdet_h) {
        let score = if i < k { &penalty_scores[i] } else { &solution.ext_coords[i - k].g };
        let response = score.dot(coords[j].v);
        let data_fit = match profiled {
            Some((phi, dof, slope, curvature)) => profiled_data_fit_second_derivative(
                coords[i].a,
                coords[j].a,
                response,
                pair.a,
                phi,
                dof,
                slope,
                curvature,
            ),
            None => pair.a - response,
        };
        let logdet_s = if incl_logdet_s { pair.ld_s } else { 0.0 };
        let entry = data_fit
            + 0.5 * (logdet_h - logdet_s)
            + remainder.map_or(0.0, |(pairs, _)| pairs[[i, j]]);
        if !entry.is_finite() {
            let parts = format!("data_fit={data_fit} logdet_h={logdet_h} logdet_s={logdet_s}");
            log::debug!("[OUTER non-finite] hessian[{i},{j}] {parts}");
            return Err(format!("outer Hessian entry ({i}, {j}) is not finite: {parts}"));
        }
        hessian[[i, j]] = entry;
        hessian[[j, i]] = entry;
    }
    Ok(hessian)
}

pub(crate) fn penalty_root_drift(penalty: &PenaltyCoordinate, scale: f64) -> BlockRootDrift<'_> {
    let (root, start, end) = penalty
        .block_local_root()
        .expect("every penalty coordinate carries a root");
    BlockRootDrift {
        root: root.view(),
        start,
        end,
        scale,
    }
}

/// Every pair's fixed-β second derivatives and the drifts that move with one mode response.
fn outer_pairs(
    solution: &InnerSolution<'_>,
    coords: &[OuterCoordinate<'_>],
    indices: &[(usize, usize)],
    rho_pair: impl Fn(usize, usize) -> OuterPair,
    trace: &(impl Fn(&DriftDerivResult) -> f64 + Sync),
) -> Result<Vec<OuterPair>, String> {
    let mut psi_pairs = psi_pairs(solution, trace)?.into_iter();
    indices
        .iter()
        .map(|&(i, j)| {
            let mut pair = match (coords[i].ext, coords[j].ext) {
                (None, None) => rho_pair(i, j),
                (None, Some(ext)) => {
                    let pair_fn =
                        solution.rho_ext_pair_fn.as_ref().ok_or_else(|| missing_pairs(solution))?;
                    OuterPair::new(pair_fn(i, ext)?, trace)
                }
                // The ψ coordinates follow the ρ ones, so these pairs come in `psi_pairs`' order.
                (Some(_), _) => psi_pairs.next().ok_or_else(|| missing_pairs(solution))?,
            };
            if let Some(fixed_drift_deriv) = solution.fixed_drift_deriv.as_ref() {
                for (moving, along) in [(i, j), (j, i)] {
                    if let (Some(ext), true) = (coords[moving].ext, coords[moving].b_depends_on_beta)
                        && let Some(drift) = fixed_drift_deriv(ext, &-coords[along].v)?
                    {
                        pair.drift_trace += trace(&drift);
                    }
                }
            }
            Ok(pair)
        })
        .collect()
}

fn missing_pairs(solution: &InnerSolution<'_>) -> String {
    format!(
        "an outer Hessian over {} non-ρ coordinate(s) needs their second-order pair callbacks",
        solution.ext_coords.len()
    )
}

/// The upper-triangle ψψ pairs, row by row.
fn psi_pairs(
    solution: &InnerSolution<'_>,
    trace: &(impl Fn(&DriftDerivResult) -> f64 + Sync),
) -> Result<Vec<OuterPair>, String> {
    let dim = solution.ext_coords.len();
    let pair_count = dim * (dim + 1) / 2;
    if pair_count == 0 {
        return Ok(Vec::new());
    }
    // A family with a contracted ψψ kernel answers a whole column of pairs in one row pass (#740),
    // where the pair callback takes a pass per pair.
    if let Some(contracted) = solution.contracted_psi_second_order.as_ref() {
        let columns: Option<Vec<_>> = (0..dim)
            .map(|column| {
                let mut axis = vec![0.0; dim];
                axis[column] = 1.0;
                Ok(contracted(&axis)?.map(|column| {
                    let traces: Vec<f64> = column.hessian.iter().map(trace).collect();
                    (column.objective, column.score, column.ld_s, traces)
                }))
            })
            .collect::<Result<_, String>>()?;
        if let Some(columns) = columns {
            return Ok((0..pair_count)
                .map(|index| {
                    let (row, column) = upper_triangle_pair_from_index(index, dim);
                    let (objective, score, ld_s, traces) = &columns[column];
                    OuterPair {
                        a: objective[row],
                        g: Some(score.row(row).to_owned()),
                        ld_s: ld_s[row],
                        drift_trace: traces[row],
                    }
                })
                .collect());
        }
    }
    let pair_fn = solution.ext_coord_pair_fn.as_ref().ok_or_else(|| missing_pairs(solution))?;
    // Each pair is a full second-order row pass of the family, by far the dominant cost (gam#979).
    (0..pair_count)
        .into_par_iter()
        .map(|index| {
            let (row, column) = upper_triangle_pair_from_index(index, dim);
            gam_problem::with_nested_parallel(|| {
                Ok(OuterPair::new(pair_fn(row, column)?, trace))
            })
        })
        .collect()
}

/// `Γ(Ḣᵢ, Ḣⱼ)` for every pair: the second derivative of the log-determinant along two first-order
/// drifts, `−tr(H⁻¹ḢᵢH⁻¹Ḣⱼ)` for a factored `H`.
///
/// On a spectral operator the diagonal leaves out `Γ(λS, λS)`. At a large `λ` it approaches
/// `−rank(S)` and `tr(G·λS)` approaches `rank(S)`, with an `O(1/λ)` sum below the rounding of
/// either, so [`DenseSpectralOperator::fused_logdet_hessian_diagonal_block`] forms that sum
/// directly (#2348).
fn logdet_cross_traces(
    solution: &InnerSolution<'_>,
    coords: &[OuterCoordinate<'_>],
    indices: &[(usize, usize)],
    spectral: Option<&DenseSpectralOperator>,
) -> Result<Vec<f64>, String> {
    let hop = &*solution.hessian_op;
    let psi_drift = |ext: usize, correction: Option<&DriftDerivResult>| {
        hyper_coord_total_drift_result(&solution.ext_coords[ext].drift, correction, hop.dim())
    };
    if let Some(ds) = spectral {
        let rotate = |drift: &DriftDerivResult| {
            EigenbasisDrift::Rotated(match drift {
                DriftDerivResult::Dense(matrix) => ds.rotate_to_eigenbasis(matrix),
                DriftDerivResult::Operator(operator) => {
                    operator.projected_matrix_cached(&ds.eigenvectors, &ds.projected_factor_cache)
                }
            })
        };
        let mut owners = Vec::new();
        let mut parts = Vec::new();
        for (index, coord) in coords.iter().enumerate() {
            if let Some(root) = coord.penalty {
                owners.push(index);
                parts.push(EigenbasisDrift::Root { penalty: Some(index), root });
                if let Some(correction) = coord.correction {
                    owners.push(index);
                    parts.push(rotate(correction));
                }
            }
            if let Some(ext) = coord.ext {
                owners.push(index);
                parts.push(rotate(&psi_drift(ext, coord.correction)));
            }
        }
        let penalties: Vec<bool> =
            parts.iter().map(|part| matches!(part, EigenbasisDrift::Root { .. })).collect();
        let mut cross = Array2::<f64>::zeros((coords.len(), coords.len()));
        for ((a, b), value) in ds.trace_logdet_hessian_crosses(parts).indexed_iter() {
            if a != b || !penalties[a] {
                cross[[owners[a], owners[b]]] += value;
            }
        }
        return Ok(indices.iter().map(|&pair| cross[pair]).collect());
    }
    // Where `Ḣ` is a block-local penalty alone and the backend contracts roots, it is never formed.
    let roots: Vec<Option<BlockRootDrift<'_>>> = coords
        .iter()
        .enumerate()
        .map(|(index, coord)| {
            coord.penalty.filter(|_| {
                coord.correction.is_none()
                    && solution.penalty_coords[index].is_block_local()
                    && hop.contracts_block_root_drifts()
            })
        })
        .collect();
    let drifts: Vec<DriftDerivResult> = coords
        .iter()
        .zip(&roots)
        .enumerate()
        .map(|(index, (coord, root))| match (coord.ext, coord.penalty) {
            (None, Some(penalty)) if root.is_none() => penalty_total_drift_result(
                &solution.penalty_coords[index],
                penalty.scale,
                coord.correction,
            ),
            (Some(ext), _) => psi_drift(ext, coord.correction),
            _ => DriftDerivResult::Operator(Arc::clone(&coord.frozen_drift)),
        })
        .collect();
    if let Some(kernel) = solution.penalty_subspace_trace.as_deref() {
        // The kernel's pseudo-inverse rotates into the eigenpairs it drops, so its cross term
        // pairs the kept–dropped blocks as well (gam#2952).
        let reduced = penalty_subspace_reduce_drifts_batched(kernel, &drifts);
        let coupled = penalty_subspace_couple_dropped_drifts_batched(kernel, &drifts);
        return indices
            .par_iter()
            .map(|&(i, j)| {
                kernel.pseudo_logdet_cross(&reduced[i], &reduced[j], &coupled[i], &coupled[j])
            })
            .collect();
    }
    Ok(factored_cross_traces(hop, &roots, &drifts, indices))
}

/// `−tr(H⁻¹ḢᵢH⁻¹Ḣⱼ) = −Σᵣ⟨Ḣᵢ H⁻¹eᵣ, H⁻¹Ḣⱼ eᵣ⟩` for every pair, in one pass over blocks of unit
/// columns. A pair needs only the columns its narrower drift acts on, a coordinate is solved once
/// per column instead of once per pair, and no more than two column blocks per coordinate are
/// alive at a time.
fn factored_cross_traces(
    hop: &dyn HessianFactorization,
    roots: &[Option<BlockRootDrift<'_>>],
    drifts: &[DriftDerivResult],
    indices: &[(usize, usize)],
) -> Vec<f64> {
    let dim = hop.dim();
    let supports: Vec<std::ops::Range<usize>> = drifts
        .iter()
        .map(|drift| match drift {
            DriftDerivResult::Dense(_) => 0..dim,
            DriftDerivResult::Operator(operator) => {
                operator.block_local_data().map_or(0..dim, |(_, start, end)| start..end)
            }
        })
        .collect();
    let mut cross = vec![0.0; indices.len()];
    let mut open = Vec::with_capacity(indices.len());
    for (slot, &(i, j)) in indices.iter().enumerate() {
        if let (Some(left), Some(right)) = (roots[i], roots[j]) {
            cross[slot] = hop.trace_logdet_hessian_cross_block_roots(left, right);
        } else if supports[i].len() < supports[j].len() {
            open.push((slot, j, i));
        } else {
            open.push((slot, i, j));
        }
    }
    let width = SparseCholeskyOperator::OPERATOR_SOLVE_CHUNK;
    for start in (0..dim).step_by(width) {
        let block = start..(start + width).min(dim);
        let active: Vec<(usize, usize, usize)> = open
            .iter()
            .copied()
            .filter(|&(_, _, narrow)| {
                supports[narrow].start < block.end && block.start < supports[narrow].end
            })
            .collect();
        if active.is_empty() {
            continue;
        }
        let mut unit = Array2::<f64>::zeros((dim, block.len()));
        for (column, row) in block.clone().enumerate() {
            unit[[row, column]] = 1.0;
        }
        let inverse = hop.solve_multi(&unit);
        let images: BTreeMap<usize, Array2<f64>> = active
            .iter()
            .map(|&(_, wide, _)| wide)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|wide| {
                let image = match &drifts[wide] {
                    DriftDerivResult::Dense(matrix) => {
                        gam_linalg::faer_ndarray::fast_ab(matrix, &inverse)
                    }
                    DriftDerivResult::Operator(operator) => operator.mul_mat(&inverse),
                };
                (wide, image)
            })
            .collect();
        let solved: BTreeMap<usize, Array2<f64>> = active
            .iter()
            .map(|&(_, _, narrow)| narrow)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|narrow| {
                let columns = match &drifts[narrow] {
                    DriftDerivResult::Dense(matrix) => {
                        matrix.slice(ndarray::s![.., block.clone()]).to_owned()
                    }
                    DriftDerivResult::Operator(operator) => {
                        let mut columns = Array2::<f64>::zeros((dim, block.len()));
                        operator.mul_basis_columns_into(block.start, columns.view_mut());
                        columns
                    }
                };
                (narrow, hop.solve_multi(&columns))
            })
            .collect();
        for (slot, wide, narrow) in active {
            cross[slot] -= Zip::from(&images[&wide])
                .and(&solved[&narrow])
                .fold(0.0, |sum, &image, &solved| sum + image * solved);
        }
    }
    cross
}

/// `tr(G·(Dᵦ²H[β̇ᵢ, β̇ⱼ] + DᵦH[β̈ᵢⱼ])) + 2·slope·β̈ᵢⱼ` for every pair.
fn second_response_traces(
    solution: &InnerSolution<'_>,
    coords: &[OuterCoordinate<'_>],
    indices: &[(usize, usize)],
    pairs: &[OuterPair],
    factor: Option<(&Array2<f64>, &ProjectedFactorCache)>,
    slope: Option<&Array1<f64>>,
    trace: &(impl Fn(&DriftDerivResult) -> f64 + Sync),
) -> Result<Vec<f64>, String> {
    let deriv = &*solution.deriv_provider;
    if slope.is_some() && deriv.scalar_glm_ingredients().is_none() {
        return Err("a criterion remainder needs a single-predictor family".to_string());
    }
    if !deriv.has_corrections() {
        return Ok(vec![0.0; indices.len()]);
    }
    let subspace = solution.penalty_subspace_trace.as_deref();
    let mode_kernel = solution.mode_response_operator();
    let modes: Vec<&Array1<f64>> = coords.iter().map(|coord| coord.v).collect();
    let rhs_correction = deriv.mode_response_rhs_correction();
    let right_hand_sides: Vec<Array1<f64>> = indices
        .par_iter()
        .zip(pairs)
        .map(|(&(i, j), pair)| {
            let mut rhs = coords[j].apply_drift(coords[i].v);
            rhs += &coords[i].frozen_drift.mul_vec(coords[j].v);
            if let Some(g) = &pair.g {
                rhs -= g;
            }
            if let Some(correction) = &rhs_correction {
                rhs += &correction(coords[i].ext, coords[j].ext, coords[i].v, coords[j].v)?;
            }
            Ok(rhs)
        })
        .collect::<Result<_, String>>()?;

    // For `DᵦH[u] = Xᵀdiag(c⊙Xu)X` the trace is `uᵀXᵀ(c⊙h)` with `h = diag(X G Xᵀ)`, so one solve
    // against `Xᵀ(c⊙h)` serves every `β̈`.
    if let Some(ingredients) = deriv.scalar_glm_ingredients() {
        let leverage = match subspace {
            Some(kernel) => kernel.xt_projected_kernel_x_diagonal(ingredients.x),
            None => solution.hessian_op.xt_logdet_kernel_x_diagonal(ingredients.x),
        };
        let mut adjoint = compute_adjoint_z_c(&ingredients, mode_kernel, &leverage)?;
        if let Some(slope) = slope {
            adjoint.scaled_add(2.0, &mode_kernel.solve(slope));
        }
        let fourth = compute_fourth_derivative_trace_matrix(&ingredients, &modes, &leverage)?;
        return Ok(indices
            .iter()
            .zip(&right_hand_sides)
            .map(|(&(i, j), rhs)| rhs.dot(&adjoint) + fourth.as_ref().map_or(0.0, |q| q[[i, j]]))
            .collect());
    }

    let mut stacked = Array2::<f64>::zeros((solution.hessian_op.dim(), indices.len()));
    for (mut column, rhs) in stacked.columns_mut().into_iter().zip(&right_hand_sides) {
        column.assign(rhs);
    }
    let responses = mode_kernel.solve_multi(&stacked);
    let triples: Vec<(Array1<f64>, Array1<f64>, Array1<f64>)> = indices
        .iter()
        .zip(responses.columns())
        .map(|(&(i, j), response)| (coords[i].v.clone(), coords[j].v.clone(), response.to_owned()))
        .collect();
    // A row kernel that contracts `F` itself answers every pair in one pass, without forming the
    // drifts (gam#2922, #3322).
    if let Some((factor, _)) = factor
        && deriv.has_hessian_second_derivative_correction_traces()
        && let Some(traces) = deriv.hessian_second_derivative_correction_traces(factor, &triples)?
    {
        if traces.len() != indices.len() {
            return Err(format!(
                "outer Hessian correction traces: {} for {} pairs",
                traces.len(),
                indices.len()
            ));
        }
        return Ok(traces);
    }
    if subspace.is_some() && deriv.has_batched_hessian_second_derivative_corrections() {
        return Ok(deriv
            .hessian_second_derivative_corrections_result(&triples)?
            .iter()
            .map(|correction| correction.as_ref().map_or(0.0, trace))
            .collect());
    }
    triples
        .par_iter()
        .map(|(v_i, v_j, response)| {
            let correction = deriv.hessian_second_derivative_correction_result(v_i, v_j, response)?;
            Ok(correction.as_ref().map_or(0.0, trace))
        })
        .collect()
}

//   C[u]            = Xᵀ diag(c ⊙ Xu) X
//   h^G             = diag(X G_ε(H) Xᵀ)
//   v               = Xᵀ (c ⊙ h^G)
//   z_c             = H⁻¹ v
//   tr(G_ε C[u])    = uᵀ Xᵀ (c ⊙ h^G) = uᵀ v
pub(crate) fn compute_adjoint_z_c(
    ing: &ScalarGlmIngredients<'_>,
    mode_kernel: &dyn HessianFactorization,
    leverage: &Array1<f64>,
) -> Result<Array1<f64>, String> {
    let mut weighted = Array1::<f64>::zeros(ing.c_array.len());
    Zip::from(&mut weighted)
        .and(ing.c_array)
        .and(leverage)
        .for_each(|w, &c, &h| *w = c * h);
    // Matrix-free Xᵀ · weighted via DesignMatrix transpose-apply, so
    // operator-backed (Lazy) designs at large scale never densify.
    let v = ing.x.transpose_vector_multiply(&weighted);
    // tr(K_logdet C[u]) = u^T v with u = K_mode rhs. Thus the adjoint
    // is K_mode v. The trace kernel enters through the leverage; the solve
    // follows the stationarity Jacobian and its active-constraint geometry.
    Ok(mode_kernel.solve(&v))
}

/// Compute every fourth-derivative trace for a coordinate set in one pass.
///
/// For scalar GLM Hessian corrections,
///
/// ```text
///   Q_ij = tr(G X' diag(d * (Xv_i) * (Xv_j)) X)
///        = Σ_r d_r h^G_r (Xv_i)_r (Xv_j)_r.
/// ```
///
/// This is a weighted Gram matrix of the row-space mode matrix `XV`: `T` design
/// products and one `T×T` Gram for all pairs.
pub(crate) fn compute_fourth_derivative_trace_matrix(
    ing: &ScalarGlmIngredients<'_>,
    modes: &[&Array1<f64>],
    leverage: &Array1<f64>,
) -> Result<Option<Array2<f64>>, String> {
    let Some(d_array) = ing.d_array else {
        return Ok(None);
    };
    let n = ing.c_array.len();
    let t = modes.len();
    if t == 0 {
        return Ok(Some(Array2::zeros((0, 0))));
    }
    if d_array.len() != n || leverage.len() != n {
        return Err(RemlError::DimensionMismatch {
            reason: format!(
                "fourth-derivative trace shape mismatch: c={}, d={}, leverage={}",
                n,
                d_array.len(),
                leverage.len()
            ),
        }
        .into());
    }

    let mut x_modes = Array2::<f64>::zeros((n, t));
    for (j, mode) in modes.iter().enumerate() {
        let x_v = ing.x.matrixvectormultiply(mode);
        if x_v.len() != n {
            return Err(RemlError::DimensionMismatch {
                reason: format!(
                    "fourth-derivative trace Xv length mismatch for mode {j}: got {}, expected {n}",
                    x_v.len()
                ),
            }
            .into());
        }
        x_modes.column_mut(j).assign(&x_v);
    }

    let mut weighted = x_modes.clone();
    Zip::from(weighted.rows_mut())
        .and(d_array)
        .and(leverage)
        .for_each(|mut row, &d, &h| {
            let scale = d * h;
            row.mapv_inplace(|value| value * scale);
        });
    Ok(Some(gam_linalg::faer_ndarray::fast_atb(
        &x_modes, &weighted,
    )))
}
