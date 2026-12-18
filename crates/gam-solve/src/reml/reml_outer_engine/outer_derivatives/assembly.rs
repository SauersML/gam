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
//! the penalty subspace when the solution carries one. Active constraint rows that move with `θ`
//! add to `∂²F`, `v` and `β̈` ([`FaceMotion`]). Where the criterion takes the free coefficients'
//! determinant away ([`FreeCurvature`]), the same formula is read for it too, and subtracted.

use super::*;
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

/// Assemble the outer Hessian. `remainder` is a term of the criterion beside `log|H|`: its second
/// derivatives without the share of `β̈`, and its slope in `β`.
pub(crate) fn compute_outer_hessian(
    first: &OuterFirstOrder<'_>,
    remainder: Option<(&Array2<f64>, &Array1<f64>)>,
) -> Result<Array2<f64>, RemlLamlError> {
    let solution = first.solution;
    let hop = &*solution.hessian_op;
    let subspace = solution.penalty_subspace_trace.as_deref();
    let k = first.lambdas.len();
    let total = first.scores.len();
    let (incl_logdet_h, incl_logdet_s) = solution.priced_determinants();
    let penalty_logdet = solution.penalty_logdet.second.as_ref().ok_or_else(|| {
        "Outer Hessian requested but penalty second derivatives not provided".to_string()
    })?;
    let coordinate = |idx: usize| OuterCoordinate {
        a: first.cost_rates[idx],
        v: &first.mode_responses[idx],
        correction: first.corrections[idx].as_ref(),
        frozen_drift: match idx.checked_sub(k) {
            None => penalty_coord_to_operator(
                solution.penalty_coords[idx].clone(),
                first.curvature_lambdas[idx],
            ),
            Some(ext) => {
                let drift = &solution.ext_coords[ext].drift;
                hyper_coord_total_drift_result(drift, None, hop.dim()).into_operator()
            }
        },
        penalty: (idx < k).then(|| {
            penalty_root_drift(&solution.penalty_coords[idx], first.curvature_lambdas[idx])
        }),
        ext: idx.checked_sub(k),
    };
    let coords: Vec<OuterCoordinate<'_>> = (0..total).map(coordinate).collect();

    let indices: Vec<(usize, usize)> = (0..total * (total + 1) / 2)
        .map(|index| upper_triangle_pair_from_index(index, total))
        .collect();
    // Where `G = F·Fᵀ` is known, every trace is read through `F` and shares its products with the
    // design.
    let subspace_factor = subspace
        .map(|kernel| (penalty_subspace_trace_factor(kernel), ProjectedFactorCache::default()));
    let spectral = hop.as_exact_dense_spectral().filter(|_| subspace.is_none());
    let factor = match &subspace_factor {
        Some((factor, cache)) => Some((factor, cache)),
        None => hop.trace_factor(),
    };
    let free = solution.free_curvature.as_deref();
    let trace = |drift: &DriftDerivResult| {
        let whole = match factor {
            _ if !incl_logdet_h => return 0.0,
            Some((factor, cache)) => trace_drift_through_factor(drift, factor, cache),
            None => drift.trace_logdet(hop),
        };
        whole - free.map_or(0.0, |free| free.trace(drift))
    };
    let rho_pair = |i: usize, j: usize| OuterPair {
        a: if i == j { first.cost_rates[i] } else { 0.0 },
        g: (i == j).then(|| first.operator_score(i)),
        ld_s: penalty_logdet[[i, j]],
        drift_trace: 0.0,
    };
    let pairs = outer_pairs(first, &coords, &indices, rho_pair, &trace)?;

    let logdet_h = if incl_logdet_h {
        let mut cross = logdet_cross_traces(first, &coords, &indices, spectral, factor)?;
        if let Some(free) = free {
            let moved: Vec<Option<Array2<f64>>> = (0..total)
                .map(|idx| first.free_drift(idx).map(|drift| free.projected(drift)))
                .collect();
            for (cross, &(i, j)) in cross.iter_mut().zip(&indices) {
                if let (Some(left), Some(right)) = (&moved[i], &moved[j]) {
                    *cross += dense::trace_product(left, right);
                }
            }
        }
        let slope = remainder.map(|(_, slope)| slope);
        let second =
            second_response_traces(first, &coords, &indices, &pairs, factor, slope, &trace)?;
        indices
            .iter()
            .zip(&pairs)
            .zip(cross.iter().zip(&second))
            .map(|((&(i, j), pair), (cross, second))| {
                let explicit = match coords[i].penalty.filter(|_| i == j) {
                    None => pair.drift_trace,
                    Some(root) => match (spectral, &subspace_factor) {
                        (Some(ds), _) => ds.fused_logdet_hessian_diagonal_block(i, &root),
                        (None, Some((factor, _))) => {
                            coords[i].frozen_drift.trace_projected_factor(factor)
                        }
                        (None, None) => match hop.penalty_range(i, root.scale) {
                            Some(range) => range.curvature(),
                            None => {
                                let coord = &solution.penalty_coords[i];
                                penalty_logdet_trace(hop, i, coord, root.scale)
                            }
                        },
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
        let second_rate = pair.a - first.scores[i].dot(coords[j].v)
            + first.face_pair(i, j)?.map_or(0.0, |face| face.cost_rate);
        let data_fit = first.profiled.map_or(second_rate, |profile| {
            profile.data_fit_second_rate(coords[i].a, coords[j].a, second_rate)
        });
        let logdet_s = if incl_logdet_s { pair.ld_s } else { 0.0 };
        let entry = data_fit
            + 0.5 * (logdet_h - logdet_s)
            + remainder.map_or(0.0, |(pairs, _)| pairs[[i, j]]);
        if !entry.is_finite() {
            let parts = format!("data_fit={data_fit} logdet_h={logdet_h} logdet_s={logdet_s}");
            log::debug!("[OUTER non-finite] hessian[{i},{j}] {parts}");
            return Err(format!("outer Hessian entry ({i}, {j}) is not finite: {parts}").into());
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
    first: &OuterFirstOrder<'_>,
    coords: &[OuterCoordinate<'_>],
    indices: &[(usize, usize)],
    rho_pair: impl Fn(usize, usize) -> OuterPair,
    trace: &(impl Fn(&DriftDerivResult) -> f64 + Sync),
) -> Result<Vec<OuterPair>, String> {
    let solution = first.solution;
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
            first.visit_moving_drifts(i, j, |count, drift| {
                pair.drift_trace += count * trace(drift);
            })?;
            Ok(pair)
        })
        .collect()
}

/// `form(index)` for every index: the first alone, the others in parallel. The first one forms the
/// products with the design that the others read from the cache, and has the whole pool for it.
pub(super) fn first_then_parallel<T: Send>(
    count: usize,
    form: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    let mut formed: Vec<T> = (0..count.min(1)).map(&form).collect();
    formed.par_extend((1..count).into_par_iter().map(&form));
    formed
}

pub(super) fn missing_pairs(solution: &InnerSolution<'_>) -> String {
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
    first_then_parallel(pair_count, |index| {
        let (row, column) = upper_triangle_pair_from_index(index, dim);
        let form = || Ok(OuterPair::new(pair_fn(row, column)?, trace));
        if index == 0 { form() } else { gam_problem::with_nested_parallel(form) }
    })
    .into_iter()
    .collect()
}

/// `FᵀḢF` of one coordinate for `H₊⁻¹ = F·Fᵀ`: `Q_kᵀQ_k` for the rows of its penalty where the backend
/// holds them, and the rest as a matrix.
struct ProjectedDrift<'a> {
    rows: Option<PenaltyRange<'a>>,
    matrix: Option<Array2<f64>>,
}

impl ProjectedDrift<'_> {
    /// `tr(FᵀḢᵢF·FᵀḢⱼF)`. For one coordinate with itself, the square of its rows is left out.
    fn product(&self, other: &Self, same: bool) -> f64 {
        use gam_linalg::faer_ndarray::{fast_ab, fast_abt};
        let met = |rows: &Option<PenaltyRange<'_>>, matrix: &Option<Array2<f64>>| match (rows, matrix)
        {
            (Some(rows), Some(matrix)) => (fast_ab(&rows.rows(), matrix) * &rows.rows()).sum(),
            _ => 0.0,
        };
        let squares = match (&self.rows, &other.rows) {
            (Some(left), Some(right)) if !same => {
                fast_abt(&left.rows(), &right.rows()).iter().map(|value| value * value).sum()
            }
            _ => 0.0,
        };
        let matrices = match (&self.matrix, &other.matrix) {
            (Some(left), Some(right)) => dense::trace_product(left, right),
            _ => 0.0,
        };
        squares + met(&self.rows, &other.matrix) + met(&other.rows, &self.matrix) + matrices
    }
}

/// [`logdet_cross_traces`] through the factor `F` of `H₊⁻¹ = F·Fᵀ`, one projection per coordinate:
/// `−⟨FᵀḢᵢF, FᵀḢⱼF⟩`, and `2⟨Cᵢ, Cⱼ⟩` with `C = H₊⁻¹Ḣ·V⊥` for what moves between the priced directions
/// and the ones left out, `V⊥`. A coordinate is its penalty, which reaches none of those, and the
/// rest of its drift.
pub(crate) fn factor_cross_traces(
    hop: &dyn HessianFactorization,
    (factor, cache): (&Array2<f64>, &ProjectedFactorCache),
    coords: &[(Option<BlockRootDrift<'_>>, Option<&DriftDerivResult>)],
    indices: &[(usize, usize)],
) -> Vec<f64> {
    use gam_linalg::faer_ndarray::{fast_ab, fast_ata, fast_atb};
    let through = |drift: &DriftDerivResult| match drift {
        DriftDerivResult::Dense(matrix) => fast_atb(factor, &fast_ab(matrix, factor)),
        DriftDerivResult::Operator(operator) => operator.projected_matrix_cached(factor, cache),
    };
    let parts: Vec<ProjectedDrift<'_>> = coords
        .iter()
        .enumerate()
        .map(|(index, &(penalty, drift))| {
            let matrix = drift.map(through);
            let Some(root) = penalty else {
                return ProjectedDrift { rows: None, matrix };
            };
            let rows = hop.penalty_range(index, root.scale);
            if rows.is_some() {
                return ProjectedDrift { rows, matrix };
            }
            let mut squared = fast_ata(&DenseSpectralOperator::block_root_through(factor, &root));
            squared *= root.scale;
            if let Some(matrix) = matrix {
                squared += &matrix;
            }
            ProjectedDrift { rows, matrix: Some(squared) }
        })
        .collect();
    let leaks: Vec<Option<Array2<f64>>> = coords
        .iter()
        .map(|&(_, drift)| Some(hop.solve_multi(&drift?.apply_to_columns(hop.left_out()?))))
        .collect();
    indices
        .par_iter()
        .map(|&(i, j)| {
            let leak = match (&leaks[i], &leaks[j]) {
                (Some(left), Some(right)) => 2.0 * (left * right).sum(),
                _ => 0.0,
            };
            leak - parts[i].product(&parts[j], i == j)
        })
        .collect()
}

/// `Γ(Ḣᵢ, Ḣⱼ)` for every pair: the second derivative of the log-determinant along two first-order
/// drifts, `−tr(H⁻¹ḢᵢH⁻¹Ḣⱼ)` for a factored `H`.
///
/// On a spectral operator, and for a penalty the backend holds as rows of its root, the diagonal
/// leaves out `Γ(λS, λS)`. At a large `λ` it approaches `−rank(S)` and `tr(G·λS)` approaches
/// `rank(S)`, with an `O(1/λ)` sum below the rounding of either, so
/// [`DenseSpectralOperator::fused_logdet_hessian_diagonal_block`] and [`PenaltyRange::curvature`]
/// form that sum directly (#2348).
fn logdet_cross_traces(
    first: &OuterFirstOrder<'_>,
    coords: &[OuterCoordinate<'_>],
    indices: &[(usize, usize)],
    spectral: Option<&DenseSpectralOperator>,
    factor: Option<(&Array2<f64>, &ProjectedFactorCache)>,
) -> Result<Vec<f64>, String> {
    let solution = first.solution;
    let hop = &*solution.hessian_op;
    // `F` with `H⁻¹ = F·Fᵀ`, where it leaves no direction out.
    let whole = match spectral {
        Some(ds) => ds
            .logdet_hessian_kernel_factor()
            .filter(|_| ds.active_mask.iter().all(|&active| active)),
        None => factor.map(|(factor, _)| factor).filter(|_| hop.left_out().is_none()),
    };
    if let Some(ingredients) = solution.deriv_provider.scalar_glm_ingredients()
        && let Some(whole) = whole.filter(|_| solution.penalty_subspace_trace.is_none())
        && let Some(roots) = coords.iter().map(|coord| coord.penalty).collect::<Option<Vec<_>>>()
        && rows_answer_sooner(
            ingredients.x.nrows() + roots.iter().map(|root| root.root.nrows()).sum::<usize>(),
            whole.ncols(),
            roots.len(),
        )
    {
        let apart = spectral.is_some();
        return Ok(row_cross_traces(hop, whole, &ingredients, coords, &roots, apart, indices));
    }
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
            if coord.ext.is_some() {
                owners.push(index);
                parts.push(rotate(first.drift(index)));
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
    if let Some(through) = factor.filter(|_| solution.penalty_subspace_trace.is_none()) {
        let parts: Vec<_> = coords
            .iter()
            .enumerate()
            .map(|(index, coord)| match coord.penalty {
                Some(root) => (Some(root), coord.correction),
                None => (None, Some(first.drift(index))),
            })
            .collect();
        return Ok(factor_cross_traces(hop, through, &parts, indices));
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
        .map(|(index, (coord, root))| match root {
            Some(_) => DriftDerivResult::Operator(Arc::clone(&coord.frozen_drift)),
            None => first.drift(index).clone(),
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

/// Whether [`row_cross_traces`] multiplies less than one `p × p` Gram for each of `k` coordinates.
pub(crate) fn rows_answer_sooner(rows: usize, p: usize, k: usize) -> bool {
    rows * (p + 2 * k) < k * p * p
}

/// [`logdet_cross_traces`] of a GLM over its smoothing parameters, from one product of the rows.
///
/// With `H⁻¹ = F·Fᵀ` every `FᵀḢᵢF` is a Gram `Yᵀdiag(ωᵢ)Y` of the same rows `Y`: those of `XF`, under
/// `−c⊙Xvᵢ`, and those of the penalties' roots, each under its own strength. So
/// `tr(H⁻¹ḢᵢH⁻¹Ḣⱼ) = ωᵢᵀ(M∘M)ωⱼ` with `M = Y·Yᵀ`. The square of a penalty with itself is left out
/// where the caller forms it with the trace: if `apart`, and for a penalty the backend holds as rows.
fn row_cross_traces(
    hop: &dyn HessianFactorization,
    factor: &Array2<f64>,
    ingredients: &ScalarGlmIngredients<'_>,
    coords: &[OuterCoordinate<'_>],
    roots: &[BlockRootDrift<'_>],
    apart: bool,
    indices: &[(usize, usize)],
) -> Vec<f64> {
    use gam_linalg::faer_ndarray::{fast_ab, fast_abt, fast_atb};
    const CHUNK: usize = 256;
    let x = ingredients.x;
    let roots: Vec<(Array2<f64>, f64, bool)> = roots
        .iter()
        .enumerate()
        .map(|(index, root)| match hop.penalty_range(index, root.scale) {
            Some(range) => (range.rows().to_owned(), 1.0, true),
            None => {
                (DenseSpectralOperator::block_root_through(factor, root), root.scale, apart)
            }
        })
        .collect();
    let total = x.nrows() + roots.iter().map(|(root, ..)| root.nrows()).sum::<usize>();
    let mut rows = Array2::<f64>::zeros((total, factor.ncols()));
    for_each_shared_projected_row_chunk(x, factor, None, |range, xf| {
        rows.slice_mut(ndarray::s![range, ..]).assign(&xf);
    });
    let mut weights = Array2::<f64>::zeros((total, coords.len()));
    let mut left_out = Vec::with_capacity(roots.len());
    let mut start = x.nrows();
    for (index, (root, scale, own)) in roots.iter().enumerate() {
        let moved = -(ingredients.c_array * &x.matrixvectormultiply(coords[index].v));
        weights.slice_mut(ndarray::s![..x.nrows(), index]).assign(&moved);
        let range = start..start + root.nrows();
        rows.slice_mut(ndarray::s![range.clone(), ..]).assign(root);
        weights.slice_mut(ndarray::s![range.clone(), index]).fill(*scale);
        start = range.end;
        if *own {
            left_out.push(range);
        }
    }

    // `M` is symmetric: each chunk meets itself, at half weight, and the rows after it.
    let mut half = Array2::<f64>::zeros((coords.len(), coords.len()));
    for start in (0..total).step_by(CHUNK) {
        let end = (start + CHUNK).min(total);
        let here = rows.slice(ndarray::s![start..end, ..]);
        let mut met = fast_abt(&here, &rows.slice(ndarray::s![start.., ..]));
        met.mapv_inplace(|value| value * value);
        met.slice_mut(ndarray::s![.., ..end - start]).mapv_inplace(|value| 0.5 * value);
        for range in &left_out {
            let (first, last) = (range.start.max(start), range.end.min(end));
            if first < last {
                let (first, last, stop) = (first - start, last - start, range.end - start);
                met.slice_mut(ndarray::s![first..last, first..stop]).fill(0.0);
            }
        }
        let met = fast_ab(&met, &weights.slice(ndarray::s![start.., ..]));
        half += &fast_atb(&weights.slice(ndarray::s![start..end, ..]), &met);
    }
    indices.iter().map(|&(i, j)| -(half[[i, j]] + half[[j, i]])).collect()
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
            .map(|wide| (wide, drifts[wide].apply_to_columns(&inverse)))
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
    first: &OuterFirstOrder<'_>,
    coords: &[OuterCoordinate<'_>],
    indices: &[(usize, usize)],
    pairs: &[OuterPair],
    factor: Option<(&Array2<f64>, &ProjectedFactorCache)>,
    slope: Option<&Array1<f64>>,
    trace: &(impl Fn(&DriftDerivResult) -> f64 + Sync),
) -> Result<Vec<f64>, RemlLamlError> {
    let solution = first.solution;
    let deriv = &*solution.deriv_provider;
    // The adjoint below answers for `β̈ = K·rhs` alone.
    let ingredients = deriv.scalar_glm_ingredients().filter(|_| first.face.is_none());
    if slope.is_some() && ingredients.is_none() {
        return Err(
            "a criterion remainder needs a single-predictor family with fixed constraint rows"
                .to_string()
                .into(),
        );
    }
    if !deriv.has_corrections() {
        return Ok(vec![0.0; indices.len()]);
    }
    if let Some(ingredients) = ingredients {
        return glm_second_response_traces(first, coords, indices, pairs, &ingredients, slope);
    }
    let subspace = solution.penalty_subspace_trace.as_deref();
    let modes: Vec<&Array1<f64>> = coords.iter().map(|coord| coord.v).collect();
    let rhs_correction = deriv.mode_response_motion().required()?;
    // `∂ⱼH·vᵢ` for every `i` and `DᵦH[β̇ⱼ]·vᵢ` for `i ≤ j`, one matrix product per coordinate: a
    // drift that lives in the rows walks them once for all the modes it meets, not once per pair.
    let mut stacked = Array2::<f64>::zeros((modes.first().map_or(0, |v| v.len()), modes.len()));
    for (mut column, mode) in stacked.columns_mut().into_iter().zip(&modes) {
        column.assign(*mode);
    }
    let images: Vec<(Array2<f64>, Option<Array2<f64>>)> = coords
        .par_iter()
        .enumerate()
        .map(|(j, coord)| {
            let met = stacked.slice(ndarray::s![.., ..=j]).to_owned();
            let correction = coord.correction.map(|correction| correction.apply_to_columns(&met));
            (coord.frozen_drift.mul_mat(&stacked), correction)
        })
        .collect();
    let right_hand_sides: Vec<Array1<f64>> = indices
        .par_iter()
        .zip(pairs)
        .map(|(&(i, j), pair)| {
            let (frozen, correction) = &images[j];
            let mut rhs = &frozen.column(i) + &images[i].0.column(j);
            if let Some(correction) = correction {
                rhs += &correction.column(i);
            }
            if let Some(g) = &pair.g {
                rhs -= g;
            }
            if let Some(correction) = &rhs_correction {
                rhs += &correction(coords[i].ext, coords[j].ext, coords[i].v, coords[j].v)?;
            }
            Ok(rhs)
        })
        .collect::<Result<_, String>>()?;

    let responses = first.second_responses(indices, &right_hand_sides)?;
    let responses: Vec<PairResponse> = indices
        .iter()
        .zip(responses)
        .map(|(&(i, j), response)| (coords[i].v.clone(), coords[j].v.clone(), response))
        .collect();
    // A row kernel that contracts `F` itself answers every pair in one pass, without forming the
    // drifts (gam#2922, #3322).
    if let Some((factor, _)) = factor.filter(|_| solution.free_curvature.is_none())
        && let Some(traces) = deriv.second_traces(factor, &responses)?
    {
        if traces.len() != indices.len() {
            return Err(format!(
                "outer Hessian correction traces: {} for {} pairs",
                traces.len(),
                indices.len()
            )
            .into());
        }
        return Ok(traces);
    }
    let traced = |drift: &Option<DriftDerivResult>| drift.as_ref().map_or(0.0, trace);
    if subspace.is_some() && deriv.batches() {
        return Ok(deriv.second(&responses)?.iter().map(traced).collect());
    }
    first_then_parallel(responses.len(), |index| {
        let drifts = deriv.second(std::slice::from_ref(&responses[index]))?;
        Ok(drifts.first().map_or(0.0, traced))
    })
    .into_iter()
    .collect()
}

/// [`second_response_traces`] of a single-predictor GLM, without a product per pair or coordinate
/// with the design.
///
/// With `h = diag(X G Xᵀ)`, `tr(G·DᵦH[u]) = uᵀXᵀ(c⊙h)`, so one solve `z = K(Xᵀ(c⊙h) + 2·slope)`
/// answers for every `β̈ = K·r`, and `r` is needed only in its product with `z`. There
/// `DᵦH[β̇ⱼ]vᵢ = −Xᵀ(c⊙Xvⱼ⊙Xvᵢ)`, which joins the fourth derivative in one Gram of the modes' rows:
///
/// ```text
///   Σᵣ (d⊙h − c⊙Xz)ᵣ (Xvᵢ)ᵣ (Xvⱼ)ᵣ + vᵢᵀ(∂ⱼH)z + vⱼᵀ(∂ᵢH)z − gᵢⱼᵀz
/// ```
fn glm_second_response_traces(
    first: &OuterFirstOrder<'_>,
    coords: &[OuterCoordinate<'_>],
    indices: &[(usize, usize)],
    pairs: &[OuterPair],
    ingredients: &ScalarGlmIngredients<'_>,
    slope: Option<&Array1<f64>>,
) -> Result<Vec<f64>, RemlLamlError> {
    let solution = first.solution;
    let x = ingredients.x;
    let rhs_correction = solution.deriv_provider.mode_response_motion().required()?;
    let mut leverage = match solution.penalty_subspace_trace.as_deref() {
        Some(kernel) => kernel.xt_projected_kernel_x_diagonal(x),
        None => solution.hessian_op.xt_logdet_kernel_x_diagonal(x),
    };
    if let Some(free) = &solution.free_curvature {
        leverage -= &free.leverage(x);
    }
    // The trace kernel enters through the leverage. The solve follows the stationarity system and
    // its active constraints.
    let mut score = x.transpose_vector_multiply(&(ingredients.c_array * &leverage));
    if let Some(slope) = slope {
        score.scaled_add(2.0, slope);
    }
    let adjoint = solution.mode_response_operator().solve(&score);

    let mut weights = -(ingredients.c_array * &x.matrixvectormultiply(&adjoint));
    if let Some(d) = ingredients.d_array {
        weights += &(d * &leverage);
    }
    let mut rows = Array2::<f64>::zeros((x.nrows(), coords.len()));
    for (mut column, coord) in rows.columns_mut().into_iter().zip(coords) {
        column.assign(&x.matrixvectormultiply(coord.v));
    }
    let gram = gam_linalg::faer_ndarray::fast_xt_diag_x(&rows, &weights);
    let met: Vec<Array1<f64>> =
        coords.par_iter().map(|coord| coord.frozen_drift.mul_vec(&adjoint)).collect();
    indices
        .iter()
        .zip(pairs)
        .map(|(&(i, j), pair)| {
            let mut value = gram[[i, j]] + coords[i].v.dot(&met[j]) + coords[j].v.dot(&met[i]);
            if let Some(g) = &pair.g {
                value -= g.dot(&adjoint);
            }
            if let Some(correction) = &rhs_correction {
                value += correction(coords[i].ext, coords[j].ext, coords[i].v, coords[j].v)?
                    .dot(&adjoint);
            }
            Ok(value)
        })
        .collect()
}
