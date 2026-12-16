//! The interval of log smoothing strengths on which each penalized term is resolvable
//! against its own design curvature (#2812).

use super::*;

/// Generalized eigenvalues `γ_j` of the design column Gram `G = XᵀX` against the
/// penalty `S` on `range(S)`, computed structurally (unit weights).
///
/// These are the eigenvalues of the pencil `(UᵀG U, D)` where `S = U D Uᵀ` and
/// the index runs over `range(S)` (the positive eigenvalues `d_j` of `S`),
/// QUOTIENTED by `ker(S)`: with `A = UᵀGU` partitioned into null (`0`) and
/// range (`r`) blocks they are the eigenvalues of the symmetric matrix
///
/// ```text
/// B = D_r^{-1/2} (A_rr − A_r0 A₀₀⁺ A₀r) D_r^{-1/2},
/// ```
///
/// with `D_r = diag(d_j)` over the range and `U` the penalty eigenvectors.
/// The Schur complement is essential whenever `G` couples the penalized range
/// to `ker(S)`: null directions are fitted unpenalized at every λ and absorb
/// the shared curvature, so `A_rr` alone overstates the λ-resistant df. With
/// these `γ_j` the structural effective df obeys the EXACT trace identity
///
/// ```text
/// rank(A₀₀) + Σ_j γ_j/(γ_j + λ) = tr{ G (G + λ S)⁻¹ }   for all λ > 0,
/// ```
///
/// whose λ-dependent part is the returned spectrum.
///
/// This is NOT a per-direction Rayleigh quotient `(u_jᵀ G u_j)/d_j`: that would
/// keep only the diagonal of `B` and is correct only when `G` and `S` commute
/// (are simultaneously diagonalizable). Smooth Gram/penalty pairs generally do
/// not commute, so the off-diagonal coupling of `B` must be retained — it is
/// what makes the eigenvalue sum match the trace identity above.
///
/// Returns `None` (caller falls back to the uniform ρ bound) whenever the
/// geometry cannot be materialized safely as a `p×p` block-local pair — Kronecker
/// penalties are expanded, but `Blockwise`/total-dim penalties whose dense form
/// is not `p×p` are skipped rather than risk a mis-projected curvature that could
/// bias the REML selection.
pub(crate) fn design_penalty_range_gammas(
    design: &DesignMatrix,
    penalty: &PenaltyMatrix,
) -> Option<Vec<f64>> {
    let p = design.ncols();
    if p == 0 {
        return None;
    }
    let s_dense = penalty.to_dense();
    if s_dense.nrows() != p || s_dense.ncols() != p {
        // Blockwise/total-dim layout or shape mismatch: not safely projectable
        // here. Fall back to the uniform bound.
        return None;
    }
    let x = design.to_dense();
    if x.ncols() != p {
        return None;
    }
    let gram = x.t().dot(&x);
    penalty_range_gammas_from_gram(&gram, &s_dense)
}

pub use gam_solve::estimate::rho_domain::{penalty_range_gammas_from_gram, resolvability_interval};

/// The ρ at which one penalized term is switched off to the gradient's resolution —
/// the upper edge of its resolvability interval — for a caller that seeds a
/// term at its null space (the constant-scale AFT time warp). `None` when the
/// term carries no data curvature against its penalty.
pub fn penalized_term_switch_off_rho(design: &DesignMatrix, penalty: &Array2<f64>) -> Option<f64> {
    let p = design.ncols();
    if p == 0 || penalty.nrows() != p || penalty.ncols() != p {
        return None;
    }
    let x = design.to_dense();
    let gram = x.t().dot(&x);
    let gammas = penalty_range_gammas_from_gram(&gram, penalty)?;
    resolvability_interval(&gammas).map(|(_, upper)| upper.min(gam_problem::LOG_STRENGTH_MAX))
}

fn include_interval(slot: &mut (f64, f64), seen: &mut bool, interval: (f64, f64)) {
    if *seen {
        slot.0 = slot.0.min(interval.0);
        slot.1 = slot.1.max(interval.1);
    } else {
        *slot = interval;
        *seen = true;
    }
}

/// Per outer coordinate, the ρ interval on which the terms it drives are
/// resolvable against their own design curvature — the λ-selection domain
/// (#2812). This replaces the hand box (`[rho_lower_bound, 12]` tightened to an
/// effective-df floor of one) whose walls the search used to hit: a search that
/// reaches an edge of THIS domain has found a term that is unpenalized, or one
/// that has collapsed to its penalty null space (`edf → nullspace_dim`), to
/// the gradient's resolution. That is a result, not a wall, and the certificate reads
/// it as one.
///
/// Each physical penalty contributes its own [`resolvability_interval`]. A
/// shared coordinate must remain free while ANY of its terms is resolvable,
/// so its domain spans their union. Joint penalties (one carrier
/// shared across blocks, #2579) are read off the stacked block Gram, and a
/// group of joint penalties sharing an outer coordinate spans the union
/// of its members' intervals. A coordinate no projectable geometry reaches
/// keeps the precision box `[ln ε, ln(1/ε)]` around unit strength. Everything
/// is intersected with the representable log-strength range, and a
/// family-declared floor (`options.rho_lower_bound`: the multinomial's derived
/// minimum strength) raises the lower edge; the engine adds no number of its
/// own.
pub(crate) fn resolvability_rho_domain(
    specs: &[ParameterBlockSpec],
    layout: &PenaltyLabelLayout,
    n_rho: usize,
    family_floor: Option<f64>,
) -> Result<(Array1<f64>, Array1<f64>), CustomFamilyError> {
    resolvability_rho_domain_and_limit_faces(specs, layout, n_rho, family_floor)
        .map(|domain| (domain.lower, domain.upper))
}

/// [`resolvability_rho_domain`] with the kind of each face (#2954), by the rule
/// `gam_solve::estimate::rho_domain` applies to a standard REML design: an edge
/// is its terms' limit model when it is their own resolvability edge. Past the
/// upper edge every term on the coordinate sits at its penalty null-space fit;
/// below the lower edge every term sits at its unpenalized fit, which is a limit
/// only where each term's data identify it
/// (`rho_domain::unpenalized_fit_is_identified`). The precision box of a
/// coordinate no geometry reaches, an edge the representable log-strength range
/// cut, and a family floor are literals, not limits.
pub(crate) struct ResolvabilityRhoDomain {
    pub(crate) lower: Array1<f64>,
    pub(crate) upper: Array1<f64>,
    pub(crate) lower_is_limit: Vec<bool>,
    pub(crate) upper_is_limit: Vec<bool>,
}

pub(crate) fn resolvability_rho_domain_and_limit_faces(
    specs: &[ParameterBlockSpec],
    layout: &PenaltyLabelLayout,
    n_rho: usize,
    family_floor: Option<f64>,
) -> Result<ResolvabilityRhoDomain, CustomFamilyError> {
    use gam_solve::estimate::rho_domain::unpenalized_fit_is_identified;
    let precision_box = gam_solve::estimate::rho_domain::precision_box();
    let mut intervals: Vec<(f64, f64)> = vec![precision_box; n_rho];
    let mut seen = vec![false; n_rho];
    let mut identified = vec![true; n_rho];
    let mut physical = 0usize;
    for spec in specs {
        if spec.penalties.is_empty() {
            continue;
        }
        let p = spec.design.ncols();
        let mut aggregate = Array2::<f64>::zeros((p, p));
        for penalty in &spec.penalties {
            let dense = penalty.to_dense();
            if dense.dim() == aggregate.dim() {
                aggregate += &dense;
            }
        }
        let x = spec.design.to_dense();
        let gram = x.t().dot(&x);
        for penalty in &spec.penalties {
            let outer = layout.physical_to_outer.get(physical).copied().flatten();
            physical += 1;
            let Some(outer) = outer else {
                continue; // fixed penalty: not an outer coordinate.
            };
            if outer >= n_rho {
                continue;
            }
            let gammas = if spec.penalties.len() == 1 {
                design_penalty_range_gammas(&spec.design, penalty)
            } else {
                gam_solve::estimate::rho_domain::penalty_range_gammas_with_shared_nullspace(
                    &gram, &penalty.to_dense(), &aggregate,
                )
            };
            let Some((gammas, interval)) = gammas.and_then(|gammas| {
                resolvability_interval(&gammas).map(|interval| (gammas, interval))
            }) else {
                continue; // un-projectable geometry: the precision box stands.
            };
            include_interval(&mut intervals[outer], &mut seen[outer], interval);
            identified[outer] &= unpenalized_fit_is_identified(&gammas, p);
        }
    }
    if !layout.joint_specs.is_empty()
        && let Some(joint_gram) = stacked_block_design_gram(specs)
    {
        let mut aggregate = Array2::<f64>::zeros(joint_gram.dim());
        for joint in layout.joint_specs.iter() {
            aggregate += &joint.matrix;
        }
        let mut offset = 0;
        for spec in specs {
            let p = spec.design.ncols();
            for penalty in &spec.penalties {
                let dense = penalty.to_dense();
                if dense.dim() == (p, p) {
                    let mut block = aggregate.slice_mut(ndarray::s![offset..offset+p, offset..offset+p]);
                    block += &dense;
                }
            }
            offset += p;
        }
        let columns = joint_gram.nrows();
        let mut group_intervals: Vec<(usize, (f64, f64), bool)> = Vec::new();
        for (joint_idx, joint) in layout.joint_specs.iter().enumerate() {
            let Some((gammas, interval)) =
                gam_solve::estimate::rho_domain::penalty_range_gammas_with_shared_nullspace(
                    &joint_gram,
                    &joint.matrix,
                    &aggregate,
                )
                .and_then(|gammas| {
                    resolvability_interval(&gammas).map(|interval| (gammas, interval))
                })
            else {
                continue;
            };
            let joint_identified = unpenalized_fit_is_identified(&gammas, columns);
            match joint.group {
                Some(group) => match group_intervals.iter_mut().find(|(g, _, _)| *g == group) {
                    Some((_, current, group_identified)) => {
                        current.0 = current.0.min(interval.0);
                        current.1 = current.1.max(interval.1);
                        *group_identified &= joint_identified;
                    }
                    None => group_intervals.push((group, interval, joint_identified)),
                },
                None => {
                    if let Some(&outer) = layout.joint_to_outer.get(joint_idx)
                        && outer < n_rho
                    {
                        include_interval(&mut intervals[outer], &mut seen[outer], interval);
                        identified[outer] &= joint_identified;
                    }
                }
            }
        }
        for (joint_idx, joint) in layout.joint_specs.iter().enumerate() {
            let Some(group) = joint.group else { continue };
            let Some(&(_, interval, group_identified)) =
                group_intervals.iter().find(|(g, _, _)| *g == group)
            else {
                continue;
            };
            let Some(&outer) = layout.joint_to_outer.get(joint_idx) else {
                continue;
            };
            if outer < n_rho {
                include_interval(&mut intervals[outer], &mut seen[outer], interval);
                identified[outer] &= group_identified;
            }
        }
    }
    let mut lower = Array1::<f64>::zeros(n_rho);
    let mut upper = Array1::<f64>::zeros(n_rho);
    let mut lower_is_limit = vec![false; n_rho];
    let mut upper_is_limit = vec![false; n_rho];
    for (outer, interval) in intervals.iter().enumerate() {
        let mut lo = interval.0.max(gam_problem::LOG_STRENGTH_MIN);
        let hi = interval.1.min(gam_problem::LOG_STRENGTH_MAX);
        if let Some(floor) = family_floor {
            lo = lo.max(floor);
        }
        if !(lo.is_finite() && hi.is_finite() && lo <= hi) {
            return Err(CustomFamilyError::InvalidInput {
                context: "resolvability rho domain",
                reason: format!(
                    "coordinate {outer}: the family floor {family_floor:?} lies above the \
                     term's resolvability ceiling {hi} (interval {interval:?}); the \
                     admissible domain is empty"
                ),
            });
        }
        lower[outer] = lo;
        upper[outer] = hi;
        lower_is_limit[outer] = seen[outer] && identified[outer] && lo == interval.0;
        upper_is_limit[outer] = seen[outer] && hi == interval.1;
    }
    log::trace!(
        "[RHO-DOMAIN] resolvability domain per coordinate: lower={:.3?} upper={:.3?} \
         lower_is_limit={lower_is_limit:?} upper_is_limit={upper_is_limit:?}",
        lower.to_vec(),
        upper.to_vec(),
    );
    Ok(ResolvabilityRhoDomain {
        lower,
        upper,
        lower_is_limit,
        upper_is_limit,
    })
}

/// The #2812 ρ domain of per-block penalties, by the same law
/// [`fit_custom_family`] applies to its outer search, for a driver that
/// searches these blocks' ρ jointly with other hyperparameters and would
/// otherwise keep the precision box (the spatial length-scale route, #2896).
/// Joint cross-block penalties are not part of `specs`, so none are folded in.
pub fn per_block_resolvability_rho_domain(
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
) -> Result<(Array1<f64>, Array1<f64>), CustomFamilyError> {
    let penalty_counts = validate_blockspecs(specs)?;
    let label_layout = penalty_label_layout_with_joint(specs, penalty_counts, Vec::new())?;
    let n_rho = label_layout.initial_rho.len();
    resolvability_rho_domain(specs, &label_layout, n_rho, options.rho_lower_bound)
}

/// Unit-weight Gram of the STACKED block parameter vector, `blkdiag(X_bᵀ X_b)`.
///
/// A joint penalty matrix is `(total_compiled, total_compiled)`: it acts on the
/// concatenation of every block's coefficients, in block order. The design that
/// matches that vector is the block-diagonal stacking of the per-block designs,
/// so its Gram is the block diagonal of the per-block Grams — the off-diagonal
/// blocks are structurally zero, because block `b`'s design columns multiply
/// only block `b`'s coefficients.
///
/// Returns `None` when a block's design cannot be densified to its declared
/// width, so the caller keeps the uniform bound rather than bounding ρ against a
/// mis-shaped curvature.
fn stacked_block_design_gram(specs: &[ParameterBlockSpec]) -> Option<Array2<f64>> {
    let total: usize = specs.iter().map(|spec| spec.design.ncols()).sum();
    if total == 0 {
        return None;
    }
    let mut gram = Array2::<f64>::zeros((total, total));
    let mut offset = 0usize;
    for spec in specs {
        let p = spec.design.ncols();
        if p == 0 {
            continue;
        }
        let x = spec.design.to_dense();
        if x.ncols() != p {
            return None;
        }
        let block = x.t().dot(&x);
        for i in 0..p {
            for j in 0..p {
                gram[(offset + i, offset + j)] = block[(i, j)];
            }
        }
        offset += p;
    }
    Some(gram)
}
