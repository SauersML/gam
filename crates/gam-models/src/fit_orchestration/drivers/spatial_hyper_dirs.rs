/// How a smooth with one length scale, or with one curvature, moves with it. The columns are in the
/// smooth's place in the collection, `X·T`, with nothing taken out of their rows yet: that is for
/// [`psi_designs`], which knows whether the columns to take out move too.
fn try_build_spatial_term_log_kappa_derivative(
    data: ArrayView2<'_, f64>,
    resolvedspec: &TermCollectionSpec,
    design: &TermCollectionDesign,
    term_idx: usize,
) -> Result<Option<(MovingSmooth, SpatialPsiPenalties)>, EstimationError> {
    let Some(smooth_term) = design.smooth.terms.get(term_idx) else {
        return Ok(None);
    };
    let Some(termspec) = resolvedspec.smooth_terms.get(term_idx) else {
        return Ok(None);
    };

    let derivative_bundle = match &termspec.basis {
        SmoothBasisSpec::ThinPlate { .. } | SmoothBasisSpec::Sphere { .. } => return Ok(None),
        // Constant-curvature smooths expose κ as one signed, design-moving
        // outer ψ-coordinate (#944 stage 3 final wiring). Unlike the Matérn
        // and Duchon kernels — whose ψ-coordinate is `log κ = −log ℓ` — the
        // constant-curvature ψ-coordinate is the **raw curvature κ itself**, so
        // κ = 0 stays an interior point of the `S^d ← ℝ^d → H^d` family. The
        // bundle therefore carries `∂·/∂κ` / `∂²·/∂κ²` directly, and the chart
        // coordinates are consumed verbatim (no input standardization — the
        // gauge `1 + κ‖x‖²` defines what κ means; see the basis builder).
        SmoothBasisSpec::ConstantCurvature { feature_cols, spec } => {
            let x = select_columns(data, feature_cols).map_err(EstimationError::from)?;
            build_constant_curvature_basis_kappa_derivatives(x.view(), spec)
                .map_err(EstimationError::from)?
        }
        SmoothBasisSpec::Matern {
            feature_cols,
            spec,
            input_scale,
        } => {
            let mut x = select_columns(data, feature_cols).map_err(EstimationError::from)?;
            let mut spec_local = spec.clone();
            if let Some(scale) = input_scale {
                scale.standardize(&mut x);
                let length_scale = spec.length_scale.resolved().ok_or_else(|| {
                    EstimationError::InvalidInput(
                        "Matérn Auto length_scale reached derivative construction unresolved"
                            .to_string(),
                    )
                })?;
                spec_local.length_scale.set_resolved(
                    scale
                        .to_standardized_units(gam_terms::OriginalUnits::new(length_scale))
                        .standardized_value(),
                );
            }
            // The jet is built in the FITTED coefficient chart. The incremental
            // realizer hands this builder a spec whose identifiability the freeze
            // wrote in the TERM-LOCAL chart `z_local` (gam#2760, #3001) so that a design
            // REBUILD can apply the collection gauge's fixed `T0` itself; the
            // design the criterion is built on lives in the composition
            // `z_local · T0` the realized term's metadata records. Built on
            // `z_local`, the jet has the fitted WIDTH whenever `T0` is square
            // (the Residualize arm), so nothing declines and the ψ-gradient is
            // silently wrong: measured on the #1379 seed-3 fixture, the same θ
            // and the same cost (−138.0325036) gave ∂V/∂ψ = −2.949e4 here
            // against +0.2253 from the composed chart (central differences
            // +0.2249), and the line search walked uphill for 50 attempts. The
            // Duchon arm below already replays its chart from metadata.
            if let BasisMetadata::Matern {
                identifiability_transform: Some(transform),
                ..
            } = &smooth_term.metadata
            {
                spec_local.identifiability = MaternIdentifiability::FrozenTransform {
                    transform: transform.clone(),
                };
            }
            build_matern_basis_log_kappa_derivatives(x.view(), &spec_local)
                .map_err(EstimationError::from)?
        }
        SmoothBasisSpec::Duchon {
            feature_cols,
            spec,
            input_scale,
        } => {
            let mut x = select_columns(data, feature_cols).map_err(EstimationError::from)?;
            let mut spec_local = spec.clone();
            if let Some(scale) = input_scale {
                scale.standardize(&mut x);
                // The scale keeps its provenance (auto vs fixed); only its resolved
                // numeric value changes units.
                spec_local.length_scale = spec.length_scale.map(|mut length| {
                    if let Some(value) = length.resolved() {
                        length.set_resolved(
                            scale
                                .to_standardized_units(gam_terms::OriginalUnits::new(value))
                                .standardized_value(),
                        );
                    }
                    length
                });
            }
            let BasisMetadata::Duchon {
                centers,
                identifiability_transform,
                radial_reparam,
                ..
            } = &smooth_term.metadata
            else {
                return Ok(None);
            };
            // #1355: replay the frozen data-metric reparam into the derivative
            // spec so the ψ-derivative arms assemble in the rotated radial basis.
            if spec_local.radial_reparam.is_none() {
                spec_local.radial_reparam = radial_reparam.clone();
            }
            gam_terms::basis::build_duchon_basis_log_kappa_derivatives(
                x.view(),
                &spec_local,
                centers.view(),
                identifiability_transform.as_ref(),
            )
            .map_err(EstimationError::from)?
        }
        SmoothBasisSpec::BSpline1D { .. }
        | SmoothBasisSpec::TensorBSpline { .. }
        | SmoothBasisSpec::ByVariable { .. }
        | SmoothBasisSpec::FactorSmooth { .. }
        | SmoothBasisSpec::Pca { .. } => {
            return Ok(None);
        }
    };
    let width = smooth_term.coeff_range.len();
    let BasisPsiDerivativeBundle { first, second, implicit_operator } = derivative_bundle;
    let columns = match &implicit_operator {
        Some(operator) => operator.p_out(),
        None => first.design_derivative.ncols(),
    };
    let (first, second, x_first, x_second) = (
        first.penalties_derivative,
        second.penaltiessecond_derivative,
        first.design_derivative,
        second.designsecond_derivative,
    );
    if width == 0
        || columns != width
        || first.is_empty()
        || first.len() != second.len()
        || first.iter().chain(&second).any(|penalty| penalty.matrix.dim() != (width, width))
    {
        return Ok(None);
    }
    let Some(penalty_range) = design
        .smooth_term_penalty_range(term_idx)
        .map_err(EstimationError::InvalidInput)?
    else {
        return Ok(None);
    };
    let derivatives = match implicit_operator {
        Some(operator) => OwnPsiDerivatives::Radial(operator),
        None => {
            let matrices =
                [(PsiDerivative::First(0), x_first), (PsiDerivative::Second(0, 0), x_second)];
            let matrices = PsiDerivativeMatrices::new(data.nrows(), width, matrices)?;
            OwnPsiDerivatives::Matrices(matrices)
        }
    };
    let penalties = SpatialPsiPenalties {
        indices: (penalty_range.start..penalty_range.start + first.len()).collect(),
        columns: smooth_columns(design, term_idx),
        first,
        second,
        aniso_group: None,
        aniso_axis: 0,
        mixed: None,
    };
    Ok(Some((MovingSmooth { term: term_idx, axes: 1, derivatives }, penalties)))
}

/// The columns of a smooth in the whole design. The smooths come last.
fn smooth_columns(design: &TermCollectionDesign, term_idx: usize) -> Range<usize> {
    let first = design.design.ncols() - design.smooth.total_smooth_cols();
    let columns = &design.smooth.terms[term_idx].coeff_range;
    first + columns.start..first + columns.end
}

fn try_build_spatial_log_kappa_hyper_dirs(
    data: ArrayView2<'_, f64>,
    resolvedspec: &TermCollectionSpec,
    design: &TermCollectionDesign,
    spatial_terms: &[usize],
) -> Result<Option<Vec<DirectionalHyperParam>>, EstimationError> {
    // Each spatial term contributes one continuous scale hyperparameter
    //   psi = log(kappa) = -log(length_scale),
    // while rho = log(lambda) still indexes the smoothing parameters of the
    // three operator penalties. The joint outer vector is therefore
    //   theta = (rho_0, ..., rho_{K-1}, psi_1, ..., psi_q)
    // for q spatial terms participating in exact joint optimization.
    let Some(info_list) =
        try_build_spatial_log_kappa_derivativeinfo_list(data, resolvedspec, design, spatial_terms)?
    else {
        return Ok(None);
    };
    Ok(Some(spatial_log_kappa_hyper_dirs_frominfo_list(info_list)?))
}

fn spatial_log_kappa_hyper_dirs_frominfo_list(
    info_list: Vec<SpatialPsiDerivative>,
) -> Result<Vec<DirectionalHyperParam>, EstimationError> {
    use gam_solve::estimate::reml::HyperDesignDerivative;
    use std::collections::HashMap;

    let log_kappa_dim = info_list.len();
    let designs: Vec<PsiDesign> = info_list.iter().map(|info| info.design.clone()).collect();
    let group_ids: Vec<Option<usize>> =
        info_list.iter().map(|info| info.penalties.aniso_group).collect();
    let mut group_indices_map: HashMap<usize, Vec<usize>> = HashMap::new();
    for (idx, gid) in group_ids.iter().enumerate() {
        if let Some(g) = gid {
            group_indices_map.entry(*g).or_default().push(idx);
        }
    }

    let mut hyper_dirs = Vec::with_capacity(log_kappa_dim);
    for (i, info) in info_list.into_iter().enumerate() {
        let SpatialPsiDerivative { total_p, design, penalties } = info;
        let SpatialPsiPenalties {
            indices: penalty_indices,
            columns: global_range,
            first: s_psi_components_local,
            second: s_psi_psi_components_local,
            aniso_group: aniso_group_id,
            aniso_axis: _,
            mixed: aniso_cross_penalty_provider,
        } = penalties;
        let of_design = |derivative: PsiDerivative| {
            HyperDesignDerivative::from_operator(
                Arc::clone(&design.operator),
                derivative,
                design.axes,
                design.columns.clone(),
                total_p,
            )
        };
        let xsecond = designs
            .iter()
            .map(|other| {
                (other.group == design.group)
                    .then(|| of_design(PsiDerivative::Second(design.axis, other.axis)))
            })
            .collect();
        let s_components = penalty_indices
            .iter()
            .copied()
            .zip(s_psi_components_local.into_iter().map(|local| {
                gam_solve::estimate::reml::HyperPenaltyDerivative::from_embedded(
                    local,
                    global_range.clone(),
                    total_p,
                )
            }))
            .collect::<Vec<_>>();
        let s2_components = penalty_indices
            .iter()
            .copied()
            .zip(s_psi_psi_components_local.into_iter().map(|local| {
                gam_solve::estimate::reml::HyperPenaltyDerivative::from_embedded(
                    local,
                    global_range.clone(),
                    total_p,
                )
            }))
            .collect::<Vec<_>>();
        let mut ssecond_components = vec![None; log_kappa_dim];
        ssecond_components[i] = Some(s2_components);
        let penaltysecond_component_provider =
            if let (Some(provider), Some(gid)) = (aniso_cross_penalty_provider, aniso_group_id) {
                let group_indices = group_indices_map.get(&gid).cloned().unwrap_or_default();
                let axis_in_group =
                    group_indices
                        .iter()
                        .position(|&idx| idx == i)
                        .ok_or_else(|| {
                            EstimationError::InvalidInput(format!(
                                "missing spatial hyper axis {} in anisotropy group {}",
                                i, gid
                            ))
                        })?;
                let penalty_indices_inner = penalty_indices.clone();
                let global_range_inner = global_range.clone();
                let total_p_inner = total_p;
                let group_indices_inner = group_indices;
                Some(std::sync::Arc::new(
                    move |j: usize| -> Result<
                        Option<Vec<gam_solve::estimate::reml::PenaltyDerivativeComponent>>,
                        EstimationError,
                    > {
                        let Some(other_axis_in_group) =
                            group_indices_inner.iter().position(|&idx| idx == j)
                        else {
                            return Ok(None);
                        };
                        if other_axis_in_group == axis_in_group {
                            return Ok(None);
                        }
                        let cross_pens = provider(other_axis_in_group)?;
                        if cross_pens.is_empty() {
                            return Ok(None);
                        }
                        Ok(Some(
                        penalty_indices_inner
                            .iter()
                            .copied()
                            .zip(cross_pens.into_iter().map(|local| {
                                gam_solve::estimate::reml::HyperPenaltyDerivative::from_embedded(
                                    local,
                                    global_range_inner.clone(),
                                    total_p_inner,
                                )
                            }))
                            .map(|(penalty_index, matrix)| {
                                gam_solve::estimate::reml::PenaltyDerivativeComponent {
                                    penalty_index,
                                    matrix,
                                }
                            })
                            .collect(),
                    ))
                    },
                )
                    as std::sync::Arc<
                        dyn Fn(
                                usize,
                            ) -> Result<
                                Option<Vec<gam_solve::estimate::reml::PenaltyDerivativeComponent>>,
                                EstimationError,
                            > + Send
                            + Sync
                            + 'static,
                    >)
            } else {
                None
            };
        let mut dir = DirectionalHyperParam::new_compact(
            of_design(PsiDerivative::First(design.axis)),
            s_components,
            Some(xsecond),
            Some(ssecond_components),
        )?;
        if let Some(provider) = penaltysecond_component_provider {
            dir = dir.with_penaltysecond_component_provider(provider);
        }
        hyper_dirs.push(dir);
    }
    Ok(hyper_dirs)
}

/// Compute `dims_per_term` for a list of spatial term indices.
///
/// Returns a vector where entry i is the number of stored ψ values for
/// spatial term i: `d` for terms that enroll per-axis anisotropy in the
/// REML joint vector (`spatial_term_uses_per_axis_psi`), `1` otherwise.
pub(crate) fn spatial_dims_per_term(
    resolvedspec: &TermCollectionSpec,
    spatial_terms: &[usize],
) -> Vec<usize> {
    spatial_terms
        .iter()
        .map(|&term_idx| {
            if spatial_term_uses_per_axis_psi(resolvedspec, term_idx) {
                get_spatial_feature_dim(resolvedspec, term_idx).unwrap_or(1)
            } else {
                1
            }
        })
        .collect()
}

/// Check whether any spatial terms enroll per-axis anisotropic ψ in the joint
/// outer vector. Mirrors the hyper_dirs builder's enrollment predicate so the
/// outer θ-layout cannot drift from the inner evaluator's ψ count.
fn has_aniso_terms(resolvedspec: &TermCollectionSpec, spatial_terms: &[usize]) -> bool {
    spatial_terms
        .iter()
        .any(|&term_idx| spatial_term_uses_per_axis_psi(resolvedspec, term_idx))
}
