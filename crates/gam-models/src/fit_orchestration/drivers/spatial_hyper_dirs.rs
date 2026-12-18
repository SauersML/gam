/// How the penalties of one smooth move with its own coordinates: the logarithm `ψ` of its inverse
/// length scale, the `ψ_a` of each of its axes, or its curvature `κ`. The curvature is a coordinate
/// itself, so `κ = 0` lies inside its range (#944).
pub(crate) struct MovingPenalties {
    /// Their places among those of the design.
    pub(crate) places: Range<usize>,
    /// The columns of the smooth in the design.
    pub(crate) columns: Range<usize>,
    /// The first and the second derivatives of each penalty in every coordinate.
    pub(crate) derivatives: Vec<[Vec<PenaltyPsiDerivative>; 2]>,
    /// The mixed ones in two coordinates.
    pub(crate) mixed: Option<MixedPenaltyDerivatives>,
}

/// The columns of a radial smooth in the units its kernel is built in, and `length` brought into
/// them.
fn kernel_units(
    data: ArrayView2<'_, f64>,
    feature_cols: &[usize],
    input_scale: Option<gam_terms::IsotropicScale>,
    length: Option<&mut gam_terms::basis::MaternLengthScale>,
) -> Result<Array2<f64>, EstimationError> {
    let mut x = select_columns(data, feature_cols)?;
    if let Some(scale) = input_scale {
        scale.standardize(&mut x);
        if let Some(length) = length
            && let Some(value) = length.resolved()
        {
            let value = scale.to_standardized_units(gam_terms::OriginalUnits::new(value));
            length.set_resolved(value.standardized_value());
        }
    }
    Ok(x)
}

/// How the kernel of one smooth moves, in the chart its coefficients were fitted in: the
/// derivatives of its columns before the collection takes anything out of them, and those of each
/// penalty it has in the design. `None` for a smooth that the outer search does not move, or whose
/// derivatives don't fit its columns and penalties.
fn kernel_motion(
    data: ArrayView2<'_, f64>,
    resolvedspec: &TermCollectionSpec,
    design: &TermCollectionDesign,
    term_idx: usize,
) -> Result<Option<BasisPsiDerivatives>, EstimationError> {
    let (Some(smooth), Some(term)) =
        (design.smooth.terms.get(term_idx), resolvedspec.smooth_terms.get(term_idx))
    else {
        return Ok(None);
    };
    let per_axis = spatial_term_uses_per_axis_psi(resolvedspec, term_idx);
    let mut derivatives = match &term.basis {
        // `1 + κ‖x‖²` defines what `κ` means, so the coordinates are not standardized.
        SmoothBasisSpec::ConstantCurvature { feature_cols, spec } => {
            let x = select_columns(data, feature_cols)?;
            build_constant_curvature_basis_kappa_derivatives(x.view(), spec)?
        }
        SmoothBasisSpec::Matern { feature_cols, spec, input_scale } => {
            let mut spec = spec.clone();
            let x = kernel_units(data, feature_cols, *input_scale, Some(&mut spec.length_scale))?;
            // The spec's transform is that of the smooth alone (gam#2760, #3001), so that a build
            // of the design can put it into the collection. The fitted coefficients live in the
            // composition of both, which the metadata has. Where both are equally wide, nothing
            // else notices the difference: a slope of −2.9e4 where +0.225 was right, and a line
            // search that walked uphill for 50 attempts (#1379).
            if let BasisMetadata::Matern { identifiability_transform: Some(transform), .. } =
                &smooth.metadata
            {
                spec.identifiability =
                    MaternIdentifiability::FrozenTransform { transform: transform.clone() };
            }
            build_matern_basis_log_kappa_derivatives(x.view(), &spec, per_axis)?
        }
        SmoothBasisSpec::Duchon { feature_cols, spec, input_scale } => {
            let BasisMetadata::Duchon {
                centers,
                identifiability_transform,
                radial_reparam,
                aniso_log_scales,
                ..
            } = &smooth.metadata
            else {
                return Ok(None);
            };
            let mut spec = spec.clone();
            let x = kernel_units(data, feature_cols, *input_scale, spec.length_scale.as_mut())?;
            // The radial basis is rotated as in the design (#1355), and the contrasts of the axes
            // are the centered ones it was built with.
            if spec.radial_reparam.is_none() {
                spec.radial_reparam = radial_reparam.clone();
            }
            if per_axis && let Some(contrasts) = aniso_log_scales {
                spec.aniso_log_scales = Some(contrasts.clone());
            }
            build_duchon_basis_log_kappa_derivatives(
                x.view(),
                &spec,
                centers.view(),
                identifiability_transform.as_ref(),
                per_axis,
            )?
        }
        _ => return Ok(None),
    };
    // A Matérn smooth has derivatives for the penalty of every order, also for one that the design
    // left out because it charges nothing there (#2750). The other builders leave it out as well.
    if matches!(term.basis, SmoothBasisSpec::Matern { .. }) {
        let kept: Vec<usize> =
            smooth.active_penalties.iter().map(|penalty| penalty.info.original_index).collect();
        let of_design = move |penalties: Vec<PenaltyPsiDerivative>| -> Vec<PenaltyPsiDerivative> {
            let mut penalties: Vec<_> = penalties.into_iter().map(Some).collect();
            kept.iter().filter_map(|&place| penalties.get_mut(place)?.take()).collect()
        };
        for penalties in derivatives.penalties.iter_mut().flatten() {
            *penalties = of_design(std::mem::take(penalties));
        }
        derivatives.mixed_penalties = derivatives.mixed_penalties.map(|mixed| {
            let mixed: MixedPenaltyDerivatives =
                Arc::new(move |a: usize, b: usize| mixed(a, b).map(&of_design));
            mixed
        });
    }
    let (width, kept) = (smooth.coeff_range.len(), smooth.active_penalties.len());
    let fits = width > 0
        && kept > 0
        && derivatives.design.ncols() == width
        && derivatives.penalties.iter().flatten().all(|blocks| {
            blocks.len() == kept && blocks.iter().all(|block| block.matrix.dim() == (width, width))
        });
    if !fits {
        log::debug!(
            "the derivatives of the smooth '{}' by its length scales do not fit its {width} \
             columns and {kept} penalties in the design",
            term.name
        );
    }
    Ok(fits.then_some(derivatives))
}

/// How a collection moves with the coordinates of its `spatial_terms`, smooth after smooth: the
/// design with each coordinate, and the penalties of each smooth. `None` if one of the smooths has
/// no derivatives: the search then has more coordinates than the criterion has slopes.
pub(crate) fn collection_motion(
    data: ArrayView2<'_, f64>,
    resolvedspec: &TermCollectionSpec,
    design: &TermCollectionDesign,
    spatial_terms: &[usize],
) -> Result<Option<(Vec<PsiDesign>, Vec<MovingPenalties>)>, EstimationError> {
    let first_column = design.design.ncols() - design.smooth.total_smooth_cols();
    let (mut smooths, mut penalties) = (Vec::new(), Vec::new());
    for &term in spatial_terms {
        let places =
            design.smooth_term_penalty_range(term).map_err(EstimationError::InvalidInput)?;
        let (Some(places), Some(motion)) =
            (places, kernel_motion(data, resolvedspec, design, term)?)
        else {
            return Ok(None);
        };
        let axes = motion.penalties.len();
        smooths.push(MovingSmooth { term, axes, derivatives: motion.design });
        let columns = &design.smooth.terms[term].coeff_range;
        penalties.push(MovingPenalties {
            places,
            columns: first_column + columns.start..first_column + columns.end,
            derivatives: motion.penalties,
            mixed: motion.mixed_penalties,
        });
    }
    let designs = psi_designs(&resolvedspec.smooth_terms, &design.smooth, first_column, smooths)?;
    Ok(Some((designs, penalties)))
}

/// The derivatives of a collection's design and penalties in each coordinate of `spatial_terms`:
/// the part `ψ` of the outer `θ = (ρ, ψ)`.
fn try_build_spatial_log_kappa_hyper_dirs(
    data: ArrayView2<'_, f64>,
    resolvedspec: &TermCollectionSpec,
    design: &TermCollectionDesign,
    spatial_terms: &[usize],
) -> Result<Option<Vec<DirectionalHyperParam>>, EstimationError> {
    use gam_solve::estimate::reml::{
        HyperDesignDerivative, HyperPenaltyDerivative, PenaltyDerivativeComponent,
    };
    let Some((designs, penalties)) =
        collection_motion(data, resolvedspec, design, spatial_terms)?
    else {
        return Ok(None);
    };
    let (width, coordinates) = (design.design.ncols(), designs.len());
    let mut directions = Vec::with_capacity(coordinates);
    for MovingPenalties { places, columns, derivatives, mixed } in penalties {
        let moved = move |blocks: Vec<PenaltyPsiDerivative>| {
            let embedded = blocks
                .into_iter()
                .map(|block| HyperPenaltyDerivative::from_embedded(block, columns.clone(), width));
            places.clone().zip(embedded).collect::<Vec<_>>()
        };
        let (first_axis, axes) = (directions.len(), derivatives.len());
        for (axis, [first, second]) in derivatives.into_iter().enumerate() {
            let own = &designs[first_axis + axis];
            let moved_design = |derivative: PsiDerivative| {
                HyperDesignDerivative::from_operator(
                    Arc::clone(&own.operator),
                    derivative,
                    own.axes,
                    own.columns.clone(),
                    width,
                )
            };
            let with_design = |other: &PsiDesign| {
                (other.group == own.group)
                    .then(|| moved_design(PsiDerivative::Second(own.axis, other.axis)))
            };
            let mut penalties_second = vec![None; coordinates];
            penalties_second[first_axis + axis] = Some(moved(second));
            let mut direction = DirectionalHyperParam::new_compact(
                moved_design(PsiDerivative::First(own.axis)),
                moved(first),
                Some(designs.iter().map(with_design).collect()),
                Some(penalties_second),
            )?;
            if let Some(mixed) = mixed.clone() {
                let moved = moved.clone();
                let with_another = move |place: usize| -> Result<
                    Option<Vec<PenaltyDerivativeComponent>>,
                    EstimationError,
                > {
                    let other = (0..axes).find(|other| first_axis + other == place);
                    let Some(other) = other.filter(|&other| other != axis) else {
                        return Ok(None);
                    };
                    let blocks = mixed(axis.min(other), axis.max(other))?;
                    let components = moved(blocks).into_iter().map(|(penalty_index, matrix)| {
                        PenaltyDerivativeComponent { penalty_index, matrix }
                    });
                    Ok(Some(components.collect()))
                };
                direction = direction.with_penaltysecond_component_provider(Arc::new(with_another));
            }
            directions.push(direction);
        }
    }
    Ok(Some(directions))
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
