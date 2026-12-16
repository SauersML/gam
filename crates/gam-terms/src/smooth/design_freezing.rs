//! From a fitted design back to a specification that rebuilds it on any rows.
use super::*;

use crate::basis::{
    CenterStrategy, ConstantCurvatureIdentifiability, DuchonSpectralBasis, MaternIdentifiability,
    MeasureJetFrozenQuadrature, MeasureJetIdentifiability, OneDimensionalBoundary,
    SphericalSplineIdentifiability,
};

fn frozen_knots(periodic: Option<(f64, f64, usize)>, knots: &Array1<f64>) -> BSplineKnotSpec {
    match periodic {
        Some((start, period, num_basis)) => BSplineKnotSpec::PeriodicUniform {
            data_range: (start, start + period),
            num_basis,
            adaptive: false,
        },
        None => BSplineKnotSpec::Provided(knots.clone()),
    }
}

fn frozen_bspline_chart(chart: &Option<Array2<f64>>) -> BSplineIdentifiability {
    match chart.clone() {
        Some(transform) => BSplineIdentifiability::FrozenTransform { transform },
        None => BSplineIdentifiability::None,
    }
}

/// Without a chart the policy stays: the collection centers a thin-plate or Duchon smooth after
/// its basis is built, so the metadata has no chart although a rebuild needs the centering
/// (#2274).
fn freeze_spatial_chart(policy: &mut SpatialIdentifiability, chart: &Option<Array2<f64>>) {
    if let Some(transform) = chart.clone() {
        *policy = SpatialIdentifiability::FrozenTransform { transform };
    }
}

fn frozen_duchon_centers(
    centers: &Array2<f64>,
    spectral: &Option<DuchonSpectralBasis>,
) -> CenterStrategy {
    let knots = CenterStrategy::UserProvided(centers.clone());
    match spectral.clone() {
        Some(basis) => CenterStrategy::DuchonSpectral { knots: Box::new(knots), basis },
        None => knots,
    }
}

/// Puts what the fit chose from its data into the specification: knots, centers, scales and
/// charts. A prediction then rebuilds the fitted basis and derives nothing from its own rows
/// (#704).
fn freeze_smooth_basis_from_metadata(
    basis: &mut SmoothBasisSpec,
    metadata: &BasisMetadata,
    term_name: &str,
) -> Result<(), EstimationError> {
    match (&mut *basis, metadata) {
        (SmoothBasisSpec::ByVariable { inner, .. }, meta) => {
            freeze_smooth_basis_from_metadata(inner, meta, term_name)?;
        }
        (
            SmoothBasisSpec::BSpline1D { spec: s, .. },
            BasisMetadata::BSpline1D {
                knots,
                identifiability_transform,
                periodic,
                degree,
                ..
            },
        ) => {
            // The fit may have lowered the degree for few rows, and the knots fit that one (#340).
            s.degree = degree.unwrap_or(s.degree);
            s.knotspec = frozen_knots(*periodic, knots);
            // The chart includes the end conditions, and a build does not apply them twice. They
            // stay in the specification, where an anchored end decides about the intercept (#1265).
            s.identifiability = frozen_bspline_chart(identifiability_transform);
        }
        (
            SmoothBasisSpec::BSpline1D { spec: s, .. },
            BasisMetadata::CubicRegression1D {
                knots,
                identifiability_transform,
            },
        ) => {
            s.knotspec = BSplineKnotSpec::NaturalCubicRegression { knots: knots.clone() };
            s.identifiability = frozen_bspline_chart(identifiability_transform);
        }
        (
            SmoothBasisSpec::ThinPlate {
                spec: s,
                input_scale: scale,
                ..
            },
            BasisMetadata::ThinPlate {
                centers,
                length_scale,
                periodic,
                identifiability_transform,
                input_scale,
                radial_reparam,
            },
        ) => {
            s.center_strategy = CenterStrategy::UserProvided(centers.clone());
            // In the data's units: the next build standardizes the specification again.
            s.length_scale = length_scale.original_value();
            freeze_spatial_chart(&mut s.identifiability, identifiability_transform);
            s.radial_reparam.clone_from(radial_reparam);
            s.periodic.clone_from(periodic);
            *scale = Some(*input_scale);
        }
        // The builder makes a pure Duchon spline of a thin-plate request with fewer functions
        // than its polynomials need, and the specification follows.
        (
            SmoothBasisSpec::ThinPlate {
                feature_cols,
                spec: s,
                ..
            },
            BasisMetadata::Duchon {
                centers,
                length_scale,
                periodic,
                power,
                nullspace_order,
                identifiability_transform,
                input_scale,
                aniso_log_scales,
                radial_reparam,
                spectral_basis,
                ..
            },
        ) => {
            freeze_spatial_chart(&mut s.identifiability, identifiability_transform);
            *basis = SmoothBasisSpec::Duchon {
                feature_cols: feature_cols.clone(),
                spec: DuchonBasisSpec {
                    periodic: periodic.clone(),
                    center_strategy: frozen_duchon_centers(centers, spectral_basis),
                    // The scale of such a spline is learned, and stays learnable.
                    length_scale: length_scale
                        .map(|scale| MaternLengthScale::auto_resolved(scale.original_value())),
                    power: *power,
                    nullspace_order: *nullspace_order,
                    identifiability: s.identifiability.clone(),
                    aniso_log_scales: aniso_log_scales.clone(),
                    operator_penalties: Default::default(),
                    boundary: OneDimensionalBoundary::Open,
                    radial_reparam: radial_reparam.clone(),
                },
                input_scale: Some(*input_scale),
            };
        }
        (
            SmoothBasisSpec::Sphere { spec: s, .. },
            BasisMetadata::Sphere {
                centers,
                penalty_order,
                method,
                max_degree,
                wahba_kernel,
                constraint_transform,
            },
        ) => {
            s.center_strategy = CenterStrategy::UserProvided(centers.clone());
            s.penalty_order = *penalty_order;
            s.method = *method;
            s.max_degree = *max_degree;
            s.wahba_kernel = *wahba_kernel;
            s.identifiability = match constraint_transform.clone() {
                Some(transform) => SphericalSplineIdentifiability::FrozenTransform { transform },
                None => SphericalSplineIdentifiability::CenterSumToZero,
            };
        }
        (
            SmoothBasisSpec::Sphere { spec: s, .. },
            BasisMetadata::SphereHarmonics {
                max_degree,
                radians,
            },
        ) => {
            s.max_degree = Some(*max_degree);
            s.radians = *radians;
        }
        (
            SmoothBasisSpec::ConstantCurvature { spec: s, .. },
            BasisMetadata::ConstantCurvature {
                centers,
                kappa,
                length_scale,
                constraint_transform,
            },
        ) => {
            s.center_strategy = CenterStrategy::UserProvided(centers.clone());
            s.kappa = *kappa;
            s.length_scale = *length_scale;
            s.identifiability = match constraint_transform.clone() {
                Some(transform) => ConstantCurvatureIdentifiability::FrozenTransform { transform },
                None => ConstantCurvatureIdentifiability::CenterSumToZero,
            };
        }
        (
            SmoothBasisSpec::MeasureJet {
                spec: s,
                input_scale: scale,
                ..
            },
            BasisMetadata::MeasureJet {
                centers,
                input_scale,
                length_scale,
                eps_band,
                order_s,
                alpha,
                masses,
                support_means,
                penalty_normalization_scales,
                raw_penalty_normalization_scales,
                fused_penalty_normalization_scale,
                constraint_transform,
                sigma_coord,
            },
        ) => {
            s.center_strategy = CenterStrategy::UserProvided(centers.clone());
            s.length_scale = length_scale.standardized_value();
            s.order_s = *order_s;
            s.alpha = *alpha;
            s.num_scales = eps_band.len();
            // The penalty is an integral over the rows of the fit.
            s.frozen_quadrature = Some(MeasureJetFrozenQuadrature {
                masses: masses.clone(),
                eps_band: eps_band.clone(),
                support_means: support_means.clone(),
                penalty_normalization_scales: penalty_normalization_scales.clone(),
                raw_penalty_normalization_scales: raw_penalty_normalization_scales.clone(),
                fused_penalty_normalization_scale: *fused_penalty_normalization_scale,
                sigma_coord: *sigma_coord,
            });
            s.identifiability = match constraint_transform.clone() {
                Some(transform) => MeasureJetIdentifiability::FrozenTransform { transform },
                None => MeasureJetIdentifiability::CenterSumToZero,
            };
            *scale = Some(*input_scale);
        }
        (
            SmoothBasisSpec::Matern {
                spec: s,
                input_scale: scale,
                ..
            },
            BasisMetadata::Matern {
                centers,
                length_scale,
                periodic,
                nu,
                include_intercept,
                identifiability_transform,
                input_scale,
                aniso_log_scales,
            },
        ) => {
            s.center_strategy = CenterStrategy::UserProvided(centers.clone());
            s.length_scale.set_resolved(length_scale.original_value());
            s.nu = *nu;
            s.include_intercept = *include_intercept;
            s.identifiability = match identifiability_transform.clone() {
                Some(transform) => MaternIdentifiability::FrozenTransform { transform },
                None => MaternIdentifiability::None,
            };
            s.aniso_log_scales.clone_from(aniso_log_scales);
            s.periodic.clone_from(periodic);
            *scale = Some(*input_scale);
        }
        (
            SmoothBasisSpec::Duchon {
                spec: s,
                input_scale: scale,
                ..
            },
            BasisMetadata::Duchon {
                centers,
                length_scale,
                periodic,
                power,
                nullspace_order,
                identifiability_transform,
                input_scale,
                aniso_log_scales,
                radial_reparam,
                spectral_basis,
                ..
            },
        ) => {
            s.center_strategy = frozen_duchon_centers(centers, spectral_basis);
            // A scale the caller fixed comes back exactly as given, and a learned one stays
            // learnable (#3020).
            match (s.length_scale.as_mut(), length_scale) {
                (Some(fixed), Some(realized))
                    if fixed.is_fixed() && fixed.resolved() != Some(realized.original_value()) =>
                {
                    crate::bail_invalid_estim!(
                        "Duchon freeze for '{term_name}': pinned length_scale {fixed:?} but the \
                         fitted basis realized length_scale {}",
                        realized.original_value()
                    )
                }
                (Some(learned), Some(realized)) => learned.set_resolved(realized.original_value()),
                (None, None) => {}
                (requested, realized) => crate::bail_invalid_estim!(
                    "Duchon freeze mismatch for '{term_name}': spec length_scale {requested:?} but \
                     fitted metadata length_scale {realized:?}"
                ),
            }
            s.power = *power;
            s.nullspace_order = *nullspace_order;
            freeze_spatial_chart(&mut s.identifiability, identifiability_transform);
            s.aniso_log_scales.clone_from(aniso_log_scales);
            s.periodic.clone_from(periodic);
            *scale = Some(*input_scale);
            s.radial_reparam.clone_from(radial_reparam);
        }
        (
            SmoothBasisSpec::TensorBSpline {
                feature_cols,
                spec: s,
            },
            BasisMetadata::TensorBSpline {
                feature_cols: fitted_cols,
                knots,
                degrees,
                periods,
                is_cr,
                identifiability_transform,
            },
        ) => {
            if s.marginalspecs.len() != knots.len() || s.marginalspecs.len() != degrees.len() {
                crate::bail_invalid_estim!(
                    "tensor freeze mismatch for '{}': marginalspecs={}, knots={}, degrees={}",
                    term_name,
                    s.marginalspecs.len(),
                    knots.len(),
                    degrees.len()
                );
            }
            feature_cols.clone_from(fitted_cols);
            for (i, margin) in s.marginalspecs.iter_mut().enumerate() {
                margin.degree = degrees[i];
                // The knots of a periodic margin are its control sites, from the start of the
                // period on.
                let periodic = periods[i]
                    .zip(knots[i].first().copied())
                    .map(|(period, start)| (start, period, knots[i].len()));
                margin.knotspec = if periodic.is_none() && is_cr[i] {
                    BSplineKnotSpec::NaturalCubicRegression { knots: knots[i].clone() }
                } else {
                    frozen_knots(periodic, &knots[i])
                };
            }
            // `s.periods` stays as requested. The fitted periods also name margins whose knots
            // are periodic, and in `s.periods` those would become Fourier margins.
            s.identifiability = match identifiability_transform.clone() {
                Some(transform) => TensorBSplineIdentifiability::FrozenTransform { transform },
                None => TensorBSplineIdentifiability::None,
            };
        }
        (
            SmoothBasisSpec::FactorSmooth { spec: s },
            BasisMetadata::FactorSmooth {
                knots,
                degree,
                periodic,
                group_levels,
                ..
            },
        ) => {
            s.marginal.knotspec = frozen_knots(*periodic, knots);
            s.marginal.degree = *degree;
            s.group_frozen_levels = Some(group_levels.clone());
        }
        (
            SmoothBasisSpec::Pca {
                feature_cols,
                basis_matrix,
                centered,
                center_mean,
                pca_basis_path,
                chunk_size,
            },
            BasisMetadata::Pca {
                feature_cols: fitted_cols,
                basis_matrix: fitted_basis,
                centered: fitted_centered,
                center_mean: fitted_mean,
                pca_basis_path: fitted_path,
                chunk_size: fitted_chunk_size,
            },
        ) => {
            // With the mean of the training rows, which a rebuild must not take from its own (#2627).
            feature_cols.clone_from(fitted_cols);
            basis_matrix.clone_from(fitted_basis);
            *centered = *fitted_centered;
            center_mean.clone_from(fitted_mean);
            pca_basis_path.clone_from(fitted_path);
            *chunk_size = *fitted_chunk_size;
        }
        _ => {
            crate::bail_invalid_estim!(
                "smooth metadata/spec type mismatch while freezing term '{}'",
                term_name
            );
        }
    }
    Ok(())
}

/// The specification with everything that `design` chose from its data: knots, centers, charts,
/// function masses and the levels of random effects. It passes `validate_frozen`, and a saved
/// model holds it.
pub fn freeze_term_collection_from_design(
    spec: &TermCollectionSpec,
    design: &TermCollectionDesign,
) -> Result<TermCollectionSpec, EstimationError> {
    if spec.smooth_terms.len() != design.smooth.terms.len() {
        crate::bail_invalid_estim!(
            "freeze mismatch: smooth spec count {} != design smooth term count {}",
            spec.smooth_terms.len(),
            design.smooth.terms.len()
        );
    }
    if spec.random_effect_terms.len() != design.random_effect_levels.len() {
        crate::bail_invalid_estim!(
            "freeze mismatch: random-effect spec count {} != design random-effect term count {}",
            spec.random_effect_terms.len(),
            design.random_effect_levels.len()
        );
    }

    let mut frozen = spec.clone();

    // The penalty of a linear term is scaled by the mass of its column over the rows of the fit.
    // A few new rows may well hold it constant, and would call the term zero (#1561).
    for (j, term) in frozen.linear_terms.iter_mut().enumerate() {
        if let Some(mass) = design.linear_function_masses.get(j).copied().flatten() {
            term.frozen_function_mass = Some(mass);
        }
    }

    for (term, fitted) in frozen
        .smooth_terms
        .iter_mut()
        .zip(design.smooth.terms.iter())
    {
        let chart = fitted.collection_gauge.as_ref().map(|gauge| &gauge.chart);
        // The spec of a replayed term is already frozen, and freezing it again would put `T` into
        // its basis. Its `R` is the one of this design, which a search may have moved (#3171).
        if let Some(frozen) = &mut term.frozen_parametric_residualization {
            if let Some(chart) = chart {
                frozen.clone_from(chart);
            }
            continue;
        }
        // The replay applies the term's own chart and `T` one after another, as the fit did, so
        // each is saved apart and not the composition in the metadata (#3001).
        let metadata = match &fitted.collection_gauge {
            Some(gauge) => super::term_design::with_replaced_identifiability_transform(
                &fitted.metadata,
                gauge.local_identifiability_transform.as_ref(),
            )?,
            None => fitted.metadata.clone(),
        };
        freeze_smooth_basis_from_metadata(&mut term.basis, &metadata, &term.name)?;
        term.frozen_parametric_residualization = chart.cloned();
    }

    for (idx, rt) in frozen.random_effect_terms.iter_mut().enumerate() {
        let (_, kept_levels) = &design.random_effect_levels[idx];
        rt.frozen_levels = Some(kept_levels.clone());
    }

    Ok(frozen)
}
