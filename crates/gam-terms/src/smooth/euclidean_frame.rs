//! The coordinate frame of the Euclidean radial smooths.
//!
//! Thin-plate, Matérn, Duchon and measure-jet smooths are built on coordinates
//! divided by one positive scale taken from the data, so a fit does not depend
//! on the units of the covariates. The centers move with the coordinates; a
//! kernel range is a length and is converted by the caller.

use super::*;

/// Divide `coordinates` and the resolved centers by the scale of the frame.
///
/// A fresh build takes the scale from the data, and its centers are in the
/// original units of the covariates. A frozen term brings `stored_scale`, and
/// its centers were saved in the standardized frame, so they stay as they are
/// (#2623).
pub(super) fn standardize_euclidean_frame(
    mut coordinates: Array2<f64>,
    stored_scale: Option<crate::IsotropicScale>,
    center_strategy: &mut CenterStrategy,
) -> Result<(Array2<f64>, crate::IsotropicScale), BasisError> {
    let input_scale = match stored_scale {
        Some(scale) => scale,
        None => {
            let scale = estimate_isotropic_scale(coordinates.view())?;
            standardize_resolved_centers(center_strategy, scale);
            scale
        }
    };
    input_scale.standardize(&mut coordinates);
    Ok((coordinates, input_scale))
}

fn standardize_resolved_centers(
    strategy: &mut CenterStrategy,
    input_scale: crate::IsotropicScale,
) {
    match strategy {
        CenterStrategy::Auto(inner) => standardize_resolved_centers(inner, input_scale),
        CenterStrategy::DuchonSpectral { knots, .. } => {
            standardize_resolved_centers(knots, input_scale);
        }
        CenterStrategy::UserProvided(centers) => input_scale.standardize(centers),
        CenterStrategy::EqualMass { .. }
        | CenterStrategy::EqualMassCovarRepresentative { .. }
        | CenterStrategy::FarthestPoint { .. }
        | CenterStrategy::KMeans { .. }
        | CenterStrategy::UniformGrid { .. } => {}
    }
}

/// How every basis answers a change of units: the design, the penalties and
/// their null spaces of a smooth on `a·x` are those of the smooth on `x`.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::{
        BSplineBoundaryConditions, BasisWorkspace, DuchonNullspaceOrder,
        DuchonOperatorPenaltySpec, MaternIdentifiability, MaternNu, MeasureJetIdentifiability,
        OneDimensionalBoundary,
    };
    use ndarray::{Array1, Array2, array};

    const FACTORS: [f64; 3] = [1e-9, 1.0, 1e9];

    fn open_marginal(scale: f64) -> BSplineBasisSpec {
        BSplineBasisSpec {
            degree: 3,
            penalty_order: 2,
            knotspec: BSplineKnotSpec::Provided(
                Array1::from(vec![0.0, 0.0, 0.0, 0.0, 0.25, 0.6, 1.0, 1.0, 1.0, 1.0]) * scale,
            ),
            double_penalty: false,
            identifiability: BSplineIdentifiability::None,
            boundary: OneDimensionalBoundary::Open,
            boundary_conditions: BSplineBoundaryConditions::default(),
        }
    }

    fn cyclic_marginal(scale: f64) -> BSplineBasisSpec {
        BSplineBasisSpec {
            knotspec: BSplineKnotSpec::PeriodicUniform {
                data_range: (-0.4 * scale, 1.6 * scale),
                num_basis: 9,
                adaptive: false,
            },
            boundary: OneDimensionalBoundary::Cyclic {
                start: -0.4 * scale,
                end: 1.6 * scale,
            },
            ..open_marginal(scale)
        }
    }

    fn natural_marginal(scale: f64) -> BSplineBasisSpec {
        BSplineBasisSpec {
            knotspec: BSplineKnotSpec::NaturalCubicRegression {
                knots: array![0.0, 0.17, 0.43, 0.71, 1.0] * scale,
            },
            ..open_marginal(scale)
        }
    }

    fn by_smooth(by: ByVariableSpec, scale: f64) -> SmoothBasisSpec {
        SmoothBasisSpec::ByVariable {
            inner: Box::new(SmoothBasisSpec::BSpline1D {
                feature_col: 0,
                spec: open_marginal(scale),
            }),
            by_col: 1,
            by,
        }
    }

    fn factor_smooth(flavour: FactorSmoothFlavour, scale: f64) -> SmoothBasisSpec {
        SmoothBasisSpec::FactorSmooth {
            spec: FactorSmoothSpec {
                continuous_cols: vec![0],
                group_col: 1,
                marginal: open_marginal(scale),
                flavour,
                group_frozen_levels: Some([0.0_f64, 1.0, 2.0].map(f64::to_bits).to_vec()),
                frozen_global_orthogonality: None,
                adaptive: false,
            },
        }
    }

    fn matern(scale: f64) -> SmoothBasisSpec {
        SmoothBasisSpec::Matern {
            feature_cols: vec![0, 1],
            spec: MaternBasisSpec {
                center_strategy: CenterStrategy::FarthestPoint { num_centers: 8 },
                periodic: None,
                length_scale: MaternLengthScale::fixed(0.55 * scale),
                nu: MaternNu::ThreeHalves,
                include_intercept: false,
                double_penalty: false,
                identifiability: MaternIdentifiability::None,
                aniso_log_scales: None,
            },
            input_scale: None,
        }
    }

    fn duchon(length_scale: Option<f64>) -> SmoothBasisSpec {
        SmoothBasisSpec::Duchon {
            feature_cols: vec![0, 1],
            spec: DuchonBasisSpec {
                center_strategy: CenterStrategy::FarthestPoint { num_centers: 8 },
                periodic: None,
                length_scale: length_scale.map(MaternLengthScale::fixed),
                power: if length_scale.is_some() { 1.0 } else { 0.0 },
                nullspace_order: DuchonNullspaceOrder::Linear,
                identifiability: SpatialIdentifiability::None,
                aniso_log_scales: None,
                operator_penalties: DuchonOperatorPenaltySpec::all_disabled(),
                boundary: OneDimensionalBoundary::Open,
                radial_reparam: None,
            },
            input_scale: None,
        }
    }

    fn radial_smooths(scale: f64) -> [(&'static str, SmoothBasisSpec); 5] {
        [
            (
                "thin plate",
                SmoothBasisSpec::ThinPlate {
                    feature_cols: vec![0, 1],
                    spec: ThinPlateBasisSpec {
                        center_strategy: CenterStrategy::FarthestPoint { num_centers: 8 },
                        periodic: None,
                        length_scale: 0.55 * scale,
                        double_penalty: false,
                        identifiability: SpatialIdentifiability::None,
                        radial_reparam: None,
                    },
                    input_scale: None,
                },
            ),
            ("matern", matern(scale)),
            (
                "measure jet",
                SmoothBasisSpec::MeasureJet {
                    feature_cols: vec![0, 1],
                    spec: MeasureJetBasisSpec {
                        center_strategy: CenterStrategy::FarthestPoint { num_centers: 8 },
                        order_s: 1.5,
                        alpha: 1.0,
                        num_scales: 3,
                        length_scale: 0.55 * scale,
                        double_penalty: false,
                        learn_length_scale: false,
                        multiscale: false,
                        identifiability: MeasureJetIdentifiability::CenterSumToZero,
                        frozen_quadrature: None,
                    },
                    input_scale: None,
                },
            ),
            ("pure duchon", duchon(None)),
            ("hybrid duchon", duchon(Some(0.55 * scale))),
        ]
    }

    fn build(data: &Array2<f64>, basis: SmoothBasisSpec) -> LocalSmoothTermBuild {
        build_single_local_smooth_term(
            data.view(),
            &SmoothTermSpec {
                frozen_parametric_residualization: None,
                name: "rescaled".to_string(),
                basis,
                shape: ShapeConstraint::None.into(),
                joint_null_rotation: None,
            },
            &mut BasisWorkspace::new(),
        )
        .expect("fixture must build")
    }

    /// `data` with column `col` multiplied by `factor`.
    fn rescaled(data: &Array2<f64>, col: usize, factor: f64) -> Array2<f64> {
        let mut out = data.clone();
        out.column_mut(col).mapv_inplace(|value| factor * value);
        out
    }

    fn assert_close(actual: &Array2<f64>, expected: &Array2<f64>, tolerance: f64, what: &str) {
        assert_eq!(actual.dim(), expected.dim(), "{what}");
        for ((row, col), &target) in expected.indexed_iter() {
            let observed = actual[[row, col]];
            assert!(
                (observed - target).abs() <= tolerance * (1.0 + target.abs()),
                "{what}: [{row},{col}] is {observed:.16e}, expected {target:.16e}"
            );
        }
    }

    fn assert_same_penalties(
        actual: &[ActivePenalty],
        expected: &[ActivePenalty],
        tolerance: f64,
        what: &str,
    ) {
        assert_eq!(actual.len(), expected.len(), "{what}");
        for (observed, target) in actual.iter().zip(expected) {
            assert_eq!(observed.info.source, target.info.source, "{what}");
            assert_eq!(
                observed.info.effective_rank, target.info.effective_rank,
                "{what}"
            );
            assert_eq!(observed.nullity, target.nullity, "{what}");
            assert_close(&observed.matrix, &target.matrix, tolerance, what);
        }
    }

    /// Twelve covariate values with a three-level factor beside them.
    fn grouped_data() -> Array2<f64> {
        let x = [
            0.00, 0.08, 0.17, 0.26, 0.35, 0.44, 0.56, 0.65, 0.74, 0.83, 0.92, 1.00,
        ];
        Array2::from_shape_fn((12, 2), |(i, j)| if j == 0 { x[i] } else { (i % 3) as f64 })
    }

    #[test]
    fn declared_spline_builders_obey_design_penalty_and_null_scale_laws_2315() {
        let cases: [(&str, Array1<f64>, fn(f64) -> BSplineBasisSpec); 3] = [
            (
                "open",
                array![0.0, 0.05, 0.3, 0.55, 0.72, 0.95, 1.0],
                open_marginal,
            ),
            (
                "cyclic",
                array![-2.4, -0.4, -0.13, 0.2, 1.1, 1.6, 3.6],
                cyclic_marginal,
            ),
            (
                "natural cubic",
                array![-0.35, 0.0, 0.09, 0.43, 0.86, 1.0, 1.28],
                natural_marginal,
            ),
        ];
        for (name, points, spec) in cases {
            let reference =
                build_bspline_basis_1d(points.view(), &spec(1.0)).expect("reference spline");
            for factor in FACTORS {
                let what = format!("{name} factor={factor:e}");
                let actual = build_bspline_basis_1d((&points * factor).view(), &spec(factor))
                    .expect("rescaled spline");
                assert_close(
                    &actual.design.to_dense(),
                    &reference.design.to_dense(),
                    8e-10,
                    &what,
                );
                assert_same_penalties(
                    &actual.active_penalties,
                    &reference.active_penalties,
                    8e-10,
                    &what,
                );
                for (observed, target) in
                    actual.active_penalties.iter().zip(&reference.active_penalties)
                {
                    let observed = observed.info.normalization_scale * factor.powi(3);
                    let target = target.info.normalization_scale;
                    assert!(
                        (observed - target).abs() <= 2e-8 * (1.0 + target.abs()),
                        "{what}: the raw curvature penalty must scale as a^-3"
                    );
                }
            }
        }

        let data = array![
            [0.00, 0.13],
            [0.08, 0.91],
            [0.22, 0.37],
            [0.41, 1.00],
            [0.58, 0.02],
            [0.73, 0.66],
            [0.89, 0.48],
            [1.00, 0.00]
        ];
        let tensor = |x_scale: f64, y_scale: f64| {
            build_tensor_bspline_basis(
                rescaled(&rescaled(&data, 0, x_scale), 1, y_scale).view(),
                &[0, 1],
                &TensorBSplineSpec {
                    marginalspecs: vec![open_marginal(x_scale), open_marginal(y_scale)],
                    periods: vec![None, None],
                    double_penalty: false,
                    identifiability: TensorBSplineIdentifiability::None,
                    penalty_decomposition: TensorBSplinePenaltyDecomposition::MarginalKroneckerSum,
                    adaptive: false,
                },
                true,
            )
            .expect("rescaled tensor basis")
        };
        let reference = tensor(1.0, 1.0);
        for x_scale in FACTORS {
            for y_scale in FACTORS {
                let what = format!("tensor scales {x_scale:e}, {y_scale:e}");
                let actual = tensor(x_scale, y_scale);
                assert_close(
                    &actual.design.to_dense(),
                    &reference.design.to_dense(),
                    1e-9,
                    &what,
                );
                assert_same_penalties(
                    &actual.active_penalties,
                    &reference.active_penalties,
                    1e-9,
                    &what,
                );
            }
        }
    }

    #[test]
    fn every_wrapper_preserves_its_declared_inner_abscissa_pullback_2315() {
        let data = grouped_data();
        let level = || ByVariableSpec::Level {
            value_bits: 1.0_f64.to_bits(),
            label: "one".to_string(),
        };
        let cases: [(&str, &dyn Fn(f64) -> SmoothBasisSpec); 4] = [
            ("numeric by", &|a| by_smooth(ByVariableSpec::Numeric, a)),
            ("level by", &|a| by_smooth(level(), a)),
            ("fs", &|a| factor_smooth(FactorSmoothFlavour::Fs, a)),
            ("sz", &|a| factor_smooth(FactorSmoothFlavour::Sz, a)),
        ];
        for (name, basis) in cases {
            let reference = build(&data, basis(1.0));
            for factor in FACTORS {
                let what = format!("{name} factor={factor:e}");
                let actual = build(&rescaled(&data, 0, factor), basis(factor));
                assert_close(
                    &actual.design.to_dense(),
                    &reference.design.to_dense(),
                    2e-8,
                    &what,
                );
                assert_same_penalties(
                    &actual.active_penalties,
                    &reference.active_penalties,
                    2e-8,
                    &what,
                );
            }
        }

        // The random line and the level slopes carry `x` itself, so their slope
        // columns have degree one; the penalties do not move.
        for (name, flavour, first_slope, step) in [
            ("re", FactorSmoothFlavour::Re, 1, 2),
            ("level slopes", FactorSmoothFlavour::LevelSlopes, 0, 1),
        ] {
            let reference = build(&data, factor_smooth(flavour.clone(), 1.0));
            for factor in FACTORS {
                let what = format!("{name} factor={factor:e}");
                let actual = build(
                    &rescaled(&data, 0, factor),
                    factor_smooth(flavour.clone(), factor),
                );
                let mut design = actual.design.to_dense();
                for slope in (first_slope..design.ncols()).step_by(step) {
                    design
                        .column_mut(slope)
                        .mapv_inplace(|value| value / factor);
                }
                assert_close(&design, &reference.design.to_dense(), 2e-9, &what);
                assert_same_penalties(
                    &actual.active_penalties,
                    &reference.active_penalties,
                    2e-10,
                    &what,
                );
                assert_eq!(
                    joint_unpenalized_dim(actual.dim, &actual.active_penalties),
                    0,
                    "{what}: the ridges must be full rank together"
                );
            }
        }
    }

    #[test]
    fn numeric_modulator_has_exact_degree_one_design_and_invariant_penalty_2315() {
        let mut data = grouped_data();
        data.column_mut(1).assign(&array![
            0.4, 0.7, 1.1, 0.8, 1.4, 0.6, 1.2, 0.9, 1.5, 0.5, 1.3, 1.0
        ]);
        let reference = build(&data, by_smooth(ByVariableSpec::Numeric, 1.0));
        for factor in FACTORS {
            let what = format!("factor={factor:e}");
            let actual = build(
                &rescaled(&data, 1, factor),
                by_smooth(ByVariableSpec::Numeric, 1.0),
            );
            assert_close(
                &(actual.design.to_dense() / factor),
                &reference.design.to_dense(),
                2e-10,
                &what,
            );
            assert_same_penalties(
                &actual.active_penalties,
                &reference.active_penalties,
                2e-10,
                &what,
            );
        }
    }

    #[test]
    fn euclidean_frame_scales_nested_resolved_centers_once_2623() {
        let coordinates = array![[-1.2, 0.4], [-0.3, 1.1], [0.6, -0.8], [1.7, 0.2]];
        let original_centers = array![[-1.2, 0.4], [0.6, -0.8], [1.7, 0.2]];
        let mut strategy = CenterStrategy::DuchonSpectral {
            knots: Box::new(CenterStrategy::UserProvided(original_centers.clone())),
            basis: crate::basis::DuchonSpectralBasis::Fresh { rank: 3 },
        };
        let centers = |strategy: &CenterStrategy| -> Array2<f64> {
            let CenterStrategy::DuchonSpectral { knots, .. } = strategy else {
                panic!("the spectral strategy changed shape");
            };
            let CenterStrategy::UserProvided(centers) = knots.as_ref() else {
                panic!("the knots changed shape");
            };
            centers.clone()
        };

        let (fresh, scale) = standardize_euclidean_frame(coordinates.clone(), None, &mut strategy)
            .expect("fresh frame");
        let standardized = centers(&strategy);
        assert_close(
            &standardized,
            &original_centers.mapv(|value| value / scale.get()),
            0.0,
            "fresh centers",
        );

        let (replay, _) = standardize_euclidean_frame(coordinates, Some(scale), &mut strategy)
            .expect("replayed frame");
        assert_close(&replay, &fresh, 0.0, "replayed coordinates");
        assert_close(&centers(&strategy), &standardized, 0.0, "replayed centers");
    }

    #[test]
    fn every_euclidean_spatial_builder_obeys_its_registry_pullback_2315() {
        let data = array![
            [-0.95, -0.22],
            [-0.82, 0.31],
            [-0.63, -0.47],
            [-0.48, 0.62],
            [-0.27, -0.08],
            [-0.11, 0.41],
            [0.06, -0.55],
            [0.21, 0.17],
            [0.38, 0.73],
            [0.54, -0.31],
            [0.69, 0.49],
            [0.83, -0.66],
            [0.97, 0.04],
            [1.08, 0.58],
            [1.19, -0.39],
            [1.31, 0.26]
        ];
        for factor in FACTORS {
            for ((name, basis), (_, reference)) in
                radial_smooths(factor).into_iter().zip(radial_smooths(1.0))
            {
                let what = format!("{name} factor={factor:e}");
                let reference = build(&data, reference);
                let actual = build(&(&data * factor), basis);
                assert_close(
                    &actual.design.to_dense(),
                    &reference.design.to_dense(),
                    3e-7,
                    &what,
                );
                assert_same_penalties(
                    &actual.active_penalties,
                    &reference.active_penalties,
                    3e-7,
                    &what,
                );
            }
        }
    }

    /// The saved scale is one number; a per-axis vector is refused (#2319).
    #[test]
    fn vector_isotropic_scale_is_refused_2319() {
        let mut vector = serde_json::to_value(matern(1.0)).unwrap();
        vector["Matern"]["input_scale"] = serde_json::json!([1.0, 1.0]);
        assert!(serde_json::from_value::<SmoothBasisSpec>(vector).is_err());
    }

    #[test]
    fn frozen_spatial_spec_requires_the_realized_scalar_frame_2319() {
        let unfrozen = TermCollectionSpec {
            linear_terms: Vec::new(),
            random_effect_terms: Vec::new(),
            smooth_terms: vec![SmoothTermSpec {
                frozen_parametric_residualization: None,
                name: "matern".to_string(),
                basis: matern(1.0),
                shape: ShapeConstraint::None.into(),
                joint_null_rotation: None,
            }],
            level: Default::default(),
        };
        let error = unfrozen
            .validate_frozen("model payload")
            .expect_err("a term without its scale is not frozen");
        assert!(error.contains("Matern input_scale is missing"), "{error}");
    }
}
