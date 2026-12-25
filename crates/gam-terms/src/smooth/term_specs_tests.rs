// Unit tests of `term_specs.rs`, which includes this file.

#[cfg(test)]
mod term_specs_tests {
    use super::*;
    use crate::basis::{
        BSplineEndpointBoundaryCondition, MaternIdentifiability, MaternLengthScale, MaternNu,
    };
    use crate::smooth::apply_smooth_transform_to_design;
    use gam_linalg::faer_ndarray::FaerEigh;
    use ndarray::array;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    fn collection(smooth_terms: Vec<SmoothTermSpec>) -> TermCollectionSpec {
        TermCollectionSpec {
            linear_terms: Vec::new(),
            random_effect_terms: Vec::new(),
            smooth_terms,
            level: Default::default(),
        }
    }

    fn smooth(name: &str, basis: SmoothBasisSpec) -> SmoothTermSpec {
        SmoothTermSpec {
            frozen_parametric_residualization: None,
            name: name.to_string(),
            basis,
            shape: ShapeConstraint::None.into(),
        }
    }

    fn margin(degree: usize, penalty_order: usize, knotspec: BSplineKnotSpec) -> BSplineBasisSpec {
        BSplineBasisSpec {
            degree,
            penalty_order,
            knotspec,
            double_penalty: false,
            identifiability: BSplineIdentifiability::None,
            boundary_conditions: Default::default(),
        }
    }

    fn two_knots() -> BSplineKnotSpec {
        BSplineKnotSpec::Generate { data_range: (0.0, 1.0), num_internal_knots: 2 }
    }

    fn energy(penalty: &Array2<f64>, coefficients: &Array1<f64>) -> f64 {
        coefficients.dot(&penalty.dot(coefficients))
    }

    /// `joint_unpenalized_dim` reads the matrix alone.
    fn active(matrix: Array2<f64>) -> ActivePenalty {
        ActivePenalty {
            nullity: 0,
            info: ActivePenaltyInfo {
                source: PenaltySource::Primary,
                original_index: 0,
                effective_rank: matrix.nrows(),
                normalization_scale: 1.0,
                structural_null_frame: None,
                energy_factor: None,
            },
            matrix,
        }
    }

    /// A term leaves free what none of its penalties shrinks. The numbers of functions that each of
    /// them leaves free do not add up to it (#1360).
    #[test]
    fn a_term_leaves_free_what_none_of_its_penalties_shrinks() {
        let diagonal = |entries: [f64; 3]| Array2::from_diag(&Array1::from(entries.to_vec()));
        let kronecker = |a: &Array2<f64>, b: &Array2<f64>| {
            let ((p, _), (q, _)) = (a.dim(), b.dim());
            Array2::from_shape_fn((p * q, p * q), |(i, j)| a[[i / q, j / q]] * b[[i % q, j % q]])
        };
        let along_x = array![[1.0, -1.0, 0.0], [-1.0, 2.0, -1.0], [0.0, -1.0, 1.0]];
        let along_z = array![[1.0, -1.0], [-1.0, 1.0]];
        for (penalties, free) in [
            ([diagonal([0.0, 4.0, 4.0]), diagonal([2.0, 0.0, 0.0])], 0),
            ([diagonal([0.0, 3.0, 0.0]), diagonal([0.0, 0.0, 3.0])], 1),
            // `te(x, z)`: the constant.
            (
                [
                    kronecker(&along_x, &Array2::eye(2)),
                    kronecker(&Array2::eye(3), &along_z),
                ],
                1,
            ),
        ] {
            let width = penalties[0].nrows();
            assert_eq!(joint_unpenalized_dim(width, &penalties.map(active)), free);
        }
    }

    #[test]
    #[should_panic(expected = "on a 2-coefficient term")]
    fn a_penalty_of_another_width_than_its_term_is_a_defect() {
        joint_unpenalized_dim(2, &[active(Array2::eye(2)), active(Array2::eye(1))]);
    }

    fn places() -> Array2<f64> {
        array![[-1.7, -0.4], [-1.1, 0.8], [-0.2, -1.3], [0.5, 1.6], [1.4, -0.7], [2.1, 0.5]]
    }

    /// A Matérn smooth with a center at every row.
    fn matern(rows: &Array2<f64>, length_scale: f64) -> TermCollectionSpec {
        let input_scale = estimate_isotropic_scale(rows.view()).expect("the scale of the rows");
        let mut centers = rows.clone();
        input_scale.standardize(&mut centers);
        let spec = MaternBasisSpec {
            periodic: None,
            center_strategy: CenterStrategy::UserProvided(centers),
            length_scale: MaternLengthScale::fixed(length_scale),
            nu: MaternNu::FiveHalves,
            include_intercept: false,
            identifiability: MaternIdentifiability::CenterSumToZero,
            aniso_log_scales: None,
        };
        let input_scale = Some(input_scale);
        let basis = SmoothBasisSpec::Matern { feature_cols: vec![0, 1], spec, input_scale };
        collection(vec![smooth("matern", basis)])
    }

    /// The range of `ψ = −ln ℓ` stays when the data are turned, and moves when they are stretched.
    #[test]
    fn the_range_of_length_scales_is_in_the_units_of_the_data() {
        let range = |angle: f64, stretch: f64| {
            let (sin, cos) = angle.sin_cos();
            let rows = places().dot(&array![[cos, sin], [-sin, cos]]) * stretch;
            spatial_term_psi_bounds(rows.view(), &matern(&rows, 1.0), 0).expect("a range")
        };
        let given = range(0.0, 1.0);
        for (angle, stretch) in [(0.61, 1.0_f64), (0.61, 4.0)] {
            let found = range(angle, stretch);
            for (found, given) in [(found.0, given.0), (found.1, given.1)] {
                assert!((found + stretch.ln() - given).abs() <= 1e-12, "{found:e} and {given:e}");
            }
        }
    }

    /// A search starts from the length scale of the model, each axis moved by its contrast, and its
    /// box holds that point, or the best one of the box could be worse than the start (#2454,
    /// #2726). Only then is the box wider than the range of the data.
    #[test]
    fn the_searched_range_holds_the_length_scale_it_starts_from_2454() {
        let rows = places();
        let searched = |length_scale: f64| {
            let mut spec = matern(&rows, length_scale);
            set_spatial_aniso_log_scales(&mut spec, 0, vec![0.25, -0.25]).expect("contrasts");
            let of_data = spatial_term_psi_bounds(rows.view(), &spec, 0).expect("the data's range");
            let search = SpatialSearchBox::new(rows.view(), &[(&spec, &[0][..])]).expect("a box");
            (of_data, search)
        };
        let on_both_axes = |psi: f64| array![psi + 0.25, psi - 0.25];
        let ((least, most), _) = searched(1.0);
        for length_scale in [(1.0 - least).exp(), (-0.5 * (least + most)).exp()] {
            let ((least, most), search) = searched(length_scale);
            let start = -length_scale.ln();
            assert_eq!(search.start.dims_per_term(), [2]);
            assert_eq!(*search.start.as_array(), on_both_axes(start));
            assert_eq!(search.lower, on_both_axes(least.min(start)));
            assert_eq!(search.upper, on_both_axes(most));
        }
    }

    #[test]
    fn a_contrast_without_a_representable_weight_is_refused() {
        for eta in [vec![400.0, -400.0], vec![-400.0, 400.0]] {
            let err = set_spatial_aniso_log_scales(&mut collection(Vec::new()), 0, eta)
                .expect_err("exp(2ψ) is outside the doubles");
            assert!(err.to_string().contains("no representable metric weight"), "{err}");
        }
    }

    fn tensor(
        margins: [BSplineBasisSpec; 2],
        double_penalty: bool,
        identifiability: TensorBSplineIdentifiability,
    ) -> TensorBSplineSpec {
        TensorBSplineSpec {
            marginalspecs: margins.to_vec(),
            double_penalty,
            identifiability,
            penalty_decomposition: TensorBSplinePenaltyDecomposition::MarginalKroneckerSum,
            adaptive: false,
        }
    }

    /// `M` of the penalty `S ⊗ M` (`M ⊗ S` for the second margin), where `S` is the unit-norm
    /// roughness of margin `dim` and both margins have the same number of functions.
    fn other_margin_factor(penalty: &Array2<f64>, dim: usize) -> Array2<f64> {
        let p = penalty.nrows().isqrt();
        assert_eq!(p * p, penalty.nrows());
        let at = |own: usize, other: usize| if dim == 0 { own * p + other } else { other * p + own };
        let mut own = Array2::from_shape_fn((p, p), |(i, j)| {
            (0..p).map(|k| penalty[[at(i, k), at(j, k)]]).sum::<f64>()
        });
        own /= own.iter().map(|value| value * value).sum::<f64>().sqrt();
        Array2::from_shape_fn((p, p), |(k, l)| {
            own.indexed_iter().map(|((i, j), s)| s * penalty[[at(i, k), at(j, l)]]).sum()
        })
    }

    /// The roughness along one covariate is averaged over the other (#1561), in two parts: over the
    /// functions that the other margin leaves free, and over the rest (#3951). The constant is one
    /// of the free ones, so the first part has all of its mass, which is 1.
    #[test]
    fn the_roughness_of_a_margin_is_an_average_over_the_other_one() {
        let data = array![
            [0.00, 0.13],
            [0.15, 0.82],
            [0.29, 0.37],
            [0.43, 0.95],
            [0.58, 0.21],
            [0.71, 0.66],
            [0.86, 0.48],
            [1.00, 0.04]
        ];
        let margins = [margin(2, 1, two_knots()), margin(2, 1, two_knots())];
        let spec = tensor(margins, false, TensorBSplineIdentifiability::None);
        let built = build_tensor_bspline_basis(data.view(), &[0, 1], &spec, true).expect("a basis");
        for dim in 0..2 {
            let mut parts: Vec<(Vec<usize>, f64)> = built
                .active_penalties
                .iter()
                .filter_map(|penalty| match &penalty.info.source {
                    PenaltySource::TensorMarginal { dim: own, range_margins } if *own == dim => {
                        let mass = other_margin_factor(&penalty.matrix, dim).sum();
                        Some((range_margins.clone(), mass))
                    }
                    _ => None,
                })
                .collect();
            parts.sort_by_key(|(range_margins, _)| range_margins.len());
            let [(free, whole), (rest, nothing)] = &parts[..] else {
                panic!("margin {dim}: {parts:?}");
            };
            assert!(free.is_empty() && *rest == [1 - dim], "margin {dim}: {parts:?}");
            assert!((whole - 1.0).abs() <= 1e-11 && nothing.abs() <= 1e-11, "{parts:?}");
        }
    }

    /// A natural cubic margin is stored as sparse B-splines times a transform, and a B-spline
    /// margin without one. Their product keeps the nonzeros of both.
    #[test]
    fn the_product_of_transformed_margins_keeps_their_nonzeros() {
        let data = unit_square();
        let knots =
            BSplineKnotSpec::NaturalCubicRegression { knots: array![0.0, 0.2, 0.4, 0.6, 1.0] };
        let margins = [margin(3, 2, knots), margin(3, 2, two_knots())];
        let columns = [0, 1].map(|dim| {
            let built = build_bspline_basis_1d(data.column(dim), &margins[dim]);
            built.expect("a margin").design.to_dense()
        });
        let spec = tensor(margins, false, TensorBSplineIdentifiability::SumToZero);
        let built = build_tensor_bspline_basis(data.view(), &[0, 1], &spec, true).expect("a basis");
        let TensorBSplineIdentifiability::FrozenTransform { transform } =
            &built.spec.identifiability
        else {
            panic!("a chart for later rows");
        };
        let [first, second] = &columns;
        let wanted =
            gam_linalg::matrix::dense_rowwise_kronecker(first.view(), second.view()).dot(transform);
        let gap = &built.design.to_dense() - &wanted;
        assert!(gap.iter().all(|gap| gap.abs() <= 1e-13), "{gap}");
        let (sparse, _) = built.design.sparse_and_transform().expect("sparse rows");
        assert!(sparse.compute_nnz() <= 16 * data.nrows());
        let sums = built.design.to_dense().sum_axis(Axis(0));
        assert!(sums.iter().all(|sum| sum.abs() <= 1e-11), "centered on the rows: {sums}");

        // A few later rows take the other path, to the same functions.
        let some = data.slice(s![..5, ..]);
        let later = build_tensor_bspline_basis(some, &[0, 1], &built.spec, false).expect("rows");
        let gap = &later.design.to_dense() - &wanted.slice(s![..5, ..]);
        assert!(gap.iter().all(|gap| gap.abs() <= 1e-13), "{gap}");
    }

    type NullFunction = (fn(f64, f64) -> f64, f64);

    /// The functions that two cubic margins leave free on the unit square, with their mean squares.
    const NULL_FUNCTIONS: [NullFunction; 4] = [
        (|_, _| 1.0, 1.0),
        (|x, _| x - 0.5, 1.0 / 12.0),
        (|_, z| z - 0.5, 1.0 / 12.0),
        (|x, z| (x - 0.5) * (z - 0.5), 1.0 / 144.0),
    ];

    fn unit_square() -> Array2<f64> {
        Array2::from_shape_fn((144, 2), |(row, axis)| {
            (if axis == 0 { row / 12 } else { row % 12 }) as f64 / 11.0
        })
    }

    fn cubic_tensor(
        identifiability: TensorBSplineIdentifiability,
    ) -> BasisBuildResult<TensorBSplineSpec> {
        let margins = [margin(3, 2, two_knots()), margin(3, 2, two_knots())];
        let spec = tensor(margins, true, identifiability);
        build_tensor_bspline_basis(unit_square().view(), &[0, 1], &spec, true).expect("a basis")
    }

    fn least_squares(design: &Array2<f64>, target: &Array1<f64>) -> Array1<f64> {
        let normal = design.t().dot(design);
        let (values, vectors) = normal.eigh(faer::Side::Lower).expect("the spectrum");
        vectors.dot(&(&vectors.t().dot(&design.t().dot(target)) / &values))
    }

    /// Every ridge of `built` is the mean square of one of `functions` and 0 for the others.
    /// `coefficients` finds those of a function from its values.
    fn assert_a_ridge_for_each(
        built: &BasisBuildResult<TensorBSplineSpec>,
        functions: &[NullFunction],
        coefficients: impl Fn(&Array1<f64>) -> Array1<f64>,
    ) {
        let ridges: Vec<Array2<f64>> = built
            .active_penalties
            .iter()
            .filter(|penalty| matches!(penalty.info.source, PenaltySource::TensorGlobalRidge))
            .map(|penalty| &penalty.matrix * penalty.info.normalization_scale)
            .collect();
        assert_eq!(ridges.len(), functions.len());
        let (rows, design) = (unit_square(), built.design.to_dense());
        for (owner, (function, mean_square)) in functions.iter().enumerate() {
            let target: Array1<f64> =
                rows.rows().into_iter().map(|place| function(place[0], place[1])).collect();
            let beta = coefficients(&target);
            let gap = design.dot(&beta) - &target;
            assert!(gap.iter().all(|gap| gap.abs() < 1e-9), "function {owner} is not in the basis");
            for (index, ridge) in ridges.iter().enumerate() {
                let expected = if index == owner { *mean_square } else { 0.0 };
                let found = energy(ridge, &beta);
                assert!(
                    (found - expected).abs() <= 1e-8 * mean_square,
                    "ridge {index} is {found:e} for function {owner}, not {expected:e}"
                );
            }
        }
    }

    /// One ridge once held all of these functions, so a trend in `x` was shrunk together with the
    /// ones in `z` and `x·z` that the data did not have (#1561).
    #[test]
    fn a_tensor_has_a_ridge_for_each_function_its_margins_leave_free() {
        for (identifiability, functions) in [
            (TensorBSplineIdentifiability::None, &NULL_FUNCTIONS[..]),
            (TensorBSplineIdentifiability::SumToZero, &NULL_FUNCTIONS[1..]),
            (TensorBSplineIdentifiability::MarginalSumToZero, &NULL_FUNCTIONS[3..]),
        ] {
            let built = cubic_tensor(identifiability);
            let design = built.design.to_dense();
            assert_a_ridge_for_each(&built, functions, |target| least_squares(&design, target));
        }
    }

    /// `te(x, z)` beside `s(x)` was once saved with columns of very different scales. Its null
    /// space was then read off the badly scaled penalty, which found directions that are none, and
    /// every prediction failed.
    #[test]
    fn the_ridges_of_a_saved_tensor_do_not_depend_on_the_scales_of_its_columns() {
        let centered = cubic_tensor(TensorBSplineIdentifiability::SumToZero);
        let sum_to_zero = centered.spec.identifiability.chart().expect("a transform");
        // The chart `H·D`: a reflection and scales over six decades.
        let q = sum_to_zero.ncols();
        let v = Array2::from_shape_fn((q, 1), |(i, _)| i as f64 + 1.0);
        let square = v.iter().map(|v| v * v).sum::<f64>();
        let reflection = Array2::eye(q) - v.dot(&v.t()) * (2.0 / square);
        let scales =
            Array1::from_shape_fn(q, |j| 10_f64.powf(6.0 * j as f64 / (q - 1) as f64 - 3.0));
        let transform = sum_to_zero.dot(&(&reflection * &scales));
        let built = cubic_tensor(TensorBSplineIdentifiability::FrozenTransform { transform });
        // Solved in the well scaled chart: `(H·D)⁻¹ = D⁻¹·H`.
        let design = centered.design.to_dense();
        assert_a_ridge_for_each(&built, &NULL_FUNCTIONS[1..], |target| {
            reflection.dot(&least_squares(&design, target)) / &scales
        });
    }

    #[test]
    fn a_tensor_with_a_fixed_value_at_an_end_is_refused() {
        let mut anchored = margin(2, 1, two_knots());
        anchored.boundary_conditions.left =
            BSplineEndpointBoundaryCondition::Anchored { value: 1.25 };
        let margins = [anchored, margin(2, 1, two_knots())];
        let spec = tensor(margins, false, TensorBSplineIdentifiability::None);
        let message = build_tensor_bspline_basis(unit_square().view(), &[0, 1], &spec, true)
            .expect_err("the fixed value would be lost")
            .to_string();
        for part in
            ["TensorBSpline margin 0", "non-zero endpoint anchor", "explicit model offset"]
        {
            assert!(message.contains(part), "{message}");
        }
    }

    fn scores(
        data: &Array2<f64>,
        basis: &Array2<f64>,
    ) -> Result<BasisBuildResult<SmoothBasisSpec>, BasisError> {
        build_pca_smooth_basis(data.view(), &[0, 1], basis, false, None, true)
    }

    /// The penalty is the mean square of the smooth over the rows, in whatever coordinates.
    #[test]
    fn the_penalty_of_principal_components_is_a_mean_square() {
        let data = array![[1.0, 2.0], [-1.0, 0.5], [2.0, -0.5], [0.25, -1.5]];
        let coefficients = array![0.7, -1.2];
        for basis in
            [Array2::eye(2), array![[1.0, 0.5], [-0.25, 2.0]], array![[2.0, 0.5], [0.0, 0.25]]]
        {
            let built = scores(&data, &basis).expect("a basis");
            let values = built.design.to_dense().dot(&coefficients);
            let gap = &values - &data.dot(&basis).dot(&coefficients);
            assert!(gap.iter().all(|gap| gap.abs() <= 1e-11));
            let [penalty] = &built.active_penalties[..] else { panic!("one penalty") };
            let expected = values.dot(&values) / 4.0;
            assert!((energy(&penalty.matrix, &coefficients) - expected).abs() <= 1e-11 * expected);
            assert_eq!((penalty.nullity, &penalty.info.source), (0, &PenaltySource::OperatorMass));
        }
    }

    /// A component that is a copy or a sum of others has an eigenvalue of zero up to rounding, of
    /// either sign. A test of its square root passed such a design where it was positive.
    #[test]
    fn dependent_principal_components_are_refused_whatever_the_sign_of_the_rounding() {
        let constant = array![[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]];
        let mut cases = vec![(constant, Array2::eye(2), "rank 1 < 2")];
        let mut rng = StdRng::seed_from_u64(0x9e37);
        for rows in (0..8).map(|draw| 64 + 17 * draw) {
            let data = Array2::from_shape_fn((rows, 2), |_| rng.random_range(-1.0..1.0));
            let copy = array![[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]];
            let sum = array![[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]];
            cases.push((data.clone(), copy, "rank 2 < 3"));
            cases.push((data, sum, "rank 2 < 3"));
        }
        for (data, basis, rank) in cases {
            let refused = scores(&data, &basis).err().expect("a refusal").to_string();
            assert!(refused.contains("rank deficient") && refused.contains(rank), "{refused}");
        }
    }

    /// Cubic, with breaks that have no symmetry.
    fn uneven_knots() -> Array1<f64> {
        array![0.0, 0.0, 0.0, 0.0, 0.2, 0.45, 0.6, 1.0, 1.0, 1.0, 1.0]
    }

    fn factor_smooth(
        data: &Array2<f64>,
        flavour: FactorSmoothFlavour,
        double_penalty: bool,
        group_frozen_levels: Option<Vec<u64>>,
    ) -> Result<BasisBuildResult<FactorSmoothSpec>, BasisError> {
        let marginal = margin(3, 2, BSplineKnotSpec::Provided(uneven_knots()));
        let spec = FactorSmoothSpec {
            feature_col: 0,
            group_col: 1,
            marginal: BSplineBasisSpec { double_penalty, ..marginal },
            flavour,
            group_frozen_levels,
            adaptive: false,
        };
        build_factor_smooth(data.view(), &spec, "a factor smooth", true)
    }

    /// The curves of the levels have a penalty on their constants and one on their lines, which are
    /// centered: each charges its own function and not the other one (#3969).
    #[test]
    fn a_factor_smooth_charges_constants_and_lines_apart() {
        // The coefficients of a line are the means of three knots.
        let knots = uneven_knots();
        let line = Array1::from_shape_fn(7, |i| knots.slice(s![i + 1..i + 4]).sum() / 3.0 - 0.5);
        for (flavour, levels) in [(FactorSmoothFlavour::Fs, 2), (FactorSmoothFlavour::Sz, 3)] {
            let label = format!("{flavour:?}");
            let data = Array2::from_shape_fn((60, 2), |(row, axis)| {
                if axis == 0 { row as f64 / 59.0 } else { (row % levels) as f64 }
            });
            let built = factor_smooth(&data, flavour, true, None).expect("a basis");
            // The first level's block, on the constant and on the line.
            let charges: Vec<[f64; 2]> = built
                .active_penalties
                .iter()
                .map(|penalty| penalty.matrix.slice(s![..7, ..7]).to_owned())
                .map(|block| [&Array1::ones(7), &line].map(|curve| energy(&block, curve)))
                .collect();
            let largest = |own: usize| charges.iter().map(|c| c[own]).fold(0.0_f64, f64::max);
            let whole = [largest(0), largest(1)];
            for own in 0..2 {
                let apart = |c: &&[f64; 2]| {
                    c[own] > 1e-3 * whole[own] && c[1 - own] <= 1e-10 * whole[1 - own]
                };
                assert_eq!(charges.iter().filter(apart).count(), 1, "{label}: {charges:?}");
            }
            let charged = |c: &&[f64; 2]| (0..2).any(|own| c[own] > 1e-10 * whole[own]);
            assert_eq!(charges.iter().filter(charged).count(), 2, "{label}: {charges:?}");
        }
    }

    fn components(s: &Array2<f64>, g: &Array2<f64>, d: &Array2<f64>) -> Vec<Array2<f64>> {
        crate::basis::null_function_mass_components(s, g, || Ok(d.clone()), "test")
            .expect("the components")
            .iter()
            .map(|factor| factor.t().dot(factor))
            .collect()
    }

    /// The penalties on constants and lines belong to functions. In other coefficients `β = Tβ′`
    /// they are `TᵀST`, so a fit does not depend on the coefficients it is written in.
    #[test]
    fn the_null_components_follow_a_change_of_coefficients() {
        let knots = uneven_knots();
        let roughness = |order| {
            crate::basis::bspline_derivative_penalty_matrix(knots.view(), 3, order)
                .expect("a penalty")
        };
        let gram = crate::basis::bspline_function_gram(&knots, 3).expect("the Gram matrix");
        let given = [roughness(2), gram, roughness(1)];
        // A lower times an upper triangle, far from orthogonal.
        let lower = Array2::from_shape_fn((7, 7), |(i, j)| match i.cmp(&j) {
            std::cmp::Ordering::Equal => 1.0 + 0.1 * i as f64,
            std::cmp::Ordering::Greater => 0.35 * ((3 * i + 5 * j) as f64).sin(),
            std::cmp::Ordering::Less => 0.0,
        });
        let upper = Array2::from_shape_fn((7, 7), |(i, j)| match i.cmp(&j) {
            std::cmp::Ordering::Equal => 1.0,
            std::cmp::Ordering::Less => 0.4 * ((2 * i + 7 * j) as f64).cos(),
            std::cmp::Ordering::Greater => 0.0,
        });
        let t = lower.dot(&upper);
        let changed = |matrix: &Array2<f64>| t.t().dot(matrix).dot(&t);
        let [s, g, d] = given.each_ref().map(changed);
        let (found, given) = (components(&s, &g, &d), components(&given[0], &given[1], &given[2]));
        assert_eq!((found.len(), given.len()), (2, 2));
        let largest = |m: &Array2<f64>| m.iter().fold(0.0_f64, |most, value| most.max(value.abs()));
        for (found, given) in found.iter().zip(&given) {
            let (expected, bar) = (changed(given), 1e-9 * largest(&changed(given)));
            assert!(largest(&(found - &expected)) <= bar, "{found:e} is not {expected:e}");
        }
    }

    /// Functions with the same slope energy are one component: which of their mixtures the
    /// eigenvectors are is arbitrary.
    #[test]
    fn free_functions_of_equal_slope_are_one_component() {
        let diagonal = |entries: [f64; 4]| Array2::from_diag(&Array1::from(entries.to_vec()));
        let roughness = diagonal([0.0, 0.0, 0.0, 1.0]);
        let parts = components(&roughness, &Array2::eye(4), &diagonal([0.0, 2.0, 2.0, 5.0]));
        assert_eq!(parts.len(), 2);
        for (part, own) in parts.iter().zip([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0]]) {
            let gap = &part.diag() - &Array1::from(own.to_vec());
            assert!(gap.iter().all(|gap| gap.abs() <= 1e-12), "{part}");
        }
    }

    /// `fs` has a curve for every level and none for a new one (#2102, #2137, #2365).
    #[test]
    fn a_factor_smooth_refuses_a_level_it_has_no_curve_for() {
        let data = array![[0.1, 0.0], [0.5, 1.0], [0.9, 7.0]];
        let levels = Some(vec![0.0_f64.to_bits(), 1.0_f64.to_bits()]);
        let refused = factor_smooth(&data, FactorSmoothFlavour::Fs, false, levels);
        let refused = refused.err().expect("a refusal").to_string();
        assert!(refused.contains("unseen grouping level"), "{refused}");
    }

    #[test]
    fn a_missing_value_in_any_column_of_a_parametric_term_is_refused() {
        let spec = TermCollectionSpec {
            linear_terms: vec![LinearTermSpec {
                name: "x".to_string(),
                feature_cols: vec![0],
                double_penalty: false,
                coefficient_geometry: LinearCoefficientGeometry::Unconstrained,
                coefficient_min: None,
                coefficient_max: None,
                frozen_function_mass: None,
            }],
            random_effect_terms: vec![RandomEffectTermSpec {
                numeric_cols: vec![1],
                ..RandomEffectTermSpec::of_factor("z:g", 2, false)
            }],
            ..collection(Vec::new())
        };
        let complete = Array2::<f64>::ones((4, 3));
        validate_term_collection_finite_inputs(complete.view(), &spec).expect("complete data");
        for col in 0..3 {
            let mut data = complete.clone();
            data[[2, col]] = f64::NAN;
            let refusal = validate_term_collection_finite_inputs(data.view(), &spec)
                .expect_err("a missing value")
                .to_string();
            assert!(refusal.contains(&format!("feature column {col} row 2")), "got: {refusal}");
        }
    }

    /// Every part of a model that asks which level a row has: a main effect, also beside a smooth
    /// that has nothing to do with it (gam#2787), an interaction, and factors inside of smooths.
    /// Both zeros are one level.
    #[test]
    fn the_levels_of_every_factor_of_a_model_are_collected() {
        let bits = |levels: &[f64]| -> Vec<u64> { levels.iter().map(|v| v.to_bits()).collect() };
        let curve = || margin(3, 2, BSplineKnotSpec::Provided(uneven_knots()));
        let of_levels = SmoothBasisSpec::ByVariable {
            by_col: 2,
            by: ByVariableSpec::Level { value_bits: 3.0_f64.to_bits(), label: "three".to_string() },
            inner: Box::new(SmoothBasisSpec::FactorSmooth {
                spec: FactorSmoothSpec {
                    feature_col: 8,
                    group_col: 3,
                    marginal: curve(),
                    flavour: FactorSmoothFlavour::Sz,
                    group_frozen_levels: Some(bits(&[5.0, 4.0])),
                    adaptive: false,
                },
            }),
        };
        let of_numbers = SmoothBasisSpec::ByVariable {
            by_col: 10,
            by: ByVariableSpec::Numeric,
            inner: Box::new(SmoothBasisSpec::BSpline1D { feature_col: 12, spec: curve() }),
        };
        let interaction = RandomEffectTermSpec {
            factor_cols: vec![0, 1],
            frozen: Some(FrozenCells {
                cells: vec![bits(&[0.0, 1.0]), bits(&[-0.0, 2.0])],
                center: 0.0,
                function_mass: 1.0,
            }),
            ..RandomEffectTermSpec::of_factor("cells", 0, false)
        };
        let main_effect = RandomEffectTermSpec::of_factor("g", 1, false).with_levels(&[2.0, 1.0]);
        let numeric = || smooth("numbers", of_numbers.clone());
        let alone = TermCollectionSpec {
            random_effect_terms: vec![main_effect.clone()],
            ..collection(vec![numeric()])
        };
        let all = TermCollectionSpec {
            random_effect_terms: vec![main_effect, interaction],
            ..collection(vec![smooth("levels", of_levels), numeric()])
        };
        let factors = [(0, &[0.0][..]), (1, &[1.0, 2.0]), (2, &[3.0]), (3, &[4.0, 5.0])];
        for (spec, factors) in [(alone, &factors[1..2]), (all, &factors[..])] {
            // Sorted by their bits, as the canonical levels are.
            let expected: BTreeMap<usize, Vec<u64>> =
                factors.iter().map(|&(column, levels)| (column, bits(levels))).collect();
            assert_eq!(spec.frozen_factor_levels_by_col(), expected);
        }
    }

    /// Every per-level design is the row-wise product of the contrast row of the
    /// row's level with the marginal row, whichever way it is stored, and so is
    /// its product with a coefficient transform. The level codes include a
    /// negative zero and a level no curve knows.
    #[test]
    fn a_level_design_is_the_row_wise_contrast_product() {
        let (n, p) = (90, 3);
        let base = Array2::from_shape_fn((n, p), |(i, j)| ((i * 7 + j * 5) % 11) as f64 - 4.0);
        for n_levels in [2usize, 12] {
            let levels: Vec<u64> = (0..n_levels).map(|level| (level as f64).to_bits()).collect();
            let codes = Array1::from_shape_fn(n, |i| match i % (n_levels + 1) {
                0 => -0.0,
                code => code as f64,
            });
            let row_levels = level_indices(codes.view(), &levels);
            // Column j sets level j + 1 against those before it.
            let against = Array2::from_shape_fn((n_levels, n_levels - 1), |(level, j)| {
                if level <= j {
                    1.0
                } else if level == j + 1 {
                    -(level as f64)
                } else {
                    0.0
                }
            });
            for contrasts in [Array2::eye(n_levels), against] {
                let dense = Array2::from_shape_fn((n, p * contrasts.ncols()), |(i, column)| {
                    let level = i % (n_levels + 1);
                    if level == n_levels {
                        return 0.0;
                    }
                    contrasts[[level, column / p]] * base[[i, column % p]]
                });
                let design = level_contrast_design(base.view(), &row_levels, contrasts.view());
                assert_eq!(design.to_dense(), dense);
                let filled = dense.iter().filter(|value| **value != 0.0).count();
                if filled as f64 > BLOCK_SPARSE_MAX_DENSITY * dense.len() as f64 {
                    assert!(design.as_sparse().is_none());
                }
            }
            // One curve, seen at the rows of one level: its transform keeps the
            // empty rows empty and is stored sparse with them.
            let one = level_indices(codes.view(), &levels[1..2]);
            let design = level_contrast_design(base.view(), &one, Array2::eye(1).view());
            let transform = Array2::from_shape_fn((p, 2), |(i, j)| (i as f64 - 1.0) * (j as f64 + 0.5));
            let expected = design.to_dense().dot(&transform);
            let sparse = design.as_sparse().is_some();
            assert_eq!(sparse, n_levels == 12);
            let product = apply_smooth_transform_to_design(design, &transform, "level curve")
                .expect("transform applies");
            assert_eq!(product.as_sparse().is_some(), sparse);
            for (got, want) in product.to_dense().iter().zip(&expected) {
                assert!((got - want).abs() < 1e-12, "{got} against {want}");
            }
        }
    }
}
