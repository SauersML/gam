/// What a search over length scales does to a model's design, its penalties and its criterion.
#[cfg(test)]
mod spatial_search_tests {
    use super::term_fixtures::{linear, matern, model, smooth};
    use super::*;
    use gam_problem::OuterEvalOrder;
    use gam_solve::estimate::{ExternalJointHyperEvaluator, PenaltySpec};
    use gam_terms::basis::{
        BSplineBasisSpec, BSplineBoundaryConditions, BSplineIdentifiability, BSplineKnotSpec,
        DuchonBasisSpec, DuchonNullspaceOrder, DuchonOperatorPenaltySpec, MaternLengthScale,
        OneDimensionalBoundary, PenaltySource, SpatialIdentifiability,
    };
    use ndarray::array;

    fn largest<'a>(values: impl IntoIterator<Item = &'a f64>) -> f64 {
        values.into_iter().fold(0.0_f64, |top, value| top.max(value.abs()))
    }

    fn assert_near(what: &str, found: &Array2<f64>, exact: &Array2<f64>, relative: f64) {
        assert_eq!(found.dim(), exact.dim(), "{what}");
        let (gap, size) = (largest(&(found - exact)), largest(exact));
        assert!(gap <= relative * size, "{what}: a gap of {gap:e} beside entries of {size:e}");
    }

    /// Row `i` of a sequence that fills (0, 1) evenly, one for every `axis`.
    fn even(i: usize, axis: usize) -> f64 {
        (i as f64 * [0.618_033_988_749_894_9, 0.754_877_666_246_692_7][axis]).fract()
    }

    /// A cubic spline of one column on (0, 1).
    fn cubic(feature_col: usize, double_penalty: bool) -> SmoothBasisSpec {
        SmoothBasisSpec::BSpline1D {
            feature_col,
            spec: BSplineBasisSpec {
                degree: 3,
                penalty_order: 2,
                knotspec: BSplineKnotSpec::Generate {
                    data_range: (0.0, 1.0),
                    num_internal_knots: 4,
                },
                double_penalty,
                identifiability: BSplineIdentifiability::None,
                boundary_conditions: BSplineBoundaryConditions::default(),
            },
        }
    }

    /// A Duchon spline of the first two columns with a length scale.
    fn duchon(num_centers: usize, length: f64) -> SmoothBasisSpec {
        SmoothBasisSpec::Duchon {
            feature_cols: vec![0, 1],
            spec: DuchonBasisSpec {
                radial_reparam: None,
                periodic: None,
                center_strategy: CenterStrategy::FarthestPoint { num_centers },
                length_scale: Some(MaternLengthScale::auto_resolved(length)),
                power: 1.0,
                nullspace_order: DuchonNullspaceOrder::Linear,
                identifiability: SpatialIdentifiability::default(),
                aniso_log_scales: None,
                operator_penalties: DuchonOperatorPenaltySpec::all_disabled(),
                boundary: OneDimensionalBoundary::Open,
            },
            input_scale: None,
        }
    }

    /// Penalties come in the order of the terms, linear before random before smooth. A term
    /// without a penalty takes no place, and a smooth takes one for each of its own. A search that
    /// counts otherwise gives a smooth the strength of its neighbour (#2287).
    #[test]
    fn every_penalty_has_its_place_among_those_of_the_model_2287() {
        let data = Array2::from_shape_fn((40, 5), |(i, column)| match column {
            0 => 1.0 + (0.9 * i as f64).sin(),
            1 => (0.35 * i as f64).cos(),
            2 => (i % 2) as f64,
            axis => even(i, axis - 3),
        });
        let ridged = LinearTermSpec { double_penalty: true, ..linear("ridged", 0) };
        let spec = TermCollectionSpec {
            random_effect_terms: vec![RandomEffectTermSpec::of_factor("group", 2, true)],
            ..model(
                vec![ridged, linear("free", 1)],
                vec![smooth("first", cubic(3, true)), smooth("second", cubic(4, true))],
            )
        };
        let design = build_term_collection_design(data.view(), &spec).expect("design");
        let other = |source: &str| PenaltySource::Other(source.to_string());
        let expected = [
            ("ridged", other("LinearTermRidge")),
            ("group", other("RandomEffectRidge(group)")),
            ("first", PenaltySource::Primary),
            ("first", PenaltySource::DoublePenaltyNullspace),
            ("second", PenaltySource::Primary),
            ("second", PenaltySource::DoublePenaltyNullspace),
        ];
        assert_eq!((design.penalties.len(), design.penaltyinfo.len()), (6, 6));
        for (index, (info, (term, source))) in design.penaltyinfo.iter().zip(&expected).enumerate() {
            assert_eq!(info.termname.as_deref(), Some(*term), "penalty {index}");
            assert_eq!(&info.penalty.source, source, "penalty {index}");
            assert_eq!(info.global_index, index);
            assert!(info.penalty.effective_rank > 0, "penalty {index}");
        }
        assert_eq!(design.leading_penalty_blocks_before_smooth(), 2);
        assert_eq!(smooth_penalty_ranges(&design).expect("one layout"), [2..4, 4..6]);
        // The ridge is the mean square of its column, so the unit of the column doesn't count.
        let ridge = &design.penalties[0];
        assert_eq!(ridge.col_range, design.linear_ranges[0].1);
        let mean_square = data.column(0).dot(&data.column(0)) / 40.0;
        assert!((ridge.local[[0, 0]] - mean_square).abs() < 1e-12);
    }

    /// At another length scale only the columns of that smooth are new, and design, penalties and
    /// constraints are those of the moved spec built from nothing.
    #[test]
    fn a_moved_length_scale_rebuilds_its_own_smooth_as_a_full_build_does() {
        let n = 24;
        let data = Array2::from_shape_fn((n, 4), |(i, column)| {
            let t = i as f64 / (n - 1) as f64;
            [t, (0.35 * i as f64).sin(), (i % 3) as f64, t * t][column]
        });
        let mut surface = matern(&[0, 1], 6, 0.8);
        if let SmoothBasisSpec::Matern { spec, .. } = &mut surface {
            spec.aniso_log_scales = Some(vec![0.15, -0.15]);
        }
        let rising = SmoothTermSpec {
            shape: ShapeConstraint::MonotoneIncreasing.into(),
            ..smooth("rising", cubic(3, false))
        };
        let bounded = LinearTermSpec { coefficient_min: Some(-0.5), ..linear("bounded", 1) };
        let spec = TermCollectionSpec {
            random_effect_terms: vec![RandomEffectTermSpec::of_factor("group", 2, true)],
            ..model(vec![bounded], vec![smooth("surface", surface), rising])
        };
        let base = build_term_collection_design(data.view(), &spec).expect("design");
        assert!(base.smooth.terms[0].collection_gauge.is_some(), "the model keeps it off the level");
        let frozen = freeze_term_collection_from_design(&spec, &base).expect("frozen spec");
        let terms = spatial_length_scale_term_indices(&frozen);
        assert_eq!(terms, [0]);

        let moved = SpatialLogKappaCoords { values: array![0.30, -0.20], dims_per_term: vec![2] };
        let mut realizer = FrozenTermCollectionIncrementalRealizer::new(
            data.view(),
            frozen.clone(),
            base.clone(),
        )
        .expect("realizer");
        realizer.apply_log_kappa(&moved, &terms).expect("another length scale");
        let found = realizer.design();
        let moved = moved.apply_tospec(&frozen, &terms).expect("the moved spec");
        let exact = build_term_collection_design(data.view(), &moved).expect("its full build");

        let columns = found.design.to_dense();
        assert_near("design", &columns, &exact.design.to_dense(), 1e-12);
        assert_eq!(found.nullspace_dims, exact.nullspace_dims);
        assert_eq!(found.penalties.len(), exact.penalties.len());
        for (index, (found, exact)) in found.penalties.iter().zip(&exact.penalties).enumerate() {
            assert_eq!(found.col_range, exact.col_range, "penalty {index}");
            assert_near(&format!("penalty {index}"), &found.local, &exact.local, 1e-12);
        }
        for (found, exact) in found.penaltyinfo.iter().zip(&exact.penaltyinfo) {
            assert_eq!(found.termname, exact.termname);
            assert_eq!(found.penalty.source, exact.penalty.source);
            assert_eq!(found.penalty.effective_rank, exact.penalty.effective_rank);
            let ratio = found.penalty.normalization_scale / exact.penalty.normalization_scale;
            assert!((ratio - 1.0).abs() < 1e-12, "{:?}: {ratio}", found.termname);
        }
        let [found, exact] = [found, &exact]
            .map(|design| design.linear_constraints.as_ref().expect("a bound and a shape"));
        assert_near("constraints", &found.a, &exact.a, 1e-12);
        assert!(largest(&(&found.b - &exact.b)) < 1e-12);

        let start = base.design.ncols() - base.smooth.total_smooth_cols();
        let own = &base.smooth.terms[0].coeff_range;
        let own = start + own.start..start + own.end;
        let change = columns - base.design.to_dense();
        for (index, change) in change.columns().into_iter().enumerate() {
            let change = largest(change);
            assert_eq!(change > 1e-8, own.contains(&index), "column {index} moved by {change:e}");
            assert!(own.contains(&index) || change < 1e-12, "column {index}: {change:e}");
        }
    }

    /// The solver takes a penalty's rank and root from its energy factor, so every block has to
    /// carry the factor of its own matrix: in the first build, and again after a move.
    #[test]
    fn a_block_carries_the_factor_of_its_own_matrix_at_every_length_scale() {
        let data = Array2::from_shape_fn((180, 2), |(i, axis)| 2.0 * even(i, axis) - 1.0);
        let spec = model(vec![], vec![smooth("surface", matern(&[0, 1], 30, 1.0))]);
        let blocks = |design: &TermCollectionDesign| {
            design.penalties.iter().map(PenaltySpec::from_blockwise_ref).collect::<Vec<_>>()
        };
        let factors_match = |design: &TermCollectionDesign, at: &str| {
            for (index, block) in design.penalties.iter().enumerate() {
                let Some(PenaltyStructureHint::EnergyFactor { factor, .. }) = &block.structure_hint
                else {
                    panic!("{at}: penalty {index} came without its energy factor");
                };
                let rounding = factor.nrows().max(factor.ncols()) as f64 * f64::EPSILON;
                let what = format!("{at}, the factor of penalty {index}");
                assert_near(&what, &factor.t().dot(factor), &block.local, rounding);
            }
        };
        let design = build_term_collection_design(data.view(), &spec).expect("first build");
        assert!(design.penalties.len() >= 3, "the three operator penalties of a Matérn smooth");
        factors_match(&design, "first build");
        let width = design.design.ncols();
        let ranks = gam_terms::construction::penalty_structural_ranks_at_rounding_band(
            &blocks(&design),
            width,
            "first build",
        )
        .expect("ranks of the first build");

        let mut realizer = FrozenTermCollectionIncrementalRealizer::new(data.view(), spec, design)
            .expect("realizer");
        let terms = spatial_length_scale_term_indices(realizer.spec());
        for log_kappa in [-1.0, 0.5, 1.5] {
            let at = format!("log kappa {log_kappa}");
            let moved = SpatialLogKappaCoords { values: array![log_kappa], dims_per_term: vec![1] };
            realizer.apply_log_kappa(&moved, &terms).expect("another length scale");
            let moved = realizer.design();
            factors_match(moved, &at);
            gam_terms::construction::canonicalize_penalty_specs_at_frozen_ranks(
                &blocks(moved),
                &ranks,
                width,
                &at,
            )
            .unwrap_or_else(|error| panic!("{at}: a rank of the first build is refused: {error}"));
        }
    }

    /// One length scale so far out that the columns of the smooth lie in the span of the level and
    /// the lines, up to rounding, ended a fit (#2959). It is a trial, so it is placed or refused as
    /// a trial, and the search turns back. Any other failure to place a smooth is a defect.
    #[test]
    fn a_length_scale_that_cannot_be_placed_refuses_the_trial_and_not_the_fit_2959() {
        let data = array![[0.0, 0.1], [0.2, 0.0], [0.4, 0.3], [0.6, 0.5], [0.8, 0.7], [1.0, 0.9]];
        let surface = smooth("surface", duchon(4, 0.9));
        let mut search = Search::of(&data, &model(vec![], vec![surface]));
        assert!(search.design.smooth.terms[0].collection_gauge.is_some(), "there is a gauge");
        let mut theta = search.theta.clone();
        search.cache.ensure_theta(&theta).expect("the first length scale has its place");
        theta[search.rho_dim] = -18.26917481547663;
        let outside = "smooth orthogonality residual too large";
        match search.cache.ensure_theta(&theta) {
            Ok(()) => {}
            Err(EstimationError::TrialPointRefused { reason }) => {
                assert!(reason.contains(outside), "{reason}");
            }
            Err(error) => panic!("the trial ended the fit: {error:?}"),
        }

        use gam_terms::basis::BasisError::{CollectionGaugeNotOrthogonal, InvalidInput};
        let not_orthogonal = CollectionGaugeNotOrthogonal {
            term: "surface".to_string(),
            residual: 0.99,
            tolerance: 1e-8,
        };
        let refused = collection_gauge_placement_error("surface", "psi=-18.269", not_orthogonal);
        assert!(
            matches!(&refused, EstimationError::TrialPointRefused { reason } if reason.contains(outside)),
            "{refused:?}"
        );
        let defect = InvalidInput("a defect".to_string());
        let defect = collection_gauge_placement_error("surface", "psi=-18.269", defect);
        assert!(matches!(defect, EstimationError::InvalidInput(_)), "{defect:?}");
    }

    /// A model at a point `[ρ, ψ]` of the joint search.
    struct Search<'d> {
        data: ArrayView2<'d, f64>,
        design: TermCollectionDesign,
        cache: SingleBlockExactJointDesignCache<'d>,
        rho_dim: usize,
        /// Some strengths, and the length scales of the spec.
        theta: Array1<f64>,
    }

    /// The criterion, its gradient and its Hessian in `[ρ, ψ]`.
    type Outer = (f64, Array1<f64>, Option<Array2<f64>>);

    impl<'d> Search<'d> {
        fn of(data: &'d Array2<f64>, spec: &TermCollectionSpec) -> Self {
            let data = data.view();
            let design = build_term_collection_design(data, spec).expect("design");
            let frozen = freeze_term_collection_from_design(spec, &design).expect("frozen spec");
            let terms = spatial_length_scale_term_indices(&frozen);
            let rho_dim = design.penalties.len();
            let log_kappa =
                SpatialSearchBox::new(data, &[(&frozen, &terms[..])]).expect("a box").start;
            let theta = (0..rho_dim)
                .map(|j| 0.3 - 0.4 * j as f64)
                .chain(log_kappa.as_array().iter().copied())
                .collect();
            let cache = SingleBlockExactJointDesignCache::new(
                data,
                frozen,
                design.clone(),
                terms,
                rho_dim,
                log_kappa.dims_per_term,
            )
            .expect("design cache");
            Self { data, design, cache, rho_dim, theta }
        }

        fn at(
            &mut self,
            theta: &Array1<f64>,
            evaluator: &mut ExternalJointHyperEvaluator<'_>,
            order: OuterEvalOrder,
        ) -> Outer {
            self.cache.ensure_theta(theta).expect("the length scale");
            let directions = try_build_spatial_log_kappa_hyper_dirs(
                self.data,
                self.cache.spec(),
                self.cache.design(),
                &self.cache.spatial_terms,
            )
            .expect("directions")
            .expect("a length scale is searched");
            evaluate_joint_reml_outer_eval_at_theta(
                evaluator,
                self.cache.design(),
                theta,
                directions,
                None,
                order,
                None,
            )
            .expect("the criterion")
        }
    }

    fn evaluator<'y>(
        likelihood: &LikelihoodSpec,
        y: &'y Array1<f64>,
        weights: &'y Array1<f64>,
        design: &TermCollectionDesign,
    ) -> ExternalJointHyperEvaluator<'y> {
        let options = FitOptions {
            compute_inference: false,
            max_iter: 200,
            tol: 1e-12,
            ..FitOptions::default()
        };
        ExternalJointHyperEvaluator::new(
            y.view(),
            weights.view(),
            &design.design,
            Array1::zeros(y.len()).view(),
            &design.penalties,
            &external_opts_for_design(likelihood, design, &options),
            "a search over length scales",
        )
        .expect("evaluator")
    }

    fn assert_same_criterion(what: &str, found: &Outer, exact: &Outer, relative: f64) {
        let near = |part: &str, gap: f64, size: f64| {
            assert!(gap <= relative * (1.0 + size), "{what}: {part} is off by {gap:e} of {size:e}");
        };
        near("the value", (found.0 - exact.0).abs(), exact.0.abs());
        near("the gradient", largest(&(&found.1 - &exact.1)), largest(&exact.1));
        if let Some(found) = &found.2 {
            let exact = exact.2.as_ref().expect("a Hessian to compare with");
            near("the Hessian", largest(&(found - exact)), largest(exact));
        }
    }

    /// 60 rows of three columns, and a response that bends along the first.
    fn wave() -> (Array2<f64>, Array1<f64>) {
        let n = 60;
        let data = Array2::from_shape_fn((n, 3), |(i, axis)| match axis {
            0 => i as f64 / (n - 1) as f64,
            1 => even(i, 0),
            _ => (0.41 * i as f64).sin(),
        });
        let y = Array1::from_shape_fn(n, |i| {
            0.4 + (2.0 * std::f64::consts::PI * data[[i, 0]]).sin()
                + 0.5 * data[[i, 2]]
                + 0.3 * (3.7 * i as f64).sin()
        });
        (data, y)
    }

    /// A bound far from the estimate changes nothing, so the criterion and its derivatives are
    /// those of the model without it, at every order. A bounded fit is assembled in the
    /// transformed frame, where the directions of ψ have to be built as well.
    #[test]
    fn a_slack_bound_leaves_the_joint_derivatives_unchanged() {
        let (data, eta) = wave();
        let weights = Array1::ones(eta.len());
        for (likelihood, y) in [
            (LikelihoodSpec::gaussian_identity(), eta.clone()),
            (LikelihoodSpec::poisson_log(), eta.mapv(|value| value.exp().round())),
        ] {
            let criterion = |coefficient_min: Option<f64>, order: OuterEvalOrder| {
                let slope = LinearTermSpec { coefficient_min, ..linear("slope", 2) };
                let spec = model(vec![slope], vec![smooth("surface", matern(&[0, 1], 8, 0.6))]);
                let mut search = Search::of(&data, &spec);
                assert_eq!(search.design.linear_constraints.is_some(), coefficient_min.is_some());
                let mut evaluator = evaluator(&likelihood, &y, &weights, &search.design);
                search.at(&search.theta.clone(), &mut evaluator, order)
            };
            let free = criterion(None, OuterEvalOrder::ValueGradientHessian);
            for order in [OuterEvalOrder::ValueAndGradient, OuterEvalOrder::ValueGradientHessian] {
                let bounded = criterion(Some(-50.0), order);
                assert_same_criterion(&format!("{likelihood:?}, {order:?}"), &bounded, &free, 1e-7);
            }
        }
    }

    /// A search keeps one evaluator over all its points. What it kept from the last length scale
    /// must not enter at the next one. The slope lies in the smooth's own columns, so the smooth
    /// is made orthogonal to it again at every length scale.
    #[test]
    fn an_evaluator_that_has_moved_agrees_with_a_new_one() {
        let (data, y) = wave();
        let (weights, gaussian) = (Array1::ones(y.len()), LikelihoodSpec::gaussian_identity());
        let surface = smooth("surface", matern(&[0, 1], 8, 0.85));
        let mut search = Search::of(&data, &model(vec![linear("slope", 0)], vec![surface]));
        let mut kept = evaluator(&gaussian, &y, &weights, &search.design);
        for shift in [0.0, 0.3] {
            let mut theta = search.theta.clone();
            theta[search.rho_dim] += shift;
            let found = search.at(&theta, &mut kept, OuterEvalOrder::ValueGradientHessian);
            let mut new = evaluator(&gaussian, &y, &weights, search.cache.design());
            let exact = search.at(&theta, &mut new, OuterEvalOrder::ValueGradientHessian);
            assert!(found.2.is_some(), "a Hessian was asked for");
            assert_same_criterion(&format!("moved by {shift}"), &found, &exact, 1e-9);
        }
    }

    /// Every length scale is built from the model alone, so the ones that were tried before it
    /// don't show in its columns or penalties, to the last bit.
    #[test]
    fn a_trial_does_not_depend_on_the_trials_before_it() {
        let (data, _) = wave();
        for (kind, basis) in [("Matérn", matern(&[0, 1], 9, 0.7)), ("Duchon", duchon(9, 0.7))] {
            let spec = model(vec![], vec![smooth("surface", basis)]);
            let after = |shifts: &[f64]| {
                let mut search = Search::of(&data, &spec);
                for shift in shifts {
                    let mut theta = search.theta.clone();
                    theta[search.rho_dim] += shift;
                    search.cache.ensure_theta(&theta).expect("another length scale");
                }
                let design = search.cache.design();
                let penalties = design.penalties.iter().map(|penalty| penalty.local.clone());
                (design.design.to_dense(), penalties.collect::<Vec<_>>())
            };
            let direct = after(&[0.2]);
            assert_ne!(direct, after(&[]), "{kind}: the length scale moves the smooth");
            assert_eq!(after(&[0.4, -0.3, 0.2]), direct, "{kind}");
        }
    }

    /// `f′(0)` from values at two steps to each side.
    fn slope(at: impl Fn(f64) -> Array2<f64>) -> Array2<f64> {
        let h = 3e-3;
        (at(h) - at(-h)) * (2.0 / (3.0 * h)) - (at(2.0 * h) - at(-2.0 * h)) / (12.0 * h)
    }

    /// `surface` gives up to `curve`, and `volume` to both, what they share. So all three move with
    /// the length scale of `curve`. At every trial the search has the design that a fit at its
    /// length scales is built from, and the derivatives are those of this design and of its
    /// criterion (#4657).
    #[test]
    fn a_smooth_follows_the_length_scale_of_one_it_contains_4657() {
        let (data, y) = wave();
        let smooths = vec![
            smooth("volume", matern(&[0, 1, 2], 10, 0.9)),
            smooth("curve", matern(&[0], 6, 0.5)),
            smooth("surface", matern(&[0, 1], 9, 0.7)),
        ];
        let start = Search::of(&data, &model(vec![], smooths));
        let owners = |search: &Search<'_>, term: usize| {
            let gauge = search.cache.design().smooth.terms[term].collection_gauge.clone();
            gauge.map_or(0, |gauge| gauge.chart.owner_terms.len())
        };
        assert_eq!([owners(&start, 0), owners(&start, 1), owners(&start, 2)], [2, 0, 1]);
        let first_psi = start.rho_dim;
        let axes = start.theta.len() - first_psi;
        assert!(axes >= 3, "each smooth has a length scale");
        let away = Array1::from_shape_fn(axes, |axis| 0.12 - 0.09 * axis as f64);
        let theta = {
            let mut theta = start.theta.clone();
            theta.slice_mut(s![first_psi..]).scaled_add(1.0, &away);
            theta
        };
        let search = std::cell::RefCell::new(start);
        let moved = |axis: usize, step: f64| {
            let mut theta = theta.clone();
            theta[first_psi + axis] += step;
            theta
        };
        let design_at = |axis: usize, step: f64| {
            let mut search = search.borrow_mut();
            search.cache.ensure_theta(&moved(axis, step)).expect("the length scales");
            search.cache.design().design.to_dense()
        };
        let derivative_at = |axis: usize, step: f64, one: usize, other: Option<usize>| {
            let design = design_at(axis, step);
            let search = search.borrow();
            let cache = &search.cache;
            let (designs, _) = collection_motion(
                search.data,
                cache.spec(),
                cache.design(),
                &cache.spatial_terms,
            )
            .expect("derivatives")
            .expect("every smooth has them");
            let (first, mut out) = (&designs[one], Array2::zeros(design.dim()));
            let which = match other {
                None => PsiDerivative::First(first.axis),
                Some(other) => {
                    assert_eq!(first.group, designs[other].group, "one follows the other");
                    PsiDerivative::Second(first.axis, designs[other].axis)
                }
            };
            let columns = first.operator.row_chunk(which, 0..design.nrows()).expect("rows");
            out.slice_mut(s![.., first.columns.clone()]).assign(&columns);
            out
        };

        let searched = design_at(0, 0.0);
        let rebuilt = build_term_collection_design(data.view(), search.borrow().cache.spec());
        let rebuilt = rebuilt.expect("the design at these length scales").design.to_dense();
        assert_near("the design of the trial", &searched, &rebuilt, 1e-10);
        for one in 0..axes {
            let first = derivative_at(0, 0.0, one, None);
            assert_near("a first derivative", &first, &slope(|h| design_at(one, h)), 1e-6);
            for other in 0..axes {
                let second = derivative_at(0, 0.0, one, Some(other));
                let exact = slope(|h| derivative_at(other, h, one, None));
                assert_near("a second derivative", &second, &exact, 1e-6);
            }
        }

        let (weights, gaussian) = (Array1::ones(y.len()), LikelihoodSpec::gaussian_identity());
        let outer_at = |axis: usize, step: f64| {
            let mut search = search.borrow_mut();
            let mut evaluator = evaluator(&gaussian, &y, &weights, &search.design);
            search.at(&moved(axis, step), &mut evaluator, OuterEvalOrder::ValueGradientHessian)
        };
        let (_, gradient, hessian) = outer_at(0, 0.0);
        let hessian = hessian.expect("a Hessian was asked for");
        for axis in 0..axes {
            let value = slope(|h| Array2::from_elem((1, 1), outer_at(axis, h).0))[[0, 0]];
            let gap = (gradient[first_psi + axis] - value).abs();
            assert!(gap <= 1e-6 * (1.0 + largest(&gradient)), "the gradient is off by {gap:e}");
            let row = slope(|h| outer_at(axis, h).1.insert_axis(Axis(0)));
            let gap = largest(&(&hessian.row(first_psi + axis) - &row.row(0)));
            assert!(gap <= 1e-5 * (1.0 + largest(&hessian)), "the Hessian is off by {gap:e}");
        }
    }

    /// A trial that is refused at the second smooth has already moved the first. The next one
    /// starts from that and still has its own design (#4657).
    #[test]
    fn a_refused_trial_leaves_no_trace_in_the_next_4657() {
        let (data, _) = wave();
        let smooths = vec![
            smooth("curve", matern(&[0], 6, 0.5)),
            smooth("surface", matern(&[0, 1], 9, 0.7)),
        ];
        let mut search = Search::of(&data, &model(vec![], smooths));
        let theta = search.theta.clone();
        search.cache.ensure_theta(&theta).expect("the length scales");
        let before = search.cache.design().design.to_dense();
        let mut refused = theta.clone();
        refused[search.rho_dim] += 0.4;
        let last = refused.len() - 1;
        refused[last] = f64::NAN;
        assert!(search.cache.ensure_theta(&refused).is_err(), "there is no such length scale");
        assert!(search.cache.ensure_theta(&refused).is_err(), "nor on a second try");
        search.cache.ensure_theta(&theta).expect("the length scales");
        assert_near("the design", &search.cache.design().design.to_dense(), &before, 1e-10);
    }

    /// The strengths a search starts from lie in the range its caller derived: a number outside
    /// goes to the nearer end, and one that isn't finite to the middle (#2902).
    #[test]
    fn a_search_starts_inside_the_range_of_its_strengths_2902() {
        let start = SpatialLogKappaCoords { values: array![0.5], dims_per_term: vec![1] };
        let setup = ExactJointHyperSetup::new(
            array![f64::NEG_INFINITY, 0.25, 40.0],
            array![-30.0, -30.0, -30.0],
            array![10.0, 10.0, 10.0],
            SpatialSearchBox { start, lower: array![-2.0], upper: array![2.0] },
        );
        assert_eq!(setup.theta0(), array![-10.0, 0.25, 10.0, 0.5]);
    }
}
