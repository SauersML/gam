//! What a measure-jet smooth takes from the geometry of its data: straight functions stay free,
//! the range decides which functions the basis can follow, and neither the knots nor the ranges
//! depend on the unit of the covariates.

use faer::Side;
use gam_data::{ColumnKindTag, DataSchema, EncodedDataset, SchemaColumn};
use gam_linalg::faer_ndarray::{FaerEigh, FaerSvd};
use gam_terms::basis::{
    ActivePenaltyInfo, CenterStrategy, MeasureJetBasisSpec, MeasureJetIdentifiability,
    PenaltySource, build_measure_jet_basis, measure_jet_band, measure_jet_energy_form,
    measure_jet_ln_range_window, measure_jet_quadrature_nodes, realized_measure_jet_length_scale,
    select_centers_by_strategy,
};
use gam_terms::inference::formula_dsl::parse_formula;
use gam_terms::smooth::{
    SmoothBasisSpec, TermCollectionSpec, build_term_collection_design,
    freeze_term_collection_from_design,
};
use gam_terms::term_builder::build_termspec;
use ndarray::{Array1, Array2, Axis, concatenate, s};
use std::f64::consts::TAU;

/// Points that fill the unit cube evenly and without a pattern: on each axis the multiples of
/// another irrational number.
fn points(rows: usize, axes: usize) -> Array2<f64> {
    let steps = [0.618_033_988_749_894_9, 2.0_f64.sqrt(), 3.0_f64.sqrt()];
    Array2::from_shape_fn((rows, axes), |(i, k)| ((i as f64 + 0.5) * steps[k]).fract())
}

fn with_constant(columns: &Array2<f64>) -> Array2<f64> {
    let constant = Array2::<f64>::ones((columns.nrows(), 1));
    concatenate(Axis(1), &[constant.view(), columns.view()]).expect("columns of one length")
}

/// The part of `target` that no combination of the columns gives, as a share of `target`.
fn missed(columns: &Array2<f64>, target: &Array1<f64>) -> f64 {
    let (directions, sizes, _) = columns.svd(true, false).expect("an SVD");
    let directions = directions.expect("directions");
    let mut rest = target.clone();
    for (direction, size) in directions.columns().into_iter().zip(&sizes) {
        if *size > 1e-12 * sizes[0] {
            let along = direction.dot(&rest);
            rest.scaled_add(-along, &direction);
        }
    }
    (rest.dot(&rest) / target.dot(target)).sqrt()
}

fn spec(num_centers: usize) -> MeasureJetBasisSpec {
    MeasureJetBasisSpec {
        center_strategy: CenterStrategy::FarthestPoint { num_centers },
        identifiability: MeasureJetIdentifiability::CenterSumToZero,
        ..MeasureJetBasisSpec::default()
    }
}

/// The range that a term gets when it names none.
fn auto_range(data: &Array2<f64>, num_centers: usize) -> f64 {
    let centers = select_centers_by_strategy(data.view(), &spec(num_centers).center_strategy);
    let centers = centers.expect("centers");
    let (nodes, _) = measure_jet_quadrature_nodes(data.view(), centers.view()).expect("nodes");
    realized_measure_jet_length_scale(nodes.view(), 0.0).expect("a range")
}

/// The model `y ~ term` for data in columns `x0`, `x1`, ...
fn collection(data: &Array2<f64>, term: &str) -> TermCollectionSpec {
    let headers: Vec<String> = (0..data.ncols()).map(|k| format!("x{k}")).collect();
    let column = |name: &String| SchemaColumn {
        name: name.clone(),
        kind: ColumnKindTag::Continuous,
        levels: vec![],
    };
    let table = EncodedDataset {
        values: data.clone(),
        schema: DataSchema { columns: headers.iter().map(column).collect() },
        column_kinds: vec![ColumnKindTag::Continuous; headers.len()],
        headers,
    };
    let formula = parse_formula(&format!("y ~ {term}")).expect("a formula");
    build_termspec(&formula.terms, &table, &table.column_map(), &mut Vec::new()).expect("a term")
}

fn measure_jet(spec: &mut TermCollectionSpec) -> &mut MeasureJetBasisSpec {
    match &mut spec.smooth_terms[0].basis {
        SmoothBasisSpec::MeasureJet { spec, .. } => spec,
        _ => panic!("the term is not a measure-jet smooth"),
    }
}

#[test]
fn straight_functions_have_no_energy_in_any_layout_2751() {
    let scattered = 3.4 * (points(16, 2) - 0.5);
    let mut squashed = scattered.clone();
    squashed.column_mut(1).mapv_inplace(|y| 0.1 * y);
    let masses = Array1::from_elem(16, 1.0 / 16.0);
    for (layout, centers, scales) in
        [("scattered", &scattered, 3), ("squashed", &squashed, 3), ("one scale", &scattered, 1)]
    {
        let band = measure_jet_band(centers.view(), scales).expect("scales");
        let form = measure_jet_energy_form(centers.view(), masses.view(), &band, 1.0, 1.0);
        let form = form.expect("an energy");
        let straight = with_constant(centers);
        let energies = straight.t().dot(&form).dot(&straight);
        let length = |values: &Array1<f64>| values.dot(values).sqrt();
        let size = length(&form.iter().copied().collect());
        for ((i, j), energy) in energies.indexed_iter() {
            let [a, b] = [i, j].map(|k| length(&straight.column(k).to_owned()));
            assert!(energy.abs() <= 1e-12 * size * a * b, "{layout}, ({i}, {j}): {energy:e}");
        }
    }
}

#[test]
fn the_basis_leaves_straight_functions_free_2751() {
    for axes in 1..=3 {
        let data = points(1200, axes);
        let spec = MeasureJetBasisSpec { double_penalty: false, multiscale: false, ..spec(16) };
        let basis = build_measure_jet_basis(data.view(), &spec).expect("a basis");
        let energy = &basis.active_penalties[0];
        let free = energy.info.structural_null_frame.as_ref().expect("the free directions");
        assert_eq!((free.ncols(), energy.nullity), (axes + 1, axes + 1));
        let free = basis.design.to_dense().dot(free);
        let straight = with_constant(&data);
        for (columns, targets) in [(&straight, &free), (&free, &straight)] {
            for target in targets.columns() {
                let share = missed(columns, &target.to_owned());
                assert!(share <= 1e-10, "{axes} axes: {share:e} of a function is missing");
            }
        }
    }
}

/// A model takes the constant out of each smooth. It once took a slope with it, and the fit of a
/// plane was turned by 45 degrees.
#[test]
fn a_centered_term_keeps_every_slope_free_2751() {
    for (axes, term) in [(2, "mjs(x0, x1, centers=16)"), (3, "mjs(x0, x1, x2, centers=16)")] {
        let data = points(800, axes);
        let design = build_term_collection_design(data.view(), &collection(&data, term));
        let design = design.expect("a design");
        let mut sources = design.penaltyinfo.iter().map(|info| &info.penalty.source);
        let main = sources.position(|source| *source == PenaltySource::Primary);
        let energy = &design.penalties[main.expect("the energy")];
        let (values, directions) = energy.local.eigh(Side::Lower).expect("eigenvalues");
        assert!(
            values[axes - 1].abs() <= 1e-10 * values[values.len() - 1],
            "`{term}` has fewer than {axes} free directions: {values:.1e}"
        );
        let columns = design.design.to_dense().slice_move(s![.., energy.col_range.clone()]);
        let free = with_constant(&columns.dot(&directions.slice(s![.., ..axes])));
        for (axis, slope) in data.columns().into_iter().enumerate() {
            let share = missed(&free, &slope.to_owned());
            assert!(share <= 1e-8, "`{term}`: {share:e} of the slope in x{axis} is penalized");
        }
    }
}

/// Smoothing only shrinks what the basis can follow, so it cannot stand in for the range. The
/// data lie on a curve in space. The long range may have fewer columns, where rounding leaves
/// a direction unresolved, but not more.
#[test]
fn a_longer_range_follows_what_a_short_one_misses_2761() {
    let along = points(1200, 1).column(0).to_owned();
    let data = Array2::from_shape_fn((1200, 3), |(i, k)| {
        let t = along[i];
        [t, 0.45 * (TAU * t).sin(), 0.45 * t.powi(3)][k]
    });
    let truth = along.mapv(|t| (3.0 * TAU * t).sin() + 0.4 * (TAU * t).cos());
    let size = (truth.dot(&truth) / 1200.0).sqrt();
    let short = auto_range(&data, 16);
    let [(error, columns), (error_of_long, columns_of_long)] =
        [short, 8.0 * short].map(|length_scale| {
            let spec = MeasureJetBasisSpec { length_scale, ..spec(16) };
            let basis = build_measure_jet_basis(data.view(), &spec).expect("a basis");
            let design = basis.design.to_dense();
            (size * missed(&with_constant(&design), &truth), design.ncols())
        });
    assert!(columns_of_long <= columns, "{columns_of_long} columns against {columns}");
    // Twice the error that noise of 0.1 leaves in a fit with as many columns.
    let noise = 0.2 * (columns as f64 / 1200.0).sqrt();
    assert!(error > noise, "the short range misses {error:e} only");
    assert!(100.0 * error_of_long < error, "{error_of_long:e} against {error:e}");
}

/// The search for the range builds the term again at each step, and ends with an error when its
/// penalties are not those that the model started with.
#[test]
fn a_term_has_the_same_penalties_at_every_range_2761_3884() {
    fn listed<'a>(all: impl Iterator<Item = &'a ActivePenaltyInfo>) -> Vec<(usize, PenaltySource)> {
        let mut listed: Vec<_> = all.map(|one| (one.original_index, one.source.clone())).collect();
        listed.sort_by_key(|(index, _)| *index);
        listed
    }
    let data = Array2::from_shape_fn((200, 1), |(i, _)| i as f64 / 199.0);
    let mut spec = collection(&data, "s(x0, bs=\"mjs\")");
    let design = build_term_collection_design(data.view(), &spec).expect("a design");
    let first = listed(design.penaltyinfo.iter().map(|info| &info.penalty));
    assert_eq!(first.len(), design.penalties.len());
    let mut frozen = freeze_term_collection_from_design(&spec, &design).expect("a frozen term");
    let frozen = measure_jet(&mut frozen).clone();
    for factor in [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0] {
        let length_scale = factor * frozen.length_scale;
        let step = MeasureJetBasisSpec { length_scale, ..frozen.clone() };
        let basis = build_measure_jet_basis(data.view(), &step).expect("a basis");
        let here = listed(basis.active_penalties.iter().map(|penalty| &penalty.info));
        assert_eq!(here, first, "the fitted term at {factor} times its range");
        if (0.5..=16.0).contains(&factor) {
            measure_jet(&mut spec).length_scale = length_scale;
            let design = build_term_collection_design(data.view(), &spec).expect("a design");
            let here = listed(design.penaltyinfo.iter().map(|info| &info.penalty));
            assert_eq!(here, first, "a new term at {factor} times the range");
        }
    }
}

/// Knots are chosen, and ranges searched, by the distances between the data. A tolerance of 1e-9
/// in squared units and a window with fixed ends made both depend on the unit.
#[test]
fn knots_and_ranges_follow_the_unit_of_the_data_2750() {
    let line = Array2::from_shape_fn((240, 1), |(i, _)| {
        let t = i as f64 / 239.0;
        t + 0.04 * (7.0 * t).sin()
    });
    let spiral = Array2::from_shape_fn((180, 2), |(i, k)| {
        let t = i as f64 / 179.0;
        (0.3 + 0.7 * t) * if k == 0 { (TAU * t).cos() } else { (TAU * t).sin() }
    });
    for (shape, data, count) in [("line", line, 40), ("spiral", spiral, 24)] {
        let measured = |unit: f64| {
            let (data, spec) = (unit * &data, spec(count));
            let knots = select_centers_by_strategy(data.view(), &spec.center_strategy);
            let (low, high) = measure_jet_ln_range_window(data.view(), &spec).expect("a window");
            (knots.expect("knots") / unit, [low, high])
        };
        let (knots, window) = measured(1.0);
        // The search starts at its lower end, and goes past the size of the data, below 3 (#2761).
        let start = auto_range(&data, count).ln();
        assert!((start - window[0]).abs() <= 1e-12, "{shape}: {start} and {window:?}");
        assert!(window[1] > 3.0_f64.ln(), "{shape}: {window:?}");
        for unit in [1e-4, 1e-3, 0.25, 8.0, 1e3, 1e4_f64] {
            let (moved, ends) = measured(unit);
            assert_eq!(moved.dim(), knots.dim(), "{shape} in units of {unit}");
            let gaps = &moved - &knots;
            assert!(gaps.iter().all(|gap| gap.abs() <= 2e-12), "{shape} in units of {unit}");
            for (end, before) in ends.iter().zip(&window) {
                let gap = end - before - unit.ln();
                assert!(gap.abs() <= 1e-11, "{shape} in units of {unit}: {ends:?}, {window:?}");
            }
        }
    }
}

#[test]
fn rows_at_one_place_have_their_knots_there_2750() {
    let data = Array2::from_elem((32, 2), 3.5);
    let knots = select_centers_by_strategy(data.view(), &spec(5).center_strategy).expect("knots");
    assert!(knots.nrows() > 0 && knots.iter().all(|value| *value == 3.5), "{knots}");
}
