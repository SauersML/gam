//! Which reductions the canonicalizer makes for multi-channel families, and when
//! the converged mode refuses one.

use std::ops::Range;
use std::sync::Arc;

use gam_custom_family::identifiability::canonical::{
    CanonicalSpecs, canonicalize_for_identifiability_with_operating_scalars,
    check_converged_identifiability,
};
use gam_problem::test_support::{spec_from_dense, spec_from_dense_with_priority};
use gam_problem::{
    AdditiveBlockJacobian, BlockEffectiveJacobian, CoefficientCoordinate, CustomFamilyError,
    FamilyLinearizationState, ParameterBlockSpec, PenaltyMatrix,
};
use ndarray::{Array1, Array2, Axis, s};

const ROWS: usize = 64;

#[derive(Clone, Copy, PartialEq)]
enum Point {
    Pilot,
    Mode,
}

/// A two-channel callback with one Jacobian (channel-major) per operating point.
struct TwoChannels {
    pilot: Array2<f64>,
    mode: Array2<f64>,
}

impl BlockEffectiveJacobian for TwoChannels {
    fn effective_jacobian_rows(
        &self,
        state: &FamilyLinearizationState<'_>,
        rows: Range<usize>,
    ) -> Result<Array2<f64>, String> {
        let point = state
            .family_scalars
            .as_ref()
            .and_then(|scalars| scalars.downcast_ref::<Point>())
            .ok_or("the fixture Jacobian needs an operating point")?;
        let full = if *point == Point::Pilot { &self.pilot } else { &self.mode };
        let kept: Vec<usize> = (0..2 * ROWS).filter(|row| rows.contains(&(row % ROWS))).collect();
        Ok(full.select(Axis(0), &kept))
    }

    fn n_outputs(&self) -> usize {
        2
    }
}

/// A block whose columns are the same on both channels.
fn two_channel_block(
    index: usize,
    pilot: Array2<f64>,
    mode: Array2<f64>,
    gauge_priority: u8,
) -> ParameterBlockSpec {
    let mut spec =
        spec_from_dense_with_priority(&format!("surface_{index}"), pilot.clone(), gauge_priority);
    let twice = |columns: &Array2<f64>| {
        ndarray::concatenate(Axis(0), &[columns.view(), columns.view()]).expect("equal widths")
    };
    spec.jacobian_callback = Some(Arc::new(TwoChannels {
        pilot: twice(&pilot),
        mode: twice(&mode),
    }));
    spec
}

/// Linear combinations of six orthogonal row segments, one per entry.
fn columns(recipes: &[&[(usize, f64)]]) -> Array2<f64> {
    let starts = [0, 16, 24, 28, 30, 31, 63];
    Array2::from_shape_fn((ROWS, recipes.len()), |(row, column)| {
        recipes[column]
            .iter()
            .filter(|(segment, _)| (starts[*segment]..starts[segment + 1]).contains(&row))
            .map(|(_, weight)| weight)
            .sum()
    })
}

fn canonicalize(
    specs: &[ParameterBlockSpec],
    coordinates: &[CoefficientCoordinate],
) -> CanonicalSpecs {
    canonicalize_for_identifiability_with_operating_scalars(
        specs,
        coordinates,
        Some(Arc::new(Point::Pilot)),
        &[],
    )
    .expect("the pilot canonicalizes")
}

fn check_mode(
    specs: &[ParameterBlockSpec],
    canonical: &CanonicalSpecs,
) -> Result<(), CustomFamilyError> {
    check_converged_identifiability(
        specs,
        canonical,
        &[],
        &FamilyLinearizationState {
            beta: &[],
            family_scalars: Some(Arc::new(Point::Mode)),
            probit_frailty_scale: 1.0,
        },
    )
}

fn widths(canonical: &CanonicalSpecs) -> Vec<usize> {
    canonical.reduced_specs.iter().map(|spec| spec.design.ncols()).collect()
}

fn drops(canonical: &CanonicalSpecs) -> Vec<(&str, usize)> {
    let dropped = canonical.audit.dropped_columns.iter();
    dropped.map(|dropped| (dropped.block.as_str(), dropped.column)).collect()
}

fn assert_refused(result: Result<(), CustomFamilyError>) {
    assert!(matches!(result, Err(CustomFamilyError::Optimization { .. })), "{result:?}");
}

/// A zero column in a callback block is geometry the callback does not show, so
/// the family keeps its raw width.
#[test]
fn a_dead_callback_column_keeps_the_raw_width_1590() {
    let x = Array1::linspace(-1.0_f64, 1.0, 128);
    let design = Array2::from_shape_fn((128, 4), |(row, column)| match column {
        0 => 0.0,
        1 => 1.0 + x[row],
        2 => 1.0,
        _ => (2.0 * x[row]).sin(),
    });
    let specs: Vec<_> = (0..2)
        .map(|cause| {
            let mut spec =
                spec_from_dense(&format!("time_cause_{}", cause + 1), design.clone());
            spec.jacobian_callback = Some(Arc::new(AdditiveBlockJacobian {
                design: Arc::new(design.clone()),
                own_output: cause,
                n_family_outputs: 2,
            }));
            spec
        })
        .collect();
    let canonical = canonicalize(&specs, &[CoefficientCoordinate::Spanning; 2]);
    assert_eq!(drops(&canonical), vec![("time_cause_1", 0), ("time_cause_2", 0)]);
    assert_eq!(widths(&canonical), vec![4, 4]);
    let coefficients: Vec<_> = (0..2)
        .map(|cause| Array1::from_shape_fn(4, |column| 0.3 + cause as f64 - 0.2 * column as f64))
        .collect();
    assert_eq!(canonical.gauge.lift_block_betas(&coefficients), coefficients);
}

/// A plain block drives channel 0 only. Here its column equals the callback's
/// rows read observation by observation, but not channel by channel.
#[test]
fn plain_and_multi_channel_blocks_share_observations() {
    let a = Array1::linspace(-1.0_f64, 1.0, ROWS);
    let plain = spec_from_dense("plain", a.clone().insert_axis(Axis(1)));
    let mut full = Array2::<f64>::zeros((2 * ROWS, 1));
    for row in 0..ROWS / 2 {
        full[[row, 0]] = a[2 * row];
        full[[ROWS + row, 0]] = a[2 * row + 1];
    }
    let mut pair = spec_from_dense("pair", full.slice(s![..ROWS, ..]).to_owned());
    pair.jacobian_callback = Some(Arc::new(TwoChannels { pilot: full.clone(), mode: full }));
    let canonical = canonicalize(&[plain, pair], &[CoefficientCoordinate::Spanning; 2]);
    assert_eq!(widths(&canonical), vec![1, 1]);
}

/// A block's flat design is no substitute for a Jacobian that cannot be
/// evaluated: the refusal names the block and the callback's own reason.
#[test]
fn an_unevaluable_jacobian_refuses_4561() {
    let design = columns(&[&[(0, 1.0)], &[(1, 1.0)]]);
    let specs = [two_channel_block(1, design.clone(), design, 100)];
    canonicalize(&specs, &[CoefficientCoordinate::Spanning]);
    let error = canonicalize_for_identifiability_with_operating_scalars(
        &specs,
        &[CoefficientCoordinate::Spanning],
        None,
        &[],
    )
    .expect_err("no operating point");
    let CustomFamilyError::DimensionMismatch { reason } = error else {
        panic!("{error:?}");
    };
    assert!(
        reason.contains("could not evaluate the effective Jacobian of block 'surface_1'")
            && reason.contains("needs an operating point"),
        "{reason}"
    );
}

/// Aliases that a penalty covers are identified, so the fit keeps every column
/// and the mode agrees (#1590, #2627). One relation is inside the first block,
/// the other ties the two blocks at equal priority.
#[test]
fn penalty_covered_aliases_are_kept_1590() {
    let first = columns(&[&[(0, 1.0)], &[(1, 1.0)], &[(2, 1.0)], &[(0, 1.0), (1, 1.0)]]);
    let second =
        columns(&[&[(3, 1.0)], &[(4, 1.0)], &[(5, 1.0)], &[(0, 50.0), (1, 50.0), (2, 50.0)]]);
    let mut specs = [
        two_channel_block(1, first.clone(), 2.0 * &first, 100),
        two_channel_block(2, second.clone(), 0.5 * &second, 100),
    ];
    let unpenalized = canonicalize_for_identifiability_with_operating_scalars(
        &specs,
        &[CoefficientCoordinate::Spanning; 2],
        Some(Arc::new(Point::Pilot)),
        &[],
    );
    assert!(matches!(unpenalized, Err(CustomFamilyError::IdentifiabilityFailure { .. })));
    for spec in &mut specs {
        spec.penalties = vec![PenaltyMatrix::Dense(Array2::eye(4))];
        spec.initial_log_lambdas = Array1::zeros(1);
        spec.nullspace_dims = vec![0];
    }
    let canonical = canonicalize(&specs, &[CoefficientCoordinate::Spanning; 2]);
    assert!(canonical.audit.dropped_columns.is_empty(), "{}", canonical.audit.summary);
    assert_eq!(widths(&canonical), vec![4, 4]);
    check_mode(&specs, &canonical).expect("only the column scales moved");
}

/// A direction the pilot identified and the mode does not, because its weight
/// vanishes or because it turns into a copy of another block's (#2627).
#[test]
fn a_direction_lost_at_the_mode_refuses_2627() {
    let first = columns(&[&[(0, 1.0)], &[(1, 1.0)]]);
    let pilot = columns(&[&[(2, 1.0)], &[(3, 1.0)]]);
    for mode in [columns(&[&[(2, 1.0)], &[]]), columns(&[&[(2, 1.0)], &[(0, 1.0)]])] {
        let specs = [
            two_channel_block(1, first.clone(), first.clone(), 100),
            two_channel_block(2, pilot.clone(), mode, 100),
        ];
        let canonical = canonicalize(&specs, &[CoefficientCoordinate::Spanning; 2]);
        assert!(canonical.audit.dropped_columns.is_empty());
        assert_refused(check_mode(&specs, &canonical));
    }
}

/// The mode is judged on the columns the fit ran, not on which column would be
/// dropped there (#2627). The pilot drops `b`, a copy of `e0`. At the mode `b`
/// is `e3`. While `c = e0 + e3` still carries `e3`, the fit lost nothing. When
/// `c = e0`, the raw rank is the same but the fit never saw `e3`.
#[test]
fn a_moved_alias_refuses_only_if_the_fit_lost_a_direction_2627() {
    let a = columns(&[&[(0, 1.0)], &[(1, 1.0)]]);
    let b = [columns(&[&[(0, 1.0)], &[(2, 1.0)]]), columns(&[&[(3, 1.0)], &[(2, 1.0)]])];
    let c = columns(&[&[(5, 1.0)], &[(4, 1.0)]]);
    for (mode_c, lost) in [
        (columns(&[&[(0, 1.0), (3, 1.0)], &[(4, 1.0)]]), false),
        (columns(&[&[(0, 1.0)], &[(4, 1.0)]]), true),
    ] {
        let specs = [
            two_channel_block(1, a.clone(), a.clone(), 120),
            two_channel_block(2, b[0].clone(), b[1].clone(), 110),
            two_channel_block(3, c.clone(), mode_c, 100),
        ];
        let canonical = canonicalize(&specs, &[CoefficientCoordinate::Spanning; 3]);
        assert_eq!(drops(&canonical), vec![("surface_2", 0)]);
        assert_eq!(widths(&canonical), vec![2, 1, 2]);
        let reduced = canonical.reduced_specs[1]
            .effective_jacobian_at(
                "reduced callback",
                &FamilyLinearizationState {
                    beta: &[],
                    family_scalars: Some(Arc::new(Point::Pilot)),
                    probit_frailty_scale: 1.0,
                },
            )
            .expect("the reduced callback evaluates");
        assert_eq!(reduced.slice(s![..ROWS, 0]), b[0].column(1));
        let verdict = check_mode(&specs, &canonical);
        if lost { assert_refused(verdict) } else { verdict.expect("nothing was lost") }
    }
}

/// A direction that appears at the mode is one a reduced fit never saw, and one
/// that a fit in raw coordinates ran all along (#3304).
#[test]
fn a_direction_found_at_the_mode_refuses_only_a_reduced_fit_3304() {
    let first = columns(&[&[(0, 1.0)], &[(1, 1.0)]]);
    let specs = [
        two_channel_block(1, first.clone(), first, 110),
        two_channel_block(
            2,
            columns(&[&[(2, 1.0)], &[(0, 1.0)]]),
            columns(&[&[(2, 1.0)], &[(3, 1.0)]]),
            100,
        ),
    ];
    let spanning = CoefficientCoordinate::Spanning;
    let raw = canonicalize(&specs, &[spanning, CoefficientCoordinate::Structural]);
    assert_eq!(widths(&raw), vec![2, 2]);
    check_mode(&specs, &raw).expect("the fit ran the column that appeared");
    let reduced = canonicalize(&specs, &[spanning; 2]);
    assert_eq!(widths(&reduced), vec![2, 1]);
    assert_refused(check_mode(&specs, &reduced));
}

/// A pair on one side of the solver's limit at the pilot and on the other at the
/// mode changed by nothing a step resolves. Losing the difference altogether is a
/// lost direction, and beside a dropped near copy a moved alias is still found.
#[test]
fn crossing_the_solver_s_limit_at_the_mode_is_no_change() {
    let pair = |apart: f64| columns(&[&[(0, 1.0)], &[(0, 1.0), (1, apart)]]);
    let others = columns(&[&[(2, 1.0)], &[(3, 1.0)]]);
    let last = |alias: usize| columns(&[&[(alias, 1.0)], &[(5, 1.0)]]);
    let spanning = [CoefficientCoordinate::Spanning; 3];
    let (below, above) = (4e-8, 8e-8);
    for (pilot, mode, moved, width, refused) in [
        (above, below, false, 2, false),
        (below, above, false, 1, false),
        (above, 0.0, false, 2, true),
        (below, below, true, 1, true),
        (above, below, true, 2, true),
    ] {
        let specs = [
            two_channel_block(1, pair(pilot), pair(mode), 120),
            two_channel_block(2, others.clone(), others.clone(), 110),
            two_channel_block(3, last(2), last(if moved { 4 } else { 2 }), 100),
        ];
        let canonical = canonicalize(&specs, &spanning);
        assert_eq!(widths(&canonical), vec![width, 2, 1], "{}", canonical.audit.summary);
        let verdict = check_mode(&specs, &canonical);
        if refused { assert_refused(verdict) } else { verdict.expect("nothing changed") }
    }
}

/// An exact alias of one column of a pair moves the pair's singular value, and that
/// is no new direction, however close the pair is to the solver's limit at the mode.
/// The third block sets the largest singular value, and so the limit, with the alias
/// or without it. Otherwise the alias would raise the limit with the pair.
#[test]
fn an_alias_beside_a_pair_near_the_limit_adds_nothing_at_the_mode() {
    let pair = |apart: f64| columns(&[&[(0, 1.0)], &[(0, 1.0), (1, apart)]]);
    let copy = |apart: f64| columns(&[&[(0, 1.0), (1, apart)], &[(5, 1.0)]]);
    let bundle = columns(&[&[(2, 1.0)], &[(2, 1.0), (3, 0.1)], &[(2, 1.0), (4, 0.1)]]);
    for step in 0..40 {
        let apart = 5e-8 * 1.02_f64.powi(step);
        let specs = [
            two_channel_block(1, pair(2e-7), pair(apart), 120),
            two_channel_block(2, copy(2e-7), copy(apart), 100),
            two_channel_block(3, bundle.clone(), bundle.clone(), 110),
        ];
        let canonical = canonicalize(&specs, &[CoefficientCoordinate::Spanning; 3]);
        assert_eq!(drops(&canonical), vec![("surface_2", 0)]);
        check_mode(&specs, &canonical).unwrap_or_else(|error| panic!("{apart:e}: {error}"));
    }
}

/// Two equal columns that a penalty tells apart use up one direction of the rows, not
/// two, so a column that turns away from them at the mode is still found.
#[test]
fn a_new_direction_shows_beside_columns_only_a_penalty_tells_apart() {
    let twins = columns(&[&[(0, 1.0)], &[(0, 1.0)]]);
    let mut specs = [
        two_channel_block(1, columns(&[&[(0, 1.0)]]), columns(&[&[(1, 1.0)]]), 100),
        two_channel_block(2, twins.clone(), twins, 120),
    ];
    specs[1].penalties = vec![PenaltyMatrix::Dense(ndarray::array![[1.0, -1.0], [-1.0, 1.0]])];
    specs[1].initial_log_lambdas = Array1::zeros(1);
    specs[1].nullspace_dims = vec![1];
    let canonical = canonicalize(&specs, &[CoefficientCoordinate::Spanning; 2]);
    assert_eq!(drops(&canonical), vec![("surface_1", 0)]);
    assert_refused(check_mode(&specs, &canonical));
}
