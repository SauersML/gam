#![cfg(test)]
//! The rigid survival rows' tiles of `J · F` against a double-double
//! reference, on every storage a design can have. A sparse design forms each entry by
//! a row product and a gauged operator forms `X·(T·F)`, so the gate is accuracy, not
//! equal bits.

use super::*;
use faer::sparse::{SparseColMat, Triplet};
use gam_linalg::matrix::{
    BlockDesignOperator, CoefficientTransformOperator, DenseDesignMatrix, DesignBlock,
};
use ndarray::{Array1, Array2};
use std::sync::Arc;

const N_ROWS: usize = 1_000;
const TIME_COLS: usize = 5;
const MARGINAL_COLS: usize = 7;
const SLOPE_COLS: usize = 4;
const GAUGE_RANK: usize = 3;
const FACTOR_RANK: usize = 6;

fn noise(i: usize, j: usize, salt: f64) -> f64 {
    ((i as f64 * 12.9898 + j as f64 * 78.233 + salt).sin() * 43758.5453).fract() - 0.5
}

/// A design's exact entries: dense columns `x`, less `q · r` when gauged.
struct DesignSource {
    x: Array2<f64>,
    gauge: Option<(Array2<f64>, Array2<f64>)>,
}

#[derive(Clone, Copy, Debug)]
enum Storage {
    Dense,
    Sparse,
    Gauged,
}

fn source(cols: usize, salt: f64, storage: Storage) -> DesignSource {
    // A quarter of the entries are zero so the sparse storage is sparse.
    let x = Array2::from_shape_fn((N_ROWS, cols), |(i, j)| {
        if (i * 7 + j * 3) % 4 == 0 { 0.0 } else { noise(i, j, salt) }
    });
    let gauge = matches!(storage, Storage::Gauged).then(|| {
        (
            Array2::from_shape_fn((N_ROWS, GAUGE_RANK), |(i, j)| noise(i, j, salt + 0.5)),
            Array2::from_shape_fn((GAUGE_RANK, cols), |(i, j)| noise(i, j, salt + 0.25)),
        )
    });
    DesignSource { x, gauge }
}

fn design(source: &DesignSource, storage: Storage) -> DesignMatrix {
    match storage {
        Storage::Dense => DesignMatrix::from(source.x.clone()),
        Storage::Sparse => {
            let mut triplets = Vec::<Triplet<usize, usize, f64>>::new();
            for ((i, j), &value) in source.x.indexed_iter() {
                if value != 0.0 {
                    triplets.push(Triplet::new(i, j, value));
                }
            }
            let sparse = SparseColMat::try_new_from_triplets(N_ROWS, source.x.ncols(), &triplets)
                .expect("assemble sparse design");
            DesignMatrix::Sparse(gam_linalg::matrix::SparseDesignMatrix::new(sparse))
        }
        Storage::Gauged => {
            let (q, r) = source.gauge.as_ref().expect("a gauged source carries its gauge");
            // The gauged Duchon shape: a coefficient transform [I; −R] over the
            // stacked block operator [X | Q].
            let stacked = BlockDesignOperator::new(vec![
                DesignBlock::Dense(DenseDesignMatrix::from(source.x.clone())),
                DesignBlock::Dense(DenseDesignMatrix::from(q.clone())),
            ])
            .expect("stacked gauge block");
            let cols = source.x.ncols();
            let mut transform = Array2::<f64>::zeros((cols + GAUGE_RANK, cols));
            for column in 0..cols {
                transform[[column, column]] = 1.0;
                for range_column in 0..GAUGE_RANK {
                    transform[[cols + range_column, column]] = -r[[range_column, column]];
                }
            }
            let operator = CoefficientTransformOperator::new(
                DenseDesignMatrix::from(Arc::new(stacked)),
                transform,
            )
            .expect("gauge coefficient transform");
            DesignMatrix::Dense(DenseDesignMatrix::from(Arc::new(operator)))
        }
    }
}

struct Fixture {
    rows: RigidRows<STATIC_SLOPE_PRIMARIES, StaticSlopeGeometry>,
    time: [DesignSource; 3],
    marginal: DesignSource,
    slope: DesignSource,
    factor: Array2<f64>,
}

fn fixture(time_storage: Storage, covariate_storage: Storage) -> Fixture {
    let time = [
        source(TIME_COLS, 1.0, time_storage),
        source(TIME_COLS, 2.0, time_storage),
        source(TIME_COLS, 3.0, time_storage),
    ];
    let marginal = source(MARGINAL_COLS, 4.0, covariate_storage);
    let slope = source(SLOPE_COLS, 5.0, covariate_storage);
    let n = N_ROWS;
    let family = SurvivalMarginalSlopeFamily {
        jeffreys_armed: true,
        latent_law: None,
        n,
        entry_at_origin: Arc::new(Array1::from_elem(n, false)),
        event: Arc::new(Array1::from_shape_fn(n, |r| ((r % 3 == 0) as u8) as f64)),
        weights: Arc::new(Array1::from_shape_fn(n, |r| 0.7 + 0.5 * ((r % 5) as f64) / 5.0)),
        z: Arc::new(Array2::from_shape_fn((n, 1), |(r, _)| ((r as f64) * 0.37).sin() * 1.1)),
        score_covariance: ScoreCovarianceField::pooled(
            MarginalSlopeCovariance::diagonal(ndarray::array![1.0])
                .expect("a 1x1 unit latent-score covariance"),
        ),
        gaussian_frailty_sd: None,
        family_hyper: SurvivalMarginalSlopeFamilyHyperState::default(),
        derivative_guard: 1e-8,
        design_entry: design(&time[0], time_storage),
        design_exit: design(&time[1], time_storage),
        design_derivative_exit: design(&time[2], time_storage),
        offset_entry: Arc::new(Array1::from_shape_fn(n, |r| 0.05 * (r as f64).sin() - 0.2)),
        offset_exit: Arc::new(Array1::from_shape_fn(n, |r| 0.15 - 0.03 * (r as f64).cos())),
        derivative_offset_exit: Arc::new(Array1::from_elem(n, 1.0)),
        marginal_design: design(&marginal, covariate_storage),
        slope_layout: design(&slope, covariate_storage).into(),
        score_warp: None,
        link_dev: None,
        time_linear_constraints: None,
        time_wiggle_knots: None,
        time_wiggle_degree: None,
        time_wiggle_ncols: 0,
        intercept_warm_starts: None,
    };
    let beta_marginal = Array1::from_shape_fn(MARGINAL_COLS, |j| 0.03 * (j as f64) - 0.08);
    let beta_slope = Array1::from_shape_fn(SLOPE_COLS, |j| 0.05 - 0.04 * (j as f64));
    let block_states = vec![
        ParameterBlockState {
            beta: Array1::from_shape_fn(TIME_COLS, |j| 0.1 + 0.02 * (j as f64)),
            eta: Array1::zeros(n),
        },
        ParameterBlockState {
            eta: family.marginal_design.dot(&beta_marginal),
            beta: beta_marginal,
        },
        ParameterBlockState {
            eta: family
                .slope_layout
                .static_coefficient_design()
                .expect("static slope design")
                .dot(&beta_slope),
            beta: beta_slope,
        },
    ];
    let rows = RigidRows::<STATIC_SLOPE_PRIMARIES, StaticSlopeGeometry>::new(&family, &block_states);
    let p = rows.channels.coefficient_count();
    assert_eq!(p, TIME_COLS + MARGINAL_COLS + SLOPE_COLS);
    let factor = Array2::from_shape_fn((p, FACTOR_RANK), |(k, c)| noise(k, c, 9.0) * 2.0);
    Fixture {
        rows,
        time,
        marginal,
        slope,
        factor,
    }
}

/// `J · F` over all rows, one tile of 256 rows after the other.
fn tiled_jf(fixture: &Fixture) -> Array2<f64> {
    let mut jf = Array2::<f64>::zeros((N_ROWS, STATIC_SLOPE_PRIMARIES * FACTOR_RANK));
    for start in (0..N_ROWS).step_by(256) {
        let end = (start + 256).min(N_ROWS);
        let channels = &fixture.rows.channels;
        let primaries = channels.at_primaries(&channels.design_rows(&(start..end)), &fixture.factor);
        for (primary, tile) in primaries.iter().enumerate() {
            let columns = primary * FACTOR_RANK..(primary + 1) * FACTOR_RANK;
            jf.slice_mut(s![start..end, columns]).assign(tile);
        }
    }
    jf
}

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let b_part = sum - a;
    (sum, (a - (sum - b_part)) + (b - b_part))
}

fn two_product(a: f64, b: f64) -> (f64, f64) {
    let product = a * b;
    (product, a.mul_add(b, -product))
}

/// Double-double `J · F` and its entrywise term mass, from the designs' exact
/// entries (a gauged entry is `x − q·r`, expanded rather than rounded).
fn reference_jf(fixture: &Fixture) -> (Array2<f64>, Array2<f64>) {
    let p_time = TIME_COLS;
    let f = &fixture.factor;
    let mut exact = Array2::<f64>::zeros((N_ROWS, STATIC_SLOPE_PRIMARIES * FACTOR_RANK));
    let mut mass = Array2::<f64>::zeros(exact.dim());
    for row in 0..N_ROWS {
        for c in 0..FACTOR_RANK {
            for primary in 0..STATIC_SLOPE_PRIMARIES {
                // Each term as an unevaluated sum high + low that equals the
                // exact product: FMA recovers a product's rounding error, and a
                // three-factor product carries the first product's error along.
                let mut terms: Vec<(f64, f64)> = Vec::new();
                let push_design = |source: &DesignSource, offset: usize, terms: &mut Vec<(f64, f64)>| {
                    for k in 0..source.x.ncols() {
                        let weight = f[[offset + k, c]];
                        terms.push(two_product(source.x[[row, k]], weight));
                        if let Some((q, r)) = &source.gauge {
                            for l in 0..GAUGE_RANK {
                                let (inner, inner_error) = two_product(q[[row, l]], r[[l, k]]);
                                let (outer, outer_error) = two_product(inner, weight);
                                terms.push((-outer, -(outer_error + inner_error * weight)));
                            }
                        }
                    }
                };
                match primary {
                    PRIMARY_Q0 | PRIMARY_Q1 | PRIMARY_QD1 => {
                        let time = match primary {
                            PRIMARY_Q0 => &fixture.time[0],
                            PRIMARY_Q1 => &fixture.time[1],
                            _ => &fixture.time[2],
                        };
                        push_design(time, 0, &mut terms);
                        if primary != PRIMARY_QD1 {
                            push_design(&fixture.marginal, p_time, &mut terms);
                        }
                    }
                    _ => push_design(&fixture.slope, p_time + MARGINAL_COLS, &mut terms),
                }
                let (mut high, mut low) = (0.0_f64, 0.0_f64);
                let mut absolute = 0.0_f64;
                for &(term, term_error) in &terms {
                    let (sum, error) = two_sum(high, term);
                    let (renormalized, rest) = two_sum(sum, low + error + term_error);
                    high = renormalized;
                    low = rest;
                    absolute += term.abs();
                }
                exact[[row, primary * FACTOR_RANK + c]] = high + low;
                mass[[row, primary * FACTOR_RANK + c]] = absolute;
            }
        }
    }
    (exact, mass)
}

fn worst_scaled_error(jf: &Array2<f64>, exact: &Array2<f64>, mass: &Array2<f64>) -> f64 {
    let mut worst = 0.0_f64;
    for ((value, reference), scale) in jf.iter().zip(exact.iter()).zip(mass.iter()) {
        if *scale > 0.0 {
            worst = worst.max((value - reference).abs() / scale);
        }
    }
    worst
}

/// The rows' steps along one factor column after the other.
fn steps_jf(fixture: &Fixture) -> Array2<f64> {
    let mut jf = Array2::<f64>::zeros((N_ROWS, STATIC_SLOPE_PRIMARIES * FACTOR_RANK));
    for (c, column) in fixture.factor.columns().into_iter().enumerate() {
        let steps = fixture.rows.channels.steps::<STATIC_SLOPE_PRIMARIES>(&column.to_owned());
        for (row, step) in steps.expect("a direction over all coefficients").iter().enumerate() {
            for (primary, value) in step.iter().enumerate() {
                jf[[row, primary * FACTOR_RANK + c]] = *value;
            }
        }
    }
    jf
}

/// The product with each row's whole Jacobian.
fn jacobian_jf(fixture: &Fixture) -> Array2<f64> {
    let mut jf = Array2::<f64>::zeros((N_ROWS, STATIC_SLOPE_PRIMARIES * FACTOR_RANK));
    for (row, mut line) in jf.rows_mut().into_iter().enumerate() {
        let jacobian = fixture.rows.channels.jacobian::<STATIC_SLOPE_PRIMARIES>(row);
        for (slot, value) in line.iter_mut().zip(&jacobian.dot(&fixture.factor)) {
            *slot = *value;
        }
    }
    jf
}

/// Each entry's error, scaled by its term mass, is inside the `γ_m` bound of the longest
/// sum: a gauged entry's `(1 + GAUGE_RANK)·cols` products per design, two designs, each
/// product of three doubles.
#[test]
fn tiles_steps_and_jacobians_are_accurate_on_every_storage_2337() {
    let terms = (3 + 2 * (1 + GAUGE_RANK) * MARGINAL_COLS) as f64;
    let unit = terms * f64::EPSILON / 2.0;
    let gamma_bound = unit / (1.0 - unit);
    for (time_storage, covariate_storage) in [
        (Storage::Dense, Storage::Dense),
        (Storage::Sparse, Storage::Gauged),
        (Storage::Dense, Storage::Gauged),
        (Storage::Sparse, Storage::Sparse),
    ] {
        let fixture = fixture(time_storage, covariate_storage);
        let (exact, mass) = reference_jf(&fixture);
        let routes = [
            ("tile", tiled_jf(&fixture)),
            ("steps", steps_jf(&fixture)),
            ("jacobian", jacobian_jf(&fixture)),
        ];
        for (route, jf) in routes {
            let worst = worst_scaled_error(&jf, &exact, &mass);
            assert!(
                worst <= gamma_bound,
                "time {time_storage:?}, covariates {covariate_storage:?}, {route}: worst scaled \
                 error {worst:e} exceeds {gamma_bound:e}"
            );
        }
    }
}
