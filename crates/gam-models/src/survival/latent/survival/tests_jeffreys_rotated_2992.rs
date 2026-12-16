#![cfg(test)]
//! #2992: both latent families form their Jeffreys axis derivatives in the drift basis.
//!
//! The outer Jeffreys drift reads `{D[e_a]}` only as rows `vec(sym(Uᵀ D[e_a] U))`. A family
//! forms them from each row's primary lifts in one row pass. They must be the dense all-axes
//! derivatives rotated by `jeffreys_rotated_axis_rows`, for the first, second and third
//! information derivatives, at a full-width basis and a narrower non-orthogonal one, for the
//! survival family with σ estimated and fixed and for the binary family.
//!
//! Both routes sum the same per-row terms `(X_i)_{γa} (Y_iᵀ F_{i,γ} Y_i)_{st}` in different
//! orders, so they agree to the rounding of those sums: `2γ_N` of the sum of the terms'
//! magnitudes, with `N` the number of rounded operations along the longer route. The magnitude
//! is formed here from the same kernels with every factor replaced by its absolute value.

use super::jeffreys_rotated::LatentRotatedJeffreys;
use super::*;
use gam_math::roundoff::accumulation_growth;
use ndarray::{Array1, Array2, array, s};

/// The stress family of the #2714 completion gate: exact-event and right-censored rows, a
/// loaded/unloaded split, four time columns and three mean columns.
pub(super) fn stress_survival_family(n: usize, estimate_sigma: bool) -> LatentSurvivalFamily {
    LatentSurvivalFamily {
        event_target: Array1::from_iter((0..n).map(|i| if i % 3 == 0 { 1u8 } else { 0u8 })),
        weights: Array1::from_iter((0..n).map(|i| 0.55 + 0.03 * ((i % 7) as f64))),
        latent_sd_fixed: if estimate_sigma { None } else { Some(0.42) },
        hazard_loading: HazardLoading::LoadedVsUnloaded,
        unloaded_mass_entry: Array1::from_iter((0..n).map(|i| 0.015 + 0.0015 * ((i % 11) as f64))),
        unloaded_mass_exit: Array1::from_iter((0..n).map(|i| 0.06 + 0.002 * ((i % 13) as f64))),
        unloaded_hazard_exit: Array1::from_iter((0..n).map(|i| {
            if i % 4 == 0 {
                0.018 + 0.001 * ((i % 5) as f64)
            } else {
                0.0
            }
        })),
        x_time_entry: Array2::from_shape_fn((n, 4), |(i, j)| {
            0.2 + 0.03 * ((i + 2 * j) % 9) as f64 - if j == 1 { 0.12 } else { 0.0 }
        }),
        x_time_exit: Array2::from_shape_fn((n, 4), |(i, j)| {
            0.35 + 0.025 * ((2 * i + j) % 10) as f64 - if j == 2 { 0.08 } else { 0.0 }
        }),
        x_time_derivative_exit: Array2::from_shape_fn((n, 4), |(i, j)| {
            0.45 + 0.015 * ((i + 3 * j) % 8) as f64
        }),
        x_time_right: Array2::from_shape_fn((n, 4), |(i, j)| {
            0.35 + 0.025 * ((2 * i + j) % 10) as f64 - if j == 2 { 0.08 } else { 0.0 }
        }),
        time_offset_right: Array1::zeros(n),
        unloaded_mass_right: Array1::zeros(n),
        x_mean: DesignMatrix::Dense(DenseDesignMatrix::from(Array2::from_shape_fn((n, 3), |(i, j)| {
            0.1 + 0.04 * ((3 * i + j) % 7) as f64 - if j == 0 { 0.18 } else { 0.0 }
        }))),
        time_linear_constraints: None,
        quadctx: Arc::new(QuadratureContext::new()),
        baseline_theta_rows: None,
        jeffreys_armed: true,
    }
}

fn stress_binary_family(n: usize) -> LatentBinaryFamily {
    let survival = stress_survival_family(n, false);
    // A row's exit mass must exceed its entry mass; the time coefficients are positive.
    let gap = Array2::from_shape_fn((n, 4), |(i, j)| 0.15 + 0.02 * ((2 * i + j) % 10) as f64);
    LatentBinaryFamily {
        event_target: survival.event_target,
        weights: survival.weights,
        latent_sd: 0.42,
        hazard_loading: survival.hazard_loading,
        unloaded_mass_entry: survival.unloaded_mass_entry,
        unloaded_mass_exit: survival.unloaded_mass_exit,
        x_time_exit: &survival.x_time_entry + &gap,
        x_time_entry: survival.x_time_entry,
        x_mean: survival.x_mean,
        time_linear_constraints: None,
        quadctx: survival.quadctx,
        baseline_theta_rows: None,
        jeffreys_armed: true,
    }
}

pub(super) fn states_at<F: LatentWindowFamily>(family: &F, joint_beta: &Array1<f64>) -> Vec<ParameterBlockState> {
    let slices = family.joint_slices();
    let n = family.likelihood_weights().len();
    let beta_time = joint_beta.slice(s![slices.time.clone()]).to_owned();
    let beta_mean = joint_beta.slice(s![slices.mean.clone()]).to_owned();
    // The time block's eta stacks the entry, exit and exit-derivative channels.
    let mut eta_time = Array1::<f64>::zeros(3 * n);
    for channel in 0..F::MOVING_TIMES.min(3) {
        eta_time
            .slice_mut(s![channel * n..(channel + 1) * n])
            .assign(&family.time_design(channel).dot(&beta_time));
    }
    let mut states = vec![
        ParameterBlockState {
            beta: beta_time,
            eta: eta_time,
        },
        ParameterBlockState {
            eta: family.mean_design().dot(&beta_mean),
            beta: beta_mean,
        },
    ];
    if let Some(log_sigma) = slices.log_sigma {
        let beta_log_sigma = array![joint_beta[log_sigma.start]];
        states.push(ParameterBlockState {
            beta: beta_log_sigma.clone(),
            eta: beta_log_sigma,
        });
    }
    states
}

/// The sum over rows and primaries of `|w_i| |(X_i)_{γa}| (|Y_i|ᵀ |F_{i,γ}| |Y_i|)_{st}`, with
/// `|Y_i| = |X_i| |U|`: a bound on the magnitude of every term either route sums.
fn absolute_axis_rows<F: LatentWindowFamily>(
    family: &F,
    states: &[ParameterBlockState],
    basis: &Array2<f64>,
    lift: &dyn Fn(usize, &LatentRowKernel<'_>, &Array1<f64>) -> Array2<f64>,
) -> Array2<f64> {
    let slices = family.joint_slices();
    let kernel_at = family.row_kernels(states).expect("row kernels");
    let (p, r) = basis.dim();
    let absolute_basis = basis.mapv(f64::abs);
    let mut magnitude = Array2::<f64>::zeros((p, r * r));
    for (row_idx, weight) in family.likelihood_weights().iter().enumerate() {
        let jacobian = family.row_primary_jacobian(row_idx, &slices).expect("primary jacobian");
        let absolute_jacobian = jacobian.mapv(f64::abs);
        let projected = absolute_jacobian.dot(&absolute_basis);
        let row_kernel = kernel_at(row_idx).expect("row kernel");
        for gamma in 0..LATENT_SURVIVAL_PRIMARY_DIM {
            if jacobian.row(gamma).iter().all(|&value| value == 0.0) {
                continue;
            }
            let kernel = lift(row_idx, &row_kernel, &primary_axis(gamma)).mapv(f64::abs) * weight.abs();
            let reduced = projected.t().dot(&kernel).dot(&projected);
            for axis in 0..p {
                let loading = absolute_jacobian[[gamma, axis]];
                for s in 0..r {
                    for t in 0..r {
                        magnitude[[axis, s * r + t]] += loading * reduced[[s, t]];
                    }
                }
            }
        }
    }
    magnitude
}

/// Every entry of `rotated` equals `reference` to twice the rounding band of their shared
/// terms, and the rows are large enough against that band for agreement to say something.
fn assert_rotated_rows_match(
    label: &str,
    rotated: &Array2<f64>,
    reference: &Array2<f64>,
    magnitude: &Array2<f64>,
    operations: usize,
) {
    assert_eq!(rotated.dim(), reference.dim(), "{label}: one r x r row per axis");
    let growth = accumulation_growth(operations);
    let mut resolved = 0.0_f64;
    for ((axis, column), &got) in rotated.indexed_iter() {
        let want = reference[[axis, column]];
        let band = 2.0 * growth * magnitude[[axis, column]];
        assert!(
            (got - want).abs() <= band,
            "{label} axis {axis} entry {column}: rotated {got:+.17e}, dense {want:+.17e}, \
             band {band:.3e}"
        );
        if band > 0.0 {
            resolved = resolved.max(want.abs() / band);
        }
    }
    assert!(
        resolved > 1.0e6,
        "{label}: the largest row entry is only {resolved:.3e} bands, so agreement says nothing"
    );
}

fn bases(p: usize) -> [Array2<f64>; 2] {
    let full = Array2::from_shape_fn((p, p), |(i, j)| {
        (0.4 * ((i + 2 * j) as f64)).sin() + if i == j { 1.0 } else { 0.0 }
    });
    let narrow = Array2::from_shape_fn((p, 3), |(i, j)| (0.3 * (((i + 1) * (j + 2)) as f64)).cos());
    [full, narrow]
}

fn beta_and_directions(estimate_sigma: bool) -> (Array1<f64>, [Array1<f64>; 3]) {
    let mut beta = vec![0.18, 0.11, 0.07, 0.13, -0.09, 0.05, 0.12];
    let mut first = vec![0.21, -0.13, 0.08, 0.05, -0.17, 0.09, 0.04];
    let mut second = vec![-0.07, 0.12, 0.15, -0.09, 0.06, -0.11, 0.08];
    let mut third = vec![0.03, 0.09, -0.14, 0.11, 0.02, 0.16, -0.05];
    if estimate_sigma {
        beta.push(0.42_f64.ln());
        first.push(-0.06);
        second.push(0.05);
        third.push(0.07);
    }
    (Array1::from(beta), [Array1::from(first), Array1::from(second), Array1::from(third)])
}

/// Rounded operations along the longer route for one entry: every row's primary congruences
/// and the dense route's rotation.
fn operation_count<F: LatentWindowFamily>(family: &F, p: usize) -> usize {
    family.likelihood_weights().len() * LATENT_SURVIVAL_PRIMARY_DIM.pow(3) + 2 * p * p
}

/// Runs `$check(label, family, β, directions)` on the three families.
macro_rules! on_every_family {
    ($check:ident) => {
        for estimate_sigma in [true, false] {
            let (beta, directions) = beta_and_directions(estimate_sigma);
            let family = stress_survival_family(24, estimate_sigma);
            $check(&format!("survival, sigma estimated {estimate_sigma}"), &family, &beta, &directions);
        }
        let (beta, directions) = beta_and_directions(false);
        $check("binary", &stress_binary_family(24), &beta, &directions);
    };
}

fn assert_first_rows<F: LatentWindowFamily + CustomFamily>(
    label: &str,
    family: &F,
    beta: &Array1<f64>,
    _: &[Array1<f64>; 3],
) {
    assert!(
        family.jeffreys_rotated_first_derivative().is_some(),
        "#2992 {label}: the family forms its rotated first information rows"
    );
    let states = states_at(family, beta);
    let p = beta.len();
    let dense = family
        .exact_newton_joint_hessian_directional_derivative_all_axes_dense(&states)
        .expect("dense first information axes");
    for basis in bases(p) {
        let reference = gam_problem::custom_family::jeffreys_rotated_axis_rows(&dense, basis.view())
            .expect("rotated dense axes");
        let rotated = family
            .first_directional_rotated_axis_rows(&states, basis.view())
            .expect("rotated first rows");
        let magnitude = absolute_axis_rows(family, &states, &basis, &|_, kernel, seed| {
            kernel.third(seed).expect("third contracted")
        });
        assert_rotated_rows_match(
            &format!("#2992 rotated dH ({label}, width {})", basis.ncols()),
            &rotated,
            &reference,
            &magnitude,
            operation_count(family, p),
        );
    }
}

/// Only rows at both sides of the edge between two blocks and at the ends carry weight, so a
/// block that reads another block's rows is far off the pass per axis. The first block carries
/// more rows than one product of the rotated axes sums.
#[test]
fn latent_information_axes_do_not_depend_on_the_blocks_of_rows() {
    let edge = joint_assembly::LIFT_BLOCK_ROWS;
    let n = edge + 3;
    let (beta, _) = beta_and_directions(true);
    let mut family = stress_survival_family(n, true);
    family.weights = Array1::from_shape_fn(n, |row| {
        if [0, edge, n - 1].contains(&row) || (edge - 150..edge).contains(&row) { 0.7 } else { 0.0 }
    });
    let states = states_at(&family, &beta);
    let axes = family
        .exact_newton_joint_hessian_directional_derivative_all_axes_dense(&states)
        .expect("all axes");
    assert_eq!(axes.len(), beta.len());
    let largest = |matrix: &Array2<f64>| matrix.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
    for (axis, got) in axes.iter().enumerate() {
        let mut unit = Array1::<f64>::zeros(beta.len());
        unit[axis] = 1.0;
        let want = family
            .exact_newton_joint_hessian_directional_derivative_dense(&states, &unit)
            .expect("one axis");
        let (error, scale) = (largest(&(got - &want)), largest(&want));
        assert!(scale > 0.0 && error <= 1e-10 * scale, "axis {axis}: off by {error:e} of {scale:e}");
    }
    for basis in bases(beta.len()) {
        let want = gam_problem::custom_family::jeffreys_rotated_axis_rows(&axes, basis.view())
            .expect("rotated dense axes");
        let got = family
            .first_directional_rotated_axis_rows(&states, basis.view())
            .expect("rotated first rows");
        let (error, scale) = (largest(&(&got - &want)), largest(&want));
        assert!(scale > 0.0 && error <= 1e-10 * scale, "rotated: off by {error:e} of {scale:e}");
    }
}

/// The rows a pass leaves behind stay within the bound, and a pass always takes a direction.
#[test]
fn one_pass_holds_a_bounded_amount_of_axis_rows() {
    for (p, r) in [(7, 7), (100, 100), (200, 200), (400, 400)] {
        let held = jeffreys_rotated::directions_per_pass((p, r));
        assert!(held == 1 || held * p * r * r * size_of::<f64>() <= 256 << 20, "{p} x {r}: {held}");
    }
    assert_eq!(jeffreys_rotated::directions_per_pass((400, 400)), 1);
}

#[test]
fn latent_rotated_first_information_rows_are_the_dense_axes_rotated_2992() {
    on_every_family!(assert_first_rows);
}

fn assert_second_rows<F: LatentWindowFamily>(
    label: &str,
    family: &F,
    beta: &Array1<f64>,
    directions: &[Array1<f64>; 3],
) {
    let states = states_at(family, beta);
    let p = beta.len();
    let slices = family.joint_slices();
    for basis in bases(p) {
        // Two passes, over two directions and one.
        let mut batch = Vec::new();
        family
            .second_directional_rotated_axis_rows_each(&states, directions, basis.view(), 2, &mut |index, rows| {
                assert_eq!(index, batch.len(), "the directions arrive in batch order");
                batch.push(rows);
                Ok(())
            })
            .expect("rotated second rows for the batch");
        assert_eq!(batch.len(), directions.len(), "one set of rows per direction");
        for (index, direction) in directions.iter().enumerate() {
            // The dense axes from the same per-primary lifts, closed by the production
            // all-axes reduction: the terms the rotated rows sum, in the dense route's order.
            let fourth_lift = |row_idx: usize, kernel: &LatentRowKernel<'_>, seed: &Array1<f64>| {
                kernel.fourth(&family.row_primary_direction_from_flat(row_idx, &slices, direction), seed)
            };
            let dense = family
                .joint_hessian_axes_from_primary_lifts(&states, "contracted fourth", |row_idx, kernel, seed| {
                    fourth_lift(row_idx, kernel, seed).map_err(String::from)
                })
                .expect("dense second information axes");
            let reference = gam_problem::custom_family::jeffreys_rotated_axis_rows(&dense, basis.view())
                .expect("rotated dense axes");
            let magnitude = absolute_axis_rows(family, &states, &basis, &|row_idx, kernel, seed| {
                fourth_lift(row_idx, kernel, seed).expect("fourth contracted")
            });
            // The trait default's route, one row pass per axis with the axis as the kernel's
            // second seed: the per-direction oracle of the Jeffreys drift.
            let direct: Vec<Array2<f64>> = (0..p)
                .map(|axis| {
                    let mut unit = Array1::<f64>::zeros(p);
                    unit[axis] = 1.0;
                    family
                        .exact_newton_joint_hessian_second_directional_derivative_dense(&states, direction, &unit)
                        .expect("dense second information axis")
                })
                .collect();
            let direct = gam_problem::custom_family::jeffreys_rotated_axis_rows(&direct, basis.view())
                .expect("rotated direct axes");
            for (route, expected) in [("per-axis default", &direct), ("primary lifts", &reference)] {
                assert_rotated_rows_match(
                    &format!(
                        "#2992 rotated d2H direction {index} against the {route} ({label}, width {})",
                        basis.ncols()
                    ),
                    &batch[index],
                    expected,
                    &magnitude,
                    operation_count(family, p),
                );
            }
        }
    }
}

#[test]
fn latent_rotated_second_information_rows_are_each_directions_dense_axes_rotated_2992() {
    on_every_family!(assert_second_rows);
}

fn assert_third_rows<F: LatentWindowFamily>(
    label: &str,
    family: &F,
    beta: &Array1<f64>,
    [direction_u, direction_v, _]: &[Array1<f64>; 3],
) {
    let states = states_at(family, beta);
    let p = beta.len();
    let dense = family
        .exact_newton_joint_hessian_third_directional_derivative_all_axes_dense(&states, direction_u, direction_v)
        .expect("dense third information axes");
    let slices = family.joint_slices();
    for basis in bases(p) {
        let reference = gam_problem::custom_family::jeffreys_rotated_axis_rows(&dense, basis.view())
            .expect("rotated dense axes");
        let rotated = family
            .third_directional_rotated_axis_rows(&states, direction_u, direction_v, basis.view())
            .expect("rotated third rows");
        let magnitude = absolute_axis_rows(family, &states, &basis, &|row_idx, kernel, seed| {
            let u = family.row_primary_direction_from_flat(row_idx, &slices, direction_u);
            let v = family.row_primary_direction_from_flat(row_idx, &slices, direction_v);
            kernel.fifth(&u, &v, seed).expect("fifth contracted")
        });
        assert_rotated_rows_match(
            &format!("#2992 rotated d3H ({label}, width {})", basis.ncols()),
            &rotated,
            &reference,
            &magnitude,
            operation_count(family, p),
        );
    }
}

#[test]
fn latent_rotated_third_information_rows_are_the_dense_axes_rotated_2992() {
    on_every_family!(assert_third_rows);
}
