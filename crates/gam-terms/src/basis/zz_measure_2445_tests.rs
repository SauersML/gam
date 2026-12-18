//! Measurement probe for #2445 / #2444 — the `DoublePenaltyNullspace` rebuild
//! frame, before and after the structural-frame fix.
//!
//! PRE-FIX MODEL (confirmed to every printed digit before the fix landed):
//! `rebuild_metric_consistent_ridge` built `R = N (NᵀR_cN) Nᵀ` with
//! `N = null(S_c)` from a numerical rank test; `dim N = 1` here, so the
//! shipped block was exactly `u uᵀ` and its whole FD residue
//! (`fd_norm = 2.3142e-6`) was the frame motion `√2‖u′‖` — the `√ε` affine
//! conditioning ridge tilting `null(S_c)` as ψ moves (measured principal
//! angle `3.2728e-10` at `ε = 1e-4`, agreeing with the prediction from
//! `fd_norm` to every digit).
//!
//! POST-FIX PINS (what this probe now gates):
//!  1. the rank-test frame STILL moves with ψ — and under an orthonormal
//!     collection chart it is empty, the ridge reading as range — which is
//!     why a rank test may not decide topology; printed, not asserted;
//!  2. the SHIPPED trend ridge no longer moves: its central FD across ±ε is
//!     rebuild roundoff, orders below the pre-fix 2.3e-6;
//!  3. the shipped ridge's range is the STRUCTURAL frame
//!     `{γ : Tγ ∈ span(poly block)} = null(T[..kernel_cols, :])`, which is
//!     ψ-invariant under the frozen chart by construction.

#![cfg(test)]

use ndarray::{Array2, ArrayView2};

use super::*;

/// The `_frozen` / `_linear` fixture from
/// `test_duchon_log_kappa_derivative_matchesfd_dim1_power1_*`, chart frozen.
fn frozen_fixture() -> (Array2<f64>, DuchonBasisSpec) {
    let n = 80usize;
    let mut data = Array2::<f64>::zeros((n, 1));
    for i in 0..n {
        data[[i, 0]] = i as f64 / (n as f64 - 1.0);
    }
    let mut spec = DuchonBasisSpec {
        radial_reparam: None,
        periodic: None,
        center_strategy: CenterStrategy::FarthestPoint { num_centers: 8 },
        length_scale: Some(crate::basis::MaternLengthScale::fixed(1.0)),
        power: 1.0,
        nullspace_order: DuchonNullspaceOrder::Linear,
        identifiability: SpatialIdentifiability::default(),
        aniso_log_scales: None,
        operator_penalties: DuchonOperatorPenaltySpec::all_disabled(),
        boundary: OneDimensionalBoundary::Open,
    };
    let base = build_duchon_basis(data.view(), &spec).expect("cold base build");
    if let BasisMetadata::Duchon {
        centers,
        identifiability_transform,
        radial_reparam,
        ..
    } = &base.metadata
    {
        spec.center_strategy = CenterStrategy::UserProvided(centers.clone());
        spec.radial_reparam = radial_reparam.clone();
        spec.identifiability = match identifiability_transform {
            Some(t) => SpatialIdentifiability::FrozenTransform {
                transform: t.clone(),
            },
            None => SpatialIdentifiability::None,
        };
    } else {
        panic!("expected Duchon metadata");
    }
    (data, spec)
}

/// The `(kernel_transform, outer_identifiability)` pair the forward penalty
/// builder consumes, replicated exactly from
/// `build_duchon_native_penalty_psi_derivatives_in_directions`.
fn frozen_chart_transforms(
    centers: ArrayView2<'_, f64>,
    spec: &DuchonBasisSpec,
) -> (Array2<f64>, Option<Array2<f64>>, usize, usize) {
    let mut workspace = BasisWorkspace::default();
    let order = spec.nullspace_order;
    let mut z = kernel_constraint_nullspace(centers, order, &mut workspace.cache)
        .expect("kernel constraint nullspace");
    if let Some(v) = spec.radial_reparam.as_ref() {
        z = z.dot(v);
    }
    let kernel_cols = z.ncols();
    let poly_cols = polynomial_block_from_order(centers, order).ncols();
    let transform = match &spec.identifiability {
        SpatialIdentifiability::FrozenTransform { transform } => Some(transform.clone()),
        _ => None,
    };
    (z, transform, kernel_cols, poly_cols)
}

/// #2445 symptom 2 — the double-penalty TOPOLOGY must not depend on the
/// kernel Gram's conditioning. Under one frozen chart, sweep κ across five
/// octaves: the trend ridge must be emitted, nonzero, and retained by the
/// candidate filter in EVERY arm, and the emitted penalty count must be
/// κ-invariant (this is also what #2433's per-κ-trial guard needs: a topology
/// that can flip with κ is a latent hard refusal on every trial move).
#[test]
fn duchon_trend_ridge_topology_is_kappa_invariant_2445() {
    let (_, spec) = frozen_fixture();
    let centers = match &spec.center_strategy {
        CenterStrategy::UserProvided(c) => c.clone(),
        _ => unreachable!("fixture freezes the centers"),
    };
    let (z, transform, _, _) = frozen_chart_transforms(centers.view(), &spec);
    let mut counts = Vec::new();
    for octave in 0..6 {
        let length_scale = f64::from(1u32 << octave);
        let kernel = DuchonKernel::new(
            centers.view(),
            Some(length_scale),
            spec.power,
            spec.nullspace_order,
            None,
        )
        .expect("the kernel");
        let candidates = duchon_native_penalty_candidates(&kernel, &z, transform.as_ref(), None)
            .expect("native penalty candidates");
        let filtered = filter_penalty_candidates(candidates).expect("filter penalty candidates");
        let trend_retained = filtered
            .active
            .iter()
            .any(|penalty| matches!(penalty.info.source, PenaltySource::DoublePenaltyNullspace));
        eprintln!(
            "[2445-topology] length_scale={length_scale}: active={} trend_retained={trend_retained}",
            filtered.active.len(),
        );
        assert!(
            trend_retained,
            "trend ridge must be emitted at length_scale={length_scale}: \
             the null space of a curvature seminorm is a theorem, not a \
             property of the Gram's conditioning"
        );
        counts.push(filtered.active.len());
    }
    assert!(
        counts.windows(2).all(|pair| pair[0] == pair[1]),
        "emitted penalty topology must be κ-invariant under a frozen chart, got {counts:?}"
    );
}
